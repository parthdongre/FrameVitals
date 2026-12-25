"""Reference checks for optimized paths, including the real CSR dispatch threshold."""

from collections import Counter

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from framevitals.analysis.graph import _sample_shortest_paths
from framevitals.analysis.tensor import tensor_metrics
from framevitals.drift_analysis import _empirical_distances, _numeric_column_drift
from framevitals.streaming_sketches import NumpyLogQuantileSketch


def test_weighted_csr_disconnected_zero_cost_and_priority_sample():
    nx = pytest.importorskip("networkx")
    graph = nx.DiGraph()
    nodes = [f"v{i}" for i in range(20_000)]
    graph.add_nodes_from(nodes)
    # Two disconnected components. Neighboring nodes can be at distance zero.
    for i, node in enumerate(nodes):
        start = i // 10_000 * 10_000
        graph.add_edge(node, nodes[start + (i + 1) % 10_000], weight=i % 3)
        graph.add_edge(node, nodes[start + (i + 13) % 10_000], weight=1)
    result = _sample_shortest_paths(graph, nx, source_count=6, weight="weight")
    distances = []
    for index in sorted(np.random.default_rng(42).choice(len(nodes), 6, replace=False)):
        source = nodes[index]
        lengths = nx.single_source_dijkstra_path_length(graph, source, weight="weight")
        distances.extend(lengths[node] for node in nodes if node != source and node in lengths)
    sample = np.argsort(np.random.default_rng(1729).random(len(distances)))[:50_000]
    assert result["method"] == "scipy_csr_dijkstra"
    assert result["quantile_sample_size"] == 50_000
    assert result["reached_pairs"] == len(distances) == 59_994
    assert result["reachable_ratio"] == round(9999 / 19999, 6)
    assert result["mean_distance"] == round(np.mean(distances), 6)
    assert result["max_distance"] == max(distances)
    assert result["p95_distance"] == round(np.quantile(np.array(distances)[sample], 0.95), 6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_full_scan_on_transposed_reversed_views(dtype):
    data = np.zeros((400, 380), dtype=dtype)
    data[1, 2], data[252, 0], data[-1, 10] = np.nan, -np.inf, np.inf
    view = data.T[::-1, ::-1]
    view.flags.writeable = False
    result = tensor_metrics(view, sample_values=5)
    assert result["sampled_values"] == 5
    assert result["nonfinite"]["checked_values"] == data.size
    assert result["nonfinite"]["nan_count"] == 1
    assert result["nonfinite"]["inf_count"] == 2
    assert result["matrix"]["reason"] == "nonfinite_matrix"


@pytest.mark.parametrize("accuracy", [0.01, 1e-8])
def test_dense_and_sparse_signed_bins_match_counting(accuracy):
    values = np.tile([1.0, -1.0, -2.0, 1.01, 0.0, 1e-12, np.nan, np.inf], 500)
    sketch = NumpyLogQuantileSketch(relative_accuracy=accuracy)
    for block in np.array_split(values, 3):
        sketch.update(block)
    assert sketch.count == 3000 and sketch.zero_count == 1000
    for side, bins in ((1, sketch.positive), (-1, sketch.negative)):
        selected = values[np.isfinite(values) & (values * side > sketch.zero_threshold)]
        expected = Counter(np.floor(np.log(abs(selected)) / sketch._log_gamma).astype(int))
        assert bins == expected


@pytest.mark.parametrize(
    "ref,cur",
    [
        ([1] * 11, [1] * 10),
        ([1] * 24, [-3] * 30),
        ([-1, 1, 3, 3] * 13, [0, 3, 40] * 9),
        (np.arange(13) ** 4, np.linspace(-10, 2, 100)),
    ],
)
def test_cdf_integrals_match_scipy(ref, cur):
    w, e = _empirical_distances(np.asarray(ref, float), np.asarray(cur, float))
    assert w == pytest.approx(stats.wasserstein_distance(ref, cur), rel=1e-13)
    assert e == pytest.approx(stats.energy_distance(ref, cur), rel=1e-13)
    result = _numeric_column_drift("x", pd.Series([*ref, np.nan]), pd.Series([*cur, np.inf]))
    assert result["energy_distance"] == pytest.approx(e)
    assert sum(result["histogram"]["ref"]) == len(ref)
    assert sum(result["histogram"]["cur"]) == len(cur)


def test_terminal_critical_and_document_summaries(tmp_path):
    from framevitals.terminal_ui import run_diagnostic

    tensor = tmp_path / "nonfinite.npy"
    np.save(tensor, np.array([[np.inf, 0.0], [np.nan, 0.0]]))
    summary = run_diagnostic("Prism", tensor).summary
    assert "4 (full) · 1 NaN · 1 infinite" in summary
    assert "unavailable · nonfinite_matrix" in summary
    assert summary.index("CRITICAL") < summary.index("Health")

    document = tmp_path / "notes.md"
    document.write_text("abc " * 35000)
    summary = run_diagnostic("Prism", document).summary
    assert "partial" in summary and "Words" in summary
    assert "ML readiness" not in summary

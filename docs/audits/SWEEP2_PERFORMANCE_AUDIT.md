# Sweep 2 performance audit

One warm cProfile run on the parent guided changes. Profile times include instrumentation. Use the [separate timings](../benchmarks/SWEEP2_PERFORMANCE_REPORT.md) to compare implementations.

| Path | Evidence and change | Guardrail |
| --- | --- | --- |
| Weighted paths | A 20,000-node graph with 12 sources triggered 235,644 scalar validation calls after CSR traversal. Filter the distance vector directly and use sampled positions. For NetworkX, consume the returned dictionary with NumPy fromiter. | Preserve node order, exclude only the source and unreachable pairs, and keep zero-cost connections. A disconnected directed fixture checks seeded p95 against a full priority sort. |
| Tensor | A full scan took about 12 ms of a 101 ms profile. Iterate bounded blocks in memory order, reuse whole-input counts and float64 buffers, contract squared norm without a matrix-sized product, and partition both tails together. | Unchanged scan caps, SVD selection, RNG seeds and population labels. Tests include reversed, transposed read-only views. Randomized SVD remains the main cost. |
| Quantiles | Sorting occupied about 5 ms of an 8 ms profile. A bounded histogram counts dense logarithmic keys. | Fall back to sorting when the span exceeds the input size or 65,536 bins. Test signed values, zero threshold, non-finites and sparse precision. |
| Drift | Sorting, argsort and searchsorted took about 41 ms across 24 columns. Integrate the absolute and squared empirical CDF gaps over a shared support. | SciPy references check ties, constants, skew and unequal lengths. Keep KS, multiple testing, normalization and datetime behavior. |
| Native reservoir | The full reservoir scanned 256 entries on every candidate. Cache the largest priority index and recompute it after replacements. | Rejections take constant time. Accepted replacements still cost O(capacity). Preserve last-maximum ties and restore the index after sorted merges, including empty and partial states. |

Neither dependencies nor scientific thresholds changed. CSR construction still costs memory proportional to graph size. Measurements do not establish a new dispatch threshold. The unchanged anomaly and moment workloads help estimate run-to-run variation.

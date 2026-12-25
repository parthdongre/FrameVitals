# Sweep 2 baseline

The parent is [PR #67](https://github.com/parthdongre/FrameVitals/pull/67) at `dc795ee6b94ebd3825de132ad660141f0b90acdb`. Its source archive reproduced the Git tree `4cc5ce12db6991037395c717338fd3545c079287`. The comparisons use this parent, including its sampling and scientific methods.

## Reproduction

- The first Python run produced 601 passes, 15 skips and two failures. Both graph tests passed on the unchanged parent once the declared defusedxml dependency was present. The initial environment lacked several optional backends.
- With DuckDB 2.0.1, all seven relation tests failed on the parent at the removed relation fetchone method. With the count fixed, five tests on 1.4.4 still failed at the newer Arrow reader method.
- The existing mobile document scenario passed three local repetitions despite the reported CI contrast failure. A mutation observer measured initial report and subtitle opacity together. The new assertion failed on the parent with 0 instead of 1. This distinguishes transient unreadability from the settled color palette.
- Local verification used Linux x86-64, CPython 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0, NetworkX 3.7, PyArrow 25.0.1, Polars 2.2.0, CPU Torch 2.16.0, Rust 1.101.0, Node 24.24.0 and Chrome for Testing 141.0.7390.54. npm packages were checked against lockfile integrity and installed from local archives due to a registry TLS error. These baseline checks used the original lockfile.

See the [performance report](../benchmarks/SWEEP2_PERFORMANCE_REPORT.md) for fresh-process and paired results.

## Hosted browser setup

The first hosted run of PR #69 stopped at browser installation. The runner selected Ubuntu 26.04, unsupported by Playwright 1.56.1. The follow-up aligns the locked test runner and browser driver with the 1.64.1 core already resolved for axe. This removes the duplicate core and keeps the existing manifest range. The test tools require Node 20 or later. CI uses Node 22.

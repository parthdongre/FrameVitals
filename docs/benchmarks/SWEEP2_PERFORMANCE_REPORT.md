# Sweep 2 measurements

The two revisions are the [parent](../audits/SWEEP2_BASELINE.md) and implementation `539837242c9514a4b0858a4a2b9d188913a87085`. Each cell shows parent → implementation. Time is median milliseconds over seeds 11, 29 and 47. One fresh process per seed per revision measures the first call and one warm call. Inputs are prepared before timing. Lazy imports and CSR construction remain in first-call timing.

| Workload | First ms | Warm ms | Max RSS MiB | Median traced peak MiB |
| --- | ---: | ---: | ---: | ---: |
| BFS, 10k path | 87.27 → 57.26 | 81.35 → 53.40 | 97.4 → 98.8 | 2.99 → 2.99 |
| Weighted CSR, 20k nodes | 778.42 → 674.70 | 576.55 → 336.38 | 157.1 → 155.3 | 17.43 → 15.58 |
| Tensor, 1800 × 640 | 1280.59 → 1200.02 | 99.44 → 82.04 | 169.2 → 160.4 | 27.94 → 14.84 |
| Log sketch, 100k | 12.37 → 3.14 | 7.36 → 1.23 | 82.7 → 79.9 | 4.87 → 1.83 |
| Drift, 2000 × 24 | 87.85 → 108.02 | 86.83 → 107.23 | 125.9 → 125.8 | 0.38 → 0.29 |
| Moments, unchanged | 4.82 → 3.54 | 2.36 → 1.80 | 80.7 → 80.7 | 3.05 → 3.05 |
| Anomaly, unchanged | 32.60 → 24.71 | 26.33 → 24.30 | 79.5 → 79.5 | 1.61 → 1.61 |

[Raw runs](sweep2-results.json) include accuracy fields. Peak RSS includes imports and fixtures and is captured before the oracle or later calls. Tracemalloc measures a separate call and misses some native allocations. Earlier reports captured RSS later. Timing on this shared host varies even for unchanged code.

## Drift follow-up

The three-seed sequential run showed a slowdown. To check order effects, [paired runs](sweep2-paired-drift.json) alternated both implementations in the same process on identical data with one warmup and six measured pairs per seed. Median times fell from 101.51 to 73.53 ms at 2000 × 24 and 374.35 to 202.81 ms at 100000 × 2. The implementation was faster in 18 of 18 pairs per shape. Complete outputs agreed within 1e-13 relative tolerance for energy distance and exactly for the remaining fields. Cold performance warrants further measurement.

## Native reservoir

Release build, capacity 256, one million observations per seed. Observation loop only. Median fell from 194.37 to 7.00 ms. This does not measure whole-pipeline throughput.

| Seed | Parent ns | Implementation ns | Retained sum, both |
| --- | ---: | ---: | ---: |
| 11 | 198616823 | 7569599 | 118744019 |
| 29 | 182891913 | 7004805 | 124190020 |
| 47 | 194371194 | 6848538 | 133527244 |

## Accuracy

Maximum graph mean error was below 5e-7 after six-decimal rounding. The tensor stable-rank difference was at most 1.71e-13 from reduction order. Maximum measured sketch relative error was 0.906% or less. Each drift fixture identified the shifted column as severe with zero significant null columns. Synthetic anomaly precision at 50 remained 1.0.

## Reproduce

From the implementation checkout with dependencies installed, use a fresh path for the parent. The example source must be identical for both Rust builds.

```sh
git worktree add --detach ../parent dc795ee6b94ebd3825de132ad660141f0b90acdb
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/astra_science.py --before ../parent --after . --output /tmp/sweep2.json
python benchmarks/paired_drift.py --before ../parent --output /tmp/paired.json
mkdir -p ../parent/rust/framevitals-core/examples
cp rust/framevitals-core/examples/reservoir_bench.rs ../parent/rust/framevitals-core/examples/
cargo run --locked --manifest-path ../parent/rust/Cargo.toml --release -p framevitals-core --example reservoir_bench
cargo run --locked --manifest-path rust/Cargo.toml --release -p framevitals-core --example reservoir_bench
```

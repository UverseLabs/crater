# GPU statistical-outlier classification vs CPU (2026-10-10)

> **Current state (2026-11-07):** the classification is exact, with every mean equal to the CPU binary64 mean and the CPU outlier mask; see [Exact classification](#exact-classification-2026-11-07-wave-3-branch-gpu-w3exactfilters). The f32 scores, the 2e-5 tolerance and k up to 31 described below are history (k is now 1 to 30).

`GpuPreparedPointCloudQuery::prepare_statistical_outliers(cloud, k)` (k
from 1 to 31) follows the rule of
`PreparedPointCloudFilters::classify_statistical_outliers`:
- a sample's score is the mean distance to its k nearest other samples;
- then the population mean and standard deviation of the scores are taken;
- a sample is an outlier when its score exceeds mean + multiplier·σ.

**Pipeline.** The GPU kNN over the cloud's own samples (k + 1, skipping self,
uploaded once at preparation) is followed by `gpu_statistical.wgsl`:
- per-sample scores with f32 workgroup sums;
- a compensated double-f32 mean;
- a second pass for Σ(score − mean)², then the compensated variance.

Scores and totals stay resident. `download(multiplier)` returns the
classification. Only scores within rounding of the threshold can classify
differently from the CPU.

Test `gpu_statistical_outliers_match_cpu` covers 69k samples plus 100
duplicates and 3 far samples, for (k, multiplier) of (1, 1.0), (8, 2.0) and
(16, 0.5). It requires every score, the mean and the deviation within 2e-5
relative; outlier differences only at the threshold; and the far samples
flagged. It passes at adapter and WebGPU-default limits.

## Matrix (`statistical-gpu-screen SCALE COPIES SAMPLES`)

k = 8, multiplier 1.0, on the deformed sphere's vertex cloud. Both lanes end
with the classification on the CPU (GPU→CPU contract):
- the CPU lane is `classify_statistical_outliers` (kNN over all samples, 16
  threads);
- the GPU lane runs the scores on the GPU, downloads them (4 bytes per
  sample) and classifies.

60 samples, both lane orders, warmup of at least 20 calls and 500 ms.

| Case | First CPU / GPU ms | CPU med / p95 / p99 ms | GPU med / p95 / p99 ms | CPU / GPU (med, p95, p99) |
|---|---|---|---|---|
| Small ×1 | 0.2 / 0.9 | 0.145 / 0.167 / 0.179 | 0.133 / 0.139 / 1.923 | 1.1×, 1.2×, 0.1× |
| Small ×10 | 1.7 / 1.9 | 1.518 / 1.621 / 1.649 | 0.941 / 0.978 / 2.857 | 1.6×, 1.7×, 0.6× |
| Medium ×1 | 2.8 / 1.1 | 1.876 / 2.279 / 2.454 | 0.202 / 0.206 / 0.226 | 9.3×, 11.1×, 10.9× |
| Medium ×10 | 27.1 / 2.7 | 19.473 / 21.565 / 22.466 | 1.552 / 1.851 / 3.352 | 12.5×, 11.6×, 6.7× |
| Huge ×1 | 50.5 / 6.8 | 39.272 / 45.631 / 49.148 | 1.369 / 1.508 / 1.542 | 28.7×, 30.3×, 31.9× |
| Huge ×10 | 452.3 / 89.5 | 420.517 / 489.373 / 542.757 | 11.132 / 12.012 / 15.579 | 37.8×, 40.7×, 34.8× |
| Giant ×1 | 250.6 / 40.9 | 212.069 / 242.203 / 259.561 | 6.866 / 7.179 / 7.535 | 30.9×, 33.7×, 34.4× |
| Giant ×10 | 2468.9 / 244.2 | 2071.969 / 2116.284 / 2147.677 | 47.981 / 54.826 / 59.385 | 43.2×, 38.6×, 36.2× |


**Re-measured** after the one-thread-per-query kNN path for whole-cloud
batches (GPU_POINTCLOUD_NORMALS_SCREEN.md). From Medium up the GPU is
9–43× faster at the median and p95, including its readback and
classification; before the change it was 5.3–8.6×. The Medium ×10 p99
(6.7×) is a single spike. Small is launch bound. There is no wasm binding
yet: preparation needs the CPU cloud's points, which `GpuPointCloud` does
not keep.


## Three-lane re-measure (2026-11-07)

Re-measured after the D3D12-fallback fix (d3eb6ccb), with the new
`gpu-only` lane (`statistical-gpu-screen SCALE COPIES SAMPLES`,
40 samples for Small and Medium, 30/12 for Huge x1/x10, 12/5 for Giant
x1/x10, warmup of at least 20
calls and 500 ms, two lane orders; one-hit is a lane's first call, cold):

- `cpu-only`: `PreparedPointCloudFilters::classify_statistical_outliers`;
- `gpu-only`: `score_resident()`, then
  `GpuResidentStatisticalOutliers::wait_retain` (scores, mean and deviation
  resident; the clock stops at the fence);
- `gpu-cpu`: `score_resident()`, then `download(multiplier)` (the
  classification in host memory, the explicit GPU→CPU emit). Members are
  submitted before the first download.

| Case | Lane | One-hit ms | Median ms | p95 ms | p99 ms | Per call ms | vs CPU (med) |
|---|---|---|---|---|---|---|---|
| Small x1 | `cpu-only` | 0.200 | 0.182 | 0.274 | 0.349 | 0.182 | - |
| Small x1 | `gpu-only` | 1.340 | 0.131 | 0.205 | 2.483 | 0.131 | 1.4x |
| Small x1 | `gpu-cpu` | 0.156 | 0.128 | 0.156 | 2.745 | 0.128 | 1.4x |
| Small x10 | `cpu-only` | 2.035 | 1.910 | 2.311 | 2.499 | 0.191 | - |
| Small x10 | `gpu-only` | 2.190 | 0.736 | 0.765 | 3.009 | 0.074 | 2.6x |
| Small x10 | `gpu-cpu` | 0.744 | 0.969 | 1.437 | 3.799 | 0.097 | 2.0x |
| Medium x1 | `cpu-only` | 4.124 | 3.960 | 5.506 | 5.929 | 3.960 | - |
| Medium x1 | `gpu-only` | 1.460 | 0.193 | 0.219 | 0.361 | 0.193 | 20.5x |
| Medium x1 | `gpu-cpu` | 0.229 | 0.211 | 0.237 | 0.248 | 0.211 | 18.8x |
| Medium x10 | `cpu-only` | 73.1 | 37.3 | 62.4 | 74.1 | 3.733 | - |
| Medium x10 | `gpu-only` | 10.4 | 1.478 | 2.315 | 5.255 | 0.148 | 25.3x |
| Medium x10 | `gpu-cpu` | 1.808 | 1.517 | 7.147 | 7.344 | 0.152 | 24.6x |
| Huge x1 | `cpu-only` | 60.8 | 53.0 | 75.7 | 76.0 | 53.0 | - |
| Huge x1 | `gpu-only` | 3.015 | 0.827 | 0.870 | 0.898 | 0.827 | 64.1x |
| Huge x1 | `gpu-cpu` | 1.339 | 1.356 | 1.478 | 1.555 | 1.356 | 39.1x |
| Huge x10 | `cpu-only` | 594.8 | 534.2 | 660.7 | 660.7 | 53.4 | - |
| Huge x10 | `gpu-only` | 59.1 | 7.827 | 7.914 | 7.914 | 0.783 | 68.3x |
| Huge x10 | `gpu-cpu` | 8.405 | 8.440 | 11.0 | 11.0 | 0.844 | 63.3x |
| Giant x1 | `cpu-only` | 438.0 | 346.2 | 560.1 | 560.1 | 346.2 | - |
| Giant x1 | `gpu-only` | 58.0 | 4.683 | 9.600 | 9.600 | 4.683 | 73.9x |
| Giant x1 | `gpu-cpu` | 8.352 | 7.962 | 9.361 | 9.361 | 7.962 | 43.5x |
| Giant x10 | `cpu-only` | 2861.6 | 2636.1 | 2892.7 | 2892.7 | 263.6 | - |
| Giant x10 | `gpu-only` | 240.9 | 39.2 | 40.7 | 40.7 | 3.924 | 67.2x |
| Giant x10 | `gpu-cpu` | 55.3 | 43.7 | 47.9 | 47.9 | 4.373 | 60.3x |

`gpu-only` is 20–74× the CPU from Medium up, `gpu-cpu` 19–63×; Small ×1 is
1.4× (launch bound). Raw JSON:
`results/2026-11-07-windows-filters/matrix/statistical-*.json`.

## Exact classification (2026-11-07, wave 3, branch `gpu-w3/exactfilters`)

The GPU classification now equals the CPU's `classify_statistical_outliers`
exactly (the audit's row 24b: f32 scores and a 2e-5 tolerance before): every
binary64 mean is the CPU's bit for bit (the f32 scores are those means
rounded), and the inlier/outlier split is the CPU's.

- **Exact means.** The f32 kNN batch now returns K + 2 rows (the sample
  itself and one certifying row). Per sample the kernel computes every row's
  binary64 d2 in software (`gpu_softf64.wgsl`, the CPU's operation order),
  sorts them, and takes the K smallest. Ties make the CPU's (d2, index)
  order pick any of equal distances, so only the multiset of the K smallest
  binary64 d2 matters, summed ascending. The rows hold that multiset when
  every sample outside them is at least as far: the kNN keeps the smallest
  f32 distances and prunes boxes only beyond a margin, so an outside
  sample's exact d2 is at least `last * (1 - 2^-19) - 2^-120` for the last
  row's f32 distance. Otherwise (ties or near-ties at the K-th neighbor) the
  sample searches the tree again in binary64 for every sample whose f32
  distance could be within the K-th candidate's. Then `sqrt` (a new
  correctly rounded `f64_sqrt`), the CPU's compensated (Neumaier) sum in
  ascending order and the division by K, all in software binary64.
- **Certified threshold.** The CPU's threshold comes from sequential
  compensated sums over all n means. The GPU sums the means and the squared
  deviations from their mean in software binary64 trees (non-negative
  terms, at most 16 + ceil(groups/256) roundings each); the host turns them
  into an interval for the CPU's threshold (widened by 4x the accumulated
  rounding plus 2^-46 relative, and by n * d^2 for the uncertain center d).
  The f32 scores decide every sample outside the interval (an f32 score is
  within 2^-24 relative of its mean); the binary64 means of samples within
  f32 rounding of it are fetched (up to 256, eight bytes each); if one of
  those still lies inside, every mean is read and the CPU's own sequential
  arithmetic (`statistical_threshold`, shared with the CPU path) decides.
  The reported mean, deviation and threshold are the GPU sums (within
  2^-40 relative of the CPU's) unless that fallback ran.
- **Counters.** `GpuStatisticalOutliers` reports `rechecked_samples`
  (binary64 re-searches), `threshold_rechecks` (fetched means) and
  `exact_threshold` (the fallback).
- **Cost.** Per sample the exact path computes K + 2 binary64 distances, K
  correctly rounded square roots and the compensated sum in software, so the
  GPU time is about twice the wave-2 f32 kernel's (table below); the GPU
  stays far ahead of the CPU, and fewer than 0.01% of samples need the
  binary64 re-search. An integer path for the squared f32 differences
  measured 9% faster on Vulkan (Huge `gpu-only` 1.78 to 1.63 ms) and is not
  part of this change. On D3D12 the shader compiler (FXC) needs several
  seconds for the kernel at each preparation.
- **Limits.** `neighbor_count` is now 1..=30 (two extra rows within the kNN
  maximum of 32). D3D12 WARP, the software adapter, crashes the process
  (heap corruption in its shader runtime) when it executes the exact-score
  kernel, so the preparation refuses that adapter; hardware D3D12 and Vulkan
  run it.

Tests (`tests/gpu_radius.rs`, `gpu_statistical_outliers_equal_cpu`): every
score equal to the CPU mean rounded to f32, identical inlier and outlier
lists, on a sphere with duplicates and far samples (k = 1, 8, 16, 30;
multipliers 1, 2, 0.5, 0), an integer lattice at 1e5 (ties at every K
boundary, k = 6, 8, 18; rechecks asserted), a cloud with every point doubled
(zero distances), 100 equal-mean pairs (every mean equals the threshold, so
the CPU arithmetic must decide; asserted), coordinates of 1e-30 (f32
distances underflow) and two samples (padded rows). Run on Vulkan and
hardware D3D12, at native limits and with
`CRATER_GPU_LIMITS=webgpu-default`; WARP checks the refusal.

### Three-lane re-measure of the exact path (2026-11-07, RTX 4090, Vulkan)

Lanes: `cpu-only` is `PreparedPointCloudFilters` on the host; `gpu-only` stops the clock at the fence with the results resident (`wait_retain`); `gpu-cpu` returns the result in host memory (`download`). Per call = median / copies. Medians are the mean of two rounds' medians; p95/p99 the larger of the two rounds. The last column is the wave-2 f32 build (tolerance only), measured in the same holds where present.

| Case | Lane | One-hit ms | Median ms | p95 ms | p99 ms | Per call ms | vs `cpu-only` (med) | Wave-2 f32 median ms |
|---|---|---|---|---|---|---|---|---|
| Small x1 | `cpu-only` | 0.747 | 0.202 | 0.304 | 0.638 | 0.202 | - | - |
| Small x1 | `gpu-only` | 2.006 | 0.316 | 0.415 | 0.851 | 0.316 | 0.6x | - |
| Small x1 | `gpu-cpu` | 0.322 | 0.318 | 0.540 | 1.123 | 0.318 | 0.6x | - |
| Small x10 | `cpu-only` | 4.326 | 2.156 | 8.573 | 9.677 | 0.216 | - | - |
| Small x10 | `gpu-only` | 3.587 | 2.461 | 4.846 | 5.475 | 0.246 | 0.9x | - |
| Small x10 | `gpu-cpu` | 2.471 | 2.487 | 2.819 | 5.334 | 0.249 | 0.9x | - |
| Medium x1 | `cpu-only` | 4.081 | 3.856 | 17.8 | 37.4 | 3.856 | - | 3.623 |
| Medium x1 | `gpu-only` | 1.375 | 0.396 | 0.464 | 0.583 | 0.396 | 9.7x | 0.222 |
| Medium x1 | `gpu-cpu` | 0.460 | 0.444 | 0.732 | 2.268 | 0.444 | 8.7x | 0.255 |
| Medium x10 | `cpu-only` | 69.5 | 35.7 | 89.9 | 121.7 | 3.567 | - | 26.7 |
| Medium x10 | `gpu-only` | 12.2 | 3.273 | 3.571 | 5.667 | 0.327 | 10.9x | 1.491 |
| Medium x10 | `gpu-cpu` | 3.263 | 3.358 | 4.048 | 7.141 | 0.336 | 10.6x | 1.517 |
| Huge x1 | `cpu-only` | 68.3 | 81.7 | 100.1 | 101.0 | 81.7 | - | 80.1 |
| Huge x1 | `gpu-only` | 7.543 | 1.814 | 1.921 | 2.263 | 1.814 | 45.1x | 0.854 |
| Huge x1 | `gpu-cpu` | 2.670 | 2.802 | 3.165 | 3.785 | 2.802 | 29.2x | 1.614 |
| Huge x10 | `cpu-only` | 784.2 | 638.5 | 711.1 | 711.1 | 63.9 | - | - |
| Huge x10 | `gpu-only` | 93.5 | 17.0 | 17.1 | 17.1 | 1.698 | 37.6x | - |
| Huge x10 | `gpu-cpu` | 18.1 | 17.8 | 18.0 | 18.0 | 1.782 | 35.8x | - |
| Giant x1 | `cpu-only` | 384.7 | 340.1 | 420.5 | 420.5 | 340.1 | - | 318.3 |
| Giant x1 | `gpu-only` | 55.8 | 8.224 | 8.736 | 8.736 | 8.224 | 41.4x | 4.108 |
| Giant x1 | `gpu-cpu` | 12.9 | 12.8 | 14.0 | 14.0 | 12.8 | 26.6x | 8.125 |
| Giant x10 | `cpu-only` | 3448.7 | 2868.6 | 3050.0 | 3050.0 | 286.9 | - | - |
| Giant x10 | `gpu-only` | 167.7 | 79.8 | 80.5 | 80.5 | 7.979 | 36.0x | - |
| Giant x10 | `gpu-cpu` | 115.2 | 116.5 | 121.6 | 121.6 | 11.6 | 24.6x | - |

Recheck rates (one call, first member):

- Small x1: 0 of 482 samples re-searched in binary64 (0.000%), 0 near-threshold means fetched, exact CPU threshold: no
- Small x10: 0 of 482 samples re-searched in binary64 (0.000%), 0 near-threshold means fetched, exact CPU threshold: no
- Medium x1: 0 of 15202 samples re-searched in binary64 (0.000%), 0 near-threshold means fetched, exact CPU threshold: no
- Medium x10: 0 of 15202 samples re-searched in binary64 (0.000%), 0 near-threshold means fetched, exact CPU threshold: no
- Huge x1: 15 of 261634 samples re-searched in binary64 (0.006%), 0 near-threshold means fetched, exact CPU threshold: no
- Huge x10: 15 of 261634 samples re-searched in binary64 (0.006%), 0 near-threshold means fetched, exact CPU threshold: no
- Giant x1: 80 of 1325954 samples re-searched in binary64 (0.006%), 1 near-threshold means fetched, exact CPU threshold: no
- Giant x10: 80 of 1325954 samples re-searched in binary64 (0.006%), 1 near-threshold means fetched, exact CPU threshold: no

Raw JSON: results/2026-11-07-windows-exactfilters (`old-*` files are the wave-2 f32 builds in the same holds). The 7950X was shared with other agents' builds, so CPU lanes and GPU tails are noisy.

# GPU-resident point-cloud kNN vs CPU and Trueform (2026-10-21)

`GpuPreparedPointCloudQuery::prepare_knn(points, k)` returns the k (1..=32)
nearest samples per query (`gpu_pointcloud_knn.wgsl`). They are sorted by
(squared distance, index) as in `PointCloud::knn`. Distances are f32 here
and f64 on the CPU, so only neighbors within f32 rounding of each other may
swap. Rows stay resident: k (index, distance bits) pairs per query in caller
order, padded when the cloud has fewer than k samples. Wasm:
`GpuPointCloud.knn(xyz, k)`.

`GpuPreparedPointCloudKnnBatch::knn_resident_group(batches)` runs several
prepared batches (any clouds and k on one device) in one command buffer,
submission and fence. Every member keeps its own kernels and resident rows,
so the rows are bit-identical to `knn_resident` (test
`gpu_knn_group_matches_single_batches`); `download_all` reads every member
back in one round trip.

**Kernels.**
- *Throughput* (batches of at least 2^13 queries, i.e. whole-cloud searches
  such as normal estimation and statistical outliers): one thread per query
  (GPU_POINTCLOUD_NORMALS_SCREEN.md), except k ≥ 16 below 2^16 queries,
  which takes `knn_select` (Medium normals with 17 neighbors: 0.41 vs
  0.68 ms).
- *Lane kernel* (clouds under 2^12 points and k < 8): 8 lanes per query each
  search one subtree, with a sorted k-best list in registers (K is
  substituted into the shader). Pruning uses the minimum of the lanes' k-th
  distances.
- *Cooperative kernel* `knn_coop` (k < 8 from 2^12 points; was 2^16):
  16 threads share a frontier stack, each with its own k-best list.
- *Select kernel* `knn_select` (k ≥ 8): 16 threads share the frontier, and
  every sample within the bound joins one 64-entry candidate buffer per
  query, sorted (bitonic, constant bounds) and cut to k when it fills.
- Both cooperative kernels seed their pruning bound with **k samples of the
  subtree of k..2k samples that a near-first descent reaches**. The tree
  splits each node's tree-order range at its middle, so the descent tracks
  the range and the seed is a contiguous run loaded by all 16 threads; it
  replaced thread 0's serial search over about 2k nodes (Huge k=32 0.484 →
  0.454 ms, Giant k=1 0.277 → 0.255 ms, Small k=32 0.215 → 0.189 ms). A
  first version took the k samples centred on the near leaf instead; runs
  that straddle a high split made it 65 % slower on Giant k=8.
- A stack or buffer overflow re-runs the query in the lane kernel
  (FALLBACK_ONLY). An early exit for fallback groups without a flagged
  query was screened and gave no measurable gain (not kept).

Test `gpu_knn_matches_cpu_order` checks every rank's distance within 1e-5
of the CPU's and allows a different index only between neighbors within
that tolerance. Clouds: 24k with 500 exact duplicates (ties order by
index), 5 points (padding), 1,162 points (lane kernel) and 69k; k = 1, 4,
8 and 32; adapter and WebGPU-default limits. `gpu_knn_dx12` compiles
`knn`, `knn_coop` and `knn_select` through FXC for k = 1, 8, 16, 32.

## Competitor

Trueform 0.9.17 has point-cloud kNN (`tf::neighbor_search` with a
`tf::nearest_neighbors` buffer on a `tf::aabb_tree`, arity 4, leaf size 4,
as in Trueform's own kNN benchmark), so Trueform is the competitor. New
adapter `benchmarks/adapters/trueform-nonboolean/knn_bench.cpp`
(`trueform_knn_bench INPUT.knn COPIES SAMPLES`): TBB-parallel over the
queries with 16 threads, one tree per copy (built untimed), rows written to
a CPU array. It reads the screen's exact cloud, queries and CPU reference
(`CRATER_KNN_DUMP=path knn-gpu-screen SCALE 1 1 K`) and checks every
rank's distance against the CPU (0 mismatches in every cell). Built from an
isolated copy of the pinned source (revision 2c2c6b09). MeshLib only offers
the nearest sample (k = 1, `pointcloud_closest_parallel_4096`, matrix
fixtures with different queries: 0.07 / 0.15 / 0.30 / 0.58 ms median on
Small / Medium / Huge / Giant, `results/2026-09-03-windows-pointcloud-4f0169f`);
it is not repeated here.

Note on the workload: the 4,096 queries are uniform in [−1.2, 1.2]³ around
a unit sphere, so most lie inside it, where many samples are almost
equidistant. That makes every library's search long (Trueform Giant k=1
3.0 ms vs MeshLib's 0.58 ms on near-surface queries).

## Matrix (`knn-gpu-screen SCALE COPIES SAMPLES K`)

The cloud is the deformed sphere's vertices (Small 482, Medium 15,202, Huge
261,634, Giant 1,325,954 points), with 4,096 queries; ×10 means ten
independently prepared clouds. Lanes, all ending with the rows resident on
the GPU (Trueform's on the CPU):
- CPU: `PointCloud::knn_batch` (16 threads), upload of the rows, fence;
- GPU group: `knn_resident_group` over all members, one wait;
- GPU separate: each member's `knn_resident` submitted, then each waited;
- Trueform: as above, rows on the CPU (no upload).

100 samples (Huge ×10: 60, Giant ×10: 30), two lane orders, warmup of at
least 20 calls and 500 ms; the better round's distribution is reported.
p99 of 100 samples is the second largest. Timing ends before the
verification download. One-hit: the first call of round 0. The GPU
separate lane runs right after the CPU lane, so its one-hit includes the
4090's clock ramp after the idle GPU (up to ~7× slower); the group lane
follows it warm. Trueform's one-hit is the first call of a fresh process.
Other agents compiled on the same machine throughout, so single p99
outliers are noise from the shared CPU.

| Case | One-hit CPU / GPU / group / Trueform ms | CPU med / p95 / p99 ms | Trueform med / p95 / p99 ms | GPU group med / p95 / p99 ms | vs CPU (med, p95, p99) | vs Trueform (med, p95, p99) |
|---|---|---|---|---|---|---|
| K=1 small ×1 | 1.4 / 0.3 / 0.1 / 1.1 | 0.672 / 0.810 / 0.931 | 0.163 / 0.170 / 0.174 | 0.091 / 0.118 / 0.262 | 7.4x, 6.9x, 3.6x | 1.8x, 1.4x, 0.7x |
| K=1 small ×10 | 9.8 / 0.7 / 0.2 / 2.7 | 6.158 / 7.730 / 9.740 | 1.643 / 1.685 / 1.797 | 0.156 / 0.167 / 0.189 | 39.5x, 46.2x, 51.5x | 10.5x, 10.1x, 9.5x |
| K=1 medium ×1 | 1.8 / 0.4 / 0.1 / 0.5 | 0.884 / 1.038 / 1.131 | 0.435 / 0.454 / 0.481 | 0.108 / 0.167 / 1.763 | 8.2x, 6.2x, 0.6x | 4.0x, 2.7x, 0.3x |
| K=1 medium ×10 | 10.6 / 0.9 / 0.4 / 4.5 | 8.635 / 10.446 / 15.389 | 4.442 / 6.127 / 6.974 | 0.362 / 0.390 / 0.412 | 23.8x, 26.8x, 37.4x | 12.3x, 15.7x, 16.9x |
| K=1 huge ×1 | 1.8 / 0.4 / 0.2 / 1.3 | 1.449 / 1.667 / 3.284 | 1.112 / 1.166 / 1.175 | 0.163 / 0.204 / 0.249 | 8.9x, 8.2x, 13.2x | 6.8x, 5.7x, 4.7x |
| K=1 huge ×10 | 69.8 / 8.9 / 0.6 / 15.6 | 20.691 / 29.930 / 33.547 | 12.893 / 13.487 / 13.747 | 0.562 / 0.589 / 0.651 | 36.8x, 50.8x, 51.5x | 23.0x, 22.9x, 21.1x |
| K=1 giant ×1 | 7.0 / 0.6 / 0.3 / 4.1 | 3.394 / 4.508 / 5.186 | 3.031 / 3.225 / 3.314 | 0.251 / 0.262 / 0.355 | 13.5x, 17.2x, 14.6x | 12.1x, 12.3x, 9.3x |
| K=1 giant ×10 | 206.2 / 25.6 / 1.2 / 39.4 | 41.176 / 44.917 / 45.346 | 38.886 / 45.104 / 45.810 | 1.074 / 1.157 / 1.173 | 38.3x, 38.8x, 38.7x | 36.2x, 39.0x, 39.1x |
| K=4 small ×1 | 1.5 / 0.3 / 0.1 / 1.2 | 0.871 / 1.097 / 1.158 | 0.237 / 0.242 / 0.248 | 0.114 / 0.149 / 0.345 | 7.7x, 7.4x, 3.4x | 2.1x, 1.6x, 0.7x |
| K=4 small ×10 | 11.3 / 1.0 / 0.3 / 3.4 | 8.354 / 10.720 / 13.920 | 2.407 / 2.491 / 2.539 | 0.191 / 0.199 / 0.210 | 43.8x, 54.0x, 66.1x | 12.6x, 12.6x, 12.1x |
| K=4 medium ×1 | 1.8 / 0.4 / 0.2 / 0.6 | 1.113 / 1.294 / 1.304 | 0.485 / 0.499 / 0.522 | 0.143 / 0.149 / 0.150 | 7.8x, 8.7x, 8.7x | 3.4x, 3.3x, 3.5x |
| K=4 medium ×10 | 14.9 / 1.4 / 0.8 / 4.8 | 12.089 / 15.307 / 16.561 | 4.928 / 5.027 / 5.057 | 0.510 / 0.565 / 0.571 | 23.7x, 27.1x, 29.0x | 9.7x, 8.9x, 8.9x |
| K=4 huge ×1 | 2.5 / 0.4 / 0.2 / 1.4 | 1.871 / 2.284 / 3.514 | 1.257 / 1.327 / 1.350 | 0.213 / 0.230 / 0.241 | 8.8x, 9.9x, 14.6x | 5.9x, 5.8x, 5.6x |
| K=4 huge ×10 | 70.3 / 8.1 / 0.9 / 14.9 | 22.344 / 27.819 / 28.579 | 15.951 / 19.134 / 21.223 | 0.789 / 0.850 / 1.985 | 28.3x, 32.7x, 14.4x | 20.2x, 22.5x, 10.7x |
| K=4 giant ×1 | 7.2 / 0.7 / 0.4 / 4.7 | 3.469 / 4.131 / 6.165 | 3.682 / 3.836 / 3.903 | 0.354 / 0.386 / 0.406 | 9.8x, 10.7x, 15.2x | 10.4x, 9.9x, 9.6x |
| K=4 giant ×10 | 196.2 / 34.8 / 1.5 / 50.3 | 47.251 / 54.023 / 57.992 | 51.255 / 61.341 / 70.110 | 1.441 / 1.507 / 1.509 | 32.8x, 35.8x, 38.4x | 35.6x, 40.7x, 46.5x |
| K=8 small ×1 | 1.9 / 0.4 / 0.2 / 1.5 | 1.129 / 1.538 / 1.636 | 0.341 / 0.353 / 0.359 | 0.132 / 0.153 / 0.205 | 8.6x, 10.1x, 8.0x | 2.6x, 2.3x, 1.8x |
| K=8 small ×10 | 15.7 / 1.1 / 0.6 / 4.3 | 10.715 / 14.719 / 17.655 | 3.503 / 3.641 / 3.726 | 0.439 / 0.460 / 0.716 | 24.4x, 32.0x, 24.6x | 8.0x, 7.9x, 5.2x |
| K=8 medium ×1 | 2.1 / 0.4 / 0.2 / 0.7 | 1.429 / 1.752 / 5.157 | 0.587 / 0.607 / 0.620 | 0.182 / 0.229 / 0.257 | 7.9x, 7.6x, 20.1x | 3.2x, 2.6x, 2.4x |
| K=8 medium ×10 | 17.2 / 4.4 / 0.7 / 5.9 | 13.266 / 16.437 / 19.467 | 6.022 / 9.498 / 10.457 | 0.609 / 0.653 / 0.733 | 21.8x, 25.2x, 26.6x | 9.9x, 14.5x, 14.3x |
| K=8 huge ×1 | 5.3 / 0.6 / 2.0 / 1.6 | 2.296 / 2.671 / 3.519 | 1.421 / 1.488 / 1.535 | 0.284 / 0.304 / 0.313 | 8.1x, 8.8x, 11.2x | 5.0x, 4.9x, 4.9x |
| K=8 huge ×10 | 142.7 / 11.0 / 1.0 / 16.9 | 23.763 / 28.920 / 30.983 | 15.598 / 16.197 / 17.409 | 0.911 / 1.084 / 9.977 | 26.1x, 26.7x, 3.1x | 17.1x, 14.9x, 1.7x |
| K=8 giant ×1 | 8.2 / 0.7 / 0.5 / 4.7 | 3.614 / 4.195 / 8.333 | 4.106 / 5.224 / 6.783 | 0.373 / 0.385 / 0.391 | 9.7x, 10.9x, 21.3x | 11.0x, 13.6x, 17.3x |
| K=8 giant ×10 | 218.6 / 17.6 / 2.9 / 51.5 | 43.614 / 48.679 / 49.209 | 52.988 / 61.971 / 67.698 | 1.459 / 1.504 / 1.518 | 29.9x, 32.4x, 32.4x | 36.3x, 41.2x, 44.6x |
| K=16 small ×1 | 2.5 / 0.4 / 0.2 / 1.6 | 1.375 / 1.719 / 1.808 | 0.523 / 0.553 / 0.561 | 0.126 / 0.131 / 0.132 | 10.9x, 13.1x, 13.7x | 4.1x, 4.2x, 4.2x |
| K=16 small ×10 | 25.4 / 2.9 / 0.8 / 6.0 | 13.773 / 15.794 / 16.840 | 5.034 / 5.147 / 5.195 | 0.559 / 0.568 / 0.593 | 24.7x, 27.8x, 28.4x | 9.0x, 9.1x, 8.8x |
| K=16 medium ×1 | 2.8 / 0.5 / 0.3 / 0.8 | 1.612 / 1.903 / 2.070 | 0.764 / 0.782 / 0.809 | 0.204 / 0.217 / 0.232 | 7.9x, 8.8x, 8.9x | 3.7x, 3.6x, 3.5x |
| K=16 medium ×10 | 22.1 / 5.4 / 0.9 / 7.5 | 17.074 / 18.378 / 18.827 | 7.723 / 7.845 / 7.937 | 0.736 / 0.775 / 0.801 | 23.2x, 23.7x, 23.5x | 10.5x, 10.1x, 9.9x |
| K=16 huge ×1 | 3.5 / 0.6 / 0.5 / 1.7 | 2.400 / 2.744 / 2.805 | 1.635 / 1.711 / 1.741 | 0.298 / 0.306 / 0.309 | 8.1x, 9.0x, 9.1x | 5.5x, 5.6x, 5.6x |
| K=16 huge ×10 | 71.8 / 16.6 / 1.2 / 19.0 | 26.177 / 31.197 / 39.118 | 18.196 / 18.941 / 19.605 | 1.042 / 1.076 / 1.954 | 25.1x, 29.0x, 20.0x | 17.5x, 17.6x, 10.0x |
| K=16 giant ×1 | 9.5 / 0.8 / 0.5 / 6.2 | 4.446 / 5.324 / 9.699 | 4.549 / 4.745 / 6.228 | 0.438 / 0.471 / 0.477 | 10.1x, 11.3x, 20.3x | 10.4x, 10.1x, 13.1x |
| K=16 giant ×10 | 221.2 / 36.3 / 1.9 / 56.4 | 53.960 / 67.390 / 74.686 | 55.761 / 66.439 / 72.754 | 1.626 / 1.749 / 1.780 | 33.2x, 38.5x, 42.0x | 34.3x, 38.0x, 40.9x |
| K=32 small ×1 | 4.7 / 0.4 / 0.3 / 2.0 | 2.167 / 2.610 / 2.755 | 0.899 / 0.921 / 0.941 | 0.196 / 0.217 / 0.253 | 11.1x, 12.0x, 10.9x | 4.6x, 4.2x, 3.7x |
| K=32 small ×10 | 35.2 / 5.2 / 1.0 / 10.0 | 24.542 / 29.342 / 31.433 | 9.008 / 9.212 / 9.292 | 0.822 / 0.891 / 0.963 | 29.9x, 32.9x, 32.6x | 11.0x, 10.3x, 9.6x |
| K=32 medium ×1 | 5.2 / 0.6 / 0.4 / 1.2 | 3.249 / 4.023 / 5.509 | 1.175 / 1.197 / 1.224 | 0.327 / 0.376 / 0.431 | 9.9x, 10.7x, 12.8x | 3.6x, 3.2x, 2.8x |
| K=32 medium ×10 | 38.8 / 9.9 / 1.5 / 11.6 | 26.385 / 32.541 / 38.020 | 12.333 / 14.067 / 14.490 | 1.200 / 1.260 / 1.374 | 22.0x, 25.8x, 27.7x | 10.3x, 11.2x, 10.5x |
| K=32 huge ×1 | 14.9 / 0.9 / 0.6 / 2.4 | 4.599 / 5.267 / 5.776 | 2.214 / 2.332 / 2.522 | 0.460 / 0.498 / 0.541 | 10.0x, 10.6x, 10.7x | 4.8x, 4.7x, 4.7x |
| K=32 huge ×10 | 75.1 / 21.9 / 1.9 / 24.7 | 39.849 / 44.756 / 46.246 | 24.055 / 25.311 / 26.300 | 1.574 / 1.663 / 2.360 | 25.3x, 26.9x, 19.6x | 15.3x, 15.2x, 11.1x |
| K=32 giant ×1 | 10.6 / 1.0 / 0.8 / 6.7 | 7.002 / 8.608 / 9.824 | 5.800 / 5.966 / 6.198 | 0.694 / 0.712 / 0.730 | 10.1x, 12.1x, 13.5x | 8.4x, 8.4x, 8.5x |
| K=32 giant ×10 | 145.9 / 46.9 / 2.6 / 75.6 | 67.802 / 84.931 / 87.041 | 63.453 / 72.183 / 72.490 | 2.425 / 2.756 / 3.103 | 28.0x, 30.8x, 28.1x | 26.2x, 26.2x, 23.4x |

Raw JSON: `results/2026-10-21-windows-knn/` (`gpu/` from the screen at
commit 6a35d8a4, `trueform/` from `trueform_knn_bench`).

**GPU group vs separate submissions (×10).** One submission for all
members removes nine submissions and fences: 1.5–3.1× at the median.

| Case | GPU separate med / p95 / p99 ms | GPU group med / p95 / p99 ms | Group gain (med) |
|---|---|---|---:|
| K=1 small ×10 | 0.428 / 0.452 / 0.463 | 0.156 / 0.167 / 0.189 | 2.7x |
| K=1 medium ×10 | 0.681 / 0.707 / 0.815 | 0.362 / 0.390 / 0.412 | 1.9x |
| K=1 huge ×10 | 1.377 / 1.405 / 2.427 | 0.562 / 0.589 / 0.651 | 2.5x |
| K=1 giant ×10 | 2.474 / 2.502 / 2.503 | 1.074 / 1.157 / 1.173 | 2.3x |
| K=4 small ×10 | 0.592 / 0.629 / 0.680 | 0.191 / 0.199 / 0.210 | 3.1x |
| K=4 medium ×10 | 0.973 / 1.023 / 1.219 | 0.510 / 0.565 / 0.571 | 1.9x |
| K=4 huge ×10 | 1.860 / 1.904 / 2.806 | 0.789 / 0.850 / 1.985 | 2.4x |
| K=4 giant ×10 | 3.333 / 3.371 / 3.389 | 1.441 / 1.507 / 1.509 | 2.3x |
| K=8 small ×10 | 0.760 / 0.841 / 3.470 | 0.439 / 0.460 / 0.716 | 1.7x |
| K=8 medium ×10 | 1.311 / 1.408 / 1.707 | 0.609 / 0.653 / 0.733 | 2.2x |
| K=8 huge ×10 | 2.423 / 10.741 / 11.732 | 0.911 / 1.084 / 9.977 | 2.7x |
| K=8 giant ×10 | 3.693 / 3.747 / 3.760 | 1.459 / 1.504 / 1.518 | 2.5x |
| K=16 small ×10 | 0.901 / 0.909 / 0.912 | 0.559 / 0.568 / 0.593 | 1.6x |
| K=16 medium ×10 | 1.591 / 1.645 / 2.222 | 0.736 / 0.775 / 0.801 | 2.2x |
| K=16 huge ×10 | 2.745 / 2.770 / 2.784 | 1.042 / 1.076 / 1.954 | 2.6x |
| K=16 giant ×10 | 4.294 / 4.370 / 4.383 | 1.626 / 1.749 / 1.780 | 2.6x |
| K=32 small ×10 | 1.238 / 1.301 / 1.345 | 0.822 / 0.891 / 0.963 | 1.5x |
| K=32 medium ×10 | 2.525 / 2.623 / 3.598 | 1.200 / 1.260 / 1.374 | 2.1x |
| K=32 huge ×10 | 4.168 / 4.205 / 4.258 | 1.574 / 1.663 / 2.360 | 2.6x |
| K=32 giant ×10 | 6.533 / 6.816 / 7.613 | 2.425 / 2.756 / 3.103 | 2.7x |

**Reading.**
- *vs CPU* (`knn_batch` + upload): 7.4–13.5× at the median on ×1 and
  22–44× on ×10 (group), p95 at least 6.2× everywhere. The p99 cells below 5×
  (Small ×1 k=1/4, Medium ×1 k=1, Huge ×10 k=8) are single GPU-lane spikes
  of 0.2–10 ms while other agents compiled; their p95 is 6–33×.
- *vs Trueform*: every ×10 cell is 8–46× at the median and p95 (p99: 5.2×
  on Small ×10 k=8, and one 10 ms spike on Huge ×10 k=8), and Huge ×1 and
  Giant ×1 are 4.7–17×. Below 5×: **Small ×1** (0.7–4.6×, p99 spikes
  included) and **Medium ×1** (2.4–4.0×, apart from a k=1 p99 spike) for
  every k, and Huge ×1 k=1 p99 (4.7×), k=8 (4.9–5.0×) and k=32
  (4.7–4.8×).
- *Why Small and Medium ×1 stay below 5× vs Trueform:* one GPU batch costs a
  round trip of about 0.09 ms (Small k=1, 482 points: 0.091 ms, almost no
  work), while Trueform needs 0.16 ms (Small k=1) to 1.18 ms (Medium k=32)
  on 16 threads. 5× would need 0.03–0.24 ms, mostly at or below the floor;
  the Medium kernels add 0.02–0.24 ms of search over it. As a ×10 group the
  same work is 8–13× faster than Trueform.
- *One-hit:* the GPU separate lane's first call after the CPU lane runs on
  cold clocks (Giant ×10 k=32: 46.9 ms against 2.4 ms warm); warm, the
  group's first call is 0.1–2.9 ms. The CPU's first call (cold caches and
  thread pool) is 1.4–221 ms.

**Before this round** (2026-10-21 morning, commit 881b3dfc, separate
submissions, same screen, 60 samples): Medium ×1 k=1 0.150 ms (now
0.108), Small ×10 k=1 0.418 (0.156 grouped), Medium ×10 k=8 1.368
(0.609), Huge ×10 k=32 4.469 (1.574), Giant ×1 k=32 0.707 (0.694), Giant
×10 k=32 6.786 (2.425).


## Three-lane matrix (2026-11-07, branch gpu-w2/knn)

Same fixtures, queries, k and Trueform rows as the matrix below, with the
mandatory three lanes (labelled in the table):

1. **gpu-only** (GPU preview): x1 `knn_resident` (`gpu`), x10
   `knn_resident_group` (`gpu-group`); the clock stops at the fence and the
   rows stay on the GPU.
2. **gpu-cpu** (GPU->CPU emit, judged for the 5x verdict): every call
   computes and emits the full rows to host memory inside the clock, back
   to back: x1 `knn_resident` + `download_rows`, x10 the group +
   `download_all_rows` (new flat `GpuKnnRows`: one allocation per member,
   `row(q)` per query; the nested `download()` allocates one vector per
   query and cost 1-2 ms more on x10). No pipelining, so per-call =
   sustained.
3. **cpu-only**: `PointCloud::knn_batch` (16 threads), rows in host memory,
   no upload (the earlier `cpu-upload` lane added the upload).

Trueform rows end on the CPU (its adapter, unchanged files from
`results/2026-10-21-windows-knn/trueform`). GPU values: worse of two lane
orders; CPU: better; ratios use those. 60 samples (Huge x10: 40, Giant
x10: 20). About 15 other agents compiled and ran GPU work on the host
throughout; single p95/p99 values of a few ms are those spikes.

| Case | gpu-only med / p95 / p99 ms | gpu-cpu med / p95 / p99 ms | cpu-only med / p95 / p99 ms | Trueform med / p95 / p99 ms | gpu-only vs CPU / vs TF | gpu-cpu vs CPU / vs TF | One-hit ms gpu-only / gpu-cpu / cpu-only / TF |
|---|---|---|---|---|---|---|---|
| K=1 small x1 | 0.116 / 0.462 / 0.971 | 0.110 / 0.115 / 0.118 | 0.226 / 0.245 / 0.265 | 0.163 / 0.170 / 0.174 | 2.0 / 0.5 / 0.3 / 1.4 / 0.4 / 0.2 | 2.1 / 2.1 / 2.2 / 1.5 / 1.5 / 1.5 (x) | 1.00 / 0.15 / 0.28 / 1.06 |
| K=1 small x10 | 0.154 / 0.174 / 0.206 | 0.291 / 0.307 / 0.380 | 1.978 / 3.472 / 4.548 | 1.643 / 1.685 / 1.797 | 12.8 / 19.9 / 22.1 / 10.7 / 9.7 / 8.7 | 6.8 / 11.3 / 12.0 / 5.6 / 5.5 / 4.7 (x) | 0.40 / 0.42 / 3.87 / 2.70 |
| K=1 medium x1 | 0.123 / 0.133 / 2.038 | 0.142 / 0.157 / 0.167 | 0.467 / 0.509 / 0.534 | 0.435 / 0.454 / 0.481 | 3.8 / 3.8 / 0.3 / 3.5 / 3.4 / 0.2 | 3.3 / 3.2 / 3.2 / 3.1 / 2.9 / 2.9 (x) | 0.95 / 0.15 / 0.48 / 0.51 |
| K=1 medium x10 | 0.368 / 0.403 / 0.414 | 0.495 / 0.548 / 0.597 | 5.284 / 10.117 / 12.712 | 4.442 / 6.127 / 6.974 | 14.3 / 25.1 / 30.7 / 12.1 / 15.2 / 16.9 | 10.7 / 18.5 / 21.3 / 9.0 / 11.2 / 11.7 | 0.48 / 0.72 / 5.05 / 4.49 |
| K=1 huge x1 | 0.175 / 0.193 / 0.199 | 0.180 / 0.191 / 0.260 | 1.136 / 1.413 / 1.536 | 1.112 / 1.166 / 1.175 | 6.5 / 7.3 / 7.7 / 6.4 / 6.0 / 5.9 | 6.3 / 7.4 / 5.9 / 6.2 / 6.1 / 4.5 (x) | 1.02 / 0.27 / 1.09 / 1.26 |
| K=1 huge x10 | 0.576 / 0.818 / 1.473 | 0.699 / 0.720 / 0.815 | 13.406 / 15.358 / 15.461 | 12.893 / 13.487 / 13.747 | 23.3 / 18.8 / 10.5 / 22.4 / 16.5 / 9.3 | 19.2 / 21.3 / 19.0 / 18.4 / 18.7 / 16.9 | 0.78 / 0.83 / 16.57 / 15.64 |
| K=1 giant x1 | 0.257 / 0.280 / 0.354 | 0.265 / 0.287 / 2.510 | 2.726 / 3.210 / 3.271 | 3.031 / 3.225 / 3.314 | 10.6 / 11.4 / 9.2 / 11.8 / 11.5 / 9.4 | 10.3 / 11.2 / 1.3 / 11.4 / 11.2 / 1.3 (x) | 5.29 / 0.28 / 3.14 / 4.08 |
| K=1 giant x10 | 1.101 / 1.138 / 1.158 | 1.211 / 1.235 / 1.258 | 40.397 / 48.310 / 54.917 | 38.886 / 45.104 / 45.810 | 36.7 / 42.5 / 47.4 / 35.3 / 39.6 / 39.6 | 33.4 / 39.1 / 43.6 / 32.1 / 36.5 / 36.4 | 1.16 / 1.49 / 40.43 / 39.44 |
| K=4 small x1 | 0.144 / 0.172 / 0.298 | 0.186 / 0.203 / 0.276 | 0.420 / 0.665 / 0.756 | 0.237 / 0.242 / 0.248 | 2.9 / 3.9 / 2.5 / 1.6 / 1.4 / 0.8 | 2.3 / 3.3 / 2.7 / 1.3 / 1.2 / 0.9 (x) | 1.25 / 0.20 / 0.53 / 1.18 |
| K=4 small x10 | 0.255 / 0.510 / 0.721 | 0.823 / 1.054 / 1.396 | 4.880 / 6.152 / 6.925 | 2.407 / 2.491 / 2.539 | 19.1 / 12.1 / 9.6 / 9.4 / 4.9 / 3.5 | 5.9 / 5.8 / 5.0 / 2.9 / 2.4 / 1.8 (x) | 0.68 / 1.13 / 6.59 / 3.37 |
| K=4 medium x1 | 0.183 / 0.194 / 0.448 | 0.223 / 0.337 / 0.920 | 0.680 / 0.883 / 1.091 | 0.485 / 0.499 / 0.522 | 3.7 / 4.6 / 2.4 / 2.6 / 2.6 / 1.2 | 3.0 / 2.6 / 1.2 / 2.2 / 1.5 / 0.6 (x) | 1.25 / 0.30 / 1.53 / 0.64 |
| K=4 medium x10 | 0.534 / 0.769 / 2.225 | 1.035 / 1.173 / 2.631 | 5.687 / 6.300 / 7.175 | 4.928 / 5.027 / 5.057 | 10.7 / 8.2 / 3.2 / 9.2 / 6.5 / 2.3 | 5.5 / 5.4 / 2.7 / 4.8 / 4.3 / 1.9 (x) | 0.61 / 1.49 / 8.31 / 4.80 |
| K=4 huge x1 | 0.218 / 0.247 / 0.266 | 0.271 / 0.300 / 0.304 | 1.298 / 1.423 / 1.587 | 1.257 / 1.327 / 1.350 | 5.9 / 5.8 / 6.0 / 5.8 / 5.4 / 5.1 | 4.8 / 4.7 / 5.2 / 4.6 / 4.4 / 4.4 (x) | 1.31 / 0.29 / 1.37 / 1.42 |
| K=4 huge x10 | 0.805 / 0.841 / 0.855 | 1.311 / 1.670 / 2.386 | 17.681 / 20.657 / 22.049 | 15.951 / 19.134 / 21.223 | 22.0 / 24.6 / 25.8 / 19.8 / 22.7 / 24.8 | 13.5 / 12.4 / 9.2 / 12.2 / 11.5 / 8.9 | 0.88 / 1.58 / 16.27 / 14.93 |
| K=4 giant x1 | 0.392 / 0.476 / 0.752 | 0.424 / 0.450 / 0.561 | 2.908 / 3.425 / 3.485 | 3.682 / 3.836 / 3.903 | 7.4 / 7.2 / 4.6 / 9.4 / 8.1 / 5.2 | 6.9 / 7.6 / 6.2 / 8.7 / 8.5 / 7.0 | 7.29 / 0.43 / 3.40 / 4.69 |
| K=4 giant x10 | 1.496 / 5.984 / 7.100 | 1.975 / 2.250 / 2.269 | 44.950 / 57.764 / 61.048 | 51.255 / 61.341 / 70.110 | 30.1 / 9.7 / 8.6 / 34.3 / 10.3 / 9.9 | 22.8 / 25.7 / 26.9 / 26.0 / 27.3 / 30.9 | 1.50 / 2.52 / 50.51 / 50.30 |
| K=8 small x1 | 0.135 / 0.175 / 0.250 | 0.258 / 0.278 / 0.439 | 0.374 / 0.492 / 0.705 | 0.341 / 0.353 / 0.359 | 2.8 / 2.8 / 2.8 / 2.5 / 2.0 / 1.4 | 1.5 / 1.8 / 1.6 / 1.3 / 1.3 / 0.8 (x) | 0.92 / 0.29 / 0.89 / 1.45 |
| K=8 small x10 | 0.443 / 0.499 / 0.565 | 1.470 / 1.936 / 2.179 | 3.735 / 5.756 / 6.837 | 3.503 / 3.641 / 3.726 | 8.4 / 11.5 / 12.1 / 7.9 / 7.3 / 6.6 | 2.5 / 3.0 / 3.1 / 2.4 / 1.9 / 1.7 (x) | 0.65 / 1.96 / 10.81 / 4.32 |
| K=8 medium x1 | 0.186 / 0.199 / 0.280 | 0.289 / 0.302 / 0.322 | 0.626 / 0.773 / 0.791 | 0.587 / 0.607 / 0.620 | 3.4 / 3.9 / 2.8 / 3.2 / 3.0 / 2.2 | 2.2 / 2.6 / 2.5 / 2.0 / 2.0 / 1.9 (x) | 0.98 / 0.39 / 0.84 / 0.74 |
| K=8 medium x10 | 0.610 / 0.657 / 0.724 | 1.622 / 1.880 / 2.678 | 6.555 / 8.614 / 9.636 | 6.022 / 9.498 / 10.457 | 10.8 / 13.1 / 13.3 / 9.9 / 14.4 / 14.4 | 4.0 / 4.6 / 3.6 / 3.7 / 5.1 / 3.9 (x) | 0.72 / 2.02 / 7.33 / 5.87 |
| K=8 huge x1 | 0.281 / 0.341 / 0.360 | 0.362 / 0.390 / 2.098 | 1.584 / 1.909 / 2.019 | 1.421 / 1.488 / 1.535 | 5.6 / 5.6 / 5.6 / 5.1 / 4.4 / 4.3 | 4.4 / 4.9 / 1.0 / 3.9 / 3.8 / 0.7 (x) | 1.21 / 0.45 / 1.55 / 1.56 |
| K=8 huge x10 | 0.879 / 0.894 / 0.918 | 1.870 / 2.276 / 2.311 | 15.369 / 16.429 / 16.954 | 15.598 / 16.197 / 17.409 | 17.5 / 18.4 / 18.5 / 17.7 / 18.1 / 19.0 | 8.2 / 7.2 / 7.3 / 8.3 / 7.1 / 7.5 | 0.97 / 2.23 / 16.10 / 16.89 |
| K=8 giant x1 | 0.393 / 0.422 / 0.428 | 0.490 / 0.504 / 0.714 | 2.556 / 2.868 / 2.993 | 4.106 / 5.224 / 6.783 | 6.5 / 6.8 / 7.0 / 10.5 / 12.4 / 15.9 | 5.2 / 5.7 / 4.2 / 8.4 / 10.4 / 9.5 (x) | 6.70 / 0.55 / 2.39 / 4.68 |
| K=8 giant x10 | 1.454 / 1.493 / 1.493 | 2.594 / 2.815 / 2.920 | 36.151 / 39.693 / 40.771 | 52.988 / 61.971 / 67.698 | 24.9 / 26.6 / 27.3 / 36.5 / 41.5 / 45.3 | 13.9 / 14.1 / 14.0 / 20.4 / 22.0 / 23.2 | 1.50 / 3.01 / 37.99 / 51.50 |
| K=16 small x1 | 0.150 / 0.167 / 0.187 | 0.338 / 0.363 / 0.373 | 0.520 / 0.615 / 0.789 | 0.523 / 0.553 / 0.561 | 3.5 / 3.7 / 4.2 / 3.5 / 3.3 / 3.0 | 1.5 / 1.7 / 2.1 / 1.5 / 1.5 / 1.5 (x) | 0.79 / 0.38 / 1.13 / 1.58 |
| K=16 small x10 | 0.563 / 0.593 / 0.701 | 2.717 / 3.292 / 4.085 | 5.204 / 6.937 / 7.394 | 5.034 / 5.147 / 5.195 | 9.2 / 11.7 / 10.5 / 8.9 / 8.7 / 7.4 | 1.9 / 2.1 / 1.8 / 1.9 / 1.6 / 1.3 (x) | 0.72 / 3.50 / 7.74 / 6.01 |
| K=16 medium x1 | 0.210 / 0.223 / 0.259 | 0.412 / 0.528 / 2.983 | 0.817 / 0.892 / 1.059 | 0.764 / 0.782 / 0.809 | 3.9 / 4.0 / 4.1 / 3.6 / 3.5 / 3.1 | 2.0 / 1.7 / 0.4 / 1.9 / 1.5 / 0.3 (x) | 1.11 / 0.47 / 1.86 / 0.81 |
| K=16 medium x10 | 0.753 / 0.775 / 0.870 | 2.962 / 3.535 / 3.664 | 8.009 / 9.593 / 10.071 | 7.723 / 7.845 / 7.937 | 10.6 / 12.4 / 11.6 / 10.3 / 10.1 / 9.1 | 2.7 / 2.7 / 2.7 / 2.6 / 2.2 / 2.2 (x) | 0.92 / 3.74 / 10.74 / 7.49 |
| K=16 huge x1 | 0.310 / 0.326 / 0.347 | 0.501 / 0.526 / 0.577 | 1.614 / 1.835 / 2.077 | 1.635 / 1.711 / 1.741 | 5.2 / 5.6 / 6.0 / 5.3 / 5.2 / 5.0 | 3.2 / 3.5 / 3.6 / 3.3 / 3.3 / 3.0 (x) | 1.20 / 0.55 / 1.54 / 1.66 |
| K=16 huge x10 | 1.043 / 1.073 / 1.200 | 3.293 / 3.842 / 3.932 | 19.108 / 21.268 / 24.378 | 18.196 / 18.941 / 19.605 | 18.3 / 19.8 / 20.3 / 17.4 / 17.7 / 16.3 | 5.8 / 5.5 / 6.2 / 5.5 / 4.9 / 5.0 (x) | 1.19 / 3.91 / 20.39 / 19.05 |
| K=16 giant x1 | 0.443 / 0.458 / 0.553 | 0.657 / 0.704 / 0.758 | 2.887 / 3.095 / 3.354 | 4.549 / 4.745 / 6.228 | 6.5 / 6.8 / 6.1 / 10.3 / 10.4 / 11.3 | 4.4 / 4.4 / 4.4 / 6.9 / 6.7 / 8.2 (x) | 5.66 / 0.73 / 3.05 / 6.19 |
| K=16 giant x10 | 1.632 / 6.148 / 6.594 | 4.198 / 4.675 / 4.681 | 39.913 / 44.991 / 57.849 | 55.761 / 66.439 / 72.754 | 24.5 / 7.3 / 8.8 / 34.2 / 10.8 / 11.0 | 9.5 / 9.6 / 12.4 / 13.3 / 14.2 / 15.5 | 1.74 / 4.41 / 39.95 / 56.36 |
| K=32 small x1 | 0.177 / 0.186 / 0.196 | 0.680 / 0.709 / 2.347 | 1.014 / 1.334 / 1.690 | 0.899 / 0.921 / 0.941 | 5.7 / 7.2 / 8.6 / 5.1 / 4.9 / 4.8 | 1.5 / 1.9 / 0.7 / 1.3 / 1.3 / 0.4 (x) | 1.02 / 0.69 / 1.43 / 2.01 |
| K=32 small x10 | 0.828 / 0.904 / 1.046 | 5.990 / 8.368 / 9.153 | 8.306 / 10.432 / 14.329 | 9.008 / 9.212 / 9.292 | 10.0 / 11.5 / 13.7 / 10.9 / 10.2 / 8.9 | 1.4 / 1.2 / 1.6 / 1.5 / 1.1 / 1.0 (x) | 0.97 / 6.17 / 11.43 / 9.97 |
| K=32 medium x1 | 0.319 / 0.337 / 0.440 | 0.840 / 5.895 / 10.711 | 1.247 / 1.439 / 1.602 | 1.175 / 1.197 / 1.224 | 3.9 / 4.3 / 3.6 / 3.7 / 3.6 / 2.8 | 1.5 / 0.2 / 0.1 / 1.4 / 0.2 / 0.1 (x) | 1.12 / 0.86 / 1.63 / 1.21 |
| K=32 medium x10 | 1.211 / 1.273 / 1.387 | 6.704 / 8.208 / 9.238 | 13.095 / 16.019 / 17.928 | 12.333 / 14.067 / 14.490 | 10.8 / 12.6 / 12.9 / 10.2 / 11.0 / 10.4 | 2.0 / 2.0 / 1.9 / 1.8 / 1.7 / 1.6 (x) | 1.36 / 6.63 / 15.45 / 11.62 |
| K=32 huge x1 | 0.454 / 0.468 / 0.483 | 1.029 / 1.105 / 1.192 | 2.192 / 2.425 / 2.509 | 2.214 / 2.332 / 2.522 | 4.8 / 5.2 / 5.2 / 4.9 / 5.0 / 5.2 | 2.1 / 2.2 / 2.1 / 2.2 / 2.1 / 2.1 (x) | 1.36 / 1.04 / 2.64 / 2.41 |
| K=32 huge x10 | 1.606 / 1.633 / 1.767 | 7.048 / 8.058 / 9.837 | 24.778 / 27.082 / 30.234 | 24.055 / 25.311 / 26.300 | 15.4 / 16.6 / 17.1 / 15.0 / 15.5 / 14.9 | 3.5 / 3.4 / 3.1 / 3.4 / 3.1 / 2.7 (x) | 1.78 / 7.15 / 27.33 / 24.74 |
| K=32 giant x1 | 0.678 / 0.706 / 0.767 | 1.202 / 1.253 / 1.457 | 4.333 / 4.693 / 4.805 | 5.800 / 5.966 / 6.198 | 6.4 / 6.6 / 6.3 / 8.6 / 8.4 / 8.1 | 3.6 / 3.7 / 3.3 / 4.8 / 4.8 / 4.3 (x) | 6.48 / 1.21 / 3.69 / 6.71 |
| K=32 giant x10 | 2.372 / 2.450 / 2.488 | 7.671 / 7.869 / 7.959 | 53.231 / 59.295 / 59.735 | 63.453 / 72.183 / 72.490 | 22.4 / 24.2 / 24.0 / 26.8 / 29.5 / 29.1 | 6.9 / 7.5 / 7.5 / 8.3 / 9.2 / 9.1 | 2.60 / 7.77 / 60.10 / 75.55 |

Ratios are med / p95 / p99. "(x)" marks a cell in which some gpu-cpu ratio
(vs CPU or vs Trueform) is below 5x.

**Reading (lane 2, gpu-cpu, judged for 5x).**
- *At least 5x vs Trueform at the median:* k=1 on every x10 group and on
  Huge/Giant x1 (6.2x, 11.4x); k=4 on Huge/Giant x10 and Giant x1
  (8.7x); k=8 on Huge x10 (8.3x), Giant x1 (8.4x) and Giant x10 (20.4x);
  k=16 on Huge x10 (5.5x), Giant x1 (6.9x) and Giant x10 (13.3x); k=32
  on Giant x10 (8.3x). Single p99 cells below that (Huge x1 k=1 4.5x,
  Huge x1 k=8 0.7x, Medium x1 k=32) are one-sample spikes of 2-10 ms
  while other agents ran GPU work.
- *Below 5x:* Small and Medium x1 at every k (1.3-3.1x; the batch sits on
  the round trip of about 0.09 ms explained in the 2026-10-21 reading), Huge x1 for k >= 4 (4.6x,
  3.9x, 3.3x, 2.2x), the Small and Medium x10 groups for k >= 4
  (1.5-4.8x), Huge x10 k=32 (3.4x) and Giant x1 k=32 (4.8x).
- *Why the emit costs this much:* the rows are 8 bytes per neighbour
  (index, f32 squared distance), and the host link of this machine runs
  at PCIe Gen1 (about 3.3 GB/s readback). gpu-cpu minus gpu-only grows
  with k x queries x members: Huge x1 k=8 (262 KB) 0.08 ms, Huge x10
  k=32 (10.5 MB) 5.4 ms (7.05 vs 1.61 ms), Small x10 k=32 5.2 ms. The
  GPU search itself (lane 1) stays 7.9-36.5x ahead of Trueform on every
  x10 group and 4.9-11.8x on Huge/Giant x1.
- *Lane 1 (gpu-only, rows stay resident) vs Trueform:* at least 5x at the
  median on every x10 group (7.9-36.5x) and Huge/Giant x1 for k <= 16
  (5.1-11.8x); Huge x1 k=32 4.9x; Small/Medium x1 1.4-3.7x (round-trip
  floor) except Small x1 k=32 (5.1x).
- *vs the CPU fallback (lane 3):* gpu-cpu 1.5-3.3x on Small/Medium x1,
  2.1-10.3x on Huge/Giant x1 (at least 4.4x up to k=8), 5.5-33.4x on
  the x10 groups for k <= 4 and 3.5-13.9x on Huge/Giant x10 for k >= 8;
  Small/Medium x10 at k >= 8 1.4-4.0x.
- *One-hit:* the gpu-only x1 lane's first call follows the CPU lane and
  runs on idle clocks (Giant x1: 5.3-7.3 ms); the gpu-cpu lane's first
  call, after a GPU lane, is 0.15-7.8 ms.
- The point projection (`GpuPreparedPointCloudClosestBatch`, row 23) has
  its three-lane rows in GPU_QUERY_FINAL_MATRIX.md (op `pointcloud`).

**Rejected: index-only emit (2026-11-07).** An extra API
(`download_indices` / `download_all_indices`: a GPU pass compacts the
indices, half the bytes cross the host link; `with_distances` recomputes
the f32 squared distances on the CPU in parallel) was A/B'd against
`download_rows` in the same process (`knn-gpu-screen`, lanes `gpu-cpu`
vs `gpu-cpu-idx`, two runs, worse-round medians in ms; a test checked
identical indices and distances within 1e-5 relative):

| Case | gpu-only | gpu-cpu (`download_rows`) | gpu-cpu, index emit + CPU distances |
|---|---|---|---|
| Huge x1 k=4 | 0.217 / 0.218 | 0.291 / 0.269 | 0.412 / 0.424 |
| Huge x1 k=8 | 0.267 / 0.272 | 0.370 / 0.370 | 0.513 / 0.566 |
| Huge x1 k=32 | 0.490 / 0.466 | 1.039 / 0.985 | 1.163 / 1.116 |
| Medium x10 k=4 (group) | 0.563 / 0.520 | 1.001 / 1.315 | 2.425 / 2.593 |
| Medium x10 k=8 (group) | 0.611 / 0.598 | 1.892 / 2.029 | 3.403 / 3.349 |

The extra dispatch and the CPU gathers of the neighbour positions cost
more than the halved transfer saves (0.04 ms at Huge x1 k=8), so the
change was reverted. The rows emit stays the gpu-cpu path.

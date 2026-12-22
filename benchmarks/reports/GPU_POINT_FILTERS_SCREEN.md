# GPU point filters: voxel downsampling and exact-duplicate consolidation (2026-11-07)

Inventory row 24. `GpuPreparedVoxelDownsample` and
`GpuPreparedDuplicateConsolidation` (`crates/crater/src/gpu_point_filters.rs`)
return exactly the CPU results of `voxel_downsample` and
`consolidate_exact_duplicates`: the same errors, output order (each output's
lowest source), ascending source lists, f64 voxel cells and compensated f64
centroids (exact software binary64 in WGSL, `gpu_softf64.wgsl`). Samples are
uploaded once; a run keeps the source map, CSR rows, positions, cells and
representatives resident. `DuplicateNormalPolicy::WithinAngle` stays
CPU-only (platform `atan2`); an empty cloud returns the empty result for
every policy.

The radius- and statistical-outlier GPU paths of the same row have their own
docs, [GPU_RADIUS_OUTLIER_SCREEN.md](GPU_RADIUS_OUTLIER_SCREEN.md) and
[GPU_STATISTICAL_OUTLIER_SCREEN.md](GPU_STATISTICAL_OUTLIER_SCREEN.md); their
three-lane re-measure from this run is repeated at the end of this page.

## APIs per lane

| Lane | Voxels / duplicates call | Result |
|---|---|---|
| `gpu-only` | `downsample_resident` / `consolidate_resident`, then `wait_retain` | resident buffers (`source_to_output_buffer`, `offsets_buffer`, `sources_buffer`, `points_buffer`, `cells_or_normals_buffer`, `representatives_buffer`) |
| `gpu-cpu` | `download()` (voxels: after `downsample_emit`) | `GpuPointGroups` in host memory: CSR rows, source map, positions, representatives |
| `gpu-cpu-struct` | `download_voxels()` after `downsample_emit` / `download_duplicates()` after `consolidate_remap` | the CPU function's own result struct (one `Vec` of sources per output) |
| `gpu-cpu-remap` (duplicates) | `consolidate_remap`, then `download_remap_into(&mut GpuDuplicateRemap)` | source map, representatives (lowest sources) and positions in reused host buffers, the output of Trueform's `tf::cleaned` with index map |
| `cpu-only` | `voxel_downsample` / `consolidate_exact_duplicates` | CPU result |

## Host-facing emit in one round trip (2026-11-08, branch `gpu-w6/point-filters`)

Several `gpu-cpu` cells were below 5x because each emit paid a second GPU
round trip. The run's submission finished, then a status read, then a
separate copy submission and a map. The emits now record their readback
copy in the run's own submission. Outputs stay identical to the CPU's, bit
for bit: the same kept points, order, source lists and remaps.

- **`GpuPreparedVoxelDownsample::downsample_emit`** (voxel `gpu-cpu` and
  `gpu-cpu-struct`). The output count is not known when the run is
  recorded. The submission therefore copies:
  - the status;
  - every row source (one word per sample, a fixed size);
  - the offsets and centroids (or representatives) of as many outputs as
    the previous emit of this cloud returned, plus 1/16 and 16 slack (a
    quarter of the samples before the first emit).

  `download` and `download_voxels` then map once. Two cases fall back to
  the old status-then-copy download, with the same result:
  - a run with more outputs than were copied;
  - a run with voxels longer than 2048 samples, which the host finishes
    (`wait_retain` then drops the recorded copy, because finishing them
    reuses the readback).
- **`download_duplicates` after `consolidate_remap`** (duplicates
  `gpu-cpu-struct`). Below 131,072 samples the CPU struct is now built from
  the recorded remap emit, one map. One pass over the source map either
  opens an output's row at its first source (outputs are numbered by first
  occurrence) or appends to an earlier row. Every row is allocated once, at
  its final length, on the calling thread. Larger clouds keep the flat
  download.
- **`GpuPreparedRadiusCounts::count_emit`** (radius `gpu-cpu`, and the wasm
  `radiusCounts`). The counts' readback copy is recorded in the count
  submission, and `download` maps once.

The screens use these calls for the host-facing lanes.
`CRATER_SCREEN_LEGACY_EMIT=1` restores the earlier emits. Every
"before" row below is the base commit's binary (3b8fe309, legacy emit),
interleaved in the same lock hold as the "after" row.

**Tried and reverted: exact integer centroid sums.** Medium voxel
`gpu-only` (0.47 ms) is dominated by `represent_voxels`: FirstSource, which
skips the sums, ran in 0.18-0.22 ms, against 1.6 ms vs 0.29 ms at Huge.
- **Idea.** Members are f32 `m * 2^e`. When an axis' members span at most
  `29 - bitlen(count)` exponents, every f64 partial sum of the CPU's
  Neumaier loop is exact, so its total is the exact integer sum.
- **Result.** It was exact (tests passed, including the bound), but not
  faster, because the soft-f64 path stays in the shader. Same-hold A/B:
  - `gpu-only` Huge x1: 1.66 ms before, 1.81 ms after;
  - `gpu-only` Giant x1: 3.64 ms before, 3.95 ms after;
  - Medium: unchanged within noise.

  Reverted; the bound test stays.

### Before/after matrix

Lanes as in "APIs per lane". A row marked "before" is the same lane run by
the base binary (3b8fe309) with the earlier emit, in the same lock hold as
the row below it. The other rows are this branch, with medians the mean of
both lane orders. Lane subsets per hold:
- **Small and Medium:** two before/after pairs, in both run orders;
- **Huge and Giant:** one pair.

Columns and samples are as in the matrix below.

Where the CPU and Trueform rows come from:
- **Huge x10 and Giant x10:** the `cpu-only` and Trueform rows are the
  2026-11-07 matrix's. These holds measured only the GPU lanes, to fit
  three minutes.
- **Small voxels:** the "after" rows ran the build that still carried the
  reverted centroid-sum shader; its emit is the final one.
- **All other rows:** from these holds.

Voxel rows from Medium up, and every Huge x10 and Giant x10 row, are the
final build (`final/`); the rest is `matrix/`. The radius Giant x1
`cpu-only` row is the 2026-11-07 matrix's.

Exactness: every `gpu-cpu-struct` and `gpu-cpu-remap` emit of a run's last
sample equals the CPU result, and every radius `gpu-cpu` download equals the
CPU's counts. A mismatch aborts the screen, and no run aborted. The tests
check the new emits bit for bit, natively and with
`CRATER_GPU_LIMITS=webgpu-default`.

The machine was shared, with other agents compiling: CPU load was 74-90%
when the holds started.


### Voxel downsample (before/after)

| Case | Lane | One-hit ms | Median ms | p95 ms | p99 ms | Per call ms | vs CPU (med) |
|---|---|---|---|---|---|---|---|
| Small x1 | `cpu-only` | 0.029 | 0.015 | 0.020 | 0.020 | 0.015 | - |
| Small x1 | `gpu-only` before | 3.731 | 0.264 | 0.802 | 1.526 | 0.264 | 0.1x |
| Small x1 | `gpu-only` | 2.458 | 0.260 | 5.219 | 5.560 | 0.260 | 0.1x |
| Small x1 | `gpu-cpu` before | 0.330 | 0.332 | 0.583 | 0.775 | 0.332 | 0.0x |
| Small x1 | `gpu-cpu` | 0.403 | 0.254 | 0.434 | 13.0 | 0.254 | 0.1x |
| Small x1 | `gpu-cpu-struct` before | 0.355 | 0.331 | 0.623 | 2.336 | 0.331 | 0.0x |
| Small x1 | `gpu-cpu-struct` | 0.316 | 0.259 | 6.429 | 13.0 | 0.259 | 0.1x |
| Small x10 | `cpu-only` | 0.205 | 0.122 | 0.180 | 0.193 | 0.012 | - |
| Small x10 | `gpu-only` before | 3.565 | 1.613 | 2.053 | 4.287 | 0.161 | 0.1x |
| Small x10 | `gpu-only` | 3.348 | 1.443 | 1.546 | 3.960 | 0.144 | 0.1x |
| Small x10 | `gpu-cpu` before | 2.207 | 2.332 | 2.545 | 4.987 | 0.233 | 0.1x |
| Small x10 | `gpu-cpu` | 1.452 | 1.451 | 1.594 | 2.139 | 0.145 | 0.1x |
| Small x10 | `gpu-cpu-struct` before | 2.695 | 2.331 | 2.792 | 5.712 | 0.233 | 0.1x |
| Small x10 | `gpu-cpu-struct` | 1.496 | 1.470 | 1.600 | 3.754 | 0.147 | 0.1x |
| Medium x1 | `cpu-only` | 1.058 | 0.959 | 1.507 | 1.703 | 0.959 | - |
| Medium x1 | `gpu-only` before | 3.092 | 0.492 | 0.606 | 1.132 | 0.492 | 1.9x |
| Medium x1 | `gpu-only` | 3.116 | 0.460 | 0.477 | 0.495 | 0.460 | 2.1x |
| Medium x1 | `gpu-cpu` before | 0.673 | 0.593 | 0.608 | 0.631 | 0.593 | 1.6x |
| Medium x1 | `gpu-cpu` | 0.756 | 0.554 | 0.606 | 0.609 | 0.554 | 1.7x |
| Medium x1 | `gpu-cpu-struct` before | 0.720 | 0.655 | 0.921 | 1.334 | 0.655 | 1.5x |
| Medium x1 | `gpu-cpu-struct` | 0.677 | 0.570 | 0.615 | 0.626 | 0.570 | 1.7x |
| Medium x10 | `cpu-only` | 11.4 | 11.7 | 22.1 | 24.8 | 1.167 | - |
| Medium x10 | `gpu-only` before | 5.169 | 3.926 | 4.082 | 4.930 | 0.393 | 3.0x |
| Medium x10 | `gpu-only` | 6.197 | 3.920 | 4.402 | 5.823 | 0.392 | 3.0x |
| Medium x10 | `gpu-cpu` before | 5.339 | 5.336 | 6.188 | 8.897 | 0.534 | 2.2x |
| Medium x10 | `gpu-cpu` | 5.712 | 4.556 | 4.813 | 5.660 | 0.456 | 2.6x |
| Medium x10 | `gpu-cpu-struct` before | 5.875 | 5.966 | 7.139 | 9.996 | 0.597 | 2.0x |
| Medium x10 | `gpu-cpu-struct` | 5.033 | 5.043 | 5.462 | 6.966 | 0.504 | 2.3x |
| Huge x1 | `cpu-only` | 35.9 | 27.2 | 35.4 | 36.0 | 27.2 | - |
| Huge x1 | `gpu-only` before | 2.353 | 1.566 | 1.647 | 1.738 | 1.566 | 17.4x |
| Huge x1 | `gpu-only` | 2.609 | 1.703 | 2.135 | 2.573 | 1.703 | 16.0x |
| Huge x1 | `gpu-cpu` before | 4.413 | 3.491 | 4.068 | 4.992 | 3.491 | 7.8x |
| Huge x1 | `gpu-cpu` | 5.591 | 3.197 | 3.801 | 3.924 | 3.197 | 8.5x |
| Huge x1 | `gpu-cpu-struct` before | 4.929 | 5.096 | 7.024 | 14.4 | 5.096 | 5.3x |
| Huge x1 | `gpu-cpu-struct` | 6.172 | 4.668 | 6.061 | 6.587 | 4.668 | 5.8x |
| Huge x10 | `cpu-only` | 197.3 | 189.2 | 210.6 | 210.6 | 18.9 | - |
| Huge x10 | `gpu-only` before | 16.3 | 14.8 | 17.4 | 17.4 | 1.483 | 12.8x |
| Huge x10 | `gpu-only` | 16.7 | 15.0 | 15.9 | 15.9 | 1.498 | 12.6x |
| Huge x10 | `gpu-cpu` before | 31.1 | 32.5 | 35.8 | 35.8 | 3.251 | 5.8x |
| Huge x10 | `gpu-cpu` | 27.5 | 24.5 | 29.3 | 29.3 | 2.451 | 7.7x |
| Huge x10 | `gpu-cpu-struct` before | 57.0 | 57.3 | 88.9 | 88.9 | 5.728 | 3.3x |
| Huge x10 | `gpu-cpu-struct` | 36.1 | 37.4 | 81.1 | 81.1 | 3.743 | 5.1x |
| Giant x1 | `cpu-only` | 149.0 | 133.2 | 172.9 | 172.9 | 133.2 | - |
| Giant x1 | `gpu-only` before | 5.076 | 3.768 | 4.724 | 4.724 | 3.768 | 35.3x |
| Giant x1 | `gpu-only` | 4.758 | 3.692 | 3.969 | 3.969 | 3.692 | 36.1x |
| Giant x1 | `gpu-cpu` before | 16.7 | 10.6 | 17.2 | 17.2 | 10.6 | 12.6x |
| Giant x1 | `gpu-cpu` | 15.8 | 10.6 | 12.4 | 12.4 | 10.6 | 12.6x |
| Giant x1 | `gpu-cpu-struct` before | 17.2 | 17.8 | 27.0 | 27.0 | 17.8 | 7.5x |
| Giant x1 | `gpu-cpu-struct` | 17.1 | 15.5 | 25.0 | 25.0 | 15.5 | 8.6x |
| Giant x10 | `cpu-only` | 1150.4 | 1121.6 | 1244.2 | 1244.2 | 112.2 | - |
| Giant x10 | `gpu-only` before | 40.5 | 34.6 | 36.8 | 36.8 | 3.458 | 32.4x |
| Giant x10 | `gpu-only` | 39.9 | 34.5 | 34.6 | 34.6 | 3.447 | 32.5x |
| Giant x10 | `gpu-cpu` before | 112.3 | 102.9 | 107.2 | 107.2 | 10.3 | 10.9x |
| Giant x10 | `gpu-cpu` | 76.0 | 70.1 | 78.1 | 78.1 | 7.009 | 16.0x |
| Giant x10 | `gpu-cpu-struct` before | 183.9 | 176.4 | 248.2 | 248.2 | 17.6 | 6.4x |
| Giant x10 | `gpu-cpu-struct` | 104.3 | 116.2 | 283.3 | 283.3 | 11.6 | 9.6x |

### Exact duplicate consolidation (before/after)

| Case | Lane | One-hit ms | Median ms | p95 ms | p99 ms | Per call ms | vs CPU (med) | vs Trueform (med) |
|---|---|---|---|---|---|---|---|---|
| Small x1 | `cpu-only` | 0.059 | 0.046 | 0.051 | 0.150 | 0.046 | - | - |
| Small x1 | `gpu-only` | 1.052 | 0.184 | 0.702 | 0.892 | 0.184 | 0.3x | 0.08x |
| Small x1 | `gpu-cpu` | 0.412 | 0.279 | 0.374 | 0.495 | 0.279 | 0.2x | 0.05x |
| Small x1 | `gpu-cpu-struct` before | 5.119 | 0.287 | 0.368 | 0.374 | 0.287 | 0.2x | 0.05x |
| Small x1 | `gpu-cpu-struct` | 0.280 | 0.215 | 0.326 | 0.455 | 0.215 | 0.2x | 0.07x |
| Small x1 | `gpu-cpu-remap` | 0.210 | 0.202 | 0.342 | 1.010 | 0.202 | 0.2x | 0.07x |
| Small x1 | Trueform `tf::cleaned` | 0.501 | 0.015 | 0.020 | 0.021 | 0.015 | 3.1x | - |
| Small x10 | `cpu-only` | 0.465 | 0.430 | 0.446 | 0.648 | 0.043 | - | - |
| Small x10 | `gpu-only` | 2.358 | 0.882 | 1.162 | 4.778 | 0.088 | 0.5x | 0.21x |
| Small x10 | `gpu-cpu` | 2.223 | 1.763 | 2.215 | 3.885 | 0.176 | 0.2x | 0.10x |
| Small x10 | `gpu-cpu-struct` before | 3.014 | 1.884 | 2.963 | 4.703 | 0.188 | 0.2x | 0.10x |
| Small x10 | `gpu-cpu-struct` | 0.973 | 1.079 | 2.022 | 2.108 | 0.108 | 0.4x | 0.17x |
| Small x10 | `gpu-cpu-remap` | 0.985 | 0.899 | 1.133 | 3.235 | 0.090 | 0.5x | 0.20x |
| Small x10 | Trueform `tf::cleaned` | 0.491 | 0.183 | 0.244 | 0.298 | 0.018 | 2.3x | - |
| Medium x1 | `cpu-only` | 2.601 | 2.044 | 2.566 | 3.052 | 2.044 | - | - |
| Medium x1 | `gpu-only` | 3.584 | 0.220 | 0.393 | 0.405 | 0.220 | 9.3x | 0.95x |
| Medium x1 | `gpu-cpu` | 0.713 | 0.558 | 0.907 | 1.316 | 0.558 | 3.7x | 0.38x |
| Medium x1 | `gpu-cpu-struct` before | 14.1 | 1.107 | 14.5 | 39.5 | 1.107 | 1.8x | 0.19x |
| Medium x1 | `gpu-cpu-struct` | 0.675 | 0.393 | 0.533 | 0.588 | 0.393 | 5.2x | 0.53x |
| Medium x1 | `gpu-cpu-remap` | 0.346 | 0.277 | 0.489 | 0.595 | 0.277 | 7.4x | 0.76x |
| Medium x1 | Trueform `tf::cleaned` | 1.324 | 0.210 | 0.253 | 0.282 | 0.210 | 9.7x | - |
| Medium x10 | `cpu-only` | 20.5 | 22.0 | 25.6 | 27.2 | 2.202 | - | - |
| Medium x10 | `gpu-only` | 3.784 | 0.979 | 1.697 | 4.132 | 0.098 | 22.5x | 4.07x |
| Medium x10 | `gpu-cpu` | 7.900 | 7.007 | 17.0 | 27.1 | 0.701 | 3.1x | 0.57x |
| Medium x10 | `gpu-cpu-struct` before | 11.6 | 12.1 | 22.8 | 29.0 | 1.210 | 1.8x | 0.33x |
| Medium x10 | `gpu-cpu-struct` | 3.948 | 4.207 | 6.701 | 11.2 | 0.421 | 5.2x | 0.95x |
| Medium x10 | `gpu-cpu-remap` | 2.423 | 2.043 | 5.378 | 9.789 | 0.204 | 10.8x | 1.95x |
| Medium x10 | Trueform `tf::cleaned` | 9.366 | 3.985 | 6.786 | 9.527 | 0.398 | 5.5x | - |
| Huge x1 | `cpu-only` | 52.1 | 49.9 | 63.6 | 70.1 | 49.9 | - | - |
| Huge x1 | `gpu-only` | 1.374 | 0.274 | 0.396 | 2.893 | 0.274 | 182.0x | 17.75x |
| Huge x1 | `gpu-cpu` | 1.909 | 2.102 | 3.255 | 5.160 | 2.102 | 23.7x | 2.31x |
| Huge x1 | `gpu-cpu-struct` before | 9.966 | 5.542 | 9.123 | 13.2 | 5.542 | 9.0x | 0.88x |
| Huge x1 | `gpu-cpu-struct` | 5.936 | 5.315 | 10.1 | 11.5 | 5.315 | 9.4x | 0.91x |
| Huge x1 | `gpu-cpu-remap` | 1.746 | 1.188 | 3.752 | 6.804 | 1.188 | 42.0x | 4.09x |
| Huge x1 | Trueform `tf::cleaned` | 7.321 | 4.862 | 6.740 | 7.651 | 4.862 | 10.3x | - |
| Huge x10 | `cpu-only` | 396.2 | 389.9 | 416.0 | 416.0 | 39.0 | - | - |
| Huge x10 | `gpu-only` | 4.184 | 1.698 | 2.000 | 2.000 | 0.170 | 229.6x | 26.16x |
| Huge x10 | `gpu-cpu` | 19.6 | 18.2 | 21.2 | 21.2 | 1.820 | 21.4x | 2.44x |
| Huge x10 | `gpu-cpu-struct` before | 46.8 | 46.3 | 124.3 | 124.3 | 4.631 | 8.4x | 0.96x |
| Huge x10 | `gpu-cpu-struct` | 43.6 | 45.3 | 91.7 | 91.7 | 4.530 | 8.6x | 0.98x |
| Huge x10 | `gpu-cpu-remap` | 15.0 | 10.8 | 20.4 | 20.4 | 1.080 | 36.1x | 4.11x |
| Huge x10 | Trueform `tf::cleaned` | 56.2 | 44.4 | 45.8 | 45.8 | 4.442 | 8.8x | - |
| Giant x1 | `cpu-only` | 275.4 | 275.3 | 366.2 | 366.2 | 275.3 | - | - |
| Giant x1 | `gpu-only` | 9.370 | 0.565 | 0.618 | 0.618 | 0.565 | 487.6x | 68.04x |
| Giant x1 | `gpu-cpu` | 5.992 | 5.946 | 16.9 | 16.9 | 5.946 | 46.3x | 6.46x |
| Giant x1 | `gpu-cpu-struct` before | 24.9 | 24.8 | 78.7 | 78.7 | 24.8 | 11.1x | 1.55x |
| Giant x1 | `gpu-cpu-struct` | 28.2 | 25.1 | 80.7 | 80.7 | 25.1 | 11.0x | 1.53x |
| Giant x1 | `gpu-cpu-remap` | 4.215 | 3.317 | 12.5 | 12.5 | 3.317 | 83.0x | 11.58x |
| Giant x1 | Trueform `tf::cleaned` | 38.8 | 38.4 | 41.7 | 41.7 | 38.4 | 7.2x | - |
| Giant x10 | `cpu-only` | 2435.0 | 2338.0 | 2645.9 | 2645.9 | 233.8 | - | - |
| Giant x10 | `gpu-only` | 29.2 | 4.745 | 4.893 | 4.893 | 0.475 | 492.7x | 69.82x |
| Giant x10 | `gpu-cpu` | 62.5 | 72.0 | 91.0 | 91.0 | 7.204 | 32.5x | 4.60x |
| Giant x10 | `gpu-cpu-struct` before | 244.9 | 255.5 | 738.7 | 738.7 | 25.6 | 9.2x | 1.30x |
| Giant x10 | `gpu-cpu-struct` | 251.8 | 244.3 | 610.6 | 610.6 | 24.4 | 9.6x | 1.36x |
| Giant x10 | `gpu-cpu-remap` | 68.7 | 44.3 | 92.3 | 92.3 | 4.434 | 52.7x | 7.47x |
| Giant x10 | Trueform `tf::cleaned` | 333.3 | 331.3 | 348.5 | 348.5 | 33.1 | 7.1x | - |

### Radius-outlier counts (before/after)

| Case | Lane | One-hit ms | Median ms | p95 ms | p99 ms | Per call ms | vs CPU (med) |
|---|---|---|---|---|---|---|---|
| Small x1 | `cpu-only` | 0.196 | 0.059 | 0.194 | 0.287 | 0.059 | - |
| Small x1 | `cpu-upload` | 1.067 | 0.391 | 0.964 | 1.126 | 0.391 | 0.2x |
| Small x1 | `gpu-only` | 0.480 | 0.141 | 0.215 | 0.225 | 0.141 | 0.4x |
| Small x1 | `gpu-cpu` before | 0.684 | 0.158 | 0.194 | 0.196 | 0.158 | 0.4x |
| Small x1 | `gpu-cpu` | 0.164 | 0.135 | 0.155 | 2.095 | 0.135 | 0.4x |
| Small x10 | `cpu-only` | 0.719 | 0.586 | 1.498 | 6.259 | 0.059 | - |
| Small x10 | `cpu-upload` | 3.718 | 0.959 | 1.348 | 2.969 | 0.096 | 0.6x |
| Small x10 | `gpu-only` | 1.142 | 0.922 | 7.061 | 9.076 | 0.092 | 0.6x |
| Small x10 | `gpu-cpu` before | 3.348 | 1.583 | 14.4 | 21.1 | 0.158 | 0.4x |
| Small x10 | `gpu-cpu` | 0.939 | 0.873 | 7.754 | 9.804 | 0.087 | 0.7x |
| Medium x1 | `cpu-only` | 1.432 | 1.269 | 1.631 | 1.873 | 1.269 | - |
| Medium x1 | `cpu-upload` | 1.969 | 1.337 | 1.567 | 1.708 | 1.337 | 0.9x |
| Medium x1 | `gpu-only` | 0.510 | 0.277 | 0.330 | 2.446 | 0.277 | 4.6x |
| Medium x1 | `gpu-cpu` before | 0.950 | 0.293 | 0.469 | 0.690 | 0.293 | 4.3x |
| Medium x1 | `gpu-cpu` | 0.374 | 0.289 | 0.357 | 0.363 | 0.289 | 4.4x |
| Medium x10 | `cpu-only` | 21.4 | 15.2 | 28.7 | 30.7 | 1.521 | - |
| Medium x10 | `cpu-upload` | 21.7 | 16.9 | 21.9 | 23.7 | 1.692 | 0.9x |
| Medium x10 | `gpu-only` | 6.809 | 2.126 | 2.328 | 5.286 | 0.213 | 7.2x |
| Medium x10 | `gpu-cpu` before | 4.617 | 3.155 | 4.303 | 7.940 | 0.315 | 4.8x |
| Medium x10 | `gpu-cpu` | 2.313 | 2.316 | 2.638 | 8.222 | 0.232 | 6.6x |
| Huge x1 | `cpu-only` | 28.2 | 26.3 | 36.2 | 43.9 | 26.3 | - |
| Huge x1 | `cpu-upload` | 25.7 | 27.4 | 32.9 | 34.9 | 27.4 | 1.0x |
| Huge x1 | `gpu-only` | 3.397 | 1.166 | 1.347 | 1.511 | 1.166 | 22.6x |
| Huge x1 | `gpu-cpu` before | 2.577 | 1.711 | 2.289 | 2.603 | 1.711 | 15.4x |
| Huge x1 | `gpu-cpu` | 1.586 | 1.707 | 2.057 | 2.090 | 1.707 | 15.4x |
| Huge x10 | `cpu-only` | 234.9 | 224.5 | 244.8 | 244.8 | 22.5 | - |
| Huge x10 | `gpu-only` | 126.7 | 11.1 | 11.7 | 11.7 | 1.112 | 20.2x |
| Huge x10 | `gpu-cpu` before | 107.0 | 17.4 | 18.3 | 18.3 | 1.745 | 12.9x |
| Huge x10 | `gpu-cpu` | 15.3 | 14.9 | 15.3 | 15.3 | 1.491 | 15.1x |
| Giant x1 | `cpu-only` | 143.0 | 144.3 | 191.4 | 191.4 | 144.3 | - |
| Giant x1 | `gpu-only` | 14.6 | 4.291 | 4.571 | 4.571 | 4.291 | 33.6x |
| Giant x1 | `gpu-cpu` before | 17.1 | 6.869 | 8.764 | 8.764 | 6.869 | 21.0x |
| Giant x1 | `gpu-cpu` | 6.683 | 6.695 | 7.289 | 7.289 | 6.695 | 21.6x |
| Giant x10 | `cpu-only` | 1504.1 | 1699.4 | 5028.0 | 5028.0 | 169.9 | - |
| Giant x10 | `gpu-only` | 281.7 | 42.7 | 48.6 | 48.6 | 4.267 | 39.8x |
| Giant x10 | `gpu-cpu` before | 412.4 | 72.9 | 75.9 | 75.9 | 7.289 | 23.3x |
| Giant x10 | `gpu-cpu` | 61.3 | 63.1 | 66.2 | 66.2 | 6.306 | 27.0x |


**Reading.**
- **Voxels, recorded emit.** `gpu-cpu` is 7-35% faster from Small x10 up:
  - Medium x10: 5.34 to 4.56 ms (2.6x the CPU);
  - Huge x10: 32.5 to 24.5 ms (7.7x);
  - Giant x10: 102.9 to 70.1 ms (16.0x).

  `gpu-cpu-struct` follows: Huge x10 3.3x to 5.1x the CPU, Giant x10 6.4x
  to 9.6x. Medium stays at 1.7x (x1) and 2.3-2.6x (x10). `gpu-only` itself
  is only 2.1x (x1) and 3.0x (x10): the GPU run (soft-f64 centroids,
  0.46 ms) bounds Medium, not the emit.
- **Duplicates, struct.** The `gpu-cpu-struct` lane from the recorded remap
  is 2.8x faster at Medium:
  - x1: 1.107 to 0.393 ms (5.2x the CPU, 0.53x Trueform);
  - x10: 12.1 to 4.2 ms (5.2x the CPU, 0.95x Trueform).

  Huge and Giant keep the flat path: 0.9-1.0x Trueform at Huge, 1.4-1.5x
  at Giant. There, the CPU struct's one allocation per output dominates.
  `gpu-cpu-remap`, Trueform's own output, is 1.95x Trueform at Medium x10
  and 4.1-11.6x from Huge up.
- **Radius, `count_emit`.**
  - Medium x10: 3.16 to 2.32 ms (4.8x to 6.6x the CPU);
  - Huge x10: 17.4 to 14.9 ms;
  - Giant x10: 72.9 to 63.1 ms.

  Medium x1 stays at 4.4x (0.289 ms against 1.27 ms). `gpu-only` itself is
  0.277 ms (4.6x): the count pass and its fence bound it, not the emit.

## Changes in this wave

- **Duplicate remap emit** (`gpu-cpu-remap`). The flat `gpu-cpu` emit
  needs a second GPU round trip per call: a status read, then a pack and
  copy submission. It also rebuilds every CSR row on the host. Medium x10
  therefore emitted at 0.5x Trueform. `consolidate_remap` plus
  `download_remap_into` emit only what `tf::cleaned` returns: the source
  map, every output's lowest source and its position, decoded in parallel
  into buffers the caller reuses.
  - **Below 131,072 samples:** the run's own submission packs the source
    map at just enough bits per output index (`pack_remap`) and copies it,
    behind the status words, into the readback. The emit is then one map
    and no further round trip.
  - **Larger clouds:** after the run they download one head bit per sample
    plus every non-head's output (no rows, no row sources). There, fewer
    bytes beat the saved round trip.

  Interleaved A/B (`remap/ab3-*`, both lane orders, two runs) against the
  flat emit:
  - 1.5x faster at Small, 3.7x at Medium, 2.0-2.1x at Huge, 1.7-1.9x at
    Giant;
  - against Trueform: 1.2-2.2x at Medium (both A/B runs), 4.7-6.3x at Huge,
    9.9-12x at Giant.

  Recording the fixed-width map at every size was slower at Giant than
  the flat emit, even with reused buffers left uncleared (8.7-9.2 ms
  against 5.5-6.3 ms; `remap/ab2-*`). Hence the size switch. The very
  first version also cleared the reused buffers on every call
  (`remap/ab-*`).
  Tests check every mode against the CPU, including a reused buffer with
  stale contents, a `wait_retain` before the emit, 1, 70,000 and 140,000
  identical samples, and a cloud of more than 200,000 samples.
- **Large voxels no longer run on one GPU thread** (review finding, HIGH).
  `represent_voxels` summed every voxel sequentially in one invocation. One
  voxel holding 1,048,576 samples lost the device with `NearestToCentroid`
  and took 2.75 s with `Centroid`. Voxels with more than 2048 samples are now
  listed by `long_voxel_list`. `wait_retain` reads their rows back, finishes
  them on the host with the CPU's own `voxel_representative`, and patches the
  resident positions and representatives. Test
  `gpu_voxel_downsample_handles_huge_voxels` covers 1M samples in one voxel
  and a long voxel among short ones, for all three policies.
- **Hash probing is bounded.** At most `2 * mask + 64` probes run; an
  exhausted probe sets a status flag and `wait_retain` returns an error
  instead of hanging the GPU.
- **Download decode runs in parallel.** The packed duplicate form (head bits,
  non-head outputs, non-head row sources) is decoded on all cores:
  - head bits in 64k-sample chunks;
  - rows by binary-searched row-chunk bounds.

  Output pages therefore fault in on several threads. Giant duplicates flat
  emit, interleaved A/B on a loaded machine: 25.7-33.0 ms down to
  11.5-22.7 ms median.
- **The screen allocates with mimalloc**, as the matrix runner does, for
  every lane, competitor lanes excluded. Giant duplicates, interleaved:
  - CPU: 545 ms down to 277 ms;
  - flat emit: 9.0-14.8 ms down to 5.8-6.2 ms;
  - struct emit: 42-48 ms down to 23-29 ms.

  Voxel struct emit fell from 32 ms to 17 ms.
- Tried and reverted: a parallel atomic source-map build for the voxel rows
  path (Giant voxel flat emit 9.6-10.1 ms before, 10.6-11.0 ms after).

## Matrix (`point-filters-gpu-screen OP SCALE COPIES SAMPLES`)

Fixtures: the deformed sphere's vertex cloud (Small 32x16 up to Giant
1152x1152; Giant has 1,325,954 samples).
- **Voxel:** voxel size 3 average spacings, centroids.
- **Duplicates:** the cloud plus every fourth sample again (20% exact
  duplicates; Giant has 1,657,443 samples). Normals are ignored.

`xN` runs N independent clouds per sample.
- **GPU lanes:** every member's run is submitted, then each is waited or
  emitted. Emits therefore overlap later members' GPU work (pipelined). The
  per-call column is the median divided by N, the sustained per-call time.
- **Warmup:** at least 3 calls and 300 ms, then two lane orders.
- **Columns:** one-hit is the first call of round 0; the median is the mean
  of the two rounds' medians; p95/p99 are the larger of the two rounds.
- **Checks:** every `gpu-cpu-struct` output of the last sample must equal the
  CPU result.

**Trueform** (`trueform_point_clean_bench`) times `tf::cleaned(points,
tf::return_index_map)` on the same duplicate cloud (PTS1 export), with 16 TBB
threads. It emits unique points plus an index map in host memory, so its
counterpart is the `gpu-cpu` lane. Its partition equals the CPU partition
(`point-filters-gpu-screen check-trueform`). Trueform has no voxel
downsampling. The voxel lanes compare against the CPU fallback only.

Raw JSON: `results/2026-11-07-windows-filters/`. Development screen, not
certified matrix evidence. RTX 4090 on a PCIe Gen1 x16 link (about
3.3 GB/s readback), Ryzen 9 7950X, 16 rayon threads. Other agents compiled
during the runs, so CPU-side numbers carry load noise.

Samples per case: 40 (Small, Medium), 30/12 (Huge x1/x10), 12/5 (Giant x1/x10). One-hit is the very first call of a lane, cold.

## Results

Lane names are the three lanes. `gpu-cpu-struct` is a second `gpu-cpu` emit (the CPU result struct); radius adds `cpu-upload` (the CPU counts made resident).

### Voxel downsample

| Case | Lane | One-hit ms | Median ms | p95 ms | p99 ms | Per call ms | vs CPU (med) |
|---|---|---|---|---|---|---|---|
| Small x1 | `cpu-only` | 0.023 | 0.012 | 0.016 | 0.021 | 0.012 | - |
| Small x1 | `gpu-only` | 1.330 | 0.238 | 0.270 | 0.282 | 0.238 | 0.1x |
| Small x1 | `gpu-cpu` | 0.358 | 0.307 | 0.383 | 2.323 | 0.307 | 0.0x |
| Small x1 | `gpu-cpu-struct` | 0.368 | 0.306 | 0.363 | 0.417 | 0.306 | 0.0x |
| Small x10 | `cpu-only` | 0.142 | 0.119 | 0.127 | 0.152 | 0.012 | - |
| Small x10 | `gpu-only` | 4.141 | 1.619 | 1.897 | 3.687 | 0.162 | 0.1x |
| Small x10 | `gpu-cpu` | 2.415 | 2.322 | 2.635 | 4.603 | 0.232 | 0.1x |
| Small x10 | `gpu-cpu-struct` | 2.394 | 2.322 | 2.476 | 7.748 | 0.232 | 0.1x |
| Medium x1 | `cpu-only` | 0.881 | 0.807 | 0.944 | 1.083 | 0.807 | - |
| Medium x1 | `gpu-only` | 1.347 | 0.491 | 0.536 | 0.626 | 0.491 | 1.6x |
| Medium x1 | `gpu-cpu` | 0.681 | 0.625 | 0.696 | 0.724 | 0.625 | 1.3x |
| Medium x1 | `gpu-cpu-struct` | 0.745 | 0.673 | 0.753 | 0.783 | 0.673 | 1.2x |
| Medium x10 | `cpu-only` | 8.635 | 8.416 | 10.5 | 11.8 | 0.842 | - |
| Medium x10 | `gpu-only` | 5.733 | 3.991 | 4.120 | 8.705 | 0.399 | 2.1x |
| Medium x10 | `gpu-cpu` | 5.701 | 5.456 | 6.327 | 7.396 | 0.546 | 1.5x |
| Medium x10 | `gpu-cpu-struct` | 6.101 | 6.244 | 6.917 | 10.8 | 0.624 | 1.3x |
| Huge x1 | `cpu-only` | 21.0 | 20.2 | 24.8 | 25.6 | 20.2 | - |
| Huge x1 | `gpu-only` | 2.659 | 1.561 | 1.627 | 1.636 | 1.561 | 13.0x |
| Huge x1 | `gpu-cpu` | 3.344 | 3.280 | 3.502 | 3.756 | 3.280 | 6.2x |
| Huge x1 | `gpu-cpu-struct` | 5.634 | 4.635 | 5.249 | 6.413 | 4.635 | 4.4x |
| Huge x10 | `cpu-only` | 197.3 | 189.2 | 210.6 | 210.6 | 18.9 | - |
| Huge x10 | `gpu-only` | 59.4 | 15.3 | 16.0 | 16.0 | 1.534 | 12.3x |
| Huge x10 | `gpu-cpu` | 31.6 | 31.0 | 32.3 | 32.3 | 3.098 | 6.1x |
| Huge x10 | `gpu-cpu-struct` | 43.8 | 45.3 | 61.6 | 61.6 | 4.534 | 4.2x |
| Giant x1 | `cpu-only` | 111.9 | 115.5 | 133.8 | 133.8 | 115.5 | - |
| Giant x1 | `gpu-only` | 4.885 | 3.600 | 3.815 | 3.815 | 3.600 | 32.1x |
| Giant x1 | `gpu-cpu` | 10.0 | 10.6 | 27.6 | 27.6 | 10.6 | 10.9x |
| Giant x1 | `gpu-cpu-struct` | 21.9 | 15.2 | 22.6 | 22.6 | 15.2 | 7.6x |
| Giant x10 | `cpu-only` | 1150.4 | 1121.6 | 1244.2 | 1244.2 | 112.2 | - |
| Giant x10 | `gpu-only` | 39.9 | 34.4 | 34.5 | 34.5 | 3.440 | 32.6x |
| Giant x10 | `gpu-cpu` | 94.1 | 94.8 | 101.3 | 101.3 | 9.477 | 11.8x |
| Giant x10 | `gpu-cpu-struct` | 148.1 | 142.2 | 206.7 | 206.7 | 14.2 | 7.9x |

### Exact duplicate consolidation

| Case | Lane | One-hit ms | Median ms | p95 ms | p99 ms | Per call ms | vs CPU (med) | vs Trueform (med) |
|---|---|---|---|---|---|---|---|---|
| Small x1 | `cpu-only` | 0.060 | 0.046 | 0.051 | 0.058 | 0.046 | - | - |
| Small x1 | `gpu-only` | 1.072 | 0.189 | 0.228 | 0.354 | 0.189 | 0.2x | 0.1x |
| Small x1 | `gpu-cpu` | 0.369 | 0.301 | 0.353 | 0.726 | 0.301 | 0.2x | 0.1x |
| Small x1 | `gpu-cpu-struct` | 0.342 | 0.326 | 0.600 | 0.680 | 0.326 | 0.1x | 0.1x |
| Small x1 | Trueform `tf::cleaned` | 0.577 | 0.018 | 0.027 | 0.028 | 0.018 | 2.5x | - |
| Small x10 | `cpu-only` | 0.449 | 0.429 | 0.553 | 0.634 | 0.043 | - | - |
| Small x10 | `gpu-only` | 2.481 | 0.875 | 0.887 | 0.911 | 0.088 | 0.5x | 0.1x |
| Small x10 | `gpu-cpu` | 1.854 | 1.808 | 2.116 | 3.333 | 0.181 | 0.2x | 0.1x |
| Small x10 | `gpu-cpu-struct` | 1.819 | 1.859 | 2.108 | 3.868 | 0.186 | 0.2x | 0.1x |
| Small x10 | Trueform `tf::cleaned` | 0.494 | 0.106 | 0.152 | 0.162 | 0.011 | 4.0x | - |
| Medium x1 | `cpu-only` | 2.466 | 2.018 | 2.806 | 3.573 | 2.018 | - | - |
| Medium x1 | `gpu-only` | 1.329 | 0.226 | 0.258 | 0.443 | 0.226 | 8.9x | 1.4x |
| Medium x1 | `gpu-cpu` | 0.768 | 0.663 | 0.992 | 1.266 | 0.663 | 3.0x | 0.5x |
| Medium x1 | `gpu-cpu-struct` | 1.224 | 1.142 | 1.833 | 10.7 | 1.142 | 1.8x | 0.3x |
| Medium x1 | Trueform `tf::cleaned` | 1.679 | 0.310 | 0.420 | 0.547 | 0.310 | 6.5x | - |
| Medium x10 | `cpu-only` | 19.5 | 19.2 | 23.3 | 25.1 | 1.919 | - | - |
| Medium x10 | `gpu-only` | 2.522 | 0.948 | 1.290 | 3.543 | 0.095 | 20.2x | 2.9x |
| Medium x10 | `gpu-cpu` | 5.619 | 5.655 | 6.993 | 9.434 | 0.565 | 3.4x | 0.5x |
| Medium x10 | `gpu-cpu-struct` | 8.036 | 10.3 | 13.5 | 15.2 | 1.029 | 1.9x | 0.3x |
| Medium x10 | Trueform `tf::cleaned` | 5.098 | 2.735 | 3.108 | 3.308 | 0.274 | 7.0x | - |
| Huge x1 | `cpu-only` | 47.0 | 40.5 | 47.5 | 49.6 | 40.5 | - | - |
| Huge x1 | `gpu-only` | 1.104 | 0.239 | 0.257 | 0.325 | 0.239 | 169.5x | 17.9x |
| Huge x1 | `gpu-cpu` | 1.842 | 1.802 | 2.543 | 4.184 | 1.802 | 22.5x | 2.4x |
| Huge x1 | `gpu-cpu-struct` | 4.080 | 4.332 | 6.071 | 8.614 | 4.332 | 9.4x | 1.0x |
| Huge x1 | Trueform `tf::cleaned` | 8.566 | 4.271 | 4.444 | 4.524 | 4.271 | 9.5x | - |
| Huge x10 | `cpu-only` | 396.2 | 389.9 | 416.0 | 416.0 | 39.0 | - | - |
| Huge x10 | `gpu-only` | 15.9 | 1.950 | 3.429 | 3.429 | 0.195 | 199.9x | 22.7x |
| Huge x10 | `gpu-cpu` | 17.3 | 18.1 | 22.8 | 22.8 | 1.806 | 21.6x | 2.4x |
| Huge x10 | `gpu-cpu-struct` | 39.6 | 41.0 | 70.5 | 70.5 | 4.102 | 9.5x | 1.1x |
| Huge x10 | Trueform `tf::cleaned` | 51.3 | 44.2 | 45.9 | 45.9 | 4.418 | 8.8x | - |
| Giant x1 | `cpu-only` | 274.6 | 264.9 | 330.0 | 330.0 | 264.9 | - | - |
| Giant x1 | `gpu-only` | 5.434 | 0.587 | 0.607 | 0.607 | 0.587 | 451.6x | 91.1x |
| Giant x1 | `gpu-cpu` | 7.559 | 6.860 | 8.352 | 8.352 | 6.860 | 38.6x | 7.8x |
| Giant x1 | `gpu-cpu-struct` | 24.6 | 22.4 | 67.9 | 67.9 | 22.4 | 11.8x | 2.4x |
| Giant x1 | Trueform `tf::cleaned` | 46.8 | 53.4 | 60.8 | 60.8 | 53.4 | 5.0x | - |
| Giant x10 | `cpu-only` | 2435.0 | 2338.0 | 2645.9 | 2645.9 | 233.8 | - | - |
| Giant x10 | `gpu-only` | 96.8 | 11.2 | 23.6 | 23.6 | 1.118 | 209.1x | 23.9x |
| Giant x10 | `gpu-cpu` | 48.6 | 59.0 | 68.0 | 68.0 | 5.905 | 39.6x | 4.5x |
| Giant x10 | `gpu-cpu-struct` | 221.7 | 230.5 | 467.5 | 467.5 | 23.0 | 10.1x | 1.2x |
| Giant x10 | Trueform `tf::cleaned` | 273.6 | 266.9 | 275.3 | 275.3 | 26.7 | 8.8x | - |

### Radius-outlier neighbor counts

| Case | Lane | One-hit ms | Median ms | p95 ms | p99 ms | Per call ms | vs CPU (med) |
|---|---|---|---|---|---|---|---|
| Small x1 | `cpu-only` | 0.154 | 0.077 | 0.236 | 0.290 | 0.077 | - |
| Small x1 | `cpu-upload` | 1.218 | 0.240 | 0.332 | 0.390 | 0.240 | 0.3x |
| Small x1 | `gpu-only` | 0.420 | 0.152 | 0.177 | 0.312 | 0.152 | 0.5x |
| Small x1 | `gpu-cpu` | 0.299 | 0.128 | 0.148 | 0.163 | 0.128 | 0.6x |
| Small x10 | `cpu-only` | 0.634 | 0.579 | 1.468 | 1.611 | 0.058 | - |
| Small x10 | `cpu-upload` | 3.087 | 0.994 | 1.961 | 2.144 | 0.099 | 0.6x |
| Small x10 | `gpu-only` | 1.418 | 0.776 | 1.000 | 3.361 | 0.078 | 0.7x |
| Small x10 | `gpu-cpu` | 1.393 | 1.391 | 2.470 | 4.716 | 0.139 | 0.4x |
| Medium x1 | `cpu-only` | 1.623 | 1.388 | 2.342 | 4.069 | 1.388 | - |
| Medium x1 | `cpu-upload` | 2.510 | 1.527 | 1.988 | 3.962 | 1.527 | 0.9x |
| Medium x1 | `gpu-only` | 0.494 | 0.250 | 0.276 | 0.361 | 0.250 | 5.6x |
| Medium x1 | `gpu-cpu` | 0.435 | 0.287 | 0.445 | 1.078 | 0.287 | 4.8x |
| Medium x10 | `cpu-only` | 12.5 | 14.4 | 20.0 | 23.2 | 1.443 | - |
| Medium x10 | `cpu-upload` | 18.0 | 17.2 | 31.6 | 42.6 | 1.717 | 0.8x |
| Medium x10 | `gpu-only` | 2.374 | 1.924 | 2.063 | 2.672 | 0.192 | 7.5x |
| Medium x10 | `gpu-cpu` | 2.963 | 2.862 | 3.374 | 7.510 | 0.286 | 5.0x |
| Huge x1 | `cpu-only` | 23.7 | 22.6 | 24.1 | 24.3 | 22.6 | - |
| Huge x1 | `cpu-upload` | 24.5 | 23.2 | 24.2 | 24.3 | 23.2 | 1.0x |
| Huge x1 | `gpu-only` | 3.222 | 1.092 | 1.224 | 1.315 | 1.092 | 20.7x |
| Huge x1 | `gpu-cpu` | 1.642 | 1.579 | 1.659 | 1.667 | 1.579 | 14.3x |
| Huge x10 | `cpu-only` | 234.9 | 224.5 | 244.8 | 244.8 | 22.5 | - |
| Huge x10 | `cpu-upload` | 273.6 | 225.0 | 254.0 | 254.0 | 22.5 | 1.0x |
| Huge x10 | `gpu-only` | 37.5 | 10.3 | 11.9 | 11.9 | 1.034 | 21.7x |
| Huge x10 | `gpu-cpu` | 16.0 | 16.3 | 17.8 | 17.8 | 1.634 | 13.7x |
| Giant x1 | `cpu-only` | 143.0 | 144.3 | 191.4 | 191.4 | 144.3 | - |
| Giant x1 | `cpu-upload` | 164.8 | 147.5 | 183.7 | 183.7 | 147.5 | 1.0x |
| Giant x1 | `gpu-only` | 13.7 | 4.147 | 4.683 | 4.683 | 4.147 | 34.8x |
| Giant x1 | `gpu-cpu` | 6.748 | 6.560 | 7.007 | 7.007 | 6.560 | 22.0x |
| Giant x10 | `cpu-only` | 1504.1 | 1699.4 | 5028.0 | 5028.0 | 169.9 | - |
| Giant x10 | `cpu-upload` | 1818.3 | 1666.9 | 1815.9 | 1815.9 | 166.7 | 1.0x |
| Giant x10 | `gpu-only` | 143.9 | 41.0 | 43.7 | 43.7 | 4.099 | 41.5x |
| Giant x10 | `gpu-cpu` | 67.8 | 68.9 | 69.6 | 69.6 | 6.887 | 24.7x |

### Statistical-outlier classification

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

## Reading

**Voxel downsampling.**
- `gpu-only`: 12-33x the CPU from Huge up.
- `gpu-cpu`: 6.1-11.8x (flat groups) and 4.2-7.9x (struct) from Huge up.
- Medium: 1.2-2.1x.
- Small: one GPU round trip (0.2-0.3 ms) against a 12 µs CPU call.

Readback bound: Giant `gpu-cpu` moves the CSR rows and centroids (8.7 MB, about 2.6 ms at Gen1) and rebuilds the source map on the host, 9.5-10.6 ms per call against 3.4-3.6 ms resident.

**Duplicate consolidation.**
- `gpu-only`: 9-450x the CPU and 1.4-91x Trueform from Medium up.
- Flat `gpu-cpu`: 2.4-7.8x Trueform from Huge up, but 0.5x at Medium (a second round trip per call). The remap emit below fixes Medium.
- `gpu-cpu-struct`: 1.0-2.4x Trueform from Huge up. It allocates one source list per output, as the CPU struct does.

**Radius counts.**
- `gpu-only`: 5.6-42x the CPU from Medium up.
- `gpu-cpu` (counts downloaded): 4.8-25x.

**Statistical outliers.**
- `gpu-only`: 20-74x from Medium up.
- `gpu-cpu`: 19-63x, a classification of a few bytes per sample.

**Below 5x on the host-facing lane, and why** (updated 2026-11-08, see
"Host-facing emit in one round trip" above):
- **Small cells:** launch and round-trip bound.
- **Medium voxels:** 1.7x (x1) and 2.3-2.6x (x10) after the recorded emit,
  up from 1.5x and 2.0-2.2x. The GPU run itself, the soft-f64 compensated
  centroids in `represent_voxels`, is 0.46 ms, against a 0.96 ms CPU call.
  The emit no longer dominates.
- **Medium radius x1:** 4.4x. `gpu-only` is 0.277 ms (4.6x), so the count
  pass bounds it, not the emit. x10 rose from 4.8x to 6.6x.
- **Duplicates `gpu-cpu-struct` against Trueform:**
  - Medium: 0.53x (x1) and 0.95x (x10), up from 0.19x and 0.33x;
  - Huge: 0.9-1.0x;
  - Giant: 1.4-1.5x.

  The CPU struct's one allocation per output remains. Trueform's own
  output form, `gpu-cpu-remap`, is ahead from Medium x10 up.

## Duplicate remap emit vs flat `gpu-cpu` and Trueform (A/B)

`POINT_FILTERS_SCREEN_LANES=gpu-cpu,gpu-cpu-remap point-filters-gpu-screen duplicates SCALE COPIES SAMPLES` with the final hybrid, then `trueform_point_clean_bench` on the same cloud, all in one lock hold, twice (`remap/ab3-*`, `remap/tf3-*`). The ranges cover both lane orders of both runs; ratios use the means. Every remap emit of a run's last sample equals the CPU's `source_to_output`, `representative_source`s and `points`.

| Case | `gpu-cpu` flat groups ms | `gpu-cpu-remap` ms | Trueform `tf::cleaned` ms | remap vs flat | remap vs Trueform |
|---|---|---|---|---|---|
| Small x1 | 0.264-0.378 | 0.170-0.290 | 0.018-0.020 | 1.48x | 0.09x |
| Medium x1 | 0.614-1.682 | 0.240-0.321 | 0.364-0.647 | 3.73x | 1.78x |
| Medium x10 | 6.832-9.610 | 2.025-2.263 | 2.589-4.678 | 3.72x | 1.68x |
| Huge x1 | 2.075-2.564 | 1.086-1.270 | 4.900-5.915 | 2.01x | 4.66x |
| Huge x10 | 19.9-30.1 | 10.1-12.4 | 49.7-92.9 | 2.10x | 6.34x |
| Giant x1 | 5.550-8.544 | 3.394-4.347 | 34.7-58.4 | 1.86x | 12.24x |
| Giant x10 | 58.6-77.8 | 37.5-38.8 | 356.3-394.6 | 1.70x | 9.86x |

Small stays round-trip bound (0.17-0.29 ms against Trueform's 15-20 µs). The machine was busier during this hold than during the matrix (Trueform Medium x10 at 2.6-4.7 ms). The earlier run (`remap/ab2-*`) gives Medium x10 at 1.4-1.5 ms against Trueform's 3.1-3.2 ms.

Raw JSON: `results/2026-11-07-windows-filters/`:
- `matrix/`: this matrix, with the radius and statistical screens;
- `remap/`: the remap A/B.

Development screen, not certified matrix evidence.

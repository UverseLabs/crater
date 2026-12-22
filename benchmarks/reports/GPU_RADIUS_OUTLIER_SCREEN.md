# GPU-resident radius-outlier neighbor counts vs CPU (2026-10-10)

> **Current state (2026-11-07):** the counts are exact, equal to the CPU bit for bit; see [Exact counts](#exact-counts-2026-11-07-wave-3-branch-gpu-w3exactfilters). The f32 tolerance described below is history.
>
> **2026-11-08 (`gpu-w6/point-filters`):** `count_emit(radius)` records the counts' readback copy in the count submission, so `download()` is one map, with no second round trip. The `gpu-cpu` lane, `radius-gpu-screen`, and the wasm `radiusCounts` use it. Same-hold A/B against the base binary:
> - Medium x10: 3.16 to 2.32 ms (4.8x to 6.6x the CPU);
> - Huge x10: 17.4 to 14.9 ms;
> - Giant x10: 72.9 to 63.1 ms;
> - Medium x1: unchanged at 0.29 ms (4.4x), bound by the count pass itself (`gpu-only` 0.277 ms).
>
> Tables: [GPU_POINT_FILTERS_SCREEN.md](GPU_POINT_FILTERS_SCREEN.md#radius-outlier-counts-beforeafter).

`GpuPreparedPointCloudQuery::prepare_radius_counts()` counts, for every sample
of a prepared cloud, the other samples within a radius
(`gpu_pointcloud_radius.wgsl`). This is `neighbor_counts` of
`PreparedPointCloudFilters::classify_radius_outliers`: duplicates count, and
the sample itself does not. A sample is a radius outlier when its count is
below the minimum. Every cloud sample is its own query, read from the
resident ordered points, so a call uploads only the radius. Wasm:
`GpuPointCloud.radiusCounts(radius)`.

Distances are f32 (f64 on the CPU), so a neighbor within f32 rounding of the
radius may count differently. Test `gpu_radius_counts_match_cpu` (69k
samples plus 200 exact duplicates and an isolated sample; radius 0, 0.003,
0.0171 and 0.05) allows at most one differing count per 10,000. It passes at
adapter and WebGPU-default limits.

## Matrix (`radius-gpu-screen SCALE COPIES SAMPLES`)

The cloud is the deformed sphere's vertices, with the radius at 2.5 average
spacings (about 20 neighbors). The CPU lane is
`PreparedRadiusOutlierQuery::classify` (grid prepared once per member, the
fastest repeated CPU path) plus upload of the counts plus a fence. The GPU
lane submits every member's pass and waits for each. 60 samples, both lane
orders, warmup of at least 20 calls and 500 ms. Timing ends before the
verification download.

| Case | First CPU / GPU ms | CPU med / p95 / p99 ms | GPU med / p95 / p99 ms | CPU / GPU (med, p95, p99) |
|---|---|---|---|---|
| Small ×1 | 0.8 / 0.3 | 0.176 / 0.203 / 0.210 | 0.121 / 0.349 / 3.422 | 1.5×, 0.6×, 0.1× |
| Small ×10 | 2.7 / 1.0 | 0.678 / 0.821 / 2.546 | 0.759 / 0.802 / 2.647 | 0.9×, 1.0×, 1.0× |
| Medium ×1 | 2.4 / 0.4 | 1.050 / 1.149 / 1.356 | 0.234 / 0.261 / 0.795 | 4.5×, 4.4×, 1.7× |
| Medium ×10 | 11.1 / 2.2 | 9.952 / 10.196 / 11.511 | 1.862 / 1.873 / 2.957 | 5.3×, 5.4×, 3.9× |
| Huge ×1 | 18.1 / 1.3 | 18.423 / 19.613 / 20.010 | 1.079 / 1.213 / 4.393 | 17.1×, 16.2×, 4.6× |
| Huge ×10 | 193.2 / 38.5 | 186.006 / 190.141 / 193.786 | 10.274 / 10.606 / 13.939 | 18.1×, 17.9×, 13.9× |
| Giant ×1 | 101.9 / 13.8 | 102.408 / 105.788 / 108.006 | 4.053 / 4.366 / 8.990 | 25.3×, 24.2×, 12.0× |
| Giant ×10 | 1186.6 / 121.9 | 1033.608 / 1088.443 / 1101.660 | 39.978 / 44.017 / 46.055 | 25.9×, 24.7×, 23.9× |


**Reading.**
- *Huge and Giant:* 17–26× at median and p95.
- *Medium:* 4.4–5.4×.
- *Small:* launch bound.
- *p99:* several cells are single GPU-lane spikes of 3–9 ms, for example
  Small ×1 at 3.4 ms against a 0.12 ms median.


## Three-lane re-measure (2026-11-07)

Re-measured after the D3D12-fallback fix (d3eb6ccb), with one lane per
mode (`radius-gpu-screen SCALE COPIES SAMPLES`, 40 samples for Small and
Medium, 30/12 for Huge x1/x10, 12/5 for Giant x1/x10, warmup of at least 20 calls and 500 ms, two lane
orders; one-hit is a lane's first call, cold):

- `cpu-only`: `PreparedRadiusOutlierQuery::classify`, counts in host memory;
- `cpu-upload`: the same, then the counts uploaded and waited (the old CPU
  lane of the table above);
- `gpu-only`: `count_resident(radius)`, then waited (counts resident; the
  clock stops at the fence);
- `gpu-cpu`: `count_resident(radius)`, then `download()` (counts in host
  memory, the explicit GPU→CPU emit). Members are submitted before the
  first download, so downloads overlap later members' passes.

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

`gpu-cpu` is 4.8–5.0× the CPU at Medium and 14–25× from Huge up; `gpu-only`
5.6–42×. Small stays launch bound. Giant ×10 `cpu-only` p95 (5.0 s) is one
load spike from other agents' builds. Raw JSON:
`results/2026-11-07-windows-filters/matrix/radius-*.json`; the voxel and
duplicate rows of inventory row 24 are in
[GPU_POINT_FILTERS_SCREEN.md](GPU_POINT_FILTERS_SCREEN.md).

## Exact counts (2026-11-07, wave 3, branch `gpu-w3/exactfilters`)

The GPU counts now equal the CPU's `classify_radius_outliers` counts bit for
bit (the audit's row 24b: tolerance only before). The CPU rule is binary64:
a sample counts when `((dx*dx + dy*dy) + dz*dz) <= radius * radius` with
`dx = f64(q.x) - f64(p.x)`; at radius 0 the CPU's exact-key index counts
samples with the same coordinate bits (so `-0.0` and `0.0` differ).

- **Certified f32 screen.** The shader's f32 squared distance (a point or a
  box) is within 2^-20 relative plus 2^-120 absolute of the exact value in
  any evaluation order, with or without fused multiply-add and with
  subnormals flushed; the CPU's binary64 value is within 2^-50. The host
  widens the binary64 r^2 by 2^-19 relative and 2^-120 absolute into two
  f32 thresholds: a pair at or below `t_in` is inside, above `t_out` is
  outside, and boxes prune only above `t_out`.
- **Exact recheck.** A pair between the thresholds is recomputed in software
  binary64 (`gpu_softf64.wgsl`), in the CPU's operation order, and compared
  with the binary64 r^2 bits. The claim that the f32 inputs make the sum of
  squares exact does not hold in general: the differences and squares are
  exact in binary64, but the two additions can round, so the GPU reproduces
  the CPU's rounded sum rather than an exact one.
- **Radius 0** compares coordinate bits, like the CPU's exact-key index.
- **Recheck counters.** The kernel counts rechecked pairs and samples
  (`GpuResidentRadiusCounts::recheck_stats`); the screen reports them.

Tests (`tests/gpu_radius.rs`, `gpu_radius_counts_equal_cpu`): every count
equal to the CPU on a scanned-like sphere with duplicates (radii at exact
sample distances and one ulp either side), a small sphere (the CPU tree
path), shells of samples exactly at, one ulp inside and one ulp outside the
radius at offsets up to 4e6, an integer lattice at 1e4 (exact 1, sqrt 2,
sqrt 3 and 5 distances), and signed zeros, subnormals and duplicates at
radius 0 and tiny radii. Run on Vulkan, hardware D3D12 and D3D12 WARP, at
native limits and with `CRATER_GPU_LIMITS=webgpu-default`.

### Three-lane re-measure of the exact path (2026-11-07, RTX 4090, Vulkan)

Lanes: `cpu-only` is `PreparedPointCloudFilters` on the host; `gpu-only` stops the clock at the fence with the results resident (`wait_retain`); `gpu-cpu` returns the result in host memory (`download`). Per call = median / copies. Medians are the mean of two rounds' medians; p95/p99 the larger of the two rounds. The last column is the wave-2 f32 build (tolerance only), measured in the same holds where present. `cpu-upload` uploads the cloud and counts on the GPU per call.

| Case | Lane | One-hit ms | Median ms | p95 ms | p99 ms | Per call ms | vs `cpu-only` (med) | Wave-2 f32 median ms |
|---|---|---|---|---|---|---|---|---|
| Small x1 | `cpu-only` | 0.125 | 0.069 | 0.230 | 0.323 | 0.069 | - | - |
| Small x1 | `cpu-upload` | 1.189 | 0.357 | 0.516 | 0.663 | 0.357 | 0.2x | - |
| Small x1 | `gpu-only` | 0.478 | 0.173 | 0.205 | 0.216 | 0.173 | 0.4x | - |
| Small x1 | `gpu-cpu` | 0.242 | 0.165 | 0.195 | 0.211 | 0.165 | 0.4x | - |
| Small x10 | `cpu-only` | 1.380 | 1.425 | 2.928 | 3.171 | 0.142 | - | - |
| Small x10 | `cpu-upload` | 3.931 | 2.070 | 7.803 | 14.1 | 0.207 | 0.7x | - |
| Small x10 | `gpu-only` | 1.268 | 0.923 | 6.795 | 10.3 | 0.092 | 1.5x | - |
| Small x10 | `gpu-cpu` | 1.790 | 1.647 | 7.516 | 9.308 | 0.165 | 0.9x | - |
| Medium x1 | `cpu-only` | 1.660 | 2.089 | 8.427 | 12.0 | 2.089 | - | - |
| Medium x1 | `cpu-upload` | 3.557 | 2.037 | 3.389 | 5.413 | 2.037 | 1.0x | - |
| Medium x1 | `gpu-only` | 0.727 | 0.292 | 0.320 | 0.395 | 0.292 | 7.1x | - |
| Medium x1 | `gpu-cpu` | 0.338 | 0.331 | 0.663 | 0.815 | 0.331 | 6.3x | - |
| Medium x10 | `cpu-only` | 25.3 | 21.0 | 28.6 | 30.8 | 2.101 | - | - |
| Medium x10 | `cpu-upload` | 24.5 | 19.4 | 36.6 | 49.9 | 1.938 | 1.1x | - |
| Medium x10 | `gpu-only` | 6.845 | 2.166 | 2.513 | 4.056 | 0.217 | 9.7x | - |
| Medium x10 | `gpu-cpu` | 3.234 | 3.236 | 3.612 | 5.481 | 0.324 | 6.5x | - |
| Huge x1 | `cpu-only` | 30.2 | 29.8 | 126.1 | 151.9 | 29.8 | - | 27.2 |
| Huge x1 | `cpu-upload` | 29.8 | 30.1 | 36.0 | 42.9 | 30.1 | 1.0x | 30.2 |
| Huge x1 | `gpu-only` | 5.193 | 2.064 | 31.8 | 33.6 | 2.064 | 14.4x | 1.176 |
| Huge x1 | `gpu-cpu` | 3.461 | 1.709 | 2.278 | 2.390 | 1.709 | 17.4x | 1.673 |
| Huge x10 | `cpu-only` | 366.1 | 300.7 | 388.8 | 388.8 | 30.1 | - | - |
| Huge x10 | `cpu-upload` | 350.5 | 279.3 | 331.0 | 331.0 | 27.9 | 1.1x | - |
| Huge x10 | `gpu-only` | 40.8 | 11.3 | 14.3 | 14.3 | 1.126 | 26.7x | - |
| Huge x10 | `gpu-cpu` | 20.3 | 19.3 | 21.3 | 21.3 | 1.933 | 15.6x | - |
| Giant x1 | `cpu-only` | 139.6 | 145.4 | 161.7 | 161.7 | 145.4 | - | 145.1 |
| Giant x1 | `cpu-upload` | 161.9 | 149.2 | 171.1 | 171.1 | 149.2 | 1.0x | 152.6 |
| Giant x1 | `gpu-only` | 14.3 | 4.325 | 6.115 | 6.115 | 4.325 | 33.6x | 4.238 |
| Giant x1 | `gpu-cpu` | 6.470 | 6.656 | 6.893 | 6.893 | 6.656 | 21.8x | 6.590 |
| Giant x10 | `cpu-only` | 1622.6 | 1693.0 | 1798.9 | 1798.9 | 169.3 | - | - |
| Giant x10 | `cpu-upload` | 1612.8 | 1457.2 | 1535.5 | 1535.5 | 145.7 | 1.2x | - |
| Giant x10 | `gpu-only` | 252.5 | 42.5 | 44.9 | 44.9 | 4.248 | 39.9x | - |
| Giant x10 | `gpu-cpu` | 69.6 | 69.9 | 75.3 | 75.3 | 6.990 | 24.2x | - |

Recheck rates (one call, first member):

- Small x1: 0 pairs rechecked in binary64 of 10454 neighbor pairs (0.0000%), 0 of 482 samples
- Small x10: 0 pairs rechecked in binary64 of 10454 neighbor pairs (0.0000%), 0 of 482 samples
- Medium x1: 2 pairs rechecked in binary64 of 460380 neighbor pairs (0.0004%), 2 of 15202 samples
- Medium x10: 2 pairs rechecked in binary64 of 460380 neighbor pairs (0.0004%), 2 of 15202 samples
- Huge x1: 34 pairs rechecked in binary64 of 10529880 neighbor pairs (0.0003%), 34 of 261634 samples
- Huge x10: 34 pairs rechecked in binary64 of 10529880 neighbor pairs (0.0003%), 34 of 261634 samples
- Giant x1: 178 pairs rechecked in binary64 of 60181866 neighbor pairs (0.0003%), 178 of 1325954 samples
- Giant x10: 178 pairs rechecked in binary64 of 60181866 neighbor pairs (0.0003%), 178 of 1325954 samples

Raw JSON: results/2026-11-07-windows-exactfilters (`old-*` files are the wave-2 f32 builds in the same holds). The 7950X was shared with other agents' builds, so CPU lanes and GPU tails are noisy.

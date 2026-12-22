# GPU mesh operations: three lanes (2026-11-07)

Development screen, not certified competitor-matrix evidence. Row 22 of the
[operation inventory](FEATURE_OPERATION_INVENTORY.md): resident copy, ordered
subset and transformed concatenation through
`GpuMeshCopyEngine::copy_instances_resident`
([gpu_mesh_ops.rs](../../crates/crater/src/gpu_mesh_ops.rs)). Before this
screen only the resident concatenation (`mesh_copy_affine2_resident`) had
timings, in the all-feature report, and
those had no download lane and no CPU-only lane.

## Workloads (`mesh-ops-gpu-screen SCALE COPIES SAMPLES CPU_SAMPLES OPS [ROUNDS]`)

Attributed deformed spheres (Small 482 / Medium 15,202 / Huge 261,634 /
Giant 1,325,954 vertices) with normals, tangents, UVs, colors and per-triangle
materials. ×10 means ten independent members per call (ten assets, ten
outputs), all dispatched before any is waited or downloaded.

- `copy`: one instance, every triangle, dyadic non-uniform scale;
- `subset`: every fourth triangle in descending order, preserve-vertex
  indexing, identity transform;
- `concat`: two instances with two dyadic transforms, one reflected (the
  certified `mesh_copy_affine2_resident` workload).

## Lanes

- **gpu-only**: dispatch, then wait on each member's four-byte completion
  fence; the output stays resident.
- **gpu-cpu**: dispatch, then `download_derived(&inputs)` into a host `Mesh`
  with vertex/triangle provenance maps. Every call computes on the GPU and
  emits the full result to the host inside the clock, back to back.
- **gpu-cpu-full**: the same with `download()` (the A/B control, see below).
- **cpu-only**: `concatenate_mesh_instances` / `extract_mesh_triangles`
  (preserve indexing) on the host, no upload.

Exactness: the last call of every lane is compared with the CPU result:
positions, indices, UVs, colors and materials bit-exact, normals and tangents
within 2e-5, provenance maps equal. All cells passed.

One-hit is the first call of round 0; median/p95/p99 and sustained ms/call
(wall time of the measured stream / calls) come from the worse of two
lane-order rounds for GPU lanes and the better round for the CPU lane. Raw
JSON: results/2026-11-07-windows-three-lanes-B
(`mesh-ops-*.json`). The CPU is shared with about 20 other agents, so CPU
lanes and p95/p99 are noisy. Medium cells were measured before the
2026-11-07 base merge (`d3eb6ccb`, D3D12 fallback fix) and do not record the
adapter; Small, Huge and Giant record `NVIDIA GeForce RTX 4090 (Vulkan)`.
Giant ×10 uses 5 GPU / 3 CPU samples per round.

## Competitor

None equivalent. The GPU operation preserves every source vertex and payload
channel and returns both provenance maps; the 2026-09-03 certification
(`2cc6730`) recorded Trueform, MeshLib and Manifold as not-equivalent for this
contract, so the competitor column reads n/a.

<!-- BEGIN three-lane:mesh-ops -->
| Case | Lane | One-hit ms | Median / p95 / p99 ms | Sustained ms/call | vs CPU (one-hit, med, p95, p99) | vs competitor (one-hit, med, p95, p99) |
|---|---|---:|---|---:|---|---|
| concat Small ×1 | `gpu-only` | 1.208 | 0.297 / 0.341 / 0.471 | 0.297 | 0.0×, 0.1×, 0.1×, 0.0× | n/a |
| concat Small ×1 | `gpu-cpu` | 0.360 | 0.419 / 0.566 / 0.684 | 0.450 | 0.1×, 0.0×, 0.0×, 0.0× | n/a |
| concat Small ×1 | `gpu-cpu-full` | 0.425 | 0.482 / 0.602 / 0.845 | 0.502 | 0.1×, 0.0×, 0.0×, 0.0× | n/a |
| concat Small ×1 | `cpu-only` | 0.052 | 0.017 / 0.018 / 0.018 | 0.018 | 1× | n/a |
| concat Small ×10 | `gpu-only` | 4.052 | 1.820 / 2.566 / 2.739 | 1.784 | 0.1×, 0.2×, 0.2×, 0.3× | n/a |
| concat Small ×10 | `gpu-cpu` | 2.994 | 3.553 / 5.607 / 12.77 | 3.921 | 0.1×, 0.1×, 0.1×, 0.1× | n/a |
| concat Small ×10 | `gpu-cpu-full` | 4.168 | 3.700 / 4.218 / 4.331 | 3.572 | 0.1×, 0.1×, 0.1×, 0.2× | n/a |
| concat Small ×10 | `cpu-only` | 0.384 | 0.328 / 0.569 / 0.795 | 0.369 | 1× | n/a |
| concat Medium ×1 | `gpu-only` | 1.088 | 0.313 / 0.475 / 0.522 | 0.313 | 1.7×, 5.6×, 4.5×, 4.6× | n/a |
| concat Medium ×1 | `gpu-cpu` | 1.931 | 2.306 / 2.442 / 2.513 | 2.291 | 1.0×, 0.8×, 0.9×, 0.9× | n/a |
| concat Medium ×1 | `gpu-cpu-full` | 3.603 | 3.809 / 4.403 / 5.660 | 3.870 | 0.5×, 0.5×, 0.5×, 0.4× | n/a |
| concat Medium ×1 | `cpu-only` | 1.859 | 1.747 / 2.158 / 2.374 | 1.807 | 1× | n/a |
| concat Medium ×10 | `gpu-only` | 2.967 | 1.528 / 1.863 / 2.122 | 1.593 | 5.3×, 6.9×, 7.2×, 6.3× | n/a |
| concat Medium ×10 | `gpu-cpu` | 17.79 | 20.30 / 30.02 / 31.09 | 21.00 | 0.9×, 0.5×, 0.4×, 0.4× | n/a |
| concat Medium ×10 | `gpu-cpu-full` | 41.81 | 25.77 / 29.77 / 30.23 | 26.00 | 0.4×, 0.4×, 0.5×, 0.4× | n/a |
| concat Medium ×10 | `cpu-only` | 15.86 | 10.61 / 13.45 / 13.45 | 10.91 | 1× | n/a |
| concat Huge ×1 | `gpu-only` | 18.62 | 8.521 / 11.81 / 13.38 | 12.68 | 1.7×, 2.8×, 2.6×, 2.3× | n/a |
| concat Huge ×1 | `gpu-cpu` | 36.98 | 35.85 / 43.47 / 50.69 | 36.96 | 0.9×, 0.7×, 0.7×, 0.6× | n/a |
| concat Huge ×1 | `gpu-cpu-full` | 72.96 | 71.76 / 84.91 / 85.70 | 73.56 | 0.4×, 0.3×, 0.4×, 0.4× | n/a |
| concat Huge ×1 | `cpu-only` | 31.46 | 24.27 / 30.15 / 30.15 | 24.93 | 1× | n/a |
| concat Huge ×10 | `gpu-only` | 49.01 | 19.71 / 20.77 / 20.77 | 27.45 | 4.8×, 12.0×, 14.1×, 14.1× | n/a |
| concat Huge ×10 | `gpu-cpu` | 393.9 | 393.6 / 424.8 / 424.8 | 402.7 | 0.6×, 0.6×, 0.7×, 0.7× | n/a |
| concat Huge ×10 | `gpu-cpu-full` | 549.3 | 545.4 / 572.2 / 572.2 | 543.3 | 0.4×, 0.4×, 0.5×, 0.5× | n/a |
| concat Huge ×10 | `cpu-only` | 237.6 | 235.7 / 293.6 / 293.6 | 248.7 | 1× | n/a |
| concat Giant ×1 | `gpu-only` | 10.71 | 8.286 / 10.42 / 10.42 | 11.30 | 10.6×, 13.7×, 13.0×, 13.0× | n/a |
| concat Giant ×1 | `gpu-cpu` | 146.5 | 147.0 / 158.9 / 158.9 | 148.2 | 0.8×, 0.8×, 0.9×, 0.9× | n/a |
| concat Giant ×1 | `gpu-cpu-full` | 243.6 | 242.4 / 253.2 / 253.2 | 244.4 | 0.5×, 0.5×, 0.5×, 0.5× | n/a |
| concat Giant ×1 | `cpu-only` | 114.0 | 113.2 / 135.4 / 135.4 | 121.1 | 1× | n/a |
| concat Giant ×10 | `gpu-only` | 780.0 | 74.71 / 75.85 / 75.85 | 106.6 | 2.5×, 19.1×, 20.2×, 20.2× | n/a |
| concat Giant ×10 | `gpu-cpu` | 1980.6 | 1910.6 / 2069.0 / 2069.0 | 1922.4 | 1.0×, 0.7×, 0.7×, 0.7× | n/a |
| concat Giant ×10 | `gpu-cpu-full` | 3180.5 | 2675.3 / 2736.7 / 2736.7 | 2693.6 | 0.6×, 0.5×, 0.6×, 0.6× | n/a |
| concat Giant ×10 | `cpu-only` | 1972.9 | 1423.5 / 1533.5 / 1533.5 | 1455.8 | 1× | n/a |
| copy Small ×1 | `gpu-only` | 1.800 | 0.165 / 0.207 / 0.208 | 0.175 | 0.0×, 0.1×, 0.0×, 0.0× | n/a |
| copy Small ×1 | `gpu-cpu` | 0.305 | 0.333 / 0.578 / 0.719 | 0.362 | 0.2×, 0.0×, 0.0×, 0.0× | n/a |
| copy Small ×1 | `gpu-cpu-full` | 0.386 | 0.301 / 0.361 / 0.385 | 0.310 | 0.1×, 0.0×, 0.0×, 0.0× | n/a |
| copy Small ×1 | `cpu-only` | 0.046 | 0.009 / 0.009 / 0.010 | 0.009 | 1× | n/a |
| copy Small ×10 | `gpu-only` | 2.998 | 1.311 / 2.604 / 3.361 | 1.471 | 0.1×, 0.1×, 0.1×, 0.1× | n/a |
| copy Small ×10 | `gpu-cpu` | 2.063 | 2.352 / 2.631 / 4.225 | 2.432 | 0.1×, 0.1×, 0.1×, 0.0× | n/a |
| copy Small ×10 | `gpu-cpu-full` | 2.122 | 2.647 / 3.639 / 3.739 | 2.413 | 0.1×, 0.1×, 0.0×, 0.0× | n/a |
| copy Small ×10 | `cpu-only` | 0.249 | 0.162 / 0.170 / 0.171 | 0.163 | 1× | n/a |
| copy Medium ×1 | `gpu-only` | 1.540 | 0.207 / 0.348 / 0.358 | 0.226 | 0.6×, 4.0×, 2.7×, 2.9× | n/a |
| copy Medium ×1 | `gpu-cpu` | 1.352 | 1.074 / 1.368 / 1.390 | 1.093 | 0.7×, 0.8×, 0.7×, 0.8× | n/a |
| copy Medium ×1 | `gpu-cpu-full` | 1.438 | 1.708 / 2.132 / 2.670 | 1.762 | 0.7×, 0.5×, 0.4×, 0.4× | n/a |
| copy Medium ×1 | `cpu-only` | 0.958 | 0.823 / 0.929 / 1.045 | 0.793 | 1× | n/a |
| copy Medium ×10 | `gpu-only` | 3.493 | 1.059 / 6.586 / 6.637 | 1.826 | 3.1×, 5.0×, 1.1×, 1.1× | n/a |
| copy Medium ×10 | `gpu-cpu` | 13.34 | 17.37 / 42.69 / 49.92 | 20.87 | 0.8×, 0.3×, 0.2×, 0.1× | n/a |
| copy Medium ×10 | `gpu-cpu-full` | 47.75 | 15.26 / 44.46 / 64.59 | 20.69 | 0.2×, 0.3×, 0.2×, 0.1× | n/a |
| copy Medium ×10 | `cpu-only` | 10.88 | 5.247 / 7.290 / 7.290 | 5.219 | 1× | n/a |
| copy Huge ×1 | `gpu-only` | 5.912 | 0.227 / 0.235 / 0.237 | 0.230 | 2.1×, 52.0×, 53.5×, 52.9× | n/a |
| copy Huge ×1 | `gpu-cpu` | 13.38 | 15.50 / 17.73 / 18.79 | 15.74 | 0.9×, 0.8×, 0.7×, 0.7× | n/a |
| copy Huge ×1 | `gpu-cpu-full` | 23.59 | 24.86 / 25.91 / 26.19 | 24.90 | 0.5×, 0.5×, 0.5×, 0.5× | n/a |
| copy Huge ×1 | `cpu-only` | 12.32 | 11.81 / 12.56 / 12.56 | 11.81 | 1× | n/a |
| copy Huge ×10 | `gpu-only` | 121.4 | 12.83 / 27.68 / 27.68 | 22.92 | 1.3×, 9.3×, 5.0×, 5.0× | n/a |
| copy Huge ×10 | `gpu-cpu` | 189.6 | 176.7 / 217.9 / 217.9 | 186.0 | 0.8×, 0.7×, 0.6×, 0.6× | n/a |
| copy Huge ×10 | `gpu-cpu-full` | 304.8 | 282.3 / 296.1 / 296.1 | 277.4 | 0.5×, 0.4×, 0.5×, 0.5× | n/a |
| copy Huge ×10 | `cpu-only` | 156.4 | 118.9 / 137.8 / 137.8 | 123.1 | 1× | n/a |
| copy Giant ×1 | `gpu-only` | 23.10 | 0.694 / 0.760 / 0.760 | 0.706 | 2.6×, 83.2×, 87.9×, 87.9× | n/a |
| copy Giant ×1 | `gpu-cpu` | 66.84 | 67.83 / 74.13 / 74.13 | 68.86 | 0.9×, 0.9×, 0.9×, 0.9× | n/a |
| copy Giant ×1 | `gpu-cpu-full` | 116.2 | 119.2 / 123.4 / 123.4 | 118.3 | 0.5×, 0.5×, 0.5×, 0.5× | n/a |
| copy Giant ×1 | `cpu-only` | 59.38 | 57.75 / 66.83 / 66.83 | 59.42 | 1× | n/a |
| copy Giant ×10 | `gpu-only` | 601.3 | 35.19 / 36.53 / 36.53 | 46.09 | 1.1×, 16.7×, 16.2×, 16.2× | n/a |
| copy Giant ×10 | `gpu-cpu` | 710.2 | 744.8 / 814.6 / 814.6 | 751.5 | 0.9×, 0.8×, 0.7×, 0.7× | n/a |
| copy Giant ×10 | `gpu-cpu-full` | 1185.3 | 1250.5 / 1403.8 / 1403.8 | 1283.7 | 0.6×, 0.5×, 0.4×, 0.4× | n/a |
| copy Giant ×10 | `cpu-only` | 664.3 | 587.7 / 590.9 / 590.9 | 583.0 | 1× | n/a |
| subset Small ×1 | `gpu-only` | 0.606 | 0.222 / 0.364 / 0.711 | 0.278 | 0.0×, 0.0×, 0.0×, 0.0× | n/a |
| subset Small ×1 | `gpu-cpu` | 0.316 | 0.322 / 0.378 / 0.396 | 0.328 | 0.1×, 0.0×, 0.0×, 0.0× | n/a |
| subset Small ×1 | `gpu-cpu-full` | 0.382 | 0.315 / 0.416 / 0.668 | 0.339 | 0.1×, 0.0×, 0.0×, 0.0× | n/a |
| subset Small ×1 | `cpu-only` | 0.021 | 0.005 / 0.005 / 0.005 | 0.005 | 1× | n/a |
| subset Small ×10 | `gpu-only` | 1.644 | 1.607 / 1.791 / 2.998 | 1.481 | 0.0×, 0.0×, 0.0×, 0.0× | n/a |
| subset Small ×10 | `gpu-cpu` | 2.997 | 2.546 / 3.501 / 4.421 | 2.626 | 0.0×, 0.0×, 0.0×, 0.0× | n/a |
| subset Small ×10 | `gpu-cpu-full` | 2.751 | 2.987 / 5.561 / 5.828 | 3.248 | 0.0×, 0.0×, 0.0×, 0.0× | n/a |
| subset Small ×10 | `cpu-only` | 0.081 | 0.069 / 0.070 / 0.070 | 0.064 | 1× | n/a |
| subset Medium ×1 | `gpu-only` | 0.741 | 0.238 / 0.249 / 0.267 | 0.242 | 0.6×, 0.6×, 2.4×, 2.3× | n/a |
| subset Medium ×1 | `gpu-cpu` | 0.762 | 0.818 / 1.128 / 1.281 | 0.872 | 0.6×, 0.2×, 0.5×, 0.5× | n/a |
| subset Medium ×1 | `gpu-cpu-full` | 1.350 | 1.093 / 1.337 / 1.404 | 1.120 | 0.3×, 0.1×, 0.4×, 0.4× | n/a |
| subset Medium ×1 | `cpu-only` | 0.428 | 0.151 / 0.599 / 0.611 | 0.235 | 1× | n/a |
| subset Medium ×10 | `gpu-only` | 2.547 | 1.388 / 1.885 / 1.953 | 1.489 | 0.9×, 0.9×, 0.7×, 0.7× | n/a |
| subset Medium ×10 | `gpu-cpu` | 7.115 | 8.903 / 47.56 / 52.95 | 15.94 | 0.3×, 0.1×, 0.0×, 0.0× | n/a |
| subset Medium ×10 | `gpu-cpu-full` | 37.91 | 14.44 / 48.52 / 51.94 | 18.49 | 0.1×, 0.1×, 0.0×, 0.0× | n/a |
| subset Medium ×10 | `cpu-only` | 2.214 | 1.188 / 1.298 / 1.298 | 1.199 | 1× | n/a |
| subset Huge ×1 | `gpu-only` | 1.413 | 0.977 / 1.191 / 1.226 | 0.989 | 6.5×, 9.5×, 8.3×, 8.1× | n/a |
| subset Huge ×1 | `gpu-cpu` | 14.14 | 37.20 / 64.37 / 302.2 | 50.33 | 0.7×, 0.2×, 0.2×, 0.0× | n/a |
| subset Huge ×1 | `gpu-cpu-full` | 38.10 | 20.20 / 197.0 / 319.7 | 46.58 | 0.2×, 0.5×, 0.1×, 0.0× | n/a |
| subset Huge ×1 | `cpu-only` | 9.217 | 9.257 / 9.900 / 9.900 | 9.368 | 1× | n/a |
| subset Huge ×10 | `gpu-only` | 11.96 | 10.97 / 16.73 / 16.73 | 14.33 | 9.1×, 8.7×, 6.5×, 6.5× | n/a |
| subset Huge ×10 | `gpu-cpu` | 139.7 | 150.2 / 188.5 / 188.5 | 159.8 | 0.8×, 0.6×, 0.6×, 0.6× | n/a |
| subset Huge ×10 | `gpu-cpu-full` | 179.0 | 194.1 / 259.9 / 259.9 | 200.2 | 0.6×, 0.5×, 0.4×, 0.4× | n/a |
| subset Huge ×10 | `cpu-only` | 109.4 | 95.38 / 108.9 / 108.9 | 95.75 | 1× | n/a |
| subset Giant ×1 | `gpu-only` | 2.976 | 2.979 / 3.127 / 3.127 | 2.993 | 15.4×, 15.1×, 14.8×, 14.8× | n/a |
| subset Giant ×1 | `gpu-cpu` | 61.80 | 62.03 / 63.92 / 63.92 | 61.77 | 0.7×, 0.7×, 0.7×, 0.7× | n/a |
| subset Giant ×1 | `gpu-cpu-full` | 80.19 | 83.53 / 88.48 / 88.48 | 84.12 | 0.6×, 0.5×, 0.5×, 0.5× | n/a |
| subset Giant ×1 | `cpu-only` | 45.84 | 44.95 / 46.34 / 46.34 | 44.46 | 1× | n/a |
| subset Giant ×10 | `gpu-only` | 209.8 | 34.49 / 35.98 / 35.98 | 45.40 | 2.1×, 12.4×, 13.4×, 13.4× | n/a |
| subset Giant ×10 | `gpu-cpu` | 645.5 | 631.4 / 655.6 / 655.6 | 628.1 | 0.7×, 0.7×, 0.7×, 0.7× | n/a |
| subset Giant ×10 | `gpu-cpu-full` | 818.9 | 836.1 / 886.3 / 886.3 | 836.9 | 0.5×, 0.5×, 0.5×, 0.5× | n/a |
| subset Giant ×10 | `cpu-only` | 447.6 | 427.4 / 481.7 / 481.7 | 438.1 | 1× | n/a |
<!-- END three-lane:mesh-ops -->

## Readback bytes (gpu-cpu vs gpu-cpu-full)

`download()` reads every output buffer back: transformed vertex channels plus
indices, materials and both provenance maps. Indices, materials and
provenance are a pure function of the inputs (source triangles plus the
member's vertex offset, reversed winding for reflected instances, selection
ids, source materials), so `GpuResidentMeshCopy::download_derived` reads only
the vertex channels and derives the rest on the host while the copy is in
flight. It saves 8 bytes per vertex and 24 per triangle (the attributed
Giant concatenation drops from about 339 MB to about 191 MB), rejects inputs
that differ from the dispatched ones, and returns the same
`GpuDownloadedMeshCopy` as `download()` (test
`derived_download_matches_full_download_and_rejects_other_inputs`). It is
kept because it measured faster:

Medians, both rounds, same process and hold (gpu-cpu derived vs gpu-cpu-full):

| Cell | copy | subset | concat |
|---|---|---|---|
| Medium ×1 | 1.00–1.07 vs 1.36–1.71 ms | see table | 2.28–2.31 vs 3.5–3.8 ms |
| Giant ×1 | 65.2–67.8 vs 117.4–119.2 ms | 61.0–62.0 vs 77.8–83.5 ms | 143.5–147.0 vs 233.2–242.4 ms |
| Giant ×10 | 722–745 vs 1175–1250 ms | 630–631 vs 809–836 ms | see table |

## Lane 2 against 5×

Lane 1 (resident) passes 5× from Medium up (Giant ×1 concat 8.3 ms against
113 ms on the CPU, copy 0.7 against 58 ms). **Lane 2 misses 5× in every cell
and is slower than the CPU from Huge up**, and that is a hardware limit, not
a missing optimization: the output is as large as the work. The attributed
Giant concatenation emits 72 bytes per output vertex even with derived
topology (191 MB); at the Gen1 x16 link's ~3.3 GB/s that is at least 58 ms
before the host has decoded anything, while the CPU writes the same 2.65M
vertices and 5.3M triangles at memory bandwidth in about 113 ms. The best
possible lane 2 is therefore under 2× the CPU, and the measured one adds the
host decode into a `Mesh` with attribute channels (positions/normals/tangents
from vec4, fresh allocations). Small is latency-bound (CPU 5–31 µs per call).
The way to win is to keep mesh operations resident (lane 1) and emit only
what the host needs.

## Wave 15 (2026-11-16): competitors measured, parallel CPU concatenation

Full tables, method and contract differences:
[COMPETITOR_COVERAGE_W15_POINTS.md](COMPETITOR_COVERAGE_W15_POINTS.md)
(sections 5 to 7). The "no equivalent competitor" statement above stands for
the full contract (every channel, both provenance maps); the nearest
operations were measured in the same holds:

- concatenation: Trueform `tf::concatenated` and MeshLib `addMesh` (positions
  and triangles; their arrays equal Crater's CPU result bit for bit);
- copy with a transform: MeshLib copy + `transform`, Manifold
  `Transform().GetMeshGL()`;
- subset: Trueform `tf::reindexed_by_ids`, MeshLib `cloneRegion` (both
  compact the vertices);
- Manifold has no concatenation of overlapping solids (`Compose` forwards to
  a Boolean union).

Giant x1 medians. The screen can now run on a source with positions and
triangles only (`MESH_OPS_SCREEN_CHANNELS=positions`), the competitors'
contract:

| Giant x1 | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib | Manifold |
|---|---:|---:|---:|---:|---:|---:|
| concat, every channel | 99.2 ms | 131 ms | 7.07 ms | 11.6 ms | 56.0 ms | n/a |
| concat, positions only | 42.5 ms | 33.2 ms | 6.47 ms | 11.6 ms | 56.0 ms | n/a |
| copy, positions only | 21.3 ms | 20.6 ms | 6.37 ms | n/a | 8.72 ms | 144 ms |
| subset, positions only | 23.5 ms | 20.1 ms | 7.66 ms | 5.11 ms | 128 ms | n/a |

The GPU -> CPU lane is behind Trueform (and MeshLib's copy) at every size: at
Giant the transfer of the positions alone (42.4 MB, about 12.9 ms) is longer
than Trueform's whole concatenation. The resident lane is ahead of Trueform.

These numbers are lower than the 2026-11-07 table for one harness reason:
the screen converted both provenance maps into comparison tuples inside
every lane's clock; it now times the library's own result and converts only
the checked last call.

**Kept: parallel CPU concatenation.** `concatenate_mesh_instances` appends
instances of at least 131,072 vertices plus triangles in parallel chunks
(same arithmetic, order and first error; bit-identical output, checked by an
FNV-1a hash of every result array in every run and by
`parallel_concatenation_matches_the_serial_path_bit_for_bit`). Same-hold A/B
of the `cpu-only` lane, mean of the round medians:

| Case | Operation | Before | After | Speedup |
|---|---|---:|---:|---:|
| Giant x1, every channel | concat | 96.2 ms | 43.9 ms | 2.19x |
| Giant x1, every channel | copy | 47.8 ms | 22.1 ms | 2.17x |
| Giant x1, positions only | concat | 43.9 ms | 20.3 ms | 2.16x |
| Giant x1, positions only | copy | 21.8 ms | 9.80 ms | 2.23x |
| Huge x1, every channel | concat | 22.2 ms | 11.2 ms | 1.98x |
| Huge x1, positions only | concat | 8.48 ms | 4.89 ms | 1.73x |

The subset path is unchanged (0.95x to 1.03x). Small and Medium stay on the
sequential loop. Proposals that were not built (host emit from the parallel
CPU kernel, storage reuse, range provenance, host-derived UVs and colours,
parallel subset) are in section 6 of the coverage report.

## Wave 15 follow-up (2026-11-16): copy, concat and subset in three lanes

Branch `gpu-w15/meshops`. Raw data, scripts and the generated tables are in
[results/2026-11-16-windows-w15-meshops](runs/2026-11-16-windows-w15-meshops)
(`lanes.md`, `detail.md` with one-hit / median / p95 / p99, `ab.md`,
`results.json`). Ryzen 9 7950X, RTX 4090 (Vulkan, PCIe Gen1 x16). Crater runs
a 16-thread rayon pool with mimalloc, and Trueform 0.9.17 runs 16 TBB threads
with mimalloc. MeshLib is 3.2.0.29 and Manifold is 0d9abcd. The fixtures are
deformed spheres:

| Size | Vertices | Triangles |
|---|---:|---:|
| Small | 482 | 960 |
| Medium | 15,202 | 30,400 |
| Huge | 261,634 | 523,264 |
| Giant | 1,325,954 | 2,651,904 |

The subset is every fourth triangle, in descending order. Concat joins two
instances, scale(2, 0.5, 1) and scale(-0.5, 2, 1). Copy is one instance with
a transform.

### What each lane measures

- **cpu-only** runs one of three calls on the host:
  - `concatenate_mesh_instances`;
  - `extract_unique_mesh_triangles` (compact indexing; the like-for-like
    subset);
  - `extract_mesh_triangles` with preserved indexing (Crater only).
- **gpu-cpu** runs `GpuMeshCopyEngine::copy_instances_host`. **The host result
  is computed on the CPU.** The calling thread runs the same CPU kernel as
  cpu-only. Meanwhile a pool thread dispatches the GPU kernels that build the
  resident copy, and the call returns after the GPU completion fence. No
  geometry is read back from the GPU. On wasm32 the dispatch is submitted
  first and the CPU kernel runs while the GPU works. The lane delivers the host
  `Mesh` and the resident GPU copy in one call. Its time is the CPU kernel plus
  whatever part of the dispatch and fence does not overlap the kernel.
- **gpu-only** runs `copy_instances_resident` and then `wait`. The output
  stays on the GPU.

**Like for like.** Trueform `tf::reindexed_by_ids` and MeshLib `cloneRegion`
both compact the vertices. They are compared with
`extract_unique_mesh_triangles`, which returns the mesh, the vertex maps in
both directions and the triangle output-to-source map. Its triangle
source-to-output map is built on first read; the timed calls never read it.
The competitors return the mesh only. Concat and copy are compared on a
source with positions and triangles only, the competitors' contract. The
every-channel row is reported as well. It is Crater's richer contract
(normals, tangents, UVs, colours, materials and both provenance maps), and
no competitor offers it.

### Result: positions and triangles, medians in ms

Huge and Giant come from the m9 holds. Background CPU load was about 6 % for
Huge and 35–44 % for Giant. Small and Medium come from the final holds, at
28–43 % load. Lead is the fastest competitor's median divided by Crater's.

| Op | Size | cpu-only | gpu-cpu (host result from the CPU kernel) | gpu-only | Fastest competitor | cpu-only | gpu-cpu | gpu-only |
|---|---|---:|---:|---:|---|---|---|---|
| concat | Small | 0.003 | 0.216 | 0.134 | Trueform 0.022 | 6.75x ahead | 0.10x behind | 0.16x behind |
| concat | Medium | 0.092 | 0.226 | 0.137 | Trueform 0.117 | 1.27x ahead | 0.52x behind | 0.85x behind |
| concat | Huge | 0.901 | 1.01 | 0.155 | Trueform 1.20 | 1.33x ahead | 1.18x ahead | 7.72x ahead |
| concat | Giant | 9.47 | 9.37 | 0.466 | Trueform 13.3 | 1.40x ahead | 1.42x ahead | 28.5x ahead |
| copy | Small | 0.002 | 0.193 | 0.112 | MeshLib 0.006 | 3.76x ahead | 0.03x behind | 0.06x behind |
| copy | Medium | 0.048 | 0.202 | 0.116 | MeshLib 0.058 | 1.20x ahead | 0.29x behind | 0.50x behind |
| copy | Huge | 0.413 | 0.426 | 0.118 | MeshLib 1.72 | 4.17x ahead | 4.04x ahead | 14.5x ahead |
| copy | Giant | 4.71 | 4.85 | 0.253 | MeshLib 8.99 | 1.91x ahead | 1.85x ahead | 35.6x ahead |
| subset (compact) | Small | 0.002 | 0.293 | 0.207 | Trueform 0.010 | 6.31x ahead | 0.03x behind | 0.05x behind |
| subset (compact) | Medium | 0.046 | 0.347 | 0.230 | Trueform 0.139 | 3.00x ahead | 0.40x behind | 0.60x behind |
| subset (compact) | Huge | 0.523 | 0.650 | 0.444 | Trueform 0.497 | **0.95x behind** | **0.76x behind** | 1.12x ahead |
| subset (compact) | Giant | 4.31 | 5.10 | 1.54 | Trueform 5.28 | 1.23x ahead | 1.04x ahead | 3.43x ahead |

Trueform does not offer copy. For copy, the fastest competitor is MeshLib
(copy plus `transform`); Manifold measured 26.7 ms at Huge and 148 ms at
Giant.

**Behind or not settled:**

- **Compact subset at Huge.** The CPU lane is within 5 % of Trueform, and
  Trueform's hold mean moved between 0.497 and 0.679 ms across the m4–m9 holds
  (single runs 0.492–0.728 ms; 0.86–1.03 ms in the loaded final hold). The
  gpu-cpu lane is 0.76x of Trueform, because the GPU half is bounded below by
  the gpu-only time: 0.44 ms, mostly the 0.5 MB selection upload over the
  Gen1 link.
- **Giant leads.** These are from a hold with 35–44 % load, and Trueform's
  Giant r2 runs did not fit that hold's budget, so every Giant competitor
  median in the table is one run (r1) from one hold. The 1.40x and 1.42x
  concat leads are the upper end: in the quieter m7/m8 holds Trueform's Giant
  concat measured 11.1–11.3 ms, and the leads were 1.20–1.22x (cpu-only) and
  1.14–1.18x (gpu-cpu). The final compact-subset code ran in m9 only, so its
  Giant leads (1.23x cpu-only, 1.04x gpu-cpu) rest on one hold and one
  Trueform run; in m8 the previous step was 0.96x (cpu-only) against
  Trueform's 5.03 ms.
- **Small and Medium GPU lanes.** Both lanes are bound by the round trip, a
  fixed 0.11–0.35 ms of submission and completion fence, and stay behind. The
  CPU lane is ahead at both sizes.
- **Every-channel row.** This contract carries normals, tangents, UVs,
  colours, materials and two provenance maps, and the competitors produce
  none of them. Concat is 0.37x at Huge and 0.62x at Giant against Trueform's
  positions-only concat. Copy is 1.27x at Huge and 0.80x at Giant against
  MeshLib. The compact subset is 0.35x at Huge and 0.47x at Giant (cpu-only;
  gpu-cpu 0.33x and 0.41x). All of these cells are behind except copy at
  Huge.

### Kept (same-hold A/B against df83184b, hashes identical)

Each step below kept every result bit-identical. The proof is the FNV-1a hash
of every CPU result array in every run, which is identical for both builds.
The gpu-cpu host result equals the CPU result in every run.

| Step | What | Measured effect (medians) |
|---|---|---|
| m4 | `BufferCache` for the GPU output buffers; GPU compact indexing (mark, count, scan, assign); `extract_unique_mesh_triangles`, the like-for-like subset; the gpu-cpu host kernel runs beside the dispatch | GPU lanes no longer allocate per call; subset gets a compact GPU path |
| m5–m7 | Compact subset in one `run_stages` thread-pool region: fill, scatter, count and check, then number, gather and remap in place. `rayon::in_place_scope` keeps the calling thread working. The scatter writes the selected triangles, which are remapped in place. One `append_sources` pass covers every concat source | Compact subset: cpu-only Huge 0.61 ms in m7 |
| m8 | Selection upload through a reused wgpu `StagingBelt` (native; wasm32 keeps `write_buffer`). The ID check stays sequential below 2^21 IDs | Compact subset gpu-only: Huge 0.591 → 0.414–0.444 ms, Giant 1.80 → 1.54–1.72 ms |
| m9 | Repeats are checked through an unfilled scratch map, and the triangle source-to-output map is built on first read | Compact subset cpu-only: Huge 0.61–0.67 → 0.523 ms, Giant 4.73–5.25 → 4.31 ms; gpu-cpu Huge 0.76–0.89 → 0.650 ms |

Same hold against the df83184b screen (system allocator, results dropped
inside the clock; see below), positions only, cpu-only:

| Op | Huge | Giant |
|---|---|---|
| concat | 4.48 → 0.901 ms (4.97x) | 20.6 → 9.47 ms (2.18x) |
| copy | 2.24 → 0.413 ms (5.43x) | 9.94 → 4.71 ms (2.11x) |
| preserve subset | 4.44 → 0.928 ms (4.79x) | 24.8 → 4.90 ms (5.07x) |

Every channel, Giant cpu-only: concat 47.0 → 21.3 ms, copy 22.3 → 11.2 ms
and subset 39.9 → 12.1 ms. The df83184b gpu-cpu lane computed on the GPU and
downloaded the result. Against it, the gpu-cpu medians improve 1.0–9.1x
(`ab.md`; copy at Huge is the 9.09x cell). That is a change of what the lane
does (CPU kernel instead of GPU compute plus readback), not a faster GPU
emit.

**These ratios are not library-only.** The df83184b screen binary runs the
system allocator and drops every member's result inside the clock; this
branch's screen runs mimalloc and drops results outside the clock. The m1
hold measured this branch with both allocators (Giant, positions only,
cpu-only, mean of the round medians): concat 15.3 ms with the system
allocator against 10.8 ms with mimalloc, copy 7.7 against 5.6 ms, preserve
subset 15.4 against 9.5 ms. Part of every speedup above is the allocator and
the harness; the hashes, not the timings, carry the bit-identity claim.

### Rejected

- **A participant grain of 131,072 elements** (32,768 kept). The compact
  subset at Huge went from 0.64 to 0.71 ms.
- **A sequential stage one.** It was slower than the parallel one at Huge
  (0.38 against 0.33 ms).
- **mimalloc options.** Never purging, and an eager arena commit, made no
  difference (0.70–0.77 ms against 0.72 ms). Page purging is not the cost.
- **An atomic bitset for the repeat check.** It was not built. A locked
  read-modify-write per ID would fence every scatter store. Storing each ID's
  index and verifying it afterwards needs plain stores only.

### Exactness and tests

- Differential tests in `tests/mesh_subset_concatenate.rs` compare the chunked
  kernels with the sequential references at 1 and 8 threads, for every
  operation and channel mix. They include a selection with a repeat before
  an invalid ID: the first invalid ID is reported, wherever the repeat is (an
  invalid ID always wins over a repeat). They
  compare the parallel unique path with the general subset (with the maps
  realised) and the parallel concatenation with the serial one.
- The thread-count probe ran on the branch merged with origin/dev
  (ae0659f2). It runs the screen's cpu-only lane with `RAYON_NUM_THREADS` set
  to 1, 2, 7 and 32 and compares the CPU result hashes with the df83184b
  screen at 16 threads (`raw/merge/probe-*`). Covered:
  - Medium, Huge and Giant;
  - positions only and every channel;
  - concat, copy, the preserve subset and the compact subset.

  All 24 cells give one hash at every thread count, and every hash equals the
  base build's. The base screen has no compact subset, so the compact-subset
  cells are compared across thread counts only.
- On the merged branch:
  - `mesh_subset_concatenate` passes at all four thread counts (13 of 13).
  - The lib tests pass: 573 on the CPU and 51 on the GPU.
  - `gpu_mesh_ops` passes 10 of 10, natively and with
    `CRATER_GPU_LIMITS=webgpu-default`.
  - Both wasm32 checks pass.

### Review (2026-11-16, head 8ce6a2d1)

An independent differential probe compared df83184b with 8ce6a2d1 on the
CPU at `RAYON_NUM_THREADS` 1, 2, 7 and 32, and on the GPU natively and with
`CRATER_GPU_LIMITS=webgpu-default`. It covered:

- every channel and positions only, with -0.0, non-unit and zero normals;
- concat of many sources, including one-triangle meshes;
- copy with identity, mirror, reflected, general, degenerate and overflowing
  transforms;
- subsets with repeats, unsorted IDs, all IDs, no IDs, invalid IDs and
  2^21 - 1, 2^21 and 2^21 + 1 IDs.

Every CPU hash and every GPU download hash equals the base build's. The new
`extract_unique_mesh_triangles` gives the same mesh and maps as
`extract_mesh_triangles` for every distinct selection, on the large and the
general path. It reports the first repeat in selection order, and an invalid
ID before any repeat. Under tight `MeshOpsLimits` the two differ, as
expected: the unique path needs less workspace, so it can succeed where the
general path reports `ResourceLimit`, reports a smaller required byte count,
or reports a repeat where the general path (which accepts repeats) reports
the limit.

Open points found by the review:

- **`UniqueMeshSubset::into_csr` rejects caller-order selections.** It
  requires ascending output-to-source maps, which the mask functions
  guarantee and `extract_unique_mesh_triangles` does not. For example,
  `extract_unique_mesh_triangles(&mesh, &[2, 0], options)?.into_csr()`
  returns `CountOverflow { resource: "triangle reindex map" }`. Use
  `extract_mesh_triangles` for a CSR map until this is fixed.
- **Resident output buffers are recycled.** `position_buffer()` and the
  other accessors return a `&wgpu::Buffer`, which callers can clone. When the
  `GpuResidentMeshCopy` drops, its buffers go to the engine's cache, and the
  next copy of the same size reuses and overwrites them. A held clone then
  sees the new copy's data. For a compact copy, `vertex_count()` is the
  buffer capacity until `wait()`, and a recycled buffer holds stale data
  beyond the final count.
- **The host result and the resident copy differ in bits.** Identity
  instances are block copies on the host (keeping -0.0 and non-unit
  normals), and transformed instances use the CPU's arithmetic. The resident
  copy uses the GPU's arithmetic. In a concat with an identity instance and a
  translated one, the host result differs from both
  `concatenate_mesh_instances` and the resident download. The method
  documentation states this; the gpu-cpu lane therefore returns the CPU
  lane's bits, where df83184b returned the GPU's.
- **The lazy triangle map shows in `Debug`.** `UniqueElementReindexMap`
  derives `Debug` over its `OnceLock`, so the `Debug` text of a parallel
  compact subset's triangle map changes after the first
  `source_to_output()` read, and `PartialEq` realises the map on both sides.
  Equality and the map's values are unaffected.
- The new compaction shader has no DX12 compile test in the suite. The probe
  ran it on DX12 and its results matched the CPU's.

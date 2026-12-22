# GPU-resident signed distance vs CPU fallback (2026-10-09)

`GpuPreparedMeshQuery::prepare_signed_distances(points, fill_rule)` covers
both CPU rules. The sign of the result also answers `contains` and
`classify`, which the CPU derives from the same signed distance.

## OrientedSheet

For `FillRule::OrientedSheet` it runs the
cooperative and split closest-point kernels with `SIGNED=1`. The rule is
that of `MeshQuery::signed_distance` for `FillRule::OrientedSheet`: the
magnitude is the closest distance, and the sign is that of the first nearest
triangle in the CPU `nearest` traversal, negative when
`dot((b - a) × (c - a), point - closest) < 0`. To pick the same winning
triangle, the signed pipelines visit the right child first on equal bounds,
as CPU `nearest` does. The plain closest-point kernels keep left-first, which
is the `closest_point` order. Exact ties use the existing
(distance, path, leaf position) rank. The resident output keeps the closest
position, with `w` holding the squared distance negated for inside points.
`download_signed_distances` applies `sqrt` and the sign as the CPU does.
The cooperative "re-run" flag moved from `w = -1` to `w = -inf`, so negative
signed values cannot collide with it.

**Exactness.** Test `signed_distances_match_cpu_signed_distance` uses
16,012 queries over a 138k-triangle deformed sphere, a UV sphere, a cube and a
non-manifold degenerate soup, at adapter and WebGPU-default limits. Every
magnitude is within 1e-5 of the CPU's, and every sign agrees. The two
exceptions are points lying exactly on the surface (the UV-sphere pole,
|d| ≈ 1e-8), whose side is undefined. The test also checks groups against
single batches. `EvenOdd` (the default fill rule) is covered too; see the
next section.

## 4,096 queries per member (`query-group-screen signed`)

RTX 4090 / Ryzen 9 7950X, 16 CPU threads, deformed spheres, 100 samples per
lane, both lane orders, warmup of at least 20 calls and 500 ms. The GPU value
is the worse round, the CPU value the better one. The CPU lane is
`signed_distances` plus upload into the same resident buffer plus a fence.
Every lane's final output is checked against the CPU.

| Case | GPU med / p95 / p99 ms | CPU + upload med / p95 / p99 ms | CPU / GPU (med, p95, p99) |
|---|---|---|---|
| Small ×1 | 0.125 / 0.153 / 0.162 | 0.528 / 0.560 / 0.571 | 4.2×, 3.7×, 3.5× (Small exempt) |
| Small ×10 | 0.385 / 0.397 / 0.407 | 4.374 / 4.610 / 4.861 | 11.4×, 11.6×, 11.9× |
| Medium ×1 | 0.186 / 0.200 / 0.206 | 1.168 / 1.211 / 1.413 | 6.3×, 6.1×, 6.9× |
| Medium ×10 | 0.924 / 0.947 / 1.423 | 10.703 / 11.093 / 11.250 | 11.6×, 11.7×, 7.9× |
| Huge ×1 | 0.290 / 0.296 / 0.302 | 3.055 / 3.261 / 3.387 | 10.5×, 11.0×, 11.2× |
| Huge ×10 | 1.695 / 1.708 / 2.099 | 29.751 / 30.508 / 30.616 | 17.6×, 17.9×, 14.6× |
| Giant ×1 | 0.579 / 0.592 / 0.873 | 8.557 / 9.326 / 10.509 | 14.8×, 15.8×, 12.0× |
| Giant ×10 | 3.042 / 3.076 / 3.931 | 84.582 / 90.115 / 93.278 | 27.8×, 29.3×, 23.7× |

Single batches use the cooperative path (`gpu-separate`), and ×10 uses
one-submission groups. Every cell from Medium up is at least 5× at median,
p95 and p99. Plain closest point re-measured after the flag change is
unchanged: Medium ×1 0.190 ms, Medium ×10 0.929 ms, Giant ×1 0.564 ms,
Giant ×10 3.064 ms, against 0.191, 0.941, 0.574 and 3.073 ms in
GPU_QUERY_FINAL_MATRIX.md.

## EvenOdd (default fill rule)

**Update 2026-11-07: exact containment** (branch `gpu-w3/exactquery`,
[GPU_EXACT_CONTAINMENT.md](GPU_EXACT_CONTAINMENT.md)). The rule is now
exact, with no epsilon and no ray offset. A point is inside when it lies in
the closed root box and the `+X` ray from the symbolically perturbed point
`q + (ε, ε², ε³)` crosses an odd number of triangles. Each crossing is
decided with Shewchuk adaptive `orient2d`/`orient3d` (`exact_predicates`),
and Simulation of Simplicity resolves rays through edges and vertices and
points on the surface (`exact_containment`). The GPU parity pass
(`gpu_mesh_parity.wgsl`, `exact_signs_coop`, and the even-odd tail of
`gpu_mesh_query.wgsl`) evaluates the same predicates in f32 with a rigorous
forward error bound. A query with any crossing the bound cannot certify is
recorded in a compact buffer and decided by the CPU exact pass, so every
GPU sign equals the CPU exact sign bit for bit. The per-triangle inverse
determinants are no longer uploaded. The text below describes the earlier
f32 Möller–Trumbore rule and is kept as history.

The earlier CPU rule put a point inside when it lay in the root
box and a ray from `point + RAY_DIRECTION·1e-6`, along the fixed
`RAY_DIRECTION`, crossed an odd number of triangles. The GPU ran the
unsigned closest-point passes and then `gpu_mesh_parity.wgsl`, which negated
`w` for inside points, with the CPU's Möller–Trumbore test and the
CPU-computed inverse determinant per ordered triangle. One 32-thread
workgroup per query shares the frontier of boxes the ray enters, so latency
follows tree depth rather than node count (this traversal is kept).

Variants screened (4,096 queries, GPU median ms):

| Parity pass | Medium ×1 | Medium ×10 | Small ×10 | Giant ×1 |
|---|---:|---:|---:|---:|
| 8 threads per query, one subtree each | 0.262 | 1.756 | 0.695 | 0.812 |
| 16 / 32 threads per query | 0.261 / 0.273 | 1.726 / 1.800 | – | 0.818 / 0.849 |
| **32-thread cooperative frontier (accepted)** | **0.200** | **1.122** | **0.482** | **0.607** |

**Exactness (earlier f32 rule, superseded).** All four test meshes matched
the CPU sign at every query. In the screens, 2 of 40,960 Giant ×10 queries
differed, at points 0.16 and 0.24 from the surface. In both cases an f64
brute-force parity count over all triangles agreed with the GPU, not the CPU.
The CPU's f32 ray passes within f32 error of a triangle edge: `t` is about
500× the triangle size, so the error in `u` is about 3e-5 against a margin of
8.5e-5. Making the GPU products round like the CPU's, with an opaque
`(a·b)·one`, did not remove the difference and was dropped. The screen
accepts a sign difference only when f64 parity confirms the GPU.

| Case | GPU med / p95 / p99 ms | CPU + upload med / p95 / p99 ms | CPU / GPU (med, p95, p99) |
|---|---|---|---|
| Small ×1 | 0.138 / 0.148 / 0.150 | 0.595 / 0.633 / 0.650 | 4.3×, 4.3×, 4.3× (Small exempt) |
| Small ×10 | 0.477 / 0.508 / 0.727 | 4.989 / 5.166 / 5.332 | 10.5×, 10.2×, 7.3× |
| Medium ×1 | 0.213 / 0.216 / 0.244 | 1.271 / 1.318 / 1.330 | 6.0×, 6.1×, 5.4× |
| Medium ×10 | 1.120 / 1.139 / 1.155 | 11.662 / 11.994 / 12.117 | 10.4×, 10.5×, 10.5× |
| Huge ×1 | 0.304 / 0.311 / 0.315 | 3.187 / 3.337 / 3.480 | 10.5×, 10.7×, 11.1× |
| Huge ×10 | 2.025 / 2.048 / 3.118 | 31.796 / 33.373 / 33.828 | 15.7×, 16.3×, 10.9× |
| Giant ×1 | 0.622 / 0.632 / 0.649 | 8.891 / 9.675 / 10.048 | 14.3×, 15.3×, 15.5× |
| Giant ×10 | 3.518 / 3.564 / 5.380 | 87.934 / 96.683 / 98.272 | 25.0×, 27.1×, 18.3× |

`query-group-screen signed-even-odd`, same methodology as above.

## Three-lane matrix vs Trueform (2026-11-07)

Signed distance (OrientedSheet as `signed`, EvenOdd as `signed-even-odd`)
with gpu-only, gpu-cpu (rows emitted to host memory inside the clock) and
cpu-only lanes against the Trueform v3 signed-distance shim is in
GPU_QUERY_FINAL_MATRIX.md ("Three-lane matrix
vs Trueform"): at least 5x vs Trueform in the gpu-cpu lane from Medium x1
up and on every x10 group; Small x1 3.8-3.9x (round-trip floor).

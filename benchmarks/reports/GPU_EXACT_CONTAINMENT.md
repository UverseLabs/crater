# Exact containment and sign: CPU and GPU (2026-11-07)

Branch `gpu-w3/exactquery`. EvenOdd containment, the EvenOdd signed-distance
sign and the NonZero distance-map sign are now exact, with no epsilon and no
ray offset. The GPU lanes return the CPU exact result bit for bit.

## Rule

`crate::exact_containment` (CPU) and the shared certified block in
`gpu_mesh_parity.wgsl` / `gpu_mesh_query.wgsl` (GPU) apply one rule:
- The query `q` is perturbed symbolically to `q' = q + (ε, ε², ε³)`, and the
  ray is `+X` from `q'` (Simulation of Simplicity).
- A triangle is crossed when the YZ projection of `q'` lies strictly inside
  its projection (three equal `orient2d` signs) and its plane meets the ray
  ahead of `q'` (`orient3d` sign). A determinant that is exactly zero is
  decided by its leading `ε` term. A zero `orient2d` uses the signs of
  `a.z − b.z`, then `b.y − a.y`, and a zero `orient3d` puts the plane behind
  `q'`.
- EvenOdd: inside when `q` is in the closed root box and the crossing count
  is odd. NonZero: inside when the winding number (the sum of the normal-X
  signs of the crossings) is non-zero.

Consequences: rays through shared edges and vertices count exactly once,
triangles parallel to the ray are never crossed, and points on the surface
are classified as if displaced by an infinitesimal `(+x, +y, +z)` step,
consistently for every triangle.

The predicates are Shewchuk's adaptive `orient2d`/`orient3d` (the `robust`
1.2.0 crate) behind `crate::exact_predicates`, a small module with the
Shewchuk API, so it can be unified with the shared exact core later.
`MeshQuery::contains`, `classify`, signed distances, refittable views and
`DistanceMapSign::{EvenOdd, NonZero}` all use it. `MeshQuery::winding_number`
exposes the exact winding number.

## GPU: certified f32 screen with exact fallback

Every crossing test runs in f32 with a rigorous forward error bound:
- `orient2d`: `2^-20 · (|l| + |r|) + 2^-120`;
- `orient3d`: `2^-19 · permanent + 2^-124 · Σ|d.x| + 2^-120`.

These are at least 4× the worst f32 rounding for any evaluation order or
contraction, plus terms for products flushed to zero. Intermediates pass
through an XOR with an opaque zero (`arrayLength(..) >> 31`), so drivers
cannot reassociate the evaluation the bound assumes (AGENT_BRIEF WGSL rules).

The screen is exact without a bound in four cases:
- Projected edges of zero length: never crossed.
- A query equal to a triangle vertex: `orient3d` is exactly zero, so the
  triangle is not crossed.
- `orient2d` with an exactly zero factor in both products, or `q = a`: the
  `ε` rule, by exact comparisons.
- Two certified opposite edge signs: a certain miss.

All inputs are zero or at least `2^-103` in magnitude. Otherwise the host
decides: query coordinates are flagged at preparation (`w = 1`), and tiny
triangle coordinates and root bounds are tested bitwise in the shader. So a
difference is zero exactly when its operands are equal, and flushing to zero
cannot change a comparison.

A query with any uncertain test is appended to a compact record buffer
(count, then query index, unsigned `w` and point). A prefix of 1,024 records
is copied back with the dispatch's own readback or fence. The host decides
those queries with the exact CPU predicates on the GPU's own geometry
(downloaded once per preparation or refit) and writes the signed `w` back.
Up to 16 fixes use queued writes; more use one upload and one scatter
dispatch (`gpu_mesh_sign_fix.wgsl`). Past the prefix, a second copy reads the
remaining records. Past the record capacity, every sign is decided on the
host. Packed-distance and row downloads apply the same fixes, so every
lane (resident rows, `download`, `download_signed_distances`, groups and
refitted queries) is exact.

## Tests

`tests/gpu_exact_containment.rs`, native and
`CRATER_GPU_LIMITS=webgpu-default` (both pass), asserts that GPU signs
equal the CPU exact signs. Every query is checked, through packed distances,
rows after a wait, and groups, and distance maps are checked for EvenOdd and
NonZero (nested same-orientation spheres, coplanar soup). The test points
are:
- a lattice through vertices, edge midpoints and face centers;
- every vertex, edge midpoints and centroids;
- random points.

The meshes are:
- a cube and an octahedron (rays through shared edges and vertices);
- a coplanar soup (coincident and opposite duplicates);
- a deformed sphere;
- far offsets (3e6, 1e4);
- tiny vertex coordinates (subnormal and below 2^-103) and a subnormal root
  bound.

Subnormal-range queries and refitted meshes are also tested.

| Mesh (adversarial points) | Points | Decided on the host |
|---|---:|---:|
| cube | 4,229 | 184 (4.4%) |
| octahedron | 4,219 | 172 (4.1%) |
| coplanar soup | 4,265 | 249 (5.8%) |
| deformed sphere 64×48 | 19,239 | 8,627 (44.8%) |
| cube offset 3e6 | 4,229 | 836 (19.8%) |
| sphere offset 1e4 | 19,239 | 1,539 (8.0%) |
| octahedron with tiny coordinates | 4,219 | 1,442 (34.2%) |
| cube with a subnormal root bound | 4,229 | 4,229 (100%, by design) |
| distance map, nested spheres 29³ NonZero / EvenOdd | 24,389 | 7 / 5 |
| distance map, coplanar soup 29³ NonZero / EvenOdd | 24,389 | 357 / 287 |

These sets are built to sit on the degenerate cases: points exactly on
edges, centroids rounded onto faces, and rays through vertices.

## Three-lane matrix vs Trueform

Comparator `meshquery-resident-comparator` (as in GPU_QUERY_FINAL_MATRIX.md):
deformed spheres Small 32×16, Medium 160×96, Huge 512×512, Giant
1152×1152, 4,096 queries per member, ×1 and ×10 members. Trueform 0.9.17
through the v3 query shim. Lanes:
- **gpu-only**: signed rows resident on the GPU, uncertain queries decided
  and fixed inside the clock.
- **gpu-cpu**: the GPU result emitted to host memory inside the clock.
- **cpu-only**: PhotonMesh CPU, exact predicates.
- **Trueform**: best of serial and parallel, host arrays.

Cells show the worse of two rounds (GPU) or the best (CPU, Trueform), as
median / p95 / p99 ms. Every PhotonMesh lane's EvenOdd sign was checked
against the CPU exact sign at every query (the run fails on any difference),
and none differed. Fallback is the share of queries the f32 screen could
not certify. The raw JSON files are in
results/2026-11-07-windows-exact-containment (`results/2026-11-07-windows-exact-containment/`).

`signed-even-odd`: random queries around the mesh.

| Case | gpu-only | gpu-cpu | cpu-only | Trueform | gpu-only vs cpu-only / TF (med) | Fallback |
|---|---|---|---|---|---|---:|
| Small ×1 | 0.177 / 0.259 / 0.395 | 0.183 / 0.208 / 0.240 | 0.768 / 1.102 / 1.286 | 0.855 / 1.453 / 2.024 | 4.8× / 4.8× | 0 / 4,096 |
| Small ×10 | 0.671 / 5.345 / 5.925 | 0.819 / 2.609 / 2.642 | 7.700 / 15.386 / 34.782 | 7.166 / 9.039 / 9.202 | 11.5× / 10.7× | 0 / 40,960 |
| Medium ×1 | 0.235 / 0.265 / 0.338 | 0.269 / 0.303 / 0.331 | 1.648 / 1.953 / 2.111 | 2.214 / 2.742 / 3.330 | 7.1× / 9.6× | 0 / 4,096 |
| Medium ×10 | 1.241 / 1.432 / 2.244 | 1.405 / 1.548 / 2.197 | 18.374 / 24.595 / 30.247 | 21.811 / 26.402 / 28.364 | 14.8× / 17.8× | 0 / 40,960 |
| Huge ×1 | 0.335 / 0.458 / 0.835 | 0.349 / 0.384 / 0.394 | 5.048 / 6.362 / 6.626 | 6.493 / 7.512 / 7.924 | 15.1× / 20.2× | 0 / 4,096 |
| Huge ×10 | 1.812 / 1.908 / 1.977 | 2.009 / 2.108 / 2.181 | 63.534 / 84.585 / 121.884 | 92.556 / 108.394 / 111.271 | 35.5× / 51.1× | 1 / 40,960 |
| Giant ×1 | 0.637 / 2.445 / 6.280 | 0.612 / 0.683 / 0.771 | 16.707 / 21.475 / 26.399 | 19.455 / 24.988 / 28.168 | 26.2× / 30.5× | 0 / 4,096 |
| Giant ×10 | 3.195 / 3.301 / 3.315 | 3.472 / 3.747 / 6.172 | 171.022 / 196.018 / 229.439 | 184.680 / 219.733 / 230.488 | 53.7× / 58.0× | 0 / 40,960 |

`signed-even-odd-surface` is the worst case for the screen: every query is
a mesh vertex, exactly on the surface.

| Case | gpu-only | gpu-cpu | cpu-only | Trueform | gpu-only vs cpu-only / TF (med) | Fallback |
|---|---|---|---|---|---|---:|
| Small ×1 | 0.204 / 0.230 / 0.341 | 0.258 / 0.350 / 0.596 | 0.862 / 1.202 / 1.292 | 0.338 / 0.412 / 0.443 | 4.2× / 1.7× | 25 / 4,096 |
| Medium ×1 | 0.203 / 0.238 / 0.279 | 0.222 / 0.252 / 0.267 | 1.773 / 4.048 / 6.119 | 0.800 / 1.921 / 2.637 | 9.2× / 3.9× | 0 / 4,096 |
| Medium ×10 | 0.679 / 0.753 / 1.191 | 0.873 / 1.181 / 1.378 | 19.455 / 45.917 / 74.901 | 6.319 / 11.916 / 13.996 | 28.6× / 9.3× | 3 / 40,960 |
| Huge ×1 | 0.221 / 0.239 / 0.357 | 0.245 / 0.251 / 0.255 | 2.215 / 3.214 / 3.998 | 0.833 / 2.363 / 3.184 | 10.5× / 3.8× | 0 / 4,096 |
| Giant ×1 | 0.251 / 0.344 / 0.446 | 0.276 / 0.294 / 0.462 | 3.703 / 5.814 / 8.493 | 1.024 / 1.867 / 2.632 | 14.7× / 4.2× | 0 / 4,096 |
| Giant ×10 | 1.358 / 2.138 / 8.528 | 1.567 / 3.422 / 5.670 | 111.243 / 209.461 / 271.954 | 17.441 / 35.957 / 41.820 | 83.9× / 12.8× | 0 / 40,960 |

The CPU and Trueform lanes of the surface rows varied between runs on the
shared machine (Giant ×10 cpu-only measured 26.2 ms in an earlier run of
this table). The GPU lanes did not vary. Ratios are paired per round.

The screen is what keeps the surface rows fast. Before the exact vertex
and zero-factor rules, all 100% of surface queries fell back. With one
queued write per fix, the host path cost 6–7 ms per ×1 batch; with the
scatter dispatch it cost 1.0–2.9 ms. Now the fallback rate is 0–0.6%.

Against the earlier f32 rule (GPU_QUERY_FINAL_MATRIX.md, branch
`gpu-w2/meshquery`), gpu-only medians on random queries are:
- Medium ×1: 0.235 vs 0.200 ms;
- Medium ×10: 1.241 vs 1.170 ms;
- Huge ×1: 0.335 vs 0.295 ms;
- Huge ×10: 1.812 vs 1.930 ms;
- Giant ×1: 0.637 vs 0.532 ms;
- Giant ×10: 3.195 vs 3.502 ms.

Single batches pay up to ~0.1 ms for mapping the record prefix, which
replaces the plain completion fence. Groups are unchanged or faster.
OrientedSheet (`signed`) was re-measured as a control: Medium ×1 0.200 ms,
Giant ×10 3.582 ms (0.200 and 3.589 ms before).

## Not yet exact

- **OrientedSheet sign.** It uses the closest triangle's winding normal in
  f32, so near-ties between triangles can still flip it.
- **Closest-point distances.** The exact reference is the f64 closest point
  on a certified nearest triangle. The GPU still picks the f32-nearest
  triangle and does not certify near-ties. Equal-distance ties keep the
  lowest source triangle (`SOURCE_TIES`). Distance values agree within f32
  error, and signs are exact.

# Crater WASM worker bindings

Internal `wasm-bindgen` bindings used by the Crater WebGPU workbench. The
package exposes the validated Rust mesh Boolean engine to a production Web
Worker, including persistent GPU state and deferred resident-field sessions.
It also exports a reusable `MeshQuery` BVH for browser picking: nearest,
bounded-nearest, all-hit, and transformed-instance raycasts preserve source
triangle IDs, barycentrics, normals, winding/front-face state, and arbitrary
triangle-soup incidence.
Packed `raycastBatch` input uses seven values per bounded ray and returns
flattened aligned hit arrays plus per-ray offsets; large threaded-Wasm batches
reuse the native adaptive parallel path without changing deterministic order.
The default constructor builds the trace-optimized hierarchy; static
`MeshQuery.withBuildStrategy(..., "fast-build")` selects lower preparation
latency when only a few queries are expected. `buildStrategy` reports the
active policy, and both policies return identical query semantics.

The browser package also exposes `PointCloudQuery`, flattened `PointNeighbors`,
PCA normal reports, radius/statistical outlier classifications, and
`voxelDownsample`. Exact duplicate samples remain independently queryable;
batch offsets, source indices, voxel groups, representatives, and
source-to-output maps preserve the native API's deterministic provenance.
These are CPU/Worker operations with optional threaded-Wasm batching, not GPU
or mesh-topology operations.

`offsetMesh` exposes CPU-materialized polygonal surface offset and open-sheet
thickening. Its topology policy is explicit: surface offsets can preserve
arbitrary manifold or non-manifold triangle soup, while thickening rejects
inputs that are not consistently oriented two-manifold sheets with boundaries.
The result includes flat mesh buffers, source-index provenance, generated wall
roles, before/after topology diagnostics, ambiguous-normal evidence, and the
optional conservative non-adjacent AABB candidate report. It is not an exact
Euclidean offset or a general Minkowski sum.

This crate is not published independently. Use the `crater-mesh` Rust crate for
the supported library API and see <https://github.com/UverseLabs/crater>
for the live workbench and build instructions.

MIT licensed (see `LICENSE`), copyright Uverse. Third-party notices are in
`THIRD-PARTY-NOTICES.md`.

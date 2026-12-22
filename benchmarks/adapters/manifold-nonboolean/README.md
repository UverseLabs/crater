# External Manifold non-Boolean adapter

This directory is a standalone competitor adapter for the audited Manifold
master revision `0d9abcd72a95a7b3c0ee937e16b644ef4028d40f`. That checkout's
CMake package reports version 3.5.1, so result rows deliberately label it
`3.5.1-reported master`, not a tagged 3.5.1 release.

Manifold remains external. This directory does not vendor it or link it into a
BoolCompute artifact. Manifold is licensed under Apache-2.0; obtaining the
dependency and retaining its license/notice files are the operator's
responsibility.

## Build from a verified external checkout

The source mode verifies `git rev-parse HEAD` before configuring:

```powershell
cmake -S benchmarks/adapters/manifold-nonboolean `
  -B target/manifold-nonboolean-adapter `
  -DCMAKE_BUILD_TYPE=Release `
  -DMANIFOLD_SOURCE_DIR=C:/external/manifold `
  -DBOOLCOMPUTE_ADAPTER_REVISION=<boolcompute-commit> `
  -DMANIFOLD_USE_BUILTIN_TBB=ON `
  -DMANIFOLD_DOWNLOADS=ON
cmake --build target/manifold-nonboolean-adapter `
  --config Release --target manifold_nonboolean_adapter --parallel 16
```

For an externally installed package, the operator must explicitly attest its
source revision. CMake fails closed if the attestation is absent or different:

```powershell
cmake -S benchmarks/adapters/manifold-nonboolean `
  -B target/manifold-nonboolean-adapter `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_PREFIX_PATH=C:/external/manifold/install `
  -DMANIFOLD_INSTALL_REVISION=0d9abcd72a95a7b3c0ee937e16b644ef4028d40f `
  -DBOOLCOMPUTE_ADAPTER_REVISION=<boolcompute-commit>
cmake --build target/manifold-nonboolean-adapter `
  --config Release --target manifold_nonboolean_adapter --parallel 16
```

## Serialized protocol

### Immutable first-hit adapter development checks

The immutable adapter now accepts:

```text
manifold_nonboolean_adapter raycast_first_parallel_4096 SCALE INPUT.obj THREAD_BUDGET OUTPUT.bcv --queries RAYS.f32le --samples N --warmup N
```

Set `BOOLCOMPUTE_MATRIX_WORKLOAD_MANIFEST_SHA256`,
`BOOLCOMPUTE_MATRIX_RUN_GROUP_ID`, `BOOLCOMPUTE_MATRIX_SEED=0`, and
`BOOLCOMPUTE_MATRIX_QUERY_EVIDENCE` (repository-relative path) to the matching
shared workload. Loading and exact native import auditing are outside operation
timing. Native all-hit allocation, sorting, nearest selection, segment-distance
conversion and ordered output allocation are inside timing. No ray renormalizing,
epsilon expansion or supplemental intersection kernel is used. Exact import
auditing rejects native geometry/topology changes instead of silently repairing
the input.

The native correctness suite for immutable `raycast_first_parallel_4096`
adapter development is:

```powershell
$env:MANIFOLD_RAY_ADAPTER = "C:/absolute/path/to/manifold_nonboolean_adapter.exe"
node --test benchmarks/scripts/test-manifold-ray-adapter.mjs
```

It uses synthetic closed-box inputs and 4,096 ordered seven-f32 ray records,
checks BCV1 kind-7 hit/distance/position output, malformed-query rejection,
open-input rejection and input immutability. Its manifest identity is explicitly
synthetic; these tests are not a performance report or cross-library certificate.
The inward face-origin probe emits a known native boundary mismatch as
`certified: false`. A passing limitation audit is not inclusive-boundary parity.
Do not add accepted matrix timings until the shared workload and independent
first-hit certificate pass.

Bring-up on 2026-09-07: Release build and five native CLI tests pass, including
query/BCV hash identities and preservation of the existing surface-area lane.
The Small shared fixture (482 vertices, 960 triangles) passed the independent
first-hit certificate for 4,096 rays: 3,072 hits, 1,024 misses, zero hit/miss
disagreements, zero distance error, maximum position L-infinity disagreement
`1.7881393432617188e-7`, and zero violations. Local development artifacts are in
`.local/manifold-ray-5779a32-preflight`. The adapter was built from dirty source;
three samples were used only for bring-up, not a performance acceptance run.
Medium and Huge subsequently passed the same independent certificate with
4,096 results each, 3,072 hits, 1,024 misses, zero hit/miss disagreements, zero
distance error, maximum position L-infinity disagreement `1.7881393432617188e-7`
and zero violations. Their local artifacts are
`.local/manifold-ray-ddf28c0-medium` and `.local/manifold-ray-ddf28c0-huge`.
These use the committed adapter with development revision label `ddf28c0` and
the saved clean `7f22946` PhotonMesh binary. Giant also passed all 4,096 results,
with 3,072 hits, 1,024 misses, zero distance error and zero violations; its maximum
position L-infinity disagreement is `2.384185791015625e-7`. Giant artifacts are in
`.local/manifold-ray-ddf28c0-giant`. Clean-source long-run comparisons and matrix
publication remain pending. Fixture passes do
not resolve the documented inward boundary-origin mismatch.

Source audit for unexpectedly slow large-mesh queries: pinned Manifold
`src/boolean3.cpp:592` builds a segment helper, queries collider candidates with
the segment's axis-aligned bounding box (`:634` and `:648`), evaluates its Boolean
intersection kernel for candidates, collects all hits and sorts them. The public
wrapper in `src/manifold.cpp:1151` forwards to that native implementation. The
adapter then selects the first hit. This is not a specialized nearest-hit tree
traversal. A diagonal segment's box can overlap substantially more geometry
than the segment itself. This is a source-based explanation to investigate,
not measured attribution of the entire runtime. Do not replace it with a
PhotonMesh tracer or shorten/epsilon-adjust rays to manufacture a comparison.

### Moving deformation and bounded first-hit development lane

The separate `manifold_refit_adapter` target accepts:

```text
manifold_refit_adapter input.bcr output.bch report.json THREAD_BUDGET
```

It reuses the stateful `BCREFIT1` / `BCRHIT01` protocol in
`../common/refit_stream.hpp`, not the immutable feature-matrix schema. Build with
the same verified external dependency configuration above, selecting target
`manifold_refit_adapter`. Match the MSVC runtime setting to the external TBB
package; for static `/MT` dependencies use
`-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded -DBUILD_SHARED_LIBS=OFF`.

This measures native `WarpBatch` maintenance followed by native `RayCast`, not
an indexed incremental refit API. At the pinned source, public WarpBatch copies
the native implementation; its implementation sorts vertices/faces, constructs
a fresh collider and updates normals. RayCast returns a sorted vector of **all**
segment intersections. Its distance is a parameter in `[0,1]`, so the adapter
selects the first hit and multiplies by the supplied ray bound. It does not
renormalize directions, expand intervals, reconstruct intersection positions or
substitute a BoolCompute geometry kernel.

The initial supported domain requires unique coordinates, referenced vertices,
nondegenerate triangles and exactly retained native manifold topology. Import
uses MeshGL64, with f32 input coordinates widened exactly to f64 and unique
source face IDs. It checks an exact vertex bijection and every oriented source
face after import. No Merge/Simplify/AsOriginal operation repairs rejected input.
Open, non-manifold or import-altered inputs do not produce a performance row.
This restricted lane does not imply BoolCompute lacks triangle-soup support.

Because WarpBatch reorders vertices and exposes no stable source IDs, an exact
coordinate-to-source-ID map recovers logical IDs inside each timed callback.
Map maintenance, simultaneous-update collision checks, dirty-face discovery and
degeneracy checks are timed too. Swapping coordinates in one update is allowed;
coincident final coordinates are rejected. Native copy/rebuild, all ray-hit
allocation/sorting/destruction, first-hit selection and ordered CPU output are
all charged to execution. Import, initial identity validation and scratch setup
are charged to preparation. Input decoding and output-file serialization remain
outside execution, as in the other native development adapters.

Regression command (run only when no benchmarks/builds are active):

```powershell
$env:MANIFOLD_REFIT_ADAPTER = '<absolute path to manifold_refit_adapter.exe>'
node --test benchmarks/scripts/test-manifold-refit-adapter.mjs
```

Ordinary regression rays hit face interiors. Exact endpoints and grazing rays
are separate capability diagnostics: the native source's inclusive final filter
does not prove kernel-level hit equivalence at every boundary. Do not turn a
boundary mismatch into a pass by adding tolerance or changing a query. Native
bring-up, short distributions and fresh-BoolCompute replay checks do not by
themselves certify the full feature matrix or independent 10k parity.

Audited source locations at the pin: `src/manifold.cpp` (public WarpBatch),
`src/impl.cpp` (Impl::WarpBatch), `src/sort.cpp` (SortGeometry), `src/impl.h`
(MeshGL import), and `src/boolean3.cpp` (Impl::RayCast).

### Immutable operation lane

Run exactly one benchmark process at a time:

```text
manifold_nonboolean_adapter OPERATION SCALE INPUT.obj THREAD_BUDGET [OUTPUT.bcv|-]
```

Supported operations are:

- `components_closed_shell`: decomposition of the supplied closed shell.
- `components_two_shells`: decomposition after making two translated copies.
- `vertex_normals_smooth`: finite unit per-vertex smooth normals.
- `surface_area`: one fresh surface-area query.
- `signed_volume`: one fresh positive closed-solid volume query.
- `area_and_volume`: both queries in one operation scope.
- `subdivision_midpoint_refine2`: planar-edge 1-to-4 midpoint refinement.
- `convex_hull`: closed 3D hull geometry.
- `curvature_normalized_scalar`: finite Gaussian curvature and unsigned mean
  curvature. The absolute mean removes orientation-sign convention from the
  common scalar subset; principal directions and feature labels are excluded.
- `slice_closed_z0`: closed-solid intersection polygons at `z=0` only.

Each process parses the OBJ, prepares a Manifold, then records the first call
and, by default, eleven warm calls on the same immutable prepared source. The five
manifest lanes execute one additional untimed warmup between the
one-shot and warm distributions, as required by the workload manifest. Every
result is forced inside timing, validated outside timing, canonically hashed,
and destroyed before the next sample. Import and preparation are separate.
There are no result-cache hits.

Trailing `--samples N` and `--warmup N` provide explicit long-run counts. The
[shared sampling protocol](../common/SAMPLING.md) documents historical defaults,
discarded-warmup validation and nearest-rank statistics (including the correction
for even-sized Manifold distributions; default eleven-sample statistics stay
unchanged).

Before running `surface_area`, `signed_volume`, `area_and_volume`,
`subdivision_midpoint_refine2`, or `convex_hull`, set the
identity supplied by the serialized matrix executor:

```powershell
$env:BOOLCOMPUTE_MATRIX_WORKLOAD_MANIFEST_SHA256 = '<normalized tracked manifest SHA-256>'
$env:BOOLCOMPUTE_MATRIX_RUN_GROUP_ID = '<one serialized run group>'
$env:BOOLCOMPUTE_MATRIX_SEED = '0'
```

All three values are mandatory. The manifest digest must be 64 lowercase hex
digits, the run group must be nonempty, and the seed must equal the current
manifest seed, zero. These lanes emit the complete
`boolcompute-cross-library-equivalence-1` identity both at top level and under
`matrix_lane.validation`, plus an independent `input_validation` binding.

Input identity uses portable SHA-256 over the exact ordered indexed f32 mesh
(`sha256-indexed-f32le-u32le-v1`) and a separate orientation-preserving,
cyclically normalized exact-f32 face soup
(`sha256-oriented-face-soup-exact-f32-v1`). The f32 AABB extrema are promoted
exactly to f64 for `aabb-diagonal-f64-v1`; both its JSON number and exact f64
bits are recorded. Diagnostic output FNV follows the manifest's q1e-6 scalar,
scalar-pair, or oriented face-soup order. Measurement semantic SHA-256 covers
an `u64le` value count followed by the one or two ordered f64 values.
Subdivision semantic SHA-256 covers the exact cyclically normalized, sorted
oriented f32 face soup. All twelve materialized measurement values are retained
in `numeric_output_samples`.

Each scalar sample must be finite and have the declared arity. Low-bit
variation from native parallel reductions is retained, not erased or rejected;
the external neutral Neumaier-oracle certificate validates every timed value.

For manifest lanes, the optional final path exports the exact
validation envelope. Pass `-` or omit it to hash without writing:

```text
bytes 0..3    ASCII "BCV1"
bytes 4..7    u32le kind 4 (scalars)
bytes 8..15   u64le scalar count (1 or 2)
remaining     ordered f64le values
```

Subdivision instead uses kind 5, an output-triangle count, and one sorted
36-byte oriented xyz-f32le record per child triangle.

The result records both the SHA-256 of the complete BCV1 file and the separate
counted semantic scalar SHA-256. Sidecar export and all hashing are outside the
timed operation.

One invocation emits one compact JSON object on stdout. `matrix_engine` and
`matrix_lane` are fragments for a `boolcompute-feature-matrix-run-1` artifact.
All rows are intentionally `publishable: false`: their local topology and
quality gates can prove that Manifold produced a stable valid result, but the
matrix assembler must still compare canonical output against the corresponding
BoolCompute lane before publishing a multiplier.

## Equivalence limits

These lanes cover only a narrow common contract. Manifold's solid constructor
rejects open or non-manifold triangle soups, so the adapter tests both as
capability probes and never publishes them as timed comparisons. Component
decomposition consequently means edge-connected components of valid oriented
closed shells only.

The normals lane does not claim parity with every BoolCompute weighting or
sharp-edge policy. Curvature excludes boundary validity, principal curvature
directions, shape indices, provenance, and topology diagnostics. Slice excludes
open contours, tangent/coplanar diagnostics, source provenance, segment graphs,
isobands, and mesh splitting. Convex-hull publication additionally requires
the exact sorted triangulation-independent hull-vertex set to match; enclosing
volume alone is insufficient, while facet grouping and triangulation are
outside this common subset.

Use exported procedural fixtures shared by all adapters, for example:

```powershell
$exe = 'target/manifold-nonboolean-adapter/Release/manifold_nonboolean_adapter.exe'
$ops = @(
  'components_closed_shell', 'components_two_shells',
  'vertex_normals_smooth', 'surface_area', 'signed_volume',
  'area_and_volume', 'subdivision_midpoint_refine2', 'convex_hull',
  'curvature_normalized_scalar', 'slice_closed_z0'
)
foreach ($op in $ops) {
  foreach ($scale in @('small','medium','huge','giant')) {
    & $exe $op $scale ".local/fixed-b-obb-fixtures/$scale-a.obj" 16
    if ($LASTEXITCODE -ne 0) { throw "$op/$scale failed" }
  }
}
```

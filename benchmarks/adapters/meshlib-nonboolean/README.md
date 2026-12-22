# External MeshLib non-Boolean adapter

This directory contains a standalone benchmark adapter for the pinned MeshLib
revision `9009f67556f9d24ef9747a9292d1a0383b54bd03`. It does not vendor MeshLib,
link MeshLib into BoolCompute, or make MeshLib part of a shipped BoolCompute
artifact. The operator must provide an external checkout/build or installation.

The pinned MeshLib checkout's `LICENSE` grants non-commercial, evaluation, and
educational use and says commercial use requires separate licensing from AMV
Consulting. Supplying MeshLib and confirming that the intended benchmark use is
licensed are the operator's responsibility. This adapter is BoolCompute project
code; it does not alter or broaden MeshLib's license.

## Build

With an installed external package:

```powershell
cmake -S benchmarks/adapters/meshlib-nonboolean `
  -B target/meshlib-nonboolean-adapter `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_PREFIX_PATH=C:/external/meshlib/install `
  -DBOOLCOMPUTE_ADAPTER_REVISION=<boolcompute-commit>
cmake --build target/meshlib-nonboolean-adapter `
  --config Release --target meshlib_nonboolean_adapter --parallel 16
```

The focused convex point-set/BCV1 protocol check performs one untimed tetrahedron
hull and requires no fixture or matrix environment:

```powershell
target/meshlib-nonboolean-adapter/Release/meshlib_nonboolean_adapter.exe `
  --self-test-convex-protocol
```

As with normal adapter runs, MeshLib's runtime DLL directory must be available
on the process `PATH`.

The focused point-cloud identity, native projection, and BCV1 kind-8 check is
also untimed and self-contained:

```powershell
target/meshlib-nonboolean-adapter/Release/meshlib_nonboolean_adapter.exe `
  --self-test-pointcloud-protocol
```

Or use a completed external source build. When the checkout contains `.git`,
configuration rejects any revision other than the audited pin:

```powershell
cmake -S benchmarks/adapters/meshlib-nonboolean `
  -B target/meshlib-nonboolean-adapter `
  -DMESHLIB_SOURCE_DIR=C:/external/MeshLib `
  -DMESHLIB_BUILD_DIR=C:/external/MeshLib-build `
  -DBOOLCOMPUTE_ADAPTER_REVISION=<boolcompute-commit>
cmake --build target/meshlib-nonboolean-adapter `
  --config Release --target meshlib_nonboolean_adapter --parallel 16
```

For source/build mode, the external MeshLib build must expose `MRMesh` in its
ordinary `bin` or `lib` directory and must use release-compatible runtime and
iterator settings. Installed-package mode uses `MeshLib::MRMesh`.

## Serialized protocol

Run exactly one benchmark process at a time:

```text
meshlib_nonboolean_adapter OPERATION SCALE INPUT.obj THREAD_BUDGET [QUERY.bcq|-] [OUTPUT.bcv|-]
```

The fifth and sixth arguments are positional. Use `-` when a slot is absent.
The mesh closest-point, point-cloud closest-point, and raycast operations require
`QUERY.bcq` and fail closed if it is missing. All other operations reject a query sidecar. `OUTPUT.bcv` is optional
for every operation; when supplied, the adapter writes the exact validation
payload whose SHA-256 is recorded in JSON. Local CLI paths are never copied
into JSON.

Every invocation also requires these environment variables:

- `BOOLCOMPUTE_MATRIX_WORKLOAD_MANIFEST_SHA256`: the 64-lowercase-hex SHA-256
  of the frozen workload manifest.
- `BOOLCOMPUTE_MATRIX_RUN_GROUP_ID`: the assembly run-group identifier.
- `BOOLCOMPUTE_MATRIX_SEED`: the manifest seed, currently exactly `0`.

Query operations additionally require
`BOOLCOMPUTE_MATRIX_QUERY_EVIDENCE`, containing the repository-relative tracked
query-sidecar path. This evidence path is emitted verbatim in
`matrix_identity`; the local CLI path is never emitted.

Supported operation IDs are:

- `closest_point_scalar_4096`: 4,096 native scalar queries on a prepared tree.
- `closest_point_parallel_4096`: MeshLib's native parallel batch projector
  (the canonical matrix ID is shared with BoolCompute's ordered parallel lane).
- `raycast_first_parallel_4096`: MeshLib's native parallel bounded first-hit
  ray batch on a prepared tree.
- `pointcloud_closest_parallel_4096`: MeshLib's native parallel
  `PointsProjector` batch against the prepared source-order input-vertex point
  cloud.
- `components_edge`: full face labels using shared-edge incidence.
- `components_vertex`: full face labels using shared-vertex incidence.
- `face_normals`: one unit normal per source face.
- `vertex_normals_area`: area-weighted unit normals per source vertex.
- `area_and_volume`: MeshLib's common area plus signed-volume work.
- `clean_epsilon_same_winding`: `2e-5` epsilon weld, same-winding duplicate
  removal behavior, and valid half-edge geometry.
- `convex_hull`: MeshLib's closed 3D hull of every identical imported mesh
  vertex, compared using the exact triangulation-independent hull-point set.

Use the exact same exported OBJ for BoolCompute and MeshLib. A normal run uses a
fresh process for every operation/scale row. The adapter excludes OBJ import,
topology construction, input audit, query-sidecar loading/validation, and
prepared-tree construction from operation timing. It reports the first timed
call, performs one untimed warm-up, then reports eleven timed warm samples by
default. Trailing `--samples N` and `--warmup N` override these counts; see the
[shared sampling protocol](../common/SAMPLING.md).
Output allocation and mesh copying required by the public operation are
included. Output encoding, hashing, export, and validation are outside the
timed region. No platform `sin`/`cos` query generator remains in the adapter.

Each invocation writes one compact JSON object to stdout. `matrix_engine` and
`matrix_lane` are schema-shaped fragments for the feature-matrix assembler;
`matrix_feature_id` and `matrix_case_id` identify the destination row. Every
adapter lane deliberately has `publishable: false`. Matrix assembly may change
that only after comparing its canonical digest and contract to the matching
BoolCompute run on the same fixture and hardware.

The frozen workload manifest currently maps seven MeshLib operations into a
complete `matrix_identity`: scalar and parallel closest point,
parallel first-hit raycast, `components_vertex`, face normals, area-weighted vertex normals, and the
area/volume pair. `components_edge` and `clean_epsilon_same_winding` remain
explicit audit-only operations because the frozen manifest has no MeshLib
alias for their narrower contracts; their `matrix_identity` is `null` and they
remain non-publishable. `convex_hull` uses the complete schema-1 identity and
exact BoolCompute/Manifold point-set contract under the append-only
`feature-workload-manifest-hull-v1.json`. Pass that file to BoolCompute and
the assembler using `--workloads`, and bind its normalized SHA-256 into both
competitor adapters. The original manifest remains unchanged; results made
against its hash cannot be reused as hull-v1 evidence.
`pointcloud_closest_parallel_4096` is promoted by the separate append-only
`feature-workload-manifest-pointcloud-v1.json`. This preserves all evidence
pinned to the original frozen manifest while allowing a matching BoolCompute
lane and full-output certificate to publish the point-cloud comparison.

## Exact sidecars and SHA-256 binding

The shared query sidecar is an exact, fixed-size raw payload:

```text
repeat exactly 4096 times:
  f32le x, f32le y, f32le z
```

The adapter rejects the file unless its size is exactly 49,152 bytes and every
coordinate is finite. Query order and f32 bits are preserved. Cross-library
query identity is SHA-256 over ASCII `bc-query-grid-v1`, one NUL byte, the
fixed count as `u32le`, and the raw payload. JSON identifies this as
`sha256-tag-count-payload-v1` and also records a separate SHA-256 over the
literal file bytes.

The raycast lane uses a separate 114,688-byte sidecar with exactly 4,096
records of origin xyz, normalized direction xyz, and positive maximum distance
as seven `f32le` values. Its domain tag is `bc-ray-grid-v1` plus NUL. MeshLib
receives those exact rays through `multiRayMeshIntersect`; the adapter neither
regenerates nor renormalizes them.

`BCV1` is the exact output validation file:

```text
byte[4]  magic = "BCV1"
u32le    kind
u64le    record_count
payload  kind-specific records
```

Kinds and records are:

- `1`, nearest: `triangle u32le, distance_squared f32le, x/y/z f32le` in
  query order.
- `2`, components: first-occurrence-normalized `label u32le` in source-face
  order.
- `3`, normals: `x/y/z f32le` in source face or vertex order.
- `4`, scalar values: `f64le`, area then signed volume.
- `5`, cleanup: one orientation-preserving triangle face-soup record with nine
  exact `f32le` coordinates. Each face is rotated to its lexicographically
  least cyclic representation by unsigned raw f32 bit patterns, then faces
  are sorted by those same unsigned patterns. Winding is never reversed and
  signed-zero bit patterns remain distinct.
- `6`, convex hull: sorted and exactly deduplicated hull vertex `x/y/z f32le`
  records, ordered lexicographically by their unsigned raw f32 bit patterns.
  Facet grouping, triangulation, and source vertex indices are excluded, while
  signed-zero bit patterns remain distinct.
- `7`, first ray hit: `hit u32le, distance f32le, x/y/z f32le` in ray order;
  misses use a zero flag and four positive-zero `f32le` values.
- `8`, point-cloud nearest: source point `u32le`, squared distance `f32le`, and
  closest source-point `x/y/z f32le` in query order. The semantic exact hash
  excludes the source point ID and covers the ordered squared-distance/xyz
  records, matching the numeric common subset used for cross-library
  certification.

The JSON records the domain-separated query SHA-256 when applicable and the
BCV1 byte SHA-256 for every operation, even if no output file was requested.
It also records the payload algorithm and record count. Ordered input geometry is
independently bound by SHA-256 over `vertex_count u64le`, `triangle_count
u64le`, ordered vertex xyz `f32le`, then ordered triangle indices `u32le`.
The semantic exact-output SHA-256 is separate from the BCV1 file hash: it uses
the workload manifest's `u64le` record count followed by its operation-specific
payload, excluding the BCV1 header and excluding nearest-result triangle IDs.
The area/volume lane additionally publishes its two complete values as
`matrix_lane.validation.numeric_output` and retains the one-shot plus eleven
warm results in `numeric_output_samples`; these are not summary substitutes
for the exact BCV1 binding.

Exact topology/vector lanes reject any cross-sample materialized change.
Scalar measurement lanes require finite, correctly shaped native outputs and
retain every timed value; the external neutral Neumaier-oracle certificate
checks all twelve values rather than incorrectly requiring bit-identical
parallel reductions.

Each comparable row also emits `input_validation`, binding the ordered indexed
input SHA-256, the independently canonicalized exact oriented-face-soup
SHA-256, and the independently scanned f64 AABB diagonal plus its exact f64 bit
pattern. The same values are duplicated in `matrix_identity` together with the
manifest hash, run group, seed, output count/order, canonical FNV digest,
semantic exact-output SHA-256, and query identity where applicable.

## Equivalence boundaries

Closest-point output is compared in input-query order using squared distance,
closest position, validity, and canonical `1e-6` quantization. The MeshLib face
identifier is retained in the exact digest but omitted from the canonical
digest because equivalent implementations may assign a different face on a
geometric tie.

Component labels are normalized by first occurrence before canonical hashing.
The edge and vertex policies remain separate, especially for non-manifold
inputs. Normal vectors are source-order and quantized component-wise. Cleanup
uses an orientation-preserving, vertex-index-independent canonical triangle
digest. It is a deliberately narrow geometry contract: no parity is claimed
for attributes, materials, provenance, arbitrary duplicate policies, or the
default BoolCompute cleanup configuration. `area_and_volume` is not equivalent
to BoolCompute's larger measurement bundle.

Convex-hull equivalence requires the complete exact sorted hull-vertex set to
match. Enclosing volume or a quantized digest alone is insufficient. Facet
grouping and triangulation are deliberately outside this common subset.

MeshLib may leave invalid ID slots after cleanup. Canonical validation compacts
those IDs outside the timed region, but the benchmark does not falsely charge
or credit either library with an output-compaction API it did not execute.

The previous finite-segment MeshLib runner remains an untracked local audit
fixture and is intentionally not folded into this adapter: it consumes a
different binary segment/reference protocol and currently has no matching
schema-1 BoolCompute lane. Publishing its timings through this OBJ protocol
would create a misleading workload mismatch.

The point-cloud query lane treats every imported source-order mesh vertex as
one valid point and deliberately ignores triangle topology. OBJ loading, point
cloud construction, AABB-tree preparation, and exact query-sidecar loading are
outside timing. The timed scope is the native 4,096-query `PointsProjector`
batch plus ordered result materialization. Future publication must bind every
query result and explicitly handle equal-distance alternate minimizers; a
summary distance statistic or quantized digest is insufficient.

The `meshlib_collision_probe` target is untimed and checks four one-face
collision capability cases against the pinned native `findCollidingTriangles`
API. It preserves source face ID 0 and demonstrates that the native routine
does not report coplanar positive-area overlap. The matching PhotonMesh test
and the proposed, explicitly coplanar-ignoring pair-set benchmark contract
are documented in `benchmarks/COLLISION_COMPARISON_CONTRACT.md`. No collision
performance row follows from this probe.

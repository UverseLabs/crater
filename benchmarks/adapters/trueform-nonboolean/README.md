# External Trueform 0.9.17 non-Boolean adapter

This directory contains a standalone competitor adapter. It does not vendor
Trueform, link Trueform into BoolCompute, or make Trueform part of any shipped
BoolCompute artifact. The resulting executable links only to an externally
supplied Trueform 0.9.17 package or source checkout.

Trueform is dual licensed. Its repository describes noncommercial use under
the PolyForm Noncommercial License 1.0.0 and requires a separate commercial
agreement for commercial or production use. Supplying Trueform and confirming
that the intended benchmark use is licensed are the operator's responsibility.

## Build

Use a pinned external installation:

```powershell
cmake -S benchmarks/adapters/trueform-nonboolean `
  -B target/trueform-nonboolean-adapter `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_PREFIX_PATH=C:/external/trueform-0.9.17/install `
  -DTRUEFORM_REVISION=2c2c6b09b4f1ccf6c39d8ae70e454540db6ee143 `
  -DBOOLCOMPUTE_ADAPTER_REVISION=<boolcompute-commit>
cmake --build target/trueform-nonboolean-adapter `
  --config Release --target trueform_nonboolean_adapter --parallel 16
```

Or point at a pinned external source checkout. All Trueform dependency and
license options remain external and explicit:

```powershell
cmake -S benchmarks/adapters/trueform-nonboolean `
  -B target/trueform-nonboolean-adapter `
  -DTRUEFORM_SOURCE_DIR=C:/external/trueform `
  -DTRUEFORM_REVISION=2c2c6b09b4f1ccf6c39d8ae70e454540db6ee143 `
  -DBOOLCOMPUTE_ADAPTER_REVISION=<boolcompute-commit> `
  -DTF_USE_SYSTEM_LIBS=ON `
  -DTF_BUILD_TESTS=OFF `
  -DTF_BUILD_BENCHMARKS=OFF `
  -DTF_BUILD_EXAMPLES=OFF `
  -DTF_BUILD_PYTHON=OFF `
  -DTF_BUILD_TYPESCRIPT=OFF
cmake --build target/trueform-nonboolean-adapter `
  --config Release --target trueform_nonboolean_adapter --parallel 16
```

The adapter accepts only the declared version `0.9.17`; the operator must also
verify that the supplied package or checkout is that version. Record its full
revision with `TRUEFORM_REVISION`; rows expose
`publication_metadata_complete: false` when either revision is `unreported`,
and those diagnostic rows must not be published.

## Serialized protocol

Run exactly one benchmark process at a time. One invocation emits one compact
JSON adapter row on stdout. Its `matrix_engine` value matches the schema's
engine definition, and `matrix_lane` is directly insertable as a lane in a
`boolcompute-feature-matrix-run-1` case. `matrix_feature_id` and
`matrix_case_id` identify the destination. The remaining fields retain
adapter-specific audit evidence that the narrower matrix lane cannot express:

```text
trueform_nonboolean_adapter OPERATION SCALE INPUT.obj THREAD_BUDGET [QUERY.raw|-] [OUTPUT.bcv|-]
```

`QUERY.raw` is required for `bvh_build`,
`closest_point_scalar_4096`, `closest_point_parallel_4096`, and
`raycast_first_parallel_4096`. These lanes fail
closed when it is missing or `-`; they never synthesize queries locally. For a
non-query operation, omit the last two arguments or pass `- OUTPUT.bcv` to
request validation export. Supplying a query file to a non-query operation is
an error. `OUTPUT.bcv` is optional for every operation; the adapter always
constructs and hashes the same bytes even when it does not write the file.

Every invocation also requires these environment variables:

- `BOOLCOMPUTE_MATRIX_WORKLOAD_MANIFEST_SHA256`: the 64-character lowercase
  SHA-256 identity of the tracked workload manifest, using its declared LF
  normalization rule.
- `BOOLCOMPUTE_MATRIX_RUN_GROUP_ID`: the non-empty serialized run-group ID
  shared by all producers in the run.
- `BOOLCOMPUTE_MATRIX_SEED`: the unsigned decimal manifest seed (`0` for the
  frozen workload).
- `BOOLCOMPUTE_MATRIX_QUERY_EVIDENCE`: required only for query lanes. Its value
  is emitted verbatim and must be a forward-slash, repository-relative tracked
  evidence path naming the same file as `QUERY.raw`. Absolute, parent-traversal,
  backslash, `.local`, and mismatched paths are rejected.

Supported operation IDs are:

- `bvh_build`
- `closest_point_scalar_4096`
- `closest_point_parallel_4096`
- `raycast_first_parallel_4096`
- `components_manifold`
- `components_edge`
- `face_normals`
- `vertex_normals_uniform`
- `surface_area`
- `signed_volume`
- `clean_exact`
- `neighborhoods_within2`

Only the manifest scales `small`, `medium`, `huge`, and `giant` are accepted.

Use the exported procedural Mesh A fixtures and a fresh process for every row:

```powershell
$exe = 'target/trueform-nonboolean-adapter/Release/trueform_nonboolean_adapter.exe'
$env:BOOLCOMPUTE_MATRIX_WORKLOAD_MANIFEST_SHA256 = '<normalized-manifest-sha256>'
$env:BOOLCOMPUTE_MATRIX_RUN_GROUP_ID = 'one-serialized-machine-run'
$env:BOOLCOMPUTE_MATRIX_SEED = '0'
$ops = @(
  'bvh_build',
  'closest_point_scalar_4096',
  'closest_point_parallel_4096',
  'raycast_first_parallel_4096',
  'components_manifold',
  'components_edge',
  'face_normals',
  'vertex_normals_uniform',
  'surface_area',
  'signed_volume',
  'clean_exact'
)
$scales = @('small', 'medium', 'huge', 'giant')
New-Item -ItemType Directory -Force '.local/trueform-validation' | Out-Null
foreach ($op in $ops) {
  foreach ($scale in $scales) {
    $input = ".local/fixed-b-obb-fixtures/$scale-a.obj"
    $output = ".local/trueform-validation/$op-$scale.bcv"
    if ($op -in @('bvh_build', 'closest_point_scalar_4096',
                  'closest_point_parallel_4096', 'raycast_first_parallel_4096')) {
      $suffix = if ($op -eq 'raycast_first_parallel_4096') { 'rays' } else { 'queries' }
      $query = "benchmarks/fixtures/feature-matrix/$scale-$suffix.f32le"
      $env:BOOLCOMPUTE_MATRIX_QUERY_EVIDENCE = $query
      & $exe $op $scale $input 16 $query $output
    } else {
      Remove-Item Env:BOOLCOMPUTE_MATRIX_QUERY_EVIDENCE -ErrorAction SilentlyContinue
      & $exe $op $scale $input 16 - $output
    }
    if ($LASTEXITCODE -ne 0) { throw "$op/$scale failed" }
  }
}
```

Input import, exact query-sidecar import, prepared-tree construction for query
lanes, and post-timing certification are reported separately and excluded from
resident operation timing. `one_shot_ms` is the first operation call in the
fresh process. `warm_samples_ms` defaults to eleven later calls; median,
nearest-rank p95/p99, and MAD are derived only from those measured values.
Trailing `--samples N` and `--warmup N` options enable explicit long-run settings;
see the [shared sampling protocol](../common/SAMPLING.md). Historical defaults
remain eleven samples and zero discarded warmups.

`closest_point_parallel_4096` is explicitly an adapter-parallel TBB batch over
Trueform's scalar API. It is never presented as a native Trueform batch call and
must remain separate from `closest_point_scalar_4096`.

`neighborhoods_within2` prepares `make_vertex_link` once and separately reports
that preparation. Each timed invocation calls native `make_k_rings(link, 2,
false)`, materializes its owned packed output, and sorts each block in parallel
by source neighbor ID. Sorting is included in timing; no adapter deduplication,
repair, or result cache is used. The complete BCV1 output is validated after
every one-shot, warmup, and measured call. Open/non-manifold and isolated-vertex
inputs are allowed for this lane, provided the nonempty indexed input is finite
and in range; the other lanes retain their existing input restrictions.

Its BCV1 kind is `11` (`vertex-neighborhoods`): the header record count is the
source vertex count, followed by `n+1` little-endian u64 offsets (first zero) and
the sorted little-endian u32 neighbor IDs. The native buffer uses signed 32-bit
offsets; widening for the sidecar is outside timing. Semantic SHA-256 and
diagnostic FNV-1a hash the u64 source count followed by the complete payload.
This lane requires the `vertex-neighborhood-certificate` workload validation
mode before publication; successful adapter-local validation alone is not a
cross-library equivalence certificate.

## Equivalence and validation

The shared query payload is byte-exact and little-endian:

```text
raw-ordered-xyz-f32le-v1 query sidecar
  all bytes     4096 ordered records of xyz f32 (12 bytes per record)
```

The adapter rejects any other size or any non-finite coordinate.
Query identity is SHA-256 over ASCII `bc-query-grid-v1`, a NUL byte, the
`u32`-little-endian count 4096, and the raw payload, in that order. Its
algorithm ID is `sha256-tag-count-payload-v1`.
There is no fallback query generator, so benchmark paths do not depend on libm
trigonometric results.

`raycast_first_parallel_4096` instead consumes exactly 4,096 seven-f32 records:
origin xyz, an already-normalized direction xyz whose bits are preserved, and
a positive maximum distance. Its identity tag is `bc-ray-grid-v1` plus NUL;
the count and payload hashing rule is otherwise identical. The adapter uses a
prepared Trueform AABB tree and a TBB-parallel batch over Trueform's scalar
first-hit API; it never regenerates or renormalizes the shared rays.

Exact validation export uses this little-endian envelope:

```text
BCV1 validation sidecar
  bytes 0..3    ASCII "BCV1"
  bytes 4..7    u32 kind
  bytes 8..15   u64 record count
  remaining     kind-specific payload
```

Kinds and payloads are:

- `1`: nearest result records: triangle `u32`, squared distance `f32`, and
  closest xyz `f32`, in query order.
- `2`: component labels `u32`, in source-face order, normalized by assigning
  IDs at first occurrence.
- `3`: normal xyz `f32`, in source face or vertex order as declared by the
  operation.
- `4`: one scalar value encoded as `f64`.
- `5`: cleaned canonical oriented face soup. Each record is nine exact `f32`
  coordinates. Cyclic rotations preserve winding; the lexicographically
  smallest unsigned raw-f32-bit rotation is selected and records are sorted by
  the same keys, preserving signed-zero distinctions.
- `7`: first-ray-hit records: `u32` hit flag followed by linear distance and
  hit xyz as `f32`, in query order. Miss records contain a zero flag and four
  positive-zero `f32` values; implementation-specific face IDs are excluded.

The fixture and `sidecars` metadata records portable SHA-256 (lowercase hex)
for three exact byte domains: input geometry serialized as vertex/face counts
`u64`, source xyz `f32`, and triangle indices `u32`; the tagged query identity
when present; and the complete `BCV1` bytes. It also reports format, kind,
payload algorithm, record count, and value count without exposing local
filesystem paths. Scalar operation values are duplicated as the
`matrix_lane.validation.numeric_output` array so matrix assembly can compare
numeric results without decoding `BCV1`; all twelve one-shot and warm values
are emitted in `numeric_output_samples`.

The `BCV1` file SHA-256 binds the complete exported envelope. A separate exact
semantic SHA-256 follows the workload manifest: count plus distance/point
payload (excluding implementation-specific triangle IDs), normalized labels,
ordered normals, promoted `f64` scalars, or canonical oriented face soup as
appropriate. Every one-shot and warm result is certified outside its timed
window. Exact topology/vector lanes fail if their materialized bytes change.
Scalar measurement lanes instead retain every finite timed value for the
neutral Neumaier-oracle certificate, because a valid parallel reduction may
vary in its final low bits without changing the declared numeric contract.

Each row carries a complete `matrix_identity` block frozen to
`boolcompute-cross-library-equivalence-1`. It maps `components_manifold` to
`components_manifold_edge` and the historically named `components_edge` to
`components_vertex`; all other operation IDs are already canonical. The block
binds canonical case/feature/contract IDs, exact and q1e-6 input/output hashes,
input scale, counts/order, residency, shared query identity/evidence, manifest
identity, seed, and operation count. `unique_operations` and
`exact_result_cache_allowed` remain false.

Top-level `input_validation` independently binds the parsed OBJ using
`sha256-indexed-f32le-u32le-v1`,
`sha256-oriented-face-soup-exact-f32-v1`, and `aabb-diagonal-f64-v1`, including
the exact hexadecimal f64 scale bits. Signed-zero input bits remain distinct in
both exact hashes.

Every row declares its narrow common contract. The adapter emits exact and
quantized canonical FNV-1a digests, operation-specific counts/scalars, invalid
result counters, and a canonicalization description. Quantized values use a
`1e-6` world-unit quantum. Matrix assembly must compare these fields against
the matching BoolCompute lane before publishing a performance multiplier.

The historical operation ID `components_edge` invokes Trueform's
`make_edge_connected_component_labels`, whose actual contract connects faces
that share any vertex. Its matrix equivalent is therefore BoolCompute vertex
connectivity. `components_manifold` connects faces only across exactly-two-use
edges; it is equivalent to a manifold-edge reference lane, not BoolCompute's
ordinary edge connectivity on a non-manifold input.

All rows also run a synthetic three-face non-manifold probe. The shared edge is
incident to three triangles: manifold-edge connectivity must return three
components, while Trueform's vertex-connected policy must return one. Cleanup
is comparable only on clean, attribute-free indexed triangle fixtures; it does
not establish parity for attributes, materials, provenance, duplicate winding,
or adversarial triangle soups. Uniform vertex normals are not a baseline for
BoolCompute's area- or angle-weighted modes.

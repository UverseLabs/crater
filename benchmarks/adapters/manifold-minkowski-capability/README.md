# Manifold convex Minkowski capability diagnostic

This is an **untimed full-output capability probe**, not a benchmark or a
publishable parity lane. Native source is pinned to Manifold
`0d9abcd72a95a7b3c0ee937e16b644ef4028d40f`. CMake checks the external checkout
revision and cleanliness, enables its ordinary parallel backend without a
thread cap, and disables diagnostic timing/debug and dependency downloads.

For each MIP1 input, all three calls construct fresh owned point buffers,
build native `Manifold::Hull` for BOTH operands, invoke `MinkowskiSum`, and
materialize complete owned `GetMeshGL64` and `GetMeshGL` exports for the inputs
and result. No native input hull, operation result or output is reused.
Every vertex/index/merge/run/face/tangent/tolerance field is retained. Native
original IDs remain verbatim across repeats; they are not PhotonMesh source-pair
provenance. Doubles are exported as exact hex bit strings, not silently rounded
away. There is no output welding, repair, simplification or post-output hull.

The two-operand MIP1 framing is tagged, little-endian and finite-f32:
`MIP1`, version u32=1, operation u32=0 (sum), `LPTS` count/xyz bit records,
`RPTS` count/xyz bit records, `END1`, exact EOF. Each operand has at most 4096
points, the pair product at most 1048576, and the file at most 131072 bytes.
The loader allocates/reads at most MAX_BYTES+1 and checks size changes.
Counts of zero are decodable for mismatch controls, not admitted solid cases.

## Restricted proposed geometry contract and failed gate

The proposed four full-solid cases use exactly representable dyadic convex
prisms, with an origin-containing RIGHT operand. This restriction matters:
the pinned native implementation unions A with its computed sum, so general
right-translated operands need not equal PhotonMesh's convex A+B. Native empty
operand/affine-hull behaviour also does not match PhotonMesh's explicit affine
Minkowski classifications. Native MinkowskiDifference is erosion, not
PhotonMesh's A+(-B); this producer deliberately supports sum only.

The parent-executed frozen v2 capability at source 1d506fe4 FAILED the overall
four-fixture native geometry gate: the larger aligned result's triangle 96 was
exactly collinear in BOTH f32 and f64 exports, in all three fresh repeats.
PhotonMesh's complete rich outputs passed 12/12 checks. Native NoError status
did not establish a valid nondegenerate indexed solid. The failure is retained;
the triangle is not removed, welded or excused by a tolerance.

Consequently no timings, speedup, competitor parity admission or completed
feature coverage follow from this diagnostic. PhotonMesh richer owned hull,
provenance and count reports are independently audited; cross-library rich
provenance/report equality is explicitly NOT claimed. The overall admitted
geometry contract must pass before any future performance campaign.

## Build/run interface

Configure this directory with the actual `MANIFOLD_SOURCE_DIR`,
`MINKOWSKI_SOURCE_STATE` (full commit plus truthful clean/development suffix),
and existing TBB/dependency routing. Target:
`manifold_minkowski_capability_probe`. Invoke the executable with exactly one
absolute `.mip` path; retain raw stdout/stderr and exit status.
Successful parsing emits three complete JSONL operation records; parser/runtime
exceptions emit a diagnostic error record and return 2. An operation record's
`status:"ok"` means native error codes were NoError, NOT oracle quality success.
The supplied source stamp is evidence, not execution attestation.

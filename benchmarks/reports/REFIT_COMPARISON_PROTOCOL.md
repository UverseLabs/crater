# Stateful refittable-query comparator bring-up

Feature: `spatial.refittable-mesh-query`. This is an **additional moving-state
workload**, not a reinterpretation of existing immutable-repeat artifacts. The
native runners retain their development records; the tracked refit manifest,
strict result-fragment bridge, moving certificate, and serialized campaign driver
can now promote only fresh, fully certified runs into schema-1 matrix rows. Native
Trueform, MeshLib and Manifold adapters implement the shared stream. Manifold
has a restricted exact-retention import domain and a known inward face-origin
hit mismatch; see its [adapter contract](../adapters/manifold-nonboolean/README.md).
Independent
certificates, clean-source runs, and formal matrix integration remain required
before publishing any cross-library speedup. No historical development timing is
retroactively promoted by this integration.

## Operation and timing boundary

Each frame applies absolute source-vertex positions to the same mutable query
object, maintains its acceleration with the library's default policy, executes
an ordered bounded first-hit batch, and materializes hit/miss, distance and xyz
in CPU memory. Triangle indices and vertex identities do not change. There is no
result cache, no per-frame untimed reset, and no policy override to avoid rebuilds.

Development strategy screens may explicitly select BoolCompute's existing
`--build-strategy trace-optimized|fast-build`. Omission preserves TraceOptimized;
there is no automatic selection. The report records the actual `build_strategy`,
whether the flag was explicit, and all three `rebuild_policy` thresholds. This
does not change production defaults or thresholds, and is not a default-only
matrix result. Different layouts may legitimately trigger different maintenance
counts: require repeatability within each lane and complete geometric validation,
not cross-strategy equality of internal counters. Preparation and combined
update-plus-query costs must both remain visible.

The common input is a validated indexed mesh, normalized rays, and a stream of
ordered edits. Input decoding occurs outside the timed operation. Required public
update validation, position writes, discovery of affected faces, native refit or
rebuild, queries, and ordered result materialization belong inside each timer.
Immutable incidence preparation and scratch reservation are permitted equally.
Output file writing, hashes, diagnostics, and correctness replay are outside.

- Frame 0 is the **prepared first call**, not full cold construction plus query.
- Frame 1 is one explicit discarded warmup transition.
- Frames 2 onward form the moving distribution (up to 10,000 measured ticks).
- Initial query/scratch preparation is reported separately, starting after source
  mesh/ray loading. `preparation_plus_first_ms` excludes file parsing. Rust source
  Mesh construction occurs before its preparation timer; native adapters include
  their native import/retention gate in preparation. These are not interchangeable
  cold-start boundaries: report each separately, without a cold-start multiplier.
- Percentiles use nearest rank. Short bring-up distributions do not establish
  p99 at 10,000 ticks. One process executes measurements at a time, after all
  builds/tests are terminal, with a common explicit thread budget.

The principal gate is combined update-plus-query latency, not a claim that refit
alone is faster. Reusable capacity is allowed, but saving future trees or answers
outside the timer is not. GPU-resident versus CPU-materialized contracts must
remain separate if GPU lanes are added later.

## Shared input: BCREFIT1

All fields are little endian, with no padding or trailing bytes:

```text
8 bytes  ASCII BCREFIT1
4 u32    vertex_count, triangle_count, ray_count, frame_count
V * 3 f32  exact source positions
T * 3 u32  exact source triangle indices
R * 7 f32  origin.xyz, normalized_direction.xyz, maximum_distance
for each frame:
    u32 update_count
    update_count records of: u32 source_vertex_id, 3 f32 absolute_position
```

The v1 harness requires 1..16,777,216 vertices, 1..33,554,432 triangles,
1..1,048,576 rays and 3..10,002 frames. These are explicit harness resource bounds,
not native-library capability claims. Length checks precede count-derived
allocations. All coordinates/bounds must be finite; bounds must be positive and
bit-identical across rays, matching MeshLib's single-bound native batch. Directions
are preserved, not renormalized, with squared-length error at most eight f32
epsilons. Axis-aligned unit rays are used for analytical fixtures.

Every frame has at least one edit. IDs are in range and unique within a frame;
all supplied values must numerically differ from their previous positions.
Signed-zero-only edits and explicit no-ops are rejected. This narrower input
contract does **not** remove BoolCompute's native last-write-wins/atomic-update
semantics; those remain tested independently. The entire input frame is decoded
and validated before any native update is invoked. Consumers must not partially
apply a malformed frame.

Open/non-manifold incidence, duplicate/reversed/degenerate faces, and isolated
vertices remain valid source inputs. Do not repair, weld, reorient or drop them.
If a native adapter cannot preserve the imported indexed source and update IDs,
its lane is unsupported/not-equivalent, not a fast pass. An isolated-only update
is useful correctness coverage but is not a moving triangle-performance sample.

The producer emits displacement positions once. C++ and Rust consumers must read
those same f32 bits rather than independently evaluating a motion formula. The
whole input, including frame order, is SHA-256 bound. Streaming holds the base
mesh and one edit frame, not all 10,000 future deformation states.

## Ordered output: BCRHIT01

```text
8 bytes ASCII BCRHIT01
2 u32   frame_count, ray_count
for each frame:
    u32 zero_based_frame_index
    ray_count records: u32 hit_flag, f32 distance, 3 f32 position
```

Flags are exactly 0 or 1. All floats are finite; hit distances are nonnegative.
Miss records have canonical positive-zero distance/xyz. Every frame/ray record
must be present in order; missing/extra records fail closed. Output SHA-256 binds
the entire ordered stream. Source triangle IDs need not agree for tied geometric
hits, but this does not excuse source topology loss on import.

## Correctness and promotion

The runner's `validate` command replays input **after timing is complete** and
builds a fresh BoolCompute query from the deformed positions for every frame.
It never replaces or refreshes the measured mutable query. It requires exact
hit/miss agreement, finite/in-range nearest distances, and compares hit points,
ray residuals, and source-surface residuals. Per-frame deformed AABB diagonal `D`
sets the position/residual bound `2e-6*D`; distance tolerance is
`2e-6*D + 2e-5*max(abs(t_observed),abs(t_reference))`.

This same-library rebuilt-query oracle alone is **not independent proof**.
Analytical fixture tables, exhaustive tiny-fixture checks, replay repeatability,
native competitor rebuild parity and cross-library certificates are also needed.
Comparing every moving output with frame 0 is wrong. So is certifying only the
last frame, or comparing results to undeformed source triangles.

`inspect-ray input.bcr frame ray output.bch [other.bch ...]` independently scans
every deformed source triangle in f64 for one selected probe and reports distance
and point errors. It also records the immutable query's selected source facet for
reduction to a pinned fixture. This is diagnostic, never a timed fallback, and a
single probe is not a full certificate or exact-predicate proof.

**Historical gate failure (45cc9f0):** Giant at 10% dirty vertices could not be promoted. On input
`20199d0692a1f789787219580e222f53927a68b506811dc0aff25467e9bb5a62`,
frame 1/ray 3525, the original and optimized BoolCompute kernels and Trueform have
point L-infinity error `9.597007648132205e-6` against the exhaustive f64 result,
exceeding the agreed `7.399513867047166e-6` tolerance. MeshLib is closer at that
probe (`1.7947377362048655e-7`). Thus the same-library oracle wrongly appeared to
implicate MeshLib; cross-library disagreement alone does not identify which is
more accurate. Frame 6/ray 2482 also puts Trueform outside tolerance while
BoolCompute and MeshLib are within it. No timing from this workload is accepted.

The shared projected-f64 CPU ray kernel now passes the one-facet regression
`grazing_deformed_facet_matches_independent_f64_probe`, which is no longer ignored.
At frame 1/ray 3525, BoolCompute's point error is now `5.8944805481075946e-8`.
The exhaustive diagnostic uses a different f64 intersection formulation; neither
formulation is an exact-predicate proof. Tolerances were not widened.

The original f32 comparator status is recorded below. Subsequent
native precision diagnosis and qualification adds
explicit f64 variants that pass three full development replays; it does not
retroactively qualify the failed f32 outputs or establish full matrix parity.

Current full-frame replay passes for BoolCompute on all ten development streams.
The dense Giant competitor gate nevertheless remains closed: Trueform still
fails frame 1/ray 3525, and MeshLib fails frame 16/ray 1878. At the latter probe,
independent exhaustive f64 inspection gives point errors `2.52088996344213e-8`
for BoolCompute, `9.410593104108855e-6` for MeshLib and `9.88743026231198e-6`
for Trueform, against tolerance `7.397684911402341e-6`. Do not publish a speedup
against these non-equivalent dense Giant results. Native fresh-build certificates
and full independent-workload certification remain outstanding.

Four supplied correctness fixtures cover a closed box and an open/non-manifold
soup, each with an optional immutable padding variant. Edits grow/shrink bounds,
repeat and switch dirty sets, return to base, and move an isolated vertex. Padding
keeps Trueform's conservative main/delta rebuild threshold from trivially routing
every tiny test through a rebuild; actual native path coverage must still be
verified. These fixtures are not performance rows.

Rust tests check all four fixtures against analytical distances and an exhaustive
f64 triangle oracle, in addition to retained-versus-rebuilt queries. The native
bring-up script below runs every supported fixture twice, checks file hashes and
ordered repeatability, verifies Trueform's incremental path, and replays every
frame against a rebuilt query. MeshLib must explicitly reject the soup fixtures
when its source import loses faces; such rejection is not a performance result.

Trueform uses its native `aabb_mod_tree` main/delta maintenance, not a fabricated
fixed-tree refit. MeshLib uses `Mesh::updateCaches` on the prepared face AABB tree.
Manifold uses its public WarpBatch copy/sort/collider-rebuild path and native
all-hit RayCast followed by timed first-hit selection. Its initial development
adapter preserves source IDs with an exact coordinate map, rejecting coincident
coordinates rather than guessing IDs after internal vertex reordering. This is
not unrestricted triangle-soup or inclusive-boundary parity. In the pinned native
probe, a ray starting on a face interior and pointing into the solid skips the hit at
distance zero and returns the exit face; BoolCompute's contract includes zero.
Native per-library fresh-build oracle checks remain outstanding.
First-call thread-pool startup also needs further auditing
before making cross-library cold-start claims.

## Commands

```powershell
$env:RAYON_NUM_THREADS = '16'
cargo run --release -p crater-bench --bin crater-refit-comparison -- generate-case box-padded case.bcr
cargo run --release -p crater-bench --bin crater-refit-comparison -- generate mesh.obj moving.bcr 30 100
# 100 basis points = 1% of non-isolated vertices. Files must not already exist.
cargo run --release -p crater-bench --bin crater-refit-comparison -- run moving.bcr result.bch development.json
cargo run --release -p crater-bench --bin crater-refit-comparison -- run moving.bcr fast.bch fast-development.json --build-strategy fast-build
cargo run --release -p crater-bench --bin crater-refit-comparison -- validate moving.bcr result.bch
# After all three binaries are built (no concurrent benchmark/build process):
./benchmarks/adapters/test-refit-bringup.ps1 -BoolCompute path/to/crater-refit-comparison.exe -Trueform path/to/trueform_refit_adapter.exe -MeshLib path/to/meshlib_refit_adapter.exe -OutputDirectory path/to/new-results
```

For measurements, prebuild and invoke binaries directly rather than building
another target concurrently. Keep these development reports out of the accepted
matrix. Density cases beyond the initial 1% lane, broader fixture coverage, and a
GPU acceptance gate remain explicit follow-up requirements; none is inferred from
one sparse CPU run.

The publication path uses
`feature-workload-manifest-refit-longrun-v1.json` and
`run-refit-certified-campaign.mjs`. It binds the tracked BCREFIT1 stream as query
evidence, preserves every BCRHIT01 frame without a redundant BCV copy, and runs a
fresh immutable `MeshQuery` replay for every deformed frame in the independent
certificate phase. The initial matrix campaign is deliberately limited to the
closed Small/Medium 1%-dirty fixtures and the qualified Trueform-f64 and
MeshLib-f64 query lanes. Manifold and the known-inaccurate dense Giant workload
remain excluded rather than being published as favorable timings.

The driver emits two independently assemblable 10,000-sample run groups. Their
orders are BoolCompute/Trueform/MeshLib and MeshLib/Trueform/BoolCompute. All six
timed lanes run contiguously before result conversion or immutable replay, so the
counter-order is not thermally contaminated by the much larger certificate
workload. Each run group must be assembled and reported separately; the two
rounds are never collapsed into one synthetic distribution.

Publication also fails closed unless the embedded source geometry exactly
matches the frozen Small or Medium identity, every frame exactly follows the
declared 1%-dirty vertex schedule and deformation recipe, all 4,096 rays match
the frozen deterministic query payload, the executable reports an actual Release
configuration, and the validator uses its embedded clean source revision.
Caller-supplied fixture labels, build labels, ray sets, or validator environment
overrides are not accepted as proof.

On Windows, every producer configuration must enumerate every DLL adjacent to
its executable. The driver hashes those files, runs from the executable
directory, and restricts `PATH` to `System32`, preventing a different MeshLib or
TBB runtime from being substituted by the inherited shell environment. The Rust
producer reports the selected Cargo profile plus exact encoded `RUSTFLAGS` and
`CARGO_PROFILE_RELEASE_*` override state; that string must exactly match the
engine metadata.

```powershell
node benchmarks/scripts/run-refit-certified-campaign.mjs campaign-config.json benchmarks/results/<new-refit-run>
node benchmarks/scripts/assemble-feature-matrix-run.mjs --self-test --workloads benchmarks/feature-workload-manifest-refit-longrun-v1.json
```

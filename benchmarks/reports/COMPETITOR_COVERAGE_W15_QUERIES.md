# Competitor coverage, wave 15: queries, topology, pairs and measurements (2026-11-16)

Measurement only: no Crater library code is changed. This page fills the
"not measured" competitor cells of ten features on Crater's current fixtures.
Every number here comes from one of this campaign's lock holds, with the
competitor, Crater's three lanes and the already-listed competitor
interleaved in the same hold.

- **Crater:** `origin/dev` 06097e14 (crate `boolcompute`), RTX 4090 on Vulkan,
  16 CPU threads. Lanes: **cpu-only** (CPU fallback, result in host memory),
  **gpu-cpu** (GPU compute, full result emitted to host memory inside the
  clock), **gpu-only** (result resident on the GPU, clock stops at the
  completion fence).
- **MeshLib 3.2.0.29** through its Rust crate `meshlib` 3.2.0-29
  (non-commercial evaluation licence; no MeshLib binary is committed).
- **Manifold** 0d9abcd7 (3.5.1-reported master), built from source with oneTBB.
- **Trueform 0.9.17** (pinned 2c2c6b09), re-run in the same holds.

Raw data, runner sources and scripts:
`benchmarks/results/2026-11-15-windows-w15-coverage-queries/`.

## Verdict

Giant, x1, medians in ms. "Ahead" compares Crater **gpu-cpu** with the
fastest competitor of the row (competitor median / gpu-cpu median; above 1
means Crater is faster). Every feature section's first table repeats this
per size in its last two columns, "Fastest competitor" and
"Crater gpu-cpu lead".

| Feature | Size | Crater gpu-cpu | Crater gpu-only | Crater cpu-only | Competitor medians | Fastest competitor | Crater gpu-cpu ahead of the fastest? |
|---|---|---:|---:|---:|---|---|---|
| Closest point | Giant | 0.568 | 0.532 | 12.1 | Trueform 13.0, MeshLib 6.67 | MeshLib | yes, 11.76x |
| First-hit rays (re-measured 2026-11-16, one-submission emit) | Giant | 0.133 | 0.127 | 0.308 | MeshLib 0.144 (same hold), Trueform 0.344, Manifold 77985 | MeshLib | yes, 1.09x (sb2; sb1 1.44x) |
| Signed distance (OrientedSheet) | Giant | 0.554 | 0.549 | 13.1 | Trueform 14.2, MeshLib 6.41 | MeshLib | yes, 11.58x |
| Signed distance (EvenOdd, exact sign) | Giant | 0.576 | 0.568 | 14.3 | Trueform 14.1, MeshLib 6.41 | MeshLib | yes, 11.12x |
| Refit + closest point | Giant | 9.20 | 7.89 | 112 | Trueform 72.8, MeshLib 22.7 | MeshLib | yes, 2.47x |
| Refit + first-hit rays | Giant | 10.4 | 10.3 | 94.2 | Trueform 60.8, MeshLib 15.9, Manifold 79439 | MeshLib | yes, 1.53x |
| Adjacency | Giant | 31.4 | 1.50 | 219 | Trueform 1672, MeshLib 39.1 | MeshLib | yes, 1.25x |
| Connected components (edge, one shell) | Giant | 3.63 | 0.928 | 34.4 | Trueform 35.6, MeshLib 23.5, Manifold 58.8 | MeshLib | yes, 6.47x |
| Collision pairs | Giant | 1.32 | n/a | 442 | Trueform 2.86, MeshLib 12.8 | Trueform | yes, 2.17x |
| Measurements (area + signed volume) | Giant | 0.154 | 0.162 | 0.359 | Trueform 1.77, MeshLib 14.4, Manifold 39.1 | Trueform | yes, 11.53x |
| Euclidean neighbourhoods | Giant | 63.2 | 27.4 | 46169 | Trueform 817, MeshLib 603 | MeshLib | yes, 9.55x |
| Sampled surface fidelity | Giant | 76.2 | 76.2 | 9143 | Trueform 1835, MeshLib 857 | MeshLib | yes, 11.24x |

### Every cell where a competitor is faster than a Crater lane

Competitor median below the Crater lane's median of the same hold, any size,
any of the three lanes. Ratios below 1 mean the competitor is faster.

| Feature | Size | Competitor | Competitor median ms | Crater lane | Crater median ms | Competitor / Crater |
|---|---|---|---:|---|---:|---:|
| Closest point | Small | MeshLib | 0.294 | cpu-only | 0.402 | 0.73 |
| Closest point | Medium | MeshLib | 0.784 | cpu-only | 0.996 | 0.79 |
| Closest point | Huge | MeshLib | 3.63 | cpu-only | 4.73 | 0.77 |
| Closest point | Giant | MeshLib | 6.67 | cpu-only | 12.1 | 0.55 |
| First-hit rays | Small | Trueform | 0.170 | cpu-only | 0.176 | 0.96 |
| First-hit rays (2026-11-16 hold sb2) | Small | MeshLib | 0.097 | cpu-only | 0.151 | 0.64 |
| First-hit rays (2026-11-16 hold sb2) | Small | MeshLib | 0.097 | gpu-cpu | 0.121 | 0.80 |
| First-hit rays (2026-11-16 hold sb2) | Small | MeshLib | 0.097 | gpu-only | 0.103 | 0.94 |
| First-hit rays (2026-11-16 hold sb2) | Medium | MeshLib | 0.119 | cpu-only | 0.188 | 0.63 |
| First-hit rays (2026-11-16 hold sb2) | Medium | MeshLib | 0.119 | gpu-cpu | 0.127 | 0.94 |
| First-hit rays (2026-11-16 hold sb2) | Huge | MeshLib | 0.136 | cpu-only | 0.225 | 0.61 |
| First-hit rays (2026-11-16 hold sb2) | Giant | MeshLib | 0.144 | cpu-only | 0.308 | 0.47 |
| Signed distance (OrientedSheet) | Small | MeshLib | 0.306 | cpu-only | 0.399 | 0.77 |
| Signed distance (OrientedSheet) | Medium | MeshLib | 0.821 | cpu-only | 1.13 | 0.73 |
| Signed distance (OrientedSheet) | Huge | MeshLib | 2.72 | cpu-only | 4.06 | 0.67 |
| Signed distance (OrientedSheet) | Giant | MeshLib | 6.41 | cpu-only | 13.1 | 0.49 |
| Signed distance (EvenOdd, exact sign) | Small | MeshLib | 0.306 | cpu-only | 0.479 | 0.64 |
| Signed distance (EvenOdd, exact sign) | Medium | MeshLib | 0.821 | cpu-only | 1.22 | 0.68 |
| Signed distance (EvenOdd, exact sign) | Huge | MeshLib | 2.72 | cpu-only | 4.17 | 0.65 |
| Signed distance (EvenOdd, exact sign) | Giant | Trueform | 14.1 | cpu-only | 14.3 | 0.98 |
| Signed distance (EvenOdd, exact sign) | Giant | MeshLib | 6.41 | cpu-only | 14.3 | 0.45 |
| Refit + closest point | Small | Trueform | 0.586 | cpu-only | 0.855 | 0.69 |
| Refit + closest point | Small | MeshLib | 0.373 | cpu-only | 0.855 | 0.44 |
| Refit + closest point | Medium | Trueform | 2.45 | cpu-only | 6.96 | 0.35 |
| Refit + closest point | Medium | MeshLib | 1.05 | cpu-only | 6.96 | 0.15 |
| Refit + closest point | Huge | Trueform | 22.9 | cpu-only | 29.9 | 0.77 |
| Refit + closest point | Huge | MeshLib | 7.03 | cpu-only | 29.9 | 0.24 |
| Refit + closest point | Giant | Trueform | 72.8 | cpu-only | 112 | 0.65 |
| Refit + closest point | Giant | MeshLib | 22.7 | cpu-only | 112 | 0.20 |
| Refit + first-hit rays | Small | Trueform | 0.340 | cpu-only | 0.457 | 0.74 |
| Refit + first-hit rays | Small | MeshLib | 0.193 | cpu-only | 0.457 | 0.42 |
| Refit + first-hit rays | Medium | Trueform | 1.25 | cpu-only | 5.44 | 0.23 |
| Refit + first-hit rays | Medium | MeshLib | 0.374 | cpu-only | 5.44 | 0.07 |
| Refit + first-hit rays | Huge | Trueform | 12.5 | cpu-only | 20.7 | 0.60 |
| Refit + first-hit rays | Huge | MeshLib | 3.81 | cpu-only | 20.7 | 0.18 |
| Refit + first-hit rays | Giant | Trueform | 60.8 | cpu-only | 94.2 | 0.65 |
| Refit + first-hit rays | Giant | MeshLib | 15.9 | cpu-only | 94.2 | 0.17 |
| Adjacency | Small | MeshLib | 0.101 | gpu-cpu | 0.151 | 0.67 |
| Adjacency | Small | MeshLib | 0.101 | gpu-only | 0.122 | 0.83 |
| Adjacency | Medium | MeshLib | 0.639 | cpu-only | 2.97 | 0.22 |
| Adjacency | Medium | MeshLib | 0.639 | gpu-cpu | 0.744 | 0.86 |
| Adjacency | Huge | MeshLib | 7.91 | cpu-only | 43.2 | 0.18 |
| Adjacency | Giant | MeshLib | 39.1 | cpu-only | 219 | 0.18 |
| Connected components (edge, one shell) | Small | Trueform | 0.034 | gpu-cpu | 0.118 | 0.29 |
| Connected components (edge, one shell) | Small | Trueform | 0.034 | gpu-only | 0.106 | 0.32 |
| Connected components (edge, one shell) | Small | MeshLib | 0.023 | gpu-cpu | 0.118 | 0.20 |
| Connected components (edge, one shell) | Small | MeshLib | 0.023 | gpu-only | 0.106 | 0.22 |
| Connected components (edge, one shell) | Small | Manifold | 0.008 | cpu-only | 0.014 | 0.56 |
| Connected components (edge, one shell) | Small | Manifold | 0.008 | gpu-cpu | 0.118 | 0.06 |
| Connected components (edge, one shell) | Small | Manifold | 0.008 | gpu-only | 0.106 | 0.07 |
| Connected components (edge, one shell) | Medium | MeshLib | 0.242 | cpu-only | 0.603 | 0.40 |
| Connected components (edge, one shell) | Medium | Manifold | 0.602 | cpu-only | 0.603 | 1.00 |
| Connected components (edge, one shell) | Huge | MeshLib | 4.13 | cpu-only | 6.19 | 0.67 |
| Connected components (edge, one shell) | Giant | MeshLib | 23.5 | cpu-only | 34.4 | 0.68 |
| Collision pairs | Small | Trueform | 0.072 | cpu-only | 0.943 | 0.08 |
| Collision pairs | Small | Trueform | 0.072 | gpu-cpu | 0.158 | 0.46 |
| Collision pairs | Small | MeshLib | 0.113 | cpu-only | 0.943 | 0.12 |
| Collision pairs | Small | MeshLib | 0.113 | gpu-cpu | 0.158 | 0.72 |
| Collision pairs | Medium | Trueform | 0.371 | cpu-only | 19.3 | 0.02 |
| Collision pairs | Medium | MeshLib | 1.18 | cpu-only | 19.3 | 0.06 |
| Collision pairs | Huge | Trueform | 1.32 | cpu-only | 138 | 0.01 |
| Collision pairs | Huge | MeshLib | 4.70 | cpu-only | 138 | 0.03 |
| Collision pairs | Giant | Trueform | 2.86 | cpu-only | 442 | 0.01 |
| Collision pairs | Giant | MeshLib | 12.8 | cpu-only | 442 | 0.03 |
| Measurements (area + signed volume) | Small | Trueform | 0.004 | gpu-cpu | 0.088 | 0.05 |
| Measurements (area + signed volume) | Small | Trueform | 0.004 | gpu-only | 0.077 | 0.05 |
| Measurements (area + signed volume) | Small | MeshLib | 0.026 | gpu-cpu | 0.088 | 0.30 |
| Measurements (area + signed volume) | Small | MeshLib | 0.026 | gpu-only | 0.077 | 0.34 |
| Measurements (area + signed volume) | Small | Manifold | 0.008 | gpu-cpu | 0.088 | 0.10 |
| Measurements (area + signed volume) | Small | Manifold | 0.008 | gpu-only | 0.077 | 0.11 |
| Measurements (area + signed volume) | Medium | Trueform | 0.036 | gpu-cpu | 0.087 | 0.41 |
| Measurements (area + signed volume) | Medium | Trueform | 0.036 | gpu-only | 0.083 | 0.43 |
| Euclidean neighbourhoods | Small | Trueform | 0.243 | gpu-only | 0.362 | 0.67 |
| Euclidean neighbourhoods | Medium | Trueform | 2.28 | cpu-only | 29.9 | 0.08 |
| Euclidean neighbourhoods | Medium | MeshLib | 3.42 | cpu-only | 29.9 | 0.11 |
| Euclidean neighbourhoods | Huge | Trueform | 120 | cpu-only | 5007 | 0.02 |
| Euclidean neighbourhoods | Huge | MeshLib | 116 | cpu-only | 5007 | 0.02 |
| Euclidean neighbourhoods | Giant | Trueform | 817 | cpu-only | 46169 | 0.02 |
| Euclidean neighbourhoods | Giant | MeshLib | 603 | cpu-only | 46169 | 0.01 |
| Sampled surface fidelity | Small | Trueform | 0.070 | cpu-only | 0.366 | 0.19 |
| Sampled surface fidelity | Small | Trueform | 0.070 | gpu-cpu | 0.103 | 0.68 |
| Sampled surface fidelity | Small | Trueform | 0.070 | gpu-only | 0.104 | 0.67 |
| Sampled surface fidelity | Small | MeshLib | 0.060 | cpu-only | 0.366 | 0.16 |
| Sampled surface fidelity | Small | MeshLib | 0.060 | gpu-cpu | 0.103 | 0.59 |
| Sampled surface fidelity | Small | MeshLib | 0.060 | gpu-only | 0.104 | 0.58 |
| Sampled surface fidelity | Medium | Trueform | 4.45 | cpu-only | 21.0 | 0.21 |
| Sampled surface fidelity | Medium | MeshLib | 3.06 | cpu-only | 21.0 | 0.15 |
| Sampled surface fidelity | Huge | Trueform | 189 | cpu-only | 938 | 0.20 |
| Sampled surface fidelity | Huge | MeshLib | 96.5 | cpu-only | 938 | 0.10 |
| Sampled surface fidelity | Giant | Trueform | 1835 | cpu-only | 9143 | 0.20 |
| Sampled surface fidelity | Giant | MeshLib | 857 | cpu-only | 9143 | 0.09 |

Reading:

- **Giant, gpu-cpu against the fastest competitor:** Crater is ahead on 12
  of the 12 rows since the 2026-11-16 rays re-measure; the original holds
  had 11 of 12 (closest point 11.8x, signed distance 11.6x / 11.1x,
  refit + closest 2.47x, refit + rays 1.53x, adjacency 1.25x, components
  6.47x, collision 2.17x, measurements 11.5x, Euclidean neighbourhoods
  9.55x, fidelity 11.2x). It was behind on first-hit rays (MeshLib 0.143 ms
  against gpu-cpu 0.187 ms, 0.77x). With the one-submission emit
  (2026-11-16), it is ahead there too: 0.133 against MeshLib's 0.144 ms in
  the same hold, 1.09x (see "Re-measured" under First-hit rays).
- **First-hit rays (2026-11-16 re-measure):** with the one-submission emit,
  gpu-cpu is ahead of MeshLib at Huge and Giant (1.02x to 1.44x) and behind
  at Small (0.80x) and Medium (0.94x to 0.97x). The pipelined row is ahead at
  every size (1.58x to 2.62x).
- **First-hit rays, original hold (two-submission emit): MeshLib beat
  gpu-cpu at every size** (0.79x, 0.83x, 0.76x, 0.77x from Small to Giant). 4,096 rays are too few for the GPU's
  fixed cost (submission + readback of 4,096 rows over this host's Gen1 PCIe
  link) to amortise, while MeshLib's `multiRayMeshIntersect` on 32 threads
  is ~0.12-0.14 ms at every size. gpu-only is ahead at Small, Medium and
  Giant (0.102 / 0.111 / 0.134 ms) and ties MeshLib at Huge (0.1178 against
  0.1177 ms). This is the one feature on this page where the competitor is
  faster than gpu-cpu at Giant.
- **Small sizes, GPU lanes:** at Small (960 triangles) the GPU lanes' fixed
  submission cost (~0.08-0.15 ms) is above the CPU-class competitors on
  adjacency (MeshLib, also Medium), components (Manifold, MeshLib,
  Trueform), collision (Trueform, MeshLib), measurements (all three; at
  Medium also Trueform), Euclidean neighbourhoods (Trueform vs gpu-only) and
  fidelity (MeshLib, Trueform). From Huge on gpu-cpu leads every one of
  these rows.
- **cpu-only:** MeshLib (32 threads, against Crater's 16) beats Crater's CPU
  lane on closest point, signed distance, rays, both refit queries,
  adjacency (Medium on), components (Medium on), collision, Euclidean
  neighbourhoods (Medium on) and fidelity; Trueform also beats it on refit, collision,
  neighbourhoods and fidelity. Crater's CPU lanes for collision (exact f64
  narrow phase), Euclidean neighbourhoods (serial, with distances) and
  fidelity (f64, certified bounds) do more work per call than the
  competitors' compositions, which explains part, not all, of the gap.
- **Contract caveats on the wins against Crater:** MeshLib's adjacency
  number is its half-edge build, a lower bound for Crater's sorted CSR
  output; MeshLib's components run on its prepared half-edge mesh;
  Manifold's components return the input unchanged on this one-shell
  fixture; Trueform's measurements accumulate in f32 (2.6e-6 relative at
  Giant) where Crater's GPU lanes return the exact-rounded f64 result.
- **Manifold** is slower than Crater's every lane on rays and refit + rays
  at every size (its `RayCast` returns every hit of the segment), on
  measurements from Medium on and on components from Huge on (at Medium it
  ties cpu-only, 0.602 against 0.603 ms). It wins the Small components cells
  against all three lanes and the Small measurements cells against the two
  GPU lanes.

### Has no such operation

| Competitor | Feature | Basis |
|---|---|---|
| Manifold | Refit + closest point (and closest point, signed distance) | The public API of the audited source (`include/manifold/manifold.h` at 0d9abcd7) has no point-to-surface query. Its only distance call is `MinGap(const Manifold& other, double searchLength)`, the minimum gap between two manifolds; its only spatial query is `RayCast`. Searched the header for closest/project/nearest/distance/SDF: nothing else. Manifold therefore enters "refittable queries" with rays only. |
| Manifold | Refit as an in-place operation | `WarpBatch` is the only public way to move vertices. It copies the mesh, re-sorts it and rebuilds the collider (`src/manifold.cpp`, `src/impl.cpp`); there is no public refit of an existing collider. It is measured as Manifold's moving-mesh route, with the rebuild inside the clock. |
| MeshLib | Sampled surface fidelity as one call | MeshLib has `findMaxDistanceSqOneWay(a, b)` (maximum over the *vertices* of b, a one-sided Hausdorff estimate) and `findSignedDistances(ref, mesh)` (per-vertex distances). Neither samples inside triangles nor returns an area-weighted Chamfer mean/RMS. The feature is measured as a composition (samples, `findProjections`, reduction), as Trueform's listed number is. |
| MeshLib | All-vertex Euclidean radius neighbourhoods as one call | No batch call. `findPointsInBall` answers one ball through a callback; `OutliersDetector` only counts neighbours. Measured as a composition (one `findPointsInBall` per vertex on 16 threads). |
| MeshLib | Edge -> face CSR | No such output. Its adjacency structure is the half-edge `MeshTopology`; building it from triangles is what is measured. |

## Method

**Fixtures.** Crater's screen fixtures: `primitives::deformed_sphere(1.0, ...)`,
Small 32x16 (482 vertices, 960 triangles), Medium 160x96 (15,202 / 30,400),
Huge 512x512 (261,634 / 523,264), Giant 1152x1152 (1,325,954 / 2,651,904).
`w15q-queries export` writes each mesh as SFP1 together with the query sets
and the Crater CPU reference rows; every competitor runner reads those files,
so all engines see the same f32 bytes. x1 = one member.

**Timed span.** Prepared structures (BVH / AABB trees, GPU uploads, competitor
meshes and trees) are built before the clock in every engine, as in Crater's
lanes. The clock covers one call for every member with its result in the
engine's host memory (gpu-only: resident on the GPU). Checks, dumps and
drops of the last result are outside the clock unless a section says
otherwise.

**Samples.** First call after preparation = one-hit (not process start). Then
at least 20 warm calls and 500 ms (the existing Crater screens keep their own
rule: the fidelity and Euclidean screens warm with at least 3 calls and
500 ms; a call slower than 2 s is not warmed further), then up to 500 timed
calls per lane and round. At large sizes a per-lane time budget ends
sampling early; the tables give n. Statistics are nearest rank over both
rounds pooled. The tail is p99 with at least 500 pooled samples, otherwise
it is the **maximum** and is labelled "(max)". Four Crater screens
(measurements, collision, Euclidean neighbourhoods, fidelity) and the two
existing Trueform benches (collision, Euclidean) print statistics, not
samples. For those the median is the mean of the two rounds' medians and
p95 / tail are the worse round's p95 / p99 (nearest rank within a round;
labelled "(max)" when both rounds together have fewer than 500 calls).

**x10.** Not measured. With about ten agents queueing for the lock every
additional hold cost 10 to 30 minutes of waiting, so the campaign covers the
four sizes x1 for every feature and leaves x10 out.

**Holds and order.** Every timing run held
`C:/BoolComputeTrueformRunners/gpu-bench.lock` (at most 3 min, 90 s between
own holds; from 02:26 UTC on through the fair queue helper
`agent-brief/gpu_lock.py`, before that through the plain polling loop). Order inside a hold: competitors (round 1), the Crater process
(its lanes in one order, then in the reverse order), competitors in reverse
order (round 2). For the five query ops Trueform runs as a lane inside the
Crater comparator through its isolated shim DLL, so it is interleaved with
the Crater lanes. Cells marked `*` were measured in a different hold from the
row's Crater columns (Manifold at Huge and Giant, where one call takes
15-80 s); their ratios use the Crater lanes re-measured in that same hold.
Two cells use a later hold as the row's primary: Huge first-hit rays come
from `q-huge-rays-rerun` (CPU gate 10 %), which supersedes the
load-affected `q-huge` hold (gate 57 %; there MeshLib's median was 0.206 ms
and Crater gpu-cpu 0.178 ms, and both are kept in `raw/q-huge/`); Giant
refit + rays keeps `q-giant-refit` as primary, because the Manifold hold
ran Crater's lanes with a 1.2 s budget only. One hold, `q-giant-manifold`
(one Manifold Giant ray batch of 78 s plus its setup), held the lock for
185 s, 5 s over the 3-minute limit; the later Manifold Giant refit hold
bounded the call with a timeout and held 111 s.

**Builds.** No cargo build was run for this campaign. The Crater screens
(`crates/crater-bench/src/bin/*-gpu-screen.rs` at 06097e14 and
`scripts/crater/w15q-queries.rs`) were linked with rustc 1.93.0 directly
against the release rlibs in `target-meshlib32`, read-only. That directory
belongs to the w14r-meshlib32 worktree. Checked before use: that worktree's
`crates/`, `Cargo.toml` and `Cargo.lock` are identical to 06097e14
(`git diff --stat 06097e14` is empty, no local changes), its sources were
checked out at 17:37 and `libboolcompute` was rebuilt at 17:54 local time
on 2026-11-15, after them. The rlib hashes are in `build-info.json`. The
MeshLib runner is linked the same way against the existing `meshlib`
3.2.0-29 wrapper rlib; its native zip matches the crate's `native.txt`
SHA-256 (b7834d35...). Manifold and Trueform are built from source in
build directories of this campaign.

**Threads.** Crater's CPU lane, Trueform and Manifold run on 16 threads (as
in the earlier campaigns). MeshLib is left at its library default (oneTBB,
all 32 hardware threads of the 7950X), as in `MESHLIB_3_2_COVERAGE_W13.md`.
This favours MeshLib against Crater's cpu-only lane and is part of the
compared configuration.

**Load.** The host is shared with about ten agents. Builds may run outside
the lock, so a hold can start while other agents' compilers are still
running. Each hold records a 5-s CPU mean after acquiring the lock (retried
up to four times above 20 %, then it proceeds). The values are in
"Host load and memory". Everything in a hold shares its load, so ratios
inside a hold are comparable; absolute times of the loaded holds are
inflated.

## Closest point

4,096 deterministic query points over 1.2x the bounds (the `query-group-screen`
set), closest surface point and squared distance per query.

<!-- closest: medians, ms, x1 -->
| Size | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib | Fastest competitor | Crater gpu-cpu lead |
|---|---:|---:|---:|---:|---:|---|---:|
| Small | 0.402 | 0.150 | 0.119 | 0.481 | 0.294 | MeshLib 0.294 | 1.96x |
| Medium | 0.996 | 0.225 | 0.185 | 1.44 | 0.784 | MeshLib 0.784 | 3.48x |
| Huge | 4.73 | 0.345 | 0.309 | 7.84 | 3.63 | MeshLib 3.63 | 10.55x |
| Giant | 12.1 | 0.568 | 0.532 | 13.0 | 6.67 | MeshLib 6.67 | 11.76x |

One-hit / median / p95 / p99 in ms (n pooled over both rounds; "(max)" where n < 500):

<!-- closest: one-hit / median / p95 / tail, ms (n) -->
| Size | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib |
|---|---|---|---|---|---|
| Small | 0.445 / 0.402 / 0.488 / 0.557 (n=1000) | 0.176 / 0.150 / 0.179 / 0.211 (n=1000) | 0.962 / 0.119 / 0.133 / 0.144 (n=1000) | 1.09 / 0.481 / 0.503 / 0.522 (n=1000) | 0.869 / 0.294 / 0.392 / 0.630 (n=1000) |
| Medium | 1.13 / 0.996 / 1.08 / 1.16 (n=1000) | 0.237 / 0.225 / 0.261 / 0.278 (n=1000) | 1.41 / 0.185 / 0.200 / 0.224 (n=1000) | 1.58 / 1.44 / 1.51 / 1.55 (n=1000) | 0.836 / 0.784 / 1.24 / 2.08 (n=1000) |
| Huge | 5.85 / 4.73 / 9.28 / 12.0 (n=851) | 0.365 / 0.345 / 0.396 / 0.463 (n=1000) | 2.16 / 0.309 / 0.394 / 0.528 (n=1000) | 7.40 / 7.84 / 11.7 / 13.8 (n=615) | 5.35 / 3.63 / 5.84 / 7.40 (n=1000) |
| Giant | 10.5 / 12.1 / 15.4 / 31.2 (max) (n=325) | 0.570 / 0.568 / 0.604 / 0.657 (n=1000) | 14.9 / 0.532 / 0.555 / 0.577 (n=1000) | 14.9 / 13.0 / 16.2 / 19.9 (max) (n=302) | 6.60 / 6.67 / 8.19 / 9.27 (n=738) |

Competitor median / Crater lane median (above 1: Crater is faster):

<!-- closest: competitor median / Crater lane median (above 1: Crater faster) -->
| Size | Trueform / cpu-only | Trueform / gpu-cpu | Trueform / gpu-only | MeshLib / cpu-only | MeshLib / gpu-cpu | MeshLib / gpu-only |
|---|---:|---:|---:|---:|---:|---:|
| Small | 1.20 | 3.20 | 4.06 | 0.73 | 1.96 | 2.48 |
| Medium | 1.45 | 6.42 | 7.80 | 0.79 | 3.48 | 4.23 |
| Huge | 1.66 | 22.75 | 25.34 | 0.77 | 10.55 | 11.75 |
| Giant | 1.07 | 22.89 | 24.43 | 0.55 | 11.76 | 12.55 |

- **Crater:** `MeshQuery::closest_projections` (cpu-only);
  `project_resident` + completion fence (gpu-only); `project_resident` +
  `download` (gpu-cpu). f32 positions; rows are position + squared distance.
- **MeshLib (added):** `PointsToMeshProjector::findProjections`, MeshLib's own
  parallel batch, on the mesh's cached AABB tree (built before the clock).
  Rows land in a reused `std::vector<MeshProjectionResult>` (point, face,
  barycentric coordinates, squared distance), so MeshLib returns more per
  row than Crater. f32.
- **Trueform (listed, same hold):** `tf::neighbor_search` per query in a TBB
  parallel_for on a prepared `aabb_tree` (shim v3).
- **Contract differences:** MeshLib also returns the face and barycentrics;
  MeshLib uses 32 threads. No exactness difference is claimed: all three are
  f32 closest-point queries.
- **Agreement (MeshLib vs Crater CPU, all 4,096 rows, every size):** squared
  distances within 1.2e-7 relative. Closest *positions* differ by up to 8e-4
  on a few queries near the sphere's centre, where several surface points are
  equally close; their distances still agree.
- **Manifold:** has no such operation (see above).

## First-hit rays

The feature-matrix ray set (`generate_ray_query_sidecar`): 4,096 rays from a
sphere of radius 0.8 x the bounds diagonal, every fourth pointing outward (a
miss), maximum distance 2 x the diagonal. 3,072 hits, 1,024 misses.

<!-- raycast: medians, ms, x1 -->
| Size | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib | Manifold | Fastest competitor | Crater gpu-cpu lead |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Small | 0.176 | 0.139 | 0.102 | 0.170 | 0.110 | 28.2 | MeshLib 0.110 | 0.79x |
| Medium | 0.194 | 0.157 | 0.111 | 0.217 | 0.130 | 718 | MeshLib 0.130 | 0.83x |
| Huge | 0.240 | 0.155 | 0.118 | 0.278 | 0.118 | 15549 * | MeshLib 0.118 | 0.76x |
| Giant | 0.339 | 0.187 | 0.134 | 0.344 | 0.143 | 77985 * | MeshLib 0.143 | 0.77x |

One-hit / median / p95 / p99 in ms (n pooled over both rounds; "(max)" where n < 500):

<!-- raycast: one-hit / median / p95 / tail, ms (n) -->
| Size | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib | Manifold |
|---|---|---|---|---|---|---|
| Small | 0.225 / 0.176 / 0.237 / 0.320 (n=1000) | 0.150 / 0.139 / 0.169 / 0.179 (n=1000) | 0.980 / 0.102 / 0.112 / 0.132 (n=1000) | 0.460 / 0.170 / 0.191 / 0.227 (n=1000) | 0.314 / 0.110 / 0.151 / 0.192 (n=1000) | 28.6 / 28.2 / 30.3 / 33.5 (max) (n=215) |
| Medium | 0.304 / 0.194 / 0.239 / 0.336 (n=1000) | 0.162 / 0.157 / 0.177 / 0.194 (n=1000) | 0.932 / 0.111 / 0.122 / 0.132 (n=1000) | 0.335 / 0.217 / 0.233 / 0.243 (n=1000) | 0.269 / 0.130 / 0.204 / 0.359 (n=1000) | 760 / 718 / 802 / 802 (max) (n=10) |
| Huge | 0.550 / 0.240 / 0.287 / 0.353 (n=1000) | 0.176 / 0.155 / 0.188 / 0.220 (n=1000) | 0.982 / 0.118 / 0.138 / 0.148 (n=1000) | 0.541 / 0.278 / 0.307 / 0.313 (n=1000) | 1.02 / 0.118 / 0.163 / 0.210 (n=1000) | 15333 / 15549 / 15549 / 15549 (max) (n=1) * |
| Giant | 0.820 / 0.339 / 0.511 / 0.630 (n=1000) | 0.177 / 0.187 / 0.197 / 0.229 (n=1000) | 10.3 / 0.134 / 0.158 / 0.169 (n=1000) | 0.817 / 0.344 / 0.382 / 0.450 (n=1000) | 0.421 / 0.143 / 0.186 / 0.249 (n=1000) | 77985 / 77985 / 77985 / 77985 (max) (n=1) * |

Competitor median / Crater lane median (above 1: Crater is faster):

<!-- raycast: competitor median / Crater lane median (above 1: Crater faster) -->
| Size | Trueform / cpu-only | Trueform / gpu-cpu | Trueform / gpu-only | MeshLib / cpu-only | MeshLib / gpu-cpu | MeshLib / gpu-only | Manifold / cpu-only | Manifold / gpu-cpu | Manifold / gpu-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | 0.96 | 1.22 | 1.68 | 0.63 | 0.79 | 1.09 | 159.85 | 202.74 | 277.65 |
| Medium | 1.12 | 1.39 | 1.96 | 0.67 | 0.83 | 1.17 | 3700.51 | 4587.21 | 6467.55 |
| Huge | 1.16 | 1.80 | 2.36 | 0.49 | 0.76 | 1.00 | 64815.61 * | 95160.74 * | 122435.16 * |
| Giant | 1.02 | 1.85 | 2.57 | 0.42 | 0.77 | 1.07 | 230113 ** | 417928 ** | 581546 ** |

- **Crater:** `MeshQuery::raycast_projections` (cpu-only);
  `raycast_first_resident` + fence (gpu-only) or + `download` (gpu-cpu).
  Watertight hit/miss decisions; rows are hit position + distance.
- **MeshLib (added):** `multiRayMeshIntersect` (closest intersection in
  [0, max]) with distance, face and point outputs in reused vectors. f32.
- **Manifold (added):** `Manifold::RayCast(origin, endpoint)` per ray inside a
  16-thread TBB parallel_for. The native call collects **every** hit of the
  segment and sorts them; the runner keeps the first and converts the segment
  parameter to a distance (all inside the clock). f64 internally. This is why
  it is orders of magnitude slower: it is an all-hits query on a collider
  built for Booleans, not a first-hit BVH traversal.
- **Trueform (listed, same hold):** `tf::ray_hit` per ray.
- **Contract differences:** MeshLib also returns the face id. Manifold
  requires a closed manifold input (the fixture is one) and returns all hits.
  Manifold at Huge and Giant: one call takes 15 s and more, so those cells
  have one or two samples (their one-hit is the sample at Giant).
- **Agreement:** MeshLib: 0 hit/miss differences of 4,096 at every size, hit
  distances within 4.8e-7. Manifold: 0 hit/miss differences, distances equal
  after rounding to f32 (Small, Medium and Giant; the Huge Manifold run wrote
  no dump).

### Re-measured with the one-submission emit (2026-11-16, branch gpu-w15/rays-gpu-cpu)

Since `GPU_FIRST_HIT_GPU_CPU_W15.md`, the gpu-cpu lane of first-hit rays (x1)
is `raycast_first_download`: one submission, rows written straight into
host-visible storage. Before, it was `raycast_first_resident` + `download`,
two submissions. The rows are bit-identical to the old path.

- **Comparator:**
  `results/2026-11-16-windows-w15-rays-scoreboard/scripts/crater/w15q-queries.rs`
  is this page's comparator with only the rays lanes changed.
- **Pipelined row:** `gpu-cpu-pipelined` is
  `GpuFirstHitRayStream` with 4 calls in flight. Each sample is one submit
  plus one full host result, so the row is the **sustained per-call time of a
  pipelined caller**, not a single call's latency.
- **Holds and order:** two holds on gpu-w15/rays-gpu-cpu 900275c7 (origin/dev
  dea1b74c merged). MeshLib 3.2.0.29 (`multiRayMeshIntersect`) and Crater
  processes alternate, ML, Crater, ML, Crater, with the order flipped per
  size and between the holds.
  - sb1: Small to Giant, CPU gate 27%.
  - sb2: Giant to Small, CPU gate 20%.
- **Samples:** each Crater process runs every lane in both orders, 1000
  samples per round (n = 4000 per lane). MeshLib has n = 2000.
- **Exactness and agreement:** every process checked the last `gpu-cpu` and
  `gpu-cpu-pipelined` rows bit for bit against `raycast_first_resident` +
  `download`. All were equal: 16 of 16 checks.
  - Hit/miss mismatches: 0 against the CPU reference, at every size.
  - Distance agreement: within 2.5e-7 relative.
- **Trueform and Manifold** were not re-run. Their medians above stand. They
  are not the fastest competitor at any size.

Medians in ms (sb2, the lower-load hold; sb1 in parentheses), and same-hold
ratios MeshLib / Crater lane (above 1: Crater is faster). Ratios are like for
like.

<!-- raycast re-measure 2026-11-16: medians, ms, x1, same hold -->
| Size | cpu-only | gpu-cpu (one-submission emit) | gpu-cpu-pipelined (sustained per call) | gpu-only | MeshLib | MeshLib / gpu-cpu: median, p95, p99 | MeshLib / gpu-cpu-pipelined: median, p95, p99 |
|---|---:|---:|---:|---:|---:|---|---|
| Small | 0.151 (0.168) | 0.121 (0.123) | 0.062 (0.062) | 0.103 (0.103) | 0.097 (0.099) | 0.80x, 1.01x, 1.20x (0.80x, 1.02x, 1.21x) | 1.58x, 1.77x, 0.71x (1.61x, 2.02x, 2.33x) |
| Medium | 0.188 (0.204) | 0.127 (0.127) | 0.067 (0.067) | 0.114 (0.118) | 0.119 (0.123) | 0.94x, 1.17x, 1.40x (0.97x, 1.04x, 0.96x) | 1.78x, 2.31x, 2.72x (1.84x, 2.23x, 2.38x) |
| Huge | 0.225 (0.245) | 0.134 (0.133) | 0.072 (0.072) | 0.125 (0.126) | 0.136 (0.160) | 1.02x, 1.25x, 1.52x (1.21x, 1.53x, 1.72x) | 1.90x, 2.29x, 2.93x (2.23x, 2.76x, 2.46x) |
| Giant | 0.308 (0.326) | 0.133 (0.138) | 0.075 (0.076) | 0.127 (0.133) | 0.144 (0.199) | 1.09x, 1.25x, 1.40x (1.44x, 1.94x, 3.01x) | 1.92x, 2.24x, 2.65x (2.62x, 3.91x, 6.87x) |

Full one-hit / median / p95 / p99 tables:
`results/2026-11-16-windows-w15-rays-scoreboard/raw/sb1/table.md` and
`raw/sb2/table.md`.

Reading:

- **Huge and Giant (single call):** the gpu-cpu lane is now ahead of
  MeshLib in both holds, at median, p95 and p99.
  - Huge: 1.02x / 1.21x at median.
  - Giant: 1.09x / 1.44x at median.
- **Medium (single call):** still slightly behind at median (0.94x / 0.97x),
  and ahead at p95.
- **Small (single call):** still behind at median, 0.80x in both holds
  (0.121 against 0.097 ms). MeshLib's Small median is below Crater's own
  gpu-only floor (0.103 ms), which is one submit-and-fence round trip, so no
  host-emit change can close this cell.
- **Pipelined row:** ahead of MeshLib at every size, 1.58x to 2.62x at
  median.
  - Exception: the sb2 Small p99 (0.261 ms against MeshLib's 0.184 ms) is a
    tail spike in that hold. In sb1 the same cell is 2.33x ahead.
- **cpu-only:** stays behind MeshLib at every size (0.47x to 0.66x).

## Signed distance

The closest-point query set; signed distance to the closed surface.

<!-- signed: medians, ms, x1 -->
| Size | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib | Fastest competitor | Crater gpu-cpu lead |
|---|---:|---:|---:|---:|---:|---|---:|
| Small | 0.399 | 0.145 | 0.120 | 0.524 | 0.306 | MeshLib 0.306 | 2.12x |
| Medium | 1.13 | 0.217 | 0.184 | 1.55 | 0.821 | MeshLib 0.821 | 3.78x |
| Huge | 4.06 | 0.321 | 0.305 | 5.60 | 2.72 | MeshLib 2.72 | 8.48x |
| Giant | 13.1 | 0.554 | 0.549 | 14.2 | 6.41 | MeshLib 6.41 | 11.58x |

One-hit / median / p95 / p99 in ms (n pooled over both rounds; "(max)" where n < 500):

<!-- signed: one-hit / median / p95 / tail, ms (n) -->
| Size | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib |
|---|---|---|---|---|---|
| Small | 0.483 / 0.399 / 0.469 / 0.548 (n=1000) | 0.148 / 0.145 / 0.164 / 0.172 (n=1000) | 1.03 / 0.120 / 0.134 / 0.149 (n=1000) | 0.993 / 0.524 / 0.547 / 0.566 (n=1000) | 0.925 / 0.306 / 0.387 / 0.492 (n=1000) |
| Medium | 1.26 / 1.13 / 1.24 / 1.34 (n=1000) | 0.206 / 0.217 / 0.229 / 0.254 (n=1000) | 1.51 / 0.184 / 0.201 / 0.228 (n=1000) | 1.66 / 1.55 / 1.74 / 2.07 (n=1000) | 0.924 / 0.821 / 1.16 / 1.56 (n=1000) |
| Huge | 5.54 / 4.06 / 7.22 / 9.87 (n=973) | 0.360 / 0.321 / 0.366 / 0.425 (n=1000) | 1.97 / 0.305 / 0.341 / 0.403 (n=1000) | 8.47 / 5.60 / 8.04 / 9.21 (n=836) | 4.86 / 2.72 / 5.70 / 7.17 (n=1000) |
| Giant | 13.3 / 13.1 / 15.9 / 18.1 (max) (n=303) | 0.559 / 0.554 / 0.589 / 0.611 (n=1000) | 14.8 / 0.549 / 0.571 / 0.595 (n=1000) | 15.9 / 14.2 / 17.1 / 19.3 (max) (n=278) | 7.57 / 6.41 / 8.48 / 9.86 (n=756) |

Competitor median / Crater lane median (above 1: Crater is faster):

<!-- signed: competitor median / Crater lane median (above 1: Crater faster) -->
| Size | Trueform / cpu-only | Trueform / gpu-cpu | Trueform / gpu-only | MeshLib / cpu-only | MeshLib / gpu-cpu | MeshLib / gpu-only |
|---|---:|---:|---:|---:|---:|---:|
| Small | 1.32 | 3.63 | 4.38 | 0.77 | 2.12 | 2.56 |
| Medium | 1.37 | 7.14 | 8.44 | 0.73 | 3.78 | 4.47 |
| Huge | 1.38 | 17.44 | 18.36 | 0.67 | 8.48 | 8.93 |
| Giant | 1.08 | 25.68 | 25.91 | 0.49 | 11.58 | 11.68 |

Crater's exact-sign EvenOdd rule against the same competitor runs (the
MeshLib and Trueform columns repeat the runs above; they have one sign rule):

<!-- signed-even-odd: medians, ms, x1 -->
| Size | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib | Fastest competitor | Crater gpu-cpu lead |
|---|---:|---:|---:|---:|---:|---|---:|
| Small | 0.479 | 0.162 | 0.137 | 0.525 | 0.306 | MeshLib 0.306 | 1.89x |
| Medium | 1.22 | 0.222 | 0.214 | 1.53 | 0.821 | MeshLib 0.821 | 3.70x |
| Huge | 4.17 | 0.353 | 0.316 | 5.24 | 2.72 | MeshLib 2.72 | 7.71x |
| Giant | 14.3 | 0.576 | 0.568 | 14.1 | 6.41 | MeshLib 6.41 | 11.12x |

One-hit / median / p95 / p99 in ms (n pooled over both rounds; "(max)" where n < 500):

<!-- signed-even-odd: one-hit / median / p95 / tail, ms (n) -->
| Size | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib |
|---|---|---|---|---|---|
| Small | 0.617 / 0.479 / 0.581 / 0.701 (n=1000) | 0.275 / 0.162 / 0.197 / 0.205 (n=1000) | 1.02 / 0.137 / 0.151 / 0.176 (n=1000) | 1.11 / 0.525 / 0.559 / 0.589 (n=1000) | 0.925 / 0.306 / 0.387 / 0.492 (n=1000) |
| Medium | 1.32 / 1.22 / 1.32 / 1.42 (n=1000) | 0.303 / 0.222 / 0.240 / 0.252 (n=1000) | 1.21 / 0.214 / 0.235 / 0.254 (n=1000) | 1.66 / 1.53 / 1.61 / 1.66 (n=1000) | 0.924 / 0.821 / 1.16 / 1.56 (n=1000) |
| Huge | 4.81 / 4.17 / 6.77 / 8.86 (n=1000) | 0.411 / 0.353 / 0.383 / 0.446 (n=1000) | 2.10 / 0.316 / 0.344 / 0.365 (n=1000) | 7.07 / 5.24 / 6.43 / 7.03 (n=930) | 4.86 / 2.72 / 5.70 / 7.17 (n=1000) |
| Giant | 12.4 / 14.3 / 18.1 / 21.6 (max) (n=278) | 0.561 / 0.576 / 0.603 / 0.643 (n=1000) | 15.9 / 0.568 / 0.592 / 0.636 (n=1000) | 15.3 / 14.1 / 15.5 / 17.0 (max) (n=286) | 7.57 / 6.41 / 8.48 / 9.86 (n=756) |

Competitor median / Crater lane median (above 1: Crater is faster):

<!-- signed-even-odd: competitor median / Crater lane median (above 1: Crater faster) -->
| Size | Trueform / cpu-only | Trueform / gpu-cpu | Trueform / gpu-only | MeshLib / cpu-only | MeshLib / gpu-cpu | MeshLib / gpu-only |
|---|---:|---:|---:|---:|---:|---:|
| Small | 1.10 | 3.23 | 3.84 | 0.64 | 1.89 | 2.24 |
| Medium | 1.26 | 6.90 | 7.17 | 0.68 | 3.70 | 3.85 |
| Huge | 1.26 | 14.85 | 16.61 | 0.65 | 7.71 | 8.63 |
| Giant | 0.98 | 24.45 | 24.82 | 0.45 | 11.12 | 11.29 |

- **Crater:** `MeshQuery::signed_distances` with `FillRule::OrientedSheet`
  (first table) or `FillRule::EvenOdd` (second table, exact sign);
  GPU: `prepare_signed_distances` + `project_resident` (+ fence or
  `download_signed_distances`).
- **MeshLib (added):** `findSignedDistances(refMesh, points)`: the projection
  above plus the sign from the pseudonormal at the closest point. It
  allocates and returns a new `VertScalars` per call (inside the clock, as
  that is its output contract).
- **Trueform (listed, same hold):** `tf::signed_distance` (pseudonormal sign).
- **Contract differences:** sign rule. MeshLib and Trueform use the
  pseudonormal sign, which the MeshLib documentation says can be wrong near
  self-intersections; Crater's EvenOdd sign is exact and OrientedSheet follows
  the oriented surface. On this closed, non-self-intersecting fixture all
  rules agree.
- **Agreement (MeshLib vs Crater CPU OrientedSheet, 4,096 rows, every size):**
  magnitudes within 1.2e-7, 0 sign differences.

## Refittable queries

A moving mesh: every call takes the next of 8 precomputed deformations of the
fixture (`refit-query-gpu-screen` frames), updates **every** vertex position
and then answers 4,096 queries (its points, and rays from those points toward
the origin, maximum 10).

Refit + closest point:

<!-- refit-closest: medians, ms, x1 -->
| Size | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib | Fastest competitor | Crater gpu-cpu lead |
|---|---:|---:|---:|---:|---:|---|---:|
| Small | 0.855 | 0.197 | 0.195 | 0.586 | 0.373 | MeshLib 0.373 | 1.89x |
| Medium | 6.96 | 0.341 | 0.526 | 2.45 | 1.05 | MeshLib 1.05 | 3.07x |
| Huge | 29.9 | 2.61 | 2.40 | 22.9 | 7.03 | MeshLib 7.03 | 2.70x |
| Giant | 112 | 9.20 | 7.89 | 72.8 | 22.7 | MeshLib 22.7 | 2.47x |

One-hit / median / p95 / p99 in ms (n pooled over both rounds; "(max)" where n < 500):

<!-- refit-closest: one-hit / median / p95 / tail, ms (n) -->
| Size | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib |
|---|---|---|---|---|---|
| Small | 0.907 / 0.855 / 0.944 / 0.993 (n=1000) | 0.348 / 0.197 / 0.227 / 0.352 (n=1000) | 1.09 / 0.195 / 0.205 / 0.224 (n=1000) | 1.07 / 0.586 / 0.625 / 0.666 (n=1000) | 0.715 / 0.373 / 0.573 / 0.995 (n=1000) |
| Medium | 6.68 / 6.96 / 7.51 / 7.98 (n=719) | 0.492 / 0.341 / 0.358 / 0.386 (n=1000) | 2.52 / 0.526 / 0.576 / 0.614 (n=1000) | 2.45 / 2.45 / 2.64 / 2.76 (n=1000) | 1.13 / 1.05 / 1.68 / 2.34 (n=1000) |
| Huge | 31.4 / 29.9 / 44.6 / 53.3 (max) (n=159) | 2.56 / 2.61 / 3.52 / 5.78 (n=1000) | 4.08 / 2.40 / 2.59 / 2.87 (n=1000) | 19.7 / 22.9 / 30.2 / 37.6 (max) (n=214) | 6.78 / 7.03 / 9.63 / 11.3 (n=551) |
| Giant | 112 / 112 / 129 / 138 (max) (n=38) | 7.81 / 9.20 / 13.1 / 33.5 (max) (n=393) | 29.6 / 7.89 / 12.6 / 30.4 (max) (n=461) | 83.8 / 72.8 / 79.4 / 81.6 (max) (n=58) | 21.4 / 22.7 / 26.7 / 29.4 (max) (n=216) |

Competitor median / Crater lane median (above 1: Crater is faster):

<!-- refit-closest: competitor median / Crater lane median (above 1: Crater faster) -->
| Size | Trueform / cpu-only | Trueform / gpu-cpu | Trueform / gpu-only | MeshLib / cpu-only | MeshLib / gpu-cpu | MeshLib / gpu-only |
|---|---:|---:|---:|---:|---:|---:|
| Small | 0.69 | 2.97 | 3.00 | 0.44 | 1.89 | 1.91 |
| Medium | 0.35 | 7.18 | 4.67 | 0.15 | 3.07 | 1.99 |
| Huge | 0.77 | 8.79 | 9.53 | 0.24 | 2.70 | 2.92 |
| Giant | 0.65 | 7.92 | 9.23 | 0.20 | 2.47 | 2.88 |

Refit + first-hit rays:

<!-- refit-raycast: medians, ms, x1 -->
| Size | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib | Manifold | Fastest competitor | Crater gpu-cpu lead |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Small | 0.457 | 0.191 | 0.175 | 0.340 | 0.193 | 29.7 | MeshLib 0.193 | 1.01x |
| Medium | 5.44 | 0.282 | 0.304 | 1.25 | 0.374 | 740 | MeshLib 0.374 | 1.33x |
| Huge | 20.7 | 2.13 | 2.10 | 12.5 | 3.81 | 19034 * | MeshLib 3.81 | 1.79x |
| Giant | 94.2 | 10.4 | 10.3 | 60.8 | 15.9 | 79439 * | MeshLib 15.9 | 1.53x |

One-hit / median / p95 / p99 in ms (n pooled over both rounds; "(max)" where n < 500):

<!-- refit-raycast: one-hit / median / p95 / tail, ms (n) -->
| Size | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib | Manifold |
|---|---|---|---|---|---|---|
| Small | 0.510 / 0.457 / 0.565 / 0.630 (n=1000) | 0.654 / 0.191 / 0.205 / 0.237 (n=1000) | 1.00 / 0.175 / 0.198 / 0.216 (n=1000) | 0.663 / 0.340 / 0.375 / 0.428 (n=1000) | 0.430 / 0.193 / 0.356 / 1.14 (n=1000) | 31.2 / 29.7 / 32.8 / 36.3 (max) (n=202) |
| Medium | 5.01 / 5.44 / 6.13 / 6.63 (n=918) | 0.637 / 0.282 / 0.299 / 0.345 (n=1000) | 2.01 / 0.304 / 0.338 / 0.403 (n=1000) | 1.18 / 1.25 / 1.40 / 1.54 (n=1000) | 0.476 / 0.374 / 0.626 / 0.912 (n=1000) | 724 / 740 / 782 / 782 (max) (n=10) |
| Huge | 22.8 / 20.7 / 30.9 / 39.6 (max) (n=226) | 2.23 / 2.13 / 2.35 / 2.48 (n=1000) | 3.48 / 2.10 / 2.50 / 3.84 (n=1000) | 18.4 / 12.5 / 13.7 / 20.1 (max) (n=401) | 4.89 / 3.81 / 5.42 / 6.76 (n=967) | 17983 / 19034 / 19034 / 19034 (max) (n=1) * |
| Giant | 99.1 / 94.2 / 108 / 117 (max) (n=45) | 10.4 / 10.4 / 11.1 / 25.2 (max) (n=382) | 26.0 / 10.3 / 10.9 / 39.6 (max) (n=385) | 69.0 / 60.8 / 63.4 / 71.1 (max) (n=69) | 15.5 / 15.9 / 17.9 / 21.0 (max) (n=312) | 79439 / 79439 / 79439 / 79439 (max) (n=1) * |

Competitor median / Crater lane median (above 1: Crater is faster):

<!-- refit-raycast: competitor median / Crater lane median (above 1: Crater faster) -->
| Size | Trueform / cpu-only | Trueform / gpu-cpu | Trueform / gpu-only | MeshLib / cpu-only | MeshLib / gpu-cpu | MeshLib / gpu-only | Manifold / cpu-only | Manifold / gpu-cpu | Manifold / gpu-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | 0.74 | 1.79 | 1.94 | 0.42 | 1.01 | 1.10 | 65.05 | 155.98 | 169.69 |
| Medium | 0.23 | 4.43 | 4.12 | 0.07 | 1.33 | 1.23 | 136.16 | 2621.40 | 2434.34 |
| Huge | 0.60 | 5.86 | 5.95 | 0.18 | 1.79 | 1.82 | 799.25 * | 8183.09 * | 8630.57 * |
| Giant | 0.65 | 5.87 | 5.91 | 0.17 | 1.53 | 1.54 | 796.43 * | 7724.11 * | 7720.88 * |

- **Crater:** `RefittableMeshQuery::update_all_positions` + query (cpu-only);
  `GpuRefittableMeshQuery::update_positions` (host upload + GPU refit) +
  query, rows resident (gpu-only) or emitted (gpu-cpu).
- **MeshLib (added):** the frame's positions are copied into the mesh,
  `Mesh::updateCaches(all vertices)` refits its AABB tree, then
  `findProjections` or `multiRayMeshIntersect`.
- **Manifold (added, rays only):** `WarpBatch` from the source to the frame
  (copy, re-sort, collider rebuild; see "Has no such operation"), then the
  `RayCast` batch. Refit + closest: no such operation.
- **Trueform (listed, same hold):** positions copied, `aabb_mod_tree::update`
  with every face dirty, then the query (shim v3).
- **Contract differences:** Manifold rebuilds instead of refitting and
  returns all hits. A surface-origin inward ray returns the far exit in
  Manifold (`MANIFOLD_REFIT_BRINGUP.md`); this ray set has no origin on the
  surface.
- **Lane note:** at Medium the gpu-only median of refit + closest (0.53 ms)
  is above gpu-cpu (0.34 ms). gpu-only runs through the one-member group
  call here; this inversion is known from `GPU_QUERY_FINAL_MATRIX.md` and is
  reported as measured.
- **Agreement (last call's frame, 4,096 rows, all four sizes):** MeshLib
  squared distances within 1.9e-7 relative; MeshLib and Manifold rays 0
  hit/miss differences, distances within 4.8e-7 (Manifold: equal after f32
  rounding).

## Adjacency

<!-- adjacency: medians, ms, x1 -->
| Size | cpu-only | gpu-cpu | gpu-only | MeshLib | Trueform | Fastest competitor | Crater gpu-cpu lead |
|---|---:|---:|---:|---:|---:|---|---:|
| Small | 0.069 | 0.151 | 0.122 | 0.101 | 0.634 | MeshLib 0.101 | 0.67x |
| Medium | 2.97 | 0.744 | 0.154 | 0.639 | 13.5 | MeshLib 0.639 | 0.86x |
| Huge | 43.2 | 7.70 | 0.337 | 7.91 | 274 | MeshLib 7.91 | 1.03x |
| Giant | 219 | 31.4 | 1.50 | 39.1 | 1672 | MeshLib 39.1 | 1.25x |

One-hit / median / p95 / p99 in ms (n pooled over both rounds; "(max)" where n < 500):

<!-- adjacency: one-hit / median / p95 / tail, ms (n) -->
| Size | cpu-only | gpu-cpu | gpu-only | gpu-cpu (reused outputs) | MeshLib | Trueform |
|---|---|---|---|---|---|---|
| Small | 0.140 / 0.069 / 0.104 / 0.109 (n=1000) | 2.91 / 0.151 / 0.172 / 0.188 (n=1000) | 0.526 / 0.122 / 0.140 / 0.155 (n=1000) | 0.152 / 0.149 / 0.171 / 0.191 (n=1000) | 0.808 / 0.101 / 0.115 / 0.128 (n=1000) | 1.09 / 0.634 / 0.769 / 0.930 (n=1000) |
| Medium | 3.01 / 2.97 / 3.70 / 3.99 (n=1000) | 3.46 / 0.744 / 0.871 / 0.952 (n=1000) | 53.4 / 0.154 / 0.170 / 0.192 (n=1000) | 0.859 / 0.511 / 0.674 / 0.744 (n=1000) | 2.55 / 0.639 / 0.783 / 0.911 (n=1000) | 16.0 / 13.5 / 14.5 / 16.1 (max) (n=222) |
| Huge | 35.3 / 43.2 / 47.4 / 51.1 (max) (n=200) | 10.7 / 7.70 / 8.61 / 9.98 (max) (n=200) | 0.997 / 0.337 / 0.389 / 0.518 (max) (n=200) | 7.77 / 5.52 / 6.13 / 7.25 (max) (n=200) | 15.8 / 7.91 / 10.4 / 13.5 (max) (n=366) | 239 / 274 / 309 / 309 (max) (n=12) |
| Giant | 223 / 219 / 235 / 247 (max) (n=60) | 36.8 / 31.4 / 36.7 / 37.7 (max) (n=60) | 10.5 / 1.50 / 1.53 / 1.54 (max) (n=60) | 35.7 / 26.0 / 27.4 / 27.6 (max) (n=60) | 57.7 / 39.1 / 45.8 / 55.0 (max) (n=152) | 1374 / 1672 / 1785 / 1785 (max) (n=10) |

Competitor median / Crater lane median (above 1: Crater is faster):

<!-- adjacency: competitor median / Crater lane median (above 1: Crater faster) -->
| Size | MeshLib / cpu-only | MeshLib / gpu-cpu | MeshLib / gpu-only | MeshLib / gpu-cpu (reused outputs) | Trueform / cpu-only | Trueform / gpu-cpu | Trueform / gpu-only | Trueform / gpu-cpu (reused outputs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | 1.45 | 0.67 | 0.83 | 0.68 | 9.12 | 4.19 | 5.19 | 4.25 |
| Medium | 0.22 | 0.86 | 4.15 | 1.25 | 4.53 | 18.09 | 87.48 | 26.35 |
| Huge | 0.18 | 1.03 | 23.52 | 1.43 | 6.33 | 35.57 | 813.90 | 49.65 |
| Giant | 0.18 | 1.25 | 26.04 | 1.50 | 7.63 | 53.25 | 1112.90 | 64.22 |

The source-edge -> face adjacency of the fixture (every one of the 3F edge
uses), built from the indexed triangles.

- **Crater:** `MeshAdjacency::build`, flattened into the canonical
  edge -> face CSR (cpu-only); `compute_resident_group` (gpu-only); the same
  submission plus the CSR decoded into owned host arrays (gpu-cpu). The
  detail table also lists gpu-cpu decoding into reused outputs.
- **MeshLib (added):** `MeshBuilder::fromTriangles(triangulation)`: its
  half-edge `MeshTopology`, a fresh one per call (the previous one is
  released inside the clock).
- **Trueform (listed, same hold):** a fresh `tf::half_edges<int>` per call,
  every face incidence extracted, sorted and packed into an owned CSR (the
  route of the certified adapter and of the 2026-10 topology shim).
- **Contract differences:** MeshLib's output is a half-edge structure, not a
  sorted CSR. It answers the same question (the faces of an edge are
  `left(e)` and `right(e)`), but MeshLib is not asked to sort or pack
  anything, while Crater and Trueform deliver the canonical sorted CSR. The
  MeshLib number is therefore a lower bound for a CSR-equivalent output. The
  2026-09 certified adapter, which converted MeshLib's topology to the CSR in
  C++, measured 13.3 ms at Medium, most of it the conversion.
- **Agreement (all four sizes):** MeshLib keeps all F faces and reports
  E = 3F/2 undirected edges, equal to Crater's CSR edge count (3,977,856 at
  Giant); Trueform's CSR has the same E edges and 3F incidences.
- **Manifold:** not assigned for this feature (the earlier matrix lists
  `adapter-missing`).

## Connected components

<!-- components: medians, ms, x1 -->
| Size | cpu-only | gpu-cpu | gpu-only | MeshLib | Manifold | Trueform | Fastest competitor | Crater gpu-cpu lead |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Small | 0.014 | 0.118 | 0.106 | 0.023 | 0.008 | 0.034 | Manifold 0.008 | 0.06x |
| Medium | 0.603 | 0.131 | 0.108 | 0.242 | 0.602 | 0.683 | MeshLib 0.242 | 1.86x |
| Huge | 6.19 | 1.13 | 0.275 | 4.13 | 9.15 | 6.81 | MeshLib 4.13 | 3.65x |
| Giant | 34.4 | 3.63 | 0.928 | 23.5 | 58.8 | 35.6 | MeshLib 23.5 | 6.47x |

One-hit / median / p95 / p99 in ms (n pooled over both rounds; "(max)" where n < 500):

<!-- components: one-hit / median / p95 / tail, ms (n) -->
| Size | cpu-only | gpu-cpu | gpu-only | MeshLib | Manifold | Trueform |
|---|---|---|---|---|---|---|
| Small | 0.025 / 0.014 / 0.021 / 0.021 (n=1000) | 1.96 / 0.118 / 0.161 / 0.282 (n=1000) | 2.88 / 0.106 / 0.117 / 0.148 (n=1000) | 0.977 / 0.023 / 0.053 / 0.076 (n=1000) | 0.027 / 0.008 / 0.010 / 0.013 (n=1000) | 0.556 / 0.034 / 0.043 / 0.059 (n=1000) |
| Medium | 0.674 / 0.603 / 0.898 / 0.963 (n=1000) | 1.71 / 0.131 / 0.144 / 0.155 (n=1000) | 0.715 / 0.108 / 0.122 / 0.132 (n=1000) | 0.374 / 0.242 / 0.284 / 0.327 (n=1000) | 0.724 / 0.602 / 0.757 / 0.861 (n=1000) | 2.17 / 0.683 / 0.781 / 0.826 (n=1000) |
| Huge | 7.35 / 6.19 / 7.02 / 7.76 (max) (n=400) | 3.12 / 1.13 / 1.42 / 3.06 (max) (n=400) | 1.32 / 0.275 / 0.323 / 2.29 (max) (n=400) | 4.89 / 4.13 / 4.39 / 4.73 (n=723) | 10.5 / 9.15 / 10.5 / 11.6 (max) (n=325) | 10.2 / 6.81 / 7.83 / 10.3 (max) (n=437) |
| Giant | 30.7 / 34.4 / 39.5 / 42.1 (max) (n=120) | 6.31 / 3.63 / 4.33 / 5.02 (max) (n=120) | 9.37 / 0.928 / 1.05 / 1.11 (max) (n=120) | 25.4 / 23.5 / 26.8 / 36.8 (max) (n=253) | 66.8 / 58.8 / 68.4 / 81.4 (max) (n=102) | 45.8 / 35.6 / 42.9 / 56.9 (max) (n=166) |

Competitor median / Crater lane median (above 1: Crater is faster):

<!-- components: competitor median / Crater lane median (above 1: Crater faster) -->
| Size | MeshLib / cpu-only | MeshLib / gpu-cpu | MeshLib / gpu-only | Manifold / cpu-only | Manifold / gpu-cpu | Manifold / gpu-only | Trueform / cpu-only | Trueform / gpu-cpu | Trueform / gpu-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | 1.71 | 0.20 | 0.22 | 0.56 | 0.06 | 0.07 | 2.51 | 0.29 | 0.32 |
| Medium | 0.40 | 1.86 | 2.24 | 1.00 | 4.61 | 5.58 | 1.13 | 5.23 | 6.32 |
| Huge | 0.67 | 3.65 | 14.99 | 1.48 | 8.09 | 33.25 | 1.10 | 6.02 | 24.75 |
| Giant | 0.68 | 6.47 | 25.29 | 1.71 | 16.20 | 63.35 | 1.03 | 9.82 | 38.42 |

Edge-connected components of the one-shell fixture (the scorecard's contract:
`components-gpu-screen SCALE 1 N edge one`): a component label per triangle
and the component count.

- **Crater:** `MeshComponents::analyze` (cpu-only); labels and sizes resident
  (gpu-only) or emitted into owned host labels (gpu-cpu), packed emit on.
- **MeshLib (added):** `MeshComponents::getAllComponentsMap(mesh, PerEdge)`:
  a region id per face plus the count. It runs on MeshLib's mesh, whose
  half-edge topology exists before the clock (a MeshLib user always holds
  one); Crater's CPU lane starts from the indexed triangles.
- **Manifold (added):** `Manifold::Decompose()`. It labels the vertices and
  returns the components as separate manifolds; for a single component it
  returns the input itself. It does not return per-triangle labels.
- **Trueform (listed, same hold):**
  `tf::make_manifold_edge_connected_component_labels`.
- **Contract differences:** MeshLib works on its prepared half-edge mesh;
  Manifold returns meshes, not labels, and on this one-shell fixture never
  has to split anything. Only Crater and Trueform start from raw indexed
  triangles and return per-triangle labels.
- **Agreement (all four sizes):** all engines report 1 component; MeshLib
  and Trueform label all F triangles with one label; Manifold's single part
  has F triangles.

## Collision pairs

<!-- collision: medians, ms, x1 -->
| Size | cpu-only | gpu-cpu | MeshLib | Trueform | Fastest competitor | Crater gpu-cpu lead |
|---|---:|---:|---:|---:|---|---:|
| Small | 0.943 | 0.158 | 0.113 | 0.072 | Trueform 0.072 | 0.46x |
| Medium | 19.3 | 0.308 | 1.18 | 0.371 | Trueform 0.371 | 1.20x |
| Huge | 138 | 0.600 | 4.70 | 1.32 | Trueform 1.32 | 2.21x |
| Giant | 442 | 1.32 | 12.8 | 2.86 | Trueform 2.86 | 2.17x |

One-hit / median / p95 / p99 in ms (n pooled over both rounds; "(max)" where n < 500):

<!-- collision: one-hit / median / p95 / tail, ms (n) -->
| Size | cpu-only | gpu-cpu | MeshLib | Trueform |
|---|---|---|---|---|
| Small | 1.02 / 0.943 / 1.17 / 1.38 (n=1000) | 0.871 / 0.158 / 0.195 / 0.263 (n=1000) | 5.28 / 0.113 / 0.157 / 0.195 (n=1000) | 1.52 / 0.072 / 0.083 / 0.105 (n=1000) |
| Medium | 17.5 / 19.3 / 20.9 / 22.4 (n=600) | 1.31 / 0.308 / 0.452 / 0.476 (n=600) | 1.70 / 1.18 / 1.40 / 1.84 (n=1000) | 0.472 / 0.371 / 0.400 / 0.456 (n=1000) |
| Huge | 122 / 138 / 144 / 145 (max) (n=80) | 2.22 / 0.600 / 0.797 / 1.61 (max) (n=80) | 5.91 / 4.70 / 5.32 / 5.81 (n=634) | 1.64 / 1.32 / 1.51 / 1.56 (max) (n=600) |
| Giant | 368 / 442 / 456 / 456 (max) (n=24) | 5.19 / 1.32 / 1.86 / 1.86 (max) (n=24) | 15.6 / 12.8 / 15.1 / 18.6 (max) (n=461) | 3.42 / 2.86 / 3.16 / 3.24 (max) (n=400) |

Competitor median / Crater lane median (above 1: Crater is faster):

<!-- collision: competitor median / Crater lane median (above 1: Crater faster) -->
| Size | MeshLib / cpu-only | MeshLib / gpu-cpu | Trueform / cpu-only | Trueform / gpu-cpu |
|---|---:|---:|---:|---:|
| Small | 0.12 | 0.72 | 0.08 | 0.46 |
| Medium | 0.06 | 3.82 | 0.02 | 1.20 |
| Huge | 0.03 | 7.83 | 0.01 | 2.21 |
| Giant | 0.03 | 9.68 | 0.01 | 2.17 |

Every colliding triangle pair between the fixture (A) and a second mesh
(B = A scaled by 0.9, 1.1, 1), B placed by the screen's rigid transform
(rotation z 0.4, x 0.2, translation 0.8, 0.15, 0.05). Both trees are
prepared before the clock.

- **Crater:** `MeshColliderInstance::colliding_pairs` (cpu-only: BVH broad
  phase, exact f64 narrow phase); GPU conservative candidates, one readback,
  then the same exact narrow phase on the candidates (gpu-cpu). There is no
  gpu-only lane: the undecided pairs get the exact test on the CPU.
- **MeshLib (added):** `findCollidingTriangles(a, b, rigidB2A)` on the two
  cached AABB trees; returns a new pair vector per call.
- **Trueform (listed, same hold):** the existing
  `trueform_collision_pairs_bench` (`tf::gather_ids` with `tf::intersects_f`
  over two trees, pairs sorted inside the clock). It prints statistics only,
  so its median is the mean of its two rounds' medians and its tail is the
  worse round's p99.
- **Contract differences:** Crater returns the pairs sorted and decides
  them with exact predicates; MeshLib returns them unsorted (its narrow
  phase is its own f32/f64 triangle test); Trueform returns slightly more
  pairs.
- **Agreement:** MeshLib's pair set equals Crater's exact pairs at all four
  sizes (0 missing, 0 extra; 11,454 pairs at Giant). Trueform has 0 missing
  and a few extra (conservative) pairs: 1 at Small, 4 at Medium, 7 at Huge,
  24 at Giant.

## Measurements (area, volume)

<!-- measure: medians, ms, x1 -->
| Size | cpu-only | gpu-cpu | gpu-only | MeshLib | Manifold | Trueform | Fastest competitor | Crater gpu-cpu lead |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Small | 0.004 | 0.088 | 0.077 | 0.026 | 0.008 | 0.004 | Trueform 0.004 | 0.05x |
| Medium | 0.018 | 0.087 | 0.083 | 0.151 | 0.186 | 0.036 | Trueform 0.036 | 0.41x |
| Huge | 0.219 | 0.108 | 0.094 | 1.31 | 4.38 | 0.264 | Trueform 0.264 | 2.45x |
| Giant | 0.359 | 0.154 | 0.162 | 14.4 | 39.1 | 1.77 | Trueform 1.77 | 11.53x |

One-hit / median / p95 / p99 in ms (n pooled over both rounds; "(max)" where n < 500):

<!-- measure: one-hit / median / p95 / tail, ms (n) -->
| Size | cpu-only | cpu-only (f64) | gpu-cpu | gpu-cpu (stream) | gpu-only | MeshLib | Manifold | Trueform |
|---|---|---|---|---|---|---|---|---|
| Small | 0.008 / 0.004 / 0.005 / 0.005 (n=1000) | 0.007 / 0.008 / 0.010 / 0.012 (n=1000) | 0.089 / 0.088 / 0.126 / 0.176 (n=1000) | 0.100 / 0.030 / 0.061 / 0.081 (n=1000) | 1.01 / 0.077 / 0.106 / 0.121 (n=1000) | 0.771 / 0.026 / 0.032 / 0.041 (n=1000) | 0.006 / 0.008 / 0.009 / 0.010 (n=1000) | 0.005 / 0.004 / 0.006 / 0.007 (n=1000) |
| Medium | 0.536 / 0.018 / 0.032 / 0.036 (n=1000) | 0.179 / 0.123 / 0.165 / 0.178 (n=1000) | 0.093 / 0.087 / 0.123 / 0.185 (n=1000) | 0.101 / 0.028 / 0.068 / 0.094 (n=1000) | 0.673 / 0.083 / 0.098 / 0.107 (n=1000) | 0.229 / 0.151 / 0.218 / 0.310 (n=1000) | 0.188 / 0.186 / 0.194 / 0.278 (n=1000) | 0.572 / 0.036 / 0.059 / 0.084 (n=1000) |
| Huge | 1.86 / 0.219 / 0.430 / 0.498 (n=1000) | 0.488 / 0.398 / 0.557 / 0.688 (n=1000) | 0.104 / 0.108 / 0.132 / 0.144 (n=1000) | 0.116 / 0.034 / 0.045 / 0.077 (n=1000) | 2.03 / 0.094 / 0.127 / 0.147 (n=1000) | 2.65 / 1.31 / 2.51 / 3.29 (n=1000) | 9.97 / 4.38 / 5.31 / 6.66 (n=673) | 1.52 / 0.264 / 0.334 / 0.413 (n=1000) |
| Giant | 9.29 / 0.359 / 0.571 / 1.01 (n=1000) | 2.67 / 1.85 / 2.42 / 2.98 (n=1000) | 0.253 / 0.154 / 0.179 / 0.230 (n=1000) | 0.179 / 0.082 / 0.093 / 0.211 (n=1000) | 9.56 / 0.162 / 0.189 / 0.204 (n=1000) | 16.0 / 14.4 / 17.1 / 20.0 (max) (n=411) | 31.0 / 39.1 / 53.2 / 59.5 (max) (n=154) | 3.75 / 1.77 / 2.37 / 2.88 (n=1000) |

Competitor median / Crater lane median (above 1: Crater is faster):

<!-- measure: competitor median / Crater lane median (above 1: Crater faster) -->
| Size | MeshLib / cpu-only | MeshLib / cpu-only (f64) | MeshLib / gpu-cpu | MeshLib / gpu-cpu (stream) | MeshLib / gpu-only | Manifold / cpu-only | Manifold / cpu-only (f64) | Manifold / gpu-cpu | Manifold / gpu-cpu (stream) | Manifold / gpu-only | Trueform / cpu-only | Trueform / cpu-only (f64) | Trueform / gpu-cpu | Trueform / gpu-cpu (stream) | Trueform / gpu-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | 6.54 | 3.33 | 0.30 | 0.87 | 0.34 | 2.07 | 1.06 | 0.10 | 0.28 | 0.11 | 1.04 | 0.53 | 0.05 | 0.14 | 0.05 |
| Medium | 8.37 | 1.23 | 1.73 | 5.38 | 1.83 | 10.28 | 1.52 | 2.13 | 6.61 | 2.25 | 1.97 | 0.29 | 0.41 | 1.27 | 0.43 |
| Huge | 6.00 | 3.29 | 12.17 | 39.07 | 14.00 | 20.04 | 11.00 | 40.65 | 130.56 | 46.77 | 1.21 | 0.66 | 2.45 | 7.85 | 2.81 |
| Giant | 40.24 | 7.82 | 93.85 | 177.00 | 89.13 | 108.90 | 21.17 | 254.01 | 479.06 | 241.23 | 4.94 | 0.96 | 11.53 | 21.75 | 10.95 |

Surface area and signed volume of the fixture.

- **Crater:** `surface_area_f32` + `signed_volume_f32` (cpu-only, the faster
  f32 CPU contract); the detail table adds the f64 CPU functions
  ("cpu-only (f64)"), which are in the GPU result's precision class.
  gpu-only: both reductions in one submission, totals resident; gpu-cpu: the
  same plus the totals emitted as f64 (`download`), call after call;
  "gpu-cpu (stream)" is the pipelined emit with 8 calls in flight (sustained
  time per emitted call), the lane the scorecard judges.
- **MeshLib (added):** `Mesh::area()` + `Mesh::volume()` (f64 totals).
- **Manifold (added):** `SurfaceArea()` + `Volume()` (f64 totals).
- **Trueform (listed, same hold):** `tf::area` + `tf::signed_volume` (f32).
- **Statistics:** `measure-gpu-screen` prints statistics, not samples. Its
  median here is the mean of the two rounds' medians, p95/p99 the worse
  round (500 calls a round).
- **Contract differences:** precision class only. Crater's GPU lanes return
  the deterministic exact-rounded f64 result (bit-identical to
  `reference_measurement`); MeshLib and Manifold sum in f64 in their own
  order; Trueform and Crater's default CPU lane are f32.
- **Agreement (against Crater's f64 CPU totals, all four sizes):** Manifold
  equal to 1.1e-15 relative; MeshLib area within 1.7e-9, volume within
  1.8e-15; Trueform (f32 accumulation) area within 2.6e-6 and volume within
  1.6e-6 (largest at Giant).

## Euclidean neighbourhoods

<!-- radius: medians, ms, x1 -->
| Size | cpu-only | gpu-cpu | gpu-only | MeshLib | Trueform | Fastest competitor | Crater gpu-cpu lead |
|---|---:|---:|---:|---:|---:|---|---:|
| Small | 0.223 | 0.200 | 0.362 | 0.858 | 0.243 | Trueform 0.243 | 1.21x |
| Medium | 29.9 | 1.26 | 0.727 | 3.42 | 2.28 | Trueform 2.28 | 1.81x |
| Huge | 5007 | 15.7 | 6.11 | 116 | 120 | MeshLib 116 | 7.39x |
| Giant | 46169 | 63.2 | 27.4 | 603 | 817 | MeshLib 603 | 9.55x |

One-hit / median / p95 / p99 in ms (n pooled over both rounds; "(max)" where n < 500):

<!-- radius: one-hit / median / p95 / tail, ms (n) -->
| Size | cpu-only | gpu-cpu | gpu-cpu (reused output) | gpu-only | MeshLib | Trueform |
|---|---|---|---|---|---|---|
| Small | 0.256 / 0.223 / 0.279 / 0.286 (max) (n=400) | 0.528 / 0.200 / 0.279 / 0.333 (max) (n=400) | 0.182 / 0.224 / 0.282 / 0.287 (max) (n=400) | 6.20 / 0.362 / 0.417 / 0.485 (max) (n=400) | 1.47 / 0.858 / 1.08 / 1.21 (n=1000) | 1.46 / 0.243 / 0.339 / 0.503 (max) (n=400) |
| Medium | 24.6 / 29.9 / 37.7 / 38.7 (max) (n=120) | 1.58 / 1.26 / 1.44 / 1.77 (max) (n=120) | 1.26 / 1.28 / 1.59 / 3.34 (max) (n=120) | 0.918 / 0.727 / 0.799 / 2.66 (max) (n=120) | 4.01 / 3.42 / 4.18 / 4.66 (n=868) | 5.52 / 2.28 / 2.91 / 3.09 (max) (n=120) |
| Huge | 6195 / 5007 / 6562 / 6562 (max) (n=8) | 57.4 / 15.7 / 16.8 / 16.8 (max) (n=8) | 17.7 / 12.1 / 13.6 / 13.6 (max) (n=8) | 6.10 / 6.11 / 6.64 / 6.64 (max) (n=8) | 139 / 116 / 155 / 158 (max) (n=44) | 171 / 120 / 530 / 530 (max) (n=20) |
| Giant | 46169 / 46169 / 46169 / 46169 (max) (n=1) | 214 / 63.2 / 84.0 / 84.0 (max) (n=8) | 61.1 / 57.2 / 59.7 / 59.7 (max) (n=8) | 27.3 / 27.4 / 27.9 / 27.9 (max) (n=8) | 439 / 603 / 715 / 715 (max) (n=11) | 617 / 817 / 880 / 880 (max) (n=8) |

Competitor median / Crater lane median (above 1: Crater is faster):

<!-- radius: competitor median / Crater lane median (above 1: Crater faster) -->
| Size | MeshLib / cpu-only | MeshLib / gpu-cpu | MeshLib / gpu-cpu (reused output) | MeshLib / gpu-only | Trueform / cpu-only | Trueform / gpu-cpu | Trueform / gpu-cpu (reused output) | Trueform / gpu-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | 3.84 | 4.29 | 3.83 | 2.37 | 1.09 | 1.21 | 1.08 | 0.67 |
| Medium | 0.11 | 2.72 | 2.68 | 4.71 | 0.08 | 1.81 | 1.79 | 3.14 |
| Huge | 0.02 | 7.39 | 9.57 | 18.93 | 0.02 | 7.65 | 9.90 | 19.59 |
| Giant | 0.01 | 9.55 | 10.56 | 22.05 | 0.02 | 12.93 | 14.28 | 29.83 |

All-vertex Euclidean radius neighbourhoods: for every vertex, the ids of all
other vertices within r = 1.75 x 2 pi / segments (on average 15 neighbours per vertex
at Small, 27 at Medium, 62 at Huge, 69 at Giant), the centre excluded.

- **Crater:** `VertexNeighborhoodIndex::all_euclidean_neighborhoods`
  (cpu-only, the serial x-slab scan, with distances);
  `all_euclidean_neighbor_ids_gpu` (gpu-cpu: the id rows in host memory);
  `..._gpu_resident` (gpu-only). The detail table adds gpu-cpu into a
  reused host output.
- **MeshLib (added, composed):** no batch call exists. For every vertex one
  `findPointsInBall(mesh, ball(vertex, r))` on the mesh's cached
  `AABBTreePoints`, on 16 threads, ids appended through MeshLib's callback
  and the centre dropped; per-vertex counts plus per-thread id arrays are
  the result.
- **Trueform (listed, same hold):** the existing
  `trueform_radius_neighborhood_bench` (`tf::make_neighborhoods` over the
  vertex link: it grows along mesh edges while the distance stays within r,
  which equals the Euclidean ball on this fixture). Statistics only, as for
  collision.
- **Contract differences:** Crater's CPU lane also returns distances and is
  serial; the GPU lanes, MeshLib and Trueform return ids only. MeshLib's
  rows are unsorted (sorted after the clock for the comparison). Trueform's
  call is a mesh-connected search, not a spatial one.
- **Giant:** one Crater CPU call takes 46 s, so the screen's single
  reference call is the cpu-only sample (n = 1) and only the id lanes are
  sampled (8 calls each).
- **Agreement (every vertex, all four sizes):** Trueform's rows equal
  Crater's reference rows everywhere (0 differing rows). MeshLib's rows equal
  them at Small and Medium; at Huge and at Giant exactly one vertex pair
  (2 rows) differs, a pair whose distance lies within 3e-8 relative of r
  (Huge: 1.0e-8 inside r, kept by Crater, dropped by MeshLib; Giant: 2.7e-8
  outside r, kept by MeshLib). That is the f32 rounding of MeshLib's ball
  test, not a missed neighbour.

## Sampled surface fidelity

<!-- fidelity: medians, ms, x1 -->
| Size | cpu-only | gpu-cpu | gpu-only | MeshLib | Trueform | Fastest competitor | Crater gpu-cpu lead |
|---|---:|---:|---:|---:|---:|---|---:|
| Small | 0.366 | 0.103 | 0.104 | 0.060 | 0.070 | MeshLib 0.060 | 0.59x |
| Medium | 21.0 | 0.396 | 0.388 | 3.06 | 4.45 | MeshLib 3.06 | 7.73x |
| Huge | 938 | 7.50 | 7.49 | 96.5 | 189 | MeshLib 96.5 | 12.88x |
| Giant | 9143 | 76.2 | 76.2 | 857 | 1835 | MeshLib 857 | 11.24x |

One-hit / median / p95 / p99 in ms (n pooled over both rounds; "(max)" where n < 500):

<!-- fidelity: one-hit / median / p95 / tail, ms (n) -->
| Size | cpu-only | gpu-cpu | gpu-only | MeshLib | Trueform |
|---|---|---|---|---|---|
| Small | 0.376 / 0.366 / 0.508 / 0.677 (n=1000) | 0.127 / 0.103 / 0.130 / 0.169 (n=1000) | 1.35 / 0.104 / 0.129 / 0.191 (n=1000) | 1.35 / 0.060 / 0.108 / 0.379 (n=1000) | 1.06 / 0.070 / 0.077 / 0.089 (n=1000) |
| Medium | 20.2 / 21.0 / 22.3 / 22.8 (max) (n=200) | 0.387 / 0.396 / 0.439 / 0.499 (max) (n=200) | 1.22 / 0.388 / 0.435 / 0.579 (max) (n=200) | 2.63 / 3.06 / 4.89 / 6.12 (n=900) | 4.91 / 4.45 / 5.03 / 5.74 (n=662) |
| Huge | 898 / 938 / 964 / 964 (max) (n=10) | 7.45 / 7.50 / 7.57 / 7.57 (max) (n=10) | 58.9 / 7.49 / 7.52 / 7.52 (max) (n=10) | 105 / 96.5 / 108 / 110 (max) (n=32) | 190 / 189 / 203 / 203 (max) (n=17) |
| Giant | 9085 / 9143 / 9201 / 9201 (max) (n=4) | 76.0 / 76.2 / 76.3 / 76.3 (max) (n=4) | 306 / 76.2 / 76.3 / 76.3 (max) (n=4) | 824 / 857 / 924 / 924 (max) (n=15) | 1674 / 1835 / 1853 / 1853 (max) (n=10) |

Competitor median / Crater lane median (above 1: Crater is faster):

<!-- fidelity: competitor median / Crater lane median (above 1: Crater faster) -->
| Size | MeshLib / cpu-only | MeshLib / gpu-cpu | MeshLib / gpu-only | Trueform / cpu-only | Trueform / gpu-cpu | Trueform / gpu-only |
|---|---:|---:|---:|---:|---:|---:|
| Small | 0.16 | 0.59 | 0.58 | 0.19 | 0.68 | 0.67 |
| Medium | 0.15 | 7.73 | 7.89 | 0.21 | 11.25 | 11.48 |
| Huge | 0.10 | 12.88 | 12.89 | 0.20 | 25.14 | 25.18 |
| Giant | 0.09 | 11.24 | 11.25 | 0.20 | 24.07 | 24.07 |

Sampled directed surface fidelity from the fixture to a scaled, shifted copy
(x 1.05 + 0.1, y 1.05, z 1.15): one sample per source triangle (its
centroid, weighted by the triangle's area; `fidelity-gpu-screen ... 1`),
projected onto the target; area-weighted Chamfer mean and RMS and the
sampled Hausdorff bound.

- **Crater:** `PreparedProximityMesh::directed_fidelity_to` (cpu-only, f64);
  `evaluate` with the 32-byte totals resident (gpu-only) or downloaded
  (gpu-cpu).
- **MeshLib (added, composed):** the runner computes the centroids and area
  weights (one thread), calls `PointsToMeshProjector::findProjections`
  onto the target (its AABB tree prepared), and reduces the squared
  distances. MeshLib has no single call for this (see "Has no such
  operation").
- **Trueform (listed, same hold, composed):** the same composition with
  `tf::neighbor_search` per sample in a TBB parallel_for.
- **Contract differences:** the competitors' samples and reductions are the
  runner's own f64/f32 code around one library call; their projections are
  f32. Crater's CPU lane is f64 and also certifies Hausdorff bounds (not
  compared here). The earlier Trueform figure for this feature
  (`GPU_FIDELITY_SCREEN.md`, 0.82 ms at Small) came from a heavier
  composition; this runner's Trueform composition is leaner and faster.
- **Giant:** one Crater CPU call takes about 9 s, so its CPU lane runs once
  per round without warmup (`FIDELITY_CPU_ONE_HIT=1`).
- **Agreement (against Crater's f64 CPU reference, all four sizes):**
  MeshLib and Trueform Chamfer mean within 9.1e-9 relative, RMS within
  7.7e-9, sampled Hausdorff within 3.6e-7 (f32 projections).

## Host load and memory

| Hold | Released (UTC) | Held s | CPU gate % (5-s mean, tries) | Minimum free RAM so far, GiB |
|---|---|---:|---:|---:|
| q-small | 2026-11-16T00:29:19Z | 96 | 32 (4) | 25.6 |
| q-medium | 2026-11-16T00:34:14Z | 109 | 20 (1) | 25.6 |
| q-huge | 2026-11-16T00:53:52Z | 153 | 57 (4) | 25.6 |
| q-giant-static | 2026-11-16T01:01:15Z | 96 | 24 (4) | 25.6 |
| q-giant-refit | 2026-11-16T01:05:31Z | 100 | 32 (4) | 25.6 |
| q-huge-manifold | 2026-11-16T01:27:18Z | 99 | 26 (4) | 25.6 |
| f-sm-topology | 2026-11-16T01:33:50Z | 73 | 21 (4) | 25.6 |
| f2-sm-topology | 2026-11-16T02:00:38Z | 116 | 43 (4) | 25.6 |
| f2-sm-pairs | 2026-11-16T02:28:07Z | 123 | 30 (4) | 25.6 |
| q-huge-manifold-refit | 2026-11-16T02:40:12Z | 87 | 43 (4) | 25.6 |
| q-giant-manifold | 2026-11-16T02:55:08Z | 185 | 35 (4) | 25.6 |
| f2-huge-topology | 2026-11-16T03:08:32Z | 108 | 32 (4) | 25.6 |
| f2-huge-pairs | 2026-11-16T03:17:44Z | 90 | 37 (4) | 25.6 |
| f2-huge-radius | 2026-11-16T03:29:44Z | 140 | 74 (4) | 25.6 |
| f2-giant-topology | 2026-11-16T03:49:40Z | 110 | 51 (4) | 25.6 |
| f2-giant-pairs | 2026-11-16T04:02:15Z | 125 | 29 (4) | 25.6 |
| f2-giant-fidelity | 2026-11-16T04:10:25Z | 95 | 20 (1) | 25.6 |
| f2-giant-radius | 2026-11-16T04:20:54Z | 98 | 9 (1) | 25.6 |
| q-giant-manifold-refit | 2026-11-16T04:25:21Z | 111 | 9 (1) | 25.6 |
| q-huge-rays-rerun | 2026-11-16T04:28:12Z | 15 | 10 (1) | 25.6 |

## Files

All under `benchmarks/results/2026-11-15-windows-w15-coverage-queries/`.

| Path | Contents |
|---|---|
| `results.json`, `tables/*.md` | Per-cell statistics and the tables above (written by `scripts/summarize.py`) |
| `raw/<hold>/` | One JSON per process (all samples) and its stderr; hold names: `q-*` queries, `f-*` other features |
| `holds.jsonl` | Per hold: release time, seconds held, CPU gate, minimum free RAM seen so far |
| `agreement-*.jsonl` | Output agreement of the competitor dumps with the Crater references |
| `build-info.json` | Versions, build commands and SHA-256 of rlibs, runners and fixtures |
| `scripts/crater/w15q-queries.rs` | Crater three-lane query comparator (with the Trueform shim lane) and the fixture export |
| `scripts/meshlib/ml_w15q.rs` | MeshLib 3.2.0.29 runner (Rust crate) |
| `scripts/manifold/`, `scripts/trueform/` | Manifold and Trueform runners (C++, CMake) |
| `scripts/*.sh`, `scripts/*.py` | Lock, hold and campaign scripts, summarizer, agreement checks, this page's source |

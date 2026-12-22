# GPU 5x scorecard (2026-11-08)

Internal status, CPU-only desk review of the benchmark docs at
`origin/facenormals-group-tmp` (9e3e730b). No new measurement was taken for
this page, except section 4 (quiet-host re-measure, 2026-11-09).

**Wave 14 resume / wave 15 integration (2026-11-16).** Merged on top of
`origin/dev` 06097e14 (merge commits, no conflicts): `gpu-w14r/icp-prep`
(4c9314fd: the exact reservation of the ICP CPU target tree, CPU code
only), `measure/w14r-meshlib-3.2` (c046ea25: the MeshLib 3.2.0.29
comparison tables and raw results, measurement only) and
`gpu-w14r/plane-slice-readonly` (715ad7e1: a rejected experiment, evidence
only). Imported as docs and raw evidence only, without merging the
branches: the rejected two-body replay diagnostic of `gpu-w13/icp`
(bbc0fabc; that branch's held wave-12 kernel e9ba8406 is not on `dev`) and
the negative result of `gpu-w14r/hull` (79a1f604: design V2, the dated
screen section and the raw results; measured, not merged; the tight-cells
code was withdrawn). Under `crates/` the merged tree differs from 06097e14
only in `registration.rs` and the new `icp-prep-screen` bench binary. Rows
9 (competitor column: MeshLib 3.2.0.29), 25 (negative result, MeshLib 3.2
hull numbers), 27 (readonly variant rejected, prepared edges parked) and 37
(cold preparation, the new Giant x10 cell, the WARP gate decision) are
updated, with section 2 (new subsections "MeshLib 3.2.0.29" and "Wave 14
resume: docs only, held or under review"). No Huge/Giant or Small
checkmark changed, so the headline counts stand (39 of 52; the wave-13
scope audit below still governs how to read them). Not merged:
`gpu-w14r/exactbool` (under review; row 9 does not include its
Small/Medium speed-up) and every `gpu-w15/*` and `measure/w15-*` branch.
Combined gates on the merged tree 33d14902 all passed
(`results/2026-11-16-windows-w15-integration/`): the ICP GPU suites
natively and with `CRATER_GPU_LIMITS=webgpu-default` (5 binaries, 19
passed, in each limit set: point-to-plane 7, registration 2, batch 5,
pipeline 4, similarity 1); the CPU registration tests (`mesh_registration`
30, `mesh_similarity_registration` 19, `registration_modes` 6: 55 passed,
4 ignored); `gpu_point_to_plane_registration_dx12` on the RTX 4090's D3D12
adapter only (1 passed, 160.3 s, both scales match the CPU; WARP is a
time-capped diagnostic outside the gate by the coordinator's decision of
2026-11-16 and was not run); the CPU lib tests (589 passed, 54 ignored;
588 before this merge, the new reservation test is the 589th); one smoke
run each of `gpu_boolean` (32 passed, 4 ignored, the wave-12 count) and
`gpu_convex` (3 passed) natively, to show that the docs-only imports
changed nothing; a check of every `crater-bench` binary and both
wasm32 checks (no new warnings: 24 lines each, as in wave 12). The tests
ran in one lock hold of 206 s at 68% host load (other agents compiling);
no timing was taken for this page.

**Wave-13 scope audit (2026-11-14; no new timing).** The **39 of 52**
headline below is retained as the historical wave-12 count over the named
lanes and contracts. It is not a count of exact, complete-output GPU
operations, host-output wins, or current competitor wins. The table mixes
resident and host lanes, tolerance-based outputs, an approximate surface
geodesic graph mode, and incomplete size coverage. A current exact,
complete-output aggregate is **not established**; do not publish a revised
numerator or denominator until every included row has explicit eligibility.
See the contract audit and historical membership below.

**Wave-8 integration update (2026-11-08).** Rows 9 (exact Boolean), 13
(Euclidean neighborhoods), 25 (convex hull), 37-38 (ICP), 44 (Minkowski),
49-50 (repair) were updated from the dated 2026-11-08 sections of the
merged branches `gpu-w8/icp`, `gpu-w7/repair-diagnose`, `gpu-w7/hull`,
`gpu-w8/exactbool` and `gpu-w8/neighborhood`. Nearly all of those holds
ran at 60-100% host CPU load, so their CPU lanes are slow and their p95/p99
noisy; each row says where. Cells marked "pending" have no usable wave-8
number yet. The headline counts below were adjusted for these rows only.
Combined gates on the merged tree (47e58685) all passed: the merged
features' suites natively (28 binaries, 297 passed) and with
`CRATER_GPU_LIMITS=webgpu-default` (15 binaries, 70 passed), the
touched `*_dx12` FXC tests (repair, repair diagnose, radius lists), the CPU
lib tests (565 passed), `mesh_measure` in a debug build and both wasm32
checks (`results/2026-11-08-windows-w8-integration/`).

**Wave-9 integration update (2026-11-08).** Rows 24 (oriented bounds),
25 (convex hull, note), 27 (plane slice), 37 (point-to-plane ICP, note),
44 (Minkowski Medium), 45 (offset embedding check) and 49 (full repair)
were updated from the dated 2026-11-08 sections of the merged branches
`gpu-w7/offset-screen`, `gpu-w9/oriented-bounds`, `gpu-w9/icp`,
`gpu-w9/plane-slice`, `gpu-w9/full-repair` and `gpu-w8/hull`, together with
the matching section 2 gap rows, headline counts and priorities. These
holds also ran at 60-100% host CPU load; each row says where. Oriented
bounds is now a scored row (52 rows). Combined gates on the merged tree
(a907229e) all passed: the merged features' suites natively (17 binaries,
299 passed) and with `CRATER_GPU_LIMITS=webgpu-default` (9 binaries,
27 passed), the GPU lib unit tests of the offset screen, offset pair lists
and hull support (14 passed, both limit sets), the touched `*_dx12` FXC
tests (offset embedding, plane slice), the CPU lib tests (573 passed),
`mesh_measure` in a debug build, a check of the two changed bench screens
and both wasm32 checks (`results/2026-11-08-windows-w9-integration/`).

**Wave-10 integration update (2026-11-08).** Rows 14 (geodesic), 18
(seeded segmentation), 27 (plane slice), 45 (offset embedding check) and
49 (full repair) were updated from the dated 2026-11-08 wave-10 sections
of the merged branches `gpu-w10/offset` (per-call surface template, report
beside the GPU check), `gpu-w10/plane-slice` (contour topology in 4
dispatches instead of 16-21), `gpu-w10/segmentation` (Small seeded BFS in
one workgroup per 64 levels), `gpu-w10/geodesic` (pipelined lane 2:
`submit_to_host_members` / `receive_to_host`) and `gpu-w10/full-repair`
(parallel provenance build, in-place duplicate removal, no provenance
clones), together with the matching section 2 rows, headline counts and
priorities. Every change is bit-identical to its CPU definition; each
row's source section has the same-hold A/B. Most holds again ran at
40-100% host CPU load; each row says where. No row crossed the Huge/Giant
5x line in this wave (offset Huge x1 4.7x and Giant x10 4.9x are the
closest), so the headline counts are unchanged. Held back from this
wave (not merged): `gpu-w10/collision`, `gpu-w10/icp` and
`gpu-w10/exactbool` (see "Wave 10: branches not merged" at the end of
section 2). The five branches merged without conflicts (disjoint source
files). Combined gates on the merged tree (957b76c4) all passed: the
merged features' suites natively (14 binaries, 158 passed, 5 ignored:
offset, offset exact, slice, slice golden, segmentation, geodesic, exact
geodesic, mesh repair, repair diagnose, each with its CPU suite) and with
`CRATER_GPU_LIMITS=webgpu-default` (6 binaries, 26 passed), the GPU
lib unit tests of offset, the offset screen and the repair provenance
build (12 passed, both limit sets), the `*_dx12` FXC tests of every merged
feature (offset, slice, segmentation, geodesic, mesh repair: 5 passed),
the CPU lib tests (576 passed, 54 ignored), `mesh_measure` in a debug
build (16 passed), a check of the five feature bench screens and both
wasm32 checks (`results/2026-11-08-windows-w10-integration/`).

**Wave-11 integration update (2026-11-09).** Merged on top of baca2119
(merge commits, no conflicts): `gpu-w9/collision` (the held wave-10
collision branch, now with every kernel f32 operation bounded by the
coordinate magnitudes and an exact CPU path beyond 2^40), `gpu-w11/offset`
(streamed upload into a mapped ring, slot-pruned screen),
`gpu-w11/full-repair` (joined host sums, counts-only stitch diagnoses,
compact provenance), `gpu-w11/icp` (docs and screen only: wave-10 ratio
columns fixed, cooperative lane replay rejected for FXC) and
`gpu-w11/hero` (site hero's GPU lane: packed CPU plan plus GPU assembly
from the payload, EXACT_BOOLEAN_DESIGN.md §19). Rows 8 (collision: 6.3-557x
vs CPU, Small now clears 5x at the median), 45 (offset: Giant 5.8-5.9x,
Huge 4.7-4.8x), 49 (full repair: 2.85-3.72x at H/G) and the notes of rows 9
and 37 are updated from those branches' dated 2026-11-09 sections, with
section 2, section 3 and the headline counts. The Huge/Giant count stays
at 38 of 52 (offset's Huge cells still miss); 44 of 52 rows now have a
Small median below 5x (collision left that list). Held back (section 2,
"Wave 11: branches not merged"): `gpu-w11/exactbool` (audit-mode gate
failure), `gpu-w11/hull` (no gain) and `gpu-w11/level-set` (wasm32
overflow). The integration added one fix: `HOST_PARALLEL_MIN` in
`gpu_repair.rs` is now native-only (it was an unused constant on wasm32,
the one new wasm warning). Combined gates on the merged tree all passed
(`results/2026-11-09-windows-w11-integration/`): the merged features'
suites natively (20 binaries, 240 passed, 19 ignored: collision, collision
far-local, mesh collision, collision competitor contract, offset, offset
exact, mesh query incl. forced fallback, mesh repair, repair diagnose,
point-to-plane registration, GPU Boolean, Boolean chain, exact surface,
surface, CPU and arranged Boolean) and with
`CRATER_GPU_LIMITS=webgpu-default` (10 binaries, 78 passed), the GPU
lib unit tests of offset, repair, collision, mesh query and surface (81
passed, both limit sets), the `*_dx12` FXC tests of the touched features
(collision, offset, mesh query, mesh repair, surface preview: 7 passed),
the CPU lib tests (577 passed, 54 ignored), `mesh_measure` in a debug
build (16 passed), a check of the five feature bench screens and both
wasm32 checks; after the warning fix the repair suites (native and
webgpu-default) and both wasm32 checks were re-run and pass. Pending:
the collision CPU and Trueform references are the 2026-11-07 matrix (not
re-measured with the fix), offset's Huge cells want a quiet-host
re-measure (wave-11 holds ran at 5-97% load), and every wave-11 hold
missed the 20% CPU gate except full repair's f4/f8/f9.

**Quiet-host re-measure (2026-11-09).** After the campaign agents had
finished, the cells measured at 60-100% host load were timed again on the
merged tree 9574ec6e, with a CPU-load gate (30-s mean below 15%) before
every GPU-lock hold. Rows 9 (exact Boolean Giant x10), 24 (oriented
bounds Huge, cpu-only with 12 calls), 25 (convex hull Small/Medium and
same-hold cpu-only lanes), 37 (point-to-plane ICP Huge x1/x10 and Giant
x1), 49 (full repair, every cell incl. Giant x10) and 50 (repair diagnose
Huge/Giant) are updated; see section 4 for the tables, gates and what is
still pending. Repair diagnose drops below 5x at Huge/Giant (4.5-4.8x
against the quiet CPU), and point-to-plane ICP now clears 5x at every
measured Huge/Giant cell, so the headline count stays at 38 of 52 with
those two rows swapped. Full repair comes out at 2.45-3.3x at Giant (wave
10: 3.5-4.0x) and below the re-run Trueform composite (0.43-0.65x at
Huge/Giant).

**Wave-12 integration update (2026-11-09).** Merged on top of 6141a9e9
(merge commits, no conflicts; `topology.rs` was touched by both exact
Boolean and offset and auto-merged into both helpers): `gpu-w11/exactbool`
(the held wave-11 branch: deferred GPU-preview certificate, certificate
beside the host bake, certified sliver-pose report, now recounting
degenerate triangles and summing the volume in triangle order so it equals
the full audit bit for bit; EXACT_BOOLEAN_DESIGN.md §20),
`gpu-w11/level-set` (the held wave-11 streaming last member with the
wasm32-safe `stream_plan` / `slice_bound`, plus shared readback chunks),
`gpu-w12/offset` (screen submitted behind the refit, report terms beside
the copies), `gpu-w12/collision` (exact host recentring of far-from-origin
meshes, the undecided pairs' exact test beside the certified sort,
same-hold cpu-only and Trueform references), `gpu-w12/full-repair` (new
additive `repair_mesh_flat` / `repair_flat` API with a flat provenance
report, GPU stitch remap), `gpu-w12/geodesic` (compact pipelined emit for
4,096-65,536 nodes) and `gpu-w12/plane-slice` (`scan_blocks` folded into
`scatter`, leaner host emit). Rows 8, 9, 14, 27, 29, 45 and 49, the
gpu-only rows of geodesic, plane slice and level set, section 2, section 3
and the headline counts are updated from those branches' dated wave-12
sections. The Huge/Giant count rises to 39 of 52 (offset now clears 5x at
Huge: x1 6.4x, x10 5.6x); full repair's flat API clears 5x and beats the
Trueform composite at Giant (5.45-5.99x, 1.36-1.64x) but not at Huge
(3.96-4.02x). Same-hold references lowered two rows: collision Small x1 is
4.8x against the CPU lane of the same hold (45 of 52 rows now have a Small
median below 5x), and no collision cell reaches 5x against the re-run
Trueform (H 2.1-3.4x, G 3.2-4.2x; wave 11 had divided by a slower
2026-11-07 run). Held back: `gpu-w12/icp` (section 2, "Wave 12: branches
not merged"): with it merged,
`gpu_point_to_plane_registration_dx12` crashes on WARP, the D3D12 software
adapter (the base does not), so row 37 keeps its earlier values. Combined gates on the merged
tree 45541048 (`results/2026-11-09-windows-w12-integration/`; a first run
on the tree with all eight branches is in `run1-with-icp/`): the merged
features' suites natively (32 binaries, 329 passed, 22 ignored: GPU and
CPU Boolean incl. exact surface and chains, level set, offset incl. exact,
collision incl. far-local and the competitor contract, mesh repair, repair
diagnose, the GPU registration suites (unchanged code), mesh registration,
registration modes, geodesic incl. exact, slice incl. golden and
multilevel contours) and with `CRATER_GPU_LIMITS=webgpu-default` (15
binaries, 93 passed); exact Boolean with
`CRATER_AUDIT_TOPOLOGY_CERTIFICATE=1` natively (`gpu_boolean` 32
passed, including
`surface_preview_geometry_equals_the_cpu_result_bit_for_bit`, the test
that held wave 11; `surface_boolean`, `boolean_chain` and
`arranged_boolean_chain` pass) and with webgpu-default (`gpu_boolean`,
`boolean_chain`: 36 passed). In audit mode `exact_surface_boolean`
`extreme_scales_and_offsets_are_exact` fails with the same report as the
base 6141a9e9 (a pre-existing `k = 0` summation-order difference, §20
"Pre-existing"; the branch's `gates/base-cpu-audit.log` shows the base
failing identically). The `*_dx12` FXC tests of every merged feature pass
(10 binaries, 12 passed: collision 2, geodesic incl. `pack_predecessors`,
level set, mesh repair incl. `remap_corners`, offset, repair diagnose,
registration, plane slice, surface preview 2, and
`gpu_point_to_plane_registration_dx12` on the 4090's D3D12 adapter; its
WARP half is the base code and was not re-run, see `gpu-w12/icp` in
section 2). The CPU lib tests pass (584 passed, 54 ignored),
`mesh_measure` in a debug build (16 passed), the GPU-feature lib unit
tests of the merged modules (95 passed, 3 ignored, natively and with
webgpu-default; among them the new
`sliver_certified_report_equals_the_full_audit_bit_for_bit`, both
level-set `stream_plan` tests, `early_screen_equals_the_late_screen`,
`radix_sort_equals_sort_unstable` and
`closed_contour_fast_path_matches_the_general_linking`), a check of every
`crater-bench` binary and both wasm32 checks (no new warnings: 24
each, as in wave 11).

Every figure below is copied from the specifically cited historical doc
section; values marked `c` are ratios computed here
from that section's raw milliseconds. "not measured" means the cited doc has
no number for that cell.

**Goal tracked.** The GPU lane is at least 5x the CPU fallback, and the
feature beats its competitor (Trueform if Trueform has the feature, else
MeshLib, else Manifold), on Small/Medium/Huge/Giant, x1 and x10, one-hit,
p95 and p99, in the gpu-only, gpu-cpu and cpu-only lanes.

**Host.** RTX 4090 on a PCIe Gen1 x16 link (about 3.3 GB/s readback), Vulkan,
a host shared with other agents. Many single p99 cells below 5x are noted by
the docs as host-load spikes.

## How to read the table

- **Historical scored lane.** Use the lane explicitly named in each row;
  this is not a uniform host-output table. Rows include **gpu-cpu** (result
  emitted to host memory inside the clock), reuse/stream variants and
  **gpu-only**. Boolean is scored on gpu-only, and uniform smoothing uses
  gpu-only against CPU+upload. The separate resident table also contains
  explicitly labelled preparation/classification diagnostics, which are not
  completed-output speedups. Count a host-output win only from a complete
  gpu-cpu result timed against the same CPU operation.
- **Cell format.** `median / p99` as CPU time divided by GPU time. A cell with
  one number has no p99 ratio in the source.
- **Marks** apply to the median: ✓ is at least 5x, ~ is 2-5x, ✗ is below 2x.
- **One-hit and p95** are not tabulated. The docs give them per cell in ms.
  One-hit is usually worse on the GPU lanes, because of first-use pipeline
  compilation and idle clocks.
- **Exactness classes.**
  - *bit-identical*: equals the CPU result bit for bit.
  - *exact decisions*: every discrete decision (topology, sign, hit, label,
    pair) equals the CPU's exact predicate result. Any float payload may
    still differ within a tolerance.
  - *tolerance*: compared with the CPU within a stated tolerance.
  - *graph approximation*: bit-identical to a declared graph shortest-path
    problem, but only an upper bound on continuous surface geodesic distance.
    CPU/GPU equality within that graph contract does not make it exact surface
    geometry. Competitor contract equivalence is a separate requirement.

### Contract eligibility audit (wave 13; source review only)

| Rows / operation | What the existing evidence measures | Eligibility and provenance |
|---|---|---|
| 14, graph geodesic | Complete edge/Steiner graph fields, bit-identical to the CPU graph solve; an upper bound on surface distance | Included in the historical 39. Exclude from an exact **surface-geometry/geodesic** aggregate; retain explicitly labelled graph performance. `GeodesicMode::Exact` is CPU-only. [GPU_GEODESIC_SCREEN.md, opening contract](GPU_GEODESIC_SCREEN.md). |
| 27, plane slice | gc includes complete host `SliceResult`; go retains active-list/count/topology preparation. Host finish computes f64 positions and links polylines | The gc-vs-CPU row remains eligible for its own complete host-output operation. The resident preparation ratios do not establish complete drawable-contour performance or a full-slice competitor lead. Historical competitor outputs are lighter than `SliceResult`, so even host timings are task comparisons, not identical output contracts. [GPU_PLANE_SLICE_SCREEN.md, opening topology and Lanes](GPU_PLANE_SLICE_SCREEN.md). |
| 45, exact offset embedding check | Complete CPU-materialized mesh/report from the hybrid path, compared with its matching CPU fallback | Keep the documented own-CPU contract. No resident full-output lane. MeshLib pseudonormal `offsetVerts` lacks the same normals/certificate contract, so no exact-contract competitor ratio. [GPU_OFFSET_EMBEDDING_SCREEN.md](GPU_OFFSET_EMBEDDING_SCREEN.md) and the pinned interim coverage source below. |
| 37-39, ICP variants | Each row retains its named solver/policy and tolerance-based transform check | MeshLib native point-to-plane ICP has different normals, correspondence/outlier and convergence policies. Its timing cannot establish an exact-contract ratio against these rows; this does not retrospectively replace the older named Trueform comparisons. Transform tolerance is not bit-identical geometry. Pinned interim coverage source below. |
| 51, simplification | Complete greedy QEM output in the host lane; resident seeds contain quadrics/priorities, not a simplified mesh | No resident full-mesh claim. MeshLib ShortestEdgeFirst differs from Crater deterministic greedy QEM and its report/provenance, so no exact-contract competitor ratio. [GPU_SIMPLIFY_SCREEN.md, What runs where / API](GPU_SIMPLIFY_SCREEN.md) and pinned interim coverage source below. |
| 47 / 49, lean / full repair | Distinct operations. The resident lean-repair measurements belong to row 47; full repair row 49 is gc-only | Never substitute full-repair timings for the valid lean resident lane. Full-repair Trueform composite timings are explicitly non-equivalent (no stitch/fill/report), not an exact-contract win. [GPU_REPAIR_SCREEN.md](GPU_REPAIR_SCREEN.md). |

MeshLib contract source: the committed **interim**, not final-approved,
[`MESHLIB_3_2_COVERAGE_W13.md` at c56aa63be9cc88bd7ed2940523564d8599a44dfe](https://github.com/UverseEngine/roche/blob/c56aa63be9cc88bd7ed2940523564d8599a44dfe/benchmarks/MESHLIB_3_2_COVERAGE_W13.md),
"Scope and contract boundaries". This audit imports no campaign timing or
success claim; its contract exclusions remain constraints on any final report.
The already merged [MeshLib 3.2 comparison](MESHLIB_3_2_COMPARISON.md) supersedes
older competitor timings only for the operations/cells it actually measured.

A current aggregate must separately name: the mathematical and exactness
contract; the complete timed output and destination; the matching CPU baseline;
which size/copy cells are required; and whether competitor output/policy is
equivalent. A missing cell is unmeasured, not a win. A preparation-only result
cannot enter a complete-output count. An ineligible competitor ratio does not
invalidate an otherwise matching Crater GPU-to-CPU comparison. No current
exact/complete-output denominator is inferred from the historical 52 rows.

## 1. Historical scorecard (named lane vs recorded CPU baseline)

Abbreviations: TF Trueform, ML MeshLib, MF Manifold. gc = gpu-cpu,
go = gpu-only. S/M/H/G = Small/Medium/Huge/Giant.

| # | Feature | Competitor | Best GPU lane | S x1 | S x10 | M x1 | M x10 | H x1 | H x10 | G x1 | G x10 | x vs competitor (gc median unless noted) | Exactness | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Closest point (4,096 queries/member) | TF | go (gc within 0.01-0.05 ms at x1) | 2.1 / 2.4 ~ | 5.5 / 5.1 ✓ | 4.0 / 3.8 ~ | 7.9 / 6.5 ✓ | 10.7 / 6.9 ✓ | 15.2 / 17.0 ✓ | 19.6 / 27.0 ✓ | 24.4 / 28.4 ✓ | S 3.1 ~ / 7.5 ✓; M 6.6 ✓ / 13.2 ✓; H 14.8 ✓ / 24.3 ✓; G 22.9 ✓ / 35.9 ✓ | tolerance (distances and hit/miss checked against CPU on every lane's last call) | GPU_QUERY_FINAL_MATRIX.md, "Three-lane matrix vs Trueform (2026-11-07)" |
| 2 | First-hit raycast (4,096 rays) | TF | go | 1.0 / 1.0 ✗ | 3.8 / 4.2 ~ | 1.4 / 0.0 ✗ | 4.2 / 3.2 ~ | 1.5 / 2.0 ✗ | 4.6 / 5.2 ~ | 1.9 / 1.7 ✗ | 5.9 / 6.2 ✓ | S 1.1 ✗ / 3.9 ~; M 1.5 ✗ / 5.6 ✓; H 1.8 ✗ / 9.0 ✓; G 1.9 ✗ / 11.5 ✓ | exact decisions for hit/miss (watertight projected-edge test, 0 misses on edge/vertex rays); distance within tolerance | same, plus "Watertight first-hit rays: cost (2026-11-07)" |
| 3 | Signed distance (NonZero) | TF | go | 2.4 / 3.0 ~ | 6.2 / 6.3 ✓ | 4.8 / 0.2 ~ | 8.8 / 12.9 ✓ | 10.6 / 4.0 ✓ | 15.9 / 8.0 ✓ | 20.5 / 23.8 ✓ | 36.5 / 28.6 ✓ | S 3.8 ~ / 9.2 ✓; M 7.5 ✓ / 14.6 ✓; H 16.0 ✓ / 27.0 ✓; G 25.0 ✓ / 43.1 ✓ | tolerance on magnitude; signs checked | GPU_QUERY_FINAL_MATRIX.md, "Three-lane matrix vs Trueform (2026-11-07)" |
| 4 | Signed distance (EvenOdd) | TF | go | 3.0 / 3.2 ~ | 6.2 / 3.5 ✓ | 5.0 / 0.2 ✓ | 9.0 / 9.5 ✓ | 12.9 / 11.3 ✓ | 18.5 / 21.3 ✓ | 24.1 / 27.4 ✓ | 34.3 / 43.1 ✓ | S 3.9 ~ / 7.8 ✓; M 7.1 ✓ / 13.7 ✓; H 17.1 ✓ / 29.1 ✓; G 25.6 ✓ / 38.8 ✓ | exact decisions (signs exact since 2026-11-07); **these timings predate the exact sign**, and the re-measure is in GPU_EXACT_CONTAINMENT.md (not reviewed here) | same |
| 5 | Point-cloud nearest projection | TF | go | 1.9 / 1.8 ✗ | 7.5 / 7.6 ✓ | 2.3 / 1.8 ~ | 6.6 / 4.5 ✓ | 4.8 / 3.1 ~ | 7.1 / 4.7 ✓ | 8.3 / 9.3 ✓ | 7.5 / 7.8 ✓ | S 1.8 ✗ / 6.5 ✓; M 4.1 ~ / 11.3 ✓; H 8.0 ✓ / 13.8 ✓; G 16.9 ✓ / 18.6 ✓ | tolerance (distances checked against CPU) | same |
| 6 | Refit + closest (moving mesh) | TF | gc (go within noise) | 3.5 / 2.8 ~ | 6.1 / 6.4 ✓ | 19.5 / 18.3 ✓ | 27.9 / 22.4 ✓ | 11.1 / 3.7 ✓ | 16.1 / 15.6 ✓ | 12.6 / 8.8 ✓ | 16.5 / 17.3 ✓ | S 2.7 ~ / 4.7 ~; M 7.5 ✓ / 8.3 ✓; H 7.1 ✓ / 9.8 ✓; G 8.5 ✓ / 9.5 ✓ | tolerance (checked against a fresh CPU query) | GPU_QUERY_FINAL_MATRIX.md, "Moving mesh (refit, inventory row 2)" |
| 7 | Refit + first-hit ray | TF | gc | 2.4 / 1.5 ~ | 4.3 / 1.3 ~ | 19.7 / 3.5 ✓ | 26.7 / 22.1 ✓ | 10.1 / 6.3 ✓ | 13.0 / 12.5 ✓ | 8.5 / 9.3 ✓ | 15.8 / 16.5 ✓ | S 1.6 ✗ / 2.8 ~; M 4.8 ~ / 4.6 ~; H 6.7 ✓ / 5.9 ✓; G 5.2 ✓ / 7.3 ✓ | tolerance | same |
| 8 | Collision pairs | TF (0.7.0; returns slightly more pairs) | gc (go is n/a: the undecided pairs get the exact f64 test on the CPU) | 4.8 / 2.9 ~ (wave 12, same-hold CPU; wave 11 6.3 vs the 2026-11-07 CPU) | 7.7 / 5.6 ✓ (wave 12) | 68.9 / 44.2 ✓ (wave 12) | 94.0 / 68.8 ✓ (wave 12) | 203.6 / 110.7 ✓ (wave 12) | 290.2 / 243.4 ✓ (wave 12) | 378.8 / 283.9 ✓ (wave 12) | 472.6 / 429.0 ✓ (wave 12; p99 = max) | **Wave 12, Trueform 0.7.0 re-run in the same holds**, gc med / p99: S 0.5 ✗ / 0.3 ✗; S x10 0.7 ✗ / 0.5 ✗; M 1.5 ✗ / 1.4 ✗; M x10 1.9 ✗ / 1.6 ✗; H 2.1 ~ / 1.2 ✗; H x10 3.4 ~ / 3.5 ~; G 3.2 ~ / 4.8 ~; G x10 4.2 ~ / 3.9 ~. The wave-11 ratios (S 0.9 to G x10 11.7) divided by the slower 2026-11-07 Trueform run; the base 6141a9e9 against the same-hold Trueform is 0.49-3.71x | exact decisions (pairs identical to CPU, set and order). Wave 11 bounds every f32 operation of the kernel by the coordinate magnitudes it sees; wave 12 recentres far-from-origin meshes exactly (power-of-two-snapped f32 shift, rounding residual measured by two-sum and added to the bounds; near-origin fixtures keep their source vertices bit for bit) and keeps the exact CPU path beyond 2^40. 288-case magnitude sweep (Vulkan and D3D12), the wave-10 review probe and 40 new far-data cases (1e4-4e15) equal the CPU | GPU_COLLISION_PAIRS_SCREEN.md, "2026-11-09 (wave 12): exact host recentring, concurrent host narrow phase, same-hold references" (`gpu-w12/collision`; cpu-only, Trueform and both GPU binaries in the same lock hold per cell, 53-70% host load; w12 is its worst round, 500 samples except H x10 (200) and G x10 (40, p99 = max); ratios median/median, p95/p95, p99/p99). Kept: certified and undecided keys split, exact test of the undecided pairs in parallel from 64 pairs beside the certified sort, merge; radix sort; direct mapped read. Same-hold vs base: H x10 1.19x, G x1 / G x10 1.12x, H x1 and S/M within noise. Far data (1e4 local coordinates): Huge 59.1 -> 0.58 ms (101x; 216x the CPU), Medium 7.7x, Small 2.4x faster. Earlier: "2026-11-09 (wave 11): f32 error bounds for large local coordinates", "Matrix" (2026-11-07) |
| 9 | **Exact Boolean** (Difference, moving cutter) | TF | cpu-only for S/M; go for H/G. Scored: **go vs cpu-only** | 0.64 / 0.78 ✗ (wave 12) | 0.62 / 0.70 ✗ (wave 12, p99 = max) | 1.12 / 1.31 ✗ (wave 12) | 1.13 / 1.20 ✗ (wave 12, p99 = max) | 1.20 / 1.46 ✗ (wave 12) | 1.41 / 1.06 ✗ (wave 12, p99 = max) | 1.58 / 1.67 ✗ (wave 12) | 1.46 / 1.78 ✗ (wave 12, p99 = max; gc 1.01 / 0.94) | **Wave 12 (§20), medians; competitor medians are the §15/§18 references, not re-run:** Trueform/go S 2.3 ~, S x10 2.6 ~, M 6.6 ✓, M x10 8.0 ✓, H 6.1 ✓, H x10 5.7 ✓, G 7.1 ✓, G x10 7.5 ✓. Trueform/gc S 2.2, S x10 2.6, M 5.4, M x10 7.2, H 4.8, H x10 4.4, G 4.3, G x10 5.2. MeshLib/go S 1.3, S x10 1.4, M 4.1, M x10 3.0, H 10.6, H x10 9.4, G 20.6, G x10 14.0. gc vs cpu-only: S 0.59, S x10 0.62, M 0.91, M x10 1.01, H 0.95, H x10 1.09, G 0.94, G x10 1.01. **MeshLib 3.2.0.29 (wave 14 resume, 2026-11-15; Crater `origin/dev` 06097e14, same holds, fixed-cutter fixtures, MeshLib median / lane median, range over Difference, Union and Intersection; replaces the older MeshLib/go figures for these cells):** go S 0.45-0.48 ✗, S x10 0.44-0.48 ✗, M 0.88-1.03 ✗, M x10 1.04-1.14 ✗, H 2.71-3.13 ~, H x10 2.62-2.79 ~, G 5.54-6.73 ✓, G x10 4.81-6.95 (straddles 5x); gc S 0.41-0.45 ✗, S x10 0.41-0.45 ✗, M 0.72-0.97 ✗, M x10 0.88-0.94 ✗, H 2.04-2.22 ~, H x10 2.25-2.28 ~, G 3.66-4.83 ~, G x10 3.02-4.60 ~; cpu-only S 0.66-0.71 ✗, S x10 0.65-0.73 ✗, M 0.95-1.08 ✗, M x10 1.03-1.07 ✗, H 2.10-2.37 ~, H x10 2.09-2.19 ~, G 3.78-4.57 ~, G x10 2.99-4.44 ~. MeshLib is ahead in every Small lane-cell and in 10 Medium lane-cells (28 of 72 in all; section 2). A Small/Medium speed-up is under review on `gpu-w14r/exactbool` and is **not included** | exact decisions (exact predicates). Wave 12: a sliver-certified (`k > 0`) report recounts the degenerate triangles and sums the volume in triangle order, so it equals the full audit bit for bit (it skips only the certified edge matching); per-pose hashes, audits, triangle counts and every reported volume equal the base 6141a9e9 in all 24 cells; the wave-11 audit-mode gate failure is fixed (`gpu_boolean` passes with `CRATER_AUDIT_TOPOLOGY_CERTIFICATE=1`, native and webgpu-default) | EXACT_BOOLEAN_DESIGN.md §20 "Sliver-certified reports equal the full audit; wave 11 passes the audit gate" (`gpu-w11/exactbool`, the held wave-11 branch with its three steps a10a8ff8, ea7c2b53, 84edf064 plus the fix 616a813e: deferred GPU-preview certificate, certificate beside the host bake, certified report for sliver poses). Same-hold interleaved A/B against 6141a9e9 in four holds at 51-73% load; x1 cells 500 samples per binary (real p99), x10 cells 50-60 (p99 = max). 46 of 48 round pairs faster after; gpu-only median after/before 0.82-0.93, Giant x1 host-lane p95 halved (sliver poses: about 50 -> 22 ms). Earlier: §15 "Timing" (wave 8), section 4 (quiet G x10). Wave 11 (`gpu-w11/hero`, §19): the site hero's GPU lane (payload plan on a worker, GPU assembly); its payload encoder now reads the deferred certificate and encodes a `k > 0` plan as uncertified (dd57aad2). MeshLib 3.2.0.29: MESHLIB_3_2_COMPARISON.md, "Exact Boolean: Crater against MeshLib 3.2.0.29 (wave 14 resume)" (`measure/w14r-meshlib-3.2`; measurement only, no library change; 13 holds at 11-39% host load, all engines of a cell interleaved in one hold; x1 500 samples per lane, 250 for MeshLib at Giant; x10 20-100). The scored go-vs-cpu-only cells of this row are unchanged |
| 10 | Edge-face adjacency | TF | go; host output: gc-reuse | 0.3 ✗ | 1.6 ✗ | 2.7 ~ | 3.2 ~ | 6.1 ✓ (reuse; plain gc 4.4) | 6.3 ✓ (reuse; plain 3.8) | 7.2 ✓ (reuse; plain 5.8) | 6.7 ✓ (reuse; plain 5.7) | plain gc: S 3.5 ~ / 1.9 ✗; M 13.8 ✓ / 3.6 ~; H 28.4 ✓ / 3.9 ~; G 41.1 ✓ / 7.0 ✓. Reuse: H 39 / 6.5, G 50 / 8.2 ✓ | bit-identical (all 16 processes matched the CPU; reuse decode is bit-identical to download) | GPU_TOPOLOGY_TRUEFORM_RESIDENT_COMPARISON.md, "Three lanes (2026-11-07)" › "Adjacency" and "Follow-up: decode into reused outputs" |
| 11 | Connected components | TF (x1 only) | go; host output: stream-reuse | 0.1 ✗ | 0.6 ✗ | 2.4 ~ | 5.9 ✓ | 6.9 ✓ (reuse; plain 4.3) | 6.1 ✓ (reuse; plain 4.4) | 7.2 ✓ (stream-reuse 13.2) | 7.7 ✓ (stream-reuse 12.9) | x1 only: S 0.2 ✗; M 4.5 ~; H not measured; G 7.2 ✓; x10 not measured | bit-identical labels and sizes | GPU_COMPONENTS_SCREEN.md, "Three lanes (2026-11-07)" and the reuse follow-up |
| 12 | Two-hop (k-ring) neighborhoods | TF | go | 0.2 ✗ | 1.1 ✗ | 1.0 ✗ | 1.3 ✗ | 1.3 ✗ | 1.4 ✗ | 1.3 ✗ | 1.3 ✗ | S 1.0 ✗ / 0.7 ✗; M 1.3 ✗ / 0.7 ✗; H 2.2 ~ / 1.5 ✗; G 3.2 ~ / 2.0 ~ (go: 1.1-47.2) | bit-identical (checked against CPU; reuse = download) | GPU_TOPOLOGY_TRUEFORM_RESIDENT_COMPARISON.md, "Within-two-hop neighborhoods" (2026-11-07) |
| 13 | Euclidean radius neighborhoods | TF | go | 1.0 ✗ | 1.0 ✗ | 14.7 / 12.6 ✓ | 13.6 / 13.6 ✓ | 142 / 98.9 ✓ | 137 / 149.9 ✓ | 515 / 475.9 ✓ | not measured vs CPU (CPU call > 5 min); vs TF gc reused 10.2 ✓, owned 8.8 ✓ (wave 8) | S 1.2 ✗ / 1.1 ✗; M 1.1 ✗ / 1.0 ✗; H 5.8 ✓ / 5.3 ✓; G 8.9 ✓ / 9.4 ✓. Wave 8, gc reused output (loaded holds): M x1 1.4 ✗ (v2), M x10 1.3 ✗, H x10 6.3 ✓, G x10 10.2 ✓. go vs TF: M 2.5 ~, M x10 2.2 ~, H 12.5 ✓, H x10 12.7 ✓, G 18.9 ✓, G x10 22.3 ✓ | bit-identical (assert_eq of the whole result; exact f64 finish) | GPU_EUCLIDEAN_NEIGHBORHOOD_TRUEFORM_COMPARISON.md, "Three lanes (2026-11-07)" and "2026-11-08 (wave 8)" (`gpu-w8/neighborhood`: cooperative long-row fill, go -5 to -10% at H/G; boundary-pair readback, M go 0.792 -> 0.745 ms). The H/G CPU times are from 2026-10-10, and the p99 values are gpu-ids p99 from "Against the CPU fallback" (2026-10-10). The wave-8 lane-2 cells ran at 85-100% CPU load and are slower than the w6 quiet hold for base and change alike; the doc keeps the w6 quiet table as the lane-2 reference |
| 14 | Graph geodesic (edge/Steiner; approximate surface distance) | ML (TF has none) | gc stream (pipelined lane 2; compact emit for 4,096-65,536 nodes since wave 12) | 0.1 / 0.1 ✗ (wave 12) | 0.5 / 0.6 ✗ (wave 12, compact emit) | 2.5 / 2.2 ~ (wave 12: 0.466 -> 0.422 ms) | 21.5 / 15.4 ✓ (wave 12) | 12.9 / 14.0 ✓ (wave 12) | 21.9 / 20.9 ✓ (wave 12, base binary; same path) | 19.8 / 23.9 ✓ (wave 12) | 39.5 / 40.5 ✓ (a8c519f CPU) | Wave 12, stream vs ML (a8c519f ML run), med / p99: S 0.3 ✗ / 0.3 ✗; S x10 2.1 ~ / 3.8 ~; M 12.5 ✓ / 15.2 ✓; M x10 44.6 ✓ / 31.5 ✓; H 41.8 ✓ / 58.3 ✓; H x10 78.9 ✓ / 72.4 ✓; G 122.9 ✓ / 123.9 ✓; G x10 147.7 ✓ / 161.8 ✓ | bit-identical to the CPU graph field (every drained stream call checked). The compact emit reads back only the predecessor tree and the host rebuilds distances and sources with the same binary64 identities the GPU `finish` verified; an inconsistent tree falls back to the CPU field (`host_rebuild_fallbacks() == 0` in every test, both emit formats). This is a graph upper bound; exact polyhedral mode is CPU-only | GPU_GEODESIC_SCREEN.md, "2026-11-09 (wave 12): compact pipelined emit" › "Matrix after wave 12" (`gpu-w12/geodesic`; cpu-only from the same hold, 48-77% host load before the holds; p99 is the max below 100 samples at H/G; H x10 shows the base binary's row because its path is unchanged). Medium x1 lane 2 0.466 -> 0.422 ms (-9.5%, two same-hold rounds); still short of 5x (needs 0.23-0.32 ms). Earlier: "2026-11-08 (wave 10): pipelined lane 2" |
| 15 | Distance map, Unsigned (64³ grid) | TF (composed) | gc (within ~1.5 ms of go) | 18.8 / 17.5 ✓ | 20.7 / 20.9 ✓ | 34.3 / 34.6 ✓ | 35.2 / 40.2 ✓ | 47.9 / 22.1 ✓ | 49.7 / 47.0 ✓ | 68.4 / 78.8 ✓ | 83.0 / 88.0 ✓ | 9.7-27.2 ✓ in every cell (ML: 6.3-33 ✓, download lane, 2026-10-10) | tolerance (1e-5 x diagonal, f32) | GPU_DISTANCE_MAP_SCREEN.md, "Three lanes (2026-11-07)"; GPU_DISTANCE_MAP_MESHLIB_COMPARISON.md, "Results" |
| 16 | Distance map, OrientedSheet | TF (composed) | gc | 18.0 / 19.8 ✓ | 17.8 / 18.3 ✓ | 33.0 / 31.3 ✓ | 31.3 / 11.9 ✓ | 46.6 / 44.5 ✓ | 54.2 / 36.2 ✓ | 77.0 / 86.2 ✓ | 82.8 / 90.2 ✓ | 17.6-40.8 ✓ in every cell | tolerance on magnitude; EvenOdd/NonZero signs exact | same |
| 17 | Segmentation, unseeded | ML (crease + components; region count only) | gc stream | 1.6 / 2.3 ✗ | 7.0 / 5.7 ✓ | 72.5 / 52.5 ✓ | 176 / 120 ✓ | 211 / 26.3 ✓ | 208 / 167 ✓ | 317 / 274 ✓ | 253 / 235 ✓ | S 0.4 ✗ / 1.1 ✗; M 3.1 ~ / 8.4 ✓; H 12.3 ✓ / 10.2 ✓; G 16.0 ✓ / 12.8 ✓ | exact decisions (partition reproduced exactly; uncertain edges decided by the CPU's f64 code) | GPU_SEGMENTATION_SCREEN.md, "Matrix" (2026-11-07) and "5x verdict" |
| 18 | Segmentation, seeded | none | gc | 1.1 / 0.8 ✗ (wave 10; stream 2.1 / 1.6, sustained 2.0) | 2.0 / 2.9 ~ (wave 10; stream 3.0 / 4.3, sustained 3.0) | 16.5 / 12.6 ✓ | 18.8 / 17.0 ✓ | 57.0 / 56.3 ✓ | 60.5 / 45.0 ✓ | 101 / 74.8 ✓ | 106 / 102 ✓ | no competitor | exact decisions (partition bit-identical to `segment_mesh_from_seeds`) | same (2026-11-07) for M/H/G; Small from "2026-11-08 (wave 10): seeded BFS of small meshes in one workgroup" (`gpu-w10/segmentation`, 500 samples per lane, so p99 is a true p99; the GPU rows take the worse round). Medium measured at parity (unchanged path); H/G not re-run (unchanged path) |
| 19 | Surface area + signed volume | TF | gc stream | 0.0 / 0.0 ✗ | 0.3 / 0.2 ✗ | 0.2 / 0.2 ✗ | 1.6 / 1.5 ✗ | 0.5 / 1.2 ✗ | 2.4 / 3.9 ~ | 1.6 / 3.0 ✗ | 3.0 / 3.7 ~ | S 0.06 ✗ / 0.49 ✗; M 0.44 ✗ / 3.55 ~; H 3.60 ~ / 15.3 ✓; G 12.9 ✓ / 26.3 ✓ (stream: 0.22-27.9) | bit-identical to `reference_measurement` (except the `huge-tiny` subnormal allowance) | GPU_MEASUREMENT_SCREEN.md, "Deterministic exact measurement and 5x campaign (2026-11-08)". Cells are shuffle 0 vs the f32 CPU. Shuffle 1 (general order) gc: H x10 8.1 / 7.5, G x1 9.6 / 5.9, G x10 12.1 / 12.8. vs cpu-f64 (same precision class): M x10 8.4, H x10 10.7, G x1 8.7, G x10 18.7 |
| 20 | Interior angle defect | ML (ratio not in the newest section: not measured) | gc | 0.3 / 0.2 ✗ | 0.3 / 0.1 ✗ | 6.1 / 5.6 ✓ | 6.1 / 3.3 ✓ | 16.6 / 13.1 ✓ | 18.0 / 21.4 ✓ | 22.9 / 26.3 ✓ | 23.3 / 24.2 ✓ | not measured (newest section) | tolerance (1e-6 + 5e-8 per corner vs f64) | GPU_ANGLE_DEFECT_SCREEN.md, "Matrix 2026-11-07: three lanes, after precise_atan2" |
| 21 | Curvature analysis (full) | none | gc | 0.2 / 0.2 ✗ | 0.6 / 0.7 ✗ | 6.6 / 5.4 ✓ | 5.7 / 4.8 ✓ | 12.0 / 11.4 ✓ | 10.7 / 10.5 ✓ | 14.6 / 14.3 ✓ | 15.8 / 14.6 ✓ | no competitor | tolerance (1e-5 relative; validity fields equal) | GPU_CURVATURE_ANALYSIS_SCREEN.md, "Matrix 2026-11-07: three lanes, after the D3D12 fixes" |
| 22 | Crease edges (30°) | ML (TF has none) | gc (stream-reuse for dense output) | 0.6 ✗ | 2.4 ~ | 18.5 ✓ | 70.5 ✓ | 428 ✓ | 534 ✓ | 717 ✓ | 864 ✓ | not measured vs GPU. ML took 1.8-4.0x the CPU fallback on cube fixtures (2026-09-23). Dense 0.25°: 0.5-31.1 | exact decisions (equals `extract_crease_edges`) | GPU_CREASE_EDGES_SCREEN.md, "Update 2026-11-07: exactly the CPU's crease list" |
| 23 | Orientation | TF | gc | 0.5 / 0.5 ✗ | 0.8 / 0.8 ✗ | 11.2 / 5.0 ✓ | 13.7 / 15.0 ✓ | 13.4 / 13.3 ✓ | 38.2 / 32.3 ✓ | 32.5 / 30.9 ✓ | 38.5 / 28.1 ✓ | S 1.3 ✗ / 1.7 ✗; M 15.6 ✓ / 19.4 ✓; H 13.7 ✓ / 26.7 ✓; G 20.3 ✓ / not measured | exact decisions (flips and regions equal `orient_mesh`) | GPU_ORIENTATION_SCREEN.md, "Results" (2026-11-07) |
| 24 | Oriented bounds (hull-facet frame) | none (TF/ML have only PCA boxes) | gc (go n/a by contract) | 1.7 / 1.16c ✗ (CPU path) | 1.5 / 0.53c ✗ (CPU path) | 44.8 / 34.7c ✓ | 34.8 / 21.9c ✓ | 12,160 / 8,660 ✓ (quiet 2026-11-09; CPU 12 calls; wave 9 1,457 / 59) | 11,630 / 9,650 ✓ (quiet; CPU = 10 x the x1 call; wave 9 1,686 / 619) | 77,000 / 3,770 ✓ (wave 9; quiet gc 1.54 ms, quiet CPU pending) | 15,000 / 5,350 ✓ (wave 9; CPU = 10 x the x1 call) | no competitor | exact (certified; box equals the CPU's bit for bit, checked across processes through the `Debug` text) | GPU_ORIENTED_BOUNDS_SCREEN.md, "Three-lane re-measure of the exact path (2026-11-07)" (S/M) and "Huge and Giant in three lanes (2026-11-08, wave 9)" (`gpu-w9/oriented-bounds`, no library change). H/G: the CPU lane ran at 82-100% load (about 3x slower than 2026-10-10) with 3 (Huge) or 1 (Giant) samples, so its p95/p99 are the max; the x10 CPU cells are 10 x the x1 values; Huge x1/x10: quiet re-measure of 2026-11-09 (section 4: cpu-only one-hit plus 12 calls, 7.26 s median; gpu-cpu 0.597 ms, p99 0.855 ms over 500 samples). The slower of the two GPU lane orders is used; x10 GPU p99 is the second-largest of 150/120 samples. Cold one-hit: H 22x, G 428x. Under load the exact f64 finish (2 frames over all points, 16 Rayon threads) sets the GPU-lane tails |
| 25 | Convex hull 3D | ML | gc asset (go n/a) | 0.97 / 0.90c ✗ (quiet; CPU path) | 0.98 / 1.47c ✗ (quiet; CPU path) | 1.01 / 0.89c ✗ (quiet; CPU path) | 0.99 / 1.09c ✗ (quiet; CPU path) | 1.25 / 1.33c ✗ (quiet, same hold; gpu-full 1.30) | 1.51 / 1.60c ✗ (quiet, same hold; gpu-full 1.34) | 3.85 / 2.85c ~ (quiet, same hold; gpu-full 2.82) | 2.28 ~ (base 2.16; loaded wave 8, not re-run) | Quiet 2026-11-09 (section 4), gc asset vs MeshLib (2026-11-07 ML run): S 2.0, M 1.0, H 2.0, H x10 2.5, G 7.6 ✓ (6.5-6.9 vs the paired ML holds). Wave 8 gc asset: H 2.40 ~ / 1.90 ✗; G 5.20 ✓ / 4.11 ~ (2026-11-07 quiet matrix: H 2.58 / 2.24, G 6.25 / 6.70). **Wave 14 resume (2026-11-15), gc lanes vs MeshLib 3.2.0.3 in the same loaded holds (hull doc):** S 1.45 (x10 1.1-1.2), **M 0.71 ✗, M x10 0.68-0.72 ✗ (MeshLib ahead; every lane is the CPU hull there)**, H and H x10 1.4-1.6, G 4.1-5.2, G x10 3.6-4.4. **vs MeshLib 3.2.0.29 (MESHLIB_3_2_COMPARISON.md, dev 06097e14), gc upload / gc asset:** S 1.20 / 1.42, S x10 1.25 / 1.31, **M 0.69 / 0.71 ✗, M x10 0.81 / 0.83 ✗**, H 1.80 / 2.06, H x10 1.45 / 1.63, G 3.84 / 4.54, G x10 4.45 / 4.89; cpu-only (`cpu-geometry`) ahead in every cell, 1.04-2.04 | exact decisions (equals `convex_hull_3d`; the A/B asserts equal cell polygons from both queues) | GPU_CONVEX_HULL_SCREEN.md, "2026-11-08: depth-first survivor cell hulls" (`gpu-w7/hull`; Giant x1 gpu-full 49.8 -> 43.1 ms). S/M and H/G x1, H x10 cells: quiet re-measure 2026-11-09 (section 4), every lane and cpu-full in the same hold, both lane orders pooled (S/M p99 from 200-1,000 samples; S/M GPU lanes take the CPU path below 65,536 points, as designed). Giant x10 is still the wave-8 loaded value (depth-first arm divided by the 2026-11-07 quiet cpu-full median). Wave 9 merge of `gpu-w8/hull`: hull lanes unchanged; CPU Akl-Toussaint filter at Medium rejected (3.3 -> 4.5 ms), depth-first queue on raw clouds rejected (4.9 -> 6.1 ms), and the flip-flop reference does not converge at Medium, so the GPU flip rounds are not started (GPU_CONVEX_HULL_SCREEN.md, "2026-11-08 (wave 8)"; GPU_EXACT_HULL_KERNEL_DESIGN.md §7). **Wave 14 resume (`gpu-w14r/hull` 79a1f604; docs and raw results only: measured, not merged):** tight direction cells (1.80 -> 1.33 cell memberships per survivor at Giant) were 1.38 ms per call faster at Giant x1 in the pooled paired estimate (about 4%, 552 pairs) against the cap-cell arm of the same binary, unchanged at Huge, and never measured against `origin/dev` (the branch's cap path runs 24 fine tiles where dev runs 16); the code was withdrawn. 5x against `cpu-full` is still missed at every size, and the design note finds no listed design that reaches it at Giant (GPU_CONVEX_HULL_SCREEN.md, "2026-11-15 (wave 14 resume): tight direction cells"; GPU_EXACT_HULL_KERNEL_DESIGN_V2.md). The timing cells of this row are unchanged |
| 26 | Sampled fidelity (Chamfer) | TF (composed neighbor_search) | gc = go (32 B result) | 3.6 / 3.5 ~ | 19.7 / 16.9 ✓ | 51.4 / 41.7 ✓ | 102 / 107.4 ✓ | 119 / 122.7 ✓ | ~125 ✓ | ~107 ✓ | ~108 ✓ | S 8.6 ✓ / 46.9 ✓; M 19.6 ✓ / 60.2 ✓; H 36.4 ✓ / 36.7 ✓; G 29.2 ✓ / 23.7 ✓ | tolerance (2e-5 relative) | GPU_FIDELITY_SCREEN.md, "Three-lane matrix (2026-11-07)". H x10, G x1 and G x10 use 2026-10-21 CPU medians |
| 27 | Plane slice | TF (ML also) | gc: complete host SliceResult; go: preparation only | 0.1 / 0.1 ✗ (wave 12) | 0.2 ✗ (wave 12 gc; go 0.3) | 0.7 / 0.3c ✗ (wave 12 gc; go 1.3) | 1.6 ✗ (wave 12 gc; go 3.2) | 8.8 / 7.1c ✓ (wave 12 gc; go 10.8) | 14.5 ✓ (wave 12 gc; go 20.4) | 21.6 / 13.2c ✓ (wave 12 gc; go 37.5) | 47.8 ✓ (wave 12 gc; go 63.7) | **Historical task timings; go ratios below compare preparation with complete competitor slices and are ineligible for a full-output lead.** Wave 12, MeshLib and Trueform re-run in the same holds, medians: gc vs TF H 4.6 ~, H x10 6.4 ✓, G 7.0 ✓, G x10 11.4 ✓; go vs TF H 5.5 ✓, H x10 9.0 ✓, G 12.1 ✓, G x10 15.2 ✓. gc vs ML H 1.6 ✗, H x10 3.3 ~, G 3.3 ~ (base same hold 2.3), G x10 8.2 ✓; go vs ML H 2.0 ~, H x10 4.7 ~, G 5.8 ✓, G x10 10.9 ✓. S/M gc: TF S 2.1, S x10 3.9, M 3.1, M x10 5.9; ML S 0.2, S x10 0.3, M 0.4, M x10 0.9. **MeshLib 3.2.0.29 (wave 14 resume, 2026-11-15, dev 06097e14):** gc S 0.12 ✗, S x10 0.21 ✗, M 0.26 ✗, M x10 0.57 ✗, H 0.66 ✗, H x10 1.62 ✗, G 1.00 ✗, G x10 3.73 ~ (section 2) | exact decisions (exact `slice_plane` result via certified classification; the integer-only topology is checked by `assert_eq!` and `used_gpu_topology`; wave 12's closed-contour linking is checked against the general linking by a unit test, and the CPU digest in `slice_golden` is unchanged) | GPU_PLANE_SLICE_SCREEN.md, "2026-11-09 (wave 12): no block-scan pass, leaner GPU->CPU emit" (`gpu-w12/plane-slice`: `scan_blocks` folded into `scatter`, one-copy topology readback, pre-allocated segment sources, single-slice finish on the calling thread, closed-contour linking). Same-hold interleaved A/B, 36-76% host load, 600 samples per lane-round at x1 (8 lane-rounds), x10 H/G 200 / 100 samples (p99 = 2nd largest / max). gc after/before: Giant x1 -32% (0.668 -> 0.457 ms), Huge x1 -15%, Giant x10 -3%, Huge x10 -4%, Medium x1 -4%; go within noise. cpu-only x1 from hold f3 (300 samples; H 2.17 ms, G 9.90 ms, faster than wave 10's 3.12 / 10.3 ms, so the H x1 ratio falls although gc got faster); cpu-only x10 from 2026-11-07. Earlier: "2026-11-08 (wave 10): contour topology in 4 dispatches", "Results" (2026-11-07). **Wave 14 resume (2026-11-15; `gpu-w14r/plane-slice-readonly` 715ad7e1, evidence only):** the readonly-bitset prepared-edge variant (`1a3e0695`) is **rejected**: Huge x1 gc +17.1% at the pooled median against accepted production `293140b0` in one same-hold screen (0.2429 -> 0.2844 ms, 2,400 samples per arm, no paired round favours it, 41-67% host load, CPU reference hash equal in all eight rounds). **The prepared-edge approach is parked**: do not revive prepared-edge compaction without a materially different execution schedule (WAVE14_PLANE_SLICE_TRIALS.md, "Rejected: readonly-bitset prepared-edge variant (2026-11-15, wave 14 resume)"). Cells unchanged |
| 28 | Plane split | TF (`embedded_isocurves`) | gc stream | 0.5 / 0.4 ✗ | 1.1 / 0.5 ✗ | 4.4 / 2.4 ~ | 12.6 / 9.1 ✓ | 14.6 / 10.8 ✓ | 22.9 / 16.2 ✓ | 18.9 / 8.9 ✓ | 24.0 / 37.5 ✓ | S 2.8 ~ / 8.5 ✓; M 2.7 ~ / 10.2 ✓; H 1.6 ✗ / 3.8 ~; G 1.7 ✗ / 1.7 ✗ | exact decisions (exact `split_mesh_by_plane` result) | GPU_PLANE_SPLIT_SCREEN.md, "Results" (2026-11-07) |
| 29 | Level set extraction | ML | gc (lane 2; go listed) | 4.1 / 4.2 ~ (wave 12 gc; go 7.5) | 6.3 / 4.9 ✓ (wave 12) | 10.6 / 9.0 ✓ (wave 12) | 19.2 / 15.8 ✓ (wave 12) | 20.2 / 10.6 ✓ (wave 12) | 32.5 / 28.0 ✓ (wave 12) | 35.4 / 12.9 ✓ (wave 12; disturbed round, see note) | 53.4 / 53.5 ✓ (wave 12; p99 = max) | Wave 12, MeshLib re-run in the same holds, gc med / p99: S 0.25 ✗ / 0.33 ✗; S x10 0.36 ✗ / 0.28 ✗; M 0.49 ✗ / 0.48 ✗; M x10 0.96 ✗ / 1.1 ✗; H 1.4 ✗ / 0.97 ✗; H x10 2.1 ~ / 3.5 ~; G 2.9 ~ / 1.2 ✗ (repeat hold 3.3); G x10 4.1 ~ / 5.7 ✓ (max of 30). go vs ML: H 8.1, H x10 8.6, G 14.1, G x10 14.7 | bit-identical to `PreparedLevelSet::extract` (vertices, triangles, order and topology report; every process's last call of both GPU lanes checked) | GPU_LEVEL_SET_SCREEN.md, "Optimization round 5: wasm32-safe slice plan, shared chunks (wave 12, 2026-11-09)" › "Final matrix" (`gpu-w11/level-set`: the held wave-11 streaming last member, now with the slice plan in `stream_plan` / `slice_bound`, u64 products, unit-tested up to `u32::MAX` elements; plus small parts of a member sharing one readback chunk). Worse GPU round against the better CPU round, 500 samples per GPU round (H x10 300, G x10 30); 29-61% host load. gc after/before: S x10 -7%, H x1 -3%, H x10 -5%, G x1 -5.5% (repeat hold at 20% load: 7.01 -> 6.20 ms, -11%), G x10 -6% (49.2 -> 46.2 ms); S/M x1 unchanged. The G x1 after round 0 was disturbed (p95 17.1, p99 24.8 ms). Earlier: "Final matrix" (round 3, 2026-11-08) |
| 30 | Face normals (scene batch) | none | rejected | 0.03c / batch 0.17c ✗ | (x10 in the previous cell) | not measured | not measured | not measured | not measured | not measured | not measured | no competitor | not stated | GPU_SCENE_FACE_NORMAL_BATCH_SCREEN.md (2026-10-04), Small only |
| 31 | Point kNN (k = 8) | TF | go | 1.5 / 1.6 ✗ | 2.5 / 3.1 ~ | 2.2 / 2.5 ~ | 4.0 / 3.6 ~ | 4.4 / 1.0 ~ | 8.2 / 7.3 ✓ | 5.2 / 4.2 ✓ | 13.9 / 14.0 ✓ | S 1.3 ✗ / 2.4 ~; M 2.0 ~ / 3.7 ~; H 3.9 ~ / 8.3 ✓; G 8.4 ✓ / 20.4 ✓ | tolerance (f32 distances within 1e-5; near-ties may swap) | GPU_POINTCLOUD_KNN_SCREEN.md, "Three-lane matrix (2026-11-07)". k=1: G x1 10.3; k=32: G x10 6.9, H x10 3.5 |
| 32 | Point normal estimation (k = 8) | none | go | 0.4 / 0.7 ✗ | 1.0 / 0.5 ✗ | 4.9 / 4.6 ~ | 6.3 / 3.4 ✓ | 8.0 / 7.5 ✓ | 11.2 / 11.6 ✓ | 8.2 / 8.5 ✓ | 11.1 / 11.3 ✓ | no competitor | tolerance (≤1 in 1,000 samples may differ) | GPU_POINTCLOUD_NORMALS_SCREEN.md, "Three-lane matrix (2026-11-07)" |
| 33 | Voxel downsample | none (TF has none) | go | 0.0 / 0.01c ✗ | 0.1 / 0.03c ✗ | 1.3 / 1.5c ✗ | 1.5 / 1.6c ✗ | 6.2 / 6.8c ✓ | 6.1 / 6.5c ✓ | 10.9 / 4.8c ✓ | 11.8 / 12.3c ✓ | no competitor | bit-identical (same order; software-binary64 centroids) | GPU_POINT_FILTERS_SCREEN.md, "Results / Voxel downsample" (2026-11-07) |
| 34 | Exact duplicate consolidation | TF (`tf::cleaned`) | go; host output: gc-remap | 0.2 / 0.08c ✗ | 0.2 / 0.19c ✗ | 3.0 / 2.8c ~ | 3.4 / 2.7c ~ | 22.5 / 11.9c ✓ | 21.6 / 18.2c ✓ | 38.6 / 39.5c ✓ | 39.6 / 38.9c ✓ | remap: S 0.09 ✗ / not measured; M 1.78 ✗ / 1.68 ✗; H 4.66 ~ / 6.34 ✓; G 12.24 ✓ / 9.86 ✓ | exact decisions (equal to CPU) | GPU_POINT_FILTERS_SCREEN.md, "Exact duplicate consolidation" and "Duplicate remap emit … (A/B)" (2026-11-07). Cells are the flat gc lane; remap vs CPU not measured |
| 35 | Radius outlier counts | none | gc (H and up) | 0.4 / 1.5c ✗ | 0.9 / 0.34c ✗ | 6.3 / 14.7c ✓ | 6.5 / 5.6c ✓ | 17.4 / 63.6c ✓ | 15.6 / 18.3c ✓ | 21.8 / 23.5c ✓ | 24.2 / 23.9c ✓ | no competitor | bit-identical counts | GPU_RADIUS_OUTLIER_SCREEN.md, "Three-lane re-measure of the exact path (2026-11-07)" |
| 36 | Statistical outlier | none | go (gc close) | 0.6 / 0.57c ✗ | 0.9 / 1.8c ✗ | 8.7 / 16.5c ✓ | 10.6 / 17.0c ✓ | 29.2 / 26.7c ✓ | 35.8 / 39.5c ✓ | 26.6 / 30.0c ✓ | 24.6 / 25.1c ✓ | no competitor | bit-identical (binary64 means bit for bit) | GPU_STATISTICAL_OUTLIER_SCREEN.md, "Three-lane re-measure of the exact path (2026-11-07)" |
| 37 | Point-to-plane ICP | TF (`fit_icp_alignment`) | gc singles; x10 batch | 2.8 ~ (p99 not comparable: host stalls) | 3.8 ~ (batch 21.1 / 22.2 ✓) | 5.2 / 1.7 ✓ | 6.5 ✓ (batch 8.2 / 9.4 ✓) | 5.5 / 3.2 ✓ (quiet 2026-11-09, 300 samples; wave 8 loaded 8.0 / 1.0) | 5.2 / 5.8 ✓ (quiet 2026-11-09; batch 17.7 / 18.6 ✓) | 8.9 / 10.3 ✓ (quiet 2026-11-09, 300 samples) | 11.2c ✓ (wave 14 resume, new cell: candidate only, 1 run, 2 rounds x 20, loaded host, no p99; batch 30.9c ✓) | Quiet 2026-11-09 (section 4), gc vs TF (2026-11-07 TF run): H 2.2 ~, H x10 2.1 ~ (batch 7.0 ✓), G 3.1 ~. Wave 8 gc singles: S 1.3 ✗ / 1.4 ✗; M 2.9 ~ / 3.8 ~; H 2.1 ~ / 1.8 ✗ (H x10 is a new cell); G 2.7 ~ (earlier matrix). Batches 4.2-11.3 | tolerance on the transform (1e-4); exact tie rule; chunking checked bit for bit against the single submission; MeshLib 3.2 exact-contract ratio ineligible (contract audit) | GPU_POINT_TO_PLANE_ICP_SCREEN.md, "Chunk size and dropped runs (2026-11-08, wave 8)" (`gpu-w8/icp`: chunks of up to 4, M/H -2 to -4% x1, M x10 gc -9.5%). The S/M CPU medians are the 2026-11-08 `gpu-w6/icp-fusion` hold's, so the ratios differ from the earlier matrix; p95/p99 were dominated by host stalls at 99-100% load. H x1, H x10 and G x1 are the quiet re-measure of 2026-11-09 (section 4: CPU lane in the same process, worse GPU round against the better CPU round; the H x1 p99 is one 6.2 ms stall in 300 samples). Wave 9 (`gpu-w9/icp`, docs only): speculative tie replay rejected. Every iteration has 4-102 uncertain samples whose exact triangle differs from the f32 pick, so every speculative chunk would roll back; the non-exact no-replay upper bound would give go S 4.0x, M 6.3x, H 9.8x vs CPU ("Speculative tie replay (2026-11-08, wave 9)"). Wave 10/11 (`gpu-w11/icp`, docs and screen only, shipped kernel unchanged): the wave-10 workgroup replay pool was rejected (Small -2%, Medium/Huge noise), and its table's p95/p99 ratio columns are now recomputed p95/p95 and p99/p99. Wave 11 split one candidate's replay chain across 8 lanes (23-level schedule, bit-identical on S/M/H): the fast dynamic-rounds kernel gave go Small x1 -17% (3.9x vs CPU), Small x10 -17% (5.0x), Medium -4%, Huge -1%, but FXC rejects it (barrier in varying flow); the FXC-legal rebuild gave Small -5%, Medium +3%, Huge +8% and compiled 6.5x slower on D3D12, so it was reverted ("Cooperative replay across lanes (2026-11-09, wave 11): rejected (FXC)"). **Wave 14 resume (`gpu-w14r/icp-prep` 4c9314fd, merged; CPU code only):** exact reservation of the CPU target tree. Cold preparation (`PreparedRegistrationSurface::new`, paid by the cpu-only lane and the one-shot CPU registrations; the GPU lanes never build this tree) at Giant: **49.3 s -> 0.55 s** (median of 7 / 8 fresh processes, 90x); 589,696 triangles 3.61 s -> 0.108 s; Small, Medium and Huge within their spread. **Lane medians unchanged**: gpu-only and gpu-cpu within 1.4% of the baseline at the median and p95 in every cell, cpu-only within 1.3% at the median with both trees interleaved in one process; prepared state and every result bit-identical. Giant x10 could be run for the first time (cpu-only 391.6 ms, gc 34.83 ms, gc batch 12.69 ms per call; the baseline would prepare for about 8 minutes and was not run) ("Exact reservation of the CPU target tree (2026-11-15, wave 14 resume)"). **WARP gate decision (coordinator, 2026-11-16):** the ICP D3D12 gate is the hardware adapter; WARP stays a time-capped diagnostic outside the gate until the shipped kernel has one recorded WARP pass and Stage A's `MissingTargetNormals` result is explained ("WARP as a gate for the D3D12 test: the record"). Two-body replay diagnostic (`gpu-w13/icp` bbc0fabc, docs and raw evidence only): passes Vulkan and D3D12/FXC on the RTX 4090 at 8, 9 and 16 candidates, crashes WARP in the first submit and needs 74-106 s of FXC pipeline creation, so it is rejected as a production fix; the wave-12 pooled kernel (e9ba8406) stays held and is not on `dev` ("Two-body replay diagnostic on WARP (2026-11-15, wave 14 resume): failed, held") |
| 38 | Rigid point-to-surface ICP | TF | x10 batch | 9.5 / 10.2 ✓ | 7.4 / 7.8 ✓ (batch 51.0) | 7.7 / 8.8 ✓ | 8.2 / 8.5 ✓ (batch 30.5) | 8.1 / 8.2 ✓ | 8.5 / 9.1 ✓ (batch 25.1) | 21.2 / 24.8 ✓ | 14.5 / 15.0 ✓ (batch 31.8) | singles 2.2-4.7 ~; batches 9.7-21.2 ✓ | tolerance (transform 1e-4; observed < 3.2e-6); MeshLib 3.2 exact-contract ratio ineligible (contract audit) | GPU_RIGID_ICP_SCREEN.md, "Matrix (2026-11-07)". Wave 8 ("Dropped runs and chunk size"): a run dropped before `finish()` no longer breaks the next run; rigid kernels and chunks (8) unchanged, so these timings stand (chunks of 4 measured 2-4% slower, rejected) |
| 39 | Similarity ICP | none | go | 7.0 / 6.2 ✓ | 7.1 / 6.9 ✓ | 8.3 / 8.7 ✓ | 9.2 / 9.5 ✓ | 9.2 / 9.7 ✓ | 8.7 / 9.1 ✓ | 18.5 / 20.0 ✓ | not measured (lock hold) | no competitor | tolerance (transform 1e-4); MeshLib 3.2 exact-contract ratio ineligible (contract audit) | GPU_SIMILARITY_ICP_SCREEN.md, "Matrix (2026-11-07)" |
| 40 | Surface sampling (prepared) | none | go; host output: gc-compact | 0.2 / 0.1 ✗ | 0.4 / 0.3 ✗ | 0.7 / 0.3 ✗ | 1.8 / 3.8 ✗ (reuse) | 2.6 / 3.8 ~ (compact) | 3.3 / 2.9 ~ (compact) | 3.6 / 3.7 ~ (compact) | 4.7 / 4.7 ~ (compact) | no competitor | bit-identical | GPU_SURFACE_SAMPLING_SCREEN.md, "Prepared matrix", "Compact host arrays" and "Where 5x is not reached" (2026-11-07). One-shot: 0.29-0.85 ✗ |
| 41 | Harmonic deformation | none | go | 0.9 / 1.0 ✗ | 1.0 / 1.0 ✗ | 4.2 / 4.2 ~ | 5.1 / 4.3 ✓ | 34.1 / 27.5 ✓ | 36.3 / 36.3 ✓ | 31.6 / 31.6 ✓ | not measured (CPU ~220 s) | no competitor | tolerance (f32 CG within 2e-6) | GPU_DEFORMATION_SCREEN.md, "Matrix (2026-11-07)" |
| 42 | Loop subdivision (1 step) | MF (TF/ML: no Loop) | go | 5.5 / 5.7 ✓ | 5.9 / 2.5 ✓ | 38.8 / 42.4 ✓ | 25.3 / 19.4 ✓ | 37.0 / 28.9 ✓ | 36.9 / 35.1 ✓ | 48.1 / 49.8 ✓ | 62.0 / 57.3 ✓ | 81-185 ✓ in every cell | bit-identical | GPU_LOOP_SUBDIVISION_SCREEN.md, "Wave 2 (2026-11-07)" › "Loop … three lanes" |
| 43 | Midpoint subdivision | MF | go | 4.5 / 4.1 ~ | 4.2 / 1.9 ~ | 19.5 / 18.1 ✓ | 18.7 / 9.1 ✓ | 25.4 / 22.9 ✓ | 21.7 / 19.1 ✓ | 34.7 / 30.1 ✓ | 39.3 / 37.0 ✓ | 34-293 ✓ in every cell | bit-identical | same, "Midpoint (one step): three lanes" |
| 44 | Convex Minkowski sum | MF | gc grouped (x10) | 0.94 ✗ (CPU path) | 0.88 ✗ | 19.2 ✓ (w8 depth-first, hold 1; hold 2 13.2) | 14.8 ✓ (grouped 36.8; hold 2 9.2 / 28.4) | 52.2 ✓ | 56.4 ✓ (grouped 107.5) | 67.0 ✓ | 56.3 ✓ (grouped 82.1) | S 0.89 ✗; M x1 2.60 ~ (wave 8 depth-first, base 2.28 in the same hold), M x10 grouped 4.61 ~ (base 3.50); H 514 ✓; G 1033 ✓ | exact (equals `convex_minkowski_prepared`) | GPU_MINKOWSKI_SCREEN.md, "Follow-up round (92c63d59)" › "Matrix at HEAD". Wave 8 ("2026-11-08: depth-first survivor cell hulls", loaded holds, base -> depth-first): gc H x1 30.3 -> 32.6x, G x1 58.3 -> 64.5x; go G x1 86.3 -> 69.9 ms; H x10 level; G x10 not run. Verdict unchanged. Medium (wave 9 merge of `gpu-w8/hull`, "2026-11-08 (wave 8): depth-first direct survivor hull"): survivor sets up to 8,192 points use the depth-first queue; pooled medians improve in all 10 lane cells (x1 -9 to -14%, grouped x10 -20 to -24%) at 62-100% load; CPU and Manifold baselines not re-measured |
| 45 | Offset embedding check (exact default) | none | gc only (go n/a: CPU-materialized mesh and exact report) | 1.8 / 1.4 ✗ (wave 12; Small/Medium path unchanged) | 1.6 / 1.2 ✗ (wave 12) | 3.5 / 3.4 ~ (wave 12) | 3.1 / 3.3 ~ (wave 12, p99 = max) | 6.4 / 5.2 ✓ (wave 12, p99 = max; real p99 of a 1,500-call loop 9.06-9.38 ms; wave 11 4.8) | 5.6 / 5.4 ✓ (wave 12, p99 = max; wave 11 4.7) | 6.4 / 6.4 ✓ (wave 12, p99 = max; wave 11 5.8) | 6.3 / 6.0 ✓ (wave 12, p99 = max; wave 11 5.9) | no equivalent competitor; MeshLib pseudonormal offset is a different contract | exact decisions (Shewchuk adaptive predicates; the certified f32 GPU pair screen only certifies "no contact" with the bound 2^-19 P + 2^-120 max(M, 1)^2, domain abs(c) <= 2^40, normal or zero, else unscreened path; report bit-identical to `apply`). Wave 12 submits the screen only when the upload certified every coordinate in the screen domain, drops an unread early screen before the next upload or search (`early_screen_equals_the_late_screen`), and sums the coordinate terms serially in source triangle order (slice forms shared with the mesh functions); outcome counters equal before/after in every final run | GPU_OFFSET_EMBEDDING_SCREEN.md, "Wave 12 (2026-11-09, `gpu-w12/offset`): early screen submit, report terms beside the copies" › "Before / after, three lanes" (gc vs the same build's cpu-only lane; same-hold interleaved ABBA, 13-94% load at the lock, the 20% gate never cleared; medians over runs and rounds, p95/p99 the median of per-run values, p99 the per-run max below 500 samples). Kept: the screen kernels are submitted right behind the refit (streamed path, 2^15 vertices or more) and the report's degenerate count and signed volume run beside the copies. gc after/before: Huge x1 0.76 (8.21 -> 6.26 ms), Huge x10 0.87, Giant x1 0.94, Giant x10 0.98; Small/Medium unchanged. The P5 clock drop also appears in a steady 1,500-call loop, so it is not a benchmark artifact, and the screen is now off the critical path. Earlier: "Wave 11 (2026-11-09, `gpu-w11/offset`)", "Wave 10 (2026-11-08, `gpu-w10/offset`)" |
| 46 | Mesh cleanup (`clean_exact`, clean input) | TF (`tf::cleaned`) | gc | 0.07 / 0.08 ✗ | 0.14 / 0.10 ✗ | 2.1 / 1.6 ~ | 5.8 / 5.4 ✓ | 21.8 / 28.9 ✓ | 35.8 / 61.2 ✓ | 37.1 / 49.7 ✓ | 38.1 / 39.8 ✓ | S 0.51 ✗ / 1.0 ✗; M 5.8 ✓ / 14.1 ✓; H/G 112-264 ✓ | bit-identical | GPU_MESH_CLEANUP_SCREEN.md, "Current state (2026-11-07)". Soup input: S 1.1 / 1.9, M 35.0 / 36.0, H 58.2 / ~49, G ~67 / ~70 |
| 47 | Repair, lean | TF | gc | 0.8 ✗ | 0.8 ✗ | 19.7 ✓ | 20.9 ✓ | 18.6 ✓ | 19.4 ✓ | 28.8 / 29.8c ✓ | 25.9 ✓ | S 0.7 ✗ / 0.8 ✗; M 3.0 ~ / 4.4 ~; H 3.7 ~ / 4.6 ~; G 7.7 ✓ / 5.3 ✓ | exact decisions (identical to CPU) | GPU_REPAIR_SCREEN.md, "Results (ms)" and "5x verdict (gpu-cpu lane)" (wave 3, 2026-11-07) |
| 48 | Repair, self-intersection | TF | gc | 5.1 ✓ | 7.0 ✓ | 22.4 ✓ | 37.3 ✓ | 45.1 ✓ | 47.8 ✓ | 38.7 ✓ | 36.3 ✓ (CPU extrapolated) | S 1.3 ✗ / 1.5 ✗; M 4.1 ~ / 5.8 ✓; H 6.8 ✓ / 7.8 ✓; G 4.6 ~ / 5.2 ✓ | exact decisions | same |
| 49 | Repair, full | TF (not equivalent) | gc only; no resident full-repair lane; cells are the new `repair_mesh_flat` (wave 12) | 1.23 ✗ (wave 12 flat; base 1.34) | 1.03 ✗ (wave 12 flat) | 2.40 ~ (wave 12 flat; base 2.09) | 2.28-2.49 ~ (wave 12 flat, two pairs) | 3.99-4.02 ~ (wave 12 flat; base 2.89-2.94) | 3.96 ~ (wave 12 flat; base 2.76) | 5.91-5.99 ✓ (wave 12 flat; base 3.94-4.08) | 5.45 ✓ (wave 12 flat, 3 calls; base 3.61) | Wave 12, TF composite re-run in the same holds (not equivalent: no stitch, fill or report), med / p95 / p99: S 0.07 ✗; S x10 0.07 ✗; M 0.29 / 0.29 / 0.29 ✗; M x10 0.28-0.30 ✗; H 0.74-0.75 / 0.67-0.72 / 0.71-0.74 ✗; H x10 0.76 / 0.83 / 0.83 ✗; **G 1.61-1.64 / 1.59-1.71 / 1.65-2.08; G x10 1.36 / 1.49 / 1.49** (Crater faster). Against the quiet wave-11 Trueform (171 ms) the Giant x1 median is still 1.38x faster | exact decisions. `repair_mesh_flat` / `GpuMeshRepair::repair_flat` (new, additive) return the same information without one heap allocation per provenance item; `into_result()` equals `repair_mesh` bit for bit (checked for every fixture, limit variant and option, native and webgpu-default, and once per screen run). The GPU stitch remap renumbers resident corners with integer loads and stores after an exact check of the whole triangle suffix, else the old upload. `repair_mesh` and its report types are unchanged | GPU_REPAIR_SCREEN.md, "2026-11-09: full repair, flat provenance report and GPU stitch remap (wave 12, branch `gpu-w12/full-repair`)" › "Before/after in the same hold" (cells: gc median vs the CPU lane of the same API in the same hold, holds f1-f5; CPU gate passed for f2, f3, f5, 23.4-23.5% at the lock for f1/f4; p99 is the max below 500 samples). Gain over the base `repair_mesh` in the same holds: Giant 1.6x (202 -> 124 ms x1, 2214 -> 1381 ms x10), Huge 1.5x, Medium x1 1.24x, Medium x10 1.13-1.19x, Small equal. The legacy `repair_mesh` gets the GPU remap and is unchanged within noise (Giant x1 192-204 ms). Earlier: "2026-11-09: full repair, joined host sums, counts-only stitch diagnoses, compact provenance (wave 11)", section 4 (quiet re-measure) |
| 50 | Repair, diagnose | TF | gc | 2.1 / 2.3c ~ | 4.2 / 5.3c ~ | 3.1 / 9.5c ~ | 3.8 / 4.0c ~ | 4.5 / 4.7c ~ (quiet 2026-11-09; wave 8 loaded 6.2) | 4.8 / 4.2c ~ (quiet; wave 8 5.2) | 4.7 / 5.1c ~ (quiet; wave 8 7.0) | 4.8 / 4.6c ~ (quiet; wave 8 6.3) | Quiet 2026-11-09, Trueform re-run in the same holds, gc: H 1.6 ✗ / 1.8 ✗; G 1.3 ✗ / 1.3 ✗. Wave 8 gc: S 1.3 ✗ / 2.0 ~; M 1.3 ✗ / 1.5 ✗. go: S 1.7 / 2.5, M 3.6 / 5.2, H 10.5 / 12.4, G 5.4 / 5.6 | exact decisions (equals `diagnose_mesh_repair` field for field; `si_bounds` raw-bit guard, subnormal meshes take the host path) | GPU_REPAIR_DIAGNOSE_WIP.md, "2026-11-08, second pass" › "Diagnose, after, all cells" (`gpu-w7/repair-diagnose`). S/M: the CPU lane ran at 80-96% load. H/G: quiet re-measure of 2026-11-09 (section 4; 500 samples per GPU lane where the 8-12 s lane budget allows, CPU n = 9-279, p99 is the max below 100 samples). The quiet CPU lane is 1.3-1.7x faster than wave 8's, so the H/G cells fall to 4.5-4.8x; gpu-only stays at 20.7-31.7x |
| 51 | Simplification (greedy, GPU seeding) | TF (`tf::decimated`) | **cpu-only** | 0.45 ✗ | 0.10 ✗ | 0.95-1.03 ✗ | 0.75 ✗ | 0.87-0.94 ✗ | 0.82-1.03 ✗ | 1.04 ✗ | 0.78 ✗ | M/H/G x1 0.08-0.12 ✗; S x10 3.3 ~ | No resident simplified mesh; MeshLib ShortestEdgeFirst exact-contract ratio ineligible. bit-identical output; f64-tolerance collapse checks | GPU_SIMPLIFY_SCREEN.md, "Three-lane screen" and "Competitor: Trueform 0.9.17". Parallel IS variant is cpu-only (GPU_SIMPLIFY_PARALLEL_SCREEN.md, "Verdict") |
| 52 | Smoothing, policy (Laplacian, features fixed, 10 it.) | none | go | 0.3 / 0.2 ✗ | 0.2 / 0.2 ✗ | 1.8 / 3.9 ✗ | 3.8 / 2.1 ~ | 2.9 / 2.4 ~ | 2.0 / 1.6 ~ | 5.3 / 5.0 ✓ | 4.1 / 3.5 ~ | no competitor | tolerance (1e-6 x diagonal x (2 + passes/20)) | GPU_MESH_SMOOTHING_POLICY_SCREEN.md, "Wave 2 (2026-11-07)" |
| 53 | Smoothing, uniform (50 passes). Scored: **go vs CPU+upload** | TF (`laplacian_smoothed`) | go | not measured | not measured | not measured | 2.0 / 2.0 ~ | 4.7 / 5.5 ~ | 4.9 / 5.0 ~ | 12.1 ✓ | 13.0 / 12.5 ✓ | go 1.3-10.6 (H 50p 3.9 ~, G 50p 9.8 ✓); gc: G 50p 6.0 ✓, H 50p 1.8 ✗, single passes lose (G 0.5) | tolerance vs CPU; vs TF max diff 4.2e-7 x diagonal | GPU_SMOOTHING_GATHER_UNROLL_SCREEN.md, "Result", "Follow-up: workgroup 256", "GPU smoothing vs Trueform 0.9.17" (undated, newest). One pass: H 19.2-70.6 ✓, G 42.6-86.1 ✓. gc vs cpu-only (policy doc): H 1p 0.5, H 50p 1.9, G 1p 0.7, G 50p 8.6 |

### Historical gpu-only medians and explicitly labelled preparation diagnostics

These recorded ratios have different output boundaries. Complete resident
outputs may show the cost of host emission (round trip or PCIe Gen1 bytes).
Plane slice and plane split entries are preparation/classification diagnostics:
their gap also includes unfinished output work, not just transfer. Medians in S1 / S10 / M1 / M10 / H1 / H10 /
G1 / G10 order, from the same sections as above.

| Feature | gpu-only x vs CPU |
|---|---|
| Closest point | 2.9 / 8.8 / 4.5 / 10.0 / 11.9 / 17.5 / 20.7 / 26.9 |
| First-hit raycast | 1.5 / 12.3 / 1.5 / 12.3 / 1.8 / 11.1 / 2.4 / 11.1 |
| Point projection | 1.8 / 14.1 / 2.4 / 10.0 / 5.0 / 8.3 / 8.3 / 7.9 |
| Adjacency | 0.5 / 3.5 / 17.9 / 30.0 / 110 / 132 / 125 / 124 |
| Components | 0.1 / 0.9 / 3.0 / 8.6 / 17.9 / 25.4 / 28.7 / 30.7 |
| Two-hop neighborhoods | 0.3 / 1.8 / 5.5 / 8.9 / 18.4 / 20.3 / 19.4 / 19.7 |
| Euclidean neighborhoods | 0.5 / 0.5 / 31.6 / 33.6 / 279 / 278 / 1032 / not measured (wave 8, loaded: M1 31, M10 38, H1 307, H10 325, G1 1096) |
| Repair, diagnose (S/M wave 8; H/G quiet 2026-11-09) | 2.6 / 5.4 / 8.6 / 13.5 / 29.3 / 31.7 / 20.7 / 20.7 (wave 8, loaded CPU: H 44.6 / 36.7, G 32.6 / 26.2) |
| Graph geodesic, approximate surface distance (median / p99; wave 12 holds, same-hold CPU) | 0.1/0.1 · 0.4/0.4 · 2.2/2.3 · 35.3/40.4 · 16.4/16.9 · 42.2/49.2 · 28.2/34.7 · 79.7/80.4 (wave 10: 0.1/0.1 · 0.5/0.5 · 2.2/2.7 · 35.6/42.1 · 15.5/21.2 · 46.5/52.0 · 29.9/31.4 · 80.1/81.7; the gpu-only path is unchanged in wave 12) |
| Area + volume (f32 CPU) | 0.0 / 0.3 / 0.2 / 1.6 / 0.5 / 2.4 / 1.7 / 2.9 |
| Angle defect | 0.4 / 0.9 / 8.5 / 16.0 / 65.5 / 79.5 / 115 / 130 |
| Curvature | 1.4 / 2.9 / 32.6 / 35.9 / 160 / 159 / 322 / 362 |
| Orientation | 0.5 / 1.5 / 15.9 / 44.1 / 148 / 218 / 288 / 217 |
| Plane slice preparation only (not drawable contours; ineligible full-output ratio) | 0.1 / 0.3 / 1.3 / 3.2 / 10.8 / 20.4 / 37.5 / 63.7 (wave 12, same-hold MeshLib/Trueform, cpu-only x1 hold f3, x10 2026-11-07; go within noise of the base; wave 10: 0.1 / 0.3 / 1.2 / 3.1 / 15.3 / 19.5 / 37.6 / 55.2 against a slower CPU hold) |
| Plane split (classification only) | 1.1 / 2.6 / 33.8 / 77.8 / 436 / 705 / 737 / 1106 |
| Level set | 7.5 / 10.6 / 33.1 / 44.6 / 113.2 / 130.7 / 170.8 / 191.2 (wave 12; round 3: 7.7 / 10.3 / 35.7 / 47.1 / 105 / 141 / 211 / 195) |
| kNN k=8 | 2.8 / 8.4 / 3.4 / 10.8 / 5.6 / 17.5 / 6.5 / 24.9 |
| Normals k=8 | 0.4 / 1.1 / 7.4 / 10.2 / 36.3 / 38.9 / 38.5 / 39.5 |
| Voxel downsample | 0.1 / 0.1 / 1.6 / 2.1 / 13.0 / 12.3 / 32.1 / 32.6 |
| Duplicate consolidation | 0.2 / 0.5 / 8.9 / 20.2 / 169.5 / 199.9 / 451.6 / 209.1 |
| Radius outlier | 0.4 / 1.5 / 7.1 / 9.7 / 14.4 / 26.7 / 33.6 / 39.9 |
| Statistical outlier | 0.6 / 0.9 / 9.7 / 10.9 / 45.1 / 37.6 / 41.4 / 36.0 |
| Surface sampling | 0.3 / 0.7 / 6.9 / 10.8 / 29.1 / 32.2 / 43.0 / 45.2 |
| Harmonic deformation | 1.0 / 0.8 / 5.9 / 6.0 / 44.9 / 45.9 / 38.9 / not measured |
| Loop subdivision | 6.8 / 17.4 / 242 / 405 / 1324 / 1449 / 1788 / 2116 |
| Midpoint subdivision | 4.8 / 14.2 / 183 / 384 / 1355 / 1466 / 1616 / 2039 |
| Repair, lean | 0.9 / 1.3 / 51.9 / 63.4 / 267 / 330 / 254 / 260 |
| Policy smoothing | 0.3 / 0.5 / 2.5 / 9.5 / 14.7 / 13.7 / 17.9 / 17.2 |

### Historical wave-12 headline counts (mixed lanes/contracts)

These are historical counts, not a current exact, complete-output score.
There are 53 numbered rows, of which row 30 (rejected face normals, Small only)
was excluded, leaving the historical denominator 52. Oriented bounds became
a scored row in wave 9 (Huge/Giant measured). The 39 qualifying rows can be
reproduced from the displayed H/G checkmarks at integration `da74705c`:
1, 3, 4, 6, 7, 8, 10, 11, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24,
26, 27, 28, 29, 32, 33, 34, 35, 36, 37, 38, 39, 41, 42, 43, 44, 45,
46, 47 and 48. This reproduces the old arithmetic, not a new measurement.

Row 14 contributes a graph approximation to that count. Rows 13, 37, 39
and 41 qualify only over measured cells and lacked Giant x10 at that
integration (row 37's was measured in wave 14 resume). Row 27 qualifies
through its complete gc result, so correcting its separate resident-preparation
claim does not remove its own-CPU gc result. MeshLib contract exclusions affect
competitor comparisons, not that own-CPU arithmetic. Together with other
resident/tolerance/pre-exact-sign rows, these distinctions prevent interpreting
39/52 as an exact, complete-output or complete-matrix success rate. A replacement
current count is withheld pending a row-by-row eligibility ledger.

**Wave 14 resume / wave 15 integration (2026-11-16).** Recomputed from the
rows: no Huge/Giant checkmark changed, so the 39 of 52 and the 13 misses
below stand, and no Small cell changed, so 45 of 52 stands. Row 37 gains
its Giant x10 cell (11.2x, above 5x; the row was already in). Convex hull
(negative result), plane slice (rejected variant) and exact Boolean keep
their cells. The MeshLib 3.2.0.29 comparison changes competitor ratios
only (section 2, "MeshLib 3.2.0.29"), not this own-CPU arithmetic; no
count of competitor wins is kept on this page, so none was recomputed.

- **Huge and Giant, every measured cell at least 5x (median, scored lane):
  39 of 52** after wave 12 (38 before). Wave 12 adds offset embedding
  check: Huge x1 6.4x, Huge x10 5.6x, Giant x1 6.4x, Giant x10 6.3x
  against the same build's CPU lane, p95 and max at least 5.2x too. Full
  repair's new flat API clears 5x at Giant (x1 5.91-5.99x, x10 5.45x) but
  not at Huge (3.96-4.02x), so it stays out. Collision, geodesic, plane slice and level set stay in with
  new wave-12 cells. Exact Boolean stays out (gpu-only 1.20-1.58x at
  Huge/Giant, every lane ahead of Trueform and MeshLib).
  Before wave 12: the quiet-host re-measure of 2026-11-09 (section 4) swaps
  two rows: point-to-plane ICP comes in (H x1 5.5x, H x10 5.2x with a
  same-hold CPU lane, G x1 8.9x; G x10 not measured), and repair diagnose
  goes out (H/G 4.5-4.8x against the quiet CPU lane; wave 8's 5.2-7.0x was
  measured against a CPU lane at 80-96% load). Unchanged by wave 10:
  geodesic (12.5-40.9x, pipelined lane 2) and plane slice (gc 10.3-41.9x)
  stay in; offset (Huge x1 4.7x, Giant x10 4.9x, Giant x1 4.0x, Huge x10
  3.1x) and full repair (wave 10 2.8-4.0x; quiet 2026-11-09 2.45-3.3x)
  improved but stay out. Wave 11 leaves the count at 38: offset now
  clears 5x at Giant (x1 5.8x, x10 5.9x) but not at Huge (x1 4.8x, x10
  4.7x); full repair rises to 2.85-3.72x at Huge/Giant; collision pairs
  (already in) rises to 252-557x after its exactness fix. Wave 9 adds oriented bounds (H/G 1,457-77,000x,
  CPU lane at 82-100% load; quiet Huge 8,660-12,160x).
  - Two rows qualify only through a reuse/stream host-emit variant:
    adjacency and components.
  - Three rows have a Giant x10 cell not measured: Euclidean
    neighborhoods, similarity ICP and deformation (four before wave 14
    resume: point-to-plane ICP's is now measured, gc 11.2x).
  - Fidelity's H x10 and Giant cells use 2026-10-21 CPU medians.
- **Huge/Giant misses: 13** (14 before wave 12; offset left the list).
  These are raycast x1, point projection H x1 (4.8), exact Boolean (wave
  12: go 1.20-1.58x at H/G), two-hop neighborhoods, area+volume (vs the
  f32 CPU), convex hull (quiet: H 1.25-1.51x, G x1 3.85x), kNN H x1 (4.4),
  surface sampling, repair full (wave 12 flat API: Huge 3.96-4.02x; Giant
  5.45-5.99x passes), repair diagnose (quiet: 4.5-4.8x), simplification,
  policy smoothing and uniform smoothing at 50 passes.
- **All eight median cells at least 5x:** distance map Unsigned, distance
  map OrientedSheet, rigid ICP and Loop subdivision. Similarity ICP clears
  all 7 measured cells.
- **Small is the common gap.** 45 of 52 rows have at least one Small median
  below 5x (44 before wave 12). Six rows clear both Small cells: the two
  distance maps, rigid ICP, similarity ICP, Loop subdivision and repair
  self-intersection. Collision pairs left that list in wave 12: against
  the CPU lane measured in the same hold, Small x1 is 4.8x (p99 2.9x) and
  Small x10 7.7x; wave 11's 6.3x divided by the slower 2026-11-07 CPU
  matrix. Wave 12 raised level set Small x10 to 6.3x; Small x1 level set
  is 4.1x.
  Uniform smoothing has no Small measurement. Wave 10 raised seeded
  segmentation Small (x1 0.8 -> 1.1x, x10 1.1 -> 2.0x; stream x10 3.0x
  sustained) and geodesic Small x10 (0.4 -> 0.6x); both stay below 5x.
- **Historical competitor context, Huge and Giant.** The ratios below
  retain their wave-12 competitor versions, output boundaries and policies;
  they are not a current blanket lead over competitors. In particular the
  merged MeshLib 3.2 comparison changes the plane-slice Huge result, resident
  slice preparation is ineligible for full-output comparisons, and the
  contract audit above excludes non-equivalent exact-contract ratios.
  MeshLib 3.2.0.29 (wave 14 resume) is in section 2, "MeshLib 3.2.0.29";
  it replaces the older MeshLib figures below for the cells it measured.
  Historical simplification is 0.08-0.12x. Full repair at Huge is a
  non-equivalent operation: with the Trueform
  composite re-run in the same holds, wave 12's flat API is 0.74-0.76x at
  Huge and **1.36-1.64x at Giant** (wave 11: 0.45-0.59x and 0.75-0.81x).
  Cells that are faster but below
  the 5x margin:
  - Boolean (wave 12 §20, competitor medians from §15/§18: go vs Trueform
    clears 5x from Medium up, 5.7-8.0x; gc vs Trueform H 4.8, H x10 4.4,
    G 4.3; MeshLib/go M x10 3.0, M 4.1).
  - Collision pairs (wave 12, Trueform re-run in the same holds: H 2.1,
    H x10 3.4, G 3.2, G x10 4.2; no cell clears 5x. The wave-11 values
    H x10 6.1 and G x10 11.7 divided by the slower 2026-11-07 Trueform run).
  - Two-hop neighborhoods (gc 1.3-3.2).
  - Raycast x1 (1.8-1.9).
  - Convex hull H (2.2-2.6).
  - Level set vs ML (wave 12 gc: H 1.4, H x10 2.1, G 2.9-3.3, G x10 4.1;
    p95 5.2 and max 5.7 at G x10).
  - Plane split (1.6-3.8).
  - Plane slice (wave 12 task timings; go is preparation only and its
    ratios are ineligible for full-output claims): vs TF gc
    H 4.6 (go 5.5); vs ML gc H 1.6, H x10 3.3, G 3.3; go vs ML H 2.0,
    H x10 4.7 (G x1 go 5.8 and G x10 gc 8.2 clear 5x).
  - Full repair at Giant (wave 12 flat API vs the TF composite: 1.36-1.64x).
  - Repair lean H (3.7-4.6).
  - Repair diagnose gc (1.2-2.0 at every size after wave 8; quiet 2026-11-09 with Trueform in the same holds: H 1.6, H x10 1.8, G 1.3, G x10 1.3; go 5.2-12.4 from M x10 up).
  - Convex hull vs MeshLib, wave 8 loaded holds: H 1.9-2.4, G x10 4.1 (quiet 2026-11-09 gc asset: H 2.0, H x10 2.5; G x1 7.6 ✓).
  - Repair self-intersection G x1 (4.6).
  - kNN H x1 (3.9).
  - Duplicates H x1 (4.66).
  - Area + volume H x1 (3.60).
  - ICP singles (point-to-plane 1.4-2.7, rigid 2.2-4.7; point-to-plane quiet 2026-11-09: H 2.2, H x10 2.1, G 3.1, H x10 batch 7.0).
  - Uniform smoothing H 50 passes (go 3.9).
- **Of the 13 Huge/Giant misses (section 2):** 9 are hardware-bound and 4
  are algorithmic with a known next step or cap.
  - Hardware-bound: raycast, point projection, two-hop, area + volume, kNN,
    sampling, policy smoothing, uniform smoothing, and repair diagnose
    (quiet host: Gen1 upload plus the exact serial f64 sums; gpu-only is
    20.7-31.7x).
  - Algorithmic: Boolean, convex hull, simplification and repair full
    (wave 12's flat provenance report removed the 40-50 ms of freeing and
    halved the provenance build, and a GPU remap replaced the stitch's
    near-full triangle re-upload: Giant passes 5x; at Huge four diagnoses'
    fixed upload, submit and readback costs plus the host phases remain,
    not traced in wave 12). Offset check left this list in wave 12 (screen
    submitted behind the refit, report terms beside the copies).

## 2. Gaps and stated bottlenecks

Classes:

- **HW**: hardware-bound, not fixable on this host. The bottleneck is the
  submit/fence/readback round trip or PCIe Gen1 bytes, and the doc shows the
  floor is above the 5x budget.
- **ALG**: algorithmic, with a known next step that the doc names.
- **NYA**: not yet attempted, or no next step stated.

### Huge/Giant misses

| Feature | Cells under 5x | Stated bottleneck | Class | Source |
|---|---|---|---|---|
| First-hit raycast | every x1; H x10 4.6 | Round trip. A 4,096-ray batch pays submit + fence + readback (0.11-0.18 ms). The CPU does 4,096 rays in 0.15-0.32 ms, so 5x needs 0.03-0.11 ms, "under the floor". | HW | GPU_QUERY_FINAL_MATRIX.md, "Three-lane matrix", Reading |
| Point projection | S/M x1, H x1 4.8 | Round trip, same floor as raycast | HW | same |
| Exact Boolean | every cell (wave 12 §20, go vs cpu-only: S 0.62-0.64x, M 1.12-1.13x, H 1.20-1.41x, G 1.46-1.58x; gc 0.59-1.09x) | **CPU-side exact core.** Wave 11/12 took the certificate off the critical path (deferred for the GPU preview, beside the host bake, a certified recount for sliver poses that equals the full audit bit for bit). The 268M-triangle run puts the host exact core at 56-66% of every lane's call and the host bake at 26-29%: the split (3.2-3.6 ms wall, 35-63 ms CPU at Giant x1), then the bake (append source 4.5-5.3 ms, remap 1.7-2.6 ms). A GPU narrow-phase screen "cannot pay": about 94% of pairs are true contacts. | ALG. Next step: a GPU split producing the same exact constrained triangulation (expansion-arithmetic orientation, bit-identical vertex order), a multi-wave piece; then the GPU packed selection from a resident `face_cluster` array. Not kept: smaller contact records (§17), the per-split key index and an edge-twin index. Open review item: the audit-mode `k = 0` volume at extreme offsets (pre-existing, §20). Wave 14 resume: a Small/Medium speed-up is under review on `gpu-w14r/exactbool` (not merged, not included); against MeshLib 3.2.0.29 Crater is behind at Small and about level at Medium ("MeshLib 3.2.0.29" below) | EXACT_BOOLEAN_DESIGN.md §20 "What remains" and "Pre-existing, not changed", §18, §15, §13 |
| Two-hop neighborhoods | every gc cell (1.0-1.4x) | **PCIe Gen1 bytes.** Giant emits ~56 MB, about 17 ms of transfer, and 5x (10.5 ms) "is below the transfer floor". The best encoding closes only 1.4x, and zero bytes would still leave ~26 ms. | HW | GPU_TOPOLOGY_TRUEFORM_RESIDENT_COMPARISON.md, "Within-two-hop neighborhoods" |
| Area + volume (vs f32 CPU) | every shuffle-0 cell | **ALU on exact arithmetic** (~630 f32 ops per triangle). The f32 CPU reads structured runs, and the "memory floor would be only about 3.7x". Dropping exactness is ruled out. Small/Medium are round trip. Packed topology does not pay because the kernel is ALU-bound. | HW (under the exact contract). It clears 5x vs cpu-f64 and on general triangle order. | GPU_MEASUREMENT_SCREEN.md, "What reaches 5x and what does not" (2026-11-08) |
| Convex hull | every cell (quiet 2026-11-09: S/M 0.97-1.01x on the CPU path, H 1.25-1.51x, G x1 3.85x; G x10 2.28x loaded) | **CPU-side exact hull.** Wave 8 builds the 24 cell hulls depth first (Giant cells 28.8 -> 20.3 ms median; gpu-full 49.8 -> 43.1 ms). 5x needs about 22 ms per call, and the upload, assembly and validation alone exceed it. 24 exact per-cell CPU hulls (16-20 ms), assembly (10-17 ms), plus a 16 MB Gen1 upload (5.7 ms). These "cannot move … without a GPU exact-hull kernel". | ALG (next step named: a GPU exact-hull kernel, design in GPU_EXACT_HULL_KERNEL_DESIGN.md §4; not built). **Wave 14 resume, negative result (measured, not merged):** tight direction cells save about 1.4 ms (4%) at Giant x1 against the same binary's cap cells and nothing at Huge, were never measured against dev, and were withdrawn. Design V2: no design on its list reaches 5x against `cpu-full` at Giant (gap 8-9 ms per call; oracle ceiling of every interior filter and cell tightening together 4.2-5.1 ms of the cell stage, a certified filter 2.3-3.0 ms); GPU hull construction stays rejected. Named next: the exact CPU hull's cost per cell membership (`gpu-w15/hull-cpu`, in progress, not merged) | GPU_CONVEX_HULL_SCREEN.md, "2026-11-08: depth-first survivor cell hulls", "Matrix" / "Paired Giant check"; "2026-11-15 (wave 14 resume): tight direction cells"; GPU_EXACT_HULL_KERNEL_DESIGN_V2.md |
| kNN | H x1 4.4 (k=8); k=32 to H x10 | **PCIe Gen1 bytes** (8 B per neighbour; H10 k=32 moves 10.5 MB = 5.4 ms). An index-only emit was rejected: the extra dispatch and CPU gather cost more than they saved. | HW | GPU_POINTCLOUD_KNN_SCREEN.md, "Three-lane matrix" |
| Point-to-plane ICP (no Huge/Giant miss since the 2026-11-09 quiet re-measure: H x1 5.5x, H x10 5.2x, G x1 8.9x; kept here for its Small cells) | singles S x1/x10 (2.8-3.8x; wave 8 M x1 5.2, M x10 6.5) | Latency of dependent dispatches, plus **ALU on exact arithmetic**: the exact tie replay is a single-thread binary64 chain (~75 µs per iteration on Medium; face candidates 84 serial ops at depth 19). Batches clear 5x. | ALG (wave 9 rejected speculative replay; wave 10 rejected a workgroup replay pool; wave 11 split the chain across 8 lanes: Small -17% but FXC rejects the kernel, and the FXC-legal form loses the win. Remaining named step: run the rare uncertified samples' serial fallback in a separate dispatch, or schedule the unknown-region routine so every sample pools, keeping one `ties_alu` call site. Wave 14 resume: the two-body replay diagnostic crashes WARP and needs 74-106 s of FXC pipeline creation, rejected; a fix that keeps one interpreter call site would take the candidate loop out of the shader, not designed in detail and not tried) | GPU_POINT_TO_PLANE_ICP_SCREEN.md, "Cost of exactness (A/B, 2026-11-08)"; "Speculative tie replay (2026-11-08, wave 9)"; "Replay pool across the workgroup (2026-11-08, wave 10)"; "Cooperative replay across lanes (2026-11-09, wave 11): rejected (FXC)" › "What would make it shippable" |
| Surface sampling | every host cell (≤4.7x) | **PCIe Gen1 bytes.** Giant x1 moves 85-106 MB (26-32 ms), but 5x needs ≤27-28 ms. Even a 32-byte encoding "would not clear 5x on this Gen1 link". One-shot is dominated by CPU preparation. | HW | GPU_SURFACE_SAMPLING_SCREEN.md, "Where 5x is not reached, and why" |
| Repair, full | Huge (wave 12 flat API, same-hold CPU: H x1 3.99-4.02x, H x10 3.96x; Giant x1 5.91-5.99x and x10 5.45x pass); S 1.03-1.23x, M 2.28-2.49x | Wave 12 added `repair_mesh_flat` (provenance as compact per-vertex sources, compact triangle origins and offset/value lists: nothing left to free inside the clock, provenance build 33.3 -> 16.8 ms at Giant) and a GPU corner remap for the stitch's diagnosis (its upload 7.4 -> 3.5 ms): traced Giant x1 pipeline 146.5 -> 125.7 ms, call median 202 -> 124 ms. Left at Giant: the 18 ms Gen1 upload of diagnosis 1 and the stitch's host part (about 25 ms). Huge was not traced in wave 12: four diagnoses each pay a fixed upload, submit and readback, plus the host phases | ALG (named next steps: the per-vertex `VertexSource` rebuild of the stitch as a copy of the unchanged ranges; trace Huge). Rejected in wave 11: parallel staging copy, persistent `MAP_WRITE` staging, parallel stitch remap plus parallel clone. The GPU remap is neutral at Huge | GPU_REPAIR_SCREEN.md, "2026-11-09: full repair, flat provenance report and GPU stitch remap (wave 12)" › "Phases", "Not attempted (next steps)" |
| Repair, diagnose | every H/G cell on the quiet host (2026-11-09: H x1 4.5x, H x10 4.8x, G x1 4.7x, G x10 4.8x; wave 8 had 5.2-7.0x against a CPU lane at 80-96% load). S/M 2.1-4.2x | gpu-only is 20.7-31.7x, so the gap is lane 2's host side: the Gen1 upload of positions and triangles (H x1 about 3.6 ms of 6.4 ms) and the serial host f64 sums (kept in source order for bit-exactness); S/M round trip | HW (Gen1 upload) + exact serial f64 sums | GPU_REPAIR_DIAGNOSE_WIP.md, "2026-11-08, second pass"; this page, section 4 |
| Simplification | every cell (0.1-1.04x) | The sequential greedy loop is 77-92% of the time, which caps a GPU near 1.05x. Soft-f64 ALU is slower than CPU f64 (9.7 vs 2-3 ms at Medium). "No GPU lane reaches 5x, and none can under the exact contract." The parallel independent-set variant is cpu-only, and its GPU lanes were not built (25-36 topology rounds, Gen1 round trips). | ALG-capped under the exact contract. A GPU parallel-IS lane is NYA. | GPU_SIMPLIFY_SCREEN.md, "Three-lane screen"; GPU_SIMPLIFY_PARALLEL_SCREEN.md, "Verdict" |
| Policy smoothing | H x1/x10, G x10 (2.0-4.1x) | Gen1 download + decode (H/G x10); round trip 0.1-0.3 ms (S/M). G one-hit 0.4x from the first-submission wait, "left as is". | HW | GPU_MESH_SMOOTHING_POLICY_SCREEN.md, "Wave 2 (2026-11-07)" |
| Uniform smoothing | 50 passes H (4.6-4.9x), M x10 (2.0x); gc single passes | Fixed per-dispatch barrier, "round-trip and barrier bound". gc single passes: Gen1 transfer + round trip. Temporal tiling "does not pay" (slower in every configuration). | HW | GPU_SMOOTHING_GATHER_UNROLL_SCREEN.md, "Result" |

### Small / Medium misses (rows that clear 5x at Huge/Giant)

| Feature(s) | Stated bottleneck | Class |
|---|---|---|
| Closest point, signed distance (both rules), refit queries, collision pairs (wave 12 S x1 4.8x against the same-hold CPU), components, adjacency, Euclidean neighborhoods, geodesic, segmentation, angle defect, curvature, crease, orientation, plane slice/split, level set S x1, kNN, normals, voxel, duplicates, radius/statistical outlier, deformation, midpoint, cleanup, repair lean, fidelity S x1, offset check S/M (wave 12: S 1.6-1.8x, M 3.1-3.5x; below 2^15 vertices the pool handoff costs more than it overlaps) | Submit + fence + readback round trip (about 0.07-0.3 ms) against CPU calls of 0.003-1 ms. The docs repeatedly call this the "accepted limit" or "Small exempt". | HW |
| Geodesic M x1 (wave 12: 2.5x against the same-hold 1.05 ms CPU; 3.4-3.9x against the wave-10 `ab1` CPU medians) | Wave 12's compact pipelined emit reads back only the predecessor tree (61 instead of 243 KB) and rebuilds the field on the host while the GPU runs the next call: 0.466 -> 0.422 ms per call. What is left is the GPU rounds themselves (9 busy relax/publish rounds plus 3 empty ones, each relax up to 48 local rounds with barriers in 60 workgroups) and the 61 KB copy (~18 µs). 5x needs 0.23-0.32 ms. Rejected in wave 12: trimming the empty margin rounds (within noise), the compact emit at every size (the host rebuild costs more than it hides beyond 65,536 nodes), the compact emit in the synchronous emit | ALG (not tried: a 12-byte label word, saving ~18 µs at most) |
| Deformation M x1 (4.2x) | 885 dependent dispatches. Fusing an iteration needs 11 storage buffers, more than the WebGPU default of 8. | HW (WebGPU default-limit baseline) |
| Seeded segmentation S (wave 10: x1 1.1x, x10 2.0x per call; stream 2.0x / 3.0x sustained) | Wave 10 runs the BFS of meshes up to 2,048 triangles in one workgroup per 64 levels. About a dozen dispatches (frames, classify, init, seed, one BFS chunk, five region passes, two pack passes) and one ~0.1 ms round trip remain against a 0.23 ms CPU call. Rejected in wave 10: fused single-workgroup region passes (slower: serializes union-find), seeding inside the first BFS chunk (slower) | HW (round trip); 2-bit seed labels do not help Small (1.4 KB download) |
| Minkowski S (0.9x) | Below 65,536 pairs the CPU path is taken | by design |
| Curvature, normals, voxel (Giant host emit) | Gen1 bytes: curvature 85 MB ≥ 26 ms; normals 213 MB ≈ 72 ms at G x10; voxel 8.7 MB plus a host rebuild | HW (still ≥5x at H/G except as noted) |

### Competitor gaps (feature clears 5x vs CPU but not vs competitor)

| Feature | Gap | Stated cause | Class |
|---|---|---|---|
| Level set vs MeshLib | every gc cell (wave 12: S 0.25-0.36x, M 0.49-0.96x, H 1.4-2.1x, G 2.9-3.3x, G x10 4.1x; go H 8.1x, G 14.1x) | G x10: the link carries 86 MB in about 30 ms after 13 ms of extraction; G x1: extraction and counters about 1.5 ms plus the 8.6 MB transfer about 3.0 ms. Wave 12 measured that a device-to-host copy never overlaps compute on one wgpu queue (kernel 12.5 ms + copy 10.3 ms = 22.6 ms in any order), so speculative per-member copies cannot pay and were not rebuilt. Structural: 3x MeshLib's triangle count (Freudenthal tetrahedra) | ALG (fewer bytes: a smaller encoding decoded from mapped memory, which reads at only 2.9-4.5 GB/s; wave 6 found vertex edge codes cost as much to rebuild as they save) + structural |
| Plane slice vs MeshLib (historical wave 12; go preparation ratios ineligible for full-output comparison) | S/M (wave 12 gc: S 0.2-0.3x, M 0.4-0.9x); gc H 1.6x, H x10 3.3x, G 3.3x (G x10 8.2x passes); go H 2.0x, H x10 4.7x (G 5.8x and G x10 10.9x pass) | Wave 12 folded `scan_blocks` into `scatter` (~2.5 µs of GPU time per slice) and cut the host emit (one-copy readback, pre-allocated segment sources, single-slice finish on the caller, closed-contour linking): gc Giant x1 0.668 -> 0.457 ms, Huge x1 0.289 -> 0.245 ms. What is left at Giant x1 gc is the 0.26 ms go call (~0.11 ms of passes, the rest submit + fence incl. the 138 KB readback) plus ~0.1-0.2 ms of host emit. MeshLib answers Huge x1 in 0.40 ms (0.70 ms in wave 10), so 5x at Huge needs a ~0.08 ms call, below one submit + fence round trip. Rejected in wave 12: shared-memory merge samples (-2.5 µs, FXC 41 -> 64 s), linking on a second pool thread, batch-wide pre-allocation, parallel emit below 32k points; a 256-wide local sort plus a second merge level was costed and not built. Wave 14 (2026-11-15): four completed-output ideas rejected (identical-uniform upload cache, prepared edges v1, four-dispatch prepared edges, readonly-bitset prepared edges: Huge x1 gc +17% against production); prepared-edge compaction is parked (WAVE14_PLANE_SLICE_TRIALS.md). Against MeshLib 3.2.0.29 see "MeshLib 3.2.0.29" below | HW (round-trip floor at H) + ALG |
| Plane split vs Trueform | H/G 1.6-3.8x | 5.3 MB readback (~1.6 ms) + ~70 MB host mesh writing. GPU-assembled meshes would move ~48 MB (~15 ms), so it does not pay. | HW |
| Collision pairs vs Trueform | wave 12, Trueform 0.7.0 in the same holds: S 0.5x, S x10 0.7x, M 1.5x, M x10 1.9x, H 2.1x, H x10 3.4x, G 3.2x, G x10 4.2x (none at 5x; wave 11's 0.9-11.7x divided by the slower 2026-11-07 Trueform run) | Small: one ~0.15 ms submit/fence/map round trip against Trueform's 0.075 ms on 16 threads. Huge/Giant: the GPU walk itself is now the larger part (Giant `cand` lane 0.60 ms, the leafless BVH walk 0.32 ms above the 0.10 ms round-trip floor). Wave 12 recentres far-from-origin data exactly (far Huge 59 -> 0.58 ms) and runs the undecided pairs' exact test beside the certified sort (same-hold medians: H x10 1.19x, G x1 and G x10 1.12x faster). Rejected in wave 12: a cluster-cull pre-pass (Giant -2.5% in the cand lane, Huge worse), `rayon::join` at every size | ALG (not done: a tighter relative margin to cut the 1,682 margin-SAT false positives at Giant, which needs the acceptance audit of every `raw_triangle_contact` path) |
| Two-hop vs Trueform | all gc cells ≤3.2x | Gen1 bytes (above) | HW |
| Repair lean vs Trueform | H 3.7-4.6x | Fresh-mesh upload + download over Gen1 | HW |
| Raycast / refit rays / point projection vs Trueform (x1, Small) | 1.1-4.8x | Round trip. Refit also pays the position upload (Giant 16 MB ≈ 6.5 ms of a 7.5-8.3 ms frame). `update_positions_from_buffer` removes the upload when positions are produced on the GPU (not timed). | HW |
| ICP singles vs Trueform | p2plane 1.4-2.7x, rigid 2.2-4.7x | Latency, ~100 dependent dispatches per run; batches win | HW |
| Cleanup / duplicates vs Trueform (Small) | 0.09-1.0x | ~12 dependent passes, 0.15-0.18 ms minimum against TF's 15-20 µs | HW |
| Area + volume vs Trueform (S, M x1) | 0.06-0.44x | Round trip against a 5 µs Trueform call | HW |
| Minkowski vs Manifold (M) | 2.60x (x1), grouped x10 4.61x (wave 8 depth-first, loaded hold) | "The exact CPU hull is the floor" (~1.7 ms; 5x needs 1.3 ms per call) | ALG (same GPU exact-hull step as convex hull) |
| Simplification vs Trueform | 0.08-0.12x | Sequential exact collapse loop (above) | ALG-capped |

### MeshLib 3.2.0.29 (wave 14 resume, 2026-11-15)

MeshLib published 3.2.0.29 on 2026-11-15. `measure/w14r-meshlib-3.2`
measured Crater at `origin/dev` 06097e14 (no library change) against it,
with MeshLib 3.2.0.3 in the same holds. Ratios are the MeshLib median
divided by the Crater lane's median; below 1x MeshLib is ahead. The host
was loaded (other agents compiling), so only ratios inside a cell are
comparable. These are the cells where MeshLib is ahead, as
[MESHLIB_3_2_COMPARISON.md](MESHLIB_3_2_COMPARISON.md), "MeshLib 3.2.0.29
and the remaining features", states them; the contract differences it
names stay in force.

| Feature (cells measured) | Cells where MeshLib 3.2.0.29 is ahead | Where Crater leads | Notes |
|---|---|---|---|
| Exact Boolean, row 9 (Difference, Union, Intersection; fixed cutter; x1 and x10; 72 lane-cells) | **28 lane-cells.** Every Small lane-cell, x1 and x10: cpu-only 0.65-0.73x, gpu-cpu 0.41-0.45x, gpu-only 0.44-0.48x. Medium x1: cpu-only Difference 0.98x and Intersection 0.95x; gpu-cpu 0.72-0.97x (all three operations); gpu-only Difference 0.95x and Intersection 0.88x. Medium x10: gpu-cpu 0.88-0.94x | The other Medium lane-cells (1.03-1.14x), Huge (cpu-only 2.09-2.37x, gpu-cpu 2.04-2.28x, gpu-only 2.62-3.13x) and Giant (cpu-only 2.99-4.57x, gpu-cpu 3.02-4.83x, gpu-only 4.81-6.95x) | Three lane-cells changed sides, all Medium x1 and within 5% of parity (Difference cpu-only 1.02x -> 0.98x, Union gpu-cpu 1.07x -> 0.97x, Intersection cpu-only 1.00x -> 0.95x). Crater's lead shrank by 2-12% in all 36 Huge and Giant lane-cells; two fell below 5x (Giant x1 Intersection gpu-cpu 5.16x -> 4.83x, Giant x10 Union gpu-only 5.49x -> 4.81x). 3.2.0.29 is 1.00-1.14x faster than 3.2.0.3 (op+export, warm medians); outputs unchanged. A Small/Medium speed-up is under review on `gpu-w14r/exactbool` and is not included |
| Convex hull, row 25 (x1 and x10) | gpu-cpu at Medium, both variants: 0.69x (upload) and 0.71x (resident input) at x1, 0.81x and 0.83x at x10 | cpu-only in every cell (1.04-2.04x); gpu-cpu Small 1.20-1.42x, Huge 1.45-2.06x, Giant 3.84-4.89x | Below 65,536 points the gpu-cpu lanes take the CPU path yet are slower than `cpu-geometry` (2.80 against 1.86 ms at Medium x1); the cause was not investigated. The hull doc's own same-hold run against 3.2.0.3 agrees: Medium 0.71x at x1 and 0.68-0.72x at x10. No cell changed sides between 3.2.0.3 and 3.2.0.29 |
| Plane slice, row 27 (x1 and x10) | Complete slices (gpu-cpu): Small and Medium, x1 and x10, and Huge x1 (0.12-0.66x); Giant x1 is level (1.00x). cpu-only from Medium up: 0.37-0.41x at Medium, 0.04-0.14x at Huge and Giant. gpu-only (preparation only, not a complete slice): 0.15-0.44x at Small x1, Medium x1 and Small x10 | gpu-cpu Huge x10 1.62x and Giant x10 3.73x; cpu-only Small 1.41-1.49x; gpu-only preparation 1.18x at Huge x1, 2.17x at Giant x1, 1.25-6.50x from Medium x10 to Giant x10 | MeshLib returns loops, a lighter contract than the complete `SliceResult`. At Huge x10 and Giant x10 the first MeshLib round of a hold was 28-84% slower than the second, and the ratios carry that spread |
| Level set, row 29 (x1 and x10) | gpu-cpu at Small (0.22x, 0.32x) and Medium (0.44x, 0.84x); gpu-only at Small (0.41x, 0.55x); cpu-only at every size (0.04-0.07x) | gpu-cpu Huge 1.07x and 1.77x, Giant 2.76x and 3.54x; gpu-only from Medium up (1.39-12.6x) | Not the same mesh: Crater triangulates through Freudenthal tetrahedra and emits 3.0x as many triangles as MeshLib's marching cubes over the same active cells |
| Graph geodesic, row 14 (x1 only) | Both GPU lanes at Small (0.16x; the field takes 0.05 ms on the CPU) | cpu-only in every cell (1.44-3.12x); gpu-cpu 4.75x, 15.2x and 29.9x and gpu-only 5.60x, 25.7x and 59.7x at Medium, Huge and Giant | The 3.2 runs go through the Rust binding and include its per-call cost. x10 was measured against 3.2.0.3 only (Small to Huge; Crater ahead in every lane) |
| Unsigned distance grid, row 15 (x1 only) | cpu-only in every cell: 0.44x, 0.33x, 0.23x and 0.20x (Small to Giant) | gpu-cpu 7.68-17.4x and gpu-only 11.9-18.1x in every cell | The cpu-only lane computes exact f64 distances; MeshLib and Crater's GPU lanes return f32 |

Not measured against 3.2.0.29 yet: dihedral segmentation, ICP and
simplification (the comparison doc lists them as still being measured).
The scored own-CPU cells of section 1 do not depend on these ratios.

### Features with no GPU path (not yet attempted)

From FEATURE_OPERATION_INVENTORY.md ("No dedicated GPU API found"):
construction (4), isotropic remeshing (13), binary/self intersection graphs
(15), N-mesh graphs (16), arrangements (17), outer shells (18), per-side
domains (19), interchange (21), reconstruction (25), triangulation (34),
f64 geometry (43). Mesh operations (22) have a resident copy/subset GPU
path but no three-lane 5x screen among the sources reviewed here.
ALL_FEATURE_BENCHMARK_REPORT.md and FEATURE_FULL_SCALE_CAMPAIGN_STATUS.md
are CPU / competitor campaign records. They were not mined for GPU ratios,
because the GPU screens above are newer for every GPU feature.

### Wave 10: branches not merged

These wave-10 branches were held back by review and are not in
`facenormals-group-tmp`; their rows keep the earlier values.

| Branch | Status | Reason (from the wave-10 review) |
|---|---|---|
| `gpu-w10/collision` | improved, held (exactness) | The GPU broad phase still drops real contacts when a mesh's local coordinates are large compared with its extent, so GPU `colliding_pairs` differs from the CPU result. Typical case: UTM-style data, B's mesh around 1e6 in local coordinates with a transform that rotates and translates it back near A. The margin added in 44ceddb2 covers `a_error` and `b_error`, which bound G against the exact inverse; it does not yet cover this case. Row 8 is unchanged. |
| `gpu-w10/icp` | no gain, held (doc error) | The p95 and p99 ratio columns of the new wave-10 table in GPU_POINT_TO_PLANE_ICP_SCREEN.md divide each reference's median (CPU 6.89 / 12.42 / 23.66 ms, Trueform 3.3194 / 6.9699 / 6.0292 ms) by the GPU p95 and p99, while every earlier section divides p95 by p95 and p99 by p99. Row 37 is unchanged. |
| `gpu-w10/exactbool` | no gain | No kept change. Row 9 is unchanged. |

Resolved in wave 11: `gpu-w10/collision` (pushed as `gpu-w9/collision`) is
merged with its f32 magnitude bounds (row 8), and the `gpu-w10/icp` doc
error is fixed and merged through `gpu-w11/icp` (row 37).

### Wave 11: branches not merged

These wave-11 branches were held back by review and are not in
`facenormals-group-tmp`; their rows keep the earlier values.

| Branch | Status | Reason (from the wave-11 review) |
|---|---|---|
| `gpu-w11/exactbool` | improved, held (exactness gate) | The third kept step, 84edf064, breaks an existing gate test in audit mode. It now issues a certified report for sliver poses (`Some(k>0)`) where those poses got a full audit before. With `CRATER_AUDIT_TOPOLOGY_CERTIFICATE=1`, `tests/gpu_boolean.rs` `surface_preview_geometry_equals_the_cpu_result_bit_for_bit` fails on the branch, natively and with webgpu-default, at "far sphere pose 0 Union". Row 9 is unchanged. |
| `gpu-w11/hull` | no gain, held | No net improvement. The branch adds about 1,300 lines, including a 732-line WGSL kernel (`gpu_convex_hull_cells.wgsl`) that FXC/D3D12 cannot compile in useful time, and the new path is slower everywhere it runs: from the branch's own pooled JSON, gpu-full@fine against coarse gpu-full is 1.76x slower at Huge x1 (24.6 / 14.0 ms) and 2.01x at Huge x10 (293.8 / 146.5 ms). Row 25 is unchanged. |
| `gpu-w11/level-set` | improved, held (wasm32 overflow) | The new streaming slice plan in `GpuResidentLevelSet::download_all` (`gpu_level_set.rs`) computes `vertex_count * slice / slices`, `vertex_count * (slice + 1) / slices` and `triangle_count * slice / slices` in `usize`, which is 32 bits on wasm32 and wraps in release builds, so the slice bounds go wrong once a product passes 2^32 (outputs of millions of vertices). The reviewer replays the plan with 32-bit wrapping in `scratch-w11review-levelset/plan32.py`. Row 29 is unchanged. |

Resolved in wave 12: `gpu-w11/exactbool` is merged (the certified
sliver-pose report now recounts degenerate triangles and sums the volume
in triangle order, so it equals the full audit bit for bit, and the
audit-mode `gpu_boolean` gate passes; EXACT_BOOLEAN_DESIGN.md §20, row
9), and `gpu-w11/level-set` is merged (slice bounds in u64 through
`slice_bound`, unit-tested up to `u32::MAX` elements; row 29).

### Wave 12: branches not merged

Seven of the eight wave-12 branches merged without conflicts and passed
the combined gates (top of this page). One is held:

| Branch | Status | Reason (integration gates) |
|---|---|---|
| `gpu-w12/icp` (cf0b8a6a) | improved, held (D3D12 WARP crash) | The branch's measured gain stands (Small -16.5 to -16.8% in every lane, bit-identical screen dumps; GPU_POINT_TO_PLANE_ICP_SCREEN.md, "Pooled replay with a deferred dispatch (2026-11-09, wave 12)"), and every gate the branch ran passes on the merged tree, including `gpu_registration_dx12` (FXC compiles every entry point incl. `plane_normals_deferred`, 319 s) and `gpu_point_to_plane_registration_dx12` on the 4090's D3D12 adapter (228 s, the branch's iteration counts and transforms). But that test's default backend list also runs WARP (`dx12,dx12-warp`), which the branch skipped. On the merged tree the WARP half ends the process with an access violation (exit 0xc0000005) after about 231 s, before the scale-1 result, twice: in the full dx12 run and alone (`CRATER_DX12_TEST_BACKENDS=dx12-warp`). The base 6141a9e9's binary of the same test, built and run alone the same way, ran 600 s on WARP without crashing (stopped by the time cap; wave 8 measured 32 minutes for both adapters). About 231 s matches the new pooled `plane_normals` FXC compile (221 s), so WARP most likely fails on the compiled pool kernel. A browser on Windows without a hardware adapter can fall back to WARP, so this is a regression of an existing test, not a WARP slowness. Logs: `results/2026-11-09-windows-w12-integration/run1-with-icp/`. Row 37 is unchanged. To ship: find the WARP fault (a smaller pool kernel, or the pool only where the adapter is not WARP, with the per-sample path kept there) and run the WARP half to the end. |

### Wave 13: Slice preparation and hull rejection scope

The retained Slice change adds deferred record staging for resident active-list
consumers. It does not expose complete drawable contours or establish a new
full-slice competitor lead. Fresh capacity-free integration gates and their
GPU-provenance limits are recorded in the Slice integration report.
The eight-cell source comparison, unchanged full-output controls and unresolved
Small p99 inversion remain in [the Slice record](GPU_PLANE_SLICE_SCREEN.md#final-acceptance-results).
The historical timing cells and 39/52 count above are unchanged.

The approved `gpu-w13/hull` archive is included as rejection evidence only.
Serial insertion and per-insertion dispatch prototypes failed the cost gate;
nearest-neighbor facets and edge-frontier gift wrapping failed exact canonical
hull coverage. No production hull kernel was retained. Prototype timings
exclude host completion and do not establish a complete GPU-only hull-output
lane. See the hull record
and its linked archive. Convex-hull and Minkowski timing cells remain unchanged.

### Wave 14 resume: docs only, held or under review

Merged into `dev` on 2026-11-16: `gpu-w14r/icp-prep` (code: row 37),
`measure/w14r-meshlib-3.2` and `gpu-w14r/plane-slice-readonly` (both
evidence only, nothing under `crates/`). The rest:

| Branch | Status | What is on `dev` |
|---|---|---|
| `gpu-w13/icp` (bbc0fabc) | held; two-body replay diagnostic rejected (WARP crash, 74-106 s FXC pipeline) | The doc section and `results/2026-11-15-windows-w14r-icp/` only. The wave-12 pooled kernel e9ba8406 is not on `dev`; row 37's cells are unchanged by it |
| `gpu-w14r/hull` (79a1f604) | measured, not merged (about 4% at Giant only, never measured against dev, withdrawn) | GPU_EXACT_HULL_KERNEL_DESIGN_V2.md, the dated section of GPU_CONVEX_HULL_SCREEN.md and `results/2026-11-15-windows-w14r-hull/` only. No tight-cells code; row 25 unchanged |
| `gpu-w14r/exactbool` | under review | Nothing. Row 9 does not include its Small/Medium speed-up |
| `gpu-w15/*`, `measure/w15-*` | in progress or under review | Nothing |

## 3. Top 5 next optimizations (ranked by expected payoff)

Updated for wave 12. Offset's Huge cells (old item 3) now clear 5x; the
point-to-plane ICP step (old item 4) was built and measured (Small -16.5%)
but is held for a D3D12 WARP crash; level set's speculative copies (old
item 5) were measured not to pay on one wgpu queue.

1. **Exact Boolean: a GPU split with the same exact constrained
   triangulation** (EXACT_BOOLEAN_DESIGN.md §20 "What remains", §15/§16).
   This is the flagship operation. Wave 12 merged the wave-11 critical-path
   work with an exact sliver-pose recount (gpu-only 1.12-1.58x vs cpu-only
   from Medium up, 46 of 48 same-hold round pairs faster, every lane ahead
   of Trueform and MeshLib). The host exact core is still 56-66% of every
   lane's call: the split first (expansion-arithmetic orientation,
   bit-identical vertex order, a multi-wave piece), then the bake and the
   GPU packed selection from a resident `face_cluster` array.
2. **GPU exact convex-hull kernel** (GPU_CONVEX_HULL_SCREEN.md). One kernel
   addresses two rows. Convex hull is at 1.0-2.9x, and Minkowski's Medium
   floor against Manifold is the same exact CPU hull (GPU_MINKOWSKI_SCREEN.md
   "5x verdict"). Both docs say nothing else can move. Wave 11's
   `gpu-w11/hull` attempt (a 732-line cell kernel) was slower everywhere
   it ran and FXC cannot compile it in useful time; it is held, so the
   design in GPU_EXACT_HULL_KERNEL_DESIGN.md §4 is still the open step.
3. **Full repair at Huge** (GPU_REPAIR_SCREEN.md, wave 12 "Not attempted
   (next steps)"). The flat provenance report and the GPU stitch remap
   took Giant to 5.45-5.99x and past the Trueform composite (1.36-1.64x);
   Huge sits at 3.96-4.02x (0.74-0.76x Trueform). Next: trace Huge (not
   done in wave 12), rebuild the stitch's per-vertex `VertexSource` as a
   copy of the unchanged ranges, and cut the four diagnoses' fixed upload,
   submit and readback costs.
4. **Collision pairs vs Trueform** (GPU_COLLISION_PAIRS_SCREEN.md, wave 12
   "Rejected or not done"). With Trueform re-run in the same holds, no cell
   reaches 5x (H 2.1-3.4x, G 3.2-4.2x). The GPU walk is the larger part at
   Giant (leafless walk 0.32 ms above the round-trip floor), and a cluster
   cull did not pay. Named step: a tighter relative margin to cut the 1,682
   margin-SAT false positives at Giant, which first needs the acceptance
   audit of every `raw_triangle_contact` path.
5. **Point-to-plane ICP: make the wave-12 pooled replay WARP-safe**
   (`gpu-w12/icp`, section 2 "Wave 12: branches not merged";
   GPU_POINT_TO_PLANE_ICP_SCREEN.md, wave 12). The pool with a deferred
   fallback dispatch is FXC-legal and measured Small -16.5% (3.4x vs the
   CPU), bit-identical, but `gpu_point_to_plane_registration_dx12` crashes
   on WARP with it. Find the fault (a smaller pool kernel, or the
   per-sample kernel on WARP adapters) and run the WARP half to the end;
   then the deferred replay inside the next kernel would save the fourth
   dependent dispatch on Medium/Huge.

Deliberately not on the list:

- The transfer-bound rows: two-hop neighborhoods, surface sampling, kNN
  emit and plane split H/G. Their docs show the Gen1 floor is above the 5x
  budget on this host.
- Simplification, which the doc shows is capped near 1.05x by the
  sequential exact loop.
- Area + volume, which is ALU-bound with a 3.7x memory floor against the
  structured f32 CPU.
- Level set vs MeshLib: wave 12 showed a copy never overlaps compute on
  one wgpu queue, so the Giant x10 gap (4.1x) needs fewer bytes on a link
  whose mapped reads are slow (2.9-4.5 GB/s); no concrete step is named.

## 4. Quiet-host re-measure (2026-11-09)

The campaign agents had finished, so the cells that were measured at
60-100% host CPU load were timed again at `origin/facenormals-group-tmp`
9574ec6e (no source change; release builds of the five screens from that
tree). Every timed process ran inside the GPU lock, after a CPU-load gate:
the mean of a 30-s window (7 samples, 5 s apart, `typeperf`) had to be
below 15%. The host was not idle: the WSL VM and the site agents' browser
holds kept a 10-25% background, with bursts to 77%, so many gate windows
failed and the queue waited for the next quiet window. Each hold log
records its gate windows and the load right after every process
(`results/2026-11-09-windows-quiet-remeasure/*/hold-*.log`); the load
after a process includes that process's own tail and other agents'
work, so values of 15-50% appear there. Holds lasted 1-3 min, at least
90 s apart. Raw JSON, logs and the scripts are in
`results/2026-11-09-windows-quiet-remeasure/`.

Format: one-hit / median / p95 / p99 in ms, and the sample count n. When
n is below 100, p99 is the largest sample (marked "max"); at n = 100-499
it is the 2nd-5th largest. Ratios are CPU divided by GPU at the same
statistic. The lane-selection rule of each feature's doc is kept: repair
takes the round with the lower median of each lane (wave 7/10 rule); ICP
takes the worse GPU round against the better CPU round (its matrix rule);
hull pools both lane orders (raw samples are in the JSON); Boolean has one
process per lane.

### Repair, diagnose (row 50): Huge and Giant, x1 and x10

`repair-gpu-screen SCALE COPIES 500 diagnose`, Trueform composite
(`trueform_repair_screen`, 16 threads, same OBJ fixtures) in the same
hold. Holds: Huge 00:02:49-00:04:18Z, Giant x10 00:20:02-00:21:32Z,
Giant x1 00:57:13-00:58:24Z. Every run compared the last call of every
lane with `diagnose_mesh_repair` and exited 0; the Trueform counts equal
the earlier runs (`[1060,14,28,8]` Huge, `[2340,14,28,8]` Giant).

| cell | cpu-only | gpu-only | gpu-cpu (per mesh) | Trueform | gpu-cpu vs CPU (med / p95 / p99) | gpu-cpu vs TF (med / p95 / p99) | gpu-only vs CPU (med) |
|---|---|---|---|---|---|---|---|
| Huge x1 | 30.7 / 28.4 / 32.2 / 36.7 (n 279) | 27.9 / 0.970 / 1.04 / 1.15 (500) | 6.08 / 6.37 / 6.91 / 7.79 (500; other round 7.87 median) | 9.28 / 10.1 / 11.4 / 12.0 (500) | **4.5 / 4.7 / 4.7 ~** | 1.6 / 1.6 / 1.5 | 29.3 |
| Huge x10 | 284 / 284 / 296 / 297 max (28) | 236 / 8.97 / 9.11 / 10.6 (500) | 59.4 / 59.6 / 65.7 / 70.2 (126; 5.96) | 107 / 107 / 115 / 119 max (40) | **4.8 / 4.5 / 4.2 ~** | 1.8 / 1.8 / 1.7 | 31.7 |
| Giant x1 | 161 / 150 / 170 / 175 max (78) | 133 / 7.24 / 7.40 / 8.02 (500) | 29.5 / 31.7 / 33.9 / 34.2 (365; other round 34.5) | 36.6 / 40.5 / 44.2 / 46.5 (200) | **4.7 / 5.0 / 5.1 ~** | 1.3 / 1.3 / 1.4 | 20.7 |
| Giant x10 | 1515 / 1499 / 1565 / 1565 max (9) | 345 / 72.4 / 74.0 / 80.0 (159) | 293 / 315 / 335 / 340 max (38; 31.5) | 418 / 397 / 430 / 430 max (12) | **4.8 / 4.7 / 4.6 ~** | 1.3 / 1.3 / 1.3 | 20.7 |

**Reading.** On the quiet host the CPU lane is 1.3-1.7x faster than in
the wave-8 hold (Huge x1 28.4 vs 48.2 ms, Giant x1 150 vs 241 ms, Giant
x10 1499 vs 1939 ms), and the GPU lanes are also faster (Huge x1 gc 6.37
vs 7.77 ms, Giant x1 31.7 vs 34.3 ms). The Huge/Giant cells settle at
**4.5-4.8x** at the median, below the 5x line; the wave-8 values of
5.2-7.0x came from the loaded CPU lane. gpu-only stays at 20-32x, so the
gap is the host side of lane 2: the Gen1 upload of positions and
triangles (Huge x1 about 3.6 ms) and the serial host f64 sums, which stay
in source order for bit-exactness. vs Trueform: 1.3-1.8x at every cell.

### Exact Boolean (row 9): Giant x10, three lanes

`boolean-three-lane-screen run --scale giant --cutter fixed --copies 10
--op difference --lane LANE --iterations 60 --warmups 3 --audits 1`, one
process per lane, hold 00:24:27-00:25:29Z. 60 timed calls per lane over
the moving-cutter pose schedule, so p99 is the largest call.

| lane | one-hit | median | p95 | p99 (max) | vs cpu-only (med / p95 / p99) | Trueform / lane (med) | MeshLib / lane (med) |
|---|---|---|---|---|---|---|---|
| cpu-only | 236.3 | 237.9 | 345.0 | 384.4 | 1.00 | 3.9 | 7.3 |
| gpu-cpu | 263.5 | 243.1 | 330.5 | 345.5 | 0.98 / 1.04 / 1.11 | 3.8 | 7.1 |
| gpu-only | 130.0 | 174.1 | 233.1 | 237.9 | **1.37 / 1.48 / 1.62** | **5.3** | 9.9 |

Competitor medians are the 2026-11-07 boolbench run on the same poses
(EXACT_BOOLEAN_DESIGN.md §10: Trueform 928.2 ms, MeshLib 1730.6 ms per
x10 call). Output triangles 2,235,576-2,251,304 in every lane,
`materialize_mismatches` 0.

**Hashes.** With `CRATER_SCREEN_HASH=1` (4 iterations, 5 audits,
gpu-only audits and materializes every call), all three lanes hash the
same 50 outputs, and the hashes equal the wave-8 after-build hashes
(`gpu-w8/exactbool` 05ee7235, `results/2026-11-08-windows-w8-exactbool/hash/v1-*-giant-x10-difference.json`)
in every lane; `materialize_mismatches` 0 (`boolean/hash-compare.json`).

### Point-to-plane ICP (row 37): Huge x10, Huge x1, Giant x1

`point-to-plane-icp-gpu-screen SCALE COPIES SAMPLES 4096 WARMUPS` (100 /
300 / 300 samples per round, two lane orders), every cell 11 iterations,
ConvergedStep; every lane's last call agreed with the CPU transform within
1e-4. Holds 00:28:23-00:29:47Z (Huge) and 01:00:44-01:02:05Z (Giant).
Trueform is the 2026-11-07 run (`results/2026-11-07-windows-icp/tf-plane-*.json`).

| cell | cpu-only | gpu-only | gpu-cpu | gpu-cpu, batch | gc vs CPU (med / p95 / p99) | batch vs CPU (med / p95 / p99) | gc vs TF (med / p95 / p99) | batch vs TF (med) |
|---|---|---|---|---|---|---|---|---|
| Huge x10 | 146 / 155 / 176 / 182 (100) | 29.6 / 29.7 / 30.6 / 32.0 | 29.9 / 29.7 / 30.9 / 31.6 | 8.78 / 8.76 / 8.83 / 9.78 | **5.2 / 5.7 / 5.8 ✓** | 17.7 / 19.9 / 18.6 | 2.1 / 2.9 / 2.8 | 7.0 |
| Huge x1 | 16.3 / 15.3 / 18.6 / 19.8 (300) | 2.81 / 2.80 / 2.84 / 3.40 | 2.78 / 2.80 / 2.93 / 6.20 | - | **5.5 / 6.3 / 3.2 ✓** | - | 2.2 / 2.4 / 1.2 | - |
| Giant x1 | 34.6 / 31.6 / 38.2 / 41.8 (300) | 3.59 / 3.55 / 3.59 / 3.70 | 3.57 / 3.57 / 3.60 / 4.05 (round-0 one-hit 86.6: first readback mapping) | - | **8.9 / 10.6 / 10.3 ✓** | - | 3.1 / 5.4 / 5.0 | - |

**Reading.** Huge x10 now has a CPU lane in the same hold: 5.2x per call
(the earlier matrix had 4.3x before the pipelined submission and chunks of
4); the batch is 17.7x. Huge x1 is 5.5x at the median, and its p99 (3.2x)
is one 6.2 ms stall in 300 samples. Giant x1 is 8.9x (earlier matrix 6.6x
against a slower GPU path). Against Trueform the singles stay at 2-3x at
the median; the batches are 7x.

### Convex hull (row 25): Small/Medium and the cpu-only lanes

`hull-gpu-screen SCALE COPIES SAMPLES` with all five lanes, two lane
orders; samples per round 500 (Small), 300 / 100 (Medium x1 / x10), 100 /
20 (Huge x1 / x10), 40 (Giant x1). The table pools both rounds (n is the
pooled count), so these p99 are true p99 except Huge x10 and Giant x1
(max). One-hit is the first call of round 0. Holds 01:19:17-01:20:22Z
(Small, Medium) and 01:26:52-01:28:35Z (Huge, Giant x1). The last call of
every lane equalled `convex_hull_3d`. Small and Medium are below the
65,536-point GPU threshold, so their GPU lanes run the CPU path, as
designed. MeshLib is the 2026-11-07 matrix run (Small 0.196 ms, Medium
2.643 ms, Huge 36.3 ms, Giant 208.0 ms; Giant paired holds 178-188 ms).

| cell | cpu-full (cpu-only) | cpu-geometry (cpu-only) | gpu-full (gpu-cpu) | gpu-asset-geometry (gpu-cpu) | gpu-full vs cpu-full (med / p95 / p99) | asset vs cpu-full (med / p95 / p99) | asset vs MeshLib (med) |
|---|---|---|---|---|---|---|---|
| Small x1 | 0.166 / 0.093 / 0.099 / 0.113 (1000) | 0.086 / 0.065 / 0.121 / 0.149 | 0.143 / 0.094 / 0.106 / 0.148 | 0.121 / 0.096 / 0.120 / 0.125 | 0.99 / 0.93 / 0.76 ✗ (CPU path) | 0.97 / 0.83 / 0.90 | 2.0 |
| Small x10 | 1.36 / 0.952 / 1.33 / 1.76 (1000) | 0.877 / 0.664 / 0.714 / 1.07 | 1.35 / 0.992 / 1.56 / 1.66 | 1.01 / 0.969 / 1.03 / 1.20 | 0.96 / 0.85 / 1.06 ✗ (CPU path) | 0.98 / 1.29 / 1.47 | 2.0 (10 x x1) |
| Medium x1 | 2.80 / 2.62 / 3.09 / 3.69 (600) | 1.76 / 1.73 / 2.11 / 2.50 | 2.73 / 2.60 / 3.10 / 3.31 | 2.63 / 2.60 / 3.17 / 4.14 | 1.01 / 1.00 / 1.11 ✗ (CPU path) | 1.01 / 0.97 / 0.89 | 1.02 |
| Medium x10 | 28.6 / 26.1 / 30.1 / 32.0 (200) | 18.8 / 17.0 / 18.8 / 20.1 | 29.2 / 26.2 / 29.3 / 33.4 | 28.1 / 26.3 / 27.8 / 29.4 | 1.00 / 1.03 / 0.96 ✗ (CPU path) | 0.99 / 1.08 / 1.09 | 1.00 (10 x x1) |
| Huge x1 | 23.9 / 22.3 / 27.0 / 29.6 (200) | 20.5 / 18.0 / 21.2 / 23.0 | 15.2 / 17.1 / 19.9 / 21.8 | 16.1 / 17.8 / 20.8 / 22.2 | 1.30 / 1.36 / 1.36 ✗ | **1.25 / 1.30 / 1.33 ✗** | 2.0 |
| Huge x10 | 266 / 223 / 242 / 261 max (40) | 212 / 185 / 197 / 200 | 168 / 166 / 184 / 193 | 148 / 148 / 155 / 163 | 1.34 / 1.32 / 1.35 ✗ | **1.51 / 1.56 / 1.60 ✗** | 2.5 (10 x x1) |
| Giant x1 | 109 / 105 / 119 / 130 max (80) | 82.5 / 85.6 / 109 / 142 | 173 / 34.5 / 42.2 / 52.4 | 38.2 / 27.3 / 31.4 / 45.6 | 3.04 / 2.82 / 2.48 ~ | **3.85 / 3.79 / 2.85 ~** | 7.6 (paired 178-188 ms: 6.5-6.9) |

### Full repair (row 49): every cell on the merged tree, including Giant x10

`repair-gpu-screen SCALE COPIES SAMPLES repair` (cpu-only and gpu-cpu in
one process, two lane orders; the round with the lower median is shown)
and the Trueform composite `trueform_repair_screen ... repair` (cleaned
mesh plus boundary paths: no stitch, no fill, no report, so not an
equivalent workload) re-run in the same holds. Holds 01:50:50-01:51:58Z
(Giant x10), 02:00:12-02:01:02Z (Huge, Giant x1), 02:04:48-02:05:40Z
(Small, Medium), 02:12:44-02:13:15Z (Huge x10). Every run checked the last call of every lane against
`repair_mesh` and exited 0 (`repaired: F 2651912 stitch Accepted fills 16
removed 8` at Giant). Full repair has no gpu-only lane: its output is born
on the host.

| cell | cpu-only | gpu-cpu (per mesh) | Trueform composite | gc vs CPU (med / p95 / p99) | gc vs TF (med) | wave 10 gc vs CPU (med) |
|---|---|---|---|---|---|---|
| Small x1 | 2.78 / 2.48 / 2.90 / 3.12 (600) | 5.55 / 1.72 / 2.13 / 2.51 (600; other round 1.87) | 0.531 / 0.179 / 0.206 / 0.226 (500) | 1.44 / 1.36 / 1.24 ✗ | 0.10 | 1.4 |
| Small x10 | 23.3 / 23.7 / 25.0 / 25.7 (100) | 23.8 / 19.8 / 21.8 / 22.3 (100; 1.98) | not re-run (wave 3: 2.95) | 1.20 / 1.15 / 1.15 ✗ | 0.15 (wave-3 TF) | 1.1 |
| Medium x1 | 14.5 / 13.4 / 14.5 / 14.8 (100) | 7.12 / 6.09 / 6.87 / 7.22 (100) | 2.93 / 1.60 / 1.80 / 1.98 (200) | 2.20 / 2.11 / 2.05 ~ | 0.26 | 2.4 |
| Medium x10 | 147 / 138 / 150 / 159 max (30) | 84.2 / 59.4 / 64.0 / 64.2 max (30; 5.94) | not re-run (wave 3: 19.8) | 2.32 / 2.34 / 2.48 ~ | 0.33 (wave-3 TF) | 2.1 |
| Huge x1 | 153 / 148 / 160 / 171 max (30) | 54.5 / 52.8 / 60.2 / 61.8 max (30) | 30.0 / 23.6 / 28.5 / 30.6 max (50) | 2.80 / 2.66 / 2.77 ~ | 0.45 | 2.8 |
| Huge x10 | 1498 / 1458 / 1501 / 1501 max (5) | 604 / 550 / 569 / 569 max (5; 55.0; other round 567) | 242 / 238 / 251 / 251 max (5) | 2.65 / 2.64 / 2.64 ~ | 0.43 | 3.4 (heavy load) |
| Giant x1 | 788 / 763 / 855 / 855 max (8) | 309 / 311 / 332 / 332 max (8; other round 313) | 197 / 185 / 204 / 204 max (10) | **2.45 / 2.58 / 2.58 ~** | **0.60** | 3.5 |
| Giant x10 | 8383 / 8258 / 8383 / 8383 max (3) | 3484 / 2529 / 2678 / 2678 max (3; 253; other round 2591) | 1528 / 1651 / 1716 / 1716 max (3) | **3.27 / 3.13 / 3.13 ~** | **0.65** | 4.0 |

**Reading.** Full repair stays at 1.2-3.3x the CPU (Huge x10 2.65x). The quiet re-measure
does not reproduce wave 10's best Giant rounds: Giant x1 gc 311 ms here
against 233 ms in wave-10 hold 6, Giant x10 2529 ms against 2025 ms (one
timed iteration), while the CPU lane is about the same (763 vs 826 ms,
8258 vs 8197 ms). So the Giant cells fall from 3.5x / 4.0x to 2.45x /
3.27x. The Trueform composite, re-run here on a quiet host, is faster
than the wave-3 run the scorecard used (Giant x1 185 vs 312 ms, Giant x10
1651 vs 2630 ms, Huge x1 23.6 vs 32.6 ms, Huge x10 238 vs 577 ms), so the "Giant beats the
Trueform composite 1.30-1.34x" reading of wave 10 does not hold:
gc is 0.60x (Giant x1) and 0.65x (Giant x10) of that (non-equivalent)
composite.

### Oriented bounds (row 24): cpu-only with more samples, gpu-cpu on the quiet host

`oriented-bounds-gpu-screen` with `CRATER_SCREEN_LANES=cpu
OBB_ROUNDS=1` (cpu-only, 16 Rayon threads, one-hit plus 12 calls, hold
01:56:40-01:58:20Z) and `CRATER_SCREEN_LANES=gpu` (gpu-cpu, 500
samples per x1 round in both orders, 150 for Huge x10; hold
02:02:46-02:03:05Z). The CPU box written by the cpu-only process equals
the wave-9 reference text (`obb/huge.ref`), every GPU process checked its
first box bit for bit against the CPU reference
(`reference_bit_checked_against_cpu: true`) and the last call of every
round by `==` and `Debug` text (`last_call_bit_equal: true`); 2 of 61,680
(Huge) and 2 of 285,378 (Giant) frames go to the exact CPU finish.

| cell | cpu-only | gpu-cpu (slower round) | cold first call (CPU / GPU) | gc vs CPU (med / p95 / p99) |
|---|---|---|---|---|
| Huge x1 | 7221 / 7257 / 7405 / 7405 max (12) | 0.615 / 0.597 / 0.662 / 0.855 (500; other order 0.590) | 7221 / 52.8 (137x) | **12,160 / 11,190 / 8,660 ✓** |
| Huge x10 | 10 x the x1 call: 72,570 (median) | 6.11 / 6.24 / 7.21 / 7.67 (150) | - | 11,630 / 10,270 / 9,650 ✓ |
| Giant x1 | not re-run (wave 9, loaded: 294,247, one call) | 1.57 / 1.54 / 1.74 / 1.91 (500; other order 1.44) | - / 234 | not computed (CPU pending) |

**Reading.** The quiet Huge CPU call takes 7.26 s (wave 9 at 82-100% load:
9.76 s with 3 samples; the 2026-10-10 reference of about 3.5 s is not
reproduced on this tree). The quiet GPU lane is 7-11x faster than in the
wave-9 hold (Huge x1 0.60 vs 4.4-6.7 ms, Giant x1 1.5 vs 3.5-3.8 ms), and
its tails are 0.86-1.9 ms instead of 70-200 ms, so the Huge ratios rise to
8,660-12,160x. A quiet Giant cpu-only lane (several minutes per call) did
not fit before the deadline.

### Still pending after this re-measure

- **Oriented bounds Giant x1 cpu-only** on the quiet host (several
  minutes per call; the Giant cells keep the wave-9 loaded CPU value). A
  first Huge attempt with 25 calls hit the 170-s process limit and gave no
  timing; the 12-call rerun above replaced it.
- **Convex hull Giant x10** (row 25 keeps the wave-8 loaded value): its
  hold did not get a quiet gate window before the 02:25Z cut-off.
- **Point-to-plane ICP Giant x10** (preparing ten Giant surfaces exceeds
  a lock hold).
- **Repair diagnose Small/Medium** were not re-run (their wave-8 CPU lane
  was also loaded; their GPU path is round-trip bound).
- No source changed, so no gate was re-run: the tree is 9574ec6e, whose
  source equals the wave-10 merge 957b76c4 that passed every gate. Every
  timed process checked its own result against the CPU definition (repair
  field for field, Boolean per-pose hashes, ICP transform within 1e-4 with
  the same termination, hull equal to `convex_hull_3d`, oriented bounds
  bit for bit) and exited 0.

## Caveats

- The signed EvenOdd rows predate the exact-sign change. The re-measure is
  in GPU_EXACT_CONTAINMENT.md, which was not reviewed for this page.
- Older docs superseded by the 2026-11-07 matrices were not used for
  scoring. These are GPU_QUERY_TRUEFORM_RESIDENT_COMPARISON.md (2026-10-09),
  GPU_SIGNED_DISTANCE_SCREEN.md (2026-10-09) and the rejected GPU_RAY_*
  micro-screens. The *_10K_COMPARISON.md CPU-only long runs were not used
  either.
- CPU-only comparisons that remain open:
  - Raycast vs Trueform, Small: the gap is not closed at p99 (0.89x)
    (RAYCAST_CURRENT_TRUEFORM_COMPARISON.md).
  - Proximity cube/sphere vs MeshLib (PROXIMITY_CURRENT_NATIVE_COMPARISON.md).
  - Simplification vs MeshLib: MeshLib is 1.35-2.15x faster
    (SIMPLIFICATION_*_COMPARISON.md).
  - Point-cloud closest vs MeshLib, Small: 0.96-0.97x median
    (POINTCLOUD_SMALL_10K_COMPARISON.md).

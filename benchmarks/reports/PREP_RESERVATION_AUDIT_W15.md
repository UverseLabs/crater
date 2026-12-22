# Reservation audit of prepared structures (2026-11-16, wave 15)

Branch `gpu-w15/prep-reservations`, from `gpu-w14r/icp-prep` `4c9314fd`. Raw
data, scripts and logs:
results/2026-11-16-windows-w15-prep-reservations.

The ICP surface tree reserved too few nodes and then grew one node at a
time, which cost 49 s at Giant
([GPU_POINT_TO_PLANE_ICP_SCREEN.md](GPU_POINT_TO_PLANE_ICP_SCREEN.md), wave
14 resume). This audit looked for the same bug class in every prepared or
acceleration structure of `crates/crater/src`. It found two more
instances and fixed both. CPU code only; every built structure is
bit-identical.

| Entry point | What grew | Giant before | Giant after |
|---|---|---:|---:|
| `PreparedRegistrationPointCloud::new` (soft-kNN ICP, Chamfer, cloud-to-cloud alignment) | the point tree's nodes, one node per `try_reserve_exact(1)` | 4.2 s | 163 ms |
| `import_mesh` of a PLY file, binary and ASCII | the face-corner array, one face per `try_reserve_exact(count)` | 36.4 s | 499 ms |

## The bug class

A vector that is short of its final size and then grows by an **exact**
amount on every push (`try_reserve_exact(1)`, or `try_reserve_exact(n)` per
item) reallocates on every call. On this host each reallocation that
crosses a 4 KiB page copies the whole array, so the cost grows with the
square of the size. `Vec::push` and `try_reserve` do not have this problem:
they grow geometrically, and an under-estimate costs at most a few copies.

## How the audit was done

- **Static.** All 236 `reserve_exact` call sites of the library were
  listed. Those inside a loop or a recursive builder, and those whose
  vector outlives the call (a `self` field or a `&mut Vec` parameter),
  were read by hand (`scripts/triage.py`, `scripts/triage2.py`).
- **Measured.** `prep-cold-screen STRUCTURE SCALE REPEATS` (new bench
  binary) builds one of 31 structures on the ICP screens' fixture in a
  fresh process and reports the first construction's time and page-fault
  count. Every structure ran on the branch base at Small, Medium, 589,696
  triangles and Giant, and after the fixes at Huge and Giant. A structure
  with this bug shows time and page faults per triangle rising with size;
  the page-fault count does not depend on host load.

## Findings

**Fixed: `PreparedRegistrationPointCloud`.** Its constructor reserved
`2 * ceil(n / 16) - 1` nodes, the count for leaves packed to 16 points. The
builder halves at the median, so leaves hold 8 to 16 points and the tree
has up to twice as many nodes. Every node past the reservation grew the
array by one. The constructor now reserves the tree's exact node count, the
closed form of the surface tree with a leaf size of 16
(`median_split_node_capacity`). The workspace-limit check keeps its old
accounting, so the same inputs are accepted and rejected as before.

**Fixed: PLY import.** `import_ply` never reserved its face-corner array
and called `try_reserve_exact(count)` for every face. It now reserves three
corners per face before the first record, when the working-set limit admits
them (the face array was already reserved that way). Polygons' extra
corners grow geometrically while the limit admits the doubled capacity, and
exactly as before otherwise. The spare capacity is returned before the
import report takes the vector. Limits, errors and results are unchanged.

**Not this bug:**

- `PreparedDistanceMesh` and the query BVH's median builder (`bvh.rs`)
  reserve the next power of two of the leaf estimate, an upper bound.
  `PreparedProximityMesh` reserves the exact count already.
- The Boolean's `reserve_exact` calls in loops (`boolean_program.rs`,
  `arrangement.rs`, `intersection.rs`, `triangulation.rs`) each fill a new
  vector once. Nothing to hand over.
- `curvature.rs` grows a per-vertex scratch list by one, but the scratch is
  reused across vertices and holds one neighbourhood.
- The text mesh writer, `offset.rs`'s bounded push and the wasm raycast
  batch grow geometrically or reserve once.

**Mild, not changed.** These under-reserve but grow geometrically, so they
cost one or two extra copies and no more: the point-cloud bounds tree
(`pointcloud.rs`, reserves leaves only), `MeshProjectionTreeF64`
(`pointcloud.rs`, packed-leaf estimate, then `into_boxed_slice`), and
builders that start from an empty `Vec`. None shows superlinear time or
page faults below.

## Before and after

Baseline is the branch base with the same bench binary; candidate is this
branch. Each sample is a fresh process; builds interleaved B C C B in the
same lock holds. The whole-state SHA-256 is of the `{:?}` text of the
complete result (the prepared cloud; the imported mesh with its report).

| Structure | Size (elements) | Baseline one-hit ms: median (min to max), n | Candidate one-hit ms: median (min to max), n | Baseline / candidate | Page faults, first construction: baseline, candidate | Whole-state SHA-256 equal |
|---|---|---:|---:|---:|---:|---|
| `PreparedRegistrationPointCloud::new` | Small (482 points) | 0.031 (0.031 to 0.031), 4 | 0.037 (0.029 to 0.041), 4 | 0.8× | 9, 11 | yes |
| `PreparedRegistrationPointCloud::new` | Medium (15,202 points) | 1.167 (1.000 to 1.349), 4 | 1.189 (1.052 to 1.366), 4 | 1.0× | 142, 146 | yes |
| `PreparedRegistrationPointCloud::new` | Huge (261,634 points) | 28.80 (26.45 to 31.15), 2 | 29.38 (27.30 to 31.47), 2 | 1.0× | 2,830, 2,320 | yes |
| `PreparedRegistrationPointCloud::new` | 544×543 sphere (294,850 points) | 282.2 (253.6 to 310.8), 2 | 29.46 (27.48 to 31.45), 2 | 9.6× | 362,848, 3,056 | yes |
| `PreparedRegistrationPointCloud::new` | Giant (1,325,954 points) | 4,165 (3,550 to 4,779), 2 | 162.7 (152.3 to 173.1), 2 | 25.6× | 5,060,830, 13,200 | yes |
| `import_mesh`, binary PLY | Small (960 triangles) | 0.248 (0.239 to 0.255), 4 | 0.223 (0.208 to 0.226), 4 | 1.1× | 65, 67 | yes |
| `import_mesh`, binary PLY | Medium (30,400 triangles) | 6.446 (5.972 to 8.207), 4 | 5.024 (4.658 to 6.229), 4 | 1.3× | 1,375, 1,264 | yes |
| `import_mesh`, binary PLY | Huge (523,264 triangles) | 1,010 (915.7 to 1,104), 2 | 87.78 (83.89 to 91.67), 2 | 11.5× | 1,168,956, 21,608 | yes |
| `import_mesh`, binary PLY | 544×543 sphere (589,696 triangles) | 1,037 (1,036 to 1,039), 2 | 92.90 (92.37 to 93.43), 2 | 11.2× | 1,488,523, 24,344 | yes |
| `import_mesh`, binary PLY | Giant (2,651,904 triangles) | 36,387 (34,917 to 37,856), 2 | 498.6 (463.5 to 533.6), 2 | 73.0× | 30,319,246, 109,346 | yes |
| `import_mesh`, ASCII PLY | Small (960 triangles) | 0.358 (0.353 to 0.362), 4 | 0.335 (0.323 to 0.347), 4 | 1.1× | 58, 61 | yes |
| `import_mesh`, ASCII PLY | Medium (30,400 triangles) | 10.05 (9.189 to 11.14), 4 | 8.222 (8.121 to 10.43), 4 | 1.2× | 1,205, 1,199 | yes |
| `import_mesh`, ASCII PLY | Huge (523,264 triangles) | 1,088 (931.6 to 1,244), 2 | 141.4 (140.8 to 142.0), 2 | 7.7× | 1,168,428, 21,546 | yes |
| `import_mesh`, ASCII PLY | 544×543 sphere (589,696 triangles) | 1,183 (1,055 to 1,311), 2 | 176.7 (175.4 to 177.9), 2 | 6.7× | 1,487,666, 24,271 | yes |
| `import_mesh`, ASCII PLY | Giant (2,651,904 triangles) | 28,863 (27,392 to 30,335), 2 | 787.1 (770.3 to 803.9), 2 | 36.7× | 30,319,594, 109,349 | yes |

| Structure | Size | Baseline, later constructions: median ms, n | Candidate, later constructions: median ms, n | Baseline / candidate |
|---|---|---:|---:|---:|
| `PreparedRegistrationPointCloud::new` | Small | 0.013, 80 | 0.013, 80 | 1.00× |
| `PreparedRegistrationPointCloud::new` | Medium | 1.050, 40 | 1.074, 40 | 0.98× |
| `PreparedRegistrationPointCloud::new` | Huge | 27.06, 4 | 28.35, 4 | 0.95× |
| `PreparedRegistrationPointCloud::new` | 544×543 sphere | 269.2, 2 | 27.90, 2 | 9.65× |
| `import_mesh`, binary PLY | Small | 0.178, 80 | 0.156, 80 | 1.15× |
| `import_mesh`, binary PLY | Medium | 6.044, 40 | 5.188, 40 | 1.16× |
| `import_mesh`, binary PLY | Huge | 876.3, 4 | 90.58, 4 | 9.67× |
| `import_mesh`, binary PLY | 544×543 sphere | 1,174, 2 | 92.92, 2 | 12.63× |
| `import_mesh`, ASCII PLY | Small | 0.279, 80 | 0.258, 80 | 1.08× |
| `import_mesh`, ASCII PLY | Medium | 9.904, 40 | 8.704, 40 | 1.14× |
| `import_mesh`, ASCII PLY | Huge | 1,032, 4 | 143.9, 4 | 7.17× |
| `import_mesh`, ASCII PLY | 544×543 sphere | 1,441, 2 | 174.8, 2 | 8.24× |

- **Giant PLY import: 36.4 s to 499 ms.** The old
  code touched 116 GiB of pages for a result of about
  0.4 GiB.
- **PLY import paid from Huge up.** Huge takes 88 ms instead of 1.0 s
  (binary) and 141 ms instead of 1.1 s (ASCII). Medium is 1.2 to 1.3 times
  faster. Small is unchanged.
- **Giant point cloud: 4.2 s to 163 ms.** 294,850
  points take 29 ms instead of 282 ms. The Small, Medium and Huge clouds
  are unchanged: their counts are close to 16 times a power of two, where
  the old reservation was nearly right (1, 146 and 62 nodes short).
- The baseline times vary between holds with the host's load (binary PLY
  at Giant: 21 s in `ab-giant-1`, 36.4 s here). The page-fault
  counts do not.

## Steady state

A PLY import has no steady state: its result is the mesh. For the point
tree, one process holds two trees of the same cloud, one from the
constructor and one from the same builder started at the old reservation,
and times 10,000 nearest-point queries per call, interleaved pair by pair
with the order inside a pair alternating (diagnostic, hold
`steady-interleaved`; the test is `results/2026-11-16-windows-w15-prep-reservations/scripts/steady-interleaved-diagnostic.rs.txt`,
applied for that build only).

| Cloud | Pairs | Old reservation: med / p95 / p99 ms | Exact reservation: med / p95 / p99 ms | Exact / old (med, p95, p99) |
|---|---:|---|---|---|
| Small (482 points, 482 queries per call) | 600 | 0.117 / 0.185 / 0.205 | 0.116 / 0.177 / 0.211 | 0.996, 0.960, 1.026 |
| Medium (15,202 points, 10,000 queries per call) | 600 | 6.490 / 8.888 / 17.00 | 6.486 / 8.077 / 10.49 | 0.999, 0.909, 0.617 |
| Huge (261,634 points, 10,000 queries per call) | 600 | 18.04 / 20.31 / 23.11 | 18.06 / 20.17 / 22.62 | 1.001, 0.993, 0.979 |
| Giant (1,325,954 points, 10,000 queries per call) | 600 | 46.31 / 53.31 / 58.17 | 45.95 / 54.30 / 59.02 | 0.992, 1.019, 1.014 |

The medians differ by at most 0.8% at every size. The Medium p99 of the old tree is one slow stretch of that run.

## Every structure after the fixes

First construction on the candidate build, one fresh process each
(`faults-all`). A structure that still moved a growing array would show the
last two columns well above 1.

| Structure | Huge: one-hit ms | Huge: page faults (MiB touched) | Giant: one-hit ms | Giant: page faults (MiB touched) | Faults per triangle, Giant / Huge | ms per triangle, Giant / Huge |
|---|---:|---:|---:|---:|---:|---:|
| adjacency | 42.41 | 18,335 (72) | 227.2 | 91,560 (358) | 0.99× | 1.06× |
| mesh-query | 26.72 | 12,405 (48) | 149.8 | 68,100 (266) | 1.08× | 1.11× |
| refit-query | 44.00 | 18,045 (70) | 163.9 | 88,220 (345) | 0.96× | 0.73× |
| collider | 10.08 | 3,168 (12) | 50.12 | 15,680 (61) | 0.98× | 0.98× |
| components | 9.60 | 5,193 (20) | 32.86 | 26,027 (102) | 0.99× | 0.68× |
| engine-prepare | 56.45 | 25,850 (101) | 305.2 | 126,312 (493) | 0.96× | 1.07× |
| angle-defects | 417.1 | 98,536 (385) | 1,754 | 488,084 (1,907) | 0.98× | 0.83× |
| distance-mesh | 218.8 | 42,027 (164) | 1,344 | 224,031 (875) | 1.05× | 1.21× |
| neighborhood | 86.85 | 10,007 (39) | 559.2 | 50,619 (198) | 1.00× | 1.27× |
| oriented-bounds | 4.86 | 1,807 (7) | 76.27 | 9,095 (36) | 0.99× | 3.10× |
| pointcloud | 121.4 | 4,958 (19) | 739.9 | 25,522 (100) | 1.02× | 1.20× |
| proximity | 244.7 | 44,057 (172) | 1,521 | 235,241 (919) | 1.05× | 1.23× |
| icp-surface | 116.1 | 18,450 (72) | 751.1 | 99,464 (389) | 1.06× | 1.28× |
| icp-pointcloud | 23.96 | 2,318 (9) | 210.5 | 13,198 (52) | 1.12× | 1.73× |
| sampler | 33.00 | 13,927 (54) | 159.5 | 70,205 (274) | 0.99× | 0.95× |
| similarity-target | 2.64 | 771 (3) | 8.20 | 3,895 (15) | 1.00× | 0.61× |
| smoothing | 91.64 | 21,375 (83) | 452.8 | 104,530 (408) | 0.96× | 0.97× |
| import-ply | 95.26 | 21,609 (84) | 535.3 | 109,346 (427) | 1.00× | 1.11× |
| import-bcb | 94.86 | 16,479 (64) | 514.7 | 83,389 (326) | 1.00× | 1.07× |
| import-stl | 113.9 | 48,543 (190) | 578.5 | 245,887 (960) | 1.00× | 1.00× |
| export-ply | 4.57 | 3,218 (13) | 22.75 | 16,236 (63) | 1.00× | 0.98× |
| export-bcb | 50.28 | 3,081 (12) | 240.9 | 15,578 (61) | 1.00× | 0.95× |
| export-stl | 21.38 | 6,408 (25) | 67.90 | 32,442 (127) | 1.00× | 0.63× |
| import-ply-ascii | 215.4 | 21,546 (84) | 813.1 | 109,347 (427) | 1.00× | 0.74× |
| export-obj | 177.5 | 26,772 (105) | 762.8 | 120,226 (470) | 0.89× | 0.85× |
| export-ply-ascii | 130.8 | 15,328 (60) | 611.6 | 102,734 (401) | 1.32× | 0.92× |
| geodesic | 169.4 | 45,625 (178) | 877.4 | 219,417 (857) | 0.95× | 1.02× |
| deformation | 115.5 | 15,451 (60) | 564.7 | 78,191 (305) | 1.00× | 0.96× |
| offset | 353.6 | 43,119 (168) | 1,973 | 218,332 (853) | 1.00× | 1.10× |
| repair-diagnose | 700.4 | 40,608 (159) | 3,466 | 200,237 (782) | 0.97× | 0.98× |
| import-obj | 708.8 | 59,543 (233) | – | – | – | – |

- **No other structure pages superlinearly.** Page faults per triangle change by a factor of 0.89 to 1.12 from Huge
  to Giant for every structure but one. The ASCII PLY writer is at 1.32: its text buffer doubles, and Giant lands
  just past a doubling.
- The baseline screen (`screen-small-medium`, `screen-544x543`, `screen-giant-1`) showed the same by time: only the
  two fixed entry points grew faster than the mesh.
- `oriented-bounds` takes 1.4 to 3.1 times longer per triangle at Giant than at the Huge-class sizes, with flat
  page faults. That is not an allocation effect and was not investigated here.
- `import-obj` at Giant stops at the default 1 GiB working-set limit, as designed.

## Exactness

- **Whole result, bit for bit.** The SHA-256 of the complete `{:?}` text is
  the same in both builds at every size in the table above.
- **Old against new, directly.**
  `point_cloud_constructor_equals_old_reservation` builds the Small and
  Medium screen clouds and eight clouds with repeated points through the
  constructor and through the same builder started at the old reservation,
  and compares the order, every node, the whole state as text and every
  nearest-point answer. `point_capacity_matches_independent_split_recurrence`
  checks the count against the recurrence for every size to 65,536 and at
  the power-of-two and integer boundaries.
- **PLY.** `reserved_corners_import_equals_per_face_growth` imports
  triangle, quad and mixed-polygon files, ASCII and binary, with the new
  path and with the old one (kept behind a private flag for this test) and
  compares the whole import. `reserved_corners_keep_working_set_limit_outcomes`
  repeats that for 801 working-set limits, from too small to generous:
  every import succeeds or fails the same way.
- **A reverted reservation fails a test.** Review of the surface-tree fix
  noted that no test failed if the constructor went back to the old
  formula. The builders now count one-node growths under `cfg(test)`, and
  the constructor tests assert zero for both trees; the constructors also
  `debug_assert` the final length against the reservation.

## Gates

- Library suite: 593 passed, 54 ignored (589 before; the four new tests).
- The features' tests pass: `mesh_io` 32, `mesh_io_ply` 11, `registration_modes` 6, `mesh_registration` 32,
  `mesh_similarity_registration` 19.
- Both wasm32 checks pass, in a target directory of this worktree's own: `boolcompute --features gpu --release` and
  `crater-wasm`.
- No shader or GPU code changed.

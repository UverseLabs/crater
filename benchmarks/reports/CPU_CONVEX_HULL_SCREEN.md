# CPU exact convex hull against MeshLib 3.2.0.29 (wave 15, 2026-11-16)

Branch `gpu-w15/hull-cpu-dev`, cut from `origin/dev` 5b06e437 (the
screening branches `gpu-w15/hull-cpu` and `gpu-w15/hull-huge` also carry
the wave-14 tight-cell commits and are superseded by it). Below 65,536
points every hull lane, the GPU lanes included, is the exact CPU hull
`convex_hull_3d`; this note measures it against MeshLib 3.2.0.29, profiles
it, and records what was tried to make it faster without changing its
output. Sections 1-4 were measured on `gpu-w15/hull-cpu`; the changes they
keep are carried onto `origin/dev` unchanged, and section 7 measures the
result against `origin/dev` in separate builds.

The host was never quiet during this work: other agents' builds kept the
30-second CPU load at 45-95% before every hold. Absolute times are loaded
values. Comparisons are same-hold and interleaved.

## 1. Baseline against MeshLib 3.2.0.29

One hold, 00:10 UTC, before any change (`results/2026-11-16-windows-w15-hull-cpu/base-x1-r1/`):
MeshLib before and after each Crater process; Crater lanes in two reversed
orders.

**Spans.**
- MeshLib: `MR::makeConvexHull(const Mesh&)` through the `meshlib` 3.2.0-29
  Rust crate (`make_convex_hull_1_mr_mesh`), one call per copy. It returns
  the hull as an `MR::Mesh`. Reading the SFP1 fixture, building the input
  mesh and extracting the triangle soup for the hash are outside the clock.
  Runner: `scripts/meshlib32_29_hull_w15/` (a standalone project beside the
  shared 3.2.0.29 runner tree).
- Crater `cpu-full`: `convex_hull_3d(points)`: hull mesh, vertex sources,
  one disposition per input point, facets and triangle-to-facet IDs.
- Crater `cpu-geometry`: `convex_hull_geometry_3d(points)`: the hull mesh
  only, in construction order (not the canonical triangulation).
- Crater `gpu-full`, `gpu-geometry`, `gpu-asset-geometry`: the
  `GpuConvexHull` calls. Below 65,536 points (Small, Medium) they run
  `convex_hull_3d` on the CPU and return the full result or its geometry.
- Fixture on both sides: the deformed sphere's vertices (482, 15,202,
  261,634 and 1,325,954 points). MeshLib's hull has the same 883 vertices
  and 1,762 triangles at Medium.

| Size | MeshLib 3.2.0.29 ms | `cpu-full` ms (vs MeshLib) | `cpu-geometry` ms | `gpu-full` ms | `gpu-geometry` ms | `gpu-asset-geometry` ms |
|---|---:|---:|---:|---:|---:|---:|
| Small | 0.140 | 0.133 (1.06x) | 0.065 (2.16x) | 0.094 (1.49x) | 0.152 (0.92x) | 0.096 (1.46x) |
| Medium | 1.881 | 2.673 (0.70x) | 1.779 (1.06x) | 2.732 (0.69x) | 2.835 (0.66x) | 2.760 (0.68x) |
| Huge | 24.3 | 22.2 (1.09x) | 17.3 (1.40x) | 14.5 (1.67x) | 16.0 (1.52x) | 15.3 (1.58x) |
| Giant | 136.3 | 116.8 (1.17x) | 98.8 (1.38x) | 39.9 (3.42x) | 38.1 (3.58x) | 32.5 (4.19x) |

Medians; samples 600 / 200 / 80 / 24 per Crater lane and 600 / 200 / 40 / 20
for MeshLib. The Small lanes scatter between 0.094 and 0.152 ms from lane to
lane although three of them run the same code; that is the noise floor of
this host at 0.1 ms. Medium is the one size where Crater is behind: the
full result costs 0.9 ms more than the geometry-only hull, which is level
with MeshLib.

## 2. Where `convex_hull_3d` spends its time

Lib-test build (correctness profile, system allocator), best of 61-101
calls, `source_order_tests::source_order_screen` and the existing
`profile_volumetric_obj_*` diagnostics (`screen-r1/`, `screen-r3/`).

Medium (15,202 points, 883 hull vertices, 1,762 faces), sorted reference
path, whole call 3.2-3.9 ms in these holds:

| Stage | ms | Share |
|---|---:|---:|
| Preparation: sort all points, merge duplicates, dispositions | 0.38-0.43 | 12% |
| Seed simplex (two farthest-point scans) | 0.13 | 4% |
| Conflict-list construction | 2.0-2.2 | 64% |
| Facet discovery (coplanar merge) | 0.15 | 5% |
| Canonical assembly with facets | 0.13 | 4% |
| Validation | 0.04 | 1% |
| Rest (allocation, dispositions, drop) | about 0.3 | 10% |

Inside the construction (instrumented diagnostic, so the clocks inflate the
small stages; medians of five): initial assignment and first priorities
0.28, queue pops 0.09, visibility walks 0.16, horizon collection 0.17, new
faces 0.16, linking 0.11, **point reassignment 1.42**, priority refresh
0.25, extraction 0.09 ms. Counters: 978 insertions, 3,552 visible faces,
5,310 new faces, 70,392 point reassignments.

**Orientation predicates.** 257,105 filtered orientation tests at Medium, of
which 11 fall through to the exact expansion (0.004%); Small has 7,434 tests
and no fallback; a 28,450-point sphere 488,846 tests and 23 fallbacks. The
exact arithmetic is not a cost. The filtered test itself is cheap too:
changing how many tests run moved the time far less than proportionally
(section 4).

Small (482 points, 122 hull vertices): 0.155-0.166 ms in the lib-test
build; construction 0.07 ms, discovery and assembly 0.03 ms each.

So the time is in the conflict-list bookkeeping around the tests (about
20 ns per reassigned point), then in the sort, and then in the facet and
output stages.

## 3. What was kept

All four changes are in the source-order solid path
(`solid_3d_source_order` in `convex.rs`), which serves inputs of 256 to
32,767 points whose hull is full-dimensional. Smaller and larger inputs,
lower-dimensional inputs, policy errors and the internal boundary-point
callers (Minkowski survivors) keep the sorted path. The old path stays
complete as `convex_hull_3d_reference`.

1. **No sort of the input.** Exact duplicates merge through a hash table,
   the construction runs on the points in source order, and only the
   hull's own vertices are ranked by coordinate at the end. The canonical
   result is a function of the exact facet set (facets as outward
   perimeters starting at their smallest vertex, sorted; vertices in
   coordinate order), so ranking the used points gives what compacting the
   sorted input gives.
2. **Fused farthest point.** The construction used to rescan every new
   face's outside list to find its farthest point. Now the filtered
   determinant of the assignment test is the score, kept per face while
   points are assigned. Near ties can choose another eye point; the
   construction order changes, the hull cannot (an eye is strictly outside
   its face by the exact test, and the facet set of an exact hull is
   unique).
3. **Whole-face facets.** Facet discovery splits: a face without a coplanar
   neighbour is a facet, and its outward winding is its perimeter; only
   merged groups of coplanar faces go through the facet-polygon path
   (projection, planar hull, orientation test). At Medium 1,754 of 1,762
   faces are whole facets and 4 facets are merged groups.
4. **Axis-extreme seed.** The third and fourth simplex points come from
   the six axis-extreme points when those span a volume (exact collinearity
   and orientation checks), instead of two farthest-point scans; the scans
   remain the fallback. Any full-dimensional simplex seeds the same hull.

Lib-test screen with every switch on its own and all together
(`screen-r4/`, 03:01 UTC, 41-301 interleaved rounds, change of the minimum /
of the median against the sorted reference in the same run):

| Input | Source order | + fused farthest | + whole-face facets | + axis seed | All four |
|---|---|---|---|---|---|
| Small sphere, 482 | -5% / -7% | -9% / -10% | -11% / -9% | -2% / -3% | **-22% / -20%** |
| Sphere, 3,010 | -8% / -6% | -24% / -22% | -12% / -9% | -14% / -13% | **-35% / -30%** |
| Medium sphere, 15,202 | -15% / -13% | -31% / -27% | -20% / -16% | -21% / -21% | **-42% / -36%** |
| Sphere, 28,450 | -17% / -14% | -27% / -28% | -16% / -17% | -19% / -21% | **-38% / -37%** |
| Ball, 2,000 | -11% / -5% | -16% / -12% | -15% / -10% | -10% / -7% | **-24% / -20%** |
| Ball, 15,000 | -10% / -11% | -20% / -20% | -18% / -14% | -14% / -16% | **-29% / -29%** |
| Shell, 1,000 (all hull vertices) | +4% / +6% | 0% / +2% | -5% / -4% | +6% / +5% | **-10% / -9%** |
| Shell, 5,000 | +8% / +5% | -10% / +1% | -7% / -3% | +8% / +6% | **-8% / -8%** |

Each "+" column is the source order with that one switch. The source order
alone loses a few percent when nearly every point is a hull vertex (there
is no sort worth saving, and the ranking is extra); with the other three
that case gains too. Medium in milliseconds: 3.645 / 4.677 for the sorted
reference, 2.105 / 3.001 with all four; MeshLib 3.2.0.29 measured 2.04 and
1.84 ms before and after in the same hold, in its release build.

The source-order result over three earlier holds (`screen-r1` to `r3`):
Medium -16% / -16%, -16% / -13%, -16% / -13%.

## 4. Candidates that lost their screen

All in the lib-test build, whole calls interleaved with the sorted
reference, order reversed every round, every result compared with the
reference (`screen-r1/`, `screen-r2/`, `screen-r3/`; the code of each
candidate is archived as a patch in `rejected-candidates/`). Columns are the
change of the minimum / of the median against the sorted reference in the
same run; "source order" is the kept path of section 3, so a candidate has
to beat that column, not zero.

| Input | Source order | + last owner first | + batched tests | + coordinate lists | + 8 partition hulls |
|---|---|---|---|---|---|
| Medium sphere, 15,202 | -16% / -16%, -16% / -13%, -16% / -13% | -21% / -23%, -19% / -17% | -10% / -7% | -18% / -11% | -13% / -19%, -15% / -22% |
| Sphere, 28,450 | -15% / -18%, -19% / -17%, -11% / -14% | -24% / -20%, -19% / -19% | -10% / -8% | -8% / -2% | -28% / -28%, -22% / -33% |
| Sphere, 3,010 | -8% / -1%, -11% / -10%, -10% / -9% | -13% / -14%, -14% / -6% | -8% / -4% | -10% / -9% | +15% / +25%, +13% / +20% |
| Ball, 15,000 | -8% / -8%, -10% / -9%, -9% / -8% | -4% / -2%, -3% / -3% | -18% / -7% | +7% / -5% | -20% / +49%, -32% / -31% |
| Shell, 5,000 (all hull vertices) | -5% / +2%, -4% / +6%, +7% / +5% | +5% / +4%, +2% / +8% | +4% / +9% | -2% / +7% | -8% / -8%, -14% / -4% |
| Small sphere, 482 | +7% / -5%, +1% / 0%, -10% / -11% | +6% / +1%, +5% / +3% | -2% / +2% | -10% / -10% | +101% / +129%, +127% / +129% |

- **Last owner first** (a reassigned point tries the new face that took the
  previous point first). It cuts the filtered orientation tests by 30% at
  Medium (257,105 to 178,933) and the construction by 8-10%, but it is
  slower on ball clouds and shells, where it changes which face owns a
  point for the worse. Mixed, so rejected.
- **Batched tests** (four faces evaluated without branching on single
  outcomes; the same face sequence, asserted). Slower: Medium construction
  2.21 to 2.54 ms. Branch mispredictions are not the cost.
- **Conflict lists that carry coordinates** (no random access per
  reassigned point; the same face sequence, asserted). No gain: Medium
  construction 2.21 against 2.28 ms in the minimum and 2.85 against
  2.75 ms in the median, and slower on the larger sphere and the balls.
  Cache misses on the point array are not the cost either.
- **Parallel partition hulls below 32,768 points** (the reduction the
  sorted path uses from 65,536 points). At Medium it gains nothing over the
  source order alone in the minimum; at 15,000 and 28,450 points it gained
  20-30% in one hold and produced medians of 4-11 ms against 3.2 ms in
  another, when the rayon pool competed with other agents' builds. Not
  adopted on this evidence; a quiet-host screen could reopen it for inputs
  between 15,000 and 65,536 points.
- **A triangle-facet shortcut that needs every face to be a facet.** It
  never applies to the deformed sphere (its hull has coplanar faces) and
  then only adds a failed check: Medium +3%. It was replaced by the
  per-face form of section 3.

## 5. Release A/B against the sorted reference

`hull-gpu-screen` release build with `CRATER_HULL_REF_AB=1`: every
`cpu-full` sample is paired with a call to the sorted reference
construction in the same loop iteration, the arm that goes first
alternating per sample. Two holds (`final-r1/` 03:45 UTC, `final-r2/`
04:02 UTC, 30-second load 64-91% at the gates), pooled; MeshLib 3.2.0.29
ran before and after each Crater process in the same holds.

| Case | Pairs | Sorted reference median ms | Kept median ms | Change | Median paired difference | Pairs with the kept path faster |
|---|---:|---:|---:|---:|---:|---:|
| Small x1 | 1,200 | 0.183 | 0.152 | **-16.8%** | -0.022 ms per call | 1,090 / 1,200 |
| Small x10 | 400 | 1.107 | 0.936 | **-15.4%** | -0.019 ms per call | 372 / 400 |
| Medium x1 | 400 | 3.744 | 2.611 | **-30.3%** | -0.98 ms per call | 394 / 400 |
| Medium x10 | 160 | 31.3 | 20.6 | **-34.4%** | -0.92 ms per call | 160 / 160 |
| Huge x1 | 120 | 28.4 | 29.0 | +2.0% | +0.21 ms | 54 / 120 |
| Giant x1 | 40 | 156.3 | 146.1 | -6.5% | -0.82 ms | 21 / 40 |

Huge and Giant do not take the source-order path (it ends at 32,767
points); their rows show the noise of the pairing on the sorted path. The
Giant row already includes the sorted-path switches of section 6.

## 6. Large inputs: sorted path and per-cell GPU hulls

The fused farthest point and the whole-face facets also apply to the
sorted path (32,768 points and up) and to the GPU lanes' per-cell hulls
from 65,536 points. They are switches with the old construction kept as
the reference (`SortedHull`, `CellHull`), and the same exactness argument
holds: the construction order changes, the exact facet set cannot. The
sorted path also gets the fused construction in its partition hulls.

Lib-test screen, 13:50 UTC, load 68-76% (`screen-h1/`), change of the
minimum / median against the reference arm in the same run:

| Input | Fused partition hulls | Fused construction | Whole-face facets | All three |
|---|---|---|---|---|
| Sphere 512 x 512 (Huge-sized) | +7% / -2% | +1% / -4% | +5% / -9% | **-8% / -10%** |
| Sphere 1152 x 1152 (Giant-sized) | -7% / +1% | -7% / -10% | -12% / -13% | **-11% / -15%** |
| Sphere 224 x 200 | -2% / 0% | -14% / -9% | -8% / -3% | **-16% / -11%** |
| Ball, 300,000 points | 0% / -4% | -8% / -4% | -1% / -4% | **-9% / -8%** |
| Shell, 100,000 points (all hull vertices) | +1% / -1% | -3% / -5% | -19% / -20% | **-23% / -25%** |
| Shell, 20,000 points, depth first | 0% / -3% | -6% / -10% | -11% / -18% | **-16% / -21%** |

Per-cell hulls of the GPU lanes (`hull_3d_from_survivors`, the 24-cell
survivor hulls plus the merge), same hold:

| Input | Survivors | Reference min / median ms | Fused | Whole-face | Both |
|---|---:|---|---|---|---|
| Medium | 907 | 1.891 / 2.608 | 2.073 / 2.581 | 2.022 / 2.451 | 2.000 / 2.573 |
| Huge | 12,702 | 8.366 / 10.357 | 8.080 / 10.543 | 8.180 / 10.479 | **7.714 / 9.841** (-8% / -5%) |
| Giant | 63,865 | 27.942 / 31.412 | 27.446 / 29.759 | 26.416 / 28.892 | **25.706 / 28.411** (-8% / -10%) |

Medium never runs this code in a release build (GPU lanes below 65,536
points run `convex_hull_3d`). Both switches are on by default for the
sorted path and the cell hulls.

**Serial clipping of the tight cells (rejected).** The wave-14 tight-cell
polytope build clips each cell on the rayon pool. Running the clipping on
the calling thread, to save the pool hand-off for cells with few planes,
was slower in the same hold: Huge 2.793 / 3.128 ms on the pool against
2.922 / 3.431 ms serial, Giant 2.886 / 3.212 against 2.948 / 3.266 ms.
The tight cells themselves are not on `origin/dev`, so the merge branch
carries neither.

## 7. Medium follow-ups

Three more candidates on the source-order path, screened in one hold
(`screen-m1/`, 14:47 UTC, load 60-88% at the gates, 41-301 interleaved
rounds, every result compared with the reference). Columns are min / median
ms; "kept" is the path of section 3.

| Input | Sorted reference | Kept | + static filter | + neighbour facets | + both | + 4 fused partitions | + all, 4 partitions | + all, 8 partitions |
|---|---|---|---|---|---|---|---|---|
| Small sphere, 482 | 0.176 / 0.233 | 0.127 / 0.185 | 0.142 / 0.190 | **0.122 / 0.176** | 0.124 / 0.189 | 0.283 / 0.414 | 0.277 / 0.425 | 0.318 / 0.433 |
| Sphere, 3,010 | 0.791 / 0.844 | 0.522 / 0.563 | 0.547 / 0.594 | **0.503 / 0.538** | 0.514 / 0.574 | 0.707 / 1.089 | 0.692 / 1.050 | 0.699 / 1.044 |
| Medium sphere, 15,202 | 3.360 / 3.682 | 2.032 / 2.286 | 2.095 / 2.348 | **1.965 / 2.275** | 2.043 / 2.388 | 1.994 / 2.928 | 2.043 / 2.842 | 2.152 / 2.751 |
| Sphere, 28,450 | 6.629 / 7.480 | 3.820 / 4.551 | 3.979 / 4.892 | **3.762 / 4.515** | 4.028 / 4.977 | 4.189 / 5.004 | 3.932 / 5.366 | 4.076 / 4.711 |
| Ball, 2,000 | 0.417 / 0.486 | 0.330 / 0.389 | 0.347 / 0.390 | **0.322 / 0.372** | 0.333 / 0.390 | 0.389 / 0.598 | 0.397 / 0.580 | 0.448 / 0.636 |
| Ball, 15,000 | 2.344 / 2.467 | 1.758 / 1.868 | 1.802 / 1.920 | **1.702 / 1.814** | 1.741 / 1.918 | 1.506 / 2.013 | 1.470 / 1.979 | 1.605 / 1.909 |
| Shell, 1,000 | 1.213 / 1.322 | 1.084 / 1.179 | 1.107 / 1.194 | **1.002 / 1.114** | 1.016 / 1.137 | 1.382 / 1.980 | 1.302 / 1.872 | 1.364 / 1.830 |
| Shell, 5,000 | 8.058 / 9.376 | 7.282 / 8.370 | 7.228 / 8.441 | **7.068 / 7.877** | 7.119 / 8.240 | 9.126 / 10.552 | 8.509 / 10.203 | 8.340 / 10.197 |

MeshLib 3.2.0.29 (release) in the same hold: Medium 2.059 and 2.041 ms
before and after, Small 0.129 ms.

- **Neighbour facets (kept).** Facet discovery reads the coplanar groups
  from the construction's face adjacency instead of sorting the faces'
  edges. It wins on every input, by 0.5-6% in the median and 1-8% in the minimum; it is on by
  default (`SOURCE_ORDER_NEIGHBOR_FACETS`).
- **Static filter (rejected).** One error bound per face from the input
  extent, valid because floating-point rounding is monotone, instead of
  the per-test permanent. Fewer operations per test, but slower on every
  input but one shell: the per-test bound is not the cost.
- **Fused partition hulls below 32,768 points (rejected).** Four or eight
  parallel partition hulls before the final construction: twice as slow at
  Small, and at Medium a better minimum only with a worse median (2.75-2.93
  against 2.29 ms). The pool hand-off costs more than it saves here.

## 8. Against `origin/dev` 5b06e437, release, separate builds

`hull-gpu-screen` built twice, from a detached `origin/dev` worktree
(`target-w15-hull-devbase`) and from this branch (`target-w15-hull-dev`);
each case runs MeshLib 3.2.0.29, one process per build, then MeshLib again,
in one lock hold. Every sample is the whole lane call; two rounds per
process in reversed lane order. Separate processes carry process-to-process
drift that the in-process pairs of section 5 do not.

**Final branch, three builds in one hold** (`devab-r4/`, 16:11 UTC, load
50-100% at the gates): `origin/dev`, this branch without the neighbour
facets of section 7, and this branch; two passes, the second in reversed
order. Medians over both passes.

| Case | Lane | `origin/dev` ms | Branch, neighbour facets off ms | Branch ms | Branch vs dev | Branch vs off | MeshLib 3.2.0.29 ms | Branch vs MeshLib |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Small x1 | cpu-full | 0.097 | 0.078 | 0.074 | -23.3% | -5.4% | 0.136 | **1.84x** |
| Small x1 | cpu-geometry | 0.067 | 0.063 | 0.063 | -4.8% | -0.2% | 0.136 | **2.15x** |
| Small x1 | gpu-full | 0.117 | 0.076 | 0.075 | -36.0% | -1.8% | 0.136 | **1.82x** |
| Small x1 | gpu-geometry | 0.097 | 0.078 | 0.076 | -21.4% | -1.9% | 0.136 | **1.78x** |
| Small x1 | gpu-asset-geometry | 0.098 | 0.077 | 0.076 | -21.9% | -1.0% | 0.136 | **1.78x** |
| Medium x1 | cpu-full | 2.703 | 1.858 | 1.744 | -35.5% | -6.1% | 1.987 | **1.14x** |
| Medium x1 | cpu-geometry | 1.785 | 1.760 | 1.732 | -3.0% | -1.6% | 1.987 | **1.15x** |
| Medium x1 | gpu-full | 2.724 | 1.851 | 1.744 | -36.0% | -5.8% | 1.987 | **1.14x** |
| Medium x1 | gpu-geometry | 2.732 | 1.876 | 1.762 | -35.5% | -6.1% | 1.987 | **1.13x** |
| Medium x1 | gpu-asset-geometry | 2.686 | 1.850 | 1.799 | -33.0% | -2.8% | 1.987 | **1.10x** |
| Medium x10 | cpu-full | 26.9 | 18.5 | 18.2 | -32.1% | -1.5% | 19.0 | 1.04x |
| Medium x10 | cpu-geometry | 17.4 | 17.5 | 17.9 | +2.7% | +2.3% | 19.0 | 1.06x |
| Medium x10 | gpu-full | 26.8 | 18.2 | 18.8 | -30.0% | +3.1% | 19.0 | 1.01x |
| Medium x10 | gpu-geometry | 26.9 | 18.4 | 18.5 | -31.2% | +0.7% | 19.0 | 1.03x |
| Medium x10 | gpu-asset-geometry | 26.9 | 18.3 | 23.5 | -12.7% | +28.2% | 19.0 | 0.81x |

Samples per cell: 600 (Small), 200 (Medium x1), 40 (Medium x10); MeshLib
600 / 200 / 40. The Medium x10 `gpu-asset-geometry` cell is a load burst,
not the code: in the first pass both of its rounds ran at 25.9-26.6 ms
medians (minimum 24.5 ms in one round) while the same build's other lanes
and its second pass ran at 17.5-19.8 ms, and its minimum over the hold is
17.2 ms, the same as the other branch lanes. The gate before this hold read
100% load.

**Earlier holds against `origin/dev`.** `devab-r2/` (14:57 UTC) is the
branch without neighbour facets, `devab-r3/` (15:45 UTC) the final branch,
both unpaired; Huge and Giant appear only here.

| Case | Lane | r2: branch vs dev | r2: vs MeshLib | r3: branch vs dev | r3: vs MeshLib |
|---|---|---:|---:|---:|---:|
| Small x1 | cpu-full | -18.4% | 1.84x | -22.4% | 1.90x |
| Small x1 | gpu-full | -21.0% | 1.83x | -24.5% | 1.89x |
| Medium x1 | cpu-full | -32.5% | 1.06x | -24.2% | 0.96x |
| Medium x1 | cpu-geometry | -0.7% | 1.11x | -1.1% | 1.14x |
| Medium x1 | gpu-full | -32.1% | 1.05x | -34.4% | 1.12x |
| Medium x1 | gpu-asset-geometry | -34.0% | 1.05x | -40.8% | 1.15x |
| Medium x10 | cpu-full | -31.1% | 1.14x | -31.6% | 1.09x |
| Huge x1 | cpu-full | -6.7% | 1.18x | -3.6% | 1.12x |
| Huge x1 | cpu-geometry | -2.2% | 1.40x | +6.0% | 1.25x |
| Huge x1 | gpu-full | -4.8% | 1.67x | -1.1% | 1.43x |
| Huge x1 | gpu-geometry | +1.1% | 1.52x | -1.7% | 1.37x |
| Huge x1 | gpu-asset-geometry | +4.4% | 1.43x | -1.9% | 1.55x |
| Giant x1 | cpu-full | +9.6% | 1.18x | +1.8% | 1.25x |
| Giant x1 | cpu-geometry | -16.2% | 1.67x | -7.9% | 1.57x |
| Giant x1 | gpu-full | -16.5% | 4.62x | -10.0% | 4.15x |
| Giant x1 | gpu-geometry | +1.4% | 4.29x | -0.1% | 3.87x |
| Giant x1 | gpu-asset-geometry | -8.0% | 5.41x | +3.7% | 4.70x |

In r3 the branch's Medium `cpu-full` rounds ran at 2.10 and 2.19 ms
medians while its `gpu-full` rounds, the same `convex_hull_3d` call below
65,536 points, ran at 1.85 and 1.80 ms in the same process; r4 measured
1.744 ms for both. Huge and Giant (60 and 20 samples per cell, one
process each) move by up to 10% between holds in both directions, so no
change against `origin/dev` is claimed there from these holds; the
in-process pairs (section 5: Giant `cpu-full` -6.5%, and -8.4% in r1)
and the lib-test screens of section 6 are the evidence for the
large-input switches.

`devab-r1/` (14:37 UTC) ran the branch with every `cpu-full` sample paired
with the sorted reference and every GPU lane paired with its construction
switches off. Its Huge GPU lanes read +15% to +29% against `origin/dev`;
r2 and r3, unpaired, read -5% to +4%, and the in-process pairs in r1
differed by about 1%. The gap was the pairing (two hull objects
alternating in one process), not the branch.

## 9. Exactness and gates

Outputs are bit-identical to the reference by construction (section 3)
and by test:

- Differential tests against `convex_hull_3d_reference`, the sorted path
  with every switch off. The source-order path, with every combination of
  its switches (the rejected ones included), on random inputs from ten
  generators (balls, shells, coplanar octahedron surfaces, grids with
  many exact duplicates, coordinates of mixed scale, signed zeros, scales
  from 1e-30 to 1e20, every hull policy; more than 2,800 of them take the
  source-order path) and on the screen fixtures
  (`source_order_hull_equals_the_sorted_reference_on_random_inputs`,
  `..._on_the_screen_fixtures`). The sorted path's switches on random
  inputs and on inputs of 40,000 to 72,000 points (a box lattice where
  nearly every point is on a facet, a ball with duplicates, a shell)
  (`sorted_path_switches_equal_the_reference_on_random_inputs`,
  `..._on_large_inputs`). The per-cell hulls with and without their
  switches (`cell_hull_switches_equal_the_reference`, Small and Medium).
  The facet split and the neighbour discovery against the sort-based
  discovery (`split_facet_discovery_matches_the_plain_discovery`). Every
  comparison is the whole result: mesh, vertex sources, dispositions,
  facets and triangle-to-facet IDs.
- Every screen arm in sections 3-7 compared its result with the reference
  on every round.

Gates on the final branch (`gates-dev-r2/`, correctness profile, the
branch's own target dir):

| Gate | Result |
|---|---|
| `boolcompute` lib tests (all hull differential tests included) | 595 passed, 0 failed |
| `mesh_convex` integration tests | 58 passed |
| `gpu_convex` (native limits) | 3 passed |
| `gpu_convex_webgpu_limits` (WebGPU default limits) | 1 passed |
| `gpu_minkowski` | 3 passed |
| `gpu_convex_dx12` (FXC compile and run) | 1 passed, 88 s |
| `cargo check` wasm32, `boolcompute --features gpu --release` | pass |
| `cargo check` wasm32, `crater-wasm` | pass |

The wasm checks ran in a target dir of their own (`wasm-w15-hull-dev`).
Minimum free RAM over the work: 21.5 GiB.

## 10. Open

- **GPU kernel at Huge.** No shader changed on this branch; the GPU lanes
  gain only through the host-side per-cell hulls (section 6). An exact
  survivor kernel that FXC compiles faster is not attempted here; the
  dx12 gate above is the current kernel's.
- **Medium margins are thin.** Medium x1 is 1.10-1.15x MeshLib 3.2.0.29 in
  every lane in the final hold, but one earlier hold read 0.96x for
  `cpu-full` alone; Medium x10 is 1.01-1.06x, and `devab-r4` read 0.81x
  for x10 `gpu-asset-geometry` during a load burst. The merge review's
  independent builds (one hold, 17:22 UTC, base/head/head/base, MeshLib
  before and after each case) read Medium x1 1.09-1.11x and Medium x10
  1.08-1.09x for every lane. These margins are within host-to-host noise:
  Medium is level-to-ahead, not a firm win, and is not marketed as one.
  The commit message of f1700a9a ("every Medium lane 1.10-1.15x") states
  the final hold only. The remaining time is the
  conflict-list reassignment (section 2), which the rejected candidates of
  sections 4 and 7 did not reduce.
- **Parallel partitions between 32,768 and 65,536 points** could be
  re-screened on a quiet host (section 4).

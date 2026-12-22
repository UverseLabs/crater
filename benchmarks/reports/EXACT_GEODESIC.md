# Exact polyhedral geodesic distances (`GeodesicMode::Exact`)

`SurfaceGeodesic::new(mesh, GeodesicOptions { mode: GeodesicMode::Exact, .. })`
then `distances(sources)` computes, for every vertex, the length of the
shortest path **on the triangle surface itself** to the nearest source
(straight inside facets, crossing edges anywhere, turning only at saddle and
boundary vertices). This is the quantity the other two modes bound from
above: `Edge` (Dijkstra on the edge graph) and `TriangleSteiner` (graph with
midpoints and centroids) are never shorter than it. The same field object
offers `nearest_source`, `region_within`, `node_predecessors` (the vertex the
final straight segment leaves from) and the exact path:
`GeodesicField::exact_path_to(target)` returns the polyline across facets in
`f64` (vertices and edge crossings with their edge parameter);
`shortest_path_to` returns the same points rounded to `f32` with
`SurfacePointProvenance::EdgeCrossing`.

Code: `crates/crater/src/geodesic/exact.rs`; tests:
`crates/crater/tests/exact_geodesic.rs`; screen:
`crates/crater-bench/src/bin/exact-geodesic-screen.rs`; MeshLib
counterpart: `adapters/meshlib-nonboolean/geodesic_surface_bench.cpp`.

## Algorithm

Continuous Dijkstra by window propagation, Chen-Han / ICH family (Chen & Han
1990; Xin & Wang 2009) with the vertex-based pruning of VTP (Qin et al. 2016):

- A window is an interval of a facet edge plus the unfolded position of the
  vertex its straight geodesics come from (the pseudo-source) and that
  vertex's distance. Windows are processed in increasing order of their
  minimum distance; crossing a facet updates the opposite vertex when it is
  visible through the interval and creates at most two child windows.
- Sources, saddle vertices (angle sum at least `2*pi`; flat ones included,
  conservatively), boundary, non-manifold and degenerate-facet vertices are
  pseudo-sources. When final, an interior one emits windows only into its
  **shadow cone**: a shortest path through a vertex turns by at least `pi` on
  both sides, so it leaves within `[phi + pi, phi + turn - pi]` of its
  arrival direction `phi` (MMP's observation). Arrival directions within a
  relative `1e-10` of the best path are ties and each gets its cone (also when
  a tie is found after the vertex was final), plus a `1e-7` rad margin; other
  pseudo-sources emit into their whole fan.
- Pruning, all of it exact (it only removes parts that a real path strictly
  beats, so no shortest path is lost): (1) trimming against the two edge
  endpoints `a`, `b` - along the edge `sigma + |s - x| - d(a) - x` is
  monotone, so the dominated part is one interval found in closed form;
  windows are re-trimmed when popped, against the distances known then;
  (2) the third ICH condition for every child: with
  `k = d(c) - sigma >= 0` the set `|s - x| - |c - x| > k` is convex, so a
  child whose two endpoints the opposite corner `c` beats is dropped.
- Per facet edge the opposite corner's coordinates in the edge frame are
  precomputed (24 bytes per facet edge, the three edges of a facet adjacent),
  twins carry an orientation bit (orientation conflicts unfold by a
  reflection), non-manifold edges fan windows out to every other sheet.
- Path extraction walks the stored final segment of each vertex backwards
  (the arrival facet edge and the unfolded parent), re-unfolding facet by
  facet until it reaches the parent pseudo-source, then continues from there.

## Accuracy guarantee

"Exact" means an exact algorithm evaluated in IEEE `f64` (the `f32` input
coordinates are exact in `f64`):

- Facet frames are computed once per facet edge from exact coordinate
  differences (one rounding each for the dot/cross products, square root and
  division). Each facet crossing applies one rigid change of frame to the
  pseudo-source position, adding about `4 eps |s|` absolute error
  (`eps = 2^-53`). After `k` crossings a distance carries a relative error of
  order `c * k * eps` (`c` a small constant); `k` is at most the number of
  facets a straight segment crosses, about `sqrt(F)` on these meshes, so the
  bound is about `1e-13` relative at Giant (`F` = 2.65 M).
- The tolerances are conservative: a window part is pruned only when it is
  worse by more than `1e-12` relative, ties within `1e-10` keep every arrival
  direction, cones get a `1e-7` rad margin, and flat vertices (angle sum
  within `1e-9` of `2*pi`) are pseudo-sources. Each of them can only keep
  extra windows (cost), except near-ties of pruning, whose effect on a
  distance is at most the `1e-12` relative slack.
- Not unfolded: degenerate facets (the same `1e-12` collinearity test as the
  other modes). They are crossed only through their vertices and edges, so
  distances across them are upper bounds (tested).

Measured: the analytic tests below agree to `1e-12` relative (worst observed
see the test table); subdividing a surface 1-to-4 twice (same polyhedral
metric, exact dyadic midpoints) leaves every exact distance unchanged to
`1e-12` relative.

## Validation (`tests/exact_geodesic.rs`)

| Test | Ground truth | Tolerance |
|---|---|---|
| Jittered 24x24 plane, 1 and 3 sources | Euclidean distance (min over sources) | 1e-12 rel |
| L-shaped plane (reflex boundary corner) | straight line or the two-segment path around the corner | 1e-12 rel |
| Open cylinder, 40 x 30 | unrolled strip, shorter way round | 2e-6 rel (f32 chord rounding) |
| Cube, 8 x 8 grid per face, source at the top centre | unfolding (top, sides, bottom across one side) | 1e-12 rel |
| Icosphere levels 2-5 | great-circle distance; error falls at least 3x per level, < 2e-3 at level 5; never below the chord | |
| Quantized deformed sphere, subdivided twice | the coarse exact field (same surface) | 1e-12 rel |
| Deformed sphere 48 x 24, 3 sources | exact <= Steiner <= Edge, exact >= chord; exact strictly below Steiner on most vertices | |
| Paths (plane, sphere, cube, L-shape) | polyline length = field distance (1e-9), points on their edges, straight on the plane, through the reflex corner on the L | |
| Junction (3 sheets on one edge), disjoint components, zero-area facet (both policies) | analytic / infinity / documented upper bound | 1e-12 rel |
| Determinism | source order and duplicates do not change a bit | bitwise |
| GPU | `prepare_geodesic` refuses `Exact` (`UnsupportedExactGeodesic`) | |

## MeshLib

MeshLib (pinned 9009f675, installed headers) has **no exact geodesic**:

- `computeSurfaceDistances` (`MRSurfaceDistance.h`): fast marching, "for
  approximately solving Eikonal equation on mesh", `f32`, at most 3 updates
  per vertex. This is the closest analogue of a through-triangle distance
  field and is what the tables compare against, together with its error
  against our exact field.
- `computeGeodesicPath` (`MRSurfacePath.h`): an approximate path (fast
  marching by default) straightened by up to 100 `reducePath` iterations: a
  locally shortest path in `f32`, not guaranteed globally shortest. Compared
  against `exact_path_to` for one source/target pair.
- `EdgePathsBuilder` / `buildShortestPath`: the edge graph (our `Edge` mode;
  see GPU_GEODESIC_SCREEN.md).

## Three lanes

| Lane | Status |
|---|---|
| 1 `gpu-only` | **N/A, not yet implemented.** A PCH-style exact parallel formulation exists (Ying, Xin & He 2014, "Parallel Chen-Han (PCH) algorithm for discrete geodesics", ACM TOG 33(1)): each round propagates the `k` windows nearest the source (16-24 K) with order-independent filters and deferred distance events; on a 327 K-face sphere it propagated 82 M windows in 8.1 s on a GTX 580 against 70 s and 81 M windows for serial ICH. An approximate GPU substitute is ruled out by the product rule. Until it exists, `prepare_geodesic` returns `UnsupportedExactGeodesic` for this mode. |
| 2 `gpu-cpu` | **N/A**, same status. |
| 3 `cpu-only` | Measured below (`exact`, one thread per field; `exact-par`, members in parallel). |

## Performance (2026-11-07, Windows workstation of the GPU screens, shared machine)

Screen: `exact-geodesic-screen SCALE COPIES SAMPLES SOURCES LANES` (release),
the deformed spheres of the GPU geodesic screen, sources
`(i * n) / k + 7 i`, path target = farthest vertex from source 0. Every
process ran in its own timing-lock hold (owner `exactgeo`). Prepare is
untimed (Exact prepare: 11.7 ms per copy at medium). Small/medium: at least 2
warm-up calls and 500 ms, then 30 / 10 samples, two lane orders (the table
shows the round with the lower median; one-hit is the first call of round 0).
Huge: one round, no warm-up, one sample (one-hit = median), because a single
exact field takes 20-25 s; the serial x10 exact lane (about 4 minutes) and
the Giant scale do not fit a 3-minute hold and were not run. Every lane's
fields are checked bit-for-bit against a reference call (deterministic).
MeshLib: `meshlib_geodesic_surface_bench` (pinned 9009f675, Release), same
SFP mesh, same sources. Raw JSON:
`benchmarks/results/2026-11-07-windows-exactgeo/`.

Lane labels: every Crater row is lane 3 `cpu-only`; lanes 1 and 2 are N/A for
`Exact` (see above). MeshLib rows are its CPU implementation. Edge rows are
the existing graph mode, an upper bound (not exact), for scale. The
`exact_path_to` row always solves the single-source field of source 0 and
traces to the target.

#### small (482 v, 960 f), 1 source

| Copies | Lane | Implementation | One-hit ms | Median ms | p95 ms | p99 ms | Samples |
|---|---|---|---|---|---|---|---|
| x1 | cpu-only | Crater `Edge` (edge graph, upper bound) | 0.036 | 0.015 | 0.016 | 0.018 | 30 |
| x1 | cpu-only | Crater `Exact`, one thread per field | 0.808 | 0.611 | 0.971 | 1.060 | 30 |
| x1 | cpu-only | Crater `Exact` field + `exact_path_to` | 0.705 | 0.656 | 0.848 | 0.867 | 30 |
| x1 | CPU | MeshLib `computeSurfaceDistances` (fast marching, f32, approximate) | 0.983 | 0.153 | 0.219 | 0.262 | 30 |
| x1 | CPU | MeshLib `computeGeodesicPath` (FMM + 100 reducePath, f32, locally shortest) | 2.428 | 0.189 | 0.322 | 0.354 | 30 |
| x10 | cpu-only | Crater `Edge` (edge graph, upper bound) | 0.339 | 0.160 | 0.219 | 0.221 | 30 |
| x10 | cpu-only | Crater `Exact`, one thread per field | 7.701 | 7.273 | 9.389 | 9.888 | 30 |
| x10 | cpu-only | Crater `Exact`, fields in parallel (rayon) | 1.241 | 1.080 | 1.158 | 1.168 | 30 |
| x10 | CPU | MeshLib `computeSurfaceDistances` (fast marching, f32, approximate) | 1.458 | 1.024 | 1.410 | 1.421 | 30 |

#### small (482 v, 960 f), 4 sources

| Copies | Lane | Implementation | One-hit ms | Median ms | p95 ms | p99 ms | Samples |
|---|---|---|---|---|---|---|---|
| x1 | cpu-only | Crater `Edge` (edge graph, upper bound) | 0.033 | 0.017 | 0.017 | 0.017 | 30 |
| x1 | cpu-only | Crater `Exact`, one thread per field | 0.704 | 0.602 | 0.890 | 0.902 | 30 |
| x1 | cpu-only | Crater `Exact` field + `exact_path_to` | 0.844 | 0.647 | 0.822 | 1.004 | 30 |
| x1 | CPU | MeshLib `computeSurfaceDistances` (fast marching, f32, approximate) | 0.166 | 0.154 | 0.164 | 0.245 | 30 |
| x10 | cpu-only | Crater `Edge` (edge graph, upper bound) | 0.721 | 0.236 | 0.250 | 0.255 | 30 |
| x10 | cpu-only | Crater `Exact`, one thread per field | 8.067 | 7.987 | 9.628 | 9.828 | 30 |
| x10 | cpu-only | Crater `Exact`, fields in parallel (rayon) | 2.419 | 1.035 | 1.298 | 1.302 | 30 |
| x10 | CPU | MeshLib `computeSurfaceDistances` (fast marching, f32, approximate) | 1.601 | 1.634 | 2.808 | 2.827 | 30 |

#### medium (15202 v, 30400 f), 1 source

| Copies | Lane | Implementation | One-hit ms | Median ms | p95 ms | p99 ms | Samples |
|---|---|---|---|---|---|---|---|
| x1 | cpu-only | Crater `Edge` (edge graph, upper bound) | 8.101 | 1.557 | 2.764 | 2.764 | 10 |
| x1 | cpu-only | Crater `Exact`, one thread per field | 165 | 136 | 154 | 154 | 10 |
| x1 | cpu-only | Crater `Exact` field + `exact_path_to` | 169 | 128 | 146 | 146 | 10 |
| x1 | CPU | MeshLib `computeSurfaceDistances` (fast marching, f32, approximate) | 5.258 | 4.606 | 5.514 | 5.514 | 10 |
| x1 | CPU | MeshLib `computeGeodesicPath` (FMM + 100 reducePath, f32, locally shortest) | 5.970 | 5.586 | 6.869 | 6.869 | 10 |
| x10 | cpu-only | Crater `Edge` (edge graph, upper bound) | 32.0 | 27.1 | 31.5 | 31.5 | 10 |
| x10 | cpu-only | Crater `Exact`, one thread per field | 1064 | 1066 | 1253 | 1253 | 10 |
| x10 | cpu-only | Crater `Exact`, fields in parallel (rayon) | 131 | 126 | 128 | 128 | 10 |
| x10 | CPU | MeshLib `computeSurfaceDistances` (fast marching, f32, approximate) | 61.5 | 61.9 | 67.9 | 67.9 | 10 |

#### medium (15202 v, 30400 f), 4 sources

| Copies | Lane | Implementation | One-hit ms | Median ms | p95 ms | p99 ms | Samples |
|---|---|---|---|---|---|---|---|
| x1 | cpu-only | Crater `Edge` (edge graph, upper bound) | 2.733 | 1.354 | 1.881 | 1.881 | 10 |
| x1 | cpu-only | Crater `Exact`, one thread per field | 106 | 109 | 140 | 140 | 10 |
| x1 | cpu-only | Crater `Exact` field + `exact_path_to` | 102 | 106 | 128 | 128 | 10 |
| x1 | CPU | MeshLib `computeSurfaceDistances` (fast marching, f32, approximate) | 8.545 | 9.055 | 12.0 | 12.0 | 10 |
| x10 | cpu-only | Crater `Edge` (edge graph, upper bound) | 28.4 | 29.8 | 40.3 | 40.3 | 10 |
| x10 | cpu-only | Crater `Exact`, one thread per field | 960 | 939 | 1240 | 1240 | 10 |
| x10 | cpu-only | Crater `Exact`, fields in parallel (rayon) | 126 | 125 | 133 | 133 | 10 |
| x10 | CPU | MeshLib `computeSurfaceDistances` (fast marching, f32, approximate) | 58.5 | 58.1 | 67.3 | 67.3 | 10 |

#### huge (261634 v, 523264 f), 1 source

| Copies | Lane | Implementation | One-hit ms | Median ms | p95 ms | p99 ms | Samples |
|---|---|---|---|---|---|---|---|
| x1 | cpu-only | Crater `Edge` (edge graph, upper bound) | 65.8 | 65.8 | 65.8 | 65.8 | 1 |
| x1 | cpu-only | Crater `Exact`, one thread per field | 22750 | 22750 | 22750 | 22750 | 1 |
| x1 | CPU | MeshLib `computeSurfaceDistances` (fast marching, f32, approximate) | 195 | 135 | 151 | 151 | 3 |
| x1 | CPU | MeshLib `computeGeodesicPath` (FMM + 100 reducePath, f32, locally shortest) | 163 | 165 | 165 | 165 | 1 |
| x10 | cpu-only | Crater `Edge` (edge graph, upper bound) | 765 | 765 | 765 | 765 | 1 |
| x10 | cpu-only | Crater `Exact`, fields in parallel (rayon) | 32109 | 32109 | 32109 | 32109 | 1 |
| x10 | CPU | MeshLib `computeSurfaceDistances` (fast marching, f32, approximate) | 4632 | 5599 | 6205 | 6205 | 3 |

#### huge (261634 v, 523264 f), 4 sources

| Copies | Lane | Implementation | One-hit ms | Median ms | p95 ms | p99 ms | Samples |
|---|---|---|---|---|---|---|---|
| x1 | cpu-only | Crater `Edge` (edge graph, upper bound) | 62.6 | 62.6 | 62.6 | 62.6 | 1 |
| x1 | cpu-only | Crater `Exact`, one thread per field | 24873 | 24873 | 24873 | 24873 | 1 |
| x1 | CPU | MeshLib `computeSurfaceDistances` (fast marching, f32, approximate) | 154 | 141 | 167 | 167 | 3 |
| x10 | cpu-only | Crater `Edge` (edge graph, upper bound) | 746 | 746 | 746 | 746 | 1 |
| x10 | cpu-only | Crater `Exact`, fields in parallel (rayon) | 47196 | 47196 | 47196 | 47196 | 1 |
| x10 | CPU | MeshLib `computeSurfaceDistances` (fast marching, f32, approximate) | 5606 | 7400 | 8135 | 8135 | 3 |

#### Accuracy against the exact field (copy 0)

| Scale | Sources | Windows propagated | Pseudo-sources | `Edge` max / mean rel. excess | MeshLib FMM max / mean rel. error | FMM vertices below exact | Exact path length | MeshLib path length |
|---|---|---|---|---|---|---|---|---|
| small | 1 | 7,549 | 271 | 0.0505 / 0.0111 | 0.0209 / 0.00541 | 19 of 481 | 3.121560744 | 3.121560743 |
| small | 4 | 6,272 | 271 | 0.365 / 0.0436 | 0.211 / 0.0216 | 37 of 478 | - | - |
| medium | 1 | 899,296 | 7,720 | 0.0717 / 0.0152 | 0.0106 / 0.00276 | 166 of 15201 | 3.159971568 | 3.160059105 |
| medium | 4 | 787,695 | 7,720 | 0.415 / 0.0582 | 0.208 / 0.0114 | 168 of 15198 | - | - |
| huge | 1 | 76,609,488 | 131,732 | 0.0755 / 0.0173 | 0.00361 / 0.000999 | 2390 of 261633 | 3.161717318 | 3.161774872 |
| huge | 4 | 63,171,739 | 131,730 | 0.426 / 0.0701 | 0.203 / 0.00456 | 1740 of 261630 | - | - |

`Edge` excess and MeshLib error are relative to the exact field, per vertex
(max and mean over reached vertices); the large 4-source maxima are vertices
next to a source, where the absolute error is small. "FMM vertices below
exact" counts vertices where fast marching reports less than the true surface
distance (by more than `1e-9` relative), i.e. a distance no path achieves.
MeshLib's straightened path is longer than the exact geodesic by `2.8e-5`
(medium) and `1.8e-5` (huge) relative: `reducePath` finds a locally shortest
path, not the global one.

### Reading the numbers

- Exact is the only mode here that returns the true polyhedral distance and
  the true shortest path. It is best for measurement, inspection and
  anything where a distance must not be over- or under-reported; the
  approximate MeshLib field undershoots the true distance on 1 % of vertices
  and overshoots elsewhere by up to 0.36 % (huge, 1 source), the edge graph
  overshoots by up to 7.5 %.
- Cost grows as `N^1.5` on this mesh family: about half of the vertices of
  the deformed sphere are saddles (angle sum above `2*pi`), and each one
  opens a shadow wedge whose windows run across the remaining surface
  (`windows_propagated`: 7.5 k small, 0.90 M medium, 76.6 M huge; 76.6 / 0.90
  = 85, against `(261634 / 15202)^1.5` = 71). Per window the solver spends
  about 0.15-0.3 us. Small fields take 0.6 ms (MeshLib FMM 0.15 ms), medium
  0.11-0.14 s (FMM 5-9 ms), huge 23-25 s (FMM 0.14 s). Giant extrapolates to
  about 0.9 G windows, several minutes per field.
- Many fields at once: `exact-par` (one field per thread, rayon) is 6.7-8.5x the
  serial throughput at small/medium x10 (medium: 126 ms for ten fields, about
  the cost of one) and computes ten huge fields in 32 s (4 sources: 47 s),
  where one takes 23 s.
- `exact_path_to` adds no measurable time to a field (the trace walks one
  unfolding chain).

### Optimizations kept and tried

| Change | Medium windows propagated | Medium exact median | Kept |
|---|---|---|---|
| Vertex-distance trimming only (first version) | 3,242,938 (4 sources) / 4,543,523 (1 source) | 570-620 ms | base |
| + shadow-cone emission at saddles, + third-vertex child pruning | 899,296 | 110-136 ms | yes |
| + 3 remembered sample distances per facet edge (trim against them) | 879,757 | slower (extra trims) | no |
| + split windows dominated around a sample point | 1,352,166 | slower | no |
| + 15 sample distances per facet edge | 860,669 | slower | no |

The sample experiments show that the surviving windows are not dominated at
points of their edges: on this mesh family the window count is close to the
intrinsic complexity of the exact field, so further speed has to come from a
cheaper per-window step or from parallel fields, not from more pruning.

### Round 2: radix heap and one-angle-two-sides (kept)

Two changes, both exact, both kept:

- **Monotone radix heap** instead of the binary heap (FWP's observation that
  global priority-queue management is a large share of window propagation).
  Keys are the bits of non-negative `f64` distances and never decrease; an
  event lives in the bucket of the highest bit in which its key differs from
  the last popped key, so a push is O(1) and pops come in the same
  `(distance, id)` order as before. The Huge queue holds about 107 K live
  events, so this saves cache misses on every one of the 76 M window events.
- **One angle, two sides** (the provable part of VTP's Rule 1, a
  generalisation of Chen-Han's one-angle-one-split): per facet edge the
  solver remembers the shortest path to the opposite corner `c` through that
  edge and the edge point `sp` it crosses at. A later window with a strictly
  longer path to `c` may only continue to the left exit edge from the part of
  its interval left of `sp`, and to the right exit edge from the part right of
  `sp`: every other path crosses the remembered path's last segment `sp -> c`
  at a point `y` where that path is strictly shorter
  (`d'(y) + |y c| = d'(c) < d(c) <= d(y) + |y c|`).

A/B (release, `exact` lane, 1 source, one copy; same binary with temporary
switches, configurations interleaved, every round in lock holds of at most
3 minutes; medium: 10 samples after warm-up, median; huge: one call per run).
All four configurations return the same path length bit for bit and pass the
11 exactness tests. Round 3 (huge) repeats three configurations in one hold,
because round 2's last hold ran about 50 % slow for both configurations in it
(machine load):

| Scale | Configuration | Round 1 median ms | Round 2 median ms | Windows propagated | Field |
|---|---|---|---|---|---|
| medium | binary heap, no OATS (committed 9cb0c065) | 102 | 98.5 | 899,296 | same path length |
| medium | binary heap + one-angle-two-sides | 96.9 | 106 | 893,836 | same path length |
| medium | radix heap, no OATS | 98.6 | 94.6 | 899,296 | same path length |
| medium | radix heap + one-angle-two-sides | 89.2 | 90.8 | 893,836 | same path length |
| huge | binary heap, no OATS (committed 9cb0c065) | 22509 | 20654 | 76,609,488 | same path length |
| huge | binary heap + one-angle-two-sides | 16873 | 27868 | 76,454,277 | same path length |
| huge | radix heap, no OATS | 16276 | 17952 | 76,609,488 | same path length |
| huge | radix heap + one-angle-two-sides | 15681 | 25140 | 76,454,277 | same path length |

| Huge round 3 (one hold) | Median ms |
|---|---|
| binary heap, no OATS (committed 9cb0c065) | 32920 |
| radix heap + one-angle-two-sides | 21895 |
| radix heap, no OATS | 21220 |

Verdict: the radix heap is 20-35 % faster at Huge in every same-hold pair and
4-8 % at Medium. One-angle-two-sides prunes only 0.2-0.6 % of the windows on
this mesh family; it is neutral at Huge (-4 % / +3 % in the two same-hold
pairs) and 6-8 % faster at Medium, and it is exact, so it stays. Combined:
Medium 89-91 ms (was 98-102 ms in the same holds), Huge 15.7-21.9 s (was
20.7-32.9 s). The full matrix above was measured before these changes.
Raw JSON: `benchmarks/results/2026-11-07-windows-exactgeo/ab/`.

### Next steps

- **GPU (lanes 1 and 2): PCH.** A PCH-style exact parallel formulation exists
  (see the lane table). A WebGPU port needs `f64` emulation in WGSL
  (double-`f32` or soft-`f64`; WGSL has no `f64`), per-vertex `f64`
  atomic-min from 32-bit atomics, and re-emission of shadow cones when a
  pseudo-source's distance improves (PCH is label-correcting). Results would
  match the CPU field within the documented bound, not bit for bit. PCH's own
  numbers (82 M windows in 8.1 s on a GTX 580 with native `f64`) suggest a
  2-4x gain over this CPU path at Huge on an RTX 4090; not yet built.
- **Giant:** not measured. Projection from the `N^1.5` window growth: about
  0.9 G windows, several minutes per field at about 0.2-0.3 us per window,
  more than one 3-minute timing hold.
- **CPU:** VTP's per-edge window lists (pairwise pruning between adjacent
  windows) are the remaining literature step; on this mesh family the
  window-domination experiments above suggest little headroom from pruning,
  so per-window cost is the lever.

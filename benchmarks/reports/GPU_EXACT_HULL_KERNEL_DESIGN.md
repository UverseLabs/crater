# GPU exact convex hull: design notes for the next step (WIP, 2026-11-08)

Branch `gpu-w7/hull`. Scorecard row 25 (convex hull 3D, 0.95-2.91x vs the
CPU) and row 44 (Minkowski Medium vs Manifold) both stop at the exact CPU
hull. This note records what the existing GPU path already does, what a
survivor census on the screen fixtures shows, and the plan for a GPU exact
hull stage. Nothing here changes a production path yet.

## 1. The certified pre-filter already exists

`GpuConvexHull` (`crates/crater/src/gpu_convex.rs`, CPU stages in
`convex/gpu_support.rs`, measured in `GPU_CONVEX_HULL_SCREEN.md`) is already
an Akl-Toussaint pre-filter with rigorous f32 bounds:

1. extreme points for 256 Fibonacci directions, their exact hull (the coarse
   inner polytope), and a certified f32 "strictly inside" test of every point
   against its faces (`n.p - w < -(alpha |p|_1 + beta)`);
2. the same with 2048 directions on the coarse candidates;
3. per survivor, the direction cells (8 octants x 3 dominant axes) it may
   support; 24 exact CPU hulls, one per cell, then the CPU's canonical solid
   assembly.

Only points certified strictly inside are dropped, so the output equals
`convex_hull_3d` bit for bit (tests: `tests/gpu_convex.rs`, the
`survivor_cells_reproduce_cpu_hull_*` unit tests). Inputs below 65,536
points (Small, Medium) take the CPU path.

So "pre-filter on the GPU, then the exact CPU hull of the survivors" is the
current design at Huge/Giant. The open question is how much of the CPU hull
is left once the filter has done its job.

## 2. Survivor census (this branch)

`convex/gpu_support.rs`, `mod survivor_census`, emulates both GPU stages on
the CPU (same direction set, same faces, the shader's f32 test order,
`classify_cpu`) on the screen fixture (`primitives::deformed_sphere(1.0, s, r)`
vertices) and checks `hull_3d_from_survivors == convex_hull_3d` exactly at
every scale. Times are the best of three on the shared machine (other agents
were compiling), CPU only, no GPU lock needed.

| Scale | n | Candidates | Survivors | Hull vertices | Survivors / hull vertices | Cell memberships (per survivor) | cpu-full ms | Survivor assembly ms | cpu-geometry ms | Survivor-only geometry ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | 482 | 126 (26.1%) | 124 (25.7%) | 122 (25.3%) | 1.016 | 994 (8.02) | 0.166 | 1.137 | 0.108 | 0.049 |
| Medium | 15,202 | 1,382 (9.09%) | 907 (5.97%) | 883 (5.81%) | 1.027 | 2,516 (2.77) | 2.848 | 1.993 | 1.871 | 0.665 |
| Huge | 261,634 | 22,031 (8.42%) | 12,689 (4.85%) | 10,282 (3.93%) | 1.234 | 23,436 (1.85) | 35.6 | 12.5 | 26.2 | 13.7 |
| Giant | 1,325,954 | 111,159 (8.38%) | 63,808 (4.81%) | 47,566 (3.59%) | 1.341 | 114,935 (1.80) | 177.4 | 40.6 | 130.4 | 90.3 |

Raw output: `results/2026-11-08-windows-w7-hull/census-cpu-emulation.txt`
(`cargo test --profile correctness -p crater-mesh --features gpu --lib -- survivor_census orient_filter --include-ignored --nocapture --test-threads 1`).
The Giant survivor count (63,808) matches the GPU's survivor list in the
screen's stage profile (64k); the GPU breaks direction ties differently, so
its counts can differ slightly.

Columns:

- **candidates**: points left after the coarse stage;
- **survivors**: points left after the fine stage, i.e. what the GPU
  downloads today;
- **hull vertices**: `vertex_sources.len()` of the CPU hull, the floor for any
  exact pre-filter (a hull vertex can never be discarded);
- **memberships**: the sum over survivors of their direction cells, i.e. the
  points the 24 per-cell hulls process;
- **cpu-full / cpu-geometry**: `convex_hull_3d` / `convex_hull_geometry_3d`
  of all points;
- **survivor assembly**: `hull_3d_from_survivors` (per-cell hulls plus
  canonical assembly), the CPU part of today's GPU path;
- **survivor-only geometry**: `convex_hull_geometry_3d` of the survivor
  coordinates alone (the plain "filter, then CPU hull" plan).

Reading:

- **The pre-filter is at its floor.** Survivors are 1.02-1.03x the hull
  vertices at Small/Medium and 1.23-1.34x at Huge/Giant. A perfect exact
  filter could remove at most about 2,400 (Huge) and 16,000 (Giant) more
  points, and nothing at Small/Medium. A better pre-filter will not move the
  hull rows; the exact hull of the remaining ~5% is the cost.
- **Survivors are the expensive points.** The plain CPU hull of the Giant
  survivors alone takes 90 ms against 130 ms for all 1.33M points. Two
  effects, not yet separated: almost every survivor is on or next to the
  hull, and 63,808 survivors fall below `PARTITION_HULL_MIN_POINTS`
  (65,536), so they take the serial path while the full input takes the
  partitioned parallel one. At Medium the survivors' hull takes 0.67 ms
  against 1.87 ms (2.8x less), at Huge 13.7 ms against 26.2 ms.
- **The plain CPU hull of the survivors is not bit-identical, by contract
  (resolved 2026-11-08, section 2c).** `convex_hull_geometry_3d` returns the
  conflict hull's own triangles in construction order (`mesh_from_hull_faces`:
  no coplanar merge, no canonical fan, and source-order vertices between
  4,096 and 65,535 points). It differs from `convex_hull_3d(..).geometry`
  even on the complete input, at every scale
  (`geometry_only_equals_full_on_all_points=false`), so comparing two
  geometry-only hulls of different point sets compares two construction
  orders. It is not an index-mapping error: the conflict hull of the unique
  survivors, merged into facets and run through the canonical assembly with
  the original indices, equals `convex_hull_3d` at all four scales
  (`canonical_survivor_hull_equal=true`). The assembly that keeps the
  original indices, `hull_3d_from_survivors`, is exact; it is asserted
  equal at every scale.
- **Assembly with facets costs more than the plain hull at small sizes.**
  The survivor assembly (24 cells, with facets and dispositions) takes
  1.14 / 1.99 ms at Small / Medium against 0.05 / 0.67 ms for the
  survivors' plain geometry hull; each survivor sits in 8.0 (Small) or
  2.8 (Medium) cells there. Section 2b tries a single cell, like for like:
  exact, but slower except at Small, so the per-cell split pays through its
  parallelism and the gap is elsewhere in the assembly.
- Times are CPU only, best of three on a machine shared with other agents'
  builds; cpu-full at Giant (177 ms) is above the screen's 112 ms median for
  that reason.

## 2b. Tried and reverted: single-cell survivor assembly

Hypothesis: below some survivor count, one exact hull of all survivors beats
24 per-cell hulls (each Medium survivor sits in 2.8 cells). The mode
(`assemble_survivors_with(.., single_cell)`, patch in
`results/2026-11-08-windows-w7-hull/single-cell-assembly.patch`) runs one
`conflict_hull` over all unique survivors and keeps every facet. It is
exact: the survivors contain every point on the input hull's boundary, so
their hull is the input's, and the canonical assembly sorts the polygons.
Both modes were asserted equal on the four census fixtures and on the
degenerate inputs of `survivor_cells_reproduce_cpu_hull_on_degenerate_inputs`
(lattice cube with duplicates, box surface, octahedron with facet points).

Full solid assembly with facets, best of three, same run
(`results/2026-11-08-windows-w7-hull/census-single-cell-ab.txt`):

| Scale | Survivors | 24 cells ms | One cell ms |
|---|---:|---:|---:|
| Small | 124 | 0.940 | 0.671 |
| Medium | 907 | 2.070 | 2.416 |
| Huge | 12,689 | 7.476 | 20.126 |
| Giant | 63,808 | 32.433 | 119.502 |

One cell wins only at Small, which the GPU path never serves (65,536-point
minimum), and loses from Medium up: the 24 cell hulls run in parallel, the
single conflict hull does not. Reverted; production keeps 24 cells. Note
that `convex_hull_geometry_3d` of the survivor coordinates (0.64 ms at
Medium, geometry only) is much cheaper than either assembly with facets
(2.1-2.4 ms). Something in the assembly with facets (facet lists,
validation, or the conflict-hull variant) costs about 1.5 ms more there;
it is not profiled yet.

## 2c. Survivor assembly profile and the geometry mismatch (2026-11-08)

`assemble_survivors` is now three functions (`unique_survivors`,
`cell_polygons`, `assemble_polygons_parallel`), so the ignored test
`survivor_census::survivor_profile` times each stage on the census
survivors (best of 5-9, CPU only, a machine at 100% load from other
agents' builds, so only the interleaved columns compare reliably):

| Scale | Survivors | Polygons | unique_survivors ms | cell_polygons ms | sort+dedup ms | assembly with facets ms | solid_is_valid ms | hull_3d_from_survivors ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | 124 | 240 | 0.024 | 0.333 | 0.003 | 0.66 | 0.281 | 1.136 |
| Medium | 907 | 1,758 | 0.114 | 0.817 | 0.031 | 1.25 | 0.621 | 2.853 |
| Huge | 12,689 | 20,556 | 0.839 | 4.512 | 0.33 | 4.1 | 1.164 | 11.011 |
| Giant | 63,808 | 95,119 | 2.302 | 27.194 | 5.9 | 10.2 | 2.953 | 35.445 |

(`results/2026-11-08-windows-w7-hull/survivor-profile-base.txt`; sort and
assembly columns are net of the test's polygon clone.) The 24 cell hulls
dominate at every scale; at Medium the assembly with facets and the
validation (rayon fan-out over 1,758 polygons) cost as much as the cells.

Geometry mismatch (open finding of section 2): resolved above. The test
also asserts that the canonical remap of the survivors' plain conflict hull
equals `convex_hull_3d` at all four scales. That canonical remap is the
single-cell assembly of section 2b, so it is exact but not faster from
Medium up; the plain survivor hull cannot replace the 24 cells where the
GPU path runs (65,536 points and more). A partitioned survivor hull does
not help either: at Giant 47,566 of the 63,808 survivors are hull
vertices, so partition hulls would drop at most a quarter of the points
and the final serial conflict hull over the rest stays (section 2: 90 ms
serial survivor hull against 21-27 ms for the 24 parallel cells).

Changes measured with interleaved CPU A/B in the same process
(`survivor-profile-ab-queue-and-sort.txt`; min / median ms):

| Scale | Cells, heap queue (base) | Cells, depth-first queue | Polygon sort, vectors (base) | Polygon sort, packed keys |
|---|---|---|---|---|
| Small | 0.457 / 1.007 | 0.248 / 1.032 | 0.013 / 0.014 | 0.071 / 0.510 |
| Medium | 1.116 / 1.302 | 0.904 / 1.113 | 0.080 / 0.094 | 0.324 / 0.665 |
| Huge | 6.668 / 9.981 | 6.062 / 14.110 | 1.211 / 2.720 | 3.653 / 5.829 |
| Giant | 22.326 / 28.750 | 16.077 / 20.348 | 3.534 / 5.125 | 3.968 / 4.443 |

- **Depth-first cell hulls (kept after the GPU-lane A/B in
  `GPU_CONVEX_HULL_SCREEN.md`, section 2026-11-08: Giant x1 gpu-full
  median 49.8 to 43.1 ms over 12 interleaved rounds, Huge x1 better in all
  lanes, x10 within noise; Minkowski Giant x1 gpu-cpu 95.1 to 85.9 ms).**
  The cell members are survivors, about
  three quarters of them hull vertices, so they are the boundary-concentrated
  clouds for which `solid_3d` already schedules the partition-reduced
  conflict hull depth first (`Vec<HeapCandidate>`). The queue only changes
  the construction order; the facet perimeters are the same (asserted on
  every A/B round and by the survivor-cell unit tests, degenerate inputs
  included).
- **Packed-key polygon sort (reverted).** Exact, but not faster: each cell
  emits its facets already sorted, so pdqsort on the vectors is cheap, and
  the key gather is a serial random-access pass. Code in
  `packed-key-polygon-sort.rs.txt`.

## 3. Exactness contract for any GPU hull stage

The CPU result is a deterministic function of the exact facet set:
`assemble_survivors` and the CPU path both reduce to "for every hull facet,
the set of input points on its plane", then the shared canonical assembly
(`facet_polygon` starts every perimeter at its smallest point index, vertex
order is input order of the used points, `mark_hull_sources` sets
dispositions). Therefore a GPU stage is exact iff it produces the same set of
facet point sets; it does not have to reproduce the CPU's construction order.

Proof obligations for any candidate-generating stage:

- **soundness**: every emitted facet plane supports all input points (no
  point strictly above), decided by exact orientation signs;
- **completeness**: the emitted facets close up. If the union of supporting
  facets is a closed 2-manifold, it is the whole boundary of the hull (a
  closed surface inside the boundary sphere of a 3-polytope is the whole
  sphere), so no facet is missing;
- **coplanar grouping**: coplanar triangles are merged by exact zero
  orientation tests, then the existing `facet_polygon` builds the perimeter.

Any cell (of the 24) whose GPU result fails a check is recomputed by the
existing exact CPU per-cell hull, so a failed certification costs time,
never exactness.

## 4. Proposed GPU stage: star-shaped surface plus exact flips

Recommended over GPU quickhull (sequential horizon walks, poor fit) and over
star splaying alone (Shewchuk; used by gHull, Gao et al. 2013; it needs an
approximate hull first and remains a repair option). Based on Gao et al.,
"Flip-flop: convex hull construction via star-shaped polyhedron in 3D"
(I3D 2013), adapted to the existing pipeline:

1. **Center.** Pick an f32 point `o` strictly inside the coarse inner
   polytope (rounded centroid of its simplex, verified with exact
   `orient3` against the simplex faces). Every predicate below is then an
   orientation of four f32 points (input points and `o`).
2. **Initial star-shaped surface from the inner polytope.** Each survivor is
   assigned to the inner-polytope face its ray from `o` crosses (f32 is
   enough; the assignment is verified, not trusted). Per face, the assigned
   survivors plus the face's three corners are triangulated in the central
   projection onto the face plane; orientation in that projection is
   `orient3(o, a, b, c)` on the original points, so the triangulation is
   exact without computing projected coordinates. Faces hold about
   survivors / faces points each (16-32 at Giant), one workgroup per face.
3. **Flips.** For every edge `(a, b)` with triangles `(a, b, c)` and
   `(b, a, d)`: if `d` is strictly above the plane of `(a, b, c)` and the
   flipped pair stays star-shaped around `o`, flip to `(c, d)`. Reflex
   vertices of degree three are removed ("flop"). Rounds run on the GPU with
   an independent-set rule (an edge flips only if no adjacent edge flips in
   the same round) and a changed-flag, until no flip applies.
4. **Certification.** At the fixed point every edge is convex or flat, which
   for a star-shaped closed surface means it is the hull boundary
   (local convexity of a closed surface implies global convexity). Interior
   survivors that are still vertices are exactly the flopped ones, so the
   vertex set is the hull's (plus non-extreme points on facets, which the
   canonical assembly drops as today). Coplanar grouping uses the exact-zero
   flip tests.
5. **Assembly.** First the existing CPU canonical assembly from the facet
   point sets. Later, the canonical order on the GPU: sort the facets by
   smallest point index, perimeters by the same rule, so the GPU-only lane
   gets a resident hull.

**Predicates.** All decisions are `orient3` signs of four f32 points. The
GPU evaluates a certified f32 filter (prototype:
`gpu_support::orient3_f32_filter`, Shewchuk's `o3derrboundA` for f32,
doubled, plus a flush-to-zero term), and undecided cases go to an exact
path: soft-f64 expansion on the GPU (`GPU_EXACT_CONTAINMENT.md`) or a
compact list for the CPU's `orient3`. The census below measures how often
the filter leaves a flip or support test undecided on the screen fixture.

| Scale | Hull triangles | Flip tests | Undecided | Exact zeros | Support tests | Undecided | Exact zeros |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small | 240 | 360 | 1 (0.28%) | 0 | 960 | 0 | 6 |
| Medium | 1,762 | 2,643 | 3 (0.11%) | 4 | 7,048 | 0 | 1 |
| Huge | 20,560 | 30,840 | 133 (0.43%) | 4 | 82,240 | 0 | 1 |
| Giant | 95,128 | 142,692 | 1,531 (1.07%) | 9 | 380,512 | 250 (0.07%) | 1 |

Flip tests: every hull edge's triangle against the opposite vertex of its
neighbour (the hardest predicate of a flip algorithm: nearly coplanar on a
fine sphere). Support tests: every hull triangle against four random input
points. "Undecided" counts nonzero signs the f32 filter left to the exact
path; exact zeros are never certified and always take the exact path.

Reading: about 1% of the flip predicates at Giant (1,531) and 0.07% of the
support tests need the exact path, so a compact undecided list (12 bytes of
indices per predicate) or a soft-f64 fallback on the GPU is cheap. The
filter never disagreed with the exact `orient3` here, nor in
`filter_never_disagrees_with_the_exact_sign` (200,000 cases at coordinate
scales 1e-30 to 1e11, a third of them near-coplanar).

## 5. Expected gains and risks

- **Giant, `gpu-cpu`.** The 24 per-cell hulls (12-19 ms) become flip rounds
  on about 2 x survivors triangles; the canonical assembly (10-17 ms) stays
  on the CPU in the first version. A GPU-side assembly is required for a
  `gpu-only` lane and for 5x against the CPU fallback (112 ms; 5x needs
  22 ms per call including the 5.7 ms Gen1 upload, or about 17 ms from a
  resident asset).
- **Medium and Minkowski Medium.** Below 65,536 points the round trips
  dominate (three today). The census bounds what an exact filter can give
  there: the survivors' hull takes 0.64-0.67 ms against 1.87-1.89 ms for
  `cpu-geometry`, so an exact filter plus an index-preserving assembly
  must cost under about 1.2 ms to pay; today's assembly with facets alone
  takes 2.1 ms at Medium (section 2b). The GPU filter costs at least two submissions; a CPU
  Akl-Toussaint filter with few directions (8-26 extremes) is the cheaper
  candidate at this size and needs measuring. Minkowski Medium's floor
  (about 1.7 ms, 5x vs Manifold needs 1.3 ms) is the same hull.
- **Risks.** Flip rounds on near-flat regions (many coplanar or almost
  coplanar triangles: lattice-like or CAD inputs) need many undecided
  predicates and rounds; the per-cell CPU fallback bounds the worst case.
  WGSL rules from the brief apply: no reliance on `fma` fusion (the filter's
  bound only gets tighter if fused), no integers stored as f32 bits, barriers
  only in uniform control flow under constant loop bounds for D3D12/FXC, and
  a `tests/*_dx12.rs` compile test per new entry point.

## 6. Next steps

1. **Medium, CPU side:** (profiled 2026-11-08, section 2c: cells 0.82 ms,
   assembly with facets 1.25 ms, validation 0.62 ms; open) a geometry-only,
   index-preserving assembly near the survivors' plain hull cost (0.64 ms)
   would make a cheap CPU Akl-Toussaint filter (8-26 extremes) pay for
   Medium hulls and the Minkowski Medium hull. Keep only if the medians
   drop in interleaved A/B runs. (Single-cell assembly: tried, slower, see
   section 2b.)
2. Write the flush-to-zero error term of `orient3_f32_filter` as a proof
   (it is a first-order bound today) and port the filter to WGSL with a
   DX12 compile test.
3. CPU reference of section 4 (center, per-face triangulation, flip loop)
   behind `#[cfg(test)]`, checked against `convex_hull_3d` on the census
   fixtures and the degenerate cases of
   `survivor_cells_reproduce_cpu_hull_on_degenerate_inputs`; count flip
   rounds per scale.
4. WGSL kernels for the initial surface and the flips, one submission with
   an indirect-dispatch flip loop; measure rounds and undecided predicates
   per scale.
5. Replace the 24 per-cell CPU hulls in `assemble_survivors` by the GPU
   facet sets, keeping the per-cell CPU hull as the fallback.
6. GPU canonical assembly for the `gpu-only` lane; then the three-lane matrix
   per the brief.

## 7. 2026-11-08 (wave 8): steps 1 and 3, measured

Branch `gpu-w8/hull` (continues `gpu-w7/hull`). Raw output:
`results/2026-11-08-windows-w8-hull/`. All CPU numbers come from the
ignored tests `survivor_census::akl_toussaint_medium_ab` and
`flip_flop_reference::flip_flop_reference_census` (`--include-ignored
--nocapture --test-threads 1`). The machine ran at 90-100% CPU load from
other agents' builds, so only interleaved arms of the same run compare.

### Step 1: CPU Akl-Toussaint filter below 32,768 points (rejected)

`convex_hull_3d` already has an exact, index-preserving Akl-Toussaint
filter (`prefilter_solid_points`: 26 axis and diagonal extremes, their
exact hull, then "drop only points strictly inside every face" by exact
`orient3`). Dropped points keep no role in the canonical assembly, so the
result is unchanged. Below 32,768 points it is off. The test now passes the
threshold explicitly (`convex_hull_3d_with`) and runs an interleaved A/B
(filter off, filter on), asserting that the two `ConvexHull3d` values are
equal, field for field, in every round.

| Input | Points | Kept by the filter | Hull vertices | Base median ms | Filtered median ms | Run |
|---|---:|---:|---:|---:|---:|---|
| Hull Medium (deformed sphere 160x96) | 15,202 | 8,529 (56.1%) | 883 | 3.316 | 4.467 | 1 (61 rounds) |
| Hull Medium | 15,202 | 8,529 (56.1%) | 883 | 4.958 | 91.2 | 2 (101 rounds, heavier load) |
| Minkowski Medium survivors (emulated) | 1,179 | 1,179 (100%) | 1,130 | 1.882 | 2.614 | 1 |
| Minkowski Medium survivors | 1,179 | 1,179 (100%) | 1,130 | 2.563 | 19.87 | 2 |

Rejected. On a near-sphere, 26 directions leave 56% of the points, and the
filter (a seed hull plus a rayon pass of every point against about 50
faces) costs 1.2-3.5 ms. That is more than the 0.6 ms it saves in the
conflict hull (1.90 to 1.32 ms). Under load the rayon pass collapses (91 ms
median in run 2). The Minkowski Medium survivor set is already at the
floor: the GPU's two certified stages leave 1,179 unique points, and 1,130
of them (95.8%) are hull vertices. No exact filter can remove more than 49
points there, so step 1 cannot reach the 1.3 ms that 5x against Manifold
needs.

**What the Minkowski Medium hull costs (base serial path, best of 61,
run 1).** Prepare 0.005 ms, conflict hull 0.91 ms, facet discovery
0.25 ms, assembly with facets 0.21 ms, validation 0.06 ms, about 1.6 ms in
all.

### Step 1b: depth-first queue for the direct survivor hull (kept)

The survivors are a boundary-concentrated cloud. `solid_3d` already builds
those depth first on partition-reduced input, and `gpu-w7/hull` did the
same for the 24 cell hulls. `gpu_minkowski::survivor_set_hull` hulls
survivor sets of up to 8,192 points directly; it now calls
`convex::convex_hull_3d_boundary_points`, the serial path with the
`Vec<HeapCandidate>` queue. Only the construction order changes: the facet
sets, and therefore the canonical result, are the same. The CPU A/B asserts
it on every round, and every screen run checks its last call against
`convex_minkowski_prepared`.

CPU, interleaved, run 2 (101 rounds):

| Input | Heap queue (base) min / median ms | Depth-first min / median ms | Conflict hull alone, heap / depth-first ms |
|---|---|---|---|
| Minkowski Medium survivors | 2.071 / 2.815 | **1.814 / 2.361** | 1.214 / 0.950 |
| Hull Medium (raw cloud, not changed) | 4.055 / 4.945 | 5.079 / 6.082 | 2.597 / 3.205 |

On raw, unreduced clouds, depth first is slower, as the `solid_3d` comment
says, so `convex_hull_3d` keeps the heap. The GPU-lane A/B is in
`GPU_MINKOWSKI_SCREEN.md` (section 2026-11-08, wave 8).

### Step 3: CPU reference of the flip-flop stage (incomplete; GPU work not started)

`flip_flop_reference` (test-only, in `convex/gpu_support.rs`) implements
section 4 with exact `orient3` decisions throughout:

- **Seed.** The exact hull of the simplex and the 26 extremes is `F0`. The
  center `o` is the f32-rounded centroid of `F0`'s vertices, verified
  strictly inside every face.
- **Insertion.** Points strictly inside `F0` are dropped. Every other point
  goes into a star-shaped surface by its central projection from `o`:
  - inside a projected triangle: a split into three triangles;
  - on a plane through `o` and an edge: an edge split;
  - on the ray of an existing vertex: the farther point is kept, since the
    nearer of two points on a ray from an interior `o` is interior.
- **Rounds.** Each round runs reflex-edge flips whose flipped pair stays
  visible from `o`, and flops of reflex degree-3 vertices. An
  independent-set rule lets each triangle change at most once per round.
- **Certification and assembly.** At the fixed point, no edge may be
  reflex. Then the canonical assembly runs (`discover_facets_from_faces`
  and `assemble_solid_owned`).

| Fixture | Points | Hull vertices | Equal to `convex_hull_3d` | Rounds | Flips | Flops | Edge splits | Stuck reflex edges |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Small (32x16) | 482 | 122 | **yes** | 16 | 361 | 168 | 0 | 0 |
| Lattice cube with duplicates | 247 | 8 | **yes** | 1 | 0 | 0 | 84 | 0 |
| Box surface | 3,000 | 39 | **yes** | 14 | 496 | 0 | 377 | 0 |
| Octahedron with facet points | 54 | 6 | **yes** | 1 | 0 | 0 | 16 | 0 |
| Medium (160x96) | 15,202 | 883 | **no: stuck** | 83 | 24,014 | 7,029 | 0 | 1,256 |

The reference is exact wherever it certifies: it matched `convex_hull_3d`
field for field on every certified fixture, including the coplanar and
collinear ones. At Medium it reaches a fixed point that still has 1,256
reflex edges. None of them can be flipped (the flipped pair would not be
visible from `o`), and their reflex endpoints have degree above 3, so no
flop applies.

A second rule tried to fix this: flip another edge of the blocked endpoint
to lower its degree, using only flips whose new edge is convex or flat. It
cycles. At Medium it ran for 20,000 rounds (108,836 degree flips) and still
left 1,275 reflex edges (`flip-flop-reference-census.txt`; the committed
test now caps the rounds at 2,000).

The degree reduction in Gao et al. needs a termination argument this
reference does not have yet. Until there is one, step 4 (WGSL flip rounds)
is not started, as the plan's gate requires: steps 1-3 must first be
bit-identical *and* converge. A failed certification only costs time, never
exactness, because the stuck case falls back to the exact CPU hull.

**Next candidates.**

1. Replace degree reduction with a local re-hull of the stuck vertex's
   star: the exact conflict hull of the link plus the vertex, where only
   facets visible from `o` replace the star. This needs a proof that the
   replacement keeps the surface star-shaped.
2. Or seed `F0` from the GPU's 2,048-direction inner polytope instead of
   the 26 extremes. Each cone then holds about 16-32 points, so stuck
   regions are smaller, and a per-cone exact CPU fallback is cheap.

## 2026-11-14 (wave 13): small FXC modules, no accepted exact GPU hull

Branch `gpu-w13/hull` evaluates materially separate kernels instead of
repeating wave 11's monolithic cell construction/certification shader.
The complete experiment record (`results/2026-11-14-windows-w13-hull/README.md`)
contains source, raw logs, exact coverage diagnostics, and provenance limits.
No production library path changes, and section 4's correctness and
whole-call performance gates remain unsatisfied.

- Serial insertion plus an independent support filter compiles in
  0.208 + 0.098 seconds through RTX DX12/FXC, but the reseeded Giant partial
  pipeline takes 205 ms and fails cell completion checks.
- Separate parallel visibility and topology dispatches compile quickly but
  take 594–599 ms at Giant, versus the same-hold complete base call's 44.866 ms.
- Nearest-eight facet proposals take about 10.1–10.2 ms at Giant. Exact
  support replay reports no false certificates, but exact normal-cone
  filtering misses 7,044 of the current CPU hull's 95,128 canonical triangles.
  A larger neighborhood is not a small correction: median required rank
  among the missing facets is 123, with maximum 650.
- An output-sensitive edge frontier scans all cell members for each next
  face. It takes 22.178 ms on Vulkan and 27.469 ms on DX12 at Giant, before
  host work, and misses 13,924 / 13,869 canonical triangles. Failed cells
  stop safely; they do not produce accepted hulls. A boundary-only hybrid
  has a smaller first-frontier work bound, but has not been implemented or
  validated as a complete exact algorithm.

All reported partial times include full command encoding, every dispatch,
and the completion fence. They exclude preparation, readback, exact host
replay, canonical assembly, and fallback. The exact CPU oracle uses the
current base library; the prototype fixture screen itself is not a production
certified point/face screen. These experiments establish useful rejections,
not a GPU-only lane, complete replacement, or publishable speedup.

# Exact surface Boolean: design note

Status: design, then implementation on branch `gpu-w3/exactbool`.
Scope: the `BooleanAlgorithm::Surface` path of `boolcompute` in all three
lanes (cpu-only, gpu-cpu, gpu-only preview). The Field/SDF Boolean is a
separate, documented approximation and is not touched.

The product rule is "exact geometry at full speed, never worse quality for
better performance". The exactness audit
(`C:/BoolComputeTrueformRunners/reviews/exactness-audit.md`, rows B1-B4)
found that the "exact" surface Boolean decides topology with f64 epsilons,
f32 ray parity and tolerance welding. This note maps that pipeline, defines
what "exact" means for the replacement, and describes how the replacement
stays fast.

## 1. Current pipeline (commit 325ab2df)

| Stage | Where | How it decides | Exact? |
|---|---|---|---|
| Broad phase (CPU) | `surface.rs` `overlapping_triangle_pairs` | f32 BVH box overlap in A-local space, relative similarity rounded to f32 | Not certified: B's boxes are built with a re-derived relative transform, not the world positions the narrow phase uses |
| Broad phase (GPU) | `shaders/surface_pairs.wgsl`, `surface_pairs_compact.wgsl` | f32 box overlap with a 1-ulp `(1+|x|)·ε` slack, then f32 plane and SAT filters with slack `|n|·1e-5` | Not certified: the plane/SAT slack does not scale with coordinate magnitude |
| Contacts | `triangle_contact` (`surface.rs:6786`) | f64 plane distances against `ε = 1e-9·extent`; parallel cutoff `1e-18`; Möller-Trumbore with parameter slack `1e-9`; contact points merged within `ε` | No (F64 epsilons) |
| Intersection points | `CutSegment { start: Vec3, end: Vec3 }` | rounded to **f32 immediately** | No |
| Split | `surface_split.rs` | spade CDT on f64 projections of f32 points, snapping to triangle boundary within tolerance, area audits | No |
| Classification | `point_inside_prepared` → `bvh.rs` ray parity | f32 ray, origin offset `1e-6`, `t > 1e-7`, closed edge tests; "clear of cuts" tests with tolerance; coplanar ownership by `distance <= 4·tolerance` | No |
| Stitch / repair | `IndexedMeshBuilder` | position weld with tolerance, seam weld at 128×, defect collapse/cap at 4096× tolerance | No (changes geometry and topology) |
| Output | f32 `Mesh` + provenance | - | - |

The GPU lanes only run the broad phase (gpu-cpu) and, for the preview, the
assembly of the plan into render buffers. Everything else is the CPU
pipeline above.

## 2. What "exact" means here

**Input.** The Boolean is defined on the two triangle soups formed by the
operands' world-space f32 positions, computed once per vertex exactly as the
materializer does (glam `transform_point3` for every vertex; for identity and
translation-only transforms that equals the f32 position, resp. one f32 add,
up to the sign of zero). The GPU preview evaluates the same sequence with
opaque intermediates (Section 6b). Those are the
same f32 positions that untouched output triangles carry, so the input of the
exact computation and the source part of the output are the same numbers.

**Decisions.** Every combinatorial decision (does a pair intersect, where on
an edge a point lies, which side of a cut a fragment is on, how a triangle is
triangulated, inside/outside, coplanar ownership) is the sign of a polynomial
in those f32 coordinates, evaluated **exactly**. No epsilon, no weld
tolerance, no snapping.

**Constructed points.** Intersection points are kept **implicit** (Attene
2020): LPI (line through two input points ∩ plane through three) and, for
coplanar crossings, the 2D line-line form; TPI (three planes) only when an
operand self-intersects. Predicates evaluate on the implicit form. A point is
converted to f32 exactly once, at output, by **correct rounding** of each
coordinate of the exact rational point (round to nearest even). The same
point has one canonical key, so it becomes one output vertex no matter how
many triangles reference it.
The binary32 filter distinguishes the two zero signs. An algebraic zero
in a generated coordinate or interpolated channel component rounds to +0.
A nonzero value that rounds to zero retains its sign. This also covers
positive and negative values smaller than half the least subnormal.
Public crossing-box regressions (`results/2026-11-17-windows-w17-boolean-signed-zero/README.md`).

**Output guarantee** (the documented contract):
1. *Exact topology.* The output connectivity, the set of output faces, their
   provenance and orientation are those of the exact arrangement of the two
   input surfaces (regularized set operation). For closed, edge-manifold,
   non-self-intersecting inputs the output is closed and edge-manifold by
   construction; this is certified locally (Section 6) without a tolerance.
2. *Rounded once.* Each constructed vertex is the exact intersection point
   correctly rounded to f32 (error ≤ ½ ulp per coordinate). Source vertices are
   bit-identical to the input.
3. *What rounding can do.* Rounding can collapse two distinct exact points
   that lie within ½ ulp of each other onto the same f32 position, and can
   make a sliver whose exact area is positive have zero or inverted f32 area,
   or graze a neighbour. For a cut patch with three distinct collinear rounded
   vertices, Wave 17 can flip the edge shared with a positive-area patch
   neighbour. This splits the neighbour at the middle cut vertex,
   preserves its rounded support and the directed boundary, and gives both
   replacements its source and material. Each retained UV, colour and tangent
   component at the middle must agree exactly with interpolation along the
   spanning edge. Normals have the same requirement across different source
   triangles. For two faces from the same source triangle the existing
   normal bits must equal the once-rounded f32 edge sample component by
   component. This preserves the stored samples and their incident sources.
   Interpolated normals between samples can differ following the diagonal
   change.
   An incompatible field produces `InvalidOutput`. Other rounding cases
   keep the existing triangulation. Snap rounding (Hobby/Halperin-Packer) would
   be needed to also guarantee "no geometric self-intersection after
   rounding"; it is not implemented and is listed as future work. Every
   other path in this library (and every competitor below) rounds output to
   floats the same way or worse. Measured by the moving-pose test: 318
   zero-area facets in 12,000 Booleans (4,000 poses, a quarter snapped to a
   grid with quarter turns, whose f32 rotations are 1.2e-7 off axis and put
   cut points within an ulp of cube edges); each one has an edge of at most
   four ulps, i.e. two distinct exact points rounded next to each other. No
   pose errors and every output stayed closed and oriented in that earlier run.
   Wave 17 also exercises an attributed crossing on the exact Surface path.
4. *Short features are kept.* The topology report's relative-area contract
   (`degenerate_triangles`: area below `1e-6·longest²`, about 16 ulps of
   height) is a quality threshold, not an exactness one. When the exact
   arrangement has an edge shorter than that against its neighbours (two
   distinct cut points 1e-8 apart on a face 1e-2 wide), every triangulation
   contains a needle below it; only moving vertices (the welds this design
   removes) avoids it. Triangulation flips (Section 4) remove every
   *avoidable* sliver. Measured: `uv_sphere`'s theta = pi meridian lies at
   `z = -r·sin(pi_f32) ≈ -1.4e-8`, next to the other sphere's `z = 0`
   meridian, which gives 2 needles in 12,832 and 42,716 output triangles
   (`dense_curved_surfaces_stitch_*`, `medium_dense_surface_difference_*`);
   the tests assert, via `assert_exact_closed`, that every such facet is a
   needle (shortest edge below `2^-20` of its longest), that no facet has
   zero area, and that the output is closed, oriented and edge-manifold.
   `TopologyReport::is_closed_manifold` keeps its meaning and reports
   `false` for those outputs.

**Giant fixed-cutter pose 9.** Difference and Union each produced one
exactly collinear output triangle at `54ee9531`. The corners share the
same rounded x and y coordinates and have three different z coordinates.
The old face came from body triangle 2,005,641. The face across its longest
edge came from body triangle 2,007,944. At `b1b4c320`, both triangles
cover that second source. Exact rational cross products of their f32
positions sum to the former neighbour's oriented area. The four directed
outside edges, every position and the output triangle counts are preserved.

Each row below was reproduced on cpu-only, gpu-cpu and gpu-only with
`RAYON_NUM_THREADS` set separately to 1, 2, 7 and 32. The gpu-only probe
read the actual drawn positions and indices. The old and new indexed
hashes cover the vertex slots and indices. The oriented hashes sort cyclic
rotations of the triangle position bits and retain their multiplicity.
Every lane had one exact-zero face and one relative-area flag before the
change, and zero of either afterwards. Boundary edges, non-manifold edges
and orientation conflicts were zero throughout.

| Operation | Triangles | Indexed hash before → after | Oriented hash before → after | Signed volume bits, both revisions |
| --- | ---: | --- | --- | --- |
| Difference | 2,248,042 | `4858b56cf3788ba6` → `1ee5bcea22e52ddf` | `e018f1b8c3219f95` → `d4a0a7d5b3e33c9f` | `4004ab4e2f3e1dcc` |
| Union | 2,248,874 | `5dee6befc5e2b6af` → `f680e553703efe28` | `42e30cc591ed832d` → `60aee93feb7e8405` | `4013916805549610` |

The native and WebGPU-default regressions additionally check the replacement
source and compare actual oriented CPU and drawn triangles directly. The small
attributed regression retains material 31 and constant UVs on three positive
faces. A non-affine retained midpoint UV produces the scoped `InvalidOutput`.
Per-lane records (`results/2026-11-17-windows-w17-rounded-cut/pose9.json`),
probe (`results/2026-11-17-windows-w17-rounded-cut/pose9.rs`),
edge and area witness (`results/2026-11-17-windows-w17-rounded-cut/edge-witness.json`),
correctness runs (`results/2026-11-17-windows-w17-rounded-cut/correctness.json`).

### Input coordinates and intersection predicates
- **Trueform 0.9.17** (`scratch-icp/tf-0.9.17/include/trueform`) decides with
  exact integer predicates plus Simulation of Simplicity, but **snaps the
  inputs to an int32 grid** spanning the bounding box (`exact/pt_converter.hpp`)
  and **snaps every intersection point to that grid** when it is created
  (`exact/segment_plane_intersect.hpp`, "snaps to Int via div_round"). Its
  predicates are exact for the snapped geometry, not the true input.
- MeshLib and Manifold use floating-point predicates with tolerances
  (Manifold: symbolic perturbation on doubles, with an epsilon merge).

## 3. Predicate core: `crates/crater/src/exact/`

A reusable module; collision, arrangements, intersection graphs, outer shells,
domains, containment and signed-distance sign can use the same core later.

- `exact::big` — a small signed big integer (u64 limbs, schoolbook multiply).
  It is the exact fallback and also the test oracle. Inputs are converted to
  integers by a per-predicate common power of two (every finite f64 is
  `m·2^e`), so the fallback is exact over the **whole** f32 range: no
  overflow at 3.4e38 and no underflow at 1e-45, which a double-based
  expansion fallback cannot promise for degree-10+ indirect predicates.
- `exact::filter::Fe` — a forward-error filtered f64: value plus a rigorous
  absolute error bound (`|fl(x)-x| ≤ u·|fl(x)|` per op, plus the subnormal
  floor for products, plus an inflation for rounding inside the bound
  arithmetic). A sign is certified when `|v| > err`; overflow or NaN is never
  certified. This is the dynamic filter of Attene's indirect predicates.
- `exact::predicates` — `orient2d` / `orient3d` on explicit points. These use
  Shewchuk's adaptive predicates from the `robust` crate (already a
  dependency of `spade`, vendored offline): static filter first, expansion
  fallback, exact for every f32-valued input.
- `exact::implicit` — `Point` = explicit | LPI | L2D | TPI with homogeneous
  coordinates `(X, Y, Z, W)` generated by one generic routine over
  `Fe` and `BigInt`. Indirect predicates: `orient3d` with implicit points,
  projected `orient2d`, ordering along an axis, coincidence, and correctly
  rounded f32 conversion. Every predicate tries `Fe` first and falls back to
  `BigInt` only when the filter cannot certify the sign.
- `exact::tritri` — exact triangle-triangle intersection that returns
  symbolic results: the contact is empty, a point, a segment or a coplanar
  polygon, and every endpoint carries a **canonical key**
  (`VA(v)`, `VB(w)`, `EE(eA,eB)`, `EF(eA,fB)`, `FE(fA,eB)`) derived from the
  simplices of A and B whose relative interiors contain it. Ordering points
  along the line `plane(A)∩plane(B)` uses only degree-3 `orient3d` on input
  points (Guigue-Devillers), so the common transverse case never needs an
  indirect predicate. Coplanar pairs use exact `orient2d` in the projection
  that drops the largest normal component of the triangle being split.
- `exact::triangulate` — per-triangle constrained triangulation of the
  contact points and segments: incremental point insertion (1→3, 2→4) and
  constraint recovery by cavity re-triangulation (ear clipping of the two
  pseudo-polygons), all decisions by exact projected `orient2d`. Crossing
  constraints (only possible when an operand self-intersects) get a TPI
  vertex. A predicate-free fast path handles the dominant case of one chord
  between two different edges.
- `exact::ray` — exact ray parity along +X from an explicit or implicit
  point, using Simulation of Simplicity for every degeneracy (ray through an
  edge or vertex, triangles parallel to the ray, query on a plane) with an
  optional symbolic first-order displacement (used for coplanar faces).
  Box tests are conservative (Section 5), triangle tests exact.

## 4. Pipeline: `crates/crater/src/exact_surface.rs`

1. **Candidates** — unchanged sources (CPU BVH pairs or GPU pairs), made
   conservative (Section 5).
2. **Contacts** — `exact::tritri` per pair, in parallel chunks, deterministic
   order. Output: per affected triangle of A and of B, a list of keyed points
   and keyed constraint segments; a set of A vertices and B vertices that lie
   on the other surface; the coplanar partner triangles per triangle.
3. **Keys → vertices** — `VA(v)`/`VB(w)` map to the source vertex index;
   every other key is deduplicated (sort + dedup) into one generated vertex.
   There is no welding; identity is symbolic.
4. **Split** — `exact::triangulate` per affected triangle, in parallel:
   points are inserted incrementally, constraints are split at every point
   on them and at crossings, and each constraint is recovered by Sloan's
   edge flips (a crossed edge whose quadrilateral is strictly convex is
   flipped; a new diagonal that still crosses is queued again). An earlier
   cavity re-triangulation dropped a vertex whose whole fan a constraint
   passes through (found by the GPU identity test's cube pose; covered by
   `long_constraint_chains_keep_every_vertex`). Then Lawson flips of non-constraint diagonals (`improve_triangle_shapes`):
   a flip is applied only if both new triangles have the exact orientation
   of the source triangle (exact `orient2d` on the implicit points) and the
   largest corner cosine, evaluated on f64 approximations, improves. The
   metric only chooses among exactly valid triangulations. Fragments keep
   their source triangle for provenance.
5. **Classification** — status is locally constant off the other surface
   when that surface is parity-closed (every undirected edge has an even
   number of incident faces) and the fill rule is EvenOdd. So:
   - union-find over source vertices: an untouched triangle joins its three
     vertices; a fragment group (fragments connected by non-constraint edges
     inside one source triangle) joins its source corners that are not on
     the other surface;
   - groups with no such corner ("floating" strips between two cuts) are
     linked to each other across shared, non-constraint original-edge
     sub-segments by key;
   - each component is labelled by **one** exact ray parity from an explicit
     vertex (or from the implicit centroid of a floating fragment).
   - Coplanar fragments (contained in a coplanar triangle of the other
     operand, tested exactly) are decided by the regularized rule: evaluate
     the result membership on both sides of the face with the exact parity at
     the symbolically displaced point `s ± ε·n`; keep the face iff the
     membership differs, oriented towards the outside. Operand A owns
     coincident faces; B's coincident fragments are skipped.
   - **Cluster graph (operands of 65,536 triangles or more, native).** At
     prepare time, beside the edge adjacency, `exact_clusters.rs` sorts the
     triangles by the Morton code of their centroids, cuts them into chunks
     of 256 and splits every chunk into its vertex-connected parts, the
     clusters. Each vertex gets a home cluster; each cluster lists its
     homed vertices, the vertices it shares with other clusters, and its
     links to those clusters. Per call, a cluster without an affected
     triangle ("clean") is one union node joined along its links; only the
     clusters the seam reaches ("dirty") are expanded to their homed
     vertices and untouched triangles. The components, their ray origins
     and therefore every keep decision are those of the plain vertex union
     above (`cluster_graph_classification_equals_the_vertex_union`;
     `CRATER_EXACT_CLUSTERS=0` selects the plain union for A/B).
     Clean clusters that share a vertex are in one component, so the keep
     state is stored per cluster and expanded to triangle masks only
     beside the patch assembly. Results in Section 11.
   - If the other surface is not parity-closed, every triangle/fragment is
     classified individually (exact parity from its centroid).
   - **Scope.** The exact path runs when both fill rules are EvenOdd and
     neither operand carries vertex channels (normals, tangents, UVs,
     colors). Otherwise (NonZero, `OrientedSheet`, attributed operands) the
     robust path runs unchanged; extending the exact path to them is listed
     under future work. `BOOLCOMPUTE_SURFACE_LEGACY=1` (native only) forced
     the robust path for A/B measurements until round three removed it
     (Section 25); the A/B tables below that name it are historical.
6. **Plan** — the result is a `SurfacePreviewPlan`: keep masks for untouched
   source triangles plus a patch (generated vertices, fragment triangles
   indexing source or generated vertices, provenance). The existing
   materializer and the GPU preview assembly consume it unchanged, so all
   three lanes share one exact core. The legacy tolerance seam weld, seam
   sweep, defect collapse and cap repair are not used by this path.

## 5. GPU and CPU broad phase: never drop a true pair

The narrow phase is exact only if the candidate set contains every pair of
world triangles whose closed sets intersect.

*CPU.* B's boxes are produced in A-local space through a relative similarity
that is re-derived in f64 and rounded to f32, while the narrow phase uses
world positions rounded from each operand's own transform. Every B box (node
and triangle) is therefore inflated by `δ = 2^-17 · E` (`CandidateTransform`
in `surface.rs`), with `E = |A local| + |B local|·s_B/s_A + (|t_A| +
|t_B|)/s_A + |t_rel|`: every position involved, including both world
translations seen from A-local units (far offsets round at the translation's
magnitude, not the local box's). `δ` has no absolute term apart from a floor
of `f32::MIN_POSITIVE` (f32 roundings in the subnormal range err absolutely),
so a model at 10^-20 does not make every pair a candidate. Each side's error is a few f32 roundings of
terms bounded by `E` (uniform similarities have condition number 1): with
unit roundoff `u = 2^-24`, A's world rounding is at most `4u(3|a| + |t_A|/s_A)
≤ 12u·E`, B's at most `12u·E` from its world transform plus `15u·E` from the
rounded relative transform and its evaluation, `39u·E < 2^-18.7·E` in total;
`2^-17` leaves a 3× margin.

*GPU.* The host computes the same slack in B-local units
(`surface_pair_slack` in `gpu.rs`) and passes it in `envelope.y` (compact
kernel) or in the unused row 3 of column 0 of the affine relative matrix
(two-pass kernel). The box test adds it to its `4·ε·(1+M)` term. The compact
kernel's plane test, whose slack `|n|·1e-5` was absolute and assumed an
accurate normal, now adds `|n|·δ` and `|e1||e2|·(extent+δ)·1e-5` (the f32
normal's error is bounded by its edge product, not its length, which
vanishes for needles); the SAT edge-pair axes add `|ea||eb|·(1+M)·1e-5` for
the rounded cross product (dominant for nearly parallel edges) and `δ`. The
GPU preview test places both operands 3·10^4 from the origin and requires the
preview to equal the CPU result bit for bit. The CPU filter that reuses a
moving envelope's pairs (`filter_surface_candidate_envelope`, mirror
`surface_triangles_may_contact`) gets the same slack and error terms.

*Moving-preview temporal reuse* (previous labels + swept dirty set) is not
used by the exact path; every plan is classified from scratch (one ray per
component). The swept-envelope GPU kernel still provides candidates.

## 6. Local topology certificate

For closed, consistently oriented inputs the engine skips the full output
audit when the plan certifies its local topology. The exact plan certifies
by checking that every directed edge of the patch, plus every edge between a
kept untouched triangle and an affected triangle, is matched by exactly one
reverse edge (index equality, no geometry). A repeated directed edge fails
the check, so an edge used by more than two output faces (non-manifold) is
never certified. With the operand's prepared edge adjacency the kept
untouched triangles are taken directly across the affected triangles' edges
(edges between two untouched triangles of one closed operand join faces of
one component, hence one keep decision, and always match); without it, a
scan over the source triangles collects the edges between seam vertices. If
the check fails (input self-intersection, non-manifold input), the plan is
still exact but not certified, and the engine runs its full audit as before.
The tests compare the engine's output report against a full audit of every
output mesh (boundary, non-manifold and orientation counts must agree).

## 6b. Preview and CPU results are identical (no tolerated delta)

Finding (sweepB, `benchmarks/GPU_BOOLEAN_THREE_LANES.md` on gpu-w2/sweepB at
188e4815): the gpu-only and gpu-cpu preview lanes returned a few triangles
more or fewer than the validated CPU result (Giant x10 pose 26: +2; Huge x10
gpu-only: -4), closed and with equal volume, and the screen tolerates a 0.01%
triangle delta (`worst_triangle_delta_vs_cpu`). The cause is the tolerance
pipeline: its plan depends on more than the geometry. The candidate pairs
that the robust contact test rejects become propagation barriers (and the GPU
and CPU broad phases produce different candidate supersets), moving plans
reuse previous labels, and the CPU engine retries an uncertified plan without
reuse while the preview keeps the first plan, so the two lanes clean up
different sets of triangles.

Under the exact design the plan is a pure function of the world f32
positions, the operation and the fill rules:

- only exact contacts enter the plan; a candidate pair that does not touch
  contributes nothing, so any conservative candidate superset (CPU BVH, GPU
  pairs, swept envelope) gives the same plan;
- there are no barriers, no temporal label reuse and no cleanup/weld pass:
  the materializer only assembles keep masks plus the patch;
- the merge order is deterministic (pairs sorted, generated vertices in key
  order, fragments in affected-triangle order), independent of thread count;
- the preview shader's source-vertex transform evaluates glam's
  `transform_point3` sequence (`x*X`, `+ y*Y`, `+ z*Z`, `+ W`) with opaque
  intermediates, so no driver fusion or reassociation changes a bit; the
  preview's vertices equal the exact computation's input. The opaque zero is
  bit 31 of the uniform flags word (never set by the host). A first version
  derived it from `arrayLength(&buffer) >> 31`; the NVIDIA DX12 and Vulkan
  compilers prove that zero (a byte size over four is below 2^30) and fuse
  the transform into multiply-adds, 1.2k of 4k vertices off by an ulp of the
  largest term. `gpu_surface_preview_dx12.rs` caught it by comparing against
  glam and against a fused scalar reference.

Hence `readback_surface_preview` equals `boolean*` triangle for triangle and
bit for bit (up to the vertex order of the compaction). Tests compare the two
for rotated and scaled instances over several poses (`gpu_boolean.rs`), and
`gpu_surface_preview_dx12.rs` compiles the shader through FXC. Once this
lands, the screen's preview bound (`triangle_bound`) must go back to 0 and
the volume bound to the bake's.

## 7. Performance plan

- Transverse contacts cost six `orient3d` on f32 points (static filter almost
  always decides) plus a few more for the interval overlap; no square roots,
  no divisions.
- Points are never constructed during topology; rounding is done once per
  generated vertex (filtered; exact only when the f64 value is within the
  error bound of an f32 rounding boundary).
- One-chord triangles (the vast majority) are split without predicates.
- Classification: one ray per component instead of one f32 ray per fragment.
- Contacts and splits are parallel over pairs/triangles with deterministic
  merge order. Vertex-component union-find is parallel above the existing
  thresholds.
- Filter hit rate is counted (`CRATER_EXACT_STATS=1`) and reported.
- Next candidates if a lane is slower: SIMD batch orient3d over pair chunks;
  GPU screen of orient3d signs in f32 with a certified error bound and CPU
  exact fallback for uncertain pairs (same pattern as level sets);
  precomputed per-mesh component structure to skip the union-find for
  untouched regions.

Measured profile (medium x1 Difference, 7,750 candidate pairs, 1,170
contacts, ~1,170 split triangles, `CRATER_SURFACE_TRACE=1`): the first
version spent 0.5 ms sorting the vertex table (the sort moved each ~300-byte
implicit point), 0.6 ms binary-searching seam vertices in the certificate,
and 12 us of CPU per split triangle (half in the local triangulation). After
sorting handles, a seam mask, first-negative-side point location, one
side-of-constraint evaluation per vertex, cached approximate coordinates in
the Lawson pass and per-triangle point lists instead of three copied
definitions per fragment, the plan takes about 3.5 ms (pairs 0.6, table 0.2,
split 1.0-1.4, classify 0.6, emit 0.3, certify 0.5) and the cpu-only lane
matches the robust baseline in the same lock hold (Section 10). Parallel
union-find and seam collection below 200k triangles were slower on the
shared machine and are not used.

Huge and Giant (524k and 2.65M body triangles) are dominated by linear
passes over the untouched source. Giant cpu-only, per call: pairs 2.1-2.6,
table 0.8, split 2.2-4 (40 ms of CPU), classify 8-9, emit 1.5-1.8, certify
0.3-3.5 ms; inside classify the vertex union over the untouched triangles
takes 3.4 ms, the root lookup per face 2.1 ms, allocation 0.8-1.0 ms and the
keep flags 0.8 ms (rays and groups together about 1 ms). A seam flood that
labels only the smaller untouched region (stopping once one region is left
open) was tried and dropped: on this workload the body's part inside the
cutter is about a fifth of its surface, and flooding it serially was slower
than the parallel union. The robust path avoids the linear pass with
temporal reuse of the previous frame's classification, which the exact path
does not have yet; a precomputed per-mesh cluster graph (classify whole
untouched clusters, split only the clusters the seam crosses) or exact
swept-region reuse are the next steps for these sizes.

Update (Section 11): the cluster graph is in (Section 4, step 5), the
cluster union runs beside the split, and the keep masks, the GPU packed
selection or the host's referenced source vertices are built beside the
patch assembly. Giant x1 Difference per call is now about pairs 1.2, table
0.5, split 2.5 (with the cluster union beside it), classify 1.9 and
assemble 2.3 ms; what remains of the linear cost is the host materializer's
bake of the untouched source (remap 1.4 and append 4.1 ms on the cpu-only
lane), which every exact or robust host output pays.

Benchmarks reuse the three-lane Boolean harness owned by the boolbench agent
(`gpu-w3/boolbench`, `benchmarks/reports/BOOLEAN_THREE_LANE.md`): its numbers for the
current code are the "before" column.

## 8. Risks

| Risk | Mitigation |
|---|---|
| Indirect predicates are slow when the filter fails | Big-integer fallback only after `Fe`; most cuts need only explicit `orient3d`; hit rates measured |
| Rounding-induced slivers or collapsed vertices flagged as "degenerate" by the topology report | Lawson flips on exact-valid diagonals (approximate max-min-angle metric) remove avoidable slivers; needles inherent to the exact arrangement are kept and documented (Section 2, item 4) |
| Self-intersecting operands | Supported without panics (TPI vertices); T-junctions possible along the operand's own self-intersection; guarantee stated for non-self-intersecting inputs. This includes coplanar folds that mesh quantization can create (a thin fan triangle flipped within its plane, as in the site's `csg.cmesh`): the other operand's split sees the overlap and orders the cut points exactly, the folded operand's triangles each see only their own segment, so the seam can open there. Detecting such folds is an exact orient2d test per coplanar neighbour pair and a candidate input check |
| Loss of temporal-reuse speed on moving previews | Classification is per component (few rays); measured against the reuse path |
| Attribute channels (normals/UVs/colors) | Not yet on the exact path: operands with vertex channels (and NonZero/OrientedSheet fill rules) still take the robust path. Next step: interpolate from exact barycentrics rounded once |
| Open operands / OrientedSheet | Per-face exact classification; semantics unchanged |

## 9. Test plan

- Core: `exact::big` against `i128`; filtered `orient2d/3d` and every
  indirect predicate against a big-rational oracle on random inputs,
  near-degenerate inputs (points on planes/lines, perturbed by 1 ulp),
  huge (1e30) and tiny (1e-30, subnormal) coordinates; correctly rounded f32
  conversion against the oracle.
- `tritri`: random pairs against a rational brute-force oracle (contact
  type, keys, endpoint coincidence); all degenerate configurations (shared
  vertex, vertex on edge, edge on edge, collinear overlap, coplanar overlap,
  touching).
- Boolean: all existing surface/engine/gpu Boolean tests; new adversarial
  tests: coplanar overlapping faces, shared edges and vertices, touching
  solids (face, edge, vertex), nearly parallel slivers, coordinates at 1e-20
  and 1e20 and at large offsets; checks: closed, edge-manifold, exact
  self-intersection check of the output on exact-representable cases, and
  volume against an exact analytic reference (boxes).
- Moving poses (the website's animated preview runs one Boolean per frame):
  `thousands_of_moving_poses_never_error_and_stay_valid` runs 1,000 poses
  for each of a sphere and a cube body against a cube and a sphere tool
  (4,000 poses, 12,000 Booleans), a quarter of them snapped to a 1/4 grid
  with quarter turns (coplanar faces, shared edges and vertices, collinear
  intersections). No pose may error; every output is closed and oriented
  (edge-manifold for generic poses), has no collinear facet, and Union,
  Intersection and Difference satisfy inclusion-exclusion.
- Website captures: `website_preview_gear_poses_stay_closed` uses the live
  page's procedural gear (`tests/exact_surface_support/site_gear.bin`, the
  f32 positions and indices the page hands to `SiteBoolean`) and the pose
  at which the robust path rejected source triangle 1009 ("materialized
  collinear face drops planar area 4.86e-8"). It runs that pose for every
  tool tessellation the page steps through (56x32 down to 20x12) and 120
  frames of the page's tool path for all three operations. The robust path
  fails the captured pose; the exact path returns closed, oriented output
  everywhere, with inclusion-exclusion volumes. The three captured cube-part
  poses (`csg.cmesh`, 16,816 triangles, decoded from the page's asset, not
  committed because of its size) also fail on the robust path at 56x32 and
  succeed on the exact path, as given (unwelded, open) and welded. Over the
  page's tool path (4 tessellations x 1,000 frames x 3 operations) no call
  errors; the welded cube part gives open output in 258 of 12,000 calls,
  all next to one top-face triangle that quantization folded over its
  neighbour (negative area in its own plane), i.e. a self-overlapping
  input, which is outside the guarantee (Section 8).
- Benchmark poses with unreported non-manifold output on the robust path:
  `benchmark_poses_with_non_manifold_robust_output_stay_manifold` runs the
  three-lane benchmark's deformed sphere minus sphere cutter at poses where
  the robust path returned one to four non-manifold edges that its output
  report did not flag (validation of 2026-11-07): Giant scaled poses 337
  (the one the report flagged), 8, 452 and 5 (release builds), Huge scaled
  poses 6, 334 and 418, and Medium fixed poses 23 and 358. Every exact
  output must be closed, oriented and edge-manifold by a full audit, and
  every test in the file requires the engine's output report to equal that
  audit. Section 10 gives the full-pose rates.

## 10. Measurements (2026-11-08, Windows, RTX 4090 on a PCIe Gen1 link)

All numbers are milliseconds per call from the three-lane Boolean screen
(`crates/crater-bench/src/bin/boolean-three-lane-screen.rs` of
`gpu-w3/boolbench`, built against this branch): deformed sphere body minus /
plus / intersect a sphere cutter moving along the harness's fixed pose cycle,
`x10` evaluating ten copies per call. "Before" is the boolbench run of the
robust path (`benchmarks/results/2026-11-07-windows-boolean-three-lane-cc71ce8`),
competitors are from the same run (Trueform 0.9.17, MeshLib, Manifold; median
per Boolean, same poses). The machine was shared with other agents; the Huge
and Giant cells of the full run were measured while the host load was 65-99%,
so their ratios are pessimistic. The same-hold A/B below is the like-for-like
comparison.

### Same-hold A/B, robust path vs exact path (one binary, interleaved)

Robust = `BOOLCOMPUTE_SURFACE_LEGACY=1` (the 2026-11-07 code path, with its
temporal classification reuse); exact = default. Median ms of two
interleaved rounds inside one GPU lock hold.

| Case | Lane | Robust | Exact | Exact / robust |
|---|---|---|---|---|
| small x1 Difference | cpu-only | 5.68 | 5.53 | 0.97 |
| small x1 Difference | gpu-cpu | 5.61 | 5.99 | 1.07 |
| small x1 Difference | gpu-only | 5.83 | 5.87 | 1.01 |
| medium x1 Difference | cpu-only | 8.66 | 8.19 | 0.95 |
| medium x1 Difference | gpu-cpu | 5.46 | 5.07 | 0.93 |
| medium x1 Difference | gpu-only | 4.96 | 4.59 | 0.93 |
| huge x1 Difference | cpu-only | 9.21 | 12.53 | 1.36 |
| huge x1 Difference | gpu-cpu | 7.89 | 10.02 | 1.27 |
| huge x1 Difference | gpu-only | 5.39 | 8.97 | 1.66 |
| giant x1 Difference | cpu-only | 20.58 | 27.66 | 1.34 |
| giant x1 Difference | gpu-cpu | 16.99 | 24.20 | 1.42 |
| giant x1 Difference | gpu-only | 9.14 | 21.79 | 2.38 |

Small and Medium Union and Intersection are at parity (0.84-1.01). Huge and
Giant are slower because the exact path classifies every untouched source
triangle each call (Section 7); the robust path reuses the previous frame's
classification (since the cluster graph of Section 11, Giant x1 is at
1.01-1.08 of the robust path in the same hold). At Medium, Huge and Giant every exact cell is faster than
Trueform, MeshLib and Manifold on the same poses; at Small, MeshLib is about
level with it and faster on the scaled and Intersection cells (for example
small x1 scaled Difference: MeshLib 0.76, exact 1.18-1.53 ms).

### Low-load rerun (exact path, commit 6dee7421)

The Huge and Giant Difference cells (fixed cutter, x1 and x10, all three
lanes) rerun with the same harness (`gpu-w3/boolbench` 122122de screen and
driver, `--only crater-`, same plan and poses) on a quiet host: each hold
started only after the gate saw at most 2 rustc processes and a CPU load at
or below 50% (the load sampled again at hold start is in the last column;
the first hold read 54% there, inside the driver's 10-point allowance),
holds of at most 175 s, `gpu-bench.next` honoured; 2026-11-08 05:34-05:59Z.
Robust medians and competitor medians are the 2026-11-07
boolbench run on the same poses. These are the Crater numbers to pair with
the competitor columns; they supersede the Huge and Giant Difference cells
of the full run below.

| Case | Lane | One-hit | Median | p95 | p99 | Robust median (before) | Exact / robust | Trueform | MeshLib | Manifold | Host load / rustc at hold start |
|---|---|---|---|---|---|---|---|---|---|---|---|
| huge x1 Difference | cpu-only | 16.10 | 10.69 | 13.30 | 22.32 | 14.05 | 0.76 | 27.50 | 47.85 | 112.2 | 54% / 1 |
| huge x1 Difference | gpu-cpu | 14.11 | 10.83 | 15.23 | 21.66 | 10.23 | 1.06 | 27.50 | 47.85 | 112.2 | 54% / 1 |
| huge x1 Difference | gpu-only | 11.52 | 8.808 | 11.54 | 14.38 | 7.065 | 1.25 | 27.50 | 47.85 | 112.2 | 41% / 1 |
| huge x10 Difference | cpu-only | 119.1 | 116.8 | 137.4 | 150.7 | 110.7 | 1.06 | 266.2 | 441.0 | 1053.0 | 41% / 1 |
| huge x10 Difference | gpu-cpu | 347.3 | 122.1 | 161.9 | 408.3 | 108.4 | 1.13 | 266.2 | 441.0 | 1053.0 | 29% / 2 |
| huge x10 Difference | gpu-only | 92.45 | 123.2 | 154.0 | 168.3 | 89.66 | 1.37 | 266.2 | 441.0 | 1053.0 | 29% / 2 |
| giant x1 Difference | cpu-only | 31.09 | 28.65 | 63.64 | 76.27 | 26.67 | 1.07 | 70.41 | 203.3 | 503.1 | 24% / 1 |
| giant x1 Difference | gpu-cpu | 26.64 | 26.85 | 66.45 | 73.05 | 22.05 | 1.22 | 70.41 | 203.3 | 503.1 | 24% / 1 |
| giant x1 Difference | gpu-only | 27.12 | 20.39 | 32.36 | 40.57 | 12.33 | 1.65 | 70.41 | 203.3 | 503.1 | 5% / 2 |
| giant x10 Difference | cpu-only | 354.9 | 346.2 | 420.9 | 462.4 | 333.1 | 1.04 | 928.2 | 1730.6 | 4303.7 | 5% / 2 |
| giant x10 Difference | gpu-cpu | 313.6 | 319.9 | 437.1 | 464.6 | 217.4 | 1.47 | 928.2 | 1730.6 | 4303.7 | 10% / 1 |
| giant x10 Difference | gpu-only | 231.6 | 237.7 | 291.1 | 386.2 | 160.6 | 1.48 | 928.2 | 1730.6 | 4303.7 | 10% / 1 |

The screen also records outputs whose report is not a closed manifold: here
only needle facets (Section 10, validation), for example 73 of the 1,230
Giant x10 poses on the host lanes, matching the every-pose validation; no
output had a boundary, non-manifold or orientation defect.

### Full three-lane run (exact path, commit 195ed86f)

`max deg.` is the largest number of facets per output the topology report
counts as degenerate (relative area below 1e-12, i.e. needles left by
rounding the exact vertices once); `vol. rel. diff` is the largest relative
volume difference to the robust path over the audited poses.

| Case | Op | Lane | Before median | After one-hit | After median | After p95 | After p99 | After/Before | max deg. | vol. rel. diff vs before | Trueform | MeshLib | Manifold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small x1 | difference | cpu-only | 6.011 | 7.895 | 5.304 | 7.194 | 10.11 | 0.88 | 0 | 1.8e-08 | 9.983 | 5.665 | 12.04 |
| small x1 | difference | gpu-cpu | 5.873 | 8.729 | 5.456 | 7.412 | 10.60 | 0.93 | 0 | 1.8e-08 | 9.983 | 5.665 | 12.04 |
| small x1 | difference | gpu-only | 5.284 | 8.213 | 5.573 | 6.922 | 10.46 | 1.05 | 0 | 2.2e-09 | 9.983 | 5.665 | 12.04 |
| small x1 | union | cpu-only | 5.399 | 7.305 | 5.218 | 6.619 | 9.454 | 0.97 | 0 | 9.8e-09 | 9.559 | 5.420 | 13.13 |
| small x1 | union | gpu-cpu | 5.622 | 8.150 | 5.523 | 7.126 | 10.74 | 0.98 | 0 | 9.8e-09 | 9.559 | 5.420 | 13.13 |
| small x1 | union | gpu-only | 5.443 | 8.473 | 5.415 | 7.358 | 11.49 | 0.99 | 0 | 1.1e-10 | 9.559 | 5.420 | 13.13 |
| small x1 | intersection | cpu-only | 5.420 | 7.319 | 5.259 | 6.503 | 9.861 | 0.97 | 0 | 9.4e-08 | 8.887 | 4.920 | 10.70 |
| small x1 | intersection | gpu-cpu | 5.245 | 9.659 | 5.368 | 6.875 | 15.57 | 1.02 | 0 | 9.4e-08 | 8.887 | 4.920 | 10.70 |
| small x1 | intersection | gpu-only | 5.133 | 8.616 | 5.659 | 7.496 | 10.50 | 1.10 | 0 | 4.7e-10 | 8.887 | 4.920 | 10.70 |
| small x10 | difference | cpu-only | 69.81 | 57.70 | 54.82 | 66.16 | 74.21 | 0.79 | 2 | 1.2e-07 | 109.0 | 57.62 | 138.8 |
| small x10 | difference | gpu-cpu | 71.78 | 61.69 | 72.20 | 101.0 | 106.8 | 1.01 | 2 | 1.2e-07 | 109.0 | 57.62 | 138.8 |
| small x10 | difference | gpu-only | 94.38 | 59.04 | 61.91 | 85.33 | 91.93 | 0.66 | 2 | 3.2e-08 | 109.0 | 57.62 | 138.8 |
| small x10 | union | cpu-only | 60.61 | 57.99 | 54.50 | 68.79 | 77.30 | 0.90 | 2 | 2.0e-08 | 102.3 | 51.67 | 103.6 |
| small x10 | union | gpu-cpu | 73.74 | 61.85 | 69.27 | 116.4 | 125.1 | 0.94 | 2 | 2.0e-08 | 102.3 | 51.67 | 103.6 |
| small x10 | union | gpu-only | 82.41 | 61.06 | 73.74 | 99.84 | 108.9 | 0.89 | 2 | 1.9e-09 | 102.3 | 51.67 | 103.6 |
| small x10 | intersection | cpu-only | 55.90 | 66.80 | 57.05 | 70.46 | 81.54 | 1.02 | 2 | 1.8e-07 | 96.20 | 52.51 | 94.81 |
| small x10 | intersection | gpu-cpu | 67.75 | 66.74 | 73.31 | 100.6 | 112.2 | 1.08 | 2 | 1.8e-07 | 96.20 | 52.51 | 94.81 |
| small x10 | intersection | gpu-only | 54.80 | 61.92 | 59.73 | 73.72 | 82.21 | 1.09 | 2 | 9.2e-09 | 96.20 | 52.51 | 94.81 |
| medium x1 | difference | cpu-only | 8.634 | 9.455 | 7.593 | 8.927 | 9.526 | 0.88 | 0 | 1.9e-09 | 15.40 | 9.682 | 21.61 |
| medium x1 | difference | gpu-cpu | 4.968 | 6.844 | 4.448 | 5.301 | 5.641 | 0.90 | 0 | 1.9e-09 | 15.40 | 9.682 | 21.61 |
| medium x1 | difference | gpu-only | 4.446 | 6.635 | 3.746 | 4.396 | 4.821 | 0.84 | 0 | 3.0e-11 | 15.40 | 9.682 | 21.61 |
| medium x1 | union | cpu-only | 7.900 | 10.30 | 7.731 | 9.048 | 9.516 | 0.98 | 0 | 5.1e-10 | 11.41 | 7.390 | 19.54 |
| medium x1 | union | gpu-cpu | 4.546 | 6.812 | 4.175 | 4.878 | 5.229 | 0.92 | 0 | 5.1e-10 | 11.41 | 7.390 | 19.54 |
| medium x1 | union | gpu-only | 4.258 | 6.600 | 4.239 | 4.880 | 5.241 | 1.00 | 0 | 3.1e-11 | 11.41 | 7.390 | 19.54 |
| medium x1 | intersection | cpu-only | 8.030 | 8.714 | 7.010 | 8.361 | 9.372 | 0.87 | 0 | 4.4e-09 | 10.58 | 6.817 | 13.73 |
| medium x1 | intersection | gpu-cpu | 4.273 | 6.275 | 4.085 | 4.707 | 4.940 | 0.96 | 0 | 4.4e-09 | 10.58 | 6.817 | 13.73 |
| medium x1 | intersection | gpu-only | 4.221 | 6.636 | 4.027 | 4.804 | 5.470 | 0.95 | 0 | 4.4e-09 | 10.58 | 6.817 | 13.73 |
| medium x10 | difference | cpu-only | 105.7 | 87.70 | 82.68 | 99.41 | 103.3 | 0.78 | 0 | 3.6e-09 | 205.0 | 76.92 | 201.5 |
| medium x10 | difference | gpu-cpu | 66.83 | 48.43 | 58.17 | 69.56 | 75.15 | 0.87 | 0 | 3.6e-09 | 205.0 | 76.92 | 201.5 |
| medium x10 | difference | gpu-only | 56.24 | 43.42 | 55.18 | 65.16 | 69.10 | 0.98 | 0 | 3.6e-09 | 205.0 | 76.92 | 201.5 |
| medium x10 | union | cpu-only | 88.30 | 85.60 | 80.65 | 96.21 | 115.8 | 0.91 | 0 | 3.4e-09 | 127.3 | 69.66 | 172.7 |
| medium x10 | union | gpu-cpu | 62.43 | 49.44 | 59.92 | 68.99 | 73.19 | 0.96 | 0 | 3.4e-09 | 127.3 | 69.66 | 172.7 |
| medium x10 | union | gpu-only | 54.24 | 44.65 | 51.63 | 62.28 | 68.26 | 0.95 | 0 | 5.1e-10 | 127.3 | 69.66 | 172.7 |
| medium x10 | intersection | cpu-only | 94.77 | 83.00 | 77.83 | 89.77 | 96.48 | 0.82 | 0 | 4.9e-09 | 108.0 | 64.59 | 131.0 |
| medium x10 | intersection | gpu-cpu | 61.79 | 47.36 | 55.67 | 64.59 | 71.74 | 0.90 | 0 | 4.9e-09 | 108.0 | 64.59 | 131.0 |
| medium x10 | intersection | gpu-only | 53.82 | 43.81 | 56.23 | 65.51 | 69.92 | 1.04 | 0 | 4.9e-09 | 108.0 | 64.59 | 131.0 |
| huge x1 | difference | cpu-only | 14.05 | 15.38 | 12.35 | 14.87 | 24.29 | 0.88 | 0 | 1.3e-10 | 27.50 | 47.85 | 112.2 |
| huge x1 | difference | gpu-cpu | 10.23 | 15.31 | 11.70 | 13.44 | 23.52 | 1.14 | 0 | 1.3e-10 | 27.50 | 47.85 | 112.2 |
| huge x1 | difference | gpu-only | 7.065 | 12.74 | 9.833 | 11.44 | 15.30 | 1.39 | 0 | 6.0e-11 | 27.50 | 47.85 | 112.2 |
| huge x1 | union | cpu-only | 10.72 | 14.23 | 13.18 | 15.91 | 28.36 | 1.23 | 0 | 6.4e-10 | 23.13 | 42.32 | 105.5 |
| huge x1 | union | gpu-cpu | 9.103 | 14.26 | 12.04 | 14.47 | 24.75 | 1.32 | 0 | 6.4e-10 | 23.13 | 42.32 | 105.5 |
| huge x1 | union | gpu-only | 7.627 | 12.36 | 9.978 | 12.60 | 18.20 | 1.31 | 0 | 3.9e-11 | 23.13 | 42.32 | 105.5 |
| huge x1 | intersection | cpu-only | 10.49 | 15.72 | 13.14 | 17.05 | 19.89 | 1.25 | 0 | 1.9e-09 | 21.56 | 42.11 | 50.82 |
| huge x1 | intersection | gpu-cpu | 9.574 | 12.86 | 11.47 | 14.25 | 19.24 | 1.20 | 0 | 1.9e-09 | 21.56 | 42.11 | 50.82 |
| huge x1 | intersection | gpu-only | 7.087 | 13.22 | 10.69 | 13.08 | 16.34 | 1.51 | 0 | 5.3e-11 | 21.56 | 42.11 | 50.82 |
| huge x10 | difference | cpu-only | 110.7 | 134.2 | 135.3 | 166.0 | 203.2 | 1.22 | 2 | 3.1e-09 | 266.2 | 441.0 | 1053.0 |
| huge x10 | difference | gpu-cpu | 108.4 | 123.5 | 135.1 | 160.1 | 174.5 | 1.25 | 2 | 3.1e-09 | 266.2 | 441.0 | 1053.0 |
| huge x10 | difference | gpu-only | 89.66 | 101.9 | 112.3 | 133.2 | 142.5 | 1.25 | 2 | 4.3e-10 | 266.2 | 441.0 | 1053.0 |
| huge x10 | union | cpu-only | 114.6 | 127.7 | 133.8 | 160.1 | 173.7 | 1.17 | 2 | 6.4e-10 | 230.6 | 419.7 | 971.6 |
| huge x10 | union | gpu-cpu | 118.3 | 150.6 | 126.7 | 150.5 | 159.1 | 1.07 | 2 | 6.4e-10 | 230.6 | 419.7 | 971.6 |
| huge x10 | union | gpu-only | 109.0 | 104.2 | 134.0 | 158.5 | 166.7 | 1.23 | 2 | 2.4e-10 | 230.6 | 419.7 | 971.6 |
| huge x10 | intersection | cpu-only | 97.96 | 132.1 | 132.7 | 156.5 | 166.7 | 1.36 | 2 | 9.4e-09 | 186.0 | 343.0 | 428.9 |
| huge x10 | intersection | gpu-cpu | 92.21 | 127.4 | 140.1 | 175.6 | 188.3 | 1.52 | 2 | 9.4e-09 | 186.0 | 343.0 | 428.9 |
| huge x10 | intersection | gpu-only | 70.85 | 124.0 | 142.2 | 169.2 | 195.0 | 2.01 | 2 | 2.0e-10 | 186.0 | 343.0 | 428.9 |
| giant x1 | difference | cpu-only | 26.67 | 45.76 | 44.34 | 93.87 | 121.2 | 1.66 | 1 | 1.3e-09 | 70.41 | 203.3 | 503.1 |
| giant x1 | difference | gpu-cpu | 22.05 | 42.44 | 40.87 | 88.83 | 94.34 | 1.85 | 1 | 1.3e-09 | 70.41 | 203.3 | 503.1 |
| giant x1 | difference | gpu-only | 12.33 | 34.20 | 32.03 | 50.55 | 54.48 | 2.60 | 1 | 8.1e-11 | 70.41 | 203.3 | 503.1 |
| giant x1 | union | cpu-only | 30.77 | 34.87 | 36.70 | 73.80 | 84.27 | 1.19 | 0 | 7.0e-10 | 63.23 | 183.4 | 424.4 |
| giant x1 | union | gpu-cpu | 24.82 | 42.56 | 33.09 | 77.35 | 87.78 | 1.33 | 0 | 7.0e-10 | 63.23 | 183.4 | 424.4 |
| giant x1 | union | gpu-only | 16.42 | 31.30 | 29.50 | 41.81 | 49.95 | 1.80 | 0 | 6.1e-11 | 63.23 | 183.4 | 424.4 |
| giant x1 | intersection | cpu-only | 19.83 | 32.14 | 29.23 | 47.74 | 53.05 | 1.47 | 1 | 2.5e-09 | 41.03 | 149.2 | 143.9 |
| giant x1 | intersection | gpu-cpu | 16.87 | 26.86 | 25.56 | 45.45 | 54.05 | 1.52 | 1 | 2.5e-09 | 41.03 | 149.2 | 143.9 |
| giant x1 | intersection | gpu-only | 11.27 | 23.58 | 24.36 | 40.21 | 42.76 | 2.16 | 1 | 6.9e-11 | 41.03 | 149.2 | 143.9 |
| giant x10 | difference | cpu-only | 333.1 | 379.5 | 420.7 | 517.8 | 562.0 | 1.26 | 1 | 5.9e-09 | 928.2 | 1730.6 | 4303.7 |
| giant x10 | difference | gpu-cpu | 217.4 | 461.4 | 404.9 | 527.3 | 576.0 | 1.86 | 1 | 5.9e-09 | 928.2 | 1730.6 | 4303.7 |
| giant x10 | difference | gpu-only | 160.6 | 438.6 | 375.7 | 458.5 | 475.8 | 2.34 | 1 | 2.1e-10 | 928.2 | 1730.6 | 4303.7 |
| giant x10 | union | cpu-only | 264.5 | 577.9 | 446.8 | 572.9 | 631.4 | 1.69 | 2 | 7.0e-10 | - | - | - |
| giant x10 | union | gpu-cpu | 224.0 | 613.2 | 408.4 | 544.2 | 672.0 | 1.82 | 2 | 7.0e-10 | - | - | - |
| giant x10 | union | gpu-only | 164.6 | 296.1 | 391.4 | 483.4 | 589.3 | 2.38 | 2 | 2.6e-11 | - | - | - |
| giant x10 | intersection | cpu-only | 198.3 | 459.9 | 343.4 | 430.3 | 475.2 | 1.73 | 3 | 2.5e-09 | - | - | - |
| giant x10 | intersection | gpu-cpu | 157.5 | 253.3 | 305.1 | 382.3 | 459.2 | 1.94 | 3 | 2.5e-09 | - | - | - |
| giant x10 | intersection | gpu-only | 145.9 | 326.9 | 333.3 | 424.9 | 495.8 | 2.28 | 3 | 1.3e-10 | - | - | - |
| small x1 scaled | difference | cpu-only | 1.771 | 3.402 | 1.181 | 1.676 | 1.960 | 0.67 | 0 | 1.1e-08 | 7.094 | 0.760 | 1.950 |
| small x1 scaled | difference | gpu-cpu | 1.759 | 3.603 | 1.252 | 1.546 | 1.830 | 0.71 | 0 | 1.1e-08 | 7.094 | 0.760 | 1.950 |
| small x1 scaled | difference | gpu-only | 1.996 | 4.213 | 1.533 | 2.114 | 2.318 | 0.77 | 0 | 1.9e-10 | 7.094 | 0.760 | 1.950 |
| small x10 scaled | difference | cpu-only | 18.30 | 19.93 | 12.07 | 15.58 | 20.72 | 0.66 | 0 | 3.9e-08 | 69.56 | 11.62 | 19.02 |
| small x10 scaled | difference | gpu-cpu | 23.80 | 17.22 | 13.21 | 15.51 | 16.75 | 0.55 | 0 | 3.9e-08 | 69.56 | 11.62 | 19.02 |
| small x10 scaled | difference | gpu-only | 24.08 | 18.59 | 14.25 | 17.41 | 19.85 | 0.59 | 0 | 8.4e-10 | 69.56 | 11.62 | 19.02 |
| huge x1 scaled | difference | cpu-only | 18.70 | 21.15 | 24.31 | 39.86 | 47.98 | 1.30 | 2 | 3.8e-10 | 40.43 | 82.14 | 192.2 |
| huge x1 scaled | difference | gpu-cpu | 15.55 | 29.80 | 22.76 | 46.95 | 58.44 | 1.46 | 2 | 3.8e-10 | 40.43 | 82.14 | 192.2 |
| huge x1 scaled | difference | gpu-only | 12.35 | 20.58 | 21.59 | 32.41 | 49.10 | 1.75 | 2 | 2.3e-11 | 40.43 | 82.14 | 192.2 |
| huge x10 scaled | difference | cpu-only | 239.5 | 289.1 | 276.2 | 368.4 | 393.9 | 1.15 | 4 | 2.7e-09 | 546.2 | 852.3 | 1754.7 |
| huge x10 scaled | difference | gpu-cpu | 226.0 | 281.2 | 254.9 | 348.5 | 389.3 | 1.13 | 4 | 2.7e-09 | 546.2 | 852.3 | 1754.7 |
| huge x10 scaled | difference | gpu-only | 166.0 | 274.3 | 221.0 | 307.9 | 365.3 | 1.33 | 4 | 1.3e-10 | 546.2 | 852.3 | 1754.7 |
| giant x1 scaled | difference | cpu-only | 51.66 | 124.4 | 76.96 | 167.5 | 188.2 | 1.49 | 2 | 6.3e-10 | 125.9 | 359.8 | 957.6 |
| giant x1 scaled | difference | gpu-cpu | 43.62 | 99.50 | 64.19 | 161.0 | 177.9 | 1.47 | 2 | 6.3e-10 | 125.9 | 359.8 | 957.6 |
| giant x1 scaled | difference | gpu-only | 43.58 | 34.59 | 61.40 | 99.39 | 111.2 | 1.41 | 2 | 2.7e-10 | 125.9 | 359.8 | 957.6 |
| giant x10 scaled | difference | cpu-only | 683.3 | 1093.3 | 966.7 | 1249.1 | 1594.3 | 1.41 | 4 | 1.1e-09 | 1121.5 | 3394.5 | 7788.3 |
| giant x10 scaled | difference | gpu-cpu | 477.0 | 870.0 | 914.1 | 1296.4 | 1377.0 | 1.92 | 4 | 1.1e-09 | 1121.5 | 3394.5 | 7788.3 |
| giant x10 scaled | difference | gpu-only | 456.0 | 488.4 | 747.0 | 911.5 | 1251.9 | 1.64 | 4 | 6.0e-10 | 1121.5 | 3394.5 | 7788.3 |

### Output topology over every pose (cpu-only, untimed)

`validate.py` of the boolbench harness, run with this branch's screen: the
output mesh of every pose of every cell, audited with
`Mesh::topology_report`. The robust column is the boolbench validation of
2026-11-07 on the same poses. "Missed by the output report" counts outputs
with an edge defect that the engine's own `diagnostics.output` did not flag.

| Cell | Poses | Exact: non-manifold outputs | Exact: boundary / orientation | Exact: outputs with a rounding-collapsed facet | Exact: edge defects missed by the output report | Robust (boolbench 2026-11-07): non-manifold outputs |
|---|---|---|---|---|---|---|
| giant fixed difference | 1230 | 0 (0.00%) | 0 | 73 | 0 | 7 (0.57%) |
| giant fixed intersection | 630 | 0 (0.00%) | 0 | 36 | 0 | 1 (0.16%) |
| giant fixed union | 630 | 0 (0.00%) | 0 | 38 | 0 | 1 (0.16%) |
| giant scaled difference | 570 | 0 (0.00%) | 0 | 144 | 0 | 178 (31.23%) |
| huge fixed difference | 2030 | 0 (0.00%) | 0 | 42 | 0 | 10 (0.49%) |
| huge fixed intersection | 1030 | 0 (0.00%) | 0 | 23 | 0 | 2 (0.19%) |
| huge fixed union | 1030 | 0 (0.00%) | 0 | 26 | 0 | 0 (0.00%) |
| huge scaled difference | 2030 | 0 (0.00%) | 0 | 122 | 0 | 197 (9.70%) |
| medium fixed difference | 2030 | 0 (0.00%) | 0 | 16 | 0 | 23 (1.13%) |
| medium fixed intersection | 2030 | 0 (0.00%) | 0 | 21 | 0 | 9 (0.44%) |
| medium fixed union | 2030 | 0 (0.00%) | 0 | 13 | 0 | 7 (0.34%) |
| small fixed difference | 2030 | 0 (0.00%) | 0 | 29 | 0 | 2 (0.10%) |
| small fixed intersection | 2030 | 0 (0.00%) | 0 | 22 | 0 | 1 (0.05%) |
| small fixed union | 2030 | 0 (0.00%) | 0 | 29 | 0 | 1 (0.05%) |
| small scaled difference | 2030 | 0 (0.00%) | 0 | 2 | 0 | 0 (0.00%) |

The exact path returned no non-manifold edge, boundary edge or orientation
conflict on any of the 25,950 poses, and its output report agreed with the
audit on every one. What remains are needle facets: in 0.1-25% of outputs
(most at Giant scaled, where both operands have 2.65M triangles) one to four
facets whose rounded f32 vertices are within the topology report's
relative-area threshold of collinear. They are valid, consistently oriented
faces of a closed edge-manifold mesh, but `TopologyReport::is_closed_manifold`
counts them, so under that criterion these outputs fail. Removing them
without moving the surface by more than the rounding needs snap rounding of
the output (merge vertices that round together, then flip or collapse the
remaining needles under exact orientation checks); that is the main open
quality item.

## 11. Large-mesh speed: cluster graph (2026-11-08, branch `gpu-w4/exactbool-speed`)

Section 10 left Huge and Giant slower than the robust path, because the exact
classification walked every untouched source triangle on every call. Three
commits on top of db896bcf address that without changing any output:

- **bf2bcb9e: cluster graph.** Operands of 65,536 or more triangles get a
  per-mesh cluster graph at prepare time (Section 4, step 5), built beside
  the edge adjacency. The union-find then has one node per clean cluster,
  plus the homed vertices of the clusters the seam reaches. Next to the
  patch emission and the certificate, the plan builds the GPU packed
  selection or the host materializer's referenced source vertices. The
  certificate no longer allocates a triangle-sized mask; it checks closure
  by comparing sorted forward and reversed edge keys.
- **d9ff2aa7: equivalence test.**
  `cluster_graph_classification_equals_the_vertex_union` forces clusters of
  8, 64 and 4,096 triangles on small closed meshes and compares the
  clustered plan with the plain vertex-union plan field by field. The
  meshes are a three-part body with an enclosed part, coplanar cube poses,
  and a scaled, rotated tool. The fields compared are the keep masks, kept
  counts, patch vertices, triangles and provenance, the packed selection
  and the certificate, for 90 cases.
- **c12ad200: overlaps.** The cluster part of the union needs only the
  affected triangles, so it runs beside the per-triangle split, together
  with rounding the generated vertices to f32. Keep states stay per
  cluster until the patch assembly, and the triangle masks are expanded
  beside it. The sliver scan and the certificate's two sorts run in
  parallel above 1,024 entries.

**Exactness.** The outputs are the outputs of db896bcf, bit for bit:

- *Host lanes, per-pose hashes.* With `CRATER_SCREEN_HASH=1` the screen
  hashes each output mesh (f32 vertex bits and triangle indices) after the
  clock. The cpu-only and gpu-cpu lanes gave identical hashes to the base
  for all 1,048 outputs of Small, Medium, Huge and Giant, x1 and x10.
- *All three lanes, timed runs.* Per-pose triangle counts, volumes, audit
  volumes and the needle-facet counts of `invalid_outputs` are identical to
  the base in every timed cell.
- *GPU preview.* `materialize_mismatches` (GPU preview against the host
  result) is 0 in every cell, and
  `surface_preview_geometry_equals_the_cpu_result_bit_for_bit` passes.

### Before / after (fixed cutter, Difference)

Both binaries were measured in the same session, 2026-11-08 09:35-09:57Z:
before is db896bcf and after is c12ad200, each with the screen's hash
patch, which is off while timing. The base and the after binary of each
cell ran back to back in one GPU lock hold, except Huge x10 cpu-only and
Giant x1 gpu-cpu, which were split across two consecutive holds. Holds were
51-86 s, each started at a CPU load of at most 60% with at most 1 rustc
running, and `gpu-bench.next` was honoured.

The columns are:

- milliseconds per Boolean call for one-hit, median, p95 and p99;
- "Robust" is the 2026-11-07 boolbench median of the robust path;
- the competitor medians are from the same boolbench run on the same poses
  (Section 10).

The summary is in
`benchmarks/results/2026-11-08-windows-w4-exactbool-speed/summary.json`.

| Case | Lane | Before one-hit | Before median | Before p95 | Before p99 | After one-hit | After median | After p95 | After p99 | After / before | Robust | Trueform | MeshLib | Manifold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small x1 | cpu-only | 7.152 | 4.587 | 5.757 | 8.400 | 7.141 | 4.713 | 6.456 | 9.337 | 1.03 | 6.011 | 9.983 | 5.665 | 12.04 |
| small x1 | gpu-cpu | 7.180 | 4.882 | 6.524 | 9.194 | 6.687 | 4.934 | 6.355 | 9.530 | 1.01 | 5.873 | 9.983 | 5.665 | 12.04 |
| small x1 | gpu-only | 7.583 | 5.084 | 6.164 | 9.301 | 7.316 | 4.846 | 6.255 | 9.076 | 0.95 | 5.284 | 9.983 | 5.665 | 12.04 |
| small x10 | cpu-only | 50.39 | 48.86 | 59.36 | 62.68 | 51.51 | 49.05 | 60.79 | 69.27 | 1.00 | 69.81 | 109.0 | 57.62 | 138.8 |
| small x10 | gpu-cpu | 59.28 | 55.15 | 66.71 | 72.21 | 56.34 | 55.47 | 66.10 | 70.84 | 1.01 | 71.78 | 109.0 | 57.62 | 138.8 |
| small x10 | gpu-only | 53.96 | 52.30 | 63.67 | 71.19 | 56.64 | 52.34 | 63.42 | 70.44 | 1.00 | 94.38 | 109.0 | 57.62 | 138.8 |
| medium x1 | cpu-only | 9.577 | 6.845 | 7.522 | 8.164 | 9.556 | 6.682 | 7.418 | 7.662 | 0.98 | 8.634 | 15.40 | 9.682 | 21.61 |
| medium x1 | gpu-cpu | 6.189 | 3.448 | 3.964 | 4.693 | 5.752 | 3.403 | 4.122 | 4.743 | 0.99 | 4.968 | 15.40 | 9.682 | 21.61 |
| medium x1 | gpu-only | 6.107 | 3.377 | 4.006 | 4.250 | 5.258 | 3.047 | 3.412 | 3.675 | 0.90 | 4.446 | 15.40 | 9.682 | 21.61 |
| medium x10 | cpu-only | 74.22 | 72.55 | 83.49 | 85.90 | 75.08 | 71.07 | 81.43 | 84.09 | 0.98 | 105.7 | 205.0 | 76.92 | 201.5 |
| medium x10 | gpu-cpu | 46.78 | 49.64 | 60.28 | 64.28 | 43.21 | 46.83 | 58.78 | 60.56 | 0.94 | 66.83 | 205.0 | 76.92 | 201.5 |
| medium x10 | gpu-only | 40.02 | 38.33 | 52.72 | 54.74 | 39.39 | 34.20 | 50.92 | 57.30 | 0.89 | 56.24 | 205.0 | 76.92 | 201.5 |
| huge x1 | cpu-only | 13.69 | 10.91 | 13.90 | 22.07 | 9.509 | 7.624 | 9.914 | 16.96 | 0.70 | 14.05 | 27.50 | 47.85 | 112.2 |
| huge x1 | gpu-cpu | 10.99 | 9.654 | 12.11 | 20.83 | 8.220 | 6.254 | 7.170 | 15.26 | 0.65 | 10.23 | 27.50 | 47.85 | 112.2 |
| huge x1 | gpu-only | 11.83 | 8.381 | 10.93 | 15.06 | 6.936 | 4.875 | 5.644 | 8.294 | 0.58 | 7.065 | 27.50 | 47.85 | 112.2 |
| huge x10 | cpu-only | 116.6 | 110.8 | 129.3 | 137.2 | 80.24 | 80.38 | 95.88 | 98.97 | 0.73 | 110.7 | 266.2 | 441.0 | 1053.0 |
| huge x10 | gpu-cpu | 107.8 | 112.6 | 134.8 | 140.7 | 70.26 | 76.07 | 96.09 | 99.35 | 0.68 | 108.4 | 266.2 | 441.0 | 1053.0 |
| huge x10 | gpu-only | 95.76 | 94.71 | 125.8 | 128.5 | 51.71 | 65.33 | 93.63 | 119.4 | 0.69 | 89.66 | 266.2 | 441.0 | 1053.0 |
| giant x1 | cpu-only | 26.58 | 28.05 | 63.42 | 72.01 | 21.91 | 20.83 | 57.00 | 62.07 | 0.74 | 26.67 | 70.41 | 203.3 | 503.1 |
| giant x1 | gpu-cpu | 28.25 | 28.14 | 66.91 | 71.47 | 18.45 | 18.30 | 54.66 | 61.87 | 0.65 | 22.05 | 70.41 | 203.3 | 503.1 |
| giant x1 | gpu-only | 26.78 | 18.78 | 30.07 | 42.08 | 17.88 | 10.46 | 17.43 | 26.86 | 0.56 | 12.33 | 70.41 | 203.3 | 503.1 |
| giant x10 | cpu-only | 360.4 | 356.1 | 451.7 | 489.2 | 306.7 | 261.8 | 346.1 | 378.5 | 0.74 | 333.1 | 928.2 | 1730.6 | 4303.7 |
| giant x10 | gpu-cpu | 362.4 | 322.9 | 398.6 | 442.2 | 240.0 | 211.0 | 286.5 | 384.9 | 0.65 | 217.4 | 928.2 | 1730.6 | 4303.7 |
| giant x10 | gpu-only | 205.0 | 274.9 | 304.5 | 313.8 | 128.9 | 150.2 | 191.2 | 209.0 | 0.55 | 160.6 | 928.2 | 1730.6 | 4303.7 |

**Small and Medium** have fewer than 65,536 triangles per operand, so they
do not use the cluster graph. They are unchanged within noise (0.89-1.03).

**Huge and Giant** medians are 0.55-0.74 of the base on every lane. All 12
cells are also below the 2026-11-07 robust medians. That run was on a
busier host, so the same-hold A/B below is the like-for-like comparison.
Against the same poses, every Huge and Giant cell is 3.3x to 6.7x faster
than Trueform, 5.5x to 19x faster than MeshLib and 13x to 48x faster than
Manifold.

### Same-hold A/B with the robust path (Giant x1 Difference)

One lock hold at 09:58Z, mean of two interleaved rounds of 40 iterations
each:

- robust = `BOOLCOMPUTE_SURFACE_LEGACY=1` on the after binary, with its
  temporal classification reuse;
- before = db896bcf;
- after = c12ad200.

| Lane | Robust | Before (exact) | After (exact) | Before / robust | After / robust |
|---|---|---|---|---|---|
| cpu-only | 19.89 | 28.38 | 20.16 | 1.43 | 1.01 |
| gpu-cpu | 15.83 | 25.20 | 17.14 | 1.59 | 1.08 |
| gpu-only | 9.06 | 17.98 | 9.71 | 1.98 | 1.07 |

Huge x1, from an earlier hold of the same kind, in robust / before / after
order:

- cpu-only: 8.7 / 10.9 / 8.0 ms;
- gpu-cpu: 8.2 / 10.6 / 7.3 ms;
- gpu-only: 5.45 / 8.5 / 5.66 ms.

The exact path now runs at the robust path's speed at these sizes,
recomputing everything on every call with no temporal reuse.

### Tried and not kept

- **Cluster size.** Chunks of 64, 128 and 512 triangles were level with 256
  at Giant, so 256 stays.
- **Overlapping the materializer's bake with the plan's assembly.** No
  gain, because the branch it would overlap is already the critical one.
- **Seam edges beside the emission, and referenced vertices from cluster
  states.** The certificate's seam edges would be collected beside the
  patch emission, and the sliver scan run beside the closing check. The
  host's referenced source vertices would come from the cluster keep states
  instead of the expanded masks. The output was hash-identical, but over
  seven interleaved Giant x1 rounds the medians were 20.61 -> 20.02 ms
  (cpu-only) and 10.37 -> 10.48 ms (gpu-only). That is within noise, so it
  was reverted.
- **Seam flood.** See Section 7; it remains rejected.

The remaining linear cost at Giant is the host materializer's bake of the
untouched source (remap and append, about 5.5 ms on cpu-only). Any host
output pays it. Exact swept-region reuse between frames is the next step
if the host lanes must go below the robust path.

## 12. Repeated calls: exact reuse across a moving cutter (2026-11-08, branch `gpu-w5/exactbool-reuse`)

Section 11 recomputes every call from scratch. Two commits on top of
a5580d86 carry state from one call to the next when the same body is cut
again, which is the moving-cutter case. Neither changes any output:
the reuse only skips work whose result is already known to be identical.

- **ede833b9: exact selection reuse.** The engine keeps an
  `ExactReuseSlot` (`exact_surface.rs`) with an entry for each of the last
  two bodies it cut (keyed by mesh fingerprint, triangle count and vertex
  count). An entry holds the previous call's per-cluster keep states
  (0, 1 or 2 = dirty), the expanded triangle keep mask and, for the host
  materializer, per-vertex counts of kept incident triangles plus the
  referenced-vertex flags. On the next call the plan still classifies
  every cluster from scratch (Section 11), then compares the new states
  with the stored ones. Only the clusters that were dirty before, are dirty
  now, or changed state are rewritten in the mask; their triangles' kept
  flags update the incident counts, and a vertex is referenced when its
  count is non-zero. The result equals the full expansion for any motion,
  including large jumps, so no motion bound is needed. A different body
  misses the slot and takes the full expansion; a third body evicts the
  oldest entry.
- **ede833b9: candidate envelope.** For the exact path only, the CPU broad
  phase of a cutter that only translates relative to the body
  (`CandidateKind::Translation`, the screens' moving-cutter case) keeps an
  envelope: the sorted candidate pairs of a traversal whose slack is
  widened by 1/500 of the scene extent. A later pose with relative
  translation change `d` (max norm) and its own slack `s` reuses the
  envelope when `d + 2 s <= envelope slack` and the operand fingerprints
  match, filtering it with the traversal's own leaf test (triangle
  bounds overlap) in parallel. Otherwise the envelope is rebuilt. The
  filtered list may keep a pair that the traversal's node bounds would
  have culled, but it never misses one the traversal emits, and the
  plan only uses pairs that touch (Section 5), so the plan is unchanged.
  Rotating or scaling cutters take the plain traversal.
- **5125c767: small operands.** The envelope and a parallel traversal
  apply from 16,384 triangles in both operands together, so Small and
  Medium cpu-only calls use them too. Tests and the screen's exactness
  options were added in the same commit.

Memory: an entry costs about 1 byte per triangle plus 5 bytes per vertex
(about 10 MB for the 2.65 M-triangle Giant body); the envelope holds 8
bytes per pair (about 1.7 MB at Giant). `CRATER_EXACT_CANDIDATE_ENVELOPE=0`
turns the envelope off (native only) for A/B runs.

**Lanes.** `GpuEngine` wraps the CPU `Engine`, so the selection reuse
serves all three lanes: the cpu-only and gpu-cpu host bake, and the
gpu-only packed selection. The candidate envelope serves the cpu-only lane;
the GPU lanes take their candidates from the GPU broad phase as before.

### Exactness

The outputs are the outputs of a5580d86, bit for bit:

- *Tests.* `reused_moving_cutter_calls_equal_fresh_calls_bit_for_bit`
  (`tests/exact_surface_boolean.rs`) drives one engine through a
  moving-cutter schedule on a body of more than 200,000 triangles, for
  Difference and Union: 12 small steps (envelope reused, then rebuilt), a large jump, the
  cutter leaving the body (x = 4), re-entering it, enclosed in it, a second
  body in between (twice), and a rotated pose. Every call is compared with
  a fresh `Engine` on vertex bits, triangles, provenance, the output report
  and the signed-volume bits. The trace showed the envelope reused 19 times
  and rebuilt 14 times, and the clustered path in use.
  `reused_moving_cutter_gpu_lanes_equal_fresh_cpu_calls_bit_for_bit`
  (`tests/gpu_boolean.rs`) does the same for the gpu-cpu result, the
  gpu-only resident buffers and their bake, for Difference and
  Intersection, against a fresh CPU engine.
- *Per-pose hashes, all lanes.* With `CRATER_SCREEN_HASH=1` the screen
  hashes each output mesh (f32 vertex bits and triangle indices) after the
  clock. For Small, Medium, Huge and Giant, x1 and x10, on all three lanes
  (every gpu-only output materialized for its hash), all 1,572 hashes of
  5125c767 equal the base's. The gpu-cpu and gpu-only hashes also equal
  the cpu-only hashes pose for pose (1,048 comparisons).
- *Large jumps and escapes.* `CRATER_SCREEN_POSE_STRIDE=1024` turns
  every call into a large jump through the pose schedule, and
  `CRATER_SCREEN_POSE_ESCAPE=5` moves every fifth pose 10 units away,
  so the cutter leaves the body and re-enters it on the next call. One
  engine reused across the 41 calls of each cell gave, on all three lanes,
  the hashes and volumes of `CRATER_SCREEN_FRESH_ENGINE=1` (a new
  cpu-only engine for every call): 492 of 492 outputs, x1 at all four
  scales.
- *Timed runs.* Per-pose triangle counts, volumes, audit volumes and the
  needle-facet counts of `invalid_outputs` are identical to the base in
  every timed cell, and `materialize_mismatches` is 0.

### Before / after (Difference, the screen's 30,400-triangle cutter over its pose schedule)

Both binaries were measured in the same session, 2026-11-08
12:48-13:11Z: before is a5580d86 and after is 5125c767; the screen's hash
and pose options are off while timing. Each cell is a one-hit call plus 200
timed calls (100 for Huge x10, 60 for Giant x10) over the screen's moving
pose schedule. The base and the after binary of each cell ran back to back
in one GPU lock hold, except Small x10 and Giant x10 gpu-only, which were
split across two consecutive holds. Holds were 14-68 s, each started at a
CPU load of at most 65% with at most 2 rustc running, and `gpu-bench.next`
was honoured.

The columns are milliseconds per Boolean call; "cpu-only after / lane
after" is the speed of the lane relative to the cpu-only lane after the
change; the competitor medians are from the 2026-11-07 boolbench run on the
same poses (Section 10). The raw results, the plans and the summary are in
`benchmarks/reports/runs/2026-11-08-windows-w5-exactbool-reuse/`.

| Case | Lane | Before one-hit | Before median | Before p95 | Before p99 | After one-hit | After median | After p95 | After p99 | After / before | cpu-only after / lane after | Trueform | MeshLib | Manifold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small x1 | cpu-only | 7.085 | 4.716 | 5.953 | 9.352 | 6.724 | 3.374 | 4.762 | 8.065 | 0.72 | 1.00 | 9.983 | 5.665 | 12.04 |
| small x1 | gpu-cpu | 7.019 | 5.162 | 6.608 | 9.417 | 8.105 | 5.133 | 6.473 | 10.13 | 0.99 | 0.66 | 9.983 | 5.665 | 12.04 |
| small x1 | gpu-only | 7.827 | 5.247 | 6.706 | 9.542 | 7.391 | 5.008 | 6.409 | 10.71 | 0.95 | 0.67 | 9.983 | 5.665 | 12.04 |
| small x10 | cpu-only | 55.03 | 50.79 | 60.99 | 65.79 | 39.21 | 34.96 | 44.99 | 50.84 | 0.69 | 1.00 | 109.0 | 57.62 | 138.8 |
| small x10 | gpu-cpu | 54.59 | 56.43 | 68.91 | 73.28 | 56.49 | 56.77 | 67.59 | 74.01 | 1.01 | 0.62 | 109.0 | 57.62 | 138.8 |
| small x10 | gpu-only | 57.40 | 53.85 | 65.57 | 72.51 | 56.19 | 54.60 | 65.79 | 70.74 | 1.01 | 0.64 | 109.0 | 57.62 | 138.8 |
| medium x1 | cpu-only | 9.626 | 6.957 | 7.743 | 8.435 | 5.920 | 3.355 | 4.195 | 4.529 | 0.48 | 1.00 | 15.40 | 9.682 | 21.61 |
| medium x1 | gpu-cpu | 5.827 | 3.441 | 3.937 | 4.545 | 6.306 | 3.915 | 4.712 | 5.125 | 1.14 | 0.86 | 15.40 | 9.682 | 21.61 |
| medium x1 | gpu-only | 5.681 | 3.212 | 3.730 | 4.111 | 6.562 | 3.215 | 9.261 | 15.20 | 1.00 | 1.04 | 15.40 | 9.682 | 21.61 |
| medium x10 | cpu-only | 76.76 | 72.91 | 83.87 | 92.45 | 40.11 | 35.81 | 42.43 | 47.11 | 0.49 | 1.00 | 205.0 | 76.92 | 201.5 |
| medium x10 | gpu-cpu | 43.13 | 51.92 | 60.19 | 63.64 | 46.22 | 53.04 | 62.63 | 66.03 | 1.02 | 0.68 | 205.0 | 76.92 | 201.5 |
| medium x10 | gpu-only | 34.58 | 37.53 | 51.81 | 55.90 | 37.10 | 38.95 | 52.71 | 55.93 | 1.04 | 0.92 | 205.0 | 76.92 | 201.5 |
| huge x1 | cpu-only | 11.16 | 7.919 | 10.65 | 18.72 | 19.01 | 6.778 | 9.871 | 15.12 | 0.86 | 1.00 | 27.50 | 47.85 | 112.2 |
| huge x1 | gpu-cpu | 9.533 | 6.916 | 9.400 | 16.34 | 9.493 | 6.763 | 12.38 | 19.07 | 0.98 | 1.00 | 27.50 | 47.85 | 112.2 |
| huge x1 | gpu-only | 6.849 | 5.763 | 7.068 | 11.96 | 7.783 | 5.068 | 6.272 | 8.296 | 0.88 | 1.34 | 27.50 | 47.85 | 112.2 |
| huge x10 | cpu-only | 88.60 | 84.96 | 109.1 | 112.8 | 82.26 | 74.71 | 93.23 | 97.97 | 0.88 | 1.00 | 266.2 | 441.0 | 1053.0 |
| huge x10 | gpu-cpu | 69.28 | 77.22 | 97.79 | 118.9 | 81.19 | 77.18 | 94.21 | 107.7 | 1.00 | 0.97 | 266.2 | 441.0 | 1053.0 |
| huge x10 | gpu-only | 63.57 | 68.98 | 85.97 | 88.83 | 64.99 | 64.82 | 85.39 | 94.14 | 0.94 | 1.15 | 266.2 | 441.0 | 1053.0 |
| giant x1 | cpu-only | 22.08 | 21.64 | 58.83 | 65.41 | 19.66 | 16.50 | 48.89 | 55.24 | 0.76 | 1.00 | 70.41 | 203.3 | 503.1 |
| giant x1 | gpu-cpu | 18.91 | 18.68 | 54.40 | 58.21 | 20.23 | 17.44 | 48.55 | 56.38 | 0.93 | 0.95 | 70.41 | 203.3 | 503.1 |
| giant x1 | gpu-only | 17.32 | 11.15 | 18.56 | 24.42 | 17.75 | 10.27 | 16.57 | 23.21 | 0.92 | 1.61 | 70.41 | 203.3 | 503.1 |
| giant x10 | cpu-only | 279.5 | 262.5 | 336.8 | 351.5 | 243.9 | 209.0 | 280.5 | 351.4 | 0.80 | 1.00 | 928.2 | 1730.6 | 4303.7 |
| giant x10 | gpu-cpu | 226.0 | 233.5 | 308.3 | 359.2 | 210.1 | 212.2 | 301.4 | 344.2 | 0.91 | 0.99 | 928.2 | 1730.6 | 4303.7 |
| giant x10 | gpu-only | 137.6 | 159.4 | 198.1 | 209.0 | 123.4 | 151.6 | 196.3 | 229.6 | 0.95 | 1.38 | 928.2 | 1730.6 | 4303.7 |

**cpu-only** is faster at every scale: 0.48-0.49 of the base at Medium,
0.69-0.72 at Small, 0.76-0.80 at Giant and 0.86-0.88 at Huge. Small and
Medium gain from the candidate envelope and the parallel traversal; Huge
and Giant gain from both reuse paths. The cpu-only lane is now the fastest
lane for Small and Medium (3.4 ms per x1 call): 1.7x and 2.9x faster than
MeshLib and 3.0x and 4.6x faster than Trueform.

**gpu-only** is best for Huge and Giant: 1.34x the cpu-only speed at Huge
x1 and 1.61x at Giant x1 (10.3 ms per call), 5.4x and 6.9x faster than
Trueform and 9.4x and 20x faster than MeshLib. Its median is 0.88-0.95 of
the base at Huge and Giant, and level at Small and Medium. **gpu-cpu** is
0.91-0.93 of the base at Giant and level elsewhere.

**Same-hold re-checks.** Medium x1 and Huge x1 were measured again after
the main run, base and after interleaved in the same holds (medians in ms,
mean of the rounds; outputs identical in every round):

| Case | Lane | Rounds | Before | After | After / before |
|---|---|---|---|---|---|
| medium x1 | cpu-only | 2 | 6.701 | 3.335 | 0.50 |
| medium x1 | gpu-cpu | 2 | 3.489 | 3.562 | 1.02 |
| medium x1 | gpu-only | 2 | 3.089 | 3.167 | 1.03 |
| huge x1 | cpu-only | 3 | 7.886 | 6.352 | 0.81 |
| huge x1 | gpu-cpu | 3 | 6.867 | 6.370 | 0.93 |
| huge x1 | gpu-only | 3 | 4.997 | 4.789 | 0.96 |

Medium on the GPU lanes is level with the base, as expected: below 65,536
triangles there is no cluster graph to reuse, and the GPU lanes take their
candidates from the GPU broad phase. A first two-round Huge re-check
(13:24-13:31Z, split over two holds) read 0.98 / 1.09 / 1.07; the
three-round run above, interleaved in alternating order, puts the GPU
lanes at 0.93 and 0.96, so Huge is a small gain within the noise of single
rounds (about 0.4 ms). The main run's Huge x1 cpu-only one-hit of 19.01 ms
is a single outlier: over the five re-check rounds the one-hit call took
10.1 ms after against 9.8 ms before (the first call builds the envelope and
the reuse entry).

### Tried and not kept

- **Per-chunk bake volume cache.** The host bake sums the signed volume
  per 65,536-triangle chunk; caching the sums of chunks with no rewritten
  triangle was hash-identical but net neutral at Giant (bake -0.5 ms,
  selection +1.0 ms for tracking the touched chunks), so it was reverted.

### What remains

- **GPU lanes against cpu-only.** The goal of 5x over cpu-only is not
  reached: gpu-only is 1.34x (Huge x1) to 1.61x (Giant x1). Each call
  still recomputes, on the CPU, the exact work that depends on the pose:
  the touching pairs' predicate table, the triangle splits, the
  classification and the certificate (about 7-8 ms at Giant on cpu-only).
  When the cutter moves, every touching pair changes, so this work cannot
  be reused exactly; only the untouched region can, and that is what this
  section reuses. Moving the pair table and the splits to the GPU with
  exact (expansion) arithmetic is the remaining path to a larger GPU
  margin.
- **Host bake.** The host lanes still remap and append the whole untouched
  source on every call (about 5.5 ms at Giant, bound by memory bandwidth).
  A delta output that patches the previous mesh in place would remove it,
  but changes the result's index order, so it needs a new API.
- **Tails.** Giant p95 and p99 come from poses whose local certificate
  does not hold (slivers), which fall back to the full topology report
  (about 35 ms); this is unchanged from the base. The envelope rebuild
  adds about 4 ms at Giant on the calls that rebuild it (about one call
  in five of the screen schedule).
- **Rotating cutters** take the plain traversal (no envelope); the
  selection reuse still applies.

## 13. GPU narrow phase for the pair table: measured and not built (2026-11-08, branch `gpu-w6/exactbool-gpu-pairs`)

Section 12 named the next step: move the pose-dependent exact work (the
touching-pair table and the splits) to the GPU, with exact expansion
arithmetic or a certified f32 screen plus an exact host fallback. The
plan was to have a GPU narrow phase evaluate the `orient3d` signs of each
candidate pair and flag only uncertain pairs for the host. Before
building it, the per-call work of the gpu-only lane was measured. The
measurement shows that this screen cannot pay on this workload, so it
was not built. This section records the numbers and a small host-side
scheduling change that was tried and not kept. The branch's code is
unchanged from 3b8fe309.

### Where a gpu-only call goes (Giant x1 Difference)

An instrumented build was used (environment-gated timers, not committed;
the patch is `profile/instrumentation.patch` in the results directory).
It timed each call of the screen's moving-cutter schedule, 24 calls in
one lock hold at 61% CPU load:

| Step | ms per call (wall) | CPU time summed over threads |
|---|---|---|
| GPU broad phase, candidate pairs including readback | 0.58-0.76 | - |
| Host plan outside the exact core (prepared lookups, reuse slot, plan cache) | 0.5-1.0 | - |
| Exact core: pair contacts (`evaluate_pairs`, ~5,300 pairs) | 1.14-1.49 | 5.2-6.2 ms |
| Exact core: vertex table (serial sorts) | 0.56-0.84 | - |
| Exact core: split, with the cluster union beside it | 3.1-4.4 | 35-42 ms |
| Exact core: classification | 1.9-2.7 | - |
| Exact core: patch, certificate, and packed selection beside them | 2.2-2.9 | - |
| GPU preview assembly and upload | 0.64-0.73 | - |

The total was 11.4-12.7 ms per call at this load; Section 12's quieter
run measured 10.3 ms.

A serial probe in the same calls split the pair step:

- world triangles (f32 transform, then the exact dominant axis): 0.64-0.69 ms;
- the six plane-side `orient3d` signs alone: 0.19-0.20 ms;
- the complete exact `intersect`, signs included: 1.77-1.82 ms.

The pairs are the GPU broad phase's 5,257-5,310 candidates. Of these,
5,144-5,174 pass the sign test and 4,968-4,970 are contacts. Each contact
record is 864 bytes.

The split's CPU time breaks down as follows (summed over threads, about
5,000 affected triangles, 14,900 inserted points):

- setup of the local point and constraint lists: 4.5-5.6 ms;
- the constrained triangulation: 12.7-14.0 ms;
- the Lawson pass: 7.4-8.4 ms;
- fragment grouping, coplanar containment and references: about 14 ms.

### Why the GPU narrow-phase screen does not pay

- **Nothing left to cull.** The compact GPU broad phase already applies a
  plane test and a SAT test with certified slack (Section 5). About 94% of
  the pairs it emits are true contacts, and 98% pass the sign test. A
  sign screen could remove about 100-300 pairs per call.
- **Signs are a small part of the pair step.** The signs are about 10% of
  the pair step's serial cost (0.19 of 1.8 ms). The rest is building the
  keyed contact: classifying the section ends, and creating the implicit
  points with their filtered homogeneous coordinates in 864-byte records.
  The split and the classification consume those records, so the host
  must build them in any case. A certified GPU sign table would save at
  most about 0.2 ms of CPU, about 0.02 ms of wall time on the shared pool.
- **The coordinates are not on the GPU.** The host's world coordinates are
  glam's f32 `transform_point3` of the local vertex, without FMA, widened
  to f64. To produce the same signs, a GPU screen would need either an
  opaque non-fused replica of that rounding (Dekker style, see the FMA
  rules in the agent brief) or an upload of the candidates' host-rounded
  triangles. The upload is a second round trip, about 0.3-0.6 ms on the
  Gen1 link, which costs more than the screen could save.
- **The cost is downstream.** The large per-call cost is the split (35-42
  ms of CPU, 3-4 ms of wall time), then classification and assembly (about
  2 ms each). The split is an incremental constrained triangulation per
  affected triangle: exact implicit-point predicates, Sloan constraint
  recovery and a Lawson pass, with filtered and big-integer fallbacks and
  variable work per triangle. Porting it to the GPU with expansion
  arithmetic, bit-identical to the host, is the only route to a large GPU
  margin over cpu-only, and it is a project of several days. The GPU lanes
  therefore stay at the Section 12 ratios (gpu-only 1.3-1.6x cpu-only at
  Huge and Giant x1), well short of 5x.

### Tried and not kept: finer scheduling of the pair and split passes

The change (`tried-scheduling-1d48dae9.patch` in the results directory)
moved no work to the GPU and was meant to change no output:

- the pair contacts ran in chunks of 64 instead of 256 and moved into one
  reserved vector;
- the vertex-key sort and the two per-face record sorts ran in parallel.
  Their entries are unique, so the order is the serial order;
- the per-face contact lists became ranges into one shared list;
- the A and B splits ran side by side.

**Gates.** All gates passed at 1d48dae9:

- `exact_surface_boolean`, `surface_boolean`, `cpu_boolean`,
  `boolean_chain` and `arranged_boolean_chain`, including
  `reused_moving_cutter_calls_equal_fresh_calls_bit_for_bit`;
- `gpu_boolean`, native and with `CRATER_GPU_LIMITS=webgpu-default`
  (30 passed each), including the GPU reuse identity test;
- the CPU lib tests (561 passed);
- the wasm32 checks of `boolcompute` and `crater-wasm`.

In every timed cell that ran, the per-pose triangle counts, volumes and
audit volumes equal the base's, and `materialize_mismatches` is 0.

**Timing.** The host was saturated by other agents throughout: CPU load
was 59-93% at lock start, with 4-6 rustc processes. Interleaved Giant x1
rounds in single holds (medians in ms, mean over rounds):

| Lane | Rounds | Base 3b8fe309 | 1d48dae9 | Ratio | Rounds faster |
|---|---|---|---|---|---|
| cpu-only | 8 | 25.07 | 23.16 | 0.92 | 7 of 8 |
| gpu-only | 8 | 15.46 | 14.83 | 0.96 | 5 of 8 |
| gpu-cpu | 3 | 19.33 | 19.75 | 1.02 | 2 of 3 |

The A/B matrix (`matrix/`, 200 calls per x1 cell and 100 per Huge x10
cell; holds at 45% and 59% load) disagrees from cell to cell. Huge x10
gpu-cpu was split across the two holds. The
after/before median ratios were:

- Huge x1: 0.95 (cpu-only), 1.08 (gpu-cpu), 0.98 (gpu-only);
- Huge x10: 0.95, 0.82, 1.07;
- Giant x1: 1.17 (cpu-only), 0.83 (gpu-cpu).

The matrix did not finish. The Giant x1 gpu-only cell, all Giant x10
cells and the per-pose hash run (`plan-hash-w6.json`, all scales, x1 and
x10, three lanes) needed the GPU lock again, but it was not acquired
between 15:21 and 15:42Z: other agents took every release. Without a
hash run and with no gain that stands above this noise, the change was
reverted. Only this note and the measurements are kept.

### What remains

- **GPU split.** Moving the per-triangle split, the classification and
  the certificate to the GPU with exact (expansion) arithmetic is still
  the path to a GPU margin of several times over cpu-only. It is a
  several-day port, and the triangulation has to stay bit-identical to
  the host's.
- **Lower-risk host work.** Contact records 4-8 times smaller (store keys
  and point definitions; compute the filtered coordinates lazily in the
  split) would cut the cost of building contacts. The probe shows that
  building contacts, not evaluating signs, is most of the pair step. The split's grouping pass (about 14 ms of CPU) has
  repeated binary searches of the generated-vertex keys that a per-split
  index could replace.
- The Section 12 items (host bake, tails, rotating cutters) are unchanged.

## 14. Host split: per-split reference index, measured and not kept (2026-11-08, branch `gpu-w7/exactbool-contacts`)

Section 13 named two cheaper host options for the exact core: contact
records 4-8 times smaller, with the filtered coordinates computed lazily
inside the split, and a per-split index in place of the repeated binary
searches of the generated-vertex keys. This wave had about 45 minutes.
The record change touches the pair step, the vertex table, the split and
the classification, and it could not be built and gated in that time.
The index is a local change, so it was the one tried. It is exact, but
its gain is too small to measure on this host, so it was reverted. The
code on this branch is unchanged from 9e3e730b.

### The change

In `split_triangle`, every fragment vertex and every group-boundary
endpoint is resolved to an output `VertexRef` through the `reference`
closure. For a generated point, that closure ran
`VertexTable::generated_index`, a binary search of all generated keys
(about 15,000 at Giant x1), once per use. A corner of operand B also ran
an `alias_of_b` search per use. The tried patch
(`tried-split-reference-index.patch` in the results directory) resolves
each corner and each extra point once per split, into a three-entry
array and a vector indexed like `extras`. `reference` then reads those.
The lookups and their order of results are the same. Only the number of
searches changes.

### Exactness

Per-pose output hashes (`CRATER_SCREEN_HASH=1`, positions and
indices of every output mesh, cpu-only lane) of the patched screen equal
the base screen's in all 14 cells that ran:

- Small, Medium, Huge and Giant x1: Difference, Union and Intersection, 13 poses each;
- Huge and Giant x10: Difference, 70 poses each.

The triangle counts and volumes were also equal in every timed round
(`hash/hash-compare.json` and `ab/` in the results directory). The base
screen was built from 3b8fe309. Between 3b8fe309 and 9e3e730b the only
source change is in `gpu_level_set.rs`, so the exact path is the same.

**Gates on the patched tree** (all passed):

- `exact_surface_boolean`, `surface_boolean`, `cpu_boolean`,
  `boolean_chain` and `arranged_boolean_chain`, including
  `reused_moving_cutter_calls_equal_fresh_calls_bit_for_bit`;
- `gpu_boolean`, native and with `CRATER_GPU_LIMITS=webgpu-default`
  (30 passed each), including
  `reused_moving_cutter_gpu_lanes_equal_fresh_cpu_calls_bit_for_bit`;
- the CPU lib tests (561 passed);
- the wasm32 checks of `boolcompute` (with `gpu`) and `crater-wasm`.

### Timing

All medians are in ms per call, as the mean over interleaved rounds
(base, then patched, alternating). The host was shared with other
agents' builds (4-6 rustc processes).

| Lane | Scale | Load at start | Rounds | Base | Patched | Ratio | Rounds faster |
|---|---|---|---|---|---|---|---|
| cpu-only | Giant x1 | 74% | 6 | 19.73 | 19.48 | 0.99 | 4 of 6 |
| cpu-only | Giant x1 (in the GPU-lock hold) | 65% | 4 | 19.31 | 18.95 | 0.98 | 3 of 4 |
| gpu-only | Giant x1 (GPU-lock hold 16:09:26-16:10:08Z) | 65% | 4 | 12.01 | 12.33 | 1.03 | 1 of 4 |
| cpu-only | Huge x1 | 59% | 8 | 8.14 | 8.14 | 1.00 | 5 of 8 |

The cpu-only Giant x1 rounds lean slightly toward the patch, by 0.25-0.36
ms (1-2%). The round-to-round spread of the base alone is 17.4-23.6 ms,
and the other cells show no difference. This is not a clear win, so the
change was reverted.

### What this says about the split

The binary searches are not where the split's CPU time goes. An
estimate, not a measurement: at Giant x1 (about 5,000 split triangles
with a few fragments each), the split resolves on the order of 10^5
references per call. At 50-100 ns per search, that is a few ms of CPU
spread over 16 threads, or a few tenths of a ms of wall time. That
matches the size of the lean above. Most of the roughly 14 ms of CPU
that Section 13 counted for "fragment grouping, coplanar containment and
references" must be elsewhere in that pass. The remaining candidates are
the grouping and the copies of each local point's `PointDef` into the
split's `defs`; neither was measured separately. The constrained
triangulation (12.7-14.0 ms of CPU) and the Lawson pass (7.4-8.4 ms) are
still the largest parts. Small edits to the bookkeeping cannot move the
wall time by more than the noise on this host.

### What remains

- **Smaller contact records.** This is still the host option with a
  measurable target. Building contacts (keyed points with filtered
  homogeneous coordinates, 864-byte records) is most of the 1.1-1.5 ms
  pair step, and the vertex table's serial sorts move those records. It
  needs about a day: the pair step, the vertex table, the split and the
  classification all read `Point`. It also needs a hash run over all
  scales and lanes, because the filtered coordinates feed the
  triangulation's predicates.
- **The triangulation itself.** This is the GPU split from Section 13,
  or a cheaper host triangulation per affected triangle. It is the only
  route to a gain of several times.

## 15. Exact core: contact records stay in place, parallel vertex table (2026-11-08, branch `gpu-w8/exactbool`)

Section 13 profiled a Giant x1 gpu-only call and found two serial host
steps ahead of the split: building the pair contacts (1.1-1.5 ms) and the
vertex table (0.56-0.84 ms). This wave had about 75 minutes. Shrinking the
864-byte contact records (Section 14, "What remains") needs about a day,
so this wave kept the records and removed the serial copies and sorts
around them instead. Commit 05ee7235 (plus a wasm-only `cfg` on one
helper) changes only `exact_surface.rs`, and the output is unchanged.

### Profile first

`CRATER_SURFACE_TRACE=1` prints the exact plan's phase laps for every
call. The base (a84dcc24) at Giant x1, cpu-only lane, median over 48 calls
at 90% CPU load, in ms:

- pairs: 3.33;
- table: 1.12;
- split: 7.48;
- classify: 3.81;
- assemble: 5.43.

The pair and table laps were serial for most of their time:

- **Pairs.** The workers' chunks were flattened into one vector, which is
  a serial copy of about 5,000 records of 864 bytes (4.3 MB), with the
  regrowth copies on top, because a flattening iterator does not know its
  length.
- **Table.** The vertex table walked every record serially for its
  handles, sorted them serially, and then gathered a copy of every
  generated point (about 5,000 points of about 290 bytes).
- **Per-face lists.** Each affected triangle got its own `Vec` of contact
  references (about 5,000 small allocations), built serially.

### The change

- `evaluate_pairs` returns the workers' chunks as they are. The plan builds
  one list of references in pair order, so record `i` is the same record
  as before.
- The vertex table collects its (key, record, slot) handles per chunk of
  256 records in parallel and concatenates them. It sorts them with a
  parallel sort when there are 1,024 or more. The handles are pairwise
  distinct, because (record, slot) is unique, so the sorted order, and
  therefore the first record of each key that the table keeps, is the
  serial sort's. The table now holds references to those points instead
  of copies.
- The per-face contact lists are slices of one list sorted by (face,
  record). The sort is the same distinct-entry sort, so each slice has the
  same records in the same order as the old per-face `Vec`.
- The A and B splits run side by side (`rayon::join`). Each operand's
  splits are still collected in face order, and if A fails, its error is
  the one reported, as before.
- The wasm32 build keeps the serial paths.

### Exactness

The output is the base's output, bit for bit:

- **Per-pose hashes, all three lanes.** With `CRATER_SCREEN_HASH=1`,
  every output mesh is hashed (vertex bits and indices), and in the
  gpu-only lane every call is audited and materialized for its hash.
  Base a84dcc24 and the after build gave identical hashes for 756 outputs
  per binary: Small, Medium, Huge and Giant; x1 (13 poses) and x10 (50
  outputs); cpu-only, gpu-cpu and gpu-only (24 of 24 cells).
  `materialize_mismatches` is 0 in every cell (`hash/hash-compare.json`).
- **Timed runs.** Triangle counts are equal in every timed round, and
  `materialize_mismatches` is 0.
- **Gates** (all passed at 05ee7235, logs in `gates/`):
  - `exact_surface_boolean` (8 passed), including
    `reused_moving_cutter_calls_equal_fresh_calls_bit_for_bit`;
  - `surface_boolean`, `cpu_boolean`, `boolean_chain` and
    `arranged_boolean_chain`;
  - `gpu_boolean` natively and with
    `CRATER_GPU_LIMITS=webgpu-default` (30 passed each), including
    `reused_moving_cutter_gpu_lanes_equal_fresh_cpu_calls_bit_for_bit`;
  - the CPU lib tests (561 passed);
  - `cargo check` for wasm32 of `boolcompute` (with `gpu`) and
    `crater-wasm`. Both were re-run after the wasm-only `cfg`; they
    pass with no new warning.
  - No shader was touched, so no `*_dx12` test applies.

### Timing

The host was saturated throughout by other agents' builds. CPU load was
90-100% at every start, with 6-12 rustc processes, so the numbers below
are slower and noisier than Sections 11-12. Base and after ran
interleaved, alternating which went first.

**Phase laps, cpu-only, interleaved (no GPU lock; the cpu-only lane does
not use the GPU).** Medians over every call of the runs, in ms:

| Run | Load | Calls per binary | Pairs base -> after | Table base -> after | Pairs + table saved | Split base -> after |
|---|---|---|---|---|---|---|
| Giant x1 (3 rounds of 12) | 90% | 48 | 3.33 -> 1.00 | 1.12 -> 0.57 | 2.88 | 7.48 -> 5.10 |
| Giant x1 (4 rounds of 16) | 93% | 80 | 2.59 -> 1.18 | 1.04 -> 0.65 | 1.80 | 5.12 -> 5.86 |
| Huge x1 (3 rounds of 16) | 97% | 57 | 1.53 -> 0.65 | 0.59 -> 0.44 | 1.03 | 3.11 -> 2.52 |

The pair and table laps fall in every run: by about 1.8-2.9 ms at Giant
x1 and 1.0 ms at Huge x1. The split lap is within its noise. The contact
count (about 5,000 at Giant x1) is the same on every lane: the GPU lanes
send about 5,300 candidate pairs where the cpu-only lane sends 57,000. The
serial copies removed here scale with the contacts, not with the
candidates.

**End to end, one GPU lock hold (17:22:05-17:23:17Z, load 93%, 8
rustc).** The hold covered Giant x1 (30 timed calls per round) and Huge x1
(40), with two interleaved rounds per lane. The values are milliseconds
per call, as the mean over the rounds. "cpu-only after / lane after" is
the lane's speed against the cpu-only lane after the change. The
competitor columns divide the 2026-11-07 boolbench median on the same
poses (Section 10) by the after median.

| Case | Lane | Rounds | Before one-hit | Before median | Before p95 | Before p99 | After one-hit | After median | After p95 | After p99 | After / before | Rounds faster | cpu-only after / lane after | Trueform / after | MeshLib / after |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| huge x1 | cpu-only | 2 | 16.33 | 10.60 | 19.90 | 25.12 | 12.88 | 10.33 | 19.73 | 21.96 | 0.97 | 1 of 2 | 1.00 | 2.7 | 4.6 |
| huge x1 | gpu-cpu | 2 | 21.76 | 10.65 | 18.69 | 21.26 | 12.31 | 9.645 | 14.35 | 15.85 | 0.91 | 2 of 2 | 1.07 | 2.9 | 5.0 |
| huge x1 | gpu-only | 2 | 11.72 | 7.933 | 14.81 | 17.04 | 13.58 | 7.700 | 14.83 | 21.15 | 0.97 | 1 of 2 | 1.34 | 3.6 | 6.2 |
| giant x1 | cpu-only | 2 | 41.43 | 27.27 | 68.66 | 104.3 | 34.46 | 22.55 | 84.68 | 107.2 | 0.83 | 2 of 2 | 1.00 | 3.1 | 9.0 |
| giant x1 | gpu-cpu | 2 | 71.50 | 41.36 | 97.09 | 126.7 | 43.60 | 24.55 | 55.39 | 90.21 | 0.59 | 2 of 2 | 0.92 | 2.9 | 8.3 |
| giant x1 | gpu-only | 2 | 42.31 | 19.99 | 47.42 | 74.83 | 28.81 | 15.55 | 21.54 | 27.31 | 0.78 | 2 of 2 | 1.45 | 4.5 | 13.1 |

- **Giant x1.** All six rounds were faster after the change, on all three
  lanes.
- **Huge x1.** Four of six rounds were faster.
- **Size of the gain.** The round-to-round spread of the base alone is
  large in this hold (Giant x1 gpu-only: 24.6 and 15.4 ms). The ratios
  above therefore overstate the gain. The phase laps give the size of the
  saving: about 2 ms per Giant x1 call and 1 ms per Huge x1 call. On a
  quiet host (Section 12: 10.3 ms gpu-only, 16.5 ms cpu-only at Giant x1)
  that is about 10-20% of the call.
- **Small and Medium** were timed after the resumed run; see the next table.

**Small and Medium x1, Small x10, one GPU lock hold (18:26:00-18:26:54Z,
load 63% at start, 2 rustc).** Same format as above: base a84dcc24
against 05ee7235, two interleaved rounds per lane, 40 timed calls per
round at x1 and 20 at x10 (`ab/h3-*`, `ab-h3-table.md`).

| Case | Lane | Rounds | Before one-hit | Before median | Before p95 | Before p99 | After one-hit | After median | After p95 | After p99 | After / before | Rounds faster | cpu-only after / lane after | Trueform / after | MeshLib / after |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small x1 | cpu-only | 2 | 8.388 | 3.97 | 5.164 | 7.376 | 6.406 | 3.354 | 4.343 | 6.754 | 0.84 | 2 of 2 | 1.00 | 3.0 | 1.7 |
| small x1 | gpu-cpu | 2 | 14.82 | 6.022 | 9.85 | 16.14 | 6.955 | 5.137 | 5.718 | 8.413 | 0.85 | 2 of 2 | 0.65 | 1.9 | 1.1 |
| small x1 | gpu-only | 2 | 7.848 | 5.326 | 5.837 | 7.629 | 8.052 | 5.328 | 9.455 | 12.13 | 1.00 | 1 of 2 | 0.63 | 1.9 | 1.1 |
| medium x1 | cpu-only | 2 | 6.244 | 4.048 | 5.613 | 6.747 | 5.364 | 3.083 | 4.378 | 4.741 | 0.76 | 2 of 2 | 1.00 | 5.0 | 3.1 |
| medium x1 | gpu-cpu | 2 | 7.435 | 4.097 | 5.642 | 6.746 | 5.922 | 3.639 | 4.271 | 4.431 | 0.89 | 2 of 2 | 0.85 | 4.2 | 2.7 |
| medium x1 | gpu-only | 2 | 6.685 | 4.198 | 5.312 | 10.7 | 5.727 | 3.556 | 4.687 | 5.357 | 0.85 | 2 of 2 | 0.87 | 4.3 | 2.7 |
| small x10 | cpu-only | 2 | 47.88 | 33.95 | 58.36 | 58.85 | 42.52 | 33.61 | 56.73 | 61.08 | 0.99 | 1 of 2 | 1.00 | 3.2 | 1.7 |
| small x10 | gpu-cpu | 2 | 69.34 | 57.31 | 85.32 | 90 | 59.62 | 46.45 | 73.06 | 74.85 | 0.81 | 2 of 2 | 0.72 | 2.3 | 1.2 |
| small x10 | gpu-only | 2 | 60.68 | 58.29 | 95.68 | 96.92 | 58.54 | 49.97 | 74.17 | 76.99 | 0.86 | 2 of 2 | 0.67 | 2.2 | 1.2 |

- 16 of 18 round pairs were faster after the change. The medians fall by
  11-24% at Small and Medium x1 on the cpu-only and gpu-cpu lanes, and
  by 15% on gpu-only at Medium x1.
- Small x1 gpu-only is level (5.33 -> 5.33 ms). At this size the call is
  dominated by fixed GPU costs (round trips and uploads), not the exact
  host steps.
- At Small x1 and x10 the GPU lanes are slower than the cpu-only lane on
  this host (0.63-0.72x), as before the change. The GPU lanes are best for
  the Huge and Giant scales.

**Medium and Huge x10, one GPU lock hold (18:30:41-18:32:59Z, load 94% at
start).** Two interleaved rounds, 16 timed calls per round at Medium x10
and 10 at Huge x10 (`ab/h4-*`, `ab-h4-table.md`). The load was high
throughout, and the round-to-round medians of one binary moved by up to
2.5x (Medium x10 cpu-only base: 186 and 74 ms). These ratios are
indicative only; 8 of 12 round pairs were faster after the change.

| Case | Lane | Rounds | Before one-hit | Before median | Before p95 | Before p99 | After one-hit | After median | After p95 | After p99 | After / before | Rounds faster | cpu-only after / lane after | Trueform / after | MeshLib / after |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medium x10 | cpu-only | 2 | 204.9 | 129.9 | 255 | 255 | 113.1 | 131 | 360.5 | 360.5 | 1.01 | 1 of 2 | 1.00 | 1.6 | 0.6 |
| medium x10 | gpu-cpu | 2 | 170.4 | 126.6 | 227.8 | 227.8 | 119.7 | 72.85 | 141.9 | 141.9 | 0.58 | 1 of 2 | 1.80 | 2.8 | 1.1 |
| medium x10 | gpu-only | 2 | 103.4 | 68.17 | 312.2 | 312.2 | 94.76 | 72.96 | 219.9 | 219.9 | 1.07 | 1 of 2 | 1.80 | 2.8 | 1.1 |
| huge x10 | cpu-only | 2 | 171.9 | 153.5 | 227.2 | 227.2 | 255.2 | 138.5 | 246.7 | 246.7 | 0.90 | 2 of 2 | 1.00 | 1.9 | 3.2 |
| huge x10 | gpu-cpu | 2 | 208.2 | 173.9 | 241 | 241 | 146.9 | 129 | 192.2 | 192.2 | 0.74 | 2 of 2 | 1.07 | 2.1 | 3.4 |
| huge x10 | gpu-only | 2 | 259 | 151.5 | 234 | 234 | 200.7 | 130.2 | 234.6 | 234.6 | 0.86 | 1 of 2 | 1.06 | 2.0 | 3.4 |

**Not usable: x10 and the gpu-only phase trace.** A second hold timed Huge
and Giant x10 (17:26:41-17:31:34Z). It ran 4.9 minutes, over the 3-minute
rule, because the host was thrashing. Round-to-round medians moved by 2-5x
(Giant x10 gpu-cpu base: 377 and 775 ms). Its ratios (0.46-1.67) are
noise. A later hold (17:44:42-17:57:32Z, 12.8 minutes) ran the Giant x10
GPU-lane hash runs and a traced gpu-only Giant x1 A/B. Its calls took
390-806 ms each, against about 10-25 ms elsewhere, so the trace is not
used either. Both holds' raw files are kept (`ab/h2-*`,
`prof/giantx1gpu-*`) with this note. The hash results of that hold are
valid: they do not depend on timing. This report records the two
over-long holds.

### Tried and not kept / not attempted

- **Smaller contact records** (keys and point definitions only, with the
  filtered coordinates computed lazily in the split). Not attempted in
  this wave. The change touches the pair step, the vertex table, the split
  and the classification, and it needs about a day. With the copies gone,
  the records' size now costs only the workers' own writes and the cache
  misses of the readers.
- **Per-split reference index.** This is Section 14's change: exact,
  neutral, not kept. It was not revived.
- **Smaller pair chunks** (64 instead of 256, Section 13). These were not
  re-tried: the GPU lanes' 5,300 pairs give 21 chunks of 256, and that
  setting is unchanged here.
- **Edge-twin index in the split's grouping** (resumed run, 18:05-18:24Z).
  A sub-phase probe in `split_triangle` (trace-only timers, never committed;
  `split-probe.patch`) split the split's CPU time at Giant x1, cpu-only
  lane, median of 20 calls, summed over threads, in ms:

  | Sub-phase | CPU ms |
  |---|---|
  | setup (keys, extras, constraints) | 4.0 |
  | constrained triangulation | 13.3 |
  | Lawson pass (`improve_triangle_shapes`) | 8.0 |
  | coplanar containment | 1.1 |
  | edge twins and union-find | 3.3 |
  | fragments (references, off corners) | 6.3 |
  | group boundary edges | 2.4 |
  | copies of the point definitions (`defs`) | 2.9 |

  The "about 14 ms" of grouping and references from Section 13 is
  therefore spread over five small pieces of 1-6 ms each. The one
  quadratic piece is the twin search (each directed edge scans every
  fragment). The tried patch (`tried-split-twin-index.patch`) sorts the
  directed edges of a split with 8 or more fragments and finds each twin
  by binary search; the twin is the lowest-indexed fragment holding the
  reversed edge, which is the one the linear scan finds first, so the
  output is unchanged. Interleaved cpu-only phase laps at Giant x1 (4
  rounds of 16 calls each, load 88%): split CPU 39.9 ms base (05ee7235)
  against 42.3 ms patched, split wall 6.5 against 7.6 ms
  (`prof/g1twin3-*`). The splits have only a few fragments each, so the
  scan was already cheap. Not kept.

### What remains

- **A quiet-host matrix.** All x1 cells and Small, Medium and Huge x10
  are now timed, but on a loaded host. Giant x10 has no usable timing yet;
  it needs a hold of its own per lane on a quiet host. The x10 cells
  should be re-run on a quiet host before their ratios are quoted.
- **The split** is still the largest part of the call (3-4 ms of wall
  time, 35-42 ms of CPU at Giant x1). The probe above shows where: the
  triangulation (13 ms of CPU) and the Lawson pass (8 ms) are half of it,
  and no other piece is above 6 ms. The bookkeeping pieces would have to
  be removed together (for example, one pass that resolves references,
  boundary edges and `defs` from a per-split table) to save a few ms of
  CPU, which is below 1 ms of wall time. Then come classification (about
  2-3 ms) and assembly (1-3 ms).
- **The 5x goal is not reached.** On a quiet host, gpu-only at Giant x1 is
  about 1.6x cpu-only (Section 12). This change shortens the host steps
  that every lane shares, so it does not change that ratio much. Only
  moving the split to the GPU (Section 13) or a much cheaper host
  triangulation can change it.

## 16. Split census: the dominant class is already the cheap one; no GPU split built (2026-11-08, branch `gpu-w9/exactbool-split`)

The wave-9 plan (target 8) asked for a trace-only census of the split
first. A GPU exact small-CDT kernel was to be built only if 85% or more of
the split triangles fall into one fixed small class. This section records
the census and the decision. **No library code changed.** The census
instrumentation (`census.patch`, behind `CRATER_SPLIT_CENSUS=1`) was
used for the runs and then reverted; it is not on the branch.

### Method

- Base: `origin/gpu-w8/exactbool` b031c741 (Section 15).
- Screen: `boolean-three-lane-screen run --cutter fixed --op difference
  --lane cpu-only --warmups 0 --audits 0`. This is the screen's moving
  cutter schedule (pose stride 8). The cpu-only lane needs no GPU lock.
- Calls: Small and Medium x1 8, Huge and Giant x1 4, Small and Medium
  x10 4, Huge x10 2, Giant x10 1.
- One line per call of `split_triangle` (the splits that actually ran, so
  splits that Section 12's reuse skips are not counted). Each line holds:
  - operand and face;
  - inserted points (extras) and constraint segments;
  - coplanar partner flag and constraint crossings;
  - output triangles and Lawson flips;
  - points on source edges and the fast-path flag;
  - three timers: setup, triangulation and Lawson.
- Host: 94-100% CPU load from other agents' builds (19:07-19:18Z). The
  per-line `eprintln!` dominates the call time (0.4-15 s per call). So the
  timers are used **only as shares** between classes, never as absolute
  costs. The per-triangle CPU sum at Giant x1 (49 ms per call) is close to
  Section 15's 35-42 ms of split CPU.

Raw data: `benchmarks/results/2026-11-08-windows-exactbool-split/`. It
holds `census/*-sc.txt.gz` (one `SC` line per split), the screen JSON and
logs, `census-summary.txt` and `.json`, `census.patch`, `census.sh` and
`census_sum.py`. To rerun the summary, gunzip the files to `<name>.err`.

### Shape: every split is one edge-to-edge chain

| Case | Splits | Coplanar | With crossings | Single chain (k points, k-1 segments, 2 on edges) | Fast one-chord path (2 points, 1 segment) | Chain of 4 or fewer points | 5-8 points | 9 or more points |
|---|---|---|---|---|---|---|---|---|
| Small x1 | 7,392 | 0 | 0 | 99.6% | 81.3% | 92.0% | 2.8% | 5.2% |
| Medium x1 | 10,529 | 0 | 0 | 99.8% | 45.4% | 89.5% | 9.6% | 0.9% |
| Huge x1 | 13,204 | 0 | 0 | 99.97% | 55.5% | 87.0% | 10.7% | 2.3% |
| Giant x1 | 25,035 | 0 | 0 | 99.98% | 73.1% | 89.9% | 5.0% | 5.0% |
| Small x10 | 42,419 | 0 | 0 | 99.6% | 81.7% | 92.2% | 2.4% | 5.4% |
| Medium x10 | 58,560 | 0 | 0 | 99.9% | 45.6% | 89.8% | 9.1% | 1.1% |
| Huge x10 | 78,922 | 0 | 0 | 99.99% | 55.5% | 87.4% | 10.1% | 2.4% |
| Giant x10 | 104,834 | 0 | 0 | 99.99% | 73.2% | 90.0% | 5.0% | 5.0% |

- No split on this schedule has a coplanar partner or a constraint
  crossing.
- Almost every split is one polyline: it enters the source triangle on one
  edge, runs through k-2 interior points and leaves on another edge.
- Lawson flips are mostly 0 (21-34% of the splits) or 1 (47-57%). In a
  one-chord split, the only edge that can flip is the diagonal of the quad
  that the fast path fans.

By count, the class "one chain of 4 or fewer points" (87.0-92.2%) passes
the 85% gate at every scale.

### Time: the counted class is not where the time goes

Each split's setup, triangulation and Lawson timers are summed per class.
The table gives each class's share of the split CPU time. The timers were
taken on the loaded host, so only the shares are meaningful.

| Case | Fast one-chord | Chain of 3 | Chain of 4 | Chain of 5-8 | 9 or more points | Of all: setup / triangulation / Lawson |
|---|---|---|---|---|---|---|
| Small x1 | 47% | 6% | 1% | 4% | 43% | 43 / 32 / 26% |
| Medium x1 | 17% | 24% | 36% | 17% | 5% | 45 / 35 / 20% |
| Huge x1 | 25% | 35% | 12% | 20% | 8% | 27 / 41 / 32% |
| Giant x1 | 31% | 17% | 4% | 13% | 35% | 27 / 44 / 29% |
| Small x10 | 28% | 7% | 1% | 4% | 60% | 20 / 43 / 36% |
| Medium x10 | 22% | 33% | 19% | 20% | 7% | 28 / 46 / 26% |
| Huge x10 | 27% | 28% | 12% | 23% | 11% | 30 / 44 / 26% |
| Giant x10 | 35% | 16% | 4% | 10% | 35% | 31 / 43 / 26% |

- **The fast one-chord path** is 45-82% of the splits but 17-47% of the
  time. It has no predicates on the CPU already: its triangulation costs
  about 0.6 us per split. What it does cost is the shared setup (key
  normalization, sort and dedup of the extras, the constraint list) and the
  Lawson pass. The Lawson pass compares f64 minimum-angle cosines
  (`sqrt`, divisions) on the f64 approximations `x.value / w.value` of the
  implicit points.
- **Long chains (9 or more points)** are 1-5% of the splits but 35-60% of
  the time at Small and Giant (50-120 us each). The general insertion
  triangulation runs exact `orient2d` on the implicit points, and the
  Lawson scan restarts after every flip.

### Decision: no GPU split this wave

The count gate passes, but the port would not pay:

1. **Upper bound of the gain.**
   - On a quiet host, the split is about 3-4 ms of wall time at Giant x1.
     gpu-only is about 10.3 ms and cpu-only 16.5 ms (Sections 12 and 15).
   - The chain class of 4 or fewer points is about 52-55% of the split CPU
     at Giant (x1 and x10). Moving all of it to the GPU at zero cost would
     save about 1.6-2.1 ms of wall time. That lifts gpu-only vs cpu-only
     from about 1.6x to at most about 2.0x.
   - Removing the whole split would reach only about 2.4x. The 5x goal
     against cpu-only stays out of reach through the split alone.
     Trueform is not the blocker: gpu-only is already 4.5x faster than
     Trueform at Giant x1 on the loaded host (Section 15, "Trueform /
     after" = Trueform median / gpu-only median) and 6.9x faster on a
     quiet host (Section 12).
2. **A GPU split adds a round trip.** The contacts are built on the host
   (Section 13: the GPU narrow phase does not pay). The fragments must
   return to the host for classification and assembly. So a GPU split
   adds an upload, a dispatch and a readback (0.3-1 ms on this Gen1 link)
   in the middle of the host pipeline. For the fast class, the per-split
   GPU work would be one quad-diagonal decision. The host already makes it
   in about 1.2 us per split, spread over 16 threads.
3. **Bit-identity needs f64 on the GPU.**
   - The Lawson choice (`after >= before - 1e-12` on f64 cosines of f64
     approximate coordinates) decides which triangles come out. So the
     GPU would have to reproduce it bit for bit.
   - WGSL has no f64. A certified f32 interval screen of that comparison,
     with a host fallback for uncertain flips, is possible. It needs a
     rigorous bound through the quotient, three `sqrt` and a division per
     corner.
   - The longer chains need exact `orient2d` on LPI points, built from
     f64 world coordinates. On the GPU that means expansion arithmetic
     over emulated f64, with Dekker splits and XOR-opaque intermediates.
   - That is the multi-wave port the plan named. It has the small gain
     bounded in point 1.

### Tried and not kept / not attempted

- **GPU exact small-CDT kernel for the 4-or-fewer-point chain class.** Not
  built. The reasons are above: the bounded gain is about 2 ms of wall at
  Giant x1, it adds a round trip, and it needs an f64 Lawson metric.
- **GPU decision-only offload of the fast-path quad diagonal.** Rejected
  on paper. Its work (about 1.2 us per split on the CPU) is far below one
  round trip.
- No change was timed, so no GPU lock was taken.

### What remains

- **The host split's real cost is in two places.**
  - **The long-chain tail.** A Lawson pass that resumes after a flip
    instead of restarting the scan would keep the same flip order (only
    the pairs that touch the two flipped triangles change). The general
    insertion path would need fewer exact `orient2d` calls.
  - **The setup that every split pays** (20-45% of the split CPU).
  - Both are host steps that every lane shares. They shorten all lanes,
    but they do not move the gpu-only/cpu-only ratio (Section 15).
- **The ratio moves only with a GPU-resident pipeline**: contacts, split
  and classification all on the GPU, with the f64 issues above. That is
  still the several-day project from Sections 13 and 15.
- **A quiet-host x10 matrix**, including Giant x10, is still missing
  (Section 15).

## 17. Smaller contact records: exact, measured, not kept (2026-11-08, wave 10, branch `gpu-w10/exactbool`)

Section 15 ("What remains") named one host step that was still open:
shrink the 864-byte pair contact records, so that the pair workers write
fewer bytes and the vertex table and the split read fewer cache lines.
This wave built that change, checked that the output is unchanged, and
timed it against the base in two GPU lock holds. It gives no measurable
gain, so it was reverted. **No library code changed on this branch.** The
patch is kept with the raw data in
`benchmarks/results/2026-11-08-windows-exactbool/`.

This wave also corrected Section 16. Section 16 first said that Trueform
was 4.5x faster than gpu-only at Giant x1. That was backwards: the Section
15 column "Trueform / after" is Trueform's median divided by Crater's, so
gpu-only was 4.5x *faster than* Trueform on that loaded host (6.9x on a
quiet host, Section 12). Section 16 now says so.

### The change (tried)

Base: `origin/facenormals-group-tmp` 9bd7a8b0. Patch:
`tried-smaller-contact-records.patch`.

- **Point definitions.** The three-plane variant `PointDef::Tpi` (nine
  points, 216 bytes) set the size of every definition, although contact
  records never hold one: it occurs only for constraint crossings when an
  operand intersects itself. The patch boxes it. A definition shrinks from
  224 to 128 bytes, and a cached `Point` from 288 to 192 bytes.
  `PointDef` and `Point` lose `Copy`, so the seven places that copied one
  now clone it. A clone allocates only for the boxed variant.
- **Constraint supports by index.** Each contact constraint stored its
  support's world points (the other operand's triangle, 72 bytes, or a
  coplanar edge). The patch stores only the face or the sorted edge
  (`SupportRef`), and the split looks the points up again through
  `world_vertex`. That is the function `world_tri` used for the contact,
  so the points are the same bits. A constraint shrinks from 88 to 16
  bytes.
- **Result.** A `PairRecord` shrinks from 864 to 528 bytes (39% smaller;
  528 measured with `size_of` by a test in the patch, 864 as in Section
  15). At about 5,000 contacts per Giant x1 call, the pair workers write
  about 2.6 MB instead of 4.3 MB.

### Exactness

- **Per-pose hashes, cpu-only lane.** With `CRATER_SCREEN_HASH=1`,
  the base build (9bd7a8b0) and the patched build gave identical hashes
  for Small, Medium, Huge and Giant, at x1 (13 outputs) and x10 (50
  outputs), with `materialize_mismatches` = 0
  (`hash/hash-compare-cpu-only.txt`). The base build's hashes are also
  identical to the stored wave-8 base hashes (a84dcc24) on all 8 cells,
  and those stored hashes are equal across all three lanes.
- **GPU lanes.** The patched build's gpu-cpu and gpu-only hashes were not
  run: the change failed the timing gate first and is not on the branch.
  The patched build did pass `gpu_boolean` natively and with
  `CRATER_GPU_LIMITS=webgpu-default` (30 passed each), including
  `reused_moving_cutter_gpu_lanes_equal_fresh_cpu_calls_bit_for_bit`.
- **Gates of the patched build** (logs in `gates/`):
  - `exact_surface_boolean`, `surface_boolean`, `cpu_boolean`,
    `boolean_chain` and `arranged_boolean_chain`;
  - the CPU lib tests (574 passed, including the new size test);
  - `cargo check` for wasm32 of `boolcompute` (with `gpu`) and of
    `crater-wasm`.
  - No shader was touched, so no `*_dx12` test applies.

### Timing

**Phase laps, cpu-only (no GPU lock).** `CRATER_SURFACE_TRACE=1`,
base and patched builds interleaved. The values are medians over every
call, in ms. The load was 88-94% at the start of each run
(`prof/phase-laps.txt`).

| Run | Calls per build | Pairs base -> patched | Table base -> patched | Split wall base -> patched | Split CPU base -> patched |
|---|---|---|---|---|---|
| Giant x1, 3 rounds of 12 | 48 | 1.25 -> 1.34 | 0.68 -> 0.77 | 6.61 -> 6.81 | 43.5 -> 38.8 |
| Giant x1, 4 rounds of 16 | 80 | 0.68 -> 0.70 | 0.53 -> 0.54 | 3.62 -> 3.72 | 34.8 -> 33.7 |
| Huge x1, 3 rounds of 16 | 57 | 0.47 -> 0.46 | 0.34 -> 0.36 | 1.73 -> 1.81 | 17.0 -> 16.3 |

- The pair and table laps, the steps the change aims at, do not fall.
  Since Section 15 these steps have no serial copies, and together they
  take 1.2-2.1 ms at Giant x1. The bytes the workers write are not what
  limits them.
- The split's summed CPU is 3-11% lower in all three runs, probably
  because the split copies smaller definitions (`defs`, Section 15's
  probe). But the split's wall time is 2-5% higher in all three runs, and
  the wall time is what a call waits for. So there is no gain.

**End to end, two GPU lock holds** (22:11:34-22:12:36Z, load 94% at the
start; 22:15:55-22:17:30Z, load 100%). Base and patched builds ran
interleaved, alternating which went first: 2 rounds in hold 1 and 3 in
hold 2, with 30 timed calls per round at Giant x1 and 40 at Huge x1. The
table pools the five rounds: each value is the mean of the per-round
values, in ms. With 30-40 calls per round, p99 is close to the round
maximum.

- "cpu-only after / lane after" is the lane's speed against the patched
  cpu-only lane.
- The competitor columns divide the 2026-11-07 boolbench median on the
  same poses (Section 10) by the patched median. A value above 1 means
  Crater is faster.

| Case | Lane | Rounds | Before one-hit | Before median | Before p95 | Before p99 | After one-hit | After median | After p95 | After p99 | After / before | Rounds faster | cpu-only after / lane after | Trueform / after | MeshLib / after |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| huge x1 | cpu-only | 5 | 10.63 | 7.173 | 10.56 | 12.58 | 9.767 | 6.984 | 10.14 | 11.02 | 0.97 | 4 of 5 | 1.00 | 3.9 | 6.9 |
| huge x1 | gpu-cpu | 5 | 9.86 | 8.062 | 9.797 | 10.96 | 9.907 | 8.423 | 16.46 | 24 | 1.04 | 2 of 5 | 0.83 | 3.3 | 5.7 |
| huge x1 | gpu-only | 5 | 8.364 | 6.732 | 9.601 | 13.63 | 9.151 | 7.971 | 25.44 | 32.15 | 1.18 | 2 of 5 | 0.88 | 3.5 | 6.0 |
| giant x1 | cpu-only | 5 | 28.93 | 23.01 | 59.77 | 70.99 | 33.97 | 22.41 | 42.28 | 71.07 | 0.97 | 3 of 5 | 1.00 | 3.1 | 9.1 |
| giant x1 | gpu-cpu | 5 | 30.78 | 20.79 | 28.57 | 68.41 | 35.16 | 20.96 | 35.88 | 70.59 | 1.01 | 2 of 5 | 1.07 | 3.4 | 9.7 |
| giant x1 | gpu-only | 5 | 25.8 | 12.84 | 17.73 | 23.19 | 27.43 | 13.45 | 18.72 | 22.63 | 1.05 | 3 of 5 | 1.67 | 5.2 | 15.1 |

- 16 of 30 round pairs are faster with the patch: a coin flip. The pooled
  medians are 0.97x to 1.18x of the base.
- One bad round pulls up the Huge x1 GPU-lane "after" values (hold 2,
  round 3: gpu-only median 16.5 ms, p99 131 ms). That round is noise on a
  saturated host, not a regression. But nothing points to a gain either.
- Hold 1 alone (`ab-h1-table.md`) looked mildly positive (0.73-1.00);
  hold 2 alone (`ab-h2-table.md`) looked mildly negative (0.97-1.57).
  Pooled, the change is neutral.
- **Decision: reverted.** The keep rule needs a clear same-hold win, and
  the phase laps show why there is none.
- The base's cells in these holds agree with Section 15. At Giant x1,
  gpu-only (12.8 ms) is about 5.5x faster than Trueform (70.4 ms) and
  1.8x faster than cpu-only (23.0 ms). At Huge x1, gpu-only (6.7 ms) is
  about 4.1x faster than Trueform (27.5 ms).
- Only Giant and Huge x1 were timed, because that is where the records are
  largest in number. The change is not on the branch, so the other cells
  of Section 15 and the scorecard stand.

### Tried and not kept / not attempted

- **Smaller contact records** (above): exact, 39% smaller records, neutral
  end to end. Reverted. The patch, with its size test, is
  `tried-smaller-contact-records.patch`.
- **Lazily computed filtered coordinates** (records with keys and
  definitions only, with the `Fe` coordinates computed in the table or the
  split). Not built. It would save another 64 bytes per point, but the
  measurement above shows that record bytes do not limit the pair and
  table steps. The lazy form would also compute each point's filter twice
  (once in `intersect`, once afterwards).
- Not revived: the per-split reference index (Section 14), the edge-twin
  index (Section 15) and the GPU split (Section 16).

### What remains

- The open items of Sections 15 and 16 are unchanged:
  - the split's long-chain tail (a Lawson pass that resumes after a flip);
  - the setup that every split pays;
  - a GPU-resident pipeline for contacts, split and classification, which
    is the only route to 5x against cpu-only;
  - a quiet-host x10 matrix, including Giant x10.
- The record layout is no longer a candidate: what is left of its host
  cost is below what these holds can resolve.

## 18. Exact core: certificate off the critical path, no GPU port (2026-11-09, wave 11, branch `gpu-w11/exactbool`)

The task for this wave: profile the Giant x1 phases, then port the first GPU
piece of the exact core (classification or the certificate) bit-identically,
or push a partial port behind a flag with a design note. The profile showed
that neither piece pays as a GPU kernel on this host. The certificate is not
needed before the gpu-only fence at all. This wave therefore moved it off the
critical path. Three host changes were kept, every output hash is identical,
and the median is lower in every one of the 24 cells.

Base: `origin/facenormals-group-tmp` baca2119. Kept code: a10a8ff8,
ea7c2b53 and 84edf064. Raw data:
`benchmarks/results/2026-11-09-windows-exactbool/` (`hash/`, `ab/`, `prof/`,
`gates/`, `scripts/`, `tried/`).

### Phase budget, Giant x1 (base, `CRATER_SURFACE_TRACE=1`)

cpu-only, one pose, host load 79% (wall ms):

| Phase | ms | Note |
|---|---|---|
| pairs | 0.60 | |
| table | 0.47 | |
| split | 3.16 | 31.5 ms of CPU time across the pool |
| classify | 1.84 | clustered union-find, 2 exact rays |
| assemble | 1.97 | patch emit 0.40, sliver check 0.30, certificate about 1.05; packed selection ("beside") 0.65 in parallel |
| bake (host lanes only) | about 6.0 | append source 4.43, remap 1.61 |

Clustered classification of operand A breaks down as corners 0.67, union
0.50, groups 0.10, labels 0.05, keep 0.28 and fragments 0.21 ms.

### Why no GPU classification or certificate

- **Classification.** Its exact work is two rays. The rest is pointer chasing
  over the split output, which lives on the host. Uploading that output and
  reading the labels back costs 0.3-1 ms on the Gen1 x16 link, which is more
  than the whole 1.84 ms step could save.
- **Certificate.** The certificate is a directed-edge match that stands in
  for the full topology audit. Only the topology report reads it, and that
  report is built when the mesh is materialized, after the gpu-only fence. A
  GPU kernel would still need a readback before the fence. Deferring the
  certificate removes it from the gpu-only clock entirely, which no kernel
  can beat.
- **Next GPU candidate (design note).** With the certificate gone, the
  packed selection ("beside", about 1.1-1.9 ms in gpu-only traces: reuse
  0.31, cluster expansion clone 0.24, pack about 0.84) is the longest host
  step on the gpu-only critical path. It expands the per-cluster keep state
  into the per-face selection that the GPU draw reads. A GPU port needs a
  resident `face_cluster` array, uploaded once per prepared operand like the
  surface adjacency. Then each pose uploads only the cluster keep bits (a few
  kB), and a compute pass writes the selection in place. That removes the
  pack and the upload of the selection. It is not built in this wave.

### Kept changes

1. **Deferred certificate** (a10a8ff8). An exact plan of two closed operands
   whose adjacency the caller shares (`ExactSurfaceRequest::shared_adjacency`)
   stores the certificate's inputs instead of computing it
   (`DeferredCertificate`: transforms, adjacency handles, a `OnceLock`). The
   first materialization that reads it computes it. The gpu-only lane never
   reads it before its fence. The same commit skips the engine's second plan
   attempt for exact plans, which could never succeed where the first had
   failed. The native A/B switch `CRATER_EXACT_DEFER_CERTIFICATE=0`
   restores the eager certificate.
2. **Certificate beside the bake, parallel edge-key sort** (ea7c2b53). The
   host lanes compute the deferred certificate with `rayon::join` beside the
   bake (`SurfacePreviewPlan::materialize_with_certificate`). Clustered
   classification sorts its edge keys with the parallel `sort_distinct`.
   Union-find roots are always the least node, so the order of the unions
   cannot change a label. Union step: 0.50 to 0.24-0.35 ms.
3. **Certified report for sliver patches** (84edf064). The certificate now
   returns the patch's degenerate triangle count k, not just yes or no. A
   certified plan with k > 0 used to fall back to the full audit. It now gets
   the certified report with `degenerate_triangles = k`
   (`Engine::surface_output_report`).

Gpu-only trace, Giant x1, base to v4: assemble 2.57 to 1.68 ms, and patch
plus certificate 2.53 to 0.97 ms.

### Exactness

- `CRATER_SCREEN_HASH=1` per-pose output hashes are identical to the
  base in all 24 cells (Small, Medium, Huge and Giant; x1 and x10; three
  lanes) for v1, v3 and v4. The topology audits are equal (`hash/`).
- With `CRATER_AUDIT_TOPOLOGY_CERTIFICATE=1`, every certified report of
  v4 was compared with a full audit. There were no failures in the screen.
  **Corrected in Section 20:** the review found that the audit-mode run of
  `tests/gpu_boolean.rs` failed (far poses), and that the `k > 0` report
  could miss degenerate source triangles. Section 20 fixes both.
- Reports differ only on sliver poses (Giant x1: 1, Giant x10: 1, Small
  x10: 2, in each lane). There the signed volume now comes from the
  materializer's certified volume instead of the audit's sum. The largest
  relative change is 6.08e-14, inside the existing 1e-12 contract of
  certified reports. The degenerate counts are equal
  (`hash/v4-report-compare.txt`).
- The new test `deferred_certificate_equals_the_eager_certificate` covers
  certified and uncertified plans, plain and clustered.

### Gates (84edf064, `gates/gate-w11b.out`)

- The exact_surface_boolean, surface, cpu and chain tests pass.
- `gpu_boolean` passes natively (30 passed) and with
  `CRATER_GPU_LIMITS=webgpu-default` (30 passed).
- `cargo test --release -p crater-mesh --lib` passes (577 passed).
- The wasm32 checks of `boolcompute` and `crater-wasm` pass.
- No shader changed, so no dx12 run was needed.

### Before / after (base baca2119 vs v4 84edf064)

The two binaries were interleaved inside the same lock holds: h1 at 14:26Z,
h2 at 14:40Z, h3 at 14:47Z, h4 at 14:54Z and h7 at 15:15Z. The 30-second
host load before each hold was 51-69%, because other agents were building.
Of 58 interleaved round pairs (with h6), 56 were faster after.

Times are in ms. "vs cpu-only" is cpu-only's time divided by the lane's
time, both after; above 1 means faster than cpu-only. "Trueform / after"
and "MeshLib / after" are the competitor's median divided by Crater's median;
above 1 means Crater is faster. The competitor medians are the reference
medians used in the earlier sections (the constants in
`scripts/tablesw11.py`); they were not re-run in these holds. x1 cells have 500 samples per binary. x10 cells
have 50-100 samples per binary, so their p99 is effectively the maximum.

| Case | Lane | Samples per binary | Before one-hit | Before median | Before p95 | Before p99 | After one-hit | After median | After p95 | After p99 | After / before (median / p95 / p99) | vs cpu-only after (median / p95 / p99) | Trueform / after (median) | MeshLib / after (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small x1 | cpu-only | 500 | 5.964 | 2.995 | 4.55 | 8.029 | 5.323 | 2.585 | 3.747 | 6.777 | 0.86 / 0.82 / 0.84 | 1.00 / 1.00 / 1.00 | 3.9 | 2.2 |
| small x1 | gpu-cpu | 500 | 7.478 | 4.817 | 6.42 | 10.37 | 6.767 | 4.569 | 6.094 | 9.634 | 0.95 / 0.95 / 0.93 | 0.57 / 0.61 / 0.70 | 2.2 | 1.2 |
| small x1 | gpu-only | 500 | 7.519 | 4.77 | 6.594 | 9.98 | 7.017 | 4.304 | 5.728 | 9.092 | 0.90 / 0.87 / 0.91 | 0.60 / 0.65 / 0.75 | 2.3 | 1.3 |
| medium x1 | cpu-only | 500 | 5.249 | 2.742 | 3.673 | 4.181 | 5.123 | 2.371 | 3.325 | 3.652 | 0.86 / 0.91 / 0.87 | 1.00 / 1.00 / 1.00 | 6.5 | 4.1 |
| medium x1 | gpu-cpu | 500 | 5.439 | 3.074 | 3.716 | 4.251 | 5.665 | 2.709 | 3.381 | 3.861 | 0.88 / 0.91 / 0.91 | 0.88 / 0.98 / 0.95 | 5.7 | 3.6 |
| medium x1 | gpu-only | 500 | 5.755 | 2.973 | 4.199 | 10.72 | 4.871 | 2.402 | 3.062 | 3.503 | 0.81 / 0.73 / 0.33 | 0.99 / 1.09 / 1.04 | 6.4 | 4.0 |
| huge x1 | cpu-only | 500 | 10.64 | 6.684 | 10.94 | 16.87 | 9.047 | 5.761 | 8.463 | 10.44 | 0.86 / 0.77 / 0.62 | 1.00 / 1.00 / 1.00 | 4.8 | 8.3 |
| huge x1 | gpu-cpu | 500 | 8.086 | 6.87 | 9.074 | 15.45 | 8.972 | 5.999 | 8.263 | 10.65 | 0.87 / 0.91 / 0.69 | 0.96 / 1.02 / 0.98 | 4.6 | 8.0 |
| huge x1 | gpu-only | 500 | 7.446 | 5.221 | 6.342 | 8.116 | 7.152 | 4.366 | 5.923 | 8.316 | 0.84 / 0.93 / 1.02 | 1.32 / 1.43 / 1.26 | 6.3 | 11.0 |
| giant x1 | cpu-only | 500 | 27.73 | 18.62 | 55.21 | 66.65 | 24.96 | 17.81 | 30.09 | 43.3 | 0.96 / 0.55 / 0.65 | 1.00 / 1.00 / 1.00 | 4.0 | 11.4 |
| giant x1 | gpu-cpu | 500 | 27.2 | 20.09 | 57.77 | 70.43 | 26.87 | 17.48 | 21.83 | 29.14 | 0.87 / 0.38 / 0.41 | 1.02 / 1.38 / 1.49 | 4.0 | 11.6 |
| giant x1 | gpu-only | 500 | 43.16 | 13.2 | 23.81 | 35.55 | 23.97 | 11.3 | 16.29 | 20.08 | 0.86 / 0.68 / 0.56 | 1.58 / 1.85 / 2.16 | 6.2 | 18.0 |
| small x10 | cpu-only | 100 | 45.59 | 32.03 | 54.6 | 66.46 | 36.56 | 28.96 | 42.17 | 53.13 | 0.90 / 0.77 / 0.80 | 1.00 / 1.00 / 1.00 | 3.8 | 2.0 |
| small x10 | gpu-cpu | 100 | 60.71 | 50.81 | 74.99 | 82.44 | 61.74 | 47.8 | 66.21 | 75.48 | 0.94 / 0.88 / 0.92 | 0.61 / 0.64 / 0.70 | 2.3 | 1.2 |
| small x10 | gpu-only | 100 | 68.61 | 52.45 | 73.87 | 78.52 | 63.8 | 49.12 | 77.64 | 113 | 0.94 / 1.05 / 1.44 | 0.59 / 0.54 / 0.47 | 2.2 | 1.2 |
| medium x10 | cpu-only | 50 | 46.42 | 30.19 | 33.78 | 36.92 | 32.03 | 26.29 | 41.6 | 49.49 | 0.87 / 1.23 / 1.34 | 1.00 / 1.00 / 1.00 | 7.8 | 2.9 |
| medium x10 | gpu-cpu | 50 | 40.71 | 35.44 | 47.96 | 58.49 | 39.65 | 29.08 | 34.8 | 36.38 | 0.82 / 0.73 / 0.62 | 0.90 / 1.20 / 1.36 | 7.0 | 2.6 |
| medium x10 | gpu-only | 50 | 35.44 | 29.1 | 33.37 | 42.17 | 31.05 | 24.57 | 27.61 | 28.73 | 0.84 / 0.83 / 0.68 | 1.07 / 1.51 / 1.72 | 8.3 | 3.1 |
| huge x10 | cpu-only | 50 | 79.6 | 80.22 | 94.17 | 104.3 | 73.2 | 68.94 | 93.76 | 102 | 0.86 / 1.00 / 0.98 | 1.00 / 1.00 / 1.00 | 3.9 | 6.4 |
| huge x10 | gpu-cpu | 50 | 81.12 | 73.78 | 98.54 | 103.5 | 72.6 | 61.01 | 79.61 | 82.53 | 0.83 / 0.81 / 0.80 | 1.13 / 1.18 / 1.24 | 4.4 | 7.2 |
| huge x10 | gpu-only | 50 | 58.11 | 55.43 | 62.34 | 63.87 | 48.44 | 45.57 | 55.82 | 57.03 | 0.82 / 0.90 / 0.89 | 1.51 / 1.68 / 1.79 | 5.8 | 9.7 |
| giant x10 | cpu-only | 60 | 252.4 | 221.2 | 342 | 344.8 | 182.2 | 172.3 | 218.1 | 236.8 | 0.78 / 0.64 / 0.69 | 1.00 / 1.00 / 1.00 | 5.4 | 10.0 |
| giant x10 | gpu-cpu | 60 | 218 | 219.6 | 280.9 | 356.1 | 173.6 | 176.7 | 249 | 256.7 | 0.80 / 0.89 / 0.72 | 0.97 / 0.88 / 0.92 | 5.3 | 9.8 |
| giant x10 | gpu-only | 60 | 124.6 | 149.3 | 191.1 | 206 | 116.7 | 105.1 | 148.6 | 153.3 | 0.70 / 0.78 / 0.74 | 1.64 / 1.47 / 1.54 | 8.8 | 16.5 |

Notes:

- Small x10 gpu-only has a p95 ratio of 1.05 and a p99 ratio of 1.44. Both
  come from one h3 round that ran during a load spike; both h7 rounds were
  faster after. With 100 samples, that p99 is the maximum.
- Medium x10 cpu-only has a p95 ratio of 1.23 on 50 samples. It is noise;
  the median is 0.87.
- In hold 6 (15:08Z), the gpu-only medians confirm the result: Giant x1
  11.54 and 10.75 ms before, 8.97 and 9.05 ms after; Huge x1 5.28 and 5.33
  ms before, 4.74 and 4.34 ms after (`ab/table-h6-base-v4.md`).
- The goal of 5x against cpu-only is still not reached. gpu-only beats
  cpu-only by 1.3-1.6x at Huge and Giant. At Small and Medium, both GPU lanes
  run at 0.57-1.07x of cpu-only.

Per change, from hold A (13:55Z, Giant x1, 500 samples, after / before
medians):

| Step | cpu-only | gpu-cpu | gpu-only |
|---|---|---|---|
| base to v1 (deferred certificate) | 0.98 | 1.01 | 0.89 (p95 0.69) |
| v1 to v3 (beside the bake, parallel sort) | 0.94 | 0.90 | 0.95 |

From v1 to v3, all six rounds were faster.

### Tried and not kept

- **Parallel classification loops** (v2: parallel read-only `find` in the
  keep loop, and parallel edge collection). Slower: keep 0.28 to 1.34 ms,
  corners 0.67 to 1.09 ms. Only the parallel sort was kept.
  `tried/tried-parallel-classification-loops.patch`.
- **Vectorized selection pack** (v5). The phase laps improved clearly (pack
  0.93 to 0.66 ms, assemble lap 1.47 to 1.19 ms in hold 5), but end to end
  it was neutral: only 2 of 4 rounds were faster in hold 6
  (`ab/table-h6-v4-v5-pack.md`). Reverted under the keep rule.
  `tried/tried-vectorized-selection-pack.patch`.
- **GPU certificate and GPU classification.** Not built, for the reasons
  above.
- Not revived: the per-split reference index (Section 14), the edge-twin
  index (Section 15), the GPU split (Section 16) and the smaller contact
  records (Section 17).

### What remains

- **GPU packed selection** from a resident `face_cluster` array (design note
  above). It is now the longest host step before the gpu-only fence.
- The split (3.2 ms wall, 31.5 ms of CPU time) is still the largest exact
  phase. Its open items from Sections 15 and 16 are unchanged.
- The host lanes' bake (append source 4.4 ms, remap 1.6 ms at Giant x1) is
  now larger than the whole exact core after the split.
- A quiet-host re-measure of this table. Every hold ran at 51-69% host load.

## 19. The site hero's GPU lane: plan on one worker, draw on another (2026-11-09, wave 11, branch `gpu-w11/hero`)

The moon on the site (`site/src/hero/`, site branch
`crater/site-hero-w11`) carves the body with this exact Boolean while the
pointer moves, in any of the three lanes. Before this wave, its GPU lane
was the slowest of the three in the readout, and it drew at 83-87 fps on
this PC while the other lanes ran uncapped. The two causes were:

- the lanes stopped their clocks at different points;
- the worker that draws the GPU lane also ran the whole exact plan, so it
  could not draw while a Boolean ran.

Library commits b51e304c and fe75efe5 add a packed plan and a GPU
assembly that reads it; 702e0dbe fixes a race between overlapping calls
that review found and makes the payload check its operands' poses (see
"Review fixes" below). No shader changed. The site commits are on
`crater/site-hero-w11` and are not merged into `crater/site`.

### One clock in every lane

The readout's Boolean ms is now the same span in every lane:

- **Start:** the moment the page samples the cut pose (the pointer at
  that frame).
- **Stop:** the first animation-frame callback after the frame that drew
  the result. That frame's callback runs only once the drawn frame has
  been handed to the compositor.

Both ends are absolute times (`performance.timeOrigin + now`), so a time
stamped in the worker and a time stamped on the page can be compared. The
stamps are taken in different places:

- **CPU and GPU → CPU lanes:** the page stamps the result.
- **GPU lane:** the drawing worker stamps it and posts `{shown, sampled}`.

A result that a newer one replaces before any frame drew it never reached
the screen, so it is not counted. Every lane waits for the page's next
frame before it samples a cut, so a cut always starts at a frame boundary.
The comment block at the top of `hero.worker.ts` and the readout tooltip
in `site/index.html` give this definition. The pure work time (`workMs`,
the Boolean call alone) is kept in the trace and steers the level
adaptation, but the readout does not show it. The old figures are not
comparable with the new ones: before this wave, the CPU lanes stopped at
the end of the call, and the GPU lane stopped when the GPU queue finished.

### Plan on a helper worker, assemble on the GPU

- **`SurfacePreviewPayload`** (`surface.rs`) holds the exact plan for one
  call, packed into u32 words:
  - a header (magic `CRPP`, version 2, 54 words): counts and flags, then
    both meshes' content fingerprints and both transforms, bit for bit;
  - the selection bitset;
  - the kept prefix;
  - the patch vertices and triangles;
  - their provenance.

  `decode(a, b)` checks the payload against the two operands before
  anything uses it: fingerprints and transforms, counts, prefix, stray
  bits, index ranges and provenance ranges. A payload made for another
  body, for a moved tool (even one with the same counts) or under another
  transform is refused.
- **`Engine::surface_preview_payload_instances`** (`engine.rs`) runs the
  same CPU Surface solve as the CPU lane. It keeps the same motion key,
  reuses the candidate envelope and the classification, and encodes the
  plan into a payload. The whole-mesh fallback is encoded as a patch.
- **`GpuEngine::prepare_surface_preview_from_payload`** (`gpu.rs`) has
  the GPU assemble that plan into resident render buffers. It runs the
  existing assembly through a new `SurfaceAssemblySource`.
  - A `PayloadAssemblyScene` keeps the body's geometry on the device
    across calls.
  - Only the tool's rows are rewritten, and only when the tool's
    fingerprint changes. The scene's lock is held until the assembly that
    reads those rows is submitted, so calls that overlap on one engine
    (other threads) each assemble from their own tool.
  - The bindings are sized to the rows in use, because the shader reads
    `arrayLength`.
- **Site** (wasm `SiteCraters.plan` and `carveResidentPlan`):
  - The drawing worker (`hero.worker.ts`) starts a helper worker
    (`plan.worker.ts`) and sends it the same body.
  - For each cut, the helper runs the CPU plan and hands back the payload
    (a transferred buffer).
  - The drawer then only calls `carveResidentPlan`, which takes about
    0.4 ms of its time.

  While the page's loop runs, the drawer draws on every one of its own
  animation frames, with the scene time extrapolated.

### Exactness

- **New test.** `gpu_boolean::surface_payload_preview_equals_the_cpu_result_bit_for_bit`
  compares the GPU's resident result, read back and canonicalized, and
  its bake bits against a fresh CPU Boolean. It covers:
  - a moving tool and a re-made tool;
  - a shape change and a rotated tool;
  - a body change;
  - a miss and an empty result;
  - payloads that must be refused: one made for another body, one drawn
    with a moved tool of the same counts, and one drawn with the tool or
    the body under another transform.

  `gpu_boolean::overlapping_surface_payload_draws_each_equal_their_cpu_result`
  has two threads share one engine, each drawing its own tool from its own
  plan 300 times; every draw is read back and compared with that tool's
  CPU result. Both tests pass natively and with `CRATER_GPU_LIMITS=webgpu-default`.
- **Per-pose hashes.** `CRATER_SCREEN_HASH=1`,
  `boolean-three-lane-screen`, gpu-only lane audited and materialized on
  every call. The base screen is baca2119 and the new screen is
  fe75efe5. The hashes are equal in all 15 lane cells:
  - lanes cpu-only, gpu-cpu and gpu-only;
  - cells Small x1 Difference, Union and Intersection, Medium x1
    Difference and Medium x10 Difference (13 or 50 outputs each).

  The three lanes also hash the same as each other. `materialize_mismatches`
  is 0. The one invalid output at Small x1 Intersection is present in base
  and new alike (`hash/compare.txt`). Hold: 14:39:20-14:39:59Z.
- **Gates:**
  - `gpu_boolean` and `boolean_chain`, native and webgpu-default (31 + 4
    passed each);
  - `exact_surface_boolean`, `surface_boolean`, `cpu_boolean` and
    `arranged_boolean_chain`;
  - `cargo test -p crater-mesh --lib` (576 passed);
  - wasm32 checks of `boolcompute` (gpu) and `crater-wasm`.

  The logs are `gates.log` and `gates2.log`.
- **Look.** Before and after screenshots of the GPU and GPU → CPU lanes
  look the same: the cut under the pointer, the grown core and the limb
  silhouette, with the same triangle count (79,536). They are in
  `C:/BoolComputeTrueformRunners/scratch-w11-hero/shots/` and are not
  committed (19 MB).

### Measurements

Both builds are production `vite build`s, served by `vite preview`, with
the same page and the wasm built from each branch. "Base" is `crater/site`
f7971f58 with the wasm built from that commit. Boolean ms is the clock above, pooled
over runs, 5 s per lane per run.

**MacBook (M1 Max, 120 Hz panel), headless Chrome at its 60 Hz vsync, DPR
2, 1512×900**, through an SSH reverse tunnel to this PC
(`scripts/qa-hero-perf-mac.mjs`). Base is 3 runs and new is 5 runs; the
load averages were 4-16.

| Lane | Boolean p50 ms | p95 ms | p99 ms | work p50 ms | plan p50 ms | shown fps | n |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPU | **33.6** | **50.0** | 51.5 | 14.1 | 13.6 | 60.0 | 1154 |
| GPU → CPU | 49.5 | 54.0 | 66.4 | 16.2 | - | 60.0 | 1136 |
| CPU | 49.3 | 54.0 | 66.2 | 13.6 | - | 60.0 | 1150 |

Per run (p50 / p95 ms, GPU against GPU → CPU):

| Run | GPU | GPU → CPU |
|---|---|---|
| m7 | 33.2 / 46.7 | 49.6 / 51.0 |
| m7b | 49.7 / 50.9 | 49.6 / 66.4 |
| m8 | 45.5 / 49.6 | 45.4 / 54.0 |
| m9 | 33.7 / 46.9 | 45.5 / 54.0 |
| m9b | 33.4 / 49.3 | 49.6 / 51.9 |

The GPU lane lands in two frames when the plan fits in one frame. The plan
takes 13-17 ms on the loaded M1, so it is close to the limit, and some
runs land mostly in three frames (m7b, m8). In those runs, the GPU lane's
p50 ties GPU → CPU and its p95 still beats it.

Base (old clocks, not comparable): GPU lane 21.1 / 24.4 ms. It drew at
58.8 fps, and 52% of its frame intervals were longer than 16.8 ms. The
new GPU lane shows 60.0 fps, and 1 of its 2,372 frame intervals is over
25 ms.

**This PC (Ryzen 7950X, RTX 4090 on a PCIe Gen1 x16 link) at its display
rate.** This PC's display refreshes at 32 Hz: requestAnimationFrame runs
every 31.3 ms headless, headed, and with every anti-throttle flag (review
probe, 2026-11-09). These are the only PC runs at the display rate, so they
are the PC's real figures. Every lane holds 32 fps, and every lane's
Boolean ms sits on whole frames of the clock: two frames (62 ms) is the
floor, because a cut is taken at a frame boundary, drawn in the next frame
and stamped at the frame after that. The table is the re-measure after the
review fixes (702e0dbe, site 93abfe6a), two holds pooled (`fix/ev/p1`,
`fix/ev/p2`, 10 s + 15 s per lane, CPU load 56-76% from other agents):

| Run | Lane | n | one-hit | Boolean p50 ms | p95 ms | p99 ms | mean ms | work p50 ms | shown fps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| headless, 32 Hz | GPU | 712 | 61.4 | **62.0** | **62.5** | **63.0** | **62.0** | 14.0 | 31.9 |
| | GPU → CPU | 529 | 62.4 | 62.3 | 93.5 | 93.9 | 72.9 | 23.9 | 32.0 |
| | CPU | 639 | 93.2 | 62.1 | 93.1 | 93.7 | 64.6 | 17.5 | 32.0 |
| headed, 32 Hz | GPU | 599 | 46.7 | **61.9** | **62.6** | **77.6** | **58.0** | 12.3 | 32.0 |
| | GPU → CPU | 546 | 93.2 | 62.1 | 93.4 | 93.8 | 69.2 | 22.4 | 32.0 |
| | CPU | 607 | 62.0 | 62.0 | 62.7 | 92.9 | 62.5 | 15.2 | 32.0 |

At 32 Hz the p50 of all three lanes is the two-frame floor, so the GPU
lane leads GPU → CPU there by only 0.2-0.3 ms. It wins clearly at p95
(62.5 against 93.5 ms: GPU → CPU lands in three frames on more than 5% of
calls) and on the mean. The review's pre-fix runs at 32 Hz (ba82271a, n
115-135 per lane, so p99 is not given) read the same: GPU 61.8 / 62.4 ms
against GPU → CPU 61.9 / 93.2 headless, and 61.8 / 76.9 against 62.0 / 93.3
headed.

**This PC with Chrome uncapped** (`--disable-gpu-vsync
--disable-frame-rate-limit`, 120 Hz pacing target). These runs show that
the GPU lane's drawer keeps up far above any display rate (511 fps, every
interval under 12.5 ms), but they are not the lanes' real latency:

| Run | Lane | n | Boolean p50 ms | p95 ms | max ms | work p50 ms | shown fps |
|---|---|---:|---:|---:|---:|---:|---:|
| headless, uncapped, fixed | GPU | 149 | **16.4** | **20.4** | 28.1 | 15.5 | 511 |
| | GPU → CPU | 7 | 671 | 680 | 680 | 660 | 1152 |
| | CPU | 57 | 94.4 | 128 | 166 | 18.1 | 1129 |

In uncapped mode the page's loop draws at about 1,150 fps and starves the
other lanes' Boolean calls. The GPU → CPU lane's 640-700 ms (its work time
included) comes from that, not from the Gen1 link: at the display rate
the same lane does about 21-24 ms of work per call, and its download
takes about 1 ms. The base f7971f58 shows the same ~657 ms in uncapped
mode. The CPU lane's 80-94 ms uncapped is the same effect: its results
wait behind the page's loop, where at 32 Hz the lane reads 62 ms. The
first version of this section blamed the Gen1 download for the 660 ms and
set the 32 Hz runs aside as a throttled window; both statements were
wrong, and review caught them.

The GPU lane now draws at 490-562 fps uncapped, where the base drew at
83-87 fps, and at the display rate on both machines (60 Hz on the Mac,
32 Hz on this PC) with no more late frames than the other lanes.

### Review fixes and re-measure (2026-11-09, wave 11, later the same day)

Review held the merge on two points; both are fixed, and the lanes were
measured again after the fix.

- **Race between overlapping payload draws (library, 702e0dbe).** In the
  first version, `prepare_surface_preview_from_payload` wrote the tool's
  rows into the engine's one `PayloadAssemblyScene` under its lock, then
  dropped the lock before the assembly that reads those rows was
  submitted. A second call on another thread could write its own tool in
  between, and the first call then drew the other call's tool, with no
  error. Review reproduced this natively: 19-33 of 600 overlapping draws
  differed from the CPU result. The lock is now held until the assembly
  is submitted. A later call's write is then queued after that submit,
  so each assembly reads its own tool.
  - New test `overlapping_surface_payload_draws_each_equal_their_cpu_result`:
    two threads, 300 draws each, every draw read back and compared bit for
    bit with that tool's CPU result.
  - With the old lock scope restored, the test fails (5 and 3 of 400 in
    two runs at 200 draws per thread). With the fix it passes, natively and
    with `CRATER_GPU_LIMITS=webgpu-default`.
  - The site hero was never affected: it has one drawing worker that calls
    in order.
- **Payload check (library, 702e0dbe; review's non-blocking note).** The
  payload (version 2) now carries both meshes' content fingerprints and
  both transforms, bit for bit, and `decode` refuses any mismatch. Before
  this, a plan made for one tool pose was accepted for a moved tool with
  the same counts. The payload test now also checks that these are refused:
  - a moved tool with the same counts;
  - the tool under another transform;
  - the body under another transform.
- **The PC paragraph of the measurements** above is rewritten. It now
  reports the 32 Hz display-rate runs, and it explains that the uncapped
  GPU → CPU figure is an artifact of uncapped mode.
- **Trace attribution (site, 93abfe6a; review's non-blocking notes).**
  Each resident "shown" stamp now carries its own result's work, block
  and plan times; before, the trace labelled it with the latest result's
  times. A worker without animation frames, where the stamp could only be
  taken at the GPU fence, now has the page stamp the result at its next
  animation frame (and never earlier than the fence). That is the same
  stop as the other lanes. Chrome has worker animation frames, so none of
  the runs here used this path.

**Exactness after the fix, in the browser** (Chrome WebGPU on D3D12, RTX
4090; the review's lane script extended with a moved-tool check, `fix/ev/p3`):
- 24 of 24 cuts at level 6 (81,920 body triangles) and 8 of 8 at level 5
  give the same canonical set hash and triangle count in all four paths:
  CPU, GPU → CPU, GPU resident, and a payload planned by a separate
  CPU-only instance and drawn by the GPU one. Every 4-cut group drifts the
  same tool, so the planner's motion reuse is exercised.
- In all 32 cuts, the plan drawn with that tool moved by 0.002 is refused.

The per-pose screen hashes above (`hash/compare.txt`) still hold: the
screen runs `prepare_surface_preview_instances`, which this fix does not
touch.

**Mac re-measure after the fix** (M1 Max, headless Chrome at 60 Hz, DPR 2,
1512×900; runs f1-f3, 16:03-16:06Z, load average 8.8-14.7; the user's own
builds had the load at about 160 shortly before). Before is the first
version's 5 pooled runs; after is the fixed build:

| Lane | Build | n | one-hit | Boolean p50 ms | p95 ms | p99 ms | mean ms | plan p50 ms | shown fps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPU | before | 1154 | 32.9 | 33.6 | 50.0 | 51.5 | - | 13.6 | 60.0 |
| GPU | **after** | 701 | 48.3 | **33.5** | **49.8** | **53.6** | **39.3** | 14.4 | 59.8 |
| GPU → CPU | before | 1136 | 33.3 | 49.5 | 54.0 | 66.4 | - | - | 60.0 |
| GPU → CPU | after | 684 | 47.3 | 49.6 | 52.8 | 66.3 | 49.4 | - | 60.0 |
| CPU | before | 1150 | 49.6 | 49.3 | 54.0 | 66.2 | - | - | 60.0 |
| CPU | after | 700 | 49.6 | 49.4 | 50.0 | 52.9 | 45.4 | - | 60.0 |

Per run (GPU against GPU → CPU, p50 / p95 ms): f1 33.3 / 48.5 against
49.7 / 52.1; f2 33.2 / 49.6 against 49.6 / 50.4; f3 47.3 / 52.8 against
48.0 / 53.7. In f3 the load rose and the plan took 18.2 ms, so most GPU-lane
calls needed three frames. The GPU lane still led GPU → CPU there, but the
CPU lane (45.4 ms) led both at p50.

After the fix, the GPU lane against the other lanes (same statistic on
both sides):
- **Mac:** against GPU → CPU, 1.48x at p50, 1.06x at p95, 1.24x at p99
  and 1.26x on the mean. Against CPU: 1.47x at p50, 1.00x at p95 (49.8
  against 50.0 ms) and 1.16x on the mean. CPU leads at p99 (52.9 against
  53.6 ms).
- **PC at 32 Hz, headless:** against GPU → CPU, 1.00x at p50 (the
  two-frame floor), 1.50x at p95 and 1.18x on the mean.

On this clock the 5x campaign target cannot be reached: every lane's
floor is two display frames. No competitor (Trueform, MeshLib, Manifold)
has a live browser lane to compare with. The library Boolean's
competitor figures are in the earlier sections of this document and in
`GPU_5X_SCORECARD_2026-11-08.md`.

### Tried and not kept

- **Draw the result at once, outside the animation frame.** On the Mac
  this measured GPU 17.2 / 33.2 ms. It was not kept: a stamp taken in the
  next animation frame cannot prove that this out-of-band frame reached
  the screen one frame earlier, and the other lanes draw only inside an
  animation frame.
- **No helper worker** (`?heroPlanner=0`: the drawer runs the plan
  itself, as before). On the Mac this measured GPU 33.8 / 34.7 ms, but
  the lane dropped frames: 59.5 fps, and 0.8% of intervals were over
  25 ms. While the drawer plans, its animation frames run late, which can
  make its stamp look earlier than it is. On this PC, the GPU lane drew at
  89 fps. The helper is kept because the drawer must never block.
- **wasm threads.** `wasm-bindgen-rayon` is not in the offline registry,
  so the helper worker is single-threaded.
- **Stamp every GPU-lane result at the page's next animation frame**
  (review's suggestion, to rule out a stamp up to about 1 ms early). Not
  adopted for the normal path, and not measured. The worker's frame
  callback runs about 0-1.3 ms before the page's at the same vsync. A
  message that reaches the page after the page's callback would be
  stamped a whole frame late, which is a larger error in the other
  direction. It is used only where the worker has no animation frames
  (see above).

### What remains

- **Two frames on every Mac call.** The GPU lane needs the plan, the
  hand-over and the assembly to fit in one 16.7 ms frame. Ways to get
  there:
  - a faster CPU plan;
  - a direct page-to-helper channel, which saves one worker hop;
  - wasm threads once `wasm-bindgen-rayon` is available.
- **Under load the Mac plan needs more than one frame.** In run f3 the
  plan took 18.2 ms, and the GPU lane then landed in three frames like the
  other lanes; the CPU lane led at p50 in that run.
- **A headed 120 Hz run on the Mac** has not been made. The runs above are
  headless at 60 Hz.

Raw results, scripts and pooled tables are in
`benchmarks/results/2026-11-09-windows-hero/`:

- `mac/*.out` (Mac runs);
- `ev/h1`-`ev/h4` (PC holds);
- `hash/`;
- `summary.json` and `aggregate.md`;
- `fix/`: the post-review re-measure. It holds:
  - the PC holds `ev/p1`-`ev/p3` with their load files;
  - the Mac runs `mac/f1`-`f3`;
  - the review's pre-fix 32 Hz and uncapped runs (`review-ev/`);
  - `gates.log`, `aggregate.md` and `summary.json`;
  - the scripts.

## 20. Sliver-certified reports equal the full audit; wave 11 passes the audit gate (2026-11-09, wave 12, branch `gpu-w11/exactbool`)

Wave 11's three steps (Section 18) were measured faster but held at review:
with `CRATER_AUDIT_TOPOLOGY_CERTIFICATE=1`, `tests/gpu_boolean.rs`
`surface_preview_geometry_equals_the_cpu_result_bit_for_bit` failed at "far
sphere pose 0 Union", natively and with `CRATER_GPU_LIMITS=webgpu-default`.
This wave finds the cause, fixes it, keeps all three steps and re-measures
against the new integration base.

Base: `origin/facenormals-group-tmp` 6141a9e9 (merged into the branch as
f5c5bbb7). Kept code: a10a8ff8, ea7c2b53, 84edf064 (wave 11) plus dd57aad2
and 616a813e (this wave). Raw data:
`benchmarks/results/2026-11-09-windows-w12-exactbool/`.

### Root cause

Step 3 (84edf064) gave a certified plan with `k > 0` patch slivers the
certified report `{degenerate_triangles: k, signed_volume: materializer's}`
instead of the full audit it had before. Both fields can differ from the
audit:

1. **Degenerate count.** `k` counts patch triangles only. A kept source
   triangle is tested on the output's own coordinates, which are the
   transformed input rounded to f32. At a far world translation (1e5) such
   a triangle can become a sliver. The reviewer's probe found 10 sliver
   poses where the audit counted more degenerate triangles than `k`
   (for example `k = 50`, audit 102: 52 source slivers).
2. **Signed volume.** The materializer sums its volume as "source total
   (incrementally maintained) + patch terms". The audit sums the same terms
   in triangle order. At far translations the two orders differ by more
   than the 1e-12 relative tolerance of the audit-mode comparison
   (4.355141345360914 against 4.355141345354547 in the failing test). That
   is what failed the gate.

So the certified sliver report itself was wrong in case 1, and not
bit-identical to the report those poses had before 84edf064 in case 2.
Keeping the full audit for those poses would have been correct, but it
gives back the gain.

### Fix (616a813e)

A `Some(k > 0)` report now recomputes the degenerate count and the signed
volume exactly as the full audit does: the same predicate
(`triangle_is_degenerate`) on every triangle, and the volume terms summed in
triangle order (`TopologyReport::analyze_certified_closed_with_degenerates`
and its parallel twin, which computes the terms in parallel and sums them
sequentially, like `analyze_parallel_sorted`). Only the edge matching is
skipped, which the certificate proved (every output edge matched by exactly
one reverse edge; the compact bake references every vertex). The report is
therefore the full audit's report bit for bit, as before 84edf064. In audit
mode a `k > 0` report must now match the audit bitwise (degenerate count and
volume bits), which is stricter than before. `Some(0)` reports are unchanged.

The merge of the base also needed a fix (dd57aad2): the hero's
`SurfacePreviewPayload` (Section 19) read the raw certificate field, which
is `false` for a deferred plan. The encoder now reads
`local_topology_certified` (computing a deferred certificate), and a
`Some(k > 0)` plan is encoded as uncertified, so the payload's user runs the
full audit.

### Exactness

- New test `sliver_certified_report_equals_the_full_audit_bit_for_bit`
  (lib, `surface::exact_surface`): far-translated (3e4, 1e5) sphere poses
  with a 1e-6 non-uniform scale and near-coplanar offsets. Every
  `Some(k > 0)` plan's engine report, sequential recount and parallel
  recount equal `TopologyReport::analyze` field by field, volume bits
  included. The test asserts that it hits sliver plans, plans with source
  slivers (audit count > `k`) and plans whose materializer volume differs
  from the audit's.
- The review's randomized probe, rerun at the head with the check moved to
  the engine's report (`scripts/probe_engine_report.rs.txt`, a scratch copy
  of the lib test module; not committed as a test because of its 57 s):
  720 plans of five operand pairs at world translations 0, 1e3, 3e4 and 1e5.
  All 151 sliver-certified (`k > 0`) reports equal the full audit bit for
  bit. The 21 failures are all `k = 0` plans, the same 21 plans as the
  review's `k = 0` failures. The review's run with the eager certificate
  (`CRATER_EXACT_DEFER_CERTIFICATE=0`) also had 21 failures, all
  `k = 0`, so they predate wave 11 (see "Pre-existing" below)
  (`gates/probe-engine-report.log`).
- `CRATER_SCREEN_HASH=1`: per-pose output hashes, audits, triangle
  counts, invalid-output reports and every reported volume are equal to the
  base 6141a9e9 bit for bit in all 24 cells (`hash/`, `report_compare.txt`).
  Wave 11's v4 changed the reported volume on sliver poses (by up to
  6.08e-14 relative); with this fix those reports are identical to the base
  again.

### Gates (head 616a813e)

Logs in `gates/` (the integration tests ran at 616a813e's code before the
doc commit; no code changed after).

- `exact_surface_boolean` (8 passed), `surface_boolean` (28 passed),
  `cpu_boolean` (7 passed) and `gpu_boolean` (32 passed) pass natively;
  `gpu_boolean` passes with `CRATER_GPU_LIMITS=webgpu-default`
  (32 passed).
- **Audit mode** (`CRATER_AUDIT_TOPOLOGY_CERTIFICATE=1`): `gpu_boolean`
  passes natively (32 passed) and with webgpu-default (32 passed), including
  `surface_preview_geometry_equals_the_cpu_result_bit_for_bit`, the test the
  review failed. `surface_boolean` and `cpu_boolean` pass.
  `exact_surface_boolean` fails `extreme_scales_and_offsets_are_exact`
  exactly as the base 6141a9e9 does (see "Pre-existing" below).
- `cargo test --release -p crater-mesh --lib`: 579 passed.
- `cargo check -p crater-wasm --target wasm32-unknown-unknown` and
  `cargo check --release -p crater-mesh --features gpu --target
  wasm32-unknown-unknown` pass.
- No shader changed, so no dx12 compile test was needed. No index or size
  arithmetic changed.

### Before / after (base 6141a9e9 vs head 616a813e)

The two binaries (`screen-w12base` from an archive of 6141a9e9, `screen-w12v1`
from 616a813e) were interleaved, order rotated per round, inside four lock
holds: h1 19:07Z (Giant x1), h2 19:16Z (Small, Medium, Huge x1), h3 19:31Z
(Small, Medium, Huge x10) and h4 19:52Z (Giant x10), each 1.2-2 minutes. The
30-second host load before the holds was 73, 64, 62 and 51% (other agents
were building; the load gate tried four times and then proceeded, as the
brief allows). x1 cells have 500 samples per binary, so p99 is a real p99.
x10 cells have 50 (Small, Medium, Huge) or 60 (Giant) samples per binary, so
their p99 is effectively the maximum. Of 48 interleaved round pairs, 46 had
a lower median after (the two others: Small x1 gpu-cpu r1 4.66 to 4.73 ms,
Medium x1 cpu-only r1 2.66 to 2.69 ms).

Times are in ms. "vs cpu-only" is cpu-only's time divided by the lane's
time, both after; above 1 means faster than cpu-only. "Trueform / after" and
"MeshLib / after" are the competitor's median divided by Crater's median;
above 1 means Crater is faster. The competitor medians are the reference
medians of Sections 15 and 18 (the constants in `scripts/tablesw12.py`); they
were not re-run in these holds.

| Case | Lane | Samples per binary | Before one-hit | Before median | Before p95 | Before p99 | After one-hit | After median | After p95 | After p99 | After / before (median / p95 / p99) | vs cpu-only after (median / p95 / p99) | Trueform / after (median) | MeshLib / after (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small x1 | cpu-only | 500 | 5.832 | 3.013 | 4.555 | 7.7 | 5.413 | 2.711 | 3.831 | 6.804 | 0.90 / 0.84 / 0.88 | 1.00 / 1.00 / 1.00 | 3.7 | 2.1 |
| small x1 | gpu-cpu | 500 | 7.038 | 4.712 | 6.261 | 8.974 | 6.852 | 4.611 | 5.999 | 8.841 | 0.98 / 0.96 / 0.99 | 0.59 / 0.64 / 0.77 | 2.2 | 1.2 |
| small x1 | gpu-only | 500 | 6.942 | 4.579 | 6.282 | 9.553 | 6.959 | 4.26 | 5.87 | 8.68 | 0.93 / 0.93 / 0.91 | 0.64 / 0.65 / 0.78 | 2.3 | 1.3 |
| medium x1 | cpu-only | 500 | 5.264 | 2.719 | 3.714 | 4.23 | 5.032 | 2.615 | 3.62 | 4.253 | 0.96 / 0.97 / 1.01 | 1.00 / 1.00 / 1.00 | 5.9 | 3.7 |
| medium x1 | gpu-cpu | 500 | 5.785 | 3.253 | 4.03 | 4.697 | 5.127 | 2.859 | 3.724 | 6.424 | 0.88 / 0.92 / 1.37 | 0.91 / 0.97 / 0.66 | 5.4 | 3.4 |
| medium x1 | gpu-only | 500 | 5.315 | 2.864 | 3.383 | 4.006 | 7.042 | 2.341 | 2.792 | 3.253 | 0.82 / 0.83 / 0.81 | 1.12 / 1.30 / 1.31 | 6.6 | 4.1 |
| huge x1 | cpu-only | 500 | 10.46 | 6.771 | 10.26 | 17.27 | 10.69 | 5.424 | 8.36 | 9.603 | 0.80 / 0.81 / 0.56 | 1.00 / 1.00 / 1.00 | 5.1 | 8.8 |
| huge x1 | gpu-cpu | 500 | 7.913 | 6.603 | 8.373 | 15.66 | 7.771 | 5.72 | 6.604 | 7.856 | 0.87 / 0.79 / 0.50 | 0.95 / 1.27 / 1.22 | 4.8 | 8.4 |
| huge x1 | gpu-only | 500 | 8.528 | 4.945 | 6.207 | 8.911 | 7.226 | 4.506 | 5.792 | 6.567 | 0.91 / 0.93 / 0.74 | 1.20 / 1.44 / 1.46 | 6.1 | 10.6 |
| giant x1 | cpu-only | 500 | 21.43 | 17.48 | 52.05 | 61.51 | 22.05 | 15.62 | 26.04 | 36.23 | 0.89 / 0.50 / 0.59 | 1.00 / 1.00 / 1.00 | 4.5 | 13.0 |
| giant x1 | gpu-cpu | 500 | 21.3 | 19.36 | 54.73 | 68.45 | 18.87 | 16.56 | 23.68 | 34.13 | 0.86 / 0.43 / 0.50 | 0.94 / 1.10 / 1.06 | 4.3 | 12.3 |
| giant x1 | gpu-only | 500 | 18.46 | 11.02 | 17.83 | 21.61 | 28.73 | 9.883 | 15.82 | 21.7 | 0.90 / 0.89 / 1.00 | 1.58 / 1.65 / 1.67 | 7.1 | 20.6 |
| small x10 | cpu-only | 50 | 41.49 | 31.85 | 53.72 | 54.33 | 36.85 | 26.26 | 42.56 | 50.27 | 0.82 / 0.79 / 0.93 | 1.00 / 1.00 / 1.00 | 4.2 | 2.2 |
| small x10 | gpu-cpu | 50 | 55.54 | 48.83 | 74.22 | 77.29 | 51.88 | 42.11 | 62.49 | 71.15 | 0.86 / 0.84 / 0.92 | 0.62 / 0.68 / 0.71 | 2.6 | 1.4 |
| small x10 | gpu-only | 50 | 53.03 | 48.25 | 67.44 | 74.65 | 71.29 | 42.33 | 64.82 | 71.39 | 0.88 / 0.96 / 0.96 | 0.62 / 0.66 / 0.70 | 2.6 | 1.4 |
| medium x10 | cpu-only | 50 | 38.97 | 31.74 | 39.93 | 42.04 | 34.35 | 28.85 | 41.38 | 44.77 | 0.91 / 1.04 / 1.06 | 1.00 / 1.00 / 1.00 | 7.1 | 2.7 |
| medium x10 | gpu-cpu | 50 | 38.61 | 33.68 | 40.49 | 56.17 | 40.51 | 28.47 | 33.52 | 35.54 | 0.85 / 0.83 / 0.63 | 1.01 / 1.23 / 1.26 | 7.2 | 2.7 |
| medium x10 | gpu-only | 50 | 36.59 | 28.39 | 33.03 | 36.38 | 32.98 | 25.49 | 34.77 | 37.33 | 0.90 / 1.05 / 1.03 | 1.13 / 1.19 / 1.20 | 8.0 | 3.0 |
| huge x10 | cpu-only | 50 | 98.37 | 76.39 | 105.8 | 111 | 78.65 | 66.59 | 88.53 | 94.62 | 0.87 / 0.84 / 0.85 | 1.00 / 1.00 / 1.00 | 4.0 | 6.6 |
| huge x10 | gpu-cpu | 50 | 85.97 | 69.16 | 85.69 | 91.62 | 72.69 | 61.14 | 84.36 | 101.7 | 0.88 / 0.98 / 1.11 | 1.09 / 1.05 / 0.93 | 4.4 | 7.2 |
| huge x10 | gpu-only | 50 | 54.17 | 56.65 | 64.93 | 67.85 | 56.07 | 47.11 | 60.98 | 88.92 | 0.83 / 0.94 / 1.31 | 1.41 / 1.45 / 1.06 | 5.7 | 9.4 |
| giant x10 | cpu-only | 60 | 240.7 | 220.5 | 298.6 | 321.2 | 212.6 | 180.2 | 232.7 | 264.8 | 0.82 / 0.78 / 0.82 | 1.00 / 1.00 / 1.00 | 5.2 | 9.6 |
| giant x10 | gpu-cpu | 60 | 228.6 | 226.1 | 319.3 | 353 | 181.6 | 178.9 | 263.4 | 282.5 | 0.79 / 0.82 / 0.80 | 1.01 / 0.88 / 0.94 | 5.2 | 9.7 |
| giant x10 | gpu-only | 60 | 120.2 | 146.9 | 184.9 | 191.3 | 117.9 | 123.4 | 147.4 | 148.7 | 0.84 / 0.80 / 0.78 | 1.46 / 1.58 / 1.78 | 7.5 | 14.0 |

Notes:

- **The sliver poses carry the p95.** The screen's Giant x1 schedule has a
  sliver pose (certified, `k > 0`) about every 13th call (19 of 250 samples).
  The base runs the full audit there (about 50 ms per call against 16-18
  ms); the head runs the recount (about 22 ms). That halves the host lanes'
  Giant x1 p95 (52.1 to 26.0 ms cpu-only, 54.7 to 23.7 ms gpu-cpu). Wave
  11's v4 (no recount) had about 21.8 ms gpu-cpu p95 in its own holds; the
  recount costs a few ms on those poses only.
- Giant x1 gpu-only one-hit 28.7 ms after is the mean of 18.6 and 38.9 ms;
  the 38.9 ms is the r2 process start right after a long CPU lane (cold GPU
  clocks, see the brief). The base's two one-hits were 19.3 and 17.6 ms.
- p99 above 1.0 after/before: Medium x1 gpu-cpu (4.70 to 6.42 ms, one r1
  tail; its median and p95 are lower), Huge x10 gpu-cpu and gpu-only
  (maximum of 50 samples; medians 0.88 and 0.83), Medium x10 cpu-only and
  gpu-only (p95/p99 1.03-1.06 on 50 samples; medians 0.91 and 0.90).
- An earlier attempt at this hold (18:51Z, `ab/invalid-h1/`) is discarded:
  cargo hashes a path package relative to its workspace root, so the base
  archive and the worktree shared one `boolcompute` unit in one target
  directory, and both binaries linked the same library (the trace of the
  "after" binary showed no deferred certificate). The base was then built
  in its own target directory and both binaries were checked by trace
  (`deferred=` lines: base 0, head 12) before the holds.
- **The 5x goal is still not reached.** By median, gpu-only beats cpu-only
  by 1.46-1.58x at Giant, 1.20-1.41x at Huge and 1.12-1.13x at Medium; at
  Small it runs at 0.62-0.64x. gpu-cpu runs at 0.59-1.09x of cpu-only.
  Against the competitors every lane is ahead at every size (Trueform /
  after 2.2-8.0x, MeshLib / after 1.2-20.6x, medians).
- Lane order: gpu-only is faster than gpu-cpu in every cell except Small
  x10, where the two medians are within 0.5% (42.33 against 42.11 ms after;
  48.25 against 48.83 ms before). Both lanes are latency-bound there.

### Pre-existing, not changed: the audit-mode `k = 0` volume at extreme offsets

With `CRATER_AUDIT_TOPOLOGY_CERTIFICATE=1`, `tests/exact_surface_boolean.rs`
`extreme_scales_and_offsets_are_exact` fails at the base 6141a9e9 too
(`gates/base-cpu-audit.log`; the wave-11 review found the same at baca2119).
It is a `k = 0` plan: the certified report's volume is the materializer's
(1.6718750000291038), the audit's sum is 1.6718749999126885, and the two
summation orders differ by 7e-11 relative at that offset, more than the
audit-mode tolerance of 1e-12. The counts are equal. The wave-11 review's
probe also found `k = 0` plans at a 1e5 world translation whose kept source
triangles are slivers on the output coordinates, which the `Some(0)` report
does not count. Neither is caused by waves 11-12; this wave leaves the
`Some(0)` report as it is in the base so as not to change any `k = 0` output.
The fix that keeps the gain would be the same recount for `Some(0)` plans
whose output coordinates are far from the origin (a bound on the
translation relative to the mesh extent decides when f32 rounding can make
a source triangle a sliver), plus a summation-order contract for the volume
that scales with the sum of the terms' magnitudes. Both change what the
`k = 0` report returns, so they need their own review.

### Tried and not kept

- **Keeping the full audit for sliver poses** (dropping 84edf064). Correct,
  but it is the base's behaviour on those poses (about 50 ms per call at
  Giant x1 under load), which is what carried the base's p95. The recount
  gives the same report: the sliver pose then takes about 22 ms against
  about 16 ms for its neighbouring poses (traces, `logs/trace2-*`).
- **A cheaper recount** (an unsorted normal as a filter before the canonical
  relative-area test). Not built: the canonical test needs a rigorous margin
  for the filter, and the recount already costs only about 6 ms on sliver
  poses (one call in 13 at Giant x1; this was not measured separately). The sequential volume sum (about 2 ms
  at 2.25 M triangles) cannot be split if the volume is to equal the audit
  bit for bit.

### What remains

- Step 3 of the wave-12 task (the next exact-core piece on the GPU) was not
  started; this wave's time went into the audit gate and the re-measure.
  The 268 M-triangle run (`benchmarks/results/2026-11-09-windows-bool-268m/`
  on `measure/bool-268m`) puts the host exact core at 56-66% of every lane's
  call and the host bake at 26-29%. The levers, in order: the split (3.2-3.6
  ms wall, 35-63 ms of CPU time at Giant x1, Sections 15-16), then the bake
  (append source 4.5-5.3 ms, remap 1.7-2.6 ms at Giant x1). A GPU split must
  produce the same exact constrained triangulation (expansion-arithmetic
  orientation, bit-identical vertex order), which is a multi-wave piece.
- The GPU packed selection from a resident `face_cluster` array (Section
  18's design note) is still the longest host step before the gpu-only
  fence.
- The `k = 0` audit-mode item above.

## 21. Integer GPU certificate experiment — rejected (wave 13, 2026-11-14)

Based on `8d9fb254`, the first exact-core prototype moved the deferred local
certificate's final directed-edge matching from two CPU sorts to two small
integer GPU kernels. It was native and off by default under
`CRATER_EXACT_GPU_CERTIFICATE=1`. **The prototype was rejected and all
production/test/benchmark-source edits were reverted.** Its complete patch,
raw source snapshots, proof probes, timing and hash evidence are retained in
`results/2026-11-14-windows-w13-boolean-core/` (`results/2026-11-14-windows-w13-boolean-core/README.md`).

The merged-base Giant x1 diagnostic profile put the exact split at 4.743 ms,
classification at 2.882 ms and assembly at 1.340 ms (phase medians, with trace
overhead). Only two exact A-side rays were needed. The certificate was chosen
as the self-contained integer boundary: full `u32` key equality, duplicate
directed-edge rejection and reverse-edge lookup reproduce the CPU predicate.
Hash collisions affect placement only. A 128-probe exhaustion, checked size
failure, map failure or incomplete dispatch returns to the unchanged CPU
sorts. The shader uses three storage buffers, 256 invocations and no workgroup
storage; no floating-point predicate is weakened.

The independent probe passed 604 calls across Vulkan native, actual Vulkan
default limits, DX12 hardware defaults and WARP defaults, including full-key
collisions, saturation, multiplicities, self-loops, full-u32 IDs, permutations
and stale-buffer reuse. All 24 Difference screen cells (four sizes, x1/x10,
three lanes) matched base mesh hashes and reports: 756 per-pose comparisons.
This preserves the existing zero-area-needle reports; it is not a claim that
all baseline outputs are nondegenerate.

Two same-binary, same-hold Giant x1 GPU-to-CPU experiments used off/on/on/off
and the reverse order, 128 warmups with an enforced 500 ms floor, and 128
samples per process. Hold 1 was neutral by mean process median (19.065 ms off,
19.089 ms on); hold 2 was only 1.6% better (16.755 ms off, 16.494 ms on), under
residual host load. The pooled 512 samples per flag gave a **2.71% higher
median** with the prototype: 17.398 to 17.869 ms. Its p95/p99 were lower, but
the median gain was not repeatable. Per-run tails are reported as actual max
at n=128; only the descriptive pooled n=512 table uses p99. Diagnostic traces
are excluded. The new matcher executes, but it overlaps the longer host bake.

Naga, direct FXC and targeted kernel probes passed. The full feature-test build
was stopped by the RAM guard above the 6 GiB reserve; full engine/audit, CPU
library and wasm gates were not completed for this rejected prototype.
The parent `GpuContext` currently ignores the environment limit override, so
only the certificate probes' explicitly requested default device limits are
claimed. The pre-existing `Some(0)` audit failure remains unresolved; see
the wave-13 housekeeping root-cause report. A known-base
failure is not a full audit-mode pass.

The next useful port targets the exact split with a staged resident
contact/split representation, exact expansion predicates and deterministic
triangulation/order. Classification and bake consumers must be included in
the boundary design. This experiment rejects a separate certificate
upload/dispatch/readback on the current pipeline; it establishes no new 5x
or competitor result and does not change the published site numbers.

A later current-base control matrix (`results/2026-11-14-windows-w13-boolean-core/baseline-control/README.md`)
rebuilds source identical to `8d9fb254` and runs both complete suites without
filters for the Small/Medium review. CPU normal passes 8/8; CPU audit reproduces
the sole `extreme_scales_and_offsets_are_exact` failure with certified volume
bits `3ffac00000020000` versus audited `3ffabffffffa0000`. The four GPU
normal/audit/default-env combinations each pass 32 tests with four manual
benchmarks ignored according to the Rust harness. Existing adapter-failure
branches can return early, while successful-test output was captured; the
counts do not prove that every conditional GPU path executed. This is a fresh
baseline control, not a prototype gate pass or a fix. The environment override
still does not request actual default
device limits. All commands, immutable executable/source hashes, failures,
resource records and cleanup receipts are archived with the matrix.

## 22. Long contact chains and the fixed costs of small Booleans (2026-11-15, wave 14 resume, branch `gpu-w14r/exactbool`)

MeshLib 3.2 passed Crater at Small in every lane and tied it at Medium
(`MESHLIB_3_2_COMPARISON.md`). This wave profiled a Small and a Medium call,
removed the three largest fixed costs it found, and screened the next piece
of the exact core for the GPU. Every output is unchanged, bit for bit.

Base: `origin/dev` 06097e14. Kept code: acf55951 (split), 83295677 and
d3bfc098 (GPU lanes), f664538f and 484042e0 (cluster graph); f92a5ec5 adds
the library's `ExecutionStats` medians to the screen's JSON. Raw data:
`benchmarks/results/2026-11-15-windows-w14r-exactbool/`.

### Profile first (base 06097e14, cpu-only, Difference x1)

`CRATER_SURFACE_TRACE=1`, medians of 30-40 calls per size in one hold
(wall ms; the trace itself adds about 0.3 ms to a Small call):

| Phase | Small | Medium | Huge | Giant |
|---|---|---|---|---|
| CPU candidates, envelope reused (rebuilt, about one call in five) | 0.21 (0.89) | 0.19 (1.18) | 0.33 (2.94) | 0.65 (8.3) |
| pairs | 0.26 | 0.30 | 0.40 | 0.62 |
| table | 0.11 | 0.17 | 0.28 | 0.47 |
| split (CPU time summed over the pool) | 1.43 (7.6) | 0.72 (7.5) | 1.39 (15.4) | 3.22 (33.4) |
| classify | 0.47 | 0.44 | 0.72 | 1.63 |
| assemble | 0.12 | 0.15 | 0.28 | 0.70 |
| bake | 0.31 | 0.67 | 1.77 | 6.6 |

Three findings:

- **The split's wall time at Small is one triangle.** A trace-only probe
  (never committed; `probe/` in the results folder) timed every
  `split_triangle`. At Small the body has 960 large triangles and the cutter
  30,400 small ones, so about 75 body triangles each carry a chain of 10 to
  40 contact points. The slowest single triangle took 1.5-1.9 ms, which is
  the whole split phase. The constrained triangulation tested every vertex
  against every segment (`split_at_points`), every segment pair for
  crossings, and every triangle for each inserted point, each test an
  indirect `orient2d` on homogeneous coordinates. The Lawson pass searched
  all triangles for every edge's neighbour and restarted the scan after
  every flip. Sections 15 and 16 named this long-chain tail as open. At
  Giant the same chains sit on the cutter's triangles: the 257 triangles
  with nine or more contact points (5% of the affected triangles) took
  about two thirds of the split's CPU time.
- **The GPU lanes' extra 1.8-2 ms at Small is the GPU pair pass.** Submit,
  960 long BVH traversals, fence and readback cost about 2 ms per call. The
  CPU broad phase costs 0.2 ms, because it filters its candidate envelope
  (Section 12) on four calls in five. The GPU lanes have an envelope of
  their own but gather it only when the cutter moves at most 1/64 of its
  radius per call, which the screen's stride never meets. With fewer than
  1,024 pairs the GPU lanes also evaluated their pairs serially (0.5 ms
  against 0.26 ms).
- **Small operands classified by walking every triangle.** The cluster
  graph (Section 11) was built from 65,536 triangles up. The 30,400-triangle
  cutter and the Small and Medium bodies were below that, so every call
  unioned the vertices of all their untouched triangles.

### Kept changes

1. **Certified shortcuts in the split** (acf55951).
   - *Cartesian filter.* Every point of a triangle's arrangement gets its
     projected coordinates once, as values with a rigorous error bound
     (`Point::planar`: the corner quotients of the filtered intervals of
     `x` and `w`). `Context::orient` evaluates the 2 x 2 determinant on
     them with the same forward-error arithmetic (`Fe`) and returns its
     sign when the bound separates it from zero. Otherwise it calls the
     homogeneous predicate as before. In the probes the filter decided
     every one of the 10,000 to 35,000 tests per call; without it 4 to 27
     tests per call went to big integers.
   - *Box rejections.* A point whose certified box lies outside a
     triangle's box is outside that triangle (`insert_point`); a vertex
     outside a segment's box is not between its ends (`split_at_points`);
     segments with disjoint boxes do not cross (the crossing scan and
     `insert_constraint`). In each case the skipped tests could only have
     said "no". Orientation tests per call fell from 52,000 to 10,000 at
     Small and from 170,000 to 35,000 at Giant.
   - *Resumed Lawson scan.* A scan position (triangle, corner) decides
     from that triangle and the triangle across the corner's edge. A flip
     rewrites two triangles. When the restarting scan starts again, every
     earlier position therefore decides as before, except those of earlier
     triangles across the four outer edges of the flipped pair. The resumed
     scan evaluates those in scan order and continues from the lower
     flipped triangle, so it applies the same flips in the same order. It
     reads neighbours from a directed-edge table and gives up (the
     restarting scan then runs) if any directed edge has two owners. The
     grouping pass after it reads the same table.
   - `CRATER_EXACT_SPLIT_SHORTCUTS=0` runs the plain predicates and
     the restarting scan in the same binary.
2. **CPU broad phase in the GPU lanes where the GPU pass cannot pay**
   (83295677). An exact plan depends only on the pairs that touch, and the
   CPU broad phase and the GPU pair pass both hold every one of them
   (Section 5). On native targets an exact plan of the GPU lanes now takes
   its pairs from the CPU broad phase below 16,384 triangles (both
   operands), and below 131,072 triangles when the cutter differs from the
   body by a translation (the case with a candidate envelope). Everything
   else keeps the GPU pass. gpu-only still assembles and keeps its result
   on the GPU. `GpuEngineBuilder::gpu_surface_cpu_candidates` and
   `BOOLCOMPUTE_SURFACE_CPU_CANDIDATES=0|1` force either source. The
   browser keeps the GPU pass: its CPU traversal is serial and was not
   measured.
3. **Cluster graph from 4,096 triangles** (f664538f, 484042e0). The
   cutter and the Small and Medium bodies now classify on the cluster
   graph, whose decisions are those of the vertex union (Section 11). The
   cutter's cluster union joined operand A's in the serial chain beside
   the split, which made that chain as long as the split at Huge and Giant
   (the split phase grew by 0.2-0.5 ms in a traced A/B), so the two unions
   and the rounding of the generated vertices now run side by side.

### Exactness

- **Per-pose hashes.** With `CRATER_SCREEN_HASH=1` the screen hashes
  every output mesh (f32 vertex bits and triangle indices) after the clock;
  the gpu-only lane materializes and hashes every measured call. Head
  484042e0 against base 06097e14: all 24 Difference cells (Small, Medium,
  Huge and Giant; x1 and x10; three lanes), 2,174 poses, and Union and
  Intersection at Small and Medium x1 in three lanes, 756 poses. Every
  hash is equal. So are the per-pose triangle counts, the volumes, the
  topology audits and the needle-facet records of `invalid_outputs`;
  `materialize_mismatches` is 0 in every cell (`hash/k1`-`k5`,
  `hash/hash-compare-k*.json`). The same 36 cells were equal at the two
  earlier heads f92a5ec5 and d3bfc098 (`hash/h*`, `hash/g*`).
- **New tests.**
  - `planar_coordinates_enclose_the_exact_point_and_certify_exact_signs`:
    the certified coordinates contain the exact point (checked with big
    integers) at four scales and offsets, and every sign the filter
    certifies is the exact predicate's.
  - `planar_coordinates_do_not_certify_a_sign_for_collinear_points`.
  - `shortcuts_do_not_change_grid_triangulations_with_crossing_constraints`
    and `shortcuts_do_not_change_long_chains_of_implicit_points`: the
    triangulation with and without the shortcuts, field by field, on grid
    points with collinear, coincident and crossing constraints and on
    chains of up to 43 line-plane points at four scales and offsets.
  - `resumed_lawson_scan_equals_the_restarting_scan`: equal triangle lists
    on 500 random constrained triangulations.
  - `exact_surface_cpu_broad_phase_equals_the_gpu_pair_pass_bit_for_bit`
    (`tests/gpu_boolean.rs`): host results and materialized previews of two
    engines, one forced to each candidate source, over 36 poses (three
    operations, translated and rotated cutters).
- **Switches.** `CRATER_EXACT_SPLIT_SHORTCUTS=0` and
  `BOOLCOMPUTE_SURFACE_CPU_CANDIDATES=0|1` select the old code paths in
  the same binary; `CRATER_EXACT_CLUSTERS=0` already existed.

### Gates (head 484042e0, `gates/head3/`)

Release test binaries of the head, each run inside the GPU lock:

| Test binary | native | `CRATER_GPU_LIMITS=webgpu-default` | `CRATER_AUDIT_TOPOLOGY_CERTIFICATE=1` | audit and webgpu-default | GPU pair pass forced (`BOOLCOMPUTE_SURFACE_CPU_CANDIDATES=0`) |
|---|---|---|---|---|---|
| `gpu_boolean` | 33 passed | 33 passed | 33 passed | 33 passed | 33 passed |
| `boolean_chain` | 4 passed | 4 passed | 4 passed | 4 passed | 4 passed |
| `arranged_boolean_chain` | 8 passed | 8 passed | 8 passed | 8 passed | 8 passed |
| `exact_surface_boolean` | 8 passed | 8 passed | 7 passed, 1 failed (known) | 7 passed, 1 failed (known) | 8 passed |
| `surface_boolean` | 28 passed | 28 passed | 28 passed | 28 passed | 28 passed |
| `cpu_boolean` | 7 passed | 7 passed | 7 passed | 7 passed | 7 passed |
| library unit tests (`--features gpu --lib`) | 589 passed | - | - | - | - |

- The one audit-mode failure is the `k = 0` item of Section 20,
  `extreme_scales_and_offsets_are_exact`, with the same two volumes as at
  the base (certified 1.6718750000291038, audited 1.6718749999126885).
- The last column exists because the default now takes the CPU broad
  phase for the small operands most tests use. With the switch every
  GPU-lane test runs the GPU pair pass, as before this wave.
- `cargo check --release -p crater-mesh --features gpu --target
  wasm32-unknown-unknown` and `cargo check -p crater-wasm --target
  wasm32-unknown-unknown` pass. The second commit of the GPU-lane change
  (d3bfc098) exists because the first failed this check: its closure type
  required `Sync`, which the browser engine's `Rc` handles do not have.
- No shader changed, so no DX12 compile run was needed.

### Before / after (base 06097e14 against head 484042e0, Difference)

Both binaries ran interleaved in the same lock holds, lanes and binaries in
reversed order in the second round, with the competitors in the same holds
on the same request files: MeshLib 3.2.0.29 (the release of 2026-11-15;
3.2.0.3 too at Small and Medium) and Trueform 0.9.17 in the x1 cells.
Giant has one hold per round. The host was busy throughout: other agents' builds put the 30-second CPU
load before the eight holds at 20-87% (per hold in `holds.jsonl`), so
medians moved by 5-30% between the two rounds of a cell. Read a cell as
changed only where both rounds agree.

Times are in ms. "After / before" is the head's time divided by the base's
(below 1 is faster). "vs cpu-only after" is cpu-only's time divided by the
lane's. "Trueform / after" and "MeshLib 3.2.0.29 / after" are the
competitor's median divided by the lane's median (above 1, Crater is
faster); "(ref)" marks the Trueform median of 2026-11-14, where Trueform
was not re-run. x1 cells pool 500 samples per binary, so their tail is a
p99; x10 cells have fewer and report the maximum.

| Case | Lane | n per binary | Before one-hit | Before median | Before p95 | Before p99 | After one-hit | After median | After p95 | After p99 | After / before (median / p95 / p99) | vs cpu-only after (median / p95 / p99) | Trueform / after (median) | MeshLib 3.2.0.29 / after (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small x1 | cpu-only | 500 | 5.905 | 2.621 | 3.722 | 6.609 | 4.305 | 1.960 | 2.943 | 3.676 | 0.75 / 0.79 / 0.56 | 1.00 / 1.00 / 1.00 | 4.59 | 0.96 |
| small x1 | gpu-cpu | 500 | 6.321 | 4.523 | 5.791 | 8.833 | 3.699 | 1.817 | 2.522 | 2.774 | 0.40 / 0.44 / 0.31 | 1.08 / 1.17 / 1.33 | 4.96 | 1.04 |
| small x1 | gpu-only | 500 | 6.902 | 4.339 | 5.863 | 8.639 | 3.954 | 1.821 | 2.570 | 2.982 | 0.42 / 0.44 / 0.35 | 1.08 / 1.15 / 1.23 | 4.95 | 1.04 |
| medium x1 | cpu-only | 500 | 4.946 | 2.598 | 3.591 | 4.099 | 4.258 | 2.229 | 3.343 | 3.877 | 0.86 / 0.93 / 0.95 | 1.00 / 1.00 / 1.00 | 4.84 | 1.13 |
| medium x1 | gpu-cpu | 500 | 5.549 | 2.818 | 3.445 | 3.631 | 4.053 | 2.264 | 3.233 | 3.658 | 0.80 / 0.94 / 1.01 | 0.98 / 1.03 / 1.06 | 4.77 | 1.11 |
| medium x1 | gpu-only | 500 | 5.075 | 2.488 | 3.151 | 3.407 | 4.399 | 2.010 | 2.982 | 3.232 | 0.81 / 0.95 / 0.95 | 1.11 / 1.12 / 1.20 | 5.37 | 1.25 |
| huge x1 | cpu-only | 500 | 9.411 | 5.802 | 8.786 | 9.750 | 8.843 | 5.664 | 8.373 | 9.495 | 0.98 / 0.95 / 0.97 | 1.00 / 1.00 / 1.00 | 3.90 | 2.68 |
| huge x1 | gpu-cpu | 500 | 8.999 | 6.480 | 8.950 | 10.805 | 8.133 | 5.770 | 11.536 | 19.585 | 0.89 / 1.29 / 1.81 | 0.98 / 0.73 / 0.48 | 3.82 | 2.63 |
| huge x1 | gpu-only | 500 | 7.857 | 5.038 | 15.089 | 18.604 | 7.146 | 4.303 | 5.667 | 7.074 | 0.85 / 0.38 / 0.38 | 1.32 / 1.48 / 1.34 | 5.13 | 3.53 |
| giant x1 | cpu-only | 500 | 21.890 | 17.778 | 30.790 | 37.521 | 23.273 | 16.876 | 29.417 | 40.583 | 0.95 / 0.96 / 1.08 | 1.00 / 1.00 / 1.00 | 3.59 | 4.69 |
| giant x1 | gpu-cpu | 500 | 19.227 | 18.358 | 26.399 | 34.873 | 19.438 | 16.742 | 26.876 | 37.924 | 0.91 / 1.02 / 1.09 | 1.01 / 1.09 / 1.07 | 3.62 | 4.72 |
| giant x1 | gpu-only | 500 | 16.762 | 9.346 | 16.810 | 22.005 | 15.915 | 9.366 | 17.294 | 19.503 | 1.00 / 1.03 / 0.89 | 1.80 / 1.70 / 2.08 | 6.47 | 8.44 |
| small x10 | cpu-only | 100 | 38.256 | 36.082 | 54.048 | 68.684 (max) | 29.242 | 20.485 | 28.495 | 34.157 (max) | 0.57 / 0.53 / 0.50 | 1.00 / 1.00 / 1.00 | 4.54 (ref) | 1.05 |
| small x10 | gpu-cpu | 100 | 60.961 | 52.277 | 76.424 | 101.5 (max) | 30.859 | 21.387 | 36.074 | 43.778 (max) | 0.41 / 0.47 / 0.43 | 0.96 / 0.79 / 0.78 | 4.35 (ref) | 1.01 |
| small x10 | gpu-only | 100 | 59.196 | 45.782 | 62.006 | 77.163 (max) | 37.535 | 19.499 | 32.841 | 55.086 (max) | 0.43 / 0.53 / 0.71 | 1.05 / 0.87 / 0.62 | 4.77 (ref) | 1.11 |
| medium x10 | cpu-only | 100 | 50.033 | 28.909 | 39.809 | 50.349 (max) | 43.161 | 27.370 | 35.182 | 38.667 (max) | 0.95 / 0.88 / 0.77 | 1.00 / 1.00 / 1.00 | 4.08 (ref) | 1.24 |
| medium x10 | gpu-cpu | 100 | 40.326 | 34.209 | 45.871 | 53.368 (max) | 40.893 | 31.702 | 49.498 | 56.673 (max) | 0.93 / 1.08 / 1.06 | 0.86 / 0.71 / 0.68 | 3.52 (ref) | 1.07 |
| medium x10 | gpu-only | 100 | 30.089 | 25.724 | 29.731 | 41.040 (max) | 28.890 | 22.748 | 26.341 | 28.034 (max) | 0.88 / 0.89 / 0.68 | 1.20 / 1.34 / 1.38 | 4.91 (ref) | 1.49 |
| huge x10 | cpu-only | 60 | 73.810 | 65.412 | 83.887 | 88.478 (max) | 84.430 | 67.938 | 83.298 | 87.667 (max) | 1.04 / 0.99 / 0.99 | 1.00 / 1.00 / 1.00 | 3.44 (ref) | 2.21 |
| huge x10 | gpu-cpu | 60 | 68.628 | 68.955 | 92.935 | 98.745 (max) | 69.692 | 62.271 | 80.812 | 85.971 (max) | 0.90 / 0.87 / 0.87 | 1.09 / 1.03 / 1.02 | 3.75 (ref) | 2.41 |
| huge x10 | gpu-only | 60 | 64.964 | 52.551 | 65.749 | 77.592 (max) | 52.125 | 51.122 | 62.424 | 66.384 (max) | 0.97 / 0.95 / 0.86 | 1.33 / 1.33 / 1.32 | 4.57 (ref) | 2.94 |
| giant x10 | cpu-only | 40 | 193.9 | 192.1 | 243.1 | 255.8 (max) | 171.8 | 173.6 | 262.5 | 280.6 (max) | 0.90 / 1.08 / 1.10 | 1.00 / 1.00 / 1.00 | 3.50 (ref) | 3.86 |
| giant x10 | gpu-cpu | 40 | 188.3 | 196.5 | 289.1 | 327.4 (max) | 171.3 | 182.6 | 235.6 | 314.6 (max) | 0.93 / 0.81 / 0.96 | 0.95 / 1.11 / 0.89 | 3.33 (ref) | 3.67 |
| giant x10 | gpu-only | 40 | 106.3 | 113.9 | 149.5 | 162.0 (max) | 102.1 | 112.9 | 155.7 | 181.5 (max) | 0.99 / 1.04 / 1.12 | 1.54 / 1.69 / 1.55 | 5.38 (ref) | 5.94 |

Competitors in the same holds:

| Case | Competitor | one-hit | median | p95 | p99 | n |
|---|---|---|---|---|---|---|
| small x1 | MeshLib 3.2.0.29 (Rust) | 5.643 | 1.891 | 2.271 | 2.543 | 500 |
| small x1 | MeshLib 3.2.0.3 (Rust) | 5.957 | 2.023 | 2.623 | 3.651 | 500 |
| small x1 | Trueform 0.9.17 | 13.005 | 9.008 | 11.135 | 15.043 (max) | 250 |
| medium x1 | MeshLib 3.2.0.29 (Rust) | 6.122 | 2.509 | 2.872 | 3.107 | 500 |
| medium x1 | MeshLib 3.2.0.3 (Rust) | 8.180 | 2.675 | 3.223 | 4.044 | 500 |
| medium x1 | Trueform 0.9.17 | 19.189 | 10.798 | 12.807 | 16.462 (max) | 250 |
| huge x1 | MeshLib 3.2.0.29 (Rust) | 34.212 | 15.202 | 20.808 | 29.544 | 500 |
| huge x1 | Trueform 0.9.17 | 28.088 | 22.067 | 28.424 | 29.509 (max) | 60 |
| giant x1 | MeshLib 3.2.0.29 (Rust) | 200.1 | 79.087 | 102.2 | 165.5 (max) | 250 |
| giant x1 | Trueform 0.9.17 | 52.893 | 60.593 | 66.538 | 71.402 (max) | 25 |
| small x10 | MeshLib 3.2.0.29 (Rust) | 38.165 | 21.562 | 33.498 | 39.512 (max) | 100 |
| medium x10 | MeshLib 3.2.0.29 (Rust) | 65.721 | 33.991 | 56.198 | 99.248 (max) | 100 |
| huge x10 | MeshLib 3.2.0.29 (Rust) | 195.5 | 150.3 | 176.3 | 176.5 (max) | 30 |
| giant x10 | MeshLib 3.2.0.29 (Rust) | 709.9 | 671.1 | 704.9 | 731.3 (max) | 20 |

Per round (medians):

| Case | Lane | Round medians before | Round medians after | Rounds faster after |
|---|---|---|---|---|
| small x1 | cpu-only | 2.651 / 2.585 | 2.088 / 1.841 | 2 of 2 |
| small x1 | gpu-cpu | 4.522 / 4.523 | 1.806 / 1.820 | 2 of 2 |
| small x1 | gpu-only | 4.398 / 4.200 | 1.705 / 1.910 | 2 of 2 |
| medium x1 | cpu-only | 2.602 / 2.589 | 2.262 / 2.112 | 2 of 2 |
| medium x1 | gpu-cpu | 2.921 / 2.716 | 2.185 / 2.397 | 2 of 2 |
| medium x1 | gpu-only | 2.430 / 2.568 | 2.012 / 2.009 | 2 of 2 |
| huge x1 | cpu-only | 5.842 / 5.768 | 5.350 / 5.996 | 1 of 2 |
| huge x1 | gpu-cpu | 6.493 / 6.414 | 5.542 / 6.014 | 2 of 2 |
| huge x1 | gpu-only | 5.240 / 4.500 | 4.158 / 4.474 | 2 of 2 |
| giant x1 | cpu-only | 14.804 / 19.550 | 14.807 / 18.454 | 1 of 2 |
| giant x1 | gpu-cpu | 16.020 / 20.178 | 14.001 / 19.450 | 2 of 2 |
| giant x1 | gpu-only | 8.288 / 12.530 | 8.074 / 12.406 | 2 of 2 |
| small x10 | cpu-only | 44.186 / 28.975 | 23.161 / 18.824 | 2 of 2 |
| small x10 | gpu-cpu | 59.289 / 46.233 | 28.393 / 18.731 | 2 of 2 |
| small x10 | gpu-only | 49.805 / 43.535 | 26.409 / 17.001 | 2 of 2 |
| medium x10 | cpu-only | 35.179 / 24.876 | 32.210 / 25.067 | 1 of 2 |
| medium x10 | gpu-cpu | 36.842 / 32.667 | 38.955 / 24.826 | 1 of 2 |
| medium x10 | gpu-only | 24.200 / 26.653 | 23.700 / 21.048 | 2 of 2 |
| huge x10 | cpu-only | 64.334 / 65.412 | 67.369 / 68.877 | 0 of 2 |
| huge x10 | gpu-cpu | 77.333 / 57.090 | 64.661 / 57.296 | 1 of 2 |
| huge x10 | gpu-only | 52.722 / 51.990 | 55.505 / 43.533 | 1 of 2 |
| giant x10 | cpu-only | 188.7 / 192.1 | 172.5 / 174.9 | 2 of 2 |
| giant x10 | gpu-cpu | 181.9 / 214.9 | 162.7 / 186.2 | 2 of 2 |
| giant x10 | gpu-only | 102.3 / 120.8 | 92.292 / 126.5 | 1 of 2 |

Round pairs faster after: 39 of 48.

Reading the table:

- **Medians at Small and Medium.** Small: every lane is faster in every
  round (cpu-only 0.75x of its base time at x1 and 0.57x at x10; the GPU
  lanes 0.40-0.43x). Medium: every lane 0.80-0.86x at x1 and 0.88-0.95x at
  x10. Against MeshLib 3.2.0.29's median Crater is now level at Small
  (0.96x on cpu-only, 1.04x on both GPU lanes at x1; 1.01-1.11x at x10) and
  ahead at Medium on every lane (1.11-1.25x at x1, 1.07-1.49x at x10).
- **Tails at Small and Medium: MeshLib still leads.** MeshLib 3.2.0.29's
  p95 and p99 are lower than Crater's on every lane at Small and Medium x1.
  MeshLib time divided by Crater time: Small p95 0.77-0.90x and p99
  0.69-0.92x; Medium p95 0.86-0.96x and p99 0.80-0.96x. About one call in
  five rebuilds the candidate envelope, and those calls are the tail.
- **Huge and Giant.** cpu-only: no clear change (Huge x1 0.98x with one
  round each way; Giant x1 14.804 against 14.807 ms in one round and 19.55
  against 18.45 ms in the other, which ran under a different load). gpu-cpu:
  a modest gain (0.89x and 0.91x at x1, 0.90x and 0.93x at x10). gpu-only:
  no significant change at Huge (the 0.85x is one slow base round; the
  other round is 4.50 against 4.47 ms) and unchanged at Giant.
- **Huge x10 cpu-only was slower in both rounds** (1.05x each, 65 against
  68 ms). It is inside the spread of these holds but consistent, and it is
  open.
- **MeshLib at Huge and Giant.** The in-hold ratios (2.6-3.5x at Huge,
  4.7-8.4x at Giant at x1) overstate the lead: the load slowed MeshLib
  more than Crater. The MeshLib comparison's quiet-host figures are about
  2.3 / 2.3 / 3.1x at Huge and 3.9 / 3.7-4.1 / 6.6x at Giant (cpu-only /
  gpu-cpu / gpu-only).
- **gpu-only against gpu-cpu at Small.** The two lanes tie (1.82 ms each
  at x1). Both now take the CPU broad phase; gpu-only replaces a 0.25 ms
  host bake by an upload and a fence wait of about the same length.

### Preparation got slower for medium meshes (not yet fixed at 484042e0)

The cluster graph of a mesh of 4,096 to 65,535 triangles is now built when
the mesh is prepared. The screen reports preparation separately
(`input_preparation_ms`), so it is outside every number above. Means of the
two x1 rounds, in ms:

| Cell | Lane | Preparation before | Preparation after | Preparation + first call before | after |
|---|---|---|---|---|---|
| Small | cpu-only | 1.66 | 3.76 | 7.19 | 7.97 |
| Small | gpu-cpu | 7.41 | 9.55 | 13.98 | 13.29 |
| Small | gpu-only | 7.34 | 9.16 | 14.45 | 13.10 |
| Medium | cpu-only | 2.26 | 3.75 | 7.27 | 8.20 |
| Medium | gpu-cpu | 8.67 | 12.60 | 13.85 | 16.95 |
| Medium | gpu-only | 9.20 | 10.88 | 14.21 | 15.23 |

A single Boolean of two medium meshes is therefore slower than at the base
on cpu-only (by 0.8-0.9 ms) and in the Medium GPU lanes (by 1-3 ms); the
graph pays back after about three to five calls. Huge and Giant are
unaffected (their bodies had the graph already; the cutter's adds under
2 ms to 33-420 ms of preparation). Round two (in progress) builds the graph of a medium
mesh only after the mesh is used a second time, so a one-shot Boolean pays
nothing; preparation plus first call is measured as its own metric there.

### Tried and not kept

- **A GPU candidate envelope for every exact plan.** The GPU lanes' own
  envelope was allowed whenever the cutter moved at most half its radius
  per call (instead of 1/64), and exact plans stopped asking the shader for
  swept triangles. Slower in every cell that ran, in the same holds as the
  kept variant (medians of two rounds, ms):

  | Cell | Lane | GPU pass every call | GPU envelope (tried) | CPU broad phase |
  |---|---|---|---|---|
  | Medium x1 | gpu-cpu | - | 2.61 / 2.70 | 2.30 / 2.23 |
  | Medium x1 | gpu-only | - | 2.82 / 2.46 | 1.91 / 1.88 |
  | Huge x1 | gpu-cpu | 5.92 / 6.32 | 6.85 / 7.12 | 5.26 / 6.99 |
  | Huge x1 | gpu-only | 4.21 / 4.37 | 5.74 / 5.39 | 3.86 / 4.78 |

  The wide pass and the per-call filter of its pairs (bounds and a
  separating-axis test for every envelope pair) cost more than the
  dispatches they save. Reverted (`tried/` holds the patch).
- **CPU broad phase up to 1,000,000 triangles.** At Huge the medians were
  level or better (gpu-cpu 6.22 to 5.67 ms, gpu-only 4.67 to 4.09 ms, with
  the split shortcuts in the same binary) but p95 was worse (gpu-cpu 8.79
  to 10.75 ms, gpu-only 6.31 to 6.94 ms): one call in five rebuilds the CPU
  envelope, 2.9 ms at Huge against the GPU pass's flat cost. The bound is
  131,072 triangles, above Medium (60,800), where the CPU broad phase won
  on median and p95.
- **Smaller clusters for small meshes.** With 64 and 128 faces per cluster
  Medium cpu-only ran at 2.06 and 2.07 ms against 2.14 ms with 256, and
  Small at 1.85 and 1.78 ms against 1.79 ms (two rounds each, one hold).
  That is inside the noise of these holds at Small, so 256 stays.
- Not revived: the per-split reference index (Section 14), the edge-twin
  index for small splits (Section 15; the directed-edge table is used only
  from six triangles up), the GPU split (Section 16), smaller contact
  records (Section 17), GPU classification and certificate (Sections 18 and
  21) and the Lawson replay of wave 13.

### The first GPU piece of the exact core: screened, not built

The task named the next step: move the most parallel, self-contained exact
step that earlier waves had not rejected to the GPU, after a micro-benchmark
of that step against its CPU time including transfer.

- **The step.** After this wave the one remaining exact step that is both
  data-parallel and of fixed size is the split's one-chord class: two
  contact points on two edges, one constraint, three fragments, one Lawson
  decision. It is 666 of about 820 splits at Small and 3,662 of about 5,000
  at Giant. Pair contacts (Section 13), the chain classes (Section 16),
  classification and the certificate (Sections 18 and 21) are rejected
  already.
- **Its CPU time.** The split probe gives 2.3 ms of CPU for the class at
  Small and about 15 ms at Giant, timers included, on a pool of 32
  threads: at most 0.15 ms and 0.9 ms of wall time. That is the whole
  budget a kernel could win.
- **One GPU round trip, measured.** The gpu-cpu lane with the candidate
  source forced either way differs only by one GPU pass per call (upload of
  the parameters, one dispatch, fence, readback of a few hundred kB)
  against the CPU broad phase. Same binary, same holds, order reversed
  between the two rounds (`ab/s1`, `ab/s2`):

  | Size | GPU pair pass every call (median, round 1 / round 2) | CPU broad phase | Difference |
  |---|---|---|---|
  | Small | 4.67 / 3.81 | 2.02 / 2.08 | 2.6 / 1.7 |
  | Medium | 2.76 / 2.83 | 2.22 / 2.41 | 0.5 / 0.4 |
  | Huge | 6.50 / 6.22 | 6.06 / 6.75 | 0.4 / -0.5 |
  | Giant | 15.22 / 14.77 | 15.71 / 15.66 | -0.5 / -0.9 |

  The CPU broad phase itself costs 0.2-0.7 ms on the calls that reuse the
  envelope, and its wider pair list costs the exact pair step up to another
  0.4 ms. So one GPU pass with a small readback costs about 2-3 ms at
  Small (960 long traversals), 0.6-0.8 ms at Medium, and 0.5-1 ms at Huge
  and Giant, where the two sources are within the noise of each other.
- **What the kernel would move.** Its inputs are the two contact points of
  every split, defined over f64 coordinates (two line-plane definitions,
  240 bytes): 0.9 MB up per Giant call, 0.27 ms on the PCIe Gen1 link,
  because the contacts are built on the host (Section 13). Its outputs
  return to the host for classification and assembly. The Lawson decision
  compares f64 cosines of f64 approximations; WGSL has no f64, so it needs
  a certified two-float screen with a host fallback.
- **Verdict.** The class's whole wall time is far below one round trip at
  Small and Medium and no more than one round trip at Giant, before the
  upload and before the kernel does any work. The kernel cannot win and
  was not built. This is the same arithmetic as Section 16, now with
  the split's long-chain cost removed and the round trip measured in the
  same holds. What would change it is unchanged: contacts, split and
  classification resident on the GPU, with no upload and no readback
  between them.

One fact from this wave bears on that port. In every probe the certified
Cartesian filter decided all of the triangulation's orientation tests (no
fallback in 10,000 to 35,000 tests per call), so on these workloads the
split's predicates need a rigorous two-float evaluation, not full
expansion arithmetic, with the homogeneous predicate as the fallback.

### What remains

- **Small.** The split is still the largest phase (about 0.6 ms wall, 4.3 ms
  of CPU). A third of that CPU is the cutter's 666 one-chord triangles at
  about 3 us each. The phase is short enough that waking the pool is a
  visible part of it, as it is for the pair step (0.26 ms) and the
  classification (0.4 ms).
- **Giant and Huge host lanes.** The bake is now the largest single piece
  (6.6-7 ms of a 15 ms Giant call), then the split (3.5 ms; its CPU fell
  from 33-36 to 28 ms, and the cluster union beside it, 1.4-2.0 ms serial,
  is close to becoming the longer branch), then classification (2 ms).
- **Envelope rebuild calls.** One call in four or five rebuilds the CPU
  candidate envelope: 0.9 ms at Small, 2.9 ms at Huge, 8.3 ms at Giant.
  That is most of cpu-only's p95 at Giant and the reason the GPU lanes keep
  the GPU pass above 131,072 triangles. Building the next envelope ahead of
  the cutter, off the call's critical path, would remove it from every lane
  and would let the GPU lanes drop the 1.6-1.9 ms pass at Huge and Giant.
- **The browser.** The choice of candidate source is native only. The
  browser's GPU lanes still run the GPU pair pass at every size; the CPU
  broad phase there is serial and was not measured.
- **The `k = 0` audit-mode item** of Section 20 is unchanged:
  `exact_surface_boolean extreme_scales_and_offsets_are_exact` fails with
  `CRATER_AUDIT_TOPOLOGY_CERTIFICATE=1` at the base and at the head in
  the same way.
- **A GPU-resident exact core** (contacts, split and classification on the
  GPU) is still the only route to a multiple of cpu-only at Huge and Giant.

## 23. Scale-invariant candidate envelopes (2026-11-16, wave 14 resume, branch `gpu-w14r/exactbool`)

The exactness review of 484042e0 found no exactness defect but one blocking
robustness issue: the candidate envelope of a translating cutter was
gathered with a radius of `0.002 * max(extent, 1.0)`, in A-local units. For a
model far below unit size, such as one authored in metres with
millimetre-scale parts, the floor of one unit exceeded the whole model and the
envelope held nearly every pair of triangles. The results stayed correct,
but memory and time grew with |A| x |B|: the reviewer measured 59.7 million
of 60.4 million pairs (about 478 MB, 2.0 s to build, then about 53 ms per
call) for 12,096 x 4,992 triangles at 1e-3, and 240 million pairs (11.5 s,
2.69 GiB) for 30,400 x 8,000. The cpu-only lane on `origin/dev` already had
this; 83295677 (Section 22) sent the GPU lanes into the same path from
16,384 to 131,071 triangles, and the GPU pair pass's own envelope had the
same floor.

Fixed in de7edd23, with 70a2afb6 for the wasm32 build (its pair counter
named an atomic ordering that `surface.rs` imports only on native targets)
and e92c4669 (an exact plan skips the GPU pair pass outright when the
pass's absolute tolerance is looser than 1/1024 of the scene, which removed
a one-off 340 ms first call of Huge at 1e-6 in the GPU lanes).
Raw data: `benchmarks/results/2026-11-16-windows-w14r-exactbool-scale/`.

### What changed

1. **Both envelope radii are relative.** `candidate_envelope_radius`
   (`surface.rs`), used by the CPU traversal and by the GPU pair pass, is
   1/500 of the scene, where the scene is the union of both operands' bounds
   but never more than both extents side by side, so operands far apart do
   not widen it. No absolute floor: scaling every coordinate scales the
   radius, and the envelope holds the same pairs at every scale. At unit
   scale the radius is the one of the base (the screen's extents are about
   2), so candidates and outputs are unchanged.
2. **The wide CPU traversal has a pair budget.**
   `candidate_envelope_pair_budget` allows eight times the pairs of the
   previous plain call, and at least a quarter pair per input triangle (at
   unit scale an envelope holds 1.2 to 3.7 times the plain pairs). The
   traversal books its pairs in blocks of 1,024 against one shared counter
   and stops when it passes the budget; the call then takes the plain
   traversal. An envelope that stays within the budget of the previous call
   but holds more than the budget of the current one is not kept either.
   Refused attempts are spaced out: the next wide traversal is tried after
   1, 3, 7, ... calls (at most 1,023), and the count resets when one is kept.
3. **No useless envelope far from the origin.** An envelope covers a pose
   that moved by `d` only while `d + 2 slack <= radius`; when the call's own
   rounding slack (relative to the coordinates' magnitude) is more than a
   quarter of the radius, the call keeps no envelope.
4. **The GPU pair pass has two caps.** Its envelope pass falls back to the
   plain pass when it would return more than the same budget (judged against
   the pair capacity this scene needed before), and an envelope larger than
   the current pose's budget is dropped. Its plain pass reports pairs with
   absolute tolerances (`surface_pairs_compact.wgsl`: `(1 + magnitude) * 4
   eps`, `1e-5`), so at 1e-6 it reports nearly every pair even without an
   envelope; an exact plan whose pass returns more than 16 pairs per input
   triangle takes the CPU broad phase instead (native and wasm32), with the
   same back-off. Before the pass even runs, `surface_pair_pass_too_loose`
   sends an exact plan to the CPU broad phase when the pass's bounds
   tolerance `(1 + magnitude) * 4 eps` exceeds 1/1024 of the scene's extent
   (scenes less than about 5e-4 units across near the origin, or far from
   the origin relative to their size): there the pass would count nearly all |A| x |B| pairs before the
   cap could refuse them. The CPU traversal's slack is purely relative.

No exact plan for meshes without vertex channels allocates in proportion
to |A| x |B| any more. The vertex-channel GPU path (`surface_boolean_gpu`
in `gpu.rs`) still calls `surface_candidate_pairs(.., None, None)` without
the too-loose rule or the CPU fallback; at 1e-6 scale it peaked at 437,898
pairs for 4,192 triangles (merge review, 2026-11-16). That costs memory
only, not exactness, and is open for round two. The pairs an
exact plan reads are still a superset of the touching pairs in every case
(Section 5), so outputs do not change.

### Exactness

- Unit scale, base 06097e14 against de7edd23 (both built in their own
  worktree and target directory): the 24 Difference cells (Small to Giant,
  x1 and x10, three lanes) plus Union and Intersection at Small and Medium,
  36 cells, 2,930 per-pose hashes, triangle counts, volumes and audits
  equal (`hash/d1`-`d5`). Repeated for e92c4669 (`hash/j1`-`j6`): the
  same 36 + 9 cells and 3,405 hashes equal the base, and Huge and Small at
  1e-6 give the same hashes under 70a2afb6 and e92c4669 (3 cells, 189
  hashes).
- Scaled models, same comparison: Small at 1e-3 and at 1e3 and Medium at
  1e3 in three lanes, 9 cells, 475 per-pose hashes equal (`hash/d6`; base
  Medium at 1e-3 was not run: its envelope would hold about 900 million
  pairs, 7 GB).
- `tests/boolean_scale_sweep.rs`, new and permanent: the same moving-cutter
  Difference (12,096 x 4,992 triangles, the reviewer's first case, nine poses) at 2^-20, 2^-10, 1,
  2^10 and 2^20 gives the unit result scaled, bit for bit, with identical
  candidate and envelope pair counts after every call, in all three lanes
  (gpu-cpu host result and the materialized gpu-only result equal the
  cpu-only mesh) and with the GPU pair pass forced; at 1e-6, 1e-3, 1e3 and
  1e6 the pair counts stay within 5% of unit scale and within the budget,
  and the GPU pass's peak capacity stays under 16 pairs per input triangle;
  6,000 units from the origin no envelope is kept and the GPU lanes equal
  the CPU lane. Unit tests: `candidate_envelope_radius_is_relative_to_the_operands`
  and `candidate_envelope_wide_traversal_stops_at_its_budget` (forty sheets
  stacked within one radius: every call is the plain traversal, the wide
  attempts back off 1, 1, 2, 2, 2, 2, 3, ... and the traversal itself stops
  within one block of its budget).

### Gates (e92c4669, own worktree and target directory)

| Test binary | native | WebGPU default limits | audit | audit, WebGPU default limits | GPU pair pass forced |
|---|---|---|---|---|---|
| `gpu_boolean` | 33 passed | 33 passed | 33 passed | 33 passed | 33 passed |
| `boolean_chain` | 4 passed | 4 passed | 4 passed | 4 passed | 4 passed |
| `arranged_boolean_chain` | 8 passed | 8 passed | 8 passed | 8 passed | 8 passed |
| `exact_surface_boolean` | 8 passed | 8 passed | 7 passed, 1 failed | 7 passed, 1 failed | 8 passed |
| `surface_boolean` | 28 passed | 28 passed | 28 passed | 28 passed | 28 passed |
| `boolean_scale_sweep` | 5 passed | 5 passed | 5 passed | 5 passed | 5 passed |
| `cpu_boolean` | 7 passed | 7 passed | 7 passed | 7 passed | 7 passed |
| library unit tests (`--features gpu --lib`) | 591 passed | - | - | - | - |

- The one audit-mode failure is the `k = 0` item of Section 20,
  `extreme_scales_and_offsets_are_exact`, with the same two volumes as at
  the base and in Section 22 (certified 1.6718750000291038, audited
  1.6718749999126885).
- `cargo check --release -p crater-mesh --features gpu --target
  wasm32-unknown-unknown` and `cargo check -p crater-wasm --target
  wasm32-unknown-unknown` pass at e92c4669 (and at 484042e0 rechecked in
  its own target directory).

### Pairs per call at small and large scale (traced, 13 calls)

One warm-up and 12 timed calls of the moving-cutter Difference, traced
(`trace/g9`; base 06097e14 = `bs`, 484042e0 = `hs`, 70a2afb6 = `fx`). "max
pairs per call" is the plain candidate pairs (CPU broad phase) or the GPU
pass's raw pairs, whichever the lane used; "-" means the lane kept no CPU
envelope (the base's GPU lanes, and the fix's GPU lanes at Huge, which take
the GPU pair pass). At 1e-3 the base and 484042e0 envelope held 28,973,590
pairs for 12,096 x 4,992 triangles (the reviewer's 59.7 million is the same
blow-up for a cutter path twice as long); the fix holds 18,018, as at unit
scale. Medium and Huge hold the same envelope at 1e-6, 1e-3 and 1.

| Case | Scale | Lane | Binary | max pairs per call | max envelope pairs | envelopes built / reused / refused |
|---|---|---|---|---|---|---|
| small x1 | 0.001 | cpu-only | bs | 14,837 | 28,973,590 | 1 / 12 / 0 |
| small x1 | 0.001 | cpu-only | fx | 14,837 | 18,018 | 3 / 10 / 0 |
| small x1 | 0.001 | cpu-only | hs | 14,837 | 28,973,590 | 1 / 12 / 0 |
| small x1 | 0.001 | gpu-cpu | bs | 14,837 | - | 0 / 0 / 0 |
| small x1 | 0.001 | gpu-cpu | fx | 14,837 | 18,018 | 3 / 10 / 0 |
| small x1 | 0.001 | gpu-cpu | hs | 14,837 | 28,973,590 | 1 / 12 / 0 |
| small x1 | 0.001 | gpu-only | bs | 14,837 | - | 0 / 0 / 0 |
| small x1 | 0.001 | gpu-only | fx | 14,837 | 18,018 | 3 / 10 / 0 |
| small x1 | 0.001 | gpu-only | hs | 14,837 | 28,973,590 | 1 / 12 / 0 |
| small x1 | 1 | cpu-only | bs | 14,837 | 18,018 | 3 / 10 / 0 |
| small x1 | 1 | cpu-only | fx | 14,837 | 18,018 | 3 / 10 / 0 |
| small x1 | 1 | gpu-cpu | bs | 14,837 | - | 0 / 0 / 0 |
| small x1 | 1 | gpu-cpu | fx | 14,837 | 18,018 | 3 / 10 / 0 |
| small x1 | 1 | gpu-only | bs | 14,837 | - | 0 / 0 / 0 |
| small x1 | 1 | gpu-only | fx | 14,837 | 18,018 | 3 / 10 / 0 |
| medium x1 | 1e-06 | cpu-only | fx | 7,811 | 15,285 | 3 / 10 / 0 |
| medium x1 | 1e-06 | gpu-cpu | fx | 7,811 | 15,285 | 3 / 10 / 0 |
| medium x1 | 1e-06 | gpu-only | fx | 7,811 | 15,285 | 3 / 10 / 0 |
| medium x1 | 0.001 | cpu-only | fx | 7,811 | 15,285 | 3 / 10 / 0 |
| medium x1 | 0.001 | gpu-cpu | fx | 7,811 | 15,285 | 3 / 10 / 0 |
| medium x1 | 0.001 | gpu-only | fx | 7,811 | 15,285 | 3 / 10 / 0 |
| medium x1 | 1 | cpu-only | bs | 7,811 | 15,285 | 3 / 10 / 0 |
| medium x1 | 1 | cpu-only | fx | 7,811 | 15,285 | 3 / 10 / 0 |
| medium x1 | 1 | gpu-cpu | bs | 7,811 | - | 0 / 0 / 0 |
| medium x1 | 1 | gpu-cpu | fx | 7,811 | 15,285 | 3 / 10 / 0 |
| medium x1 | 1 | gpu-only | bs | 7,811 | - | 0 / 0 / 0 |
| medium x1 | 1 | gpu-only | fx | 7,811 | 15,285 | 3 / 10 / 0 |
| huge x1 | 1e-06 | cpu-only | fx | 19,528 | 60,528 | 3 / 10 / 0 |
| huge x1 | 1e-06 | gpu-cpu | fx | 19,528 | 60,528 | 3 / 10 / 0 |
| huge x1 | 1e-06 | gpu-only | fx | 19,528 | 60,528 | 3 / 10 / 0 |
| huge x1 | 0.001 | cpu-only | fx | 19,528 | 60,528 | 3 / 10 / 0 |
| huge x1 | 0.001 | gpu-cpu | fx | 21,249 | - | 0 / 0 / 0 |
| huge x1 | 0.001 | gpu-only | fx | 21,249 | - | 0 / 0 / 0 |

### Timing at unit scale (same holds, interleaved, order reversed between rounds)

Base 06097e14, Section 22's head 484042e0 (the code of 72abd2dc) and the fix
70a2afb6, each built in its own worktree and target directory from the same
screen source (the screen gained `CRATER_SCREEN_MODEL_SCALE`; nothing
else differs from each commit). MeshLib 3.2.0.29 in the same holds at Small
and Medium. p99 is labelled "(max)" below 500 samples. Columns of the
ratio tables: `bs` = base, `hs` = 484042e0, `fx` = the fix; a ratio below
1.00 means the fix is faster, and "MeshLib 3.2.0.29 / fx" above 1.00 means
the fix is ahead of MeshLib.

At unit scale the fix runs the code of 484042e0 (same candidates, same
outputs), and the timing agrees. Across the 24 Difference cells every
median of `fx / head` lies between 0.81 and 1.10; the cells above 1.03
(Huge x1 gpu-cpu 1.09, Small x10 cpu-only 1.10, Medium x10 gpu-cpu 1.04
with p95 1.14, Giant x1 gpu-only p95 1.22) came out at 0.88 to 1.03 in the
four-round recheck `e7` below. Against the base every median of the fix is
faster or level (0.39 to 0.97). Small and Medium stay ahead of MeshLib
3.2.0.29 in the same holds on median, p95 and p99, except Small cpu-only
and gpu-cpu p95 and p99 (MeshLib / fx 0.92 to 0.94) and Small gpu-cpu
median (1.01, level); getting clearly ahead at Small is round two's job.

| Case | Lane | Binary | n | one-hit | median | p95 | p99 | round medians |
|---|---|---|---|---|---|---|---|---|
| small x1 | cpu-only | bs | 500 | 5.254 | 2.760 | 4.091 | 6.631 | 2.949 / 2.580 |
| small x1 | cpu-only | hs | 500 | 3.803 | 1.962 | 2.740 | 3.038 | 2.078 / 1.796 |
| small x1 | cpu-only | fx | 500 | 3.873 | 1.871 | 2.726 | 3.049 | 1.903 / 1.806 |
| small x1 | gpu-cpu | bs | 500 | 6.884 | 4.694 | 6.119 | 9.066 | 4.694 / 4.679 |
| small x1 | gpu-cpu | hs | 500 | 3.871 | 2.004 | 2.926 | 3.486 | 2.141 / 1.856 |
| small x1 | gpu-cpu | fx | 500 | 4.198 | 1.960 | 2.705 | 3.053 | 1.952 / 1.964 |
| small x1 | gpu-only | bs | 500 | 7.032 | 4.433 | 6.778 | 16.254 | 4.271 / 4.535 |
| small x1 | gpu-only | hs | 500 | 4.129 | 1.749 | 2.523 | 2.781 | 1.811 / 1.703 |
| small x1 | gpu-only | fx | 500 | 4.176 | 1.748 | 2.482 | 2.824 | 1.738 / 1.764 |
| small x1 | competitor | MeshLib 3.2.0.29 | 500 | 5.498 | 1.978 | 2.509 | 2.853 | 2.009 / 1.955 |
| medium x1 | cpu-only | bs | 500 | 4.469 | 2.392 | 3.461 | 3.722 | 2.420 / 2.364 |
| medium x1 | cpu-only | hs | 500 | 4.680 | 2.416 | 3.472 | 4.038 | 2.483 / 2.323 |
| medium x1 | cpu-only | fx | 500 | 4.381 | 2.309 | 3.357 | 3.721 | 2.259 / 2.408 |
| medium x1 | gpu-cpu | bs | 500 | 5.152 | 3.011 | 3.800 | 4.317 | 2.870 / 3.205 |
| medium x1 | gpu-cpu | hs | 500 | 4.304 | 2.386 | 3.462 | 3.830 | 2.540 / 2.232 |
| medium x1 | gpu-cpu | fx | 500 | 4.454 | 2.458 | 3.443 | 4.012 | 2.599 / 2.370 |
| medium x1 | gpu-only | bs | 500 | 4.675 | 2.426 | 3.144 | 3.541 | 2.276 / 2.602 |
| medium x1 | gpu-only | hs | 500 | 4.036 | 1.903 | 2.881 | 3.223 | 1.863 / 1.969 |
| medium x1 | gpu-only | fx | 500 | 4.061 | 1.916 | 2.965 | 3.461 | 1.956 / 1.883 |
| medium x1 | competitor | MeshLib 3.2.0.29 | 500 | 6.023 | 2.722 | 3.512 | 4.265 | 2.632 / 2.770 |
| huge x1 | cpu-only | bs | 500 | 10.567 | 6.193 | 9.522 | 10.653 | 6.356 / 5.984 |
| huge x1 | cpu-only | hs | 500 | 10.199 | 6.771 | 10.371 | 13.143 | 7.020 / 6.493 |
| huge x1 | cpu-only | fx | 500 | 9.237 | 5.687 | 8.870 | 10.281 | 5.910 / 5.381 |
| huge x1 | gpu-cpu | bs | 500 | 9.660 | 6.862 | 8.389 | 10.004 | 7.074 / 6.692 |
| huge x1 | gpu-cpu | hs | 500 | 9.209 | 6.097 | 7.370 | 10.342 | 6.236 / 5.958 |
| huge x1 | gpu-cpu | fx | 500 | 9.109 | 6.654 | 8.339 | 10.096 | 6.621 / 6.680 |
| huge x1 | gpu-only | bs | 500 | 7.351 | 5.388 | 7.042 | 8.493 | 5.631 / 5.056 |
| huge x1 | gpu-only | hs | 500 | 6.253 | 4.837 | 6.092 | 6.593 | 4.392 / 5.243 |
| huge x1 | gpu-only | fx | 500 | 7.645 | 4.650 | 5.690 | 6.389 | 4.877 / 4.458 |
| giant x1 | cpu-only | bs | 250 | 22.763 | 17.144 | 29.645 | 51.638 (max) | 16.880 / 18.168 |
| giant x1 | cpu-only | hs | 250 | 23.186 | 16.234 | 25.922 | 54.860 (max) | 16.175 / 16.332 |
| giant x1 | cpu-only | fx | 250 | 23.006 | 15.658 | 25.800 | 44.273 (max) | 16.500 / 14.891 |
| giant x1 | gpu-cpu | bs | 250 | 20.863 | 17.018 | 25.098 | 39.147 (max) | 16.313 / 17.281 |
| giant x1 | gpu-cpu | hs | 250 | 20.984 | 15.939 | 23.205 | 37.379 (max) | 14.579 / 16.966 |
| giant x1 | gpu-cpu | fx | 250 | 18.694 | 14.797 | 21.149 | 46.134 (max) | 14.504 / 15.303 |
| giant x1 | gpu-only | bs | 250 | 16.793 | 9.785 | 11.983 | 24.874 (max) | 9.812 / 9.781 |
| giant x1 | gpu-only | hs | 250 | 16.331 | 8.932 | 11.060 | 28.971 (max) | 8.255 / 9.631 |
| giant x1 | gpu-only | fx | 250 | 16.256 | 9.037 | 13.507 | 22.913 (max) | 9.799 / 8.700 |

| Case | Lane | fx / base (median / p95 / p99) | fx / head (median / p95 / p99) | MeshLib 3.2.0.29 / fx (median / p95 / p99) | cpu-only / lane, fx (median / p95 / p99) |
|---|---|---|---|---|---|
| small x1 | cpu-only | 0.68 / 0.67 / 0.46 | 0.95 / 0.99 / 1.00 | 1.06 / 0.92 / 0.94 | 1.00 / 1.00 / 1.00 |
| small x1 | gpu-cpu | 0.42 / 0.44 / 0.34 | 0.98 / 0.92 / 0.88 | 1.01 / 0.93 / 0.93 | 0.95 / 1.01 / 1.00 |
| small x1 | gpu-only | 0.39 / 0.37 / 0.17 | 1.00 / 0.98 / 1.02 | 1.13 / 1.01 / 1.01 | 1.07 / 1.10 / 1.08 |
| medium x1 | cpu-only | 0.97 / 0.97 / 1.00 | 0.96 / 0.97 / 0.92 | 1.18 / 1.05 / 1.15 | 1.00 / 1.00 / 1.00 |
| medium x1 | gpu-cpu | 0.82 / 0.91 / 0.93 | 1.03 / 0.99 / 1.05 | 1.11 / 1.02 / 1.06 | 0.94 / 0.97 / 0.93 |
| medium x1 | gpu-only | 0.79 / 0.94 / 0.98 | 1.01 / 1.03 / 1.07 | 1.42 / 1.18 / 1.23 | 1.21 / 1.13 / 1.08 |
| huge x1 | cpu-only | 0.92 / 0.93 / 0.97 | 0.84 / 0.86 / 0.78 |  | 1.00 / 1.00 / 1.00 |
| huge x1 | gpu-cpu | 0.97 / 0.99 / 1.01 | 1.09 / 1.13 / 0.98 |  | 0.85 / 1.06 / 1.02 |
| huge x1 | gpu-only | 0.86 / 0.81 / 0.75 | 0.96 / 0.93 / 0.97 |  | 1.22 / 1.56 / 1.61 |
| giant x1 | cpu-only | 0.91 / 0.87 / 0.86 | 0.96 / 1.00 / 0.81 |  | 1.00 / 1.00 / 1.00 |
| giant x1 | gpu-cpu | 0.87 / 0.84 / 1.18 | 0.93 / 0.91 / 1.23 |  | 1.06 / 1.22 / 0.96 |
| giant x1 | gpu-only | 0.92 / 1.13 / 0.92 | 1.01 / 1.22 / 0.79 |  | 1.73 / 1.91 / 1.93 |

| Case | Lane | Binary | n | one-hit | median | p95 | p99 | round medians |
|---|---|---|---|---|---|---|---|---|
| small x10 | cpu-only | bs | 100 | 34.619 | 31.324 | 45.142 | 66.303 (max) | 31.774 / 29.565 |
| small x10 | cpu-only | hs | 100 | 24.001 | 21.853 | 29.468 | 34.462 (max) | 22.066 / 21.288 |
| small x10 | cpu-only | fx | 100 | 22.762 | 23.977 | 31.398 | 33.310 (max) | 24.697 / 20.929 |
| small x10 | gpu-cpu | bs | 100 | 54.853 | 49.819 | 62.500 | 78.784 (max) | 49.819 / 48.910 |
| small x10 | gpu-cpu | hs | 100 | 24.350 | 21.417 | 24.473 | 27.631 (max) | 22.350 / 20.462 |
| small x10 | gpu-cpu | fx | 100 | 25.189 | 21.175 | 24.534 | 27.330 (max) | 20.676 / 21.427 |
| small x10 | gpu-only | bs | 100 | 51.910 | 46.199 | 58.225 | 69.968 (max) | 45.759 / 46.864 |
| small x10 | gpu-only | hs | 100 | 22.942 | 20.174 | 25.368 | 39.978 (max) | 19.294 / 20.988 |
| small x10 | gpu-only | fx | 100 | 23.689 | 18.861 | 22.068 | 38.727 (max) | 18.977 / 18.584 |
| medium x10 | cpu-only | bs | 100 | 30.169 | 26.101 | 30.692 | 38.264 (max) | 25.739 / 26.631 |
| medium x10 | cpu-only | hs | 100 | 28.483 | 26.821 | 31.962 | 43.543 (max) | 26.908 / 26.363 |
| medium x10 | cpu-only | fx | 100 | 28.583 | 25.184 | 29.928 | 37.087 (max) | 26.496 / 24.422 |
| medium x10 | gpu-cpu | bs | 100 | 33.287 | 30.631 | 35.763 | 43.906 (max) | 30.266 / 30.830 |
| medium x10 | gpu-cpu | hs | 100 | 30.457 | 25.482 | 29.039 | 35.574 (max) | 26.288 / 24.769 |
| medium x10 | gpu-cpu | fx | 100 | 32.531 | 26.611 | 33.183 | 37.148 (max) | 26.543 / 26.634 |
| medium x10 | gpu-only | bs | 100 | 29.465 | 25.267 | 27.872 | 40.361 (max) | 26.096 / 24.451 |
| medium x10 | gpu-only | hs | 100 | 23.855 | 21.978 | 25.912 | 28.066 (max) | 20.704 / 23.569 |
| medium x10 | gpu-only | fx | 100 | 24.745 | 21.768 | 23.863 | 25.494 (max) | 22.790 / 20.719 |
| huge x10 | cpu-only | bs | 60 | 73.209 | 72.793 | 100.0 | 112.6 (max) | 70.032 / 81.066 |
| huge x10 | cpu-only | hs | 60 | 69.724 | 65.879 | 81.530 | 96.574 (max) | 60.816 / 68.079 |
| huge x10 | cpu-only | fx | 60 | 75.426 | 67.688 | 89.527 | 94.760 (max) | 72.302 / 64.140 |
| huge x10 | gpu-cpu | bs | 60 | 74.462 | 75.295 | 96.336 | 117.3 (max) | 77.078 / 74.798 |
| huge x10 | gpu-cpu | hs | 60 | 71.526 | 68.349 | 88.013 | 102.9 (max) | 64.212 / 70.662 |
| huge x10 | gpu-cpu | fx | 60 | 81.355 | 63.761 | 76.628 | 101.5 (max) | 61.292 / 65.806 |
| huge x10 | gpu-only | bs | 60 | 54.068 | 55.544 | 94.944 | 123.5 (max) | 56.625 / 54.722 |
| huge x10 | gpu-only | hs | 60 | 52.577 | 57.916 | 70.731 | 77.111 (max) | 54.627 / 59.845 |
| huge x10 | gpu-only | fx | 60 | 47.907 | 46.952 | 59.688 | 64.424 (max) | 44.783 / 48.987 |
| giant x10 | cpu-only | bs | 40 | 184.4 | 175.5 | 223.9 | 258.3 (max) | 166.9 / 178.0 |
| giant x10 | cpu-only | hs | 40 | 172.3 | 163.9 | 231.2 | 246.3 (max) | 163.9 / 161.2 |
| giant x10 | cpu-only | fx | 40 | 181.3 | 166.2 | 222.3 | 257.3 (max) | 169.4 / 160.4 |
| giant x10 | gpu-cpu | bs | 40 | 173.4 | 177.9 | 252.7 | 260.4 (max) | 175.8 / 180.0 |
| giant x10 | gpu-cpu | hs | 40 | 158.9 | 157.5 | 219.0 | 238.2 (max) | 164.2 / 154.7 |
| giant x10 | gpu-cpu | fx | 40 | 167.0 | 160.5 | 247.1 | 252.1 (max) | 161.4 / 159.6 |
| giant x10 | gpu-only | bs | 40 | 105.9 | 100.0 | 119.6 | 129.5 (max) | 97.304 / 100.5 |
| giant x10 | gpu-only | hs | 40 | 107.1 | 90.168 | 112.8 | 120.3 (max) | 93.545 / 86.178 |
| giant x10 | gpu-only | fx | 40 | 103.5 | 88.543 | 111.2 | 113.1 (max) | 84.278 / 91.259 |

| Case | Lane | fx / base (median / p95 / p99) | fx / head (median / p95 / p99) | MeshLib 3.2.0.29 / fx (median / p95 / p99) | cpu-only / lane, fx (median / p95 / p99) |
|---|---|---|---|---|---|
| small x10 | cpu-only | 0.77 / 0.70 / 0.50 | 1.10 / 1.07 / 0.97 |  | 1.00 / 1.00 / 1.00 |
| small x10 | gpu-cpu | 0.43 / 0.39 / 0.35 | 0.99 / 1.00 / 0.99 |  | 1.13 / 1.28 / 1.22 |
| small x10 | gpu-only | 0.41 / 0.38 / 0.55 | 0.93 / 0.87 / 0.97 |  | 1.27 / 1.42 / 0.86 |
| medium x10 | cpu-only | 0.96 / 0.98 / 0.97 | 0.94 / 0.94 / 0.85 |  | 1.00 / 1.00 / 1.00 |
| medium x10 | gpu-cpu | 0.87 / 0.93 / 0.85 | 1.04 / 1.14 / 1.04 |  | 0.95 / 0.90 / 1.00 |
| medium x10 | gpu-only | 0.86 / 0.86 / 0.63 | 0.99 / 0.92 / 0.91 |  | 1.16 / 1.25 / 1.45 |
| huge x10 | cpu-only | 0.93 / 0.89 / 0.84 | 1.03 / 1.10 / 0.98 |  | 1.00 / 1.00 / 1.00 |
| huge x10 | gpu-cpu | 0.85 / 0.80 / 0.87 | 0.93 / 0.87 / 0.99 |  | 1.06 / 1.17 / 0.93 |
| huge x10 | gpu-only | 0.85 / 0.63 / 0.52 | 0.81 / 0.84 / 0.84 |  | 1.44 / 1.50 / 1.47 |
| giant x10 | cpu-only | 0.95 / 0.99 / 1.00 | 1.01 / 0.96 / 1.04 |  | 1.00 / 1.00 / 1.00 |
| giant x10 | gpu-cpu | 0.90 / 0.98 / 0.97 | 1.02 / 1.13 / 1.06 |  | 1.04 / 0.90 / 1.02 |
| giant x10 | gpu-only | 0.89 / 0.93 / 0.87 | 0.98 / 0.99 / 0.94 |  | 1.88 / 2.00 / 2.27 |

The four-round recheck (`ab/e7`, ABBA order) of the cells where the two-round holds `e2`-`e6` showed the fix slower than 484042e0:

| Case | Lane | Binary | n | one-hit | median | p95 | p99 | round medians |
|---|---|---|---|---|---|---|---|---|
| huge x1 | gpu-cpu | hs | 1000 | 8.899 | 7.119 | 9.292 | 13.777 | 7.125 / 7.608 / 6.747 / 6.963 |
| huge x1 | gpu-cpu | fx | 1000 | 9.406 | 6.514 | 8.606 | 10.958 | 6.724 / 6.469 / 6.816 / 6.124 |
| giant x1 | gpu-only | hs | 250 | 25.916 | 10.012 | 13.157 | 23.894 (max) | 10.738 / 9.223 |
| giant x1 | gpu-only | fx | 250 | 18.255 | 10.021 | 11.567 | 24.867 (max) | 9.764 / 10.281 |
| small x10 | cpu-only | hs | 200 | 25.299 | 22.370 | 28.677 | 36.801 (max) | 22.505 / 22.724 / 21.641 / 24.330 |
| small x10 | cpu-only | fx | 200 | 25.993 | 22.943 | 27.232 | 30.620 (max) | 24.123 / 21.437 / 23.489 / 23.491 |
| medium x10 | gpu-cpu | hs | 200 | 34.733 | 32.041 | 42.282 | 60.920 (max) | 30.307 / 34.682 / 32.169 / 32.128 |
| medium x10 | gpu-cpu | fx | 200 | 33.006 | 29.579 | 35.928 | 48.967 (max) | 28.686 / 31.115 / 29.696 / 29.131 |

| Case | Lane | fx / base (median / p95 / p99) | fx / head (median / p95 / p99) | MeshLib 3.2.0.29 / fx (median / p95 / p99) | cpu-only / lane, fx (median / p95 / p99) |
|---|---|---|---|---|---|
| huge x1 | gpu-cpu |  | 0.92 / 0.93 / 0.80 |  |  |
| giant x1 | gpu-only |  | 1.00 / 0.88 / 1.04 |  |  |
| small x10 | cpu-only |  | 1.03 / 0.95 / 0.83 |  | 1.00 / 1.00 / 1.00 |
| medium x10 | gpu-cpu |  | 0.92 / 0.85 / 0.80 |  |  |

### The small-scale and large-scale rows (`CRATER_SCREEN_MODEL_SCALE`)

The screen keeps these rows: `CRATER_SCREEN_MODEL_SCALE` scales the
fixture and every pose. At 1e-3 the base and 484042e0 take 32 to 37 ms per
Small call in every lane (the 29-million-pair envelope); the fix takes 2.1
to 2.6 ms, as at unit scale. At 1e3 all three are as at unit scale. At
1e-6 and 1e6 (fix only; the base's 1e-6 envelope would not fit in memory)
Small and Medium run 3.1 to 4.1 ms (medians, a loaded hold, against
1.7 to 2.5 ms at unit scale in quieter holds), with the same pair counts
as at unit scale (table above): no |A| x |B| work at either end.
The Medium 1e3 tails of the GPU lanes come from round 1 of that hold,
which was disturbed for 484042e0 and the fix alike (round medians 6.6 and
3.7 ms against 2.5 ms in round 2).

| Case | Lane | Binary | n | one-hit | median | p95 | p99 | round medians |
|---|---|---|---|---|---|---|---|---|
| small x1 | cpu-only | fx (SCREEN_MODEL_SCALE=0.000001) | 240 | 5.054 | 3.131 | 4.170 | 6.702 (max) | 3.131 / 3.130 |
| small x1 | gpu-cpu | fx (SCREEN_MODEL_SCALE=0.000001) | 240 | 4.662 | 3.060 | 4.038 | 5.352 (max) | 3.276 / 2.904 |
| small x1 | gpu-only | fx (SCREEN_MODEL_SCALE=0.000001) | 240 | 7.824 | 3.739 | 5.321 | 11.317 (max) | 3.913 / 3.587 |
| small x1 | cpu-only | bs (SCREEN_MODEL_SCALE=0.001) | 60 | 7.309 | 33.795 | 43.981 | 73.225 (max) | 32.909 / 34.413 |
| small x1 | cpu-only | hs (SCREEN_MODEL_SCALE=0.001) | 60 | 4.381 | 32.262 | 39.771 | 106.8 (max) | 33.232 / 30.951 |
| small x1 | cpu-only | fx (SCREEN_MODEL_SCALE=0.001) | 60 | 4.485 | 2.573 | 3.599 | 4.063 (max) | 2.794 / 2.318 |
| small x1 | gpu-cpu | bs (SCREEN_MODEL_SCALE=0.001) | 60 | 8.081 | 37.424 | 43.024 | 46.786 (max) | 39.355 / 36.940 |
| small x1 | gpu-cpu | hs (SCREEN_MODEL_SCALE=0.001) | 60 | 4.647 | 32.247 | 39.052 | 52.321 (max) | 32.247 / 32.061 |
| small x1 | gpu-cpu | fx (SCREEN_MODEL_SCALE=0.001) | 60 | 4.513 | 2.488 | 3.334 | 3.665 (max) | 2.412 / 2.506 |
| small x1 | gpu-only | bs (SCREEN_MODEL_SCALE=0.001) | 60 | 7.404 | 36.917 | 41.363 | 44.827 (max) | 38.488 / 35.595 |
| small x1 | gpu-only | hs (SCREEN_MODEL_SCALE=0.001) | 60 | 4.066 | 31.791 | 37.896 | 61.521 (max) | 31.844 / 31.765 |
| small x1 | gpu-only | fx (SCREEN_MODEL_SCALE=0.001) | 60 | 3.908 | 2.140 | 3.138 | 3.548 (max) | 2.309 / 1.863 |
| small x1 | cpu-only | bs (SCREEN_MODEL_SCALE=1000) | 500 | 5.787 | 3.234 | 5.523 | 8.420 | 3.367 / 3.087 |
| small x1 | cpu-only | hs (SCREEN_MODEL_SCALE=1000) | 500 | 3.956 | 2.221 | 3.203 | 3.913 | 2.345 / 2.105 |
| small x1 | cpu-only | fx (SCREEN_MODEL_SCALE=1000) | 500 | 4.411 | 2.229 | 3.233 | 3.881 | 2.129 / 2.319 |
| small x1 | gpu-cpu | bs (SCREEN_MODEL_SCALE=1000) | 500 | 7.126 | 5.163 | 7.072 | 11.088 | 5.093 / 5.456 |
| small x1 | gpu-cpu | hs (SCREEN_MODEL_SCALE=1000) | 500 | 4.904 | 2.238 | 3.198 | 3.857 | 2.257 / 2.215 |
| small x1 | gpu-cpu | fx (SCREEN_MODEL_SCALE=1000) | 500 | 4.205 | 2.188 | 3.127 | 3.937 | 2.309 / 2.117 |
| small x1 | gpu-only | bs (SCREEN_MODEL_SCALE=1000) | 500 | 7.919 | 4.471 | 6.257 | 9.081 | 4.471 / 4.457 |
| small x1 | gpu-only | hs (SCREEN_MODEL_SCALE=1000) | 500 | 4.170 | 1.832 | 2.694 | 3.075 | 1.753 / 1.905 |
| small x1 | gpu-only | fx (SCREEN_MODEL_SCALE=1000) | 500 | 4.130 | 2.035 | 3.112 | 3.728 | 1.796 / 2.227 |
| small x1 | cpu-only | fx (SCREEN_MODEL_SCALE=1000000) | 240 | 5.200 | 3.111 | 3.935 | 4.696 (max) | 3.158 / 3.007 |
| small x1 | gpu-cpu | fx (SCREEN_MODEL_SCALE=1000000) | 240 | 5.312 | 3.143 | 4.170 | 5.384 (max) | 3.152 / 3.141 |
| small x1 | gpu-only | fx (SCREEN_MODEL_SCALE=1000000) | 240 | 5.139 | 3.638 | 5.298 | 9.776 (max) | 3.635 / 3.642 |
| medium x1 | cpu-only | fx (SCREEN_MODEL_SCALE=0.000001) | 240 | 5.742 | 4.143 | 5.193 | 6.416 (max) | 4.340 / 3.831 |
| medium x1 | gpu-cpu | fx (SCREEN_MODEL_SCALE=0.000001) | 240 | 6.982 | 4.143 | 5.239 | 6.461 (max) | 3.947 / 4.237 |
| medium x1 | gpu-only | fx (SCREEN_MODEL_SCALE=0.000001) | 240 | 6.091 | 3.797 | 5.783 | 9.846 (max) | 4.034 / 3.629 |
| medium x1 | cpu-only | fx (SCREEN_MODEL_SCALE=0.001) | 500 | 5.341 | 2.997 | 4.125 | 4.633 | 2.971 / 3.006 |
| medium x1 | gpu-cpu | fx (SCREEN_MODEL_SCALE=0.001) | 500 | 5.963 | 2.788 | 3.879 | 4.444 | 2.828 / 2.719 |
| medium x1 | gpu-only | fx (SCREEN_MODEL_SCALE=0.001) | 500 | 4.579 | 2.407 | 3.565 | 4.008 | 2.414 / 2.393 |
| medium x1 | cpu-only | bs (SCREEN_MODEL_SCALE=1000) | 500 | 5.071 | 2.846 | 3.894 | 4.145 | 2.884 / 2.807 |
| medium x1 | cpu-only | hs (SCREEN_MODEL_SCALE=1000) | 500 | 4.441 | 2.786 | 3.926 | 4.412 | 2.938 / 2.566 |
| medium x1 | cpu-only | fx (SCREEN_MODEL_SCALE=1000) | 500 | 4.762 | 2.686 | 3.896 | 4.319 | 2.508 / 2.785 |
| medium x1 | gpu-cpu | bs (SCREEN_MODEL_SCALE=1000) | 500 | 5.037 | 3.290 | 3.901 | 4.317 | 3.146 / 3.416 |
| medium x1 | gpu-cpu | hs (SCREEN_MODEL_SCALE=1000) | 500 | 4.634 | 2.724 | 3.780 | 4.198 | 2.694 / 2.744 |
| medium x1 | gpu-cpu | fx (SCREEN_MODEL_SCALE=1000) | 500 | 4.708 | 2.726 | 3.972 | 11.261 | 2.458 / 2.884 |
| medium x1 | gpu-only | bs (SCREEN_MODEL_SCALE=1000) | 500 | 5.328 | 2.926 | 3.735 | 4.682 | 2.989 / 2.840 |
| medium x1 | gpu-only | hs (SCREEN_MODEL_SCALE=1000) | 500 | 4.804 | 3.419 | 17.808 | 25.743 | 6.646 / 2.552 |
| medium x1 | gpu-only | fx (SCREEN_MODEL_SCALE=1000) | 500 | 4.492 | 2.868 | 10.405 | 16.801 | 3.724 / 2.504 |
| medium x1 | cpu-only | fx (SCREEN_MODEL_SCALE=1000000) | 240 | 5.487 | 4.101 | 5.931 | 8.819 (max) | 4.308 / 4.004 |
| medium x1 | gpu-cpu | fx (SCREEN_MODEL_SCALE=1000000) | 240 | 6.396 | 4.003 | 5.394 | 6.703 (max) | 3.769 / 4.291 |
| medium x1 | gpu-only | fx (SCREEN_MODEL_SCALE=1000000) | 240 | 5.580 | 3.663 | 4.878 | 7.457 (max) | 3.655 / 3.697 |

| Case | Lane | fx / base (median / p95 / p99) | fx / head (median / p95 / p99) | MeshLib 3.2.0.29 / fx (median / p95 / p99) | cpu-only / lane, fx (median / p95 / p99) |
|---|---|---|---|---|---|
| small x1 (SCREEN_MODEL_SCALE=0.000001) | cpu-only |  |  |  | 1.00 / 1.00 / 1.00 |
| small x1 (SCREEN_MODEL_SCALE=0.000001) | gpu-cpu |  |  |  | 1.02 / 1.03 / 1.25 |
| small x1 (SCREEN_MODEL_SCALE=0.000001) | gpu-only |  |  |  | 0.84 / 0.78 / 0.59 |
| small x1 (SCREEN_MODEL_SCALE=0.001) | cpu-only | 0.08 / 0.08 / 0.06 | 0.08 / 0.09 / 0.04 |  | 1.00 / 1.00 / 1.00 |
| small x1 (SCREEN_MODEL_SCALE=0.001) | gpu-cpu | 0.07 / 0.08 / 0.08 | 0.08 / 0.09 / 0.07 |  | 1.03 / 1.08 / 1.11 |
| small x1 (SCREEN_MODEL_SCALE=0.001) | gpu-only | 0.06 / 0.08 / 0.08 | 0.07 / 0.08 / 0.06 |  | 1.20 / 1.15 / 1.15 |
| small x1 (SCREEN_MODEL_SCALE=1000) | cpu-only | 0.69 / 0.59 / 0.46 | 1.00 / 1.01 / 0.99 |  | 1.00 / 1.00 / 1.00 |
| small x1 (SCREEN_MODEL_SCALE=1000) | gpu-cpu | 0.42 / 0.44 / 0.36 | 0.98 / 0.98 / 1.02 |  | 1.02 / 1.03 / 0.99 |
| small x1 (SCREEN_MODEL_SCALE=1000) | gpu-only | 0.46 / 0.50 / 0.41 | 1.11 / 1.15 / 1.21 |  | 1.10 / 1.04 / 1.04 |
| small x1 (SCREEN_MODEL_SCALE=1000000) | cpu-only |  |  |  | 1.00 / 1.00 / 1.00 |
| small x1 (SCREEN_MODEL_SCALE=1000000) | gpu-cpu |  |  |  | 0.99 / 0.94 / 0.87 |
| small x1 (SCREEN_MODEL_SCALE=1000000) | gpu-only |  |  |  | 0.86 / 0.74 / 0.48 |
| medium x1 (SCREEN_MODEL_SCALE=0.000001) | cpu-only |  |  |  | 1.00 / 1.00 / 1.00 |
| medium x1 (SCREEN_MODEL_SCALE=0.000001) | gpu-cpu |  |  |  | 1.00 / 0.99 / 0.99 |
| medium x1 (SCREEN_MODEL_SCALE=0.000001) | gpu-only |  |  |  | 1.09 / 0.90 / 0.65 |
| medium x1 (SCREEN_MODEL_SCALE=0.001) | cpu-only |  |  |  | 1.00 / 1.00 / 1.00 |
| medium x1 (SCREEN_MODEL_SCALE=0.001) | gpu-cpu |  |  |  | 1.08 / 1.06 / 1.04 |
| medium x1 (SCREEN_MODEL_SCALE=0.001) | gpu-only |  |  |  | 1.24 / 1.16 / 1.16 |
| medium x1 (SCREEN_MODEL_SCALE=1000) | cpu-only | 0.94 / 1.00 / 1.04 | 0.96 / 0.99 / 0.98 |  | 1.00 / 1.00 / 1.00 |
| medium x1 (SCREEN_MODEL_SCALE=1000) | gpu-cpu | 0.83 / 1.02 / 2.61 | 1.00 / 1.05 / 2.68 |  | 0.99 / 0.98 / 0.38 |
| medium x1 (SCREEN_MODEL_SCALE=1000) | gpu-only | 0.98 / 2.79 / 3.59 | 0.84 / 0.58 / 0.65 |  | 0.94 / 0.37 / 0.26 |
| medium x1 (SCREEN_MODEL_SCALE=1000000) | cpu-only |  |  |  | 1.00 / 1.00 / 1.00 |
| medium x1 (SCREEN_MODEL_SCALE=1000000) | gpu-cpu |  |  |  | 1.02 / 1.10 / 1.32 |
| medium x1 (SCREEN_MODEL_SCALE=1000000) | gpu-only |  |  |  | 1.12 / 1.22 / 1.18 |

### Other absolute thresholds seen (not changed here)

- `surface_pairs_compact.wgsl` and its host replica in `gpu.rs`
  (`filter_surface_candidate_envelope`, the contact screen): bounds
  tolerance `(1 + magnitude) * 4 eps`, contact epsilon
  `normal_length * (1e-5 + ...)`. Absolute for models below unit size; now
  bounded by the 16-pairs-per-triangle fallback for exact plans, but a
  non-exact (legacy) plan of a tiny model still gets nearly every pair.
- `exact_surface.rs` `exact_parity`: the world-space culling box of a BVH
  node is inflated by `4 |M| (1 + |p|) 9.6e-7`, so for a model far below
  unit size the parity rays cull less (slower, never wrong).
- `engine.rs` `certified_topology_matches_full_audit`: the volume
  comparison floors its scale at 1.0 (a looser relative tolerance for tiny
  volumes).
- `oriented_bounds.rs` (Jacobi sweeps, lines about 1676 and its reference
  copy) and `registration.rs` (about line 4531): the stopping test floors
  the diagonal scale at 1.0, so it turns absolute for covariances far below
  one (extents below about 1e-7); `registration.rs` about line 3882 floors
  the rigid-transform validation tolerance the same way.

## 24. Round two: candidate envelope gathered ahead, vertex-channel lanes, explicit pass switch (2026-11-16, wave 14 resume, branch `gpu-w14r/exactbool-round2`)

Round two builds on the scale fix (Section 23, merged with 2e1ad842) and
closes the follow-ups from the exactness review of that range. The goal was
the Small tails, where cpu-only and gpu-cpu p95/p99 still trailed MeshLib
3.2.0.29. Raw data: `benchmarks/results/2026-11-16-windows-w14r-exactbool-round2/`.
All timings were taken on the shared Windows host (RTX 4090, PCIe Gen1 x16).
Every hold was interleaved: variants alternate inside a round, and the
order reverses between rounds. Medians, p95 and p99 are in ms; p99 is
labelled "max" below 500 samples.

Commits on `gpu-w14r/exactbool-round2` (base 2e1ad842):

| Commit | Change |
|---|---|
| eb70907d | Envelope gathered ahead, lazy medium cluster graph, fast-cutter rule (the round-two experiment as measured, "r5") |
| 3ce90fa6 | Follow-ups: the vertex-channel GPU lanes equal the CPU lane, the explicit GPU pass switch wins, refusal counters and tests |
| 921b021e | Boolean screen: `CRATER_SCREEN_VERTEX_NORMALS` runs the vertex-channel path |
| ce9d450f | Drop the lazy cluster graph (rejected below); the kept round two, "r6" |
| eb2a3aa5 | Scale sweep test: no default-lane check under the forced GPU pass (gate fix) |
| this commit | This section and its evidence |

### Kept

1. **Candidate envelope gathered ahead** (`Engine::exact_surface_candidate_pairs`,
   `CandidateEnvelope::pose_ahead` / `gather_at`, native only). Once a
   translating cutter has used more than half of its envelope's reach, a
   pool task gathers the next envelope half a reach further along the
   drift. It uses the same radius, usefulness test and pair budget as the
   inline gathering (Section 23), and a refused gathering is not retried for
   the same envelope. The call that would have rebuilt the envelope inline
   adopts the prepared one if it covers the pose; otherwise it gathers its
   own, as before. Every envelope passes the same coverage test
   (`d + 2 s <= slack`), so a call's touching pairs and its plan are
   unchanged. The Small tails came from these inline rebuilds, which hit
   every 5 to 6 poses. `CRATER_EXACT_ENVELOPE_AHEAD=0` restores the
   inline gathering (A/B switch).
2. **Candidate source by size and cutter speed** (`gpu.rs`). The native GPU
   lanes' exact plans now take the CPU broad phase up to 49,152 triangles
   (was 16,384). The measurement used a cutter that outruns its envelope on
   every call: the CPU broad phase won at 31,360 triangles (2.6 against
   3.9 ms per call), and the GPU pass won at 60,800 (2.9 against 3.6 ms).
   From 49,152 to 131,071 triangles, a translating cutter keeps the CPU
   broad phase only while it moves at most half the envelope radius per
   call. A faster cutter would rebuild its envelope on every call, so it
   keeps the GPU pair pass, with the CPU broad phase as the pass's fallback.
   (Review note: the rule is applied after the explicit switch, so it also
   overrides `gpu_surface_cpu_candidates(true)` and
   `BOOLCOMPUTE_SURFACE_CPU_CANDIDATES=1`. From 49,152 triangles, a cutter
   that moves more than half the radius per call runs the GPU pair pass even
   under that switch, including above 131,071 triangles. The builder's doc
   ("`true` always takes the CPU broad phase") no longer holds. The outputs
   are unchanged; the review probe saw a nonzero pair-pass peak under `=1`
   at 49,152, 49,160, 131,064, 131,072 and 131,078 triangles.)
3. **Vertex-channel lanes equal the CPU lane** (review follow-ups a and b).
   Meshes with vertex channels run the legacy Surface plan, not the exact
   one (`exact_surface_applies`). In that plan every candidate triangle is a
   barrier, so the output order follows the candidate set.
   - Before (base 06097e14 and 2e1ad842): `surface_boolean_gpu` took the GPU
     pair pass with its absolute bounds tolerance. Below unit size the pass
     reported more candidates than the CPU traversal, peaking at 437,898
     pairs for 4,192 triangles at 1e-6. The GPU lanes then differed bit-wise
     from cpu-only at 1e-3 to 1e-6. A probe confirmed this at the base:
     `vertex-channel/probes/vc-base.log`. The review probe found the same
     difference at unit scale on dev ae0659f2. With a 4,096-triangle uv
     sphere cutter in a deformed sphere, the GPU lanes differed from
     cpu-only on 38 of 150 poses at 49,146 triangles and on 2 of 150 at
     131,078. Round two makes them equal. These are the only output hashes
     of the probe that changed against dev.
   - Now the lane takes the CPU lane's candidates
     (`overlapping_triangle_pairs`, sorted), so it equals cpu-only bit for
     bit at every scale.
   - The preview plan declines vertex channels, so
     `prepare_surface_preview_instances` no longer runs a pair pass whose
     pairs it would discard.
   - With the explicit switch (item 4), the lane still runs the GPU pass,
     and the pass's pair budget hands over to the same CPU candidates.
   - Test `vertex_channel_gpu_lanes_equal_the_cpu_lane_at_every_scale`
     (scales 2^-20, 1e-6, 1e-3, 1, 1e3) checks bitwise equality and equal
     attributes, a pair-pass peak of zero by default, and with the switch,
     a peak within budget and a recorded over-budget refusal below 1e-4.
4. **The explicit switch wins** (follow-up c).
   `gpu_surface_cpu_candidates(false)` and `BOOLCOMPUTE_SURFACE_CPU_CANDIDATES=0`
   now run the GPU pair pass even where `surface_pair_pass_too_loose`
   would skip it. Only the pass's pair budget still sends a plan to the CPU
   broad phase. The default is unchanged. This holds for the `false`
   direction only. The `true` direction does not win against the
   fast-cutter rule (item 2).
5. **The pass's refusals are counted and tested** (follow-up d).
   `surface_pair_pass_refusals()` (doc-hidden) counts three cases:
   - a wide pass over budget that reran as the plain pass;
   - a plain pass over 16 pairs per triangle that took the CPU broad phase;
   - a pass skipped as too loose.

   The tests that reach the first two:
   - `gpu_wide_pass_over_its_budget_reruns_as_the_plain_pass` uses 40
     stacked 16x16 grid slabs with a cutter crossing the top one.
   - The forced scale sweep, where over-budget refusals happen exactly
     below 1e-4.

### Rejected: the lazy cluster graph of medium meshes

Round two also moved the cluster graph of a 4,096 to 65,535 triangle mesh
from preparation to a pool task started on the mesh's second use. Before
the graph arrives, plans classify with the vertex union; the outputs are
the same either way. It did not pay:

- Preparation plus the first call got slower. Over ten fresh processes
  each (m7), Small cpu-only took 3.86 ms against 3.20 ms for the scale-fix
  head, and Medium cpu-only, gpu-cpu and gpu-only took 5.61, 6.31 and
  5.35 ms against 4.13, 4.28 and 3.40 ms.
- Steady-state medians at Small and Medium were 3 to 7% behind in cpu-only
  and gpu-cpu (s2, s3).

ce9d450f removes it, so medium meshes get the graph at preparation again,
from 4,096 triangles as in Section 22. With it gone, the first call matches
the scale-fix head (q3 below).

### Exactness

- **r5 (eb70907d code) against the base 06097e14**: 3,797 per-pose output
  hashes in 45 cells, all equal (n1 to n6). The cells cover Small, Medium,
  Huge and Giant, x1 and x10, the three lanes, difference, union and
  intersection, and pose stride 64. The comparison of r5 against the
  scale-fix head adds 475 more, all equal.
- **r6 (ce9d450f) against the base**: 3,548 per-pose hashes in 39 cells,
  all equal (p1 to p3, same coverage).
- **Review probe (9346b1a4 against dev ae0659f2)**: 7,200 full-output
  hashes per run, covering:
  - totals of 16,380, 16,384, 49,146, 49,152, 49,160, 131,064, 131,072
    and 131,078 triangles;
  - difference, union and intersection, with and without vertex normals,
    in all three lanes;
  - 50 poses with steps of 0.97 and 1.03 times half the envelope radius,
    alternating, plus repeats, tiny steps, a jump back and a reversal.

  Every exact-plan hash (3,600) equals dev's, by default and under
  `EXACT_ENVELOPE_AHEAD=0` and `SURFACE_CPU_CANDIDATES=1`. Each GPU lane
  equals cpu-only, and every fifth cpu-only pose equals a fresh engine.
  The only changes are the vertex-channel GPU-lane hashes in item 3.
  Under `SURFACE_CPU_CANDIDATES=0`, all 7,200 hashes equal dev's under the
  same switch. The branch merged with dev gives the branch's 7,200 hashes.
  Evidence: `review/probe/` (probe source, `cmp.py` and outputs) and
  `review/gates/` (gates of the merge with dev).
- **Unit tests**:
  - `candidate_envelope_gathered_ahead_gives_the_fresh_result_bit_for_bit`
    runs 360 poses, compares 60 of them against a fresh engine, and checks
    that envelopes are adopted.
  - The vertex-channel and wide-pass tests above.
- **Gates of eb2a3aa5** in its own worktree and target dir. This is
  ce9d450f plus a test fix; the library source is the same.
  - native, webgpu-default and gpu-pass (the pair pass forced): every test
    passes.
  - audit and audit-webgpu-default: everything passes except
    `extreme_scales_and_offsets_are_exact`. It fails the same way on the
    scale-fix head (gates `fix1` of Section 23): a certified-topology report
    that differs from the full audit at extreme scales. Known, not new.
  - wasm32 (`boolcompute --features gpu` and `crater-wasm`): clean
    apart from the existing dead-code warnings.
  - The same gates on 83fdde8c and ce9d450f (`gates/f6`, `gates/r6`) found
    one test defect. Under the gpu-pass gate's
    `BOOLCOMPUTE_SURFACE_CPU_CANDIDATES=0`, every engine runs the GPU pass
    (the explicit switch wins), so the vertex-channel test's check for a
    default lane without a pair pass failed (a peak of 2,928 pairs).
    eb2a3aa5 checks only the explicit-switch part under that switch.

### Small and Medium: r6 against the scale-fix head and MeshLib

Hold q1 (Small) and q2 (Medium) ran four rounds. Small has n = 1,600 per
cell, Medium n = 1,200.

| Case | Lane | Binary | n | one-hit | median | p95 | p99 | round medians |
|---|---|---|---|---|---|---|---|---|
| small x1 | cpu-only | fx | 1600 | 4.376 | 2.358 | 3.526 | 4.148 | 2.838 / 2.260 / 2.335 / 2.138 |
| small x1 | cpu-only | r6 | 1600 | 3.907 | 2.176 | 2.807 | 3.134 | 2.442 / 2.140 / 2.239 / 1.927 |
| small x1 | gpu-cpu | fx | 1600 | 4.136 | 2.349 | 3.309 | 3.899 | 2.564 / 2.210 / 2.416 / 2.168 |
| small x1 | gpu-cpu | r6 | 1600 | 4.063 | 2.223 | 3.037 | 3.514 | 2.244 / 2.600 / 2.160 / 2.038 |
| small x1 | gpu-only | fx | 1600 | 4.531 | 2.120 | 3.076 | 3.528 | 2.125 / 2.146 / 2.131 / 2.072 |
| small x1 | gpu-only | r6 | 1600 | 4.476 | 2.217 | 3.046 | 3.751 | 2.540 / 2.121 / 2.113 / 2.187 |
| small x1 | competitor | MeshLib 3.2.0.29 | 1600 | 5.410 | 2.350 | 3.320 | 4.197 | 2.548 / 2.301 / 2.265 / 2.308 |
| small x1 | cpu-only | r6 (EXACT_ENVELOPE_AHEAD=0) | 1600 | 3.845 | 2.151 | 3.150 | 3.761 | 2.327 / 2.177 / 2.144 / 2.005 |
| small x1 | gpu-cpu | r6 (EXACT_ENVELOPE_AHEAD=0) | 1600 | 4.341 | 2.314 | 3.365 | 3.802 | 2.416 / 2.388 / 2.292 / 2.122 |
| small x1 | gpu-only | r6 (EXACT_ENVELOPE_AHEAD=0) | 1600 | 4.196 | 2.243 | 3.308 | 3.785 | 2.018 / 2.149 / 2.387 / 2.396 |
| medium x1 | cpu-only | fx | 1200 | 4.662 | 2.603 | 3.721 | 4.115 | 2.506 / 2.714 / 2.285 / 2.767 |
| medium x1 | cpu-only | r6 | 1200 | 4.649 | 2.507 | 3.233 | 3.514 | 2.219 / 2.629 / 2.664 / 2.454 |
| medium x1 | gpu-cpu | fx | 1200 | 4.555 | 2.638 | 3.702 | 4.216 | 2.868 / 2.407 / 2.542 / 2.639 |
| medium x1 | gpu-cpu | r6 | 1200 | 4.701 | 2.624 | 3.329 | 3.726 | 2.367 / 2.620 / 2.738 / 2.729 |
| medium x1 | gpu-only | fx | 1200 | 4.350 | 2.117 | 3.186 | 3.445 | 2.094 / 2.133 / 2.085 / 2.177 |
| medium x1 | gpu-only | r6 | 1200 | 4.100 | 2.134 | 2.755 | 3.062 | 1.973 / 2.256 / 2.347 / 1.986 |
| medium x1 | competitor | MeshLib 3.2.0.29 | 1200 | 6.355 | 2.855 | 3.561 | 4.284 | 2.896 / 2.898 / 2.720 / 2.897 |
| medium x1 | cpu-only | r6 (EXACT_ENVELOPE_AHEAD=0) | 1200 | 4.159 | 2.447 | 3.429 | 3.776 | 2.372 / 2.413 / 2.523 / 2.489 |
| medium x1 | gpu-cpu | r6 (EXACT_ENVELOPE_AHEAD=0) | 1200 | 4.534 | 2.404 | 3.488 | 3.807 | 2.332 / 2.312 / 2.497 / 2.466 |
| medium x1 | gpu-only | r6 (EXACT_ENVELOPE_AHEAD=0) | 1200 | 4.229 | 2.095 | 3.140 | 3.506 | 2.087 / 2.111 / 2.047 / 2.132 |

| Case | Lane | r6 / fx (median / p95 / p99) | r6 without ahead / fx | MeshLib 3.2.0.29 / r6 | MeshLib / fx |
|---|---|---|---|---|---|
| small x1 | cpu-only | 0.92 / 0.80 / 0.76 | 0.91 / 0.89 / 0.91 | 1.08 / 1.18 / 1.34 | 1.00 / 0.94 / 1.01 |
| small x1 | gpu-cpu | 0.95 / 0.92 / 0.90 | 0.99 / 1.02 / 0.98 | 1.06 / 1.09 / 1.19 | 1.00 / 1.00 / 1.08 |
| small x1 | gpu-only | 1.05 / 0.99 / 1.06 | 1.06 / 1.08 / 1.07 | 1.06 / 1.09 / 1.12 | 1.11 / 1.08 / 1.19 |
| medium x1 | cpu-only | 0.96 / 0.87 / 0.85 | 0.94 / 0.92 / 0.92 | 1.14 / 1.10 / 1.22 | 1.10 / 0.96 / 1.04 |
| medium x1 | gpu-cpu | 0.99 / 0.90 / 0.88 | 0.91 / 0.94 / 0.90 | 1.09 / 1.07 / 1.15 | 1.08 / 0.96 / 1.02 |
| medium x1 | gpu-only | 1.01 / 0.86 / 0.89 | 0.99 / 0.99 / 1.02 | 1.34 / 1.29 / 1.40 | 1.35 / 1.12 / 1.24 |

In the same hold, r6 is ahead of MeshLib 3.2.0.29 in every lane at Small
and Medium on median, p95 and p99: by 6 to 34% at the median and 7 to 40%
in the tails. The scale-fix head alone was level with MeshLib on Small
cpu-only and gpu-cpu (ratios 0.94 to 1.08). The gathering ahead accounts
for the tail gain: with `CRATER_EXACT_ENVELOPE_AHEAD=0`, r6's Small
cpu-only p95/p99 rise from 2.81/3.13 to 3.15/3.76 ms.

At Small gpu-only, r6 is level with the scale-fix head (1.05 / 0.99 /
1.06). Across the earlier holds this lane moved both ways (s1: 0.92 / 0.81
/ 0.76 for r5; s2: 1.04 / 0.91 / 0.98), so it is reported as unchanged.

The earlier holds of the same question disagree in places, mainly on
Small p99. In s1, r5 (with the lazy graph) had a Small cpu-only p99 of
4.40 against 3.93. They are kept in the evidence folder (`ab/s1` to `s3`,
`m1` to `m9`). q1 and q2 are the holds of the kept code.

The broad holds m1 to m9 measured r5, which still had the lazy cluster
graph, against fx. Several of their cells went against round two, and not
only on Small p99:
- Small x1 gpu-cpu median 2.384 against 2.185 ms. That put r5 behind
  MeshLib 3.2.0.29 (2.332) on that cell.
- Small x1 at pose stride 64 (one round, n = 250): cpu-only median 4.270
  against 3.611 and gpu-only 4.337 against 3.538.
- Huge x1 gpu-cpu median 10.00 against 8.78, p99 23.9 against 18.7.
- Medium x10 gpu-cpu median 39.7 against 30.1, p95 133.3 against 41.5. One
  of the two rounds had a median of 61.6.

r6 was measured only at x1 with the default pose stride (q1 to q5). The x10
cells and the stride-64 cells were not measured again for the kept code.
The claim that r6 is ahead of MeshLib rests on the single hold q1/q2. At
the median, the margin is 6% at Small gpu-cpu and gpu-only.

(Review addition, `tables/tab-r2-m1236.md` and `tab-r2-m4589.md`.)

### Preparation plus first call (q3, fresh process per sample)

| Case | Lane | fx | r6 |
|---|---|---|---|
| small x1 | cpu-only (10) | 3.02 | 2.91 |
| medium x1 | cpu-only (10) | 3.61 | 3.63 |
| medium x1 | gpu-cpu (6) | 3.77 | 3.78 |
| medium x1 | gpu-only (6) | 3.16 | 3.38 |

### Huge and Giant (q4, q5; two rounds)

| Case | Lane | fx median / p95 / p99 | r6 median / p95 / p99 |
|---|---|---|---|
| huge x1 | cpu-only | 5.51 / 8.54 / 9.88 | 5.68 / 7.45 / 8.33 |
| huge x1 | gpu-cpu | 5.47 / 6.47 / 7.39 | 5.62 / 6.86 / 8.11 |
| huge x1 | gpu-only | 4.14 / 5.55 / 6.78 | 4.03 / 5.19 / 5.70 |
| giant x1 | cpu-only | 17.63 / 28.95 / 58.35 (max) | 15.55 / 22.93 / 50.89 (max) |
| giant x1 | gpu-cpu | 15.00 / 21.43 / 37.08 (max) | 15.90 / 22.22 / 37.64 (max) |
| giant x1 | gpu-only | 8.11 / 9.27 / 20.97 (max) | 8.21 / 11.01 / 23.27 (max) |

The medians are within the spread of the two rounds (for example, Giant
cpu-only rounds 13.6 / 16.5 against 16.8 / 18.6), so there is no change at
the median at Huge or Giant. The tails moved both ways:
- Better: Huge cpu-only p95/p99 and Giant cpu-only p95.
- Worse: Huge gpu-cpu p95/p99 by 6% and 10% (6.47 / 7.39 to 6.86 / 8.11),
  and Giant gpu-only p95 by 19% (9.27 to 11.01).

With two rounds of 250 to 500 samples, these tail changes are not
established either way.

### Vertex-channel lanes: the cost of the CPU candidates

Hold v1 (Huge, n = 200) and v2 (Giant, n = 64) compared the base
06097e14 against 3ce90fa6 plus the screen option, in the same hold, with
`CRATER_SCREEN_VERTEX_NORMALS=1`:

| Case | Lane | base median / p95 / first call | round two median / p95 / first call |
|---|---|---|---|
| huge x1 | cpu-only | 37.76 / 47.63 / 42.79 | 38.59 / 45.90 / 41.56 |
| huge x1 | gpu-cpu | 36.04 / 41.44 / 56.60 | 38.14 / 43.72 / 44.10 |
| huge x1 | gpu-only | 35.64 / 41.00 / 54.08 | 36.81 / 67.89 / 43.30 |
| giant x1 | cpu-only | 143.1 / 188.7 / 162.3 | 144.8 / 185.2 / 172.0 |
| giant x1 | gpu-cpu | 142.6 / 186.8 / 225.1 | 144.2 / 175.8 / 165.0 |
| giant x1 | gpu-only | 135.1 / 184.1 / 249.5 | 136.4 / 170.7 / 178.9 |

The cost is small:
- The GPU lanes' medians are 1 to 6% slower, from the CPU traversal in
  place of the GPU pass. That traversal already runs in parallel above its
  threshold.
- First calls of the GPU lanes are 20 to 28% faster: the GPU pair pass
  no longer runs on this path.
- The legacy Surface plan dominates these calls, at about 37 ms (Huge)
  and 140 ms (Giant).
- Not every tail is small. Huge gpu-only p95 rose from 41.0 to 67.9 ms
  (+66%; round medians 37.8 / 38.1 / 36.0 against 37.3 / 34.7 / 36.0).
  Huge gpu-cpu's tail (max of 202) rose from 55.7 to 68.2 ms.
- The round-two binary of this hold was f7 (3ce90fa6 + 921b021e). That is
  the r5 code with the lazy cluster graph, not the kept r6. The
  vertex-channel path was not measured again on r6.
- The Mesh Boolean row of the site measures the exact plan, which has no
  vertex channels (`exact_surface_applies`), so this cost does not reach
  that row.

A GPU broad phase that produces exactly the CPU lane's candidate set was
considered but not built. The pass returns screened contact pairs plus a
separate barrier list, not the raw bounds-overlap pairs. Filtering its
output down to the CPU set would need a new raw-pair output and a proof
that the GPU set contains the CPU set, which is not worth it for a 1 to 6%
difference.

### Open

- `extreme_scales_and_offsets_are_exact` under the topology audit (as on
  the base). The review ran it on dev ae0659f2 with
  `CRATER_AUDIT_TOPOLOGY_CERTIFICATE=1`, with and without
  `CRATER_GPU_LIMITS=webgpu-default`. It fails there with the same
  report: Union, certified signed volume 1.6718750000291038 against
  audited 1.6718749999126885, all edge counts equal. Not a regression of
  this branch.
- The vertex-channel (legacy) plan of a model far below unit size still
  meets the absolute tolerances listed at the end of Section 23. Its output
  is now the same in all three lanes.

## 25. Round three: exact report volumes, the source-sliver proof, Surface switches removed (2026-11-16, wave 14 resume, branch `gpu-w14r/exactbool-round3`)

Round three closes the audit failure left open in Section 24, removes the
Surface environment switches that could change a Boolean's output, and
re-measures the vertex-channel gpu-only tail that Section 24 took from the
wrong binary. It does not change any output mesh. Raw data:
`benchmarks/results/2026-11-16-windows-w14r-exactbool-round3/`. All
timings were taken on the shared Windows host (RTX 4090, PCIe Gen1 x16),
interleaved inside each hold. Medians, p95 and p99 are in ms; p99 is
labelled "max" below 500 samples.

Binaries named below:
- "base": 9346b1a4, the kept round two (r6 code plus its doc).
- "r3": the audit fix (the 9907c27b and 7f28022c code), before the switch
  removal.
- "r3b": the head of this round, 8f94e439 (916cd561 merged with dev
  6261d5eb).

Commits on `gpu-w14r/exactbool-round3`:

| Commit | Change |
|---|---|
| 9907c27b | Scale sweep test: the vertex-channel CPU Boolean at 2^k is the unit result scaled, bit for bit |
| 7f28022c | Exact report volumes (`exact::sum::ExactSum`) and the source-sliver proof (`SliverMargin`) |
| 916cd561 | Remove the output-changing Surface env switches |
| 8f94e439 | Merge origin/dev (keeps 6261d5eb: the explicit CPU-candidates switch wins over the fast-cutter rule, `cpu_forced`) |
| this commit | This section and its evidence |

### 1. The audit failure: two ways the certified report differed from the audit

`extreme_scales_and_offsets_are_exact` under
`CRATER_AUDIT_TOPOLOGY_CERTIFICATE=1` failed on dev with a Union whose
certified signed volume was 1.6718750000291038 against an audited
1.6718749999126885, all edge counts equal (`gates/repro/`). Two causes:

1. **Order-dependent volume.** Both reports summed the same per-triangle
   volume terms in f64, but in different orders and thread splits. At an
   origin offset of 1e6 the terms cancel almost completely, so the two sums
   differed by 7e-11 relative, above the audit's 1e-12.
2. **Kept source triangles were not in the sliver count.** The certificate's
   `k` counted only patch triangles that fail the audit's relative-area
   test. Kept source triangles are emitted on world coordinates rounded to
   f32, and after a far translation or a near-singular scale such a triangle
   can fail the test although it passed it in local coordinates. `Some(0)`
   then claimed zero degenerate triangles where the audit found some.

The fix:
- `exact::sum::ExactSum` is an error-free fixed-point accumulator over
  every finite f64 (32-bit digits in carry-save i64 limbs, bit 0 = 2^-1074),
  rounded once to nearest-even. Its value depends only on the multiset of
  added terms, not on their order, the thread split, merges, or an add that
  is later subtracted. Every Surface report volume built by
  `Engine::surface_output_report` (the materializer, the incremental source
  volume, certified reports, the full audit) is now the exact sum of the
  same terms, so `certified_topology_matches_full_audit` compares the
  volume bit for bit (no tolerance).
  (Review note: "exact" here means the sum. Each term is still the f64
  triple product of one triangle divided by 6, rounded; the report is that
  multiset of rounded terms summed without error and rounded once, not the
  exact volume of the f32 mesh. At 1eb55f21 the vertex-channel GPU lanes
  still built their report with `topology_report`, a triangle-order f64
  sum: gpu-cpu in `Engine::boolean_surface_gpu_candidates`, and gpu-only
  in the resident-buffer branch of `GpuEngine::materialize_surface_preview`
  (the vertex-channel preview is the gpu-cpu result uploaded, then
  decoded).
  Their meshes equalled cpu-only bit for bit, but their volume differed
  from cpu-only in the last bits on 11 of 12 vertex-channel poses of the
  review probe in both lanes, where round two had all three lanes equal.
  The review commits give both paths `Engine::surface_audit_report`, and
  `vertex_channel_gpu_lanes_equal_the_cpu_lane_at_every_scale` now
  compares the reports too. The remaining `topology_report` calls in
  `gpu.rs` serve the field Boolean, not the Surface Boolean.)
- `SliverMargin` (cached per mesh) holds a lower bound of the triangle
  quality `|n| / L^2`, a lower bound of the longest edge and the per-axis
  extent. `transform_keeps_triangles` proves from these alone, with the
  rounding slack of f32 emission bounded, that a transform keeps every
  triangle of the mesh clear of the relative-area test.
  `SurfacePreviewPlan::output_certificate` reports `Some(0)` only when that
  proof holds for both operands; otherwise `Some(1)`, so the report
  recounts the degenerate triangles of the whole output (as for `k > 0`).

Output meshes are unchanged. Reported volumes change in their last bits:
against base, the per-pose comparison below saw relative volume
differences of at most 7.2e-14.

### 2. Switches removed

- `BOOLCOMPUTE_SURFACE_LEGACY` is gone. `exact_surface_applies` is EvenOdd
  on both operands without vertex channels, with no override.
- `BOOLCOMPUTE_SURFACE_DISABLE_WIDE_GENERATED_BOUNDARY_WELD` is gone: the
  production weld (defect-tolerance search radius) is the only one.
- `BOOLCOMPUTE_SURFACE_INCREMENTAL_DIRTY_RINGS` had two defaults: 1 in
  `surface.rs` (the only place its value was used) and 2 in `gpu.rs` (only
  tested against 0). It is now one constant,
  `SURFACE_INCREMENTAL_DIRTY_RINGS = 1`, and the GPU path's zero-ring
  shader-motion branch is gone.
- `CRATER_SURFACE_INCREMENTAL_AUDIT` is `cfg(test)` only.
- `CRATER_AUDIT_TOPOLOGY_CERTIFICATE` stays. It is read only after the
  report is built; it either returns the same report or an error, so it
  cannot change an output. The integration-test audit gate needs it.
- The remaining `CRATER_SURFACE_DISABLE_*`, `EXACT_*` and
  `SURFACE_INCREMENTAL_CLASSIFICATION` switches are speed A/B switches whose
  outputs earlier rounds hash-compared as equal. They were not changed.

Not done (scope reduced at the end of the wave): the tolerance ("legacy")
Surface pipeline itself is still there. It runs every request that
`exact_surface_applies` declines: meshes with vertex channels and the
OrientedSheet fill rule. Deleting it needs the exact plan to carry vertex
channels and OrientedSheet first.

### 3. The vertex-channel plan across scale

`vertex_channel_cpu_boolean_is_the_scaled_unit_result_at_every_power_of_two`
(`tests/boolean_scale_sweep.rs`) scales the fixture by 2^k for k in
{-60, -40, -20, -10, 10, 20, 40}: 4 poses x 3 operations, and every result
equals the unit-scale result with each position scaled, bit for bit, with
the same channels (unit normals at every scale). Together with Section 24's
`vertex_channel_gpu_lanes_equal_the_cpu_lane_at_every_scale`, the three
lanes give the same vertex-channel output at every scale, and that output
is scale-equivariant at powers of two. At scales that are not powers of
two, the tolerance pipeline's absolute thresholds (Section 23, end) still
apply; that ends with the pipeline's removal above.

### 4. Exactness

- **Per-pose output hashes, r3 against base** (holds h1 to h8): 4,068
  hashes in 72 cells, all equal. They cover Small, Medium, Huge and Giant,
  x1 and x10, all three lanes, difference, union and intersection. Triangle
  counts, audits and invalid-output flags are equal in every cell. Volumes
  differ in their last bits only (largest relative difference 7.2e-14),
  as expected from the exact sums. (Review note: r3 is the code before
  916cd561, so these hashes do not cover the switch removal or the dev
  merge; the review probe below compares the merged head with dev.)

| Hold | Cells | Hashes | Failing cells | Largest relative volume difference |
|---|---|---|---|---|
| h1 (Small, Medium x1) | 18 | 1,134 | 0 | 1.4e-14 |
| h2 (Small, Medium x10) | 18 | 1,740 | 0 | 1.4e-14 |
| h3 (Huge x1) | 9 | 291 | 0 | 1.2e-14 |
| h4 (Huge x10) | 9 | 510 | 0 | 1.2e-14 |
| h5 (Giant x1, difference) | 3 | 41 | 0 | 7.2e-14 |
| h6 (Giant x1, union, intersection) | 6 | 82 | 0 | 3.9e-14 |
| h7 (Giant x10, difference) | 3 | 90 | 0 | 7.2e-14 |
| h8 (Giant x10, union, intersection) | 6 | 180 | 0 | 3.9e-14 |

- **Unit tests**: `certified_report_equals_the_full_audit_bit_for_bit`
  (140 certified reports: 55 clear, 85 with slivers, of which 10 with
  unproven sources and 6 with source slivers; the old f64 sum differed on
  135), plus the `ExactSum` tests (`exact_sum_rounds_the_exact_value_once`,
  `exact_sum_is_order_independent_and_equals_the_reference`,
  `exact_sum_survives_many_additions_between_normalizations`).

### Gates (head 8f94e439, own worktree and target directory, `gates/final/`)

Release builds with `--features gpu`; every test binary ran under the GPU
lock (four test holds of 42 to 80 s). Passed / ignored per binary:

| Test binary | native | webgpu-default | audit | audit + webgpu-default |
|---|---|---|---|---|
| library unit tests (`boolcompute`) | 628 / 57 | - | - | - |
| `exact_surface_boolean` | 8 / 0 | 8 / 0 | 8 / 0 | 8 / 0 |
| `gpu_boolean` | 33 / 4 | 33 / 4 | 33 / 4 | 33 / 4 |
| `surface_boolean` | 28 / 5 | 28 / 5 | 28 / 5 | 28 / 5 |
| `boolean_chain` | 4 / 1 | 4 / 1 | 4 / 1 | 4 / 1 |
| `arranged_boolean_chain` | 8 / 1 | 8 / 1 | 8 / 1 | 8 / 1 |
| `boolean_scale_sweep` | 8 / 0 | 8 / 0 | 8 / 0 | 8 / 0 |
| `cpu_boolean` | 7 / 0 | 7 / 0 | 7 / 0 | 7 / 0 |

No failures. "audit" is `CRATER_AUDIT_TOPOLOGY_CERTIFICATE=1`;
`extreme_scales_and_offsets_are_exact` passes under it, natively and with
`CRATER_GPU_LIMITS=webgpu-default`. wasm32 release builds of
`-p crater-wasm` and `-p crater-mesh --features gpu` are clean apart
from the existing dead-code warnings.

### 5. Re-measure: vertex channels at Huge, gpu-only p95

Section 24 reported the Huge gpu-only p95 of the vertex-channel lanes at
67.89 ms against 41.00 ms on 06097e14, and noted that the number came from
the f7/r5 hold, not from the kept code r6. Holds v1 to v4 measured the
kept code (base) against r3: n = 120 per round, four rounds with
alternating lane and variant order, `CRATER_SCREEN_VERTEX_NORMALS=1`,
Difference, 480 samples per row (so the last column is the max).

| Case | Lane | one-hit | median | p95 | p99 | n | round medians |
|---|---|---|---|---|---|---|---|
| huge x1 vn | cpu-only, base | 46.585 | 38.400 | 47.722 | 66.811 (max) | 480 | 39.683 / 38.997 / 37.739 / 37.287 |
| huge x1 vn | cpu-only, r3 | 48.088 | 40.570 | 51.157 | 89.614 (max) | 480 | 42.723 / 42.385 / 38.561 / 39.609 |
| huge x1 vn | gpu-cpu, base | 47.962 | 41.764 | 56.142 | 100.500 (max) | 480 | 44.062 / 43.130 / 39.739 / 40.806 |
| huge x1 vn | gpu-cpu, r3 | 52.829 | 41.721 | 52.325 | 78.502 (max) | 480 | 41.235 / 44.375 / 39.817 / 41.848 |
| huge x1 vn | gpu-only, base | 46.159 | 38.137 | 70.632 | 78.959 (max) | 480 | 39.698 / 40.209 / 36.960 / 36.511 |
| huge x1 vn | gpu-only, r3 | 62.884 | 40.644 | 71.095 | 96.999 (max) | 480 | 51.649 / 41.433 / 37.238 / 36.731 |

With vertex channels, both GPU lanes take the CPU lane's candidates and
the tolerance Surface plan (Section 24 item 3), which runs on the CPU and
dominates the call. So the gpu-cpu and gpu-only rows here compute mostly on
the CPU; the GPU plan-and-bake path serves only the exact plan. Per round, the gpu-only p95 is 72.3 / 71.9 / 67.8 / 69.3 ms on
the kept code (r3: 74.3 / 73.2 / 67.8 / 69.9), while its median is 36.5 to
40.2 ms and the cpu-only p95 is 43.7 to 55.1 ms. So the tail is not an
artifact of the f7/r5 hold: the kept code has it in every round, and round
three neither causes nor fixes it. About one call in ten to twenty takes
some 70 ms on the gpu-only lane with vertex channels. Not investigated
further this round (scope reduced). No competitor row: the competitor
runners do not carry vertex channels through a Boolean.

### 6. Huge and Giant x1 on the head (a1, a2; two rounds, one hold each)

Scope was reduced at the end of the wave, so only two short holds (31 s
and 27 s) re-measured the exact plan: base against r3b, Difference, fixed
cutter, order reversed in the second round. Huge n = 200 and Giant n = 80
per round per row.

| Case | Lane | Binary | n | one-hit | median | p95 | p99 | round medians |
|---|---|---|---|---|---|---|---|---|
| huge x1 | cpu-only | base | 400 | 14.851 | 6.169 | 9.467 | 13.457 (max) | 7.425 / 5.567 |
| huge x1 | cpu-only | r3b | 400 | 11.684 | 5.991 | 8.144 | 12.735 (max) | 6.435 / 5.735 |
| huge x1 | gpu-cpu | base | 400 | 11.588 | 6.070 | 7.831 | 10.821 (max) | 6.755 / 5.689 |
| huge x1 | gpu-cpu | r3b | 400 | 9.182 | 6.191 | 7.905 | 11.791 (max) | 6.631 / 5.881 |
| huge x1 | gpu-only | base | 400 | 6.545 | 4.217 | 5.057 | 5.925 (max) | 4.497 / 3.856 |
| huge x1 | gpu-only | r3b | 400 | 6.283 | 4.142 | 4.951 | 7.141 (max) | 4.263 / 4.029 |
| giant x1 | cpu-only | base | 160 | 20.636 | 15.250 | 23.667 | 28.165 (max) | 15.568 / 14.709 |
| giant x1 | cpu-only | r3b | 160 | 22.779 | 14.846 | 19.607 | 29.720 (max) | 14.769 / 14.904 |
| giant x1 | gpu-cpu | base | 160 | 18.823 | 15.348 | 21.932 | 34.615 (max) | 15.704 / 15.073 |
| giant x1 | gpu-cpu | r3b | 160 | 19.350 | 14.168 | 17.776 | 26.454 (max) | 14.341 / 13.844 |
| giant x1 | gpu-only | base | 160 | 19.249 | 8.849 | 10.148 | 16.183 (max) | 9.334 / 7.790 |
| giant x1 | gpu-only | r3b | 160 | 15.982 | 8.117 | 9.434 | 17.440 (max) | 8.530 / 7.393 |

Against the fastest competitor at each size, from the holds of Section 22
(not the same hold; MeshLib 3.2.0.29 is the fastest at Huge x1 with
15.202 / 20.808 / 29.544 ms, Trueform 0.9.17 at Giant x1 with
60.593 / 66.538 / 71.402 (max) ms):

| Case | Lane | r3b / base (median / p95) | fastest competitor / r3b (median / p95) |
|---|---|---|---|
| huge x1 | cpu-only | 0.97 / 0.86 | MeshLib 2.54 / 2.56 |
| huge x1 | gpu-cpu | 1.02 / 1.01 | MeshLib 2.46 / 2.63 |
| huge x1 | gpu-only | 0.98 / 0.98 | MeshLib 3.67 / 4.20 |
| giant x1 | cpu-only | 0.97 / 0.83 | Trueform 4.08 / 3.39 |
| giant x1 | gpu-cpu | 0.92 / 0.81 | Trueform 4.28 / 3.74 |
| giant x1 | gpu-only | 0.92 / 0.93 | Trueform 7.46 / 7.05 |

The Huge gpu-only p95 is 4.95 ms on the head against 5.06 ms on base in
the same holds (Section 24 had 5.19 ms for r6). Round three's exact sums
and sliver proof cost nothing measurable: every median is within the
spread of the two rounds, and no tail is worse beyond that spread (the
largest single change, Huge gpu-only max 5.93 to 7.14 ms, is one sample
in 400). In the gpu-cpu lane the exact plan and the output mesh are
computed on the CPU; the GPU contributes at most the candidate stage (the
CPU broad phase takes that too below 49,152 triangles and, for slow
cutters, up to 131,071; Section 24). So gpu-cpu is essentially a CPU
computation here, which is why it tracks cpu-only. The gpu-only lane
assembles resident render buffers on the GPU from the plan and stops at
the completion fence. x10, Small and Medium were not
re-measured.

### Open

- Delete the tolerance Surface pipeline: needs the exact plan to carry
  vertex channels and the OrientedSheet fill rule.
- The vertex-channel gpu-only p95 tail at Huge (about 70 ms against a
  38 ms median), on the kept code since round two.
- x10 and Small/Medium timings of the head were not re-measured; the
  per-pose hashes show the outputs are unchanged there.

### Review (independent, 2026-11-16, branch `gpu-w14r/exactbool-round3-review`)

Receipts: `benchmarks/results/2026-11-16-windows-w14r-exactbool-round3/review/`
(probe source and scripts, gzipped probe logs, comparison output, gate
summaries). Merge base for the gates: origin/dev e28be305 (repair r3 and
mesh ops wave 15) merged with 1eb55f21, no conflicts; the merge keeps
`cpu_forced` in `CpuCandidates`.

- **`ExactSum`.** Read against its invariants: 68 limbs of 32-bit digits
  (bits 0 to 2,175, a finite f64 sits below bit 2,098); every limb stays
  below `pending * 2^32 <= 2^61` between normalizations (2^29 additions,
  merges checked with `saturating_add`); the final rounding keeps the top
  64 bits with a sticky bit below the rounding bit, so the one
  `u64 -> f64` conversion rounds as the exact value would; overflow gives
  infinity, NaN and infinities are summed apart. The probe checks it
  independently: on the merged head every report volume (all three lanes)
  equals a port of Python's `math.fsum` (Shewchuk partials, correctly
  rounded) over the output mesh's per-triangle terms, at threads 1, 2, 7
  and 32, including the incremental (add and subtract) source volume over
  consecutive poses.
- **`SliverMargin`.** The bound was re-derived and holds: glam's
  `transform_point3` multiplies and adds separately (four roundings per
  component; a fused multiply-add would only lower that), `cof(M)` has
  smallest singular value `|det M| / sigma_max(M)`, and the bound is
  monotone in the per-mesh minimum quality and maximum `delta / L`. The
  public API rejects non-uniform scales, so only similarities reach it.
  Probe receipt: with a uniform scale of 1e-30 and an offset of 1e5
  (every output vertex collapses in f32), dev reported 0 degenerate
  triangles on certified outputs that hold 12,096 (difference) and 17,088
  (union); the head reports them.
- **Switch removal.** `SURFACE_INCREMENTAL_DIRTY_RINGS`: `surface.rs`
  defaulted to 1 and was the only use of the value; `gpu.rs` defaulted to
  2 and only tested `== 0`, so the shader-motion branch never ran by
  default. Both paths behaved as the constant 1 before, so nothing
  changes. The wide weld defaulted on, `SURFACE_LEGACY` off and
  `INCREMENTAL_AUDIT` off. No reference to the removed switches is left
  in code, scripts, tests, wasm or the site; the one present-tense mention
  in this document (Section 4, step 5, Scope) is corrected.
- **Lane volumes (fixed on the review branch).** At 1eb55f21 the
  vertex-channel GPU lanes kept the triangle-order f64 volume (see the
  review note in item 1 above): cpu-only and both GPU lanes reported
  different volume bits on 11 of 12 vertex-channel poses, where dev had
  them equal. Two review commits switch those two report sites to
  `surface_audit_report` and extend
  `vertex_channel_gpu_lanes_equal_the_cpu_lane_at_every_scale` to compare
  the reports.
- **Timings.** Not re-measured. The tables of items 5 and 6 recompute from
  `raw/a1`, `raw/a2`, `raw/v1` to `raw/v4` (one-hit, p95 and max exactly;
  medians within 0.03 ms, another median convention); the ratios of the
  competitor table recompute too. The lanes are named in every table and
  the gpu-cpu (and vertex-channel gpu-only) lanes are labelled as
  computing on the CPU. The review commits add one exact-volume pass to
  the vertex-channel GPU lanes' report (untimed; a linear pass beside the
  tolerance plan's roughly 40 ms at Huge).

Differential probe (`review/scripts/review_r3_probe.rs`): 138 Boolean
calls per lane, so 414 rows per run. Fixtures: a 12k-triangle body and
cutter at scales 1, 2^-60, 2^40 and 1e6 with offsets 0 and 1e5 (offsets
scale with the model); the same pair under rotations with uniform scales
1e-30 and 1e25 at offsets 0 and 1e5; cube against sphere at scales 1 and
1e-6, offsets 0 and 1e6, with and without the 1e25 rotation; a 200k-plus
triangle pair at offset 0; the vertex-channel pair at offsets 0 and 1e4.
Difference, union and intersection, two consecutive poses on one engine,
lanes cpu-only, gpu-cpu and gpu-only (downloaded).

| Comparison | Rows | Result |
|---|---|---|
| dev against 1eb55f21 merge, threads 1 / 2 / 7 / 32: output mesh hash (vertices, triangles, normals) | 1,656 | all equal |
| same: vertex, triangle, boundary, non-manifold, orientation, unreferenced counts | 1,656 | all equal |
| same: degenerate count | 1,656 | 48 differ: dev 0, head 12,096 or 17,088 (the collapse case above) |
| same: volume bits | 1,656 | 1,412 differ, largest relative difference 3.7e-10 (offset 1e5, where the triangle-order sum cancels) |
| head volume equals `fsum` of its terms | 1,656 | all but the 88 vertex-channel GPU-lane rows |
| head, every row equal across threads 1 / 2 / 7 / 32 (mesh, volume, degenerate count) | 414 x 4 | all equal (dev too) |
| head under `AUDIT_TOPOLOGY_CERTIFICATE=1` (threads 7; and with `GPU_LIMITS=webgpu-default`, threads 2) | 414 + 414 | no error, every row equal to the plain run |
| review branch merged (threads 1, 32; audit + webgpu-default, threads 7) against the merged head | 414 x 3 | meshes and counts equal; only the 88 vertex-channel GPU-lane volumes change, and now every row equals `fsum` and all three lanes report the same bits |

A first run with the 200k-plus pair at offset 1e5 ran out of memory on
both dev (abort on a 16 GiB allocation) and the head (39 GB working set
before it was killed); it is excluded above and predates round three
(`review/probe/partial-big-offset/`).

Gates on the review branch merged with origin/dev e28be305 (release,
`--features gpu`, passed / ignored; the 1eb55f21 merge alone gave the
same counts):

| Test binary | native | webgpu-default | audit | audit + webgpu-default |
|---|---|---|---|---|
| library unit tests | 633 / 57 | - | - | - |
| `exact_surface_boolean` | 8 / 0 | 8 / 0 | 8 / 0 | 8 / 0 |
| `gpu_boolean` | 33 / 4 | 33 / 4 | 33 / 4 | - |
| `surface_boolean` | 28 / 5 | 28 / 5 | 28 / 5 | - |
| `boolean_chain` | 4 / 1 | 4 / 1 | - | - |
| `arranged_boolean_chain` | 8 / 1 | 8 / 1 | - | - |
| `boolean_scale_sweep` | 8 / 0 | 8 / 0 | 8 / 0 | - |
| `cpu_boolean` | 7 / 0 | 7 / 0 | - | - |

wasm32 release builds of `-p crater-wasm` and
`-p crater-mesh --features gpu`: clean apart from 26 dead-code warnings
(wasm32 cfg leftovers; the flagged items exist on dev unchanged), with
and without the review commits.

## 26. Round four: the exact plan for every Surface input, the tolerance pipeline deleted (2026-11-17, wave 16, branch `gpu-w16/exactbool-r4`)

The wave 17 integration results compare
the corrected public lanes and actual draw buffers with the archived outputs.

Section 25 left one open item: the tolerance Surface pipeline could not be
deleted while vertex channels and the `OrientedSheet` fill rule still
needed it. Round four moves both to the exact plan, fixes the far-offset
memory blow-up found by the Section 25 review, and deletes the tolerance
pipeline. Raw data:
`benchmarks/results/2026-11-17-windows-w16-exactbool-r4/`. Timings were
taken on the shared Windows host (RTX 4090, PCIe Gen1 x16), interleaved
inside each hold; medians, p95 and p99 in ms, p99 labelled "max" below
500 samples.

Binaries named below:
- "base": 8e6a1a27 (dev after the rename to Crater).
- "r4": the head of this round (the 7a04d75a code; c7eba450 adds tests
  and site notes only).

Commits on `gpu-w16/exactbool-r4`:

| Commit | Change |
|---|---|
| bc37e639 | Exact Surface Boolean for vertex channels, `OrientedSheet` and far offsets; differential probe against the tolerance pipeline |
| 7a04d75a | Delete the tolerance Surface Boolean pipeline (`surface.rs` 15,255 to 3,406 lines) |
| c7eba450 | GPU-lane test for vertex channels and `OrientedSheet`; far-offset GPU test gated on `gpu`; site notes |
| this commit | This section and its evidence |

### 1. Vertex channels

Normals, tangents, UV0 and colour0 now follow the exact plan. A source
vertex keeps its transformed channels. A generated vertex lies on the
exact intersection of a source triangle with the other operand; it takes
the barycentric interpolation of one source triangle that uses it,
computed at the exact intersection point and rounded once. The output
positions, triangles, report and provenance are those of the channel-free
call, bit for bit (`vertex_channel_geometry_is_the_channel_free_result`).
Because the point is exact and the rounding single, the channels of the
result at a power-of-two scale are the unit result's, and within 1e-5 of
them at other scales (`vertex_channels_are_scale_correct_at_every_scale`,
checked against an independent f64 interpolation at each scale). A
channel is kept only when every output vertex has it
(`a_channel_of_one_operand_survives_only_without_the_other`).

### 2. `OrientedSheet`

A sample is inside an `OrientedSheet` operand when it lies strictly on
the negative side (against the winding normal) of the nearest triangle.
The nearest set comes from filtered squared distances over the world f32
positions, with an exact fallback; the side is the exact sign of
`n . (p - a)`. When several triangles are exactly nearest (the nearest
point on a shared edge or vertex), the one whose plane is farthest from
the sample decides, which at an edge of a consistently oriented sheet is
the side of the edge's pseudo-normal; then the lowest triangle index.
Degenerate world triangles take no part, and a point on the sheet is
outside, as before. Tests: a flat sheet splits a cube at four poses
(closed results, volumes adding up to the cube's within 1e-5, every
vertex on its side), a folded sheet matches the analytic split, and the
sheet works as operand A.

Wave 17 found a finite-extent counterexample. A 2.5-wide plane shifted
0.75 along X across a two-unit cube returned five boundary edges and
signed volume 3.833333333333333 for Intersection at f4cc8858. Its negative
half-space should cut a closed volume of 4. The exact nearest-facet
predicate was correct at each sample, but the missing portion of the
plane supplied neither a cut segment nor a cap.

Surface planning now accepts a common strict side of every facet throughout
the other operand’s world-space bounds. A spanning single-layer height chart
also qualifies when its Euclidean slope in the proposed orthogonal frame is
strictly below one on every triangle. Exact predicates certify that all
projected boundary edges face the bounds and wind around them once, so the
footprint is star-shaped from every projected point in the bounds. For a
nearest point q to p, a small move from q toward the projection of p stays
in the chart. Minimality gives |(p−q)ₕ| ≤ L |(p−q)ᵥ| for slope bound L < 1.
Every nearest facet therefore has the same side as p relative to the graph.

A second certificate covers a convex planar patch or two convex planar
patches with one consistently wound fold.
Oppositely directed interior edges cancel in each patch. Its remaining
edges must form a convex boundary covered once. At every box corner, exact
predicates check that the perpendicular projection lies inside each exterior
edge. For a fold, the closest point of the corresponding infinite half-plane
can also be its projection onto the crease. That projection must lie on the
shared crease interval. The edge tests are affine in the query point, so
the corner tests cover the entire box. The solver uses the original facets
and channel interpolation after admission. Other configurations return
`UnsupportedSheetExtent`, including ambiguous nearest-facet switches
between parallel layers. The bounds test is conservative and can refuse
a valid cut of a nonconvex solid. Union with an open sheet, sheet minus
solid and sheet/sheet operations return the selected finite source fragments,
which can retain outer sheet edges. Their topology and reported signed
volumes do not represent an entire unbounded region. All original per-pose performance
measurements in this section predate the admission check.

The 144 Wave 16 sheet cases all passed on d3815c9e at Rayon thread counts
1, 2, 7 and 32. They exercise flat, folded and wavy grids, two solids, four
poses, both operand orders and all three operations. A fresh f4cc8858 run
at one thread recorded the same ordered vertex records, indexed geometry
hashes, topology counts and signed volumes as all four candidate runs. The
complete transcripts match byte for byte. The CPU release suites passed
7 `cpu_boolean`, 10 `exact_vertex_channels` and 28 `surface_boolean` tests
with five pre-existing ignored scale regressions. Results and the standalone
CPU probe are in the per-case receipt (`results/2026-11-17-windows-w17-sheet/correctness.json`)
and the probe source (`results/2026-11-17-windows-w17-sheet/probe.rs.txt`).
The probe accepts `CRATER_PROBE_OUT` as its output file and uses
`RAYON_NUM_THREADS` for each run.

### 3. Far offsets

The Section 25 review ran out of memory on a 196,608 + 30,720 triangle
pair placed 1e5 units from the origin. The candidate broad phase works in
the frame of operand A with a sound rounding slack proportional to the
coordinates' magnitude; at 1e5 for a unit model that slack was about 1.5
units, wider than the model, so every triangle pair became a candidate.
The broad phase now switches to world-space boxes (exact bounds of the
world f32 positions, no slack) whenever the local slack passes 1/4096 of
the operands' extent. The output does not depend on that choice: it is
the exact Boolean of the world f32 positions either way. Tests
(`exact_far_offset`): the instanced Boolean at offsets 1e3, 1e5 and 1e6
equals the Boolean of the meshes baked into world space, bit for bit; the
review's pair at 1e5 stays under its 60 s bound (the three tests take
2.6 s together); gpu-cpu and gpu-only return the cpu-only mesh at 1e3
and 1e5.

### 4. Deleting the tolerance pipeline

Every Surface request now runs the exact plan. Removed: contact
evaluation, seam stitching and repair, incremental region classification
and its motion reuse, and in the GPU candidate stage the legacy barriers,
swept triangles and previous plans (a moving pose is now only a flag for
the plan cache). `surface.rs` shrinks from 15,255 to 3,406 lines; over
the round the crate's sources change by +1,892 / -13,490 lines.
Vertex-channel meshes in the GPU lanes take the exact plan with the CPU
broad phase. Two environment switches went with the code they
configured: `CRATER_SURFACE_CONTACT_CHUNK_SIZE` and
`CRATER_SURFACE_INCREMENTAL_AUDIT` (both listed as able to change an
output in `API_FREEZE_AUDIT_0_9.md`). Unit tests of the deleted internals
went with them (library unit tests: 633 / 57 passed / ignored in Section
25, 585 / 56 now); the certificate test stays.

### 5. Exactness

- **Differential probe against the tolerance pipeline** (bc37e639,
  `legacy-differential*`): 204 cases. Vertex-channel pairs at scales
  2.5e-1, 1e-3, 1, 3.7 and 1e3, and six `OrientedSheet` fixtures (flat,
  folded and bumpy sheets against a cube and a ball, the sheet as A and
  as B), all three operations. Both pipelines give the same open-edge
  counts in every case: open results (identical counts) only for a Union
  with the sheet as either operand and a Difference with the sheet as A,
  closed results everywhere else. Volumes
  agree to 3.6e-8 relative. Of 222,266 output vertices, 222,002 sit at
  identical positions in both; there the channels differ by at most
  2.5e-7 (the tolerance pipeline interpolated at its rounded points). The
  other 264 are where the tolerance pipeline welded or snapped.
- **Per-pose output hashes, base against r4** (holds h1 to h5): 4,068
  hashes in 72 cells, all equal, with equal triangle counts, audits,
  invalid-output flags and volume bits. The screen hashed 1,395 cpu-only
  meshes, 1,395 gpu-cpu meshes and 1,278 gpu-only previews materialized
  from their CPU bake plans. All fixtures were channel-free and already
  used the exact plan on base. The unchanged invalid-output records
  numbered 21, 21 and 20 respectively, with repeated poses across lanes.
  The measurements cover Small, Medium, Huge and Giant, x1 and x10,
  Difference, Union and Intersection.

| Hold | Cells | Hashes | Failing cells |
|---|---|---|---|
| h1 (Small, Medium x1) | 18 | 1,134 | 0 |
| h2 (Small, Medium x10) | 18 | 1,740 | 0 |
| h3 (Huge x1 and x10) | 18 | 801 | 0 |
| h4 (Giant x1) | 9 | 123 | 0 |
| h5 (Giant x10) | 9 | 270 | 0 |

- **The lanes of r4 against each other** (`lane_compare.py`, same
  holds): gpu-cpu and the materialized gpu-only plans equal cpu-only on
  every pose both hashed (2,673 comparisons in 48 lane pairs).
- **GPU lanes for channels and sheets**
  (`gpu_lanes_equal_the_cpu_lane_for_channels_and_sheets`, new): for
  vertex-channel meshes at three poses and `OrientedSheet` cutters at two
  poses, all three operations, gpu-cpu returns the cpu-only mesh,
  channels included, bit for bit. The test checks the materialized
  preview's oriented triangles with their position and channel bits
  (compared up to vertex order). A preview materialization can use its
  CPU bake plan. The ordinary first-use vertex-channel path reads back
  positions and indices and attaches its saved host attributes.

#### Verifying the resident draw buffers (wave 17, 2026-11-17)

The release screen at `2607b416` adds `--verify-draw` to the gpu-only lane.
After the timed fence, each audited preview is read back through
`readback_surface_preview_blocking`. The screen compares its indexed
positions to an independent cpu-only Boolean at the same pose. Each
triangle keeps the exact f32 bits of its three corners and their winding.
Cyclic rotation and sorting remove dependence on numbering and triangle
order while preserving multiplicity. The comparison uses the complete
arrays and records their SHA-256 digests. Its scope is rendered geometry.
The regular materialization tests above also cover channel values.

The Vulkan hardware run used the fixed cutter, Difference, Union and
Intersection, with one cold call, zero warmups and one subsequent call.
Each call used either one copy or ten distinct poses. Small and Medium
were also repeated with `CRATER_SCREEN_VERTEX_NORMALS=1`.

| Size | gpu-only vs cpu-only comparisons, x1 | gpu-only vs cpu-only comparisons, x10 | Mismatches |
|---|---:|---:|---:|
| Small | 12 | 120 | 0 |
| Medium | 12 | 120 | 0 |
| Huge | 6 | 60 | 0 |
| Giant | 6 | 60 | 0 |

All 396 comparisons passed, including 132 with input normals. The two
correctness holds lasted 99.1 s and 36.3 s. Separate 30 s timing
admission checks measured 99.95% and 99.81% host CPU against the 20%
quiet threshold, so the quiet-host Giant x10 comparison remains open.
Raw per-pose digests, adapter and executable identities and hold records
are in `benchmarks/results/2026-11-17-windows-w17-boolean-draw/`.

The archived cpu-only diagnostic flags identify 12 distinct combinations
of operation, scale and pose. The accompanying `rounded_faces.rs` probe
replays each one and tests every output triangle with adaptive-exact
orientation predicates on all three coordinate projections. Ten outputs
have strictly positive triangle areas throughout. At Giant pose 9,
Difference and Union each contain the same exactly collinear triangle.
Its three vertices have identical x and y bits and distinct z bits.
The corresponding archived MeshLib 3.2.0.29 Difference record reports
2,248,042 triangles, matching Crater's count, and zero degenerate faces
(`raw/w1/w1-ml29-giant-x10-difference-r1.json`, operation index 10).
The two collinear facets are a reproducible output-quality gap in the
base and r4 hashes. The triangle indices and corner bits for r4 are in
`rounded-face-audit.json`.

### Gates (head c7eba450, own worktree and target directory, `gates/g1/`)

Release builds with `--features gpu`; every test binary ran under the GPU
lock (two holds, 85 s and 102 s). Passed / ignored:

| Test binary | native | webgpu-default | audit |
|---|---|---|---|
| library unit tests (`crater`) | 585 / 56 | - | - |
| `exact_far_offset` (new) | 3 / 0 | 3 / 0 | 3 / 0 |
| `exact_vertex_channels` (new) | 7 / 0 | 7 / 0 | 7 / 0 |
| `exact_surface_boolean` | 8 / 0 | 8 / 0 | 8 / 0 |
| `gpu_boolean` | 33 / 4 | 33 / 4 | 33 / 4 |
| `surface_boolean` | 28 / 5 | 28 / 5 | 28 / 5 |
| `boolean_chain` | 4 / 1 | 4 / 1 | 4 / 1 |
| `arranged_boolean_chain` | 8 / 1 | 8 / 1 | 8 / 1 |
| `boolean_scale_sweep` | 8 / 0 | 8 / 0 | 8 / 0 |
| `cpu_boolean` | 7 / 0 | 7 / 0 | 7 / 0 |

No failures. "audit" is `CRATER_AUDIT_TOPOLOGY_CERTIFICATE=1`,
"webgpu-default" is `CRATER_GPU_LIMITS=webgpu-default`. wasm32 release
builds of `-p crater-wasm` and `-p crater-mesh --features gpu` are clean
apart from 23 dead-code warnings in the library, none on code this round
touched (Section 25 had 26).

### 6. Timing (holds s1, s2, x1, x2, u1, g1, v1, w1; `scripts/timing-table.md`)

Difference with the fixed cutter, base and r4 interleaved in each hold,
order reversed in round two, MeshLib 3.2.0.29 (ml29), Trueform (tf) and
Manifold 3.5.1 (mf) on the same poses in the same hold. **The host was
loaded throughout**: the CPU load at lock time was 72 to 92 % in every
hold (other agents' builds and a 40-minute DX12 test; the hold gate's
four tries never saw it drop, and a pre-hold wait for a 30-s load at or
below 40 % gave up every time). Medians are 1.3 to 2 times the Section 25
figures for the same rows, and run-to-run spread inside one binary is as
large as any base/r4 difference. Two holds taken while a single
test ran at 9 to 10 cores (16:22 to 16:41Z) are kept apart in
`raw/contaminated/` and not used.

The table gives the lower-rank median in milliseconds for each measured
call after warmup. Each row uses only holds that completed all three base
and r4 lanes and MeshLib. Other competitors appear when their sample count
covers the same holds. The per-run records retain the one-hit and tail
measurements, including runs excluded from the paired comparison.

| Case | Holds | Calls per implementation | cpu-only base / r4 | gpu-cpu base / r4 | gpu-only base / r4 | MeshLib | Trueform | Manifold |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Small x1 | s1, s2 | 800 | 4.433 / 4.391 | 4.350 / 3.967 | 3.418 / 2.982 | 3.729 | 12.542 | 13.621 |
| Medium x1 | s1, s2 | 600 | 5.981 / 6.914 | 5.095 / 5.040 | 4.183 / 3.634 | 4.270 | 16.570 | 24.289 |
| Huge x1 | u1 | 200 | 8.351 / 7.557 | 8.286 / 8.752 | 7.239 / 7.755 | 16.751 | 27.957 | - |
| Giant x1 | g1 | 80 | 17.553 / 16.070 | 16.588 / 19.631 | 10.176 / 10.352 | 70.794 | - | - |
| Small x10 | x2 | 60 | 44.015 / 45.904 | 42.252 / 35.138 | 30.325 / 33.291 | 38.114 | 101.168 | 143.525 |
| Medium x10 | x2 | 40 | 49.513 / 42.568 | 52.624 / 44.868 | 37.329 / 42.602 | 58.498 | 156.849 | 207.907 |
| Huge x10 | v1 | 30 | 133.063 / 128.315 | 127.227 / 191.562 | 112.199 / 104.158 | 236.687 | - | - |
| Giant x10 | w1 | 12 | 191.194 / 199.469 | 199.494 / 200.601 | 155.659 / 154.828 | 758.176 | - | - |

On this loaded host, r4 gpu-only measured 2.982 ms against MeshLib's
3.729 ms at Small x1 and 10.352 ms against 70.794 ms at Giant x1.
At Huge x1, r4 cpu-only measured 7.557 ms and gpu-only measured
7.755 ms. At Medium x10 the two medians differed by 0.034 ms. The
Huge x10 gpu-cpu r4 run reached 748 ms in one of 30 samples. These
measurements describe the round-four binary. Quiet-host certification
of the revised implementation remains open.

- Round two of Huge and Giant (u2, g2) ran the competitors first and the
  slow Trueform and Manifold rows used up the 170-s hold budget, so the
  Crater rows were skipped; Huge and Giant have one round.
- Trueform at Giant and Manifold at Huge and above did not finish inside
  the hold budget; the x10 competitor rows of round one failed on request
  files truncated by a full disk (regenerated afterwards; round two has
  them).

### Not done / next steps

- **Clean timings.** Every hold above ran on a host at 72 to 92 % CPU.
  Re-run s1/s2, u1/u2, g1/g2 on a quiet host, with the competitors after
  the Crater rows in both rounds (or in their own holds) so the budget
  cannot skip Crater rows; v2 and w2 (Huge and Giant x10, round two) were
  not run.
- **Vertex-channel and `OrientedSheet` timing.** The planned holds n1, n2
  (vertex normals, base tolerance plan against the r4 exact plan) and nh
  (r4 lane hashes with vertex normals) were absent from the round-four
  run. The Wave 17 trace and shorter attributed screens below add direct
  observations. A quiet, adequately sampled Huge p95 remains open.

### Wave 17 Small stage trace and attributed streams

The t1 hold ran the same 60 measured Small x1 fixed-cutter Difference poses
after one cold call and three warmups for each revision and lane. Every
per-pose triangle count matched. Host busy time during the nine processes
ranged from 91.1% to 99.3%. The table reports within-call trace medians in
milliseconds for integrated revision `ecc7bace`. Individual phase medians
have independent ranks.

| Lane | Pair tests | Point table | Split | Classify | Assemble | Whole API call |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cpu-only | 0.67 | 0.13 | 1.78 | 0.56 | 0.17 | 5.59 |
| gpu-cpu, GPU API host mesh | 0.69 | 0.13 | 1.60 | 0.55 | 0.17 | 5.67 |
| gpu-only, resident draw at fence | 0.55 | 0.12 | 1.42 | 0.50 | 0.17 | 3.71 |

The split span includes the work alongside the local triangle splits,
including rounding generated points and joining cluster components. The
resident preparation used 0.029 ms to pack its patch, 0.049 ms to create
upload buffers and 0.092 ms to encode and submit commands at the median.
Trace printing and per-facet timing are enabled in t1.
All three revisions, commands and load (`results/2026-11-17-windows-w17-boolean-stages/t1/hold.json`).
Steady-state stage and call distributions (`results/2026-11-17-windows-w17-boolean-stages/summary.json`).

Each normal-bearing hold used radial per-vertex normals on both inputs and
interleaved the legacy tolerance baseline `8e6a1a27`, the original exact
R4 `f4cc8858`, and integrated `ecc7bace`. Small scheduled 200 measured
calls, Huge eight and Giant four after the cold call and three warmups.
All nine configurations completed at Huge and Giant. Integrated face
counts matched R4 on every pose at both sizes. The tolerance baseline
produced different triangulations. Host use reached 98.6% in the Giant
hold. These short runs give a diagnostic distribution for this machine.
Small (`results/2026-11-17-windows-w17-boolean-stages/small-normals/hold.json`),
Huge (`results/2026-11-17-windows-w17-boolean-stages/huge-normals/hold.json`),
Giant (`results/2026-11-17-windows-w17-boolean-stages/giant-normals/hold.json`).

The 200-call Small stream exposed one previously untested refusal in all
three integrated API lanes. Including cold and warmup calls, CPU replay
identified pose 172 of 204. The two older revisions completed the stream.
One body triangle and three cutter triangles suffice to reproduce the
refusal. The stored midpoint normal is the correctly rounded source sample.
The old real-valued edge interpolation differs by exactly one third of an
f32 ULP in x. The old mesh has one exactly zero-area triangle. A common
source, A/741, supplies that triangle and its positive-area neighbour.
Exact source, area and field oracle (`results/2026-11-17-windows-w17-boolean-stages/normal-oracle.md`).
Minimal public inputs and normal bits (`results/2026-11-17-windows-w17-boolean-stages/normal-minimal.json`).

At `1df26cf5` all 204 poses completed in all three API lanes. The 203
previously successful poses retained every mesh fingerprint and oriented
draw hash. Four independent Rayon thread counts (1, 2, 7, 32) and the
WebGPU-default limit profile produced identical per-pose records. Pose 172
has 14,326 triangles, mesh fingerprint `527e11dad6f2738b6adf7b21897ac4b3`,
and draw hash `52b511377539bbc1`. Its signed volume bits remained
`400505c6a17c15d5`. Its three remaining relative-area flags all have
positive exact area; boundary edges, non-manifold edges and orientation
conflicts are zero. Each of the two replacement faces retains A/741.

For an eligible same-source normal, finite endpoints with identical bits
retain those bits, including negative zero. Exact cancellation of different
endpoint values gives positive zero. A negative nonzero rational that
underflows rounds to negative zero. The stored bit pattern must match, so
a different zero sign can refuse a cut even when the components compare
equal numerically. The exact affine checks for UVs, colours, tangents and
cross-source normals still compare real component values.

The attributed finite sheet produced the same results before and after
the normal correction. Eighteen accepted cases cover all three operators,
both operand orders and three heights. Actual draw buffers match the CPU
geometry. Worker replay also reproduces the full per-corner channel and
per-face provenance/material data on materialization. Four insufficient
sheet extents return the expected error on all API routes.
204-pose and sheet comparisons (`results/2026-11-17-windows-w17-boolean-stages/channel-fix/summary.json`).
Binary identities, adapters' requested limits and test receipts (`results/2026-11-17-windows-w17-boolean-stages/channel-fix/receipts.json`).

**Lane interpretation.** CPU calls return an exact mesh on the host. The
GPU API host lane also returns a complete exact host mesh inside its clock.
With vertex channels its default path performs candidate generation,
exact planning, channel interpolation and mesh assembly on the CPU. With
channel-free inputs a GPU broad phase can return candidate pairs to the
CPU. Small uses CPU candidates by default. A GPU API host call does not
measure a transfer of the completed render buffers. The resident lane
assembles the draw buffers on the device and stops its clock at the queue
fence. Readback of those buffers checks positions and indices. A worker
payload or materialized mesh can separately carry the source provenance
and the vertex channel samples.
### Wave 17 review corrections

Independent review reproduced the legacy differential and the original
per-pose hashes, checked actual device draw buffers and identified the
finite-sheet and payload defects covered below. Native builds now require
the `screen` feature to read `CRATER_EXACT_CANDIDATE_ENVELOPE`.

**Preview transfer.** Version 3 of the transfer payload carries the channel
mask and actual f32 components of each generated vertex. Source channels
still come from the fingerprinted operands. Geometry-only plans keep their
version 2 word layout. A stored version 2 payload with generated vertices
can reproduce its geometry but has no stored interpolated attributes.
The crossing-cut regression checks the real drawn positions and indices,
the materialized normals, tangents, UVs and colours, triangle provenance,
and malformed and archived payloads.

**Far-offset Giant.** The previous regression used 195,840 body triangles
and 30,400 cutter triangles. The Giant regression uses the benchmark body
with 2,651,904 triangles and the same fixed cutter at a common offset of
100,000. Its CPU Difference matches a solve on baked world coordinates.
The gpu-cpu mesh and the oriented triangles read from the gpu-only draw
buffers match the CPU result. At `54ee9531`, the full test took 8.05 s
natively and 7.42 s with WebGPU default limits. The respective peak
process working sets were 781,549,568 and 781,348,864 bytes. These are
correctness runs under load, covering multiple solves and the readback.

The GPU broad phase now includes its world-rounding allowance when
deciding whether the pair filter is too wide. A raw two-pass count that
could wrap its u32 counter takes the CPU candidates before dispatch. A
representable raw count above the allocation budget takes CPU candidates
before allocating the pair output. These guards also apply to an explicitly
requested two-pass run. `CRATER_EXACT_CANDIDATE_ENVELOPE` is read only by
native builds with the `screen` feature.

Gate receipts are in
`correctness.json` (`results/2026-11-17-windows-w17-exactbool/correctness.json`).

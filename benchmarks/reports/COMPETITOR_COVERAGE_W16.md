# Competitor coverage, wave 16: deformation, oriented bounds and the unmeasured groups

Measured 2026-11-17 (UTC) on the Windows host (Ryzen 9 7950X, RTX 4090 on
Vulkan, PCIe Gen1 x16 host link). Crater = `crater-mesh` from `origin/dev`
8e6a1a27 (release profile: opt-level 3, one codegen unit, ThinLTO, panic
abort), linked from one prebuilt rlib by every runner. Competitors: Trueform
0.9.17 (own isolated copies of the pinned source, 16 TBB threads), MeshLib
3.2.0.29 (Rust crate `meshlib` 3.2.0-29, default oneTBB arena; no MeshLib
binary is committed), Manifold 0d9abcd7 (reports 3.5.1, `MANIFOLD_PAR`, 16 TBB
threads). No Crater library code is changed. Development screens, not
certified competitor-matrix evidence.

The site compares each operation with the fastest of Trueform, MeshLib and
Manifold that offers it. This wave covers (A) the two scoreboard rows
awaiting a competitor (`deformation`, `obb`) and (B) the operation groups with
no measurement at all or no comparison. "Has no such operation" is final and
carries the API evidence; "not measured" is a gap and says why. Every
competitor faster than Crater is reported, with a one-line hypothesis; nothing
was optimised.

## Method (all groups)

- **Protocol** (`results/.../<group>/scripts/`): every library runs the same
  runner contract `<exe> OP INPUT COPIES SAMPLES [PARAM]`: setup that Crater
  also does outside its clock (input containers, acceleration trees of
  prepared queries) before the clock where the library's API separates it;
  first timed call = one-hit; at least 3 warm calls and 500 ms; then timed
  samples until the cell's budget (1.2 s Small/Medium, 1.8 s Huge, 2.5 s Giant;
  minute-long cells use fewer calls and say so). Only native calls or short
  compositions of native calls a user of that library would write; nothing of
  Crater is ported. COPIES = 1 (x10 not measured).
- **Same hold.** Each cell ran inside one hold of `gpu-bench.lock` (fair queue):
  competitors round 1 -> Crater lanes -> competitors round 2 (reverse order).
  Holds and their CPU gate / free RAM are in each group's `holds.jsonl`.
  **Load caveat:** other agents built and tested throughout; the 10-s CPU gate
  read 13-58 % in the early holds and 69-100 % from about 16:20 UTC (a spinning
  DX12 test of another area, PID 116800, kept about 12 cores busy; reported, not
  touched). All libraries of a cell shared the load, but absolute times of the
  later holds are inflated, parallel CPU paths most.
- **Statistics.** Nearest-rank quantiles; tail = p99 with >= 500 samples, else
  the max (labelled). Competitors pool both rounds; Crater screens give the mean
  of the two lane-order medians and the larger p95/tail.
- **Lanes.** `cpu-only` (CPU fallback, host result), `gpu-cpu` (GPU compute and
  the result in host memory inside the clock), `gpu-only` (result resident,
  clock stopped at the fence). Most operations of part B have no GPU path in
  Crater (FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"):
  their tables have `cpu-only` only and say so.
- **Lead** = fastest competitor median / Crater median of the named lane
  (> 1: Crater faster).
- **Raw data:** `results/2026-11-17-windows-w16-coverage/{main,isect,surf,geom}/`
  (`raw/<hold>/`, `holds.jsonl`, tables, agreement, runner sources, build
  scripts, per-library `NOTES.md`, executable sha256).

## Result per operation (Crater best lane vs fastest competitor)

Lead at Small / Medium / Huge / Giant x1 ("—": not measured; "only Crater":
no competitor offers it). Bold = Crater behind.

| Operation (group) | Crater best lane | Fastest competitor | Small | Medium | Huge | Giant |
|---|---|---|---:|---:|---:|---:|
| Harmonic deformation, converged (like-for-like) | gpu-only (cpu-only at Small) | MeshLib `Laplacian` | 1.66x | 7.67x | 128x | > 71x (MeshLib > 85 s/call, bound) |
| Harmonic deformation, default 1024-iteration cap (site row) vs MeshLib exact solve | gpu-only (cpu-only at Small) | MeshLib `Laplacian` | 1.50x | 10.5x | 149x | > 147x (bound) |
| Oriented bounds: PCA box | cpu-only (no GPU path) | Trueform `obb_from` (f32) | 3.53x | **0.94x** | **0.61x** | **0.41x** |
| Oriented bounds: hull-facet (minimum-volume) box (site row) | gpu-cpu | none offers it | only Crater | only Crater | only Crater | only Crater |
| Proximity: minimum distance with witnesses | cpu-only (no GPU path) | MeshLib `findDistance` | **0.19x** | **0.19x** | **0.10x** | **0.07x** |
| Proximity: signed separation | cpu-only | MeshLib `findSignedDistance` | **0.07x** | **0.01x** | **0.002x** | **0.001x** |
| Fidelity: directed vertex-sampled Hausdorff | gpu-cpu | MeshLib (CPU at S; CUDA projector M-G) | **0.29x** | 1.73x | 1.27x | 1.19x |
| Fidelity: symmetric | gpu-only / gpu-cpu | MeshLib `findMaxDistanceSq` | **0.43x** | 3.41x | 7.19x | 6.10x |
| Isotropic remeshing (target = mean edge) | cpu-only | MeshLib (S), Trueform (M, H) | **0.15x** | **0.04x** | **0.03x** | — |
| GPU assets: prepare + first query | gpu-cpu | MeshLib CUDA `PointsToMeshProjector` | **0.96x** | **0.20x** | **0.42x** | **0.52x** |
| Binary intersection graph (prepared) | cpu-only | MeshLib | **0.17x** | **0.04x** | **0.03x** | **0.02x** |
| Binary arrangement | cpu-only | MeshLib | **0.18x** | **0.09x** | Crater refuses | Crater refuses |
| Self intersection graph | cpu-only | MeshLib | **0.11x** | **0.04x** | **0.02x** | **0.01x** |
| Self arrangement | cpu-only | Trueform | **0.37x** | Crater refuses | Crater refuses | Crater refuses |
| Outer shell | cpu-only | Trueform `make_outer_shell` | **0.22x** | Crater refuses | Crater refuses | Crater refuses |
| Per-side domains | cpu-only | Trueform `make_domain_labels` | **0.45x** | **0.11x** | **0.06x** | output mismatch |
| N-mesh intersection graph (3 inputs) | cpu-only | Trueform | **0.09x** | Crater refuses | Crater refuses | Crater refuses |
| Write OBJ (file) | cpu-only | Trueform (MeshLib at S) | **0.77x** | **0.94x** | **0.24x** | **0.30x** |
| Write binary STL (file) | cpu-only | Trueform | 1.26x | 1.21x | **0.05x**\* | **0.43x**\* |
| Write ASCII STL | cpu-only | MeshLib | **0.70x** | 1.42x | **0.63x** | 1.03x |
| Write binary PLY | cpu-only | MeshLib | 1.40x | **0.97x** | 5.24x | 3.20x |
| Write ASCII PLY | cpu-only | none offers it | only Crater | only Crater | only Crater | only Crater |
| Write native lossless container | cpu-only | MeshLib `.mrmesh` | **0.13x** | **0.78x** | **0.42x** | **0.84x** |
| Read OBJ | cpu-only | Trueform | **0.19x** | **0.11x** | **0.11x** | **0.09x** |
| Read binary STL (weld) | cpu-only | Trueform | 1.32x | **0.55x** | **0.35x** | **0.32x** |
| Read ASCII STL (weld) | cpu-only | Trueform | **0.71x** | **0.47x** | **0.44x** | **0.39x** |
| Read binary PLY | cpu-only | MeshLib | 1.69x | **0.56x** | **0.40x** | **0.31x** |
| Read ASCII PLY | cpu-only | MeshLib | 1.55x | **0.67x** | **0.50x** | **0.41x** |
| Read native container | cpu-only | MeshLib | 1.85x | **0.91x** | **0.83x** | **0.68x** |
| Construction: UV sphere | cpu-only | Trueform | 1.41x | 1.16x | **0.80x** | **0.17x**† |
| Construction: cylinder | cpu-only | Trueform | **0.76x** | **0.21x** | **0.08x** | **0.10x**† |
| Construction: torus | cpu-only | MeshLib | 21.6x | 7.42x | 4.29x | 3.74x† |
| Construction: subdivided plane | cpu-only | Trueform | **0.40x** | **0.38x** | **0.28x** | **0.12x**† |
| Construction: cone | cpu-only | MeshLib | 81.5x | 31.2x | 29.6x | 14.9x† |
| Triangulation: planar CDT with holes | cpu-only | Manifold (S), Trueform | **0.31x** | **0.29x** | **0.10x** | — |
| Triangulation: point-set Delaunay | cpu-only | MeshLib (Trueform at G) | 1.85x | 1.45x | 1.13x | 1.37x† |
| f64 geometry: n-gon soup triangulation | cpu-only | Trueform `triangulated` | **0.18x** | **0.02x** | **0.02x** | — |
| Reconstruction from oriented points | cpu-only | MeshLib `pointsToMeshFusion` | **0.03x** | **0.01x** | — | — |

\* File-medium binary STL writes at Huge/Giant are dominated by the OS write
path (Crater's samples swing 0.25-1.5 s; the memory encoder takes about
10 ms); the geom section has the memory-medium table (Crater vs Trueform 0.15x
/ 0.23x there). † Measured in holds with the CPU gate at 90-100 %: indicative.

The default-cap deformation row compares Crater's fixed 1024 iterations with
MeshLib's exact solve (Huge: Crater stops 151 iterations short of
convergence; Giant 1567 short); it is listed because it is the site row's
workload, but the converged row is the like-for-like lead.

## No such operation (final, with evidence)

| Operation | Library | Basis (searched) |
|---|---|---|
| Harmonic deformation | Trueform | no deform/harmonic/arap/bilaplac/biharmonic in `include/trueform/`; `geometry/laplacian_smoothed.hpp` is smoothing; no sparse solver |
| Harmonic deformation | Manifold | `manifold.h:213 Warp(std::function)` is a user callback; `SmoothOut`/`SmoothByNormals` are subdivision tangents |
| Oriented bounds (any) | Manifold | `manifold.h`: axis-aligned `BoundingBox` only; no obb/oriented symbol |
| Hull-facet (minimum-volume) box | Trueform, MeshLib | Trueform `core/obb_from.hpp` and MeshLib `MRBestFit` give PCA frames only; Trueform `fit_obb_alignment` is registration |
| Intersection graphs, arrangements, outer shells, per-side domains, N-mesh graphs | Manifold | `manifold.h:222-236`: `Boolean`, `BatchBoolean`, operators, `Split`, `SplitByPlane`, `TrimByPlane`, all on valid manifolds; nothing returns curves, arrangements, shells or domains |
| Outer shell | MeshLib | `MRMeshDoubleLayer findOuterLayer` is a ray-seeded face mask for double-layer meshes: no cutting at intersections, no regularisation |
| Per-side domains | MeshLib | no domain-labelling API in the bindings (searched domain, coplanar, outer_) |
| N-mesh intersection graph | MeshLib | contours are pairwise only (`findIntersectionContours`, `orderIntersectionContours`; `findTripleFaceIntersections` is self-contours of one mesh) |
| Signed mesh-mesh separation | Trueform, Manifold | Trueform `spatial/signed_distance.hpp` is polygons-to-point only; Manifold has no signed measure (`MinGap` is a clamped scalar) |
| Hausdorff / surface fidelity | Trueform, Manifold | no hausdorff hit in `include/trueform` (`chamfer_error.hpp` is points-to-points; a labelled composition was measured anyway); Manifold has no fidelity call |
| Isotropic remeshing | Manifold | `RefineToLength` only splits, `Simplify` only collapses |
| GPU assets | Trueform, Manifold | no GPU code (Manifold `MANIFOLD_PAR` is TBB); MeshLib MRCuda has per-class uploads (`PointsToMeshProjector::updateMeshData`) but no general resident asset or dirty-range updates (measured as the nearest operation) |
| STL/PLY read and write, native container | Manifold | core has `ReadOBJ`/`WriteOBJ` only; STL/PLY need the assimp `meshIO` extra (`ASSIMP_ENABLE`, off; not available) |
| ASCII STL write, PLY read/write, native container | Trueform | `include/trueform/io/`: OBJ read/write, STL read, binary STL write only |
| ASCII PLY write | MeshLib | `MRMeshSave` PLY writer is binary only |
| Torus, cone | Trueform | no cone/torus/capsule/extrude/revolve in `geometry/` |
| Subdivided plane | MeshLib, Manifold | MeshLib `makePlane` is a fixed quad without resolution; Manifold has no sheet primitive |
| Point-set Delaunay, n-gon soup triangulation, reconstruction, Delaunay refinement | Manifold | `polygon.h Triangulate` is 2D ear clipping only; `LevelSet` needs a user SDF |
| n-gon soup triangulation (f64) | MeshLib | `Mesh` is f32; no 3D n-gon soup API |
| Reconstruction | Trueform | no poisson/marching/reconstruct in `include/trueform/` |
| Delaunay refinement | MeshLib | sweep-line triangulation + Delaunay flips, no Steiner refinement |

Per-call records: `geom/raw/nosuch/<op>-<lib>.json` and the "no such
operation" JSON objects of the surf/isect runners (exit code 3).

## Not measured (gaps)

- Deformation, Giant, MeshLib `fresh`: one-hit plus one sample did not finish
  within 170 s (hold p02); a bound is given instead.
- Hull-facet box CPU lane at Giant (minutes per call under this load; the
  2026-11-08 figure is 86 s).
- Remeshing at Giant (all libraries) and at 0.5x target at Huge/Giant; Crater
  takes 31-36 s per call at Huge.
- Crater refusals (isect): self arrangement, outer shell and N-mesh graph from
  Medium up, binary arrangement at Huge/Giant (see the isect section; these are
  Crater defects, not gaps of the competitors).
- Geom: Manifold OBJ read/write at Giant; planar CDT at Giant; reconstruction at
  Huge (Crater) and Giant; n-gon soup at Giant; refinement (no matched stopping
  criterion with Trueform's `cdt_refiner`); the f64 conditioning and curve
  network entry points (no matched competitor workload defined).
- x10 copies everywhere.

## Crater operations behind, with hypotheses (not optimised)

- **Intersection family** (graphs, arrangements, shells, domains): prepared
  binary graph still does O(n) work per call with full f64 provenance; the self
  pass runs exact tests on every vertex-sharing pair; arrangements certify
  every split triangle. Plus three defects: (1) self arrangement refuses on the
  standard fixtures with a spurious `Segment` contact at a shared vertex
  (exact rational check: the two triangles touch only at that vertex);
  (2) binary arrangement refuses at Huge/Giant when two intersection-segment
  endpoints round to the same f32 vertex; (3) binary and self graphs at
  Huge/Giant come back fragmented (693 / 5,116 open paths where both competitors
  return one closed loop: duplicated points not merged).
- **Proximity**: minimum distance grows with mesh size although the traversal
  visits few node pairs (per-call cost of the prepared tree: weak initial bound,
  f64 node bounds, rayon hand-off); signed separation recomputes component
  representatives and a winding test every call (`proximity.rs:2464`).
- **Remeshing**: serial (no rayon in `remesh.rs`), with provenance, exact
  projection and a sampled flip guard on every local operation (but 1.5-8x closer
  to the input surface than Trueform/MeshLib).
- **GPU preparation**: CPU build of the trace-optimised BVH plus wgpu buffer
  overheads vs MeshLib's parallel AABB tree.
- **Interchange, construction, triangulation, n-gon, reconstruction**: the
  Crater modules involved are single-threaded (mesh_io, generators,
  primitives, triangulation, geometry64, pointcloud_reconstruction) and
  validate per record; the competitors parallelise with TBB.
- **PCA box**: serial source-order f64 passes vs Trueform's parallel reductions.

# Detail sections (part A, then the part B groups)

## Part A: the two operations awaiting a competitor (coordinator, group `main`)

Lock area `w16-coverage`; holds p01-p02 (probes), m01-m03 (oriented bounds),
d00-d04 (deformation), 2026-11-17 16:52-17:38 UTC. The CPU gate read 69-100 %
in every hold (other agents' builds and a spinning DX12 test process of area
w16-fns, PID 116800, about 12 cores busy from 16:20 UTC; reported to the
integrator, not touched). Every library of a cell ran in the same hold, so the
comparison is fair, but absolute times carry that load (parallel CPU paths
suffer most: the Crater hull-facet CPU lane at Huge took 11.0 s here against
3.5 s on 2026-11-08). Raw JSON: `results/2026-11-17-windows-w16-coverage/main/`
(`raw/<hold>/`, `holds.jsonl`, `tables.md`, `agreement.json`, `scripts/`).

Runners: `scripts/crater/def-w16.rs` (the `deformation-gpu-screen` workload,
plus an iteration-limit switch, file references and a reduced warmup for
minute-long cells), `scripts/crater/cr_w16obb.rs` (Crater PCA boxes, same
protocol as the competitor runners), the unchanged
`oriented-bounds-gpu-screen` built from 8e6a1a27, `scripts/meshlib/ml_w16m.rs`
(the wave-15 MeshLib runner plus `obb-pca` and the `W16_WARM`/`W16_MIN`
overrides) and `scripts/trueform/tf_w16obb.cpp` (the wave-16 Trueform harness
with `obb-pca`). Statistics as in wave 15: competitors pool both rounds, Crater
screens give the mean of the two lane-order medians and the larger p95/tail,
tail = p99 only with >= 500 samples, else max.

### Harmonic deformation

**Crater.** `PreparedMeshDeformation` (per-mesh preparation outside the clock),
uniform weights, Jacobi-preconditioned CG, relative tolerance 1e-10; handles:
y > 0.8 moved +0.2 in x, y < -0.8 held. Lanes: cpu-only (`deform`, serial f64
CG), gpu-cpu (`deform_gpu`, double-f32 CG, result on the host; the system build
and result assembly run on the CPU inside the clock), gpu-only
(`deform_resident`, clock stopped with the displacements resident). Two
variants: **default** options (at most 1024 iterations: the site row; Huge and
Giant stop at the cap, unconverged) and **converged** (`maximum_iterations`
100000: Huge converges in 1175 iterations, Giant in 2591). The converged
variant is the like-for-like contract against MeshLib's direct solve.

**Competitors.**
- **MeshLib offers it**: `MR::Laplacian` (unit edge weights, unit vertex mass),
  `init` + `fixVertex` + `apply` inside the clock (`fresh`: its factorization
  depends on the handle set, so it belongs to the solve); `prepared` (factorized
  for this handle set before the clock, times only the back-substitution) is
  listed for information, never as MeshLib's number.
- **Trueform has no such operation** (no hit for deform, harmonic, arap,
  bilaplac, biharmonic in `include/trueform/`; `geometry/laplacian_smoothed.hpp`
  is iterative smoothing).
- **Manifold has no such operation** (`manifold.h:213 Warp(std::function)` is a
  user callback; `SmoothOut`/`SmoothByNormals` are subdivision tangents).

Site table (median ms, x1). Lead = MeshLib `fresh` / Crater lane (> 1: Crater
faster).

| Size | Crater cpu-only (default) | gpu-cpu (default) | gpu-only (default) | Crater cpu-only (converged) | gpu-cpu (converged) | gpu-only (converged) | MeshLib `fresh` | MeshLib prefactorized (info) | Lead, converged gpu-cpu | Lead, converged best lane |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small (57 it.) | 0.3990 | 0.4380 | 0.4367 | 0.3615 | 0.4052 | 0.4325 | 0.5990 | 0.0213 | 1.48x | 1.66x (cpu-only) |
| Medium (295 it.) | 58.64 | 11.33 | 7.678 | 59.27 | 12.38 | 10.51 | 80.66 | 1.582 | 6.52x | 7.67x (gpu-only) |
| Huge (1024 cap / 1175) | 4024.9 | 121.4 | 85.38 | 5407.3 | 132.1 | 99.11 | 12702.1 | 73.45 | 96.2x | 128x (gpu-only) |
| Giant (1024 cap / 2591) | 24065.1 | 707.1 | 577.8 | 59919.5 (1 call) | 1319.8 | 1187.8 | not measured: > 85 s per call (2 calls did not finish in 170 s, hold p02) | — | > 64x (bound) | > 71x (bound) |

Full table (ms). Crater: two lane orders (rounds) of N samples each; MeshLib:
both rounds pooled.

| Size | Row | one-hit | median | p95 | tail | samples | round medians | hold |
|---|---|---:|---:|---:|---:|---:|---|---|
| Small | Crater default cpu-only | 0.4284 | 0.3990 | 0.4342 | 0.4562 (max) | 200 + 200 | 0.4203 / 0.3777 | d00 |
| Small | Crater default gpu-cpu | 0.4476 | 0.4380 | 0.5591 | 0.6301 (max) | 200 + 200 | 0.4529 / 0.4230 | d00 |
| Small | Crater default gpu-only | 0.5264 | 0.4367 | 0.5404 | 0.9898 (max) | 200 + 200 | 0.4323 / 0.4411 | d00 |
| Small | Crater converged cpu-only | 0.4423 | 0.3615 | 0.4464 | 0.4798 (max) | 200 + 200 | 0.3091 / 0.4139 | d00 |
| Small | Crater converged gpu-cpu | 0.4731 | 0.4052 | 0.5271 | 0.9890 (max) | 200 + 200 | 0.4453 / 0.3650 | d00 |
| Small | Crater converged gpu-only | 0.3250 | 0.4325 | 0.4673 | 0.6078 (max) | 200 + 200 | 0.4386 / 0.4264 | d00 |
| Small | MeshLib `fresh` | 2.065 | 0.5990 | 0.7212 | 1.051 (p99) | 2400 | 0.6044 / 0.5927 | d00 |
| Small | MeshLib prefactorized (info) | 0.0582 | 0.0213 | 0.0291 | 0.0465 (p99) | 2400 | 0.0211 / 0.0215 | d00 |
| Medium | Crater default cpu-only | 63.43 | 58.64 | 64.67 | 127.5 (max) | 50 + 50 | 58.99 / 58.28 | d00 |
| Medium | Crater default gpu-cpu | 21.54 | 11.33 | 15.33 | 17.31 (max) | 50 + 50 | 12.95 / 9.713 | d00 |
| Medium | Crater default gpu-only | 9.418 | 7.678 | 8.369 | 8.617 (max) | 50 + 50 | 7.716 / 7.641 | d00 |
| Medium | Crater converged cpu-only | 57.71 | 59.27 | 67.52 | 128.6 (max) | 50 + 50 | 57.83 / 60.71 | d00 |
| Medium | Crater converged gpu-cpu | 22.52 | 12.38 | 25.69 | 41.88 (max) | 50 + 50 | 15.34 / 9.411 | d00 |
| Medium | Crater converged gpu-only | 13.60 | 10.51 | 13.97 | 14.52 (max) | 50 + 50 | 11.57 / 9.446 | d00 |
| Medium | MeshLib `fresh` | 81.85 | 80.66 | 86.70 | 131.7 (max) | 31 | 78.82 / 81.35 | d00 |
| Medium | MeshLib prefactorized (info) | 3.759 | 1.582 | 2.655 | 3.279 (p99) | 1200 | 1.575 / 1.602 | d00 |
| Huge | Crater default cpu-only | 4120.4 | 4024.9 | 4193.3 | 4193.3 (max) | 3 + 3 | 4057.1 / 3992.6 | d01 |
| Huge | Crater default gpu-cpu | 206.8 | 121.4 | 143.2 | 143.2 (max) | 3 + 3 | 133.4 / 109.4 | d01 |
| Huge | Crater default gpu-only | 95.26 | 85.38 | 88.42 | 88.42 (max) | 3 + 3 | 85.98 / 84.77 | d01 |
| Huge | Crater converged cpu-only | 5448.5 | 5407.3 | 5721.1 | 5721.1 (max) | 3 + 3 | 5341.1 / 5473.4 | d02 |
| Huge | Crater converged gpu-cpu | 231.6 | 132.1 | 159.3 | 159.3 (max) | 3 + 3 | 139.2 / 124.9 | d02 |
| Huge | Crater converged gpu-only | 105.1 | 99.11 | 103.3 | 103.3 (max) | 3 + 3 | 102.4 / 95.81 | d02 |
| Huge | MeshLib `fresh` | 12363.5 | 12702.1 | 13188.8 | 13188.8 (max) | 1 + 1 | 12702.1 (d01) / 13188.8 (d02) | d01, d02 |
| Huge | MeshLib prefactorized (info) | 68.97 | 73.45 | 97.51 | 99.95 (max) | 49 | 67.03 / 81.77 | d01, d02 |
| Giant | Crater default cpu-only | 25428.2 | 24065.1 | 24449.5 | 24449.5 (max) | 2 (one round) | 24065.1 | d03 |
| Giant | Crater default gpu-cpu | 741.1 | 707.1 | 726.5 | 726.5 (max) | 5 + 5 | 711.8 / 702.5 | d03 |
| Giant | Crater default gpu-only | 566.7 | 577.8 | 584.8 | 584.8 (max) | 5 + 5 | 578.4 / 577.3 | d03 |
| Giant | Crater converged cpu-only | 59919.5 | — | — | — | one-hit only (the reference call) | — | d04 |
| Giant | Crater converged gpu-cpu | 1582.4 | 1319.8 | 1328.8 | 1328.8 (max) | 3 + 3 | 1328.2 / 1311.4 | d04 |
| Giant | Crater converged gpu-only | 1188.3 | 1187.8 | 1204.2 | 1204.2 (max) | 3 + 3 | 1189.1 / 1186.5 | d04 |
| Giant | MeshLib `fresh` | > 85,000 | — | — | — | 0 (one-hit + 1 sample exceeded the 170 s cap) | — | p02 |

Notes:
- Reduced protocol for minute-long cells (recorded in the JSON): Huge Crater
  1 warm call + 3 samples per lane and order; MeshLib `fresh` at Huge one-hit +
  1 sample per round, one round per hold (d01 with the default Crater lanes,
  d02 with the converged ones), no warmup (`W16_WARM=0`); Giant Crater default
  cpu-only: the reference call (one-hit) + 2 samples in one order; Giant gpu
  lanes checked against that stored CPU result (`DEF_REF=file`).
- Giant MeshLib: the probe hold p02 (CPU gate 89 %) ran `fresh` with no warmup
  and one sample; the two calls did not finish within the 170 s cap. Under a
  similar load (p01, gate 100 %) Huge took 40.0 s one-hit / 26.2 s, and 12.4-13.2 s
  in d01/d02 (gate 69-72 %). The Giant number is a gap ("not measured"), and the
  lead is a lower bound from the 85 s floor.
- Small/Medium differ from wave 15 (06097e14): MeshLib `fresh` 0.60 / 80.7 ms
  here vs 0.52 / 52.9 ms there; this run's gate was 72 % (W15: 9.8 %).
- The default rows at Huge and Giant time a fixed 1024 iterations, not a
  converged solve (Giant final residual 7.3e-4 of 16.7 initial); MeshLib's direct
  solve is exact to f32 rounding, so only the converged rows are like-for-like.

**Agreement** (`agreement.json`; MeshLib `fresh` positions vs Crater converged
cpu-only positions, f32 xyz): Small max |component diff| 1.19e-7, RMS 5.7e-9,
449 of 482 positions bit-equal; Medium 1.19e-7, RMS 6.4e-9, 13,852 of 15,202;
Huge 1.19e-7, RMS 1.1e-8, 204,912 of 261,634. Handle error 0 (Crater) and
1.5e-8 (MeshLib). Crater's GPU lanes equal its CPU result within 6e-8 (Giant
converged) and bit for bit at Huge.

### Oriented bounds

Fixture: the `oriented-bounds-gpu-screen` point set (deformed sphere vertices
stretched 2.5 / 0.8, rotated 0.7 rad about z then x, translated), written by
`cr_w16obb export` (sha256 in `scripts/fixtures.sha256`).

**What each library offers.**
- **Crater**: AABB, **PCA** (`pca_box_geometry`: geometry-only one-shot PCA
  box; `oriented_bounds(.., PrincipalAxes)`: the witness-rich box) and the
  **hull-facet-frame** box (`BoundsMethod::HullFacetFrames`, the smallest box
  over every hull facet frame; the site row). Only the hull-facet box has a GPU
  path; PCA is cpu-only.
- **Trueform offers a PCA box**: `core/obb_from.hpp:241 tf::obb_from(tf::make_points(points))`
  (covariance, `eigen_of_symmetric`, projection). Measured on f32 points (it
  then computes in f32) and on the same points widened to f64 before the clock
  (computes in f64, Crater's precision).
- **MeshLib offers a PCA frame**, not a box: `MRBestFit PointAccumulator` +
  `accumulatePoints(PointCloudPart)` + `getBasicXf3f` (double accumulation),
  then the native `PointCloud::computeBoundingBox(toWorld = inverse basis)`.
  That composition of native calls is the MeshLib PCA box.
- **Manifold has no such operation** (`manifold.h`: axis-aligned `BoundingBox`
  only; no `obb`/oriented symbol).
- **Hull-facet-frame (minimum-volume) box: none of the three offers it**
  (Trueform and MeshLib only PCA; `fit_obb_alignment` in Trueform is
  registration). For the site row's workload the competitor status is "no such
  operation"; the PCA box below is the nearest operation they have.

PCA box, site table (median ms, x1; all Crater numbers are cpu-only, no GPU
path). Lead = fastest competitor / Crater `pca_box_geometry`.

| Size | Crater `pca_box_geometry` | Crater rich PCA (`oriented_bounds`) | Trueform f32 | Trueform f64 | MeshLib | Fastest competitor | Lead | Lead vs Trueform f64 (same precision) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Small (482) | 0.0030 | 0.0105 | 0.0108 | 0.0106 | 0.0125 | Trueform f64 0.0106 | 3.53x | 3.53x |
| Medium (15,202) | 0.0755 | 0.4055 | 0.0708 | 0.0989 | 0.0954 | Trueform f32 0.0708 | **0.94x** | 1.31x |
| Huge (261,634) | 0.9794 | 7.149 | 0.5981 | 0.9574 | 1.267 | Trueform f32 0.5981 | **0.61x** | 0.98x |
| Giant (1,325,954) | 6.223 | 56.93 | 2.536 | 4.754 | 5.889 | Trueform f32 2.536 | **0.41x** | 0.76x |

Hull-facet-frame box (the site row), Crater lanes only (no competitor offers it):

| Size | cpu-only median | gpu-cpu median | gpu-only | frames screened / evaluated exactly |
|---|---:|---:|---|---|
| Small | 1.065 | 0.8094 | n/a (the box is chosen by the CPU's exact finish) | — |
| Medium | 38.19 | 0.9706 | n/a | 5,286 / 2 |
| Huge | 11047.2 (3 + 3 calls, gate 83 %) | 1.193 | n/a | 61,680 / 2 |
| Giant | not run (minutes per call under this load; 86 s on 2026-11-08) | 1.906 | n/a | 285,378 / 2 |

For scale: Crater's hull-facet gpu-cpu box (a tighter box than PCA: volume
18.74 vs 19.32 at Giant) takes 1.91 ms at Giant against Trueform's PCA box
2.54 ms (f32) and MeshLib's 5.89 ms. This is not a like-for-like lead.

Full table (ms):

| Size | Row | one-hit | median | p95 | tail | samples | round medians | hold |
|---|---|---:|---:|---:|---:|---:|---|---|
| Small | Crater `pca_box_geometry` | 0.0347 | 0.0030 | 0.0031 | 0.0031 (p99) | 3000 | 0.0030 | m01 |
| Small | Crater rich PCA | 0.0672 | 0.0105 | 0.0153 | 0.0169 (p99) | 3000 | 0.0105 | m01 |
| Small | Trueform f32 | 0.0220 | 0.0108 | 0.0112 | 0.0139 (p99) | 6000 | 0.0107 / 0.0108 | m01 |
| Small | Trueform f64 | 0.0216 | 0.0106 | 0.0110 | 0.0147 (p99) | 6000 | 0.0106 / 0.0102 | m01 |
| Small | MeshLib | 1.639 | 0.0125 | 0.0258 | 0.0439 (p99) | 6000 | 0.0127 / 0.0123 | m01 |
| Small | Crater hull-facet cpu-only | 0.7291 | 1.065 | 2.046 | 2.948 (max) | 300 + 300 | 0.9487 / 1.182 | m01 |
| Small | Crater hull-facet gpu-cpu | 1.117 | 0.8094 | 2.038 | 5.492 (max) | 300 + 300 | 0.9677 / 0.6510 | m01 |
| Medium | Crater `pca_box_geometry` | 0.1045 | 0.0755 | 0.0845 | 0.1077 (p99) | 2000 | 0.0755 | m01 |
| Medium | Crater rich PCA | 0.4597 | 0.4055 | 0.4570 | 0.4830 (p99) | 2000 | 0.4055 | m01 |
| Medium | Trueform f32 | 0.6235 | 0.0708 | 0.1511 | 0.5165 (p99) | 4000 | 0.0716 / 0.0694 | m01 |
| Medium | Trueform f64 | 0.8558 | 0.0989 | 0.1706 | 0.3918 (p99) | 4000 | 0.0950 / 0.1049 | m01 |
| Medium | MeshLib | 0.7036 | 0.0954 | 0.1485 | 0.3129 (p99) | 4000 | 0.0959 / 0.0946 | m01 |
| Medium | Crater hull-facet cpu-only | 44.40 | 38.19 | 50.84 | 56.58 (max) | 60 + 60 | 39.03 / 37.36 | m01 |
| Medium | Crater hull-facet gpu-cpu | 7.919 | 0.9706 | 1.179 | 1.325 (max) | 60 + 60 | 0.9540 / 0.9872 | m01 |
| Huge | Crater `pca_box_geometry` | 0.9267 | 0.9794 | 1.422 | 1.459 (p99) | 1000 | 0.9794 | m02 |
| Huge | Crater rich PCA | 6.839 | 7.149 | 11.59 | 15.52 (max) | 235 | 7.149 | m02 |
| Huge | Trueform f32 | 1.950 | 0.5981 | 1.562 | 2.375 (p99) | 2000 | 0.6768 / 0.5540 | m02 |
| Huge | Trueform f64 | 2.515 | 0.9574 | 2.133 | 3.185 (p99) | 2000 | 0.9183 / 0.9944 | m02 |
| Huge | MeshLib | 2.509 | 1.267 | 1.762 | 2.696 (p99) | 2000 | 1.266 / 1.268 | m02 |
| Huge | Crater hull-facet cpu-only | 11202.3 | 11047.2 | 11295.9 | 11295.9 (max) | 3 + 3 | 11121.9 / 10972.5 | m02 |
| Huge | Crater hull-facet gpu-cpu | 18.38 | 1.193 | 1.407 | 1.407 (max) | 3 + 3 | 1.260 / 1.127 | m02 |
| Giant | Crater `pca_box_geometry` | 5.127 | 6.223 | 7.187 | 7.470 (max) | 416 | 6.223 | m03 |
| Giant | Crater rich PCA | 62.58 | 56.93 | 65.52 | 71.77 (max) | 45 | 56.93 | m03 |
| Giant | Trueform f32 | 4.603 | 2.536 | 3.910 | 5.036 (p99) | 1000 | 2.768 / 2.297 | m03 |
| Giant | Trueform f64 | 8.433 | 4.754 | 7.578 | 9.026 (p99) | 933 | 5.500 / 4.278 | m03 |
| Giant | MeshLib | 8.161 | 5.889 | 6.602 | 7.365 (p99) | 863 | 5.863 / 5.905 | m03 |
| Giant | Crater hull-facet gpu-cpu | 2.294 | 1.906 | 2.219 | 2.219 (max) | 10 + 10 | 1.851 / 1.961 | m03 |

Notes:
- `PreparedOrientedBounds::bounds(PrincipalAxes)` was also timed (0.0001 ms at
  every size): the prepared object caches the PCA box after its first call, so
  that number is a cache read, not a computation, and is not used.
- Giant hull-facet: the reference was the first GPU call (`OBB_GPU_REFERENCE=1`,
  the CPU lane takes minutes under this load); Small to Huge were checked bit for
  bit against the CPU box in the same process.

**Agreement** (`agreement.json`, PCA box volume and extents vs Crater
`pca_box_geometry`): Trueform f64 within 6e-14 relative (the same box to f64
rounding); Crater rich PCA within 6e-14; Trueform f32 within 1.7e-7 and MeshLib
within 5.1e-7 relative (f32 projection).

**Behind (reported, not optimised).** PCA box from Medium up: Crater
`pca_box_geometry` is 0.94x / 0.61x / 0.41x of Trueform's f32 box and 0.98x /
0.76x of its f64 box at Huge / Giant; MeshLib is about even at Giant (0.95x).
Hypothesis: `pca_box_geometry` (`oriented_bounds.rs:757`) is a serial pass in
source order (f64 covariance, then a second serial support pass), deterministic
by design; Trueform's `obb_from` runs both passes as TBB parallel reductions on
16 threads, and its f32 variant also halves the arithmetic width. The rich PCA
box (`oriented_bounds`) adds the sorted-point gather and witnesses (5-9x the
geometry-only time).

## Wave 16 coverage: intersection graphs, arrangements, outer shells, domains (group `isect`)

Crater (crater-mesh origin/dev 8e6a1a27, prebuilt rlib) against Trueform 0.9.17,
MeshLib 3.2.0.29 and Manifold (0d9abcd7) on Windows (Ryzen 9 7950X, shared host).
Lock area `w16-cov-isect`. All five operation groups are **CPU-only in Crater**
(`benchmarks/reports/FEATURE_OPERATION_INVENTORY.md` rows 15-19: "No dedicated GPU API
found"), so every table has the `cpu-only` lane and **no GPU path (gpu-cpu /
gpu-only: n/a)**. COPIES = 1. Raw JSON:
`benchmarks/reports/runs/2026-11-17-windows-w16-coverage/isect/` (`raw/<hold>/`,
`holds.jsonl`, `results.json`, `tables.md`, `functional/` refusal records,
`scripts/`). Table rules (`summarize.py`): latest hold per cell; competitors pool
round 1 (before Crater) and round 2 (after Crater, reverse order); Crater runs once
between them; nearest-rank quantiles; tail = max (no cell reached 500 samples).
"Crater cpu-only" in the site tables is the faster of Crater's `prepared` /
`oneshot` variants and each competitor its faster variant; the full tables list
both. Lead = fastest competitor median / Crater median (> 1: Crater ahead).

Holds ran while other agents compiled: the 10-s CPU gate read 17-27 % in most
holds (recorded per hold in `holds.jsonl`); all libraries of a cell ran in the
same hold, interleaved, so the comparison is fair but absolute numbers carry that
background load.

### Workloads and fixtures

- **Deformed-sphere family** (binary graph, binary arrangement, self graph): A =
  `scratch-w15-coverage-points/fixtures/<size>.sfp` (960 / 30,400 / 523,264 /
  2,651,904 triangles); B = A rotated 0.4 rad about (1,2,3) and translated by
  (0.43, 0.29, 0.17) (f64, rounded to f32); soup = A u B (two closed,
  mutually intersecting components). One closed intersection curve family
  (3 loops at Small, 1 loop from Medium up).
- **Exact icosphere family** (self arrangement, outer shell, N-mesh graph,
  domains): unit icosphere level 3/5/7/8 (1,280 / 20,480 / 327,680 / 1,310,720
  triangles; Giant is half the deformed Giant), positions on the 2^-20 grid;
  B = (y,-x,z)+(0.375,0.25,0.125) and C = (x,-z,y)+(-0.25,0.3125,-0.1875) are
  exactly congruent copies (no rounding); soup = A u B; N-mesh = A, B, C.
  Domains input = Trueform's self arrangement of the ico soup welded with
  `tf::cleaned` (`ico-<size>-tfarr.sfp`; closed, non-manifold along the curve,
  4 volumetric domains), the same file for both libraries.
  **Why a second family:** Crater's self arrangement (the core of
  self-arrangement, outer shell and the N-mesh graph with >= 3 inputs) refuses the
  deformed sphere itself at every size, and it also refuses the radially
  normalised sphere, rounded rigid copies of an icosphere and the quantised
  icosphere at Medium and above (see "Crater refusals" below). The icosphere
  family is the one where Crater runs at Small; at Medium+ Crater refuses there
  too, so those cells carry competitor numbers only.
- Generators and sha256: `gen_fixtures.py`, `gen_ico.py`,
  `fixtures/sha256*.txt` (copied to `scripts/`).

### Runners and variants

`cr_w16i.rs` (Crater), `tf_w16i.cpp` (Trueform, harness from the w15 template),
`ml_w16i.rs` (MeshLib); NOTES.md lists every native call. `prepared` = per-operand
acceleration structures built before the clock (Crater `MeshCollider` BVH;
Trueform face membership + manifold edge link + AABB tree, exactly what its
one-shot call builds; MeshLib's cached `AABBTree`); `oneshot` = everything inside
the clock (MeshLib: `invalidateCaches()` inside the clock). Threads: Crater rayon
default (32 logical CPUs), Trueform 16 TBB threads, MeshLib TBB default.

### Crater refusals (functional records, `functional/`)

| Input (self arrangement unless noted) | Small | Medium | Huge | Giant |
|---|---|---|---|---|
| deformed sphere A alone | refuses: Contact (22, 74) Segment "collapsed to output vertex 23" | refuses: (76, 310) -> vertex 77 | refuses: (29, 568) -> vertex 30 | `LimitExceeded` candidate pairs 8,000,001 > 8,000,000 |
| deformed A u B soup | refuses (same pair as A) | refuses (same pair as A) | `LimitExceeded` workspace bytes 2,147,483,912 > 2 GiB | `LimitExceeded` candidate pairs |
| round sphere (A radially normalised), A and A u B | runs | refuses: (167, 169) -> vertex 165 | - | - |
| icosphere (quantised), A and exact-copy soup | runs (timed below) | refuses: (266, 271) -> vertex 2677; B alone (9738, 9743) | A alone: (8, 10) -> vertex 40970; soup: workspace limit | A alone: workspace limit; soup: candidate-pair limit |
| binary arrangement, deformed A, B | runs | runs | refuses: Contact (149804, 220428) "has no atomic output edge" | refuses: (224069, 569604) "collapsed to output vertex 1326120" |
| binary arrangement, icosphere A, B | runs | runs | refuses: (47533, 292674) "collapsed to output vertex 164716" | refuses: (47663, 1076615) "collapsed to output vertex 655818" |

Records: `functional/crater-self-arrangement-*.{json,err}` (prep and functional holds,
untimed) and the timed holds' `.err` files.

The flagged pairs share exactly one vertex. An exact rational check of the Small
pair (22, 74) (`fixtures`, Python `fractions`) shows triangle 22 lies strictly on
one side of triangle 74's plane except for the shared vertex 23, so the true
contact is that vertex only; Crater nevertheless reports a `Segment` contact and
then refuses because its two endpoints map to the same f32 output vertex.
Hypothesis (not investigated further, Crater not modified): the
`DistinctTriangles` self pass keeps a degenerate (zero-length) segment contact
at a shared vertex of two nearly coplanar fan triangles, and the
shared-topology filter that should drop contacts "confined to an existing shared
vertex" does not catch it. The binary-arrangement refusals at Huge/Giant are
A-B pairs: a short exact intersection segment whose two endpoints round to the
same f32 output vertex (or lose their atomic output edge), which Crater refuses
to certify instead of emitting; Trueform and MeshLib emit f32 output there.
Consequence: Crater's self arrangement, outer shell and N-mesh graph
(>= 3 inputs) currently run only at Small (and on specially constructed inputs);
the binary arrangement runs at Small/Medium. At Huge/Giant the default limits
(8 M candidate pairs, 2 GiB workspace) are also exceeded by the self pass, which
enumerates every vertex-sharing pair.

### Binary intersection graph (`intersection.binary-self-graphs`, binary part)

Crater: `trace_mesh_intersection` (oneshot) / `MeshColliderInstance::trace_intersection`
(prepared), default options (exact predicates, coplanar `PairPolygons`). Lane:
cpu-only; no GPU path (gpu-cpu / gpu-only: n/a). Workload: deformed A vs rigidly
moved B.

- **Trueform: offers** `tf::make_intersection_curves(p0, p1)`
  (`intersect/make_intersection_curves.hpp:47`, default `intersect_mode::sos`).
- **MeshLib: offers** `findIntersectionContours(A, B)` (`MRMeshBoolean.rs:1127`;
  internally `findCollidingEdgeTrisPrecise` + `orderIntersectionContours` +
  `getOneMeshIntersectionContours`).
- **Manifold: has no such operation** (see the Manifold section at the end).

Contract differences: Crater returns f64 points with per-point occurrences
(triangle pair, features, barycentrics), segments with source pairs, paths,
junctions, point contacts and coplanar overlap polygons. Trueform returns a
`curves_buffer` (f32 points + paths; SoS, no coplanar polygons). MeshLib returns
f32 point polylines only (SoS on integer-converted f32). Crater does strictly
more per call.

Agreement: Small/Medium identical (226 / 1,378 segments; 3 / 1 closed loops, all
three libraries). **Huge/Giant: segment counts agree (5,772 / 12,986) but
Crater's graph is fragmented**: 6,465 / 18,102 points in 693 / 5,116 open paths,
where Trueform and MeshLib return one closed loop with 5,772 / 12,986 points.
693 = 6,465 - 5,772, i.e. each break is one duplicated point that Crater failed to
identify (hypothesis: point identity keyed by construction-dependent positions
rather than exact features when both features are edges at these triangle
sizes). Verdict: counts agree, connectivity disagrees at Huge/Giant (Crater
defect, reported, not fixed).

Behind MeshLib at every size (0.17x Small to 0.02x Giant); ahead of Trueform at Small
(1.85x), behind it from Medium (0.27x / 0.11x / 0.08x). Hypotheses: (1) prepared Crater still does O(n) work per
call (Giant prepared 149 ms vs oneshot 211 ms, so building two BVHs is only
~60 ms of it; per-call per-triangle allocations and provenance assembly
dominate, while MeshLib's prepared call is 3 ms); (2) Crater builds full
provenance in f64 for every point. Like-for-like oneshot (all trees inside the
clock) Crater is closer: Giant 211 ms vs Trueform 102 ms / MeshLib 106 ms (0.48x).

**Site table** (median ms; cpu-only = Crater best variant; competitor = its best variant; lead = fastest competitor / Crater):

| Size | Crater cpu-only | Trueform | MeshLib | Fastest competitor | Lead |
|---|---|---|---|---|---|
| small | 0.840 (prepared) | 1.558 (oneshot) | 0.143 (prepared) | meshlib 0.143 | 0.17x |
| medium | 9.314 (prepared) | 2.550 (prepared) | 0.359 (prepared) | meshlib 0.359 | 0.04x |
| huge | 51.9 (prepared) | 5.657 (prepared) | 1.526 (prepared) | meshlib 1.526 | 0.03x |
| giant | 149.3 (prepared) | 12.3 (prepared) | 3.050 (prepared) | meshlib 3.050 | 0.02x |

**Full table:**

| Size | Library | Variant | One-hit | Median | p95 | Tail | n | Round medians | Hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater | oneshot | 1.364 | 1.071 | 1.108 | 1.168 (max) | 200 | 1.071 | h20261117T133043Z |
| small | crater | prepared | 1.545 | 0.840 | 0.932 | 1.052 (max) | 200 | 0.840 | h20261117T133043Z |
| small | meshlib | oneshot | 1.868 | 0.423 | 0.596 | 1.365 (max) | 400 | 0.472, 0.386 | h20261117T133043Z |
| small | meshlib | prepared | 1.271 | 0.143 | 0.180 | 0.266 (max) | 400 | 0.149, 0.141 | h20261117T133043Z |
| small | trueform | oneshot | 3.308 | 1.558 | 1.792 | 2.118 (max) | 400 | 1.611, 1.507 | h20261117T133043Z |
| small | trueform | prepared | 2.957 | 1.616 | 2.089 | 3.133 (max) | 400 | 1.595, 1.695 | h20261117T133043Z |
| medium | crater | oneshot | 12.3 | 10.4 | 11.1 | 12.7 (max) | 100 | 10.4 | h20261117T133043Z |
| medium | crater | prepared | 11.0 | 9.314 | 10.3 | 10.7 (max) | 100 | 9.314 | h20261117T133043Z |
| medium | meshlib | oneshot | 3.881 | 1.717 | 1.904 | 2.288 (max) | 200 | 1.724, 1.713 | h20261117T133043Z |
| medium | meshlib | prepared | 1.731 | 0.359 | 0.482 | 1.066 (max) | 200 | 0.367, 0.351 | h20261117T133043Z |
| medium | trueform | oneshot | 6.588 | 3.332 | 3.715 | 4.494 (max) | 200 | 3.384, 3.284 | h20261117T133043Z |
| medium | trueform | prepared | 4.184 | 2.550 | 2.927 | 3.253 (max) | 200 | 2.431, 2.638 | h20261117T133043Z |
| huge | crater | oneshot | 69.5 | 64.6 | 71.4 | 72.4 (max) | 25 | 64.6 | h20261117T134101Z |
| huge | crater | prepared | 54.1 | 51.9 | 57.8 | 59.5 (max) | 25 | 51.9 | h20261117T134101Z |
| huge | meshlib | oneshot | 29.0 | 19.1 | 28.7 | 29.7 (max) | 50 | 23.1, 18.4 | h20261117T134101Z |
| huge | meshlib | prepared | 2.062 | 1.526 | 5.140 | 12.0 (max) | 50 | 1.603, 1.463 | h20261117T134101Z |
| huge | trueform | oneshot | 66.2 | 23.7 | 59.4 | 104.8 (max) | 50 | 28.3, 22.5 | h20261117T134101Z |
| huge | trueform | prepared | 8.213 | 5.657 | 6.106 | 6.389 (max) | 50 | 5.767, 5.596 | h20261117T134101Z |
| giant | crater | oneshot | 224.7 | 210.8 | 216.5 | 216.5 (max) | 9 | 210.8 | h20261117T134401Z |
| giant | crater | prepared | 147.7 | 149.3 | 154.7 | 154.7 (max) | 9 | 149.3 | h20261117T134401Z |
| giant | meshlib | oneshot | 116.9 | 108.3 | 122.8 | 122.8 (max) | 18 | 105.9, 112.9 | h20261117T134401Z |
| giant | meshlib | prepared | 4.758 | 3.050 | 3.532 | 3.532 (max) | 18 | 3.000, 3.264 | h20261117T134401Z |
| giant | trueform | oneshot | 98.6 | 102.0 | 136.4 | 136.4 (max) | 18 | 101.1, 102.9 | h20261117T134401Z |
| giant | trueform | prepared | 12.2 | 12.3 | 13.2 | 13.2 (max) | 18 | 12.1, 12.6 | h20261117T134401Z |

**Outputs (agreement input):**

- small crater oneshot: `{"points": 226, "segments": 226, "paths": 3, "closed_paths": 3, "path_points": 229, "junctions": 0, "point_contacts": 0, "coplanar_overlaps": 0}`
- small crater prepared: `{"points": 226, "segments": 226, "paths": 3, "closed_paths": 3, "path_points": 229, "junctions": 0, "point_contacts": 0, "coplanar_overlaps": 0}`
- small meshlib oneshot: `{"paths": 3, "closed_paths": 3, "path_points": 229, "segments": 226}`
- small meshlib prepared: `{"paths": 3, "closed_paths": 3, "path_points": 229, "segments": 226}`
- small trueform oneshot: `{"points": 226, "paths": 3, "closed_paths": 3, "path_points": 229, "segments": 226}`
- small trueform prepared: `{"points": 226, "paths": 3, "closed_paths": 3, "path_points": 229, "segments": 226}`
- medium crater oneshot: `{"points": 1378, "segments": 1378, "paths": 1, "closed_paths": 1, "path_points": 1379, "junctions": 0, "point_contacts": 0, "coplanar_overlaps": 0}`
- medium crater prepared: `{"points": 1378, "segments": 1378, "paths": 1, "closed_paths": 1, "path_points": 1379, "junctions": 0, "point_contacts": 0, "coplanar_overlaps": 0}`
- medium meshlib oneshot: `{"paths": 1, "closed_paths": 1, "path_points": 1379, "segments": 1378}`
- medium meshlib prepared: `{"paths": 1, "closed_paths": 1, "path_points": 1379, "segments": 1378}`
- medium trueform oneshot: `{"points": 1378, "paths": 1, "closed_paths": 1, "path_points": 1379, "segments": 1378}`
- medium trueform prepared: `{"points": 1378, "paths": 1, "closed_paths": 1, "path_points": 1379, "segments": 1378}`
- huge crater oneshot: `{"points": 6465, "segments": 5772, "paths": 693, "closed_paths": 0, "path_points": 6465, "junctions": 0, "point_contacts": 0, "coplanar_overlaps": 0}`
- huge crater prepared: `{"points": 6465, "segments": 5772, "paths": 693, "closed_paths": 0, "path_points": 6465, "junctions": 0, "point_contacts": 0, "coplanar_overlaps": 0}`
- huge meshlib oneshot: `{"paths": 1, "closed_paths": 1, "path_points": 5773, "segments": 5772}`
- huge meshlib prepared: `{"paths": 1, "closed_paths": 1, "path_points": 5773, "segments": 5772}`
- huge trueform oneshot: `{"points": 5772, "paths": 1, "closed_paths": 1, "path_points": 5773, "segments": 5772}`
- huge trueform prepared: `{"points": 5772, "paths": 1, "closed_paths": 1, "path_points": 5773, "segments": 5772}`
- giant crater oneshot: `{"points": 18102, "segments": 12986, "paths": 5116, "closed_paths": 0, "path_points": 18102, "junctions": 0, "point_contacts": 0, "coplanar_overlaps": 0}`
- giant crater prepared: `{"points": 18102, "segments": 12986, "paths": 5116, "closed_paths": 0, "path_points": 18102, "junctions": 0, "point_contacts": 0, "coplanar_overlaps": 0}`
- giant meshlib oneshot: `{"paths": 1, "closed_paths": 1, "path_points": 12987, "segments": 12986}`
- giant meshlib prepared: `{"paths": 1, "closed_paths": 1, "path_points": 12987, "segments": 12986}`
- giant trueform oneshot: `{"points": 12986, "paths": 1, "closed_paths": 1, "path_points": 12987, "segments": 12986}`
- giant trueform prepared: `{"points": 12986, "paths": 1, "closed_paths": 1, "path_points": 12987, "segments": 12986}`

### Binary arrangement (`arrangement.embedded`, binary part)

Crater: `arrange_mesh_intersection` / `arrange_intersection` -> two arranged meshes
(A split along the curve, B split along the curve) with vertex and triangle
provenance and embedded points/edges. cpu-only; no GPU path.

- **Trueform: offers** `tf::make_mesh_arrangements(p0, p1)`
  (`cut/make_mesh_arrangements.hpp:146`): one merged, welded mesh with tag labels
  (operand) and face labels (source face); triangle provenance only.
- **MeshLib: offers, as a composition of its public cut pipeline** (what
  `boolean()` runs before classification): `getVectorConverters` ->
  `findCollidingEdgeTrisPrecise` -> `orderIntersectionContours` ->
  `getOneMeshIntersectionContours(outA, outB)` -> `cutMesh` on a copy of A and a
  copy of B (`MRContoursCut.rs:689`; copies inside the clock, median `clone_ms`
  0.002 ms Small to 18-21 ms Giant, reported in the outputs). No provenance
  beyond MeshLib's face maps. `boolean()` with `outPreCutA/B` was tried and
  rejected: it returns the uncut meshes plus contours (960 faces in, 960 out).
- **Manifold: has no such operation.**

Agreement: Small/Medium MeshLib's cut meshes equal Crater's per operand exactly
(708 v / 1,412 t and 16,580 v / 33,156 t per operand; areas agree to 1e-8);
Trueform's merged mesh has the same total faces (2,824 / 66,312) and the welded
vertex count (1,190 = 2 x 708 - 226). Huge/Giant: Crater refuses
(`UncertifiableMaterialization`, see refusals), on both the deformed and the
exact icosphere family (`arrangement-ico` rows; Trueform/MeshLib run there).

Behind MeshLib at Small/Medium (0.18x / 0.09x); ahead of Trueform at Small (1.83x),
behind it at Medium (0.33x).
Hypothesis: Crater certifies every split triangle and assembles full vertex /
triangle provenance and embedded-edge records per operand; MeshLib only cuts.

**Site table** (median ms; cpu-only = Crater best variant; competitor = its best variant; lead = fastest competitor / Crater):

| Size | Crater cpu-only | Trueform | MeshLib | Fastest competitor | Lead |
|---|---|---|---|---|---|
| small | 2.454 (prepared) | 4.493 (oneshot) | 0.451 (prepared) | meshlib 0.451 | 0.18x |
| medium | 22.4 (prepared) | 7.433 (prepared) | 1.929 (prepared) | meshlib 1.929 | 0.09x |
| huge | refused/failed | 30.4 (prepared) | 15.1 (prepared) | meshlib 15.1 | - |
| giant | refused/failed | 118.9 (prepared) | 62.6 (prepared) | meshlib 62.6 | - |

**Full table:**

| Size | Library | Variant | One-hit | Median | p95 | Tail | n | Round medians | Hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater | oneshot | 3.360 | 2.679 | 2.745 | 3.666 (max) | 200 | 2.679 | h20261117T133043Z |
| small | crater | prepared | 3.426 | 2.454 | 2.626 | 3.382 (max) | 200 | 2.454 | h20261117T133043Z |
| small | meshlib | oneshot | 2.783 | 0.691 | 0.834 | 1.002 (max) | 400 | 0.731, 0.657 | h20261117T133043Z |
| small | meshlib | prepared | 2.232 | 0.451 | 0.530 | 0.821 (max) | 400 | 0.470, 0.437 | h20261117T133043Z |
| small | trueform | oneshot | 6.371 | 4.493 | 5.626 | 7.713 (max) | 400 | 4.408, 4.686 | h20261117T133043Z |
| small | trueform | prepared | 7.080 | 4.536 | 5.306 | 5.792 (max) | 400 | 4.646, 4.419 | h20261117T133043Z |
| medium | crater | oneshot | 25.5 | 23.7 | 28.4 | 30.6 (max) | 50 | 23.7 | h20261117T133043Z |
| medium | crater | prepared | 27.4 | 22.4 | 24.4 | 26.0 (max) | 53 | 22.4 | h20261117T133043Z |
| medium | meshlib | oneshot | 7.993 | 3.257 | 3.764 | 6.563 (max) | 200 | 3.176, 3.362 | h20261117T133043Z |
| medium | meshlib | prepared | 5.046 | 1.929 | 2.296 | 2.740 (max) | 200 | 1.962, 1.801 | h20261117T133043Z |
| medium | trueform | oneshot | 12.2 | 7.462 | 9.643 | 12.7 (max) | 200 | 7.435, 7.492 | h20261117T133043Z |
| medium | trueform | prepared | 9.372 | 7.433 | 10.9 | 12.7 (max) | 200 | 6.928, 8.056 | h20261117T133043Z |
| huge | crater | oneshot | failed: thread 'main' (6668) panicked at crater/cr_w16i.rs:192:113: called `Result::unwrap()` on an `Err` value: UncertifiableMaterialization { operand: A, message: "co | | | | | | h20261117T134101Z |
| huge | crater | prepared | failed: thread 'main' (158292) panicked at crater/cr_w16i.rs:195:91: called `Result::unwrap()` on an `Err` value: UncertifiableMaterialization { operand: A, message: "c | | | | | | h20261117T134101Z |
| huge | meshlib | oneshot | 40.2 | 32.8 | 36.5 | 39.4 (max) | 50 | 31.6, 33.5 | h20261117T134101Z |
| huge | meshlib | prepared | 18.4 | 15.1 | 16.5 | 17.8 (max) | 50 | 15.5, 15.1 | h20261117T134101Z |
| huge | trueform | oneshot | 49.2 | 44.3 | 54.8 | 69.8 (max) | 50 | 45.7, 43.5 | h20261117T134101Z |
| huge | trueform | prepared | 33.8 | 30.4 | 110.1 | 218.9 (max) | 50 | 29.5, 38.2 | h20261117T134101Z |
| giant | crater | oneshot | failed: thread 'main' (124536) panicked at crater/cr_w16i.rs:192:113: called `Result::unwrap()` on an `Err` value: UncertifiableMaterialization { operand: A, message: " | | | | | | h20261117T134742Z |
| giant | crater | prepared | failed: thread 'main' (102828) panicked at crater/cr_w16i.rs:195:91: called `Result::unwrap()` on an `Err` value: UncertifiableMaterialization { operand: A, message: "c | | | | | | h20261117T134742Z |
| giant | meshlib | oneshot | 187.6 | 172.8 | 192.5 | 192.5 (max) | 18 | 174.3, 169.0 | h20261117T134742Z |
| giant | meshlib | prepared | 83.7 | 62.6 | 93.1 | 93.1 (max) | 18 | 62.6, 63.0 | h20261117T134742Z |
| giant | trueform | oneshot | 253.8 | 206.4 | 251.7 | 251.7 (max) | 18 | 224.4, 204.8 | h20261117T134742Z |
| giant | trueform | prepared | 122.3 | 118.9 | 151.8 | 151.8 (max) | 18 | 119.1, 118.9 | h20261117T134742Z |

**Outputs (agreement input):**

- small crater oneshot: `{"a_vertices": 708, "a_triangles": 1412, "a_embedded_points": 226, "a_embedded_edges": 226, "a_area": 13.609401324097698, "a_signed_volume": 4.132550009838349, "b_vertices": 708, "b_triangles": 1412, "b_embedded_points": 226, "b_embedded_edges": 226, "b_area": 13.609401398937495, "b_signed_volume": 4.132550011404834, "total_vertices": 1416, "total_triangles": 2824}`
- small crater prepared: `{"a_vertices": 708, "a_triangles": 1412, "a_embedded_points": 226, "a_embedded_edges": 226, "a_area": 13.609401324097698, "a_signed_volume": 4.132550009838349, "b_vertices": 708, "b_triangles": 1412, "b_embedded_points": 226, "b_embedded_edges": 226, "b_area": 13.609401398937495, "b_signed_volume": 4.132550011404834, "total_vertices": 1416, "total_triangles": 2824}`
- small meshlib oneshot: `{"a_vertices": 708, "a_faces": 1412, "a_area": 13.609401358774928, "a_signed_volume": 4.132550009897867, "b_vertices": 708, "b_faces": 1412, "b_area": 13.609401409762498, "b_signed_volume": 4.132550011614116, "clone_ms": 0.0017000000000000001}`
- small meshlib prepared: `{"a_vertices": 708, "a_faces": 1412, "a_area": 13.609401358774928, "a_signed_volume": 4.132550009897867, "b_vertices": 708, "b_faces": 1412, "b_area": 13.609401409762498, "b_signed_volume": 4.132550011614116, "clone_ms": 0.0018}`
- small trueform oneshot: `{"tag_labels": 2824, "vertices": 1190, "faces": 2824, "degenerate_faces": 0, "boundary_edges": 0, "nonmanifold_edges": 226, "inconsistent_edges": 0, "unreferenced_vertices": 0, "bit_equal_duplicate_vertices": 0, "signed_volume": 8.265100020352975, "area": 27.218802712364614}`
- small trueform prepared: `{"tag_labels": 2824, "vertices": 1190, "faces": 2824, "degenerate_faces": 0, "boundary_edges": 0, "nonmanifold_edges": 226, "inconsistent_edges": 0, "unreferenced_vertices": 0, "bit_equal_duplicate_vertices": 0, "signed_volume": 8.265100020352975, "area": 27.218802712364614}`
- medium crater oneshot: `{"a_vertices": 16580, "a_triangles": 33156, "a_embedded_points": 1378, "a_embedded_edges": 1378, "a_area": 13.988891498383712, "a_signed_volume": 4.218319882402578, "b_vertices": 16580, "b_triangles": 33156, "b_embedded_points": 1378, "b_embedded_edges": 1378, "b_area": 13.98889150085325, "b_signed_volume": 4.2183198835801585, "total_vertices": 33160, "total_triangles": 66312}`
- medium crater prepared: `{"a_vertices": 16580, "a_triangles": 33156, "a_embedded_points": 1378, "a_embedded_edges": 1378, "a_area": 13.988891498383712, "a_signed_volume": 4.218319882402578, "b_vertices": 16580, "b_triangles": 33156, "b_embedded_points": 1378, "b_embedded_edges": 1378, "b_area": 13.98889150085325, "b_signed_volume": 4.2183198835801585, "total_vertices": 33160, "total_triangles": 66312}`
- medium meshlib oneshot: `{"a_vertices": 16580, "a_faces": 33156, "a_area": 13.988891494470366, "a_signed_volume": 4.218319882356398, "b_vertices": 16580, "b_faces": 33156, "b_area": 13.988891499032626, "b_signed_volume": 4.21831988360278, "clone_ms": 0.06760000000000001}`
- medium meshlib prepared: `{"a_vertices": 16580, "a_faces": 33156, "a_area": 13.988891494470366, "a_signed_volume": 4.218319882356398, "b_vertices": 16580, "b_faces": 33156, "b_area": 13.988891499032626, "b_signed_volume": 4.21831988360278, "clone_ms": 0.17909999999999998}`
- medium trueform oneshot: `{"tag_labels": 66312, "vertices": 31782, "faces": 66312, "degenerate_faces": 0, "boundary_edges": 0, "nonmanifold_edges": 1378, "inconsistent_edges": 0, "unreferenced_vertices": 0, "bit_equal_duplicate_vertices": 0, "signed_volume": 8.436639766002113, "area": 27.9777829994922}`
- medium trueform prepared: `{"tag_labels": 66312, "vertices": 31782, "faces": 66312, "degenerate_faces": 0, "boundary_edges": 0, "nonmanifold_edges": 1378, "inconsistent_edges": 0, "unreferenced_vertices": 0, "bit_equal_duplicate_vertices": 0, "signed_volume": 8.436639766002113, "area": 27.9777829994922}`
- huge meshlib oneshot: `{"a_vertices": 267406, "a_faces": 534808, "a_area": 14.002503515142072, "a_signed_volume": 4.221339084789268, "b_vertices": 267406, "b_faces": 534808, "b_area": 14.002503518764115, "b_signed_volume": 4.221339085050703, "clone_ms": 3.161}`
- huge meshlib prepared: `{"a_vertices": 267406, "a_faces": 534808, "a_area": 14.002503515142072, "a_signed_volume": 4.221339084789268, "b_vertices": 267406, "b_faces": 534808, "b_area": 14.002503518764115, "b_signed_volume": 4.221339085050703, "clone_ms": 3.2849}`
- huge trueform oneshot: `{"tag_labels": 1069616, "vertices": 529040, "faces": 1069616, "degenerate_faces": 0, "boundary_edges": 0, "nonmanifold_edges": 5772, "inconsistent_edges": 0, "unreferenced_vertices": 0, "bit_equal_duplicate_vertices": 0, "signed_volume": 8.442678169831852, "area": 28.005007031565583}`
- huge trueform prepared: `{"tag_labels": 1069616, "vertices": 529040, "faces": 1069616, "degenerate_faces": 0, "boundary_edges": 0, "nonmanifold_edges": 5772, "inconsistent_edges": 0, "unreferenced_vertices": 0, "bit_equal_duplicate_vertices": 0, "signed_volume": 8.442678169831852, "area": 28.005007031565583}`
- giant meshlib oneshot: `{"a_vertices": 1338940, "a_faces": 2677876, "a_area": 14.003341980362478, "a_signed_volume": 4.221513620001225, "b_vertices": 1338940, "b_faces": 2677876, "b_area": 14.00334197868137, "b_signed_volume": 4.221513619590174, "clone_ms": 18.3883}`
- giant meshlib prepared: `{"a_vertices": 1338940, "a_faces": 2677876, "a_area": 14.003341980362478, "a_signed_volume": 4.221513620001225, "b_vertices": 1338940, "b_faces": 2677876, "b_area": 14.00334197868137, "b_signed_volume": 4.221513619590174, "clone_ms": 20.6661}`
- giant trueform oneshot: `{"tag_labels": 5355752, "vertices": 2664894, "faces": 5355752, "degenerate_faces": 0, "boundary_edges": 0, "nonmanifold_edges": 12986, "inconsistent_edges": 0, "unreferenced_vertices": 0, "bit_equal_duplicate_vertices": 0, "signed_volume": 8.443027239592857, "area": 28.00668395788915}`
- giant trueform prepared: `{"tag_labels": 5355752, "vertices": 2664894, "faces": 5355752, "degenerate_faces": 0, "boundary_edges": 0, "nonmanifold_edges": 12986, "inconsistent_edges": 0, "unreferenced_vertices": 0, "bit_equal_duplicate_vertices": 0, "signed_volume": 8.443027239592857, "area": 28.00668395788915}`

**icosphere family (Huge/Giant only; Crater refuses)**

**Site table** (median ms; cpu-only = Crater best variant; competitor = its best variant; lead = fastest competitor / Crater):

| Size | Crater cpu-only | Trueform | MeshLib | Fastest competitor | Lead |
|---|---|---|---|---|---|
| huge | refused/failed | 16.7 (prepared) | 8.744 (prepared) | meshlib 8.744 | - |
| giant | refused/failed | 48.1 (prepared) | 26.4 (prepared) | meshlib 26.4 | - |

**Full table:**

| Size | Library | Variant | One-hit | Median | p95 | Tail | n | Round medians | Hold |
|---|---|---|---|---|---|---|---|---|---|
| huge | crater | oneshot | failed: thread 'main' (81484) panicked at crater/cr_w16i.rs:192:113: called `Result::unwrap()` on an `Err` value: UncertifiableMaterialization { operand: A, message: "c | | | | | | h20261117T141244Z |
| huge | crater | prepared | failed: thread 'main' (36328) panicked at crater/cr_w16i.rs:195:91: called `Result::unwrap()` on an `Err` value: UncertifiableMaterialization { operand: A, message: "co | | | | | | h20261117T141244Z |
| huge | meshlib | oneshot | 28.2 | 19.1 | 20.7 | 22.1 (max) | 50 | 19.2, 19.0 | h20261117T141244Z |
| huge | meshlib | prepared | 13.5 | 8.744 | 9.867 | 12.4 (max) | 50 | 9.143, 8.099 | h20261117T141244Z |
| huge | trueform | oneshot | 33.8 | 27.6 | 36.9 | 60.2 (max) | 50 | 26.3, 28.1 | h20261117T141244Z |
| huge | trueform | prepared | 20.6 | 16.7 | 18.4 | 19.9 (max) | 50 | 16.0, 17.1 | h20261117T141244Z |
| giant | crater | oneshot | failed: thread 'main' (78028) panicked at crater/cr_w16i.rs:192:113: called `Result::unwrap()` on an `Err` value: UncertifiableMaterialization { operand: A, message: "c | | | | | | h20261117T141244Z |
| giant | crater | prepared | failed: thread 'main' (60228) panicked at crater/cr_w16i.rs:195:91: called `Result::unwrap()` on an `Err` value: UncertifiableMaterialization { operand: A, message: "co | | | | | | h20261117T141244Z |
| giant | meshlib | oneshot | 86.2 | 77.2 | 83.3 | 83.3 (max) | 18 | 76.3, 79.7 | h20261117T141244Z |
| giant | meshlib | prepared | 40.1 | 26.4 | 28.4 | 28.4 (max) | 18 | 26.4, 26.7 | h20261117T141244Z |
| giant | trueform | oneshot | 94.0 | 93.3 | 113.5 | 113.5 (max) | 18 | 94.3, 90.7 | h20261117T141244Z |
| giant | trueform | prepared | 52.7 | 48.1 | 68.7 | 68.7 (max) | 18 | 47.4, 49.8 | h20261117T141244Z |

**Outputs (agreement input):**

- huge meshlib oneshot: `{"a_vertices": 166687, "a_faces": 333370, "a_area": 12.566135707372455, "a_signed_volume": 4.188648552539388, "b_vertices": 166687, "b_faces": 333370, "b_area": 12.566135707142035, "b_signed_volume": 4.188648552538274, "clone_ms": 2.1246}`
- huge meshlib prepared: `{"a_vertices": 166687, "a_faces": 333370, "a_area": 12.566135707372455, "a_signed_volume": 4.188648552539388, "b_vertices": 166687, "b_faces": 333370, "b_area": 12.566135707142035, "b_signed_volume": 4.188648552538274, "clone_ms": 1.9128}`
- huge trueform oneshot: `{"tag_labels": 666740, "vertices": 330529, "faces": 666740, "degenerate_faces": 0, "boundary_edges": 0, "nonmanifold_edges": 2845, "inconsistent_edges": 0, "unreferenced_vertices": 0, "bit_equal_duplicate_vertices": 0, "signed_volume": 8.37729710507493, "area": 25.13227140989991}`
- huge trueform prepared: `{"tag_labels": 666740, "vertices": 330529, "faces": 666740, "degenerate_faces": 0, "boundary_edges": 0, "nonmanifold_edges": 2845, "inconsistent_edges": 0, "unreferenced_vertices": 0, "bit_equal_duplicate_vertices": 0, "signed_volume": 8.37729710507493, "area": 25.13227140989991}`
- giant meshlib oneshot: `{"a_vertices": 661053, "a_faces": 1322102, "a_area": 12.566312001262917, "a_signed_volume": 4.18875480795445, "b_vertices": 661053, "b_faces": 1322102, "b_area": 12.566312001307889, "b_signed_volume": 4.1887548079542904, "clone_ms": 7.6326}`
- giant meshlib prepared: `{"a_vertices": 661053, "a_faces": 1322102, "a_area": 12.566312001262917, "a_signed_volume": 4.18875480795445, "b_vertices": 661053, "b_faces": 1322102, "b_area": 12.566312001307889, "b_signed_volume": 4.1887548079542904, "clone_ms": 8.2787}`
- giant trueform oneshot: `{"tag_labels": 2644204, "vertices": 1316415, "faces": 2644204, "degenerate_faces": 0, "boundary_edges": 0, "nonmanifold_edges": 5691, "inconsistent_edges": 0, "unreferenced_vertices": 0, "bit_equal_duplicate_vertices": 1, "signed_volume": 8.37750961591013, "area": 25.132624004834607}`
- giant trueform prepared: `{"tag_labels": 2644204, "vertices": 1316415, "faces": 2644204, "degenerate_faces": 0, "boundary_edges": 0, "nonmanifold_edges": 5691, "inconsistent_edges": 0, "unreferenced_vertices": 0, "bit_equal_duplicate_vertices": 1, "signed_volume": 8.37750961591013, "area": 25.132624004834607}`

### Self intersection graph (`intersection.binary-self-graphs`, self part)

Crater: `MeshCollider::trace_self_intersection` (filter `ExcludeSharedVertex`).
cpu-only; no GPU path. Workload: deformed soup A u B (only A-B contacts exist).

- **Trueform: offers** `tf::make_self_intersection_curves(p)`
  (`intersect/make_self_intersection_curves.hpp:108`).
- **MeshLib: offers, as a composition**: `getVectorConverters(mp)` ->
  `findSelfCollidingEdgeTrisPrecise` (`MRMeshCollidePrecise.rs:445`) ->
  `orderSelfIntersectionContours` -> `getOneMeshSelfIntersectionContours` ->
  `extractMeshContours` (the self analogue of `findIntersectionContours`).
  It returns every curve once per sheet (2x the paths and points).
- **Manifold: has no such operation.**

Agreement: Crater = Trueform = binary graph at every size in segments; MeshLib
returns each loop twice (452 = 2 x 226 ... 25,972 = 2 x 12,986 segments): agrees
after halving. Crater's Huge/Giant graph has the same fragmentation as the binary
graph (693 / 5,116 open paths).

Behind by 9-68x vs MeshLib (0.56x / 0.07x / 0.05x / 0.04x vs Trueform), growing with size (Giant: 12.0 s vs MeshLib 176 ms).
Hypothesis: the self pass tests every vertex-sharing adjacent pair (about 12 per
triangle) with exact narrow-phase predicates before the shared-vertex filter
drops them, so its cost is O(all triangles), unlike the binary pass whose cost
follows the curve; at Giant this is ~5.3 M triangles x ~12 neighbours.

**Site table** (median ms; cpu-only = Crater best variant; competitor = its best variant; lead = fastest competitor / Crater):

| Size | Crater cpu-only | Trueform | MeshLib | Fastest competitor | Lead |
|---|---|---|---|---|---|
| small | 3.609 (prepared) | 2.006 (oneshot) | 0.384 (prepared) | meshlib 0.384 | 0.11x |
| medium | 132.8 (prepared) | 9.563 (prepared) | 5.423 (prepared) | meshlib 5.423 | 0.04x |
| huge | 2,039 (prepared) | 97.7 (prepared) | 38.8 (prepared) | meshlib 38.8 | 0.02x |
| giant | 11,985 (prepared) | 503.8 (prepared) | 175.5 (prepared) | meshlib 175.5 | 0.01x |

**Full table:**

| Size | Library | Variant | One-hit | Median | p95 | Tail | n | Round medians | Hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater | oneshot | 4.594 | 3.825 | 4.302 | 4.594 (max) | 200 | 3.825 | h20261117T133043Z |
| small | crater | prepared | 4.284 | 3.609 | 4.259 | 8.918 (max) | 200 | 3.609 | h20261117T133043Z |
| small | meshlib | oneshot | 1.088 | 0.594 | 0.667 | 0.726 (max) | 400 | 0.618, 0.581 | h20261117T133043Z |
| small | meshlib | prepared | 1.315 | 0.384 | 0.439 | 0.538 (max) | 400 | 0.379, 0.388 | h20261117T133043Z |
| small | trueform | oneshot | 3.865 | 2.006 | 2.229 | 3.183 (max) | 400 | 2.023, 1.998 | h20261117T133043Z |
| small | trueform | prepared | 3.369 | 2.096 | 2.534 | 3.093 (max) | 400 | 2.003, 2.167 | h20261117T133043Z |
| medium | crater | oneshot | 135.2 | 200.6 | 251.0 | 251.0 (max) | 6 | 200.6 | h20261117T133043Z |
| medium | crater | prepared | 136.5 | 132.8 | 135.0 | 135.0 (max) | 10 | 132.8 | h20261117T133043Z |
| medium | meshlib | oneshot | 8.275 | 7.428 | 19.8 | 50.7 (max) | 200 | 7.154, 8.416 | h20261117T133043Z |
| medium | meshlib | prepared | 11.6 | 5.423 | 11.9 | 31.4 (max) | 200 | 5.204, 6.076 | h20261117T133043Z |
| medium | trueform | oneshot | 12.2 | 10.3 | 21.5 | 30.6 (max) | 173 | 9.899, 16.3 | h20261117T133043Z |
| medium | trueform | prepared | 11.9 | 9.563 | 12.0 | 17.6 (max) | 200 | 9.334, 10.1 | h20261117T133043Z |
| huge | crater | oneshot | 2,063 | 2,242 | 2,382 | 2,382 (max) | 5 | 2,242 | h20261117T133648Z |
| huge | crater | prepared | 2,036 | 2,039 | 2,064 | 2,064 (max) | 5 | 2,039 | h20261117T133648Z |
| huge | meshlib | oneshot | 57.7 | 56.0 | 71.5 | 74.2 (max) | 50 | 52.2, 63.6 | h20261117T133648Z |
| huge | meshlib | prepared | 36.0 | 38.8 | 47.1 | 49.1 (max) | 50 | 36.3, 42.5 | h20261117T133648Z |
| huge | trueform | oneshot | 116.3 | 114.8 | 136.6 | 137.6 (max) | 32 | 111.6, 118.4 | h20261117T133648Z |
| huge | trueform | prepared | 94.2 | 97.7 | 109.3 | 113.5 (max) | 39 | 92.4, 98.8 | h20261117T133648Z |
| giant | crater | prepared | 11,832 | 11,985 | 12,207 | 12,207 (max) | 5 | 11,985 | h20261117T135751Z |
| giant | meshlib | oneshot | 311.7 | 300.9 | 324.6 | 324.6 (max) | 18 | 304.4, 296.5 | h20261117T135751Z |
| giant | meshlib | prepared | 200.0 | 175.5 | 189.9 | 189.9 (max) | 18 | 172.3, 177.6 | h20261117T135751Z |
| giant | trueform | oneshot | 665.3 | 603.6 | 710.2 | 710.2 (max) | 10 | 586.3, 645.3 | h20261117T135751Z |
| giant | trueform | prepared | 508.6 | 503.8 | 559.5 | 559.5 (max) | 11 | 496.0, 538.4 | h20261117T135751Z |

**Outputs (agreement input):**

- small crater oneshot: `{"points": 226, "segments": 226, "paths": 3, "closed_paths": 3, "path_points": 229, "junctions": 0, "point_contacts": 0, "coplanar_overlaps": 0}`
- small crater prepared: `{"points": 226, "segments": 226, "paths": 3, "closed_paths": 3, "path_points": 229, "junctions": 0, "point_contacts": 0, "coplanar_overlaps": 0}`
- small meshlib oneshot: `{"paths": 6, "closed_paths": 6, "path_points": 458, "segments": 452}`
- small meshlib prepared: `{"paths": 6, "closed_paths": 6, "path_points": 458, "segments": 452}`
- small trueform oneshot: `{"points": 226, "paths": 3, "closed_paths": 3, "path_points": 229, "segments": 226}`
- small trueform prepared: `{"points": 226, "paths": 3, "closed_paths": 3, "path_points": 229, "segments": 226}`
- medium crater oneshot: `{"points": 1378, "segments": 1378, "paths": 1, "closed_paths": 1, "path_points": 1379, "junctions": 0, "point_contacts": 0, "coplanar_overlaps": 0}`
- medium crater prepared: `{"points": 1378, "segments": 1378, "paths": 1, "closed_paths": 1, "path_points": 1379, "junctions": 0, "point_contacts": 0, "coplanar_overlaps": 0}`
- medium meshlib oneshot: `{"paths": 2, "closed_paths": 2, "path_points": 2758, "segments": 2756}`
- medium meshlib prepared: `{"paths": 2, "closed_paths": 2, "path_points": 2758, "segments": 2756}`
- medium trueform oneshot: `{"points": 1378, "paths": 1, "closed_paths": 1, "path_points": 1379, "segments": 1378}`
- medium trueform prepared: `{"points": 1378, "paths": 1, "closed_paths": 1, "path_points": 1379, "segments": 1378}`
- huge crater oneshot: `{"points": 6465, "segments": 5772, "paths": 693, "closed_paths": 0, "path_points": 6465, "junctions": 0, "point_contacts": 0, "coplanar_overlaps": 0}`
- huge crater prepared: `{"points": 6465, "segments": 5772, "paths": 693, "closed_paths": 0, "path_points": 6465, "junctions": 0, "point_contacts": 0, "coplanar_overlaps": 0}`
- huge meshlib oneshot: `{"paths": 2, "closed_paths": 2, "path_points": 11546, "segments": 11544}`
- huge meshlib prepared: `{"paths": 2, "closed_paths": 2, "path_points": 11546, "segments": 11544}`
- huge trueform oneshot: `{"points": 5772, "paths": 1, "closed_paths": 1, "path_points": 5773, "segments": 5772}`
- huge trueform prepared: `{"points": 5772, "paths": 1, "closed_paths": 1, "path_points": 5773, "segments": 5772}`
- giant crater prepared: `{"points": 18102, "segments": 12986, "paths": 5116, "closed_paths": 0, "path_points": 18102, "junctions": 0, "point_contacts": 0, "coplanar_overlaps": 0}`
- giant meshlib oneshot: `{"paths": 2, "closed_paths": 2, "path_points": 25974, "segments": 25972}`
- giant meshlib prepared: `{"paths": 2, "closed_paths": 2, "path_points": 25974, "segments": 25972}`
- giant trueform oneshot: `{"points": 12986, "paths": 1, "closed_paths": 1, "path_points": 12987, "segments": 12986}`
- giant trueform prepared: `{"points": 12986, "paths": 1, "closed_paths": 1, "path_points": 12987, "segments": 12986}`

### Self arrangement (`arrangement.embedded`, self part)

Crater: `MeshCollider::arrange_self_intersection` (embedded points/edges,
provenance, `contact_vertex_equivalence`). cpu-only; no GPU path. Workload: exact
icosphere soup.

- **Trueform: offers** `tf::make_polygon_arrangements(p)`
  (`cut/make_polygon_arrangements.hpp:94`): mesh + face labels, welded at the
  curve.
- **MeshLib: nearest** `selfBoolean(mesh)` (`MRMeshBoolean.rs`, experimental):
  cuts the self-intersection contours AND flips their connectivity (different
  contract: no provenance, sheets reconnected). Measured and labelled.
- **Manifold: has no such operation.**

Agreement (Small): all three 3,268 triangles; Trueform's 1,461 welded vertices =
Crater's 1,638 vertices after merging its 177 contact-equivalence groups;
MeshLib's 1,638 vertices = Crater's unwelded count; areas equal to 1e-7.
Medium-Giant: Trueform and MeshLib agree in faces (43,804 / 666,740 / ...).
Crater refuses at Medium+ (see refusals), so only Small has a lead.

Lead at Small: 0.37x vs Trueform (like-for-like), 0.07x vs MeshLib selfBoolean.

**Site table** (median ms; cpu-only = Crater best variant; competitor = its best variant; lead = fastest competitor / Crater):

| Size | Crater cpu-only | Trueform | MeshLib | Fastest competitor | Lead |
|---|---|---|---|---|---|
| small | 12.1 (prepared) | 4.453 (default) | 0.896 (selfboolean) | meshlib 0.896 | 0.07x |
| medium | refused/failed | 9.939 (default) | 6.072 (selfboolean) | meshlib 6.072 | - |
| huge | refused/failed | 76.8 (default) | 35.0 (selfboolean) | meshlib 35.0 | - |
| giant | refused/failed | 280.0 (default) | 107.8 (selfboolean) | meshlib 107.8 | - |

**Full table:**

| Size | Library | Variant | One-hit | Median | p95 | Tail | n | Round medians | Hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater | oneshot | 15.8 | 12.8 | 14.2 | 20.0 (max) | 92 | 12.8 | h20261117T133648Z |
| small | crater | prepared | 15.4 | 12.1 | 12.9 | 18.4 (max) | 99 | 12.1 | h20261117T133648Z |
| small | meshlib | selfboolean | 4.535 | 0.896 | 0.979 | 1.391 (max) | 400 | 0.916, 0.870 | h20261117T133648Z |
| small | trueform | default | 6.474 | 4.453 | 5.239 | 6.943 (max) | 400 | 4.666, 4.258 | h20261117T133648Z |
| medium | crater | oneshot | failed: thread 'main' (101764) panicked at crater/cr_w16i.rs:224:105: called `Result::unwrap()` on an `Err` value: UncertifiableMaterialization { operand: SelfMesh, mes | | | | | | h20261117T133648Z |
| medium | crater | prepared | failed: thread 'main' (34488) panicked at crater/cr_w16i.rs:227:85: called `Result::unwrap()` on an `Err` value: UncertifiableMaterialization { operand: SelfMesh, messa | | | | | | h20261117T133648Z |
| medium | meshlib | selfboolean | 8.605 | 6.072 | 6.747 | 11.9 (max) | 200 | 5.900, 6.235 | h20261117T133648Z |
| medium | trueform | default | 13.3 | 9.939 | 10.9 | 12.7 (max) | 200 | 9.802, 10.1 | h20261117T133648Z |
| huge | crater | oneshot | failed: thread 'main' (139648) panicked at crater/cr_w16i.rs:224:105: called `Result::unwrap()` on an `Err` value: Intersection(LimitExceeded { resource: "workspace byt | | | | | | h20261117T135323Z |
| huge | crater | prepared | failed: thread 'main' (77792) panicked at crater/cr_w16i.rs:227:85: called `Result::unwrap()` on an `Err` value: Intersection(LimitExceeded { resource: "workspace bytes | | | | | | h20261117T135323Z |
| huge | meshlib | selfboolean | 43.9 | 35.0 | 40.1 | 41.3 (max) | 50 | 34.7, 36.6 | h20261117T135323Z |
| huge | trueform | default | 83.5 | 76.8 | 93.0 | 104.6 (max) | 47 | 80.3, 74.3 | h20261117T135323Z |
| giant | crater | oneshot | failed: thread 'main' (129408) panicked at crater/cr_w16i.rs:224:105: called `Result::unwrap()` on an `Err` value: Intersection(LimitExceeded { resource: "candidate pai | | | | | | h20261117T140348Z |
| giant | crater | prepared | failed: thread 'main' (131788) panicked at crater/cr_w16i.rs:227:85: called `Result::unwrap()` on an `Err` value: Intersection(LimitExceeded { resource: "candidate pair | | | | | | h20261117T140348Z |
| giant | meshlib | selfboolean | 127.9 | 107.8 | 119.0 | 119.0 (max) | 18 | 106.8, 110.7 | h20261117T140348Z |
| giant | trueform | default | 267.9 | 280.0 | 330.8 | 330.8 (max) | 18 | 268.2, 303.6 | h20261117T140348Z |

**Outputs (agreement input):**

- small crater oneshot: `{"vertices": 1638, "triangles": 3268, "embedded_points": 354, "embedded_edges": 354, "area": 25.01298500616046, "signed_volume": 8.305481402773754, "contact_equivalence_groups": 177, "vertices_after_contact_weld": 1461}`
- small crater prepared: `{"vertices": 1638, "triangles": 3268, "embedded_points": 354, "embedded_edges": 354, "area": 25.01298500616046, "signed_volume": 8.305481402773754, "contact_equivalence_groups": 177, "vertices_after_contact_weld": 1461}`
- small meshlib selfboolean: `{"vertices": 1638, "faces": 3268, "area": 25.012984892207783, "signed_volume": 8.30548140354838}`
- small trueform default: `{"face_labels": 3268, "vertices": 1461, "faces": 3268, "degenerate_faces": 0, "boundary_edges": 0, "nonmanifold_edges": 177, "inconsistent_edges": 0, "unreferenced_vertices": 0, "bit_equal_duplicate_vertices": 0, "signed_volume": 8.30548140361244, "area": 25.012985006277848}`
- medium meshlib selfboolean: `{"vertices": 21906, "faces": 43804, "area": 25.125227149953737, "signed_volume": 8.373050001927796}`
- medium trueform default: `{"face_labels": 43804, "vertices": 21195, "faces": 43804, "degenerate_faces": 0, "boundary_edges": 0, "nonmanifold_edges": 711, "inconsistent_edges": 0, "unreferenced_vertices": 0, "bit_equal_duplicate_vertices": 0, "signed_volume": 8.373050001923296, "area": 25.12522714647631}`
- huge meshlib selfboolean: `{"vertices": 333374, "faces": 666740, "area": 25.132271414360545, "signed_volume": 8.377297105075963}`
- huge trueform default: `{"face_labels": 666740, "vertices": 330529, "faces": 666740, "degenerate_faces": 0, "boundary_edges": 0, "nonmanifold_edges": 2845, "inconsistent_edges": 0, "unreferenced_vertices": 0, "bit_equal_duplicate_vertices": 0, "signed_volume": 8.37729710507493, "area": 25.13227140989991}`
- giant meshlib selfboolean: `{"vertices": 1322106, "faces": 2644204, "area": 25.132624002392518, "signed_volume": 8.377509615908437}`
- giant trueform default: `{"face_labels": 2644204, "vertices": 1316415, "faces": 2644204, "degenerate_faces": 0, "boundary_edges": 0, "nonmanifold_edges": 5691, "inconsistent_edges": 0, "unreferenced_vertices": 0, "bit_equal_duplicate_vertices": 1, "signed_volume": 8.37750961591013, "area": 25.132624004834607}`

### Outer shell (`outer-shell.certified`)

Crater: `extract_outer_shell(NonZeroWinding, RegularizedBoundary)` (certified,
with provenance and report). cpu-only; no GPU path. Workload: exact icosphere
soup (union boundary of two overlapping spheres).

- **Trueform: offers** `tf::make_outer_shell(p)` (`csg/make_outer_shell.hpp:88`):
  self arrangement + domain labels + faces bounding the unbounded domain.
- **MeshLib: has no such operation.** Searched the bindings: the only outer-*
  API is `findOuterLayer` (`MRMeshDoubleLayer.rs:8`), "given a double-layer mesh
  ... finds all faces of the outer layer" by ray-cast seeding: a face mask for
  double-layer scans, it neither cuts at intersections nor regularises.
  `selfBoolean` + component selection would be a hand-written outer shell.
- **Manifold: has no such operation** (a Manifold must already be valid; no
  soup input, no self-arrangement).

Agreement (Small): Crater = Trueform exactly: 971 vertices, 1,938 triangles,
area 15.4395346, volume 5.5868390, closed and self-intersection free. Crater
refuses at Medium+.

Lead at Small: 0.22x. Hypothesis: Crater's outer shell is self arrangement
(already 2.7x behind) plus exact per-facet classification and certification of
the output (closed oriented 2-manifold, globally self-intersection free).

**Site table** (median ms; cpu-only = Crater best variant; competitor = its best variant; lead = fastest competitor / Crater):

| Size | Crater cpu-only | Trueform | MeshLib | Fastest competitor | Lead |
|---|---|---|---|---|---|
| small | 24.2 (nonzero) | 5.403 (default) | n/a | trueform 5.403 | 0.22x |
| medium | refused/failed | 13.6 (default) | n/a | trueform 13.6 | - |
| huge | refused/failed | 122.4 (default) | n/a | trueform 122.4 | - |
| giant | refused/failed | 520.0 (default) | n/a | trueform 520.0 | - |

**Full table:**

| Size | Library | Variant | One-hit | Median | p95 | Tail | n | Round medians | Hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater | nonzero | 28.0 | 24.2 | 25.7 | 32.2 (max) | 49 | 24.2 | h20261117T133648Z |
| small | trueform | default | 7.481 | 5.403 | 6.854 | 9.012 (max) | 400 | 5.739, 5.206 | h20261117T133648Z |
| medium | crater | nonzero | failed: thread 'main' (45672) panicked at crater/cr_w16i.rs:259:99: called `Result::unwrap()` on an `Err` value: Arrangement(UncertifiableMaterialization { operand: Sel | | | | | | h20261117T133648Z |
| medium | trueform | default | 16.1 | 13.6 | 15.4 | 17.4 (max) | 177 | 12.9, 14.2 | h20261117T133648Z |
| huge | crater | nonzero | failed: thread 'main' (107056) panicked at crater/cr_w16i.rs:259:99: called `Result::unwrap()` on an `Err` value: ResourceLimit { resource: WorkspaceBytes, required: 21 | | | | | | h20261117T135323Z |
| huge | trueform | default | 124.0 | 122.4 | 151.9 | 164.0 (max) | 30 | 122.4, 122.4 | h20261117T135323Z |
| giant | crater | nonzero | failed: thread 'main' (79424) panicked at crater/cr_w16i.rs:259:99: called `Result::unwrap()` on an `Err` value: ResourceLimit { resource: CandidatePairs, required: 800 | | | | | | h20261117T140348Z |
| giant | trueform | default | 483.0 | 520.0 | 554.9 | 554.9 (max) | 10 | 520.0, 523.4 | h20261117T140348Z |

**Outputs (agreement input):**

- small crater nonzero: `{"vertices": 971, "triangles": 1938, "area": 15.439534620817675, "signed_volume": 5.5868389508704634, "selected_atomic_facets": 1938, "discarded_atomic_facets": 1330, "closed_oriented_two_manifold": true, "self_intersection_free": true}`
- small trueform default: `{"vertices": 971, "faces": 1938, "degenerate_faces": 0, "boundary_edges": 0, "nonmanifold_edges": 0, "inconsistent_edges": 0, "unreferenced_vertices": 0, "bit_equal_duplicate_vertices": 0, "signed_volume": 5.58683895131871, "area": 15.4395346202225}`
- medium trueform default: `{"vertices": 13332, "faces": 26660, "degenerate_faces": 0, "boundary_edges": 0, "nonmanifold_edges": 0, "inconsistent_edges": 0, "unreferenced_vertices": 0, "bit_equal_duplicate_vertices": 0, "signed_volume": 5.628553481958945, "area": 15.500955104026431}`
- huge trueform default: `{"vertices": 204841, "faces": 409678, "degenerate_faces": 0, "boundary_edges": 0, "nonmanifold_edges": 0, "inconsistent_edges": 0, "unreferenced_vertices": 0, "bit_equal_duplicate_vertices": 0, "signed_volume": 5.63117576791095, "area": 15.504803735922929}`
- giant trueform default: `{"vertices": 813692, "faces": 1627380, "degenerate_faces": 0, "boundary_edges": 0, "nonmanifold_edges": 0, "inconsistent_edges": 0, "unreferenced_vertices": 0, "bit_equal_duplicate_vertices": 1, "signed_volume": 5.63130697219004, "area": 15.504997252698342}`

### Per-side domains (`domains.per-side`)

Crater: `decompose_mesh_domains` (defaults). cpu-only; no GPU path. Workload:
the welded self arrangement of the ico soup (Trueform-produced, same file for
both).

- **Trueform: offers** `tf::make_domain_labels(p)` (`topology/make_domain_labels.hpp:79`).
- **MeshLib: has no such operation** (no domain/region-labelling API in the
  bindings; searched "domain", "region" labels, `MeshComponents` is
  connectivity only).
- **Manifold: has no such operation.**

At Small, Medium and Huge both libraries report four domains, equal sorted
side counts and zero faces with the same domain on both sides. At Giant,
Crater reports two domains and 1,324,238 same-domain faces. Trueform reports
four domains and zero such faces. The Giant timings below describe different
outputs and are excluded from speed comparisons. See the Giant fixture audit (`results/2026-11-17-windows-w17-domains/README.md`).

Behind 2-16x. Hypothesis (unverified): Crater builds and sorts 3 edge events per
triangle, orders radial fans in f64 and then runs nesting ray queries through a
freshly built `MeshQuery`; Trueform's labelling is TBB-parallel
(`parallel_for_each`) over manifold-edge components with exact angular
comparisons only on the non-manifold edges.

**Site table** (median ms; cpu-only = Crater best variant; competitor = its best variant; lead = fastest competitor / Crater):

| Size | Crater cpu-only | Trueform | MeshLib | Fastest competitor | Lead |
|---|---|---|---|---|---|
| small | 1.048 (default) | 0.476 (default) | n/a | trueform 0.476 | 0.45x |
| medium | 14.4 (default) | 1.581 (default) | n/a | trueform 1.581 | 0.11x |
| huge | 240.5 (default) | 15.1 (default) | n/a | trueform 15.1 | 0.06x |
| giant | 1,052 (default) | 90.1 (default) | n/a | trueform 90.1 | output mismatch |

**Full table:**

| Size | Library | Variant | One-hit | Median | p95 | Tail | n | Round medians | Hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater | default | 1.231 | 1.048 | 1.085 | 1.154 (max) | 200 | 1.048 | h20261117T133648Z |
| small | trueform | default | 1.851 | 0.476 | 0.548 | 0.811 (max) | 400 | 0.476, 0.476 | h20261117T133648Z |
| medium | crater | default | 15.8 | 14.4 | 15.2 | 16.0 (max) | 83 | 14.4 | h20261117T133648Z |
| medium | trueform | default | 3.609 | 1.581 | 1.710 | 1.979 (max) | 200 | 1.592, 1.563 | h20261117T133648Z |
| huge | crater | default | 262.5 | 240.5 | 249.8 | 249.8 (max) | 8 | 240.5 | h20261117T135323Z |
| huge | trueform | default | 19.2 | 15.1 | 17.6 | 17.6 (max) | 50 | 15.3, 15.0 | h20261117T135323Z |
| giant | crater | default | 1,074 | 1,052 | 1,125 | 1,125 (max) | 5 | 1,052 | h20261117T140348Z |
| giant | trueform | default | 117.8 | 90.1 | 101.5 | 101.5 (max) | 18 | 97.5, 85.4 | h20261117T140348Z |

**Outputs (agreement input):**

- small crater default: `{"domains": 4, "outer_domain": 0, "side_counts_sorted": [1330, 1626, 1642, 1938], "faces_same_domain_both_sides": 0, "non_manifold_edges": 177, "boundary_edges": 0, "connected_bundles": 1, "nesting_merges": 0, "manifold_edge_fragments": 4}`
- small trueform default: `{"domains": 4, "outer_domain": 0, "side_counts_sorted": [1330, 1626, 1642, 1938], "faces_same_domain_both_sides": 0}`
- medium crater default: `{"domains": 4, "outer_domain": 0, "side_counts_sorted": [17144, 21868, 21936, 26660], "faces_same_domain_both_sides": 0, "non_manifold_edges": 711, "boundary_edges": 0, "connected_bundles": 1, "nesting_merges": 0, "manifold_edge_fragments": 4}`
- medium trueform default: `{"domains": 4, "outer_domain": 0, "side_counts_sorted": [17144, 21868, 21936, 26660], "faces_same_domain_both_sides": 0}`
- huge crater default: `{"domains": 4, "outer_domain": 0, "side_counts_sorted": [257062, 332858, 333882, 409678], "faces_same_domain_both_sides": 0, "non_manifold_edges": 2845, "boundary_edges": 0, "connected_bundles": 1, "nesting_merges": 0, "manifold_edge_fragments": 4}`
- huge trueform default: `{"domains": 4, "outer_domain": 0, "side_counts_sorted": [257062, 332858, 333882, 409678], "faces_same_domain_both_sides": 0}`
- giant crater default: `{"domains": 2, "outer_domain": 0, "side_counts_sorted": [1319962, 3968438], "faces_same_domain_both_sides": 1324238, "non_manifold_edges": 5690, "boundary_edges": 0, "connected_bundles": 1, "nesting_merges": 0, "manifold_edge_fragments": 4}`
- giant trueform default: `{"domains": 4, "outer_domain": 0, "side_counts_sorted": [1016822, 1319962, 1324238, 1627378], "faces_same_domain_both_sides": 0}`

### N-mesh intersection graph (`intersection.nary-graphs`)

Crater: `trace_nary_mesh_intersection` (3 inputs; built on the self arrangement of
the concatenated inputs). cpu-only; no GPU path. Workload: icosphere A, B, C
(exact copies).

- **Trueform: offers** `tf::make_intersection_curves(range of forms)`
  (`intersect/make_intersection_curves.hpp:206`, default sos |
  resolve_crossing_contours).
- **MeshLib: has no such operation**: intersection contours are strictly
  pairwise (`findIntersectionContours(meshA, meshB)`,
  `orderIntersectionContours(topologyA, topologyB, ...)`); no N-input graph.
- **Manifold: has no such operation.**

Agreement (Small): identical: 536 points, 540 segments, 6 open paths (Crater also
reports 2 junctions where three surfaces meet). Crater refuses at Medium+.

Lead at Small: 0.09x. Hypothesis: Crater's N-mesh graph runs the full self
arrangement of the concatenated inputs and then assembles the graph from it;
Trueform intersects without materialising an arrangement.

**Site table** (median ms; cpu-only = Crater best variant; competitor = its best variant; lead = fastest competitor / Crater):

| Size | Crater cpu-only | Trueform | MeshLib | Fastest competitor | Lead |
|---|---|---|---|---|---|
| small | 24.4 (default) | 2.288 (default) | n/a | trueform 2.288 | 0.09x |
| medium | refused/failed | 4.824 (default) | n/a | trueform 4.824 | - |
| huge | refused/failed | 24.0 (default) | n/a | trueform 24.0 | - |
| giant | refused/failed | 85.3 (default) | n/a | trueform 85.3 | - |

**Full table:**

| Size | Library | Variant | One-hit | Median | p95 | Tail | n | Round medians | Hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater | default | 29.8 | 24.4 | 26.9 | 37.1 (max) | 49 | 24.4 | h20261117T133648Z |
| small | trueform | default | 4.686 | 2.288 | 2.890 | 3.706 (max) | 400 | 2.509, 2.193 | h20261117T133648Z |
| medium | crater | default | failed: thread 'main' (130612) panicked at crater/cr_w16i.rs:248:59: called `Result::unwrap()` on an `Err` value: Arrangement(UncertifiableMaterialization { operand: Se | | | | | | h20261117T133648Z |
| medium | trueform | default | 10.7 | 4.824 | 7.588 | 11.7 (max) | 200 | 4.481, 5.974 | h20261117T133648Z |
| huge | crater | default | failed: thread 'main' (142896) panicked at crater/cr_w16i.rs:248:59: called `Result::unwrap()` on an `Err` value: Arrangement(Intersection(LimitExceeded { resource: "wo | | | | | | h20261117T135323Z |
| huge | trueform | default | 28.5 | 24.0 | 26.5 | 41.6 (max) | 50 | 23.8, 24.3 | h20261117T135323Z |
| giant | crater | default | failed: thread 'main' (88940) panicked at crater/cr_w16i.rs:248:59: called `Result::unwrap()` on an `Err` value: Arrangement(Intersection(LimitExceeded { resource: "can | | | | | | h20261117T140348Z |
| giant | trueform | default | 84.7 | 85.3 | 118.3 | 118.3 (max) | 18 | 83.2, 92.6 | h20261117T140348Z |

**Outputs (agreement input):**

- small crater default: `{"points": 536, "segments": 540, "paths": 6, "closed_paths": 0, "path_points": 546, "junctions": 2, "point_contacts": 0, "coplanar_overlaps": 0}`
- small trueform default: `{"points": 536, "paths": 6, "closed_paths": 0, "path_points": 546, "segments": 540}`
- medium trueform default: `{"points": 2144, "paths": 6, "closed_paths": 0, "path_points": 2154, "segments": 2148}`
- huge trueform default: `{"points": 8578, "paths": 6, "closed_paths": 0, "path_points": 8588, "segments": 8582}`
- giant trueform default: `{"points": 17156, "paths": 6, "closed_paths": 0, "path_points": 17166, "segments": 17160}`

### Manifold: no such operation (all five groups)

Searched `.local/manifold-current-checkout/include/manifold/{manifold.h,common.h,mesh.h}`:
the public Boolean surface is `Boolean`, `BatchBoolean`, `operator+ - ^`,
`Split(const Manifold&)`, `SplitByPlane`, `TrimByPlane` (manifold.h:222-236), all
on valid manifolds (construction from `MeshGL` fails with `NotManifold` for a
self-intersecting soup). No function returns intersection curves/contours, an
arrangement with provenance, an outer shell of a soup, or domain labels
(grep for intersect|arrang|shell|domain|contour|curve finds only the Boolean
shorthand comments and `selfIntersectionChecks` in common.h, a debug option).

### Not measured, and why

- Crater at Medium+ for self arrangement, outer shell and N-mesh graph, and at
  Huge+ for the binary arrangement: Crater refuses (table above); competitor
  numbers are given alone.
- MeshLib outer shell, domains, N-mesh graph; Manifold everything: no such
  operation.
- x10 copies: not required by the w16 conventions (COPIES = 1).
- Crater `oneshot` at Giant self graph: dropped to keep the hold under 3 min
  (Crater prepared alone takes ~12 s per call; oneshot adds the BVH build).
- Crater GPU lanes: no GPU path for these groups.

### Process notes

- One hold (h20261117T132832Z) was aborted and discarded: the cell files had CRLF
  line ends, so every `oneshot` variant ran the prepared path
  (`invalid/README.txt`). Rerun as h20261117T133043Z.
- Two Small/Medium smoke runs (Trueform domains export) ran while another area
  held the lock (a few milliseconds each); they are not used as evidence.
- `lock.sh` exports `B=C:/BoolComputeTrueformRunners`; a build script that also
  uses `$B` for its build directory configures CMake into the runners root. This
  happened once here (artifacts created at 10:20 removed again; the existing
  `trueform/0.7.0` tree was untouched); `trueform/build.sh` now uses `$BD`.
- Hold ids are the hold script's start time (lock taken later; `utc_start` in
  `holds.jsonl`). The Giant self-graph hold (h20261117T135751Z) ran with a 57 %
  CPU gate after three tries (heavy background compiles); its gap (68x) is far
  larger than that noise. Other holds gated at 13-27 %.

## Wave 16 coverage, group `surf`: proximity / fidelity, isotropic remeshing, GPU mesh preparation

Agent area `w16-cov-surf`, 2026-11-17, Windows host (7950X, RTX 4090 on PCIe Gen1 x16).
Crater = crater-mesh origin/dev 8e6a1a27 (prebuilt rlib). Competitors: MeshLib 3.2.0.29
(Rust crate), Trueform 0.9.17, Manifold 0d9abcd7 (3.5.1). Raw JSON, logs, scripts,
fixture hashes: `benchmarks/results/2026-11-17-windows-w16-coverage/surf/`
(`raw/<hold>/`, `holds.jsonl`, `quality/`, `scripts/`, `exe-sha256.txt`). Runner
contracts and native calls: `scripts/NOTES.md`.

Fixtures: the wave-15 deformed spheres (Small 960, Medium 30,400, Huge 523,264,
Giant 2,651,904 triangles) and two derived files per size (`gen_fixtures.py`,
sha256 in `fixtures/manifest.json`): `prox-<size>-b` (rotated copy at a 0.01 AABB
gap; true minimum 0.0138-0.0170) and `fid-<size>-t` (anisotropically scaled,
shifted copy). COPIES = 1. Medians are per call; "competitor" in the site tables
is the faster of its two rounds; lead = competitor ms / Crater ms (> 1 = Crater
faster). All holds: 54-198 s, CPU gate 15-26 % after the third try (h06/h07/h10
started at 45-52 % and settled to 20-21 %), free RAM 31-37 GiB (`holds.jsonl`).

Lane note: exact minimum distance, signed separation and remeshing have no GPU
path in Crater (gpu-cpu / gpu-only: n/a). Fidelity has GPU lanes (three lanes
reported). GPU mesh preparation is a lifecycle operation (FEATURE_OPERATION_INVENTORY
row 7: three lanes n/a for the row itself); it is measured as "resident and first
1-point query answered" = gpu-cpu.

Operations:
- Proximity: prepared minimum distance with witnesses
- Proximity: signed separation
- Fidelity: directed sampled Hausdorff / surface fidelity
- Fidelity: symmetric sampled fidelity
- Isotropic remeshing
- GPU assets: preparation / upload / residency


### Proximity: prepared minimum distance with witnesses

Crater operation: `PreparedProximityMesh::new` for both meshes (before the clock), then
`identity().minimum_distance(other, ProximityOptions::default())`: exhaustive exact
f64 minimum over the triangle soups with both witnesses (triangle, position,
barycentrics) and the contact relation. Lanes: cpu-only; no GPU path (gpu-cpu /
gpu-only: n/a).

Competitors:
- MeshLib offers it: `MRMeshMeshDistance.rs:368 find_distance(a, b, rigidB2A, upDistLimitSq)`
  (`MR::findDistance`), f32, closest point + face on both meshes, AABB trees cached
  in the meshes before the clock.
- Trueform offers it: `spatial/neighbor_search.hpp:564 neighbor_search(form0, form1)`
  (dual-tree nearest primitive pair: both ids, squared distance, closest points; the
  same call behind `spatial/distance.hpp:284 distance(form0, form1)`), f32, trees
  (`config_tree(4,4)`) before the clock.
- Manifold offers a scalar subset: `manifold.h:189 MinGap(other, searchLength)`: f64
  distance only, no witnesses, clamped at `searchLength` (an a-priori bound the
  caller must supply; 0.05 = about 3x the true gap here; 1.0 made Medium 2.1 s per
  call in a smoke run), and the implementation (`src/manifold.cpp:1135`) first
  evaluates the Boolean `*this ^ other` on every call.

##### Proximity minimum distance: site table (median ms; competitor = faster of its two rounds)

| Size | Crater cpu-only | meshlib find-distance | trueform neighbor-search | manifold mingap-0.05 | Fastest competitor | Crater best lane | Lead (comp/Crater) |
|---|---|---|---|---|---|---|---|
| Small | 0.0264 | 0.0051 | 0.0142 | 0.0309 | meshlib find-distance 0.0051 | cpu-only 0.0264 | 0.19x (behind) |
| Medium | 0.0606 | 0.0115 | 0.0195 | 2.05 | meshlib find-distance 0.0115 | cpu-only 0.0606 | 0.19x (behind) |
| Huge | 0.478 | 0.0456 | 0.0530 | 26.5 | meshlib find-distance 0.0456 | cpu-only 0.478 | 0.10x (behind) |
| Giant | 1.38 | 0.103 | 0.158 | 293 | meshlib find-distance 0.103 | cpu-only 1.38 | 0.07x (behind) |

Agreement: all four return the same minimum to f32 rounding at every size (Giant:
Crater 0.014830655959 f64, Manifold 0.014830655959, MeshLib 0.014830617 f32,
Trueform 0.014830780 f32); Crater/MeshLib/Trueform witness points coincide to f32
rounding (triangle ids differ only between faces sharing the closest vertex).

Contract differences: Crater evaluates in f64 in a translation-free common frame,
returns barycentric witnesses, deterministic tie-breaking and a contact relation
with an explicit tolerance, and accepts validated similarity instances (rigid,
reflected, uniform scale) per call; MeshLib/Trueform are f32 (MeshLib accepts a
rigid B-to-A transform, Trueform a frame tag); Manifold is scalar and clamped.

Behind: every size, 0.19x (Small/Medium) to 0.07x (Giant) of MeshLib, and behind
Trueform too; ahead of Manifold MinGap only. Hypothesis: the Crater time grows
roughly with mesh size (0.026 / 0.061 / 0.48 / 1.38 ms) although the reported
traversal stays small (Giant: 3,913 node pairs, 2,211 triangle pairs), so a
per-call cost that scales with the prepared tree (traversal start from the first
storage triangles as the initial bound, f64 node bounds of the median tree, and/or
the rayon hand-off of the "scalar prefix then parallel" policy) dominates rather
than pair tests; MeshLib and Trueform run an f32 best-first descent that touches
only the facing leaves.

##### Proximity minimum distance: full table

| Size | Library | Variant / lane | Round | One-hit ms | Median ms | p95 ms | Tail ms (label) | Samples | Hold | Output |
|---|---|---|---|---|---|---|---|---|---|---|
| Small | crater | cpu-only | - | 0.0749 | 0.0264 | 0.0295 | 0.0384 (p99) | 2000 | h01 | distance=0.013781 |
| Small | manifold | mingap-0.05 | 1 | 0.103 | 0.0310 | 0.0318 | 0.0355 (p99) | 2000 | h01 | min_gap=0.013781 |
| Small | manifold | mingap-0.05 | 2 | 0.0961 | 0.0309 | 0.0360 | 0.0477 (p99) | 2000 | h01 | min_gap=0.013781 |
| Small | meshlib | find-distance | 1 | 0.0336 | 0.0051 | 0.0052 | 0.0074 (p99) | 2000 | h01 | distance=0.013781, dist_sq=0.000189916 |
| Small | meshlib | find-distance | 2 | 0.0309 | 0.0052 | 0.0058 | 0.0082 (p99) | 2000 | h01 | distance=0.013781, dist_sq=0.000189916 |
| Small | trueform | neighbor-search | 1 | 0.387 | 0.0206 | 0.0309 | 0.0431 (p99) | 2000 | h01 | distance=0.013781, dist_sq=0.000189916 |
| Small | trueform | neighbor-search | 2 | 0.373 | 0.0142 | 0.0235 | 0.0413 (p99) | 2000 | h01 | distance=0.013781, dist_sq=0.000189916 |
| Medium | crater | cpu-only | - | 0.134 | 0.0606 | 0.0634 | 0.0688 (p99) | 2000 | h01 | distance=0.0169718 |
| Medium | manifold | mingap-0.05 | 1 | 2.69 | 2.16 | 2.76 | 2.93 (p99) | 568 | h01 | min_gap=0.0169718 |
| Medium | manifold | mingap-0.05 | 2 | 2.28 | 2.05 | 2.42 | 2.64 (p99) | 592 | h01 | min_gap=0.0169718 |
| Medium | meshlib | find-distance | 1 | 0.0564 | 0.0115 | 0.0116 | 0.0155 (p99) | 2000 | h01 | distance=0.0169718, dist_sq=0.000288042 |
| Medium | meshlib | find-distance | 2 | 0.0526 | 0.0115 | 0.0121 | 0.0165 (p99) | 2000 | h01 | distance=0.0169718, dist_sq=0.000288042 |
| Medium | trueform | neighbor-search | 1 | 0.0906 | 0.0195 | 0.0225 | 0.0245 (p99) | 2000 | h01 | distance=0.0169718, dist_sq=0.000288042 |
| Medium | trueform | neighbor-search | 2 | 0.0577 | 0.0233 | 0.0344 | 0.0600 (p99) | 2000 | h01 | distance=0.0169718, dist_sq=0.000288042 |
| Huge | crater | cpu-only | - | 1.29 | 0.478 | 0.559 | 0.597 (p99) | 2000 | h01 | distance=0.0148655 |
| Huge | manifold | mingap-0.05 | 1 | 27.2 | 26.5 | 31.4 | 32.9 (max) | 67 | h01 | min_gap=0.0148655 |
| Huge | manifold | mingap-0.05 | 2 | 27.0 | 26.6 | 28.9 | 34.2 (max) | 68 | h01 | min_gap=0.0148655 |
| Huge | meshlib | find-distance | 1 | 0.146 | 0.0456 | 0.0601 | 0.0671 (p99) | 2000 | h01 | distance=0.0148655, dist_sq=0.000220983 |
| Huge | meshlib | find-distance | 2 | 0.140 | 0.0468 | 0.0679 | 0.0751 (p99) | 2000 | h01 | distance=0.0148655, dist_sq=0.000220983 |
| Huge | trueform | neighbor-search | 1 | 0.130 | 0.0530 | 0.0595 | 0.0650 (p99) | 2000 | h01 | distance=0.0148698, dist_sq=0.000221111 |
| Huge | trueform | neighbor-search | 2 | 0.125 | 0.0593 | 0.0722 | 0.0925 (p99) | 2000 | h01 | distance=0.0148698, dist_sq=0.000221111 |
| Giant | crater | cpu-only | - | 2.15 | 1.38 | 1.67 | 1.75 (p99) | 1759 | h01 | distance=0.0148307 |
| Giant | manifold | mingap-0.05 | 1 | 302 | 293 | 297 | 297 (max) | 9 | h01 | min_gap=0.0148307 |
| Giant | manifold | mingap-0.05 | 2 | 299 | 302 | 313 | 313 (max) | 9 | h01 | min_gap=0.0148307 |
| Giant | meshlib | find-distance | 1 | 0.523 | 0.103 | 0.123 | 0.148 (p99) | 2000 | h01 | distance=0.0148306, dist_sq=0.000219947 |
| Giant | meshlib | find-distance | 2 | 0.283 | 0.104 | 0.149 | 0.215 (p99) | 2000 | h01 | distance=0.0148306, dist_sq=0.000219947 |
| Giant | trueform | neighbor-search | 1 | 0.280 | 0.168 | 0.196 | 0.226 (p99) | 2000 | h01 | distance=0.0148308, dist_sq=0.000219952 |
| Giant | trueform | neighbor-search | 2 | 0.255 | 0.158 | 0.176 | 0.188 (p99) | 2000 | h01 | distance=0.0148308, dist_sq=0.000219952 |


### Proximity: signed separation

Crater operation: `ProximityInstance::signed_separation` (unsigned exact minimum,
then the structural certificate (closed, edge-manifold, consistently oriented,
non-degenerate, nonzero volume; the topology reports are cached in the prepared
meshes before the clock) and a component containment test (nesting) per call;
returns Determinate / Indeterminate with reason). cpu-only; no GPU path.

Competitors:
- MeshLib offers it: `MRMeshMeshDistance.rs:383 find_signed_distance_mr_mesh_part`
  (`MR::findSignedDistance`): collision status (BothOutside / touching / colliding /
  inside) + signed f32 distance + closest points; trees cached before the clock.
- Trueform: has no such operation. `spatial/distance.hpp` distance/distance2 and
  `neighbor_search(form0, form1)` are unsigned; `spatial/signed_distance.hpp:45` is
  polygons-to-point only; no mesh-mesh inside/nesting classification.
- Manifold: has no such operation (`manifold.h` measurement API: SurfaceArea,
  Volume, MinGap (unsigned, 0 on overlap), RayCast, WindingNumber).

##### Signed separation: site table (median ms; competitor = faster of its two rounds)

| Size | Crater cpu-only | meshlib find-signed-distance | Fastest competitor | Crater best lane | Lead (comp/Crater) |
|---|---|---|---|---|---|
| Small | 0.0767 | 0.0053 | meshlib find-signed-distance 0.0053 | cpu-only 0.0767 | 0.07x (behind) |
| Medium | 1.61 | 0.0116 | meshlib find-signed-distance 0.0116 | cpu-only 1.61 | 0.01x (behind) |
| Huge | 27.8 | 0.0445 | meshlib find-signed-distance 0.0445 | cpu-only 27.8 | 0.00x (behind) |
| Giant | 137 | 0.102 | meshlib find-signed-distance 0.102 | cpu-only 137 | 0.00x (behind) |

Agreement: Crater ExteriorSeparated with +distance equal to the unsigned minimum;
MeshLib status 0 (BothOutside) with the same signed distance to f32 rounding.

Contract differences: Crater refuses a solid interpretation unless the topology
certificate holds and reports why (Indeterminate reasons); MeshLib always answers
from its collision status and winding tests without a topology gate.

Behind: every size, by far (MeshLib 0.005-0.10 ms; Crater 0.077 / 1.6 / 28 / 137 ms).
Hypothesis: Crater's per-call nesting test (`proximity.rs:2464
any_component_inside`, run in both directions) recomputes
`component_representatives(mesh)` (an O(n) component pass) and a winding
location against the other surface on every call instead of caching them in the
prepared state, whereas MeshLib's findSignedDistance settles "BothOutside" from the
distance result and cheap AABB/winding checks.

##### Signed separation: full table

| Size | Library | Variant / lane | Round | One-hit ms | Median ms | p95 ms | Tail ms (label) | Samples | Hold | Output |
|---|---|---|---|---|---|---|---|---|---|---|
| Small | crater | cpu-only | - | 0.131 | 0.0767 | 0.112 | 0.119 (p99) | 2000 | h02 | signed_distance=0.013781, relation=ExteriorSeparated |
| Small | meshlib | find-signed-distance | 1 | 0.0429 | 0.0053 | 0.0054 | 0.0070 (p99) | 2000 | h02 | signed_distance=0.013781 |
| Small | meshlib | find-signed-distance | 2 | 0.0433 | 0.0053 | 0.0075 | 0.0079 (p99) | 2000 | h02 | signed_distance=0.013781 |
| Medium | crater | cpu-only | - | 1.78 | 1.61 | 1.84 | 2.34 (p99) | 733 | h02 | signed_distance=0.0169718, relation=ExteriorSeparated |
| Medium | meshlib | find-signed-distance | 1 | 0.0653 | 0.0116 | 0.0152 | 0.0168 (p99) | 2000 | h02 | signed_distance=0.0169718 |
| Medium | meshlib | find-signed-distance | 2 | 0.0677 | 0.0116 | 0.0164 | 0.0176 (p99) | 2000 | h02 | signed_distance=0.0169718 |
| Huge | crater | cpu-only | - | 28.0 | 27.8 | 30.2 | 34.4 (max) | 65 | h02 | signed_distance=0.0148655, relation=ExteriorSeparated |
| Huge | meshlib | find-signed-distance | 1 | 0.169 | 0.0490 | 0.0661 | 0.0693 (p99) | 2000 | h02 | signed_distance=0.0148655 |
| Huge | meshlib | find-signed-distance | 2 | 0.169 | 0.0445 | 0.0485 | 0.0636 (p99) | 2000 | h02 | signed_distance=0.0148655 |
| Giant | crater | cpu-only | - | 138 | 137 | 183 | 183 (max) | 18 | h02 | signed_distance=0.0148307, relation=ExteriorSeparated |
| Giant | meshlib | find-signed-distance | 1 | 0.298 | 0.102 | 0.117 | 0.169 (p99) | 2000 | h02 | signed_distance=0.0148306 |
| Giant | meshlib | find-signed-distance | 2 | 0.319 | 0.107 | 0.151 | 0.189 (p99) | 2000 | h02 | signed_distance=0.0148306 |


### Fidelity: directed sampled Hausdorff / surface fidelity

Crater operations (three lanes, GPU path exists):
- `vtx-*` (matching MeshLib's vertex sampling; a composition, no dedicated API):
  cpu-only = `MeshQuery::closest_projections(source vertices)` + host max;
  gpu-cpu = `GpuPreparedMeshQuery::prepare_closest_points` (before the clock) +
  `project_resident` + `download` + host max; gpu-only = `project_resident` + wait
  (projections resident, no max reduction, so it is not a host-visible Hausdorff).
- `fid-*` (Crater's fidelity API): `directed_fidelity_to` (cpu-only) and
  `prepare_sampled_fidelity` + `evaluate_resident` (+ `download` for gpu-cpu):
  one stratum centroid per source triangle (nf = 2x nv samples), sampled Hausdorff
  lower bound + covering upper bound + area-weighted Chamfer mean/RMS. Different
  sample set and more output than the competitors: labelled, not like-for-like.

Competitors:
- MeshLib offers it: `MRMeshMeshDistance.rs:425 find_max_distance_sq_one_way`
  (`MR::findMaxDistanceSqOneWay`, every B vertex onto A, CPU) and, on the GPU, the
  CUDA projector `MRCCuda/MRCudaPointsToMeshProjector.rs:41 update_mesh_data` (before
  the clock) + `:59 find_projections` + host max (composition; CUDA works on this
  host: driver 13030, runtime 12000, compute 8.9).
- Trueform: has no Hausdorff (`grep -ri hausdorff include/trueform`: no hit;
  `geometry/chamfer_error.hpp` is points-to-points). Measured as a composition in
  `chamfer_error`'s own pattern: `tf::parallel_transform` of
  `neighbor_search(target_form, vertex)` + max reduction.
- Manifold: has no such operation (no point-to-surface distance query in `manifold.h`).

##### Directed vertex-sampled Hausdorff (MeshLib's sampling): site table (median ms; competitor = faster of its two rounds)

| Size | Crater vtx-cpu-only | Crater vtx-gpu-cpu | Crater vtx-gpu-only | meshlib max-dist-one-way | meshlib cuda-projector | trueform neighbor-search-vtx | Fastest competitor | Crater best lane | Lead (comp/Crater) |
|---|---|---|---|---|---|---|---|---|---|
| Small | 0.0889 | 0.0841 | 0.0843 | 0.0241 | 0.132 | 0.213 | meshlib max-dist-one-way 0.0241 | vtx-gpu-cpu 0.0841 | 0.29x (behind) |
| Medium | 1.10 | 0.397 | 0.307 | 1.06 | 0.685 | 2.17 | meshlib cuda-projector 0.685 | vtx-gpu-cpu 0.397 | 1.73x |
| Huge | 45.1 | 7.60 | 6.03 | 47.4 | 9.68 | 98.7 | meshlib cuda-projector 9.68 | vtx-gpu-cpu 7.60 | 1.27x |
| Giant | 426 | 53.1 | 44.5 | 481 | 63.5 | 989 | meshlib cuda-projector 63.5 | vtx-gpu-cpu 53.1 | 1.19x |

##### Directed sampled fidelity API (Crater centroid strata, nf samples + Chamfer + upper bound) vs vertex-sampled competitors (labelled): site table (median ms; competitor = faster of its two rounds)

| Size | Crater fid-cpu-only | Crater fid-gpu-cpu | Crater fid-gpu-only | meshlib max-dist-one-way | meshlib cuda-projector | trueform neighbor-search-vtx | Fastest competitor | Crater best lane | Lead (comp/Crater) |
|---|---|---|---|---|---|---|---|---|---|
| Small | 0.280 | 0.0955 | 0.0911 | 0.0241 | 0.132 | 0.213 | meshlib max-dist-one-way 0.0241 | fid-gpu-only 0.0911 | 0.26x (behind) |
| Medium | 13.0 | 0.358 | 0.364 | 1.06 | 0.685 | 2.17 | meshlib cuda-projector 0.685 | fid-gpu-cpu 0.358 | 1.91x |
| Huge | 618 | 7.42 | 7.43 | 47.4 | 9.68 | 98.7 | meshlib cuda-projector 9.68 | fid-gpu-cpu 7.42 | 1.30x |
| Giant | 6268 | 76.3 | 76.2 | 481 | 63.5 | 989 | meshlib cuda-projector 63.5 | fid-gpu-only 76.2 | 0.83x (behind) |

Agreement: the vertex-sampled maximum agrees across Crater cpu/gpu, MeshLib
CPU/CUDA and Trueform to one f32 ulp at every size (Giant 0.1906346). Crater
fidelity GPU vs CPU: Hausdorff lower bound, Chamfer mean/RMS within 1e-7 relative.

Contract differences: Crater's API adds Chamfer statistics and a covering upper bound
(sampled lower bound + covering radius; certified under exact arithmetic, f64
roundoff not enclosed), samples triangle-stratum
centroids (configurable n^2 per triangle) and evaluates in f64 on the CPU; GPU
closest points are f32 with exact double-f32 reductions. MeshLib returns only the
maximum squared distance (f32).

Behind cells: Small, both lanes (0.0841 ms vs MeshLib CPU 0.0241 ms): GPU round
trip (submit + map) floor of ~0.08 ms; the CPU composition is also slower than
MeshLib's dedicated parallel loop at 482 samples. Fidelity API at Giant (76 ms vs
CUDA 63.5 ms): it evaluates 2.65 M centroid samples (2x the vertex count) plus the
Chamfer reductions; on the equal sample set (vtx lane) Crater leads 1.19x.

##### Directed Hausdorff / fidelity: full table

| Size | Library | Variant / lane | Round | One-hit ms | Median ms | p95 ms | Tail ms (label) | Samples | Hold | Output |
|---|---|---|---|---|---|---|---|---|---|---|
| Small | crater | fid-cpu-only | - | 0.946 | 0.280 | 0.366 | 0.411 (p99) | 2000 | h02 | hausdorff_lower=0.185585, hausdorff_upper=0.503854, chamfer_mean=0.0809481 |
| Small | crater | fid-gpu-cpu | - | 2.58 | 0.0955 | 0.107 | 0.129 (p99) | 2000 | h02 | hausdorff_lower=0.185585 |
| Small | crater | fid-gpu-only | - | 2.02 | 0.0911 | 0.0992 | 0.104 (p99) | 2000 | h02 |  |
| Small | crater | vtx-cpu-only | - | 0.267 | 0.0889 | 0.222 | 0.298 (p99) | 2000 | h02 | hausdorff_vertex_sampled=0.176052 |
| Small | crater | vtx-gpu-cpu | - | 3.51 | 0.0841 | 0.0945 | 0.103 (p99) | 2000 | h02 | hausdorff_vertex_sampled=0.176052 |
| Small | crater | vtx-gpu-only | - | 3.14 | 0.0843 | 0.0926 | 0.111 (p99) | 2000 | h02 | hausdorff_vertex_sampled=nan |
| Small | meshlib | cuda-projector | 1 | 0.383 | 0.135 | 0.153 | 0.170 (p99) | 2000 | h02 | hausdorff_vertex_sampled=0.176052 |
| Small | meshlib | cuda-projector | 2 | 0.483 | 0.132 | 0.149 | 0.162 (p99) | 2000 | h02 | hausdorff_vertex_sampled=0.176052 |
| Small | meshlib | max-dist-one-way | 1 | 0.203 | 0.0241 | 0.0455 | 0.0561 (p99) | 2000 | h02 | hausdorff_vertex_sampled=0.176052 |
| Small | meshlib | max-dist-one-way | 2 | 0.160 | 0.0252 | 0.0524 | 0.0727 (p99) | 2000 | h02 | hausdorff_vertex_sampled=0.176052 |
| Small | trueform | neighbor-search-vtx | 1 | 0.413 | 0.224 | 0.262 | 0.327 (p99) | 2000 | h02 | hausdorff_vertex_sampled=0.176052 |
| Small | trueform | neighbor-search-vtx | 2 | 0.412 | 0.213 | 0.265 | 0.354 (p99) | 2000 | h02 | hausdorff_vertex_sampled=0.176052 |
| Medium | crater | fid-cpu-only | - | 13.6 | 13.0 | 14.8 | 16.9 (max) | 92 | h02 | hausdorff_lower=0.1887, hausdorff_upper=0.251231, chamfer_mean=0.0797856 |
| Medium | crater | fid-gpu-cpu | - | 2.13 | 0.358 | 0.373 | 0.393 (p99) | 2000 | h02 | hausdorff_lower=0.1887 |
| Medium | crater | fid-gpu-only | - | 2.12 | 0.364 | 0.377 | 0.391 (p99) | 2000 | h02 |  |
| Medium | crater | vtx-cpu-only | - | 2.05 | 1.10 | 1.51 | 1.79 (p99) | 1054 | h02 | hausdorff_vertex_sampled=0.189223 |
| Medium | crater | vtx-gpu-cpu | - | 4.78 | 0.397 | 0.413 | 0.438 (p99) | 2000 | h02 | hausdorff_vertex_sampled=0.189223 |
| Medium | crater | vtx-gpu-only | - | 3.32 | 0.307 | 0.336 | 0.371 (p99) | 2000 | h02 | hausdorff_vertex_sampled=nan |
| Medium | meshlib | cuda-projector | 1 | 0.900 | 0.687 | 0.741 | 0.797 (p99) | 1736 | h02 | hausdorff_vertex_sampled=0.189223 |
| Medium | meshlib | cuda-projector | 2 | 1.23 | 0.685 | 0.727 | 0.780 (p99) | 1740 | h02 | hausdorff_vertex_sampled=0.189223 |
| Medium | meshlib | max-dist-one-way | 1 | 1.12 | 1.06 | 1.19 | 1.26 (p99) | 1113 | h02 | hausdorff_vertex_sampled=0.189223 |
| Medium | meshlib | max-dist-one-way | 2 | 1.28 | 1.22 | 1.41 | 1.76 (p99) | 964 | h02 | hausdorff_vertex_sampled=0.189223 |
| Medium | trueform | neighbor-search-vtx | 1 | 2.24 | 2.17 | 2.25 | 2.30 (p99) | 554 | h02 | hausdorff_vertex_sampled=0.189223 |
| Medium | trueform | neighbor-search-vtx | 2 | 2.21 | 2.20 | 2.29 | 2.34 (p99) | 543 | h02 | hausdorff_vertex_sampled=0.189223 |
| Huge | crater | fid-cpu-only | - | 561 | 618 | 621 | 621 (max) | 5 | h03 | hausdorff_lower=0.190681, hausdorff_upper=0.208305, chamfer_mean=0.0797475 |
| Huge | crater | fid-gpu-cpu | - | 9.03 | 7.42 | 7.46 | 7.51 (max) | 243 | h03 | hausdorff_lower=0.190681 |
| Huge | crater | fid-gpu-only | - | 8.58 | 7.43 | 7.49 | 8.09 (max) | 243 | h03 |  |
| Huge | crater | vtx-cpu-only | - | 46.2 | 45.1 | 48.3 | 49.4 (max) | 40 | h03 | hausdorff_vertex_sampled=0.19039 |
| Huge | crater | vtx-gpu-cpu | - | 18.7 | 7.60 | 7.80 | 8.01 (max) | 237 | h03 | hausdorff_vertex_sampled=0.19039 |
| Huge | crater | vtx-gpu-only | - | 19.3 | 6.03 | 6.08 | 6.21 (max) | 299 | h03 | hausdorff_vertex_sampled=nan |
| Huge | meshlib | cuda-projector | 1 | 12.5 | 9.68 | 10.0 | 10.8 (max) | 186 | h03 | hausdorff_vertex_sampled=0.19039 |
| Huge | meshlib | cuda-projector | 2 | 12.4 | 9.69 | 10.1 | 11.9 (max) | 185 | h03 | hausdorff_vertex_sampled=0.19039 |
| Huge | meshlib | max-dist-one-way | 1 | 47.3 | 47.4 | 50.2 | 50.4 (max) | 38 | h03 | hausdorff_vertex_sampled=0.19039 |
| Huge | meshlib | max-dist-one-way | 2 | 45.5 | 49.0 | 50.5 | 51.0 (max) | 37 | h03 | hausdorff_vertex_sampled=0.19039 |
| Huge | trueform | neighbor-search-vtx | 1 | 96.4 | 98.7 | 112 | 112 (max) | 19 | h03 | hausdorff_vertex_sampled=0.19039 |
| Huge | trueform | neighbor-search-vtx | 2 | 99.1 | 99.4 | 102 | 102 (max) | 19 | h03 | hausdorff_vertex_sampled=0.19039 |
| Giant | crater | fid-cpu-only | - | 5967 | 6268 | 6693 | 6693 (max) | 5 | h04 | hausdorff_lower=0.190725, hausdorff_upper=0.19856, chamfer_mean=0.0797448 |
| Giant | crater | fid-gpu-cpu | - | 78.5 | 76.3 | 78.8 | 79.8 (max) | 33 | h04 | hausdorff_lower=0.190725 |
| Giant | crater | fid-gpu-only | - | 82.8 | 76.2 | 76.3 | 77.0 (max) | 33 | h04 |  |
| Giant | crater | vtx-cpu-only | - | 432 | 426 | 446 | 446 (max) | 6 | h04 | hausdorff_vertex_sampled=0.190635 |
| Giant | crater | vtx-gpu-cpu | - | 61.0 | 53.1 | 53.6 | 57.6 (max) | 47 | h04 | hausdorff_vertex_sampled=0.190635 |
| Giant | crater | vtx-gpu-only | - | 55.5 | 44.5 | 44.5 | 44.5 (max) | 57 | h04 | hausdorff_vertex_sampled=nan |
| Giant | meshlib | cuda-projector | 1 | 71.4 | 63.5 | 64.5 | 66.0 (max) | 40 | h04 | hausdorff_vertex_sampled=0.190635 |
| Giant | meshlib | cuda-projector | 2 | 70.3 | 63.7 | 64.6 | 65.1 (max) | 40 | h04 | hausdorff_vertex_sampled=0.190635 |
| Giant | meshlib | max-dist-one-way | 1 | 487 | 509 | 519 | 519 (max) | 5 | h04 | hausdorff_vertex_sampled=0.190635 |
| Giant | meshlib | max-dist-one-way | 2 | 477 | 481 | 509 | 509 (max) | 6 | h04 | hausdorff_vertex_sampled=0.190635 |
| Giant | trueform | neighbor-search-vtx | 1 | 1024 | 1023 | 1081 | 1081 (max) | 5 | h04 | hausdorff_vertex_sampled=0.190635 |
| Giant | trueform | neighbor-search-vtx | 2 | 1035 | 989 | 1036 | 1036 (max) | 5 | h04 | hausdorff_vertex_sampled=0.190635 |


### Fidelity: symmetric sampled fidelity

Crater operation: `symmetric_fidelity` (cpu-only, both directions with separate
evidence + symmetric Chamfer/Hausdorff bounds); GPU lanes = two directed
`evaluate_resident` evaluations (no symmetric GPU API: composition), gpu-only waits
both resident totals, gpu-cpu downloads both 32-byte totals.

Competitors: MeshLib offers `MRMeshMeshDistance.rs:440 find_max_distance_sq`
(`MR::findMaxDistanceSq`, vertices both ways, CPU, f32 max only; no CUDA
symmetric call). Trueform and Manifold: has no such operation (see directed).

##### Symmetric sampled fidelity vs MeshLib findMaxDistanceSq: site table (median ms; competitor = faster of its two rounds)

| Size | Crater fid-cpu-only | Crater fid-gpu-cpu | Crater fid-gpu-only | meshlib max-dist-sym | Fastest competitor | Crater best lane | Lead (comp/Crater) |
|---|---|---|---|---|---|---|---|
| Small | 0.753 | 0.191 | 0.130 | 0.0556 | meshlib max-dist-sym 0.0556 | fid-gpu-only 0.130 | 0.43x (behind) |
| Medium | 25.6 | 0.704 | 0.635 | 2.16 | meshlib max-dist-sym 2.16 | fid-gpu-only 0.635 | 3.41x |
| Huge | 1155 | 14.1 | 13.9 | 100 | meshlib max-dist-sym 100 | fid-gpu-only 13.9 | 7.19x |
| Giant | 11444 | 145 | 157 | 887 | meshlib max-dist-sym 887 | fid-gpu-cpu 145 | 6.10x |

Agreement: different sample sets by design (Crater stratum centroids, MeshLib
vertices): symmetric sampled Hausdorff Crater 0.19322 vs MeshLib 0.19340 at Huge
(both lower bounds of the true value; Crater's covering upper bound 0.21325);
Crater GPU vs CPU within 1e-7 relative.

Behind: Small only (0.130 ms vs 0.056 ms): GPU round-trip floor, two submissions.
Crater cpu-only Giant used the labelled reduced protocol (1 warm call, 2 samples;
11.4 s per call). The CPU lane is slower than MeshLib's CPU at every size (twice
the samples, f64, Chamfer sums); Crater's best lane is the GPU.

##### Symmetric fidelity: full table

| Size | Library | Variant / lane | Round | One-hit ms | Median ms | p95 ms | Tail ms (label) | Samples | Hold | Output |
|---|---|---|---|---|---|---|---|---|---|---|
| Small | crater | fid-cpu-only | - | 1.40 | 0.753 | 0.937 | 1.11 (p99) | 1557 | h05 | hausdorff_lower=0.185585, hausdorff_upper=0.538264, chamfer_mean=0.083624 |
| Small | crater | fid-gpu-cpu | - | 1.38 | 0.191 | 0.204 | 0.255 (p99) | 2000 | h05 | hausdorff_lower=0.185585 |
| Small | crater | fid-gpu-only | - | 1.27 | 0.130 | 0.137 | 0.149 (p99) | 2000 | h05 |  |
| Small | meshlib | max-dist-sym | 1 | 0.234 | 0.0556 | 0.0863 | 0.109 (p99) | 2000 | h05 | hausdorff_vertex_sampled=0.194306 |
| Small | meshlib | max-dist-sym | 2 | 0.292 | 0.0644 | 0.156 | 0.384 (p99) | 2000 | h05 | hausdorff_vertex_sampled=0.194306 |
| Medium | crater | fid-cpu-only | - | 25.7 | 25.6 | 29.5 | 31.5 (max) | 47 | h05 | hausdorff_lower=0.192525, hausdorff_upper=0.262929, chamfer_mean=0.083657 |
| Medium | crater | fid-gpu-cpu | - | 1.49 | 0.704 | 0.762 | 0.827 (p99) | 1681 | h05 | hausdorff_lower=0.192525 |
| Medium | crater | fid-gpu-only | - | 1.34 | 0.635 | 0.660 | 0.755 (p99) | 1870 | h05 |  |
| Medium | meshlib | max-dist-sym | 1 | 2.13 | 2.16 | 2.50 | 2.76 (p99) | 542 | h05 | hausdorff_vertex_sampled=0.193811 |
| Medium | meshlib | max-dist-sym | 2 | 2.56 | 2.58 | 3.11 | 4.30 (max) | 454 | h05 | hausdorff_vertex_sampled=0.193811 |
| Huge | crater | fid-cpu-only | - | 1183 | 1155 | 1196 | 1196 (max) | 5 | h05 | hausdorff_lower=0.193217, hausdorff_upper=0.21325, chamfer_mean=0.083672 |
| Huge | crater | fid-gpu-cpu | - | 15.2 | 14.1 | 14.3 | 14.3 (max) | 128 | h05 | hausdorff_lower=0.193217 |
| Huge | crater | fid-gpu-only | - | 15.5 | 13.9 | 14.0 | 14.0 (max) | 130 | h05 |  |
| Huge | meshlib | max-dist-sym | 1 | 99.3 | 100 | 103 | 103 (max) | 19 | h05 | hausdorff_vertex_sampled=0.193399 |
| Huge | meshlib | max-dist-sym | 2 | 94.1 | 103 | 110 | 110 (max) | 18 | h05 | hausdorff_vertex_sampled=0.193399 |
| Giant | crater | fid-cpu-only [reduced: min_warm 1, min_samples 2] | - | 11297 | 11444 | 11801 | 11801 (max) | 2 | h10 | hausdorff_lower=0.193331, hausdorff_upper=0.202239, chamfer_mean=0.0836723 |
| Giant | crater | fid-gpu-cpu | - | 160 | 145 | 207 | 207 (max) | 17 | h10 | hausdorff_lower=0.193331 |
| Giant | crater | fid-gpu-only | - | 162 | 157 | 170 | 170 (max) | 17 | h10 |  |
| Giant | meshlib | max-dist-sym | 1 | 843 | 887 | 947 | 947 (max) | 5 | h10 | hausdorff_vertex_sampled=0.19335 |
| Giant | meshlib | max-dist-sym | 2 | 844 | 895 | 921 | 921 (max) | 5 | h10 | hausdorff_vertex_sampled=0.19335 |


### Isotropic remeshing

Crater operation: `isotropic_remesh(mesh, IsotropicRemeshOptions)` with the default
policies (5 split/collapse/flip/relax cycles, split > 4/3 L, collapse < 4/5 L,
relaxation 0.2, feature/boundary/material/non-manifold/orientation preservation,
`PreserveSampled` flip fidelity guard, every moved vertex projected onto the
immutable source surface, attribute interpolation, full vertex/triangle provenance
and per-iteration report). cpu-only; no GPU path. Target L = mean input edge
(0.198 / 0.0355 / 0.00858) and 0.5 L at Small/Medium.

Competitors:
- Trueform offers it: `remesh/isotropic_remeshed.hpp:50 isotropic_remeshed(polygons,
  config)` with `isotropic_remesh_config(L, iterations 5, relaxation_iters 1)`, other
  defaults (min_quality 0.3, lambda 0.5, preserve_boundary, parallel, no features,
  no normal check). Output is not bitwise deterministic run to run (Medium 0.5 L:
  69,760 vs 69,761 vertices between rounds).
- MeshLib offers it: `MRMeshDecimate.rs:2527 remesh(mesh, RemeshSettings)`
  (`targetEdgeLen L`, `finalRelaxIters 5`, `projectOnOriginalMesh true`,
  `packMesh true`), in place: a clone is made inside the clock (`clone_ms` in the
  full table, at most ~1 ms). REMESH_EXACT_DISTANCE_COUNTEREXAMPLES.md documents
  MR::remesh as not equivalent under the frozen surface-distance limit; timed here
  as the closest native offer, labelled.
- Manifold: has no such operation: `RefineToLength` / `Refine` / `RefineToTolerance`
  only split edges; `Simplify` only collapses; no flip/relax remesher in `manifold.h`.

##### Isotropic remeshing, target = 1 x mean input edge: site table (median ms; competitor = faster of its two rounds)

| Size | Crater cpu-only | meshlib remesh-proj | trueform isotropic-remeshed | Fastest competitor | Crater best lane | Lead (comp/Crater) |
|---|---|---|---|---|---|---|
| Small | 18.4 | 2.67 | 5.79 | meshlib remesh-proj 2.67 | cpu-only 18.4 | 0.15x (behind) |
| Medium | 1040 | 56.3 | 37.7 | trueform isotropic-remeshed 37.7 | cpu-only 1040 | 0.04x (behind) |
| Huge | 33662 | 1151 | 1067 | trueform isotropic-remeshed 1067 | cpu-only 33662 | 0.03x (behind) |

##### Isotropic remeshing, target = 0.5 x mean input edge: site table (median ms; competitor = faster of its two rounds)

| Size | Crater cpu-only | meshlib remesh-proj | trueform isotropic-remeshed | Fastest competitor | Crater best lane | Lead (comp/Crater) |
|---|---|---|---|---|---|---|
| Small | 75.7 | 9.71 | 11.3 | meshlib remesh-proj 9.71 | cpu-only 75.7 | 0.13x (behind) |
| Medium | 4538 | 324 | 148 | trueform isotropic-remeshed 148 | cpu-only 4538 | 0.03x (behind) |

Quality (untimed, Crater `analyze`: edge statistics, symmetric sampled fidelity
to the input at 4 strata per triangle; `quality/*.json`):

| Cell | Library | Vertices | Edge mean | Edge CV | Min edge | Hausdorff out->in / in->out (lower) | Chamfer mean | Area (input 13.61 / 13.98 / 14.00) |
|---|---|---|---|---|---|---|---|---|
| Small L | Crater | 588 | 0.176 | 0.271 | 0.034 | 0.026 / 0.020 | 0.0018 | 13.564 |
| Small L | Trueform | 517 | 0.175 | 0.144 | 0.095 | 0.065 / 0.055 | 0.0080 | 13.310 |
| Small L | MeshLib | 402 | 0.188 | 0.155 | 0.123 | 0.119 / 0.133 | 0.0432 | 11.479 |
| Medium L | Crater | 16,508 | 0.0325 | 0.223 | 0.0013 | 0.0023 / 0.0021 | 0.00023 | 13.971 |
| Medium L | Trueform | 16,952 | 0.0320 | 0.180 | 0.0097 | 0.0034 / 0.0035 | 0.00023 | 13.983 |
| Medium L | MeshLib | 12,842 | 0.0361 | 0.161 | 0.0213 | 0.0113 / 0.0115 | 0.0030 | 13.746 |
| Medium 0.5L | Crater | 65,763 | 0.0162 | 0.210 | 0.0006 | 0.0010 / 0.0007 | 0.00005 | 13.982 |
| Medium 0.5L | Trueform | 69,760 | 0.0157 | 0.187 | 0.0052 | 0.0014 / 0.0011 | 0.00007 | 13.980 |
| Medium 0.5L | MeshLib | 51,366 | 0.0182 | 0.165 | 0.0106 | 0.0036 / 0.0030 | 0.00077 | 13.911 |
| Huge L | Crater | 345,381 | 0.00707 | 0.236 | 0.00008 | 0.00018 / 0.00013 | 0.000011 | 14.0015 |
| Huge L | Trueform | 325,811 | 0.00732 | 0.184 | 0.0016 | 0.00031 / 0.00028 | 0.000008 | 14.0023 |
| Huge L | MeshLib | 219,515 | 0.00883 | 0.202 | 0.0048 | 0.00106 / 0.00105 | 0.00018 | 13.9877 |

All outputs are closed, edge-manifold, consistently oriented and free of
degenerate triangles. Crater stays closest to the source surface at every cell
(sampled Hausdorff 1.5-5x lower than Trueform, 4-8x lower than MeshLib); Trueform
and MeshLib produce more uniform edges (lower CV, no short edges): Crater's
policies refuse collapses/flips that would move the surface (protected creases of
the deformed sphere at the 30-degree default feature angle, the sampled flip guard),
which leaves short edges. Contract: Crater's result carries provenance and per-
iteration rejection counts and is deterministic; the competitors are heuristic
(Trueform's tangential relaxation is not projected onto the source; MeshLib
projects vertices, not triangle interiors).

Behind: every measured cell (0.13-0.15x at Small, 0.03-0.04x at Medium/Huge).
Hypothesis: Crater's remesher is serial (no rayon in `remesh.rs`) and maintains full provenance (vertex
contributions, source-triangle ancestry), exact source projection and the sampled
flip-fidelity checks per local operation; Trueform runs its passes in parallel on a
half-edge structure and MeshLib uses its parallel decimator for collapses.

Not measured: Giant (all libraries): one Crater call at Huge is 31-36 s, Giant
(5.1x the triangles) extrapolates to about 3 min per call, over the per-process and
per-hold budget; competitors alone would give no comparison cell. Huge Crater used
the labelled reduced protocol (one-hit + 1 warm + 2 samples). 0.5 L at Huge/Giant
not measured (Crater about 4.4x the 1 L time at Medium).

##### Isotropic remeshing 1x: full table

| Size | Library | Variant / lane | Round | One-hit ms | Median ms | p95 ms | Tail ms (label) | Samples | Hold | Output |
|---|---|---|---|---|---|---|---|---|---|---|
| Small | crater | cpu-only | - | 20.3 | 18.4 | 19.4 | 21.9 (max) | 65 | h06 | vertices=588, triangles=1172 |
| Small | meshlib | remesh-proj (clone_ms 0.0008) | 1 | 4.13 | 2.67 | 2.84 | 2.99 (max) | 449 | h06 | vertices=402, triangles=800 |
| Small | meshlib | remesh-proj (clone_ms 0.0009) | 2 | 4.84 | 2.74 | 3.11 | 4.67 (max) | 429 | h06 | vertices=402, triangles=800 |
| Small | trueform | isotropic-remeshed | 1 | 7.20 | 5.79 | 6.63 | 7.84 (max) | 207 | h06 | vertices=517, faces=1030 |
| Small | trueform | isotropic-remeshed | 2 | 7.39 | 5.80 | 6.90 | 7.68 (max) | 204 | h06 | vertices=518, faces=1032 |
| Medium | crater | cpu-only | - | 1087 | 1040 | 1092 | 1092 (max) | 5 | h06 | vertices=16508, triangles=33012 |
| Medium | meshlib | remesh-proj (clone_ms 0.0450) | 1 | 57.9 | 56.3 | 62.4 | 72.7 (max) | 21 | h06 | vertices=12842, triangles=25680 |
| Medium | meshlib | remesh-proj (clone_ms 0.0970) | 2 | 59.6 | 58.8 | 64.4 | 64.6 (max) | 21 | h06 | vertices=12842, triangles=25680 |
| Medium | trueform | isotropic-remeshed | 1 | 47.7 | 48.4 | 126 | 126 (max) | 17 | h06 | vertices=16952, faces=33900 |
| Medium | trueform | isotropic-remeshed | 2 | 41.4 | 37.7 | 40.9 | 41.6 (max) | 32 | h06 | vertices=16819, faces=33634 |
| Huge | crater | cpu-only [reduced: min_warm 1, min_samples 2] | - | 31212 | 33662 | 36439 | 36439 (max) | 2 | h08 | vertices=345381, triangles=690758 |
| Huge | meshlib | remesh-proj (clone_ms 1.30) | 1 | 1149 | 1151 | 1334 | 1334 (max) | 5 | h08 | vertices=219515, triangles=439026 |
| Huge | meshlib | remesh-proj (clone_ms 1.39) | 2 | 1446 | 1443 | 1511 | 1511 (max) | 5 | h08 | vertices=219515, triangles=439026 |
| Huge | trueform | isotropic-remeshed | 1 | 1232 | 1067 | 1284 | 1284 (max) | 5 | h08 | vertices=325811, faces=651618 |
| Huge | trueform | isotropic-remeshed | 2 | 1065 | 1218 | 1583 | 1583 (max) | 5 | h08 | vertices=327115, faces=654226 |

##### Isotropic remeshing 0.5x: full table

| Size | Library | Variant / lane | Round | One-hit ms | Median ms | p95 ms | Tail ms (label) | Samples | Hold | Output |
|---|---|---|---|---|---|---|---|---|---|---|
| Small | crater | cpu-only | - | 80.3 | 75.7 | 79.9 | 79.9 (max) | 16 | h06 | vertices=2087, triangles=4170 |
| Small | meshlib | remesh-proj (clone_ms 0.0012) | 1 | 11.8 | 10.1 | 11.0 | 12.6 (max) | 119 | h06 | vertices=1604, triangles=3204 |
| Small | meshlib | remesh-proj (clone_ms 0.0008) | 2 | 12.1 | 9.71 | 10.2 | 11.0 (max) | 124 | h06 | vertices=1604, triangles=3204 |
| Small | trueform | isotropic-remeshed | 1 | 15.3 | 11.4 | 13.0 | 13.7 (max) | 104 | h06 | vertices=2161, faces=4318 |
| Small | trueform | isotropic-remeshed | 2 | 12.4 | 11.3 | 12.3 | 13.2 (max) | 107 | h06 | vertices=2160, faces=4316 |
| Medium | crater | cpu-only | - | 4629 | 4538 | 4616 | 4616 (max) | 5 | h06 | vertices=65763, triangles=131522 |
| Medium | meshlib | remesh-proj (clone_ms 0.0642) | 1 | 333 | 356 | 368 | 368 (max) | 5 | h06 | vertices=51366, triangles=102728 |
| Medium | meshlib | remesh-proj (clone_ms 0.0365) | 2 | 358 | 324 | 329 | 329 (max) | 5 | h06 | vertices=51366, triangles=102728 |
| Medium | trueform | isotropic-remeshed | 1 | 146 | 157 | 201 | 201 (max) | 8 | h06 | vertices=69760, faces=139516 |
| Medium | trueform | isotropic-remeshed | 2 | 138 | 148 | 240 | 240 (max) | 8 | h06 | vertices=69761, faces=139518 |


### GPU assets: preparation / upload / residency

Crater operations (`gpu_asset.rs`, `gpu_mesh_query.rs`): `GpuMeshDevice::request`
(before the clock), then
- `query1` (like-for-like row): `prepare_mesh_query(mesh)` (CPU trace BVH build +
  upload of the ordered triangle soup and nodes) + `prepare_closest_points(1 point)`
  + `project_resident` + `download`: the mesh is resident and a first closest-point
  query has been answered on the host (gpu-cpu).
- `asset`: `prepare_mesh(mesh)` (general resident asset: positions, triangles,
  render indices, vertex/edge incidence, generations, dirty ranges); host-side call,
  the upload completes on the next submit (no public fence); no competitor.

Competitors:
- MeshLib offers a narrower form: `MRCCuda/MRCudaPointsToMeshProjector.rs:41
  PointsToMeshProjector::update_mesh_data(mesh)` uploads points, triangles and the
  AABB tree for this one query type, synchronously (CUDA). Measured with
  `find_projections` of one point (`:59`). `cuda-cold1`: the mesh's AABB tree is
  invalidated before each call, so the CPU tree build is inside the clock (like
  Crater's BVH build): the lead column. `cuda-tree1`: tree cached (upload only),
  shown for reference, not like-for-like. MeshLib has no general resident mesh
  asset, no cache across query types and no partial / dirty-range update (every
  change is a full `update_mesh_data`; the other MRCuda entry points
  FastWindingNumber, PointsProjector, distance maps, swept volume each upload their
  own data).
- Trueform: has no such operation (no GPU code: `grep -rliE
  "cuda|opencl|vulkan|wgpu|sycl" include/trueform` has no hit).
- Manifold: has no such operation (no GPU backend; `MANIFOLD_PAR` is TBB; same grep
  over `src/` and `include/` finds no GPU API).

##### GPU mesh preparation (resident + first 1-point closest query answered; lead vs cuda-cold1 only, tree1 has MeshLib's CPU AABB tree cached): site table (median ms; competitor = faster of its two rounds)

| Size | Crater query1 | Crater asset | meshlib cuda-cold1 | meshlib cuda-tree1 | Fastest competitor | Crater best lane | Lead (comp/Crater) |
|---|---|---|---|---|---|---|---|
| Small | 0.232 | 0.143 | 0.223 | 0.100 | meshlib cuda-cold1 0.223 | query1 0.232 | 0.96x (behind) |
| Medium | 5.70 | 4.98 | 1.16 | 0.473 | meshlib cuda-cold1 1.16 | query1 5.70 | 0.20x (behind) |
| Huge | 32.8 | 74.9 | 13.7 | 6.07 | meshlib cuda-cold1 13.7 | query1 32.8 | 0.42x (behind) |
| Giant | 162 | 562 | 83.5 | 31.4 | meshlib cuda-cold1 83.5 | query1 162 | 0.52x (behind) |

Agreement: the 1-point squared distance agrees to f32 rounding (Giant 1.05464e-7
vs 1.05462e-7).

Behind: every size against `cuda-cold1` (0.96x at Small, 0.20x Medium, 0.42x Huge,
0.52x Giant). Hypothesis: Crater's `prepare_mesh_query` builds a trace-optimized
(SAH-style) BVH and reorders the soup on the CPU before upload, whereas MeshLib
builds its AABB tree with a cheap parallel median split; at Medium the wgpu buffer
creation/staging overhead per buffer also dominates. One-hit: MeshLib's first call
includes CUDA context creation (115-207 ms), Crater's device is requested before
the clock (one-hit 3.9-217 ms).

Not measured: dirty-range / position updates (`GpuMeshAsset::update_positions`,
`GpuRefittableMeshQuery::update_positions`): no competitor offers a partial resident
update (MeshLib would re-run the full `update_mesh_data`); moving-refit comparisons
belong to the queries group.

##### GPU mesh preparation: full table

| Size | Library | Variant / lane | Round | One-hit ms | Median ms | p95 ms | Tail ms (label) | Samples | Hold | Output |
|---|---|---|---|---|---|---|---|---|---|---|
| Small | crater | asset | - | 0.440 | 0.143 | 0.179 | 0.225 (p99) | 2000 | h07 | resident_bytes=136448 |
| Small | crater | query1 | - | 3.90 | 0.232 | 0.280 | 0.329 (p99) | 2000 | h07 | dist_sq=1.88658e-05, resident_bytes=84480 |
| Small | meshlib | cuda-cold1 | 1 | 207 | 0.223 | 0.294 | 0.690 (max) | 2000 | h07 | vertices=482, triangles=960, dist_sq=1.88658e-05 |
| Small | meshlib | cuda-cold1 | 2 | 142 | 0.224 | 0.323 | 1.27 (max) | 2000 | h07 | vertices=482, triangles=960, dist_sq=1.88658e-05 |
| Small | meshlib | cuda-tree1 | 1 | 116 | 0.104 | 0.138 | 0.406 (max) | 2000 | h07 | vertices=482, triangles=960, dist_sq=1.88658e-05 |
| Small | meshlib | cuda-tree1 | 2 | 189 | 0.100 | 0.132 | 0.209 (max) | 2000 | h07 | vertices=482, triangles=960, dist_sq=1.88658e-05 |
| Medium | crater | asset | - | 6.18 | 4.98 | 5.75 | 56.3 (max) | 193 | h07 | resident_bytes=4316928 |
| Medium | crater | query1 | - | 9.56 | 5.70 | 6.23 | 7.34 (max) | 209 | h07 | dist_sq=1.45154e-09, resident_bytes=1626624 |
| Medium | meshlib | cuda-cold1 | 1 | 138 | 1.19 | 1.45 | 2.54 (max) | 994 | h07 | vertices=15202, triangles=30400, dist_sq=1.45468e-09 |
| Medium | meshlib | cuda-cold1 | 2 | 154 | 1.16 | 1.35 | 2.02 (max) | 1028 | h07 | vertices=15202, triangles=30400, dist_sq=1.45468e-09 |
| Medium | meshlib | cuda-tree1 | 1 | 133 | 0.473 | 0.581 | 0.649 (max) | 2000 | h07 | vertices=15202, triangles=30400, dist_sq=1.45468e-09 |
| Medium | meshlib | cuda-tree1 | 2 | 110 | 0.474 | 0.589 | 0.777 (max) | 2000 | h07 | vertices=15202, triangles=30400, dist_sq=1.45468e-09 |
| Huge | crater | asset | - | 111 | 74.9 | 109 | 114 (max) | 21 | h07 | resident_bytes=74303616 |
| Huge | crater | query1 | - | 40.4 | 32.8 | 34.2 | 36.7 (max) | 55 | h07 | dist_sq=1.0086e-07, resident_bytes=20946944 |
| Huge | meshlib | cuda-cold1 | 1 | 131 | 14.8 | 16.4 | 23.3 (max) | 121 | h07 | vertices=261634, triangles=523264, dist_sq=1.00852e-07 |
| Huge | meshlib | cuda-cold1 | 2 | 132 | 13.7 | 14.6 | 21.7 (max) | 131 | h07 | vertices=261634, triangles=523264, dist_sq=1.00852e-07 |
| Huge | meshlib | cuda-tree1 | 1 | 194 | 6.09 | 6.21 | 7.47 (max) | 295 | h07 | vertices=261634, triangles=523264, dist_sq=1.00852e-07 |
| Huge | meshlib | cuda-tree1 | 2 | 128 | 6.07 | 6.57 | 12.3 (max) | 293 | h07 | vertices=261634, triangles=523264, dist_sq=1.00852e-07 |
| Giant | crater | asset | - | 603 | 562 | 683 | 683 (max) | 5 | h07 | resident_bytes=376570496 |
| Giant | crater | query1 | - | 217 | 162 | 174 | 174 (max) | 16 | h07 | dist_sq=1.05464e-07, resident_bytes=97200128 |
| Giant | meshlib | cuda-cold1 | 1 | 202 | 84.7 | 88.2 | 94.3 (max) | 30 | h07 | vertices=1325954, triangles=2651904, dist_sq=1.05462e-07 |
| Giant | meshlib | cuda-cold1 | 2 | 199 | 83.5 | 87.1 | 90.3 (max) | 31 | h07 | vertices=1325954, triangles=2651904, dist_sq=1.05462e-07 |
| Giant | meshlib | cuda-tree1 | 1 | 153 | 31.4 | 31.7 | 33.2 (max) | 80 | h07 | vertices=1325954, triangles=2651904, dist_sq=1.05462e-07 |
| Giant | meshlib | cuda-tree1 | 2 | 142 | 31.4 | 31.6 | 33.2 (max) | 80 | h07 | vertices=1325954, triangles=2651904, dist_sq=1.05462e-07 |


### No-such-operation list (evidence)

| Operation | Library | Evidence |
|---|---|---|
| Signed separation | Trueform | `spatial/distance.hpp` / `neighbor_search(form0, form1)` unsigned; `spatial/signed_distance.hpp:45` polygons-to-point only |
| Signed separation | Manifold | `manifold.h` measurement API: SurfaceArea, Volume, MinGap (unsigned), RayCast, WindingNumber |
| Hausdorff / fidelity | Trueform | no `hausdorff` in include/trueform; `geometry/chamfer_error.hpp:32` points-to-points (measured as a neighbor_search composition, labelled) |
| Hausdorff / fidelity | Manifold | no point-to-surface distance query in `manifold.h` |
| Isotropic remeshing | Manifold | `Refine`, `RefineToLength`, `RefineToTolerance` split only; `Simplify` collapses only |
| GPU mesh preparation / resident assets | Trueform | no GPU code in include/trueform |
| GPU mesh preparation / resident assets | Manifold | no GPU backend (`MANIFOLD_PAR` = TBB) |
| Witnesses for the minimum distance | Manifold | `MinGap` returns a clamped scalar only (measured, labelled) |
| Dirty-range resident updates | MeshLib | MRCuda classes expose only full `update_mesh_data` / per-call uploads |

### Not measured and why

- Remeshing Giant (all libraries) and 0.5 L at Huge/Giant: Crater about 3 min per
  call at Giant (extrapolated from 31-36 s at Huge), over the budget.
- Signed separation and minimum distance under non-identity instance transforms
  (Crater, MeshLib rigid B2A, Trueform frames): identity only (B is a pre-transformed file).
- GPU dirty-range updates: no competitor equivalent.
- Copies x10: not required (COPIES = 1).

### Protocol notes

- h01 wrote empty `W16_DUMP` for round-2 / Crater runs, so those processes exited
  1/101 after printing their JSON (dump write to an empty path; `.err` files kept in
  `raw/h01/`). The JSON timings are complete; fixed from h02 on.
- h08 held the lock 198 s (Crater Huge remesh 133 s inside), slightly over the
  ~3 min guideline.
- Untimed Small/Medium remesh quality analysis (about 15 s of CPU) was run outside
  my lock while another area held it (I misread the lock check); Huge analysis ran
  inside h08. Holds of other agents that overlapped 13:46-13:48 UTC may have seen
  that load.

## Wave 16 coverage: geom group (construction, interchange, triangulation, f64 geometry, reconstruction)

Machine: Windows 11, AMD Ryzen 9 7950X (16 cores / 32 threads), 63 GB RAM, local NVMe disk. Libraries: Crater (crater-mesh origin/dev 8e6a1a27, rayon 16 threads, mimalloc), Trueform 0.9.17 (16 TBB threads), MeshLib 3.2.0.29 (default TBB arena), Manifold 0d9abcd7 / 3.5.1 (MANIFOLD_PAR, 16 TBB threads). Every operation in this group is CPU-only in Crater (FEATURE_OPERATION_INVENTORY rows 4, 21, 25, 34, 43: "No dedicated GPU API found"), so every table has the **cpu-only** lane and gpu-cpu / gpu-only are n/a. None of these Crater modules (mesh_io, generators, primitives, triangulation, geometry64, pointcloud_reconstruction) uses rayon: they run on one thread, while Trueform, MeshLib and Manifold parallelise with TBB. That is the common hypothesis behind most behind cells.

Protocol (CONVENTIONS.md): `<exe> OP INPUT 1 SAMPLES [PARAM...]`, first timed call = one-hit, then >= 3 warm calls and >= 500 ms, then up to 2000 (Small/Medium) / 400 (Huge/Giant) samples, `W16_MAX_MS` 1200 / 1200 / 1800 / 2500 stops sampling once >= 5 samples exist. Quantiles nearest rank; tail = p99 with >= 500 samples, else max (labelled). Each cell ran in one hold of the shared timing lock: competitors round 1 -> Crater variants -> competitors round 2 (reverse order); competitor medians pool both rounds (round medians listed). Lead = fastest competitor median / Crater median (> 1: Crater faster). Hold records (UTC, held seconds, CPU gate, free RAM): `holds.jsonl`. The CPU gate (10 s mean load) read 17-58 % in holds h01-h19 (other agents' builds outside the lock) and 90-100 % in h20-h24 and d01 (heavy load from other agents at that time); the gate proceeds after three tries and the value is recorded. Cells from h20-h23 (Giant construction, Giant make-cone, Giant delaunay-points, Huge reconstruct MeshLib) are therefore indicative: every library in a cell ran in the same hold under the same load, but absolute times are inflated. A full system disk between about 15:03Z and 15:18Z destroyed the results of h18, h19, one run of h17 and the d01 diagnostic (empty JSON, `.err` shows OS error 112); h18/h19 cells were re-run in h21-h23. Hold h24 (delaunay-points Giant re-run) is excluded from the tables (see summarize.py).

Inputs: interchange and construction sizes follow the deformed-sphere fixtures (`scratch-w15-coverage-points/fixtures/{small,medium,huge,giant}.sfp`: 960 / 30,400 / 523,264 / 2,651,904 triangles). Interchange files were written once (untimed) by Crater's exporter (`.obj`, `.stl`, `.ascii.stl`, `.ply`, `.ascii.ply`, `.bcmesh`) and MeshLib (`.mrmesh`), all read from the same local disk folder. Write cells write to that disk (medium "file"); Crater and Trueform also have a "memory" medium (export to a byte buffer / import from bytes read before the clock), which isolates the codec from the OS write path. MeshLib's Rust bindings cannot construct std streams, and Manifold's OBJ API is stream-based on files, so they have file results only. Triangulation / f64 / reconstruction fixtures are generated by `scripts/gen_fixtures.py` (deterministic; sha256 in `scripts/fixtures-manifest.json`) and the Crater runner's `prep-oriented` (`.pn32`: vertices + area-weighted normals).

Raw JSON: `raw/<hold>/<cell>-<lib>-<variant>-r<round>.json` (+ `.err` with command line, exit code, wall time); no-such-operation records: `raw/nosuch/<op>-<lib>.json`; aggregated `results.json`, `tables.md`, `leads.json`; reconstruction fidelity `fidelity.jsonl`. Runner sources, build scripts, NOTES.md per library and the campaign driver: `scripts/`; exe sha256: `scripts/exe-sha256.txt`.

### Interchange: OBJ write (`write-obj`)

Crater: `mesh_io::export_mesh(.., MeshFileFormat::Obj, ..)` (crates/crater/src/mesh_io.rs:2167) + `std::fs::write`. Lanes: **cpu-only** (no GPU path in Crater; FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"; gpu-cpu / gpu-only: n/a).

Competitors:

- Trueform: `tf::write_obj(polygons, path)`; memory: `tf::write_obj_to_buffer`
- MeshLib: `MeshSave::toObj(mesh, path)` (no memory variant: the Rust bindings cannot construct a std::ostream)
- Manifold: `manifold::WriteOBJ(std::ofstream, MeshGL64)` (MeshGL64 built before the clock)

**Site table, file medium** (median ms)

| size | Crater cpu-only (default) | trueform (default) | meshlib (default) | manifold (default) | fastest competitor | lead |
|---|---|---|---|---|---|---|
| small | 5.40 | 4.40 | 4.13 | 4.42 | meshlib 4.13 | 0.77x |
| medium | 5.62 | 5.27 | 6.65 | 126 | trueform 5.27 | 0.94x |
| huge | 78.8 | 19.1 | 118 | 2265 | trueform 19.1 | 0.24x |
| giant | 441 | 133 | 614 | not measured | trueform 133 | 0.30x |

**Memory medium (no file), Crater vs Trueform** (median ms)

| size | Crater cpu-only (mem) | trueform (mem) | fastest competitor | lead |
|---|---|---|---|---|
| small | 0.111 | 0.059 | trueform 0.059 | 0.53x |
| medium | 3.80 | 0.424 | trueform 0.424 | 0.11x |
| huge | 67.8 | 5.41 | trueform 5.41 | 0.08x |
| giant | 336 | 24.7 | trueform 24.7 | 0.07x |

Full table (ms; tail = p99 with >= 500 samples, else max):

| size | library | variant | one-hit | median | p95 | tail | n | round medians | hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater cpu-only | default | 0.532 | 5.40 | 12.1 | 15.2 (max) | 252 | 5.40 | h01 |
| small | crater cpu-only | mem | 0.158 | 0.111 | 0.115 | 0.130 (p99) | 2000 | 0.111 | h01 |
| small | manifold | default | 4.42 | 4.42 | 15.5 | 45.2 (max) | 408 | 5.91, 4.07 | h01 |
| small | meshlib | default | 0.915 | 4.13 | 9.69 | 18.7 (p99) | 600 | 3.80, 4.16 | h01 |
| small | trueform | default | 0.519 | 4.40 | 6.29 | 7.53 (p99) | 735 | 4.39, 4.45 | h01 |
| small | trueform | mem | 0.106 | 0.059 | 0.063 | 0.082 (p99) | 4000 | 0.058, 0.059 | h01 |
| medium | crater cpu-only | default | 5.01 | 5.62 | 7.30 | 10.2 (max) | 212 | 5.62 | h04 |
| medium | crater cpu-only | mem | 4.64 | 3.80 | 4.16 | 5.80 (max) | 311 | 3.80 | h04 |
| medium | manifold | default | 128 | 126 | 133 | 144 (max) | 20 | 128, 124 | h04 |
| medium | meshlib | default | 11.2 | 6.65 | 8.03 | 23.8 (max) | 350 | 6.52, 6.88 | h04 |
| medium | trueform | default | 2.35 | 5.27 | 6.84 | 10.6 (max) | 451 | 5.49, 5.08 | h04 |
| medium | trueform | mem | 1.61 | 0.424 | 0.475 | 0.565 (p99) | 4000 | 0.420, 0.426 | h04 |
| huge | crater cpu-only | default | 91.2 | 78.8 | 83.7 | 93.1 (max) | 23 | 78.8 | h08 |
| huge | crater cpu-only | mem | 76.0 | 67.8 | 77.4 | 86.6 (max) | 26 | 67.8 | h08 |
| huge | manifold | default | 2502 | 2265 | 2656 | 2656 (max) | 10 | 2265, 2330 | h08 |
| huge | meshlib | default | 161 | 118 | 145 | 147 (max) | 31 | 124, 114 | h08 |
| huge | trueform | default | 21.4 | 19.1 | 28.3 | 56.4 (max) | 181 | 20.1, 17.2 | h08 |
| huge | trueform | mem | 7.93 | 5.41 | 6.11 | 7.13 (p99) | 660 | 5.50, 5.33 | h08 |
| giant | crater cpu-only | default | 463 | 441 | 519 | 519 (max) | 6 | 441 | h13 |
| giant | crater cpu-only | mem | 399 | 336 | 386 | 386 (max) | 8 | 336 | h13 |
| giant | meshlib | default | 840 | 614 | 696 | 696 (max) | 10 | 632, 588 | h13 |
| giant | trueform | default | 86.8 | 133 | 597 | 670 (max) | 30 | 130, 134 | h13 |
| giant | trueform | mem | 29.3 | 24.7 | 26.3 | 41.9 (max) | 202 | 25.2, 24.0 | h13 |

Outputs (computed after the clock, used for agreement):

| size | library | variant | vertices | triangles | area | signed volume / xy area | coord sum | bytes |
|---|---|---|---|---|---|---|---|---|
| small | crater | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | 30135 |
| small | crater | mem | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | 30135 |
| small | manifold | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.66405168542519 | 46408 |
| small | meshlib | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | 29805 |
| small | trueform | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.66405168542519 | 29828 |
| small | trueform | mem | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.66405168542519 | 29828 |
| medium | crater | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 1082157 |
| medium | crater | mem | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 1082157 |
| medium | manifold | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 1597906 |
| medium | meshlib | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 1080287 |
| medium | trueform | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 1080310 |
| medium | trueform | mem | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 1080310 |
| huge | crater | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | 20667436 |
| huge | crater | mem | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | 20667436 |
| huge | manifold | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417621901 | 29551486 |
| huge | meshlib | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | 20658772 |
| huge | trueform | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417621901 | 20658795 |
| huge | trueform | mem | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417621901 | 20658795 |
| giant | crater | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 109402615 |
| giant | crater | mem | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 109402615 |
| giant | meshlib | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 109382921 |
| giant | trueform | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 109382944 |
| giant | trueform | mem | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 109382944 |

Contract differences: All write `v`/`f` records of the same 15,202-vertex mesh (medium). Manifold writes 19-significant-digit doubles, so its file is ~48% larger (bytes column). Crater, Trueform and MeshLib write shortest round-trip f32 text (file sizes within 0.2%).

Agreement: AGREE. Every writer was handed the same mesh (counts, area, volume, coord sum identical in the outputs table); the files Crater wrote were re-read by Trueform, MeshLib and Manifold in the read-obj cells with identical counts/area/volume, and Crater/Trueform/MeshLib byte counts are within 0.2 % (Manifold +43-48 %: 19-digit doubles).

Behind: small 0.77x, medium 0.94x, huge 0.24x, giant 0.30x, small (memory) 0.53x, medium (memory) 0.11x, huge (memory) 0.08x, giant (memory) 0.07x. Hypothesis: Crater's OBJ exporter formats every number on one thread (no rayon in mesh_io.rs) into one `Vec<u8>`; Trueform formats in parallel (TBB) into its buffer, which is why the memory medium is ~9-12x apart while the file medium (OS write + on-close scan cost added to everyone) narrows to near parity.

Not measured: Manifold at Giant (offered, gap): its WriteOBJ took 2.27-2.33 s per call at Huge (h08), about 11-12 s per call at Giant (5x data); the protocol's minimum of 9 calls per run (one-hit + 3 warm + 5 samples) is ~105 s per round, so two rounds do not fit a ~3 min hold. Manifold is already the slowest writer at Huge (~120x Trueform's file write).

### Interchange: binary STL write (`write-stl-bin`)

Crater: `export_mesh(.., MeshFileFormat::StlBinary, ..)` (crates/crater/src/mesh_io.rs:2167) + `std::fs::write`. Lanes: **cpu-only** (no GPU path in Crater; FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"; gpu-cpu / gpu-only: n/a).

Competitors:

- Trueform: `tf::write_stl(polygons, path)`; primary variant `normals` = `tf::compute_normals` + `tf::tag_normals` inside the clock (Crater and MeshLib write facet normals; plain `write_stl` writes zero normals: variant `zero`). Memory: `tf::write_stl_to_buffer`
- MeshLib: `MeshSave::toBinaryStl(mesh, path)`
- Manifold: has no such operation (Manifold core I/O is only `ReadOBJ` / `WriteOBJ` (include/manifold/mesh.h:272-273); STL/PLY exist only in extras/meshIO.cpp through assimp (`ASSIMP_ENABLE`, off; assimp not available offline); raw/nosuch/write-stl-bin-manifold.json)

**Site table, file medium** (median ms)

| size | Crater cpu-only (default) | trueform (normals) | meshlib (default) | fastest competitor | lead |
|---|---|---|---|---|---|
| small | 0.354 | 0.447 | 18.0 | trueform 0.447 | 1.26x |
| medium | 4.35 | 5.29 | 6.87 | trueform 5.29 | 1.21x |
| huge | 450 | 24.7 | 106 | trueform 24.7 | 0.05x |
| giant | 284 | 123 | 528 | trueform 123 | 0.43x |

**Memory medium (no file), Crater vs Trueform** (median ms)

| size | Crater cpu-only (mem) | trueform (normals-mem) | fastest competitor | lead |
|---|---|---|---|---|
| small | 0.016 | 0.015 | trueform 0.015 | 0.92x |
| medium | 0.509 | 0.079 | trueform 0.079 | 0.15x |
| huge | 9.52 | 1.44 | trueform 1.44 | 0.15x |
| giant | 48.6 | 11.0 | trueform 11.0 | 0.23x |

Full table (ms; tail = p99 with >= 500 samples, else max):

| size | library | variant | one-hit | median | p95 | tail | n | round medians | hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater cpu-only | default | 0.346 | 0.354 | 18.4 | 19.7 (max) | 149 | 0.354 | h01 |
| small | crater cpu-only | mem | 0.036 | 0.016 | 0.028 | 0.035 (p99) | 2000 | 0.016 | h01 |
| small | meshlib | default | 0.671 | 18.0 | 19.4 | 20.8 (max) | 157 | 18.0, 18.1 | h01 |
| small | trueform | normals | 0.645 | 0.447 | 18.5 | 22.5 (max) | 408 | 0.479, 0.428 | h01 |
| small | trueform | normals-mem | 0.362 | 0.015 | 0.018 | 0.020 (p99) | 4000 | 0.015, 0.014 | h01 |
| small | trueform | zero | 0.346 | 0.370 | 6.72 | 7.90 (p99) | 902 | 0.352, 0.393 | h01 |
| small | trueform | zero-mem | 0.019 | 0.0045 | 0.0046 | 0.0061 (p99) | 4000 | 0.0045, 0.0045 | h01 |
| medium | crater cpu-only | default | 1.62 | 4.35 | 5.73 | 12.2 (max) | 268 | 4.35 | h04 |
| medium | crater cpu-only | mem | 0.733 | 0.509 | 0.566 | 0.793 (p99) | 2000 | 0.509 | h04 |
| medium | meshlib | default | 6.71 | 6.87 | 8.91 | 16.0 (max) | 337 | 6.83, 6.91 | h04 |
| medium | trueform | normals | 1.85 | 5.29 | 6.27 | 7.44 (max) | 470 | 5.26, 5.31 | h04 |
| medium | trueform | normals-mem | 0.904 | 0.079 | 0.095 | 0.112 (p99) | 4000 | 0.079, 0.078 | h04 |
| medium | trueform | zero | 1.50 | 5.72 | 7.29 | 9.68 (max) | 425 | 5.65, 5.85 | h04 |
| medium | trueform | zero-mem | 0.811 | 0.051 | 0.063 | 0.071 (p99) | 4000 | 0.053, 0.050 | h04 |
| huge | crater cpu-only | default | 846 | 450 | 1545 | 1545 (max) | 5 | 450 | h08 |
| huge | crater cpu-only | mem | 13.0 | 9.52 | 14.1 | 15.9 (max) | 180 | 9.52 | h08 |
| huge | meshlib | default | 119 | 106 | 132 | 146 (max) | 33 | 103, 114 | h08 |
| huge | trueform | normals | 30.9 | 24.7 | 81.4 | 358 (max) | 94 | 24.5, 75.1 | h08 |
| huge | trueform | normals-mem | 3.76 | 1.44 | 1.69 | 1.85 (p99) | 800 | 1.27, 1.50 | h08 |
| huge | trueform | zero | 18.8 | 25.8 | 263 | 2032 (max) | 52 | 22.8, 74.7 | h08 |
| huge | trueform | zero-mem | 3.01 | 0.910 | 1.16 | 1.29 (p99) | 800 | 0.803, 1.00 | h08 |
| giant | crater cpu-only | default | 275 | 284 | 325 | 325 (max) | 9 | 284 | h13 |
| giant | crater cpu-only | mem | 74.0 | 48.6 | 63.7 | 67.9 (max) | 49 | 48.6 | h13 |
| giant | meshlib | default | 575 | 528 | 604 | 604 (max) | 10 | 544, 513 | h13 |
| giant | trueform | normals | 261 | 123 | 351 | 643 (max) | 30 | 239, 118 | h13 |
| giant | trueform | normals-mem | 20.9 | 11.0 | 11.8 | 29.7 (max) | 447 | 11.1, 11.0 | h13 |
| giant | trueform | zero | 132 | 192 | 289 | 668 (max) | 25 | 143, 196 | h13 |
| giant | trueform | zero-mem | 9.52 | 7.54 | 8.36 | 9.08 (p99) | 656 | 7.53, 7.54 | h13 |

Outputs (computed after the clock, used for agreement):

| size | library | variant | vertices | triangles | area | signed volume / xy area | coord sum | bytes |
|---|---|---|---|---|---|---|---|---|
| small | crater | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | 48084 |
| small | crater | mem | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | 48084 |
| small | meshlib | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | 48084 |
| small | trueform | normals | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.66405168542519 | 48084 |
| small | trueform | normals-mem | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.66405168542519 | 48084 |
| small | trueform | zero | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.66405168542519 | 48084 |
| small | trueform | zero-mem | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.66405168542519 | 48084 |
| medium | crater | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 1520084 |
| medium | crater | mem | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 1520084 |
| medium | meshlib | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 1520084 |
| medium | trueform | normals | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 1520084 |
| medium | trueform | normals-mem | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 1520084 |
| medium | trueform | zero | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 1520084 |
| medium | trueform | zero-mem | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 1520084 |
| huge | crater | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | 26163284 |
| huge | crater | mem | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | 26163284 |
| huge | meshlib | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | 26163284 |
| huge | trueform | normals | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417621901 | 26163284 |
| huge | trueform | normals-mem | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417621901 | 26163284 |
| huge | trueform | zero | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417621901 | 26163284 |
| huge | trueform | zero-mem | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417621901 | 26163284 |
| giant | crater | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 132595284 |
| giant | crater | mem | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 132595284 |
| giant | meshlib | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 132595284 |
| giant | trueform | normals | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 132595284 |
| giant | trueform | normals-mem | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 132595284 |
| giant | trueform | zero | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 132595284 |
| giant | trueform | zero-mem | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 132595284 |

Contract differences: Same 50-byte facet records, same byte count; facet normals computed by every library in the primary variants.

Agreement: AGREE. Identical byte counts (84 + 50 x triangles) for Crater, MeshLib and Trueform (both variants); Crater's file was read back by Trueform/MeshLib with identical welded counts and area/volume.

Behind: huge 0.05x, giant 0.43x, small (memory) 0.92x, medium (memory) 0.15x, huge (memory) 0.15x, giant (memory) 0.23x. Hypothesis: Memory medium: Crater computes each facet normal and serialises facets on one thread; Trueform's `write_stl_to_buffer` is parallel. File medium at Huge/Giant: Crater's samples swing 0.25-1.5 s for a 26 MB file while its memory variant is ~10 ms, so the file cost is the OS write path (one 26 MB `WriteFile` via `std::fs::write`, page-cache flush / on-close scan), not the encoder; Trueform's own file samples also jumped 24 -> 75 ms between rounds in the same hold.

Not measured: nothing (all four sizes). Caveat: file-medium samples at Huge/Giant are dominated by the OS write path and vary with the write-back state left by the runs before them in the hold; the memory-medium table isolates the encoders. A diagnostic hold (d01: Crater file writes with no preceding competitor writes) could not write its files because the system disk was full at that moment (OS error 112; raw/d01 kept, not used); only its memory-variant runs completed.

### Interchange: ASCII STL write (`write-stl-ascii`)

Crater: `export_mesh(.., MeshFileFormat::StlAscii, ..)` + `std::fs::write`. Lanes: **cpu-only** (no GPU path in Crater; FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"; gpu-cpu / gpu-only: n/a).

Competitors:

- MeshLib: `MeshSave::toAsciiStl(mesh, path)`
- Trueform: has no such operation (Trueform `include/trueform/io` holds only `read_obj`, `write_obj`, `read_stl` (binary + ASCII) and `write_stl` (binary); no ASCII STL writer; raw/nosuch/write-stl-ascii-trueform.json)
- Manifold: has no such operation (Manifold core I/O is only `ReadOBJ` / `WriteOBJ` (include/manifold/mesh.h:272-273); STL/PLY exist only in extras/meshIO.cpp through assimp (`ASSIMP_ENABLE`, off; assimp not available offline))

**Site table, file medium** (median ms)

| size | Crater cpu-only (default) | meshlib (default) | fastest competitor | lead |
|---|---|---|---|---|
| small | 6.62 | 4.60 | meshlib 4.60 | 0.70x |
| medium | 21.2 | 30.2 | meshlib 30.2 | 1.42x |
| huge | 913 | 572 | meshlib 572 | 0.63x |
| giant | 2724 | 2811 | meshlib 2811 | 1.03x |

Full table (ms; tail = p99 with >= 500 samples, else max):

| size | library | variant | one-hit | median | p95 | tail | n | round medians | hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater cpu-only | default | 1.15 | 6.62 | 7.86 | 8.97 (max) | 180 | 6.62 | h01 |
| small | crater cpu-only | mem | 0.722 | 0.578 | 0.610 | 0.800 (p99) | 2000 | 0.578 | h01 |
| small | meshlib | default | 1.42 | 4.60 | 5.75 | 6.85 (p99) | 513 | 4.65, 4.56 | h01 |
| medium | crater cpu-only | default | 22.5 | 21.2 | 23.2 | 24.8 (max) | 56 | 21.2 | h04 |
| medium | crater cpu-only | mem | 20.5 | 19.0 | 20.8 | 23.1 (max) | 63 | 19.0 | h04 |
| medium | meshlib | default | 32.2 | 30.2 | 34.1 | 55.9 (max) | 79 | 30.5, 29.6 | h04 |
| huge | crater cpu-only | default | 1087 | 913 | 1220 | 1220 (max) | 5 | 913 | h08 |
| huge | crater cpu-only | mem | 356 | 341 | 395 | 395 (max) | 6 | 341 | h08 |
| huge | meshlib | default | 635 | 572 | 710 | 710 (max) | 10 | 584, 565 | h08 |
| giant | crater cpu-only | default | 2185 | 2724 | 2907 | 2907 (max) | 5 | 2724 | h14 |
| giant | crater cpu-only | mem | 1876 | 1896 | 1952 | 1952 (max) | 5 | 1896 | h14 |
| giant | meshlib | default | 2794 | 2811 | 3042 | 3042 (max) | 10 | 2937, 2708 | h14 |

Outputs (computed after the clock, used for agreement):

| size | library | variant | vertices | triangles | area | signed volume / xy area | coord sum | bytes |
|---|---|---|---|---|---|---|---|---|
| small | crater | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | 216739 |
| small | crater | mem | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | 216739 |
| small | meshlib | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | 186070 |
| medium | crater | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 6866236 |
| medium | crater | mem | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 6866236 |
| medium | meshlib | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 5943117 |
| huge | crater | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | 118252688 |
| huge | crater | mem | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | 118252688 |
| huge | meshlib | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | 102501941 |
| giant | crater | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 599330830 |
| giant | crater | mem | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 599330830 |
| giant | meshlib | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 519655492 |

Contract differences: Crater writes `facet normal`/`vertex` lines with more digits than MeshLib (file ~15% larger at medium); both round-trip the f32 positions.

Agreement: AGREE. Same mesh written; Crater's ASCII STL reads back identically in Trueform/MeshLib (read-stl-ascii cells). File sizes differ by number formatting (Crater +15 %).

Behind: small 0.70x, huge 0.63x. Hypothesis: Large text file through the OS (118 MB at Huge): Crater's file samples are dominated by the write of a single large buffer; memory variant shown in the full table.

Not measured: nothing (all four sizes; same file-medium caveat as write-stl-bin).

### Interchange: binary PLY write (`write-ply-bin`)

Crater: `export_mesh(.., MeshFileFormat::PlyBinaryLittleEndian, ..)` + `std::fs::write`. Lanes: **cpu-only** (no GPU path in Crater; FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"; gpu-cpu / gpu-only: n/a).

Competitors:

- MeshLib: `MeshSave::toPly(mesh, path)` (binary little-endian)
- Trueform: has no such operation (Trueform `include/trueform/io` holds only `read_obj`, `write_obj`, `read_stl` (binary + ASCII) and `write_stl` (binary); raw/nosuch/write-ply-bin-trueform.json)
- Manifold: has no such operation (Manifold core I/O is only `ReadOBJ` / `WriteOBJ` (include/manifold/mesh.h:272-273); STL/PLY exist only in extras/meshIO.cpp through assimp (`ASSIMP_ENABLE`, off; assimp not available offline); raw/nosuch/write-ply-bin-manifold.json)

**Site table, file medium** (median ms)

| size | Crater cpu-only (default) | meshlib (default) | fastest competitor | lead |
|---|---|---|---|---|
| small | 0.325 | 0.454 | meshlib 0.454 | 1.40x |
| medium | 4.07 | 3.95 | meshlib 3.95 | 0.97x |
| huge | 7.47 | 39.2 | meshlib 39.2 | 5.24x |
| giant | 66.2 | 212 | meshlib 212 | 3.20x |

Full table (ms; tail = p99 with >= 500 samples, else max):

| size | library | variant | one-hit | median | p95 | tail | n | round medians | hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater cpu-only | default | 0.307 | 0.325 | 5.62 | 15.0 (p99) | 500 | 0.325 | h01 |
| small | crater cpu-only | mem | 0.019 | 0.0029 | 0.0043 | 0.0050 (p99) | 2000 | 0.0029 | h01 |
| small | meshlib | default | 0.524 | 0.454 | 5.30 | 6.70 (p99) | 1064 | 0.483, 0.440 | h01 |
| medium | crater cpu-only | default | 0.623 | 4.07 | 5.44 | 11.3 (max) | 306 | 4.07 | h04 |
| medium | crater cpu-only | mem | 0.259 | 0.085 | 0.087 | 0.089 (p99) | 2000 | 0.085 | h04 |
| medium | meshlib | default | 2.81 | 3.95 | 5.13 | 6.17 (p99) | 602 | 4.09, 3.86 | h04 |
| huge | crater cpu-only | default | 5.95 | 7.47 | 9.27 | 10.8 (max) | 240 | 7.47 | h09 |
| huge | crater cpu-only | mem | 3.84 | 1.74 | 2.90 | 4.98 (max) | 400 | 1.74 | h09 |
| huge | meshlib | default | 39.1 | 39.2 | 45.7 | 49.1 (max) | 91 | 39.4, 39.1 | h09 |
| giant | crater cpu-only | default | 98.1 | 66.2 | 78.6 | 92.1 (max) | 37 | 66.2 | h13 |
| giant | crater cpu-only | mem | 11.0 | 8.58 | 9.78 | 10.7 (max) | 286 | 8.58 | h13 |
| giant | meshlib | default | 227 | 212 | 235 | 247 (max) | 24 | 200, 215 | h13 |

Outputs (computed after the clock, used for agreement):

| size | library | variant | vertices | triangles | area | signed volume / xy area | coord sum | bytes |
|---|---|---|---|---|---|---|---|---|
| small | crater | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | 18476 |
| small | crater | mem | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | 18476 |
| small | meshlib | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | 18463 |
| medium | crater | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 577840 |
| medium | crater | mem | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 577840 |
| medium | meshlib | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 577827 |
| huge | crater | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | 9942258 |
| huge | crater | mem | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | 9942258 |
| huge | meshlib | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | 9942245 |
| giant | crater | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 50386420 |
| giant | crater | mem | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 50386420 |
| giant | meshlib | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 50386407 |

Contract differences: Same layout (float xyz vertices, uchar-count int faces); byte counts differ only by header text.

Agreement: AGREE. Byte counts equal up to header text (13 bytes); Crater's file reads back identically in MeshLib (read-ply-bin).

Behind: medium 0.97x. Hypothesis: Serial encoder in Crater vs MeshLib's parallel/bulk writes; at these sizes the file write dominates both.

Not measured: nothing (all four sizes measured).

### Interchange: ASCII PLY write (`write-ply-ascii`)

Crater: `export_mesh(.., MeshFileFormat::PlyAscii, ..)` + `std::fs::write`. Lanes: **cpu-only** (no GPU path in Crater; FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"; gpu-cpu / gpu-only: n/a).

Competitors:

- Trueform: has no such operation (Trueform `include/trueform/io` holds only `read_obj`, `write_obj`, `read_stl` (binary + ASCII) and `write_stl` (binary); raw/nosuch/write-ply-ascii-trueform.json)
- MeshLib: has no such operation (`MeshSave::toPly` writes binary_little_endian only, no ASCII switch in SaveSettings; raw/nosuch/write-ply-ascii-meshlib.json)
- Manifold: has no such operation (Manifold core I/O is only `ReadOBJ` / `WriteOBJ` (include/manifold/mesh.h:272-273); STL/PLY exist only in extras/meshIO.cpp through assimp (`ASSIMP_ENABLE`, off; assimp not available offline))

**Site table, file medium** (median ms)

| size | Crater cpu-only (default) |  | fastest competitor | lead |
|---|---|---|---|---|
| small | 4.58 | - | - |
| medium | 5.13 | - | - |
| huge | 78.4 | - | - |
| giant | 481 | - | - |

Full table (ms; tail = p99 with >= 500 samples, else max):

| size | library | variant | one-hit | median | p95 | tail | n | round medians | hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater cpu-only | default | 0.433 | 4.58 | 6.29 | 14.0 (max) | 365 | 4.58 | h01 |
| small | crater cpu-only | mem | 0.151 | 0.106 | 0.139 | 0.168 (p99) | 2000 | 0.106 | h01 |
| medium | crater cpu-only | default | 4.60 | 5.13 | 6.53 | 12.6 (max) | 229 | 5.13 | h04 |
| medium | crater cpu-only | mem | 4.07 | 3.59 | 4.03 | 5.25 (max) | 328 | 3.59 | h04 |
| huge | crater cpu-only | default | 83.9 | 78.4 | 91.5 | 91.8 (max) | 23 | 78.4 | h09 |
| huge | crater cpu-only | mem | 68.5 | 63.8 | 75.1 | 75.4 (max) | 28 | 63.8 | h09 |
| giant | crater cpu-only | default | 485 | 481 | 549 | 549 (max) | 6 | 481 | h13 |
| giant | crater cpu-only | mem | 339 | 342 | 378 | 378 (max) | 8 | 342 | h13 |

Outputs (computed after the clock, used for agreement):

| size | library | variant | vertices | triangles | area | signed volume / xy area | coord sum | bytes |
|---|---|---|---|---|---|---|---|---|
| small | crater | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | 29325 |
| small | crater | mem | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | 29325 |
| medium | crater | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 1051900 |
| medium | crater | mem | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 1051900 |
| huge | crater | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | 20144311 |
| huge | crater | mem | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | 20144311 |
| giant | crater | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 106750847 |
| giant | crater | mem | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 106750847 |

Contract differences: Crater only (no competitor offers it): numbers are Crater's own, no lead.

Agreement: Crater only; its file reads back identically in MeshLib (read-ply-ascii cells).

Behind: none.

Not measured: nothing (all four sizes measured).

### Interchange: native lossless container write (`write-native`)

Crater: `export_mesh(.., MeshFileFormat::BoolComputeBinary, ..)` (BCMESH02, CRC-protected) + `std::fs::write`. Lanes: **cpu-only** (no GPU path in Crater; FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"; gpu-cpu / gpu-only: n/a).

Competitors:

- MeshLib: `MeshSave::toMrmesh(mesh, path)` (.mrmesh: raw topology + points)
- Trueform: has no such operation (no native container in include/trueform/io; raw/nosuch/write-native-trueform.json)
- Manifold: has no such operation (Manifold core I/O is only `ReadOBJ` / `WriteOBJ` (include/manifold/mesh.h:272-273); STL/PLY exist only in extras/meshIO.cpp through assimp (`ASSIMP_ENABLE`, off; assimp not available offline); raw/nosuch/write-native-manifold.json)

**Site table, file medium** (median ms)

| size | Crater cpu-only (default) | meshlib (default) | fastest competitor | lead |
|---|---|---|---|---|
| small | 2.66 | 0.334 | meshlib 0.334 | 0.13x |
| medium | 4.23 | 3.30 | meshlib 3.30 | 0.78x |
| huge | 36.8 | 15.4 | meshlib 15.4 | 0.42x |
| giant | 218 | 183 | meshlib 183 | 0.84x |

Full table (ms; tail = p99 with >= 500 samples, else max):

| size | library | variant | one-hit | median | p95 | tail | n | round medians | hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater cpu-only | default | 0.318 | 2.66 | 4.50 | 6.01 (p99) | 596 | 2.66 | h01 |
| small | crater cpu-only | mem | 0.066 | 0.059 | 0.060 | 0.063 (p99) | 2000 | 0.059 | h01 |
| small | meshlib | default | 0.552 | 0.334 | 4.18 | 5.14 (p99) | 1420 | 0.305, 0.369 | h01 |
| medium | crater cpu-only | default | 2.28 | 4.23 | 5.51 | 14.8 (max) | 279 | 4.23 | h04 |
| medium | crater cpu-only | mem | 1.91 | 1.87 | 1.89 | 1.99 (p99) | 642 | 1.87 | h04 |
| medium | meshlib | default | 1.08 | 3.30 | 4.49 | 5.18 (p99) | 711 | 3.62, 3.11 | h04 |
| huge | crater cpu-only | default | 36.0 | 36.8 | 201 | 433 (max) | 34 | 36.8 | h09 |
| huge | crater cpu-only | mem | 33.6 | 33.4 | 35.0 | 38.5 (max) | 54 | 33.4 | h09 |
| huge | meshlib | default | 12.9 | 15.4 | 89.2 | 331 (max) | 148 | 15.6, 14.7 | h09 |
| giant | crater cpu-only | default | 218 | 218 | 220 | 220 (max) | 12 | 218 | h13 |
| giant | crater cpu-only | mem | 168 | 168 | 169 | 169 (max) | 15 | 168 | h13 |
| giant | meshlib | default | 176 | 183 | 235 | 494 (max) | 27 | 181, 184 | h13 |

Outputs (computed after the clock, used for agreement):

| size | library | variant | vertices | triangles | area | signed volume / xy area | coord sum | bytes |
|---|---|---|---|---|---|---|---|---|
| small | crater | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | 17348 |
| small | crater | mem | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | 17348 |
| small | meshlib | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | 57648 |
| medium | crater | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 547268 |
| medium | crater | mem | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 547268 |
| medium | meshlib | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | 1824048 |
| huge | crater | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | 9418820 |
| huge | crater | mem | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | 9418820 |
| huge | meshlib | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | 31395888 |
| giant | crater | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 47734340 |
| giant | crater | mem | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 47734340 |
| giant | meshlib | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | 159114288 |

Contract differences: Different containers: Crater BCMESH02 (compact indexed + CRC over headers and payload) is ~3.3x smaller than MeshLib's .mrmesh (half-edge topology dump). Each library's own lossless format is the like-for-like user choice.

Agreement: Each library writes its own container; both round-trip losslessly in the read-native cells (counts, area, volume equal to the source).

Behind: small 0.13x, medium 0.78x, huge 0.42x, giant 0.84x. Hypothesis: Crater computes a CRC over the payload inside the clock; at Small the `.bcmesh` file cost is OS-dominated (memory variant ~0.06 ms vs 2.7 ms file: an on-close scan of the unfamiliar extension is the likely cost; `.mrmesh` files did not show it).

Not measured: nothing (all four sizes measured).

### Interchange: OBJ read (`read-obj`)

Crater: `std::fs::read` + `mesh_io::import_mesh(.., Some(MeshFileFormat::Obj), ..)` (crates/crater/src/mesh_io.rs:2144). Lanes: **cpu-only** (no GPU path in Crater; FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"; gpu-cpu / gpu-only: n/a).

Competitors:

- Trueform: `tf::read_obj<int,3,float>(path)`; memory: the byte-range overload
- MeshLib: `MeshLoad::fromObj(path)`
- Manifold: `manifold::ReadOBJ(std::ifstream)` -> MeshGL64

**Site table, file medium** (median ms)

| size | Crater cpu-only (default) | trueform (default) | meshlib (default) | manifold (default) | fastest competitor | lead |
|---|---|---|---|---|---|---|
| small | 0.434 | 0.081 | 0.368 | 1.74 | trueform 0.081 | 0.19x |
| medium | 16.6 | 1.90 | 4.10 | 59.6 | trueform 1.90 | 0.11x |
| huge | 347 | 38.4 | 51.7 | 1030 | trueform 38.4 | 0.11x |
| giant | 2137 | 199 | 229 | not measured | trueform 199 | 0.09x |

**Memory medium (no file), Crater vs Trueform** (median ms)

| size | Crater cpu-only (mem) | trueform (mem) | fastest competitor | lead |
|---|---|---|---|---|
| small | 0.374 | 0.042 | trueform 0.042 | 0.11x |
| medium | 17.5 | 1.45 | trueform 1.45 | 0.08x |
| huge | 333 | 26.0 | trueform 26.0 | 0.08x |
| giant | 2139 | 133 | trueform 133 | 0.06x |

Full table (ms; tail = p99 with >= 500 samples, else max):

| size | library | variant | one-hit | median | p95 | tail | n | round medians | hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater cpu-only | default | 0.898 | 0.434 | 0.562 | 0.699 (p99) | 2000 | 0.434 | h02 |
| small | crater cpu-only | mem | 0.694 | 0.374 | 0.410 | 0.562 (p99) | 2000 | 0.374 | h02 |
| small | manifold | default | 1.91 | 1.74 | 2.09 | 2.70 (p99) | 1340 | 1.75, 1.73 | h02 |
| small | meshlib | default | 1.23 | 0.368 | 0.452 | 0.568 (p99) | 4000 | 0.359, 0.379 | h02 |
| small | trueform | default | 0.283 | 0.081 | 0.107 | 0.137 (p99) | 4000 | 0.080, 0.083 | h02 |
| small | trueform | mem | 0.110 | 0.042 | 0.047 | 0.054 (p99) | 4000 | 0.042, 0.043 | h02 |
| medium | crater cpu-only | default | 19.4 | 16.6 | 20.0 | 20.7 (max) | 71 | 16.6 | h05 |
| medium | crater cpu-only | mem | 20.5 | 17.5 | 21.4 | 24.8 (max) | 67 | 17.5 | h05 |
| medium | manifold | default | 82.2 | 59.6 | 62.7 | 63.4 (max) | 41 | 59.0, 59.7 | h05 |
| medium | meshlib | default | 6.74 | 4.10 | 4.42 | 4.70 (p99) | 583 | 4.13, 4.08 | h05 |
| medium | trueform | default | 3.90 | 1.90 | 2.21 | 2.59 (p99) | 1236 | 1.91, 1.90 | h05 |
| medium | trueform | mem | 1.59 | 1.45 | 1.73 | 2.15 (p99) | 1616 | 1.44, 1.46 | h05 |
| huge | crater cpu-only | default | 373 | 347 | 351 | 351 (max) | 6 | 347 | h10 |
| huge | crater cpu-only | mem | 376 | 333 | 388 | 388 (max) | 6 | 333 | h10 |
| huge | manifold | default | 1135 | 1030 | 1118 | 1118 (max) | 10 | 1038, 1029 | h10 |
| huge | meshlib | default | 59.5 | 51.7 | 58.5 | 61.2 (max) | 71 | 48.1, 53.5 | h10 |
| huge | trueform | default | 76.9 | 38.4 | 42.3 | 48.3 (max) | 94 | 38.7, 38.2 | h10 |
| huge | trueform | mem | 27.5 | 26.0 | 29.8 | 32.3 (max) | 137 | 26.6, 25.8 | h10 |
| giant | crater cpu-only | default | 2497 | 2137 | 2239 | 2239 (max) | 5 | 2137 | h16 |
| giant | crater cpu-only | mem | 2488 | 2139 | 2315 | 2315 (max) | 5 | 2139 | h16 |
| giant | meshlib | default | 276 | 229 | 246 | 248 (max) | 22 | 235, 229 | h16 |
| giant | trueform | default | 321 | 199 | 283 | 303 (max) | 24 | 227, 198 | h16 |
| giant | trueform | mem | 148 | 133 | 151 | 153 (max) | 38 | 134, 133 | h16 |

Outputs (computed after the clock, used for agreement):

| size | library | variant | vertices | triangles | area | signed volume / xy area | coord sum | bytes |
|---|---|---|---|---|---|---|---|---|
| small | crater | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | - |
| small | crater | mem | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | - |
| small | manifold | default | 482 | 960 | 13.60940135167355 | 4.132550024868613 | -1.664051156272167 | - |
| small | meshlib | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | - |
| small | trueform | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.66405168542519 | - |
| small | trueform | mem | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.66405168542519 | - |
| medium | crater | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | - |
| medium | crater | mem | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | - |
| medium | manifold | default | 15202 | 30400 | 13.988891498141564 | 4.218319882818256 | -49.92133182890494 | - |
| medium | meshlib | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | - |
| medium | trueform | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | - |
| medium | trueform | mem | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | - |
| huge | crater | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | - |
| huge | crater | mem | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | - |
| huge | manifold | default | 261634 | 523264 | 14.002503512166786 | 4.221339084587275 | -851.9911513009465 | - |
| huge | meshlib | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | - |
| huge | trueform | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417621901 | - |
| huge | trueform | mem | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417621901 | - |
| giant | crater | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | - |
| giant | crater | mem | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | - |
| giant | meshlib | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | - |
| giant | trueform | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | - |
| giant | trueform | mem | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | - |

Contract differences: All return the same indexed mesh (counts, area, volume equal; Manifold reads f64). Crater's importer also validates indices, builds its topology report and provenance policy.

Agreement: AGREE. Crater, Trueform and MeshLib return identical vertex/triangle counts, area, volume and coordinate sum at every size; Manifold (f64 parse of the f32 text) agrees to 2e-10 relative.

Behind: small 0.19x, medium 0.11x, huge 0.11x, giant 0.09x, small (memory) 0.11x, medium (memory) 0.08x, huge (memory) 0.08x, giant (memory) 0.06x. Hypothesis: Crater's OBJ parser is single-threaded (no rayon in mesh_io.rs) and validates/reports per record; Trueform parses in parallel chunks (TBB) and is 5-12x faster; MeshLib also parses in parallel.

Not measured: Manifold at Giant (offered, gap): ReadOBJ took 1.03 s per call at Huge (h10), ~5 s per call expected at Giant; 9 calls x 2 rounds plus the other libraries exceed a ~3 min hold. Manifold is already the slowest reader at Huge (27x Trueform).

### Interchange: binary STL read (`read-stl-bin`)

Crater: `std::fs::read` + `import_mesh(.., StlBinary, ..)` with `StlVertexPolicy::WeldExact` (primary) or `TriangleSoup`. Lanes: **cpu-only** (no GPU path in Crater; FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"; gpu-cpu / gpu-only: n/a).

Competitors:

- Trueform: `tf::read_stl<int>(path)` (auto-detect; welds equal positions via `tf::clean::polygon_soup`); memory: byte-range overload
- MeshLib: `MeshLoad::fromBinaryStl(path)` (welds equal positions)
- Manifold: has no such operation (Manifold core I/O is only `ReadOBJ` / `WriteOBJ` (include/manifold/mesh.h:272-273); STL/PLY exist only in extras/meshIO.cpp through assimp (`ASSIMP_ENABLE`, off; assimp not available offline); raw/nosuch/read-stl-bin-manifold.json)

**Site table, file medium** (median ms)

| size | Crater cpu-only (weld) | trueform (default) | meshlib (default) | fastest competitor | lead |
|---|---|---|---|---|---|
| small | 0.118 | 0.156 | 0.270 | trueform 0.156 | 1.32x |
| medium | 4.21 | 2.32 | 4.11 | trueform 2.32 | 0.55x |
| huge | 113 | 39.2 | 45.4 | trueform 39.2 | 0.35x |
| giant | 666 | 212 | 232 | trueform 212 | 0.32x |

**Memory medium (no file), Crater vs Trueform** (median ms)

| size | Crater cpu-only (weld-mem) | trueform (mem) | fastest competitor | lead |
|---|---|---|---|---|
| small | 0.080 | 0.086 | trueform 0.086 | 1.07x |
| medium | 4.03 | 1.60 | trueform 1.60 | 0.40x |
| huge | 104 | 26.0 | trueform 26.0 | 0.25x |
| giant | 716 | 123 | trueform 123 | 0.17x |

Full table (ms; tail = p99 with >= 500 samples, else max):

| size | library | variant | one-hit | median | p95 | tail | n | round medians | hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater cpu-only | soup | 0.362 | 0.107 | 0.149 | 0.235 (p99) | 2000 | 0.107 | h02 |
| small | crater cpu-only | weld | 0.365 | 0.118 | 0.179 | 0.225 (p99) | 2000 | 0.118 | h02 |
| small | crater cpu-only | weld-mem | 0.227 | 0.080 | 0.086 | 0.101 (p99) | 2000 | 0.080 | h02 |
| small | meshlib | default | 0.909 | 0.270 | 0.319 | 0.402 (p99) | 4000 | 0.265, 0.276 | h02 |
| small | trueform | default | 0.865 | 0.156 | 0.206 | 0.240 (p99) | 4000 | 0.152, 0.161 | h02 |
| small | trueform | mem | 0.602 | 0.086 | 0.107 | 0.128 (p99) | 4000 | 0.079, 0.093 | h02 |
| medium | crater cpu-only | soup | 3.66 | 2.44 | 3.12 | 5.10 (max) | 471 | 2.44 | h05 |
| medium | crater cpu-only | weld | 5.77 | 4.21 | 4.52 | 6.01 (max) | 284 | 4.21 | h05 |
| medium | crater cpu-only | weld-mem | 5.76 | 4.03 | 4.45 | 5.92 (max) | 299 | 4.03 | h05 |
| medium | meshlib | default | 7.09 | 4.11 | 4.56 | 4.96 (p99) | 580 | 4.16, 4.08 | h05 |
| medium | trueform | default | 5.91 | 2.32 | 2.66 | 2.82 (p99) | 1039 | 2.34, 2.28 | h05 |
| medium | trueform | mem | 2.54 | 1.60 | 1.94 | 2.17 (p99) | 1489 | 1.56, 1.64 | h05 |
| huge | crater cpu-only | soup | 69.3 | 49.5 | 72.3 | 84.3 (max) | 35 | 49.5 | h10 |
| huge | crater cpu-only | weld | 123 | 113 | 143 | 143 (max) | 16 | 113 | h10 |
| huge | crater cpu-only | weld-mem | 116 | 104 | 127 | 127 (max) | 17 | 104 | h10 |
| huge | meshlib | default | 53.5 | 45.4 | 48.6 | 50.8 (max) | 80 | 45.4, 45.3 | h10 |
| huge | trueform | default | 72.7 | 39.2 | 43.9 | 58.9 (max) | 92 | 38.8, 39.3 | h10 |
| huge | trueform | mem | 26.6 | 26.0 | 29.2 | 32.1 (max) | 138 | 25.9, 26.2 | h10 |
| giant | crater cpu-only | soup | 402 | 288 | 429 | 429 (max) | 8 | 288 | h15 |
| giant | crater cpu-only | weld | 871 | 666 | 749 | 749 (max) | 5 | 666 | h15 |
| giant | crater cpu-only | weld-mem | 877 | 716 | 755 | 755 (max) | 5 | 716 | h15 |
| giant | meshlib | default | 258 | 232 | 248 | 267 (max) | 22 | 231, 233 | h15 |
| giant | trueform | default | 244 | 212 | 232 | 235 (max) | 25 | 199, 218 | h15 |
| giant | trueform | mem | 141 | 123 | 134 | 141 (max) | 41 | 126, 123 | h15 |

Outputs (computed after the clock, used for agreement):

| size | library | variant | vertices | triangles | area | signed volume / xy area | coord sum | bytes |
|---|---|---|---|---|---|---|---|---|
| small | crater | soup | 2880 | 960 | 13.609401318110708 | 4.132550010820247 | -10.712174258719994 | - |
| small | crater | weld | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | - |
| small | crater | weld-mem | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | - |
| small | meshlib | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | - |
| small | trueform | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854252319 | - |
| small | trueform | mem | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854252319 | - |
| medium | crater | soup | 91200 | 30400 | 13.988891499013366 | 4.218319882343325 | -299.7073237157193 | - |
| medium | crater | weld | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | - |
| medium | crater | weld-mem | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | - |
| medium | meshlib | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | - |
| medium | trueform | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.92133125073457 | - |
| medium | trueform | mem | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.92133125073457 | - |
| huge | crater | soup | 1569792 | 523264 | 14.00250351500072 | 4.221339084789238 | -5111.9673238461655 | - |
| huge | crater | weld | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | - |
| huge | crater | weld-mem | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | - |
| huge | meshlib | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | - |
| huge | trueform | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417618487 | - |
| huge | trueform | mem | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417618487 | - |
| giant | crater | soup | 7955712 | 2651904 | 14.003341979259647 | 4.221513620004393 | -25879.22785375078 | - |
| giant | crater | weld | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | - |
| giant | crater | weld-mem | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | - |
| giant | meshlib | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | - |
| giant | trueform | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503453 | - |
| giant | trueform | mem | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503453 | - |

Contract differences: Primary = welded indexed mesh for all three (15,202 vertices at medium); Crater `soup` (3 vertices per facet) reported in the full table.

Agreement: AGREE. Crater weld, Trueform and MeshLib return the same welded mesh (15,202 / 261,634 vertices at Medium / Huge) with identical area and volume; Crater soup returns 3 vertices per facet by design.

Behind: medium 0.55x, huge 0.35x, giant 0.32x, medium (memory) 0.40x, huge (memory) 0.25x, giant (memory) 0.17x. Hypothesis: Crater's exact weld is a serial sort/hash over all facet corners; Trueform and MeshLib weld in parallel.

Not measured: nothing (all four sizes measured).

### Interchange: ASCII STL read (`read-stl-ascii`)

Crater: `std::fs::read` + `import_mesh(.., StlAscii, ..)` with `WeldExact` (primary). Lanes: **cpu-only** (no GPU path in Crater; FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"; gpu-cpu / gpu-only: n/a).

Competitors:

- Trueform: `tf::read_stl<int>(path)`; memory: byte-range overload (null-terminated)
- MeshLib: `MeshLoad::fromASCIIStl(path)`
- Manifold: has no such operation (Manifold core I/O is only `ReadOBJ` / `WriteOBJ` (include/manifold/mesh.h:272-273); STL/PLY exist only in extras/meshIO.cpp through assimp (`ASSIMP_ENABLE`, off; assimp not available offline))

**Site table, file medium** (median ms)

| size | Crater cpu-only (weld) | trueform (default) | meshlib (default) | fastest competitor | lead |
|---|---|---|---|---|---|
| small | 0.810 | 0.572 | 0.776 | trueform 0.572 | 0.71x |
| medium | 27.3 | 12.9 | 15.0 | trueform 12.9 | 0.47x |
| huge | 489 | 217 | 240 | trueform 217 | 0.44x |
| giant | 2837 | 1120 | 1279 | trueform 1120 | 0.39x |

**Memory medium (no file), Crater vs Trueform** (median ms)

| size | Crater cpu-only (weld-mem) | trueform (mem) | fastest competitor | lead |
|---|---|---|---|---|
| small | 0.756 | 0.420 | trueform 0.420 | 0.56x |
| medium | 25.7 | 9.25 | trueform 9.25 | 0.36x |
| huge | 469 | 142 | trueform 142 | 0.30x |
| giant | 2689 | 721 | trueform 721 | 0.27x |

Full table (ms; tail = p99 with >= 500 samples, else max):

| size | library | variant | one-hit | median | p95 | tail | n | round medians | hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater cpu-only | soup | 1.07 | 0.769 | 0.822 | 0.892 (p99) | 1545 | 0.769 | h02 |
| small | crater cpu-only | weld | 1.06 | 0.810 | 0.981 | 1.26 (p99) | 1439 | 0.810 | h02 |
| small | crater cpu-only | weld-mem | 0.898 | 0.756 | 0.789 | 0.869 (p99) | 1574 | 0.756 | h02 |
| small | meshlib | default | 1.73 | 0.776 | 0.928 | 1.26 (p99) | 2979 | 0.773, 0.781 | h02 |
| small | trueform | default | 1.11 | 0.572 | 0.681 | 0.747 (p99) | 4000 | 0.577, 0.567 | h02 |
| small | trueform | mem | 0.959 | 0.420 | 0.539 | 0.910 (p99) | 4000 | 0.403, 0.438 | h02 |
| medium | crater cpu-only | soup | 26.8 | 24.6 | 30.9 | 31.2 (max) | 47 | 24.6 | h05 |
| medium | crater cpu-only | weld | 28.3 | 27.3 | 29.5 | 36.2 (max) | 43 | 27.3 | h05 |
| medium | crater cpu-only | weld-mem | 26.3 | 25.7 | 26.4 | 27.5 (max) | 47 | 25.7 | h05 |
| medium | meshlib | default | 19.2 | 15.0 | 17.0 | 19.5 (max) | 158 | 14.9, 15.0 | h05 |
| medium | trueform | default | 50.8 | 12.9 | 15.3 | 21.7 (max) | 181 | 12.8, 13.4 | h05 |
| medium | trueform | mem | 9.63 | 9.25 | 11.0 | 12.6 (max) | 255 | 9.25, 9.24 | h05 |
| huge | crater cpu-only | soup | 446 | 433 | 448 | 448 (max) | 5 | 433 | h10 |
| huge | crater cpu-only | weld | 515 | 489 | 505 | 505 (max) | 5 | 489 | h10 |
| huge | crater cpu-only | weld-mem | 479 | 469 | 495 | 495 (max) | 5 | 469 | h10 |
| huge | meshlib | default | 259 | 240 | 247 | 247 (max) | 16 | 241, 237 | h10 |
| huge | trueform | default | 336 | 217 | 231 | 231 (max) | 18 | 218, 211 | h10 |
| huge | trueform | mem | 144 | 142 | 148 | 161 (max) | 26 | 141, 143 | h10 |
| giant | crater cpu-only | weld | 3071 | 2837 | 3092 | 3092 (max) | 5 | 2837 | h17 |
| giant | crater cpu-only | weld-mem | 2738 | 2689 | 2740 | 2740 (max) | 5 | 2689 | h17 |
| giant | meshlib | default | 1227 | 1279 | 1516 | 1516 (max) | 10 | 1394, 1275 | h17 |
| giant | trueform | default | 2013 | 1120 | 1180 | 1180 (max) | 5 | 1120 | h17 |
| giant | trueform | mem | 743 | 721 | 790 | 790 (max) | 10 | 726, 715 | h17 |

Outputs (computed after the clock, used for agreement):

| size | library | variant | vertices | triangles | area | signed volume / xy area | coord sum | bytes |
|---|---|---|---|---|---|---|---|---|
| small | crater | soup | 2880 | 960 | 13.609401318110708 | 4.132550010820247 | -10.712174258719994 | - |
| small | crater | weld | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | - |
| small | crater | weld-mem | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | - |
| small | meshlib | default | 482 | 960 | 13.609401409944212 | 4.132550051097688 | -1.6640513389731355 | - |
| small | trueform | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854252319 | - |
| small | trueform | mem | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854252319 | - |
| medium | crater | soup | 91200 | 30400 | 13.988891499013366 | 4.218319882343325 | -299.7073237157193 | - |
| medium | crater | weld | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | - |
| medium | crater | weld-mem | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | - |
| medium | meshlib | default | 15202 | 30400 | 13.988891571111953 | 4.218319923046994 | -49.9213302150919 | - |
| medium | trueform | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.92133125073457 | - |
| medium | trueform | mem | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.92133125073457 | - |
| huge | crater | soup | 1569792 | 523264 | 14.00250351500072 | 4.221339084789238 | -5111.9673238461655 | - |
| huge | crater | weld | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | - |
| huge | crater | weld-mem | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | - |
| huge | meshlib | default | 261634 | 523264 | 14.00250359385282 | 4.22133912801863 | -851.991132828682 | - |
| huge | trueform | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417618487 | - |
| huge | trueform | mem | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417618487 | - |
| giant | crater | weld | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | - |
| giant | crater | weld-mem | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | - |
| giant | meshlib | default | 1325954 | 2651904 | 14.00334205911744 | 4.221513663179001 | -4313.203080426683 | - |
| giant | trueform | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503453 | - |
| giant | trueform | mem | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503453 | - |

Contract differences: Same welded result. MeshLib parses floats with a slightly different rounding path (area/volume differ in the 8th digit).

Agreement: AGREE. Crater weld and Trueform identical; MeshLib's float parse differs in the 8th significant digit of area/volume (its own text-to-float path), same counts.

Behind: small 0.71x, medium 0.47x, huge 0.44x, giant 0.39x, small (memory) 0.56x, medium (memory) 0.36x, huge (memory) 0.30x, giant (memory) 0.27x. Hypothesis: Serial text parse + serial weld in Crater vs parallel parse in Trueform.

Not measured: Giant: Trueform `default` (file) round 2 is missing (h17's result file could not be written: the disk was full at that moment); Trueform's Giant file number is round 1 only (n = 5). Everything else measured.

### Interchange: binary PLY read (`read-ply-bin`)

Crater: `std::fs::read` + `import_mesh(.., PlyBinaryLittleEndian, ..)`. Lanes: **cpu-only** (no GPU path in Crater; FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"; gpu-cpu / gpu-only: n/a).

Competitors:

- MeshLib: `MeshLoad::fromPly(path)`
- Trueform: has no such operation (Trueform `include/trueform/io` holds only `read_obj`, `write_obj`, `read_stl` (binary + ASCII) and `write_stl` (binary); raw/nosuch/read-ply-bin-trueform.json)
- Manifold: has no such operation (Manifold core I/O is only `ReadOBJ` / `WriteOBJ` (include/manifold/mesh.h:272-273); STL/PLY exist only in extras/meshIO.cpp through assimp (`ASSIMP_ENABLE`, off; assimp not available offline); raw/nosuch/read-ply-bin-manifold.json)

**Site table, file medium** (median ms)

| size | Crater cpu-only (default) | meshlib (default) | fastest competitor | lead |
|---|---|---|---|---|
| small | 0.123 | 0.207 | meshlib 0.207 | 1.69x |
| medium | 3.36 | 1.88 | meshlib 1.88 | 0.56x |
| huge | 64.6 | 25.7 | meshlib 25.7 | 0.40x |
| giant | 394 | 123 | meshlib 123 | 0.31x |

Full table (ms; tail = p99 with >= 500 samples, else max):

| size | library | variant | one-hit | median | p95 | tail | n | round medians | hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater cpu-only | default | 0.313 | 0.123 | 0.176 | 0.225 (p99) | 2000 | 0.123 | h02 |
| small | crater cpu-only | mem | 0.207 | 0.081 | 0.084 | 0.087 (p99) | 2000 | 0.081 | h02 |
| small | meshlib | default | 0.839 | 0.207 | 0.247 | 0.273 (p99) | 4000 | 0.208, 0.207 | h02 |
| medium | crater cpu-only | default | 4.55 | 3.36 | 4.70 | 6.41 (max) | 338 | 3.36 | h05 |
| medium | crater cpu-only | mem | 4.04 | 3.12 | 3.77 | 4.86 (max) | 375 | 3.12 | h05 |
| medium | meshlib | default | 3.58 | 1.88 | 2.12 | 2.51 (p99) | 1271 | 1.88, 1.86 | h05 |
| huge | crater cpu-only | default | 85.8 | 64.6 | 75.8 | 76.1 (max) | 28 | 64.6 | h09 |
| huge | crater cpu-only | mem | 71.7 | 61.4 | 82.7 | 84.9 (max) | 28 | 61.4 | h09 |
| huge | meshlib | default | 57.2 | 25.7 | 31.8 | 34.8 (max) | 140 | 23.1, 26.9 | h09 |
| giant | crater cpu-only | default | 418 | 394 | 567 | 567 (max) | 6 | 394 | h15 |
| giant | crater cpu-only | mem | 533 | 381 | 508 | 508 (max) | 6 | 381 | h15 |
| giant | meshlib | default | 164 | 123 | 169 | 180 (max) | 40 | 116, 135 | h15 |

Outputs (computed after the clock, used for agreement):

| size | library | variant | vertices | triangles | area | signed volume / xy area | coord sum | bytes |
|---|---|---|---|---|---|---|---|---|
| small | crater | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | - |
| small | crater | mem | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | - |
| small | meshlib | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | - |
| medium | crater | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | - |
| medium | crater | mem | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | - |
| medium | meshlib | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | - |
| huge | crater | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | - |
| huge | crater | mem | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | - |
| huge | meshlib | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | - |
| giant | crater | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | - |
| giant | crater | mem | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | - |
| giant | meshlib | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | - |

Contract differences: Same mesh out.

Agreement: AGREE. Identical counts, area, volume, coordinate sum.

Behind: medium 0.56x, huge 0.40x, giant 0.31x. Hypothesis: Crater's PLY reader decodes records one at a time with per-element validation; MeshLib bulk-copies the float/int arrays.

Not measured: nothing (all four sizes measured).

### Interchange: ASCII PLY read (`read-ply-ascii`)

Crater: `std::fs::read` + `import_mesh(.., PlyAscii, ..)`. Lanes: **cpu-only** (no GPU path in Crater; FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"; gpu-cpu / gpu-only: n/a).

Competitors:

- MeshLib: `MeshLoad::fromPly(path)` (reads ASCII PLY too)
- Trueform: has no such operation (Trueform `include/trueform/io` holds only `read_obj`, `write_obj`, `read_stl` (binary + ASCII) and `write_stl` (binary); raw/nosuch/read-ply-ascii-trueform.json)
- Manifold: has no such operation (Manifold core I/O is only `ReadOBJ` / `WriteOBJ` (include/manifold/mesh.h:272-273); STL/PLY exist only in extras/meshIO.cpp through assimp (`ASSIMP_ENABLE`, off; assimp not available offline))

**Site table, file medium** (median ms)

| size | Crater cpu-only (default) | meshlib (default) | fastest competitor | lead |
|---|---|---|---|---|
| small | 0.173 | 0.268 | meshlib 0.268 | 1.55x |
| medium | 5.54 | 3.69 | meshlib 3.69 | 0.67x |
| huge | 110 | 55.1 | meshlib 55.1 | 0.50x |
| giant | 631 | 261 | meshlib 261 | 0.41x |

Full table (ms; tail = p99 with >= 500 samples, else max):

| size | library | variant | one-hit | median | p95 | tail | n | round medians | hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater cpu-only | default | 0.364 | 0.173 | 0.197 | 0.232 (p99) | 2000 | 0.173 | h02 |
| small | crater cpu-only | mem | 0.268 | 0.141 | 0.165 | 0.244 (p99) | 2000 | 0.141 | h02 |
| small | meshlib | default | 0.780 | 0.268 | 0.313 | 0.382 (p99) | 4000 | 0.272, 0.262 | h02 |
| medium | crater cpu-only | default | 6.56 | 5.54 | 7.14 | 8.80 (max) | 209 | 5.54 | h05 |
| medium | crater cpu-only | mem | 6.13 | 5.33 | 6.78 | 8.81 (max) | 218 | 5.33 | h05 |
| medium | meshlib | default | 5.05 | 3.69 | 4.65 | 5.34 (p99) | 626 | 3.76, 3.59 | h05 |
| huge | crater cpu-only | default | 152 | 110 | 128 | 128 (max) | 17 | 110 | h09 |
| huge | crater cpu-only | mem | 121 | 110 | 132 | 132 (max) | 16 | 110 | h09 |
| huge | meshlib | default | 65.5 | 55.1 | 63.3 | 68.8 (max) | 66 | 53.4, 55.3 | h09 |
| giant | crater cpu-only | default | 623 | 631 | 639 | 639 (max) | 5 | 631 | h15 |
| giant | crater cpu-only | mem | 595 | 603 | 629 | 629 (max) | 5 | 603 | h15 |
| giant | meshlib | default | 335 | 261 | 345 | 345 (max) | 19 | 264, 256 | h15 |

Outputs (computed after the clock, used for agreement):

| size | library | variant | vertices | triangles | area | signed volume / xy area | coord sum | bytes |
|---|---|---|---|---|---|---|---|---|
| small | crater | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | - |
| small | crater | mem | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | - |
| small | meshlib | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | - |
| medium | crater | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | - |
| medium | crater | mem | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | - |
| medium | meshlib | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | - |
| huge | crater | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | - |
| huge | crater | mem | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | - |
| huge | meshlib | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | - |
| giant | crater | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | - |
| giant | crater | mem | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | - |
| giant | meshlib | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | - |

Contract differences: Same mesh out (file written by Crater; MeshLib cannot write ASCII PLY).

Agreement: AGREE. Identical counts, area, volume, coordinate sum.

Behind: medium 0.67x, huge 0.50x, giant 0.41x. Hypothesis: Serial tokeniser in Crater vs MeshLib's parallel float parsing.

Not measured: nothing (all four sizes measured).

### Interchange: native lossless container read (`read-native`)

Crater: `std::fs::read` + `import_mesh(.., BoolComputeBinary, ..)` (CRC verified). Lanes: **cpu-only** (no GPU path in Crater; FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"; gpu-cpu / gpu-only: n/a).

Competitors:

- MeshLib: `MeshLoad::fromMrmesh(path)`
- Trueform: has no such operation (raw/nosuch/read-native-trueform.json)
- Manifold: has no such operation (Manifold core I/O is only `ReadOBJ` / `WriteOBJ` (include/manifold/mesh.h:272-273); STL/PLY exist only in extras/meshIO.cpp through assimp (`ASSIMP_ENABLE`, off; assimp not available offline))

**Site table, file medium** (median ms)

| size | Crater cpu-only (default) | meshlib (default) | fastest competitor | lead |
|---|---|---|---|---|
| small | 0.132 | 0.244 | meshlib 0.244 | 1.85x |
| medium | 3.80 | 3.45 | meshlib 3.45 | 0.91x |
| huge | 73.8 | 61.4 | meshlib 61.4 | 0.83x |
| giant | 395 | 268 | meshlib 268 | 0.68x |

Full table (ms; tail = p99 with >= 500 samples, else max):

| size | library | variant | one-hit | median | p95 | tail | n | round medians | hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater cpu-only | default | 0.336 | 0.132 | 0.166 | 0.210 (p99) | 2000 | 0.132 | h02 |
| small | crater cpu-only | mem | 0.203 | 0.099 | 0.106 | 0.110 (p99) | 2000 | 0.099 | h02 |
| small | meshlib | default | 0.806 | 0.244 | 0.304 | 0.359 (p99) | 4000 | 0.246, 0.243 | h02 |
| medium | crater cpu-only | default | 4.87 | 3.80 | 4.27 | 4.63 (max) | 312 | 3.80 | h05 |
| medium | crater cpu-only | mem | 4.19 | 3.68 | 4.25 | 4.69 (max) | 321 | 3.68 | h05 |
| medium | meshlib | default | 5.12 | 3.45 | 3.83 | 4.30 (p99) | 691 | 3.42, 3.49 | h05 |
| huge | crater cpu-only | default | 86.3 | 73.8 | 78.6 | 90.2 (max) | 24 | 73.8 | h09 |
| huge | crater cpu-only | mem | 82.8 | 73.0 | 89.3 | 92.8 (max) | 24 | 73.0 | h09 |
| huge | meshlib | default | 104 | 61.4 | 69.8 | 71.7 (max) | 59 | 61.8, 61.1 | h09 |
| giant | crater cpu-only | default | 452 | 395 | 434 | 434 (max) | 7 | 395 | h15 |
| giant | crater cpu-only | mem | 430 | 371 | 417 | 417 (max) | 7 | 371 | h15 |
| giant | meshlib | default | 466 | 268 | 285 | 286 (max) | 20 | 260, 272 | h15 |

Outputs (computed after the clock, used for agreement):

| size | library | variant | vertices | triangles | area | signed volume / xy area | coord sum | bytes |
|---|---|---|---|---|---|---|---|---|
| small | crater | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | - |
| small | crater | mem | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | - |
| small | meshlib | default | 482 | 960 | 13.609401318110708 | 4.132550010820247 | -1.6640516854251333 | - |
| medium | crater | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | - |
| medium | crater | mem | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | - |
| medium | meshlib | default | 15202 | 30400 | 13.988891499013366 | 4.218319882343325 | -49.9213312507226 | - |
| huge | crater | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | - |
| huge | crater | mem | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | - |
| huge | meshlib | default | 261634 | 523264 | 14.00250351500072 | 4.221339084789238 | -851.9911417622046 | - |
| giant | crater | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | - |
| giant | crater | mem | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | - |
| giant | meshlib | default | 1325954 | 2651904 | 14.003341979259647 | 4.221513620004393 | -4313.20312503308 | - |

Contract differences: Each library reads its own container (Crater .bcmesh 3.3x smaller than .mrmesh); Crater verifies a CRC and rebuilds its index validation inside the clock.

Agreement: AGREE. Both containers round-trip the source mesh exactly (identical counts, area, volume, coordinate sum).

Behind: medium 0.91x, huge 0.83x, giant 0.68x. Hypothesis: CRC verification + validation in Crater; MeshLib reads raw arrays.

Not measured: nothing (all four sizes measured).

### Construction: sphere (`make-sphere`)

Crater: `primitives::uv_sphere(1, segments, rings)` (crates/crater/src/primitives.rs:47); segments x rings (32,16) / (160,96) / (512,512) / (1152,1152) = exactly 960 / 30,400 / 523,264 / 2,651,904 triangles. Lanes: **cpu-only** (no GPU path in Crater; FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"; gpu-cpu / gpu-only: n/a).

Competitors:

- Trueform: `tf::make_sphere_mesh(1, stacks, segments)` (same triangle counts)
- MeshLib: `makeUVSphere(1, h, v)` with (32,15) / (160,95) / (512,511) / (1152,1151) (2hv triangles = same counts)
- Manifold: `Manifold::Sphere(1, n)` + `GetMeshGL64` is a subdivided octahedron, not a UV sphere; n = 44 / 248 / 1024 / 2304 gives 968 / 30,752 / 524,288 / 2,654,208 triangles (labelled, +0.1-1.2%)

**Site table** (median ms)

| size | Crater cpu-only (plain) | trueform (default) | meshlib (default) | manifold (default) | fastest competitor | lead |
|---|---|---|---|---|---|---|
| small | 0.0051 | 0.0072 | 0.121 | 0.360 | trueform 0.0072 | 1.41x |
| medium | 0.160 | 0.186 | 1.35 | 13.0 | trueform 0.186 | 1.16x |
| huge | 3.19 | 2.57 | 14.8 | 147 | trueform 2.57 | 0.80x |
| giant | 23.3 | 4.02 | 92.5 | 828 | trueform 4.02 | 0.17x |

Full table (ms; tail = p99 with >= 500 samples, else max):

| size | library | variant | one-hit | median | p95 | tail | n | round medians | hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater cpu-only | plain | 0.036 | 0.0051 | 0.0052 | 0.0053 (p99) | 2000 | 0.0051 | h03 |
| small | manifold | default | 1.27 | 0.360 | 0.478 | 0.559 (p99) | 4000 | 0.365, 0.353 | h03 |
| small | meshlib | default | 0.697 | 0.121 | 0.137 | 0.163 (p99) | 4000 | 0.121, 0.120 | h03 |
| small | trueform | default | 0.448 | 0.0072 | 0.011 | 0.013 (p99) | 4000 | 0.0071, 0.0072 | h03 |
| medium | crater cpu-only | plain | 0.277 | 0.160 | 0.172 | 0.246 (p99) | 2000 | 0.160 | h06 |
| medium | manifold | default | 15.5 | 13.0 | 14.7 | 17.0 (max) | 184 | 13.4, 12.5 | h06 |
| medium | meshlib | default | 3.21 | 1.35 | 1.60 | 1.93 (p99) | 1737 | 1.38, 1.33 | h06 |
| medium | trueform | default | 0.772 | 0.186 | 0.304 | 0.319 (p99) | 4000 | 0.191, 0.177 | h06 |
| huge | crater cpu-only | plain | 5.29 | 3.19 | 5.36 | 6.70 (max) | 400 | 3.19 | h11 |
| huge | manifold | default | 160 | 147 | 172 | 215 (max) | 25 | 143, 149 | h11 |
| huge | meshlib | default | 23.1 | 14.8 | 18.3 | 22.2 (max) | 239 | 14.2, 15.5 | h11 |
| huge | trueform | default | 3.38 | 2.57 | 3.31 | 3.73 (p99) | 800 | 2.62, 2.55 | h11 |
| giant | crater cpu-only | plain | 27.5 | 23.3 | 27.0 | 30.4 (max) | 106 | 23.3 | h21 |
| giant | manifold | default | 809 | 828 | 904 | 904 (max) | 10 | 828, 829 | h21 |
| giant | meshlib | default | 115 | 92.5 | 110 | 114 (max) | 54 | 92.9, 92.5 | h21 |
| giant | trueform | default | 10.3 | 4.02 | 6.90 | 9.01 (p99) | 800 | 4.06, 3.98 | h21 |

Outputs (computed after the clock, used for agreement):

| size | library | variant | vertices | triangles | area | signed volume / xy area | coord sum | bytes |
|---|---|---|---|---|---|---|---|---|
| small | crater | plain | 482 | 960 | 12.465693929488832 | 4.121941661363022 | -1.6642285268986257e-05 | - |
| small | manifold | default | 486 | 968 | 12.484987516732556 | 4.138953072528677 | 1.328439060851261e-13 | - |
| small | meshlib | default | 482 | 960 | 12.465693703833216 | 4.121941549375066 | 3.692129896926133e-06 | - |
| small | trueform | default | 482 | 960 | 12.465693843163288 | 4.121941618883668 | 4.223065635855505e-06 | - |
| medium | crater | plain | 15202 | 30400 | 12.56307378471598 | 4.186592590090985 | -0.000147899720396083 | - |
| medium | manifold | default | 15378 | 30752 | 12.563794808813551 | 4.187209440020587 | 1.1018075340984979e-11 | - |
| medium | meshlib | default | 15202 | 30400 | 12.56307372950806 | 4.186592562492148 | 0.0002759700100654072 | - |
| medium | trueform | default | 15202 | 30400 | 12.563073780002819 | 4.186592587736731 | -0.00027991783721859065 | - |
| huge | crater | plain | 261634 | 523264 | 12.566153771993687 | 4.188645643576361 | -0.002500130484563101 | - |
| huge | manifold | default | 262146 | 524288 | 12.566219505647167 | 4.18869746363763 | 2.3341173438495844e-10 | - |
| huge | meshlib | default | 261634 | 523264 | 12.566153766315148 | 4.188645640736752 | 0.004704878146455371 | - |
| huge | trueform | default | 261634 | 523264 | 12.566153767538026 | 4.188645641343544 | -0.002883469601528077 | - |
| giant | crater | plain | 1325954 | 2651904 | 12.566327799160861 | 4.188761657794965 | -0.011888723055562878 | - |
| giant | manifold | default | 1327106 | 2654208 | 12.56634076547983 | 4.188771885332239 | 2.6407906972281125e-09 | - |
| giant | meshlib | default | 1325954 | 2651904 | 12.566327762644027 | 4.188761639515019 | 0.02519411340563238 | - |
| giant | trueform | default | 1325954 | 2651904 | 12.566327763964466 | 4.188761640188373 | -0.013403031463553816 | - |

Contract differences: Crater `plain` = no normals/UVs (competitors return positions + triangles only). UV spheres agree on vertices/triangles/area/volume to 1e-7 relative; Manifold's geodesic sphere has a slightly larger area/volume (better approximation).

Agreement: AGREE (UV spheres). Crater, Trueform and MeshLib produce the same vertex/triangle counts with area and volume equal to 1e-8 relative; Manifold's geodesic sphere has +0.1-1.2 % triangles (labelled) and its area/volume are closer to the true sphere. Giant (h21/h22) agrees the same way.

Behind: huge 0.80x, giant 0.17x. Hypothesis: Trueform's `make_sphere_mesh` fills the position and index buffers with a parallel loop and returns them as-is; Crater evaluates sin/cos per vertex and builds a validated `Mesh` on one thread, so it wins at Small/Medium (no TBB dispatch cost) and falls behind once the buffers are large (Huge 0.8x; Giant 0.17x, where the Giant hold ran at a 94-99 % CPU gate and the single-threaded build is the more exposed one).

Not measured: nothing (all four sizes). Giant ran in h21 (re-run after h19 lost its results to a full disk) at a 94-99 % CPU gate: Giant numbers are indicative; Crater and competitors ran in the same hold under the same load.

### Construction: cylinder (`make-cylinder`)

Crater: `generators::cylinder(CylinderOptions)` (crates/crater/src/generators.rs:137), one height segment, fan caps, segments 240 / 7,600 / 130,816 / 662,976 (4s triangles). Lanes: **cpu-only** (no GPU path in Crater; FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"; gpu-cpu / gpu-only: n/a).

Competitors:

- Trueform: `tf::make_cylinder_mesh(r, h, segments)`
- MeshLib: `makeCylinder(r, h, segments)`
- Manifold: `Manifold::Cylinder(h, r, r, segments)` + `GetMeshGL64` (4s-4 triangles: caps without centre vertex)

**Site table** (median ms)

| size | Crater cpu-only (plain) | trueform (default) | meshlib (default) | manifold (default) | fastest competitor | lead |
|---|---|---|---|---|---|---|
| small | 0.0059 | 0.0045 | 0.217 | 0.387 | trueform 0.0045 | 0.76x |
| medium | 0.180 | 0.038 | 3.32 | 13.0 | trueform 0.038 | 0.21x |
| huge | 3.17 | 0.247 | 52.3 | 230 | trueform 0.247 | 0.08x |
| giant | 27.1 | 2.74 | 356 | 1758 | trueform 2.74 | 0.10x |

Full table (ms; tail = p99 with >= 500 samples, else max):

| size | library | variant | one-hit | median | p95 | tail | n | round medians | hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater cpu-only | attrs | 0.064 | 0.0080 | 0.012 | 0.013 (p99) | 2000 | 0.0080 | h03 |
| small | crater cpu-only | plain | 0.056 | 0.0059 | 0.0095 | 0.0099 (p99) | 2000 | 0.0059 | h03 |
| small | manifold | default | 1.30 | 0.387 | 0.558 | 0.648 (p99) | 4000 | 0.385, 0.390 | h03 |
| small | meshlib | default | 0.743 | 0.217 | 0.231 | 0.249 (p99) | 4000 | 0.214, 0.219 | h03 |
| small | trueform | default | 0.434 | 0.0045 | 0.0063 | 0.0072 (p99) | 4000 | 0.0046, 0.0045 | h03 |
| medium | crater cpu-only | attrs | 0.458 | 0.242 | 0.293 | 0.365 (p99) | 2000 | 0.242 | h06 |
| medium | crater cpu-only | plain | 0.346 | 0.180 | 0.192 | 0.256 (p99) | 2000 | 0.180 | h06 |
| medium | manifold | default | 15.9 | 13.0 | 15.3 | 17.2 (max) | 183 | 13.7, 12.6 | h06 |
| medium | meshlib | default | 4.25 | 3.32 | 3.63 | 3.98 (p99) | 715 | 3.32, 3.33 | h06 |
| medium | trueform | default | 0.765 | 0.038 | 0.047 | 0.064 (p99) | 4000 | 0.035, 0.040 | h06 |
| huge | crater cpu-only | attrs | 6.22 | 4.30 | 4.50 | 6.58 (max) | 400 | 4.30 | h11 |
| huge | crater cpu-only | plain | 4.40 | 3.17 | 4.67 | 6.50 (max) | 400 | 3.17 | h11 |
| huge | manifold | default | 222 | 230 | 291 | 291 (max) | 17 | 211, 239 | h11 |
| huge | meshlib | default | 56.5 | 52.3 | 58.3 | 59.8 (max) | 69 | 52.7, 51.8 | h11 |
| huge | trueform | default | 1.54 | 0.247 | 0.309 | 0.354 (p99) | 800 | 0.235, 0.266 | h11 |
| giant | crater cpu-only | attrs | 52.0 | 37.3 | 39.9 | 41.6 (max) | 68 | 37.3 | h21 |
| giant | crater cpu-only | plain | 38.3 | 27.1 | 30.9 | 36.8 (max) | 92 | 27.1 | h21 |
| giant | manifold | default | 1820 | 1758 | 1857 | 1857 (max) | 10 | 1814, 1718 | h21 |
| giant | meshlib | default | 393 | 356 | 380 | 380 (max) | 15 | 373, 348 | h21 |
| giant | trueform | default | 6.84 | 2.74 | 6.24 | 9.56 (p99) | 800 | 2.80, 2.66 | h21 |

Outputs (computed after the clock, used for agreement):

| size | library | variant | vertices | triangles | area | signed volume / xy area | coord sum | bytes |
|---|---|---|---|---|---|---|---|---|
| small | crater | attrs | 482 | 960 | 18.848479357576903 | 6.282467601485139 | 1.2308359146118164e-05 | - |
| small | crater | plain | 482 | 960 | 18.848479357576903 | 6.282467601485139 | 1.2308359146118164e-05 | - |
| small | manifold | default | 480 | 956 | 18.84847934238008 | 6.282467593889511 | 479.99999999999966 | - |
| small | meshlib | default | 482 | 960 | 18.84847935495744 | 6.282467600175455 | 482.0000137425959 | - |
| small | trueform | default | 482 | 960 | 18.8484793612295 | 6.282467603311229 | 1.3347715125178183e-05 | - |
| medium | crater | attrs | 15202 | 30400 | 18.849554851448627 | 6.283184590653589 | 0.0004159127140610508 | - |
| medium | crater | plain | 15202 | 30400 | 18.849554851448627 | 6.283184590653589 | 0.0004159127140610508 | - |
| medium | manifold | default | 15200 | 30396 | 18.84955484791516 | 6.283184591428973 | 15199.999999999905 | - |
| medium | meshlib | default | 15202 | 30400 | 18.849554851852382 | 6.283184590830042 | 15202.000440003585 | - |
| medium | trueform | default | 15202 | 30400 | 18.849554848704663 | 6.283184589295141 | 0.00041687081238706014 | - |
| huge | crater | attrs | 261634 | 523264 | 18.84955746642287 | 6.283185306741843 | 0.007264808635227382 | - |
| huge | crater | plain | 261634 | 523264 | 18.84955746642287 | 6.283185306741843 | 0.007264808635227382 | - |
| huge | manifold | default | 261632 | 523260 | 18.849555917881112 | 6.283185304772578 | 261632.00000000643 | - |
| huge | meshlib | default | 261634 | 523264 | 18.84955746757015 | 6.283185306506388 | 261634.00149481324 | - |
| huge | trueform | default | 261634 | 523264 | 18.84955746937238 | 6.28318530642226 | 0.007250307029607939 | - |
| giant | crater | attrs | 1325954 | 2651904 | 18.849595511017036 | 6.283185308224087 | 0.03688406667151867 | - |
| giant | crater | plain | 1325954 | 2651904 | 18.849595511017036 | 6.283185308224087 | 0.03688406667151867 | - |
| giant | manifold | default | 1325952 | 2651900 | 18.849555921581032 | 6.283185307167165 | 1325951.999999984 | - |
| giant | meshlib | default | 1325954 | 2651904 | 18.849595489136604 | 6.283185308165902 | 1325954.005232559 | - |
| giant | trueform | default | 1325954 | 2651904 | 18.849595426675574 | 6.283185308294538 | 0.03683604674824892 | - |

Contract differences: Same radius 1 / height 2. Crater and Trueform centre the cylinder on the origin; MeshLib and Manifold place it on z in [0, h] (coord sums differ, area/volume agree to 1e-9 relative).

Agreement: AGREE. Same counts (Manifold 4 fewer triangles, no cap centre vertex), area and volume equal to 1e-7 relative; MeshLib/Manifold place the base at z = 0 (coordinate sum differs), Crater/Trueform centre it. Giant (h21/h22) agrees the same way.

Behind: small 0.76x, medium 0.21x, huge 0.08x, giant 0.10x. Hypothesis: Trueform writes the vertex/face arrays with a parallel fill and no per-generator validation; Crater's generator validates options, checks counts and builds through its general `Mesh` constructor (adjacency-free validation pass), single-threaded.

Not measured: nothing (all four sizes). Giant ran in h21 (re-run after h19 lost its results to a full disk) at a 94-99 % CPU gate: Giant numbers are indicative; Crater and competitors ran in the same hold under the same load.

### Construction: torus (`make-torus`)

Crater: `generators::torus(TorusOptions)` (crates/crater/src/generators.rs:424), major x minor (32,15) / (160,95) / (512,511) / (1152,1151). Lanes: **cpu-only** (no GPU path in Crater; FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"; gpu-cpu / gpu-only: n/a).

Competitors:

- MeshLib: `makeTorus(1, 0.25, major, minor)`
- Manifold: `Manifold::Revolve(circle polygon r 0.25 at x 1, major)` + `GetMeshGL64` (composition; Manifold has no torus primitive)
- Trueform: has no such operation (include/trueform/geometry: box, sphere, cylinder, plane, tube only; raw/nosuch/make-torus-trueform.json)

**Site table** (median ms)

| size | Crater cpu-only (plain) | meshlib (default) | manifold (default) | fastest competitor | lead |
|---|---|---|---|---|---|
| small | 0.0060 | 0.130 | 0.318 | meshlib 0.130 | 21.62x |
| medium | 0.184 | 1.37 | 11.1 | meshlib 1.37 | 7.42x |
| huge | 3.33 | 14.3 | 120 | meshlib 14.3 | 4.29x |
| giant | 25.1 | 94.1 | 726 | meshlib 94.1 | 3.74x |

Full table (ms; tail = p99 with >= 500 samples, else max):

| size | library | variant | one-hit | median | p95 | tail | n | round medians | hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater cpu-only | attrs | 0.048 | 0.0072 | 0.0072 | 0.0084 (p99) | 2000 | 0.0072 | h03 |
| small | crater cpu-only | plain | 0.061 | 0.0060 | 0.0060 | 0.0086 (p99) | 2000 | 0.0060 | h03 |
| small | manifold | default | 0.913 | 0.318 | 0.398 | 0.476 (p99) | 4000 | 0.324, 0.315 | h03 |
| small | meshlib | default | 0.591 | 0.130 | 0.144 | 0.164 (p99) | 4000 | 0.129, 0.130 | h03 |
| medium | crater cpu-only | attrs | 0.405 | 0.221 | 0.299 | 0.345 (p99) | 2000 | 0.221 | h06 |
| medium | crater cpu-only | plain | 0.323 | 0.184 | 0.194 | 0.251 (p99) | 2000 | 0.184 | h06 |
| medium | manifold | default | 12.7 | 11.1 | 13.4 | 20.3 (max) | 211 | 11.8, 10.5 | h06 |
| medium | meshlib | default | 2.85 | 1.37 | 1.63 | 2.17 (p99) | 1715 | 1.39, 1.34 | h06 |
| huge | crater cpu-only | attrs | 5.96 | 3.91 | 5.78 | 7.05 (max) | 400 | 3.91 | h11 |
| huge | crater cpu-only | plain | 4.46 | 3.33 | 5.04 | 6.14 (max) | 400 | 3.33 | h11 |
| huge | manifold | default | 128 | 120 | 144 | 161 (max) | 30 | 117, 131 | h11 |
| huge | meshlib | default | 19.7 | 14.3 | 16.3 | 18.3 (max) | 250 | 14.3, 14.3 | h11 |
| giant | crater cpu-only | attrs | 40.6 | 32.2 | 40.9 | 48.5 (max) | 76 | 32.2 | h21 |
| giant | crater cpu-only | plain | 33.9 | 25.1 | 27.0 | 34.9 (max) | 100 | 25.1 | h21 |
| giant | manifold | default | 806 | 726 | 812 | 812 (max) | 10 | 738, 726 | h21 |
| giant | meshlib | default | 149 | 94.1 | 107 | 109 (max) | 53 | 93.1, 95.0 | h21 |

Outputs (computed after the clock, used for agreement):

| size | library | variant | vertices | triangles | area | signed volume / xy area | coord sum | bytes |
|---|---|---|---|---|---|---|---|---|
| small | crater | attrs | 480 | 960 | 9.758339795474717 | 1.1902557991693627 | 2.2649765796245447e-06 | - |
| small | crater | plain | 480 | 960 | 9.758339795474717 | 1.1902557991693627 | 2.2649765796245447e-06 | - |
| small | manifold | default | 480 | 960 | 9.758339505419567 | 1.1902557401012557 | -1.3009038291045272e-13 | - |
| small | meshlib | default | 480 | 960 | 9.758339679322862 | 1.190255785142771 | 4.559755423905187e-06 | - |
| medium | crater | attrs | 15200 | 30400 | 9.866220549561111 | 1.232484468888003 | 0.00034310669047954434 | - |
| medium | crater | plain | 15200 | 30400 | 9.866220549561111 | 1.232484468888003 | 0.00034310669047954434 | - |
| medium | manifold | default | 15200 | 30400 | 9.86622060559787 | 1.2324844779171447 | 2.51758613956099e-11 | - |
| medium | meshlib | default | 15200 | 30400 | 9.866220650268017 | 1.2324844919071505 | 0.0004145503056394162 | - |
| huge | crater | attrs | 261632 | 523264 | 9.869387429549777 | 1.2336385063973152 | 0.006999103308771737 | - |
| huge | crater | plain | 261632 | 523264 | 9.869387429549777 | 1.2336385063973152 | 0.006999103308771737 | - |
| huge | manifold | default | 261632 | 523264 | 9.869387402151522 | 1.2336384990371732 | -2.4777499496586586e-10 | - |
| huge | meshlib | default | 261632 | 523264 | 9.869387379808595 | 1.2336384952978894 | 0.007322580566722081 | - |
| giant | crater | attrs | 1325952 | 2651904 | 9.869561582016306 | 1.2336883120811348 | 0.03440236410824582 | - |
| giant | crater | plain | 1325952 | 2651904 | 9.869561582016306 | 1.2336883120811348 | 0.03440236410824582 | - |
| giant | manifold | default | 1325952 | 2651904 | 9.86956156341422 | 1.2336883062613249 | 4.8109387029704465e-09 | - |
| giant | meshlib | default | 1325952 | 2651904 | 9.869561661080791 | 1.2336883248001294 | 0.03875706274068591 | - |

Contract differences: Same vertex and triangle counts, area and volume agree to 1e-8 relative.

Agreement: AGREE. Same counts, area and volume equal to 1e-7 relative across Crater, MeshLib and Manifold (Revolve). Giant (h21/h22) agrees the same way.

Behind: none.

Not measured: nothing (all four sizes). Giant ran in h21 (re-run after h19 lost its results to a full disk) at a 94-99 % CPU gate: Giant numbers are indicative; Crater and competitors ran in the same hold under the same load.

### Construction: subdivided plane (`make-plane`)

Crater: `generators::plane(PlaneOptions)` (crates/crater/src/generators.rs:266), 2 x 2 square, grid (32,15) / (160,95) / (512,511) / (1152,1151) cells. Lanes: **cpu-only** (no GPU path in Crater; FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"; gpu-cpu / gpu-only: n/a).

Competitors:

- Trueform: `tf::make_plane_mesh(w, h, nx, ny)`
- MeshLib: has no such operation (`makePlane()` is a fixed two-triangle quad, no resolution; raw/nosuch/make-plane-meshlib.json)
- Manifold: has no such operation (closed solids only; raw/nosuch/make-plane-manifold.json)

**Site table** (median ms)

| size | Crater cpu-only (plain) | trueform (default) | fastest competitor | lead |
|---|---|---|---|---|
| small | 0.0025 | 0.0010 | trueform 0.0010 | 0.40x |
| medium | 0.073 | 0.028 | trueform 0.028 | 0.38x |
| huge | 1.70 | 0.485 | trueform 0.485 | 0.28x |
| giant | 13.1 | 1.62 | trueform 1.62 | 0.12x |

Full table (ms; tail = p99 with >= 500 samples, else max):

| size | library | variant | one-hit | median | p95 | tail | n | round medians | hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater cpu-only | attrs | 0.042 | 0.0037 | 0.0068 | 0.0075 (p99) | 2000 | 0.0037 | h03 |
| small | crater cpu-only | plain | 0.026 | 0.0025 | 0.0038 | 0.0045 (p99) | 2000 | 0.0025 | h03 |
| small | trueform | default | 0.060 | 0.0010 | 0.0011 | 0.0011 (p99) | 4000 | 0.0009, 0.0010 | h03 |
| medium | crater cpu-only | attrs | 0.300 | 0.107 | 0.120 | 0.145 (p99) | 2000 | 0.107 | h06 |
| medium | crater cpu-only | plain | 0.199 | 0.073 | 0.100 | 0.118 (p99) | 2000 | 0.073 | h06 |
| medium | trueform | default | 0.479 | 0.028 | 0.029 | 0.042 (p99) | 4000 | 0.028, 0.028 | h06 |
| huge | crater cpu-only | attrs | 6.90 | 2.01 | 3.17 | 6.23 (max) | 400 | 2.01 | h11 |
| huge | crater cpu-only | plain | 2.82 | 1.70 | 3.74 | 5.77 (max) | 400 | 1.70 | h11 |
| huge | trueform | default | 1.68 | 0.485 | 0.788 | 0.960 (p99) | 800 | 0.484, 0.489 | h11 |
| giant | crater cpu-only | attrs | 31.7 | 18.4 | 24.7 | 32.5 (max) | 135 | 18.4 | h21 |
| giant | crater cpu-only | plain | 20.8 | 13.1 | 16.5 | 26.6 (max) | 189 | 13.1 | h21 |
| giant | trueform | default | 5.10 | 1.62 | 3.56 | 6.09 (p99) | 800 | 1.60, 1.63 | h21 |

Outputs (computed after the clock, used for agreement):

| size | library | variant | vertices | triangles | area | signed volume / xy area | coord sum | bytes |
|---|---|---|---|---|---|---|---|---|
| small | crater | attrs | 528 | 960 | 4 | 0 | 7.867813110351562e-06 | - |
| small | crater | plain | 528 | 960 | 4 | 0 | 7.867813110351562e-06 | - |
| small | trueform | default | 528 | 960 | 4 | 0 | 2.5570392608642578e-05 | - |
| medium | crater | attrs | 15456 | 30400 | 4 | 0 | 2.8789043426513672e-05 | - |
| medium | crater | plain | 15456 | 30400 | 4 | 0 | 2.8789043426513672e-05 | - |
| medium | trueform | default | 15456 | 30400 | 4 | 0 | 0.0008947253227233887 | - |
| huge | crater | attrs | 262656 | 523264 | 4 | 0 | -0.0002446174621582031 | - |
| huge | crater | plain | 262656 | 523264 | 4 | 0 | -0.0002446174621582031 | - |
| huge | trueform | default | 262656 | 523264 | 4 | 0 | -0.001956939697265625 | - |
| giant | crater | attrs | 1328256 | 2651904 | 4 | 0 | 6.872415542602539e-05 | - |
| giant | crater | plain | 1328256 | 2651904 | 4 | 0 | 6.872415542602539e-05 | - |
| giant | trueform | default | 1328256 | 2651904 | 4 | 0 | 0.05345785617828369 | - |

Contract differences: Same grid, same counts and area.

Agreement: AGREE. Same grid (counts), area 4, zero volume. Giant (h21/h22) agrees the same way.

Behind: small 0.40x, medium 0.38x, huge 0.28x, giant 0.12x. Hypothesis: Trueform fills the grid arrays with a parallel loop and returns a bare buffer; Crater builds a validated `Mesh` single-threaded (2.6x at medium; the gap is a few hundredths of a ms at Small/Medium).

Not measured: nothing (all four sizes). Giant ran in h21 (re-run after h19 lost its results to a full disk) at a 94-99 % CPU gate: Giant numbers are indicative; Crater and competitors ran in the same hold under the same load.

### Construction: cone (`make-cone`)

Crater: `generators::cone(ConeOptions)` (crates/crater/src/generators.rs:197), segments 480 / 15,200 / 261,632 / 1,325,952. Lanes: **cpu-only** (no GPU path in Crater; FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"; gpu-cpu / gpu-only: n/a).

Competitors:

- MeshLib: `makeCone(r, h, segments)`
- Manifold: `Manifold::Cylinder(h, r, 0, segments)` + `GetMeshGL64` (2s-2 triangles)
- Trueform: has no such operation (raw/nosuch/make-cone-trueform.json)

**Site table** (median ms)

| size | Crater cpu-only (plain) | meshlib (default) | manifold (default) | fastest competitor | lead |
|---|---|---|---|---|---|
| small | 0.0058 | 0.472 | 0.474 | meshlib 0.472 | 81.45x |
| medium | 0.180 | 5.62 | 16.1 | meshlib 5.62 | 31.21x |
| huge | 3.36 | 99.5 | 456 | meshlib 99.5 | 29.60x |
| giant | 43.1 | 641 | 13257 | meshlib 641 | 14.88x |

Full table (ms; tail = p99 with >= 500 samples, else max):

| size | library | variant | one-hit | median | p95 | tail | n | round medians | hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater cpu-only | attrs | 0.043 | 0.0079 | 0.0097 | 0.012 (p99) | 2000 | 0.0079 | h03 |
| small | crater cpu-only | plain | 0.041 | 0.0058 | 0.0059 | 0.0059 (p99) | 2000 | 0.0058 | h03 |
| small | manifold | default | 1.12 | 0.474 | 0.634 | 0.721 (p99) | 4000 | 0.470, 0.477 | h03 |
| small | meshlib | default | 0.955 | 0.472 | 0.499 | 0.547 (p99) | 4000 | 0.475, 0.464 | h03 |
| medium | crater cpu-only | attrs | 0.427 | 0.247 | 0.259 | 0.276 (p99) | 2000 | 0.247 | h06 |
| medium | crater cpu-only | plain | 0.305 | 0.180 | 0.250 | 0.254 (p99) | 2000 | 0.180 | h06 |
| medium | manifold | default | 16.2 | 16.1 | 19.5 | 28.3 (max) | 145 | 15.6, 16.6 | h06 |
| medium | meshlib | default | 6.38 | 5.62 | 6.39 | 7.88 (max) | 420 | 5.71, 5.52 | h06 |
| huge | crater cpu-only | attrs | 6.27 | 4.39 | 6.45 | 7.59 (max) | 387 | 4.39 | h11 |
| huge | crater cpu-only | plain | 5.01 | 3.36 | 5.24 | 6.92 (max) | 400 | 3.36 | h11 |
| huge | manifold | default | 534 | 456 | 550 | 550 (max) | 10 | 518, 438 | h11 |
| huge | meshlib | default | 104 | 99.5 | 111 | 113 (max) | 37 | 98.6, 100 | h11 |
| giant | crater cpu-only | attrs | 194 | 176 | 311 | 311 (max) | 13 | 176 | h22 |
| giant | crater cpu-only | plain | 39.9 | 43.1 | 55.0 | 68.9 (max) | 60 | 43.1 | h22 |
| giant | manifold | default | 2577 | 13257 | 13536 | 13536 (max) | 5 | 13257 | h22 |
| giant | meshlib | default | 660 | 641 | 662 | 662 (max) | 5 | 641 | h22 |

Outputs (computed after the clock, used for agreement):

| size | library | variant | vertices | triangles | area | signed volume / xy area | coord sum | bytes |
|---|---|---|---|---|---|---|---|---|
| small | crater | attrs | 482 | 960 | 10.16623743030645 | 2.0943352934026103 | -479.9999875975773 | - |
| small | crater | plain | 482 | 960 | 10.16623743030645 | 2.0943352934026103 | -479.9999875975773 | - |
| small | manifold | default | 481 | 958 | 10.166237423315762 | 2.094335291415123 | 1.9999999999999791 | - |
| small | meshlib | default | 482 | 960 | 10.166237430897898 | 2.0943352935712154 | 2.0000134240835763 | - |
| medium | crater | attrs | 15202 | 30400 | 10.166407223604727 | 2.0943950425261693 | -15199.999576723698 | - |
| medium | crater | plain | 15202 | 30400 | 10.166407223604727 | 2.0943950425261693 | -15199.999576723698 | - |
| medium | manifold | default | 15201 | 30398 | 10.166407215136658 | 2.094395042747263 | 2.0000000000002687 | - |
| medium | meshlib | default | 15202 | 30400 | 10.166407225466637 | 2.094395043090133 | 2.000443805067789 | - |
| huge | crater | attrs | 261634 | 523264 | 10.16641015513785 | 2.094395102636537 | -261631.99272076727 | - |
| huge | crater | plain | 261634 | 523264 | 10.16641015513785 | 2.094395102636537 | -261631.99272076727 | - |
| huge | manifold | default | 261633 | 523262 | 10.16640738407201 | 2.0943951021919487 | 2.000000000050696 | - |
| huge | meshlib | default | 261634 | 523264 | 10.166410145650964 | 2.094395102555934 | 2.0014955039150664 | - |
| giant | crater | attrs | 1325954 | 2651904 | 10.166478206544195 | 2.094395102756745 | -1325951.9630871904 | - |
| giant | crater | plain | 1325954 | 2651904 | 10.166478206544195 | 2.094395102756745 | -1325951.9630871904 | - |
| giant | manifold | default | 1325953 | 2651902 | 10.16640738469363 | 2.0943951023592495 | 2.000000000371329 | - |
| giant | meshlib | default | 1325954 | 2651904 | 10.16647815640484 | 2.094395102744739 | 2.005229980752574 | - |

Contract differences: Same radius/height, area and volume agree to 1e-8 relative; MeshLib/Manifold place the base at z = 0, Crater centres the cone.

Agreement: AGREE. Same counts (Manifold 2 fewer triangles), area and volume equal to 1e-6 relative; Crater centres the cone (coordinate sum differs). Giant (h21/h22) agrees the same way.

Behind: none.

Not measured: Giant: MeshLib and Manifold round 1 only (Manifold's Cylinder(h, r, 0, 1,325,952) took 13.3 s per call; its round 2 was stopped by the hold budget, MeshLib round 2 skipped). h22 ran at a 90-92 % CPU gate.

### Triangulation: planar constrained Delaunay with holes (`cdt-polygon`)

The wave-17 CDT results measure the updated hole-ring construction and exact input-index tie rule on the same fixtures.

Crater: `triangulation::triangulate_planar_polygon_with_options` (crates/crater/src/triangulation.rs:274), f64 input, exact predicates (spade), limits raised for the workload. Lanes: **cpu-only** (no GPU path in Crater; FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"; gpu-cpu / gpu-only: n/a).

Competitors:

- Trueform: `tf::make_cdt(points<double,2>, edges)` (exact via int64 lattice conversion, parity interior)
- MeshLib: `PlanarTriangulation::triangulateContours(Contours2d)` (f64 contours in, f32 3D mesh out at z = 0)
- Manifold: `manifold::Triangulate(Polygons, -1, true)` (ear clipping, NOT constrained Delaunay; labelled)

**Site table** (median ms)

| size | Crater cpu-only (default) | trueform (default) | meshlib (default) | manifold (default) | fastest competitor | lead |
|---|---|---|---|---|---|---|
| small | 3.92 | 1.77 | 1.25 | 1.22 | manifold 1.22 | 0.31x |
| medium | 160 | 47.1 | 169 | 105 | trueform 47.1 | 0.29x |
| huge | 9840 | 976 | 2248 | 10760 | trueform 976 | 0.10x |

Full table (ms; tail = p99 with >= 500 samples, else max):

| size | library | variant | one-hit | median | p95 | tail | n | round medians | hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater cpu-only | default | 4.56 | 3.92 | 4.03 | 4.80 (max) | 306 | 3.92 | h03 |
| small | manifold | default | 1.55 | 1.22 | 1.47 | 1.71 (p99) | 1915 | 1.21, 1.22 | h03 |
| small | meshlib | default | 1.76 | 1.25 | 1.36 | 1.51 (p99) | 1901 | 1.26, 1.25 | h03 |
| small | trueform | default | 1.94 | 1.77 | 2.05 | 2.13 (p99) | 1363 | 1.77, 1.77 | h03 |
| medium | crater cpu-only | default | 167 | 160 | 177 | 177 (max) | 8 | 160 | h06 |
| medium | manifold | default | 117 | 105 | 114 | 117 (max) | 24 | 107, 103 | h06 |
| medium | meshlib | default | 170 | 169 | 175 | 175 (max) | 16 | 167, 169 | h06 |
| medium | trueform | default | 45.9 | 47.1 | 54.1 | 60.2 (max) | 51 | 46.4, 48.4 | h06 |
| huge | crater cpu-only | default | 10099 | 9840 | 9941 | 9941 (max) | 5 | 9840 | h12 |
| huge | manifold | default | 10439 | 10760 | 11962 | 11962 (max) | 5 | 10760 | h12 |
| huge | meshlib | default | 2327 | 2248 | 2329 | 2329 (max) | 10 | 2306, 2239 | h12 |
| huge | trueform | default | 1111 | 976 | 1169 | 1169 (max) | 10 | 976, 1040 | h12 |

Outputs (computed after the clock, used for agreement):

| size | library | variant | vertices | triangles | area | signed volume / xy area | coord sum | bytes |
|---|---|---|---|---|---|---|---|---|
| small | crater | default | 1000 | 1030 | 2.58911357036724 | - | - | - |
| small | manifold | default | 1000 | 1030 | 2.5891135703672448 | - | - | - |
| small | meshlib | default | 1000 | 1030 | 2.5891135270860257 | 0 | 5.073908369013225e-07 | - |
| small | trueform | default | 1000 | 1030 | -2.5891135703672474 | - | - | - |
| medium | crater | default | 30000 | 30126 | 2.588226431041194 | - | - | - |
| medium | manifold | default | 30000 | 30126 | 2.5882264310411376 | - | - | - |
| medium | meshlib | default | 30000 | 30126 | 2.58822641443502 | 0 | 1.4720829312864225e-05 | - |
| medium | trueform | default | 30000 | 30126 | -2.588226431041336 | - | - | - |
| huge | crater | default | 500000 | 500798 | 2.5882047518101166 | - | - | - |
| huge | manifold | default | 500000 | 500798 | 2.58820475181053 | - | - | - |
| huge | meshlib | default | 500000 | 500798 | 2.5882047676853586 | 0 | 1.553715264890343e-06 | - |
| huge | trueform | default | 500000 | 500798 | -2.5882047518106144 | - | - | - |

Contract differences: Fixture `poly-<size>.ph64`: noisy outer circle + k x k circular holes, 1k / 30k / 500k / 2.6M vertices (gen_fixtures.py, sha256 in fixtures/manifest.json). All four return the same vertex and triangle counts and the same area (Trueform's output is clockwise, negative signed area). Only Crater and Trueform are exact CDTs on f64 input; MeshLib rounds to f32 output, Manifold's ear clipping gives a valid but non-Delaunay triangulation.

Agreement: AGREE. All four produce the same vertex and triangle counts (1,000 / 1,030; 30,000 / 30,126; 500,000 / 500,798) and the same polygon area to 1e-12 relative (Trueform's triangles are clockwise: negative signed area; MeshLib f32 output: 1e-8). Delaunay-ness not compared triangle by triangle; Manifold is ear clipping (non-Delaunay, same counts by Euler).

Behind: small 0.31x, medium 0.29x, huge 0.10x. Hypothesis: Crater validates the whole input before triangulating (exact segment-pair intersection sweep, hole containment, coordinate checks), keeps per-triangle provenance and diagnostics, and runs serially on spade; the competitors triangulate without a full exact intersection validation and (Trueform, MeshLib) in parallel.

Not measured: Giant (offered by all four, gap): at Huge one call took 9.8 s in Crater (h12; 61x Medium for 17x the vertices) and 10.8 s in Manifold, so Giant (2.6M vertices, 5x Huge) is >= 50 s per call and the 9-call minimum is > 7 min per library. Huge itself: Manifold has round 1 only (5 samples; its round-2 run was stopped by PID after 21 s because h12 had exceeded the ~3 min hold budget: h12 held 299 s, the one hold of this group over budget).

### Triangulation: point-set Delaunay (`delaunay-points`)

Crater: `triangulation::triangulate_delaunay_points_with_options` (crates/crater/src/triangulation.rs:396), f64. Lanes: **cpu-only** (no GPU path in Crater; FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"; gpu-cpu / gpu-only: n/a).

Competitors:

- Trueform: `tf::make_cdt(points<double,2>)` (no constraints)
- MeshLib: `delaunayTriangulationXY(VertCoords)` (f32 points)
- Manifold: has no such operation (`Triangulate` is polygon ear clipping; raw/nosuch/delaunay-points-manifold.json)

**Site table** (median ms)

| size | Crater cpu-only (default) | trueform (default) | meshlib (default) | fastest competitor | lead |
|---|---|---|---|---|---|
| small | 0.250 | 0.773 | 0.462 | meshlib 0.462 | 1.85x |
| medium | 13.5 | 20.3 | 19.6 | meshlib 19.6 | 1.45x |
| huge | 452 | 534 | 512 | meshlib 512 | 1.13x |
| giant | 3492 | 4800 | 5429 | trueform 4800 | 1.37x |

Full table (ms; tail = p99 with >= 500 samples, else max):

| size | library | variant | one-hit | median | p95 | tail | n | round medians | hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater cpu-only | default | 0.504 | 0.250 | 0.269 | 0.314 (p99) | 2000 | 0.250 | h03 |
| small | meshlib | default | 0.908 | 0.462 | 0.521 | 0.563 (p99) | 4000 | 0.457, 0.465 | h03 |
| small | trueform | default | 0.950 | 0.773 | 0.886 | 0.971 (p99) | 3301 | 0.765, 0.780 | h03 |
| medium | crater cpu-only | default | 15.5 | 13.5 | 15.1 | 17.7 (max) | 87 | 13.5 | h06 |
| medium | meshlib | default | 21.9 | 19.6 | 23.7 | 25.0 (max) | 121 | 19.8, 19.5 | h06 |
| medium | trueform | default | 26.8 | 20.3 | 27.3 | 29.8 (max) | 115 | 19.9, 20.9 | h06 |
| huge | crater cpu-only | default | 390 | 452 | 459 | 459 (max) | 5 | 452 | h11 |
| huge | meshlib | default | 580 | 512 | 571 | 571 (max) | 10 | 512, 524 | h11 |
| huge | trueform | default | 643 | 534 | 714 | 714 (max) | 10 | 642, 488 | h11 |
| giant | crater cpu-only | default | 4639 | 3492 | 5304 | 5304 (max) | 5 | 3492 | h20 |
| giant | meshlib | default | 4465 | 5429 | 5534 | 5534 (max) | 5 | 5429 | h20 |
| giant | trueform | default | 11522 | 4800 | 10203 | 10203 (max) | 5 | 4800 | h20 |

Outputs (computed after the clock, used for agreement):

| size | library | variant | vertices | triangles | area | signed volume / xy area | coord sum | bytes |
|---|---|---|---|---|---|---|---|---|
| small | crater | default | 482 | 944 | 0.9623840649914689 | - | - | - |
| small | meshlib | default | 482 | 944 | 0.962384046341589 | 0 | 493.4570800379515 | - |
| small | trueform | default | 482 | 944 | -0.9623840649914686 | - | - | - |
| medium | crater | default | 15202 | 30377 | 0.9982354581515196 | - | - | - |
| medium | meshlib | default | 15202 | 30377 | 0.9982354533055244 | 0 | 15185.359572817219 | - |
| medium | trueform | default | 15202 | 30377 | -0.9982354581515135 | - | - | - |
| huge | crater | default | 261634 | 523233 | 0.9998736544005284 | - | - | - |
| huge | meshlib | default | 261634 | 523233 | 0.9998736509349261 | 0 | 261718.68720948108 | - |
| huge | trueform | default | 261634 | 523233 | -0.9998736544005509 | - | - | - |
| giant | crater | default | 1325954 | 2651874 | 0.9999783324014259 | - | - | - |
| giant | meshlib | default | 1325954 | 2651874 | 0.9999783497693617 | 0 | 1325964.8570618292 | - |
| giant | trueform | default | 1325954 | 2651874 | -0.9999783324015153 | - | - | - |

Contract differences: Fixture `pts-<size>.ph64`: uniform random points 482 / 15,202 / 261,634 / 1,325,954 (seeded). Same vertex/triangle counts and hull area in all three; MeshLib works on f32 coordinates.

Agreement: AGREE. Same counts (482 / 944, 15,202 / 30,377, 261,634 / 523,233, 1,325,954 / 2,651,874) and convex-hull area in all three (Trueform clockwise; MeshLib f32 to 4e-9 relative).

Behind: none.

Not measured: Giant is single-round and contaminated: h20 ran at a 100 % CPU gate (other agents' load), round 1 only (MeshLib round 2 hit the hold budget, Trueform round 2 skipped). A re-run (h24, again 100 % gate) slowed the competitors 1.4-1.9x and stopped Crater by the hold budget, so h24 is excluded and the Giant row is indicative only.

### f64 geometry: n-gon polygon soup triangulation (`ngon-soup`)

Crater: `geometry64::PolygonSoup64::triangulate` (crates/crater/src/geometry64.rs:761), constrained-Delaunay per face in the face plane, provenance per triangle; soup container built before the clock. Lanes: **cpu-only** (no GPU path in Crater; FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"; gpu-cpu / gpu-only: n/a).

Competitors:

- Trueform: `tf::triangulated(polygons<int,double,3,10>)` (ear cut + Lawson flips on an int32 lattice)
- MeshLib: has no such operation (f32 `VertCoords` only; nearest `MeshBuilder::fromFaceSoup` is f32; raw/nosuch/ngon-soup-meshlib.json)
- Manifold: has no such operation (MeshGL64 holds triangles only; `Triangulate` takes 2D polygons; raw/nosuch/ngon-soup-manifold.json)

**Site table** (median ms)

| size | Crater cpu-only (default) | trueform (default) | fastest competitor | lead |
|---|---|---|---|---|
| small | 1.13 | 0.200 | trueform 0.200 | 0.18x |
| medium | 35.4 | 0.640 | trueform 0.640 | 0.02x |
| huge | 620 | 10.5 | trueform 10.5 | 0.02x |

Full table (ms; tail = p99 with >= 500 samples, else max):

| size | library | variant | one-hit | median | p95 | tail | n | round medians | hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater cpu-only | default | 1.62 | 1.13 | 1.23 | 1.69 (p99) | 1051 | 1.13 | h03 |
| small | trueform | default | 0.774 | 0.200 | 0.251 | 0.280 (p99) | 4000 | 0.191, 0.209 | h03 |
| medium | crater cpu-only | default | 35.8 | 35.4 | 39.2 | 40.5 (max) | 34 | 35.4 | h06 |
| medium | trueform | default | 2.27 | 0.640 | 0.771 | 0.932 (p99) | 3659 | 0.644, 0.637 | h06 |
| huge | crater cpu-only | default | 627 | 620 | 663 | 663 (max) | 5 | 620 | h11 |
| huge | trueform | default | 12.2 | 10.5 | 12.6 | 17.9 (max) | 339 | 10.8, 10.0 | h11 |

Outputs (computed after the clock, used for agreement):

| size | library | variant | vertices | triangles | area | signed volume / xy area | coord sum | bytes |
|---|---|---|---|---|---|---|---|---|
| small | crater | default | 1200 | 960 | 158.7020181189682 | - | - | - |
| small | trueform | default | 1200 | 960 | 158.70201811896808 | 1031.5631177732905 | 70199.99999999994 | - |
| medium | crater | default | 38000 | 30400 | 5025.563907099567 | - | - | - |
| medium | trueform | default | 38000 | 30400 | 5025.56390709957 | 68073.90815530873 | 4632209.999999979 | - |
| huge | crater | default | 654080 | 523264 | 86503.18001019637 | - | - | - |
| huge | trueform | default | 654080 | 523264 | 86503.18001019637 | 1840993.6658176184 | 125283209.99999891 | - |

Contract differences: Fixture `ngon-<size>.ng64`: 10-corner planar star faces in axis planes, 120 / 3,800 / 65,408 / 331,488 faces (x8 triangles). Same triangle count and total area (agree to 1e-15 relative).

Agreement: AGREE. Crater and Trueform emit the same triangle count and total area (equal to 1e-15 relative).

Behind: small 0.18x, medium 0.02x, huge 0.02x. Hypothesis: Crater processes faces serially: each face gets a plane fit + planarity check, its own projected spade CDT with fresh allocations, and provenance records; Trueform ear-cuts all faces in parallel with a fixed-size template polygon. Gap 5.6x at Small, 55-59x at Medium/Huge.

Not measured: Giant (offered by Trueform, gap): twice skipped by the hold budget (h20 after delaunay-points, h22 after Manifold's 13 s make-cone calls); the first attempt's hold also ran at a 100 % CPU gate. No further hold was spent: from Huge (Crater 620 ms, Trueform 10.4 ms) the Giant result is expected to stay behind by a similar factor.

### Reconstruction from oriented points (`reconstruct`)

Crater: `pointcloud_reconstruction::reconstruct_oriented_point_cloud` (crates/crater/src/pointcloud_reconstruction.rs:425) with `PreparedOrientedPointCloud` (k-d tree before the clock: `prepared`) or inside the clock (`oneshot`); grid resolution 32 / 64 / 96 / 128. Lanes: **cpu-only** (no GPU path in Crater; FEATURE_OPERATION_INVENTORY GPU scope "No dedicated GPU API found"; gpu-cpu / gpu-only: n/a).

Competitors:

- MeshLib: `pointsToMeshFusion` (primary: voxel = Crater's largest grid step at that resolution, sigma = 1.5 voxel, minWeight 1; cloud AABB tree built before the clock) and `triangulatePointCloud` (`local`, interpolating, reported only)
- Trueform: has no such operation (raw/nosuch/reconstruct-trueform.json)
- Manifold: has no such operation (`LevelSet` needs a caller SDF; raw/nosuch/reconstruct-manifold.json)

**Site table** (median ms)

| size | Crater cpu-only (prepared) | meshlib (fusion) | fastest competitor | lead |
|---|---|---|---|---|
| small | 87.1 | 2.28 | meshlib 2.28 | 0.03x |
| medium | 3035 | 20.7 | meshlib 20.7 | 0.01x |
| huge | not measured | 583 | meshlib 583 | - |

Full table (ms; tail = p99 with >= 500 samples, else max):

| size | library | variant | one-hit | median | p95 | tail | n | round medians | hold |
|---|---|---|---|---|---|---|---|---|---|
| small | crater cpu-only | oneshot | 86.8 | 85.6 | 96.4 | 96.4 (max) | 14 | 85.6 | h03 |
| small | crater cpu-only | prepared | 87.2 | 87.1 | 92.6 | 92.6 (max) | 14 | 87.1 | h03 |
| small | meshlib | fusion | 5.23 | 2.28 | 2.64 | 3.05 (p99) | 1042 | 2.30, 2.23 | h03 |
| small | meshlib | local | 2.74 | 0.696 | 0.822 | 1.04 (p99) | 3389 | 0.691, 0.700 | h03 |
| medium | crater cpu-only | oneshot | 3001 | 2972 | 2995 | 2995 (max) | 5 | 2972 | h07 |
| medium | crater cpu-only | prepared | 3032 | 3035 | 3201 | 3201 (max) | 5 | 3035 | h07 |
| medium | meshlib | fusion | 25.8 | 20.7 | 25.5 | 32.1 (max) | 113 | 20.1, 22.6 | h07 |
| medium | meshlib | local | 17.2 | 12.1 | 13.8 | 21.3 (max) | 198 | 12.4, 11.9 | h07 |
| huge | meshlib | fusion | 557 | 583 | 632 | 632 (max) | 5 | 583 | h23 |
| huge | meshlib | local | 1080 | 1010 | 1179 | 1179 (max) | 5 | 1010 | h23 |

Outputs (computed after the clock, used for agreement):

| size | library | variant | vertices | triangles | area | signed volume / xy area | coord sum | bytes |
|---|---|---|---|---|---|---|---|---|
| small | crater | oneshot | 9906 | 19808 | 14.048263519309645 | 4.421588519902675 | -161.12966763441364 | - |
| small | crater | prepared | 9906 | 19808 | 14.048263519309645 | 4.421588519902675 | -161.12966763441364 | - |
| small | meshlib | fusion | 3168 | 6332 | 13.98967238394197 | 4.378181441237179 | -48.39304812811315 | - |
| small | meshlib | local | 482 | 960 | 13.600262170847678 | 4.115257829904525 | -1.6640516854251333 | - |
| medium | crater | oneshot | 47234 | 94464 | 14.15395923795039 | 4.235388983440758 | -873.1672213569473 | - |
| medium | crater | prepared | 47234 | 94464 | 14.15395923795039 | 4.235388983440758 | -873.1672213569473 | - |
| medium | meshlib | fusion | 15698 | 31392 | 14.391512285583973 | 4.258268891189571 | -244.0190953258425 | - |
| medium | meshlib | local | 15172 | 29892 | 13.973793361238428 | 4.214420995822826 | -49.94069488477808 | - |
| huge | meshlib | fusion | 36930 | 73856 | 14.188806701834134 | 4.236990103139594 | -513.8225057886448 | - |
| huge | meshlib | local | 258224 | 514186 | 13.996174895892317 | 4.219283489224549 | -851.590783994154 | - |

Contract differences: Input `<size>.pn32`: the fixture's vertices + area-weighted vertex normals. Both fusion and Crater are approximating (fitted implicit surface); MeshLib `local` interpolates the input points and leaves holes (452 boundary edges at medium). Crater's output is ~3x denser (six-tetrahedra extraction) at the same grid step.

Agreement: Fidelity, not identity (both approximating; fidelity.jsonl, Crater MeshQuery closest-point distances against the source deformed sphere). Small: Crater mean/max out->source 0.0220 / 0.0706, MeshLib fusion 0.0192 / 0.0523; Medium: Crater 0.00226 / 0.00959, fusion 0.00525 / 0.01454 (Crater 2.3x closer). Both closed (0 boundary, 0 non-manifold edges); volume vs source 4.2183 (Medium): Crater 4.2354, fusion 4.2583. MeshLib local interpolates the points (distance 0) but leaves holes (452 boundary edges at Medium). Huge: MeshLib only (fusion 73,856 triangles, volume 4.2370; Crater did not finish, see not measured), so no Huge comparison.

Behind: small 0.03x, medium 0.01x. Hypothesis: Crater evaluates a k-nearest-neighbour tangent-plane field in f64 at every grid sample, serially, then extracts with exact lattice decisions and full provenance; MeshLib fusion splats each point into nearby voxels only (sparse, parallel, f32). 30-150x behind at Small/Medium; Crater Huge did not finish 9 calls in 149 s (see not measured).

Not measured: Huge Crater (offered by MeshLib, gap): in h23 Crater `prepared` (res 96) did not complete the protocol minimum of 9 calls (one-hit + 3 warm + 5 samples) within 149 s and was stopped by the hold budget, i.e. >= ~16 s per call (CPU gate 100 % in that hold); MeshLib fusion (583 ms) and local (1,010 ms) are round 1 only. The first Huge attempt (h18) failed because the disk was full. Giant (offered by MeshLib, gap): res 128 is 2.4x the grid of res 96 with 5x the points, i.e. minutes per call; does not fit a hold. Crater `oneshot` measured at Small/Medium only (equal to `prepared` within noise there).

### Triangulation: planar Delaunay refinement (`refine-polygon`)

Crater: `triangulation::refine_planar_polygon_with_options` (crates/crater/src/triangulation.rs:770; min-angle target, Steiner insertion with exact predicates; the runner exposes it as `cr_w16g refine-polygon PH64 [min angle]`). Lanes: **cpu-only** (no GPU path; gpu-cpu / gpu-only: n/a).

Competitors:

- Trueform: offers it: `tf::cdt_refiner` (include/trueform/topology/cdt_refiner.hpp:48-81: incremental Ruppert-style refinement over the CDT, triangles judged by the quality measure q = (2/sqrt3) * 2A / max_edge^2, constraint splits at dyadic parameters, bails on crossing constraints).
- MeshLib: has no such operation (searched the 3.2.0.29 bindings for refine / Ruppert / Chew / quality: only `MRFeatureRefine` (feature-object fitting) and 3D mesh subdivision; `PlanarTriangulation` has no refinement option).
- Manifold: has no such operation (polygon.h: `Triangulate` / `TriangulateIdx` only).

Not measured (gap, not a no-such-operation): Trueform's refiner stops on a different criterion (area / max-edge^2 quality q, not a minimum angle) and inserts Steiner points under a different encroachment rule, so a like-for-like comparison needs a matched termination target (equal output vertex counts or an equivalent quality bound) that was not established within this wave's budget; interchange, construction, CDT, Delaunay, n-gon and reconstruction were prioritised per the brief. No timing hold was spent on it.

### f64 geometry: other entry points (status)

Crater's f64 module (`crates/crater/src/geometry64.rs`, FEATURE_OPERATION_INVENTORY row 43, cpu-only) has three user-facing operation families. Only the first is timed in this wave:

- n-gon polygon soup triangulation (`PolygonSoup64::triangulate`, geometry64.rs:761): measured (`ngon-soup` section above; Trueform `tf::triangulated` is the only competitor that offers it on f64 input).
- Reversible conditioning of an f64 triangle soup into the f32 `Mesh` frame and back (`TriangleSoup64::condition`, geometry64.rs:1394; `MeshFrame64::encode_position` / `decode_position`, `FramedMesh::decode_triangle_soup`): not measured. No matched competitor workload was defined in this wave (MeshLib and Trueform store f32 meshes and convert by plain casts, Manifold's `MeshGL64` keeps f64 throughout), so a timing would have no like-for-like counterpart; the competitor APIs were not searched exhaustively, so this is a gap, not a no-such-operation finding.
- Indexed / provenance curve networks (`CurveNetwork64`, geometry64.rs:1732): not measured (no matched competitor workload defined; same caveat).

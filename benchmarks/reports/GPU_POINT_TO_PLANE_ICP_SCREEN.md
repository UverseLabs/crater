# GPU point-to-plane ICP vs CPU and Trueform (2026-11-07)

`GpuPreparedMeshQuery::prepare_point_to_plane_icp(vertex_normals, source,
options)` (module `gpu_registration`, `gpu_registration.wgsl`) runs the
`register_points_point_to_plane_prepared` loop on the GPU with the CPU's
options, validation, preflight and errors. It shares the rigid GPU ICP's
structure ([GPU_RIGID_ICP_SCREEN.md](GPU_RIGID_ICP_SCREEN.md)): fused
single-workgroup iterations up to 2^15 samples, one readback of the result
at the end, and natively (since 2026-11-08, branch `gpu-w6/icp-fusion`) a
pipelined submission that stops encoding once the run converged (see
[Pipelined submission](#pipelined-submission-2026-11-08)); in browsers
every iteration is in one submission.

## Wave 16: CPU lane on the exact closest-triangle hierarchy (2026-11-17)

Branch `gpu-w16/cpu-distance-icp-slice` (base origin/dev 8e6a1a27). Only the
CPU lane changed; the GPU kernels and their host code are untouched.

### What changed (CPU lane only)

- **The exact closest-triangle hierarchy of the distance grid**
  (`exact_closest_tree.rs`, see GPU_DISTANCE_MAP_SCREEN.md, wave 16) now
  serves `PreparedRegistrationSurface`: 36 bytes of `f32` corners per
  triangle in hierarchy order, 64-byte nodes with oriented boxes, per-leaf
  lane boxes with an AVX2 pass, conservative bounds only. The projection
  and its (distance, lowest triangle) order are unchanged, so every
  correspondence is the one a scan of every triangle selects.
- **One parallel pass per iteration.** Each sample is transformed,
  projected (seeded by its previous iteration's triangle) and, for
  point-to-plane, given its target normal on the pool threads; the
  candidate filter and the solve then run in sample order as before. From
  128 samples (was 512), so Small's 482 samples are parallel too.
- **Cheaper ordering.** Candidates are sorted on (distance key, source
  index) pairs and gathered once, instead of sorting the full candidate
  records; point validation runs on the pool from 65,536 points.
- **Measured and dropped:** visiting the samples in Morton order in
  32-sample chunks (seeded by the chunk's previous sample) was 10-25%
  slower than the plain pass at Medium to Giant; a per-triangle plane
  prefilter did not reduce projections.

### Exactness

The wave 16 `w16-cpu-dev` hashes of the final transform and report match
across pool sizes 1, 2, 7 and 32 at every size. The archived ×1 CPU
development runs also retain paired base and head hashes at their timed
pool size.

| Size | point-to-plane, 50 it | point-to-plane, 3 it | rigid, 50 it | rigid, 3 it |
|---|---|---|---|---|
| Small | `24a84ec4b20e7915` | `3fbc80c777e5aaba` | `aba6ef3cc4efc116` | `cd62a172ae2470f6` |
| Medium | `818b4c77bd4101a0` | `02ae995d6a09f373` | `a06a6db1eabf7d1c` | `d917434f64294606` |
| Huge | `159fab1b0ebaa813` | `17f210812ab8ab86` | `1bc7558ab0c87182` | `b5ab1b1f9476bedc` |
| Giant | `dc868b8136dc05fe` | `4b562dece912f64f` | `828231490e111a22` | `ae31a08d854a0c21` |

A wave 17 replay compared the Small and Medium 3- and 50-iteration point-to-plane results at 1, 2, 7 and 32 threads. Every final hash agreed with baseline `8e6a1a27`. Paired wave 17 hashes (`results/2026-11-17-windows-w17-exact-distance/icp-slice-hashes.json`)

### Method

Every cell ran, inside one lock hold: MeshLib 3.2.0.29 native `ICP`
(`ml_w16`, the wave 14 resume `icp-native` port with the method and the
iteration cap as parameters; source points sampled exactly as before, mesh
target with its AABB tree prepared before the clock), the new screen
(50-iteration cap: cpu, gpu-cpu and gpu-only lanes twice in reversed order),
the new screen's cpu lane at a 3-iteration cap, MeshLib at a 3-iteration
cap, the base and new CPU lanes through `w16-cpu-dev` (x1; at x10 the base
screen's cpu lane), and MeshLib again. MeshLib stops point-to-plane after 3
iterations at either cap ("required mean square deviation reached");
point-to-point it runs 51 iterations at cap 50 and 4 at cap 3. Crater runs
19 (Small) and 11 point-to-plane iterations and the full 50 point-to-point
(its own termination rules), so **the 3-iteration rows are the like-for-like
comparison** and the 50-iteration rows compare different procedures. 16
pool threads; 10-s CPU load before the point-to-plane holds was 85-100%
and before rigid ICP 78-93%. The
dev-harness before/after columns are single short runs and noisy (an
interleaved A/B outside the holds, `abenv.sh`, put the new build 15-25%
ahead of the base on rigid Medium, 50 and 3 iterations). Trueform 0.9.17
(separate 2026-11-07 runs, fixed iteration counts equal to Crater's: 11/19
point-to-plane, 50 rigid) took 3.32 / 6.97 / 6.03 / 11.19 ms point-to-plane
and 5.43 / 16.05 / 18.92 / 34.73 ms rigid (Small to Giant x1).

### Point-to-plane, three lanes against MeshLib 3.2.0.29

"vs MeshLib" above 1x means Crater is faster; medians in ms.

| Case | MeshLib (cap 50 / cap 3) | cpu, 50 it: base -> new (dev harness; x10: screen) | cpu, 50 it (screen) vs MeshLib | cpu, 3 it: base -> new (dev harness) | cpu, 3 it (screen) vs MeshLib cap 3 | gpu-cpu vs MeshLib | gpu-only vs MeshLib |
|---|---|---|---|---|---|---|---|
| Small x1 | 0.456 / 0.502 ms | 10.6 -> 6.862 ms | 0.08x | 2.232 -> 1.318 ms | 0.49x | 0.22x | 0.22x |
| Medium x1 | 3.299 / 2.794 ms | 19.7 -> 14.7 ms | 0.26x | 6.258 -> 6.369 ms | 0.52x | 1.45x | 1.46x |
| Huge x1 | 5.375 / 6.378 ms | 37.5 -> 30.3 ms | 0.20x | 27.0 -> 12.0 ms | 0.56x | 1.86x | 1.88x |
| Giant x1 | 13.0 / 9.998 ms | 100.9 -> 23.4 ms | 0.46x | 29.3 -> 14.9 ms | 0.79x | 3.67x | 3.72x |
| Small x10 | 4.166 / 4.148 ms | 86.0 -> 45.2 ms | 0.09x | - | 0.39x | 1.70x | 1.73x |
| Medium x10 | 30.8 / 31.8 ms | 202.8 -> 118.3 ms | 0.26x | - | 0.56x | 4.61x | 4.65x |
| Huge x10 | 51.0 / 55.5 ms | 333.1 -> 187.9 ms | 0.27x | - | 0.56x | 5.65x | 5.68x |

- **cpu lane against the base:** 1.2-4.3x faster at 50 iterations (Giant
  100.9 -> 23.4 ms in the dev harness; 1.7-1.9x at x10), and 1.7-2.3x at 3
  iterations except Medium (level in this noisy run; 4.4 against 4.5 ms
  median in a quieter interleaved A/B).
- **Like for like (3 iterations):** MeshLib's native ICP stays ahead on the
  CPU, Crater at 0.39-0.79x (Giant 0.79x). Crater projects every sample
  exactly in `f64` and keeps provenance; MeshLib's projection is `f32`.
- **GPU lanes** lead MeshLib from Medium up: 1.45-3.72x at x1, 1.7-5.7x for
  ten registrations in one batch.

Full table (milliseconds; MeshLib / this uses the 50-iteration MeshLib run,
or the 3-iteration one for 3-iteration rows):

| Case | Engine | one-hit | median | p95 | p99 | n per round x rounds | MeshLib / this |
|---|---|---|---|---|---|---|---|
| Small x1 | MeshLib 3.2.0.29 | 0.791 | 0.456 | 0.661 | 1.221 | 300 x 2 | - |
| Small x1 | MeshLib 3.2.0.29, 3-iteration cap | 0.682 | 0.502 | 0.675 | 1.505 | 300 x 1 | - |
| Small x1 | Crater cpu-only, new | 6.637 | 5.790 | 11.6 | 16.5 | 99 x 2 | 0.08x |
| Small x1 | Crater gpu-cpu, new | 8.357 | 2.106 | 2.307 | 4.441 | 99 x 2 | 0.22x |
| Small x1 | Crater gpu-only, new | 2.076 | 2.079 | 2.210 | 4.041 | 99 x 2 | 0.22x |
| Small x1 | Crater cpu-only, new, 3-iteration cap | 1.601 | 1.028 | 1.760 | 2.164 | 99 x 2 | 0.49x |
| Small x1 | Crater cpu (dev harness), new | - | 6.862 | 9.035 | - | 20 x 1 | 0.07x |
| Small x1 | Crater cpu (dev harness), base 8e6a1a27 | - | 10.6 | 11.3 | - | 20 x 1 | 0.04x |
| Small x1 | Crater cpu (dev harness), new, 3-iteration cap | - | 1.318 | 1.687 | - | 60 x 1 | 0.38x |
| Small x1 | Crater cpu (dev harness), base 8e6a1a27, 3-iteration cap | - | 2.232 | 2.571 | - | 60 x 1 | 0.23x |
| Medium x1 | MeshLib 3.2.0.29 | 4.370 | 3.299 | 4.825 | 5.657 | 300 x 2 | - |
| Medium x1 | MeshLib 3.2.0.29, 3-iteration cap | 9.234 | 2.794 | 3.424 | 4.599 | 300 x 1 | - |
| Medium x1 | Crater cpu-only, new | 14.7 | 12.7 | 14.5 | 15.8 | 99 x 2 | 0.26x |
| Medium x1 | Crater gpu-cpu, new | 3.296 | 2.277 | 2.358 | 2.616 | 99 x 2 | 1.45x |
| Medium x1 | Crater gpu-only, new | 2.256 | 2.266 | 2.370 | 3.214 | 99 x 2 | 1.46x |
| Medium x1 | Crater cpu-only, new, 3-iteration cap | 6.373 | 5.331 | 6.672 | 8.838 | 99 x 2 | 0.52x |
| Medium x1 | Crater cpu (dev harness), new | - | 14.7 | 16.9 | - | 20 x 1 | 0.23x |
| Medium x1 | Crater cpu (dev harness), base 8e6a1a27 | - | 19.7 | 21.0 | - | 20 x 1 | 0.17x |
| Medium x1 | Crater cpu (dev harness), new, 3-iteration cap | - | 6.369 | 9.479 | - | 60 x 1 | 0.44x |
| Medium x1 | Crater cpu (dev harness), base 8e6a1a27, 3-iteration cap | - | 6.258 | 7.752 | - | 60 x 1 | 0.45x |
| Huge x1 | MeshLib 3.2.0.29 | 4.947 | 5.375 | 7.259 | 8.843 | 200 x 2 | - |
| Huge x1 | MeshLib 3.2.0.29, 3-iteration cap | 5.973 | 6.378 | 9.919 | 11.8 | 200 x 1 | - |
| Huge x1 | Crater cpu-only, new | 18.4 | 27.3 | 57.6 | 99.8 | 60 x 2 | 0.20x |
| Huge x1 | Crater gpu-cpu, new | 12.5 | 2.884 | 3.066 | 3.152 | 60 x 2 | 1.86x |
| Huge x1 | Crater gpu-only, new | 2.880 | 2.865 | 2.932 | 2.981 | 60 x 2 | 1.88x |
| Huge x1 | Crater cpu-only, new, 3-iteration cap | 10.5 | 11.3 | 19.6 | 30.1 | 60 x 2 | 0.56x |
| Huge x1 | Crater cpu (dev harness), new | - | 30.3 | 59.6 | - | 12 x 1 | 0.18x |
| Huge x1 | Crater cpu (dev harness), base 8e6a1a27 | - | 37.5 | 42.8 | - | 12 x 1 | 0.14x |
| Huge x1 | Crater cpu (dev harness), new, 3-iteration cap | - | 12.0 | 16.4 | - | 40 x 1 | 0.53x |
| Huge x1 | Crater cpu (dev harness), base 8e6a1a27, 3-iteration cap | - | 27.0 | 55.1 | - | 40 x 1 | 0.24x |
| Giant x1 | MeshLib 3.2.0.29 | 9.860 | 13.0 | 21.5 | 29.1 | 60 x 2 | - |
| Giant x1 | MeshLib 3.2.0.29, 3-iteration cap | 13.5 | 9.998 | 13.0 | 15.1 | 60 x 1 | - |
| Giant x1 | Crater cpu-only, new | 30.1 | 28.0 | 39.8 | 43.4 | 25 x 2 | 0.46x |
| Giant x1 | Crater gpu-cpu, new | 31.0 | 3.530 | 3.662 | 3.672 | 25 x 2 | 3.67x |
| Giant x1 | Crater gpu-only, new | 3.854 | 3.481 | 3.589 | 4.504 | 25 x 2 | 3.72x |
| Giant x1 | Crater cpu-only, new, 3-iteration cap | 12.9 | 12.6 | 15.3 | 15.6 | 25 x 2 | 0.79x |
| Giant x1 | Crater cpu (dev harness), new | - | 23.4 | 25.7 | - | 6 x 1 | 0.55x |
| Giant x1 | Crater cpu (dev harness), base 8e6a1a27 | - | 100.9 | 150.2 | - | 6 x 1 | 0.13x |
| Giant x1 | Crater cpu (dev harness), new, 3-iteration cap | - | 14.9 | 19.9 | - | 20 x 1 | 0.67x |
| Giant x1 | Crater cpu (dev harness), base 8e6a1a27, 3-iteration cap | - | 29.3 | 36.3 | - | 20 x 1 | 0.34x |
| Small x10 | MeshLib 3.2.0.29 | 3.498 | 4.166 | 6.852 | 9.568 | 60 x 2 | - |
| Small x10 | MeshLib 3.2.0.29, 3-iteration cap | 5.498 | 4.148 | 6.062 | 7.532 | 60 x 1 | - |
| Small x10 | Crater cpu-only, new | 48.1 | 45.2 | 56.4 | 64.2 | 20 x 2 | 0.09x |
| Small x10 | Crater cpu-only, base 8e6a1a27 | 101.8 | 86.0 | 99.8 | 99.8 | 10 x 2 | 0.05x |
| Small x10 | Crater gpu-cpu, batch, new | 3.596 | 2.452 | 2.611 | 2.999 | 20 x 2 | 1.70x |
| Small x10 | Crater gpu-only, batch, new | 2.424 | 2.413 | 2.548 | 2.593 | 20 x 2 | 1.73x |
| Small x10 | Crater cpu-only, new, 3-iteration cap | 12.0 | 10.6 | 13.7 | 14.1 | 20 x 2 | 0.39x |
| Medium x10 | MeshLib 3.2.0.29 | 31.4 | 30.8 | 40.5 | 72.7 | 60 x 2 | - |
| Medium x10 | MeshLib 3.2.0.29, 3-iteration cap | 39.5 | 31.8 | 41.1 | 50.3 | 60 x 1 | - |
| Medium x10 | Crater cpu-only, new | 99.6 | 118.3 | 148.8 | 171.9 | 20 x 2 | 0.26x |
| Medium x10 | Crater cpu-only, base 8e6a1a27 | 312.1 | 202.8 | 358.6 | 358.6 | 10 x 2 | 0.15x |
| Medium x10 | Crater gpu-cpu, batch, new | 56.2 | 6.684 | 6.744 | 7.129 | 20 x 2 | 4.61x |
| Medium x10 | Crater gpu-only, batch, new | 6.688 | 6.623 | 6.646 | 6.653 | 20 x 2 | 4.65x |
| Medium x10 | Crater cpu-only, new, 3-iteration cap | 41.5 | 57.0 | 115.4 | 147.0 | 20 x 2 | 0.56x |
| Huge x10 | MeshLib 3.2.0.29 | 52.2 | 51.0 | 61.7 | 66.4 | 20 x 2 | - |
| Huge x10 | MeshLib 3.2.0.29, 3-iteration cap | 65.9 | 55.5 | 74.6 | 95.0 | 20 x 1 | - |
| Huge x10 | Crater cpu-only, new | 190.1 | 187.9 | 227.7 | 227.7 | 10 x 2 | 0.27x |
| Huge x10 | Crater cpu-only, base 8e6a1a27 | 311.3 | 333.1 | 431.4 | 431.4 | 5 x 2 | 0.15x |
| Huge x10 | Crater gpu-cpu, batch, new | 158.5 | 9.026 | 9.209 | 9.209 | 10 x 2 | 5.65x |
| Huge x10 | Crater gpu-only, batch, new | 8.981 | 8.981 | 9.208 | 9.208 | 10 x 2 | 5.68x |
| Huge x10 | Crater cpu-only, new, 3-iteration cap | 75.4 | 99.0 | 200.3 | 200.3 | 10 x 2 | 0.56x |

Rigid point-to-surface ICP in the same holds: GPU_RIGID_ICP_SCREEN.md,
wave 16. Raw data:
results/2026-11-17-windows-w16-cpu-distance-icp-slice (`results/2026-11-17-windows-w16-cpu-distance-icp-slice/README.md`).

### Not done / next steps

- The CPU lane is still behind MeshLib point-to-plane at matched iterations.
  At Medium a 3-iteration registration costs about 20 ms on one thread and
  4-5 ms on 16 (quiet host): the per-iteration serial part (candidate
  filter, trim, weights, the 6x6 solve over 4,096 samples) bounds the
  speed-up. Next: a fixed-block ordered reduction for the solve (thread
  count independent, but a new rounding and new reference hashes), and the
  candidate filter on the pool.
- Re-measure on a quiet host; these holds ran at 92-100% CPU load.

## Per iteration

- **Closest points** with the closest triangle (BVH order), then
  `plane_normals`: each sample's target normal by the CPU's
  `PointToPlaneNormalPolicy`, from the query's live positions (refits apply)
  and the uploaded vertex normals, interpolated by the CPU's
  closest-triangle barycentric rule (Voronoi regions, nearest edge of
  zero-area facets); and the signed plane distance.
- **Geometric normals** come from an exact cross product: Dekker products
  on opaque intermediates (no `fma`, which D3D may not fuse), summed in
  double-f32, and an exact expansion decides when the sum is zero, so a
  zero-area facet (repeated or collinear vertices) has no normal, as on the
  CPU. Normalization scales by the largest component first.
- **Gate, exact trimmed selection and robust weights** on |signed plane
  distance|, as the rigid ICP.
- **Damped 6×6 normal equations** accumulated about the weighted source
  mean and mapped back exactly to the CPU's origin-centred matrix (its
  scale, damping and rank test); the solve runs in registers, equilibrated
  to a unit diagonal, with the CPU's trust region, twist update, fixed-pair
  RMS and convergence tests.
- **Final pass** (fused runs): one `final_fused` workgroup per registration
  (gate, selection, robust RMS).

## API

- `prepare_point_to_plane_icp(...)` → `run()` / `submit()` + `finish()`:
  the result on the host (**gpu-cpu**).
- `submit_resident()` → `wait()` is the completion fence with the pose in
  `state_buffer()` (rotation xyzw at byte 0, translation at 16, per
  registration block of 336 bytes) (**gpu-only**); `download()` emits the
  same result as `finish()`. When `submit()` or `submit_resident()`
  returns, the whole run is submitted (natively they return about one
  chunk before the run completes; see below).
- `options.solve` picks the versioned solve (`PointToPlaneSolve::V1WorldOrigin`, the default, or
  `V2CentredRows`; see [Versioned solve](#versioned-solve-rows-about-the-source-mean-2026-11-16-wave-15)).
- `prepare_point_to_plane_icp_batch(vertex_normals, sources, options)`:
  several registrations against one prepared mesh with shared options
  (`set_initial_transforms` per registration). Each registration's result
  is bit-identical to its own run. Every iteration's dispatches serve all
  registrations: the closest-point dispatch covers every query and the
  fused kernels run one workgroup per registration. Above 2^15 samples the
  runs fall back to one after another.

## Contract differences

- f32 closest points and transforms (the CPU certifies f64 closest points).
  The closest **triangle**, which fixes the sample's plane row, is the
  CPU's (smallest f64 squared distance, then lowest source triangle) among
  the GPU's choice and the triangles sharing a vertex with it
  (`gpu_registration_ties.wgsl`, 2026-11-07, branch `gpu-w3/shaderexact`):
  - f32 distances with rigorous error bounds decide wherever the intervals
    separate (the vertex-region tests are certified sign tests in the CPU's
    order: corner a, corner b, edge ab, corner c);
  - triangles certified to project the sample onto one shared vertex tie
    exactly in the CPU's f64 arithmetic too (each returns that vertex's
    unit weight), so the lowest source triangle among them is the CPU's
    choice without further work;
  - only the remaining near-ties replay the CPU's
    `closest_triangle_barycentric_f64` operation for operation in software
    binary64 (a one-site interpreter, so FXC compiles it once).

  Since 2026-11-08 (branch `gpu-w4/p2p-ties`) the same rule runs about 30
  times faster (see [Cost of exactness](#cost-of-exactness-ab-2026-11-08)):
  - `plane_normals` gives each sample 8 threads (32 samples per 256-thread
    workgroup). The candidates are spread over the 8 threads and reduced
    with workgroup atomics: the ceiling (smallest upper bound), the
    reaching count, the lowest source and the certified vertex range, and
    then the replay's smallest (f64 high word, low word, source).
  - A cheap first measure uses an f32 cross product with an error bound (a
    cross that might be zero gives the unbounded interval, so the exact
    measure decides that triangle). The exact measure runs only for the
    chosen triangle (whose tighter bound joins the ceiling) and for the
    triangles that reach the ceiling.
  - The measure labels the corner nearest the sample as a, so near a vertex
    the bound shrinks with the sample's distance to it rather than growing
    with the edge lengths. It does this only when every corner is wide
    (sine above 2^-8, with room for the cross product's rounding). At a
    slender corner the CPU's weights cancel, and only the CPU's own labels
    follow its arithmetic. Relabelling every triangle moved the
    multi-dispatch needle case's first step 0.3% off the CPU's.
  - The f32 certificate also names the CPU's Voronoi region: the CPU's
    earlier tests are all certainly false, and its region test and the
    facet's nonzero area are certainly true. A certified region (edge ab,
    ac or bc, face, or vertex) replays a short program segment with only
    that region's quantities. The zero weights' terms are dropped, which
    is exact for the squared distance because they add a signed zero.
    Uncertified candidates replay the full routine.
  - Each replaying candidate gets its own thread. Normal operands take new
    short paths (`f64_add_fast`, `f64_mul_fast`: fixed guard fields instead
    of general renormalisation). `gpu_softf64` checks those paths bit for
    bit against the CPU on 400,000 random, cancelling, subnormal and
    boundary cases.
  Measured alternatives: an f32 tie band (lowest source within 1 to 16
  coordinate ulps of the smallest distance), or lowest source among exactly
  equal f32 distances, both moved the geometric-normal first step 0.35%
  off the CPU's on Vulkan. Replaying every candidate within a fixed band
  (2^-10 relative plus the coordinates' 2^-18 squared) cost 23 ms on
  Medium, but that band is not a proven bound: the f32 distance's error
  is first order in the coordinates' rounding (2 |d| ε), not relative to
  the distance, so a candidate could fall outside it and still be the
  CPU's.
- The f32 solve also needs the equilibrated pivots above
  `GPU_DEGENERACY_TOLERANCE_FLOOR` (1e-6), on top of the CPU's rank test.
- No per-sample provenance.
- **D3D12 hardware (audit row 28b), closed 2026-11-07:** the RTX 4090's
  D3D12 first step at scale 1000 was 1–2% off the CPU's. The first
  differing stage was the closest-triangle choice at shared vertices and
  edges (17 of 3,010 samples at scale 1 and 19 at scale 1000 took another
  triangle on the 4090 than on WARP, with face normals up to 0.47 apart):
  its traversal broke exact f32 distance ties differently. With the CPU's
  tie rule above the 4090 matches (scale 1000 first step: RMS 3.124318 vs
  the CPU's 3.124314, translation 31.14783 vs 31.14784), and the test
  asserts every case.

## Tests

`gpu_point_to_plane_registration` (fused and `CRATER_ICP_FUSED=0`,
native and `CRATER_GPU_LIMITS=webgpu-default`): 8 matching cases,
poles of 320 triangles with every vertex sampled (the ties' workgroup-wide
visits; the whole file also passes with them forced on everywhere),
off-origin targets, scale invariance 1–10000, refit then prepare and
prepare then refit, needle and zero-area facets (including exactly
collinear and repeated-vertex spikes), per-sample vertex-normal fallback
and rejection, and the CPU errors. `gpu_registration_batch`: batches equal
single runs (point-to-plane and rigid), errors stay per registration,
resident downloads equal `finish`. `gpu_softf64` checks the software
binary64 (general and `_fast` paths) bit for bit on 400,000 cases.
`gpu_registration_dx12` compiles every entry point through FXC, with the
shaders assembled as the host does (2026-11-08: 196 s, plane_normals
about 38 s); `gpu_point_to_plane_registration_dx12` (no
longer ignored, no skipped case) asserts every case on D3D12 hardware and
WARP, with FXC (355 s, mostly compilation) and DXC (88 s). With the
exact tie rule (2026-11-08) it passes on D3D12 hardware with FXC in 106 s
(WARP alone did not finish within a 600 s limit, with no failed
assertion before it; FXC on WARP is slow on the tie kernel's loops).

## Versioned solve: rows about the source mean (2026-11-16, wave 15)

`PointToPlaneIcpOptions::solve` picks the linear system each update solves, on the CPU and the GPU
alike. `PointToPlaneSolve::V1WorldOrigin` stays the default and is the definition every earlier
release used: its output is unchanged. `PointToPlaneSolve::V2CentredRows` is opt-in, so a result is
reproducible bit for bit together with the version that produced it.

Neither version is exact geometry. Both are damped least-squares fits (f64 on the CPU, f32 on the
GPU) of a linearized pose update; version 2 changes the conditioning of the system and the centre
of the update, not that. The exact pieces are the power-of-two column scalings, so version 2's CPU
result is bit-exact under power-of-two scaling of the whole problem; the GPU agrees with the CPU
to the tolerances below, not bit for bit.

Why: version 1 builds the rows (p x n, n) about the world origin and rotates the update about it.
Far from the origin p x n is nearly a multiple of n, so the rank test rejects a well-posed fit
(`DegeneratePointToPlaneConstraints`), and the rotation and translation blocks scale differently
with the coordinate unit. The scale audit (`SCALE_AUDIT_W15.md`) found the fixture failing from
about 1000 extents away.

Version 2:

- rows ((p - c) x n, n) about the robust-weighted mean c of the retained source points;
- each column divided by the power of two s_j with s_j^2 <= A'_jj < 4 s_j^2 (exact), and the rank
  test, the Levenberg damping and the pivot floor applied to E = S^-1 A' S^-1, so they do not depend
  on the unit or on where the data sits (this subsumes the scale audit's length unit u, a common
  power of two of the rotation columns that version 1 applies; version 2 does not use it);
- the solution mapped back exactly (omega = y_low / s, t' = y_high / s), and the update rotates
  about c: x = R (p - c) + c + t', that is t = t' - (R c - c) with R the update's own f32
  quaternion. The second-order error of the linearized rotation then grows with the object's size,
  not with its distance from the origin. (A first version kept the world-origin rotation with
  centred rows; it still left the trust region or failed the rank test at 1e3 extents, because
  that error is |p| omega^2.)

The GPU runs the same definition in `solve_plane_centred` (`gpu_registration.wgsl`, selected by
param word 26, formerly padding): its moments were already accumulated about the weighted source
mean, so it solves them directly instead of mapping them to the origin, with power-of-two roots
from the f32 exponent, the same rank test, damping, pivot floor, trust region and
`t = t' - rotate_delta(R, c)`.

Exactness and agreement:

| Check | Result |
|---|---|
| Fixture tolerances (`point_to_plane_centred_solve`, `version_two_meets_the_version_one_fixture_tolerances`) | version 2 meets every tolerance of version 1's fixture test (`point_to_plane_uses_prepared_vertex_normals_and_improves_the_pose`), is deterministic and serial/parallel identical, and lands 5.8e-11 (largest transform entry difference) from version 1's pose (vertex-mapping error 1.0088e-7 against 1.0089e-7); with no kernel and geometric normals, and with Cauchy and preferred vertex normals, it stays within the same 2e-3 bound (1.19e-7, 1.01e-7) |
| Power-of-two scaling (`version_two_is_exact_under_power_of_two_scaling`) | 2^-24, 2^-7, 2^-1, 2, 2^9, 2^24, with no kernel and with Huber, tolerances and kernel scales scaled alike: the transform, the final plane RMS, the termination and the iteration count are the unit result scaled, bit for bit |
| Far from the origin, CPU (`version_two_converges_far_from_the_origin`) | table below |
| GPU against CPU, version 2 (`gpu_point_to_plane_icp_centred_solve_matches_cpu`) | native and with WebGPU default limits: vertex normals, untrimmed geometric normals, Cauchy gated and trimmed, damped and chunked (90 iterations): same termination and iteration count, poses within 3.4e-8; far from the origin see below; D3D12 hardware (FXC) at scales 1 and 1000, both versions: first steps equal to 1e-6 relative |
| Flat grid (rank 3 about any centre) | `DegeneratePointToPlaneConstraints` on both, as version 1 |
| Default unchanged (review, 2026-11-16) | release-build hashes of the full Debug text of version 1 results against dev `0322496d`: CPU (6 fixture variants, two far offsets, the flat grid) at RAYON_NUM_THREADS 1, 2, 7 and 32, and GPU single and batched runs on Vulkan, native and with WebGPU default limits: identical |

Far from the origin, CPU, the ellipsoid fixture translated by d (1, -0.75, 0.5) times the scale,
RMS vertex-mapping error divided by the scale. The floor is the error of the exact pose on the
f32-rounded input. 30 iterations unless stated. The version 1 column is after dev `0322496d` (the
scale audit's length unit, which changes version 1 only); before it, the two cells marked * were
rank deficient. Version 2's numbers are the same before and after.

| Scale | Offset | Floor | Version 2 | Version 1 |
|---:|---:|---:|---:|---|
| 1 | 0 | 9.0e-8 | 1.009e-7 (9 iterations) | 1.009e-7 |
| 1 | 1.35e2 | 7.5e-6 | 7.4e-6 | 7.4e-6 |
| 1 | 1.35e3 | 5.9e-5 | 6.6e-5 | outside the trust region* |
| 1 | 1.35e4 | 1.1e-3 | 9.3e-4 | rank deficient |
| 1 | 1.35e5 | 7.4e-3 | 8.7e-3 | rank deficient |
| 1e-3 | 1.35e0 | 8.7e-5 | 7.6e-5 | outside the trust region |
| 1e-3 | 1.35e1 | 7.6e-4 | 1.1e-3 | 8.4e-3 (converged off) |
| 1e-3 | 1.35e2 | 6.5e-3 | 9.9e-3 | rank deficient |
| 1e3 | 1.35e5 | 9.1e-6 | 9.2e-6 | 9.2e-6* |
| 1e3 | 1.35e8 | 1.0e-2 | 8.1e-3 | rank deficient |

Version 2 stays within twice the floor (plus 2e-4 of the scale) at every offset; version 1 fails or
lands at least twice as far off from about 1000 extents away (the test asserts both; 1.35e5 at
scale 1e3 is 135 extents, where version 1 now converges).

GPU far from the origin (`gpu_point_to_plane_icp_centred_solve_matches_cpu`, an ellipsoid with
semi-axes 0.75 to 1.4 translated by d (1, -0.75, 0.5), 25 fixed iterations). Version 1 fails on
both lanes at both distances: at 1e3 it leaves the trust region, at 1e5 it is rank deficient
(`obb-gates-merge/`; before the length-unit merge it was rank deficient at both). The GPU finds
closest points and plane distances in f32 at the data, so it resolves the pose to about the f32 spacing there (d times 2^-23), and the test
bounds it by that:

| d | Rotation-block difference | Pose difference at the data | f32 spacing | Plane RMS, CPU / GPU |
|---:|---:|---:|---:|---:|
| 1e3 | 5.8e-6 | 6.1e-5 | 1.2e-4 | 2.06e-5 / 2.92e-5 |
| 1e5 | 8.2e-4 | 7.8e-3 | 1.2e-2 | 2.04e-3 / 4.23e-3 |

One case was changed while bringing the GPU test up, and it is recorded here: with the default
trimming, the faceted exact fit's second step kept 3,687 of 4,096 samples on both lanes, but its
RMS after the update differed 21% (7.13e-5 CPU, 5.63e-5 GPU) while its RMS before agreed to 3e-6
and the final poses to 1.6e-8. The difference in squares is what one sample with a 2.6e-3 residual
contributes, consistent with f32 and f64 plane distances to equidistant facets putting a different
sample at the 90% cut. Version 1 shows the same sensitivity (17% at its third step, inside the
existing test's slack there; that run passes silently, so this figure is not in the logs). The
version 2 case therefore runs untrimmed, where both versions' steps agree to 3e-3; the trimmed path stays covered by the Cauchy gated and trimmed case.
Evidence: `benchmarks/results/2026-11-16-windows-w15-obb-gather-icp-centred/` (`obb-gates-1/` is the
failing first run, `obb-gates-2/` the far-offset bound before it was set to the f32 spacing,
`obb-gates-3/` the passing run, `obb-gates-dx12/` D3D12, `obb-gates-merge/` the run after merging
dev `0322496d`).

Cost: version 2 adds one pass over the retained pairs for the mean on the CPU (the GPU already had
it). No timing is claimed; the option is opt-in.

## Cost of exactness (A/B, 2026-11-08)

All variants ran on the same machine in the same lock hold, interleaved
(`point-to-plane-icp-gpu-screen <size> 1 15 4096 3`, gpu-only lane), with
the kernels swapped in by a development override (raw JSON:
`ab-c{s,m,h,g}-<variant>-r<round>.json` in
results/2026-11-08-windows-p2p-ties;
`origT` is the 2026-11-07 kernel, `stub` the f32 choice, `v12` this one). The figures are
milliseconds per registration (median of the worse round). "f32 choice"
is the closest-point kernel's own triangle with no tie rule (the floor).
"2026-11-07" is the first exact tie rule, one thread per sample. "Now" is
this branch.

| Case | f32 choice | Exact ties, 2026-11-07 | Exact ties, now | CPU (cpu-only, matrix) |
|---|---:|---:|---:|---:|
| Small ×1 (19 it) | 1.31 | 25.4 | 2.38 | 6.29 |
| Medium ×1 (11 it) | 2.05 | 84.5 | 2.87 | 9.60 |
| Huge ×1 (11 it) | 2.53 | – | 3.55 | 13.3 |
| Giant ×1 (11 it) | 2.95 | – | 4.20 | 27.7 |

The rule now costs 0.8 ms per Medium registration, down from 82 ms.
Each step was kept only if it improved the median in its own A/B
(Medium ×1, gpu-only, ms):

| Step | Medium ×1 |
|---|---:|
| 2026-11-07 kernel (one thread per sample, candidates in turn, replay inside the sweep) | 84 |
| Nearest-corner labels for the bound; each triangle visited once; replays stashed and run after the sweeps | 11.0 |
| Replays after both sweeps (the threads of a wave replay in step) | 7.6 |
| Cheap f32 measure first; the exact measure only for the chosen triangle and the reaching ones | 5.1 |
| Certified Voronoi regions, each with a short replay segment | 4.7 |
| 8 lanes per sample (32 samples per workgroup), workgroup-atomic reductions | 3.39 |
| Replay set spread over the lanes; the binary64 register file only in replaying threads (WGSL zero-fills a function's arrays at entry, about 10 µs per dispatch) | 2.90 |
| Relabel only wide triangles (a correctness fix; costs nothing measurable) | 2.90 |
| `f64_add_fast` / `f64_mul_fast` in the replay | 2.73 |
| Barriers outside loops, so FXC compiles the kernel (a correctness fix) | 2.78 |
| Spread a workgroup's visits over all 256 threads once one sample has more than 256 visits (a pole's fan). Huge 4.2 → 3.5 ms, Giant 6.2 → 4.2 ms | 2.85 |

Rejected:
- Listing the reaching triangles straight into workgroup memory, without
  per-thread stashes: 2.98 vs 2.90 ms.
- An early exit for halted iterations before the tie setup: 2.91 vs
  2.90 ms.
- Always spreading the visits over the whole workgroup: 2.96 vs 2.80 ms on
  Medium, where the spreading costs more than it saves. The hybrid
  threshold above keeps it for poles.

Where the remaining time goes on Medium (probes that run an operation
twice; the results are still exact): doubling every replay costs about
0.65 ms, doubling the software f64 additions about 0.25 ms, doubling the
multiplications about 0.17 ms, and doubling the divisions about 0.06 ms.
A replay is a single thread's dependent chain of software binary64
operations, and the slowest sample of each iteration sets that
iteration's time. That is why Small and Medium stay near 3× the CPU
rather than 5×: Medium spends about 75 µs per iteration on the rule, over
the 2.0 ms floor. Huge reaches 4× and Giant 7×.

## Pipelined submission (2026-11-08)

Branch `gpu-w6/icp-fusion`. Single runs were latency-bound in two places
that the GPU kernels do not see. Probes in one lock hold (Medium ×1,
gpu-only, ms, 50 iterations encoded and 11 live):

| Probe | Medium ×1 | Small ×1 (19 live) |
|---|---:|---:|
| Shipped (one submission of all 50 iterations) | 2.90 | 2.39–2.51 |
| Only the live iterations encoded | 2.19–2.30 | 2.00–2.18 |
| Closest-point dispatches doubled | 3.85 | 2.87 |
| `plane_normals` doubled | 3.79 | 3.56 |

- **Host encoding before the first dispatch.** The host encoded all 50
  iterations (150 dispatches, about 5 µs of wgpu encoding each) before
  the GPU could start. The run now goes out in chunks of 1, 2, 4 and 8
  iterations, then 8 at a time: the GPU starts on the first iteration
  while the host encodes the next ones. Queue order keeps every
  iteration's input the same as in one submission.
- **The halted tail.** A converged run (11 of 50 iterations) still
  launched the remaining 39 iterations' three dispatches. They did no
  work but cost about 17 µs each on the GPU (0.6 ms on Medium). From
  the third chunk on, each chunk ends with a copy of the run state into
  a small mapped buffer. Before encoding the next chunk, the host reads
  the oldest flag: once every registration is done, it encodes no more
  iterations and submits the final pass. One chunk is always queued
  ahead of the flag being read, so the GPU never waits for the host.
  A converged run now executes at most about one chunk of halted
  iterations (Medium: 23 of 50 iterations encoded instead of 50).
- `submit()` and `submit_resident()` return when the whole run is
  submitted, about one chunk before it completes. The last flag reads
  stay in flight, and the next `reset` drains them, so the next
  registration's submissions queue behind this one.
- Browsers (wasm32) keep the single submission: a readback there costs
  about 2 ms.
- **Exactness.** The kernels and their inputs are unchanged. A halted
  iteration changes nothing but the parked queries, which the final pass
  rewrites. Skipping halted iterations therefore gives bit-identical
  results. `gpu_registration_pipeline` checks this bit for bit: first
  chunks 0 (one submission), 1, 2 and 3, through `finish` and through
  the resident lane. The cases cover runs that converge early or at
  chunk ends, run to the iteration limit, have 1 or 5 iterations, fail
  (fully gated), or were dropped before `finish`. Every GPU test
  compares against the CPU on the pipelined path, which is the native
  default: `gpu_point_to_plane_registration` with
  `gpu_point_to_plane_icp_matches_cpu_at_high_valence_poles`,
  `gpu_registration`, `gpu_registration_batch` and
  `gpu_similarity_registration`. They pass natively and with
  `CRATER_GPU_LIMITS=webgpu-default`.
  `gpu_point_to_plane_registration_dx12` passes on D3D12 hardware.
- `CRATER_ICP_PIPELINE=0` (native) restores the single submission
  for A/B runs.

Tried and not kept:
- Fusing closest points, `plane_normals` and the fused iteration into one
  dispatch through a last-workgroup-done atomic. It was not tried: WGSL
  has no device-scope release/acquire, so the last workgroup may read
  stale data from another workgroup (NVIDIA's L1 is not coherent across
  SMs). That would break the exact contract. A persistent all-iteration
  dispatch has the same problem, and WebGPU also does not guarantee
  forward progress across workgroups.
- Letting `finish()` (rather than `submit()`) drive the flag loop. Each
  run's continuation then queued behind the other copies' leading
  chunks, which made ×10 gpu-cpu 5% slower.
- Draining the last flag reads before `submit` returns. It made no
  difference: rigid Small ×10 sequential took 22.1 ms either way, against
  20.5 ms for the single submission. The final build leaves those reads
  in flight, and the next `reset` drains them.

### Before/after matrix (2026-11-08, same-hold A/B)

**Fixtures and comparisons.** Same fixtures, options and checks as the
matrix below. Every row compares the base build `3b8fe309` ("Before",
GPU lanes only) with this branch ("After", every lane), run one after the
other in the same GPU lock hold. The base binary runs first in each cell.
For the median, p95 and p99, each lane reports the worse of its two
rounds; the CPU column uses the better CPU round of the same cell.
Trueform is the pinned 0.9.17 `tf::fit_icp_alignment` on the same
exported fixtures ([results/2026-11-07-windows-icp](runs/2026-11-07-windows-icp),
`tf-*.json`).

**Builds measured.** Huge and Giant ×1 were measured on an intermediate
build of this branch, in which `finish()` drove the flag loop. For ×1 it
does the same work, because `submit()` and `finish()` are called back to
back. All other rows use the final build.

**Missing cells.** Huge ×10 and Giant ×10 were not run. Preparing ten
Huge or Giant surfaces does not fit in a 3-minute hold; the Giant ×1
hold already ran to 299 s, over the 3-minute limit, because preparing
the Giant fixture under 99% host CPU load took about 2 minutes.

**Host.** Windows 11, RTX 4090 (Vulkan, PCIe Gen1), Ryzen 9 7950X shared
with about 20 agents. Host CPU load was 70–99% during the holds, so the
CPU lane is slower than in quieter runs.

**Raw JSON.** results/2026-11-08-windows-w6-icp-fusion
(`m<hold>-<op>-<scale>-x<copies>-{base,new}.json`; `probe*` are the
probes above).

**Excluded.** Rigid Small ×1 and ×10 from hold 3 overlapped this
branch's own test run and were measured again in hold 4. The overlapping
files are kept as `excluded-test-overlap-*`.

**Commands.** `point-to-plane-icp-gpu-screen` and `icp-gpu-screen`
with `SCALE COPIES SAMPLES 4096 5`, 10–30 samples.

| Case | Lane | Before med / p95 / p99 ms | After one-hit ms | After med / p95 / p99 ms | Change (med) | vs CPU (med, p95, p99) | vs Trueform 0.9.17 (med, p95, p99) |
|---|---|---|---:|---|---:|---|---|
| Small ×1 (19 it) | cpu-only |  | 8.27 | 6.89 / 9.04 / 9.79 |  | — | 0.5×, 0.4×, 0.4× |
|  | gpu-only | 2.51 / 2.78 / 3.06 | 2.24 | 2.20 / 3.46 / 3.60 | -12% | 3.1×, 2.5×, 2.6× | 1.5×, 1.1×, 1.0× |
|  | gpu-cpu | 2.63 / 2.83 / 2.91 | 2.88 | 2.19 / 2.26 / 2.30 | -17% | 3.1×, 3.8×, 4.1× | 1.5×, 1.6×, 1.6× |
| Medium ×1 (11 it) | cpu-only |  | 13.06 | 12.42 / 13.66 / 15.49 |  | — | 0.6×, 0.8×, 0.9× |
|  | gpu-only | 3.28 / 5.62 / 5.91 | 2.41 | 2.40 / 2.64 / 2.72 | -27% | 4.9×, 5.1×, 5.0× | 2.9×, 4.0×, 5.0× |
|  | gpu-cpu | 3.14 / 3.51 / 4.20 | 3.33 | 2.40 / 2.47 / 2.52 | -24% | 4.9×, 5.4×, 5.4× | 2.9×, 4.3×, 5.4× |
| Huge ×1 (11 it) | cpu-only |  | 21.43 | 23.66 / 49.43 / 50.58 |  | — | 0.3×, 0.1×, 0.1× |
|  | gpu-only | 3.59 / 4.04 / 4.10 | 2.94 | 2.94 / 2.99 / 3.04 | -18% | 7.4×, 10.0×, 9.9× | 2.1×, 2.3×, 2.4× |
|  | gpu-cpu | 3.75 / 3.92 / 3.94 | 4.30 | 2.95 / 3.00 / 4.70 | -21% | 7.4×, 10.0×, 6.4× | 2.0×, 2.3×, 1.6× |
| Giant ×1 (11 it) | cpu-only |  | 37.41 | 44.39 / 55.22 / 57.79 |  | — | 0.3×, 0.4×, 0.3× |
|  | gpu-only | 4.38 / 4.68 / 5.56 | 3.69 | 3.66 / 3.70 / 4.59 | -17% | 11.5×, 13.3×, 11.5× | 3.1×, 5.2×, 4.4× |
|  | gpu-cpu | 4.43 / 4.68 / 6.29 | 90.03 | 3.73 / 4.18 / 4.46 | -16% | 11.2×, 11.8×, 11.9× | 3.0×, 4.6×, 4.5× |
| Small ×10 (19 it) | cpu-only |  | 89.83 | 86.21 / 98.32 / 100.45 |  | — | 0.4×, 0.4×, 0.3× |
|  | gpu-only | 21.28 / 22.02 / 22.40 | 20.94 | 20.89 / 23.51 / 23.61 | -2% | 3.7×, 3.8×, 3.9× | 1.6×, 1.5×, 1.5× |
|  | gpu-cpu | 21.42 / 22.16 / 22.40 | 72.21 | 21.46 / 23.85 / 24.17 | +0% | 3.6×, 3.8×, 3.8× | 1.5×, 1.5×, 1.4× |
|  | gpu-only, batch | 3.17 / 3.42 / 3.56 | 2.62 | 2.59 / 2.64 / 2.81 | -18% | 30.0×, 34.2×, 32.7× | 12.8×, 13.2×, 12.4× |
|  | gpu-cpu, batch | 3.29 / 3.90 / 5.21 | 2.64 | 2.68 / 2.95 / 3.01 | -18% | 29.0×, 30.5×, 30.6× | 12.3×, 11.8×, 11.6× |
| Medium ×10 (11 it) | cpu-only |  | 150.67 | 151.67 / 243.20 / 243.20 |  | — | 0.6×, 0.4×, 0.4× |
|  | gpu-only | 28.72 / 42.25 / 42.25 | 23.28 | 23.96 / 27.47 / 27.47 | -17% | 5.2×, 7.4×, 7.4× | 3.7×, 3.9×, 3.9× |
|  | gpu-cpu | 26.42 / 27.39 / 27.39 | 79.60 | 23.49 / 27.12 / 27.12 | -11% | 5.3×, 7.5×, 7.5× | 3.8×, 3.9×, 3.9× |
|  | gpu-only, batch | 12.55 / 13.01 / 13.01 | 7.90 | 7.82 / 7.90 / 7.90 | -38% | 16.0×, 25.8×, 25.8× | 11.3×, 13.5×, 13.5× |
|  | gpu-cpu, batch | 12.90 / 15.09 / 15.09 | 7.88 | 7.88 / 8.59 / 8.59 | -39% | 15.9×, 23.7×, 23.7× | 11.2×, 12.4×, 12.4× |

Point-to-plane, after vs before:
- Single runs (gpu-only and gpu-cpu medians): Small −12 to −17%,
  Medium −24 to −27%, Huge −18 to −21%, Giant −16 to −17%.
- Batches of 10: Small −18%, Medium −38%. Each registration of a batch
  stops at its own convergence, and the batch now stops encoding when the
  last one is done.
- ×10 sequential runs: Small −2 to 0%, Medium −11 to −17%.

| Case | Before (median) | After (median) | vs CPU | vs Trueform |
|---|---:|---:|---:|---:|
| Small ×1, gpu-only | 2.51 ms | 2.20 ms | 3.1× | 1.5× |
| Medium ×1, gpu-only | 3.28 ms | 2.40 ms | 4.9–5.1× | 2.9× |
| Huge ×1, gpu-only | 3.59 ms | 2.94 ms | 7.4–10× | 2.1–2.4× |
| Giant ×1, gpu-only | 4.38 ms | 3.66 ms | 11.5–13.3× | 3.1–5.2× |

**Still below 5×.** Small and Medium against the CPU, and every single
run against Trueform, stay below 5×; Trueform has no exact tie rule and
no trimmed robust selection. What remains is the dependent chain inside
each live iteration, which this change does not touch: closest points,
then `plane_normals` with the exact tie rule, then the one-workgroup
iteration, about 200 µs per Medium iteration. The probes put closest
points and `plane_normals` at about 19 µs and 18 µs per dispatch, and
the rest of an iteration is the single-workgroup selection and the 6×6
solve.

## Chunk size and dropped runs (2026-11-08, wave 8)

Branch `gpu-w8/icp`, based on `a84dcc24`.

**Chunks of up to 4 iterations (kept, small gain).** A pipelined run
keeps one chunk queued ahead of the done flag it waits on, so a run
that converged still executes up to that chunk's halted iterations
(about 17 µs each on Medium). With chunks of up to 8, a Medium run
(11 live iterations) encoded 23 of 50 iterations: chunks 1, 2, 4 and 8,
then 8 more after the flag at iteration 7. With chunks of up to 4 it
encodes 15 (1, 2, 4, 4, then 4 after the flag at iteration 7; the flag
at iteration 11 stops it), with the same number of submissions. Small
(19 live) goes from 31 to 23 encoded iterations with one more
submission. Point-to-plane runs now use chunks of up to 4
(`PIPELINE_PLANE_CHUNK_LIMIT`); rigid runs keep 8, where 4 measured
2–4% slower ([GPU_RIGID_ICP_SCREEN.md](GPU_RIGID_ICP_SCREEN.md#dropped-runs-and-chunk-size-2026-11-08-wave-8)).
`CRATER_ICP_CHUNK_LIMIT=N` (native) overrides it for A/B runs.

**Exactness.** Only the chunking of the queue changes. The kernels and
their inputs do not change, and halted iterations change nothing but
the parked queries. `gpu_registration_pipeline` checks the results bit
for bit against the single submission, for first chunks 0 to 3, through
`finish` and the resident lane, and the GPU tests below compare with the
CPU on this path.

**Measurements.** Two holds, both at 99–100% host CPU load (other
agents compiling), interleaved in the same binary with
`CRATER_ICP_CHUNK_LIMIT` 8 (before) and 4 (after). Hold 1:
L8, L4, L4, L8, 25 samples. Hold 2: L8, L4, L4, L8, L8, L4, 30 samples
(Huge: L8, L4). Each run reports two rounds per lane. Every cell pools
all rounds of both holds (n = 10 rounds per variant, Huge 2). The
median is the median of the round medians and "best" is the best round.
p95 and p99 are the medians of the rounds' p95 and p99: host stalls of
up to 1 s at 100% load made the worse-round p95 and p99 meaningless,
and they are not compared. CPU (cpu-only) and Trueform 0.9.17 are the
matrix's medians (CPU: the 2026-11-08 `gpu-w6/icp-fusion` hold; Trueform:
`results/2026-11-07-windows-icp/tf-plane-*.json`), not measured in these
holds. Raw JSON: `ab1-*` and `ab2-*` in
results/2026-11-08-windows-w8-icp.

| Case | Lane | Before med / p95 / p99 ms | After one-hit ms | After med / p95 / p99 ms | Change (med) | vs CPU (med, p95, p99) | vs Trueform (med, p95, p99) |
|---|---|---|---:|---|---:|---|---|
| Small ×1 (19 it) | gpu-only | 2.46 / 27.8 / 41.5 (best 2.17) | 2.14 | 2.47 / 30.6 / 35.4 (best 2.13) | +0.4% (best −2.0%) | 2.8×, –, – | 1.3×, –, – |
|  | gpu-cpu | 2.47 / 24.0 / 33.1 (best 2.21) | 3.39 | 2.49 / 18.4 / 46.2 (best 2.14) | +0.6% (best −2.9%) | 2.8×, –, – | 1.3×, –, – |
| Medium ×1 (11 it) | gpu-only | 2.43 / 6.31 / 7.22 (best 2.38) | 2.29 | 2.38 / 3.27 / 4.94 (best 2.32) | −1.9% (best −2.5%) | 5.2×, 3.8×, 2.5× | 2.9×, 2.1×, 1.4× |
|  | gpu-cpu | 2.48 / 6.93 / 9.82 (best 2.42) | 3.37 | 2.38 / 3.75 / 7.33 (best 2.33) | −4.0% (best −3.5%) | 5.2×, 3.3×, 1.7× | 2.9×, 1.9×, 1.0× |
| Huge ×1 (11 it) | gpu-only | 2.99 / 3.36 / 3.83 (best 2.98) | 2.93 | 2.92 / 3.59 / 4.21 (best 2.90) | −2.4% (best −2.7%) | 8.1×, 6.6×, 5.6× | 2.1×, 1.7×, 1.4× |
|  | gpu-cpu | 3.01 / 3.57 / 4.41 (best 3.00) | 6.94 | 2.94 / 12.4 / 23.5 (best 2.94) | −2.3% (best −2.1%) | 8.0×, 1.9×, 1.0× | 2.1×, 0.5×, 0.3× |

- Medium and Huge: −2 to −4% in both holds; the round medians of the
  two variants barely overlap (Medium gpu-cpu: after 2.33–2.47 in 9 of
  10 rounds, before 2.42–2.50 in 8 of 10).
- Small: no change measurable at this load. Its rounds swung from 2.1
  to 45 ms with host stalls; the best rounds are 2–3% faster.
- Giant was not run: preparing Giant took about 2 minutes in an
  earlier hold, more than a hold may last. The earlier matrix stands
  for it.
- The ×N speedups vs CPU and Trueform at p95 and p99 are not given for
  Small: at this load they measure host stalls, not the GPU.

**×10 (ten sequential runs), hold 3 (18:08–18:10 UTC, 74 s, host CPU
load 77–79%).** Same binary, interleaved L8, L4 (Small), L8, L4, L4,
L8 (Medium), L4, L8 (Small), L8, L4 (Huge), `SCALE 10 20 4096 3`, two
rounds per lane and run. Each cell pools the rounds (n = 4, Huge 2):
median of the round medians, medians of the round p95 and p99. CPU is
the matrix's cpu-only median (none for Huge ×10, which the matrix
did not run); Trueform is `tf-plane-<scale>-x10.json` (2026-11-07).
Raw JSON: `ab3-*` in
results/2026-11-08-windows-w8-icp.

| Case | Lane | Chunks of 8: med / p95 / p99 ms | Chunks of 4: one-hit ms | Chunks of 4: med / p95 / p99 ms | Change (med) | vs CPU (med) | vs Trueform (med, p95, p99) |
|---|---|---|---:|---|---:|---:|---|
| Small ×10 (19 it) | gpu-only | 22.47 / 28.26 / 34.76 (best 21.89) | 32.32 | 21.85 / 28.65 / 32.86 (best 21.41) | −2.7% | 3.9× | 1.5×, 1.2×, 1.1× |
|  | gpu-cpu | 23.18 / 31.56 / 34.84 (best 21.90) | 23.83 | 22.95 / 26.82 / 27.65 (best 21.55) | −1.0% | 3.8× | 1.4×, 1.3×, 1.3× |
| Medium ×10 (11 it) | gpu-only | 24.18 / 34.96 / 39.80 (best 23.35) | 22.41 | 23.90 / 27.18 / 29.65 (best 23.13) | −1.1% | 6.3× | 3.7×, 3.9×, 3.6× |
|  | gpu-cpu | 25.84 / 34.63 / 36.21 (best 24.20) | 27.29 | 23.37 / 28.45 / 32.96 (best 22.83) | −9.5% | 6.5× | 3.8×, 3.8×, 3.2× |
| Huge ×10 (11 it) | gpu-only | 35.11 / 53.16 / 61.11 (best 33.46) | 36.26 | 34.02 / 48.01 / 50.55 (best 30.76) | −3.1% | – | 1.8×, 1.9×, 1.8× |
|  | gpu-cpu | 36.08 / 48.88 / 58.35 (best 34.73) | 188.58 | 34.04 / 49.04 / 51.94 (best 30.55) | −5.7% | – | 1.8×, 1.8×, 1.7× |

- No ×10 cell got slower; the changes are within the round-to-round
  spread except Medium gpu-cpu (−9.5%; L4 rounds 22.8–24.1 ms, L8 rounds
  24.2–28.6 ms). Huge ×10's one-hit gpu-cpu (189 ms) is the first call
  after preparing ten Huge surfaces (clock ramp and page faults); the
  L8 run's was 254 ms.
- Huge ×10 is a new cell (the earlier matrix had none): 1.8× Trueform,
  well short of Huge ×1's 2.1×, because ten sequential runs repeat the
  per-run latency.

**Fix: a run dropped before `finish()`.** Dropping a host-lane run
(`submit()` without `finish()`) left its readback mapped and broke the
next run on the same object; see
[GPU_RIGID_ICP_SCREEN.md](GPU_RIGID_ICP_SCREEN.md#dropped-runs-and-chunk-size-2026-11-08-wave-8).
Point-to-plane runs share that code path, and the new test drops
point-to-plane runs too.

**Tests.** `gpu_registration_pipeline` (with the new drop test),
`gpu_registration`, `gpu_point_to_plane_registration`,
`gpu_registration_batch` and `gpu_similarity_registration` pass natively
and with `CRATER_GPU_LIMITS=webgpu-default`;
`cargo test --release -p crater-mesh --lib` passes (561 passed, 47
ignored); `cargo check -p crater-wasm --target
wasm32-unknown-unknown` is clean for this module. No shader changed.
`gpu_registration_dx12` passes (FXC, 572 s at 100% host load). The five
GPU test binaries were rebuilt from the final source and passed again in
both limit modes at 18:06 UTC (logs `tests3-*`).

**Not done (deadline 2026-11-08 19:30 UTC), with what was found:**
- *Exact tie replay off the critical path.* The f32 screen already
  sends only uncertain samples to the soft-f64 replay (see
  [Cost of exactness](#cost-of-exactness-ab-2026-11-08)). What remains
  is the latency of the longest single replay chain in each iteration,
  about 75 µs on Medium. Shortening it needs a replay split across
  lanes within one candidate (the straight-line program's independent
  segments, e.g. the six corner products of segment D, in parallel),
  not fewer replays. It was not started.
- *Faster closest-point traversal* and *a multi-workgroup reduction of
  the iteration kernel*: not started. The closest-point kernel is shared
  with `gpu_mesh_query`.
- Small ×1 stays at about 2.8–3.1× the CPU and 1.3–1.5× Trueform.
  Reaching 5× the CPU there needs about 1.4 ms per registration, which
  is below the cost of its 19 dependent iterations (about 115 µs each).

## Speculative tie replay (2026-11-08, wave 9): rejected after measurement

Branch `gpu-w9/icp`, based on `gpu-w8/icp` (`0beb5f69`). No shipped
code changed. Raw data, the probe patch and the scripts are in
results/2026-11-08-windows-w9-icp.

**The idea.** The software-binary64 replay of the uncertain samples is a
single-thread dependent chain, and the slowest sample sets the time of
each iteration's `plane_normals` dispatch. The idea was to take it off the
critical path: let the iteration use the closest-point kernel's f32
triangle for the uncertain samples, run the replay as a verifier next to
the following iteration, and roll the chunk back to the exact path only
when the replay picks another triangle. This only pays if disagreements
are rare. The plan's first measurement therefore counts them.

**Measurement 1: disagreements (instrumented build, not shipped).** A
development patch (`tie-stats-instrumentation.patch`) adds a counter
buffer to `plane_normals`. For every live sample of every iteration it
records whether the sample was uncertain (the certified prefilter could
not decide it, so it replays) and whether the exact triangle differs from
the kernel's f32 triangle. The run used
`point-to-plane-icp-gpu-screen SIZE 1 1 4096 0` with
`CRATER_ICP_TIE_STATS=1`. The counts are deterministic, and two runs
gave identical counts.

| Case | Samples × iterations | Uncertain (replayed) | Uncertain, replay ≠ f32 pick | Iterations with at least one disagreement | Disagreements per iteration (min–max) | Certified, prefilter ≠ f32 pick |
|---|---:|---:|---:|---:|---:|---:|
| Small ×1 | 482 × 19 (+ final pass) | 871 (9.0%) | 261 (30% of uncertain) | 19 of 19 | 4–21 | 84 |
| Medium ×1 | 4096 × 11 (+ final) | 2009 (4.1%) | 305 (15%) | 11 of 11 | 13–55 | 512 |
| Huge ×1 | 4096 × 11 (+ final) | 2439 (5.0%) | 391 (16%) | 11 of 11 | 13–102 | 1108 |

Every iteration of every size has between 4 and 102 samples whose exact
triangle differs from the f32 pick. A speculative iteration would
therefore fail verification every time. Each chunk would be rolled back
and re-encoded with the synchronous replay, which is strictly slower
than the current path. The fallback after N mismatches would trigger in
the first chunk. The f32 pick is not a good guess here because the
uncertain samples are exactly the near-ties: the f32 kernel and the f64
rule differ about once in every 3 to 7 of them. The ellipsoid fixtures
are tie-heavy (pole fans, shared vertices and edges). The last column
shows the certified prefilter correcting even more f32 picks without any
replay. These samples are not on the replay chain.

**Measurement 2: the gain's upper bound (same-hold A/B).** In the same
build, `CRATER_ICP_NO_REPLAY=1` skips the replay: uncertain samples
keep the f32 triangle. This is the cost of a speculative iteration that
never needs a rollback, so it bounds the gain from above. It breaks the
documented per-sample triangle contract. It still matched the CPU
transform within 1e-4, with the same iteration count and termination,
on these fixtures. One GPU lock hold (54 s, host CPU at 100% from other
agents' builds), interleaved exact, none, none, exact for each size,
60 samples and 3 warmups per run, two rounds per run, gpu-only lane
(`gpu-resident`). The median is the median of the four round medians.
p95 and p99 are the medians of the rounds' p95 and p99. With 60 samples
per run, **p99 is effectively the maximum** and is not a 500-sample p99.
The one-hit is the first call of the first run (cold clocks for Small).
CPU (cpu-only) and Trueform 0.9.17 are the references used by wave 8
(CPU: the `gpu-w6/icp-fusion` hold; Trueform:
`results/2026-11-07-windows-icp/tf-plane-*-x1.json`). They were not
re-measured in this hold.

| Case | Variant (gpu-only) | One-hit ms | med / p95 / p99 (max) ms | vs CPU (med, p95, p99) | vs Trueform (med, p95, p99) |
|---|---|---:|---|---|---|
| Small ×1 (19 it) | exact tie replay (shipped) | 9.17 | 2.35 / 8.69 / 29.4 (best 2.24) | 2.9×, 1.0×, 0.3× | 1.4×, 0.4×, 0.1× |
|  | no replay (upper bound, not exact) | 6.25 | 1.72 / 10.9 / 18.8 (best 1.53) | 4.0×, 0.8×, 0.5× | 1.9×, 0.3×, 0.2× |
| Medium ×1 (11 it) | exact tie replay (shipped) | 6.45 | 2.38 / 2.92 / 3.90 (best 2.32) | 5.2×, 4.7×, 4.0× | 2.9×, 3.6×, 3.5× |
|  | no replay (upper bound, not exact) | 2.68 | 1.97 / 2.22 / 3.17 (best 1.96) | 6.3×, 6.2×, 4.9× | 3.5×, 4.8×, 4.3× |
| Huge ×1 (11 it) | exact tie replay (shipped) | 4.40 | 2.95 / 3.24 / 3.83 (best 2.92) | 8.0×, 15×, 13× | 2.0×, 2.1×, 1.9× |
|  | no replay (upper bound, not exact) | 4.09 | 2.41 / 2.59 / 3.13 (best 2.41) | 9.8×, 19×, 16× | 2.5×, 2.7×, 2.3× |

- The round medians do not overlap. Medium: exact 2.32–2.43, no replay
  1.96–1.99. Huge: 2.92–2.98 against 2.41–2.42. Small: 2.24–2.42
  against 1.53–2.77 (host stalls). So the whole replay costs about
  0.4 ms per Medium registration (37 µs per iteration), 0.55 ms on Huge
  and about 0.6 ms on Small. That is less than the 0.8 ms that "Cost of
  exactness" measured before pipelining.
- Even this unattainable bound leaves Small ×1 at 4.0× the CPU. Medium
  would reach 6.3×. Medium p95 and p99 at ×1 are noisy at this host load
  and are not a verdict.
- The CPU reference for Huge p95 and p99 (49 and 51 ms) comes from a
  noisy hold. The 2026-11-08 matrix's 14.4 and 14.5 ms give 4.4× and
  3.8× for the shipped kernel.

**Why the overlap is also structurally hard (for the record).** wgpu
puts a barrier between dispatches that share a read-write storage
buffer, and the iteration's dispatches all share the run state.
Dispatches on the queue therefore never overlap. A verifier would have
to run as extra workgroups inside a dispatch that is long anyway, which
in practice means the next iteration's closest-point traversal. That
kernel is in the `gpu_mesh_query` module. It would need the
software-f64 tie program, the adjacency and the ties' workgroup memory,
which adds compile time under FXC. The rollback would also need a state
snapshot per chunk. Measurement 1 makes all of this moot.

Rejected in this wave:
- **Speculative exact tie replay** (f32 pick, verify, roll back on
  disagreement). Rejected: disagreements happen in 100% of iterations
  (table above), so every chunk would roll back.
- **Its variant**: keep each uncertain sample's per-candidate
  contributions and add the chosen one after the replay. It does not
  remove the chain from the critical path. The trimmed selection and the
  robust weights need every sample's final distance before the solve, so
  the replay still precedes the next step. Not built.

Exactness and gates: no shipped code changed. The branch adds only this
section and the raw data. The probe patch was applied to a scratch build
only, then reverted. The GPU tests and the library tests were therefore
not re-run for this branch. The wave-8 gates for `0beb5f69` stand.

## Replay pool across the workgroup (2026-11-08, wave 10): rejected after measurement

Branch `gpu-w10/icp`, based on `facenormals-group-tmp` (`9bd7a8b0`). The
shader change was measured and reverted, so no shipped kernel changed. The
branch keeps one development aid: `CRATER_SCREEN_RESULTS=1` makes
`point-to-plane-icp-gpu-screen` add each lane's last results to its JSON,
printed with `{:?}`. Those are shortest round-trip floats, so two builds
can be compared bit for bit. Raw data, the rejected patch and the scripts
are in results/2026-11-08-windows-w10-icp.

**The idea.** The scorecard's remaining step for this row was to split the
exact tie replay across lanes. In the shipped kernel, each undecided
sample's replay set is spread over its own 8 lanes (one exact
`cpu_triangle_distance` per lane, with a second round above 8 entries).
A warp holds 4 samples, so its 32 lanes run up to 32 different region
programs (vertex, edge or face segments, or the whole routine). The
interpreter's add, mul and div branches then serialize within the warp.
The rejected variant (`pooled-replay-rejected.patch`) works as follows:
- It gathers every undecided sample's set into one workgroup pool (at most
  512 entries).
- It orders the pool by certified region with workgroup atomics: each
  entry's rank within its region, then the region offsets.
- Each of the 256 threads takes pool entries `t` and `t + 256`.
- Neighbouring threads then run the same straight-line segment in step,
  and no sample waits for a second round on its own lanes.
- Overflow samples, which replay every visit, keep the per-lane path.
- The reduction is the same CPU rule, the smallest (f64 distance, source),
  through the same three workgroup minima. Each thread contributes up to
  three keys (its own overflow share and two pool entries), each to the
  key's own sample.

**Exactness.** Every candidate is evaluated by the same `cpu_triangle_distance`.
The candidate set of each sample is unchanged, and the minimum of
(distance, source) does not depend on the order of evaluation. The
variant passed:
- `gpu_point_to_plane_registration`, `gpu_registration`,
  `gpu_registration_batch`, `gpu_registration_pipeline` and
  `gpu_similarity_registration`, natively and with
  `CRATER_GPU_LIMITS=webgpu-default`;
- `gpu_point_to_plane_registration_dx12` through FXC on the 4090's D3D12
  adapter, where both scales matched the CPU (`dx12-pooled.log`). The
  WARP half had not finished after 89 minutes (started 21:48 UTC, at
  80-100% host load), so it was stopped. Wave 8 took 32 minutes for both
  adapters. A longer FXC compile of the pooled kernel is one more cost of
  this variant;
- the screen's 1e-4 transform check on every run.

The `CRATER_SCREEN_RESULTS` dumps of base and variant are identical
for Small, Medium and Huge in all three holds: the transform, termination,
and every iteration's counts, RMS values and steps
(`ab*/*.json`, field `results`).

**Measurement.** Three GPU lock holds (48, 58 and 46 s), interleaved
base, pool, pool, base per size. The binaries differ only in the shader.
The gpu-only lane (`gpu-resident`) used 100, 250 and 250 samples per
run, two rounds per run, 3 warmups. Host CPU load was 31-97% from other
agents' builds, and some rounds show host stalls (p95 above 10 ms). The
"med / p95 / p99" column gives the medians over the 12 rounds per variant.
With 100-250 samples per round, **p99 is near the round maximum**, not a
500-sample p99. The one-hit is the median of the three holds' first calls.
The CPU (cpu-only) and Trueform 0.9.17 references are the ones used in
wave 9. They were not re-measured in these holds. Each ratio divides the
reference's statistic by the GPU's same statistic (median by median, p95
by p95, p99 by p99). CPU: `m1-plane-<scale>-x1-new.json` of
results/2026-11-08-windows-w6-icp-fusion,
cpu lane, the round wave 9 used (Small 6.892 / 8.507 / 9.793 ms, Medium
12.419 / 13.655 / 15.489 ms, Huge 23.659 / 49.43 / 50.575 ms). Trueform:
`tf-plane-<scale>-x1.json` of
[results/2026-11-07-windows-icp](runs/2026-11-07-windows-icp) (Small
3.3194 / 3.6752 / 3.7542 ms, Medium 6.9699 / 10.5903 / 13.5234 ms, Huge
6.0292 / 6.9182 / 7.333 ms).

*Corrected 2026-11-09 (wave 11):* the first version of this table divided
each reference's median by the GPU p95 and p99 in the p95 and p99 ratio
columns. The ratios below are recomputed from the raw JSON
(`table10fix.py` in
results/2026-11-09-windows-w11-icp).
The GPU columns and the verdict are unchanged.

| Case (gpu-only) | Variant | One-hit ms | med / p95 / p99 ms | Median per hold (1 / 2 / 3) | vs CPU (med, p95, p99) | vs Trueform (med, p95, p99) |
|---|---|---:|---|---|---|---|
| Small ×1 (19 it) | per-sample lanes (shipped) | 2.96 | 2.17 / 2.28 / 2.93 | 2.18 / 2.19 / 2.10 | 3.2×, 3.7×, 3.3× | 1.5×, 1.6×, 1.3× |
|  | workgroup pool by region (rejected) | 3.12 | 2.13 / 2.24 / 2.34 | 2.14 / 2.15 / 2.07 | 3.2×, 3.8×, 4.2× | 1.6×, 1.6×, 1.6× |
| Medium ×1 (11 it) | per-sample lanes (shipped) | 3.30 | 2.32 / 2.42 / 2.60 | 2.34 / 2.34 / 2.25 | 5.4×, 5.6×, 6.0× | 3.0×, 4.4×, 5.2× |
|  | workgroup pool by region (rejected) | 2.91 | 2.30 / 2.48 / 2.99 | 2.30 / 2.37 / 2.27 | 5.4×, 5.5×, 5.2× | 3.0×, 4.3×, 4.5× |
| Huge ×1 (11 it) | per-sample lanes (shipped) | 4.07 | 2.94 / 5.61 / 9.85 | 3.02 / 2.90 / 2.96 | 8.0×, 8.8×, 5.1× | 2.1×, 1.2×, 0.7× |
|  | workgroup pool by region (rejected) | 4.13 | 2.91 / 7.80 / 11.31 | 2.91 / 3.01 / 2.82 | 8.1×, 6.3×, 4.5× | 2.1×, 0.9×, 0.6× |

- **Small:** the pool was 1.4-1.8% faster in each hold (2.13 vs 2.17 ms
  over all rounds).
- **Medium and Huge:** the hold medians change sign from hold to hold:
  Medium -1.7%, +1.3%, +0.9%; Huge -3.6%, +3.8%, -4.7%. That is within
  the noise, and Medium leans slightly worse. The pool costs two extra
  workgroup barriers and the region ranking in every `plane_normals`
  dispatch, also where nothing replays.
- **Verdict:** a 2% Small gain and no Medium/Huge gain is not a clear win.
  The change was reverted. The shipped kernel's Small median here (2.17 ms,
  3.2× the CPU reference) is lower than in the wave-9 hold (2.35 ms). That
  is host load, not a code change.
- The Huge p95/p99 cells come from host stalls in hold 2 and in the second
  half of hold 3, which hit both variants. They are not a verdict.

**Why the pool cannot move the cell: the replay is a latency chain, not a
throughput or divergence problem.** Each candidate's replay is one
dependent chain of software binary64 operations. Every operation
loads and stores the per-thread register file in local memory. Its
length, counted from `ties_program()` (`depth.py`), is as follows:

| Segment | f64 ops (sub / mul / add / div) | Dependency depth (ops) | Available parallelism |
|---|---|---:|---:|
| Vertex region | 8 (3 / 3 / 2 / 0) | 4 | 2.0× |
| Edge ab region | 39 (14 / 15 / 9 / 1) | 13 | 3.0× |
| Face region | 84 (23 / 38 / 22 / 1) | 19 | 4.4× |

- Pooling, sorting and lockstep do not shorten the chain. They only
  remove divergence and second rounds. The measured 0-2% shows that
  both are minor next to the chain itself. Replay-set sizes were not
  counted.
- The one lever left inside the exact rule is the dependency depth itself.
  A face candidate could run as 19 levels instead of 84 serial operations:
  a level-scheduled program from `ties_program()`, with the candidate's
  registers in workgroup memory and each level's independent operations
  on different lanes.
- That needs a workgroup barrier per level, so up to about 20 extra
  barriers per dispatch under a constant loop bound (FXC). It also needs
  768 bytes of workgroup memory per concurrently replayed candidate, so
  only about 8 candidates at once beside the existing 6 KB of tie state
  within the 16 KB WebGPU limit.
- Its ceiling is the wave-9 no-replay bound (Small 4.0×, Medium 6.3× the
  CPU), and it would reach only part of it. It is not built. It is the
  remaining named step for this row.

Rejected in this wave:
- **Workgroup replay pool ordered by region (lockstep segments).**
  Small -2%, Medium/Huge within noise (table above). Exact, but not a
  clear win.

Gates for this branch: the shipped boolcompute sources are unchanged
from `9bd7a8b0` (the shader was reverted). The listed GPU and D3D12 tests
ran on the rejected variant, and all of them passed. The library tests
and the wasm check were not re-run, because no boolcompute or
crater-wasm source changed. The screen change was built in release
for both A/B binaries.

## Cooperative replay across lanes (2026-11-09, wave 11): rejected (FXC)

**Change tried.** Wave 10's pool kept each candidate's exact replay on one
lane. Wave 11 splits one candidate's replay chain across 8 lanes:

- **Schedule.** The host compiles the replay program (segments A, C, B1,
  B2, D and the certified-region segments) into a typed level schedule
  (`ties_schedule`). There are 23 levels, and each level holds one kind of
  software-f64 operation (add/sub, mul or div), so a warp runs one soft-f64
  routine at a time. SSA renaming and linear-scan allocation fit a
  candidate in 42 registers of workgroup memory.
- **Pool.** Each certified candidate (complete replay set, no unknown
  region) takes one pool entry of 8 threads. All 24 entries of a round
  step through the levels together, with one barrier per level.
- **Decision.** The CPU's rule picks the smallest squared distance, then
  the smallest source, through three workgroup minima: the distance's
  high word, its low word, then the source. This is the same reduction as
  wave 10's.
- **Serial fallback.** Four serial workers replay the other undecided
  samples (an unknown region or an overflowing set). They run the CPU
  routine's stage machine through the same `ties_alu` call site.

The shipped per-sample kernel (HEAD) is unchanged. This wave changes no
code.

**Exactness.**

- **Schedule test.** `schedule_matches_the_interpreter_bit_for_bit` runs
  200 000 random cases of the schedule against the serial interpreter; it
  passed, as did `shader_constants_match_the_schedule`.
- **Screen results.** Every variant below returned per-run transforms
  bit-identical to the shipped kernel on Small, Medium and Huge, with
  19 / 11 / 11 iterations and ConvergedStep (`CRATER_SCREEN_RESULTS`
  dumps, `exactness/res-<scale>-<variant>.json`). That includes
  variants with the pool switched off, where every sample goes through
  the serial workers.
- **Rust tests.** With the dynamic-rounds kernel, every GPU test passed,
  natively and with `CRATER_GPU_LIMITS=webgpu-default` (`gates/`):
  - `gpu_point_to_plane_registration` 7 passed
  - `gpu_registration` 2 passed
  - `gpu_registration_batch` 5 passed
  - `gpu_registration_pipeline` 4 passed
  - `gpu_similarity_registration` 1 passed
  - `gpu_softf64` 1 passed

  The lib tests passed (578).
- **FXC.** The dx12 tests failed: FXC rejects that kernel (below).

**Method.**

- **Holds.** Same-lock-hold interleaved A/B, base / pool / pool / base, in
  GPU lock holds of 3 minutes or less.
- **Samples.** 500 samples per round and two rounds per run for ×1. For
  ×10, 200 samples per round, so its p99 is the second-largest of a
  round, not a 500-sample p99.
- **Pooling.** Each cell is the median of the round medians and the
  medians of the round p95 and p99. One-hit is the median of the runs'
  first calls.
- **Host load.** The 30-second CPU-load gate was not met in most holds:
  31–44% mean, from other agents' builds. The load at each step is in the
  `*.log` files. Medians agreed hold to hold within 0.02 ms, except in
  hold 1, which had host stalls (up to 0.13 ms higher, for both
  variants).
- **References.** The CPU and Trueform references and the matched-ratio
  rule are wave 10's (above). For ×10, CPU is the wave-9 matrix's
  cpu-only Small ×10 86.21 / 98.32 / 100.45 ms and Medium ×10 151.67 /
  243.20 / 243.20 ms. Trueform is `tf-plane-<scale>-x10.json`: Small
  33.108 / 34.795 / 34.795 ms, Medium 88.573 / 106.863 / 106.863 ms.
- **Huge's CPU ratios.** The CPU's Huge p95 and p99 (49.4 and 50.6 ms)
  come from a stalled round, so Huge's CPU p95 and p99 ratios overstate
  the GPU's lead.
- **Raw data.** Tables come from `table11.py` in
  results/2026-11-09-windows-w11-icp.
- **Host.** Windows 11, RTX 4090 (Vulkan), Ryzen 9 7950X.

| Case | Lane | Variant | One-hit ms | med / p95 / p99 ms | Median per hold | Change (med) | vs CPU (med, p95, p99) | vs Trueform (med, p95, p99) |
|---|---|---|---:|---|---|---:|---|---|
| Small ×1 (19 it) | gpu-only | shipped (per-sample lanes) | 2.81 | 2.11 / 2.17 / 2.77 | 2.10 / 2.11 / 2.11 |  | 3.3×, 3.9×, 3.5× | 1.6×, 1.7×, 1.4× |
|  | gpu-only | pool, dynamic rounds (rejected: FXC) | 2.56 | 1.76 / 1.82 / 2.15 | 1.76 / 1.76 / 1.76 | −17% | 3.9×, 4.7×, 4.6× | 1.9×, 2.0×, 1.7× |
|  | gpu-cpu | shipped | 2.83 | 2.12 / 2.18 / 2.82 | 2.12 |  | 3.3×, 3.9×, 3.5× | 1.6×, 1.7×, 1.3× |
|  | gpu-cpu | pool, dynamic rounds (rejected: FXC) | 2.53 | 1.77 / 1.83 / 2.24 | 1.77 | −16% | 3.9×, 4.6×, 4.4× | 1.9×, 2.0×, 1.7× |
| Medium ×1 (11 it) | gpu-only | shipped | 3.05 | 2.25 / 2.33 / 2.64 | 2.33 / 2.25 / 2.25 |  | 5.5×, 5.8×, 5.9× | 3.1×, 4.5×, 5.1× |
|  | gpu-only | pool, dynamic rounds (rejected: FXC) | 2.97 | 2.17 / 2.22 / 2.54 | 2.21 / 2.17 / 2.17 | −4% | 5.7×, 6.2×, 6.1× | 3.2×, 4.8×, 5.3× |
|  | gpu-cpu | shipped | 3.13 | 2.26 / 2.32 / 2.62 | 2.26 |  | 5.5×, 5.9×, 5.9× | 3.1×, 4.6×, 5.2× |
|  | gpu-cpu | pool, dynamic rounds (rejected: FXC) | 2.95 | 2.18 / 2.24 / 2.61 | 2.18 | −4% | 5.7×, 6.1×, 5.9× | 3.2×, 4.7×, 5.2× |
| Huge ×1 (11 it) | gpu-only | shipped | 3.99 | 2.83 / 2.90 / 3.21 | 2.96 / 2.83 / 2.83 |  | 8.4×, 17.1×, 15.7× | 2.1×, 2.4×, 2.3× |
|  | gpu-only | pool, dynamic rounds (rejected: FXC) | 3.79 | 2.80 / 2.89 / 3.23 | 2.86 / 2.80 / 2.80 | −1% | 8.4×, 17.1×, 15.6× | 2.2×, 2.4×, 2.3× |
|  | gpu-cpu | shipped | 3.94 | 2.84 / 2.91 / 3.05 | 2.84 |  | 8.3×, 17.0×, 16.6× | 2.1×, 2.4×, 2.4× |
|  | gpu-cpu | pool, dynamic rounds (rejected: FXC) | 3.76 | 2.81 / 2.87 / 3.21 | 2.81 | −1% | 8.4×, 17.2×, 15.8× | 2.1×, 2.4×, 2.3× |
| Small ×10 (19 it) | gpu-only | shipped | 22.90 | 20.53 / 22.29 / 22.98 | 20.53 |  | 4.2×, 4.4×, 4.4× | 1.6×, 1.6×, 1.5× |
|  | gpu-only | pool, dynamic rounds (rejected: FXC) | 19.29 | 17.08 / 18.87 / 19.51 | 17.08 | −17% | 5.0×, 5.2×, 5.1× | 1.9×, 1.8×, 1.8× |
|  | gpu-only, batch | shipped | 2.52 | 2.46 / 2.51 / 2.93 | 2.46 |  | 35.0×, 39.2×, 34.3× | 13.5×, 13.9×, 11.9× |
|  | gpu-only, batch | pool, dynamic rounds (rejected: FXC) | 2.09 | 2.06 / 2.09 / 2.46 | 2.06 | −16% | 41.8×, 46.9×, 40.9× | 16.1×, 16.6×, 14.2× |
| Medium ×10 (11 it) | gpu-only | shipped | 24.55 | 22.03 / 23.03 / 24.10 | 22.03 |  | 6.9×, 10.6×, 10.1× | 4.0×, 4.6×, 4.4× |
|  | gpu-only | pool, dynamic rounds (rejected: FXC) | 23.56 | 21.07 / 22.02 / 23.08 | 21.07 | −4% | 7.2×, 11.0×, 10.5× | 4.2×, 4.9×, 4.6× |
|  | gpu-only, batch | shipped | 6.48 | 6.46 / 6.52 / 7.34 | 6.46 |  | 23.5×, 37.3×, 33.1× | 13.7×, 16.4×, 14.6× |
|  | gpu-only, batch | pool, dynamic rounds (rejected: FXC) | 6.37 | 6.33 / 6.38 / 6.78 | 6.33 | −2% | 24.0×, 38.1×, 35.8× | 14.0×, 16.7×, 15.8× |

The rows come from these holds:

- ×1 gpu-only: `abf1`–`abf3` (three holds).
- ×1 gpu-cpu: `abg1`.
- ×10: `abx10`.
- Not run: Huge ×10, Giant ×1 and Giant ×10. Preparing them does not fit
  in a hold.

**Why it is rejected: FXC.** The fastest variant pools by dynamic rounds:
thread 0 lays the pool out in as many rounds as the sets fill, and a
workgroup with nothing to replay runs no rounds.

- **FXC error.** FXC (cs_5_1, the D3D12 path) rejects that kernel with
  X3663/X4026: a thread sync in varying flow control.
- **Cause.** In the first level, each serial worker runs its whole share
  in a loop that stops on per-thread data, and that loop sits inside the
  round loop, which has barriers. FXC also rejected the earlier
  fixed-two-round pool for the same reason.
- **Logs.** `fxc/` holds the HLSL logs. The kernel's HLSL was emitted with
  naga 30.0.1 (`fxc/hlsldump-main.rs`) and compiled with the Windows SDK
  `fxc.exe`.

**The FXC-legal version.** It was rebuilt as follows:

- The serial level runs in chunks of 128 steps.
- A workgroup-uniform "a serial worker still runs" flag ends the level.
- The key loops have constant bounds.
- A per-round pool map replaces the slot scan.

That version compiles and stays bit-identical on Small, Medium and Huge,
but loses the win (`abfx1`, one hold, same method):

| Case (gpu-only) | Shipped med / p95 / p99 ms | FXC-legal pool med / p95 / p99 ms | Change (med) | Pool vs CPU (med, p95, p99) | Pool vs Trueform (med, p95, p99) |
|---|---|---|---:|---|---|
| Small ×1 | 2.09 / 2.16 / 2.68 | 1.99 / 2.05 / 2.49 | −5% | 3.5×, 4.1×, 3.9× | 1.7×, 1.8×, 1.5× |
| Medium ×1 | 2.24 / 2.31 / 2.66 | 2.32 / 2.38 / 2.56 | +3% | 5.4×, 5.7×, 6.1× | 3.0×, 4.4×, 5.3× |
| Huge ×1 | 2.83 / 2.87 / 3.20 | 3.04 / 3.07 / 3.37 | +8% | 7.8×, 16.1×, 15.0× | 2.0×, 2.2×, 2.2× |

FXC also needed 555 s to compile it, against 85 s for the shipped kernel
(standalone `fxc.exe`, same flags, this host). With Medium and Huge slower
and a 6.5× compile cost on D3D12, it is not a clear win. The code is
reverted. Both kernels are kept as patches:

- `pool-dynamic-rounds-rejected.patch` (fast, FXC-illegal).
- `pool-fxc-legal-rejected.patch`.

**Other ideas rejected on the way.** Medians are gpu-only and come from
same-hold A/B holds (`ab1`, `var1`–`var11`).

- **Second `ties_alu` call site.** The first pool (28 entries, 2 serial
  workers) gave Small 2.09 → 1.89, Medium 2.25 → 2.46 (+9%) and Huge
  2.81 → 3.30 ms (+17%) (`ab1`).
  - Probes (`var3`–`var6`): adding a second `ties_alu` call site, even
    one that never runs, made the serial interpreter about 1.45× slower
    on Medium and 1.8× on Small. The probes were memory size, the barrier
    loop, and each soft-f64 routine alone. The add-and-mul pair triggers
    it; mul with div does not.
  - Every later variant keeps exactly one call site.
- **One serial worker per sample, one ALU site** (`var7`/`var8`). Huge
  4.60 ms (+63%).
- **Fixed two rounds, serial samples split by rank parity** (`var8`/`var9`).
  Huge 3.68 ms (+30%).
- **Fixed two rounds, serial workers splitting a sample's candidates**
  (`var10`/`var11`, "par"). Huge 3.48 ms (+23%), Small 1.86 ms (−11%).
- **Without the serial replay** (a diagnostic, not exact; `var9`/`var10`).
  Small 1.69, Medium 2.06, Huge 2.54 ms (−20%, −9%, −10%).
  - This is the pool's ceiling. All of the fixed-round variants' loss on
    Huge was samples overflowing the two rounds into the serial workers.
  - Dynamic rounds removed that overflow: Huge 3.47 → 2.79 ms in the same
    hold (`var11`).

**Instrumentation.** These counts are from one Huge run
(`instrumentation/stats-huge.err`):

- 2 439 samples needed a replay, with 5 056 candidates. Of these, 2 307
  sets held 2 candidates, and none overflowed.
- 6 candidates had an unknown region; the rest were edges and faces.
- Medium had 2 009 samples needing a replay, and Small 871.

So almost every replay fits the pool. The serial path exists only for
exactness. A kernel that passes FXC keeps the speed only if that rare
path does not cost the common one.

**What would make it shippable.** The serial fallback must run outside
any loop that holds barriers, without a second `ties_alu` call site.

- One option is a separate dispatch for the rare uncertified samples.
- Another is a schedule for the unknown-region routine, so every sample
  pools.

Both are open.

## Two-body replay diagnostic on WARP (2026-11-15, wave 14 resume): failed, held

**Imported into `dev` as documentation and raw evidence only** (2026-11-16
integration, from `gpu-w13/icp` `bbc0fabc`). The wave 12 pooled-replay
kernel (`e9ba8406` on that branch) is held and is **not on `dev`**, and
neither is its doc section: "the pooled replay above" below means that
section on `gpu-w13/icp`. Two of the open points at the end have moved
since: the cold preparation is integrated (next section), and the WARP
gate decision is recorded in the section after it.

Branch `gpu-w13/icp`. Raw data, scripts and logs:
results/2026-11-15-windows-w14r-icp.

**Status of wave 12.** The pooled replay above is **held, not shipped**: in
wave 13 `gpu_point_to_plane_registration_dx12` faulted on WARP (the D3D12
software adapter) in the first `queue.submit`, after every pipeline was
created. The same-hold Small gain (about -16.5%) has not been re-measured
since, and nothing in this section changes that.

**What was tested.** Wave 13 isolated the per-lane serial replay
(`tie_replay_lane`) in a scratch two-dispatch fixture with independent CPU
oracles for every output and register word. A replay with the candidate loop
removed (one guarded body) passed Vulkan, D3D12/FXC on the RTX 4090 and
WARP on a two-candidate fixture. The "two-body" shader generalizes it: two
guarded copies of the body when the set did not overflow and holds at most
16 candidates, and the original loop only for an overflow. This section
runs that shader at 8, 9 and 16 candidates on all three backends.

| Candidates | Vulkan, RTX 4090 | D3D12/FXC, RTX 4090 | D3D12/FXC, WARP |
|---:|---|---|---|
| 8 | pass, 1.753 s | pass, 83.676 s (pipeline 80.978 s) | **crash** `0xC0000374` in the first submit, after 96.871 s of pipeline creation |
| 9 | pass, 2.004 s (wave 13) | pass, 108.981 s (pipeline 105.959 s, wave 13) | **crash** `0xC0000005` in the first submit, after 197.857 s of pipeline creation |
| 16 | pass, 1.503 s | pass, 76.159 s (pipeline 73.594 s) | not run |

A pass is six ordered phases over three fresh-poison repeats, each with the
full 9,248-byte output and 75,808-byte storage digests equal to the CPU
oracle, exit code 0 and confirmed cleanup. All runs use WebGPU default
limits; the D3D12 runs select FXC explicitly and log the adapter.

**Findings.**

- **WARP crashes on the two-body shader.** Both WARP runs created both
  pipelines, printed `repeat 0 stage 0: submitting` and died before the
  submission returned: an access violation at 9 candidates, a heap
  corruption status at 8. No stage completed and no output was read. The
  seeds differ and the pipeline is the same, so the crash does not depend on
  the candidate data; 16 candidates on WARP was therefore not run. Windows
  logged no faulting module for these two processes (wave 13 recorded
  `d3d10warp.dll` 10.0.26100.9278 for the same symptom).
- **The checkpoint's command could not answer the question.** Run exactly
  as written, with its 135 s payload cap, the 9-candidate WARP run was
  stopped inside pipeline creation (incomplete, not a failure). The reruns
  above use the same executable, shader, oracles and parser with a 400 s cap.
- **FXC cost.** The two-body replay pipeline takes 74 to 106 s to create on
  the RTX 4090 and 97 to 198 s on WARP, against about 8 s for the one-body
  shader. Three inlined copies of the software-f64 interpreter (two bodies
  and the overflow loop) are the likely reason; that is not proven.
- **Hardware is correct at all three sizes.** 8 (first body only), 9 and 16
  (both bodies on every lane) match the CPU oracle bit for bit on Vulkan and
  on D3D12/FXC.

**Not qualified, on any backend.** An actual overflow (17, 65 and 129
candidates), UNKNOWN regions, the pooled path and the production
registration API (`gpu_point_to_plane_registration_dx12`, the ICP GPU tests
natively and with `CRATER_GPU_LIMITS=webgpu-default`). The diagnostic
executable accepts only 8, 9 or 16 candidates, and the line was stopped at
the WARP crash rather than extended.

**Decision.** The two-body replay is rejected as a production fix: it
crashes WARP, and its FXC time alone would be too long for a browser. No
production source was changed. The uncommitted working-tree changes of
wave 13 (64-thread groups, an 8-entry pool, a constant round bound, the
opt-in FXC hook) stay uncommitted and unqualified. No A/B was run.

**Open.**

- **The WARP gate has no recent passing reference.** In this document the
  last WARP completion of `gpu_point_to_plane_registration_dx12` is wave 8
  (32 minutes for both adapters); the exact-tie kernel did not finish in
  600 s on 2026-11-08, wave 10 was stopped after 89 minutes, and wave 12 did
  not run it. Whether WARP stays a release gate for this kernel is a
  project decision, not a measurement.
- **A fix that keeps one interpreter call site** would have to take the
  candidate loop out of the shader (one candidate per thread, the passes
  driven by an indirect dispatch count). Not designed in detail, not tried.
- **Cold preparation** (`gpu-w13/icp-prep-capacity`, `5c99547c`, 54.78 s to
  0.577 s at Giant with two samples per arm) is a CPU-only change and
  independent of this; it is still not integrated and still needs its
  library gates.

## Exact reservation of the CPU target tree (2026-11-15, wave 14 resume): cold preparation 49.3 s to 0.55 s at Giant

Branch `gpu-w14r/icp-prep`, from `origin/dev` `06097e14`. Raw data, scripts
and logs:
results/2026-11-15-windows-w14r-icp-prep.
The change is `5c99547c` of `gpu-w13/icp-prep-capacity`, cherry-picked
unchanged; ICP_PREP_CAPACITY_W13.md has its
derivation and the wave 13 evidence (two samples per build). This section
adds the measurements and gates it was waiting for. It is CPU code only: no
shader, no GPU code and no result changes.

**What changed.** `PreparedRegistrationSurface::new` builds the exact f64
closest-triangle tree of the target, splitting at the median until a node
holds at most 8 triangles.

- It reserved `2 * ceil(n / 8) - 1` nodes. That is the count for leaves
  packed to 8, but a median split leaves 4 to 8 triangles in a leaf, so the
  tree has more nodes.
- Every node past the reservation grew the vector by one node
  (`try_reserve_exact(1)`).
- The constructor now reserves the tree's exact node count
  (`registration_surface_node_capacity`, a closed form in checked
  arithmetic). The builder, its fallible growth path, the final storage and
  every result are unchanged.

**What cold preparation is, and who pays it.** It is one call of
`PreparedRegistrationSurface::new`. The cost is per construction, not per
process (second table). These entry points pay it:

- `PreparedRegistrationSurface::new` and `from_mesh_query`;
- the one-shot CPU registrations, on every call:
  `register_points_to_surface`, `register_mesh_to_surface`,
  `register_meshes_rigid`, `register_points_point_to_plane`,
  `register_meshes_point_to_plane`,
  `register_points_similarity_to_surface`,
  `register_mesh_similarity_to_surface` and `register_meshes_similarity`;
- in wasm, a mesh's first `icpPlane` call and `prepareCpu`. Not measured
  here: wasm has another allocator.

The lane is **cpu-only**. The gpu-only and gpu-cpu lanes never build this
tree: `prepare_mesh_query` and the `prepare_*_icp` calls take the mesh, not
the CPU surface. The `*_prepared` CPU calls reuse a surface. The screens
build one CPU surface per copy before the first lane, so a Giant cell spent
about 49 s per copy there, and that is why Giant ×10 was missing from every
matrix.

**Which sizes pay.** The old reservation is exact only within a few
triangles of 8 times a power of two (from 7 below to 1 above). The cost
grows with the missing nodes times the size of the node array.

| Target | Triangles | Old reservation, nodes | Nodes the tree has | One-node growths |
|---|---:|---:|---:|---:|
| Small | 960 | 239 | 255 | 16 |
| Medium | 30,400 | 7,599 | 8,191 | 592 |
| 192×97 sphere | 36,864 | 9,215 | 16,383 | 7,168 |
| Huge | 523,264 | 130,815 | 131,071 | 256 |
| 544×543 sphere | 589,696 | 147,423 | 261,887 | 114,464 |
| Giant | 2,651,904 | 662,975 | 1,048,575 | 385,600 |

The two spheres are not matrix sizes. They are the same ellipsoid fixture
at counts near 9 times a power of two, where the old reservation is
furthest off.

**One-hit: the first construction in a fresh process** (cpu-only lane
preparation; baseline is `origin/dev`, candidate is this branch; each
sample is its own process of `icp-prep-screen SCALE REPEATS [oneshot]`;
builds interleaved B C C B and C B B C in the same lock holds).

| Target (triangles) | Baseline one-hit ms: median (min to max), n | Candidate one-hit ms: median (min to max), n | Baseline / candidate |
|---|---:|---:|---:|
| Small (960) | 0.100 (0.091 to 0.153), 20 | 0.100 (0.091 to 0.145), 20 | 1.01× |
| Medium (30,400) | 3.611 (3.327 to 5.204), 20 | 3.403 (3.163 to 4.711), 20 | 1.06× |
| 192×97 sphere (36,864) | 5.656 (5.220 to 7.260), 10 | 4.373 (4.214 to 4.634), 10 | 1.29× |
| Huge (523,264) | 98.73 (83.79 to 125.5), 12 | 101.5 (76.83 to 108.5), 12 | 0.97× |
| 544×543 sphere (589,696) | 3,609 (3,400 to 4,117), 4 | 107.6 (96.51 to 118.6), 4 | 33.5× |
| Giant (2,651,904) | 49,333 (47,492 to 54,862), 7 | 550.9 (499.0 to 938.6), 8 | 89.6× |

**Later constructions in the same process, and the one-shot call**
(`register_points_point_to_plane`: prepare, then register 4096 samples).

| Target (triangles) | Baseline, later constructions: median / p95 ms, n | Candidate, later constructions: median / p95 ms, n | Baseline one-shot call: median ms, n | Candidate one-shot call: median ms, n |
|---|---:|---:|---:|---:|
| Small (960) | 0.070 / 0.100, 1000 | 0.079 / 0.121, 1000 | 7.542, 20 | 7.467, 20 |
| Medium (30,400) | 3.490 / 4.948, 600 | 3.279 / 5.068, 600 | 16.78, 20 | 16.91, 20 |
| 192×97 sphere (36,864) | 5.462 / 7.310, 200 | 4.351 / 4.932, 200 | 19.97, 10 | 17.56, 10 |
| Huge (523,264) | 97.29 / 124.7, 60 | 93.16 / 114.3, 60 | 123.0, 12 | 115.4, 12 |
| 544×543 sphere (589,696) | 3,589 / 4,006, 4 | 110.6 / 123.2, 4 | – | – |
| Giant (2,651,904) | – | – | 51,220, 1 | 781.5, 2 |

Findings:

- **Giant: 49.3 s to 0.55 s (90×).**
  Wave 13 measured 54.78 s to 0.577 s with two samples per build; the
  ratio stands with 7 baseline and 8 candidate samples.
- **The cost is per construction.** A later construction in the same
  process costs the same as the first (544×543 sphere), and the Giant
  one-shot call, the second construction of its process, took
  51.2 s before and 0.78 s after.
- **Among the matrix sizes only Giant paid seconds.** Medium is
  6% faster. Huge is within its spread: its count is near
  8 × 2^16, so only 256 nodes were missing.
- **Small: the first construction is unchanged, later ones cost 9 µs
  more.** Later constructions in one process take 0.079 ms instead of
  0.070 ms, in every process (per-process medians 0.070 to 0.116 ms against
  0.061 to 0.106 ms). The one-shot call does not show it. The cause was not
  investigated; one 16,320-byte reservation replaces a 15,296-byte one that
  grew 16 times.
- **Other counts paid too.** 589,696 triangles, a Huge-class mesh, took
  3.61 s and now takes 108 ms (34×).
  36,864 triangles, a Medium-class mesh, took 5.7 ms and now
  takes 4.4 ms.
- **Why it was slow.** The times fit one copy of the whole node array per
  4 KiB of growth: at Giant 6,025 pages of 55 MB on average. That is an
  inference from the numbers; the allocator was not instrumented.
- The Giant holds `prep-giant-1` to `-3` and `prep-giant-oneshot` ran while
  this branch's own two-job test build was compiling. `verify-state` ran
  before that build: 49.6 s and 0.62 s. Other agents' builds ran throughout
  (30-s CPU load before the holds: 19 to 85%).

**Steady state per call: same-hold A/B, three lanes.**
`point-to-plane-icp-gpu-screen SCALE COPIES SAMPLES 4096 5`, both builds in
one lock hold in B C C B order (Giant ×1: B C in one hold and C B in the
next, because the baseline prepares for 49 s). Each cell is the median over
the rounds (two per run) of the round's statistic. p99 is given only where a round has
500 samples. The one-hit is the lane's first call of a process.

| Case | Lane | Baseline: one-hit ms; med / p95 / p99 ms | Candidate: one-hit ms; med / p95 / p99 ms | Candidate / baseline (med, p95, p99) |
|---|---|---|---|---|
| Small ×1 (2 runs × 2 rounds × 500) | cpu-only | 6.520; 6.209 / 6.561 / 7.127 | 6.494; 6.177 / 6.735 / 7.352 | 0.995, 1.026, 1.032 |
|  | gpu-only | 2.120; 2.111 / 2.139 / 2.220 | 2.109; 2.107 / 2.151 / 2.259 | 0.998, 1.005, 1.018 |
|  | gpu-cpu | 8.512; 2.125 / 2.186 / 2.273 | 8.444; 2.122 / 2.187 / 2.268 | 0.998, 1.001, 0.998 |
| Medium ×1 (2 runs × 2 rounds × 500) | cpu-only | 10.23; 9.849 / 10.70 / 11.17 | 10.13; 9.807 / 10.81 / 11.24 | 0.996, 1.011, 1.007 |
|  | gpu-only | 2.259; 2.246 / 2.273 / 2.315 | 2.263; 2.252 / 2.274 / 2.343 | 1.003, 1.000, 1.012 |
|  | gpu-cpu | 8.629; 2.252 / 2.292 / 2.361 | 8.818; 2.261 / 2.297 / 2.355 | 1.004, 1.002, 0.998 |
| Huge ×1 (2 runs × 2 rounds × 500) | cpu-only | 15.07; 14.87 / 18.08 / 20.17 | 15.66; 15.24 / 18.44 / 19.68 | 1.025, 1.020, 0.976 |
|  | gpu-only | 2.828; 2.818 / 2.837 / 2.881 | 2.838; 2.816 / 2.842 / 2.897 | 0.999, 1.002, 1.006 |
|  | gpu-cpu | 15.76; 2.829 / 2.864 / 2.936 | 15.70; 2.828 / 2.868 / 2.957 | 1.000, 1.001, 1.007 |
| Giant ×1 (2 runs × 2 rounds × 200) | cpu-only | 39.20; 32.36 / 39.86 / – | 35.12; 35.75 / 45.85 / – | 1.105, 1.150, – |
|  | gpu-only | 3.580; 3.530 / 3.563 / – | 3.534; 3.527 / 3.562 / – | 0.999, 1.000, – |
|  | gpu-cpu | 49.47; 3.528 / 3.552 / – | 29.23; 3.544 / 3.602 / – | 1.004, 1.014, – |
| Small ×10 (2 runs × 2 rounds × 100) | cpu-only | 64.11; 62.58 / 65.35 / – | 64.41; 62.74 / 65.85 / – | 1.003, 1.008, – |
|  | gpu-only | 20.88; 20.52 / 22.14 / – | 20.77; 20.60 / 21.92 / – | 1.004, 0.990, – |
|  | gpu-cpu | 73.22; 20.63 / 22.54 / – | 73.64; 20.73 / 22.47 / – | 1.005, 0.997, – |
|  | gpu-only, batch | 2.468; 2.458 / 2.471 / – | 2.512; 2.457 / 2.491 / – | 1.000, 1.008, – |
|  | gpu-cpu, batch | 2.616; 2.482 / 2.524 / – | 2.555; 2.483 / 2.515 / – | 1.000, 0.996, – |
| Medium ×10 (2 runs × 2 rounds × 60) | cpu-only | 134.1; 111.7 / 126.5 / – | 117.7; 111.3 / 123.1 / – | 0.996, 0.973, – |
|  | gpu-only | 22.05; 22.05 / 23.28 / – | 22.02; 22.05 / 23.29 / – | 1.000, 1.001, – |
|  | gpu-cpu | 76.62; 22.15 / 23.29 / – | 79.44; 22.11 / 23.26 / – | 0.998, 0.999, – |
|  | gpu-only, batch | 6.998; 6.494 / 6.541 / – | 6.455; 6.483 / 6.543 / – | 0.998, 1.000, – |
|  | gpu-cpu, batch | 6.552; 6.520 / 6.557 / – | 6.541; 6.521 / 6.599 / – | 1.000, 1.006, – |
| Huge ×10 (2 runs × 2 rounds × 40) | cpu-only | 174.9; 193.8 / 235.8 / – | 208.7; 185.4 / 210.1 / – | 0.957, 0.891, – |
|  | gpu-only | 30.07; 29.61 / 30.53 / – | 29.37; 29.53 / 30.38 / – | 0.997, 0.995, – |
|  | gpu-cpu | 122.7; 29.67 / 30.75 / – | 131.8; 29.59 / 30.65 / – | 0.997, 0.997, – |
|  | gpu-only, batch | 8.681; 8.687 / 8.749 / – | 8.725; 8.700 / 8.773 / – | 1.001, 1.003, – |
|  | gpu-cpu, batch | 8.742; 8.727 / 8.817 / – | 8.708; 8.739 / 8.800 / – | 1.001, 0.998, – |
| Giant ×10 (1 run × 2 rounds × 20) | cpu-only | not run | 365.0; 391.6 / 470.8 / – | – |
|  | gpu-only | not run | 34.95; 34.70 / 35.52 / – | – |
|  | gpu-cpu | not run | 299.0; 34.83 / 35.73 / – | – |
|  | gpu-only, batch | not run | 12.76; 12.67 / 12.82 / – | – |
|  | gpu-cpu, batch | not run | 12.69; 12.69 / 12.78 / – | – |

**cpu-only lane, interleaved in one process** (diagnostic, hold
`steady-interleaved`). One process holds two trees of the same target: one
from the constructor, and one from the same builder started at the old
reservation. The registration calls alternate between them pair by pair,
and the order inside a pair alternates too. 16 threads, 4096 samples. The
two trees are bit-identical, so only the node array's allocation history
differs.

| Target | Pairs | Old reservation: med / p95 / p99 ms | Exact reservation: med / p95 / p99 ms | Exact / old (med, p95, p99) |
|---|---:|---|---|---|
| Small | 600 | 6.528 / 8.899 / 10.10 | 6.529 / 8.999 / 10.27 | 1.000, 1.011, 1.017 |
| Medium | 600 | 11.52 / 13.60 / 14.41 | 11.45 / 13.40 / 14.45 | 0.994, 0.985, 1.002 |
| Huge | 600 | 18.19 / 22.31 / 24.88 | 17.95 / 22.42 / 24.56 | 0.987, 1.005, 0.987 |
| Giant | 500 | 36.15 / 46.28 / 51.72 | 36.49 / 46.75 / 51.77 | 1.010, 1.010, 1.001 |

Findings:

- **No lane regressed.** The gpu-only and gpu-cpu lanes are within
  1.4% of the baseline at the median and p95 in every cell: they
  do not use the CPU tree.
- **cpu-only did not regress either.** Outside Giant ×1 its cells are between 4%
  faster and 3% slower at the median. Giant ×1 reads 10% slower in the
  three-lane table. No build effect was found; the cause of the
  candidate-first reading is not established. Over four holds the ratio
  was 1.00 and 0.94 where the baseline ran first, and 1.16 and 1.20 where
  the candidate ran first (`cpulane-giant-x1.json`; the fourth hold ran
  under 65% host load and its limit stopped the third process).
  Process-to-process variation of about ±10% fits those four holds as well
  as process order does. Interleaved in one process, the two trees are
  within 1.3% at the median and 1.7% at p95 and p99 at every size.
- **Giant ×10 is a new cell.** With the candidate the whole run, ten Giant
  surfaces prepared and five lanes timed, took 37.6 s. The baseline would
  prepare for about 8 minutes, longer than a hold, so it was not run. The
  batch lanes are 12.7 ms against 392 ms on the CPU.
- A Giant ×1 screen process took 77.6 s with the baseline and 22.0 s with
  the candidate (hold `steady-giant-x1-a`).

**Exactness.** The prepared structure and every result are identical.

- **Whole prepared state.** `icp-prep-screen` with
  `CRATER_PREP_STATE_HASH=1` hashes the `{:?}` text of the whole
  surface (triangles, normals, triangle order, every node, root; floats
  print as their shortest round-trip text). Baseline and candidate give the
  same SHA-256 at Small, Medium, Huge, 589,696 triangles and Giant (1.24 GB
  of text at Giant), and the same `acceleration_byte_size`
  (`verify-state/`).
- **Every closest-triangle decision.** The same runs hash the registration
  result with every final correspondence's triangle, barycentric weights
  and distance: equal at all five sizes, and equal in every timed run.
- **Old against new, directly.** The new library test
  `surface_constructor_equals_old_reservation_on_screen_fixtures` builds
  the Small and Medium targets through the public constructor and through
  the same builder started from the old reservation. It compares the root,
  the order, every node field, the closest triangle of every source point
  and the whole registration result bit for bit. Wave 13's
  `surface_capacity_preserves_tree_bits_order_and_projection` does the
  same on synthetic triangles with repeated centroids and degenerate faces.
- **GPU lanes.** Every screen run passed its own check (transform within
  1e-4 of the CPU's, same termination and iteration count), and the
  `CRATER_SCREEN_RESULTS` dumps of the gpu-cpu and gpu-only lanes are
  identical between the builds in every cell.

**Gates** (test binaries of `c20fac6c`; the later commits add only this
document and the results; logs in `gate-*`):

- The ICP GPU tests pass natively and with
  `CRATER_GPU_LIMITS=webgpu-default`:
  `gpu_point_to_plane_registration` 7, `gpu_registration` 2,
  `gpu_registration_batch` 5, `gpu_registration_pipeline` 4,
  `gpu_similarity_registration` 1, `gpu_softf64` 1.
- `gpu_point_to_plane_registration_dx12` passes on the RTX 4090's D3D12
  adapter (128.08 s): both scales match the CPU.
- `cargo test --release -p crater-mesh --lib`: 589 passed, 54 ignored (588
  before; the new test is the 589th).
- The CPU registration tests pass: `mesh_registration` 30,
  `mesh_similarity_registration` 19, `registration_modes` 6.
- Both wasm32 checks pass: `boolcompute --features gpu --release` and
  `crater-wasm`.

**Rejected or not tried.**

- Nothing was measured and reverted.
- **Not tried: the point-cloud tree** (`PreparedRegistrationPointCloud`).
  It reserves by the same packed-leaf formula with 16 points per leaf, and
  its builder grows the same way. It serves soft-kNN registration and the
  Chamfer metrics, not the lanes of this document, and it was not measured.
- **Not measured: wasm.** The site's cpu-only `icpPlane` builds the same
  tree on its first call.

## WARP as a gate for the D3D12 test: the record (2026-11-15, wave 14 resume)

`gpu_point_to_plane_registration_dx12` runs the registration on the
hardware D3D12 adapter and on WARP (`CRATER_DX12_TEST_BACKENDS`,
default `dx12,dx12-warp`). The kernel on `origin/dev` is the exact tie rule
of 2026-11-08: `gpu_registration.rs`, both registration shaders and the
test are byte-identical in `8d9fb254`, in wave 13's Stage A and on `dev`.

| Date (UTC) | Source | Adapter | Outcome | Evidence |
|---|---|---|---|---|
| 2026-11-07 | wave 2, before the exact tie rule | WARP | pass, 421.5 s | `scratch-w2-icp/warp.log` |
| 2026-11-07 | wave 2, before the exact tie rule | hardware and WARP | pass, 813.8 s | `scratch-w2-icp/dx12-exec.log` |
| 2026-11-08 | exact tie rule | hardware | pass, 105.7 s | `scratch-w4-p2p-ties/dx12-hw.log` |
| 2026-11-08 | exact tie rule | WARP | not finished at a 600 s limit | `scratch-w4-p2p-ties/dx12-warp.log` |
| 2026-11-08 | wave 8 | both | the log ends at the test's start line | `scratch-w8-icp/tests/gpu_point_to_plane_registration_dx12.log` |
| 2026-11-08 | wave 10 pooled variant (rejected) | WARP | stopped after 89 minutes | this document, wave 10 |
| 2026-11-09 | `6141a9e9`, shipped kernel | WARP | stopped at 601 s, no output | `results/2026-11-09-windows-w12-integration/run1-with-icp/p2p-dx12-warp-base-6141a9e9.log` |
| 2026-11-09 | wave 12 pooled kernel (held) | WARP | crashed, exit 139 after 231 s | `…/run1-with-icp/p2p-dx12-warp-head.log` |
| 2026-11-15 12:45 | Stage A `9da70550` (shipped kernel, this reservation change, Slice) | hardware | pass, 173.4 s | `scratch-w13-integration/stage-a-integration-runtime/20261115T124504.490594Z-pointplane-dx12-hardware` |
| 2026-11-15 12:50 | Stage A `9da70550` | WARP | **failed** at 218.2 s: `Registration(MissingTargetNormals)` from the run, before the scale 1 line | `…/20261115T125024.524806Z-pointplane-dx12-warp` |
| 2026-11-15 14:03 | `8d9fb254` test, shipped kernel, old reservation | WARP | stopped at the 1200 s cap, no output | `scratch-w13-integration/baseline-warp-control/runtime-pilot/20261115T140322.517485Z` |
| 2026-11-15 17:10 | both of the above | CPU only | the test's inputs, options and CPU reference are bit-identical | `scratch-w13-integration/pointplane-cpu-fixture-export/cpu-runtime/original-fixture-comparison-root-20261115-a.json` |

Paths starting with `scratch-` are under `C:/BoolComputeTrueformRunners`.

Facts:

- **The exact-tie kernel has no recorded WARP pass.** The last WARP passes
  are from 2026-11-07, on the kernel before the exact tie rule. The wave 10
  section quotes "32 minutes for both adapters" for wave 8; no log of it
  was found, and the wave 8 log stops at the test's first line.
- **Run to a cap, the shipped kernel has not finished on WARP**: 600 s,
  601 s and 1200 s on three days.
- **One WARP run returned a wrong result instead.** Stage A failed in
  218 s with `MissingTargetNormals`; the hardware adapter had passed five
  minutes earlier from the same build. The GPU preparation takes the mesh,
  the source points and the options, never the CPU surface, and those
  inputs are bit-identical to the baseline's. So the reservation change
  cannot reach that result through the data. Why that run differs from the
  baseline's timeout is not explained.
- **The hardware adapter passes on the shipped kernel in every recorded
  run**: 105.7 s (wave 4), 176.6 s and 234.1 s (wave 6), 173.4 s (Stage A)
  and 128.1 s today.

**No new WARP run.** One run capped at 10 minutes was prepared (this
branch's test with `CRATER_DX12_TEST_BACKENDS=dx12-warp`) and withdrawn
before it started. It had waited 17 minutes for the lock without getting
it, and a 10-minute run cannot tell a pass from the timeouts above, which
reach 20 minutes.

**Recommendation; the decision is the coordinator's.** Gate ICP on the
hardware D3D12 adapter. Keep WARP as a diagnostic with a time cap, outside
the gate, until two things exist:

- one recorded pass of the shipped kernel on WARP, at any duration;
- an explanation of Stage A's `MissingTargetNormals` result.

Until then the code already on `dev` cannot meet a WARP requirement, and a
WARP timeout says nothing about a candidate.

**Decision (coordinator, 2026-11-16).** The ICP gate is the hardware D3D12
adapter. WARP stays a time-capped diagnostic outside the gate until both
conditions above are met.

## Matrix (2026-11-08, three lanes and batches)

This is the earlier matrix (base build, before the pipelined submission).

The source is a deformed sphere's vertices, moved by a 6° rotation and a translation, registered back onto the sphere. Default options otherwise: at most 50 iterations, trim 0.9, Huber 0.05. Here the sphere is stretched to an ellipsoid with analytic vertex normals (vertex normals preferred); every cell stops on the step test.

Trueform: `tf::fit_icp_alignment` (0.9.17, the pinned build) on the same exported source and target (`CRATER_ICP_EXPORT`), 4096 samples, outlier proportion 0.1, the iteration count the CPU/GPU run took, one call per copy; a development screen, not certified evidence (its contract differs: no certified closest points, no trimmed selection or robust kernel).

Lanes (every cell runs all of them, both lane orders, worst GPU round vs best CPU round):
- **cpu-only:** the CPU registration with certified f64 closest points, 16 threads, per registration.
- **gpu-only:** `submit_resident()` + `wait()`; the clock stops at the completion fence with the pose in the state buffer. Every copy's run is submitted, then each is waited on.
- **gpu-cpu:** every copy's run submitted, then each `finish()`ed: the result on the host inside the clock.
- **gpu-only, batch / gpu-cpu, batch** (×10, rigid and point-to-plane): one batch of 10 registrations against the prepared mesh, resident or downloaded.

Every lane's last call must match the CPU transform within 1e-4 with the same termination and iteration count (resident lanes are downloaded after the clock for this check; `gpu_registration_batch` tests that batch results equal single runs bit for bit). Warmup at least 5 calls (fewer on slow cells) and 500 ms. Windows 11, RTX 4090 (Vulkan), Ryzen 9 7950X, host shared with other benchmark agents. 4096 samples (Small: all 482 vertices). Raw JSON: results/2026-11-08-windows-p2p-ties (`plane-*.json`, the shipped kernel with the exact tie rule, branch `gpu-w4/p2p-ties`); the Trueform cells are the 2026-11-07 runs ([results/2026-11-07-windows-icp](runs/2026-11-07-windows-icp), `tf-*.json`, same fixtures). Command: `point-to-plane-icp-gpu-screen SCALE COPIES SAMPLES 4096 WARMUPS`, each cell in its own GPU lock hold of 3 minutes at most. Giant ×10 is missing: preparing ten Giant surfaces on the CPU and the GPU takes longer than one hold. Its 2026-11-07 row (f32 tie choice) is in the git history. The 2026-11-07 matrix was measured on the f32-choice kernel before the exact tie rule; the rule costs 0.8–1.3 ms per single run (see Cost of exactness).

| Case | Outcome | Lane | One-hit ms | med / p95 / p99 ms | vs CPU (med, p95, p99) | vs Trueform 0.9.17 (med, p95, p99) |
|---|---|---|---:|---|---|---|
| Small ×1 | 482 samples, 19 it ConvergedStep | cpu-only | 6.55 | 6.29 / 8.90 / 9.83 | — | 0.5×, 0.4×, 0.4× |
|  |  | gpu-only | 2.41 | 2.37 / 2.50 / 2.51 | 2.7×, 3.6×, 3.9× | 1.4×, 1.5×, 1.5× |
|  |  | gpu-cpu | 3.45 | 2.38 / 2.40 / 2.44 | 2.6×, 3.7×, 4.0× | 1.4×, 1.5×, 1.5× |
| Medium ×1 | 4096 samples, 11 it ConvergedStep | cpu-only | 11.19 | 9.60 / 10.58 / 10.59 | — | 0.7×, 1.0×, 1.3× |
|  |  | gpu-only | 2.88 | 2.87 / 3.03 / 3.45 | 3.3×, 3.5×, 3.1× | 2.4×, 3.5×, 3.9× |
|  |  | gpu-cpu | 4.16 | 2.88 / 2.97 / 2.99 | 3.3×, 3.6×, 3.5× | 2.4×, 3.6×, 4.5× |
| Huge ×1 | 4096 samples, 11 it ConvergedStep | cpu-only | 16.29 | 13.33 / 14.41 / 14.54 | — | 0.5×, 0.5×, 0.5× |
|  |  | gpu-only | 3.99 | 3.54 / 3.62 / 3.64 | 3.8×, 4.0×, 4.0× | 1.7×, 1.9×, 2.0× |
|  |  | gpu-cpu | 4.69 | 3.68 / 3.82 / 3.95 | 3.6×, 3.8×, 3.7× | 1.6×, 1.8×, 1.9× |
| Giant ×1 | 4096 samples, 11 it ConvergedStep | cpu-only | 28.56 | 27.73 / 30.57 / 30.57 | — | 0.4×, 0.6×, 0.7× |
|  |  | gpu-only | 4.22 | 4.19 / 4.21 / 4.21 | 6.6×, 7.3×, 7.3× | 2.7×, 4.6×, 4.8× |
|  |  | gpu-cpu | 83.17 | 4.21 / 4.26 / 4.26 | 6.6×, 7.2×, 7.2× | 2.7×, 4.6×, 4.7× |
| Small ×10 | 482 samples, 19 it ConvergedStep | cpu-only | 62.24 | 62.08 / 65.59 / 65.59 | — | 0.5×, 0.5×, 0.5× |
|  |  | gpu-only | 21.05 | 21.06 / 21.25 / 21.25 | 2.9×, 3.1×, 3.1× | 1.6×, 1.6×, 1.6× |
|  |  | gpu-cpu | 23.64 | 21.16 / 21.25 / 21.25 | 2.9×, 3.1×, 3.1× | 1.6×, 1.6×, 1.6× |
|  |  | gpu-only, batch | 2.91 | 2.96 / 2.98 / 2.98 | 21.0×, 22.0×, 22.0× | 11.2×, 11.7×, 11.7× |
|  |  | gpu-cpu, batch | 3.06 | 2.94 / 2.96 / 2.96 | 21.1×, 22.2×, 22.2× | 11.3×, 11.8×, 11.8× |
| Medium ×10 | 4096 samples, 11 it ConvergedStep | cpu-only | 94.02 | 99.91 / 115.41 / 115.41 | — | 0.9×, 0.9×, 0.9× |
|  |  | gpu-only | 26.07 | 26.11 / 26.29 / 26.29 | 3.8×, 4.4×, 4.4× | 3.4×, 4.1×, 4.1× |
|  |  | gpu-cpu | 29.27 | 26.26 / 26.35 / 26.35 | 3.8×, 4.4×, 4.4× | 3.4×, 4.1×, 4.1× |
|  |  | gpu-only, batch | 12.20 | 12.20 / 12.42 / 12.42 | 8.2×, 9.3×, 9.3× | 7.3×, 8.6×, 8.6× |
|  |  | gpu-cpu, batch | 12.26 | 12.20 / 12.27 / 12.27 | 8.2×, 9.4×, 9.4× | 7.3×, 8.7×, 8.7× |
| Huge ×10 | 4096 samples, 11 it ConvergedStep | cpu-only | 154.76 | 148.88 / 153.89 / 153.89 | — | 0.4×, 0.6×, 0.6× |
|  |  | gpu-only | 34.21 | 34.16 / 34.22 / 34.22 | 4.4×, 4.5×, 4.5× | 1.8×, 2.6×, 2.6× |
|  |  | gpu-cpu | 100.97 | 34.32 / 34.46 / 34.46 | 4.3×, 4.5×, 4.5× | 1.8×, 2.6×, 2.6× |
|  |  | gpu-only, batch | 14.42 | 14.45 / 14.51 / 14.51 | 10.3×, 10.6×, 10.6× | 4.2×, 6.2×, 6.2× |
|  |  | gpu-cpu, batch | 14.55 | 14.49 / 14.54 / 14.54 | 10.3×, 10.6×, 10.6× | 4.2×, 6.2×, 6.2× |


Results:
- **vs CPU:** single runs are **2.6–7.3×** at the median, p95 and p99, and
  batches are **8–22×**. Small and Medium ×1 (2.6–4.0×) are latency-bound.
  Each of their 11–19 iterations is three dependent dispatches, and the
  exact tie rule adds the slowest sample's software binary64 replay to
  each one (about 75 µs on Medium). The CPU needs only 6–10 ms there.
  Giant ×1 is 6.6–7.3×.
- **vs Trueform:** single runs are **1.4–4.8×** and batches **4.2–12×**.
  Trueform has no exact tie rule and no trimmed robust selection.
- **Lanes:** gpu-only and gpu-cpu are within 0.2 ms of each other once
  warm. The gpu-cpu one-hit includes the first readback mapping, which
  costs up to about 100 ms (Giant ×1, Huge ×10).

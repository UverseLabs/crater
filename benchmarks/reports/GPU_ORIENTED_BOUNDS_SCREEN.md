# GPU oriented bounds (hull facet frames) vs CPU (2026-10-10, updated 2026-11-07)

> **Huge and Giant, three lanes (2026-11-08):** measured, every cell far above 5x in the `gpu-cpu` lane; see [Huge and Giant in three lanes](#huge-and-giant-in-three-lanes-2026-11-08-wave-9-branch-gpu-w9oriented-bounds).
>
> **Current state (2026-11-07):** the f32 screen is certified (bounds of the CPU volume replace the relative 1e-5 band); see [Certified screen](#certified-screen-2026-11-07-wave-3-branch-gpu-w3exactfilters).

## Current state (2026-11-07, branch `gpu-w2/measure`)

Changes since the 2026-10-10 matrix below (wave 1 and wave 2):
- **Frame pruning and cached screens (wave 1).** Frames whose conservative
  lower volume bound over a 1024-vertex hull subset exceeds the AABB/PCA
  volume times the band are dropped on the GPU; survivors are scored by one
  workgroup each, and only the selected frames are read back. The frames,
  their f32 layouts and the GPU buffers stay with the prepared set.
- **One-pass multi-frame exact finish (wave 2).** When 2 to 15 frames are
  near the best (typically 2 on these spheres), the CPU evaluates all of
  them exactly in ONE parallel pass over the points instead of one pass per
  frame (same scan and merge rules, so each box is bit-identical). A/B in one
  lock hold (GPU-lane medians, `ab-obb-multi-frame`): Huge x1 0.87-1.24 ->
  0.67-0.80 ms, Giant x1 2.30-3.72 -> 1.80-2.25 ms.
- **Review fixes.** The first selection readback copies only the 8 bytes
  per frame that the selection buffer holds (fewer than 4096 frames used to
  overrun it and poison the device); `select_frames` uses a 2-D indirect
  grid; a failed wait unmaps the readback and the cached screen is kept only
  after success; the exact finish honours `FacetFrameExecution::Serial`.
  New tests: pruned vs full selection (crate test, incl. < 4096 frames),
  hulls at the 2047/2048/2100-vertex pruning gate with `Serial` and `Auto`.

### Lanes

The result is an `OrientedBox` (15 f64 values plus witnesses) whose final
choice is made by the CPU's exact f64 evaluation of the near-best frames,
so it only exists in host memory:
- **gpu-only: N/A by contract.** The GPU part is a screen (f32 frame
  volumes and a few selected frame indices); there is no resident box to
  fence on, and a resident copy of a 200-byte result would be no faster.
- **gpu-cpu:** `PreparedOrientedBounds::bounds_gpu`, back to back, the box on
  the host inside the clock (the `gpu` lane of the screen).
- **cpu-only:** `PreparedOrientedBounds::bounds` (16 Rayon threads).

### Matrix (`oriented-bounds-gpu-screen SCALE COPIES SAMPLES [WARMUPS]`)

Same input as below (stretched, rotated, translated deformed sphere vertices,
default options). Small/Medium: both lanes, warmup >= 3 calls and 500 ms,
both lane orders, worse GPU round vs better CPU round, every last call equal
to the CPU box. Huge/Giant: GPU lane only (`OBB_GPU_REFERENCE=1`, the
reference is the first GPU call, whose equality with the CPU the tests and
the earlier CPU-referenced screens establish); one CPU call takes 3.5 s
(Huge) and 85.6 s (Giant) on this machine (2026-10-10 one-hit references),
so CPU / GPU there uses those one-hit values (x10 = 10 x one-hit). The GPU
one-hit is measured after a first call per copy built and cached the hull
and frames (review M6); the first call per process including the hull took
80 ms (Huge) and 362 ms (Giant). Samples: Small 100, Medium x1 100, Medium
x10 20, Huge x1 100, Huge x10 40, Giant x1 60, Giant x10 20. The 7950X was
saturated by other agents' builds (CPU lanes and GPU tails are noisy: Medium
CPU 36 ms here vs 16 ms on 2026-10-10). Raw JSON:
results/2026-11-07-windows-measure/oriented-bounds.

| Case | One-hit cpu-only / gpu-cpu ms | cpu-only med / p95 / p99 | gpu-cpu med / p95 / p99 | cpu-only / gpu-cpu (med, p95, p99) |
|---|---|---|---|---|
| Small x1 | 0.685 / 1.11 | 0.608 / 1.21 / 1.32 | 0.488 / 1.27 / 6.48 | 1.2x, 0.95x, 0.20x |
| Small x10 | 7.75 / 6.16 | 6.55 / 17.8 / 24.8 | 5.90 / 13.3 / 25.8 | 1.1x, 1.3x, 0.96x |
| Medium x1 | 34.9 / 46.1 | 35.9 / 53.9 / 61.2 | 0.733 / 0.785 / 0.808 | 49.0x, 68.7x, 75.8x |
| Medium x10 | 333 / 11.7 | 389 / 445 / 456 | 10.6 / 39.9 / 48.0 | 36.6x, 11.2x, 9.5x |
| Huge x1 | - / 1.22 | - | 0.749 / 6.32 / 12.3 | - |
| Huge x10 | - / 14.7 | - | 7.18 / 8.74 / 12.0 | - |
| Giant x1 | - / 2.16 | - | 2.13 / 2.72 / 3.29 | - |
| Giant x10 | - / 67.8 | - | 46.2 / 75.8 / 83.1 | - |

CPU / gpu-cpu with the 2026-10-10 CPU one-hit references: Huge x1 3494 /
0.75 = ~4700x (p99 12.3 ms: ~280x), Huge x10 34940 / 7.2 = ~4900x, Giant x1
85640 / 2.13 = ~40000x, Giant x10 856400 / 46 = ~18600x. Small stays on the
CPU path (below 2^24 frame x point projections), so both lanes are the same
code (ratios are noise). Every cell from Medium up is far above 5x in the
host-facing gpu-cpu lane.

**Competitor.** No competitor has a minimum-volume / hull-facet box:
Trueform 0.9.17 `obb_from` and MeshLib `PointAccumulator` are PCA boxes,
Manifold has none. Context only (not equivalent): Trueform PCA box
Small 0.007 ms (volume 18.74), Medium 0.063 ms (19.30), Huge 0.51 ms
(19.31), from `results/2026-10-21-windows-measure/trueform/obb-*.json`;
our minimum box is 3% smaller (Huge 18.75).

## Matrix of 2026-10-10 (before pruning, kept for history)

`PreparedOrientedBounds::bounds_gpu(method, &device)` and the one-shot
`oriented_bounds_gpu(points, method, &device)` (module `gpu_oriented_bounds`,
`gpu_oriented_bounds.wgsl`) return the same `OrientedBox` as `bounds` /
`oriented_bounds`, including volume, axes, extents, witnesses and
provenance.

## Method

`BoundsMethod::HullFacetFrames` scores every hull facet-edge frame (often
millions) by the box volume of the point set in that frame. The CPU projects
**every point** onto every frame, in f64.

The GPU path changes two things:
1. **Hull vertices only.** The projection extremes of a point set are
   attained at its hull vertices, so the GPU projects only those (relative to
   the CPU's anchor, in f32). One thread scores one frame, and each workgroup
   streams the hull vertices through shared memory in tiles of 256.
2. **Exact finish on the CPU.** Every frame whose f32 volume lies within a
   relative band of 1e-5 of the smallest (or of the AABB/PCA box) is
   evaluated exactly by the CPU's own `evaluate_frame` over every point. The
   CPU's total order (volume, surface area, axes, provenance) then picks the
   box. The band is more than 10× the f32 volume error (a few 1e-7), so no
   frame that the CPU would choose is screened out. Non-finite screens are always kept.

Fallbacks to the CPU, all with the identical result:
- AABB and PCA, which are already sub-millisecond;
- planar and lower-dimensional sets, where frames rank by footprint;
- fewer than 2^24 frame × point projections (Small), where a GPU round trip
  costs more. These reuse the frames already built.

The candidate limit and its error are unchanged, as is the wasm error for
`Parallel` execution.

## Tests

`tests/gpu_oriented_bounds.rs` requires `assert_eq!` on the whole
`OrientedBox` against the CPU for:
- deformed spheres with 8×4, 32×16, 160×96 and 256×256 segments, each raw
  and rotated, stretched and translated;
- a tilted cube;
- AABB and PCA methods;
- planar, collinear, single-point and empty sets;
- the candidate-limit error.

## Matrix (`oriented-bounds-gpu-screen SCALE COPIES SAMPLES [WARMUPS]`)

The input is a deformed sphere's vertices, stretched by (2.5, 0.8, 1),
rotated 0.7 rad about z and x, and translated, with default options. Each
prepared copy has its hull cached before timing.
- **CPU lane:** `bounds`, exact frame scoring (`Auto`: Rayon, 16 threads).
- **GPU lane:** `bounds_gpu`, per copy, with one submission and one volume
  readback.

Method:
- Warmup is at least 3 calls and 500 ms (fewer for slow cells).
- Both lane orders. Each cell compares the worst GPU round against the best
  CPU round.
- The last call of each lane must equal the CPU box.
- Huge ×10 and Giant: one CPU call takes 3.5 s and 85.6 s, so the CPU lane
  is the timed one-hit reference call (×10 for ten copies), compared
  against GPU p99.
- Windows 11, RTX 4090 (Vulkan), Ryzen 9 7950X.
- Raw JSON:
  results/2026-10-10-windows-oriented-bounds-gpu.

| Case | Points | First CPU / GPU ms | CPU med / p95 / p99 ms | GPU med / p95 / p99 ms | CPU / GPU (med, p95, p99) |
|---|---:|---|---|---|---|
| Small ×1 | 482 | 0.3 / 0.3 | 0.29 / 0.30 / 0.31 | 0.31 / 0.35 / 0.37 | 0.9×, 0.9×, 0.8× (both CPU) |
| Small ×10 | 482 | 2.9 / 3.1 | 2.96 / 3.08 / 3.23 | 3.05 / 3.24 / 3.41 | 1.0×, 1.0×, 0.9× (both CPU) |
| Medium ×1 | 15202 | 15.6 / 4.3 | 16.27 / 16.90 / 16.95 | 1.13 / 1.20 / 1.22 | 14.4×, 14.1×, 13.9× |
| Medium ×10 | 15202 | 161.6 / 21.1 | 166.18 / 171.63 / 173.04 | 14.07 / 15.64 / 16.00 | 11.8×, 11.0×, 10.8× |
| Huge ×1 | 261634 | 3479.9 / 27.4 | 3494.00 / 3526.43 / 3526.43 | 17.96 / 18.22 / 18.22 | 194.5×, 193.6×, 193.6× |
| Huge ×10 | 261634 | 35035 / 183.3 | 35035 (one-hit ×10) | 177.69 / 194.70 / 197.17 | 178× (vs GPU p99) |
| Giant ×1 | 1325954 | 85640 / 157.4 | 85640 (one-hit) | 120.95 / 129.74 / 135.25 | 633× (vs GPU p99) |
| Giant ×10 | 1325954 | 852232 / 1263.6 | 852232 (one-hit ×10) | 1244.93 / 1256.13 / 1256.13 | 678× (vs GPU p99) |

Results by size:
- **Medium:** 11–14× faster.
- **Huge:** about 190× faster (3.5 s to 18 ms).
- **Giant:** about 630× faster (86 s to 135 ms).
- **Small:** below the work threshold, so both lanes run the CPU path; the
  differences are noise.

Most of the gain is algorithmic: the GPU scores hull vertices instead of
every point. The CPU path is unchanged and keeps its exact scoring.

Every call creates its shader and pipeline (driver-cached); the first call
per process compiles them (4.3 ms vs 1.1 ms on Medium).

## Kept changes

| Change | Before | After |
|---|---|---|
| CPU fallback below 2^24 frame × point projections (Small) | 0.47 ms | 0.31 ms |
| Fallback reuses the built frames instead of rebuilding them | 0.33 ms | 0.31 ms |

This is a development screen, not certified competitor evidence.

## Certified screen (2026-11-07, wave 3, branch `gpu-w3/exactfilters`)

The audit (row 37) found that the relative 1e-5 band could screen out the
CPU's frame: f32 projection errors are absolute (about 2^-24 times the
offset from the anchor), so on thin boxes far from the anchor they reach
percents of a thin extent. The band is replaced by certified bounds:

- **Per-frame bounds of the CPU volume.** An f32 projection over the hull
  offsets errs by at most about 5 * 2^-24 * |offset| (the rounded offset
  and axis, three products and two sums), and the CPU's binary64 one by far
  less. Each f32 extent is widened by `slack` = 12 * 2^-24 times the
  largest hull offset (plus 2^-118 for flushed subnormals) and by 2^-20
  relative for the subtraction; the products are widened by 2^-20 relative
  in any evaluation order. That gives a lower and an upper bound of the
  CPU's volume for every frame (`volume_bounds` in the shader).
- **Selection.** The CPU evaluates exactly every frame whose lower bound is
  at most the smallest upper bound and the AABB/PCA volume. A frame of the
  smallest CPU volume always qualifies (its lower bound is at most its
  volume, which is at most every frame's upper bound), so the CPU's total
  order (volume, surface area, axes, provenance) picks the same box. The
  pruned path keeps its subset lower bound, now with the same certified
  widening, and the host applies the same rule to the survivors, so both
  paths select the same frames.
- **Recheck rate.** `PreparedOrientedBounds::gpu_screen_selection` (hidden,
  for screens) returns the candidate and selected frame counts; the screen
  JSON reports them.

Tests: the existing equality tests (`tests/gpu_oriented_bounds.rs` and the
crate's pruned-vs-full selection test) plus `thin_far_sets_match_cpu`:
3,000- and 5,000-point sets stretched to aspect ratios up to 1e4 (for
example 1000 x 1000 x 0.01 at an offset of 5,000) and rotated, each box
equal to the CPU's. Run on Vulkan and hardware D3D12, at native limits and
with `CRATER_GPU_LIMITS=webgpu-default`.

### Three-lane re-measure of the exact path (2026-11-07, RTX 4090, Vulkan)

Lanes: `cpu-only` is `PreparedOrientedBounds::bounds`; `gpu-cpu` is `bounds_gpu` (the box is chosen by the CPU's exact evaluation of the selected frames, so the result is always on the host; there is no `gpu-only` lane). Medium and below stay on the CPU path.

| Case | Lane | One-hit ms | Median ms | p95 ms | p99 ms | Per call ms | vs `cpu-only` (med) |
|---|---|---|---|---|---|---|---|
| Small x1 | `cpu-only` | 0.617 | 0.474 | 0.743 | 0.820 | 0.474 | - |
| Small x1 | `gpu-cpu` | 0.706 | 0.284 | 0.501 | 0.704 | 0.284 | 1.7x |
| Small x10 | `cpu-only` | 5.866 | 4.744 | 5.819 | 6.131 | 0.474 | - |
| Small x10 | `gpu-cpu` | 2.968 | 3.127 | 7.745 | 11.5 | 0.313 | 1.5x |
| Medium x1 | `cpu-only` | 33.3 | 35.9 | 40.5 | 45.9 | 35.9 | - |
| Medium x1 | `gpu-cpu` | 55.3 | 0.801 | 1.059 | 1.321 | 0.801 | 44.8x |
| Medium x10 | `cpu-only` | 351.4 | 363.7 | 392.4 | 401.1 | 36.4 | - |
| Medium x10 | `gpu-cpu` | 18.2 | 10.5 | 14.1 | 18.3 | 1.046 | 34.8x |
| Huge x1 | `gpu-cpu` | 1.219 | 1.082 | 6.865 | 9.521 | 1.082 | - |
| Huge x10 | `gpu-cpu` | 10.9 | 11.1 | 33.4 | 60.9 | 1.114 | - |
| Giant x1 | `gpu-cpu` | 2.118 | 1.869 | 4.172 | 5.322 | 1.869 | - |
| Giant x10 | `gpu-cpu` | 61.6 | 20.3 | 36.2 | 38.7 | 2.035 | - |

Selected frames:

- Small: CPU path (below the GPU work threshold)
- Medium: 2 of 5286 frames evaluated exactly on the CPU
- Huge: 2 of 61680 frames evaluated exactly on the CPU
- Giant: 2 of 285378 frames evaluated exactly on the CPU

Raw JSON: results/2026-11-07-windows-exactfilters (`old-*` files are the wave-2 f32 builds in the same holds). The 7950X was shared with other agents' builds, so CPU lanes and GPU tails are noisy.

## Huge and Giant in three lanes (2026-11-08, wave 9, branch `gpu-w9/oriented-bounds`)

This section fills the four cells that had only estimates (scorecard row 24):
Huge and Giant, x1 and x10. No library code changed. The screen
(`oriented-bounds-gpu-screen`) gained the options that minute-long CPU cells
need:

- `OBB_REFERENCE_OUT` / `OBB_REFERENCE_IN` store the CPU box's `Debug` text
  and require it in a later process. `Debug` prints f64 values as shortest
  round-trip decimals, so equal text means bit-equal values (including -0.0
  and the witnesses). The GPU holds use the first GPU call as their
  reference, check that reference bit for bit against the CPU box from the
  separate CPU process, and compare every lane's last call by `==` and by
  `Debug` text.
- `OBB_ROUNDS=1` runs one lane order only. `WARMUPS = 0` gives the CPU
  one-hit plus SAMPLES calls.
- The `screen` lane times `gpu_screen_selection` alone (the GPU screen plus
  the selection readback, without the exact CPU finish). It is for profiling
  only.
- `max_ms` and `count` are added to the distribution.

**Lanes.**
- **`gpu-only`: N/A by contract.** The box is chosen by the CPU's exact f64
  evaluation of the selected frames, so it exists only on the host (see
  [Lanes](#lanes)). The `screen` row is the GPU part's cost, for reference.
- **`gpu-cpu`:** `PreparedOrientedBounds::bounds_gpu`, called back to back,
  with the box on the host inside the clock. Hull and frames are cached by a
  first call per copy. "Cold" is the first call of the process, which
  includes building the hull and frames and compiling the pipelines.
- **`cpu-only`:** `PreparedOrientedBounds::bounds` with 16 Rayon threads.
  The one-hit includes building the hull and frames.

**Conditions.** RTX 4090 on Vulkan, 7950X. CPU samples are capped and
timed outside the GPU lock: Huge x1 is the one-hit plus 3 calls, and Giant
x1 is the one-hit plus 1 call (each Giant call took about 5 minutes). The x10
CPU cells are 10 times the x1 values, because ten x10 calls would exceed
40 s (Huge) or 45 minutes (Giant).

The machine was saturated by other agents throughout. The load gate (below
50%) rarely passed in its 2-minute window. CPU load read 82-100% during the
runs, and the loads are logged in `cpu.log` and `gpu-*.log`. As a result:
- the CPU lane ran about 3x slower than the 2026-10-10 references on an
  idler machine (Huge 3.5 s and Giant 85.6 s per call);
- the GPU lane's CPU finish, and its tails, ran slower than on 2026-11-07.

Both sets of numbers are reported, and the ratios use only this run's
numbers.

GPU lanes ran in three lock holds:
- Huge (`h2`) and Giant (`g1`): 500 samples per x1 round in both lane
  orders, 150 samples for Huge x10, 120 for Giant x10 (one order each);
- an earlier hold (`h1`, first binary without `max_ms`): Huge x1 again;
  its Huge x10 cell timed out at 500 samples.

For x10 the "p99" is the second-largest sample, so `max` is given as well.

| Case | Lane | One-hit ms | Median ms | p95 ms | p99 ms | max ms | Samples |
|---|---|---|---|---|---|---|---|
| Huge x1 | `cpu-only` | 15,765 (cold) | 9,762 | 11,938 (max) | 11,938 (max) | 11,938 | 3 |
| Huge x1 | `gpu-cpu` | 714 cold; 3.38 / 7.30 cached | 6.70 / 4.44 | 82.5 / 99.8 | 144 / 203 | 520 | 500 + 500 |
| Huge x1 | screen only (profile) | 1.52 / 0.72 | 0.666 / 0.662 | 6.63 / 2.97 | 21.9 / 23.7 | 95.5 | 500 + 500 |
| Huge x10 | `cpu-only` (10 x x1) | ~157,650 | ~97,620 | ~119,380 | ~119,380 | - | extrapolated |
| Huge x10 | `gpu-cpu` | 49.6 cached | 57.9 | 124 | 193 | 250 | 150 |
| Huge x10 | screen only (profile) | 9.10 | 8.44 | 44.7 | 74.2 | 83.5 | 150 |
| Giant x1 | `cpu-only` | 331,733 (cold) | 294,247 | 294,247 (max) | 294,247 (max) | 294,247 | 1 |
| Giant x1 | `gpu-cpu` | 775 cold; 4.57 / 1.97 cached | 3.48 / 3.82 | 29.6 / 17.1 | 70.6 / 78.1 | 117 | 500 + 500 |
| Giant x1 | screen only (profile) | 0.97 / 0.83 | 0.842 / 0.852 | 4.08 / 2.08 | 12.6 / 10.9 | 72.7 | 500 + 500 |
| Giant x10 | `cpu-only` (10 x x1) | ~3,317,000 | ~2,942,000 | ~2,942,000 | ~2,942,000 | - | extrapolated |
| Giant x10 | `gpu-cpu` | 328 cached | 196 | 444 | 550 | 807 | 120 |
| Giant x10 | screen only (profile) | 81.6 | 17.2 | 53.0 | 88.1 | 88.7 | 120 |

`a / b` gives the two lane orders. For the ratios, the slower GPU round is
divided into the CPU value.

| Case | `gpu-cpu` vs `cpu-only` (median, p95, p99) | Cold one-hit ratio | vs competitor | 5x |
|---|---|---|---|---|
| Huge x1 | 1,457x, 120x, 59x | 22x (15,765 / 714) | none has the feature | yes |
| Huge x10 | 1,686x, 962x, 619x | - | none has the feature | yes |
| Giant x1 | 77,000x, 9,900x, 3,770x | 428x (331,733 / 775) | none has the feature | yes |
| Giant x10 | 15,000x, 6,600x, 5,350x | - | none has the feature | yes |

The CPU p95/p99 here are the maximum of only 3 (Huge) or 1 (Giant)
samples, so the tail ratios are conservative order-of-magnitude values.

**Exactness.** The CPU reference box was written by the `cpu-only` process
(`huge.ref`, `giant.ref`). Every GPU process required its first GPU box to
equal that box bit for bit (`reference_bit_checked_against_cpu: true`). It
also required the last call of every `gpu-cpu` round to equal the box by
`==` and by `Debug` text, on every copy (`last_call_bit_equal: true`). The
screen selects 2 of 61,680 frames (Huge) and 2 of 285,378 frames (Giant)
for the exact finish. The GPU tests (`tests/gpu_oriented_bounds.rs`, 5
tests) pass natively and with `CRATER_GPU_LIMITS=webgpu-default`.

**Competitor.** None has the feature: Trueform 0.9.17 `obb_from` and
MeshLib `PointAccumulator` are PCA boxes, and Manifold has none. See the
2026-11-07 note above for Trueform's PCA timings as context.

**Profile: where the `gpu-cpu` time goes under load.** The GPU screen (the
`screen` row) takes 0.66 ms (Huge) and 0.85 ms (Giant) median. The rest of
the `gpu-cpu` call is the exact f64 finish on the CPU: one Rayon pass over
all 261,634 or 1,325,954 points for the 2 selected frames. On 2026-11-07
the whole `gpu-cpu` call took 0.67-1.08 ms (Huge), so the finish took well
under 1 ms. On today's saturated 7950X the finish takes 2.6-6 ms median
(the `gpu-cpu` median minus the screen median), and its p95/p99 reach
30-200 ms, because some of the 16 Rayon workers are preempted for whole
Windows scheduler quanta.

A probe in the same hold with `RAYON_NUM_THREADS=1` (Huge x1, `gpu-cpu`,
300 samples) gave:

| Finish | Median ms | p95 ms | p99 ms |
|---|---|---|---|
| Serial | 3.96 | 34.5 | 61.8 |
| 16 threads | 4.44-6.70 | 82.5-99.8 | 144-203 |

So under saturation the serial finish has much shorter tails.

**Rejected or deferred (no code change kept):**
- **A serial or capped-thread finish.** On an idle machine the parallel
  one-pass finish was the measured win (wave 2: Huge x1 0.87-1.24 ->
  0.67-0.80 ms). Its loss here is only machine contention. No idle-machine
  A/B was possible in this run, and every cell already exceeds 5x by two to
  four orders of magnitude. Not changed.
- **A certified point prefilter for the finish** (scan only chunks whose
  bounded projection can reach the current extreme, as branch-and-bound).
  It would make the finish nearly independent of the point count. It needs
  a rigorous f64 rounding bound per chunk so that ties keep the
  smallest-index witness. It was not attempted in this wave, because no
  cell misses 5x and the gain would be in tail latency under load only.
- **Restricting the exact finish to hull vertices.** Rejected for
  exactness: a coplanar non-vertex point's rounded f64 projection can tie
  or exceed a vertex's, which changes the extent or the witness.

Raw JSON, logs, the reference boxes and the run scripts:
results/2026-11-08-windows-oriented-bounds.

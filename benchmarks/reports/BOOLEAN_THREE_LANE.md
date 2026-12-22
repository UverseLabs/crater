# Robust surface Boolean: three-lane benchmark (2026-11-07)

Crater's mesh Boolean (`BooleanAlgorithm::Surface`, the robust f64-contact
surface Boolean) in the three mandatory lanes, against Trueform 0.9.17,
MeshLib and Manifold, for Difference, Union and Intersection, one pair per
call (×1) and ten duplicated pairs per call (×10), Small to Giant.

This is the **robust** surface Boolean, not an exact-arithmetic Boolean: it
uses f64 epsilon contacts, f32 output and tolerance welds (see
`C:/BoolComputeTrueformRunners/reviews/exactness-audit.md`, items B1-B4). The
Field/SDF Boolean (`BooleanAlgorithm::Field`) is approximate and is never
measured here; the harness refuses any result whose diagnostics are not
`Surface` and non-approximate.

## Summary

**Speed (Difference, medians, fixed 30,400-triangle cutter).** Crater's
three lanes against the best competitor of each case (Trueform from Huge up,
MeshLib below):

| Case | cpu-only | gpu-cpu (bake) | gpu-only | best competitor | cpu-only / gpu-cpu / gpu-only vs best |
|---|---:|---:|---:|---|---|
| Small ×1 | 6.01 ms | 5.87 ms | 5.28 ms | MeshLib 5.67 ms | 0.94x / 0.96x / 1.07x |
| Medium ×1 | 8.63 ms | 4.97 ms | 4.45 ms | MeshLib 9.68 ms | 1.12x / 1.95x / 2.18x |
| Huge ×1 | 14.05 ms | 10.23 ms | 7.07 ms | Trueform 27.50 ms | 1.96x / 2.69x / 3.89x |
| Giant ×1 | 26.67 ms | 22.05 ms | 12.33 ms | Trueform 70.41 ms | 2.64x / 3.19x / 5.71x |
| Small ×10 | 69.8 ms | 71.8 ms | 94.4 ms | MeshLib 57.6 ms | 0.83x / 0.80x / 0.61x |
| Medium ×10 | 105.7 ms | 66.8 ms | 56.2 ms | MeshLib 76.9 ms | 0.73x / 1.15x / 1.37x |
| Huge ×10 | 110.7 ms | 108.4 ms | 89.7 ms | Trueform 266.2 ms | 2.41x / 2.46x / 2.97x |
| Giant ×10 | 333.1 ms | 217.4 ms | 160.6 ms | Trueform 928.2 ms | 2.79x / 4.27x / 5.78x |

With the **scaled cutter** (both operands grow) Crater keeps a 2.2-3.3x
median lead from Huge up (Giant ×1: 51.7 / 43.6 / 43.6 ms against Trueform
125.9 ms) and loses at Small, where the case has only 1,920 triangles and
MeshLib takes 0.76 ms against Crater's 1.8-2.0 ms. With the fixed cutter
Crater is at parity at Small ×1 (0.94-1.07x), loses at Small ×10 (all
lanes) and, on the CPU lane, at Medium ×10 against MeshLib. The GPU
lanes pay off from Medium up; at Small ×10 `gpu-only` is the slowest Crater
lane.

**Validity: Crater does not always return a closed manifold.** The full-pose
validation (every pose every Crater job computed, output mesh through
`Mesh::topology_report`) finds output meshes with one to four non-manifold
edges (never boundary edges, orientation conflicts or degenerate triangles)
on 0-1.1% of the poses of each fixed-cutter case (Difference: Small 0.10%,
Medium 1.13%, Huge 0.49%, Giant 0.57%) and on 9.7% (Huge) and 31% (Giant)
of the scaled-cutter Difference poses. The per-pose
`diagnostics.output` report misses almost all of them (it flagged one pose,
337 of the Giant scaled case, where the mesh has two non-manifold edges).
The failures are deterministic (the same pose fails with and without
temporal reuse) and depend on the triangulation (rotating the cutter's
triangle corners moves them). Trueform, MeshLib and Manifold returned a
closed output on every pose of every case they ran. Cells with any
non-closed Crater output are marked **NO** in the tables and "(invalid
outputs)" in the site summaries; the timings stay in the tables because the
work done is the same, but they are not timings of a valid result.

**GPU preview vs CPU.** `gpu-cpu` (bake) returns the identical mesh as
`cpu-only` on every pose (triangle count and volume). The `gpu-only` preview
differs from `cpu-only` by 2 to 48 triangles (at most 7.3e-5 relative) on
some poses of every Huge and Giant cell, which is the deferred-cleanup
difference that `GPU_BOOLEAN_THREE_LANES.md` tolerates (≤ 0.01%) and
`gpu-w3/exactbool` is fixing; every such cell is flagged **NONZERO** in the
`worst_triangle_delta_vs_cpu` columns. Its CPU materialization always has the
preview's triangle count, and volumes agree with `cpu-only` to 7.5e-10.

**Volumes.** Every engine agrees with Crater `cpu-only` on identical poses
to better than 2e-7 relative (competitors 2e-9 to 1.8e-7, `gpu-cpu` to
2e-16, `gpu-only` to 7.5e-10), and V(A∪B) + V(A∩B) = V(A) + V(B) holds per
pose for every engine to 4.1e-8 (inclusion-exclusion table).

**Union and Intersection** (fixed cutter) follow the Difference pattern:
parity at Small ×1 (0.91-1.00x the best competitor), losses at Small ×10
(0.63-0.94x) and on the CPU lane at Medium (0.68-0.94x) while the GPU lanes
win at Medium (1.05-1.74x), and 2.05-3.85x from Huge ×1 up (Huge ×10:
1.90-2.63x). Giant ×10 Union/Intersection was measured for Crater only.
Non-closed Crater outputs occur there too (table below).

**For the site:** the lead row (Giant ×1, fixed cutter: 26.67 / 22.05 /
12.33 ms against Trueform 70.41 ms) is a measured speed, but 1 of the 204
Giant ×1 poses (7 of 1,230 Giant poses) gives a non-closed mesh, so the
cell carries "(invalid outputs)". `summary.json` marks this in
`site.manifest_lead_measurement.outputs_validated`; no page should claim
that every output is a closed manifold.

## Lanes

| Lane | Crater call | Clock covers | Result |
|---|---|---|---|
| 1 `cpu-only` | `Engine::boolean_instances`, `Backend::Cpu` | the whole call | closed mesh in host memory |
| 2 `gpu-cpu` (bake variant) | `GpuEngine::boolean_instances_blocking`, `Backend::Gpu` (`surface_boolean_gpu_plan_bake`) | GPU candidate pairs, CPU plan bake, validated host mesh; calls back to back | closed mesh in host memory |
| 3 `gpu-only` | `GpuEngine::prepare_surface_preview_instances_blocking` + `device.poll(Wait)` | until the completion fence | render buffers resident on the GPU |

**Which `gpu-cpu` variant:** this document measures the **bake** variant
(GPU candidate pairs, then the CPU bakes the cut plan into a validated mesh
in host memory, the same code path an application gets from
`boolean_instances_blocking`). The **preview readback** variant (GPU preview,
then `readback_surface_preview` downloads the resident buffers) is measured
in `benchmarks/GPU_BOOLEAN_THREE_LANES.md` on `gpu-w2/sweepB` (188e4815);
`readback_surface_preview` is not on this document's base commit.

`gpu-only` is checked after the clock: the resident preview's triangle count
is read for every pose, and audited calls (the one-hit, about ten measured
calls and the last call) are materialized on the CPU
(`materialize_surface_preview_blocking`) for topology and volume.

Competitors are CPU libraries; their call time is the sum of each Boolean's
`operation_ms` + `export_ms` (native output conversion) over the copies of a
call, as reported by the Open Boolean Benchmark runners. Geometry checks run
after their clocks too.

## Workload

- Operand A: `deformed_sphere(1.0, segs, rings)`, Small 32×16, Medium
  160×96, Huge 512×512, Giant 1152×1152.
- Operand B, two cases, labelled in every table:
  - **fixed 30,400-triangle cutter**: `uv_sphere(0.82, 160, 96)` at every
    size; only A grows (input 31,360 / 60,800 / 553,664 / 2,682,304
    triangles). This matches the cutter of
    `GPU_BOOLEAN_THREE_LANES.md`.
  - **scaled cutter, both operands grow**: `uv_sphere(0.82, segs, rings)` on
    A's own grid. Difference only. At Medium A's grid is the fixed cutter's
    grid, so the scaled Medium case is the fixed one (tables repeat it).
- Moving pose: copy j of call k uses pose index i = 1 + k·copies + j and the
  cutter translation `resident_translation((0.55, 0.08, 0), 1 + ((i-1)·8) mod
  4095, 4095)`. The cycle is fixed, so pose i is identical for every engine
  and lane and volumes compare pose by pose; no pose repeats within a run.
  Competitors get the same poses as `rhs_translation_delta` relative to the
  baked cutter.
- Schedule per job: call 0 = one-hit (first Boolean after the separately
  reported input preparation, cold for the process), then W unrecorded
  warmups, then N measured calls. Statistics: median, p95, p99 by nearest
  rank over the N measured calls. Crater lanes: N = 200 except Giant ×10
  (fixed 120, scaled 54), Huge/Giant ×10 Union and Intersection (100 and
  60). Competitors: N = 200 from Small to Huge ×1; fewer where their runners'
  untimed output validation (0.3-5.5 s per Boolean at Huge and Giant) would
  not fit one lock hold: Huge ×10 13-19, Giant ×1 24-26, Giant ×10 1,
  scaled Huge ×1 39-67, scaled Huge ×10 2-4, scaled Giant ×1 6-9, scaled
  Giant ×10 1, and for Union/Intersection at Huge/Giant 10-20 (×1) and 2-5
  (Huge ×10); Giant ×10 Union/Intersection has no competitor run. The `n`
  column of every table gives the exact count; with n < 20, p95 and p99 are
  the maximum, and with n = 1 every statistic is that one call.
- No result caches: the harness aborts on any surface materialized-result or
  preview-plan cache hit; competitor runners report no final-output cache.

**Temporal reuse.** Crater keeps the previous pose's classification
(`surface_motion_state` on the CPU engine, per-scene motion state on the
GPU) and reuses it when the next pose of the same operands only moves a
little, which is what an interactive moving-cutter stream does. The main
tables include this reuse. The **control** table at the end defeats it
(calls alternate between two fingerprint-distinct copies of the cutter, GPU
lanes run with `CRATER_SURFACE_INCREMENTAL_CLASSIFICATION=0`) so the
cost without reuse is visible. Competitors have no such reuse.

## Protocol and machine

- AMD Ryzen 9 7950X, NVIDIA GeForce RTX 4090 (Vulkan; host link PCIe Gen1
  x16, about 3.3 GB/s readback), Windows 11, mimalloc in the Crater
  harness.
- Every timed process (Crater lanes and competitors alike) ran inside the
  shared GPU timing lock with the FAIRNESS protocol (owner `boolbench`,
  `gpu-bench.next` honoured, holds of at most 165 s, at least 92 s between
  holds). The jobs of one case (all lanes and competitors of a
  size/copies/op cell) ran in the same hold where they fit, so they share
  machine conditions.
- Machine load: about ten agents were compiling and running tests on the
  same machine. A first attempt at 100% CPU load (nine `rustc`) slowed the
  Small CPU lane twentyfold (128 ms instead of 6 ms) and was discarded.
  Every segment then waited, outside the lock, for at most 6-7 `rustc`
  processes and at most 85-90% CPU load (two samples) before queueing for
  the lock; `raw/segments.jsonl` records the `rustc` count and CPU load of
  every hold. Over the 37 holds that ran jobs: `rustc` at hold
  start 0-8 (median 2), CPU load before queueing 64-90% (median 82%),
  longest hold 152 s. The load is still not zero, so
  absolute times carry some noise (the Huge ×1 Trueform and MeshLib p95/p99
  spikes are such interference); engines of one case ran in the same hold
  where they fit.
- The untimed full-pose validation (`validate.py`, below-normal priority,
  `RAYON_NUM_THREADS=2`) ran outside the lock between 23:06 and 23:24,
  partly while later Union/Intersection segments were timed.
- Builds: Crater `boolean-three-lane-screen` release (`--offline`,
  `CARGO_BUILD_JOBS=2`); Trueform 0.9.17 (source 2c2c6b09, isolated copy,
  `benchmarks/adapters/trueform-boolean`, MSVC Release, TBB); MeshLib main
  9009f675 (v3.1.3.429+, includes the exact-only degeneracy fix inside
  `operation_ms`); Manifold master 0d9abcd (reports 3.5.1, oneTBB).

Rerun (A/B against another commit): build `boolean-three-lane-screen` from
that commit, then
`python benchmarks/scripts/boolean-three-lane/boolbench.py plan --schedule S`
and `... run --plan P --out DIR --crater-bin PATH`, then
`assemble.py --raw DIR ...`. `--only crater-` reruns only the Crater lanes;
competitor results are reusable for the same fixtures and poses.

## Reconciliation with `GPU_BOOLEAN_THREE_LANES.md` (gpu-w2/sweepB, 188e4815)

- Cutter: that document's Giant uses the fixed 30,400-triangle cutter, as
  this document's "fixed" tables do. This document adds the "scaled cutter"
  case where both operands grow; every table names its cutter.
- Triangle counts: that document tolerates up to 0.01% triangle-count
  difference between the GPU preview and the CPU. Here
  `worst_triangle_delta_vs_cpu` is recorded per cell for both GPU lanes over
  every pose and every nonzero value is flagged; `gpu-cpu` (bake) is always
  0, `gpu-only` is nonzero from Huge up (largest 7.3e-5 relative, inside
  that tolerance).
- `gpu-cpu` variant: this document measures the **bake** variant; that
  document's `gpu-cpu` is the preview readback (`readback_surface_preview`)
  and its `gpu-cpu-bake` corresponds to this lane.
- Competitors: that document compares with Trueform 0.7.0 only; this one
  with Trueform 0.9.17, MeshLib and Manifold.

## Files

- `benchmarks/results/2026-11-07-windows-boolean-three-lane-cc71ce8/`:
  `raw/` (one JSON + log per job: Crater samples, per-pose volumes and
  triangle counts, audits, provenance; competitor per-Boolean timings and
  untimed geometry), `raw/segments.jsonl` (lock holds, `rustc` count, CPU
  load), `run.log`, `plan.json` and `estimates.json` (the job list as run),
  `validation.json` and `validate.log` (every non-closed Crater output of
  the full-pose validation), `summary.json` (schema
  `crater-boolean-three-lane-summary-1`, includes the `site` object with
  locators for `site/data/manifest.mjs`). The directory is named after the
  harness commit the run started on; jobs from 22:41 on used the binary of
  9edac710, which only records non-closed outputs instead of aborting (the
  timed code is unchanged; every raw file carries its binary SHA-256).
- Harness: `crates/crater-bench/src/bin/boolean-three-lane-screen.rs`,
  `benchmarks/scripts/boolean-three-lane/{boolbench,assemble,validate}.py`,
  `benchmarks/adapters/trueform-boolean/`.

## Results

Generated by `assemble.py` from the raw files; everything below is regenerated on every run.

<!-- BEGIN GENERATED -->
<!-- Generated by benchmarks/scripts/boolean-three-lane/assemble.py from benchmarks/results/2026-11-07-windows-boolean-three-lane-cc71ce8/raw -->

### Difference ×1, fixed 30,400-triangle cutter (ms per call; 1 pair per call)

Input triangles per pair: Small 31,360, Medium 60,800, Huge 553,664, Giant 2,682,304.


| Case | Engine / lane | one-hit | median | p95 | p99 | n | valid | vs CPU (one-hit / med / p95 / p99) | vs best competitor (one-hit / med / p95 / p99) |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| Small ×1 | 1 `cpu-only` (CPU, mesh in host memory) | 11.30 | 6.011 | 8.694 | 9.906 | 200 | yes |  | 1.44x / 0.94x / 0.90x / 1.14x |
| Small ×1 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 8.152 | 5.873 | 8.205 | 9.573 | 200 | yes | 1.39x / 1.02x / 1.06x / 1.03x | 2.00x / 0.96x / 0.95x / 1.18x |
| Small ×1 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 8.798 | 5.284 | 5.857 | 6.100 | 200 | yes | 1.28x / 1.14x / 1.48x / 1.62x | 1.85x / 1.07x / 1.33x / 1.85x |
| Small ×1 | Trueform 0.9.17 | 19.98 | 9.983 | 13.94 | 18.74 | 200 | yes |  |  |
| Small ×1 | MeshLib 9009f675 | 17.21 | 5.665 | 7.785 | 11.27 | 200 | yes |  |  |
| Small ×1 | Manifold 0d9abcd | 16.26 | 12.04 | 16.81 | 19.99 | 200 | yes |  |  |
| Medium ×1 | 1 `cpu-only` (CPU, mesh in host memory) | 13.15 | 8.634 | 10.16 | 10.41 | 200 | **NO** (3 of 204 output meshes non-closed) |  | 1.18x / 1.12x / 1.33x / 1.46x |
| Medium ×1 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 8.151 | 4.968 | 5.626 | 6.376 | 200 | **NO** (3 of 204 output meshes non-closed) | 1.61x / 1.74x / 1.81x / 1.63x | 1.90x / 1.95x / 2.39x / 2.38x |
| Medium ×1 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 9.299 | 4.446 | 5.184 | 5.543 | 200 | yes | 1.41x / 1.94x / 1.96x / 1.88x | 1.67x / 2.18x / 2.60x / 2.74x |
| Medium ×1 | Trueform 0.9.17 | 24.59 | 15.40 | 24.64 | 32.93 | 200 | yes |  |  |
| Medium ×1 | MeshLib 9009f675 | 15.51 | 9.682 | 13.47 | 15.16 | 200 | yes |  |  |
| Medium ×1 | Manifold 0d9abcd | 33.67 | 21.61 | 30.21 | 33.76 | 200 | yes |  |  |
| Huge ×1 | 1 `cpu-only` (CPU, mesh in host memory) | 22.21 | 14.05 | 17.60 | 20.65 | 200 | **NO** (2 of 204 output meshes non-closed) |  | 1.36x / 1.96x / 8.28x / 8.40x |
| Huge ×1 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 16.00 | 10.23 | 14.10 | 15.74 | 200 | **NO** (2 of 204 output meshes non-closed) | 1.39x / 1.37x / 1.25x / 1.31x | 1.89x / 2.69x / 10.33x / 11.01x |
| Huge ×1 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 11.15 | 7.065 | 8.940 | 9.979 | 200 | yes | 1.99x / 1.99x / 1.97x / 2.07x | 2.71x / 3.89x / 16.29x / 17.38x |
| Huge ×1 | Trueform 0.9.17 | 30.23 | 27.50 | 265.3 | 346.3 | 200 | yes |  |  |
| Huge ×1 | MeshLib 9009f675 | 72.35 | 47.85 | 338.5 | 414.7 | 200 | yes |  |  |
| Huge ×1 | Manifold 0d9abcd | 160.2 | 112.2 | 145.6 | 173.4 | 200 | yes |  |  |
| Giant ×1 | 1 `cpu-only` (CPU, mesh in host memory) | 37.48 | 26.67 | 30.60 | 46.03 | 200 | **NO** (1 of 204 output meshes non-closed) |  | 1.99x / 2.64x / 2.54x / 1.71x |
| Giant ×1 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 36.41 | 22.05 | 31.43 | 39.65 | 200 | **NO** (1 of 204 output meshes non-closed) | 1.03x / 1.21x / 0.97x / 1.16x | 2.05x / 3.19x / 2.47x / 1.99x |
| Giant ×1 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 31.55 | 12.33 | 16.37 | 26.55 | 200 | yes | 1.19x / 2.16x / 1.87x / 1.73x | 2.36x / 5.71x / 4.74x / 2.97x |
| Giant ×1 | Trueform 0.9.17 | 74.52 | 70.41 | 77.59 | 78.85 | 24 | yes |  |  |
| Giant ×1 | MeshLib 9009f675 | 407.9 | 203.3 | 223.5 | 249.2 | 25 | yes |  |  |
| Giant ×1 | Manifold 0d9abcd | 548.1 | 503.1 | 680.4 | 717.8 | 26 | yes |  |  |

#### Difference ×1, fixed 30,400-triangle cutter: Crater lane speedup over each competitor (competitor ms / Crater ms; one-hit / median / p95 / p99; below 1.00x Crater loses)

| Case | Crater lane | vs Trueform | vs MeshLib | vs Manifold |
|---|---|---|---|---|
| Small ×1 | cpu-only | 1.77x / 1.66x / 1.60x / 1.89x | 1.52x / 0.94x / 0.90x / 1.14x | 1.44x / 2.00x / 1.93x / 2.02x |
| Small ×1 | gpu-cpu | 2.45x / 1.70x / 1.70x / 1.96x | 2.11x / 0.96x / 0.95x / 1.18x | 2.00x / 2.05x / 2.05x / 2.09x |
| Small ×1 | gpu-only | 2.27x / 1.89x / 2.38x / 3.07x | 1.96x / 1.07x / 1.33x / 1.85x | 1.85x / 2.28x / 2.87x / 3.28x |
| Medium ×1 | cpu-only | 1.87x / 1.78x / 2.43x / 3.16x | 1.18x / 1.12x / 1.33x / 1.46x | 2.56x / 2.50x / 2.97x / 3.24x |
| Medium ×1 | gpu-cpu | 3.02x / 3.10x / 4.38x / 5.16x | 1.90x / 1.95x / 2.39x / 2.38x | 4.13x / 4.35x / 5.37x / 5.29x |
| Medium ×1 | gpu-only | 2.64x / 3.46x / 4.75x / 5.94x | 1.67x / 2.18x / 2.60x / 2.74x | 3.62x / 4.86x / 5.83x / 6.09x |
| Huge ×1 | cpu-only | 1.36x / 1.96x / 15.08x / 16.77x | 3.26x / 3.41x / 19.24x / 20.09x | 7.21x / 7.99x / 8.28x / 8.40x |
| Huge ×1 | gpu-cpu | 1.89x / 2.69x / 18.81x / 22.00x | 4.52x / 4.68x / 24.00x / 26.34x | 10.01x / 10.96x / 10.33x / 11.01x |
| Huge ×1 | gpu-only | 2.71x / 3.89x / 29.68x / 34.70x | 6.49x / 6.77x / 37.87x / 41.56x | 14.37x / 15.88x / 16.29x / 17.38x |
| Giant ×1 | cpu-only | 1.99x / 2.64x / 2.54x / 1.71x | 10.88x / 7.63x / 7.31x / 5.41x | 14.62x / 18.87x / 22.24x / 15.59x |
| Giant ×1 | gpu-cpu | 2.05x / 3.19x / 2.47x / 1.99x | 11.20x / 9.22x / 7.11x / 6.28x | 15.05x / 22.81x / 21.65x / 18.10x |
| Giant ×1 | gpu-only | 2.36x / 5.71x / 4.74x / 2.97x | 12.93x / 16.49x / 13.65x / 9.38x | 17.37x / 40.80x / 41.56x / 27.03x |

### Difference ×10, fixed 30,400-triangle cutter (ms per call; 10 pairs per call)

Input triangles per pair: Small 31,360, Medium 60,800, Huge 553,664, Giant 2,682,304.


| Case | Engine / lane | one-hit | median | p95 | p99 | n | valid | vs CPU (one-hit / med / p95 / p99) | vs best competitor (one-hit / med / p95 / p99) |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| Small ×10 | 1 `cpu-only` (CPU, mesh in host memory) | 113.4 | 69.81 | 102.4 | 111.4 | 200 | **NO** (2 of 2030 output meshes non-closed) |  | 0.57x / 0.83x / 1.37x / 1.92x |
| Small ×10 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 65.90 | 71.78 | 103.0 | 116.3 | 200 | **NO** (2 of 2030 output meshes non-closed) | 1.72x / 0.97x / 0.99x / 0.96x | 0.99x / 0.80x / 1.36x / 1.84x |
| Small ×10 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 67.59 | 94.38 | 114.0 | 119.7 | 200 | yes | 1.68x / 0.74x / 0.90x / 0.93x | 0.96x / 0.61x / 1.23x / 1.79x |
| Small ×10 | Trueform 0.9.17 | 100.6 | 109.0 | 140.2 | 214.1 | 200 | yes |  |  |
| Small ×10 | MeshLib 9009f675 | 65.12 | 57.62 | 199.5 | 257.6 | 200 | yes |  |  |
| Small ×10 | Manifold 0d9abcd | 167.6 | 138.8 | 197.1 | 247.6 | 200 | yes |  |  |
| Medium ×10 | 1 `cpu-only` (CPU, mesh in host memory) | 103.2 | 105.7 | 126.8 | 138.2 | 200 | **NO** (23 of 2030 output meshes non-closed) |  | 0.90x / 0.73x / 0.71x / 0.74x |
| Medium ×10 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 70.60 | 66.83 | 76.61 | 81.69 | 200 | **NO** (23 of 2030 output meshes non-closed) | 1.46x / 1.58x / 1.66x / 1.69x | 1.31x / 1.15x / 1.18x / 1.24x |
| Medium ×10 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 52.16 | 56.24 | 66.13 | 70.05 | 200 | yes | 1.98x / 1.88x / 1.92x / 1.97x | 1.77x / 1.37x / 1.37x / 1.45x |
| Medium ×10 | Trueform 0.9.17 | 193.7 | 205.0 | 301.2 | 348.9 | 200 | yes |  |  |
| Medium ×10 | MeshLib 9009f675 | 92.49 | 76.92 | 90.38 | 101.6 | 200 | yes |  |  |
| Medium ×10 | Manifold 0d9abcd | 261.3 | 201.5 | 249.3 | 281.1 | 200 | yes |  |  |
| Huge ×10 | 1 `cpu-only` (CPU, mesh in host memory) | 194.5 | 110.7 | 128.5 | 153.9 | 200 | **NO** (10 of 2030 output meshes non-closed) |  | 1.57x / 2.41x / 2.28x / 1.91x |
| Huge ×10 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 105.5 | 108.4 | 125.8 | 137.9 | 200 | **NO** (10 of 2030 output meshes non-closed) | 1.84x / 1.02x / 1.02x / 1.12x | 2.88x / 2.46x / 2.33x / 2.13x |
| Huge ×10 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 72.03 | 89.66 | 103.0 | 114.9 | 200 | yes | 2.70x / 1.23x / 1.25x / 1.34x | 4.23x / 2.97x / 2.85x / 2.55x |
| Huge ×10 | Trueform 0.9.17 | 304.4 | 266.2 | 293.3 | 293.3 | 13 | yes |  |  |
| Huge ×10 | MeshLib 9009f675 | 471.1 | 441.0 | 470.8 | 470.8 | 19 | yes |  |  |
| Huge ×10 | Manifold 0d9abcd | 1108.8 | 1053.0 | 1131.7 | 1131.7 | 14 | yes |  |  |
| Giant ×10 | 1 `cpu-only` (CPU, mesh in host memory) | 360.3 | 333.1 | 436.2 | 511.2 | 120 | **NO** (7 of 1230 output meshes non-closed) |  | 2.19x / 2.79x / 2.13x / 1.82x |
| Giant ×10 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 226.6 | 217.4 | 270.7 | 299.8 | 120 | **NO** (7 of 1230 output meshes non-closed) | 1.59x / 1.53x / 1.61x / 1.71x | 3.48x / 4.27x / 3.43x / 3.10x |
| Giant ×10 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 148.1 | 160.6 | 206.9 | 269.8 | 120 | yes | 2.43x / 2.07x / 2.11x / 1.89x | 5.32x / 5.78x / 4.49x / 3.44x |
| Giant ×10 | Trueform 0.9.17 | 787.9 | 928.2 | 928.2 | 928.2 | 1 | yes |  |  |
| Giant ×10 | MeshLib 9009f675 | 2045.3 | 1730.6 | 1730.6 | 1730.6 | 1 | yes |  |  |
| Giant ×10 | Manifold 0d9abcd | 4304.2 | 4303.7 | 4303.7 | 4303.7 | 1 | yes |  |  |

#### Difference ×10, fixed 30,400-triangle cutter: Crater lane speedup over each competitor (competitor ms / Crater ms; one-hit / median / p95 / p99; below 1.00x Crater loses)

| Case | Crater lane | vs Trueform | vs MeshLib | vs Manifold |
|---|---|---|---|---|
| Small ×10 | cpu-only | 0.89x / 1.56x / 1.37x / 1.92x | 0.57x / 0.83x / 1.95x / 2.31x | 1.48x / 1.99x / 1.93x / 2.22x |
| Small ×10 | gpu-cpu | 1.53x / 1.52x / 1.36x / 1.84x | 0.99x / 0.80x / 1.94x / 2.21x | 2.54x / 1.93x / 1.91x / 2.13x |
| Small ×10 | gpu-only | 1.49x / 1.15x / 1.23x / 1.79x | 0.96x / 0.61x / 1.75x / 2.15x | 2.48x / 1.47x / 1.73x / 2.07x |
| Medium ×10 | cpu-only | 1.88x / 1.94x / 2.38x / 2.53x | 0.90x / 0.73x / 0.71x / 0.74x | 2.53x / 1.91x / 1.97x / 2.03x |
| Medium ×10 | gpu-cpu | 2.74x / 3.07x / 3.93x / 4.27x | 1.31x / 1.15x / 1.18x / 1.24x | 3.70x / 3.02x / 3.25x / 3.44x |
| Medium ×10 | gpu-only | 3.71x / 3.65x / 4.56x / 4.98x | 1.77x / 1.37x / 1.37x / 1.45x | 5.01x / 3.58x / 3.77x / 4.01x |
| Huge ×10 | cpu-only | 1.57x / 2.41x / 2.28x / 1.91x | 2.42x / 3.98x / 3.66x / 3.06x | 5.70x / 9.51x / 8.81x / 7.35x |
| Huge ×10 | gpu-cpu | 2.88x / 2.46x / 2.33x / 2.13x | 4.46x / 4.07x / 3.74x / 3.41x | 10.51x / 9.71x / 8.99x / 8.20x |
| Huge ×10 | gpu-only | 4.23x / 2.97x / 2.85x / 2.55x | 6.54x / 4.92x / 4.57x / 4.10x | 15.39x / 11.74x / 10.98x / 9.85x |
| Giant ×10 | cpu-only | 2.19x / 2.79x / 2.13x / 1.82x | 5.68x / 5.20x / 3.97x / 3.39x | 11.95x / 12.92x / 9.87x / 8.42x |
| Giant ×10 | gpu-cpu | 3.48x / 4.27x / 3.43x / 3.10x | 9.03x / 7.96x / 6.39x / 5.77x | 18.99x / 19.80x / 15.90x / 14.36x |
| Giant ×10 | gpu-only | 5.32x / 5.78x / 4.49x / 3.44x | 13.81x / 10.77x / 8.37x / 6.41x | 29.06x / 26.79x / 20.80x / 15.95x |

### Union ×1, fixed 30,400-triangle cutter (ms per call; 1 pair per call)

Input triangles per pair: Small 31,360, Medium 60,800, Huge 553,664, Giant 2,682,304.


| Case | Engine / lane | one-hit | median | p95 | p99 | n | valid | vs CPU (one-hit / med / p95 / p99) | vs best competitor (one-hit / med / p95 / p99) |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| Small ×1 | 1 `cpu-only` (CPU, mesh in host memory) | 7.534 | 5.399 | 6.128 | 6.783 | 200 | yes |  | 1.17x / 1.00x / 1.06x / 1.06x |
| Small ×1 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 7.588 | 5.622 | 6.387 | 6.901 | 200 | yes | 0.99x / 0.96x / 0.96x / 0.98x | 1.16x / 0.96x / 1.01x / 1.04x |
| Small ×1 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 8.366 | 5.443 | 6.147 | 6.544 | 200 | yes | 0.90x / 0.99x / 1.00x / 1.04x | 1.05x / 1.00x / 1.05x / 1.10x |
| Small ×1 | Trueform 0.9.17 | 11.91 | 9.559 | 12.50 | 18.57 | 200 | yes |  |  |
| Small ×1 | MeshLib 9009f675 | 8.824 | 5.420 | 6.467 | 7.171 | 200 | yes |  |  |
| Small ×1 | Manifold 0d9abcd | 13.33 | 13.13 | 15.31 | 16.63 | 200 | yes |  |  |
| Medium ×1 | 1 `cpu-only` (CPU, mesh in host memory) | 11.96 | 7.900 | 8.748 | 9.124 | 200 | **NO** (2 of 204 output meshes non-closed) |  | 0.95x / 0.94x / 1.01x / 1.08x |
| Medium ×1 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 8.267 | 4.546 | 5.052 | 5.348 | 200 | **NO** (2 of 204 output meshes non-closed) | 1.45x / 1.74x / 1.73x / 1.71x | 1.37x / 1.63x / 1.76x / 1.85x |
| Medium ×1 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 9.765 | 4.258 | 9.978 | 12.68 | 200 | **NO** (1 of 12 audited meshes non-closed) | 1.22x / 1.86x / 0.88x / 0.72x | 1.16x / 1.74x / 0.89x / 0.78x |
| Medium ×1 | Trueform 0.9.17 | 15.48 | 11.41 | 13.60 | 15.84 | 200 | yes |  |  |
| Medium ×1 | MeshLib 9009f675 | 11.30 | 7.390 | 8.877 | 9.877 | 200 | yes |  |  |
| Medium ×1 | Manifold 0d9abcd | 20.63 | 19.54 | 26.39 | 30.93 | 200 | yes |  |  |
| Huge ×1 | 1 `cpu-only` (CPU, mesh in host memory) | 15.42 | 10.72 | 13.80 | 15.32 | 200 | yes |  | 1.79x / 2.16x / 2.13x / 1.93x |
| Huge ×1 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 15.98 | 9.103 | 10.71 | 11.60 | 200 | yes | 0.96x / 1.18x / 1.29x / 1.32x | 1.72x / 2.54x / 2.75x / 2.55x |
| Huge ×1 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 10.63 | 7.627 | 8.873 | 9.530 | 200 | yes | 1.45x / 1.41x / 1.56x / 1.61x | 2.59x / 3.03x / 3.32x / 3.10x |
| Huge ×1 | Trueform 0.9.17 | 27.52 | 23.13 | 29.43 | 29.55 | 20 | yes |  |  |
| Huge ×1 | MeshLib 9009f675 | 67.48 | 42.32 | 49.98 | 70.07 | 20 | yes |  |  |
| Huge ×1 | Manifold 0d9abcd | 105.3 | 105.5 | 115.7 | 119.3 | 20 | yes |  |  |
| Giant ×1 | 1 `cpu-only` (CPU, mesh in host memory) | 46.83 | 30.77 | 37.27 | 52.24 | 200 | yes |  | 1.75x / 2.05x / 2.14x / 1.53x |
| Giant ×1 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 35.32 | 24.82 | 28.83 | 38.40 | 200 | yes | 1.33x / 1.24x / 1.29x / 1.36x | 2.32x / 2.55x / 2.77x / 2.08x |
| Giant ×1 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 34.83 | 16.42 | 20.42 | 29.97 | 200 | yes | 1.34x / 1.87x / 1.83x / 1.74x | 2.35x / 3.85x / 3.91x / 2.66x |
| Giant ×1 | Trueform 0.9.17 | 81.78 | 63.23 | 79.77 | 79.77 | 10 | yes |  |  |
| Giant ×1 | MeshLib 9009f675 | 264.4 | 183.4 | 212.1 | 212.1 | 10 | yes |  |  |
| Giant ×1 | Manifold 0d9abcd | 462.0 | 424.4 | 459.7 | 459.7 | 10 | yes |  |  |

#### Union ×1, fixed 30,400-triangle cutter: Crater lane speedup over each competitor (competitor ms / Crater ms; one-hit / median / p95 / p99; below 1.00x Crater loses)

| Case | Crater lane | vs Trueform | vs MeshLib | vs Manifold |
|---|---|---|---|---|
| Small ×1 | cpu-only | 1.58x / 1.77x / 2.04x / 2.74x | 1.17x / 1.00x / 1.06x / 1.06x | 1.77x / 2.43x / 2.50x / 2.45x |
| Small ×1 | gpu-cpu | 1.57x / 1.70x / 1.96x / 2.69x | 1.16x / 0.96x / 1.01x / 1.04x | 1.76x / 2.34x / 2.40x / 2.41x |
| Small ×1 | gpu-only | 1.42x / 1.76x / 2.03x / 2.84x | 1.05x / 1.00x / 1.05x / 1.10x | 1.59x / 2.41x / 2.49x / 2.54x |
| Medium ×1 | cpu-only | 1.30x / 1.44x / 1.55x / 1.74x | 0.95x / 0.94x / 1.01x / 1.08x | 1.73x / 2.47x / 3.02x / 3.39x |
| Medium ×1 | gpu-cpu | 1.87x / 2.51x / 2.69x / 2.96x | 1.37x / 1.63x / 1.76x / 1.85x | 2.50x / 4.30x / 5.22x / 5.78x |
| Medium ×1 | gpu-only | 1.59x / 2.68x / 1.36x / 1.25x | 1.16x / 1.74x / 0.89x / 0.78x | 2.11x / 4.59x / 2.65x / 2.44x |
| Huge ×1 | cpu-only | 1.79x / 2.16x / 2.13x / 1.93x | 4.38x / 3.95x / 3.62x / 4.57x | 6.83x / 9.84x / 8.39x / 7.78x |
| Huge ×1 | gpu-cpu | 1.72x / 2.54x / 2.75x / 2.55x | 4.22x / 4.65x / 4.67x / 6.04x | 6.59x / 11.59x / 10.81x / 10.28x |
| Huge ×1 | gpu-only | 2.59x / 3.03x / 3.32x / 3.10x | 6.35x / 5.55x / 5.63x / 7.35x | 9.90x / 13.84x / 13.04x / 12.51x |
| Giant ×1 | cpu-only | 1.75x / 2.05x / 2.14x / 1.53x | 5.65x / 5.96x / 5.69x / 4.06x | 9.86x / 13.79x / 12.33x / 8.80x |
| Giant ×1 | gpu-cpu | 2.32x / 2.55x / 2.77x / 2.08x | 7.49x / 7.39x / 7.36x / 5.52x | 13.08x / 17.10x / 15.94x / 11.97x |
| Giant ×1 | gpu-only | 2.35x / 3.85x / 3.91x / 2.66x | 7.59x / 11.17x / 10.38x / 7.08x | 13.27x / 25.85x / 22.51x / 15.34x |

### Union ×10, fixed 30,400-triangle cutter (ms per call; 10 pairs per call)

Input triangles per pair: Small 31,360, Medium 60,800, Huge 553,664, Giant 2,682,304.


| Case | Engine / lane | one-hit | median | p95 | p99 | n | valid | vs CPU (one-hit / med / p95 / p99) | vs best competitor (one-hit / med / p95 / p99) |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| Small ×10 | 1 `cpu-only` (CPU, mesh in host memory) | 68.49 | 60.61 | 71.33 | 73.70 | 200 | **NO** (1 of 2030 output meshes non-closed) |  | 0.84x / 0.85x / 0.82x / 0.85x |
| Small ×10 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 57.35 | 73.74 | 95.03 | 100.3 | 200 | **NO** (1 of 2030 output meshes non-closed) | 1.19x / 0.82x / 0.75x / 0.73x | 1.00x / 0.70x / 0.62x / 0.63x |
| Small ×10 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 57.84 | 82.41 | 106.8 | 109.3 | 200 | yes | 1.18x / 0.74x / 0.67x / 0.67x | 0.99x / 0.63x / 0.55x / 0.57x |
| Small ×10 | Trueform 0.9.17 | 106.7 | 102.3 | 117.0 | 123.2 | 200 | yes |  |  |
| Small ×10 | MeshLib 9009f675 | 57.44 | 51.67 | 58.80 | 62.68 | 200 | yes |  |  |
| Small ×10 | Manifold 0d9abcd | 137.5 | 103.6 | 126.3 | 136.3 | 200 | yes |  |  |
| Medium ×10 | 1 `cpu-only` (CPU, mesh in host memory) | 89.13 | 88.30 | 105.7 | 122.5 | 200 | **NO** (7 of 2030 output meshes non-closed) |  | 0.89x / 0.79x / 0.72x / 0.65x |
| Medium ×10 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 55.30 | 62.43 | 69.76 | 73.79 | 200 | **NO** (7 of 2030 output meshes non-closed) | 1.61x / 1.41x / 1.51x / 1.66x | 1.44x / 1.12x / 1.09x / 1.07x |
| Medium ×10 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 45.95 | 54.24 | 64.84 | 68.89 | 200 | **NO** (1 of 120 audited meshes non-closed) | 1.94x / 1.63x / 1.63x / 1.78x | 1.73x / 1.28x / 1.17x / 1.15x |
| Medium ×10 | Trueform 0.9.17 | 118.1 | 127.3 | 160.0 | 178.5 | 200 | yes |  |  |
| Medium ×10 | MeshLib 9009f675 | 79.57 | 69.66 | 76.14 | 79.17 | 200 | yes |  |  |
| Medium ×10 | Manifold 0d9abcd | 198.0 | 172.7 | 198.5 | 212.1 | 200 | yes |  |  |
| Huge ×10 | 1 `cpu-only` (CPU, mesh in host memory) | 140.3 | 114.6 | 138.0 | 146.4 | 100 | yes |  | 1.92x / 2.01x / 1.74x / 1.64x |
| Huge ×10 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 120.1 | 118.3 | 134.0 | 142.2 | 100 | yes | 1.17x / 0.97x / 1.03x / 1.03x | 2.25x / 1.95x / 1.79x / 1.68x |
| Huge ×10 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 91.14 | 109.0 | 126.8 | 128.1 | 100 | yes | 1.54x / 1.05x / 1.09x / 1.14x | 2.96x / 2.12x / 1.89x / 1.87x |
| Huge ×10 | Trueform 0.9.17 | 269.6 | 230.6 | 239.5 | 239.5 | 5 | yes |  |  |
| Huge ×10 | MeshLib 9009f675 | 407.3 | 419.7 | 442.5 | 442.5 | 5 | yes |  |  |
| Huge ×10 | Manifold 0d9abcd | 998.0 | 971.6 | 1008.0 | 1008.0 | 5 | yes |  |  |
| Giant ×10 | 1 `cpu-only` (CPU, mesh in host memory) | 259.7 | 264.5 | 300.4 | 350.9 | 60 | **NO** (1 of 630 output meshes non-closed) |  | - / - / - / - |
| Giant ×10 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 226.0 | 224.0 | 260.9 | 267.2 | 60 | **NO** (1 of 630 output meshes non-closed) | 1.15x / 1.18x / 1.15x / 1.31x | - / - / - / - |
| Giant ×10 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 136.7 | 164.6 | 216.9 | 238.1 | 60 | yes | 1.90x / 1.61x / 1.38x / 1.47x | - / - / - / - |
| Giant ×10 | Trueform 0.9.17 | not measured | | | | | | | |
| Giant ×10 | MeshLib 9009f675 | not measured | | | | | | | |
| Giant ×10 | Manifold 0d9abcd | not measured | | | | | | | |

#### Union ×10, fixed 30,400-triangle cutter: Crater lane speedup over each competitor (competitor ms / Crater ms; one-hit / median / p95 / p99; below 1.00x Crater loses)

| Case | Crater lane | vs Trueform | vs MeshLib | vs Manifold |
|---|---|---|---|---|
| Small ×10 | cpu-only | 1.56x / 1.69x / 1.64x / 1.67x | 0.84x / 0.85x / 0.82x / 0.85x | 2.01x / 1.71x / 1.77x / 1.85x |
| Small ×10 | gpu-cpu | 1.86x / 1.39x / 1.23x / 1.23x | 1.00x / 0.70x / 0.62x / 0.63x | 2.40x / 1.40x / 1.33x / 1.36x |
| Small ×10 | gpu-only | 1.84x / 1.24x / 1.10x / 1.13x | 0.99x / 0.63x / 0.55x / 0.57x | 2.38x / 1.26x / 1.18x / 1.25x |
| Medium ×10 | cpu-only | 1.33x / 1.44x / 1.51x / 1.46x | 0.89x / 0.79x / 0.72x / 0.65x | 2.22x / 1.96x / 1.88x / 1.73x |
| Medium ×10 | gpu-cpu | 2.14x / 2.04x / 2.29x / 2.42x | 1.44x / 1.12x / 1.09x / 1.07x | 3.58x / 2.77x / 2.85x / 2.87x |
| Medium ×10 | gpu-only | 2.57x / 2.35x / 2.47x / 2.59x | 1.73x / 1.28x / 1.17x / 1.15x | 4.31x / 3.18x / 3.06x / 3.08x |
| Huge ×10 | cpu-only | 1.92x / 2.01x / 1.74x / 1.64x | 2.90x / 3.66x / 3.21x / 3.02x | 7.11x / 8.48x / 7.30x / 6.88x |
| Huge ×10 | gpu-cpu | 2.25x / 1.95x / 1.79x / 1.68x | 3.39x / 3.55x / 3.30x / 3.11x | 8.31x / 8.22x / 7.52x / 7.09x |
| Huge ×10 | gpu-only | 2.96x / 2.12x / 1.89x / 1.87x | 4.47x / 3.85x / 3.49x / 3.45x | 10.95x / 8.92x / 7.95x / 7.87x |
| Giant ×10 | cpu-only | not measured | not measured | not measured |
| Giant ×10 | gpu-cpu | not measured | not measured | not measured |
| Giant ×10 | gpu-only | not measured | not measured | not measured |

### Intersection ×1, fixed 30,400-triangle cutter (ms per call; 1 pair per call)

Input triangles per pair: Small 31,360, Medium 60,800, Huge 553,664, Giant 2,682,304.


| Case | Engine / lane | one-hit | median | p95 | p99 | n | valid | vs CPU (one-hit / med / p95 / p99) | vs best competitor (one-hit / med / p95 / p99) |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| Small ×1 | 1 `cpu-only` (CPU, mesh in host memory) | 8.423 | 5.420 | 6.207 | 6.689 | 200 | yes |  | 0.95x / 0.91x / 0.86x / 0.88x |
| Small ×1 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 8.650 | 5.245 | 6.079 | 6.513 | 200 | yes | 0.97x / 1.03x / 1.02x / 1.03x | 0.93x / 0.94x / 0.88x / 0.90x |
| Small ×1 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 8.390 | 5.133 | 5.732 | 5.957 | 200 | yes | 1.00x / 1.06x / 1.08x / 1.12x | 0.96x / 0.96x / 0.93x / 0.98x |
| Small ×1 | Trueform 0.9.17 | 11.64 | 8.887 | 12.08 | 17.67 | 200 | yes |  |  |
| Small ×1 | MeshLib 9009f675 | 8.024 | 4.920 | 5.331 | 5.857 | 200 | yes |  |  |
| Small ×1 | Manifold 0d9abcd | 14.87 | 10.70 | 13.04 | 15.10 | 200 | yes |  |  |
| Medium ×1 | 1 `cpu-only` (CPU, mesh in host memory) | 12.27 | 8.030 | 9.157 | 9.518 | 200 | yes |  | 0.81x / 0.85x / 0.89x / 1.01x |
| Medium ×1 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 8.158 | 4.273 | 4.943 | 5.244 | 200 | yes | 1.50x / 1.88x / 1.85x / 1.81x | 1.21x / 1.60x / 1.64x / 1.83x |
| Medium ×1 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 8.021 | 4.221 | 4.720 | 5.113 | 200 | yes | 1.53x / 1.90x / 1.94x / 1.86x | 1.24x / 1.62x / 1.72x / 1.88x |
| Medium ×1 | Trueform 0.9.17 | 14.45 | 10.58 | 13.19 | 15.38 | 200 | yes |  |  |
| Medium ×1 | MeshLib 9009f675 | 9.912 | 6.817 | 8.122 | 9.617 | 200 | yes |  |  |
| Medium ×1 | Manifold 0d9abcd | 15.98 | 13.73 | 16.19 | 17.12 | 200 | yes |  |  |
| Huge ×1 | 1 `cpu-only` (CPU, mesh in host memory) | 14.64 | 10.49 | 12.68 | 14.39 | 200 | yes |  | 1.69x / 2.06x / 1.97x / 1.90x |
| Huge ×1 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 14.94 | 9.574 | 12.43 | 15.89 | 200 | yes | 0.98x / 1.10x / 1.02x / 0.91x | 1.65x / 2.25x / 2.01x / 1.72x |
| Huge ×1 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 11.53 | 7.087 | 8.379 | 8.824 | 200 | yes | 1.27x / 1.48x / 1.51x / 1.63x | 2.14x / 3.04x / 2.99x / 3.10x |
| Huge ×1 | Trueform 0.9.17 | 24.67 | 21.56 | 25.02 | 27.33 | 20 | yes |  |  |
| Huge ×1 | MeshLib 9009f675 | 66.33 | 42.11 | 47.24 | 59.05 | 20 | yes |  |  |
| Huge ×1 | Manifold 0d9abcd | 49.19 | 50.82 | 57.26 | 59.03 | 20 | yes |  |  |
| Giant ×1 | 1 `cpu-only` (CPU, mesh in host memory) | 29.42 | 19.83 | 24.12 | 28.57 | 200 | yes |  | 2.06x / 2.07x / 2.18x / 1.84x |
| Giant ×1 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 28.89 | 16.87 | 21.01 | 24.49 | 200 | yes | 1.02x / 1.18x / 1.15x / 1.17x | 2.10x / 2.43x / 2.51x / 2.15x |
| Giant ×1 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 28.48 | 11.27 | 13.41 | 15.38 | 200 | yes | 1.03x / 1.76x / 1.80x / 1.86x | 2.13x / 3.64x / 3.92x / 3.42x |
| Giant ×1 | Trueform 0.9.17 | 60.60 | 41.03 | 52.63 | 52.63 | 10 | yes |  |  |
| Giant ×1 | MeshLib 9009f675 | 257.7 | 149.2 | 171.1 | 171.1 | 10 | yes |  |  |
| Giant ×1 | Manifold 0d9abcd | 153.8 | 143.9 | 160.2 | 160.2 | 10 | yes |  |  |

#### Intersection ×1, fixed 30,400-triangle cutter: Crater lane speedup over each competitor (competitor ms / Crater ms; one-hit / median / p95 / p99; below 1.00x Crater loses)

| Case | Crater lane | vs Trueform | vs MeshLib | vs Manifold |
|---|---|---|---|---|
| Small ×1 | cpu-only | 1.38x / 1.64x / 1.95x / 2.64x | 0.95x / 0.91x / 0.86x / 0.88x | 1.76x / 1.97x / 2.10x / 2.26x |
| Small ×1 | gpu-cpu | 1.35x / 1.69x / 1.99x / 2.71x | 0.93x / 0.94x / 0.88x / 0.90x | 1.72x / 2.04x / 2.14x / 2.32x |
| Small ×1 | gpu-only | 1.39x / 1.73x / 2.11x / 2.97x | 0.96x / 0.96x / 0.93x / 0.98x | 1.77x / 2.08x / 2.27x / 2.54x |
| Medium ×1 | cpu-only | 1.18x / 1.32x / 1.44x / 1.62x | 0.81x / 0.85x / 0.89x / 1.01x | 1.30x / 1.71x / 1.77x / 1.80x |
| Medium ×1 | gpu-cpu | 1.77x / 2.48x / 2.67x / 2.93x | 1.21x / 1.60x / 1.64x / 1.83x | 1.96x / 3.21x / 3.28x / 3.26x |
| Medium ×1 | gpu-only | 1.80x / 2.51x / 2.79x / 3.01x | 1.24x / 1.62x / 1.72x / 1.88x | 1.99x / 3.25x / 3.43x / 3.35x |
| Huge ×1 | cpu-only | 1.69x / 2.06x / 1.97x / 1.90x | 4.53x / 4.01x / 3.73x / 4.10x | 3.36x / 4.85x / 4.52x / 4.10x |
| Huge ×1 | gpu-cpu | 1.65x / 2.25x / 2.01x / 1.72x | 4.44x / 4.40x / 3.80x / 3.72x | 3.29x / 5.31x / 4.61x / 3.71x |
| Huge ×1 | gpu-only | 2.14x / 3.04x / 2.99x / 3.10x | 5.75x / 5.94x / 5.64x / 6.69x | 4.27x / 7.17x / 6.83x / 6.69x |
| Giant ×1 | cpu-only | 2.06x / 2.07x / 2.18x / 1.84x | 8.76x / 7.52x / 7.10x / 5.99x | 5.23x / 7.26x / 6.64x / 5.61x |
| Giant ×1 | gpu-cpu | 2.10x / 2.43x / 2.51x / 2.15x | 8.92x / 8.85x / 8.15x / 6.99x | 5.32x / 8.53x / 7.63x / 6.54x |
| Giant ×1 | gpu-only | 2.13x / 3.64x / 3.92x / 3.42x | 9.05x / 13.24x / 12.76x / 11.13x | 5.40x / 12.77x / 11.94x / 10.42x |

### Intersection ×10, fixed 30,400-triangle cutter (ms per call; 10 pairs per call)

Input triangles per pair: Small 31,360, Medium 60,800, Huge 553,664, Giant 2,682,304.


| Case | Engine / lane | one-hit | median | p95 | p99 | n | valid | vs CPU (one-hit / med / p95 / p99) | vs best competitor (one-hit / med / p95 / p99) |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| Small ×10 | 1 `cpu-only` (CPU, mesh in host memory) | 61.85 | 55.90 | 62.57 | 64.23 | 200 | **NO** (1 of 2030 output meshes non-closed) |  | 0.95x / 0.94x / 1.00x / 1.18x |
| Small ×10 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 58.73 | 67.75 | 93.71 | 99.45 | 200 | **NO** (1 of 2030 output meshes non-closed) | 1.05x / 0.83x / 0.67x / 0.65x | 1.00x / 0.78x / 0.67x / 0.76x |
| Small ×10 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 57.26 | 54.80 | 62.01 | 64.52 | 200 | yes | 1.08x / 1.02x / 1.01x / 1.00x | 1.02x / 0.96x / 1.01x / 1.17x |
| Small ×10 | Trueform 0.9.17 | 93.74 | 96.20 | 112.8 | 128.0 | 200 | yes |  |  |
| Small ×10 | MeshLib 9009f675 | 58.68 | 52.51 | 62.63 | 75.74 | 200 | yes |  |  |
| Small ×10 | Manifold 0d9abcd | 126.9 | 94.81 | 111.1 | 117.0 | 200 | yes |  |  |
| Medium ×10 | 1 `cpu-only` (CPU, mesh in host memory) | 106.9 | 94.77 | 112.7 | 130.1 | 200 | **NO** (9 of 2030 output meshes non-closed) |  | 0.70x / 0.68x / 0.67x / 0.66x |
| Medium ×10 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 63.04 | 61.79 | 76.38 | 87.89 | 200 | **NO** (9 of 2030 output meshes non-closed) | 1.70x / 1.53x / 1.47x / 1.48x | 1.19x / 1.05x / 0.99x / 0.98x |
| Medium ×10 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 47.22 | 53.82 | 62.64 | 69.65 | 200 | yes | 2.26x / 1.76x / 1.80x / 1.87x | 1.59x / 1.20x / 1.20x / 1.24x |
| Medium ×10 | Trueform 0.9.17 | 108.4 | 108.0 | 133.0 | 152.8 | 200 | yes |  |  |
| Medium ×10 | MeshLib 9009f675 | 75.08 | 64.59 | 75.26 | 86.09 | 200 | yes |  |  |
| Medium ×10 | Manifold 0d9abcd | 170.6 | 131.0 | 149.7 | 159.4 | 200 | yes |  |  |
| Huge ×10 | 1 `cpu-only` (CPU, mesh in host memory) | 125.5 | 97.96 | 111.7 | 115.6 | 100 | **NO** (2 of 1030 output meshes non-closed) |  | 1.60x / 1.90x / 1.73x / 1.67x |
| Huge ×10 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 105.2 | 92.21 | 105.3 | 115.7 | 100 | **NO** (2 of 1030 output meshes non-closed) | 1.19x / 1.06x / 1.06x / 1.00x | 1.91x / 2.02x / 1.83x / 1.67x |
| Huge ×10 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 70.66 | 70.85 | 86.13 | 105.4 | 100 | yes | 1.78x / 1.38x / 1.30x / 1.10x | 2.85x / 2.63x / 2.24x / 1.83x |
| Huge ×10 | Trueform 0.9.17 | 201.3 | 186.0 | 192.9 | 192.9 | 5 | yes |  |  |
| Huge ×10 | MeshLib 9009f675 | 349.7 | 343.0 | 406.5 | 406.5 | 5 | yes |  |  |
| Huge ×10 | Manifold 0d9abcd | 449.6 | 428.9 | 513.8 | 513.8 | 5 | yes |  |  |
| Giant ×10 | 1 `cpu-only` (CPU, mesh in host memory) | 225.3 | 198.3 | 230.0 | 254.3 | 60 | **NO** (1 of 630 output meshes non-closed) |  | - / - / - / - |
| Giant ×10 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 161.7 | 157.5 | 183.4 | 194.1 | 60 | **NO** (1 of 630 output meshes non-closed) | 1.39x / 1.26x / 1.25x / 1.31x | - / - / - / - |
| Giant ×10 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 120.1 | 145.9 | 177.4 | 184.4 | 60 | yes | 1.88x / 1.36x / 1.30x / 1.38x | - / - / - / - |
| Giant ×10 | Trueform 0.9.17 | not measured | | | | | | | |
| Giant ×10 | MeshLib 9009f675 | not measured | | | | | | | |
| Giant ×10 | Manifold 0d9abcd | not measured | | | | | | | |

#### Intersection ×10, fixed 30,400-triangle cutter: Crater lane speedup over each competitor (competitor ms / Crater ms; one-hit / median / p95 / p99; below 1.00x Crater loses)

| Case | Crater lane | vs Trueform | vs MeshLib | vs Manifold |
|---|---|---|---|---|
| Small ×10 | cpu-only | 1.52x / 1.72x / 1.80x / 1.99x | 0.95x / 0.94x / 1.00x / 1.18x | 2.05x / 1.70x / 1.78x / 1.82x |
| Small ×10 | gpu-cpu | 1.60x / 1.42x / 1.20x / 1.29x | 1.00x / 0.78x / 0.67x / 0.76x | 2.16x / 1.40x / 1.19x / 1.18x |
| Small ×10 | gpu-only | 1.64x / 1.76x / 1.82x / 1.98x | 1.02x / 0.96x / 1.01x / 1.17x | 2.22x / 1.73x / 1.79x / 1.81x |
| Medium ×10 | cpu-only | 1.01x / 1.14x / 1.18x / 1.18x | 0.70x / 0.68x / 0.67x / 0.66x | 1.60x / 1.38x / 1.33x / 1.23x |
| Medium ×10 | gpu-cpu | 1.72x / 1.75x / 1.74x / 1.74x | 1.19x / 1.05x / 0.99x / 0.98x | 2.71x / 2.12x / 1.96x / 1.81x |
| Medium ×10 | gpu-only | 2.29x / 2.01x / 2.12x / 2.19x | 1.59x / 1.20x / 1.20x / 1.24x | 3.61x / 2.43x / 2.39x / 2.29x |
| Huge ×10 | cpu-only | 1.60x / 1.90x / 1.73x / 1.67x | 2.79x / 3.50x / 3.64x / 3.52x | 3.58x / 4.38x / 4.60x / 4.44x |
| Huge ×10 | gpu-cpu | 1.91x / 2.02x / 1.83x / 1.67x | 3.32x / 3.72x / 3.86x / 3.51x | 4.28x / 4.65x / 4.88x / 4.44x |
| Huge ×10 | gpu-only | 2.85x / 2.63x / 2.24x / 1.83x | 4.95x / 4.84x / 4.72x / 3.86x | 6.36x / 6.05x / 5.97x / 4.87x |
| Giant ×10 | cpu-only | not measured | not measured | not measured |
| Giant ×10 | gpu-cpu | not measured | not measured | not measured |
| Giant ×10 | gpu-only | not measured | not measured | not measured |

### Difference ×1, scaled cutter, both operands grow (ms per call; 1 pair per call)

Input triangles per pair: Small 1,920, Medium 60,800, Huge 1,046,528, Giant 5,303,808.
 Medium: the scaled cutter is the fixed cutter (same 160 × 96 grid); the row repeats the fixed-cutter measurement.


| Case | Engine / lane | one-hit | median | p95 | p99 | n | valid | vs CPU (one-hit / med / p95 / p99) | vs best competitor (one-hit / med / p95 / p99) |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| Small ×1 | 1 `cpu-only` (CPU, mesh in host memory) | 4.734 | 1.771 | 2.107 | 2.199 | 200 | yes |  | 0.77x / 0.43x / 0.46x / 0.55x |
| Small ×1 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 3.718 | 1.759 | 2.139 | 2.313 | 200 | yes | 1.27x / 1.01x / 0.99x / 0.95x | 0.98x / 0.43x / 0.45x / 0.52x |
| Small ×1 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 4.795 | 1.996 | 2.350 | 2.403 | 200 | yes | 0.99x / 0.89x / 0.90x / 0.92x | 0.76x / 0.38x / 0.41x / 0.50x |
| Small ×1 | Trueform 0.9.17 | 9.163 | 7.094 | 10.07 | 12.18 | 200 | yes |  |  |
| Small ×1 | MeshLib 9009f675 | 3.756 | 0.760 | 0.960 | 1.204 | 200 | yes |  |  |
| Small ×1 | Manifold 0d9abcd | 3.661 | 1.950 | 2.399 | 3.328 | 200 | yes |  |  |
| Medium ×1 | 1 `cpu-only` (CPU, mesh in host memory) | 13.15 | 8.634 | 10.16 | 10.41 | 200 | **NO** (3 of 204 output meshes non-closed) |  | 1.18x / 1.12x / 1.33x / 1.46x |
| Medium ×1 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 8.151 | 4.968 | 5.626 | 6.376 | 200 | **NO** (3 of 204 output meshes non-closed) | 1.61x / 1.74x / 1.81x / 1.63x | 1.90x / 1.95x / 2.39x / 2.38x |
| Medium ×1 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 9.299 | 4.446 | 5.184 | 5.543 | 200 | yes | 1.41x / 1.94x / 1.96x / 1.88x | 1.67x / 2.18x / 2.60x / 2.74x |
| Medium ×1 | Trueform 0.9.17 | 24.59 | 15.40 | 24.64 | 32.93 | 200 | yes |  |  |
| Medium ×1 | MeshLib 9009f675 | 15.51 | 9.682 | 13.47 | 15.16 | 200 | yes |  |  |
| Medium ×1 | Manifold 0d9abcd | 33.67 | 21.61 | 30.21 | 33.76 | 200 | yes |  |  |
| Huge ×1 | 1 `cpu-only` (CPU, mesh in host memory) | 36.14 | 18.70 | 29.07 | 37.92 | 200 | **NO** (17 of 204 output meshes non-closed) |  | 1.48x / 2.16x / 1.86x / 2.12x |
| Huge ×1 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 24.72 | 15.55 | 21.50 | 28.31 | 200 | **NO** (17 of 204 output meshes non-closed) | 1.46x / 1.20x / 1.35x / 1.34x | 2.16x / 2.60x / 2.52x / 2.84x |
| Huge ×1 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 22.69 | 12.35 | 14.22 | 15.37 | 200 | yes | 1.59x / 1.51x / 2.04x / 2.47x | 2.35x / 3.27x / 3.81x / 5.22x |
| Huge ×1 | Trueform 0.9.17 | 53.39 | 40.43 | 54.19 | 80.26 | 86 | yes |  |  |
| Huge ×1 | MeshLib 9009f675 | 132.7 | 82.14 | 109.6 | 119.6 | 46 | yes |  |  |
| Huge ×1 | Manifold 0d9abcd | 221.3 | 192.2 | 221.9 | 237.3 | 67 | yes |  |  |
| Giant ×1 | 1 `cpu-only` (CPU, mesh in host memory) | 77.66 | 51.66 | 68.15 | 74.30 | 200 | **NO** (45 of 204 output meshes non-closed) |  | 1.79x / 2.44x / 2.06x / 1.89x |
| Giant ×1 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 57.00 | 43.62 | 57.09 | 76.35 | 200 | **NO** (45 of 204 output meshes non-closed) | 1.36x / 1.18x / 1.19x / 0.97x | 2.43x / 2.89x / 2.45x / 1.83x |
| Giant ×1 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 52.98 | 43.58 | 64.28 | 88.07 | 200 | **NO** (3 of 12 audited meshes non-closed) | 1.47x / 1.19x / 1.06x / 0.84x | 2.62x / 2.89x / 2.18x / 1.59x |
| Giant ×1 | Trueform 0.9.17 | 138.8 | 125.9 | 140.1 | 140.1 | 9 | yes |  |  |
| Giant ×1 | MeshLib 9009f675 | 588.9 | 359.8 | 814.0 | 814.0 | 6 | yes |  |  |
| Giant ×1 | Manifold 0d9abcd | 1006.3 | 957.6 | 1020.7 | 1020.7 | 7 | yes |  |  |

#### Difference ×1, scaled cutter, both operands grow: Crater lane speedup over each competitor (competitor ms / Crater ms; one-hit / median / p95 / p99; below 1.00x Crater loses)

| Case | Crater lane | vs Trueform | vs MeshLib | vs Manifold |
|---|---|---|---|---|
| Small ×1 | cpu-only | 1.94x / 4.01x / 4.78x / 5.54x | 0.79x / 0.43x / 0.46x / 0.55x | 0.77x / 1.10x / 1.14x / 1.51x |
| Small ×1 | gpu-cpu | 2.46x / 4.03x / 4.71x / 5.26x | 1.01x / 0.43x / 0.45x / 0.52x | 0.98x / 1.11x / 1.12x / 1.44x |
| Small ×1 | gpu-only | 1.91x / 3.55x / 4.28x / 5.07x | 0.78x / 0.38x / 0.41x / 0.50x | 0.76x / 0.98x / 1.02x / 1.38x |
| Medium ×1 | cpu-only | 1.87x / 1.78x / 2.43x / 3.16x | 1.18x / 1.12x / 1.33x / 1.46x | 2.56x / 2.50x / 2.97x / 3.24x |
| Medium ×1 | gpu-cpu | 3.02x / 3.10x / 4.38x / 5.16x | 1.90x / 1.95x / 2.39x / 2.38x | 4.13x / 4.35x / 5.37x / 5.29x |
| Medium ×1 | gpu-only | 2.64x / 3.46x / 4.75x / 5.94x | 1.67x / 2.18x / 2.60x / 2.74x | 3.62x / 4.86x / 5.83x / 6.09x |
| Huge ×1 | cpu-only | 1.48x / 2.16x / 1.86x / 2.12x | 3.67x / 4.39x / 3.77x / 3.15x | 6.12x / 10.28x / 7.63x / 6.26x |
| Huge ×1 | gpu-cpu | 2.16x / 2.60x / 2.52x / 2.84x | 5.37x / 5.28x / 5.10x / 4.22x | 8.95x / 12.36x / 10.32x / 8.38x |
| Huge ×1 | gpu-only | 2.35x / 3.27x / 3.81x / 5.22x | 5.85x / 6.65x / 7.71x / 7.78x | 9.75x / 15.57x / 15.60x / 15.44x |
| Giant ×1 | cpu-only | 1.79x / 2.44x / 2.06x / 1.89x | 7.58x / 6.96x / 11.94x / 10.96x | 12.96x / 18.54x / 14.98x / 13.74x |
| Giant ×1 | gpu-cpu | 2.43x / 2.89x / 2.45x / 1.83x | 10.33x / 8.25x / 14.26x / 10.66x | 17.65x / 21.95x / 17.88x / 13.37x |
| Giant ×1 | gpu-only | 2.62x / 2.89x / 2.18x / 1.59x | 11.11x / 8.26x / 12.66x / 9.24x | 18.99x / 21.97x / 15.88x / 11.59x |

### Difference ×10, scaled cutter, both operands grow (ms per call; 10 pairs per call)

Input triangles per pair: Small 1,920, Medium 60,800, Huge 1,046,528, Giant 5,303,808.
 Medium: the scaled cutter is the fixed cutter (same 160 × 96 grid); the row repeats the fixed-cutter measurement.


| Case | Engine / lane | one-hit | median | p95 | p99 | n | valid | vs CPU (one-hit / med / p95 / p99) | vs best competitor (one-hit / med / p95 / p99) |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| Small ×10 | 1 `cpu-only` (CPU, mesh in host memory) | 20.76 | 18.30 | 20.38 | 21.35 | 200 | yes |  | 0.66x / 0.64x / 0.85x / 1.05x |
| Small ×10 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 48.45 | 23.80 | 27.44 | 28.53 | 200 | yes | 0.43x / 0.77x / 0.74x / 0.75x | 0.28x / 0.49x / 0.63x / 0.79x |
| Small ×10 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 27.10 | 24.08 | 27.76 | 29.86 | 200 | yes | 0.77x / 0.76x / 0.73x / 0.71x | 0.51x / 0.48x / 0.62x / 0.75x |
| Small ×10 | Trueform 0.9.17 | 68.56 | 69.56 | 87.65 | 104.1 | 185 | yes |  |  |
| Small ×10 | MeshLib 9009f675 | 13.75 | 11.62 | 17.23 | 22.44 | 200 | yes |  |  |
| Small ×10 | Manifold 0d9abcd | 25.17 | 19.02 | 23.34 | 32.49 | 200 | yes |  |  |
| Medium ×10 | 1 `cpu-only` (CPU, mesh in host memory) | 103.2 | 105.7 | 126.8 | 138.2 | 200 | **NO** (23 of 2030 output meshes non-closed) |  | 0.90x / 0.73x / 0.71x / 0.74x |
| Medium ×10 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 70.60 | 66.83 | 76.61 | 81.69 | 200 | **NO** (23 of 2030 output meshes non-closed) | 1.46x / 1.58x / 1.66x / 1.69x | 1.31x / 1.15x / 1.18x / 1.24x |
| Medium ×10 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 52.16 | 56.24 | 66.13 | 70.05 | 200 | yes | 1.98x / 1.88x / 1.92x / 1.97x | 1.77x / 1.37x / 1.37x / 1.45x |
| Medium ×10 | Trueform 0.9.17 | 193.7 | 205.0 | 301.2 | 348.9 | 200 | yes |  |  |
| Medium ×10 | MeshLib 9009f675 | 92.49 | 76.92 | 90.38 | 101.6 | 200 | yes |  |  |
| Medium ×10 | Manifold 0d9abcd | 261.3 | 201.5 | 249.3 | 281.1 | 200 | yes |  |  |
| Huge ×10 | 1 `cpu-only` (CPU, mesh in host memory) | 238.6 | 239.5 | 270.7 | 282.1 | 200 | **NO** (197 of 2030 output meshes non-closed) |  | 2.18x / 2.28x / 2.23x / 2.14x |
| Huge ×10 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 212.1 | 226.0 | 293.6 | 318.7 | 200 | **NO** (197 of 2030 output meshes non-closed) | 1.12x / 1.06x / 0.92x / 0.89x | 2.45x / 2.42x / 2.05x / 1.89x |
| Huge ×10 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 177.4 | 166.0 | 199.6 | 211.9 | 200 | **NO** (9 of 120 audited meshes non-closed) | 1.34x / 1.44x / 1.36x / 1.33x | 2.93x / 3.29x / 3.02x / 2.84x |
| Huge ×10 | Trueform 0.9.17 | 519.6 | 546.2 | 602.8 | 602.8 | 3 | yes |  |  |
| Huge ×10 | MeshLib 9009f675 | 924.1 | 852.3 | 915.9 | 915.9 | 2 | yes |  |  |
| Huge ×10 | Manifold 0d9abcd | 1963.0 | 1754.7 | 1800.2 | 1800.2 | 4 | yes |  |  |
| Giant ×10 | 1 `cpu-only` (CPU, mesh in host memory) | 690.3 | 683.3 | 830.6 | 868.0 | 54 | **NO** (178 of 570 output meshes non-closed) |  | 1.76x / 1.64x / 1.35x / 1.29x |
| Giant ×10 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 471.2 | 477.0 | 599.7 | 711.6 | 54 | **NO** (178 of 570 output meshes non-closed) | 1.46x / 1.43x / 1.38x / 1.22x | 2.57x / 2.35x / 1.87x / 1.58x |
| Giant ×10 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 304.6 | 456.0 | 513.8 | 547.7 | 54 | **NO** (16 of 70 audited meshes non-closed) | 2.27x / 1.50x / 1.62x / 1.58x | 3.98x / 2.46x / 2.18x / 2.05x |
| Giant ×10 | Trueform 0.9.17 | 1212.0 | 1121.5 | 1121.5 | 1121.5 | 1 | yes |  |  |
| Giant ×10 | MeshLib 9009f675 | 3427.7 | 3394.5 | 3394.5 | 3394.5 | 1 | yes |  |  |
| Giant ×10 | Manifold 0d9abcd | 7719.9 | 7788.3 | 7788.3 | 7788.3 | 1 | yes |  |  |

#### Difference ×10, scaled cutter, both operands grow: Crater lane speedup over each competitor (competitor ms / Crater ms; one-hit / median / p95 / p99; below 1.00x Crater loses)

| Case | Crater lane | vs Trueform | vs MeshLib | vs Manifold |
|---|---|---|---|---|
| Small ×10 | cpu-only | 3.30x / 3.80x / 4.30x / 4.88x | 0.66x / 0.64x / 0.85x / 1.05x | 1.21x / 1.04x / 1.15x / 1.52x |
| Small ×10 | gpu-cpu | 1.41x / 2.92x / 3.19x / 3.65x | 0.28x / 0.49x / 0.63x / 0.79x | 0.52x / 0.80x / 0.85x / 1.14x |
| Small ×10 | gpu-only | 2.53x / 2.89x / 3.16x / 3.49x | 0.51x / 0.48x / 0.62x / 0.75x | 0.93x / 0.79x / 0.84x / 1.09x |
| Medium ×10 | cpu-only | 1.88x / 1.94x / 2.38x / 2.53x | 0.90x / 0.73x / 0.71x / 0.74x | 2.53x / 1.91x / 1.97x / 2.03x |
| Medium ×10 | gpu-cpu | 2.74x / 3.07x / 3.93x / 4.27x | 1.31x / 1.15x / 1.18x / 1.24x | 3.70x / 3.02x / 3.25x / 3.44x |
| Medium ×10 | gpu-only | 3.71x / 3.65x / 4.56x / 4.98x | 1.77x / 1.37x / 1.37x / 1.45x | 5.01x / 3.58x / 3.77x / 4.01x |
| Huge ×10 | cpu-only | 2.18x / 2.28x / 2.23x / 2.14x | 3.87x / 3.56x / 3.38x / 3.25x | 8.23x / 7.33x / 6.65x / 6.38x |
| Huge ×10 | gpu-cpu | 2.45x / 2.42x / 2.05x / 1.89x | 4.36x / 3.77x / 3.12x / 2.87x | 9.26x / 7.76x / 6.13x / 5.65x |
| Huge ×10 | gpu-only | 2.93x / 3.29x / 3.02x / 2.84x | 5.21x / 5.13x / 4.59x / 4.32x | 11.06x / 10.57x / 9.02x / 8.49x |
| Giant ×10 | cpu-only | 1.76x / 1.64x / 1.35x / 1.29x | 4.97x / 4.97x / 4.09x / 3.91x | 11.18x / 11.40x / 9.38x / 8.97x |
| Giant ×10 | gpu-cpu | 2.57x / 2.35x / 1.87x / 1.58x | 7.27x / 7.12x / 5.66x / 4.77x | 16.38x / 16.33x / 12.99x / 10.94x |
| Giant ×10 | gpu-only | 3.98x / 2.46x / 2.18x / 2.05x | 11.25x / 7.44x / 6.61x / 6.20x | 25.35x / 17.08x / 15.16x / 14.22x |

### Output validity, volume agreement and triangle counts

Volume columns: relative absolute-volume difference against Crater `cpu-only` on the identical pose (max over the poses both computed, pose count in brackets; `gpu-only` is compared on its audited, CPU-materialized calls). "spread" is (max - min) / reference over all six engines on poses every engine computed. `worst_triangle_delta_vs_cpu`: the largest |triangle count - cpu-only triangle count| over every pose both lanes computed (`gpu-only`: the resident preview's own count, read after the clock); any nonzero value is flagged **NONZERO**.

| Cutter | Case | Op | gpu-cpu vol | gpu-only vol | Trueform vol | MeshLib vol | Manifold vol | spread (all engines) | worst_triangle_delta_vs_cpu gpu-cpu | worst_triangle_delta_vs_cpu gpu-only | invalid outputs |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| fixed | Small ×1 | difference | 0.0e+00 (204) | 0.0e+00 (12) | 2.0e-08 (204) | 2.0e-08 (204) | 1.8e-08 (204) | 3.3e-09 (12) | 0 (204) | 0 (204) | none |
| fixed | Small ×1 | union | 0.0e+00 (204) | 0.0e+00 (12) | 1.9e-08 (204) | 1.9e-08 (204) | 1.0e-08 (204) | 1.4e-08 (12) | 0 (204) | 0 (204) | none |
| fixed | Small ×1 | intersection | 0.0e+00 (204) | 0.0e+00 (12) | 9.7e-08 (204) | 9.7e-08 (204) | 1.1e-07 (204) | 1.0e-08 (12) | 0 (204) | 0 (204) | none |
| fixed | Small ×10 | difference | 0.0e+00 (2030) | 0.0e+00 (120) | 1.2e-07 (2030) | 1.2e-07 (2030) | 1.2e-07 (2030) | 3.3e-08 (120) | 0 (2030) | 0 (2030) | cpu-only: 2 of 2030 output meshes non-closed, gpu-cpu: 2 of 2030 output meshes non-closed |
| fixed | Small ×10 | union | 0.0e+00 (2030) | 0.0e+00 (120) | 2.3e-08 (2030) | 2.4e-08 (2030) | 2.1e-08 (2030) | 1.4e-08 (120) | 0 (2030) | 0 (2030) | cpu-only: 1 of 2030 output meshes non-closed, gpu-cpu: 1 of 2030 output meshes non-closed |
| fixed | Small ×10 | intersection | 0.0e+00 (2030) | 0.0e+00 (120) | 1.8e-07 (2030) | 1.8e-07 (2030) | 1.8e-07 (2030) | 1.9e-08 (120) | 0 (2030) | 0 (2030) | cpu-only: 1 of 2030 output meshes non-closed, gpu-cpu: 1 of 2030 output meshes non-closed |
| fixed | Medium ×1 | difference | 0.0e+00 (204) | 0.0e+00 (12) | 2.6e-09 (204) | 2.6e-09 (204) | 3.7e-09 (204) | 2.6e-09 (12) | 0 (204) | 0 (204) | cpu-only: 3 of 204 output meshes non-closed, gpu-cpu: 3 of 204 output meshes non-closed |
| fixed | Medium ×1 | union | 0.0e+00 (204) | 0.0e+00 (12) | 1.4e-08 (204) | 1.4e-08 (204) | 4.6e-09 (204) | 1.4e-08 (12) | 0 (204) | 0 (204) | cpu-only: 2 of 204 output meshes non-closed, gpu-cpu: 2 of 204 output meshes non-closed, gpu-only: 1 of 12 audited meshes non-closed |
| fixed | Medium ×1 | intersection | 0.0e+00 (204) | 0.0e+00 (12) | 4.4e-09 (204) | 4.4e-09 (204) | 6.0e-09 (204) | 4.5e-09 (12) | 0 (204) | 0 (204) | none |
| fixed | Medium ×10 | difference | 0.0e+00 (2030) | 0.0e+00 (120) | 4.4e-09 (2030) | 4.4e-09 (2030) | 4.3e-09 (2030) | 4.4e-09 (120) | 0 (2030) | 0 (2030) | cpu-only: 23 of 2030 output meshes non-closed, gpu-cpu: 23 of 2030 output meshes non-closed |
| fixed | Medium ×10 | union | 0.0e+00 (2030) | 0.0e+00 (120) | 1.8e-08 (2030) | 1.8e-08 (2030) | 5.0e-09 (2030) | 1.3e-08 (120) | 0 (2030) | 0 (2030) | cpu-only: 7 of 2030 output meshes non-closed, gpu-cpu: 7 of 2030 output meshes non-closed, gpu-only: 1 of 120 audited meshes non-closed |
| fixed | Medium ×10 | intersection | 0.0e+00 (2030) | 0.0e+00 (120) | 4.7e-09 (2030) | 4.7e-09 (2030) | 6.6e-09 (2030) | 6.3e-09 (120) | 0 (2030) | 0 (2030) | cpu-only: 9 of 2030 output meshes non-closed, gpu-cpu: 9 of 2030 output meshes non-closed |
| fixed | Huge ×1 | difference | 0.0e+00 (204) | 3.4e-12 (12) | 2.6e-09 (204) | 2.6e-09 (204) | 3.9e-09 (204) | 2.9e-09 (12) | 0 (204) | **NONZERO** 4 at pose 131 (8.8e-06; 8/204 poses) | cpu-only: 2 of 204 output meshes non-closed, gpu-cpu: 2 of 204 output meshes non-closed |
| fixed | Huge ×1 | union | 0.0e+00 (204) | 3.2e-11 (12) | 1.2e-08 (22) | 1.2e-08 (22) | 4.8e-09 (22) | 8.1e-09 (2) | 0 (204) | **NONZERO** 6 at pose 177 (1.3e-05; 64/204 poses) | none |
| fixed | Huge ×1 | intersection | 0.0e+00 (204) | 5.7e-11 (12) | 4.1e-09 (22) | 4.1e-09 (22) | 6.1e-09 (22) | 4.2e-09 (2) | 0 (204) | **NONZERO** 4 at pose 145 (3.9e-05; 47/204 poses) | none |
| fixed | Huge ×10 | difference | 0.0e+00 (2030) | 2.9e-11 (120) | 2.6e-09 (150) | 2.6e-09 (210) | 3.9e-09 (160) | 3.9e-09 (20) | 0 (2030) | **NONZERO** 12 at pose 334 (2.6e-05; 47/2030 poses) | cpu-only: 10 of 2030 output meshes non-closed, gpu-cpu: 10 of 2030 output meshes non-closed |
| fixed | Huge ×10 | union | 0.0e+00 (1030) | 6.3e-10 (120) | 1.2e-08 (60) | 1.2e-08 (60) | 4.8e-09 (60) | 1.2e-08 (20) | 0 (1030) | **NONZERO** 12 at pose 334 (2.6e-05; 307/1030 poses) | none |
| fixed | Huge ×10 | intersection | 0.0e+00 (1030) | 7.4e-10 (120) | 4.4e-09 (60) | 4.3e-09 (60) | 6.1e-09 (60) | 6.0e-09 (20) | 0 (1030) | **NONZERO** 6 at pose 909 (5.6e-05; 272/1030 poses) | cpu-only: 2 of 1030 output meshes non-closed, gpu-cpu: 2 of 1030 output meshes non-closed |
| fixed | Giant ×1 | difference | 0.0e+00 (204) | 9.1e-13 (12) | 2.6e-09 (26) | 2.6e-09 (27) | 3.8e-09 (28) | 2.7e-09 (3) | 0 (204) | **NONZERO** 6 at pose 163 (2.7e-06; 19/204 poses) | cpu-only: 1 of 204 output meshes non-closed, gpu-cpu: 1 of 204 output meshes non-closed |
| fixed | Giant ×1 | union | 0.0e+00 (204) | 9.1e-12 (12) | 1.0e-08 (12) | 9.9e-09 (12) | 4.7e-09 (12) | 8.1e-09 (2) | 0 (204) | **NONZERO** 16 at pose 81 (7.1e-06; 164/204 poses) | none |
| fixed | Giant ×1 | intersection | 0.0e+00 (204) | 2.5e-11 (12) | 4.0e-09 (12) | 4.1e-09 (12) | 6.0e-09 (12) | 4.1e-09 (2) | 0 (204) | **NONZERO** 14 at pose 22 (3.1e-05; 177/204 poses) | none |
| fixed | Giant ×10 | difference | 0.0e+00 (1230) | 3.0e-11 (60) | 2.6e-09 (20) | 2.6e-09 (20) | 3.8e-09 (20) | 3.8e-09 (10) | 0 (1230) | **NONZERO** 26 at pose 864 (1.2e-05; 121/1230 poses) | cpu-only: 7 of 1230 output meshes non-closed, gpu-cpu: 7 of 1230 output meshes non-closed |
| fixed | Giant ×10 | union | 0.0e+00 (630) | 2.2e-10 (60) | - | - | - | 2.2e-10 (60) | 0 (630) | **NONZERO** 16 at pose 423 (7.1e-06; 514/630 poses) | cpu-only: 1 of 630 output meshes non-closed, gpu-cpu: 1 of 630 output meshes non-closed |
| fixed | Giant ×10 | intersection | 0.0e+00 (630) | 4.8e-10 (60) | - | - | - | 4.8e-10 (60) | 0 (630) | **NONZERO** 18 at pose 367 (3.9e-05; 528/630 poses) | cpu-only: 1 of 630 output meshes non-closed, gpu-cpu: 1 of 630 output meshes non-closed |
| scaled | Small ×1 | difference | 0.0e+00 (204) | 0.0e+00 (12) | 1.1e-08 (204) | 1.1e-08 (204) | 1.7e-08 (204) | 1.2e-08 (12) | 0 (204) | 0 (204) | none |
| scaled | Small ×10 | difference | 0.0e+00 (2030) | 0.0e+00 (120) | 4.0e-08 (1880) | 4.0e-08 (2030) | 4.3e-08 (2030) | 1.6e-08 (110) | 0 (2030) | 0 (2030) | none |
| scaled | Huge ×1 | difference | 0.0e+00 (204) | 3.4e-13 (12) | 3.8e-09 (88) | 3.8e-09 (48) | 4.0e-09 (69) | 3.7e-09 (4) | 0 (204) | **NONZERO** 6 at pose 151 (9.2e-06; 23/204 poses) | cpu-only: 17 of 204 output meshes non-closed, gpu-cpu: 17 of 204 output meshes non-closed |
| scaled | Huge ×10 | difference | 0.0e+00 (2030) | 5.2e-11 (120) | 3.8e-09 (40) | 3.8e-09 (40) | 4.0e-09 (60) | 4.0e-09 (20) | 0 (2030) | **NONZERO** 48 at pose 1134 (7.3e-05; 208/2030 poses) | cpu-only: 197 of 2030 output meshes non-closed, gpu-cpu: 197 of 2030 output meshes non-closed, gpu-only: 9 of 120 audited meshes non-closed |
| scaled | Giant ×1 | difference | 0.0e+00 (204) | 4.1e-12 (12) | 3.2e-09 (11) | 3.2e-09 (8) | 3.2e-09 (9) | 2.5e-09 (2) | 0 (204) | **NONZERO** 14 at pose 122 (4.2e-06; 102/204 poses) | cpu-only: 45 of 204 output meshes non-closed, gpu-cpu: 45 of 204 output meshes non-closed, gpu-only: 3 of 12 audited meshes non-closed |
| scaled | Giant ×10 | difference | 1.8e-16 (570) | 2.2e-10 (70) | 4.0e-09 (20) | 4.0e-09 (20) | 3.5e-09 (20) | 3.2e-09 (10) | 0 (570) | **NONZERO** 14 at pose 122 (4.2e-06; 263/570 poses) | cpu-only: 178 of 570 output meshes non-closed, gpu-cpu: 178 of 570 output meshes non-closed, gpu-only: 16 of 70 audited meshes non-closed |

Cells with a nonzero `worst_triangle_delta_vs_cpu`: 16: fixed Huge ×1 difference gpu-only; fixed Huge ×1 union gpu-only; fixed Huge ×1 intersection gpu-only; fixed Huge ×10 difference gpu-only; fixed Huge ×10 union gpu-only; fixed Huge ×10 intersection gpu-only; fixed Giant ×1 difference gpu-only; fixed Giant ×1 union gpu-only; fixed Giant ×1 intersection gpu-only; fixed Giant ×10 difference gpu-only; fixed Giant ×10 union gpu-only; fixed Giant ×10 intersection gpu-only; scaled Huge ×1 difference gpu-only; scaled Huge ×10 difference gpu-only; scaled Giant ×1 difference gpu-only; scaled Giant ×10 difference gpu-only.

### Crater output meshes: full-pose validation

Every pose a Crater job computed, recomputed untimed by `validate.py` (`cpu-only`, one pair per call, same pose sequence) and its output mesh run through `Mesh::topology_report`. `gpu-cpu` bakes the identical mesh (same triangle counts and volumes on every pose); `gpu-only` previews are checked only on their audited, materialized calls. Competitor runners check every output themselves (boundary, non-manifold and orientation counts after their clocks).

| Cutter | Size | Op | poses checked | non-closed output meshes | rate | max non-manifold edges | max boundary edges |
|---|---|---|---:|---:|---:|---:|---:|
| fixed | Small | difference | 2030 | 2 | 0.10% | 1 | 0 |
| fixed | Medium | difference | 2030 | 23 | 1.13% | 1 | 0 |
| fixed | Huge | difference | 2030 | 10 | 0.49% | 1 | 0 |
| fixed | Giant | difference | 1230 | 7 | 0.57% | 1 | 0 |
| fixed | Small | union | 2030 | 1 | 0.05% | 1 | 0 |
| fixed | Medium | union | 2030 | 7 | 0.34% | 1 | 0 |
| fixed | Huge | union | 1030 | 0 | 0.00% | 0 | 0 |
| fixed | Giant | union | 630 | 1 | 0.16% | 1 | 0 |
| fixed | Small | intersection | 2030 | 1 | 0.05% | 1 | 0 |
| fixed | Medium | intersection | 2030 | 9 | 0.44% | 1 | 0 |
| fixed | Huge | intersection | 1030 | 2 | 0.19% | 1 | 0 |
| fixed | Giant | intersection | 630 | 1 | 0.16% | 1 | 0 |
| scaled | Small | difference | 2030 | 0 | 0.00% | 0 | 0 |
| scaled | Huge | difference | 2030 | 197 | 9.70% | 2 | 0 |
| scaled | Giant | difference | 570 | 178 | 31.23% | 4 | 0 |

### Inclusion-exclusion and plausibility per engine (fixed cutter; same poses across the three operations)

max over poses of |V(A∪B) + V(A∩B) − V(A) − V(B)| / (V(A)+V(B)) and |V(A−B) − (V(A) − V(A∩B))| / V(A); plausible = 0 < V(A−B) < V(A), max(V(A),V(B)) ≤ V(A∪B) ≤ V(A)+V(B), 0 < V(A∩B) ≤ min(V(A),V(B)).

| Case | Engine / lane | poses | union+intersection | difference | plausible |
|---|---|---:|---:|---:|---|
| Small ×1 | cpu-only | 204 | 2.3e-08 | 3.5e-08 | yes |
| Small ×1 | gpu-cpu | 204 | 2.3e-08 | 3.5e-08 | yes |
| Small ×1 | gpu-only | 12 | 2.6e-09 | 1.7e-09 | yes |
| Small ×1 | Manifold | 204 | 2.2e-09 | 3.4e-09 | yes |
| Small ×1 | MeshLib | 204 | 9.7e-09 | 6.1e-10 | yes |
| Small ×1 | Trueform | 204 | 9.7e-09 | 3.6e-10 | yes |
| Small ×10 | cpu-only | 2030 | 4.1e-08 | 7.5e-08 | yes |
| Small ×10 | gpu-cpu | 2030 | 4.1e-08 | 7.5e-08 | yes |
| Small ×10 | gpu-only | 120 | 2.8e-09 | 1.9e-08 | yes |
| Small ×10 | Manifold | 2030 | 2.2e-09 | 3.4e-09 | yes |
| Small ×10 | MeshLib | 2030 | 1.2e-08 | 2.6e-09 | yes |
| Small ×10 | Trueform | 2030 | 1.1e-08 | 5.3e-10 | yes |
| Medium ×1 | cpu-only | 204 | 3.0e-09 | 1.6e-09 | yes |
| Medium ×1 | gpu-cpu | 204 | 3.0e-09 | 1.6e-09 | yes |
| Medium ×1 | gpu-only | 12 | 2.7e-09 | 1.6e-09 | yes |
| Medium ×1 | Manifold | 204 | 8.8e-11 | 1.1e-10 | yes |
| Medium ×1 | MeshLib | 204 | 9.7e-09 | 6.5e-11 | yes |
| Medium ×1 | Trueform | 204 | 9.7e-09 | 4.7e-11 | yes |
| Medium ×10 | cpu-only | 2030 | 3.1e-09 | 3.2e-09 | yes |
| Medium ×10 | gpu-cpu | 2030 | 3.1e-09 | 3.2e-09 | yes |
| Medium ×10 | gpu-only | 120 | 2.7e-09 | 3.2e-09 | yes |
| Medium ×10 | Manifold | 2030 | 8.8e-11 | 1.1e-10 | yes |
| Medium ×10 | MeshLib | 2030 | 1.1e-08 | 4.3e-10 | yes |
| Medium ×10 | Trueform | 2030 | 1.1e-08 | 5.7e-11 | yes |
| Huge ×1 | cpu-only | 204 | 3.0e-09 | 6.7e-10 | yes |
| Huge ×1 | gpu-cpu | 204 | 3.0e-09 | 6.7e-10 | yes |
| Huge ×1 | gpu-only | 12 | 2.7e-09 | 3.1e-11 | yes |
| Huge ×1 | Manifold | 22 | 1.6e-11 | 4.8e-11 | yes |
| Huge ×1 | MeshLib | 22 | 8.4e-09 | 6.3e-12 | yes |
| Huge ×1 | Trueform | 22 | 8.4e-09 | 4.9e-12 | yes |
| Huge ×10 | cpu-only | 1030 | 3.2e-09 | 3.5e-09 | yes |
| Huge ×10 | gpu-cpu | 1030 | 3.2e-09 | 3.5e-09 | yes |
| Huge ×10 | gpu-only | 60 | 2.7e-09 | 6.1e-11 | yes |
| Huge ×10 | Manifold | 60 | 1.6e-11 | 4.8e-11 | yes |
| Huge ×10 | MeshLib | 60 | 8.5e-09 | 1.3e-11 | yes |
| Huge ×10 | Trueform | 60 | 8.5e-09 | 6.5e-12 | yes |
| Giant ×1 | cpu-only | 204 | 3.0e-09 | 9.0e-10 | yes |
| Giant ×1 | gpu-cpu | 204 | 3.0e-09 | 9.0e-10 | yes |
| Giant ×1 | gpu-only | 12 | 2.7e-09 | 6.7e-11 | yes |
| Giant ×1 | Manifold | 12 | 9.0e-12 | 9.0e-12 | yes |
| Giant ×1 | MeshLib | 12 | 7.7e-09 | 3.3e-12 | yes |
| Giant ×1 | Trueform | 12 | 7.7e-09 | 1.2e-12 | yes |
| Giant ×10 | cpu-only | 630 | 3.1e-09 | 9.0e-10 | yes |
| Giant ×10 | gpu-cpu | 630 | 3.1e-09 | 9.0e-10 | yes |
| Giant ×10 | gpu-only | 30 | 2.7e-09 | 5.5e-11 | yes |

Scaled cutter, Difference: 0 < V(A−B) < V(A) on every pose of every engine: yes.

### Control: Difference ×1 without temporal reuse, fixed cutter (ms)

Calls alternate between two fingerprint-distinct copies of the cutter and GPU lanes run with `CRATER_SURFACE_INCREMENTAL_CLASSIFICATION=0`, so no call reuses the previous pose's classification. Compare with the Difference ×1 table above.

| Case | Lane | one-hit | median | p95 | p99 | n | median vs reuse-on median |
|---|---|---:|---:|---:|---:|---:|---:|
| Small ×1 | 1 `cpu-only` (CPU, mesh in host memory) | 9.197 | 7.705 | 9.036 | 9.639 | 100 | 1.28x |
| Small ×1 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 9.915 | 6.890 | 7.833 | 8.123 | 100 | 1.17x |
| Small ×1 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 10.57 | 6.952 | 7.680 | 8.076 | 100 | 1.32x |
| Medium ×1 | 1 `cpu-only` (CPU, mesh in host memory) | 14.07 | 9.944 | 11.20 | 12.34 | 100 | 1.15x |
| Medium ×1 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 10.42 | 7.127 | 8.290 | 8.987 | 100 | 1.43x |
| Medium ×1 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 11.86 | 8.861 | 11.50 | 12.37 | 100 | 1.99x |
| Huge ×1 | 1 `cpu-only` (CPU, mesh in host memory) | 16.33 | 15.27 | 18.75 | 22.18 | 100 | 1.09x |
| Huge ×1 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 19.23 | 13.75 | 16.41 | 17.90 | 100 | 1.34x |
| Huge ×1 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 10.44 | 9.828 | 12.30 | 15.05 | 100 | 1.39x |
| Giant ×1 | 1 `cpu-only` (CPU, mesh in host memory) | 32.56 | 34.25 | 45.58 | 55.92 | 100 | 1.28x |
| Giant ×1 | 2 `gpu-cpu`, bake (GPU candidates + CPU plan bake, mesh in host memory) | 27.24 | 31.24 | 40.37 | 45.50 | 100 | 1.42x |
| Giant ×1 | 3 `gpu-only` (GPU preview, render buffers resident, fence) | 21.89 | 20.02 | 23.68 | 30.92 | 100 | 1.62x |

### Site summary: Difference medians, fixed 30,400-triangle cutter (2026-11-07)

Medians in ms per call, Difference. Lanes: `cpu-only` = CPU, mesh in host memory; `gpu-cpu` = GPU → CPU (bake variant: GPU candidates, CPU plan bake), mesh in host memory; `gpu-only` = GPU preview, render buffers resident. Competitors are CPU libraries, mesh in host memory.

| Case | input triangles | cpu-only med ms | gpu-cpu med ms | gpu-only med ms | Trueform med ms | MeshLib med ms | Manifold med ms | best competitor |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Small ×1 | 31,360 | 6.011 | 5.873 | 5.284 | 9.983 | 5.665 | 12.04 | MeshLib |
| Medium ×1 | 60,800 | 8.634 (invalid outputs) | 4.968 (invalid outputs) | 4.446 (audited sample only) | 15.40 | 9.682 | 21.61 | MeshLib |
| Huge ×1 | 553,664 | 14.05 (invalid outputs) | 10.23 (invalid outputs) | 7.065 (audited sample only) | 27.50 | 47.85 | 112.2 | Trueform |
| Giant ×1 | 2,682,304 | 26.67 (invalid outputs) | 22.05 (invalid outputs) | 12.33 (audited sample only) | 70.41 | 203.3 | 503.1 | Trueform |
| Small ×10 | 313,600 | 69.81 (invalid outputs) | 71.78 (invalid outputs) | 94.38 (audited sample only) | 109.0 | 57.62 | 138.8 | MeshLib |
| Medium ×10 | 608,000 | 105.7 (invalid outputs) | 66.83 (invalid outputs) | 56.24 (audited sample only) | 205.0 | 76.92 | 201.5 | MeshLib |
| Huge ×10 | 5,536,640 | 110.7 (invalid outputs) | 108.4 (invalid outputs) | 89.66 (audited sample only) | 266.2 | 441.0 | 1053.0 | Trueform |
| Giant ×10 | 26,823,040 | 333.1 (invalid outputs) | 217.4 (invalid outputs) | 160.6 (audited sample only) | 928.2 | 1730.6 | 4303.7 | Trueform |

### Site summary: Difference medians, scaled cutter, both operands grow (2026-11-07)

Medians in ms per call, Difference. Lanes: `cpu-only` = CPU, mesh in host memory; `gpu-cpu` = GPU → CPU (bake variant: GPU candidates, CPU plan bake), mesh in host memory; `gpu-only` = GPU preview, render buffers resident. Competitors are CPU libraries, mesh in host memory.

| Case | input triangles | cpu-only med ms | gpu-cpu med ms | gpu-only med ms | Trueform med ms | MeshLib med ms | Manifold med ms | best competitor |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Small ×1 | 1,920 | 1.771 | 1.759 | 1.996 | 7.094 | 0.760 | 1.950 | MeshLib |
| Medium ×1 | 60,800 | 8.634 (invalid outputs) | 4.968 (invalid outputs) | 4.446 (audited sample only) | 15.40 | 9.682 | 21.61 | MeshLib |
| Huge ×1 | 1,046,528 | 18.70 (invalid outputs) | 15.55 (invalid outputs) | 12.35 (audited sample only) | 40.43 | 82.14 | 192.2 | Trueform |
| Giant ×1 | 5,303,808 | 51.66 (invalid outputs) | 43.62 (invalid outputs) | 43.58 (invalid outputs) | 125.9 | 359.8 | 957.6 | Trueform |
| Small ×10 | 19,200 | 18.30 | 23.80 | 24.08 | 69.56 | 11.62 | 19.02 | MeshLib |
| Medium ×10 | 608,000 | 105.7 (invalid outputs) | 66.83 (invalid outputs) | 56.24 (audited sample only) | 205.0 | 76.92 | 201.5 | MeshLib |
| Huge ×10 | 10,465,280 | 239.5 (invalid outputs) | 226.0 (invalid outputs) | 166.0 (invalid outputs) | 546.2 | 852.3 | 1754.7 | Trueform |
| Giant ×10 | 53,038,080 | 683.3 (invalid outputs) | 477.0 (invalid outputs) | 456.0 (invalid outputs) | 1121.5 | 3394.5 | 7788.3 | Trueform |
<!-- END GENERATED -->

# GPU point-to-surface rigid ICP vs CPU and Trueform (2026-11-07)

`GpuPreparedMeshQuery::prepare_rigid_icp(source, options)` (module
`gpu_registration`, `gpu_registration.wgsl`) runs the
`register_points_to_prepared_surface` loop on the GPU. It uses the same
options, validation, evenly spaced samples, distance gate, trimming, robust
kernels, Horn rotation, composition and convergence tests.

Every iteration of a run is encoded into **one submission** (in browsers;
natively, since 2026-11-08, a pipelined submission that stops encoding
once the run converged, see [Pipelined submission](#pipelined-submission-2026-11-08)),
and **one readback** returns the transform and the report. In browsers each readback
costs about 2 ms, so a loop with one round trip per iteration would lose
there. A converged or failed run zeroes the indirect dispatch arguments, so
the remaining encoded iterations launch nothing. Runs over 64 iterations are
submitted in chunks and stop early between chunks.

## Wave 16: CPU lane on the exact closest-triangle hierarchy (2026-11-17)

The changes and the method are in GPU_POINT_TO_PLANE_ICP_SCREEN.md, wave 16
(same holds, same builds). Point-to-point here: MeshLib 3.2.0.29
`ICPMethod::PointToPoint` on the rigid screen's own source (exported with
`CRATER_ICP_EXPORT`), Crater `icp-gpu-screen`; 4,096 samples (482 at Small).

| Case | MeshLib (cap 50 / cap 3) | cpu, 50 it: base -> new (dev harness) | cpu, 50 it (screen) vs MeshLib | cpu, 3 it: base -> new (dev harness) | cpu, 3 it (screen) vs MeshLib cap 3 | gpu-cpu vs MeshLib | gpu-only vs MeshLib |
|---|---|---|---|---|---|---|---|
| Small x1 | 4.223 / 0.346 ms | 24.8 -> 14.2 ms | 0.42x | 2.222 -> 1.167 ms | 0.41x | 1.86x | 1.87x |
| Medium x1 | 30.3 / 2.691 ms | 60.8 -> 68.6 ms | 0.73x | 6.143 -> 5.370 ms | 0.68x | 5.57x | 5.59x |
| Huge x1 | 61.5 / 9.754 ms | 116.7 -> 106.8 ms | 0.92x | 12.3 -> 27.0 ms | 1.33x | 8.55x | 8.55x |
| Giant x1 | 110.3 / 16.6 ms | 274.3 -> 146.0 ms | 1.49x | 40.8 -> 13.5 ms | 1.54x | 12.56x | 12.58x |

- **cpu lane against MeshLib:** ahead at Giant (1.49x at 50 iterations,
  1.54x at 3) and at Huge with 3 iterations (1.33x); 0.41-0.92x below.
- **GPU lanes:** 1.9-12.6x ahead of MeshLib at every size.
- The retained wave 16 hashes agree at 1, 2, 7 and 32 threads. The
  point-to-plane section lists the values and paired ×1 timing evidence.

A wave 17 replay compared the Small and Medium 3- and 50-iteration rigid results at 1, 2, 7 and 32 threads. Every final hash agreed with baseline `8e6a1a27`. Paired wave 17 hashes (`results/2026-11-17-windows-w17-exact-distance/icp-slice-hashes.json`)

Full table (milliseconds):

| Case | Engine | one-hit | median | p95 | p99 | n per round x rounds | MeshLib / this |
|---|---|---|---|---|---|---|---|
| Small x1 | MeshLib 3.2.0.29 | 6.294 | 4.223 | 6.763 | 8.399 | 300 x 2 | - |
| Small x1 | MeshLib 3.2.0.29, 3-iteration cap | 0.673 | 0.346 | 0.857 | 1.432 | 300 x 1 | - |
| Small x1 | Crater cpu-only, new | 11.5 | 10.0 | 12.9 | 18.3 | 99 x 2 | 0.42x |
| Small x1 | Crater gpu-cpu, new | 3.620 | 2.271 | 2.355 | 4.420 | 99 x 2 | 1.86x |
| Small x1 | Crater gpu-only, new | 2.278 | 2.253 | 2.283 | 4.363 | 99 x 2 | 1.87x |
| Small x1 | Crater cpu-only, new, 3-iteration cap | 1.029 | 0.835 | 1.252 | 1.515 | 99 x 2 | 0.41x |
| Small x1 | Crater cpu (dev harness), new | - | 14.2 | 15.3 | - | 20 x 1 | 0.30x |
| Small x1 | Crater cpu (dev harness), base 8e6a1a27 | - | 24.8 | 26.3 | - | 20 x 1 | 0.17x |
| Small x1 | Crater cpu (dev harness), new, 3-iteration cap | - | 1.167 | 1.414 | - | 60 x 1 | 0.30x |
| Small x1 | Crater cpu (dev harness), base 8e6a1a27, 3-iteration cap | - | 2.222 | 2.316 | - | 60 x 1 | 0.16x |
| Medium x1 | MeshLib 3.2.0.29 | 24.5 | 30.3 | 41.2 | 49.9 | 300 x 2 | - |
| Medium x1 | MeshLib 3.2.0.29, 3-iteration cap | 2.897 | 2.691 | 3.706 | 4.082 | 300 x 1 | - |
| Medium x1 | Crater cpu-only, new | 51.5 | 41.3 | 50.2 | 61.3 | 99 x 2 | 0.73x |
| Medium x1 | Crater gpu-cpu, new | 19.5 | 5.431 | 5.537 | 6.514 | 99 x 2 | 5.57x |
| Medium x1 | Crater gpu-only, new | 5.481 | 5.415 | 5.448 | 7.011 | 99 x 2 | 5.59x |
| Medium x1 | Crater cpu-only, new, 3-iteration cap | 4.050 | 3.929 | 4.828 | 6.270 | 99 x 2 | 0.68x |
| Medium x1 | Crater cpu (dev harness), new | - | 68.6 | 72.1 | - | 20 x 1 | 0.44x |
| Medium x1 | Crater cpu (dev harness), base 8e6a1a27 | - | 60.8 | 67.7 | - | 20 x 1 | 0.50x |
| Medium x1 | Crater cpu (dev harness), new, 3-iteration cap | - | 5.370 | 6.194 | - | 60 x 1 | 0.50x |
| Medium x1 | Crater cpu (dev harness), base 8e6a1a27, 3-iteration cap | - | 6.143 | 7.349 | - | 60 x 1 | 0.44x |
| Huge x1 | MeshLib 3.2.0.29 | 67.7 | 61.5 | 79.8 | 88.9 | 100 x 2 | - |
| Huge x1 | MeshLib 3.2.0.29, 3-iteration cap | 9.473 | 9.754 | 16.7 | 21.6 | 100 x 1 | - |
| Huge x1 | Crater cpu-only, new | 150.2 | 66.8 | 131.5 | 227.2 | 40 x 2 | 0.92x |
| Huge x1 | Crater gpu-cpu, new | 24.2 | 7.192 | 7.309 | 8.778 | 40 x 2 | 8.55x |
| Huge x1 | Crater gpu-only, new | 7.193 | 7.194 | 7.303 | 8.861 | 40 x 2 | 8.55x |
| Huge x1 | Crater cpu-only, new, 3-iteration cap | 6.645 | 7.344 | 15.0 | 30.9 | 60 x 2 | 1.33x |
| Huge x1 | Crater cpu (dev harness), new | - | 106.8 | 172.2 | - | 8 x 1 | 0.58x |
| Huge x1 | Crater cpu (dev harness), base 8e6a1a27 | - | 116.7 | 136.4 | - | 8 x 1 | 0.53x |
| Huge x1 | Crater cpu (dev harness), new, 3-iteration cap | - | 27.0 | 66.1 | - | 40 x 1 | 0.36x |
| Huge x1 | Crater cpu (dev harness), base 8e6a1a27, 3-iteration cap | - | 12.3 | 13.8 | - | 40 x 1 | 0.79x |
| Giant x1 | MeshLib 3.2.0.29 | 126.5 | 110.3 | 175.7 | 179.3 | 30 x 2 | - |
| Giant x1 | MeshLib 3.2.0.29, 3-iteration cap | 13.6 | 16.6 | 21.2 | 22.7 | 30 x 1 | - |
| Giant x1 | Crater cpu-only, new | 74.8 | 73.8 | 112.7 | 112.7 | 15 x 2 | 1.49x |
| Giant x1 | Crater gpu-cpu, new | 33.9 | 8.783 | 8.909 | 8.909 | 15 x 2 | 12.56x |
| Giant x1 | Crater gpu-only, new | 8.777 | 8.765 | 9.739 | 9.739 | 15 x 2 | 12.58x |
| Giant x1 | Crater cpu-only, new, 3-iteration cap | 9.944 | 10.7 | 12.1 | 12.5 | 25 x 2 | 1.54x |
| Giant x1 | Crater cpu (dev harness), new | - | 146.0 | 483.3 | - | 4 x 1 | 0.76x |
| Giant x1 | Crater cpu (dev harness), base 8e6a1a27 | - | 274.3 | 350.6 | - | 4 x 1 | 0.40x |
| Giant x1 | Crater cpu (dev harness), new, 3-iteration cap | - | 13.5 | 17.8 | - | 20 x 1 | 1.22x |
| Giant x1 | Crater cpu (dev harness), base 8e6a1a27, 3-iteration cap | - | 40.8 | 47.7 | - | 20 x 1 | 0.41x |

### Not done / next steps

- Small and Medium CPU lane (0.41-0.73x): the serial part of each iteration
  dominates (see the point-to-plane section).
- x10 rigid batches were not re-measured in this wave.

## Per iteration

- **Closest points.** The prepared closest-point kernels; see the kernel
  choice below.
- **Gate and trimming.** The distance gate, then an **exact** radix select
  (8-bit digits) of the trimmed count's 64-bit key (d², sample index). Ties
  break by sample index as in the CPU sort, and the index bytes are skipped
  when no tie needs breaking. The trimmed count `ceil(candidates × trim)` is
  computed exactly in integer arithmetic.
- **Moments and fit.** Robust-weighted moments with compensated sums:
  - means, accumulating Σw·(q − p) so translations stay accurate far from
    the origin;
  - centered scatter of source and target, and the cross-covariance;
  - rank and reflection checks, then Horn's quaternion from an unrolled
    Jacobi eigensolver;
  - the fixed-pair residual after the update, measured directly.
- **Final pass.** Final selection and statistics, with the median from two
  more exact selections. Fused runs do it in one `final_fused` workgroup per
  registration instead of about 60 dependent dispatches.
- **Fused small batches.** Up to 2^15 samples, one 256-thread workgroup
  (`iteration_fused`) runs everything after the closest points and writes
  the next iteration's queries. That makes 3 dispatches per iteration
  instead of about 30, all of them direct.
- **Uniformity.** All barrier-bearing kernels read their halt flags through
  `workgroupUniformLoad`, as browsers' uniformity analysis requires.

## Batches

`prepare_rigid_icp_batch(sources, options)` (and
`prepare_point_to_plane_icp_batch`) prepares several registrations against
one prepared mesh with shared options; `set_initial_transforms` gives each
its own start. Every iteration's dispatches serve all registrations: one
closest-point dispatch over every registration's queries, one fused
workgroup per registration (`workgroup_id.x`), a per-registration state
block (with the registration's sample range) and record block. Sample
indices are global, which orders tie-breaks exactly as the local indices
did, so **each registration's result is bit-identical to its own run**
(`gpu_registration_batch`). Errors stay per registration. Batches with a
source above 2^15 samples run their registrations one after another.

Before batches, ×N registrations scaled linearly: runs on one queue execute
in order and every dispatch of a run depends on the previous one.

## Lanes and resident runs

- `run()` / `submit()` + `finish()`: the result on the host (**gpu-cpu**).
- `submit_resident()`: `wait()` is the completion fence and
  `state_buffer()` holds the pose on the GPU (per registration a 336-byte
  block: rotation xyzw at byte 0, translation at 16, termination at 144,
  error code at 132) (**gpu-only**); `download()` returns the same result
  as `finish()`. Batches have `submit_resident()` too.
- Only the pipelines of the chosen path are created: a fused run creates 4
  (transform, `iteration_fused`, `final_fused`, plus the closest-point
  kernels) instead of all ~31.

## Browser compile time (FXC)

`gpu_registration_dx12` compiles every entry point through D3D12's FXC
(as Chrome and Edge on Windows) and prints the time per pipeline
(`CRATER_DX12_ENTRIES` limits it to a list of entries). 7950X, loaded
host, so ±30%:

| Pipeline | Rigid | Similarity | Point-to-plane |
|---|---:|---:|---:|
| `iteration_fused` / `iteration_fused_plane`, before | 94–123 s | 124–145 s | 100–165 s |
| `iteration_fused` / `iteration_fused_plane`, now | 20 s | 22 s | 34 s |
| `final_fused`, before / now | 55–61 s / 14 s | (shared) | 79 s / 14 s |
| `moments_a` (multi-dispatch), before / now | 31–33 s / 8 s | (shared) | 41 s / 8 s |
| every other kernel | ≤ 3 s each (solve passes up to 10 s) | | |

The cost was the eight-value workgroup reduction over a 2048-entry
workgroup array, which FXC unrolls and tracks slowly. It now sums two vec4
trees over one 256-entry vec4 array (variants measured: eight scalar trees
12/27/7 s but 0.8 ms slower per Small run; one tree over two vec4 arrays
41/45/31 s; unrolled eight-way sums no faster). A fused run compiles only
`transform_points`, `iteration_fused` and `final_fused` (plus plane normals
and the closest-point kernels): about 35 s for rigid and 50 s for
point-to-plane on a cold browser cache, down from about 3 and 4 minutes. The whole test (every entry of all three variants) takes 191 s, down from 635 s.

Runtime cost, same lock hold, interleaved, 4 runs each (GPU median ms,
before → after): point-to-plane Small ×1 1.27 → 1.33 (+4%), Small ×10
sequential 10.2 → 10.7, Small ×10 batch 1.73 → 1.75, Medium ×1 2.00 → 2.05;
rigid Small ×1 2.27 → 2.33, Medium ×1 5.8 → 5.55. The matrix below was
measured before this change.

## Contract differences

- **Precision.** The GPU uses f32 closest points and transforms, where the
  CPU certifies f64 closest points.
- **Tolerance floor.** Rank, eigengap and reflection tolerances below 1e-6
  (`GPU_DEGENERACY_TOLERANCE_FLOOR`) are raised to it.
- **Report.** The per-sample provenance (`final_correspondences`) is not
  produced; `GpuRigidIcpReport` has every other `RigidIcpReport` field.
- **Errors.** Errors are the CPU `RegistrationError` variants.

## Tests

`gpu_registration` passes natively, with both the fused and the
multi-dispatch path (`CRATER_ICP_FUSED=1|0`), and at WebGPU default
limits. It checks the transform within 2e-4, the termination and the
iteration count exactly, the RMS, median and maximum within 1e-3 relative,
and the first iterations' candidate, retained and RMS values.

| Case | Termination and iterations |
|---|---|
| default options | MaximumIterations, 50 |
| all samples, no trim | MaximumIterations, 50 |
| Cauchy kernel with gate and trim 0.75 | MaximumIterations, 50 |
| converged step | ConvergedStep, 41 |
| converged error | ConvergedError, 35 |
| 140-iteration chunked run | ConvergedStep, 96 |

Observed transform differences are below 3.2e-6. A collinear source and a
fully gated source return the CPU's exact error.

## Pipelined submission (2026-11-08)

Branch `gpu-w6/icp-fusion`. This is the point-to-plane change described
in [GPU_POINT_TO_PLANE_ICP_SCREEN.md](GPU_POINT_TO_PLANE_ICP_SCREEN.md#pipelined-submission-2026-11-08);
the code path is shared.

- **Pipelined chunks.** Natively, a run of up to 64 iterations goes out
  in chunks of 1, 2, 4 and 8 iterations, then 8 at a time, instead of
  being encoded whole before its first dispatch. Encoding costs about
  5 µs of host time per dispatch.
- **Early stop.** From the third chunk on, each chunk ends with a
  done-flag readback, and the host stops encoding once every
  registration is done. One chunk always stays queued ahead of the
  flag being read.
- **Results.** They are bit-identical to the single submission
  (`gpu_registration_pipeline`). Browsers keep the single submission.
- **Rigid runs.** The default options run all 50 iterations
  (MaximumIterations), so the early stop saves nothing here. Only the
  overlap of encoding and execution helps.

Probes (same hold, gpu-only, 50 iterations): doubling the closest-point
dispatches adds 0.8 ms on Small (16 µs per iteration) and 3.0 ms on
Medium (60 µs per iteration). A Medium iteration is about 110 µs: about
60 µs of closest points and 50 µs in the one-workgroup `iteration_fused`.
To reach 5× Trueform on single runs (Medium: 16.05 / 5 = 3.2 ms for 50
iterations, 64 µs each), these two dependent kernels would both have to
get about twice as fast. Neither can be overlapped within a single run.

Why one dispatch per iteration (last-workgroup-done) and a persistent
dispatch were not built: WGSL has no device-scope release/acquire. The
workgroup that finishes last would read the closest points of other
workgroups without a guarantee that they are visible (NVIDIA's L1 is not
coherent across SMs), so the exact contract could not be promised.
WebGPU also gives no forward-progress guarantee across workgroups.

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
| Small ×1 (50 it) | cpu-only |  | 16.83 | 20.48 / 24.08 / 24.98 |  | — | 0.3×, 0.3×, 0.3× |
|  | gpu-only | 2.40 / 2.72 / 3.40 | 2.58 | 2.28 / 2.31 / 2.31 | -5% | 8.7×, 10.0×, 10.4× | 2.4×, 2.8×, 2.8× |
|  | gpu-cpu | 2.46 / 2.72 / 2.73 | 3.59 | 2.33 / 3.40 / 3.65 | -5% | 8.5×, 6.8×, 6.6× | 2.3×, 1.9×, 1.8× |
| Medium ×1 (50 it) | cpu-only |  | 44.22 | 50.21 / 60.88 / 79.98 |  | — | 0.3×, 0.3×, 0.3× |
|  | gpu-only | 5.67 / 8.01 / 8.03 | 5.51 | 5.47 / 5.57 / 6.39 | -3% | 8.8×, 9.8×, 10.1× | 2.9×, 3.6×, 3.3× |
|  | gpu-cpu | 5.83 / 7.65 / 8.00 | 6.49 | 5.51 / 6.10 / 6.99 | -6% | 8.7×, 8.9×, 9.2× | 2.9×, 3.3×, 3.0× |
| Huge ×1 (50 it) | cpu-only |  | 72.16 | 72.66 / 85.16 / 111.86 |  | — | 0.3×, 0.2×, 0.2× |
|  | gpu-only | 7.39 / 7.84 / 8.79 | 7.13 | 7.18 / 19.24 / 23.36 | -3% | 10.0×, 4.2×, 4.5× | 2.6×, 1.1×, 1.0× |
|  | gpu-cpu | 7.35 / 7.51 / 9.03 | 8.49 | 7.15 / 7.43 / 7.80 | -3% | 10.1×, 11.0×, 13.5× | 2.6×, 2.7×, 2.9× |
| Giant ×1 (50 it) | cpu-only |  | 146.62 | 161.41 / 187.91 / 187.91 |  | — | 0.2×, 0.2×, 0.2× |
|  | gpu-only | 8.99 / 9.27 / 9.27 | 8.84 | 8.92 / 9.77 / 9.77 | -1% | 16.5×, 18.5×, 18.5× | 3.9×, 3.9×, 4.0× |
|  | gpu-cpu | 9.08 / 9.67 / 9.67 | 51.18 | 8.97 / 9.56 / 9.56 | -1% | 16.4×, 18.9×, 18.9× | 3.9×, 4.0×, 4.1× |
| Small ×10 (50 it) | cpu-only |  | 148.79 | 152.17 / 172.39 / 172.39 |  | — | 0.4×, 0.5×, 0.5× |
|  | gpu-only | 20.57 / 21.53 / 21.53 | 22.01 | 22.08 / 26.53 / 26.53 | +7% | 6.9×, 6.2×, 6.2× | 2.8×, 3.2×, 3.2× |
|  | gpu-cpu | 20.79 / 21.81 / 21.81 | 25.53 | 22.16 / 25.90 / 25.90 | +7% | 6.8×, 6.4×, 6.4× | 2.8×, 3.3×, 3.3× |
|  | gpu-only, batch | 3.04 / 4.42 / 4.42 | 2.85 | 2.83 / 3.30 / 3.30 | -7% | 53.5×, 50.0×, 50.0× | 22.1×, 25.7×, 25.7× |
|  | gpu-cpu, batch | 3.10 / 4.52 / 4.52 | 3.21 | 2.86 / 4.80 / 4.80 | -8% | 52.9×, 34.4×, 34.4× | 21.8×, 17.7×, 17.7× |
| Medium ×10 (50 it) | cpu-only |  | 503.59 | 563.04 / 662.57 / 662.57 |  | — | 0.2×, 0.2×, 0.2× |
|  | gpu-only | 51.29 / 52.58 / 52.58 | 53.90 | 53.00 / 55.31 / 55.31 | +3% | 9.8×, 11.2×, 11.2× | 2.6×, 2.9×, 2.9× |
|  | gpu-cpu | 51.52 / 56.64 / 56.64 | 57.66 | 52.69 / 54.15 / 54.15 | +2% | 9.9×, 11.5×, 11.5× | 2.7×, 2.9×, 2.9× |
|  | gpu-only, batch | 14.49 / 15.95 / 15.95 | 14.00 | 14.03 / 15.37 / 15.37 | -3% | 37.1×, 40.4×, 40.4× | 10.0×, 10.3×, 10.3× |
|  | gpu-cpu, batch | 15.27 / 17.11 / 17.11 | 14.06 | 14.10 / 15.07 / 15.07 | -8% | 36.9×, 41.2×, 41.2× | 9.9×, 10.5×, 10.5× |

Rigid, after vs before:
- Single runs: Small −5%, Medium −3 to −6%, Huge −3%, Giant −1%. Every
  run here goes to the iteration limit, so only the overlap of encoding
  and execution helps.
- Batches of 10: Small −7 to −8%, Medium −3 to −8%.
- **Regression: ×10 sequential runs** (ten prepared registrations, each
  `submit`ted and then waited on) are slower, Small +7% and Medium
  +2 to +3%. `submit` now returns only about one chunk before its run
  ends, so ten runs no longer queue all at once, and each run adds about
  ten submission boundaries. Use the batch API to run several
  registrations against one mesh: 2.8 ms for ten Small registrations
  instead of 22 ms.

**Still below 5× Trueform.** Single runs stay at 2.4–3.9× Trueform. A
Medium iteration is about 60 µs of closest points plus about 50 µs in
the one-workgroup `iteration_fused` (see the probes in the pipelined
submission section above).

## Dropped runs and chunk size (2026-11-08, wave 8)

Branch `gpu-w8/icp`, based on `a84dcc24`.

**Fix: a run dropped before `finish()`.** `submit()` maps the run's
readback buffer for the result (`map_async`). A host-lane run
(`GpuRigidIcpRun`, also inside `GpuPointToPlaneIcpRun` and the batch
runs) dropped without `finish()`
left that mapping pending, and mapped once the GPU was done. The next
run on the same prepared object then copied its result into the
still-mapped buffer, and wgpu rejected the submission (`Queue::submit:
Buffer with 'BoolCompute registration readback' label is still mapped`,
returned as `DeviceUnavailable`). Now the pending readback releases its
buffer when it is dropped before `finish` settled it: a mapping still
pending is aborted (`unmap` aborts a pending map in wgpu and in
WebGPU), a completed one is unmapped, and a failed one is left alone. A
`finish` or `run` future dropped while waiting (similarity runs too)
is covered the same way.

The test came first. `gpu_icp_runs_dropped_before_finish_leave_the_next_run_intact`
(in `gpu_registration_pipeline`) failed on the base `a84dcc24` with the
error above (log (`results/2026-11-08-windows-w8-icp/droptest-base-a84dcc24.log`))
and passes with the fix. It drops rigid runs while their readback is
still mapping and after it is mapped (another run waits on the queue
first), point-to-plane runs, and a batch, with first chunks 0 (one
submission), 1, 2 and 3. Each next run must be bit-identical to the
reference run.

**Chunk size.** Rigid runs keep chunks of up to 8 iterations. The
point-to-plane runs now use chunks of up to 4
([GPU_POINT_TO_PLANE_ICP_SCREEN.md](GPU_POINT_TO_PLANE_ICP_SCREEN.md#chunk-size-and-dropped-runs-2026-11-08-wave-8)).
The same chunk size of 4 makes rigid runs slower, because they run to
the iteration limit by default. Same hold, interleaved (L8, L4, L4,
L8), gpu-cpu (`gpu`) and gpu-only (`gpu-resident`) lanes, 25 samples,
medians in ms (`CRATER_ICP_CHUNK_LIMIT`, raw JSON `ab1-r-*` in
results/2026-11-08-windows-w8-icp):

| Case | Lane | Chunks of 8 (kept) | Chunks of 4 | Change (best round) |
|---|---|---|---|---:|
| Small ×1 (50 it) | gpu-cpu | 2.31 – 2.34 | 2.41 – 2.42 | +4% |
|  | gpu-only | 2.28 – 3.01 | 2.37 – 2.62 | +4% |
| Medium ×1 (50 it) | gpu-cpu | 5.53 – 5.62 | 5.63 – 8.44 | +2% |
|  | gpu-only | 5.49 – 5.57 | 5.58 – 5.78 | +2% |

Host CPU load was 99–100% during this hold, so p95 and p99 were
dominated by host stalls (up to 40 ms) and are not compared here. The
rigid timings are unchanged by this branch (same kernels, same chunks).
Against Trueform 0.9.17 they stay at the earlier matrix's 2.4× (Small)
and 2.9× (Medium) for single runs.

Not done (deadline): the multi-workgroup reduction of `iteration_fused`
and a faster closest-point traversal; see the point-to-plane section.

## Matrix (2026-11-07, three lanes and batches)

This is the earlier matrix (before the pipelined submission).

The source is a deformed sphere's vertices, moved by a 6° rotation and a translation, registered back onto the sphere. Default options otherwise: at most 50 iterations, trim 0.9, Huber 0.05.

Trueform: `tf::fit_icp_alignment` (0.9.17, the pinned build) on the same exported source and target (`CRATER_ICP_EXPORT`), 4096 samples, outlier proportion 0.1, the iteration count the CPU/GPU run took, one call per copy; a development screen, not certified evidence (its contract differs: no certified closest points, no trimmed selection or robust kernel).

Lanes (every cell runs all of them, both lane orders, worst GPU round vs best CPU round):
- **cpu-only:** the CPU registration with certified f64 closest points, 16 threads, per registration.
- **gpu-only:** `submit_resident()` + `wait()`; the clock stops at the completion fence with the pose in the state buffer. Every copy's run is submitted, then each is waited on.
- **gpu-cpu:** every copy's run submitted, then each `finish()`ed: the result on the host inside the clock.
- **gpu-only, batch / gpu-cpu, batch** (×10, rigid and point-to-plane): one batch of 10 registrations against the prepared mesh, resident or downloaded.

Every lane's last call must match the CPU transform within 1e-4 with the same termination and iteration count (resident lanes are downloaded after the clock for this check; `gpu_registration_batch` tests that batch results equal single runs bit for bit). Warmup at least 5 calls (fewer on slow cells) and 500 ms. Windows 11, RTX 4090 (Vulkan), Ryzen 9 7950X, host loaded by other benchmark agents (CPU numbers are noisier than in October). 4096 samples (Small: all 482 vertices). Raw JSON: [results/2026-11-07-windows-icp](runs/2026-11-07-windows-icp) (`rigid-*.json`; Trueform `tf-*.json`). Command: `icp-gpu-screen SCALE COPIES SAMPLES 4096 WARMUPS`. Measured on the build before the vec4 workgroup sums that cut FXC compile time ([GPU_RIGID_ICP_SCREEN.md](GPU_RIGID_ICP_SCREEN.md#browser-compile-time-fxc)); that change costs point-to-plane Small ×1 about 4% (1.27 → 1.33 ms).

| Case | Outcome | Lane | One-hit ms | med / p95 / p99 ms | vs CPU (med, p95, p99) | vs Trueform 0.9.17 (med, p95, p99) |
|---|---|---|---:|---|---|---|
| Small ×1 | 482 samples, 50 it MaximumIterations | cpu-only | 22.36 | 23.85 / 26.80 / 27.65 | — | 0.2×, 0.2×, 0.2× |
|  |  | gpu-only | 2.43 | 2.45 / 2.55 / 2.75 | 9.7×, 10.5×, 10.0× | 2.2×, 2.5×, 2.4× |
|  |  | gpu-cpu | 3.65 | 2.52 / 2.68 / 2.72 | 9.5×, 10.0×, 10.2× | 2.2×, 2.4×, 2.4× |
| Medium ×1 | 4096 samples, 50 it MaximumIterations | cpu-only | 47.98 | 43.62 / 48.13 / 50.75 | — | 0.4×, 0.4×, 0.4× |
|  |  | gpu-only | 5.72 | 5.61 / 5.66 / 5.68 | 7.8×, 8.5×, 8.9× | 2.9×, 3.5×, 3.7× |
|  |  | gpu-cpu | 7.05 | 5.70 / 5.77 / 5.79 | 7.7×, 8.3×, 8.8× | 2.8×, 3.5×, 3.6× |
| Huge ×1 | 4096 samples, 50 it MaximumIterations | cpu-only | 63.56 | 60.39 / 62.48 / 63.71 | — | 0.3×, 0.3×, 0.4× |
|  |  | gpu-only | 7.35 | 7.32 / 7.42 / 8.20 | 8.2×, 8.4×, 7.8× | 2.6×, 2.7×, 2.8× |
|  |  | gpu-cpu | 8.86 | 7.44 / 7.62 / 7.72 | 8.1×, 8.2×, 8.2× | 2.5×, 2.7×, 3.0× |
| Giant ×1 | 4096 samples, 50 it MaximumIterations | cpu-only | 197.83 | 200.70 / 237.34 / 237.34 | — | 0.2×, 0.2×, 0.2× |
|  |  | gpu-only | 9.49 | 9.32 / 9.54 / 9.54 | 21.5×, 24.9×, 24.9× | 3.7×, 4.0×, 4.1× |
|  |  | gpu-cpu | 27.13 | 9.45 / 9.57 / 9.57 | 21.2×, 24.8×, 24.8× | 3.7×, 3.9×, 4.1× |
| Small ×10 | 482 samples, 50 it MaximumIterations | cpu-only | 178.53 | 150.31 / 162.25 / 162.25 | — | 0.4×, 0.5×, 0.5× |
|  |  | gpu-only | 20.30 | 20.24 / 21.22 / 21.22 | 7.4×, 7.6×, 7.6× | 3.1×, 4.0×, 4.0× |
|  |  | gpu-cpu | 71.49 | 20.36 / 20.88 / 20.88 | 7.4×, 7.8×, 7.8× | 3.1×, 4.1×, 4.1× |
|  |  | gpu-only, batch | 2.94 | 2.86 / 3.04 / 3.04 | 52.6×, 53.4×, 53.4× | 21.9×, 27.9×, 27.9× |
|  |  | gpu-cpu, batch | 2.95 | 2.95 / 3.10 / 3.10 | 51.0×, 52.4×, 52.4× | 21.2×, 27.4×, 27.4× |
| Medium ×10 | 4096 samples, 50 it MaximumIterations | cpu-only | 450.15 | 440.12 / 455.33 / 455.33 | — | 0.3×, 0.3×, 0.3× |
|  |  | gpu-only | 53.04 | 53.18 / 55.43 / 55.43 | 8.3×, 8.2×, 8.2× | 2.6×, 2.9×, 2.9× |
|  |  | gpu-cpu | 183.75 | 53.37 / 53.44 / 53.44 | 8.2×, 8.5×, 8.5× | 2.6×, 3.0×, 3.0× |
|  |  | gpu-only, batch | 14.58 | 14.31 / 14.59 / 14.59 | 30.8×, 31.2×, 31.2× | 9.8×, 10.8×, 10.8× |
|  |  | gpu-cpu, batch | 14.37 | 14.44 / 14.68 / 14.68 | 30.5×, 31.0×, 31.0× | 9.7×, 10.8×, 10.8× |
| Huge ×10 | 4096 samples, 50 it MaximumIterations | cpu-only | 636.03 | 598.78 / 638.89 / 638.89 | — | 0.4×, 0.4×, 0.4× |
|  |  | gpu-only | 70.31 | 70.29 / 70.34 / 70.34 | 8.5×, 9.1×, 9.1× | 3.3×, 3.4×, 3.4× |
|  |  | gpu-cpu | 216.88 | 70.44 / 70.49 / 70.49 | 8.5×, 9.1×, 9.1× | 3.3×, 3.4×, 3.4× |
|  |  | gpu-only, batch | 23.78 | 23.73 / 23.76 / 23.76 | 25.2×, 26.9×, 26.9× | 9.8×, 10.1×, 10.1× |
|  |  | gpu-cpu, batch | 23.82 | 23.84 / 23.96 / 23.96 | 25.1×, 26.7×, 26.7× | 9.8×, 10.0×, 10.0× |
| Giant ×10 | 4096 samples, 50 it MaximumIterations | cpu-only | 1262.18 | 1281.19 / 1337.61 / 1337.61 | — | 0.3×, 0.4×, 0.4× |
|  |  | gpu-only | 89.01 | 87.18 / 87.44 / 87.44 | 14.7×, 15.3×, 15.3× | 4.8×, 5.5×, 5.5× |
|  |  | gpu-cpu | 333.59 | 88.13 / 89.05 / 89.05 | 14.5×, 15.0×, 15.0× | 4.7×, 5.4×, 5.4× |
|  |  | gpu-only, batch | 41.81 | 40.24 / 41.36 / 41.36 | 31.8×, 32.3×, 32.3× | 10.3×, 11.6×, 11.6× |
|  |  | gpu-cpu, batch | 40.22 | 40.34 / 41.37 / 41.37 | 31.8×, 32.3×, 32.3× | 10.3×, 11.6×, 11.6× |

Point-to-plane Huge ×1 and similarity Small ×1/×10 were measured again in a later hold because the first runs had tail spikes from host load; both runs are in the raw JSON (`*-first.json` for the first).

Results:
- **vs CPU:** single runs **7.4–25×** at the median, p95 and p99 in every cell (gpu-only and gpu-cpu); batches of 10 **25–53×**. gpu-only and gpu-cpu differ by at most 0.15 ms: the one readback of the pose and report.
- **vs Trueform:** single runs **2.2–5.5×**; batches **9.7–28×**. Single runs stay below 5× Trueform in most cells: a run's 50 iterations are about 100 dependent dispatches (closest points, then one fused workgroup), about 45 µs per iteration on Small and 110–190 µs on Medium–Giant, while Trueform's ICP (no certified closest points, trimmed selection or robust kernel) takes about 110–700 µs per iteration. A batch serves many registrations with the same dispatches.
- **One-hit:** the first gpu-cpu call includes pipeline creation (Small ×10: 71 ms); on Giant it also includes the first upload (27 ms ×1, 334 ms ×10).
- **Not run:** similarity Giant ×10 (the screen prepares ten Giant CPU surfaces in-process, about 8 minutes, over the 3-minute GPU-lock hold).


## Kept changes (Medium 4096 / Small, 50 iterations)

| Change | Before | After |
|---|---|---|
| 8-bit digits with workgroup-local histograms, replacing 16-bit global bins (whose single-workgroup pick did about 768 serial atomics per thread) | 34.7 / 31 ms | 15.0 / 12.3 ms |
| `iteration_fused` | 15.0 / 12.3 ms | 7.5 / 3.5 ms |
| Eight-lane closest kernel for near-surface queries below 2^17 triangles | 7.5 ms (Medium all: 22 ms) | 6.5 ms (Medium all: 14.5 ms) |
| Eight-way workgroup reductions, replacing single-value trees | 6.5 / 3.3 ms | 5.7 / 2.5 ms |
| Direct dispatch in fused runs (a finished run writes NaN queries, which the remaining closest-point dispatches reject at the root) | 5.79 / 2.45 ms | 5.55 / 2.17 ms |

The eight-lane kernel is also used on larger meshes from 2^14 samples: Huge
all 305 → 90 ms, and at 32k samples 56 → 35 ms. At 8k samples the
cooperative kernel stays ahead (14.0 vs 15.4 ms).

## Rejected

| Attempt | Result |
|---|---|
| Seeding each query's bound with the previous iteration's closest point, with an unseeded re-run of uncovered queries | Medium 6.5 → 6.8 ms, Medium all 14.5 → 17.4 ms |
| A two-level bin search replacing the 256-bin scan | no measurable change |

This is a development screen, not certified competitor evidence. Pinned
Trueform's certified case is a known-pairs rigid fit, not ICP. MeshLib and
Manifold have no registered ICP adapter.

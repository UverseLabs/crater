# GPU harmonic deformation vs CPU (2026-11-07)

`PreparedMeshDeformation::deform_gpu(constraints, &mut solver)` (module
`gpu_deformation`, `gpu_deformation.wgsl`) returns the same
`MeshDeformationResult` as `deform`. The CPU builds the constrained harmonic
system with the same selection, diagonal, right-hand side, tolerance and
breakdown checks, and assembles the result with the same rounding to f32.

## Solve

The Jacobi-preconditioned conjugate gradient runs on the GPU in
**double-f32**, so it reaches the CPU's f64 relative residual tolerance
(1e-10). It uses the opaque TwoSum of [GPU_CURVATURE_ANALYSIS_SCREEN.md](GPU_CURVATURE_ANALYSIS_SCREEN.md),
because plain TwoSum is reassociated to zero by the driver.

Each iteration uses three dispatches:
1. SpMV with p·Ap partials;
2. the α update with ‖r‖² and r·z partials;
3. convergence, β and the new direction.

Up to 2048 row workgroups, each workgroup reduces the previous stage's
partials redundantly, so no single-workgroup stages are needed; beyond
that, five dispatches are used. Iterations are submitted 128 at a time, and
the run stops as soon as it converges.

Systems with fewer than 2048 free vertices are solved by the CPU path,
since a GPU round trip costs more there. The result is identical either
way.

## API and lanes

- `deform_gpu(constraints, &mut solver)`: the `MeshDeformationResult` on
  the host (**gpu-cpu**).
- `deform_resident(constraints, &mut solver)`: returns once the solve
  finished (the run state is read between submissions, as in `deform_gpu`)
  with the displacements still on the GPU,
  `GpuResidentDeformation::displacement_buffer()` (one row per active free
  vertex in solve order, double-f32 `[hi.xyz, 0]`, `[lo.xyz, 0]`)
  (**gpu-only**); `download()` emits the same result as `deform_gpu`.
  Systems solved on the CPU (below 2048 free vertices) have no buffer.
- The solver's buffers are reused across solves; a solve takes them and
  returns them only after its readbacks completed, so a failed or dropped
  solve no longer leaves the reused readback mapped.

## D3D12 (browsers on Windows)

The shader did not compile through FXC before 2026-11-07 (a barrier after a
branch on a workgroup-memory sum, X4026), so GPU deformation was unavailable
in Chrome/Edge on Windows. The sum is now read with `workgroupUniformLoad`,
and the double-f32 products use Dekker splitting on opaque intermediates
instead of `fma` (lowered to `mad`, which D3D need not fuse).
`gpu_deformation_dx12` runs the solve on the D3D12 hardware adapter: the
positions equal the CPU's bit for bit (worst difference 0, 195/195
iterations). On WARP the test process crashes (access violation) inside the
solve; open issue.

## Tests

`gpu_deformation_matches_cpu` compares against `deform` with:
- uniform and inverse-length weights;
- motionless handles (zero iterations);
- an explicit free set;
- a second, unanchored component.

The bounds are positions within 2e-6, identical convergence, iteration
counts within 3, and equal initial residual, handle and free counts, and
provenance.

Observed: **bitwise-equal positions, identical iteration counts and final
residuals to three digits** (for example 195/195 iterations, 4.28e-10).

## Exactness (2026-11-07, branch `gpu-w3/shaderexact`)

The solver's compensated dot products hide their TwoSum on a uniform zero
(the `arrayLength` opacity was foldable, see GPU_MEASUREMENT_SCREEN.md), so
the compensation now holds on every driver. The solve is still the
iterative f32 CG, so the result stays within the test's 2e-6 of the CPU
(audit row 38); no change in cost.

A/B method: base `5415cbea` (before the sweep) and new binaries interleaved base, new, base, new inside one GPU lock hold, 2026-11-07; each cell is the range of the four round medians (ms). Lanes: **gpu-only** keeps the result resident (completion fence), **gpu-cpu** emits it to the host inside the clock, **cpu-only** is the CPU fallback.

| Case | Lane | base ms | new ms | Cost |
|---|---|---|---|---|
| Medium x1 | gpu-cpu | 7.97-8.10 | 7.85-8.47 | none |
| Medium x1 | gpu-only | 6.92-7.33 | 6.70-7.17 | none |

Lanes: `tests/gpu_deformation.rs` passes on Vulkan, on D3D12 with FXC
and DXC on the 4090, and with DXC on WARP. With FXC on WARP the test
process crashes (segmentation fault) about a minute into the first case;
the shader from before this sweep crashes the same way, so the fault
predates it (compare `reviews/fma-d3d.md` finding 4, WARP crashes with
FXC in the mesh-query tests).

## Matrix (`deformation-gpu-screen SCALE COPIES SAMPLES [WARMUPS]`, 2026-11-07)

Default options: uniform weights, at most 1024 iterations, relative
tolerance 1e-10. On a deformed sphere:
- vertices with y > 0.8 are handles moved +0.2 in x;
- vertices with y < −0.8 are held in place;
- every other vertex is free.

Medium converges in 295 iterations. Huge and Giant hit the 1024-iteration
cap in all lanes, with the same result.

Lanes (all include the CPU system build):
- **cpu-only:** `deform`, a serial f64 conjugate gradient.
- **gpu-only:** `deform_resident`; the clock stops when the solve finished
  with the displacements on the GPU (downloaded after the clock for the
  check).
- **gpu-cpu:** `deform_gpu`: the `MeshDeformationResult` on the host.

Method: warmup at least 3 calls and 500 ms (fewer for slow cells), both
lane orders, worst GPU round against best CPU round; the last call must
match the CPU positions within 2e-6 with the same convergence. Windows 11,
RTX 4090 (Vulkan), Ryzen 9 7950X, host loaded by other benchmark agents.
Raw JSON:
results/2026-11-07-windows-collision/deformation
(October: results/2026-10-10-windows-deformation-gpu-screen).

| Case | Vertices | Iterations | Lane | One-hit ms | med / p95 / p99 ms | vs CPU (med, p95, p99) |
|---|---:|---|---|---:|---|---|
| Small ×1 | 482 | 57 | cpu-only | 0.37 | 0.39 / 0.44 / 0.49 | — |
|  |  |  | gpu-only | 0.39 | 0.41 / 0.44 / 0.46 | 1.0×, 1.0×, 1.1× |
|  |  |  | gpu-cpu | 0.52 | 0.43 / 0.46 / 0.47 | 0.9×, 1.0×, 1.0× |
| Medium ×1 | 15202 | 295 | cpu-only | 46.47 | 46.84 / 53.92 / 56.17 | — |
|  |  |  | gpu-only | 8.31 | 7.96 / 9.06 / 9.13 | 5.9×, 6.0×, 6.1× |
|  |  |  | gpu-cpu | 26.41 | 11.12 / 13.38 / 13.51 | 4.2×, 4.0×, 4.2× |
| Huge ×1 | 261634 | 1024 (cap) | cpu-only | 4300.30 | 3601.77 / 3733.33 / 3733.33 | — |
|  |  |  | gpu-only | 83.28 | 80.19 / 82.55 / 82.55 | 44.9×, 45.2×, 45.2× |
|  |  |  | gpu-cpu | 195.05 | 105.59 / 135.74 / 135.74 | 34.1×, 27.5×, 27.5× |
| Giant ×1 | 1325954 | 1024 (cap) | cpu-only | 22203.58 | 21964.26 / 22406.75 / 22406.75 | — |
|  |  |  | gpu-only | 571.63 | 564.94 / 573.43 / 573.43 | 38.9×, 39.1×, 39.1× |
|  |  |  | gpu-cpu | 998.54 | 696.06 / 708.52 / 708.52 | 31.6×, 31.6×, 31.6× |
| Small ×10 | 482 | 57 | cpu-only | 2.91 | 2.83 / 3.47 / 4.07 | — |
|  |  |  | gpu-only | 2.92 | 3.43 / 4.24 / 4.51 | 0.8×, 0.8×, 0.9× |
|  |  |  | gpu-cpu | 3.37 | 2.97 / 3.20 / 4.17 | 1.0×, 1.1×, 1.0× |
| Medium ×10 | 15202 | 295 | cpu-only | 421.19 | 419.58 / 436.27 / 436.27 | — |
|  |  |  | gpu-only | 71.11 | 70.48 / 72.65 / 72.65 | 6.0×, 6.0×, 6.0× |
|  |  |  | gpu-cpu | 183.57 | 82.31 / 101.25 / 101.25 | 5.1×, 4.3×, 4.3× |
| Huge ×10 | 261634 | 1024 (cap) | cpu-only | 38479.89 | 36986.27 / 36986.27 / 36986.27 | — |
|  |  |  | gpu-only | 797.79 | 806.57 / 806.57 / 806.57 | 45.9×, 45.9×, 45.9× |
|  |  |  | gpu-cpu | 1320.24 | 1018.14 / 1018.14 / 1018.14 | 36.3×, 36.3×, 36.3× |

Giant ×10 was not run: one CPU call takes about 220 s.

Results by size:
- **Huge and Giant:** gpu-only 39–46×, gpu-cpu 27–36× (October gpu-cpu:
  20–26×).
- **Medium:** gpu-only 5.9–6.1×, gpu-cpu 4.0–5.1×, bound by 885 dependent
  dispatches (295 iterations × 3) and, for gpu-cpu, the download and CPU
  assembly. Fusing an iteration into two dispatches would need 11 storage
  buffers in one stage, over WebGPU's default 8. A second Medium ×1 run in
  a later hold was noisier (gpu-cpu 11.1 / 22.4 / 28.8 ms;
  `deformation-medium-x1-second.json`): Medium is sensitive to host load,
  because the run state is read back between submissions.
- **Small:** below the GPU threshold, solved on the CPU (0.8–1.1×).

Dekker products instead of `fma` (the D3D12 fix), A/B in one hold, gpu-cpu
lane, Medium ×1 median: 7.66–8.37 ms before, 7.91–8.68 ms after (about +3%;
`ab-dekker/`).

## Kept changes (Medium / Huge GPU lane)

| Change | Before | After |
|---|---|---|
| Redundant per-workgroup reduction of the previous partials (three dispatches per iteration instead of five) | 9.6 / 143 ms | 8.0 / 115 ms |
| CPU solve below 2048 unknowns (Small) | 1.95 ms | 0.28 ms |

This is a development screen, not certified competitor evidence.

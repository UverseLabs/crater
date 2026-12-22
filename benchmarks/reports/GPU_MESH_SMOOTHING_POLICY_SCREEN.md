# GPU smoothing with every policy vs CPU (2026-10-10)

`GpuMeshDevice::prepare_mesh_smoothing(&PreparedMeshSmoothing)` (module
`gpu_mesh_smoothing`, `gpu_mesh_smoothing.wgsl`) runs
`PreparedMeshSmoothing::smooth_positions` with every option:
- Laplacian and Taubin passes;
- uniform and inverse-distance weights;
- Free / Fixed / FeatureTangent constraints for boundary, orientation-
  conflict, non-manifold and degenerate vertices (unreferenced vertices stay
  fixed);
- the feature-tangent opposition rule;
- the convergence threshold.

The stencil (sorted neighbor rows, feature rows and vertex classes) and the
source are uploaded once. Each run starts from the source and runs one
dispatch per pass over ping-pong buffers. Constraint codes are re-uploaded
only when the options' class policies change.

**Convergence.** With a threshold, each pass records its largest vertex step
and a check kernel ends the run. Later passes then copy positions through,
so the final buffer stays fixed.

**Results.** The positions stay resident: `buffer()` and `wait()` map only a
32-byte run state. `download()` packs them to tight xyz and reads them back.

**Precision.** Arithmetic is f32 in the CPU's operation order. The existing
uniform-only `GpuPreparedUniformSmoothing` (fixed λ = 0.5, all-free)
remains.

## Tests

`gpu_mesh_smoothing_matches_cpu` runs 96 configurations against
`smooth_positions`:
- a deformed sphere and a bumpy open sheet;
- Laplacian and Taubin;
- uniform and inverse distance;
- boundary Fixed, Free or FeatureTangent;
- 0, 1, 20 and 200 iterations, the last with a convergence threshold.

Every position must be within 1e-6 × diagonal × (2 + passes/20); the
tolerance grows with passes because f32 rounding of fused multiply-adds
accumulates. With a threshold, completed iterations and `converged` must
equal the CPU report's, and the largest step must agree within 1e-4
relative.

## Matrix (`smoothing-policy-gpu-screen SCALE COPIES SAMPLES SET [WARMUPS]`)

Ten iterations over a deformed sphere:
- `laplacian`: default options (λ = 0.5, uniform, fixed features);
- `taubin-id`: Taubin 0.6 / −0.63 with inverse-distance weights.

There are four lanes, forming two contracts:
- **CPU result:** `cpu` (`smooth_positions`) against `gpu-download` (every
  copy submitted, then each downloaded as tight xyz).
- **Resident result:** `cpu-upload` (CPU positions uploaded into the
  resident destination, then a fence) against `gpu-resident` (every copy
  submitted, then each waited).

Method:
- Warmup is at least 10 calls and 500 ms.
- Both lane orders. Each cell compares the worst GPU round against the best
  CPU round.
- Downloads must be within 1e-5 × diagonal of the CPU.
- Windows 11, RTX 4090 (Vulkan), Ryzen 9 7950X.
- Raw JSON:
  results/2026-10-10-windows-smoothing-policy-gpu-screen.

### Laplacian (default options)

| Case | Vertices | CPU med / p95 / p99 ms | GPU download med / p95 / p99 ms | CPU / GPU download | CPU + upload med / p95 / p99 ms | GPU resident med / p95 / p99 ms | CPU + upload / GPU resident |
|---|---:|---|---|---|---|---|---|
| Small ×1 | 482 | 0.03 / 0.03 / 0.04 | 0.13 / 0.14 / 0.15 | 0.3×, 0.2×, 0.2× | 0.10 / 0.10 / 0.11 | 0.13 / 0.14 / 0.16 | 0.7×, 0.7×, 0.7× |
| Small ×10 | 482 | 0.34 / 0.35 / 0.36 | 1.31 / 1.46 / 3.12 | 0.3×, 0.2×, 0.1× | 1.04 / 1.13 / 1.41 | 0.64 / 0.66 / 2.60 | 1.6×, 1.7×, 0.5× |
| Medium ×1 | 15202 | 0.35 / 0.37 / 0.51 | 0.24 / 0.26 / 0.26 | 1.5×, 1.4×, 1.9× | 0.51 / 0.56 / 0.72 | 0.16 / 0.16 / 0.21 | 3.2×, 3.5×, 3.4× |
| Medium ×10 | 15202 | 3.51 / 3.88 / 3.88 | 2.76 / 2.85 / 4.65 | 1.3×, 1.4×, 0.8× | 5.24 / 5.96 / 8.02 | 1.08 / 1.11 / 3.12 | 4.9×, 5.4×, 2.6× |
| Huge ×1 | 261634 | 3.77 / 4.13 / 4.24 | 1.83 / 1.87 / 1.90 | 2.1×, 2.2×, 2.2× | 6.35 / 6.67 / 6.76 | 0.39 / 0.40 / 0.42 | 16.5×, 16.6×, 15.9× |
| Huge ×10 | 261634 | 39.25 / 41.51 / 41.51 | 18.24 / 18.91 / 18.91 | 2.2×, 2.2×, 2.2× | 64.86 / 66.45 / 66.45 | 3.51 / 3.61 / 3.61 | 18.5×, 18.4×, 18.4× |
| Giant ×1 | 1325954 | 17.14 / 18.01 / 18.01 | 8.77 / 8.89 / 8.89 | 2.0×, 2.0×, 2.0× | 29.58 / 30.56 / 30.56 | 1.61 / 1.65 / 1.65 | 18.3×, 18.5×, 18.5× |
| Giant ×10 | 1325954 | 195.00 / 196.29 / 196.29 | 86.20 / 88.04 / 88.04 | 2.3×, 2.2×, 2.2× | 310.38 / 315.07 / 315.07 | 15.53 / 15.70 / 15.70 | 20.0×, 20.1×, 20.1× |

### Taubin with inverse-distance weights

| Case | Vertices | CPU med / p95 / p99 ms | GPU download med / p95 / p99 ms | CPU / GPU download | CPU + upload med / p95 / p99 ms | GPU resident med / p95 / p99 ms | CPU + upload / GPU resident |
|---|---:|---|---|---|---|---|---|
| Small ×1 | 482 | 0.14 / 0.14 / 0.14 | 0.22 / 0.23 / 0.24 | 0.6×, 0.6×, 0.6× | 0.20 / 0.21 / 0.21 | 0.21 / 0.22 / 0.23 | 1.0×, 1.0×, 0.9× |
| Small ×10 | 482 | 1.39 / 1.41 / 1.41 | 1.97 / 2.11 / 3.79 | 0.7×, 0.7×, 0.4× | 2.10 / 2.17 / 2.18 | 1.29 / 1.34 / 2.55 | 1.6×, 1.6×, 0.9× |
| Medium ×1 | 15202 | 1.21 / 1.23 / 1.59 | 0.57 / 0.60 / 0.62 | 2.1×, 2.1×, 2.6× | 1.37 / 1.47 / 1.72 | 0.47 / 0.48 / 0.48 | 2.9×, 3.1×, 3.6× |
| Medium ×10 | 15202 | 12.02 / 12.54 / 12.71 | 5.33 / 5.42 / 6.97 | 2.3×, 2.3×, 1.8× | 22.95 / 24.65 / 25.17 | 4.02 / 4.02 / 4.07 | 5.7×, 6.1×, 6.2× |
| Huge ×1 | 261634 | 8.73 / 9.74 / 9.84 | 3.00 / 3.17 / 3.27 | 2.9×, 3.1×, 3.0× | 11.12 / 11.55 / 11.79 | 1.55 / 1.58 / 1.66 | 7.2×, 7.3×, 7.1× |
| Huge ×10 | 261634 | 89.10 / 94.15 / 94.15 | 29.63 / 30.62 / 30.62 | 3.0×, 3.1×, 3.1× | 113.56 / 116.01 / 116.01 | 14.94 / 14.99 / 14.99 | 7.6×, 7.7×, 7.7× |
| Giant ×1 | 1325954 | 35.23 / 36.01 / 36.01 | 12.69 / 12.88 / 12.88 | 2.8×, 2.8×, 2.8× | 46.85 / 49.32 / 49.32 | 5.54 / 5.60 / 5.60 | 8.5×, 8.8×, 8.8× |
| Giant ×10 | 1325954 | 365.18 / 369.80 / 369.80 | 124.45 / 127.95 / 127.95 | 2.9×, 2.9×, 2.9× | 479.08 / 491.22 / 491.22 | 53.65 / 53.72 / 53.72 | 8.9×, 9.1×, 9.1× |

## Findings

- **Resident results, from Medium up:**
  - Laplacian: 3.2–20× (16.5–20× from Huge);
  - Taubin with inverse distance: 2.9–9.1×.
- **CPU results:** 1.3–3.1×. Each run reads back 12 bytes per vertex, which
  bounds the ratio to about 2–3× at ten iterations. The CPU path is heavily
  optimized; 10 uniform passes on Medium take 0.35 ms.
- **Small** (482 vertices) is launch-bound and faster on the CPU.

## Kept changes

- **Download moved out of the run.** The pack and readback now happen in
  `download()`, and `wait()` maps a separate 32-byte state readback.
  Previously every run copied the positions into the host-visible buffer:
  Giant 10 iterations, resident, went from 8.08 to 1.6 ms.
- **4-way gather unroll** in the uniform target (additions stay in row
  order): 0.24 → 0.15 ms per Giant pass.

## No measurable effect

Reading the run state only when measuring, instead of on every pass, made
no measurable difference. The guard was kept, since it is free.

This is a development screen, not certified competitor evidence.


## Wave 2 (2026-11-07): three-lane matrix, download fixes and the Trueform comparison

Changes (branch `gpu-w2/smooth`):
- **Uniform smoothing shares the compressed download** (c29e49bb). The
  work-in-progress commit f1e90519 sent `GpuPreparedUniformSmoothing`
  downloads of 65,536 or more vertices through the policy path's lossless
  compressed format. It was first reverted (128acea6), after an A/B on a
  host at 100 % CPU in which the compressed path's round trip, rayon decode
  and fault-in thread stalled:
  - Huge 1 pass median 3.3/3.0 → 11.5/7.7 ms;
  - Giant 1 pass median 14.6/21.0 → 10.5/37.9 ms.

  Measured again on a less contended host (interleaved, two rounds, one
  lock hold, bitwise identical output), it wins in every cell, median ms,
  tight → compressed:
  - Giant 1 pass 11.2/11.4 → 5.0/4.6;
  - Giant 50 passes 17.0/16.7 → 10.2/10.1;
  - Huge 1 pass 2.45/2.35 → 1.89/1.74;
  - Huge 50 passes 4.0/3.9 → 3.4/3.2.

  It was relanded with the encoder fixes below, and the encoder moved to
  the shared `gpu_smoothing_encoded.rs` / `gpu_smoothing_encode.wgsl`. The
  policy screen did not change (Giant 5.0–5.7 ms either way). The uniform
  gpu-cpu rows below were measured with the relanded build. Their tight
  predecessors are in `uniform/tight/`.
- **Download of uploaded positions.** The policy smoothing parameter
  buffer now starts with the vertex count. It was zero until the first
  `smooth_resident`, so `download()` of positions uploaded with
  `upload_cpu_positions_resident` on a fresh plan failed. From 65,536
  vertices it reported "malformed encoded smoothing chunk lengths"; below
  that, the tight path returned no data.
- **Encoder hardening** (`reviews/smooth.md`):
  - `encode_positions` reads positions and source as raw u32 bits (its
    own binding 13), so no backend can canonicalize NaN payloads or flush
    subnormals;
  - the zigzag is computed in u32;
  - the round-trip test covers whole blocks of subnormals, -0.0,
    signaling and payload NaNs, infinities, extremes and raw random bits,
    plus a small mesh on the tight path.
- The temporary `tmp-*.rs` screens in `.local/gpu-smooth` were removed
  (copies kept in `scratch-smooth/w2/`). The stale worktree
  `.local/gpu-smooth-base` was removed with `git worktree remove`.

### Lanes (the three-lane contract)

| Lane | Policy screen (`smoothing-policy-gpu-screen`) | Uniform screen (`gpu-smoothing-screen`) |
|---|---|---|
| `gpu-only` (resident) | `smooth_resident` for every copy, then each `wait`. The positions stay in GPU buffers. | `smooth_resident(passes)` + `wait_retain` |
| `gpu-cpu` (download) | `smooth_resident` + `download` for every copy, back to back. The xyz positions end up in host memory. | `smooth_resident(passes)` + `download` |
| `cpu-only` | `PreparedMeshSmoothing::smooth_positions` | `PreparedMeshSmoothing::smooth_positions` |

- One-hit is the first call of the lane's first round. The plan is
  prepared before the clock starts.
- In the policy screen, each cell compares the worst GPU round against the
  best CPU round.
- The uniform screen reports the first call (`one_shot_ms`) and then
  warm samples.
- Calls are not pipelined, so the median is the sustained per-call time.
- The host was loaded throughout: other agents were compiling and the CPU
  was at 100 %.

Raw JSON:
results/2026-11-07-windows-smooth
(`policy/`, `uniform/`, `uniform-encoded-ab/`).
- Windows 11, RTX 4090 (Vulkan), Ryzen 9 7950X.
- PCIe Gen1 x16 host link (about 3.3 GB/s readback).
- The ratio columns are cpu-only / lane.
- **The 5× verdict is judged on the gpu-cpu lane.**

### Policy smoothing (Laplacian 0.5, uniform weights, fixed features, 10 iterations): three lanes

| Case | Lane | One-hit | Median | p95 | p99 | cpu-only / lane (one-hit, med, p95, p99) |
|---|---|---:|---:|---:|---:|---|
| Small x1 (482 vertices) | cpu-only (`smooth_positions`) | 0.039 | 0.036 | 0.036 | 0.040 |  |
|  | gpu-cpu (download) | 1.19 | 0.141 | 0.168 | 0.186 | 0.0x, 0.3x, 0.2x, 0.2x |
|  | gpu-only (resident) | 0.192 | 0.129 | 0.170 | 0.179 | 0.2x, 0.3x, 0.2x, 0.2x |
|  | cpu + upload (resident control) | 0.135 | 0.110 | 0.123 | 0.149 |  |
| Small x10 (482 vertices) | cpu-only (`smooth_positions`) | 0.401 | 0.367 | 0.573 | 0.577 |  |
|  | gpu-cpu (download) | 3.98 | 1.53 | 2.07 | 3.67 | 0.1x, 0.2x, 0.3x, 0.2x |
|  | gpu-only (resident) | 0.990 | 0.695 | 1.08 | 1.87 | 0.4x, 0.5x, 0.5x, 0.3x |
|  | cpu + upload (resident control) | 1.37 | 1.56 | 2.01 | 3.36 |  |
| Medium x1 (15202 vertices) | cpu-only (`smooth_positions`) | 1.34 | 0.508 | 1.10 | 1.55 |  |
|  | gpu-cpu (download) | 1.44 | 0.286 | 0.334 | 0.400 | 0.9x, 1.8x, 3.3x, 3.9x |
|  | gpu-only (resident) | 0.274 | 0.204 | 0.251 | 0.376 | 4.9x, 2.5x, 4.4x, 4.1x |
|  | cpu + upload (resident control) | 1.44 | 1.71 | 2.80 | 3.40 |  |
| Medium x10 (15202 vertices) | cpu-only (`smooth_positions`) | 10.8 | 11.0 | 12.3 | 12.6 |  |
|  | gpu-cpu (download) | 6.02 | 2.94 | 4.18 | 6.06 | 1.8x, 3.8x, 3.0x, 2.1x |
|  | gpu-only (resident) | 1.19 | 1.17 | 1.60 | 1.77 | 9.0x, 9.5x, 7.7x, 7.1x |
|  | cpu + upload (resident control) | 10.6 | 15.1 | 17.9 | 18.5 |  |
| Huge x1 (261634 vertices) | cpu-only (`smooth_positions`) | 5.95 | 5.78 | 6.61 | 6.65 |  |
|  | gpu-cpu (download) | 3.48 | 2.02 | 2.47 | 2.83 | 1.7x, 2.9x, 2.7x, 2.4x |
|  | gpu-only (resident) | 0.589 | 0.394 | 0.427 | 0.540 | 10.1x, 14.7x, 15.5x, 12.3x |
|  | cpu + upload (resident control) | 10.7 | 10.0 | 13.3 | 14.8 |  |
| Huge x10 (261634 vertices) | cpu-only (`smooth_positions`) | 52.8 | 50.6 | 53.0 | 53.0 |  |
|  | gpu-cpu (download) | 29.5 | 25.2 | 33.0 | 33.0 | 1.8x, 2.0x, 1.6x, 1.6x |
|  | gpu-only (resident) | 9.71 | 3.70 | 3.75 | 3.75 | 5.4x, 13.7x, 14.1x, 14.1x |
|  | cpu + upload (resident control) | 88.3 | 104 | 125 | 125 |  |
| Giant x1 (1325954 vertices) | cpu-only (`smooth_positions`) | 36.4 | 28.2 | 32.7 | 32.7 |  |
|  | gpu-cpu (download) | 91.6 | 5.29 | 6.49 | 6.49 | 0.4x, 5.3x, 5.0x, 5.0x |
|  | gpu-only (resident) | 1.70 | 1.57 | 1.61 | 1.61 | 21.4x, 17.9x, 20.3x, 20.3x |
|  | cpu + upload (resident control) | 41.6 | 40.5 | 43.1 | 43.1 |  |
| Giant x10 (1325954 vertices) | cpu-only (`smooth_positions`) | 264 | 268 | 289 | 289 |  |
|  | gpu-cpu (download) | 464 | 66.2 | 83.4 | 83.4 | 0.6x, 4.1x, 3.5x, 3.5x |
|  | gpu-only (resident) | 36.3 | 15.6 | 15.9 | 15.9 | 7.3x, 17.2x, 18.1x, 18.1x |
|  | cpu + upload (resident control) | 388 | 418 | 439 | 439 |  |

### Reading the policy table

- **The 5× verdict (gpu-cpu lane).** Only Giant x1 reaches it at the median
  and the tail: 5.29 against 28.2 ms (5.3×), with p95 and p99 at 5.0×.
- **Giant x10 (4.1× median, 3.5× p95).** That is 6.6 ms per copy,
  against 5.3 ms for x1. The ten encoded downloads run one after another,
  and each moves its compressed positions over the Gen1 link.
- **Huge (1.6–2.9×).** The CPU is fast here. 10 Laplacian iterations of
  261,634 vertices take 5.8 ms on 16 cores. Each gpu-cpu call moves the
  result over the host link, which runs at PCIe Gen1 x16 (about 3.3 GB/s
  measured readback). It also pays a round trip and the
  decode, which brings it to 2.0 ms. The gpu-only lane is 14.7×.
- **Medium and Small.** These sizes are latency-bound: a submit, fence
  and map cost 0.1–0.3 ms, against a CPU call of 0.04 ms (Small) or
  0.5 ms (Medium).
- **Giant one-hit (0.4×).** A trace of the encoded download (temporary
  `BC_TRACE_DL` instrumentation, not committed) shows that 93 of the
  101 ms are the wait for the first submission on the freshly prepared
  plan, before any byte is read back. The host side (ring, fault-in,
  mapping, decode) takes 4 ms. Later calls wait 16 ms (warmup) and then
  about 5 ms. Huge pays no such first-submission cost (0.8 ms). The
  likely cause is the first use of the newly allocated Giant buffers
  (residency and zero-fill). Doing that at preparation would only move
  the time, so it was left as is.
- **Huge x10 was measured twice.** In the first run, one gpu-cpu call
  stalled for 554 ms (8 samples, so p95 = p99 = max). The table shows the
  rerun from a later hold. The first run is kept as
  `policy/stalled-huge-x10.json`.

### Uniform smoothing (`gpu-smoothing-screen`): three lanes and Trueform

The Trueform rows are the 2026-10-09 runs in
`C:/BoolComputeTrueformRunners/smooth-tf` (best of two runs, on an idle
host). They were not rerun on today's loaded host. The gpu-cpu rows
were measured in a later hold (16:47) with the compressed download
(c29e49bb). The other lanes are from the matrix hold (15:51).

| Case | Lane | One-hit | Median | p95 | p99 | Trueform / lane (one-hit, med, p95, p99) | cpu-only / lane (med) |
|---|---|---:|---:|---:|---:|---|---|
| Huge 1 pass | Trueform (CPU) | 0.413 | 0.207 | 0.234 | 0.238 | | |
| | cpu-only | 1.12 | 0.755 | 1.08 | 1.26 | 0.4x, 0.3x, 0.2x, 0.2x |  |
| | gpu-cpu (download) | 3.00 | 1.61 | 2.02 | 2.14 | 0.1x, 0.1x, 0.1x, 0.1x | 0.5x |
| | gpu-only (resident) | 3.24 | 0.232 | 0.344 | 0.383 | 0.1x, 0.9x, 0.7x, 0.6x | 3.3x |
| Huge 50 passes | Trueform (CPU) | 6.50 | 5.72 | 6.51 | 6.78 | | |
| | cpu-only | 6.89 | 5.98 | 6.52 | 6.82 | 0.9x, 1.0x, 1.0x, 1.0x |  |
| | gpu-cpu (download) | 5.16 | 3.21 | 3.38 | 3.46 | 1.3x, 1.8x, 1.9x, 2.0x | 1.9x |
| | gpu-only (resident) | 4.33 | 1.67 | 1.83 | 1.87 | 1.5x, 3.4x, 3.6x, 3.6x | 3.6x |
| Giant 1 pass | Trueform (CPU) | 3.28 | 2.08 | 2.36 | 2.58 | | |
| | cpu-only | 3.06 | 2.96 | 3.19 | 3.23 | 1.1x, 0.7x, 0.7x, 0.8x |  |
| | gpu-cpu (download) | 5.45 | 4.38 | 4.83 | 5.15 | 0.6x, 0.5x, 0.5x, 0.5x | 0.7x |
| | gpu-only (resident) | 1.21 | 0.462 | 4.76 | 7.58 | 2.7x, 4.5x, 0.5x, 0.3x | 6.4x |
| Giant 50 passes | Trueform (CPU) | 59.3 | 60.4 | 67.4 | 73.6 | | |
| | cpu-only | 81.8 | 86.9 | 107 | 107 | 0.7x, 0.7x, 0.6x, 0.7x |  |
| | gpu-cpu (download) | 11.0 | 10.1 | 10.3 | 11.1 | 5.4x, 6.0x, 6.5x, 6.6x | 8.6x |
| | gpu-only (resident) | 6.69 | 5.80 | 6.06 | 6.87 | 8.9x, 10.4x, 11.1x, 10.7x | 15.0x |

### Uniform smoothing against Trueform

Trueform's `laplacian_smoothed` (CPU) is the reference
(`C:/BoolComputeTrueformRunners/smooth-tf`). Fixtures are the Trueform
Huge and Giant meshes, with 1 and 50 passes.
- **gpu-only (resident).** It beats Trueform by 10.4× (Giant, 50 passes)
  and 3.4× (Huge, 50 passes). For a single pass, the fence round trip
  (about 0.2 ms) is as long as Trueform's whole Huge pass (0.21 ms).
- **gpu-cpu (download)** (compressed since c29e49bb):
  - **Giant, 50 passes: 6.0× Trueform** (10.1 against 60.4 ms; p95 6.5×,
    p99 6.6×, one-hit 5.4×).
  - **Huge, 50 passes: 1.8×.**
  - **A single pass stays below Trueform** (Giant 4.38 against 2.08 ms).
    The compressed positions still have to cross the Gen1 link (about
    3.3 GB/s). For the Huge mesh, Trueform's whole pass takes 0.21 ms,
    which is about one GPU round trip.

This is a development screen, not certified competitor evidence.

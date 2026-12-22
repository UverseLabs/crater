# GPU-resident surface area and signed volume vs CPU (2026-10-09, updated 2026-11-08)

## Deterministic exact measurement and 5x campaign (2026-11-08, branch `gpu-w5/measure-5x`)

Target: every GPU lane at 5x the CPU fallback on Small/Medium/Huge/Giant x1
and x10, with the result exact and bit-identical to a CPU definition.

### Finding: the previous GPU result had no fixed bits

The compensated shader of 2026-11-07 (`a5580d86`) used hardware `sqrt` and
`/`, which WGSL does not require to be correctly rounded. The bits changed
with unrelated edits to the shader (the driver chose other sqrt/division
sequences), and the result did not equal a strict-IEEE emulation of the
shader. So there was no CPU definition to be bit-identical to. Now:

- **Deterministic definition.** Every operation is an f32 `+ - *` (correctly
  rounded on every backend) or a bit-pattern operation:
  - `sqrt_double`: bit-pattern rsqrt seed, three Newton steps, an r0
    refinement step and an exact residual correction. Exact squares stay
    exact; the cube's area is exactly 54.
  - `sixth_double`: x/6 as x times RN(1/6) plus an exact Dekker remainder.
  - EFTs: Fast2Sum on magnitude-ordered operands (`select`), a bit-pattern
    Veltkamp split (`(bits + 0x800) & 0xfffff000`), Dekker products and
    Dot2-style cross terms. Every rounding-sensitive intermediate goes
    through the uniform opaque zero. Exact products need no opacity because
    they have only one valid result.
- **CPU definition.** `crater::gpu_measure::reference_measurement(&Mesh)`
  emulates the shader in strict IEEE f32 on the CPU, including the
  workgroup trees and the final fold. The GPU must equal it bit for bit.
- **Cheaper per triangle (~630 f32 ops).** Area: |n|/2 from Dot2 cross
  terms. Volume: v·n with the area's cross product n and the max-norm
  corner v. That is valid when `(|v||e|)|f| <= 4|a||b||c|`; otherwise the
  shader falls back to a·(b×c) from exact products, which keeps
  wide-exponent soups accurate.
- **Pipelined emission.** `GpuMeasurementStream` keeps up to N group calls
  in flight: one readback slot per call, emitted in submission order. It is
  the `gpu-cpu-stream` lane, a gpu-cpu continuous-emit mode.
- **Prepare flushes its uploads.** `prepare_measurement` now submits the
  queued uploads. Before, the first measurement call paid them (about
  600 ms on Giant x10).

**Exactness evidence.**
- Test `resident_measurements_equal_their_cpu_definition_bit_for_bit`
  compares single and group results bitwise with `reference_measurement`.
  It covers: a deformed sphere, a permuted copy, a far-scaled copy,
  far-index topology, a uv-sphere, a cube, and soups with exponents 24 and
  2. It runs on Vulkan and on D3D12.
- Test `measurement_stream_emits_each_call_in_order` checks the stream
  bitwise while positions change between calls.
- Corpus tool `measure-gpu-bits` matches on 15 of 16 meshes, Giant and
  permuted Giant included. The exception is `huge-tiny`, whose
  intermediates are subnormal and are flushed by the GPU; this is the
  documented 2^-120 per-triangle allowance.
- All matrix runs below emit the same bits in gpu-only, gpu-cpu and
  stream, and they equal the reference.

Measured worst per-triangle error against f64, in log2 of the documented
magnitudes (Σ|b-a||c-a|/2 for area, Σ|a||b||c|/6 for volume). The bound
asserted in the tests is 2^-38 (2^-40 per term). Before = `a5580d86`.

| Mesh family | area now | area before | volume now | volume before |
|---|---|---|---|---|
| grid spheres (small/medium/huge/giant, permuted) | -46.0 to -47.0 | -46.1 to -46.8 | -50.9 to -60.3 | -50.4 to -50.7 |
| far-scaled / huge-big | -46.2 to -46.4 | -46.4 to -46.9 | -59.3 to -60.3 | -52.5 to -54.7 |
| uv-sphere | -46.6 | -47.2 | -51.3 | -50.3 |
| soups (local/far wide, far narrow, tiny) | -45.6 to -46.5 | -45.9 to -46.5 | -45.4 to -46.0 | -46.1 to -47.4 |
| cube | exact | exact | exact | exact |

`huge-tiny` area (-13.7 now, -13.4 before) lies in the subnormal floor,
not the relative bound. Raw data: `results/2026-11-08-windows-w5-measure/accuracy.jsonl`.

### Matrix method

- `measure-gpu-screen SCALE COPIES 200`: 20 warmups, 200 samples, 4
  rounds with rotated lane order. Each cell is the worst (GPU) or best
  (CPU) round median.
- Before (`a5580d86` library with this screen) and after ran back to back
  in the same GPU lock hold, with a CPU-load gate. RTX 4090, Vulkan,
  PCIe Gen1 x16.
- Lanes:
  - cpu-only: `surface_area_f32` + `signed_volume_f32`, the continuity
    lane.
  - cpu-f64: `surface_area` + `signed_volume`, the same precision class as
    the GPU result.
  - gpu-only: `measure_resident_group`, resident to the completion fence.
  - gpu-cpu: the result emitted to the host inside the clock.
  - stream: `GpuMeasurementStream` depth 8, steady-state time per call.
- One-hit is round 0's first call. The gpu-only one-hit also compiles the
  generated group pipeline (Giant x1: 34.5 ms).
- Trueform: the 0.9.17 area + signed_volume per-mesh medians times copies.
- Shuffle 1 permutes the triangles, which removes the f32 CPU's
  structured-run fast path; that is the general-mesh case.

#### Before / after, shuffle 0 (median ms)

| Case | gpu-only before | gpu-only after | gpu-cpu before | gpu-cpu after | stream after | gpu-cpu after/before |
|---|---|---|---|---|---|---|
| Small x1 | 0.090 | 0.076 | 0.092 | 0.086 | 0.024 | 1.1x |
| Small x10 | 0.120 | 0.110 | 0.110 | 0.107 | 0.029 | 1.0x |
| Medium x1 | 0.082 | 0.090 | 0.088 | 0.087 | 0.025 | 1.0x |
| Medium x10 | 0.125 | 0.110 | 0.123 | 0.109 | 0.065 | 1.1x |
| Huge x1 | 0.100 | 0.086 | 0.098 | 0.092 | 0.035 | 1.1x |
| Huge x10 | 0.274 | 0.216 | 0.280 | 0.216 | 0.140 | 1.3x |
| Giant x1 | 0.176 | 0.135 | 0.180 | 0.137 | 0.080 | 1.3x |
| Giant x10 | 1.065 | 0.689 | 1.054 | 0.673 | 0.633 | 1.6x |

#### After, shuffle 0: one-hit and median / p95 / p99 (ms)

| Case | One-hit cpu / cpu-f64 / gpu-only / gpu-cpu / stream | cpu-only (f32) | cpu-f64 | gpu-only | gpu-cpu | stream |
|---|---|---|---|---|---|---|
| Small x1 | 0.005 / 0.006 / 0.806 / 0.085 / 0.115 | 0.003 / 0.005 / 0.005 | 0.006 / 0.007 / 0.009 | 0.076 / 0.085 / 0.224 | 0.086 / 0.092 / 0.105 | 0.024 / 0.035 / 0.049 |
| Small x10 | 0.033 / 0.060 / 1.720 / 0.134 / 0.133 | 0.031 / 0.031 / 0.033 | 0.060 / 0.061 / 0.064 | 0.110 / 0.123 / 0.280 | 0.107 / 0.121 / 0.141 | 0.029 / 0.040 / 0.073 |
| Medium x1 | 0.275 / 0.180 / 0.633 / 0.109 / 0.116 | 0.017 / 0.019 / 0.020 | 0.090 / 0.108 / 0.122 | 0.090 / 0.098 / 0.132 | 0.087 / 0.097 / 0.121 | 0.025 / 0.075 / 0.107 |
| Medium x10 | 0.455 / 1.261 / 1.871 / 0.119 / 0.137 | 0.177 / 0.190 / 0.204 | 0.918 / 0.989 / 1.085 | 0.110 / 0.123 / 0.164 | 0.109 / 0.119 / 0.135 | 0.065 / 0.102 / 0.106 |
| Huge x1 | 1.711 / 0.658 / 6.726 / 0.099 / 0.120 | 0.044 / 0.091 / 0.127 | 0.223 / 0.298 / 0.328 | 0.086 / 0.094 / 0.117 | 0.092 / 0.099 / 0.104 | 0.035 / 0.041 / 0.042 |
| Huge x10 | 1.881 / 3.089 / 2.320 / 0.236 / 0.244 | 0.525 / 0.850 / 0.995 | 2.303 / 2.753 / 2.946 | 0.216 / 0.227 / 0.248 | 0.216 / 0.230 / 0.255 | 0.140 / 0.147 / 0.156 |
| Giant x1 | 7.055 / 2.751 / 34.5 / 0.150 / 0.176 | 0.225 / 0.315 / 0.465 | 1.192 / 1.642 / 1.855 | 0.135 / 0.146 / 0.179 | 0.137 / 0.148 / 0.152 | 0.080 / 0.085 / 0.090 |
| Giant x10 | 8.626 / 14.6 / 9.892 / 0.683 / 0.710 | 2.013 / 2.505 / 2.666 | 12.6 / 15.0 / 16.6 | 0.689 / 0.729 / 0.864 | 0.673 / 0.692 / 0.723 | 0.633 / 0.642 / 0.704 |

#### After, shuffle 0: speedups (median, p95, p99) and Trueform

| Case | cpu / gpu-only | cpu / gpu-cpu | cpu / stream | cpu-f64 / gpu-cpu | cpu-f64 / stream | Trueform ms | Trueform / gpu-cpu | Trueform / stream |
|---|---|---|---|---|---|---|---|---|
| Small x1 | 0.0x, 0.1x, 0.0x | 0.0x, 0.0x, 0.0x | 0.1x, 0.1x, 0.1x | 0.1x, 0.1x, 0.1x | 0.2x, 0.2x, 0.2x | 0.005 | 0.06x | 0.22x |
| Small x10 | 0.3x, 0.3x, 0.1x | 0.3x, 0.3x, 0.2x | 1.1x, 0.8x, 0.5x | 0.6x, 0.5x, 0.5x | 2.1x, 1.5x, 0.9x | 0.053 | 0.49x | 1.85x |
| Medium x1 | 0.2x, 0.2x, 0.2x | 0.2x, 0.2x, 0.2x | 0.7x, 0.3x, 0.2x | 1.0x, 1.1x, 1.0x | 3.6x, 1.4x, 1.1x | 0.039 | 0.44x | 1.54x |
| Medium x10 | 1.6x, 1.5x, 1.2x | 1.6x, 1.6x, 1.5x | 2.7x, 1.9x, 1.9x | 8.4x, 8.3x, 8.0x | 14.1x, 9.7x, 10.2x | 0.387 | 3.55x | 5.94x |
| Huge x1 | 0.5x, 1.0x, 1.1x | 0.5x, 0.9x, 1.2x | 1.3x, 2.2x, 3.0x | 2.4x, 3.0x, 3.1x | 6.4x, 7.3x, 7.7x | 0.331 | 3.60x | 9.54x |
| Huge x10 | 2.4x, 3.8x, 4.0x | 2.4x, 3.7x, 3.9x | 3.7x, 5.8x, 6.4x | 10.7x, 12.0x, 11.6x | 16.4x, 18.7x, 18.9x | 3.310 | 15.33x | 23.59x |
| Giant x1 | 1.7x, 2.2x, 2.6x | 1.6x, 2.1x, 3.0x | 2.8x, 3.7x, 5.2x | 8.7x, 11.1x, 12.2x | 14.9x, 19.3x, 20.7x | 1.766 | 12.90x | 22.02x |
| Giant x10 | 2.9x, 3.4x, 3.1x | 3.0x, 3.6x, 3.7x | 3.2x, 3.9x, 3.8x | 18.7x, 21.6x, 23.0x | 19.9x, 23.3x, 23.6x | 17.7 | 26.26x | 27.89x |

#### Shuffle 1 (general triangle order): before / after and speedups

| Case | gpu-only before → after | gpu-cpu before → after | stream after | cpu-only med / p95 / p99 | cpu-f64 med | cpu / gpu-cpu (med, p95, p99) | cpu / stream | Trueform / gpu-cpu |
|---|---|---|---|---|---|---|---|---|
| Huge x10 | 0.297 → 0.271 | 0.286 → 0.271 | 0.199 | 2.205 / 2.549 / 2.920 | 3.955 | 8.1x, 8.7x, 7.5x | 11.1x, 12.4x, 9.2x | 12.2x |
| Giant x1 | 0.188 → 0.174 | 0.183 → 0.170 | 0.109 | 1.641 / 2.007 / 2.111 | 1.981 | 9.6x, 10.3x, 5.9x | 15.1x, 17.3x, 8.4x | 10.4x |
| Giant x10 | 1.372 → 1.267 | 1.364 → 1.287 | 1.179 | 15.6 / 18.1 / 19.3 | 19.9 | 12.1x, 12.9x, 12.8x | 13.2x, 14.8x, 14.6x | 13.7x |

### What reaches 5x and what does not

- **Reached.**
  - Every Huge/Giant case on general triangle order (shuffle 1): 8-12x at
    the median in gpu-cpu, up to 15x streamed.
  - Against the CPU of the same precision class (cpu-f64), shuffle 0:
    - gpu-cpu: Medium x10 8.4x, Huge x10 10.7x, Giant x1 8.7x, Giant x10
      18.7x.
    - stream: Huge x1 6.4x, Medium x10 14x.
  - Trueform: gpu-cpu is 13-26x on Huge x10 and Giant.
  - Tails: streamed Huge x10 is 5.8x / 6.4x and Giant x1 5.2x against the
    f32 CPU at p95 / p99.
- **Not reached against the f32 CPU on shuffle 0, at the median.**
  - Small and Medium x1 are bound by latency and round trip. A call costs
    0.08-0.1 ms (about 0.025 ms sustained when streamed), while the CPU
    answers in 0.003-0.02 ms.
  - Huge x10 and Giant x10 are ALU-bound on the exact arithmetic; the
    diagnostics ran on Giant x10, gpu-cpu medians:
    - a memory-only variant that reads every position and index and does
      no arithmetic: 0.55 ms;
    - an ALU-only variant: 0.64 ms;
    - the shipped kernel: 0.67 ms.

    Even the memory floor would be only about 3.7x the f32 CPU's 2.0 ms,
    because that lane streams structured grid runs and never reads the
    topology. On general meshes (shuffle 1) the same kernel is 12x.
  - Dropping exactness for f32 would cut the ALU work, but the brief
    forbids it.

### Rejected or not kept

| Idea | Result |
|---|---|
| Prefetch all four triangles' positions per thread | Slower: Giant x10 0.85 → 1.03 ms |
| Integer `select` in TwoSum (also tried as an FXC workaround) | No gain, and it did not stop the FXC internal error; opaque negations did |
| Packed 4 B/triangle topology (32-triangle blocks, 12-bit deltas) | Not landed: the kernel is ALU-bound (the floor and ALU-only diagnostics show it), so fewer index bytes cannot pay |
| Two Newton steps in `sqrt_double` | Area accuracy fell to 2^-42; three steps plus r0 refinement restore 2^-46 |
| v·n volume on every triangle | Soups fell to 2^-23; the hybrid rule keeps 2^-45 |
| Stream depth 3 / 8 / 16 | Same throughput; 8 kept |
| Skipping hi·lo product terms when edge lows are zero | Estimated under 8%, branch divergence on mixed meshes; not done |

Gates: native GPU measurement tests 6/6, `CRATER_GPU_LIMITS=webgpu-default`
6/6, the D3D12 compile and bounds test, `cargo test --release -p crater-mesh --lib`,
and the wasm32 check. Raw JSON, accuracy, bits and gate logs are in
`benchmarks/reports/runs/2026-11-08-windows-w5-measure/`.

## Exactness (2026-11-07, branch `gpu-w3/shaderexact`)

The GPU measurement left the f32 class: per-triangle terms in double-f32
from exact coordinate differences and Dekker products (Veltkamp splits on
opaque intermediates, no `fma`, which D3D need not fuse), double-f32
workgroup trees of 1,024 triangles and a double-f32 combination. Rigorous
bound against the exact values, which the CPU's f64 `surface_area` and
`signed_volume` meet to 2^-50 of the same magnitudes:
|area - A| <= 2^-38 Σ |b - a| |c - a| / 2 and |volume - V| <= 2^-38 Σ |a| |b| |c| / 6,
plus 2^-120 per triangle where D3D flushes subnormals.
`resident_area_and_volume_match_cpu_and_follow_position_updates` asserts
that bound against the f64 CPU on Vulkan, D3D12 FXC and DXC, hardware and
WARP.

Two driver findings made the compensation real:
- **Folded opacity.** `arrayLength(..) >> 31` as the opaque zero was
  constant-folded where the driver bound the array, so every TwoSum and
  Dekker error term came out exactly zero (the lo parts were all 0). The
  opaque zero is now a uniform no compiler can fold.
- **Literal divisor.** NVIDIA Vulkan miscompiled `x / 6.0` in the volume
  term: every volume was (1 + 2^-25) too large. The divisor is read
  through the opaque zero.

The cpu-only column stays `surface_area_f32` + `signed_volume_f32` for
continuity; the GPU result is now in the f64 class, tighter than that lane.

A/B method: base `5415cbea` (before the sweep) and new binaries interleaved base, new, base, new inside one GPU lock hold, 2026-11-07; each cell is the range of the four round medians (ms). Lanes: **gpu-only** keeps the result resident (completion fence), **gpu-cpu** emits it to the host inside the clock, **cpu-only** is the CPU fallback.

| Case | Lane | base ms (f32 class) | new ms (compensated) | Cost |
|---|---|---|---|---|
| Small x10 | gpu-only | 0.123-0.145 | 0.120-0.163 | none (latency floor) |
| Small x10 | gpu-cpu | 0.132-0.150 | 0.133-0.155 | none |
| Small x10 | cpu-only | 0.032-0.046 | 0.046-0.061 | same code |
| Huge x10 | gpu-only | 0.180-0.219 | 0.292-0.308 | 1.6x |
| Huge x10 | gpu-cpu | 0.177-0.200 | 0.299-0.338 | 1.7x |
| Huge x10 | cpu-only | 1.04-1.22 | 0.84-1.22 | same code |
| Giant x10 | gpu-only | 0.571-0.581 | 1.050-1.081 | 1.85x |
| Giant x10 | gpu-cpu | 0.549-0.574 | 1.061-1.102 | 1.9x |
| Giant x10 | cpu-only | 2.84-3.30 | 3.15-3.65 | same code |

Against the f32 CPU lane, gpu-cpu is now 3.4x (Huge x10) and 3.0x (Giant
x10) at the median, for a result in the f64 class. Raw JSON:
`C:/BoolComputeTrueformRunners/scratch-shaderexact/ab/measure-*`.

## Current state (2026-11-07, branch `gpu-w2/measure`)

Changes since the 2026-10-10 matrix below:
- **Compact topology (wave 1).** When every triangle's second and third
  corners lie within 16-bit differences of its first, the measurement keeps
  an 8-byte-per-triangle copy (half the asset topology's bytes) for the
  bandwidth-bound reduction; `GpuPreparedMeasurement::resident_bytes`
  counts it. Tested bitwise against the asset topology at +32767 / -32768.
- **Fused group combination (wave 2).** `measure_resident_group` combines
  every member's partial sums in one generated dispatch per up to 16 members
  (4 at the WebGPU default binding limit) instead of one single-workgroup
  dispatch, each behind its own barrier, per member. A diagnostic run
  without any combination showed ~5.5 us per member for that tail. A/B in
  one lock hold (GPU medians, `ab-group-final`): Huge x10 0.206-0.221 ->
  0.165-0.212 ms, Small x10 0.125-0.146 -> 0.095-0.151 ms; Giant x10
  unchanged (bandwidth bound). Same arithmetic, results unchanged.
- **Rejected (A/B, `ab-rejected`).** One shared readback buffer mapped once
  per group (no gain); interleaving partial and final dispatches (no gain).

### Lanes (three-lane rule)

`measure-gpu-screen SCALE COPIES SAMPLES`:
- **cpu-only** (`cpu`): `surface_area_f32` + `signed_volume_f32` per mesh
  (same f32 precision class), values on the host, no upload.
- **gpu-only** (`gpu-group`): one group submission, totals resident in each
  member's 16-byte buffer; the completion fence is the totals readback.
- **gpu-cpu** (`gpu-cpu`): the same, then every member's area and volume
  emitted to the host as f64 (`download`) inside the clock, back to back.
  Because the fence already maps the 16 bytes, gpu-only and gpu-cpu are the
  same work; the two columns differ by noise.
- (`cpu-upload`, the older CPU lane that uploads CPU totals into the
  resident buffer, is still in the raw JSON.)

200 samples, warmup >= 20 calls and 500 ms, both lane orders; GPU columns
are the worse round, CPU the better; every last call is checked against the
f64 CPU values. The 7950X was saturated by other agents' builds, so CPU
times and GPU tails are noisy. Competitor: Trueform 0.9.17 `area` +
`signed_volume` medians per mesh (sum, best of two 2026-10-21 runs,
trueform (`results/2026-10-21-windows-measure/trueform`)), x10 = 10 x that.
Raw JSON: results/2026-11-07-windows-measure/measure.

Structured grid triangles (`MEASURE_SHUFFLE=0`, the feature-matrix meshes;
the CPU f32 path streams their runs):

| Case | One-hit cpu-only / gpu-only / gpu-cpu ms | cpu-only med / p95 / p99 | gpu-only med / p95 / p99 | gpu-cpu med / p95 / p99 | cpu-only / gpu-only (med, p95, p99) | cpu-only / gpu-cpu (med, p95, p99) | Competitor med ms | Competitor / gpu-cpu (med) |
|---|---|---|---|---|---|---|---|---|
| Small x1 | 0.011 / 0.454 / 0.117 | 0.005 / 0.005 / 0.005 | 0.112 / 0.164 / 0.616 | 0.099 / 0.124 / 0.241 | 0.04x, 0.03x, 0.01x | 0.05x, 0.04x, 0.02x | 0.005 | 0.05x |
| Small x10 | 0.049 / 44.8 / 0.133 | 0.044 / 0.053 / 0.072 | 0.144 / 0.173 / 0.253 | 0.152 / 0.249 / 0.423 | 0.31x, 0.31x, 0.29x | 0.29x, 0.21x, 0.17x | 0.050 | 0.33x |
| Medium x1 | 0.472 / 0.367 / 0.110 | 0.019 / 0.019 / 0.023 | 0.113 / 0.159 / 0.326 | 0.109 / 0.121 / 0.135 | 0.17x, 0.12x, 0.07x | 0.17x, 0.16x, 0.17x | 0.040 | 0.37x |
| Medium x10 | 0.868 / 2.41 / 0.160 | 0.227 / 0.244 / 0.319 | 0.152 / 0.172 / 0.226 | 0.149 / 0.174 / 0.350 | 1.5x, 1.4x, 1.4x | 1.5x, 1.4x, 0.91x | 0.400 | 2.7x |
| Huge x1 | 6.49 / 0.457 / 0.124 | 0.148 / 1.30 / 3.87 | 0.112 / 0.138 / 0.257 | 0.115 / 0.133 / 0.140 | 1.3x, 9.4x, 15.1x | 1.3x, 9.8x, 27.7x | 0.330 | 2.9x |
| Huge x10 | 17.7 / 4.14 / 0.259 | 1.46 / 3.85 / 5.33 | 0.209 / 0.346 / 0.490 | 0.220 / 0.296 / 0.404 | 7.0x, 11.1x, 10.9x | 6.6x, 13.0x, 13.2x | 3.30 | 15.0x |
| Giant x1 | 10.6 / 0.460 / 0.296 | 0.333 / 0.489 / 0.704 | 0.129 / 0.243 / 0.603 | 0.124 / 0.144 / 0.185 | 2.6x, 2.0x, 1.2x | 2.7x, 3.4x, 3.8x | 1.77 | 14.3x |
| Giant x10 | 14.5 / 9.96 / 0.609 | 3.84 / 6.03 / 7.32 | 0.633 / 0.837 / 0.924 | 0.602 / 0.651 / 0.779 | 6.1x, 7.2x, 7.9x | 6.4x, 9.3x, 9.4x | 17.7 | 29.4x |

Permuted triangles (`MEASURE_SHUFFLE=1`, a general mesh):

| Case | One-hit cpu-only / gpu-only / gpu-cpu ms | cpu-only med / p95 / p99 | gpu-only med / p95 / p99 | gpu-cpu med / p95 / p99 | cpu-only / gpu-only (med, p95, p99) | cpu-only / gpu-cpu (med, p95, p99) | Competitor med ms | Competitor / gpu-cpu (med) |
|---|---|---|---|---|---|---|---|---|
| Small x1 | 0.005 / 0.381 / 0.112 | 0.003 / 0.003 / 0.005 | 0.102 / 0.142 / 0.189 | 0.096 / 0.126 / 0.135 | 0.03x, 0.02x, 0.02x | 0.03x, 0.03x, 0.03x | 0.005 | 0.05x |
| Small x10 | 0.049 / 2.49 / 0.154 | 0.046 / 0.048 / 0.055 | 0.141 / 0.532 / 6.46 | 0.151 / 0.305 / 0.537 | 0.32x, 0.09x, 0.01x | 0.30x, 0.16x, 0.10x | 0.050 | 0.33x |
| Medium x1 | 0.502 / 0.411 / 0.135 | 0.023 / 0.024 / 0.028 | 0.106 / 0.129 / 0.373 | 0.110 / 0.122 / 0.130 | 0.22x, 0.18x, 0.07x | 0.21x, 0.19x, 0.21x | 0.040 | 0.36x |
| Medium x10 | 0.552 / 1.44 / 0.189 | 0.232 / 0.245 / 0.251 | 0.149 / 0.208 / 0.346 | 0.148 / 0.219 / 0.316 | 1.6x, 1.2x, 0.73x | 1.6x, 1.1x, 0.80x | 0.400 | 2.7x |
| Huge x1 | 16.8 / 0.452 / 0.151 | 0.300 / 0.633 / 0.797 | 0.128 / 0.147 / 0.270 | 0.114 / 0.120 / 0.127 | 2.3x, 4.3x, 3.0x | 2.6x, 5.3x, 6.3x | 0.330 | 2.9x |
| Huge x10 | 18.0 / 6.89 / 0.273 | 3.03 / 4.33 / 6.42 | 0.321 / 0.391 / 0.466 | 0.315 / 0.417 / 0.485 | 9.4x, 11.1x, 13.8x | 9.6x, 10.4x, 13.2x | 3.30 | 10.5x |
| Giant x1 | 9.31 / 2.57 / 0.226 | 3.83 / 4.98 / 5.34 | 0.215 / 0.256 / 0.348 | 0.188 / 0.221 / 0.264 | 17.8x, 19.5x, 15.3x | 20.4x, 22.6x, 20.2x | 1.77 | 9.4x |
| Giant x10 | 40.2 / 3.03 / 1.28 | 30.6 / 59.0 / 76.3 | 1.34 / 6.29 / 8.89 | 1.36 / 1.53 / 1.66 | 22.9x, 9.4x, 8.6x | 22.4x, 38.7x, 46.0x | 17.7 | 13.0x |

**Verdict (gpu-cpu, host-facing).** >= 5x the CPU fallback at the median:
Huge x10 and Giant x10 on both meshes, Giant x1 on the general mesh
(20x). Below 5x: Small and Medium (x1 and x10) and Huge x1, plus Giant x1
on the structured grid (2.7x median, 3.4-3.8x p95/p99). These are latency
bound: one submission plus the 16-byte readback costs a fixed ~0.10-0.12 ms
on this machine (Small x1 0.096-0.099 ms for ~1k triangles), while the CPU
answers Small/Medium in 0.003-0.23 ms and the structured Giant x1 in
0.33 ms. Giant x1 would need <= 0.067 ms, below the round-trip floor.
Versus Trueform (gpu-cpu median): 9-29x from Huge x10 and Giant up,
~3x at Medium x10 and Huge x1; Small and Medium x1 lose (floor).

## History (2026-10-09/10)

`GpuMeshDevice::prepare_measurement(&asset)` reduces a `GpuMeshAsset`'s
resident positions and triangles (`gpu_measure.wgsl`, module
`gpu_measure`):
- f32 per-triangle terms with the CPU f32 formulas;
- f32 workgroup trees of 1,024 triangles;
- one workgroup that combines the partials with compensated double-f32
  (TwoSum) accumulation.

This is the precision class of `surface_area_f32` / `signed_volume_f32`. The
totals stay resident (16 bytes) and `download` reads them as f64.
`measure_resident_group` measures several assets in one submission, and
asset position updates are measured without re-preparation.

Test `resident_area_and_volume_match_cpu_and_follow_position_updates` checks
area and volume within 2e-6 of the f64 CPU `surface_area` / `signed_volume`,
at adapter and WebGPU-default limits. It covers a 138k-triangle deformed
sphere, a UV sphere, a cube and a degenerate soup, each before and after a
position update.

**Re-measured 2026-10-10** after the same screen fix (timing ends before
the verification download).

## Matrix (`measure-gpu-screen SCALE COPIES SAMPLES`)

The CPU lane is `surface_area_f32` plus `signed_volume_f32` (same precision
class, the faster CPU contract) per member, an upload of the totals and a
fence. The GPU lane is one group submission and its readback fence.
100 samples, both lane orders, warmup of at least 20 calls and 500 ms. GPU is
the worse round, CPU the better one. "First" is the first call (one hit).
Every last call is checked against the f64 CPU values.

The benchmark spheres are grid meshes, whose structured triangle runs the
CPU f32 path detects and streams (Giant: 2.6M triangles in 0.28 ms).
`MEASURE_SHUFFLE=1` permutes the triangles, as a general mesh without that
structure.

| Case (shuffle=1: permuted triangles) | First CPU / GPU ms | CPU med / p95 / p99 ms | GPU med / p95 / p99 ms | CPU / GPU (med, p95, p99) |
|---|---|---|---|---|
| Shuffle=0 small ×1 | 0.6 / 0.3 | 0.068 / 0.071 / 0.074 | 0.079 / 0.083 / 0.085 | 0.9×, 0.9×, 0.9× |
| Shuffle=0 small ×10 | 1.9 / 0.3 | 0.250 / 0.265 / 0.271 | 0.122 / 0.131 / 0.147 | 2.0×, 2.0×, 1.8× |
| Shuffle=0 medium ×1 | 39.5 / 0.2 | 0.084 / 0.089 / 0.094 | 0.078 / 0.083 / 0.098 | 1.1×, 1.1×, 1.0× |
| Shuffle=0 medium ×10 | 2.3 / 0.4 | 0.404 / 0.441 / 0.521 | 0.129 / 0.131 / 0.138 | 3.1×, 3.4×, 3.8× |
| Shuffle=0 huge ×1 | 2.8 / 0.3 | 0.198 / 0.284 / 0.312 | 0.082 / 0.090 / 0.092 | 2.4×, 3.2×, 3.4× |
| Shuffle=0 huge ×10 | 82.5 / 0.5 | 0.849 / 1.019 / 1.169 | 0.259 / 0.288 / 0.551 | 3.3×, 3.5×, 2.1× |
| Shuffle=0 giant ×1 | 17.9 / 0.4 | 0.317 / 0.400 / 0.441 | 0.102 / 0.108 / 0.120 | 3.1×, 3.7×, 3.7× |
| Shuffle=0 giant ×10 | 123.6 / 1.1 | 2.866 / 3.109 / 3.354 | 0.773 / 0.789 / 0.797 | 3.7×, 3.9×, 4.2× |
| Shuffle=1 small ×1 | 2.7 / 0.3 | 0.070 / 0.076 / 0.085 | 0.073 / 0.076 / 0.077 | 1.0×, 1.0×, 1.1× |
| Shuffle=1 small ×10 | 1.6 / 0.4 | 0.259 / 0.264 / 0.281 | 0.120 / 0.127 / 0.135 | 2.2×, 2.1×, 2.1× |
| Shuffle=1 medium ×1 | 2.8 / 0.3 | 0.085 / 0.091 / 0.093 | 0.074 / 0.082 / 0.091 | 1.1×, 1.1×, 1.0× |
| Shuffle=1 medium ×10 | 2.3 / 0.4 | 0.413 / 0.445 / 0.468 | 0.129 / 0.135 / 0.142 | 3.2×, 3.3×, 3.3× |
| Shuffle=1 huge ×1 | 6.8 / 0.3 | 0.262 / 0.291 / 0.320 | 0.099 / 0.103 / 0.118 | 2.7×, 2.8×, 2.7× |
| Shuffle=1 huge ×10 | 78.0 / 0.6 | 1.890 / 2.020 / 2.081 | 0.327 / 0.335 / 0.342 | 5.8×, 6.0×, 6.1× |
| Shuffle=1 giant ×1 | 30.4 / 0.5 | 1.685 / 1.933 / 2.022 | 0.162 / 0.168 / 0.182 | 10.4×, 11.5×, 11.1× |
| Shuffle=1 giant ×10 | 217.4 / 1.7 | 14.243 / 16.100 / 16.938 | 1.403 / 1.421 / 1.735 | 10.2×, 11.3×, 9.8× |

**Reading.** A single measurement of up to about 10⁶ triangles costs the
GPU its fixed submit-and-readback round trip (0.07–0.10 ms). That is above
the CPU's time for meshes up to Medium, and below 5× of it up to Huge. On
general meshes from Huge ×10 and Giant, the GPU is 5–11× faster. The one-hit
first call is faster on the GPU in every case, by up to 170×, because the
CPU's first call pays cold caches and its run detection. The 5× target is
not met for Small/Medium/Huge ×1 or for the structured grid meshes; the cause
is the round-trip floor against a 0.07–0.3 ms CPU answer, not GPU throughput.

# GPU Loop subdivision vs CPU (2026-10-10)

`GpuMeshCopyEngine::prepare_subdivision(&asset, options, limits)` returns a
`GpuPreparedMidpointSubdivision` plan for either scheme. Its
`subdivide_resident()` and `download()` work as for midpoint plans. In Loop
mode (`SubdivisionScheme::Loop`, any boundary and irregular rule), the
downloaded mesh equals `subdivide_mesh`'s mesh.

## Method

At preparation, the CPU builds the stencil that `subdivide_mesh` records for
every output vertex: the source vertices, then the edge points in
first-occurrence edge order. It comes from the asset's positions and
topology, and is uploaded as CSR.

Three kernels evaluate the stencils (`gpu_loop_subdivision_*.wgsl`):
- **Positions, UVs and colors.** The CPU sums exact f64 products of f32
  values and weights in f64, then rounds to f32. The GPU accumulates the
  same products in double-f32: products are exact (Veltkamp split and
  Dekker product since 2026-11-07, see below), and sums keep their TwoSum
  error, using the opaque helper of
  [GPU_CURVATURE_ANALYSIS_SCREEN.md](GPU_CURVATURE_ANALYSIS_SCREEN.md).
  Since 2026-11-07 each sum is certified or recomputed, so every value is
  the CPU's bit for bit (see "Bitwise by construction" below).
- **Normals and tangents.** The same weighted sum, then normalized the way
  glam's `normalize_or_zero` does it, with a correctly rounded square root
  and reciprocal. The CPU's handedness rule is kept, including its
  lowest-index zero-sum tie-break.
- **Shared with the midpoint plan:** connectivity, materials and provenance
  use the midpoint triangle kernel.

Errors:
- Loop errors, such as `LoopIrregularRule::Reject` on an irregular locus,
  are the CPU's own error, returned by `prepare_subdivision` as
  `GpuMeshCopyError::Mesh`.
- Degenerate facets are a geometric test, so prepare again after position
  updates that could change them.

## Faster download (midpoint and Loop)

Both schemes share one download path. Connectivity, materials and provenance
are plan arithmetic:
- vertex `v` is a source vertex, or edge point `v − n`;
- triangle `t` is child `t % 4` of source `t / 4`.

The download now rebuilds these on the CPU, so only computed values cross
the bus: 212 MB instead of 339 MB on Giant. The resident buffers still hold
everything for GPU consumers. `upload_cpu_result_resident` checks that the
uploaded triangles and materials match the plan.

Other download changes:
- the mapped readback buffer is reused across downloads;
- large arrays are decoded in parallel, and arrays under 65,536 elements
  serially.

| Loop download (GPU med / p99) | Before | After |
|---|---|---|
| Small | 0.21 / 0.31 ms | 0.18 / 0.26 ms |
| Medium | 2.5 / 5.4 ms | 2.0 / 2.3 ms |
| Huge | 47 / 72 ms | 18–23 / 24 ms |
| Giant | 237 / 251 ms | 71–83 / 104 ms |

Giant download breakdown, before → after:
- copy and map: 120 → 25 ms;
- decode: 54 → 13 ms, plus 13 ms of mesh validation;
- provenance: 37 → 11 ms.

The copy still runs at about 3.2 GB/s: short transfers leave the PCIe link
in a low-speed state. That is a hardware limit, not a code path.

## Tests

`tests/gpu_loop_subdivision.rs` compares against `subdivide_mesh` with:
- an attributed deformed sphere (normals, tangents, UVs, colors, materials);
- a plain 64×48 sphere;
- an open, curved attributed grid (boundaries);
- a grid with two extra fins on one edge (non-manifold, so irregular
  vertices are preserved);
- each with the Smooth and Preserve boundary rules, and a second run of the
  same plan.

The bound (since 2026-11-07, branch `gpu-w3/shaderexact`): **every
position, UV, colour, normal and tangent bit for bit equal** to
`subdivide_mesh` (`to_bits`, signed zeros included), with triangles,
materials, vertex origins and triangle provenance identical. A fourth test,
`loop_subdivision_of_hard_values_is_bitwise`, feeds stress values: sums on
or next to f32 rounding midpoints, subnormals, signed zeros, values up to
1e30 and zero-sum handedness. Before, the bounds were one ulp with 99.9 %
bitwise for linear values and 2e-6 for frames.

The Reject error matches the CPU message, and midpoint options still give
the midpoint plan. The existing midpoint tests, including the CPU-upload control, pass on the
new download path.

## Bitwise by construction (2026-11-07, branch `gpu-w3/shaderexact`)

Every Loop output now equals `subdivide_mesh` bit for bit on every
backend, by construction rather than by observation:
- **Same operations as the CPU.** The CPU sums the exact f64 products of
  f32 values and weights in f64, from -0.0 in stencil order, and rounds to
  f32. The GPU keeps the double-f32 sum (Dekker products, opaque TwoSum)
  and a certificate: when the sum's error bound, `count · (2^-44 Σ|p| +
  2^-118)`, stays inside the half-ulp interval around `hi` and `|hi| >=
  2^-80`, `hi` is the CPU's f32 for certain. Otherwise that lane is
  recomputed with the CPU's own operations in software binary64 (from
  -0.0, in stencil order). All-zero inputs give the CPU's signed zero.
- **Normalization.** glam's `normalize_or_zero`: `(x x + y y) + z z`, the
  correctly rounded square root (Rust's `f32::sqrt`), the correctly
  rounded reciprocal, then the products, or zero unless the reciprocal is
  finite and positive. The square root and reciprocal correct the hardware
  estimate with exact residual signs (Dekker products, integer-scaled);
  neither has ties. Components in [2^-60, 2^61) take hardware IEEE
  operations, which are then exact; others take software binary64.
- **Bit patterns end to end.** Values are stored and moved as u32 and
  reinterpreted as f32 only for arithmetic. Three driver behaviours made
  this necessary, each found by the stricter tests:
  - the NVIDIA Vulkan driver returned -0.0 for the +0.0 arm of a float
    select (Vulkan does not promise signed zeros);
  - FXC float moves flush subnormals, so a subnormal input read as 0 and a
    subnormal sum was written as 0 (on the 4090 and on WARP);
  - FXC code with dynamically indexed vector components (`v[lane]`)
    corrupted the whole kernel on WARP (every output wrong, or a crash in
    the WARP JIT). Lanes are now picked with masks (`lane_of`, `with_lane`).
- **Frames in two kernels.** With the stencil sums and the normalization
  in one FXC kernel, WARP did not finish the frames: the stress-value case
  (315 outputs) ran past 15 minutes, against 6 s for the same test with
  DXC on WARP. Any loop in the normalization triggered it, even a trivial
  8-step integer loop, while either half alone finished normally. The
  frames are now two passes: `loop_frames` writes the weighted sums (and
  the tangents' handedness), and `loop_frames_finish` normalizes them in
  place and writes the copies. FXC on WARP then runs the stress case in
  28 s, every value bitwise.

Tests (all five lanes: Vulkan, D3D12 FXC and DXC on the 4090, FXC and DXC
on WARP):
- `tests/gpu_loop_subdivision.rs`: 151,692 of 151,692 values bitwise equal
  in the parity test (positions, UVs, colours, normals, tangents), plus the
  soups and the stress-value test, all asserted with `to_bits`;
- `tests/gpu_fma_kernels_dx12.rs`: the stencil probe, now with every third
  stencil drawn from stress values, 65,536 of 65,536 bitwise on every lane.

Cost of exactness (A/B: base `5415cbea` and new binaries interleaved
base, new, base, new inside one GPU lock hold, 2026-11-07; each cell the
range of the four round medians, ms). **gpu-only** is the resident lane
(fence, output stays on the GPU), **gpu-cpu** the download lane (mesh,
origins and provenance on the host), **cpu-only** `subdivide_mesh`:

| Case | Lane | base ms (within 1 ulp) | new ms (bitwise) | Cost |
|---|---|---|---|---|
| Huge x1 | gpu-only | 0.388-0.403 | 0.855-0.883 | 2.2x |
| Huge x1 | gpu-cpu | 11.5-13.4 | 10.9-12.5 | none (noise-bound) |
| Huge x1 | cpu-only | 502-522 | 479-542 | same code |
| Giant x1 | gpu-only | 1.31-1.32 | 3.73-3.77 | 2.8x |
| Giant x1 | gpu-cpu | 43.0-52.8 | 47.0-57.1 | +9% (noise-bound) |

Measured with the two-pass frames (2026-11-08); the single frames kernel
before it measured the same within noise (Huge gpu-only 0.861-0.896,
Giant 3.77-3.91). The cpu-only row is from the first A/B.

The host-facing lane is bound by the download, so certification and
normalization stay within its noise (0-9%); gpu-cpu stays about 40x the CPU at Huge.

## Matrix (`loop-subdivision-gpu-screen SCALE COPIES SAMPLES [WARMUPS]`)

One Loop step of a deformed sphere, with default rules.
- **CPU lane:** `subdivide_mesh`, the mesh plus its full report.
- **GPU download lane:** `subdivide_resident` + `download`, giving the
  mesh, vertex origins and triangle provenance on the CPU.
- **GPU resident lane:** the dispatch, waited on; the output stays on the
  GPU.

Method:
- Warmup is at least 3 calls and 500 ms (fewer for slow cells).
- Both lane orders. Each cell compares the worst GPU round against the best
  CPU round.
- The last downloaded mesh must equal the CPU mesh bitwise.
- Giant ×10 times the one-hit CPU call ×10 (the CPU lane takes about 39 s
  per sample).
- Windows 11, RTX 4090 (Vulkan), Ryzen 9 7950X.
- Raw JSON:
  results/2026-10-10-windows-loop-subdivision-gpu.

| Case | Vertices in → out | CPU med / p95 / p99 ms | GPU download med / p95 / p99 ms | GPU resident med / p95 / p99 ms | CPU / download | CPU / resident |
|---|---|---|---|---|---|---|
| Small ×1 | 482 → 1922 | 0.57 / 0.58 / 0.59 | 0.18 / 0.21 / 0.26 | 0.09 / 0.11 / 0.12 | 3.1×, 2.8×, 2.3× | 6×, 5×, 5× |
| Small ×10 | 482 → 1922 | 5.75 / 5.98 / 6.05 | 1.83 / 1.96 / 3.36 | 0.37 / 0.55 / 0.59 | 3.1×, 3.1×, 1.8× | 15×, 11×, 10× |
| Medium ×1 | 15202 → 60802 | 26.65 / 28.28 / 30.34 | 2.02 / 2.24 / 2.29 | 0.11 / 0.11 / 0.11 | 13.2×, 12.6×, 13.2× | 244×, 253×, 266× |
| Medium ×10 | 15202 → 60802 | 253.45 / 270.37 / 282.20 | 23.78 / 32.49 / 36.96 | 0.59 / 0.60 / 2.54 | 10.7×, 8.3×, 7.6× | 428×, 448×, 111× |
| Huge ×1 | 261634 → 1046530 | 610.14 / 633.57 / 633.57 | 23.14 / 24.46 / 24.46 | 0.40 / 0.41 / 0.41 | 26.4×, 25.9×, 25.9× | 1517×, 1557×, 1557× |
| Huge ×10 | 261634 → 1046530 | 6018.69 / 6037.02 / 6037.02 | 202.71 / 220.87 / 220.87 | 3.59 / 3.60 / 3.60 | 29.7×, 27.3×, 27.3× | 1677×, 1679×, 1679× |
| Giant ×1 | 1325954 → 5303810 | 3809.37 / 3839.65 / 3839.65 | 82.65 / 104.08 / 104.08 | 1.39 / 1.52 / 1.52 | 46.1×, 36.9×, 36.9× | 2735×, 2521×, 2521× |
| Giant ×10 | 1325954 → 5303810 | 38612 (one-hit ×10) | 750.79 / 759.03 / 759.03 | 13.10 / 13.12 / 13.12 | 51× (p99) | 2942× (p99) |

Results by size:
- **Download:** Small 1.8–3.1×, Medium 7.6–13×, Huge 26–30×, Giant 37–51×.
- **Resident:** 5–15× on Small and above 100× from Medium up.

Preparation, which builds the CPU stencil plan, takes:
- Small 1.5 ms; Medium 19 ms; Huge 362 ms; Giant 2.06 s.

So one-hit prepare + run + download is only 1.6–1.8× faster than the CPU on
Huge and Giant. The large factors apply when the plan is reused across
position updates, such as animation or repeated subdivision of a deforming
mesh.

Not on the GPU path:
- The CPU report's per-vertex contribution lists. They are the static
  stencil of the plan.
- The CPU report's edge provenance and topology reports. Those are CPU
  work and are not timed in the GPU lanes.

**Later CPU change.** The parallel `Mesh::topology_report` of the same day
(TOPOLOGY_REPORT_PARALLEL.md) made the CPU Loop
step 1.5–1.7× faster (Huge 610 → 405 ms, Giant 3.81 → 2.22 s). Relative to
that CPU, the GPU factors above shrink by the same ratio (Giant download
about 25×, resident about 1600×).

This is a development screen, not certified competitor evidence.


## Wave 2 (2026-11-07): faster serial plans, serial Medium decode, unfused-safe products

Changes (branch `gpu-w2/subdiv`):
- **Plan builder** (`subdivision_plan.rs`), same plan bit for bit:
  - the fan connectivity of a vertex is a walk through its triangles'
    edge slots instead of a sort and union-find of the incident triangles;
  - degeneracy runs the canonical (sorted, exact) test only when an
    unsorted f64 area test is within a 1e-6 relative margin of the
    threshold;
  - plans on the calling thread bump their cursors with a plain load and
    store instead of a locked `fetch_add`.

  Medium Loop plan (30,400 triangles, serial path): 6.5 → 2.7–3.5 ms in a
  CPU microbenchmark. The fan pass went from 2.1 to 0.45 ms, degeneracy
  from 1.05 to 0.47 ms, and the buckets from 0.67 to 0.30 ms. The parallel
  path was not lowered to Medium: on the loaded host, its median was 11–47
  ms against 6.6 ms serial.
- **Serial decode below 262,144 elements** (`PARALLEL_DECODE_MIN`, was
  65,536). A Medium download (60,802 vertices, 121,600 triangles) no
  longer wakes the rayon pool, whose hand-offs stall on a busy host.
  Interleaved A/B, Medium x1:
  - Loop download median 4.8/4.5 → 1.5/2.0 ms, p99 18/17 → 7/9 ms;
  - midpoint download median 5.3/6.3 → 1.7/2.2 ms.
- **Products without fused fma.** `df_product` / `df_add_product` took
  the product error from `fma(x, w, -p)`. D3D12 lowers fma to `mad`, and
  WARP (the VM, CI and browser fallback adapter) does not fuse it. The
  error term was then 0, and 2 of 3 Loop parity tests failed (worst 8192
  ulp). The error now comes from a Veltkamp split and Dekker's product on
  XOR-opaque intermediates. The Loop parity tests pass on Vulkan, D3D12
  FXC (4090), FXC WARP and DXC WARP. The stencil-sum probe
  (`tests/gpu_fma_kernels_dx12.rs`) is 65,536 of 65,536 bitwise on all
  five lanes.
- **Review fixes** (`reviews/subdiv.md`):
  - plan arrays are reserved fallibly, and a failed allocation returns
    `GpuMeshCopyError::Allocation` instead of aborting;
  - the workspace preflight models the bucket builder and the Loop
    arrays instead of a hash map;
  - the reference-plan test runs every mesh on both the serial and the
    parallel path. It adds a 40,000-triangle non-manifold soup with
    repeated and degenerate faces, and tetrahedra pinched onto a boundary
    and an interior vertex (disconnected fans).
- **Screen.** `CRATER_ONE_HIT_REPEATS=R` repeats the one-hit lanes R
  times, interleaved, each from a freshly uploaded asset. `one_hit_ms` is
  the median of these repeats.

### Lanes (the three-lane contract)

| Lane | What is timed |
|---|---|
| `gpu-only` (resident) | `subdivide_resident` + `wait`: the subdivided mesh, provenance and channels stay in GPU buffers. The clock stops at the fence. |
| `gpu-cpu` (download) | `subdivide_resident` + `download` for every call, back to back. Each call yields the `Mesh`, vertex origins and triangle provenance in host memory. Calls are not pipelined, so the median is the sustained per-call time. |
| `cpu-only` | `subdivide_mesh` (mesh plus full report). |

One-hit is `prepare_subdivision` plus the first dispatch and download (or
wait), from a just-uploaded asset. It is the median of the repeats; the
first repeat is in the raw JSON. The asset upload (`prepare_mesh`) is
reported separately. Each cell compares the worst GPU round against the
best CPU round. The last downloaded mesh must equal the CPU mesh bitwise.
The host was loaded (other agents compiling, CPU at 100 %), so the CPU
lane is slower and noisier than in the 2026-10-10 table above.

Raw JSON:
results/2026-11-07-windows-subdiv
(`loop/`, `midpoint/`, `manifold-proxy/`, `dekker-ab/`).
- Windows 11, RTX 4090 (Vulkan), Ryzen 9 7950X.
- The PCIe link runs at Gen1 x16 (about 3.3 GB/s readback).
- One-hit repeats per cell: 9 (Small x1), 5 (Small x10), 7 (Medium x1),
  3 (Medium x10 and Huge x1), 2 (Giant x1), 1 (x10 of Huge and Giant).
- Giant x10 times only the one-hit CPU call ×10 (the CPU lane takes
  about 27 s per sample for Loop and 19 s for midpoint).
- The ratio columns are cpu-only / lane. **The 5× verdict is judged on the
  gpu-cpu lane.**

### Loop (one step, default rules): three lanes

| Case | Vertices in -> out | Lane | One-hit (median of repeats) | Median | p95 | p99 | cpu-only / lane (one-hit, med, p95, p99) |
|---|---|---|---:|---:|---:|---:|---|
| Small x1 | 482 -> 1922 | cpu-only (`subdivide_mesh`) | 0.711 | 0.644 | 0.995 | 1.22 |  |
|  |  | gpu-cpu (download) | 0.295 | 0.118 | 0.141 | 0.214 | 2.4x, 5.5x, 7.1x, 5.7x |
|  |  | gpu-only (resident) | 0.265 | 0.095 | 0.123 | 0.130 | 2.7x, 6.8x, 8.1x, 9.4x |
| Small x10 | 482 -> 1922 | cpu-only (`subdivide_mesh`) | 7.81 | 6.79 | 8.18 | 8.82 |  |
|  |  | gpu-cpu (download) | 2.99 | 1.15 | 1.60 | 3.48 | 2.6x, 5.9x, 5.1x, 2.5x |
|  |  | gpu-only (resident) | 2.51 | 0.390 | 0.425 | 0.591 | 3.1x, 17.4x, 19.3x, 14.9x |
| Medium x1 | 15202 -> 60802 | cpu-only (`subdivide_mesh`) | 31.5 | 30.0 | 36.4 | 42.7 |  |
|  |  | gpu-cpu (download) | 6.00 | 0.772 | 0.944 | 1.01 | 5.2x, 38.8x, 38.6x, 42.4x |
|  |  | gpu-only (resident) | 4.85 | 0.124 | 0.149 | 0.177 | 6.5x, 242x, 245x, 242x |
| Medium x10 | 15202 -> 60802 | cpu-only (`subdivide_mesh`) | 311 | 278 | 324 | 325 |  |
|  |  | gpu-cpu (download) | 53.9 | 11.0 | 13.4 | 16.7 | 5.8x, 25.3x, 24.1x, 19.4x |
|  |  | gpu-only (resident) | 45.5 | 0.686 | 0.753 | 3.13 | 6.8x, 405x, 430x, 104x |
| Huge x1 | 261634 -> 1046530 | cpu-only (`subdivide_mesh`) | 628 | 527 | 592 | 592 |  |
|  |  | gpu-cpu (download) | 76.5 | 14.3 | 20.5 | 20.5 | 8.2x, 37.0x, 28.9x, 28.9x |
|  |  | gpu-only (resident) | 66.8 | 0.398 | 0.406 | 0.406 | 9.4x, 1324x, 1457x, 1457x |
| Huge x10 | 261634 -> 1046530 | cpu-only (`subdivide_mesh`) | 5601 | 4885 | 5035 | 5035 |  |
|  |  | gpu-cpu (download) | 783 | 132 | 143 | 143 | 7.2x, 36.9x, 35.1x, 35.1x |
|  |  | gpu-only (resident) | 639 | 3.37 | 3.45 | 3.45 | 8.8x, 1449x, 1460x, 1460x |
| Giant x1 | 1325954 -> 5303810 | cpu-only (`subdivide_mesh`) | 2748 | 2467 | 2597 | 2597 |  |
|  |  | gpu-cpu (download) | 357 | 51.3 | 52.2 | 52.2 | 7.7x, 48.1x, 49.8x, 49.8x |
|  |  | gpu-only (resident) | 278 | 1.38 | 3.40 | 3.40 | 9.9x, 1788x, 764x, 764x |
| Giant x10 (CPU: one-hit call only) | 1325954 -> 5303810 | cpu-only (`subdivide_mesh`) | 26569 | 26569 | 26569 | 26569 |  |
|  |  | gpu-cpu (download) | 3565 | 429 | 463 | 463 | 7.5x, 62.0x, 57.3x, 57.3x |
|  |  | gpu-only (resident) | 2683 | 12.6 | 12.6 | 12.6 | 9.9x, 2116x, 2109x, 2109x |

Per-copy preparation, Loop:

| Case | Plan (`prepare_subdivision`, one-hit) | Asset upload (`prepare_mesh`) |
|---|---:|---:|
| Small x1 | 0.13 ms | 0.17 ms |
| Small x10 | 0.12 ms | 0.16 ms |
| Medium x1 | 4.40 ms | 6.75 ms |
| Medium x10 | 4.21 ms | 6.55 ms |
| Huge x1 | 57.98 ms | 128.43 ms |
| Huge x10 | 55.70 ms | 121.73 ms |
| Giant x1 | 216.28 ms | 571.02 ms |
| Giant x10 | 231.87 ms | 526.14 ms |

### Midpoint (one step): three lanes

| Case | Vertices in -> out | Lane | One-hit (median of repeats) | Median | p95 | p99 | cpu-only / lane (one-hit, med, p95, p99) |
|---|---|---|---:|---:|---:|---:|---|
| Small x1 | 482 -> 1922 | cpu-only (`subdivide_mesh`) | 0.464 | 0.416 | 0.462 | 0.551 |  |
|  |  | gpu-cpu (download) | 0.175 | 0.092 | 0.102 | 0.135 | 2.7x, 4.5x, 4.5x, 4.1x |
|  |  | gpu-only (resident) | 0.158 | 0.087 | 0.103 | 0.116 | 2.9x, 4.8x, 4.5x, 4.7x |
| Small x10 | 482 -> 1922 | cpu-only (`subdivide_mesh`) | 4.28 | 4.78 | 6.12 | 6.61 |  |
|  |  | gpu-cpu (download) | 1.77 | 1.13 | 1.27 | 3.41 | 2.4x, 4.2x, 4.8x, 1.9x |
|  |  | gpu-only (resident) | 1.54 | 0.338 | 0.433 | 0.484 | 2.8x, 14.2x, 14.1x, 13.6x |
| Medium x1 | 15202 -> 60802 | cpu-only (`subdivide_mesh`) | 18.2 | 17.1 | 19.9 | 26.2 |  |
|  |  | gpu-cpu (download) | 2.57 | 0.879 | 1.20 | 1.45 | 7.1x, 19.5x, 16.6x, 18.1x |
|  |  | gpu-only (resident) | 1.69 | 0.094 | 0.102 | 0.127 | 10.8x, 183x, 195x, 207x |
| Medium x10 | 15202 -> 60802 | cpu-only (`subdivide_mesh`) | 194 | 165 | 177 | 178 |  |
|  |  | gpu-cpu (download) | 26.3 | 8.81 | 10.8 | 19.7 | 7.4x, 18.7x, 16.3x, 9.1x |
|  |  | gpu-only (resident) | 17.9 | 0.430 | 0.441 | 0.445 | 10.8x, 384x, 402x, 401x |
| Huge x1 | 261634 -> 1046530 | cpu-only (`subdivide_mesh`) | 358 | 359 | 428 | 428 |  |
|  |  | gpu-cpu (download) | 46.4 | 14.1 | 18.7 | 18.7 | 7.7x, 25.4x, 22.9x, 22.9x |
|  |  | gpu-only (resident) | 29.8 | 0.265 | 0.287 | 0.287 | 12.0x, 1355x, 1494x, 1494x |
| Huge x10 | 261634 -> 1046530 | cpu-only (`subdivide_mesh`) | 4518 | 2944 | 3012 | 3012 |  |
|  |  | gpu-cpu (download) | 509 | 135 | 158 | 158 | 8.9x, 21.7x, 19.1x, 19.1x |
|  |  | gpu-only (resident) | 360 | 2.01 | 2.01 | 2.01 | 12.5x, 1466x, 1496x, 1496x |
| Giant x1 | 1325954 -> 5303810 | cpu-only (`subdivide_mesh`) | 1506 | 1620 | 1642 | 1642 |  |
|  |  | gpu-cpu (download) | 187 | 46.7 | 54.6 | 54.6 | 8.0x, 34.7x, 30.1x, 30.1x |
|  |  | gpu-only (resident) | 241 | 1.00 | 1.61 | 1.61 | 6.2x, 1616x, 1019x, 1019x |
| Giant x10 (CPU: one-hit call only) | 1325954 -> 5303810 | cpu-only (`subdivide_mesh`) | 19089 | 19089 | 19089 | 19089 |  |
|  |  | gpu-cpu (download) | 2613 | 485 | 516 | 516 | 7.3x, 39.3x, 37.0x, 37.0x |
|  |  | gpu-only (resident) | 2455 | 9.36 | 9.40 | 9.40 | 7.8x, 2039x, 2030x, 2030x |

Per-copy preparation, midpoint:

| Case | Plan (`prepare_subdivision`, one-hit) | Asset upload (`prepare_mesh`) |
|---|---:|---:|
| Small x1 | 0.05 ms | 0.16 ms |
| Small x10 | 0.05 ms | 0.15 ms |
| Medium x1 | 1.40 ms | 6.63 ms |
| Medium x10 | 1.44 ms | 6.49 ms |
| Huge x1 | 28.35 ms | 137.01 ms |
| Huge x10 | 27.63 ms | 135.37 ms |
| Giant x1 | 86.28 ms | 502.17 ms |
| Giant x10 | 140.06 ms | 568.45 ms |

The Small midpoint cells are from a second hold (16:07). The first one
(15:55) had one stalled GPU call in Small x10 (16.5 ms one-hit, p95
7.3 ms). Its JSON is kept in `midpoint/first-run/`.

### Against Manifold

`benchmarks/adapters/manifold-subdivision-proxy`, built in Release, ran on
the same loaded host and fixtures:
- midpoint: `Refine(2)`;
- Loop's nearest equivalent: `SmoothOut().Refine(2)`.

Manifold returns a whole new manifold, so its lane is closest to
gpu-cpu. "Certified" divides the idle-host Manifold `Refine(2)` rows of
2026-09-02 by the gpu-cpu lane. Those rows are x1; x10 uses 10 × x1.

Loop vs Manifold `SmoothOut().Refine(2)`:

| Case | Manifold timing | Manifold one-hit / med / p95 / p99 ms | Manifold / gpu-cpu (one-hit, med, p95, p99) | Manifold / gpu-only |
|---|---|---|---|---|
| Small x1 | measured | 12.4 / 9.57 / 32.1 / 39.6 | 41.9x, 81.0x, 228x, 185x | 46.7x, 101x, 260x, 306x |
| Small x10 | measured | 116 / 95.3 / 145 / 145 | 38.8x, 82.7x, 90.1x, 41.6x | 46.4x, 244x, 340x, 245x |
| Medium x1 | measured | 272 / 134 / 191 / 191 | 45.3x, 174x, 203x, 190x | 56.0x, 1079x, 1285x, 1084x |
| Medium x10 | measured | 1236 / 1459 / 1643 / 1643 | 22.9x, 133x, 122x, 98.2x | 27.2x, 2126x, 2182x, 525x |
| Huge x1 | measured | 1965 / 1734 / 2630 / 2630 | 25.7x, 122x, 129x, 129x | 29.4x, 4352x, 6473x, 6473x |
| Huge x10 | measured | 16070 / 17746 / 17746 / 17746 | 20.5x, 134x, 124x, 124x | 25.2x, 5265x, 5144x, 5144x |
| Giant x1 | measured | 7995 / 7951 / 8415 / 8415 | 22.4x, 155x, 161x, 161x | 28.7x, 5762x, 2476x, 2476x |
| Giant x10 | 10 x measured x1 | 79946 / 79507 / 84151 / 84151 | 22.4x, 185x, 182x, 182x | 29.8x, 6333x, 6679x, 6679x |

Midpoint vs Manifold `Refine(2)`:

| Case | Manifold timing | Manifold one-hit / med / p95 / p99 ms | Manifold / gpu-cpu (one-hit, med, p95, p99) | Manifold / gpu-only | Certified Manifold Refine(2) / gpu-cpu |
|---|---|---|---|---|---|
| Small x1 | measured | 5.67 / 5.06 / 23.2 / 39.5 | 32.5x, 55.2x, 228x, 293x | 35.9x, 58.3x, 226x, 340x | 12.7x, 19.7x, 19.6x, 14.8x |
| Small x10 | measured | 81.5 / 38.8 / 64.3 / 64.3 | 46.1x, 34.2x, 50.6x, 18.9x | 52.8x, 115x, 149x, 133x | 12.6x, 15.9x, 15.6x, 5.8x |
| Medium x1 | measured | 105 / 107 / 169 / 169 | 41.0x, 122x, 141x, 117x | 62.3x, 1141x, 1659x, 1331x | 23.9x, 73.3x, 58.8x, 48.7x |
| Medium x10 | measured | 1222 / 2582 / 3837 / 3837 | 46.5x, 293x, 354x, 195x | 68.3x, 6008x, 8704x, 8622x | 23.3x, 73.1x, 65.2x, 35.9x |
| Huge x1 | measured | 1727 / 1621 / 1686 / 1686 | 37.2x, 115x, 90.2x, 90.2x | 58.0x, 6110x, 5885x, 5885x | 21.1x, 66.8x, 51.2x, 51.2x |
| Huge x10 | measured | 14100 / 13399 / 13399 / 13399 | 27.7x, 98.9x, 85.0x, 85.0x | 39.2x, 6673x, 6656x, 6656x | 19.2x, 69.7x, 60.8x, 60.8x |
| Giant x1 | measured | 7492 / 7023 / 7036 / 7036 | 40.1x, 150x, 129x, 129x | 31.1x, 7004x, 4367x, 4367x | 26.3x, 102x, 87.1x, 87.1x |
| Giant x10 | 10 x measured x1 | 74920 / 70231 / 70362 / 70362 | 28.7x, 145x, 136x, 136x | 30.5x, 7501x, 7482x, 7482x | 18.8x, 97.8x, 92.1x, 92.1x |

### Cost of the unfused products

Interleaved A/B in one lock hold, Loop x1:
- dec18 is the earlier build with the serial-decode change and the fused
  `fma` product;
- final is the merged branch head, with the Dekker product.

Two rounds, ms:

| Case | gpu-only (resident) median, dec18 → final | gpu-cpu (download) median, dec18 → final |
|---|---|---|
| Huge | 0.344 / 0.388 → 0.416 / 0.422 | 12.1 / 15.7 → 12.3 / 15.6 |
| Giant | 1.315 / 1.246 → 1.342 / 1.345 | 43.0 / 47.9 → 47.9 / 43.8 |

The kernel is 0.03–0.10 ms slower (2–20 %). The download lane does not
change beyond its noise. The Dekker product stays because correctness wins.

### Reading the tables

- **Preparation is no longer the one-hit wall.** On 2026-10-10, preparation
  took 362 ms (Huge) and 2.06 s (Giant), so prepare + run + download was
  only 1.6–1.8× faster than the CPU. The wave-1 plan builder and the serial
  plan above bring the Loop preparation to 58 ms (Huge) and 216 ms (Giant).
  The gpu-cpu one-hit is now 8.2× (Huge) and 7.7× (Giant).
- **The asset upload is reported separately** (`asset_upload_ms`). It is
  the `prepare_mesh` that every GPU operation on the asset shares: 0.17 ms
  (Small), 6.8 ms (Medium), 128 ms (Huge) and 571 ms (Giant). Counted
  against a CPU call that starts from a `Mesh` in memory, the Loop Giant
  x1 one-hit with upload is 357 + 571 = 928 ms against 2748 ms (3.0×).
- **Medium x1 one-hit** (Loop): 6.0 ms against 31.5 ms (5.2×). It was below
  5× before the serial plan work. About 4.4 ms of it is the plan.
- **Medium download** (Loop): 0.77 ms median, against 2.0 ms on
  2026-10-10, from the serial decode below 262,144 elements.

### Cells below 5× (gpu-cpu lane)

- **Small (482 → 1,922 vertices), every one-hit cell, and the Small
  midpoint medians (4.2–4.5×).** The CPU step takes 0.4–0.7 ms. A GPU
  call cannot go below one submit, fence and map round trip, about
  0.09 ms. The one-hit also includes the plan and the first dispatch
  (0.17–0.3 ms). Small x10 Loop p99 (2.5×) and midpoint p99 (1.9×) are
  single slow calls of about 3.4 ms in 100 samples.
- Everything from Medium up is at least 5.2× in every column (Loop and
  midpoint, x1 and x10).

This is a development screen, not certified competitor evidence.

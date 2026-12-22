# GPU-resident consistent / positive orientation vs CPU and Trueform (2026-11-07)

`GpuMeshDevice::prepare_orientation(&asset, options)`
([gpu_orientation.rs](../../crates/crater/src/gpu_orientation.rs),
[gpu_orientation.wgsl](../../crates/crater/src/shaders/gpu_orientation.wgsl))
runs `orient_mesh` on a `GpuMeshAsset` and reproduces its result
**exactly**: the same per-face flips, the same propagation regions in the
same order (by lowest triangle), the same positive-volume decisions, both
`NonManifoldEdgePolicy` values and `ensure_positive_volume` on or off.

## Algorithm

- **Regions and consistent flips.** A manifold edge (two uses by two
  different triangles, distinct endpoints) requires the two flips to differ
  when both uses run in the same direction. A lock-free union-find with
  parity solves these constraints over the asset's resident edge incidence:
  each parent word is `parent << 1 | parity`, unions hook the larger root
  under the smaller with a compare-exchange and path halving composes
  parities. Every root is its region's lowest triangle, which is where the
  CPU flood fill starts with flip `false`; for an orientable region the CPU's
  flips are therefore exactly the parities relative to the root. Region IDs
  come from a block scan of the roots (as in `gpu_components`).
- **Positive volume.** Per region the CPU flips everything when its f64
  compensated signed volume is negative (closed, manifold, orientable and
  non-degenerate regions only). The GPU evaluates each face's term
  `a · ((b − a) × (c − a))` relative to the CPU's reference vertex in f32,
  together with the sum of its monomials' magnitudes, which bounds the f32
  error (9u; 2⁻¹⁹ of the largest bound is used, also covering the CPU's own
  f64 rounding). Terms are truncated to a power-of-two fixed point and summed
  as exact 64-bit integers (order independent, workgroup pre-reduced). A
  region is flipped only when the sum's magnitude exceeds twice the
  accumulated bound. The CPU's degenerate-triangle test is certified the
  same way (exact power-of-two scaling, 2⁻¹⁶ margins); edge classes
  (boundary, non-manifold, degenerate) are exact integer tests.
- **Exact fallback.** Non-orientable regions (the CPU's flips there depend
  on its traversal order), volumes or degeneracy tests the bound cannot
  decide, and coordinates outside zero or `[2⁻⁶⁰, 2⁴⁰)` in magnitude raise a
  status bit. `wait_retain` then runs `orient_mesh` on the captured mesh and
  uploads its result into the same resident buffers, so the result is
  always the CPU's. `NonManifoldEdgePolicy::Reject` with non-manifold edges
  returns the CPU's error (same edge list).

Nine dispatches in one submission (`orient_resident_group` records several
assets stage by stage in one compute pass), then a 32-byte status fence.

## Output contract

- Resident: oriented triangles (three tight `u32` per face), one
  `region << 1 | flipped` word per face and a flip bitmask.
- `download()`: oriented faces and `FaceOrientationProvenance`, equal to
  `orient_mesh(..).mesh.triangles()` and `report.provenance`. A
  single-region result downloads only the bitmask (1 bit per face); others
  the 4-byte words. Faces are expanded on the CPU (Rayon above 64k faces).
- `download_triangles()`: the resident triangle buffer itself.
- `download_result(&asset)`: the complete `OrientationResult` (mesh and
  report, including all signed-volume bits), rebuilt from the GPU flips and
  regions through the same `finish_orientation` step the CPU uses (refactored
  out of `orient_mesh`, behavior unchanged) and the asset's exact edge
  incidence; it re-checks that the CPU finishing step makes the GPU's
  decisions.
- `orient_emit()` / `orient_emit_group()` → `GpuOrientationEmit::wait()`:
  the explicit GPU→CPU emit. Compute passes and the copy of status and result
  words go into ONE submission and an emit-owned staging buffer; `wait` maps
  once and expands faces and provenance. Region counts are topological, so
  after the first call only the needed layout is copied. The emit does not
  borrow the prepared object: call N+1 can be submitted before call N is
  waited for (pipelined frames).
- `upload_cpu_orientation_resident(&result)`: a CPU result into the same
  resident layout.

## Tests

- `tests/gpu_orientation.rs` (also with
  `CRATER_GPU_LIMITS=webgpu-default`): `download`, `download_triangles`
  and `download_result` equal `orient_mesh` (report `==` plus signed-volume
  bits), and two `orient_emit` calls in flight equal it too, for a
  scrambled 138k shell, the same shell inward and translated by
  ~2·10⁴, a **Giant-size (2.65M face) scrambled shell**, interleaved islands
  (300 and 9 spheres, every third inward), an attributed cube with materials,
  a mixed mesh (shell + Möbius strip + non-manifold fan + inward sphere +
  cube), an open patch, a Möbius strip, a non-manifold fan, collapsed and
  coincident-vertex degenerate faces, a zero-volume closed pair, a near-
  threshold sliver, coordinates of 10¹³ (out of domain) and 10⁻⁶ — each with
  positive, consistent-only and Reject options. The cases that must decide on
  the GPU assert no fallback; Möbius, zero volume, out-of-domain and mixed
  assert the fallback. Groups mix sizes and a fallback member and are checked
  through `download_result`, `download_group` and two pipelined
  `orient_emit_group` calls.
- `tests/gpu_orientation_dx12.rs`: every entry point compiles through FXC
  (`Dx12Compiler::Fxc` forced) with the `positive` override on and off.
- Existing `mesh_orientation` (10, 1 ignored) and
  `orientation_competitor_contract` (4) tests pass on the refactored CPU
  path. All rerun after merging base `d3eb6ccb`. The wasm32 `cargo check`
  (`--features gpu`) is clean apart from pre-existing warnings.

## Results

Windows 11, RTX 4090 (wgpu 30.0.1, Vulkan; PCIe Gen1 x16), Ryzen 9 7950X
(16 Rayon threads), shared with other agents compiling (CPU at ~100%). Build
`abcf84de` (merged base `d3eb6ccb`), screen
`orientation-gpu-screen SCALE COPIES SAMPLES SHAPE LANES`. Raw JSON:
results/2026-11-07-windows-orient/.

**Fixtures.** Deformed spheres (Small 32×16, Medium 160×96, Huge 512×512,
Giant 1152×1152 segments × rings):
- `inward`: the shell fully reversed (one closed region to flip). This is
  the shared contract with Trueform (already consistent closed components,
  made positive).
- `scrambled`: about a third of the faces flipped (propagation matters).
- `islands`: one 224-face UV sphere per 256 faces of the scale,
  interleaved face by face, every third inward, all scrambled (Small 3,
  Medium 118, Huge 2,044, Giant 10,359 regions).
×10 = ten assets, oriented in one group submission (GPU lanes) or one after
the other (CPU lane).

**Lanes** (headers name them):
1. `gpu-only` (GPU preview): `orient_resident_group` + 32-byte status fence;
   output resident. The verification download happens after the clock.
2. `gpu-cpu` (GPU→CPU emit): `orient_emit_group` + `wait` per call, back to
   back: oriented faces and provenance of every member in host memory inside
   the clock. `gpu-cpu-pipelined`: the same emits with call N+1 submitted
   before call N is waited for; samples are the intervals between completed
   emits, the sustained per-call time is their mean (in parentheses).
3. `cpu-only`: `orient_mesh` per member (owned mesh and full report).

Statistics: one-hit = first call of the lane (includes GPU clock ramp-up
after the CPU lanes); median / p95 / p99 over 60 samples (Small, Medium),
30 (Huge), 20 (Giant ×1) and 12 (Giant ×10; CPU 5–6), so Giant p95/p99 are
coarse. Two lane orders; the GPU column is the worse round, the CPU column
the better one. Every GPU lane's last call equalled `orient_mesh` exactly; no
call fell back to the CPU. Huge ×10 and Giant cpu-only came from an earlier
run of the same screen (identical CPU code; `cpu-owned` lane name).

**Trueform** (0.9.17, pin `2c2c6b09`): the existing
`trueform_orientation_poscomp_screen` adapter (native component labels,
split, `ensure_positive_orientation` per component, owned output with source
IDs and per-component volumes), built from an isolated source copy with two
scratch changes only: fixture size limits raised, and its per-call self-check
compares volume *signs* instead of f64 bits (its parallel f64 reduction is
not bit-reproducible between calls at Medium and up). Fixtures are the
`inward` meshes written by the screen (`ofi:` lane); ×10 is one mesh with ten
disjoint copies. Its output is an owned CPU mesh, so it compares with lane 2
on equal terms; the lane-1 ratio is given as required. Giant ×10 (26.5M
faces) was not run: the adapter's exact admission (std::map edge census) is
too large for the shared machine's memory.

### inward: times (ms, med / p95 / p99)

| Case | Faces | One-hit cpu-only / gpu-only / gpu-cpu | cpu-only | gpu-only (resident, fence) | gpu-cpu (emit per call) | gpu-cpu-pipelined (sustained mean) |
|---|---|---|---|---|---|---|
| Small ×1 | 960 | 0.092 / 1.029 / 0.191 | 0.069 / 0.071 / 0.076 | 0.142 / 0.281 / 1.066 | 0.138 / 0.154 / 0.162 | 0.157 / 0.187 / 2.224 (0.196) |
| Small ×10 | 9,600 | 1.092 / 1.951 / 0.827 | 0.812 / 0.930 / 1.004 | 0.537 / 1.622 / 2.732 | 0.986 / 1.183 / 1.235 | 0.946 / 1.630 / 1.920 (1.071) |
| Medium ×1 | 30,400 | 3.093 / 1.051 / 0.353 | 2.734 / 3.040 / 3.223 | 0.172 / 0.338 / 3.731 | 0.243 / 0.332 / 0.642 | 0.250 / 0.330 / 0.499 (0.256) |
| Medium ×10 | 304,000 | 27.1 / 2.039 / 2.136 | 26.4 / 31.7 / 35.2 | 0.599 / 0.726 / 1.792 | 1.933 / 2.209 / 2.347 | 2.731 / 3.780 / 4.723 (2.902) |
| Huge ×1 | 523,264 | 54.4 / 1.335 / 2.363 | 49.8 / 60.3 / 62.0 | 0.337 / 0.362 / 0.523 | 3.724 / 4.374 / 4.681 | 3.635 / 4.192 / 4.356 (3.691) |
| Huge ×10 | 5,232,640 | 633.2 / 54.7 / 16.6 | 698.4 / 813.0 / 859.0 | 3.199 / 3.593 / 3.994 | 18.3 / 19.3 / 26.6 | 16.0 / 17.1 / 17.9 (16.0) |
| Giant ×1 | 2,651,904 | 329.5 / 17.9 / 10.2 | 377.1 / 438.7 / 438.7 | 1.308 / 1.371 / 1.433 | 11.6 / 12.7 / 14.2 | 11.8 / 12.6 / 12.7 (11.8) |
| Giant ×10 | 26,519,040 | 2972.7 / 550.4 / 76.2 | 2896.8 / 3008.9 / 3008.9 | 13.4 / 18.8 / 18.8 | 75.2 / 107.2 / 107.2 | 69.5 / 77.2 / 77.2 (69.2) |

### inward: speedups (med, p95, p99)

| Case | cpu-only / gpu-only | cpu-only / gpu-cpu | cpu-only / gpu-cpu-pipelined (sustained) | Trueform med / p95 / p99 ms (one-hit) | Trueform / gpu-only | Trueform / gpu-cpu | Trueform / pipelined (sustained) |
|---|---|---|---|---|---|---|---|
| Small ×1 | 0.5×, 0.3×, 0.1× | 0.5×, 0.5×, 0.5× | 0.4× | 0.177 / 0.243 / 0.272 (0.625) | 1.2×, 0.9×, 0.3× | 1.3×, 1.6×, 1.7× | 0.9× |
| Small ×10 | 1.5×, 0.6×, 0.4× | 0.8×, 0.8×, 0.8× | 0.8× | 1.668 / 1.793 / 2.790 (3.338) | 3.1×, 1.1×, 1.0× | 1.7×, 1.5×, 2.3× | 1.6× |
| Medium ×1 | 15.9×, 9.0×, 0.9× | 11.2×, 9.2×, 5.0× | 10.7× | 3.804 / 4.795 / 5.622 (6.608) | 22.1×, 14.2×, 1.5× | 15.6×, 14.4×, 8.8× | 14.8× |
| Medium ×10 | 44.1×, 43.6×, 19.6× | 13.7×, 14.3×, 15.0× | 9.1× | 37.5 / 45.9 / 53.0 (39.2) | 62.6×, 63.3×, 29.6× | 19.4×, 20.8×, 22.6× | 12.9× |
| Huge ×1 | 148.1×, 166.8×, 118.7× | 13.4×, 13.8×, 13.3× | 13.5× | 51.2 / 61.7 / 79.0 (68.6) | 152.1×, 170.5×, 151.1× | 13.7×, 14.1×, 16.9× | 13.9× |
| Huge ×10 | 218.3×, 226.2×, 215.1× | 38.2×, 42.2×, 32.3× | 43.6× | 488.6 / 546.8 / 546.8 (490.2) | 152.7×, 152.2×, 136.9× | 26.7×, 28.4×, 20.5× | 30.5× |
| Giant ×1 | 288.4×, 319.9×, 306.1× | 32.5×, 34.4×, 30.9× | 31.9× | 235.8 / 271.9 / 271.9 (279.3) | 180.3×, 198.3×, 189.7× | 20.3×, 21.4×, 19.1× | 19.9× |
| Giant ×10 | 216.8×, 160.4×, 160.4× | 38.5×, 28.1×, 28.1× | 41.8× | — | — | — | — |

### scrambled: times (ms, med / p95 / p99)

| Case | Faces | One-hit cpu-only / gpu-only / gpu-cpu | cpu-only | gpu-only (resident, fence) | gpu-cpu (emit per call) | gpu-cpu-pipelined (sustained mean) |
|---|---|---|---|---|---|---|
| Small ×1 | 960 | 0.120 / 0.688 / 0.192 | 0.052 / 0.054 / 0.059 | 0.148 / 0.166 / 0.223 | 0.168 / 0.187 / 0.351 | 0.159 / 0.179 / 0.322 (0.162) |
| Small ×10 | 9,600 | 0.739 / 1.627 / 0.783 | 0.616 / 0.876 / 0.966 | 0.470 / 0.649 / 2.586 | 0.957 / 1.121 / 1.346 | 0.931 / 1.130 / 3.338 (0.985) |
| Medium ×1 | 30,400 | 2.972 / 1.066 / 0.293 | 2.688 / 3.099 / 3.155 | 0.164 / 0.190 / 0.217 | 0.237 / 0.399 / 0.510 | 0.243 / 0.356 / 1.288 (0.273) |
| Medium ×10 | 304,000 | 30.2 / 2.322 / 1.798 | 27.7 / 33.1 / 33.9 | 0.672 / 0.911 / 1.061 | 2.060 / 2.712 / 3.529 | 1.797 / 2.533 / 2.982 (1.857) |
| Huge ×1 | 523,264 | 51.4 / 1.341 / 2.725 | 47.3 / 51.5 / 55.1 | 0.348 / 0.644 / 0.980 | 3.683 / 4.519 / 4.707 | 3.685 / 4.210 / 4.268 (3.722) |
| Huge ×10 | 5,232,640 | 578.6 / 53.4 / 17.5 | 620.3 / 738.3 / 786.1 | 3.243 / 3.486 / 3.513 | 18.5 / 19.5 / 19.6 | 18.1 / 19.7 / 21.9 (18.1) |
| Giant ×1 | 2,651,904 | 326.5 / 19.2 / 10.4 | 324.0 / 383.6 / 383.6 | 1.261 / 1.296 / 1.583 | 11.5 / 12.9 / 12.9 | 11.4 / 12.7 / 12.9 (11.6) |
| Giant ×10 | 26,519,040 | — / 363.0 / 72.6 | — | 12.5 / 17.8 / 17.8 | 81.7 / 92.1 / 92.1 | 65.8 / 97.1 / 97.1 (72.7) |

### scrambled: speedups (med, p95, p99)

| Case | cpu-only / gpu-only | cpu-only / gpu-cpu | cpu-only / gpu-cpu-pipelined (sustained) |
|---|---|---|---|
| Small ×1 | 0.4×, 0.3×, 0.3× | 0.3×, 0.3×, 0.2× | 0.3× |
| Small ×10 | 1.3×, 1.4×, 0.4× | 0.6×, 0.8×, 0.7× | 0.6× |
| Medium ×1 | 16.4×, 16.4×, 14.6× | 11.3×, 7.8×, 6.2× | 9.9× |
| Medium ×10 | 41.2×, 36.4×, 31.9× | 13.5×, 12.2×, 9.6× | 14.9× |
| Huge ×1 | 135.8×, 80.0×, 56.2× | 12.8×, 11.4×, 11.7× | 12.7× |
| Huge ×10 | 191.2×, 211.8×, 223.8× | 33.4×, 37.9×, 40.2× | 34.3× |
| Giant ×1 | 257.0×, 296.1×, 242.3× | 28.1×, 29.8×, 29.7× | 27.9× |
| Giant ×10 | — | — | — |

### islands: times (ms, med / p95 / p99)

| Case | Faces | One-hit cpu-only / gpu-only / gpu-cpu | cpu-only | gpu-only (resident, fence) | gpu-cpu (emit per call) | gpu-cpu-pipelined (sustained mean) |
|---|---|---|---|---|---|---|
| Small ×1 | 672 | 0.112 / 0.704 / 0.160 | 0.037 / 0.037 / 0.043 | 0.125 / 0.136 / 0.155 | 0.177 / 0.224 / 0.375 | 0.157 / 0.167 / 0.180 (0.157) |
| Small ×10 | 6,720 | 0.771 / 1.878 / 0.709 | 0.373 / 0.492 / 0.599 | 0.495 / 0.582 / 0.798 | 1.000 / 1.256 / 1.381 | 0.962 / 1.359 / 6.607 (1.135) |
| Medium ×1 | 26,432 | 2.867 / 1.041 / 0.340 | 3.069 / 4.267 / 4.969 | 0.155 / 0.452 / 0.853 | 0.262 / 0.566 / 6.590 | 0.284 / 0.330 / 2.493 (0.324) |
| Medium ×10 | 264,320 | 25.1 / 1.867 / 2.623 | 25.6 / 29.3 / 32.1 | 0.683 / 0.783 / 0.973 | 2.514 / 2.981 / 4.031 | 2.502 / 2.897 / 3.250 (2.551) |
| Huge ×1 | 457,856 | 53.5 / 1.350 / 2.907 | 58.8 / 64.4 / 68.4 | 0.301 / 0.308 / 0.309 | 4.085 / 7.231 / 7.371 | 4.567 / 5.469 / 7.494 (4.727) |
| Huge ×10 | 4,578,560 | 911.1 / 41.0 / 22.8 | 872.0 / 1072.6 / 1072.7 | 3.018 / 3.368 / 3.453 | 23.6 / 26.2 / 26.3 | 18.6 / 21.4 / 21.5 (18.7) |
| Giant ×1 | 2,320,416 | 566.2 / 18.9 / 12.7 | 503.0 / 590.9 / 590.9 | 1.282 / 1.341 / 1.482 | 13.5 / 15.6 / 16.3 | 11.0 / 11.7 / 12.2 (11.0) |
| Giant ×10 | 23,204,160 | — / 237.3 / 115.1 | — | 12.4 / 12.6 / 12.6 | 120.3 / 129.5 / 129.5 | 93.8 / 102.5 / 102.5 (94.4) |

### islands: speedups (med, p95, p99)

| Case | cpu-only / gpu-only | cpu-only / gpu-cpu | cpu-only / gpu-cpu-pipelined (sustained) |
|---|---|---|---|
| Small ×1 | 0.3×, 0.3×, 0.3× | 0.2×, 0.2×, 0.1× | 0.2× |
| Small ×10 | 0.8×, 0.8×, 0.8× | 0.4×, 0.4×, 0.4× | 0.3× |
| Medium ×1 | 19.8×, 9.4×, 5.8× | 11.7×, 7.5×, 0.8× | 9.5× |
| Medium ×10 | 37.5×, 37.4×, 33.0× | 10.2×, 9.8×, 8.0× | 10.0× |
| Huge ×1 | 195.2×, 209.0×, 221.6× | 14.4×, 8.9×, 9.3× | 12.4× |
| Huge ×10 | 288.9×, 318.5×, 310.6× | 37.0×, 40.9×, 40.8× | 46.5× |
| Giant ×1 | 392.3×, 440.7×, 398.6× | 37.2×, 37.8×, 36.3× | 45.7× |
| Giant ×10 | — | — | — |

### Reading

- **Huge and Giant: every cell is at least 5× in both GPU lanes.** Lane 2
  (`gpu-cpu`, the host-facing verdict) is 9–46× the CPU fallback over
  median/p95/p99 (13–37× at the median) and 14–28× Trueform (median: Huge ×1
  13.7×, Huge ×10 26.7×, Giant ×1 20.3×). Lane 1 (`gpu-only`) is 56–440×
  the CPU fallback and 137–198× Trueform.
- **Medium:** lane 1 15–44× at the median; lane 2 10–14× median. Some p99
  cells fall below 5× (inward ×1 lane 1 p99 0.9×, islands ×1 lane 2 p99
  0.8×): single-sample spikes of 3–7 ms on the shared machine in one lane.
- **Small:** latency bound and below 5× (and below 1× against the CPU): the
  GPU answer is the 0.12–0.2 ms submit + fence round trip (9 dispatches),
  the CPU needs 0.04–0.07 ms (×1) and 0.4–0.8 ms (×10). Accepted limit
  (small workloads need not be faster on the GPU).
- **What lane 2 costs:** a single region downloads one bit per face; regions
  above one download a 4-byte word per face. Most of the remaining lane-2
  time is building the owned output on the CPU (oriented faces and
  provenance, 24 bytes per face, fresh allocations: Giant ×1 64 MB, Giant
  ×10 636 MB), not the GPU or PCIe (Giant ×1 lane 1 1.3 ms vs lane 2
  11.6 ms). Pipelining helps where the expansion overlaps GPU work (islands
  Giant ×10 120 → 94 ms sustained, Huge ×10 23.6 → 18.7 ms) and is neutral
  elsewhere.
- **Not measured:** Giant ×10 cpu-only for `scrambled` and `islands` (the
  GPU lock was saturated; the queued hold was withdrawn under the lock
  fairness rule) and Trueform Giant ×10 (adapter admission memory). The
  measured Giant ×10 `inward` CPU time (2.90 s median) and the Giant ×1
  ratios of those shapes (28–46× in lane 2) indicate the same order.
- **One-hit** values from Huge ×10 up (17–550 ms) are first calls after the
  CPU lanes, including the GPU clock ramp-up and first-touch of the staging
  memory; they are reported, not hidden.

### Development history (same screen, Giant ×1 `inward`, readback lane)

| Change | Readback med / p95 / p99 ms | Notes |
|---|---|---|
| Resident + per-member 4-byte word download (`f5cc2489`) | 26.6 / 37.6 / 37.9 | 10.6 MB over the Gen1 link, serial expansion |
| Flip bitmask for single-region results + Rayon expansion (`f3f45401`) | 11.2 / 12.7 / 12.8 | A/B ABAB in one lock hold; Huge ×1 islands 3.9–7.5 → 2.9–3.2 ms |
| One-submission group download (`773b7afb`) | — | Medium ×10 islands 4.5–11.6 → 2.9–3.8 ms (ABAB) |
| Emit: compute + copy in one submission, pipelinable (`de708f46`) | 11.6 / 12.7 / 14.2 | the lane-2 numbers above |

Also kept: volume terms evaluated as a·((b−a)×(c−a)) (`f3f45401`); with the
original a·(b×c) the certified bound grew with the cancelling monomials of
far-away corners and the Giant shell would have fallen back to the CPU.

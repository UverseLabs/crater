# GPU-resident interior angle defects vs CPU (2026-10-10)

`GpuMeshDevice::prepare_angle_defects(&asset)` computes every vertex's
interior Gaussian angle defect, `2π − Σ` incident corner angles, on a
`GpuMeshAsset` (`gpu_angle_defects.wgsl`, module `gpu_curvature`). This is
the quantity of `PreparedInteriorAngleDefects::sample` and of MeshLib's
`discreteGaussianCurvature`, which together make the
CURVATURE_MESHLIB_CONTRACT_DRAFT.md comparison. One thread per vertex walks
the asset's vertex-triangle incidence. Corner angles are f32
`precise_atan2(|e1×e2|, e1·e2)` (since 2026-11-07; FXC and WARP expand the
built-in `atan2` to an approximation off by about 1e-4, see
[GPU_CURVATURE_ANALYSIS_SCREEN.md](GPU_CURVATURE_ANALYSIS_SCREEN.md)), and
TwoSum keeps every intermediate opaque, so optimized DXC cannot drop its
error term. The sum and the subtraction from 2π are
compensated (double-f32). Asset position updates are followed. Topology
validation stays with the caller, as in the CPU preparation. Wasm:
`GpuMeshAsset.angleDefects()`.

**Precision.** The error per f32 corner angle is about 5e-8. Test
`gpu_angle_defects_match_cpu` allows 1e-6 + 5e-8 per incident corner against
the f64 CPU, and checks Gauss–Bonnet (Σ = 4π) within the summed bound. It
covers a 69k-vertex deformed sphere, a UV sphere with valence-48 poles and a
cube, each before and after a position update, at adapter and
WebGPU-default limits. The comparison contract tolerance is 2e-6 absolute.
That holds for valence ≤ 20; the 48-valent poles reach 2.1e-6.

## Three lanes (2026-11-07)

`angle-defect-gpu-screen SCALE COPIES SAMPLES` (2026-11-07 version):

- **gpu-only**: `compute_resident` per member, clock stops at the
  completion fence; the defects stay resident.
- **gpu-cpu**: `compute_resident` plus the download of every member's f32
  defects into host memory, back-to-back calls.
- **cpu-only**: `PreparedInteriorAngleDefects::sample` (f64) on the host, no
  upload (the older matrix below included an upload).

One-hit is the first call of round 0; median/p95/p99 and sustained ms/call
come from the worse of two lane-order rounds for GPU lanes and the better
round for the CPU lane. Competitor: MeshLib `discreteGaussianCurvature`
(Trueform has no angle-defect adapter), measured on the same fixtures with
the MeshLib probe (`meshlib-angle-defects.jsonl`); the probe has no ×10 mode
and is limited to 1M vertices, so ×10 and Giant read n/a. Raw JSON:
results/2026-11-07-windows-three-lanes-B
(`angle-defect-*.json`).

<!-- BEGIN three-lane:angle-defect -->
| Case | Lane | One-hit ms | Median / p95 / p99 ms | Sustained ms/call | vs CPU (one-hit, med, p95, p99) | vs MeshLib (one-hit, med, p95, p99) |
|---|---|---:|---|---:|---|---|
| Small ×1 | `gpu-only` | 0.098 | 0.090 / 0.103 / 0.108 | 0.092 | 0.5×, 0.3×, 0.2×, 0.2× | 4.0×, 0.6×, 0.6×, 0.8× |
| Small ×1 | `gpu-cpu` | 0.896 | 0.097 / 0.140 / 0.264 | 0.103 | 0.1×, 0.3×, 0.2×, 0.1× | 0.4×, 0.6×, 0.4×, 0.3× |
| Small ×1 | `cpu-only` | 0.047 | 0.025 / 0.025 / 0.025 | 0.025 | 1× | 8.3×, 2.2×, 2.4×, 3.3× |
| Small ×10 | `gpu-only` | 0.315 | 0.352 / 0.826 / 3.524 | 0.484 | 1.4×, 1.1×, 0.6×, 0.1× | n/a |
| Small ×10 | `gpu-cpu` | 2.392 | 1.336 / 2.465 / 3.506 | 1.600 | 0.2×, 0.3×, 0.2×, 0.1× | n/a |
| Small ×10 | `cpu-only` | 0.447 | 0.405 / 0.466 / 0.515 | 0.418 | 1× | n/a |
| Medium ×1 | `gpu-only` | 0.128 | 0.120 / 0.138 / 0.153 | 0.121 | 11.0×, 7.1×, 8.8×, 8.1× | 17.4×, 14.2×, 14.6×, 15.9× |
| Medium ×1 | `gpu-cpu` | 1.415 | 0.145 / 0.160 / 0.164 | 0.145 | 1.0×, 5.9×, 7.6×, 7.5× | 1.6×, 11.8×, 12.6×, 14.8× |
| Medium ×1 | `cpu-only` | 1.409 | 0.853 / 1.211 / 1.237 | 0.921 | 1× | 1.6×, 2.0×, 1.7×, 2.0× |
| Medium ×10 | `gpu-only` | 0.549 | 0.557 / 0.565 / 3.239 | 0.602 | 16.1×, 17.7×, 24.1×, 4.2× | n/a |
| Medium ×10 | `gpu-cpu` | 3.533 | 1.534 / 1.867 / 4.039 | 1.613 | 2.5×, 6.4×, 7.3×, 3.4× | n/a |
| Medium ×10 | `cpu-only` | 8.865 | 9.843 / 13.62 / 13.74 | 10.54 | 1× | n/a |
| Huge ×1 | `gpu-only` | 0.211 | 0.213 / 0.242 / 0.325 | 0.218 | 81.6×, 68.3×, 68.5×, 53.3× | 140.0×, 131.4×, 138.1×, 106.7× |
| Huge ×1 | `gpu-cpu` | 1.730 | 0.751 / 0.859 / 0.875 | 0.792 | 9.9×, 19.4×, 19.3×, 19.8× | 17.1×, 37.3×, 39.0×, 39.7× |
| Huge ×1 | `cpu-only` | 17.21 | 14.56 / 16.60 / 17.33 | 14.94 | 1× | 1.7×, 1.9×, 2.0×, 2.0× |
| Huge ×10 | `gpu-only` | 1.983 | 1.862 / 1.910 / 1.931 | 1.865 | 93.4×, 80.0×, 96.7×, 96.1× | n/a |
| Huge ×10 | `gpu-cpu` | 138.3 | 8.513 / 9.347 / 10.05 | 9.097 | 1.3×, 17.5×, 19.8×, 18.5× | n/a |
| Huge ×10 | `cpu-only` | 185.3 | 149.0 / 184.6 / 185.6 | 153.1 | 1× | n/a |
| Giant ×1 | `gpu-only` | 0.737 | 0.614 / 0.632 / 0.635 | 0.617 | 97.4×, 118.4×, 127.9×, 147.5× | n/a |
| Giant ×1 | `gpu-cpu` | 53.19 | 3.248 / 3.405 / 3.462 | 3.358 | 1.3×, 22.4×, 23.7×, 27.0× | n/a |
| Giant ×1 | `cpu-only` | 71.77 | 72.71 / 80.78 / 93.63 | 75.45 | 1× | n/a |
| Giant ×10 | `gpu-only` | 5.753 | 5.642 / 5.692 / 5.692 | 5.641 | 124.9×, 126.7×, 128.4×, 128.4× | n/a |
| Giant ×10 | `gpu-cpu` | 680.4 | 30.82 / 31.16 / 31.16 | 32.65 | 1.1×, 23.2×, 23.4×, 23.4× | n/a |
| Giant ×10 | `cpu-only` | 718.4 | 714.6 / 730.8 / 730.8 | 720.3 | 1× | n/a |

MeshLib reference cells (ms, one-hit / median / p95 / p99):

- small x1: 0.388 / 0.054 / 0.060 / 0.083
- medium x1: 2.218 / 1.706 / 2.013 / 2.434
- huge x1: 29.55 / 28.01 / 33.46 / 34.73
<!-- END three-lane:angle-defect -->

**Lane 2 misses 5× only at Small**, where the CPU computes the 482 defects in
25 µs and any GPU round trip (0.1 ms ×1, 1.3 ms ×10) is slower. From Medium
up lane 2 is 5.9–6.4× (Medium), 17–19× (Huge) and about 23× (Giant) at the
median; the downloaded payload is 4 bytes per vertex. Against MeshLib, lane 2
is 11.8× at Medium ×1 and 37× at Huge ×1; MeshLib's probe cannot load Giant
(1M-vertex limit). Lane 2 is the
first GPU lane of round 0, so its one-hit includes pipeline and buffer
creation (53 ms ×1, 680 ms ×10 at Giant, about 1× the CPU). Small and Medium cells
predate the 2026-11-07 base merge (adapter not recorded); Huge and Giant
record Vulkan.

## Matrix (`angle-defect-gpu-screen SCALE COPIES SAMPLES`)

The CPU lane is `PreparedInteriorAngleDefects::sample` (f64, prepared once
per member, single-threaded as in the contract) plus upload of f32 values
plus a fence. The GPU lane submits every member's pass and waits for each.
60 samples, both lane orders, warmup of at least 20 calls and 500 ms. Timing
ends before the verification download.

| Case | First CPU / GPU ms | CPU med / p95 / p99 ms | GPU med / p95 / p99 ms | CPU / GPU (med, p95, p99) |
|---|---|---|---|---|
| Small ×1 | 0.6 / 0.3 | 0.083 / 0.088 / 0.104 | 0.072 / 0.074 / 0.077 | 1.1×, 1.2×, 1.4× |
| Small ×10 | 1.7 / 0.5 | 0.413 / 0.462 / 0.545 | 0.270 / 0.322 / 2.053 | 1.5×, 1.4×, 0.3× |
| Medium ×1 | 1.4 / 0.3 | 0.891 / 0.901 / 0.918 | 0.099 / 0.106 / 0.132 | 9.0×, 8.5×, 7.0× |
| Medium ×10 | 10.4 / 0.8 | 8.628 / 8.919 / 10.768 | 0.524 / 0.529 / 2.544 | 16.5×, 16.9×, 4.2× |
| Huge ×1 | 15.1 / 0.4 | 14.062 / 14.430 / 14.915 | 0.210 / 0.213 / 0.227 | 67.0×, 67.7×, 65.6× |
| Huge ×10 | 180.3 / 15.5 | 140.587 / 143.469 / 144.652 | 1.822 / 1.850 / 2.466 | 77.1×, 77.6×, 58.6× |
| Giant ×1 | 78.0 / 9.0 | 70.517 / 72.367 / 74.339 | 0.597 / 0.622 / 0.626 | 118.1×, 116.3×, 118.8× |
| Giant ×10 | 1058.7 / 75.3 | 711.624 / 722.528 / 730.531 | 5.590 / 5.883 / 8.982 | 127.3×, 122.8×, 81.3× |


From Medium up the GPU is 9–127× faster at the median. Small is round-trip
bound (1.1–1.5×). The p99 cells below 5× (Small ×10, Medium ×10) are single
GPU-lane spikes of about 2 ms.


## Matrix 2026-11-07: three lanes, after `precise_atan2`

The binary was built from `gpu-w2/smooth` at ffbc393c, on a loaded host.
- Lanes:
  - `gpu-only (resident)` is the GPU lane above.
  - `gpu-cpu (download)` also reads the f32 defects back to the host on
    every call.
  - `cpu + upload` is the resident control: the CPU values are uploaded
    and fenced.
- The ratios are cpu-only / lane. **The 5× verdict is judged on gpu-cpu.**
- Raw JSON:
  results/2026-11-07-windows-smooth/angle.

| Case | Lane | One-hit | Median | p95 | p99 | cpu-only / lane (one-hit, med, p95, p99) |
|---|---|---:|---:|---:|---:|---|
| Small x1 (482 vertices) | cpu-only (`sample`) | 0.037 | 0.025 | 0.027 | 0.030 |  |
|  | gpu-cpu (download) | 0.937 | 0.079 | 0.100 | 0.182 | 0.0x, 0.3x, 0.3x, 0.2x |
|  | gpu-only (resident) | 0.115 | 0.068 | 0.079 | 0.090 | 0.3x, 0.4x, 0.3x, 0.3x |
|  | cpu + upload (resident control) | 0.313 | 0.094 | 0.120 | 0.245 |  |
| Small x10 (482 vertices) | cpu-only (`sample`) | 0.289 | 0.251 | 0.295 | 0.418 |  |
|  | gpu-cpu (download) | 2.25 | 0.962 | 1.11 | 3.37 | 0.1x, 0.3x, 0.3x, 0.1x |
|  | gpu-only (resident) | 0.334 | 0.284 | 0.357 | 0.525 | 0.9x, 0.9x, 0.8x, 0.8x |
|  | cpu + upload (resident control) | 0.898 | 0.593 | 0.685 | 0.839 |  |
| Medium x1 (15202 vertices) | cpu-only (`sample`) | 0.897 | 0.828 | 0.879 | 0.937 |  |
|  | gpu-cpu (download) | 0.893 | 0.135 | 0.144 | 0.168 | 1.0x, 6.1x, 6.1x, 5.6x |
|  | gpu-only (resident) | 0.145 | 0.098 | 0.105 | 0.112 | 6.2x, 8.5x, 8.4x, 8.4x |
|  | cpu + upload (resident control) | 1.16 | 0.964 | 1.54 | 1.57 |  |
| Medium x10 (15202 vertices) | cpu-only (`sample`) | 8.69 | 8.41 | 8.95 | 10.4 |  |
|  | gpu-cpu (download) | 2.41 | 1.38 | 1.85 | 3.19 | 3.6x, 6.1x, 4.8x, 3.3x |
|  | gpu-only (resident) | 0.573 | 0.526 | 0.541 | 0.724 | 15.2x, 16.0x, 16.5x, 14.4x |
|  | cpu + upload (resident control) | 12.5 | 9.14 | 9.92 | 11.1 |  |
| Huge x1 (261634 vertices) | cpu-only (`sample`) | 14.0 | 14.0 | 15.1 | 16.5 |  |
|  | gpu-cpu (download) | 1.72 | 0.847 | 1.10 | 1.26 | 8.1x, 16.6x, 13.8x, 13.1x |
|  | gpu-only (resident) | 0.622 | 0.214 | 0.222 | 0.381 | 22.5x, 65.5x, 68.0x, 43.4x |
|  | cpu + upload (resident control) | 15.9 | 15.1 | 16.8 | 20.7 |  |
| Huge x10 (261634 vertices) | cpu-only (`sample`) | 144 | 144 | 150 | 208 |  |
|  | gpu-cpu (download) | 126 | 7.98 | 9.00 | 9.72 | 1.1x, 18.0x, 16.7x, 21.4x |
|  | gpu-only (resident) | 15.2 | 1.81 | 1.83 | 1.85 | 9.5x, 79.5x, 82.3x, 112x |
|  | cpu + upload (resident control) | 147 | 155 | 166 | 180 |  |
| Giant x1 (1325954 vertices) | cpu-only (`sample`) | 70.7 | 71.8 | 78.4 | 86.2 |  |
|  | gpu-cpu (download) | 53.6 | 3.14 | 3.19 | 3.27 | 1.3x, 22.9x, 24.5x, 26.3x |
|  | gpu-only (resident) | 4.52 | 0.625 | 0.648 | 0.660 | 15.6x, 115x, 121x, 131x |
|  | cpu + upload (resident control) | 73.4 | 76.8 | 90.7 | 94.7 |  |
| Giant x10 (1325954 vertices) | cpu-only (`sample`) | 752 | 720 | 764 | 764 |  |
|  | gpu-cpu (download) | 531 | 30.9 | 31.6 | 31.6 | 1.4x, 23.3x, 24.2x, 24.2x |
|  | gpu-only (resident) | 74.6 | 5.54 | 6.68 | 6.68 | 10.1x, 130x, 114x, 114x |
|  | cpu + upload (resident control) | 792 | 891 | 933 | 933 |  |

- **From Medium up, the gpu-cpu median is 6.1–23.3×** and gpu-only is
  8.5–130×.
- **Below 5× on gpu-cpu:**
  - Small, which is round-trip bound against a 0.025 ms CPU call;
  - the Medium x10 tails (3.3–4.8×);
  - the one-hit of every size except Medium x1 and Huge x1. The first
    download allocates its readback buffers and faults in the output: 53.6
    ms for Giant x1 and 126 ms for Huge x10. Later calls take 3.1 and 8.0
    ms.
- `precise_atan2` costs nothing measurable here: interleaved, the
  resident Giant lane took 0.62/0.64 ms before and 0.61/0.62 ms after (see
  [GPU_CURVATURE_ANALYSIS_SCREEN.md](GPU_CURVATURE_ANALYSIS_SCREEN.md)).

## Wave 15 (2026-11-16): competitors, and the output faulted in during the transfer

Branch `measure/w15-coverage-surface`. Tables, method and raw results:
[COMPETITOR_COVERAGE_W15_SURFACE.md](COMPETITOR_COVERAGE_W15_SURFACE.md).

- **Kept change.** `GpuResidentAngleDefects::download` allocates and zero-fills
  its output right after submitting the copy, so the page faults overlap the
  transfer, and then copies the mapped words into it (the same values).
  Same-hold A/B against `origin/dev`, order A B B A: Giant `gpu-cpu` 3.30 ->
  2.84 ms (mean of the round medians), Huge 0.808 -> 0.636 ms; every B round is
  below every A round at both sizes; Medium and Small are unchanged within
  noise; `gpu-only` is unchanged.
- **Where the time goes at Giant.** Of the download, about 2.4 ms is the pass
  (0.6 ms) and 5.3 MB across the Gen1 link; the host copy was 0.6 ms and is now
  0.3 ms. A longer spin on the fence changes nothing. The lane is
  transfer-bound.
- **Competitors, same holds, Giant x1.** `gpu-cpu` 2.99 ms; MeshLib 3.2.0.29
  `discreteGaussianCurvatures` 7.54 ms (2.52x in that busy hold; 1.76x against
  MeshLib's fastest median of the campaign, 5.26 ms); Manifold
  `CalculateCurvature` (area-normalised, copies the mesh) 130 ms; Trueform has
  no operation. MeshLib's f32 defects sum to 12.798 at Giant instead of 4 pi;
  Crater's CPU f64 sum is 4 pi at every size, and the GPU f32 lane sums to
  12.590 at Giant (drift 0.023, against MeshLib's 0.232).

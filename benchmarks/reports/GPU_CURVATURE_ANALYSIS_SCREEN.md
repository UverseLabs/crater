# GPU curvature analysis vs CPU (2026-10-10)

`GpuMeshDevice::prepare_curvature(mesh, options)` (module
`gpu_curvature_field`, `gpu_curvature_field.wgsl`) computes the per-vertex
values of `analyze_curvature` on the GPU. It returns the same
`MeshCurvature`, or keeps them resident.

## What runs where

**GPU, one thread per vertex.** Each thread walks its incident triangles in
triangle order and rebuilds every triangle from positions, as the CPU does.
It computes:
- validity: the (2A)² / longest⁴ limit and repeated indices;
- the most stable oriented cross and its unit normal;
- corner angles and cotangents;
- the mixed-Voronoi (with the obtuse fallback) or barycentric dual area.

It then sums the dual area, the angle sum, the angle-weighted normal and the
cotangent Laplace vector, and derives:
- the normal and the mean-curvature normal;
- mean and signed mean curvature;
- Gaussian or boundary defect density;
- the principal estimates and the clamp flag;
- the `Option` definedness, using the CPU's rules.

**Preparation.** One CPU analysis provides the indexed topology: incident
rows, edge classes, fans and provenance. `update_positions` changes the
geometry without redoing it. The host recomputes curvedness, shape index
and feature labels from the GPU's principal estimates.

## Precision

- **Gaussian curvature.** The angle defect 2π − Σθ (π − Σθ at boundaries)
  is the phase of the product of the corner complex numbers (e₁·e₂, |e₁×e₂|).
  The product is computed in double-f32 from exact edge differences. Near
  flat, the phase of a near-real product keeps relative precision without an
  extended-precision arctangent.
- **Mean curvature.** The cotangent Laplace sum cancels strongly, so it is
  double-f32 too, with double-f32 cotangents.

### TwoSum is optimized away

The textbook TwoSum `s = a + b; v = s − a; e = (a − (s − v)) + (b − v)`
returned **exactly zero** error terms on this driver (RTX 4090, Vulkan).
The compiler treats float addition as associative and rewrites `(a + b) − a`
as `b`. (TwoProduct via `fma` was fine on Vulkan, but not on D3D12; see
below.)

Multiplying by a uniform 1.0 was not enough, because reassociation still
cancels `v`. Routing every intermediate through `bitcast` and an integer XOR
with a uniform zero (`opaque`) restores the IEEE error terms. Before the
fix, the 512×512 sphere's Gaussian curvature differed from the CPU by up to
21% (relative to the curvature scale); after it, by 1.3e-6.

The other shaders that rely on TwoSum (angle defects, fidelity, measure,
registration, statistical outliers) get the same fix separately.

### D3D12 compilers (2026-11-07)

On D3D12 the curvature and angle-defect shaders lost precision in four
ways. Each is fixed in the shader (`gpu-w2/smooth`, ac2df25a, plus the
output binding from `gpu-w2/curvdebug`, d0c446b3):

| Problem | Where | Fix |
|---|---|---|
| `fma(a, b, -p)` lowers to `mad`, which WARP does not fuse: the product error term is 0, and double-f32 products fall back to f32. Fine-sphere Gaussian error 1e-1. | WARP (FXC and DXC) | `two_product` uses a Veltkamp split and Dekker's product on XOR-opaque intermediates (patch from the fma audit, `reviews/fma-d3d.md`). |
| Optimized DXC reassociates the non-opaque inner `s - v` in `a - (s - v)`, and TwoSum loses its error term. Sphere Gaussian 1.4e-4 and mean 4.1e-6, against a bound of 1e-5. | DXC (4090 and WARP), release builds | The inner subtraction is opaque too: `opaque(a - opaque(s - v)) + opaque(b - v)`. |
| `atan2` expands to an approximation off by about 1e-4 (angle-sum error 1.2e-4 on FXC). | FXC, WARP | `precise_atan2`: octant reduction to min / max, a pi/4 shift, and a 10-term alternating series in plain f32 operations (truncation below 1e-9 relative). It is used for corner angles and for the defect phase, and in the angle-defect shader. |
| Flag and count words passed through f32 as subnormals, which FXC flushed: every flag read 0. | FXC | The output is `array<vec4<u32>>`; floats are stored as bits. |

The same non-opaque `s - v` pattern is still in the deformation,
fidelity, measure, registration and statistical shaders (other areas).

After the fixes, `gpu_curvature_field` and `gpu_curvature` pass on all
five lanes: Vulkan, D3D12 FXC and DXC (RTX 4090), and FXC and DXC on WARP
(backend override). The worst sphere errors on FXC are 2.3e-7 (angle sum)
and 3.1e-7 (Gaussian), down from 1.2e-4 and 1.3e-4.
`tests/gpu_curvature_field_dx12.rs` now requires the worst relative angle,
mean and defect error to be at most 1e-5 and prints it per case. The
curvature probe in `tests/gpu_fma_kernels_dx12.rs` is no longer ignored.

## Tests

`gpu_curvature_matches_cpu` compares against `analyze_curvature` on:
- a 96×64 deformed sphere;
- a fine 512×512 sphere;
- a bumpy open sheet with boundary vertices;

each with mixed-Voronoi and barycentric weighting.

Provenance and every validity field must be equal, except the discriminant
clamp flag of near-umbilic vertices. Every `Option` must match in
definedness. The bounds, relative to the curvature scale, are:

| Quantity | Bound | Observed worst |
|---|---|---|
| Dual area | 1e-5 | 1.3e-6 |
| Angle sum | 1e-5 | 4.6e-7 |
| Mean curvature | 1e-5 | 1.2e-6 |
| Gaussian curvature | 1e-5 | 1.3e-6 |
| Boundary defect | 1e-5 | 3.4e-7 |
| Principal estimates | 1e-3 | 1.3e-4 (fine sphere) |

The principal estimates carry the discriminant's square-root sensitivity at
near-umbilic vertices.

## Three lanes (2026-11-07)

`curvature-gpu-screen SCALE COPIES SAMPLES [WARMUPS [CPU_SAMPLES]]`
(2026-11-07 version, bench only; the curvature source is unchanged):

- **gpu-only**: every copy dispatched, clock stops at the completion fence;
  the curvature buffers stay resident.
- **gpu-cpu**: the same plus the download into `MeshCurvature` (64 bytes per
  vertex, materialized with provenance), back-to-back calls.
- **cpu-only**: `analyze_curvature` on the host.

One-hit is the first call of round 0; median/p95/p99 and sustained ms/call
come from the worse of two lane-order rounds for GPU lanes and the better
round for the CPU lane. Competitor: none equivalent (no Trueform, MeshLib or
Manifold adapter computes the full mixed-Voronoi `MeshCurvature`; the
interior angle defects alone are compared in
[GPU_ANGLE_DEFECT_SCREEN.md](GPU_ANGLE_DEFECT_SCREEN.md)). Raw JSON:
results/2026-11-07-windows-three-lanes-B
(`curvature-*.json`).

<!-- BEGIN three-lane:curvature -->
| Case | Lane | One-hit ms | Median / p95 / p99 ms | Sustained ms/call | vs CPU (one-hit, med, p95, p99) | vs competitor (one-hit, med, p95, p99) |
|---|---|---:|---|---:|---|---|
| Small ×1 | `gpu-only` | 0.158 | 0.124 / 0.133 / 0.134 | 0.123 | 2.8×, 1.9×, 3.0×, 3.4× | n/a |
| Small ×1 | `gpu-cpu` | 1.704 | 0.454 / 0.649 / 0.670 | 0.473 | 0.3×, 0.5×, 0.6×, 0.7× | n/a |
| Small ×1 | `cpu-only` | 0.443 | 0.241 / 0.403 / 0.453 | 0.270 | 1× | n/a |
| Small ×10 | `gpu-only` | 0.794 | 0.621 / 0.685 / 0.753 | 0.630 | 3.6×, 4.6×, 6.5×, 6.0× | n/a |
| Small ×10 | `gpu-cpu` | 6.184 | 4.957 / 6.647 / 8.044 | 5.403 | 0.5×, 0.6×, 0.7×, 0.6× | n/a |
| Small ×10 | `cpu-only` | 2.866 | 2.830 / 4.479 / 4.492 | 3.485 | 1× | n/a |
| Medium ×1 | `gpu-only` | 0.462 | 0.271 / 0.299 / 0.354 | 0.276 | 45.0×, 51.1×, 62.7×, 53.4× | n/a |
| Medium ×1 | `gpu-cpu` | 3.270 | 2.584 / 3.548 / 3.601 | 3.400 | 6.4×, 5.3×, 5.3×, 5.3× | n/a |
| Medium ×1 | `cpu-only` | 20.83 | 13.82 / 18.78 / 18.92 | 14.70 | 1× | n/a |
| Medium ×10 | `gpu-only` | 7.873 | 2.003 / 2.036 / 2.077 | 2.010 | 27.9×, 84.0×, 89.0×, 87.2× | n/a |
| Medium ×10 | `gpu-cpu` | 29.47 | 31.04 / 32.83 / 33.59 | 35.40 | 7.4×, 5.4×, 5.5×, 5.4× | n/a |
| Medium ×10 | `cpu-only` | 219.3 | 168.2 / 181.2 / 181.2 | 172.0 | 1× | n/a |
| Huge ×1 | `gpu-only` | 3.403 | 0.805 / 0.814 / 0.826 | 0.791 | 74.5×, 337.9×, 339.9×, 334.7× | n/a |
| Huge ×1 | `gpu-cpu` | 21.57 | 19.01 / 29.18 / 41.43 | 27.36 | 11.8×, 14.3×, 9.5×, 6.7× | n/a |
| Huge ×1 | `cpu-only` | 253.6 | 272.2 / 276.5 / 276.5 | 271.7 | 1× | n/a |
| Huge ×10 | `gpu-only` | 39.41 | 6.995 / 7.055 / 7.055 | 6.998 | 62.3×, 327.8×, 338.1×, 338.1× | n/a |
| Huge ×10 | `gpu-cpu` | 211.6 | 194.3 / 212.2 / 212.2 | 246.2 | 11.6×, 11.8×, 11.2×, 11.2× | n/a |
| Huge ×10 | `cpu-only` | 2454.6 | 2293.3 / 2385.1 / 2385.1 | 2326.0 | 1× | n/a |
| Giant ×1 | `gpu-only` | 8.870 | 1.763 / 1.777 / 1.777 | 1.765 | 130.5×, 631.5×, 633.1×, 633.1× | n/a |
| Giant ×1 | `gpu-cpu` | 88.05 | 70.43 / 77.02 / 77.02 | 92.76 | 13.1×, 15.8×, 14.6×, 14.6× | n/a |
| Giant ×1 | `cpu-only` | 1157.6 | 1113.2 / 1124.9 / 1124.9 | 1122.6 | 1× | n/a |
| Giant ×10 | `gpu-only` | 66.49 | 17.09 / 17.27 / 17.27 | 17.13 | 182.4×, 723.1×, 715.8×, 715.8× | n/a |
| Giant ×10 | `gpu-cpu` | 1081.9 | 769.4 / 834.4 / 834.4 | 1058.2 | 11.2×, 16.1×, 14.8×, 14.8× | n/a |
| Giant ×10 | `cpu-only` | 12127.7 | 12361.7 / 12361.7 / 12361.7 | 12361.7 | 1× | n/a |
<!-- END three-lane:curvature -->

**Lane 2 misses 5× only at Small.** There the whole analysis is 0.24 ms on the
CPU for 482 vertices and the GPU call plus download and `MeshCurvature`
materialization is a fixed round trip (0.45 ms ×1, 5 ms ×10). From Medium up
lane 2 is 5.3–5.4× (Medium), 12–14× (Huge) and 16× (Giant) at the median;
lane 1 (resident) is 600–720× at Giant. Lane 2 is dominated by moving 64
bytes per vertex (85 MB for Giant ×1) over the Gen1 link and filling the
host `MeshCurvature`; the curvature source was not changed here (owned by the
curvature debug work), so no readback reduction was attempted. Small and
Medium cells predate the 2026-11-07 base merge (adapter not recorded); Huge
and Giant record Vulkan.

## Matrix (`curvature-gpu-screen SCALE COPIES SAMPLES [WARMUPS]`)

Mixed-Voronoi analysis of a deformed sphere, for COPIES prepared meshes.
Both lanes return `MeshCurvature`:
- **CPU lane:** `analyze_curvature`.
- **GPU lane:** every copy submitted, then each downloaded (64 bytes per
  vertex) and materialized in parallel, with provenance from the
  preparation.

Method:
- Warmup is at least 5 calls and 500 ms (fewer for Giant).
- Both lane orders. Each cell compares the worst GPU round against the best
  CPU round.
- The last call must match the CPU: signed mean and Gaussian curvature
  within 1e-4, and the same definedness.
- Windows 11, RTX 4090 (Vulkan), Ryzen 9 7950X.
- Raw JSON:
  results/2026-10-10-windows-curvature-gpu-screen.

| Case | Vertices | First CPU / GPU ms | CPU med / p95 / p99 ms | GPU med / p95 / p99 ms | CPU / GPU (med, p95, p99) |
|---|---:|---|---|---|---|
| Small ×1 | 482 | 0.3 / 1.2 | 0.22 / 0.22 / 0.24 | 0.32 / 0.45 / 0.54 | 0.7×, 0.5×, 0.5× |
| Small ×10 | 482 | 2.7 / 4.5 | 2.39 / 2.64 / 3.10 | 3.35 / 3.68 / 5.04 | 0.7×, 0.7×, 0.6× |
| Medium ×1 | 15202 | 12.7 / 2.7 | 11.56 / 14.07 / 19.50 | 1.75 / 2.03 / 2.08 | 6.6×, 6.9×, 9.4× |
| Medium ×10 | 15202 | 126.5 / 25.7 | 117.42 / 127.03 / 140.80 | 24.52 / 31.81 / 31.96 | 4.8×, 4.0×, 4.4× |
| Huge ×1 | 261634 | 196.7 / 19.4 | 187.01 / 210.22 / 214.59 | 18.44 / 25.86 / 26.00 | 10.1×, 8.1×, 8.3× |
| Huge ×10 | 261634 | 1922.0 / 221.9 | 1843.29 / 1863.32 / 1863.32 | 198.32 / 213.04 / 213.04 | 9.3×, 8.7×, 8.7× |
| Giant ×1 | 1325954 | 1032.8 / 102.3 | 998.80 / 1031.16 / 1031.16 | 88.35 / 91.38 / 91.38 | 11.3×, 11.3×, 11.3× |
| Giant ×10 | 1325954 | 12299.7 / 1005.8 | 10055.44 / 10063.11 / 10063.11 | 805.20 / 835.43 / 835.43 | 12.5×, 12.0×, 12.0× |

**From Medium up, the GPU path is 4–12.6× faster.** On Huge and Giant the
GPU lane is mostly the 64-byte-per-vertex readback and the host
materialization of the `MeshCurvature` structs, which run in parallel.
Small (482 vertices) stays on the CPU's side of a round trip.

## Kept changes (GPU lane)

| Change | Huge | Giant |
|---|---|---|
| Parallel materialization | 26.3 → 19.9 ms | 130 → 92 ms |
| 64-byte instead of 80-byte readback (curvedness and shape index recomputed on the host) | 19.9 → 18.1 ms | 92 → 90 ms |


## Matrix 2026-11-07: three lanes, after the D3D12 fixes

The binary was built from `gpu-w2/smooth` at ffbc393c, with curvdebug and
the 2026-11-07 base merged. It ran on a loaded host (other agents
compiling, CPU at 100 %).
- Lanes:
  - `gpu-cpu (download)` is the GPU lane above: every copy is submitted,
    then each is downloaded and materialized as `MeshCurvature`.
  - `gpu-only (resident)` keeps the values in the GPU buffer and waits on
    the fence.
- Each cell compares the worst GPU round against the best CPU round. The
  ratios are cpu-only / lane. **The 5× verdict is judged on gpu-cpu.**
- Raw JSON:
  results/2026-11-07-windows-smooth/curvature.

| Case | Lane | One-hit | Median | p95 | p99 | cpu-only / lane (one-hit, med, p95, p99) |
|---|---|---:|---:|---:|---:|---|
| Small x1 (482 vertices) | cpu-only (`analyze_curvature`) | 1.67 | 0.239 | 0.379 | 1.81 |  |
|  | gpu-cpu (download) | 18.8 | 1.22 | 7.15 | 8.35 | 0.1x, 0.2x, 0.1x, 0.2x |
|  | gpu-only (resident) | 0.188 | 0.167 | 0.638 | 3.83 | 8.9x, 1.4x, 0.6x, 0.5x |
| Small x10 (482 vertices) | cpu-only (`analyze_curvature`) | 2.83 | 2.68 | 3.82 | 4.15 |  |
|  | gpu-cpu (download) | 4.90 | 4.14 | 4.87 | 6.15 | 0.6x, 0.6x, 0.8x, 0.7x |
|  | gpu-only (resident) | 1.02 | 0.928 | 0.974 | 2.51 | 2.8x, 2.9x, 3.9x, 1.6x |
| Medium x1 (15202 vertices) | cpu-only (`analyze_curvature`) | 14.6 | 13.2 | 14.3 | 14.4 |  |
|  | gpu-cpu (download) | 3.03 | 2.01 | 2.53 | 2.68 | 4.8x, 6.6x, 5.7x, 5.4x |
|  | gpu-only (resident) | 0.503 | 0.405 | 0.418 | 0.430 | 29.0x, 32.6x, 34.3x, 33.6x |
| Medium x10 (15202 vertices) | cpu-only (`analyze_curvature`) | 147 | 128 | 138 | 138 |  |
|  | gpu-cpu (download) | 21.6 | 22.6 | 28.7 | 28.7 | 6.8x, 5.7x, 4.8x, 4.8x |
|  | gpu-only (resident) | 5.17 | 3.57 | 3.62 | 3.62 | 28.4x, 35.9x, 38.3x, 38.3x |
| Huge x1 (261634 vertices) | cpu-only (`analyze_curvature`) | 232 | 212 | 241 | 241 |  |
|  | gpu-cpu (download) | 19.5 | 17.6 | 21.2 | 21.2 | 11.9x, 12.0x, 11.4x, 11.4x |
|  | gpu-only (resident) | 5.46 | 1.33 | 1.38 | 1.38 | 42.5x, 160x, 175x, 175x |
| Huge x10 (261634 vertices) | cpu-only (`analyze_curvature`) | 2074 | 1996 | 2099 | 2099 |  |
|  | gpu-cpu (download) | 222 | 186 | 199 | 199 | 9.3x, 10.7x, 10.5x, 10.5x |
|  | gpu-only (resident) | 52.4 | 12.5 | 12.5 | 12.5 | 39.6x, 159x, 168x, 168x |
| Giant x1 (1325954 vertices) | cpu-only (`analyze_curvature`) | 1079 | 1100 | 1141 | 1141 |  |
|  | gpu-cpu (download) | 94.6 | 75.5 | 79.9 | 79.9 | 11.4x, 14.6x, 14.3x, 14.3x |
|  | gpu-only (resident) | 17.8 | 3.41 | 3.44 | 3.44 | 60.5x, 322x, 332x, 332x |
| Giant x10 (1325954 vertices) | cpu-only (`analyze_curvature`) | 11795 | 11239 | 11582 | 11582 |  |
|  | gpu-cpu (download) | 1043 | 711 | 793 | 793 | 11.3x, 15.8x, 14.6x, 14.6x |
|  | gpu-only (resident) | 37.1 | 31.0 | 31.0 | 31.0 | 318x, 362x, 373x, 373x |

- **From Medium up, gpu-cpu is 4.8–15.8×**: only Medium x1 one-hit and
  Medium x10 p95/p99 are at 4.8×. gpu-only is 28–373×.
- **Giant x1 download:** 75.5 ms median, against 88 ms on 2026-10-10. It
  is still the 64-byte-per-vertex readback (85 MB, at least 26 ms on the
  Gen1 link) plus the host's materialization of 1.3 million
  `VertexCurvature` structs. The host readback path belongs to the
  curvdebug agent, so it was not changed here.
- **Small (482 vertices) stays on the CPU's side.** The gpu-cpu one-hit
  (18.8 ms) and the x1 tails are single stalls on the loaded host.

### Cost of the D3D12 fixes (Vulkan, interleaved A/B)

The screens were built at 22eddebc (before) and ac2df25a (the fixes:
Dekker products, opaque TwoSum, `precise_atan2`, integer output words),
and run interleaved in one lock hold per screen. Two rounds, x1, median ms
(raw JSON:
results/2026-11-07-windows-smooth/curvature-fix-ab):

| Case | Lane | Before | After |
|---|---|---|---|
| Curvature Medium | gpu-only (resident) | 0.244 / 0.245 | 0.399 / 0.403 |
| Curvature Medium | gpu-cpu (download) | 1.72 / 1.73 | 2.32 / 2.15 |
| Curvature Huge | gpu-only (resident) | 0.731 / 0.749 | 1.279 / 1.314 |
| Curvature Huge | gpu-cpu (download) | 14.2 / 15.8 | 14.6 / 17.6 |
| Angle defects Huge | gpu-only (resident) | 0.208 / 0.217 | 0.210 / 0.212 |
| Angle defects Giant | gpu-only (resident) | 0.619 / 0.639 | 0.607 / 0.620 |
| Angle defects Giant | gpu-cpu (download) | 3.38 / 6.01 | 3.18 / 3.11 |

The curvature kernel is now arithmetic-bound: it is 1.65–1.75× slower.
The gpu-cpu lane, where the 64-byte-per-vertex readback and the host
materialization dominate, is 3–25 % slower. Angle defects are
memory-bound and do not change. Correctness wins: before the fixes, D3D12
results were wrong by up to 1e-1 (WARP) or 1e-4 (FXC, DXC).

This is a development screen, not certified competitor evidence.

## Wave 15 (2026-11-16): competitors, and a mean + Gaussian emit

Branch `measure/w15-coverage-surface`. Tables, method and raw results:
[COMPETITOR_COVERAGE_W15_SURFACE.md](COMPETITOR_COVERAGE_W15_SURFACE.md).

- **Where the time goes at Giant (`gpu-cpu`, full emit).** The lane is
  host-bound, not bus-bound: of a 70 ms download, 56 ms build the
  `VertexCurvature` values and the summary, 10 ms copy the provenance, and 0.2
  ms wait for mapped pieces (the 85 MB transfer hides behind the host work).
- **Kept change.** `GpuResidentCurvature::download_mean_gaussian` returns
  `[signed mean, Gaussian]` per vertex. A pack pass
  (`gpu_curvature_scalars.wgsl`) copies the two words as u32 bits, NaN where
  the analysis has no value; 8 bytes per vertex cross the bus instead of 64 and
  no `MeshCurvature` is built. The values equal the full download's bit for bit
  (tests on Vulkan and D3D12; the screen's `gpu-cpu-scalars` lane checks every
  round). It is built on first use; `download` and the resident lane are
  unchanged. Giant x1: 7.28 ms against 88.9 ms for the full emit.
- **Competitors, same holds, Giant x1 (two scalars per vertex each).** MeshLib
  3.2.0.29 `discreteMeanCurvatures` + `discreteGaussianCurvatures` 21.0 ms;
  Trueform 0.9.17 `make_principal_curvatures` 90.1 ms; Manifold
  `CalculateCurvature` 122 ms. The full emit is behind MeshLib; the mean +
  Gaussian emit is 2.89x ahead of it (2.37x against MeshLib's fastest median of
  the campaign, 17.2 ms); `gpu-only` (3.24 ms) is 6.49x ahead.

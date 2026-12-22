# Wave 16: face normals and similarity registration (2026-11-17)

Branch `gpu-w16/facenormals-similarity`, from `8e6a1a27`. Both changes keep
every output bit-identical to `8e6a1a27`; nothing here is approximate.

Windows 11, RTX 4090 (Vulkan, PCIe Gen1 x16 host link), Ryzen 9 7950X (32
logical processors). Crater screens use 16 rayon threads. Raw results, hold
scripts and table generators are in
results/2026-11-17-windows-w16-facenormals-similarity:
`raw/hN/*.json`, `results.json`, `tables.md`, `gates.txt` and `scripts/`.

**Host load.** Other agents were building throughout. The CPU sampled at the
start of each hold was 66-100 % busy (`raw/hN/cpu-load.txt`).

- Every cell is an A/B inside one GPU-lock hold: the competitor, the
  `8e6a1a27` screen, the head screen, then the competitor again.
- Trueform and MeshLib are CPU libraries and lose more to the load than the
  GPU lanes do. The similarity summary therefore also compares against
  MeshLib's wave-15 quiet-host medians.

## What changed

### Face normals (CPU kernel, and GPU → CPU)

The change is in `measure.rs`, in the f32 streaming kernel. That kernel runs
from 262 144 triangles on x86_64, so Huge and Giant; Small and Medium keep
their kernels.

- **Caller participation.** The rows are split into 256 chunks. The rayon
  workers *and* the calling thread claim chunks through one atomic counter
  (`rayon::in_place_scope`).
  - Before, the caller injected the job into the pool and slept until it
    finished, paying the pool's wake-up latency.
  - That latency was most of the Huge time.
- **AVX2 body.** Eight rows per step:
  - The 24 indices are loaded as three vectors and de-interleaved into the
    a/b/c corners with blends and permutes.
  - Nine gathers fetch the coordinates.
  - Three non-temporal 32-byte stores write the normals.
  - The arithmetic is the scalar kernel's (sub, cross, (x² + y²) + z², sqrt,
    1/x, mul, no FMA), so the bits are the same.
  - Rows before the first 32-byte-aligned row, and after the last full group
    of eight, take the scalar kernel.
- **GPU → CPU overlap.** `compute_face_normals_resident_and_host` now starts
  the pool's workers on the host copy first. The calling thread then encodes
  and submits the GPU pass (`face_normals_of_into_cached_overlapped`). Before,
  it submitted first and started the CPU afterwards.
  - **Lane note:** in the gpu-cpu lane the host copy is computed on the CPU,
    as before. The GPU computes the resident field at the same time.
  - Nothing but the completion word crosses the bus.

Screen overrides for A/B runs (`screen` feature only):
`CRATER_FACE_KERNEL=scalar|pool` (the scalar body, or the old pool kernel)
and `CRATER_FACE_CHUNKS=N`.

### Similarity registration (ICP warm start)

On Huge and Giant, most of an ICP iteration is the closest-point search of the
4 096 samples: the cooperative kernel, one 32-thread workgroup per query. Each
search used to start from an unbounded best distance. Now:

- **Warm queries.** A fused iteration writes the next iteration's queries with
  `w = 2` (`WARM_QUERY`, `gpu_registration.wgsl`).
  - Initial, final and multi-dispatch queries keep `w = 0`.
  - Parked queries keep their huge `w`.
- **Seeded search.** The registration uses new `WARM_START=1` closest-point
  pipelines (`gpu_mesh_query.wgsl`): split and cooperative, both tie rules.
  - A query with `w = 2` seeds the shared best distance with its distance to
    the row's previous projection, which `output_projections` still holds.
  - The seed is widened past f32 rounding:
    ((1 + 2^-10) |gap| + 2^-16 · max coordinate)².
  - The search then prunes from the root.
- **Exactness.** The seed only prunes nodes.
  - Every triangle at most the seed away is still visited, including all ties
    at the closest distance. So the winner and its tie-break are unchanged.
  - If a seeded search finds no candidate within its seed (the seed was too
    small), it searches the query again from an unbounded best, in the same
    dispatch. The cooperative kernel uses its existing exact fallback; the
    split kernel re-runs the slot's lanes.
  - So the result is the exact closest point in every case.
- **Same bits.** The new lib test `warm_closest_points_match_cold_runs`
  (`gpu_registration_warm_tests.rs`) checks this.
  - It runs similarity, rigid and point-to-plane ICP, warm and cold, twice
    each.
  - Meshes: 2 976 triangles (split kernel) and 162 816 triangles
    (cooperative kernel).
  - It requires identical results: the full `Debug` output, meaning the
    transform, every iteration and the termination.
  - In every timing hold, the `8e6a1a27` and head screens also match the CPU
    registration within 1e-4, with the same termination and iteration count.
    gpu-only matches gpu-cpu (the screen checks both).
- `CRATER_ICP_WARM=0` (screen only) turns the warm start off for A/B runs.

Tried and rejected in the lab:

- **Warm split kernel at Huge and Giant** instead of the cooperative one:
  same bits, but 2.1x slower at Huge and 3.2x slower at Giant
  (`lab/split-vs-coop-hold10.txt`).
- **Radix-4 workgroup sums** in the fused kernel: 7 % faster at Small,
  nothing at Giant, and the changed reduction order changes the bits.
- **Register-key selection rewrite:** slower.

## Results

Lanes:

- **gpu-only** stops the clock at the completion fence, with the result
  resident.
- **gpu-cpu** returns the result in host memory inside the clock.
- **cpu-only** is the CPU kernel.

Competitors, each the faster of its two runs per hold:

- Face normals: Trueform 0.9.17 `tf::compute_normals`.
- Similarity: MeshLib 3.2.0.29 `ICP` in `RigidScale` point-to-plane mode
  (`ml-icp-plane`), the fastest MeshLib variant in wave 15.

Holds:

- **Face normals:** h1, h3 and h5, each with Small, Medium, Huge and Giant.
  Screen: `mesh-normals-gpu-screen SCALE 1 N face`, N = 600/400/150/50.
- **Similarity:** h2, h4, h6, h7, h8 and h9. Screen:
  `similarity-icp-gpu-screen SCALE 1 N MAX`, 50 iterations; MAX = all at
  Small (482 samples), 4 096 otherwise.
  - MeshLib ran in h2, h7, h8 and h9 only. Its runner was deleted from disk
    during h4 and h6, and was rebuilt from the same source.

### Three lanes against the fastest competitor

Face normals, head. Each cell is the median over the three face holds of that lane's per-hold median (`cpu` = the faster of `cpu-only` and `cpu-prepared` in each hold); Trueform is the median over the same holds of its faster run per hold. Ratios are competitor / lane from those medians (above 1.00x: Crater ahead).

| Operation | Size | gpu-only | gpu-cpu | cpu | Fastest competitor | competitor / gpu-only | competitor / gpu-cpu | competitor / cpu |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Face normals | Giant | 0.228 | 1.688 | 1.614 | Trueform 2.732 | 11.97x | 1.62x | 1.69x |
| Face normals | Huge | 0.102 | 0.336 | 0.313 | Trueform 0.381 | 3.75x | 1.13x | 1.22x |
| Face normals | Medium | 0.079 | 0.283 | 0.035 | Trueform 0.040 | 0.50x | 0.14x | 1.12x |
| Face normals | Small | 0.081 | 0.136 | 0.004 | Trueform 0.013 | 0.16x | 0.09x | 3.02x |

#### Face normals: medians (ms)

Medians over the three face holds; `base` is `8e6a1a27` in the same holds.

| Size | cpu-only | cpu-prepared | gpu-cpu | gpu-cpu-download | gpu-only | Trueform | base cpu | base gpu-cpu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Small x1 | 0.004 | 0.004 | 0.136 | 0.161 | 0.081 | 0.013 | 0.004 | 0.130 |
| Medium x1 | 0.036 | 0.035 | 0.283 | 0.314 | 0.079 | 0.040 | 0.036 | 0.281 |
| Huge x1 | 0.313 | 0.315 | 0.336 | 2.651 | 0.102 | 0.381 | 0.421 | 0.442 |
| Giant x1 | 1.632 | 1.624 | 1.688 | 12.60 | 0.228 | 2.732 | 1.566 | 1.974 |

#### Face normals: hold spread against Trueform

Per-hold Trueform / Crater (each hold: Crater's lane median against Trueform's faster run in that hold), lowest and highest of the three holds.

| Size | Lane | lowest | highest | base lowest | base highest |
|---|---|---:|---:|---:|---:|
| Giant | cpu | 1.51x | 1.74x | 1.60x | 1.74x |
| Giant | gpu-cpu | 1.43x | 1.62x | 1.24x | 1.57x |
| Huge | cpu | 1.20x | 1.34x | 0.82x | 1.09x |
| Huge | gpu-cpu | 0.99x | 1.13x | 0.58x | 0.86x |
| Medium | cpu | 1.09x | 1.23x | 1.00x | 1.20x |
| Medium | gpu-cpu | 0.11x | 0.15x | 0.13x | 0.14x |
| Small | cpu | 2.74x | 3.34x | 2.67x | 3.17x |
| Small | gpu-cpu | 0.08x | 0.10x | 0.08x | 0.11x |

### Similarity registration: summary

Medians over all six similarity holds (`base` = `8e6a1a27` in the same holds). MeshLib (`ml-icp-plane`): the median over the four holds that ran it of its faster run per hold (the host was 70-100 % busy, which slows MeshLib's 32-thread CPU ICP), and the wave-15 quiet-host median ([COMPETITOR_COVERAGE_W15_PROCESSING.md](COMPETITOR_COVERAGE_W15_PROCESSING.md)), the conservative reference. The CPU lane is unchanged code (the CPU registration); its loaded-host medians are in the per-hold table.

| Size x1 | gpu-cpu | gpu-only | base gpu-cpu | base gpu-only | gpu-cpu speedup | MeshLib, same holds | MeshLib, wave 15 quiet | Fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | 2.215 | 2.200 | 2.313 | 2.292 | 1.04x | 1.580 | 1.092 | MeshLib 0.49x |
| Medium | 4.962 | 4.938 | 5.351 | 5.335 | 1.08x | 11.23 | 5.363 | MeshLib 1.08x |
| Huge | 4.760 | 4.740 | 7.141 | 7.124 | 1.50x | 11.85 | 4.859 | MeshLib 1.02x |
| Giant | 5.840 | 5.807 | 8.705 | 8.700 | 1.49x | 20.66 | 8.707 | MeshLib 1.49x |

#### Similarity registration: hold spread

| Size | head gpu-cpu, lowest-highest | base gpu-cpu, lowest-highest | MeshLib same hold / head gpu-cpu, lowest-highest | MeshLib wave 15 quiet / head gpu-cpu, lowest-highest |
|---|---|---|---|---|
| Small | 2.208-2.230 | 2.293-2.324 | 0.67x-0.98x | 0.49x-0.49x |
| Medium | 4.920-5.336 | 5.312-5.895 | 1.71x-2.82x | 1.01x-1.09x |
| Huge | 4.741-4.786 | 7.122-7.188 | 1.81x-3.08x | 1.02x-1.02x |
| Giant | 5.823-5.864 | 8.700-8.775 | 3.22x-3.79x | 1.48x-1.50x |


**Face normals: what the tables show.**

- **CPU kernel, Huge:** 1.20-1.34x faster than Trueform in all three holds.
  `8e6a1a27` was 0.82-1.09x in the same holds (level or behind). The median
  CPU time fell from 0.421 to 0.313 ms.
- **CPU kernel, Giant:** 1.51-1.74x ahead in all three holds; `8e6a1a27` was
  1.60-1.74x in the same holds.
  - At Giant the kernel is bound by memory bandwidth (80 MB per call), so the
    new body is level with the old one.
  - The lead was already there.
- **GPU → CPU, Giant:** 1.43-1.62x ahead of Trueform in all three holds;
  `8e6a1a27` was 1.24-1.57x.
  - The overlap brings the median from 1.974 to 1.688 ms.
  - Wave 15 had this cell level (1.08x in one hold, 0.82x in another).
- **GPU → CPU, Huge:** level with Trueform (0.99-1.13x); `8e6a1a27` was
  0.58-0.86x. The resident GPU pass and its completion wait add about
  0.02-0.04 ms to the 0.31 ms CPU copy.
- **Earlier lab holds, quieter host** (`face-normals-lab`, fresh output,
  `scripts/face-normals-lab.rs`):
  - Huge: head kernel 0.154-0.175 ms, Trueform 0.18-0.20 ms.
  - Giant: head kernel 1.48-1.69 ms, Trueform 2.15-2.25 ms.
- **Small and Medium:** the CPU lane leads Trueform as before (3.0x and
  1.1x). There the GPU lanes sit below a GPU dispatch's latency floor.

**Similarity: what the tables show.**

- **gpu-cpu and gpu-only against `8e6a1a27`, same holds:**
  - Giant: 1.49x faster (8.705 → 5.840 ms).
  - Huge: 1.50x faster (7.141 → 4.760 ms).
  - Medium 1.08x and Small 1.04x faster.
  - Over six holds the spread is under 1 % at Huge and Giant.
- **Against MeshLib's quiet-host wave-15 medians** (the conservative
  comparison):
  - Giant: 1.48-1.50x ahead in every hold (5.82-5.86 ms against 8.707 ms).
  - Huge 1.02x and Medium 1.01-1.09x ahead: both level.
  - Small: 0.49x, behind.
- **Against MeshLib in the same holds** (busy host): ahead 3.2-3.8x at
  Giant, 1.8-3.1x at Huge and 1.7-2.8x at Medium; 0.67-0.98x at Small.
- **Why Small stays behind.** Small (482 samples, 2 976 triangles) is bound
  by the dispatch chain of the 50 fused iterations, about 44 µs per
  iteration, not by the search. MeshLib's point-to-plane ICP stops after a
  few iterations.

## Gates

All pass (`gates.txt`):

- **Lib tests:** release, `--features gpu`, 638 passed, including
  `warm_closest_points_match_cold_runs`.
- **Normals targets:** `face_normals_streaming`, `gpu_normals_exact`,
  `gpu_normals_exact_dx12`, `gpu_mesh_asset`, `prepared_vertex_normals`.
- **Similarity and registration targets:** `gpu_similarity_registration`,
  `mesh_similarity_registration`, `gpu_registration`,
  `gpu_registration_batch`, `gpu_registration_pipeline`,
  `gpu_point_to_plane_registration`, `mesh_registration`.
- **Mesh-query targets:** `gpu_mesh_query`, `gpu_mesh_query_forced_fallback`.
- **D3D12/FXC:**
  - `gpu_mesh_query_dx12`, which now also compiles the four `WARM_START`
    entry points.
  - `gpu_registration_dx12`.
  - `gpu_point_to_plane_registration_dx12` on the hardware adapter
    (`CRATER_DX12_TEST_BACKENDS=dx12`, 273 s). Its WARP half took every core
    during other agents' timing holds, so it was stopped after 36 min and not
    re-run.
- **`CRATER_GPU_LIMITS=webgpu-default`:** the normals, similarity and
  registration targets above, plus the lib's warm, normal, registration and
  similarity tests.
- **wasm32 release:** `-p crater-wasm` and `-p crater-mesh --features gpu`.

## Per-hold tables

Generated by `scripts/tables.py` from `raw/` (also in `tables.md`):

- Crater lane medians are the mean of the screen's two round medians.
- p95 and p99 are the larger of the two rounds.
- One-hit is the first timed call of round 0.

### Face normals: hold by hold (medians, ms)

Crater lane medians are the mean of the screen's two round medians; Trueform is the faster of its two runs in the same hold (before and after Crater). Ratio = Trueform / Crater (above 1: Crater faster).

| Size | Hold | base cpu-only | head cpu-only | base gpu-cpu | head gpu-cpu | head gpu-only | Trueform | Trueform / head cpu-only | Trueform / head gpu-cpu | Trueform / base gpu-cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | h1 | 0.004 | 0.004 | 0.130 | 0.137 | 0.083 | 0.014 | 3.10x | 0.10x | 0.11x |
| Small | h3 | 0.005 | 0.004 | 0.116 | 0.130 | 0.081 | 0.013 | 3.34x | 0.10x | 0.11x |
| Small | h5 | 0.005 | 0.005 | 0.136 | 0.136 | 0.078 | 0.011 | 2.42x | 0.08x | 0.08x |
| Medium | h1 | 0.036 | 0.036 | 0.327 | 0.283 | 0.079 | 0.044 | 1.20x | 0.15x | 0.13x |
| Medium | h3 | 0.036 | 0.036 | 0.281 | 0.366 | 0.079 | 0.040 | 1.11x | 0.11x | 0.14x |
| Medium | h5 | 0.036 | 0.036 | 0.248 | 0.251 | 0.077 | 0.035 | 0.99x | 0.14x | 0.14x |
| Huge | h1 | 0.433 | 0.313 | 0.442 | 0.336 | 0.104 | 0.381 | 1.22x | 1.13x | 0.86x |
| Huge | h3 | 0.471 | 0.351 | 0.665 | 0.388 | 0.102 | 0.385 | 1.10x | 0.99x | 0.58x |
| Huge | h5 | 0.301 | 0.257 | 0.414 | 0.323 | 0.099 | 0.327 | 1.27x | 1.01x | 0.79x |
| Giant | h1 | 1.730 | 1.573 | 1.740 | 1.688 | 0.228 | 2.732 | 1.74x | 1.62x | 1.57x |
| Giant | h3 | 1.848 | 1.953 | 2.216 | 1.956 | 0.229 | 2.791 | 1.43x | 1.43x | 1.26x |
| Giant | h5 | 1.549 | 1.632 | 1.974 | 1.615 | 0.220 | 2.444 | 1.50x | 1.51x | 1.24x |

### Face normals: one-hit, median, p95, p99 per hold (ms)

| Size | Hold | Lane | One-hit | Median | p95 | p99 |
|---|---|---|---:|---:|---:|---:|
| Small | h1 | base cpu-only | 0.017 | 0.004 | 0.005 | 0.029 |
| Small | h1 | base cpu-prepared | 0.005 | 0.005 | 0.005 | 0.005 |
| Small | h1 | base gpu-cpu | 0.194 | 0.130 | 0.167 | 0.206 |
| Small | h1 | base gpu-only | 4.638 | 0.088 | 0.121 | 0.153 |
| Small | h1 | base gpu-cpu-download | 0.188 | 0.166 | 0.222 | 0.322 |
| Small | h1 | head cpu-only | 0.023 | 0.004 | 0.006 | 0.006 |
| Small | h1 | head cpu-prepared | 0.005 | 0.005 | 0.005 | 0.006 |
| Small | h1 | head gpu-cpu | 0.144 | 0.137 | 0.191 | 0.291 |
| Small | h1 | head gpu-only | 0.943 | 0.083 | 0.113 | 0.177 |
| Small | h1 | head gpu-cpu-download | 0.533 | 0.161 | 0.205 | 0.235 |
| Small | h1 | Trueform run 1 | 0.452 | 0.014 | 0.029 | 0.076 |
| Small | h1 | Trueform run 2 | 0.442 | 0.015 | 0.038 | 0.077 |
| Small | h3 | base cpu-only | 0.017 | 0.005 | 0.005 | 0.007 |
| Small | h3 | base cpu-prepared | 0.005 | 0.005 | 0.005 | 0.005 |
| Small | h3 | base gpu-cpu | 0.133 | 0.116 | 0.152 | 0.178 |
| Small | h3 | base gpu-only | 0.938 | 0.081 | 0.099 | 0.121 |
| Small | h3 | base gpu-cpu-download | 0.213 | 0.159 | 0.206 | 0.261 |
| Small | h3 | head cpu-only | 0.015 | 0.004 | 0.005 | 0.005 |
| Small | h3 | head cpu-prepared | 0.004 | 0.004 | 0.005 | 0.005 |
| Small | h3 | head gpu-cpu | 0.149 | 0.130 | 0.200 | 0.370 |
| Small | h3 | head gpu-only | 0.844 | 0.081 | 0.116 | 0.173 |
| Small | h3 | head gpu-cpu-download | 0.167 | 0.153 | 0.207 | 0.278 |
| Small | h3 | Trueform run 1 | 0.317 | 0.013 | 0.021 | 0.044 |
| Small | h3 | Trueform run 2 | 0.446 | 0.014 | 0.031 | 0.159 |
| Small | h5 | base cpu-only | 0.024 | 0.005 | 0.005 | 0.005 |
| Small | h5 | base cpu-prepared | 0.005 | 0.004 | 0.005 | 0.008 |
| Small | h5 | base gpu-cpu | 0.146 | 0.136 | 0.201 | 0.274 |
| Small | h5 | base gpu-only | 0.889 | 0.083 | 0.115 | 0.192 |
| Small | h5 | base gpu-cpu-download | 0.226 | 0.163 | 0.210 | 0.234 |
| Small | h5 | head cpu-only | 0.046 | 0.005 | 0.005 | 0.013 |
| Small | h5 | head cpu-prepared | 0.005 | 0.004 | 0.005 | 0.009 |
| Small | h5 | head gpu-cpu | 0.120 | 0.136 | 0.261 | 0.794 |
| Small | h5 | head gpu-only | 0.831 | 0.078 | 0.102 | 0.116 |
| Small | h5 | head gpu-cpu-download | 0.173 | 0.176 | 0.289 | 0.440 |
| Small | h5 | Trueform run 1 | 0.448 | 0.016 | 0.053 | 0.125 |
| Small | h5 | Trueform run 2 | 0.427 | 0.011 | 0.021 | 0.039 |
| Medium | h1 | base cpu-only | 0.119 | 0.036 | 0.041 | 0.048 |
| Medium | h1 | base cpu-prepared | 0.036 | 0.036 | 0.045 | 0.103 |
| Medium | h1 | base gpu-cpu | 0.391 | 0.327 | 0.648 | 0.828 |
| Medium | h1 | base gpu-only | 1.064 | 0.089 | 0.125 | 0.183 |
| Medium | h1 | base gpu-cpu-download | 0.366 | 0.321 | 0.413 | 0.539 |
| Medium | h1 | head cpu-only | 0.123 | 0.036 | 0.044 | 0.083 |
| Medium | h1 | head cpu-prepared | 0.037 | 0.035 | 0.038 | 0.061 |
| Medium | h1 | head gpu-cpu | 0.328 | 0.283 | 0.713 | 1.058 |
| Medium | h1 | head gpu-only | 0.963 | 0.079 | 0.139 | 0.276 |
| Medium | h1 | head gpu-cpu-download | 0.338 | 0.304 | 0.449 | 0.603 |
| Medium | h1 | Trueform run 1 | 1.011 | 0.044 | 0.075 | 0.110 |
| Medium | h1 | Trueform run 2 | 0.709 | 0.045 | 0.123 | 0.271 |
| Medium | h3 | base cpu-only | 0.102 | 0.036 | 0.040 | 0.083 |
| Medium | h3 | base cpu-prepared | 0.036 | 0.036 | 0.043 | 0.047 |
| Medium | h3 | base gpu-cpu | 0.328 | 0.281 | 0.893 | 2.002 |
| Medium | h3 | base gpu-only | 1.420 | 0.081 | 0.112 | 0.190 |
| Medium | h3 | base gpu-cpu-download | 0.305 | 0.352 | 0.787 | 2.851 |
| Medium | h3 | head cpu-only | 0.120 | 0.036 | 0.043 | 0.084 |
| Medium | h3 | head cpu-prepared | 0.036 | 0.036 | 0.079 | 0.134 |
| Medium | h3 | head gpu-cpu | 0.527 | 0.366 | 1.743 | 4.114 |
| Medium | h3 | head gpu-only | 1.187 | 0.079 | 0.113 | 0.220 |
| Medium | h3 | head gpu-cpu-download | 0.347 | 0.314 | 0.416 | 0.802 |
| Medium | h3 | Trueform run 1 | 0.885 | 0.040 | 0.086 | 0.114 |
| Medium | h3 | Trueform run 2 | 0.741 | 0.041 | 0.105 | 0.179 |
| Medium | h5 | base cpu-only | 0.102 | 0.036 | 0.046 | 0.078 |
| Medium | h5 | base cpu-prepared | 0.036 | 0.036 | 0.042 | 0.053 |
| Medium | h5 | base gpu-cpu | 0.277 | 0.248 | 0.531 | 0.742 |
| Medium | h5 | base gpu-only | 1.029 | 0.077 | 0.107 | 0.251 |
| Medium | h5 | base gpu-cpu-download | 0.373 | 0.298 | 0.362 | 0.461 |
| Medium | h5 | head cpu-only | 0.100 | 0.036 | 0.057 | 0.084 |
| Medium | h5 | head cpu-prepared | 0.036 | 0.033 | 0.036 | 0.040 |
| Medium | h5 | head gpu-cpu | 0.330 | 0.251 | 0.606 | 1.101 |
| Medium | h5 | head gpu-only | 0.934 | 0.077 | 0.101 | 0.120 |
| Medium | h5 | head gpu-cpu-download | 0.308 | 0.318 | 0.547 | 0.954 |
| Medium | h5 | Trueform run 1 | 0.875 | 0.043 | 0.078 | 0.191 |
| Medium | h5 | Trueform run 2 | 0.556 | 0.035 | 0.059 | 0.089 |
| Huge | h1 | base cpu-only | 0.871 | 0.433 | 0.817 | 0.988 |
| Huge | h1 | base cpu-prepared | 1.305 | 0.421 | 1.147 | 1.557 |
| Huge | h1 | base gpu-cpu | 0.877 | 0.442 | 0.660 | 0.914 |
| Huge | h1 | base gpu-only | 1.224 | 0.104 | 0.127 | 0.171 |
| Huge | h1 | base gpu-cpu-download | 2.595 | 2.590 | 2.742 | 2.826 |
| Huge | h1 | head cpu-only | 1.617 | 0.313 | 0.433 | 0.535 |
| Huge | h1 | head cpu-prepared | 0.340 | 0.315 | 0.374 | 0.440 |
| Huge | h1 | head gpu-cpu | 0.940 | 0.336 | 0.512 | 0.610 |
| Huge | h1 | head gpu-only | 1.809 | 0.104 | 0.113 | 0.121 |
| Huge | h1 | head gpu-cpu-download | 2.674 | 2.674 | 3.007 | 3.293 |
| Huge | h1 | Trueform run 1 | 2.194 | 0.381 | 0.738 | 2.011 |
| Huge | h1 | Trueform run 2 | 1.924 | 0.458 | 0.704 | 1.542 |
| Huge | h3 | base cpu-only | 0.966 | 0.471 | 1.226 | 2.297 |
| Huge | h3 | base cpu-prepared | 0.496 | 0.510 | 1.463 | 5.666 |
| Huge | h3 | base gpu-cpu | 1.144 | 0.665 | 1.991 | 3.858 |
| Huge | h3 | base gpu-only | 1.310 | 0.115 | 0.171 | 0.221 |
| Huge | h3 | base gpu-cpu-download | 2.778 | 2.689 | 5.883 | 9.385 |
| Huge | h3 | head cpu-only | 1.314 | 0.351 | 0.514 | 0.855 |
| Huge | h3 | head cpu-prepared | 0.278 | 0.321 | 0.535 | 0.568 |
| Huge | h3 | head gpu-cpu | 1.120 | 0.388 | 0.545 | 0.656 |
| Huge | h3 | head gpu-only | 1.230 | 0.102 | 0.136 | 0.189 |
| Huge | h3 | head gpu-cpu-download | 2.730 | 2.651 | 3.002 | 3.271 |
| Huge | h3 | Trueform run 1 | 1.851 | 0.489 | 0.650 | 0.763 |
| Huge | h3 | Trueform run 2 | 1.711 | 0.385 | 0.602 | 1.982 |
| Huge | h5 | base cpu-only | 1.024 | 0.301 | 0.564 | 0.787 |
| Huge | h5 | base cpu-prepared | 0.365 | 0.303 | 0.425 | 0.606 |
| Huge | h5 | base gpu-cpu | 1.014 | 0.414 | 0.648 | 0.839 |
| Huge | h5 | base gpu-only | 1.252 | 0.106 | 0.155 | 0.300 |
| Huge | h5 | base gpu-cpu-download | 2.507 | 2.612 | 3.921 | 5.586 |
| Huge | h5 | head cpu-only | 1.637 | 0.257 | 0.324 | 0.431 |
| Huge | h5 | head cpu-prepared | 0.282 | 0.244 | 0.310 | 0.389 |
| Huge | h5 | head gpu-cpu | 0.855 | 0.323 | 0.563 | 1.286 |
| Huge | h5 | head gpu-only | 1.157 | 0.099 | 0.118 | 0.140 |
| Huge | h5 | head gpu-cpu-download | 2.645 | 2.610 | 2.821 | 3.313 |
| Huge | h5 | Trueform run 1 | 1.549 | 0.327 | 0.416 | 1.538 |
| Huge | h5 | Trueform run 2 | 2.159 | 0.358 | 1.548 | 2.829 |
| Giant | h1 | base cpu-only | 2.472 | 1.730 | 2.191 | 2.482 |
| Giant | h1 | base cpu-prepared | 2.267 | 1.566 | 1.803 | 2.051 |
| Giant | h1 | base gpu-cpu | 3.184 | 1.740 | 2.018 | 2.197 |
| Giant | h1 | base gpu-only | 16.54 | 0.225 | 0.257 | 0.392 |
| Giant | h1 | base gpu-cpu-download | 12.39 | 12.66 | 13.08 | 13.99 |
| Giant | h1 | head cpu-only | 2.216 | 1.573 | 1.927 | 2.324 |
| Giant | h1 | head cpu-prepared | 1.874 | 1.624 | 2.735 | 2.848 |
| Giant | h1 | head gpu-cpu | 4.358 | 1.688 | 2.319 | 3.297 |
| Giant | h1 | head gpu-only | 45.64 | 0.228 | 0.288 | 0.433 |
| Giant | h1 | head gpu-cpu-download | 12.54 | 12.60 | 13.13 | 13.19 |
| Giant | h1 | Trueform run 1 | 5.245 | 2.968 | 4.566 | 5.421 |
| Giant | h1 | Trueform run 2 | 4.201 | 2.732 | 5.414 | 5.815 |
| Giant | h3 | base cpu-only | 3.493 | 1.848 | 6.482 | 7.167 |
| Giant | h3 | base cpu-prepared | 2.123 | 1.688 | 2.130 | 2.431 |
| Giant | h3 | base gpu-cpu | 3.141 | 2.216 | 3.370 | 4.250 |
| Giant | h3 | base gpu-only | 15.26 | 0.226 | 0.261 | 0.268 |
| Giant | h3 | base gpu-cpu-download | 13.07 | 12.71 | 14.99 | 17.70 |
| Giant | h3 | head cpu-only | 2.366 | 1.953 | 3.526 | 4.178 |
| Giant | h3 | head cpu-prepared | 2.094 | 1.762 | 2.691 | 3.462 |
| Giant | h3 | head gpu-cpu | 3.322 | 1.956 | 2.812 | 3.841 |
| Giant | h3 | head gpu-only | 22.67 | 0.229 | 0.267 | 0.341 |
| Giant | h3 | head gpu-cpu-download | 12.67 | 13.20 | 16.43 | 18.36 |
| Giant | h3 | Trueform run 1 | 9.536 | 2.791 | 5.072 | 7.330 |
| Giant | h3 | Trueform run 2 | 7.298 | 3.238 | 6.008 | 12.94 |
| Giant | h5 | base cpu-only | 2.192 | 1.549 | 2.131 | 2.480 |
| Giant | h5 | base cpu-prepared | 2.288 | 1.528 | 1.892 | 3.935 |
| Giant | h5 | base gpu-cpu | 2.942 | 1.974 | 3.079 | 3.427 |
| Giant | h5 | base gpu-only | 14.93 | 0.219 | 0.257 | 0.315 |
| Giant | h5 | base gpu-cpu-download | 12.58 | 12.46 | 12.98 | 13.00 |
| Giant | h5 | head cpu-only | 2.368 | 1.632 | 2.234 | 2.476 |
| Giant | h5 | head cpu-prepared | 2.353 | 1.614 | 2.144 | 2.655 |
| Giant | h5 | head gpu-cpu | 3.314 | 1.615 | 1.916 | 2.327 |
| Giant | h5 | head gpu-only | 17.26 | 0.220 | 0.244 | 0.265 |
| Giant | h5 | head gpu-cpu-download | 12.28 | 12.60 | 14.07 | 16.94 |
| Giant | h5 | Trueform run 1 | 4.099 | 2.444 | 3.657 | 3.933 |
| Giant | h5 | Trueform run 2 | 6.137 | 2.514 | 3.419 | 4.105 |

### Similarity registration: hold by hold (medians, ms)

Crater lane medians are the mean of the screen's round medians; MeshLib (`ml-icp-plane`) is the faster of its two runs in the same hold (before and after Crater). Ratio = MeshLib / Crater (above 1: Crater faster).

| Size | Hold | base gpu-cpu | head gpu-cpu | head gpu-only | head cpu-only | MeshLib | MeshLib / head gpu-cpu | MeshLib / base gpu-cpu | head iterations |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Small | h2 | 2.318 | 2.221 | 2.207 | 24.74 | 2.185 | 0.98x | 0.94x | 50 MaximumIterations |
| Small | h4 | 2.308 | 2.208 | 2.193 | 22.94 | — | — | — | 50 MaximumIterations |
| Small | h6 | 2.293 | 2.209 | 2.190 | 20.50 | — | — | — | 50 MaximumIterations |
| Small | h7 | 2.320 | 2.227 | 2.216 | 24.83 | 1.485 | 0.67x | 0.64x | 50 MaximumIterations |
| Small | h8 | 2.324 | 2.230 | 2.212 | 25.28 | 1.676 | 0.75x | 0.72x | 50 MaximumIterations |
| Small | h9 | 2.307 | 2.209 | 2.187 | 23.65 | 1.477 | 0.67x | 0.64x | 50 MaximumIterations |
| Medium | h2 | 5.353 | 4.979 | 4.947 | 161.3 | 12.18 | 2.45x | 2.28x | 50 MaximumIterations |
| Medium | h4 | 5.347 | 4.921 | 4.903 | 57.99 | — | — | — | 50 MaximumIterations |
| Medium | h6 | 5.312 | 4.920 | 4.908 | 59.70 | — | — | — | 50 MaximumIterations |
| Medium | h7 | 5.895 | 5.336 | 8.002 | 70.69 | 9.140 | 1.71x | 1.55x | 50 MaximumIterations |
| Medium | h8 | 5.358 | 4.973 | 4.952 | 389.2 | 14.02 | 2.82x | 2.62x | 50 MaximumIterations |
| Medium | h9 | 5.349 | 4.951 | 4.929 | 71.39 | 10.28 | 2.08x | 1.92x | 50 MaximumIterations |
| Huge | h2 | 7.168 | 4.772 | 4.769 | 123.2 | 14.71 | 3.08x | 2.05x | 50 MaximumIterations |
| Huge | h4 | 7.127 | 4.741 | 4.720 | 78.68 | — | — | — | 50 MaximumIterations |
| Huge | h6 | 7.122 | 4.746 | 4.736 | 80.46 | — | — | — | 50 MaximumIterations |
| Huge | h7 | 7.127 | 4.781 | 4.743 | 99.71 | 9.949 | 2.08x | 1.40x | 50 MaximumIterations |
| Huge | h8 | 7.188 | 4.786 | 4.752 | 119.7 | 13.75 | 2.87x | 1.91x | 50 MaximumIterations |
| Huge | h9 | 7.154 | 4.748 | 4.725 | 78.93 | 8.577 | 1.81x | 1.20x | 50 MaximumIterations |
| Giant | h2 | 8.753 | 5.864 | 5.857 | 222.1 | 21.79 | 3.72x | 2.49x | 50 MaximumIterations |
| Giant | h4 | 8.700 | 5.823 | 5.804 | 175.9 | — | — | — | 50 MaximumIterations |
| Giant | h6 | 8.700 | 5.838 | 5.805 | 158.9 | — | — | — | 50 MaximumIterations |
| Giant | h7 | 8.703 | 5.833 | 5.801 | 193.6 | 19.52 | 3.35x | 2.24x | 50 MaximumIterations |
| Giant | h8 | 8.775 | 5.848 | 5.833 | 353.1 | 22.17 | 3.79x | 2.53x | 50 MaximumIterations |
| Giant | h9 | 8.707 | 5.843 | 5.809 | 185.0 | 18.83 | 3.22x | 2.16x | 50 MaximumIterations |

### Similarity registration: one-hit, median, p95, p99 per hold (ms)

| Size | Hold | Lane | One-hit | Median | p95 | p99 |
|---|---|---|---:|---:|---:|---:|
| Small | h2 | base cpu-only | 25.43 | 24.37 | 27.10 | 29.76 |
| Small | h2 | base gpu-cpu | 9.049 | 2.318 | 2.474 | 4.671 |
| Small | h2 | base gpu-only | 2.290 | 2.294 | 2.331 | 2.471 |
| Small | h2 | head cpu-only | 25.09 | 24.74 | 29.03 | 31.36 |
| Small | h2 | head gpu-cpu | 8.567 | 2.221 | 3.226 | 8.116 |
| Small | h2 | head gpu-only | 2.195 | 2.207 | 2.752 | 4.690 |
| Small | h2 | MeshLib ml-icp-plane run 1 | 3.750 | 2.264 | 4.621 | 6.221 |
| Small | h2 | MeshLib ml-icp-plane run 2 | 5.591 | 2.185 | 5.263 | 9.542 |
| Small | h4 | base cpu-only | 22.61 | 23.30 | 26.40 | 28.61 |
| Small | h4 | base gpu-cpu | 8.841 | 2.308 | 2.492 | 2.618 |
| Small | h4 | base gpu-only | 2.298 | 2.286 | 2.324 | 3.538 |
| Small | h4 | head cpu-only | 21.52 | 22.94 | 25.59 | 27.53 |
| Small | h4 | head gpu-cpu | 11.02 | 2.208 | 2.372 | 2.422 |
| Small | h4 | head gpu-only | 2.204 | 2.193 | 2.221 | 3.900 |
| Small | h6 | base cpu-only | 23.59 | 19.50 | 24.20 | 25.56 |
| Small | h6 | base gpu-cpu | 8.968 | 2.293 | 2.328 | 3.225 |
| Small | h6 | base gpu-only | 2.265 | 2.288 | 2.467 | 3.163 |
| Small | h6 | head cpu-only | 23.79 | 20.50 | 24.50 | 26.33 |
| Small | h6 | head gpu-cpu | 3.277 | 2.209 | 2.307 | 4.471 |
| Small | h6 | head gpu-only | 2.191 | 2.190 | 2.294 | 3.031 |
| Small | h7 | base cpu-only | 17.30 | 22.99 | 28.44 | 34.07 |
| Small | h7 | base gpu-cpu | 5.592 | 2.320 | 2.495 | 4.024 |
| Small | h7 | base gpu-only | 2.287 | 2.307 | 5.949 | 14.45 |
| Small | h7 | head cpu-only | 24.10 | 24.83 | 31.87 | 38.45 |
| Small | h7 | head gpu-cpu | 8.485 | 2.227 | 2.666 | 5.398 |
| Small | h7 | head gpu-only | 2.225 | 2.216 | 2.599 | 6.245 |
| Small | h7 | MeshLib ml-icp-plane run 1 | 3.986 | 1.485 | 3.269 | 4.861 |
| Small | h7 | MeshLib ml-icp-plane run 2 | 4.829 | 2.351 | 12.19 | 53.25 |
| Small | h8 | base cpu-only | 31.75 | 25.85 | 34.77 | 40.57 |
| Small | h8 | base gpu-cpu | 3.538 | 2.324 | 5.068 | 9.173 |
| Small | h8 | base gpu-only | 2.288 | 2.297 | 2.573 | 4.459 |
| Small | h8 | head cpu-only | 33.41 | 25.28 | 29.88 | 35.94 |
| Small | h8 | head gpu-cpu | 8.932 | 2.230 | 2.850 | 7.170 |
| Small | h8 | head gpu-only | 2.481 | 2.212 | 3.289 | 7.750 |
| Small | h8 | MeshLib ml-icp-plane run 1 | 6.615 | 2.041 | 10.07 | 26.05 |
| Small | h8 | MeshLib ml-icp-plane run 2 | 3.890 | 1.676 | 3.185 | 4.613 |
| Small | h9 | base cpu-only | 23.46 | 23.69 | 25.64 | 26.98 |
| Small | h9 | base gpu-cpu | 9.139 | 2.307 | 2.359 | 2.461 |
| Small | h9 | base gpu-only | 2.308 | 2.291 | 2.342 | 2.927 |
| Small | h9 | head cpu-only | 23.01 | 23.65 | 26.09 | 28.00 |
| Small | h9 | head gpu-cpu | 8.882 | 2.209 | 2.357 | 2.866 |
| Small | h9 | head gpu-only | 2.184 | 2.187 | 2.217 | 3.049 |
| Small | h9 | MeshLib ml-icp-plane run 1 | 2.446 | 1.685 | 3.226 | 4.976 |
| Small | h9 | MeshLib ml-icp-plane run 2 | 2.246 | 1.477 | 2.640 | 3.234 |
| Medium | h2 | base cpu-only | 93.24 | 88.04 | 141.5 | 173.5 |
| Medium | h2 | base gpu-cpu | 19.01 | 5.353 | 5.754 | 5.781 |
| Medium | h2 | base gpu-only | 5.373 | 5.337 | 5.455 | 6.219 |
| Medium | h2 | head cpu-only | 83.16 | 161.3 | 941.0 | 1850.0 |
| Medium | h2 | head gpu-cpu | 17.99 | 4.979 | 5.120 | 5.972 |
| Medium | h2 | head gpu-only | 4.946 | 4.947 | 5.044 | 5.881 |
| Medium | h2 | MeshLib ml-icp-plane run 1 | 17.54 | 15.37 | 25.20 | 32.82 |
| Medium | h2 | MeshLib ml-icp-plane run 2 | 12.32 | 12.18 | 18.23 | 21.50 |
| Medium | h4 | base cpu-only | 71.84 | 67.36 | 113.1 | 129.0 |
| Medium | h4 | base gpu-cpu | 19.08 | 5.347 | 5.774 | 5.792 |
| Medium | h4 | base gpu-only | 5.337 | 5.323 | 5.375 | 6.268 |
| Medium | h4 | head cpu-only | 64.54 | 57.99 | 70.28 | 78.62 |
| Medium | h4 | head gpu-cpu | 17.69 | 4.921 | 5.172 | 5.347 |
| Medium | h4 | head gpu-only | 4.918 | 4.903 | 4.928 | 4.976 |
| Medium | h6 | base cpu-only | 56.52 | 54.93 | 64.08 | 75.00 |
| Medium | h6 | base gpu-cpu | 19.33 | 5.312 | 5.367 | 6.117 |
| Medium | h6 | base gpu-only | 5.320 | 5.302 | 5.352 | 6.246 |
| Medium | h6 | head cpu-only | 61.40 | 59.70 | 70.98 | 78.77 |
| Medium | h6 | head gpu-cpu | 18.07 | 4.920 | 4.968 | 5.028 |
| Medium | h6 | head gpu-only | 4.899 | 4.908 | 4.926 | 4.967 |
| Medium | h7 | base cpu-only | 723.3 | 116.4 | 1050.5 | 1574.4 |
| Medium | h7 | base gpu-cpu | 19.12 | 5.895 | 14.55 | 19.39 |
| Medium | h7 | base gpu-only | 6.059 | 6.952 | 20.23 | 29.05 |
| Medium | h7 | head cpu-only | 87.76 | 70.69 | 111.1 | 149.3 |
| Medium | h7 | head gpu-cpu | 12.96 | 5.336 | 15.67 | 20.45 |
| Medium | h7 | head gpu-only | 8.365 | 8.002 | 12.51 | 14.33 |
| Medium | h7 | MeshLib ml-icp-plane run 1 | 132.8 | 24.95 | 45.29 | 59.07 |
| Medium | h7 | MeshLib ml-icp-plane run 2 | 8.001 | 9.140 | 12.26 | 13.47 |
| Medium | h8 | base cpu-only | 187.4 | 141.3 | 496.1 | 655.0 |
| Medium | h8 | base gpu-cpu | 19.18 | 5.358 | 5.521 | 6.267 |
| Medium | h8 | base gpu-only | 5.340 | 5.342 | 5.960 | 9.763 |
| Medium | h8 | head cpu-only | 196.5 | 389.2 | 996.4 | 1173.6 |
| Medium | h8 | head gpu-cpu | 18.15 | 4.973 | 6.341 | 11.98 |
| Medium | h8 | head gpu-only | 4.960 | 4.952 | 6.222 | 8.535 |
| Medium | h8 | MeshLib ml-icp-plane run 1 | 20.08 | 14.39 | 34.83 | 49.91 |
| Medium | h8 | MeshLib ml-icp-plane run 2 | 12.36 | 14.02 | 25.05 | 39.71 |
| Medium | h9 | base cpu-only | 116.0 | 71.99 | 110.3 | 147.7 |
| Medium | h9 | base gpu-cpu | 18.91 | 5.349 | 5.472 | 5.781 |
| Medium | h9 | base gpu-only | 5.412 | 5.334 | 5.406 | 5.708 |
| Medium | h9 | head cpu-only | 101.4 | 71.39 | 103.9 | 145.4 |
| Medium | h9 | head gpu-cpu | 17.95 | 4.951 | 5.052 | 5.109 |
| Medium | h9 | head gpu-only | 4.926 | 4.929 | 4.982 | 5.024 |
| Medium | h9 | MeshLib ml-icp-plane run 1 | 10.97 | 11.46 | 14.49 | 15.99 |
| Medium | h9 | MeshLib ml-icp-plane run 2 | 10.06 | 10.28 | 14.23 | 17.22 |
| Huge | h2 | base cpu-only | 163.6 | 124.3 | 263.2 | 287.4 |
| Huge | h2 | base gpu-cpu | 22.06 | 7.168 | 8.339 | 8.833 |
| Huge | h2 | base gpu-only | 7.179 | 7.145 | 7.309 | 8.442 |
| Huge | h2 | head cpu-only | 97.69 | 123.2 | 445.2 | 2557.5 |
| Huge | h2 | head gpu-cpu | 6.063 | 4.772 | 4.918 | 6.381 |
| Huge | h2 | head gpu-only | 4.803 | 4.769 | 11.96 | 18.54 |
| Huge | h2 | MeshLib ml-icp-plane run 1 | 12.79 | 14.71 | 25.51 | 31.57 |
| Huge | h2 | MeshLib ml-icp-plane run 2 | 16.78 | 16.70 | 26.31 | 43.05 |
| Huge | h4 | base cpu-only | 77.12 | 78.05 | 91.81 | 103.1 |
| Huge | h4 | base gpu-cpu | 21.42 | 7.127 | 7.182 | 7.387 |
| Huge | h4 | base gpu-only | 7.132 | 7.110 | 7.149 | 7.868 |
| Huge | h4 | head cpu-only | 71.72 | 78.68 | 91.99 | 99.65 |
| Huge | h4 | head gpu-cpu | 17.51 | 4.741 | 4.783 | 5.726 |
| Huge | h4 | head gpu-only | 4.726 | 4.720 | 4.758 | 5.195 |
| Huge | h6 | base cpu-only | 75.23 | 78.45 | 95.12 | 99.55 |
| Huge | h6 | base gpu-cpu | 21.68 | 7.122 | 7.217 | 7.463 |
| Huge | h6 | base gpu-only | 7.103 | 7.111 | 7.151 | 8.301 |
| Huge | h6 | head cpu-only | 91.09 | 80.46 | 92.99 | 100.3 |
| Huge | h6 | head gpu-cpu | 17.67 | 4.746 | 5.107 | 5.125 |
| Huge | h6 | head gpu-only | 4.751 | 4.736 | 4.823 | 6.650 |
| Huge | h7 | base cpu-only | 87.08 | 92.08 | 118.2 | 130.9 |
| Huge | h7 | base gpu-cpu | 22.19 | 7.127 | 7.204 | 7.737 |
| Huge | h7 | base gpu-only | 7.097 | 7.099 | 7.149 | 7.328 |
| Huge | h7 | head cpu-only | 94.48 | 99.71 | 169.9 | 347.2 |
| Huge | h7 | head gpu-cpu | 17.71 | 4.781 | 5.118 | 5.143 |
| Huge | h7 | head gpu-only | 4.755 | 4.743 | 4.781 | 4.854 |
| Huge | h7 | MeshLib ml-icp-plane run 1 | 11.97 | 9.949 | 17.18 | 21.00 |
| Huge | h7 | MeshLib ml-icp-plane run 2 | 12.70 | 16.38 | 26.66 | 30.62 |
| Huge | h8 | base cpu-only | 221.8 | 154.0 | 377.7 | 610.9 |
| Huge | h8 | base gpu-cpu | 23.43 | 7.188 | 7.679 | 9.558 |
| Huge | h8 | base gpu-only | 7.168 | 7.159 | 8.472 | 10.08 |
| Huge | h8 | head cpu-only | 124.5 | 119.7 | 210.3 | 356.3 |
| Huge | h8 | head gpu-cpu | 17.72 | 4.786 | 4.829 | 7.160 |
| Huge | h8 | head gpu-only | 4.880 | 4.752 | 4.824 | 4.881 |
| Huge | h8 | MeshLib ml-icp-plane run 1 | 14.34 | 13.75 | 29.20 | 38.22 |
| Huge | h8 | MeshLib ml-icp-plane run 2 | 14.92 | 14.78 | 21.62 | 38.32 |
| Huge | h9 | base cpu-only | 88.56 | 89.59 | 124.5 | 185.0 |
| Huge | h9 | base gpu-cpu | 21.95 | 7.154 | 7.269 | 8.004 |
| Huge | h9 | base gpu-only | 7.133 | 7.137 | 7.579 | 7.937 |
| Huge | h9 | head cpu-only | 85.05 | 78.93 | 96.04 | 105.5 |
| Huge | h9 | head gpu-cpu | 17.44 | 4.748 | 4.810 | 6.282 |
| Huge | h9 | head gpu-only | 4.726 | 4.725 | 4.749 | 6.323 |
| Huge | h9 | MeshLib ml-icp-plane run 1 | 12.11 | 11.69 | 16.74 | 18.84 |
| Huge | h9 | MeshLib ml-icp-plane run 2 | 9.111 | 8.577 | 11.32 | 13.03 |
| Giant | h2 | base cpu-only | 233.8 | 209.7 | 276.1 | 292.8 |
| Giant | h2 | base gpu-cpu | 40.45 | 8.753 | 8.795 | 8.848 |
| Giant | h2 | base gpu-only | 8.729 | 8.731 | 8.813 | 9.985 |
| Giant | h2 | head cpu-only | 208.1 | 222.1 | 304.1 | 399.9 |
| Giant | h2 | head gpu-cpu | 34.16 | 5.864 | 6.288 | 6.321 |
| Giant | h2 | head gpu-only | 5.837 | 5.857 | 5.919 | 6.708 |
| Giant | h2 | MeshLib ml-icp-plane run 1 | 19.85 | 26.69 | 38.34 | 52.74 |
| Giant | h2 | MeshLib ml-icp-plane run 2 | 21.31 | 21.79 | 28.68 | 32.96 |
| Giant | h4 | base cpu-only | 163.9 | 173.1 | 197.1 | 202.9 |
| Giant | h4 | base gpu-cpu | 39.16 | 8.700 | 8.781 | 8.818 |
| Giant | h4 | base gpu-only | 8.804 | 8.680 | 8.708 | 9.812 |
| Giant | h4 | head cpu-only | 182.7 | 175.9 | 211.2 | 213.1 |
| Giant | h4 | head gpu-cpu | 32.44 | 5.823 | 5.865 | 6.769 |
| Giant | h4 | head gpu-only | 5.802 | 5.804 | 5.831 | 5.866 |
| Giant | h6 | base cpu-only | 172.9 | 169.0 | 257.3 | 261.7 |
| Giant | h6 | base gpu-cpu | 10.41 | 8.700 | 8.772 | 9.785 |
| Giant | h6 | base gpu-only | 8.717 | 8.673 | 8.700 | 14.26 |
| Giant | h6 | head cpu-only | 189.1 | 158.9 | 187.2 | 189.1 |
| Giant | h6 | head gpu-cpu | 33.13 | 5.838 | 5.938 | 6.036 |
| Giant | h6 | head gpu-only | 5.829 | 5.805 | 5.843 | 6.615 |
| Giant | h7 | base cpu-only | 255.5 | 201.6 | 272.6 | 423.2 |
| Giant | h7 | base gpu-cpu | 39.33 | 8.703 | 9.332 | 9.348 |
| Giant | h7 | base gpu-only | 8.712 | 8.712 | 8.805 | 10.78 |
| Giant | h7 | head cpu-only | 175.1 | 193.6 | 227.3 | 237.2 |
| Giant | h7 | head gpu-cpu | 33.32 | 5.833 | 5.975 | 7.433 |
| Giant | h7 | head gpu-only | 5.812 | 5.801 | 5.839 | 5.849 |
| Giant | h7 | MeshLib ml-icp-plane run 1 | 24.68 | 24.16 | 34.16 | 36.04 |
| Giant | h7 | MeshLib ml-icp-plane run 2 | 16.95 | 19.52 | 26.24 | 28.57 |
| Giant | h8 | base cpu-only | 390.8 | 267.0 | 535.7 | 629.8 |
| Giant | h8 | base gpu-cpu | 10.50 | 8.775 | 9.600 | 10.21 |
| Giant | h8 | base gpu-only | 9.014 | 8.726 | 9.822 | 10.97 |
| Giant | h8 | head cpu-only | 395.2 | 353.1 | 680.6 | 864.8 |
| Giant | h8 | head gpu-cpu | 34.13 | 5.848 | 6.387 | 10.06 |
| Giant | h8 | head gpu-only | 5.856 | 5.833 | 6.191 | 7.672 |
| Giant | h8 | MeshLib ml-icp-plane run 1 | 21.07 | 22.17 | 31.97 | 42.06 |
| Giant | h8 | MeshLib ml-icp-plane run 2 | 26.49 | 28.33 | 46.54 | 52.16 |
| Giant | h9 | base cpu-only | 186.2 | 180.1 | 230.9 | 239.7 |
| Giant | h9 | base gpu-cpu | 39.56 | 8.707 | 8.750 | 8.761 |
| Giant | h9 | base gpu-only | 8.664 | 8.689 | 8.739 | 8.810 |
| Giant | h9 | head cpu-only | 189.5 | 185.0 | 236.6 | 254.3 |
| Giant | h9 | head gpu-cpu | 36.16 | 5.843 | 6.054 | 6.681 |
| Giant | h9 | head gpu-only | 5.943 | 5.809 | 5.840 | 5.842 |
| Giant | h9 | MeshLib ml-icp-plane run 1 | 14.58 | 19.83 | 27.85 | 40.34 |
| Giant | h9 | MeshLib ml-icp-plane run 2 | 14.17 | 18.83 | 23.27 | 28.92 |


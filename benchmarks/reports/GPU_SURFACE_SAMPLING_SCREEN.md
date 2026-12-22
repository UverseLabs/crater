# GPU surface sampling vs CPU (2026-11-07)

`GpuSurfaceSamplingKernel::prepare(PreparedSurfaceSampler)` uploads the
exactly prepared CPU area distribution once; `sample_resident` replays
`PreparedSurfaceSampler::sample` one thread per sample
(`gpu_surface_sampling.wgsl`) with software binary64 (round-to-nearest-even
add/mul/div/sqrt, exact f32 conversions), so samples are **bitwise equal**
to the CPU for both patterns, every attribute channel, provenance and the
error contract (including `used_parallel_execution`, which reports what the
CPU would for the same options). Output stays resident (positions, geometric
normals, provenance, attributes, selection; chunked to the binding limit).
Minimum-distance requests are rejected (`Unsupported`, sequential greedy on
CPU).

**GPU->CPU emit.** `download` / `download_group` read each sample's 20-byte
selection (record, radial and third coordinate as f64) through a pipelined
readback ring and rebuild the CPU structs with the CPU's own f64
interpolation. New in this round:

- the rebuild of each 131k-sample readback slice runs on the rayon pool
  straight into its range of the output while the main thread waits for the
  next slices (it used to run between the waits);
- for meshes without interpolated attributes the readback also carries the
  GPU's positions (bitwise equal, already resident), so the host rebuild
  does one record lookup per sample instead of the record plus three random
  vertex fetches (12 more bytes per sample over PCIe; the gathers dominated);
- `download_into` / `download_group_into` emit into existing host
  `SurfaceSampleSet`s and reuse their storage, so a stream of same-size
  downloads writes into memory that is already mapped (the `gpu-cpu-reuse`
  lane); `download` keeps allocating fresh sets;
- `download_compact_into` / `download_group_compact_into` (additive API)
  emit flat host arrays (`GpuSampleArrays`: `positions: Vec<[f32; 3]>`,
  `triangles: Vec<u32>`, `barycentric: Vec<[f64; 3]>`, reused call after
  call). They copy the resident position and provenance channels as they
  are (40 B per sample) and only de-interleave them on the host: no
  per-sample struct and no record or vertex lookups. The values are
  bitwise the CPU's `position` and `provenance`; `vertices`,
  `geometric_normal` and `material` follow from the triangle row.
  Interpolated attributes are not included (the `gpu-cpu-compact` lane).

Review fixes: corrupt record indices return an error instead of panicking;
a download that ends in an error or a dropped future no longer leaves ring
or completion buffers mapped for the next call.

**Tests.** `tests/gpu_surface_sampling.rs` (adapter and
`CRATER_GPU_LIMITS=webgpu-default`; Auto execution, plus Auto /
Sequential / Parallel at 10 and 5,000 samples for both download paths and
uploaded samples), `tests/gpu_surface_sampling_ops.rs` (every soft-binary64
helper on 65,536 edge-heavy inputs per backend, compared bit for bit with the
host on Vulkan and D3D12), `tests/gpu_surface_sampling_dx12.rs`.

**Competitor:** none. No equivalent mesh-area sampler exists in Trueform,
MeshLib or Manifold (see SURFACE_SAMPLING_BENCHMARK_PROTOCOL.md), so only
CPU multipliers are reported.

**Lanes** (`sampling-gpu-screen SCALE COPIES SAMPLES tris`, one sample per
triangle, seed 0, stratified, COPIES independently prepared samplers):
`cpu-only` = `PreparedSurfaceSampler::sample` (Auto, 16 threads) per member;
`gpu-only` = one GPU submission for every member, clock stops at the fence,
samples resident; `gpu-cpu` = the same then `download_group` into fresh host
`SurfaceSampleSet`s inside the clock, back to back; `gpu-cpu-reuse` = the
same through `download_group_into`, reusing the previous call's host sets.
Output disposal is inside the clock (the CPU and fresh GPU->CPU lanes free
~380 MB per Giant member per call). One-hit = max first call of both lane
orders; GPU lanes = worse round, CPU = better round; sustained = mean
per-call time of the back-to-back calls. Raw JSON:
results/2026-11-07-windows-sampling.

## Prepared matrix (three lanes)

RTX 4090 on Vulkan, adapter limits. One sample per triangle per member.

| Case | Samples per member | cpu-only one-hit, med / p95 / p99 ms | gpu-only (resident) one-hit, med / p95 / p99 ms | gpu-cpu (fresh host sets) one-hit, med / p95 / p99 ms (sustained) | gpu-cpu-reuse (host sets reused) one-hit, med / p95 / p99 ms (sustained) |
|---|---|---|---|---|---|
| Small x1 | 960 | 0.106, 0.047 / 0.051 / 0.053 | 0.316, 0.162 / 0.170 / 0.197 | 1.328, 0.268 / 0.351 / 0.398 (0.274) | 0.572, 0.263 / 0.300 / 0.309 (0.261) |
| Medium x1 | 30,400 | 2.815, 1.410 / 1.905 / 2.121 | 0.279, 0.205 / 0.275 / 0.398 | 5.810, 1.950 / 2.444 / 6.609 (1.985) | 1.673, 1.439 / 7.110 / 9.826 (2.855) |
| Huge x1 | 523,264 | 25.1, 20.6 / 22.6 / 31.6 | 2.654, 0.707 / 0.729 / 1.173 | 15.6, 14.7 / 19.1 / 20.0 (15.4) | 13.2, 10.4 / 11.3 / 12.8 (10.6) |
| Giant x1 | 2,651,904 | 140.5, 139.6 / 195.1 / 195.1 | 21.3, 3.244 / 3.292 / 3.292 | 96.1, 69.4 / 83.7 / 83.7 (69.9) | 58.8, 46.5 / 47.7 / 47.7 (46.6) |
| Small x10 | 960 | 1.149, 0.671 / 1.088 / 1.258 | 1.134, 0.993 / 1.041 / 2.387 | 3.169, 1.691 / 2.071 / 4.034 (1.732) | 3.892, 1.451 / 1.746 / 1.989 (1.493) |
| Medium x10 | 30,400 | 10.5, 11.2 / 24.7 / 25.1 | 1.241, 1.030 / 1.056 / 1.063 | 10.4, 8.488 / 13.3 / 13.3 (9.685) | 6.648, 6.301 / 6.630 / 6.676 (6.202) |
| Huge x10 | 523,264 | 244.9, 219.8 / 241.7 / 241.7 | 33.4, 6.825 / 6.950 / 6.950 | 221.0, 124.9 / 144.8 / 144.8 (125.0) | 123.7, 88.3 / 93.3 / 93.3 (89.8) |
| Giant x10 | 2,651,904 | 2151.2, 1436.0 / 1550.5 / 1550.5 | 229.2, 31.8 / 31.8 / 31.8 | 1120.1, 653.4 / 663.2 / 663.2 (599.6) | 715.4, 457.0 / 465.4 / 465.4 (458.3) |

| Case | CPU / gpu-only (one-hit, med, p95, p99) | CPU / gpu-cpu | CPU / gpu-cpu-reuse |
|---|---|---|---|
| Small x1 | 0.3x, 0.3x, 0.3x, 0.3x | 0.1x, 0.2x, 0.1x, 0.1x | 0.2x, 0.2x, 0.2x, 0.2x |
| Medium x1 | 10.1x, 6.9x, 6.9x, 5.3x | 0.5x, 0.7x, 0.8x, 0.3x | 1.7x, 1.0x, 0.3x, 0.2x |
| Huge x1 | 9.4x, 29.1x, 31.0x, 26.9x | 1.6x, 1.4x, 1.2x, 1.6x | 1.9x, 2.0x, 2.0x, 2.5x |
| Giant x1 | 6.6x, 43.0x, 59.3x, 59.3x | 1.5x, 2.0x, 2.3x, 2.3x | 2.4x, 3.0x, 4.1x, 4.1x |
| Small x10 | 1.0x, 0.7x, 1.0x, 0.5x | 0.4x, 0.4x, 0.5x, 0.3x | 0.3x, 0.5x, 0.6x, 0.6x |
| Medium x10 | 8.5x, 10.8x, 23.4x, 23.6x | 1.0x, 1.3x, 1.9x, 1.9x | 1.6x, 1.8x, 3.7x, 3.8x |
| Huge x10 | 7.3x, 32.2x, 34.8x, 34.8x | 1.1x, 1.8x, 1.7x, 1.7x | 2.0x, 2.5x, 2.6x, 2.6x |
| Giant x10 | 9.4x, 45.2x, 48.8x, 48.8x | 1.9x, 2.2x, 2.3x, 2.3x | 3.0x, 3.1x, 3.3x, 3.3x |

Against the previous round's code (same machine, Giant x1 medians):
`gpu-cpu` went from 95-117 ms to 69 ms and `gpu-cpu-reuse` from 76-86 ms to
46.5 ms. `gpu-only` is unchanged (about 3.3 ms).

## Compact host arrays (`gpu-cpu-compact`)

Same binary and settings; each cell is one run in which `gpu-cpu-compact`
and `gpu-cpu-reuse` alternate in both orders (worse round shown for GPU
lanes, better round for the CPU). Raw JSON:
results/2026-11-07-windows-sampling-compact.

| Case | cpu-only one-hit, med / p95 / p99 ms | gpu-cpu-reuse one-hit, med / p95 / p99 ms (sustained) | gpu-cpu-compact one-hit, med / p95 / p99 ms (sustained) | CPU / compact (one-hit, med, p95, p99) | reuse / compact (med) | MB read back per call |
|---|---|---|---|---|---|---|
| Huge x1 | 19.9, 20.7 / 31.5 / 33.5 | 13.2, 11.1 / 14.4 / 14.5 (11.8) | 8.446, 7.979 / 8.054 / 8.730 (8.010) | 2.4x, 2.6x, 3.9x, 3.8x | 1.39x | 21 |
| Giant x1 | 166.3, 136.7 / 151.8 / 151.8 | 62.8, 49.3 / 52.0 / 52.0 (48.5) | 39.4, 38.2 / 40.9 / 40.9 (38.5) | 4.2x, 3.6x, 3.7x, 3.7x | 1.29x | 106 |
| Huge x10 | 238.3, 236.0 / 251.9 / 251.9 | 114.9, 93.9 / 98.4 / 98.4 (94.2) | 71.9, 72.2 / 85.6 / 85.6 (74.0) | 3.3x, 3.3x, 2.9x, 2.9x | 1.30x | 209 |
| Giant x10 | 1998.4, 1695.8 / 1707.1 / 1707.1 | 851.5, 460.5 / 466.5 / 466.5 (458.7) | 380.6, 361.1 / 363.9 / 363.9 (360.8) | 5.3x, 4.7x, 4.7x, 4.7x | 1.28x | 1061 |

The compact emit is 1.28-1.39x faster than the reusing struct emit in every
cell, with tighter tails (Giant x1 p99 40.9 vs 52.0 ms). Giant x1 reads
106 MB in 38.2 ms (about 2.8 GB/s), so it is now bound by the PCIe Gen1
link: 5x of the CPU (at most 27 ms) is below the transfer time of these
40 bytes per sample (about 32 ms at 3.3 GB/s). The closest cell is Giant
x10 at 4.7x.

## One-shot (`sample_surface`: CPU preparation + upload + GPU sample + emit)

`sampling-gpu-screen SCALE COPIES SAMPLES tris oneshot`. The Huge x1 and
Giant x1 rows were measured this round. The other rows are the previous
round's measurements (code before the overlapped rebuild and the position
readback), kept for coverage; their JSON was copied into
results/2026-10-21-windows-sampling.

| Case | Code | cpu one-shot one-hit, med / p95 / p99 ms | gpu one-shot (prepare + upload + sample + emit) one-hit, med / p95 / p99 ms | CPU / GPU (med) |
|---|---|---|---|---|
| Small x1 | wave 1 | 0.229, 0.112 / 0.116 / 0.147 | 1.255, 0.338 / 0.547 / 0.992 | 0.33x |
| Medium x1 | wave 1 | 6.338, 5.218 / 6.743 / 7.263 | 9.137, 9.489 / 22.4 / 57.8 | 0.55x |
| Huge x1 | this round | 115.0, 97.5 / 112.9 / 112.9 | 129.1, 127.2 / 137.2 / 137.2 | 0.77x |
| Giant x1 | this round | 657.3, 574.2 / 629.9 / 629.9 | 699.6, 675.4 / 697.8 / 697.8 | 0.85x |
| Small x10 | wave 1 | 2.022, 1.382 / 2.161 / 8.455 | 4.888, 4.746 / 6.276 / 8.270 | 0.29x |
| Medium x10 | wave 1 | 83.8, 58.0 / 70.1 / 70.1 | 121.2, 87.1 / 101.0 / 101.0 | 0.67x |
| Huge x10 | wave 1 | 1739.1, 1377.6 / 1638.3 / 1638.3 | 2052.5, 2012.9 / 2071.8 / 2071.8 | 0.68x |
| Giant x10 | wave 1 | 8015.3, 6506.2 / 8083.8 / 8083.8 | 8641.2, 8267.5 / 9416.7 / 9416.7 | 0.79x |

### Parallel preparation

`PreparedSurfaceSampler::new` now builds its area records in parallel
blocks, sorts them with `par_sort_unstable_by` and scans for duplicates in
parallel from 4,096 triangles (sequential below, and on wasm without
threads). The sort key is a strict total order (ties broken by the unique
source triangle), so the prepared sampler is identical; a unit test
compares both paths record by record, plus the alias tables, statistics
and rejection errors. This speeds up the CPU fallback and both one-shot
lanes. One-shot A/B, old and new binary alternating in one lock turn (two
runs each, medians of both lane orders); raw JSON:
results/2026-11-07-windows-sampling-prep.

| Case | Preparation ms, old -> new | cpu one-shot median ms, old -> new | gpu one-shot median ms, old -> new | CPU / GPU, new |
|---|---|---|---|---|
| Huge x1 | 73-75 -> 24-29 | 94.6-96.8 -> 44.3-45.4 | 114-122 -> 62.0-69.4 | 0.68x |
| Giant x1 | 416-423 -> 123-125 | 515-560 -> 246-301 | 614-632 -> 342-360 | 0.75x |

The table above this section was measured before this change.

## Where 5x is not reached, and why

The 5x verdict is judged on `gpu-cpu` (lane 2). `gpu-only` clears 5x from
Medium up (6.9-45x median) and fails only on Small.

- **gpu-cpu, Medium to Giant (1.3-2.2x; reuse 1.8-3.1x).** The CPU contract
  is a host `SurfaceSample` per sample (about 143 B at Giant, ~380 MB per
  member). The GPU sends 32 bytes per sample (selection plus positions), so
  Giant x1 moves 85 MB. On this host's PCIe Gen1 x16 link (about 3.3 GB/s
  measured) that alone takes about 26 ms. A 5x result at Giant x1 needs at most
  28 ms (139.6 / 5), so the link leaves almost no room for anything else.
  Two more costs sit on top of the transfer:
  - The host rebuild does one random record gather per sample. It overlaps
    the readback; at Giant x1 the reuse lane's 46.5 ms is roughly 26 ms of
    transfer plus 20 ms of rebuild and synchronization.
  - The fresh lane frees the previous ~380 MB set, about 18 ms per call. The
    `gpu-cpu-reuse` lane (`download_group_into`) already recycles the host
    sets across calls, which is the 69 -> 46.5 ms gap at Giant x1.

  The additive compact emit (`gpu-cpu-compact`, above) removes the struct
  build and the gathers: 3.6x at Giant x1 and 4.7x at Giant x10, bound by
  the link. A 32-byte exact encoding (record-free: triangle, radial and
  third coordinate with the corner order packed into spare f64 bits) would
  move about 85 MB at Giant x1, still about 26 ms, so even that would not
  clear 5x on this Gen1 link.
- **Small (960 samples), x1 and x10.** Bound by latency: a submission plus a
  fence plus a readback (about 0.16 ms resident, 0.27 ms emitted) is more
  than the CPU's 0.05 ms for 960 samples.
- **One-shot (0.77-0.85x this round).** Preparation runs on the CPU for
  both lanes and is most of the time. A phase profile of
  `PreparedSurfaceSampler::new` (sequential) at Giant x1: area records 66 ms,
  canonical-geometry sort 283 ms, duplicate scan 19 ms, alias table 38 ms,
  area sums 9 ms (about 430 ms; Huge x1: 14 / 50 / 4 / 8 / 2 ms). The area
  sums and alias table are only about 11%, so moving them to the GPU would
  leave the GPU one-shot (675 ms) slower than the CPU's (574 ms); the alias
  table must also match the CPU's exactly for bitwise samples. It was not
  moved. The sort, record build and duplicate scan now run in parallel
  (preparation 420 -> 124 ms at Giant x1, see above), which roughly halves
  both one-shot lanes but leaves the ratio below 1 (0.68-0.75x): the GPU
  lane also uploads the prepared distribution, so it cannot beat the CPU
  one-shot. Reuse the prepared sampler
  (`GpuSurfaceSamplingKernel::prepare`) to amortize it.
- **No competitor multiplier.** Trueform, MeshLib and Manifold have no
  equivalent sampler.

## Wave 15 (2026-11-16): positions-only emit, MeshLib measured

Full tables, method and contract differences:
[COMPETITOR_COVERAGE_W15_POINTS.md](COMPETITOR_COVERAGE_W15_POINTS.md)
(sections 3, 6 and 7). Corrected after review: the first version of this
section timed MeshLib with its default normals and called it positions only.

MeshLib 3.2.0.29 has a surface sampler, `meshToDensePointCloud`: the mesh
vertices plus samples on edges and inside triangles so that every surface
point is within a radius of a sample. It is a covering set chosen by a
radius, not an area-weighted distribution of a requested count. With
`VertNormalsMode::No` it returns positions; with its default `normals`
argument it also computes an area-weighted normal per point. It returns no
provenance. The radius is bisected to the same number of points as Crater's
request (2,651,904 at Giant).

`GpuResidentSurfaceSamples::download_positions_into` /
`download_group_positions_into` (new) emit the sample positions alone: 12
bytes per sample over the host link instead of 40 for the compact arrays.
Positions equal the CPU's bit for bit, in its order; the provenance stays
resident. Screen lane `gpu-cpu-positions`.

Same holds (h8), lanes interleaved in both orders, both MeshLib variants
before and after, one sample per triangle, medians, 47 to 53 % background
CPU load at Huge and Giant (the ratios are upper bounds):

| Case | cpu-only | gpu-cpu-reuse | gpu-cpu-compact | gpu-cpu-positions | gpu-only | MeshLib, no normals | MeshLib, default normals |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small x1 | 0.046 ms | 0.246 ms | 0.199 ms | 0.170 ms | 0.163 ms | 0.056 ms | 0.063 ms |
| Medium x1 | 1.35 ms | 0.974 ms | 0.747 ms | 0.330 ms | 0.188 ms | 0.378 ms | 0.496 ms |
| Huge x1 | 28.7 ms | 11.4 ms | 8.10 ms | 2.96 ms | 0.725 ms | 5.68 ms | 6.80 ms |
| Giant x1 | 168 ms | 52.7 ms | 38.1 ms | 13.9 ms | 3.23 ms | 30.3 ms | 40.3 ms |

Like for like (positions against positions) the positions emit leads
MeshLib by 2.18x at Giant, 1.92x at Huge and 1.15x at Medium, and is behind
at Small (round trip). It is 2.7x the compact emit and 3.8x the reused
sample sets at Giant. The full sample sets (position, normal, provenance)
are behind MeshLib with normals (52.7 against 40.3 ms at Giant).

The emit reads back 131,072 samples per slice, as the other emits do. As
first committed it filled a ring slot (436,906 samples, 5.24 MB), whose
first slice took just over the 2 ms completion spin and could fall into the
blocking wait: Huge was bimodal (3.1 or 7.8 ms). Same-hold A/B of the two
slice sizes: Giant 14.57 to 13.82 ms, Huge 3.02 to 2.92 ms, Small and Medium
unchanged (one slice either way); the slow mode did not occur in that hold.

Tests: `position_emit_matches_cpu_across_chunks_groups_and_reuse`;
`gpu_surface_sampling` 7 passed with adapter limits and with
`CRATER_GPU_LIMITS=webgpu-default`.

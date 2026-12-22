# GPU face segmentation vs CPU and MeshLib (2026-11-07)

`GpuMeshDevice::prepare_segmentation(&asset)` returns a
`GpuPreparedSegmentation` (`gpu_segmentation.rs`, `gpu_segmentation.wgsl`)
that reproduces the **partition** of `segmentation::segment_mesh` and
`segment_mesh_from_seeds` exactly:

- every source triangle's region (IDs in order of each region's lowest
  triangle; `None` for unassigned seeded faces), its seed label, the region
  count, and every edge's `traversable` flag (asset edge order equals the CPU
  edge order);
- all criteria: dihedral angle, averaged-vertex-normal (shading) angle,
  caller curvature differences, material and feature-label boundaries;
- both unseeded-face policies, seeds with arbitrary (non-dense) labels,
  duplicates and ties (graph distance, then label, then seed triangle).

**GPU preview (resident).** `segment_resident(&asset, signals, options)`,
`segment_from_seeds_resident(&asset, signals, &seeds, options)` and
`segment_resident_group` (several assets, one submission) keep the regions
resident (`regions_buffer`, `seed_rank_buffer`, `edge_state_buffer`);
`wait_retain()` reads a 32-byte fence and returns the region count.

**GPU->CPU (emit to host).** `segment_download(&asset, signals, &seeds,
options)` / `segment_download_group(...)` return a
`GpuSegmentationPartition` per asset in host memory: `face_regions: Vec<u32>`
(`u32::MAX` = unassigned), for seeded calls `seed_label_indices: Vec<u32>`
into the ascending distinct `seed_label_values` (every `u32` is a valid
caller label, so labels are not stored inline), and `region_count`;
`region(i)` / `seed_label(i)` give the CPU's `Option`s and
`GpuSegmentationPartition::from_segmentation(&cpu, seeded)` builds the same
value from the CPU report. `segment_download_group_into` /
`GpuResidentSegmentation::download_group_into` decode into caller partitions
and reuse their allocations (a stream of frames decodes without fresh-page
faults); `segment_emit_group` is the submitting half, so a stream can submit
call N + 1 on a second prepared set before decoding call N. A resident
handle's `download()` / `download_traversable_edges()` remain explicit.

The download is bit-packed on the GPU: a `pack` pass writes each region in
`w` bits and each seed rank in `w'` bits (`w, w' ∈ {1, 2, 4, 8, 16, 32}`,
the narrowest width whose all-ones code lies above every value, which then
encodes "unassigned"), and its readback copy is recorded **in the call's own
submission** with the region width of the previous call (seed-rank widths
are known on the host). After the fence the host checks the region count
against that width; a too-narrow guess (first call, or the count grew) or a
call that needed a second submission (uncertain-edge fixups, a deeper BFS)
is packed again with the exact width. A steady-state GPU->CPU call is
therefore one submission and one round trip, and the bus carries 1 bit per
face for the single-region unseeded spheres (Giant: 331 KB instead of
10.6 MB) and 12 bits per face for the seeded runs (6 regions, 16 seeds).
Decoding is exact (rayon over 64K-face chunks); map waits finish as soon as
their own callback fires, so a pipelined next submission does not block
them.

Inputs are validated with the CPU's own `validate_request` (angles, signals,
seed conflicts, resource limits), and `max_regions` is enforced with the
CPU's error.

**Not on the GPU.** The rich CPU report (f64 angles per edge, boundaries,
junctions, diagnostics counters) stays a CPU materialization. Reject policies
(boundary, non-manifold, orientation, duplicate, degenerate, disconnected)
need those diagnostics and return `GpuSegmentationError::UnsupportedPolicy`;
the preserving defaults are supported.

## Exactness

Topology is decided exactly per asset edge: exactly two incidences in
opposite directions, distinct sorted vertex keys (with two incidences, a
duplicate of either triangle can only be the other one), no certainly
degenerate face, equal materials / feature labels.

Geometric criteria are evaluated in f32 with rigorous bounds, after exact
power-of-two scaling of each triangle's edge vectors (so any f32 scale works):

- a face is certainly non-degenerate when `|e0 × e1| ≥ 64u·L²` (the f32
  cross product is within `8u·L²` of the exact one, the CPU threshold is
  `1e-12·L²`), certainly degenerate when two corners have identical bits,
  otherwise undecided;
- the angle test is the sign of `|n1×n2|·cos θ − (n1·n2)·sin θ`
  (`= sin(angle − θ)`), certified when it exceeds twice the normals'
  direction bounds plus the CPU's `acos` error and f32 evaluation error;
- curvature differences use f32 copies (NaN-marked where f32 cannot hold the
  f64 value) with a relative margin.

Every edge the bounds cannot certify is appended to an uncertain list. While
waiting, the host downloads that list, decides each edge with the CPU's own
f64 code (`segmentation::exact_pair_traversable`, the same `face_frame` and
`normal_angle`), uploads the decisions and reruns the union (or BFS) passes.
Typical meshes have no uncertain edges (one submission); thresholds of 0 or
exactly π/2 on axis-aligned cubes, and slivers, exercise the fallback.

**Unseeded** regions: traversable edges unite their triangles in a lock-free
union-find whose roots are component minima (as `gpu_components`), roots are
ranked in index order (block scan), which is the CPU's numbering.

**Seeded** growth: seeds are ranked on the host by `(label, triangle)`; the
CPU's lexicographic `(distance, label, origin)` minimum is then the
`(BFS level, rank)` minimum. A level-synchronous multi-source BFS discovers
each level with a compare-exchange visit tag (level mod 3) and lowers the
discovered triangles' ranks with `atomicMin`. Then equal-label traversable
neighbors unite and roots are ranked as above (unassigned faces excluded or
automatic, per policy). The BFS depth of the previous call is reused as the
number of recorded levels; a deeper BFS continues in another submission.
Each level is one `expand` dispatch over a ping-pong queue: level d reads
queue d % 2 with count slot d % 3, appends to the other queue and clears the
slot two levels back, so no separate advance pass is needed (interleaved
A/B against expand + advance, `ab-bfs-dispatch/`, GPU median: Small ×1
0.41 → 0.33 ms, Medium ×1 0.95 → 0.55 ms, Medium ×10 8.2 → 5.4 ms, Huge ×1
5.7 → 2.2 ms, Giant ×1 7.3–9.0 → 6.1–6.5 ms).

Tests (`tests/gpu_segmentation.rs`, all exact equality with the CPU,
including every edge's traversable flag, through the resident `download()`,
two consecutive `segment_download` emits (width prediction) and a
`segment_download_group_into` into reused buffers of other sizes): deformed
sphere, cube, a soup with open / non-manifold / flipped / collapsed /
coincident / duplicate pieces, grids at 1e-20, 1e30 and offset 4096 scales,
37 interleaved spheres, over nine thresholds (0, 1e-4, 0.5°, 10°, 35°, 45°,
90°, 179°, 180°) plus connected components; materials, feature labels,
shading normals (with zero normals) and curvature (0, 1e-40, 1e300 values;
limits 0, 0.25, 1e300); four seed sets (single, 16 spread, duplicated and
reversed with `u32::MAX` labels, 500 seeds: 16-bit ranks) under both
policies and three criteria; 60 random soups unseeded and seeded; an 80,000-face
grid with per-face, per-pair and 256-face-run feature labels (32- and 16-bit
region packing); rejection parity (invalid angle, conflicting seeds, reject policy,
`max_regions`). They pass at adapter limits and with
`CRATER_GPU_LIMITS=webgpu-default`. `tests/gpu_segmentation_dx12.rs`
compiles every entry point (including `pack`) through D3D12 with FXC forced.

## Matrix

Development screen, not certified competitor-matrix evidence:
`segmentation-gpu-screen SCALE COPIES SAMPLES MODE [CPU_SAMPLES]` on the
topology screens' deformed spheres (Small 960, Medium 30,400, Huge 523,264,
Giant 2,651,904 triangles), default options (35° dihedral, preserve
policies). Seeded: 16 evenly spaced seeds with four labels (Small 13,
Medium 14, Huge/Giant 6 regions, every face assigned); unseeded: one region
at 35° on these smooth spheres. Lanes:

1. `gpu-only` (GPU preview): every member's segmentation in one submission,
   regions resident; the clock stops at each member's 32-byte fence. The
   download and the exact comparison with the CPU happen after the clock on
   the last call.
2. `gpu-cpu` (GPU->CPU): `segment_download_group`, every member's full
   partition (regions, plus seed labels when seeded) decoded into freshly
   allocated host vectors inside the clock, one call at a time.
   **Stream**: back-to-back GPU->CPU calls like frames, two prepared sets
   alternating (call N + 1 submitted before call N is downloaded), each set
   decoding into its own reused host partitions; the per-call samples are
   the intervals between completions, "sustained" is the total over the call
   count (SAMPLES calls).
3. `cpu-only`: `segment_mesh` / `segment_mesh_from_seeds` per member, the
   result in host memory, no upload. It also materializes the rich report;
   it is the only CPU path that produces the partition.

Both lane orders; GPU lanes report the worse round, the CPU lane the better
one; "one-hit" is the first call of the first round (cold: pipeline
creation, first-call width guess of 32 bits, GPU clock ramp after the CPU
lane). Warmup ≥ 2 calls, up to 20 calls or 500 ms. Samples: Small 200,
Medium 100 (×10: 60), Huge 60 GPU / 20 CPU (×10: 30 / 4), Giant 40 / 6
(×10: 15 / 1, so CPU p95/p99 equal its single sample). The GPU->CPU lanes
were rerun with the final build (`emit-*.json`, `SEGMENT_LANES=gpu-cpu,
gpu-cpu-stream`); `gpu-only` and `cpu-only` come from the full three-lane run
of the same code (the build differs only in the host decode of the emit
lanes).

MeshLib (pin `9009f675`, `meshlib_segmentation_screen`, same SGP1 mesh,
θ = 35°): `findCreaseEdges` + `getAllComponentsMap(PerEdge)` on meshes built
once outside the clock (the prepared analogue of the GPU asset), result in
host memory; one sample segments every copy. Trueform has no segmentation
operation, so MeshLib is the competitor. MeshLib's dihedral test is its own
float criterion, so only the region count (1 everywhere) is compared, not
the exact contract. MeshLib has no seeded region growing; seeded has no
competitor column.

Machine: RTX 4090 (PCIe Gen1 x16, ~3.3 GB/s readback) and Ryzen 9 7950X
shared with other agents compiling and benchmarking, so CPU lanes and GPU
tails are noisy. Base: `origin/facenormals-group-tmp` `d3eb6ccb` merged
(D3D12 fallback fix). Raw JSON, logs and scripts (`run3.sh`,
`run-emit.sh`, `table3.py`):
results/2026-11-07-windows-segment/three-lane (`results/2026-11-07-windows-segment/three-lane/`).

### Unseeded (`segment_mesh`)

`gpu-only` (GPU preview):

| Case | One-hit ms | `gpu-only` (GPU preview) med / p95 / p99 ms | vs `cpu-only` (med, p95, p99) | vs MeshLib (med, p95, p99) |
|---|---|---|---|---|
| Small ×1 | 1.252 | 0.139 / 0.167 / 0.289 | 1.5×, 2.2×, 1.4× | 0.3×, 0.6×, 0.6× | <!-- samples cpu 200 gpu 200 -->
| Small ×10 | 3.329 | 0.506 / 0.680 / 0.849 | 6.8×, 6.7×, 5.6× | 1.0×, 1.0×, 2.0× | <!-- samples cpu 200 gpu 200 -->
| Medium ×1 | 1.594 | 0.159 / 0.185 / 0.196 | 81.1×, 79.2×, 85.8× | 3.4×, 3.4×, 3.6× | <!-- samples cpu 100 gpu 100 -->
| Medium ×10 | 7.526 | 1.233 / 1.463 / 1.539 | 102.9×, 97.6×, 96.0× | 4.9×, 5.4×, 8.4× | <!-- samples cpu 60 gpu 60 -->
| Huge ×1 | 10.2 | 0.573 / 1.053 / 1.192 | 385.4×, 226.3×, 205.0× | 22.5×, 14.4×, 14.7× | <!-- samples cpu 20 gpu 60 -->
| Huge ×10 | 152.5 | 2.843 / 3.227 / 3.228 | 712.4×, 679.7×, 679.6× | 35.0×, 33.4×, 35.3× | <!-- samples cpu 4 gpu 30 -->
| Giant ×1 | 70.2 | 1.075 / 8.908 / 8.955 | 976.9×, 127.8×, 127.2× | 49.5×, 7.0×, 7.3× | <!-- samples cpu 6 gpu 40 -->
| Giant ×10 | 556.7 | 10.5 / 11.2 / 11.2 | 853.8×, 800.6×, 800.6× | 43.2×, 44.6×, 44.6× | <!-- samples cpu 1 gpu 15 -->

`gpu-cpu` (GPU->CPU, judged for the 5× verdict):

| Case | One-hit ms | `gpu-cpu` (GPU->CPU) med / p95 / p99 ms | Stream sustained ms (interval med / p95 / p99) | vs `cpu-only` (med, p95, p99) | vs `cpu-only`, sustained | vs MeshLib (med, p95, p99) | vs MeshLib, sustained |
|---|---|---|---|---|---|---|---|
| Small ×1 | 1.132 | 0.133 / 0.151 / 0.167 | 0.068 (0.067 / 0.095 / 0.257) | 1.6×, 2.4×, 2.3× | 3.1× | 0.4×, 0.7×, 1.0× | 0.7× | <!-- samples cpu 200 gpu 200 -->
| Small ×10 | 2.846 | 0.489 / 0.670 / 0.831 | 0.255 (0.253 / 0.278 / 0.445) | 7.0×, 6.8×, 5.7× | 13.5× | 1.1×, 1.0×, 2.1× | 2.1× | <!-- samples cpu 200 gpu 200 -->
| Medium ×1 | 1.163 | 0.178 / 0.208 / 0.321 | 0.071 (0.071 / 0.092 / 0.094) | 72.5×, 70.4×, 52.5× | 180.6× | 3.1×, 3.0×, 2.2× | 7.6× | <!-- samples cpu 100 gpu 100 -->
| Medium ×10 | 3.950 | 0.722 / 0.964 / 1.233 | 0.425 (0.378 / 0.752 / 1.139) | 175.8×, 148.2×, 119.8× | 298.5× | 8.4×, 8.2×, 10.5× | 14.3× | <!-- samples cpu 60 gpu 60 -->
| Huge ×1 | 3.264 | 1.045 / 1.168 / 9.284 | 0.351 (0.330 / 0.428 / 1.074) | 211.2×, 204.2×, 26.3× | 628.8× | 12.3×, 13.0×, 1.9× | 36.7× | <!-- samples cpu 20 gpu 60 -->
| Huge ×10 | 64.0 | 9.719 / 13.1 / 13.1 | 3.655 (3.129 / 9.163 / 12.6) | 208.4×, 168.1×, 167.1× | 554.1× | 10.2×, 8.3×, 8.7× | 27.2× | <!-- samples cpu 4 gpu 30 -->
| Giant ×1 | 27.6 | 3.319 / 3.862 / 4.158 | 1.520 (1.590 / 1.964 / 3.775) | 316.5×, 294.8×, 273.9× | 691.0× | 16.0×, 16.1×, 15.7× | 35.0× | <!-- samples cpu 6 gpu 40 -->
| Giant ×10 | 363.3 | 35.5 / 38.2 / 38.2 | 13.3 (11.4 / 36.6 / 36.6) | 253.3×, 235.1×, 235.1× | 673.8× | 12.8×, 13.1×, 13.1× | 34.1× | <!-- samples cpu 1 gpu 15 -->

`cpu-only` and MeshLib:

| Case | One-hit ms | `cpu-only` med / p95 / p99 ms | MeshLib one-hit ms | MeshLib med / p95 / p99 ms |
|---|---|---|---|---|
| Small ×1 | 0.456 | 0.213 / 0.367 / 0.391 | 0.155 | 0.047 / 0.108 / 0.166 | <!-- samples 200 -->
| Small ×10 | 5.228 | 3.432 / 4.583 / 4.776 | 1.174 | 0.530 / 0.694 / 1.708 | <!-- samples 200 -->
| Medium ×1 | 14.7 | 12.9 / 14.6 / 16.8 | 1.188 | 0.542 / 0.633 / 0.707 | <!-- samples 100 -->
| Medium ×10 | 129.7 | 126.9 / 142.9 / 147.7 | 7.353 | 6.091 / 7.912 / 12.9 | <!-- samples 60 -->
| Huge ×1 | 251.9 | 220.7 / 238.4 / 244.4 | 13.1 | 12.9 / 15.2 / 17.5 | <!-- samples 20 -->
| Huge ×10 | 2048.3 | 2025.2 / 2193.5 / 2193.5 | 123.0 | 99.4 / 107.9 / 114.0 | <!-- samples 4 -->
| Giant ×1 | 991.3 | 1050.4 / 1138.7 / 1138.7 | 55.6 | 53.2 / 62.0 / 65.4 | <!-- samples 6 -->
| Giant ×10 | 14018.4 | 8993.2 / 8993.2 / 8993.2 | 535.0 | 454.7 / 500.6 / 500.6 | <!-- samples 1 -->

### Seeded (`segment_mesh_from_seeds`)

`gpu-only` (GPU preview):

| Case | One-hit ms | `gpu-only` (GPU preview) med / p95 / p99 ms | vs `cpu-only` (med, p95, p99) |
|---|---|---|---|
| Small ×1 | 1.306 | 0.254 / 0.299 / 0.354 | 0.9×, 0.9×, 0.8× | <!-- samples cpu 200 gpu 200 -->
| Small ×10 | 6.454 | 1.840 / 2.274 / 2.444 | 1.6×, 1.8×, 2.1× | <!-- samples cpu 200 gpu 200 -->
| Medium ×1 | 1.929 | 0.510 / 0.760 / 1.070 | 24.0×, 20.3×, 15.9× | <!-- samples cpu 100 gpu 100 -->
| Medium ×10 | 23.5 | 5.081 / 5.944 / 12.9 | 23.8×, 24.3×, 11.7× | <!-- samples cpu 60 gpu 60 -->
| Huge ×1 | 17.1 | 1.824 / 6.038 / 6.719 | 123.9×, 43.0×, 38.9× | <!-- samples cpu 20 gpu 60 -->
| Huge ×10 | 261.1 | 19.3 / 27.4 / 28.0 | 113.5×, 81.2×, 79.4× | <!-- samples cpu 4 gpu 30 -->
| Giant ×1 | 91.9 | 4.689 / 5.959 / 6.138 | 244.9×, 206.0×, 200.0× | <!-- samples cpu 6 gpu 40 -->
| Giant ×10 | 574.1 | 48.1 / 51.3 / 51.3 | 247.4×, 232.4×, 232.4× | <!-- samples cpu 1 gpu 15 -->

`gpu-cpu` (GPU->CPU, judged for the 5× verdict):

| Case | One-hit ms | `gpu-cpu` (GPU->CPU) med / p95 / p99 ms | Stream sustained ms (interval med / p95 / p99) | vs `cpu-only` (med, p95, p99) | vs `cpu-only`, sustained |
|---|---|---|---|---|---|
| Small ×1 | 1.282 | 0.308 / 0.368 / 0.398 | 0.158 (0.146 / 0.192 / 0.316) | 0.8×, 0.7×, 0.7× | 1.5× | <!-- samples cpu 200 gpu 200 -->
| Small ×10 | 7.419 | 2.575 / 3.168 / 3.863 | 1.186 (1.077 / 1.629 / 2.163) | 1.1×, 1.3×, 1.3× | 2.5× | <!-- samples cpu 200 gpu 200 -->
| Medium ×1 | 2.700 | 0.742 / 1.013 / 1.346 | 0.343 (0.330 / 0.429 / 0.676) | 16.5×, 15.3×, 12.6× | 35.7× | <!-- samples cpu 100 gpu 100 -->
| Medium ×10 | 13.2 | 6.442 / 8.232 / 8.847 | 3.140 (2.894 / 4.145 / 6.064) | 18.8×, 17.5×, 17.0× | 38.5× | <!-- samples cpu 60 gpu 60 -->
| Huge ×1 | 9.766 | 3.967 / 4.475 / 4.650 | 2.071 (1.978 / 2.688 / 4.774) | 57.0×, 58.1×, 56.3× | 109.1× | <!-- samples cpu 20 gpu 60 -->
| Huge ×10 | 101.5 | 36.2 / 48.3 / 49.4 | 17.7 (16.8 / 26.6 / 37.0) | 60.5×, 46.0×, 45.0× | 123.9× | <!-- samples cpu 4 gpu 30 -->
| Giant ×1 | 36.2 | 11.3 / 13.7 / 16.4 | 5.113 (4.814 / 6.278 / 11.1) | 101.3×, 89.8×, 74.8× | 224.6× | <!-- samples cpu 6 gpu 40 -->
| Giant ×10 | 421.5 | 112.6 / 116.9 / 116.9 | 54.3 (50.6 / 111.0 / 111.0) | 105.8×, 101.9×, 101.9× | 219.2× | <!-- samples cpu 1 gpu 15 -->

`cpu-only`:

| Case | One-hit ms | `cpu-only` med / p95 / p99 ms |
|---|---|---|
| Small ×1 | 0.381 | 0.238 / 0.260 / 0.298 | <!-- samples 200 -->
| Small ×10 | 3.604 | 2.952 / 4.042 / 5.047 | <!-- samples 200 -->
| Medium ×1 | 16.0 | 12.2 / 15.5 / 17.0 | <!-- samples 100 -->
| Medium ×10 | 131.7 | 120.8 / 144.3 / 150.4 | <!-- samples 60 -->
| Huge ×1 | 257.0 | 226.0 / 259.9 / 261.7 | <!-- samples 20 -->
| Huge ×10 | 2157.9 | 2188.8 / 2223.0 / 2223.0 | <!-- samples 4 -->
| Giant ×1 | 1168.5 | 1148.4 / 1227.5 / 1227.5 | <!-- samples 6 -->
| Giant ×10 | 12412.0 | 11913.6 / 11913.6 / 11913.6 | <!-- samples 1 -->

### Repeats of noisy cells (`three-lane/repeat/`)

Three cells had large tails or outliers in the main run, so they were run
again with the same build in separate lock holds. Each line gives the
median / p95 / p99 in ms, the worse of the two rounds.

- **Unseeded Huge ×1, `gpu-cpu`:**
  - Main run: 1.045 / 1.168 / 9.284 ms.
  - Repeat: 1.032 / 1.220 / 1.308 ms. This is 12.5× / 12.5× / 13.4× vs
    MeshLib and 214× / 195× / 187× vs `cpu-only`. The main run's p99 was a
    single spike.
  - Stream, repeat: 0.342–0.366 ms sustained (interval median 0.32–0.34 ms).
- **Unseeded Giant ×1, `gpu-cpu`:**
  - Main run: 2.473 / 2.700 / 3.385 ms.
  - Repeat: 3.297 / 3.769 / 4.505 ms, 16.1× / 16.5× / 14.5× vs MeshLib.
  - Stream: 1.16–1.21 ms sustained in the repeat, against 2.29 ms in the
    main run.
  - Host decode cost on the shared CPU varies by about 1 ms between holds.
- **Unseeded Giant ×1, `gpu-only`:**
  - Main run: 1.075 / 8.908 / 8.955 ms.
  - Repeat: 1.039 / 1.074 / 1.097 ms. The main run's p95/p99 were
    scheduling spikes.

## 5× verdict (judged on `gpu-cpu`, GPU->CPU)

Per call means `gpu-cpu` median / p95 / p99; sustained means the stream's
total time over its call count. The resident numbers above are the GPU
preview and are not judged.

**Clears 5× in GPU->CPU:**

- Unseeded Huge and Giant at ×1 and ×10.
  - vs the CPU: 167–425× per call, 419–629× sustained.
  - vs MeshLib: 8.3–23× per call, 21–37× sustained.
  - The exception is the main run's Huge ×1 p99 (9.3 ms, 1.9× vs MeshLib's
    p99). It was a single spike: the repeat measured 1.03 / 1.22 / 1.31 ms,
    12.5× / 12.5× / 13.4× vs MeshLib.
- Unseeded Medium ×10: 120–176× vs the CPU, 8.2–10.5× vs MeshLib.
- Seeded Medium, Huge and Giant at ×1 and ×10: 12.6–106× vs the CPU per
  call, 36–225× sustained. MeshLib has no seeded competitor.

**Misses 5×:**

- **Unseeded Small vs MeshLib**
  - Small ×1: 0.4–1.0× per call, 0.7× sustained.
  - Small ×10: 1.0–2.1× per call, 2.1× sustained.
  - Why: MeshLib answers a prepared 960-triangle mesh in about 47 µs. A GPU
    call is a submission, a fence and a map, about 0.13 ms round trip; even
    pipelined, 68 µs per call remains.
- **Unseeded Small ×1 vs the CPU**: 1.6–2.4× per call, 3.1× sustained. Small
  ×10 clears it at 5.7–7.0×.
- **Unseeded Medium ×1 vs MeshLib**: 2.2–3.1× per call (0.18 ms vs 0.54 ms).
  The stream sustains 7.6×, because pipelining hides the round trip.
- **Seeded Small vs the CPU**
  - Small ×1: 0.7–0.8× per call, 1.5× sustained.
  - Small ×10: 1.1–1.3× per call, 2.5× sustained.
  - Why: the BFS on 960 faces is about 50 dependent levels of 1–4
    workgroups each. That is latency the CPU does not pay; it segments the
    mesh in 0.24 ms.
  - Update 2026-11-08 (wave 10, below): the BFS of meshes up to 2,048
    triangles now runs in one single-workgroup dispatch per 64 levels.
    Small ×1 reaches 0.8–1.1× per call in `gpu-cpu` (2.0× sustained,
    1.0–1.3× `gpu-only`) and Small ×10 2.0–2.9× per call (3.0× sustained);
    still below 5×.

**What emitting to host costs on top of the GPU preview:**

- Unseeded:
  - Huge ×1: 1.05 vs 0.57 ms.
  - Giant ×1: 2.5–3.3 vs 1.1 ms.
  - Huge ×10: 9.7 vs 2.8 ms.
- Seeded Giant ×1: 11.3 vs 4.7 ms.
- Most of the gap is host-side: decoding into freshly allocated vectors,
  10.6 MB of `u32` per Giant copy, whose page faults dominate.
- The reusing, pipelined stream removes most of it:
  - unseeded Huge ×1: 0.35 ms;
  - unseeded Giant ×1: 1.1–2.3 ms over two runs;
  - seeded Giant ×1: 5.1 ms, which is the GPU-only time.

**Possible next step for seeded downloads:** translate seed ranks to
distinct-label indices in the pack pass. Four labels fit in 2 bits instead
of 8, cutting the seeded download from 12 to 6 bits per face (Giant: 4 MB to
2 MB), and drops the host remap pass. Not done, because seeded already
clears 5× from Medium up.

## 2026-11-08 (wave 10): seeded BFS of small meshes in one workgroup

Branch `gpu-w10/segmentation`, base `origin/facenormals-group-tmp`
`9bd7a8b0`. Lanes as in "Matrix" (`gpu-only` = GPU preview, `gpu-cpu` =
GPU->CPU, `cpu-only`). Raw JSON, logs and scripts:
results/2026-11-08-windows-w10-segmentation (`results/2026-11-08-windows-w10-segmentation/`).

**Change.** The seeded BFS recorded one `expand` dispatch per level (about
50 for Small, each with its dispatch barrier). For meshes of at most 2,048
triangles (`LOCAL_MAX_TRIANGLES`) it now records one `expand_local`
dispatch per 64 levels. It is a single workgroup of 256 threads with the
growth state in workgroup memory (8 KB, under WebGPU's 16 KB default):

- Each thread owns up to 8 triangles and keeps their traversable neighbors
  in registers.
- A level scans the owned triangles of that level and claims neighbors
  with workgroup atomics (compare-exchange, then `atomicMin` of the rank).
  Levels are separated by workgroup barriers instead of dispatch
  boundaries.
- On entry, previously discovered triangles are marked old and the input
  frontier is loaded from the queue and its count. On exit, the tags, ranks,
  the next frontier queue and the control counts are written exactly as 64
  `expand` levels would leave them. The host's level bookkeeping is
  therefore unchanged: deeper BFS continuation and the uncertain-edge rerun
  work as before. Recorded level counts are rounded up to multiples of 64.
- Loop bounds are constant and every barrier is in uniform control flow
  (`workgroupUniformLoad`). FXC compiles it (`gpu_segmentation_dx12`).

Larger meshes (Medium and up) keep the per-level dispatches, so their code
path is unchanged.

**Exactness.** The partition is bit-identical to `segment_mesh_from_seeds`:

- The kernel performs the same level-synchronous (level, rank) minimum
  over the same neighbor lists.
- `tests/gpu_segmentation.rs` passes natively and with
  `CRATER_GPU_LIMITS=webgpu-default`. Its seeded test now includes a
  1,600-triangle strip whose single-seed BFS is about 800 levels deep, which
  exercises 13 or more chained chunks and continued submissions.
- Every screen run compares the last call of each lane with the CPU
  partition.

**A/B against the base, same lock hold** (`final/`, 500 samples per
lane, both lane orders; the GPU rows give the worse round, `cpu-only` the
better one; ×CPU is median, p95, p99 against `cpu-only`). Seeded
segmentation has no competitor: MeshLib has no seeded region growing, and
Trueform has no segmentation.

| Case | Lane | Build | One-hit ms | med / p95 / p99 ms | × CPU |
|---|---|---|---|---|---|
| Small ×1 | `gpu-only` (GPU preview) | base | 1.155 | 0.236 / 0.253 / 0.312 | 1.0×, 0.9×, 0.9× |
| Small ×1 | `gpu-only` (GPU preview) | **new** | 1.239 | **0.180 / 0.216 / 0.270** | 1.3×, 1.1×, 1.0× |
| Small ×1 | `gpu-cpu` (GPU->CPU) | base | 0.280 | 0.251 / 0.293 / 0.383 | 0.9×, 0.8×, 0.7× |
| Small ×1 | `gpu-cpu` (GPU->CPU) | **new** | 0.219 | **0.207 / 0.244 / 0.342** | 1.1×, 1.0×, 0.8× |
| Small ×1 | `gpu-cpu` stream | base | 0.309 | 0.134 / 0.170 / 0.226, sustained 0.139 | 1.7×, 1.4×, 1.2×; sustained 1.6× |
| Small ×1 | `gpu-cpu` stream | **new** | 0.224 | **0.109 / 0.128 / 0.175, sustained 0.111** | 2.1×, 1.9×, 1.6×; sustained 2.0× |
| Small ×1 | `cpu-only` | — | 0.357 | 0.227 / 0.237 / 0.280 | — |
| Small ×10 | `gpu-only` (GPU preview) | base | 5.528 | 1.692 / 2.238 / 2.518 | 1.4×, 1.4×, 1.5× |
| Small ×10 | `gpu-only` (GPU preview) | **new** | 3.551 | **1.001 / 1.103 / 1.209** | 2.3×, 2.8×, 3.2× |
| Small ×10 | `gpu-cpu` (GPU->CPU) | base | 1.889 | 1.802 / 2.430 / 6.099 | 1.3×, 1.3×, 0.6× |
| Small ×10 | `gpu-cpu` (GPU->CPU) | **new** | 1.195 | **1.145 / 1.240 / 1.300** | 2.0×, 2.5×, 2.9× |
| Small ×10 | `gpu-cpu` stream | base | 1.913 | 1.068 / 1.082 / 1.204, sustained 1.073 | 2.2×, 2.9×, 3.2×; sustained 2.2× |
| Small ×10 | `gpu-cpu` stream | **new** | 1.189 | **0.767 / 0.805 / 0.892, sustained 0.771** | 3.0×, 3.8×, 4.3×; sustained 3.0× |
| Small ×10 | `cpu-only` | — | 2.911 | 2.331 / 3.087 / 3.823 | — |

How to read the table:

- "One-hit" is the first call of the process; the `gpu-only` one-hit
  includes pipeline creation. p99 is the 5th-largest of 500 samples.
- The base and new `cpu-only` lanes run the same code; the table gives the
  better of the two.
- The gain held in every hold of the session:
  - `ab2/`: two rounds, quiet host, 28% CPU load.
  - `ab4/`: v2 = this change, three rounds.
  - `ab1/`: the first, global-memory variant, at 93% CPU load.

Medium (30,400 triangles, unchanged path, `final/`, same hold for both
builds, 100 / 60 samples) measured at parity, within noise:

- ×1 `gpu-only`: 0.491 → 0.470 ms.
- ×1 `gpu-cpu`: 0.561 → 0.555 ms.
- ×10 `gpu-only`: 4.41 → 4.48 ms.
- ×10 stream: 2.92 → 3.24 ms sustained, a single noisy round.

Huge and Giant were not re-measured, since the code path is unchanged; the
2026-11-07 "Seeded" tables above stand: 57–106× per call and 109–225×
sustained vs the CPU.

**Verdict.** Seeded Small still misses 5×:

- Small ×1:
  - per call, `gpu-cpu`: 1.1× / 1.0× / 0.8× (median / p95 / p99);
  - sustained: 2.0×.
- Small ×10:
  - per call, `gpu-cpu`: 2.0× / 2.5× / 2.9×;
  - sustained: 3.0×.

What remains:

- About a dozen dispatches: frames, classify, init, seed, one BFS chunk,
  the five region passes and two pack passes.
- One submission and one fence/map round trip, about 0.1 ms, against a CPU
  that segments 960 faces in 0.23 ms.
- At ×10 the per-copy GPU cost in the stream is about 77 µs.

**Tried and rejected in this wave** (same-hold A/B, raw data in the results
folder):

- **Fusing the region passes into one single-workgroup dispatch**
  (`regions_local`: `union_seeded`, `flatten_seeded`, root counting/ranking
  and `relabel` with storage barriers), together with seeding inside the
  first BFS chunk (`ab3/`, v3). It was slower than this change:
  - Small ×10 stream: 0.959 vs 0.764 ms;
  - Small ×10 `gpu-only`: 1.11 vs 1.03 ms;
  - Small ×1: at parity.

  One workgroup serializes the latency-bound union-find and find passes
  (4 triangles per thread), which the multi-workgroup passes run in
  parallel.
- **Seeding inside the first BFS chunk only** (`seed_local`, replacing
  `init_bfs` + `seed_init`; `ab4/`, v4, three rounds each). Also slower:
  - Small ×10 stream: 0.818 vs 0.766 ms;
  - Small ×1 `gpu-only`: 0.184 vs 0.176 ms.
- **Single-workgroup chunks on the global-memory state** (`ab1/`, v1, at
  93% host load):
  - Small ×1 `gpu-only`: 0.29–0.33 → 0.25–0.27 ms;
  - Small ×10 `gpu-only`: 2.35–2.55 → 1.47–1.62 ms.

  It was replaced by the workgroup-memory version, which takes each level's
  atomics off L2: `ab2/` measured 0.17–0.19 / 0.99–1.02 ms. The two were not
  timed in one hold.
- **Not pursued:**
  - **2-bit seed labels** in the download. A Small download is
    960 × 12 bits, about 1.4 KB, so bytes are not the Small bottleneck. At
    Giant it would cut 4 MB to 2 MB, a cell that already clears 5× by about
    100×.
  - **Min-label propagation with a convergence flag every k levels.** For
    Small it is subsumed by the workgroup-local BFS. Medium and up do not
    fit one workgroup's memory (16 KB WebGPU default), and without a global
    barrier every sweep still needs its own dispatch.

## 2026-11-16 (wave 15): the CPU lane

Branch `gpu-w15/segmentation-cpu`, base build `06097e14`. Raw JSON, hold
specs, logs and scripts:
results/2026-11-16-windows-w15-segmentation-cpu (`results/2026-11-16-windows-w15-segmentation-cpu/`).
The comparison is with MeshLib 3.2.0.29 (`meshlib32_w14r segment`, the same
SGP1 meshes and 35° dihedral limit).

**What is like for like.** MeshLib returns face labels for a mesh whose
topology it has already built. Crater has two CPU entry points:

- `segment_mesh` (`cpu-only`) builds the full report: f64 angles per edge,
  boundaries, junctions and diagnostics counters. MeshLib has no
  counterpart for most of it.
- `PreparedMeshSegmentation::partition` (`cpu-partition`, new in this
  wave) returns the labels only, the same value as
  `SegmentationPartition::from_segmentation(&segment_mesh(..))`. Its
  edge incidence is prepared once, as MeshLib's topology is (Giant:
  about 170 ms, one time).

So `cpu-partition` against MeshLib is the like-for-like row. The GPU lanes
produce that same partition.

**Changes.** Every output is bit-identical to the frozen
`segment_mesh_reference`:

- `segment_mesh` runs these steps on rayon above 4,096 triangles: face keys
  and flags, the duplicate and edge-event sorts, sorted-group
  classification, face records and the topology summary. Speedup over the
  base: Small 1.4×, Medium 1.6×, Huge and Giant 2.7×.
- Region labelling is a blocked parallel union-find:
  - the lowest root wins, so no parent exceeds its child;
  - pairs inside a block unite in parallel, and pairs that cross blocks
    unite afterwards;
  - an ascending numbering pass gives the DFS labels.

  Below 2^18 triangles the numbering is one sequential pass instead of
  four parallel ones. The unseeded partition computes each block's f32
  normals inside its union-find task (no global normal array), and tests
  the pairs that cross blocks afterwards.
- The dihedral test reads f32 unit normals. Inside a cosine band of 1e-6
  around the limit (on top of the 1e-9 decision margin), it falls back to
  the exact f64 test.
- `tests/mesh_segmentation.rs` compares every path with the frozen
  reference:
  - shuffled grids and barrier soups;
  - angle sweeps and randomized soups;
  - the region limit;
  - a 270,400-triangle grid above the parallel numbering threshold.

  The GPU tests pass natively and with
  `CRATER_GPU_LIMITS=webgpu-default`.
- `gpu_segmentation.rs` gates its uncertain-edge `par_iter` to native
  targets. On wasm32 the asset's WebGPU handles are not `Sync`, and the
  `gpu,wasm-threads` check failed there before this change.

**Unseeded ×1, same holds** (`seg-ab-1`, `seg-ab-2`; base and head
alternate, two processes each, both lane orders. Each cell gives the
median of the per-round medians and the worst per-round p95. ML/x is
MeshLib's median divided by the lane's, so above 1 is faster than
MeshLib):

| Size (triangles) | Lane | Build | One-hit ms | med / p95 ms | ML/x |
|---|---|---|---|---|---|
| Small (960) | MeshLib 3.2.0.29 | — | 2.238 | 0.0407 / 0.091 | 1 |
| Small | `cpu-only` | base | 0.329 | 0.2065 / 0.345 | 0.20× |
| Small | `cpu-only` | **new** | 0.169 | **0.1459 / 0.163** | 0.28× |
| Small | `cpu-partition` | **new** | 0.032 | **0.0183 / 0.026** | **2.12×** † |
| Small | `gpu-cpu` (GPU->CPU) | new | 0.157 | 0.1266 / 0.176 | 0.32× |
| Small | `gpu-only` (GPU preview) | new | 0.417 | 0.1182 / 0.163 | 0.34× |
| Medium (30,400) | MeshLib 3.2.0.29 | — | 0.978 | 0.3388 / 0.438 | 1 |
| Medium | `cpu-only` | base | 9.384 | 9.271 / 13.13 | 0.037× |
| Medium | `cpu-only` | **new** | 6.106 | **5.757 / 7.83** | 0.059× |
| Medium | `cpu-partition` | **new** | 0.366 | **0.345 / 0.496** | 1.00× (level) † |
| Medium | `gpu-cpu` (GPU->CPU) | new | 0.176 | 0.153 / 0.214 | 2.21× |
| Medium | `gpu-only` (GPU preview) | new | 0.479 | 0.126 / 0.163 | 2.69× |
| Huge (523,264) | MeshLib 3.2.0.29 | — | 7.888 | 6.219 / 7.62 | 1 |
| Huge | `cpu-only` | base | 179.8 | 166.7 / 208.1 | 0.037× |
| Huge | `cpu-only` | **new** | 51.39 | **61.22 / 85.3** | 0.10× |
| Huge | `cpu-partition` | **new** | 4.354 | **3.547 / 4.81** | **1.90×** † |
| Huge | `gpu-cpu` (GPU->CPU) | new | 1.128 | 1.029 / 1.529 | 6.0× |
| Huge | `gpu-only` (GPU preview) | new | 3.397 | 0.382 / 0.548 | 16.3× |
| Giant (2,651,904) | MeshLib 3.2.0.29 | — | 38.98 | 38.42 / 43.24 | 1 |

| Giant | `cpu-only` | base | 929.1 | 906.7 / 1032 | 0.042× |
| Giant | `cpu-only` | **new** | 311.5 | **332.2 / 375.1** | 0.12× |
| Giant | `cpu-partition` | **new** | 14.31 | **13.95 / 17.89** | **2.69×** † |
| Giant | `gpu-cpu` (GPU->CPU) | new | 3.079 | 3.228 / 3.80 | 11.9× |
| Giant | `gpu-only` (GPU preview) | new | 25.93 | 1.020 / 1.308 | 37.7× |

Notes on the table:

- The GPU code paths are unchanged. Their base/new differences are round
  noise.
- Samples per lane and round: Small and Medium 600, except Medium
  `cpu-only` at 99. Huge 500, `cpu-only` 10. Giant 500, `cpu-only` 4.
- p99 is not given: it needs 500 samples per round.

† The `cpu-partition` rows are the final build (h5), from `seg-p6check`:

- Three alternating rounds of h4/h5/h6, two lane orders each.
- MeshLib runs in the same hold: Small 0.0388, Medium 0.3442, Huge 6.748 and
  Giant 37.55 ms.
- Samples: 600 at Small and Medium, 300 at Huge, 100 at Giant.
- At Huge and Giant the three builds lie within about 10% of each other.
  h4 and h6 run the same code there, so that spread is round noise.

**Seeded ×1** (`seg-ab-seeded-1` to `-3`). There is no competitor, since
MeshLib has no seeded region growing:

| Size | `cpu-only` base med ms | `cpu-only` new med ms | Gain | `cpu-partition` med ms | `gpu-cpu` med ms | `gpu-only` med ms |
|---|---|---|---|---|---|---|
| Small | 0.2373 | 0.1795 | 1.32× | 0.0449 | 0.208 | 0.184 |
| Medium | 12.71 | 8.22 | 1.55× | 3.065 | 0.555 | 0.482 |
| Huge | 223.2 | 108.8 | 2.05× | 58.89 | 3.685 | 1.762 |
| Giant | 1264 | 702.1 | 1.80× | 343.4 | 11.96 | 4.849 |

The seeded partition's growth is a sequential multi-source BFS: a heap
ordered by (level, rank). It dominates from Medium up.

**An automatic CPU path for Small in the GPU lanes: not taken.** The
`cpu-partition-upload` lane runs the CPU partition and then uploads it into
the resident buffers with a fence. That is what a CPU fallback inside
`gpu-only` would have to do:

- Small: 0.095 ms, against 0.118 ms for the GPU `gpu-only` lane.
- A CPU fallback in `gpu-cpu` would return in about 0.018 ms. That would
  make GPU->CPU faster than the GPU preview, which breaks the lane order
  (GPU >= GPU->CPU).

Small is served by `cpu-partition`, which beats MeshLib 2.1–2.3× there.

**The partition builds compared** (`cpu-partition` median ms; h4 =
parallel union-find with global normals, h6 = h4 plus the sequential
numbering below 2^18, h5 = h6 plus per-block normals):

| Hold | Size | h4 | h6 | h5 |
|---|---|---|---|---|
| `seg-p5check` | Medium | 0.535 | — | 0.301 |
| `seg-p5check` | Huge | 3.498 | — | 3.243 |
| `seg-p5check` | Giant | 12.67 | — | 13.64 |
| `seg-p5recheck` | Huge | 3.720 | — | 3.987 |
| `seg-p5recheck` | Giant | 13.30 | — | 13.68 |
| `seg-p6check` | Medium | 0.575 | 0.393 | **0.345** |
| `seg-p6check` | Huge | 3.396 | 3.742 | 3.547 |
| `seg-p6check` | Giant | 13.62 | 13.99 | 13.95 |

What the holds show:

- Medium: both changes gain, and h5 is the fastest build in each of the
  three rounds.
- Huge and Giant: the builds stay within the round noise, about ±10%.

h5 is the committed build.

## 2026-11-17 (wave 16): gpu-cpu host route for small meshes; the CPU lanes re-measured

Branch `gpu-w16/segmentation-levelset-cpu`, base `8e6a1a27`. Raw JSON, hold
specs, logs and scripts:
results/2026-11-17-windows-w16-seglevel-cpu (`results/2026-11-17-windows-w16-seglevel-cpu/`).
The competitor is MeshLib 3.2.0.29 (`meshlib32_w14r segment`, in the same
holds). MeshLib is the only measured competitor with dihedral segmentation:
Manifold has none, and Trueform is not measured.

**The CPU lanes.** As in wave 15, `cpu-partition`
(`PreparedMeshSegmentation::partition`, the site's CPU mode) is the
like-for-like CPU lane: it returns labels only, as MeshLib does. Re-measured
against MeshLib 3.2.0.29 in this wave's holds:

| Size | MeshLib | `cpu-partition` | ML/x |
|---|---|---|---|
| Small | 0.0379 | 0.0180 | **2.10×** |
| Medium | 0.334 | 0.326 | **1.02×** (level) |
| Huge | 6.48 | 3.32 | **1.95×** |
| Giant | 38.0 | 14.5 | **2.63×** |

The figures MeshLib 3.2 comparison quotes for `cpu-only` (0.19 / 0.04 /
0.03 / 0.03×) are `segment_mesh`. That call builds the full report: f64
angles for every edge, boundaries, junctions and diagnostics. MeshLib has no
counterpart. It stands at 0.26 / 0.06 / 0.11 / 0.11× after wave 15 and was
not changed here. Its Huge profile is 64 ms:

- edge classification: 16.8 ms;
- face frames: 7.4 ms;
- edge-event sort: 6.5 ms;
- result drop: 5.5 ms.

**gpu-cpu host route** (`crates/crater/src/gpu_segmentation.rs`).

`segment_download_group` and `segment_download_group_into` compute the
partition on the CPU when every member has at most
`SEGMENTATION_HOST_ROUTE_MAX_TRIANGLES` = 4,096 triangles:

- each member's `PreparedMeshSegmentation` is built once, then reused (or
  rebuilt when the asset's generation changes);
- the call goes through the GPU route's checks first (device, foreign
  group member, then every member's request validation; the device and
  group-member checks were added in review), so it returns the same values
  and errors.

It follows the wave-15 host route of components and adjacency:

- `CRATER_HOST_EMIT_CPU_MAX_TRIANGLES` overrides the cutoff (`0` turns the
  route off). It is one variable for the components, adjacency and
  segmentation host routes, read at preparation by release builds (native
  only). It switches the route only, so it changes speed, never an output;
- `set_host_emit_route(false)` turns it off per set;
- `host_emit_route()` reports the choice. The screen labels it as
  `gpu_cpu_route`.

The resident (`gpu-only`) calls always run on the GPU.

Tests:

- `tests/gpu_segmentation.rs` runs every emit check on both routes;
- the rejection test compares the errors of both routes with the CPU's;
- both pass natively and with `CRATER_GPU_LIMITS=webgpu-default`.
- partition-hash probes (`seg-route`, `seg-route2`) at `RAYON_NUM_THREADS`
  1, 2, 7 and 32 give the same hash at every size, Small to Giant. Each
  run's `cpu-partition` and `gpu-cpu` lanes must equal that partition, or
  the screen fails;
- the final build's `gpu_cpu_route` label reads `cpu` at Small (unseeded
  and seeded) and `gpu` from Medium up.

Crossover (`seg-cross`; route forced on against off, gpu-cpu medians in ms,
600 samples × 2 rounds × 2 processes; SCALE = SEGMENTSxRINGS of the
deformed sphere):

| Mesh | Triangles | Unseeded CPU / GPU route | Seeded CPU / GPU route |
|---|---|---|---|
| 32x16 | 960 | **0.0182** / 0.1272 | **0.0456** / 0.2045 |
| 64x32 | 3,968 | **0.0750** / 0.1236 | **0.2524** / 0.2889 |
| 96x48 | 9,024 | 0.1613 / **0.1290** | 0.9453 / **0.3594** |
| 128x64 | 16,128 | 0.2076 / **0.1340** | 1.5073 / **0.4395** |
| 160x96 (Medium) | 30,400 | 0.3622 / **0.1593** | 2.9490 / **0.5451** |

The route crosses over between 3,968 and 9,024 triangles in both modes, so
the 4,096 cutoff keeps it only where it is faster.

**Unseeded x1, same holds** (`seg-x1-a`: MeshLib, base and new alternate
at Small and Medium, two processes each, both lane orders. `seg-x1-b`:
Huge and Giant, new only, because no code on those paths changed. Each
cell gives the median of the round medians and the worst round p95; ML/x
is MeshLib's median over the lane's):

| Size | Lane | Build | One-hit ms | med / p95 ms | n per round x rounds | ML/x |
|---|---|---|---|---|---|---|
| Small x1 | MeshLib 3.2.0.29 | - | 1.695 | 0.03785 / 0.0731 | 600 x 2 | 1 |
| Small x1 | `cpu-only` (CPU) | base | 0.1603 | 0.1445 / 0.2423 | 600 x 4 | 0.26x |
| Small x1 | `cpu-only` (CPU) | **new** | 0.1592 | 0.1442 / 0.155 | 600 x 4 | 0.26x |
| Small x1 | `cpu-partition` (CPU) | base | 0.0304 | 0.0182 / 0.0233 | 600 x 4 | **2.08x** |
| Small x1 | `cpu-partition` (CPU) | **new** | 0.0306 | 0.018 / 0.0214 | 600 x 4 | **2.10x** |
| Small x1 | `gpu-cpu` (GPU->CPU) | base | 0.1564 | 0.1252 / 0.1407 | 600 x 4 | 0.30x |
| Small x1 | `gpu-cpu` (GPU->CPU) | **new, CPU route** (default) | 0.1087 | 0.01805 / 0.0185 | 600 x 4 | **2.10x** |
| Small x1 | `gpu-only` (GPU preview) | base | 0.8568 | 0.1116 / 0.1239 | 600 x 4 | 0.34x |
| Small x1 | `gpu-only` (GPU preview) | **new** | 0.8938 | 0.113 / 0.1299 | 600 x 4 | 0.33x |
| Medium x1 | MeshLib 3.2.0.29 | - | 0.6866 | 0.3338 / 0.4293 | 600 x 2 | 1 |
| Medium x1 | `cpu-only` (CPU) | base | 6.025 | 5.597 / 6.582 | 99 x 4 | 0.06x |
| Medium x1 | `cpu-only` (CPU) | **new** | 5.329 | 5.489 / 7.778 | 99 x 4 | 0.06x |
| Medium x1 | `cpu-partition` (CPU) | base | 0.4079 | 0.327 / 0.4904 | 600 x 4 | **1.02x** |
| Medium x1 | `cpu-partition` (CPU) | **new** | 0.5457 | 0.3258 / 0.4693 | 600 x 4 | **1.02x** |
| Medium x1 | `gpu-cpu` (GPU->CPU) | base | 0.1809 | 0.1524 / 0.1845 | 600 x 4 | **2.19x** |
| Medium x1 | `gpu-cpu` (GPU->CPU) | **new** | 0.1848 | 0.1547 / 0.1826 | 600 x 4 | **2.16x** |
| Medium x1 | `gpu-only` (GPU preview) | base | 0.956 | 0.129 / 0.1514 | 600 x 4 | **2.59x** |
| Medium x1 | `gpu-only` (GPU preview) | **new** | 0.971 | 0.1258 / 0.149 | 600 x 4 | **2.65x** |
| Huge x1 | MeshLib 3.2.0.29 | - | 7.041 | 6.479 / 8.158 | 300 x 2 | 1 |
| Huge x1 | `cpu-only` (CPU) | **new** | 54.57 | 60.85 / 75.95 | 10 x 4 | 0.11x |
| Huge x1 | `cpu-partition` (CPU) | **new** | 4.044 | 3.316 / 5.655 | 300 x 4 | **1.95x** |
| Huge x1 | `gpu-cpu` (GPU->CPU) | **new** | 1.005 | 1.058 / 1.371 | 300 x 4 | **6.13x** |
| Huge x1 | `gpu-only` (GPU preview) | **new** | 4.549 | 0.4425 / 0.5118 | 300 x 4 | **14.64x** |
| Giant x1 | MeshLib 3.2.0.29 | - | 40.93 | 38.01 / 41.06 | 200 x 2 | 1 |
| Giant x1 | `cpu-only` (CPU) | **new** | 294.7 | 352 / 376 | 4 x 4 | 0.11x |
| Giant x1 | `cpu-partition` (CPU) | **new** | 17.26 | 14.48 / 18.03 | 200 x 4 | **2.63x** |
| Giant x1 | `gpu-cpu` (GPU->CPU) | **new** | 3.01 | 3.308 / 4.996 | 200 x 4 | **11.49x** |
| Giant x1 | `gpu-only` (GPU preview) | **new** | 55.2 | 1.02 / 1.136 | 200 x 4 | **37.25x** |

**Result.** Small `gpu-cpu` goes from 0.125 to 0.018 ms (6.9×) and turns
from 0.30× to **2.10×** MeshLib. From Medium up the GPU route is unchanged:

- `gpu-cpu`: 2.16×, 6.1× and 11.5× MeshLib (Medium, Huge, Giant);
- `gpu-only`: 2.65×, 14.6× and 37×.

At Small the routed GPU->CPU call (0.018 ms) is faster than the GPU preview
(0.113 ms). That call is a CPU call, as in the components and adjacency
host route.

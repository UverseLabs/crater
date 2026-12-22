# GPU-resident graph geodesic distances

"Exact" in this document means *bit-identical to the CPU graph field* of the
`Edge` / `TriangleSteiner` modes (shortest paths on the edge graph or the
Steiner graph, upper bounds of the true surface distance). The exact
polyhedral surface distance is `GeodesicMode::Exact`, CPU-only:
see [EXACT_GEODESIC.md](EXACT_GEODESIC.md).

`GpuMeshDevice::prepare_geodesic(&SurfaceGeodesic)` /
`prepare_geodesic_group(&[&SurfaceGeodesic])` (module `gpu_geodesic`,
shader `gpu_geodesic.wgsl`) compute the multi-source field of
`SurfaceGeodesic::distances` on the GPU: the **same f64 distance bits,
nearest source and predecessor** for every graph node, both graph modes
(`Edge`, `TriangleSteiner`), every policy; `Exact` is refused with
`UnsupportedExactGeodesic`. The output stays resident (`distances_buffer`, `labels_buffer`);
the GPU->CPU emit APIs are `download` / `download_members` (whole
`GeodesicField`: distance, nearest source, predecessor; 16 bytes per node),
`download_vertex_distances` (8 bytes per vertex), the one-round-trip
`distances_to_host` / `distances_to_host_members`, and the pipelined
`submit_to_host_members` / `receive_to_host` (several calls in flight; see
"2026-11-08 (wave 10)"; since wave 12 objects of 4096..=65536 nodes emit
only the predecessor tree there and rebuild the field on the host).

**Algorithm.** Integer emulation of binary64 round-to-nearest-even addition
(bit-exact, tested on 1M random and edge-case pairs). Nodes are grouped in
blocks of 256 grown breadth-first from Morton-ordered seeds; an active block
recomputes its (distance, source) labels in workgroup memory until locally
stable (full + incremental rounds, f32 pre-filter, at most `INNER_ROUNDS` =
48 rounds, an override constant), writes `pending`, and `publish` copies it
so no label is read while written. Each node's edges into its own block come
first, so a local round walks one edge list with one f64 addition. A node
with more than 32 neighbors (e.g. UV-sphere poles: 160 at Medium, 1152 at
Giant) gets a block of its own whose workgroup reduces all its offers in one
stable pass, instead of one invocation walking them serially in every round.
Delta stepping (THETA += 64 mean edge lengths when quiet) limits rework.
Graphs of at least 2048 blocks dispatch `relax`/`publish` only over the list
of active blocks (indirect dispatch; the first activation of a block appends
it); smaller graphs launch every block and test its flag, because wgpu's
indirect-dispatch validation adds a dispatch and barriers per indirect call.
The predecessor is the tight same-source neighbor with the smallest
(distance, index), which equals the CPU's first relaxation unless an
equal-distance tight edge exists (zero-length/absorbed edges); that case,
overflow, or the iteration cap falls back to an exact CPU field uploaded into
the same buffers (`GpuGeodesicStats::cpu_finish`).

Tests: `tests/gpu_geodesic.rs` (bit-exact vs CPU on spheres, UV poles, unit
grid with exact ties, a hub chain with adjacent high-degree nodes beyond the
heavy-block cap, Steiner mode, components, zero-length edges, junction,
degenerate/extreme fixtures, groups and members; continuation submissions,
one local round, listed dispatch on a small graph, the iteration cap, an
absorbed edge, 12 random jittered grids at scales 1e-30..1e30; also with
`CRATER_GPU_LIMITS=webgpu-default` and `CRATER_GEODESIC_LISTED=1`),
`tests/gpu_geodesic_dx12.rs` (FXC compile of every entry point within a 20 s
budget). FXC compile of `relax` is still 7-11 s depending on machine load:
an interleaved repeat after the merge measured 11.4 / 10.1 s for the
current shader against 11.3 / 11.6 s for the earlier register-cache round
loop, so the single-addition round loop (277fa76) did not cut it
materially (the 11 -> 7 s in that commit message compared runs under
different load). Bisecting found no dominant part (without the round loop
~5 s); a browser on Windows would stall that long on first
`prepare_geodesic` (open).

## Three-lane matrix (2026-11-07, commit a8c519f)

`geodesic-gpu-screen SCALE COPIES SAMPLES 4 cpu-only,gpu-only,gpu-download,gpu-cpu`
(deformed UV spheres, 4 sources spread over the index range, COPIES graphs
as members of one prepared object; samples 200/200/60/12 at x1 and
200/100/12/5 at x10; both lane orders, the table takes the order with the
lower median for every lane; one-hit is the first call of the first order,
after the other lanes of that order, so it includes clock ramp-up and the
first call's iteration-count guess). RTX 4090 at PCIe Gen1 x16 (~3.3 GB/s
readback), Ryzen 9 7950X shared with other agents' builds (CPU lanes are
noisy). Raw JSON: `results/2026-11-07-windows-geodesic-a8c519f/`.
Every GPU lane's last call was checked bit for bit against the CPU field.
The run is on the merge of the new base (a8c519f, Vulkan-first device
request); the GPU code is that of 5edf426.

Tail spikes of 6-8 ms hit every GPU lane of Small x1 / Medium x1 (and
Small x10's gpu-cpu p99) in this run, and the CPU lane of Huge x10 in the
pre-merge run of the same code (`results/2026-11-07-windows-geodesic-5edf426/`,
kept as raw evidence) while other agents shared the machine. The pre-merge
run's tails for those cells, for comparison (median / p95 / p99 ms):

| Cell | gpu-only | gpu-cpu | cpu-only |
|---|---|---|---|
| Small x1 | 0.345 / 0.420 / 0.501 | 0.313 / 0.355 / 0.445 | 0.016 / 0.023 / 0.023 |
| Medium x1 | 0.578 / 0.648 / 0.738 | 0.670 / 0.773 / 0.868 | 1.278 / 1.889 / 2.389 |
| Small x10 | 0.434 / 0.538 / 0.652 | 0.472 / 0.490 / 0.555 | 0.241 / 0.449 / 0.553 |

Lanes:

1. `gpu-only` (GPU preview): `distances_resident` + `wait`; the field stays
   in `distances_buffer` / `labels_buffer`, the clock stops when the 16-byte
   status says the exact field is complete.
2. `gpu-cpu` (GPU->CPU): `distances_to_host_members`, every call emits the
   whole `GeodesicField` per member (f64 distance, nearest source,
   predecessor: 16 bytes per node) into host memory inside the clock; the
   copy rides in the compute submission (one round trip). Calls run back to
   back without pipelining; "mean (sustained)" is the mean per-call time of
   that stream. The two-round-trip path (`distances_resident` then
   `download_members`) is listed for comparison.
3. `cpu-only`: `SurfaceGeodesic::distances` per member (single thread per
   field, members one after another), result in host memory.

MeshLib: `meshlib_geodesic_field_bench` (`EdgePathsBuilder` with
`edgeLengthMetric`, grown until every vertex is settled, f32 metric, same
SFP mesh and sources, every copy prepared once), the faster of two runs.
Trueform has no geodesic field, so MeshLib is the competitor. Its mesh
files are the screen's sixth argument (`EXPORT.sfp`, the same deformed
spheres; not committed, 57 MB), its JSON is `meshlib-<scale>-x<copies>-{a,b}.json`.


### x1 (ms; 4 sources; ratios are median and p99 of the reference over the lane)

| Scale | Lane | one-hit | median | p95 | p99 | mean (sustained) | CPU-only / lane | MeshLib / lane |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| small (482 v) | 3 `cpu-only` (BoolCompute CPU) | 0.054 | 0.022 | 0.026 | 0.034 | 0.021 |  |  |
| small (482 v) | MeshLib EdgePathsBuilder (CPU, f32) | 0.216 | 0.056 | 0.060 | 0.066 | - |  |  |
| small (482 v) | 1 `gpu-only` (resident, fence) | 1.633 | 0.365 | 6.361 | 6.989 | 0.865 | 0.1x / 0.0x | 0.2x / 0.0x |
| small (482 v) | 2 `gpu-cpu` (`distances_to_host`, full field to host) | 0.389 | 0.380 | 6.571 | 7.416 | 0.885 | 0.1x / 0.0x | 0.1x / 0.0x |
| small (482 v) | (2) `gpu-cpu` via resident + `download_members` (two round trips) | 0.507 | 0.456 | 7.229 | 14.3 | 1.136 | 0.0x / 0.0x | 0.1x / 0.0x |
| small | GPU stats | 4 rounds, 7 block relaxations, CPU finish False | | | | | | |
| medium (15202 v) | 3 `cpu-only` (BoolCompute CPU) | 4.208 | 1.908 | 4.025 | 4.627 | 2.310 |  |  |
| medium (15202 v) | MeshLib EdgePathsBuilder (CPU, f32) | 5.586 | 5.292 | 8.358 | 9.753 | - |  |  |
| medium (15202 v) | 1 `gpu-only` (resident, fence) | 12.8 | 0.643 | 7.542 | 7.998 | 1.340 | 3.0x / 0.6x | 8.2x / 1.2x |
| medium (15202 v) | 2 `gpu-cpu` (`distances_to_host`, full field to host) | 0.724 | 0.789 | 7.839 | 8.795 | 1.749 | 2.4x / 0.5x | 6.7x / 1.1x |
| medium (15202 v) | (2) `gpu-cpu` via resident + `download_members` (two round trips) | 0.816 | 0.936 | 8.104 | 17.2 | 1.965 | 2.0x / 0.3x | 5.7x / 0.6x |
| medium | GPU stats | 9 rounds, 311 block relaxations, CPU finish False | | | | | | |
| huge (261634 v) | 3 `cpu-only` (BoolCompute CPU) | 90.1 | 89.8 | 109.8 | 118.0 | 91.4 |  |  |
| huge (261634 v) | MeshLib EdgePathsBuilder (CPU, f32) | 175.7 | 171.6 | 231.3 | 269.5 | - |  |  |
| huge (261634 v) | 1 `gpu-only` (resident, fence) | 5.475 | 3.888 | 9.961 | 11.4 | 5.688 | 23.1x / 10.3x | 44.1x / 23.6x |
| huge (261634 v) | 2 `gpu-cpu` (`distances_to_host`, full field to host) | 6.164 | 6.637 | 11.2 | 15.7 | 7.650 | 13.5x / 7.5x | 25.9x / 17.1x |
| huge (261634 v) | (2) `gpu-cpu` via resident + `download_members` (two round trips) | 7.830 | 8.667 | 17.4 | 21.4 | 10.7 | 10.4x / 5.5x | 19.8x / 12.6x |
| huge | GPU stats | 56 rounds, 7437 block relaxations, CPU finish False | | | | | | |
| giant (1325954 v) | 3 `cpu-only` (BoolCompute CPU) | 554.4 | 532.3 | 654.4 | 654.4 | 532.6 |  |  |
| giant (1325954 v) | MeshLib EdgePathsBuilder (CPU, f32) | 1833.6 | 1962.5 | 2049.6 | 2049.6 | - |  |  |
| giant (1325954 v) | 1 `gpu-only` (resident, fence) | 76.6 | 11.3 | 12.2 | 12.2 | 11.4 | 47.0x / 53.7x | 173.2x / 168.1x |
| giant (1325954 v) | 2 `gpu-cpu` (`distances_to_host`, full field to host) | 23.4 | 24.1 | 25.0 | 25.0 | 24.2 | 22.1x / 26.2x | 81.5x / 82.1x |
| giant (1325954 v) | (2) `gpu-cpu` via resident + `download_members` (two round trips) | 27.8 | 28.0 | 30.2 | 30.2 | 28.4 | 19.0x / 21.7x | 70.0x / 68.0x |
| giant | GPU stats | 138 rounds, 39068 block relaxations, CPU finish False | | | | | | |

### x10 (ms; 4 sources; ratios are median and p99 of the reference over the lane)

| Scale | Lane | one-hit | median | p95 | p99 | mean (sustained) | CPU-only / lane | MeshLib / lane |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| small (482 v) | 3 `cpu-only` (BoolCompute CPU) | 0.402 | 0.175 | 0.264 | 0.460 | 0.201 |  |  |
| small (482 v) | MeshLib EdgePathsBuilder (CPU, f32) | 1.394 | 0.601 | 0.931 | 1.237 | - |  |  |
| small (482 v) | 1 `gpu-only` (resident, fence) | 1.539 | 0.433 | 0.621 | 0.967 | 0.546 | 0.4x / 0.5x | 1.4x / 1.3x |
| small (482 v) | 2 `gpu-cpu` (`distances_to_host`, full field to host) | 0.507 | 0.472 | 0.662 | 6.755 | 0.713 | 0.4x / 0.1x | 1.3x / 0.2x |
| small (482 v) | (2) `gpu-cpu` via resident + `download_members` (two round trips) | 0.644 | 0.569 | 1.565 | 7.902 | 0.991 | 0.3x / 0.1x | 1.1x / 0.2x |
| small | GPU stats | 5 rounds, 79 block relaxations, CPU finish False | | | | | | |
| medium (15202 v) | 3 `cpu-only` (BoolCompute CPU) | 29.6 | 35.1 | 44.1 | 48.6 | 35.7 |  |  |
| medium (15202 v) | MeshLib EdgePathsBuilder (CPU, f32) | 61.1 | 53.7 | 65.4 | 66.2 | - |  |  |
| medium (15202 v) | 1 `gpu-only` (resident, fence) | 6.523 | 0.760 | 0.859 | 0.894 | 0.777 | 46.1x / 54.4x | 70.7x / 74.0x |
| medium (15202 v) | 2 `gpu-cpu` (`distances_to_host`, full field to host) | 3.298 | 2.210 | 3.017 | 3.556 | 2.412 | 15.9x / 13.7x | 24.3x / 18.6x |
| medium (15202 v) | (2) `gpu-cpu` via resident + `download_members` (two round trips) | 4.338 | 2.832 | 3.696 | 3.899 | 2.966 | 12.4x / 12.5x | 19.0x / 17.0x |
| medium | GPU stats | 10 rounds, 3068 block relaxations, CPU finish False | | | | | | |
| huge (261634 v) | 3 `cpu-only` (BoolCompute CPU) | 737.0 | 699.8 | 831.0 | 831.0 | 730.4 |  |  |
| huge (261634 v) | MeshLib EdgePathsBuilder (CPU, f32) | 1893.8 | 1768.2 | 1994.7 | 1994.7 | - |  |  |
| huge (261634 v) | 1 `gpu-only` (resident, fence) | 148.4 | 11.8 | 12.0 | 12.0 | 11.8 | 59.5x / 69.0x | 150.4x / 165.7x |
| huge (261634 v) | 2 `gpu-cpu` (`distances_to_host`, full field to host) | 35.7 | 36.1 | 37.9 | 37.9 | 36.1 | 19.4x / 21.9x | 49.0x / 52.6x |
| huge (261634 v) | (2) `gpu-cpu` via resident + `download_members` (two round trips) | 44.9 | 46.1 | 51.6 | 51.6 | 47.4 | 15.2x / 16.1x | 38.3x / 38.7x |
| huge | GPU stats | 56 rounds, 74370 block relaxations, CPU finish False | | | | | | |
| giant (1325954 v) | 3 `cpu-only` (BoolCompute CPU) | 4146.8 | 4459.7 | 4672.3 | 4672.3 | 4352.6 |  |  |
| giant (1325954 v) | MeshLib EdgePathsBuilder (CPU, f32) | 16233.2 | 16666.0 | 18650.0 | 18650.0 | - |  |  |
| giant (1325954 v) | 1 `gpu-only` (resident, fence) | 464.3 | 56.4 | 57.4 | 57.4 | 56.7 | 79.0x / 81.3x | 295.4x / 324.7x |
| giant (1325954 v) | 2 `gpu-cpu` (`distances_to_host`, full field to host) | 178.4 | 170.1 | 222.0 | 222.0 | 182.7 | 26.2x / 21.0x | 98.0x / 84.0x |
| giant (1325954 v) | (2) `gpu-cpu` via resident + `download_members` (two round trips) | 217.0 | 221.0 | 230.4 | 230.4 | 222.2 | 20.2x / 20.3x | 75.4x / 80.9x |
| giant | GPU stats | 141 rounds, 391290 block relaxations, CPU finish False | | | | | | |

## Verdict

Judged on lane 2 (`gpu-cpu`, the host-facing emit) median against
`cpu-only`:

| Cell | gpu-cpu / cpu-only | gpu-only / cpu-only | 5x |
|---|---:|---:|---|
| Small x1 | 0.1x | 0.1x | no |
| Medium x1 | 2.4x | 3.0x | no |
| Huge x1 | 13.5x | 23.1x | yes |
| Giant x1 | 22.1x | 47.0x | yes |
| Small x10 | 0.4x | 0.4x | no |
| Medium x10 | 15.9x | 46.1x | yes |
| Huge x10 | 19.4x | 59.5x | yes |
| Giant x10 | 26.2x | 79.0x | yes |

- **Small x1 / x10** (482 vertices, 2 blocks): the GPU loses. The CPU
  field takes ~0.02 ms; one GPU call is a submission, 4-5 dependent
  relax/publish rounds and a fence/map round trip, ~0.3 ms however little
  work there is. Latency-bound by construction (accepted limit).
- **Medium x1** (15k vertices, 60 blocks): 2.4x (gpu-only 3.0x). Nine
  dependent rounds of block relaxation (each up to 48 local rounds with
  barriers) plus the same ~0.3 ms round trip; the whole GPU call is
  0.6-0.8 ms against a 1.3-1.9 ms CPU Dijkstra (the two runs). Ten members
  (x10) fill the GPU and clear 5x.
- **Huge / Giant**: lane 2 is dominated by the readback of 16 bytes per
  node over the Gen1 link (Giant: 21 MB, ~6.5 ms) plus building the
  `GeodesicField` vectors; lane 1 shows the compute alone.
- **vs MeshLib** (`EdgePathsBuilder`, f32): our CPU fallback is already
  2-4x faster than MeshLib from Medium up; both GPU lanes beat MeshLib from
  Medium up and lose at Small x1.

## How it got here (A/B pairs, median ms, same lock hold, 4 sources)

| Change (commit) | Medium x1 | Huge x1 | Giant x1 | x10 |
|---|---:|---:|---:|---|
| Wave-1 tip (f7c8542), per the old doc | 2.6 | 8.8 | 34 | - |
| Heavy-node blocks (16d8795) | 3.6-8.0 -> 0.62 | ~11 -> ~6.5 | ~37 -> ~17 | - |
| Listed active blocks, >= 2048 blocks (9cd0f76) | unchanged (per-block) | unchanged (per-block; listed at 1027 blocks was 4.3 -> 4.8) | 14.2 -> 12.3 | Giant x10 ~95 -> 40, Huge x10 11.5 -> 9.3 |
| Inside-first edges, override round bound (277fa76) | 0.60 -> 0.58 | ~5.2 -> 3.7 | ~11.9 -> ~11.5 | - |
| One-round-trip emit (5edf426), lane 2 vs two trips | 0.73 -> 0.67 | 7.0 -> 6.2 | 28.6 -> 25.0 | Giant x10 240 -> 177 |

The wave-1 numbers were dominated by the UV-sphere poles: one invocation
walked 160 (Medium) to 1152 (Giant) edges serially in each of up to 48
local rounds, so one block set the latency of every round.

Rejected (measured, reverted or not adopted): ping-pong shared labels with
one barrier per local round (a test field differed under the default
configuration and FXC compile of `relax` rose to ~30 s); indirect dispatch
below 2048 blocks (wgpu's indirect validation costs a dispatch and two
barriers per call); `INNER_ROUNDS` 16/24/96 and THETA steps of 32/128/256
mean edges after the heavy-node change (within noise; 64/48 kept).

## 2026-11-08 (wave 10): pipelined lane 2 (`gpu-w10/geodesic`)

Target: Medium x1 lane 2 (2.4x in the scorecard; "lane 2 is not
pipelined"). Change: `GpuPreparedGeodesic::submit_to_host_members` /
`receive_to_host` keep several host emits in flight, one reusable readback
buffer per call holding the whole field (16 bytes per node) **and** the
16-byte status, read in one mapping. Call N's readback, map callback and
host decode overlap call N + 1's rounds. `distances_to_host_members` is now
submit + receive (one mapping instead of the status mapping followed by the
field mapping) and refuses to run while pipelined calls are in flight.
No shader change.

Exactness (bit-identical to `SurfaceGeodesic::distances`; the contract is
unchanged):

- Every call seeds its own sources in its own submission, and the readback
  copy is encoded in that submission, so later calls cannot overwrite an
  earlier call's copy (queue order). `queue.write_buffer` of the next
  call's sources lands before the next submission only.
- A call whose status says the rounds did not reach the fixpoint
  (`busy >= chunk`) is recomputed through the resident path (continuation
  submissions, iteration cap -> CPU finish), queued after the calls still in
  flight; a call the GPU flagged (equal-distance tight edge, overflow) is
  computed by the CPU and also uploaded into the resident buffers. A field
  readback larger than `max_buffer_size` is never created: that call runs
  through the resident path and `download_members`.
- `tests/gpu_geodesic.rs`: every `gpu_field` fixture (continuation with a
  two-round first chunk, one local round, listed dispatch, iteration cap,
  absorbed edge, the 12 random jittered grids at scales 1e-30..1e30 incl.
  Steiner mode) now also runs four pipelined calls with three in flight,
  alternating source sets, on a fresh object, so the first calls take the
  continuation / CPU-finish fallbacks while later calls are in flight; each
  field equals the CPU field bit for bit. Passed natively, with
  `CRATER_GPU_LIMITS=webgpu-default` and with
  `CRATER_GEODESIC_LISTED=1`.
- Every screen run below checked the last call of every GPU lane, and every
  drained call of the stream lane, against the CPU field bit for bit
  (no mismatch).

Screen lane `gpu-cpu-stream` (`GEODESIC_STREAM_DEPTH`, default 2): each
iteration submits one call and emits the oldest call's whole
`GeodesicField` into host memory, so a sample is the sustained time per
emitted call; its one-hit is the first call's own latency (submit to emit).
Raw JSON and hold logs: `results/2026-11-08-windows-geodesic/`.

### Medium x1 A/B (median ms, interleaved processes in the same lock hold)

The host was loaded by other agents' builds in every hold (CPU load gate
never got below 72% in `ab1` and `holdA` before the runs started; 38-96%
during them). `base` is 9bd7a8b0, `new` this branch; both lane orders per
process.

| Hold | base `gpu-cpu` | new `gpu-cpu` (one mapping) | new `gpu-cpu-stream` depth 2 | depth 3 | `cpu-only` (same hold) |
|---|---:|---:|---:|---:|---:|
| ab1 rep 1 | 0.703 / 0.655 | 0.668 / 0.674 | 0.466 / 0.466 | 0.466 / 0.466 | 1.47-1.59 |
| ab1 rep 2 | 0.682 / 1.002 | 0.677 / 0.675 | 0.467 / 0.466 | 0.467 / 0.466 | 1.43-2.30 |
| holdA | 0.630 / 0.632 | 0.600 / 0.625 | 0.467 / 0.466 | - | 1.13-1.16 |

The pipelined emit is 1.35-1.45x faster per call than the base lane 2
(p99 0.54-0.76 ms against 0.83-6.75 ms) and reproduces to the microsecond
at depth 2 and 3: it is GPU-bound. The one-mapping change alone is within
noise (-1% to -5% on the medians); it is kept as part of the ring (the
status rides in the field readback), not claimed as a gain.

### Matrix (same holds, 4 sources)

Holds `holdA` (Small, Medium), `holdB` (Huge), `holdC` (Giant), each base
binary run interleaved right after the new one. Samples per process: 600
(S x1, M x1, S x10), 100 (M x10: the p99 is the second largest sample),
60 (H x1), 12 (H x10, G x1), 5 (G x10): below 100 samples the p99 is the
**max**. Rounds: both lane orders, the table takes the order with the lower
median for every lane; one-hit is the first call of the first order.
MeshLib is the `a8c519f` run above (same fixtures). The Giant x10
`cpu-only` row is also the `a8c519f` run (4.4 s per call does not fit a
3-minute hold); every other CPU row is from the same process as the new
GPU lanes. Ratios: median and p99 of the reference over the lane.

#### x1

| Scale | Lane | one-hit | median | p95 | p99 | mean (sustained) | CPU-only / lane | MeshLib / lane |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| small (482 v) | 3 `cpu-only` | 0.029 | 0.016 | 0.019 | 0.023 | 0.016 |  |  |
| small (482 v) | MeshLib EdgePathsBuilder (a8c519f) | 0.216 | 0.056 | 0.060 | 0.066 | - |  |  |
| small (482 v) | 1 `gpu-only` | 1.083 | 0.308 | 0.361 | 0.447 | 0.317 | 0.1x / 0.1x | 0.2x / 0.1x |
| small (482 v) | 2 `gpu-cpu` base (not pipelined) | 1.033 | 0.295 | 0.326 | 0.443 | 0.304 | 0.1x / 0.1x | 0.2x / 0.1x |
| small (482 v) | 2 `gpu-cpu` new (one mapping) | 0.406 | 0.304 | 0.344 | 0.422 | 0.313 | 0.1x / 0.1x | 0.2x / 0.2x |
| small (482 v) | **2 `gpu-cpu-stream` (pipelined)** | 0.337 | 0.208 | 0.251 | 0.319 | 0.212 | 0.1x / 0.1x | 0.3x / 0.2x |
| medium (15202 v) | 3 `cpu-only` | 1.208 | 1.128 | 1.351 | 1.851 | 1.165 |  |  |
| medium (15202 v) | MeshLib EdgePathsBuilder (a8c519f) | 5.586 | 5.292 | 8.358 | 9.753 | - |  |  |
| medium (15202 v) | 1 `gpu-only` | 1.530 | 0.513 | 0.580 | 0.674 | 0.524 | 2.2x / 2.7x | 10.3x / 14.5x |
| medium (15202 v) | 2 `gpu-cpu` base (not pipelined) | 1.697 | 0.630 | 0.721 | 5.321 | 0.711 | 1.8x / 0.3x | 8.4x / 1.8x |
| medium (15202 v) | 2 `gpu-cpu` new (one mapping) | 0.617 | 0.600 | 0.657 | 0.738 | 0.610 | 1.9x / 2.5x | 8.8x / 13.2x |
| medium (15202 v) | **2 `gpu-cpu-stream` (pipelined)** | 0.618 | 0.466 | 0.514 | 0.590 | 0.472 | 2.4x / 3.1x | 11.4x / 16.5x |
| huge (261634 v) | 3 `cpu-only` | 55.45 | 50.95 | 60.15 | 74.76 (max) | 52.18 |  |  |
| huge (261634 v) | MeshLib EdgePathsBuilder (a8c519f) | 175.7 | 171.6 | 231.3 | 269.5 | - |  |  |
| huge (261634 v) | 1 `gpu-only` | 14.73 | 3.282 | 3.409 | 3.534 (max) | 3.291 | 15.5x / 21.2x | 52.3x / 76.3x |
| huge (261634 v) | 2 `gpu-cpu` base (not pipelined) | 7.966 | 5.726 | 5.976 | 6.365 (max) | 5.752 | 8.9x / 11.7x | 30.0x / 42.3x |
| huge (261634 v) | 2 `gpu-cpu` new (one mapping) | 5.989 | 5.691 | 6.017 | 6.101 (max) | 5.701 | 9.0x / 12.3x | 30.2x / 44.2x |
| huge (261634 v) | **2 `gpu-cpu-stream` (pipelined)** | 5.739 | 4.067 | 4.610 | 4.842 (max) | 4.080 | 12.5x / 15.4x | 42.2x / 55.7x |
| giant (1325954 v) | 3 `cpu-only` | 324.7 | 339.5 | 387.6 | 387.6 (max) | 344.0 |  |  |
| giant (1325954 v) | MeshLib EdgePathsBuilder (a8c519f) | 1833.6 | 1962.5 | 2049.6 | 2049.6 | - |  |  |
| giant (1325954 v) | 1 `gpu-only` | 72.94 | 11.34 | 12.33 | 12.33 (max) | 11.56 | 29.9x / 31.4x | 173.1x / 166.2x |
| giant (1325954 v) | 2 `gpu-cpu` base (not pipelined) | 59.77 | 24.72 | 34.20 | 34.20 (max) | 25.70 | 13.7x / 11.3x | 79.4x / 59.9x |
| giant (1325954 v) | 2 `gpu-cpu` new (one mapping) | 22.31 | 22.03 | 22.80 | 22.80 (max) | 22.23 | 15.4x / 17.0x | 89.1x / 89.9x |
| giant (1325954 v) | **2 `gpu-cpu-stream` (pipelined)** | 22.15 | 15.59 | 16.42 | 16.42 (max) | 15.68 | 21.8x / 23.6x | 125.9x / 124.8x |

The Giant x1 `cpu-only` lane measured 339.5 ms in one order and 658.7 ms
in the other (load 99% during part of that hold); the table keeps the
lower one, so the Giant ratios are conservative.

#### x10

| Scale | Lane | one-hit | median | p95 | p99 | mean (sustained) | CPU-only / lane | MeshLib / lane |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| small (482 v) | 3 `cpu-only` | 0.419 | 0.168 | 0.178 | 0.220 | 0.171 |  |  |
| small (482 v) | MeshLib EdgePathsBuilder (a8c519f) | 1.394 | 0.601 | 0.931 | 1.237 | - |  |  |
| small (482 v) | 1 `gpu-only` | 1.245 | 0.368 | 0.397 | 0.419 | 0.372 | 0.5x / 0.5x | 1.6x / 3.0x |
| small (482 v) | 2 `gpu-cpu` base (not pipelined) | 1.273 | 0.404 | 0.497 | 0.628 | 0.426 | 0.4x / 0.4x | 1.5x / 2.0x |
| small (482 v) | 2 `gpu-cpu` new (one mapping) | 0.432 | 0.406 | 0.432 | 0.551 | 0.413 | 0.4x / 0.4x | 1.5x / 2.2x |
| small (482 v) | **2 `gpu-cpu-stream` (pipelined)** | 0.409 | 0.298 | 0.310 | 0.359 | 0.299 | 0.6x / 0.6x | 2.0x / 3.4x |
| medium (15202 v) | 3 `cpu-only` | 26.71 | 26.55 | 31.85 | 34.19 | 27.34 |  |  |
| medium (15202 v) | MeshLib EdgePathsBuilder (a8c519f) | 61.10 | 53.70 | 65.40 | 66.20 | - |  |  |
| medium (15202 v) | 1 `gpu-only` | 4.909 | 0.745 | 0.772 | 0.811 | 0.749 | 35.6x / 42.1x | 72.1x / 81.6x |
| medium (15202 v) | 2 `gpu-cpu` base (not pipelined) | 4.080 | 2.289 | 2.469 | 2.752 | 2.310 | 11.6x / 12.4x | 23.5x / 24.1x |
| medium (15202 v) | 2 `gpu-cpu` new (one mapping) | 5.579 | 1.769 | 2.428 | 2.539 | 2.004 | 15.0x / 13.5x | 30.4x / 26.1x |
| medium (15202 v) | **2 `gpu-cpu-stream` (pipelined)** | 2.280 | 1.340 | 1.844 | 1.880 | 1.287 | 19.8x / 18.2x | 40.1x / 35.2x |
| huge (261634 v) | 3 `cpu-only` | 546.6 | 546.6 | 650.5 | 650.5 (max) | 556.3 |  |  |
| huge (261634 v) | MeshLib EdgePathsBuilder (a8c519f) | 1893.8 | 1768.2 | 1994.7 | 1994.7 | - |  |  |
| huge (261634 v) | 1 `gpu-only` | 169.1 | 11.75 | 12.51 | 12.51 (max) | 11.92 | 46.5x / 52.0x | 150.4x / 159.5x |
| huge (261634 v) | 2 `gpu-cpu` base (not pipelined) | 117.2 | 47.95 | 70.10 | 70.10 (max) | 52.25 | 11.4x / 9.3x | 36.9x / 28.5x |
| huge (261634 v) | 2 `gpu-cpu` new (one mapping) | 39.01 | 36.68 | 38.89 | 38.89 (max) | 36.89 | 14.9x / 16.7x | 48.2x / 51.3x |
| huge (261634 v) | **2 `gpu-cpu-stream` (pipelined)** | 35.62 | 20.54 | 24.44 | 24.44 (max) | 21.02 | 26.6x / 26.6x | 86.1x / 81.6x |
| giant (1325954 v) | 3 `cpu-only` (a8c519f run) | 4146.8 | 4459.7 | 4672.3 | 4672.3 (max) | 4352.6 |  |  |
| giant (1325954 v) | MeshLib EdgePathsBuilder (a8c519f) | 16233.2 | 16666.0 | 18650.0 | 18650.0 | - |  |  |
| giant (1325954 v) | 1 `gpu-only` | 256.4 | 55.67 | 57.16 | 57.16 (max) | 55.89 | 80.1x / 81.7x | 299.4x / 326.3x |
| giant (1325954 v) | 2 `gpu-cpu` base (not pipelined) | 338.2 | 168.9 | 176.6 | 176.6 (max) | 170.1 | 26.4x / 26.5x | 98.7x / 105.6x |
| giant (1325954 v) | 2 `gpu-cpu` new (one mapping) | 191.6 | 177.5 | 184.0 | 184.0 (max) | 177.9 | 25.1x / 25.4x | 93.9x / 101.4x |
| giant (1325954 v) | **2 `gpu-cpu-stream` (pipelined)** | 174.2 | 109.1 | 123.5 | 123.5 (max) | 107.5 | 40.9x / 37.8x | 152.8x / 151.0x |

The base H x10 `gpu-cpu` median (47.95 ms, 61.7 ms in the other order)
ran during a load spike; the a8c519f run measured 36.1 ms for the same
code, in line with the new non-pipelined 36.7 ms. The pipelined gain at
H x10 is therefore ~1.8x (36 -> 20.5 ms), not 2.3x.

### Verdict after wave 10 (lane 2 = pipelined `gpu-cpu-stream`, median vs `cpu-only` of the same hold)

| Cell | before (scorecard) | after | 5x |
|---|---:|---:|---|
| Small x1 | 0.1x | 0.1x | no (latency-bound, accepted limit) |
| Medium x1 | 2.4x | 2.4x (1.128 ms CPU); 3.1-3.5x against the 1.43-1.63 ms CPU medians of `ab1` (one order there measured 2.30 ms) | no |
| Huge x1 | 13.5x | 12.5x (CPU 51 ms this hold vs 90 ms in a8c519f; GPU 6.6 -> 4.1 ms) | yes |
| Giant x1 | 22.1x | 21.8x (CPU 340 ms vs 532 ms in a8c519f; GPU 24.1 -> 15.6 ms) | yes |
| Small x10 | 0.4x | 0.6x | no |
| Medium x10 | 15.9x | 19.8x | yes |
| Huge x10 | 19.4x | 26.6x | yes |
| Giant x10 | 26.2x | 40.9x (a8c519f CPU) | yes |

Against MeshLib, the pipelined lane 2 wins from Medium up (11-153x) and
loses at Small (0.3x at x1, 2.0x win at x10).

**Medium x1 stays below 5x.** The stream is GPU-bound: 0.466 ms per call
at depth 2 and at depth 3, identical across three holds. That is the GPU
timeline of one call: 12 encoded relax/publish iterations (9 needed plus
the margin of `expected_iterations`) and the 243 KB field copy over the
Gen1 link (~74 us at ~3.3 GB/s). The host part (submit, map, decode)
is now hidden. 5x against a 1.1-1.6 ms CPU Dijkstra needs a 0.23-0.32 ms
GPU call, a 30-50% cut of the GPU rounds themselves.

Rejected or not adopted in this wave:

- Depth 3 instead of 2: identical (0.466 / 0.466 ms); default 2.
- The one-mapping non-pipelined emit: within noise (see the A/B), kept
  only as part of the ring design.

Ideas not tried (time): a compact label word (source index into the
sorted sources plus the predecessor's adjacency slot, 12 instead of 16
bytes per node, -25% copy); rebuilding the distances on the host from the
predecessor tree (`d(v) = d(pred) + w(pred, v)` is exactly the CPU's
relaxation, -50% copy, but adds host work per node); trimming the
iteration margin in a stream with fixed sources (3 of the 12 iterations
are empty launches).

## 2026-11-09 (wave 12): compact pipelined emit (`gpu-w12/geodesic`)

Target: Medium x1 lane 2 (GPU-bound at 0.466 ms per call; 5x needs
0.23-0.32 ms). The three untried steps of wave 10 were tried; one is kept.

**Kept: the compact pipelined emit.** `submit_to_host_members` on an object
of 4096..=65536 nodes (`COMPACT_EMIT_MIN_NODES` / `COMPACT_EMIT_MAX_NODES`)
reads back only the predecessor tree: a new `pack_predecessors` kernel packs
the predecessor word of every output node into the idle `pending` buffer
(4 instead of 16 bytes per node: 61 KB instead of 243 KB at Medium x1, ~55 us
less on the Gen1 link), and the host rebuilds distances and nearest sources
(`HostAdjacency::rebuild`, over a contiguous copy of the adjacency kept by
the prepared object only when the window applies) while the GPU runs the
next call. The synchronous `distances_to_host` and objects outside the window
keep the whole-field emit, and so do the resident buffers (`labels_buffer`
layout unchanged). The status readback, the round count and the
shader's relax/publish/finish are unchanged.

Exactness (the contract is unchanged: bit-identical to
`SurfaceGeodesic::distances`):

- `finish` accepts a predecessor `p` of node `v` only if `p` has the same
  nearest source and `d(p) + length(v -> p) == d(v)` in binary64 (otherwise,
  or on an equal-distance tight edge, the call is flagged and the CPU
  finishes it). So every unflagged field satisfies exactly the identities
  the host rebuild applies: sources get `0.0` and themselves, every other
  node with a predecessor gets `d(p) + length(v -> p)` (the same edge length
  bits, looked up in `v`'s sorted, deduplicated adjacency) and `p`'s source,
  every node without one is unreached (`+inf`, none). The rebuild is
  therefore the GPU field bit for bit, which is the CPU field. Flagged and
  unfinished calls take the existing CPU-finish / rerun paths before any
  rebuild.
- The rebuild verifies the tree (predecessor in range and a neighbor, no
  predecessor on a source, every chain ends at a source within `n` steps);
  an inconsistent tree (never expected) emits the CPU field and counts
  `host_rebuild_fallbacks()`.
- Tests (`tests/gpu_geodesic.rs`): every `gpu_field` fixture (continuation,
  one local round, listed dispatch, iteration cap, absorbed edge, the 12
  random jittered grids at scales 1e-30..1e30 incl. Steiner mode) now runs
  the pipelined calls in **both** emit formats (window forced to all sizes /
  none) and asserts `host_rebuild_fallbacks() == 0`; a new block emits four
  pipelined calls plus one synchronous call on the four-member object
  (members incl. Steiner mode, different source sets per member) in both
  formats. Passed natively, with `CRATER_GPU_LIMITS=webgpu-default` and
  with `CRATER_GEODESIC_LISTED=1`; `tests/gpu_geodesic_dx12.rs` now also
  compiles `pack_predecessors` through FXC (18.6 ms; `relax` 5.3 s).
- Every screen run below checked every drained stream call and the last
  call of every other GPU lane against the CPU field bit for bit (no
  mismatch).
- Sizes: the pack dispatch and the readback size are `node_count * 4` /
  `* 16` bytes; `node_count` is bounded by the label binding check
  (`slot_count * 16 <= max_storage_buffer_binding_size`), so these fit in a
  wasm32 `usize`; a readback larger than `max_buffer_size` still takes the
  resident path.

### Same-hold A/B (`base` = 6141a9e9, `new` = this branch; median / p95 / p99 ms)

Holds `hold3` (Small, Medium; 600 samples except M x10: 100, p99 = second
largest) and `hold4` (Huge 60, Giant x1 12, Giant x10 5 samples: p99 =
**max**; plus a Medium x10 repeat with identical lanes, `m10b`), each base
process interleaved with the new one. CPU-load gate: the 30-s means before
the holds were 48-77% (other agents' builds; never below 20% within 3
minutes), 2-99% per run (`hold.log`). Medium x1 was repeated (`r1`, `r2`).

| Cell | lane | base | new | change |
|---|---|---:|---:|---:|
| Medium x1 r1 | 2 `gpu-cpu-stream` | 0.466 / 0.476 / 0.510 | **0.421 / 0.435 / 0.464** | -9.7% median |
| Medium x1 r2 | 2 `gpu-cpu-stream` | 0.466 / 0.484 / 0.520 | **0.422 / 0.439 / 0.506** | -9.4% median |
| Medium x1 r1 / r2 | 2 one-hit (first call) | 0.610 / 0.635 | 1.226 / 1.121 | the first call's host rebuild is not hidden (0.78 ms with the CSR rebuild, `hold5`) |
| Medium x1 r1 / r2 | 1 `gpu-only` | 0.490 / 0.491 | 0.494 / 0.499 | unchanged path |
| Medium x1 r1 / r2 | 2 `gpu-cpu` (sync) | 0.589 / 0.578 | 0.582 / 0.590 | unchanged path (whole field) |
| Small x1 (482 nodes, below the window) | 2 stream | 0.209 / 0.216 / 0.236 | 0.209 / 0.216 / 0.242 | unchanged path |
| Small x10 (4820 nodes, compact) | 2 stream | 0.298 / 0.315 / 0.349 | 0.293 / 0.302 / 0.321 | -2% (noise level) |
| Medium x10 (152k, above) | 2 stream (`m10b`) | 1.191 / 1.410 / 2.054 | 1.203 / 1.394 / 2.099 | unchanged path |
| Huge x1 | 2 stream | 4.383 / 8.307 / 11.00 | 4.104 / 4.428 / 4.620 | unchanged path (base hit a load spike) |
| Giant x1 | 2 stream | 15.80 / 17.12 / 17.12 | 15.97 / 16.54 / 16.54 | unchanged path |
| Giant x10 | 2 stream | 111.9 / 119.2 / 119.2 | 112.8 / 115.3 / 115.3 | unchanged path |

Earlier hold `hold1` (compact emit for every size, plus the round trim
below) reproduced the Medium x1 gain (0.467 / 0.468 -> 0.419 / 0.419 ms) and
showed where the compact emit loses (see "Rejected").

**CSR host rebuild** (`hold5`, same hold, `prev` = ec6b5fc3 whose rebuild
walked `SurfaceGeodesic`'s per-node adjacency vectors with a binary search
and `Option` arrays; `csr` = the final branch: one contiguous
offsets/targets/lengths copy, `u32` working arrays, a linear scan of the
node's ~6 edges). Medium x1 stream median unchanged (0.422 / 0.423 ->
0.422 / 0.422 ms; it was hidden already), one-hit 1.168 / 1.214 -> 0.783 /
0.782 ms. The rebuild costs ~16 instead of ~45 ns per node out of cache,
still too slow to widen the window: with the window forced open, Medium x10
stream 1.313 -> 2.540 ms and Huge x1 4.093 -> 5.195 ms (same hold). Small
x10 (compact): 0.292 -> 0.293 ms.

### Matrix after wave 12 (new; ratios median / p95 / p99 of the reference over the lane)

`cpu-only` is the same hold's new process (M x10: `hold3`; H x10: `hold2`;
G x10: the a8c519f run, 4.4 s per call does not fit a hold). Huge x10 was
not re-run with the final binary: its path is byte-for-byte the base path
(whole-field emit, unchanged rounds), so the `hold2` base row is shown.
MeshLib is the a8c519f run (same fixtures).

| Cell | lane | one-hit | median | p95 | p99 | CPU-only / lane | MeshLib / lane |
|---|---|---:|---:|---:|---:|---:|---:|
| Small x1 | 3 `cpu-only` | 0.027 | 0.016 | 0.018 | 0.022 | | |
| Small x1 | 1 `gpu-only` | 1.059 | 0.289 | 0.305 | 0.326 | 0.1x / 0.1x / 0.1x | 0.2x / 0.2x / 0.2x |
| Small x1 | 2 `gpu-cpu-stream` | 0.315 | 0.209 | 0.216 | 0.242 | 0.1x / 0.1x / 0.1x | 0.3x / 0.3x / 0.3x |
| Medium x1 (hold5 `csr-m1-r1`) | 3 `cpu-only` | 2.274 | 1.066 | 1.231 | 1.415 | | |
| Medium x1 (hold5) | 1 `gpu-only` | 1.464 | 0.494 | 0.518 | 0.618 | 2.2x / 2.4x / 2.3x | 10.7x / 16.1x / 15.8x |
| Medium x1 (hold5) | **2 `gpu-cpu-stream`** | 0.783 | **0.422** | 0.453 | 0.643 | **2.5x** / 2.7x / 2.2x | 12.5x / 18.5x / 15.2x |
| Huge x1 | 3 `cpu-only` | 66.08 | 52.86 | 63.13 | 64.79 (max) | | |
| Huge x1 | 1 `gpu-only` | 7.676 | 3.219 | 3.386 | 3.839 (max) | 16.4x / 18.6x / 16.9x | 53.3x / 68.3x / 70.2x |
| Huge x1 | 2 `gpu-cpu-stream` | 5.859 | 4.104 | 4.428 | 4.620 (max) | 12.9x / 14.3x / 14.0x | 41.8x / 52.2x / 58.3x |
| Giant x1 | 3 `cpu-only` | 359.0 | 315.8 | 394.6 | 394.6 (max) | | |
| Giant x1 | 1 `gpu-only` | 76.09 | 11.19 | 11.37 | 11.37 (max) | 28.2x / 34.7x / 34.7x | 175.4x / 180.2x / 180.2x |
| Giant x1 | 2 `gpu-cpu-stream` | 21.85 | 15.97 | 16.54 | 16.54 (max) | 19.8x / 23.9x / 23.9x | 122.9x / 123.9x / 123.9x |
| Small x10 | 3 `cpu-only` | 0.477 | 0.160 | 0.171 | 0.195 | | |
| Small x10 | 1 `gpu-only` | 1.264 | 0.371 | 0.427 | 0.485 | 0.4x / 0.4x / 0.4x | 1.6x / 2.2x / 2.5x |
| Small x10 | 2 `gpu-cpu-stream` | 0.664 | 0.293 | 0.302 | 0.321 | 0.5x / 0.6x / 0.6x | 2.1x / 3.1x / 3.8x |
| Medium x10 | 3 `cpu-only` | 26.11 | 25.83 | 30.12 | 32.26 | | |
| Medium x10 | 1 `gpu-only` | 2.108 | 0.731 | 0.764 | 0.799 | 35.3x / 39.4x / 40.4x | 73.5x / 85.6x / 82.8x |
| Medium x10 | 2 `gpu-cpu-stream` | 2.490 | 1.203 | 1.394 | 2.099 | 21.5x / 21.6x / 15.4x | 44.6x / 46.9x / 31.5x |
| Huge x10 | 3 `cpu-only` (hold2) | 485.3 | 489.6 | 575.7 | 575.7 (max) | | |
| Huge x10 | 1 `gpu-only` (hold2 base) | 77.73 | 11.60 | 11.71 | 11.71 (max) | 42.2x / 49.2x / 49.2x | 152.5x / 170.3x / 170.3x |
| Huge x10 | 2 `gpu-cpu-stream` (hold2 base) | 34.50 | 22.40 | 27.54 | 27.54 (max) | 21.9x / 20.9x / 20.9x | 78.9x / 72.4x / 72.4x |
| Giant x10 | 3 `cpu-only` (a8c519f) | 4146.8 | 4459.7 | 4672.3 | 4672.3 | | |
| Giant x10 | 1 `gpu-only` | 351.6 | 55.93 | 58.11 | 58.11 (max) | 79.7x / 80.4x / 80.4x | 298.0x / 321.0x / 321.0x |
| Giant x10 | 2 `gpu-cpu-stream` | 166.7 | 112.8 | 115.3 | 115.3 (max) | 39.5x / 40.5x / 40.5x | 147.7x / 161.8x / 161.8x |

Medium x1 lane 2 is now 0.422 ms (2.5x the 1.05 ms CPU of this hold; 3.4-3.9x
against the 1.43-1.63 ms CPU medians of the wave-10 `ab1` hold) and still
misses 5x. What is left on the GPU timeline is the rounds themselves (9 busy
relax/publish rounds plus 3 empty rounds, each relax up to 48 local rounds
with barriers in 60 workgroups) and the 61 KB copy (~18 us). The `gpu-cpu`
non-pipelined lane and `gpu-only` are unchanged.

### Rejected in wave 12 (measured, reverted)

- **Ending a chunk without an empty round** (the next round's frozen block
  list, status word 10, is empty) with the margin cut from
  `busy + busy/8 + 2` to `busy + busy/8` (Medium x1: 10 instead of 12
  encoded rounds; a test pinned the exact boundary). Same hold `hold1`:
  Medium x1 stream 0.467 / 0.468 -> 0.463 / 0.461 ms, `gpu-only` 0.497 /
  0.503 -> 0.486 / 0.497; Huge x1 stream 4.06 -> 4.09 ms; Medium x10 1.35
  -> 1.27 ms (noisy). Within noise: empty rounds cost only their launches,
  so the trim was reverted (old criterion and margin back).
- **The compact emit at every size** (`hold1`, `hold2`): the single-threaded
  rebuild cost ~45 ns per node once the tree no longer fits in cache (~16
  ns with the CSR rebuild, still too much, see `hold5`), more than the GPU
  time per node it should hide. Medium x10 (152k nodes) stream
  1.35 -> 7.1 ms, Huge x1 4.06 -> 11.5 ms, Huge x10 22.4 -> 113.7 ms; Small x1
  (482 nodes) 0.209 -> 0.214 ms (the pack dispatch costs more than 6 KB of
  copy). Hence the 4096..=65536 window.
- **The compact emit in the synchronous `distances_to_host`**: the rebuild
  is not hidden there (Medium x1 `gpu-cpu` 0.588 / 0.590 -> 0.664 / 0.660
  ms in `hold1`), so the synchronous emit keeps the whole field.
- Not tried: a 12-byte label word (source index + adjacency slot): it saves
  only 25% of the copy (~18 us at Medium x1) where the predecessor-only
  emit already saves 75%; a 2-byte adjacency-slot word (another ~9 us).

Raw JSON, hold logs and command lists: `results/2026-11-09-windows-w12-geodesic/`
(`hold1`, `hold2`: compact at every size and the round trim, via
`CRATER_GEODESIC_COMPACT_NODES=0` for the whole-field variant `trim-*`;
`hold3`, `hold4`: ec6b5fc3, `new-*`, identical to the final branch except
the slower first-version rebuild; `hold5`: the CSR rebuild, `csr-*`).

## Open

- FXC (D3D12) compile of `relax` takes 7-11 s; the round loop is bounded
  by the `INNER_ROUNDS` override constant but the compile time did not drop
  materially (see above).
- Lane 2 is pipelined since wave 10 (`submit_to_host_members` /
  `receive_to_host`). Medium x1 is now GPU-bound at 0.466 ms per call
  (2.4-3.5x the CPU); fusing relax and publish (one dispatch per round)
  would save ~10-20% of a round, not the ~1.5-2x still missing. Wave 12
  cut the copied bytes for 4096..=65536-node objects (predecessor-only
  pipelined emit, host-rebuilt field): Medium x1 0.466 -> 0.422 ms (2.5x).
  The rest is the relax rounds themselves; a multi-threaded host rebuild
  (the CSR one costs ~16 ns per node) could widen the compact window.

# First-hit rays, gpu-cpu lane: one-submission owned emit (2026-11-16, wave 15)

Branch `gpu-w15/rays-gpu-cpu`, based on origin/dev 5b06e437. RTX 4090 on a
PCIe Gen1 x16 link, Ryzen 9 7950X, wgpu 30.0.1 on Vulkan. Raw results are in
`results/2026-11-16-windows-w15-rays-gpu-cpu/`.

## Why

In the wave-15 coverage matrix (`COMPETITOR_COVERAGE_W15_QUERIES.md`),
first-hit rays in the gpu-cpu lane were the only Giant row where Crater
trailed MeshLib (0.77x), and Crater trailed at every size. In the gpu-only
lane Crater was already level or ahead, so the gap was in the host emit:

- The old gpu-cpu path is `raycast_first_resident()` followed by
  `download()`.
- That is two queue submissions: the kernel with a 4-byte completion copy,
  then a buffer copy into a readback buffer, map and decode.
- Removing the second submission and its fence saved 0.015–0.033 ms per
  call. That is the measured gain below.

## What changed

New owned-emit API on `GpuPreparedFirstHitRayBatch` in `gpu_mesh_query.rs`:

- **`raycast_first_download()`** and **`raycast_first_download_into(&mut Vec)`**
  evaluate the batch and return the host rows in **one submission**.
  - **Host-visible route** (native, when the adapter offers
    `wgpu::Features::MAPPABLE_PRIMARY_BUFFERS`; in wgpu-hal Vulkan this means
    `GpuToCpu` memory):
    - The split kernel writes its rows straight into a `STORAGE | MAP_READ`
      buffer, and the host maps it.
    - There is no copy pass and no second submit.
    - The kernel writes each output row exactly once. Its atomics live in
      workgroup memory, so a host-visible output is safe.
  - **Copy route** (WebGPU, or `CRATER_RAY_HOST_OUTPUT=0` at prepare
    time): the dispatch and the copy into the readback buffer share one
    submission.
  - `_into` reuses the caller's vector, which is cleared and refilled only
    after the rows validate.
- **`GpuFirstHitRayStream`** (`batch.first_hit_stream(depth)`): a readback
  ring for back-to-back owned emits of one batch.
  - Up to `depth` calls are in flight, each with its own host-visible
    destination (or its own readback buffer on the copy route).
  - `submit()` refuses when the ring is full.
  - `receive_into` and `receive` return the oldest call's rows.
  - The same pattern as `GpuMeasurementStream`.
- **`gpu_asset.rs`**: `GpuMeshDevice::request` asks for
  `MAPPABLE_PRIMARY_BUFFERS` when the adapter offers it. This is native only;
  the wasm32 build requests no optional features.
  - The feature only relaxes buffer-usage validation.
  - wgpu-core logs a performance warning for it on discrete GPUs. Here the
    buffer is written once per call by the kernel and read once by the host,
    which is the access pattern it suits.

Unchanged:

- `raycast_first_resident()` and `download()`.
- The kernel (`gpu_mesh_raycast.wgsl`).
- The ray stack layout. The rejected stack-layout optimization was not
  revived.
- The x10 group path (`download_all`).

## Exactness

The rows are bit-identical to `raycast_first_resident()` + `download()`.

- **Base against head.** The bench bin dumps the reference rows (raw `f32`
  bits, misses as all-ones) in every process. The base (origin/dev) and head
  dumps are bitwise equal at Small, Medium, Huge and Giant in every hold
  (4096 rows each; see the `analysis.txt` files).
- **Within each head process.** The fused, into, fused-copy, stream and
  two-submission rows are bit-identical over 5 rounds, and every lane's last
  timed rows are bit-identical to the reference
  (`checks` in each JSON).
- **New GPU test** `owned_first_hit_emits_are_bit_identical_to_the_resident_download`
  (`tests/gpu_mesh_query.rs`). Cases: a soup with NaN and negative limits,
  sphere 96x64 with 4096 rays and with all ~9000 rays, and a cube. Each case:
  - Three rounds of owned, into, an interleaved CPU upload of misses, owned
    again, and resident.
  - The stream with depth 3: refusal when full, an empty receive, a drain of
    3, and a stream dropped with calls in flight.
- **New GPU test binary** `tests/gpu_first_hit_owned_copy.rs`. It forces the
  copy route with the env override and checks it bit for bit against the
  resident download. It also checks that the host-visible route agrees
  (`host-visible route active: true` on this host).
- **Gates.**
  - `gpu_mesh_query`: 20/20 passed, including the new test.
  - `gpu_first_hit_owned_copy`: 1/1 passed.
  - `gpu_first_hit_trial`: 0 run, 1 ignored (as before).
  - `cargo check --lib --target wasm32-unknown-unknown` passed; its warnings
    were already there.
  - Logs are in `logs/`.

## Method

- **Bench bin** `crates/crater-bench/src/bin/rays-gpu-cpu-ab.rs`
  (`SCALE SAMPLES [DUMP]`):
  - Uses the certified 4096-ray set of the wave-15 comparator on the same
    deformed-sphere fixtures (Small, Medium, Huge, Giant).
  - Lanes:
    - `gpu-only`: resident result; the clock stops at the completion fence.
    - `gpu-cpu`: the old two-submission path.
    - `gpu-cpu-fused`: `raycast_first_download`, host-visible route.
    - `gpu-cpu-into`: `_into`.
    - `gpu-cpu-fused-copy`: the copy route, i.e. the WebGPU route.
    - `gpu-cpu-stream`: sustained per-call time of a depth-4 ring. Each
      sample is one receive plus one submit; the first call of a run waits
      for itself, and the ring drains at the last sample.
  - The base build is the same file with the head-only lanes cut out. It runs
    `gpu-only` and `gpu-cpu` on origin/dev.
- **Separate target dirs** for base (origin/dev 5b06e437) and head, each in
  its own worktree.
- **Holds.** Each hold is taken through `gpu_lock.py` (area
  `w15-rays-gpu-cpu`).
  - A CPU-load gate runs before timing; the loads are below.
  - Per scale, the process order is MeshLib, then base and head in ABBA
    order, then MeshLib again.
  - Each Crater process measures every lane twice: forward order, then
    reversed.
  - Holds s1–s3: 1000 samples per lane per round, so n = 4000 per lane and
    role, and 2000 for MeshLib.
  - Hold s4 (tails): 3000 samples per round, so n = 12000, and 6000 for
    MeshLib.
- **Statistics.** Nearest-rank percentiles; p99 only with 500+ samples.
  Ratios are like for like.
- **MeshLib.** The wave-15 runner (`ml_w15q.exe raycast`, MeshLib 3.2.0.29,
  `rayMeshIntersect` per ray, host result) ran in the same holds. MeshLib
  binaries are not committed.

| Hold | Scales | CPU gate load | Held |
|---|---|---:|---:|
| s1 | Small, Medium | 43% (one release and requeue at 59%) | 84 s |
| s2 | Huge, Giant | 36% | 82 s |
| s3 | Small, Medium | 50% | 87 s |
| s3 | Huge, Giant | 34% | 88 s |
| tests | GPU tests | – | 11 s |
| s4 | Huge, Giant (tails) | 23% | 76 s |

Minimum free RAM during the run: 26.4 GiB.

## Results (ms, medians pooled over both processes and both lane orders)

### Before and after: gpu-cpu lane

The lane goes from base `gpu-cpu` (origin/dev two-submission path) to head
`gpu-cpu-fused` (one submission, host-visible rows).

| Scale | Hold | Base median | Head median | Median ratio | p95 ratio | p99 ratio |
|---|---|---:|---:|---:|---:|---:|
| Small | s1 | 0.142 | 0.124 | 1.15x | 1.22x | 1.29x |
| Small | s3 | 0.141 | 0.127 | 1.11x | 1.16x | 1.19x |
| Medium | s1 | 0.153 | 0.131 | 1.17x | 1.18x | 1.31x |
| Medium | s3 | 0.154 | 0.129 | 1.19x | 1.14x | 1.13x |
| Huge | s2 | 0.152 | 0.137 | 1.11x | 1.16x | 1.20x |
| Huge | s3 | 0.154 | 0.139 | 1.10x | 1.02x | 0.81x |
| Huge | s4 (n=12000) | 0.1535 | 0.1310 | **1.17x** | **1.18x** | **1.15x** |
| Giant | s2 | 0.168 | 0.138 | 1.22x | 1.25x | 1.95x |
| Giant | s3 | 0.163 | 0.142 | 1.15x | 1.02x | 0.74x |
| Giant | s4 (n=12000) | 0.1671 | 0.1337 | **1.25x** | **1.24x** | **1.28x** |

Notes:

- **s3 Giant p99 loss.** It comes from one load spike that hit every head
  lane in one process (head-giant-r2, round 1). That includes the unchanged
  `gpu-only` and two-submission lanes (`head gpu-cpu` p99 1.50 ms in that
  hold).
- **s3 Huge p99 loss** (0.241 vs 0.195). It has no such cross-lane
  signature. It stays an unexplained single-hold tail at 34% load.
- The 3000-sample s4 hold repeats those cells at the lowest load (23%), and
  wins at median, p95 and p99.
- In the same processes, the head's own two-submission lane matches base
  (0.97–1.04x at median), so the head build adds no cost to the old path.

### Every lane (s3 and s4, the most recent holds)

| Scale | base gpu-only | base gpu-cpu | head gpu-only | head gpu-cpu-fused | head gpu-cpu-into | head gpu-cpu-fused-copy | head gpu-cpu-stream (per call) | MeshLib |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Small (s3) | 0.108 | 0.141 | 0.100 | 0.127 | 0.127 | 0.131 | 0.059 | 0.126 |
| Medium (s3) | 0.116 | 0.154 | 0.115 | 0.129 | 0.131 | 0.140 | 0.064 | 0.133 |
| Huge (s3) | 0.120 | 0.154 | 0.122 | 0.139 | 0.133 | 0.149 | 0.069 | 0.160 |
| Giant (s3) | 0.127 | 0.163 | 0.131 | 0.142 | 0.138 | 0.155 | 0.073 | 0.174 |
| Huge (s4) | – | 0.153 | – | 0.131 | – | – | 0.069 | 0.132 |
| Giant (s4) | – | 0.167 | – | 0.134 | – | – | 0.072 | 0.163 |

Full tables with one-hit, p95, p99 and n are in each hold's `table.md`.

- The one-hit time of the fused lane is 0.14–0.17 ms. Base gpu-cpu is
  0.17–0.21 ms.
- The fused lane sits 0.009–0.027 ms above the gpu-only floor. That residue
  is the host map and the decode of 4096 rows (64 KiB).

### Against MeshLib (same holds, loaded host)

| Scale | Head gpu-cpu-fused | MeshLib | Fused vs MeshLib | Stream per call | Stream vs MeshLib |
|---|---:|---:|---:|---:|---:|
| Small (s1 / s3) | 0.124 / 0.127 | 0.135 / 0.126 | 1.09x / 0.99x | 0.059 | 2.1x |
| Medium (s1 / s3) | 0.131 / 0.129 | 0.161 / 0.133 | 1.23x / 1.03x | 0.064 | 2.1x |
| Huge (s4) | 0.131 | 0.132 | 1.01x | 0.069 | 1.9x |
| Giant (s4) | 0.134 | 0.163 | **1.22x** | 0.072 | 2.3x |

MeshLib is noisier than Crater under load, so the same-hold MeshLib numbers
above flatter Crater a little. The wave-15 matrix measured MeshLib at a lower
load. The fused head lane (s4 for Huge and Giant, s1/s3 otherwise) compares
with those as follows:

| Scale | Matrix MeshLib | Matrix Crater gpu-cpu (old) | Head gpu-cpu-fused | Fused vs matrix MeshLib | Head gpu-cpu-stream | Stream vs matrix MeshLib |
|---|---:|---:|---:|---:|---:|---:|
| Small | 0.110 | 0.139 | 0.124–0.127 | 0.87–0.89x | 0.059 | 1.86x |
| Medium | 0.130 | 0.157 | 0.129–0.131 | ~1.00x | 0.064 | 2.03x |
| Huge | 0.118 | 0.155 | 0.131 | 0.90x | 0.069 | 1.71x |
| Giant | 0.143 | 0.187 | 0.134 | 1.07x | 0.072 | 1.99x |

At Huge, the matrix MeshLib time (0.118) is below Crater's own gpu-only
floor in these holds (0.119–0.122). A single host-emitting call cannot beat
it there without a faster kernel round trip.

## Verdict

- **Kept.** `raycast_first_download(_into)` is the gpu-cpu first-hit emit.
  - It is 1.10–1.25x faster at median at every size.
  - It is at least 1.15x at median, p95 and p99 at Huge (1.17 / 1.18 / 1.15x) and Giant (1.25 / 1.24 / 1.28x) in the
    12000-sample hold.
  - Every row is bit-identical.
- **Giant row.** It turns from a trail (0.77x in the wave-15 matrix) into a
  lead:
  - 1.22x against MeshLib in the same hold;
  - 1.07x against the matrix's lower-load MeshLib time.
- **Medium.** Level with matrix MeshLib, ahead in the same hold.
- **Small and Huge single calls still trail the matrix MeshLib time**
  (0.87–0.90x). Same-hold, Small is level and Huge ties.
- **Floor.** Single calls are now close to the GPU round-trip floor:
  - gpu-only is 0.100–0.131, and fused adds about 0.009–0.027.
  - Matrix MeshLib at Small (0.110) and Huge (0.118) is at or below that
    floor, so no emit change alone can win those single cells.
- **Stream.** The `GpuFirstHitRayStream` lane (a full host result per call,
  sustained) beats MeshLib by 1.7–2.0x at every size, also against the
  matrix times.
- **Scoreboard follow-up (done 2026-11-16).** The comparator's gpu-cpu rays
  lane now uses `raycast_first_download`, and the stream is a separate
  pipelined row. Both were re-measured against MeshLib in two same-hold
  runs. Results are in `COMPETITOR_COVERAGE_W15_QUERIES.md`, section
  "Re-measured with the one-submission emit".
  - Single call: ahead of MeshLib at Huge (1.02x / 1.21x) and Giant (1.09x /
    1.44x); behind at Medium (0.94x / 0.97x) and Small (0.80x).
  - Pipelined row: ahead at every size (1.58x to 2.62x at median).
  - The site is not touched here.

## Not kept, or not tried

- **Fused copy (one submission with a copy, no host-visible storage).**
  - Gain 1.00–1.10x at median at 4096 rays; level with the old path from 64K rays up (0.96x at 256K in the review hold).
  - It is the fallback route for WebGPU and devices without the feature.
  - It is not the native path.
- **Compact emit (distance only, with the position rebuilt on the host).**
  - Not done: rebuilding `origin + t * direction` on the CPU could differ
    from the kernel's result wherever the shader compiler contracts to fma.
    That would break the bit-identical contract, and nothing can verify it
    across drivers.
  - The 64 KiB of rows is about 0.02 ms on this link, and the map has a
    floor, so the remaining cost is not the bytes.
- **CPU-produced host result for Small.**
  - Not done: Crater's cpu-only first-hit lane takes 0.176 ms at Small and
    0.194–0.339 ms above that (wave-15 matrix). That is slower than both the
    new GPU emit and MeshLib.
  - The single-call Small gap is the GPU round trip itself.
- **Not revived (documented rejections):**
  - The GPU ray stack-layout optimization.
  - The one-pass decode (`GPU_RAY_OWNED_DECODE_SCREEN.md`).
  - The fused group readback (`GPU_FUSED_OWNED_READBACK_SCREEN.md`).

## Open

- **Small and Huge x1 against matrix MeshLib** (0.87–0.90x): at the GPU
  round-trip floor, as above.
- **The x10 group path** (`download_all`) is unchanged. A one-submission,
  host-visible variant for groups is a separate screen.
- **The comparator** has switched its gpu-cpu rays lane (see the verdict).
- **Small-size cells** that still trail are not addressed on this branch:
  - components, measurements, fidelity and collision at Small;
  - adjacency at Small and Medium.

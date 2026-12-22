# GPU-resident crease edges vs CPU (2026-10-10)

`GpuMeshDevice::prepare_creases(&asset)` extracts crease edges from a
`GpuMeshAsset` (`gpu_creases.wgsl`, module `gpu_creases`) with the rule and
order of `features::extract_crease_edges`:
- an edge qualifies when it has exactly two incidences in opposite directions
  and both triangles are non-degenerate (`(2·area)² > longest_edge⁴·1e-12`);
- it is a crease when the angle between their unit normals is strictly above
  the threshold;
- output is (low, high) vertex pairs in key order.

The asset's edge records are already sorted by key. So each call is a flag
pass plus an ordered stream compaction (block count, block scan, scatter),
and a new threshold (an interactive feature-angle slider) costs one
submission.

**Exactness (since 2026-11-07).** The GPU list equals the CPU list for
every input: an f32 screen with a rigorous error bound decides almost every
edge, and the rest go to a bit-exact software-f64 recheck on the GPU (and,
for dot products within ~4e-12 of the threshold, to the CPU's own `acos`).
See [the 2026-11-07 update](#update-2026-11-07-exactly-the-cpus-crease-list).
The tables up to that section were measured with the earlier f32 screen,
which was tolerance-tested only (at most 1 edge in 10,000 within ±1e-4 rad
of the threshold could differ).

## Matrix (`crease-gpu-screen SCALE COPIES SAMPLES 30`)

Deformed spheres, 30° threshold. The CPU lane is `extract_crease_edges` per
member plus upload plus a fence. The GPU lane submits every member's
extraction and waits for each count fence. 80 samples (Giant ×10: 15), both
lane orders, warmup of at least 20 calls and 500 ms. Timing ends before the
verification download. GPU is the worse round, CPU the better one.

| Case | First CPU / GPU ms | CPU med / p95 / p99 ms | GPU med / p95 / p99 ms | CPU / GPU (med, p95, p99) |
|---|---|---|---|---|
| Small ×1 | 0.8 / 0.3 | 0.122 / 0.129 / 0.141 | 0.097 / 0.100 / 0.118 | 1.3×, 1.3×, 1.2× |
| Small ×10 | 2.2 / 0.6 | 0.711 / 0.723 / 2.681 | 0.527 / 0.570 / 6.132 | 1.4×, 1.3×, 0.4× |
| Medium ×1 | 2.9 / 0.3 | 2.553 / 2.727 / 3.077 | 0.087 / 0.091 / 0.106 | 29.3×, 30.0×, 29.1× |
| Medium ×10 | 25.5 / 1.5 | 24.920 / 25.564 / 28.043 | 0.413 / 0.423 / 2.880 | 60.4×, 60.4×, 9.7× |
| Huge ×1 | 49.8 / 3.5 | 48.825 / 52.176 / 60.161 | 0.150 / 0.154 / 0.179 | 325.7×, 338.4×, 335.5× |
| Huge ×10 | 510.9 / 26.8 | 493.226 / 503.713 / 506.346 | 0.969 / 0.985 / 2.829 | 509.0×, 511.3×, 179.0× |
| Giant ×1 | 285.4 / 15.5 | 265.800 / 277.275 / 281.873 | 0.410 / 0.428 / 4.532 | 647.5×, 647.7×, 62.2× |
| Giant ×10 | 3022.7 / 139.8 | 2677.532 / 2723.121 / 2723.121 | 3.459 / 3.467 / 3.467 | 774.0×, 785.5×, 785.5× |


From Medium up the GPU is 29–785× faster at the median: the CPU sorts all
3T edge events on every call, while the GPU reuses the asset's sorted edges.
The p99 values below 5× (Small ×10, and single spikes at Medium ×10 and
Giant ×1) are single samples in a lane. Small is launch bound against a
0.1 ms CPU answer.

## Update 2026-10-21: one-submission groups and a fused small path

Branch `gpu-agent/topology`, commit `f90681aa`:

- `GpuPreparedCreases::extract_resident_group(members, angle)` records
  every member's passes stage by stage in one compute pass and submits
  once. The screen's GPU lane is now `gpu-group` (`gpu-separate`, the old
  lane, is kept for ×10).
- Sources of at most 4096 edges run in one dispatch: the workgroup
  classifies edges with a stride of 256 into a 4096-bit workgroup mask,
  then each thread ranks 16 consecutive edges with one scan and writes its
  creases in key order. No flag buffer. A first version, where each thread
  classified its 16 consecutive edges itself, made Small ×1 slower
  (0.112 → 0.134 ms) and was replaced.

Same rule and order; the test adds the Small fixture, deformed spheres on
either side of the 4096-edge limit (asserted) and a mixed group.
FXC compiles every entry point (`tests/gpu_topology_dx12.rs`).

Same screen and statistics as above (80 samples; Huge ×10 40, Giant ×1 30,
Giant ×10 12), before and after interleaved in one lock hold. Medium and
larger use the unchanged multi-pass kernels, so their "before" and "after"
differ only by grouping. The machine was shared with other agents
compiling, so CPU lanes are noisier than on 2026-10-10. Raw JSON:
`results/2026-10-21-windows-topology/crease/`.

| Case | First CPU / GPU ms | CPU med / p95 / p99 ms | GPU before med / p95 / p99 ms | GPU after med / p95 / p99 ms | CPU / GPU after (med, p95, p99) |
|---|---|---|---|---|---|
| Small ×1 | 2.8 / 0.3 | 0.130 / 0.138 / 0.180 | 0.124 / 0.139 / 0.155 | 0.091 / 0.097 / 0.100 | 1.4×, 1.4×, 1.8× |
| Small ×10 | 2.4 / 0.4 | 0.744 / 1.109 / 3.737 | 0.396 / 0.453 / 2.712 | 0.121 / 0.153 / 0.173 | 6.2×, 7.2×, 21.6× |
| Medium ×1 | 4.2 / 0.5 | 3.860 / 4.673 / 9.740 | 0.125 / 0.167 / 0.308 | 0.133 / 0.149 / 0.254 | 29.0×, 31.3×, 38.4× |
| Medium ×10 | 30.1 / 2.0 | 30.96 / 38.82 / 40.24 | 0.491 / 0.552 / 0.772 | 0.287 / 0.380 / 0.658 | 108.0×, 102.1×, 61.2× |
| Huge ×1 | 69.5 / 3.4 | 55.70 / 68.56 / 93.89 | 0.150 / 0.337 / 13.33 | 0.153 / 0.160 / 0.168 | 363.6×, 429.3×, 558.5× |
| Huge ×10 | 778.7 / 1.5 | 615.5 / 848.4 / 1075.0 | 1.034 / 1.105 / 1.135 | 0.913 / 1.339 / 12.00 | 674.1×, 633.7×, 89.6× |
| Giant ×1 | 298.8 / 15.7 | 290.2 / 314.5 / 316.0 | 0.431 / 0.517 / 0.571 | 0.420 / 0.456 / 0.544 | 690.3×, 688.9×, 580.5× |
| Giant ×10 | 4257.3 / 146.8 | 3204.6 / 3611.6 / 3611.6 | 3.565 / 3.581 / 3.581 | 3.615 / 3.794 / 3.794 | 886.5×, 952.0×, 952.0× |

- *Small ×10* now clears 5× (6.2–7.2×; 0.396 → 0.121 ms). *Medium ×10*
  0.491 → 0.287 ms and *Huge ×10* 1.03 → 0.91 ms from the single
  submission.
- *Small ×1* stays below 5× (1.4–1.8×): 0.091 ms is one dispatch plus the
  submit/fence round trip, against a 0.13 ms CPU answer.
- Isolated p99/p95 spikes (Huge ×1 before, Huge ×10 after) are single
  samples in a lane on the shared machine.
- **Competitor.** Trueform has no crease-edge operation; MeshLib does. On
  the 2026-09-23 cube fixtures (`results/2026-09-23-windows-crease-081aaa8f`)
  MeshLib took 1.8–4.0× as long as this CPU fallback (median, p95, p99;
  64 and 1024 cubes), so the GPU margins over MeshLib exceed those in this
  table.

## Three lanes (2026-11-07)

Branch `gpu-w2/sweepA` (after merging `facenormals-group-tmp` `d3eb6ccb`).
Every cell is measured in three lanes:

1. **Lane 1, gpu-only.** The crease list stays resident on the GPU, and the
   clock stops at the fence. It is downloaded after the clock and checked
   against the CPU.
2. **Lane 2, gpu-cpu.** Each call computes on the GPU and emits the full
   crease list into an owned host value inside the clock, back to back
   like frames. `GpuHostEmitter::emit` does the compute and the copy into
   a host-mappable slot in one submission, then maps and decodes. The
   **stream** variant keeps two frames in flight (`submit` N+1 before
   `receive` N). Its *sustained* time is wall time / frames. The stream
   columns were re-measured after the harness fix `fae27e02` (see the
   follow-up below).
3. **Lane 3, cpu-only.** The CPU fallback.

The deformed spheres have few creases at 30° (none at Giant), so lane 2
moves almost no bytes there. A second matrix at **0.25°** makes the output
dense (Giant: 2.52 M creases), which measures the emit under real output
volume.

Harness: a warmup of at least 20 calls and 500 ms per lane (fewer at Huge
and Giant; each round's `warmups` field has the count), then the samples.
Two rounds run in opposite lane order. GPU lanes report the worse round
and the CPU lane the better one. *First* is round 0's first timed call of
the lane, so a GPU lane that follows the CPU lane includes the GPU clock
ramp.

There is no same-fixture competitor. Trueform has no crease-edge
operation. MeshLib does, but it was measured only on the 2026-09-23 cube
fixtures, where it took 1.8–4.0× as long as this CPU fallback (see
above). So the margins over MeshLib exceed the "× CPU" columns here, and
the "× comp" columns are empty.

Raw JSON: `results/2026-11-07-windows-three-lanes-A/lanes/crease-*`. The
machine was shared with other agents. The GPU lock was held for every
run, but the CPU was not exclusive, so lane 3 carries roughly 10–40 %
noise.

### 30°

| Cell | Lane 1 gpu-only: first / median / p95 / p99 ms | L1 × CPU | L1 × comp | Lane 2 gpu-cpu: first / median / p95 / p99 ms | L2 × CPU | L2 × comp | Lane 2 stream sustained ms (× CPU) | Lane 3 cpu-only: median / p95 / p99 ms |
|---|---|---|---|---|---|---|---|---|
| Small ×1 | 2.40 / **0.092** / 0.107 / 0.163 | 0.5 | – | 0.127 / **0.094** / 0.109 / 0.135 | 0.5 | – | 0.048 (1.0) | 0.048 / 0.049 / 0.055 |
| Small ×10 | 0.831 / **0.153** / 0.177 / 0.182 | 3.3 | – | 0.284 / **0.132** / 0.159 / 0.182 | 3.8 | – | 0.065 (7.6) | 0.496 / 0.740 / 0.783 |
| Medium ×1 | 0.643 / **0.095** / 0.108 / 0.112 | 29.1 | – | 0.158 / **0.095** / 0.107 / 0.111 | 29.1 | – | 0.068 (40.6) | 2.76 / 2.99 / 3.31 |
| Medium ×10 | 1.24 / **0.276** / 0.315 / 0.465 | 98.6 | – | 0.379 / **0.217** / 0.278 / 0.295 | 125 | – | 0.194 (141) | 27.2 / 29.8 / 33.9 |
| Huge ×1 | 0.929 / **0.117** / 0.130 / 0.133 | 458 | – | 0.160 / **0.122** / 0.154 / 0.238 | 438 | – | 0.059 (904) | 53.5 / 63.7 / 68.3 |
| Huge ×10 | 42.3 / **0.902** / 0.922 / 0.922 | 611 | – | 1.00 / **0.840** / 0.851 / 0.851 | 656 | – | 0.703 (785) | 552 / 597 / 597 |
| Giant ×1 | 14.8 / **0.435** / 0.480 / 0.480 | 683 | – | 0.527 / **0.427** / 0.437 / 0.437 | 697 | – | 0.484 (614) | 297 / 324 / 324 |
| Giant ×10 | 232 / **3.59** / 3.63 / 3.63 | 828 | – | 3.79 / **3.59** / 3.68 / 3.68 | 828 | – | 3.42 (868) | 2970 / 2999 / 2999 |

### 0.25° (dense output)

| Cell | Lane 1 gpu-only: first / median / p95 / p99 ms | L1 × CPU | L1 × comp | Lane 2 gpu-cpu: first / median / p95 / p99 ms | L2 × CPU | L2 × comp | Lane 2 stream sustained ms (× CPU) | Lane 3 cpu-only: median / p95 / p99 ms |
|---|---|---|---|---|---|---|---|---|
| Small ×1 | 3.70 / **0.106** / 0.138 / 0.180 | 0.5 | – | 0.169 / **0.116** / 0.151 / 0.175 | 0.4 | – | 0.071 (0.7) | 0.050 / 0.055 / 0.069 |
| Small ×10 | 0.861 / **0.169** / 0.244 / 0.308 | 3.1 | – | 0.263 / **0.181** / 0.234 / 0.284 | 2.9 | – | 0.109 (4.8) | 0.526 / 0.774 / 0.936 |
| Medium ×1 | 1.01 / **0.137** / 0.202 / 0.240 | 33.4 | – | 0.463 / **0.278** / 0.302 / 0.384 | 16.4 | – | 0.181 (25.1) | 4.56 / 5.47 / 5.90 |
| Medium ×10 | 1.34 / **0.223** / 0.263 / 0.420 | 125 | – | 3.20 / **2.31** / 2.53 / 2.62 | 12.1 | – | 1.40 (20.0) | 28.0 / 33.7 / 41.1 |
| Huge ×1 | 0.962 / **0.132** / 0.161 / 0.183 | 521 | – | 3.43 / **2.96** / 3.20 / 3.28 | 23.3 | – | 2.09 (32.9) | 68.9 / 80.5 / 84.8 |
| Huge ×10 | 54.9 / **1.13** / 1.18 / 1.18 | 556 | – | 32.8 / **29.2** / 33.4 / 33.4 | 21.5 | – | 21.3 (29.4) | 627 / 700 / 700 |
| Giant ×1 | 19.4 / **0.574** / 7.35 / 7.35 | 616 | – | 24.7 / **12.2** / 14.8 / 14.8 | 29.1 | – | 16.6 (21.4) | 354 / 415 / 415 |
| Giant ×10 | 264 / **4.70** / 5.18 / 5.18 | 677 | – | 136 / **110** / 117 / 117 | 29.1 | – | 92.4 (34.5) | 3184 / 3218 / 3218 |

**Reading.**
- **Lane 1 passes 5×** from Medium ×1 up at both angles (29–828× at 30°,
  33–677× at 0.25°). It misses at Small ×1 (0.5×) and Small ×10 (3.1–3.3×).
  At Small, the GPU answer is one dispatch plus the submit and fence round
  trip (about 0.09 ms), against a 0.05 ms CPU answer.
- **Lane 2 passes 5×** from Medium ×1 up at both angles. With dense output
  it reaches 12–29×. Giant ×1 emits 2.52 M creases in 12.2 ms, against
  354 ms on the CPU. Lane 2 misses at Small ×1 (0.4–0.5×) and Small ×10
  (2.9–3.8×) for the same round-trip reason. No byte cut was tried there,
  because the Small output is a few KB.
- **Dense stream.** From Medium up, the two-frame stream is faster than
  back-to-back calls: Huge ×10 21.3 vs 29.2 ms and Giant ×10 92.4 vs
  110 ms, at 20–35× the CPU. Giant ×1 is the exception in the table: one
  of its two stream rounds was noisy (16.6 ms; 10.5 ms in the other round
  and 8.6 ms in the A/B below). Before the harness fix, these cells looked
  slower than back-to-back calls (see the follow-up).
- *First* calls from Huge ×10 up (42–264 ms in lane 1) follow the CPU lane,
  so they include the clock ramp and first-touch allocation.

### Follow-up: the dense stream "regression" was a harness artifact

The two-frame stream looked slower than back-to-back calls at dense Huge
×10 and Giant. That came from the harness, not the emitter:

- `run_stream` ran the CPU-reference check of the final frame inside the
  stream's wall clock. At dense Giant ×10 that check took 1.6–1.8 s,
  spread over 5 frames. The steady frame intervals were 82–90 ms, already
  faster than the 108–113 ms back-to-back calls.
- Commit `fae27e02` keeps the final frame and checks it in a new
  `StreamStep::Verify` step after the clock. This applies to all four
  topology screens. No library code changed.

Same-lock interleaved A/B (old vs fixed screen binary, two passes, worse
round):

| Cell | Stream sustained, old (ms) | Stream sustained, fixed (ms) | Back to back (ms) |
|---|---|---|---|
| Dense Huge ×10 | 62.6 / 55.9 | 21.5 / 21.9 | 27.4–28.5 |
| Dense Giant ×1 | 18.4 / 18.6 | 8.6 / 8.6 | 10.9–11.1 |
| Dense Giant ×10 | 434.6 / 394.1 | 90.1 / 89.0 | 107.5–113.4 |

Adjacency and k-ring Giant ×1 show no change beyond noise (19–23 and
28–33 ms). With 21 samples their final-frame check was a small share of
the wall time.

The stream columns of every three-lane table in this file and in the
topology and components docs were re-measured with the fixed screens (raw
JSON: `lanes-stream/`; A/B: `stream-ab/`). That re-measure ran on a busy
machine. One of its two dense Giant ×1 rounds was noisy (16.6 ms), and the
tables report the worse round.

## Update 2026-11-07: exactly the CPU's crease list

The GPU output now **equals** `extract_crease_edges` for every input. Before
this update it was f32 and tolerance-tested: up to 1 edge in 10,000 within
±1e-4 rad of the threshold could differ. The 2026-11-07 exactness audit
(row 40) flagged that. Branch `gpu-w2/sweepA`.

**How (f32 screen, certified fallback).**
1. **Screen (f32, every edge).** Each face gets an f32 unit normal with a
   rigorous direction bound `w` (exact power-of-two scaling, any subnormal
   flushing or fusion; `inverseSqrt`/`sqrt` accuracy is measured with an
   XOR-opaque Newton check, not assumed). The edge's angle is tested two
   ways, without `acos` or any transcendental:
   - the sine test `|n0×n1|·cos θ − (n0·n1)·sin θ`;
   - a cosine test for folds and thresholds near 0 or π.
   A test decides only when it clears the GPU bound plus the CPU's own f64
   error (its normals and dot product, bounded from the same `w`) and a
   libm `acos` error of 2⁻⁴⁰ rad. Faces with |c| < 64 ulp·L² (needles
   near the CPU's 1e-6 degenerate limit) are left undecided. Coincident
   corners are certified degenerate.
2. **Software binary64 (undecided edges only).** The screen appends its
   undecided edges to a list, and `resolve_exact` runs a small fixed grid
   over that list (it scans all flags only if the list, sized E/8,
   overflows). Per edge:
   - *Prefilter.* The CPU's two cross products and their squared lengths
     are recomputed bit for bit in software f64 (f32→f64 widening, glam's
     operation order). The ratio q = D / sqrt(N0·N1) of their dot product
     and squared lengths is within 8.5 f64 ulps of the true cosine, and the
     CPU's own dot product of its rounded unit normals is within 10 ulps of
     it. So q decides whenever it clears the CPU's window (see below) by
     2⁻⁴⁷ and |q| is in (2⁻⁴⁰, 1 − 2⁻⁴⁰). This needs one square root and
     one division instead of two and six.
   - *Full path.* Otherwise the CPU's `triangle_normal` of both faces and
     its dot product are recomputed bit for bit: also the degenerate test,
     a correctly rounded square root and the divisions. The clamped dot
     product then decides against a window `[d_lo, d_hi]` that the host
     finds per angle by bisecting the CPU's own `f64::acos`, plus the exact
     points 1, −1, +0 and −0.
3. **Host (dot products inside the window, ~4e-12 wide).** Only an edge
   exactly at the threshold goes there. Its f64 dot product is appended to
   a record list, and the host applies `dot.clamp(-1, 1).acos() > angle`.
   - Resident path: one extra submission marks the decided edges and
     reruns the compaction.
   - Emit path: no extra submission. The decoder merges the host-decided
     edges into the key-ordered list.

The only accuracy assumption is the platform `acos` within 2⁻⁴⁰ rad (any
libm is within a few ulp). WGSL rules: no reliance on `fma`, no
transcendental in a decision, and integer bits read as u32 (positions are
bound as `vec4<u32>`, so no subnormal is flushed on load).

**Tests** (`tests/gpu_creases.rs`, native and WebGPU-default limits). Every
test asserts `gpu == cpu`. Each adversarial case runs four routes: the
screen; every edge forced through the software-f64 prefilter; every edge
forced through the full software-f64 path; and every exact decision forced
through the host (a hidden test hook). Each route runs resident and
emitted:
- **At the threshold.** Hinges folded at θ ± k·{1e-5, 1e-7, 1e-9, 1e-12,
  1e-15, 0} rad, axis-aligned and randomly rotated, at θ, next_up(θ) and
  next_down(θ). Also: cubes at π/2 (dot products exactly 0, and ~1e-17
  rotated, which reach the host), the octahedron at its own normal angle
  acos(1/3), and flat grids at 0 (dot products 1 and 1 − 2⁻⁵³).
- **Near-degenerate.** Slivers with apex heights 1e-7…1e-4 around the
  CPU's |c| = 1e-6·L² limit, folded on both sides of the threshold.
- **Coordinate ranges.** Offsets of 1e6–3e7, scales 1e30, 1e-30 and 1e-40
  (subnormal f32 coordinates).
- Below and above the 4096-edge single-workgroup path, plus mixed groups.

DX12/FXC compiles every entry point (`tests/gpu_topology_dx12.rs`). FXC
inlines everything and unrolls constant loops. So the software-f64 path is
one register-program interpreter (one inlined copy each of add, multiply,
max, square root and division) with opaque loop bounds:
- FXC compile, first use (browsers cache it): `resolve_exact` 3.6 s and
  `small_all` 8–12 s, measured on the version before the prefilter. The
  whole topology DX12 compile test took 165 s with the final shader, against
  181 s with that version. A first, unrolled version took 56 minutes.
- Vulkan/native: `prepare_creases` (pipelines included) took 6–24 ms per
  member with a warm driver cache (`prepare_ms` in the screen JSON), and
  270 ms on the first, cold compile.
- Memory: the crease buffer grows from 8E to 12E bytes (host records), plus
  E/2 bytes for the undecided list and 8E bytes of host edge keys for the
  emit merge.

**Speed (same-lock A/B, f32 screen before vs exact now).** Raw JSON:
`results/2026-11-07-windows-three-lanes-A/final-ab/`. The old and new
binaries ran back to back for each cell under one GPU lock. GPU lanes are
the worse of two rounds, the CPU lane the better one. "Screen-undecided"
counts the edges sent to software f64, summed over the members. No edge in
the matrix reached the host.

30° (no creases from Medium up):

| Cell | Creases | Screen-undecided / host edges | L1 gpu-only med ms old → new (× CPU new) | L2 gpu-cpu med ms old → new (× CPU) | L2 reuse med ms (× CPU) | Stream sustained ms old → new (× CPU) | Stream reuse ms (× CPU) | L3 cpu-only med ms |
|---|---|---|---|---|---|---|---|---|
| Small ×1 | 350 | 0 / 0 | 0.113 → **0.129** (0.6) | 0.136 → **0.133** (0.6) | 0.141 (0.5) | 0.066 → 0.093 (0.8) | 0.097 (0.8) | 0.077 |
| Small ×10 | 3500 | 0 / 0 | 0.166 → **0.233** (2.3) | 0.178 → **0.223** (2.4) | 0.205 (2.6) | 0.100 → 0.153 (3.5) | 0.115 (4.6) | 0.527 |
| Medium ×1 | 0 | 0 / 0 | 0.124 → **0.148** (19.0) | 0.138 → **0.152** (18.5) | 0.160 (17.6) | 0.066 → 0.072 (38.9) | 0.066 (42.5) | 2.82 |
| Medium ×10 | 0 | 0 / 0 | 0.311 → **0.468** (70.2) | 0.318 → **0.466** (70.5) | 0.455 (72.3) | 0.165 → 0.239 (137) | 0.240 (137) | 32.9 |
| Huge ×1 | 0 | 0 / 0 | 0.153 → **0.176** (470) | 0.170 → **0.193** (428) | 0.202 (409) | 0.279 → 0.091 (910) | 0.085 (970) | 82.6 |
| Huge ×10 | 0 | 0 / 0 | 0.890 → **1.11** (510) | 0.856 → **1.06** (534) | 1.23 (460) | 0.711 → 0.839 (677) | 0.833 (682) | 568 |
| Giant ×1 | 0 | 0 / 0 | 0.432 → **0.489** (694) | 0.461 → **0.473** (717) | 0.460 (737) | 0.351 → 0.385 (880) | 0.397 (854) | 339 |
| Giant ×10 | 0 | 0 / 0 | 3.80 → **4.04** (883) | 3.85 → **4.13** (864) | 4.16 (857) | 3.41 → 3.57 (1001) | 31.3 (114) | 3568 |

0.25° (dense output):

| Cell | Creases | Screen-undecided / host edges | L1 gpu-only med ms old → new (× CPU new) | L2 gpu-cpu med ms old → new (× CPU) | L2 reuse med ms (× CPU) | Stream sustained ms old → new (× CPU) | Stream reuse ms (× CPU) | L3 cpu-only med ms |
|---|---|---|---|---|---|---|---|---|
| Small ×1 | 1428 | 0 / 0 | 0.128 → **0.126** (0.5) | 0.114 → **0.130** (0.5) | 0.151 (0.4) | 0.083 → 0.079 (0.8) | 0.079 (0.8) | 0.064 |
| Small ×10 | 14280 | 0 / 0 | 0.164 → **0.174** (2.9) | 0.241 → **0.273** (1.8) | 0.227 (2.2) | 0.092 → 0.166 (3.0) | 0.138 (3.7) | 0.504 |
| Medium ×1 | 43236 | 13 / 0 | 0.141 → **0.169** (22.8) | 0.289 → **0.354** (10.9) | 0.346 (11.1) | 0.163 → 0.201 (19.2) | 0.199 (19.4) | 3.85 |
| Medium ×10 | 432360 | 130 / 0 | 0.283 → **0.770** (51.2) | 2.60 → **3.79** (10.4) | 2.65 (14.9) | 1.52 → 1.80 (21.8) | 1.75 (22.5) | 39.4 |
| Huge ×1 | 632230 | 695 / 0 | 0.177 → **0.218** (369) | 3.24 → **4.69** (17.1) | 2.89 (27.9) | 2.07 → 2.40 (33.5) | 2.19 (36.6) | 80.4 |
| Huge ×10 | 6322300 | 6950 / 0 | 1.13 → **1.68** (403) | 29.4 → **34.7** (19.5) | 26.8 (25.2) | 21.5 → 22.7 (29.8) | 21.6 (31.2) | 676 |
| Giant ×1 | 2519163 | 5456 / 0 | 0.515 → **0.613** (598) | 11.5 → **11.8** (31.1) | 10.5 (35.0) | 8.54 → 8.61 (42.6) | 8.53 (43.0) | 367 |
| Giant ×10 | 25191630 | 54560 / 0 | 4.53 → **4.97** (637) | 115 → **113** (28.1) | 100 (31.7) | 88.8 → 89.5 (35.4) | 86.8 (36.5) | 3168 |

First calls of the new binary (round 0, lane 1 / lane 2 ms; they follow
the CPU lane's clock ramp and include first-touch allocation):

- crease: S×1 0.752/1.01, S×10 1.13/0.428, M×1 0.781/0.175, M×10 2.39/0.620, H×1 1.26/0.217, H×10 67.8/1.15, G×1 23.5/0.551, G×10 539/4.21
- crease-dense: S×1 1.06/0.162, S×10 1.18/0.311, M×1 1.06/0.464, M×10 2.47/5.57, H×1 1.43/5.26, H×10 67.9/42.9, G×1 22.6/13.9, G×10 322/132

**Reading.**
- *Exactness cost, lane 1.* With no undecided edge (30°), the exact screen
  costs 6–25 % from Huge up and 0.007–0.024 ms per member below that:
  one more dispatch per member and a heavier f32 screen. When a member has
  undecided edges (0.25°: 13 to 5456 per member), the software-f64 path
  adds a latency of about 0.04 ms per member, and group members run one
  after another. The largest change is at Medium ×10 (0.28 → 0.77 ms),
  which is still 51× the CPU. From Huge up, lane 1 stays at 369–883× the
  CPU.
- *Lane 2.* Plain `gpu-cpu` is within 7 % at Giant and 18–46 % slower at
  dense Medium ×10 and Huge. The reuse decode (below) is faster than the
  old plain lane in every dense cell from Huge ×1 up: Huge ×10 26.8 vs
  29.4 ms, Giant ×10 100 vs 115 ms.
- *Streams.* From Huge up, sustained frames are within 1–18 % of the old
  stream; at Small and Medium they are up to 1.8× slower (0.07–0.24 ms
  frames). With dense output, the reuse stream is the fastest lane-2 form
  from Huge up (Giant ×10: 86.8 ms, 36.5× the CPU).
- *Small* stays round-trip bound (0.4–4.6× the CPU), as before.
- *Outlier.* One round of 30° Giant ×10 `gpu-cpu-stream-reuse` measured
  31.3 ms; the other measured 3.55 ms, in line with the plain stream.
- *How the cost was cut.* The first exact version scanned every edge in
  `resolve_exact` and ran the full CPU program for each undecided edge.
  Same-lock A/B (`list-ab/`, `pre-ab/`, worse round, dense cells, lane 1):
  listing the undecided edges cut Giant ×1 from 0.81 to 0.59–0.66 ms and
  Giant ×10 from 11–15 to 5.1–5.3 ms. The prefilter then cut Medium ×10
  from 0.83 to 0.61–0.71 ms and Huge ×10 from 1.78 to 1.51–1.60 ms. An
  indirect `resolve_exact` dispatch (no launch when nothing is undecided)
  was also measured (`ind-ab/`). It was within noise, so it was not kept.

**Reuse decode.** `GpuPreparedCreases` overrides `emit_decode_into`: with no
host records, the packed pairs are mapped straight into the caller's reused
`Vec<[u32; 2]>`; otherwise host-decided edges are merged in key order. The
screen's `gpu-cpu-reuse` and `gpu-cpu-stream-reuse` lanes use it. Both are
in the tables above.

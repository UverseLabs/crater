# GPU-assisted simplification vs CPU (2026-11-07)

Inventory row 12. Development screen, not certified matrix evidence.
Raw JSON and logs: results/2026-11-07-windows-simplify/.

**Update 2026-11-16:** the CPU loop and setup are about 2x faster on the Huge
and Giant sphere (1.28x on the Huge open grid) with byte-identical output; see
[Wave 15: the collapse loop and setup at scale](#wave-15-the-collapse-loop-and-setup-at-scale-2026-11-16).
The tables below are the 2026-11-07 state.

**Verdict: no GPU lane reaches 5x, and none can under the exact contract.**
`simplify_mesh` is a deterministic, lazily versioned greedy edge collapse.
Its sequential collapse loop takes 63–96 % of the time (77–92 % on Medium and
larger). The phases that can move to the GPU with bit-identical f64 results
take about 1–5 %. So even a GPU that cost nothing would bound lane 2
(gpu-cpu) at about 1.05x. The measured lane-2 cells are 0.1x to 1.04x of the
CPU. The useful results of this work are on the CPU side:
- a 4-ary candidate heap;
- a concurrent setup with parallel initial scoring;
- an exact GPU seeding API for pipelines whose meshes are already GPU-resident.

## What runs where

| Phase (CPU `simplify_mesh`) | Data-parallel? | GPU (`GpuPreparedSimplifier`) |
|---|---|---|
| Incidence, topology scan, constraint loci, face map | partly (hash maps, sorting) | CPU (concurrent on ≥ 16,384 triangles) |
| Per-vertex source-plane quadrics | yes | **GPU, exact** (soft f64) |
| Initial edge priorities (`queue_priority`, edge-constrained placement) | yes | **GPU, exact** (soft f64) |
| Priority-queue build | no (heap) | CPU |
| Collapse loop: pop, validate, apply, refresh | **no**, each step depends on the previous | CPU, unchanged |
| Output compaction, provenance, report | partly | CPU |

### Exactness of the GPU seeding

The two kernels (`shaders/gpu_simplify.wgsl`, after `gpu_softf64.wgsl`)
reproduce the CPU's f64 values bit for bit. Every f64 operation is one
correctly rounded software operation (add, sub, mul, div, and a new
bit-by-bit correctly rounded `sqrt`), in the CPU's exact evaluation order:
- glam's `dot` and `cross`;
- `Quadric::plane` terms `(a*b)*w`;
- `Quadric::evaluate`, summed left to right, then `max(0)`;
- the placement choices (start, end, midpoint, derivative-zero point), with
  f32 rounding, `ZERO_START_SHORTCUT` and a `clamp` that keeps `-0`.

No fma and no transcendental functions are used. Each vertex sums its
incident triangle quadrics in ascending triangle order, the CPU loop's
order. Degenerate facets are skipped by the same `triangle_is_degenerate`
test, including the sort under `total_cmp`. Finite f32 inputs cannot
overflow any intermediate.

FXC (D3D12, browsers on Windows) took more than 12 minutes to compile the
straight-line soft-f64 kernels. The kernels are now a register program,
assembled on the host and passed in the uniform block, run by a
single-site interpreter. FXC compiles them in 14 s + 6 s, and the arithmetic
is unchanged.

The seeds feed `simplify_mesh_with_initial_costs`. The unchanged sequential
pass applies every other filter (locks, constraints) and recomputes any edge
the GPU did not score. The result equals `simplify_mesh` exactly: mesh and
complete report.

### API

- `GpuMeshDevice::prepare_simplifier(&asset, &mesh)` checks that `mesh` is
  the asset's mesh and checks limits. It returns `GpuPreparedSimplifier`.
- `seed_resident(&asset)` submits the seeding. The quadrics and priorities
  stay resident (`quadric_buffer`, `cost_buffer`); `download()` reads them
  back.
- `simplify(&asset, options)` (native) is lane 2. It submits the seeding,
  builds the CPU topology while the GPU works, downloads the seeds at the
  point the CPU needs them, and runs the unchanged loop. Options that cannot
  be seeded (unconstrained placement, the experimental midpoint) fall back
  to the CPU.
- `simplify_mesh_seeded(mesh, options, &seed)` replays a downloaded seed for
  edge-constrained greedy simplification. Prepare the seed from the same
  vertex positions and ordered triangles.
- With `ParallelIndependentSet`, the prepared call, downloaded seed and
  resident seed's native `finish_on_cpu` all run independent-set
  simplification on the CPU with its normal constraint policies. This
  **gpu-cpu** lane emits on CPU. **gpu-only** retains the seed and **cpu-only**
  returns the complete mesh and report.

The seed completion regression compared all three host calls with a
single-thread CPU reference on the 960-triangle sphere. The mesh fingerprint,
mesh and full report matched with 1, 2, 7 and 32 Rayon threads. All three
calls also returned the independent-set policy error for a relaxed boundary.
Both GPU limit profiles, hardware DX12 and the two release wasm32 packages
passed. Verification receipts (`results/2026-11-17-windows-w17-seed-dispatch/verification.json`).

The same checks passed on the cumulative intersection and exact Boolean R4
source at `37ccdf23`. All 594 enabled native library tests passed, with
56 ignored. The WebGPU-default simplification filter passed 75 tests,
with three ignored. Both limit profiles passed the five GPU seed tests,
the hardware DX12 check and all 19 enabled mesh simplification tests.
Both release wasm32 packages built successfully.
Cumulative verification receipts (`results/2026-11-17-windows-w17-seed-dispatch/r4-integration.json`).

The cumulative build at `755f1f6e` adds the same dispatch fix to guarded
and opt-in exact proximity. All 602 enabled native library tests passed
(56 ignored). Both limit profiles passed all five seed tests, 19 enabled
mesh tests and the hardware DX12 test. The seed regression matched the
single-thread CPU mesh and report with 1, 2, 7 and 32 Rayon threads.
Both release wasm32 packages built successfully.
Cumulative exact-proximity verification (`results/2026-11-17-windows-w17-seed-dispatch/cumulative-exact-proximity-integration.json`).

## Profile: where the time goes (CPU, final code)

Deformed spheres and wavy open grids; the median of the `simplify-phase-profile`
samples. "loop" is the sequential collapse loop. "GPU-able" is the share of
the quadric accumulation plus initial scoring that the GPU could replace.

| Mesh (triangles) | Ratio | Total | Setup | Queue | **Loop** | Loop parts: pop / validate / apply / refresh |
|---|---|---|---|---|---|---|
| Small sphere (960) | 0.5 | 1.4 ms | 19 % | 12 % | **63 %** | 8 / 23 / 14 / 19 % |
| Small sphere | 0.1 | 2.5 ms | 14 % | 7 % | **76 %** | 14 / 28 / 15 / 19 % |
| Small grid (992) | 0.5 | 4.3 ms | 8 % | 4 % | **84 %** | 13 / 12 / 19 / 39 % |
| Medium sphere (30,400) | 0.5 | 62–88 ms | 14–16 % | 2 % | **77–80 %** | 15–18 / 22 / 24 / 16 % |
| Medium sphere | 0.1 | 138 ms | 10 % | 1 % | **87 %** | 23 / 25 / 24 / 16 % |
| Medium grid (30,528) | 0.5 | 211–225 ms | 6 % | 1.5 % | **91–92 %** | 27–29 / 13 / 18 / 33–35 % |
| Medium grid | 0.1 | 610 ms | 3 % | 0.6 % | **96 %** | 44 / 13 / 15 / 25 % |
| Huge sphere (523,264) | 0.5 | 1.91–1.99 s | 14–15 % | 1 % | **81–82 %** | 25 / 20 / 23 / 12–13 % |
| Huge sphere | 0.1 | 4.68 s | 8 % | 0.4 % | **90 %** | 37 / 21 / 21 / 11 % |
| Huge grid (523,264) | 0.5 | 5.83 s | 6 % | 0.9 % | **92 %** | 38 / 13 / 16 / 26 % |
| Giant sphere (2,651,904) | 0.5 | 12.3–13.4 s | 13–14 % | 0.7 % | **82–84 %** | 29–30 / 19 / 23 / 11 % |

Before the CPU changes below, the quadric accumulation took 0.6–2.7 % and
the initial scoring plus heap build 3–12 %. After them, quadrics run inside
the concurrent setup and scoring is parallel, so the "queue" column falls to
0.4–2.5 % on Medium and larger. The GPU-replaceable share is now below about
4 % of the total, and the loop alone exceeds the 80 % threshold on every
Medium-or-larger cell. **A GPU path cannot reach 5x here without changing
the algorithm's result.** Making the loop itself parallel, for example with
independent-set batch collapses, would change which collapses happen.

## CPU-side improvements (exact; output unchanged)

1. **4-ary candidate heap** (`CandidateQueue`, Floyd pop) replaces
   `std::collections::BinaryHeap`. Equal candidates are identical under the
   total order, so every max-heap pops the same sequence; a 20,000-operation
   randomized test checks this against `BinaryHeap`.
   Interleaved A/B (two rounds, base / 4-ary):

   | Cell | Base | 4-ary |
   |---|---|---|
   | Medium sphere | 129 / 111 ms | 113 / 89 ms |
   | Medium grid | 395 / 333 ms | 271 / 243 ms |
   | Huge sphere | 3,586 / 3,400 ms | 2,502 / 2,781 ms |

   The pop share fell from 36–41 % to 23–27 %.
2. **Concurrent setup and parallel initial scoring** on inputs of at least
   16,384 triangles. Run concurrently:
   - incidence plus disconnected-fan detection;
   - coincident seams plus the topology scan;
   - vertices plus quadrics, triangle state and the face map.

   Then `queue_priority` is evaluated per edge in parallel; the sequential
   pass still applies every filter. A parity test compares the result with
   the forced sequential setup for two meshes and three option sets.
   Interleaved A/B, two rounds (heap4 / +parallel setup), from
   ab-parallel-setup.log (`results/2026-11-07-windows-simplify/ab-parallel-setup.log`):

   | Cell | heap4 | + parallel setup |
   |---|---|---|
   | Huge sphere 0.5 | 2,173 / 2,115 ms | 1,991 / 1,914 ms (−9 %) |
   | Medium grid 0.5 | 234 / 222 ms | 225 / 211 ms (−4 %) |
   | Medium sphere 0.5 | 92 / 97 ms | 88 / 62 ms |
   | Small | 1.43 / 1.40 ms | 1.36 / 1.41 ms (below threshold, same code) |

   The Medium sphere numbers are noisy.
3. **No nested parallelism inside pool workers.** A simplification called
   from a rayon worker keeps its setup sequential (see the x10 section).

## Three-lane screen

`simplify-gpu-screen SCALE COPIES SAMPLES` on the deformed sphere at ratio
0.5, with the conservative default options. The last sample of every lane
must equal `simplify_mesh` (mesh and complete report); every cell below
passed. The lanes run in two orders (r0, r1), interleaved in one GPU-lock
hold. Each cell shows median / p95 / p99 in ms, and "first" is the one-hit
time.

- **Lane 1: gpu-only (gpu-seed-only).** The GPU seeding only: submit, then
  wait on the fence; quadrics and priorities stay resident. This is **not a
  simplification result**, because the collapse loop has no GPU form. It
  shows what the GPU stage costs.
- **Lane 2: gpu-cpu.** GPU seeding overlapped with the CPU setup, download,
  then the unchanged CPU loop. The host result equals lane 3. **The 5x
  verdict uses this lane.**
- **Lane 3: cpu-only.** `simplify_mesh`.

x1 runs on the main thread. For x10, the members run concurrently on a
10-thread pool (Giant: 4 threads, to keep memory near 6 GB; one member peaks
at 1.45 GB).

| Cell | Lane 3 cpu-only | Lane 2 gpu-cpu | Lane 1 gpu-seed-only | **Lane 2 vs 3** |
|---|---|---|---|---|
| Small x1 | 1.35–1.46 / 1.97 / 2.21 (first 1.74) | 3.09–3.10 / 3.38 / 3.49 (first 3.88) | 2.04 / 2.08 / 2.14 (first 2.07) | **0.45x** |
| Small x10 | 1.95–2.27 / 2.51 / 2.57 (first 3.28) | 20.9 / 22.7 / 28.6 (first 24.8) | 19.7 / 19.9 / 22.4 (first 19.7) | **0.10x** |
| Medium x1 | 58.7–62.0 / 84 / 84 (first 68–85) | 57.2–68.9 / 96 / 96 (first 58–62) | 9.65 / 9.7 / 9.7 (first 17.3) | **0.95–1.03x** |
| Medium x10 | 133.4–134.0 / 216 / 216 (first 117–154) | 170.6–184.7 / 243 / 243 (first 193–196) | 94.9–95.0 / 98 / 98 (first 94.9) | **0.75x** |
| Huge x1 | 1,583–1,695 / 1,724 (first 1,651–1,699) | 1,694–1,940 / 1,969 (first 1,681–1,689) | 38–57 / 110 (first 38–140) | **0.87–0.94x** |
| Huge x10 | 2,830–3,528 / 4,177 (first 3,357–3,795) | 3,420–3,470 / 3,733 (first 3,499–3,501) | 359–361 / 378 (first 536–709) | **0.82–1.03x** |
| Giant x1 | 11,286 / 12,300 (n=2; first 11,286) | 10,869 / 11,169 (n=2; first 11,169) | 97 / 395 (n=2; first 395) | **1.04x** |
| Giant x10 (4 thr) | 42,173 (n=1) | 54,119 (n=1) | 941–999 / 1,071 (first 1,343) | **0.78x** (n=1, noisy) |

Huge x1 and x10 used 3 and 2 samples; Giant x1 used 2, Giant x10 used 1
(each process stays near a minute). "first" is the cold one-hit time.

What the lanes show:
- **The exact soft-f64 GPU seeding is slower than the CPU's hardware f64.**
  Medium needs 9.7 ms of GPU time for 30k triangles. The CPU computes the
  same quadrics and priorities in about 2–3 ms on one core, and faster in
  parallel. Every software f64 operation costs a few hundred integer
  instructions, plus the interpreter's register traffic. Small is bound by
  latency: about 2 ms per member, and 20 ms for ten serial fence waits.
- **Lane 2 hides the GPU time behind the CPU setup**, so Medium, Huge and
  Giant x1 come within noise of lane 3 (0.87–1.04x). It never wins by more
  than noise, because it can only remove the 1–4 % that the GPU replaces.
- **Cold start.** The first call of each process pays pipeline creation and
  the GPU clock ramp: lane 1 first versus median is 17.3 vs 9.7 ms on Medium
  and 395 vs 97 ms on Giant.

### x10 and nested parallelism

The first Huge x10 screen showed lane 2 (gpu-cpu) at 2.26–2.55 s against
lane 3 (cpu-only) at 4.0–4.7 s, in four interleaved rounds (huge-x10*.json).
This was not a GPU win. In lane 3, every member ran the parallel scoring and
setup joins inside the shared 10-thread pool. A worker waiting on its nested
work could steal another member's entire sequential simplification. Calls
from a pool worker now keep the setup sequential (`inside_thread_pool`).
After the fix, Huge x10 measured lane 3 at 2.83–3.53 s and lane 2 at
3.42–3.47 s: equal within noise. Lane 2 also got slower, from 2.3–2.5 s to
3.4–3.5 s. That run was in a different lock hold, under a different machine
load. It may also mean that nested setup parallelism helped throughput when
nothing blocked. **Not measured:** an interleaved A/B of nested-on versus
nested-off in one hold. A build was prepared but not run, because the GPU
lock was heavily contended. Giant x10 (4 threads, one sample each) measured
lane 3 at 41.7 s and lane 2 at 37.2 s before the fix, and 42.2 s and 54.1 s
after. Single samples are too noisy for a conclusion.

## Competitor: Trueform 0.9.17 `tf::decimated`

Trueform has decimation (quadric, half-edge, TBB-parallel), so MeshLib and
Manifold were not needed. Adapter:
[decimate_screen.cpp](../adapters/trueform-nonboolean/decimate_screen.cpp).
It uses the defaults (`preserve_boundary`, `check_normals`, stabilizer
1e-3), runs on 16 TBB threads, and processes the copies of a call one after
another. Same SFP1 spheres, same ratio 0.5, same output size (for example,
Huge 261,632 faces). Medians in ms:

| Cell | Trueform parallel | Trueform sequential | BoolCompute lane 3 cpu-only | Lane 2 gpu-cpu | Best BoolCompute vs Trueform parallel |
|---|---|---|---|---|---|
| Small x1 | 0.71 | 0.64 | 1.35–1.46 | 3.09 | 0.47x |
| Small x10 | 7.55 | 6.25 | 1.95–2.27 | 20.9 | **3.3x faster** |
| Medium x1 | 6.63 | 8.12 | 58.7–62.0 | 57.2–68.9 | 0.12x |
| Medium x10 | 68.7 | 88.8 | 133.4 | 170.6 | 0.51x |
| Huge x1 | 162 | 416 | 1,583–1,695 | 1,694–1,940 | 0.10x |
| Huge x10 | 1,541 | 3,329 | 2,830–3,528 | 3,420–3,470 | 0.44–0.54x |
| Giant x1 | 824 | 1,928 | 11,286 | 10,869 | 0.08x |
| Giant x10 | 9,042 | 19,104 | 42,173 (4 thr) | 54,119 (4 thr) | 0.21x |

Trueform is 4–12x faster per mesh on Medium and larger. Its decimation is a
different contract:
- it collapses in parallel partitions, with no deterministic total-order
  greedy sequence;
- there are no per-collapse link, normal-flip, area, seam, material,
  orientation or non-manifold policy checks with reports;
- there is no vertex/triangle provenance or attribute interpolation.

BoolCompute's per-collapse validation (validate + apply + refresh, 50–60 %
of the time) is what the report and provenance contract costs. Matching
Trueform on large meshes would need a parallel, non-greedy collapse
schedule, which is a different and non-identical result. The GPU cannot
close the gap under the current contract. On Small x10, BoolCompute's
concurrent members are 3.3x faster than Trueform's per-copy calls.

## Validity checks of the collapse loop (unchanged, CPU)

The GPU only seeds priorities. Every collapse decision is still made by the
CPU loop, which uses deterministic f64 tolerance tests, not exact
predicates:
- area: twice-area length > `minimum_triangle_area` and finite;
- degeneracy: `triangle_is_degenerate`, normalized cross length² > 1e-12;
- normal flip/deviation: dot of normalized old and new normals ≥
  cos(`maximum_normal_deviation_radians`), default π/2;
- link condition, duplicate faces and policy locks: combinatorial, exact.

There is no self-intersection check. The output is bit-identical to the CPU
because the GPU reproduces the CPU's f64 seeds exactly. The tests themselves
are not exact geometry.

## Checks

- `tests/gpu_simplify.rs`, native and with
  `CRATER_GPU_LIMITS=webgpu-default`: 4/4 each. The checks:
  - GPU priorities are bit-equal to `simplify_reference_edge_costs`, on
    cube, sheet, spheres, grids, scaled grids, jittered spheres and an
    irregular soup (degenerate, repeated-index, duplicate, non-manifold,
    subnormal, ±1e30 and −0 coordinates);
  - seeded results equal the CPU, including errors, across six option sets;
  - mismatched and stale assets are rejected;
  - the resident seed survives until it is downloaded.
- `tests/gpu_simplify_dx12.rs`: FXC compiles both kernels (14.4 s + 5.8 s);
  no validation errors.
- `gpu_simplify` unit tests: a failed download leaves the readback unmapped,
  and a failed overlapped download reports the GPU error. `read_costs`
  unmaps through a drop guard on every path after `map_async`.
- `cargo test --lib simplify`: 61 passed, including the 4-ary heap, the
  concurrent-setup parity test and the incremental/full reference tests.
  `tests/mesh_simplify.rs`: 19 passed.
- wasm32 `cargo check --features gpu`: green, with no new warnings.

## Wave 15: the collapse loop and setup at scale (2026-11-16)

Branch `gpu-w15/simplification`, A/B against origin/dev `59fb6f9f` in
separate worktrees and target dirs. Development screen, not certified matrix
evidence. Raw JSON, phase splits, hold records and scripts:
results/2026-11-16-windows-w15-simplification/.

**Outcome: on the sphere about 2x at Huge and Giant, 1.7x at Medium and
1.16x at Small; 1.28x on the Huge open grid; with byte-identical output.** Every timed job hashes the complete
`MeshSimplifyResult` (mesh, report with its rejection and stale counters,
provenance, attributes) with SHA-256 over its `Debug` form. The hash is the
same for origin/dev and head in every cell, so the error metric, triangle
budget, manifoldness and every other validity guarantee are unchanged by
construction. Both lanes (cpu-only and gpu-cpu) run this loop: gpu-cpu only
seeds the initial priorities, so it gains the same.

### Where the time went (origin/dev, Giant sphere, ratio 0.5)

`simplify-phase-ab` (new bench bin): one warm call, N timed calls, then one
`simplify_mesh_profiled` call whose result must hash the same. Phases in ms,
origin/dev in hold h04:

| Setup | Initial queue | Pop | Validate | Apply | Refresh | Output | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,362–1,470 | 80–84 | 2,881–3,158 | 1,943–2,091 | 2,338–2,497 | 1,170–1,229 | 208–252 | 10,107–10,669 |

- **Setup** was bound by one sequential branch of the concurrent setup:
  coincident seams (330–390 ms, a SipHash map with one `Vec` per vertex)
  plus the topology scan (1.14–1.29 s, SipHash facet counts and the edge
  map), measured with temporary timers (removed before commit).
- **Apply** spent most of its time keeping the live indexed facet map
  (SipHash erase and insert for every removed and remapped face).
- **Pop** worked on a heap that held every initial edge (3,977,856 on the
  closed Giant sphere) plus the refreshed ones: 662,976 accepted and
  3,291,121 stale pops at Giant, each a sift-down through millions of
  32-byte records.
- **Validate** and **refresh** are the per-collapse checks and rescoring the
  contract requires; they were not changed.

### What changed (all exact)

1. **No live facet map in production builds (C1).** The map's only reader
   asked whether a remapped face equals an active face *outside* the affected
   one-ring. That never happens: every active face with the new key contains
   the surviving vertex, so it is in that vertex's exact live incidence, which
   is part of the affected union
   ([SIMPLIFICATION_FACE_MAP_REDUNDANCY.md](SIMPLIFICATION_FACE_MAP_REDUNDANCY.md)).
   The local duplicate check among the remapped faces stays. Test builds still
   build, update and query the real map (the face-map shadow keeps its
   checks), and the lookup now `debug_assert`s at every query that no
   matching face lies outside the union.
   **This is a re-screen of a previously rejected idea.** The closed-only
   omission (SIMPLIFICATION_FACE_MAP_RUNTIME_SCREEN.md)
   and the all-input omission (SIMPLIFICATION_ALL_INPUT_MAP_SCREEN.md)
   were rejected on 0.2–0.9 ms fixtures, on p95/p99 tail gates of 10,000
   samples (non-manifold AB p95/p99, and sphere reverse-order p99 at 1.011x
   against a 1.02x gate). The redundancy doc allows a new map-free screen.
   This one is the all-input design, re-measured at scale, where it removes
   most of the apply phase. Small tails: see the Small p99 rows below.
2. **Initial candidates as one sorted run (C3').** The initial edges are
   collected, sorted (in parallel on large inputs) and kept outside the heap.
   `pop` takes the larger of the heap top and the run's last entry. The
   candidate order is total and equal candidates are identical in every
   field, so this pops exactly the sequence the heap alone would, stale pops
   included. The heap now holds only the refreshed candidates. This is not
   the rejected `BinaryHeap::from` (which heapified the initial entries into
   the heap) and not the rejected indexed queue (one record per edge).
3. **Sort-based topology scan and coincident seams (C2), on inputs of at
   least 16,384 triangles** (the existing concurrent-setup threshold; smaller
   inputs and calls from inside a thread pool keep the hashed code):
   - per-facet terms (public degeneracy, volume term, simplifier degeneracy)
     in parallel, then summed and OR-ed in triangle order, so the signed
     volume has the same bits;
   - duplicate facets from the sorted facet keys; edges, their counts,
     direction balance and material seams from the sorted directed-edge
     records (one 16-byte record per directed edge); the sorted edge list is
     the same as before;
   - coincident seams from sorted (position key, vertex) pairs.

   This is not the rejected indexed-facet hash (a hasher specialization) nor
   the facet handoff. New test `scan_sorted_matches_hashed` compares every
   output field of both scans (including the volume bits) on a closed
   sphere and on an open variant with a duplicate and a reversed duplicate
   facet, a three-facet fin, a self-edge, a degenerate facet, a coincident
   alias and per-facet materials. Giant setup critical path: seams
   330–390 → 10–12 ms, scan 1,140–1,290 → 72–80 ms.
4. **Empty retry-set guard.** The regular-closed fast path removed every
   popped and refreshed edge from the (usually empty) SipHash retry set; it
   now skips the removal while the set is empty. Hashes are equal on both sides. Two same-hold re-checks against the head without
   the guard (both ABBA; the host was busy, CPU load at lock 41 % and 36 %):

   | Fixture | Without guard (rounds) | With guard (rounds) |
   |---|---:|---:|
   | Medium sphere (h05b) | 38.85 / 35.41 | 34.49 / 33.49 |
   | Huge sphere (h05b) | 969.0 / 929.6 | 886.3 / 895.7 |
   | Small sphere (h05b) | 1.138 / 1.119 | 1.165 / 1.094 |
   | Huge grid (h05b) | 3,698 / 5,933 (outlier) | 3,747 / 3,973 |
   | Huge grid (g01, four rounds) | 3,578 / 3,699 / 3,761 / 3,590 | 3,669 / 3,545 / 3,565 / 3,572 |

   Medium and Huge sphere win in both orders. Huge grid: the guard is slower in
   the first round of both holds (+1.3 %, +2.5 %) and faster in the other four
   rounds. Without the h05b round-2 outlier, the per-round ratios average
   about 1 % in favour of the guard, which is within this host's noise. Kept
   because it cannot change the result (removing a key from an empty set is
   a no-op) and showed no regression, on a busy host rather than a quiet one.

### Before / after (same-hold interleaved A/B)

Rounds A B B A (order reversed in the second round), medians in ms;
"r1 / r2" are the two rounds. Hold h03 (Small to Huge) and h04 (Giant) ran
origin/dev against head with C1, C3' and C2 (the guard was added later and
screened separately). CPU load at lock time 29–30 % (the 30-s gate stayed
above 20 % through four retries in every hold of this campaign; other
agents were running). Minimum free RAM during a job: 21.9 GiB. Huge and Giant
have 3 and 1 timed samples per round: the tail column is a max.

| Fixture (triangles → target) | origin/dev r1 / r2 | head r1 / r2 | Speed-up | Result SHA-256 (both) |
|---|---:|---:|---:|---|
| Small sphere (960 → 480), 200 samples | 1.302 / 1.283 | 1.116 / 1.111 | 1.16x | `65f2dd40…44d8b3f` |
| Medium sphere (30,400 → 15,200), 20 | 55.95 / 59.60 | 33.29 / 34.18 | 1.71x | `9d5d9643…8e3105f6` |
| Huge sphere (523,264 → 261,632), 3 | 1,643.6 / 1,660.6 | 860.8 / 778.2 | 2.02x | `9e83e1f2…29ca9c6d` |
| Huge grid (523,264 → 261,632), 3 | 4,542.5 / 4,422.1 | 3,502.9 / 3,512.3 | 1.28x | `415be4bd…0f50405` |
| Giant sphere (2,651,904 → 1,325,952), 1 | 10,669.4 / 10,106.7 | 5,342.5 / 5,262.8 | 1.96x | `46c7e6d1…1e1453f5` |

Phases after (head, ms, the profiled call of the same jobs):

| Fixture | Setup | Initial queue | Pop | Validate | Apply | Refresh | Output |
|---|---:|---:|---:|---:|---:|---:|---:|
| Medium sphere | 9.5 → 2.1–2.4 | 1.5–1.8 | 7.3–9.0 → 3.2–3.3 | 12.0–13.3 → 10.3–10.6 | 13.6–13.7 → 4.4–4.5 | 9.2–9.9 → 9.0–9.1 | 2.5 |
| Huge sphere | 226–253 → 33–34 | 15–18 | 398–449 → 182–192 | 338–374 → 270–279 | 362–419 → 117–118 | 208–233 | 41–50 |
| Huge grid | 246–257 → 36–37 | 35–40 | 1,587–1,606 → 1,171–1,423 | 504–588 | 746–747 → 386–423 | 1,203–1,307 | 43–47 |
| Giant sphere | 1,362–1,470 → 187–191 | 80–93 | 2,881–3,158 → 1,276–1,373 | 1,943–2,091 → 1,575–1,602 | 2,338–2,497 → 699–743 | 1,170–1,229 | 208–252 |

Full result hashes: `65f2dd40276768856b229986e0e3e2ed819f50c2dfce4aef6b93c3fdf44d8b3f`,
`9d5d96432513c2e33dc60b4529fcac824e968802dbcc0c1a2353cf9c8e3105f6`,
`9e83e1f2692de21a33633cad0ca0d1a90077108ea4ff5d785855062e29ca9c6d`,
`415be4bd4494bcbc48a7b6cd93d1634e34f3f2451725560855f307dcd0f50405`,
`46c7e6d1ff2b55f26b0ebc4e530317537691e74c33328d0c3942cc111e1453f5`;
Small grid `f7f73eeb20777fd2ee0b77dd285088b57dc4489f4ce8ecf66b59735a15335f1f`.
Counters, equal on both sides: stale pops 1,057 / 36,120 / 646,822 /
2,699,660 / 3,291,121 and accepted collapses 240 / 7,600 / 130,816 / 130,816 /
662,976.

Small tails at 1,000 samples (hold g01, final head including the guard,
ABBA, CPU load 36 % at lock), ms. These answer the tail gates that rejected
the earlier map omissions on sub-ms fixtures; this screen has the sphere and
the open grid, not the cube or the non-manifold fixture:

| Fixture | origin/dev median / p95 / p99 (r1; r2) | head median / p95 / p99 (r1; r2) | Result SHA-256 |
|---|---|---|---|
| Small sphere (960 → 480) | 1.320 / 1.656 / 1.842; 1.369 / 1.721 / 1.855 | 1.091 / 1.388 / 1.495; 1.147 / 1.532 / 1.750 | `65f2dd40…44d8b3f` |
| Small grid (992 → 496) | 4.076 / 5.103 / 5.401; 3.991 / 4.750 / 5.334 | 3.729 / 4.642 / 4.941; 3.724 / 4.452 / 4.937 | `f7f73eeb…15335f1f` |

Median, p95 and p99 are lower for head in both orders on both fixtures.

### Competitors after the change (holds c1–c3)

Same fixtures and settings as the wave-15 processing coverage
([COMPETITOR_COVERAGE_W15_PROCESSING.md](COMPETITOR_COVERAGE_W15_PROCESSING.md))
and the MeshLib 3.2 comparison
([MESHLIB_3_2_COMPARISON.md](MESHLIB_3_2_COMPARISON.md)), ratio 0.5, x1:
- Trueform 0.9.17 `tf::decimated(polygons, 0.5)` with library defaults,
  parallel (16 TBB threads, the default) and sequential;
- MeshLib 3.2.0.29 `decimateMesh`, ShortestEdgeFirst, to 50 % of the faces
  (the wave-14 `meshlib32_w14r simplify` port);
- Crater `simplify-gpu-screen`, origin/dev and head, cpu-only and gpu-cpu
  lanes in two lane orders. The screen fails if a lane's last result differs
  from `simplify_mesh`; every job returned 0.

One hold per size group: competitors round 1, Crater origin/dev, Crater head,
competitors round 2 in reverse order. Competitor medians pool both rounds.
The host was busy (CPU load at lock 26 %, 44 % and 34 %; the 30-s gate never
got under 20 %). Huge has 2 x 3 Crater samples and Giant 1 per lane, so read
those cells as an order of magnitude. Medians in ms:

| Size | Crater cpu-only before → after | Crater gpu-cpu before → after | Trueform parallel | Trueform sequential | MeshLib 3.2.0.29 |
|---|---:|---:|---:|---:|---:|
| Small (960) | 1.52 → **1.13** | 3.03 → **2.84** | 0.754 | 0.694 | 0.412 |
| Medium (30,400) | 57.7 → **31.7** | 69.9 → **40.1** | 6.86 | 9.04 | 9.65 |
| Huge (523,264) | 1,950 → **924** | 1,919 → **900** | 126.3 | 318.5 | 273.0 |
| Giant (2,651,904) | 11,519 → **5,067** | 10,873 → **5,340** | 1,165 | 2,473 | 1,608 |

The contracts differ (see "Not the same work" below and "ICP and
simplification: different contracts" in
[MESHLIB_3_2_COMPARISON.md](MESHLIB_3_2_COMPARISON.md)). The ratios below
are arithmetic on the times, for reference, not speed-ups under a shared
contract. Competitor time / best Crater lane after (≥ 1 would mean Crater is
faster):

| Size | Trueform parallel | Trueform sequential | MeshLib 3.2.0.29 | Before (best lane, Trueform parallel / MeshLib) |
|---|---:|---:|---:|---:|
| Small | 0.67x | 0.61x | 0.36x | 0.50x / 0.27x |
| Medium | 0.22x | 0.29x | 0.30x | 0.12x / 0.17x |
| Huge | 0.14x | 0.35x | 0.30x | 0.07x / 0.14x |
| Giant | 0.23x | 0.49x | 0.32x | 0.11x / 0.15x |

- **The time gap roughly halves but stays open.** Against Trueform parallel
  (16 threads; Crater's collapse loop is sequential) it goes from about 15x
  to about 7x at Huge and from about 9x to 4.4x at Giant;
  against MeshLib at Giant from about 7x to 3.2x. Against Trueform's own
  sequential mode, Crater is now about 2x behind at Giant (2.05x).
- **Not the same work.** Trueform collapses in parallel partitions without a
  deterministic total order; MeshLib collapses shortest edges first. Crater
  runs the deterministic greedy QEM with per-collapse link, normal, area,
  duplicate and policy checks, provenance and a full report. All three reach
  the same triangle count. Quality at the same count was compared against
  Trueform and Manifold (not MeshLib) in the processing coverage doc
  (Small/Medium), and Crater's output is byte-identical to what it was there.
- **Determinism (output hashes).** Crater: the full-result SHA-256 values in
  the tables above, equal before and after. MeshLib: the same output hash in
  both rounds at every size (`366fba17af766404`, `400bd1dce8f45960`,
  `2316ade7f1684bba`, `11c03cddf4bf15a8`; MeshLib's hash of its flattened
  triangle coordinates). Trueform reports no hash, and its output differs
  between the two rounds at every size, in both modes (for example the Huge
  parallel signed volume 4.2213098749 against 4.2213090696, and sequential
  4.2213179162 against 4.2213179678).
- **gpu-cpu against cpu-only.** With the setup now short, the GPU seeding
  wait is no longer hidden behind it: gpu-cpu is behind cpu-only on Medium
  (40.1 against 31.7 ms) and Giant (5.34 against 5.07 s, single samples),
  and level on Huge (900 against 924 ms). Both lanes give the same result.

### Not kept and rejected

- **Compact liveness array (C5).** A shadow `Vec<u64>` of live versions for
  the stale check was implemented and ran in holds h01/h02, but it is
  essentially the rejected compact liveness plane
  (SIMPLIFICATION_COMPACT_LIVENESS_RUNTIME_SCREEN.md),
  so it was removed without a separate screen and is not part of the result.
- **Compacting stale heap entries:** not exact. `stale_candidates` counts
  every stale entry popped before the target is reached, and the report must
  stay bit-identical.
- **A 16-byte heap record:** cannot hold cost, edge length, ids and both
  versions exactly.
- Not attempted: parallel disconnected-fan detection (about 25 ms of the
  Giant setup critical path), heap sift-down prefetching, and the
  cache-miss-bound validate and refresh (now about 60 % of the time).

### Checks

- `cargo test -p crater-mesh --lib -- simplify --skip gpu`: 70 passed, 3 ignored;
  `--test mesh_simplify`: 19 passed, 1 ignored. These include the face-map shadow, the
  concurrent-versus-sequential setup parity test (now also covering the
  sorted scan), the incremental/full reference tests and
  `scan_sorted_matches_hashed`.
- wasm32 `cargo check` of `boolcompute --features gpu` and `crater-wasm`:
  green, with no warnings from `simplify.rs` (two test-only items are now
  `cfg(test)`).
- Merge review: a differential probe hashed the complete result or error of
  `simplify_mesh` (mesh, channels, materials, full report) for origin/dev
  `59fb6f9f` and head over 609 cases: welded and unwelded subdivided cubes
  (coplanar ties), flat, wavy and 1e-7-jittered grids, soups with fins,
  same and reversed duplicate facets, repeated-index and collinear facets,
  coincident copies, a disconnected two-cone fan and unreferenced vertices,
  many disjoint closed components, snapped and ulp-perturbed spheres, with
  and without channels and materials, below and above the 16,384-triangle
  parallel-setup threshold; count and ratio targets including already at
  target, one triangle and invalid values, every policy, both placements,
  quadric-error limits and both strategies. All 609 hashes were equal
  between the two builds at `RAYON_NUM_THREADS` 1, 2, 7 and 32, and the
  gpu-cpu lane (`GpuPreparedSimplifier::simplify`) gave the same hashes in
  both builds. The facet-map omission does not depend on the screened
  fixtures: every active face with the remapped key contains the surviving
  vertex, and the incidence of every source triangle (degenerate and
  duplicate ones included) is exact, so the omitted lookup is false on every
  input.

## Wave 15, round 3: a cache-bound collapse loop (2026-11-16)

Branch `gpu-w15/simplification-r3`: the change is commit `c948f5bd`, merged
with origin/dev into head `1e0ac585`. A/B against origin/dev `ac0f6320`
(which contains round 2, `b7592e6b`), using separate worktrees and target
dirs. Development screen, not certified matrix evidence. Raw JSON, phase
splits, hold records, probe outputs and scripts:
results/2026-11-16-windows-w15-simplification-r3/.

**Outcome: 1.75x at Giant, 1.61x at Huge, 1.32x on the Huge open grid,
1.17x at Medium and 1.07x at Small, with byte-identical output.** Every
timed job hashes the complete `MeshSimplifyResult` with SHA-256, and in every
cell the hash for origin/dev equals the hash for head. The collapse loop still
runs one sequential collapse order. The new parallel work is limited to setup
and output steps whose results are proven equal to the sequential ones.

### Where the time went (round-2 code, Giant sphere)

After round 2 the loop was bound by cache misses, not instructions:
- Giant ran 663,017 attempts and 662,976 accepted collapses.
- 2.15M pops came from the initial run, 1.65M of them stale.
- 1.80M pops came from the refreshed-candidate heap, 1.65M of them stale.
- The heap peaked at 2.86M 32-byte entries.

Each pop, validation and refresh walks a one-ring of facets, vertices and
incidence rows that is scattered over a multi-GB working set. Phases for
round 2 (hold f2): validate 1,534–1,675 ms, pop 1,253–1,394, refresh
1,097–1,163, apply 662–698, output 203–227, setup 168–180.

### What changed (all exact)

1. **Vertex record layout.** `VertexState` is `repr(C, align(64))`, exactly
   two cache lines. The first line holds everything the stale check and the
   validation read: liveness, version, position and the start of the quadric.
2. **Software prefetch** (`_mm_prefetch` on x86-64, a no-op elsewhere). Hints
   only, with no effect on any value. They cover:
   - after each pop, the vertex records of the run entry eight ahead and of
     the heap top, then both endpoint rows of a current pop;
   - in validation, staged one-ring prefetches: all incident facets first,
     then their vertices and incidence-row headers;
   - after planning, the rows that the application will edit;
   - in heap sift-down, the grandchild group.

   Measured ablations at Huge, hold d1 (3 samples per job; k1 ran at
   595–639 ms):

   | Prefetch disabled | Huge (ms) |
   |---|---:|
   | Staged validation and row prefetches | 760 |
   | Grandchild prefetch | 716 |
   | Run-ahead prefetch | 676 |
   | All of them | 839 |

   With every prefetch off, the layout and the refresh changes alone were
   about 3 % faster than base.
3. **Two-tier candidate queue.** The refreshed candidates live in a hot 4-ary
   max-heap of at most 65,536 entries, over an unordered cold tier split at
   a threshold:
   - every hot entry is above the threshold and every cold entry is at most
     the threshold;
   - when the hot tier overflows, entries at or below a sampled median move
     cold and the threshold rises to that median;
   - when the best of the hot top and the run top falls below the threshold,
     the cold entries above a sampled upper-eighth quantile move hot.

   `pop` therefore still returns the global maximum under the total
   candidate order, stale entries included, so the stale counters stay
   identical. The new test
   `four_ary_candidate_queue_pops_exactly_the_binary_heap_sequence` checks
   this against `BinaryHeap` with hot limits 1, 2, 3, 8, 64 and 65,536, with
   and without an initial run. Measured: Huge 625 ms with the tier off
   against 574–580 ms with it on (hold d2).
4. **Refresh and validation bookkeeping.**
   - `apply_collapse` returns the edges to rescore as one sorted, unique,
     inline list with a known-edge flag, so known edges skip the edge lookup.
   - The affected facets come from merging the two sorted endpoint rows.
   - The touched vertices come from the link-condition neighbour lists that
     validation has already computed.
   - The rows of vertices that stay in a remapped facet are left in place;
     erasing and reinserting the facet would give the same row.
   - Plan storage is inline (`SmallVec`).
   - Placement reuses the start, end and midpoint scores when a rounded
     choice has the very same bits.
5. **Setup.** This applies on inputs of at least 16,384 triangles with
   threads available, the existing concurrent-setup threshold.
   - Incidence rows are built from sorted (vertex, triangle) pairs, with the
     same capacities.
   - Per-vertex quadrics are summed over incident planes in ascending
     triangle order, the same additions in the same order as the scatter.
   - The disconnected-fan check runs per vertex in parallel.
   - The initial run is collected in parallel. It is sorted under a total
     order, so the collection order is irrelevant.

   Giant setup: 168–180 to 129–139 ms.
6. **Output.**
   - Per-kept-vertex provenance is built in parallel. Absorbed source
     vertices are grouped by a counting sort in ascending source order, and
     cluster roots are found without path compression, which changes no root.
     Without compression every source vertex walks its whole parent chain,
     so the cost is the sum of the chain depths rather than near-linear. See
     the review below for a strip input where that makes the output phase
     slower than origin/dev.
   - The first error is still reported in vertex order.
   - The four closing reductions (topology report, displacement, both
     geometric integrals) run concurrently, each summed in its own
     sequential order.

   Giant output: 203–227 to 90–104 ms.

### Before / after (same-hold ABBA, holds f1 and f2)

Each hold ran origin/dev, head, head, origin/dev. Values are medians in ms;
"r1 / r2" are the two rounds. CPU load at lock: f1 26 %, f2 12 %. Free RAM at
lock: 32–34 GiB.

| Fixture (triangles → target), samples | origin/dev r1 / r2 | head r1 / r2 | Speed-up | Result SHA-256 (both) |
|---|---:|---:|---:|---|
| Small sphere (960 → 480), 31 | 1.075 / 1.058 | 1.004 / 0.989 | 1.07x | `65f2dd40…44d8b3f` |
| Medium sphere (30,400 → 15,200), 15 | 30.95 / 30.48 | 26.22 / 26.23 | 1.17x | `9d5d9643…8e3105f6` |
| Huge sphere (523,264 → 261,632), 5 | 739.1 / 826.3 | 487.6 / 487.6 | 1.61x | `9e83e1f2…29ca9c6d` |
| Huge grid (523,264 → 261,632), 5 | 3,438.0 / 3,484.8 | 2,518.8 / 2,722.4 | 1.32x | `415be4bd…0f50405` |
| Giant sphere (2,651,904 → 1,325,952), 2 | 4,880.4 / 5,008.8 | 2,793.2 / 2,862.7 | 1.75x | `46c7e6d1…1e1453f5` |

The full hashes are listed in the round-2 section. The counters are equal on
both sides and unchanged from round 2.

The speed-up column is the ratio of the two rounds' means. Round by round
(each origin/dev round against each head round) it spans 1.05–1.09x (Small),
1.16–1.18x (Medium), 1.52–1.69x (Huge sphere, where the two origin/dev
rounds differ by 12 %: 739 against 826 ms), 1.26–1.38x (Huge grid) and
1.70–1.79x (Giant, two samples per cell).

Phases from the profiled call of the same jobs, in ms, shown as origin/dev → head:

| Fixture | Setup | Initial queue | Pop | Validate | Apply | Refresh | Output |
|---|---:|---:|---:|---:|---:|---:|---:|
| Medium sphere | 2.3–2.4 → 2.0–2.3 | 1.4–1.7 → 1.3–1.4 | 3.1–3.2 → 2.7–3.0 | 10.1–10.3 → 8.2–8.5 | 4.4–4.6 → 3.3–3.5 | 7.9–8.2 → 6.8–7.0 | 2.3–2.4 → 2.1–2.4 |
| Huge sphere | 31–32 → 23–44 | 17 → 14–16 | 155–187 → 77 | 250–278 → 169–170 | 109–119 → 54–55 | 186–204 → 133–157 | 36–43 → 18–19 |
| Huge grid | 33–35 → 24–26 | 34–36 → 16 | 1,165–1,257 → 581–586 | 477–497 → 342–343 | 420–431 → 514–515 | 1,198–1,249 → 1,178–1,216 | 42–45 → 19–20 |
| Giant sphere | 168–180 → 129–139 | 79–94 → 78–87 | 1,253–1,394 → 591–613 | 1,534–1,675 → 974–985 | 662–698 → 293–301 | 1,097–1,163 → 796–815 | 203–227 → 90–104 |

On the open grid, the apply phase is about 90 ms slower, but pop halves and
validation drops by about 140 ms. Its refresh, which takes the general
rescoring path, is unchanged. Both are left for a later round.

### Competitors (holds c1–c3, same settings as round 2)

The setup is the same as in the round-2 competitor section above:
- Trueform 0.9.17 `tf::decimated(0.5)`, parallel and sequential;
- MeshLib 3.2.0.29 `decimateMesh` to 50 %;
- Crater `simplify-gpu-screen`, origin/dev and then head, in the cpu-only and
  gpu-cpu lanes.

Every Crater job returned 0, meaning each lane's last result equals
`simplify_mesh`. CPU load at lock: 7 %, 22 % and 21 %. Huge has 2 x 3 Crater
samples and Giant 1 per lane. Medians in ms:

| Size | Crater cpu-only before → after | Crater gpu-cpu before → after | Trueform parallel | Trueform sequential | MeshLib 3.2.0.29 |
|---|---:|---:|---:|---:|---:|
| Small (960) | 1.06 → **1.00** | 2.80 → **2.74** | 0.702 | 0.566 | 0.394 |
| Medium (30,400) | 29.1 → **26.5** | 38.8 → **35.0** | 6.50 | 8.36 | 8.75 |
| Huge (523,264) | 783 → **498** | 839 → **556** | 106.0 | 292.8 | 197.6 |
| Giant (2,651,904) | 4,958 → **2,935** | 5,059 → **3,219** | 850.5 | 1,881.7 | 1,399.7 |

Competitor medians pool both rounds. The Giant rounds were noisy: MeshLib's
two round medians were 1,493 and 1,112 ms, Trueform parallel 908 and 797,
Trueform sequential 1,930 and 1,825. Crater has a single sample per lane at
Giant. Read the Giant cells, and the ratios built on them, as approximate.

The following divides each competitor's time by Crater cpu-only after
(≥ 1 would mean Crater is faster). The contracts differ, as described in
round 2, so these are arithmetic on the times, not speed-ups under a shared
contract:

| Size | Trueform parallel | Trueform sequential | MeshLib 3.2.0.29 |
|---|---:|---:|---:|
| Small | 0.70x | 0.57x | 0.39x |
| Medium | 0.25x | 0.32x | 0.33x |
| Huge | 0.21x | 0.59x | 0.40x |
| Giant | 0.29x | 0.64x | 0.48x |

- **The gap narrows again.** At Giant, Crater (deterministic greedy QEM with
  full per-collapse checks, provenance and report) is now:
  - 1.56x behind Trueform sequential (round 2: 2.05x);
  - 2.1x behind MeshLib (3.2x);
  - 3.45x behind Trueform parallel at 16 threads (4.4x).

  At Huge it is 1.7x, 2.5x and 4.7x behind the same three.
- **Determinism.**
  - MeshLib's output hash is again the same in both rounds at every size, and
    equal to round 2's.
  - Trueform reports no hash.
  - Crater's full-result hashes are those in the table above, equal before
    and after.
- **Lanes.** cpu-only is the faster lane at every size in this hold. After
  the change, gpu-cpu takes 2.74 against 1.00 ms (Small), 35.0 against 26.5
  (Medium), 556 against 498 (Huge) and 3,219 against 2,935 (Giant). Both
  lanes give the same result.

### Not kept and rejected

- **Staged run-ahead pipeline prefetch (k3).** This walked the upcoming run
  entries' one-rings in three stages (rows four ahead, facets two ahead,
  vertices one ahead). Hold d3: k3 at 557 / 579 ms against k2 at 554, and
  Giant 3,567 / 3,349 against 3,378. No gain, so it was removed.
- **Row-header prefetch for the run-ahead entry.** Neutral in hold d1
  (629 against 595–639 ms), so it was removed.
- **Tier parameters.** A 16,384-entry hot limit (539 ms) and refilling the top
  sixteenth (555 ms) against 65,536 entries and an eighth (526–570 ms,
  hold d5): not distinguishable, so the defaults were kept.
- The rejected ideas named in round 2 were not retried: compact liveness,
  stale-entry compaction and the 16-byte heap record.
- The small items in steps 4 to 6 were each below this host's noise at Huge
  (hold d4, CPU load 41 %). They were kept because they are exact and the
  combined build is faster (k2 → k6 → k7 in hold d5: 606 / 596, 580 / 538,
  570 / 526 ms). At Giant they show as setup and output time.

### Checks

- On the merged head `1e0ac585`, under the GPU lock (hold g1):
  - `cargo test -p crater-mesh --features gpu --lib -- simplify`: 72 passed,
    3 ignored.
  - `--test mesh_simplify`: 19 passed, 1 ignored.
  - `--test gpu_simplify`: 4 passed. `--test gpu_simplify_dx12`: 1 passed.
  - Both GPU tests passed again with `CRATER_GPU_LIMITS=webgpu-default`.
- wasm32 `cargo check` of `boolcompute --features gpu` and `crater-wasm`
  (toolchain 1.93.0): green, with no warnings from any `simplify*.rs` file.
- Differential probe (hold p1): the round-2 probe ran on origin/dev
  `ac0f6320` and on head `1e0ac585` (609 cases).
  - All 609 result-or-error hashes were equal at `RAYON_NUM_THREADS` 1, 2, 7
    and 32.
  - The gpu-cpu lane (`GpuPreparedSimplifier::simplify`, 580 cases) was
    equal at 1 and 32 threads.
  - Head contains every kept candidate.
  - Every timed job of every hold (d1–d5, f1, f2) hashed to the same values.
    The development holds d1–d5 ran against the round-2 commit `b7592e6b`.

### Review (2026-11-16)

Independent review of head `13d9d8b7` merged with origin/dev `ae0659f2`
(clean merge, tree `c232ca42`), against origin/dev `ae0659f2`. The probe
source, hashes, gate outputs and timings are in
results/2026-11-16-windows-w15-simplification-r3/review/.

- **Exactness by reading.** The two-tier queue keeps every hot entry above
  the threshold and every cold entry at or below it, and refills before any
  pop whose best is below it, so it pops the global maximum of the same total
  order (equal candidates are identical in every field). The parallel quadric
  sums repeat the scatter's additions in the same order. The initial run is
  sorted under the total order. The removal keys are unique. Score reuse
  matches the start, end and midpoint by bits, with the same expression. The
  touched vertices from the neighbour lists equal those of the affected
  facets. The prefetches are hints on live references, and the x86-64 gate
  leaves wasm32 and aarch64 builds unchanged.
- **Differential probe (review).** A new probe of 313 cases hashed the
  complete result, provenance included, or the error. It covered:
  - meshes at 16,383, 16,384 and 16,385 triangles (padded with duplicate,
    reversed, repeated-index, fin and coincident facets), with the full
    option set including every error case;
  - flat grids, cubes and quantized spheres of 97k–318k triangles, which
    have heavy ties and far more than 65,536 queue entries;
  - a non-manifold soup and a padded grid;
  - a flat strip whose collapses chain.

  Three builds ran at `RAYON_NUM_THREADS` 1, 2, 7 and 32: origin/dev, head,
  and head with a hot limit of 8 and a parallel cutoff of 1 triangle, which
  forces demotion, refill and the parallel setup and output on every input.
  All 313 hashes were equal in every build at every thread count.
- **Cluster-root walk.** Each link is `parent[high] = low`. On a flat strip
  whose shortest edges retire one survivor after another, chains reach about
  4,400 links (depth sum 40M on 24,000 vertices). There the parallel output
  phase takes 7.3 ms against 1.7 ms for the sequential, path-compressed one,
  with the same result. On ordinary inputs the chains are short: at most 21
  on a 400 x 400 flat grid at ratio 0.0001, where the parallel output is
  faster (7.4 against 10.3 ms). Every link points to a lower index, so one
  ascending-index pass would give every root in O(n). Single runs under the
  lock, not a timed benchmark.
- **Gates on the merge.**

  | Gate | Result |
  |---|---|
  | `cargo test -p crater-mesh --features gpu --lib` (all) | 622 passed, 57 ignored |
  | `--test mesh_simplify` | 19 passed, 1 ignored |
  | `--test gpu_simplify` / `gpu_simplify_dx12` | 4 / 1 passed |
  | the same with `CRATER_GPU_LIMITS=webgpu-default` | 4 / 1 passed |
  | wasm32 `cargo check --release` of `boolcompute --features gpu` and `crater-wasm` (1.93.0) | green, no `simplify*.rs` warnings |
- **Doc corrections in this review.**
  - Hold d1 ran 3 samples per job, not 5.
  - The per-round speed-up ranges were added.
  - A note on the Giant competitor noise was added, and the ratios are
    restated as arithmetic on times.
  - The gpu-cpu lane times were written out.
  - The cluster-root cost was noted.

## Wave 15, round 4: linear chains, sorted fans, speculative validation (2026-11-16)

Branch `gpu-w15/simplification-r4`, commits `975312b6`, `8c287879` and
`3b2c73d2`, merged with origin/dev `6261d5eb` into `cbdae2de`. This is an A/B
against `b45b3736`, which has the same simplification sources as origin/dev
`6261d5eb`. Base and head used separate worktrees and target dirs.
Development screen, not certified matrix evidence. Raw JSON, hold records,
probe outputs, job files and scripts:
results/2026-11-16-windows-w15-simplification-r4/.

**Outcome:**
- Same-hold ABBA, cpu-only lane: 1.32x at Giant, 1.22x on the Huge sphere,
  1.08x on the Huge open grid, and 2.5x to 3.4x on the chain strips from the
  round-3 review.
- Small and Medium are slower: 0.95x and 0.96x in the same ABBA (5.8 % and
  4.3 % more time per call), and 0.99x and 0.97x in the competitor holds.
  The Huge sphere on one thread, where the lookahead is off, is 0.95x.
- Every result is byte-identical to origin/dev: the SHA-256 of the full
  `MeshSimplifyResult` is the same in every timed cell, and the differential
  probes match at 1, 2, 7 and 32 threads.
- The collapse order is still the sequential greedy order. The new
  parallelism only computes ahead of time, and the loop keeps a precomputed
  result only when it provably equals what the loop would compute itself.

### Round-four goals: status

| Goal (round-3 review) | Status |
|---|---|
| O(n) cluster roots | Done. One ascending pass (`resolve_cluster_roots`) replaces both the walk without compression (parallel output) and the path-compressed walk (sequential output). It is exact because every link is `parent[high] = low` with `low < high`. |
| Remove the quadratic chain strip | Partly done. Application and the duplicate scan are now linear per collapse; see the chain rows below. Validation still walks the survivor's whole fan on every collapse, so a row of n collapses still costs O(n²) there (925 ms of 1,353 ms on the 6 x 3,000 strip). |
| Faster open-grid apply phase | Done for apply: 507–511 to 353–378 ms. The grid's general refresh, at about 1.17 s, is unchanged and is now its largest phase. |
| Order-preserving parallelism | Done for regular closed inputs of at least 16,384 triangles with more than one worker thread (speculative batch validation, below). Open inputs, calls from inside a thread pool (x10 members) and single-thread runs still use the plain loop. |

### What changed (all exact)

1. **Cluster roots in O(n).** See the table above. This is the round-3
   review's strip case, where root walks summed to 40M links.
2. **Fan hand-over (more than 32 remapped facets).**
   - When a high-valence vertex retires, each remapped facet contains `high`
     and not `low`, and the remap replaces exactly `high` by `low`.
   - So the two incidence rows are edited once: `high` loses the sorted
     moved set, and `low` gains it in one backward merge
     (`insert_sorted_batch`). Before, each facet cost its own memmove.
   - The rows come out the same.
3. **Sorted duplicate scan (more than 32 affected facets).** The
   validation's duplicate-facet check was a quadratic inline scan. It now
   finds the first position where the sequential scan would meet a repeated
   key, by sorting (key, position) pairs. The other checks run in the same
   order, so the same rejection is reported at the same point.
4. **Refresh filters.**
   - The general refresh visits each facet once (sorted, deduplicated)
     instead of once per touched vertex. The set of edges is the same.
   - The closed refresh leaves out edges at locked vertices, which the
     general refresh rejects before pushing anyway.
5. **Speculative batch validation (lookahead).** This applies to regular
   closed inputs of at least 16,384 triangles with more than one worker
   thread.
   - The loop pops 2,048 queue entries at a time, in queue order.
   - The entries that are current are resolved and validated in parallel
     (64 entries per task) against the state at that point.
   - Each speculation records its closed one-ring: both endpoints and every
     vertex of their active facets, with their versions. It also records the
     refresh priorities of the kept vertex's edges after the collapse.
   - The loop then takes entries in exactly the sequential pop order: the
     larger of the next held entry and the queue top. It uses a speculation
     only if every recorded version is unchanged. Otherwise it validates the
     entry itself.
   - The target-count check, the one input outside the one-ring, is applied
     by the loop with its own count at the point where validation would make
     it.
   - A speculation whose validation read beyond the one-ring (neighbour
     rows, not the closed fast path) is discarded.
   - The proof sketch is the `Speculation` doc comment in `simplify.rs`.
   - On the large spheres a batch holds 350–400 current entries, and the
     loop uses 78 % (Huge) to 92 % (Giant) of their speculations.
   - Batch sizes from 512 to 8,192 and task sizes from 8 to 128 were
     screened in development holds d5–d6.
6. **Tests.**
   - `lookahead_speculation_equals_the_sequential_loop` forces the lookahead
     with batch sizes 1, 2, 3, 17, 512 and 2,048 on spheres, a quantized
     (tie-heavy) sphere and a torus, against the plain loop.
   - `sorted_fan_edits_and_duplicate_scan_match_the_elementwise_ones` checks
     both sorted edits against the element-wise ones.
   - `chain_strip_results_are_unchanged` pins the round-3 (`b45b3736`)
     result hashes of the chain strips.

### Before / after: cpu-only lane, `simplify_mesh` (same-hold ABBA, holds f1–f3)

Each hold ran the jobs in the order origin/dev, head, head, origin/dev.
Values are medians in ms, and "r1 / r2" are the two rounds. The speed-up is
the ratio of the two rounds' means.

Host load during the gate and at lock:
- f1: 15.6 % at lock;
- f2: 26–36 % in the gate, 25.8 % at lock;
- f3: 23–33 % in the gate, 27.2 % at lock.

The free RAM at lock was 35–39 GiB. The chain strip is the flat strip from
the round-3 review, with ratio 0.01.

| Fixture (triangles → result), samples | origin/dev r1 / r2 | head r1 / r2 | Speed-up | Result SHA-256 (both) |
|---|---:|---:|---:|---|
| Small sphere (960 → 480), 31 | 0.975 / 0.973 | 1.007 / 1.053 | 0.95x | `65f2dd40…f44d8b3f` |
| Medium sphere (30,400 → 15,200), 15 | 26.31 / 26.95 | 28.13 / 27.44 | 0.96x | `9d5d9643…8e3105f6` |
| Huge sphere (523,264 → 261,632), 5 | 517.4 / 529.1 | 436.3 / 420.4 | **1.22x** | `9e83e1f2…29ca9c6d` |
| Giant sphere (2,651,904 → 1,325,952), 2 | 2,990.0 / 2,991.6 | 2,273.9 / 2,258.7 | **1.32x** | `46c7e6d1…1e1453f5` |
| Huge open grid (523,264 → 261,632), 5 | 2,846.6 / 2,620.8 | 2,516.7 / 2,528.1 | **1.08x** | `415be4bd…d0f50405` |
| Chain strip 6 x 1,000 (9,990 → 2,014), 5 | 369.7 / 372.8 | 147.3 / 145.3 | **2.54x** | `ee5c7255…4dfe8a49` |
| Chain strip 6 x 3,000 (29,990 → 6,014), 1 | 4,601.7 | 1,353.0 | **3.40x** | `1c7a1c96…0c497ace` |
| Huge sphere, `RAYON_NUM_THREADS=1`, 3 | 792.6 | 834.0 | 0.95x | `9e83e1f2…29ca9c6d` |

The sphere and grid hashes are the round-2 and round-3 hashes. The full
hashes are in the round-2 section and in `f1.jsonl`–`f3.jsonl`.

Phases from each job's profiled call, in ms, shown as origin/dev → head:

| Fixture | Setup | Initial queue | Pop | Validate | Apply | Refresh | Output |
|---|---:|---:|---:|---:|---:|---:|---:|
| Medium sphere | 2–3 → 2 | 1–2 → 1 | 3 → 5–6 | 8 → 10 | 3 → 4 | 7 → 4 | 2–3 → 2 |
| Huge sphere | 25–26 → 23–27 | 16–19 → 14–19 | 81–86 → 107–122 | 181–190 → 133–159 | 55–60 → 73–80 | 149–152 → 45–56 | 18–19 → 19–22 |
| Giant sphere | 137–166 → 120–125 | 83–100 → 79 | 591–1,287 → 677–702 | 994–1,570 → 659–666 | 294–500 → 383–386 | 858–1,347 → 218 | 90–205 → 98–100 |
| Huge open grid | 23–25 → 24 | 17 → 17 | 555–580 → 560–609 | 335–343 → 338–360 | 507–511 → 353–378 | 1,161–1,170 → 1,174–1,225 | 22 → 21 |
| Chain 6 x 1,000 | 3 → 4 | 1 → 1 | 10 → 10–11 | 116 → 91 | 203 → 32 | 32 → 9 | 1 → 1 |
| Chain 6 x 3,000 | 3 → 2 | 1 → 1 | 33 → 34 | 2,027 → 925 | 2,231 → 315 | 292 → 75 | 5 → 2 |

How to read the phases:
- With the lookahead, "pop" includes filling the batch, and "validate"
  includes the parallel speculation.
- Refresh falls by 3–4x on the spheres because the speculated priorities
  replace the rescoring.
- Apply rises on the spheres. The cause was not isolated; likely the
  cache misses that the loop's own validation used to take now land there.
- One origin/dev Giant profiled call (round 2) ran slow in every phase; its
  timed samples did not (2,992 / 3,038 ms).

### Three lanes against the competitors (holds c1–c3)

Crater lanes, all `simplify-gpu-screen` at x1:
- **cpu-only**: `simplify_mesh`, result in host memory.
- **gpu-cpu** (GPU→CPU continuous emit): `GpuPreparedSimplifier::simplify`.
  The GPU seeds the quadrics and initial priorities, and the CPU work inside
  this lane is the topology build plus the whole sequential collapse loop.
  The result is in host memory.
- **gpu-only** (`gpu-seed-only`, GPU preview): the seeding alone, resident
  on the GPU, clock stopped at the fence. This is not a simplification
  result, because the collapse loop is CPU code. It bounds what the GPU stage
  costs. The resident seed was downloaded after the clock and reproduced the
  CPU result.

Every Crater job returned 0, meaning each lane's last result equals
`simplify_mesh` (mesh and complete report).

The competitors had the same fixtures and settings as round 3:
- Trueform 0.9.17 `tf::decimated(0.5)`, parallel (16 TBB threads) and
  sequential;
- MeshLib 3.2.0.29 `decimateMesh` to 50 %.

Manifold has no comparable decimation. On the 960-face sphere MeshLib was
fastest at 0.412 ms, followed by Trueform sequential at 0.627 ms and
Trueform parallel at 0.729 ms. Trueform parallel was fastest at Medium,
Huge and Giant. Paired Small and Medium samples (`results/2026-11-16-windows-w15-simplification-r4/c1.jsonl`)

The holds ran on a busy host:
- CPU load at lock was 21.8 %, 29.3 % and 36.1 %. The 30-s gate never got
  under 20 % in c2 and c3.
- Free RAM at lock was 40, 39 and **12 GiB** (c3).
- Huge has 2 x 3 Crater samples per lane, and Giant has 1. Read those cells
  as approximate.

Medians in ms:

| Size | cpu-only before → after | gpu-cpu (GPU seed + CPU loop) before → after | gpu-only (seed only, no result) after | Trueform parallel | Trueform sequential | MeshLib 3.2.0.29 |
|---|---:|---:|---:|---:|---:|---:|
| Small (960) | 1.00 → **1.01** | 2.75 → **2.34** | 1.54 | 0.729 | 0.627 | 0.412 |
| Medium (30,400) | 29.7 → **30.7** | 37.4 → **35.8** | 7.29 | 7.29 | 8.80 | 9.72 |
| Huge (523,264) | 544 → **481** | 701 → **540** | 29.6 | 122.9 | 308.3 | 216.8 |
| Giant (2,651,904) | 3,286 → **2,703** | 3,357 → **2,434** | 222.9 | 935.8 | 2,108.6 | 1,616.6 |

One-hit / median / p95 / p99 per lane, head, in ms (gpu-cpu includes the
whole CPU collapse loop; gpu-only (seed) is the seeding stage alone and
returns no simplified mesh):

| Size | Lane | one-hit | median | p95 | p99 | samples |
|---|---|---:|---:|---:|---:|---|
| Small | cpu-only | 1.13 | 1.01 | 1.06 | 1.11 | 2 x 200 |
| Small | gpu-cpu | 4.43 | 2.34 | 2.56 | 2.61 | 2 x 200 |
| Small | gpu-only (seed) | 1.60 | 1.54 | 1.57 | 1.62 | 2 x 200 |
| Medium | cpu-only | 32.9 | 30.7 | 37.0 | 37.2 | 2 x 20 |
| Medium | gpu-cpu | 37.1 | 35.8 | 38.9 | 41.9 | 2 x 20 |
| Medium | gpu-only (seed) | 7.90 | 7.29 | 7.46 | 7.77 | 2 x 20 |
| Huge | cpu-only | 437.6 | 481.0 | 555.1 | 555.1 | 2 x 3 |
| Huge | gpu-cpu | 620.1 | 539.5 | 648.6 | 648.6 | 2 x 3 |
| Huge | gpu-only (seed) | 185.1 | 29.6 | 48.5 | 48.5 | 2 x 3 |
| Giant | cpu-only | 2,703 | 2,703 | 2,703 | 2,703 | 1 |
| Giant | gpu-cpu | 2,434 | 2,434 | 2,434 | 2,434 | 1 |
| Giant | gpu-only (seed) | 222.9 | 222.9 | 222.9 | 222.9 | 1 |

The competitors' one-hit, p95 and p99, and origin/dev's lanes, are in
competitor-tables.md (`results/2026-11-16-windows-w15-simplification-r4/competitor-tables.md`).

The following divides the competitor's time by the best Crater
simplification lane after the change (≥ 1 would mean Crater is faster). The
contracts differ, as described in round 2, so these are arithmetic on the
times, not speed-ups under a shared contract:

| Size | Best Crater lane | Trueform parallel | Trueform sequential | MeshLib 3.2.0.29 | Round 3 (vs Trueform parallel) |
|---|---|---:|---:|---:|---:|
| Small | cpu-only | 0.72x | 0.62x | 0.41x | 0.70x |
| Medium | cpu-only | 0.24x | 0.29x | 0.32x | 0.25x |
| Huge | cpu-only | 0.26x | 0.64x | 0.45x | 0.21x |
| Giant | gpu-cpu | 0.38x | 0.87x | 0.66x | 0.29x |

At Giant the "best lane" choice rests on one sample per lane (gpu-cpu
2,434 ms, cpu-only 2,703 ms); with cpu-only the Giant row would read 0.35x,
0.78x and 0.60x.

- **The gap narrows at Huge and Giant.** At Giant, Crater (deterministic
  greedy QEM with full per-collapse checks, provenance and report) is now:
  - 1.15x behind Trueform sequential (round 3: 1.56x);
  - 1.5x behind MeshLib (2.1x);
  - 2.6x behind Trueform parallel at 16 threads (3.45x).

  At Huge it is 1.6x, 2.2x and 3.9x behind the same three. The fastest
  competitor finished ahead of Crater at all four sizes.
- **Lanes.**
  - gpu-cpu is ahead of cpu-only at Giant (2,434 against 2,703 ms, single
    samples) and behind it at the other sizes.
  - gpu-only (the resident seed) is 5–18x below the gpu-cpu lane at
    Medium–Giant. The remainder is the sequential CPU loop, so a 5x GPU lane
    for the full simplification is not reachable while the collapse order
    stays sequential.
  - All lanes give the same result.
- **Determinism.** Crater's hashes are those in the ABBA table. Trueform's output
  counts match the target. Trueform reports no hash.

### Exactness

Base and head binaries were built from `b45b3736` and `cbdae2de`. The
stress build is head with `PARALLEL_SETUP_TRIANGLES = 1` and
`HOT_LIMIT = 8`. It turns on the concurrent setup, the parallel output, the
tier demotion and refill, and the lookahead on every closed input when
threads > 1.

| Probe | Builds | Threads | Result |
|---|---|---|---|
| `simplify_probe` (609 cases, round-2 probe) | base, head, stress | 1, 2, 7, 32 | every line equal; TOTAL `0d65ea1f45d93fb9` in all 12 runs |
| `simplify_probe gpu` (580 cases, gpu-cpu lane `GpuPreparedSimplifier::simplify`) | base, head | 1, 32 | every line equal; TOTAL `0d65ea1f45d93fb9` |
| `review_simplify_probe` (313 cases, round-3 review probe: 16,383–16,385-triangle boundaries, tie-heavy grids/cubes/quantized spheres, soups, chain strips) | base, head, stress | 1, 2, 7, 32 | every line equal; TOTAL `ad11b741a39bff09` in all 12 runs |
| every timed job (f1–f3, c1–c3) | base, head | default | same SHA-256 per fixture; screen lanes equal `simplify_mesh` |

### Gates (head `cbdae2de`, release, under the GPU lock, hold g1)

| Gate | Result |
|---|---|
| `cargo test --release -p crater-mesh --features gpu --lib` (all) | 626 passed, 57 ignored |
| `--test mesh_simplify` | 19 passed, 1 ignored |
| `--test gpu_simplify` / `--test gpu_simplify_dx12` | 4 / 1 passed |
| `CRATER_GPU_LIMITS=webgpu-default`: lib `simplify` filter | 75 passed, 3 ignored |
| `CRATER_GPU_LIMITS=webgpu-default`: `mesh_simplify`, `gpu_simplify`, `gpu_simplify_dx12` | 19 (1 ignored) / 4 / 1 passed |
| wasm32 `cargo build --release -p crater-wasm` | green |
| wasm32 `cargo build --release -p crater-mesh --features gpu` | green; one warning from `simplify.rs` (review: `Lookahead::TASK_ENTRIES` is unused without threads, dead-code warning at `simplify.rs` `impl Lookahead`) |

### Next steps (not done in this round)

- **Medium and single-thread cost.** Medium (30,400 triangles) is 4 %
  slower. The lookahead's batch filling and speculation do not pay at that
  size, so a higher size threshold for the lookahead should be screened. The
  single-thread Huge run is 5 % slower with the lookahead off (3 samples
  each). The cause is not yet isolated.
- **Validation on chains.** The survivor's fan is still walked on every
  collapse. Incremental link and normal bookkeeping for high-valence
  survivors would remove the remaining quadratic term.
- **Open-input lookahead.** The grid's general refresh (about 1.17 s) and
  its validation do not use the speculation, because neighbour-row reads
  fall outside the closed one-ring. Extending the recorded footprint to
  those rows would cover open inputs.
- **x10.** Calls inside a thread pool (the x10 member runs) keep the plain
  loop. Like rounds 2 and 3, this round measured x1 only.

### Review (2026-11-16)

Independent review of head `3720e17d` merged with origin/dev `d1f3c6fd`
(clean merge). Files:
results/2026-11-16-windows-w15-simplification-r4/review/.

**Soundness of the lookahead.** The read set of a closed fast-path
validation is: the endpoints' versions and liveness, quadrics and
positions, their incidence rows and constraint loci, the facets in those
rows (indices, liveness, materials) and the positions of those facets'
vertices; the refresh scores add the touched vertices' quadrics and
positions, all one-ring vertices. `locked`, materials and options never
change in the loop, and the face map is only read by a test-only check.
Take the first collapse after the speculation that writes any of that: it
rewrites only facets containing its retired vertex, edits only the rows of
its endpoints and of its removed facets' third vertices, moves and merges
the loci of its kept vertex only, and bumps both endpoints. Each write
into the read set therefore implies a recorded one-ring vertex changed
version. Versions only grow, a vertex changes them at most once per
collapse (fewer than 2^32 collapses), and a retired vertex never
returns, so there is no ABA. The count check is the only outside input
and the loop applies it in place. The merge of the held batch with the
queue is exact because the queue pops in a total order. Speculation is a
pure function of the batch state, written per slot, so rayon scheduling
cannot change it. Memory is bounded by one 2,048-entry batch.

**Linear cluster roots.** Every write is `cluster_parents[high] = low` from
an edge that is ordered (`sorted_edge`, `edge_from_key`, the parallel
strategy's `other > low` rows), and a retired vertex is never collapsed
again. So every link points to a lower slot, for every input.

**Differential probe** (`review_simplify_probe`, 1,479 cases: 33 meshes,
large closed spheres, tori and lattice cubes in the lookahead lane;
quantized, jittered, 1e-18 and 1e18 scaled and offset coordinates; two
touching cubes (coincident seams, many locked vertices); materials,
attributes, unreferenced vertices; open, flipped, duplicate-facet, finned
non-manifold, grid and chain inputs; tiny meshes; targets from ratio 0
to 1 and counts 1, n-1, n-2; edge/unconstrained placement, allow-all
policies, tight normal/area limits, error limit, `ParallelIndependentSet`):
origin/dev and the merge, `RAYON_NUM_THREADS` 1, 2, 7 and 32, eight runs
with byte-identical output.

**Forced lookahead stress** (review-only test, not committed): the
lookahead forced with batches 1, 2, 7, 64 and 2,048 on 11 adversarial
closed inputs, 30 option sets each (1,650 comparisons), equal to the plain
loop at 1, 2, 7 and 32 threads. A mutant whose recorded one-ring holds only
the two endpoints fails both this test and
`lookahead_speculation_equals_the_sequential_loop`.

**Gates on the merge** (release, `--features gpu`):

| Gate | Result |
|---|---|
| lib (all) | 631 passed, 57 ignored |
| `mesh_simplify` / `gpu_simplify` / `gpu_simplify_dx12` | 19 (1 ignored) / 4 / 1 passed |
| same with `CRATER_GPU_LIMITS=webgpu-default`, plus lib `simplify` filter | 19 (1 ignored) / 4 / 1; lib 75 passed, 3 ignored |
| wasm32 release `-p crater-wasm`, `-p crater-mesh --features gpu` | green; one new warning, `Lookahead::TASK_ENTRIES` unused without threads |

**Parallel strategy against the greedy default, re-measured.** The site
and the feature inventory quote 6.3x / 4.5x / 1.4x (Giant / Huge /
Medium). Those come from the 2026-11-07 screen
([GPU_SIMPLIFY_PARALLEL_SCREEN.md](GPU_SIMPLIFY_PARALLEL_SCREEN.md)),
against the greedy loop as it was before wave 15 (Giant 13,092 ms). Greedy
is now about 6x faster. `simplify-parallel-screen` on the merge, one hold,
both lanes interleaved (2 rounds), x1, ratio 0.5, edge placement, cpu-only
lane, 32 threads, host load 23 %:

| Size | ParallelIndependentSet median ms | greedy median ms | parallel vs greedy |
|---|---:|---:|---:|
| Medium | 39.6 / 40.3 | 29.2 / 30.1 | **0.74x** (greedy faster) |
| Huge | 402.1 / 367.8 | 408.6 / 414.7 | **1.07x** |
| Giant (2 samples) | 1,687 / 1,749 | 2,131 / 2,129 | **1.24x** |

The 6.3x / 4.5x / 1.4x figures are stale and should not be shown.

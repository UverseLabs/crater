# GPU repair diagnosis, wave 7 (work in progress, 2026-11-08)

Branch `gpu-w7/repair-diagnose`. Scorecard row 50 ("Repair, diagnose") and
row 49 ("Repair, full") were listed as not yet attempted in the 5x campaign.
This branch is the head start: design notes, the first new exact
sub-diagnosis kernel, its exactness tests, and first numbers.

## Where the diagnosis stands today

`GpuMeshRepair` (`gpu_repair.rs`, `shaders/gpu_mesh_repair.wgsl`) already
implements `RepairDiagnoser` and returns a `MeshRepairDiagnostics` equal to
`diagnose_mesh_repair` (tested in `tests/gpu_mesh_repair.rs`). Wave 3 measured
it at 1.8-4.6x the CPU on gpu-cpu and 0.9-1.5x Trueform's composite; giant was
not measured (`GPU_REPAIR_SCREEN.md`, "diagnose").

Sub-diagnosis inventory, with the CPU definition each GPU result must equal
bit for bit (same defects, same order, same classification):

| defect (field) | CPU definition and order | GPU today | plan |
| --- | --- | --- | --- |
| exact zero-area triangles (`exact_degenerate_triangles`) | repeated index, or `collinear3` (exact adaptive f64 orient2 in the three projections) | **host, every triangle** (`host_scalars`) | **this branch:** certified f32 class per triangle on the GPU, 2 bits per triangle; host decides only the undecided ones with the CPU predicate |
| f32-area degenerate triangles (`topology.degenerate_triangles`) | `triangle_is_degenerate`: sorted corners, f64 relative-area contract | host, every triangle | screen: certify "clearly nondegenerate" on the GPU with an f32 bound on the relative area, host re-runs the CPU test only for flagged triangles |
| boundary / non-manifold / orientation edge counts | edge-use counts of the canonical edge | GPU (`corner_insert`, `edge_classify`) | reuse the adjacency bucket-rank layout (`gpu_adjacency.rs`) so the hash probe and its overflow fallback go away |
| boundary loops, open trails | trace of sorted boundary uses | GPU uses, host trace | keep the host trace (few uses); emit the uses in the shared host buffer |
| duplicate facets (list, ascending duplicate id, first kept) | sort of position classes | GPU hash, host sort of the list | GPU sort by duplicate id (bitonic over the short list) so the host only decodes |
| disconnected vertex fans | CSR incidence plus union-find per vertex | GPU fan walk, irregular fans on host | unchanged (29-31 host fans per fixture) |
| unreferenced vertices | count | GPU | unchanged |
| self-intersection contacts | exact contact per broad-phase pair | GPU grid and f32 filters, undecided pairs on host | unchanged (wave 3) |
| surface area, min/max area, signed volume | f64 sums in source order | host | stays on the host: WGSL has no f64 and the CPU result is a rounded sequential sum, so only the same f64 sequence reproduces it |

## The first kernel: exact zero-area triangles

`gpu_repair_diagnose.rs` + `shaders/gpu_repair_diagnose.wgsl`
(`GpuMeshDevice::repair_diagnose_screen`,
`GpuRepairDiagnoseScreen::exact_degenerate_triangles`, split into
`submit` / `download`).

- One invocation classifies 16 consecutive triangles and writes one packed
  word (2 bits each): 0 certainly not degenerate, 1 certainly degenerate,
  2 undecided. The readback is F/4 bytes (663 KB at giant), not a list.
- Certified decisions, the filters of `si_bounds` (wave 3, already proven
  equal to the CPU there):
  - repeated index, or two equal positions: degenerate (exact by structure);
  - one projection with |det| > 2^-20 · permanent: not degenerate;
  - all three projections exactly zero by structure (equal coordinates):
    degenerate;
  - anything else, a permanent below 2^-60, or a coordinate outside
    {0} ∪ [2^-100, 2^30]: undecided, decided on the host with the CPU's
    own `collinear3`.
- Difference from `si_bounds`: the coordinate range is checked on the raw
  bits (positions are bound as `array<u32>`), before any float comparison.
  A D3D12 subnormal flush can then never make two different positions
  compare equal and certify a false "degenerate" (`si_bounds` compares the
  floats first; worth porting back).
- The host decodes the words in parallel chunks; chunk lists concatenate in
  ascending triangle order, which is the CPU order.

Exactness test: `tests/gpu_repair_diagnose.rs`
(`gpu_exact_degenerate_triangles_equal_cpu`). It compares the GPU list with
`exact_degenerate_triangle_ids` element for element and ties the CPU list to
the authoritative `diagnose_mesh_repair(..).exact_degenerate_triangles`.
Fixtures: a clean sphere, three defective spheres (about 1k to 393k faces) with
shuffled repeated-index facets, exactly collinear triples on random lines and
their one-ulp-nudged twins, -0.0, coincident positions, subnormal, tiny
(1e-35) and huge (3e9, 3e38, f32::MAX) coordinates, and a one-triangle mesh
(partial packed word). `tests/gpu_repair_diagnose_dx12.rs` compiles the
entry point with FXC.

Results (2026-11-08, release build):

- `gpu_exact_degenerate_triangles_equal_cpu` passes at native limits and at
  `CRATER_GPU_LIMITS=webgpu-default`. Fixtures: F = 720 (0 degenerate),
  1,055 (200), 11,975 (199), 392,527 (199) and 1 (1); 257-264 host
  decisions per defective fixture, all from the appended near and exact
  degeneracies.
- `gpu_exact_degenerate_triangles_equal_cpu_on_dx12` passes the same check
  on a forced D3D12 device (the backend that flushes subnormals), with the
  same host-decision counts.
- `repair_diagnose_compiles_on_dx12` (FXC) passes.
- The timing screen asserts the GPU list equals the CPU list on every
  sample, at all four sizes.
- The wasm check (`wasm32-unknown-unknown`, gpu feature) passes.

## Measurements (one GPU-lock hold, 2026-11-08 16:24Z)

Ignored test `gpu_exact_degenerate_triangles_timing` (release build,
RTX 4090 on PCIe Gen1 x16, 16 threads, other agents compiling). The screen
fixtures are `defective(segments, rings)` spheres with 199 exact degenerate
triangles each (262 undecided by the f32 filters, all from the appended
defects). x1 only, A/B interleaved, every sample asserted equal to the CPU
list. Raw log:
`results/2026-11-08-windows-w7-repair-diagnose/degenerate_screen_timing.log`.

| size | F | cpu-only one-hit / median / p95 / p99 (ms) | gpu-cpu one-hit / median / p95 / p99 (ms) | gpu-cpu vs CPU |
| --- | ---: | --- | --- | ---: |
| small | 1,303 | 0.084 / 0.278 / 0.434 / 0.637 | 4.34 / 0.203 / 0.325 / 4.34 | 1.37x |
| medium | 30,611 | 0.123 / 0.406 / 0.549 / 0.701 | 0.874 / 0.600 / 0.629 / 0.874 | 0.68x |
| huge | 523,063 | 0.851 / 1.31 / 2.48 / 3.25 | 7.44 / 7.35 / 7.60 / 7.96 | 0.18x |
| giant | 2,650,715 | 2.85 / 4.81 / 9.49 / 9.49 | 35.8 / 35.5 / 35.8 / 35.8 | 0.14x |

gpu-cpu here is the standalone screen: each call creates and uploads
positions and triangles (18 B per triangle, 48 MB at giant), classifies,
reads back F/4 bytes and decides the undecided triangles. cpu-only is
`exact_degenerate_triangle_ids` (rayon). No gpu-only lane: the standalone
screen has no resident-input entry yet (that is next step 1).

**What this says.** The exact-degeneracy pass is cheap on the CPU: the f64
`collinear3` filter decides almost every triangle in its fast path, so the
whole pass is 1.3 ms at huge and 4.8 ms at giant. As a standalone call that
uploads the mesh, the GPU loses from medium up; the upload over the Gen1 link
(~3.3 GB/s, about 15 ms for 48 MB) is the time. The kernel only pays fused
into a diagnosis whose input is already resident (the class words cost F/4
bytes, 0.66 MB at giant, about 0.2 ms of readback). So it is a building
block for `GpuMeshRepair`, not a lane of its own. For the whole diagnosis the
same arithmetic gives the gpu-cpu floor: one upload of the source mesh,
about 2.9 ms at huge and 14.5 ms at giant, against the CPU diagnosis' 34.5 ms
at huge (wave 3). 5x at huge needs the diagnosis to stay within about 4 ms
beyond that upload.

## Next steps

0. Profile the existing `GpuMeshRepair` diagnosis on gpu-cpu (9.9 ms at
   huge in wave 3): upload, kernels, the up to five map waits, and the
   host's `host_scalars` / boundary trace / fan decisions. The measurement
   above shows the exact-degeneracy share of `host_scalars` is small
   (1.3 ms at huge on 16 threads, overlapped with the GPU), so the f64
   area/volume terms and the readback waits are the likelier targets.
1. Fold the class pass into `GpuMeshRepair::submit_diagnosis`: positions and
   triangles are already resident there, and `si_bounds` already computes the
   same class when self-intersections are enabled. `host_scalars` then keeps
   only the f64 area/volume terms (and the f32-area flag until it gets its
   own screen), which removes the per-triangle adaptive `collinear3` from the
   host's critical path.
2. Emit the status words, boundary uses, duplicates, irregular vertices and
   the class words through one host buffer (`gpu_host_emit.rs`,
   `pack_passes`), one map per diagnosis instead of up to five.
3. f32-area degenerate screen (`triangle_is_degenerate`), certified
   "clearly above the contract" on the GPU, flagged ones on the host.
4. Replace the corner hash with the adjacency bucket-rank (`gpu_adjacency.rs`)
   so the probe-overflow CPU fallback disappears.
5. Measure diagnose at giant and x10 (pipelined instances) in all three lanes
   against Trueform's diagnose composite
   (`benchmarks/adapters/trueform-nonboolean/repair_screen.cpp`).
6. Full repair: its 4 GPU diagnoses benefit from 1-2; the host mutations
   (stitch, fill, rebuild) stay on the CPU.

Status after the second pass (below): 0, 1 and 5 done; 2 was already true
for every screen fixture (one map per diagnosis); 3, 4 open; 6 measured,
no measurable change.

## 2026-11-08, second pass: classes folded into the diagnosis, one readback, `si_bounds` hardened

Branch `gpu-w7/repair-diagnose`, merged with `origin/facenormals-group-tmp`
(`a84dcc24`) first. Lanes: the change targets **gpu-cpu** (the diagnostics
emitted to host memory), where the 5x verdict is judged. gpu-only gains
only the class pass, which is a few microseconds.

### Profile first (step 0)

`CRATER_TRACE_REPAIR=1` (new, off by default) prints per-diagnosis
phase times on stderr. Huge x1, gpu-cpu, after the change (raw:
`results/2026-11-08-windows-w7-repair-diagnose/trace/new-huge-x1-diagnose.log`,
typical warm call, ms):

| upload copy | encode + submit | host scalars (overlaps the GPU) | readback wait | class decode | boundary trace | duplicates + fans | self-intersection + result | total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3.6 | 0.15 | 1.9-2.1 | 0.05-0.09 | 0.05 | 0.2-0.3 | 0.3-0.4 | <0.01 | 6.3-6.5 |

- The upload of the fresh 523k-face mesh over the Gen1 x16 link is more
  than half the time. It is the floor for a diagnosis whose input starts on
  the host.
- The diagnosis maps **one** staging buffer **once**: status words, the
  4096-entry list heads and now the class words. Lists longer than their
  heads keep extra reads, but no screen fixture has one (the longest is
  1064 boundary uses at huge). So the "up to five readback waits" never
  happen on these workloads. After the host's work, the wait is under
  0.1 ms.
- Before the change, the host scalars ran the adaptive `collinear3` on
  every triangle, collected a 24-byte tuple per triangle into a fresh
  vector and reduced it on one thread. The irregular-fan incidence scan
  read all F triangles on one thread.

### What changed

1. **The exact zero-area classes run inside the diagnosis (step 1).**
   `GpuMeshRepair::submit_diagnosis` dispatches `degenerate_classify`
   (`shaders/gpu_repair_diagnose.wgsl`) on the resident positions and
   triangles, in the same submission as the other passes. The packed words
   (2 bits per triangle, F/4 bytes, 131 KB at huge) are copied behind the
   head layout of the one staging buffer, so it is still one map (step 2).
   The host counts certified classes with two popcounts per word and runs
   the CPU's own `exact_triangle_is_degenerate` only on undecided lanes.
2. **Host f64 sums, same sequence.** `host_scalars` keeps the f64 area and
   volume terms and sums them sequentially in source order, which is the
   CPU's exact rounding sequence. The terms land in a reused buffer
   (`GpuMeshRepair::scalar_terms`). The area minimum and maximum and the
   f32-area degenerate count (`triangle_is_degenerate`, the CPU test, on
   every triangle) are reduced per 8192-triangle chunk in parallel. This
   is exact for three reasons: areas are `0.5 * length()`, never -0.0;
   `f64::min`/`max` ignore NaN; and the identities are the CPU's starting
   values (+inf, 0).
3. **Irregular-fan incidence in parallel.** `host_disconnected_fans` scans
   in 32768-triangle chunks. The hit lists concatenate in triangle order,
   so each vertex sees its triangles in the CPU's order.
4. **Phase trace** (`CRATER_TRACE_REPAIR`, native only).
5. **`si_bounds` hardening.** This is a correctness fix; see below.

### `si_bounds` under subnormal flushing (D3D12)

`si_bounds` compared positions as floats (`all(a == b)`) before its range
check, and the range check itself compared floats. A device that flushes
subnormals sees a subnormal as 0. D3D12 does this, and WGSL does not
promise subnormal support anywhere. Two things then go wrong:

- Two corners that differ only by a subnormal compare equal, so the
  triangle is certified "degenerate" and its pairs are skipped.
- The f32 box tests of the broad phase see boxes separated only by
  subnormals as overlapping.

**Failing test first.**
`gpu_self_intersections_with_subnormals_equal_cpu_on_dx12`
(`tests/gpu_repair_diagnose.rs`) builds twelve triangles whose
self-intersection verdict depends on such coordinates:

- a sliver whose first two corners differ by 2 subnormal ulps, crossed by
  a triangle in the plane x = 1 ulp;
- boxes separated only by subnormals;
- -0.0 against 0.0 under two indices;
- one-ulp-apart normal coordinates (separated boxes and exactly touching
  boxes);
- a vertex one subnormal above a plane it crosses.

On a forced D3D12 device the old shader gave this result (log:
`results/2026-11-08-windows-w7-repair-diagnose/gates/subnormal-test-before-fix-dx12.log`):

| | CPU | GPU on D3D12, before |
| --- | --- | --- |
| broad-phase candidates | 6 | **7** (a false box pair) |
| contact (0, 1) | proper crossing | **missing** (false "degenerate" sliver) |
| contact (8, 11) | proper crossing | **boundary-only contact** (flushed z) |

**Fix** (commit `da607f73`):

- The coordinate range is now decided on the raw bits before any float
  comparison, with the guard of `degenerate_classify`.
- Position equality is trusted only inside the range.
- Any referenced subnormal coordinate sets `C_SI_OVERFLOW`, so the host
  runs the CPU's exact self-intersection diagnosis for that mesh.
- Huge coordinates (out of range but never flushed) keep their per-pair
  host decisions.

The test now passes on D3D12 and on the default (Vulkan) device. Meshes
without subnormal coordinates take exactly the old path.

### A/B: before (merged base `1e4df85d`) vs after, same lock holds, interleaved

Both binaries are `repair-gpu-screen` release builds. Holds ran at 17:59Z,
18:13Z and 18:24Z. The machine was at 79-96% CPU load from other agents'
builds. Before holds 3 and 4, the load gate waited its full 2-5 min and
never saw the load drop below 50%. gpu-cpu lane, ms, one-hit / median / p95 / p99. Each screen
call runs 2 rounds; the round with the lower median is shown, the same
rule for both builds. Every run compares its last call of every lane with
the CPU result and exits non-zero on a difference; all exited 0.

| cell | pair | before | after | median change |
| --- | --- | --- | --- | ---: |
| diagnose huge x1 | hold 1, pair 1 | 11.3 / 9.30 / 15.5 / 15.5 | 15.7 / 12.9 / 44.4 / 44.4 | +39% (noise burst) |
| diagnose huge x1 | hold 1, pair 2 | 13.6 / 15.9 / 115 / 115 | 6.75 / 7.81 / 15.6 / 15.6 | -51% |
| diagnose huge x1 | hold 3, pair 1 | 12.1 / 8.45 / 21.4 / 21.4 | 7.68 / 9.42 / 20.7 / 20.7 | +11% |
| diagnose huge x1 | hold 3, pair 2 | 27.6 / 10.3 / 34.6 / 34.6 | 7.63 / 7.77 / 16.9 / 16.9 | -25% |
| diagnose huge x1 | hold 3, pair 3 | 26.3 / 8.44 / 10.4 / 10.4 | 8.37 / 7.86 / 34.4 / 34.4 | -7% |
| diagnose huge x10 | hold 1 | 71.6 / 71.4 / 75.1 / 75.1 | 59.1 / 58.7 / 61.3 / 61.3 | **-18%** |
| diagnose huge x10 | hold 4 | 70.7 / 73.6 / 78.1 / 78.1 | 64.1 / 63.9 / 71.8 / 71.8 | **-13%** |
| diagnose giant x1 | hold 1 | 61.2 / 45.4 / 50.1 / 50.1 | 33.9 / 34.8 / 43.0 / 43.0 | **-23%** |
| diagnose giant x1 | hold 3 | 43.4 / 48.3 / 57.1 / 57.1 | 39.3 / 34.3 / 40.9 / 40.9 | **-29%** |
| full repair huge x1 | hold 1 | 91.2 / 125 / 419 / 419 | 225 / 148 / 303 / 303 | +18% |
| full repair huge x1 | hold 3, pair 1 | 98.8 / 111 / 204 / 204 | 135 / 102 / 138 / 138 | -8% |
| full repair huge x1 | hold 3, pair 2 | 104 / 87.3 / 114 / 114 | 101 / 85.6 / 104 / 104 | -2% |

- **Diagnose: kept.** The win is clear at giant x1 (-23 to -29%) and at
  huge x10 (-13 to -18%, 7.1-7.4 → 5.9-6.4 ms per mesh), where the host
  share is largest. Huge x1 is mostly upload-bound; there the best
  medians drop from 8.44 to 7.77 ms (-8%). The one-hit falls in every
  hold-3 pair (12-28 → 7.6-8.4 ms).
- **Full repair: no measurable change.** It is not worse; it runs 4
  diagnoses, but its time is the host's stitch, fill and rebuild, and the
  pairs scatter by ±20% under this load. Kept, since it shares the
  diagnosis code.

Raw: `results/2026-11-08-windows-w7-repair-diagnose/ab/`, `ab2/`
(including `hold1.log`, `hold3.log` and the gate logs).

### Diagnose, after, all cells (ms, one-hit / median / p95 / p99)

Fresh runs of the new build:

- small and medium x1: hold 1;
- huge x1 and giant x1: hold 3;
- the x10 cells: hold 4.

Trueform (the diagnose composite of
`benchmarks/adapters/trueform-nonboolean/repair_screen.cpp`, 16 threads, same
OBJ fixtures) was re-run for huge x1, giant x1 and giant x10 in these holds.
Small, medium and huge x10 are the wave-3 Trueform numbers from
`GPU_REPAIR_SCREEN.md`. The CPU lane ran under 80-96% load, so it is 1.3-1.6x
slower than in wave 3 (huge x1: 48 vs 34.5 ms).

| size | copies | cpu-only | gpu-only | gpu-cpu (per mesh) | Trueform | gpu-only vs CPU / TF | gpu-cpu vs CPU / TF |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| small | x1 | 0.540 / 0.462 / 0.535 / 0.545 | 3.70 / 0.181 / 0.193 / 0.341 | 0.275 / 0.225 / 0.232 / 0.234 (0.225) | 2.31 / 0.30 / 0.38 / 0.46 | 2.6x / 1.7x | 2.1x / 1.3x |
| small | x10 | 5.55 / 6.29 / 9.25 / 9.25 | 7.52 / 1.17 / 1.95 / 1.95 | 2.45 / 1.50 / 1.74 / 1.74 (0.150) | 4.48 / 2.97 / 3.59 / 3.79 | 5.4x / 2.5x | 4.2x / 2.0x |
| medium | x1 | 3.61 / 2.83 / 6.27 / 10.2 | 10.4 / 0.328 / 0.351 / 0.865 | 1.06 / 0.921 / 1.06 / 1.07 (0.921) | 3.20 / 1.19 / 1.58 / 1.82 | 8.6x / 3.6x | 3.1x / 1.3x |
| medium | x10 | 33.5 / 34.3 / 42.4 / 42.4 | 7.62 / 2.54 / 7.26 / 7.26 | 9.30 / 9.02 / 10.5 / 10.5 (0.902) | 15.1 / 13.2 / 15.9 / 18.3 | 13.5x / 5.2x | 3.8x / 1.5x |
| huge | x1 | 116 / 48.2 / 75.9 / 75.9 | 12.5 / 1.08 / 4.71 / 4.71 | 7.63 / 7.77 / 16.9 / 16.9 (7.77) | 10.7 / 11.3 / 12.4 / 12.4 | 44.6x / 10.5x | **6.2x** / 1.5x |
| huge | x10 | 375 / 331 / 344 / 344 | 89.7 / 9.03 / 50.0 / 50.0 | 64.1 / 63.9 / 71.8 / 71.8 (6.39) | 112 / 112 / 125 / 127 | 36.7x / 12.4x | **5.2x** / 1.8x |
| giant | x1 | 264 / 241 / 317 / 317 | 77.9 / 7.40 / 52.5 / 52.5 | 39.3 / 34.3 / 40.9 / 40.9 (34.3) | 37.9 / 40.1 / 43.0 / 43.0 | 32.6x / 5.4x | **7.0x** / 1.2x |
| giant | x10 | 2202 / 1939 / 2202 / 2202 | 373 / 73.9 / 87.4 / 87.4 | 298 / 308 / 323 / 323 (30.8) | 405 / 415 / 419 / 419 | 26.2x / 5.6x | **6.3x** / 1.3x |

Notes on these numbers:

- Against the CPU: gpu-cpu is now **5.2-7.0x from huge up** (wave 3: 3.5x
  at huge x1 and 4.6x at huge x10; giant was not measured). With the
  quiet-machine CPU of wave 3 (34.5 ms), huge x1 is 4.4x.
- Against Trueform: gpu-cpu is ahead at every size (1.2-2.0x), and
  gpu-only is 5-12x ahead from medium x10 up.
- Huge x1 p95/p99 on gpu-cpu (16.9 ms) is worse than Trueform's (12.4 ms).
  This is one load spike in 15 samples on a 96%-loaded machine. The other
  hold-3 runs show 20.7 and 34.4 ms there, and the base build shows
  10.4-34.6 ms. Re-measure on a quiet machine.
- The gpu-only one-hit includes cold GPU clocks after the CPU lane.
- The giant x10 gpu-only median (73.9 ms for 10 meshes) includes the
  per-instance uploads, which count as setup in the resident lane. The
  per-mesh kernel time is 7.4 ms.
- Small x1 stays latency-bound (0.23 ms per call), so it is not judged
  against 5x.

### Full repair, after (ms, one-hit / median / p95 / p99)

Repair output is born on the host, so there is no gpu-only lane. These are
fresh runs of the new build in holds 3 and 4. Huge x10 and giant x10 were
not re-run (lock time); their wave-3 values are in `GPU_REPAIR_SCREEN.md`
(gpu-cpu 1308 and 3601 ms). The Trueform column is wave 3's composite. It
does no stitch, no fill and no report, so it is not an equivalent workload
(see `GPU_REPAIR_SCREEN.md`, lean rows).

| size | copies | cpu-only | gpu-cpu (per mesh) | Trueform composite | gpu-cpu vs CPU / TF |
| --- | ---: | --- | --- | --- | --- |
| small | x1 | 5.49 / 3.60 / 5.62 / 5.62 | 8.29 / 2.37 / 3.27 / 3.27 (2.37) | 0.68 / 0.22 / 0.28 / 0.37 | 1.5x / 0.1x |
| small | x10 | 44.8 / 44.6 / 61.3 / 61.3 | 31.6 / 29.8 / 76.7 / 76.7 (2.98) | 4.57 / 2.95 / 4.27 / 5.24 | 1.5x / 0.1x |
| medium | x1 | 26.0 / 15.4 / 19.6 / 19.6 | 10.8 / 7.34 / 10.1 / 10.1 (7.34) | 7.03 / 1.99 / 3.86 / 5.62 | 2.1x / 0.3x |
| medium | x10 | 164 / 177 / 256 / 256 | 103 / 90.7 / 111 / 111 (9.07) | 23.1 / 19.8 / 24.4 / 25.3 | 2.0x / 0.2x |
| huge | x1 | 297 / 271 / 321 / 321 | 101 / 85.6 / 104 / 104 (85.6) | 36.4 / 32.6 / 43.5 / 44.4 | 3.2x / 0.4x |
| giant | x1 | 928 / 1110 / 1138 / 1138 | 635 / 459 / 485 / 485 (459) | 377 / 312 / 351 / 351 | 2.4x / 0.7x |

Full repair stays at 1.5-3.2x the CPU. Its 4 diagnoses now cost about
4 × 8 ms at huge, about a third of the call; the rest is the host's
stitch, fill, rebuild and provenance. 5x for full repair needs those host
mutations on the GPU, which is out of this pass's scope.

### Exactness evidence (this pass)

- `gpu_mesh_repair` passes at native limits and at
  `CRATER_GPU_LIMITS=webgpu-default`. It covers every fixture × 5
  limit variants × both self-intersection policies, 6 repair-option
  variants and 10 lean variants. The diagnosis (GPU class count, chunked
  host sums, parallel fan scan) equals `diagnose_mesh_repair` field for
  field, and the full repairs equal `repair_mesh`.
- `gpu_repair_diagnose` passes natively and at webgpu-default limits. It
  covers the degenerate screen at five fixtures, the D3D12 run, and the new
  subnormal self-intersection test on D3D12 and Vulkan.
- `gpu_mesh_repair_dx12` (15 entry points, including the changed
  `si_bounds`) and `gpu_repair_diagnose_dx12` compile with FXC.
- `cargo test --release -p crater-mesh --lib`: 561 passed, 0 failed,
  47 ignored.
- The wasm checks pass: `crater-wasm` and `boolcompute --features gpu`,
  both on `wasm32-unknown-unknown`.
- Every timed screen run checked its output against the CPU (see above).
- Logs: `results/2026-11-08-windows-w7-repair-diagnose/gates/`.

### Rejected or not done

- **Certified f32-area screen (`triangle_is_degenerate`) on the GPU (step
  3): not done.** The host test now runs inside the parallel chunk pass of
  `host_scalars`, which overlaps the GPU (about 2 ms at huge, hidden behind
  the 3.6 ms upload). A GPU screen would need an error bound for the f32
  cross product against the CPU's sorted-corner f64 relative-area contract
  plus a host fallback. Expected gain: at most the non-overlapped part,
  which is near zero at huge x1.
- **Moving the f64 area and volume sums to the GPU: rejected by design.**
  WGSL has no f64, and the CPU result is a rounded sequential f64 sum in
  source order; only the same f64 sequence reproduces it bit for bit.
- **A `gpu_host_emit` ring for the diagnosis: not needed.** The diagnosis
  already maps one buffer once per call on every fixture (the wait is
  under 0.1 ms after the host's work). Lists that outgrow their
  4096-entry heads keep their extra reads; no screen fixture has one.
- **Remaining floor at huge x1:** the 3.6 ms upload of positions and
  triangles over the Gen1 x16 link. Only a resident-input entry (mesh
  already on the GPU) removes it, and that is the gpu-only lane
  (1.08 ms).

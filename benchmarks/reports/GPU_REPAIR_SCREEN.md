# GPU mesh repair vs CPU and Trueform (2026-11-07, wave 3)

> **2026-11-16 update (full repair at Small and Medium, wave 15):** see the
> section "2026-11-16: full repair at Small and Medium" at the end, and its
> second Medium pass (`cd87fd78`). In interleaved holds against the base,
> `repair_mesh_flat` is 5.8-6.1x faster at Small x1 and 1.3-1.8x at Medium x1
> on the gpu-cpu lane, and the CPU repair is 10-12x faster at Small, 5.5-7.7x
> at Medium and 4.4-5.4x at Huge, bit-identical. **The gpu-cpu lane of the full
> repair computes on the CPU below 60,000 triangles** (`GpuMeshRepair::repair`
> and `repair_flat` run the CPU pipeline there, with the same result), so its
> Small and Medium numbers are CPU numbers; the full repair has no gpu-only
> lane. On a quiet machine (`w15f3`, 10-15 % load) Crater's full repair is
> level with the Trueform composite at Medium x1 (0.77-1.09x of its speed across
> both lanes, from
> about 0.45x before this wave), and the composite is ahead at Small x1 (we are
> at 0.88-0.95x) and at x10 (Small 0.82-0.93x, Medium 0.75-0.99x). At Huge x1,
> on the GPU pipeline, the gpu-cpu lane is 1.7-2.1x the composite in the same
> hold (`w15f4`). The composite does less work; what it does and does not do is
> listed in that section.

> **2026-11-15 update (full repair, wave 14 resume):** see the section
> "2026-11-15: full repair, derived stitch diagnosis, upload hints, compact
> vertex sources, packed triangles" at the end. In the same holds,
> `repair_mesh_flat` on the gpu-cpu lane is 1.33-1.56x faster than wave 12
> at Huge across both rounds and both holds (33.9-34.0 -> 21.7-22.9 ms x1
> in round 1, 345 -> 229 ms x10) and 1.7x at Giant (134 -> 77.8 ms x1,
> 1572 -> 906 ms x10, the latter from 3 samples). Huge now passes 5x
> against the cpu-only lane of the same build (5.9x; 5.3x in a sustained
> stream). At Huge x1, warm, Crater's full repair is level with the
> Trueform composite on the median only: about 1.15x (1.13-1.18x in the
> standard cells, parity in a sustained stream). Trueform is ahead on the
> first call (our first call is 0.68-0.84x of its speed), the maxima are
> level, and Huge x10 is parity. The composite does less work (`tf::cleaned` plus boundary edges and paths: no hole
> fill, no stitch certificate, no before/after diagnosis, no provenance;
> its output still has 36 boundary edges in 12 loops), and it ran last in
> each group, not interleaved. Giant is at 9-11x the CPU and 2.9x the
> composite at the median (x1). Trueform leads at Medium and Small. The
> review pass (2026-11-16, `6ad9864d`) adds a measured cutoff that keeps
> the derived diagnosis off duplicate-heavy meshes, re-checks the other
> workloads against the base, and compares `lean` with Trueform
> interleaved; see "Review pass" in that section.

> **2026-11-09 update (full repair, wave 12):** see the section "2026-11-09:
> full repair, flat provenance report and GPU stitch remap" at the end.
> With the new `repair_mesh_flat` / `GpuMeshRepair::repair_flat` (same
> information, flat provenance), the gpu-cpu lane is 1.6x faster than wave
> 11 at Giant. It beats the same-hold Trueform composite at Giant x1
> (122-124 vs 196-203 ms) and x10 (1381 vs 1874 ms), and it is 5.5-6.0x the
> CPU there. Trueform still leads from Huge down.

> **2026-11-08 update (diagnose and full repair):** see
> `GPU_REPAIR_DIAGNOSE_WIP.md`, section "2026-11-08, second pass". The
> exact zero-area classes now run in the GPU diagnosis, and `si_bounds`
> was hardened against subnormal flushing on D3D12. On the gpu-cpu lane,
> the diagnosis is now 5.2-7.0x the CPU from huge up and ahead of Trueform
> at every size: huge x1 7.77 vs 11.3 ms, giant x1 34.3 vs 40.1 ms, giant
> x10 308 vs 415 ms. Full repair did not change measurably.

`GpuMeshRepair` (module `gpu_repair`, `shaders/gpu_mesh_repair.wgsl`) speeds
up inventory row 36. Wave 3 (branch `gpu-w3/repairfast`) adds four things:

1. **A like-for-like preset.** `LeanRepairOptions::trueform_equivalent()`
   runs exactly the steps of Trueform's repair composite (`cleaned` +
   `boundary_paths`):
   - exact position weld;
   - removal of facets with a repeated welded index (and exact zero-area
     facets);
   - any-winding duplicate removal, keeping the first;
   - compaction;
   - then the boundary edges and boundary loops of the cleaned mesh.

   There is no stitch, no hole fill and no report. `lean_repair_mesh` is the
   CPU version. `GpuMeshRepair::lean_repair_submit` / `lean_repair_resident`
   chain the resident GPU cleanup output into the repair's boundary passes.
   The output counts equal Trueform's at every size (faces, boundary edges,
   loops).
2. **A faster host side of the full repair.**
   - The CPU diagnosis runs in parallel: duplicates by a sort of position
     classes, vertex fans by CSR incidence and a per-vertex union-find, and a
     parallel edge-event sort.
   - The CPU diagnoser answers a repeated diagnosis of the same geometry from
     its last result, as the GPU diagnoser already did.
   - Hole caps are certified by an incremental index (`FillIndex`) instead of
     a whole-mesh diagnosis per hole. The index covers only the loop
     vertices and takes the edge totals of the diagnosis already at hand.
   - Identity vertex provenance needs no per-vertex allocation, and the
     report's per-item vectors are built in parallel.
   - A full repair now runs 4 GPU diagnoses (2 more are cached), down from
     18.
3. **Giant repair cells** are measured.
4. **Full self-intersection sets at huge and giant.**
   `max_candidate_pairs` now bounds the bounding-box-overlap pairs, which
   are counted, not stored. They are enumerated in an exact power-of-two
   grid that streams pairs straight into the narrow phase, on the CPU (rayon)
   and on the GPU. Huge and giant (3.8M and 19.7M box pairs) are now computed
   in full under the default limits. Wave 2 returned `ResourceLimit` there,
   because it counted x-sweep candidates, which exceeded 50M.

**The output is unchanged and exact.** Two checks confirm it:

- An old-vs-new dump of every fixture, limit variant and repair option is
  identical. It covers diagnoses with self-intersections disabled and
  enabled, plus repaired meshes and reports.
- GPU equality passes at native and webgpu-default limits, including the
  lean preset.

## What runs where

| phase | GPU | host |
| --- | --- | --- |
| edge incidence | Corner hash insert, edge classification (boundary, non-manifold and orientation counts, boundary uses) | none |
| vertex fans | Incidence scan and fan walk | Irregular fans only (`host_fan_decisions`) |
| duplicates, weld keys | Position-key weld, duplicate-face hash | none |
| scalar sums | none | f64 area and volume sums in source order, computed with rayon while the GPU runs |
| self-intersection broad phase | Bounds and exact degeneracy class. Exact power-of-two grid (cell = 4 × the median extent octave), with each pair counted and tested once in the cell holding its box-intersection low corner. The 64-bit box-pair count is the `max_candidate_pairs` measure | none |
| self-intersection narrow phase | The CPU's exact contact test as f32 filtered predicates (see Exactness) | Undecided pairs, decided with the CPU's exact adaptive predicates under rayon (`host_pair_decisions`) |
| lean repair | Exact cleanup (`GpuPreparedMeshCleanup`), then corner insert and edge classification on its resident output | Boundary loop trace |
| full repair | 4 whole-mesh diagnoses | Duplicate removal, stitching, planar fill (incremental certificate), rebuild, reports and provenance |

Limit errors match the CPU exactly. Box-overlap pairs are checked first,
then contacts, each with required = max + 1.

## Exactness

The self-intersection decisions use **exact predicates. No tolerance is
involved.**

The GPU accepts an f32 sign only when a conservative error bound certifies
it:

- orient3 requires |det| > 2^-19 · permanent;
- orient2 requires |det| > 2^-20 · permanent;
- a permanent below 2^-60 counts as undecided.

The GPU also accepts exact zeros, but only when it recognizes them
structurally. Every other pair is decided on the host by the CPU's exact
adaptive predicates. Those predicates now use stack expansions with the same
arithmetic as before.

**The GPU result is identical to the CPU's.** `tests/gpu_mesh_repair.rs`
asserts exact equality at native limits and at webgpu-default limits. It
covers every fixture, with five limit variants and six repair-option
variants, plus ten lean-option variants (including host-fallback cleanup
modes).

## Lanes

Three lanes are measured, all under the shared GPU lock:

- **gpu-only.** Input resident on the GPU; the clock stops at the completion
  fence. The result is downloaded afterwards, outside the clock, and checked
  against the CPU.
  - lean: the clock stops once the cleaned mesh and its boundary uses are
    resident.
- **gpu-cpu.** Each call uploads its input and emits the complete result to
  host memory inside the clock.
  - lean: `upload_source`, cleanup, boundary pass, then one wait for the
    cleaned mesh and the boundary.
  - x10, when copies × F ≤ 6M: one pipelined instance per copy. The table
    shows the median per call; the sustained per-mesh time is median /
    copies.
- **cpu-only.** The CPU function, per copy.

Full repair has no gpu-only lane, because its output is born on the host.
The **5x verdict for host-facing use is judged on gpu-cpu**.

**Trueform 0.9.17** composites
(`benchmarks/adapters/trueform-nonboolean/repair_screen.cpp`, mimalloc, 16
threads):

- **repair:** cleaned mesh plus boundary paths. This is the like-for-like
  counterpart of our **lean** workload. It does less than our full
  **repair**, which also stitches, fills 13-16 holes, and builds reports and
  provenance.
- **si:** `intersections_within_polygons`, with a tree, face membership and a
  manifold edge link.
- **diagnose:** face membership, boundary edges and paths, non-manifold
  edges, and a unique-faces mask.

Trueform's si and diagnose counts follow its own semantics and are not
expected to equal ours.

Inputs are the repair-screen defective meshes (holes, non-manifold fans,
duplicates, seams) at four sizes; x10 means ten distinct copies per call. The
screen binary uses mimalloc, like the feature-matrix binaries and the
Trueform runner.

Hardware: RTX 4090 on a PCIe Gen1 x16 host link, 16 CPU threads, Windows,
wgpu 30 (dx12). Speedup columns compare the best median round with the CPU
median and the Trueform median.

Raw JSON and logs are in `results/2026-11-07-windows-repairfast/`. Wave 2
results are in `results/2026-11-07-windows-repair/`.

## Results (ms)

### lean

| size | copies | cpu-only one-hit / median / p95 / p99 | gpu-only one-hit / median / p95 / p99 | gpu-cpu one-hit / median / p95 / p99 (sustained per mesh) | Trueform one-hit / median / p95 / p99 | gpu-only vs CPU / TF | gpu-cpu vs CPU / TF |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| small | x1 | 0.36 / 0.28 / 0.28 / 0.29 | 2.01 / 0.30 / 0.42 / 0.82 | 0.71 / 0.34 / 0.42 / 0.66 (0.34) | 0.85 / 0.25 / 0.37 / 1.39 | 0.9x / 0.8x | 0.8x / 0.7x |
| small | x10 | 2.52 / 2.79 / 3.65 / 6.07 | 4.34 / 2.20 / 3.31 / 4.76 | 4.77 / 3.51 / 7.58 / 11.7 (0.35) | 2.70 / 2.81 / 6.32 / 9.75 | 1.3x / 1.3x | 0.8x / 0.8x |
| medium | x1 | 11.6 / 16.3 / 58.7 / 83.2 | 1.75 / 0.31 / 0.33 / 0.33 | 1.08 / 0.83 / 1.09 / 1.69 (0.83) | 5.96 / 2.52 / 5.99 / 8.00 | 51.9x / 8.0x | 19.7x / 3.0x |
| medium | x10 | 343 / 176 / 392 / 410 | 9.77 / 2.78 / 3.17 / 5.06 | 11.1 / 8.42 / 9.69 / 11.1 (0.84) | 60.0 / 36.9 / 72.3 / 84.1 | 63.4x / 13.3x | 20.9x / 4.4x |
| huge | x1 | 218 / 150 / 182 / 188 | 17.8 / 0.56 / 0.99 / 4.65 | 7.85 / 8.08 / 8.44 / 8.93 (8.08) | 40.6 / 29.6 / 38.8 / 39.0 | 267.3x / 52.8x | 18.6x / 3.7x |
| huge | x10 | 2152 / 1702 / 2029 / 2029 | 157 / 5.16 / 7.88 / 56.7 | 80.9 / 87.7 / 97.9 / 99.4 (8.77) | 447 / 404 / 612 / 660 | 329.7x / 78.3x | 19.4x / 4.6x |
| giant | x1 | 1143 / 1161 / 1223 / 1223 | 104 / 4.58 / 24.7 / 24.7 | 41.9 / 40.4 / 41.1 / 41.1 (40.4) | 287 / 311 / 401 / 401 | 253.5x / 67.9x | 28.8x / 7.7x |
| giant | x10 | 12115 / 12359 / 12625 / 12625 | 68.4 / 47.5 / 129 / 129 | 457 / 477 / 496 / 496 (47.7) | 2619 / 2518 / 2862 / 2862 | 260.0x / 53.0x | 25.9x / 5.3x |

- small: V=526 F=968; lean: F 956 boundary 36 loops 12 trails 0; host pair decisions 0, host fan decisions 0; Trueform counts [956, 36, 12, 0]
- medium: V=15374 F=30408; lean: F 30396 boundary 36 loops 12 trails 0; host pair decisions 0, host fan decisions 0; Trueform counts [30396, 36, 12, 0]
- huge: V=262158 F=523272; lean: F 523260 boundary 36 loops 12 trails 0; host pair decisions 0, host fan decisions 0; Trueform counts [523260, 36, 12, 0]
- giant: V=1327118 F=2651912; lean: F 2651900 boundary 36 loops 12 trails 0; host pair decisions 0, host fan decisions 0; Trueform counts [2651900, 36, 12, 0]

### si

| size | copies | cpu-only one-hit / median / p95 / p99 | gpu-only one-hit / median / p95 / p99 | gpu-cpu one-hit / median / p95 / p99 (sustained per mesh) | Trueform one-hit / median / p95 / p99 | gpu-only vs CPU / TF | gpu-cpu vs CPU / TF |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| small | x1 | 3.23 / 3.08 / 3.88 / 4.24 | 5.69 / 0.50 / 0.56 / 0.69 | 0.76 / 0.61 / 0.79 / 0.97 (0.61) | 11.6 / 0.78 / 1.32 / 2.17 | 6.2x / 1.6x | 5.1x / 1.3x |
| small | x10 | 33.1 / 32.1 / 38.4 / 40.6 | 21.0 / 4.14 / 4.27 / 4.96 | 4.34 / 4.61 / 5.68 / 6.64 (0.46) | 11.3 / 6.92 / 10.9 / 16.0 | 7.7x / 1.7x | 7.0x / 1.5x |
| medium | x1 | 48.6 / 51.3 / 60.3 / 68.9 | 9.99 / 1.50 / 1.69 / 2.16 | 2.27 / 2.29 / 2.58 / 2.72 (2.29) | 10.1 / 9.46 / 12.0 / 13.9 | 34.3x / 6.3x | 22.4x / 4.1x |
| medium | x10 | 541 / 545 / 597 / 597 | 57.5 / 13.8 / 14.2 / 14.7 | 15.6 / 14.6 / 15.8 / 16.5 (1.46) | 86.7 / 85.1 / 100 / 107 | 39.6x / 6.2x | 37.3x / 5.8x |
| huge | x1 | 638 / 727 / 834 / 834 | 44.5 / 6.03 / 7.08 / 15.3 | 16.1 / 16.1 / 19.2 / 19.5 (16.1) | 119 / 110 / 126 / 134 | 120.6x / 18.2x | 45.1x / 6.8x |
| huge | x10 | 6672 / 6958 / 7262 / 7262 | 263 / 57.7 / 67.4 / 142 | 146 / 146 / 156 / 156 (14.6) | 1197 / 1134 / 1218 / 1218 | 120.7x / 19.7x | 47.8x / 7.8x |
| giant | x1 | 4533 / 4047 / 4533 / 4533 | 231 / 25.6 / 107 / 107 | 105 / 105 / 126 / 126 (105) | 506 / 477 / 521 / 521 | 158.2x / 18.6x | 38.7x / 4.6x |
| giant | x10 | ~42757 (extrapolated: 10 x one x1 call) | 297 / 261 / 397 / 397 | 1512 / 1179 / 1253 / 1253 (118) | 5894 / 6146 / 6184 / 6184 | 163.8x / 23.5x | 36.3x / 5.2x |

- small: V=526 F=968; diagnostics: boundary 100 non-manifold 28 loops 14 dups 8 fans 0 candidates 7125 narrow 7003 contacts 279; host pair decisions 8, host fan decisions 29; Trueform counts [636, 271, 0, 0]
- medium: V=15374 F=30408; diagnostics: boundary 360 non-manifold 28 loops 18 dups 8 fans 0 candidates 230963 narrow 230767 contacts 1304; host pair decisions 660, host fan decisions 31; Trueform counts [2944, 1296, 0, 0]
- huge: V=262158 F=523272; diagnostics: boundary 1064 non-manifold 28 loops 18 dups 8 fans 0 candidates 3807218 narrow 3806670 contacts 4309; host pair decisions 39732, host fan decisions 31; Trueform counts [10036, 4301, 0, 0]
- giant: V=1327118 F=2651912; diagnostics: boundary 2344 non-manifold 28 loops 18 dups 8 fans 0 candidates 19731043 narrow 19729857 contacts 10015; host pair decisions 538136, host fan decisions 31; Trueform counts [23900, 10007, 0, 0]

### repair

| size | copies | cpu-only one-hit / median / p95 / p99 | gpu-only one-hit / median / p95 / p99 | gpu-cpu one-hit / median / p95 / p99 (sustained per mesh) | Trueform one-hit / median / p95 / p99 | gpu-only vs CPU / TF | gpu-cpu vs CPU / TF |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| small | x1 | 3.34 / 3.24 / 3.99 / 4.43 | n/a (output born on host) | 6.85 / 2.24 / 2.85 / 3.03 (2.24) | 0.68 / 0.22 / 0.28 / 0.37 | n/a / n/a | 1.4x / 0.1x |
| small | x10 | 31.7 / 33.3 / 40.3 / 43.8 | n/a (output born on host) | 51.5 / 28.3 / 31.9 / 34.4 (2.83) | 4.57 / 2.95 / 4.27 / 5.24 | n/a / n/a | 1.2x / 0.1x |
| medium | x1 | 15.9 / 16.1 / 20.9 / 23.2 | n/a (output born on host) | 12.5 / 6.66 / 8.73 / 12.3 (6.66) | 7.03 / 1.99 / 3.86 / 5.62 | n/a / n/a | 2.4x / 0.3x |
| medium | x10 | 174 / 179 / 207 / 244 | n/a (output born on host) | 111 / 86.9 / 101 / 108 (8.69) | 23.1 / 19.8 / 24.4 / 25.3 | n/a / n/a | 2.1x / 0.2x |
| huge | x1 | 178 / 175 / 196 / 198 | n/a (output born on host) | 78.2 / 65.3 / 72.5 / 89.1 (65.3) | 36.4 / 32.6 / 43.5 / 44.4 | n/a / n/a | 2.7x / 0.5x |
| huge | x10 | 3598 / 4683 / 5111 / 5111 | n/a (output born on host) | 2203 / 1308 / 1942 / 1942 (131) | 406 / 577 / 880 / 1005 | n/a / n/a | 3.6x / 0.4x |
| giant | x1 | 2192 / 2114 / 2274 / 2274 | n/a (output born on host) | 934 / 795 / 967 / 967 (795) | 377 / 312 / 351 / 351 | n/a / n/a | 2.7x / 0.4x |
| giant | x10 | 12563 / 12039 / 12563 / 12563 | n/a (output born on host) | 3850 / 3601 / 3868 / 3868 (360) | 2591 / 2630 / 2753 / 2753 | n/a / n/a | 3.3x / 0.7x |

- small: V=526 F=968; repaired: F 968 stitch Accepted fills 13 removed 8; host pair decisions 0, host fan decisions 0, repair GPU/cached diagnoses [4, 2]; Trueform counts [956, 36, 12, 0]
- medium: V=15374 F=30408; repaired: F 30408 stitch Accepted fills 16 removed 8; host pair decisions 0, host fan decisions 0, repair GPU/cached diagnoses [4, 2]; Trueform counts [30396, 36, 12, 0]
- huge: V=262158 F=523272; repaired: F 523272 stitch Accepted fills 16 removed 8; host pair decisions 0, host fan decisions 0, repair GPU/cached diagnoses [4, 2]; Trueform counts [523260, 36, 12, 0]
- giant: V=1327118 F=2651912; repaired: F 2651912 stitch Accepted fills 16 removed 8; host pair decisions 0, host fan decisions 0, repair GPU/cached diagnoses [4, 2]; Trueform counts [2651900, 36, 12, 0]

### diagnose

| size | copies | cpu-only one-hit / median / p95 / p99 | gpu-only one-hit / median / p95 / p99 | gpu-cpu one-hit / median / p95 / p99 (sustained per mesh) | Trueform one-hit / median / p95 / p99 | gpu-only vs CPU / TF | gpu-cpu vs CPU / TF |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| small | x1 | 0.53 / 0.63 / 0.87 / 1.19 | 5.26 / 0.21 / 0.24 / 0.33 | 0.53 / 0.34 / 0.57 / 0.72 (0.34) | 2.31 / 0.30 / 0.38 / 0.46 | 3.0x / 1.4x | 1.8x / 0.9x |
| small | x10 | 5.68 / 6.17 / 6.84 / 7.98 | 6.11 / 1.10 / 1.17 / 2.99 | 3.50 / 3.08 / 4.57 / 5.36 (0.31) | 4.48 / 2.97 / 3.59 / 3.79 | 5.6x / 2.7x | 2.0x / 1.0x |
| medium | x1 | 3.27 / 3.41 / 4.14 / 4.30 | 4.98 / 0.36 / 0.51 / 0.65 | 0.85 / 0.86 / 1.19 / 1.34 (0.86) | 3.20 / 1.19 / 1.58 / 1.82 | 9.5x / 3.3x | 4.0x / 1.4x |
| medium | x10 | 34.1 / 34.0 / 41.6 / 48.4 | 14.1 / 2.53 / 2.78 / 4.91 | 7.93 / 8.98 / 10.8 / 12.4 (0.90) | 15.1 / 13.2 / 15.9 / 18.3 | 13.5x / 5.2x | 3.8x / 1.5x |
| huge | x1 | 43.4 / 34.5 / 38.6 / 39.8 | 11.2 / 1.02 / 1.13 / 4.96 | 11.3 / 9.91 / 10.5 / 11.1 (9.91) | 12.7 / 11.7 / 13.9 / 14.2 | 33.9x / 11.5x | 3.5x / 1.2x |
| huge | x10 | 381 / 346 / 373 / 379 | 225 / 8.38 / 8.51 / 45.1 | 75.0 / 75.2 / 79.8 / 80.9 (7.52) | 112 / 112 / 125 / 127 | 41.3x / 13.4x | 4.6x / 1.5x |

- small: V=526 F=968; diagnostics: boundary 100 non-manifold 28 loops 14 dups 8 fans 0 candidates 0 narrow 0 contacts 0; host pair decisions 0, host fan decisions 29; Trueform counts [99, 14, 27, 8]
- medium: V=15374 F=30408; diagnostics: boundary 360 non-manifold 28 loops 18 dups 8 fans 0 candidates 0 narrow 0 contacts 0; host pair decisions 0, host fan decisions 31; Trueform counts [356, 14, 28, 8]
- huge: V=262158 F=523272; diagnostics: boundary 1064 non-manifold 28 loops 18 dups 8 fans 0 candidates 0 narrow 0 contacts 0; host pair decisions 0, host fan decisions 31; Trueform counts [1060, 14, 28, 8]

Builds: lean small and medium come from the final code (`924e5ddf`). Lean
huge and giant, si, and repair small to huge x1 come from `247fb232`. The
only difference between the two is how the GPU lean result is gathered on
the host. Below 64k output triangles the final code gathers it
sequentially; above that, both builds take the same parallel path. Repair,
si and diagnose do not use this gather. Repair huge x10, repair giant and
diagnose come from the final code.

The machine was shared with other agents' CPU jobs during the campaign, so
CPU and Trueform medians drift between passes. One example is CPU lean
medium x1: 6.1 ms in an earlier pass, 16.3 ms in the final one. The counts
equal Trueform's for lean at every size.

## Full repair, wave 2 → wave 3 (median ms)

Both columns show the same workload and the same output; only the host side
changed.

| size | CPU wave 2 | CPU wave 3 | gpu-cpu wave 2 | gpu-cpu wave 3 |
| --- | ---: | ---: | ---: | ---: |
| small x1 | 29.3 | 3.24 | 11.4 | 2.24 |
| medium x1 | 995 | 16.1 | 48.9 | 6.66 |
| huge x1 | 23874 | 175 | 930 | 65.3 |
| giant x1 | not measured | 2114 | not measured | 795 |

That is 9-136x on the CPU and 5-14x on gpu-cpu. The GPU diagnoses per
repair went from 18 to 4 (plus 2 cached).

## Missing and extrapolated cells

- **diagnose giant x1 / x10: not measured in wave 3.** These cells were
  skipped to save GPU-lock time. The lock was heavily contended, at about
  one hold per 30 minutes. The GPU diagnose path is unchanged since wave 2;
  wave 2 measured it in `results/2026-11-07-windows-repair/`.
- **CPU x10 is extrapolated** (~, 10 × one x1 call) for si giant. The CPU
  lane extrapolates whenever ten calls would exceed 40 s.
- **Full repair has no gpu-only lane**, because its output is born on the
  host.

## 5x verdict (gpu-cpu lane)

- **lean (the like-for-like Trueform comparison).**
  - Against Trueform: **7.7x at giant x1** (40.4 vs 311 ms) and **5.3x at
    giant x10**. At huge it is 3.7-4.6x (8.08 vs 29.6 ms), at medium
    3.0-4.4x.
  - Against the CPU: 19-29x from medium up.
  - At small (968 faces) the CPU lane is the best fit; it runs on par with
    Trueform (0.28 vs 0.25 ms).
  - gpu-only, with input and output resident, is 8-13x faster than
    Trueform at medium and 53-78x faster at huge and giant.
  - **5x is reached at giant.** At huge, the gpu-cpu time is mostly the
    upload of a fresh 523k-face mesh and the download of the cleaned mesh
    over the Gen1 x16 link (~3.3 GB/s).
- **si (full contact sets at every size).**
  - Against Trueform: **5.8x at medium x10, 6.8-7.8x at huge, 4.6-5.2x at
    giant**, 1.3-1.5x at small, and 4.1x at medium x1.
  - Against the CPU: 5-48x.
  - Huge and giant are the cells that returned `ResourceLimit` in wave 2.
    They now compute the full set (4309 and 10015 contacts) under the
    default limits, and they are ahead of Trueform by default.
- **repair (full: stitch, hole fill, reports, provenance).**
  - Against the CPU: 1.2-3.6x.
  - Against Trueform's composite: 0.1-0.7x, but the workloads are not
    equivalent. Trueform does no stitch, no fill and no report; the lean
    rows are the equivalent comparison.
  - Full repair is now 14x faster than in wave 2 at huge (930 → 65 ms).
- **diagnose.**
  - Against the CPU: 1.8-4.6x. The CPU diagnosis itself got faster in this
    wave, through parallel duplicates and fans: 9x at medium (31.1 → 3.41
    ms) and 18x at huge (621 → 34.5 ms).
  - Against Trueform: 0.9-1.5x on gpu-cpu, and 1.4-13x on gpu-only.

## Checks

- `cargo test --offline -p crater-mesh --features gpu --test gpu_mesh_repair`
  passes at native limits and at `CRATER_GPU_LIMITS=webgpu-default`.
  This is exact equality for every fixture × 5 limit variants × 6
  repair-option variants, plus 10 lean-option variants, including a new
  fixture with unwelded seams, -0.0, duplicate and repeated-index facets,
  and per-corner channels.
- The CPU `mesh_repair` tests pass (20 passed, 1 ignored), including
  `lean_repair_welds_removes_and_traces_the_boundary`.
- An old-vs-new dump comparison was run once before the host rewrites
  landed. It covered all fixtures × limit variants × repair options, with
  diagnoses for self-intersections disabled and enabled. The output was
  identical except for the lazily filled `bounds` cache.
- `tests/gpu_mesh_repair_dx12.rs` compiles the 15 current entry points with
  FXC.
- The wasm check (`wasm32-unknown-unknown`, gpu feature) passes.

## 2026-11-08: full repair, trace and overlap (wave 9, branch `gpu-w9/full-repair`)

**Result: full repair gpu-cpu is 1.15-1.3x faster at Huge x1 and about
1.1x faster at Giant x1, with identical output. It is still short of 5x
against the CPU (2.5-2.9x).** Raw JSON and logs are in
`results/2026-11-08-windows-full-repair/` (`trace/`, `ab/`, `final/`).

### Trace first (`CRATER_TRACE_REPAIR`)

The wave-8 plan cited a trace that did not exist in the code, so this wave
adds it. With `CRATER_TRACE_REPAIR` set, `repair_mesh` and
`GpuMeshRepair::repair` print one stderr line per call. It is native only.
When the variable is unset, the trace costs one env read per call.

Each phase in the line shows its wall time, with the time spent inside the
diagnoser in parentheses. The trace hold ran with the machine at 100 % CPU:
other agents were building, and a CPU benchmark ran outside the lock. Every
phase was about 10-30x slower than in an unloaded run, so only the
**shares** are meaningful.

Share of the gpu-cpu call, base `a84dcc24`, four traced calls each (lines
in `trace/`):

| phase | Huge x1 | Giant x1 | where |
| --- | ---: | ---: | --- |
| diagnose before (GPU) | 13-18 % | 11-22 % | GPU diagnosis 1 |
| from source + remove duplicates | < 1 % | 2-12 % | host copies |
| stitch | 18-33 % (host part < 1 %) | 22-33 % (host part 6-9 %) | GPU diagnoses 2 and 3, loop match, remap |
| fill | 13-24 % (host) | 13-20 % (host) | host: mesh copy and compare, caps |
| finish (provenance) | 20-40 % (host) | 22-32 % (host) | host: per-source output lists, per-vertex provenance |
| diagnose after (GPU) | 13-18 % | 6-10 % | GPU diagnosis 4 |

**The trace rules out the plan's hypothesis for this workload.**

- **Duplicate removal** drops 8 listed facets. That compaction takes under
  1 % of the call at Huge.
- **There is no separate rebuild phase.** `finish` is the provenance
  report, and the public `MeshRepairReport` needs its per-source
  `Vec<Vec<u32>>` lists on the host.
- **No host phase maps to an existing bit-identical GPU kernel.** The GPU
  already runs the four whole-mesh diagnoses, and upload already sends only
  the changed suffix of a resident mesh.

Two host phases could still shrink without changing any value: the
provenance build, which can overlap the last GPU diagnosis, and the copy in
the hole fill.

### What changed (kept)

1. **The provenance build overlaps the after-diagnosis.**
   - `finish` is split in two. `finish_mesh` builds the output mesh;
     `RepairProvenanceParts::finish` builds the provenance.
   - A new `RepairDiagnoser::diagnose_overlapped` takes the provenance
     build as a closure. By default it runs the two calls one after the
     other, as before; the CPU diagnoser keeps this default.
   - `GpuMeshRepair` submits the diagnosis, runs the closure while the GPU
     works, then waits.
   - Both calls always run. A provenance error is still returned before a
     diagnosis error, as in the sequential order.
2. **The hole fill reuses the stitch's mesh.**
   - The stitch now returns the `Mesh` of the state it leaves: the
     candidate when it is accepted, otherwise its before mesh. Either is
     exactly `as_mesh()`.
   - The fill's boundary lookup becomes a pointer-equal cache hit. It used
     to be a deep copy plus a whole-mesh compare.
   - The count of cached diagnoses is unchanged at `[4, 2]`.

**Exactness.** No arithmetic changed: the same values are computed in the
same order. Three checks confirm it:

- `tests/gpu_mesh_repair.rs` asserts that the GPU result equals the CPU
  result for every fixture × 5 limit variants × 6 repair options (plus the
  lean variants). It passes natively and with
  `CRATER_GPU_LIMITS=webgpu-default`.
- `tests/mesh_repair.rs`: 20 passed, 1 ignored.
- The screen checks that the last call of every lane equals the CPU result
  at every size measured.

A separate dump comparing the old binary with the new one did not fit in
the time.

### A/B in the same lock hold (interleaved old/new processes; gpu-cpu medians of round 0 / round 1, ms)

| cell | pair | old (`a84dcc24` + trace) | new | CPU lane in the same processes (old / new) |
| --- | --- | --- | --- | --- |
| Huge x1 | 1 | 86.6 / 90.2 | **71.8 / 68.2** | 243 / 210 |
| Huge x1 | 2 | 95.8 / 96.6 | 168 / 164 (load spike) | 288 / 419 |
| Huge x1 | 3 | 70.5 / 77.0 | **61.0 / 57.6** | 176 / 176 |
| Giant x1 | 1 | 496 / 471 | **447 / 370** | 1570 / 1132 |
| Giant x1 | 2 | 420 / 415 | 364 / 430 | 918 / 965 |
| Medium x1 | 1 | 6.99 / 7.28 | 7.84 / 8.09 | 17.3 / 15.9 |

- **Huge.** The "new" process of pair 2 ran during a load spike: its own
  CPU lane was 2x slower as well. Pairs 1 and 3 are clean and show a
  1.17-1.34x gain.
- **Giant.** The gain is about 1.1x; in pair 2 it is within the noise.
- **Medium.** The overlap has nothing to hide behind, because the
  diagnoses take under 1 ms. The 0.8 ms difference is noise from a single
  pair, so Medium is counted as no gain.

### Cells after the change (gpu-cpu lane; best round; one-hit / median / p95 / p99, ms)

Full repair has no gpu-only lane, because its output is born on the host.
The Trueform column is its `repair` composite from wave 3 (cleaned mesh
plus boundary paths). That composite does no stitch, no fill and no report,
so it is **not like-for-like**; the `lean` rows above are.

| size | copies | cpu-only | gpu-cpu (sustained per mesh) | Trueform (wave 3) | gpu-cpu vs CPU | vs TF |
| --- | ---: | --- | --- | --- | ---: | ---: |
| small | x1 | 3.09 / 3.14 / 4.09 / 4.71 | 2.28 / 2.28 / 6.74 / 15.4 (2.28) | 0.68 / 0.22 / 0.28 / 0.37 | 1.4x | 0.1x |
| small | x10 | 30.2 / 30.4 / 35.4 / 37.7 | 48.4 / 24.5 / 28.7 / 29.6 (2.45) | 4.57 / 2.95 / 4.27 / 5.24 | 1.2x | 0.1x |
| medium | x1 | 16.8 / 15.9 / 18.0 / 18.6 | 10.5 / 7.84 / 12.2 / 16.9 (7.84) | 7.03 / 1.99 / 3.86 / 5.62 | 2.0x | 0.3x |
| medium | x10 | 174 / 178 / 199 / 201 | 63.4 / 81.3 / 160 / 160 (8.13) | 23.1 / 19.8 / 24.4 / 25.3 | 2.2x | 0.2x |
| huge | x1 | 162 / 165 / 196 / 199 | 59.1 / 57.6 / 63.2 / 69.9 (57.6) | 36.4 / 32.6 / 43.5 / 44.4 | 2.9x | 0.57x |
| huge | x10 | 1826 / 1780 / 1872 / 1872 | 722 / 666 / 719 / 719 (66.6) | 406 / 577 / 880 / 1005 | 2.7x | 0.87x |
| giant | x1 | 959 / 926 / 1048 / 1048 | 500 / 364 / 424 / 424 (364) | 377 / 312 / 351 / 351 | 2.5x | 0.86x |
| giant | x10 | not re-measured (wave 3: 12039) | not re-measured (wave 3: 3601) | 2591 / 2630 / 2753 / 2753 | - | - |

- Small x1 has 600 samples, so its p99 is a true p99. The other cells have
  5-100 samples, and their p99 is the max.
- Giant x10 was skipped to keep the lock holds short: one call takes 3.6 s.
- At Huge the output is `F 523272 stitch Accepted fills 16 removed 8`. The
  GPU/cached diagnosis count is `[4, 2]` at every size, as in wave 3.

### 5x verdict

**Still short of 5x.** Against this run's CPU lane, 5x needs about 33 ms at
Huge and about 185 ms at Giant. The remaining time splits roughly evenly
between two parts:

- **The four GPU diagnoses.** Each one is an upload plus a readback of
  counts and lists over the Gen1 link.
- **The host provenance report.** Its per-source `Vec<Vec<u32>>` and
  per-vertex `Vec` contributions allocate about 4M small vectors at Giant.
  This is a public report format: shrinking it, for example to CSR
  offsets, is an API change and outside a bit-identical substitution.

### Rejected or not attempted

- **Duplicate removal on the GPU consolidation kernel: rejected after the
  trace.** It is a compaction of 8 listed facets, under 1 % of the call at
  Huge. A GPU round trip would cost more than it saves.
- **Rebuild on `GpuPreparedMeshCleanup`: not applicable.** Full repair has
  no weld or compaction rebuild. Its `finish` is the provenance report,
  which the cleanup kernel does not produce.
- **Skipping a GPU diagnosis by deriving it from an earlier one: not
  attempted.** The stitch certificate compares exact counts of the mesh
  after duplicate removal. A derived count needs its own proof of equality,
  which did not fit in this wave.

### Checks (2026-11-08)

- `gpu_mesh_repair`: native and `CRATER_GPU_LIMITS=webgpu-default` pass.
- `mesh_repair`: 20 passed, 1 ignored.
- `cargo test --release -p crater-mesh --lib`: 561 passed, 47 ignored.
- `cargo check -p crater-wasm --target wasm32-unknown-unknown` passes.
- No shader changed, so no DX12 compile test was needed.

## 2026-11-08: full repair, host copies and provenance build (wave 10, branch `gpu-w10/full-repair`)

**Result: full repair gpu-cpu is 1.4-1.7x faster at Giant (x1 233 ms, x10
203 ms per mesh) and 1.15-1.3x faster at Medium, with the public report
unchanged. Huge x1 and Small are unchanged. At Giant, gpu-cpu now beats the
Trueform composite by 1.3x (that composite does less work, so it is not like-for-like) and reaches 3.5-4.0x
against the CPU. It is still short of 5x.** Base: `origin/facenormals-group-tmp`
`9bd7a8b0`, which includes the wave-8 diagnose merge, so these are the first
full-repair numbers on the merged tree. Raw JSON, logs and the hold scripts
are in `results/2026-11-08-windows-full-repair/w10/` (`ab1`, `ab2`,
`final` = holds 3-5, `final-r2` = hold 6, `final-r3` = hold 7).

### What the trace showed on the merged tree

`CRATER_TRACE_REPAIR`, Giant x10 (hold 6, 41 % host load), gpu-cpu, 13
traced calls per binary (ms per call):

| phase | base `9bd7a8b0` | after this wave | what is in it |
| --- | ---: | ---: | --- |
| diagnose before | 57-72 | 36-56 | Gen1 upload of 36 MB (about 18 ms), host f64 sums (about 11 ms), GPU wait |
| from source | 8-18 | overlapped (8-28) | working copy of the source; now built while the GPU diagnoses |
| remove duplicates | 13-26 | 7-10 | drops 8 listed facets; it used to copy every triangle and clone the 85 MB triangle provenance |
| stitch | 132-150 (diagnoser 89-99) | 75-98 (diagnoser 45-50) | two GPU diagnoses; host: merge, remap, and an 85 MB clone of the triangle provenance |
| fill | 16-28 | 16-43 | host caps |
| after + provenance | 52-84 | 51-69 | GPU diagnosis 4; the provenance build (36-54 ms) overlaps it |
| **total** | **285-344** | **192-250** | |

**The uploads were already minimal.** Diagnoses 2-4 send only the changed
suffix, and a resident `Mesh` is an `Arc`, so no diagnosis re-uploads
positions or triangles. The redundant work was on the host:

- the triangle provenance (`Vec<RepairTriangleOrigin>`, 32 bytes per
  triangle, 85 MB at Giant) was copied twice before the after-diagnosis;
- the provenance build ran serial passes.

### What changed (kept)

1. **The provenance build runs in parallel, its four parts at the same
   time.**
   - `RepairProvenanceParts::finish` builds `source_vertex_outputs`,
     `source_triangle_outputs`, `vertex_provenance` and
     `triangle_provenance` in two nested `rayon::join`s.
   - The per-source output lists are now a counting sort:
     1. count, per source, the outputs that name it (atomic adds, in
        parallel over the outputs);
     2. take a prefix sum of the counts;
     3. write each output into its source's slots (atomic slot cursors);
     4. sort each slot range when it is copied out.
   - The sort restores the ascending output order of the serial build. An
     output that names a source twice still gives two adjacent equal entries.
   - Every inner `Vec` is allocated at its exact length, as before. The
     public types are unchanged. On wasm the same code runs serially.
2. **The working copy of the source is built while the before diagnosis
   runs.** The copy depends only on the source mesh and the options. Errors
   keep their order: first the diagnosis, then the input defects, then the
   copy's own limits.
3. **Duplicate removal compacts in place.** Before, it allocated new
   triangle, provenance and material vectors and cloned every provenance
   entry.
4. **The stitch candidate takes the triangle provenance instead of cloning
   it.** The remap leaves the provenance unchanged. A rejected candidate
   hands it back, and every error path ends the repair. The stitch's
   triangle remap now runs in parallel.
5. **The trace reports the overlapped host work** as `[from-source ms]` and
   `[provenance ms]`. The time is measured inside the closure.

**Error behaviour is unchanged, with one exception.** The in-place
compaction no longer reserves three new vectors, so it can no longer fail
with an `Allocation` error. Every successful output is identical.

**Exactness.**

- New unit tests compare the new code with the wave-9 code, kept verbatim
  in the tests:
  - `repair::provenance_build_tests::parallel_outputs_per_source_equals_serial_build`:
    random provenance with up to 200k sources and 150k outputs, including
    repeated, empty and heavily shared sources;
  - `concurrent_provenance_finish_equals_sequential_build`: all four parts,
    with merged vertices and hole-fill origins;
  - `in_place_duplicate_removal_equals_copying_removal`: materials,
    out-of-range and repeated duplicate indices, and a hole-fill origin.
- `tests/gpu_mesh_repair.rs` checks that the GPU result equals the CPU
  result for every fixture × limit variant × option. It passes natively and
  with `CRATER_GPU_LIMITS=webgpu-default`.
- `tests/mesh_repair.rs`: 23 passed, 1 ignored.
- At every size, the screen checks that the last call of each lane equals
  the CPU result. Giant gives `F 2651912 stitch Accepted fills 16 removed 8`
  in both binaries. The GPU/cached diagnosis count stays `[4, 2]`.

### A/B in the same lock hold (interleaved processes; gpu-cpu medians of round 0 / round 1, ms)

- `base` is `9bd7a8b0`.
- `new` (hold 1 only) has items 1, 2 and 5.
- `new2` is the commit.
- Host CPU load was 94-100 % in holds 1-5 (other agents were building) and
  41 % in hold 6.

| hold | cell | base | new / new2 | CPU lane medians, base / new |
| --- | --- | --- | --- | --- |
| 1 | Giant x1 pair 1 | 488 / 451 | new 418 / 399 | 1393, 1115 / 1154, 1241 |
| 1 | Giant x1 pair 2 | 433 / 495 | new 444 / 413 | 1359, 1469 / 1354, 1566 |
| 1 | Huge x1 | 90.9 / 86.1 | new 115 / 104 | 279, 242 / 341, 265 |
| 2 | Giant x1 pair 1 | 718 (cold) / 442 | **448 / 448** | 2911, 1753 / 1300, 1548 |
| 2 | Giant x1 pair 2 | 479 / 534 | **413 / 379** | 1428, 1910 / 1364, 1110 |
| 2 | Huge x1 pair 1 | 99.9 / 73.3 | 72.1 / 72.2 | 230, 443 / 219, 250 |
| 2 | Huge x1 pair 2 | 134 / 101 | 91.0 / 99.2 | 412, 455 / 411, 421 |
| 3 | Small x1 | 2.23 / 2.27 | 2.20 / 2.35 | 3.46, 3.25 / 3.00, 3.55 |
| 3 | Small x10 | 30.6 / 27.4 | 31.4 / 36.0 | 38.0, 36.4 / 39.6, 33.4 |
| 3 | Medium x1 | 9.08 / 9.06 | **8.10 / 7.69** | 20.7, 17.5 / 18.7, 18.4 |
| 3 | Medium x10 | 76.4 / 77.7 | 93.7 / 82.1 | 155, 156 / 205, 161 |
| 4 | Huge x1 | 187 / 149 | 179 / 178 | 478, 414 / 465, 604 |
| 4 | Huge x10 | 1397 / 650 | 616 / 650 | 4164 / 2899, 2074 |
| 5 | Giant x10 | 2990 / 2794 | 4048 / 4108 | 12259 / 10129 |
| 6 | Giant x10 | 3240 / 3242 | **2271 / 2313** | 8484 / 8281 |
| 6 | Giant x1 | 370 / 336 | **233 / 259** | 841, 820 / 826, 848 |
| 6 | Huge x1 | 59.9 / 50.8 | 53.6 / 54.3 | 151, 161 / 151, 151 |
| 7 | Giant x10 | 3402 / 3433 | **2025 / 2103** | 9019 / 8197 |
| 7 | Small x10 | 25.6 / 26.2 | 26.1 / 26.3 | 29.7, 31.5 / 29.1, 30.5 |
| 7 | Medium x10 | 93.2 / 83.0 | **72.7 / 71.3** | 157, 159 / 153, 154 |

- **Giant: kept.** `new2` wins or ties in every pair except hold 5: x1 by 1.0-1.4x, and
  x10 by 1.40x and 1.65x in holds 6 and 7.
  - The trace explains it. The host phases shrink as listed above. The
    stitch's two GPU diagnoses also drop from about 90 ms to about 45 ms.
    The 85 MB allocations, copies and frees no longer run beside them.
  - The exception is hold 5: Giant x10 `new2` 4.0 s against base 2.9 s. It
    ran at heavy load with `new2` first, and its own CPU lane moved the
    other way (10.1 s against 12.3 s). Holds 6 and 7 repeated the cell in
    both orders and both favour `new2`.
- **Medium: small gain.** x1 is 1.15-1.2x. x10 is 1.15-1.3x in hold 7 and
  noisy in hold 3.
- **Huge x1: no gain.** The pairs range from 0.8x to 1.5x across the four
  holds. The quietest hold gives 0.95-1.07x.
- **Small: within noise.** The x10 repeat in hold 7 is equal.

### Cells after the change (gpu-cpu lane; best round of `new2`; one-hit / median / p95 / p99, ms)

Full repair has no gpu-only lane, because its output is born on the host.
The cpu-only and gpu-cpu columns come from the same `new2` process. The
last column is the base binary's gpu-cpu median from the same hold.

| size | copies | hold | cpu-only | gpu-cpu (sustained per mesh) | Trueform (wave 3, not equivalent) | gpu-cpu vs CPU | vs TF | base gpu-cpu median, same hold |
| --- | ---: | --- | --- | --- | --- | ---: | ---: | --- |
| small | x1 | 3 | 3.90 / 3.00 / 3.78 / 4.12 | 6.77 / 2.20 / 3.19 / 4.49 (2.20) | 0.68 / 0.22 / 0.28 / 0.37 | 1.4x | 0.10x | 2.23 |
| small | x10 | 7 | 30.4 / 29.1 / 40.5 / 49.7 | 30.0 / 26.1 / 35.3 / 40.1 (2.61) | 4.57 / 2.95 / 4.27 / 5.24 | 1.1x | 0.11x | 25.6 |
| medium | x1 | 3 | 17.5 / 18.4 / 22.6 / 30.2 | 7.89 / 7.69 / 10.2 / 11.1 (7.69) | 7.03 / 1.99 / 3.86 / 5.62 | 2.4x | 0.26x | 9.06 |
| medium | x10 | 7 | 144 / 153 / 201 / 209 | 71.8 / 71.3 / 91.3 / 108 (7.13) | 23.1 / 19.8 / 24.4 / 25.3 | 2.1x | 0.28x | 83.0 |
| huge | x1 | 6 | 165 / 151 / 192 / 192 | 57.0 / 53.6 / 60.9 / 60.9 (53.6) | 36.4 / 32.6 / 43.5 / 44.4 | 2.8x | 0.61x | 50.8 |
| huge | x10 | 4 (heavy load) | 2044 / 2074 / 2151 / 2151 | 811 / 616 / 667 / 667 (61.6) | 406 / 577 / 880 / 1005 | 3.4x | 0.94x | 650 |
| giant | x1 | 6 | 885 / 826 / 883 / 883 | 413 / **233** / 243 / 243 (233) | 377 / 312 / 351 / 351 | **3.5x** | **1.34x** | 336 |
| giant | x10 | 7 | 8197 (1 call) | 3534 / **2025** / 2025 / 2025 (203) | 2591 / 2630 / 2753 / 2753 | **4.0x** | **1.30x** | 3402 |

- **Sample counts.** Small x1 has 600 samples, so its p99 is a true p99.
  The other cells have fewer, and with fewer than 100 samples p95 and p99
  are the max:
  - Small x10 and Medium x1: 100;
  - Medium x10: 30;
  - Huge x1: 15;
  - Huge x10 and Giant x1: 5;
  - Giant x10: one timed iteration of 10 meshes per round (2025 and
    2103 ms). This keeps the hold under 3 minutes, since the CPU call alone
    takes 8-12 s. Hold 6 gives `new2` 2271 / 2313 ms against base
    3240 / 3242 ms.
- **The Trueform column is not like-for-like.** It is the wave-3 `repair`
  composite: the cleaned mesh plus the boundary paths, with no stitch, no
  fill and no report.

### 5x verdict

**Still short of 5x.** gpu-cpu reaches 3.5x at Giant x1, 4.0x at Giant x10,
2.8x at Huge x1 and 3.4x at Huge x10. At Giant x1, the remaining 233 ms
splits into three parts:

- **The four GPU diagnoses.** The before diagnosis takes 36-56 ms, the two
  stitch diagnoses about 45 ms, and the after diagnosis its GPU part. Each
  one pays:
  - a Gen1 upload: 18 ms for the first, and only the changed suffix after
    that;
  - the host f64 sums (`host_scalars`, about 11 ms), which stay serial in
    source order for bit-exactness.
- **The provenance build (36-54 ms).** Only part of it hides behind the
  after-diagnosis.
- **The fill (16-43 ms).**

### Rejected or not attempted

- **Removing redundant uploads: nothing to remove.** The resident mesh is an
  `Arc` clone, and diagnoses 2-4 upload only the changed suffix (see the
  trace). The cost was on the host, in the copies listed above.
- **An arena or bump allocator for the report: not possible without an API
  change.** `Vec<Vec<u32>>` and `Vec<RepairVertexContribution>` own their
  buffers through the global allocator, so each non-empty inner list must
  be its own allocation. This wave already presizes every list to its exact
  length and allocates them in parallel. With the public types fixed, no
  further cut in allocations is possible.
- **Running `host_scalars` concurrently with the overlapped host closure:
  not attempted (time).** The closure and the scalar sums run one after the
  other on the calling thread, before the wait. A `rayon::join` would hide
  about 11 ms in diagnoses 1 and 4. The trait's closure would then need
  `Send`. This is the next step.
- **Compact internal provenance: not attempted.** The idea is a 4-8 byte
  origin per triangle instead of the 32-byte public enum until `finish`. It
  touches every mutation step.

### Checks (2026-11-08, merged tree `9bd7a8b0` plus this branch)

- `gpu_mesh_repair`: passes natively and with
  `CRATER_GPU_LIMITS=webgpu-default`.
- `mesh_repair`: 23 passed, 1 ignored.
- `cargo test --release -p crater-mesh --lib`: 576 passed, 54 ignored,
  including the three new provenance tests.
- These wasm checks pass:
  - `cargo check -p crater-wasm --target wasm32-unknown-unknown`;
  - `cargo check -p crater-mesh --features gpu --target wasm32-unknown-unknown`.
- No shader changed, so no DX12 compile test was needed.

## 2026-11-09: full repair, joined host sums, counts-only stitch diagnoses, compact provenance (wave 11, branch `gpu-w11/full-repair`)

**Result: the full-repair gpu-cpu lane is faster than wave 10 at every size
from Medium up, and the public report is bit-identical:**

| size | median gain vs base, same hold | gpu-cpu vs CPU (base → after) |
| --- | --- | --- |
| Giant x1 | 1.29-1.66x | 3.05x → 3.72x |
| Giant x10 | 1.12-1.14x | 3.21x → 3.53x |
| Huge x1 | 1.36-1.38x | 2.74x → 3.54x |
| Huge x10 | 1.10-1.12x | 2.62x → 2.85x |
| Medium x1 | 1.10-1.21x | 2.03x → 2.30x |

- Medium x10 gains about 1.04x. Small is unchanged within noise.
- The Trueform composite in the same holds is still faster. Its median over
  ours, after this wave:
  - Giant x1: 0.81 (base 0.63);
  - Giant x10: 0.75 (base 0.68);
  - Huge x1: 0.59 (base 0.44).

  This composite does less work, so it is not like-for-like. The wave-10
  "1.34x vs Trueform" used the wave-3 Trueform cells (312 ms at Giant x1).
  Measured in the same hold, Trueform is now 171 ms.
- **5x against the CPU is not reached at any size.**

**Setup.**
- Base: `origin/facenormals-group-tmp` `baca2119` (wave 10 merged).
- After: `8a84a262`, which is `81182dfd` plus the small-mesh thresholds of
  item 6.
- Raw JSON, logs, hold scripts and `tables.md` are in
  `results/2026-11-09-windows-full-repair/w11/`. The holds are `ab1`-`ab9`
  (development A/B), `f0` (traced phases) and `f1`-`f9` (final cells).
- Logs over 300 kB keep only the lane lines (`*.trace-lines-dropped.log`).

### What changed (kept)

1. **`host_scalars` runs beside the overlapped host closure.**
   - It runs under `rayon::join` in diagnoses 1 and 4, beside the working
     copy (`from_source`) and the provenance build. The closure is now `Send`.
   - The f64 sums stay serial in source order, so the bits are unchanged.
   - On wasm it runs sequentially.
2. **The stitch's two diagnoses are counts-only.** The certificate needs
   only six counts:
   - boundary, non-manifold and orientation-conflict edges;
   - exact degenerate triangles;
   - duplicate facets;
   - disconnected fans.

   So a new `RepairDiagnoser::diagnose_counts` returns
   `CertificateCounts`. The GPU diagnoser skips the host f64 scalars there.
   The cache entry records that its scalars are unset. A later full
   diagnosis that hits that entry computes them then; in a stitch-only
   repair, that is the after-diagnosis. The new `gpu_mesh_repair` option
   variant covers that path. The CPU diagnoser's default uses the full
   diagnosis.
3. **The resident mesh is compared bitwise and in parallel.** The prefix
   test that finds the changed suffix compares positions as `[u32; 3]`
   bits, so `-0.0`/`0.0` count as different. It runs as a parallel
   `position_first` over 16k-element chunks. All four diagnoses share one
   resident upload, and diagnoses 2-4 upload only the changed suffix (as in
   wave 10).
4. **The triangle provenance is compact inside the repair.**
   - The mutable mesh holds `TriangleOrigins { sources: Vec<u32>, caps:
     Vec<CapOrigin> }`: 4 bytes per triangle, against the 32-byte public
     `RepairTriangleOrigin`.
   - Hole caps are numbered after the sources.
   - It is expanded to the unchanged public `RepairTriangleOrigin` only in
     `RepairProvenanceParts::finish`, per output.
   - Duplicate removal, the stitch's take/hand-back, the fill and the
     contribution count all work on the compact form.
5. **Intermediate meshes defer their fingerprint.**
   - `MutableRepairMesh::as_mesh` and `finish_mesh` use the new
     `Mesh::new_with_attributes_deferred` (`#[doc(hidden)]`), which fills
     the fingerprint on first use, as `from_boolean_output` already does.
   - Its validation also runs in parallel at 65536 or more elements, with
     the same first-error order.
   - `Mesh::new_with_attributes` is unchanged, including its eager
     fingerprint.
6. **Small meshes stay off the rayon pool.**
   - Below 65536 elements, the identity provenance, the host-scalar join
     and the prefix compare run on the calling thread. A round trip into
     the pool from outside costs more than it saves there.
   - Medium x1 went from 6.86 to 6.27 ms (mean of four medians, hold `f7`).
   - In hold `f8`, Small x1 is 2.14 against 2.13 ms for base.

**Exactness.**
- `tests/gpu_mesh_repair.rs` checks that the GPU mesh and report equal the
  CPU ones for every fixture × limit variant × option. The options now
  include a stitch-only variant that exercises the counts-only cache path.
  The test passes natively and with `CRATER_GPU_LIMITS=webgpu-default`.
- `tests/mesh_repair.rs`: 23 passed, 1 ignored.
- The lib tests pass: 576 passed, 54 ignored. They include the updated
  `in_place_duplicate_removal_equals_copying_removal`, which now removes
  indices among 40 appended caps and compares the expanded origins, and
  `concurrent_provenance_finish_equals_sequential_build`, which now has
  compact sources plus caps.
- The screen checks the last call of every lane against the CPU result.
  Every run exited 0. Giant gives `F 2651912 stitch Accepted fills 16
  removed 8`, and the GPU/cached diagnosis count is `[4, 2]`.

### Phases (traced, same hold `f0`, gpu-cpu Giant x1, medians of 16-17 calls, ms)

| phase | base `baca2119` | after | note |
| --- | ---: | ---: | --- |
| diagnose before | 57.6 | 31.7 | the 17-18 ms Gen1 upload stays; the host scalars (10-17 ms) now hide behind `from_source` |
| remove duplicates | 7.1 | 3.6 | compact provenance |
| stitch | 104.1 (diagnoser 71.7) | 61.3 (diagnoser 36.6) | diag2 39.1 → 15.5, diag3 33.8 → 17.6 (counts-only, no scalars) |
| fill | 18.1 | 10.0 | compact provenance, deferred fingerprint |
| finish mesh | 3.7 | 2.3 | deferred fingerprint |
| after + provenance | 51.3 | 42.0 | the scalars join the provenance build |
| **total** | **241.5** | **152.2** | |

Huge x1 in the same hold drops from 48.1 to 40.2 ms in total. Its
after-diagnosis goes from 10.9 to 7.6 ms.

**Leave-one-out** (traced, holds `ab6`, `ab8` and `ab9`): each change was
measured against a build that had everything except that change.

| removed change | effect of the change, Giant | effect of the change, Huge |
| --- | --- | --- |
| join (item 1) | diag1 34.7 → 32.9, diag4 43.2 → 41.3 | 9.0 → 7.7, 9.9 → 8.4 |
| counts-only (item 2) | diag2/3 16.3/20.5 → 15.3/19.7 | diag2/3 6.2/7.4 → 4.0/4.9 |
| deferred fingerprint (item 5) | `as_mesh` 6.7 → 5.1, finish mesh 3.9 → 2.2 | — |

None of these shows a cost at any size.

### Before/after in the same hold (gpu-cpu; one-hit is round 0, the other gpu columns are round 1, ms)

Notes on the table:
- **TF** is the Trueform composite (`trueform_repair_screen.exe`, 16
  threads), run in the same hold.
- **x vs TF** is the TF value divided by ours, compared like for like
  (median/median, p95/p95, p99/p99). Below 1 means TF is faster.
- **p99** is a true p99 only at 500 samples or more. Otherwise it is the
  maximum and is marked `(max)`.
- **Loads.** The CPU gate (30-s mean under 20 %) passed for `f4`, `f8` and
  `f9`. It did not pass for `f1` (best window 20.0 %, 19.4 % at lock) or
  `f2` (best 23.4 %, 24.0 % at lock).
- **Tracing.** `f1`-`f9` ran with `CRATER_TRACE_REPAIR` set (empty).
  That adds a few `Instant` reads and stderr lines per call and no GPU
  syncs. Base and after are traced alike and the CPU lane is traced too;
  Trueform is not.
- **Builds.** Huge and Giant rows use the `final` build (`81182dfd`).
  Item 6 does not change their code paths, because every mesh there has
  more than 65536 elements. Small and Medium rows use `fint` (`8a84a262`).

| Row | Build | GPU one-hit | GPU median r0 / r1 | GPU p95 | GPU p99 | CPU median | x vs CPU | TF median / p95 / p99 | x vs TF (med / p95 / p99) | n |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S x1 | base (f8) | 5.82 | 2.12 / 2.11 | 2.60 | 3.26 | 2.58 | 1.22x | 0.261 / 0.424 / 0.585 | 0.12 / 0.16 / 0.18 | 600 |
| S x1 | after (f8) | 6.20 | 2.07 / 2.03 | 2.56 | 3.01 | 2.71 | 1.34x | 0.261 / 0.424 / 0.585 | 0.13 / 0.17 / 0.19 | 600 |
| S x1 | base (f8) | 6.28 | 2.13 / 2.16 | 2.74 | 3.13 | 2.77 | 1.28x | 0.261 / 0.424 / 0.585 | 0.12 / 0.15 / 0.19 | 600 |
| S x1 | after (f8) | 5.75 | 2.25 / 2.21 | 2.69 | 3.11 | 2.48 | 1.12x | 0.261 / 0.424 / 0.585 | 0.12 / 0.16 / 0.19 | 600 |
| M x1 | base (f8) | 11.3 | 7.06 / 7.20 | 8.22 | 8.77 | 14.6 | 2.03x | 1.67 / 2.49 / 2.87 | 0.23 / 0.30 / 0.33 | 500 |
| M x1 | after (f8) | 10.4 | 6.42 / 5.95 | 6.76 | 7.28 | 13.7 | 2.30x | 1.67 / 2.49 / 2.87 | 0.28 / 0.37 / 0.39 | 500 |
| S x10 | base (f9) | 26.6 | 26.4 / 24.4 | 26.9 | 27.8 (max) | 24.5 | 1.01x | 2.28 / 2.99 / 3.27 (max) | 0.09 / 0.11 / 0.12 | 100 |
| S x10 | after (f9) | 33.9 | 25.8 / 26.6 | 30.9 | 33.5 (max) | 27.4 | 1.03x | 2.28 / 2.99 / 3.27 (max) | 0.09 / 0.10 / 0.10 | 100 |
| M x10 | base (f9) | 91.8 | 71.7 / 71.0 | 79.7 | 81.0 (max) | 140 | 1.97x | 16.1 / 18.6 / 18.6 (max) | 0.23 / 0.23 / 0.23 | 30 |
| M x10 | after (f9) | 95.1 | 71.3 / 67.1 | 69.8 | 70.2 (max) | 144 | 2.14x | 16.1 / 18.6 / 18.6 (max) | 0.24 / 0.27 / 0.27 | 30 |
| M x10 | base (f9) | 92.2 | 69.9 / 72.3 | 78.0 | 80.5 (max) | 144 | 1.99x | 16.1 / 18.6 / 18.6 (max) | 0.22 / 0.24 / 0.23 | 30 |
| M x10 | after (f9) | 81.8 | 66.8 / 69.3 | 76.7 | 80.8 (max) | 141 | 2.03x | 16.1 / 18.6 / 18.6 (max) | 0.23 / 0.24 / 0.23 | 30 |
| H x1 | base (f2) | 64.5 | 53.0 / 54.4 | 56.5 | 71.3 (max) | 149 | 2.74x | 23.7 / 28.9 / 30.5 (max) | 0.44 / 0.51 / 0.43 | 30 |
| H x1 | after (f2) | 48.5 | 38.3 / 40.1 | 44.1 | 56.5 (max) | 142 | 3.54x | 23.7 / 28.9 / 30.5 (max) | 0.59 / 0.66 / 0.54 | 30 |
| H x10 | base (f4) | 653 | 499 / 542 | 553 | 553 (max) | 1421 | 2.62x | 219 / 232 / 232 (max) | 0.40 / 0.42 / 0.42 | 5 |
| H x10 | after (f4) | 585 | 452 / 485 | 504 | 504 (max) | 1381 | 2.85x | 219 / 232 / 232 (max) | 0.45 / 0.46 / 0.46 | 5 |
| G x1 | base (f2) | 400 | 310 / 273 | 359 | 359 (max) | 833 | 3.05x | 171 / 186 / 186 (max) | 0.63 / 0.52 / 0.52 | 8 |
| G x1 | after (f2) | 396 | 187 / 211 | 247 | 247 (max) | 785 | 3.72x | 171 / 186 / 186 (max) | 0.81 / 0.76 / 0.76 | 8 |
| G x10 | base (f1) | 3306 | 2507 / 2515 | 2688 | 2688 (max) | 8063 | 3.21x | 1699 / 1885 / 1885 (max) | 0.68 / 0.70 / 0.70 | 3 |
| G x10 | after (f1) | 2927 | 2208 / 2255 | 2286 | 2286 (max) | 7966 | 3.53x | 1699 / 1885 / 1885 (max) | 0.75 / 0.82 / 0.82 | 3 |

Other same-hold repeats:
- `f0`: Giant x1 202.9 / 198.4 against base 312.2 / 227.7; Huge x1 49.5 /
  50.1 against 54.8 / 57.1.
- `f3` (final build): Medium x1 6.11 / 6.30 against 6.20 / 6.71; Medium
  x10 63.9 / 61.3 against 63.1 / 65.6.
- `f5`-`f7`: Small x1 and x10 are equal within ±0.2 ms in every hold.
  - In `f5` the CPU lane of the final binary read 8 % slower at 35 %
    load. The quieter `f6` (12 %) showed it equal: means of 2.52 against
    2.58 ms (x1) and 25.2 against 25.4 ms (x10).

**The screen clock includes dropping the result.** At Giant, about 40-50
ms of every call is spent freeing the `MeshRepairResult`: about 5.3M small
`Vec`s in the per-source and per-output provenance lists. Both lanes pay
it, so the CPU ratios are like for like.
- The traced pipeline total (152 ms) is the repair alone.
- The call median (187-211 ms) adds the drop and the screen's own copy of
  the input.

### Rejected (measured in the same hold, reverted)

- **A parallel staging copy for the Giant upload.** It split
  `queue.write_buffer_with` into 1 MB pieces copied with rayon. The upload
  stayed at 17-18 ms.
- **A persistent `MAP_WRITE` staging buffer** (re-mapped after use). The
  upload stayed at 17.9 ms.
- What both show: the 36 MB Giant upload is bound by the PCIe Gen1 link
  (about 2 GB/s for CPU writes into mapped memory), not by the host copy.
- **A parallel stitch remap** (root ranks plus `par_extend` per attribute)
  **plus a parallel clone in `as_mesh`.**
  - Remap: 11.6-12.4 ms against 13.4-14.6 ms serial, which is 1-2 ms and
    within noise.
  - Parallel clone: slower, 5.9 against 5.1 ms.
  - The code and its unit test are kept in the scratch notes, not on the
    branch.

### Not attempted (next steps)

- **A GPU-side triangle remap for diagnosis 3.** The stitch renumbers
  vertices, so diagnosis 3 re-uploads almost the whole triangle buffer (7.6
  ms at Giant). The idea: upload only the `old_to_new` map (5 MB) and remap
  on the GPU. Nothing else would change. This is the largest remaining
  piece of the stitch.
- **Freeing the result off the clock.** It would need a different screen
  convention, or a report type that frees in bulk, which is a public API
  change. This wave does not do it.

### Checks (2026-11-09, `8a84a262`)

- `gpu_mesh_repair`: passes natively and with
  `CRATER_GPU_LIMITS=webgpu-default`, both before and after item 6.
- `mesh_repair`: 23 passed, 1 ignored.
- `cargo test --release -p crater-mesh --lib`: 576 passed, 54 ignored.
- These wasm checks pass, with no new warnings in `repair.rs`,
  `gpu_repair.rs` or `mesh.rs`:
  - `cargo check -p crater-wasm --target wasm32-unknown-unknown`;
  - `cargo check -p crater-mesh --features gpu --target wasm32-unknown-unknown`.
- No shader changed, so no DX12 compile test was needed.


## 2026-11-09: full repair, flat provenance report and GPU stitch remap (wave 12, branch `gpu-w12/full-repair`)

**Result: with the new flat-provenance report, the full repair beats the
Trueform composite at Giant and reaches 5x against the CPU there:**

| size (gpu-cpu, same hold) | base `repair_mesh` | after `repair_mesh_flat` | gain | after vs CPU (same API) | after vs Trueform (median) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Giant x1 (f1 / f5) | 202 / 201 ms | 124 / 122 ms | 1.6x | 5.99x / 5.91x | **1.64x / 1.61x** |
| Giant x10 (f2) | 2214 ms | 1381 ms | 1.6x | 5.45x | **1.36x** |
| Huge x1 (f1 / f5) | 48.8 / 49.4 ms | 33.9 / 32.6 ms | 1.5x | 3.99x / 4.02x | 0.75x / 0.74x |
| Huge x10 (f3) | 509 ms | 341 ms | 1.5x | 3.96x | 0.76x |
| Medium x1 (f3) | 6.91 ms | 5.58 ms | 1.24x | 2.40x | 0.29x |
| Medium x10 (f5, two pairs) | 64.7 / 63.1 ms | 57.4 / 53.2 ms | 1.13-1.19x | 2.28x / 2.49x | 0.28x / 0.30x |
| Small x1 / x10 (f4) | 2.25 / 26.7 ms | 2.37 / 26.6 ms | equal within noise | 1.23x / 1.03x | 0.07x |

- Medians are round 1 of the gpu-cpu lane (the repair result is a host
  object, so this feature has no gpu-only lane, as in waves 9-11).
- Giant and Huge x1/x10 are faster by 1.5-1.6x. Giant x1 and x10 pass 5x
  against the CPU lane of the same API. Against the base `repair_mesh` CPU
  lane, Giant x1 is 6.5x.
- Trueform was measured in the same holds and was slower than in the quiet
  wave-11 hold (196-203 ms at Giant x1, against 171 ms then). Even against
  that quieter 171 ms, the after Giant x1 median (122-124 ms) is 1.38x
  faster.
- Trueform still leads from Huge down. Its composite does less work than
  ours (no stitch, no fill, no provenance), so it is not like-for-like.
- The existing `repair_mesh` / `GpuMeshRepair::repair` API is unchanged and
  gets the GPU remap (item 2): Giant x1 192-204 ms in hold `f1`
  (GPU-only run), the same as base within this noise.

### What changed (kept)

1. **Flat provenance report (new public API, additive).**
   - Why: at Giant, about 40-50 ms of every call went into freeing the
     expanded report: about 5.3M small `Vec`s in `vertex_provenance`,
     `source_vertex_outputs` and `source_triangle_outputs`. Another 15-20
     ms went into building them. Freeing cannot be moved off the clock
     without changing the report type. So the new API returns the same
     information in a form without a heap allocation per item.
   - New: `repair_mesh_flat(mesh, options) -> MeshRepairFlatResult` and
     `GpuMeshRepair::repair_flat`. `MeshRepairFlatReport` has every field
     of `MeshRepairReport`, except that the four provenance fields are one
     `provenance: FlatRepairProvenance`.
   - `FlatRepairProvenance` keeps the repair's compact internal state as it
     is: `VertexSource` per vertex (`Single(u32)`, or the merged list for
     stitched vertices) and the compact `TriangleOrigins` (wave 11). It
     adds two `RepairIndexLists` (offsets plus values) for the
     source-to-output lists. Nothing is expanded.
   - Accessors: `vertex_contributions(v)` (an iterator of
     `RepairVertexContribution`), `triangle_origin(t)`
     (`RepairTriangleOriginRef`, borrowed), `source_vertex_outputs()`,
     `source_triangle_outputs()` (index, `get`, `iter`, `offsets`,
     `values`). There are also `to_vertex_provenance()`,
     `to_triangle_provenance()` and `RepairIndexLists::to_vecs()`.
   - `MeshRepairFlatReport::into_report()` and
     `MeshRepairFlatResult::into_result()` give exactly the
     `MeshRepairReport` / `MeshRepairResult` of `repair_mesh`.
   - The source-to-output lists use the same parallel counting sort as
     `outputs_per_source`. Each list is then sorted in place, in blocks of
     65536 lists in parallel, instead of being copied out into its own
     `Vec`.
   - **Old API:** `repair_mesh`, `GpuMeshRepair::repair`,
     `MeshRepairReport` and `MeshRepairResult` keep their types, values and
     code path. The pipeline is shared and picks the provenance form at the
     provenance step: the expanded form is built exactly as before, beside
     the after-diagnosis. The no-unrequested-regression check now reads the
     origins through a closure that works on either form, with the same
     errors in the same order.
   - Effect, traced Giant x1 (hold `f3`, medians):
     - provenance build 33.3 → 16.8 ms;
     - after-diagnosis plus provenance 39.9 → 22.4 ms;
     - nothing left to free: the call median (122-124 ms) now equals the
       traced pipeline total (125.7 ms). For base, the call median is 202
       ms against a 146.5 ms pipeline.
   - The CPU `repair_mesh_flat` is also faster than `repair_mesh`: 722-743
     against 793-824 ms at Giant x1.
2. **GPU triangle remap for diagnosis 3 (the stitch candidate).**
   - What changed before: the stitch renumbers vertices, so the suffix
     compare re-uploaded almost the whole triangle buffer (7.5 ms at
     Giant).
   - Now `remapped_by_parent` also returns its `old_to_new` map. The stitch
     passes it to the diagnoser as a hint (`RepairDiagnoser::remap_hint`,
     crate-internal, a no-op by default).
   - On the next upload, the GPU diagnoser checks three things:
     - the hint's mesh is the resident one;
     - the triangle counts match;
     - every triangle from the first changed one on equals the resident
       triangle mapped through `old_to_new`. This check is exact, over all
       those triangles, in parallel from 65536.
   - If they hold, it writes only `old_to_new[base..]` (`base` is the first
     moved vertex) and runs `remap_corners` (new
     `shaders/gpu_repair_remap.wgsl`). The kernel renumbers the resident
     corners in place: integer loads and stores only, so the result is
     exact.
   - Any failed check, a map larger than the triangle suffix, or a dispatch
     past the device limit falls back to the old upload.
   - The vertex-map buffer (vertex capacity × 4 bytes, at most a third of
     the positions buffer) is created on first use. It uses two storage
     buffers and one uniform per stage, so it fits the WebGPU default
     limits.
   - Sizes are computed in `u64` (wasm32-safe).
   - A/B, flat workload, gpu-cpu only, interleaved, hold `h2`:
     - Giant x1 medians 121.7 / 127.9 / 129.9 / 128.3 ms against 130.7 /
       138.3 / 134.4 / 142.3 ms without the remap (means 127.0 against
       136.4, 1.07x).
     - Traced diagnosis 3 at Giant goes from 20.7-21.1 to 15.5-15.8 ms; its
       upload goes from 7.5 to 3.6 ms (map plus check).
     - Huge x1: 29.1 / 32.5 against 27.8 / 32.7 ms, neutral.

### Exactness

- `tests/gpu_mesh_repair.rs` covers every fixture × limit variant ×
  option, natively and with `CRATER_GPU_LIMITS=webgpu-default`. For
  each one, it now also checks four things:
  - `repair_flat` (GPU) equals `repair_mesh_flat` (CPU): mesh and report;
  - its `into_result()` equals `repair_mesh` bit for bit (mesh and every
    report field);
  - the errors are equal;
  - at least one stitch renumbered the resident triangles on the GPU
    (`gpu_remap_count() > 0`).
- The lib tests extend `parallel_outputs_per_source_equals_serial_build`
  (flat lists equal the serial reference, including the edge cases) and
  `concurrent_provenance_finish_equals_sequential_build` (`finish_flat`
  expands to the reference).
- The screen's new `flat` workload checks once per run, outside the timer,
  that `repair_mesh_flat(..).into_result()` equals `repair_mesh`. Every run
  printed `flat report expands to the repair_mesh report: equal`.
- The screen compares the last call of every lane with the CPU result.
  Every run exited 0. `gpu_stitch_remaps` is above 0 in every after-run.

### Phases (traced, hold `f3`, gpu-cpu Giant x1, medians, ms)

| phase | base (`repair_mesh`, 17 calls) | after (`repair_mesh_flat`, 28 calls) |
| --- | ---: | ---: |
| diagnose before (diag1: upload 19.1 / 18.2) | 32.0 | 30.8 |
| remove duplicates | 3.5 | 3.7 |
| stitch (diagnoser) | 58.9 (31.5) | 55.9 (30.5) |
| — diag3 upload | 7.4 | 3.5 |
| fill | 9.2 | 9.6 |
| finish mesh | 2.2 | 2.3 |
| provenance build (beside diag4) | 33.3 | 16.8 |
| after + provenance | 39.9 | 22.4 |
| **pipeline total** | **146.5** | **125.7** |
| call median, untraced lane timing (f1) | 202 | 124 |

### Before/after in the same hold (gpu-cpu; one-hit is round 0, the other gpu columns are round 1, ms)

Notes on the table:
- **Base** is `repair_mesh` built from `8a84a262` (`screen-fint`, wave
  11). Its repair sources are identical to `6141a9e9` (the base): the only
  difference in `gpu_repair.rs` is a wasm-only `cfg`.
- **After** is `repair_mesh_flat` at `a79ba428` (`screen-remap2`).
- **cpu-only median** is the CPU lane of the same API (base:
  `repair_mesh`, after: `repair_mesh_flat`); **x vs CPU** uses it.
- **TF** is the Trueform composite (`trueform_repair_screen.exe`, 16
  threads), run in the same hold.
- **x vs TF** is TF divided by ours, like for like (median/median,
  p95/p95, p99/p99). Below 1 means TF is faster.
- **p99** is a true p99 only at 500 samples or more; otherwise it is the
  maximum, marked `(max)`. Huge and Giant cells are budget-bound at 8-12 s
  per lane.
- **Loads.** The CPU gate (30-s mean under 20 %) passed for `f2` (19.7 %),
  `f3` (19.5 %) and `f5`. It did not pass for:
  - `f1`: best window 30.8 %, 23.5 % at lock;
  - `f4`: best 26.8 %, 23.4 % at lock;
  - `h1`/`h2` (development): 30-45 %.
- All runs set `CRATER_TRACE_REPAIR` (empty, as in wave 11), base and
  after alike.

| Row | Build (hold) | gpu-cpu one-hit | gpu-cpu median r0 / r1 | gpu-cpu p95 | gpu-cpu p99 | cpu-only median (same API) | x vs CPU | TF median / p95 / p99 | x vs TF (med / p95 / p99) | n |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S x1 | base (f4) | 6.97 | 2.28 / 2.25 | 2.78 | 3.23 | 3.03 | 1.34x | 0.175 / 0.224 / 0.241 | 0.08 / 0.08 / 0.07 | 600 |
| S x1 | after (f4) | 6.58 | 2.21 / 2.37 | 2.74 | 3.57 | 2.92 | 1.23x | 0.175 / 0.224 / 0.241 | 0.07 / 0.08 / 0.07 | 600 |
| S x10 | base (f4) | 37.3 | 26.3 / 26.7 | 30.7 | 33.8 (max) | 29.8 | 1.12x | 1.89 / 2.10 / 2.27 (max) | 0.07 / 0.07 / 0.07 | 100 |
| S x10 | after (f4) | 30.6 | 24.5 / 26.6 | 31.0 | 31.8 (max) | 27.4 | 1.03x | 1.89 / 2.10 / 2.27 (max) | 0.07 / 0.07 / 0.07 | 100 |
| M x1 | base (f3) | 11.5 | 7.00 / 6.91 | 8.24 | 9.17 | 14.4 | 2.09x | 1.63 / 1.88 / 2.02 | 0.24 / 0.23 / 0.22 | 500 |
| M x1 | after (f3) | 11.5 | 5.58 / 5.58 | 6.40 | 7.05 | 13.4 | 2.40x | 1.63 / 1.88 / 2.02 | 0.29 / 0.29 / 0.29 | 500 |
| M x10 | base (f4) | 85.3 | 65.1 / 68.9 | 72.5 | 72.9 (max) | 141 | 2.05x | 15.8 / 18.8 / 18.8 (max) | 0.23 / 0.26 / 0.26 | 30 |
| M x10 | after (f4) | 113 | 85.2 / 48.4 | 54.3 | 56.9 (max) | 134 | 2.76x | 15.8 / 18.8 / 18.8 (max) | 0.33 / 0.35 / 0.33 | 30 |
| M x10 | base (f5) | 89.2 | 64.6 / 64.7 | 79.2 | 100 (max) | 134 | 2.07x | 16.2 / 18.2 / 18.2 (max) | 0.25 / 0.23 / 0.18 | 30 |
| M x10 | after (f5) | 76.3 | 58.9 / 57.4 | 60.2 | 64.9 (max) | 131 | 2.28x | 16.2 / 18.2 / 18.2 (max) | 0.28 / 0.30 / 0.28 | 30 |
| M x10 | base (f5) | 84.1 | 68.6 / 63.1 | 67.5 | 67.6 (max) | 136 | 2.16x | 16.2 / 18.2 / 18.2 (max) | 0.26 / 0.27 / 0.27 | 30 |
| M x10 | after (f5) | 73.8 | 57.0 / 53.2 | 57.2 | 60.3 (max) | 133 | 2.49x | 16.2 / 18.2 / 18.2 (max) | 0.30 / 0.32 / 0.30 | 30 |
| H x1 | base (f1) | 63.1 | 49.4 / 48.8 | 58.6 | 60.7 (max) | 143 | 2.94x | 25.6 / 29.6 / 31.8 (max) | 0.52 / 0.51 / 0.52 | 30 |
| H x1 | after (f1) | 54.5 | 32.4 / 33.9 | 40.9 | 43.0 (max) | 135 | 3.99x | 25.6 / 29.6 / 31.8 (max) | 0.75 / 0.72 / 0.74 | 30 |
| H x1 | base (f5) | 67.0 | 50.0 / 49.4 | 55.5 | 63.2 (max) | 143 | 2.89x | 24.1 / 27.1 / 29.9 (max) | 0.49 / 0.49 / 0.47 | 30 |
| H x1 | after (f5) | 55.3 | 32.5 / 32.6 | 40.6 | 42.1 (max) | 131 | 4.02x | 24.1 / 27.1 / 29.9 (max) | 0.74 / 0.67 / 0.71 | 30 |
| H x10 | base (f3) | 690 | 503 / 509 | 520 | 520 (max) | 1405 | 2.76x | 259 / 296 / 296 (max) | 0.51 / 0.57 / 0.57 | 5 |
| H x10 | after (f3) | 464 | 332 / 341 | 357 | 357 (max) | 1351 | 3.96x | 259 / 296 / 296 (max) | 0.76 / 0.83 / 0.83 | 5 |
| G x1 | base (f1) | 421 | 289 / 202 | 281 | 281 (max) | 824 | 4.08x | 203 / 257 / 312 (max) | 1.01 / 0.91 / 1.11 | 8 |
| G x1 | after (f1) | 346 | 123 / 124 | 150 | 150 (max) | 743 | 5.99x | 203 / 257 / 312 (max) | 1.64 / 1.71 / 2.08 | 8 |
| G x1 | base (f5) | 387 | 187 / 201 | 240 | 240 (max) | 793 | 3.94x | 196 / 235 / 245 (max) | 0.98 / 0.98 / 1.02 | 8 |
| G x1 | after (f5) | 316 | 114 / 122 | 148 | 148 (max) | 722 | 5.91x | 196 / 235 / 245 (max) | 1.61 / 1.59 / 1.65 | 8 |
| G x10 | base (f2) | 2575 | 2196 / 2214 | 2271 | 2271 (max) | 8003 | 3.61x | 1874 / 2136 / 2136 (max) | 0.85 / 0.94 / 0.94 | 3 |
| G x10 | after (f2) | 1625 | 1354 / 1381 | 1430 | 1430 (max) | 7530 | 5.45x | 1874 / 2136 / 2136 (max) | 1.36 / 1.49 / 1.49 | 3 |

Notes on single cells:
- The Medium x10 `f4` after row (85.2 / 48.4 ms) is bimodal. The two
  interleaved pairs in `f5` (57.4 and 53.2 against 64.7 and 63.1 ms) are
  the cells to quote.
- One-hit values include the cold GPU clocks after the CPU lane (about 400
  ms of load to ramp). That is why the one-hit is about 2.5x the median at
  Giant x1.

### Design choices and neutral results

- **The legacy report is not built from the flat one** (`repair_mesh` =
  `repair_mesh_flat` + `into_report`). The expansion would then run after
  the after-diagnosis instead of beside it. This is a design choice, not
  measured; the legacy path keeps its own overlapped build.
- **The GPU remap is neutral at Huge** (above). It stays, because its gain
  at Giant is clear and the final holds show no cost at Huge, Medium or
  Small. No idea was measured and rejected in this wave.

### Not attempted (next steps)

- **The Giant upload of diagnosis 1** (18 ms of 124) is still bound by the
  Gen1 link (see wave 11's rejected staging ideas).
- **The stitch's host part** (about 25 ms at Giant):
  - `remapped_by_parent` and the two `as_mesh` copies. The parallel remap
    and parallel clone were rejected in wave 11.
  - What is left is the per-vertex `VertexSource` rebuild. It might become
    a copy of the unchanged ranges (not measured).
- **Huge and smaller**, where Trueform still leads (0.74-0.76x at Huge).
  Every repair runs four diagnoses, each with a fixed upload, submission
  and readback cost, plus the host phases. Huge was not traced in this
  wave.

### Checks (2026-11-09, `a79ba428`)

- `gpu_mesh_repair` passes natively (4.8 s) and with
  `CRATER_GPU_LIMITS=webgpu-default` (7.1 s). It includes the flat
  checks and the remap count.
- `gpu_mesh_repair_dx12` passes under FXC. All 15 repair entry points plus
  `remap_corners` compile; `remap_corners` takes 25 ms.
- `mesh_repair`: 23 passed, 1 ignored.
- `cargo test --release -p crater-mesh --lib`: 577 passed, 54 ignored.
- These wasm checks pass, with no warnings in `repair.rs` or
  `gpu_repair.rs`:
  - `cargo check -p crater-wasm --target wasm32-unknown-unknown`;
  - `cargo check --release -p crater-mesh --features gpu --target
    wasm32-unknown-unknown`.
- Raw JSON, logs, hold scripts and `tables.md` are in
  `results/2026-11-09-windows-w12-full-repair/`. The holds are:
  - `h1`, `h2`: development and the remap A/B;
  - `f1`-`f5`: final cells.

  Logs over 300 kB keep only the lane lines
  (`*.trace-lines-dropped.log`).

## 2026-11-15: full repair, derived stitch diagnosis, upload hints, compact vertex sources, packed triangles (wave 14 resume, branch `gpu-w14r/full-repair`)

**Result: `repair_mesh_flat` on the gpu-cpu lane is 1.33-1.56x faster than wave 12 at Huge (every round and hold pairing) and 1.7x at Giant, in the same holds, with the mesh and the report bit-identical to the CPU. Huge now passes 5x against the cpu-only lane of the same build (5.9x; 5.3x in a sustained stream). At Huge x1, warm, Crater's full repair is level with the Trueform composite on the median only: about 1.15x (1.13-1.18x in the standard cells, parity in a sustained stream). Trueform is ahead on the first call (ours is 0.68-0.84x of its speed), the maxima are level, and Huge x10 is parity. The composite does less work than the repair (see below).**

| size (gpu-cpu medians, same hold) | base r0 / r1 | after r0 / r1 | gain r0 / r1 | after vs its cpu-only lane (r1) | after vs Trueform median (r1) | n |
|---|---:|---:|---:|---:|---:|---:|
| S x1 (fc) | 2.22 / 2.38 ms | 1.56 / 1.60 ms | 1.42x / 1.48x | 1.51x | 0.12x | 600 |
| S x10 (fc) | 28.7 / 28.0 ms | 19.4 / 20.3 ms | 1.48x / 1.38x | 1.35x | 0.09x | 100 |
| M x1 (fb) | 6.18 / 5.92 ms | 4.22 / 4.09 ms | 1.46x / 1.45x | 3.20x | 0.39x | 500 |
| M x10 (fc) | 58.8 / 54.1 ms | 34.4 / 33.6 ms | 1.71x / 1.61x | 3.89x | 0.52x | 30 |
| H x1 (fa) | 32.0 / 34.0 ms | 24.0 / 22.9 ms | 1.33x / 1.49x | 5.94x | 1.18x | 30 |
| H x1 (fc) | 32.5 / 33.9 ms | 21.7 / 21.7 ms | 1.50x / 1.56x | 5.90x | 1.13x | 30 |
| H x10 (fa) | 362 / 345 ms | 232 / 229 ms | 1.56x / 1.51x | 6.12x | 1.06x (parity) | 5 |
| G x1 (fa) | 132 / 134 ms | 79.6 / 77.8 ms | 1.66x / 1.72x | 10.87x | 2.90x | 8 |
| G x10 (fb) | 1469 / 1572 ms | 886 / 906 ms | 1.66x / 1.74x | 9.05x | 3.00x (indicative) | 3 |

- Medians are of the gpu-cpu lane, round 0 and round 1 (waves 11 and 12 quoted round 1; full repair has no gpu-only lane: its result is a host object). **n** is the sample count per round. With 5, 8 and 3 samples the Huge x10, Giant x1 and Giant x10 cells have no p95 of their own (it is the maximum), and the Giant x10 ratio against Trueform is indicative only.
- **Against the CPU.** The ratio uses the cpu-only lane of the *after* build in the same run (136 and 128 ms at Huge x1), which got the host-side changes too. Against the cpu-only lane of the base build (144 and 139 ms) the after build is at 6.3-6.5x; that number is progress since wave 12, not the lane ratio. In the sustained stream below the ratio is 5.3x (128 / 24.1 ms).
- **Against Trueform.** The Trueform composite is `tf::cleaned` (exact weld, duplicate and degenerate face removal) plus the boundary edges and paths. It does not fill holes, certify the stitch, diagnose before and after, or report provenance, and its output still has 36 boundary edges in 12 loops, so it is not like-for-like (`lean` is; see the review pass below). It was re-run in every hold, but last in each group of runs, not interleaved with ours. **On the first call of a process Trueform is ahead**: 35.6 and 32.8 ms against our 42.2 and 48.6 ms at Huge x1, and about 0.69x for us at Huge x10 and Giant x1 (table below). The maxima of the 30 warm samples are level (1.04x and 1.12x).
- **The lane has two speeds, and that is new information.** The GPU work slows down when a workload keeps the GPU less than about a quarter busy for a second or two (see "The trace"). A stream of Huge repairs is such a workload. The standard cells (500 ms warm-up, then 30 samples) end before or just as it sets in; the sustained rows below (300 samples) run past it.

Base: `origin/dev` `06097e14` (repair sources of wave 12) plus two bench-only patches, archived with the results: `patch_screen.py` (the screen's diagnostic knobs) and `patch_trace.py` (trace-only steps in `repair.rs` and `gpu_repair.rs`, inactive unless `CRATER_TRACE_REPAIR` is set). Binary `screen-base.exe`, sha256 `21ff40f690a42ac90931538c9d8ea0f543882840ab40fb0988dc06b34e02bdd8`. After: `8b7e468b` plus the screen's `digest` workload (committed with `871c1af6`), binary `screen-fin.exe`, sha256 `778fe7f8edd7ae53ef08bc0f488149725a2be78f47f22e3a76b5589a652c82de`. Both were built from this branch's worktree in its one target directory, the base while the worktree stood at the base sources plus the two patches; both build logs show `Compiling boolcompute` (`build-base.log`, `build-fin.log`). The review pass below builds the base in a worktree and a target directory of its own (`screen-base2`), and its base cells agree with these. The final cells ran on a loaded machine (37-59 % CPU at the lock); see the load note under the table for the quieter screens. Raw JSON, logs, hold scripts and the phase tools are in `results/2026-11-15-windows-w14r-full-repair/`: `d1`, `d2` (diagnostic holds), `s1`-`s4` (candidate screens), `fa`-`fc` (final cells). Logs over 300 kB keep only the lane lines (`*.trace-lines-dropped.log`).

### The trace (Huge x1, `CRATER_TRACE_REPAIR`)

The trace now has steps inside the stitch and the fill and inside the upload. Medians of the traced calls 5-80 of a lane (the fast GPU state), ms:

| phase | base (hold `s1`) | after (hold `s4`, candidate `c4`: the final hot path) | what changed |
| --- | ---: | ---: | --- |
| diagnose before (diagnosis 1) | 6.5 | 4.55 | |
| - positions upload | 1.13 | 1.14 | link-bound |
| - triangles upload | 2.22 | 1.51 | packed: 8 bytes per triangle instead of 12 |
| - passes, encode | 0.30 | 0.30 | |
| - host scalars and working copy before the wait | 2.0 | 0.3 | they now run beside the upload |
| - wait | 0.07 | 0.77 | the GPU work, no longer hidden behind the host |
| - lists | 0.67 | 0.45 | boundary trace without maps |
| remove duplicates | 0.68 | 0.00 | only the triangles after the first removed one move |
| stitch | 10.7 | 6.1 | |
| - mesh before the stitch | 1.02 | 0.37 | moved, not copied; block validation |
| - diagnosis 2 | 2.55 | 0.36 | derived on the host, no GPU diagnosis |
| - match | 0.30 | 0.20 | |
| - `remapped_by_parent` | 2.7-2.9 | 2.8 | same algorithm; it measured 3.2-3.7 once the geometry was lent (screens `s1`, `s2`) and 2.8 again with the compact vertex sources (`s3`) |
| - candidate mesh | 1.03 | 0.26 | moved; its copy back runs beside diagnosis 3 |
| - diagnosis 3 | 2.65 | 2.05 | no prefix compare, no remap check, the remap pass rides in the diagnosis submission |
| - accept | 0.21 | 0.00 | no per-vertex drop |
| fill | 2.0 | 0.82 | local index in one pass, 1.47 -> 0.48 |
| finish mesh | 0.54 | 0.35 | block validation |
| diagnose after + provenance (diagnosis 4) | 4.5 | 2.65 | provenance 3.1 -> 1.35, no prefix compare, host work beside the submission |
| **pipeline total** | **25.2** | **14.4-14.9** | |

Giant x1 in the same holds, lane medians of round 0 / round 1: 115 / 125 ms (base, `s1`) to 68.5 / 71.0 ms (`s4`).

**What does not scale down from Giant, and what the trace found:**

1. **The diagnoses were not the fixed cost; the host around them was.** A standalone diagnosis at Huge takes 0.9-1.0 ms on the GPU. Inside the base repair each of the two stitch diagnoses cost 2.5-2.7 ms, of which 1.0 ms was the GPU: the rest was a prefix compare of both arrays (0.45 ms), the remap check (0.45 ms, diagnosis 3), the pass rebuild and encode (0.3 ms), and the list decoding (0.4-0.7 ms).
2. **The pass rebuild is not the reason for slow diagnoses.** Hold `d1`: a standalone diagnosis that alternates between two meshes (a suffix upload and a rebuild of about 45 bind groups per call) has the same fence wait as one that does not: 0.90 against 0.90 ms. It costs 0.3-0.4 ms on the host per call and nothing on the GPU.
3. **A low GPU duty cycle is.** This is consistent with the driver lowering the GPU clocks under light load; the clocks themselves were not read. Holds `d1` and `d2`: with the GPU busy less than about a quarter of the time, the same diagnosis slows down in steps over one to two and a half seconds. On the gpu-only lane its fence wait goes from 0.93 ms to 3.2 ms (5 ms idle per call) and 4.4 ms (30 ms idle), which is 4.6x at the floor (`d1`). The steps, from the per-call trace:

   | idle per call (standalone gpu-cpu diagnosis, alternating meshes, hold `d2`) | GPU duty, about | submit to completion, first 50 calls -> after 2-3 s (the host scalars set a floor of 2.0 ms) |
   | ---: | ---: | --- |
   | 0 ms | 27 % | 2.0-2.3 -> 2.0-2.2 ms (stays fast) |
   | 1 ms | 21 % | 2.0 -> 2.8-3.2 ms |
   | 2 ms | 17 % | 2.0 -> 2.8-3.4 ms |
   | 4 ms | 13 % | 2.5 -> 4.4 ms |
   | 8 ms | 8 % | 2.4 -> 4.4 ms |

   The base repair keeps the GPU 16 % busy (4 ms of 25), so a stream of Huge repairs is such a workload. The clean evidence is the repair run with 30 ms of idle time before every call (`d1`, `huge-x1-base-flat-idle30`, per-call totals in `d1-call-totals.txt`): after about two seconds its calls go from 25.7 to 37.4 ms (medians of calls 5-35 and of the last 43). Of those 11.7 ms, 10.0 are the four fence waits (0.07 -> 3.23, 1.01 -> 4.29, 0.97 -> 3.94 and 0.09 -> 0.70 ms), and the host-only steps stay within 12 % (the remap 2.47 -> 2.76 ms, the fill index 1.62 -> 1.81 ms). The plain run of that hold (no idle time) also drifts, from 26.4 to 36.2 ms, but only 4.2 ms of it are the waits: its host-only steps slowed by 15-50 % over the same calls (the remap 2.73 -> 3.88 ms, the fill index 1.64 -> 2.44 ms), so about half of that drift is machine load, not the GPU. With a second thread keeping the GPU busy (bench knob `REPAIR_SCREEN_GPU_WARM`), the same lane stays at 25-26 ms for all 158 calls. In the slow state the four waits are a third of the base call (12.2 of 37.4 ms), so a stream pays for its host time with slower diagnoses on top.
4. **The page faults of fresh allocations are not.** 503 per gpu-cpu call (2 MiB), measured with the process counter (`s2`).
5. **The host steps are memory-bound.** A lap profile of the CPU path (`prof-huge.log`): the per-vertex loop of `remapped_by_parent` is 3.6 of its 5.1 ms, and it read and wrote a 32-byte `VertexSource` per vertex.

### What changed (kept)

All of it is on the shared pipeline unless it says GPU.

1. **Diagnosis 2 is derived on the host (GPU diagnoser).** The stitch needs the six certificate counts and the boundary table of the mesh after duplicate removal. `derive_counts_after_removal` computes them from the diagnosis before the removal:
   - removing triangles changes an edge's use count only on edges between vertices of removed triangles, a vertex fan only at such a vertex, the exact zero-area count by the removed zero-area triangles, and the duplicate count by one per removed triangle (each is a later member of its position class);
   - one parallel scan collects the triangles that touch those vertices; their edges and fans are recounted before and after with the rules of the whole-mesh diagnosis (`edge_class` of the fill index, and `fan_is_disconnected`, factored out of `disconnected_vertex_fans`);
   - the boundary uses are the unchanged ones plus the recounted edges left with one use, renumbered, then traced by `trace_boundary_uses` as before.

   It returns nothing when a count would underflow, the uses do not add up, or the boundary-edge limit is exceeded; the whole-mesh diagnosis then runs and reports as before. The derived entry answers counts-only requests alone (a full request diagnoses on the GPU). The CPU diagnoser does not use it: `repair_mesh` on the CPU stays the literal reference.
2. **The host work of diagnoses 1 and 4 runs beside the upload and the submission (GPU).** It used to start after them. `rayon::join` on native targets from 65536 triangles; in sequence on wasm and below.
3. **The stitch moves the geometry instead of cloning it.** `lend` moves the vertices and triangles into the mesh that is diagnosed; the state reads them there. The candidate gets its copy back while diagnosis 3 is in flight (`diagnose_counts_overlapped`). A stitch without a match or with a rejected certificate copies the geometry back, as many copies as before.
4. **The pipeline states the unchanged prefix (GPU).** After a stitch: the vertex map and the first vertex whose index or position bits changed, counted in the per-vertex loop. After the hole fill: the vertex and triangle counts before it (the fill only appends). The upload uses the statement when it was made for exactly the resident mesh and the mesh being uploaded (shared storage on both sides), and compares otherwise. This replaces the prefix compares of diagnoses 3 and 4 and the exact check of the remap.
5. **Duplicate removal moves only the triangles after the first removed one.**
6. **The local fill index scans the triangles once.** One pass in blocks collects the edge uses, the corners and the facet classes; the three position keys of a facet are tested before they are sorted; the position set uses a seeded multiply-rotate hash; the incidence is a sorted column instead of an offset per vertex.
7. **Compact vertex sources.** `VertexSources` holds one `u32` per vertex and a map for stitched vertices, instead of a 32-byte enum per vertex. `FlatRepairProvenance` keeps it; its accessors return the same values.
8. **The flat source-to-output lists are one serial counting sort each**, side by side, over the compact sources (`index_lists_of_singles`): filled from each list's end in descending output order, so only the lists that got a merged vertex or a cap are sorted.
9. **`trace_boundary_uses` without maps.** The uses leaving a vertex are a run of the sorted list; the incoming count comes from a sorted column.
10. **Block validation of the deferred mesh constructor**: whole blocks are tested without branches, then the first failing block is scanned.
11. **Packed triangle upload (GPU, new kernel `unpack_triangles`).** From 65536 triangles and up to 2^21 vertices, a triangle is sent as two words (three 21-bit indices) and unpacked on the GPU with integer loads and stores. It is packed straight into the staging memory of the write. The unpack pass and the stitch remap pass now ride in the diagnosis submission. The standalone diagnosis gets this too: Huge x1 gpu-cpu 6.2 -> 5.4-5.5 ms (hold `s3`, measured with the earlier packing variant of that screen).
12. **A bit set for the irregular-fan scan (GPU).**

### Exactness

- **Derived diagnosis.** `derived_removal_counts_equal_the_whole_mesh_diagnosis` (lib): 61 random defective soups (coincident vertices, repeated indices, collinear corners, duplicates through the same and through other vertices; one with 70,000 triangles for the parallel scan), each with four removal sets (all duplicates, every second, one, none): the derived counts and boundary table equal `diagnose_mesh_with_boundaries` of the reduced mesh, and the tight boundary limit is left to the whole-mesh diagnosis.
- **Hints and derived diagnoses on the GPU.** `gpu_mesh_repair` runs every fixture, option and limit variant three times: as before; with `set_hint_verification(true)`, where every upload hint is checked against the exact comparison of both meshes and every derived diagnosis against the whole-mesh GPU diagnosis of the same mesh (`hint_mismatch_count() == 0`); and with every triangle upload packed (`set_pack_min_triangles(1)`). Each pass asserts the GPU mesh and report equal the CPU ones, flat and expanded. Native and `CRATER_GPU_LIMITS=webgpu-default`.
- **Reference implementations kept in the tests**: the map-based boundary trace (400 random cases: random uses, soup boundaries, directed cycles), the general counting sort of the flat lists, the copying duplicate removal. New unit tests for the compact vertex sources (including a source vertex equal to the tag value) and for `lend`/`restore`.
- **The screen** compares the last call of every lane with the CPU result, and `repair_mesh_flat(..).into_result()` with `repair_mesh`, in every run of every hold. Every run exited 0. Giant has 1.33 M vertices, so its packed indices use bit 20.

### Before/after in the same hold (gpu-cpu; one-hit is round 0, the other gpu columns are round 1, ms)

Notes on the table:
- Untraced runs (`CRATER_TRACE_REPAIR` unset), unlike waves 11 and 12.
- **x vs CPU** uses the cpu-only median of the same binary. **x vs TF** is Trueform divided by ours, cell by cell: first call against first call, median against median, and so on. Below 1 means Trueform is faster.
- **p99** is a true p99 only at 500 samples or more; otherwise it is the maximum, marked `(max)`. **p95** is the maximum below 20 samples, marked the same way.
- **n** is the sample count per round, ours and Trueform's. Sample counts are those of wave 12. Huge and Giant cells are budget-bound: 5 samples at Huge x10, 8 at Giant x1, 3 at Giant x10.
- **TF one-hit** is the first call of the Trueform process, as ours is the first gpu-cpu call of round 0. Trueform ran after the base and after runs of its group, not interleaved with them.
- **Loads.** No final hold passed the CPU gate (30-s mean under 20 %): other agents were building throughout. At the lock: `fa` 44 %, `fb` 37 %, `fc` 59 %. Hold `fa` also overlapped a build and a CPU digest run of this agent's own (the first, void attempt at the old-against-new check below), which started in the same lock gap; its Huge x1 cells agree with those of `fc` (after 22.9 against 21.7 ms, base 34.0 against 33.9 ms). On a quieter machine both builds are faster: in screen `s4` (9.6 % at the lock; traced, GPU lane only, 150 samples) the after build is at 14.7-15.7 ms in round 0 and 16.1-20.0 ms in round 1 at Huge x1, against a Trueform median of 20.3 ms in that hold, and 68.5 / 71.0 ms at Giant x1; the base is at 27.9 / 32.4 ms at Huge x1 in screen `s2` (17.6 %).
- **Order.** Base and after alternate first place from cell to cell (`fa`: base first at Giant x1 and Huge x10, after first at Huge x1; `fc` repeats Huge x1 with base first). The x10 cells have one order each.

| Row | Build (hold) | gpu-cpu one-hit | gpu-cpu median r0 / r1 | gpu-cpu p95 | gpu-cpu p99 | cpu-only median | x vs CPU | TF one-hit | TF median / p95 / p99 | x vs TF (one-hit / med / p95 / p99) | n (ours / TF) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S x1 | base (fc) | 6.11 | 2.22 / 2.38 | 3.15 | 3.70 | 3.06 | 1.29x | 0.607 | 0.199 / 0.270 / 0.340 | 0.10 / 0.08 / 0.09 / 0.09 | 600 / 600 |
| S x1 | after (fc) | 15.9 | 1.56 / 1.60 | 1.89 | 2.11 | 2.41 | 1.51x | 0.607 | 0.199 / 0.270 / 0.340 | 0.04 / 0.12 / 0.14 / 0.16 | 600 / 600 |
| S x10 | base (fc) | 38.3 | 28.7 / 28.0 | 30.9 | 31.7 (max) | 27.2 | 0.97x | 3.23 | 1.91 / 2.35 / 2.54 (max) | 0.08 / 0.07 / 0.08 / 0.08 | 100 / 100 |
| S x10 | after (fc) | 27.5 | 19.4 / 20.3 | 22.2 | 23.5 (max) | 27.4 | 1.35x | 3.23 | 1.91 / 2.35 / 2.54 (max) | 0.12 / 0.09 / 0.11 / 0.11 | 100 / 100 |
| M x1 | base (fb) | 11.2 | 6.18 / 5.92 | 6.66 | 7.12 | 14.4 | 2.43x | 3.37 | 1.61 / 1.90 / 2.21 | 0.30 / 0.27 / 0.29 / 0.31 | 500 / 500 |
| M x1 | after (fb) | 9.19 | 4.22 / 4.09 | 4.61 | 5.01 | 13.1 | 3.20x | 3.37 | 1.61 / 1.90 / 2.21 | 0.37 / 0.39 / 0.41 / 0.44 | 500 / 500 |
| M x10 | base (fc) | 74.7 | 58.8 / 54.1 | 58.4 | 58.5 (max) | 143 | 2.64x | 19.4 | 17.4 / 19.0 / 19.0 (max) | 0.26 / 0.32 / 0.33 / 0.33 | 30 / 30 |
| M x10 | after (fc) | 53.9 | 34.4 / 33.6 | 37.1 | 37.6 (max) | 131 | 3.89x | 19.4 | 17.4 / 19.0 / 19.0 (max) | 0.36 / 0.52 / 0.51 / 0.51 | 30 / 30 |
| H x1 | base (fa) | 53.9 | 32.0 / 34.0 | 37.7 | 40.1 (max) | 144 | 4.24x | 35.6 | 26.9 / 32.6 / 33.8 (max) | 0.66 / 0.79 / 0.86 / 0.84 | 30 / 30 |
| H x1 | after (fa) | 42.2 | 24.0 / 22.9 | 26.0 | 32.5 (max) | 136 | 5.94x | 35.6 | 26.9 / 32.6 / 33.8 (max) | 0.84 / 1.18 / 1.25 / 1.04 | 30 / 30 |
| H x1 | base (fc) | 50.4 | 32.5 / 33.9 | 40.3 | 44.7 (max) | 139 | 4.08x | 32.8 | 24.6 / 28.6 / 33.1 (max) | 0.65 / 0.72 / 0.71 / 0.74 | 30 / 30 |
| H x1 | after (fc) | 48.6 | 21.7 / 21.7 | 27.3 | 29.5 (max) | 128 | 5.90x | 32.8 | 24.6 / 28.6 / 33.1 (max) | 0.68 / 1.13 / 1.05 / 1.12 | 30 / 30 |
| H x10 | base (fa) | 444 | 362 / 345 | 358 (max) | 358 (max) | 1500 | 4.35x | 265 | 242 / 270 (max) / 270 (max) | 0.60 / 0.70 / 0.75 / 0.75 | 5 / 5 |
| H x10 | after (fa) | 383 | 232 / 229 | 250 (max) | 250 (max) | 1403 | 6.12x | 265 | 242 / 270 (max) / 270 (max) | 0.69 / 1.06 / 1.08 / 1.08 | 5 / 5 |
| G x1 | base (fa) | 319 | 132 / 134 | 173 (max) | 173 (max) | 904 | 6.77x | 193 | 226 / 253 / 259 (max) | 0.61 / 1.69 / 1.46 / 1.50 | 8 / 20 |
| G x1 | after (fa) | 284 | 79.6 / 77.8 | 103 (max) | 103 (max) | 845 | 10.87x | 193 | 226 / 253 / 259 (max) | 0.68 / 2.90 / 2.45 / 2.51 | 8 / 20 |
| G x10 | base (fb) | 1850 | 1469 / 1572 | 1711 (max) | 1711 (max) | 9095 | 5.79x | 1888 | 2723 / 2732 (max) / 2732 (max) | 1.02 / 1.73 / 1.60 / 1.60 | 3 / 3 |
| G x10 | after (fb) | 1391 | 886 / 906 | 937 (max) | 937 (max) | 8197 | 9.05x | 1888 | 2723 / 2732 (max) / 2732 (max) | 1.36 / 3.00 / 2.92 / 2.92 | 3 / 3 |

**Sustained lane** (GPU lane only, up to 300 samples per round at Huge, so the lane runs past the point where the GPU slows down; the base reached its time budget after 235 and 218 samples). The gain is 1.55x in round 0 and 1.42x in round 1; against the after build's cpu-only lane of that hold (128 ms) round 1 is 5.3x, and against the Trueform median of that hold (24.6 ms) it is parity (1.02x):

| Row (sustained GPU lane, hold) | Build | median r0 / r1 | p95 r1 | p99 r1 | n r0 / r1 |
|---|---|---:|---:|---:|---:|
| H x1 (fc) | base | 32.1 / 34.2 | 39.4 | 44.2 (max) | 235 / 218 |
| H x1 (fc) | after | 20.7 / 24.1 | 28.6 | 30.7 (max) | 300 / 300 |

### Rejected (measured in the same hold, reverted)

- **16384-item minimum pieces for the parallel mesh validation** (`with_min_len` on `position_first`): 0.55 -> 0.63 ms per mesh (hold `s2`). The block test of item 10 replaced it.
- **Packing the triangles in parallel into a host buffer, then one write** (hold `s3`): inside the repair the pool is busy with the host scalars and the working copy at that moment, so the upload got slower: Huge 2.21 -> 2.38 ms, Giant 11.3 -> 13.4 ms. Packing straight into the staging memory on the calling thread is what is kept (Huge 1.51 ms, Giant 7.6 ms, hold `s4`).
- **The pass rebuild as the cause of slow diagnoses**: ruled out in hold `d1` before any code (see the trace).

### Not attempted, and what is open

- **`remapped_by_parent`** is now the largest host step (2.8 of 14.5 ms at Huge, 11.6 of 69 at Giant), and it is memory-bound in its per-vertex loop. Both known ways to shrink it are on the rejected list (the parallel remap of wave 11, the singleton-run copy of wave 13) and were not revived. Wave 13 rejected the singleton-run copy on mixed A/B medians. Those holds ran before the two GPU speeds were known, and Huge medians moved by 20-45 % with the state alone, so that A/B could not have resolved a 1-2 ms effect. A clean isolated re-test is the next step if the coordinator allows it.
- **The sustained state.** Keeping the GPU busy holds the fast state (bench knob, hold `d1`). It costs power for latency and would slow other GPU users, so it is not in the library. It could be an explicit option.
- **Diagnosis 3 on the host.** A stitch changes counts only around the merged vertices and their neighbours, so it could be derived like diagnosis 2 (about 2 ms at Huge in the fast state, more in the slow one). The duplicate count needs position classes around moved vertices; it was not started.
- **Diagnosis 1**: its GPU work (0.8 ms) now shows as a wait. Submitting the topology passes after the triangles and uploading the positions meanwhile would hide most of it.
- **Per-diagnosis host overhead**: passes and encode 0.3-0.4 ms, lists 0.35-0.45 ms, three times per repair.
- **The CPU fallback does not use the derived diagnosis.** It would save it one of four whole-mesh diagnoses (about 30 of 125 ms at Huge) and lower the gpu-cpu ratio accordingly.
- **Small** and Medium stay behind the Trueform composite. Small is 1.4-1.5x faster than the base (x1 2.38 -> 1.60 ms, x10 28.0 -> 20.3 ms) and now ahead of the CPU fallback at x10 too (1.35x), but the composite takes 0.2 ms there: a repair still makes three GPU round trips and a fixed amount of host work on a 968-triangle mesh. Medium is 1.45-1.6x faster (3.2-3.9x the CPU, 0.39-0.52x Trueform).

### Review pass (2026-11-16): a cutoff for the derived diagnosis, re-checks, and the duty cycle

**The cutoff (`6ad9864d`).** The derived diagnosis after duplicate removal (item 1 above) recounts, serially, every triangle that touches a removed one. On a mesh with many duplicates that is most of the mesh and far slower than the GPU diagnosis it replaces. Hold `rv1` measured it on the screen meshes with a second copy appended for every 1000th, 100th, 10th or every triangle (`REPAIR_SCREEN_DOUBLE_PERMILLE`), with the derivation always on (traced, GPU lane, base `screen-base2` built in a worktree and target directory of its own):

| Huge x1, doubled | triangles near a copy (the screen's count; the mesh's own duplicates add a few hundred) | derived (ms) | GPU diagnosis of the base (ms) |
| --- | ---: | ---: | ---: |
| 1 in 1000 | 7,812 (8,185-9,353 in all, `rv3`) | 1.80 | 5.37 |
| 3 in 1000 | 22,929 | 3.72 | 3.26 (`rv2`) |
| 1 in 100 | 74,035 | 15.8 | 5.35 |
| 1 in 10 | 574,322 | 218 | 6.77 |
| every triangle | 1,046,544 | 774 | 7.29 |

At Medium (30,712 triangles plus copies) the recount costs 0.55 / 4.7 / 28.4 ms against a GPU diagnosis of 0.64 / 0.79 / 1.63 ms; at Small (1,064 and 1,936 triangles) 0.18 and 0.51 ms against 0.34 and 0.35 ms. So the recount takes about 0.2 us per near triangle plus a scan of 0.8 ns per triangle, and the GPU diagnosis 0.35-0.5 ms plus 5 ns per triangle; they meet near `2400 + triangles / 44`. The GPU diagnoser now derives only while at most `max(1024, triangles / 64)` triangles are near a removed one, below that line at every size; past it, the whole-mesh GPU diagnosis runs as before the derivation existed. It checks the removed count before any work per removed triangle and stops the scan once it passes the cutoff (`NotDerived::TooManyNear`, counted by `declined_derivation_count`). The CPU diagnoser does not derive in this branch.

The cutoff was confirmed once against the base in hold `rv2` (`6ad9864d` against `screen-base2`, GPU lane, gpu-cpu medians round 0 / round 1, ms; 46 % CPU load at the lock; order alternating):

| doubled | Huge x1 base | Huge x1 head | Medium x1 base | Medium x1 head | Small x1 base | Small x1 head |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| none (`rv3`, head only) | | 15.8 / 16.1 (derived) | | 3.66 / 3.41 (derived) | | 1.59 / 1.66 (derived) |
| 1 in 1000 | 34.0 / 39.2 | 27.3 / 29.9 (declined) | | | | |
| 3 in 1000 | 39.1 / 31.7 | 23.8 / 23.5 (declined) | | | | |
| 1 in 100 | 41.4 / 49.7 | 27.0 / 34.2 (declined) | 6.53 / 5.96 | 5.48 / 4.81 (declined) | | |
| 1 in 10 | 97.1 / 108 | 77.1 / 91.0 (declined) | 9.13 / 8.18 | 6.87 / 7.66 (declined) | 2.85 / 2.83 | 2.09 / 2.02 (derived) |
| every triangle | 280 / 266 | 258 / 266 (declined) | 19.2 / 18.6 | 18.1 / 18.1 (declined) | 2.72 / 2.73 | 2.82 / 2.83 (declined) |

No duplicate-heavy mesh is slower than the base beyond noise; the worst cell is Small with every triangle doubled, 0.97x (2.82 against 2.73 ms), where the derivation is declined after a scan of 0.01 ms. The standard screen meshes, which have a few duplicates, still derive at every size (hold `rv3`: Small, Medium, Huge and Giant, every call derived, none declined). The cutoff is conservative: Huge with 1 in 1000 doubled is just past it (the near count lies between 8,185 and 9,353, so the divisors 56, 48, 40 and 32 derive it at 1.4-1.7 ms), and pays the GPU diagnosis (4.8 ms traced in `rv2`) instead. A tighter line was not tried, to keep the decision on the measured side.

Tests: `derived_removal_counts_on_duplicate_heavy_meshes_and_their_cutoff` (lib; soups doubled entirely and by a tenth, with the cutoff at, one below and far below the near count, and below the removed count) and, in `gpu_mesh_repair`, four doubled fixtures (a 32x16 sphere doubled entirely, a 72x40 sphere doubled by a tenth and by a hundredth, a sphere doubled entirely) with a pass where the cutoff declines before and after the scan (at least four declines asserted) and the verified pass with the cutoff lifted (no decline). Each asserts the GPU mesh and report equal the CPU ones.

**Re-checks of the other workloads against the base** (holds `rc1` and `rc2`, `6ad9864d` against `screen-base2`, untraced, base and head alternating first place; 48-59 % CPU load at the locks; medians round 0 / round 1, ms, and head over base):

| workload, size x1 | lane | base | head | head / base |
| --- | --- | ---: | ---: | ---: |
| `repair` (expanded report), Small | gpu-cpu | 3.04 / 2.69 | 1.58 / 1.75 | 1.92x / 1.53x |
| `repair`, Medium | gpu-cpu | 7.17 / 8.67 | 5.92 / 6.33 | 1.21x / 1.37x |
| `repair`, Huge | gpu-cpu | 45.7 / 55.7 | 35.3 / 43.6 | 1.29x / 1.28x |
| `repair`, Giant (8 samples) | gpu-cpu | 220 / 256 | 203 / 206 | 1.08x / 1.25x |
| `diagnose`, Small / Medium | gpu-cpu | 0.268 / 0.306, 1.02 / 1.16 | 0.259 / 0.289, 0.967 / 0.952 | 1.03-1.21x |
| `diagnose`, Huge / Giant | gpu-cpu | 6.54 / 6.36, 28.3 / 28.2 | 5.56 / 5.53, 24.3 / 23.6 | 1.15-1.20x |
| `diagnose`, all sizes | gpu-only | | | 0.95-1.05x |
| `si`, Small / Medium / Huge | gpu-cpu | 0.616 / 0.589, 2.35 / 2.30, 13.8 / 13.8 | 0.579 / 0.584, 2.36 / 2.36, 14.9 / 14.3 | 0.93-1.06x |
| `si`, Small / Medium / Huge | gpu-only | | | 0.95-1.05x |
| `lean`, Small / Medium / Giant | gpu-cpu | 0.293 / 0.316, 0.691 / 0.683, 39.7 / 40.5 | 0.289 / 0.303, 0.670 / 0.666, 38.2 / 37.5 | 1.01-1.08x |
| `lean`, Huge | gpu-cpu | 7.82 / 7.92 | 8.68 / 8.86 (run a), 7.61 / 7.30 (run b) | 0.89x (a), 1.03-1.08x (b) |

The expanded `repair` gains like the flat one; `diagnose` gains on the gpu-cpu lane from the packed triangle upload and the bit set (item 11 and 12) and is unchanged on the gpu-only lane; `si` and `lean` do not use the changed code and stay within noise (the Huge `lean` head ran twice around the base and lands on both sides of it; `si` Huge has 10 samples).

**`lean` against Trueform, interleaved in the same hold** (`rc2`: base, Trueform, head, Trueform, head, per size). `lean` is the like-for-like workload: the same exact weld, duplicate and degenerate removal and boundary extraction as the Trueform composite, with no hole fill, certificate or provenance. Medians (ms, round 1 of the head's two runs) and Trueform over ours:

| size x1 | Trueform (two runs) | head gpu-only | head gpu-cpu | head cpu-only | x vs TF (gpu-only / gpu-cpu / cpu-only) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small | 0.224 / 0.225 | 0.264 / 0.255 | 0.303 / 0.274 | 0.185 / 0.177 | 0.85-0.88x / 0.74-0.82x / 1.21-1.27x |
| Medium | 1.83 / 1.80 | 0.273 / 0.271 | 0.666 / 0.689 | 6.41 / 6.40 | 6.6-6.7x / 2.6-2.7x / 0.28x |
| Huge | 29.1 / 29.7 | 0.730 / 0.574 | 8.86 / 7.30 | 127 / 138 | 40-52x / 3.3-4.1x / 0.22x |
| Giant (8 samples) | 229 / 216 | 4.68 / 4.70 | 37.5 / 39.4 | 964 / 1012 | 46-49x / 5.5-6.1x / 0.22x |

The gpu-only lane leaves the result on the GPU, the gpu-cpu lane brings it back; Trueform's result is on the host, so gpu-cpu is the comparison for a host caller. At Small the cpu-only lane is ahead of the composite and the GPU lanes are behind.

**Setup time and the first call.** `gpu_setup_ms` (device, pipelines) is 7-17 ms in every run of these holds except the first launch of a freshly built binary: 355 ms at Giant x1 in `fa`, and 315-444 ms in the first run of each new binary in `s1`-`s4`, `rv1` and `rv2` (base and head alike). That is the driver's pipeline cache being filled once per binary, not a cost of the change. The first gpu-cpu call of a fresh process at Small x1 (6.11 ms base, 15.9 ms after in `fc`) is one launch per build and varies from 5.5 to 100 ms between launches of the same binary. Hold `rc3` launched each build eight times at Small x1 and four times at Medium x1, alternating which goes first: Small base 6.6, 6.8, 22.6, 24.1, 24.7, 37.4, 94.9, 101 ms (median 24.4), head 5.5, 15.4, 19.8, 20.1, 20.4, 20.7, 24.1, 91.7 ms (median 20.3); Medium base median 10.0 ms (8.7-13.3), head 9.4 ms (7.2-13.8). The first call is not slower after the change; the `fc` pair was two draws from that spread. Hold `rc1` (four launches each) agrees.

**Note for other feature owners: the GPU duty cycle (RTX 4090, Windows, this machine).** When a workload keeps the GPU busy less than about a quarter of the time, its GPU work slows down after one to two and a half seconds, in steps, and stays slow while the light load lasts. A standalone Huge diagnosis on the gpu-only lane goes from a fence wait of 0.93 ms to 3.2 ms with 5 ms of idle time per call and to 4.4 ms with 30 ms (hold `d1`); with 1-8 ms of idle per call the submit-to-completion time of a gpu-cpu diagnosis goes from 2.0 ms to 2.8-4.4 ms (hold `d2`). Host-only steps do not slow down this way (within 12 % in the idle-30 run). A second thread that keeps the GPU busy holds the fast state (bench knob `REPAIR_SCREEN_GPU_WARM`: 25-26 ms per Huge repair for 158 calls). This is consistent with the driver lowering the clocks under light load; the clocks were not read. What it means for measurements: a cell of 30 samples after 500 ms of warm-up mostly sees the fast state, a stream of a few hundred samples sees both, so short cells of light GPU work flatter the GPU against a sustained stream; quote which one a number is, and compare builds in the same kind of run. Keeping the GPU busy is not in the library: it trades power and other GPU users' time for latency, and could only be an explicit option.

### Checks (2026-11-15, `8b7e468b`)

- `gpu_mesh_repair` passes natively (9.7 s) and with `CRATER_GPU_LIMITS=webgpu-default` (9.4 s). Each run makes the three passes described under Exactness.
- `gpu_repair_diagnose` passes natively and with `CRATER_GPU_LIMITS=webgpu-default`: 3 passed, 1 ignored.
- `gpu_mesh_repair_dx12` passes under FXC: the 15 repair entry points, `remap_corners` and the new `unpack_triangles` (23 ms on its first compile).
- `mesh_repair`: 27 passed, 1 ignored (it compiles `repair.rs` as its own module, so it runs its unit tests too).
- `cargo test --release -p crater-mesh --lib`: 588 passed, 54 ignored. Run on `b72e3ec6`; `8b7e468b` after it changes only wasm32 code of `gpu_repair.rs`, which this build (no `gpu` feature) does not compile.
- Both wasm checks pass, with no warning in `repair.rs`, `repair/fill_index.rs`, `gpu_repair.rs` or `mesh.rs`: `cargo check -p crater-wasm --target wasm32-unknown-unknown` and `cargo check --release -p crater-mesh --features gpu --target wasm32-unknown-unknown`. Their first run failed: the overlapped submission needs `Send`, which the WebGPU handles are not. On wasm32 the submission and the host work now run one after the other, as before this wave (`8b7e468b`).
- ~~**Old against new on the CPU** (`digest.sh`, `digest-base.txt`, `digest-after.txt`): the base screen and the final screen print the same digest.~~ **Void.** That base binary was built in the base worktree but with this worktree's target directory, and its log shows only `Compiling crater-bench`: it linked the head library, so the run compared new with new. Redone below.
- **Old against new on the CPU, redone** (`digest2.sh`, `digest2/`): the base screen was built in a worktree of its own (detached at `06097e14`, only the screen patched with the digest workload) and a target directory of its own; `build-base-digest2.log` shows `Compiling boolcompute v0.1.0 (...\.local\w14r-repair-base\crates\crater)`. The head logs (`build-fin.log`, `build-rv1.log`) show `Compiling boolcompute` from this worktree. The three binaries differ (sha256 `4ba9876c…` base, `778fe7f8…` `8b7e468b`, `62bf7f0c…` review fixes). The base and both heads print the same digest of `repair_mesh` for 7 meshes (Small, Medium and Huge, each with and without vertex channels and triangle materials, and Giant) under 7 option sets: 42 repaired meshes and reports equal bit for bit, and 7 equal option errors (49 lines, both diffs empty). `repair_mesh_flat(..).into_result()` equals `repair_mesh` in each case.
- Free RAM stayed above 26 GiB at every hold (minimum 27,257 MB, 26.6 GiB, at the lock of `fb`).

### Checks (2026-11-16, `6ad9864d`, the cutoff)

- Built in this worktree's target directory; `build-rv2.log` shows `Compiling boolcompute` from this worktree (the one dirty file was this document). The tests, the gates and the screen `screen-rv2.exe` (sha256 `b37b10b1435722a005005d76c718071bf40be037dc6288f95a705b8f6b6ff79d`) come from that build (`build-chain-rv2.log`).
- `gpu_mesh_repair` passes natively (26.5 s) and with `CRATER_GPU_LIMITS=webgpu-default` (26.6 s), now with the doubled fixtures and the cutoff passes.
- `gpu_repair_diagnose` passes natively and with `webgpu-default`: 3 passed, 1 ignored. `gpu_mesh_repair_dx12` passes under FXC (14.6 s).
- `mesh_repair`: 28 passed, 1 ignored. `cargo test --release -p crater-mesh --lib`: 589 passed, 54 ignored.
- Both wasm checks pass, in a target directory of their own (`wasm-w14r-repair`), with no warning in the repair sources.
- Old against new on the CPU: `screen-base-digest2` against `screen-rv2` print the same 49 lines (`digest2/digest2.log`: "base-digest2 vs rv2: IDENTICAL").
- The screen compares each lane's last call with the CPU result and exits with an error on any difference. Every run of the review holds (`rv1`-`rv3`, `rc1`-`rc3`) exited 0, except three Huge runs with every triangle doubled in `rv1` (base, head lifted, head default), which reached their 25-s time budget and were stopped by `timeout` (exit 124); the cutoff table uses the calls they completed, and `rv2` repeated those cells with fewer samples, exit 0. The flat runs also print that the flat report expands to the `repair_mesh` report. Free RAM at the locks: minimum 23,972 MB (`rv2`, at release).

## 2026-11-16: full repair at Small and Medium, bucket diagnosis, CPU path for small GPU repairs (wave 15, branch `gpu-w15/full-repair`)

**Result (hold `w15f1`/`w15f2`, interleaved, base `0d9f0807` = `screen-rv2`, head `58b3ec38` = `screen-b5`; the mesh and the report are bit-identical to the CPU reference in every run):**

- **Lanes.** The gpu-cpu lane of the full repair computes on the CPU below 60,000 triangles: `GpuMeshRepair::repair` and `repair_flat` run the CPU pipeline (`repair_mesh` / `repair_mesh_flat`) for such meshes, and `gpu_cpu_path_repairs` in each JSON counts those calls (every call at Small and Medium, none at Huge and Giant). The Small and Medium gpu-cpu numbers below are therefore CPU numbers, and the base side of those cells is the base GPU pipeline. The full repair has no gpu-only lane, so no gpu-only number moves to the CPU; the threshold applies to `repair` and `repair_flat` only, and `diagnose` and `lean` keep their gpu-only and gpu-cpu lanes on the GPU.
- **Small:** the full repair is 4.7-7.2x faster on the gpu-cpu lane (x1 1.55-1.58 -> 0.22-0.33 ms, x10 20.8-21.5 -> 3.0-3.6 ms) and 7-11x on the cpu-only lane (2.66-2.77 -> 0.25-0.37 ms). Against the Trueform composite in the same hold (0.29-0.32 ms x1, 2.6-3.1 ms x10) it is level to ahead at x1 (0.9-1.4x) and level to behind at x10 (0.7-1.04x).
- **Medium:** 1.5-1.9x faster on the gpu-cpu lane (x1 3.9-4.0 -> 2.45-2.56 ms, x10 44-48 -> 25.6-27.3 ms) and 5.2-5.8x on the cpu-only lane (13.4-13.6 -> 2.37-2.58 ms; x10 4.4-6.3x). **The Trueform composite is still ahead at Medium**: 1.80-1.87 ms x1 and 18.2-18.5 ms x10, so we are at 0.70-0.76x (x1) and 0.66-0.72x (x10) of its speed, up from about 0.45x.
- **Huge and Giant** (above the new CPU-path threshold, so still the GPU pipeline): gpu-cpu 24.3-28.5 -> 21.1-24.4 ms at Huge x1 (1.0-1.35x across the four pairings), level at Huge x10 (249-250 against 251-264 ms) and Giant x1 (82.6-92.2 against 89.3-94.8 ms). The cpu-only lane is 3.1-5.2x faster at Huge (155-192 -> 37-50 ms), 3.8-4.3x at Huge x10 and 3.3-3.8x at Giant (920-988 -> 263-275 ms). The Trueform composite took 39.4 and 43.1 ms at Huge x1 in this hold, so the gpu-cpu lane is 1.6-2.0x ahead of it there.
- The machine was busy in every hold of this pass (30-s CPU mean 38-91 % at the gate, 67-70 % at the lock; four gate windows failed each time and the holds proceeded, as the rules allow). The pairs are interleaved, so both sides saw the same load, but the absolute numbers are higher than on a quiet machine (Trueform Medium x1 was 1.73 ms in `w15p6` at 27-31 % load and 2.72 ms in `w15p7` at 65-70 %).

Raw JSON, logs, hold scripts and the patch scripts are in `results/2026-11-16-windows-w15-full-repair/` (the second Medium pass: `w15p8`-`w15p11`, `w15f3`, `w15f4`).

### What the Trueform composite does, and what it does not do

The column is `trueform_repair_screen.exe ... repair` (`benchmarks/adapters/trueform-nonboolean/repair_screen.cpp`, Trueform 0.9.17, 16 TBB threads, mimalloc). One call is:

1. `tf::cleaned(mesh.polygons())`: an exact weld of equal positions (which closes the coincident seam), then removal of duplicate faces (either winding), of faces with fewer than three distinct vertices after the weld, and of unreferenced points (Trueform 0.9.17 `clean/polygons.hpp`; faces with three distinct but collinear corners are kept);
2. `tf::make_boundary_edges` on the cleaned mesh;
3. `tf::make_boundary_paths` over those edges.

It returns three counts (faces, boundary edges, paths: `[956, 36, 12]` at Small, `[30396, 36, 12]` at Medium). It does **not**:

- diagnose the mesh before or after (no degenerate, exact zero-area, non-manifold, orientation-conflict, disconnected-fan, duplicate-winding or self-intersection counts, no area, volume or bounds);
- certify the seam closure (our stitch is accepted only when a local topology certificate holds);
- fill holes (its output still has 36 boundary edges in 12 loops; ours fills them);
- build a report, provenance for every output vertex and triangle, or the self-intersection plan;
- keep vertex channels or triangle materials.

Our `repair_mesh_flat` does all of these, with two whole-mesh diagnoses (before and after) in every call. The comparison is therefore not like-for-like; `lean` is the like-for-like workload (see the review pass above: at Small the cpu-only `lean` lane is ahead of the composite, 1.21-1.27x).

### What changed (kept)

- **Bucket diagnosis** (`repair/by_buckets.rs`). The whole-mesh diagnosis of the sorted-events strategy (the CPU default) sorted every edge use twice and every triangle's position key once, each in a pass of its own. It now puts every corner in the bucket of its vertex (one counting and one placing pass) and works per vertex: the edge uses are taken at their lower vertex (the leaving use when `next >= v`, the entering one when `previous > v`, so each directed use exactly once), sorted in the bucket as `upper << 32 | triangle << 1 | reversed`, which gives the edge classes and the boundary uses already in canonical order; fans of up to 32 triangles are tested for connectivity with bit sets; duplicate facets are grouped in the bucket of their least position class (classes from an open-addressing table); the per-triangle terms (report degeneracy, volume term, area, exact zero-area) come from one pass and are summed in triangle order, as before. Bucket work, duplicates and per-triangle terms run side by side from 8192 triangles. It applies below 2^31 vertices and triangles; past that the sorted-events diagnosis runs (it is also the reference: `bucket_diagnosis_equals_the_sorted_events_diagnosis` compares every field, the boundary table and the uses on 60 random soups, a 70k-triangle soup, disc fans of 6-80 triangles, a fan of 9000, seams, doubled triangles, slivers, both self-intersection policies and a boundary-edge limit that trips).
- **Exact zero-area test after the relative one.** A triangle with three distinct indices that the report's relative-area test calls non-degenerate is never exactly collinear: the test's cross product of two edge vectors (each difference rounded once to f64, divided by an exact power of two) is at most about `1.8e-30 l^4` in squared length for collinear corners, far below its threshold `1e-12 l^4`. The exact test (`collinear3`) now runs only on triangles the relative test calls degenerate. `relative_area_test_never_passes_collinear_corners` checks this on collinear and one-ulp-off corners at scales from 2^-140 (subnormal) to 2^100, in all six orders, and on 50,000 random near-collinear triples.
- **Position sort of the degeneracy test by integer keys.** `triangle_is_degenerate_coordinates` sorted its three positions with a `total_cmp` closure; it now compares the integers that `f32::total_cmp` itself compares (same order; `sorted_by_total_order_equals_the_total_cmp_sort` checks 200,000 triples of zeros of both signs, subnormals, extremes, infinities and NaNs of both signs).
- **Serial below 8192 items** (from the saved WIP `31c57995`, now verified): the CPU repair's parallel helpers (sort, map, for-each, join, count) run on the calling thread below 8192 items. Entering the rayon pool from outside cost a whole-mesh diagnosis of 968 triangles four fifths of its time; this is most of the Small gain (`rv2` flat CPU 2.66-3.13 ms -> 0.25-0.28 ms, `w15p5`).
- **Derived diagnoses in the CPU path** (WIP, now verified): the CPU diagnoser answers the stitch's counts and boundary requests from `derive_counts_after_removal` and the new `derive_counts_after_stitch` when at most a quarter of the triangles would be recounted, as the GPU diagnoser does after a removal. `repair_mesh_reference` runs the literal pipeline (every diagnosis of the whole mesh); `repair_with_derived_diagnoses_equals_the_literal_pipeline` compares mesh and report (expanded and flat) on 77 meshes under four option sets. The GPU diagnoser derives the stitched candidate's diagnosis the same way (`derived_stitch_diagnosis_count`, verified in `gpu_mesh_repair` against the whole-mesh GPU diagnosis).
- **The CPU diagnoser overlaps** its diagnosis with the pipeline's host work (the working copy before, the provenance after) from 8192 triangles, as the GPU diagnoser does.
- **CPU path for small GPU repairs.** `GpuMeshRepair::repair` and `repair_flat` run meshes below 60,000 triangles on the CPU pipeline (`repair_mesh` / `repair_mesh_flat`: the same result, counted by `cpu_repair_count`). Measured on the gpu-cpu lane, GPU pipeline against CPU pipeline (ms, medians of the two rounds; `w15p6` with the previous build `b3` at 27-31 % load, `w15p7` with `b4` at 65-70 % load, GPU run before and after the CPU run):

| triangles | GPU pipeline | CPU pipeline | hold |
|---:|---:|---:|---|
| 968 (Small) | 0.674 / 0.668 | 0.249 / 0.252 | `w15p6` |
| 2,216 | 0.838 / 0.807 | 0.486 / 0.489 | `w15p6` |
| 3,976 | 0.866 / 0.878 | 0.841 / 0.826 | `w15p6` |
| 9,032 | 2.12 / 2.05 | 1.69 / 1.65 | `w15p6` |
| 16,136 | 2.61 / 2.58 | 2.21 / 2.23 | `w15p6` |
| 30,408 (Medium) | 2.97 / 3.02 | 3.06 / 2.98 | `w15p6` |
| 30,408 (Medium) | 3.82 / 3.59, 5.95 / 4.24 | 4.10 / 2.73 | `w15p7` |
| 42,632 | 4.48 / 4.49, 3.52 / 3.28 | 3.93 / 3.52 | `w15p7` |
| 56,904 | 6.54 / 6.82, 9.12 / 4.90 | 4.57 / 4.05 | `w15p7` |
| 65,032 | 4.30 / 4.28 | 5.29 / 5.90 | `w15p6` |
| 65,032 | 5.95 / 5.81, 5.75 / 6.18 | 5.07 / 5.23 | `w15p7` |
| 122,248 | 5.27 / 5.07 | 8.94 / 10.8 | `w15p6` |

  The CPU pipeline is ahead at 968, 2,216, 9,032, 16,136 and 56,904 triangles, level at 3,976 and at Medium (30,408: level in `w15p6`, mixed in `w15p7`), mixed at 42,632 (ahead of the first GPU run, behind the second: 3.93 / 3.52 against 3.52 / 3.28), level near 65k (ahead on the busier machine, behind on the quieter one with the older CPU build), and behind at 122k; the threshold is 60,000. So below the threshold the CPU path is ahead or level in these holds, not ahead at every size.

### CPU repair, flat, same hold (ms, medians; `REPAIR_SCREEN_PROFILE_FLAT`, alternating, second pass reversed)

| hold | size | `rv2` (base) | `b2laps` | `b3` | `b4` | Trueform |
|---|---|---:|---:|---:|---:|---:|
| `w15p5` | Small x1000 | 2.66 / 3.13 | 0.245 / 0.248 | 0.246 / 0.284 | | |
| `w15p5` | Medium x200 | 13.8 / 14.2 | 5.05 / 5.16 | 3.77 / 3.26 | | |
| `w15p7` | Small x1000 | | | 0.328 / 0.322 | 0.304 / 0.328 | 0.322 / 0.349 |
| `w15p7` | Medium x300 | | | 5.72 / 4.81 | 2.99 / 3.05 | 2.74 / 2.72 |

`b2laps` is the first bucket diagnosis (hash-map position classes, separate scalar pass), `b3` the second (corner-only buckets, open-addressing classes, fused terms), `b4` adds the side-by-side parts, the exact test after the relative one and the keyed sort; `b5` (final) removes the temporary knobs and the stitch-by-runs path. Traced Medium phases of `b4` (`w15p7`, 65-70 % load, ms): diagnose before 0.78, stitch 1.19 (derived removal counts 0.17, vertex remap 0.42, derived stitch counts 0.34, candidate counts 0.09), fill 0.32 (index 0.21), diagnose after with provenance 0.82. Per whole-mesh diagnosis at Medium, `b3` laps: buckets 0.14, edges 0.12, duplicates 0.27, fans 0.15, terms 0.18, sums 0.04 ms (0.93 ms in total); the bucket chain, the duplicates and the terms are what `b4` runs side by side.

### Rejected (measured in the same hold, removed)

- **Stitch by runs** (the coordinator-allowed isolated re-test of the wave-13 singleton-run copy in `remapped_by_parent`; calls alternate between the two paths in one process): `w15p5` Small 0.245 / 0.247, Medium 3.99 / 4.13, Huge 35.1 / 37.8 ms (15 samples); `w15p7` Medium 3.55 / 3.63, Huge 50.9 / 51.2 ms (20 samples). The direction is the same in every Medium and Huge cell, but the gain is 0.6-7 % and within the noise of these busy holds: not a clear win, so the path, its knob and its test are removed.
- **Side-by-side diagnosis parts below 8192 triangles** (knob `REPAIR_DIAG_JOIN_FROM=256`, `w15p7`): Small 0.381 / 0.466 ms against 0.275 / 0.329 ms without, 3,976 triangles 0.928 / 0.804 against 0.732 / 0.672 ms. The pool round trip costs more than it saves; the parts run side by side only from 8192 triangles.

### Not attempted, and what is open

- **Medium against Trueform.** At Medium the two whole-mesh diagnoses take about 0.6-0.8 ms each, and the stitch about 1.2 ms (the vertex remap and the two derived count updates). Next candidates: a parallel corner-bucket fill, fusing the edge and fan scans into one pass over the vertex pieces, a cheaper vertex remap for the many vertices that merge with no other one (without reviving the measured runs copy), and a diagnosis after the fill derived from the one before it (the fill only appends triangles), which would remove one whole-mesh diagnosis per repair.
- The 5x claim of the GPU lane against the CPU at Huge (wave 14) was against the CPU of that build. The CPU repair is now 3-5x faster at Huge, so the gpu-cpu lane is about 1.6-2.1x the cpu-only lane there in `w15f2`.

### Checks (2026-11-16, `58b3ec38`)

- Built in this worktree's target directory (`target-w15-full-repair`); `build-b5.log` shows `Compiling boolcompute` from `.local\w15-repair`. The tests, the gates and `screen-b5.exe` (sha256 `e857ffb0d80f0c996b90b4ff28d9a1310a11d60196e39cb8943d15429be13765`) come from the tree committed as `58b3ec38` (the gate build reports it clean).
- `gpu_mesh_repair` passes natively (39 s) and with `CRATER_GPU_LIMITS=webgpu-default` (36 s): every repair on the GPU pipeline, then with the derivation cutoff, with every hint and derived diagnosis verified against the whole-mesh GPU diagnosis, packed, on the CPU path, and at the default threshold, each equal to the CPU reference.
- `gpu_repair_diagnose` passes natively and with `webgpu-default`: 3 passed, 1 ignored. `gpu_mesh_repair_dx12` passes (11 s).
- `mesh_repair` (with the `gpu` feature): 32 passed, 1 ignored. `cargo test --release -p crater-mesh --lib`: 594 passed, 54 ignored. The repair unit tests (13, among them the bucket, sliver, derived-stitch and literal-pipeline tests) and the keyed-sort test pass in the chain logs of `b4` and `b5`.
- Both wasm checks pass in a target directory of their own (`wasm-w15-full-repair`), with no warning in the repair sources, `topology.rs` or `mesh.rs` (the warnings listed are in other modules, unchanged).
- Old against new on the CPU: `screen-base-digest2` (built at `06097e14` in its own worktree and target directory) and `screen-b5` print the same 49 lines (`digest2/digest2.log`: "base-digest2 vs b5: IDENTICAL"): 42 repaired meshes and reports, and 7 option errors, equal bit for bit, and the flat report expands to the `repair_mesh` report each time.
- Every screen run of this pass exited 0; each compares each lane's last call with the CPU result and fails on any difference. Free RAM at the locks and releases: minimum 17,948 MB (`w15f2`, at release).

### Second Medium pass (2026-11-16, `cd87fd78`)

**Kept: cheap triangle scans on the calling thread below 65,536 triangles.** `triangles_where` (the triangles around a vertex set, in the derived removal and stitch counts) and the stitch's triangle remap entered the rayon pool from 8,192 triangles. Both are a load or three per triangle; below 65,536 the pool round trip cost more than the scan. They now run on the calling thread there (`SCAN_SERIAL_BELOW`); the per-triangle work and its order are unchanged, so the result is too. Same hold, CPU flat repair, alternating and reversed (`w15p9`, 25 % load at the lock, medians in ms):

| size | `b7` (this change) | `b5` (`3cdbf239`) | `b7` at the old 8192 (knob) | `b7` at 32768 (knob) |
|---|---:|---:|---:|---:|
| Small x1000 | 0.204 / 0.199 | 0.199 / 0.205 | 0.199 / 0.200 | 0.200 / 0.200 |
| 24,576 (128x96) x500 | 1.63 / 1.66 | 1.83 / 1.89 | | |
| 30,720 (160x96) x500 | 1.88 / 1.96 | 2.02 / 2.03 | | |
| Medium x300 | 1.97 / 2.06 | 2.33 / 2.26 | 2.18 / 2.26 | 1.95 / 1.97 |
| 43,008 (192x112) x500 | 2.41 / 2.46 | 2.52 / 2.69 | | |
| Huge x30 | 30.8 / 27.4 | 25.5 / 25.7 | 25.9 / 25.3 | 29.4 / 25.8 |

Huge is above the threshold, so `b7` runs the same code as `b5` there; its spread (25.3-30.8 ms within one binary) is the noise of 30 calls in this hold. Traced Medium phases of `b7` (ms): diagnose before 0.49, stitch 0.73 (vertex remap 0.34, derived stitch counts 0.20, derived removal counts 0.09), fill 0.20, diagnose after with provenance 0.48.

**Final holds of `cd87fd78`** (`screen-b10`, sha256 `43b1fd06...f1f1f4`; base `0d9f0807` = `screen-rv2`; Trueform interleaved; x1 cells base, TF, head, TF, head, x10 cells reversed; medians of the two rounds, ms). `w15f3` ran at 15 % load at the lock, `w15f4` at 21 %: a quieter machine than `w15f1`/`w15f2` (67-70 %), so compare within a hold, not across holds.

| cell | gpu-cpu head | gpu-cpu base | cpu-only head | cpu-only base | Trueform | head vs Trueform (gpu-cpu) |
|---|---:|---:|---:|---:|---:|---:|
| Small x1 | 0.201 / 0.203, 0.207 / 0.208 | 1.20 / 1.21 | 0.206 / 0.208, 0.197 / 0.208 | 2.10 / 2.31 | 0.188 / 0.184 | 0.88-0.95x |
| Small x10 | 2.10 / 2.12 | 13.9 / 13.6, 14.1 / 14.0 | 2.15 / 2.04 | 20.2-21.2 | 1.90 / 1.76 | 0.82-0.93x |
| Medium x1 | 1.99 / 2.05, 1.64 / 1.56 | 2.67 / 2.77 | 1.54 / 1.99, 1.61 / 1.49 | 11.4 / 11.0 | 1.58 / 1.62 | 0.77-1.04x (cpu-only 0.79-1.09x) |
| Medium x10 | 16.3 / 19.5 | 35.4 / 30.5, 29.7 / 34.8 | 15.9 / 17.5 | 109-118 | 15.8 / 14.6 | 0.75-0.97x (cpu-only 0.83-0.99x) |
| Huge x1 | 13.6 / 14.9, 13.4 / 14.5 | 21.1 / 20.9, 22.4 / 20.4 | 26.6 / 25.1, 27.4 / 23.7 | 121-128 | 26.0 / 27.5 | 1.74-2.05x |
| Huge x10 | 169 / 178 | 202 / 218 | 276 / 257 | 1244-1254 | | |
| Giant x1 | 66.1 / 68.1 | 69.4 / 67.7 | 165 / 185 | 674-679 | | |

At Small and Medium the gpu-cpu lane is the CPU pipeline (above). Every run's mesh and report equal the CPU reference, and the flat report expands to the `repair_mesh` report in each.

**Where this leaves Small and Medium against Trueform.** Medium x1 is level (both sides of 1.0x in one hold); Small x1 and both x10 cells are still behind, by 5-12 % at Small x1 and up to 25 % at x10. The composite does less work than our full repair (see "What the Trueform composite does"); of our 0.2 ms at Small, the two whole-mesh diagnoses take about 0.14 ms.

**Rejected in this pass (same-hold A/B, removed):**

- **`b6`: parallel corner-bucket fill, edge and fan scans fused into one pass per vertex piece (pieces of 1024 vertices), parallel position and facet keys** (`w15p8`, 20 % load): Medium 2.66 / 2.71 ms against `b5` 2.16 / 2.43; with the serial bucket fill (knob) 2.61 / 2.67, so the fill is not the cause. With the keys and the cheap scans on the calling thread below 65,536 (knob) the same binary ran 2.27 / 2.37: that part became the kept change above. Small 0.193 / 0.194 against 0.200 / 0.199 (level). Not kept.
- **`b8`: per-vertex loop-position flags in the hole fill's local index** (one position lookup per vertex instead of up to three per triangle; `w15p10`): Medium 2.08 / 2.16 ms with the flags against 1.95 / 2.11 ms without (knob, same binary) and `b7` 1.96 / 2.08. No gain; removed.
- **`b8`: the scans inside a whole-mesh diagnosis on the calling thread below 32,768 or 65,536 triangles** (knob; the diagnosis parts still side by side): Medium 3.03-3.88 ms against 1.95-2.16 ms, 30,720 triangles 3.03-3.32 against 2.03-2.13. The diagnosis needs its inner parallelism from 8,192 triangles; unchanged.
- **`b9`: the derived counts take the triangles around a vertex set from the corner buckets of the diagnosis before** (kept below 65,536 triangles, translated past the removed duplicates, instead of a scan of every triangle; exact by construction and checked against the scan; `w15p11`, 10 % load): Medium 1.58 / 1.56 / 1.69 ms against `b8` 1.60 / 1.60 / 1.93, but 30,720 triangles 1.68 / 1.77 / 1.88 against 1.55 / 1.65 / 1.79 and 24,576 mixed. The traced removal and stitch-count phases shrink by about 0.03-0.04 ms each, below the noise of the cells. Not a clear win; not kept.

**Checks (`cd87fd78`):**

- `screen-b10` built from the clean tree at `cd87fd78` in this worktree's target directory. The repair unit tests (13) and the keyed-sort test pass (`w15-chain-b10.log`); `mesh_repair`: 32 passed, 1 ignored.
- Gates on `cd87fd78` (the gate build reports the tree clean): `cargo test --release -p crater-mesh --lib` 594 passed, 54 ignored; `mesh_repair` with the `gpu` feature 32 passed, 1 ignored; `gpu_mesh_repair` natively (38 s) and with `CRATER_GPU_LIMITS=webgpu-default` (37 s); `gpu_repair_diagnose` natively and with `webgpu-default` (3 passed, 1 ignored); `gpu_mesh_repair_dx12` (13 s); both wasm32 checks, with no warning in the repair sources (`hold-w15g1b.log`, `w15-gates-b10g.log`).
- Old against new on the CPU: `screen-base-digest2` and `screen-b10` print the same 49 lines (`digest2/digest2.log`: "base-digest2 vs b10: IDENTICAL").
- Every screen run of this pass exited 0. Free RAM at the locks and releases of this pass: minimum 27,237 MB (`w15g1b`, at release).

## 2026-11-17: full repair, the diagnosis after the hole fill derived from the one before it (wave 15, third pass, branch `gpu-w15/repair-r3`)

**Result (holds `f1`/`f2`, interleaved, base `4fb63b93` = `screen-base`, head `eccb6523` = `screen-h3`; the mesh and the report are bit-identical to the CPU reference in every run):**

- **Lanes.** As in the passes above, the gpu-cpu lane of the full repair computes on the CPU below 60,000 triangles (`GpuMeshRepair::repair` / `repair_flat` run `repair_mesh` / `repair_mesh_flat` there). The Small and Medium gpu-cpu numbers below are CPU numbers on both sides. The change is in the CPU diagnoser; the GPU diagnoser ignores the new hint, so the gpu-cpu lane at Huge and Giant (the GPU pipeline) runs the same code as the base.
- **Small: now ahead of the Trueform composite at x1 and x10.** x1 gpu-cpu 0.152-0.234 ms against the composite's 0.245 and 0.331 ms in the same hold (1.05-2.2x); x10 1.52 / 1.75 ms against 2.42 / 2.86 ms (1.4-1.9x). The base took 0.208-0.253 ms (x1) and 2.08-2.87 ms (x10). How firm this is (review): the ranges pair every head median with every composite median of the hold. At x1 three of the four head medians (0.151-0.155 ms) are 1.6-2.2x ahead, but the fourth (0.234 ms) is level with the nearer composite run (0.245 ms, 1.05x), and the composite itself moved 35 % between its two runs (0.245 to 0.331 ms) at 49-62 % load; so x1 "ahead" is likely but its low end is within this hold's noise and wants a quiet-machine hold. x10 is ahead in every pairing (1.38x at worst), from one head run (two rounds).
- **Medium: level at x1, still behind at x10.** x1 gpu-cpu 1.95-2.23 ms against the composite's 1.90 and 2.12 ms (0.85-1.09x; cpu-only 1.89-2.31 ms, 0.82-1.12x); the base took 2.41 / 2.57 ms. x10 gpu-cpu 22.7 / 23.7 ms (cpu-only 18.6 / 22.6) against the composite's 16.2 / 20.4 ms (0.69-0.90x; cpu-only 0.72-1.10x); the base took 25.5-29.6 ms.
- **Huge and Giant, cpu-only lane: 1.1-1.8x faster** (it derives the diagnosis after the fill too): Huge x1 19.6-23.8 ms against 27.0-35.3 ms, Huge x10 215 / 233 against 265 / 294 ms, Giant x1 135 / 137 against 201 / 204 ms. At Huge x1 the cpu-only lane is now ahead of the composite (26.3 / 27.4 ms; 1.1-1.4x). The gpu-cpu lane is unchanged there (Huge x1 15.3-17.0 against 15.7-17.5 ms, 1.55-1.8x ahead of the composite; Giant 72.3 / 73.8 against 69.5 / 78.6 ms).
- **The machine was busy in both holds**: 30-s CPU mean 51-72 % in every gate window (all four failed each time, and the holds proceeded as the rules allow), 49-56 % at the lock and 41-56 % at the release. Both sides of each pair saw the same load; the absolute numbers are higher than on a quiet machine (the composite's Small x1 was 0.184-0.188 ms in `w15f3` at 15 % load and 0.245-0.331 ms here), so compare within a hold.

Raw JSON, logs, hold scripts and the bench patch are in `results/2026-11-17-windows-w15-repair-r3/`.

### What changed (kept)

The full repair runs two whole-mesh diagnoses in every call: one of the source before the duplicate removal, one of the output after the hole fill. The fill appends certified caps to a mesh that is otherwise unchanged, so the second one is now derived from what the pipeline already knows, field by field, instead of being recomputed over the whole mesh:

- **A basis of per-triangle terms** (`DiagnosisBasis` in `repair.rs`). The bucket diagnosis already computes, for every triangle, the report's degeneracy, the volume term, the area and the exact zero-area flag, and folds them in triangle order from zero (`TriangleSums`). It now keeps those terms (`diagnose_by_buckets_with_terms`, 24 bytes per triangle). The basis carries them through the duplicate removal (the removed triangles are skipped; the others are renumbered strictly monotonically, which keeps each triangle's least-index rotation and so its volume term) and through the stitch (the triangles at merged vertices are listed for recomputation; every other triangle and vertex keeps its position bit for bit, and a vertex that merges with no other keeps its bits through `average_position`, pinned by `average_position_of_one_member_keeps_its_bits`). The duplicate-facet list and the unreferenced-vertex count travel with it (filtered and renumbered through the removal; unchanged through the stitch, whose position keys are unchanged).
- **The fill's index states what the caps did** (`FillIndex::append_facts`): the edge totals after the caps (boundary, orientation conflict, non-manifold) and the fans before and after at the cap vertices, which it evaluated with the rules of the whole-mesh diagnosis to certify each cap, the edges the caps use and the cap uses left alone on their edge. The pipeline passes this with the new `RepairDiagnoser::fill_hint` (after `append_hint`).
- **`derive_diagnosis_after_fill`** assembles the diagnosis of the output (`by_buckets::assemble`, the same assembly as the whole diagnosis): counts and bounds from the mesh; the per-triangle sums by the same fold over the same terms in the same order (the basis for the old triangles, recomputed terms for the merged ones and the caps), so the sums are equal bit for bit with nothing subtracted or reassociated; the edge classes and fans from the fill's facts; the boundary uses (old uses on edges no cap touches, plus the lone cap uses, in the whole diagnosis's order by edge) and the loops traced from them as in the whole diagnosis; the duplicate list of the input (a certified cap matches no earlier triangle and no other cap); the unreferenced count of the input (after checking that every cap corner is an end of an old boundary use); the self-intersections by the same call. Its doc comment gives the argument for each field.
- **It declines and recomputes** whenever a statement does not fit: a vertex or triangle count that differs, a duplicate count that does not match the basis, facts for a different number of caps, a cap corner without an old boundary use, a boundary count that disagrees with the uses or passes the boundary-edge limit (the whole diagnosis reports that error), or an exact zero-area count that disagrees with the certificate counts. When the stitch is rejected, the diagnoser falls back to the basis of the diagnosis before it (`earlier`).
- **The full recompute stays as the cross-check and the oracle.** In debug builds (and in the tests' verifying diagnoser) every derived diagnosis is compared with the whole-mesh diagnosis of the same mesh (`Debug` text, `PartialEq`, loops and uses), and every basis with the terms, duplicates and unreferenced count of a whole diagnosis. `repair_mesh_reference` still runs the literal pipeline.

### Exactness

- `diagnosis_after_the_fill_derived_equals_the_whole_mesh_diagnosis`: 1032 repairs (86 meshes: the seamed bipyramid at 3-39 sides and at 9000, 40 random defective soups and a large one that takes the parallel paths, six two-disc meshes, a signed-zero, doubled-seam and unreferenced-vertex variant) under six option sets (duplicates removed and preserved, stitch within distance, self-intersections diagnosed, a boundary-edge limit of 3, fill disabled), expanded and flat, each with the verifying diagnoser, compared with `repair_mesh_reference` as `Debug` text: equal in every case. 518 of them derived the diagnosis after the fill (219 filled a hole), with no decline of a fill statement; the others ended before a fill statement (an option error, a limit, or nothing to fill).
- `diagnosis_after_the_fill_declines_unfit_statements` derives the diagnosis of an unchanged mesh and of a capped one (equal to the whole diagnosis), and checks that missing facts, facts for the wrong number of caps, a cap on a vertex without a boundary edge, exact zero-area and duplicate counts that do not add up, and a boundary-edge limit below the count are each declined.
- The CPU digest (`repair-gpu-screen small 1 1 digest`, now with Small and Medium inputs doubled at 10 % and 100 % of their triangles) prints the same lines for base and head at `RAYON_NUM_THREADS` 1, 2, 7 and 32 (see the checks).

### Phases (traced, hold `p1`, CPU flat repair, medians, ms; `screen-h2`, the same non-test code as `h3`)

| phase | Medium base | Medium head | Small base | Small head |
|---|---:|---:|---:|---:|
| diagnose before | 0.64 | 0.69 | 0.11 | 0.07 |
| stitch (removal counts, vertex remap, stitch counts, candidate counts) | 0.82 | 0.88 | 0.08 | 0.05 |
| fill (index) | 0.26 (0.18) | 0.28 (0.18) | 0.04 (0.01) | 0.02 (0.01) |
| provenance | 0.385 | 0.10 | 0.00 | 0.00 |
| diagnose after, with provenance | 0.66 | 0.18 | 0.11 | 0.01 |
| total | 2.44 | 2.13 | 0.34 | 0.15 |

Same hold, CPU flat repair back to back (`REPAIR_SCREEN_PROFILE_FLAT`, base / head / head / base, 58-60 % load): Medium x300 2.55 / 2.30 / 1.92 / 2.38 ms; Small x1000 0.234 / 0.212 / 0.152 / 0.227 ms; the composite 1.97 ms (Medium x1) and 0.235 ms (Small x1).

### Final holds (ms, medians of the two rounds; x1 cells base, TF, head, TF, head; x10 cells reversed; Huge and Giant alternating)

| cell | gpu-cpu head | gpu-cpu base | cpu-only head | cpu-only base | Trueform | head vs Trueform (gpu-cpu) |
|---|---:|---:|---:|---:|---:|---:|
| Small x1 | 0.152 / 0.152, 0.234 / 0.155 | 0.253 / 0.208 | 0.153 / 0.218, 0.241 / 0.219 | 0.213 / 0.211 | 0.245 / 0.331 | 1.05-2.2x (cpu-only 1.02-2.2x) |
| Small x10 | 1.52 / 1.75 | 2.87 / 2.32, 2.08 / 2.31 | 1.67 / 1.53 | 2.50 / 2.86, 2.12 / 2.43 | 2.42 / 2.86 | 1.38-1.88x |
| Medium x1 | 2.00 / 1.95, 2.23 / 2.00 | 2.41 / 2.57 | 1.93 / 1.89, 2.31 / 1.94 | 2.49 / 2.37 | 1.90 / 2.12 | 0.85-1.09x (cpu-only 0.82-1.12x) |
| Medium x10 | 23.7 / 22.7 | 25.5 / 29.6, 27.3 / 25.9 | 18.6 / 22.6 | 25.9 / 26.9, 24.2 / 25.3 | 16.2 / 20.4 | 0.69-0.90x (cpu-only 0.72-1.10x) |
| Huge x1 | 15.3 / 15.6, 16.1 / 17.0 | 17.5 / 16.1, 15.7 / 16.1 | 23.8 / 19.6, 20.0 / 20.3 | 27.0 / 31.1, 35.3 / 31.8 | 27.4 / 26.3 | 1.55-1.79x (cpu-only 1.10-1.40x) |
| Huge x10 | 161 / 172 | 175 / 192 | 215 / 233 | 294 / 265 | | |
| Giant x1 | 73.8 / 72.3 | 78.6 / 69.5 | 137 / 135 | 204 / 201 | | |

The gpu-cpu rows at Huge and Giant run the same code on both sides (above the CPU-path threshold, GPU diagnoser); their differences are the noise of this hold.

### Not attempted, and what is open

- **Medium x10, and Medium x1 on a busy machine.** At Medium the diagnosis before (0.69 ms), the stitch (0.88 ms: vertex remap 0.37, derived stitch counts and basis 0.23, removal counts 0.11, candidate counts 0.09) and the fill (0.28 ms, index 0.18) are what is left; the diagnosis after is down to its serial fold and the trace. The measured-and-rejected candidates of the earlier passes (parallel bucket fill, fused edge and fan scans, parallel keys, per-vertex loop flags in the fill index, serial scans inside the diagnosis, derived counts from the corner buckets, parallel and run-copy vertex remaps) were not retried. Open: the first diagnosis itself (the composite does no diagnosis at all; see "What the Trueform composite does") and the stitch's remap of the vertex channels.
- The basis keeps 24 bytes per triangle for up to three meshes at once (the last whole diagnosis, the one before it and the derived basis share or hold one vector each): about 60 MB per vector at Giant. Free RAM at the locks and releases of this pass: minimum 20,313 MB (`g1`, at the lock).

### Checks (`eccb6523`)

- Built in this worktree's own target directory (`target-w15-repair-r3`); the base in its own worktree (`.local/w15-repair-r3-base`, detached at `4fb63b93`) and target directory (`target-w15-repair-r3-base`), with the same bench patch (pool size from `RAYON_NUM_THREADS`, the doubled digest inputs; `scripts/patch_bench.py`). `screen-h3.exe` (sha256 `9073c3ac...721ba4`) is from the tree committed as `eccb6523`; `screen-base.exe` sha256 `91a7bbcf...679c23`.
- The repair unit tests (16, among them the two new fill-derivation tests and the bit test of the one-member average) and the keyed-sort test pass (`chain-h3.log`); `mesh_repair`: 35 passed, 1 ignored.
- Gates on `eccb6523` (the gate build reports the tree clean, `gates-g.log`): `cargo test --release -p crater-mesh --lib` 597 passed, 54 ignored; `mesh_repair` with the `gpu` feature 35 passed, 1 ignored; `gpu_mesh_repair` natively (43 s) and with `CRATER_GPU_LIMITS=webgpu-default` (44 s); `gpu_repair_diagnose` natively and with `webgpu-default` (3 passed, 1 ignored); `gpu_mesh_repair_dx12` (13 s) (`hold-g1.log`); both wasm32 checks (`cargo check --release --target wasm32-unknown-unknown -p crater-mesh --features gpu`, and `-p crater-wasm`) in a target directory of their own (`wasm-w15-repair-r3`), with no warning in the repair sources (the warnings listed are in other modules, unchanged).
- Old against new on the CPU: `screen-base` and `screen-h3` print the same 77 lines at `RAYON_NUM_THREADS` 1, 2, 7 and 32 (`digest/digest.log`: "IDENTICAL" four times; the base's own output is also identical across the four pool sizes): 66 repaired meshes and reports and 11 option errors (the digest's tiny-holes set), among them the 28 lines of the four doubled inputs, equal bit for bit.
- Every screen run of this pass exited 0; each compares each lane's last call with the CPU result and fails on any difference, and the flat report expands to the `repair_mesh` report in each.

### Review (2026-11-17, before the merge to dev)

Independent review of `c6e70efa` (code `eccb6523`), and of it merged with origin/dev `ff7e9cfa` (merge `e5eec251`, clean; dev has not touched `repair.rs`, `repair/`, `mesh.rs` or `topology.rs` since `4fb63b93`).

- **Equivalence argument, field by field: holds.** Counts and bounds read from the output; the sums are the same `TriangleSums::add` fold over the same terms in triangle order (a term depends only on the three positions and the index pattern and order; the duplicate removal and the stitch renumber monotonically, so untouched triangles keep their least-index rotation; touched triangles are recomputed); edge classes from the fill index, whose classification matches `scan_edges` (count 1 / 2 with nonzero balance / 3+); boundary uses are unique per edge, so the sort by edge is the whole diagnosis's order; duplicates unchanged (a certified cap's class is new); unreferenced unchanged (cap corners are loop vertices). The stitch's `unreferenced_merged` subtractions cannot underflow (every pushed vertex is in `M`, every pushed new vertex is a merged group). Each cap is on one loop and a loop vertex is regular (one use in, one out), so no vertex is touched by two caps and the summed `fans_before` can never exceed the count before the fill. The boundary-edge limit agrees at equality (both sides use `>`); a trace error falls back to the whole diagnosis, which reports it.
- **Release equals debug.** `verify` is the only use of `debug_assertions`, and the cross-check only reads; the probes below ran release builds against the literal pipeline. (A debug build pays a whole diagnosis per derived diagnosis and basis, by design.)
- **Adversarial probe** (`results/2026-11-17-windows-w15-repair-r3/review/probe_gen.rs`: 56 inputs, among them many small holes, holes sharing vertices, checkerboards, duplicate triangles next to holes, non-manifold fins, a dangling triangle at a hole vertex, index-degenerate and collinear zero-area triangles, slivers across a seam that become index-degenerate in the stitch, a seam a hair off for the within-distance stitch, open wheels, ten copies, random defects, and 59,998 / 60,002 triangles; 20 option sets each, among them the boundary-edge limit at, below and above the input and output counts, the new-triangle and triangle limits exact and one below, 3- and 4-edge hole limits, rejected unfillable holes):
  - in-crate, with the verifying diagnoser, release: 2,200 repairs (expanded and flat) equal to `repair_mesh_reference`, 756 derived after the fill (each checked against the whole diagnosis, every basis checked), 0 declined, 0 verifier panics. The inputs that derived nothing changed nothing (the cached repeat answers them).
  - public API, `repair_mesh`, `repair_mesh_flat` and `repair_mesh_reference` hashed (mesh bits, channels, materials, report): 1,100 lines, identical for base `4fb63b93`, head, dev `ff7e9cfa` and the merge, at `RAYON_NUM_THREADS` 1, 2, 7 and 32 (digest `28038f8d5a5c6973`), and every line equal to the reference.
  - GPU lane (`GpuMeshRepair::repair` / `repair_flat` on the merge): equal to `repair_mesh` at 59,998 triangles (CPU pipeline) and 60,002 (GPU pipeline), four option sets.
- **Gates on the merge `e5eec251`**: lib 625 passed, 57 ignored; `mesh_repair` (gpu feature) 35 passed, 1 ignored; `gpu_mesh_repair` native and `webgpu-default` (1 passed each); `gpu_repair_diagnose` native and `webgpu-default` (3 passed, 1 ignored each); `gpu_mesh_repair_dx12` (1 passed); both wasm32 checks clean, no warning in the repair sources.
- **Doc corrections made here**: the Huge/Giant cpu-only range is 1.1-1.8x, not 1.3-1.8x (Huge x1 27.0 / 23.8 ms and Huge x10 265 / 233 ms are 1.13-1.14x); the gate windows of the final holds reached 72 % (f1 window 1), not 62 %; the Small x1 claim now says that its low end is within the hold's noise. Everything else in the tables matches the raw JSON.
- **Notes, not blockers.** Memory: the terms (24 B per triangle, infallible allocation as before) are now kept for the rest of the repair instead of being dropped after the fold; with `earlier` and a derived basis that still points at an older vector, up to three vectors (about 64 MB each at Giant), plus the `earlier` mesh, stay resident. On wasm32 (4 GB address space) that is the main cost to watch for very large inputs. The `Debug` text of a `Mesh` includes its lazy caches (`bounds`), which can differ between the derived and the literal pipeline on inputs the repair does not change; a `Debug`-text oracle should compare the mesh data and the report instead (the review probe does).

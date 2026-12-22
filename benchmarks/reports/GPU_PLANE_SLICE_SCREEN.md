# GPU plane slicing vs CPU, Trueform and MeshLib (2026-11-07)

> **Scope correction (2026-11-14).** The historical `gpu-only` lane measures
> conservative active-list and optional integer topology preparation. It does
> **not** produce a complete exact, drawable contour: f64 positions, validated
> topology and polylines require host download/finalization. Comparisons of this
> partial-work lane with MeshLib's completed slice API do not establish a full
> slice speed lead. `gpu-cpu` is the completed Crater `SliceResult` operation;
> MeshLib returns lighter owned edge-point loops. Earlier resident timings also
> staged full records and sometimes decoded them within the clock. Wave 13
> separates header completion, record transfer and completed output explicitly.

## Wave 16: cold slices scan for the active triangles first (2026-11-17)

Branch `gpu-w16/cpu-distance-icp-slice` (base origin/dev 8e6a1a27). The
cold call `slice_plane` (no preparation) was the lane MESHLIB_3_2_COMPARISON
lists as cpu-only (Crater 0.37x of MeshLib at Medium, 0.04x at Giant):
MeshLib's figure there is `extractXYPlaneSections` with its AABB tree built
before the clock. The prepared lanes (`PreparedPlaneSlicer`, GPU) are
unchanged code.

### What changed

- **Cold `slice_plane` scans first.** Every call classifies the vertices
  (the same `f64` signed distance and tolerance) and collects, in triangle
  order, the triangles that are not strictly on one side; only those go
  through `slice_plane_active_into`, the emit of `PreparedPlaneSlicer`
  (certain crossings numbered on the host, anything else through the
  general classification), with the strictly-one-sided triangles counted,
  which is exactly what the full extraction does with them. From 32,768
  triangles the classification and the scan run on the pool threads in
  16,384-element tasks; below that serially. A non-finite distance falls
  back to the full extraction, which reports the error as before.
- Nothing changed in the prepared slicer or the GPU lanes; their rows below
  are re-measured in the same holds.
- **Measured and dropped:** running the parallel scan from 8,192 triangles
  (Medium) was slower than the serial scan (0.33 against 0.15 ms).

### Exactness

`SliceResult` hashes (`w16-cpu-dev slice`) match across 1, 2, 7 and 32
pool threads in the retained wave 16 probe. It recorded Small `6d6a925010d0ed36`, Medium
`53bcb90019738075`, Huge `a7b6c418ff5494b3`, Giant `87d7e594bd691885`. The
slice test targets (`mesh_slice`, `prepared_slice`, `slice_golden`,
`multilevel_contours`, the lib tests) pass with every mesh now going
through the scan.

A wave 17 replay matched the baseline’s complete Small and Medium slice result hashes at 1, 2, 7 and 32 threads. Paired wave 17 hashes (`results/2026-11-17-windows-w17-exact-distance/icp-slice-hashes.json`)

### Lanes against MeshLib 3.2.0.29 (`slice-gpu-screen`, plane z = 0.125)

Every cell ran MeshLib 3.2.0.29 (`extractXYPlaneSections`, AABB tree built
before its timed loop), the new build (cpu-only = cold `slice_plane`,
cpu-prepared, gpu-cpu, gpu-only), the base build (cold and prepared CPU
lanes) and MeshLib again, inside one lock hold. Crater lanes run twice in
reversed order; "median" is the mean of the round medians, MeshLib the mean
of its two runs. 16 pool threads. The host was busy (10-s CPU load before
the holds 91-92%). gpu-only is active-triangle and topology preparation,
not a complete slice (see the scope note above); gpu-cpu and the CPU lanes
return the complete exact `SliceResult`. "vs MeshLib" above 1x means Crater
is faster.

| Case | MeshLib median | cold `slice_plane` before -> after | vs MeshLib before -> after | cpu-prepared vs MeshLib | gpu-cpu vs MeshLib | gpu-only (preparation) vs MeshLib |
|---|---|---|---|---|---|---|
| Small x1 | 0.0135 ms | 0.0181 -> 0.0154 ms | 0.75x -> **0.88x** | 0.90x | 0.11x | 0.13x |
| Medium x1 | 0.0618 ms | 0.195 -> 0.120 ms | 0.32x -> **0.51x** | 0.73x | 0.36x | 0.51x |
| Huge x1 | 0.196 ms | 3.427 -> 0.772 ms | 0.06x -> **0.25x** | 0.73x | 0.80x | 1.11x |
| Giant x1 | 0.528 ms | 16.1 -> 2.922 ms | 0.03x -> **0.18x** | 0.86x | 1.57x | 2.36x |
| Small x10 | 0.141 ms | 0.182 -> 0.154 ms | 0.77x -> **0.91x** | 0.88x | 0.15x | 0.31x |
| Medium x10 | 0.655 ms | 2.383 -> 1.365 ms | 0.27x -> **0.48x** | 0.75x | 0.56x | 1.43x |
| Huge x10 | 3.964 ms | 34.2 -> 8.010 ms | 0.12x -> **0.49x** | 1.41x | 2.15x | 3.85x |
| Giant x10 | 17.9 ms | 183.1 -> 28.9 ms | 0.10x -> **0.62x** | 2.51x | 4.07x | 10.14x |

- **Cold slice:** 1.2x (Small) to 6.3x (Giant x10) faster than the base
  build: Medium 0.195 -> 0.120 ms, Huge 3.43 -> 0.77 ms, Giant 16.1 -> 2.92
  ms. Against MeshLib with its prebuilt tree the cold call stays behind
  (0.18-0.91x): it reads every vertex and triangle, which a prebuilt tree
  does not.
- **Repeated slices of a prepared mesh** (the site's comparison): gpu-cpu is
  ahead of MeshLib at Giant x1 (1.57x), Huge x10 (2.15x) and Giant x10
  (4.07x); cpu-prepared at Huge x10 (1.41x) and Giant x10 (2.51x). At Huge
  and Giant x1 in these busy holds cpu-prepared was 0.73x and 0.86x and
  gpu-cpu 0.80x at Huge x1 (wave 15 measured the prepared CPU lane at 1.24x
  at Giant x1 on a quieter host; its code is unchanged). Manifold `Slice`
  (collider built before the clock) remains the fastest at Small and Medium
  (0.0056 and 0.0368 ms, COMPETITOR_COVERAGE_W15_PROCESSING.md).

Full table (milliseconds):

| Case | Engine | one-hit | median | p95 | p99 | n per round x rounds | MeshLib / this |
|---|---|---|---|---|---|---|---|
| Small x1 | MeshLib 3.2.0.29 | 0.962 | 0.0135 | 0.0181 | 0.0353 | 600 x 2 | - |
| Small x1 | Crater cpu-only, new | 0.0193 | 0.0154 | 0.0161 | 0.0209 | 600 x 2 | 0.88x |
| Small x1 | Crater cpu-only, base 8e6a1a27 | 0.0293 | 0.0181 | 0.0248 | 0.0556 | 600 x 2 | 0.75x |
| Small x1 | Crater cpu-prepared, new | 0.222 | 0.0151 | 0.0171 | 0.0194 | 600 x 2 | 0.90x |
| Small x1 | Crater cpu-prepared, base 8e6a1a27 | 0.176 | 0.0125 | 0.0133 | 0.0171 | 600 x 2 | 1.08x |
| Small x1 | Crater gpu-cpu, new | 0.559 | 0.124 | 0.165 | 0.303 | 600 x 2 | 0.11x |
| Small x1 | Crater gpu-only, new | 0.123 | 0.107 | 0.136 | 0.159 | 600 x 2 | 0.13x |
| Medium x1 | MeshLib 3.2.0.29 | 0.309 | 0.0618 | 0.104 | 0.659 | 600 x 2 | - |
| Medium x1 | Crater cpu-only, new | 0.173 | 0.120 | 0.138 | 0.169 | 600 x 2 | 0.51x |
| Medium x1 | Crater cpu-only, base 8e6a1a27 | 0.175 | 0.195 | 0.257 | 0.329 | 600 x 2 | 0.32x |
| Medium x1 | Crater cpu-prepared, new | 0.345 | 0.0842 | 0.0930 | 0.125 | 600 x 2 | 0.73x |
| Medium x1 | Crater cpu-prepared, base 8e6a1a27 | 0.280 | 0.0838 | 0.0956 | 0.111 | 600 x 2 | 0.74x |
| Medium x1 | Crater gpu-cpu, new | 0.687 | 0.172 | 0.247 | 0.352 | 600 x 2 | 0.36x |
| Medium x1 | Crater gpu-only, new | 0.122 | 0.121 | 0.180 | 0.343 | 600 x 2 | 0.51x |
| Huge x1 | MeshLib 3.2.0.29 | 1.135 | 0.196 | 0.307 | 0.509 | 600 x 2 | - |
| Huge x1 | Crater cpu-only, new | 1.152 | 0.772 | 1.255 | 1.678 | 600 x 2 | 0.25x |
| Huge x1 | Crater cpu-only, base 8e6a1a27 | 3.188 | 3.427 | 3.951 | - | 300 x 2 | 0.06x |
| Huge x1 | Crater cpu-prepared, new | 0.710 | 0.268 | 0.397 | 0.587 | 600 x 2 | 0.73x |
| Huge x1 | Crater cpu-prepared, base 8e6a1a27 | 1.020 | 0.248 | 0.332 | - | 300 x 2 | 0.79x |
| Huge x1 | Crater gpu-cpu, new | 0.861 | 0.244 | 0.341 | 0.564 | 600 x 2 | 0.80x |
| Huge x1 | Crater gpu-only, new | 0.219 | 0.178 | 0.246 | 0.342 | 600 x 2 | 1.11x |
| Giant x1 | MeshLib 3.2.0.29 | 1.838 | 0.528 | 0.885 | 1.633 | 600 x 2 | - |
| Giant x1 | Crater cpu-only, new | 2.894 | 2.922 | 4.857 | 8.766 | 600 x 2 | 0.18x |
| Giant x1 | Crater cpu-only, base 8e6a1a27 | 16.1 | 16.1 | 17.6 | - | 200 x 2 | 0.03x |
| Giant x1 | Crater cpu-prepared, new | 1.592 | 0.612 | 1.174 | 3.188 | 600 x 2 | 0.86x |
| Giant x1 | Crater cpu-prepared, base 8e6a1a27 | 1.667 | 0.562 | 0.765 | - | 200 x 2 | 0.94x |
| Giant x1 | Crater gpu-cpu, new | 1.484 | 0.336 | 0.461 | 0.806 | 600 x 2 | 1.57x |
| Giant x1 | Crater gpu-only, new | 0.432 | 0.224 | 0.297 | 0.412 | 600 x 2 | 2.36x |
| Small x10 | MeshLib 3.2.0.29 | 0.290 | 0.141 | 0.177 | 0.227 | 600 x 2 | - |
| Small x10 | Crater cpu-only, new | 0.301 | 0.154 | 0.163 | 0.189 | 600 x 2 | 0.91x |
| Small x10 | Crater cpu-only, base 8e6a1a27 | 0.307 | 0.182 | 0.234 | 0.339 | 600 x 2 | 0.77x |
| Small x10 | Crater cpu-prepared, new | 0.378 | 0.159 | 0.173 | 0.301 | 600 x 2 | 0.88x |
| Small x10 | Crater cpu-prepared, base 8e6a1a27 | 0.495 | 0.155 | 0.207 | 0.325 | 600 x 2 | 0.91x |
| Small x10 | Crater gpu-cpu, new | 1.954 | 0.918 | 1.283 | 1.523 | 600 x 2 | 0.15x |
| Small x10 | Crater gpu-only, new | 0.649 | 0.451 | 0.645 | 1.116 | 600 x 2 | 0.31x |
| Medium x10 | MeshLib 3.2.0.29 | 1.657 | 0.655 | 0.921 | 1.492 | 600 x 2 | - |
| Medium x10 | Crater cpu-only, new | 1.550 | 1.365 | 1.729 | 1.898 | 600 x 2 | 0.48x |
| Medium x10 | Crater cpu-only, base 8e6a1a27 | 3.122 | 2.383 | 2.841 | 3.026 | 600 x 2 | 0.27x |
| Medium x10 | Crater cpu-prepared, new | 2.019 | 0.878 | 1.401 | 1.810 | 600 x 2 | 0.75x |
| Medium x10 | Crater cpu-prepared, base 8e6a1a27 | 1.649 | 0.870 | 1.263 | 1.650 | 600 x 2 | 0.75x |
| Medium x10 | Crater gpu-cpu, new | 3.106 | 1.171 | 1.609 | 2.062 | 600 x 2 | 0.56x |
| Medium x10 | Crater gpu-only, new | 0.705 | 0.458 | 0.785 | 1.752 | 600 x 2 | 1.43x |
| Huge x10 | MeshLib 3.2.0.29 | 6.866 | 3.964 | 6.237 | 7.841 | 300 x 2 | - |
| Huge x10 | Crater cpu-only, new | 9.306 | 8.010 | 26.0 | - | 300 x 2 | 0.49x |
| Huge x10 | Crater cpu-only, base 8e6a1a27 | 39.4 | 34.2 | 36.9 | - | 100 x 2 | 0.12x |
| Huge x10 | Crater cpu-prepared, new | 5.721 | 2.812 | 3.809 | - | 300 x 2 | 1.41x |
| Huge x10 | Crater cpu-prepared, base 8e6a1a27 | 6.392 | 2.805 | 4.184 | - | 100 x 2 | 1.41x |
| Huge x10 | Crater gpu-cpu, new | 9.722 | 1.845 | 2.864 | - | 300 x 2 | 2.15x |
| Huge x10 | Crater gpu-only, new | 1.081 | 1.030 | 1.098 | - | 300 x 2 | 3.85x |
| Giant x10 | MeshLib 3.2.0.29 | 20.5 | 17.9 | 30.0 | 65.8 | 99 x 2 | - |
| Giant x10 | Crater cpu-only, new | 27.3 | 28.9 | 70.3 | - | 99 x 2 | 0.62x |
| Giant x10 | Crater cpu-only, base 8e6a1a27 | 186.7 | 183.1 | 248.1 | - | 30 x 2 | 0.10x |
| Giant x10 | Crater cpu-prepared, new | 11.2 | 7.126 | 24.4 | - | 99 x 2 | 2.51x |
| Giant x10 | Crater cpu-prepared, base 8e6a1a27 | 11.2 | 7.575 | 9.853 | - | 30 x 2 | 2.36x |
| Giant x10 | Crater gpu-cpu, new | 5.062 | 4.400 | 12.3 | - | 99 x 2 | 4.07x |
| Giant x10 | Crater gpu-only, new | 1.895 | 1.766 | 4.834 | - | 99 x 2 | 10.14x |

Raw JSON, hold logs and scripts:
results/2026-11-17-windows-w16-cpu-distance-icp-slice (`results/2026-11-17-windows-w16-cpu-distance-icp-slice/README.md`).

### Not done / next steps

- The prepared CPU slicer (unchanged) measured 0.73-0.90x of MeshLib at x1
  in these busy holds; wave 15 had it ahead at Giant x1 on a quieter host.
  Re-measure quietly before changing it.
- A cold call cannot match a prebuilt tree; it already beats the base 1.2-6.3x.

## Wave 15, continued: prepared CPU slicer, host numbering, shared emit helper (2026-11-16)

Branch `gpu-w15/plane-slice`, commit 8f3e29db on top of 36c63622 (the
section below). MeshLib is **3.2.0.29** in every table, re-run in the same
lock holds; the only competitor in these holds. Same fixture (deformed
spheres, plane z = 0.125, `slice-gpu-screen`). No shader changed. Raw data:
results/2026-11-16-windows-w15-plane-slice (`results/2026-11-16-windows-w15-plane-slice/README.md`),
section "Continuation".

The 30-second CPU load before the holds was 30-73%. As before, every
comparison is interleaved inside one hold with the order reversed for the
second pass; "median" is the mean of the lane-round medians (range in
brackets), p95 and p99 the means of the lane-rounds' values, 600 samples
per lane-round (Giant x10: 500).

### What changed

1. **`PreparedPlaneSlicer` (public, CPU lane).** It is built once per mesh
   and reused for any number of planes. The build is outside the clock, as
   MeshLib's AABB tree is (its runner calls `get_aabb_tree()` before the
   timed loop). In the matrix processes the build took 11.4-12.9 ms at
   Huge and 46.9-71.1 ms at Giant (`cpu_prepare_ms`); see "Condition: a
   prepared mesh" below the final matrix for the cold one-shot.
   - **Layout.** Triangles are put in Morton order in leaves of 8 under an
     implicit binary hierarchy of f32 boxes. Each leaf keeps its distinct
     vertices (at most 24) and its triangles' corners as indices into them.
   - **Box test.** A slice tests boxes against the plane with a certified
     margin (relative 2^-48 of the magnitude of the terms, plus 1e-300). A
     box is skipped only when every point in it is certainly on one side.
   - **Classification.** In a straddling leaf, each distinct vertex is
     classified once, exactly like `slice_plane` (f64 distance against the
     tolerance), as two bit masks. Its triangles read their signs from the
     masks.
   - **Parallel work.** Large slices split the tree into about 128 subtrees,
     classified on the helper threads.
   - **Output.** If every active triangle is a certain crossing (no vertex
     within the tolerance, three distinct vertices), the crossings are
     numbered on the host exactly as the GPU topology does. They are then
     emitted through the same `slice_plane_from_topology_into` as the
     GPU → CPU lane. Anything else goes through `slice_plane_active_subset`.
   - **Exactness.** The result equals `slice_plane` bit for bit.
2. **Source vectors allocated alongside.** A new result needs one
   `source_triangles` vector per segment (5,909 allocations at Giant). They
   are now allocated on the helper threads while the subtrees are classified,
   sized by the previous slice. This was the largest single gain of the CPU
   lane.
3. **Host numbering for the GPU lane's small active sets.** When the GPU
   lane classifies the active list on the CPU, it uses the same
   certain-crossing emit (`slice_plane_active_into`).
4. **One emit helper for both lanes** (`slice/emit_helper.rs`).
   - **How it works.** Up to three threads are armed before the GPU wait
     (or before a prepared slice). They spin for 4 ms and then park. The
     calling thread hands them chunks while it does its own work.
   - **GPU → CPU emit.** From 2,048 points, the f64 positions of a topology
     emit are filled in chunks on the helpers while the calling thread
     writes the segments and links the polylines.
   - **Not used inside rayon for the emit.** The position chunks are not
     handed to the helper where the emit already runs on a rayon thread
     (group finishes). The prepared slicer's subtree classification uses
     the helpers from any calling thread; a second concurrent caller does
     its chunks alone.
   - **Switch.** `set_emit_helper(false)` and `SLICE_EMIT_HELPER=0` turn it
     off.

The `SliceResult` contract and every existing entry point are unchanged.

### Screens (Giant and Huge x1)

Holds h7 to h10, one candidate each. `new2` is commit d64d3710, the state
before this continuation.

| Hold, arm | Giant x1 median (range) / p95 (ms) | Huge x1 median (range) / p95 (ms) |
|---|---:|---:|
| h7 GPU → CPU, new2 | 0.3579 (0.3493-0.3746) / 0.4216 | 0.2384 (0.2325-0.2437) / 0.2973 |
| h7 GPU → CPU, emit helper (cand4) | 0.3542 (0.3377-0.3701) / 0.4566 | 0.2324 (0.2126-0.2458) / 0.2740 |
| h7 GPU → CPU, cand4 with `SLICE_EMIT_HELPER=0` | 0.3641 (0.3495-0.3914) / 0.4566 | 0.2402 (0.2333-0.2504) / 0.3035 |
| h7 GPU → CPU reused output, new2 / cand4 | 0.3489 / 0.3358 | 0.2366 / 0.2369 |
| h7 MeshLib | 0.4507 (0.4294-0.4720) / 0.5503 | 0.1958 (0.1887-0.2029) / 0.2530 |
| h8 CPU prepared, serial classification (cand5), new result | 0.8398 (0.6319-1.0564) / 1.5291 | 0.2725 (0.2221-0.3509) / 0.4137 |
| h8 CPU prepared (cand5), reused output | 0.4875 (0.4626-0.5251) / 0.7656 | 0.2666 (0.2409-0.2898) / 0.4453 |
| h8 MeshLib | 0.4455 (0.4256-0.4654) / 0.6835 | 0.1785 (0.1690-0.1880) / 0.2599 |
| h9 CPU prepared, parallel subtrees (cand6), new result | 0.5731 (0.4749-0.6635) / 0.8389 | 0.2352 (0.1927-0.3217) / 0.3240 |
| h9 same, serial | 0.6292 (0.5702-0.7086) / 1.0014 | 0.2453 (0.2376-0.2521) / 0.3358 |
| h9 same, reused output | 0.3227 (0.2937-0.3497) / 0.4098 | 0.1706 (0.1365-0.1925) / 0.2164 |
| h9 GPU → CPU (cand6) | 0.3197 (0.2916-0.3417) / 0.4176 | 0.2118 (0.1936-0.2426) / 0.2511 |
| h9 GPU → CPU with host numbering instead of the GPU topology | 0.4899 (0.4411-0.5869) / 0.6614 | 0.2544 (0.2337-0.2792) / 0.3202 |
| h9 MeshLib | 0.4701 (0.4527-0.4876) / 0.6587 | 0.1845 (0.1634-0.2057) / 0.3060 |
| h10 CPU prepared, leaf vertices and source vectors on the helpers (cand7), new result | 0.4104 (0.3715-0.4510) / 0.6219 | 0.1656 (0.1277-0.1971) / 0.2465 |
| h10 same, serial | 0.5654 (0.5494-0.5974) / 0.8324 | 0.2429 (0.2199-0.2937) / 0.3724 |
| h10 same, reused output | 0.3239 (0.3037-0.3332) / 0.4173 | 0.1432 (0.1313-0.1571) / 0.1906 |
| h10 GPU → CPU (cand7) | 0.3047 (0.2945-0.3164) / 0.3689 | 0.2181 (0.2017-0.2287) / 0.2719 |
| h10 GPU → CPU reused output (cand7) | 0.3058 (0.2906-0.3210) / 0.3753 | 0.2214 (0.2088-0.2406) / 0.2918 |
| h10 MeshLib | 0.4482 (0.4324-0.4640) / 0.5461 | 0.1900 (0.1767-0.2034) / 0.2790 |

Kept: all of the above except host numbering for the GPU lane (see below).
The emit helper alone is worth 1-4% in the GPU → CPU lane (h7, inside the
noise at Huge). It stays on because it costs nothing while parked, and the
CPU lane needs it. Each arm keeps up to three threads spinning for 4 ms, so
it does take CPU time from other work during a burst of slices.

### Rejected or not kept

- **Host numbering instead of the GPU topology passes** (`SLICE_HOST_TOPOLOGY=1`,
  h9). It reads back only the active list and numbers it on the host:
  Giant 0.490 against 0.320 ms, Huge 0.254 against 0.212 ms. The GPU
  topology stays; host numbering is used only where the CPU already
  classifies (small active sets, the CPU lane).
- **A serial prepared slice.** Giant 0.565 against 0.410 ms with the
  helpers in h10, 0.629 against 0.573 ms in h9. The helpers wake from 256
  straddling leaves of the previous slice.
- **Copying a target dir to save a rebuild.** It did not avoid a full
  rebuild. Every candidate was built in its own dir.

### Final matrix (commit 8f3e29db, `final7.exe` from its own target dir)

Holds m11 (Small and Medium, x1 and x10), m12 (Huge), m13 (Giant x1) and
m15 (Giant x10). Hold m14 also ran Giant x10, but one process of `final7` was disturbed from outside: its gpu-only lane, which does no host emit, had a first call of 139 ms and a p95 of 10.6 ms. Its GPU rows are replaced by the re-run m15, where `final7` and `new2` are level (2.939 against 2.938 ms). The Giant x10 CPU rows come from m14, where MeshLib had 11.85 ms (8.34-15.37). Per cell, interleaved and reversed:
MeshLib 3.2.0.29, `new2.exe` (d64d3710), `final7.exe`. Each Crater arm has
two processes, each running both lane orders: four lane-rounds per row.
MeshLib has two runs.

| Case | Lane / output | Hold | First call (ms) | Median (range) (ms) | p95 (ms) | p99 or max (ms) | n | Rounds |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Small x1 | MeshLib 3.2.0.29, EdgePoint loops | m11 | 0.0386 | 0.0152 (0.0146-0.0158) | 0.0213 | 0.0277 | 600 | 2 |
| Small x1 | GPU resident preparation, new2 | m11 | 0.2974 | 0.1052 (0.1029-0.1088) | 0.1265 | 0.1618 | 600 | 4 |
| Small x1 | GPU resident preparation, 8f3e29db | m11 | 0.3388 | 0.1057 (0.0969-0.1144) | 0.1337 | 0.1682 | 600 | 4 |
| Small x1 | GPU → CPU call, new2 | m11 | 0.1566 | 0.1161 (0.1085-0.1279) | 0.1393 | 0.1748 | 600 | 4 |
| Small x1 | GPU → CPU call, 8f3e29db | m11 | 0.1700 | 0.1152 (0.1097-0.1207) | 0.1433 | 0.1591 | 600 | 4 |
| Small x1 | GPU → CPU call, reused output | m11 | 0.5708 | 0.1194 (0.1093-0.1358) | 0.1534 | 0.2052 | 600 | 4 |
| Small x1 | CPU prepared slicer, new result | m11 | 0.1470 | 0.0092 (0.0092-0.0092) | 0.0103 | 0.0123 | 600 | 4 |
| Small x1 | CPU prepared slicer, reused output | m11 | 0.1307 | 0.0082 (0.0073-0.0107) | 0.0100 | 0.0126 | 600 | 4 |
| Small x10 | MeshLib 3.2.0.29, EdgePoint loops | m11 | 0.3064 | 0.1559 (0.1538-0.1580) | 0.3115 | 0.7314 | 600 | 2 |
| Small x10 | GPU resident preparation, new2 | m11 | 1.7503 | 0.4243 (0.4207-0.4294) | 0.6254 | 1.0085 | 600 | 4 |
| Small x10 | GPU resident preparation, 8f3e29db | m11 | 1.2041 | 0.4334 (0.4156-0.4616) | 0.7143 | 1.6087 | 600 | 4 |
| Small x10 | GPU → CPU call, new2 | m11 | 1.3633 | 0.7114 (0.6481-0.7660) | 1.0560 | 1.7852 | 600 | 4 |
| Small x10 | GPU → CPU call, 8f3e29db | m11 | 1.2210 | 0.6816 (0.6309-0.7197) | 1.1054 | 1.9637 | 600 | 4 |
| Small x10 | GPU → CPU call, reused output | m11 | 2.6832 | 0.6820 (0.6663-0.6957) | 1.0356 | 1.5852 | 600 | 4 |
| Small x10 | CPU prepared slicer, new result | m11 | 0.4867 | 0.0950 (0.0942-0.0960) | 0.1208 | 0.1360 | 600 | 4 |
| Small x10 | CPU prepared slicer, reused output | m11 | 0.4332 | 0.0740 (0.0737-0.0741) | 0.1008 | 0.1125 | 600 | 4 |
| Medium x1 | MeshLib 3.2.0.29, EdgePoint loops | m11 | 0.2208 | 0.0516 (0.0467-0.0565) | 0.1311 | 0.3219 | 600 | 2 |
| Medium x1 | GPU resident preparation, new2 | m11 | 0.4416 | 0.1104 (0.0999-0.1232) | 0.1424 | 0.1679 | 600 | 4 |
| Medium x1 | GPU resident preparation, 8f3e29db | m11 | 0.6270 | 0.1062 (0.0945-0.1181) | 0.1383 | 0.1760 | 600 | 4 |
| Medium x1 | GPU → CPU call, new2 | m11 | 0.2568 | 0.1850 (0.1720-0.2043) | 0.2359 | 0.3268 | 600 | 4 |
| Medium x1 | GPU → CPU call, 8f3e29db | m11 | 0.2025 | 0.1504 (0.1399-0.1694) | 0.2014 | 0.2673 | 600 | 4 |
| Medium x1 | GPU → CPU call, reused output | m11 | 0.5909 | 0.1484 (0.1365-0.1568) | 0.1930 | 0.2560 | 600 | 4 |
| Medium x1 | CPU prepared slicer, new result | m11 | 0.2730 | 0.0512 (0.0509-0.0515) | 0.0711 | 0.0828 | 600 | 4 |
| Medium x1 | CPU prepared slicer, reused output | m11 | 0.2141 | 0.0418 (0.0416-0.0421) | 0.0566 | 0.0653 | 600 | 4 |
| Medium x10 | MeshLib 3.2.0.29, EdgePoint loops | m11 | 2.1863 | 0.5996 (0.5990-0.6001) | 0.8846 | 1.6131 | 600 | 2 |
| Medium x10 | GPU resident preparation, new2 | m11 | 1.5903 | 0.4519 (0.4230-0.4737) | 0.7272 | 1.2392 | 600 | 4 |
| Medium x10 | GPU resident preparation, 8f3e29db | m11 | 1.9091 | 0.4484 (0.4284-0.4619) | 0.6917 | 1.1439 | 600 | 4 |
| Medium x10 | GPU → CPU call, new2 | m11 | 1.3416 | 1.0876 (0.9862-1.1920) | 1.6407 | 2.7548 | 600 | 4 |
| Medium x10 | GPU → CPU call, 8f3e29db | m11 | 1.3711 | 1.0282 (0.9351-1.1611) | 1.5400 | 2.2799 | 600 | 4 |
| Medium x10 | GPU → CPU call, reused output | m11 | 2.2883 | 1.0750 (1.0160-1.1642) | 1.5466 | 2.0917 | 600 | 4 |
| Medium x10 | CPU prepared slicer, new result | m11 | 2.0420 | 0.6061 (0.5440-0.6821) | 0.9304 | 1.3127 | 600 | 4 |
| Medium x10 | CPU prepared slicer, reused output | m11 | 2.0703 | 0.4641 (0.4420-0.5029) | 0.7393 | 1.0768 | 600 | 4 |
| Huge x1 | MeshLib 3.2.0.29, EdgePoint loops | m12 | 1.2997 | 0.1801 (0.1785-0.1817) | 0.2543 | 0.3852 | 600 | 2 |
| Huge x1 | GPU resident preparation, new2 | m12 | 0.7390 | 0.1603 (0.1491-0.1702) | 0.1947 | 0.2265 | 600 | 4 |
| Huge x1 | GPU resident preparation, 8f3e29db | m12 | 0.5726 | 0.1670 (0.1584-0.1836) | 0.2001 | 0.2359 | 600 | 4 |
| Huge x1 | GPU → CPU call, new2 | m12 | 0.3724 | 0.2420 (0.2323-0.2576) | 0.3135 | 0.5174 | 600 | 4 |
| Huge x1 | GPU → CPU call, 8f3e29db | m12 | 0.3590 | 0.2149 (0.2103-0.2183) | 0.2547 | 0.3543 | 600 | 4 |
| Huge x1 | GPU → CPU call, reused output | m12 | 0.7799 | 0.2172 (0.2008-0.2317) | 0.2644 | 0.3292 | 600 | 4 |
| Huge x1 | CPU prepared slicer, new result | m12 | 0.6667 | 0.2289 (0.1972-0.2953) | 0.3430 | 0.9200 | 600 | 4 |
| Huge x1 | CPU prepared slicer, reused output | m12 | 0.9230 | 0.1536 (0.1420-0.1660) | 0.2102 | 0.2978 | 600 | 4 |
| Huge x10 | MeshLib 3.2.0.29, EdgePoint loops | m12 | 7.9360 | 4.0032 (2.8861-5.1204) | 5.4212 | 6.6369 | 600 | 2 |
| Huge x10 | GPU resident preparation, new2 | m12 | 2.8722 | 1.0050 (0.9962-1.0188) | 1.0522 | 1.9409 | 600 | 4 |
| Huge x10 | GPU resident preparation, 8f3e29db | m12 | 2.3721 | 1.0061 (1.0006-1.0101) | 1.0651 | 1.6392 | 600 | 4 |
| Huge x10 | GPU → CPU call, new2 | m12 | 2.4911 | 1.8756 (1.7759-2.0029) | 2.3444 | 5.3362 | 600 | 4 |
| Huge x10 | GPU → CPU call, 8f3e29db | m12 | 2.5411 | 1.8450 (1.7748-1.9061) | 2.5134 | 13.0149 | 600 | 4 |
| Huge x10 | GPU → CPU call, reused output | m12 | 3.7444 | 1.6564 (1.6262-1.6789) | 2.1945 | 9.2697 | 600 | 4 |
| Huge x10 | CPU prepared slicer, new result | m12 | 5.6758 | 2.3623 (2.1553-2.5443) | 3.3249 | 6.5441 | 600 | 4 |
| Huge x10 | CPU prepared slicer, reused output | m12 | 4.9272 | 1.8351 (1.6344-2.0993) | 2.5259 | 2.8979 | 600 | 4 |
| Giant x1 | MeshLib 3.2.0.29, EdgePoint loops | m13 | 1.7839 | 0.4587 (0.4544-0.4629) | 0.5696 | 0.6968 | 600 | 2 |
| Giant x1 | GPU resident preparation, new2 | m13 | 0.7041 | 0.2131 (0.2056-0.2279) | 0.2506 | 0.3118 | 600 | 4 |
| Giant x1 | GPU resident preparation, 8f3e29db | m13 | 0.6235 | 0.2017 (0.1985-0.2075) | 0.2379 | 0.2957 | 600 | 4 |
| Giant x1 | GPU → CPU call, new2 | m13 | 0.4290 | 0.3927 (0.3589-0.4196) | 0.5978 | 0.9315 | 600 | 4 |
| Giant x1 | GPU → CPU call, 8f3e29db | m13 | 0.4624 | 0.3289 (0.3143-0.3522) | 0.4499 | 0.5952 | 600 | 4 |
| Giant x1 | GPU → CPU call, reused output | m13 | 0.8901 | 0.3092 (0.2938-0.3232) | 0.3798 | 0.4966 | 600 | 4 |
| Giant x1 | CPU prepared slicer, new result | m13 | 1.4497 | 0.3730 (0.3571-0.3888) | 0.4967 | 0.6222 | 600 | 4 |
| Giant x1 | CPU prepared slicer, reused output | m13 | 2.0074 | 0.3374 (0.2907-0.4174) | 0.4387 | 0.6342 | 600 | 4 |
| Giant x10 | MeshLib 3.2.0.29, EdgePoint loops | m15 | 16.7788 | 13.9848 (13.9143-14.0552) | 16.4235 | 18.3611 | 500 | 2 |
| Giant x10 | GPU resident preparation, new2 | m15 | 2.6718 | 1.6997 (1.6924-1.7048) | 1.7490 | 1.9978 | 500 | 4 |
| Giant x10 | GPU resident preparation, 8f3e29db | m15 | 2.7091 | 1.7011 (1.6898-1.7114) | 1.7530 | 1.9833 | 500 | 4 |
| Giant x10 | GPU → CPU call, new2 | m15 | 3.6912 | 2.9379 (2.8834-3.0459) | 3.2331 | 3.4841 | 500 | 4 |
| Giant x10 | GPU → CPU call, 8f3e29db | m15 | 3.6247 | 2.9389 (2.8603-2.9969) | 3.3006 | 3.6284 | 500 | 4 |
| Giant x10 | GPU → CPU call, reused output | m15 | 4.6837 | 2.7459 (2.7064-2.7652) | 2.9578 | 3.4015 | 500 | 4 |
| Giant x10 | CPU prepared slicer, new result | m14 | 9.3821 | 5.7020 (5.3183-6.1969) | 7.7178 | 15.5054 | 500 | 4 |
| Giant x10 | CPU prepared slicer, reused output | m14 | 9.1962 | 4.2184 (3.9286-4.5672) | 5.6643 | 14.2051 | 500 | 4 |

**Condition: a prepared mesh.** Every ratio below is for repeated slices of
a mesh prepared before the clock: the CPU rows on a `PreparedPlaneSlicer`
built outside the clock, the GPU rows on a resident asset, MeshLib on an
AABB tree built before its timed loop. "First call" is the first slice
after that preparation. None of it is a cold one-shot. From the same raw
files, build plus first slice of the CPU prepared lane (new result, mean
of the two processes):

| Case | Crater build (ms) | Crater first slice (ms) | Crater cold total (ms) | MeshLib first call, tree already built (ms) |
|---|---:|---:|---:|---:|
| Small x1 | 0.48 | 0.137 | 0.62 | 0.039-0.040 |
| Medium x1 | 3.40 (1.51 and 5.30) | 0.249 | 3.65 | 0.119-0.221 |
| Huge x1 | 11.83 | 0.746 | 12.57 | 0.732-1.300 |
| Giant x1 | 49.72 | 1.350 | 51.07 | 1.784-3.011 |

MeshLib's tree build is not timed in these holds, so there is no
like-for-like cold MeshLib number here. With nothing prepared (processing
coverage holds, not these): MeshLib `scan` one-hit Huge 1.21 ms and Giant
5.24 ms, Crater `slice_plane` one-hit Huge 2.09 ms and Giant 10.3 ms. Cold,
MeshLib is ahead at Huge and Giant; the prepared slicer recovers its build
against `slice_plane` from about the 6th slice at Huge and the 5th at Giant.
Site copy must say that these leads hold on a prepared mesh.

Best Crater lane against MeshLib 3.2.0.29 on a prepared mesh (median ratio,
MeshLib / Crater; above 1 means Crater is faster):

| Case | MeshLib median / p95 (ms) | Fastest Crater lane, new result | median / p95 (ms) | ratio median / p95 | Fastest with reused output | median / p95 (ms) | ratio median / p95 |
|---|---:|---|---:|---:|---|---:|---:|
| Small x1 | 0.0152 / 0.0213 | CPU prepared | 0.0092 / 0.0103 | 1.65x / 2.07x | CPU prepared | 0.0082 / 0.0100 | 1.85x / 2.12x |
| Small x10 | 0.1559 / 0.3115 | CPU prepared | 0.0950 / 0.1208 | 1.64x / 2.58x | CPU prepared | 0.0740 / 0.1008 | 2.11x / 3.09x |
| Medium x1 | 0.0516 / 0.1311 | CPU prepared | 0.0512 / 0.0711 | 1.01x / 1.84x | CPU prepared | 0.0418 / 0.0566 | 1.23x / 2.32x |
| Medium x10 | 0.5996 / 0.8846 | CPU prepared | 0.6061 / 0.9304 | 0.99x / 0.95x | CPU prepared | 0.4641 / 0.7393 | 1.29x / 1.20x |
| Huge x1 | 0.1801 / 0.2543 | GPU → CPU | 0.2149 / 0.2547 | 0.84x / 1.00x | CPU prepared | 0.1536 / 0.2102 | 1.17x / 1.21x |
| Huge x10 | 4.0032 / 5.4212 | GPU → CPU | 1.8450 / 2.5134 | 2.17x / 2.16x | GPU → CPU | 1.6564 / 2.1945 | 2.42x / 2.47x |
| Giant x1 | 0.4587 / 0.5696 | GPU → CPU | 0.3289 / 0.4499 | 1.39x / 1.27x | GPU → CPU | 0.3092 / 0.3798 | 1.48x / 1.50x |
| Giant x10 | 13.9848 / 16.4235 | GPU → CPU | 2.9389 / 3.3006 | 4.76x / 4.98x | GPU → CPU | 2.7459 / 2.9578 | 5.09x / 5.55x |

- **Giant x1, GPU → CPU:** 1.39x ahead of MeshLib on the median and 1.27x
  on p95 with a new result. With a reused output it is 1.48x and 1.50x.
  Against `new2` it is 16% faster (0.329 against 0.393 ms).
- **CPU lane (prepared slicer):**
  - Ahead of MeshLib at Small (1.65x), Huge x10 (1.69x), Giant x1 (1.23x,
    p95 1.15x) and Giant x10 (5.70 against 11.85 ms in m14, where
    MeshLib's two runs were 8.34 and 15.37 ms).
  - Not ahead at Medium with a new result: level at Medium x1 (1.01x on the
    median), and behind by a hair at Medium x10 (0.99x on the median, 0.95x
    on p95). With a reused output it is ahead there (1.23x and 1.29x).
  - Behind at Huge x1 with a new result (0.229 against 0.180 ms). A reused
    output there is ahead at 0.154 ms.
  - **Not the fastest library at Small and Medium.** Manifold
    (`Manifold::Slice`, its collider built outside the clock; processing
    coverage holds, not these) has 0.0056 ms at Small x1 and 0.0368 ms at
    Medium x1, ahead of the prepared slicer's 0.0092 and 0.0512 ms (0.0082
    and 0.0418 ms with a reused output). At Huge x1 Manifold had 0.2143 ms
    there.
  - Against `slice_plane` per call (the CPU lane of the section below,
    other holds), it is about 2.5x faster at Medium x1 (0.051 against
    0.130 ms), 10x at Huge x1 (0.229 against 2.19 ms) and 33x at Giant x1
    (0.373 against 12.3 ms).
  - It is the fastest Crater lane at Small and Medium. GPU → CPU is fastest
    at Huge x10 and Giant, as the lane rules expect.
- **Huge x1 with a new result** is still behind MeshLib in every lane
  (GPU → CPU 0.215, CPU 0.229, MeshLib 0.180 ms).

### Exactness and gates (commit 8f3e29db, target dirs of its own)

- **Exactness run** (`SLICE_VERIFY_ALL=1`, every measured result compared
  with `slice_plane`; fixed plane and a sweep over 0.125, 0.3, 0.5, 0.7,
  -0.9, 0.999 and 0.0):
  - all four emit modes, Small to Giant, x1 and x10;
  - 173,152 GPU → CPU results and 172,800 prepared CPU results (sums of
    `verified_results` in `gates/g3-verify/`), all equal;
  - one digest per fixed-plane case across all lanes.
- **`prepared_slice`** (new): axis, through-vertex and oblique planes, both
  tolerances, reused output, a 512x512 sphere in parallel and serially,
  degenerate and non-manifold meshes, errors. 4 passed.
- **`gpu_slice` + `gpu_slice_w13_exact_probe`**, with every download test
  run under forced GPU topology, the default, and forced host numbering:
  - native: 14 + 2 passed;
  - `CRATER_GPU_LIMITS=webgpu-default`: 14 + 2 passed.
- **CPU slice integrations** `mesh_slice`, `slice_golden` and
  `multilevel_contours`: all passed.
- **`cargo test --release -p crater-mesh --lib`:** 586 passed, 54 ignored
  (includes the helper's unit test).
- **wasm32:** `crater-wasm` check and `boolcompute --features gpu`
  release check pass. The helper is not compiled on wasm32; the CPU lane
  runs serially there.
- **dx12:** no shader changed, so the dx12 test was not run.

### Still open

- **Huge x1 with a new result** (0.18 ms for MeshLib). The CPU lane's new
  result still pays for its point and segment storage on the calling
  thread; a reused output is already ahead.
- **Medium x10, CPU lane:** level with MeshLib on the median, behind on
  p95. Ten small slices each wake and hand off work below the helper
  threshold.
- **Trueform and Manifold** were not in these holds. The processing
  coverage run (59fb6f9f on dev) has the cross-library slice numbers;
  across holds, Manifold is faster than every Crater lane at Small and
  Medium, the prepared slicer included.
- **Cold one-shot.** Without preparation MeshLib is ahead at Huge and Giant
  (see "Condition: a prepared mesh").

## Wave 15: the host side of GPU → CPU, a pipelined stream, exact axis-aligned planes (2026-11-16)

Branch `gpu-w15/plane-slice`, base `origin/dev` 06097e14, implementation
b32b7ffa and d64d3710. Same fixture as before (deformed spheres, plane z = 0.125,
`slice-gpu-screen`). MeshLib is **3.2.0.29** in every table of this section
(`extractXYPlaneSections`, prepared AABB tree, owned EdgePoint loops: a
lighter output than the full `SliceResult`), re-run in the same lock holds.
No shader changed. Raw data, binaries' hashes and scripts:
results/2026-11-16-windows-w15-plane-slice (`results/2026-11-16-windows-w15-plane-slice/README.md`).

About ten agents shared the host: the 30-second CPU load before the holds was
23-85%, so absolute times are not quiet-host numbers. Every comparison below
is interleaved inside one hold, with the order reversed for the second pass;
"median" is the mean of the lane-round medians (range in brackets), p95 and
p99 the mean of the lane-rounds' p95 and p99, 600 samples per lane-round
unless noted.

### Trace of one GPU → CPU call (origin/dev plus temporary timers)

Hold 1, 600 calls per lane-round, four lane-rounds per size, mean of the
per-round medians and p95 in microseconds. The timers are a patch kept in
the results folder, not in the product.

| Phase | Huge median / p95 (µs) | Giant median / p95 (µs) |
|---|---:|---:|
| validate, thresholds, uniform write | 3.0 / 5.7 | 4.4 / 8.9 |
| encode passes and copies | 18.3 / 27.9 | 21.8 / 33.0 |
| queue submit | 17.1 / 25.2 | 18.5 / 26.7 |
| source-vector allocation (overlaps the GPU) | 37.4 / 49.5 | 82.5 / 130.1 |
| poll until the readback is mapped | 109.4 / 118.9 | 129.3 / 139.5 |
| device polls in that wait (count) | 1,326 | 1,720 |
| mapped range, unmap | 0.2 / 0.5 | 0.3 / 0.5 |
| copy records out of the mapped range | 2.5 / 3.6 | 4.8 / 30.4 |
| validate records | 1.9 / 2.6 | 4.0 / 4.3 |
| emit (finish) total | 48.5 / 59.9 | 70.8 / 124.1 |
| - f64 positions | 21.3 / 29.2 | 52.6 / 103.7 (on a pool thread, 10.2 to wake it) |
| - segment records | 12.6 / 13.6 | 27.5 / 56.3 |
| - polyline linking | 14.2 / 17.4 | 30.2 / 47.1 |
| call total (the clock) | 242.1 / 272.9 | 343.6 / 440.1 |
| free of the result (after the clock) | 18.1 / 25.1 | 41.1 / 79.6 |
| bytes staged for readback | 71,696 | 153,616 |

GPU side, same hold:

- GPU time of the passes (`SLICE_PROBE=1`, 41 against 1 repeats in one
  submission): classification 0.017 ms (Huge) and 0.045 ms (Giant);
  classification plus topology 0.066 ms and 0.105 ms.
- One submission of only those passes, no readback, returns after 0.129 ms
  and 0.172 ms: about 0.06 ms of submission and fence latency.
- Staging the records costs 0.022 ms for 72 KB and 0.046 ms for 154 KB
  (resident lane with eager against deferred staging, both mapping only the
  header): about 3.3 GB/s, the Gen1 link.

So a Giant call of 0.344 ms is 0.045 ms of host submit, 0.212 ms until the
readback is mapped (0.105 GPU passes, 0.046 record copy, about 0.06 latency;
0.083 of it overlapped by the source-vector allocation), 0.009 ms of record
copy and validation and 0.071 ms of emit. Huge: 0.038 + 0.147 + 0.004 +
0.049 of 0.242 ms. The emit and its allocations also carry the tail: p95 of
the positions, the segments and the record copy are two to six times their
medians at Giant.

### Kept

1. **Emit from the mapped readback.** The download reads the point and
   segment records in place (no record vectors), validates them while it
   uses them and writes the result. While the GPU runs it prepares the
   output for about the previous slice's count: touched point storage, one
   `source_triangles` vector per segment and the index storage of one
   polyline. The polyline linking keeps its arrays in the slicer. Below
   32,768 points the emit of a single slice stays on the calling thread;
   the parallel finishes of a group, which already run on pool threads,
   still hand the positions to a second thread from 4,096 points
   (d64d3710, after the first Giant x10 hold; see the matrix).
2. **`download_into` / `download_all_into`.** The caller hands back a result
   it no longer needs; points, every segment's `source_triangles` and the
   polyline indices are reused, so a steady stream allocates and frees
   nothing. The value is identical to `download`.
3. **`GpuPlaneSliceStream`** (`slicer.host_stream(&asset)`, `submit`,
   `receive`, `receive_into`). Each submitted slice stages its readback into
   a slot of its own, so slices may be in flight together and the emit of
   slice N overlaps the GPU work of slice N+1. A slice whose staged bytes do
   not hold all of it (more active triangles than expected, or an uncertain
   vertex) is completed from the resident buffers only while it is the
   slicer's latest submission, and is otherwise sliced again on its own.
   The stream borrows the slicer and the asset, so positions cannot change
   under slices in flight.
4. **Exact thresholds for axis-aligned planes** (found by the changing-plane
   screen, see below). For a normal that is exactly plus or minus an axis,
   every product and sum of the GPU's f32 estimate is exact, so the estimate
   is the coordinate itself and the CPU's f64 distance is a monotone
   function of it. The thresholds become the exact boundary values: only a
   vertex the CPU itself puts on the plane stays uncertain. Other normals
   keep the general certified bounds. The plane splitter is not changed.
5. **`GpuPreparedPlaneSlicer::stats`**: how many slices came from the GPU
   topology, from the CPU classification, how many topologies fell back and
   why, how many readbacks were incomplete, how many stream slices were
   sliced again. The screen reports it per lane-round.

The `SliceResult` contract and every existing entry point are unchanged.

### Rejected (measured, removed)

First candidate (`cand.exe`), holds 2 (Giant) and 3 (Huge), GPU → CPU lane,
600 samples, four lane-rounds per row, MeshLib 3.2.0.29 in the same holds;
30-second load before the holds 37-71% and 23-65%:

| Variant | Giant x1 median (range) / p95 (ms) | Huge x1 median (range) / p95 (ms) |
|---|---:|---:|
| origin/dev | 0.3941 (0.3596-0.4517) / 0.5658 | 0.2396 (0.2321-0.2469) / 0.2834 |
| emit from the readback, calling thread only (kept) | 0.3724 (0.3458-0.4036) / 0.4234 | 0.2238 (0.2164-0.2315) / 0.2477 |
| emit from the readback, positions on a pool thread | 0.4464 (0.4243-0.4610) / 0.6303 | same path below 4,096 points |
| reused output, calling thread only (kept) | 0.3471 (0.3448-0.3486) / 0.4124 | 0.2204 (0.2146-0.2312) / 0.2350 |
| reused output, positions on a pool thread | 0.4032 (0.3521-0.4642) / 0.5355 | same path |
| mimalloc as the screen's allocator, new result | 0.3916 (0.3421-0.4387) / 0.4850 | 0.2212 (0.2114-0.2299) / 0.2384 |
| mimalloc, reused output | 0.3702 (0.3645-0.3867) / 0.4897 | 0.2251 (0.2209-0.2278) / 0.2503 |
| stream with reused output, one slice behind, calling thread only (kept) | 0.1755 (0.1716-0.1853) / 0.2070 | 0.1162 (0.1068-0.1267) / 0.1406 |
| same, positions on a pool thread | 0.2072 (0.1910-0.2190) / 0.2989 | 0.1068 (0.1039-0.1106) / 0.1261 (same path as the row above) |
| same, two slices behind (Giant: pool thread) | 0.1721 (0.1680-0.1802) / 0.2618 | 0.1060 (0.1023-0.1153) / 0.1198 |
| same, three slices behind (Giant: pool thread) | 0.1754 (0.1639-0.1973) / 0.2589 | 0.1064 (0.1037-0.1127) / 0.1249 |
| stream with new results, one slice behind (Giant: pool thread) | 0.1837 (0.1726-0.2125) / 0.3248 | 0.1216 (0.1141-0.1267) / 0.1700 |
| resident preparation (gpu-only), for the lane order | 0.1991 (0.1946-0.2043) / 0.2157 | 0.1525 (0.1446-0.1678) / 0.1729 |
| MeshLib 3.2.0.29 | 0.4482 (0.4412-0.4553) / 0.6030 | 0.1653 (0.1581-0.1726) / 0.2133 |

- **Positions on a pool thread** (the two-thread split of origin/dev, kept
  as a switch in the first candidate): slower in both passes at Giant, with
  and without a reused output (0.446 against 0.372 ms and 0.403 against
  0.347 ms). With the segments reusing their vectors the calling thread
  finishes first and then sleeps on the pool's latch. Removed for a single
  slice. It stays where the finish already runs on a pool thread (groups):
  there the first Giant x10 hold showed the serial emit 5.9% behind
  origin/dev.
- **mimalloc as the screen's allocator** (MeshLib's package ships it): not
  distinguishable from the system allocator once the emit allocates outside
  the clock or not at all (Giant 0.392 against 0.372 ms, Huge 0.221 against
  0.224 ms). Not added to the screen.
- **More slices in flight**: two or three slices behind give the same
  per-result time as one at Huge (0.106 against 0.107 ms) while the latency
  of a result grows from 0.21 to 0.32 and 0.43 ms (Giant: 0.35, 0.54,
  0.72 ms). The stream is bound by the GPU passes and the record copy, not
  by the host. In the final
  pass (m5) two behind gained 5% at Giant (0.181 against 0.192 ms per
  frame) and 13% at Huge (0.112 against 0.129 ms) for 0.17 and 0.08 ms
  more latency; one behind stays the default.
- **Tight staged readback** (second candidate, hold 4 at Giant: stage only
  the largest record count of the last eight slices plus 1/16 and 64
  records, 127 KB instead of 154 KB): call 0.3590 (0.3547-0.3636) against
  0.3609 (0.3567-0.3663) ms, stream 0.1703 (0.1682-0.1713) against 0.1732
  (0.1712-0.1767) ms. Half to two percent, and a contour that outgrows the
  margin pays a second readback. Not a clear win: a slice stages its
  readback capacity, as before.

Weighed on the trace and not built:

- **Compact record encoding** (8-byte segments): about 24 KB less of 154 KB
  at Giant. The tight-staging screen shows what 27 KB less is worth (under
  2%); it would need a shader change and its FXC gate.
- **Automatic CPU path for small meshes**: `slice_plane` answers Small in
  0.011 ms against 0.12 ms for one GPU round trip, so the host emit could
  hand tiny meshes to the CPU. That would put GPU → CPU below the resident
  lane at Small and Medium, which the lane rules exclude; callers that want
  it have `slice_plane`.
- **Parallel f64 emit at these sizes**: ruled out by the pool-thread result
  above; the parallel path from 32,768 points is unchanged.

### Changing planes

The fixture plane is one fixed level. With `SLICE_Z_CYCLE` every call of a
lane takes the next level of a cycle: alternating `0.125, -0.25` (the wave 14
pair) and a sweep `0.125, 0.3, 0.5, 0.7, 0.5, 0.3`. `basecycle.exe` is the
origin/dev library with only that screen switch. One hold, 600 samples, four
lane-rounds per row; the 30-second load before it was 38-85%.

| Case, GPU → CPU | origin/dev | wave 15 call, general bounds | wave 15 call | wave 15 stream, general bounds | wave 15 stream | MeshLib 3.2.0.29 at z = 0.125 / -0.25 / 0.5 |
|---|---:|---:|---:|---:|---:|---:|
| Giant x1, alternating: median (ms) | 1.0048 | 1.0118 | 0.4021 | 0.9446 | 0.1860 | 0.4726 / 0.3838 / 0.3789 |
| Giant x1, alternating: p95 (ms) | 1.3737 | 1.4469 | 0.4996 | 1.3846 | 0.2404 | 0.5620 / 0.4544 / 0.4677 |
| Giant x1, sweep: median (ms) | 0.9034 | 0.8803 | 0.3647 | not run | 0.1783 | |
| Giant x1, sweep: p95 (ms) | 1.2762 | 1.3013 | 0.5091 | not run | 0.2489 | |
| Huge x1, alternating: median (ms) | 0.2381 | 0.2262 | 0.2210 | 0.1181 | 0.1124 | 0.1666 / 0.1571 / 0.1333 |
| Huge x1, alternating: p95 (ms) | 0.2753 | 0.2565 | 0.2485 | 0.1441 | 0.1413 | 0.2055 / 0.2014 / 0.1765 |
| Huge x1, sweep: median (ms) | 0.2293 | 0.2210 | 0.2209 | not run | 0.1152 | |
| Huge x1, sweep: p95 (ms) | 0.2757 | 0.2616 | 0.2473 | not run | 0.1452 | |

- **What it found.** At Giant, origin/dev needs 1.0 ms per call as soon as
  the level changes: 2.5 times its fixed-plane time and 2.3-2.7 times
  MeshLib's. The general certified bounds leave a vertex within about
  4e-7 of the plane uncertain, and with 1.33 million vertices that hits
  ordinary levels: z = -0.25 has one, z = 0.125 (the fixture) does not. One
  uncertain vertex sends the whole slice to the CPU classification of the
  active list and keeps the GPU topology off for the next eight slices. The
  screen's `stats` with the general bounds: of 818 slices alternating between
  the two levels, 91 came from the GPU topology, 91 topologies fell back and
  727 were classified on the CPU; in the sweep 90 of 356 topologies fell back.
  Huge had no uncertain vertex at these levels.
- **What the exact thresholds do.** With them every slice of both cycles
  came from the GPU topology (no fallback in 1,445 and 1,865 slices), and the
  call is back at its fixed-plane time: 0.402 ms alternating and 0.365 ms in
  the sweep, 2.5 times faster than origin/dev. The stream delivers a result
  every 0.186 and 0.178 ms.
- **Limits.** This is exact only for axis-aligned normals, which is what the
  fixture, layer slicing and MeshLib's XY-section call use. An oblique plane
  keeps the general bounds and the same fallback. A plane that really passes
  through vertices still goes to the CPU classification, as it must.

### Full matrix (against origin/dev, MeshLib 3.2.0.29 in the same holds)

Final pass: holds m5 (Giant and Huge x1), m6 (Small and Medium, x1 and x10),
m7 (Giant x10) and m8 (Huge x10) with `new2.exe` (d64d3710, built in a target
dir of its own) against `base.exe` (origin/dev); the 30-second load before
them was 28-84%. Per cell, interleaved and reversed inside one hold:
MeshLib 3.2.0.29, `base.exe`, `new2.exe`. Two processes per arm, each with
both lane orders: four lane-rounds per Crater row, two runs per MeshLib row.

- "First call" is the first call of that lane in the first process, after
  device creation and preparation (for the stream: its first two submissions
  and the first result).
- p99 needs 500 samples; below that the column shows the largest sample.
- "Reused output" hands the previous call's results back (`download_into` /
  `download_all_into`).
- The stream rows are the time per delivered frame: every clocked iteration
  submits one slice per member and receives one result per member, one
  slice behind unless the row says two. "Latency" is the time from a slice's
  submit to its received result.

| Case | Lane / output | First call (ms) | Median, mean of rounds (range) (ms) | p95 (ms) | p99 or max (ms) | Latency (ms) | n per round | Rounds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Small x1 | CPU, origin/dev | 0.0205 | 0.0105 (0.0104-0.0106) | 0.0126 | 0.0156 |  | 600 | 4 |
| Small x1 | CPU, wave 15 | 0.0189 | 0.0106 (0.0105-0.0109) | 0.0122 | 0.0141 |  | 600 | 4 |
| Small x1 | GPU → CPU call, origin/dev | 0.1642 | 0.1195 (0.1043-0.1290) | 0.1408 | 0.1692 |  | 600 | 4 |
| Small x1 | GPU → CPU call, wave 15 | 0.1847 | 0.1192 (0.1132-0.1287) | 0.1519 | 0.1822 |  | 600 | 4 |
| Small x1 | GPU → CPU call, reused output | 0.3113 | 0.1147 (0.1055-0.1213) | 0.1421 | 0.1718 |  | 600 | 4 |
| Small x1 | GPU → CPU pipelined stream, per delivered frame | 0.5315 | 0.0627 (0.0523-0.0792) | 0.0990 | 0.1343 | 0.1222 | 600 | 4 |
| Small x1 | GPU resident preparation, origin/dev | 0.2840 | 0.1118 (0.0943-0.1286) | 0.1384 | 0.1837 |  | 600 | 4 |
| Small x1 | GPU resident preparation, wave 15 | 0.3686 | 0.1100 (0.1027-0.1198) | 0.1409 | 0.2003 |  | 600 | 4 |
| Small x1 | MeshLib 3.2.0.29, EdgePoint loops | 0.0489 | 0.0152 (0.0151-0.0153) | 0.0240 | 0.0420 |  | 600 | 2 |
| Medium x1 | CPU, origin/dev | 0.1869 | 0.1383 (0.1285-0.1538) | 0.2230 | 0.2517 |  | 600 | 4 |
| Medium x1 | CPU, wave 15 | 0.1719 | 0.1301 (0.1276-0.1337) | 0.1990 | 0.2199 |  | 600 | 4 |
| Medium x1 | GPU → CPU call, origin/dev | 0.2736 | 0.1959 (0.1744-0.2184) | 0.2855 | 0.3737 |  | 600 | 4 |
| Medium x1 | GPU → CPU call, wave 15 | 0.2674 | 0.1830 (0.1811-0.1852) | 0.2422 | 0.3280 |  | 600 | 4 |
| Medium x1 | GPU → CPU call, reused output | 0.6434 | 0.1804 (0.1750-0.1901) | 0.2581 | 0.3459 |  | 600 | 4 |
| Medium x1 | GPU → CPU pipelined stream, per delivered frame | 0.8843 | 0.1267 (0.0950-0.1479) | 0.1837 | 0.2490 | 0.2547 | 600 | 4 |
| Medium x1 | GPU resident preparation, origin/dev | 0.8021 | 0.1136 (0.1009-0.1342) | 0.1461 | 0.1884 |  | 600 | 4 |
| Medium x1 | GPU resident preparation, wave 15 | 0.6324 | 0.1144 (0.1060-0.1317) | 0.1467 | 0.1805 |  | 600 | 4 |
| Medium x1 | MeshLib 3.2.0.29, EdgePoint loops | 0.3256 | 0.0511 (0.0464-0.0558) | 0.0911 | 0.1460 |  | 600 | 2 |
| Huge x1 | GPU → CPU call, origin/dev | 0.3439 | 0.2568 (0.2366-0.2819) | 0.3363 | 0.4854 |  | 600 | 4 |
| Huge x1 | GPU → CPU call, wave 15 | 0.2730 | 0.2414 (0.2257-0.2698) | 0.3017 | 0.3772 |  | 600 | 4 |
| Huge x1 | GPU → CPU call, reused output | 0.8199 | 0.2330 (0.2237-0.2385) | 0.3148 | 0.4195 |  | 600 | 4 |
| Huge x1 | GPU → CPU pipelined stream, per delivered frame | 1.1231 | 0.1285 (0.1219-0.1380) | 0.1975 | 0.2884 | 0.2563 | 600 | 4 |
| Huge x1 | GPU → CPU pipelined stream, two slices behind | 1.0964 | 0.1119 (0.1039-0.1176) | 0.1712 | 0.2433 | 0.3383 | 600 | 4 |
| Huge x1 | GPU → CPU pipelined stream, new results | 0.8362 | 0.1449 (0.1302-0.1577) | 0.2437 | 0.4471 | 0.3174 | 600 | 4 |
| Huge x1 | GPU resident preparation, origin/dev | 0.7304 | 0.1741 (0.1552-0.1871) | 0.2095 | 0.2737 |  | 600 | 4 |
| Huge x1 | GPU resident preparation, wave 15 | 0.5612 | 0.1660 (0.1537-0.1785) | 0.2031 | 0.2457 |  | 600 | 4 |
| Huge x1 | MeshLib 3.2.0.29, EdgePoint loops | 0.8149 | 0.1869 (0.1810-0.1927) | 0.3221 | 0.7041 |  | 600 | 2 |
| Giant x1 | GPU → CPU call, origin/dev | 0.9428 | 0.4933 (0.4397-0.5718) | 0.8074 | 1.0105 |  | 600 | 4 |
| Giant x1 | GPU → CPU call, wave 15 | 0.5439 | 0.4033 (0.3663-0.4424) | 0.5411 | 0.8405 |  | 600 | 4 |
| Giant x1 | GPU → CPU call, reused output | 1.5204 | 0.3759 (0.3529-0.4291) | 0.4483 | 0.5542 |  | 600 | 4 |
| Giant x1 | GPU → CPU pipelined stream, per delivered frame | 1.7233 | 0.1918 (0.1782-0.2204) | 0.2839 | 0.4750 | 0.3815 | 600 | 4 |
| Giant x1 | GPU → CPU pipelined stream, two slices behind | 1.3704 | 0.1813 (0.1714-0.1980) | 0.2936 | 0.4566 | 0.5460 | 600 | 4 |
| Giant x1 | GPU → CPU pipelined stream, new results | 1.1298 | 0.2539 (0.2386-0.2695) | 0.4352 | 0.6552 | 0.5586 | 600 | 4 |
| Giant x1 | GPU resident preparation, origin/dev | 0.7167 | 0.2217 (0.2123-0.2350) | 0.2592 | 0.3381 |  | 600 | 4 |
| Giant x1 | GPU resident preparation, wave 15 | 0.7585 | 0.2194 (0.1978-0.2469) | 0.2621 | 0.3397 |  | 600 | 4 |
| Giant x1 | MeshLib 3.2.0.29, EdgePoint loops | 2.1789 | 0.4942 (0.4855-0.5030) | 1.1890 | 2.0353 |  | 600 | 2 |
| Small x10 | CPU, origin/dev | 0.2529 | 0.1076 (0.1064-0.1089) | 0.1156 | 0.1384 |  | 600 | 4 |
| Small x10 | CPU, wave 15 | 0.2418 | 0.1104 (0.1079-0.1151) | 0.1312 | 0.1496 |  | 600 | 4 |
| Small x10 | GPU → CPU call, origin/dev | 0.7398 | 0.6744 (0.6321-0.7199) | 0.9475 | 1.3286 |  | 600 | 4 |
| Small x10 | GPU → CPU call, wave 15 | 1.1871 | 0.6939 (0.6674-0.7038) | 1.0295 | 1.4962 |  | 600 | 4 |
| Small x10 | GPU → CPU call, reused output | 2.1745 | 0.6626 (0.6278-0.7010) | 0.9163 | 1.3561 |  | 600 | 4 |
| Small x10 | GPU → CPU pipelined stream, per delivered frame | 2.3115 | 0.4045 (0.3579-0.5004) | 0.7320 | 1.7553 | 0.8138 | 600 | 4 |
| Small x10 | GPU resident preparation, origin/dev | 1.4418 | 0.4490 (0.4123-0.5038) | 0.6250 | 0.9733 |  | 600 | 4 |
| Small x10 | GPU resident preparation, wave 15 | 1.8503 | 0.5197 (0.4125-0.6408) | 0.6940 | 0.9683 |  | 600 | 4 |
| Small x10 | MeshLib 3.2.0.29, EdgePoint loops | 0.3040 | 0.1641 (0.1614-0.1669) | 0.2145 | 0.2548 |  | 600 | 2 |
| Medium x10 | CPU, origin/dev | 1.7614 | 1.6836 (1.4409-1.9399) | 2.3084 | 2.5732 |  | 600 | 4 |
| Medium x10 | CPU, wave 15 | 1.7408 | 1.6515 (1.4399-1.8544) | 2.2956 | 2.5759 |  | 600 | 4 |
| Medium x10 | GPU → CPU call, origin/dev | 1.6325 | 0.9124 (0.8564-0.9778) | 1.3126 | 1.7289 |  | 600 | 4 |
| Medium x10 | GPU → CPU call, wave 15 | 1.3795 | 0.9292 (0.8539-0.9939) | 1.3301 | 1.8191 |  | 600 | 4 |
| Medium x10 | GPU → CPU call, reused output | 2.8259 | 0.9496 (0.9096-1.0313) | 1.3663 | 1.8638 |  | 600 | 4 |
| Medium x10 | GPU → CPU pipelined stream, per delivered frame | 4.1200 | 1.1568 (0.9012-1.3194) | 1.4316 | 1.8521 | 2.3174 | 600 | 4 |
| Medium x10 | GPU resident preparation, origin/dev | 1.3516 | 0.4550 (0.4107-0.4800) | 0.6258 | 0.8695 |  | 600 | 4 |
| Medium x10 | GPU resident preparation, wave 15 | 1.6493 | 0.4434 (0.4154-0.4754) | 0.6078 | 0.8941 |  | 600 | 4 |
| Medium x10 | MeshLib 3.2.0.29, EdgePoint loops | 1.0036 | 0.5786 (0.5713-0.5860) | 1.0057 | 1.6001 |  | 600 | 2 |
| Huge x10 | GPU → CPU call, origin/dev | 2.0825 | 1.8125 (1.7830-1.8595) | 2.0505 | 2.6107 |  | 600 | 4 |
| Huge x10 | GPU → CPU call, wave 15 | 2.4293 | 1.7894 (1.7606-1.8142) | 1.9699 | 2.2997 |  | 600 | 4 |
| Huge x10 | GPU → CPU call, reused output | 3.5642 | 1.5836 (1.5383-1.6084) | 1.7721 | 2.1671 |  | 600 | 4 |
| Huge x10 | GPU → CPU pipelined stream, per delivered frame | 8.0009 | 1.2595 (1.1334-1.3858) | 2.0839 | 3.1740 | 2.5222 | 600 | 4 |
| Huge x10 | GPU resident preparation, origin/dev | 1.9854 | 1.0235 (1.0024-1.0441) | 1.0493 | 1.1871 |  | 600 | 4 |
| Huge x10 | GPU resident preparation, wave 15 | 2.4762 | 1.0205 (0.9978-1.0333) | 1.0586 | 1.3267 |  | 600 | 4 |
| Huge x10 | MeshLib 3.2.0.29, EdgePoint loops | 6.9523 | 3.4087 (2.7495-4.0678) | 4.7420 | 5.7041 |  | 600 | 2 |
| Giant x10 | CPU, wave 15 | 155.90 | 148.09 (140.91-155.26) | 158.60 | 161.77 (max) |  | 20 | 2 |
| Giant x10 | GPU → CPU call, origin/dev | 4.9367 | 3.2468 (2.9425-3.5800) | 4.8379 | 6.7431 |  | 500 | 4 |
| Giant x10 | GPU → CPU call, wave 15 | 4.4016 | 3.1818 (3.0368-3.4225) | 3.6293 | 4.4236 |  | 500 | 4 |
| Giant x10 | GPU → CPU call, reused output | 6.0403 | 2.8314 (2.7778-2.9061) | 3.0974 | 3.7798 |  | 500 | 4 |
| Giant x10 | GPU → CPU pipelined stream, per delivered frame | 13.847 | 3.2823 (2.6387-4.0498) | 5.3782 | 5.8662 | 6.5758 | 500 | 4 |
| Giant x10 | GPU resident preparation, origin/dev | 3.6036 | 1.7488 (1.7110-1.7922) | 2.0234 | 3.6824 |  | 500 | 4 |
| Giant x10 | GPU resident preparation, wave 15 | 13.144 | 1.7236 (1.7168-1.7301) | 1.7715 | 2.2104 |  | 500 | 4 |
| Giant x10 | MeshLib 3.2.0.29, EdgePoint loops | 24.484 | 15.129 (10.483-19.774) | 21.651 | 29.388 |  | 500 | 2 |

Ratios (above 1: Crater is faster), like for like, from the table:

| Case | GPU → CPU call: origin/dev -> wave 15 (median) | MeshLib / call (median, p95, p99) | MeshLib / stream (median, p95, p99) | CPU / call, CPU / stream (median) | resident < call (median) |
|---|---|---|---|---|---|
| Small x1 | 0.1195 -> 0.1192 (-0.3%) | 0.13x / 0.16x / 0.23x | 0.24x / 0.24x / 0.31x | 0.1x, 0.2x | 0.1100 < 0.1192: yes |
| Medium x1 | 0.1959 -> 0.1830 (-6.6%) | 0.28x / 0.38x / 0.45x | 0.40x / 0.50x / 0.59x | 0.7x, 1.0x | 0.1144 < 0.1830: yes |
| Huge x1 | 0.2568 -> 0.2414 (-6.0%) | 0.77x / 1.07x / 1.87x | 1.45x / 1.63x / 2.44x |  | 0.1660 < 0.2414: yes |
| Giant x1 | 0.4933 -> 0.4033 (-18.2%) | 1.23x / 2.20x / 2.42x | 2.58x / 4.19x / 4.28x |  | 0.2194 < 0.4033: yes |
| Small x10 | 0.6744 -> 0.6939 (+2.9%) | 0.24x / 0.21x / 0.17x | 0.41x / 0.29x / 0.15x | 0.2x, 0.3x | 0.5197 < 0.6939: yes |
| Medium x10 | 0.9124 -> 0.9292 (+1.8%) | 0.62x / 0.76x / 0.88x | 0.50x / 0.70x / 0.86x | 1.8x, 1.4x | 0.4434 < 0.9292: yes |
| Huge x10 | 1.8125 -> 1.7894 (-1.3%) | 1.90x / 2.41x / 2.48x | 2.71x / 2.28x / 1.80x |  | 1.0205 < 1.7894: yes |
| Giant x10 | 3.2468 -> 3.1818 (-2.0%) | 4.75x / 5.97x / 6.64x | 4.61x / 4.03x / 5.01x | 46.5x, 45.1x | 1.7236 < 3.1818: yes |

What the final pass shows:

- **Giant x1**, the target cell: the call went from 0.493 to 0.403 ms
  (-18.2%) and is ahead of MeshLib 3.2.0.29 in median (1.23x), p95 (2.20x)
  and p99 (2.42x). In the first pass, on another load, the same cell read
  1.18x / 1.29x / 1.45x. The reused output (0.376 ms) and the stream
  (0.192 ms per frame, 2.58x) are further ahead. origin/dev in the same
  hold was level with MeshLib (0.493 against 0.494 ms).
- **Huge x1**: 0.257 -> 0.241 ms (-6.0%), still behind MeshLib in the median
  (0.77x) and level at p95 (1.07x). Only the stream is ahead (1.45x).
- **Giant x10** and **Huge x10**: -2.0% and -1.3% on the call, 4.75x and
  1.90x ahead of MeshLib. d64d3710 removed the +5.9% Giant x10 regression
  of the first pass (b32b7ffa).
- **Small** and **Medium**: within noise of origin/dev (-6.6% to +2.9%);
  these cells stay latency-bound, and MeshLib and the CPU lane both answer
  faster than one GPU round trip.
- The resident lane is below the call in every cell.
- **CPU lane** (`slice_plane`, unchanged by this work): far behind MeshLib
  above Small. Giant x1 12.3 ms against 0.47-0.49 ms, Giant x10 148 ms
  against 15 ms, Medium x10 1.65 against 0.58 ms. It builds the edge
  topology on every call; MeshLib keeps it with the mesh. This is the next
  target after the GPU call.
- The host was loaded (30-second CPU mean 28-84% before the holds, from
  other agents' builds); both builds and MeshLib ran interleaved in the same
  holds, so the ratios are like for like, but absolute times are higher
  than on an idle host.

First pass: holds m1 to m4 with `new.exe` (b32b7ffa, before the two-thread
emit returned to the group finishes), same method, load 23-64%:

| Case | Lane / output | First call (ms) | Median, mean of rounds (range) (ms) | p95 (ms) | p99 or max (ms) | Latency (ms) | n per round | Rounds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Small x1 | CPU, origin/dev | 0.0244 | 0.0135 (0.0103-0.0171) | 0.0151 | 0.0217 |  | 600 | 4 |
| Small x1 | CPU, wave 15 | 0.0227 | 0.0112 (0.0105-0.0127) | 0.0135 | 0.0180 |  | 600 | 4 |
| Small x1 | GPU → CPU call, origin/dev | 0.1570 | 0.1242 (0.1106-0.1412) | 0.1637 | 0.2738 |  | 600 | 4 |
| Small x1 | GPU → CPU call, wave 15 | 0.3539 | 0.1201 (0.1085-0.1312) | 0.1476 | 0.1804 |  | 600 | 4 |
| Small x1 | GPU → CPU call, reused output | 0.4470 | 0.1253 (0.1137-0.1417) | 0.1614 | 0.2341 |  | 600 | 4 |
| Small x1 | GPU → CPU pipelined stream, per delivered frame | 0.8083 | 0.0624 (0.0566-0.0699) | 0.0941 | 0.2072 | 0.1196 | 600 | 4 |
| Small x1 | GPU resident preparation, origin/dev | 0.2820 | 0.1049 (0.0944-0.1116) | 0.1289 | 0.1588 |  | 600 | 4 |
| Small x1 | GPU resident preparation, wave 15 | 0.3721 | 0.1130 (0.0938-0.1356) | 0.1793 | 1.1985 |  | 600 | 4 |
| Small x1 | MeshLib 3.2.0.29, EdgePoint loops | 0.0470 | 0.0139 (0.0128-0.0150) | 0.0189 | 0.0240 |  | 600 | 2 |
| Medium x1 | CPU, origin/dev | 0.1943 | 0.1315 (0.1279-0.1347) | 0.1454 | 0.1929 |  | 600 | 4 |
| Medium x1 | CPU, wave 15 | 0.1677 | 0.1696 (0.1293-0.2136) | 0.1996 | 0.6775 |  | 600 | 4 |
| Medium x1 | GPU → CPU call, origin/dev | 0.1924 | 0.1673 (0.1629-0.1785) | 0.1936 | 0.2683 |  | 600 | 4 |
| Medium x1 | GPU → CPU call, wave 15 | 0.2084 | 0.1928 (0.1634-0.2492) | 0.2943 | 0.5951 |  | 600 | 4 |
| Medium x1 | GPU → CPU call, reused output | 0.3642 | 0.1697 (0.1617-0.1857) | 0.2047 | 0.2379 |  | 600 | 4 |
| Medium x1 | GPU → CPU pipelined stream, per delivered frame | 0.8668 | 0.1093 (0.0900-0.1383) | 0.1901 | 0.5176 | 0.2197 | 600 | 4 |
| Medium x1 | GPU resident preparation, origin/dev | 0.3961 | 0.0994 (0.0959-0.1035) | 0.1181 | 0.1467 |  | 600 | 4 |
| Medium x1 | GPU resident preparation, wave 15 | 0.3095 | 0.1139 (0.1068-0.1273) | 0.1319 | 0.1556 |  | 600 | 4 |
| Medium x1 | MeshLib 3.2.0.29, EdgePoint loops | 0.1795 | 0.0665 (0.0625-0.0704) | 0.1577 | 0.2686 |  | 600 | 2 |
| Huge x1 | CPU, origin/dev | 2.2316 | 2.0391 (2.0012-2.0991) | 2.1939 | 2.7239 (max) |  | 300 | 4 |
| Huge x1 | CPU, wave 15 | 1.9253 | 2.1907 (2.0356-2.3432) | 2.6402 | 3.3809 (max) |  | 300 | 4 |
| Huge x1 | GPU → CPU call, origin/dev | 0.5064 | 0.2449 (0.2430-0.2474) | 0.2863 | 0.3435 |  | 600 | 4 |
| Huge x1 | GPU → CPU call, wave 15 | 0.2901 | 0.2213 (0.2146-0.2303) | 0.2507 | 0.2756 |  | 600 | 4 |
| Huge x1 | GPU → CPU call, reused output | 0.7163 | 0.2212 (0.2124-0.2299) | 0.2472 | 0.2818 |  | 600 | 4 |
| Huge x1 | GPU → CPU pipelined stream, per delivered frame | 0.8280 | 0.1127 (0.1062-0.1266) | 0.1487 | 0.1790 | 0.2290 | 600 | 4 |
| Huge x1 | GPU resident preparation, origin/dev | 0.4854 | 0.1746 (0.1614-0.1965) | 0.1931 | 0.2273 |  | 600 | 4 |
| Huge x1 | GPU resident preparation, wave 15 | 0.5057 | 0.1666 (0.1490-0.1913) | 0.1886 | 0.2144 |  | 600 | 4 |
| Huge x1 | MeshLib 3.2.0.29, EdgePoint loops | 0.9144 | 0.1653 (0.1620-0.1685) | 0.2112 | 0.2402 |  | 600 | 2 |
| Giant x1 | CPU, origin/dev | 10.423 | 12.315 (9.9884-14.641) | 13.938 | 15.331 (max) |  | 120 | 4 |
| Giant x1 | CPU, wave 15 | 11.141 | 12.315 (9.8483-14.316) | 14.290 | 14.871 (max) |  | 120 | 4 |
| Giant x1 | GPU → CPU call, origin/dev | 0.7248 | 0.4103 (0.3536-0.4612) | 0.5886 | 0.7227 |  | 600 | 4 |
| Giant x1 | GPU → CPU call, wave 15 | 0.5575 | 0.3972 (0.3599-0.4301) | 0.4831 | 0.6443 |  | 600 | 4 |
| Giant x1 | GPU → CPU call, reused output | 0.9328 | 0.3512 (0.3398-0.3817) | 0.4261 | 0.4831 |  | 600 | 4 |
| Giant x1 | GPU → CPU pipelined stream, per delivered frame | 1.0420 | 0.1759 (0.1718-0.1816) | 0.2161 | 0.2736 | 0.3579 | 600 | 4 |
| Giant x1 | GPU resident preparation, origin/dev | 0.6524 | 0.2202 (0.2070-0.2332) | 0.2458 | 0.2921 |  | 600 | 4 |
| Giant x1 | GPU resident preparation, wave 15 | 0.6348 | 0.2182 (0.2050-0.2336) | 0.2474 | 0.2860 |  | 600 | 4 |
| Giant x1 | MeshLib 3.2.0.29, EdgePoint loops | 2.2498 | 0.4703 (0.4697-0.4708) | 0.6236 | 0.9371 |  | 600 | 2 |
| Small x10 | CPU, origin/dev | 0.2637 | 0.1092 (0.1068-0.1104) | 0.1281 | 0.1422 |  | 600 | 4 |
| Small x10 | CPU, wave 15 | 0.3334 | 0.1120 (0.1071-0.1153) | 0.1532 | 0.1968 |  | 600 | 4 |
| Small x10 | GPU → CPU call, origin/dev | 0.8172 | 0.7536 (0.6519-1.0060) | 4.8448 | 6.8360 |  | 600 | 4 |
| Small x10 | GPU → CPU call, wave 15 | 0.8719 | 0.8731 (0.6617-1.1458) | 4.6069 | 8.0981 |  | 600 | 4 |
| Small x10 | GPU → CPU call, reused output | 2.3760 | 0.6945 (0.6722-0.7196) | 1.6859 | 6.8841 |  | 600 | 4 |
| Small x10 | GPU → CPU pipelined stream, per delivered frame | 2.1332 | 0.4686 (0.3827-0.7078) | 0.8693 | 1.4621 | 0.9467 | 600 | 4 |
| Small x10 | GPU resident preparation, origin/dev | 1.4119 | 0.4612 (0.4082-0.5325) | 0.6206 | 1.9291 |  | 600 | 4 |
| Small x10 | GPU resident preparation, wave 15 | 1.6212 | 0.4627 (0.4160-0.5157) | 0.5913 | 1.0763 |  | 600 | 4 |
| Small x10 | MeshLib 3.2.0.29, EdgePoint loops | 0.3096 | 0.1556 (0.1453-0.1658) | 0.2131 | 0.3440 |  | 600 | 2 |
| Medium x10 | CPU, origin/dev | 1.9451 | 1.8561 (1.3396-2.2531) | 2.9608 | 5.2098 |  | 600 | 4 |
| Medium x10 | CPU, wave 15 | 2.6352 | 1.9628 (1.6277-2.2821) | 2.6978 | 4.2262 |  | 600 | 4 |
| Medium x10 | GPU → CPU call, origin/dev | 1.2252 | 1.0036 (0.8213-1.2452) | 5.0702 | 7.5056 |  | 600 | 4 |
| Medium x10 | GPU → CPU call, wave 15 | 1.6467 | 0.9496 (0.8668-1.0388) | 1.4269 | 2.7609 |  | 600 | 4 |
| Medium x10 | GPU → CPU call, reused output | 8.2818 | 0.8917 (0.8371-0.9804) | 1.3621 | 2.5265 |  | 600 | 4 |
| Medium x10 | GPU → CPU pipelined stream, per delivered frame | 4.3526 | 1.2324 (0.9532-1.3510) | 2.1350 | 4.6797 | 2.4725 | 600 | 4 |
| Medium x10 | GPU resident preparation, origin/dev | 1.6291 | 0.4355 (0.4108-0.4590) | 0.6538 | 0.8628 |  | 600 | 4 |
| Medium x10 | GPU resident preparation, wave 15 | 2.3932 | 0.4348 (0.4102-0.4631) | 0.6046 | 1.7130 |  | 600 | 4 |
| Medium x10 | MeshLib 3.2.0.29, EdgePoint loops | 1.8701 | 0.5939 (0.5567-0.6311) | 0.9038 | 1.4476 |  | 600 | 2 |
| Huge x10 | CPU, origin/dev | 22.311 | 24.671 (20.602-28.070) | 34.090 | 35.363 (max) |  | 60 | 4 |
| Huge x10 | CPU, wave 15 | 24.109 | 27.112 (21.604-32.014) | 32.964 | 33.886 (max) |  | 60 | 4 |
| Huge x10 | GPU → CPU call, origin/dev | 2.0055 | 1.7584 (1.7436-1.7638) | 1.9638 | 2.4453 |  | 600 | 4 |
| Huge x10 | GPU → CPU call, wave 15 | 2.0369 | 1.7481 (1.7277-1.7739) | 1.9325 | 2.1783 |  | 600 | 4 |
| Huge x10 | GPU → CPU call, reused output | 3.1020 | 1.5473 (1.5428-1.5553) | 1.6859 | 1.9772 |  | 600 | 4 |
| Huge x10 | GPU → CPU pipelined stream, per delivered frame | 5.6057 | 1.1706 (1.1369-1.2362) | 1.3164 | 2.4153 | 2.3433 | 600 | 4 |
| Huge x10 | GPU resident preparation, origin/dev | 2.0808 | 1.0115 (0.9996-1.0238) | 1.0709 | 1.3063 |  | 600 | 4 |
| Huge x10 | GPU resident preparation, wave 15 | 2.3123 | 1.0064 (0.9978-1.0255) | 1.0389 | 1.5660 |  | 600 | 4 |
| Huge x10 | MeshLib 3.2.0.29, EdgePoint loops | 6.8966 | 2.2015 (2.1866-2.2164) | 3.4117 | 4.1114 |  | 600 | 2 |
| Giant x10 | CPU, wave 15 | 145.67 | 156.84 (156.31-157.37) | 164.28 | 165.53 (max) |  | 20 | 2 |
| Giant x10 | GPU → CPU call, origin/dev | 4.0150 | 3.0268 (2.9850-3.0630) | 3.5131 | 4.0081 |  | 500 | 4 |
| Giant x10 | GPU → CPU call, wave 15 | 3.5104 | 3.2055 (3.1436-3.3254) | 3.5465 | 4.2076 |  | 500 | 4 |
| Giant x10 | GPU → CPU call, reused output | 4.7940 | 2.8512 (2.7823-2.9328) | 3.1332 | 3.4080 |  | 500 | 4 |
| Giant x10 | GPU → CPU pipelined stream, per delivered frame | 11.444 | 3.0706 (2.4894-3.4127) | 4.9444 | 5.5205 | 6.0984 | 500 | 4 |
| Giant x10 | GPU resident preparation, origin/dev | 3.2348 | 1.7129 (1.6948-1.7287) | 1.7465 | 1.9029 |  | 500 | 4 |
| Giant x10 | GPU resident preparation, wave 15 | 3.3133 | 1.7205 (1.7135-1.7272) | 1.7569 | 1.9023 |  | 500 | 4 |
| Giant x10 | MeshLib 3.2.0.29, EdgePoint loops | 17.903 | 12.920 (10.126-15.713) | 18.819 | 21.095 |  | 500 | 2 |

| Case | GPU → CPU call: origin/dev -> wave 15 (median) | MeshLib / call (median, p95, p99) | MeshLib / stream (median, p95, p99) | CPU / call, CPU / stream (median) | resident < call (median) |
|---|---|---|---|---|---|
| Small x1 | 0.1242 -> 0.1201 (-3.4%) | 0.12x / 0.13x / 0.13x | 0.22x / 0.20x / 0.12x | 0.1x, 0.2x | 0.1130 < 0.1201: yes |
| Medium x1 | 0.1673 -> 0.1928 (+15.3%) | 0.34x / 0.54x / 0.45x | 0.61x / 0.83x / 0.52x | 0.9x, 1.6x | 0.1139 < 0.1928: yes |
| Huge x1 | 0.2449 -> 0.2213 (-9.6%) | 0.75x / 0.84x / 0.87x | 1.47x / 1.42x / 1.34x | 9.9x, 19.4x | 0.1666 < 0.2213: yes |
| Giant x1 | 0.4103 -> 0.3972 (-3.2%) | 1.18x / 1.29x / 1.45x | 2.67x / 2.89x / 3.43x | 31.0x, 70.0x | 0.2182 < 0.3972: yes |
| Small x10 | 0.7536 -> 0.8731 (+15.9%) | 0.18x / 0.05x / 0.04x | 0.33x / 0.25x / 0.24x | 0.1x, 0.2x | 0.4627 < 0.8731: yes |
| Medium x10 | 1.0036 -> 0.9496 (-5.4%) | 0.63x / 0.63x / 0.52x | 0.48x / 0.42x / 0.31x | 2.1x, 1.6x | 0.4348 < 0.9496: yes |
| Huge x10 | 1.7584 -> 1.7481 (-0.6%) | 1.26x / 1.77x / 1.89x | 1.88x / 2.59x / 1.70x | 15.5x, 23.2x | 1.0064 < 1.7481: yes |
| Giant x10 | 3.0268 -> 3.2055 (+5.9%) | 4.03x / 5.31x / 5.01x | 4.21x / 3.81x / 3.82x | 48.9x, 51.1x | 1.7205 < 3.2055: yes |

The first pass agrees with the final one except at Giant x10, where
b32b7ffa's call was 5.9% slower than origin/dev (3.03 -> 3.21 ms). The
cause: the single-slice emit had become serial, and inside
`download_all`'s parallel finishes each member lost its two-thread split.
d64d3710 restores the split when the emit already runs on a pool thread
(record count of 4,096 or more); the final pass reads -2.0% there.

### Exactness and gates

- **Why the result cannot change.** The emit runs the same f64 expressions
  on the same records; it only reads them from the mapped range instead of
  from copies, and checks each record's range as it uses it (same error as
  before for a record out of range). Reused vectors are cleared and
  refilled, and `Vec` equality ignores capacity. The closed-contour linking
  and its trail walk are the same code, now writing into reused vectors
  (`connect_cycles` is a wrapper around it, so the existing unit test covers
  it). The stream's slices are the same submissions; only their readback
  target differs.
- **Axis-aligned thresholds.** Proof in the doc comment of `axis_thresholds`:
  exact products and sums for a normal of zeros and one plus or minus one,
  monotone CPU distance, thresholds at the exact boundary, zero or beyond
  2^-100 so a flushed subnormal coordinate or threshold cannot certify a
  wrong side. The unit test `axis_thresholds_classify_like_the_cpu` compares
  the thresholds with the CPU classification for 6 axis directions, 16
  offsets and 7 tolerances, on the 48 f32 values either side of both
  thresholds and of the subnormal boundary plus random bit patterns, also
  with the estimate read as zero.
- **New GPU tests** (`tests/gpu_slice.rs`, `assert_eq!` against
  `slice_plane`):
  - `gpu_plane_slice_download_into_matches_cpu`: one output reused across
    15 planes of very different contours (growing, shrinking, missing the
    mesh, through vertices, oblique) on five meshes including uncertifiable
    coordinates, with and without the forced GPU topology, after a
    header-only wait and after a full wait, and as a group with rotated
    outputs.
  - `gpu_plane_slice_stream_matches_cpu`: the same planes through the stream
    with zero to three slices behind, alternating `receive` and
    `receive_into`, abandoned slices, a second stream on the same slicer.
    This test found a real fault in the second candidate: a slice was
    completed from the resident buffers after an earlier slice had been
    sliced again and had overwritten them. Fixed with a submission serial.
  - `gpu_plane_slice_axis_planes_next_to_vertices_use_the_gpu_topology`:
    planes on a vertex, a quarter of an f32 step beside it and on the
    neighboring f32 values, four axis directions; beside a vertex the GPU
    topology must produce the slice, on it the fallback must, and with the
    general bounds switched on the fallback produces the same result.
- **Gates**, run twice: on b32b7ffa (first, in the target dir this work had
  shared with an earlier worktree; hold 242 s with the exactness run) and
  on the final d64d3710 from target dirs of their own
  (`target-w15-plane-slice-b32b7ffa`, `wasm-w15-plane-slice-b32b7ffa`; hold
  42 s, no recompilation inside it). Same outcome both times:
  - slice GPU tests natively: `gpu_slice` 14 passed, `gpu_slice_w13_exact_probe`
    2 passed; with `CRATER_GPU_LIMITS=webgpu-default`: 14 and 2 passed
    (RTX 4090, Vulkan, `W13_SLICE_REQUIRE_GPU=1`, serial);
  - `cargo test --release -p crater-mesh --lib`: 585 passed, 54 ignored
    (584 before, plus the new unit test);
  - CPU slice integrations: `mesh_slice` 17, `slice_golden` 7 (2 ignored),
    `multilevel_contours` 1;
  - `cargo check -p crater-wasm --target wasm32-unknown-unknown` and
    `cargo check --release -p crater-mesh --features gpu --target
    wasm32-unknown-unknown`: clean (the second run checked all 67 and 65
    crates from scratch);
  - the slice dx12 compile test was not run: no shader changed.
- **Exactness run** (`SLICE_VERIFY_ALL=1`): 68 processes over Small to
  Giant, x1 and x10, the four emit modes, the fixed plane and a nine-level
  cycle that includes a level through a meridian of vertices and one near
  the pole. On b32b7ffa 173,152 measured results were compared with
  `slice_plane`, all equal, across 2,155 topology fallbacks, 3,009
  incomplete readbacks and 3,151 stream slices sliced again. On the final
  d64d3710 (`new2.exe`, own target dir) the same 68 processes compared
  173,152 results again, all equal (3,263 incomplete readbacks, 3,421
  stream slices sliced again).
- Every timed lane also compares its last result and its full SHA-256 with
  the CPU reference, as before.
- Minimum free RAM seen: 27.1 GiB (commit headroom 30.0 GiB), at the
  start of the second gate hold.

### Still open

- **Huge x1, one call.** A single GPU → CPU call (0.22 ms) is still behind
  MeshLib 3.2.0.29 (0.165 ms, 0.75x). The call cannot go below the resident
  round trip of 0.15-0.17 ms on this host (0.066 ms of GPU passes, the rest
  submission, fence and the Gen1 copy), and MeshLib answers in that time.
  Only the pipelined stream is ahead at Huge (0.11 ms per result, 1.5x).
- **Oblique planes.** The exact thresholds cover axis-aligned normals only.
  Any other plane keeps the general bounds, and at Giant density an ordinary
  level then has an uncertain vertex often (two of the five levels tried);
  such a slice costs about 1 ms, more than twice MeshLib. Next step: decide
  the few borderline vertices exactly on the GPU (double-f32 distance with
  error-free products and sums, certified against reassociation and FXC), or
  let the host classify only the triangles around them instead of the whole
  active list.
- **Lane order with the stream.** A resident (gpu-only) call is one
  unpipelined round trip, so the stream's time per delivered result
  (0.176 ms at Giant, 0.113 ms at Huge) is below it (0.218 and 0.167 ms).
  The call-against-call order holds in every cell (table above). The
  resident lane has no pipelined form, because the next slice overwrites
  the resident buffers.
- **New result at Giant.** With a new `SliceResult` per call the Giant call
  gains little over origin/dev in the median (the one-vector-per-segment
  contract costs about 0.1 ms of allocation, overlapped with the GPU wait
  but close to its length under load); the reused output and the stream
  are where the time goes down. A new-result `receive` allocates inside its
  emit; preparing the output before the wait would move that under the GPU
  work as `download` does.
- **Stream groups.** A stream belongs to one slicer; several members are
  received one after the other on the calling thread. That is enough while
  the GPU bounds the frame (Huge and Giant x10), but slices that are
  classified on the CPU (Medium x10) lose against `download_all`'s parallel
  finishes. A group receive would fix it.
- **f64 positions.** They are now the largest host item (about 0.05 ms of
  0.08 ms at Giant): three divisions per point. Two points per SSE2 vector
  would keep every operation and its order; not built.
- **Small and Medium** stay latency-bound (one round trip of 0.1 ms against
  a 0.011-0.17 ms CPU answer); nothing here changes that.
- **Tails.** p99 at x10 still shows multi-millisecond stalls in both builds
  on this shared host.

## Wave 13: deferred record staging (2026-11-14)

The retained change adds `slice_resident_deferred`, which copies only the
16-byte completion/count header initially. `wait_resident` waits for completion
and validates the counts; `download` stages the complete records lazily, then
uses the existing validation and exact CPU fallback. Existing `slice_resident`
remains eager and is preferable when every result must be downloaded. Check
`is_cpu_only()` before using `active_triangle_buffer()`: a CPU-only fallback
submits no GPU slice and the buffer may retain earlier indices.

This API avoids unnecessary transfer work for active-list consumers. Its
optional integer topology remains private and resident until download. It does
not expose completed, exact drawable contours. Full f64 positions, topology validation/fallback and host polyline
construction still belong to the completed `gpu-cpu` operation.

No shader change is retained. Unconditional range pruning and a version
bounded to occurrence capacity <=8192 improved isolated kernel work but did
not deliver a repeatable favorable full wall-call outcome. Both were reverted;
the original shader is byte-identical to base. The result archive preserves
all adverse trials and separates preliminary binary-literal probes from
normal Cargo-built candidate measurements.

The final eager/header and deferred/header measurements use the same verified
normal executable and identical count-completion contracts. The full-output
GPU-to-CPU implementation is identical in both configurations and serves as
an unchanged-code measurement control, not a claimed improvement. MeshLib 3.2 returns
owned EdgePoint loops, a lighter output than the full Crater SliceResult, with
its prepared AABB outside the clock. A resident-preparation/MeshLib ratio does
not establish a full slice lead; the Huge completed-output target remains unmet.

Raw distributions, frozen full-result hashes, source and executable provenance,
rejected attempts and host-phase details are in
the Wave 13 evidence (`results/2026-11-14-windows-w13-plane-slice/README.md`).
The original and post-maintenance Huge/Giant phases are retained separately;
no unfavorable original is discarded or pooled into the repeat. The host had
unrelated WSL CI, so Windows compiler inventories do not establish a globally
compiler-free host.

### Final acceptance results (completed 2026-11-15)

The accepted holds span 2026-11-14 to 2026-11-15 UTC. This heading records
the final campaign completion date, not a single measurement date for every
row; the separate hold identities and host phases remain listed below.

All eight size/copy cells completed their predeclared same-hold reversed-order
comparisons with matching full-result hashes. Huge and Giant resident preparation
mean round medians fell by 15.2–20.8%; Small x1 worsened 1.5%, and the other
Small/Medium changes are modest. This supports the explicit deferred preparation
API, not a complete-contour speedup. The existing eager API remains appropriate
when every result is downloaded.

The completed Huge x1 operation is 0.2483 ms versus MeshLib 3.2 at 0.1642 ms
(mean round medians), so the full Huge competitor target remains unmet.
Small/Medium cells also miss the requested 5x CPU median target. Huge/Giant
completed-output median CPU ratios range from 9.34x to 31.21x, but those are
existing full-path behavior, not gains from this API; tail targets are not
universally met. Full-output controls execute identical code under both settings
and include adverse changes, including +26.1% for Giant x1 and +11.7% for Medium
x10. These differences do not isolate their cause or establish an API effect.

**Unresolved tail limitation:** Small x1 deferred resident preparation has mean
round p99 0.5045 ms versus 0.3045 ms for full output. Eager controls also invert in
two of four individual rounds, versus three of four deferred rounds, including
an eager inversion before the first candidate job. Several first-call values
invert too. Universal lane ordering and improvement at every statistic are not
established; the cause remains unresolved. Earlier zero-warning audits checked
median ordering only. No selective rerun removed these outcomes.

All own native/default-limit, explicit-FXC hardware, raw-WARP and wasm gates passed.
The fresh capacity-free shared integration subsequently passed native/default
library harnesses, strict Slice native/default gates, explicit-FXC compile and
both wasm checks; see the integration evidence.
Library GPU execution provenance remains incomplete outside the strict Slice
tests. Raw WARP coverage tests the original merge shader only, not the full
slicing lifecycle.

Quantiles are computed independently for each 600/500-sample lane round and then arithmetically averaged; these are not pooled quantiles. MeshLib rows average its two bookends. The low-n CPU cell instead shows the maximum over all sampling-loop values across its rounds, never a p99 estimate.

| Case | Lane / API output | First lane call (ms) | Mean round median (ms) | Mean sustained (ms/call) | Mean round p95 (ms) | Mean round p99 / observed max (ms) | n per round | Rounds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Small x1 | CPU · full SliceResult | 0.0156 | 0.0102 | 0.0103 | 0.0110 | 0.0128 | 600 | 4 |
| Small x1 | GPU → CPU · full SliceResult | 0.1667 | 0.1093 | 0.2166 | 0.1552 | 0.3045 | 600 | 4 |
| Small x1 | GPU · resident preparation | 0.3595 | 0.0982 | 0.2051 | 0.1504 | 0.5045 | 600 | 4 |
| Small x1 | MeshLib3.2 · EdgePoint loops | 0.0437 | 0.0152 | — | 0.0217 | 0.0336 | 600 | 2 |
| Small x10 | CPU · full SliceResult | 0.1696 | 0.1085 | 0.1108 | 0.1197 | 0.1491 | 600 | 4 |
| Small x10 | GPU → CPU · full SliceResult | 0.8637 | 0.6625 | 1.3547 | 3.2081 | 15.2380 | 600 | 4 |
| Small x10 | GPU · resident preparation | 1.5815 | 0.4234 | 0.8439 | 0.6871 | 14.8961 | 600 | 4 |
| Small x10 | MeshLib3.2 · EdgePoint loops | 0.2298 | 0.1672 | — | 0.2176 | 0.2904 | 600 | 2 |
| Medium x1 | CPU · full SliceResult | 0.1905 | 0.1266 | 0.1317 | 0.1550 | 0.2006 | 600 | 4 |
| Medium x1 | GPU → CPU · full SliceResult | 0.3211 | 0.1634 | 0.3229 | 0.2370 | 5.4843 | 600 | 4 |
| Medium x1 | GPU · resident preparation | 0.3612 | 0.0939 | 0.1665 | 0.1292 | 0.3136 | 600 | 4 |
| Medium x1 | MeshLib3.2 · EdgePoint loops | 0.1870 | 0.0427 | — | 0.0685 | 0.0823 | 600 | 2 |
| Medium x10 | CPU · full SliceResult | 1.6335 | 1.2970 | 1.3399 | 1.6165 | 1.8217 | 600 | 4 |
| Medium x10 | GPU → CPU · full SliceResult | 1.1749 | 0.9122 | 1.9702 | 14.0728 | 17.2019 | 600 | 4 |
| Medium x10 | GPU · resident preparation | 26.5443 | 0.4248 | 0.8023 | 0.6760 | 14.1360 | 600 | 4 |
| Medium x10 | MeshLib3.2 · EdgePoint loops | 1.0281 | 0.5483 | — | 0.7269 | 0.8608 | 600 | 2 |
| Huge x1 | CPU · full SliceResult | 2.1658 | 2.3194 | 2.4441 | 3.3040 | 4.1905 | 600 | 4 |
| Huge x1 | GPU → CPU · full SliceResult | 0.3035 | 0.2483 | 0.5807 | 0.4197 | 15.2313 | 600 | 4 |
| Huge x1 | GPU · resident preparation | 0.6530 | 0.1570 | 0.3342 | 0.2191 | 7.1640 | 600 | 4 |
| Huge x1 | MeshLib3.2 · EdgePoint loops | 0.5823 | 0.1642 | — | 0.2495 | 0.3318 | 600 | 2 |
| Huge x10 | CPU · full SliceResult | 22.0477 | 21.8279 | 22.1468 | 26.0305 | 28.7724 | 600 | 2 |
| Huge x10 | GPU → CPU · full SliceResult | 2.8902 | 2.0467 | 4.5882 | 18.5221 | 20.2395 | 600 | 4 |
| Huge x10 | GPU · resident preparation | 2.2939 | 1.0564 | 2.2252 | 14.8572 | 18.2153 | 600 | 4 |
| Huge x10 | MeshLib3.2 · EdgePoint loops | 6.3914 | 2.2932 | — | 4.4184 | 5.9901 | 600 | 2 |
| Giant x1 | CPU · full SliceResult | 11.8091 | 10.9877 | 11.1369 | 13.2983 | 14.9314 | 600 | 4 |
| Giant x1 | GPU → CPU · full SliceResult | 0.5626 | 0.5152 | 1.2313 | 2.8880 | 16.6676 | 600 | 4 |
| Giant x1 | GPU · resident preparation | 0.7387 | 0.1993 | 0.4187 | 0.2748 | 13.9080 | 600 | 4 |
| Giant x1 | MeshLib3.2 · EdgePoint loops | 1.5852 | 0.4733 | — | 0.5951 | 0.7780 | 600 | 2 |
| Giant x10 | CPU · full SliceResult | 107.5750 | 107.4658 | 107.7011 | 114.2513 | 117.3417 (max) | 20 | 2 |
| Giant x10 | GPU → CPU · full SliceResult | 6.0481 | 3.4429 | 6.7204 | 18.3209 | 20.5058 | 500 | 4 |
| Giant x10 | GPU · resident preparation | 4.8193 | 1.7285 | 3.1360 | 15.5127 | 16.9717 | 500 | 4 |
| Giant x10 | MeshLib3.2 · EdgePoint loops | 14.5786 | 11.8845 | — | 18.2694 | 20.2489 | 500 | 2 |

Host phases are listed below. No repeated cell is pooled across phases. Ratios below divide the corresponding mean per-round summaries, not pooled distributions.

| Case | CPU / GPU → CPU (mean round median / p95 / p99) | MeshLib3.2 / GPU → CPU (mean round median / p95 / p99) |
|---|---|---|
| Small x1 | 0.09x / 0.07x / 0.04x | 0.14x / 0.14x / 0.11x |
| Small x10 | 0.16x / 0.04x / 0.01x | 0.25x / 0.07x / 0.02x |
| Medium x1 | 0.78x / 0.65x / 0.04x | 0.26x / 0.29x / 0.01x |
| Medium x10 | 1.42x / 0.11x / 0.11x | 0.60x / 0.05x / 0.05x |
| Huge x1 | 9.34x / 7.87x / 0.28x | 0.66x / 0.59x / 0.02x |
| Huge x10 | 10.66x / 1.41x / 1.42x | 1.12x / 0.24x / 0.30x |
| Giant x1 | 21.33x / 4.60x / 0.90x | 0.92x / 0.21x / 0.05x |
| Giant x10 | 31.21x / 6.24x / — | 3.45x / 1.00x / 0.99x |

Eager/deferred configuration comparison: each median/p95/p99 below is a mean of independently computed round quantiles. The full-output path executes identical code under both configurations.

| Case | Lane | Eager mean round median / p95 / p99 (ms) | Deferred mean round median / p95 / p99 (ms) | Median change |
|---|---|---:|---:|---:|
| Small x1 | GPU · resident preparation | 0.0967 / 0.1332 / 0.4276 | 0.0982 / 0.1504 / 0.5045 | +1.5% |
| Small x1 | GPU → CPU · identical-code control | 0.1179 / 0.1638 / 1.1846 | 0.1093 / 0.1552 / 0.3045 | -7.3% |
| Small x10 | GPU · resident preparation | 0.4385 / 0.7780 / 14.8346 | 0.4234 / 0.6871 / 14.8961 | -3.5% |
| Small x10 | GPU → CPU · identical-code control | 0.6625 / 3.2839 / 15.7805 | 0.6625 / 3.2081 / 15.2380 | +0.0% |
| Medium x1 | GPU · resident preparation | 0.0966 / 0.1246 / 0.1951 | 0.0939 / 0.1292 / 0.3136 | -2.8% |
| Medium x1 | GPU → CPU · identical-code control | 0.1597 / 0.2424 / 4.8245 | 0.1634 / 0.2370 / 5.4843 | +2.3% |
| Medium x10 | GPU · resident preparation | 0.4557 / 0.9331 / 15.4393 | 0.4248 / 0.6760 / 14.1360 | -6.8% |
| Medium x10 | GPU → CPU · identical-code control | 0.8164 / 11.3490 / 15.9622 | 0.9122 / 14.0728 / 17.2019 | +11.7% |
| Huge x1 | GPU · resident preparation | 0.1851 / 0.2659 / 13.6705 | 0.1570 / 0.2191 / 7.1640 | -15.2% |
| Huge x1 | GPU → CPU · identical-code control | 0.2359 / 0.3469 / 14.8164 | 0.2483 / 0.4197 / 15.2313 | +5.3% |
| Huge x10 | GPU · resident preparation | 1.2553 / 15.0935 / 18.5077 | 1.0564 / 14.8572 / 18.2153 | -15.8% |
| Huge x10 | GPU → CPU · identical-code control | 2.0303 / 18.3352 / 20.1358 | 2.0467 / 18.5221 / 20.2395 | +0.8% |
| Giant x1 | GPU · resident preparation | 0.2487 / 0.3392 / 14.8909 | 0.1993 / 0.2748 / 13.9080 | -19.9% |
| Giant x1 | GPU → CPU · identical-code control | 0.4085 / 1.0773 / 17.3723 | 0.5152 / 2.8880 / 16.6676 | +26.1% |
| Giant x10 | GPU · resident preparation | 2.1826 / 16.1320 / 18.1211 | 1.7285 / 15.5127 / 16.9717 | -20.8% |
| Giant x10 | GPU → CPU · identical-code control | 3.3822 / 17.5937 / 20.1152 | 3.4429 / 18.3209 / 20.5058 | +1.8% |

**Unresolved tail/ordering limitation:** Small x1 deferred resident preparation has mean round p99 0.5045 ms versus 0.3045 ms for full output. Eager controls also have per-round inversions (two of four rounds; deferred three of four). Several first-call values invert as well. The cause was not isolated; universal lane ordering and an improvement at every statistic are not established. Raw values are retained without selective reruns.

| Case | Host phase | Hold |
|---|---|---|
| Small x1 | post-wave13-diagnostic-links | a4-api-small |
| Small x10 | post-wave13-diagnostic-links | a4-api-small |
| Medium x1 | post-w13-compiler-links-20261115-a | a4-api-medium |
| Medium x10 | post-w13-compiler-links-20261115-a | a4-api-medium |
| Huge x1 | post-maintenance-before-ci-cap | a1-post-maintenance-api-hg-x1 |
| Huge x10 | post-ci-cpu-limit | a2-api-huge-x10 |
| Giant x1 | post-maintenance-before-ci-cap | a1-post-maintenance-api-hg-x1 |
| Giant x10 | post-w13-graph-icp-20261115-a | a3d-api-giant-x10-abba |

The first lane call is measured after device creation and mesh/slicer preparation. Those separate setup costs below are from the first deferred GPU process in each hold, not part of the operation clock.

| Case | Vertices / triangles per copy | Device creation (ms) | Mesh/slicer preparation (ms) |
|---|---:|---:|---:|
| Small x1 | 482 / 960 | 526.5178 | 41.5281 |
| Small x10 | 482 / 960 | 467.5866 | 36.0962 |
| Medium x1 | 15202 / 30400 | 474.2357 | 57.8900 |
| Medium x10 | 15202 / 30400 | 456.5490 | 115.6803 |
| Huge x1 | 261634 / 523264 | 606.1985 | 166.6087 |
| Huge x10 | 261634 / 523264 | 603.9695 | 1573.3431 |
| Giant x1 | 1325954 / 2651904 | 569.0195 | 737.4039 |
| Giant x10 | 1325954 / 2651904 | 482.9260 | 6385.3854 |


## Historical implementation and measurements

`GpuMeshDevice::prepare_plane_slicer(&asset)` + `slice_resident(&asset, plane,
options)` keeps the active list and optional integer topology on the GPU; `download()` /
`GpuResidentPlaneSlice::download_all(..)` emit exactly `slice_plane`'s
`SliceResult` to host memory (`gpu_slice.rs`, `gpu_slice_plane.wgsl`,
`gpu_slice_topology.wgsl`).

**Exactness.** The GPU estimates each vertex distance in f32 and compares it
with thresholds that include rigorous bounds for the f32 estimate and for the
CPU's own f64 rounding, so a vertex is certainly positive, certainly negative
or uncertain. Triangles with three certainly same-side vertices only add to
diagnostics counters; the others ("active") are compacted on the GPU in
ascending order.

**GPU contour topology (new).** When every active triangle is a *certain
crossing* (three certainly classified, distinct vertices), `slice_plane`
gives each one exactly one `Crossing` segment between its two sign-changing
edges, so the whole topology is integer work: the two edge occurrences per
triangle are bitonic-sorted by (a, b, id), unique keys are numbered by a
block scan (`slice_plane`'s point order), segments are ranked by (first
point, second point, triangle) (its segment order), and each point's first
occurrence in that order is recorded, which fixes the edge direction of its
f64 position. The readback carries `(a, b | forward << 31)` per point and
`(p0, p1, triangle)` per segment; the CPU only evaluates the positions with
`slice_plane`'s own f64 edge-hit expressions, allocates the records and
links the polylines. This implementation evaluates f64 positions on the CPU
in every case; WebGPU provides no native f64 scalar. Uncertain or repeated
vertices, more than 64 occurrences of one edge, or capacity overflow fall
back to the exact CPU classification of the active list (then the GPU
topology is skipped for 8 slices); below 1024 expected active triangles the
CPU path is used directly (`set_topology_min_active`). Readback records are
validated.

**First call.** Pipelines are shared per device and `prepare_plane_slicer`
runs every pass once on a plane that activates nothing, so pipeline
compilation, wgpu's lazy buffer initialization and residency are paid in
`prepare`, not by the first slice.

**Tests.** `tests/gpu_slice.rs` asserts `assert_eq!` against `slice_plane`
(planes through vertices, ulp-nudged oblique planes, coplanar grids,
open/non-manifold soups, 3..70 fins on one edge, duplicated and flipped
triangles, tolerance bands, position updates, growing/shrinking active
counts, coordinates near 1e37 and f32-subnormal, -0.0 planes, extreme
tolerances), every case also with the GPU topology forced, at adapter and
`webgpu-default` limits; `tests/gpu_slice_dx12.rs` compiles every entry point
through DX12/FXC; `tests/slice_golden.rs` pins a digest of the CPU
slice/split/multilevel/isoband output.

**Lanes** (`slice-gpu-screen SCALE COPIES SAMPLES`, deformed spheres, plane
z = 0.125): `cpu-only` = `slice_plane` per member (host result);
`gpu-only` = GPU preview, all members submitted, clock stops at the fence,
the active list, counts and topology records stay resident; `gpu-cpu` =
GPU->CPU emit, all members submitted then `download_all` into host
`SliceResult`s inside the clock, calls back to back (sustained = mean
per-call time of the back-to-back calls; calls do not overlap across frames
because each slicer holds one slice in flight). Two lane orders; GPU lanes =
worse round, CPU = better round; one-hit = first call of round 0 (the
process's first slice for `gpu-cpu`). Competitors in the same lock hold:
Trueform `tf::make_isocontours` of the plane distance field (field
computation included, TBB, mimalloc) and MeshLib `extractXYPlaneSections`
with its prepared AABB tree; both return lighter outputs (paths of points /
edge points) than the full `SliceResult`. Raw JSON:
results/2026-11-07-windows-slice.

## Results (cpu-only, gpu-only, gpu-cpu; 2026-11-07, branch gpu-w2/slice 74f8ea3e)

| Case | Triangles / segments | cpu-only one-hit, med / p95 / p99 ms | gpu-only (resident) one-hit, med / p95 / p99 ms | gpu-cpu (host SliceResult) one-hit, med / p95 / p99 ms (sustained) | Trueform one-hit, med / p95 / p99 ms | MeshLib one-hit, med / p95 / p99 ms |
|---|---|---|---|---|---|---|
| Small x1 | 960 / 92 | 0.031, 0.011 / 0.012 / 0.012 | 0.120, 0.113 / 0.155 / 0.315 | 0.631, 0.119 / 0.152 / 0.198 (0.125) | 1.363, 0.401 / 0.622 / 0.778 | 0.070, 0.020 / 0.032 / 0.048 |
| Medium x1 | 30,400 / 600 | 0.173, 0.134 / 0.139 / 0.161 | 0.124, 0.109 / 0.118 / 0.151 | 0.686, 0.183 / 0.210 / 0.325 (0.192) | 1.277, 0.532 / 0.658 / 0.834 | 0.282, 0.069 / 0.114 / 0.129 |
| Huge x1 | 523,264 / 2,630 | 2.325, 2.419 / 3.585 / 3.738 | 0.265, 0.230 / 0.285 / 0.498 | 1.016, 0.349 / 0.460 / 0.806 (0.378) | 3.802, 1.363 / 2.264 / 2.826 | 1.152, 0.541 / 0.838 / 1.291 |
| Giant x1 | 2,651,904 / 5,908 | 13.8, 13.9 / 16.0 / 16.2 | 0.494, 0.390 / 0.460 / 0.546 | 1.558, 0.860 / 1.726 / 2.147 (0.970) | 9.230, 7.952 / 17.2 / 19.2 | 3.581, 3.396 / 4.495 / 4.921 |
| Small x10 | 960 / 92 | 0.211, 0.135 / 0.209 / 0.226 | 0.524, 0.450 / 0.637 / 0.928 | 2.551, 0.778 / 1.088 / 1.196 (0.821) | 5.311, 4.283 / 10.6 / 15.1 | 0.271, 0.217 / 0.265 / 0.316 |
| Medium x10 | 30,400 / 600 | 1.797, 1.391 / 2.128 / 2.237 | 0.554, 0.452 / 0.466 / 0.485 | 2.212, 0.892 / 1.190 / 1.293 (0.945) | 9.101, 5.350 / 6.150 / 6.434 | 1.600, 0.758 / 1.231 / 2.431 |
| Huge x10 | 523,264 / 2,630 | 29.5, 24.6 / 33.0 / 33.8 | 1.580, 1.533 / 1.912 / 11.0 | 3.703, 2.371 / 3.143 / 10.9 (3.150) | 18.1, 17.2 / 19.5 / 20.1 | 10.1, 8.803 / 10.5 / 10.5 |
| Giant x10 | 2,651,904 / 5,908 | 160.4, 138.4 / 153.4 / 153.4 | 3.167, 3.465 / 6.812 / 6.812 | 42.3, 4.479 / 4.837 / 4.837 (4.559) | 71.7, 45.4 / 57.1 / 57.1 | 41.1, 36.8 / 43.0 / 43.0 |

| Case | gpu-only: CPU / GPU (one-hit, med, p95, p99) | gpu-only: Trueform / GPU | gpu-only: MeshLib / GPU | gpu-cpu: CPU / GPU | gpu-cpu: Trueform / GPU | gpu-cpu: MeshLib / GPU |
|---|---|---|---|---|---|---|
| Small x1 | 0.3x, 0.1x, 0.1x, 0.0x | 11.3x, 3.6x, 4.0x, 2.5x | 0.6x, 0.2x, 0.2x, 0.2x | 0.0x, 0.1x, 0.1x, 0.1x | 2.2x, 3.4x, 4.1x, 3.9x | 0.1x, 0.2x, 0.2x, 0.2x |
| Medium x1 | 1.4x, 1.2x, 1.2x, 1.1x | 10.3x, 4.9x, 5.6x, 5.5x | 2.3x, 0.6x, 1.0x, 0.9x | 0.3x, 0.7x, 0.7x, 0.5x | 1.9x, 2.9x, 3.1x, 2.6x | 0.4x, 0.4x, 0.5x, 0.4x |
| Huge x1 | 8.8x, 10.5x, 12.6x, 7.5x | 14.3x, 5.9x, 7.9x, 5.7x | 4.3x, 2.4x, 2.9x, 2.6x | 2.3x, 6.9x, 7.8x, 4.6x | 3.7x, 3.9x, 4.9x, 3.5x | 1.1x, 1.5x, 1.8x, 1.6x |
| Giant x1 | 28.0x, 35.6x, 34.8x, 29.7x | 18.7x, 20.4x, 37.4x, 35.1x | 7.2x, 8.7x, 9.8x, 9.0x | 8.9x, 16.2x, 9.3x, 7.6x | 5.9x, 9.2x, 10.0x, 8.9x | 2.3x, 3.9x, 2.6x, 2.3x |
| Small x10 | 0.4x, 0.3x, 0.3x, 0.2x | 10.1x, 9.5x, 16.7x, 16.3x | 0.5x, 0.5x, 0.4x, 0.3x | 0.1x, 0.2x, 0.2x, 0.2x | 2.1x, 5.5x, 9.8x, 12.7x | 0.1x, 0.3x, 0.2x, 0.3x |
| Medium x10 | 3.2x, 3.1x, 4.6x, 4.6x | 16.4x, 11.8x, 13.2x, 13.3x | 2.9x, 1.7x, 2.6x, 5.0x | 0.8x, 1.6x, 1.8x, 1.7x | 4.1x, 6.0x, 5.2x, 5.0x | 0.7x, 0.9x, 1.0x, 1.9x |
| Huge x10 | 18.7x, 16.0x, 17.3x, 3.1x | 11.5x, 11.2x, 10.2x, 1.8x | 6.4x, 5.7x, 5.5x, 1.0x | 8.0x, 10.4x, 10.5x, 3.1x | 4.9x, 7.3x, 6.2x, 1.8x | 2.7x, 3.7x, 3.4x, 1.0x |
| Giant x10 | 50.7x, 39.9x, 22.5x, 22.5x | 22.6x, 13.1x, 8.4x, 8.4x | 13.0x, 10.6x, 6.3x, 6.3x | 3.8x, 30.9x, 31.7x, 31.7x | 1.7x, 10.1x, 11.8x, 11.8x | 1.0x, 8.2x, 8.9x, 8.9x |

**Before / after (gpu-cpu = host `SliceResult`, median ms).** Wave 1
(7533e910, CPU classification of the active list at download) vs this
round, same lock hold, interleaved: Giant x1 1.46-1.85 -> 0.70-1.19,
Huge x1 0.61-0.99 -> 0.34-0.45, Giant x10 5.3-8.9 -> 3.9-4.4 (matrix
above: 0.86, 0.35, 4.48). One-hit gpu-cpu Giant x1 11-73 ms -> 1.4-2.5 ms
and Giant x10 436-465 ms -> 25-42 ms (the remaining x10 one-hit is the
GPU's cold clock ramp after the 1.4 s CPU lane; first-use costs are now
paid in `prepare_plane_slicer`, which takes about 0.9 s at Giant x1 and
7-8 s at Giant x10 including the asset uploads). The gpu-only lane got
slower (Giant x1 0.22-0.33 -> 0.39-0.43 ms, x10 1.66 -> 2.7-3.5 ms)
because the resident result now includes the sorted contour topology
(about 20 more dispatches).

## Where 5x is not reached, and why

- **gpu-cpu vs MeshLib at Giant/Huge x1 (2.3-3.9x, 1.1-1.8x).** The GPU
  part alone (classification of all 2.65M triangles plus the topology
  passes) is about 0.39 ms at Giant, and the host emit adds about 0.45 ms
  (one PCIe round trip on a Gen1 link, 118 KB of records, then f64
  positions, one `Vec` per segment as the `SliceResult` contract requires,
  and polyline linking). MeshLib's prepared AABB tree only visits the
  ~6k crossed triangles and returns lighter output (edge points). 5x would
  need the whole call under ~0.5-0.7 ms, about the GPU part alone.
- **gpu-cpu vs Trueform at Huge x1 (3.5-4.9x).** Same split at a smaller
  scale (0.23 ms GPU + about 0.12 ms emit vs 1.4 ms).
- **x10.** The emit of ten slices is a few ms (Giant x10 4.5 ms: 8.2-8.9x
  vs MeshLib, 10-12x vs Trueform, 31x vs CPU), but the one-hit is
  dominated by the GPU clock ramp after idle (reported, not hidden). Huge
  x10 gpu-cpu (2.4 ms) is 3.4-3.7x vs MeshLib and 6-7x vs Trueform; its
  p99 caught a ~11 ms stall in both GPU lanes.
- **Noise.** About ten agents shared the machine; competitor medians moved
  up to 2x between runs (MeshLib Giant x1 2.0 ms in an earlier pre-merge
  run of the same build, 3.4 ms here), so ratios near 5x are not stable.
- **Small/Medium** are latency bound: a GPU round trip is about 0.1-0.2 ms
  against a 0.01-0.2 ms CPU answer, so the CPU path (and MeshLib) win there;
  below 1024 expected active triangles the download classifies on the CPU.
- **gpu-only vs MeshLib at Huge x1 (2.4-2.9x).** The full-mesh
  classification pass costs ~0.15 ms at Huge regardless of how few
  triangles cross.
- f64 positions cannot be computed on the GPU (no f64 in WebGPU; exact
  emulation would be the sampling kernel's software binary64), so they stay
  on the CPU for every point, not only uncertain ones.

## Left to do

- Fewer topology dispatches: done in wave 10 (16-21 -> 4 dispatches, see
  the 2026-11-08 wave 10 section; Giant x1 gpu-only 0.312 -> 0.274 ms).
- `split_mesh_by_plane`, scalar contours and isobands are the split agent's.

## 2026-11-08: block-box culling of the classification (branch gpu-w9/plane-slice)

**Trace-only probe first** (plan item "4. Plane slice", one lock hold,
`SLICE_PROBE=1`, raw: probe.jsonl.txt (`results/2026-11-08-windows-plane-slice/probe.jsonl.txt`)).
`GpuPreparedPlaneSlicer::probe_pass_time` (hidden) submits the
classification passes (and optionally the topology passes) 1 and 41 times
in one submission; the difference / 40 is the per-slice GPU time, free of
the host round trip and CPU noise (best of 5):

| Case | classification GPU ms | classification + topology GPU ms | triangle blocks reaching z = 0.125 | vertex blocks reaching it | segments (= active triangles) |
|---|---|---|---|---|---|
| Medium x1 | 0.017 | 0.016 | 29 / 30 | 57 / 60 | 600 |
| Huge x1 | 0.022 (0.019 culled) | 0.105 | 474 / 511 | 473 / 1,023 | 2,630 |
| Giant x1 | 0.081 (0.053 culled) | 0.181 (0.146 culled) | 2,068 / 2,590 | 2,116 / 5,180 | 5,908 |

Findings:
- **The plan's premise is off by about 7x at Huge.** Classifying all
  523k triangles costs 0.022 ms of GPU time, not ~0.15 ms; the GPU part
  is dominated by the ~20 topology dispatches (~0.08-0.10 ms) and the
  round trip. A perfect cull (only the ~2.6k crossed triangles) could save
  at most ~0.02 ms at Huge and ~0.08 ms at Giant, so neither Huge x1 vs
  Trueform nor Giant x1 vs MeshLib can reach 5x through culling alone
  (gpu-cpu Giant x1 would need ~0.68 ms; the floor without any
  classification is ~0.77 ms here).
- **Index blocks barely cull on the screen fixture.** The deformed
  spheres are meridian-ordered, so every 1024-triangle block is a
  pole-to-pole strip that crosses any z plane: 93% (Huge) and 80% (Giant)
  of the blocks reach the plane. A real spatial BVH-leaf cull would emit
  active triangles out of ascending order and need a flag clear plus the
  ascending compaction over all blocks, which reads the same flags the
  scatter reads today; with at most 0.08 ms to win it was not built.

**Kept: block-box culling inside the existing passes** (all three lanes
benefit, no extra dispatch in steady state). `prepare_plane_slicer` stores
the box of every 256-vertex and 1024-triangle block (`vertex_bounds`,
`triangle_bounds`). `classify_vertices` labels a whole vertex block, and
`classify_triangles` counts a whole triangle block, without reading
positions, triangles or vertex states when the block's box is certainly
on one side; `scatter` skips blocks with no active triangle (no flag
reads). Positions updated before every slice never pay for boxes: the
boxes are rebuilt (in the same submission) only on the second slice of a
positions generation; the first slice of a new generation classifies every
block as before.

**Exactness.** The box corner that maximizes (minimizes) the f64 distance
is chosen from the signs of the f64 normal; its f32 estimate is compared
with the unchanged certified thresholds. Those thresholds bound the f32
estimate's error and the CPU's f64 rounding for *every* point with
coordinates up to the asset's referenced magnitude, and pass through the
exact `n.p`, which is maximized (minimized) over the box at that corner;
so a box below `negative` proves every vertex in it has CPU distance
< -tolerance (the same proof as the per-vertex test, now monotone over
the box). Boxes are clamped to [-magnitude, magnitude] (they still contain
every referenced vertex; far unreferenced vertices cannot break the error
bound), and culling is disabled for a generation with any non-finite
coordinate (NaN in a min/max reduction could drop values). Every vertex
still receives exactly one label per slice, so the topology passes see
consistent states. Subnormal flushing is inside the thresholds' absolute
term (2^-110 vs at most a few 2^-126 of flushed corner coordinates).
Tests: `gpu_plane_slice_block_cull_matches_cpu` (new) asserts `assert_eq!`
against `slice_plane` for a 96x64 sphere and the same sphere with far
unreferenced vertices, planes across the strips, through vertices,
oblique with negative components, a normal component of 1e-30, three
tolerances, with culling on and off and the topology forced on and off,
and moving positions (first slice uncull, then rebuild, then cull); all 8
`tests/gpu_slice.rs` tests pass natively and with
`CRATER_GPU_LIMITS=webgpu-default`; `gpu_slice_dx12` compiles the two
new entry points through FXC; every screen lane checks its last result
against `slice_plane`.

**Before / after** (same lock holds, base a84dcc24 `base.exe` vs this
branch `cull.exe`, interleaved base, cull, base, cull; lanes gpu-only and
gpu-cpu in both orders per process; median = mean of the 4 lane-round
medians with their range, p95 / p99 = median of the 4 rounds; one-hit =
first call of the first process. x1: 600 samples per round; x10: 100
(Giant) / 200 (Huge) samples, so x10 p99 is the max / second largest.
The machine ran at 91-100% CPU load from other agents (the load gate
never passed; holds were short instead). Ratios use the 2026-11-07
cpu-only, MeshLib and Trueform medians above (same fixtures; competitors
not re-run). Raw: results/2026-11-08-windows-plane-slice.

| Case | Lane | Build | one-hit, median (range) / p95 / p99 ms | CPU / GPU | MeshLib / GPU | Trueform / GPU |
|---|---|---|---|---|---|---|
| Giant x1 | gpu-only | base | 1.001, 0.376 (0.341-0.394) / 0.470 / 0.617 | 36.9x | 9.0x | 21.1x |
| Giant x1 | gpu-only | cull | 1.366, 0.340 (0.319-0.354) / 0.412 / 0.557 | 40.8x | 10.0x | 23.4x |
| Giant x1 | gpu-cpu | base | 0.952, 0.903 (0.773-1.097) / 1.401 / 2.113 | 15.4x | 3.8x | 8.8x |
| Giant x1 | gpu-cpu | cull | 1.040, 0.849 (0.788-0.909) / 1.370 / 3.030 | 16.4x | 4.0x | 9.4x |
| Huge x1 | gpu-only | base | 0.527, 0.235 (0.224-0.250) / 0.281 / 0.370 | 10.3x | 2.3x | 5.8x |
| Huge x1 | gpu-only | cull | 0.991, 0.243 (0.235-0.255) / 0.322 / 0.421 | 9.9x | 2.2x | 5.6x |
| Huge x1 | gpu-cpu | base | 0.360, 0.347 (0.320-0.401) / 0.447 / 0.679 | 7.0x | 1.6x | 3.9x |
| Huge x1 | gpu-cpu | cull | 0.463, 0.349 (0.323-0.422) / 0.457 / 0.667 | 6.9x | 1.5x | 3.9x |
| Giant x10 | gpu-only | base | 4.151, 2.703 (2.686-2.727) / 2.934 / 3.793 | 51.2x | 13.6x | 16.8x |
| Giant x10 | gpu-only | cull | 3.260, 2.442 (2.411-2.461) / 2.772 / 3.354 | 56.7x | 15.1x | 18.6x |
| Giant x10 | gpu-cpu | base | 4.525, 4.264 (3.952-4.759) / 6.738 / 10.675 | 32.5x | 8.6x | 10.6x |
| Giant x10 | gpu-cpu | cull | 4.679, 3.806 (3.640-4.031) / 4.680 / 6.163 | 36.4x | 9.7x | 11.9x |
| Huge x10 | gpu-only | base | 3.100, 1.514 (1.505-1.526) / 2.257 / 4.226 | 16.3x | 5.8x | 11.4x |
| Huge x10 | gpu-only | cull | 3.248, 1.485 (1.473-1.502) / 1.770 / 2.881 | 16.6x | 5.9x | 11.6x |
| Huge x10 | gpu-cpu | base | 2.753, 2.550 (2.321-2.736) / 7.018 / 15.542 | 9.6x | 3.5x | 6.7x |
| Huge x10 | gpu-cpu | cull | 8.046, 2.177 (2.064-2.333) / 3.188 / 4.061 | 11.3x | 4.0x | 7.9x |

- **Giant: a clear win in both copies.** x1 gpu-only -0.036 ms (-9.5%,
  every lane-round median lower), x10 gpu-only -0.26 ms (-9.7%, 4/4) and
  x10 gpu-cpu -0.46 ms (-10.7%, 4/4); x1 gpu-cpu -0.05 ms (within noise
  on its own, consistent with the probe's 0.035 ms GPU saving).
- **Huge: neutral** (x1 medians within +-0.01 ms; the x10 gpu-cpu
  improvement is mostly base noise, and the 8.0 ms cull one-hit there is
  a stall, the second process's one-hit was 2.1 ms).
- **Still short of 5x:** gpu-cpu vs MeshLib at Giant x1 (4.0x) and Huge
  x1 (1.5x), gpu-only vs MeshLib at Huge x1 (2.2x), gpu-cpu vs Trueform at
  Huge x1 (3.9x). The remaining GPU time is the topology passes (~0.1 ms)
  and the PCIe Gen1 round trip; the host emit (f64 positions, one `Vec`
  per segment, polyline linking) is ~0.45 ms at Giant.

**Rejected / not built.**
- BVH-leaf culling of the classification (the plan's hypothesis): the
  probe bounds its gain at ~0.02 ms (Huge) / ~0.08 ms (Giant) of GPU time
  before traversal costs, while it would break the ascending active order
  and need flag clears; not worth the risk.
- Next step instead: fewer topology dispatches (radix-4 bitonic steps,
  fused mark/scan), which is where ~0.1 ms of the GPU part goes.

## 2026-11-08 (wave 10): contour topology in 4 dispatches (branch gpu-w10/plane-slice)

**Change.** The GPU contour topology (`gpu_slice_topology.wgsl`) went
from 16 (Huge, 8192 occurrences) / 21 (Giant, 16384) dispatches to 4:

| Before (wave 9) | After (wave 10) |
|---|---|
| `topo_occurrences` | fused into `sort_local` (each workgroup builds the records of its 512 slots in shared memory) |
| `sort_local` + 9 / 14 `sort_global`/`sort_merge` bitonic steps | `sort_local` (every 1024-run ascending) + one `sort_merge_runs` per 16-fold run growth: every occurrence finds its merged position by binary searches in the other 15 runs of its group (stable 16-way merge by rank, ping-pong buffers). One merge up to 16,384 occurrences (8,192 active triangles), two up to 262,144, three up to the 4M cap |
| `topo_mark` + `topo_scan_blocks` | the last merge adds each occurrence's point flags (new key: its merged predecessor, the largest of the per-run predecessors, has another key; smaller endpoint) to its 1024-block counter with one atomic; `topo_points` reduces the previous blocks' counters per workgroup instead of a single-workgroup block scan |
| `topo_segments` + `topo_point_records` (per-point `atomicMax` of the first occurrence) | `topo_segments` also writes the records of points 2i and 2i+1: each point scans its own run (at most 64 occurrences, else the existing long-run fallback) for the segment with the smallest (first point, second point, slot), which is its first occurrence in `slice_plane`'s segment order; the edge direction travels in bit 30 of the occurrence id (ids are below 2^22), so the pass needs no triangles or vertex states (7 storage bindings, within the WebGPU default of 8) |

The per-point atomics array (4 + capacity words, cleared every slice) is
now 4 words; the second occurrence buffer adds capacity x 16 bytes (at
most 64 MiB at the 4M cap, below the 128 MiB binding limit that the
existing capacity check enforces). Classification, the active list, the
readback format and every fallback (uncertain or repeated vertices,
overflow, runs over 64) are unchanged.

**Exactness.** Integer-only work; the numbering is a pure function of the
sorted keys, and the order inside a run of equal keys (which the id's
flag bits may change) does not enter any output: point numbers, run
starts, "smaller endpoints before" and segment ranks only use run
boundaries and full-run scans. Tests: all 9 `tests/gpu_slice.rs` tests
assert `assert_eq!` against `slice_plane` natively and with
`CRATER_GPU_LIMITS=webgpu-default`; the new
`gpu_plane_slice_topology_merges_match_cpu` slices wavy height fields of
7k-980k triangles (heights snapped to 2^-10, planes at odd multiples of
2^-11, so no vertex is uncertain) and asserts that the GPU topology itself
produced the result (`used_gpu_topology`, hidden) for one- and two-merge
capacities (largest active count above 8,192); `gpu_slice_dx12` compiles
the 4 new entry points through FXC; every screen lane checks its last
result against `slice_plane`.

**Probe** (`SLICE_PROBE=1`, GPU time per slice from 41 vs 1 repeats in one
submission, best of 5; raw: wave10/probe-hold1.jsonl.txt (`results/2026-11-08-windows-plane-slice/wave10/probe-hold1.jsonl.txt`)):

| Case | classification ms | classification + topology ms, base (9bd7a8b0) | same, wave 10 | topology alone, base -> wave 10 |
|---|---|---|---|---|
| Huge x1 (2,630 active) | 0.020 | 0.094 | 0.069 | 0.074 -> 0.049 ms (-34%) |
| Giant x1 (5,908 active) | 0.051 | 0.138 | 0.115 | 0.087 -> 0.064 ms (-27%) |

(A second hold repeated it: Huge 0.094 -> 0.069, Giant 0.130 -> 0.107.)
Medium (600 active) and Small stay below `TOPOLOGY_MIN_ACTIVE` = 1024
and never run the topology: their path is unchanged.

**Before / after** (same lock holds, base 9bd7a8b0 `base.exe` vs this
branch `new1.exe`, interleaved base, new, base, new per scale; each
process runs gpu-only and gpu-cpu in both orders; median = mean of the
lane-round medians (range), p95 / p99 = median of the rounds, one-hit =
first call of the first process. x1: 600 samples per round; x10: 500
(Small/Medium, one process each, same code path in both builds), 200
(Huge), 100 (Giant, four processes each over two holds), so x10 p99 of
Huge/Giant is the 2nd / 1st largest sample. MeshLib
(`extractXYPlaneSections`, prepared AABB tree) and Trueform
(`make_isocontours`) re-ran in the same holds on the same fixtures;
cpu-only x1 was measured in a later hold (300 samples), cpu-only x10 is
from 2026-11-07 (CPU code unchanged). CPU load before the holds was
43-84%. Raw:
results/2026-11-08-windows-plane-slice/wave10.

| Case | Lane | Build | one-hit, median (range) / p95 / p99 ms | CPU / GPU | MeshLib / GPU | Trueform / GPU |
|---|---|---|---|---|---|---|
| Giant x1 | gpu-only | base | 0.843, 0.312 (0.295-0.329) / 0.368 / 0.469 | 33.1x | 5.2x | 10.7x |
| Giant x1 | gpu-only | w10 | 0.758, 0.274 (0.269-0.287) / 0.321 / 0.408 | 37.6x | 6.0x | 12.2x |
| Giant x1 | gpu-cpu | base | 1.003, 0.732 (0.693-0.789) / 0.967 / 1.177 | 14.1x | 2.2x | 4.6x |
| Giant x1 | gpu-cpu | w10 | 0.679, 0.704 (0.669-0.733) / 0.909 / 1.090 | 14.6x | 2.3x | 4.7x |
| Huge x1 | gpu-only | base | 0.560, 0.225 (0.215-0.250) / 0.272 / 0.322 | 13.9x | 3.1x | 6.0x |
| Huge x1 | gpu-only | w10 | 0.648, 0.204 (0.188-0.217) / 0.261 / 0.388 | 15.3x | 3.4x | 6.6x |
| Huge x1 | gpu-cpu | base | 0.357, 0.328 (0.308-0.351) / 0.411 / 0.534 | 9.5x | 2.1x | 4.1x |
| Huge x1 | gpu-cpu | w10 | 0.408, 0.302 (0.285-0.347) / 0.390 / 0.502 | 10.3x | 2.3x | 4.5x |
| Medium x1 | gpu-only | base | 0.419, 0.119 (0.107-0.133) / 0.174 / 0.259 | 1.1x | 0.5x | 4.0x |
| Medium x1 | gpu-only | w10 | 0.314, 0.121 (0.116-0.128) / 0.163 / 0.248 | 1.1x | 0.5x | 3.9x |
| Medium x1 | gpu-cpu | base | 0.261, 0.198 (0.175-0.223) / 0.269 / 0.397 | 0.7x | 0.3x | 2.4x |
| Medium x1 | gpu-cpu | w10 | 0.303, 0.198 (0.186-0.220) / 0.270 / 0.413 | 0.7x | 0.3x | 2.4x |
| Small x1 | gpu-only | base | 0.295, 0.117 (0.098-0.138) / 0.169 / 0.247 | 0.1x | 0.2x | 2.4x |
| Small x1 | gpu-only | w10 | 0.370, 0.111 (0.102-0.126) / 0.134 / 0.188 | 0.1x | 0.2x | 2.6x |
| Small x1 | gpu-cpu | base | 0.182, 0.139 (0.121-0.182) / 0.166 / 0.274 | 0.1x | 0.1x | 2.1x |
| Small x1 | gpu-cpu | w10 | 0.153, 0.117 (0.109-0.129) / 0.139 / 0.201 | 0.1x | 0.2x | 2.4x |
| Giant x10 | gpu-only | base | 3.073, 2.373 (2.343-2.392) / 2.472 / 2.568 | 58.3x | 9.5x | 13.2x |
| Giant x10 | gpu-only | w10 | 3.188, 2.506 (2.201-4.478) / 2.295 / 2.423 | 55.2x | 9.0x | 12.5x |
| Giant x10 | gpu-cpu | base | 4.952, 3.478 (3.162-3.671) / 3.939 / 4.342 | 39.8x | 6.5x | 9.0x |
| Giant x10 | gpu-cpu | w10 | 4.629, 3.305 (2.996-4.119) / 3.874 / 4.381 | 41.9x | 6.8x | 9.5x |
| Huge x10 | gpu-only | base | 2.205, 1.665 (1.439-2.217) / 2.677 / 3.447 | 14.8x | 3.0x | 6.7x |
| Huge x10 | gpu-only | w10 | 2.167, 1.260 (1.240-1.298) / 1.313 / 1.727 | 19.5x | 3.9x | 8.9x |
| Huge x10 | gpu-cpu | base | 2.655, 2.332 (2.003-2.690) / 4.557 / 9.291 | 10.5x | 2.1x | 4.8x |
| Huge x10 | gpu-cpu | w10 | 2.330, 1.805 (1.790-1.820) / 2.083 / 2.454 | 13.6x | 2.7x | 6.2x |
| Medium x10 | gpu-only | base | 1.495, 0.458 (0.454-0.462) / 0.589 / 1.044 | 3.0x | 2.0x | 11.6x |
| Medium x10 | gpu-only | w10 | 1.669, 0.461 (0.459-0.463) / 0.688 / 1.033 | 3.0x | 2.0x | 11.6x |
| Medium x10 | gpu-cpu | base | 1.309, 0.880 (0.868-0.893) / 1.406 / 1.928 | 1.6x | 1.0x | 6.1x |
| Medium x10 | gpu-cpu | w10 | 1.285, 0.976 (0.972-0.980) / 1.495 / 3.800 | 1.4x | 0.9x | 5.5x |
| Small x10 | gpu-only | base | 1.656, 0.458 (0.449-0.468) / 0.786 / 1.067 | 0.3x | 0.5x | 5.8x |
| Small x10 | gpu-only | w10 | 1.275, 0.443 (0.438-0.449) / 0.534 / 1.099 | 0.3x | 0.5x | 6.0x |
| Small x10 | gpu-cpu | base | 0.838, 0.699 (0.640-0.758) / 1.325 / 3.874 | 0.2x | 0.3x | 3.8x |
| Small x10 | gpu-cpu | w10 | 0.901, 0.722 (0.675-0.769) / 1.185 / 2.239 | 0.2x | 0.3x | 3.7x |

Same-hold references (one-hit, median / p95 / p99 ms): cpu-only x1 Small
0.017, 0.014 / 0.015 / 0.016; Medium 0.170, 0.132 / 0.206 / 0.306; Huge
2.043, 3.116 / 4.855 / 6.107; Giant 13.9, 10.3 / 13.1 / 15.7. Medians:
MeshLib x1 Small 0.020, Medium 0.063, Huge 0.695, Giant 1.634; x10 0.207,
0.920, 4.920, 22.5. Trueform x1 0.285, 0.476, 1.354, 3.338; x10 2.643,
5.327, 11.2, 31.3 (full rows in `wave10/summary-rows.txt`).

- **Kept: Huge and Giant gain in both GPU lanes.** gpu-only Huge x1
  -9% (0.225 -> 0.204), Giant x1 -12% (0.312 -> 0.274, every lane-round
  median lower), Huge x10 -24% (1.665 -> 1.260; base had stalls, but all
  four w10 lane-round medians are below all four base ones), Giant x10:
  7 of 8 w10 lane-round medians are 2.20-2.30 vs 2.34-2.39 for base (-6%;
  one w10 round stalled at 4.48, which lifts the mean). gpu-cpu Huge x1
  -8%, Huge x10 -23%, Giant x10 -5%, Giant x1 -4% (within its range).
- **Small/Medium unchanged by construction** (below 1024 active the
  topology does not run); their differences above are noise between
  identical code paths (Medium x10 gpu-cpu 0.88 vs 0.98 with one process
  per build).
- **Still short of 5x:** gpu-cpu vs MeshLib at Giant x1 (2.3x), Huge x1
  (2.3x) and Huge x10 (2.7x) (Giant x10 6.8x passes); gpu-only vs MeshLib
  at Huge (3.4x / 3.9x); gpu-cpu vs Trueform at Huge x1 / Giant x1 (4.5x
  / 4.7x, close). Small/Medium stay latency bound (a submit + fence round
  trip of ~0.1 ms against a 0.014-0.13 ms CPU answer and MeshLib's
  0.02-0.06 ms). The GPU work left at Giant x1 is ~0.115 ms of passes
  (0.05 classification, 0.064 topology, mostly the 55-step shared-memory
  bitonic sort and the merge's dependent binary searches); the rest of
  the 0.27 ms gpu-only call is submission and fence latency, and gpu-cpu
  adds the Gen1 readback and the f64 host emit (~0.4 ms at Giant).

**Rejected (measured, reverted).**
- Interleaving the merge's 15 binary searches (one `counts: array<u32,
  16>` advanced width by width, so the loads of one width are
  independent): slower on the probe, Huge topology + classification
  0.069 -> 0.083 ms, Giant 0.107 -> 0.130 ms (same hold,
  probe-hold2-interleaved-merge.jsonl.txt (`results/2026-11-08-windows-plane-slice/wave10/probe-hold2-interleaved-merge.jsonl.txt`));
  the dynamically indexed array most likely lives in local memory.
- Not tried for lack of time: removing `scan_blocks` from the
  classification the same way (scatter reducing the previous block
  counts itself; one dispatch less, ~5 us), a 256-wide local sort plus a
  second merge level, and a one-dispatch Small/Medium path (the probe
  puts their whole classification at 0.012 ms of GPU time, so a single
  dispatch cannot move a ~0.1 ms latency-bound call).

## 2026-11-09 (wave 12): no block-scan pass, leaner GPU->CPU emit (branch gpu-w12/plane-slice)

**Changes** (base: `facenormals-group-tmp` 6141a9e9; commits b523e819 and
7c484b9c):

| Area | Before (wave 10/11) | After (wave 12) |
|---|---|---|
| Classification (`gpu_slice_plane.wgsl`) | `classify_triangles`, a single-workgroup `scan_blocks` over all 1024-triangle block counts, `scatter` | `classify_triangles` stores raw block counts; `scatter` of a block with active triangles reduces the earlier blocks' counts itself (one pair scan: earlier-block sums and its own flags), the last block stores the total; blocks without active triangles skip both. One dispatch less (3 classification passes); readback, topology input and every fallback unchanged |
| Topology readback (`gpu_slice.rs`) | mapped range copied to a word vector, then point / segment vectors copied out of it | point and segment records copied straight out of the mapped range (one copy instead of two) |
| Segment `source_triangles` | one `vec![triangle]` allocated per segment during the finish (5,908 at Giant: ~0.09 ms) | a single-slice download allocates the empty vectors (previous slice's active count) right after submission, while the GPU runs; the finish only pushes the triangle. Batches (`download_all` of several slices) keep allocating inside their parallel finishes (see rejected ideas) |
| Thread pool | `download_all` always went through `into_par_iter` (a pool hop even for one slice); positions and segments in parallel from 4,096 points | one slice finishes on the calling thread; below 4,096 points everything is serial; from 4,096 to 32,767 one pool thread evaluates the f64 positions while the calling thread builds the segments and links the polylines; from 32,768 the old parallel split |
| Polyline linking (`slice.rs`, also used by the CPU `slice_plane`) | `SmallVec` incidence per point, per-point sort, junction scan, trail walk | when every point has exactly two incident segments (closed contours, the usual case): flat `[u32; 2]` incidence filled in segment order (already ascending) and the same `walk_trail`; anything else takes the unchanged general path |

Host emit at Giant x1 (5,908 points / segments, `slice_plane_from_topology`
alone, 400 calls, median;
emit-timing-2.log (`results/2026-11-09-windows-w12-plane-slice/emit-timing-2.log.txt`)):
positions 0.044 ms serial vs 0.073-0.079 ms parallel; segments 0.091 ms with
per-segment allocation vs 0.046 ms from pre-allocated vectors; linking
0.069 -> 0.029 ms with the closed-contour path; whole finish 0.19-0.20 ms ->
0.12 ms (before the position/segment split onto two threads).

**Exactness.** The classification still compacts the same ascending active
list (the scatter rank is the same exclusive prefix of block counts, now
reduced per block instead of by a separate pass); the topology passes are
unchanged. The emit evaluates the same f64 expressions; pooled vectors hold
exactly one triangle (`Vec` equality ignores capacity); the closed-contour
linking calls the same `walk_trail` with the same starts (the smaller
endpoint of each first unvisited segment, in segment order) and the same
final sort, and returns no junctions, which is what the general path
returns when all degrees are two. New unit test
`closed_contour_fast_path_matches_the_general_linking` compares the fast
path with the general path on scrambled multi-cycle inputs (including a
1-segment self loop and a 2-segment cycle) and checks the degree fallbacks.
Gates (all on b523e819; the slice tests and wasm checks again on 7c484b9c):
`tests/gpu_slice.rs` 9/9 natively and with
`CRATER_GPU_LIMITS=webgpu-default` (every case asserts `assert_eq!`
against `slice_plane`, including one- and two-merge GPU topologies),
`tests/gpu_slice_dx12.rs` (FXC compiles the 3 classification and 4 topology
entry points, 41 s), `tests/mesh_slice.rs` 17/17, `tests/slice_golden.rs`
(CPU output digest unchanged), `cargo test --release -p crater-mesh --lib`
578 passed, `cargo check -p crater-wasm --target wasm32-unknown-unknown`
and `cargo check --release -p crater-mesh --features gpu --target
wasm32-unknown-unknown` clean. Every screen lane checks its last result
against `slice_plane`. No new size arithmetic beyond the pre-allocation
count (the previous active count, capped at 2^21).

**GPU probe** (`SLICE_PROBE=1`, per-slice GPU time from 41 vs 1 repeats in
one submission, best of 5, same hold h1; raw `h1-out.txt`):

| Case | classification ms, base -> w12 | classification + topology ms, base -> w12 |
|---|---|---|
| Huge x1 (2,630 active) | 0.0197 -> 0.0173 | 0.0682 -> 0.0654 |
| Giant x1 (5,908 active) | 0.0494 -> 0.0468 | 0.1119 -> 0.1086 |

Dropping `scan_blocks` saves ~2.5 us of GPU time per slice (one dispatch
and its barrier); the end-to-end gains below come from the host emit.

**Before / after** (same lock holds, base 6141a9e9 vs wave 12, interleaved
base, w12, base, w12 per scale; each process runs gpu-only and gpu-cpu in
both orders; median = mean of the lane-round medians (range), p95 / p99 =
median of the lane-rounds, one-hit = first call of the first process. x1:
holds f1 + f5, 600 samples per lane-round (p99 is the 6th largest of 600),
8 lane-rounds per row. x10 Huge/Giant: hold h6 (base vs the final commit,
200 / 100 samples, so p99 is the 2nd / 1st largest: "max"). x10
Small/Medium: hold f2 (500 samples; b523e819 and the final commit run the
same code there, the topology does not run below 1,024 active triangles).
MeshLib (`extractXYPlaneSections`, prepared AABB tree) and Trueform
(`make_isocontours`) re-ran in the f1 / f5 / f2 holds on the same fixtures
(x1: mean of the two holds' medians). cpu-only x1 in hold f3 (300 samples,
both builds; the closed-contour linking also serves `slice_plane`, the CPU
times did not move beyond noise: Giant 10.10 -> 9.90 ms, Huge 2.06 -> 2.17
ms); cpu-only x10 is from 2026-11-07. Host load (30-s mean before each
hold) was 36-76%: about eight agents shared the machine, so single rounds
are noisy (one-hit and p99 especially); a disturbed repeat hold (f4, p95 of
several ms in both builds) is kept in the raw data but not in the table.
Raw: results/2026-11-09-windows-w12-plane-slice
(`agg-final.txt`, `agg-x10.txt`, `scripts/agg.py.txt`). Ratios: median vs
median; the MeshLib column also gives p95 vs p95 and p99 vs p99.

| Case | Lane | Build | one-hit, median (range) / p95 / p99 ms | CPU / GPU (median) | MeshLib / GPU (median / p95 / p99) | Trueform / GPU (median) |
|---|---|---|---|---|---|---|
| Giant x1 | gpu-only | base | 1.332, 0.270 (0.253-0.286) / 0.333 / 0.478 | 36.6x | 5.6x / 8.4x / 8.4x | 11.8x |
| Giant x1 | gpu-only | w12 | 1.130, 0.264 (0.251-0.300) / 0.299 / 0.438 | 37.5x | 5.8x / 9.3x / 9.1x | 12.1x |
| Giant x1 | gpu-cpu | base | 0.700, 0.668 (0.580-0.809) / 0.915 / 1.152 | 14.8x | 2.3x / 3.0x / 3.5x | 4.8x |
| Giant x1 | gpu-cpu | w12 | 0.791, 0.457 (0.350-0.554) / 0.757 / 1.037 | 21.6x | 3.3x / 3.7x / 3.9x | 7.0x |
| Huge x1 | gpu-only | base | 0.501, 0.193 (0.177-0.216) / 0.227 / 0.356 | 11.2x | 2.1x / 2.2x / 1.8x | 5.8x |
| Huge x1 | gpu-only | w12 | 0.435, 0.201 (0.174-0.330) / 0.221 / 0.341 | 10.8x | 2.0x / 2.2x / 1.9x | 5.5x |
| Huge x1 | gpu-cpu | base | 0.354, 0.289 (0.269-0.295) / 0.357 / 0.487 | 7.5x | 1.4x / 1.4x / 1.3x | 3.9x |
| Huge x1 | gpu-cpu | w12 | 0.526, 0.245 (0.227-0.289) / 0.350 / 0.503 | 8.8x | 1.6x / 1.4x / 1.3x | 4.6x |
| Medium x1 | gpu-only | base | 0.299, 0.107 (0.098-0.114) / 0.128 / 0.205 | 1.2x | 0.6x / 0.9x / 0.9x | 5.0x |
| Medium x1 | gpu-only | w12 | 0.254, 0.100 (0.095-0.102) / 0.123 / 0.155 | 1.3x | 0.7x / 0.9x / 1.2x | 5.4x |
| Medium x1 | gpu-cpu | base | 0.220, 0.180 (0.172-0.192) / 0.240 / 0.360 | 0.7x | 0.4x / 0.5x / 0.5x | 3.0x |
| Medium x1 | gpu-cpu | w12 | 0.270, 0.172 (0.164-0.188) / 0.241 / 0.472 | 0.7x | 0.4x / 0.5x / 0.4x | 3.1x |
| Small x1 | gpu-only | base | 0.327, 0.103 (0.099-0.109) / 0.117 / 0.160 | 0.1x | 0.2x / 0.2x / 0.2x | 2.5x |
| Small x1 | gpu-only | w12 | 0.277, 0.112 (0.096-0.146) / 0.143 / 0.284 | 0.1x | 0.2x / 0.2x / 0.1x | 2.3x |
| Small x1 | gpu-cpu | base | 0.159, 0.123 (0.108-0.162) / 0.132 / 0.186 | 0.1x | 0.2x / 0.2x / 0.2x | 2.1x |
| Small x1 | gpu-cpu | w12 | 0.158, 0.121 (0.108-0.145) / 0.144 / 0.210 | 0.1x | 0.2x / 0.2x / 0.2x | 2.1x |
| Giant x10 | gpu-only | base | 3.014, 2.205 (2.186-2.224) / 2.239 / 2.323 (max) | 62.8x | 10.8x / 12.3x / 12.5x | 15.0x |
| Giant x10 | gpu-only | w12 | 3.007, 2.171 (2.167-2.174) / 2.209 / 2.787 (max) | 63.7x | 10.9x / 12.5x / 10.4x | 15.2x |
| Giant x10 | gpu-cpu | base | 3.970, 2.989 (2.974-3.004) / 3.446 / 3.964 (max) | 46.3x | 7.9x / 8.0x / 7.3x | 11.0x |
| Giant x10 | gpu-cpu | w12 | 3.693, 2.897 (2.894-2.899) / 3.301 / 3.677 (max) | 47.8x | 8.2x / 8.3x / 7.9x | 11.4x |
| Huge x10 | gpu-only | base | 2.691, 1.237 (1.235-1.239) / 1.285 / 1.434 (2nd largest) | 19.9x | 4.6x / 7.6x / 9.9x | 8.8x |
| Huge x10 | gpu-only | w12 | 1.883, 1.208 (1.206-1.210) / 1.252 / 1.366 (2nd largest) | 20.4x | 4.7x / 7.8x / 10.4x | 9.0x |
| Huge x10 | gpu-cpu | base | 1.982, 1.770 (1.760-1.780) / 2.021 / 2.483 (2nd largest) | 13.9x | 3.2x / 4.9x / 5.7x | 6.1x |
| Huge x10 | gpu-cpu | w12 | 2.045, 1.699 (1.696-1.702) / 1.956 / 2.256 (2nd largest) | 14.5x | 3.3x / 5.0x / 6.3x | 6.4x |
| Medium x10 | gpu-only | base | 1.906, 0.454 (0.453-0.455) / 0.487 / 0.646 | 3.1x | 1.7x / 2.2x / 2.3x | 11.2x |
| Medium x10 | gpu-only | w12 | 1.837, 0.441 (0.430-0.452) / 0.657 / 1.087 | 3.2x | 1.8x / 1.6x / 1.3x | 11.6x |
| Medium x10 | gpu-cpu | base | 1.241, 0.907 (0.882-0.933) / 1.460 / 2.147 | 1.5x | 0.9x / 0.7x / 0.7x | 5.6x |
| Medium x10 | gpu-cpu | w12 | 1.519, 0.863 (0.825-0.902) / 1.379 / 2.159 | 1.6x | 0.9x / 0.8x / 0.7x | 5.9x |
| Small x10 | gpu-only | base | 1.188, 0.442 (0.440-0.445) / 0.597 / 0.973 | 0.3x | 0.5x / 0.4x / 0.5x | 6.0x |
| Small x10 | gpu-only | w12 | 1.536, 0.432 (0.430-0.433) / 0.564 / 1.600 | 0.3x | 0.5x / 0.4x / 0.3x | 6.1x |
| Small x10 | gpu-cpu | base | 0.782, 0.638 (0.629-0.646) / 0.973 / 1.356 | 0.2x | 0.3x / 0.3x / 0.4x | 4.1x |
| Small x10 | gpu-cpu | w12 | 0.763, 0.670 (0.666-0.674) / 1.094 / 1.697 | 0.2x | 0.3x / 0.2x / 0.3x | 3.9x |

Same-hold references (one-hit, median / p95 / p99 ms): cpu-only x1 (w12
build, hold f3) Small 0.018, 0.011 / 0.011 / 0.015; Medium 0.172, 0.128 /
0.133 / 0.153; Huge 2.180, 2.170 / 3.114 / 3.583; Giant 10.0, 9.90 / 11.5 /
13.7. MeshLib x1 (median / p95 / p99, f1 + f5) Small 0.019 / 0.025 /
0.036, Medium 0.066 / 0.115 / 0.191, Huge 0.403 / 0.492 / 0.633, Giant
1.516 / 2.790 / 3.998; x10 medians (f2) 0.200, 0.792, 5.630, 23.76.
Trueform x1 medians 0.257, 0.540, 1.118, 3.188; x10 2.640, 5.095, 10.84,
32.99. MeshLib's Huge x1 median (0.40 ms) is lower than in wave 10 (0.695
ms), which lowers the Huge ratios against it independently of this change.
Earlier same-hold A/Bs of Giant / Huge x1 (h1, h2; 57-78% load) gave
gpu-cpu Giant 0.57-0.69 -> 0.33-0.49 ms and Huge 0.27-0.30 -> 0.23-0.25 ms,
gpu-only unchanged within 0.02 ms.

- **Kept:** gpu-cpu Giant x1 -32% (0.668 -> 0.457 ms median; p95 -17%,
  p99 -10%), Huge x1 -15% (0.289 -> 0.245), Giant x10 -3% (2.989 -> 2.897),
  Huge x10 -4% (1.770 -> 1.699), Medium x1 -4%; gpu-only within noise
  (Giant x1 0.270 -> 0.264, Giant x10 2.205 -> 2.171, Huge x10 1.237 ->
  1.208, Medium x1 0.107 -> 0.100); Small unchanged (latency bound).
- **vs MeshLib** (scorecard row 27): gpu-cpu Giant x1 3.3x (2.3x for the
  base in the same holds), Huge x1 1.6x, Huge x10 3.3x, Giant x10 8.2x
  passes; gpu-only Giant x1 5.8x passes, Huge x1 2.0x, Huge x10 4.7x,
  Giant x10 10.9x. **vs Trueform:** gpu-cpu Giant x1 7.0x and Huge x1 4.6x
  (4.8x / 3.9x for the base in the same holds); every other Huge/Giant GPU
  cell is at 5x or above.
- **Still short of 5x vs MeshLib:** gpu-cpu Huge x1 / x10 and Giant x1,
  gpu-only Huge x1 / x10, and every Small/Medium cell. What is left at Giant
  x1 gpu-cpu is the gpu-only call (0.26 ms: ~0.11 ms of passes, the rest
  submission + fence, including the Gen1 readback of the 138 KB records)
  plus ~0.1-0.2 ms of host emit (f64 positions 0.044 ms on the pool thread,
  segments + linking ~0.075 ms on the caller). MeshLib answers Giant x1 in
  1.5 ms and Huge x1 in 0.4 ms, so 5x at Huge would need a ~0.08 ms gpu-cpu
  call, below one submit + fence round trip on this host.

**Rejected (measured, reverted).**
- Shared-memory chunk samples in `sort_merge_runs` (each workgroup loads the
  ends of 64 chunks of every run of its group into shared memory, 12 KB, so
  the first 6 steps of the 15 binary searches read shared memory): probe
  -2.5 us (Giant topology + classification 0.1029 -> 0.1003 ms, Huge 0.0650
  -> 0.0625, hold h4), end-to-end lanes not distinguishable in the same
  hold, and the FXC compile in `gpu_slice_dx12` went from ~41 s to ~64 s.
  Not worth the complexity.
- A 256-wide local sort plus a second merge level: not built. A merge level
  costs (fan-in - 1) x log2(run) dependent loads, so 256 -> 4096 -> 16384
  needs 15 x 8 + 3 x 12 = 156 dependent loads at Giant against 150 for
  today's single 1024 -> 16384 merge, plus a dispatch, to save 19 of the 55
  shared-memory sort steps; the sampled merge above bounds what the merge
  side can give (~2.5 us of ~0.06 ms topology).
- Linking the polylines from the GPU records on a second pool thread (three
  tasks: positions, linking, segments): Giant x1 gpu-cpu 0.380 -> 0.408 ms
  mean of medians (hold h3); the extra thread wake costs more than the
  0.029 ms it overlaps.
- Pre-allocating every slice's source vectors of a batch before the first
  wait: Giant x10 gpu-cpu 3.21 / 3.00 -> 3.43 / 3.36 ms (hold h5); one
  allocation pass per slice on the calling thread (b523e819) was also
  slower at x10 (Giant 3.12 -> 3.22 ms over f2 + h5), hence 7c484b9c
  (scripts/rejected-batch-pools.diff.txt (`results/2026-11-09-windows-w12-plane-slice/scripts/rejected-batch-pools.diff.txt`)).
- Parallel positions/segments below 32k points (the wave-10 threshold was
  4,096): slower than serial at 5,908 points (0.073 vs 0.044 ms positions,
  0.12 vs 0.09 ms segments); pre-faulting the output vectors before the
  emit: no change (0.045 vs 0.044 ms).

# MeshLib 3.2.0.3 comparison (Windows, 2026-11-14)

MeshLib 3.2.0.3 shipped on 2026-11-12, together with a new Rust crate
(`meshlib` 3.2.0-3 on crates.io). The vendor says its Booleans are 1.7-4.7x
faster than 3.1.4. This page measures that release against:

- **MeshLib main 9009f675**, our current MeshLib reference (C++ source build,
  `meshlib_current_runner.exe`, reported version v3.1.3.429+178, 2026-08-28);
- **Crater** (crate `boolcompute`) in its three lanes: cpu-only, gpu-cpu
  (GPU->CPU continuous emit) and gpu-only;
- **Trueform 0.9.17** (`trueform_boolean_runner.exe`).

The exact Boolean is measured in full: Difference, Union and Intersection,
Small/Medium/Huge/Giant, x1 and x10. Plane slice and level set get a shorter
screen. The other MeshLib-competitor features were not measured (see
"Not measured").

Raw data: `benchmarks/results/2026-11-14-windows-meshlib-3.2/`.

**Update, 2026-11-15.** MeshLib 3.2.0.29 was published and is now the version
compared against. Its exact-Boolean matrix, measured beside 3.2.0.3 in the
same holds, is in
["MeshLib 3.2.0.29 and the remaining features"](#meshlib-32029-and-the-remaining-features-wave-14-resume-2026-11-15)
below. The sections up to there describe 3.2.0.3 as measured on 2026-11-14.

## Distance grids, registration and slicing on November 17

MeshLib 3.2.0.29 ran in the same GPU lock holds as the wave 16 Crater
branch. The host was heavily loaded. At Giant ×1 the 64³ unsigned grid took
399.8 ms in MeshLib and 117.0 ms in Crater's 16-thread CPU lane, down from
1,875 ms on the Crater baseline. This historical projector could return the
wrong nearest facet on thin triangles. The corrected CPU projector still
stores f32 values and ranks source facets by their exact distances. At
Small ×1 it measured 21.73 ms against 13.44 and 14.94 ms for MeshLib. At
Medium ×1 it measured 51.83 ms against 53.55 and 51.12 ms for MeshLib.
Huge ×1 took 73.16 ms in corrected Crater and 165.28/174.62 ms in
MeshLib. Giant ×1 took 114.53 ms in corrected Crater and 393.25/396.94 ms
in MeshLib. CPU utilization at entry ranged from 83.8% to 91.5% across
these four holds. Quiet-host certification remains open.
Huge and Giant paired results (`results/2026-11-18-windows-w17-distance-release/README.md`) ·
Corrected distance measurements (`results/2026-11-17-windows-w17-exact-distance/README.md`) ·
[Distance grid measurements](GPU_DISTANCE_MAP_SCREEN.md#wave-16-exact-cpu-distance-grid-on-a-framed-hierarchy-2026-11-17)

At Giant ×1, point-to-plane ICP took 13.0 ms in MeshLib and 28.0 ms in
Crater's CPU lane. MeshLib stopped after three iterations and Crater
after eleven. Point-to-point took 110.3 ms in MeshLib and 73.8 ms in
Crater's CPU lane at the default 50-iteration cap. The reports include
the three-iteration-cap measurements and the iteration counts.
[Point-to-plane](GPU_POINT_TO_PLANE_ICP_SCREEN.md#wave-16-cpu-lane-on-the-exact-closest-triangle-hierarchy-2026-11-17)
and [point-to-point](GPU_RIGID_ICP_SCREEN.md#wave-16-cpu-lane-on-the-exact-closest-triangle-hierarchy-2026-11-17)

The cold Giant ×1 CPU slice fell from 16.1 ms to 2.922 ms. MeshLib took
0.528 ms with its AABB tree prepared before the clock. Crater's GPU to
CPU lane delivered the complete contour at 1.57× MeshLib's rate.
The resident lane timed active-triangle and topology preparation.
[Plane slice measurements](GPU_PLANE_SLICE_SCREEN.md#wave-16-cold-slices-scan-for-the-active-triangles-first-2026-11-17)

The raw runs include both Crater lane orders and the bracketing MeshLib
runs. Each feature's table records the one-hit time and the means of
the per-round medians, p95s and p99s where available.
Wave 16 results (`results/2026-11-17-windows-w16-cpu-distance-icp-slice/README.md`)

## Headline

- **MeshLib 3.2 against 9009f675.** Medians, op+export, are 2.25-2.78x faster
  across all 24 Boolean cells. The Boolean span alone (`operation_ms`) is
  2.29-3.27x faster, with the largest gains at Huge and Giant. p95 is
  1.96-2.90x faster. These figures sit inside the vendor's 1.7-4.7x claim, but
  the claim is measured against 3.1.4 and our baseline is an older main build
  (v3.1.3.429+178). The two comparisons are not the same.
- **Outputs are unchanged.** MeshLib 3.2 and 9009f675 produce the same triangle
  count on every common pose. Volumes agree to 1e-13 relative or better.
- **MeshLib 3.2 is faster than Crater at Small.** It wins every Small cell, x1
  and x10, on every Crater lane. Crater reaches 0.70-0.83x of it on cpu-only
  and 0.39-0.53x on the GPU lanes.
- **Medium is about even on medians.** Crater cpu-only and gpu-only run at
  0.97-1.11x; gpu-cpu runs at 0.82-1.01x. MeshLib 3.2 has the better Medium x1
  p95 against both GPU lanes.
- **Crater leads from Huge up.**
  - Huge: 2.26-2.67x on cpu-only, 2.27-2.63x on gpu-cpu and 2.90-3.82x on
    gpu-only.
  - Giant: 3.51-5.22x on cpu-only, 3.53-5.03x on gpu-cpu and 5.25-7.75x on
    gpu-only.
- **Trueform is now behind MeshLib at Small, Medium and Huge.** Trueform is
  still ahead of MeshLib 3.2 at Giant in all six cells.
- **Validity.** Every output from every engine is a closed, consistently
  oriented manifold:
  - MeshLib, both versions, and Trueform: 0 boundary, non-manifold or
    orientation-conflict edges.
  - Crater: also 0 of each. Its only audit flags are needle facets (see
    "Validity").

## Method

### Fixtures, poses and timed span

The fixtures are Crater's standard "fixed cutter" Boolean pairs, exported by
the wave-12 screen binary (`screen.exe export`, commit 55a3b091). A is a
`deformed_sphere(1.0, ...)`; B is `uv_sphere(0.82, 160, 96)` with 30,400
triangles.

| Size | A triangles | B triangles |
|---|---|---|
| Small | 960 | 30,400 |
| Medium | 30,400 | 30,400 |
| Huge | 523,264 | 30,400 |
| Giant | 2,651,904 | 30,400 |

Each `fixture.json` holds the generator, topology and fingerprint. The OBJ
files themselves are not committed; `screen.exe export` regenerates them.

**Poses.** Every engine runs the same pose sequence:
`rhs_translation_delta = resident_translation_delta(base, 1 + ((pose_index - 1) * 8) % 4095, 4095)`
with `pose_index = 1 + call * copies + copy`.

- Every process starts at call 0. Call 0 is the one-hit; W warmups and N
  measured calls follow.
- An x10 call runs ten consecutive poses, and its time is the sum of the ten
  Booleans.
- Statistics are nearest rank. p99 is labelled "(max)" when n < 100.

**Competitor timed span** (MeshLib 3.2, MeshLib 9009f675, Trueform): the
request/result protocol, schema 5, `boolean-benchmark` v1. The time is
`operation_ms + export_ms`, summed over the copies.

- MeshLib `operation_ms` covers three steps:
  1. `AffineXf3f::translation(delta)`;
  2. `MR::boolean` with `rigidB2A`;
  3. the exact-only `MR::fixMeshDegeneracies`, with Decimate, maxDeviation 0,
     tinyEdgeLength 0, criticalTriAspectRatio FLT_MAX and stabilizer 0.
- `export_ms` converts the result to flat f64 vertices and i32 triangles.
- The 3.2 runner times the same span as the 9009f675 C++ runner.
- Validation runs after both clocks stop and is not timed. It counts
  boundary, non-manifold and orientation-conflict edges, degenerate (zero-area)
  triangles, and signed volume.

**Crater timed span:** `screen.exe run --cutter fixed --audits 1` at commit
55a3b091. It covers the same op plus materialized output, for each lane.

### Holds, interleaving and gates

- **Lock and holds.** The GPU lock is `C:/BoolComputeTrueformRunners/gpu-bench.lock`,
  with `gpu-bench.next` fairness. Holds last 3 min or less, with at least 90 s
  between holds.
- **Interleaving.** All six engines and lanes for a cell run inside the same
  hold, interleaved:
  - round 1: ml32, ml31, cpu-only, gpu-cpu, gpu-only, tf;
  - round 2: the reverse order.
- **Giant.** Each Giant cell uses two holds, one round each, with the order
  reversed between them.
- **Load gate.** Before each hold the driver takes a 15-s typeperf CPU mean
  and requires that mean ≤ 20%, no rustc running and ≥ 8 GB free RAM. After
  four failed tries, about 2.5 min, it proceeds and records the load.
  - Two Boolean holds ran this way: `h-huge-x10-union` (39.3%) and
    `h-giant-x10-intersection-r1` (51.8%). All engines in those holds ran
    interleaved under the same load, so ratios inside a hold remain
    comparable. Absolute times there may be inflated.
- **Recorded load.**
  - 26 Boolean holds, including one calibration hold.
  - typeperf before the hold: 9.9-19.3%, apart from the two holds above.
  - 3-s sample at lock: 6.7-45.1%.
  - rustc 0 throughout. Free RAM 11.4-19.6 GB.
  - Holds lasted 21-149 s.
  - Per-hold values are in `holds.jsonl`; the log is `run.log`.

### Sample counts

The C++ runners validate every output inside the process, untimed. That costs
about 1.2-1.4 s per Boolean at Giant and 0.2-0.33 s at Huge, which caps how
many samples fit in a 3-min hold.

| Cell | Crater (each lane) | MeshLib 3.2 | MeshLib 9009f675 | Trueform |
|---|---|---|---|---|
| Small x1, Medium x1 | 500 | 500 | 500 | 500 |
| Huge x1 | 500 | 500 | 160 | 120 |
| Giant x1 | 500 | 250 | 50 | 50 |
| Small x10, Medium x10 | 100 | 100 | 100 | 100 |
| Huge x10 | 60 | 30 | 12 | 10 |
| Giant x10 | 40 | 20 | 4 | 4 |

The task asked for 500 samples at x1 where feasible. Giant x1 MeshLib 3.2 is
limited by its own validation, about 150 ms per Boolean.

### The MeshLib 3.2 runner

- **Build.** A standalone cargo project, outside the roche workspace, with
  `meshlib = 3.2.0-3` used unchanged as a path dependency of the downloaded
  `.crate`. rustc 1.93.0, release, opt-level 3.
- **Source.** `scripts/runner/` in the results folder:
  - `src/main.rs` (sha256 975902c9...) is the Boolean runner;
  - `src/bin/meshlib32_features.rs` holds the slice and level-set screens;
  - `build-info.json` records provenance and hashes.
- **Downloads.** Only the crate, its declared build dependencies (sha2, ureq,
  zip from crates.io) and the native zip
  `meshlib_v3.2.0.3_native_windows-x86_64.zip` were fetched.
- **SHA256.** The zip's hash
  `3263348eb3910cc2d01ac0c37d01dad5eab80498f02bd234a8841a307d5e7791` was
  checked twice before any timing: once with `sha256sum` against the crate's
  `native.txt`, and again by the crate's `build.rs`.
- **Prebuilt DLLs.** They link via raw-dylib and report
  `GetMRVersionString` = "Nov 12 2026". The zip also ships the mimalloc and
  mimalloc-redirect DLLs. These are part of the 3.2 release package as
  shipped, which the 9009f675 source build did not include.
- **Rust API calls.**
  - The Boolean runner calls `meshlib::boolean_with_xf(lhs, rhs, op, xf, None, None)`,
    then `fix_mesh_degeneracies` with the same parameters as the C++ runner.
  - Meshes are built with `VertCoords::construct`,
    `Triangulation::construct` and `Mesh::from_triangles`.
  - Results stay in their owned handles and are freed after the clocks stop.
- **Output.** The runner adds `engine_version` and `engine_binding` to its
  result.

## Exact Boolean: MeshLib 3.2 against 9009f675

Median and p95 are op+export, in ms. "op-only" is the median of
`operation_ms` alone. "Speed-up" is 9009f675 time divided by 3.2 time.

| Case | ML32 median | ML31 median | speed-up median | speed-up p95 | ML32 op-only median | ML31 op-only median | speed-up op-only |
|---|---|---|---|---|---|---|---|
| small x1 Difference | 2.08 | 5.01 | 2.41x | 2.13x | 1.89 | 4.70 | 2.49x |
| medium x1 Difference | 3.18 | 8.25 | 2.59x | 2.47x | 2.62 | 7.54 | 2.87x |
| huge x1 Difference | 14.40 | 37.44 | 2.60x | 2.40x | 9.91 | 31.91 | 3.22x |
| giant x1 Difference | 68.95 | 162.59 | 2.36x | 2.38x | 47.14 | 134.78 | 2.86x |
| small x10 Difference | 20.73 | 48.33 | 2.33x | 2.07x | 19.06 | 45.09 | 2.37x |
| medium x10 Difference | 28.78 | 68.75 | 2.39x | 2.29x | 24.52 | 62.93 | 2.57x |
| huge x10 Difference | 154.96 | 369.45 | 2.38x | 2.26x | 108.01 | 314.91 | 2.92x |
| giant x10 Difference | 657.52 | 1559.66 | 2.37x | 2.51x | 448.68 | 1285.00 | 2.86x |
| small x1 Union | 2.28 | 5.14 | 2.26x | 1.96x | 2.07 | 4.78 | 2.30x |
| medium x1 Union | 2.94 | 7.20 | 2.45x | 2.44x | 2.42 | 6.50 | 2.69x |
| huge x1 Union | 15.23 | 39.08 | 2.57x | 2.28x | 10.15 | 33.18 | 3.27x |
| giant x1 Union | 65.23 | 163.56 | 2.51x | 2.68x | 44.66 | 136.57 | 3.06x |
| small x10 Union | 21.56 | 49.58 | 2.30x | 2.13x | 19.82 | 46.09 | 2.33x |
| medium x10 Union | 29.27 | 67.54 | 2.31x | 2.25x | 24.98 | 61.84 | 2.48x |
| huge x10 Union | 156.17 | 383.61 | 2.46x | 2.52x | 105.94 | 326.44 | 3.08x |
| giant x10 Union | 680.36 | 1672.67 | 2.46x | 2.52x | 462.37 | 1392.04 | 3.01x |
| small x1 Intersection | 2.03 | 4.73 | 2.33x | 2.07x | 1.87 | 4.45 | 2.38x |
| medium x1 Intersection | 2.50 | 5.93 | 2.37x | 2.17x | 2.28 | 5.55 | 2.43x |
| huge x1 Intersection | 12.01 | 32.93 | 2.74x | 2.58x | 10.16 | 31.13 | 3.07x |
| giant x1 Intersection | 54.65 | 143.06 | 2.62x | 2.57x | 46.54 | 135.64 | 2.91x |
| small x10 Intersection | 22.16 | 50.89 | 2.30x | 2.28x | 20.48 | 47.37 | 2.31x |
| medium x10 Intersection | 28.86 | 64.81 | 2.25x | 2.16x | 26.66 | 60.96 | 2.29x |
| huge x10 Intersection | 116.00 | 322.80 | 2.78x | 2.90x | 97.89 | 304.94 | 3.12x |
| giant x10 Intersection | 563.05 | 1535.05 | 2.73x | 2.58x | 477.35 | 1448.23 | 3.03x |

Measured against v3.1.3.429+178, MeshLib 3.2 is 2.3-2.8x faster op+export and
2.3-3.3x faster on the Boolean span. That is inside the vendor's 1.7-4.7x
range. We did not measure release 3.1.4 itself, so we cannot confirm the
claim's exact baseline.

## Exact Boolean: per-op tables

All times in ms.

- **one-hit** is the first call of a fresh process.
- **n** is the number of measured samples, pooled over both rounds.
- **output triangles** is the range over all checked outputs. "Outputs
  checked" includes the one-hit and warmup outputs.
- **not closed** counts outputs that fail the engine's closed-manifold check.
- **with degenerate facets** counts outputs with at least one degenerate facet.
  For MeshLib and Trueform that means exact zero area. For Crater it means a
  needle facet (see "Validity").
- **Crater lane / MeshLib 3.2** is the MeshLib 3.2 median divided by the
  Crater lane's median. Above 1x, Crater is faster.

### Exact Boolean Difference

| Case | Engine | one-hit | median | p95 | p99 | n | output triangles (min-max) | outputs checked / not closed / with degenerate facets | Crater lane / MeshLib 3.2 (median) |
|---|---|---|---|---|---|---|---|---|---|
| small x1 | MeshLib 3.2.0.3 (Rust) | 7.024 | 2.083 | 2.883 | 3.300 | 500 | 14170-17202 | 508 / 0 / 0 |  |
| small x1 | MeshLib main 9009f675 (C++) | 9.010 | 5.014 | 6.138 | 8.716 | 500 | 14170-17202 | 508 / 0 / 0 |  |
| small x1 | Crater cpu-only | 5.334 | 2.712 | 4.227 | 7.236 | 500 | 14170-17202 | 508 / 0 / 10 | 0.77x |
| small x1 | Crater gpu-cpu (GPU->CPU) | 9.657 | 4.682 | 9.443 | 12.79 | 500 | 14170-17202 | 508 / 0 / 10 | 0.44x |
| small x1 | Crater gpu-only (GPU) | 7.051 | 4.463 | 9.072 | 10.63 | 500 | 14170-17202 | 508 / 0 / 0 | 0.47x |
| small x1 | Trueform 0.9.17 | 13.63 | 8.849 | 10.67 | 13.04 | 500 | 14170-17202 | 508 / 0 / 2 |  |
| medium x1 | MeshLib 3.2.0.3 (Rust) | 8.576 | 3.184 | 4.232 | 6.870 | 500 | 39642-42716 | 508 / 0 / 0 |  |
| medium x1 | MeshLib main 9009f675 (C++) | 12.35 | 8.250 | 10.44 | 13.74 | 500 | 39642-42716 | 508 / 0 / 0 |  |
| medium x1 | Crater cpu-only | 5.115 | 2.880 | 4.234 | 4.947 | 500 | 39642-42716 | 508 / 0 / 2 | 1.11x |
| medium x1 | Crater gpu-cpu (GPU->CPU) | 8.603 | 3.157 | 7.003 | 8.320 | 500 | 39642-42716 | 508 / 0 / 2 | 1.01x |
| medium x1 | Crater gpu-only (GPU) | 8.018 | 2.880 | 7.513 | 8.536 | 500 | 39642-42716 | 508 / 0 / 0 | 1.11x |
| medium x1 | Trueform 0.9.17 | 14.81 | 11.39 | 13.93 | 16.74 | 500 | 39642-42716 | 508 / 0 / 2 |  |
| huge x1 | MeshLib 3.2.0.3 (Rust) | 30.67 | 14.40 | 17.71 | 20.24 | 500 | 454484-458794 | 508 / 0 / 0 |  |
| huge x1 | MeshLib main 9009f675 (C++) | 56.79 | 37.44 | 42.59 | 46.68 | 160 | 457156-458794 | 168 / 0 / 0 |  |
| huge x1 | Crater cpu-only | 9.051 | 5.397 | 8.674 | 10.36 | 500 | 454484-458794 | 508 / 0 / 8 | 2.67x |
| huge x1 | Crater gpu-cpu (GPU->CPU) | 8.603 | 6.115 | 8.347 | 11.68 | 500 | 454484-458794 | 508 / 0 / 8 | 2.36x |
| huge x1 | Crater gpu-only (GPU) | 6.261 | 3.774 | 7.595 | 8.876 | 500 | 454484-458794 | 508 / 0 / 0 | 3.82x |
| huge x1 | Trueform 0.9.17 | 26.88 | 22.32 | 28.12 | 31.38 | 120 | 457660-458794 | 128 / 0 / 0 |  |
| giant x1 | MeshLib 3.2.0.3 (Rust) | 165.4 | 68.95 | 78.88 | 83.71 | 250 | 2245922-2248502 | 254 / 0 / 0 |  |
| giant x1 | MeshLib main 9009f675 (C++) | 250.6 | 162.6 | 187.6 | 201.0 (max) | 50 | 2247920-2248156 | 54 / 0 / 0 |  |
| giant x1 | Crater cpu-only | 21.92 | 14.94 | 24.42 | 33.40 | 500 | 2235576-2248502 | 508 / 0 / 38 | 4.61x |
| giant x1 | Crater gpu-cpu (GPU->CPU) | 20.76 | 15.69 | 22.01 | 30.52 | 500 | 2235576-2248502 | 508 / 0 / 38 | 4.39x |
| giant x1 | Crater gpu-only (GPU) | 17.62 | 9.149 | 13.68 | 18.86 | 500 | 2235576-2248502 | 508 / 0 / 0 | 7.54x |
| giant x1 | Trueform 0.9.17 | 60.64 | 61.77 | 66.60 | 69.03 (max) | 50 | 2247920-2248156 | 54 / 0 / 4 |  |
| small x10 | MeshLib 3.2.0.3 (Rust) | 29.11 | 20.73 | 25.41 | 27.10 | 100 | 14170-19124 | 1040 / 0 / 0 |  |
| small x10 | MeshLib main 9009f675 (C++) | 57.41 | 48.33 | 52.59 | 54.14 | 100 | 14170-19124 | 1040 / 0 / 0 |  |
| small x10 | Crater cpu-only | 33.93 | 29.70 | 43.01 | 52.99 | 100 | 14170-19124 | 1060 / 4 / 24 | 0.70x |
| small x10 | Crater gpu-cpu (GPU->CPU) | 54.48 | 53.30 | 65.19 | 74.99 | 100 | 14170-19124 | 1060 / 4 / 24 | 0.39x |
| small x10 | Crater gpu-only (GPU) | 54.88 | 49.07 | 62.71 | 72.00 | 100 | 14170-19124 | 1060 / 4 / 4 | 0.42x |
| small x10 | Trueform 0.9.17 | 94.42 | 92.99 | 100.6 | 105.5 | 100 | 14170-19124 | 1040 / 0 / 2 |  |
| medium x10 | MeshLib 3.2.0.3 (Rust) | 35.43 | 28.78 | 32.36 | 38.38 | 100 | 39642-44446 | 1040 / 0 / 0 |  |
| medium x10 | MeshLib main 9009f675 (C++) | 77.92 | 68.75 | 74.26 | 75.68 | 100 | 39642-44446 | 1040 / 0 / 0 |  |
| medium x10 | Crater cpu-only | 32.20 | 27.37 | 33.40 | 41.62 | 100 | 39642-44446 | 1060 / 0 / 4 | 1.05x |
| medium x10 | Crater gpu-cpu (GPU->CPU) | 36.00 | 32.00 | 39.24 | 42.39 | 100 | 39642-44446 | 1060 / 0 / 4 | 0.90x |
| medium x10 | Crater gpu-only (GPU) | 34.51 | 28.79 | 34.69 | 41.76 | 100 | 39642-44446 | 1060 / 0 / 0 | 1.00x |
| medium x10 | Trueform 0.9.17 | 113.4 | 111.6 | 122.9 | 127.1 | 100 | 39642-44446 | 1040 / 0 / 4 |  |
| huge x10 | MeshLib 3.2.0.3 (Rust) | 177.0 | 155.0 | 176.1 | 177.5 (max) | 30 | 455316-458794 | 320 / 0 / 0 |  |
| huge x10 | MeshLib main 9009f675 (C++) | 401.0 | 369.5 | 398.7 | 398.7 (max) | 12 | 457576-458794 | 140 / 0 / 0 |  |
| huge x10 | Crater cpu-only | 60.31 | 60.90 | 86.80 | 92.85 (max) | 60 | 454484-458794 | 660 / 4 / 12 | 2.54x |
| huge x10 | Crater gpu-cpu (GPU->CPU) | 69.41 | 59.02 | 70.14 | 81.49 (max) | 60 | 454484-458794 | 660 / 4 / 12 | 2.63x |
| huge x10 | Crater gpu-only (GPU) | 52.24 | 47.75 | 56.96 | 59.36 (max) | 60 | 454484-458794 | 660 / 4 / 4 | 3.25x |
| huge x10 | Trueform 0.9.17 | 243.0 | 233.8 | 247.4 | 247.4 (max) | 10 | 457728-458794 | 120 / 0 / 0 |  |
| giant x10 | MeshLib 3.2.0.3 (Rust) | 796.1 | 657.5 | 689.1 | 718.8 (max) | 20 | 2247144-2248502 | 220 / 0 / 0 |  |
| giant x10 | MeshLib main 9009f675 (C++) | 1788.0 | 1559.7 | 1727.9 | 1727.9 (max) | 4 | 2247920-2248156 | 60 / 0 / 0 |  |
| giant x10 | Crater cpu-only | 213.0 | 187.3 | 221.6 | 250.5 (max) | 40 | 2236020-2248502 | 440 / 4 / 30 | 3.51x |
| giant x10 | Crater gpu-cpu (GPU->CPU) | 196.8 | 186.1 | 243.6 | 266.3 (max) | 40 | 2236020-2248502 | 440 / 4 / 30 | 3.53x |
| giant x10 | Crater gpu-only (GPU) | 112.8 | 115.3 | 140.2 | 169.0 (max) | 40 | 2236020-2248502 | 440 / 4 / 4 | 5.70x |
| giant x10 | Trueform 0.9.17 | 602.9 | 607.3 | 659.5 | 659.5 (max) | 4 | 2247920-2248156 | 60 / 0 / 4 |  |

### Exact Boolean Union

| Case | Engine | one-hit | median | p95 | p99 | n | output triangles (min-max) | outputs checked / not closed / with degenerate facets | Crater lane / MeshLib 3.2 (median) |
|---|---|---|---|---|---|---|---|---|---|
| small x1 | MeshLib 3.2.0.3 (Rust) | 7.699 | 2.279 | 3.181 | 3.669 | 500 | 18098-20778 | 508 / 0 / 2 |  |
| small x1 | MeshLib main 9009f675 (C++) | 9.365 | 5.143 | 6.242 | 7.483 | 500 | 18098-20778 | 508 / 0 / 2 |  |
| small x1 | Crater cpu-only | 4.806 | 2.733 | 4.012 | 6.831 | 500 | 18098-20778 | 508 / 0 / 10 | 0.83x |
| small x1 | Crater gpu-cpu (GPU->CPU) | 7.192 | 4.695 | 9.297 | 10.86 | 500 | 18098-20778 | 508 / 0 / 10 | 0.49x |
| small x1 | Crater gpu-only (GPU) | 7.839 | 4.319 | 8.687 | 10.63 | 500 | 18098-20778 | 508 / 0 / 0 | 0.53x |
| small x1 | Trueform 0.9.17 | 12.80 | 8.969 | 10.74 | 12.64 | 500 | 18098-20778 | 508 / 0 / 2 |  |
| medium x1 | MeshLib 3.2.0.3 (Rust) | 7.232 | 2.940 | 3.643 | 4.301 | 500 | 43260-46070 | 508 / 0 / 0 |  |
| medium x1 | MeshLib main 9009f675 (C++) | 11.51 | 7.203 | 8.888 | 9.730 | 500 | 43260-46070 | 508 / 0 / 0 |  |
| medium x1 | Crater cpu-only | 6.196 | 2.926 | 4.160 | 4.763 | 500 | 43260-46070 | 508 / 0 / 2 | 1.00x |
| medium x1 | Crater gpu-cpu (GPU->CPU) | 10.99 | 2.942 | 7.298 | 8.805 | 500 | 43260-46070 | 508 / 0 / 2 | 1.00x |
| medium x1 | Crater gpu-only (GPU) | 5.441 | 2.637 | 6.740 | 8.043 | 500 | 43260-46070 | 508 / 0 / 0 | 1.11x |
| medium x1 | Trueform 0.9.17 | 15.05 | 11.72 | 14.24 | 15.82 | 500 | 43260-46070 | 508 / 0 / 2 |  |
| huge x1 | MeshLib 3.2.0.3 (Rust) | 30.77 | 15.23 | 19.38 | 22.32 | 500 | 458700-462248 | 508 / 0 / 0 |  |
| huge x1 | MeshLib main 9009f675 (C++) | 59.35 | 39.08 | 44.28 | 47.80 | 160 | 459310-461680 | 168 / 0 / 0 |  |
| huge x1 | Crater cpu-only | 9.133 | 5.945 | 9.185 | 11.50 | 500 | 458700-462248 | 508 / 0 / 12 | 2.56x |
| huge x1 | Crater gpu-cpu (GPU->CPU) | 9.671 | 6.416 | 9.285 | 11.48 | 500 | 458700-462248 | 508 / 0 / 12 | 2.37x |
| huge x1 | Crater gpu-only (GPU) | 7.999 | 5.154 | 8.851 | 10.85 | 500 | 458700-462248 | 508 / 0 / 0 | 2.96x |
| huge x1 | Trueform 0.9.17 | 29.41 | 25.33 | 30.21 | 32.46 | 120 | 459310-461176 | 128 / 0 / 0 |  |
| giant x1 | MeshLib 3.2.0.3 (Rust) | 152.8 | 65.23 | 71.49 | 74.38 | 250 | 2248642-2252910 | 254 / 0 / 0 |  |
| giant x1 | MeshLib main 9009f675 (C++) | 250.3 | 163.6 | 191.7 | 199.5 (max) | 50 | 2248642-2249676 | 54 / 0 / 0 |  |
| giant x1 | Crater cpu-only | 22.14 | 15.12 | 24.04 | 31.46 | 500 | 2239634-2252912 | 508 / 0 / 34 | 4.31x |
| giant x1 | Crater gpu-cpu (GPU->CPU) | 21.57 | 15.66 | 21.37 | 26.93 | 500 | 2239634-2252912 | 508 / 0 / 34 | 4.16x |
| giant x1 | Crater gpu-only (GPU) | 18.18 | 8.412 | 12.44 | 15.87 | 500 | 2239634-2252912 | 508 / 0 / 0 | 7.75x |
| giant x1 | Trueform 0.9.17 | 56.52 | 60.29 | 65.83 | 77.87 (max) | 50 | 2248642-2249676 | 54 / 0 / 2 |  |
| small x10 | MeshLib 3.2.0.3 (Rust) | 28.86 | 21.56 | 25.17 | 27.54 | 100 | 16400-20778 | 1040 / 0 / 2 |  |
| small x10 | MeshLib main 9009f675 (C++) | 58.16 | 49.58 | 53.69 | 55.79 | 100 | 16400-20778 | 1040 / 0 / 2 |  |
| small x10 | Crater cpu-only | 36.04 | 30.52 | 39.97 | 48.82 | 100 | 16400-20778 | 1060 / 4 / 24 | 0.71x |
| small x10 | Crater gpu-cpu (GPU->CPU) | 59.74 | 52.96 | 69.34 | 70.87 | 100 | 16400-20778 | 1060 / 4 / 24 | 0.41x |
| small x10 | Crater gpu-only (GPU) | 58.09 | 49.40 | 61.00 | 66.58 | 100 | 16400-20778 | 1060 / 4 / 4 | 0.44x |
| small x10 | Trueform 0.9.17 | 94.93 | 90.92 | 100.1 | 102.4 | 100 | 16400-20778 | 1040 / 0 / 2 |  |
| medium x10 | MeshLib 3.2.0.3 (Rust) | 36.98 | 29.27 | 32.84 | 34.12 | 100 | 41786-46070 | 1040 / 0 / 0 |  |
| medium x10 | MeshLib main 9009f675 (C++) | 81.82 | 67.54 | 73.90 | 77.49 | 100 | 41786-46070 | 1040 / 0 / 0 |  |
| medium x10 | Crater cpu-only | 33.76 | 28.73 | 36.81 | 43.64 | 100 | 41786-46070 | 1060 / 0 / 4 | 1.02x |
| medium x10 | Crater gpu-cpu (GPU->CPU) | 39.50 | 33.00 | 39.06 | 43.55 | 100 | 41786-46070 | 1060 / 0 / 4 | 0.89x |
| medium x10 | Crater gpu-only (GPU) | 33.22 | 28.77 | 35.17 | 40.89 | 100 | 41786-46070 | 1060 / 0 / 0 | 1.02x |
| medium x10 | Trueform 0.9.17 | 123.4 | 116.2 | 125.1 | 129.8 | 100 | 41786-46070 | 1040 / 0 / 4 |  |
| huge x10 | MeshLib 3.2.0.3 (Rust) | 180.9 | 156.2 | 183.8 | 183.8 (max) | 30 | 459310-462248 | 320 / 0 / 0 |  |
| huge x10 | MeshLib main 9009f675 (C++) | 422.2 | 383.6 | 463.2 | 463.2 (max) | 12 | 459310-461360 | 140 / 0 / 0 |  |
| huge x10 | Crater cpu-only | 70.17 | 64.07 | 74.54 | 99.36 (max) | 60 | 457752-462248 | 660 / 4 / 18 | 2.44x |
| huge x10 | Crater gpu-cpu (GPU->CPU) | 75.65 | 61.77 | 81.18 | 93.50 (max) | 60 | 457752-462248 | 660 / 4 / 18 | 2.53x |
| huge x10 | Crater gpu-only (GPU) | 51.40 | 51.73 | 60.11 | 63.85 (max) | 60 | 457752-462248 | 660 / 4 / 4 | 3.02x |
| huge x10 | Trueform 0.9.17 | 242.5 | 227.0 | 239.9 | 239.9 (max) | 10 | 459310-461060 | 120 / 0 / 0 |  |
| giant x10 | MeshLib 3.2.0.3 (Rust) | 773.3 | 680.4 | 720.4 | 728.9 (max) | 20 | 2248642-2252910 | 220 / 0 / 0 |  |
| giant x10 | MeshLib main 9009f675 (C++) | 1840.9 | 1672.7 | 1812.3 | 1812.3 (max) | 4 | 2248642-2249880 | 60 / 0 / 0 |  |
| giant x10 | Crater cpu-only | 196.5 | 179.2 | 217.2 | 252.1 (max) | 40 | 2241032-2252912 | 440 / 4 / 28 | 3.80x |
| giant x10 | Crater gpu-cpu (GPU->CPU) | 188.2 | 184.6 | 234.3 | 353.2 (max) | 40 | 2241032-2252912 | 440 / 4 / 28 | 3.69x |
| giant x10 | Crater gpu-only (GPU) | 113.8 | 129.6 | 173.2 | 180.0 (max) | 40 | 2241032-2252912 | 440 / 4 / 4 | 5.25x |
| giant x10 | Trueform 0.9.17 | 641.2 | 639.7 | 674.2 | 674.2 (max) | 4 | 2248642-2249880 | 60 / 0 / 2 |  |

### Exact Boolean Intersection

| Case | Engine | one-hit | median | p95 | p99 | n | output triangles (min-max) | outputs checked / not closed / with degenerate facets | Crater lane / MeshLib 3.2 (median) |
|---|---|---|---|---|---|---|---|---|---|
| small x1 | MeshLib 3.2.0.3 (Rust) | 6.052 | 2.028 | 2.737 | 3.325 | 500 | 13538-16566 | 508 / 0 / 0 |  |
| small x1 | MeshLib main 9009f675 (C++) | 8.197 | 4.730 | 5.653 | 7.102 | 500 | 13538-16566 | 508 / 0 / 0 |  |
| small x1 | Crater cpu-only | 5.361 | 2.677 | 3.903 | 7.279 | 500 | 13538-16566 | 508 / 0 / 10 | 0.76x |
| small x1 | Crater gpu-cpu (GPU->CPU) | 9.765 | 4.602 | 8.946 | 10.21 | 500 | 13538-16566 | 508 / 0 / 10 | 0.44x |
| small x1 | Crater gpu-only (GPU) | 6.644 | 4.303 | 8.813 | 10.98 | 500 | 13538-16566 | 508 / 0 / 0 | 0.47x |
| small x1 | Trueform 0.9.17 | 11.25 | 9.030 | 11.31 | 12.96 | 500 | 13538-16566 | 508 / 0 / 4 |  |
| medium x1 | MeshLib 3.2.0.3 (Rust) | 6.396 | 2.500 | 3.235 | 3.847 | 500 | 19232-22236 | 508 / 0 / 0 |  |
| medium x1 | MeshLib main 9009f675 (C++) | 11.01 | 5.927 | 7.026 | 8.767 | 500 | 19232-22236 | 508 / 0 / 0 |  |
| medium x1 | Crater cpu-only | 4.466 | 2.273 | 3.284 | 3.803 | 500 | 19232-22236 | 508 / 0 / 2 | 1.10x |
| medium x1 | Crater gpu-cpu (GPU->CPU) | 5.118 | 2.726 | 5.918 | 7.388 | 500 | 19232-22236 | 508 / 0 / 2 | 0.92x |
| medium x1 | Crater gpu-only (GPU) | 4.907 | 2.320 | 6.613 | 7.540 | 500 | 19232-22236 | 508 / 0 / 0 | 1.08x |
| medium x1 | Trueform 0.9.17 | 15.01 | 10.31 | 12.35 | 14.40 | 500 | 19232-22236 | 508 / 0 / 2 |  |
| huge x1 | MeshLib 3.2.0.3 (Rust) | 30.47 | 12.01 | 14.26 | 16.63 | 500 | 101848-105532 | 508 / 0 / 0 |  |
| huge x1 | MeshLib main 9009f675 (C++) | 53.36 | 32.93 | 36.82 | 39.45 | 160 | 102392-104914 | 168 / 0 / 0 |  |
| huge x1 | Crater cpu-only | 8.201 | 4.557 | 7.353 | 9.073 | 500 | 101848-105532 | 508 / 0 / 8 | 2.64x |
| huge x1 | Crater gpu-cpu (GPU->CPU) | 8.011 | 4.569 | 7.295 | 9.129 | 500 | 101848-105532 | 508 / 0 / 8 | 2.63x |
| huge x1 | Crater gpu-only (GPU) | 6.536 | 3.826 | 7.342 | 8.805 | 500 | 101848-105532 | 508 / 0 / 0 | 3.14x |
| huge x1 | Trueform 0.9.17 | 20.20 | 17.14 | 20.79 | 31.51 | 120 | 103064-104914 | 128 / 0 / 0 |  |
| giant x1 | MeshLib 3.2.0.3 (Rust) | 144.2 | 54.65 | 61.21 | 65.23 | 250 | 449062-453678 | 254 / 0 / 0 |  |
| giant x1 | MeshLib main 9009f675 (C++) | 236.9 | 143.1 | 157.4 | 160.7 (max) | 50 | 452508-453678 | 54 / 0 / 0 |  |
| giant x1 | Crater cpu-only | 16.84 | 10.48 | 19.55 | 21.48 | 500 | 449068-462814 | 508 / 0 / 34 | 5.22x |
| giant x1 | Crater gpu-cpu (GPU->CPU) | 16.16 | 10.87 | 14.18 | 18.94 | 500 | 449068-462814 | 508 / 0 / 34 | 5.03x |
| giant x1 | Crater gpu-only (GPU) | 12.18 | 8.794 | 12.82 | 14.44 | 500 | 449068-462814 | 508 / 0 / 0 | 6.21x |
| giant x1 | Trueform 0.9.17 | 43.10 | 38.29 | 46.75 | 47.34 (max) | 50 | 452508-453678 | 54 / 0 / 2 |  |
| small x10 | MeshLib 3.2.0.3 (Rust) | 29.89 | 22.16 | 24.98 | 25.64 | 100 | 13538-18496 | 1040 / 0 / 0 |  |
| small x10 | MeshLib main 9009f675 (C++) | 61.90 | 50.89 | 57.06 | 59.18 | 100 | 13538-18496 | 1040 / 0 / 0 |  |
| small x10 | Crater cpu-only | 36.54 | 31.27 | 45.39 | 50.55 | 100 | 13538-18496 | 1060 / 2 / 14 | 0.71x |
| small x10 | Crater gpu-cpu (GPU->CPU) | 65.97 | 55.37 | 71.42 | 77.97 | 100 | 13538-18496 | 1060 / 2 / 14 | 0.40x |
| small x10 | Crater gpu-only (GPU) | 60.78 | 53.10 | 69.61 | 82.62 | 100 | 13538-18496 | 1060 / 2 / 2 | 0.42x |
| small x10 | Trueform 0.9.17 | 89.05 | 87.13 | 99.39 | 100.8 | 100 | 13538-18496 | 1040 / 0 / 4 |  |
| medium x10 | MeshLib 3.2.0.3 (Rust) | 37.16 | 28.86 | 32.44 | 34.95 | 100 | 19232-24020 | 1040 / 0 / 0 |  |
| medium x10 | MeshLib main 9009f675 (C++) | 74.72 | 64.81 | 70.19 | 72.32 | 100 | 19232-24020 | 1040 / 0 / 0 |  |
| medium x10 | Crater cpu-only | 33.64 | 29.20 | 40.59 | 45.80 | 100 | 19232-24020 | 1060 / 0 / 6 | 0.99x |
| medium x10 | Crater gpu-cpu (GPU->CPU) | 38.64 | 35.13 | 42.17 | 49.57 | 100 | 19232-24020 | 1060 / 0 / 6 | 0.82x |
| medium x10 | Crater gpu-only (GPU) | 32.18 | 29.85 | 43.15 | 47.05 | 100 | 19232-24020 | 1060 / 0 / 0 | 0.97x |
| medium x10 | Trueform 0.9.17 | 116.2 | 113.7 | 124.4 | 129.5 | 100 | 19232-24020 | 1040 / 0 / 4 |  |
| huge x10 | MeshLib 3.2.0.3 (Rust) | 142.2 | 116.0 | 120.5 | 120.9 (max) | 30 | 101848-104914 | 320 / 0 / 0 |  |
| huge x10 | MeshLib main 9009f675 (C++) | 359.6 | 322.8 | 349.4 | 349.4 (max) | 12 | 102864-104914 | 140 / 0 / 0 |  |
| huge x10 | Crater cpu-only | 64.31 | 51.31 | 62.25 | 65.89 (max) | 60 | 101848-106968 | 660 / 4 / 14 | 2.26x |
| huge x10 | Crater gpu-cpu (GPU->CPU) | 61.67 | 51.14 | 59.70 | 69.44 (max) | 60 | 101848-106968 | 660 / 4 / 14 | 2.27x |
| huge x10 | Crater gpu-only (GPU) | 49.67 | 40.06 | 46.03 | 48.34 (max) | 60 | 101848-106968 | 660 / 4 / 4 | 2.90x |
| huge x10 | Trueform 0.9.17 | 190.1 | 177.7 | 191.9 | 191.9 (max) | 10 | 103148-104914 | 120 / 0 / 0 |  |
| giant x10 | MeshLib 3.2.0.3 (Rust) | 651.9 | 563.0 | 604.2 | 610.3 (max) | 20 | 449062-453678 | 220 / 0 / 0 |  |
| giant x10 | MeshLib main 9009f675 (C++) | 1560.6 | 1535.1 | 1556.6 | 1556.6 (max) | 4 | 452296-453678 | 60 / 0 / 0 |  |
| giant x10 | Crater cpu-only | 149.2 | 125.0 | 152.6 | 154.7 (max) | 40 | 449068-461152 | 440 / 2 / 28 | 4.51x |
| giant x10 | Crater gpu-cpu (GPU->CPU) | 126.4 | 115.6 | 138.7 | 155.0 (max) | 40 | 449068-461152 | 440 / 2 / 28 | 4.87x |
| giant x10 | Crater gpu-only (GPU) | 107.2 | 103.4 | 132.3 | 143.5 (max) | 40 | 449068-461152 | 440 / 2 / 2 | 5.45x |
| giant x10 | Trueform 0.9.17 | 389.9 | 379.5 | 408.9 | 408.9 (max) | 4 | 452296-453678 | 60 / 0 / 2 |  |

### Crater against MeshLib 3.2, by lane (median)

| Size | cpu-only | gpu-cpu (GPU->CPU) | gpu-only (GPU) |
|---|---|---|---|
| Small x1 | 0.76-0.83x | 0.44-0.49x | 0.47-0.53x |
| Small x10 | 0.70-0.71x | 0.39-0.41x | 0.42-0.44x |
| Medium x1 | 1.00-1.11x | 0.92-1.01x | 1.08-1.11x |
| Medium x10 | 0.99-1.05x | 0.82-0.90x | 0.97-1.02x |
| Huge x1 | 2.56-2.67x | 2.36-2.63x | 2.96-3.82x |
| Huge x10 | 2.26-2.54x | 2.27-2.63x | 2.90-3.25x |
| Giant x1 | 4.31-5.22x | 4.16-5.03x | 6.21-7.75x |
| Giant x10 | 3.51-4.51x | 3.53-4.87x | 5.25-5.70x |

### Cells MeshLib 3.2 wins

- **Small, all three ops, x1 and x10, every Crater lane.** At x1 the medians
  are 2.0-2.3 ms for MeshLib 3.2 against 2.7 ms on cpu-only and 4.3-4.7 ms on
  the GPU lanes. Small is a 960-triangle mesh cut by a 30,400-triangle sphere,
  where fixed per-call cost dominates.
- **Medium, gpu-cpu lane:**
  - Intersection x1, 0.92x;
  - Difference, Union and Intersection at x10, 0.82-0.90x;
  - gpu-only Intersection x10, 0.97x;
  - cpu-only Intersection x10, 0.99x.
- **Medium p95.** MeshLib 3.2's p95 is 3.2-4.2 ms. Crater's GPU lanes reach
  5.9-7.5 ms at x1, so MeshLib 3.2 wins the Medium x1 tail against both GPU
  lanes even where the medians are tied.
- **Against Trueform.** MeshLib 3.2 beats Trueform at Small, Medium and Huge
  in every cell. Trueform beats MeshLib 3.2 at Giant in every cell:
  - x1: 61.8 / 60.3 / 38.3 ms against 69.0 / 65.2 / 54.7 ms;
  - x10: 607 / 640 / 380 ms against 658 / 680 / 563 ms.

## Validity and triangle counts

**MeshLib 3.2 and 9009f675.**

- Every output is closed: 0 boundary, non-manifold and orientation-conflict
  edges.
- Exact-zero-area triangles appear only in Small Union: 2 outputs at x1 and 2
  at x10, the same for both versions.
- The two versions agree on every common pose: identical triangle counts, and
  volumes within 3e-16 to 6e-13 relative. In 3.2 the speed-up did not change
  the output.

**Trueform.** Every output is closed. 0-4 outputs per cell contain a
zero-area triangle.

**Crater.**

- All lanes: 0 boundary, 0 non-manifold and 0 orientation-conflict edges on
  every audited output.
- The audit's `closed_manifold` flag is false on 2-4 outputs per x10 cell, 96
  audit records in all. Every one of them has only 1-4 needle facets: facets
  whose relative area falls below the audit threshold once the exact result is
  rounded to f64.
- The run's `invalid_outputs` list counts needle facets the same way. Example,
  Giant x1: 34-38 of 508 outputs on cpu-only and gpu-cpu, 0 on gpu-only.
- No lane reports a materialize mismatch.
- MeshLib's degenerate test is exact zero area. Crater's needle test is
  stricter, a relative-area threshold. The two "degenerate" columns therefore
  do not measure the same thing.

**Agreement with MeshLib 3.2 per pose** (same triangle count / common poses,
max relative volume difference):

| Case | vs ML 9009f675 | vs Trueform | vs Crater cpu-only | vs gpu-cpu | vs gpu-only |
|---|---|---|---|---|---|
| small x1 Difference | 254/254, 3.6e-16 | 254/254, 4.7e-10 | 254/254, 3.1e-09 | 254/254, 3.1e-09 | 254/254, 2.2e-09 |
| medium x1 Difference | 254/254, 5.0e-16 | 253/254, 4.5e-11 | 253/254, 2.6e-09 | 253/254, 2.6e-09 | 253/254, 2.6e-09 |
| huge x1 Difference | 84/84, 3.4e-16 | 64/64, 2.9e-11 | 253/254, 2.6e-09 | 253/254, 2.6e-09 | 253/254, 2.6e-09 |
| giant x1 Difference | 27/27, 3.4e-16 | 27/27, 2.1e-11 | 122/127, 2.6e-09 | 122/127, 2.6e-09 | 122/127, 2.6e-09 |
| small x10 Difference | 520/520, 3.8e-16 | 520/520, 1.9e-09 | 520/520, 3.9e-09 | 520/520, 3.9e-09 | 520/520, 3.1e-09 |
| medium x10 Difference | 520/520, 1.5e-15 | 518/520, 3.2e-10 | 518/520, 2.8e-09 | 518/520, 2.8e-09 | 518/520, 2.6e-09 |
| huge x10 Difference | 70/70, 3.4e-16 | 60/60, 2.9e-11 | 160/160, 2.6e-09 | 160/160, 2.6e-09 | 160/160, 2.6e-09 |
| giant x10 Difference | 30/30, 3.4e-16 | 30/30, 2.1e-11 | 106/110, 2.6e-09 | 106/110, 2.6e-09 | 106/110, 2.6e-09 |
| small x1 Union | 254/254, 2.4e-13 | 253/254, 2.9e-10 | 253/254, 1.4e-08 | 253/254, 1.4e-08 | 253/254, 7.8e-09 |
| medium x1 Union | 254/254, 3.0e-14 | 253/254, 4.5e-11 | 253/254, 1.4e-08 | 253/254, 1.4e-08 | 253/254, 8.1e-09 |
| huge x1 Union | 84/84, 3.6e-16 | 64/64, 2.2e-11 | 253/254, 1.4e-08 | 253/254, 1.4e-08 | 253/254, 8.1e-09 |
| giant x1 Union | 27/27, 9.6e-14 | 27/27, 1.3e-11 | 122/127, 1.4e-08 | 122/127, 1.4e-08 | 122/127, 8.1e-09 |
| small x10 Union | 520/520, 2.4e-13 | 519/520, 1.0e-09 | 519/520, 1.9e-08 | 519/520, 1.9e-08 | 519/520, 1.3e-08 |
| medium x10 Union | 520/520, 3.0e-14 | 518/520, 2.4e-10 | 518/520, 1.8e-08 | 518/520, 1.8e-08 | 518/520, 1.2e-08 |
| huge x10 Union | 70/70, 3.6e-16 | 60/60, 2.2e-11 | 160/160, 1.4e-08 | 160/160, 1.4e-08 | 160/160, 1.2e-08 |
| giant x10 Union | 30/30, 9.6e-14 | 30/30, 1.3e-11 | 106/110, 1.4e-08 | 106/110, 1.4e-08 | 106/110, 1.2e-08 |
| small x1 Intersection | 254/254, 2.6e-14 | 254/254, 7.8e-10 | 254/254, 4.4e-09 | 254/254, 4.4e-09 | 254/254, 3.9e-09 |
| medium x1 Intersection | 254/254, 2.9e-15 | 253/254, 1.2e-10 | 253/254, 4.4e-09 | 253/254, 4.4e-09 | 253/254, 4.0e-09 |
| huge x1 Intersection | 84/84, 4.3e-16 | 64/64, 7.6e-11 | 252/254, 4.3e-09 | 252/254, 4.3e-09 | 252/254, 4.1e-09 |
| giant x1 Intersection | 27/27, 2.7e-16 | 27/27, 4.6e-11 | 121/127, 4.3e-09 | 121/127, 4.3e-09 | 121/127, 4.0e-09 |
| small x10 Intersection | 520/520, 5.6e-13 | 520/520, 3.7e-09 | 520/520, 6.2e-09 | 520/520, 6.2e-09 | 520/520, 4.2e-09 |
| medium x10 Intersection | 520/520, 2.9e-15 | 518/520, 5.9e-10 | 518/520, 4.4e-09 | 518/520, 4.4e-09 | 518/520, 4.4e-09 |
| huge x10 Intersection | 70/70, 4.3e-16 | 60/60, 7.6e-11 | 159/160, 4.3e-09 | 159/160, 4.3e-09 | 159/160, 4.3e-09 |
| giant x10 Intersection | 30/30, 2.7e-16 | 30/30, 4.6e-11 | 105/110, 4.3e-09 | 105/110, 4.3e-09 | 105/110, 4.0e-09 |

Where triangle counts differ, the differences are a few triangles around
near-coincident intersection points (for example Giant x1: 122 of 127 poses
equal). Volumes still agree to about 1e-8.

**Float and exact.**

- MeshLib stores vertex coordinates as 32-bit floats. The f64 fixtures are
  converted on load, and new intersection vertices are rounded to float.
- Crater computes the Boolean exactly and rounds the result to f64 once.
- The volume differences in the table (1e-9 to 2e-8) are the size of that
  float rounding.
- MeshLib produced well-formed, closed results on every pose here. The
  difference is in the number model, not in output quality on these
  fixtures. Callers who need bit-for-bit reproducible exact results, or
  coordinates beyond float precision, should weigh that difference.

## Secondary screen (x1, Huge and Giant)

Both screens use the same fixtures and timed span as the existing MeshLib
9009f675 runners (`slicing_screen.cpp`, `level_set_bench.cpp`). The 3.2
versions are ports of those runners onto the Rust crate, in
`meshlib32_features.rs`. Crater numbers come from the wave-12 development
screens, which are not certified.

Each screen ran as one GPU-lock hold. Order: ml32, ml31, Crater (two process
runs), ml31, ml32. Each Crater process runs every lane twice, in reversed
order. Every value below is reported per run.

### Plane slice

The plane is z = 0.125, through the `dgrid` Huge (523,264 triangles) and
Giant (2,651,904 triangles) meshes.

- MeshLib uses `extractXYPlaneSections` with a prebuilt AABB tree.
- Crater uses its prepared state.
- Neither tree build nor preparation is timed.
- 600 samples.

Hold 17:42:09-17:43:17Z, 68 s. Gate: typeperf 15% on the fourth try. Load at
lock: 11%.

| Size | Engine | median (ms) | p95 (ms) |
|---|---|---|---|
| Huge | MeshLib 3.2 | 0.154 / 0.177 | 0.215 / 0.224 |
| Huge | MeshLib 9009f675 | 0.368 / 0.396 | 0.532 / 0.521 |
| Huge | Crater gpu-only | 0.178-0.215 | 0.216-0.273 |
| Huge | Crater gpu-cpu | 0.233-0.280 | 0.282-0.338 |
| Huge | Crater cpu-only | 1.96-2.17 | 2.37-3.84 |
| Giant | MeshLib 3.2 | 0.469 / 0.440 | 0.626 / 0.573 |
| Giant | MeshLib 9009f675 | 1.620 / 1.454 | 2.040 / 1.929 |
| Giant | Crater gpu-only | 0.245-0.255 | 0.271-0.320 |
| Giant | Crater gpu-cpu | 0.345-0.421 | 0.583-0.773 |
| Giant | Crater cpu-only | 10.09-10.99 | 11.65-16.55 |

- **3.2 against 9009f675:** 2.2-2.4x faster at Huge and 3.3-3.5x at Giant.
- **Output.** Both versions produce the same loops and points: 1 loop of 2,631
  points at Huge and 1 loop of 5,909 points at Giant. Crater reports 1 polyline
  of 2,630 and 5,908 segments, the same closed loop.
- **Huge goes to MeshLib 3.2.** It beats every Crater lane: gpu-only reaches
  0.72-0.99x of it, gpu-cpu 0.55-0.76x.
- **Giant goes to Crater's GPU lanes.**
  - gpu-only: 1.7-1.9x on the median.
  - gpu-cpu: 1.05-1.36x on the median, while its p95 (0.58-0.77 ms) is level
    with or behind MeshLib 3.2's (0.57-0.63 ms).
  - cpu-only is 21-25x slower than MeshLib 3.2 at Giant.

### Level set

The input is a dense scalar volume: `scratch-levelset` volumes at dimension
129 (Huge) and 256 (Giant), iso 0.

- MeshLib uses `marchingCubesAsTriMesh(SimpleVolume)` with
  `CachingMode::None`, 500 samples.
- Crater `level-set-extract` takes 500 samples per GPU lane. Its cpu-only lane
  is time-capped, at 153-177 samples for Huge and 30-36 for Giant.

Hold 17:44:49-17:47:35Z, 166 s, within the 3-min limit. Gate: typeperf 13%.
The 3-s sample at lock was 52%.

| Size | Engine | median (ms) | p95 (ms) | output triangles |
|---|---|---|---|---|
| Huge | MeshLib 3.2 | 2.18 / 3.09 | 2.37 / 3.98 | 60,152 |
| Huge | MeshLib 9009f675 | 2.79 / 3.72 | 3.36 / 4.74 | 60,152 |
| Huge | Crater gpu-only | 0.379-0.413 | 0.432-0.471 | 179,952 |
| Huge | Crater gpu-cpu | 2.01-2.10 | 4.70-5.21 | 179,952 |
| Huge | Crater cpu-only | 44.4-49.0 | 48.4-74.0 | 179,952 |
| Giant | MeshLib 3.2 | 20.63 / 14.59 | 23.33 / 16.62 | 239,372 |
| Giant | MeshLib 9009f675 | 24.37 / 17.72 | 27.36 / 19.88 | 239,372 |
| Giant | Crater gpu-only | 1.42-1.43 | 4.84-4.98 | 716,280 |
| Giant | Crater gpu-cpu | 6.14-6.38 | 9.79-10.33 | 716,280 |
| Giant | Crater cpu-only | 228-264 | 258-342 | 716,280 |

- **3.2 against 9009f675:** 1.18-1.28x faster, comparing runs that sat next to
  each other in the hold.
- **Run-to-run spread.** Both MeshLib versions moved about 30% between their
  two runs. The comparison within each pair is stable.
- **Output differs.** The two MeshLib versions produce identical meshes.
  Crater's extractor triangulates through Freudenthal tetrahedra and emits
  3.0x the triangles over the same active cells. These are different surface
  meshes of the same iso-surface, not the same output.
- **Medians.**
  - Crater gpu-only is 5.3-8.2x faster than MeshLib 3.2 at Huge and 10-14.5x
    at Giant.
  - gpu-cpu is 1.04-1.54x faster at Huge and 2.3-3.4x at Giant.
  - Crater cpu-only is 11-22x slower than MeshLib 3.2.

<!-- w14r:begin -->
## MeshLib 3.2.0.29 and the remaining features (wave 14 resume, 2026-11-15)

MeshLib published 3.2.0.29 on 2026-11-15 (GitHub release 10:23 UTC, crate
`meshlib` 3.2.0-29 on crates.io 10:24 UTC). From this section on, 3.2.0.29 is
the MeshLib version Crater is compared against. MeshLib 3.2.0.3, the version
of the sections above, ran in the same holds, so every table shows what the
update changed.

Crater is the merged tree, `origin/dev` 06097e14, with its current screens. No
Crater library code was changed.

Raw data: `benchmarks/reports/runs/2026-11-15-windows-w14r-meshlib-3.2/`.

### What MeshLib says 3.2.0.29 sped up

The [release notes](https://github.com/MeshInspector/MeshLib/releases/tag/v3.2.0.29)
list four performance items (our summary, not a quotation):

- AABB tree construction is 29-61% faster on one thread and builds the same
  tree.
- A Boolean on a mesh that has no cached tree builds a temporary tree over
  only the faces near the other mesh; the notes give up to 2x for a small tool
  cutting a big model.
- Deleting few faces from a large topology touches only the affected
  elements, which the notes say speeds up Booleans on big meshes.
- Fewer heap allocations in the Boolean and the distance functions, and
  32-byte half-edge records.

The crate's API changed in one place our runners could have touched:
`AABBTree::construct` became `construct_1`, next to a new `construct_2` that
builds a tree from a triangle soup. The runners do not call it, so the same
runner sources compile against 3.2.0-29 unchanged. Only the version strings in
their labels were updated.

**What this means for our timed span.** The Boolean runner calls
`boolean_with_xf` on the same two prepared meshes for every pose, passed by
reference. The crate's documentation says that this variant builds the whole
trees on the first call and caches them in the meshes, and that the
temporary tree belongs to the variant that consumes its inputs. So:

- the warm samples never build a tree;
- the faster tree build can show only in the one-hit column;
- the temporary-tree item does not apply to this span at all. The consuming
  variant was not measured: it is a different contract (the caller gives up
  both inputs on every call) from the one the 2026-11-14 run established.

**Provenance.**

- Crate `meshlib-3.2.0-29.crate`, 2,119,819 bytes, SHA256 `674eeaa4...52274`,
  equal to the crates.io checksum.
- Native package `meshlib_v3.2.0.29_native_windows-x86_64.zip`, 23,374,159
  bytes, from the GitHub release named in the crate's `native.txt`. Its SHA256
  `b7834d35...6323` matched `native.txt` before any timing, and the crate's
  `build.rs` checked it again.
- Everything sits in its own tree,
  `C:/BoolComputeTrueformRunners/meshlib-rust-3.2.0-29/`, with its own cache
  and target directory. The 3.2.0-3 tree and its binaries are untouched; the
  3.2.0.3 Boolean runner is the binary of the 2026-11-14 report.
- The prebuilt DLLs report `GetMRVersionString` = "Nov 15 2026".
- No MeshLib binaries are committed. Hashes are in `build-info.json`.

### Headline: exact Boolean (wave 14 resume)

- **3.2.0.29 against 3.2.0.3.** Warm medians, op+export, are 1.00-1.14x faster
  across the 24 cells: 1.01-1.08x at Small, 1.00-1.10x at Medium, 1.02-1.10x
  at Huge and 1.06-1.14x at Giant. The Boolean span alone is 1.00-1.18x
  faster. This is a single-digit to low-teens gain, far smaller than the step
  from 9009f675 to 3.2.0.3.
- **One-hit.** The first call, which builds and caches the AABB trees, is
  1.17-1.26x faster at Huge x1 and 1.25-1.28x at Giant x1. That is where the
  faster tree build shows.
- **Outputs are unchanged.** Both versions produce the same triangle count on
  every pose and bit-identical volumes.
- **Crater against 3.2.0.29, medians.**
  - Small: MeshLib is ahead on every lane, as before (cpu-only 0.65-0.73x,
    GPU lanes 0.41-0.48x).
  - Medium: about even. cpu-only 0.95-1.08x, gpu-only 0.88-1.14x, gpu-cpu
    0.72-0.97x.
  - Huge: Crater leads 2.09-2.37x on cpu-only, 2.04-2.28x on gpu-cpu and
    2.62-3.13x on gpu-only.
  - Giant: Crater leads 2.99-4.57x on cpu-only, 3.02-4.83x on gpu-cpu and
    4.81-6.95x on gpu-only.
- **Three lane-cells changed sides,** all at Medium x1 and all within 5% of
  parity: Difference cpu-only (1.02x to 0.98x), Union gpu-cpu (1.07x to 0.97x)
  and Intersection cpu-only (1.00x to 0.95x).
- **Crater's lead shrank wherever it had one:** by 2-12% in all 36 Huge and
  Giant lane-cells. Two of them fell below 5x: Giant x1 Intersection
  gpu-cpu (5.16x to 4.83x) and Giant x10 Union gpu-only (5.49x to 4.81x).

### Exact Boolean: method (wave 14 resume)

Same method and timed span as the 2026-11-14 run ("Method" above): the same
fixed-cutter fixtures, pose sequence, request/result protocol (schema 5),
`operation_ms + export_ms` for MeshLib, `run --cutter fixed --audits 1` for
Crater, and the same iterations and warmups per cell. Differences:

- **Engines.** MeshLib 3.2.0.29, MeshLib 3.2.0.3 and Crater's three lanes.
  MeshLib 9009f675 and Trueform were not re-run.
- **Crater binary.** `boolean-three-lane-screen` built from `origin/dev`
  06097e14 (the 2026-11-14 run used 55a3b091). The screen's timed span is
  unchanged between the two commits.
- **Order.** Round 1: 3.2.0.29, 3.2.0.3, cpu-only, gpu-cpu, gpu-only. Round 2:
  the reverse. Both rounds of a cell run in the same hold, at every size.
- **Tail.** p99 with 500 or more pooled samples, otherwise the maximum,
  marked "(max)". The 2026-11-14 tables switched at 100 samples.
- **Load gate.** A 30-s CPU mean before each hold, up to four tries, then the
  hold proceeds and the load is recorded.

| Cell | Crater (each lane) | MeshLib 3.2.0.29 | MeshLib 3.2.0.3 |
|---|---|---|---|
| Small x1, Medium x1, Huge x1 | 500 | 500 | 500 |
| Giant x1 | 500 | 250 | 250 |
| Small x10, Medium x10 | 100 | 100 | 100 |
| Huge x10 | 60 | 30 | 30 |
| Giant x10 | 40 | 20 | 20 |

**Host load.** 13 holds, 22:10-23:03 UTC. Other agents were compiling for most
of that time (0-5 compiler processes at the gates). The 30-s CPU mean passed
the 20% gate before 5 holds; the other 8 proceeded after four tries at
22-39%. The 3-s mean at lock was 11-33%. All engines of a cell ran interleaved
in the same hold, so ratios inside a cell remain comparable; absolute times
may be inflated. Free RAM never fell below 31.4 GiB. Holds lasted 45-139 s.
Per-hold values are in `boolean/holds.jsonl`.

### Exact Boolean: MeshLib 3.2.0.29 against 3.2.0.3 (wave 14 resume)

Median, p95 and tail are op+export, in ms. "op-only" is the median of
`operation_ms`. Each ratio is the 3.2.0.3 time divided by the 3.2.0.29 time,
so above 1x the new version is faster. One-hit is the mean of the two rounds'
first calls.

By size (range over the three operations):

| Size | 3.2.0.3 / 3.2.0.29 median | p95 | op-only median | one-hit |
|---|---|---|---|---|
| Small x1 | 1.04-1.08x | 0.93-1.02x | 1.03-1.08x | 0.96-1.45x |
| Medium x1 | 1.04-1.10x | 0.84-1.17x | 1.05-1.11x | 1.00-1.11x |
| Huge x1 | 1.08-1.10x | 1.06-1.09x | 1.11-1.14x | 1.17-1.26x |
| Giant x1 | 1.07-1.10x | 1.03-1.09x | 1.08-1.14x | 1.25-1.28x |
| Small x10 | 1.01-1.06x | 1.01-1.14x | 1.00-1.05x | 0.99-1.14x |
| Medium x10 | 1.00-1.05x | 0.91-1.11x | 1.00-1.06x | 1.02-1.09x |
| Huge x10 | 1.02-1.10x | 1.04-1.10x | 1.04-1.13x | 1.13-1.17x |
| Giant x10 | 1.06-1.14x | 1.05-1.21x | 1.08-1.18x | 1.08-1.17x |
| **All 24 cells** | 1.00-1.14x | 0.84-1.21x | 1.00-1.18x | 0.96-1.45x |

Per cell:

| Case | 3.2.0.29 median | 3.2.0.3 median | 3.2.0.3 / 3.2.0.29 median | p95 | tail | 3.2.0.29 op-only median | 3.2.0.3 op-only median | op-only ratio | 3.2.0.29 one-hit | 3.2.0.3 one-hit | one-hit ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| small x1 Difference | 1.974 | 2.048 | 1.04x | 1.02x | 1.14x | 1.789 | 1.874 | 1.05x | 6.359 | 6.084 | 0.96x |
| medium x1 Difference | 2.618 | 2.721 | 1.04x | 0.93x | 0.80x | 2.215 | 2.320 | 1.05x | 6.442 | 7.077 | 1.10x |
| huge x1 Difference | 12.76 | 13.81 | 1.08x | 1.09x | 1.09x | 8.603 | 9.515 | 1.11x | 26.99 | 31.47 | 1.17x |
| giant x1 Difference | 56.31 | 61.85 | 1.10x | 1.08x | 1.11x (max) | 37.17 | 42.29 | 1.14x | 123.6 | 158.1 | 1.28x |
| small x10 Difference | 21.01 | 21.19 | 1.01x | 1.10x | 1.12x (max) | 19.23 | 19.28 | 1.00x | 28.78 | 28.43 | 0.99x |
| medium x10 Difference | 26.41 | 27.67 | 1.05x | 1.11x | 1.12x (max) | 22.32 | 23.55 | 1.06x | 32.59 | 33.32 | 1.02x |
| huge x10 Difference | 121.0 | 132.5 | 1.10x | 1.10x | 1.11x (max) | 81.00 | 90.83 | 1.12x | 139.0 | 159.0 | 1.14x |
| giant x10 Difference | 592.1 | 648.0 | 1.09x | 1.12x | 1.07x (max) | 393.4 | 445.9 | 1.13x | 686.6 | 784.8 | 1.14x |
| small x1 Union | 2.055 | 2.148 | 1.05x | 1.02x | 1.03x | 1.894 | 1.955 | 1.03x | 5.554 | 8.080 | 1.45x |
| medium x1 Union | 3.156 | 3.463 | 1.10x | 1.17x | 1.42x | 2.652 | 2.933 | 1.11x | 7.627 | 7.621 | 1.00x |
| huge x1 Union | 12.55 | 13.81 | 1.10x | 1.06x | 1.03x | 8.395 | 9.530 | 1.14x | 26.91 | 31.46 | 1.17x |
| giant x1 Union | 56.68 | 60.69 | 1.07x | 1.09x | 1.13x (max) | 37.29 | 41.54 | 1.11x | 121.5 | 155.1 | 1.28x |
| small x10 Union | 21.77 | 22.99 | 1.06x | 1.01x | 1.06x (max) | 20.13 | 21.12 | 1.05x | 28.08 | 32.07 | 1.14x |
| medium x10 Union | 26.53 | 27.28 | 1.03x | 0.91x | 0.85x (max) | 22.38 | 23.06 | 1.03x | 31.57 | 34.32 | 1.09x |
| huge x10 Union | 120.9 | 133.0 | 1.10x | 1.10x | 1.09x (max) | 80.82 | 91.56 | 1.13x | 138.1 | 161.7 | 1.17x |
| giant x10 Union | 585.9 | 669.3 | 1.14x | 1.21x | 1.20x (max) | 390.0 | 459.3 | 1.18x | 668.5 | 779.4 | 1.17x |
| small x1 Intersection | 2.101 | 2.263 | 1.08x | 0.93x | 0.75x | 1.930 | 2.092 | 1.08x | 6.673 | 7.367 | 1.10x |
| medium x1 Intersection | 2.472 | 2.597 | 1.05x | 0.84x | 0.86x | 2.234 | 2.368 | 1.06x | 6.854 | 7.630 | 1.11x |
| huge x1 Intersection | 10.83 | 11.77 | 1.09x | 1.07x | 0.99x | 9.006 | 9.993 | 1.11x | 23.26 | 29.22 | 1.26x |
| giant x1 Intersection | 49.32 | 52.65 | 1.07x | 1.03x | 1.09x (max) | 40.95 | 44.33 | 1.08x | 115.2 | 143.4 | 1.25x |
| small x10 Intersection | 19.98 | 20.54 | 1.03x | 1.14x | 1.16x (max) | 18.27 | 18.82 | 1.03x | 26.80 | 28.11 | 1.05x |
| medium x10 Intersection | 24.31 | 24.20 | 1.00x | 0.99x | 1.02x (max) | 22.23 | 22.16 | 1.00x | 30.30 | 31.34 | 1.03x |
| huge x10 Intersection | 116.7 | 119.2 | 1.02x | 1.04x | 1.06x (max) | 97.91 | 101.5 | 1.04x | 127.5 | 144.2 | 1.13x |
| giant x10 Intersection | 504.1 | 535.2 | 1.06x | 1.05x | 1.07x (max) | 418.8 | 453.3 | 1.08x | 595.8 | 640.5 | 1.08x |

- **Medians and op-only** improve in every cell except Medium x10
  Intersection, which is level (1.00x).
- **p95** is not uniformly better at Small and Medium x1 (0.84-1.17x). Those
  cells run in about 2-3 ms, and the host was loaded; the medians are the
  steadier figure there.
- **One-hit** at Small and Medium is two calls per cell and scatters
  (0.96-1.45x). At Huge and Giant it is consistently 1.08-1.28x.
- The temporary-tree change of the release notes does not apply to this
  span (see "What this means for our timed span" above).

### Exact Boolean: Crater against MeshLib 3.2.0.29 (wave 14 resume)

Each value is the MeshLib median divided by the Crater lane's median, from the
same hold. Above 1x, Crater is faster. The "(vs 3.2.0.3)" columns show the
same lane against the older version, so the pair shows what the update
changed.

By size (range over the three operations):

| Size | cpu-only vs 3.2.0.29 | (vs 3.2.0.3) | gpu-cpu vs 3.2.0.29 | (vs 3.2.0.3) | gpu-only vs 3.2.0.29 | (vs 3.2.0.3) |
|---|---|---|---|---|---|---|
| Small x1 | 0.66-0.71x | 0.71-0.73x | 0.41-0.45x | 0.43-0.47x | 0.45-0.48x | 0.48-0.50x |
| Medium x1 | 0.95-1.08x | 1.00-1.19x | 0.72-0.97x | 0.76-1.07x | 0.88-1.03x | 0.92-1.13x |
| Huge x1 | 2.10-2.37x | 2.28-2.61x | 2.04-2.22x | 2.22-2.44x | 2.71-3.13x | 2.94-3.39x |
| Giant x1 | 3.78-4.57x | 4.04-4.88x | 3.66-4.83x | 3.92-5.16x | 5.54-6.73x | 5.91-7.24x |
| Small x10 | 0.65-0.73x | 0.66-0.77x | 0.41-0.45x | 0.42-0.48x | 0.44-0.48x | 0.45-0.50x |
| Medium x10 | 1.03-1.07x | 1.02-1.10x | 0.88-0.94x | 0.88-0.97x | 1.04-1.14x | 1.04-1.17x |
| Huge x10 | 2.09-2.19x | 2.24-2.38x | 2.25-2.28x | 2.33-2.49x | 2.62-2.79x | 2.68-3.05x |
| Giant x10 | 2.99-4.44x | 3.41-4.72x | 3.02-4.60x | 3.45-4.88x | 4.81-6.95x | 5.49-7.60x |

Per cell:

| Case | cpu-only vs 3.2.0.29 | cpu-only vs 3.2.0.3 | gpu-cpu vs 3.2.0.29 | gpu-cpu vs 3.2.0.3 | gpu-only vs 3.2.0.29 | gpu-only vs 3.2.0.3 |
|---|---|---|---|---|---|---|
| small x1 Difference | 0.71x | 0.73x | 0.45x | 0.47x | 0.47x | 0.49x |
| medium x1 Difference | 0.98x | 1.02x | 0.73x | 0.76x | 0.95x | 0.99x |
| huge x1 Difference | 2.35x | 2.54x | 2.10x | 2.27x | 3.13x | 3.39x |
| giant x1 Difference | 3.85x | 4.23x | 3.74x | 4.11x | 6.59x | 7.24x |
| small x10 Difference | 0.70x | 0.71x | 0.42x | 0.42x | 0.47x | 0.47x |
| medium x10 Difference | 1.04x | 1.09x | 0.93x | 0.97x | 1.05x | 1.10x |
| huge x10 Difference | 2.09x | 2.29x | 2.27x | 2.49x | 2.79x | 3.05x |
| giant x10 Difference | 3.60x | 3.94x | 3.66x | 4.00x | 6.95x | 7.60x |
| small x1 Union | 0.68x | 0.71x | 0.41x | 0.43x | 0.48x | 0.50x |
| medium x1 Union | 1.08x | 1.19x | 0.97x | 1.07x | 1.03x | 1.13x |
| huge x1 Union | 2.37x | 2.61x | 2.22x | 2.44x | 3.05x | 3.36x |
| giant x1 Union | 3.78x | 4.04x | 3.66x | 3.92x | 6.73x | 7.20x |
| small x10 Union | 0.73x | 0.77x | 0.45x | 0.48x | 0.48x | 0.50x |
| medium x10 Union | 1.07x | 1.10x | 0.94x | 0.97x | 1.14x | 1.17x |
| huge x10 Union | 2.17x | 2.38x | 2.25x | 2.48x | 2.64x | 2.91x |
| giant x10 Union | 2.99x | 3.41x | 3.02x | 3.45x | 4.81x | 5.49x |
| small x1 Intersection | 0.66x | 0.71x | 0.43x | 0.46x | 0.45x | 0.48x |
| medium x1 Intersection | 0.95x | 1.00x | 0.72x | 0.76x | 0.88x | 0.92x |
| huge x1 Intersection | 2.10x | 2.28x | 2.04x | 2.22x | 2.71x | 2.94x |
| giant x1 Intersection | 4.57x | 4.88x | 4.83x | 5.16x | 5.54x | 5.91x |
| small x10 Intersection | 0.65x | 0.66x | 0.41x | 0.42x | 0.44x | 0.45x |
| medium x10 Intersection | 1.03x | 1.02x | 0.88x | 0.88x | 1.04x | 1.04x |
| huge x10 Intersection | 2.19x | 2.24x | 2.28x | 2.33x | 2.62x | 2.68x |
| giant x10 Intersection | 4.44x | 4.72x | 4.60x | 4.88x | 5.82x | 6.18x |

#### Cells that changed sides or lost lead

**MeshLib newly ahead (3 lane-cells):**

- Medium x1 Difference cpu-only (1.02x -> 0.98x)
- Medium x1 Union gpu-cpu (1.07x -> 0.97x)
- Medium x1 Intersection cpu-only (1.00x -> 0.95x)

**MeshLib ahead against both versions (25 lane-cells), 3.2.0.3 ratio -> 3.2.0.29 ratio:**

- Small x1 Difference cpu-only (0.73x -> 0.71x)
- Small x1 Difference gpu-cpu (0.47x -> 0.45x)
- Small x1 Difference gpu-only (0.49x -> 0.47x)
- Small x1 Union cpu-only (0.71x -> 0.68x)
- Small x1 Union gpu-cpu (0.43x -> 0.41x)
- Small x1 Union gpu-only (0.50x -> 0.48x)
- Small x1 Intersection cpu-only (0.71x -> 0.66x)
- Small x1 Intersection gpu-cpu (0.46x -> 0.43x)
- Small x1 Intersection gpu-only (0.48x -> 0.45x)
- Medium x1 Difference gpu-cpu (0.76x -> 0.73x)
- Medium x1 Difference gpu-only (0.99x -> 0.95x)
- Medium x1 Intersection gpu-cpu (0.76x -> 0.72x)
- Medium x1 Intersection gpu-only (0.92x -> 0.88x)
- Small x10 Difference cpu-only (0.71x -> 0.70x)
- Small x10 Difference gpu-cpu (0.42x -> 0.42x)
- Small x10 Difference gpu-only (0.47x -> 0.47x)
- Small x10 Union cpu-only (0.77x -> 0.73x)
- Small x10 Union gpu-cpu (0.48x -> 0.45x)
- Small x10 Union gpu-only (0.50x -> 0.48x)
- Small x10 Intersection cpu-only (0.66x -> 0.65x)
- Small x10 Intersection gpu-cpu (0.42x -> 0.41x)
- Small x10 Intersection gpu-only (0.45x -> 0.44x)
- Medium x10 Difference gpu-cpu (0.97x -> 0.93x)
- Medium x10 Union gpu-cpu (0.97x -> 0.94x)
- Medium x10 Intersection gpu-cpu (0.88x -> 0.88x)

**Crater still ahead, by less (42 lane-cells).** **Crater ahead by the same or more (2 lane-cells):**

- Medium x10 Intersection cpu-only (1.02x -> 1.03x)
- Medium x10 Intersection gpu-only (1.04x -> 1.04x)

The 42 lane-cells where Crater is still ahead by less are all 36 Huge and
Giant lane-cells and 6 Medium ones. Every Huge and Giant ratio fell by 2-12%,
the size of the version speed-up in that cell. The largest drops are at Giant x10 Union (cpu-only 3.41x to 2.99x,
gpu-cpu 3.45x to 3.02x, gpu-only 5.49x to 4.81x).

Against the 2026-11-14 run, the same-hold ratios to 3.2.0.3 are close but not
identical: the Crater binary is now 06097e14 and the host was busier. The
visible difference is Medium x1 gpu-cpu, 0.76x on Difference and Intersection
here against 1.01x and 0.92x then.

### Exact Boolean: per-op tables (wave 14 resume)

All times in ms. Columns as in the 2026-11-14 tables above, except that the
tail is p99 only with 500 or more pooled samples and the last column gives
median and p95 ratios against MeshLib 3.2.0.29.

#### Exact Boolean Difference (wave 14 resume)

| Case | Engine | one-hit | median | p95 | p99 / max | n | output triangles (min-max) | outputs checked / not closed / with degenerate facets | MeshLib 3.2.0.29 / Crater lane (median / p95) |
|---|---|---|---|---|---|---|---|---|---|
| small x1 | MeshLib 3.2.0.29 (Rust) | 6.359 | 1.974 | 2.511 | 2.824 | 500 | 14170-17202 | 508 / 0 / 0 |  |
| small x1 | MeshLib 3.2.0.3 (Rust) | 6.084 | 2.048 | 2.561 | 3.206 | 500 | 14170-17202 | 508 / 0 / 0 |  |
| small x1 | Crater cpu-only | 6.104 | 2.789 | 3.952 | 6.743 | 500 | 14170-17202 | 508 / 0 / 10 | 0.71x / 0.64x |
| small x1 | Crater gpu-cpu (GPU->CPU) | 6.908 | 4.397 | 6.054 | 9.089 | 500 | 14170-17202 | 508 / 0 / 10 | 0.45x / 0.41x |
| small x1 | Crater gpu-only (GPU) | 6.560 | 4.186 | 5.766 | 8.724 | 500 | 14170-17202 | 508 / 0 / 0 | 0.47x / 0.44x |
| medium x1 | MeshLib 3.2.0.29 (Rust) | 6.442 | 2.618 | 4.612 | 6.460 | 500 | 39642-42716 | 508 / 0 / 0 |  |
| medium x1 | MeshLib 3.2.0.3 (Rust) | 7.077 | 2.721 | 4.282 | 5.176 | 500 | 39642-42716 | 508 / 0 / 0 |  |
| medium x1 | Crater cpu-only | 6.167 | 2.659 | 4.133 | 4.852 | 500 | 39642-42716 | 508 / 0 / 2 | 0.98x / 1.12x |
| medium x1 | Crater gpu-cpu (GPU->CPU) | 5.998 | 3.572 | 4.895 | 5.570 | 500 | 39642-42716 | 508 / 0 / 2 | 0.73x / 0.94x |
| medium x1 | Crater gpu-only (GPU) | 5.990 | 2.742 | 3.585 | 3.986 | 500 | 39642-42716 | 508 / 0 / 0 | 0.95x / 1.29x |
| huge x1 | MeshLib 3.2.0.29 (Rust) | 26.99 | 12.76 | 15.01 | 16.09 | 500 | 454484-458794 | 508 / 0 / 0 |  |
| huge x1 | MeshLib 3.2.0.3 (Rust) | 31.47 | 13.81 | 16.39 | 17.61 | 500 | 454484-458794 | 508 / 0 / 0 |  |
| huge x1 | Crater cpu-only | 9.016 | 5.429 | 8.293 | 9.136 | 500 | 454484-458794 | 508 / 0 / 8 | 2.35x / 1.81x |
| huge x1 | Crater gpu-cpu (GPU->CPU) | 8.972 | 6.071 | 7.088 | 8.869 | 500 | 454484-458794 | 508 / 0 / 8 | 2.10x / 2.12x |
| huge x1 | Crater gpu-only (GPU) | 6.212 | 4.075 | 5.069 | 5.742 | 500 | 454484-458794 | 508 / 0 / 0 | 3.13x / 2.96x |
| giant x1 | MeshLib 3.2.0.29 (Rust) | 123.6 | 56.31 | 63.28 | 75.55 (max) | 250 | 2245922-2248502 | 254 / 0 / 0 |  |
| giant x1 | MeshLib 3.2.0.3 (Rust) | 158.1 | 61.85 | 68.07 | 83.62 (max) | 250 | 2245922-2248502 | 254 / 0 / 0 |  |
| giant x1 | Crater cpu-only | 21.91 | 14.61 | 23.30 | 32.85 | 500 | 2235576-2248502 | 508 / 0 / 38 | 3.85x / 2.72x |
| giant x1 | Crater gpu-cpu (GPU->CPU) | 17.70 | 15.05 | 21.03 | 29.22 | 500 | 2235576-2248502 | 508 / 0 / 38 | 3.74x / 3.01x |
| giant x1 | Crater gpu-only (GPU) | 15.39 | 8.544 | 10.36 | 12.60 | 500 | 2235576-2248502 | 508 / 0 / 0 | 6.59x / 6.11x |
| small x10 | MeshLib 3.2.0.29 (Rust) | 28.78 | 21.01 | 23.62 | 26.32 (max) | 100 | 14170-19124 | 1040 / 0 / 0 |  |
| small x10 | MeshLib 3.2.0.3 (Rust) | 28.43 | 21.19 | 26.03 | 29.39 (max) | 100 | 14170-19124 | 1040 / 0 / 0 |  |
| small x10 | Crater cpu-only | 36.71 | 29.83 | 39.07 | 52.29 (max) | 100 | 14170-19124 | 1060 / 4 / 24 | 0.70x / 0.60x |
| small x10 | Crater gpu-cpu (GPU->CPU) | 57.05 | 50.10 | 60.39 | 68.97 (max) | 100 | 14170-19124 | 1060 / 4 / 24 | 0.42x / 0.39x |
| small x10 | Crater gpu-only (GPU) | 52.24 | 45.17 | 57.37 | 69.60 (max) | 100 | 14170-19124 | 1060 / 4 / 4 | 0.47x / 0.41x |
| medium x10 | MeshLib 3.2.0.29 (Rust) | 32.59 | 26.41 | 29.08 | 32.97 (max) | 100 | 39642-44446 | 1040 / 0 / 0 |  |
| medium x10 | MeshLib 3.2.0.3 (Rust) | 33.32 | 27.67 | 32.35 | 37.00 (max) | 100 | 39642-44446 | 1040 / 0 / 0 |  |
| medium x10 | Crater cpu-only | 32.57 | 25.36 | 28.74 | 37.79 (max) | 100 | 39642-44446 | 1060 / 0 / 4 | 1.04x / 1.01x |
| medium x10 | Crater gpu-cpu (GPU->CPU) | 33.79 | 28.38 | 32.00 | 40.65 (max) | 100 | 39642-44446 | 1060 / 0 / 4 | 0.93x / 0.91x |
| medium x10 | Crater gpu-only (GPU) | 30.96 | 25.06 | 29.00 | 36.81 (max) | 100 | 39642-44446 | 1060 / 0 / 0 | 1.05x / 1.00x |
| huge x10 | MeshLib 3.2.0.29 (Rust) | 139.0 | 121.0 | 133.4 | 133.9 (max) | 30 | 455316-458794 | 320 / 0 / 0 |  |
| huge x10 | MeshLib 3.2.0.3 (Rust) | 159.0 | 132.5 | 146.2 | 148.5 (max) | 30 | 455316-458794 | 320 / 0 / 0 |  |
| huge x10 | Crater cpu-only | 68.52 | 57.86 | 65.96 | 86.12 (max) | 60 | 454484-458794 | 660 / 4 / 12 | 2.09x / 2.02x |
| huge x10 | Crater gpu-cpu (GPU->CPU) | 58.47 | 53.29 | 67.48 | 76.39 (max) | 60 | 454484-458794 | 660 / 4 / 12 | 2.27x / 1.98x |
| huge x10 | Crater gpu-only (GPU) | 43.40 | 43.44 | 53.21 | 63.92 (max) | 60 | 454484-458794 | 660 / 4 / 4 | 2.79x / 2.51x |
| giant x10 | MeshLib 3.2.0.29 (Rust) | 686.6 | 592.1 | 657.5 | 704.6 (max) | 20 | 2247144-2248502 | 220 / 0 / 0 |  |
| giant x10 | MeshLib 3.2.0.3 (Rust) | 784.8 | 648.0 | 736.2 | 753.6 (max) | 20 | 2247144-2248502 | 220 / 0 / 0 |  |
| giant x10 | Crater cpu-only | 193.0 | 164.7 | 213.6 | 230.2 (max) | 40 | 2236020-2248502 | 440 / 4 / 30 | 3.60x / 3.08x |
| giant x10 | Crater gpu-cpu (GPU->CPU) | 183.7 | 161.9 | 235.1 | 246.9 (max) | 40 | 2236020-2248502 | 440 / 4 / 30 | 3.66x / 2.80x |
| giant x10 | Crater gpu-only (GPU) | 97.56 | 85.25 | 114.4 | 123.3 (max) | 40 | 2236020-2248502 | 440 / 4 / 4 | 6.95x / 5.75x |

#### Exact Boolean Union (wave 14 resume)

| Case | Engine | one-hit | median | p95 | p99 / max | n | output triangles (min-max) | outputs checked / not closed / with degenerate facets | MeshLib 3.2.0.29 / Crater lane (median / p95) |
|---|---|---|---|---|---|---|---|---|---|
| small x1 | MeshLib 3.2.0.29 (Rust) | 5.554 | 2.055 | 3.849 | 4.886 | 500 | 18098-20778 | 508 / 0 / 2 |  |
| small x1 | MeshLib 3.2.0.3 (Rust) | 8.080 | 2.148 | 3.912 | 5.032 | 500 | 18098-20778 | 508 / 0 / 2 |  |
| small x1 | Crater cpu-only | 5.711 | 3.021 | 4.644 | 6.906 | 500 | 18098-20778 | 508 / 0 / 10 | 0.68x / 0.83x |
| small x1 | Crater gpu-cpu (GPU->CPU) | 7.531 | 5.049 | 7.163 | 9.267 | 500 | 18098-20778 | 508 / 0 / 10 | 0.41x / 0.54x |
| small x1 | Crater gpu-only (GPU) | 6.607 | 4.322 | 5.633 | 8.535 | 500 | 18098-20778 | 508 / 0 / 0 | 0.48x / 0.68x |
| medium x1 | MeshLib 3.2.0.29 (Rust) | 7.627 | 3.156 | 4.446 | 5.451 | 500 | 43260-46070 | 508 / 0 / 0 |  |
| medium x1 | MeshLib 3.2.0.3 (Rust) | 7.621 | 3.463 | 5.181 | 7.733 | 500 | 43260-46070 | 508 / 0 / 0 |  |
| medium x1 | Crater cpu-only | 5.989 | 2.916 | 4.228 | 4.822 | 500 | 43260-46070 | 508 / 0 / 2 | 1.08x / 1.05x |
| medium x1 | Crater gpu-cpu (GPU->CPU) | 6.327 | 3.245 | 4.211 | 4.678 | 500 | 43260-46070 | 508 / 0 / 2 | 0.97x / 1.06x |
| medium x1 | Crater gpu-only (GPU) | 5.747 | 3.052 | 4.156 | 4.891 | 500 | 43260-46070 | 508 / 0 / 0 | 1.03x / 1.07x |
| huge x1 | MeshLib 3.2.0.29 (Rust) | 26.91 | 12.55 | 14.83 | 17.46 | 500 | 458700-462248 | 508 / 0 / 0 |  |
| huge x1 | MeshLib 3.2.0.3 (Rust) | 31.46 | 13.81 | 15.76 | 17.94 | 500 | 458700-462248 | 508 / 0 / 0 |  |
| huge x1 | Crater cpu-only | 8.846 | 5.292 | 8.066 | 9.267 | 500 | 458700-462248 | 508 / 0 / 12 | 2.37x / 1.84x |
| huge x1 | Crater gpu-cpu (GPU->CPU) | 9.327 | 5.662 | 6.601 | 7.697 | 500 | 458700-462248 | 508 / 0 / 12 | 2.22x / 2.25x |
| huge x1 | Crater gpu-only (GPU) | 6.448 | 4.109 | 5.138 | 6.241 | 500 | 458700-462248 | 508 / 0 / 0 | 3.05x / 2.89x |
| giant x1 | MeshLib 3.2.0.29 (Rust) | 121.5 | 56.68 | 62.77 | 66.09 (max) | 250 | 2248642-2252910 | 254 / 0 / 0 |  |
| giant x1 | MeshLib 3.2.0.3 (Rust) | 155.1 | 60.69 | 68.51 | 74.54 (max) | 250 | 2248642-2252910 | 254 / 0 / 0 |  |
| giant x1 | Crater cpu-only | 20.71 | 15.01 | 24.23 | 32.34 | 500 | 2239634-2252912 | 508 / 0 / 34 | 3.78x / 2.59x |
| giant x1 | Crater gpu-cpu (GPU->CPU) | 17.05 | 15.47 | 20.26 | 28.13 | 500 | 2239634-2252912 | 508 / 0 / 34 | 3.66x / 3.10x |
| giant x1 | Crater gpu-only (GPU) | 17.25 | 8.423 | 9.509 | 11.86 | 500 | 2239634-2252912 | 508 / 0 / 0 | 6.73x / 6.60x |
| small x10 | MeshLib 3.2.0.29 (Rust) | 28.08 | 21.77 | 27.04 | 28.40 (max) | 100 | 16400-20778 | 1040 / 0 / 2 |  |
| small x10 | MeshLib 3.2.0.3 (Rust) | 32.07 | 22.99 | 27.35 | 30.14 (max) | 100 | 16400-20778 | 1040 / 0 / 2 |  |
| small x10 | Crater cpu-only | 38.06 | 29.77 | 42.81 | 51.79 (max) | 100 | 16400-20778 | 1060 / 4 / 24 | 0.73x / 0.63x |
| small x10 | Crater gpu-cpu (GPU->CPU) | 57.36 | 48.12 | 58.00 | 74.28 (max) | 100 | 16400-20778 | 1060 / 4 / 24 | 0.45x / 0.47x |
| small x10 | Crater gpu-only (GPU) | 51.84 | 45.75 | 57.44 | 68.92 (max) | 100 | 16400-20778 | 1060 / 4 / 4 | 0.48x / 0.47x |
| medium x10 | MeshLib 3.2.0.29 (Rust) | 31.57 | 26.53 | 32.85 | 38.41 (max) | 100 | 41786-46070 | 1040 / 0 / 0 |  |
| medium x10 | MeshLib 3.2.0.3 (Rust) | 34.32 | 27.28 | 29.80 | 32.72 (max) | 100 | 41786-46070 | 1040 / 0 / 0 |  |
| medium x10 | Crater cpu-only | 28.93 | 24.81 | 29.51 | 39.59 (max) | 100 | 41786-46070 | 1060 / 0 / 4 | 1.07x / 1.11x |
| medium x10 | Crater gpu-cpu (GPU->CPU) | 35.47 | 28.14 | 31.84 | 41.73 (max) | 100 | 41786-46070 | 1060 / 0 / 4 | 0.94x / 1.03x |
| medium x10 | Crater gpu-only (GPU) | 29.58 | 23.37 | 26.07 | 37.10 (max) | 100 | 41786-46070 | 1060 / 0 / 0 | 1.14x / 1.26x |
| huge x10 | MeshLib 3.2.0.29 (Rust) | 138.1 | 120.9 | 131.2 | 135.6 (max) | 30 | 459310-462248 | 320 / 0 / 0 |  |
| huge x10 | MeshLib 3.2.0.3 (Rust) | 161.7 | 133.0 | 144.2 | 147.4 (max) | 30 | 459310-462248 | 320 / 0 / 0 |  |
| huge x10 | Crater cpu-only | 64.12 | 55.81 | 64.06 | 82.01 (max) | 60 | 457752-462248 | 660 / 4 / 18 | 2.17x / 2.05x |
| huge x10 | Crater gpu-cpu (GPU->CPU) | 56.67 | 53.62 | 62.57 | 79.94 (max) | 60 | 457752-462248 | 660 / 4 / 18 | 2.25x / 2.10x |
| huge x10 | Crater gpu-only (GPU) | 42.25 | 45.74 | 53.21 | 58.56 (max) | 60 | 457752-462248 | 660 / 4 / 4 | 2.64x / 2.47x |
| giant x10 | MeshLib 3.2.0.29 (Rust) | 668.5 | 585.9 | 637.2 | 668.9 (max) | 20 | 2248642-2252910 | 220 / 0 / 0 |  |
| giant x10 | MeshLib 3.2.0.3 (Rust) | 779.4 | 669.3 | 768.0 | 801.6 (max) | 20 | 2248642-2252910 | 220 / 0 / 0 |  |
| giant x10 | Crater cpu-only | 243.3 | 196.1 | 271.1 | 292.1 (max) | 40 | 2241032-2252912 | 440 / 4 / 28 | 2.99x / 2.35x |
| giant x10 | Crater gpu-cpu (GPU->CPU) | 193.7 | 193.8 | 271.6 | 341.1 (max) | 40 | 2241032-2252912 | 440 / 4 / 28 | 3.02x / 2.35x |
| giant x10 | Crater gpu-only (GPU) | 111.4 | 121.8 | 140.6 | 147.3 (max) | 40 | 2241032-2252912 | 440 / 4 / 4 | 4.81x / 4.53x |

#### Exact Boolean Intersection (wave 14 resume)

| Case | Engine | one-hit | median | p95 | p99 / max | n | output triangles (min-max) | outputs checked / not closed / with degenerate facets | MeshLib 3.2.0.29 / Crater lane (median / p95) |
|---|---|---|---|---|---|---|---|---|---|
| small x1 | MeshLib 3.2.0.29 (Rust) | 6.673 | 2.101 | 4.441 | 6.596 | 500 | 13538-16566 | 508 / 0 / 0 |  |
| small x1 | MeshLib 3.2.0.3 (Rust) | 7.367 | 2.263 | 4.117 | 4.947 | 500 | 13538-16566 | 508 / 0 / 0 |  |
| small x1 | Crater cpu-only | 6.975 | 3.190 | 4.988 | 7.361 | 500 | 13538-16566 | 508 / 0 / 10 | 0.66x / 0.89x |
| small x1 | Crater gpu-cpu (GPU->CPU) | 7.573 | 4.924 | 6.837 | 9.453 | 500 | 13538-16566 | 508 / 0 / 10 | 0.43x / 0.65x |
| small x1 | Crater gpu-only (GPU) | 8.991 | 4.714 | 6.896 | 9.002 | 500 | 13538-16566 | 508 / 0 / 0 | 0.45x / 0.64x |
| medium x1 | MeshLib 3.2.0.29 (Rust) | 6.854 | 2.472 | 4.547 | 5.894 | 500 | 19232-22236 | 508 / 0 / 0 |  |
| medium x1 | MeshLib 3.2.0.3 (Rust) | 7.630 | 2.597 | 3.804 | 5.098 | 500 | 19232-22236 | 508 / 0 / 0 |  |
| medium x1 | Crater cpu-only | 4.974 | 2.590 | 4.031 | 4.724 | 500 | 19232-22236 | 508 / 0 / 2 | 0.95x / 1.13x |
| medium x1 | Crater gpu-cpu (GPU->CPU) | 5.387 | 3.425 | 4.747 | 5.469 | 500 | 19232-22236 | 508 / 0 / 2 | 0.72x / 0.96x |
| medium x1 | Crater gpu-only (GPU) | 5.501 | 2.812 | 3.717 | 4.150 | 500 | 19232-22236 | 508 / 0 / 0 | 0.88x / 1.22x |
| huge x1 | MeshLib 3.2.0.29 (Rust) | 23.26 | 10.83 | 12.41 | 14.35 | 500 | 101848-105532 | 508 / 0 / 0 |  |
| huge x1 | MeshLib 3.2.0.3 (Rust) | 29.22 | 11.77 | 13.32 | 14.22 | 500 | 101848-105532 | 508 / 0 / 0 |  |
| huge x1 | Crater cpu-only | 9.033 | 5.152 | 8.165 | 9.153 | 500 | 101848-105532 | 508 / 0 / 8 | 2.10x / 1.52x |
| huge x1 | Crater gpu-cpu (GPU->CPU) | 8.996 | 5.304 | 6.350 | 7.702 | 500 | 101848-105532 | 508 / 0 / 8 | 2.04x / 1.95x |
| huge x1 | Crater gpu-only (GPU) | 6.783 | 4.002 | 4.732 | 5.210 | 500 | 101848-105532 | 508 / 0 / 0 | 2.71x / 2.62x |
| giant x1 | MeshLib 3.2.0.29 (Rust) | 115.2 | 49.32 | 56.42 | 62.90 (max) | 250 | 449062-453678 | 254 / 0 / 0 |  |
| giant x1 | MeshLib 3.2.0.3 (Rust) | 143.4 | 52.65 | 57.89 | 68.64 (max) | 250 | 449062-453678 | 254 / 0 / 0 |  |
| giant x1 | Crater cpu-only | 16.76 | 10.79 | 19.94 | 21.08 | 500 | 449068-462814 | 508 / 0 / 34 | 4.57x / 2.83x |
| giant x1 | Crater gpu-cpu (GPU->CPU) | 12.63 | 10.21 | 13.13 | 17.29 | 500 | 449068-462814 | 508 / 0 / 34 | 4.83x / 4.30x |
| giant x1 | Crater gpu-only (GPU) | 10.72 | 8.905 | 10.09 | 11.67 | 500 | 449068-462814 | 508 / 0 / 0 | 5.54x / 5.59x |
| small x10 | MeshLib 3.2.0.29 (Rust) | 26.80 | 19.98 | 23.59 | 28.21 (max) | 100 | 13538-18496 | 1040 / 0 / 0 |  |
| small x10 | MeshLib 3.2.0.3 (Rust) | 28.11 | 20.54 | 26.95 | 32.59 (max) | 100 | 13538-18496 | 1040 / 0 / 0 |  |
| small x10 | Crater cpu-only | 38.77 | 30.88 | 44.80 | 53.53 (max) | 100 | 13538-18496 | 1060 / 2 / 14 | 0.65x / 0.53x |
| small x10 | Crater gpu-cpu (GPU->CPU) | 53.31 | 48.55 | 61.36 | 69.67 (max) | 100 | 13538-18496 | 1060 / 2 / 14 | 0.41x / 0.38x |
| small x10 | Crater gpu-only (GPU) | 51.23 | 45.81 | 57.08 | 67.71 (max) | 100 | 13538-18496 | 1060 / 2 / 2 | 0.44x / 0.41x |
| medium x10 | MeshLib 3.2.0.29 (Rust) | 30.30 | 24.31 | 26.76 | 30.94 (max) | 100 | 19232-24020 | 1040 / 0 / 0 |  |
| medium x10 | MeshLib 3.2.0.3 (Rust) | 31.34 | 24.20 | 26.37 | 31.45 (max) | 100 | 19232-24020 | 1040 / 0 / 0 |  |
| medium x10 | Crater cpu-only | 28.89 | 23.70 | 27.15 | 35.98 (max) | 100 | 19232-24020 | 1060 / 0 / 6 | 1.03x / 0.99x |
| medium x10 | Crater gpu-cpu (GPU->CPU) | 31.67 | 27.63 | 31.16 | 39.67 (max) | 100 | 19232-24020 | 1060 / 0 / 6 | 0.88x / 0.86x |
| medium x10 | Crater gpu-only (GPU) | 27.47 | 23.29 | 25.74 | 35.03 (max) | 100 | 19232-24020 | 1060 / 0 / 0 | 1.04x / 1.04x |
| huge x10 | MeshLib 3.2.0.29 (Rust) | 127.5 | 116.7 | 128.4 | 132.0 (max) | 30 | 101848-104914 | 320 / 0 / 0 |  |
| huge x10 | MeshLib 3.2.0.3 (Rust) | 144.2 | 119.2 | 133.4 | 140.4 (max) | 30 | 101848-104914 | 320 / 0 / 0 |  |
| huge x10 | Crater cpu-only | 65.28 | 53.31 | 60.79 | 64.04 (max) | 60 | 101848-106968 | 660 / 4 / 14 | 2.19x / 2.11x |
| huge x10 | Crater gpu-cpu (GPU->CPU) | 54.65 | 51.28 | 61.19 | 67.01 (max) | 60 | 101848-106968 | 660 / 4 / 14 | 2.28x / 2.10x |
| huge x10 | Crater gpu-only (GPU) | 49.48 | 44.49 | 50.94 | 51.51 (max) | 60 | 101848-106968 | 660 / 4 / 4 | 2.62x / 2.52x |
| giant x10 | MeshLib 3.2.0.29 (Rust) | 595.8 | 504.1 | 527.9 | 528.4 (max) | 20 | 449062-453678 | 220 / 0 / 0 |  |
| giant x10 | MeshLib 3.2.0.3 (Rust) | 640.5 | 535.2 | 555.3 | 566.5 (max) | 20 | 449062-453678 | 220 / 0 / 0 |  |
| giant x10 | Crater cpu-only | 134.5 | 113.5 | 134.2 | 158.4 (max) | 40 | 449068-461152 | 440 / 2 / 28 | 4.44x / 3.93x |
| giant x10 | Crater gpu-cpu (GPU->CPU) | 109.9 | 109.6 | 133.8 | 141.1 (max) | 40 | 449068-461152 | 440 / 2 / 28 | 4.60x / 3.94x |
| giant x10 | Crater gpu-only (GPU) | 98.99 | 86.66 | 108.8 | 109.4 (max) | 40 | 449068-461152 | 440 / 2 / 2 | 5.82x / 4.85x |

### Exact Boolean: validity and agreement (wave 14 resume)

- **MeshLib 3.2.0.29 and 3.2.0.3.** Every output is closed: 0 boundary,
  non-manifold and orientation-conflict edges. Exact-zero-area triangles
  appear only in Small Union, 2 outputs at x1 and 2 at x10, the same for both
  versions and the same as on 2026-11-14.
- **Crater.** The same pattern as on 2026-11-14: 0 boundary, non-manifold and
  orientation-conflict edges; the audit's needle-facet flag on 2-4 outputs per
  x10 cell; no materialize mismatch.
- **Agreement with MeshLib 3.2.0.29 per pose** (same triangle count / common
  poses, max relative volume difference):

| Case | 3.2.0.29 vs 3.2.0.3 | vs Crater cpu-only | vs gpu-cpu | vs gpu-only |
|---|---|---|---|---|
| small x1 Difference | 254/254, 0.0e+00 | 254/254, 3.1e-09 | 254/254, 3.1e-09 | 254/254, 2.2e-09 |
| medium x1 Difference | 254/254, 0.0e+00 | 253/254, 2.6e-09 | 253/254, 2.6e-09 | 253/254, 2.6e-09 |
| huge x1 Difference | 254/254, 0.0e+00 | 253/254, 2.6e-09 | 253/254, 2.6e-09 | 253/254, 2.6e-09 |
| giant x1 Difference | 127/127, 0.0e+00 | 122/127, 2.6e-09 | 122/127, 2.6e-09 | 122/127, 2.6e-09 |
| small x10 Difference | 520/520, 0.0e+00 | 520/520, 3.9e-09 | 520/520, 3.9e-09 | 520/520, 3.1e-09 |
| medium x10 Difference | 520/520, 0.0e+00 | 518/520, 2.8e-09 | 518/520, 2.8e-09 | 518/520, 2.6e-09 |
| huge x10 Difference | 160/160, 0.0e+00 | 160/160, 2.6e-09 | 160/160, 2.6e-09 | 160/160, 2.6e-09 |
| giant x10 Difference | 110/110, 0.0e+00 | 106/110, 2.6e-09 | 106/110, 2.6e-09 | 106/110, 2.6e-09 |
| small x1 Union | 254/254, 0.0e+00 | 253/254, 1.4e-08 | 253/254, 1.4e-08 | 253/254, 7.8e-09 |
| medium x1 Union | 254/254, 0.0e+00 | 253/254, 1.4e-08 | 253/254, 1.4e-08 | 253/254, 8.1e-09 |
| huge x1 Union | 254/254, 0.0e+00 | 253/254, 1.4e-08 | 253/254, 1.4e-08 | 253/254, 8.1e-09 |
| giant x1 Union | 127/127, 0.0e+00 | 122/127, 1.4e-08 | 122/127, 1.4e-08 | 122/127, 8.1e-09 |
| small x10 Union | 520/520, 0.0e+00 | 519/520, 1.9e-08 | 519/520, 1.9e-08 | 519/520, 1.3e-08 |
| medium x10 Union | 520/520, 0.0e+00 | 518/520, 1.8e-08 | 518/520, 1.8e-08 | 518/520, 1.2e-08 |
| huge x10 Union | 160/160, 0.0e+00 | 160/160, 1.4e-08 | 160/160, 1.4e-08 | 160/160, 1.2e-08 |
| giant x10 Union | 110/110, 0.0e+00 | 106/110, 1.4e-08 | 106/110, 1.4e-08 | 106/110, 1.2e-08 |
| small x1 Intersection | 254/254, 0.0e+00 | 254/254, 4.4e-09 | 254/254, 4.4e-09 | 254/254, 3.9e-09 |
| medium x1 Intersection | 254/254, 0.0e+00 | 253/254, 4.4e-09 | 253/254, 4.4e-09 | 253/254, 4.0e-09 |
| huge x1 Intersection | 254/254, 0.0e+00 | 252/254, 4.3e-09 | 252/254, 4.3e-09 | 252/254, 4.1e-09 |
| giant x1 Intersection | 127/127, 0.0e+00 | 121/127, 4.3e-09 | 121/127, 4.3e-09 | 121/127, 4.0e-09 |
| small x10 Intersection | 520/520, 0.0e+00 | 520/520, 6.2e-09 | 520/520, 6.2e-09 | 520/520, 4.2e-09 |
| medium x10 Intersection | 520/520, 0.0e+00 | 518/520, 4.4e-09 | 518/520, 4.4e-09 | 518/520, 4.4e-09 |
| huge x10 Intersection | 160/160, 0.0e+00 | 159/160, 4.3e-09 | 159/160, 4.3e-09 | 159/160, 4.3e-09 |
| giant x10 Intersection | 110/110, 0.0e+00 | 105/110, 4.3e-09 | 105/110, 4.3e-09 | 105/110, 4.0e-09 |

The two MeshLib versions agree on every pose with a volume difference of
exactly 0. Crater's differences are those of the 2026-11-14 table: a few
triangles around near-coincident intersection points, and volumes within
2e-8, the size of MeshLib's float rounding.

### Headline: remaining features (wave 14 resume)

- **3.2.0.29 against 3.2.0.3 outside the Boolean.** Segmentation is 1.05-1.21x
  faster and the distance grid 1.00-1.07x. Plane slice (0.87-1.08x), level
  set (0.90-1.18x), hull (0.92-1.05x) and geodesic (1.00-1.13x) show no
  consistent change. Outputs are identical between the two versions wherever
  they were compared.
- **3.2.0.29 against 9009f675.** Faster in every cell of plane slice
  (1.15-3.29x), level set (1.08-1.50x), hull (1.11-1.40x), distance
  (1.23-2.17x) and segmentation (1.11-1.56x). Geodesic reads 0.67-0.95x, but
  that row carries Rust binding overhead the C++ runner does not have.
- **Crater against 3.2.0.29, complete host output (gpu-cpu), Giant x1** (the
  cell the scoreboard reads): plane slice 1.00x, level set 2.76x, hull 3.84x
  (4.54x from a resident asset), geodesic 29.9x, distance 17.4x, segmentation
  12.3x.
- **Where MeshLib 3.2.0.29 is ahead.** At Small on the GPU lanes of plane
  slice, level set, geodesic and segmentation; at Medium on plane slice, level
  set gpu-cpu and hull gpu-cpu; on plane slice gpu-cpu up to Huge x1; and on
  the cpu-only lane of plane slice (from Medium), level set, distance and
  segmentation at every size. The full list is in "Cells where MeshLib
  3.2.0.29 is ahead" below.
- **ICP and simplification** are different procedures in the two libraries
  and carry no speed-up claim. Side by side at Giant x1: ICP 9.04 ms for
  MeshLib against 3.63 ms for Crater gpu-cpu; simplification 2.4 s for MeshLib
  against 13.5 s for Crater gpu-cpu.
- **Changed sides outside the Boolean:** one lane-cell, plane slice Giant x1
  gpu-cpu, from 1.04x against 3.2.0.3 to level (1.00x) against 3.2.0.29.
  That is inside the round-to-round spread of the hold.

### Remaining features: method (wave 14 resume)

These sections cover the features the 2026-11-14 report left out. The first
report's plane slice and level set screens (Huge and Giant x1) are repeated
here at every size, x1 and x10. Twelve agents shared the GPU lock during this
campaign, so the later features are measured at x1 only (see "Not measured
(wave 14 resume)").

| Feature | Cells | 3.2.0.29 against 3.2.0.3 | 3.2.0.29 against 9009f675 | Crater against 3.2.0.29 |
|---|---|---|---|---|
| Plane slice | all sizes, x1 and x10 | measured | measured | measured |
| Level set | all sizes, x1 and x10 | measured | measured | measured |
| Convex hull | all sizes, x1 and x10 | measured | measured at x1 (the C++ adapter makes one hull per sample) | measured |
| Graph geodesic | all sizes, x1 | measured | measured | measured |
| Unsigned distance grid | all sizes, x1 | measured | measured | measured |
| Dihedral segmentation | all sizes, x1 | measured | measured | measured |
| ICP, simplification | all sizes, x1 | measured | no 9009f675 executable exists | measured, different contracts (no speed-up claim) |
| Offset | none | not measured here: the offset comparison against 3.2.0.29 belongs to `measure/w15-coverage-points` | | |

**Runners.**

- **MeshLib 3.2.0.29 and 3.2.0.3.** The same runner sources built against
  each crate version, in separate standalone cargo projects (rustc 1.98.0,
  release). Plane slice and level set use `meshlib32_features` (the first
  report's ports). The other features use a new bin, `meshlib32_w14r`
  (`scripts/runner/src/bin/meshlib32_w14r.rs`). It starts from the wave 13
  coverage runner and changes two things:
  - `hull-mesh` times `makeConvexHull(Mesh)` only, like the C++ adapter. The
    wave 13 `hull` span also built an owned triangle soup inside the clock.
  - `segment` is a new port of `segmentation_screen.cpp`.
- **MeshLib 9009f675.** The existing C++ executables, not rebuilt:
  `meshlib_slicing_screen`, `meshlib_level_set_bench`,
  `meshlib_nonboolean_adapter convex_hull`, `meshlib_geodesic_field_bench`,
  `meshlib_distance_grid_bench` and `meshlib_segmentation_screen`.
- **Crater.** The screens in `crates/crater-bench/src/bin/` at 06097e14,
  built once in release: `slice-gpu-screen`, `level-set-gpu-screen`,
  `hull-gpu-screen`, `geodesic-gpu-screen`, `distance-map-gpu-screen`,
  `segmentation-gpu-screen`, `offset-gpu-screen`,
  `point-to-plane-icp-gpu-screen` and `simplify-gpu-screen`. Adapter: RTX 4090,
  native limits. These are development screens, not certified evidence.
  The cargo target directory had been used by another worktree before. The
  build logs show both workspace crates (`boolcompute`, `crater-bench`)
  compiled from this worktree, and the Boolean screen records commit
  06097e14 with no tracked changes in every result file.
- Hashes of every executable and fixture are in `build-info.json`.

**Timed span.** Each MeshLib 3.2 port times what the 9009f675 runner times.
Mesh import, AABB trees, projectors and edge metrics are built before the
clock. Each call ends with owned host output. The span of each feature is
given in its section.

**Fixtures.** The deformed spheres of the Crater screens: 960 / 30,400 /
523,264 / 2,651,904 triangles (482 / 15,202 / 261,634 / 1,325,954 vertices).
MeshLib reads them as SFP1 (`dgrid-fixtures`), SGP1 (segmentation) or OBJ (the
C++ hull adapter). The OBJ and SFP1 files hold the same vertices bit for bit
and the same triangles at every size. x10 runs ten prepared copies per call,
one after another in MeshLib.

**Holds and order.**

- Every cell runs inside one `gpu-bench.lock` hold: MeshLib 3.2.0.29, 3.2.0.3,
  9009f675, then Crater, then 9009f675, 3.2.0.3, 3.2.0.29. The Crater process
  runs every lane twice, the second time in reversed lane order, so the
  MeshLib runs bracket both Crater rounds in reversed engine order.
- ICP and simplification have no 9009f675 run. Two Giant x1 cells are
  shortened to fit a hold: ICP runs each MeshLib version once, before Crater,
  and simplification runs 3.2.0.29 only, around one Crater process per lane.
- Holds stay under 3 min, with at least 90 s between them.

**Statistics.**

- One-hit is the first prepared call of a fresh process (Crater: the lane's
  first call in round 0). It includes no import or tree build.
- Every other value is the mean of the engine's two rounds in the cell. The
  per-round values are in `results.json`.
- The tail is nearest-rank p99 when each round has at least 500 samples.
  Below that it is the maximum, marked "(max)". Some runners print only a
  nearest-rank p99; where they ran 100 to 499 samples the value is marked `*`.
- Ratios are like for like: median/median, p95/p95, tail/tail. No tail ratio
  is given when one side is a p99 and the other a maximum.
- "MeshLib 3.2.0.29 / Crater lane" above 1x means Crater is faster.

**First-phase holds.** Before 3.2.0.29 was known, the same campaign ran with
3.2.0.3 as the only 3.2 version for plane slice, level set, hull, the x1
distance cells and the geodesic cells up to Huge x10 and Giant x1. Those holds
are kept in `raw/` and in `results.json` (phase `v3`, tables
`tables/v3-*.md`). The tables below are the later holds (phase `v29`), which
contain every engine. The first-phase geodesic x10 cells (Small, Medium and
Huge, 3.2.0.3 only) are quoted in the geodesic section.

**Host load.** The host was shared with other agents that were compiling and timing, and it was never quiet.

- Feature holds of this section (phase `v29`): 17 holds, 2026-11-15 23:05 to 2026-11-16 03:06 UTC. No hold passed the 20% gate; all proceeded after four tries at 28-75%. The 3-s mean at lock was 10-75%. Other agents ran 0-9 compiler processes at the gates. Holds lasted 43-164 s. Minimum free RAM 25.9 GiB.
- First-phase holds (phase `v3`): 15 holds, 2026-11-15 21:02 to 2026-11-15 22:01 UTC. The 30-s CPU mean passed the 20% gate before 4 of them; the others proceeded after four tries at 21-50%. The 3-s mean at lock was 16-57%. Other agents ran 0-4 compiler processes at the gates. Holds lasted 38-132 s. Minimum free RAM 24.5 GiB.
- Every engine of a cell ran in the same hold, so ratios inside a cell remain comparable. Absolute times may be inflated, and tails more than medians.
- The gate reading can be stale: with the lock contended, a hold waited up to 30 min between its gate and its turn. The 3-s mean at lock is the fresh figure.
- From the Giant ICP hold on, the lock was taken through the fair queue helper (`agent-brief/gpu_lock.py`); before that, by a 7-s polling loop.
- Per-hold values are in `holds.jsonl`.

### Plane slice (wave 14 resume)

The plane is z = 0.125 through the deformed spheres. MeshLib runs
`extractXYPlaneSections` with a prebuilt AABB tree (port of
`slicing_screen.cpp`); Crater runs `slice-gpu-screen` on its prepared state.
Neither tree build nor preparation is timed. x10 slices ten prepared copies
per call.

**Contract difference.** Crater's gpu-only lane is preparation only: the
active-triangle list and contour topology stay resident on the GPU, and the
f64 contour positions and polylines need a download. It is not a complete
slice and cannot claim a full-output lead. gpu-cpu and cpu-only end with the
complete exact `SliceResult` in host memory, which is what MeshLib returns.

Medians as ratios. "3.2.0.3 / 3.2.0.29" and "9009f675 / 3.2.0.29" above 1x
mean the new version is faster. Lane columns are the MeshLib median divided
by the lane median, against 3.2.0.29 and against 3.2.0.3; above 1x Crater is
faster.

| Case | 3.2.0.3 / 3.2.0.29 | 9009f675 / 3.2.0.29 | cpu-only vs 3.2.0.29 | vs 3.2.0.3 | gpu-cpu vs 3.2.0.29 | vs 3.2.0.3 | gpu-only vs 3.2.0.29 | vs 3.2.0.3 |
|---|---|---|---|---|---|---|---|---|
| small x1 | 0.99x | 1.15x | 1.49x | 1.48x | 0.12x | 0.12x | 0.15x | 0.15x |
| medium x1 | 0.95x | 1.52x | 0.37x | 0.35x | 0.26x | 0.25x | 0.44x | 0.42x |
| huge x1 | 0.96x | 2.45x | 0.08x | 0.08x | 0.66x | 0.63x | 1.18x | 1.14x |
| giant x1 | 1.04x | 3.29x | 0.04x | 0.04x | 1.00x | 1.04x | 2.17x | 2.26x |
| small x10 | 1.02x | 1.35x | 1.41x | 1.44x | 0.21x | 0.22x | 0.37x | 0.38x |
| medium x10 | 1.02x | 1.40x | 0.41x | 0.42x | 0.57x | 0.58x | 1.25x | 1.27x |
| huge x10 | 1.08x | 2.02x | 0.14x | 0.15x | 1.62x | 1.76x | 2.77x | 3.00x |
| giant x10 | 0.87x | 1.94x | 0.11x | 0.10x | 3.73x | 3.27x | 6.50x | 5.69x |

- **3.2.0.29 against 3.2.0.3:** no consistent change, 0.87-1.08x. Plane slice
  is not among the release's performance items.
- **Round spread at x10.** At Huge x10 and Giant x10 the first MeshLib round
  of the hold was 28-84% slower than the second, for all three versions
  alike, except 9009f675 at Giant x10 (4%). The values below are the mean of
  both rounds, so the x10 lane ratios at those two sizes carry that spread.
- **3.2.0.29 against 9009f675:** 1.15-1.52x faster at Small and Medium,
  2.02-2.45x at Huge and 1.94-3.29x at Giant.
- **Output.** All three MeshLib versions return 1 loop with 93 / 601 / 2,631 /
  5,909 points (Small to Giant). Crater returns 1 polyline with 92 / 600 /
  2,630 / 5,908 segments, the same closed loop.
- **Complete slices (gpu-cpu).** MeshLib 3.2.0.29 is ahead at Small and
  Medium, x1 and x10, and at Huge x1 (Crater at 0.12-0.66x). Giant x1 is level
  (1.00x). Crater leads at Huge x10 (1.62x) and Giant x10 (3.73x).
- **cpu-only.** Crater leads at Small (1.41-1.49x). From Medium up MeshLib is
  ahead, by 2.4-2.7x at Medium and 7-25x at Huge and Giant.
- **gpu-only (preparation).** 0.15-0.44x at Small x1, Medium x1 and Small
  x10; 1.18x at Huge x1, 2.17x at Giant x1, and 1.25-6.50x from Medium x10 to
  Giant x10.

| Case | Engine | one-hit | median | p95 | p99 / max | n per round x rounds | this engine / MeshLib 3.2.0.29 (med / p95 / tail) | MeshLib 3.2.0.29 / Crater lane (med / p95 / tail) |
|---|---|---|---|---|---|---|---|---|
| small x1 | MeshLib 3.2.0.29 (Rust) | 0.7170 | 0.0155 | 0.0215 | 0.0314 | 600 x 2 |  |  |
| small x1 | MeshLib 3.2.0.3 (Rust) | 0.0362 | 0.0153 | 0.0557 | 0.0839 | 600 x 2 | 0.99x / 2.58x / 2.67x |  |
| small x1 | MeshLib 9009f675 (C++) | 0.5488 | 0.0178 | 0.0223 | 0.0299 | 600 x 2 | 1.15x / 1.03x / 0.95x |  |
| small x1 | Crater cpu-only | 0.0170 | 0.0104 | 0.0156 | 0.0172 | 600 x 2 |  | 1.49x / 1.38x / 1.83x |
| small x1 | Crater gpu-cpu | 0.1521 | 0.1246 | 0.1552 | 0.1737 | 600 x 2 |  | 0.12x / 0.14x / 0.18x |
| small x1 | Crater gpu-only | 0.2885 | 0.1057 | 0.2070 | 0.3059 | 600 x 2 |  | 0.15x / 0.10x / 0.10x |
| medium x1 | MeshLib 3.2.0.29 (Rust) | 0.1791 | 0.0474 | 0.1031 | 0.1465 | 600 x 2 |  |  |
| medium x1 | MeshLib 3.2.0.3 (Rust) | 0.1325 | 0.0452 | 0.0634 | 0.0864 | 600 x 2 | 0.95x / 0.61x / 0.59x |  |
| medium x1 | MeshLib 9009f675 (C++) | 0.1955 | 0.0721 | 0.1193 | 0.2067 | 600 x 2 | 1.52x / 1.16x / 1.41x |  |
| medium x1 | Crater cpu-only | 0.1752 | 0.1279 | 0.1719 | 0.1932 | 600 x 2 |  | 0.37x / 0.60x / 0.76x |
| medium x1 | Crater gpu-cpu | 0.2927 | 0.1834 | 0.2238 | 0.2835 | 600 x 2 |  | 0.26x / 0.46x / 0.52x |
| medium x1 | Crater gpu-only | 0.3911 | 0.1070 | 0.1255 | 0.1530 | 600 x 2 |  | 0.44x / 0.82x / 0.96x |
| huge x1 | MeshLib 3.2.0.29 (Rust) | 0.6874 | 0.1776 | 0.2436 | 0.3576 | 600 x 2 |  |  |
| huge x1 | MeshLib 3.2.0.3 (Rust) | 0.6651 | 0.1706 | 0.2123 | 0.2552 | 600 x 2 | 0.96x / 0.87x / 0.71x |  |
| huge x1 | MeshLib 9009f675 (C++) | 1.308 | 0.4353 | 0.5454 | 0.6558 | 600 x 2 | 2.45x / 2.24x / 1.83x |  |
| huge x1 | Crater cpu-only | 2.264 | 2.096 | 2.518 | 2.834 | 600 x 2 |  | 0.08x / 0.10x / 0.13x |
| huge x1 | Crater gpu-cpu | 0.4639 | 0.2707 | 0.2999 | 0.3668 | 600 x 2 |  | 0.66x / 0.81x / 0.97x |
| huge x1 | Crater gpu-only | 0.5679 | 0.1500 | 0.1752 | 0.1971 | 600 x 2 |  | 1.18x / 1.39x / 1.81x |
| giant x1 | MeshLib 3.2.0.29 (Rust) | 1.843 | 0.4258 | 0.5119 | 0.5934 | 600 x 2 |  |  |
| giant x1 | MeshLib 3.2.0.3 (Rust) | 2.144 | 0.4432 | 0.5974 | 1.136 | 600 x 2 | 1.04x / 1.17x / 1.92x |  |
| giant x1 | MeshLib 9009f675 (C++) | 2.998 | 1.401 | 1.576 | 1.747 | 600 x 2 | 3.29x / 3.08x / 2.94x |  |
| giant x1 | Crater cpu-only | 10.15 | 9.945 | 11.65 | 13.98 | 600 x 2 |  | 0.04x / 0.04x / 0.04x |
| giant x1 | Crater gpu-cpu | 0.5995 | 0.4273 | 0.5933 | 0.7068 | 600 x 2 |  | 1.00x / 0.86x / 0.84x |
| giant x1 | Crater gpu-only | 0.5760 | 0.1961 | 0.2071 | 0.2844 | 600 x 2 |  | 2.17x / 2.47x / 2.09x |
| small x10 | MeshLib 3.2.0.29 (Rust) | 0.3055 | 0.1553 | 0.2313 | 0.5359 | 600 x 2 |  |  |
| small x10 | MeshLib 3.2.0.3 (Rust) | 0.3786 | 0.1592 | 0.1930 | 0.2244 | 600 x 2 | 1.02x / 0.83x / 0.42x |  |
| small x10 | MeshLib 9009f675 (C++) | 0.3126 | 0.2089 | 0.2554 | 0.3348 | 600 x 2 | 1.35x / 1.10x / 0.62x |  |
| small x10 | Crater cpu-only | 0.1884 | 0.1101 | 0.1196 | 0.1540 | 600 x 2 |  | 1.41x / 1.93x / 3.48x |
| small x10 | Crater gpu-cpu | 1.204 | 0.7281 | 1.103 | 1.646 | 600 x 2 |  | 0.21x / 0.21x / 0.33x |
| small x10 | Crater gpu-only | 2.090 | 0.4203 | 0.5143 | 0.8733 | 600 x 2 |  | 0.37x / 0.45x / 0.61x |
| medium x10 | MeshLib 3.2.0.29 (Rust) | 1.626 | 0.5350 | 0.6934 | 0.8568 | 600 x 2 |  |  |
| medium x10 | MeshLib 3.2.0.3 (Rust) | 1.619 | 0.5448 | 0.6472 | 0.8014 | 600 x 2 | 1.02x / 0.93x / 0.94x |  |
| medium x10 | MeshLib 9009f675 (C++) | 1.800 | 0.7502 | 0.9546 | 1.605 | 600 x 2 | 1.40x / 1.38x / 1.87x |  |
| medium x10 | Crater cpu-only | 1.819 | 1.305 | 1.362 | 1.498 | 600 x 2 |  | 0.41x / 0.51x / 0.57x |
| medium x10 | Crater gpu-cpu | 1.789 | 0.9459 | 1.340 | 1.882 | 600 x 2 |  | 0.57x / 0.52x / 0.46x |
| medium x10 | Crater gpu-only | 2.097 | 0.4284 | 0.5169 | 1.232 | 600 x 2 |  | 1.25x / 1.34x / 0.70x |
| huge x10 | MeshLib 3.2.0.29 (Rust) | 10.19 | 2.777 | 4.242 | 4.886 | 600 x 2 |  |  |
| huge x10 | MeshLib 3.2.0.3 (Rust) | 6.200 | 3.007 | 4.847 | 6.000 | 600 x 2 | 1.08x / 1.14x / 1.23x |  |
| huge x10 | MeshLib 9009f675 (C++) | 10.38 | 5.613 | 7.463 | 9.696 | 600 x 2 | 2.02x / 1.76x / 1.98x |  |
| huge x10 | Crater cpu-only | 20.92 | 19.57 | 21.32 | 25.59 (max) | 300 x 2 |  | 0.14x / 0.20x / - |
| huge x10 | Crater gpu-cpu | 2.240 | 1.709 | 1.910 | 4.107 (max) | 300 x 2 |  | 1.62x / 2.22x / - |
| huge x10 | Crater gpu-only | 2.225 | 1.004 | 1.042 | 3.727 (max) | 300 x 2 |  | 2.77x / 4.07x / - |
| giant x10 | MeshLib 3.2.0.29 (Rust) | 16.09 | 10.95 | 15.83 | 17.39* | 300 x 2 |  |  |
| giant x10 | MeshLib 3.2.0.3 (Rust) | 15.63 | 9.579 | 13.71 | 15.17* | 300 x 2 | 0.87x / 0.87x / 0.87x |  |
| giant x10 | MeshLib 9009f675 (C++) | 21.67 | 21.21 | 23.91 | 25.11* | 300 x 2 | 1.94x / 1.51x / 1.44x |  |
| giant x10 | Crater cpu-only | 96.95 | 99.41 | 106.4 | 110.9 (max) | 99 x 2 |  | 0.11x / 0.15x / - |
| giant x10 | Crater gpu-cpu | 3.728 | 2.932 | 3.288 | 4.297 (max) | 99 x 2 |  | 3.73x / 4.81x / - |
| giant x10 | Crater gpu-only | 2.823 | 1.684 | 1.715 | 3.488 (max) | 99 x 2 |  | 6.50x / 9.23x / - |

### Level set (wave 14 resume)

The input is a dense f32 scalar volume over [-1,1]³ (an offset-sphere field,
exported by `level-set-gpu-screen export`): 33³ / 65³ / 129³ / 256³ samples
for Small / Medium / Huge / Giant, iso 0. x10 extracts ten different volumes
per call. The exports are byte-identical to the volumes of the first report.

- MeshLib runs `marchingCubesAsTriMesh(SimpleVolume)` with
  `CachingMode::None` and ends with owned `TriMesh` outputs (port of
  `level_set_bench.cpp`).
- Crater runs `level-set-gpu-screen`. Its cpu-only lane is capped at about
  8 s of samples per round.

**Contract difference.** The surfaces are not the same mesh. MeshLib's
marching cubes emits 3,748 / 14,992 / 60,152 / 239,372 triangles. Crater
triangulates through Freudenthal tetrahedra and emits 11,236 / 44,912 /
179,952 / 716,280 triangles over the same active cells, 3.0x as many. All
three MeshLib versions produce the same vertex and triangle counts.

| Case | 3.2.0.3 / 3.2.0.29 | 9009f675 / 3.2.0.29 | cpu-only vs 3.2.0.29 | vs 3.2.0.3 | gpu-cpu vs 3.2.0.29 | vs 3.2.0.3 | gpu-only vs 3.2.0.29 | vs 3.2.0.3 |
|---|---|---|---|---|---|---|---|---|
| small x1 | 0.93x | 1.08x | 0.06x | 0.05x | 0.22x | 0.21x | 0.41x | 0.38x |
| medium x1 | 0.98x | 1.15x | 0.04x | 0.04x | 0.44x | 0.43x | 1.39x | 1.37x |
| huge x1 | 1.02x | 1.32x | 0.05x | 0.05x | 1.07x | 1.09x | 6.05x | 6.16x |
| giant x1 | 0.90x | 1.14x | 0.07x | 0.06x | 2.76x | 2.47x | 11.44x | 10.25x |
| small x10 | 1.06x | 1.24x | 0.05x | 0.05x | 0.32x | 0.34x | 0.55x | 0.58x |
| medium x10 | 1.03x | 1.23x | 0.04x | 0.04x | 0.84x | 0.86x | 2.02x | 2.07x |
| huge x10 | 1.02x | 1.25x | 0.05x | 0.06x | 1.77x | 1.80x | 7.52x | 7.66x |
| giant x10 | 1.18x | 1.50x | 0.05x | 0.06x | 3.54x | 4.17x | 12.63x | 14.90x |

- **3.2.0.29 against 3.2.0.3:** no consistent change, 0.90-1.18x. Each
  MeshLib version's median moved by up to 27% between its two rounds in a
  hold, which is more than the difference between the versions.
- **3.2.0.29 against 9009f675:** 1.08-1.50x faster.
- **gpu-cpu (complete mesh in host memory).** MeshLib 3.2.0.29 is ahead at
  Small (Crater at 0.22x and 0.32x) and Medium (0.44x and 0.84x). Crater
  leads at Huge (1.07x and 1.77x) and Giant (2.76x and 3.54x).
- **gpu-only (mesh resident on the GPU).** 0.41x and 0.55x at Small; Crater
  leads from Medium up: 1.39x and 2.02x at Medium, 6.05x and 7.52x at Huge,
  11.4x and 12.6x at Giant.
- **cpu-only.** MeshLib is 14-25x faster at every size (Crater at
  0.04-0.07x).
- **No cell changed sides** between 3.2.0.3 and 3.2.0.29.

| Case | Engine | one-hit | median | p95 | p99 / max | n per round x rounds | this engine / MeshLib 3.2.0.29 (med / p95 / tail) | MeshLib 3.2.0.29 / Crater lane (med / p95 / tail) |
|---|---|---|---|---|---|---|---|---|
| small x1 | MeshLib 3.2.0.29 (Rust) | 3.742 | 0.1051 | 0.1590 | 0.2053 | 500 x 2 |  |  |
| small x1 | MeshLib 3.2.0.3 (Rust) | 1.042 | 0.0983 | 0.1311 | 0.1522 | 500 x 2 | 0.93x / 0.82x / 0.74x |  |
| small x1 | MeshLib 9009f675 (C++) | 1.125 | 0.1134 | 0.1472 | 0.1636 | 500 x 2 | 1.08x / 0.93x / 0.80x |  |
| small x1 | Crater cpu-only | 1.901 | 1.882 | 2.149 | 2.469 | 500 x 2 |  | 0.06x / 0.07x / 0.08x |
| small x1 | Crater gpu-cpu | 0.5704 | 0.4691 | 0.5265 | 0.5742 | 500 x 2 |  | 0.22x / 0.30x / 0.36x |
| small x1 | Crater gpu-only | 1.262 | 0.2574 | 0.2783 | 0.3154 | 500 x 2 |  | 0.41x / 0.57x / 0.65x |
| medium x1 | MeshLib 3.2.0.29 (Rust) | 4.009 | 0.3738 | 0.4940 | 0.6819 | 500 x 2 |  |  |
| medium x1 | MeshLib 3.2.0.3 (Rust) | 4.254 | 0.3681 | 0.4578 | 1.000 | 500 x 2 | 0.98x / 0.93x / 1.47x |  |
| medium x1 | MeshLib 9009f675 (C++) | 2.433 | 0.4283 | 0.5141 | 0.6313 | 500 x 2 | 1.15x / 1.04x / 0.93x |  |
| medium x1 | Crater cpu-only | 9.514 | 9.247 | 10.13 | 11.02 | 500 x 2 |  | 0.04x / 0.05x / 0.06x |
| medium x1 | Crater gpu-cpu | 1.528 | 0.8465 | 0.9265 | 0.9970 | 500 x 2 |  | 0.44x / 0.53x / 0.68x |
| medium x1 | Crater gpu-only | 2.232 | 0.2684 | 0.2815 | 0.3007 | 500 x 2 |  | 1.39x / 1.76x / 2.27x |
| huge x1 | MeshLib 3.2.0.29 (Rust) | 6.656 | 2.323 | 2.675 | 2.992 | 500 x 2 |  |  |
| huge x1 | MeshLib 3.2.0.3 (Rust) | 6.064 | 2.369 | 2.765 | 3.077 | 500 x 2 | 1.02x / 1.03x / 1.03x |  |
| huge x1 | MeshLib 9009f675 (C++) | 6.189 | 3.058 | 3.948 | 4.610 | 500 x 2 | 1.32x / 1.48x / 1.54x |  |
| huge x1 | Crater cpu-only | 48.30 | 44.33 | 48.10 | 53.60* | 165/167 x 2 |  | 0.05x / 0.06x / - |
| huge x1 | Crater gpu-cpu | 2.936 | 2.174 | 2.515 | 2.799 | 500 x 2 |  | 1.07x / 1.06x / 1.07x |
| huge x1 | Crater gpu-only | 3.943 | 0.3843 | 0.4255 | 0.6774 | 500 x 2 |  | 6.05x / 6.29x / 4.42x |
| giant x1 | MeshLib 3.2.0.29 (Rust) | 18.45 | 16.15 | 21.25 | 24.39 | 500 x 2 |  |  |
| giant x1 | MeshLib 3.2.0.3 (Rust) | 32.34 | 14.46 | 18.14 | 21.42 | 500 x 2 | 0.90x / 0.85x / 0.88x |  |
| giant x1 | MeshLib 9009f675 (C++) | 18.71 | 18.43 | 23.56 | 26.77 | 500 x 2 | 1.14x / 1.11x / 1.10x |  |
| giant x1 | Crater cpu-only | 220.9 | 238.2 | 296.4 | 322.1 (max) | 35/36 x 2 |  | 0.07x / 0.07x / - |
| giant x1 | Crater gpu-cpu | 6.080 | 5.861 | 7.095 | 7.931 | 500 x 2 |  | 2.76x / 3.00x / 3.07x |
| giant x1 | Crater gpu-only | 32.43 | 1.412 | 1.477 | 1.623 | 500 x 2 |  | 11.44x / 14.39x / 15.03x |
| small x10 | MeshLib 3.2.0.29 (Rust) | 5.809 | 1.017 | 1.218 | 1.336 | 500 x 2 |  |  |
| small x10 | MeshLib 3.2.0.3 (Rust) | 6.676 | 1.074 | 1.273 | 1.403 | 500 x 2 | 1.06x / 1.05x / 1.05x |  |
| small x10 | MeshLib 9009f675 (C++) | 5.295 | 1.263 | 1.508 | 1.856 | 500 x 2 | 1.24x / 1.24x / 1.39x |  |
| small x10 | Crater cpu-only | 20.09 | 20.00 | 21.40 | 23.18* | 398/399 x 2 |  | 0.05x / 0.06x / - |
| small x10 | Crater gpu-cpu | 3.297 | 3.151 | 3.503 | 4.424 | 500 x 2 |  | 0.32x / 0.35x / 0.30x |
| small x10 | Crater gpu-only | 7.949 | 1.838 | 1.914 | 2.092 | 500 x 2 |  | 0.55x / 0.64x / 0.64x |
| medium x10 | MeshLib 3.2.0.29 (Rust) | 9.809 | 3.968 | 5.095 | 5.745 | 500 x 2 |  |  |
| medium x10 | MeshLib 3.2.0.3 (Rust) | 11.56 | 4.072 | 4.889 | 5.513 | 500 x 2 | 1.03x / 0.96x / 0.96x |  |
| medium x10 | MeshLib 9009f675 (C++) | 9.457 | 4.873 | 6.053 | 7.277 | 500 x 2 | 1.23x / 1.19x / 1.27x |  |
| medium x10 | Crater cpu-only | 127.8 | 90.89 | 109.2 | 112.9 (max) | 62/88 x 2 |  | 0.04x / 0.05x / - |
| medium x10 | Crater gpu-cpu | 5.459 | 4.713 | 5.298 | 6.638 | 500 x 2 |  | 0.84x / 0.96x / 0.87x |
| medium x10 | Crater gpu-only | 12.00 | 1.969 | 2.118 | 2.265 | 500 x 2 |  | 2.02x / 2.41x / 2.54x |
| huge x10 | MeshLib 3.2.0.29 (Rust) | 26.05 | 25.42 | 32.43 | 36.49 (max) | 99 x 2 |  |  |
| huge x10 | MeshLib 3.2.0.3 (Rust) | 27.49 | 25.86 | 31.55 | 36.03 (max) | 99 x 2 | 1.02x / 0.97x / 0.99x |  |
| huge x10 | MeshLib 9009f675 (C++) | 34.12 | 31.67 | 41.07 | 51.06 (max) | 99 x 2 | 1.25x / 1.27x / 1.40x |  |
| huge x10 | Crater cpu-only | 442.8 | 464.9 | 529.3 | 529.3 (max) | 17/18 x 2 |  | 0.05x / 0.06x / 0.07x |
| huge x10 | Crater gpu-cpu | 14.90 | 14.36 | 16.11 | 18.21 (max) | 99 x 2 |  | 1.77x / 2.01x / 2.00x |
| huge x10 | Crater gpu-only | 51.05 | 3.378 | 3.556 | 3.667 (max) | 99 x 2 |  | 7.52x / 9.12x / 9.95x |
| giant x10 | MeshLib 3.2.0.29 (Rust) | 193.1 | 160.0 | 192.7 | 193.8 (max) | 40 x 2 |  |  |
| giant x10 | MeshLib 3.2.0.3 (Rust) | 193.7 | 188.8 | 240.0 | 251.1 (max) | 40 x 2 | 1.18x / 1.25x / 1.30x |  |
| giant x10 | MeshLib 9009f675 (C++) | 221.1 | 239.9 | 292.8 | 333.3 (max) | 40 x 2 | 1.50x / 1.52x / 1.72x |  |
| giant x10 | Crater cpu-only | 3377.6 | 2921.8 | 3179.0 | 3179.0 (max) | 5 x 2 |  | 0.05x / 0.06x / 0.06x |
| giant x10 | Crater gpu-cpu | 46.04 | 45.25 | 46.90 | 47.40 (max) | 30 x 2 |  | 3.54x / 4.11x / 4.09x |
| giant x10 | Crater gpu-only | 220.7 | 12.67 | 12.86 | 13.23 (max) | 30 x 2 |  | 12.63x / 14.99x / 14.65x |

### Convex hull (wave 14 resume)

Exact 3D convex hull of the deformed sphere's vertices. The hulls have 122 /
883 / 10,282 / 47,566 vertices and 240 / 1,762 / 20,560 / 95,128 triangles
(Small to Giant).

- **MeshLib timed span:** `makeConvexHull(Mesh)` only, ending with the hull as
  a MeshLib mesh, as in the C++ adapter
  (`meshlib_nonboolean_adapter convex_hull`). The adapter validates every
  output outside the clock and makes one hull per sample, so 9009f675 has no
  x10 rows. It also caps TBB at 16 threads; the Rust runners leave MeshLib's
  default.
- **Crater lanes** (`hull-gpu-screen`):
  - cpu-only is `cpu-geometry` (`convex_hull_geometry_3d`);
  - gpu-cpu is `gpu-geometry` (points uploaded per call) and
    `gpu-asset-geometry` (points resident on the GPU), both ending with the
    hull mesh in host memory;
  - there is no gpu-only lane: the hull is assembled on the CPU from the GPU
    survivors.
  - Below 65,536 points (Small and Medium) the GPU lanes take the CPU path, as
    designed.
- **Output check.** Every engine returns the same hull vertex count. MeshLib
  3.2.0.29, 3.2.0.3 and 9009f675 return the same triangle count; the two 3.2
  versions also return the same output hash. Triangulation and facet grouping
  differ between MeshLib and Crater and are outside the common contract.

| Case | 3.2.0.3 / 3.2.0.29 | 9009f675 / 3.2.0.29 | cpu-only (cpu-geometry) vs 3.2.0.29 | vs 3.2.0.3 | gpu-cpu (gpu-geometry, upload) vs 3.2.0.29 | vs 3.2.0.3 | gpu-cpu (gpu-asset-geometry, resident input) vs 3.2.0.29 | vs 3.2.0.3 |
|---|---|---|---|---|---|---|---|---|
| small x1 | 1.02x | 1.36x | 1.71x | 1.75x | 1.20x | 1.22x | 1.42x | 1.45x |
| medium x1 | 1.05x | 1.40x | 1.04x | 1.09x | 0.69x | 0.73x | 0.71x | 0.74x |
| huge x1 | 1.00x | 1.11x | 1.64x | 1.64x | 1.80x | 1.80x | 2.06x | 2.06x |
| giant x1 | 1.00x | 1.36x | 1.42x | 1.42x | 3.84x | 3.85x | 4.54x | 4.54x |
| small x10 | 0.97x | - | 2.04x | 1.98x | 1.25x | 1.22x | 1.31x | 1.27x |
| medium x10 | 0.92x | - | 1.14x | 1.05x | 0.81x | 0.74x | 0.83x | 0.76x |
| huge x10 | 1.02x | - | 1.30x | 1.33x | 1.45x | 1.48x | 1.63x | 1.66x |
| giant x10 | 0.96x | - | 1.73x | 1.67x | 4.45x | 4.29x | 4.89x | 4.72x |

- **3.2.0.29 against 3.2.0.3:** no change, 0.92-1.05x.
- **3.2.0.29 against 9009f675 (x1):** 1.36-1.40x faster at Small, Medium and
  Giant, 1.11x at Huge.
- **cpu-only.** Crater leads in every cell: 1.71x and 2.04x at Small, 1.04x
  and 1.14x at Medium, 1.64x and 1.30x at Huge, 1.42x and 1.73x at Giant (x1
  and x10).
- **gpu-cpu.**
  - Medium goes to MeshLib: Crater at 0.69-0.83x on both gpu-cpu variants, x1
    and x10. Below 65,536 points these lanes take the CPU path, yet they are
    slower than the cpu-geometry lane (2.80 ms against 1.86 ms at Medium
    x1). The cause was not investigated.
  - Small: Crater leads 1.20-1.42x.
  - Huge: 1.80x (upload) and 2.06x (resident input) at x1, 1.45x and 1.63x at
    x10.
  - Giant: 3.84x and 4.54x at x1, 4.45x and 4.89x at x10.
- **No cell changed sides** between 3.2.0.3 and 3.2.0.29.
- **One-hit.** The first `gpu-geometry` call at Giant x1 took 171 ms, against
  39 ms warm: it includes the first buffer allocation of the process.

| Case | Engine | one-hit | median | p95 | p99 / max | n per round x rounds | this engine / MeshLib 3.2.0.29 (med / p95 / tail) | MeshLib 3.2.0.29 / Crater lane (med / p95 / tail) |
|---|---|---|---|---|---|---|---|---|
| small x1 | MeshLib 3.2.0.29 (Rust) | 0.2539 | 0.1390 | 0.1732 | 0.2092 | 600 x 2 |  |  |
| small x1 | MeshLib 3.2.0.3 (Rust) | 0.2449 | 0.1419 | 0.1705 | 0.2021 | 600 x 2 | 1.02x / 0.98x / 0.97x |  |
| small x1 | MeshLib 9009f675 (C++) | 0.2273 | 0.1893 | 0.2377 | 0.2780 | 600 x 2 | 1.36x / 1.37x / 1.33x |  |
| small x1 | Crater cpu-only (cpu-geometry) | 0.1457 | 0.0812 | 0.0973 | 0.1259 | 600 x 2 |  | 1.71x / 1.78x / 1.66x |
| small x1 | Crater gpu-cpu (gpu-geometry, upload) | 0.2369 | 0.1158 | 0.1832 | 0.2181 | 600 x 2 |  | 1.20x / 0.95x / 0.96x |
| small x1 | Crater gpu-cpu (gpu-asset-geometry, resident input) | 0.1432 | 0.0977 | 0.1386 | 0.1716 | 600 x 2 |  | 1.42x / 1.25x / 1.22x |
| medium x1 | MeshLib 3.2.0.29 (Rust) | 2.590 | 1.941 | 2.406 | 2.744 | 600 x 2 |  |  |
| medium x1 | MeshLib 3.2.0.3 (Rust) | 2.372 | 2.034 | 2.587 | 2.966 | 600 x 2 | 1.05x / 1.07x / 1.08x |  |
| medium x1 | MeshLib 9009f675 (C++) | 2.768 | 2.713 | 3.317 | 3.460 | 600 x 2 | 1.40x / 1.38x / 1.26x |  |
| medium x1 | Crater cpu-only (cpu-geometry) | 1.810 | 1.863 | 2.650 | 3.044 | 600 x 2 |  | 1.04x / 0.91x / 0.90x |
| medium x1 | Crater gpu-cpu (gpu-geometry, upload) | 3.622 | 2.799 | 3.633 | 4.064 | 600 x 2 |  | 0.69x / 0.66x / 0.68x |
| medium x1 | Crater gpu-cpu (gpu-asset-geometry, resident input) | 2.715 | 2.738 | 3.664 | 4.217 | 600 x 2 |  | 0.71x / 0.66x / 0.65x |
| huge x1 | MeshLib 3.2.0.29 (Rust) | 30.31 | 28.43 | 34.55 | 38.31 (max) | 99 x 2 |  |  |
| huge x1 | MeshLib 3.2.0.3 (Rust) | 35.07 | 28.40 | 35.14 | 42.83 (max) | 99 x 2 | 1.00x / 1.02x / 1.12x |  |
| huge x1 | MeshLib 9009f675 (C++) | 34.17 | 31.50 | 37.26 | 40.84 (max) | 99 x 2 | 1.11x / 1.08x / 1.07x |  |
| huge x1 | Crater cpu-only (cpu-geometry) | 19.01 | 17.33 | 18.66 | 19.74 (max) | 99 x 2 |  | 1.64x / 1.85x / 1.94x |
| huge x1 | Crater gpu-cpu (gpu-geometry, upload) | 11.70 | 15.81 | 18.68 | 19.98 (max) | 99 x 2 |  | 1.80x / 1.85x / 1.92x |
| huge x1 | Crater gpu-cpu (gpu-asset-geometry, resident input) | 14.25 | 13.81 | 16.42 | 17.92 (max) | 99 x 2 |  | 2.06x / 2.10x / 2.14x |
| giant x1 | MeshLib 3.2.0.29 (Rust) | 169.0 | 149.7 | 178.2 | 182.7 (max) | 30 x 2 |  |  |
| giant x1 | MeshLib 3.2.0.3 (Rust) | 172.2 | 149.9 | 165.2 | 185.2 (max) | 30 x 2 | 1.00x / 0.93x / 1.01x |  |
| giant x1 | MeshLib 9009f675 (C++) | 238.5 | 203.5 | 240.6 | 272.1 (max) | 20 x 2 | 1.36x / 1.35x / 1.49x |  |
| giant x1 | Crater cpu-only (cpu-geometry) | 113.9 | 105.5 | 126.7 | 137.1 (max) | 30 x 2 |  | 1.42x / 1.41x / 1.33x |
| giant x1 | Crater gpu-cpu (gpu-geometry, upload) | 171.1 | 38.96 | 44.54 | 50.18 (max) | 30 x 2 |  | 3.84x / 4.00x / 3.64x |
| giant x1 | Crater gpu-cpu (gpu-asset-geometry, resident input) | 32.64 | 33.02 | 40.79 | 53.01 (max) | 30 x 2 |  | 4.54x / 4.37x / 3.45x |
| small x10 | MeshLib 3.2.0.29 (Rust) | 2.093 | 1.501 | 2.302 | 3.219 | 600 x 2 |  |  |
| small x10 | MeshLib 3.2.0.3 (Rust) | 1.742 | 1.457 | 1.791 | 2.115 | 600 x 2 | 0.97x / 0.78x / 0.66x |  |
| small x10 | Crater cpu-only (cpu-geometry) | 0.7719 | 0.7350 | 0.9633 | 1.169 | 600 x 2 |  | 2.04x / 2.39x / 2.75x |
| small x10 | Crater gpu-cpu (gpu-geometry, upload) | 1.631 | 1.198 | 1.565 | 1.836 | 600 x 2 |  | 1.25x / 1.47x / 1.75x |
| small x10 | Crater gpu-cpu (gpu-asset-geometry, resident input) | 1.026 | 1.143 | 1.661 | 2.026 | 600 x 2 |  | 1.31x / 1.39x / 1.59x |
| medium x10 | MeshLib 3.2.0.29 (Rust) | 22.67 | 22.06 | 25.61 | 28.38 (max) | 99 x 2 |  |  |
| medium x10 | MeshLib 3.2.0.3 (Rust) | 20.87 | 20.33 | 22.86 | 24.42 (max) | 99 x 2 | 0.92x / 0.89x / 0.86x |  |
| medium x10 | Crater cpu-only (cpu-geometry) | 19.31 | 19.39 | 23.44 | 24.14 (max) | 99 x 2 |  | 1.14x / 1.09x / 1.18x |
| medium x10 | Crater gpu-cpu (gpu-geometry, upload) | 26.22 | 27.37 | 35.99 | 39.37 (max) | 99 x 2 |  | 0.81x / 0.71x / 0.72x |
| medium x10 | Crater gpu-cpu (gpu-asset-geometry, resident input) | 26.14 | 26.61 | 28.92 | 31.62 (max) | 99 x 2 |  | 0.83x / 0.89x / 0.90x |
| huge x10 | MeshLib 3.2.0.29 (Rust) | 259.7 | 234.8 | 245.8 | 249.7 (max) | 20 x 2 |  |  |
| huge x10 | MeshLib 3.2.0.3 (Rust) | 255.7 | 239.4 | 249.7 | 256.2 (max) | 20 x 2 | 1.02x / 1.02x / 1.03x |  |
| huge x10 | Crater cpu-only (cpu-geometry) | 179.1 | 180.0 | 190.4 | 193.1 (max) | 20 x 2 |  | 1.30x / 1.29x / 1.29x |
| huge x10 | Crater gpu-cpu (gpu-geometry, upload) | 150.2 | 161.4 | 176.2 | 177.2 (max) | 20 x 2 |  | 1.45x / 1.39x / 1.41x |
| huge x10 | Crater gpu-cpu (gpu-asset-geometry, resident input) | 150.2 | 144.3 | 154.6 | 156.8 (max) | 20 x 2 |  | 1.63x / 1.59x / 1.59x |
| giant x10 | MeshLib 3.2.0.29 (Rust) | 2491.7 | 1937.2 | 2083.5 | 2083.5 (max) | 5 x 2 |  |  |
| giant x10 | MeshLib 3.2.0.3 (Rust) | 1698.6 | 1869.0 | 2365.1 | 2365.1 (max) | 5 x 2 | 0.96x / 1.14x / 1.14x |  |
| giant x10 | Crater cpu-only (cpu-geometry) | 925.7 | 1117.1 | 1213.7 | 1213.7 (max) | 5 x 2 |  | 1.73x / 1.72x / 1.72x |
| giant x10 | Crater gpu-cpu (gpu-geometry, upload) | 564.7 | 435.7 | 471.7 | 471.7 (max) | 5 x 2 |  | 4.45x / 4.42x / 4.42x |
| giant x10 | Crater gpu-cpu (gpu-asset-geometry, resident input) | 377.7 | 396.4 | 450.2 | 450.2 (max) | 5 x 2 |  | 4.89x / 4.63x / 4.63x |

### Graph geodesic (wave 14 resume)

A multi-source distance field over the edge graph of the mesh, four sources,
every reachable vertex settled. This is the edge-graph (Dijkstra) distance,
an upper bound of the surface distance, not the exact polyhedral geodesic.
Measured at x1 only.

- **MeshLib timed span:** `EdgePathsBuilder` with the edge-length metric,
  `addStart` for each source, `growOneEdge` until done, then the full
  per-vertex f32 field in an owned vector (port of
  `geodesic_field_bench.cpp`). Meshes and edge metrics are prepared before
  the clock.
- **Crater lanes** (`geodesic-gpu-screen`): cpu-only is
  `SurfaceGeodesic::distances` per copy; gpu-cpu is the `gpu-emit` lane
  (field emitted into host memory in the compute submission); gpu-only stops
  when the resident fields are complete.
- **Contract difference.** MeshLib accumulates f32 distances; Crater computes
  f64 distances and also returns the nearest source and predecessor.
- **Binding overhead in the 3.2 columns.** The Rust crate returns a
  heap-allocated handle from every `grow_one_edge` call and exposes the result
  through one lookup per vertex. The C++ runner pays neither. The 3.2 rows
  therefore include binding cost that the 9009f675 row does not, and the
  "9009f675 / 3.2.0.29" column below 1x is not evidence that the library got
  slower. The comparison between 3.2.0.29 and 3.2.0.3 is like for like.

| Case | 3.2.0.3 / 3.2.0.29 | 9009f675 / 3.2.0.29 | cpu-only vs 3.2.0.29 | vs 3.2.0.3 | gpu-cpu (gpu-emit) vs 3.2.0.29 | vs 3.2.0.3 | gpu-only vs 3.2.0.29 | vs 3.2.0.3 |
|---|---|---|---|---|---|---|---|---|
| small x1 | 1.06x | 0.72x | 3.12x | 3.30x | 0.16x | 0.17x | 0.16x | 0.17x |
| medium x1 | 1.04x | 0.67x | 2.65x | 2.75x | 4.75x | 4.94x | 5.60x | 5.81x |
| huge x1 | 1.00x | 0.95x | 1.44x | 1.44x | 15.19x | 15.23x | 25.66x | 25.73x |
| giant x1 | 1.13x | 0.74x | 2.06x | 2.32x | 29.94x | 33.73x | 59.74x | 67.30x |

- **Output check.** 3.2.0.29 and 3.2.0.3 return the same field (equal output
  hash) with the same farthest distance as the C++ 9009f675 run: 2.0853653 /
  1.9118309 / 1.8398682 / 1.8237189 (Small to Giant).
- **3.2.0.29 against 3.2.0.3:** 1.00-1.13x. Giant x1 is 1.13x, the others
  1.00-1.06x.
- **3.2.0.29 (Rust) against 9009f675 (C++):** 0.67-0.95x, with the binding
  caveat above.
- **cpu-only.** Crater leads in every cell: 3.12x, 2.65x, 1.44x and 2.06x
  (Small to Giant).
- **GPU lanes.** MeshLib is ahead at Small (Crater at 0.16x on both GPU
  lanes: the field takes 0.05 ms on the CPU). From Medium up Crater leads:
  gpu-cpu 4.75x, 15.2x and 29.9x; gpu-only 5.60x, 25.7x and 59.7x (Medium,
  Huge, Giant).
- **No cell changed sides** between 3.2.0.3 and 3.2.0.29. Crater's Giant x1
  lead is smaller against 3.2.0.29 (gpu-cpu 33.7x to 29.9x).

| Case | Engine | one-hit | median | p95 | p99 / max | n per round x rounds | this engine / MeshLib 3.2.0.29 (med / p95 / tail) | MeshLib 3.2.0.29 / Crater lane (med / p95 / tail) |
|---|---|---|---|---|---|---|---|---|
| small x1 | MeshLib 3.2.0.29 (Rust) | 1.284 | 0.0500 | 0.0537 | 0.0630 | 600 x 2 |  |  |
| small x1 | MeshLib 3.2.0.3 (Rust) | 0.1222 | 0.0529 | 0.0593 | 0.0721 | 600 x 2 | 1.06x / 1.10x / 1.14x |  |
| small x1 | MeshLib 9009f675 (C++) | 0.0644 | 0.0358 | 0.0391 | 0.0460 | 600 x 2 | 0.72x / 0.73x / 0.73x |  |
| small x1 | Crater cpu-only | 0.0283 | 0.0160 | 0.0178 | 0.0206 | 600 x 2 |  | 3.12x / 3.03x / 3.06x |
| small x1 | Crater gpu-cpu (gpu-emit) | 0.3634 | 0.3053 | 0.3498 | 0.3808 | 600 x 2 |  | 0.16x / 0.15x / 0.17x |
| small x1 | Crater gpu-only | 1.120 | 0.3118 | 0.3530 | 0.3678 | 600 x 2 |  | 0.16x / 0.15x / 0.17x |
| medium x1 | MeshLib 3.2.0.29 (Rust) | 3.973 | 2.821 | 3.411 | 3.877 | 600 x 2 |  |  |
| medium x1 | MeshLib 3.2.0.3 (Rust) | 3.755 | 2.932 | 4.070 | 4.984 | 600 x 2 | 1.04x / 1.19x / 1.29x |  |
| medium x1 | MeshLib 9009f675 (C++) | 2.140 | 1.893 | 2.220 | 2.759 | 600 x 2 | 0.67x / 0.65x / 0.71x |  |
| medium x1 | Crater cpu-only | 1.193 | 1.064 | 1.206 | 1.541 | 600 x 2 |  | 2.65x / 2.83x / 2.51x |
| medium x1 | Crater gpu-cpu (gpu-emit) | 0.6290 | 0.5936 | 0.6652 | 0.7361 | 600 x 2 |  | 4.75x / 5.13x / 5.27x |
| medium x1 | Crater gpu-only | 1.467 | 0.5042 | 0.5331 | 0.5713 | 600 x 2 |  | 5.60x / 6.40x / 6.79x |
| huge x1 | MeshLib 3.2.0.29 (Rust) | 91.24 | 92.69 | 113.9 | 120.1 (max) | 40 x 2 |  |  |
| huge x1 | MeshLib 3.2.0.3 (Rust) | 93.55 | 92.94 | 144.5 | 154.1 (max) | 40 x 2 | 1.00x / 1.27x / 1.28x |  |
| huge x1 | MeshLib 9009f675 (C++) | 89.96 | 88.31 | 116.7 | 125.8 (max) | 40 x 2 | 0.95x / 1.02x / 1.05x |  |
| huge x1 | Crater cpu-only | 60.89 | 64.33 | 73.89 | 78.89 (max) | 40 x 2 |  | 1.44x / 1.54x / 1.52x |
| huge x1 | Crater gpu-cpu (gpu-emit) | 7.047 | 6.101 | 6.914 | 7.370 (max) | 40 x 2 |  | 15.19x / 16.47x / 16.30x |
| huge x1 | Crater gpu-only | 13.43 | 3.613 | 7.656 | 7.879 (max) | 40 x 2 |  | 25.66x / 14.88x / 15.25x |
| giant x1 | MeshLib 3.2.0.29 (Rust) | 632.3 | 667.3 | 859.4 | 859.4 (max) | 8 x 2 |  |  |
| giant x1 | MeshLib 3.2.0.3 (Rust) | 617.4 | 751.8 | 907.1 | 907.1 (max) | 8 x 2 | 1.13x / 1.06x / 1.06x |  |
| giant x1 | MeshLib 9009f675 (C++) | 531.8 | 491.7 | 568.8 | 568.8 (max) | 8 x 2 | 0.74x / 0.66x / 0.66x |  |
| giant x1 | Crater cpu-only | 323.5 | 323.9 | 387.7 | 387.7 (max) | 8 x 2 |  | 2.06x / 2.22x / 2.22x |
| giant x1 | Crater gpu-cpu (gpu-emit) | 22.57 | 22.29 | 23.24 | 23.24 (max) | 8 x 2 |  | 29.94x / 36.99x / 36.99x |
| giant x1 | Crater gpu-only | 66.55 | 11.17 | 11.53 | 11.53 (max) | 8 x 2 |  | 59.74x / 74.54x / 74.54x |

**x10, first-phase holds, MeshLib 3.2.0.3 only.** These cells were measured
before 3.2.0.29 was known and were not repeated. Giant x10 was not measured.
Lane columns are the 3.2.0.3 median divided by the lane median.

| Case | 9009f675 / 3.2.0.3 | cpu-only | gpu-cpu (gpu-emit) | gpu-only |
|---|---|---|---|---|
| small x10 | 0.70x | 3.30x | 1.34x | 1.44x |
| medium x10 | 0.82x | 1.30x | 15.09x | 24.21x |
| huge x10 | 0.78x | 1.66x | 23.87x | 70.77x |

Their full rows are in `tables/v3-geodesic.md`.

### Unsigned distance grid (wave 14 resume)

Unsigned distance from every node of a dense grid to the mesh. The grid spans
the mesh bounds padded by 10% of the diagonal, 64³ nodes. Measured at x1
only.

- **MeshLib timed span:** `PointsToMeshProjector::findProjections` over the
  grid, then the square root of every squared distance into an owned f32
  vector, per copy (port of `distance_grid_bench.cpp`). The AABB tree and the
  projector are prepared before the clock.
- **Crater lanes** (`distance-map-gpu-screen`, sign `unsigned`): cpu-only is
  `PreparedDistanceMesh::distance_map` (exact f64) per copy; gpu-cpu ends with
  every map in host memory; gpu-only stops at the completion fence.
- **Contract difference.** MeshLib and Crater's GPU lanes return f32
  distances; Crater's cpu-only lane computes exact f64 distances and is the
  reference its GPU lanes are checked against (within 1e-5 of the diagonal).

| Case | 3.2.0.3 / 3.2.0.29 | 9009f675 / 3.2.0.29 | cpu-only vs 3.2.0.29 | vs 3.2.0.3 | gpu-cpu vs 3.2.0.29 | vs 3.2.0.3 | gpu-only vs 3.2.0.29 | vs 3.2.0.3 |
|---|---|---|---|---|---|---|---|---|
| small x1 | 1.00x | 1.23x | 0.44x | 0.43x | 7.68x | 7.65x | 11.86x | 11.81x |
| medium x1 | 1.01x | 1.52x | 0.33x | 0.33x | 10.23x | 10.28x | 11.98x | 12.05x |
| huge x1 | 1.07x | 2.04x | 0.23x | 0.25x | 12.36x | 13.27x | 13.35x | 14.33x |
| giant x1 | 1.05x | 2.17x | 0.20x | 0.21x | 17.38x | 18.19x | 18.11x | 18.94x |

- **Output check.** The three MeshLib versions return bit-identical grids at
  every size (262,144 f32 values; the 9009f675 files hash to the 3.2 runs'
  output hashes).
- **3.2.0.29 against 3.2.0.3:** 1.00-1.07x. The release notes list fewer
  allocations in the distance functions; the gain here is at most 7%.
- **3.2.0.29 against 9009f675:** 1.23x, 1.52x, 2.04x and 2.17x faster (Small
  to Giant).
- **GPU lanes.** Crater leads in every cell: gpu-cpu 7.68x, 10.2x, 12.4x and
  17.4x; gpu-only 11.9x, 12.0x, 13.4x and 18.1x.
- **cpu-only.** MeshLib is ahead in every cell: Crater at 0.44x, 0.33x, 0.23x
  and 0.20x. That lane computes exact f64 distances; MeshLib computes f32.
- **No cell changed sides** between 3.2.0.3 and 3.2.0.29.
- **One round missing.** The first 9009f675 run at Small failed after timing
  (the C++ bench refused to overwrite an output file left by the first-phase
  hold), so its Small row is one round.

| Case | Engine | one-hit | median | p95 | p99 / max | n per round x rounds | this engine / MeshLib 3.2.0.29 (med / p95 / tail) | MeshLib 3.2.0.29 / Crater lane (med / p95 / tail) |
|---|---|---|---|---|---|---|---|---|
| small x1 | MeshLib 3.2.0.29 (Rust) | 27.35 | 13.70 | 20.88 | 27.05 | 500 x 2 |  |  |
| small x1 | MeshLib 3.2.0.3 (Rust) | 13.63 | 13.65 | 19.07 | 22.63 | 500 x 2 | 1.00x / 0.91x / 0.84x |  |
| small x1 | MeshLib 9009f675 (C++) | 17.62 | 16.85 | 19.07 | 21.53 | 500 x 1 | 1.23x / 0.91x / 0.80x |  |
| small x1 | Crater cpu-only | 33.30 | 31.39 | 35.14 | 36.29 (max) | 30 x 2 |  | 0.44x / 0.59x / - |
| small x1 | Crater gpu-cpu | 2.637 | 1.784 | 1.888 | 1.986 | 500 x 2 |  | 7.68x / 11.06x / 13.62x |
| small x1 | Crater gpu-only | 2.160 | 1.155 | 1.195 | 1.279 | 500 x 2 |  | 11.86x / 17.47x / 21.15x |
| medium x1 | MeshLib 3.2.0.29 (Rust) | 36.58 | 42.55 | 48.37 | 54.05 (max) | 99 x 2 |  |  |
| medium x1 | MeshLib 3.2.0.3 (Rust) | 38.32 | 42.79 | 48.73 | 52.54 (max) | 99 x 2 | 1.01x / 1.01x / 0.97x |  |
| medium x1 | MeshLib 9009f675 (C++) | 62.66 | 64.51 | 70.71 | 77.16 (max) | 99 x 2 | 1.52x / 1.46x / 1.43x |  |
| medium x1 | Crater cpu-only | 125.8 | 129.1 | 135.6 | 141.7 (max) | 20 x 2 |  | 0.33x / 0.36x / 0.38x |
| medium x1 | Crater gpu-cpu | 5.066 | 4.161 | 4.344 | 4.625 | 500 x 2 |  | 10.23x / 11.14x / - |
| medium x1 | Crater gpu-only | 15.59 | 3.550 | 3.900 | 5.009 | 500 x 2 |  | 11.98x / 12.40x / - |
| huge x1 | MeshLib 3.2.0.29 (Rust) | 105.0 | 121.3 | 129.0 | 135.5 (max) | 40 x 2 |  |  |
| huge x1 | MeshLib 3.2.0.3 (Rust) | 120.7 | 130.2 | 148.6 | 155.9 (max) | 40 x 2 | 1.07x / 1.15x / 1.15x |  |
| huge x1 | MeshLib 9009f675 (C++) | 273.0 | 247.6 | 297.8 | 336.6 (max) | 40 x 2 | 2.04x / 2.31x / 2.48x |  |
| huge x1 | Crater cpu-only | 460.2 | 530.1 | 601.6 | 601.6 (max) | 8 x 2 |  | 0.23x / 0.21x / 0.23x |
| huge x1 | Crater gpu-cpu | 10.38 | 9.811 | 10.01 | 10.29 (max) | 99 x 2 |  | 12.36x / 12.89x / 13.16x |
| huge x1 | Crater gpu-only | 21.34 | 9.085 | 9.133 | 9.240 (max) | 99 x 2 |  | 13.35x / 14.13x / 14.66x |
| giant x1 | MeshLib 3.2.0.29 (Rust) | 239.5 | 298.5 | 397.4 | 403.7 (max) | 20 x 2 |  |  |
| giant x1 | MeshLib 3.2.0.3 (Rust) | 281.4 | 312.3 | 397.9 | 409.9 (max) | 20 x 2 | 1.05x / 1.00x / 1.02x |  |
| giant x1 | MeshLib 9009f675 (C++) | 518.7 | 646.8 | 729.8 | 734.4 (max) | 20 x 2 | 2.17x / 1.84x / 1.82x |  |
| giant x1 | Crater cpu-only | 1371.2 | 1472.0 | 1611.9 | 1611.9 (max) | 4 x 2 |  | 0.20x / 0.25x / 0.25x |
| giant x1 | Crater gpu-cpu | 17.74 | 17.17 | 17.36 | 17.74 (max) | 99 x 2 |  | 17.38x / 22.89x / 22.76x |
| giant x1 | Crater gpu-only | 45.42 | 16.48 | 16.55 | 16.71 (max) | 99 x 2 |  | 18.11x / 24.01x / 24.16x |

### Dihedral segmentation (wave 14 resume)

Unseeded segmentation of the mesh into regions separated by crease edges
above 35 degrees. Measured at x1 only.

- **MeshLib timed span:** `Mesh::findCreaseEdges(theta)`, then
  `MeshComponents::getAllComponentsMap(mesh, PerEdge, &creases)`, then the
  region ids copied into an owned vector, per copy (new port of
  `segmentation_screen.cpp`). Meshes are built before the clock.
- **Crater lanes** (`segmentation-gpu-screen`, mode `unseeded`): cpu-only is
  `segment_mesh` per copy; gpu-cpu decodes every member's regions into host
  memory; gpu-only stops at each member's region-count fence.
- **Warm-up difference.** The C++ runner warms up for at most 20 calls; the
  Rust port warms up for at least 3 calls and 500 ms. At Small this gives the
  3.2 rows a warmer start than the 9009f675 row.
- **Contract difference.** MeshLib's dihedral test is its own float
  criterion; Crater's is exact. Only the region count is compared.

| Case | 3.2.0.3 / 3.2.0.29 | 9009f675 / 3.2.0.29 | cpu-only vs 3.2.0.29 | vs 3.2.0.3 | gpu-cpu vs 3.2.0.29 | vs 3.2.0.3 | gpu-only vs 3.2.0.29 | vs 3.2.0.3 |
|---|---|---|---|---|---|---|---|---|
| small x1 | 1.05x | 1.11x | 0.19x | 0.20x | 0.32x | 0.33x | 0.35x | 0.37x |
| medium x1 | 1.21x | 1.30x | 0.04x | 0.05x | 2.03x | 2.45x | 2.52x | 3.04x |
| huge x1 | 1.19x | 1.56x | 0.03x | 0.04x | 7.22x | 8.60x | 19.94x | 23.76x |
| giant x1 | 1.11x | 1.26x | 0.03x | 0.04x | 12.33x | 13.74x | 37.12x | 41.36x |

- **Output check.** Every engine returns 1 region at every size, and the
  three MeshLib versions return the same canonical partition hash. The SGP1
  fixtures equal the current screen's mesh dump byte for byte.
- **3.2.0.29 against 3.2.0.3:** faster in every cell: 1.05x, 1.21x, 1.19x and
  1.11x (Small to Giant). After the Boolean this is the clearest gain of the
  update in this report.
- **3.2.0.29 against 9009f675:** 1.11x, 1.30x, 1.56x and 1.26x.
- **GPU lanes.** MeshLib is ahead at Small (Crater at 0.32x on gpu-cpu and
  0.35x on gpu-only; the call takes 0.04 ms on the CPU). From Medium up Crater
  leads: gpu-cpu 2.03x, 7.22x and 12.3x; gpu-only 2.52x, 19.9x and 37.1x.
- **cpu-only.** MeshLib is ahead in every cell: Crater at 0.19x at Small and
  0.03-0.04x from Medium up.
- **No cell changed sides.** Crater's leads are smaller against 3.2.0.29 than
  against 3.2.0.3 (gpu-cpu 2.45x to 2.03x at Medium, 8.60x to 7.22x at Huge,
  13.7x to 12.3x at Giant).

| Case | Engine | one-hit | median | p95 | p99 / max | n per round x rounds | this engine / MeshLib 3.2.0.29 (med / p95 / tail) | MeshLib 3.2.0.29 / Crater lane (med / p95 / tail) |
|---|---|---|---|---|---|---|---|---|
| small x1 | MeshLib 3.2.0.29 (Rust) | 0.4894 | 0.0381 | 0.0676 | 0.0885 | 600 x 2 |  |  |
| small x1 | MeshLib 3.2.0.3 (Rust) | 2.258 | 0.0399 | 0.0684 | 0.0867 | 600 x 2 | 1.05x / 1.01x / 0.98x |  |
| small x1 | MeshLib 9009f675 (C++) | 0.1341 | 0.0421 | 0.0711 | 0.0887 | 600 x 2 | 1.11x / 1.05x / 1.00x |  |
| small x1 | Crater cpu-only | 0.2816 | 0.2038 | 0.2107 | 0.2239 | 600 x 2 |  | 0.19x / 0.32x / 0.40x |
| small x1 | Crater gpu-cpu | 0.1491 | 0.1205 | 0.1310 | 0.1497 | 600 x 2 |  | 0.32x / 0.52x / 0.59x |
| small x1 | Crater gpu-only | 1.143 | 0.1079 | 0.1162 | 0.1305 | 600 x 2 |  | 0.35x / 0.58x / 0.68x |
| medium x1 | MeshLib 3.2.0.29 (Rust) | 0.8213 | 0.3306 | 0.4076 | 0.5099 | 600 x 2 |  |  |
| medium x1 | MeshLib 3.2.0.3 (Rust) | 0.8059 | 0.4001 | 0.4752 | 0.6075 | 600 x 2 | 1.21x / 1.17x / 1.19x |  |
| medium x1 | MeshLib 9009f675 (C++) | 1.030 | 0.4311 | 0.5448 | 0.6864 | 600 x 2 | 1.30x / 1.34x / 1.35x |  |
| medium x1 | Crater cpu-only | 9.061 | 8.778 | 12.02 | 15.53 (max) | 99 x 2 |  | 0.04x / 0.03x / - |
| medium x1 | Crater gpu-cpu | 0.1812 | 0.1631 | 0.1769 | 0.2160 | 600 x 2 |  | 2.03x / 2.30x / 2.36x |
| medium x1 | Crater gpu-only | 0.9759 | 0.1315 | 0.1446 | 0.1750 | 600 x 2 |  | 2.52x / 2.82x / 2.91x |
| huge x1 | MeshLib 3.2.0.29 (Rust) | 7.587 | 6.259 | 7.013 | 7.844 (max) | 99 x 2 |  |  |
| huge x1 | MeshLib 3.2.0.3 (Rust) | 8.936 | 7.460 | 8.255 | 9.703 (max) | 99 x 2 | 1.19x / 1.18x / 1.24x |  |
| huge x1 | MeshLib 9009f675 (C++) | 11.38 | 9.794 | 13.16 | 14.49 (max) | 99 x 2 | 1.56x / 1.88x / 1.85x |  |
| huge x1 | Crater cpu-only | 167.9 | 191.5 | 213.4 | 213.4 (max) | 10 x 2 |  | 0.03x / 0.03x / 0.04x |
| huge x1 | Crater gpu-cpu | 0.9643 | 0.8670 | 1.091 | 1.386 | 500 x 2 |  | 7.22x / 6.43x / - |
| huge x1 | Crater gpu-only | 1.232 | 0.3139 | 0.3540 | 0.3979 | 500 x 2 |  | 19.94x / 19.81x / - |
| giant x1 | MeshLib 3.2.0.29 (Rust) | 43.37 | 37.91 | 40.06 | 40.67 (max) | 40 x 2 |  |  |
| giant x1 | MeshLib 3.2.0.3 (Rust) | 41.57 | 42.24 | 44.50 | 47.66 (max) | 40 x 2 | 1.11x / 1.11x / 1.17x |  |
| giant x1 | MeshLib 9009f675 (C++) | 61.41 | 47.86 | 56.36 | 64.05 (max) | 40 x 2 | 1.26x / 1.41x / 1.58x |  |
| giant x1 | Crater cpu-only | 826.7 | 1168.9 | 1202.5 | 1202.5 (max) | 4 x 2 |  | 0.03x / 0.03x / 0.03x |
| giant x1 | Crater gpu-cpu | 2.977 | 3.074 | 4.454 | 4.955 | 500 x 2 |  | 12.33x / 9.00x / - |
| giant x1 | Crater gpu-only | 91.32 | 1.021 | 1.175 | 1.215 | 500 x 2 |  | 37.12x / 34.10x / - |

### ICP and simplification: different contracts (wave 14 resume)

No MeshLib 9009f675 executable exists for these two features, so there is no
3.2-against-9009f675 ratio and none was built. MeshLib 3.2.0.29 and 3.2.0.3
are measured through the wave 13 ports (`icp-native` and `simplify` in
`meshlib32_w14r`), whose timed spans are unchanged. Measured at x1 only.

In both, MeshLib and Crater do not compute the same thing. The times are
listed side by side for reference. The ratio columns are arithmetic on those
times, not speed-ups under a shared contract, and no claim should be built on
them.

| Feature | MeshLib call (timed span) | Crater screen and lanes | Why the contracts differ |
|---|---|---|---|
| ICP | native point-to-plane `ICP` against the mesh surface, 4,096 sampled source points, 50-iteration cap, then the 3x4 transform | `point-to-plane-icp-gpu-screen`: cpu-only, gpu-cpu, gpu-only | MeshLib uses geometric target normals and its own outlier and termination rules. Crater uses analytic normals, 0.9 trim, Huber 0.05 and exact correspondences. |
| Simplification | fresh mesh from triangles plus `decimateMesh`, ShortestEdgeFirst, to 50% of the faces, then an owned triangle soup | `simplify-gpu-screen`: cpu-only and gpu-cpu produce the simplified mesh; `gpu-seed-only` is the GPU seeding stage alone and is not a simplified mesh | MeshLib collapses shortest edges first. Crater runs a deterministic greedy QEM loop with provenance and a report. |

#### Point-to-plane ICP (wave 14 resume)

Small to Giant at x1. The source is the deformed sphere stretched to an
ellipsoid, rotated by 6 degrees and translated; both libraries register the
same sampled source points onto the mesh surface (4,096 points; all 482 at
Small).

| Case | 3.2.0.3 / 3.2.0.29 | cpu-only vs 3.2.0.29 | vs 3.2.0.3 | gpu-cpu vs 3.2.0.29 | vs 3.2.0.3 | gpu-only vs 3.2.0.29 | vs 3.2.0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| small x1 | 1.01x | 0.04x | 0.04x | 0.15x | 0.15x | 0.15x | 0.15x |
| medium x1 | 1.01x | 0.15x | 0.15x | 0.72x | 0.73x | 0.73x | 0.74x |
| huge x1 | 0.98x | 0.14x | 0.14x | 0.84x | 0.82x | 0.85x | 0.83x |
| giant x1 | 1.00x | 0.18x | 0.17x | 2.49x | 2.48x | 2.47x | 2.46x |

- **3.2.0.29 against 3.2.0.3:** no change, 0.98-1.01x. Both return the same
  transform (equal output hash) at every size.
- **Not the same work.** MeshLib's native ICP stopped after 3 iterations at
  every size ("required mean square deviation reached", point RMS about
  6e-8). Crater's screen ran 19 iterations at Small and 11 from Medium up
  (`ConvergedStep`) under its trim, Huber and exact-correspondence policy. The
  ratios below compare those two different procedures.
- **Times side by side.** MeshLib 3.2.0.29 takes 0.31 / 1.67 / 2.41 / 9.04 ms
  (Small to Giant). Crater gpu-cpu takes 2.15 / 2.31 / 2.87 / 3.63 ms, and
  cpu-only 7.85 / 11.3 / 17.5 / 51.5 ms.
- **As ratios:** Crater gpu-cpu is at 0.15x, 0.72x and 0.84x of MeshLib at
  Small, Medium and Huge, and 2.49x at Giant. cpu-only is at 0.04-0.18x.
- **gpu-only against gpu-cpu.** The two GPU lanes are within 1% of each
  other, in either direction, at every size (Giant: 3.66 ms against 3.63 ms).
  gpu-only does not clearly beat gpu-cpu in this screen.
- **Giant x1 is one MeshLib round.** The Crater process takes 80 s at Giant
  (its preparation dominates), so each MeshLib version ran once, before it.

| Case | Engine | one-hit | median | p95 | p99 / max | n per round x rounds | this engine / MeshLib 3.2.0.29 (med / p95 / tail) | MeshLib 3.2.0.29 / Crater lane (med / p95 / tail) |
|---|---|---|---|---|---|---|---|---|
| small x1 | MeshLib 3.2.0.29 (Rust) | 0.4961 | 0.3148 | 0.3852 | 0.7127 | 600 x 2 |  |  |
| small x1 | MeshLib 3.2.0.3 (Rust) | 1.238 | 0.3176 | 0.4353 | 0.9824 | 600 x 2 | 1.01x / 1.13x / 1.38x |  |
| small x1 | Crater cpu-only | 7.447 | 7.845 | 8.626 | 8.957 (max) | 99 x 2 |  | 0.04x / 0.04x / - |
| small x1 | Crater gpu-cpu | 3.226 | 2.150 | 2.218 | 3.716 (max) | 99 x 2 |  | 0.15x / 0.17x / - |
| small x1 | Crater gpu-only | 2.192 | 2.168 | 2.248 | 3.984 (max) | 99 x 2 |  | 0.15x / 0.17x / - |
| medium x1 | MeshLib 3.2.0.29 (Rust) | 1.815 | 1.671 | 2.323 | 2.982 | 600 x 2 |  |  |
| medium x1 | MeshLib 3.2.0.3 (Rust) | 1.618 | 1.688 | 2.515 | 3.463 | 600 x 2 | 1.01x / 1.08x / 1.16x |  |
| medium x1 | Crater cpu-only | 12.16 | 11.34 | 12.75 | 13.29 (max) | 99 x 2 |  | 0.15x / 0.18x / - |
| medium x1 | Crater gpu-cpu | 3.246 | 2.306 | 2.358 | 2.447 (max) | 99 x 2 |  | 0.72x / 0.99x / - |
| medium x1 | Crater gpu-only | 2.291 | 2.291 | 2.370 | 3.306 (max) | 99 x 2 |  | 0.73x / 0.98x / - |
| huge x1 | MeshLib 3.2.0.29 (Rust) | 3.980 | 2.410 | 3.144 | 3.747 | 600 x 2 |  |  |
| huge x1 | MeshLib 3.2.0.3 (Rust) | 3.656 | 2.369 | 3.260 | 4.010 | 600 x 2 | 0.98x / 1.04x / 1.07x |  |
| huge x1 | Crater cpu-only | 22.10 | 17.51 | 20.67 | 23.84 (max) | 99 x 2 |  | 0.14x / 0.15x / - |
| huge x1 | Crater gpu-cpu | 12.27 | 2.872 | 2.958 | 4.885 (max) | 99 x 2 |  | 0.84x / 1.06x / - |
| huge x1 | Crater gpu-only | 2.869 | 2.850 | 2.926 | 3.080 (max) | 99 x 2 |  | 0.85x / 1.07x / - |
| giant x1 | MeshLib 3.2.0.29 (Rust) | 11.73 | 9.041 | 12.44 | 13.83 (max) | 99 x 1 |  |  |
| giant x1 | MeshLib 3.2.0.3 (Rust) | 9.023 | 8.999 | 11.16 | 12.46 (max) | 99 x 1 | 1.00x / 0.90x / 0.90x |  |
| giant x1 | Crater cpu-only | 58.33 | 51.51 | 59.14 | 61.01 (max) | 25 x 2 |  | 0.18x / 0.21x / 0.23x |
| giant x1 | Crater gpu-cpu | 53.79 | 3.632 | 3.781 | 3.788 (max) | 25 x 2 |  | 2.49x / 3.29x / 3.65x |
| giant x1 | Crater gpu-only | 3.583 | 3.661 | 3.723 | 3.779 (max) | 25 x 2 |  | 2.47x / 3.34x / 3.66x |

#### Simplification (wave 14 resume)

Small to Giant at x1, to 50% of the triangles. Both libraries reach the same
triangle count (480 / 15,200 / 261,632 at Small, Medium and Huge) by different
rules, so the meshes differ.

| Case | 3.2.0.3 / 3.2.0.29 | cpu-only vs 3.2.0.29 | vs 3.2.0.3 | gpu-cpu vs 3.2.0.29 | vs 3.2.0.3 |
| --- | --- | --- | --- | --- | --- |
| small x1 | 0.99x | 0.29x | 0.29x | 0.13x | 0.13x |
| medium x1 | 1.06x | 0.14x | 0.15x | 0.11x | 0.12x |
| huge x1 | 0.86x | 0.13x | 0.11x | 0.12x | 0.10x |
| giant x1 | - | 0.12x | - | 0.18x | - |

- **3.2.0.29 against 3.2.0.3:** 0.99x, 1.06x and 0.86x at Small, Medium and
  Huge, with 2 x 10 samples at Huge on a loaded host: no consistent change.
  Both versions return the same output (equal hash). 3.2.0.3 was not run at
  Giant.
- **Times side by side.** MeshLib 3.2.0.29 takes 0.43 / 9.19 / 245 / 2,386 ms
  (Small to Giant). Crater cpu-only takes 1.50 / 65.3 / 1,960 / 19,903 ms and
  gpu-cpu 3.32 / 84.2 / 2,043 / 13,526 ms.
- **As ratios:** Crater is at 0.11-0.29x of MeshLib in every cell (cpu-only
  0.29x, 0.14x, 0.13x, 0.12x; gpu-cpu 0.13x, 0.11x, 0.12x, 0.18x). MeshLib's
  shortest-edge decimation is 3.4-9x faster than Crater's greedy QEM loop.
  This is the gap between two different algorithms, not a like-for-like
  result.
- **Giant x1 is one Crater sample per lane** (19.9 s and 13.5 s), each in its
  own process, with 2 x 3 MeshLib samples around them. Read it as an order of
  magnitude.
- **gpu-seed-only** (2.10 / 9.82 / 35.8 ms at Small, Medium and Huge) is the
  GPU seeding stage alone. It is not a simplified mesh and is not compared.

| Case | Engine | one-hit | median | p95 | p99 / max | n per round x rounds | this engine / MeshLib 3.2.0.29 (med / p95 / tail) | MeshLib 3.2.0.29 / Crater lane (med / p95 / tail) |
|---|---|---|---|---|---|---|---|---|
| small x1 | MeshLib 3.2.0.29 (Rust) | 4.774 | 0.4305 | 0.5194 | 0.6553 | 500 x 2 |  |  |
| small x1 | MeshLib 3.2.0.3 (Rust) | 6.953 | 0.4281 | 0.5074 | 0.5954 | 500 x 2 | 0.99x / 0.98x / 0.91x |  |
| small x1 | Crater cpu-only | 1.789 | 1.496 | 1.647 | 1.891 | 500 x 2 |  | 0.29x / 0.32x / 0.35x |
| small x1 | Crater gpu-cpu | 4.973 | 3.320 | 3.561 | 3.836 | 500 x 2 |  | 0.13x / 0.15x / 0.17x |
| small x1 | Crater gpu-seed-only (not a result) | 2.107 | 2.096 | 2.134 | 2.175 | 500 x 2 |  | 0.21x / 0.24x / 0.30x |
| medium x1 | MeshLib 3.2.0.29 (Rust) | 11.76 | 9.189 | 10.92 | 12.18 (max) | 99 x 2 |  |  |
| medium x1 | MeshLib 3.2.0.3 (Rust) | 11.85 | 9.726 | 11.58 | 15.04 (max) | 99 x 2 | 1.06x / 1.06x / 1.23x |  |
| medium x1 | Crater cpu-only | 56.75 | 65.27 | 80.44 | 87.47 (max) | 40 x 2 |  | 0.14x / 0.14x / 0.14x |
| medium x1 | Crater gpu-cpu | 96.72 | 84.18 | 99.01 | 102.7 (max) | 40 x 2 |  | 0.11x / 0.11x / 0.12x |
| medium x1 | Crater gpu-seed-only (not a result) | 38.36 | 9.823 | 9.896 | 10.29 (max) | 40 x 2 |  | 0.94x / 1.10x / 1.18x |
| huge x1 | MeshLib 3.2.0.29 (Rust) | 207.8 | 245.1 | 285.8 | 285.8 (max) | 10 x 2 |  |  |
| huge x1 | MeshLib 3.2.0.3 (Rust) | 246.5 | 209.6 | 245.1 | 245.1 (max) | 10 x 2 | 0.86x / 0.86x / 0.86x |  |
| huge x1 | Crater cpu-only | 1939.9 | 1959.5 | 2192.2 | 2192.2 (max) | 3 x 2 |  | 0.13x / 0.13x / 0.13x |
| huge x1 | Crater gpu-cpu | 2217.8 | 2043.2 | 2126.0 | 2126.0 (max) | 3 x 2 |  | 0.12x / 0.13x / 0.13x |
| huge x1 | Crater gpu-seed-only (not a result) | 160.2 | 35.75 | 35.80 | 35.80 (max) | 3 x 2 |  | 6.86x / 7.98x / 7.98x |
| giant x1 | MeshLib 3.2.0.29 (Rust) | 2346.8 | 2385.5 | 2518.0 | 2518.0 (max) | 3 x 2 |  |  |
| giant x1 | Crater cpu-only | 19184.1 | 19902.5 | 19902.5 | 19902.5 (max) | 1 x 1 |  | 0.12x / 0.13x / 0.13x |
| giant x1 | Crater gpu-cpu | 16778.0 | 13525.9 | 13525.9 | 13525.9 (max) | 1 x 1 |  | 0.18x / 0.19x / 0.19x |

### Cells where MeshLib 3.2.0.29 is ahead (wave 14 resume)

**Exact Boolean** (from the tables above): every Small cell on every lane, x1
and x10 (Crater at 0.41-0.73x); at Medium, gpu-cpu in every cell (0.72-0.97x),
gpu-only at x1 Difference and Intersection (0.95x, 0.88x) and cpu-only at x1
Difference and Intersection (0.98x, 0.95x). Crater is ahead in every Huge and
Giant cell.

**Other features.** Each entry is the MeshLib 3.2.0.29 median divided by the
Crater lane's median; below 1x MeshLib is faster. "none" means Crater leads in
every measured cell of that lane. ICP and simplification compare different
procedures (see their section) and are listed for completeness only.

| Feature | Lane | Cells where MeshLib 3.2.0.29 is ahead (Crater median as a multiple of MeshLib speed) |
|---|---|---|
| Plane slice | cpu-only | Medium x1 0.37x; Huge x1 0.08x; Giant x1 0.04x; Medium x10 0.41x; Huge x10 0.14x; Giant x10 0.11x |
| Plane slice | gpu-cpu | Small x1 0.12x; Medium x1 0.26x; Huge x1 0.66x; Giant x1 level (1.00x); Small x10 0.21x; Medium x10 0.57x |
| Plane slice | gpu-only | Small x1 0.15x; Medium x1 0.44x; Small x10 0.37x |
| Level set | cpu-only | Small x1 0.06x; Medium x1 0.04x; Huge x1 0.05x; Giant x1 0.07x; Small x10 0.05x; Medium x10 0.04x; Huge x10 0.05x; Giant x10 0.05x |
| Level set | gpu-cpu | Small x1 0.22x; Medium x1 0.44x; Small x10 0.32x; Medium x10 0.84x |
| Level set | gpu-only | Small x1 0.41x; Small x10 0.55x |
| Convex hull | cpu-only (cpu-geometry) | none |
| Convex hull | gpu-cpu (gpu-geometry, upload) | Medium x1 0.69x; Medium x10 0.81x |
| Convex hull | gpu-cpu (gpu-asset-geometry, resident input) | Medium x1 0.71x; Medium x10 0.83x |
| Graph geodesic | cpu-only | none |
| Graph geodesic | gpu-cpu (gpu-emit) | Small x1 0.16x |
| Graph geodesic | gpu-only | Small x1 0.16x |
| Unsigned distance grid | cpu-only | Small x1 0.44x; Medium x1 0.33x; Huge x1 0.23x; Giant x1 0.20x |
| Unsigned distance grid | gpu-cpu | none |
| Unsigned distance grid | gpu-only | none |
| Point-to-plane ICP | cpu-only | Small x1 0.04x; Medium x1 0.15x; Huge x1 0.14x; Giant x1 0.18x |
| Point-to-plane ICP | gpu-cpu | Small x1 0.15x; Medium x1 0.72x; Huge x1 0.84x |
| Point-to-plane ICP | gpu-only | Small x1 0.15x; Medium x1 0.73x; Huge x1 0.85x |
| Simplification | cpu-only | Small x1 0.29x; Medium x1 0.14x; Huge x1 0.13x; Giant x1 0.12x |
| Simplification | gpu-cpu | Small x1 0.13x; Medium x1 0.11x; Huge x1 0.12x; Giant x1 0.18x |
| Dihedral segmentation | cpu-only | Small x1 0.19x; Medium x1 0.04x; Huge x1 0.03x; Giant x1 0.03x |
| Dihedral segmentation | gpu-cpu | Small x1 0.32x |
| Dihedral segmentation | gpu-only | Small x1 0.35x |

**Lanes that changed sides between 3.2.0.3 and 3.2.0.29, outside the
Boolean:**

- Plane slice, Giant x1, gpu-cpu: 1.04x against 3.2.0.3, 1.00x against 3.2.0.29.

### Not measured (wave 14 resume)

- **x10 for geodesic, distance, segmentation, ICP and simplification** against
  3.2.0.29. Twelve agents shared `gpu-bench.lock` and this campaign had the
  lowest priority; a hold waited up to 20 minutes for its turn. The
  coordinator cut the scope to x1 at every size. Geodesic Small, Medium and
  Huge x10 exist from the first phase with 3.2.0.3 only.
- **Offset.** Not measured here. The offset comparison against MeshLib
  3.2.0.29 belongs to another branch (`measure/w15-coverage-points`).
- **MeshLib 9009f675 for ICP, simplification and offset.** No executable
  exists and none was built, so there is no 3.2-against-9009f675 ratio for
  them.
- **MeshLib 9009f675 hull at x10.** The C++ adapter makes one hull per sample.
- **The Boolean variant that consumes its inputs** (temporary AABB tree,
  3.2.0.29). The matrix keeps the by-reference span of 2026-11-14.
- **MeshLib 9009f675 and Trueform in the 3.2.0.29 Boolean holds.** Their
  2026-11-14 figures stand; they were not re-run beside 3.2.0.29.
- **A quiet host.** No hold of this campaign ran on an idle machine (see
  "Host load"). Ratios are same-hold; absolute times and tails are not
  quiet-host values.
- **Second MeshLib rounds in three cells.** 9009f675 distance at Small (one
  round), ICP at Giant (one round per version) and simplification at Giant
  (3.2.0.29 only; one Crater sample per lane).

### Files (wave 14 resume)

All paths are under `benchmarks/reports/runs/2026-11-15-windows-w14r-meshlib-3.2/`.

| Path | Contents |
|---|---|
| `boolean/results.json`, `boolean/tables/` | Pooled Boolean statistics per cell, the per-pose agreement data and the tables of this section |
| `boolean/raw/`, `boolean/requests/` | Per-run Crater JSON and logs, condensed MeshLib results (samples, op-only times, per-pose triangles, volumes, validation) and the request files |
| `boolean/holds.jsonl`, `boolean/run.log` | Per-hold gate, load and job status of the Boolean campaign |
| `results.json`, `results.md`, `tables/` | Feature statistics per cell and round (phases `v29` and `v3`) and the generated tables |
| `raw/<hold>/` | Per-job runner output of the feature holds (`*-noml31` are two first-phase geodesic holds whose 9009f675 jobs failed to start and were repeated) |
| `holds/`, `holds.jsonl`, `logs/` | Hold specifications, per-hold gate and job status, hold logs |
| `scripts/runner/`, `scripts/runner-3.2.0-29/` | Runner sources and cargo manifests for meshlib 3.2.0-3 (new bin `meshlib32_w14r`) and for meshlib 3.2.0-29 (all three bins) |
| `scripts/*.py`, `scripts/queue.sh` | Hold drivers, campaigns, assemblers and the copy script |
| `build-info.json` | Hashes of every executable and fixture, crate and native package provenance, build commands |
<!-- w14r:end -->

## Not measured

This list is the state of 2026-11-14. Convex hull, graph geodesic, distance
grid, segmentation, ICP, simplification and the missing plane slice and level
set cells were measured on 2026-11-15/16; see "Remaining features" and "Not
measured (wave 14 resume)" above.

- **Convex hull, geodesic, offset, simplification, ICP and distance map** are
  not measured. Their MeshLib 9009f675 runners are part of the large
  non-Boolean C++ harness. Porting each to the Rust crate's API, and checking
  that the port matches the C++ outputs, did not fit in this session. Plane
  slice and level set were ported and smoke-checked against the C++ outputs
  first.
- **Secondary-screen coverage.** No x10 runs, and no Small or Medium runs.
- **MeshLib 3.1.4** itself, the vendor's stated baseline, was not built or
  measured.
- **Platform.** Windows only: Ryzen 9 7950X, RTX 4090. MeshLib's Booleans run
  on the CPU; no MeshLib GPU path is involved.

## License

MeshLib 3.2.0.3 and 3.2.0.29 are distributed under the MeshLib "NON-COMMERCIAL
& education LICENSE AGREEMENT" (AMV Consulting LLC). They were used here for
non-commercial
evaluation only. This runner and these results grant no commercial-use rights.
No MeshLib binaries, DLLs or the native zip are committed. Only the runner
source, its `Cargo.toml` and `Cargo.lock`, and the measured results are.

## Files

All paths are under `benchmarks/results/2026-11-14-windows-meshlib-3.2/`.

| Path | Contents |
|---|---|
| `results.md`, `results.json` | Pooled per-cell statistics and the per-pose agreement data |
| `raw/` | Per-run Crater JSON and logs, plus condensed competitor results (samples, op-only times, per-pose triangles, volumes and validation) |
| `requests/` | Competitor request files |
| `holds.jsonl`, `run.log` | Per-hold gate, load and job status |
| `fixtures/*/fixture.json` | Fixture provenance |
| `sec/` | Plane slice and level-set outputs and hold logs |
| `scripts/runner/` | MeshLib 3.2 Rust runner source and `build-info.json` |
| `scripts/*.py`, `scripts/*.sh` | Hold driver, campaign, assembler, secondary-screen and lock scripts |

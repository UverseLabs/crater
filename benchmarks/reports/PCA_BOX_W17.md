# Geometry-only PCA box

Crater fits a fresh PCA box over all input points using `pca_box_geometry`.
The operation returns f64 axes, center and half-extents. The new code groups
8,192 points per chunk, accumulates four lanes in a fixed order, then combines
the chunks in source order. The AVX2 and scalar implementations use the same
arithmetic. It parallelizes the moment and support passes at 32,768 points.
Fixed grouping can change the low bits of the moments compared with the old
serial sum. The final correction in `68d40232` also accounts for rounding
of the returned center and for departures from orthogonality in the rounded
axes. This intentionally changes the half-extent bits. On Giant, the
volume changed from 19.31604568764961 (base) to 19.31604568765067 (wave 16)
to 19.316045687653375 (corrected, 1.95e-13 relative to base).

## Enclosure and determinism

The exact check interprets each stored f32 point and each returned f64 as a
dyadic rational. Cramer's rule gives two integer half-space inequalities per
axis of the returned parallelepiped. All six inequalities ran on every point.
The figures below count failing point-axis pairs. The four tested Rayon
thread counts (1, 2, 7 and 32) produced identical center, axes and extents
on every fixture.

| Size | Points checked | Base failures | Wave 16 failures | Corrected failures | Trueform f32 failures |
|---|---:|---:|---:|---:|---:|
| Small | 482 | 4 | 2 | 0 | 3 |
| Medium | 15,202 | 5 | 3 | 0 | 2 |
| Huge | 261,634 | 3 | 4 | 0 | 4 |
| Giant | 1,325,954 | 3 | 4 | 0 | 5 |

For Trueform, the checker takes the recorded corner origin, axis vectors
and full extents and forms the center exactly before applying the same
inequalities. Trueform enclosure results (`results/2026-11-17-windows-pca-w17/trueform-enclosure.json`)

The raw file records each fixture SHA-256, all 15 output words, per-axis
violation counts and hashes at each thread count. To reproduce, export
the relevant scale with the PCA runner, run its `probe` command with the
same SFP1 file, then pass the fixture and captured probe output to the
checker. Exact check (`results/2026-11-17-windows-pca-w17/verify_enclosure.py`)
Raw evidence (`results/2026-11-17-windows-pca-w17/enclosure-and-hashes.json`)

The full release library suite passed 640 tests (57 ignored). The
oriented bounds target passed 103 tests (eight manual cases
ignored) in each of the native and WebGPU-default configurations. The GPU
oriented bounds target passed all five tests under each configuration. The
DX12 shader test passed with `CRATER_DX12_TEST_BACKENDS=dx12`. Both the
wasm package and GPU-enabled mesh library built for
`wasm32-unknown-unknown`. Gate receipts (`results/2026-11-17-windows-pca-w17/gates.json`)

## Corrected-code single-copy screen

The release runner built at `b703cd91` ran the four canonical fixtures in a
54.34-second FIFO hold. Host CPU usage was 91.59% before timing and 99.61%
afterwards. These results are provisional. Each library ran once in each
order, with the second round reversing both the library and fixture order.
Each block requested 1,000 samples with a 3.5-second sampling budget.
The pooled distributions use nearest-rank quantiles. Both cold calls are
shown separately. The 15 public geometry words matched the exact enclosure
oracle in each corrected Crater timing receipt.

| Size | CPU implementation | n | One-hit ms (r1 / r2) | CPU-only median ms | CPU-only p95 ms | CPU-only p99 ms | GPU-only | GPU-CPU |
|---|---|---:|---:|---:|---:|---:|---|---|
| Small | Crater base | 2,000 | 0.0282 / 0.0234 | 0.003 | 0.0031 | 0.0031 | n/a | n/a |
| Small | Crater corrected | 2,000 | 0.0254 / 0.0242 | 0.0015 | 0.0016 | 0.0017 | n/a | n/a |
| Small | Trueform 0.9.17 f32 | 2,000 | 0.0243 / 0.0212 | 0.011 | 0.0113 | 0.0209 | n/a | n/a |
| Small | MeshLib 3.2.0.29 | 2,000 | 5.3026 / 0.5734 | 0.0141 | 0.0252 | 0.0939 | n/a | n/a |
| Medium | Crater base | 2,000 | 0.0904 / 0.1032 | 0.0772 | 0.089 | 0.1524 | n/a | n/a |
| Medium | Crater corrected | 2,000 | 0.0529 / 0.0535 | 0.0275 | 0.0292 | 0.0471 | n/a | n/a |
| Medium | Trueform 0.9.17 f32 | 2,000 | 1.3043 / 0.7366 | 0.0745 | 0.1886 | 1.0172 | n/a | n/a |
| Medium | MeshLib 3.2.0.29 | 2,000 | 0.6055 / 0.6542 | 0.1012 | 0.1566 | 0.3116 | n/a | n/a |
| Huge | Crater base | 2,000 | 1.4545 / 1.5341 | 1.3599 | 1.5091 | 2.0396 | n/a | n/a |
| Huge | Crater corrected | 2,000 | 1.4226 / 11.308 | 0.1648 | 3.0356 | 9.6914 | n/a | n/a |
| Huge | Trueform 0.9.17 f32 | 2,000 | 2.4869 / 2.2316 | 0.6253 | 1.3977 | 2.3912 | n/a | n/a |
| Huge | MeshLib 3.2.0.29 | 2,000 | 2.7662 / 2.8379 | 1.3261 | 2.3863 | 4.6592 | n/a | n/a |
| Giant | Crater base | 1,101 | 7.0914 / 6.7616 | 6.6384 | 7.25 | 7.3741 | n/a | n/a |
| Giant | Crater corrected | 2,000 | 2.3373 / 2.6297 | 0.5283 | 1.5677 | 2.6196 | n/a | n/a |
| Giant | Trueform 0.9.17 f32 | 2,000 | 4.2381 / 3.615 | 2.7218 | 4.4721 | 5.9858 | n/a | n/a |
| Giant | MeshLib 3.2.0.29 | 1,182 | 7.6233 / 8.3095 | 5.9234 | 6.9306 | 8.17 | n/a | n/a |

Trueform had the lowest competitor median at each size. The provisional
ratios versus corrected Crater, in increasing size order, were 7.33×, 2.71×, 3.79×, 5.15×.
Manifold offers an axis-aligned box only. The public GPU lanes are unavailable
for this PCA fit. The raw evidence records both rounds, binary hashes,
sample counts, output geometry and individual samples. Hold and samples (`results/2026-11-17-windows-pca-w17/screen-x1/`)

## Corrected-code ten-copy screen

Each timed call fits ten PCA boxes to the same point set. The table reports
whole-call times. Crater and MeshLib ran with 32 logical workers available,
and the Trueform runner capped its oneTBB arena at 16 workers. The single-copy
screen used the same threading settings. Small, Medium and Huge ran in two
alternating orders in one hold. Giant used one four-library block. Every
block requested 550 samples. The figures are provisional. Starting and ending
CPU usage was 82.34% and 76.47% for the first three sizes,
and 70.7% and 81.0% for Giant. All corrected outputs matched
the same 15-word enclosure oracle as the single-copy results.

| Size | CPU implementation | n | One-hit ms (each round) | CPU-only median ms | CPU-only p95 ms | CPU-only p99 ms | GPU-only | GPU-CPU |
|---|---|---:|---:|---:|---:|---:|---|---|
| Small | Crater base | 1,100 | 0.0469 / 0.0395 | 0.0296 | 0.031 | 0.0385 | n/a | n/a |
| Small | Crater corrected | 1,100 | 0.0401 / 0.0389 | 0.0142 | 0.0146 | 0.0178 | n/a | n/a |
| Small | Trueform 0.9.17 f32 | 1,100 | 0.1188 / 0.1152 | 0.1041 | 0.1119 | 0.1366 | n/a | n/a |
| Small | MeshLib 3.2.0.29 | 1,100 | 0.497 / 0.687 | 0.1293 | 0.2215 | 0.3377 | n/a | n/a |
| Medium | Crater base | 1,100 | 0.8406 / 0.5518 | 0.746 | 0.8558 | 1.0807 | n/a | n/a |
| Medium | Crater corrected | 1,100 | 0.3133 / 0.312 | 0.2798 | 0.3267 | 0.4325 | n/a | n/a |
| Medium | Trueform 0.9.17 f32 | 1,100 | 1.7278 / 1.7982 | 0.8237 | 1.9638 | 3.446 | n/a | n/a |
| Medium | MeshLib 3.2.0.29 | 1,100 | 2.2385 / 2.0619 | 1.0138 | 1.5733 | 2.387 | n/a | n/a |
| Huge | Crater base | 1,100 | 13.5371 / 13.1175 | 12.8993 | 14.1517 | 14.5351 | n/a | n/a |
| Huge | Crater corrected | 1,100 | 6.2666 / 5.0954 | 1.7779 | 6.4562 | 10.6377 | n/a | n/a |
| Huge | Trueform 0.9.17 f32 | 1,100 | 12.7037 / 7.5507 | 6.9219 | 12.8357 | 19.0998 | n/a | n/a |
| Huge | MeshLib 3.2.0.29 | 1,100 | 13.9093 / 14.2861 | 13.2169 | 16.1964 | 19.9387 | n/a | n/a |
| Giant | Crater base | 550 | 63.3185 | 61.9424 | 71.2488 | 76.0127 | n/a | n/a |
| Giant | Crater corrected | 550 | 5.9602 | 6.4097 | 11.6428 | 16.0088 | n/a | n/a |
| Giant | Trueform 0.9.17 f32 | 550 | 21.148 | 21.1018 | 28.9508 | 47.3328 | n/a | n/a |
| Giant | MeshLib 3.2.0.29 | 550 | 62.6175 | 59.2764 | 66.0526 | 76.2374 | n/a | n/a |

In increasing size order, the provisional ratios versus the fastest measured
competitor were 7.33×, 2.94×, 3.89×, 3.29×. The fastest competitors were
Trueform, Trueform, Trueform, Trueform, respectively.
Holds and samples (`results/2026-11-17-windows-pca-w17/screen-x10/`)

## Wave 16 timing evidence

The base was `8e6a1a27`. The measured implementation was carried by
`245d1fd7`. All four runners used the same files and timing hold h2. The
starting CPU load was 89%, so the results are provisional. One copy per call.
This measures a CPU implementation. Crater has no resident or readback lane
for the geometry-only PCA operation.

| Size | Crater cpu-only base → new, median ms | Crater gpu-only | Crater gpu-cpu | Trueform 0.9.17 f32, median ms | MeshLib 3.2.0.29, median ms | Lead vs Trueform |
|---|---:|---|---|---:|---:|---:|
| Small | 0.0030 → 0.0014 | n/a | n/a | 0.0108 | 0.0131 | 7.71× |
| Medium | 0.0731 → 0.0279 | n/a | n/a | 0.0887 | 0.1047 | 3.18× |
| Huge | 1.3980 → 0.1690 | n/a | n/a | 0.6828 | 1.3527 | 4.04× |
| Giant | 6.5818 → 0.6544 | n/a | n/a | 4.0352 | 5.9812 | 6.17× |

The sixteen original h2 PCA JSON files contain the samples, one-hit, median
and p95. Crater and Trueform omit p99 below 500 samples. MeshLib also reports
p99 on its 199-sample Giant run. The raw Crater runner's version string is
generic. The file suffix identifies the base or candidate binary as recorded
by the hold. Raw PCA measurements (`results/2026-11-17-windows-proximity-obb-w16/h2/`)

Full h2 distributions, in milliseconds per call.

| Size | CPU implementation | n | One hit | Median | p95 | p99 | Maximum |
|---|---|---:|---:|---:|---:|---:|---:|
| Small | Crater base cpu-only | 2000 | 0.0284 | 0.003 | 0.0031 | 0.0031 | 0.0179 |
| Small | Crater wave 16 cpu-only | 2000 | 0.0391 | 0.0014 | 0.0015 | 0.0015 | 0.0046 |
| Small | Trueform f32 | 2000 | 0.0221 | 0.0108 | 0.0115 | 0.0178 | 0.1457 |
| Small | MeshLib | 2000 | 0.4866 | 0.0131 | 0.0183 | 0.0336 | 0.3113 |
| Medium | Crater base cpu-only | 2000 | 0.1145 | 0.0731 | 0.0846 | 0.1093 | 0.6612 |
| Medium | Crater wave 16 cpu-only | 2000 | 0.0558 | 0.0279 | 0.0285 | 0.0327 | 0.0857 |
| Medium | Trueform f32 | 2000 | 0.7005 | 0.0887 | 0.203 | 1.2574 | 8.7239 |
| Medium | MeshLib | 2000 | 0.6268 | 0.1047 | 0.1567 | 0.2159 | 2.8345 |
| Huge | Crater base cpu-only | 895 | 1.4234 | 1.398 | 1.4989 | 1.9117 | 2.2506 |
| Huge | Crater wave 16 cpu-only | 2000 | 1.3179 | 0.169 | 1.0211 | 1.5692 | 4.0366 |
| Huge | Trueform f32 | 1603 | 1.9906 | 0.6828 | 1.1007 | 2.2914 | 4.4745 |
| Huge | MeshLib | 758 | 2.623 | 1.3527 | 2.6476 | 5.6382 | 17.321 |
| Giant | Crater base cpu-only | 188 | 6.3555 | 6.5818 | 7.3021 | — | 7.9528 |
| Giant | Crater wave 16 cpu-only | 695 | 2.0114 | 0.6544 | 6.2022 | 14.663 | 30.253 |
| Giant | Trueform f32 | 276 | 9.1382 | 4.0352 | 6.9993 | — | 12.254 |
| Giant | MeshLib | 199 | 7.8357 | 5.9812 | 7.1416 | 10.14 | 10.764 |

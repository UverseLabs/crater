# Cumulative proximity verification

Merge `7d7362d3` combines the domain, PCA enclosure and exact
intersection baseline `123d53d3` with proximity `145b7b69`. The twelve
proximity production and test files have identical Git object IDs to
the reviewed proximity parent. All 25 paths changed relative to the
cumulative parent correspond exactly to that topic's reviewed delta.
The PCA implementation, runner, benchmark report and entire evidence
directory match the cumulative parent. Source identity (`results/2026-11-17-windows-proximity-cumulative/source-identity.json`)

The cumulative release library passed 868 comparisons against the
independent rational oracle. At 1, 2, 7 and 32 Rayon threads, its
29 complete public outputs matched the reviewed parents byte for byte,
including the PCA frame and the proximity work counters. Both BVH
and complete-pair enumeration recovered the exact `2^-52` gap between
disjoint closed tetrahedra, the unique tip contact, and the threshold
decisions on both sides of equality. Cumulative probe (`results/2026-11-17-windows-proximity-cumulative/cumulative-probe.json`)
Oracle inputs and driver (`results/2026-11-17-windows-proximity-obb-w17/threshold-oracle/`)

## Measurement scope

The original release library is `b703cd91`, whose minimum-distance and
signed-separation source matches `8e6a1a27`. The guarded library is
`7d7362d3`. Both use the same release benchmark source, canonical SFP1
pairs and zero contact tolerance. Both prepare query trees before the
clock. The original signed implementation prepares topology in advance
and computes component representatives in the measured query. The new
signed implementation also caches representatives in advance. Its
one-hit signed query follows the unsigned measurements in the same
process. Competitor operations run in separate prepared processes.
The timed batch retains all outputs until its clock stops.
Crater runner (`results/2026-11-17-windows-proximity-cumulative/proximity_bench.rs`)

Crater returns f64 distances, full witnesses with barycentrics, and a
relation. MeshLib 3.2.0.29 returns face IDs, f32 closest points and an
f32 squared minimum. Its signed query returns an f32 signed distance and
collision status. Trueform 0.9.17 returns both f32 witnesses and the
squared metric for unsigned `neighbor_search`. Both unsigned adapters
take the binary64 square root after timing. Trueform offers no signed
mesh-to-mesh distance. Manifold's `MinGap` is an unsigned,
scalar, search-radius-limited query. The canonical pairs are exterior
separated and contain 960, 30,400, 523,264 and 2,651,904 triangles per
mesh. These timings do not measure the near-affine fallback or a positive
threshold decision. Crater and MeshLib use 32 logical workers. The
Trueform runner caps its oneTBB arena at 16.
[Competitor scope](COMPETITOR_COVERAGE_W16.md)

## Prepared proximity with 1 copy

The x1-all FIFO hold lasted 40.44 seconds and covered small, medium, huge, giant. CPU usage was 75.00% before timing and 84.67% afterward.
The figures are provisional. Each measured call returns 1 result.

| Size | Operation | Original cpu-only ms | Guarded cpu-only ms | gpu-only | gpu-cpu | MeshLib ms | Trueform ms | Original / guarded | Fastest competitor / guarded |
|---|---|---:|---:|---|---|---:|---:|---:|---:|
| Small | Minimum | 0.041 | 0.0282 | n/a | n/a | 0.008 | 0.0223 | 1.45x | 0.28x (MeshLib) |
| Small | Signed | 0.091 | 0.0282 | n/a | n/a | 0.0084 | n/a | 3.23x | 0.30x (MeshLib) |
| Medium | Minimum | 0.0934 | 0.0374 | n/a | n/a | 0.0183 | 0.0267 | 2.50x | 0.49x (MeshLib) |
| Medium | Signed | 2.518 | 0.037 | n/a | n/a | 0.0184 | n/a | 68.05x | 0.50x (MeshLib) |
| Huge | Minimum | 0.5071 | 0.0915 | n/a | n/a | 0.0661 | 0.0692 | 5.54x | 0.72x (MeshLib) |
| Huge | Signed | 40.8694 | 0.1036 | n/a | n/a | 0.0816 | n/a | 394.49x | 0.79x (MeshLib) |
| Giant | Minimum | 1.8023 | 0.2512 | n/a | n/a | 0.1593 | 0.2859 | 7.17x | 0.63x (MeshLib) |
| Giant | Signed | 215.272 | 0.2604 | n/a | n/a | 0.1664 | n/a | 826.70x | 0.64x (MeshLib) |

Raw distributions in milliseconds per complete call. The p99 column requires 500 samples.

| Size | Operation | CPU implementation | n | One-hit ms | cpu-only median ms | p95 ms | p99 ms | Max ms | gpu-only | gpu-cpu |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| Small | Minimum | Original Crater | 650 | 0.092 | 0.041 | 0.045 | 0.061 | 0.0798 | n/a | n/a |
| Small | Minimum | Guarded Crater | 650 | 0.081 | 0.0282 | 0.0323 | 0.0429 | 0.0967 | n/a | n/a |
| Small | Minimum | MeshLib | 650 | 0.6422 | 0.008 | 0.0082 | 0.0091 | 0.0122 | n/a | n/a |
| Small | Minimum | Trueform | 650 | 0.4935 | 0.0223 | 0.044 | 0.165 | 1.1556 | n/a | n/a |
| Small | Signed | Original Crater | 650 | 0.1325 | 0.091 | 0.1292 | 0.1526 | 0.1815 | n/a | n/a |
| Small | Signed | Guarded Crater | 650 | 0.0326 | 0.0282 | 0.0378 | 0.0652 | 0.0948 | n/a | n/a |
| Small | Signed | MeshLib | 650 | 0.9283 | 0.0084 | 0.0088 | 0.0117 | 0.0219 | n/a | n/a |
| Medium | Minimum | Original Crater | 650 | 0.1616 | 0.0934 | 0.0984 | 0.1187 | 0.1372 | n/a | n/a |
| Medium | Minimum | Guarded Crater | 650 | 0.1024 | 0.0374 | 0.0415 | 0.064 | 0.1264 | n/a | n/a |
| Medium | Minimum | MeshLib | 650 | 0.1453 | 0.0183 | 0.0202 | 0.0407 | 0.2036 | n/a | n/a |
| Medium | Minimum | Trueform | 650 | 0.1095 | 0.0267 | 0.0503 | 0.0785 | 0.1484 | n/a | n/a |
| Medium | Signed | Original Crater | 650 | 2.7075 | 2.518 | 2.7484 | 3.0437 | 3.799 | n/a | n/a |
| Medium | Signed | Guarded Crater | 650 | 0.0715 | 0.037 | 0.0381 | 0.0436 | 0.0772 | n/a | n/a |
| Medium | Signed | MeshLib | 650 | 0.0729 | 0.0184 | 0.0199 | 0.0326 | 0.0625 | n/a | n/a |
| Huge | Minimum | Original Crater | 650 | 1.2969 | 0.5071 | 0.5919 | 0.6693 | 0.8464 | n/a | n/a |
| Huge | Minimum | Guarded Crater | 650 | 0.1905 | 0.0915 | 0.1123 | 0.1366 | 0.2597 | n/a | n/a |
| Huge | Minimum | MeshLib | 650 | 0.1871 | 0.0661 | 0.0771 | 0.1191 | 0.2046 | n/a | n/a |
| Huge | Minimum | Trueform | 650 | 0.2227 | 0.0692 | 0.1137 | 0.1524 | 1.0301 | n/a | n/a |
| Huge | Signed | Original Crater | 57 | 36.8565 | 40.8694 | 44.2812 | n/a | 46.5709 | n/a | n/a |
| Huge | Signed | Guarded Crater | 650 | 0.163 | 0.1036 | 0.1088 | 0.1328 | 0.169 | n/a | n/a |
| Huge | Signed | MeshLib | 650 | 0.1956 | 0.0816 | 0.0885 | 0.1225 | 0.159 | n/a | n/a |
| Giant | Minimum | Original Crater | 650 | 2.7781 | 1.8023 | 2.3417 | 3.3647 | 7.3274 | n/a | n/a |
| Giant | Minimum | Guarded Crater | 650 | 0.4025 | 0.2512 | 0.2768 | 0.2991 | 0.3261 | n/a | n/a |
| Giant | Minimum | MeshLib | 650 | 0.5706 | 0.1593 | 0.2936 | 0.5264 | 1.3282 | n/a | n/a |
| Giant | Minimum | Trueform | 650 | 0.3561 | 0.2859 | 0.675 | 1.8096 | 2.4975 | n/a | n/a |
| Giant | Signed | Original Crater | 11 | 228.988 | 215.272 | 227.01 | n/a | 227.01 | n/a | n/a |
| Giant | Signed | Guarded Crater | 650 | 0.39 | 0.2604 | 0.3217 | 0.3642 | 0.4699 | n/a | n/a |
| Giant | Signed | MeshLib | 650 | 0.3284 | 0.1664 | 0.3299 | 0.4774 | 0.6747 | n/a | n/a |

Preparation is outside the query clock. Separately observed preparation times in milliseconds for both meshes, first the query trees and then the additional signed preparation.

| Size | Original tree / signed cpu-only ms | Guarded tree / signed cpu-only ms | gpu-only | gpu-cpu |
|---|---:|---:|---|---|
| Small | 0.6334 / 0.1523 | 0.7507 / 0.1608 | n/a | n/a |
| Medium | 26.9715 / 3.8253 | 26.6103 / 5.1233 | n/a | n/a |
| Huge | 543.96 / 20.0438 | 540.819 / 37.9384 | n/a | n/a |
| Giant | 3274.95 / 115.721 | 3460.94 / 161.733 | n/a | n/a |

The raw files contain each sample, the fixture and executable hashes, both Crater witnesses and the competitor results. Hold and samples (`results/2026-11-17-windows-proximity-cumulative/x1/`)

## Prepared proximity with 10 copies

The x10-all FIFO hold lasted 77.53 seconds and covered small, medium, huge, giant. CPU usage was 92.12% before timing and 82.86% afterward.
The figures are provisional. Each measured call returns 10 results for repeated queries against the same prepared pair.

| Size | Operation | Original cpu-only ms | Guarded cpu-only ms | gpu-only | gpu-cpu | MeshLib ms | Trueform ms | Original / guarded | Fastest competitor / guarded |
|---|---|---:|---:|---|---|---:|---:|---:|---:|
| Small | Minimum | 0.404 | 0.2906 | n/a | n/a | 0.0789 | 0.2247 | 1.39x | 0.27x (MeshLib) |
| Small | Signed | 1.2344 | 0.2849 | n/a | n/a | 0.0834 | n/a | 4.33x | 0.29x (MeshLib) |
| Medium | Minimum | 0.9247 | 0.3755 | n/a | n/a | 0.1825 | 0.3279 | 2.46x | 0.49x (MeshLib) |
| Medium | Signed | 25.139 | 0.3748 | n/a | n/a | 0.1853 | n/a | 67.07x | 0.49x (MeshLib) |
| Huge | Minimum | 5.4133 | 1.0468 | n/a | n/a | 0.718 | 1.1065 | 5.17x | 0.69x (MeshLib) |
| Huge | Signed | 429.631 | 1.0582 | n/a | n/a | 0.7338 | n/a | 406.00x | 0.69x (MeshLib) |
| Giant | Minimum | 18.1062 | 2.6791 | n/a | n/a | 1.5231 | 3.551 | 6.76x | 0.57x (MeshLib) |
| Giant | Signed | 2129.19 | 2.6711 | n/a | n/a | 1.6087 | n/a | 797.12x | 0.60x (MeshLib) |

Raw distributions in milliseconds per complete call. The p99 column requires 500 samples.

| Size | Operation | CPU implementation | n | One-hit ms | cpu-only median ms | p95 ms | p99 ms | Max ms | gpu-only | gpu-cpu |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| Small | Minimum | Original Crater | 650 | 0.4604 | 0.404 | 0.4429 | 0.5152 | 1.55 | n/a | n/a |
| Small | Minimum | Guarded Crater | 650 | 0.3971 | 0.2906 | 0.3709 | 0.5159 | 0.6618 | n/a | n/a |
| Small | Minimum | MeshLib | 650 | 0.1522 | 0.0789 | 0.0834 | 0.0997 | 0.1289 | n/a | n/a |
| Small | Minimum | Trueform | 650 | 0.7315 | 0.2247 | 0.4912 | 1.3233 | 2.3875 | n/a | n/a |
| Small | Signed | Original Crater | 650 | 0.8499 | 1.2344 | 3.7531 | 6.0973 | 10.3811 | n/a | n/a |
| Small | Signed | Guarded Crater | 650 | 0.2955 | 0.2849 | 0.3011 | 0.3467 | 0.4955 | n/a | n/a |
| Small | Signed | MeshLib | 650 | 0.1345 | 0.0834 | 0.089 | 0.1036 | 0.1211 | n/a | n/a |
| Medium | Minimum | Original Crater | 650 | 0.9696 | 0.9247 | 1.0124 | 1.0644 | 1.1564 | n/a | n/a |
| Medium | Minimum | Guarded Crater | 650 | 0.471 | 0.3755 | 0.4021 | 0.4459 | 0.51 | n/a | n/a |
| Medium | Minimum | MeshLib | 650 | 0.2289 | 0.1825 | 0.3114 | 0.4904 | 1.06 | n/a | n/a |
| Medium | Minimum | Trueform | 650 | 0.574 | 0.3279 | 1.2535 | 2.5275 | 5.5693 | n/a | n/a |
| Medium | Signed | Original Crater | 91 | 25.9557 | 25.139 | 28.2104 | n/a | 43.6842 | n/a | n/a |
| Medium | Signed | Guarded Crater | 650 | 0.4217 | 0.3748 | 0.3892 | 0.4349 | 0.505 | n/a | n/a |
| Medium | Signed | MeshLib | 650 | 0.2605 | 0.1853 | 0.1919 | 0.2316 | 0.2917 | n/a | n/a |
| Huge | Minimum | Original Crater | 391 | 5.8546 | 5.4133 | 7.1658 | n/a | 12.0054 | n/a | n/a |
| Huge | Minimum | Guarded Crater | 650 | 1.2444 | 1.0468 | 1.322 | 2.3208 | 6.266 | n/a | n/a |
| Huge | Minimum | MeshLib | 650 | 0.891 | 0.718 | 0.8475 | 0.9518 | 1.0059 | n/a | n/a |
| Huge | Minimum | Trueform | 650 | 1.0447 | 1.1065 | 3.3997 | 6.8044 | 11.129 | n/a | n/a |
| Huge | Signed | Original Crater | 6 | 422.767 | 429.631 | 467.098 | n/a | 467.098 | n/a | n/a |
| Huge | Signed | Guarded Crater | 650 | 1.147 | 1.0582 | 1.1984 | 1.3582 | 1.709 | n/a | n/a |
| Huge | Signed | MeshLib | 650 | 0.8638 | 0.7338 | 1.0935 | 1.7785 | 3.7982 | n/a | n/a |
| Giant | Minimum | Original Crater | 120 | 19.3212 | 18.1062 | 19.3725 | n/a | 29.6948 | n/a | n/a |
| Giant | Minimum | Guarded Crater | 650 | 3.1022 | 2.6791 | 3.384 | 4.0212 | 4.6884 | n/a | n/a |
| Giant | Minimum | MeshLib | 650 | 2.0165 | 1.5231 | 1.8225 | 1.9389 | 2.0193 | n/a | n/a |
| Giant | Minimum | Trueform | 508 | 7.7448 | 3.551 | 8.3553 | 13.8757 | 32.7794 | n/a | n/a |
| Giant | Signed | Original Crater | 5 | 2135.98 | 2129.19 | 2253.99 | n/a | 2253.99 | n/a | n/a |
| Giant | Signed | Guarded Crater | 650 | 2.327 | 2.6711 | 3.3822 | 4.3941 | 6.0302 | n/a | n/a |
| Giant | Signed | MeshLib | 650 | 2.1204 | 1.6087 | 2.1992 | 2.9045 | 3.6935 | n/a | n/a |

Preparation is outside the query clock. Separately observed preparation times in milliseconds for both meshes, first the query trees and then the additional signed preparation.

| Size | Original tree / signed cpu-only ms | Guarded tree / signed cpu-only ms | gpu-only | gpu-cpu |
|---|---:|---:|---|---|
| Small | 0.6853 / 0.0999 | 0.7407 / 0.1703 | n/a | n/a |
| Medium | 26.9405 / 4.5193 | 27.2031 / 7.346 | n/a | n/a |
| Huge | 556.959 / 26.7801 | 630.683 / 44.5788 | n/a | n/a |
| Giant | 3624.76 / 119.556 | 3610.23 / 181.56 | n/a | n/a |

The raw files contain each sample, the fixture and executable hashes, both Crater witnesses and the competitor results. Hold and samples (`results/2026-11-17-windows-proximity-cumulative/x10/`)

## Geometry of the four measured pairs

An independent whole-mesh reference reads the original binary32 coordinates
as integer multiples of `2^-149`. It verifies a positive gap on the x axis
and obtains a feasible upper bound from one triangle pair. Integer AABB
bounds retain every pair that could match or improve that upper bound.
The narrow phase compares squared vertex-face, vertex-edge and edge-edge
distances as exact fractions. On all four pairs the two reported triangle
IDs attain the global minimum. An independent reviewer reproduced all four
squared minima with a separate projection-based filter and rational oracle.
Global reference (`results/2026-11-17-windows-proximity-cumulative/exact_fixture_gap.py`)

| Size | Nearest f64 to exact gap | Crater signed error in ULPs | Crater absolute error | MeshLib absolute error | Trueform absolute error | Exact minimizing pairs |
|---|---:|---:|---:|---:|---:|---:|
| Small | 0.013781027953187256 | +30 | 5.262e-17 | 1.817e-8 | 1.817e-8 | 4 |
| Medium | 0.016971751485793732 | −51 | 1.785e-16 | 4.200e-8 | 4.200e-8 | 4 |
| Huge | 0.01486547974366011 | +6 | 9.545e-18 | 1.422e-8 | 4.317e-6 | 6 |
| Giant | 0.014830655959394298 | −64 | 1.104e-16 | 3.873e-8 | 1.241e-7 | 6 |

The original and guarded Crater distances agree bit for bit on these
four pairs. Their f64 values differ from the correctly rounded global
minimum by 6–64 ULPs. Small and Medium each select one of four exact
ties. Their floating-point distance comparison resolves those ties
differently from lexicographic ordering of the exact minimizing face IDs.

The guarded public query also resolved each global distance between
two adjacent binary64 thresholds. The lower threshold classified the
meshes as separated and the upper threshold classified them as within
tolerance, as independently predicted by the exact rational squared
distances. Threshold changes preserved both witnesses, their barycentric
coordinates and their metric bits. These comparisons cover the exterior
separation relation for the canonical pairs.
Raw exact gaps and decisions (`results/2026-11-17-windows-proximity-cumulative/fixture-gaps.json`)
Public threshold probe (`results/2026-11-17-windows-proximity-cumulative/certify_gap.rs`)

## Cumulative release gates

The release library passed 645 tests. Its suite marks 57 tests as ignored.
With both native and WebGPU-default limits, mesh proximity passed 92
tests, oriented bounds passed 103, intersection passed 15 and domain
queries passed 10. The four suites mark 9, 8, 1 and 1 tests as ignored,
respectively. GPU fidelity passed both tests under each configuration.
The hardware DX12 fidelity test passed on the same cumulative build.
Both `crater-wasm` and the GPU-enabled mesh crate built for
`wasm32-unknown-unknown`. CPU gates (`results/2026-11-17-windows-proximity-cumulative/gates-cpu.json`)
Library and GPU gates (`results/2026-11-17-windows-proximity-cumulative/gates-critical.json`)
WASM artifact (`results/2026-11-17-windows-proximity-cumulative/wasm.json`)

The canonical PCA runner reproduced all 15 binary64 values on each
fixture at 1, 2, 7 and 32 threads. The independent proximity review
checked the eight input hashes, four timing executables, all 56
distributions across both holds, rational gaps, exact tie sets and all
48 adjacent-threshold search decisions.
PCA output hashes (`results/2026-11-17-windows-proximity-cumulative/cumulative-pca.json`)
Independent review (`results/2026-11-17-windows-proximity-cumulative/independent-review/README.md`)

## Verification after Boolean, mesh I/O and distance integration

The guarded release at `3d4a7179` includes the corrected Boolean, mesh I/O
and distance changes. Its twelve proximity source and test files match the
reviewed `089c9102` blobs, as does the shared arbitrary-precision integer
implementation. The opt-in exact-distance API has its own release.
Source identities and gate results (`results/2026-11-18-windows-w17-proximity-after-distance/verification.json`)

On the cumulative production code, all 29 public output lines matched the
earlier release at 1, 2, 7 and 32 Rayon threads. These include witness
coordinates, barycentrics, source faces, relation, work counters and the
PCA frame. The mixed-scale oracle passed 868 checks. Across the four
canonical mesh pairs, all 48 positive-threshold decisions agreed with the
independent rational squared gaps. Earlier x1 and x10 CPU timing receipts
were rechecked against their original inputs and executables. Those
measurements remain provisional under the recorded host load.
Raw build and output logs (`results/2026-11-18-windows-w17-proximity-after-distance/raw-gates.zip`)

The release library passed 602 tests and lists 56 ignored. The 14
integration targets passed 367 tests under native limits and 367 under
WebGPU-default limits, with 28 ignored under each. These include the
physical DX12 fidelity test and the corrected Boolean fingerprints for
union, difference and intersection. The two Wasm products built for
`wasm32-unknown-unknown`. The portable verifier checks each library test
name exactly once and compares semantic outputs to the original receipts.
Verify the packet (`results/2026-11-18-windows-w17-proximity-after-distance/verify.py`)

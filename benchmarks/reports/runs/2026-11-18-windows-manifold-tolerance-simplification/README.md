# Tolerance-based simplification

Crater’s default greedy simplifier uses an explicit face target. Manifold exposes `Manifold::Simplify(double tolerance)` and chooses the number of triangles according to its geometric tolerance. For a fixed input we can select a tolerance outside the clock and check the resulting face count. The matched-count experiment represents those specific tolerances and fixtures. The target-count benchmark continues to compare APIs that accept a target directly. [Manifold 3.4.0 public API](https://github.com/elalish/manifold/blob/bf2a603432de12421a1267fce080ceca9bf25960/include/manifold/manifold.h#L378) · [Manifold 3.4.0 implementation](https://github.com/elalish/manifold/blob/bf2a603432de12421a1267fce080ceca9bf25960/src/manifold.cpp#L316)

## Historical processing measurements

The November 16 processing adapter used Manifold 3.5.1 at `0d9abcd7` and a 16-worker TBB limit. Its untimed helper bisects tolerance logarithmically from 1e−7 to 1, keeping the closest face count found in at most 28 probes. The timed CPU call started with a prepared native Manifold and returned both the simplified solid and an exported `MeshGL`. Each row measured one input. The first result and warmup were excluded. The historical Crater column averages the two per-round medians. The Manifold column pools individual warm observations across the rounds. [Adapter and original protocol](../../COMPETITOR_COVERAGE_W15_PROCESSING.md) · Stored tolerances

| Input | Requested Crater faces | Achieved Manifold faces | Tolerance | Crater CPU median, ms | Manifold median, ms | Manifold warm observations |
|---|---:|---:|---:|---:|---:|---:|
| Small | 480 | 480 | 0.06884788843757024 | 1.246 | 1.3819 | 1,200 |
| Medium | 15,200 | 15,200 | 0.0026379673549091634 | 60.449 | 28.1216 | 85 |
| Huge | 261,632 | 261,632 | 0.00014176448975954312 | 1,770.2 | 1,418.5778 | 10 |
| Giant | 1,325,952 | Unmeasured | — | — | — | 0 |

The Huge search completed all 28 probes. Giant calibration timed out after 92.44 seconds. No ten-copy tolerance rows were recorded at any size. Raw per-round processing comparisons · Huge calibration · Giant timeout

At Small and Medium, both exported meshes had zero boundary, nonmanifold and inconsistently oriented edges, and identical counts. They had different coordinates and triangulations. Small input-vertex to simplified surface maxima were 0.02454 for Manifold and 0.03253 for Crater. In the reverse direction the maxima were 0.02996 and 0.00845. At Medium the forward maxima were 0.00110 and 0.00195, reverse 0.00163 and 0.00049. These distance checks excluded exactly matching vertices. The detailed agreement report has no Huge Crater quality reference or Giant calibrated output. Output counts, topology and directional distances

## Manifold 3.4.0 and the current greedy operator

The newer experiment uses the identical SFP1 position and triangle bytes in both libraries. Crater `35190292` calls the ordinary CPU `simplify_mesh` with a 0.5 triangle ratio. The timed binary was built at `35190292`. The accepted geometry stage has the same implementation file for greedy simplification (Git object `0a952cda`). Manifold `bf2a6034` calls `Simplify(tolerance)` on a native solid. Each process prepares one or ten separate native inputs before timing. Each measured batch makes one ordinary call per input and retains every returned object through the stop time. The Rust caller checks every mesh and report after timing. The C++ caller checks every output status and face count, then optionally exports the first output through `GetMeshGL()` for the quality check. Both CPU lanes permit 16 workers. The native conversion, first solve and subsequent solves have separate fields in the receipts. The comparison includes neither a device operation nor a simultaneous multi-input batch API. Current adapter · Binary and fixture hashes

Calibration starts from the three historical tolerances and a Giant seed of 0.000028. Each probe starts a fresh process, prepares one native solid, performs one simplification, and records its actual triangle count. The search expands the tolerance by a factor of 1.8 until a pair of tried tolerances falls on opposite sides of the target. Subsequent probes bisect that bracket in log space. An exact achieved count ends calibration for that fixture. Otherwise the evidence reports the closest observed result and states the difference. Search wall time includes process startup and preparation. The recorded prepare and solve times are also available separately. These measured costs matter when a caller has a face budget but no previously calibrated tolerance.

The quality driver evaluates all source vertices and triangle centroids against the simplified mesh, then reverses the two surfaces. It records the larger of the two sampled maxima, source-to-output RMS, relative area and signed-volume changes, and degree statistics from the exported indexed triangles. Its distances come from closest-triangle queries at a finite set of points. Each mesh also passes a closed-manifold topology check. [Crater runtime and quality drivers](../2026-11-18-windows-w18-simplification-incidence/direct/)

To reproduce the C++ runner, place the official Manifold checkout at `source-v3.4.0` beside CMakeLists.txt, check out `bf2a603432de12421a1267fce080ceca9bf25960`, configure against TBB, and build the `mf340` target in Release mode. Run `mf340 INPUT.sfp COPIES EPOCHS TOLERANCE [OUTPUT.sfp]`. The matching Rust command is `direct INPUT.sfp COPIES EPOCHS cpu [OUTPUT.sfp]` with `RAYON_NUM_THREADS=16`. Use `direct_quality INPUT.sfp CRATER.sfp MANIFOLD.sfp` with seven Rayon workers to check the exported geometries.

## Current measured results

At the exact Small and Huge face counts, Manifold finished sooner in both the one-copy and ten-copy series. Crater’s sampled maximum distance, source-to-output RMS and absolute volume change were smaller at both sizes. Manifold’s absolute area change was smaller at both sizes. Huge maximum vertex degree was 10 for Crater and 17 for Manifold.

At Medium the initial 32-probe search and a further 129 nearby tolerances produced a closest result of 15,198 triangles, two below target. At Giant, 32 initial and 25 additional probes produced a closest result of 1,325,992 triangles, 40 above target. Including the additional probes, the search consumed 14.19 and 106.67 seconds of process wall time, respectively. The Medium and Giant timings and quality metrics use those observed counts. Other tolerances may yield different counts. The calibration table below gives the initial search costs; the raw archive contains the separate neighborhood sweep.


Times are milliseconds per complete batch. Warm medians use the pooled nearest-rank median across available series. The first call of each fresh process is reported separately. The number of warm batches applies to each implementation. Calibration, timing and quality used separate intervals under shared host load. Raw measurements · Verifier and distribution statistics

| Input | Target faces | Manifold faces | Calibrated tolerance | Probes | Calibration wall, s |
|---|---:|---:|---:|---:|---:|
| Small | 480 | 480 | 0.064858143191487555 | 9 | 0.60 |
| Medium | 15,200 | 15,198 | 0.0030649787966993093 | 32 | 2.94 |
| Huge | 261,632 | 261,632 | 0.00019025161690857693 | 13 | 6.88 |
| Giant | 1,325,952 | 1,325,992 | 3.7587174336312989e-05 | 32 | 61.84 |

| Input | Copies | Series | Warm batches | Crater median | Manifold median | Crater first calls | Manifold first calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small | 1 | 2 | 60 | 1.1265 | 0.5803 | 1.7004 / 1.5351 | 0.7038 / 0.9054 |
| Small | 10 | 2 | 24 | 13.576 | 4.739 | 11.8617 / 12.278 | 6.0741 / 4.9286 |
| Medium | 1 | 2 | 20 | 32.8901 | 20.3283 | 34.5737 / 37.2173 | 22.3681 / 22.68 |
| Medium | 10 | 2 | 8 | 330.017 | 185.314 | 330.971 / 337.278 | 187.548 / 202.039 |
| Huge | 1 | 2 | 6 | 450.13 | 164.855 | 410.169 / 482.567 | 166.98 / 166.753 |
| Huge | 10 | 2 | 2 | 4,636.72 | 1,611.42 | 4,742.61 / 4,601.52 | 1,607.29 / 1,649.43 |
| Giant | 1 | 2 | 2 | 2,562.52 | 823.532 | 2,630.25 / 2,433.24 | 841.315 / 798.28 |
| Giant | 10 | 2 | 2 | 23,551.3 | 9,210.44 | 30,541.2 / 26,048.1 | 11,663.4 / 9,942.45 |

The first paired series runs Manifold then Crater. The second reverses that order. Each preparation check uses the same serialized fixture, and both libraries construct their own in-memory inputs. The downloadable receipts include each native preparation time, per-call result counts, complete Crater report digests, per-hold load and all first/warm calls.

| Input | Mesh | Faces | Two-way sampled maximum | Source-to-output RMS | Relative area change | Relative volume change | Vertex degree p95 / maximum |
|---|---|---:|---:|---:|---:|---:|---:|
| Small | Crater | 480 | 0.0330697 | 0.00906303 | -0.00355293 | -0.00299579 | 8 / 9 |
| Small | Manifold | 480 | 0.0802118 | 0.016922 | -0.00253932 | 0.00500371 | 9 / 11 |
| Medium | Crater | 15,200 | 0.00206341 | 0.000417242 | -0.000291724 | -7.58998e-05 | 7 / 9 |
| Medium | Manifold | 15,198 | 0.00648107 | 0.000794142 | 8.01225e-05 | 2.54341e-05 | 8 / 14 |
| Huge | Crater | 261,632 | 0.000122002 | 2.74344e-05 | -3.10917e-05 | -7.05301e-06 | 7 / 10 |
| Huge | Manifold | 261,632 | 0.000410433 | 4.52047e-05 | -1.96362e-07 | -1.22468e-05 | 8 / 17 |
| Giant | Crater | 1,325,952 | 2.81288e-05 | 5.47043e-06 | -5.98628e-06 | -1.38549e-06 | 7 / 10 |
| Giant | Manifold | 1,325,992 | 8.49091e-05 | 8.71133e-06 | 2.4998e-07 | -2.93604e-06 | 8 / 19 |

Host CPU activity before and after each recorded hold was 98.3% to 86.5%, 68.9% to 79.8%, 99.5% to 88.7%, 79.2% to 95.1%. These screening measurements leave the published target-count ranking unchanged.

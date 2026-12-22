# Direct remeshing trial on the source projector and Jacobi proposals

Base implementation d110d77c8e0f72cfc1e587adb49a8d0563584482, donor reuse ec54739a200284e01d158d86f20d3375c1656bac, parallel proposals 90998e0e518029f2d8e5477e25e3b232a2eca9f8. All times are complete CPU-only operations on the same input. The output includes indexed geometry, all channels, provenance and the remeshing report. Timings use the shared Windows host under load.

The intermediate implementation borrows the original mesh and reads source-boundary membership from the validated topology. Each native parallel relaxation block writes a disjoint set of 256 proposals and references the same pre-stage mesh. The final face inversion check still visits the combined proposals in source order. Single-thread Wasm uses the serial proposal loop.

| Shape | Copies | Workers | Source | First call, ms | Next call, ms | FIFO group begins at row |
|---|---:|---:|---|---:|---:|---:|
| Medium | 10 | 16 | d110d77c | 7,003.18 | — | 0 |
| Medium | 10 | 16 | ec54739a | 7,375.21 | — | 0 |
| Medium | 10 | 16 | 90998e0e | 5,527.43 | — | 0 |
| Medium | 1 | 1 | ec54739a | 691.43 | 696.06 | 0 |
| Medium | 1 | 1 | 90998e0e | 628.80 | 697.58 | 0 |
| Medium | 1 | 7 | ec54739a | 713.58 | 700.53 | 0 |
| Medium | 1 | 7 | 90998e0e | 500.69 | 486.31 | 0 |
| Medium | 1 | 32 | ec54739a | 810.83 | 710.50 | 0 |
| Medium | 1 | 32 | 90998e0e | 554.42 | 636.54 | 0 |
| Huge | 1 | 16 | d110d77c | 18,929.86 | — | 0 |
| Huge | 1 | 16 | ec54739a | 18,623.05 | — | 0 |
| Huge | 1 | 16 | 90998e0e | 13,939.93 | — | 11 |
| Medium | 10 | 16 | 90998e0e | 4,955.99 | — | 11 |
| Medium | 10 | 16 | ec54739a | 6,663.95 | — | 11 |
| Medium | 10 | 16 | d110d77c | 6,767.92 | — | 11 |
| Huge | 1 | 16 | 90998e0e | 13,546.80 | — | 11 |
| Huge | 1 | 16 | ec54739a | 16,945.49 | — | 11 |
| Huge | 1 | 16 | d110d77c | 17,617.81 | — | 11 |

Thirty matched native outputs cover ten supported shapes/options across the three builds. Each of the three compiled Wasm modules returned complete bytes matching the released crate on its ten native-format inputs. Native output order also matched the published release on all Medium and Huge timings above. The source reviewer verified unique boundary membership/order, the unchanged donor vector, disjoint Jacobi writes, ordered error propagation and the unchanged final inversion pass.

The preceding comparison includes full native competitor calls on Small/Medium/Huge. Cross-hold and one-sample values carry their original scope.

Official native Cargo integrations on the selected release library passed 21 baseline remeshing tests and 5 constraint tests. The two ignored tests are manual benchmarks.

The release core and browser wrapper both build with Cargo for wasm32-unknown-unknown. Their SHA-256 digests, command and byte counts are in the raw packet.

## Public Cargo library comparison

Both callers use the crate’s normal public API, directly linked to the archived production rlibs. Large and ten-copy calls each have only one observation.

| Input | Copies | Source | Full call, ms | FIFO group |
|---|---:|---|---:|---:|
| Small | 1 | f4a9299e | 32.04 | 0 |
| Small | 1 | 90998e0e | 12.79 | 0 |
| Medium | 1 | f4a9299e | 1,446.19 | 0 |
| Medium | 1 | 90998e0e | 445.36 | 0 |
| Medium | 10 | f4a9299e | 14,327.02 | 0 |
| Medium | 10 | 90998e0e | 4,337.02 | 0 |
| Huge | 1 | f4a9299e | 43,807.34 | 0 |
| Huge | 1 | 90998e0e | 12,793.59 | 0 |

## Final ordinary reciprocal screen

| Input | Copies | Order | Implementation | Cold, ms | Median, ms | p95, ms | p99, ms | Maximum, ms | Warm samples |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| Small | 1 | forward | f4a9299e | 27.95 | 25.92 | 26.93 | — | 26.93 | 5 |
| Small | 1 | forward | 90998e0e | 9.49 | 10.99 | 11.64 | — | 11.64 | 5 |
| Small | 1 | forward | trueform | 12.79 | 9.84 | 16.33 | — | 39.63 | 96 |
| Small | 1 | forward | meshlib | 8.77 | 3.45 | 5.73 | 8.8441 | 9.79 | 250 |
| Small | 1 | reverse | meshlib | 4.83 | 3.21 | 4.89 | 9.6604 | 19.68 | 250 |
| Small | 1 | reverse | trueform | 41.15 | 10.93 | 16.24 | — | 23.71 | 90 |
| Small | 1 | reverse | 90998e0e | 11.67 | 10.89 | 11.93 | — | 11.93 | 5 |
| Small | 1 | reverse | f4a9299e | 29.94 | 27.15 | 30.15 | — | 30.15 | 5 |
| Small | 10 | forward | f4a9299e | 278.81 | 274.73 | 279.85 | — | 279.85 | 5 |
| Small | 10 | forward | 90998e0e | 107.98 | 118.18 | 136.15 | — | 136.15 | 5 |
| Small | 10 | forward | trueform | 104.53 | 101.09 | 122.67 | — | 122.67 | 11 |
| Small | 10 | forward | meshlib | 38.40 | 33.80 | 39.37 | — | 42.05 | 30 |
| Small | 10 | reverse | meshlib | 37.11 | 34.87 | 51.56 | — | 57.08 | 28 |
| Small | 10 | reverse | trueform | 119.63 | 105.17 | 128.10 | — | 128.10 | 10 |
| Small | 10 | reverse | 90998e0e | 107.20 | 108.22 | 117.05 | — | 117.05 | 5 |
| Small | 10 | reverse | f4a9299e | 271.14 | 287.54 | 301.08 | — | 301.08 | 5 |
| Medium | 1 | forward | f4a9299e | 1,529.83 | 1,428.98 | 1,467.32 | — | 1,467.32 | 5 |
| Medium | 1 | forward | 90998e0e | 440.55 | 462.72 | 483.43 | — | 483.43 | 5 |
| Medium | 1 | forward | trueform | 58.36 | 48.58 | 52.46 | — | 57.66 | 21 |
| Medium | 1 | forward | meshlib | 89.24 | 97.25 | 104.45 | — | 104.45 | 11 |
| Medium | 1 | reverse | meshlib | 100.58 | 84.23 | 88.44 | — | 88.44 | 12 |
| Medium | 1 | reverse | trueform | 58.89 | 46.92 | 52.24 | — | 54.00 | 22 |
| Medium | 1 | reverse | 90998e0e | 484.82 | 453.76 | 458.84 | — | 458.84 | 5 |
| Medium | 1 | reverse | f4a9299e | 1,458.06 | 1,500.03 | 1,602.47 | — | 1,602.47 | 5 |

Percentiles use nearest rank. The p99 column is populated for at least 100 warm samples. The maximum column always gives the largest observation. Competitor medians use the native runner’s lower middle sample for even sample counts.

## Geometry and fastest native peer

The unchanged Small Crater mesh had symmetric sampled maximum distance 0.030146 on input/output vertices and face centroids. The same oracle measured 0.078698 for Trueform and 0.146575 for MeshLib. These are sampled geometric deviations on one fixture. The archive includes the original exports and runnable oracle.

Historical separate-hold Giant x1 comparisons used the same fixture and target length. Crater and Trueform performed five outer iterations. MeshLib performed its complete remeshing operation with five final relaxation iterations. Trueform first/warm median was 8.851/10.136 seconds and MeshLib 11.614/11.200 seconds (three warm observations per implementation). These are complete geometry calls with different resulting triangulations. The candidate single first call above remains slower.

The actual native Rust 1.93 Cargo release build ran its library remeshing tests plus both integration targets.
- mesh_remesh test result: ok. 21 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.01s
- remesh_constraints test result: ok. 5 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.01s
- crater test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 658 filtered out; finished in 0.00s

One complete cold Giant call took 84.558 seconds. The 1,750,670-vertex, 3,501,336-triangle mesh and complete report matched the historical five-iteration reference from the earlier uninterrupted candidate run.

The original public Crater rlib independently produced the same complete Giant mesh and report. Ordered coordinate and index bits, complete result and topology reporting agree, including positive signed volume 4.221502558288961, zero boundary edges and zero orientation conflicts. The successful baseline call ran in two FIFO sectors. Its wall clock spans the intervening pause and is excluded from timings. An earlier attempt released its allocation at the memory guard and produced no result.

## Complete Huge ten-mesh batch

- Crater completed in 135.378 seconds. Its final mesh and full report matched the released Huge result.
- trueform first batch was 19.501 seconds and warm median was 15.603 seconds across 1 samples.
- meshlib first batch was 20.270 seconds and warm median was 16.335 seconds across 1 samples.

Each application ran in its own FIFO hold and retained its reported result.

## Public option and constraint boundaries

Each original and candidate native Cargo library produced identical complete result and diagnostic streams in pools of 1, 2, 7, 16 and 32 workers. Of 364 distinct cases, 95 returned a complete mesh and report and 269 returned the same error variant and text. The 3,640 calls tested all 32 rejection-policy combinations on six input geometries, all scalar option endpoints and mixed-invalid precedence, the 1,024-iteration limit, metadata lengths and growth of the declared constraint workspace. Two iterations of constrained cube remeshing reached 4,902 bytes for pins and regions together, 294 bytes for pins, and 4,608 bytes for regions. Limits one byte below, at and above each peak reproduced the original outcomes. Three corrugated meshes with 8,191, 8,192 and 8,193 vertices exercised both sides of the parallel relaxation threshold.

The public iteration, index and constraint-workspace contracts still use the original validation and error messages. The optimized topology representation and reuse change the internal allocation schedule. The archived runs exercise ordinary public calls with real declared budgets. The raw ZIP includes the complete public result stream, source and standalone verifier.

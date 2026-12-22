# Small prepared unsigned distance grid (2026-12-09)

The C75 release evaluated Small's full 64³ map at 16 CPU workers or on the NVIDIA GeForce RTX 4090. Its CPU returned the host grid in 17.178275 ms, the full GPU download took 1.744150 ms, and the fenced resident map took 1.155225 ms. MeshLib was the faster native comparison at 10.938300 ms. The ratio of the faster eligible native peer to the fastest complete host return was 6.2714×.

| Original operation | First ms, forward / reverse | Median ms, forward / reverse | p95 ms, forward / reverse | p99 ms, forward / reverse | Selected median ms |
|---|---:|---:|---:|---:|---:|
| Crater CPU | 16.24130 / 16.58540 | 17.30890 / 17.04765 | 18.59200 / 18.59420 | 18.75540 / 18.91200 | 17.178275 |
| Crater GPU to host | 10.29970 / 2.33280 | 1.75395 / 1.73435 | 1.83160 / 1.80150 | 1.90690 / 1.86880 | 1.744150 |
| Crater GPU resident | 12.86410 / 26.99840 | 1.15180 / 1.15865 | 1.17780 / 1.18595 | 1.19645 / 1.21470 | 1.155225 |
| MeshLib 3.2.0.29 | 10.73760 / 10.70740 | 10.86430 / 11.01230 | 12.15450 / 11.94290 | 13.57700 / 12.84250 | 10.938300 |
| Trueform 0.9.17 | 16.92020 / 17.54740 | 16.75500 / 16.60010 | 17.13120 / 17.18320 | 17.18070 / 17.67710 | 16.677550 |

Each native Crater process used the unmodified W16 three-lane program. It prepared the original deformed sphere, sampled the grid in x-fastest order, and set the original mesh-bounds padding to 0.1 times the diagonal. The CPU result selects the closest facet on the source coordinates and stores correctly rounded f32 distances. The GPU host clock includes the complete distance readback. The resident clock ends at the device fence and its independent check downloaded every value afterwards. Both GPU results were byte-identical to each other on this fixture. Their largest absolute difference from the CPU was 2.38418579e-07. The historical GPU accuracy bound is 1e-5 times the mesh diagonal (3.65367195e-05 here).

MeshLib's native prepared PointsToMeshProjector and Trueform's prepared neighbor search both returned all 262,144 f32 values for this grid. The largest absolute differences from the CPU reference were 2.38418579e-07 and 2.38418579e-07, respectively. These native comparison calls return distance values; closest-facet IDs and exact tie behavior were independently checked on the Crater CPU. The complete 482-vertex/960-triangle source mesh was checked word-for-word against the canonical binary fixture. The CPU values and source IDs reproduce its earlier exact-grid digest.

The table selects the mean of the two internal round medians in each original Crater visit, then averages the visits. For MeshLib it averages the two standalone nearest-rank medians. For Trueform it averages the two original native program medians. Both actor orders, source hashes, complete original grids, and the first, p95 and p99 figures are archived. A ten-second compiler-free check at ≤20% system CPU preceded and followed each accepted process. Outside workload CPU was ≤20% throughout each process on average. A 250 ms compiler roster was sampled while each process was active.

Native source `4e659d3d` and shipping revision `3a3c2b65` share crate tree `067fdc92dd354def8ae1e5c18542ba13f1cd2517`. The actual normal release library SHA-256 is `27cad9e7694aca4e1e53f9e4c5b7a5dbe32728f53988ef91394f1642d14586ad`. Verify the data with `python verify.py records.zip`. Full precision is available in `summary.json`.

A separate consumer linked to the cumulative C82 library reproduced the CPU distances and triangle IDs, both GPU output grids, the preparation and map reports, and all three typed limits. The C82 library SHA-256 is `ee559519487af6f9f8cdd146efd0834cb21311d77b452629d042d8508d8fae5d`. The timings above were collected on C75.

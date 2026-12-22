# Medium prepared unsigned distance grid (2026-12-09)

The C75 release evaluated Medium's full 64³ map at 16 CPU workers or on the NVIDIA GeForce RTX 4090. Its CPU returned the host grid in 35.853925 ms, the full GPU download took 4.084450 ms, and the fenced resident map took 3.489625 ms. MeshLib was the faster native comparison at 34.138850 ms. The ratio of the faster eligible native peer to the fastest complete host return was 8.3582×.

| Original operation | First ms, forward / reverse | Median ms, forward / reverse | p95 ms, forward / reverse | p99 ms, forward / reverse | Selected median ms |
|---|---:|---:|---:|---:|---:|
| Crater CPU | 30.78370 / 29.78490 | 35.88560 / 35.82225 | 36.47070 / 36.39725 | 37.15720 / 36.76985 | 35.853925 |
| Crater GPU to host | 4.73320 / 4.52650 | 4.08360 / 4.08530 | 4.18110 / 4.16260 | 4.39490 / 4.24140 | 4.084450 |
| Crater GPU resident | 28.11530 / 28.03450 | 3.48985 / 3.48940 | 3.54150 / 3.54910 | 3.57530 / 3.57780 | 3.489625 |
| MeshLib 3.2.0.29 | 33.08540 / 37.07860 | 34.61880 / 33.65890 | 36.61430 / 35.69840 | 38.79790 / 37.26330 | 34.138850 |
| Trueform 0.9.17 | 64.56410 / 64.22630 | 67.32050 / 67.48910 | 69.28200 / 69.29880 | 69.48350 / 69.40660 | 67.404800 |

Each native Crater process used the unmodified W16 three-lane program. It prepared the original deformed sphere, sampled the grid in x-fastest order, and set the original mesh-bounds padding to 0.1 times the diagonal. The CPU result selects the closest facet on the source coordinates and stores correctly rounded f32 distances. The GPU host clock includes the complete distance readback. The resident clock ends at the device fence and its independent check downloaded every value afterwards. Both GPU results were byte-identical to each other on this fixture. Their largest absolute difference from the CPU was 1.56462193e-07. The historical GPU accuracy bound is 1e-5 times the mesh diagonal (3.68826535e-05 here).

MeshLib's native prepared PointsToMeshProjector and Trueform's prepared neighbor search both returned all 262,144 f32 values for this grid. The largest absolute differences from the CPU reference were 1.1920929e-07 and 1.78813934e-07, respectively. These native comparison calls return distance values; closest-facet IDs and exact tie behavior were independently checked on the Crater CPU. The complete 15,202-vertex/30,400-triangle source mesh was checked word-for-word against the canonical binary fixture. The CPU values and source IDs reproduce its earlier exact-grid digest.

The table selects the mean of the two internal round medians in each original Crater visit, then averages the visits. For MeshLib it averages the two standalone nearest-rank medians. For Trueform it averages the two original native program medians. Both actor orders, source hashes, complete original grids, and the first, p95 and p99 figures are archived. A ten-second compiler-free check at ≤20% system CPU preceded and followed each accepted process. Outside workload CPU was ≤20% throughout each process on average. A 250 ms compiler roster was sampled while each process was active.

Native source `4e659d3d` and shipping revision `3a3c2b65` share crate tree `067fdc92dd354def8ae1e5c18542ba13f1cd2517`. The actual normal release library SHA-256 is `27cad9e7694aca4e1e53f9e4c5b7a5dbe32728f53988ef91394f1642d14586ad`. Verify the data with `python verify.py records.zip`. Full precision is available in `summary.json`.

A separate consumer linked to the cumulative C82 library reproduced the CPU distances and triangle IDs, both GPU output grids, the preparation and map reports, and all three typed limits. The C82 library SHA-256 is `ee559519487af6f9f8cdd146efd0834cb21311d77b452629d042d8508d8fae5d`. The timings above were collected on C75.

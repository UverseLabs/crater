# Giant prepared unsigned distance grid (2026-12-09)

The C75 release evaluated Giant's full 64³ map at 16 CPU workers or on the NVIDIA GeForce RTX 4090. Its CPU returned the host grid in 86.396350 ms, the full GPU download took 16.643800 ms, and the fenced resident map took 16.005050 ms. MeshLib was the faster native comparison at 235.959850 ms. The ratio of the faster eligible native peer to the fastest complete host return was 14.1770×.

| Original operation | First ms, forward / reverse | Median ms, forward / reverse | p95 ms, forward / reverse | p99 ms, forward / reverse | Selected median ms |
|---|---:|---:|---:|---:|---:|
| Crater CPU | 91.69010 / 82.39660 | 86.70035 / 86.09235 | 92.44675 / 89.55455 | 95.28215 / 91.90625 | 86.396350 |
| Crater GPU to host | 16.75150 / 17.63290 | 16.35270 / 16.93490 | 16.53830 / 17.09545 | 17.05785 / 17.48470 | 16.643800 |
| Crater GPU resident | 45.66140 / 58.03900 | 15.71335 / 16.29675 | 16.24875 / 16.37610 | 16.53755 / 16.72725 | 16.005050 |
| MeshLib 3.2.0.29 | 214.57880 / 223.78440 | 239.49960 / 232.42010 | 265.18400 / 241.09820 | 267.63900 / 249.27750 | 235.959850 |
| Trueform 0.9.17 | 384.54120 / 379.87000 | 457.67830 / 450.42540 | 475.20790 / 468.18260 | 475.20790 / 468.18260 | 454.051850 |

Each native Crater process used the unmodified W16 three-lane program. It prepared the original deformed sphere, sampled the grid in x-fastest order, and set the original mesh-bounds padding to 0.1 times the diagonal. The CPU result selects the closest facet on the source coordinates and stores correctly rounded f32 distances. The GPU host clock includes the complete distance readback. The resident clock ends at the device fence and its independent check downloaded every value afterwards. Both GPU results were byte-identical to each other on this fixture. Their largest absolute difference from the CPU was 1.63912773e-07. The historical GPU accuracy bound is 1e-5 times the mesh diagonal (3.6894904e-05 here).

MeshLib's native prepared PointsToMeshProjector and Trueform's prepared neighbor search both returned all 262,144 f32 values for this grid. The largest absolute differences from the CPU reference were 2.38418579e-07 and 2.38418579e-07, respectively. These native comparison calls return distance values; closest-facet IDs and exact tie behavior were independently checked on the Crater CPU. The complete 1,325,954-vertex/2,651,904-triangle source mesh was checked word-for-word against the canonical binary fixture. The CPU values and source IDs reproduce its earlier exact-grid digest.

The table selects the mean of the two internal round medians in each original Crater visit, then averages the visits. For MeshLib it averages the two standalone nearest-rank medians. For Trueform it averages the two original native program medians. Both actor orders, source hashes, complete original grids, and the first, p95 and p99 figures are archived. A ten-second compiler-free check at ≤20% system CPU preceded and followed each accepted process. Outside workload CPU was ≤20% throughout each process on average. A 250 ms compiler roster was sampled while each process was active.

Native source `4e659d3d` and shipping revision `3a3c2b65` share crate tree `067fdc92dd354def8ae1e5c18542ba13f1cd2517`. The actual normal release library SHA-256 is `27cad9e7694aca4e1e53f9e4c5b7a5dbe32728f53988ef91394f1642d14586ad`. Verify the data with `python verify.py records.zip`. Full precision is available in `summary.json`.

A separate consumer linked to the cumulative C82 library reproduced the CPU distances and triangle IDs, both GPU output grids, the preparation and map reports, and all three typed limits. The C82 library SHA-256 is `ee559519487af6f9f8cdd146efd0834cb21311d77b452629d042d8508d8fae5d`. The timings above were collected on C75.

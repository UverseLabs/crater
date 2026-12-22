# Owned adjacency on November 20, 2026 UTC (2026-11-19 local)

The complete Medium GPU-to-host call took 0.5091 ms on Crater 8e2df2cc and 0.9194 ms on the previous 84c02ace release, a 1.81× speedup. On the same RTX 4090 workstation, MeshLib built native half-edge topology in 0.9440 ms and Trueform built half edges and packed the source-edge uses into CSR in 16.7046 ms.

| Fixture | Previous Crater GPU→CPU (ms) | Current Crater GPU→CPU (ms) | MeshLib (ms) | Trueform (ms) |
|---|---:|---:|---:|---:|
| Medium | 0.9194 | 0.5091 | 0.9440 | 16.7046 |
| Small, existing host route | 0.0541 | 0.0563 | 0.1157 | 0.8456 |

The original one-copy Medium case has 30,400 triangles. Crater returns 45,600 lexicographically ordered source edges, 45,601 offsets and 91,200 face IDs. The timed call includes GPU execution, readback, decoding and ownership of all three arrays. The final sampled result in each lane matched the CPU reference. The peer adapters captured their native result counts. The 960-triangle Small control uses the existing CPU route within the same public host-return call.

The original W15 reduction pools the individual warm samples across both process orders and takes nearest-rank quantiles. Each Crater lane has 404 observations at each size, and each peer has 202. The two process orders each ran the Crater lanes forward and in reverse. Medium p95 fell from 1.2578 to 0.7645 ms and p99 from 2.4379 to 0.8520 ms. The current host-return median is 1.85× faster than MeshLib’s topology construction on this fixture.

Raw samples, peer counts and native actor identities · Recomputed distributions

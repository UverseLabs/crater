# Small edge-connected components, 2026-11-19

One call processes the 482-vertex, 960-face deformed sphere. These are pooled, nearest-rank warm medians in milliseconds across both process orders. Each Crater mode includes 4,004 observations and each peer includes 2,002. The four CPU load samples before hardware admission ranged from 83.39% to 90.24%. GPU to CPU uses the normal host route at this size. The resident mode stops at the device fence.

| Size | CPU | GPU to CPU | GPU resident | Trueform | MeshLib | Manifold |
|---|---:|---:|---:|---:|---:|---:|
| Small | 0.0067 | 0.0070 | 0.1015 | 0.0503 | 0.0251 | 0.0144 |

The previous and measured Crater sources were `2acd2b59` and `b7b5235f`. Trueform 0.9.17 and MeshLib 3.2.0.29 returned face labels. Manifold 3.5.1 (`0d9abcd7`) decomposed its prepared solid into parts. First calls are recorded separately from warm samples. The `protect0` and `protect1` files retain the samples and complete outputs. Raw runs · Source identities and per-order results

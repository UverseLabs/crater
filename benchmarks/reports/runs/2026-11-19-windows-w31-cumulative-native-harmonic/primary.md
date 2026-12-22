# Small harmonic deformation

## Single-copy solve (2026-11-19)

| Input | CPU ms | GPU to CPU ms | GPU resident ms | MeshLib fresh ms |
|---|---:|---:|---:|---:|
| Small | 0.2779 | 20.09965 | 20.09465 | 0.6366 |

The original 482-vertex input has 88 moved and 88 fixed handles. The CPU value averages two visit medians with 601 warm calls each. MeshLib uses the pooled nearest-rank median of those two 601-call visits. Each GPU value uses the pooled median of two 51-call visits. The host result includes mesh and report readback. The resident clock ends with an owned displacement buffer and a completion fence. MeshLib rebuilds the handle-specific factorization inside the call. Reciprocal measurements

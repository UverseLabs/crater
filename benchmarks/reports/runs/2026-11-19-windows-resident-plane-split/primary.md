# Complete plane split measurements

## Complete plane splits on one mesh (2026-11-19)

| Input | CPU host ms | GPU classification + host ms | GPU full download ms | GPU resident ms | Trueform ms | MeshLib ms | Manifold ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small | 0.1224 | 0.27295 | 0.56655 | 0.3266 | 1.1435 | 0.1611 | 1.4838 |
| Medium | 3.31365 | 0.8206 | 1.17295 | 0.5975 | 3.2087 | 1.2591 | 22.3686 |
| Huge | 63.4997 | 4.48605 | 11.52345 | 3.0552 | 8.8213 | 16.4603 | 194.0094 |
| Giant | 287.08515 | 15.5113 | 51.5997 | 13.01275 | 27.6007 | 75.8551 | 766.3371 |

The GPU resident and full download columns include both indexed meshes, source face IDs and the ordered contour. GPU classification + host includes the existing host completion. Each peer column selects its fastest W15 variant for the same fixture and hold. The source retains all variants and both process orders.

Exact medians, first calls, sample counts and tails · [Device result and native protocol](../../GPU_PLANE_SPLIT_RESIDENT.md)

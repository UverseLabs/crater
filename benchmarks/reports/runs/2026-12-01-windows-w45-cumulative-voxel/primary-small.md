# Native voxel downsampling (2026-12-01)

| Size | Previous CPU ms | CPU ms | GPU to CPU (flat) ms | GPU resident ms | GPU to CPU (structured) ms | MeshLib source IDs ms |
|---|---:|---:|---:|---:|---:|---:|
| Small | 0.008 | 0.005775000000000001 | 0.22842500000000002 | 0.2254 | 0.22747499999999998 | 0.011600000000000001 |

Each Crater call returns centroid coordinates, original source memberships and a source-to-output map. MeshLib returns selected input IDs on the same points and voxel width. Crater values average the four original per-round medians, with both process orders represented. MeshLib uses the nearest-rank median of the 12,000 warmed native calls bracketing those two visits.

GPU inputs are prepared before timing. The flat readback returns positions, membership offsets and source IDs, and the source-to-output map. The resident clock ends at the device fence. A separate download checked those fields and the voxel cell coordinates against CPU. Structured readback returns the complete voxel result. Each Crater lane averages four stock round medians across the two orders.

The integrated native sources are c321b69bf203d8684fee20b3e177f7252594b393 and fcfdfd97e4ee7b43bf281d3a4d6c891766d831d3. Source-study and complete-return checks are identified in voxel-small-measurement.json.

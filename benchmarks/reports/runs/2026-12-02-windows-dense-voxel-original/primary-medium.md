# Native voxel downsampling (2026-12-02)

| Size | Previous CPU ms | CPU ms | GPU to CPU (flat) ms | GPU resident ms | GPU to CPU (structured) ms | MeshLib source IDs ms |
|---|---:|---:|---:|---:|---:|---:|
| Medium | 0.224875 | 0.158375 | 0.522325 | 0.4472 | 0.547825 | 0.2008 |

Crater returns centroid coordinates, ordered source memberships and the source-to-output map. MeshLib returns selected input IDs for the same points and voxel width. The four Crater round medians span both process orders. The MeshLib median uses all 12,000 warmed calls from the bracketing native processes.

GPU inputs are prepared before timing. The flat host result contains positions, membership offsets, source IDs and the source-to-output map. The resident clock ends at the device fence. A separate download checked the full buffers and cell coordinates. The structured host clock includes result materialization.

Measured native sources are fcfdfd97e4ee7b43bf281d3a4d6c891766d831d3 and e337c13d93e5b639e65e5095195bdaae8a0ded13. Complete native returns and allocation traces are recorded in f71288af.

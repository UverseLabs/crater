# Exact duplicate consolidation (2026-12-09 UTC)

| Size ×1 | Previous CPU ms | Selected CPU ms | GPU to CPU (flat) ms | GPU resident ms | Trueform ms | MeshLib ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small | 0.040150000000000005 | 0.0257 | 0.2575 | 0.155925 | 0.0113 | 0.039 |
| Medium | 1.63225 | 1.024025 | 0.33115 | 0.162775 | 0.2127 | 0.7313000000000001 |
| Huge | 34.3534 | 25.495525 | 1.64465 | 0.2437 | 3.9801 | 12.452 |
| Giant | 210.483175 | 179.597575 | 5.196375 | 0.5515 | 24.1901 | 64.65310000000001 |

The flat GPU return includes positions, group offsets, source indices, the source-to-output map and representatives. The resident measurement ends at the device fence. The native CPU call returns the complete structured result. The archive also retains the structured GPU readback and the remap readback.

Each Crater cell averages the four original round medians across two opposite-order visits. Trueform and MeshLib use the nearest-rank median of all warm observations in their four bookending processes per size.

The original native W15 bracket and all five Crater lanes are archived at `ba6e3067d0fbffd9f7961b8d467b2ec65f3ff1cf`. The registered scalar package returned the same complete source map and representative count for every size in Node and Chrome. Source controls cover empty input, signed zeros, incomplete final triples and nonfinite coordinates.
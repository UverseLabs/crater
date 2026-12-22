# Final native prepared smoothing measurement

## Ten uniform Laplacian passes on one prepared mesh (2026-11-19)

| Input | CPU host ms | GPU full host ms | GPU resident ms | Trueform ms | MeshLib ms |
|---|---:|---:|---:|---:|---:|
| Small | 0.0239 | 0.1620 | 0.1602 | 0.0294 | 0.0843 |

The W15 selector takes the lowest CPU and peer warm medians and the highest GPU warm median across the two reciprocal visits. The native product was `91eee6b5`. Original per-round measurements

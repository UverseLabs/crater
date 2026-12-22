# Matched prepared smoothing comparison

## Ten uniform Laplacian passes on one prepared mesh (2026-11-19)

| Input | CPU host ms | GPU full host ms | GPU resident ms | Trueform ms | MeshLib ms |
|---|---:|---:|---:|---:|---:|
| Small | 0.0230 | 0.1612 | 0.1639 | 0.0295 | 0.0832 |
| Huge | 6.5960 | 3.7330 | 0.4388 | 2.5615 | 6.4816 |

The W15 driver smooths each prepared sphere with ten uniform Laplacian passes. Its published selector uses the lowest CPU and peer warm medians and the highest GPU warm median across reversed visits. Host completion includes the entire returned field, and the resident lane stops at the device fence. Both native revisions use the same scoped Cargo profile and original system-allocator benchmark.

Small and Huge W15 observations

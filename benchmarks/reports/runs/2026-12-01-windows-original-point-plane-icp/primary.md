# Original prepared point-to-plane ICP (2026-12-01 UTC)

Milliseconds per ×1 registration at the original 50-iteration cap. Each Crater lane uses 99 samples in each of two lane orders. The two complete process visits receive equal weight. MeshLib runs its own stopping rule. Trueform is the historical native comparison.

| Case | Crater CPU | Crater GPU→CPU | Crater GPU resident | MeshLib | Trueform (historical) |
|---|---:|---:|---:|---:|---:|
| Small ×1 | 2.6637 | 1.9931 | 1.9915 | 0.2869 | 3.3194 |

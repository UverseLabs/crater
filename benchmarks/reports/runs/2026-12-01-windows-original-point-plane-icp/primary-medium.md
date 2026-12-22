# Original prepared point-to-plane ICP (2026-12-02 UTC)

Milliseconds per ×1 registration at the original 50-iteration cap. Each Crater lane uses 99 samples in each of two lane orders. The two complete process visits receive equal weight. MeshLib runs its own stopping rule. Trueform is the historical native comparison.

| Case | Crater CPU | Crater GPU→CPU | Crater GPU resident | MeshLib | Trueform (historical) |
|---|---:|---:|---:|---:|---:|
| Medium ×1 | 9.3970 | 2.1835 | 2.1705 | 1.3918 | 6.9699 |

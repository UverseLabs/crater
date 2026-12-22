# Mesh simplification (2026-12-14)

Each mesh is reduced to half its triangles. CPU and GPU to host use surface fitting. GPU measures a complete resident greedy solve through the completion fence.

| Size | CPU ms | GPU to host ms | GPU resident ms | MeshLib ms | Trueform ms | Manifold ms |
|---|---|---|---|---|---|---|
| Small ×1 | 0.21780000000000002 | 0.2734 | 9.219850000000001 | 0.3952 | 0.5689 | 1.3788 |
| Medium ×1 | 5.10425 | 4.8423 | 72.60685000000001 | 8.51285 | 6.1193 | 27.6597 |
| Huge ×1 | 56.28905 | 50.51625 | 1016.0306 | 161.06375 | 101.7993 | 1040.8953999999999 |
| Giant ×1 | 306.19205 | 266.91735 | 4845.9326 | 1088.3926000000001 | 721.9807000000001 | 7276.4265 |

# Greedy mesh simplification on Windows (2026-12-14)

One mesh per call, half its faces retained. Each value pools warm samples from both orders.

| Case | CPU ms | GPU to host ms | GPU resident ms | Fastest competitor | Competitor ms |
|---|---:|---:|---:|---|---:|
| Simplify Small | 0.41185 | 9.5365 | 9.292300000000001 | MeshLib | 0.3963 |
| Simplify Medium | 21.5805 | 73.66805 | 72.0846 | Trueform | 6.39025 |
| Simplify Huge | 319.6376 | 1049.5985 | 1021.8079 | Trueform | 103.87450000000001 |
| Simplify Giant | 1588.5728000000001 | 5050.740949999999 | 4891.765399999999 | Trueform | 751.68665 |

### Positions and triangles only (the like-for-like row)

| Operation | Size | cpu-only | gpu-cpu (host result from the CPU kernel) | gpu-only | Trueform | MeshLib | Manifold | Fastest competitor | cpu-only lead | gpu-cpu lead | gpu-only lead |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|
| concat | Small x1 | 0.003 | 0.216 | 0.134 | 0.022 | 0.067 | n/a | Trueform 0.022 | 6.75x ahead | 0.10x behind | 0.16x behind |
| concat | Medium x1 | 0.092 | 0.226 | 0.137 | 0.117 | 0.696 | n/a | Trueform 0.117 | 1.27x ahead | 0.52x behind | 0.85x behind |
| concat | Huge x1 | 0.901 | 1.01 | 0.155 | 1.20 | 9.02 | n/a | Trueform 1.20 | 1.33x ahead | 1.18x ahead | 7.72x ahead |
| concat | Giant x1 | 9.47 | 9.37 | 0.466 | 13.3 | 56.9 | n/a | Trueform 13.3 | 1.40x ahead | 1.42x ahead | 28.45x ahead |
| copy | Small x1 | 0.002 | 0.193 | 0.112 | n/a | 0.006 | 0.027 | MeshLib 0.006 | 3.76x ahead | 0.03x behind | 0.06x behind |
| copy | Medium x1 | 0.048 | 0.202 | 0.116 | n/a | 0.058 | 2.91 | MeshLib 0.058 | 1.20x ahead | 0.29x behind | 0.50x behind |
| copy | Huge x1 | 0.413 | 0.426 | 0.118 | n/a | 1.72 | 26.7 | MeshLib 1.72 | 4.17x ahead | 4.04x ahead | 14.53x ahead |
| copy | Giant x1 | 4.71 | 4.85 | 0.253 | n/a | 8.99 | 148 | MeshLib 8.99 | 1.91x ahead | 1.85x ahead | 35.59x ahead |
| subset, compact (like for like) | Small x1 | 0.002 | 0.293 | 0.207 | 0.010 | 0.074 | n/a | Trueform 0.010 | 6.31x ahead | 0.03x behind | 0.05x behind |
| subset, compact (like for like) | Medium x1 | 0.046 | 0.347 | 0.230 | 0.139 | 0.967 | n/a | Trueform 0.139 | 3.00x ahead | 0.40x behind | 0.60x behind |
| subset, compact (like for like) | Huge x1 | 0.523 | 0.650 | 0.444 | 0.497 | 12.7 | n/a | Trueform 0.497 | 0.95x behind | 0.76x behind | 1.12x ahead |
| subset, compact (like for like) | Giant x1 | 4.31 | 5.10 | 1.54 | 5.28 | 139 | n/a | Trueform 5.28 | 1.23x ahead | 1.04x ahead | 3.43x ahead |
| subset, every vertex kept (Crater only) | Small x1 | 0.003 | 0.204 | 0.127 | 0.010 | 0.074 | n/a | Trueform 0.010 | 4.04x ahead | 0.05x behind | 0.08x behind |
| subset, every vertex kept (Crater only) | Medium x1 | 0.075 | 0.231 | 0.146 | 0.139 | 0.967 | n/a | Trueform 0.139 | 1.85x ahead | 0.60x behind | 0.95x behind |
| subset, every vertex kept (Crater only) | Huge x1 | 0.928 | 0.430 | 0.342 | 0.497 | 12.7 | n/a | Trueform 0.497 | 0.54x behind | 1.16x ahead | 1.45x ahead |
| subset, every vertex kept (Crater only) | Giant x1 | 4.90 | 3.25 | 1.37 | 5.28 | 139 | n/a | Trueform 5.28 | 1.08x ahead | 1.62x ahead | 3.85x ahead |

### Every channel (Crater's richer row)

| Operation | Size | cpu-only | gpu-cpu (host result from the CPU kernel) | gpu-only | Trueform | MeshLib | Manifold | Fastest competitor | cpu-only lead | gpu-cpu lead | gpu-only lead |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|
| concat | Small x1 | 0.008 | 0.278 | n/a | 0.022 | 0.067 | n/a | Trueform 0.022 | 2.88x ahead | 0.08x behind | n/a |
| concat | Medium x1 | 0.229 | 0.321 | n/a | 0.117 | 0.696 | n/a | Trueform 0.117 | 0.51x behind | 0.36x behind | n/a |
| concat | Huge x1 | 3.21 | 3.49 | n/a | 1.20 | 9.02 | n/a | Trueform 1.20 | 0.37x behind | 0.34x behind | n/a |
| concat | Giant x1 | 21.3 | 21.4 | n/a | 13.3 | 56.9 | n/a | Trueform 13.3 | 0.62x behind | 0.62x behind | n/a |
| copy | Small x1 | 0.004 | 0.235 | n/a | n/a | 0.006 | 0.027 | MeshLib 0.006 | 1.66x ahead | 0.03x behind | n/a |
| copy | Medium x1 | 0.114 | 0.250 | n/a | n/a | 0.058 | 2.91 | MeshLib 0.058 | 0.51x behind | 0.23x behind | n/a |
| copy | Huge x1 | 1.35 | 1.36 | n/a | n/a | 1.72 | 26.7 | MeshLib 1.72 | 1.27x ahead | 1.27x ahead | n/a |
| copy | Giant x1 | 11.2 | 10.9 | n/a | n/a | 8.99 | 148 | MeshLib 8.99 | 0.80x behind | 0.82x behind | n/a |
| subset, compact (like for like) | Small x1 | 0.003 | 0.341 | n/a | 0.010 | 0.074 | n/a | Trueform 0.010 | 3.74x ahead | 0.03x behind | n/a |
| subset, compact (like for like) | Medium x1 | 0.073 | 0.399 | n/a | 0.139 | 0.967 | n/a | Trueform 0.139 | 1.90x ahead | 0.35x behind | n/a |
| subset, compact (like for like) | Huge x1 | 1.41 | 1.49 | n/a | 0.497 | 12.7 | n/a | Trueform 0.497 | 0.35x behind | 0.33x behind | n/a |
| subset, compact (like for like) | Giant x1 | 11.3 | 12.8 | n/a | 5.28 | 139 | n/a | Trueform 5.28 | 0.47x behind | 0.41x behind | n/a |
| subset, every vertex kept (Crater only) | Small x1 | 0.003 | 0.252 | n/a | 0.010 | 0.074 | n/a | Trueform 0.010 | 3.06x ahead | 0.04x behind | n/a |
| subset, every vertex kept (Crater only) | Medium x1 | 0.090 | 0.302 | n/a | 0.139 | 0.967 | n/a | Trueform 0.139 | 1.54x ahead | 0.46x behind | n/a |
| subset, every vertex kept (Crater only) | Huge x1 | 1.87 | 1.12 | n/a | 0.497 | 12.7 | n/a | Trueform 0.497 | 0.27x behind | 0.44x behind | n/a |
| subset, every vertex kept (Crater only) | Giant x1 | 12.1 | 9.37 | n/a | 5.28 | 139 | n/a | Trueform 5.28 | 0.44x behind | 0.56x behind | n/a |

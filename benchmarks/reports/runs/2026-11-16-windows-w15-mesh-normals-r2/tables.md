### gpu-only, c3f10532 and head

| Operation | Size | c3f10532 gpu-only | head gpu-only | Fastest competitor | competitor / head gpu-only |
|---|---|---:|---:|---|---:|
| Face normals | Giant | 0.237 | 0.238 | Trueform 2.46 | 10.33x |
| Face normals | Huge | 0.127 | 0.136 | Trueform 0.266 | 1.96x |
| Face normals | Medium | 0.091 | 0.085 | Trueform 0.030 | 0.35x |
| Vertex normals, area-weighted | Giant | 2.60 | 0.804 | MeshLib 6.23 | 7.75x |
| Vertex normals, area-weighted | Huge | 0.869 | 0.329 | MeshLib 0.782 | 2.38x |
| Vertex normals, area-weighted | Medium | 0.287 | 0.205 | MeshLib 0.078 | 0.38x |
| Vertex normals, uniform | Giant | 2.60 | 1.07 | Trueform 5.54 | 5.19x |
| Vertex normals, uniform | Huge | 0.892 | 0.402 | Trueform 0.525 | 1.31x |
| Vertex normals, uniform | Medium | 0.294 | 0.235 | Trueform 0.066 | 0.28x |

### Face normals

#### Face normals: medians (ms), head

| Size | cpu-only | cpu-prepared | gpu-cpu | gpu-cpu-download | gpu-only | Trueform | MeshLib | Fastest competitor / best host lane | / gpu-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Medium x1 | 0.027 | 0.028 | 0.239 | 0.365 | 0.085 | 0.030 | 0.079 | 1.10x | 0.3x |
| Huge x1 | 0.276 | 0.285 | 0.458 | 2.78 | 0.136 | 0.266 | 0.986 | 0.96x | 2.0x |
| Giant x1 | 1.72 | 1.86 | 2.27 | 13.1 | 0.238 | 2.46 | 6.89 | 1.43x | 10.3x |

#### Face normals: one-hit, median, p95 (ms)

| Size | Lane | n | One-hit | Median | p95 |
|---|---|---:|---:|---:|---:|
| Medium x1 | c3f10532 cpu-only | 1000 | 0.115 | 0.028 | 0.034 |
| Medium x1 | head cpu-only | 1000 | 0.151 | 0.027 | 0.034 |
| Medium x1 | c3f10532 cpu-prepared | 1000 | 0.029 | 0.028 | 0.035 |
| Medium x1 | head cpu-prepared | 1000 | 0.035 | 0.028 | 0.036 |
| Medium x1 | c3f10532 gpu-cpu | 1000 | 0.361 | 0.218 | 0.354 |
| Medium x1 | head gpu-cpu | 1000 | 0.306 | 0.239 | 0.432 |
| Medium x1 | c3f10532 gpu-only | 1000 | 0.947 | 0.091 | 0.164 |
| Medium x1 | head gpu-only | 1000 | 0.955 | 0.085 | 0.107 |
| Medium x1 | Trueform | 1000 | 1.72 | 0.030 | 0.049 |
| Medium x1 | MeshLib | 1000 | 0.178 | 0.079 | 0.121 |
| Huge x1 | c3f10532 cpu-only | 100 | 1.27 | 0.272 | 0.366 |
| Huge x1 | head cpu-only | 100 | 1.17 | 0.276 | 0.348 |
| Huge x1 | c3f10532 cpu-prepared | 100 | 0.565 | 0.268 | 0.382 |
| Huge x1 | head cpu-prepared | 100 | 0.429 | 0.285 | 0.375 |
| Huge x1 | c3f10532 gpu-cpu | 100 | 1.40 | 0.429 | 0.589 |
| Huge x1 | head gpu-cpu | 100 | 1.06 | 0.458 | 0.606 |
| Huge x1 | c3f10532 gpu-only | 100 | 1.39 | 0.127 | 0.187 |
| Huge x1 | head gpu-only | 100 | 1.17 | 0.136 | 0.167 |
| Huge x1 | Trueform | 500 | 2.47 | 0.266 | 0.395 |
| Huge x1 | MeshLib | 500 | 1.88 | 0.986 | 1.83 |
| Giant x1 | c3f10532 cpu-only | 50 | 4.69 | 1.69 | 1.91 |
| Giant x1 | head cpu-only | 50 | 2.89 | 1.72 | 1.94 |
| Giant x1 | c3f10532 cpu-prepared | 50 | 2.35 | 1.63 | 1.81 |
| Giant x1 | head cpu-prepared | 50 | 2.40 | 1.86 | 2.13 |
| Giant x1 | c3f10532 gpu-cpu | 50 | 3.48 | 2.63 | 3.21 |
| Giant x1 | head gpu-cpu | 50 | 3.09 | 2.27 | 2.59 |
| Giant x1 | c3f10532 gpu-only | 50 | 36.1 | 0.237 | 0.353 |
| Giant x1 | head gpu-only | 50 | 20.0 | 0.238 | 0.254 |
| Giant x1 | Trueform | 100 | 4.81 | 2.46 | 2.66 |
| Giant x1 | MeshLib | 100 | 27.4 | 6.89 | 7.94 |

### Vertex normals, area-weighted

#### Vertex normals, area-weighted: medians (ms), head

| Size | cpu-only | cpu-prepared | gpu-cpu | gpu-cpu-download | gpu-only | MeshLib | Fastest competitor / best host lane | / gpu-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Medium x1 | 0.212 | 0.188 | 0.301 | 0.358 | 0.205 | 0.078 | 0.41x | 0.4x |
| Huge x1 | 1.11 | 1.06 | 1.29 | 1.60 | 0.329 | 0.782 | 0.74x | 2.4x |
| Giant x1 | 5.35 | 4.58 | 5.67 | 7.04 | 0.804 | 6.23 | 1.36x | 7.8x |

#### Vertex normals, area-weighted: one-hit, median, p95 (ms)

| Size | Lane | n | One-hit | Median | p95 |
|---|---|---:|---:|---:|---:|
| Medium x1 | c3f10532 cpu-only | 1000 | 0.391 | 0.203 | 0.305 |
| Medium x1 | head cpu-only | 1000 | 0.335 | 0.212 | 0.324 |
| Medium x1 | c3f10532 cpu-prepared | 1000 | 0.298 | 0.191 | 0.235 |
| Medium x1 | head cpu-prepared | 1000 | 0.308 | 0.188 | 0.230 |
| Medium x1 | c3f10532 gpu-cpu | 1000 | 0.338 | 0.341 | 0.459 |
| Medium x1 | head gpu-cpu | 1000 | 0.539 | 0.301 | 0.405 |
| Medium x1 | c3f10532 gpu-only | 1000 | 1.37 | 0.287 | 0.329 |
| Medium x1 | head gpu-only | 1000 | 1.11 | 0.205 | 0.242 |
| Medium x1 | MeshLib | 1000 | 0.149 | 0.078 | 0.118 |
| Huge x1 | c3f10532 cpu-only | 100 | 1.13 | 0.823 | 1.03 |
| Huge x1 | head cpu-only | 100 | 1.02 | 1.11 | 1.50 |
| Huge x1 | c3f10532 cpu-prepared | 100 | 1.04 | 0.926 | 1.04 |
| Huge x1 | head cpu-prepared | 100 | 1.10 | 1.06 | 1.26 |
| Huge x1 | c3f10532 gpu-cpu | 100 | 1.20 | 1.37 | 1.79 |
| Huge x1 | head gpu-cpu | 100 | 1.49 | 1.29 | 1.68 |
| Huge x1 | c3f10532 gpu-only | 100 | 1.98 | 0.869 | 0.961 |
| Huge x1 | head gpu-only | 100 | 5.20 | 0.329 | 0.347 |
| Huge x1 | MeshLib | 500 | 1.91 | 0.782 | 0.957 |
| Giant x1 | c3f10532 cpu-only | 50 | 7.74 | 5.48 | 6.42 |
| Giant x1 | head cpu-only | 50 | 6.06 | 5.35 | 6.04 |
| Giant x1 | c3f10532 cpu-prepared | 50 | 5.41 | 4.53 | 4.89 |
| Giant x1 | head cpu-prepared | 50 | 5.38 | 4.58 | 4.87 |
| Giant x1 | c3f10532 gpu-cpu | 50 | 5.28 | 5.99 | 10.6 |
| Giant x1 | head gpu-cpu | 50 | 5.14 | 5.67 | 6.97 |
| Giant x1 | c3f10532 gpu-only | 50 | 45.8 | 2.60 | 2.65 |
| Giant x1 | head gpu-only | 50 | 38.8 | 0.804 | 1.11 |
| Giant x1 | MeshLib | 100 | 8.15 | 6.23 | 7.81 |

### Vertex normals, uniform

#### Vertex normals, uniform: medians (ms), head

| Size | cpu-only | cpu-prepared | gpu-cpu | gpu-cpu-download | gpu-only | Trueform | Trueform one-shot | Fastest competitor / best host lane | / gpu-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Medium x1 | 0.311 | 0.200 | 0.308 | 0.398 | 0.235 | 0.066 | 0.457 | 0.33x | 0.3x |
| Huge x1 | 3.10 | 1.09 | 1.47 | 1.70 | 0.402 | 0.525 | 4.61 | 0.48x | 1.3x |
| Giant x1 | 14.6 | 4.94 | 5.54 | 7.22 | 1.07 | 5.54 | 23.2 | 1.12x | 5.2x |

#### Vertex normals, uniform: one-hit, median, p95 (ms)

| Size | Lane | n | One-hit | Median | p95 |
|---|---|---:|---:|---:|---:|
| Medium x1 | c3f10532 cpu-only | 1000 | 0.427 | 0.287 | 0.421 |
| Medium x1 | head cpu-only | 1000 | 0.293 | 0.311 | 0.420 |
| Medium x1 | c3f10532 cpu-prepared | 1000 | 0.410 | 0.198 | 0.231 |
| Medium x1 | head cpu-prepared | 1000 | 0.383 | 0.200 | 0.248 |
| Medium x1 | c3f10532 gpu-cpu | 1000 | 0.619 | 0.365 | 0.640 |
| Medium x1 | head gpu-cpu | 1000 | 0.547 | 0.308 | 0.405 |
| Medium x1 | c3f10532 gpu-only | 1000 | 1.26 | 0.294 | 0.344 |
| Medium x1 | head gpu-only | 1000 | 1.56 | 0.235 | 0.299 |
| Medium x1 | Trueform | 1000 | 0.792 | 0.066 | 0.151 |
| Medium x1 | Trueform one-shot | 1000 | 4.55 | 0.457 | 0.626 |
| Huge x1 | c3f10532 cpu-only | 100 | 7.17 | 3.16 | 3.58 |
| Huge x1 | head cpu-only | 100 | 3.25 | 3.10 | 3.46 |
| Huge x1 | c3f10532 cpu-prepared | 100 | 1.28 | 1.10 | 1.21 |
| Huge x1 | head cpu-prepared | 100 | 1.53 | 1.09 | 1.18 |
| Huge x1 | c3f10532 gpu-cpu | 100 | 1.39 | 1.30 | 1.44 |
| Huge x1 | head gpu-cpu | 100 | 2.27 | 1.47 | 2.09 |
| Huge x1 | c3f10532 gpu-only | 100 | 2.22 | 0.892 | 0.907 |
| Huge x1 | head gpu-only | 100 | 2.18 | 0.402 | 0.432 |
| Huge x1 | Trueform | 500 | 1.85 | 0.525 | 0.750 |
| Huge x1 | Trueform one-shot | 500 | 8.22 | 4.61 | 6.01 |
| Giant x1 | c3f10532 cpu-only | 50 | 14.8 | 14.6 | 15.9 |
| Giant x1 | head cpu-only | 50 | 14.8 | 14.6 | 16.0 |
| Giant x1 | c3f10532 cpu-prepared | 50 | 5.96 | 4.82 | 5.86 |
| Giant x1 | head cpu-prepared | 50 | 5.66 | 4.94 | 5.25 |
| Giant x1 | c3f10532 gpu-cpu | 50 | 5.40 | 5.51 | 5.79 |
| Giant x1 | head gpu-cpu | 50 | 5.24 | 5.54 | 6.14 |
| Giant x1 | c3f10532 gpu-only | 50 | 42.4 | 2.60 | 2.82 |
| Giant x1 | head gpu-only | 50 | 48.3 | 1.07 | 1.16 |
| Giant x1 | Trueform | 100 | 7.62 | 5.54 | 6.98 |
| Giant x1 | Trueform one-shot | 100 | 30.2 | 23.2 | 25.5 |

### Three lanes against the fastest competitor

| Operation | Size | gpu-only | gpu-cpu | cpu | Fastest competitor | competitor / gpu-only | competitor / gpu-cpu | competitor / cpu |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Face normals | Giant | 0.238 | 2.27 | 1.72 | Trueform 2.46 | 10.33x | 1.08x | 1.43x |
| Face normals | Huge | 0.136 | 0.458 | 0.276 | Trueform 0.266 | 1.96x | 0.58x | 0.96x |
| Face normals | Medium | 0.085 | 0.239 | 0.027 | Trueform 0.030 | 0.35x | 0.12x | 1.10x |
| Vertex normals, area-weighted | Giant | 0.804 | 5.67 | 4.58 | MeshLib 6.23 | 7.75x | 1.10x | 1.36x |
| Vertex normals, area-weighted | Huge | 0.329 | 1.29 | 1.06 | MeshLib 0.782 | 2.38x | 0.61x | 0.74x |
| Vertex normals, area-weighted | Medium | 0.205 | 0.301 | 0.188 | MeshLib 0.078 | 0.38x | 0.26x | 0.41x |
| Vertex normals, uniform | Giant | 1.07 | 5.54 | 4.94 | Trueform 5.54 | 5.19x | 1.00x | 1.12x |
| Vertex normals, uniform | Huge | 0.402 | 1.47 | 1.09 | Trueform 0.525 | 1.31x | 0.36x | 0.48x |
| Vertex normals, uniform | Medium | 0.235 | 0.308 | 0.200 | Trueform 0.066 | 0.28x | 0.21x | 0.33x |

# Complete resident plane splitting

Crater constructs the two indexed sides, source-triangle provenance and the ordered binary64 contour on the GPU for un-attributed, uncapped transverse cuts with closed, degree-two contours that fit the prepared workspace. The public `GpuMeshDevice::prepare_split_meshes` and `GpuPreparedSplitMeshes::split_complete` return either a fenced `GpuPlaneSplitOutput::Resident` handle or the complete ordinary host result. Cases with attribute/material channels, caps, vertices in the classification band, open or branched contours, or an exceeded contour capacity take the general path. Its public errors come from the existing splitter.

GPU inputs in preparation are source mesh coordinates, indices and undirected edge incidence. Each call transfers plane/option uniforms, runs the geometry and contour passes and reads 48 bytes of completion metadata. The resident column stops there. Post-clock verification downloads all vertices, indexed faces, source IDs, binary64 contour coordinates and edge IDs, source-labelled contour segments, closed polylines and classification diagnostics. The full emitter downloads these buffers and creates an ordinary `PlaneSplit` within the clock. The established GPU-assisted emitter reads classification and finishes the meshes on the CPU.

## Matched public cases

Each entry uses the original deformed sphere, positive-Z plane at 0.125, default options, and the original vendor adapters. One scan of the immutable source fixture and the original W15 emitted mesh files independently establishes both side digests, source-triangle IDs, and a separate complete contour digest. All device arrays also match the current ordinary Rust result in their emitted order. ×10 retains individual results for ten prepared assets.

The physical device is an NVIDIA GeForce RTX 4090 via Vulkan. Each matched cell runs the five vendor processes followed by Crater's two reversed lane orders and the five vendors in reverse. Preparation is outside every clock. The W15 reduction uses the mean of the two Crater round medians and pooled vendor samples. The sample counts and both process orders are available in the raw archive.

Trueform 0.9.17 `embedded_isocurves` returns one labelled mesh and the isobands calls return two compact sides. MeshLib 3.2.0.29 trims both sides, with optional packing. Manifold 3.5.1 splits and materializes two capped solids. Their individual public contracts and geometry differences are documented in [the original processing comparison](COMPETITOR_COVERAGE_W15_PROCESSING.md). The ratio uses the fastest Trueform or MeshLib public split variant on each case.

| Size and copies | CPU host ms | GPU classification + host finish ms | Full GPU → host ms | Full GPU resident ms | Fastest peer | Peer ms | Peer / resident | CPU / resident |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| Small ×1 | 0.122 | 0.273 | 0.567 | 0.327 | ML trim-raw | 0.161 | 0.49× | 0.37× |
| Small ×10 | 1.346 | 0.958 | 4.319 | 2.136 | ML trim-raw | 1.581 | 0.74× | 0.63× |
| Medium ×1 | 3.314 | 0.821 | 1.173 | 0.598 | ML trim-raw | 1.259 | 2.11× | 5.55× |
| Medium ×10 | 38.461 | 2.467 | 11.546 | 4.619 | ML trim-raw | 13.990 | 3.03× | 8.33× |
| Huge ×1 | 63.500 | 4.486 | 11.523 | 3.055 | TF embedded | 8.821 | 2.89× | 20.78× |
| Huge ×10 | 597.549 | 27.804 | 104.980 | 29.069 | TF embedded | 93.990 | 3.23× | 20.56× |
| Giant ×1 | 287.085 | 15.511 | 51.600 | 13.013 | TF embedded | 27.601 | 2.12× | 22.06× |

## First calls and distributions

Times below are milliseconds per complete batch. For Crater, p95 and p99 use the larger of the two observed round quantiles. Vendor tails are pooled. When the sample count is small the reported nearest-rank p99 coincides with the maximum; both raw sample vectors are retained.

| Case | Public operation | First calls (forward / reverse) | Warm n | p50 | p95 | p99 |
|---|---|---:|---:|---:|---:|---:|
| small-x1 | cpu-only | 0.154 / 0.211 | 302 | 0.122 | 0.148 | 0.221 |
| small-x1 | gpu-cpu | 1.564 / 0.323 | 302 | 0.273 | 0.331 | 0.374 |
| small-x1 | gpu-full-emit | 0.810 / 0.523 | 302 | 0.567 | 0.763 | 1.508 |
| small-x1 | gpu-full | 0.338 / 0.353 | 302 | 0.327 | 0.428 | 0.588 |
| small-x1 | tf-embedded | 2.447 / 1.762 | 202 | 1.143 | 2.212 | 3.784 |
| small-x1 | tf-isobands | 4.505 / 4.316 | 202 | 2.479 | 6.887 | 8.662 |
| small-x1 | ml-trim-raw | 1.003 / 0.214 | 202 | 0.161 | 0.204 | 0.479 |
| small-x1 | ml-trim-pack | 0.774 / 0.572 | 202 | 0.328 | 0.408 | 0.536 |
| small-x1 | mf-split | 3.199 / 2.238 | 202 | 1.484 | 2.213 | 2.675 |
| small-x10 | cpu-only | 0.968 / 1.560 | 62 | 1.346 | 1.640 | 1.747 |
| small-x10 | gpu-cpu | 3.681 / 1.021 | 62 | 0.958 | 1.344 | 3.500 |
| small-x10 | gpu-full-emit | 4.590 / 4.951 | 62 | 4.319 | 5.133 | 6.481 |
| small-x10 | gpu-full | 2.206 / 2.116 | 62 | 2.136 | 3.311 | 3.488 |
| small-x10 | tf-embedded | 21.286 / 17.214 | 110 | 13.056 | 22.918 | 33.213 |
| small-x10 | tf-isobands | 40.838 / 23.628 | 65 | 23.794 | 41.048 | 44.179 |
| small-x10 | ml-trim-raw | 2.083 / 2.073 | 202 | 1.581 | 1.803 | 1.890 |
| small-x10 | ml-trim-pack | 2.913 / 3.933 | 202 | 3.279 | 3.804 | 4.316 |
| small-x10 | mf-split | 19.823 / 30.352 | 97 | 15.780 | 19.456 | 21.003 |
| medium-x1 | cpu-only | 3.940 / 3.441 | 150 | 3.314 | 4.314 | 4.610 |
| medium-x1 | gpu-cpu | 1.965 / 0.863 | 150 | 0.821 | 1.002 | 2.040 |
| medium-x1 | gpu-full-emit | 1.438 / 1.389 | 150 | 1.173 | 1.303 | 2.540 |
| medium-x1 | gpu-full | 0.593 / 0.656 | 150 | 0.598 | 0.714 | 0.794 |
| medium-x1 | tf-embedded | 4.604 / 6.298 | 202 | 3.209 | 6.340 | 10.927 |
| medium-x1 | tf-isobands | 11.078 / 6.340 | 177 | 6.723 | 16.182 | 31.750 |
| medium-x1 | ml-trim-raw | 1.630 / 2.572 | 202 | 1.259 | 5.223 | 8.220 |
| medium-x1 | ml-trim-pack | 3.087 / 4.923 | 202 | 2.294 | 3.937 | 5.036 |
| medium-x1 | mf-split | 28.521 / 24.880 | 70 | 22.369 | 26.235 | 36.216 |
| medium-x10 | cpu-only | 43.667 / 24.282 | 22 | 38.461 | 44.940 | 44.940 |
| medium-x10 | gpu-cpu | 6.497 / 2.524 | 22 | 2.467 | 3.230 | 3.230 |
| medium-x10 | gpu-full-emit | 13.900 / 12.159 | 22 | 11.546 | 13.678 | 13.678 |
| medium-x10 | gpu-full | 5.106 / 4.671 | 22 | 4.619 | 4.765 | 4.765 |
| medium-x10 | tf-embedded | 62.167 / 47.780 | 43 | 37.061 | 58.544 | 73.150 |
| medium-x10 | tf-isobands | 51.685 / 71.946 | 24 | 60.306 | 100.291 | 102.932 |
| medium-x10 | ml-trim-raw | 19.492 / 19.597 | 105 | 13.990 | 24.401 | 26.997 |
| medium-x10 | ml-trim-pack | 28.945 / 22.302 | 68 | 22.955 | 30.277 | 34.186 |
| medium-x10 | mf-split | 195.178 / 199.606 | 10 | 178.722 | 191.182 | 191.182 |
| huge-x1 | cpu-only | 64.461 / 68.378 | 30 | 63.500 | 75.444 | 75.444 |
| huge-x1 | gpu-cpu | 10.670 / 4.774 | 30 | 4.486 | 5.840 | 5.840 |
| huge-x1 | gpu-full-emit | 18.109 / 11.502 | 30 | 11.523 | 31.396 | 31.396 |
| huge-x1 | gpu-full | 3.466 / 3.281 | 30 | 3.055 | 3.368 | 3.368 |
| huge-x1 | tf-embedded | 14.937 / 17.955 | 10 | 8.821 | 18.874 | 18.874 |
| huge-x1 | tf-isobands | 22.204 / 32.234 | 10 | 16.440 | 42.433 | 42.433 |
| huge-x1 | ml-trim-raw | 20.270 / 22.243 | 10 | 16.460 | 20.669 | 20.669 |
| huge-x1 | ml-trim-pack | 28.709 / 41.867 | 10 | 27.918 | 35.674 | 35.674 |
| huge-x1 | mf-split | 179.238 / 218.304 | 10 | 194.009 | 225.371 | 225.371 |
| huge-x10 | cpu-only | 638.570 / 574.925 | 6 | 597.549 | 655.893 | 655.893 |
| huge-x10 | gpu-cpu | 156.098 / 22.163 | 6 | 27.804 | 32.873 | 32.873 |
| huge-x10 | gpu-full-emit | 243.877 / 117.229 | 6 | 104.980 | 108.686 | 108.686 |
| huge-x10 | gpu-full | 29.120 / 29.164 | 6 | 29.069 | 29.080 | 29.080 |
| huge-x10 | tf-embedded | 126.204 / 125.595 | 10 | 93.990 | 175.597 | 175.597 |
| huge-x10 | tf-isobands | 233.806 / 324.133 | 10 | 227.112 | 323.612 | 323.612 |
| huge-x10 | ml-trim-raw | 200.914 / 219.103 | 10 | 177.106 | 222.435 | 222.435 |
| huge-x10 | ml-trim-pack | 248.891 / 309.306 | 10 | 288.186 | 388.074 | 388.074 |
| huge-x10 | mf-split | 1982.436 / 2498.176 | 10 | 2114.113 | 2648.459 | 2648.459 |
| giant-x1 | cpu-only | 294.705 / 301.632 | 10 | 287.085 | 343.227 | 343.227 |
| giant-x1 | gpu-cpu | 52.925 / 14.225 | 10 | 15.511 | 26.382 | 26.382 |
| giant-x1 | gpu-full-emit | 105.196 / 51.583 | 10 | 51.600 | 53.420 | 53.420 |
| giant-x1 | gpu-full | 13.111 / 13.146 | 10 | 13.013 | 13.069 | 13.069 |
| giant-x1 | tf-embedded | 48.669 / 49.377 | 10 | 27.601 | 32.146 | 32.146 |
| giant-x1 | tf-isobands | 74.635 / 83.145 | 10 | 60.217 | 68.576 | 68.576 |
| giant-x1 | ml-trim-raw | 80.607 / 90.359 | 10 | 75.855 | 82.345 | 82.345 |
| giant-x1 | ml-trim-pack | 137.635 / 149.424 | 10 | 110.645 | 123.461 | 123.461 |
| giant-x1 | mf-split | 804.437 / 728.541 | 10 | 766.337 | 861.805 | 861.805 |

## Runtime conditions and replay

The shared FIFO serialized physical-device measurement. Other host workloads continued. Vendor processes used the original adapters with an 800 ms warm measurement target. Absolute sample counts vary by operation and size. The raw process records include the executable digests, both orders, arguments, and observed host load.

| Case | Observed CPU load range | Lowest free physical memory (GiB) | Lowest free commit (GiB) |
|---|---:|---:|---:|
| small-x1 | 75.2–99.5% | 18.75 | 12.94 |
| small-x10 | 77.6–100.0% | 16.99 | 11.11 |
| medium-x1 | 72.0–100.0% | 18.44 | 12.51 |
| medium-x10 | 77.6–100.0% | 16.76 | 10.89 |
| huge-x1 | 85.5–99.9% | 18.85 | 12.26 |
| huge-x10 | 81.7–100.0% | 15.31 | 8.82 |
| giant-x1 | 80.2–99.7% | 17.28 | 10.32 |

Run `python benchmarks/results/2026-11-19-windows-resident-plane-split/verify_receipt.py` to reconstruct every recorded distribution and validate all per-copy side and contour fingerprints. The same folder contains an independent raw-buffer WebGPU check and the four-size native control.


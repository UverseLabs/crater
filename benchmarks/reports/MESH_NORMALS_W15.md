# Mesh normals, wave 15: exact GPU kernels and memory-speed CPU lanes (2026-11-16)

Branch `gpu-w15/normals-curvature`. Follow-up to
[COMPETITOR_COVERAGE_W15_SURFACE.md](COMPETITOR_COVERAGE_W15_SURFACE.md), which
measured mesh normals behind at Giant in `gpu-cpu`: face normals 0.17x
against Trueform, vertex normals 0.64x to 0.97x. This branch makes every lane
of face, area-weighted and uniform vertex normals carry the CPU's bits, and
measures the head against the `cd2aacc7` build and against Trueform 0.9.17 and
MeshLib 3.2.0.29 in the same holds.

Windows 11, RTX 4090 (Vulkan, PCIe Gen1 x16 host link), Ryzen 9 7950X, 16
rayon threads. All times are milliseconds. Raw results:
results/2026-11-16-windows-w15-mesh-normals.

## Summary: Crater's three lanes against the fastest competitor

Medians in ms; ratios are competitor / Crater (above 1.00x: Crater ahead).
`cpu` is the faster of `cpu-only` and `cpu-prepared` (the competitors are
measured with their prepared topology too). `gpu-cpu` is the host-twin lane;
for angle-weighted normals it is the download lane. Crater's GPU lanes are the
slower of their two observations, the competitors the faster of theirs.

| Operation | Size | gpu-only | gpu-cpu | cpu | Fastest competitor | competitor / gpu-only | competitor / gpu-cpu | competitor / cpu |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Face normals | Giant | 0.242 | 3.12 | 1.98 | Trueform 2.55 | 10.51x | 0.82x | 1.29x |
| Face normals | Huge | 0.104 | 0.385 | 0.236 | Trueform 0.212 | 2.03x | 0.55x | 0.90x |
| Face normals | Medium | 0.080 | 0.181 | 0.026 | Trueform 0.027 | 0.34x | 0.15x | 1.02x |
| Face normals | Small | 0.085 | 0.131 | 0.003 | Trueform 0.009 | 0.10x | 0.07x | 3.26x |
| Vertex normals, area-weighted | Giant | 2.44 | 5.17 | 4.52 | MeshLib 5.98 | 2.45x | 1.16x | 1.32x |
| Vertex normals, area-weighted | Huge | 0.831 | 0.907 | 0.749 | MeshLib 0.620 | 0.75x | 0.68x | 0.83x |
| Vertex normals, area-weighted | Medium | 0.280 | 0.319 | 0.171 | MeshLib 0.067 | 0.24x | 0.21x | 0.39x |
| Vertex normals, area-weighted | Small | 0.130 | 0.171 | 0.006 | MeshLib 0.009 | 0.07x | 0.05x | 1.40x |
| Vertex normals, uniform | Giant | 2.59 | 5.38 | 4.97 | Trueform 5.51 | 2.13x | 1.02x | 1.11x |
| Vertex normals, uniform | Huge | 0.863 | 1.03 | 0.786 | Trueform 0.326 | 0.38x | 0.32x | 0.42x |
| Vertex normals, uniform | Medium | 0.272 | 0.325 | 0.162 | Trueform 0.049 | 0.18x | 0.15x | 0.30x |
| Vertex normals, uniform | Small | 0.131 | 0.175 | 0.008 | Trueform 0.018 | 0.14x | 0.11x | 2.26x |
| Vertex normals, angle-weighted | Giant | 0.888 | 7.00 | 14.0 | MeshLib 8.22 | 9.26x | 1.17x | 0.59x |
| Vertex normals, angle-weighted | Huge | 0.323 | 1.50 | 2.35 | MeshLib 1.51 | 4.68x | 1.01x | 0.64x |
| Vertex normals, angle-weighted | Medium | 0.141 | 0.263 | 0.319 | MeshLib 0.131 | 0.93x | 0.50x | 0.41x |
| Vertex normals, angle-weighted | Small | 0.091 | 0.160 | 0.050 | MeshLib 0.015 | 0.17x | 0.10x | 0.31x |

- **Giant: `gpu-only` is ahead for every kind** (face 10.5x against
  Trueform, area 2.45x against MeshLib, uniform 2.13x against Trueform, angle
  9.26x against MeshLib), with the CPU's bits for face, area and uniform.
- **Giant `gpu-cpu`**: area 1.16x, uniform 1.02x (parity), angle 1.17x
  (download lane, not the CPU's bits). Face normals 0.82x: the host twin is the
  CPU kernel, at memory bandwidth (four observations 2.35 to 3.12 ms against
  Trueform's two, 3.75 and 2.55 ms, in the same hold); the table shows
  Crater's slowest and Trueform's fastest, so this cell is level within the
  noise of a busy host (CPU gate 83 %). It is 7.0x faster than the
  `cd2aacc7` download lane (21.7 ms).
- **Giant `cpu`**: face 1.29x, area 1.32x, uniform 1.11x ahead; angle 0.59x
  (bound by the CRT `atan2`, see Known limits).
- **Huge and below**: face `cpu` is 0.90x against Trueform at Huge, level at
  Medium (1.02x) and ahead at Small (3.26x); face `gpu-only` is 2.03x ahead at
  Huge. The exact vertex kernels are slower than the `cd2aacc7` kernels
  (which did not carry the CPU's bits): `gpu-only` area at Huge 0.831 ms
  against 0.288 ms, uniform 0.863 against 0.225, so at Huge `gpu-only` is
  behind MeshLib (area, 0.75x) and Trueform (uniform, 0.38x). Below Huge the
  GPU lanes sit near the submission round trip (0.08 to 0.33 ms). Medium and
  Huge vertex normals on the CPU are behind MeshLib and Trueform's prepared
  form (0.30x to 0.83x).
- **`gpu-only` is faster than `gpu-cpu` in every cell.**

Against the `cd2aacc7` build at Giant (same holds): face `gpu-cpu` 21.7 ->
3.12 ms, area 7.91 -> 5.17, uniform 7.78 -> 5.38; `cpu-only` face 3.35 ->
2.06, area 8.84 -> 4.63, uniform 18.8 -> 13.7 (4.97 prepared). `gpu-only`
face 0.204 -> 0.242, area 0.894 -> 2.44, uniform 0.672 -> 2.59: the price of
the exact kernels.

## What each lane does

Every lane of face, area-weighted and uniform vertex normals returns the bits
of `face_normals` / `vertex_normals` (the screen compares each lane's last
call bit for bit and fails otherwise; the crate tests compare the resident
fields too).

| Lane | What it does | Where the result is |
|---|---|---|
| `cpu-only` | `face_normals` / `vertex_normals` from the raw mesh, a fresh output per call. | Host |
| `cpu-prepared` | Vertex normals: `PreparedVertexNormals::normals` (incidence rows built once, a fresh output per call). Face normals: `face_normals_into` into an output kept between calls. | Host |
| `gpu-only` | One group submission of the exact kernels into each asset's resident buffer; the clock stops at the completion fence. | GPU (resident) |
| `gpu-cpu` | `compute_*_resident_and_host`: the GPU builds the resident field while the CPU kernel writes the host copy from the asset's mirrors, then the completion wait. Nothing but the completion word crosses the bus. | Both, same bits |
| `gpu-cpu-download` | `gpu-only`, then `download` of 12 bytes per element over the bus. The `cd2aacc7` build's `gpu-cpu` lane. | Both, same bits |

Angle-weighted vertex normals keep the `cd2aacc7` kernel (its GPU result is
not bit-identical to the CPU's: `atan2` differs); its `gpu-cpu` lane is
`gpu-cpu-download`.

`gpu-only` stays faster than `gpu-cpu` in every cell: `gpu-cpu` runs the same
GPU submission and in addition waits for the host copy.

## The exact kernels

- **Face normals** follow the CPU contract: a repeated index gives zero;
  otherwise the f32 cross product is normalised as `cross * (1 / sqrt(|n|^2))`
  when `|n|^2` is finite and above `|ab|^2 |ac|^2 * 1e-8`; otherwise the f64
  path with limit `1e-12`. Three passes, one per path, so that each pipeline
  holds one: a guarded hardware f32 pass (opaque intermediates the compiler
  cannot reassociate or fuse; it takes a triangle only when every value stays
  zero or at least 2^-100 and the coordinates are below 2^29, so that no
  intermediate is subnormal and no product rounds to zero, and uses
  integer-arithmetic correctly rounded square root and reciprocal), then a
  software f32 pass (each f32 operation as an exact software binary64
  operation and one narrowing) for the triangles whose guard failed, then the
  software f64 pass for the triangles that fail the CPU's f32 test.
- **Area-weighted and uniform vertex normals** are two passes: a face-term pass
  (the area-weighted f64 cross, or the unit f64 face normal) into an 8-byte-
  per-component term buffer, then a vertex pass that sums each vertex's terms
  in f64 in the CPU's incidence-row order and normalises to f32 exactly as
  `normalized_f32`. When the term buffer would exceed the device's binding
  limit the single-pass kernel (terms computed inside the vertex pass) is used.
- **Software binary64** (`gpu_softf64.wgsl`): division and square root are
  now digit-recurrence loops with an f32 estimate and exact three-word
  corrections (correctly rounded, tested against the CPU on special and random
  cases), which replaced the bit-serial versions.

## Method

Fixtures, competitor runners and the hold protocol are those of the wave 15
coverage document: deformed spheres (Small 482 vertices / 960 triangles,
Medium 15,202 / 30,400, Huge 261,634 / 523,264, Giant 1,325,954 / 2,651,904),
SFP1 copies for the competitors. Each cell is one kind at one size inside one
lock hold: the competitors, the `cd2aacc7` screen, the head screen, then head,
`cd2aacc7` and the competitors in reverse order. Each screen reverses its own
lane order between its two internal rounds. Selection: Crater's GPU lanes
show the observation with the highest median, the CPU lanes and the
competitors the one with the lowest; one-hit is the first call of the first
observation. The exact pipelines are built with the device
(`GpuMeshDevice::prepare_normal_pipelines`, before the clock, as the
competitors' kernels are compiled ahead of time); one-hit includes the first
call's per-asset buffers.

**CPU gate.** The 30-second CPU load before each hold was 83, 76, 58, 47,
25 and 47 % (holds 0 to 5: other agents' builds outside the lock); the hold
proceeded after the gate's tries. The CPU lanes and the competitors, all CPU
libraries, carry that noise, most at Giant (holds 0 to 2). Cells per hold:
`holds.jsonl`.

## Face normals

### Face normals: medians (ms), head

| Size | cpu-only | cpu-prepared | gpu-cpu | gpu-cpu-download | gpu-only | Trueform | MeshLib | Fastest competitor / best host lane | / gpu-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small x1 | 0.003 | 0.003 | 0.131 | 0.155 | 0.085 | 0.009 | 0.009 | 3.26x | 0.1x |
| Medium x1 | 0.027 | 0.026 | 0.181 | 0.311 | 0.080 | 0.027 | 0.070 | 1.02x | 0.3x |
| Huge x1 | 0.248 | 0.236 | 0.385 | 2.71 | 0.104 | 0.212 | 0.876 | 0.90x | 2.0x |
| Giant x1 | 2.06 | 1.98 | 3.12 | 13.6 | 0.242 | 2.55 | 7.84 | 1.29x | 10.5x |

### Face normals: one-hit, median, p95 (ms)

| Size | Lane | n | One-hit | Median | p95 |
|---|---|---:|---:|---:|---:|
| Small x1 | cd2aacc7 cpu-only | 1000 | 0.011 | 0.003 | 0.004 |
| Small x1 | head cpu-only | 1000 | 0.016 | 0.003 | 0.003 |
| Small x1 | head cpu-prepared | 1000 | 0.003 | 0.003 | 0.003 |
| Small x1 | cd2aacc7 gpu-cpu (download) | 1000 | 0.122 | 0.150 | 0.200 |
| Small x1 | head gpu-cpu | 1000 | 0.188 | 0.131 | 0.158 |
| Small x1 | head gpu-cpu-download | 1000 | 0.136 | 0.155 | 0.186 |
| Small x1 | cd2aacc7 gpu-only | 1000 | 0.764 | 0.071 | 0.080 |
| Small x1 | head gpu-only | 1000 | 0.972 | 0.085 | 0.109 |
| Small x1 | Trueform | 1000 | 0.316 | 0.009 | 0.012 |
| Small x1 | MeshLib | 1000 | 0.042 | 0.009 | 0.012 |
| Medium x1 | cd2aacc7 cpu-only | 1000 | 0.112 | 0.027 | 0.032 |
| Medium x1 | head cpu-only | 1000 | 0.122 | 0.027 | 0.028 |
| Medium x1 | head cpu-prepared | 1000 | 0.028 | 0.026 | 0.027 |
| Medium x1 | cd2aacc7 gpu-cpu (download) | 1000 | 0.351 | 0.299 | 0.393 |
| Medium x1 | head gpu-cpu | 1000 | 0.275 | 0.181 | 0.309 |
| Medium x1 | head gpu-cpu-download | 1000 | 0.326 | 0.311 | 0.405 |
| Medium x1 | cd2aacc7 gpu-only | 1000 | 0.915 | 0.080 | 0.107 |
| Medium x1 | head gpu-only | 1000 | 0.780 | 0.080 | 0.087 |
| Medium x1 | Trueform | 1000 | 1.06 | 0.027 | 0.032 |
| Medium x1 | MeshLib | 1000 | 0.117 | 0.070 | 0.107 |
| Huge x1 | cd2aacc7 cpu-only | 100 | 0.995 | 0.904 | 1.20 |
| Huge x1 | head cpu-only | 100 | 0.886 | 0.248 | 0.330 |
| Huge x1 | head cpu-prepared | 100 | 0.494 | 0.236 | 0.286 |
| Huge x1 | cd2aacc7 gpu-cpu (download) | 100 | 3.13 | 3.02 | 3.25 |
| Huge x1 | head gpu-cpu | 100 | 1.33 | 0.385 | 0.493 |
| Huge x1 | head gpu-cpu-download | 100 | 2.62 | 2.71 | 2.93 |
| Huge x1 | cd2aacc7 gpu-only | 100 | 1.08 | 0.081 | 0.106 |
| Huge x1 | head gpu-only | 100 | 1.23 | 0.104 | 0.115 |
| Huge x1 | Trueform | 500 | 2.13 | 0.212 | 0.271 |
| Huge x1 | MeshLib | 500 | 1.34 | 0.876 | 1.30 |
| Giant x1 | cd2aacc7 cpu-only | 50 | 4.36 | 3.35 | 4.57 |
| Giant x1 | head cpu-only | 50 | 17.9 | 2.06 | 2.50 |
| Giant x1 | head cpu-prepared | 50 | 37.0 | 1.98 | 2.39 |
| Giant x1 | cd2aacc7 gpu-cpu (download) | 50 | 16.9 | 21.7 | 46.9 |
| Giant x1 | head gpu-cpu | 50 | 3.83 | 3.12 | 5.27 |
| Giant x1 | head gpu-cpu-download | 50 | 13.1 | 13.6 | 14.8 |
| Giant x1 | cd2aacc7 gpu-only | 50 | 18.2 | 0.204 | 0.223 |
| Giant x1 | head gpu-only | 50 | 21.7 | 0.242 | 0.317 |
| Giant x1 | Trueform | 100 | 7.43 | 2.55 | 8.49 |
| Giant x1 | MeshLib | 100 | 9.86 | 7.84 | 9.62 |

## Vertex normals, area-weighted

### Vertex normals, area-weighted: medians (ms), head

| Size | cpu-only | cpu-prepared | gpu-cpu | gpu-cpu-download | gpu-only | MeshLib | Fastest competitor / best host lane | / gpu-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Small x1 | 0.006 | 0.013 | 0.171 | 0.182 | 0.130 | 0.009 | 1.40x | 0.1x |
| Medium x1 | 0.199 | 0.171 | 0.319 | 0.389 | 0.280 | 0.067 | 0.39x | 0.2x |
| Huge x1 | 0.749 | 0.751 | 0.907 | 2.04 | 0.831 | 0.620 | 0.83x | 0.7x |
| Giant x1 | 4.63 | 4.52 | 5.17 | 8.44 | 2.44 | 5.98 | 1.32x | 2.5x |

### Vertex normals, area-weighted: one-hit, median, p95 (ms)

| Size | Lane | n | One-hit | Median | p95 |
|---|---|---:|---:|---:|---:|
| Small x1 | cd2aacc7 cpu-only | 1000 | 0.009 | 0.006 | 0.007 |
| Small x1 | head cpu-only | 1000 | 0.009 | 0.006 | 0.010 |
| Small x1 | head cpu-prepared | 1000 | 0.022 | 0.013 | 0.019 |
| Small x1 | cd2aacc7 gpu-cpu (download) | 1000 | 0.152 | 0.132 | 0.171 |
| Small x1 | head gpu-cpu | 1000 | 0.262 | 0.171 | 0.201 |
| Small x1 | head gpu-cpu-download | 1000 | 0.178 | 0.182 | 0.217 |
| Small x1 | cd2aacc7 gpu-only | 1000 | 0.863 | 0.083 | 0.106 |
| Small x1 | head gpu-only | 1000 | 0.958 | 0.130 | 0.153 |
| Small x1 | MeshLib | 1000 | 0.021 | 0.009 | 0.012 |
| Medium x1 | cd2aacc7 cpu-only | 1000 | 0.229 | 0.203 | 0.211 |
| Medium x1 | head cpu-only | 1000 | 0.226 | 0.199 | 0.285 |
| Medium x1 | head cpu-prepared | 1000 | 0.257 | 0.171 | 0.209 |
| Medium x1 | cd2aacc7 gpu-cpu (download) | 1000 | 0.255 | 0.231 | 0.274 |
| Medium x1 | head gpu-cpu | 1000 | 0.385 | 0.319 | 0.357 |
| Medium x1 | head gpu-cpu-download | 1000 | 0.409 | 0.389 | 0.455 |
| Medium x1 | cd2aacc7 gpu-only | 1000 | 1.15 | 0.100 | 0.122 |
| Medium x1 | head gpu-only | 1000 | 1.12 | 0.280 | 0.307 |
| Medium x1 | MeshLib | 1000 | 0.150 | 0.067 | 0.105 |
| Huge x1 | cd2aacc7 cpu-only | 100 | 1.76 | 1.70 | 1.83 |
| Huge x1 | head cpu-only | 100 | 0.788 | 0.749 | 0.847 |
| Huge x1 | head cpu-prepared | 100 | 0.750 | 0.751 | 0.846 |
| Huge x1 | cd2aacc7 gpu-cpu (download) | 100 | 1.69 | 1.70 | 2.10 |
| Huge x1 | head gpu-cpu | 100 | 1.05 | 0.907 | 1.02 |
| Huge x1 | head gpu-cpu-download | 100 | 2.00 | 2.04 | 2.13 |
| Huge x1 | cd2aacc7 gpu-only | 100 | 1.30 | 0.288 | 0.340 |
| Huge x1 | head gpu-only | 100 | 1.74 | 0.831 | 0.855 |
| Huge x1 | MeshLib | 500 | 1.47 | 0.620 | 0.764 |
| Giant x1 | cd2aacc7 cpu-only | 50 | 10.8 | 8.84 | 10.7 |
| Giant x1 | head cpu-only | 50 | 5.08 | 4.63 | 5.06 |
| Giant x1 | head cpu-prepared | 50 | 4.24 | 4.52 | 4.83 |
| Giant x1 | cd2aacc7 gpu-cpu (download) | 50 | 7.97 | 7.91 | 8.37 |
| Giant x1 | head gpu-cpu | 50 | 5.23 | 5.17 | 5.77 |
| Giant x1 | head gpu-cpu-download | 50 | 8.52 | 8.44 | 8.97 |
| Giant x1 | cd2aacc7 gpu-only | 50 | 10.4 | 0.894 | 0.933 |
| Giant x1 | head gpu-only | 50 | 28.1 | 2.44 | 3.05 |
| Giant x1 | MeshLib | 100 | 6.03 | 5.98 | 7.30 |

## Vertex normals, uniform

### Vertex normals, uniform: medians (ms), head

| Size | cpu-only | cpu-prepared | gpu-cpu | gpu-cpu-download | gpu-only | Trueform | Trueform one-shot | Fastest competitor / best host lane | / gpu-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small x1 | 0.008 | 0.016 | 0.175 | 0.186 | 0.131 | 0.018 | 0.029 | 2.26x | 0.1x |
| Medium x1 | 0.264 | 0.162 | 0.325 | 0.400 | 0.272 | 0.049 | 0.377 | 0.30x | 0.2x |
| Huge x1 | 2.19 | 0.786 | 1.03 | 2.05 | 0.863 | 0.326 | 4.64 | 0.42x | 0.4x |
| Giant x1 | 13.7 | 4.97 | 5.38 | 8.58 | 2.59 | 5.51 | 22.9 | 1.11x | 2.1x |

### Vertex normals, uniform: one-hit, median, p95 (ms)

| Size | Lane | n | One-hit | Median | p95 |
|---|---|---:|---:|---:|---:|
| Small x1 | cd2aacc7 cpu-only | 1000 | 0.015 | 0.008 | 0.008 |
| Small x1 | head cpu-only | 1000 | 0.011 | 0.008 | 0.008 |
| Small x1 | head cpu-prepared | 1000 | 0.025 | 0.016 | 0.024 |
| Small x1 | cd2aacc7 gpu-cpu (download) | 1000 | 0.205 | 0.133 | 0.177 |
| Small x1 | head gpu-cpu | 1000 | 0.237 | 0.175 | 0.208 |
| Small x1 | head gpu-cpu-download | 1000 | 0.184 | 0.186 | 0.227 |
| Small x1 | cd2aacc7 gpu-only | 1000 | 0.890 | 0.078 | 0.095 |
| Small x1 | head gpu-only | 1000 | 0.974 | 0.131 | 0.147 |
| Small x1 | Trueform | 1000 | 0.548 | 0.018 | 0.022 |
| Small x1 | Trueform one-shot | 1000 | 0.324 | 0.029 | 0.036 |
| Medium x1 | cd2aacc7 cpu-only | 1000 | 0.265 | 0.234 | 0.242 |
| Medium x1 | head cpu-only | 1000 | 0.284 | 0.264 | 0.285 |
| Medium x1 | head cpu-prepared | 1000 | 0.252 | 0.162 | 0.203 |
| Medium x1 | cd2aacc7 gpu-cpu (download) | 1000 | 0.236 | 0.238 | 0.282 |
| Medium x1 | head gpu-cpu | 1000 | 0.348 | 0.325 | 0.361 |
| Medium x1 | head gpu-cpu-download | 1000 | 0.392 | 0.400 | 0.456 |
| Medium x1 | cd2aacc7 gpu-only | 1000 | 0.865 | 0.105 | 0.121 |
| Medium x1 | head gpu-only | 1000 | 0.935 | 0.272 | 0.280 |
| Medium x1 | Trueform | 1000 | 0.289 | 0.049 | 0.059 |
| Medium x1 | Trueform one-shot | 1000 | 1.21 | 0.377 | 0.477 |
| Huge x1 | cd2aacc7 cpu-only | 100 | 3.13 | 3.19 | 3.58 |
| Huge x1 | head cpu-only | 100 | 2.77 | 2.19 | 2.94 |
| Huge x1 | head cpu-prepared | 100 | 0.953 | 0.786 | 0.862 |
| Huge x1 | cd2aacc7 gpu-cpu (download) | 100 | 1.57 | 1.58 | 1.63 |
| Huge x1 | head gpu-cpu | 100 | 1.32 | 1.03 | 1.15 |
| Huge x1 | head gpu-cpu-download | 100 | 2.01 | 2.05 | 2.09 |
| Huge x1 | cd2aacc7 gpu-only | 100 | 1.11 | 0.225 | 0.240 |
| Huge x1 | head gpu-only | 100 | 1.85 | 0.863 | 0.874 |
| Huge x1 | Trueform | 500 | 1.31 | 0.326 | 0.376 |
| Huge x1 | Trueform one-shot | 500 | 6.96 | 4.64 | 5.42 |
| Giant x1 | cd2aacc7 cpu-only | 50 | 19.5 | 18.8 | 21.8 |
| Giant x1 | head cpu-only | 50 | 14.7 | 13.7 | 17.9 |
| Giant x1 | head cpu-prepared | 50 | 4.64 | 4.97 | 6.00 |
| Giant x1 | cd2aacc7 gpu-cpu (download) | 50 | 7.86 | 7.78 | 11.7 |
| Giant x1 | head gpu-cpu | 50 | 5.33 | 5.38 | 6.05 |
| Giant x1 | head gpu-cpu-download | 50 | 9.03 | 8.58 | 9.09 |
| Giant x1 | cd2aacc7 gpu-only | 50 | 10.2 | 0.672 | 0.706 |
| Giant x1 | head gpu-only | 50 | 26.8 | 2.59 | 2.67 |
| Giant x1 | Trueform | 100 | 5.85 | 5.51 | 7.72 |
| Giant x1 | Trueform one-shot | 100 | 28.6 | 22.9 | 24.1 |

## Vertex normals, angle-weighted

### Vertex normals, angle-weighted: medians (ms), head

| Size | cpu-only | cpu-prepared | gpu-cpu | gpu-cpu-download | gpu-only | MeshLib | Manifold | Fastest competitor / best host lane | / gpu-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small x1 | 0.054 | 0.050 | 0.160 | 0.142 | 0.091 | 0.015 | 0.029 | 0.31x | 0.2x |
| Medium x1 | 1.77 | 0.319 | 0.263 | 0.268 | 0.141 | 0.131 | 3.35 | 0.50x | 0.9x |
| Huge x1 | 3.64 | 2.35 | 1.50 | 1.50 | 0.323 | 1.51 | 40.7 | 1.01x | 4.7x |
| Giant x1 | 24.9 | 14.0 | 7.00 | 7.23 | 0.888 | 8.22 | 220 | 1.17x | 9.3x |

### Vertex normals, angle-weighted: one-hit, median, p95 (ms)

| Size | Lane | n | One-hit | Median | p95 |
|---|---|---:|---:|---:|---:|
| Small x1 | cd2aacc7 cpu-only | 1000 | 0.064 | 0.055 | 0.058 |
| Small x1 | head cpu-only | 1000 | 0.063 | 0.054 | 0.075 |
| Small x1 | head cpu-prepared | 1000 | 0.067 | 0.050 | 0.056 |
| Small x1 | cd2aacc7 gpu-cpu (download) | 1000 | 0.257 | 0.142 | 0.179 |
| Small x1 | head gpu-cpu | 1000 | 0.151 | 0.160 | 0.246 |
| Small x1 | head gpu-cpu-download | 1000 | 0.140 | 0.142 | 0.174 |
| Small x1 | cd2aacc7 gpu-only | 1000 | 0.856 | 0.086 | 0.099 |
| Small x1 | head gpu-only | 1000 | 0.806 | 0.091 | 0.142 |
| Small x1 | MeshLib | 1000 | 0.065 | 0.015 | 0.021 |
| Small x1 | Manifold | 1000 | 0.117 | 0.029 | 0.036 |
| Medium x1 | cd2aacc7 cpu-only | 1000 | 1.85 | 1.78 | 1.88 |
| Medium x1 | head cpu-only | 1000 | 2.10 | 1.77 | 1.90 |
| Medium x1 | head cpu-prepared | 1000 | 0.503 | 0.319 | 0.423 |
| Medium x1 | cd2aacc7 gpu-cpu (download) | 1000 | 0.267 | 0.279 | 0.322 |
| Medium x1 | head gpu-cpu | 1000 | 0.255 | 0.263 | 0.306 |
| Medium x1 | head gpu-cpu-download | 1000 | 0.242 | 0.268 | 0.317 |
| Medium x1 | cd2aacc7 gpu-only | 1000 | 1.33 | 0.146 | 0.163 |
| Medium x1 | head gpu-only | 1000 | 1.36 | 0.141 | 0.165 |
| Medium x1 | MeshLib | 1000 | 0.172 | 0.131 | 0.162 |
| Medium x1 | Manifold | 449 | 3.52 | 3.35 | 3.73 |
| Huge x1 | cd2aacc7 cpu-only | 100 | 5.07 | 4.86 | 5.70 |
| Huge x1 | head cpu-only | 100 | 3.92 | 3.64 | 4.25 |
| Huge x1 | head cpu-prepared | 100 | 2.35 | 2.35 | 2.51 |
| Huge x1 | cd2aacc7 gpu-cpu (download) | 100 | 1.71 | 1.72 | 1.78 |
| Huge x1 | head gpu-cpu | 100 | 1.48 | 1.50 | 1.61 |
| Huge x1 | head gpu-cpu-download | 100 | 1.46 | 1.50 | 1.56 |
| Huge x1 | cd2aacc7 gpu-only | 100 | 1.17 | 0.329 | 0.342 |
| Huge x1 | head gpu-only | 100 | 1.23 | 0.323 | 0.332 |
| Huge x1 | MeshLib | 500 | 1.78 | 1.51 | 1.79 |
| Huge x1 | Manifold | 73 | 37.5 | 40.7 | 54.3 |
| Giant x1 | cd2aacc7 cpu-only | 50 | 31.1 | 29.1 | 33.1 |
| Giant x1 | head cpu-only | 50 | 23.1 | 24.9 | 28.0 |
| Giant x1 | head cpu-prepared | 50 | 13.3 | 14.0 | 14.9 |
| Giant x1 | cd2aacc7 gpu-cpu (download) | 50 | 8.11 | 7.84 | 21.4 |
| Giant x1 | head gpu-cpu | 50 | 6.94 | 7.00 | 7.47 |
| Giant x1 | head gpu-cpu-download | 50 | 7.14 | 7.23 | 8.04 |
| Giant x1 | cd2aacc7 gpu-only | 50 | 27.0 | 0.874 | 0.921 |
| Giant x1 | head gpu-only | 50 | 27.7 | 0.888 | 0.921 |
| Giant x1 | MeshLib | 100 | 8.46 | 8.22 | 9.41 |
| Giant x1 | Manifold | 24 | 256 | 220 | 246 |

## Known limits

- **FXC compile time (D3D12).** The kernels are correct on D3D12 hardware
  (test `exact_normals_keep_their_bits_on_dx12_hardware`), but FXC inlines
  every call and unrolls countable loops: the first use compiles for about
  44 s (face normals, three pipelines) and 5 to 7 s per vertex kernel on
  this machine, after a device creation of 18 s that predates this branch.
  Rolled loops with opaque trip counts and one inline site per operation kind
  brought the face kernel from more than 140 s to 44 s. Vulkan is not
  affected (`prepare_normal_pipelines` takes 17 ms here, `normal_pipelines_ms` in the
  raw files).
  **Round 2** ([MESH_NORMALS_W15_R2.md](MESH_NORMALS_W15_R2.md)): the cost
  is the number of inlined software-binary64 call sites, not barriers or
  short-circuit operators; the face kernels' software paths are now
  programs for one interpreter loop with one call site per operation,
  and the face pipelines compile about 9 to 16 times faster (same hold, same bits);
  a first area or uniform vertex-normal call compiles in about 5.4 s
  instead of 8.2 s or 13.2 s.
- **WARP.** On this machine the WARP adapter exits with
  `STATUS_HEAP_CORRUPTION` (0xC0000374) inside WARP at the first
  face-normal dispatch, the same class as the WARP access violation noted in
  `gpu_deformation_dx12`. The exact pipelines build on WARP (about 40 s); the
  vertex kernels run but return zeros, and WARP also fails the plain software
  binary64 unit kernel (`gpu_softf64`, including the `cd2aacc7` version of
  the library) that Vulkan and D3D12 hardware pass. The WARP test is ignored
  with that reason; open issue.
- **Review fix (after the measurements).** The software f32 face-normal path
  missed one CPU fallback: when `|ab|^2` overflows f32 and `|ac|^2`
  underflows to 0 the CPU's limit is `inf * 0 = NaN` and the CPU takes its
  f64 path, while software binary64 gives `inf * 0 = 0`. Triangles mixing
  coordinates near `1e24` and `1e-30` got a `+0` where the CPU has `-0`. The
  pass now falls back on any infinite edge length. The added test sits in
  the software pass only (the hardware pass never sees such coordinates),
  so the timings stand.
- **Angle-weighted vertex normals, CPU lane.** 14.0 ms prepared at Giant
  against MeshLib 8.22 ms: the lane is bound by the CRT `atan2` (8 million calls take
  about 5.4 ms on 16 threads). The angle kernels are not changed here.
- **One-hit `gpu-only`** includes the per-asset term and normal buffers: 21.7
  to 28.1 ms at Giant against 10.2 to 18.2 ms for `cd2aacc7`; later calls
  reuse them.
- **Exact vertex kernels at Medium and Huge.** The two-pass kernels run the
  f64 terms, sums and the normalisation (square root and three divisions) in
  software binary64 for every vertex; at Huge this costs 0.83 to 0.86 ms
  against 0.23 to 0.29 ms for the `cd2aacc7` kernels, which did not carry the
  CPU's bits. **Round 2** ([MESH_NORMALS_W15_R2.md](MESH_NORMALS_W15_R2.md))
  adds the face kernel's approach: a guarded hardware pass that takes a
  vertex only when its result provably has the CPU's bits, with the
  software passes only for the vertices it flags.

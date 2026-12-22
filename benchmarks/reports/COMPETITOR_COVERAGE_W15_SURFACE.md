# Competitor coverage, wave 15: surface features (2026-11-15 and 2026-11-16)

Branch `measure/w15-coverage-surface`, from `origin/dev` `06097e14`. This fills
the competitor columns of five surface features that the site showed without
one: normals, curvature, angle defects, crease edges and smoothing. Each
operation is measured against every one of Trueform, MeshLib and Manifold that
offers it, in the same lock holds as Crater's three lanes, on the same
fixtures.

Windows 11, RTX 4090 (Vulkan, PCIe Gen1 x16 host link), Ryzen 9 7950X. All
times are milliseconds. Raw results:
results/2026-11-15-windows-w15-coverage-surface.

## Summary: Giant x1, GPU -> CPU against the fastest measured competitor

Giant is the deformed sphere with 1,325,954 vertices and 2,651,904 triangles.
The ratio is the fastest competitor's median over Crater's `gpu-cpu` median;
above 1 Crater is ahead.

| Operation | Crater gpu-cpu | Crater gpu-only | Crater cpu-only | Competitors (median ms) | Fastest competitor / gpu-cpu | gpu-cpu at Giant |
|---|---:|---:|---:|---|---:|---|
| Crease edges, 30 degrees (site row `crease`) | 0.458 | 0.452 | 277 | Trueform 3.59, MeshLib 15.4 | 7.85x (Trueform) | ahead |
| Crease edges, 0.25 degrees (dense output) | 13.0 | 0.608 | 413 | Trueform 15.5, MeshLib 17.5 | 1.19x (Trueform) | ahead |
| Angle defects (site row `angledefects`) | 2.99 | 0.624 | 106 | MeshLib 7.54, Manifold 130 | 1.76x (MeshLib, fastest campaign median 5.26) | ahead |
| Curvature, full `MeshCurvature` emit (site row `curvature`) | 88.9 | 3.24 | 1510 | Trueform 90.1, MeshLib 21.0, Manifold 122 | 0.24x (MeshLib) | behind |
| Curvature, mean + Gaussian emit (new `download_mean_gaussian`) | 7.28 | 3.24 | 1510 | Trueform 90.1, MeshLib 21.0, Manifold 122 | 2.37x (MeshLib, fastest campaign median 17.2) | ahead |
| Point normals, PCA k=16 (site row `normals`) | 22.6 | 11.2 | 154 | MeshLib 78.6 | 3.48x (MeshLib) | ahead |
| Face normals | 14.5 | 0.180 | 2.60 | Trueform 2.41, MeshLib 6.85 | 0.17x (Trueform) | behind |
| Vertex normals, area-weighted | 7.82 | 0.862 | 7.87 | MeshLib 5.59 | 0.71x (MeshLib) | behind |
| Vertex normals, uniform | 7.78 | 0.655 | 15.9 | Trueform 4.97 | 0.64x (Trueform) | behind |
| Vertex normals, angle-weighted | 7.81 | 0.855 | 26.5 | MeshLib 7.59, Manifold 201 | 0.97x (MeshLib) | behind |
| Policy smoothing, 10 iterations (site row `smoothing`) | 5.83 | 1.58 | 28.2 | Trueform 19.0, MeshLib 59.9 | 3.26x (Trueform) | ahead |
| Uniform smoothing, 10 passes | 5.63 | 1.51 | 22.0 | Trueform 19.1, MeshLib 59.2 | 3.40x (Trueform) | ahead |
| Uniform smoothing, 50 passes | 10.0 | 5.80 | 103 | Trueform 90.1, MeshLib 299 | 8.97x (Trueform) | ahead |

Reading:

- **Crease edges, point normals, smoothing and angle defects are ahead** at
  Giant in `gpu-cpu`. The dense crease case (0.25 degrees) and angle defects
  have the smallest margins.
- **Two ratios depend on the hold.** The angle-defect and curvature rows were
  measured in holds with a busy host, which slows the CPU competitors more than
  the GPU lanes. MeshLib's fastest medians of the whole campaign are 5.26 ms
  (angle defects) and 17.2 ms (curvature), from the `origin/dev` holds. Against
  those, angle defects are 1.76x ahead instead of 2.52x, and the mean +
  Gaussian emit 2.37x instead of 2.89x. Use the lower figures for claims.
- **Curvature is behind with the full `MeshCurvature` emit** (0.24x of MeshLib)
  and **ahead with the new mean + Gaussian emit** (2.37x MeshLib). The full
  emit returns sixteen values per vertex and rebuilds the CPU's result
  structure; every competitor returns two scalars per vertex. The new emit
  returns the same two scalars, the identical f32 values of the full analysis.
  Which of the two rows the site shows against the competitors is a contract
  decision; both are measured here.
- **Mesh normals (face and vertex) are behind in `gpu-cpu`** at Giant: the 12
  bytes per element that cross the Gen1 link cost more than a CPU library needs
  to compute them. They are far ahead in `gpu-only`. Mesh normals are not one
  of the site's 35 rows; the site's `normals` row is the PCA point normals,
  which are ahead.
- In `gpu-only` every operation is ahead of every competitor at Giant, by 6.48x
  at the least (vertex normals, area-weighted).

## Method

**Fixtures.** The screens' deformed spheres, `primitives::deformed_sphere(1.0,
segments, rings)`: Small 482 vertices / 960 triangles, Medium 15,202 / 30,400,
Huge 261,634 / 523,264, Giant 1,325,954 / 2,651,904. The competitor runners
read the same meshes as SFP1 files (f32 positions, u32 triangles); the files
are byte-identical to `sfp1-export` of this branch's base (SHA-256 in
`build-info.json`). The uniform smoothing screen reads the same meshes as OBJ
written with nine significant digits, which round-trips binary32 exactly.

**Crater.** The existing screens, built from `origin/dev` `06097e14` (release
profile, rustc 1.93.0): `crease-gpu-screen`, `angle-defect-gpu-screen`,
`curvature-gpu-screen`, `normals-gpu-screen` (point normals),
`mesh-normals-gpu-screen`, `smoothing-policy-gpu-screen` and
`gpu-smoothing-screen`. All tables use those binaries unchanged, except the
main angle-defect and curvature tables: they use the two screens rebuilt from
this branch, which carries the two kept changes described under "Kept changes",
with the competitors measured again in the same holds. The tables headed "on
origin/dev" are the same cells with the unchanged binaries.

**Competitors.** Standalone runners, sources in `scripts/` of the results
directory, built outside the repository:

- Trueform 0.9.17 (`2c2c6b09`), C++, MSVC `/O2 /Ob3 /GL`, the flags of
  `benchmarks/adapters/trueform-nonboolean`; TBB limited to 16 threads as in
  the other Trueform adapters.
- MeshLib 3.2.0.29 through the Rust crate `meshlib` 3.2.0-29 (non-commercial
  evaluation licence, benchmark only, no binaries committed); native worker
  threads at the library default.
- Manifold `0d9abcd7` ("3.5.1-reported master"), C++, the flags of
  `benchmarks/adapters/manifold-nonboolean`; TBB limited to 16 threads.

Meshes, point clouds and acceleration structures are built before the clock.
The clock covers the library call that produces the result in host memory and
nothing else: no load, export or tree build. Where a library needs prepared
topology for its fastest path (Trueform's manifold edge link, face membership
and vertex link) it is built before the clock, as Crater's lanes use prepared
assets; the one-shot form is measured as well and listed in the detail tables.
Each call runs the operation once per copy and keeps the result alive until the
clock stops.

**Holds.** Every timing ran under `gpu-bench.lock`. Inside one hold a cell (one
operation at one size) runs two rounds: the competitors and then Crater, then
Crater and the competitors in reverse order. Each Crater screen reverses its
own lane order between its two internal rounds. A 30-second CPU gate was taken
before each hold (up to four tries for 20 % or less, then the hold proceeded;
the values are in the hold table at the end). Other agents' builds and, during
some holds, this branch's own builds (two jobs) ran outside the lock, so the
CPU lanes and the competitors, which are all CPU libraries, carry that noise.

**Warmup and samples.** Crater screens warm each lane for at least 20 calls and
500 ms; fewer where the screens' existing arguments allow it for the slow lanes
of the large sizes (curvature 2 to 5 calls, policy smoothing 5 to 10, uniform
smoothing 5 at Giant, the crease CPU lane 3 calls and 200 ms at Huge and
Giant). Competitors warm for at least 5 calls and 500 ms. One-hit is the first
call after preparation, not a cold process. Sample counts are in the detail
tables (column n).

**Not measured: x10.** Ten copies per call were not run in this wave. About ten
agents shared the lock and a hold of this area came round every 6 to 15
minutes, so the x1 matrix alone took 16 holds. The controller and the runners
take a copy count; x10 needs no new code.

**Selection.** A lane has several observations per cell (two processes, and two
internal rounds for Crater). The tables show, for Crater's GPU lanes, the
observation with the **highest** median; for Crater's `cpu-only` lane and for
every competitor, the observation with the **lowest** median. One-hit is the
first call of the first observation. The last column is the nearest-rank p99
with 500 or more samples and otherwise the maximum, marked "(max)". All
observations are in `results.json`.

**Output agreement.** Crater's CPU results for every operation were written by
`w15-surface-reference` (source in `scripts/`), the competitors' results by
their runners (`W15_DUMP`), and compared by `agree.py`. The screens themselves
check every GPU lane against the same CPU results.

## Crease edges

Crater: `GpuPreparedCreases` (resident list; `GpuHostEmitter` emit into an
owned `Vec<[u32; 2]>`), `extract_crease_edges` on the CPU. The GPU list is
exactly the CPU's list. The site row is the 30 degree case.

Competitors:

- **Trueform `tf::make_sharp_edges`**: vertex-index pairs of the edges whose
  face normals differ by at least the threshold. The main column tags the
  manifold edge link (built before the clock; normals computed inside it);
  `crease-oneshot` builds the link inside the clock.
- **MeshLib `Mesh::findCreaseEdges`**: a bit set over undirected edges, on the
  mesh's own half-edge topology.
- **Manifold**: no crease or sharp-edge query in its public API (a sharp angle
  is only a parameter of `CalculateNormals` and `SmoothOut`).

### Crease edges at 30 degrees

#### Crease edges at 30 degrees: medians (ms)

| Size | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib |
|---|---:|---:|---:|---:|---:|
| Small x1 | 0.049 | 0.116 | 0.113 | 0.160 | 0.015 |
| Medium x1 | 2.92 | 0.192 | 0.183 | 0.140 | 0.095 |
| Huge x1 | 55.2 | 0.171 | 0.150 | 0.505 | 1.66 |
| Giant x1 | 277 | 0.458 | 0.452 | 3.59 | 15.4 |

#### Crease edges at 30 degrees: one-hit, median, p95, p99 (ms)

| Size | Lane | n | One-hit | Median | p95 | p99 | Lane / gpu-cpu (median) |
|---|---|---:|---:|---:|---:|---|---:|
| Small x1 | cpu-only | 1000 | 0.066 | 0.049 | 0.086 | 0.110 | 0.42x |
| Small x1 | gpu-cpu | 1000 | 2.01 | 0.116 | 0.167 | 0.239 |  |
| Small x1 | gpu-only | 1000 | 0.124 | 0.113 | 0.152 | 0.209 | 0.98x |
| Small x1 | Trueform `crease 30` | 1000 | 0.136 | 0.160 | 0.249 | 0.342 | 1.38x |
| Small x1 | Trueform `crease-oneshot 30` | 1000 | 0.527 | 0.183 | 0.325 | 0.487 | 1.58x |
| Small x1 | MeshLib `crease 30` | 1000 | 0.090 | 0.015 | 0.047 | 0.137 | 0.13x |
| Medium x1 | cpu-only | 1000 | 3.15 | 2.92 | 4.06 | 4.30 | 15.19x |
| Medium x1 | gpu-cpu | 1000 | 1.39 | 0.192 | 0.213 | 0.263 |  |
| Medium x1 | gpu-only | 1000 | 0.208 | 0.183 | 0.349 | 1.69 | 0.95x |
| Medium x1 | Trueform `crease 30` | 1000 | 0.307 | 0.140 | 0.210 | 0.300 | 0.73x |
| Medium x1 | Trueform `crease-oneshot 30` | 1000 | 1.49 | 0.704 | 0.849 | 1.00 | 3.66x |
| Medium x1 | MeshLib `crease 30` | 1000 | 0.568 | 0.095 | 0.199 | 1.03 | 0.49x |
| Huge x1 | cpu-only | 20 | 58.4 | 55.2 | 81.3 | 82.6 (max) | 322.95x |
| Huge x1 | gpu-cpu | 500 | 1.39 | 0.171 | 0.184 | 0.192 |  |
| Huge x1 | gpu-only | 500 | 0.150 | 0.150 | 0.176 | 0.251 | 0.88x |
| Huge x1 | Trueform `crease 30` | 500 | 0.867 | 0.505 | 0.600 | 0.745 | 2.96x |
| Huge x1 | Trueform `crease-oneshot 30` | 486 | 6.22 | 6.09 | 7.14 | 8.71 (max) | 35.67x |
| Huge x1 | MeshLib `crease 30` | 500 | 2.93 | 1.66 | 2.33 | 2.91 | 9.72x |
| Giant x1 | cpu-only | 10 | 303 | 277 | 292 | 292 (max) | 604.91x |
| Giant x1 | gpu-cpu | 500 | 5.55 | 0.458 | 0.471 | 0.505 |  |
| Giant x1 | gpu-only | 500 | 0.467 | 0.452 | 0.474 | 0.501 | 0.99x |
| Giant x1 | Trueform `crease 30` | 100 | 4.42 | 3.59 | 3.84 | 3.98 (max) | 7.85x |
| Giant x1 | Trueform `crease-oneshot 30` | 100 | 30.3 | 28.8 | 31.1 | 42.6 (max) | 62.92x |
| Giant x1 | MeshLib `crease 30` | 100 | 17.6 | 15.4 | 19.8 | 21.6 (max) | 33.75x |

Giant: `gpu-cpu` 0.458 ms against Trueform 3.59 ms (7.85x) and MeshLib 15.4 ms
(33.7x): **ahead**. At Small the round trip of a GPU call (about 0.1 ms) is
longer than the competitors' whole computation; Crater's `cpu-only` lane is the
fast lane there.

### Crease edges at 0.25 degrees (dense output)

The deformed spheres have few creases at 30 degrees (none at Giant). At 0.25
degrees the output is dense (2.5 million creases at Giant), which measures the
emit under real output volume.

#### Crease edges at 0.25 degrees: medians (ms)

| Size | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib |
|---|---:|---:|---:|---:|---:|
| Small x1 | 0.048 | 0.126 | 0.117 | 0.125 | 0.013 |
| Medium x1 | 2.77 | 0.341 | 0.170 | 0.254 | 0.095 |
| Huge x1 | 59.7 | 3.62 | 0.197 | 2.57 | 1.98 |
| Giant x1 | 413 | 13.0 | 0.608 | 15.5 | 17.5 |

#### Crease edges at 0.25 degrees: one-hit, median, p95, p99 (ms)

| Size | Lane | n | One-hit | Median | p95 | p99 | Lane / gpu-cpu (median) |
|---|---|---:|---:|---:|---:|---|---:|
| Small x1 | cpu-only | 1000 | 0.060 | 0.048 | 0.079 | 0.079 | 0.38x |
| Small x1 | gpu-cpu | 1000 | 0.899 | 0.126 | 0.151 | 0.223 |  |
| Small x1 | gpu-only | 1000 | 0.110 | 0.117 | 0.151 | 0.206 | 0.92x |
| Small x1 | Trueform `crease 0.25` | 1000 | 0.120 | 0.125 | 0.152 | 0.166 | 0.99x |
| Small x1 | Trueform `crease-oneshot 0.25` | 1000 | 0.455 | 0.159 | 0.180 | 0.198 | 1.26x |
| Small x1 | MeshLib `crease 0.25` | 1000 | 0.046 | 0.013 | 0.026 | 0.042 | 0.11x |
| Medium x1 | cpu-only | 1000 | 3.16 | 2.77 | 4.17 | 4.40 | 8.13x |
| Medium x1 | gpu-cpu | 1000 | 1.88 | 0.341 | 0.370 | 0.413 |  |
| Medium x1 | gpu-only | 1000 | 0.206 | 0.170 | 0.182 | 0.194 | 0.50x |
| Medium x1 | Trueform `crease 0.25` | 1000 | 1.37 | 0.254 | 0.348 | 0.399 | 0.74x |
| Medium x1 | Trueform `crease-oneshot 0.25` | 1000 | 1.69 | 0.790 | 1.08 | 1.23 | 2.32x |
| Medium x1 | MeshLib `crease 0.25` | 1000 | 0.244 | 0.095 | 0.134 | 0.224 | 0.28x |
| Huge x1 | cpu-only | 20 | 60.9 | 59.7 | 71.7 | 100.0 (max) | 16.47x |
| Huge x1 | gpu-cpu | 500 | 4.86 | 3.62 | 4.48 | 62.2 |  |
| Huge x1 | gpu-only | 500 | 0.259 | 0.197 | 0.215 | 0.236 | 0.05x |
| Huge x1 | Trueform `crease 0.25` | 500 | 4.99 | 2.57 | 4.87 | 56.9 | 0.71x |
| Huge x1 | Trueform `crease-oneshot 0.25` | 321 | 11.8 | 8.08 | 11.7 | 127 (max) | 2.23x |
| Huge x1 | MeshLib `crease 0.25` | 500 | 7.64 | 1.98 | 2.88 | 3.49 | 0.55x |
| Giant x1 | cpu-only | 10 | 394 | 413 | 438 | 438 (max) | 31.75x |
| Giant x1 | gpu-cpu | 500 | 27.5 | 13.0 | 14.9 | 16.3 |  |
| Giant x1 | gpu-only | 500 | 0.863 | 0.608 | 0.711 | 0.843 | 0.05x |
| Giant x1 | Trueform `crease 0.25` | 100 | 21.7 | 15.5 | 19.3 | 44.1 (max) | 1.19x |
| Giant x1 | Trueform `crease-oneshot 0.25` | 100 | 50.3 | 38.6 | 49.2 | 58.8 (max) | 2.96x |
| Giant x1 | MeshLib `crease 0.25` | 100 | 21.1 | 17.5 | 21.4 | 23.9 (max) | 1.35x |

Giant: `gpu-cpu` 13.0 ms against Trueform 15.5 ms (1.19x) and MeshLib 17.5 ms
(1.35x): ahead by a small margin. The dense list is 20 MB over the Gen1 link;
`gpu-only` takes 0.608 ms.

### Contract differences

- Threshold: Crater returns edges whose angle **strictly exceeds** the
  threshold, decided in f64 with an exact fallback. Trueform compares f32
  normal dot products with `<=` (angle at least the threshold). MeshLib
  compares f32 dihedral angles.
- Output: Crater and Trueform return vertex-index pairs; MeshLib returns a bit
  set over its undirected edge ids (converted to pairs after the clock for the
  comparison).
- Boundary and non-manifold edges are excluded by all three; the fixtures are
  closed manifolds.
- Crater's `cpu-only` lane starts from the raw mesh (it builds the edge
  incidence in every call); Trueform's `crease-oneshot` is the like-for-like
  CPU comparison for that lane.

### Output agreement

Edge sets as canonical vertex pairs, Crater's CPU list against each library:

| Size | Crater, 30 deg | Differing edges vs Trueform, 30 deg | Differing edges vs MeshLib, 30 deg | Crater, 0.25 deg | Trueform only, 0.25 deg | Crater only (vs Trueform), 0.25 deg | MeshLib only, 0.25 deg | Crater only (vs MeshLib), 0.25 deg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | 350 | 0 | 0 | 1,428 | 0 | 0 | 0 | 0 |
| Medium | 0 | 0 | 0 | 43,236 | 5 | 2 | 5 | 5 |
| Huge | 0 | 0 | 0 | 632,230 | 210 | 102 | 259 | 120 |
| Giant | 0 | 0 | 0 | 2,519,163 | 1,859 | 775 | 2,146 | 978 |

At 30 degrees the three lists are identical at every size (no edge is in one
list and not in another; the fixtures have creases at that angle only at
Small). At 0.25 degrees a few edges whose angle is within f32 rounding of the
threshold are classified differently by the f32 libraries; Crater's list is the
exact one.

## Angle defects

Crater: `GpuPreparedAngleDefects` (f32 per vertex, compensated sums) and
`PreparedInteriorAngleDefects::sample` (f64) on the CPU: 2 pi minus the sum of
the incident corner angles of every vertex.

Competitors:

- **MeshLib `Mesh::discreteGaussianCurvatures`**: the same quantity, f32 per
  vertex, for all vertices in one parallel call.
- **Manifold `Manifold::CalculateCurvature(gaussian, -1)`**: the nearest
  operation. It returns the angle defect multiplied by `degree / (2 * sum of
  incident triangle areas)` (an area-normalised Gaussian curvature) as a vertex
  property of a new Manifold. The call copies the mesh into that new object;
  there is no in-place or values-only form.
- **Trueform**: no angle-defect or Gaussian-curvature-by-defect operation (its
  curvature is a quadric fit, see Curvature).

#### Angle defects: medians (ms)

| Size | cpu-only | gpu-cpu | gpu-only | MeshLib | Manifold |
|---|---:|---:|---:|---:|---:|
| Small x1 | 0.025 | 0.089 | 0.079 | 0.013 | 0.091 |
| Medium x1 | 0.857 | 0.148 | 0.115 | 0.111 | 2.16 |
| Huge x1 | 21.4 | 0.676 | 0.231 | 1.28 | 26.6 |
| Giant x1 | 106 | 2.99 | 0.624 | 7.54 | 130 |

#### Angle defects: one-hit, median, p95, p99 (ms)

| Size | Lane | n | One-hit | Median | p95 | p99 | Lane / gpu-cpu (median) |
|---|---|---:|---:|---:|---:|---|---:|
| Small x1 | cpu-only | 1000 | 0.031 | 0.025 | 0.025 | 0.029 | 0.28x |
| Small x1 | gpu-cpu | 1000 | 0.730 | 0.089 | 0.102 | 0.147 |  |
| Small x1 | gpu-only | 1000 | 0.085 | 0.079 | 0.101 | 0.120 | 0.90x |
| Small x1 | MeshLib `angle-defects` | 1000 | 0.063 | 0.013 | 0.016 | 0.022 | 0.14x |
| Small x1 | Manifold `gaussian` | 1000 | 0.209 | 0.091 | 0.100 | 0.127 | 1.03x |
| Medium x1 | cpu-only | 1000 | 0.863 | 0.857 | 1.27 | 1.38 | 5.80x |
| Medium x1 | gpu-cpu | 1000 | 0.940 | 0.148 | 0.162 | 0.181 |  |
| Medium x1 | gpu-only | 1000 | 0.104 | 0.115 | 0.129 | 0.160 | 0.78x |
| Medium x1 | MeshLib `angle-defects` | 1000 | 0.437 | 0.111 | 0.158 | 0.205 | 0.75x |
| Medium x1 | Manifold `gaussian` | 721 | 2.23 | 2.16 | 2.77 | 3.07 | 14.63x |
| Huge x1 | cpu-only | 500 | 13.9 | 21.4 | 23.4 | 23.5 | 31.59x |
| Huge x1 | gpu-cpu | 500 | 7.33 | 0.676 | 0.708 | 0.768 |  |
| Huge x1 | gpu-only | 500 | 0.243 | 0.231 | 0.243 | 0.264 | 0.34x |
| Huge x1 | MeshLib `angle-defects` | 500 | 1.21 | 1.28 | 1.63 | 2.28 | 1.89x |
| Huge x1 | Manifold `gaussian` | 114 | 18.9 | 26.6 | 29.5 | 33.3 (max) | 39.34x |
| Giant x1 | cpu-only | 100 | 71.3 | 106 | 113 | 114 (max) | 35.40x |
| Giant x1 | gpu-cpu | 100 | 46.3 | 2.99 | 3.40 | 3.42 (max) |  |
| Giant x1 | gpu-only | 100 | 0.721 | 0.624 | 0.643 | 0.655 (max) | 0.21x |
| Giant x1 | MeshLib `angle-defects` | 100 | 7.96 | 7.54 | 9.42 | 11.3 (max) | 2.52x |
| Giant x1 | Manifold `gaussian` | 39 | 113 | 130 | 147 | 154 (max) | 43.47x |

Giant: `gpu-cpu` 2.99 ms against MeshLib 7.54 ms (2.52x in this busy hold; 1.76x against MeshLib's fastest campaign median) and Manifold 130 ms
(43.5x): **ahead**. The host was busy in this hold (Crater's own `cpu-only`
lane took 106 ms against 71.6 ms in the `origin/dev` hold); see the lower
MeshLib value below. `gpu-only` is 0.624 ms (12.1x MeshLib). From Small to
Medium MeshLib's CPU pass is faster than any GPU round trip; at Small it is
also faster than Crater's `cpu-only` lane.

The same cells with the `origin/dev` screen, before the kept download change (a
different hold; at Giant MeshLib took 5.26 ms there, which is 1.43x the
`origin/dev` `gpu-cpu` lane and 1.76x this branch's):

#### Angle defects on origin/dev: medians (ms)

| Size | cpu-only | gpu-cpu | gpu-only | MeshLib | Manifold |
|---|---:|---:|---:|---:|---:|
| Small x1 | 0.026 | 0.080 | 0.077 | 0.013 | 0.091 |
| Medium x1 | 1.17 | 0.154 | 0.116 | 0.135 | 3.29 |
| Huge x1 | 21.5 | 0.823 | 0.225 | 1.28 | 25.0 |
| Giant x1 | 71.6 | 3.67 | 0.608 | 5.26 | 111 |

#### Angle defects on origin/dev: one-hit, median, p95, p99 (ms)

| Size | Lane | n | One-hit | Median | p95 | p99 | Lane / gpu-cpu (median) |
|---|---|---:|---:|---:|---:|---|---:|
| Small x1 | cpu-only | 1000 | 0.031 | 0.026 | 0.044 | 0.048 | 0.32x |
| Small x1 | gpu-cpu | 1000 | 0.914 | 0.080 | 0.096 | 0.128 |  |
| Small x1 | gpu-only | 1000 | 0.087 | 0.077 | 0.093 | 0.110 | 0.96x |
| Small x1 | MeshLib `angle-defects` | 1000 | 0.070 | 0.013 | 0.017 | 0.028 | 0.16x |
| Small x1 | Manifold `gaussian` | 1000 | 0.308 | 0.091 | 0.140 | 0.150 | 1.14x |
| Medium x1 | cpu-only | 1000 | 1.08 | 1.17 | 2.34 | 4.28 | 7.63x |
| Medium x1 | gpu-cpu | 1000 | 1.17 | 0.154 | 0.269 | 0.575 |  |
| Medium x1 | gpu-only | 1000 | 0.119 | 0.116 | 0.159 | 0.610 | 0.75x |
| Medium x1 | MeshLib `angle-defects` | 1000 | 0.260 | 0.135 | 0.528 | 1.53 | 0.88x |
| Medium x1 | Manifold `gaussian` | 372 | 2.13 | 3.29 | 8.67 | 21.2 (max) | 21.42x |
| Huge x1 | cpu-only | 500 | 13.9 | 21.5 | 23.3 | 23.5 | 26.14x |
| Huge x1 | gpu-cpu | 500 | 7.51 | 0.823 | 0.878 | 0.893 |  |
| Huge x1 | gpu-only | 500 | 0.234 | 0.225 | 0.239 | 0.259 | 0.27x |
| Huge x1 | MeshLib `angle-defects` | 500 | 1.27 | 1.28 | 1.44 | 1.74 | 1.55x |
| Huge x1 | Manifold `gaussian` | 116 | 19.6 | 25.0 | 33.2 | 37.4 (max) | 30.43x |
| Giant x1 | cpu-only | 100 | 72.4 | 71.6 | 79.4 | 81.9 (max) | 19.51x |
| Giant x1 | gpu-cpu | 100 | 7.34 | 3.67 | 3.83 | 3.88 (max) |  |
| Giant x1 | gpu-only | 100 | 0.621 | 0.608 | 0.631 | 0.680 (max) | 0.17x |
| Giant x1 | MeshLib `angle-defects` | 100 | 5.44 | 5.26 | 6.13 | 6.74 (max) | 1.43x |
| Giant x1 | Manifold `gaussian` | 46 | 75.7 | 111 | 122 | 132 (max) | 30.23x |

### Contract differences

- Precision: Crater CPU f64, Crater GPU f32 with compensated sums; MeshLib f32;
  Manifold f64 inside, exported as f32 properties.
- Normalisation: Crater and MeshLib return the plain defect; Manifold divides
  by an area measure.
- Output: Crater `Vec<f32>` (GPU) or `Vec<f64>` (CPU); MeshLib an owned
  `VertScalars`; Manifold a new mesh object holding the property channel.

### Output agreement

| Size | MeshLib max abs diff | MeshLib sum | Crater sum | Manifold, normalisation removed: max abs diff | Manifold vertices matched |
|---|---:|---:|---:|---:|---:|
| Small | 9.64e-07 | 12.566457 | 12.566371 | 2.37e-08 | 482 |
| Medium | 1.03e-06 | 12.569022 | 12.566371 | 1.74e-09 | 15,202 |
| Huge | 2.09e-06 | 12.611859 | 12.566371 | 1.18e-10 | 261,634 |
| Giant | 5.12e-06 | 12.798145 | 12.566371 | 2.34e-11 | 1,325,954 |

Gauss-Bonnet requires the defects of a sphere to sum to 4 pi (12.566371).
The "Crater sum" column is the CPU f64 reference, which sums to that at every
size. The timed `gpu-cpu` lane returns f32 values that sum to 12.590 at Giant
(drift 0.023, against MeshLib's 0.232); its worst per-vertex difference from
the CPU is 2.0e-6. MeshLib's f32 values agree with Crater's
f64 values to a few 1e-6 per vertex, which on the fine meshes is no longer
small against the defects themselves: its sum drifts to 12.612 at Huge and
12.798 at Giant. Crater's GPU lane keeps f32 output but sums compensated, and
is checked by the screen to 1e-6 + 5e-8 per corner of the f64 values. Manifold
computes in f64; with its normalisation removed its values match Crater's to
the f32 export precision.

## Curvature

Crater: `analyze_curvature` / `GpuPreparedCurvature`: per vertex the
angle-weighted normal, mixed-Voronoi dual area, angle sum, cotangent
mean-curvature normal, mean and signed mean curvature, Gaussian curvature (or
boundary defect density), principal estimates, curvedness, shape index, feature
class and validity, returned as the CPU's `MeshCurvature`. Two emits:

- `gpu-cpu`: `download`, the full `MeshCurvature` (64 bytes per vertex over the
  bus, then the host structure with provenance and summary).
- `gpu-cpu-scalars`: `download_mean_gaussian`, new in this branch: signed mean
  and Gaussian curvature only, 8 bytes per vertex, the identical f32 values
  (see "Kept changes").

Competitors, each returning two scalars per vertex:

- **Trueform `tf::make_principal_curvatures`** (k0, k1; 2-ring neighbourhood,
  the default): a quadric fitted by least squares to the k-ring of every
  vertex; mean and Gaussian curvature follow as (k0 + k1) / 2 and k0 k1. Face
  membership and vertex link are tagged (built before the clock); vertex
  normals are computed inside the clock.
- **MeshLib `Mesh::discreteMeanCurvatures` + `discreteGaussianCurvatures`**: a
  discrete mean curvature per vertex and the angle defect (not divided by an
  area), f32.
- **Manifold `Manifold::CalculateCurvature(gaussian, mean)`**: dihedral-angle
  mean curvature and angle-defect Gaussian curvature, both normalised by
  `degree / (2 * sum of incident triangle areas)`, as vertex properties of a
  new Manifold (the call copies the mesh).

#### Curvature: medians (ms)

| Size | cpu-only | gpu-cpu | gpu-cpu-scalars | gpu-only | Trueform | MeshLib | Manifold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small x1 | 0.233 | 0.443 | 0.168 | 0.157 | 0.087 | 0.036 | 0.094 |
| Medium x1 | 14.3 | 2.37 | 0.495 | 0.431 | 1.17 | 0.356 | 1.93 |
| Huge x1 | 223 | 19.1 | 2.14 | 1.32 | 15.9 | 3.79 | 29.6 |
| Giant x1 | 1510 | 88.9 | 7.28 | 3.24 | 90.1 | 21.0 | 122 |

#### Curvature: one-hit, median, p95, p99 (ms)

| Size | Lane | n | One-hit | Median | p95 | p99 | Lane / gpu-cpu (median) |
|---|---|---:|---:|---:|---:|---|---:|
| Small x1 | cpu-only | 1000 | 0.342 | 0.233 | 0.402 | 0.425 | 0.53x |
| Small x1 | gpu-cpu | 1000 | 1.57 | 0.443 | 0.653 | 0.796 |  |
| Small x1 | gpu-cpu-scalars | 1000 | 0.844 | 0.168 | 0.187 | 0.204 | 0.38x |
| Small x1 | gpu-only | 1000 | 0.270 | 0.157 | 0.170 | 0.199 | 0.35x |
| Small x1 | Trueform `curvature 2` | 1000 | 0.533 | 0.087 | 0.105 | 0.129 | 0.20x |
| Small x1 | MeshLib `curvature` | 1000 | 0.169 | 0.036 | 0.046 | 0.055 | 0.08x |
| Small x1 | Manifold `curvature` | 1000 | 0.248 | 0.094 | 0.106 | 0.138 | 0.21x |
| Medium x1 | cpu-only | 100 | 17.5 | 14.3 | 16.5 | 18.1 (max) | 6.03x |
| Medium x1 | gpu-cpu | 500 | 2.60 | 2.37 | 3.43 | 4.56 |  |
| Medium x1 | gpu-cpu-scalars | 500 | 1.30 | 0.495 | 0.515 | 0.542 | 0.21x |
| Medium x1 | gpu-only | 500 | 0.524 | 0.431 | 0.448 | 0.477 | 0.18x |
| Medium x1 | Trueform `curvature 2` | 1000 | 1.83 | 1.17 | 1.28 | 1.35 | 0.49x |
| Medium x1 | MeshLib `curvature` | 1000 | 0.677 | 0.356 | 0.489 | 0.721 | 0.15x |
| Medium x1 | Manifold `curvature` | 838 | 2.12 | 1.93 | 2.49 | 2.83 | 0.81x |
| Huge x1 | cpu-only | 5 | 278 | 223 | 225 | 225 (max) | 11.66x |
| Huge x1 | gpu-cpu | 100 | 22.8 | 19.1 | 21.5 | 22.9 (max) |  |
| Huge x1 | gpu-cpu-scalars | 100 | 6.37 | 2.14 | 3.75 | 3.85 (max) | 0.11x |
| Huge x1 | gpu-only | 100 | 1.64 | 1.32 | 1.33 | 1.34 (max) | 0.07x |
| Huge x1 | Trueform `curvature 2` | 190 | 19.4 | 15.9 | 17.7 | 21.5 (max) | 0.83x |
| Huge x1 | MeshLib `curvature` | 500 | 5.47 | 3.79 | 4.25 | 4.63 | 0.20x |
| Huge x1 | Manifold `curvature` | 102 | 36.9 | 29.6 | 33.4 | 35.6 (max) | 1.55x |
| Giant x1 | cpu-only | 3 | 1735 | 1510 | 1619 | 1619 (max) | 16.99x |
| Giant x1 | gpu-cpu | 50 | 109 | 88.9 | 94.5 | 98.7 (max) |  |
| Giant x1 | gpu-cpu-scalars | 50 | 25.4 | 7.28 | 7.68 | 7.97 (max) | 0.08x |
| Giant x1 | gpu-only | 50 | 3.41 | 3.24 | 3.30 | 3.32 (max) | 0.04x |
| Giant x1 | Trueform `curvature 2` | 57 | 85.0 | 90.1 | 99.7 | 103 (max) | 1.01x |
| Giant x1 | MeshLib `curvature` | 100 | 20.7 | 21.0 | 24.4 | 25.1 (max) | 0.24x |
| Giant x1 | Manifold `curvature` | 42 | 177 | 122 | 133 | 138 (max) | 1.37x |

Giant, full emit: `gpu-cpu` 88.9 ms against MeshLib 21.0 ms (0.24x), Trueform
90.1 ms (1.01x) and Manifold 122 ms (1.37x): **behind MeshLib**.

Giant, mean + Gaussian emit: `gpu-cpu-scalars` 7.28 ms: 2.89x MeshLib in this busy hold (2.37x against its fastest campaign median), 12.4x
Trueform, 16.8x Manifold: **ahead**. `gpu-only` is 3.24 ms (6.49x MeshLib).

The host was busier in this hold than in the `origin/dev` hold below, where
MeshLib took 17.2 ms at Giant. Against that lower MeshLib value the mean +
Gaussian emit is 2.37x ahead, and the full emit 0.19x.

The same cells with the `origin/dev` screen (three lanes, no scalar emit):

#### Curvature on origin/dev: medians (ms)

| Size | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib | Manifold |
|---|---:|---:|---:|---:|---:|---:|
| Small x1 | 0.225 | 0.403 | 0.143 | 0.076 | 0.033 | 0.090 |
| Medium x1 | 16.8 | 3.58 | 0.429 | 1.19 | 0.382 | 2.97 |
| Huge x1 | 227 | 18.2 | 1.32 | 16.7 | 4.19 | 27.4 |
| Giant x1 | 1184 | 84.2 | 3.23 | 76.7 | 17.2 | 111 |

#### Curvature on origin/dev: one-hit, median, p95, p99 (ms)

| Size | Lane | n | One-hit | Median | p95 | p99 | Lane / gpu-cpu (median) |
|---|---|---:|---:|---:|---:|---|---:|
| Small x1 | cpu-only | 1000 | 0.314 | 0.225 | 0.378 | 0.466 | 0.56x |
| Small x1 | gpu-cpu | 1000 | 1.38 | 0.403 | 0.682 | 1.09 |  |
| Small x1 | gpu-only | 1000 | 0.172 | 0.143 | 0.158 | 0.180 | 0.35x |
| Small x1 | Trueform `curvature 2` | 1000 | 0.874 | 0.076 | 0.108 | 0.139 | 0.19x |
| Small x1 | MeshLib `curvature` | 1000 | 0.159 | 0.033 | 0.048 | 0.060 | 0.08x |
| Small x1 | Manifold `curvature` | 1000 | 0.193 | 0.090 | 0.133 | 0.146 | 0.22x |
| Medium x1 | cpu-only | 100 | 18.4 | 16.8 | 20.7 | 22.6 (max) | 4.68x |
| Medium x1 | gpu-cpu | 500 | 4.11 | 3.58 | 8.27 | 10.7 |  |
| Medium x1 | gpu-only | 500 | 3.69 | 0.429 | 0.570 | 1.45 | 0.12x |
| Medium x1 | Trueform `curvature 2` | 1000 | 4.59 | 1.19 | 1.43 | 1.64 | 0.33x |
| Medium x1 | MeshLib `curvature` | 1000 | 1.07 | 0.382 | 1.24 | 2.20 | 0.11x |
| Medium x1 | Manifold `curvature` | 459 | 3.36 | 2.97 | 5.38 | 9.00 (max) | 0.83x |
| Huge x1 | cpu-only | 5 | 224 | 227 | 232 | 232 (max) | 12.44x |
| Huge x1 | gpu-cpu | 100 | 17.0 | 18.2 | 19.9 | 20.3 (max) |  |
| Huge x1 | gpu-only | 100 | 5.31 | 1.32 | 1.33 | 1.35 (max) | 0.07x |
| Huge x1 | Trueform `curvature 2` | 182 | 16.9 | 16.7 | 18.6 | 23.0 (max) | 0.92x |
| Huge x1 | MeshLib `curvature` | 500 | 4.32 | 4.19 | 5.08 | 5.71 | 0.23x |
| Huge x1 | Manifold `curvature` | 108 | 20.6 | 27.4 | 34.0 | 39.8 (max) | 1.50x |
| Giant x1 | cpu-only | 3 | 1517 | 1184 | 1231 | 1231 (max) | 14.07x |
| Giant x1 | gpu-cpu | 50 | 101 | 84.2 | 99.1 | 108 (max) |  |
| Giant x1 | gpu-only | 50 | 18.1 | 3.23 | 3.28 | 3.30 (max) | 0.04x |
| Giant x1 | Trueform `curvature 2` | 66 | 84.0 | 76.7 | 86.9 | 92.0 (max) | 0.91x |
| Giant x1 | MeshLib `curvature` | 100 | 20.4 | 17.2 | 19.4 | 20.3 (max) | 0.20x |
| Giant x1 | Manifold `curvature` | 47 | 78.8 | 111 | 122 | 129 (max) | 1.31x |

### Contract differences

- Amount of output: Crater's full emit is the whole analysis (sixteen GPU
  values per vertex, about 250 bytes per vertex in the host structure); the
  competitors and the new scalar emit return two scalars.
- Estimator: Crater and MeshLib are discrete (angle defect; cotangent or
  dihedral mean curvature); Manifold is discrete with its own area
  normalisation and returns the sum of the principal curvatures (2 H) as
  "mean"; Trueform fits a quadric to a 2-ring, a smoother estimate of a
  different quantity.
- Area: Crater divides the defect by the mixed-Voronoi dual area; MeshLib does
  not divide; Manifold divides by its own measure.
- Precision: Crater CPU f64, GPU f32 with double-f32 sums; Trueform and MeshLib
  f32; Manifold f64 inside, f32 export.
- Definedness: Crater reports boundary, non-manifold and degenerate vertices as
  undefined (`None`, NaN in the scalar emit); the competitors return a number
  for every vertex.

### Output agreement

| Size | MeshLib mean vs Crater: Pearson | median ratio | MeshLib defect vs Crater defect: max abs diff | Manifold mean vs Crater: Pearson | median ratio | Manifold defect (normalisation removed): max abs diff | Trueform (k0+k1)/2 vs Crater: Pearson | Trueform k0 k1 vs Crater Gaussian: Pearson |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | 0.99953 | 1.017 | 9.64e-07 | 0.99173 | 2.028 | 2.37e-08 | 0.944 | 0.7472 |
| Medium | 0.99999 | 1.001 | 1.03e-06 | 0.99635 | 2.002 | 1.74e-09 | 0.9394 | 0.8955 |
| Huge | 0.99999 | 1 | 2.09e-06 | 0.99696 | 2 | 1.18e-10 | 0.9124 | 0.9806 |
| Giant | 0.99998 | 1 | 5.12e-06 | 0.99628 | 2 | 2.34e-11 | 0.3446 | 0.6595 |

MeshLib's mean curvature follows Crater's signed mean curvature (median ratio
1.00 from Medium up); its Gaussian value is Crater's angle defect to f32
precision. Manifold's "mean" is twice Crater's (the sum of the principal
curvatures) and its Gaussian value is Crater's defect after removing the
normalisation. Trueform's quadric fit is a different estimator: its median
agrees with Crater's (ratio near 1), the per-vertex values correlate up to
Huge, and at Giant the f32 fit over the small 2-ring of the fine mesh is noisy
(Pearson 0.34 for the mean).

## Normals

### Point normals (the site's `normals` row)

Crater: `PointCloud::estimate_normals` / `GpuPreparedNormalEstimation`: a PCA
plane through the 16 nearest other samples of every point of the fixture's
vertex cloud, canonical orientation; prepared spatial index.

Competitors:

- **MeshLib `findNClosestPointsPerPoint(16)` + `makeUnorientedNormals`**: the
  16 nearest other points of every point, then the best-plane normal. The
  cloud's AABB tree is built before the clock.
- **Trueform**: no normal estimation for point clouds (`compute_point_normals`
  averages the face normals of a mesh; its covariance helpers serve OBB fitting
  and alignment).
- **Manifold**: no point-cloud operations.

#### Point normals: medians (ms)

| Size | cpu-only | gpu-cpu | gpu-only | MeshLib |
|---|---:|---:|---:|---:|
| Small x1 | 0.069 | 0.154 | 0.144 | 0.123 |
| Medium x1 | 1.87 | 0.435 | 0.322 | 1.22 |
| Huge x1 | 33.9 | 4.59 | 2.23 | 18.7 |
| Giant x1 | 154 | 22.6 | 11.2 | 78.6 |

#### Point normals: one-hit, median, p95, p99 (ms)

| Size | Lane | n | One-hit | Median | p95 | p99 | Lane / gpu-cpu (median) |
|---|---|---:|---:|---:|---:|---|---:|
| Small x1 | cpu-only | 1000 | 0.177 | 0.069 | 0.158 | 0.225 | 0.45x |
| Small x1 | gpu-cpu | 1000 | 0.167 | 0.154 | 0.179 | 0.296 |  |
| Small x1 | gpu-only | 1000 | 0.952 | 0.144 | 0.170 | 0.353 | 0.93x |
| Small x1 | MeshLib `point-normals 16` | 1000 | 0.463 | 0.123 | 0.227 | 0.524 | 0.79x |
| Medium x1 | cpu-only | 500 | 1.90 | 1.87 | 2.06 | 2.16 | 4.29x |
| Medium x1 | gpu-cpu | 500 | 0.417 | 0.435 | 0.451 | 0.486 |  |
| Medium x1 | gpu-only | 500 | 0.912 | 0.322 | 0.350 | 0.359 | 0.74x |
| Medium x1 | MeshLib `point-normals 16` | 1000 | 1.24 | 1.22 | 1.50 | 2.14 | 2.80x |
| Huge x1 | cpu-only | 100 | 33.2 | 33.9 | 35.6 | 36.9 (max) | 7.39x |
| Huge x1 | gpu-cpu | 100 | 4.37 | 4.59 | 4.83 | 4.90 (max) |  |
| Huge x1 | gpu-only | 100 | 17.7 | 2.23 | 2.30 | 2.32 (max) | 0.49x |
| Huge x1 | MeshLib `point-normals 16` | 160 | 19.7 | 18.7 | 22.1 | 27.2 (max) | 4.07x |
| Giant x1 | cpu-only | 30 | 164 | 154 | 166 | 171 (max) | 6.84x |
| Giant x1 | gpu-cpu | 30 | 21.7 | 22.6 | 24.0 | 24.5 (max) |  |
| Giant x1 | gpu-only | 30 | 102 | 11.2 | 11.2 | 11.4 (max) | 0.50x |
| Giant x1 | MeshLib `point-normals 16` | 64 | 87.6 | 78.6 | 89.9 | 96.4 (max) | 3.48x |

Giant: `gpu-cpu` 22.6 ms against MeshLib 78.6 ms (3.48x): **ahead**; `gpu-only`
11.2 ms (7.02x).

Contract differences: Crater returns the normal, the three eigenvalues, the RMS
plane distance and a quality class per sample (16 bytes per sample from the
GPU), oriented canonically; MeshLib returns unoriented f32 normals. Neighbour
ties at the k-th distance may be resolved differently.

Output agreement (sign ignored, MeshLib's normals being unoriented):

| Size | Points compared | Max angle, degrees | Normals more than 1 degree apart |
|---|---:|---:|---:|
| Small | 482 | 2.09e-06 | 0 |
| Medium | 15,202 | 0.977 | 0 |
| Huge | 261,634 | 3.09e-05 | 0 |
| Giant | 1,325,954 | 0.2 | 0 |

### Mesh normals (face and vertex)

Crater: `face_normals` / `vertex_normals(mesh, weighting)` on the CPU (from the
raw mesh), `GpuMeshAsset::compute_*_normals_resident` on the GPU, with
`download` (12 bytes per element) for `gpu-cpu`. Mesh normals are not one of
the site's 35 rows; they are measured because the task named vertex and face
normals.

Competitors by weighting:

| Crater | Trueform | MeshLib | Manifold |
|---|---|---|---|
| Face normals | `tf::compute_normals` | `computePerFaceNormals` | none (face normals are internal) |
| Vertex, area-weighted | none | `computePerVertNormals` | none |
| Vertex, uniform | `tf::compute_point_normals` (face membership tagged; one-shot form in the detail table) | none | none |
| Vertex, angle-weighted | none | `computePerVertPseudoNormals` | `CalculateNormals(0, 180)` (copies the mesh into a new Manifold) |

#### Face normals: medians (ms)

| Size | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib |
|---|---:|---:|---:|---:|---:|
| Small x1 | 0.003 | 0.157 | 0.077 | 0.010 | 0.009 |
| Medium x1 | 0.027 | 0.275 | 0.082 | 0.027 | 0.081 |
| Huge x1 | 0.723 | 3.08 | 0.088 | 0.205 | 0.674 |
| Giant x1 | 2.60 | 14.5 | 0.180 | 2.41 | 6.85 |

#### Face normals: one-hit, median, p95, p99 (ms)

| Size | Lane | n | One-hit | Median | p95 | p99 | Lane / gpu-cpu (median) |
|---|---|---:|---:|---:|---:|---|---:|
| Small x1 | cpu-only | 1000 | 0.015 | 0.003 | 0.003 | 0.003 | 0.02x |
| Small x1 | gpu-cpu | 1000 | 0.240 | 0.157 | 0.254 | 0.391 |  |
| Small x1 | gpu-only | 1000 | 1.16 | 0.077 | 0.100 | 0.156 | 0.49x |
| Small x1 | Trueform `face-normals` | 1000 | 0.291 | 0.010 | 0.019 | 0.042 | 0.06x |
| Small x1 | MeshLib `face-normals` | 1000 | 0.031 | 0.009 | 0.013 | 0.020 | 0.06x |
| Medium x1 | cpu-only | 1000 | 0.101 | 0.027 | 0.031 | 0.034 | 0.10x |
| Medium x1 | gpu-cpu | 1000 | 0.349 | 0.275 | 0.337 | 0.372 |  |
| Medium x1 | gpu-only | 1000 | 0.774 | 0.082 | 0.094 | 0.137 | 0.30x |
| Medium x1 | Trueform `face-normals` | 1000 | 0.509 | 0.027 | 0.032 | 0.041 | 0.10x |
| Medium x1 | MeshLib `face-normals` | 1000 | 0.138 | 0.081 | 0.122 | 0.156 | 0.30x |
| Huge x1 | cpu-only | 500 | 0.952 | 0.723 | 0.887 | 1.01 | 0.23x |
| Huge x1 | gpu-cpu | 500 | 3.10 | 3.08 | 3.29 | 3.40 |  |
| Huge x1 | gpu-only | 500 | 1.02 | 0.088 | 0.100 | 0.127 | 0.03x |
| Huge x1 | Trueform `face-normals` | 500 | 1.80 | 0.205 | 0.251 | 0.336 | 0.07x |
| Huge x1 | MeshLib `face-normals` | 500 | 1.45 | 0.674 | 0.893 | 1.35 | 0.22x |
| Giant x1 | cpu-only | 100 | 2.96 | 2.60 | 3.01 | 3.12 (max) | 0.18x |
| Giant x1 | gpu-cpu | 100 | 14.4 | 14.5 | 16.6 | 28.2 (max) |  |
| Giant x1 | gpu-only | 100 | 13.9 | 0.180 | 0.186 | 0.193 (max) | 0.01x |
| Giant x1 | Trueform `face-normals` | 100 | 4.25 | 2.41 | 2.61 | 2.92 (max) | 0.17x |
| Giant x1 | MeshLib `face-normals` | 100 | 7.62 | 6.85 | 8.67 | 9.17 (max) | 0.47x |

#### Vertex normals, area-weighted: medians (ms)

| Size | cpu-only | gpu-cpu | gpu-only | MeshLib |
|---|---:|---:|---:|---:|
| Small x1 | 0.006 | 0.145 | 0.082 | 0.010 |
| Medium x1 | 0.203 | 0.258 | 0.115 | 0.071 |
| Huge x1 | 1.65 | 1.73 | 0.275 | 0.703 |
| Giant x1 | 7.87 | 7.82 | 0.862 | 5.59 |

#### Vertex normals, area-weighted: one-hit, median, p95, p99 (ms)

| Size | Lane | n | One-hit | Median | p95 | p99 | Lane / gpu-cpu (median) |
|---|---|---:|---:|---:|---:|---|---:|
| Small x1 | cpu-only | 1000 | 0.014 | 0.006 | 0.010 | 0.011 | 0.04x |
| Small x1 | gpu-cpu | 1000 | 0.138 | 0.145 | 0.208 | 0.271 |  |
| Small x1 | gpu-only | 1000 | 0.829 | 0.082 | 0.099 | 0.141 | 0.56x |
| Small x1 | MeshLib `vert-normals` | 1000 | 0.021 | 0.010 | 0.015 | 0.019 | 0.07x |
| Medium x1 | cpu-only | 1000 | 0.367 | 0.203 | 0.338 | 0.400 | 0.79x |
| Medium x1 | gpu-cpu | 1000 | 0.322 | 0.258 | 0.380 | 0.490 |  |
| Medium x1 | gpu-only | 1000 | 0.861 | 0.115 | 0.142 | 0.199 | 0.45x |
| Medium x1 | MeshLib `vert-normals` | 1000 | 0.177 | 0.071 | 0.103 | 0.122 | 0.28x |
| Huge x1 | cpu-only | 500 | 1.91 | 1.65 | 1.86 | 1.96 | 0.95x |
| Huge x1 | gpu-cpu | 500 | 1.77 | 1.73 | 4.20 | 4.30 |  |
| Huge x1 | gpu-only | 500 | 1.11 | 0.275 | 0.290 | 0.336 | 0.16x |
| Huge x1 | MeshLib `vert-normals` | 500 | 1.43 | 0.703 | 0.894 | 1.13 | 0.41x |
| Giant x1 | cpu-only | 100 | 8.12 | 7.87 | 9.39 | 9.91 (max) | 1.01x |
| Giant x1 | gpu-cpu | 100 | 7.74 | 7.82 | 7.99 | 8.17 (max) |  |
| Giant x1 | gpu-only | 100 | 6.42 | 0.862 | 0.878 | 0.895 (max) | 0.11x |
| Giant x1 | MeshLib `vert-normals` | 100 | 6.65 | 5.59 | 6.59 | 8.17 (max) | 0.71x |

#### Vertex normals, uniform: medians (ms)

| Size | cpu-only | gpu-cpu | gpu-only | Trueform |
|---|---:|---:|---:|---:|
| Small x1 | 0.007 | 0.141 | 0.078 | 0.018 |
| Medium x1 | 0.241 | 0.227 | 0.120 | 0.050 |
| Huge x1 | 3.96 | 2.03 | 0.250 | 0.422 |
| Giant x1 | 15.9 | 7.78 | 0.655 | 4.97 |

#### Vertex normals, uniform: one-hit, median, p95, p99 (ms)

| Size | Lane | n | One-hit | Median | p95 | p99 | Lane / gpu-cpu (median) |
|---|---|---:|---:|---:|---:|---|---:|
| Small x1 | cpu-only | 1000 | 0.012 | 0.007 | 0.008 | 0.010 | 0.05x |
| Small x1 | gpu-cpu | 1000 | 0.143 | 0.141 | 0.198 | 0.226 |  |
| Small x1 | gpu-only | 1000 | 0.797 | 0.078 | 0.097 | 0.117 | 0.55x |
| Small x1 | Trueform `vert-normals` | 1000 | 0.406 | 0.018 | 0.021 | 0.024 | 0.13x |
| Small x1 | Trueform `vert-normals-oneshot` | 1000 | 0.687 | 0.027 | 0.032 | 0.035 | 0.19x |
| Medium x1 | cpu-only | 1000 | 0.302 | 0.241 | 0.319 | 0.333 | 1.06x |
| Medium x1 | gpu-cpu | 1000 | 0.237 | 0.227 | 0.257 | 0.312 |  |
| Medium x1 | gpu-only | 1000 | 0.775 | 0.120 | 0.135 | 0.169 | 0.53x |
| Medium x1 | Trueform `vert-normals` | 1000 | 0.249 | 0.050 | 0.058 | 0.069 | 0.22x |
| Medium x1 | Trueform `vert-normals-oneshot` | 1000 | 0.818 | 0.309 | 0.369 | 0.480 | 1.36x |
| Huge x1 | cpu-only | 500 | 5.32 | 3.96 | 5.06 | 28.4 | 1.95x |
| Huge x1 | gpu-cpu | 500 | 1.85 | 2.03 | 10.2 | 29.4 |  |
| Huge x1 | gpu-only | 500 | 15.1 | 0.250 | 0.286 | 0.322 | 0.12x |
| Huge x1 | Trueform `vert-normals` | 500 | 10.1 | 0.422 | 0.631 | 1.12 | 0.21x |
| Huge x1 | Trueform `vert-normals-oneshot` | 500 | 7.93 | 4.52 | 6.14 | 8.13 | 2.22x |
| Giant x1 | cpu-only | 100 | 19.5 | 15.9 | 17.6 | 18.2 (max) | 2.04x |
| Giant x1 | gpu-cpu | 100 | 8.09 | 7.78 | 8.24 | 8.49 (max) |  |
| Giant x1 | gpu-only | 100 | 21.4 | 0.655 | 0.678 | 0.731 (max) | 0.08x |
| Giant x1 | Trueform `vert-normals` | 100 | 5.98 | 4.97 | 6.18 | 9.24 (max) | 0.64x |
| Giant x1 | Trueform `vert-normals-oneshot` | 100 | 29.8 | 23.7 | 24.9 | 26.9 (max) | 3.04x |

#### Vertex normals, angle-weighted: medians (ms)

| Size | cpu-only | gpu-cpu | gpu-only | MeshLib | Manifold |
|---|---:|---:|---:|---:|---:|
| Small x1 | 0.056 | 0.139 | 0.083 | 0.014 | 0.029 |
| Medium x1 | 1.82 | 0.267 | 0.157 | 0.141 | 3.23 |
| Huge x1 | 6.97 | 2.03 | 0.389 | 1.55 | 51.8 |
| Giant x1 | 26.5 | 7.81 | 0.855 | 7.59 | 201 |

#### Vertex normals, angle-weighted: one-hit, median, p95, p99 (ms)

| Size | Lane | n | One-hit | Median | p95 | p99 | Lane / gpu-cpu (median) |
|---|---|---:|---:|---:|---:|---|---:|
| Small x1 | cpu-only | 1000 | 0.061 | 0.056 | 0.058 | 0.060 | 0.40x |
| Small x1 | gpu-cpu | 1000 | 0.152 | 0.139 | 0.180 | 0.246 |  |
| Small x1 | gpu-only | 1000 | 0.799 | 0.083 | 0.095 | 0.133 | 0.60x |
| Small x1 | MeshLib `vert-pseudonormals` | 1000 | 0.067 | 0.014 | 0.016 | 0.026 | 0.10x |
| Small x1 | Manifold `vert-normals` | 1000 | 0.141 | 0.029 | 0.036 | 0.057 | 0.21x |
| Medium x1 | cpu-only | 1000 | 1.94 | 1.82 | 1.93 | 2.19 | 6.81x |
| Medium x1 | gpu-cpu | 1000 | 0.283 | 0.267 | 0.288 | 0.356 |  |
| Medium x1 | gpu-only | 1000 | 0.832 | 0.157 | 0.174 | 0.212 | 0.59x |
| Medium x1 | MeshLib `vert-pseudonormals` | 1000 | 0.246 | 0.141 | 0.175 | 0.218 | 0.53x |
| Medium x1 | Manifold `vert-normals` | 460 | 3.42 | 3.23 | 3.79 | 4.34 (max) | 12.13x |
| Huge x1 | cpu-only | 500 | 7.45 | 6.97 | 8.83 | 51.8 | 3.44x |
| Huge x1 | gpu-cpu | 500 | 1.85 | 2.03 | 2.26 | 2.40 |  |
| Huge x1 | gpu-only | 500 | 7.05 | 0.389 | 0.725 | 2.38 | 0.19x |
| Huge x1 | MeshLib `vert-pseudonormals` | 500 | 2.06 | 1.55 | 1.76 | 2.00 | 0.76x |
| Huge x1 | Manifold `vert-normals` | 58 | 38.9 | 51.8 | 68.6 | 128 (max) | 25.56x |
| Giant x1 | cpu-only | 100 | 27.0 | 26.5 | 29.3 | 29.6 (max) | 3.39x |
| Giant x1 | gpu-cpu | 100 | 7.73 | 7.81 | 8.29 | 8.45 (max) |  |
| Giant x1 | gpu-only | 100 | 55.6 | 0.855 | 0.880 | 0.922 (max) | 0.11x |
| Giant x1 | MeshLib `vert-pseudonormals` | 100 | 7.90 | 7.59 | 8.84 | 9.83 (max) | 0.97x |
| Giant x1 | Manifold `vert-normals` | 26 | 215 | 201 | 216 | 217 (max) | 25.75x |

Giant, `gpu-cpu` against the fastest competitor: face 0.17x (Trueform),
area-weighted 0.71x (MeshLib), uniform 0.64x (Trueform), angle-weighted 0.97x
(MeshLib): **behind** in `gpu-cpu`. `gpu-only`: 13.4x, 6.48x, 7.60x and 8.88x:
ahead. The `gpu-cpu` lane moves 31.8 MB (faces) or 15.9 MB (vertices) across
the Gen1 link, at least 9.6 and 4.8 ms at 3.3 GB/s, while Trueform computes the
face normals in 2.41 ms on the CPU: for normals wanted in host memory the CPU
is the right place on this link, and Crater's `cpu-only` lane is the lane to
compare (2.60 ms for faces against Trueform's 2.41 ms; for vertex normals
Crater's one-shot CPU functions are behind MeshLib's and Trueform's
prepared-topology calls).

Contract differences: all f32. Trueform's vertex normal is the normalised sum
of unit face normals (Crater `Uniform`); MeshLib's `computePerVertNormals` is
area-weighted and its pseudonormals angle-weighted; Manifold's are
angle-weighted, computed in f64 and stored as properties of a new mesh.
Trueform's and MeshLib's vertex calls use adjacency prepared before the clock
(MeshLib's mesh always carries it); Crater's CPU functions start from the raw
triangle list, Crater's GPU lanes from a prepared asset.

Output agreement (largest angle between the two normals of any element,
degrees):

| Size | Face: Trueform | Face: MeshLib | Area: MeshLib | Uniform: Trueform | Angle: MeshLib | Angle: Manifold |
|---|---:|---:|---:|---:|---:|---:|
| Small | 3.1e-06 | 1.2e-06 | 5.8e-06 | 7.2e-06 | 6.5e-06 | 1.2e-06 |
| Medium | 3.4e-06 | 1.2e-06 | 1.1e-05 | 1.8e-05 | 9.8e-06 | 2.4e-06 |
| Huge | 3.4e-06 | 1.2e-06 | 3.7e-05 | 6.1e-05 | 1.4e-05 | 2.7e-06 |
| Giant | 3.5e-06 | 1.2e-06 | 9.8e-05 | 0.00019 | 1.9e-05 | 2.7e-06 |

Every library agrees with the matching Crater weighting to f32 rounding.

## Smoothing

Crater: `PreparedMeshSmoothing::smooth_positions` and
`GpuPreparedMeshSmoothing` (policy screen: Laplacian 0.5, uniform weights,
features fixed, 10 iterations) and `GpuPreparedUniformSmoothing` (uniform
screen, all vertices free). On the closed fixtures no vertex is a feature, so
both give the same positions bit for bit (checked below).

Competitors:

- **Trueform `tf::laplacian_smoothed(points | vertex link, iterations, 0.5)`**:
  returns a new point buffer; the vertex link is built before the clock.
- **MeshLib `relax`** (`MeshRelaxParams`: iterations, force 0.5): in place on
  the mesh. The clock covers `relax` only; the source positions are restored
  before every call, outside the clock.
- **Manifold**: no Laplacian or Taubin smoothing of vertex positions
  (`SmoothOut` and `SmoothByNormals` build tangents for curved refinement; they
  do not move the vertices of the mesh).

### Policy smoothing, 10 iterations (the site's `smoothing` row)

#### Policy smoothing, 10 iterations: medians (ms)

| Size | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib |
|---|---:|---:|---:|---:|---:|
| Small x1 | 0.035 | 0.144 | 0.147 | 0.018 | 0.077 |
| Medium x1 | 0.592 | 0.282 | 0.208 | 0.287 | 0.502 |
| Huge x1 | 5.85 | 2.21 | 0.447 | 1.60 | 5.24 |
| Giant x1 | 28.2 | 5.83 | 1.58 | 19.0 | 59.9 |

#### Policy smoothing, 10 iterations: one-hit, median, p95, p99 (ms)

| Size | Lane | n | One-hit | Median | p95 | p99 | Lane / gpu-cpu (median) |
|---|---|---:|---:|---:|---:|---|---:|
| Small x1 | cpu-only | 1000 | 0.040 | 0.035 | 0.063 | 0.065 | 0.24x |
| Small x1 | gpu-cpu | 1000 | 0.959 | 0.144 | 0.170 | 0.200 |  |
| Small x1 | gpu-only | 1000 | 0.162 | 0.147 | 0.166 | 0.217 | 1.02x |
| Small x1 | Trueform `smooth 10` | 1000 | 0.028 | 0.018 | 0.018 | 0.033 | 0.12x |
| Small x1 | MeshLib `smooth 10` | 1000 | 0.068 | 0.077 | 0.106 | 0.134 | 0.53x |
| Medium x1 | cpu-only | 1000 | 1.36 | 0.592 | 1.08 | 1.23 | 2.10x |
| Medium x1 | gpu-cpu | 1000 | 1.18 | 0.282 | 0.313 | 0.358 |  |
| Medium x1 | gpu-only | 1000 | 0.249 | 0.208 | 0.225 | 0.250 | 0.74x |
| Medium x1 | Trueform `smooth 10` | 1000 | 0.485 | 0.287 | 0.486 | 0.704 | 1.02x |
| Medium x1 | MeshLib `smooth 10` | 1000 | 0.644 | 0.502 | 0.636 | 0.764 | 1.78x |
| Huge x1 | cpu-only | 500 | 8.38 | 5.85 | 7.59 | 9.05 | 2.64x |
| Huge x1 | gpu-cpu | 500 | 5.31 | 2.21 | 2.73 | 3.06 |  |
| Huge x1 | gpu-only | 500 | 1.60 | 0.447 | 0.463 | 0.475 | 0.20x |
| Huge x1 | Trueform `smooth 10` | 500 | 3.05 | 1.60 | 2.10 | 2.35 | 0.72x |
| Huge x1 | MeshLib `smooth 10` | 500 | 8.72 | 5.24 | 7.10 | 8.48 | 2.37x |
| Giant x1 | cpu-only | 100 | 31.4 | 28.2 | 35.3 | 40.5 (max) | 4.83x |
| Giant x1 | gpu-cpu | 100 | 295 | 5.83 | 7.25 | 7.46 (max) |  |
| Giant x1 | gpu-only | 100 | 18.4 | 1.58 | 1.63 | 1.67 (max) | 0.27x |
| Giant x1 | Trueform `smooth 10` | 100 | 19.2 | 19.0 | 21.8 | 25.6 (max) | 3.26x |
| Giant x1 | MeshLib `smooth 10` | 83 | 66.8 | 59.9 | 65.4 | 72.8 (max) | 10.27x |

Giant: `gpu-cpu` 5.83 ms against Trueform 19.0 ms (3.26x) and MeshLib 59.9 ms
(10.3x): **ahead**; `gpu-only` 1.58 ms (12.0x Trueform).

### Uniform smoothing, 10 passes

`gpu-smoothing-screen` (one lane per process: `cpu`, `gpu-readback`,
`gpu-resident`), the same fixtures as OBJ.

#### Uniform smoothing, 10 passes: medians (ms)

| Size | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib |
|---|---:|---:|---:|---:|---:|
| Small x1 | 0.013 | 0.180 | 0.182 | 0.018 | 0.076 |
| Medium x1 | 0.181 | 0.305 | 0.193 | 0.261 | 0.585 |
| Huge x1 | 2.24 | 2.54 | 0.549 | 1.91 | 8.27 |
| Giant x1 | 22.0 | 5.63 | 1.51 | 19.1 | 59.2 |

#### Uniform smoothing, 10 passes: one-hit, median, p95, p99 (ms)

| Size | Lane | n | One-hit | Median | p95 | p99 | Lane / gpu-cpu (median) |
|---|---|---:|---:|---:|---:|---|---:|
| Small x1 | cpu-only | 1000 | 0.021 | 0.013 | 0.016 | 0.021 | 0.07x |
| Small x1 | gpu-cpu | 1000 | 9.09 | 0.180 | 0.226 | 0.274 |  |
| Small x1 | gpu-only | 1000 | 33.5 | 0.182 | 0.227 | 0.264 | 1.01x |
| Small x1 | Trueform `smooth 10` | 1000 | 0.032 | 0.018 | 0.028 | 0.036 | 0.10x |
| Small x1 | MeshLib `smooth 10` | 1000 | 0.072 | 0.076 | 0.091 | 0.124 | 0.42x |
| Medium x1 | cpu-only | 1000 | 0.332 | 0.181 | 0.247 | 0.274 | 0.59x |
| Medium x1 | gpu-cpu | 1000 | 3.15 | 0.305 | 0.379 | 0.474 |  |
| Medium x1 | gpu-only | 1000 | 3.15 | 0.193 | 0.238 | 0.281 | 0.63x |
| Medium x1 | Trueform `smooth 10` | 1000 | 0.496 | 0.261 | 0.307 | 0.333 | 0.85x |
| Medium x1 | MeshLib `smooth 10` | 1000 | 0.682 | 0.585 | 0.789 | 0.923 | 1.92x |
| Huge x1 | cpu-only | 500 | 3.97 | 2.24 | 16.4 | 31.8 | 0.88x |
| Huge x1 | gpu-cpu | 500 | 7.36 | 2.54 | 8.35 | 13.8 |  |
| Huge x1 | gpu-only | 500 | 11.3 | 0.549 | 0.698 | 0.795 | 0.22x |
| Huge x1 | Trueform `smooth 10` | 500 | 5.67 | 1.91 | 2.55 | 3.57 | 0.75x |
| Huge x1 | MeshLib `smooth 10` | 337 | 11.0 | 8.27 | 12.3 | 17.0 (max) | 3.25x |
| Giant x1 | cpu-only | 100 | 23.1 | 22.0 | 28.2 | 31.3 (max) | 3.92x |
| Giant x1 | gpu-cpu | 100 | 6.61 | 5.63 | 5.86 | 5.98 (max) |  |
| Giant x1 | gpu-only | 100 | 2.56 | 1.51 | 1.62 | 1.65 (max) | 0.27x |
| Giant x1 | Trueform `smooth 10` | 100 | 16.2 | 19.1 | 22.2 | 28.3 (max) | 3.40x |
| Giant x1 | MeshLib `smooth 10` | 84 | 58.5 | 59.2 | 64.4 | 66.8 (max) | 10.52x |

### Uniform smoothing, 50 passes, Giant

#### Uniform smoothing, 50 passes: medians (ms)

| Size | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib |
|---|---:|---:|---:|---:|---:|
| Giant x1 | 103 | 10.0 | 5.80 | 90.1 | 299 |

#### Uniform smoothing, 50 passes: one-hit, median, p95, p99 (ms)

| Size | Lane | n | One-hit | Median | p95 | p99 | Lane / gpu-cpu (median) |
|---|---|---:|---:|---:|---:|---|---:|
| Giant x1 | cpu-only | 100 | 91.1 | 103 | 118 | 124 (max) | 10.25x |
| Giant x1 | gpu-cpu | 100 | 11.3 | 10.0 | 10.5 | 11.4 (max) |  |
| Giant x1 | gpu-only | 100 | 6.97 | 5.80 | 6.09 | 6.64 (max) | 0.58x |
| Giant x1 | Trueform `smooth 50` | 56 | 87.2 | 90.1 | 109 | 111 (max) | 8.97x |
| Giant x1 | MeshLib `smooth 50` | 18 | 298 | 299 | 314 | 314 (max) | 29.80x |

Giant: 10 passes `gpu-cpu` 5.63 ms against Trueform 19.1 ms (3.40x); 50 passes
10.0 ms against 90.1 ms (8.97x): **ahead**. This row replaces the site's
earlier comparison on Trueform's own Giant mesh (2026-10-09, not the same hold)
with a same-hold measurement on the standard fixture.

### Contract differences

- Same method in all three: Jacobi iterations, each vertex moved halfway
  towards the mean of its neighbours, all f32.
- Output: Crater and Trueform return a new position array; MeshLib works in
  place (the restore is outside its clock, which favours MeshLib).
- Boundary: MeshLib and Crater's policy default keep boundary vertices fixed;
  the fixtures have none.

### Output agreement

Largest coordinate difference to Crater's policy result, relative to the
bounding diagonal (about 3.7):

| Size | Trueform, 10 | MeshLib, 10 | Trueform, 50 | MeshLib, 50 | Crater policy vs uniform, 10 |
|---|---:|---:|---:|---:|---:|
| Small | 3.3e-08 | 6.5e-08 | 3.3e-08 | 1.5e-07 | 0 |
| Medium | 6.5e-08 | 1.3e-07 | 6.5e-08 | 3.2e-07 | 0 |
| Huge | 2.7e-07 | 2.4e-07 | 1.3e-07 | 4.2e-07 | 0 |
| Giant | 9.7e-08 | 1.9e-07 | 2.6e-07 | 5.8e-07 | 0 |

All three libraries produce the same smoothed mesh to a few f32 ulps; they
differ only in the order of the f32 additions.

## What no measured competitor offers

- **Crease edges**: Manifold has no operation. Trueform and MeshLib have one.
  (The site's note "Trueform has no crease-edge operation" is out of date for
  0.9.17: `tf::make_sharp_edges` exists and is documented.)
- **Angle defects**: Trueform has no operation. Manifold has only the
  area-normalised form.
- **Point normals**: Trueform and Manifold have no operation.
- **Smoothing**: Manifold has no operation. Only the Laplacian policy that the
  site shows was compared. Crater's Taubin policy with inverse-distance weights
  and its feature-constraint policies were not: Trueform's `taubin_smoothed`
  (uniform weights, a pass-band parameter) and MeshLib's `relaxKeepVolume` are
  the nearest operations, with different parameters; their contracts were not
  examined in this wave.
- **Curvature**: every library offers a curvature operation, none the full
  analysis (normals, areas, principal estimates, definedness) that Crater's
  `MeshCurvature` holds, and none principal directions comparable to Crater's
  (Trueform's `make_principal_directions` fits a quadric; not measured).

Checked in each library: Trueform 0.9.17 headers (`geometry/`, `topology/`,
`core/`) and its documentation (`docs/content/cpp/2.modules/04.geometry.md`);
the `meshlib` 3.2.0-29 crate's `MRMesh`, `MRMeshNormals`, `MRMeshRelax`,
`MRPointCloudMakeNormals` and `MRPointsProject` bindings; Manifold's
`manifold.h` at `0d9abcd7`.

## Where the time goes at Giant

Phase times from an instrumented build of the two screens (temporary timers
around the download phases, not committed; one hold, medians over the calls
after warmup).

**Angle defects, `gpu-cpu`** (5.3 MB, 4 bytes per vertex):

| Phase | origin/dev | this branch |
|---|---:|---:|
| Submit the copy and request the mapping | 0.03 | 0.03 |
| Allocate and fault in the output (overlaps the wait) | n/a | 0.74 |
| Wait until mapped: the pass (0.624 ms) and the copy across the bus | 2.41 | 1.65 |
| Host copy into the `Vec` | 0.64 | 0.30 |
| Download total | 3.08 | 2.72 |

The lane is transfer-bound: about 2.4 ms from submission to mapping, of which
0.6 ms is the pass and the rest is 5.3 MB over the Gen1 link. Spinning longer
on the fence changed nothing (2.69 ms), so the blocking wait is not the cost.
The host copy was the only part that could move; see "Kept changes".

**Curvature, `gpu-cpu`** (84.9 MB, 64 bytes per vertex):

| Phase | ms |
|---|---:|
| Provenance copy | 10.4 |
| Waiting for the mapped pieces (sum) | 0.2 |
| Building `VertexCurvature` values and the summary from the pieces (sum, 16 threads) | 56.0 |
| Download total | 69.7 |

The full emit is **host-bound, not bus-bound**: the pieces are mapped by the
time the host asks for them (0.2 ms of waiting in total), and 56 ms go into
writing the host structure (about 250 bytes per vertex, over 300 MB of fresh
memory per call) plus 10 ms for the provenance copy. The 85 MB transfer hides
behind that work.

**Curvature, `gpu-cpu-scalars`** (10.6 MB): submit 0.04 ms, wait 6.39 ms (the
analysis pass, the pack pass and the copy), host copy 1.44 ms in the
instrumented build (a parallel element-wise copy; the committed form copies
into memory faulted in during the wait).

**Mesh normals, `gpu-cpu`**: 31.8 MB (faces) and 15.9 MB (vertices) across the
link are at least 9.6 and 4.8 ms at 3.3 GB/s; the measured 14.5 and 7.82 ms are
that plus the pass and the host copy. No phase profile was taken: the transfer
alone exceeds the fastest competitor.

**Crease edges at 0.25 degrees, `gpu-cpu`**: 20 MB of edge pairs; `gpu-only` is
0.608 ms, so about 12 ms are transfer (at least 6 ms) and host decode.

## Kept changes

Both are in the features' own files and leave every existing value unchanged.

### 1. Angle defects: the output is faulted in while the copy is in flight

`GpuResidentAngleDefects::download` (`gpu_curvature.rs`) allocated its `Vec`
after the mapping (`to_vec`), so the page faults of the fresh 5.3 MB came on
top of the transfer. It now allocates and zero-fills the `Vec` right after
submitting the copy, then waits, then copies the mapped words into it. The
values are the same mapped f32 words, copied with `copy_from_slice` instead of
`to_vec`: bit-identical by construction; `tests/gpu_curvature.rs` passes.

Same-hold A/B, `angle-defect-gpu-screen`, A = `origin/dev`, B = this branch,
order A B B A per size, two lane-order rounds per process:

| Size | Arm | Order | n | gpu-cpu median / p95 ms, round 0 | gpu-cpu median / p95 ms, round 1 | gpu-only median ms (rounds) |
|---|---|---:|---:|---|---|---|
| Small | A (origin/dev) | 1 | 1000 | 0.081 / 0.090 | 0.085 / 0.105 | 0.075, 0.068 |
| Small | B (branch) | 2 | 1000 | 0.080 / 0.105 | 0.085 / 0.099 | 0.068, 0.067 |
| Small | B (branch) | 3 | 1000 | 0.072 / 0.081 | 0.083 / 0.100 | 0.068, 0.076 |
| Small | A (origin/dev) | 4 | 1000 | 0.081 / 0.088 | 0.088 / 0.102 | 0.074, 0.065 |
| Medium | A (origin/dev) | 1 | 1000 | 0.129 / 0.137 | 0.133 / 0.146 | 0.113, 0.103 |
| Medium | B (branch) | 2 | 1000 | 0.130 / 0.140 | 0.143 / 0.162 | 0.100, 0.109 |
| Medium | B (branch) | 3 | 1000 | 0.134 / 0.161 | 0.149 / 0.161 | 0.099, 0.109 |
| Medium | A (origin/dev) | 4 | 1000 | 0.123 / 0.132 | 0.149 / 0.165 | 0.096, 0.106 |
| Huge | A (origin/dev) | 1 | 100 | 0.799 / 0.826 | 0.799 / 0.831 | 0.203, 0.216 |
| Huge | B (branch) | 2 | 100 | 0.640 / 0.671 | 0.659 / 0.684 | 0.216, 0.227 |
| Huge | B (branch) | 3 | 100 | 0.625 / 0.679 | 0.619 / 0.659 | 0.210, 0.201 |
| Huge | A (origin/dev) | 4 | 100 | 0.840 / 0.875 | 0.792 / 0.818 | 0.231, 0.219 |
| Giant | A (origin/dev) | 1 | 100 | 3.251 / 3.319 | 3.708 / 4.244 | 0.618, 0.625 |
| Giant | B (branch) | 2 | 100 | 2.862 / 2.988 | 2.816 / 2.917 | 0.627, 0.623 |
| Giant | B (branch) | 3 | 100 | 2.819 / 2.910 | 2.853 / 2.923 | 0.606, 0.601 |
| Giant | A (origin/dev) | 4 | 100 | 3.180 / 3.344 | 3.055 / 3.261 | 0.620, 0.619 |

- Small: mean of the gpu-cpu medians 0.083 -> 0.080 ms (-4.1 %); slowest B
  round 0.085 ms, fastest A round 0.081 ms.
- Medium: mean of the gpu-cpu medians 0.134 -> 0.139 ms (+3.9 %); slowest B
  round 0.149 ms, fastest A round 0.123 ms.
- Huge: mean of the gpu-cpu medians 0.808 -> 0.636 ms (-21.3 %); slowest B
  round 0.659 ms, fastest A round 0.792 ms.
- Giant: mean of the gpu-cpu medians 3.299 -> 2.837 ms (-14.0 %); slowest B
  round 2.862 ms, fastest A round 3.055 ms.

Giant and Huge are clear wins (every B round is below every A round). At Medium
and Small the output is 61 KB and 2 KB and the two arms overlap round by round;
no difference is measurable there. `gpu-only` is unchanged. Kept. An earlier
build of the same change (the reservation placed after the mapping request
instead of before the submission; otherwise identical) gave the same result at
Giant and Huge; those runs are in `ab-angle-first-build/`.

### 2. Curvature: a mean + Gaussian emit

`GpuResidentCurvature::download_mean_gaussian` (`gpu_curvature_field.rs`,
shader `gpu_curvature_scalars.wgsl`) returns `[signed mean, Gaussian]` per
vertex. A small pack pass copies the two words out of the resident sixteen-word
record as u32 bits (never through f32, so no backend can alter a value) and
writes a quiet NaN where the analysis has no value; 8 bytes per vertex cross
the bus instead of 64 and the host builds no `MeshCurvature`. The pass and its
buffers are created on first use, so preparation and the other lanes are
unchanged; the first call therefore includes creating the pipeline (its one-hit
in the table).

- Bit-identical: `tests/gpu_curvature_field.rs`
  (`gpu_curvature_mean_gaussian_emit_matches_full_download`) and the D3D12 test
  assert, per vertex, the same f32 bits as the full download's
  `signed_mean_curvature` and `gaussian_curvature`, NaN exactly where those are
  `None`, on closed, fine (327,042 vertices) and open meshes, both area
  weightings, Vulkan and D3D12. The screen's `gpu-cpu-scalars` lane makes the
  same check against a full download at the end of every round.
- Effect at Giant (same holds as the competitors, table above): 7.28 ms against
  88.9 ms for the full emit and 21.0 ms for MeshLib.
- This is an additional emit with a lighter contract, not a faster form of the
  full one. `gpu-cpu` (full) and `gpu-only` are untouched.

Gates run for both changes: the three GPU test binaries (`gpu_curvature`,
`gpu_curvature_field`, `gpu_curvature_field_dx12`) under the lock, and `cargo
check --target wasm32-unknown-unknown --features gpu` (results in `gates.txt`).

## Proposals (not done here)

- **Curvature, full emit.** It is host-bound. Two ideas: share the provenance
  (it is copied on every download, 10 ms at Giant; an `Arc` or a
  `download_into` that reuses the caller's `MeshCurvature` would remove it and
  the page faults of that memory), and a column-wise result type for callers
  that want a few fields. Both change public types, so they are larger than a
  fix.
- **Mesh normals, `gpu-cpu`.** Bus-bound at 12 bytes per element; the same
  fault-in overlap as in change 1 would save part of the host copy (the
  download lives in `gpu_asset.rs`). It would not reach Trueform's face normals
  on this link. The `cpu-only` vertex-normal functions build no adjacency and
  are 1.4 to 3.5 times slower than the prepared-topology calls of MeshLib and
  Trueform at Giant; a prepared CPU form would close that.
- **Dense crease emit.** The same overlap in `GpuHostEmitter` (shared code) for
  the 20 MB list.
- **Angle defects.** The remaining 2.4 ms are the pass and the bus. Recording
  the copy in the pass's own submission would save one submission (about 0.03
  ms); a 16-bit or delta encoding would not be exact.

## Holds

| Hold | Lock taken (UTC) | Held s | Waited for lock s | CPU gate, 30-s means % | Min free GiB | Cells |
|---:|---|---:|---:|---|---:|---|
| 1 | 2026-11-15T23:26:22Z | 45 | 50 | 44 / 18 | 35.7 | crease30-giant-x1 |
| 2 | 2026-11-15T23:32:50Z | 67 | 220 | 50 / 59 / 34 / 85 | 33.6 | angle-giant-x1 |
| 3 | 2026-11-15T23:40:00Z | 156 | 165 | 83 / 75 / 46 / 90 | 36.3 | curvature-giant-x1, pnormals-giant-x1 |
| 4 | 2026-11-15T23:46:44Z | 110 | 125 | 57 / 57 / 50 / 35 | 33.9 | smooth10-giant-x1, nface-giant-x1, narea-giant-x1 |
| 5 | 2026-11-16T00:13:04Z | 75 | 420 | 29 / 27 / 27 / 46 | 32.2 | nuniform-giant-x1, nangle-giant-x1 |
| 6 | 2026-11-16T00:17:53Z | 90 | 90 | 60 / 60 / 70 / 72 | 30.2 | crease025-giant-x1 |
| 7 | 2026-11-16T00:29:20Z | 122 | 320 | 53 / 42 / 38 / 35 | 31.1 | usmooth10-giant-x1, usmooth50-giant-x1 |
| 8 | 2026-11-16T00:39:04Z | 111 | 340 | 42 / 56 / 58 / 52 | 34.5 | crease30-small-x1, angle-small-x1, curvature-small-x1, pnormals-small-x1, smooth10-small-x1, nface-small-x1, narea-small-x1, nuniform-small-x1, nangle-small-x1, crease025-small-x1 |
| 9 | 2026-11-16T00:44:15Z | 148 | 75 | 59 / 50 / 61 / 83 | 25.9 | usmooth10-small-x1, crease30-medium-x1, angle-medium-x1, curvature-medium-x1, pnormals-medium-x1, smooth10-medium-x1, nface-medium-x1 |
| 10 | 2026-11-16T00:53:53Z | 116 | 300 | 88 / 86 / 97 / 67 | 29.4 | narea-medium-x1, nuniform-medium-x1, nangle-medium-x1, crease025-medium-x1, usmooth10-medium-x1, crease30-huge-x1 |
| 11 | 2026-11-16T01:13:48Z | 144 | 957 | 65 / 50 / 31 / 58 | 25.1 | angle-huge-x1, curvature-huge-x1, pnormals-huge-x1 |
| 12 | 2026-11-16T01:27:19Z | 101 | 545 | 54 / 58 / 45 / 39 | 33.1 | smooth10-huge-x1, nface-huge-x1, narea-huge-x1 |
| 13 | 2026-11-16T01:56:09Z | 119 | 899 | 64 / 61 / 54 / 66 | 35.3 | nuniform-huge-x1, nangle-huge-x1, crease025-huge-x1 |
| 14 | 2026-11-16T02:34:28Z | 127 | 492 | 55 / 49 / 44 / 30 | 36.1 | curvature2-giant-x1, curvature2-small-x1 |
| 15 | 2026-11-16T02:46:23Z | 152 | 465 | 41 / 61 / 49 / 61 | 32.1 | usmooth10-huge-x1, curvature2-huge-x1, angle2-huge-x1 |
| 16 | 2026-11-16T03:01:44Z | 145 | 647 | 45 / 39 / 35 / 47 | 33.4 | angle2-giant-x1, angle2-medium-x1, curvature2-medium-x1, angle2-small-x1 |

Minimum free RAM seen during any hold: 25.1 GiB. The dumps for the output
comparison, the phase profile, the A/B and the GPU tests ran in further holds
of this area, listed in `holds-other.txt`.

## Raw results and reproduction

`results/2026-11-15-windows-w15-coverage-surface/`:

- `raw/<operation>-<size>-x1/`: the stdout of every process of the cell, in run
  order (`r1` competitors then Crater, `r2` reversed), with `complete.json`
  (commands, durations, exit codes).
- `results.json`: every observation and the selected ones; `tables.md`: the
  tables of this document; `agreement.json`: the output comparison; `profile/`,
  `ab-angle/`: the phase profile and the A/B; `holds.jsonl`.
- `scripts/`: the competitor runners (`w15-surface-meshlib/`,
  `w15-surface-cpp/`), the reference dump (`w15-surface-reference.rs`), the
  hold controller (`campaign.py`), `tables.py`, `agree.py`, `compose.py` and
  the build scripts; `build-info.json`: versions and SHA-256 of every binary
  and fixture.
# Competitor coverage, wave 15: outliers, voxels, sampling, offset, mesh operations

Measured 2026-11-15 and 2026-11-16 (UTC) on the Windows host (Ryzen 9 7950X, RTX 4090 on
Vulkan, PCIe Gen1 x16 host link), Crater `origin/dev` 06097e14 plus this
branch's measurement harness. Development screens, not certified
competitor-matrix evidence.

The site's comparison counts a feature when Crater's GPU -> CPU mode at Giant is
faster than the fastest measured competitor. Five features had no competitor
number. This report gives each of them a measured competitor where one of
Trueform, MeshLib or Manifold offers a comparable operation, and says so where
none does.

## Result at Giant x1

GPU -> CPU median against the fastest measured competitor that offers the
operation. "Lead" above 1 means Crater is faster. Every lead is an upper
bound: the holds ran under 17 to 53 % background CPU load from other agents'
compiles, which costs a CPU-only competitor more than a GPU lane, and each
verdict names what the competitor's operation does not do.

| Feature (site id) | Crater operation | Competitor operation | Crater gpu-cpu ms | Competitor ms | Lead | Verdict |
|---|---|---|---:|---:|---:|---|
| Outlier removal, radius (outliers) | radius neighbour counts, exact (`gpu-cpu`) | MeshLib `OutliersDetector` (WeaklyConnected) | 6.66 | 76.4 | 11.48x | ahead (the radius filter; MeshLib counts in f32 and caps at 255) |
| Outlier removal, statistical (outliers, the site's row) | k = 8 mean-distance classification | none: no measured competitor offers this operation | not re-measured | n/a | n/a | no competitor |
| Voxel downsampling (voxels) | voxel centroids and groups (`gpu-cpu`) | MeshLib `pointGridSampling` | 9.49 | 54.1 | 5.70x | ahead (MeshLib keeps one source point per voxel; Crater also builds centroids and groups) |
| Surface sampling (sampling), full emit | one sample per triangle, sample sets with position, normal and provenance, reused (`gpu-cpu-reuse`) | MeshLib `meshToDensePointCloud` with its default normals (positions and normals) | 49.7 | 41.3 | 0.83x | behind (covering sampler against an area-weighted one) |
| Surface sampling (sampling), positions emit | one sample per triangle, positions only (`gpu-cpu-positions`) | MeshLib `meshToDensePointCloud`, `VertNormalsMode::No` (positions only) | 13.9 | 30.3 | 2.18x | ahead (covering sampler against an area-weighted one) |
| Offset check (offset) | offset 0.01 + exact embedding check (`gpu-cpu`) | MeshLib `offsetVerts` + `findSelfCollidingTriangles` | 28.4 | 125 | 4.40x | ahead (nearest composition only: a floating-point test on a slightly different surface) |
| Mesh operations (meshops), site row | concat of 2 instances, every channel (`gpu-cpu`) | Trueform `tf::concatenated` (positions and triangles) | 131 | 11.6 | 0.09x | behind (competitor carries no channels) |
| Mesh operations (meshops), competitor contract | concat of 2 instances, positions only (`gpu-cpu`) | Trueform `tf::concatenated` (positions and triangles) | 33.2 | 11.6 | 0.35x | behind |
| Mesh operations: copy with transform | copy, positions only (`gpu-cpu`) | MeshLib copy + `transform` | 20.6 | 8.72 | 0.42x | behind |
| Mesh operations: subset | every fourth triangle, positions only (`gpu-cpu`) | Trueform `tf::reindexed_by_ids` (compacts vertices) | 20.1 | 5.11 | 0.25x | behind |

No measured competitor offers statistical outlier removal (k nearest
neighbours, mean distance against the cloud's mean plus a multiple of the
deviation), and none offers an exact embedding check of an offset surface;
the offset row compares with the nearest composition MeshLib has (vertex
offset, then its self-collision search).

### For the site

| Site id | Row the site can read (section) | `gpu-cpu` lane | Competitor column | Counts at Giant |
|---|---|---|---|---|
| outliers | Radius outliers (1). The site's main row is statistical outliers, which has no competitor; the radius comparison belongs to its radius note. | `gpu-cpu` | MeshLib | radius: yes (11.5x; MeshLib counts in f32 and caps at 255) |
| voxels | Voxel downsampling (2) | `gpu-cpu` | MeshLib | yes (5.7x; MeshLib keeps one source point per voxel, Crater also computes centroids and groups) |
| sampling | Surface sampling (3 and 7). MeshLib's operation is a covering sampler; with `VertNormalsMode::No` it returns positions, which matches Crater's `gpu-cpu-positions` emit. | `gpu-cpu-positions` against MeshLib without normals; the full emit (`gpu-cpu-reuse`) against MeshLib with normals | MeshLib, labelled as a covering sampler | positions emit: yes, about 2x (2.18x in the rerun); full emit against MeshLib with normals: no (0.83x) |
| offset | Offset check (4), column "MeshLib" (offset + self-collision search) | `gpu-cpu` | MeshLib, labelled as not exact | yes (4.4x; the nearest composition only, a floating-point test on a slightly different surface) |
| meshops | Concatenation (5), every channel or positions only | `gpu-cpu` | Trueform | no (0.09x with every channel, 0.35x with positions only) |

The site's sampling note says that neither Trueform nor MeshLib offers
surface sampling; MeshLib 3.2.0.29 has `meshToDensePointCloud`. The site was
not edited in this branch.

**Correction (2026-11-16, after review).** The first version of this report
timed MeshLib's sampler with its default `normals` argument, which computes
an area-weighted normal for every point, and called the result "positions
only" (2.76x at Giant). The runner now passes `VertNormalsMode::No` for the
positions comparison and keeps the default as a second, labelled row; the
comparison was rerun in one hold with both. Like for like the lead is about
2x. Sections 3, 6 and 7 and the tables carry the corrected numbers.

## Method

- **Fixtures.** The screens' deformed spheres: Small 482, Medium 15,202, Huge
  261,634 and Giant 1,325,954 vertices (960 / 30,400 / 523,264 / 2,651,904
  triangles). Point features use the vertex cloud. The competitor runners read
  the same vertices and triangles from SFP1 files written by `sfp1-export`
  from this source tree; their SHA-256 equal the fixtures used since October
  (`scripts/fixtures.sha256`).
- **Crater.** The existing screen of each feature (`radius-gpu-screen`,
  `point-filters-gpu-screen voxel`, `sampling-gpu-screen`, `offset-gpu-screen`,
  `mesh-ops-gpu-screen`), linked against the release library built from
  `origin/dev` 06097e14 (release profile: one codegen unit, ThinLTO, panic
  abort; rustc 1.93.0). Lanes: `cpu-only`, `gpu-cpu` (GPU, result emitted to
  host memory inside the clock) and `gpu-only` (result resident, the clock
  stops at the completion fence). Every screen checks its last call of each
  lane against the CPU result.
- **Competitors.**
  - MeshLib 3.2.0.29 through the Rust crate `meshlib` 3.2.0-29 (native build
    string "Nov 15 2026"), unchanged, under its non-commercial evaluation
    licence; runner `scripts/meshlib/ml_w15.rs`, linked against the wrapper
    already built in `C:/BoolComputeTrueformRunners/target-meshlib32-29-runner`.
    MeshLib's worker threads are left at the library default.
  - Trueform 0.9.17 (pinned source, revision 2c2c6b09), runner
    `scripts/trueform/tf_w15_meshops.cpp`, 16 TBB threads as in the other
    Trueform runners, its vendored mimalloc, the flags of
    `benchmarks/adapters/trueform-nonboolean`.
  - Manifold 0d9abcd ("3.5.1-reported master", the audited checkout of
    `benchmarks/adapters/manifold-nonboolean`), parallel backend on, runner
    `scripts/manifold/mf_w15_meshops.cpp`.
  No library was downloaded or newly installed. No competitor binary is
  committed.
- **Clock.** Preparation that the operation reuses (Crater's prepared
  queries and assets, MeshLib's cloud tree, the competitor's imported mesh) is
  outside the clock on both sides. One-hit is the first prepared call. A
  competitor run then makes at least 3 warm calls and 500 ms of them, and
  samples until 3,000 calls or a time budget (3 s at Giant, 1.5 s below; at
  least 5 samples). Its results are held until the clock stops and dropped
  outside it. A Crater lane warms as its screen defines (3 to 20 calls
  and 0.3 to 0.5 s), then takes a fixed number of samples in each of two
  lane-order rounds.
- **Holds.** Every timing ran under `gpu-bench.lock`, after a 10-second CPU
  load reading (retried up to four times above 20 %, then recorded and
  continued). Inside a hold each cell runs competitor, Crater, competitor,
  with the competitors in reverse order the second time; Crater's own lanes
  run forward, then reversed. `raw/<hold>/hold.log` holds the load readings
  and the duration of every job. Other agents' compiles ran during most
  holds (two to six `rustc` processes, 17 to 53 % total CPU in the
  readings); both sides of a cell ran under the same load, which costs a
  CPU-only competitor more than a GPU lane, so the leads are upper bounds.
  From hold h8 on the lock is taken through the fair queue helper
  (`agent-brief/gpu_lock.py`).
- **Adapter.** The offset, sampling and mesh-operation screens record
  `NVIDIA GeForce RTX 4090` (Vulkan); the radius and point-filter screens do
  not record the adapter and ran in the same environment.
- **Statistics.** Crater: one-hit is the first call of the lane's first
  round, the median is the mean of the rounds' medians, p95 and the tail are
  the worse round. Competitor: the two bracket runs are pooled (nearest
  rank). A tail is called p99 only with 500 samples or more (per round for
  Crater, pooled for a competitor); below that the table says so: the
  maximum for fewer than 100 samples, the nearest-rank p99 of the smaller
  sample otherwise. Ratios compare medians.
- **Not measured.** x10 (ten copies per call) was not run in this wave: the
  lock was shared with about eight other agents and each hold took several
  minutes to obtain. Statistical outliers were not re-measured (no competitor
  to bracket; the site's row stands).

## What each library offers

Checked in the pinned sources and bindings, not in the documentation alone.

| Feature | Trueform 0.9.17 | MeshLib 3.2.0.29 | Manifold 0d9abcd |
|---|---|---|---|
| Radius outliers | No outlier filter. `outlier` appears only as the rejection parameters of its ICP and kNN alignment and in `chamfer_error`. Its radius primitive (`tf::make_neighborhoods`) returns id lists and is measured against Crater's Euclidean neighbourhoods elsewhere. | **Yes**: `OutliersDetector` with `OutlierTypeMask::WeaklyConnected` (neighbours within a radius, `maxNeighbors`). | No point-cloud type. |
| Statistical outliers | No. | No: `OutlierTypeMask` is SmallComponents, WeaklyConnected, FarSurface, AwayNormal; none scores the mean distance to the k nearest neighbours. | No. |
| Voxel downsampling | No (`voxel`, `downsampl` match nothing under `include/trueform`). | **Yes**: `pointGridSampling` (one kept source per occupied voxel). | No. |
| Surface sampling | No. `random/` holds point, vector and transformation generators, no mesh sampler. | **Nearest**: `meshToDensePointCloud` (a covering sampler set by a radius). `meshToPointCloud` returns the vertices; `pointUniformSampling`, `pointIterativeSampling` and `improveSampling` thin an existing cloud. | No. |
| Offset with embedding check | No offset or thickening. Its self-intersection curves (`tf::make_self_intersection_curves`) work on a given mesh. | **Nearest**: `offsetVerts` (vertex offset) and `findSelfCollidingTriangles`; `offsetMesh` and its variants (voxel remesh, a different result). | No mesh offset; `MinkowskiSum` with a ball is the only offset-like path. |
| Mesh copy / transform | No one-input transformed copy (its transform is a tag on a range; `tf::concatenated` needs two inputs). | **Yes**: copy constructor and `Mesh::transform`. | **Yes**: `Transform`, materialized by `GetMeshGL`. |
| Mesh subset | **Yes**: `tf::reindexed_by_ids` (compacts the vertices). | **Yes**: `Mesh::cloneRegion` (compacts the vertices). | No. |
| Mesh merge (concatenation) | **Yes**: `tf::concatenated` of transform-tagged meshes. | **Yes**: `Mesh::addMesh`. | No: `Compose` is deprecated and forwards to `BatchBoolean(Add)`, a Boolean union. On the Small workload it returns 1,108 vertices and 2,212 triangles where a concatenation has 964 and 1,920, on Medium 26,042 and 52,080 for 30,404 and 60,800 (`raw/h7-final/mf-concat-*.json`). |

## 1. Outlier removal ("outliers")

### Radius outliers against MeshLib `OutliersDetector`

Crater: `PreparedRadiusOutlierQuery::classify(4)` and the GPU count passes;
exact neighbour counts within 2.5 average spacings (about 20 to 45
neighbours), outlier below 4 neighbours. MeshLib: a fresh `OutliersDetector`
per call, `prepare(cloud, radius, WeaklyConnected)`, `maxNeighbors = 3`,
`find`, counts copied to host bytes; the cloud's AABB tree is built once
before the clock, as Crater's grid is.

| Size | cpu-only | gpu-cpu | gpu-only | MeshLib 3.2.0.29 | fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---|
| Small x1 | 0.038 | 0.130 | 0.137 | 0.060 | 0.46x (behind; MeshLib) |
| Medium x1 | 1.10 | 0.280 | 0.258 | 0.886 | 3.16x (ahead; MeshLib) |
| Huge x1 | 21.4 | 1.61 | 1.11 | 14.1 | 8.74x (ahead; MeshLib) |
| Giant x1 | 127 | 6.66 | 4.22 | 76.4 | 11.48x (ahead; MeshLib) |

| Size | Lane or library | Samples | One-hit / median / p95 / p99 ms |
|---|---|---:|---|
| Small x1 | `cpu-only` | 600 x 2 | 0.272 / 0.038 / 0.093 / 0.118 |
| Small x1 | `gpu-cpu` | 600 x 2 | 0.148 / 0.130 / 0.144 / 0.164 |
| Small x1 | `gpu-only` | 600 x 2 | 0.799 / 0.137 / 0.168 / 0.202 |
| Small x1 | MeshLib 3.2.0.29 | 6000 | 0.391 / 0.060 / 0.076 / 0.099 |
| Medium x1 | `cpu-only` | 600 x 2 | 1.14 / 1.10 / 1.26 / 1.37 |
| Medium x1 | `gpu-cpu` | 600 x 2 | 0.290 / 0.280 / 0.301 / 0.330 |
| Medium x1 | `gpu-only` | 600 x 2 | 1.04 / 0.258 / 0.276 / 0.316 |
| Medium x1 | MeshLib 3.2.0.29 | 3380 | 1.23 / 0.886 / 1.02 / 1.12 |
| Huge x1 | `cpu-only` | 100 x 2 | 20.1 / 21.4 / 24.8 / 27.1 (p99 of under 500 samples) |
| Huge x1 | `gpu-cpu` | 100 x 2 | 1.62 / 1.61 / 1.70 / 1.72 (p99 of under 500 samples) |
| Huge x1 | `gpu-only` | 100 x 2 | 2.00 / 1.11 / 1.23 / 1.76 (p99 of under 500 samples) |
| Huge x1 | MeshLib 3.2.0.29 | 212 | 12.9 / 14.1 / 15.5 / 18.7 (max) |
| Giant x1 | `cpu-only` | 30 x 2 | 123 / 127 / 140 / 146 (max) |
| Giant x1 | `gpu-cpu` | 30 x 2 | 6.60 / 6.66 / 10.1 / 10.1 (max) |
| Giant x1 | `gpu-only` | 30 x 2 | 23.8 / 4.22 / 4.58 / 4.59 (max) |
| Giant x1 | MeshLib 3.2.0.29 | 78 | 73.4 / 76.4 / 84.5 / 94.6 (max) |

Contract differences:

- MeshLib counts in f32 with an f32 radius; Crater counts exactly (f64
  distances of the f32 points, f64 radius).
- MeshLib stores each count in a byte: 255 means "255 or more". Crater
  returns the exact u32 count.
- MeshLib returns counts and an outlier bit set; Crater returns counts and
  the inlier and outlier index lists.

Output agreement (`agreement/radius-*.json`): every count below MeshLib's cap
is identical to Crater's at all four sizes (482, 15,202, 261,634 and
1,325,954 points). The only differing counts are MeshLib's saturated ones
near the poles (6,350 at Huge, 33,157 at Giant, where Crater counts up to
1,027 and 2,307 neighbours). The outlier classification is identical (no
outliers on this cloud).

### Statistical outliers: no measured competitor offers this operation

Trueform has no outlier filter, MeshLib's detector has no k-nearest
mean-distance criterion, Manifold has no point clouds (table above). The
site's row therefore stays a comparison with Crater's own CPU classifier
([GPU_STATISTICAL_OUTLIER_SCREEN.md](GPU_STATISTICAL_OUTLIER_SCREEN.md)); it
was not re-measured here.

## 2. Voxel downsampling ("voxels")

Crater: `voxel_downsample` (centroid of every occupied voxel, voxel size
three average spacings, with the source map of every sample) and the GPU
passes; `gpu-cpu` emits the flat groups, `gpu-cpu-struct` the CPU function's
result struct. MeshLib: `pointGridSampling(cloud, voxelSize)`.

| Size | cpu-only | gpu-cpu | gpu-only | MeshLib 3.2.0.29 | fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---|
| Small x1 | 0.012 | 0.238 | 0.238 | 0.011 | 0.05x (behind; MeshLib) |
| Medium x1 | 0.796 | 0.535 | 0.468 | 0.210 | 0.39x (behind; MeshLib) |
| Huge x1 | 18.4 | 3.01 | 1.61 | 6.85 | 2.27x (ahead; MeshLib) |
| Giant x1 | 107 | 9.49 | 3.69 | 54.1 | 5.70x (ahead; MeshLib) |

| Size | Lane or library | Samples | One-hit / median / p95 / p99 ms |
|---|---|---:|---|
| Small x1 | `cpu-only` | 600 x 2 | 0.024 / 0.012 / 0.014 / 0.020 |
| Small x1 | `gpu-cpu` | 600 x 2 | 0.273 / 0.238 / 0.260 / 0.272 |
| Small x1 | `gpu-cpu-struct` | 600 x 2 | 0.252 / 0.254 / 0.369 / 0.507 |
| Small x1 | `gpu-only` | 600 x 2 | 0.910 / 0.238 / 0.269 / 0.306 |
| Small x1 | MeshLib 3.2.0.29 | 6000 | 0.067 / 0.011 / 0.016 / 0.039 |
| Medium x1 | `cpu-only` | 600 x 2 | 0.880 / 0.796 / 0.972 / 1.18 |
| Medium x1 | `gpu-cpu` | 600 x 2 | 0.729 / 0.535 / 0.566 / 0.628 |
| Medium x1 | `gpu-cpu-struct` | 600 x 2 | 0.654 / 0.571 / 0.596 / 0.625 |
| Medium x1 | `gpu-only` | 600 x 2 | 1.59 / 0.468 / 0.495 / 0.555 |
| Medium x1 | MeshLib 3.2.0.29 | 6000 | 0.362 / 0.210 / 0.239 / 0.264 |
| Huge x1 | `cpu-only` | 100 x 2 | 18.8 / 18.4 / 19.5 / 21.3 (p99 of under 500 samples) |
| Huge x1 | `gpu-cpu` | 100 x 2 | 4.33 / 3.01 / 3.31 / 3.42 (p99 of under 500 samples) |
| Huge x1 | `gpu-cpu-struct` | 100 x 2 | 5.28 / 4.34 / 5.04 / 5.69 (p99 of under 500 samples) |
| Huge x1 | `gpu-only` | 100 x 2 | 6.61 / 1.61 / 1.69 / 1.70 (p99 of under 500 samples) |
| Huge x1 | MeshLib 3.2.0.29 | 440 | 6.93 / 6.85 / 7.65 / 8.60 (max) |
| Giant x1 | `cpu-only` | 30 x 2 | 111 / 107 / 116 / 121 (max) |
| Giant x1 | `gpu-cpu` | 30 x 2 | 17.7 / 9.49 / 10.0 / 10.1 (max) |
| Giant x1 | `gpu-cpu-struct` | 30 x 2 | 14.9 / 14.3 / 20.0 / 21.0 (max) |
| Giant x1 | `gpu-only` | 30 x 2 | 17.2 / 3.69 / 4.30 / 4.53 (max) |
| Giant x1 | MeshLib 3.2.0.29 | 110 | 58.1 / 54.1 / 59.5 / 61.3 (max) |

Contract differences:

- MeshLib keeps one source point per voxel and returns a bit set of kept
  sources. Crater returns a centroid per voxel (exact, compensated f64), the
  groups and the source-to-output map; its `NearestToCentroid` and
  `FirstSource` policies also return a source point.
- The grids differ: MeshLib's starts at the cloud's bounding box, Crater's at
  the world origin. The partitions are therefore not the same sets.

Output agreement (`agreement/voxel-*.json`): occupied voxels, Crater /
MeshLib: 77 / 90, 2,469 / 2,523, 41,424 / 41,694 and 209,975 / 209,228
(within 0.4 % from Huge up; the difference is the grid origin). A per-voxel
identity is not defined across the two grids.

At Small and Medium MeshLib is faster than the GPU lanes (0.011 and 0.21 ms
against the GPU round trip of about 0.24 and 0.5 ms); Crater's `cpu-only`
lane is level with it at Small (0.012 ms).

## 3. Surface sampling ("sampling")

Crater: `PreparedSurfaceSampler::sample`, one sample per triangle of the
fixture (count = triangle count), stratified, seed 0: deterministic and
area-weighted; the GPU replays it bit for bit. MeshLib has no area-weighted
sampler with a sample count. Its nearest operation is
`meshToDensePointCloud(mesh, radius, normals)`: the mesh vertices plus
samples on edges and inside triangles, so that every surface point lies
within the radius of a sample. The runner bisects the radius until the cloud
has the same number of points as Crater's request (exactly 2,651,904 at
Giant and 523,264 at Huge, 30,401 for 30,400 and 959 for 960 below).

**This is a covering sampler against an area-weighted one**, and the site
should label it:

- a covering set chosen by a radius, not an area-weighted distribution of a
  requested count (half of MeshLib's points are the mesh vertices);
- deterministic on both sides; no seed and no provenance on MeshLib's.

What each side returns per sample:

| Emit | Returns |
|---|---|
| Crater `gpu-cpu-positions` | position |
| Crater `gpu-cpu-compact` | position, source triangle, f64 barycentric weights |
| Crater `gpu-cpu-reuse`, `gpu-cpu` (full sample sets) | position, geometric normal, source triangle and its vertices, f64 barycentric weights, interpolated attributes when the mesh has them |
| MeshLib, `VertNormalsMode::No` | position |
| MeshLib, default `normals` argument | position and an area-weighted normal |

### Positions only, like for like in output (rerun, holds h8)

The `gpu-cpu` column is `gpu-cpu-positions`; "MeshLib 3.2.0.29" is the
sampler without normals, the next column the same call with its default
normals. All lanes and both MeshLib variants ran in the same hold,
interleaved, MeshLib before and after in reversed order.

| Size | cpu-only | gpu-cpu | gpu-only | MeshLib 3.2.0.29 | MeshLib 3.2.0.29 with normals | fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---|
| Small x1 | 0.046 | 0.170 | 0.163 | 0.056 | 0.063 | 0.33x (behind; MeshLib) |
| Medium x1 | 1.35 | 0.330 | 0.188 | 0.378 | 0.496 | 1.15x (ahead; MeshLib) |
| Huge x1 | 28.7 | 2.96 | 0.725 | 5.68 | 6.80 | 1.92x (ahead; MeshLib) |
| Giant x1 | 168 | 13.9 | 3.23 | 30.3 | 40.3 | 2.18x (ahead; MeshLib) |

| Size | Lane or library | Samples | One-hit / median / p95 / p99 ms |
|---|---|---:|---|
| Small x1 | `cpu-only` | 300 x 2 | 0.079 / 0.046 / 0.048 / 0.049 (p99 of under 500 samples) |
| Small x1 | `gpu-cpu-reuse` | 300 x 4 | 0.955 / 0.246 / 0.310 / 0.391 (p99 of under 500 samples) |
| Small x1 | `gpu-cpu-compact` | 300 x 4 | 0.298 / 0.199 / 0.236 / 0.249 (p99 of under 500 samples) |
| Small x1 | `gpu-cpu-positions` | 300 x 2 | 0.177 / 0.170 / 0.202 / 0.277 (p99 of under 500 samples) |
| Small x1 | `gpu-only` | 300 x 2 | 0.201 / 0.163 / 0.176 / 0.210 (p99 of under 500 samples) |
| Small x1 | MeshLib 3.2.0.29 | 6000 | 0.147 / 0.056 / 0.109 / 0.207 |
| Small x1 | MeshLib 3.2.0.29 with normals | 6000 | 0.173 / 0.063 / 0.099 / 0.133 |
| Medium x1 | `cpu-only` | 300 x 2 | 10.8 / 1.35 / 1.83 / 2.38 (p99 of under 500 samples) |
| Medium x1 | `gpu-cpu-reuse` | 300 x 4 | 6.04 / 0.974 / 1.27 / 1.47 (p99 of under 500 samples) |
| Medium x1 | `gpu-cpu-compact` | 300 x 4 | 0.896 / 0.747 / 0.843 / 0.951 (p99 of under 500 samples) |
| Medium x1 | `gpu-cpu-positions` | 300 x 2 | 0.453 / 0.330 / 0.353 / 0.371 (p99 of under 500 samples) |
| Medium x1 | `gpu-only` | 300 x 2 | 0.200 / 0.188 / 0.206 / 0.232 (p99 of under 500 samples) |
| Medium x1 | MeshLib 3.2.0.29 | 6000 | 0.897 / 0.378 / 0.513 / 0.811 |
| Medium x1 | MeshLib 3.2.0.29 with normals | 5663 | 1.45 / 0.496 / 0.722 / 1.19 |
| Huge x1 | `cpu-only` | 40 x 2 | 33.6 / 28.7 / 41.2 / 41.2 (max) |
| Huge x1 | `gpu-cpu-reuse` | 40 x 4 | 15.3 / 11.4 / 14.3 / 15.2 (max) |
| Huge x1 | `gpu-cpu-compact` | 40 x 4 | 8.64 / 8.10 / 8.27 / 8.34 (max) |
| Huge x1 | `gpu-cpu-positions` | 40 x 2 | 3.26 / 2.96 / 3.10 / 3.17 (max) |
| Huge x1 | `gpu-only` | 40 x 2 | 0.979 / 0.725 / 0.753 / 0.872 (max) |
| Huge x1 | MeshLib 3.2.0.29 | 518 | 5.58 / 5.68 / 6.77 / 7.75 |
| Huge x1 | MeshLib 3.2.0.29 with normals | 430 | 7.15 / 6.80 / 8.81 / 12.4 (max) |
| Giant x1 | `cpu-only` | 15 x 2 | 231 / 168 / 192 / 192 (max) |
| Giant x1 | `gpu-cpu-reuse` | 15 x 4 | 111 / 52.7 / 58.3 / 58.3 (max) |
| Giant x1 | `gpu-cpu-compact` | 15 x 4 | 38.7 / 38.1 / 38.5 / 38.5 (max) |
| Giant x1 | `gpu-cpu-positions` | 15 x 2 | 14.3 / 13.9 / 14.0 / 14.0 (max) |
| Giant x1 | `gpu-only` | 15 x 2 | 3.44 / 3.23 / 3.32 / 3.32 (max) |
| Giant x1 | MeshLib 3.2.0.29 | 198 | 28.6 / 30.3 / 33.9 / 36.0 (max) |
| Giant x1 | MeshLib 3.2.0.29 with normals | 149 | 40.3 / 40.3 / 47.2 / 50.8 (max) |

At Giant the positions emit leads MeshLib without normals by about 2x
(13.9 against 30.3 ms in this hold, under 47 to 53 % background load; the
reviewer measured 14.6 against 29.0 to 30.1 ms). Against MeshLib with
normals the same emit is 2.9x faster, but that is not like for like: Crater's
positions emit returns no normals.

### Full sample sets against MeshLib with normals (hold h2)

Crater's full emit returns a normal and the provenance of every sample, so
MeshLib with normals is its nearest counterpart (MeshLib still returns no
provenance). The site's current row is `gpu-cpu-reuse`:

| Size | cpu-only | gpu-cpu | gpu-only | MeshLib 3.2.0.29 with normals | fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---|
| Small x1 | 0.053 | 0.257 | 0.169 | 0.076 | 0.29x (behind; MeshLib) |
| Medium x1 | 1.34 | 1.05 | 0.179 | 0.583 | 0.55x (behind; MeshLib) |
| Huge x1 | 26.1 | 11.4 | 0.721 | 7.46 | 0.65x (behind; MeshLib) |
| Giant x1 | 135 | 49.7 | 3.29 | 41.3 | 0.83x (behind; MeshLib) |

| Size | Lane or library | Samples | One-hit / median / p95 / p99 ms |
|---|---|---:|---|
| Small x1 | `cpu-only` | 300 x 2 | 0.082 / 0.053 / 0.065 / 0.074 (p99 of under 500 samples) |
| Small x1 | `gpu-cpu` | 300 x 4 | 1.26 / 0.264 / 0.474 / 1.22 (p99 of under 500 samples) |
| Small x1 | `gpu-cpu-reuse` | 300 x 4 | 0.577 / 0.257 / 0.331 / 0.430 (p99 of under 500 samples) |
| Small x1 | `gpu-cpu-compact` | 300 x 2 | 0.213 / 0.197 / 0.244 / 0.297 (p99 of under 500 samples) |
| Small x1 | `cpu-upload` | 300 x 2 | 0.237 / 0.142 / 0.182 / 0.294 (p99 of under 500 samples) |
| Small x1 | `gpu-only` | 300 x 2 | 0.212 / 0.169 / 0.240 / 0.372 (p99 of under 500 samples) |
| Small x1 | MeshLib 3.2.0.29 with normals | 6000 | 0.251 / 0.076 / 0.181 / 0.629 |
| Medium x1 | `cpu-only` | 300 x 2 | 1.98 / 1.34 / 1.79 / 2.05 (p99 of under 500 samples) |
| Medium x1 | `gpu-cpu` | 300 x 4 | 2.42 / 1.33 / 1.82 / 2.18 (p99 of under 500 samples) |
| Medium x1 | `gpu-cpu-reuse` | 300 x 4 | 1.45 / 1.05 / 1.37 / 1.84 (p99 of under 500 samples) |
| Medium x1 | `gpu-cpu-compact` | 300 x 2 | 0.882 / 0.745 / 0.865 / 0.969 (p99 of under 500 samples) |
| Medium x1 | `cpu-upload` | 300 x 2 | 3.01 / 2.60 / 3.42 / 3.77 (p99 of under 500 samples) |
| Medium x1 | `gpu-only` | 300 x 2 | 0.354 / 0.179 / 0.221 / 0.338 (p99 of under 500 samples) |
| Medium x1 | MeshLib 3.2.0.29 with normals | 4678 | 0.922 / 0.583 / 1.05 / 1.91 |
| Huge x1 | `cpu-only` | 40 x 2 | 29.2 / 26.1 / 29.3 / 31.0 (max) |
| Huge x1 | `gpu-cpu` | 40 x 4 | 15.1 / 14.9 / 18.0 / 18.4 (max) |
| Huge x1 | `gpu-cpu-reuse` | 40 x 4 | 13.4 / 11.4 / 14.0 / 14.6 (max) |
| Huge x1 | `gpu-cpu-compact` | 40 x 2 | 8.77 / 8.09 / 8.38 / 9.02 (max) |
| Huge x1 | `cpu-upload` | 40 x 2 | 48.2 / 52.9 / 61.1 / 62.0 (max) |
| Huge x1 | `gpu-only` | 40 x 2 | 3.21 / 0.721 / 0.765 / 0.864 (max) |
| Huge x1 | MeshLib 3.2.0.29 with normals | 378 | 7.52 / 7.46 / 11.0 / 15.8 (max) |
| Giant x1 | `cpu-only` | 15 x 2 | 189 / 135 / 166 / 166 (max) |
| Giant x1 | `gpu-cpu` | 15 x 4 | 131 / 67.6 / 86.9 / 86.9 (max) |
| Giant x1 | `gpu-cpu-reuse` | 15 x 4 | 62.1 / 49.7 / 63.2 / 63.2 (max) |
| Giant x1 | `gpu-cpu-compact` | 15 x 2 | 38.8 / 38.0 / 39.3 / 39.3 (max) |
| Giant x1 | `cpu-upload` | 15 x 2 | 338 / 315 / 357 / 357 (max) |
| Giant x1 | `gpu-only` | 15 x 2 | 13.0 / 3.29 / 3.40 / 3.40 (max) |
| Giant x1 | MeshLib 3.2.0.29 with normals | 145 | 36.0 / 41.3 / 48.0 / 52.5 (max) |

With the full emit Crater is behind MeshLib's sampler at every size, and the
flat `gpu-cpu-compact` emit (position, triangle, barycentric) is level with
MeshLib with normals at Giant (38.1 against 40.3 ms). Section 6 says where
the time goes.

Output agreement (`agreement/sampling-*.json`): sample counts as above; the
MeshLib cloud holds no normals with `VertNormalsMode::No` and one per point
with the default (`output_second` in the raw runner output). The point sets
are different by construction, so no positions are compared.

## 4. Offset check ("offset")

Crater: `PreparedMeshOffset::apply` / `apply_gpu`, a 0.01 surface offset
with `DiagnoseExact`: the offset mesh, and an exact decision for every
index-adjacent and every box-overlapping triangle pair (19.8 million pair
tests at Giant). No measured competitor offers an exact embedding check of
an offset surface. The nearest composition is MeshLib's: copy the mesh,
`offsetVerts(0.01)`, then `findSelfCollidingTriangles` on the result
("offset + check" below). Two side columns give context and are not
comparable operations: `offsetVerts` alone (no check at all) and
`offsetMesh` (a voxel remesh).

| Size | cpu-only | gpu-cpu | gpu-only | MeshLib 3.2.0.29 | MeshLib 3.2.0.29 offset-verts | MeshLib 3.2.0.29 offset-voxel | fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---:|---|
| Small x1 | 0.467 | 0.303 | n/a | 0.227 | 0.028 | 103 | 0.75x (behind; MeshLib) |
| Medium x1 | 4.58 | 1.26 | n/a | 3.47 | 0.323 | 115 | 2.76x (ahead; MeshLib) |
| Huge x1 | 40.4 | 6.43 | n/a | 25.4 | 3.33 | n/a | 3.94x (ahead; MeshLib) |
| Giant x1 | 192 | 28.4 | n/a | 125 | 16.9 | n/a | 4.40x (ahead; MeshLib) |

| Size | Lane or library | Samples | One-hit / median / p95 / p99 ms |
|---|---|---:|---|
| Small x1 | `cpu-only` | 500 x 2 | 0.651 / 0.467 / 0.626 / 0.668 |
| Small x1 | `gpu-cpu` | 500 x 2 | 1.75 / 0.303 / 0.367 / 0.415 |
| Small x1 | MeshLib 3.2.0.29 | 6000 | 0.646 / 0.227 / 0.319 / 0.542 |
| Small x1 | MeshLib 3.2.0.29 offset-verts | 6000 | 0.109 / 0.028 / 0.034 / 0.052 |
| Small x1 | MeshLib 3.2.0.29 offset-voxel | 28 | 198 / 103 / 149 / 154 (max) |
| Medium x1 | `cpu-only` | 500 x 2 | 4.91 / 4.58 / 6.44 / 7.18 |
| Medium x1 | `gpu-cpu` | 500 x 2 | 2.56 / 1.26 / 1.43 / 1.55 |
| Medium x1 | MeshLib 3.2.0.29 | 806 | 5.02 / 3.47 / 5.01 / 5.91 |
| Medium x1 | MeshLib 3.2.0.29 offset-verts | 6000 | 0.811 / 0.323 / 0.541 / 1.41 |
| Medium x1 | MeshLib 3.2.0.29 offset-voxel | 24 | 197 / 115 / 205 / 206 (max) |
| Huge x1 | `cpu-only` | 60 x 2 | 37.5 / 40.4 / 43.0 / 48.9 (max) |
| Huge x1 | `gpu-cpu` | 60 x 2 | 10.6 / 6.43 / 9.25 / 9.72 (max) |
| Huge x1 | MeshLib 3.2.0.29 | 118 | 29.6 / 25.4 / 28.8 / 31.6 (max) |
| Huge x1 | MeshLib 3.2.0.29 offset-verts | 890 | 4.88 / 3.33 / 3.92 / 4.17 |
| Giant x1 | `cpu-only` | 20 x 2 | 194 / 192 / 199 / 205 (max) |
| Giant x1 | `gpu-cpu` | 20 x 2 | 59.2 / 28.4 / 31.1 / 31.1 (max) |
| Giant x1 | MeshLib 3.2.0.29 | 49 | 130 / 125 / 139 / 146 (max) |
| Giant x1 | MeshLib 3.2.0.29 offset-verts | 353 | 19.6 / 16.9 / 18.9 / 20.7 (max) |

Contract differences:

- **Exactness.** Crater decides every pair with exact predicates and
  reports touching contacts; MeshLib's self-collision search is a
  floating-point triangle test (its default `touchIsIntersection = false`).
- **Normals.** MeshLib moves each vertex along its pseudonormal, Crater along
  its area-vector normal. The two offset surfaces differ by at most 2.6e-3
  (Small), 1.8e-4, 1.7e-5 and 3.8e-5 (Giant); every MeshLib vertex moved by
  0.01 within 6.2e-8.
- **Result.** Crater returns the mesh and a report (status, counts, the
  intersecting pairs with their kind); MeshLib returns the mesh and a list of
  face pairs.
- **`offsetMesh`** resamples the surface on a voxel grid: at Small it turns
  482 vertices into 136,946 (voxel 0.0123, `suggestVoxelSize` for 5 million
  voxels) in 103 ms, and 115 ms at Medium. It answers a different question
  (a new closed surface at distance 0.01) and was not run at Huge and Giant.
- **Trueform and Manifold** offer no offset. Manifold's `MinkowskiSum` with a
  ball was not measured: it is a general Minkowski sum of a non-convex solid
  (the convex Giant sum already takes 85 s in
  [GPU_MINKOWSKI_SCREEN.md](GPU_MINKOWSKI_SCREEN.md)).

Output agreement (`agreement/offset-*.json`, screen outcomes): both report
no intersection at Small, Medium and Huge (Crater `ExactlyEmbedded`, MeshLib
0 pairs), and both report intersections at Giant: Crater 1,153 exact
intersections (`NotEmbedded`), MeshLib 1,715 colliding face pairs. The
counts are of different surfaces and different tests, so they are not
expected to be equal.

Against the comparable composition Crater's GPU -> CPU lane leads from Medium
up and by 4.4x at Giant. MeshLib's `offsetVerts` alone is faster than
Crater's checked offset (16.9 against 28.4 ms at Giant); it does not check
anything.

Small and Medium come from hold h3, which overlapped a two-job compile of
this branch's own candidate build; both sides ran under it, interleaved.
Huge and Giant were measured again in hold h7 without it and are the rows
shown (h3 had 28.3 against 126 ms at Giant, h7 28.4 against 125 ms).

## 5. Mesh operations ("meshops")

Crater's screen runs three operations through
`GpuMeshCopyEngine::copy_instances_resident` and their CPU functions:
`copy` (one instance, scale (2, 0.5, 1)), `subset` (every fourth triangle in
descending order, vertices preserved) and `concat` (two instances, scale
(2, 0.5, 1) and the reflected scale (-0.5, 2, 1): the site's row). The
site's source carries normals, tangents, UVs, colours and per-triangle
materials, and every result returns both provenance maps. No competitor
carries those channels, so the screen was also run on a source with
positions and triangles only (`MESH_OPS_SCREEN_CHANNELS=positions`): that is
the competitors' contract, except that Crater still returns the provenance
maps.

Competitor operations:

- `concat`: Trueform `tf::concatenated(mesh | tag(t0), mesh | tag(t1))`;
  MeshLib copy + `transform(t0)`, copy + `transform(t1)`, `addMesh`.
  Manifold has no concatenation of overlapping solids (table above).
- `copy`: MeshLib copy + `transform`; Manifold `Transform(t0).GetMeshGL()`
  (its transform is lazy, the host mesh is the materialized result).
  Trueform has no one-input operation.
- `subset`: Trueform `tf::reindexed_by_ids`; MeshLib `cloneRegion`. Both
  compact the vertices, which Crater's GPU operation does not do (it keeps
  every source vertex; Crater's CPU has a compact subset, measured against
  Trueform in the feature matrix).

The tables below ran on the library as it was before this wave's parallel
CPU concatenation; section 7 has the same-hold A/B of the `cpu-only` lane
(concatenation at Giant: 96.2 to 43.9 ms with every channel, 43.9 to 20.3 ms
with positions only).

### Concatenation, every channel (the site's row)

| Size | cpu-only | gpu-cpu | gpu-only | Trueform 0.9.17 | MeshLib 3.2.0.29 | fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---|
| Small x1 | 0.017 | 0.287 | 0.195 | 0.020 | 0.065 | 0.07x (behind; Trueform) |
| Medium x1 | 1.08 | 1.40 | 0.187 | 0.101 | 0.631 | 0.07x (behind; Trueform) |
| Huge x1 | 17.5 | 28.4 | 5.99 | 1.29 | 10.0 | 0.05x (behind; Trueform) |
| Giant x1 | 99.2 | 131 | 7.07 | 11.6 | 56.0 | 0.09x (behind; Trueform) |

| Size | Lane or library | Samples | One-hit / median / p95 / p99 ms |
|---|---|---:|---|
| Small x1 | `cpu-only` | 500 x 2 | 0.042 / 0.017 / 0.017 / 0.021 |
| Small x1 | `gpu-cpu` | 500 x 2 | 0.349 / 0.287 / 0.385 / 0.772 |
| Small x1 | `gpu-only` | 500 x 2 | 1.13 / 0.195 / 0.234 / 0.444 |
| Small x1 | Trueform 0.9.17 | 6000 | 0.325 / 0.020 / 0.023 / 0.026 |
| Small x1 | MeshLib 3.2.0.29 | 6000 | 0.175 / 0.065 / 0.087 / 0.105 |
| Medium x1 | `cpu-only` | 300 x 2 | 1.19 / 1.08 / 1.54 / 1.86 (p99 of under 500 samples) |
| Medium x1 | `gpu-cpu` | 300 x 2 | 1.50 / 1.40 / 1.89 / 2.27 (p99 of under 500 samples) |
| Medium x1 | `gpu-only` | 300 x 2 | 1.19 / 0.187 / 0.207 / 0.250 (p99 of under 500 samples) |
| Medium x1 | Trueform 0.9.17 | 6000 | 0.905 / 0.101 / 0.125 / 0.147 |
| Medium x1 | MeshLib 3.2.0.29 | 4649 | 1.75 / 0.631 / 0.759 / 0.910 |
| Huge x1 | `cpu-only` | 40 x 2 | 18.7 / 17.5 / 23.2 / 41.8 (max) |
| Huge x1 | `gpu-cpu` | 40 x 2 | 27.4 / 28.4 / 38.1 / 41.5 (max) |
| Huge x1 | `gpu-only` | 40 x 2 | 8.44 / 5.99 / 7.20 / 7.60 (max) |
| Huge x1 | Trueform 0.9.17 | 2244 | 5.10 / 1.29 / 1.69 / 2.00 |
| Huge x1 | MeshLib 3.2.0.29 | 296 | 14.3 / 10.0 / 11.8 / 14.4 (max) |
| Giant x1 | `cpu-only` | 15 x 2 | 99.8 / 99.2 / 105 / 105 (max) |
| Giant x1 | `gpu-cpu` | 15 x 2 | 127 / 131 / 141 / 141 (max) |
| Giant x1 | `gpu-only` | 15 x 2 | 46.8 / 7.07 / 7.38 / 7.38 (max) |
| Giant x1 | Trueform 0.9.17 | 514 | 20.1 / 11.6 / 13.3 / 14.5 |
| Giant x1 | MeshLib 3.2.0.29 | 91 | 69.2 / 56.0 / 60.1 / 63.6 (max) |

### Concatenation, positions and triangles only (the competitors' contract)

| Size | cpu-only | gpu-cpu | gpu-only | Trueform 0.9.17 | MeshLib 3.2.0.29 | fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---|
| Small x1 | 0.007 | 0.209 | 0.147 | 0.020 | 0.065 | 0.09x (behind; Trueform) |
| Medium x1 | 0.332 | 0.395 | 0.141 | 0.101 | 0.631 | 0.26x (behind; Trueform) |
| Huge x1 | 8.05 | 6.24 | 0.172 | 1.29 | 10.0 | 0.21x (behind; Trueform) |
| Giant x1 | 42.5 | 33.2 | 6.47 | 11.6 | 56.0 | 0.35x (behind; Trueform) |

| Size | Lane or library | Samples | One-hit / median / p95 / p99 ms |
|---|---|---:|---|
| Small x1 | `cpu-only` | 500 x 2 | 0.020 / 0.007 / 0.012 / 0.013 |
| Small x1 | `gpu-cpu` | 500 x 2 | 0.262 / 0.209 / 0.241 / 0.266 |
| Small x1 | `gpu-only` | 500 x 2 | 1.09 / 0.147 / 0.171 / 0.202 |
| Small x1 | Trueform 0.9.17 | 6000 | 0.325 / 0.020 / 0.023 / 0.026 |
| Small x1 | MeshLib 3.2.0.29 | 6000 | 0.175 / 0.065 / 0.087 / 0.105 |
| Medium x1 | `cpu-only` | 300 x 2 | 0.423 / 0.332 / 0.557 / 0.646 (p99 of under 500 samples) |
| Medium x1 | `gpu-cpu` | 300 x 2 | 0.574 / 0.395 / 0.542 / 1.06 (p99 of under 500 samples) |
| Medium x1 | `gpu-only` | 300 x 2 | 1.02 / 0.141 / 0.157 / 0.342 (p99 of under 500 samples) |
| Medium x1 | Trueform 0.9.17 | 6000 | 0.905 / 0.101 / 0.125 / 0.147 |
| Medium x1 | MeshLib 3.2.0.29 | 4649 | 1.75 / 0.631 / 0.759 / 0.910 |
| Huge x1 | `cpu-only` | 40 x 2 | 8.34 / 8.05 / 18.9 / 19.4 (max) |
| Huge x1 | `gpu-cpu` | 40 x 2 | 6.56 / 6.24 / 13.0 / 13.7 (max) |
| Huge x1 | `gpu-only` | 40 x 2 | 1.13 / 0.172 / 0.210 / 0.253 (max) |
| Huge x1 | Trueform 0.9.17 | 2244 | 5.10 / 1.29 / 1.69 / 2.00 |
| Huge x1 | MeshLib 3.2.0.29 | 296 | 14.3 / 10.0 / 11.8 / 14.4 (max) |
| Giant x1 | `cpu-only` | 15 x 2 | 43.0 / 42.5 / 50.0 / 50.0 (max) |
| Giant x1 | `gpu-cpu` | 15 x 2 | 39.3 / 33.2 / 36.8 / 36.8 (max) |
| Giant x1 | `gpu-only` | 15 x 2 | 11.7 / 6.47 / 7.10 / 7.10 (max) |
| Giant x1 | Trueform 0.9.17 | 514 | 20.1 / 11.6 / 13.3 / 14.5 |
| Giant x1 | MeshLib 3.2.0.29 | 91 | 69.2 / 56.0 / 60.1 / 63.6 (max) |

### Copy with a transform

Every channel:

| Size | cpu-only | gpu-cpu | gpu-only | MeshLib 3.2.0.29 | Manifold 0d9abcd | fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---|
| Small x1 | 0.009 | 0.243 | 0.155 | 0.006 | 0.026 | 0.03x (behind; MeshLib) |
| Medium x1 | 0.262 | 0.633 | 0.136 | 0.056 | 2.55 | 0.09x (behind; MeshLib) |
| Huge x1 | 9.18 | 10.3 | 0.174 | 1.61 | 26.5 | 0.16x (behind; MeshLib) |
| Giant x1 | 48.6 | 57.1 | 0.652 | 8.72 | 144 | 0.15x (behind; MeshLib) |

Positions and triangles only:

| Size | cpu-only | gpu-cpu | gpu-only | MeshLib 3.2.0.29 | Manifold 0d9abcd | fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---|
| Small x1 | 0.003 | 0.222 | 0.126 | 0.006 | 0.026 | 0.03x (behind; MeshLib) |
| Medium x1 | 0.100 | 0.294 | 0.113 | 0.056 | 2.55 | 0.19x (behind; MeshLib) |
| Huge x1 | 4.22 | 3.97 | 0.153 | 1.61 | 26.5 | 0.41x (behind; MeshLib) |
| Giant x1 | 21.3 | 20.6 | 6.37 | 8.72 | 144 | 0.42x (behind; MeshLib) |

| Size | Lane or library | Samples | One-hit / median / p95 / p99 ms |
|---|---|---:|---|
| Small x1 | `cpu-only` | 500 x 2 | 0.005 / 0.003 / 0.005 / 0.007 |
| Small x1 | `gpu-cpu` | 500 x 2 | 0.213 / 0.222 / 0.281 / 0.380 |
| Small x1 | `gpu-only` | 500 x 2 | 0.763 / 0.126 / 0.186 / 0.218 |
| Small x1 | MeshLib 3.2.0.29 | 6000 | 0.036 / 0.006 / 0.009 / 0.011 |
| Small x1 | Manifold 0d9abcd | 6000 | 0.174 / 0.026 / 0.034 / 0.049 |
| Medium x1 | `cpu-only` | 300 x 2 | 0.180 / 0.100 / 0.196 / 0.248 (p99 of under 500 samples) |
| Medium x1 | `gpu-cpu` | 300 x 2 | 0.312 / 0.294 / 0.386 / 1.20 (p99 of under 500 samples) |
| Medium x1 | `gpu-only` | 300 x 2 | 0.448 / 0.113 / 0.132 / 0.147 (p99 of under 500 samples) |
| Medium x1 | MeshLib 3.2.0.29 | 6000 | 0.424 / 0.056 / 0.069 / 0.086 |
| Medium x1 | Manifold 0d9abcd | 1141 | 2.59 / 2.55 / 2.86 / 3.19 |
| Huge x1 | `cpu-only` | 40 x 2 | 3.99 / 4.22 / 6.60 / 8.74 (max) |
| Huge x1 | `gpu-cpu` | 40 x 2 | 3.87 / 3.97 / 5.73 / 6.64 (max) |
| Huge x1 | `gpu-only` | 40 x 2 | 0.679 / 0.153 / 0.191 / 0.196 (max) |
| Huge x1 | MeshLib 3.2.0.29 | 1812 | 2.23 / 1.61 / 2.05 / 2.31 |
| Huge x1 | Manifold 0d9abcd | 110 | 23.8 / 26.5 / 36.8 / 44.1 (max) |
| Giant x1 | `cpu-only` | 15 x 2 | 20.1 / 21.3 / 23.7 / 23.7 (max) |
| Giant x1 | `gpu-cpu` | 15 x 2 | 27.3 / 20.6 / 30.2 / 30.2 (max) |
| Giant x1 | `gpu-only` | 15 x 2 | 8.69 / 6.37 / 7.05 / 7.05 (max) |
| Giant x1 | MeshLib 3.2.0.29 | 680 | 12.3 / 8.72 / 10.3 / 11.1 |
| Giant x1 | Manifold 0d9abcd | 43 | 141 / 144 / 154 / 161 (max) |

### Subset

Every channel:

| Size | cpu-only | gpu-cpu | gpu-only | Trueform 0.9.17 | MeshLib 3.2.0.29 | fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---|
| Small x1 | 0.004 | 0.282 | 0.180 | 0.009 | 0.074 | 0.03x (behind; Trueform) |
| Medium x1 | 0.114 | 0.661 | 0.170 | 0.123 | 0.784 | 0.19x (behind; Trueform) |
| Huge x1 | 7.46 | 11.3 | 1.76 | 0.498 | 13.9 | 0.04x (behind; Trueform) |
| Giant x1 | 38.2 | 57.5 | 2.89 | 5.11 | 128 | 0.09x (behind; Trueform) |

Positions and triangles only:

| Size | cpu-only | gpu-cpu | gpu-only | Trueform 0.9.17 | MeshLib 3.2.0.29 | fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---|
| Small x1 | 0.003 | 0.218 | 0.135 | 0.009 | 0.074 | 0.04x (behind; Trueform) |
| Medium x1 | 0.087 | 0.319 | 0.146 | 0.123 | 0.784 | 0.39x (behind; Trueform) |
| Huge x1 | 4.64 | 2.77 | 0.536 | 0.498 | 13.9 | 0.18x (behind; Trueform) |
| Giant x1 | 23.5 | 20.1 | 7.66 | 5.11 | 128 | 0.25x (behind; Trueform) |

| Size | Lane or library | Samples | One-hit / median / p95 / p99 ms |
|---|---|---:|---|
| Small x1 | `cpu-only` | 500 x 2 | 0.007 / 0.003 / 0.003 / 0.004 |
| Small x1 | `gpu-cpu` | 500 x 2 | 0.220 / 0.218 / 0.248 / 0.265 |
| Small x1 | `gpu-only` | 500 x 2 | 0.814 / 0.135 / 0.162 / 0.185 |
| Small x1 | Trueform 0.9.17 | 6000 | 0.334 / 0.009 / 0.011 / 0.013 |
| Small x1 | MeshLib 3.2.0.29 | 6000 | 0.136 / 0.074 / 0.108 / 0.148 |
| Medium x1 | `cpu-only` | 300 x 2 | 0.132 / 0.087 / 0.312 / 0.347 (p99 of under 500 samples) |
| Medium x1 | `gpu-cpu` | 300 x 2 | 0.340 / 0.319 / 0.359 / 0.469 (p99 of under 500 samples) |
| Medium x1 | `gpu-only` | 300 x 2 | 0.504 / 0.146 / 0.172 / 0.216 (p99 of under 500 samples) |
| Medium x1 | Trueform 0.9.17 | 6000 | 0.741 / 0.123 / 0.143 / 0.171 |
| Medium x1 | MeshLib 3.2.0.29 | 3786 | 1.12 / 0.784 / 0.899 / 0.997 |
| Huge x1 | `cpu-only` | 40 x 2 | 4.32 / 4.64 / 10.7 / 11.7 (max) |
| Huge x1 | `gpu-cpu` | 40 x 2 | 2.91 / 2.77 / 2.92 / 4.74 (max) |
| Huge x1 | `gpu-only` | 40 x 2 | 1.09 / 0.536 / 0.580 / 0.740 (max) |
| Huge x1 | Trueform 0.9.17 | 5734 | 2.77 / 0.498 / 0.650 / 0.747 |
| Huge x1 | MeshLib 3.2.0.29 | 211 | 15.2 / 13.9 / 16.8 / 19.3 (max) |
| Giant x1 | `cpu-only` | 15 x 2 | 21.7 / 23.5 / 26.0 / 26.0 (max) |
| Giant x1 | `gpu-cpu` | 15 x 2 | 20.2 / 20.1 / 22.2 / 22.2 (max) |
| Giant x1 | `gpu-only` | 15 x 2 | 21.5 / 7.66 / 8.80 / 8.80 (max) |
| Giant x1 | Trueform 0.9.17 | 1163 | 9.28 / 5.11 / 6.06 / 6.60 |
| Giant x1 | MeshLib 3.2.0.29 | 49 | 132 / 128 / 151 / 166 (max) |

Contract differences:

- **Channels.** Trueform and Manifold move positions and triangles; MeshLib
  moves positions and its half-edge topology. Crater's site row also
  transforms normals and tangents and copies UVs, colours and materials (72
  bytes per vertex against 12).
- **Provenance.** Crater returns the vertex and triangle source maps of
  every output element (8 bytes per element) in all its lanes; no
  competitor does.
- **Winding of the reflected instance.** Crater (default), Trueform and
  MeshLib keep it; Manifold reverses it.
- **Subset indexing.** Competitors compact the vertices; Crater's screen
  keeps them.
- **Timed harness work.** Before this wave the screen converted both
  provenance maps into comparison tuples inside every lane's clock. The
  screen now keeps the library's own result in the clock and converts only
  the checked last call, so these numbers are lower than those in
  [GPU_MESH_OPS_THREE_LANES.md](GPU_MESH_OPS_THREE_LANES.md) for that reason
  alone.

Output agreement (`agreement/meshops-*.json`):

| Operation | Library | Small | Medium | Huge | Giant |
|---|---|---|---|---|---|
| concat | Trueform | identical arrays | identical arrays | identical arrays | identical arrays |
| concat | MeshLib | identical arrays | identical arrays | identical arrays | identical arrays |
| copy | MeshLib | identical arrays | identical arrays | identical arrays | identical arrays |
| copy | Manifold | same oriented triangles | same oriented triangles | same oriented triangles | same oriented triangles |
| subset | Trueform | same oriented triangles (474 / 482 vertices) | same oriented triangles (15,162 / 15,202 vertices) | same oriented triangles (261,506 / 261,634 vertices) | same oriented triangles (1,325,666 / 1,325,954 vertices) |
| subset | MeshLib | same oriented triangles (474 / 482 vertices) | same oriented triangles (15,162 / 15,202 vertices) | same oriented triangles (261,506 / 261,634 vertices) | same oriented triangles (1,325,666 / 1,325,954 vertices) |

"Identical arrays": the competitor's positions and triangle indices equal Crater's CPU result bit for bit, in the same order. "Same oriented triangles": the same set of triangles as position-bit triples with the same orientation; the arrays differ in order or in the vertices kept (the subsets drop the unused vertices; competitor / Crater vertex counts in brackets).

## 6. Where Crater is behind at Giant, and where the time goes

### Mesh operations: behind at every size in GPU -> CPU

The fastest competitor is Trueform for concatenation and subset and MeshLib
for the copy. Crater's GPU -> CPU lane is behind all of them at Giant, with
every channel and with positions only; its resident lane is ahead
(concatenation 7.1 ms against Trueform's 11.6 ms at Giant, 0.17 against
1.29 ms at Huge on the positions-only source).

Accounting of the Giant concatenation (hold h4). The transfer is the bytes
read back at the host link's measured 3.3 GB/s; the remainder is what is
left. This is an accounting from lane differences and byte counts, not a
traced profile.

| Giant x1 concatenation | Every channel | Positions only |
|---|---:|---:|
| `gpu-cpu` median | 131 ms | 33.2 ms |
| GPU compute to the fence (`gpu-only`) | 7.1 ms | 6.5 ms |
| Bytes read back | 190.9 MB (72 B per vertex) | 42.4 MB (16 B per vertex) |
| Transfer at 3.3 GB/s | 57.9 ms | 12.9 ms |
| Remainder: host decode into the `Mesh`, derived indices, materials and provenance | about 66 ms | about 14 ms |
| Trueform `tf::concatenated` (95.4 MB written) | 11.6 ms | 11.6 ms |
| Crater `cpu-only`, before / after this wave's parallel append | 96.2 / 43.9 ms | 43.9 / 20.3 ms |

No small change closes this lane: with positions only, the transfer alone
(12.9 ms) is longer than Trueform's whole operation (11.6 ms), and the
operation's output is as large as its work. The CPU lane was sequential; it
is now parallel for large instances (section 7) and 2.2x faster, which puts
it ahead of the GPU -> CPU lane but still 1.75x behind Trueform with positions
only.

Proposals, larger than this wave:

1. **Emit to the host from the parallel CPU kernel** while the GPU keeps the
   resident copy. A host-facing copy, subset or merge is bound by memory, and
   the host link on this machine is slower than memory. With this wave's CPU
   path that lane would be 20 ms (positions only) and 44 ms (every channel) at
   Giant instead of 33 and 131 ms.
2. **Close the rest against Trueform on the CPU**: reuse the output storage
   between calls (each call allocates and faults in 160 to 320 MB; Trueform's
   allocator keeps its pages); return provenance as ranges instead of 8 bytes
   per element (64 MB of the 159 MB written at Giant with positions only); one
   pass per instance instead of one per channel.
3. **Every-channel GPU -> CPU**: UVs and colours are unchanged copies of the
   source, 24 of the 72 bytes per vertex; derive them on the host like the
   indices (about 19 ms of transfer at Giant).
4. **Parallel preserve-indexing subset** on the CPU: 23.5 ms at Giant against
   Trueform's 5.1 ms compact subset; it is the remaining sequential path
   (unchanged by the A/B: 0.95x to 1.03x).
5. On the positions-only source the resident lane sits at 6.4 to 7.7 ms in
   all three operations at Giant, where the every-channel copy takes 0.65 ms.
   Not investigated here.

Against the other two libraries the positions-only GPU -> CPU lane is ahead at
Giant: 1.7x MeshLib's concatenation (33.2 against 56.0 ms), 6.4x its subset
(20.1 against 128 ms) and 7x Manifold's copy (20.6 against 144 ms).

### Surface sampling: the bytes over the host link decide

Crater's emits differ in what they return per sample, and the bytes over
the host link set their time at Giant (2,651,904 samples, hold h8):

| Emit | Per sample over the link | Bytes | Transfer at 3.3 GB/s | Median | MeshLib without normals (30.3 ms) | MeshLib with normals (40.3 ms) |
|---|---|---:|---:|---:|---:|---:|
| `gpu-only` (resident) | none | 0 | 0 | 3.2 ms | 9.4x ahead | 12.5x ahead |
| `gpu-cpu-reuse` (full sample sets) | 20 B selection + 12 B position, then the host rebuild | 84.9 MB | 25.7 ms | 52.7 ms | not like for like | 0.76x |
| `gpu-cpu-compact` (position, triangle, barycentric) | 12 B + 28 B | 106.1 MB | 32.1 ms | 38.1 ms | not like for like | 1.06x |
| `gpu-cpu-positions` | 12 B | 31.8 MB | 9.6 ms | 13.9 ms | 2.18x ahead | not like for like |

The positions emit is the like-for-like output for MeshLib without normals
and leads it by about 2x at Giant and Huge (2.96 against 5.68 ms). The full
emit is behind MeshLib with normals because it carries the provenance of
every sample over the link and rebuilds the sample structs on the host; a
positions-and-normals emit (24 B per sample) would be the like-for-like lane
for that row and does not exist yet.

### Small and Medium

The scoreboard counts Giant. Below it the GPU round trip (about 0.13 to
0.3 ms) decides:

- radius outliers: behind MeshLib at Small (0.130 against 0.060 ms); Crater's
  `cpu-only` lane (0.038 ms) is ahead of it;
- voxels: behind at Small and Medium (0.238 against 0.011 ms, 0.535 against
  0.210 ms); `cpu-only` is level at Small (0.012 ms) and behind at Medium
  (0.80 ms; it also builds the centroids and groups);
- offset: behind at Small (0.303 against 0.227 ms);
- sampling, positions emit: see the Small and Medium rows of section 3.

## 7. Changes kept in this wave

Two library changes were kept, each on a same-hold interleaved A/B with
bit-identical output. Nothing was tried and rejected.

### Positions-only sample emit (`3e44c49b`, slices fixed after review)

`GpuResidentSurfaceSamples::download_positions_into` and
`download_group_positions_into` read back the resident position channel alone
through the compact emit's pipelined ring. No shader changed. Positions equal
the CPU's `position` bit for bit and keep its order; the provenance stays
resident. `sampling-gpu-screen` gained the `gpu-cpu-positions` lane and
`SAMPLING_SCREEN_LANES`.

The measured table is in section 3 (rerun, hold h8): 13.9 ms at Giant against
38.1 ms for the compact emit, 52.7 ms for the full sample sets and 30.3 ms
for MeshLib without normals.

**Slice size (review finding).** As first committed the emit filled a ring
slot with positions: 436,906 samples, 5.24 MB per slice. The reviewer found
it bimodal at Huge: that first slice takes about 2.3 ms, just past the 2 ms
completion spin, so a call could fall into the blocking wait (7.75 ms in
hold h6, 3.1 ms in the reviewer's hold with the same binary). The emit now
uses the 131,072-sample slices of the other emits (1.5 MB each). Same-hold
A/B, order old, new (every lane), new, old; each median is one lane-order
round:

| Case | Samples per round | 436,906-sample slices (df83184b), round medians ms | 131,072-sample slices, round medians ms | Before / after | Speedup | Worst p95 before / after ms |
|---|---:|---|---|---|---:|---|
| Small x1 | 300 | 0.169, 0.155, 0.156, 0.167 | 0.173, 0.168, 0.155, 0.167 | 0.162 / 0.166 | 0.98x | 0.207 / 0.202 |
| Medium x1 | 300 | 0.309, 0.304, 0.310, 0.302 | 0.330, 0.329, 0.307, 0.302 | 0.306 / 0.317 | 0.97x | 0.328 / 0.353 |
| Huge x1 | 40 | 2.962, 2.987, 3.045, 3.086 | 2.946, 2.978, 2.859, 2.876 | 3.020 / 2.915 | 1.04x | 3.215 / 3.096 |
| Giant x1 | 15 | 14.66, 14.57, 14.51, 14.53 | 13.92, 13.84, 13.75, 13.79 | 14.57 / 13.82 | 1.05x | 14.84 / 14.11 |

The slow mode did not occur for either build in this hold, so the A/B shows
only that the smaller slices are not slower (4 to 5 % faster in every round
pair at Giant); the reason for the change is the mechanism above. Positions
are bit-identical to the CPU in every run of both builds (the screen checks
them after the timed calls).

Exactness: the integration test
`position_emit_matches_cpu_across_chunks_groups_and_reuse` covers 701
chunks, several slices per chunk (more than the ring), groups with uploaded
and empty members, reuse of the output and the other emits after it.
`gpu_surface_sampling`: 7 passed with adapter limits and 7 passed with
`CRATER_GPU_LIMITS=webgpu-default` on the fixed build (hold h8,
`raw/h8-sampling-fix/test-gpu-surface-sampling-*.json`). Both wasm32 checks
(`boolcompute --features gpu` and `crater-wasm`) are green in a target
directory used by this worktree only.

### Parallel CPU concatenation (`9e5b5e8d`)

`concatenate_mesh_instances` appended each instance in one sequential loop.
Instances with at least 131,072 vertices plus triangles are now written in
parallel chunks, one pass per channel, into the reserved capacity: the same
arithmetic per element, the same order, the same first error. Small and
Medium stay on the sequential loop, so they are unchanged by construction.

Same-hold A/B of the screen's `cpu-only` lane (16 threads). The two builds
alternate and the order is reversed in the second half: candidate, base on
the every-channel source, base, candidate, candidate, base on the
positions-only source, then base, candidate on every channel again. Giant
ran in hold h4, which ended before the last three runs; Huge ran in holds
h6 (first three runs) and h7 (all eight). Each median is one lane-order
round of one run:

| Source | Case | Operation | Samples per round | Base medians ms | Candidate medians ms | Base mean / candidate mean | Speedup | Worst p95 base / candidate ms | CPU result hash |
|---|---|---|---:|---|---|---|---:|---|---|
| every channel | Huge x1 | concat | 40 | 21.0, 26.2, 19.5, 19.5, 20.3, 26.8 | 10.7, 10.8, 10.1, 10.5, 12.6, 12.5 | 22.2 / 11.2 | 1.98x | 35.5 / 18.2 | identical in all runs (f2342d19bde63bdb) |
| every channel | Huge x1 | copy | 40 | 13.5, 13.8, 12.9, 13.0, 13.7, 13.5 | 6.740, 5.990, 5.974, 5.870, 6.149, 6.017 | 13.4 / 6.123 | 2.19x | 19.3 / 11.3 | identical in all runs (24b9a1b42970e538) |
| every channel | Huge x1 | subset | 40 | 9.541, 10.0, 9.056, 10.2, 9.298, 9.127 | 9.752, 9.271, 10.1, 9.546, 10.3, 9.777 | 9.532 / 9.793 | 0.97x | 15.5 / 13.8 | identical in all runs (4792d7948a8a9ce6) |
| every channel | Giant x1 | concat | 15 | 93.6, 98.8 | 41.5, 46.2 | 96.2 / 43.9 | 2.19x | 106.6 / 50.2 | identical in all runs (171ead87f77c1bda) |
| every channel | Giant x1 | copy | 15 | 47.8, 47.9 | 22.9, 21.3 | 47.8 / 22.1 | 2.17x | 50.2 / 23.6 | identical in all runs (50ad69822a8ec867) |
| every channel | Giant x1 | subset | 15 | 39.8, 39.8 | 38.3, 40.3 | 39.8 / 39.3 | 1.01x | 43.3 / 43.5 | identical in all runs (a86044c778b900e0) |
| positions only | Huge x1 | concat | 40 | 8.399, 8.151, 8.212, 8.537, 8.775, 8.830 | 4.870, 4.777, 4.910, 5.020 | 8.484 / 4.894 | 1.73x | 10.2 / 5.666 | identical in all runs (a0da3ccc8612b97b) |
| positions only | Huge x1 | copy | 40 | 5.048, 4.996, 3.923, 5.292, 5.806, 6.088 | 2.306, 2.439, 2.281, 2.679 | 5.192 / 2.426 | 2.14x | 9.888 / 3.048 | identical in all runs (ec022cd4f1c3590c) |
| positions only | Huge x1 | subset | 40 | 4.939, 4.725, 6.085, 5.880, 6.127, 6.110 | 5.196, 5.534, 5.773, 5.851 | 5.644 / 5.588 | 1.01x | 6.653 / 6.770 | identical in all runs (990ff859d3a03d4b) |
| positions only | Giant x1 | concat | 15 | 42.5, 45.3 | 20.9, 21.6, 19.3, 19.5 | 43.9 / 20.3 | 2.16x | 48.6 / 24.1 | identical in all runs (d071217881620566) |
| positions only | Giant x1 | copy | 15 | 21.9, 21.8 | 9.606, 9.661, 9.346, 10.6 | 21.8 / 9.798 | 2.23x | 25.5 / 12.1 | identical in all runs (70250c00a0c9e7d4) |
| positions only | Giant x1 | subset | 15 | 24.4, 22.4 | 24.0, 25.0, 25.7, 24.4 | 23.4 / 24.8 | 0.95x | 26.5 / 30.2 | identical in all runs (a886e05a1bf23c80) |

Concatenation and copy are 1.7x to 2.2x faster; the subset is another code
path and is unchanged (0.95x to 1.03x, noise). The FNV-1a hash of every
array of the CPU result (positions, triangles, channels, materials, both
provenance maps) is identical in every run of both builds.

Tests: `parallel_concatenation_matches_the_serial_path_bit_for_bit` (a
general and a reflected transform, with and without channels, against the
same call on a one-thread pool) and
`parallel_concatenation_reports_the_serial_first_error`;
`mesh_subset_concatenate`: 12 passed, 1 ignored (the manual timing test).
Both wasm32 checks green. The commit message quotes the Huge figures of
hold h6 alone (2.19x); the table pools h6 and h7. After review the parallel
path also asserts in debug builds that the caller reserved the appended
elements.

### Measurement harness

- `mesh-ops-gpu-screen` (`8729f05a`, `0a0e9559`):
  `MESH_OPS_SCREEN_CHANNELS=positions`, `MESH_OPS_SCREEN_LANES`, the
  provenance conversion moved out of the clock, and an FNV-1a hash of the CPU
  result in the output.
- Not run: the workspace test suite and the D3D12 tests (no shader or GPU
  kernel changed; the sampling emit reuses the existing copy path).

## Raw results

`benchmarks/results/2026-11-15-windows-w15-coverage-points/`:

- `raw/<hold>/`: every screen and runner output (the competitor outputs hold
  every sample), `hold.log` with the lock times, load readings and job
  durations;
- `results.json`, `tables.md`: the statistics above, from
  `scripts/summarize.py`;
- `agreement/`: the output-agreement checks (`scripts/crater/w15-agreement.rs`);
- `ab-*.{json,md}`: the same-hold A/B evidence;
- `scripts/`: runner sources, the hold scripts, the build scripts and
  `build-info.json` (binary and fixture hashes).

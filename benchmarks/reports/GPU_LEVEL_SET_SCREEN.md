# GPU-resident level-set extraction vs CPU and MeshLib (2026-11-07)

`GpuPreparedLevelSet` (`crates/crater/src/gpu_level_set.rs`,
`shaders/gpu_level_set.wgsl`) extracts isosurfaces of a dense
`PreparedLevelSet` field on the GPU with **exactly** the result of
`PreparedLevelSet::extract`: the same f32 vertex bits in the same
(first-occurrence) order, the same triangles, extraction counts, errors and
`TopologyReport` (including the f64 signed volume bits).

```rust
let kernels = device.level_set_kernels()?;          // compile once per device
let mut gpu = kernels.prepare(prepared_cpu_field)?; // upload the f64 samples once
let mut resident = gpu.extract_resident(options)?;  // one submission
let counts = resident.wait_retain().await?;         // fence + 64-byte counter read
resident.vertex_buffer();  resident.triangle_buffer(); // packed f32 xyz / u32 triples
let mesh = resident.download().await?;              // GPU->CPU emit: LevelSetMesh
// Several fields in ONE submission; the download streams in chunks:
let residents = GpuPreparedLevelSet::extract_resident_group(fields.iter_mut(), options)?;
let meshes = GpuResidentLevelSet::download_all(residents).await?;
```

## How it stays exact

The CPU path meshes Freudenthal six-tetrahedra cells in z/y/x order,
creating a vertex the first time a crossing lattice edge is met (hash map)
and orienting each triangle with an f64 test. The GPU reproduces it:

1. **Classify** every sample against the isovalue with an exact binary64
   comparison of the uploaded f64 bits (bit-packed signs).
2. **Count / scan / compact**: per cell the active flag, the crossing edges
   it *owns* (a crossing edge belongs to the lowest cell containing it, which
   is exactly where the CPU first meets it), its triangles and mixed
   tetrahedra; GPU prefix scans give each active cell its vertex and
   triangle base, so the CPU's vertex and triangle order follow.
3. **Emit**, one thread per vertex and per triangle: the interpolation
   (scale normalisation, crossing fraction, 0.5% margin clamp), lerp, world
   mapping, `as f32` rounding, the outward vector (including division by the
   corner count) and the orientation test run as **integer IEEE-754
   binary64 arithmetic** (round to nearest even, gradual underflow): WGSL
   has no f64, and integer code cannot be reassociated by the driver.
   The orientation test is first evaluated in f32 with a running absolute
   error bound (inputs truncated to f32, every f32 operation's rounding)
   plus a bound on the CPU's own f64 rounding of the same expression, with
   a further 4× margin on the f32 part. When |value| exceeds that bound,
   the CPU's f64 value has the same sign, and the f32 sign is used.
   Otherwise the binary64 test runs. Underflow, overflow and NaN all fall
   back.
4. **Topology report**: no Freudenthal extraction has non-manifold edges or
   unreferenced vertices; boundary edges are mixed tetrahedron faces on the
   grid boundary; orientation conflicts are counted per shared face segment
   and quad diagonal from the written triangles; degenerate triangles run
   `triangle_is_degenerate_coordinates` in binary64 on the GPU, after an
   f32 screen. That screen certifies "not degenerate" when the scaled
   normal satisfies |n|² > 1e-6·longest², a 10⁶ margin over the 1e-12
   threshold. Only the signed volume (a sequential f64 sum) is finished on
   the CPU at download, in the CPU's triangle order. An exact,
   order-independent GPU sum would give the correctly rounded total, not
   the CPU's sequentially rounded one, so it stays on the host.
6. **Download**: vertices are already shared (indexed output, no weld
   needed). The download streams in chunks of up to 3 MiB, each its own
   submission (a small member's parts share one chunk, round 5 below),
   so the host copies chunk k in parallel and adds its volume terms while
   chunk k+1 is still crossing the bus. A `pack_triangles` pass stores
   each 64-triangle block as a u32 base plus three u16 offsets per
   triangle, halving the triangle bytes. If any block spans 16 bits or
   more, the download uses the plain indices. Each chunk's wait ends as
   soon as its own mapping callback fires (later chunks keep the queue
   busy). The host output is pre-faulted, at the last download's size, on
   other threads while the GPU extracts. In a group, every member but the
   last sums its signed volume on its own thread (round 3 below). A large
   last member streams in 768 KiB slices: its vertex and triangle slices
   alternate, and the unpack, the volume terms and the sequential sum
   advance as each slice lands (round 4 below).
5. **Errors**: NoSurface is decided from the inside count; any count or
   workspace limit failure, or a non-finite f32 coordinate, returns the CPU
   path's own error (`PreparedLevelSet::extract` is run for it).

Output buffers grow on demand: an extraction that outgrows them reruns only
its emit passes. `tests/gpu_level_set.rs` asserts bit equality with the CPU
on spheres and ellipsoids (32/64 cells), noisy small-integer fields with
exact-isovalue samples on anisotropic grids (2³ to 48³), sample magnitudes
from 1e-310 to 7e250, translated/tiny/huge bounds, open plane sheets, all
error and limit cases, capacity growth and grouped extraction (mixed
streaming and chunked members included), noise
slices wider than u16 (the plain-index fallback), plus a 129³ resident
check. The screen re-checks the last call of every GPU lane
against the CPU result.

## CPU lane: cell-ownership lattice and block skipping; gpu-cpu host route (wave 16, 2026-11-17)

Branch `gpu-w16/segmentation-levelset-cpu`, base `8e6a1a27`. Raw JSON, hold
specs, logs and scripts:
results/2026-11-17-windows-w16-seglevel-cpu (`results/2026-11-17-windows-w16-seglevel-cpu/`).
The competitor is MeshLib 3.2.0.29 (`meshlib32_features level-set`,
`marchingCubesAsTriMesh` on the same f32 volumes, in the same holds).
MeshLib is the only competitor in this harness with a dense level set:
Trueform has none, and Manifold's `LevelSet` is not measured. The contract
difference of wave 15 still holds: Crater emits 3.0× MeshLib's triangles
(Freudenthal tetrahedra) and returns a topology report and the f64 signed
volume with every mesh.

**Result.** `cpu-only` now leads MeshLib at Huge (1.43× x1, 1.58× x10) and
Giant (3.11× x1, 2.98× x10). It is 4.4–5.8× faster than the base at every
size. Small and Medium remain behind (0.52× and 0.78× x1), even though each
emitted triangle costs Crater less there (Small 22 ns against 35 ns,
Medium 12 ns against 29 ns): the cause is the 3× output. `gpu-cpu` now
takes the faster of two routes, labelled `gpu_cpu_route` in the screen's
JSON. Small fields go to the CPU, large ones to the GPU (see "Route" below).

**Changes** (`crates/crater/src/level_set/lattice.rs`; output bit-identical to
the frozen `extract_reference`):

- **Cell ownership replaces the crossing hash map and the slab halos.** The
  reference creates a vertex the first time it meets a crossing lattice
  edge. That is always in the edge's lowest containing cell (its owner),
  and inside the owner in a fixed edge order. So:
  - a vertex's index is the prefix of owned crossings before its owner,
    plus its rank in the owner;
  - a cell's triangles follow every earlier cell's triangles.

  Both passes run over cell layers in parallel. There is no hash map, no
  halo replay and no renumbering.
- **Block skipping.** `CellBlocks` is built at preparation and holds the
  min/max of each 4×4×4-cell block's 125 samples. It adds 16 bytes per
  block, charged to the preparation workspace. This is a small contract
  change: a `max_workspace_bytes` set exactly to the sample bytes (which
  passed before) now fails preparation with `WorkspaceLimitExceeded`
  (9³ samples: 5,960 required against 5,832 bytes). Pass 1 skips every block
  whose samples all lie on one side of the isovalue (the same `<` test as
  the reference). A straddling block reads its sample signs once into a
  128-bit mask, and that mask gives the corner masks of its 64 cells. One
  task covers each block layer.
- **Pass 2.** Each mixed cell:
  - interpolates its crossing edges (the reference's expressions, so the
    same bits);
  - writes its owned vertices at their final indices;
  - finds the indices of its other crossing edges in their owner cells
    (at most one row, layer or column back);
  - replays a per-corner-mask program of triangles and per-tetrahedron
    orientation tests.

  Layers are taken in order from a shared counter. Each finished layer
  hands its signed-volume terms to an ordered summer, so the triangle-order
  f64 sum trails the emission instead of following it.
- **Topology report from the structure**, as on the GPU:
  - no vertex is unreferenced and no edge is non-manifold;
  - the boundary edges are the mixed tetrahedron faces on the grid boundary;
  - orientation conflicts are zero when no triangle deviates from its
    mask's generic orientation. If any triangle deviates, the bucketed
    report counts the conflicts.

  A new test checks every sign pattern of two adjacent cells (four grid
  shapes, generic, random, zero and extreme magnitudes) against the
  reference.
- **Degenerate-triangle screen.** When the unsorted f64 normal is far above
  the exact test's threshold (|n|² > 1e-6·L⁴), the triangle is not
  degenerate. Every other triangle runs the exact
  `triangle_is_degenerate_coordinates`.
- **Fallback unchanged.** Any limit, error or non-finite coordinate runs the
  reference, which reports it exactly.

**Exactness.**

- `tests/mesh_level_set.rs` (16 tests) passes in release and debug
  (debug_asserts on). It includes:
  - the two-cell exhaustive test;
  - a 70×41×57 field extracted in rayon pools of 1, 2, 7 and 32 threads.
- Hash probes (`level-set-gpu-screen hash SCALE 2`, FNV over vertex bits,
  triangles, report, volume bits and counts) at `RAYON_NUM_THREADS` 1, 2,
  7 and 32 give the same hash as `extract_reference` for both members at
  every size, Small to Giant (`raw/hash/`).
- Independent review probe (not committed): 4,400 adversarial cases
  (22 grid shapes from 2×2×2 to 257×9×9, block-boundary and non-cubic
  dimensions; ten field families: signs with exact zeros, quantized
  integers with isovalues equal to sample values, ±0 / subnormal /
  ±1e300 / ±f64::MAX magnitudes, single-sample bubbles on block corners,
  blocks whose maximum or minimum equals the isovalue, an axis plane
  through a sample layer, skewed magnitudes; six bounds including
  f32-overflowing, 1e-30 and 1e7-offset boxes; ten isovalues per field) and
  164 limit cases (vertex, triangle and workspace limits at the reference's
  counts ±1 and around its peaks). Each was extracted in rayon pools of 1,
  2, 7 and 32 threads: mesh, fingerprint, report (volume bits) and counts,
  or the error, equal `extract_reference` in every case (3,786 meshes, 778
  errors), in release and in release with debug assertions and overflow
  checks. Non-finite samples cannot reach the extraction: preparation
  rejects them (`NonFiniteSample`).
- Review fix: after the parallel layers finish, the volume summer drains
  any finished layers still unsummed. The try_lock hand-off alone relies on
  an ordering between a failed `try_lock` and the holder's last look that
  the Rust memory model does not promise (x86 and ARMv8 give it in
  practice); without the drain a missed hand-off would have left the
  report's `signed_volume` short in release builds.
- Every GPU lane's last call is still checked against the CPU result.
- `tests/gpu_level_set.rs` adds `download_group_routes_match_the_cpu`: both
  routes, groups below and above the cutoff, and the empty group.

**gpu-cpu host route.** `GpuPreparedLevelSet::extract_download_group` is the
GPU->CPU emit. It returns `extract_resident_group` + `download_all`, or,
when the group is small enough, `PreparedLevelSet::extract` for each field:
the same values and errors.

- **Cutoff:** `LEVEL_SET_HOST_ROUTE_CELLS_PER_THREAD` = 2^16 cells per rayon
  thread, counted over the whole group. On this 32-thread host that is
  2,097,152 cells, which Huge x1 (128³ cells) just fits. On wasm32 without
  threads it is 65,536, so Small only.
- **Overrides:**
  - `CRATER_LEVEL_SET_HOST_EMIT_MAX_CELLS` overrides the cutoff (native;
    `0` turns the route off);
  - `set_host_emit_route(false)` turns it off per field;
  - `host_emit_route_group` reports the choice.

  The variable is a route switch only: both routes return the same meshes,
  reports and errors, so it changes speed, never an output. It is read by
  release builds (native only, not behind the `screen` feature), like
  `CRATER_HOST_EMIT_CPU_MAX_TRIANGLES`. The cutoff depends on rayon's thread
  count, so the same group can take different routes on different hosts;
  the result is the same either way. The CPU route extracts the members one
  after another (each `extract` is parallel inside), so it holds no more
  memory than the GPU route's host output.
- The resident (`gpu-only`) calls always run on the GPU.
- Review fix (`gpu-w16/segmentation-levelset-cpu-review`): the CPU route
  first runs the GPU route's group checks in the same order (device, foreign
  group member, every member's options), then extracts. Before the fix, a
  group whose member 0 had no surface and whose member 1 exceeded
  `max_grid_samples` returned `NoSurface` on the CPU route and
  `CountLimitExceeded` on the GPU route. `download_group_routes_fail_alike`
  in `tests/gpu_level_set.rs` covers it. Segmentation's host route got the
  same device and group-member checks.

Route crossover on this host, gpu-cpu medians in ms (CPU route against GPU
route, same holds):

| Case | Cells (group) | CPU route | GPU route | Default |
|---|---|---|---|---|
| Small x1 | 32,768 | **0.252** | 0.463 | CPU |
| Small x10 | 327,680 | **2.69** | 3.22 (base) | CPU |
| Medium x1 | 262,144 | **0.669** | 0.905 | CPU |
| Medium x10 | 2,621,440 | 5.42 (`cpu-only`) | **4.67–5.02** | GPU |
| Huge x1 | 2,097,152 | **1.82** | 2.34 | CPU |
| Huge x10 | 20,971,520 | 18.15 (`cpu-only`) | **14.65** | GPU |
| Giant x1 | 16,581,375 | **5.46** | 6.46 | GPU |
| Giant x10 | 165,813,750 | 57.6 (`cpu-only`) | **46.1** | GPU |

The final build's labels (`ls-route`, `gpu_cpu_route`, one process per
case) confirm this split: CPU at Small x1, Small x10, Medium x1 and Huge
x1; GPU at Medium x10, Huge x10 and Giant x1. That hold ran on a fully
loaded host (30-s CPU mean 99%), so only its labels are used, not its
times.

Giant x1 is the one case where the default route is not the faster one on
this host: the CPU route would be 15% faster. The cutoff follows the thread
count rather than this one host. With fewer cores the CPU extraction of a
255³ field slows roughly in proportion, while the GPU route does not. Small
x1 `gpu-cpu` (0.252 ms) and `gpu-only` (0.271 ms) are level within noise:
the routed GPU->CPU call is a CPU call, and the GPU preview still pays a
submit and fence.

**x1, same holds** (`ls-x1-a-1`/`-2` and `ls-x1-g-1`/`-2`). MeshLib, base
and new alternate, in both lane orders, with four processes per build. Each
cell gives the median of the round medians and the worst round p95. ML/x is
MeshLib's median divided by the lane's, so above 1 means faster than
MeshLib. Rows marked "route" force the gpu-cpu strategy with the
environment override. "(default)" is the route the final cutoff picks.

| Size | Lane | Build | One-hit ms | med / p95 ms | n per round x rounds | ML/x |
|---|---|---|---|---|---|---|
| Small x1 | MeshLib 3.2.0.29 | - | 2.47 | 0.1307 / 0.2972 | 500 x 4 | 1 |
| Small x1 | `cpu-only` (CPU) | base | 1.109 | 1.102 / 1.421 | 500 x 8 | 0.12x |
| Small x1 | `cpu-only` (CPU) | **new** | 0.46 | 0.2502 / 0.3921 | 500 x 8 | 0.52x |
| Small x1 | `gpu-cpu` (GPU->CPU) | base (GPU) | 0.5429 | 0.4708 / 0.6046 | 500 x 8 | 0.28x |
| Small x1 | `gpu-cpu` (GPU->CPU) | **new, CPU route** (default) | 0.4742 | 0.2517 / 0.3471 | 500 x 8 | 0.52x |
| Small x1 | `gpu-cpu` (GPU->CPU) | new, GPU route | 1.631 | 0.4631 / 0.6827 | 500 x 8 | 0.28x |
| Small x1 | `gpu-only` (GPU preview) | base | 4.459 | 0.2682 / 0.4056 | 500 x 8 | 0.49x |
| Small x1 | `gpu-only` (GPU preview) | **new** | 2.613 | 0.2706 / 0.3269 | 500 x 8 | 0.48x |
| Medium x1 | MeshLib 3.2.0.29 | - | 5.032 | 0.429 / 0.944 | 500 x 4 | 1 |
| Medium x1 | `cpu-only` (CPU) | base | 3.838 | 3.227 / 6.986 | 500 x 8 | 0.13x |
| Medium x1 | `cpu-only` (CPU) | **new** | 0.6413 | 0.5534 / 0.9924 | 500 x 8 | 0.78x |
| Medium x1 | `gpu-cpu` (GPU->CPU) | base (GPU) | 1.345 | 0.8879 / 1.534 | 500 x 8 | 0.48x |
| Medium x1 | `gpu-cpu` (GPU->CPU) | new, GPU route | 1.063 | 0.9051 / 1.535 | 500 x 8 | 0.47x |
| Medium x1 | `gpu-cpu` (GPU->CPU) | **new, CPU route** (default) | 0.7611 | 0.6687 / 1.421 | 500 x 8 | 0.64x |
| Medium x1 | `gpu-only` (GPU preview) | base | 1.529 | 0.2847 / 0.4139 | 500 x 8 | **1.51x** |
| Medium x1 | `gpu-only` (GPU preview) | **new** | 1.447 | 0.2772 / 0.4513 | 500 x 8 | **1.55x** |
| Huge x1 | MeshLib 3.2.0.29 | - | 6.182 | 2.501 / 3.543 | 500 x 4 | 1 |
| Huge x1 | `cpu-only` (CPU) | base | 10.98 | 8.911 / 12.66 | 300 x 6 | 0.28x |
| Huge x1 | `cpu-only` (CPU) | **new** | 1.982 | 1.752 / 2.386 | 300 x 6 | **1.43x** |
| Huge x1 | `gpu-cpu` (GPU->CPU) | base (GPU) | 2.236 | 2.289 / 2.81 | 300 x 6 | **1.09x** |
| Huge x1 | `gpu-cpu` (GPU->CPU) | new, GPU route | 2.149 | 2.343 / 3.066 | 300 x 6 | **1.07x** |
| Huge x1 | `gpu-cpu` (GPU->CPU) | **new, CPU route** (default) | 1.864 | 1.822 / 2.739 | 300 x 8 | **1.37x** |
| Huge x1 | `gpu-only` (GPU preview) | base | 3.115 | 0.3821 / 0.4533 | 300 x 6 | **6.55x** |
| Huge x1 | `gpu-only` (GPU preview) | **new** | 1.417 | 0.3923 / 0.4933 | 300 x 6 | **6.37x** |
| Giant x1 | MeshLib 3.2.0.29 | - | 19.33 | 16.9 / 19.34 | 100 x 4 | 1 |
| Giant x1 | `cpu-only` (CPU) | base | 35.75 | 26.21 / 35.16 | 200 x 8 | 0.64x |
| Giant x1 | `cpu-only` (CPU) | **new** | 5.086 | 5.426 / 6.469 | 200 x 8 | **3.11x** |
| Giant x1 | `gpu-cpu` (GPU->CPU) | base (GPU) | 6.132 | 6.37 / 8.086 | 200 x 8 | **2.65x** |
| Giant x1 | `gpu-cpu` (GPU->CPU) | **new, GPU route** (default) | 6.518 | 6.464 / 7.658 | 200 x 8 | **2.61x** |
| Giant x1 | `gpu-cpu` (GPU->CPU) | new, CPU route | 6.074 | 5.464 / 6.962 | 200 x 8 | **3.09x** |
| Giant x1 | `gpu-only` (GPU preview) | base | 31.92 | 1.433 / 1.57 | 200 x 8 | **11.80x** |
| Giant x1 | `gpu-only` (GPU preview) | **new** | 4.408 | 1.427 / 1.539 | 200 x 8 | **11.84x** |

**x10, same holds** (`ls-x10-a`, `ls-x10-h` and `ls-x10-g`; ten different
volumes per call, two processes per build). The Small x10 gpu-cpu row took
the CPU route, as the final cutoff does. The other x10 gpu-cpu rows took
the GPU route, also as the final cutoff does:

| Size | Lane | Build | One-hit ms | med / p95 ms | n per round x rounds | ML/x |
|---|---|---|---|---|---|---|
| Small x10 | MeshLib 3.2.0.29 | - | 6.211 | 1.12 / 1.398 | 300 x 2 | 1 |
| Small x10 | `cpu-only` (CPU) | base | 10.5 | 10.56 / 11.99 | 300 x 4 | 0.11x |
| Small x10 | `cpu-only` (CPU) | **new** | 3.404 | 2.742 / 3.373 | 300 x 4 | 0.41x |
| Small x10 | `gpu-cpu` (GPU->CPU) | base (GPU) | 3.942 | 3.221 / 4.992 | 300 x 4 | 0.35x |
| Small x10 | `gpu-cpu` (GPU->CPU) | **new, CPU route** (default) | 2.932 | 2.694 / 3.577 | 300 x 4 | 0.42x |
| Small x10 | `gpu-only` (GPU preview) | base | 8.159 | 1.843 / 2.065 | 300 x 4 | 0.61x |
| Small x10 | `gpu-only` (GPU preview) | **new** | 3.479 | 1.867 / 2.11 | 300 x 4 | 0.60x |
| Medium x10 | MeshLib 3.2.0.29 | - | 9.033 | 4.03 / 5.031 | 200 x 2 | 1 |
| Medium x10 | `cpu-only` (CPU) | base | 35.2 | 29.38 / 33.01 | 200 x 4 | 0.14x |
| Medium x10 | `cpu-only` (CPU) | **new** | 6.512 | 5.418 / 6.785 | 200 x 4 | 0.74x |
| Medium x10 | `gpu-cpu` (GPU->CPU) | base (GPU) | 5.134 | 4.667 / 5.539 | 200 x 4 | 0.86x |
| Medium x10 | `gpu-cpu` (GPU->CPU) | **new, GPU route** (default) | 6.102 | 5.021 / 7.343 | 200 x 4 | 0.80x |
| Medium x10 | `gpu-only` (GPU preview) | base | 13.14 | 1.894 / 2.126 | 200 x 4 | **2.13x** |
| Medium x10 | `gpu-only` (GPU preview) | **new** | 4.591 | 1.927 / 2.329 | 200 x 4 | **2.09x** |
| Huge x10 | MeshLib 3.2.0.29 | - | 29.36 | 28.69 / 37.19 | 100 x 2 | 1 |
| Huge x10 | `cpu-only` (CPU) | base | 102.7 | 92.16 / 119.6 | 77 x 4 | 0.31x |
| Huge x10 | `cpu-only` (CPU) | **new** | 17.26 | 18.15 / 22.4 | 100 x 4 | **1.58x** |
| Huge x10 | `gpu-cpu` (GPU->CPU) | base (GPU) | 14.51 | 15.62 / 20.91 | 100 x 4 | **1.84x** |
| Huge x10 | `gpu-cpu` (GPU->CPU) | **new, GPU route** (default) | 16.85 | 14.65 / 16.77 | 100 x 4 | **1.96x** |
| Huge x10 | `gpu-only` (GPU preview) | base | 51.52 | 3.398 / 3.852 | 100 x 4 | **8.44x** |
| Huge x10 | `gpu-only` (GPU preview) | **new** | 34.22 | 3.349 / 3.817 | 100 x 4 | **8.57x** |
| Giant x10 | MeshLib 3.2.0.29 | - | 155.4 | 171.9 / 191.9 | 30 x 2 | 1 |
| Giant x10 | `cpu-only` (CPU) | base | 339.1 | 263.4 / 327.5 | 23 x 4 | 0.65x |
| Giant x10 | `cpu-only` (CPU) | **new** | 53.01 | 57.64 / 66.04 | 40 x 4 | **2.98x** |
| Giant x10 | `gpu-cpu` (GPU->CPU) | base (GPU) | 70.1 | 46.39 / 50.55 | 40 x 4 | **3.71x** |
| Giant x10 | `gpu-cpu` (GPU->CPU) | **new, GPU route** (default) | 45.07 | 46.09 / 48.7 | 40 x 4 | **3.73x** |
| Giant x10 | `gpu-only` (GPU preview) | base | 316.8 | 12.83 / 13.05 | 40 x 4 | **13.40x** |
| Giant x10 | `gpu-only` (GPU preview) | **new** | 288.1 | 12.68 / 12.95 | 40 x 4 | **13.56x** |

**All lanes against MeshLib 3.2.0.29** (medians in ms, MeshLib's median
over the lane's; gpu-cpu on its default route):

| Case | MeshLib | `cpu-only` | `gpu-cpu` | `gpu-only` |
|---|---|---|---|---|
| Small x1 | 0.131 | 0.250 (0.52×) | 0.252 CPU route (0.52×) | 0.271 (0.48×) |
| Medium x1 | 0.429 | 0.553 (0.78×) | 0.669 CPU route (0.64×) | 0.277 (**1.55×**) |
| Huge x1 | 2.50 | 1.75 (**1.43×**) | 1.82 CPU route (**1.37×**) | 0.392 (**6.4×**) |
| Giant x1 | 16.9 | 5.43 (**3.11×**) | 6.46 GPU route (**2.61×**) | 1.43 (**11.8×**) |
| Small x10 | 1.12 | 2.74 (0.41×) | 2.69 CPU route (0.42×) | 1.87 (0.60×) |
| Medium x10 | 4.03 | 5.42 (0.74×) | 5.02 GPU route (0.80×) | 1.93 (**2.09×**) |
| Huge x10 | 28.7 | 18.2 (**1.58×**) | 14.7 GPU route (**1.96×**) | 3.35 (**8.6×**) |
| Giant x10 | 171.9 | 57.6 (**2.98×**) | 46.1 GPU route (**3.73×**) | 12.7 (**13.6×**) |

Before this wave, `cpu-only` stood at 0.12× / 0.13× / 0.28× / 0.64× (x1)
and 0.11× / 0.14× / 0.31× / 0.65× (x10) in the same holds.

**Profile progression** (`level-set-gpu-screen cpuprofile`, member 0, median
ms, 32 threads, loaded host):

| Build | Small | Medium | Huge | Giant |
|---|---|---|---|---|
| base (wave-15 slabs) | 1.37 | – | 10.1 | 31.1 |
| lattice | 0.59 | 0.99 | 2.60 | 9.85 |
| + cell blocks, overlapped volume sum | 0.50 | 0.79 | 1.88 | 6.32 |
| + degenerate screen, block-layer pass 1, ordered layer queue (final) | 0.33 | 0.74 | 1.80–2.95 | 6.1–7.0 |

With one thread, block-layer pass 1 halves the cell pass (Giant 9.9 → 4.9
ms) and the screen cuts emission (Giant 31.9 → 23–25 ms). At 32 threads the
final two changes stay within noise at Huge and Giant.

**What is left.**

- Small and Medium `cpu-only` (0.52× and 0.78×): Crater's per-triangle cost
  is already below MeshLib's, but it emits 3× the triangles. Fewer
  triangles would need a different cell scheme (not exact-watertight by
  construction), so this stays.
- Interpolation of crossings the cell does not own (each crossing is
  interpolated by up to six cells) is the largest remaining emit cost.
  Caching it per layer needs the layer below finished, which serializes
  the parallel passes.

## CPU lane: parallel slabs, row scan, bucketed topology (wave 15, 2026-11-16)

Branch `gpu-w15/levelset-cpu`, base `59fb6f9f`. Raw JSON, hold specs,
logs and scripts:
results/2026-11-16-windows-w15-levelset-cpu (`results/2026-11-16-windows-w15-levelset-cpu/`).
The competitor is MeshLib 3.2.0.29 (`meshlib32_features level-set`,
`marchingCubesAsTriMesh` on the same f32 volumes).

**What is like for like.** Both libraries read the same samples and
active cells. The difference is the cell scheme:

- Crater meshes each cell as six Freudenthal tetrahedra.
- MeshLib runs marching cubes.

So Crater emits 3.0× MeshLib's vertices and triangles at every size, for
example Giant: 358,142 / 716,280 against 119,688 / 239,372. The
tetrahedra make the output exact and watertight without an ambiguity
table, and they also mean three times the vertex, triangle and topology
work. MeshLib's mesh carries no topology report; Crater's
`PreparedLevelSet::extract` returns one with every mesh:

- boundary edges, non-manifold edges and orientation conflicts;
- degenerate triangles and unreferenced vertices;
- the f64 signed volume.

The CPU timings below include that report.

**Changes.** Output is bit-identical to the frozen `extract_reference`
(the old sequential path, kept): the same vertex bits in the same
first-creation order, the same triangles, counts, errors and
`TopologyReport` (signed-volume bits included). Above 16K cells, with at
least 8 cell layers, extraction runs in parallel z-slabs:

- **Slabs and halo.** Each slab first replays the cell layer below it as
  a halo, with output discarded. It therefore numbers the crossings of
  its bottom plane exactly as the slab below created them. The slabs are
  then renumbered in order.
- **Row scan.** A sign bit per sample is packed per row of each layer.
  Four rows give each cell's all-inside and all-outside masks, 64 cells
  at a time, so only mixed cells are visited, in the same order. A
  uniform cell has no output and no count.
- **Corner positions.** Each mixed cell computes its eight normalized
  corner positions once. They are `normalized_position`'s expressions,
  so the bits are the same. In the profiles this was neutral within the
  noise of the loaded host (Huge extraction 9.6 → 5.9 ms, Giant 21.1 →
  23.9 ms, `ls-h5-a`); it is part of the measured build.
- **Fallback.** Any error or limit makes the request fall back to the
  sequential path, which reports it exactly. The count and workspace
  checks are monotone in the counts. The slabs add their output counts
  to a shared budget every 1,024 vertices and triangles and stop as soon
  as it exceeds a limit, and they reserve every buffer fallibly, so the
  parallel path never allocates far beyond the limits before the
  sequential path reports them (review fix).

The topology report buckets the edge events by their lower vertex
(count, prefix sum, scatter, classify each bucket) instead of sorting
64-bit keys:

- Each event stores the higher vertex and its direction, so a key group
  of the reference is a run inside one bucket.
- Above 2^17 triangles the passes run on rayon; below that, and on
  wasm32 without threads, they run sequentially. The same threshold, in
  vertices, gates the parallel world mapping.
- The signed volume is always summed in triangle order.

**Tests and gates.**

- `tests/mesh_level_set.rs` compares `extract` with `extract_reference`:
  - 8 grid shapes (widths 65 and 129 put a cell across a 64-sample word)
    × 5 fields × 3 isovalues;
  - the limits and the no-surface case.
- A unit test compares both bucketed reports with the sorted reference on
  triangle soups with shared, reversed and repeated edges, buckets larger
  than the inline buffer, repeated indices and unreferenced vertices.
- `tests/gpu_level_set.rs` passes natively and with
  `CRATER_GPU_LIMITS=webgpu-default`.
- Lib tests pass, and both wasm32 checks (`gpu`, `gpu,wasm-threads`) are
  clean.

**A/B, cpu-only lane.** Each pair of rows comes from the same hold (base
and new alternate, two processes each, both lane orders; median of
round medians, worst round p95). ML/x is MeshLib's median divided by the
lane's:

| Size (Crater / MeshLib triangles) | Hold | MeshLib med / p95 ms | base `cpu-only` one-hit / med / p95 ms | new `cpu-only` one-hit / med / p95 ms | New vs base | ML/x | ns per output triangle, Crater vs MeshLib |
|---|---|---|---|---|---|---|---|
| Small 33³ (11,236 / 3,748) | `ls-h6` | 0.1251 / 0.291 | 2.209 / 2.078 / 3.03 | 1.333 / **1.197** / 1.393 | **1.74×** | 0.10× | 106.5 vs 33.4 (0.31×) |
| Medium 65³ (44,912 / 14,992) | `ls-h6` | 0.534 / 1.413 | 24.78 / 9.915 / 13.89 | 3.981 / **3.827** / 4.839 | **2.59×** | 0.14× | 85.2 vs 35.6 (0.42×) |
| Huge 129³ (179,952 / 60,152) | `ls-final` | 2.243 / 2.635 | 44.73 / 44.50 / 53.05 | 9.725 / **7.890** / 11.11 | **5.64×** | 0.28× | 43.8 vs 37.3 (0.85×) |
| Giant 256³ (716,280 / 239,372) | `ls-final` | 14.92 / 17.31 | 221.6 / 226.9 / 244.3 | 29.84 / **28.44** / 33.30 | **7.98×** | 0.52× | 39.7 vs 62.3 (1.57×, different output size) |

Notes on the table:

- Samples per round, `cpu-only`: 500 at Small and Medium (the base's
  second Medium process did not fit the hold, so it has 322 × 2), 200 at
  Huge, 30 at Giant. MeshLib: 500, 500, 500 and 100.
- "ns per output triangle" divides the median by the emitted triangles.
  It normalizes the 3× output, but it is not the headline: the caller gets
  a different mesh.
- The final build ("new") uses the 2^17 threshold for the parallel
  topology report and world mapping. The `ls-h6` rows compare it with
  2^14:
  - Small: 1.197 against 1.183 ms (the same path at Small);
  - Medium: 3.827 against 4.200 ms.
- The intermediate builds, profiled in `ls-h5-a`, `ls-h5-b` and `ls-h6`:
  - head1: slabs and the parallel report;
  - head2: + row scan and bucketed report;
  - head5: + corner positions per cell;
  - head6: + sequential bucketed report below 2^14 (Small topology 1.14 →
    0.54 ms);
  - head7: the final build.

The GPU lanes run the same code as the base (base `gpu-only`: 0.26 /
0.27 / 0.40 / 1.42 ms). Crater's three lanes against MeshLib 3.2.0.29
(medians, ms):

| Size | MeshLib 3.2.0.29 | `cpu-only` (CPU) | `gpu-cpu` (GPU->CPU) | `gpu-only` (GPU preview) |
|---|---|---|---|---|
| Small | 0.125 | 1.197 (0.10×) | 0.469 (0.26×) | 0.265 (0.45×) |
| Medium | 0.534 | 3.827 (0.14×) | 0.863 (0.46×) | 0.273 (**1.45×**) |
| Huge | 2.243 | 7.890 (0.28×) | 2.171 (1.0–1.2×) | 0.389 (**6.9×**) |
| Giant | 14.92 | 28.44 (0.52×) | 6.328 (**2.55×**) | 1.431 (**11.3×**) |

In each cell the ratio is MeshLib's median over the lane's.

- `cpu-only` uses the final holds above.
- The GPU lanes use the new build in `ls-ab-*`, with MeshLib medians of
  0.120 / 0.396 / 2.67 / 16.15 ms in those holds.
- The lane order holds at every size: `gpu-only` < `gpu-cpu` <
  `cpu-only`.
- Merge review (2026-11-16): Huge `gpu-cpu` against MeshLib reads 1.23×
  only against the noisy `ls-ab-huge` MeshLib (2.67 ms, p95 4.09). In
  the cleaner `ls-final` hold the same GPU code measured 2.109 ms against
  MeshLib's 2.243 ms, 1.06×, so it is given as 1.0–1.2×. The Giant "per
  output triangle" figure (1.57×) compares meshes with 3× different
  output and is a reference, not a win.

**Tried and rejected.**

- **Dense edge slots instead of the hash map.** Every Freudenthal edge
  runs from a sample to a component-wise larger one, so it has seven
  directions. The variant kept two rolling planes of seven slots per
  sample in each slab. It was slower in profiles of the same holds:
  - Huge extraction 6.8 → 9.6–10.9 ms;
  - Giant 22.6 → 25–26 ms.

  Each slab's slot planes are fresh zeroed pages, so the slabs pay page
  faults (64 slabs × 3.7 MB at Giant).
- **The parallel topology report from 4K triangles.** At Small (11K
  triangles) on the loaded host, the report went from 1.09 to 1.4–2.3 ms
  and world vertices from 0.04 to 0.5–0.8 ms.

**What is left.** Against the base, Huge and Giant are 5.6× and 8.0×
faster. MeshLib still leads by 3.5× at Huge and 1.9× at Giant, which is
about the 3× triangle ratio: per emitted triangle, Crater is 0.85× at
Huge and 1.57× at Giant. At Small and
Medium the per-active-cell cost dominates: the hash lookups, the f64
interpolation and the orientation test, about 36 crossing lookups per
mixed cell. MeshLib's table-driven marching cubes with 3× fewer outputs
answers in 0.1–0.4 ms.

## Optimization round 5: wasm32-safe slice plan, shared chunks (wave 12, 2026-11-09)

Wave 11's round 4 (below) was held at integration: its streaming slice
plan computed `count * slice / slices` in `usize`, which is 32 bits on
wasm32. Wave 12 continues the same branch (`gpu-w11/level-set`), fixes the
plan, measures the named next step (speculative per-member copies) and
looks at the medium ×1 cost. The output contract is unchanged: the same
vertices, triangles, order and topology report as
`PreparedLevelSet::extract`, bit for bit.

Binaries in every A/B below:

- `base`: the integration head `6141a9e9` (its level-set code is round 3,
  identical to `baca2119`);
- `fix`: round 4 plus the overflow fix (`6332f758`, merged with
  `6141a9e9`);
- `final`: `fix` plus shared chunks (`3fac6b92`).

### The wasm32 overflow (fixed)

`download_all` cut the last member into slices with
`vertex_count * slice / slices`, `vertex_count * (slice + 1) / slices` and
`triangle_count * slice / slices` in `usize`. On wasm32 a product passes
2^32 once an output has a few million elements, and a release build wraps.
The plan is now its own function, `stream_plan`, and every bound comes
from `slice_bound`, which multiplies in u64 and divides before casting back.
The quotient is at most the count, so the cast is lossless. Counts are u32
GPU counters and `slices` stays below 2^17, so the product stays below
2^49.

Two new unit tests in `gpu_level_set::tests` check the plan for small
outputs and for counts whose products pass 2^32, up to `u32::MAX` elements:

- both lists cover every element exactly once and in order;
- triangle slices start at even triangles (whole offset words);
- no slice is larger than 768 KiB plus a few elements;
- vertex slice k+1 is downloaded before triangle slice k.

The reviewer's 32-bit replay, extended to compare both plans
(`plan/plan32_fixed.py` in the results), shows what the old plan did on
wasm32 and that the new one is clean:

| Vertices / triangles (stride) | Slices | Round 4 on wasm32 | Wave 12 |
|---|---|---|---|
| 358,140 / 716,280 (6, giant) | 6 | clean | clean |
| 8.4M / 16.8M (12) | 257 | 16.6M triangles overlap; one 192 MiB triangle piece | clean, pieces ≤ 0.75 MiB |
| 20M / 40M (6) | 306 | 6.0M vertex holes; 27.8M triangles overlap | clean |
| 20M / 40M (12) | 611 | 13.0M vertex holes; 403 MiB piece | clean |
| 358M / 716M (6) | 5,462 | 357M vertex holes; 4 GiB piece | clean |

The other size arithmetic on the branch was checked the same way. Piece
bytes and offsets are u64. `(vertices + triangles) * 12` in the pre-fault
floor is native-only. `Vec::with_capacity(2 * slices)` stays below 2^18.

### Speculative per-member copies: rejected (the hardware does not overlap them)

The idea was to queue member i's copies, sized from the last call, right
behind member i's extraction, so that they cross the link while member
i+1 computes. Wave 8 built this (with every member's buffers moved to
their compute states up front, so no member waited on an earlier copy's
barrier). It measured no gain, but on a host at 85–100% load. Wave 11
reasoned that one queue cannot overlap but did not measure it.

Wave 12 measured the premise directly. A probe ran one wgpu device on
Vulkan, in a GPU-lock hold at 18:35 UTC (`probe/` in the results). It timed
a compute kernel K on one storage buffer and a 32 MiB copy C from another
buffer into a `MAP_READ` buffer. The two share no resource, so wgpu inserts
no barrier between them. Medians of 25:

| Submission | ms |
|---|---|
| K alone | 12.51 |
| C alone (3.27 GB/s) | 10.26 |
| K then C, two submissions | 22.59 |
| C then K, two submissions | 22.58 |
| K and C, one submission | 22.65 |

K + C is the sum of the two in every order. On this driver (NVIDIA
610.88, Vulkan, one wgpu queue), a device-to-host copy never overlaps
compute. A copy queued behind member i therefore delays member i+1's
extraction by exactly its own time.

- Speculation could at most hide the counter read and the chunk
  submissions between the last extraction and the first copy. That is
  under 2 ms of giant ×10's 45 ms, and it would cost a second copy whenever
  a size grows, plus the extra readback memory.
- Overlapping the download with host decode, the other half of the named
  step, already happens: every member's decode keeps up with the link
  (round 4's profile), and the last member streams.
- So it was not built again. Giant ×10 needs fewer bytes (the link carries
  86 MB in about 30 ms) or a second queue, which wgpu does not expose here.

### Change (kept): small parts of a member share one chunk

A member that does not stream copied its vertices, its bases and its
triangles (or offsets) in separate chunks. Each chunk is its own submission
and its own mapping round trip. Consecutive pieces of a member now share a
chunk up to the 3 MiB `READBACK_CHUNK`. Every member but the last thus
downloads in one submission when it is small (small, medium and huge
members), and a giant member in 4 instead of 5.

The last member keeps its triangles in a chunk of their own, so its vertex
copy still overlaps the triangle transfer. When it shared one chunk with
everything (`newC`), medium ×1 got 5% slower.

### Development A/B steps (`level-set-gpu-screen profile`)

Base and variants ran interleaved in one hold, two rounds in opposite
orders. Each cell gives the lane 2 medians in ms of both rounds.

| Hold (UTC, load at the gate) | Case | base | fix | variant |
|---|---|---|---|---|
| ab1 18:43 (36%), `newM`: coarse grain below 65,536 triangles | medium ×1 | 1.009, 0.800 | 1.022, 0.813 | 1.191, 0.939 |
| | giant ×1 | 7.03, 7.13 | 6.20, 6.43 | 6.01, 5.86 |
| | huge ×1 | 2.33, 2.25 | 2.06, 2.02 | 2.03, 2.23 |
| ab2 18:59 (46%), `newC`: one chunk per member | medium ×1 | 0.846, 0.786 | 0.810, 0.800 | 0.872, 0.842 |
| | medium ×10 | 4.96, 4.76 | 5.10, 4.84 | 4.49, 4.53 |
| | small ×10 | 3.41, 3.40 | 3.54, 3.42 | 3.75, 3.39 |
| | giant ×10 | 46.2, 46.1 | 46.6, 45.2 | 45.8, 45.7 |
| ab3 19:13 (29%), `newC2` (kept): the last member's triangles apart | medium ×1 | 0.752, 0.770 | 0.793, 0.783 | 0.967, 0.782 |
| | medium ×10 | 4.66, 4.58 | 4.64, 4.71 | 4.32, 4.34 |
| | small ×10 | 3.43, 3.16 | 3.59, 3.35 | 3.14, 3.16 |
| | huge ×10 | 12.7, 13.7 | 12.2, 12.1 | 12.4, 13.1 |
| | small ×1 | 0.437, 0.454 | 0.465, 0.459 | 0.444, 0.486 |
| ab4 19:19 (42%), `newC2` | medium ×1 | 0.791, 0.767 | 0.803, 0.814 | 0.791, 0.795 |
| | giant ×10 | 46.3, 45.9 | 45.8, 44.4 | 44.7, 44.8 |
| | huge ×10 | 13.5, 12.3 | 13.3, 12.2 | 12.6, 13.0 |
| | giant ×1 | 7.05, 6.84 | 5.66, 5.69 | 6.07, 5.78 |
| | huge ×1 | 1.99, 2.00 | 2.02, 1.95 | 1.88, 1.93 |

(The first medium ×1 round of ab1 and ab3 was disturbed: lane 1, whose
code is the same in every binary, moved too.)

### Medium ×1

Round 4 measured medium ×1 3% slower than its base. Across the four
wave-12 holds, `fix` against `base` in the undisturbed rounds is +1.6%,
−1.3% (mean of both rounds), +2.5% and +3.7%. The cost is real but small,
about 0.01–0.03 ms. `newC2` brings it to +0.6% (0.793 against 0.779 ms
in ab4, the mean of both rounds). Two ways to remove the rest were measured
and rejected:

- **Coarse rayon grain for last members below 65,536 triangles** (`newM`):
  0.939 against 0.813 ms (worse). The fused unpack and volume terms need
  more than 3 tasks.
- **One chunk for the whole last member** (`newC`): 0.842–0.872 against
  0.800–0.810 ms. The vertex decode no longer overlaps the triangle
  transfer.

### Final matrix (`level-set-gpu-screen SCALE COPIES SAMPLES`)

- **Protocol:** as in rounds 3 and 4: each process runs two rounds in
  opposite lane orders; the GPU lanes keep the worse round, the CPU lane the
  better round of either binary; one-hit is the first call of round 0.
  "Before" is `base` (`6141a9e9`), "after" is `final` (`3fac6b92`), run back
  to back in the same hold, then MeshLib on the same volumes.
- **Exactness:** every process exited 0, so the last call of both GPU
  lanes matched the CPU bit for bit in every cell.
- **Samples:** lanes 1 and 2 ran 500 per round (huge ×10 300, giant ×10
  30, so giant ×10's p95 and p99 are the max). The CPU lane is capped by
  time: 368, 92, 169, 18, 33 and 5 samples from small ×10 to giant ×10; its
  p99 is the max below 100 samples. MeshLib ran 500 (huge ×10 300, giant
  ×10 40).
- **Holds (UTC, CPU load at the gate):** small and medium 19:39–19:42
  (33%), huge 19:47–19:49 (38%), giant ×1 19:56–19:57 (29%), giant ×10
  20:01–20:03 (61%; the gate gave up after four 30-s samples).
- **Raw data:** `benchmarks/results/2026-11-09-windows-w12-level-set/final/`.

Times (ms):

| Case | Tris (ours / MeshLib) | lane 2 gpu-cpu one-hit before → after | lane 2 gpu-cpu med / p95 / p99 before | lane 2 gpu-cpu med / p95 / p99 after | lane 1 gpu-only med / p95 / p99 before | lane 1 gpu-only med / p95 / p99 after | lane 3 cpu-only one-hit, med / p95 / p99 | MeshLib one-hit, med / p95 / p99 |
|---|---|---|---|---|---|---|---|---|
| Small ×1 | 11,236 / 3,748 | 1.377 → 0.536 | 0.473 / 0.602 / 0.725 | 0.460 / 0.495 / 0.541 | 0.266 / 0.278 / 0.299 | 0.250 / 0.260 / 0.276 | 2.122, 1.876 / 1.940 / 2.274 | 1.268, 0.116 / 0.160 / 0.180 |
| Small ×10 | 11,236 / 3,748 | 3.477 → 3.268 | 3.289 / 4.130 / 5.783 | 3.046 / 3.487 / 4.923 | 1.821 / 1.932 / 2.020 | 1.821 / 2.152 / 2.508 | 19.20, 19.27 / 21.36 / 24.03 | 6.354, 1.108 / 1.254 / 1.380 |
| Medium ×1 | 44,912 / 14,992 | 1.144 → 1.381 | 0.820 / 1.101 / 1.298 | 0.823 / 0.970 / 1.124 | 0.273 / 0.283 / 0.301 | 0.264 / 0.282 / 0.337 | 8.909, 8.736 / 9.464 / 10.07 | 3.483, 0.405 / 0.463 / 0.541 |
| Medium ×10 | 44,912 / 14,992 | 5.307 → 4.403 | 4.515 / 5.138 / 6.576 | 4.448 / 5.029 / 6.043 | 1.903 / 2.029 / 2.214 | 1.911 / 2.158 / 2.317 | 85.44, 85.20 / 91.13 / 95.69 | 9.865, 4.287 / 5.625 / 6.935 |
| Huge ×1 | 179,952 / 60,152 | 2.607 → 2.325 | 2.220 / 2.789 / 3.233 | 2.145 / 3.414 / 5.790 | 0.382 / 0.414 / 0.506 | 0.382 / 0.417 / 0.456 | 45.74, 43.27 / 47.41 / 61.34 | 6.671, 3.106 / 4.390 / 5.598 |
| Huge ×10 | 179,952 / 60,152 | 12.44 → 12.02 | 13.86 / 15.88 / 17.70 | 13.20 / 15.33 / 16.78 | 3.393 / 5.039 / 8.703 | 3.280 / 3.524 / 3.662 | 422.5, 428.7 / 470.1 / 470.1 | 33.20, 28.33 / 33.29 / 58.43 |
| Giant ×1 | 716,280 / 239,372 | 7.679 → 6.620 | 7.423 / 8.210 / 8.889 | 7.015 / 17.08 / 24.78 | 1.424 / 1.517 / 1.674 | 1.452 / 1.500 / 1.629 | 240.9, 248.1 / 316.0 / 320.9 | 21.14, 20.52 / 24.91 / 29.08 |
| Giant ×10 | 716,280 / 239,372 | 51.30 → 47.03 | 49.18 / 55.72 / 62.40 | 46.23 / 48.40 / 48.91 | 13.06 / 13.65 / 13.78 | 12.92 / 16.53 / 17.44 | 3043.5, 2470.0 / 2618.8 / 2618.8 | 201.0, 189.7 / 253.5 / 280.4 |

Speedups (median, p95, p99; like for like):

| Case | lane 2 vs MeshLib before (med, p95, p99) | lane 2 vs MeshLib after (med, p95, p99) | lane 2 vs cpu-only after | lane 1 vs MeshLib after | lane 1 vs cpu-only after | lane 2 change (median) |
|---|---|---|---|---|---|---|
| Small ×1 | 0.25×, 0.27×, 0.25× | 0.25×, 0.32×, 0.33× | 4.1×, 3.9×, 4.2× | 0.46×, 0.61×, 0.65× | 7.5×, 7.5×, 8.2× | 0.473 → 0.460 ms (1.03×) |
| Small ×10 | 0.34×, 0.30×, 0.24× | 0.36×, 0.36×, 0.28× | 6.3×, 6.1×, 4.9× | 0.61×, 0.58×, 0.55× | 10.6×, 9.9×, 9.6× | 3.289 → 3.046 ms (1.08×) |
| Medium ×1 | 0.49×, 0.42×, 0.42× | 0.49×, 0.48×, 0.48× | 10.6×, 9.8×, 9.0× | 1.5×, 1.6×, 1.6× | 33.1×, 33.5×, 29.8× | 0.820 → 0.823 ms (1.00×) |
| Medium ×10 | 0.95×, 1.1×, 1.1× | 0.96×, 1.1×, 1.1× | 19.2×, 18.1×, 15.8× | 2.2×, 2.6×, 3.0× | 44.6×, 42.2×, 41.3× | 4.515 → 4.448 ms (1.02×) |
| Huge ×1 | 1.4×, 1.6×, 1.7× | 1.4×, 1.3×, 0.97× | 20.2×, 13.9×, 10.6× | 8.1×, 10.5×, 12.3× | 113.2×, 113.6×, 134.4× | 2.220 → 2.145 ms (1.04×) |
| Huge ×10 | 2.0×, 2.1×, 3.3× | 2.1×, 2.2×, 3.5× | 32.5×, 30.7×, 28.0× | 8.6×, 9.4×, 16.0× | 130.7×, 133.4×, 128.4× | 13.86 → 13.20 ms (1.05×) |
| Giant ×1 | 2.8×, 3.0×, 3.3× | 2.9×, 1.5×, 1.2× | 35.4×, 18.5×, 12.9× | 14.1×, 16.6×, 17.9× | 170.8×, 210.7×, 197.0× | 7.423 → 7.015 ms (1.06×) |
| Giant ×10 | 3.9×, 4.5×, 4.5× | 4.1×, 5.2×, 5.7× | 53.4×, 54.1×, 53.5× | 14.7×, 15.3×, 16.1× | 191.2×, 158.5×, 150.2× | 49.18 → 46.23 ms (1.06×) |

**Giant ×1 repeat.** The final matrix's giant ×1 "after" round 0 was
disturbed (p95 17.1 ms, p99 24.8 ms; round 1's median was 6.65 ms). A
repeat hold (20:12 UTC, load 20%, `repeat-giant/`, `profile`, 500 samples
per lane) ran base, final, final, base. Lane 2, med / p95 / p99 in ms:

| Process | base run 1 | final run 2 | final run 3 | base run 4 |
|---|---|---|---|---|
| Giant ×1 | 6.991 / 7.642 / 8.322 | 6.085 / 6.958 / 8.198 | 6.316 / 8.256 / 9.974 | 7.031 / 7.856 / 9.103 |

That is 7.01 → 6.20 ms at the median (−11%, 3.3× MeshLib's 20.5 ms),
in line with round 4's −15 to −20% and the A/B holds above.

**Verdict:**

- **The wasm32 overflow is fixed** and covered by unit tests; the branch's
  round-4 gains are no longer held by it.
- **Lane 2 (gpu-cpu) medians, final against base in the same holds:**
  small ×10 −7% (3.29 → 3.05 ms), medium ×10 −1.5% in the matrix
  (−7% in ab3), huge ×1 −3%, huge ×10 −5%, giant ×1 −5.5% in the matrix
  (worse round; −11% in the repeat), giant ×10 −6% (49.2 → 46.2 ms).
  Small ×1 and medium ×1 are unchanged (0.473 → 0.460 and 0.820 →
  0.823 ms).
- **Medium ×1:** round 4's +3% is down to noise level in the final matrix
  (+0.4%) and +0.6–2% in the A/B holds.
- **Against MeshLib:** no lane-2 median reaches 5×. Giant ×10 is 4.1× at
  the median and 5.2× at p95 (5.7× at the max of 30 samples), giant ×1 2.9×
  (3.3× in the repeat), huge 1.4× and 2.1×, medium ×10 0.96×, medium ×1
  0.49×, small 0.25× and 0.36×.
- **Against the CPU:** lane 2 is 6.1–54× at every size except small ×1
  (4.1×; the fixed submit, fence and map round trip). Lane 1 (gpu-only)
  is 7.5–191× the CPU and 8–16× MeshLib from huge up.

**What remains** (unchanged from round 4, now with the probe):

- **Giant ×10 (46 ms; 5× MeshLib needs 38 ms).** The link carries 86 MB in
  about 30 ms after 13 ms of extraction. The probe shows the extraction and
  the copies cannot overlap on one wgpu queue, so 5× needs fewer bytes.
- **Giant ×1 (6.2–7.0 ms; 5× needs 4.1 ms).** Extraction and counters take
  about 1.5 ms and the 8.6 MB transfer about 3.0 ms, so it also needs fewer
  bytes.
- **Fewer bytes:** a smaller encoding must be decoded from mapped memory,
  which reads at only 2.9–4.5 GB/s. Wave 6 measured that vertex edge codes
  cost as much to rebuild as they save on the link. Not attempted here.
- **Freudenthal output is 3× MeshLib's triangle count:** still the
  structural handicap in every MeshLib comparison.

### Gates (on `3fac6b92`; logs in `gates/`)

- `tests/gpu_level_set.rs`: 8 passed natively and 8 passed with
  `CRATER_GPU_LIMITS=webgpu-default`.
- `tests/gpu_level_set_dx12.rs` (FXC; no shader changed): passed.
- `tests/mesh_level_set.rs`: 12 passed, 1 ignored.
- `cargo test --release -p crater-mesh --lib`: 579 passed, 54 ignored.
  With `--features gpu`, the two new `gpu_level_set::tests` plan tests pass.
- `cargo check -p crater-wasm --target wasm32-unknown-unknown` and
  `cargo check --release -p crater-mesh --features gpu --target
  wasm32-unknown-unknown`: clean, with the same 23 warnings as before the
  change, none in `gpu_level_set.rs`.

### Rejected (wave 12)

- **Speculative per-member copies:** a probe shows a copy never overlaps
  compute on this stack (K + C = 22.6 ms against 12.5 + 10.3 ms), so the
  copies would only delay the next extraction. See above.
- **Coarse grain for medium last members** (`newM`): medium ×1 15% slower.
- **One chunk for the last member** (`newC`): medium ×1 5% slower.

## Optimization round 4: a streaming last member (wave 11, 2026-11-09)

The target was lane 2 (`gpu-cpu`) against MeshLib at giant, starting with
giant ×10. The plan was to overlap the ×10 download with speculative
per-member copies, to shrink the downloaded bytes, and to cut the host
decode. The output contract did not change: the same vertices, triangles,
order and topology report as `PreparedLevelSet::extract`, bit for bit.

### Where lane 2 spent its time (base `baca2119`)

Instrumented builds (env-gated `LSPROF` timers, never committed;
`profile/` in the results) showed these median timelines in ms from the call:

- **Giant ×1:**

  | Event | ms |
  |---|---|
  | Counters back | 1.57 |
  | All chunks submitted | 1.72 |
  | Vertex chunks copied | 3.00 |
  | Bases copied | 3.28 |
  | 524k-triangle offsets chunk mapped | 3.30 |
  | Offsets chunk unpacked | 4.95 |
  | Volume terms and sum of the offsets chunk | 6.16 |
  | Last chunk decoded and summed | 6.75 |

  The first 3 MiB triangle chunk holds 73% of the triangles. Its unpack
  (1.65 ms) and its volume terms and sequential sum (1.2 ms) started only
  after the whole chunk had arrived. The host sat idle while the bytes
  crossed the link, then the link sat idle while the host decoded.
- **Giant ×10:**
  - The ten extractions and counter reads take 13.3 ms.
  - Submitting the 50 chunks takes another 1.7 ms.
  - Then every member takes about 3.0 ms, which is the Gen1 link at 2.83 GB/s for its 8.6 MB.
  - Every member but the last sums its volume on its own thread, so the decoding thread keeps up with the link.
  - After the last member come about 2.2 ms of tail: the last member's decode, sum and the joins.

  The ×10 group is bound by the link.

### Change (kept)

**The last member of a download streams** when it has 65,536 triangles
or more (`STREAM_MIN_TRIANGLES`).

- **Slicing:** its vertices and triangles are cut into 768 KiB slices, with each vertex slice one slice ahead of the triangle slice it feeds. Each triangle slice, plus the next vertex slice, is its own chunk and its own submission.
- **Decode as it arrives:** while later slices are still on the link, the host copies the vertex slice. It unpacks the triangle slice and computes its signed-volume terms in parallel. The CPU's sequential f64 sum then advances over every triangle whose vertices have arrived.
- **Why one slice ahead:** vertex ids follow the owner-cell order, so a triangle's vertices are almost always in the slices already downloaded.
- **Not-yet-arrived vertices:** a term that needs a vertex that has not arrived yet is stored as NaN. A volume term of finite vertices is never NaN, so the sentinel is unambiguous. The sum stops at such a term. Once the vertices are there, the NaN terms of the arrived range are recomputed in parallel, and the sum continues.
- **Same result:** the sum runs over the same terms in the same order, so it is the CPU's value, bit for bit.

Smaller changes that came with it:

- **Rayon grain:**
  - The last member decodes in 2,048-triangle and 64 KiB rayon tasks when it has 32,768 triangles or more. A 768 KiB slice must spread over the whole pool.
  - Everything else keeps 16,384-triangle and 256 KiB tasks, because small tasks cost more than they save there.
- **Pre-fault only large outputs:** host output under 512 KiB is not pre-faulted. Spawning the thread cost more than the faults it saved, and it was most of the old small and medium one-hit penalty.
- **Reused volume terms:** the last member's volume terms are kept in a scratch buffer on `GpuPreparedLevelSet`, reused across calls.

Members that are not last download as before: vertices, bases, then
3 MiB chunks of triangles or offsets, with their volume sum on their own
thread. A new test, `mixed_groups_stream_in_interleaved_chunks`, runs groups
that mix streaming and non-streaming members, packed and plain triangle
layouts, and repeated isovalues, and checks every member against the CPU.
It covers a plain-index noise member whose vertices arrive late and so takes
the NaN refresh path.

### Development A/B steps

All steps used `level-set-gpu-screen profile` (GPU lanes only). Base and
variant ran interleaved in one hold, two rounds in opposite orders. Each
cell gives lane 2 medians in ms, both rounds, base / variant:

| Hold (UTC, load) | Variant | giant ×1 | giant ×10 | huge ×10 | medium ×10 | small ×1 |
|---|---|---|---|---|---|---|
| ab1 13:44 (31%) | new1: every member streams in small slices (first version) | 7.62, 7.18 / 7.92, 6.14 | 61.5, 49.1 / 66.3, 55.6 | 17.5, 12.9 / 17.1, 13.2 | 6.31, 5.19 / 4.47, 5.01 | 0.474, 0.461 / 0.420, 0.453 |
| ab2 13:52 (26%) | new2: every member streams in 384 KiB slices, two per chunk, with a lazy 24 MiB submit window | 10.6, 6.85 / 9.72, 5.82 | 45.8, 45.9 / 51.9, 46.7 | 13.5, 13.2 / 11.7, 11.8 | 4.54, 4.70 / 4.27, 4.95 | not run |
| ab3 15:10 (41%) | new6: new2 with 1.5 MiB slices for members that are not last; a chunk can span small members | 7.28, 7.10 / 18.0, 6.14 | 58.7, 45.8 / 49.1, 49.0 | 14.2, 12.8 / 13.6, 13.5 | 5.86, 4.85 / 6.61, 6.52 | 0.450, 0.498 / 0.518, 0.552 |
| ab4 15:20 (55%) | new7: new6 with 768 KiB slices for those members | 7.15, 7.11 / 7.68, 6.89 | 46.1, 46.9 / 52.8, 52.9 | 17.9, 13.0 / 14.7, 14.1 | 4.89, 5.11 / 5.80, 6.47 | 0.449, 0.486 / 0.522, 0.607 |
| ab5 15:46 (50%) | new8: only the last member streams, fine grain everywhere | 7.49, 7.04 / 5.63, 5.85 | 45.8, 46.2 / 45.7, 46.0 | 14.6, 13.1 / 14.4, 15.1 | 5.01, 4.85 / 6.05, 6.56 | 0.455, 0.454 / 0.489, 0.505 |
| ab6 16:01 (18%) | new9: fine grain only while streaming | 7.01, 6.84 / 5.84, 5.88 | 45.9, 46.6 / 45.7, 45.0 | 13.6, 12.6 / 12.8, 12.7 | 5.14, 4.70 / 4.76, 4.64 | 0.461, 0.466 / 0.540, 0.574 |
| ab7 16:11 (21%) | new10: plus the 512 KiB pre-fault floor and fine grain for every last member of 32,768+ triangles | 9.86, 6.76 / 5.87, 5.55 | 46.6, 45.4 / 44.6, 45.2 | 11.8, 12.9 / 13.7, 12.5 | 4.43, 4.84 / 4.51, 4.59 | 0.448, 0.456 / 0.521, 0.517 |

new11, the committed version, is new10 with the coarse grain for last
members under 32,768 triangles, which removes new10's small ×1 regression.
The final matrix measures it.

### Rejected

- **Streaming every member in small slices** (new1 and new2, `rejected/new2-vs-base.diff`; 384 KiB slices, two per chunk, and at most 24 MiB of copies submitted ahead):
  - Giant ×10 lost 6–16% in every round (for example 51.9 against 45.8 ms in ab2).
  - Every extra chunk costs a submission (50–80 µs) and a map round trip. The ×10 group is bound by the link, not by the decode, so the finer interleave bought nothing there.
  - Only the last member, whose decode is the tail, gains from streaming.
- **Larger slices for members that are not last, with chunks that span small members** (new6 and new7, `rejected/new6-vs-base.diff`, `rejected/new7-vs-base.diff`): fewer submissions, but slower in every cell it targeted:
  - medium ×10: 6.5 against 4.8–5.1 ms;
  - small ×10: 4.2–4.5 against 3.5 ms;
  - small ×1: 0.52–0.61 against 0.45–0.49 ms.

  A shared chunk must wait for its slowest member, and splitting a mapped buffer across members costs host time.
- **The fine rayon grain on members that are not last** (new8, `rejected/new8-vs-base.diff`): medium ×10 went from 5.0 to 6.1–6.6 ms and small ×10 from 3.5 to 4.0–4.3 ms. Those members decode on the main thread while their volume runs on another thread, and many small tasks only add fork and join cost.
- **A coarse 16,384-triangle grain on 64k-triangle slices** (prof-new5): only four tasks per slice. The decode was bound by the host at 1.75 GB/s, and the unpack plus terms took 4.7 ms of the giant ×1 call.
- **Two ordered pre-fault threads** (vertices and triangles apart): no measurable gain over one thread.
- **Pre-faulting small outputs, and the fine grain on a small last member** (new9 and new10): small ×1 got 15–20% slower (0.52–0.57 against 0.45–0.47 ms).
- **Speculative per-member copies** (the plan for giant ×10): not built again.
  - The wave-8 attempt (`gpu-w8`, not merged) measured no gain: 62.6 against 64.7 ms at giant ×10 on a loaded host.
  - wgpu runs one queue here, so a copy submitted behind the next member's extraction cannot overlap it.
  - The profile above shows why ×10 cannot gain much from it: the link is busy for about 30 of the 45 ms. Overlapping the 13 ms of extraction would save at most what the link leaves idle in that time. And the speculative sizes come from the last call, so a grown output needs a second copy anyway.
- **Fewer bytes on the link:** not attempted this round.
  - Wave 6 rejected the vertex edge codes: rebuilding the vertices on the host costs about what the link saves.
  - Reading mapped staging memory runs at only 2.9–4.5 GB/s, so any host-side rebuild of a smaller encoding pays that read plus the rebuild.

### Final matrix (`level-set-gpu-screen SCALE COPIES SAMPLES`)

- **Protocol:** as in round 3.
  - Two rounds in opposite lane orders.
  - The GPU lanes keep the worse round, and the CPU lane keeps the better of either binary.
  - One-hit is the first call of round 0.
  - Every process exited 0, so the last call of both GPU lanes matched the CPU bit for bit in every cell.
- **Samples:**
  - Lanes 1 and 2 ran 500 samples per round; huge ×10 ran 300.
  - Giant ×10 ran 30 per round, with 40 for MeshLib, so its p95 and p99 are the max.
  - The CPU lane is capped by time: 394, 88, 180, 18, 35 and 5 samples from small ×10 to giant ×10. Its p99 is the max where there are fewer than 100 samples.
- **Binaries:** "before" is base `baca2119`, and "after" is the committed change (new11). MeshLib ran on the same volumes in the same hold, right after them.
- **Holds (UTC, with the CPU load at the gate):**
  - small and medium: 16:22–16:25, 41%;
  - huge: 16:29–16:31, 13%;
  - giant ×1: 16:36–16:37, 42%;
  - giant ×10: 16:42–16:44, 17%.
- **Raw data:** `benchmarks/results/2026-11-09-windows-level-set/screen/`.

Times (ms):

| Case | Tris (ours / MeshLib) | lane 2 gpu-cpu one-hit before → after | lane 2 gpu-cpu med / p95 / p99 before | lane 2 gpu-cpu med / p95 / p99 after | lane 1 gpu-only med / p95 / p99 before | lane 1 gpu-only med / p95 / p99 after | lane 3 cpu-only one-hit, med / p95 / p99 | MeshLib one-hit, med / p95 / p99 |
|---|---|---|---|---|---|---|---|---|
| Small ×1 | 11,236 / 3,748 | 2.459 → 1.843 | 0.477 / 0.635 / 0.743 | 0.510 / 5.786 / 6.435 | 0.294 / 0.382 / 0.447 | 0.283 / 4.599 / 6.280 | 3.358, 1.920 / 2.538 / 2.719 | 3.095, 0.130 / 0.179 / 0.265 |
| Small ×10 | 11,236 / 3,748 | 3.758 → 6.770 | 3.602 / 4.475 / 6.312 | 4.001 / 6.473 / 7.513 | 1.890 / 2.261 / 2.510 | 1.953 / 3.214 / 3.985 | 21.27, 20.28 / 24.78 / 27.55 | 5.451, 1.336 / 1.655 / 2.044 |
| Medium ×1 | 44,912 / 14,992 | 1.970 → 1.501 | 0.840 / 1.014 / 1.126 | 0.865 / 1.041 / 1.406 | 0.277 / 0.296 / 0.341 | 0.272 / 0.308 / 0.322 | 9.383, 9.171 / 11.48 / 12.52 | 3.401, 0.448 / 0.557 / 0.750 |
| Medium ×10 | 44,912 / 14,992 | 5.643 → 5.562 | 5.059 / 5.970 / 7.580 | 4.996 / 5.999 / 7.376 | 1.908 / 2.089 / 2.271 | 1.935 / 2.035 / 2.269 | 90.19, 89.92 / 104.3 / 131.9 | 11.18, 4.191 / 5.261 / 9.527 |
| Huge ×1 | 179,952 / 60,152 | 2.760 → 1.945 | 2.089 / 2.820 / 3.643 | 1.946 / 2.343 / 2.867 | 0.390 / 0.432 / 0.598 | 0.385 / 0.404 / 0.521 | 44.31, 41.14 / 43.56 / 47.46 | 6.532, 2.808 / 3.331 / 3.834 |
| Huge ×10 | 179,952 / 60,152 | 13.78 → 14.24 | 13.37 / 15.25 / 16.24 | 12.86 / 14.58 / 15.15 | 3.258 / 3.426 / 3.723 | 3.333 / 3.533 / 3.711 | 437.1, 425.1 / 446.3 / 446.3 | 33.96, 26.45 / 29.68 / 32.82 |
| Giant ×1 | 716,280 / 239,372 | 8.285 → 6.737 | 7.571 / 9.080 / 10.09 | 6.321 / 7.776 / 14.59 | 1.450 / 2.500 / 3.189 | 1.413 / 1.473 / 1.584 | 231.8, 228.2 / 252.1 / 281.6 | 19.11, 17.39 / 19.95 / 21.33 |
| Giant ×10 | 716,280 / 239,372 | 50.66 → 44.66 | 46.08 / 48.20 / 48.34 | 45.24 / 47.69 / 47.99 | 28.43 / 29.36 / 29.46 | 12.48 / 12.60 / 12.64 | 2097.2, 2132.2 / 2251.3 / 2251.3 | 167.3, 160.8 / 177.2 / 185.6 |

Speedups (median, p95, p99; like for like):

| Case | lane 2 vs MeshLib before (med, p95, p99) | lane 2 vs MeshLib after (med, p95, p99) | lane 2 vs cpu-only after | lane 1 vs MeshLib after | lane 1 vs cpu-only after | lane 2 change (median) |
|---|---|---|---|---|---|---|
| Small ×1 | 0.27×, 0.28×, 0.36× | 0.26×, 0.03×, 0.04× | 3.8×, 0.44×, 0.42× | 0.46×, 0.04×, 0.04× | 6.8×, 0.55×, 0.43× | 0.477 → 0.510 ms (0.94×) |
| Small ×10 | 0.37×, 0.37×, 0.32× | 0.33×, 0.26×, 0.27× | 5.1×, 3.8×, 3.7× | 0.68×, 0.51×, 0.51× | 10.4×, 7.7×, 6.9× | 3.602 → 4.001 ms (0.90×) |
| Medium ×1 | 0.53×, 0.55×, 0.67× | 0.52×, 0.53×, 0.53× | 10.6×, 11.0×, 8.9× | 1.6×, 1.8×, 2.3× | 33.7×, 37.2×, 38.8× | 0.840 → 0.865 ms (0.97×) |
| Medium ×10 | 0.83×, 0.88×, 1.3× | 0.84×, 0.88×, 1.3× | 18.0×, 17.4×, 17.9× | 2.2×, 2.6×, 4.2× | 46.5×, 51.2×, 58.1× | 5.059 → 4.996 ms (1.01×) |
| Huge ×1 | 1.3×, 1.2×, 1.1× | 1.4×, 1.4×, 1.3× | 21.1×, 18.6×, 16.6× | 7.3×, 8.3×, 7.4× | 106.8×, 107.9×, 91.1× | 2.089 → 1.946 ms (1.07×) |
| Huge ×10 | 2.0×, 1.9×, 2.0× | 2.1×, 2.0×, 2.2× | 33.0×, 30.6×, 29.5× | 7.9×, 8.4×, 8.8× | 127.6×, 126.3×, 120.3× | 13.37 → 12.86 ms (1.04×) |
| Giant ×1 | 2.3×, 2.2×, 2.1× | 2.8×, 2.6×, 1.5× | 36.1×, 32.4×, 19.3× | 12.3×, 13.5×, 13.5× | 161.5×, 171.2×, 177.7× | 7.571 → 6.321 ms (1.20×) |
| Giant ×10 | 3.5×, 3.7×, 3.8× | 3.6×, 3.7×, 3.9× | 47.1×, 47.2×, 46.9× | 12.9×, 14.1×, 14.7× | 170.8×, 178.7×, 178.0× | 46.08 → 45.24 ms (1.02×) |

**Small repeat.** In the small cells of the first hold, the "after" binary's
lane 1 p95 moved from 0.38 to 4.6 ms. Lane 1's code did not change, so that
hold was disturbed. A repeat hold (16:48–16:50 UTC, load 20%,
`screen-repeat-small/`) ran base and new11 interleaved twice, in opposite
orders. Lane 2, worse round, med / p95 / p99 in ms:

| Case | base run 1 | new11 run 1 | new11 run 2 | base run 2 |
|---|---|---|---|---|
| Small ×1 | 0.463 / 0.527 / 0.645 | 0.463 / 0.523 / 0.690 | 0.469 / 0.503 / 0.574 | 0.454 / 0.495 / 0.644 |
| Small ×10 | 3.524 / 4.364 / 6.329 | 3.558 / 4.823 / 6.554 | 3.351 / 3.950 / 5.776 | 3.429 / 4.306 / 5.943 |

Small is unchanged within noise: the mean of both runs is 0.459 → 0.466 ms
for ×1 and 3.477 → 3.455 ms for ×10. The small ×1 one-hit fell from
2.06 and 1.35 ms to 0.66 and 0.61 ms, because the pre-fault thread is no
longer spawned for small output.

**Verdict:**

- **Giant ×1, lane 2:** 7.57 → 6.32 ms at the median (−17%).
  - The development A/Bs agree: −15% to −20% in ab5 to ab7.
  - Against MeshLib it is 2.8× at the median (it was 2.3×).
  - p95 went from 2.2× to 2.6×.
  - The after p99 (14.6 ms) is one spike in round 1. Round 0's p99 was 8.45 ms.
- **Huge ×1:** 2.09 → 1.95 ms (−7%), 1.4× MeshLib.
- **Giant ×10 and huge ×10:** unchanged within noise. Giant ×10 is 45.2 against 46.1 ms, 3.6× MeshLib at the median and 3.9× at the max.
- **Medium ×1:** about 3% slower in this hold and in ab7 (0.84 → 0.87 ms, +0.025 ms). It does not stream, so the cost is probably the per-triangle arrival check in the inline volume sum. It is inside the hold-to-hold spread of the base (0.75–0.84 ms) but showed up in both same-hold A/Bs.
- **One-hits:** lower at small, medium, huge ×1 and both giants.
- **Not 5×:** no lane 2 cell reaches 5× MeshLib. MeshLib was faster in this session than on 2026-11-07, for example giant ×10 at 160.8 against 190.0 ms.
- **Lane 1** (gpu-only, code unchanged) is 12–14.7× MeshLib at giant and 7.3–8.8× at huge.
  - The base's giant ×10 lane 1 worse round (28.4 ms) is a disturbed round. Its other round was 12.6 ms.

**What remains:**

- **Giant ×1 (6.3 ms; 5× MeshLib needs 3.5 ms).**
  - The extraction and counter read take about 1.5 ms, and 8.6 MB at 2.85 GB/s take about 3.0 ms. That is 4.5 ms before any host work, so 5× needs fewer bytes.
  - The streamed decode now overlaps most of the host work with the link: 6.3 ms total against 4.5 ms for extraction plus transfer.
- **Giant ×10 (45 ms; 5× needs 32 ms).**
  - The link carries 86 MB in about 30 ms, so 5× needs both fewer bytes and an overlap of the 13 ms extraction.
  - A second queue, or a compute-to-copy overlap that wgpu does not expose on this backend, would be needed for the overlap.
- **Bytes:**
  - The packed triangles are 6 bytes per triangle, and the vertices are 12 bytes per vertex.
  - Any smaller encoding must be decoded from mapped memory, which reads at only 2.9–4.5 GB/s. It pays only if the decode is cheaper than the bytes it saves at 2.85 GB/s.
- **Freudenthal output is 3× MeshLib's triangle count:** this is still the structural handicap in every MeshLib comparison.

## Optimization round 3: lane 2 host side (w6, 2026-11-08)

Goal: raise lane 2 (`gpu-cpu`) against MeshLib at huge and giant. The output
contract is unchanged: same vertices, triangles, order and topology report as
`PreparedLevelSet::extract`, bit for bit.

### Where lane 2 spent its time

An instrumented build (env-gated timers, removed before the commit) split
`download_all` into phases. Means over the profile samples, in ms, inside the
GPU lock (14:35 to 14:37 UTC):

| Phase | giant ×1 | giant ×10 | huge ×10 |
|---|---|---|---|
| GPU extraction + counter read | 2.17 | 12.37 | 3.10 |
| Waits for download chunks | 2.30 | 20.54 | 6.00 |
| Host copy, unpack (rayon) | 2.31 | 21.46 | 5.94 |
| Signed-volume terms + sequential sum | 1.94 | 14.42 | 3.96 |
| Total | 9.02 | 70.73 | 20.20 |

Findings:

- **The chunk waits were a spin, not the link.** `read_with` waited with
  `finish_polled`, which spins until the *queue* is empty or 2 ms pass. The
  later chunks of the same download keep the queue busy, so every chunk but
  the last paid the full 2 ms spin. At giant ×10, 20.5 ms of the 70.7 ms were
  this spin.
- **The host, not PCIe, bounds the groups.** At giant ×10 all copies finish
  long before the host has decoded them. The host copy and unpack, and above
  all the per-member sequential volume sum (1.45 ms per giant member, run on
  the one decoding thread), set the pace. The machine was loaded by other
  agents' builds (CPU 60–95%), which slows every rayon step.

### Changes (kept)

A/B steps with `level-set-gpu-screen profile`. Values are lane 2 medians in
ms, and the times are UTC:

| Step | Hold | giant ×1 | giant ×10 | huge ×1 | huge ×10 |
|---|---|---|---|---|---|
| base `3b8fe309` | 14:35 | 8.98 | 70.56 | 2.42 | 20.62 |
| + chunk waits end on their own map callback | 14:35 (same hold) | 7.49 | 51.98 | 2.32 | 17.12 |
| the previous row again | 14:58 | 8.10 | 51.71 | 2.45 | 15.92 |
| + pre-faulted output, per-member volume threads, and vertex codes | 14:58 (same hold) | 6.93 | 44.30 | 2.35 | 16.47 |
| + pre-faulted output and per-member volume threads, without codes (two rounds) | 15:07 | 7.44, 7.49 | 46.7, 47.2 | 2.49, 2.10 | 17.1, 14.8 |

The final matrix below measures the whole kept set against the base binary in
the same holds.

1. **Chunk waits end on the chunk's own mapping callback**
   (`finish_polled_until` with a flag set by the `map_async` callback). This
   is how the other pipelined GPU readbacks in the crate already wait.
2. **Pre-faulted host output.** The next download allocates and touches the
   vertex and triangle vectors, at the last download's size, on other threads
   while the GPU extracts and the counters come back. Fresh pages otherwise
   fault inside the timed copy.
3. **Per-member volume threads.** In a group, every member but the last moves
   its vertices and triangles to its own thread for the signed-volume terms
   and the CPU's sequential f64 sum (in triangle order, so the result is
   unchanged). The decoding thread goes straight on to the next member. The
   last member keeps the chunk-interleaved sum.

### Rejected

- **A size threshold for the helper threads** (outputs under 32,768
  triangles skip the pre-fault and volume threads). It was no clear win in a
  same-hold A/B (15:38 to 15:41 UTC; lane 2 medians in ms, base / kept set /
  with threshold):
  - small ×1: 0.601 / 0.598 / 0.544;
  - small ×10: 4.393 / 4.545 / 4.542;
  - medium ×1: 1.079 / 0.941 / 0.992;
  - medium ×10: 9.573 / 6.389 / 6.775.
- **Vertex edge codes** (`rejected-vertex-codes-patch.py` in the results
  directory). The GPU wrote, per vertex, its crossing edge's lower lattice
  sample × 8 plus the corner step: 4 bytes instead of 12, a third of the
  vertex bytes (2.9 MB less per giant field). The host rebuilt each f32
  position with the CPU path's own f64 code (the same `interpolation`, the
  same `index / (n − 1)` quotients, `lerp`, world mapping and `as f32`), so
  it was bit-identical by construction. The GPU tests (native and
  `webgpu-default`) and the DX12/FXC compile test (587 s) passed. The A/B
  (two rounds, one hold, 15:07 to 15:08 UTC, codes / plain) was no clear win,
  because rebuilding on a loaded host costs about what the link saves:
  - giant ×1: 6.64 and 6.97 / 7.44 and 7.49;
  - giant ×10: 47.9 and 46.9 / 46.7 and 47.2;
  - huge ×1: 2.82 and 2.37 / 2.49 and 2.10;
  - huge ×10: 15.8 and 16.2 / 17.1 and 14.8.

  The shader and API stayed as they were.
- **Table-driven triangles** (case byte per active cell, host expands): not
  built. The host would need, for every triangle, the vertex ids of edges
  owned by neighbouring cells. That means a cell-to-active-index map plus a
  replay of the per-cell polygonization and the f64 orientation test. That
  is CPU work of the same order as the 4.3 MB of triangle bytes it would
  save at giant, on a host that is already the bottleneck.

### Final matrix (`level-set-gpu-screen SCALE COPIES SAMPLES`)

- **Protocol:** as for the earlier matrices.
  - Two rounds in opposite lane orders.
  - The GPU lanes keep the worse round and the CPU lane keeps the better.
  - One-hit is the first call of round 0.
  - The last call of every GPU lane is compared bit for bit with the CPU result: every cell matched, and every process exited 0.
- **Binaries:**
  - "before" is base `3b8fe309`, with env-gated timers that were inactive here;
  - "after" is the committed change.
- **Same-hold A/B:** before and after ran interleaved, case by case, inside the same holds:
  - giant 15:14 to 15:18 UTC;
  - huge 15:24 to 15:25;
  - small and medium 15:30 to 15:31.
- **Machine load:** the CPU was at 60–95% from other agents' builds. The CPU lane shows it: giant ×1 took 264–311 ms, against 222 ms on 2026-11-07.
- **MeshLib:** the columns are the 2026-11-07 `v2-meshlib` run, with the same fixtures and the same machine.
- **Raw data:** `benchmarks/results/2026-11-08-windows-w6-level-set/screen/`.

Times (ms; lanes 1 and 3 and the one-hits of the "after" binary):

| Case | Tris (ours / MeshLib) | lane 2 gpu-cpu one-hit before → after | lane 2 gpu-cpu med / p95 / p99 before | lane 2 gpu-cpu med / p95 / p99 after | lane 1 gpu-only med / p95 / p99 after | lane 3 cpu-only one-hit, med / p95 / p99 | MeshLib one-hit, med / p95 / p99 |
|---|---|---|---|---|---|---|---|
| Small ×1 | 11,236 / 3,748 | 0.645 → 2.016 | 0.583 / 0.850 / 4.149 | 0.484 / 0.597 / 0.652 | 0.275 / 0.320 / 0.397 | 2.665, 2.121 / 2.594 / 2.800 | 1.320, 0.179 / 0.721 / 0.808 |
| Small ×10 | 11,236 / 3,748 | 4.392 → 3.996 | 3.713 / 4.176 / 6.230 | 3.935 / 4.371 / 6.828 | 1.942 / 2.138 / 2.334 | 19.90, 19.98 / 21.79 / 22.50 | 5.990, 1.672 / 3.136 / 3.499 |
| Medium ×1 | 44,912 / 14,992 | 1.082 → 2.263 | 0.849 / 0.971 / 1.286 | 0.841 / 1.024 / 3.191 | 0.277 / 0.287 / 0.301 | 9.407, 9.864 / 11.97 / 13.89 | 3.395, 0.658 / 1.388 / 1.649 |
| Medium ×10 | 44,912 / 14,992 | 10.13 → 5.933 | 8.358 / 9.459 / 10.97 | 6.045 / 7.786 / 10.58 | 1.950 / 2.041 / 2.062 | 101.9, 91.89 / 100.2 / 103.5 | 11.76, 5.232 / 6.571 / 7.748 |
| Huge ×1 | 179,952 / 60,152 | 2.601 → 2.157 | 2.893 / 7.940 / 13.80 | 2.116 / 2.348 / 2.432 | 0.439 / 0.454 / 2.337 | 50.91, 46.12 / 66.00 / 75.18 | 12.76, 3.356 / 4.126 / 4.671 |
| Huge ×10 | 179,952 / 60,152 | 21.57 → 14.55 | 22.79 / 24.29 / 24.87 | 15.46 / 17.63 / 19.51 | 3.345 / 3.564 / 3.652 | 518.2, 473.1 / 505.8 / 505.8 | 52.84, 32.81 / 40.22 / 42.06 |
| Giant ×1 | 716,280 / 239,372 | 8.433 → 8.143 | 8.314 / 8.889 / 8.914 | 7.798 / 8.787 / 9.530 | 1.474 / 1.627 / 1.628 | 275.5, 311.0 / 335.9 / 337.9 | 26.05, 20.75 / 25.03 / 25.03 |
| Giant ×10 | 716,280 / 239,372 | 73.50 → 47.94 | 81.72 / 98.89 / 98.89 | 47.22 / 50.04 / 50.04 | 13.61 / 13.97 / 13.97 | 3008.1, 2658.9 / 2777.2 / 2777.2 | 241.6, 190.0 / 223.3 / 223.3 |

The CPU lane runs unchanged code in both binaries. The base binary's own
medians from the same holds:

| Case | lane 1 gpu-only (ms) | lane 3 cpu-only (ms) |
|---|---|---|
| small ×1 | 0.264 | 2.13 |
| small ×10 | 1.86 | 20.4 |
| medium ×1 | 0.274 | 9.65 |
| medium ×10 | 2.17 | 92.9 |
| huge ×1 | 0.417 | 44.9 |
| huge ×10 | 3.57 | 469 |
| giant ×1 | 1.58 | 264 |
| giant ×10 | 13.1 | 2982 |

Lane 1 did not change, as expected: the GPU passes are untouched.

Speedups (lane 2 before and after, against MeshLib and the CPU lane; median, p95, p99):

| Case | lane 2 vs MeshLib before (med, p95, p99) | lane 2 vs MeshLib after (med, p95, p99) | lane 2 vs cpu-only after | lane 1 vs MeshLib after | lane 1 vs cpu-only after | lane 2 change (median) | 5× lane 2 after: MeshLib / CPU |
|---|---|---|---|---|---|---|---|
| Small ×1 | 0.3×, 0.8×, 0.2× | 0.4×, 1.2×, 1.2× | 4.4×, 4.3×, 4.3× | 0.7×, 2.3×, 2.0× | 7.7×, 8.1×, 7.0× | 0.583 → 0.484 ms (1.20×) | no / no |
| Small ×10 | 0.5×, 0.8×, 0.6× | 0.4×, 0.7×, 0.5× | 5.1×, 5.0×, 3.3× | 0.9×, 1.5×, 1.5× | 10.3×, 10.2×, 9.6× | 3.713 → 3.935 ms (0.94×) | no / yes |
| Medium ×1 | 0.8×, 1.4×, 1.3× | 0.8×, 1.4×, 0.5× | 11.7×, 11.7×, 4.4× | 2.4×, 4.8×, 5.5× | 35.7×, 41.7×, 46.1× | 0.849 → 0.841 ms (1.01×) | no / yes |
| Medium ×10 | 0.6×, 0.7×, 0.7× | 0.9×, 0.8×, 0.7× | 15.2×, 12.9×, 9.8× | 2.7×, 3.2×, 3.8× | 47.1×, 49.1×, 50.2× | 8.358 → 6.045 ms (1.38×) | no / yes |
| Huge ×1 | 1.2×, 0.5×, 0.3× | 1.6×, 1.8×, 1.9× | 21.8×, 28.1×, 30.9× | 7.6×, 9.1×, 2.0× | 105.0×, 145.5×, 32.2× | 2.893 → 2.116 ms (1.37×) | no / yes |
| Huge ×10 | 1.4×, 1.7×, 1.7× | 2.1×, 2.3×, 2.2× | 30.6×, 28.7×, 25.9× | 9.8×, 11.3×, 11.5× | 141.4×, 141.9×, 138.5× | 22.790 → 15.460 ms (1.47×) | no / yes |
| Giant ×1 | 2.5×, 2.8×, 2.8× | 2.7×, 2.8×, 2.6× | 39.9×, 38.2×, 35.5× | 14.1×, 15.4×, 15.4× | 210.9×, 206.4×, 207.5× | 8.314 → 7.798 ms (1.07×) | no / yes |
| Giant ×10 | 2.3×, 2.3×, 2.3× | 4.0×, 4.5×, 4.5× | 56.3×, 55.5×, 55.5× | 14.0×, 16.0×, 16.0× | 195.4×, 198.8×, 198.8× | 81.722 → 47.217 ms (1.73×) | no / yes |

**Verdict on lane 2:**

- **Against the CPU:** lane 2 now clears 5× from small ×10 upward. Huge reaches 22–31× and giant 38–56×.
- **Against MeshLib:** lane 2 still misses 5× in every cell.
  - The best cell is giant ×10: 4.0× at the median and 4.5× at p95/p99. It was 2.3×.
  - Giant ×1 is at 2.7×.
  - Huge is at 1.6–2.3×.
  - At small and medium, MeshLib is still faster.
- **Repeat of small and medium:** a second same-hold run (15:38 UTC, `screen-repeat-small-medium/`) confirms the medium ×10 gain (9.57 → 6.39 ms). It also confirms that small ×10 does not improve (4.39 → 4.55 ms, inside the noise of that cell).
- **Small and medium one-hits:** the higher "after" one-hits at small and medium ×1 are single first calls, the only sample of their kind. The repeat run measured 0.84 → 3.00 ms (small ×1) and 1.17 → 2.00 ms (medium ×1). It is probably the first call after the lane switch starting the two pre-fault threads.

**What remains:**

- **Giant ×1 (7.8 ms against MeshLib's 20.7 ms).** The GPU extraction and counter read take about 1.5 ms. The 8.6 MB download takes about 2.6 ms at Gen1 speed. The host copy and unpack, and the sequential volume sum of the last member, take about 3 ms more on a loaded CPU. 5× needs 4.15 ms in total, which means cutting both the bytes and the host work.
  - Vertex codes cut the bytes but cost host work. They were not a clear win.
- **Giant ×10 (47 ms against MeshLib's 190 ms).** The extraction of all ten members (13.6 ms) still finishes before the first byte is copied. Speculative copies, sized from the last extraction's counts and submitted with the extraction member by member, would overlap the members' compute with the earlier members' download. That was not attempted here.
- **Huge (2.1 ms ×1, 15.5 ms ×10, against MeshLib's 3.4 and 32.8 ms).** The submission and map round trips and the host decode dominate. At huge ×1, even lane 1 alone (0.44 ms) leaves only 0.23 ms for 2.2 MB of download if lane 2 is to reach 5×. The Gen1 link needs about 0.65 ms for those bytes.
- **The output is 3× MeshLib's triangle count.** Freudenthal tetrahedra give about three times the triangles of marching cubes, and the CPU contract requires them. This is the structural handicap in every MeshLib comparison.

## Matrix of round 2 (2026-11-07, `level-set-gpu-screen SCALE COPIES SAMPLES`)

The round 3 section above supersedes these numbers for lane 2.

### Setup

- **Hardware:** Windows 11, Ryzen 9 7950X, RTX 4090 through wgpu/Vulkan on a **PCIe Gen1 x16 link** (about 3 GB/s readback, measured below).
- **Build:** release build of `3941c61c`.
- **Field:** each member is an offset-sphere field rounded to f32.
- **Sizes:** small 33³ samples, medium 65³, huge 129³, giant 256³ (the default `LevelSetLimits` maximum).
- **×10:** 10 different fields per call. The GPU lanes extract all 10 in one submission.

### The three lanes

- **lane 1 `gpu-only`** (resident output):
  - Calls `extract_resident_group`, then `wait_retain` for every member.
  - The clock stops at the fence and the 64-byte counter read.
  - Mesh and topology stay on the GPU.
- **lane 2 `gpu-cpu`** (continuous emit):
  - The same as lane 1, plus `download_all`.
  - Every call ends with every member's full `LevelSetMesh` (vertices, triangles, counts, `TopologyReport`) in host memory.
  - Calls run back to back with no pipelining across calls. Within a call, the download is streamed.
  - Sustained time per field = median / copies.
- **lane 3 `cpu-only`**: `PreparedLevelSet::extract` per member.

### Protocol

- Each lane gets at least 3 warmup calls and at least 500 ms of warmup.
- There are two rounds, in opposite lane orders. The tables keep the *worse* round for the GPU lanes and the *better* round for the CPU lane.
- "One-hit" is the first timed call of round 0. Lane 1 runs first of the GPU lanes, so its one-hit includes growing the output buffers.
- The last call of every GPU lane is compared bit for bit with the CPU result. Every cell matched.
- Timing ran inside the global GPU lock, in coordinator-reserved turns:
  - small to huge: 15:14:10 to 15:15:33;
  - giant: 15:17:03 to 15:17:58.
- Other agents were compiling at the time, so the CPU was not idle.

### MeshLib

- The MeshLib side is `marchingCubesAsTriMesh(SimpleVolume)`, built from the pinned `9009f675` MRVoxels source (`benchmarks/adapters/meshlib-level-set`).
- It runs on the identical f32 samples, with `lessInside`, the origin shifted by half a voxel, and TBB-multithreaded CPU.
- It ran right after the matrix, outside the GPU lock (it uses the CPU only).
- Trueform has no volumetric iso-surfacing, so it is not compared.

### Raw data

Raw JSON is in `benchmarks/results/2026-11-07-windows-levelset/`:

| Directory | Contents |
|---|---|
| `v2-screen/` | this matrix, lanes 1–3 |
| `v2-meshlib/` | the MeshLib run for this matrix |
| `screen/`, `meshlib/` | the first version (`57530871`), kept for comparison |
| `meshlib-run1/` | an earlier MeshLib run from the first version |

### Times (ms)

| Case | Tris (ours / MeshLib) | One-hit ms: cpu-only / gpu-only / gpu-cpu / MeshLib | lane 3 cpu-only med / p95 / p99 | lane 1 gpu-only med / p95 / p99 | lane 2 gpu-cpu med / p95 / p99 | MeshLib med / p95 / p99 |
|---|---|---|---|---|---|---|
| Small ×1 | 11,236 / 3,748 | 2.143 / 2.703 / 0.544 / 1.320 | 1.928 / 1.983 / 2.020 | 0.263 / 0.283 / 0.315 | 0.502 / 0.543 / 0.562 | 0.179 / 0.721 / 0.808 |
| Small ×10 | 11,236 / 3,748 | 20.770 / 3.458 / 4.510 / 5.990 | 20.323 / 21.198 / 21.892 | 1.858 / 2.031 / 2.125 | 3.793 / 4.809 / 6.039 | 1.672 / 3.136 / 3.499 |
| Medium ×1 | 44,912 / 14,992 | 9.049 / 1.304 / 0.949 / 3.395 | 9.391 / 10.060 / 10.556 | 0.264 / 0.292 / 0.298 | 0.944 / 1.125 / 3.054 | 0.658 / 1.388 / 1.649 |
| Medium ×10 | 44,912 / 14,992 | 103.7 / 9.621 / 9.141 / 11.756 | 91.844 / 98.339 / 99.457 | 2.015 / 2.363 / 2.466 | 8.789 / 9.416 / 10.611 | 5.232 / 6.571 / 7.748 |
| Huge ×1 | 179,952 / 60,152 | 44.920 / 1.827 / 3.122 / 12.763 | 47.944 / 59.996 / 68.766 | 0.409 / 0.438 / 0.442 | 2.692 / 2.871 / 2.873 | 3.356 / 4.126 / 4.671 |
| Huge ×10 | 179,952 / 60,152 | 494.0 / 54.441 / 20.661 / 52.841 | 472.0 / 499.7 / 499.7 | 3.432 / 3.698 / 3.698 | 20.733 / 27.367 / 27.367 | 32.814 / 40.224 / 42.064 |
| Giant ×1 | 716,280 / 239,372 | 227.2 / 24.796 / 8.035 / 26.053 | 221.9 / 233.0 / 233.0 | 1.423 / 1.454 / 1.454 | 8.054 / 9.550 / 9.550 | 20.747 / 25.031 / 25.031 |
| Giant ×10 | 716,280 / 239,372 | 2306.7 / 309.5 / 67.769 / 241.6 | 2231.2 / 2255.6 / 2255.6 | 13.468 / 13.518 / 13.518 | 67.732 / 72.477 / 72.477 | 190.0 / 223.3 / 223.3 |

- **Triangle counts** are per member. Freudenthal six-tetrahedra extraction emits about **3× the triangles** of MeshLib's marching cubes for the same field (giant: 716,280 against 239,372). That is the CPU contract the GPU reproduces exactly.

### Speedups (median, p95, p99) and the 5× verdict

| Case | lane 1 gpu-only vs cpu-only | lane 2 gpu-cpu vs cpu-only | lane 1 gpu-only vs MeshLib | lane 2 gpu-cpu vs MeshLib | lane 2 sustained ms per field | 5x verdict (lane 2, median) |
|---|---|---|---|---|---|---|
| Small ×1 | 7.3×, 7.0×, 6.4× | 3.8×, 3.6×, 3.6× | 0.7×, 2.5×, 2.6× | 0.4×, 1.3×, 1.4× | 0.502 | CPU no, MeshLib no |
| Small ×10 | 10.9×, 10.4×, 10.3× | 5.4×, 4.4×, 3.6× | 0.9×, 1.5×, 1.6× | 0.4×, 0.7×, 0.6× | 0.379 | CPU yes, MeshLib no |
| Medium ×1 | 35.5×, 34.5×, 35.4× | 9.9×, 8.9×, 3.5× | 2.5×, 4.8×, 5.5× | 0.7×, 1.2×, 0.5× | 0.944 | CPU yes, MeshLib no |
| Medium ×10 | 45.6×, 41.6×, 40.3× | 10.4×, 10.4×, 9.4× | 2.6×, 2.8×, 3.1× | 0.6×, 0.7×, 0.7× | 0.879 | CPU yes, MeshLib no |
| Huge ×1 | 117.2×, 137.1×, 155.8× | 17.8×, 20.9×, 23.9× | 8.2×, 9.4×, 10.6× | 1.2×, 1.4×, 1.6× | 2.692 | CPU yes, MeshLib no |
| Huge ×10 | 137.5×, 135.1×, 135.1× | 22.8×, 18.3×, 18.3× | 9.6×, 10.9×, 11.4× | 1.6×, 1.5×, 1.5× | 2.073 | CPU yes, MeshLib no |
| Giant ×1 | 156.0×, 160.3×, 160.3× | 27.6×, 24.4×, 24.4× | 14.6×, 17.2×, 17.2× | 2.6×, 2.6×, 2.6× | 8.054 | CPU yes, MeshLib no |
| Giant ×10 | 165.7×, 166.9×, 166.9× | 32.9×, 31.1×, 31.1× | 14.1×, 16.5×, 16.5× | 2.8×, 3.1×, 3.1× | 6.773 | CPU yes, MeshLib no |

**Against the CPU:**

- Lane 2 (host-facing) clears 5× from small ×10 upward:
  - medium: 9.9–10.4×
  - huge: 17.8–23×
  - giant: 28–33×
- Small ×1 is round-trip bound: 3.8× (a 33³ field is under 2 ms of CPU work).
- Lane 1 reaches 7–166×.

**Against MeshLib:**

- **Lane 1 clears 5× at huge and giant:** 8.2–9.6× at huge, 14–15× at giant (median).
- **Lane 2 misses 5× in every cell:** 1.2–1.6× at huge, 2.6–2.8× at giant (up to 3.1× at p95/p99). At small and medium, MeshLib is faster than lane 2.

Why lane 2 misses:

- At giant, the readback still moves 8.6 MB per field:
  - vertices: 358,142 × 12 B;
  - triangles: 716,280 × 6 B of packed offsets, plus block bases.
- The PCIe Gen1 link moves that in about 3 ms.
- The output is also 3× MeshLib's triangle count, as the CPU contract requires.
- MeshLib's whole call takes 20.7 ms. So even with every other cost removed, lane 2 could not exceed about 7× at giant ×1.
- Small and medium fields are dominated by fixed submission and map latency.

## Optimization round 2 (`57530871` to `3941c61c`)

### Profile of the first version

Lane 2, giant ×1, 13.1 ms in total. These are real timings (instrumented build, inside the lock):

| Part | ms |
|---|---|
| GPU extraction + counter read | 4.97 |
| Copy of 12.9 MB to mappable memory, and map | 4.51 |
| Copy out of the mapping | 1.50 |
| Volume terms (parallel, incl. allocation) | 1.0 |
| Sequential f64 volume sum | 0.8 |

The copy works out to 2.9 GB/s.

GPU stages, as cumulative lane-1 medians from stage-truncated runs:

| Up to stage | Cumulative ms |
|---|---|
| classify + count + scan | 0.57 |
| emit_cells | 0.79 |
| vertices | 1.30 |
| **emit_triangles** | **5.20** |
| face_conflicts + degenerate | about 5.2 |

So emit_triangles took 3.9 ms, almost all of it the binary64 orientation test.

### Changes

Each change was kept only after a same-lock A/B. Median ms, with the rows listed in the order the changes were applied:

| Change | gpu-only giant ×1 | gpu-cpu giant ×1 | gpu-only giant ×10 | gpu-cpu giant ×10 | gpu-cpu huge ×1 |
|---|---|---|---|---|---|
| first version | 5.59 | 14.07 | 49.6 | 134.1 | 3.77 |
| + f32-certified orientation | 1.88 | 10.03 | 15.0 | 90.7 | 2.79 |
| + chunked streaming download (3 MiB) | 1.77 | 8.98 | 14.95 | 79.9 | 2.64 |
| + u16 block-packed triangles | 1.79 | 8.17 | 15.2 | 69.1 | 2.63 |
| + f32 degenerate screen | 1.62 | 8.08 | 13.05 | 69.5 | 2.40 |

- **Rejected:**
  - Smaller download chunks were slower. At giant ×10, gpu-cpu took 83.5 ms with 1 MiB chunks, 88.3 ms with 512 KiB and 98.1 ms with 256 KiB, against 69.5 ms with 3 MiB.
- **Not done:**
  - A GPU signed-volume sum: it cannot reproduce the CPU's sequential rounding bit for bit.
  - Vertex welding: vertices were already shared.
  - Parametric (edge, t) vertices: rebuilding them would cost the host about as much as the 3.3 MB it saves on the bus.

### What lane 2 spends now

Lane 2, giant ×1, 8.05 ms. This split is derived from the A/B steps and the measured copy rate, not separately profiled:

| Part | ms |
|---|---|
| GPU extraction | 1.4 |
| Copy of 8.6 MB | about 3 |
| Remainder | about 3.5 |

The remainder covers:

- the counter round trip;
- per-chunk map latency;
- first-touch page faults of the freshly allocated 12.9 MB output;
- the last chunk's copy plus the sequential volume sum.

### Shader compile cost

- **Vulkan:** the ten pipelines compile in `level_set_kernels()` once per device, outside every timed region.
  - The NVIDIA driver caches them on disk. The first `gpu_level_set` test run after a shader change took 36–61 s, against 3 s with the cache warm.
- **DX12/FXC:** `tests/gpu_level_set_dx12.rs` compiles all ten entries with `Dx12Compiler::Fxc`.
  - On `3941c61c` it passes in **455 s** cold. The first version took 400 s, and the serial-emission version before it 863 s.
  - FXC optimizes the large soft binary64 code slowly.
  - Applications on DX12 should compile once and keep the kernels, or use DXC.

# GPU convex Minkowski sums vs CPU and Manifold (2026-11-07)

`GpuConvexMinkowski` ([gpu_minkowski.rs](../../crates/crater/src/gpu_minkowski.rs),
[gpu_minkowski.wgsl](../../crates/crater/src/shaders/gpu_minkowski.wgsl))
returns exactly the result of `convex_minkowski_prepared` (inventory row 31)
for convex sums and differences. That covers the hull geometry, the
`vertex_sources` ranks among the sorted distinct candidates, the
`input_disposition` of every distinct candidate, facet sources, the full
sorted `vertex_provenance`, the pair counts, and every error, including the
`ResourceLimit` errors and their `actual` values.

**Current numbers are in the [Follow-up round](#follow-up-round-92c63d59)
at the end of this page.** The tables in between are the first round
(6f533e15).

## API

- `GpuConvexMinkowski::new(&GpuMeshDevice)`.
- `prepare_operand(&PreparedMinkowskiOperand)`, `prepare_points` and
  `prepare_asset` return a `GpuMinkowskiOperand`. It holds the unique points
  on the device and their extremes in 2 x 2304 directions (computed once).
- `minkowski_prepared(left, right, op, options)`: the full
  `ConvexMinkowskiResult` in host memory. This is the **gpu-cpu** lane.
- `minkowski_geometry_resident(...)` -> `GpuMinkowskiGeometry`:
  - the hull geometry, plus a resident `GpuMinkowskiMesh`
    (`position_buffer` holds `[f32; 4]`, `triangle_buffer` holds
    `[u32; 3]`);
  - complete at its fence;
  - skips ranks, dispositions and provenance, so their two resource limits
    are not evaluated;
  - **GPU->CPU emit:** `GpuMinkowskiMesh::download() -> Mesh`.

  This is the **gpu-only** lane.
- `minkowski_prepared_group(&[(left, right, op)], options)`: the full
  results of several calls in member order. Natively, up to 3 members run
  at once on worker threads, each with its own pooled scratch, so one
  member's CPU hull overlaps the next member's GPU passes. Each result
  equals its single call's. This is the **gpu-cpu (grouped)** lane. On
  wasm the members run one after another.
- One-shot calls: `minkowski_points`, `minkowski_mesh_vertices` and
  `convex_minkowski_points_gpu`. `last_call_used_gpu()` reports whether the
  last call took the GPU path.

### Served inputs; everything else takes the CPU path

Operands are served when all of the following hold:

- Every coordinate is 0 or has a magnitude in [2^-100, 2^59]. Every candidate
  `fl(a ± b)` is then a normal f32 below 2^60, so the GPU rounds bit for bit
  like the CPU even on drivers that flush subnormals. An XOR-opaque zero
  keeps the driver from reassociating, and zero is made canonical.
- There are at least `GPU_MINIMUM_PAIRS` = 65,536 pairs.
- The pair count + 1 fits in u32.
- The hash table fits the device's binding limits (including WebGPU default
  limits).

Everything else, including Small (5,784 pairs), runs `convex_minkowski_prepared`.

## Design

1. **Inner polytopes.** The operands' extremes in 256 coarse and 2048 fine
   Fibonacci directions are paired: the right operand's extremes are negated
   for Difference. They give candidate points that lie on the hull, and
   `convex::gpu_support::inner_polytope` builds an inner polytope from them:
   512 faces in 2 tiles, and 4096 faces in 16 tiles with direction cells.
   The polytopes are cached per (left, right, operation).
2. **Classify.** `classify` tests all P pairs against the coarse polytope,
   4 pairs per thread. `fine_args` sizes an indirect dispatch, and the
   candidates that are not certainly inside are tested against the fine
   polytope. The face tests are certified f32 tests, and an uncertain pair
   survives. Output: the survivors as (pair, cells).
3. **Survivor hull (CPU).** The distinct survivors plus the 2048 fine extreme
   points are sorted into R, an order-preserving subsequence of the sorted
   distinct candidates C. Every hull vertex of C is in R, so
   `hull(R) = hull(C)`. If R has at most 8192 points it is hulled directly
   with `convex_hull_3d`; otherwise it is hulled per direction cell
   (`hull_3d_from_survivors`), falling back to `convex_hull_3d(R)`.
4. **Distinct-candidate ranks (GPU, overlapped with step 3).**
   - `insert` hashes every pair into an open-addressing table keyed by
     candidate bits (2·P slots, a power of two).
   - `rank` binary-searches every occupied slot's key among the hull
     vertices' sorted keys, into a histogram. The histogram lives in
     workgroup memory when there are fewer than 2048 hull vertices.
   - U = the histogram sum, and rank(k) = inclusive prefix(k) - 1. This
     gives the CPU's `vertex_sources` without sorting P candidates.
5. **Assembly.** Facet sources and `input_disposition` follow, U entries
   long: the vector is prefilled on a worker thread and truncated to U.
   Provenance expands each survivor pair through `point_sources`, so the
   original duplicate pairs are included, sorted as on the CPU. The unique
   and provenance limits are checked with the CPU's `actual = limit + 1`
   semantics.

`std::sync::Mutex` guards are never held across `.await`. Scratch buffers
are leased out of the mutex for the call and returned only on success.

## Benchmark

**Command:**
`minkowski-gpu-screen SCALE COPIES SAMPLES WARMUPS`
([source](../../crates/crater-bench/src/bin/minkowski-gpu-screen.rs)).

**Inputs:**
- Left: the deformed-sphere fixture, as unique vertices:

  | Size | Grid | Points |
  | --- | --- | ---: |
  | Small | 32x16 | 482 |
  | Medium | 160x96 | 15,202 |
  | Huge | 512x512 | 261,634 |
  | Giant | 1152x1152 | 1,325,954 |

- Right: a 12-vertex icosahedron of radius 0.05.
- Operation: Sum.
- Limits: 2^26.

**Timing:**
- Operands are prepared outside the clock: 6-7 ms Small/Medium, 22 ms Huge,
  91 ms Giant.
- x10 means 10 calls back to back per sample, and the x10 time is per
  sample.
- one-hit is the first call of a lane, including first-use buffer growth.
- Every lane's last call is checked against `convex_minkowski_prepared`. The
  gpu-only lane downloads its mesh after the clock for that check.

**Machine:** RTX 4090 on a PCIe Gen1 x16 link, Vulkan, 32 rayon threads.
Other agents were compiling, so CPU-bound stages carry load noise.

**Manifold** ([adapter](../adapters/manifold-minkowski-timing/main.cpp)):
- `native-prepared` prebuilds both operand hulls, then times
  `MinkowskiSum` + `GetMeshGL`.
- `native-full` also hulls both operands inside the clock.
- For convex operands, Manifold hulls all pair sums. The operand contains the
  origin, so this is the same set.
- Manifold returns no provenance or dispositions, so it does less work than
  the gpu-cpu lane.

Trueform and MeshLib have no Minkowski sum.

Raw JSON: results/2026-11-07-windows-minkowski/.
Every Manifold vs GPU comparison below uses Manifold `native-prepared`.

### Lanes (median ms; ratios are the other lane's median / this lane's)

| Size | Pairs | Lane | one-hit | median | p95 | p99 | vs cpu-only | vs Manifold |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small x1 | 5,784 | gpu-only (CPU path) | 2.13 | 1.25 | 1.59 | 1.62 | 0.91x | 1.14x |
| | | gpu-cpu (CPU path) | 1.13 | 1.12 | 1.44 | 1.71 | 1.02x | 1.28x |
| | | cpu-only | 1.18 | 1.14 | 1.61 | 1.62 | - | 1.25x |
| | | Manifold prepared / full | 1.51 / 2.89 | 1.43 / 1.82 | 1.60 / 1.95 | 1.61 / 2.12 | | |
| Small x10 | | gpu-only (CPU path) | 15.29 | 12.49 | 13.87 | 14.12 | 1.04x | 0.87x |
| | | gpu-cpu (CPU path) | 12.42 | 13.72 | 16.44 | 17.51 | 0.95x | 0.80x |
| | | cpu-only | 12.62 | 12.99 | 14.86 | 15.32 | - | 0.84x |
| | | Manifold prepared / full | 10.49 / 18.91 | 10.91 / 15.97 | 12.01 / 16.83 | 12.47 / 17.37 | | |
| Medium x1 | 182,424 | gpu-only | 5.18 | 2.92 | 3.40 | 3.41 | 12.9x | 2.23x |
| | | gpu-cpu | 3.89 | 3.50 | 4.14 | 4.23 | 10.7x | 1.86x |
| | | cpu-only | 37.56 | 37.58 | 50.69 | 58.72 | - | 0.17x |
| | | Manifold prepared / full | 6.75 / 10.99 | 6.51 / 9.97 | 7.01 / 10.79 | 7.27 / 11.07 | | |
| Medium x10 | | gpu-only | 35.92 | 34.18 | 43.34 | 43.34 | 11.2x | 1.59x |
| | | gpu-cpu | 50.07 | 57.70 | 101.92 | 101.92 | 6.65x | 0.94x |
| | | cpu-only | 525.75 | 383.71 | 497.92 | 497.92 | - | 0.14x |
| | | Manifold prepared / full | 57.75 / 107.76 | 54.21 / 88.96 | 55.86 / 111.47 | 55.86 / 111.47 | | |
| Huge x1 | 3,139,608 | gpu-only | 26.67 | 19.23 | 21.83 | 21.84 | 49.2x | 617x |
| | | gpu-cpu | 17.63 | 25.16 | 38.13 | 38.43 | 37.6x | 471x |
| | | cpu-only (4 samples) | 1084.5 | 946.5 | 1084.5 | 1084.5 | - | 12.5x |
| | | Manifold prepared / full (2 samples) | 11856 / 12580 | 11856 / 12424 | 11870 / 12580 | 11870 / 12580 | | |
| Huge x10 | | gpu-only | 184.19 | 148.53 | 163.33 | 163.33 | 61.1x | not run |
| | | gpu-cpu | 156.13 | 216.14 | 248.74 | 248.74 | 42.0x | not run |
| | | cpu-only (1 sample) | 9075 | 9075 | 9075 | 9075 | - | |
| Giant x1 | 15,911,448 | gpu-only | 94.94 | 72.14 | 81.00 | 81.00 | 76.8x | 1185x |
| | | gpu-cpu | 77.10 | 73.36 | 94.51 | 94.51 | 75.5x | 1166x |
| | | cpu-only (1 sample) | 5542 | 5542 | 5542 | 5542 | - | 15.4x |
| | | Manifold prepared / full (1 sample) | 85511 / 87398 | | | | | |
| Giant x10 | | gpu-only | 769.42 | 697.62 | 779.40 | 779.40 | 71.4x | not run |
| | | gpu-cpu | 647.12 | 622.25 | 783.08 | 783.08 | 80.1x | not run |
| | | cpu-only (1 sample) | 49814 | 49814 | 49814 | 49814 | - | |

Manifold x10 was not run for Huge and Giant: one Huge call alone takes 12 s,
and one Giant call takes 86 s. A lock hold is limited to about 3 min.

**Sustained gpu-cpu per call** (x10 median / 10):

| Size | Per call | Note |
| --- | ---: | --- |
| Small | 1.37 ms | CPU path |
| Medium | 5.77 ms | |
| Huge | 21.6 ms | |
| Giant | 62.2 ms | |

The full result of one call is in host memory before the next call starts.
There is no pipelining across calls.

### Output sizes

| Size | Hull vertices (ours = CPU) | Manifold vertices |
| --- | ---: | ---: |
| Small | 214 | 214 |
| Medium | 1,130 | 1,130 |
| Huge | 11,134 | 11,225 |
| Giant | 49,407 | 49,602 |

Our hull is exact and drops coplanar points. Manifold's QuickHull keeps some
points that are within its tolerance of a face, so it returns slightly more
vertices on the finely tessellated inputs.

## 5x verdict (gpu-cpu lane)

| Size | vs cpu-only | vs Manifold |
| --- | --- | --- |
| Small | Misses (CPU path by design, below 65,536 pairs) | Misses |
| Medium | Passes (10.7x at x1, 6.7x at x10) | Misses (1.86x at x1, 0.94x at x10) |
| Huge | Passes (37.6x / 42x) | Passes (471x at x1) |
| Giant | Passes (75.5x / 80x) | Passes (1166x at x1) |

**Why Medium misses against Manifold.**
- The problem is small: 182K pairs, about 1.2K survivors and about 3.2K
  points in R.
- The call is bound by round trips and the CPU hull. Per call it does a
  classify submit and readback, the survivor hull on the CPU, a rank submit
  and readback, and assembly.
- A stage trace from before the polytope cache and direct-hull threshold
  measured 0.9 ms for classify plus readback, 0.45 ms for histogram
  readback, and 0.4-1.8 ms for assembly. The cache removed 1.6 ms per call.
- The gpu-cpu lane also builds provenance and dispositions for all 182K
  candidates, which Manifold does not produce.
- At x10, the per-call cost rises from 3.5 to 5.8 ms. The x10 p95 is
  102 ms, which points to host load noise and allocator pressure from the
  full result vectors. This was not investigated further.

**Small** stays on the CPU path. It is round-trip bound at 5.8K pairs.

## Where the time goes on large inputs

Stage times are from `CRATER_MINKOWSKI_TRACE=1`, gpu-cpu lane, Giant x1,
measured before the polytope cache. The cache removed about 3 ms of the
inner-polytope stage on Giant.

| Stage | Where | Time |
| --- | --- | ---: |
| Classify of 15.9M pairs + survivor readback | GPU | 11-14 ms |
| Survivor hull of about 77K survivors | CPU | 60-78 ms |
| Histogram readback (rank overlaps the hull) | GPU | 5.6-8 ms |
| Assembly | CPU | 7-10 ms |

The CPU survivor hull is on the critical path of both GPU lanes. The
gpu-only lane still hulls R on the CPU, then uploads the mesh. That is why
gpu-only and gpu-cpu are close on Giant: gpu-cpu skips the upload but adds
assembly, and the rank pass runs while the hull is being computed. The next
step would be a GPU hull of R, or a further inner polytope that cuts the
survivors.

## Tests

| Test | Result |
| --- | --- |
| `tests/gpu_minkowski.rs` | 3/3 |
| `tests/gpu_minkowski_webgpu_limits.rs` (`CRATER_GPU_LIMITS=webgpu-default`) | 1/1 |
| `tests/gpu_minkowski_dx12.rs` | 1/1 |
| `mesh_minkowski` | green |
| `gpu_convex` | green |
| wasm32 `cargo check --features gpu` | green |

**`tests/gpu_minkowski.rs`** checks points, prepared operands, the resident
geometry and `download()` exactly against the CPU. Cases:
- volumetric inputs: spheres, a fine sphere on the per-cell path, random
  clouds, lattices;
- duplicates and signed zeros;
- rounding collisions at 3e6;
- box and thin-sheet hulls;
- degenerate planar and segment results;
- the CPU path for 3e38 overflow and tiny scales;
- every resource limit at and around its boundary;
- overlapping calls;
- a grouped call (follow-up round) with mixed operand pairs, Sum and
  Difference, and a CPU-path member, every member checked in order.

All of the tests above, and the wasm check, passed again at 92c63d59.

**`tests/gpu_minkowski_webgpu_limits.rs`** runs the same cases under the
WebGPU default limits.

**`tests/gpu_minkowski_dx12.rs`** compiles every entry point and override
variant through FXC.

`mesh_minkowski`, `gpu_convex` and the wasm check were all re-run after
merging `facenormals-group-tmp` d3eb6ccb.

## Follow-up round (92c63d59)

### Changes

Each change was kept only after a same-hold A/B, and every result stays
exact.

1. **Ranks overlap the hull.** The rank pass now counts the distinct
   candidates below every *sorted survivor point*, not below every hull
   vertex. The hull vertices are survivors, so their ranks follow directly.
   The pass is submitted before the CPU hull starts, and its readback is
   ready when the hull is: histogram readback went from 0.23 to 0.01 ms on
   Medium and from 6.35 to 0.12 ms on Giant. Each call now has one
   blocking round trip, the survivor readback. A single round trip for
   classify and rank together is not possible: the ranks need the sorted
   survivors, which only the CPU has.
2. **Finish on the call's own readbacks.** `finish` used to spin until the
   whole queue was empty, so it also waited for the candidate-table insert
   pass. It now returns as soon as this call's readbacks are mapped.
3. **Small host loops stay on the calling thread.** Loops under 16K items
   no longer go through the rayon pool: survivor sort, rank keys,
   provenance and facet ranks. Waking the pool for a few thousand items cost
   more than the work. Medium assembly went from 0.55 to 0.09 ms. This,
   rather than allocator churn or buffer reuse, was the main reason Medium
   x10 had been slower per call than x1: at x1 the per-call times are now
   2.4-3.1 ms, and at x10 they are 2.6-3.0 ms.
4. **`minkowski_prepared_group`** pipelines calls across worker threads.
   It is the largest win for the gpu-cpu lane: about 2.2-2.8x per call on
   Medium and Huge.
5. **gpu-only lane fixes.**
   - The resident upload's fence wait returned before the copy finished
     (it waited on an empty readback list). It now waits for the
     submission.
   - The hull's facet and disposition leftovers, about 10^5 small
     allocations on Giant, are freed on a background thread. Before, about
     11 ms of the Giant gpu-only call went to freeing them.
6. **Tried and not kept: a tighter fine polytope.**
   - With 8192 fine directions (16,380 faces, 64 tiles), a CPU experiment
     cut Giant survivors from 77,122 to 59,053. 16,384 directions gave
     54,819, and 32,768 gave 52,022. The hull has 49,407 vertices.
   - End to end, this made no measurable difference. Giant x1 gpu-cpu:
     53.2 / 56.7 ms vs 55.0 / 58.4 ms with 2048 directions. Giant gpu-only:
     65.9 / 63.2 vs 64.4 / 67.3 ms.
   - Medium got no better, and operand preparation costs 3.7x more
     direction work.
   - `GpuConvexHull` hulls its survivors with the same CPU per-cell
     assembly (`hull_3d_from_survivors`), so reusing it gives no GPU hull.
     The Giant survivor hull (about 42-50 ms) stays on the CPU.
7. **Provenance and dispositions.** On Giant these were already
   rayon-parallel (assembly 4.7-5.7 ms). On Medium they are now sequential
   (point 3).

### A/B (same hold, gpu-cpu medians in ms, two rounds where shown)

Variants are cumulative.

| Variant | Medium x1 | Medium x10 (10 calls) | Giant x1 |
| --- | ---: | ---: | ---: |
| base (6f533e15) | 4.27 / 3.53 | 40.00 / 37.86 | 71.6 |
| + rank over survivors, overlapped | 4.30 / 3.92 | 43.60 / 38.56 | 64.2 |
| + finish on own readbacks | 3.79 / 3.51 | 44.78 / 37.78 | 71.4 |
| + small loops off the pool | **3.05 / 2.42** | **29.94 / 26.05** | 77.7 |

The Giant x1 column is a single round, and the noise is about ±8 ms.

Second hold, grouped vs single (same binary, 10 calls per sample):

| Size | gpu-cpu (single) | gpu-cpu (grouped) |
| --- | ---: | ---: |
| Medium | 40.83 / 32.47 | **14.68 / 17.08** |
| Huge | 251.8 / 255.1 | **111.9 / 117.9** |
| Giant | 652.0 | **504.6** |

gpu-only fence fix vs background free (same hold), median ms:

| Size | fence fix | + background free |
| --- | ---: | ---: |
| Medium | 3.31 / 3.47 | 3.81 / 2.81 |
| Huge | 35.2 / 28.2 | **17.8 / 16.8** |
| Giant | 88.2 / 89.2 | **75.5 / 64.0** |

### Stage traces (`CRATER_MINKOWSKI_TRACE`, medians, ms)

| Stage | Medium before (x1) | Medium after (x10) | Giant before | Giant after |
| --- | ---: | ---: | ---: | ---: |
| classify + survivor readback | 0.61 | 1.32 | 8.99 | 11.02 |
| survivor sort | 0.44 | 0.34 | 3.52 | 3.03 |
| rank submit | - | 0.05 | - | 1.56 |
| survivor hull (CPU) | 1.79 | 1.67 | 50.48 | 42.13 |
| histogram readback | 0.23 | 0.01 | 6.35 | 0.12 |
| assembly | 0.55 | 0.09 | 5.68 | 4.74 |

`traces-before/medium-x10.log` holds the gpu-only lane: its gpu-cpu trace
was overwritten.

### Matrix at HEAD (one hold, 17:09)

All lanes in one hold with the final binary. Host load was heavier than in
the morning: cpu-only Huge x1 took 1205 ms here vs 946 ms then.

- Manifold numbers are the morning `native-prepared` medians (CPU-only,
  measured once).
- Giant cpu-only is the morning measurement (5542 / 49814 ms). That path is
  unchanged.
- Ratios are other lane / this lane, on medians.
- x10 is per sample of 10 calls.

Raw JSON: results/2026-11-07-windows-minkowski/followup/.

| Size | Lane | one-hit | median | p95 | p99 | vs cpu-only | vs Manifold |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small x1 (CPU path) | gpu-only | 1.62 | 1.72 | 2.15 | 2.15 | 0.88x | 0.83x |
| | gpu-cpu | 2.41 | 1.60 | 2.29 | 2.29 | 0.94x | 0.89x |
| | cpu-only | 1.63 | 1.51 | 1.67 | 1.67 | - | 0.95x |
| Small x10 (CPU path) | gpu-only | 13.56 | 14.52 | 18.33 | 18.33 | 0.98x | 0.75x |
| | gpu-cpu | 16.91 | 16.19 | 18.98 | 18.98 | 0.88x | 0.67x |
| | gpu-cpu (grouped) | 6.92 | 6.60 | 7.05 | 7.05 | 2.15x | 1.65x |
| | cpu-only | 16.32 | 14.21 | 20.03 | 20.03 | - | 0.77x |
| Medium x1 | gpu-only | 4.83 | 3.59 | 8.95 | 8.95 | 13.4x | 1.81x |
| | gpu-cpu | 11.17 | 3.68 | 5.52 | 5.52 | 13.1x | 1.77x |
| | cpu-only | 50.82 | 48.15 | 64.73 | 64.73 | - | 0.14x |
| Medium x10 | gpu-only | 30.70 | 31.94 | 39.64 | 39.64 | 13.6x | 1.70x |
| | gpu-cpu | 35.51 | 31.97 | 36.39 | 36.39 | 13.5x | 1.70x |
| | gpu-cpu (grouped) | 15.20 | **14.02** | 14.94 | 14.94 | 30.9x | **3.87x** |
| | cpu-only | 457.8 | 433.2 | 612.5 | 612.5 | - | 0.13x |
| Huge x1 | gpu-only | 27.97 | 16.25 | 18.14 | 18.14 | 74.2x | 730x |
| | gpu-cpu | 17.75 | 23.08 | 46.51 | 46.51 | 52.2x | 514x |
| | cpu-only | 1513 | 1205 | 1513 | 1513 | - | 9.8x |
| Huge x10 | gpu-only | 197.9 | 267.7 | 321.3 | 321.3 | 54.4x | not run |
| | gpu-cpu | 265.8 | 258.2 | 377.1 | 377.1 | 56.4x | not run |
| | gpu-cpu (grouped) | 144.2 | **135.4** | 202.9 | 202.9 | 107.5x | not run |
| | cpu-only (1 sample) | 14562 | 14562 | 14562 | 14562 | - | |
| Giant x1 | gpu-only | 124.4 | 78.7 | 110.5 | 110.5 | 70.4x | 1086x |
| | gpu-cpu | 86.8 | 82.7 | 148.6 | 148.6 | 67.0x | 1033x |
| Giant x10 | gpu-only | 835.9 | 662.0 | 761.8 | 761.8 | 75.2x | not run |
| | gpu-cpu | 903.8 | 884.7 | 1064.0 | 1064.0 | 56.3x | not run |
| | gpu-cpu (grouped) | 554.6 | **607.0** | 657.9 | 657.9 | 82.1x | not run |

**Small grouped is CPU-thread parallelism.** Small takes the CPU path, so
grouped Small is the CPU path running on 3 threads. It is not a GPU gain.

**Sustained per call, grouped gpu-cpu** (x10 median / 10):

| Size | Per call | Note |
| --- | ---: | --- |
| Small | 0.66 ms | CPU path |
| Medium | 1.40 ms | |
| Huge | 13.5 ms | |
| Giant | 60.7 ms | |

**An earlier, less loaded hold (16:24).** It used the same gpu-cpu and
grouped code; only the gpu-only path changed afterwards (raw:
`followup/matrix-1624`).

| Size | gpu-cpu x1 | gpu-cpu x10 | grouped x10 | cpu-only x1 / x10 |
| --- | ---: | ---: | ---: | ---: |
| Medium | 2.64 ms | 35.3 ms | 13.9 ms | 36.3 / 432 ms |
| Huge | 23.2 ms | 241 ms | 149 ms | 1289 / 12297 ms |
| Giant | 61.7 ms | 638 ms | 438 ms | not measured |

At 16:24, Medium x1 gpu-cpu was 2.47x Manifold, and Medium grouped x10 was
3.89x.

### Before / after (gpu-cpu medians)

| Size | First round | Follow-up (16:24 / 17:09 holds) |
| --- | --- | --- |
| Medium x1 | 3.50 ms | 2.64 / 3.68 ms |
| Medium x10 | 57.7 ms | 35.3 / 32.0 ms single; 13.9 / 14.0 ms grouped |
| Huge x1 | 25.2 ms | 23.2 / 23.1 ms |
| Huge x10 | 216 ms | 241 / 258 ms single; 149 / 135 ms grouped |
| Giant x1 | 73.4 ms | 61.7 / 82.7 ms |
| Giant x10 | 622 ms | 638 / 885 ms single; 438 / 607 ms grouped |

The 17:09 hold ran under heavier host load.

### 5x verdict (gpu-cpu, follow-up)

| Size | vs cpu-only | vs Manifold |
| --- | --- | --- |
| Small | Misses (CPU path; 2.15x only from grouped CPU threads) | Misses |
| Medium | Passes (13x single, 31x grouped) | Misses (single 1.77-2.47x; grouped x10 3.87-3.89x) |
| Huge | Passes | Passes (514x at x1) |
| Giant | Passes | Passes (1033x at x1) |

**Medium vs Manifold.** One Medium call is now:

| Stage | Time |
| --- | ---: |
| One survivor round trip | about 0.6-1.3 ms |
| Survivor sort | about 0.35 ms |
| Exact CPU hull of about 3.2K points (1,130 hull vertices) | about 1.7 ms |
| Assembly | about 0.1 ms |

The exact CPU hull is the floor. Manifold's floating-point QuickHull of
all 182K candidates takes 6.5 ms, so 5x would need 1.3 ms per call. That
is below the exact hull of the survivors alone. Grouping gets per-call
time to about 1.4 ms (3.9x) by running hulls of different members
concurrently.

## 2026-11-08: depth-first survivor cell hulls (branch `gpu-w7/hull`)

The survivor hull above 8,192 survivors (`hull_3d_from_survivors`, Huge and
Giant) now builds its 24 exact cell hulls depth first; see
`GPU_CONVEX_HULL_SCREEN.md`, section 2026-11-08. The result is unchanged.
Every run checks its last call against `convex_minkowski_prepared`, and
`tests/gpu_minkowski.rs` passed with native and `webgpu-default` limits.

These are interleaved A/B runs in the same lock holds as the hull, with one
run per arm and the machine at 77-100% CPU load. The base arm uses the same
binary with the heap queue. Medium and Small do not reach this code (direct
hull, or the CPU path). `vs cpu-only` and `vs Manifold` use the medians in
the tables above (not re-measured). Raw JSON is in
`results/2026-11-08-windows-w7-hull/ab-depth-first-{2,3}/mink-*`.

| Case | Lane | Arm | One-hit ms | Median ms | p95 ms | p99 ms | vs cpu-only | vs Manifold |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Huge x1 | gpu-only | base | 33.0 | 30.1 | 38.4 | 38.4 | 31.5x | 394x |
| Huge x1 | gpu-only | depth-first | 44.9 | **25.4** | 34.5 | 34.5 | 37.2x | 467x |
| Huge x1 | gpu-cpu | base | 38.2 | 31.2 | 65.3 | 65.3 | 30.3x | 380x |
| Huge x1 | gpu-cpu | depth-first | 25.6 | **29.1** | 37.4 | 37.4 | 32.6x | 408x |
| Huge x10 | gpu-only | base | 182.1 | 134.5 | 158.8 | 158.8 | 67.5x | not run |
| Huge x10 | gpu-only | depth-first | 160.4 | 135.9 | 159.5 | 159.5 | 66.8x | not run |
| Huge x10 | gpu-cpu | base | 158.2 | 185.4 | 193.8 | 193.8 | 48.9x | not run |
| Huge x10 | gpu-cpu | depth-first | 161.2 | 198.5 | 204.5 | 204.5 | 45.7x | not run |
| Giant x1 | gpu-only | base | 109.9 | 86.3 | 96.5 | 96.5 | 64.2x | 991x |
| Giant x1 | gpu-only | depth-first | 124.6 | **69.9** | 105.7 | 105.7 | 79.3x | 1223x |
| Giant x1 | gpu-cpu | base | 104.6 | 95.1 | 134.5 | 134.5 | 58.3x | 900x |
| Giant x1 | gpu-cpu | depth-first | 90.6 | **85.9** | 98.0 | 98.0 | 64.5x | 996x |

Giant x1 improves by 9-16 ms and Huge x1 by 2-5 ms. Huge x10 is level
within noise, and Giant x10 was not run in these holds. The 5x verdict is
unchanged: Huge and Giant pass against both cpu-only and Manifold. Medium
still misses against Manifold because it does not reach the survivor
assembly.

## 2026-11-08 (wave 8): depth-first direct survivor hull (branch `gpu-w8/hull`)

**Change.** Survivor sets of up to 8,192 points (Medium) are hulled
directly. They now use the depth-first candidate queue
(`convex::convex_hull_3d_boundary_points`), as the 24 cell hulls of Huge
and Giant already do. The survivors are boundary-concentrated: at Medium,
1,130 of 1,179 survivors are hull vertices. Only the construction order
changes, and the result is identical:

- the CPU A/B asserts `ConvexHull3d` equality on every round;
- every screen run checks its last call against `convex_minkowski_prepared`;
- `tests/gpu_minkowski.rs` passes natively and with `webgpu-default` limits.

See `GPU_EXACT_HULL_KERNEL_DESIGN.md` section 7 for the CPU A/B, and for
why an Akl-Toussaint filter cannot help here.

**Method.** Two GPU-lock holds, each with interleaved A/B in the same
binary. The A arm (base) forced the heap queue through a temporary
environment switch; the switch was removed before the commit. The order of
the arms alternates per repetition, two repetitions per hold. The CPU load
was 62-100% from other agents' builds through both holds, so the tails are
load-dominated.

Sample counts:

- x1: 1,200 samples per arm and lane, so p99 is a true p99.
- x10: 200 samples per arm, so the last column is the max.

Baselines (not re-measured, from the tables above):

- cpu-only: Medium x1 48.15 ms, x10 433.2 ms.
- Manifold `native-prepared`: 6.51 ms per call, 54.3 ms per 10 calls.

Raw JSON and pooled tables:
`results/2026-11-08-windows-w8-hull/ab-direct-depth-first-{1,2}/`.

| Hold | Case | Lane | Arm | One-hit ms | Median ms | p95 ms | p99 ms | vs cpu-only | vs Manifold |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 (19:53Z) | Medium x1 | gpu-cpu | base | 3.44 | 2.861 | 3.69 | 4.91 | 16.8x | 2.28x |
| 1 | Medium x1 | gpu-cpu | depth-first | 3.20 | **2.502** | 7.39 | 11.89 | 19.2x | **2.60x** |
| 1 | Medium x1 | gpu-only | base | 4.63 | 2.900 | 4.25 | 7.25 | 16.6x | 2.24x |
| 1 | Medium x1 | gpu-only | depth-first | 4.09 | **2.506** | 7.91 | 12.93 | 19.2x | 2.60x |
| 1 | Medium x10 | gpu-cpu | base | 35.66 | 36.70 | 45.86 | 54.56 (max) | 11.8x | 1.48x |
| 1 | Medium x10 | gpu-cpu | depth-first | 26.50 | **29.20** | 40.39 | 75.09 (max) | 14.8x | 1.86x |
| 1 | Medium x10 | gpu-cpu-group | base | 15.70 | 15.51 | 18.74 | 21.71 (max) | 27.9x | 3.50x |
| 1 | Medium x10 | gpu-cpu-group | depth-first | 15.82 | **11.78** | 16.78 | 20.53 (max) | 36.8x | **4.61x** |
| 1 | Medium x10 | gpu-only | base | 87.41 | 26.92 | 36.98 | 68.14 (max) | 16.1x | 2.02x |
| 1 | Medium x10 | gpu-only | depth-first | 23.21 | **24.42** | 30.90 | 52.83 (max) | 17.7x | 2.22x |
| 2 (19:58Z) | Medium x1 | gpu-cpu | base | 3.76 | 4.031 | 11.94 | 17.38 | 11.9x | 1.61x |
| 2 | Medium x1 | gpu-cpu | depth-first | 3.55 | **3.635** | 11.31 | 14.53 | 13.2x | 1.79x |
| 2 | Medium x1 | gpu-only | base | 5.78 | 3.569 | 8.04 | 14.73 | 13.5x | 1.82x |
| 2 | Medium x1 | gpu-only | depth-first | 5.22 | **3.257** | 13.16 | 16.10 | 14.8x | 2.00x |
| 2 | Medium x10 | gpu-cpu | base | 57.97 | 48.39 | 60.66 | 74.85 (max) | 9.0x | 1.12x |
| 2 | Medium x10 | gpu-cpu | depth-first | 44.22 | **47.32** | 59.46 | 78.14 (max) | 9.2x | 1.15x |
| 2 | Medium x10 | gpu-cpu-group | base | 23.99 | 19.03 | 23.38 | 61.81 (max) | 22.8x | 2.85x |
| 2 | Medium x10 | gpu-cpu-group | depth-first | 42.53 | **15.25** | 29.56 | 50.28 (max) | 28.4x | 3.56x |
| 2 | Medium x10 | gpu-only | base | 36.06 | 34.02 | 56.45 | 79.91 (max) | 12.7x | 1.60x |
| 2 | Medium x10 | gpu-only | depth-first | 31.48 | **31.68** | 66.33 | 96.24 (max) | 13.7x | 1.71x |

One-hit is the first call of repetition 1 for each arm (the per-repetition
values are in `pooled.md`). The x10 rows are per sample of 10 calls.

**Reading.**

- **Medians.** The pooled median improves in all 10 lane cells across the
  two holds: by 9-14% at x1 and by 20-24% for grouped x10.
- **Per repetition.** The median improves in 8 of 10 repetition pairs in
  hold 2 and in 9 of 10 in hold 1.
- **Tails.** The x1 p95/p99 of the depth-first arm were worse in hold 1 and
  mixed in hold 2. Both holds ran at 62-100% host load, so the tails do not
  separate the arms. Kept on the medians.

**5x verdict for Medium, unchanged.**

- Against cpu-only, Medium passes (13-19x at x1).
- Against Manifold, it still misses. The best is 2.6x at x1 and 4.6x for
  grouped x10, measured in the less loaded hold.
- The floor is the exact hull of the 1,179 survivors, about 1.6 ms on an
  idle core. Of that, the conflict hull is 0.9-1.2 ms with the heap and
  0.95 ms depth first.
- Beating Manifold 5x at x1 needs 1.3 ms per call including the classify
  round trip. That is below this floor.
- An exact pre-filter cannot help: the survivors are 95.8% hull vertices.
- Huge and Giant are not affected (they take the 24-cell path) and were
  not re-measured.

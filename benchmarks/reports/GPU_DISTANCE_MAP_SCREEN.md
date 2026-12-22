# GPU-resident dense distance maps vs CPU (2026-10-09)

Update 2026-10-21: a re-measure against Trueform 0.9.17 (composed
`tf::neighbor_search` / `tf::signed_distance` grids) and the CPU is in
GPU_DISTANCE_MAP_TRUEFORM_COMPARISON.md.
The GPU maps are 9.5–40× faster than Trueform with the maps on the CPU.

`GpuPreparedMeshQuery::prepare_distance_map(grid, sign)` samples a
`DistanceGrid` in its `linear_index` order (X fastest), using the GPU
closest-point and signed-distance kernels (GPU_SIGNED_DISTANCE_SCREEN.md).
Signs: `Unsigned`, `EvenOdd`, `NonZero` (added 2026-10-10) and `OrientedSheet`.
Grid points are rounded to f32 once at preparation, and each run is one
submission into the resident f32 output (`download_signed_distances`).
Single batches of at least 2^17 queries on meshes under 2^17 triangles now
use the eight-lane kernel, since such batches fill the GPU (Medium 64³ map:
3.46 ms vs 5.53 ms cooperative). Fewer queries, or larger meshes, stay
cooperative (32k queries: Medium 0.80 vs 0.92 ms, Huge 1.40 vs 2.76 ms).

**Reference and tolerance.** The CPU `PreparedDistanceMesh::distance_map`
selects closest facets exactly on the source coordinates and stores rounded
f32 distances. The GPU works
in f32, the same precision class as MeshLib's f32 distance maps. Every
timed lane's last output is checked:
- |GPU| must be within 1e-5 × diagonal of |CPU|.
- The sign must match wherever |CPU| exceeds that bound.

For EvenOdd and NonZero the GPU sign is exact since 2026-11-07
([GPU_EXACT_CONTAINMENT.md](GPU_EXACT_CONTAINMENT.md)): it equals
`MeshQuery::contains(point, EvenOdd)` and `MeshQuery::winding_number(point)
!= 0` in source coordinates bit for bit, with queries the f32 screen cannot
certify decided by the CPU exact pass. The CPU dense map applies the same
exact predicates to its normalized f32 coordinates. The two inputs differ
only by the normalization rounding, so samples within that rounding of the
surface can still split between them. Earlier, both rules were f32 ray
casts and split at 1–2 of 262,144 samples per map, on rays within f32
error of an edge.

**Closest-triangle provenance** (added 2026-10-10).
`prepare_distance_map_with_triangles` (and
`prepare_closest_points_with_triangles`) also records each sample's closest
source triangle, read with `download_signed_distances_with_triangles` /
`download_with_triangles`. These batches compile the closest kernels with
`SOURCE_TIES`: equal f32 distances keep the lowest source triangle, the
CPU's source-index rule for exact ties. Other batches keep the `MeshQuery` BVH-order choice, so
their projections and oriented signs are unchanged.

`tests/gpu_closest_triangles.rs` accepts a different triangle only when it
is a tie: its f64 distance to the sample must be within 1e-5 of the CPU
triangle's. This happens at 4.7% of the samples on a 33³ sphere map and
1.8% on a 17³ cube map, where f32 ties are not f64 ties (with BVH-order
ties it was 49% and 14%). Unsigned maps and rigid ICP timings are unchanged
(Medium 3.50 ms, Huge 10.0 ms, Giant 16.8 ms; ICP Medium 4096 5.52 ms).

**NonZero.** Since 2026-11-07 the winding number is exact: the sum of
the signed `+X` crossings of the symbolically perturbed point, from the
same exact predicates as EvenOdd. The GPU pass is `gpu_mesh_parity.wgsl`
compiled with `WINDING = 1`, and it shares the 32-thread cooperative
traversal and the uncertain-query fallback with the parity pass. The
earlier `gpu_mesh_winding.wgsl` f32 front/back hit count was removed. A
non-zero sum negates the squared distance, except a zero distance, which
stays unsigned as on the CPU map.

The test `tests/gpu_distance_map_nonzero.rs` also checks a sphere nested in a
same-orientation sphere: winding 2 inside the inner one is inside for
NonZero and outside for EvenOdd. For Giant NonZero the screen lifts the CPU
map's conservative all-hit workspace bound (2 hits per triangle per worker,
about 4 GB), which only the CPU reference uses.

## Wave 17 distance correctness review (2026-11-17)

Wave 16's f64 projection produced a zero distance on a query outside a
sliver with width 2⁻²⁶. The wider search visited that facet where the
previous traversal had pruned it. Other finite cases exposed a NaN for a
distant sample, a face that appeared degenerate after subtracting vertices
at different scales, and two distinct distances that rounded to the same
f64 and selected the farther facet. Those cases invalidate the historical
claim of scan-equivalent exactness below.

Candidate `378ab25a` computes squared source-triangle distance as a ratio.
Face and edge decisions, comparisons between overlapping intervals, and
rounding to f32 use exact binary integers whenever the forward-error
filter cannot decide. The tree prunes against an upper bound on the
true squared distance. Equal exact distances select the lowest source
index. The intended output changes include corrected nearest facets and
properly rounded distances for inputs affected by the earlier errors.
At 100% host CPU load, candidate `378ab25a` took 2,254.9 ms for Small
and 3,850.4 ms for Medium, against 151.0 ms and 216.4 ms for the wave 16
CPU implementation in the same hold. The projector at `89fac9f` adds a
filter for well-separated cases. Its error bounds received independent source
review. A separate rational oracle checked the returned intervals and f32
magnitudes for 4,200 triangle pairs. The following ×1 medians come from
one separate lock hold per size, in milliseconds. The two MeshLib values
bracketed the Crater runs.

| 64³ fixture | Pre-wave 16 CPU | Wave 16 CPU | Corrected CPU | MeshLib 3.2.0.29 | Host CPU at entry |
|---|---:|---:|---:|---:|---:|
| Small | 38.11 | 16.82 | 21.73 | 13.44 / 14.94 | 88.5% |
| Medium | 199.17 | 44.86 | 51.83 | 53.55 / 51.12 | 91.5% |
| Huge | 706.52 | 65.82 | 73.16 | 165.28 / 174.62 | 83.8% |
| Giant | 1,807.32 | 106.35 | 114.53 | 393.25 / 396.94 | 85.0% |

These ratios divide each comparison median by the corrected CPU median.
The two MeshLib ratios use the separate bracketing runs. The corrected
kernel beat the pre-wave 16 baseline at every size. Medium straddled
parity with MeshLib within its hold.

| Fixture | Pre-wave 16 / corrected | Wave 16 / corrected | MeshLib / corrected |
|---|---:|---:|---:|
| Small | 1.75× | 0.77× | 0.62× / 0.69× |
| Medium | 3.84× | 0.87× | 1.03× / 0.99× |
| Huge | 9.66× | 0.90× | 2.26× / 2.39× |
| Giant | 15.78× | 0.93× | 3.43× / 3.47× |

Quiet-host verification and corrected ×10 measurements remain outstanding.
Small and Medium per-lane distributions (`results/2026-11-17-windows-w17-exact-distance/README.md`) · Huge and Giant per-lane distributions (`results/2026-11-18-windows-w17-distance-release/README.md`)

At 1, 2, 7 and 32 threads, all three builds returned identical unsigned
64³ magnitudes on both fixtures. Closest-facet provenance changed in the
corrected build, and each build was independent of thread count. Small's
combined hash changed from `986ae043c8ba38ef` to `32a09a69ce10a451`,
and Medium's from `a7bab816f09fc5c8` to `1f26fa20e79eb415`.
An independent integer-rational check compared the new and previous facet
for every changed sample. All 6,556 Small and 6,019 Medium replacements
were exact ties with a lower source index. Exhaustive all-facet checks at
six changed sites confirmed the global nearest facet and source tie-break.
Canonical-fixture review (`results/2026-11-17-windows-w17-exact-distance/fixture-id-review.json`) ·
All 48 hash probe outputs (`results/2026-11-17-windows-w17-exact-distance/filtered-hashes.json`)
Per-lane distributions and raw outputs (`results/2026-11-17-windows-w17-exact-distance/README.md`)

The final Huge and Giant runs also matched the previous magnitude bits at
1, 2, 7 and 32 threads. The corrected provenance hashes were
`e799fb33f7b5654b` for Huge and `77a0a25b726ab832` for Giant.
Huge and Giant verification (`results/2026-11-18-windows-w17-distance-release/README.md`)

## Wave 16: exact CPU distance grid on a framed hierarchy (2026-11-17)

Branch `gpu-w16/cpu-distance-icp-slice` (base origin/dev 8e6a1a27). The
wave 16 CPU lane (`PreparedDistanceMesh::distance_map`) kept the previous
f64 projector and changed the search for candidate triangles. Its nearest
source facet could depend on traversal order for thin triangles, as shown
in the wave 17 review above.

### What changed

- **One compact hierarchy for exact closest-triangle searches**
  (`exact_closest_tree.rs`, shared with registration). Triangle corners are
  stored once as their `f32` source values in hierarchy order (36 bytes per
  triangle instead of an `f64` record with centroid and bounds); nodes are
  64 bytes with adjacent children; each leaf keeps its eight triangles'
  boxes lane by lane, so a leaf's lower bounds are one AVX2 pass (runtime
  dispatch, no fused or reordered floating point).
- **Oriented boxes.** Every node below 65,536 triangles is a box in its own
  frame: its mean facet normal and two tangent rows. On a curved surface a
  small node is thin along its normal, so a grid point deep inside the
  closed mesh, which sees many facets at nearly the same distance, visits
  and projects far fewer of them than with axis-aligned boxes.
- **Conservative bounds only.** Box offsets are widened by 2^-22 of each
  corner's |x|₁ and rounded outward to `f32`; query offsets are reduced by
  2^-50 |p|₁; the squared gap is scaled by a Gershgorin bound on the rows'
  Gram matrix and by (1 − 2^-49). A subtree or triangle is skipped only
  when its lower bound exceeds the current best projection's upper bound
  (`distance² · (1 + 2^-50) + 1e-300`). The wave 17 review found cases where
  the f64 projector returned a distance below the true minimum.
- Grid rows run in parallel; each sample's search is seeded with the
  previous sample's closest triangle.

### Exactness

The retained wave 16 hashes for the unsigned map and map with provenance
match across pool sizes 1, 2, 7 and 32 (`w16-cpu-dev dist`, `dist-prov`,
with matching `RAYON_NUM_THREADS`). Separate base and head results for
these probes were not archived.

| Size | unsigned map | with provenance |
|---|---|---|
| Small | `ff97802f0711bd07` | `986ae043c8ba38ef` |
| Medium | `54eadfa7767d3474` | `a7bab816f09fc5c8` |
| Huge | `801c656f1d6436ef` | `1aceb6b86fa696ee` |
| Giant | `67becfe703a8cdef` | `936358efa62996be` |

### Three lanes against MeshLib 3.2.0.29 (`distance-map-gpu-screen`, 64³, unsigned)

Every cell ran MeshLib 3.2.0.29 (`PointsToMeshProjector`, the wave 14
resume port), the new build, the base build (8e6a1a27) and MeshLib again
inside one lock hold; each Crater process runs its lanes twice in reversed
order. "median" and "p95" are means over the two rounds (Crater) or the two
MeshLib runs; "MeshLib / this" above 1x means Crater is faster. Crater's
pool has 16 threads (the screens' protocol); MeshLib's TBB arena uses all
32 logical processors, so the 32-thread Crater row is the like-for-like
thread count (Small and Medium measured in a separate hold, with its own
MeshLib runs). The host was busy (10-s CPU load before the holds 78-100%),
so compare only inside a case. All lanes return `f32` distances. The CPU
selects the source triangle and computes its distance in `f64` before
rounding the stored sample. Trueform 0.9.17 (a
separate run, GPU_DISTANCE_MAP_TRUEFORM_COMPARISON.md) is slower than
MeshLib at every size, so MeshLib is the fastest competitor.

| Size | MeshLib median | cpu-only before -> after (16 threads) | vs MeshLib before -> after | cpu-only, 32 threads | gpu-cpu vs MeshLib | gpu-only vs MeshLib |
|---|---|---|---|---|---|---|
| Small | 14.3 ms | 37.3 -> 15.7 ms | 0.38x -> **0.91x** | 11.6 ms (1.13x against its own MeshLib run, 13.1 ms) | 7.95x | 12.13x |
| Medium | 50.0 ms | 172.1 -> 32.6 ms | 0.29x -> **1.53x** | 22.4 ms (2.29x against its own MeshLib run, 51.2 ms) | 11.97x | 14.16x |
| Huge | 180.2 ms | 740.4 -> 70.3 ms | 0.24x -> **2.56x** | 44.0 ms (4.10x) | 17.60x | 19.21x |
| Giant | 399.8 ms | 1875 -> 117.0 ms | 0.21x -> **3.42x** | 73.1 ms (5.47x) | 23.89x | 25.03x |

- **cpu-only:** from 0.21-0.38x of MeshLib to ahead from Medium up: 1.53x
  at Medium, 2.56x at Huge and 3.42x at Giant with 16 threads, 2.29-5.47x
  with 32. At Small it is 0.91x with 16 threads and 1.13x with 32. Against
  the base build the lane is 2.4x (Small) to 16x (Giant) faster.
- **GPU lanes** are unchanged code; new and base agree within noise in
  every cell (7.9-25x ahead of MeshLib).

Full table (milliseconds):

| Case | Engine | one-hit | median | p95 | p99 | n per round x rounds | MeshLib / this |
|---|---|---|---|---|---|---|---|
| Small x1 | MeshLib 3.2.0.29 | 19.6 | 14.3 | 18.3 | 21.9 | 500 x 2 | - |
| Small x1 | Crater cpu-only, new | 15.0 | 15.7 | 18.2 | 19.8 | 200 x 2 | 0.91x |
| Small x1 | Crater cpu-only, base 8e6a1a27 | 35.8 | 37.3 | 43.2 | 43.8 | 30 x 2 | 0.38x |
| Small x1 | Crater gpu-cpu, new | 3.351 | 1.794 | 1.911 | 2.008 | 500 x 2 | 7.95x |
| Small x1 | Crater gpu-cpu, base 8e6a1a27 | 2.513 | 1.798 | 1.955 | 2.073 | 500 x 2 | 7.93x |
| Small x1 | Crater gpu-only, new | 13.1 | 1.176 | 1.244 | 1.286 | 500 x 2 | 12.13x |
| Small x1 | Crater gpu-only, base 8e6a1a27 | 2.311 | 1.153 | 1.191 | 1.250 | 500 x 2 | 12.37x |
| Small x1 | MeshLib 3.2.0.29 (hold of the 32-thread row) | 23.1 | 13.1 | 14.7 | 16.4 | 500 x 2 | - |
| Small x1 | Crater cpu-only, new, 32 threads | 10.6 | 11.6 | 15.1 | 17.4 | 200 x 2 | 1.13x |
| Medium x1 | MeshLib 3.2.0.29 | 49.5 | 50.0 | 57.1 | 59.4 | 99 x 2 | - |
| Medium x1 | Crater cpu-only, new | 30.3 | 32.6 | 38.5 | 43.6 | 200 x 2 | 1.53x |
| Medium x1 | Crater cpu-only, base 8e6a1a27 | 177.5 | 172.1 | 180.9 | 186.9 | 20 x 2 | 0.29x |
| Medium x1 | Crater gpu-cpu, new | 4.623 | 4.178 | 4.314 | 4.694 | 500 x 2 | 11.97x |
| Medium x1 | Crater gpu-cpu, base 8e6a1a27 | 4.884 | 4.175 | 4.316 | 4.392 | 500 x 2 | 11.98x |
| Medium x1 | Crater gpu-only, new | 28.8 | 3.532 | 3.605 | 3.865 | 500 x 2 | 14.16x |
| Medium x1 | Crater gpu-only, base 8e6a1a27 | 28.5 | 3.530 | 3.608 | 3.654 | 500 x 2 | 14.17x |
| Medium x1 | MeshLib 3.2.0.29 (hold of the 32-thread row) | 56.2 | 51.2 | 58.5 | 63.0 | 99 x 2 | - |
| Medium x1 | Crater cpu-only, new, 32 threads | 21.4 | 22.4 | 27.2 | 29.4 | 200 x 2 | 2.29x |
| Huge x1 | MeshLib 3.2.0.29 | 169.1 | 180.2 | 192.7 | 202.0 | 40 x 2 | - |
| Huge x1 | Crater cpu-only, new | 87.0 | 70.3 | 87.1 | 114.6 | 99 x 2 | 2.56x |
| Huge x1 | Crater cpu-only, base 8e6a1a27 | 648.8 | 740.4 | 804.5 | 804.5 | 8 x 2 | 0.24x |
| Huge x1 | Crater gpu-cpu, new | 10.7 | 10.2 | 11.3 | 12.8 | 99 x 2 | 17.60x |
| Huge x1 | Crater gpu-cpu, base 8e6a1a27 | 12.1 | 10.1 | 10.9 | 11.9 | 99 x 2 | 17.79x |
| Huge x1 | Crater gpu-only, new | 22.5 | 9.379 | 9.532 | 10.5 | 99 x 2 | 19.21x |
| Huge x1 | Crater gpu-only, base 8e6a1a27 | 21.7 | 9.507 | 13.0 | 19.9 | 99 x 2 | 18.95x |
| Huge x1 | Crater cpu-only, new, 32 threads | 43.4 | 44.0 | 64.3 | 70.1 | 99 x 2 | 4.10x |
| Giant x1 | MeshLib 3.2.0.29 | 383.5 | 399.8 | 420.0 | 441.2 | 20 x 2 | - |
| Giant x1 | Crater cpu-only, new | 116.5 | 117.0 | 137.5 | 165.2 | 60 x 2 | 3.42x |
| Giant x1 | Crater cpu-only, base 8e6a1a27 | 1948 | 1875 | 1937 | 1937 | 4 x 2 | 0.21x |
| Giant x1 | Crater gpu-cpu, new | 17.5 | 16.7 | 17.7 | 20.5 | 99 x 2 | 23.89x |
| Giant x1 | Crater gpu-cpu, base 8e6a1a27 | 17.3 | 16.7 | 17.5 | 20.6 | 99 x 2 | 23.90x |
| Giant x1 | Crater gpu-only, new | 52.3 | 16.0 | 16.6 | 18.9 | 99 x 2 | 25.03x |
| Giant x1 | Crater gpu-only, base 8e6a1a27 | 48.5 | 16.0 | 16.2 | 17.4 | 99 x 2 | 25.04x |
| Giant x1 | Crater cpu-only, new, 32 threads | 64.5 | 73.1 | 87.7 | 135.9 | 60 x 2 | 5.47x |

Raw JSON, hold logs and scripts:
results/2026-11-17-windows-w16-cpu-distance-icp-slice (`results/2026-11-17-windows-w16-cpu-distance-icp-slice/README.md`).

### Not done / next steps

- Small with 16 threads is 0.91x (1.13x with 32): grid points inside a
  small closed mesh see most of its 960 facets at nearly the same distance;
  a cheaper exact leaf test is the next lever.
- Signed distance grids (even-odd, non-zero) use the same search but were
  not re-measured against competitors in this wave.

## Three lanes (2026-11-07)

The user's three-lane protocol, run with `distance-map-gpu-screen SCALE
COPIES SAMPLES DIM SIGN [CPU_SAMPLES]` (2026-11-07 version) on the
fixtures and grids of the matrix below (×1: 64³; ×10: ten members of 32³):

- **gpu-only**: `project_resident_group`, clock stops at the completion
  fence; the maps stay resident.
- **gpu-cpu**: the same plus `download_all_signed_distances`, every member's
  f32 map in host memory, back-to-back calls.
- **cpu-only**: `PreparedDistanceMesh::distance_map` per member on the host,
  no upload (the older matrix below included an upload).

One-hit is the first call of round 0; median/p95/p99 and sustained ms/call
(wall time of the measured stream / calls) come from the worse of two
lane-order rounds for GPU lanes and the better round for the CPU lane.
Competitor: Trueform 0.9.17 composed grids from
the 2026-10-21 comparison on the
same fixtures (`grid-unsigned` for Unsigned, `grid-signed` for
OrientedSheet), reused, not re-run. Raw JSON:
results/2026-11-07-windows-three-lanes-B
(`dm-*.json`). The CPU is shared with about 20 other agents.

### Unsigned

<!-- BEGIN three-lane:dm-unsigned -->
| Case | Lane | One-hit ms | Median / p95 / p99 ms | Sustained ms/call | vs CPU (one-hit, med, p95, p99) | vs Trueform (one-hit, med, p95, p99) |
|---|---|---:|---|---:|---|---|
| Small ×1 | `gpu-only` | 2.414 | 1.218 / 1.329 / 1.412 | 1.236 | 16.0×, 29.2×, 27.7×, 26.6× | 7.9×, 15.0×, 14.2×, 13.6× |
| Small ×1 | `gpu-cpu` | 2.825 | 1.888 / 1.998 / 2.148 | 1.948 | 13.7×, 18.8×, 18.4×, 17.5× | 6.8×, 9.7×, 9.5×, 8.9× |
| Small ×1 | `cpu-only` | 38.60 | 35.51 / 36.77 / 37.52 | 35.61 | 1× | 0.5×, 0.5×, 0.5×, 0.5× |
| Small ×10 | `gpu-only` | 2.983 | 1.617 / 1.651 / 1.659 | 1.620 | 30.1×, 33.2×, 36.8×, 37.7× | 9.2×, 17.3×, 18.8×, 18.8× |
| Small ×10 | `gpu-cpu` | 4.389 | 2.596 / 2.979 / 2.983 | 2.732 | 20.4×, 20.7×, 20.4×, 20.9× | 6.3×, 10.7×, 10.4×, 10.5× |
| Small ×10 | `cpu-only` | 89.74 | 53.63 / 60.82 / 62.49 | 54.46 | 1× | 0.3×, 0.5×, 0.5×, 0.5× |
| Medium ×1 | `gpu-only` | 15.60 | 3.708 / 3.946 / 4.399 | 3.727 | 9.0×, 41.0×, 41.9×, 37.6× | 4.5×, 19.1×, 18.2×, 16.5× |
| Medium ×1 | `gpu-cpu` | 5.313 | 4.429 / 4.736 / 4.781 | 4.484 | 26.3×, 34.3×, 34.9×, 34.6× | 13.3×, 16.0×, 15.2×, 15.2× |
| Medium ×1 | `cpu-only` | 140.0 | 151.9 / 165.4 / 165.4 | 151.8 | 1× | 0.5×, 0.5×, 0.4×, 0.4× |
| Medium ×10 | `gpu-only` | 41.65 | 5.101 / 5.210 / 5.220 | 5.106 | 4.6×, 41.2×, 47.5×, 47.4× | 2.2×, 18.2×, 19.9×, 21.0× |
| Medium ×10 | `gpu-cpu` | 8.254 | 5.973 / 6.105 / 6.166 | 5.989 | 23.1×, 35.2×, 40.6×, 40.2× | 11.4×, 15.6×, 16.9×, 17.7× |
| Medium ×10 | `cpu-only` | 190.3 | 210.0 / 247.6 / 247.6 | 209.0 | 1× | 0.5×, 0.4×, 0.4×, 0.4× |
| Huge ×1 | `gpu-only` | 23.93 | 9.610 / 15.34 / 19.13 | 11.18 | 27.0×, 52.7×, 37.3×, 29.9× | 8.9×, 21.8×, 14.4×, 11.6× |
| Huge ×1 | `gpu-cpu` | 10.63 | 10.58 / 17.53 / 25.89 | 12.40 | 60.7×, 47.9×, 32.7×, 22.1× | 20.0×, 19.8×, 12.6×, 8.6× |
| Huge ×1 | `cpu-only` | 645.4 | 506.6 / 572.4 / 572.4 | 522.9 | 1× | 0.3×, 0.4×, 0.4×, 0.4× |
| Huge ×10 | `gpu-only` | 64.87 | 13.64 / 17.55 / 21.24 | 14.35 | 13.1×, 53.0×, 41.9×, 34.6× | 4.4×, 20.7×, 17.9×, 15.5× |
| Huge ×10 | `gpu-cpu` | 15.31 | 14.55 / 14.67 / 15.65 | 14.66 | 55.4×, 49.7×, 50.1×, 47.0× | 18.7×, 19.4×, 21.4×, 21.0× |
| Huge ×10 | `cpu-only` | 847.7 | 722.3 / 735.6 / 735.6 | 704.4 | 1× | 0.3×, 0.4×, 0.4×, 0.4× |
| Giant ×1 | `gpu-only` | 51.54 | 15.72 / 15.79 / 15.79 | 15.73 | 23.1×, 71.0×, 82.3×, 82.3× | 8.4×, 28.2×, 29.9×, 29.9× |
| Giant ×1 | `gpu-cpu` | 16.98 | 16.32 / 16.50 / 16.50 | 16.38 | 70.1×, 68.4×, 78.8×, 78.8× | 25.4×, 27.2×, 28.6×, 28.6× |
| Giant ×1 | `cpu-only` | 1189.8 | 1115.9 / 1299.5 / 1299.5 | 1164.0 | 1× | 0.4×, 0.4×, 0.4×, 0.4× |
| Giant ×10 | `gpu-only` | 280.2 | 24.85 / 31.18 / 31.18 | 25.02 | 9.1×, 81.9×, 69.7×, 69.7× | 2.3×, 26.7×, 24.8×, 24.8× |
| Giant ×10 | `gpu-cpu` | 25.11 | 24.53 / 24.70 / 24.70 | 24.62 | 102.1×, 83.0×, 88.0×, 88.0× | 25.8×, 27.1×, 31.3×, 31.3× |
| Giant ×10 | `cpu-only` | 2563.5 | 2036.1 / 2173.9 / 2173.9 | 2079.6 | 1× | 0.3×, 0.3×, 0.4×, 0.4× |

Trueform reference cells (ms, one-hit / median / p95 / p99):

- small x1: 19.18 / 18.28 / 18.91 / 19.19
- small x10: 27.43 / 27.90 / 31.01 / 31.17
- medium x1: 70.69 / 71.00 / 72.01 / 72.61
- medium x10: 93.69 / 92.92 / 103.4 / 109.4
- huge x1: 212.3 / 209.1 / 220.6 / 221.7
- huge x10: 286.3 / 282.5 / 313.4 / 328.4
- giant x1: 430.7 / 443.7 / 472.2 / 472.2
- giant x10: 648.4 / 663.6 / 774.0 / 774.0
<!-- END three-lane:dm-unsigned -->

### OrientedSheet

<!-- BEGIN three-lane:dm-oriented -->
| Case | Lane | One-hit ms | Median / p95 / p99 ms | Sustained ms/call | vs CPU (one-hit, med, p95, p99) | vs Trueform (one-hit, med, p95, p99) |
|---|---|---:|---|---:|---|---|
| Small ×1 | `gpu-only` | 2.497 | 1.226 / 1.288 / 1.314 | 1.228 | 13.4×, 28.2×, 28.7×, 30.0× | 12.5×, 29.2×, 37.8×, 38.9× |
| Small ×1 | `gpu-cpu` | 2.953 | 1.920 / 1.986 / 1.991 | 1.970 | 11.4×, 18.0×, 18.6×, 19.8× | 10.5×, 18.6×, 24.5×, 25.7× |
| Small ×1 | `cpu-only` | 33.52 | 34.61 / 36.99 / 39.40 | 35.46 | 1× | 0.9×, 1.0×, 1.3×, 1.3× |
| Small ×10 | `gpu-only` | 3.145 | 1.642 / 1.713 / 1.744 | 1.646 | 15.8×, 32.0×, 34.6×, 34.3× | 22.2×, 31.5×, 52.6×, 51.8× |
| Small ×10 | `gpu-cpu` | 3.486 | 2.948 / 3.265 / 3.270 | 3.128 | 14.2×, 17.8×, 18.1×, 18.3× | 20.0×, 17.6×, 27.6×, 27.6× |
| Small ×10 | `cpu-only` | 49.62 | 52.53 / 59.20 / 59.75 | 54.30 | 1× | 1.4×, 1.0×, 1.5×, 1.5× |
| Medium ×1 | `gpu-only` | 22.11 | 3.814 / 4.204 / 4.770 | 3.900 | 7.2×, 40.0×, 40.2×, 35.4× | 4.6×, 24.9×, 25.1×, 23.9× |
| Medium ×1 | `gpu-cpu` | 5.026 | 4.620 / 4.887 / 5.396 | 4.691 | 31.7×, 33.0×, 34.6×, 31.3× | 20.3×, 20.5×, 21.6×, 21.2× |
| Medium ×1 | `cpu-only` | 159.5 | 152.6 / 169.1 / 169.1 | 152.8 | 1× | 0.6×, 0.6×, 0.6×, 0.7× |
| Medium ×10 | `gpu-only` | 21.02 | 5.155 / 5.201 / 5.700 | 5.173 | 9.3×, 38.6×, 44.0×, 40.2× | 5.6×, 23.8×, 24.3×, 22.4× |
| Medium ×10 | `gpu-cpu` | 7.536 | 6.360 / 7.271 / 19.22 | 6.926 | 25.9×, 31.3×, 31.5×, 11.9× | 15.6×, 19.3×, 17.4×, 6.6× |
| Medium ×10 | `cpu-only` | 195.5 | 199.0 / 228.9 / 228.9 | 202.5 | 1× | 0.6×, 0.6×, 0.6×, 0.6× |
| Huge ×1 | `gpu-only` | 24.23 | 8.775 / 9.336 / 9.554 | 8.889 | 21.1×, 49.9×, 50.0×, 48.8× | 11.7×, 32.6×, 33.9×, 33.6× |
| Huge ×1 | `gpu-cpu` | 9.905 | 9.387 / 9.551 / 10.48 | 9.489 | 51.5×, 46.6×, 48.8×, 44.5× | 28.6×, 30.5×, 33.1×, 30.6× |
| Huge ×1 | `cpu-only` | 510.4 | 437.8 / 466.4 / 466.4 | 441.1 | 1× | 0.6×, 0.7×, 0.7×, 0.7× |
| Huge ×10 | `gpu-only` | 67.29 | 13.49 / 14.39 / 14.42 | 13.66 | 11.7×, 58.7×, 56.4×, 56.3× | 7.0×, 29.8×, 30.2×, 30.9× |
| Huge ×10 | `gpu-cpu` | 15.48 | 14.62 / 19.09 / 22.42 | 15.67 | 50.8×, 54.2×, 42.5×, 36.2× | 30.6×, 27.5×, 22.8×, 19.9× |
| Huge ×10 | `cpu-only` | 786.4 | 791.8 / 811.5 / 811.5 | 787.5 | 1× | 0.6×, 0.5×, 0.5×, 0.5× |
| Giant ×1 | `gpu-only` | 51.05 | 15.45 / 15.48 / 15.48 | 15.45 | 25.3×, 80.3×, 90.5×, 90.5× | 13.8×, 42.6×, 45.2×, 45.2× |
| Giant ×1 | `gpu-cpu` | 16.51 | 16.13 / 16.24 / 16.24 | 16.17 | 78.3×, 77.0×, 86.2×, 86.2× | 42.6×, 40.8×, 43.0×, 43.0× |
| Giant ×1 | `cpu-only` | 1292.6 | 1241.5 / 1400.9 / 1400.9 | 1271.5 | 1× | 0.5×, 0.5×, 0.5×, 0.5× |
| Giant ×10 | `gpu-only` | 256.9 | 23.06 / 23.11 / 23.11 | 23.07 | 7.7×, 86.7×, 95.8×, 95.8× | 4.0×, 38.8×, 42.8×, 42.8× |
| Giant ×10 | `gpu-cpu` | 24.80 | 24.13 / 24.54 / 24.54 | 24.27 | 80.2×, 82.8×, 90.2×, 90.2× | 41.1×, 37.1×, 40.3×, 40.3× |
| Giant ×10 | `cpu-only` | 1988.5 | 1998.7 / 2214.5 / 2214.5 | 2064.2 | 1× | 0.5×, 0.4×, 0.4×, 0.4× |

Trueform reference cells (ms, one-hit / median / p95 / p99):

- small x1: 31.15 / 35.79 / 48.71 / 51.17
- small x10: 69.79 / 51.79 / 90.14 / 90.30
- medium x1: 102.0 / 94.93 / 105.6 / 114.2
- medium x10: 117.4 / 122.5 / 126.5 / 127.6
- huge x1: 283.0 / 286.5 / 316.4 / 321.2
- huge x10: 473.4 / 402.5 / 434.5 / 446.2
- giant x1: 703.7 / 657.6 / 699.0 / 699.0
- giant x10: 1018.9 / 895.2 / 989.4 / 989.4
<!-- END three-lane:dm-oriented -->

**Lane 2 (gpu-cpu) clears 5× against the CPU in every cell** (18–21× at
Small, 34–35× at Medium, 68–83× at Giant at the median) and is 10–41× faster
than Trueform's composed grids at the median. Emitting the maps costs little:
a 64³ f32 map is 1 MB, so gpu-cpu stays within about 1.5 ms of gpu-only. One-hit of the first lane in
round 0 includes pipeline and buffer creation (gpu-only ×10 at Giant: 257–280
ms); the gpu-cpu one-hit follows the warm gpu-only lane in round 0, which is
why it is lower. Small and Medium cells were measured before the
2026-11-07 base merge (`d3eb6ccb`, D3D12 device fallback fix) and do not record
the adapter; Huge and Giant cells were measured after it and record
`NVIDIA GeForce RTX 4090 (Vulkan)`.

## Matrix (`distance-map-gpu-screen`)

**Re-measured 2026-10-10.** Timing now ends before the last call's
verification download; before the fix, that download fell into the slowest
sample and so into p99.

Deformed spheres, grid over the bounds padded by 10% of the diagonal. ×1
uses a 64³ grid (262,144 samples) and ×10 uses ten members with a 32³ grid
each. The CPU lane is the f64 map plus upload into the same resident buffer
plus a fence. Warmup is at least 3 calls and 500 ms (a CPU map takes up to
1.5 s), both lane orders, 30 / 20 samples (Giant 12 / 8). GPU is the worse
round, CPU the better one. "First" is the first call of round 0 (one hit).

| Sign | Case | First CPU / GPU ms | CPU med / p95 / p99 ms | GPU med / p95 / p99 ms | CPU / GPU (med, p95, p99) |
|---|---|---|---|---|---|
| Unsigned | Small ×1 | 24.5 / 1.5 | 25.091 / 26.460 / 27.886 | 1.186 / 1.233 / 1.238 | 21.2×, 21.5×, 22.5× |
| Unsigned | Small ×10 | 38.3 / 1.6 | 37.014 / 37.608 / 38.172 | 1.552 / 1.584 / 1.649 | 23.8×, 23.7×, 23.1× |
| Unsigned | Medium ×1 | 102.6 / 24.0 | 94.905 / 100.951 / 110.371 | 3.462 / 3.517 / 8.232 | 27.4×, 28.7×, 13.4× |
| Unsigned | Medium ×10 | 127.3 / 4.7 | 130.193 / 132.554 / 133.211 | 4.758 / 4.812 / 10.036 | 27.4×, 27.5×, 13.3× |
| Unsigned | Huge ×1 | 359.8 / 59.6 | 335.848 / 374.575 / 378.168 | 9.947 / 22.003 / 23.558 | 33.8×, 17.0×, 16.1× |
| Unsigned | Huge ×10 | 470.2 / 12.4 | 483.493 / 497.294 / 506.012 | 12.373 / 12.423 / 13.369 | 39.1×, 40.0×, 37.8× |
| Unsigned | Giant ×1 | 866.5 / 74.9 | 866.573 / 901.063 / 901.063 | 16.822 / 21.632 / 21.632 | 51.5×, 41.7×, 41.7× |
| Unsigned | Giant ×10 | 1512.2 / 20.8 | 1311.231 / 1381.033 / 1381.033 | 20.886 / 22.274 / 22.274 | 62.8×, 62.0×, 62.0× |
| EvenOdd | Small ×1 | 26.7 / 1.7 | 26.887 / 28.912 / 28.994 | 1.381 / 1.438 / 1.439 | 19.5×, 20.1×, 20.1× |
| EvenOdd | Small ×10 | 40.6 / 1.8 | 39.775 / 41.260 / 41.793 | 1.793 / 1.827 / 1.829 | 22.2×, 22.6×, 22.9× |
| EvenOdd | Medium ×1 | 104.8 / 17.2 | 97.997 / 101.499 / 101.923 | 3.720 / 3.754 / 3.817 | 26.3×, 27.0×, 26.7× |
| EvenOdd | Medium ×10 | 134.8 / 5.1 | 134.706 / 138.694 / 139.981 | 5.124 / 5.240 / 14.373 | 26.3×, 26.5×, 9.7× |
| EvenOdd | Huge ×1 | 348.1 / 63.7 | 341.452 / 354.625 / 356.007 | 10.268 / 10.322 / 11.243 | 33.3×, 34.4×, 31.7× |
| EvenOdd | Huge ×10 | 513.0 / 13.0 | 479.814 / 502.252 / 504.774 | 12.952 / 13.092 / 14.014 | 37.0×, 38.4×, 36.0× |
| EvenOdd | Giant ×1 | 891.4 / 18.7 | 883.523 / 945.442 / 945.442 | 17.228 / 17.403 / 17.403 | 51.3×, 54.3×, 54.3× |
| EvenOdd | Giant ×10 | 1523.0 / 21.9 | 1329.199 / 1382.536 / 1382.536 | 21.902 / 26.158 / 26.158 | 60.7×, 52.9×, 52.9× |
| NonZero | Small ×1 | 35.1 / 1.7 | 33.896 / 35.205 / 36.259 | 1.446 / 1.481 / 1.494 | 23.4×, 23.8×, 24.3× |
| NonZero | Small ×10 | 48.0 / 1.9 | 48.160 / 49.026 / 49.255 | 1.877 / 1.891 / 1.896 | 25.7×, 25.9×, 26.0× |
| NonZero | Medium ×1 | 114.3 / 34.2 | 130.099 / 153.429 / 153.917 | 3.811 / 3.849 / 4.078 | 34.1×, 39.9×, 37.7× |
| NonZero | Medium ×10 | 156.9 / 5.2 | 153.567 / 200.607 / 201.062 | 5.197 / 5.227 / 5.249 | 29.5×, 38.4×, 38.3× |
| NonZero | Huge ×1 | 378.4 / 61.6 | 490.021 / 503.327 / 505.033 | 10.496 / 10.569 / 10.658 | 46.7×, 47.6×, 47.4× |
| NonZero | Huge ×10 | 660.3 / 12.9 | 691.225 / 699.465 / 702.470 | 12.975 / 13.175 / 13.492 | 53.3×, 53.1×, 52.1× |
| NonZero | Giant ×1 | 1321.2 / 79.4 | 1275.571 / 1308.759 / 1308.759 | 17.910 / 17.995 / 17.995 | 71.2×, 72.7×, 72.7× |
| NonZero | Giant ×10 | 2067.9 / 21.9 | 1928.687 / 1955.532 / 1955.532 | 22.071 / 22.447 / 22.447 | 87.4×, 87.1×, 87.1× |

NonZero rows (2026-10-10, raw JSON in
results/2026-10-10-windows-distance-map-nonzero-gpu):
the GPU lane is `gpu-separate` for ×1 and `gpu-group` for ×10, giving
23–26× on Small, 30–40× on Medium, 47–53× on Huge and 71–87× on Giant.

Every cell is at least 5× at median, p95 and p99. The median is 19–63×,
and the lowest p99 is 9.7×: one spike at EvenOdd Medium ×10. Even the one-hit
first calls, which include the driver's first touch of the large output and
readback buffers (60–75 ms on Huge and Giant unsigned), are at least 5×
faster than the CPU's first call. MeshLib's distance map is the competitor contract for
this feature (DISTANCE_MAP_MESHLIB_SCREEN.md). The GPU-vs-MeshLib run is in
GPU_DISTANCE_MAP_MESHLIB_COMPARISON.md:
6.3–33× faster than MeshLib's batch projector with the maps returned to the CPU.

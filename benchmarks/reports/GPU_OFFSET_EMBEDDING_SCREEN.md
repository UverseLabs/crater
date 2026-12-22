# GPU offset embedding check vs CPU (2026-11-07)

`PreparedMeshOffset::apply_gpu(operation, &mut embedding)` (module
`gpu_offset`, `gpu_offset_embedding.wgsl`) returns exactly what
`PreparedMeshOffset::apply` returns: the same mesh and report, or the same
error. Only the embedding check's search moves to the GPU.

## The exact check (default since 2026-11-07)

The default policy is `DiagnoseExact` (`RejectExact` fails on the first
contact). It decides whether the offset output is embedded: whether its
triangles meet only in the corner points and edges they share. The answer
is exact, with no tolerance.

- **Candidates.** Every pair of triangles sharing a vertex index, plus every
  index-disjoint pair whose exact `f32` boxes overlap inclusively. Two
  triangles with a common point always have overlapping boxes, so no contact
  can be missed.
- **Predicates.** Shewchuk's adaptive exact `orient2d` / `orient3d` (the
  `robust` crate) in `offset_exact.rs`, with a small Shewchuk-style API so it
  can join a shared exact core. Each scanning triangle's plane is prepared
  once. Its side tests use Shewchuk's first-stage error bound and fall back
  to the adaptive predicate inside it, so the signs are exactly the
  predicate's signs. A unit test compares them on random, sliver, coplanar
  and one-ulp-off points at four scales.
- **Decisions.**
  - Disjoint corners: plane-side rejection, then exact edge-against-triangle
    tests; coplanar cases use a projection that is injective on the plane.
  - A shared corner: a wedge test.
  - A shared edge: coplanar with both apexes on the same side (a fold).
  - Coincident facets.

  Corners are matched by exact coordinates, so seams and duplicated wall
  rails are not contacts.
- **Classes.** Each contact is reported as `Crossing`, `DegenerateContact`
  (touching or coplanar), `SharedCornerOverlap`, `SharedEdgeFold` or
  `CoincidentFacets`. Exactly degenerate output triangles are reported
  separately. `RejectExact` returns the lowest degenerate triangle or the
  lowest contact as an error.
- **No symbolic perturbation.** A perturbation would resolve a touching
  contact to "disjoint" or "crossing" for the perturbed input. That is the
  right tool when building a Boolean, but here the certificate is about the
  real geometry, so touching contacts are reported as contacts.
- **Budget.** `maximum_candidate_pair_tests` bounds index-adjacent plus
  box-overlap pair tests, checked before any pair test.
  `maximum_retained_potential_pairs` bounds the retained contacts.

What "exact" covers: the embedding decision for the mesh that `apply`
returns. The offset positions themselves are the module's vertex-normal
offset (rounded to `f32`), not a Euclidean offset surface.

### CPU lane (`apply`)

The vertex-to-triangle incidence of the output topology is prepared once per
`PreparedMeshOffset` and cached. Each call then:
1. finds the index-disjoint box pairs with a Morton-ordered implicit BVH (one
   walk per 8-triangle leaf, in parallel);
2. tests the index-adjacent pairs while walking the incidence, with each
   scanning triangle's plane prepared once;
3. tests the box pairs.

Meshes below 8192 triangles stay on the calling thread.

### GPU lane (`apply_gpu`, gpu-cpu)

The output positions are uploaded and refit the prepared BVH. The existing
pair-search shader emits exactly the same index-disjoint box-overlap pairs,
since its bounds are exact `f32` min/max. Meanwhile the CPU tests the
index-adjacent pairs, which need no broad phase. The exact pair tests then
run on the CPU.

`gpu_offset_embedding_equals_cpu` requires the report or error to equal the
CPU's, natively and at WebGPU default limits. It covers:
- `DiagnoseExact` and `RejectExact`;
- exact budgets of 3, 20000 and 100M tests;
- a retained-contact budget of 2;
- a deformed sphere at distances 0.01, −0.3 and −0.6, and a thickened open
  sheet.

gpu-only is N/A: the result is the CPU-materialized mesh and an exact report
decided on the CPU.

### Tests

`tests/mesh_offset_exact.rs`:
- crossing, touching, coplanar and near-degenerate soups (±1 `f32` ulp);
- shared-edge folds, hinges and shared-corner wedges, which the box screen
  is blind to;
- duplicate facets, coordinate seams and torus seams;
- degenerate output triangles;
- small offsets (embedded) and large offsets (self-intersecting: −0.6, −1.5,
  0.5 and 3.0, with 9,357 / 47,450 / 3,091 / 11,720 contacts), with
  `RejectExact` consistent with `DiagnoseExact`;
- thickened sheets under both seam policies, and a folded sheet;
- the exact budgets;
- 400 random lattice soups whose contacts must equal the independent exact
  self-intersection diagnosis of the repair module.

The ignored test `offset_exact::profile::giant_phase_profile` checks every
Giant contact against the same repair oracle; all 1,153 agree.

### What the exact check finds on the screen fixtures

A 0.01 surface offset of the deformed sphere:

| Case | Box screen (before) | Exact check (after) |
|---|---|---|
| Small | 468 box pairs (undecided) | `ExactlyEmbedded` |
| Medium | 24,551 box pairs (undecided) | `ExactlyEmbedded` |
| Huge | test-limit error (100M tests) | `ExactlyEmbedded` (3.81M tests) |
| Giant | test-limit error (100M tests) | `NotEmbedded`: 1,153 contacts (19.8M tests) |

The Giant contacts are 665 crossings and 488 shared-corner overlaps, all in
the first two and last two rings. There the 1152-segment pole fans are thin
slivers, and the vertex-normal offset of 0.01 folds them. The repair
module's exact diagnosis confirms every one. The box screen could only say
"too many candidates".

### Before / after, three lanes

- **Before:** the box screen at base `ae4acbf9`.
- **After:** the exact check at `dd813478`.

Same fixtures as the matrix below, default limits. Both lanes include the
CPU materialization of the offset. Each binary runs both lane orders (r1,
r2), and before and after were interleaved in the same GPU lock hold.
Raw JSON: results/2026-11-07-windows-exact-offset.
Earlier holds of the intermediate commits `f8d20115` and `ab2d6043` are in
subfolders. Windows 11, RTX 4090 (Vulkan), Ryzen 9 7950X. The host was
loaded by other agents' builds and tests during these holds (CPU load
80–100%), so treat single cells as ±20%.

| Case | Lane | Before: outcome | Before med (r1/r2) | After: outcome | After med (r1/r2) | After p95 (r1/r2) | Before / after |
|---|---|---|---|---|---|---|---:|
| Small x1 | cpu-only | 73,412 tests, 468 box pairs | 0.66/0.67 | ExactlyEmbedded, 6,900 tests | 0.63/0.70 | 0.73/0.90 | 0.99x |
| Small x1 | gpu-cpu | 73,412 tests, 468 box pairs | 0.99/0.90 | ExactlyEmbedded, 6,900 tests | 0.42/0.46 | 0.57/0.80 | 2.13x |
| Small x1 | gpu-only | N/A | N/A | N/A | N/A | N/A | N/A |
| Medium x1 | cpu-only | 13,793,872 tests, 24,551 box pairs | 78.17/67.67 | ExactlyEmbedded, 230,791 tests | 6.00/5.67 | 6.68/6.34 | 12.49x |
| Medium x1 | gpu-cpu | 13,793,872 tests, 24,551 box pairs | 3.67/3.90 | ExactlyEmbedded, 230,791 tests | 3.39/3.10 | 3.80/3.67 | 1.17x |
| Medium x1 | gpu-only | N/A | N/A | N/A | N/A | N/A | N/A |
| Huge x1 | cpu-only | test-limit error | 507.83/490.27 | ExactlyEmbedded, 3,810,665 tests | 66.53/46.54 | 89.57/51.93 | 8.83x |
| Huge x1 | gpu-cpu | test-limit error | 20.35/21.26 | ExactlyEmbedded, 3,810,665 tests | 37.99/23.85 | 47.17/26.17 | 0.67x |
| Huge x1 | gpu-only | N/A | N/A | N/A | N/A | N/A | N/A |
| Giant x1 | cpu-only | test-limit error | 669.99/753.35 | NotEmbedded, 19,755,503 tests, 1,153 contacts | 343.39/357.68 | 398.18/572.59 | 2.03x |
| Giant x1 | gpu-cpu | test-limit error | 97.99/102.57 | NotEmbedded, 19,755,503 tests, 1,153 contacts | 227.21/227.27 | 320.99/321.14 | 0.44x |
| Giant x1 | gpu-only | N/A | N/A | N/A | N/A | N/A | N/A |
| Small x10 | cpu-only | 73,412 tests, 468 box pairs | 6.91/6.88 | ExactlyEmbedded, 6,900 tests | 4.74/4.64 | 6.16/5.37 | 1.47x |
| Small x10 | gpu-cpu | 73,412 tests, 468 box pairs | 8.53/8.60 | ExactlyEmbedded, 6,900 tests | 4.51/4.18 | 4.94/4.80 | 1.97x |
| Small x10 | gpu-only | N/A | N/A | N/A | N/A | N/A | N/A |
| Medium x10 | cpu-only | 13,793,872 tests, 24,551 box pairs | 622.31/630.35 | ExactlyEmbedded, 230,791 tests | 66.44/56.05 | 80.36/59.67 | 10.23x |
| Medium x10 | gpu-cpu | 13,793,872 tests, 24,551 box pairs | 33.89/33.19 | ExactlyEmbedded, 230,791 tests | 40.46/31.19 | 74.04/40.86 | 0.94x |
| Medium x10 | gpu-only | N/A | N/A | N/A | N/A | N/A | N/A |
| Huge x10 | cpu-only | test-limit error | 4723.94/4444.32 | ExactlyEmbedded, 3,810,665 tests | 527.51/531.82 | 546.34/644.28 | 8.65x |
| Huge x10 | gpu-cpu | test-limit error | 202.05/228.56 | ExactlyEmbedded, 3,810,665 tests | 299.58/288.56 | 317.25/307.00 | 0.73x |
| Huge x10 | gpu-only | N/A | N/A | N/A | N/A | N/A | N/A |
| Giant x10 | cpu-only | test-limit error | 8603.93/8419.67 | NotEmbedded, 19,755,503 tests, 1,153 contacts | 2613.94/2507.14 | 2725.46/2646.27 | 3.32x |
| Giant x10 | gpu-cpu | test-limit error | 1080.29/1203.97 | NotEmbedded, 19,755,503 tests, 1,153 contacts | 1381.92/1345.57 | 1419.57/1390.90 | 0.84x |
| Giant x10 | gpu-only | N/A | N/A | N/A | N/A | N/A | N/A |

"Before / after" is the mean of the before medians over the mean of the
after medians; above 1× means the exact check is faster.

Results by size:
- **Small:** the exact check is as fast as the box screen it replaces, or
  faster (1.0–2.1×).
- **Medium:** the CPU lane is 10–12× faster, because 230k exact tests
  replace 13.8M sweep tests. The GPU lane is on par (0.9–1.2×).
- **Huge and Giant, cpu-only:** the CPU lane finishes the exact certificate
  2–9× sooner than the box screen hit its 100M-test limit.
- **Huge and Giant, gpu-cpu:** the lane now delivers the full certificate.
  It takes 1.2–2.3× as long as the old lane took to return its limit error.
  The old lane searched only up to the failing sweep position, so it did
  less work and gave no answer. The exact pair tests (17.2M index-adjacent
  pairs on Giant) run on the CPU. In an earlier hold at `ab2d6043`, Giant ×1
  measured 145/155 ms against 116/115 ms
  (ab2d6043 (`results/2026-11-07-windows-exact-offset/ab2d6043`)), so the
  0.44× cell above includes host noise.

## Certified f32 pair screen (2026-11-08, `gpu-w7/offset-screen`)

The GPU kernels and their measurements are in the next section, "GPU
certified pair screen". This section is the design and the host reference.

Goal: move the 17.2M index-adjacent exact pair tests
of the Giant check off the CPU, plus its 2.5M box pairs, with a report
that stays bit-identical. This
is the radius-outlier / crease-edges pattern: an f32 GPU screen decides the
clear pairs with a rigorous error bound, and only the pairs it cannot
certify go to the exact CPU test.

### What the screen may decide

It only certifies **"no contact"** (the exact test would return `None`). It
never reports a contact. So "screen, then exact test of the uncertain pairs"
yields the same contact set as the exact check, pair for pair, and after the
existing sort the same report, error or retained-contact overflow. The
candidate counts and the pair-test budget are computed from topology and box
pairs before any test, so they do not change. Certifying a contact class
(for example a strict `Crossing`) is possible later but not needed: Giant
has 1,153 contacts among 19.8M candidates.

Per pair, corners are matched by exact `f32` coordinates, as in the exact
check. Each criterion follows a path of `offset_exact` that ends in "no
contact", and every sign on that path must be certified non-zero:
- **No shared corner:** either of the two plane filters (all of one triangle
  strictly on one side of the other's plane). Otherwise all six
  edge-against-triangle tests must miss: both ends strictly on one side, or
  two edge orientations `orient3d(p, q, t_i, t_i+1)` strictly opposite. A
  certified non-zero edge orientation rules out the coplanar branch.
- **One shared corner `v`:** either plane filter of `shared_corner_overlap`.
  Otherwise both far edges must miss the other triangle, and all four
  `ray_enters_wedge` tests must fail on their side test (the four non-shared
  corners certified off the other plane).
- **Shared edge:** the other apex certified off the first plane (no fold).
- **Three shared corners:** never certified.

An exactly degenerate triangle has an identically zero orientation, so no
side test against its plane can be certified. The exact check skips such
pairs, so a separation certified by the other triangle's plane is still an
exact `None`.

### The certified side test

`certified_side(t, x)` evaluates `det[x - t0, t1 - t0, t2 - t0]` in `f32`,
in the operation order of `offset_exact::Plane::side`. It decides only when
`|det|` exceeds

`bound = 2^-19 * P + 2^-120 * max(M, 1)^2`

where `P` is the computed permanent and `M` the largest computed difference.
- **Relative part:** each monomial passes through at most 8 roundings, so the
  error is at most `gamma_8 * P_true`, and the computed `P` is at least
  `(1 - u)^8 * P_true` (`u = 2^-24`). `32u * P` covers this four times (the
  first version used `2^-20`, twice; see the GPU section). The
  argument holds for any association of the three-term sum, and when a
  product is fused into an `fma` (one rounding fewer). Shewchuk's
  `(7 + 56u)u` is not reused, because its higher-order slack is sized for
  `f64`.
- **Absolute part:** any operation may also lose `mu = 2^-126` to underflow,
  including D3D12's flush-to-zero. In total that is at most
  `(18M^2 + 9M + 5) mu <= 32 max(M, 1)^2 mu`, and `2^-120 = 64 mu` covers it
  twice.
- **Domain:** every coordinate is finite, zero or normal, and `|c| <= 2^40`.
  Then nothing overflows, and no input is a subnormal that a device would
  flush on load. Outside the domain the screen is off for the whole call and
  every pair takes the exact path. The offset fixtures are inside it.

A value inside the bound, including every exact zero, is "uncertain".
Kernel rules carried over from the toolkit (GPU_EXACT_CONTAINMENT.md): no
reliance on `fma`, and XOR-opaque differences so that a driver cannot
distribute `(x - t0) * m` into `x * m - t0 * m`. The bound tolerates fusion
and reassociation of the sum, not distribution.

### Status at this commit

- **Host reference:** `crates/crater/src/offset_screen.rs`
  (`screen_domain`, `certified_side`, `certified_no_contact`) uses the
  kernel's exact `f32` operation order. `apply_gpu` uses `screen_domain`
  and the GPU kernels; `apply` (cpu-only) is unchanged.
- **Exactness tests** (`cargo test --profile correctness --lib
  offset_screen`):
  - `certified_side_equals_exact_orientation`: 176,702 in-domain cases,
    from `2^-100` (products underflow) to `2^39`. They cover random, lattice-coplanar
    (exact zeros), on-plane and one-ulp-off points, slivers one ulp off an
    edge, and near-equal coordinates. Every certified sign equals Shewchuk's
    exact `orient3d` sign. 46,954 cases are certified. Of the generic cases at
    scales of at least `2^-20`, 23,336 of 23,338 are certified. Below
    `2^-40` the determinant falls under the absolute underflow term, so
    those cases go to the exact test.
  - `screened_pairs_are_exact_none_on_offset_fixtures`: every candidate pair
    (index-adjacent and box) of deformed-sphere offsets at 0.01, −0.3, −0.6
    and 0.5, including self-intersecting ones. Every certified pair is an
    exact `None`, in both argument orders.
  - `screened_pairs_are_exact_none_on_lattice_soups`: all pairs of 400
    random lattice soups at four scales. These contain coordinate-shared
    corners and edges, touching and coplanar contacts, folds, coincident
    facets and degenerate triangles.
  - `domain_excludes_subnormal_huge_and_non_finite`.
- **Measurement:** ignored test `offset_screen::profile::giant_screen_profile`.
  It asserts that the exact contacts of all pairs equal the exact contacts of
  the uncertain pairs.

### How much the screen leaves to the CPU (host reference, 2026-11-08)

Giant screen fixture (0.01 offset of the 1152×1152 deformed sphere,
2,651,904 triangles), correctness profile, one thread. The host was loaded
by other agents' builds.

| Pairs | Candidates | Uncertain (to exact CPU test) | Contacts | Host screen | Exact, all pairs | Exact, uncertain only |
|---|---:|---:|---:|---:|---:|---:|
| Index-adjacent | 17,225,856 | 39,401 (0.229%) | 488 | 607 ms | 433 ms | 3.0 ms |
| Box (index-disjoint) | 2,529,647 | 8,482 (0.335%) | 665 | 198 ms | 152 ms | 0.75 ms |

All 1,153 contacts lie in the uncertain set, as they must. The exact work
left for the CPU falls from 19.76M tests (585 ms single-threaded) to 47,883
(3.8 ms), about 150× less. The uncertain list is 383 KB to download, against
20 MB for today's box-pair list.

The f32 screen is *not* faster than the exact test on the CPU (805 against
585 ms): the f64 Shewchuk filter is already cheap there. The gain needs the
GPU: 19.8M pair screens are one dispatch, and the CPU keeps only the
uncertain remainder and the offset materialization.

Uncertain shares on the smaller test fixtures (all candidate pairs):
- 24×12 and 64×32 spheres at 0.01: 0% (3,730 and 29,890 pairs);
- −0.3: 6.4%; −0.6: 10.1%; 0.5: 8.1% (heavily self-intersecting, where
  contacts and touching pairs are a large share);
- lattice soups (many coplanar pairs by construction): 35% (71,371 of
  110,400 certified).

The first version certified only the plane filters and left 7.5% of the
0.01 pairs uncertain. Following the exact test's full "no contact" paths
(edge tests and wedge side tests) brought that to 0%.

### Plan for the GPU lane (written before the kernels; items 1-5 are done and item 6 moved the bound to 2^-19, see the next section; the independent review is open)

1. **Kernel `gpu_offset_pair_screen.wgsl`:** one thread per triangle walks
   its later index-neighbours. The CSR incidence of `TriangleAdjacency` is
   uploaded once per prepared offset, next to the BVH. Each thread runs
   `certified_no_contact` on each pair and appends the uncertain ones to a
   compact list with `atomicAdd`. The list is sized for the expected
   uncertain fraction; on overflow a flag sends the call to the full
   CPU path, so the result stays exact.
2. **Fuse the screen into `gpu_offset_embedding.wgsl`:** emit only the
   uncertain box pairs, plus the count of all box pairs (the pair-test
   budget needs it). The 2.5M Giant box pairs then no longer cross PCIe
   (20 MB, about 6 ms at Gen1).
3. **Host:** `diagnose_exact_embedding` takes the uncertain lists instead of
   the full pair lists. Degenerate triangles (`ExactTriangles::degenerate`)
   and the budget checks stay as they are. `screen_domain` is folded into
   the upload pass.
4. **Tests:** a `gpu_offset_embedding_equals_cpu` case for the screened
   lane, natively and at WebGPU default limits. Also a per-pair test that
   no pair the kernel certifies has an exact contact. The kernel's
   uncertain set should equal the host reference's (same `f32` operations);
   where a driver fuses an `fma` the sets may differ by a few pairs, and
   both stay sound. The kernel's entry points also go into a `*_dx12.rs`
   compile test.
5. **Bench:** offset-gpu-screen with three lanes, before and after, in one
   lock hold.
6. **Review the bound:** have someone check the derivation independently.
   The containment toolkit uses `2^-19 * permanent` (4x margin); this screen
   uses `2^-20` (2x by the argument above). Moving to `2^-19` would cost
   almost nothing in certified pairs.

## GPU certified pair screen (2026-11-08, `gpu-w7/offset-screen`)

`apply_gpu` with `DiagnoseExact` / `RejectExact` now screens every candidate
pair on the GPU. Only the pairs the certified `f32` screen cannot clear
cross PCIe, and only they get the exact CPU test. The report and errors
stay bit-identical to `apply`.

### What runs where (gpu-cpu lane)

1. **Upload** of the offset positions and the BVH refit (as before).
2. **One submission, two kernels** (`gpu_offset_embedding.wgsl` with
   `gpu_offset_pair_screen.wgsl` appended):
   - `embedding_pairs` walks the BVH as before. With `screen` set it runs
     `certified_no_contact` on each index-disjoint box pair, appends only the
     uncertain ones, and counts all box pairs (one `atomicAdd` per thread)
     for the pair-test budget.
   - `adjacent_screen`: one thread per triangle walks its later
     index-neighbours through the vertex-to-triangle incidence (CSR, uploaded
     once by `prepare_offset_embedding`, together with the source-order
     triangles), in exactly the enumeration of
     `TriangleAdjacency::for_each_later_neighbor`, and appends the uncertain
     pairs.
   - Both lists have a capacity; on overflow the call grows the list to the
     reported count and runs again, so nothing is ever dropped. Readback
     windows follow the last call's counts (about 2x), and a count beyond the
     window reads the rest in a second copy.
3. **CPU, concurrently:** the domain check `screen_domain` (parallel) and the
   per-triangle exact data `ExactTriangles::new` (projection axes and the
   degenerate list).
4. **CPU, after the readback:** the exact test of the uncertain pairs, then
   the unchanged sort, `RejectExact` order and retained-contact budget
   (`finish_exact_embedding`, shared with the unscreened check).
   The budget check uses the GPU's count of all box pairs, so it fails at
   the same point as before.

Outside the domain (a coordinate above `2^40`, subnormal, or not finite)
the screened result is discarded and the call takes the unscreened GPU path.

The bound is now `2^-19 * P + 2^-120 * max(M, 1)^2` (the containment
toolkit's 4x margin) in both the kernel and the host reference. Kernel
rules: the three differences of each orientation are XOR-opaque (`params.opaque`,
a uniform zero), so a compiler cannot distribute them into the products;
nothing relies on `fma`; the bound itself tolerates fusion, reassociation of
the sums and subnormal flushing (see "The certified side test").

### Tests

- `gpu_offset::tests::gpu_screen_certifies_only_exact_none_pairs` (lib,
  runs with the GPU): every candidate pair that the kernels certify is an
  exact `None`. It also checks that the GPU's box-pair count equals the CPU
  broad phase's and that every uncertain pair is a candidate listed once.
  Fixtures: deformed-sphere offsets at 0.01 (24x12, 64x32), -0.3, -0.6 and
  0.5 (heavily self-intersecting), and 60 lattice soups over a shared vertex
  pool: index- and coordinate-shared corners, coplanar and touching contacts,
  folds, coincident facets, degenerate triangles, four scales down to `3e-9`.
- `gpu_offset_embedding_equals_cpu` (natively and with
  `CRATER_GPU_LIMITS=webgpu-default`): all its exact cases now take the
  screened path; a new far sphere (radius `2^41`) checks the out-of-domain
  fallback.
- `gpu_offset_dx12::offset_embedding_kernels_compile_on_dx12`: both entry
  points through FXC.
- Host reference tests (`offset_screen::tests`) with the `2^-19` bound.

### Before / after, three lanes (2026-11-08)

- **Before:** `900283a8` (the unscreened exact GPU path: all box pairs
  downloaded, all 19.8M pair tests on the CPU).
- **After:** `a398a048` (this section).

`offset-gpu-screen SCALE COPIES SAMPLES WARMUPS`, default limits, Windows 11,
RTX 4090 (Vulkan), Ryzen 9 7950X. Before (gpu-cpu lane only) and after (both
lanes) ran interleaved per cell in the same GPU lock hold: x1 at
18:14-18:16Z, Small..Huge x10 at 18:18-18:21Z, Giant x10 in its own hold at
18:27-18:29Z (the x10 hold hit the 175 s cap during Giant; that partial
before run is kept as `before-giant-x10.hold2-3samples.json`). Each binary
runs both lane orders (r1, r2) and checks that the last result of each lane
equals the CPU result, so every cell below is an exactness check too. The
host CPU load was 88-94% from other agents during all three holds: treat
single cells as about ±25%. Medians and p95/p99 are the mean over r1 and r2;
one-hit is the first timed call of r1 (the before Small x1 one-hit includes
pipeline creation). The cpu-only lane runs the same `apply` in both builds,
so it is measured once, in the after binary.
Raw JSON: results/2026-11-08-windows-w7-offset-screen.

Competitor: N/A. No competitor (Trueform, MeshLib, Manifold) has an exact
self-intersection certificate of an offset surface with this contract (see
the inventory), so the competitor column is omitted.

| Case | Outcome | Lane | One-hit ms | Median ms (r1/r2) | p95 ms | p99 ms | x vs CPU (med / p95 / p99) | Before / after (med) |
|---|---|---|---:|---|---:|---:|---|---:|
| Small x1 | ExactlyEmbedded, 6,900 tests | cpu-only | 0.67 | 0.49/0.54 | 0.71 | 0.74 | 1.0x | - |
| Small x1 | | gpu-cpu before | 62.98 | 0.36/0.37 | 0.46 | 0.51 | 1.4x / 1.5x / 1.5x | |
| Small x1 | | **gpu-cpu after** | 1.86 | 0.39/0.42 | 0.46 | 0.56 | 1.3x / 1.5x / 1.3x | 0.90x |
| Small x1 | | gpu-only | N/A | N/A | N/A | N/A | N/A | N/A |
| Medium x1 | ExactlyEmbedded, 230,791 tests | cpu-only | 11.44 | 11.93/5.59 | 21.72 | 55.87 | 1.0x | - |
| Medium x1 | | gpu-cpu before | 3.69 | 2.60/2.88 | 5.26 | 5.55 | 3.2x / 4.1x / 10.1x | |
| Medium x1 | | **gpu-cpu after** | 5.11 | 2.19/2.47 | 2.91 | 3.21 | 3.8x / 7.5x / 17.4x | 1.18x |
| Medium x1 | | gpu-only | N/A | N/A | N/A | N/A | N/A | N/A |
| Huge x1 | ExactlyEmbedded, 3,810,665 tests | cpu-only | 61.74 | 66.31/50.70 | 91.23 | 91.23 | 1.0x | - |
| Huge x1 | | gpu-cpu before | 48.76 | 31.82/29.10 | 39.81 | 39.81 | 1.9x / 2.3x / 2.3x | |
| Huge x1 | | **gpu-cpu after** | 23.94 | 19.54/18.91 | 24.80 | 24.80 | 3.0x / 3.7x / 3.7x | 1.58x |
| Huge x1 | | gpu-only | N/A | N/A | N/A | N/A | N/A | N/A |
| Giant x1 | NotEmbedded, 19,755,503 tests, 1,153 contacts | cpu-only | 386.40 | 350.86/442.78 | 550.91 | 550.91 | 1.0x | - |
| Giant x1 | | gpu-cpu before | 215.03 | 208.09/236.72 | 267.38 | 267.38 | 1.8x / 2.1x / 2.1x | |
| Giant x1 | | **gpu-cpu after** | 241.05 | 202.59/178.39 | 291.57 | 291.57 | 2.1x / 1.9x / 1.9x | 1.17x |
| Giant x1 | | gpu-only | N/A | N/A | N/A | N/A | N/A | N/A |
| Small x10 | ExactlyEmbedded, 6,900 tests | cpu-only | 5.16 | 6.41/6.07 | 8.11 | 8.11 | 1.0x | - |
| Small x10 | | gpu-cpu before | 4.81 | 4.16/4.54 | 5.93 | 5.93 | 1.4x / 1.4x / 1.4x | |
| Small x10 | | **gpu-cpu after** | 7.14 | 4.17/4.04 | 5.23 | 5.23 | 1.5x / 1.5x / 1.5x | 1.06x |
| Small x10 | | gpu-only | N/A | N/A | N/A | N/A | N/A | N/A |
| Medium x10 | ExactlyEmbedded, 230,791 tests | cpu-only | 58.46 | 71.80/69.39 | 85.78 | 85.78 | 1.0x | - |
| Medium x10 | | gpu-cpu before | 40.35 | 31.92/25.09 | 34.78 | 34.78 | 2.5x / 2.5x / 2.5x | |
| Medium x10 | | **gpu-cpu after** | 28.68 | 27.39/29.29 | 30.96 | 30.96 | 2.5x / 2.8x / 2.8x | 1.01x |
| Medium x10 | | gpu-only | N/A | N/A | N/A | N/A | N/A | N/A |
| Huge x10 | ExactlyEmbedded, 3,810,665 tests | cpu-only | 892.68 | 659.33/558.08 | 727.09 | 727.09 | 1.0x | - |
| Huge x10 | | gpu-cpu before | 434.42 | 408.33/318.78 | 481.02 | 481.02 | 1.7x / 1.5x / 1.5x | |
| Huge x10 | | **gpu-cpu after** | 298.05 | 239.40/276.71 | 304.68 | 304.68 | 2.4x / 2.4x / 2.4x | 1.41x |
| Huge x10 | | gpu-only | N/A | N/A | N/A | N/A | N/A | N/A |
| Giant x10 | NotEmbedded, 19,755,503 tests, 1,153 contacts | cpu-only | 3010.15 | 2662.28/2106.70 | 2474.55 | 2474.55 | 1.0x | - |
| Giant x10 | | gpu-cpu before | 1712.08 | 1218.56/1228.04 | 1268.93 | 1268.93 | 1.9x / 2.0x / 2.0x | |
| Giant x10 | | **gpu-cpu after** | 1071.83 | 751.27/967.34 | 1422.80 | 1422.80 | 2.8x / 1.7x / 1.7x | 1.42x |
| Giant x10 | | gpu-only | N/A | N/A | N/A | N/A | N/A | N/A |

Results:
- **Kept.** The screen is a clear win where the pair tests mattered:
  Huge 1.41-1.58x, Giant 1.17-1.42x faster in the gpu-cpu lane, with the same
  outcome and report in every cell. Medium is 1.0-1.2x. Small is unchanged
  within noise (0.90x / 1.06x; 0.03 ms on 0.4 ms).
- **Against the CPU** the gpu-cpu lane now reaches 2.1-3.0x at x1 and
  1.5-2.8x at x10 (median). That is still below the 5x goal: the lane is now
  bound by the CPU part of `apply_gpu` that the screen does not touch, the
  offset materialization (`apply_without_embedding`, vertex normals and
  positions) and `ExactTriangles::new`.
- **Uncertain share with the 2^-19 bound** (Giant, host reference, correctness
  profile): 67,259 of 17,225,856 index-adjacent pairs (0.39%) and 16,617 of
  2,529,647 box pairs (0.66%), against 0.23% / 0.34% at 2^-20. The exact
  remainder on the CPU is 13.9 ms single-threaded instead of 775 ms for all
  pairs (giant-profile.log (`results/2026-11-08-windows-w7-offset-screen/giant-profile.log`)).
  The 4x margin costs about 10 ms of single-thread exact tests on Giant,
  spread over the CPU cores; kept for the safety margin.
- **GPU-certified pairs equal the host reference** on the test fixtures:
  3,808 of 59,772 (-0.3), 12,576 of 125,053 (-0.6), 2,136 of 26,437 (0.5),
  0 uncertain at 0.01 (`gpu_screen_certifies_only_exact_none_pairs`).

### Gates (at `a398a048`)

- `cargo test --release -p crater-mesh --test gpu_offset`: natively and with
  `CRATER_GPU_LIMITS=webgpu-default`, both pass.
- `gpu_offset_dx12::offset_embedding_kernels_compile_on_dx12`: pass.
- `cargo test --release -p crater-mesh --lib`: 566 passed, 0 failed.
- `cargo check -p crater-wasm --target wasm32-unknown-unknown`: green.

Logs under results/2026-11-08-windows-w7-offset-screen/tests.

### Rejected or not pursued

- **The f32 screen on the CPU lane:** not used. On the CPU the screen costs
  more than the exact test it would save (805 against 585 ms
  single-threaded on Giant, see "How much the screen leaves to the CPU"):
  Shewchuk's f64 filter is already cheap there. `apply` (cpu-only) is
  unchanged.
- **A second pass over the full box-pair list:** not built. Fusing the
  screen into the BVH walk never materializes the 2.5M Giant box pairs
  (20 MB) on the GPU or the bus.
- **Uncertain lists sized for every candidate:** not used (17.2M adjacent
  pairs on Giant would need 138 MB, above the WebGPU default storage
  binding). The lists start at one pair per 32 triangles and grow to the
  reported count with a rerun; that is exact and rare.
- **Certifying contacts on the GPU:** not needed. Giant has 1,153 contacts
  among 19.8M candidates; they stay in the uncertain list.

### What is left

- The gpu-cpu lane is now bound by the CPU part of `apply_gpu` that the
  screen does not touch: the offset materialization (`apply_without_embedding`,
  vertex normals and positions) and `ExactTriangles::new`. Moving the
  materialization to the GPU (positions computed and refitted on the GPU,
  downloaded once) is the next step for Huge and Giant.
- gpu-only stays N/A: the result is the CPU-materialized mesh and an exact
  report decided on the CPU.
- No competitor has the same exact embedding contract (inventory), so the
  competitor columns are N/A.
- An independent review of the bound derivation is still open.

## WebGPU-limit fix for the pair screen and the gpu-cpu phase trace (2026-11-08, `gpu-w7/offset-screen`)

### The merge blocker

At `1faf1d02`, `ScreenStorage::pair_storage` (and the box-pair list in
`search_pairs` / `search_screened`) grew to `next_power_of_two(count)` with no
device-limit check. Reproduction (reviewer): a 900x900 plane,
`ThickenOpenSheets(0.05)`, `DiagnoseExact`, `CRATER_GPU_LIMITS=webgpu-default`
(3,247,200 output triangles). About 20M index-adjacent pairs stay uncertain
(coplanar neighbours), so the screen list asked for a 256 MiB binding against
the 128 MiB cap. The device was poisoned and `apply_gpu` returned
`DeviceUnavailable` where `apply` returns `ExactlyEmbedded`.

Fix (`crates/crater/src/gpu_offset.rs`):
- **Pair-list cap.** `pair_limit` = min(`max_storage_buffer_binding_size`,
  `max_buffer_size` - 16) / 8 pairs, from the device limits. The initial lists
  are clamped to it, and growth goes through `grown_capacity(count, limit)`:
  the next power of two capped at the limit, or `None` when `count` itself
  does not fit. Nothing larger than the cap is ever created.
- **Fallbacks, all exact.** When either screen list would not fit,
  `search_screened` returns `None` before growing anything, and `apply_gpu`
  takes the unscreened path (`LocalExactContacts` + `search_pairs`). When the
  box-pair list of `search_pairs` would not fit, the exact path takes the CPU
  broad phase (`diagnose_exact_embedding(.., None, ..)`) and the potential
  policies take the CPU sweep (`diagnose_embedding`), which is exactly what
  `apply` runs. `potential_pairs` (public list API) returns a `DeviceLimit`
  error instead of poisoning the device.
- **Combined readback.** The screen readback is
  `16 + (box_window + adjacent_window) * 8` bytes. Each window is at most its
  list (so at most the binding cap), but the sum could pass
  `max_buffer_size`. The larger window is halved until the sum fits; pairs
  beyond a window were already read by `read_rest`, so the result is
  unchanged.
- **Domain first.** `screen_domain` is now decided before the screen is
  dispatched, so out-of-domain outputs (above 2^40, subnormal, non-finite)
  never run it. It runs beside the position upload (`rayon::join`), so it
  costs no latency.

Tests (all pass, natively and with `CRATER_GPU_LIMITS=webgpu-default`):
- `gpu_offset_large_coplanar_sheet_stays_within_device_limits`
  (`tests/gpu_offset.rs`): the reviewer's 900x900 case. Under webgpu-default
  it falls back to the unscreened path, and the result equals `apply`
  (`ExactlyEmbedded`, same report and vertices). It takes 7-28 s per run,
  mostly the CPU reference. The phase trace confirms the path: under
  webgpu-default the screen returns after its count pass and the unscreened
  path runs, with no `exact_remainder` phase. Natively it stays screened
  (`tests/large-sheet-trace-*.log`).
- `small_pair_cap_falls_back_to_the_unscreened_path` (unit test): forces a
  cap of 2,048 pairs and a buffer cap of one and a half lists. It covers a
  thickened 48x40 sheet, a sphere offset by 0.01, and a folded sphere (-0.6,
  many box pairs) across four policies and two budgets. It asserts that the
  screen fell back, that no list or readback exceeds the caps, that the
  results equal `apply` (report and vertices, or the same error), and that
  the device is still healthy afterwards.
- `grown_capacity_stays_within_the_limit` (unit test): the capacity arithmetic,
  including `u32::MAX` and the WebGPU default limits.
- `gpu_offset_embedding_equals_cpu` and
  `gpu_screen_certifies_only_exact_none_pairs`: unchanged and passing.

### A/B: the fix costs nothing on the gpu-cpu lane

A is the `1faf1d02` code and B is this fix. Both run the gpu-cpu lane
(`SCREEN_LANES=gpu offset-gpu-screen SCALE 1 SAMPLES WARMUPS`), interleaved
ABBA in one GPU lock hold (19:54:56-19:56:11Z, host CPU load 34-54%). Each run
checks that its last result equals the CPU result. Median of the per-run
medians. With only 8-30 samples per run, the last column is the per-run
**max**, not a p99.

| Case | Build | Runs | One-hit ms | Median ms (per run) | Median | p95 ms (mean) | max ms (mean) | B/A median |
|---|---|---:|---:|---|---:|---:|---:|---:|
| Small x1 (ExactlyEmbedded, 30 samples/run) | A | 2 | 2.70 | 0.29/0.40 | 0.34 | 0.48 | 0.49 | |
| Small x1 | **B** | 2 | 2.62 | 0.32/0.32 | 0.32 | 0.45 | 0.57 | 0.94 |
| Medium x1 (ExactlyEmbedded, 20 samples/run) | A | 2 | 2.93 | 1.96/1.93 | 1.94 | 2.23 | 3.18 | |
| Medium x1 | **B** | 2 | 3.15 | 2.19/2.24 | 2.21 | 2.45 | 2.50 | 1.14 |
| Huge x1 (ExactlyEmbedded, 12 samples/run) | A | 6 | 14.91 | 13.92/15.51/17.62/18.55/14.88/16.61 | 16.06 | 19.22 | 19.22 | |
| Huge x1 | **B** | 6 | 14.09 | 14.14/12.92/12.28/13.08/13.97/14.90 | 13.52 | 36.46 | 36.46 | 0.84 |
| Giant x1 (NotEmbedded, 8 samples/run) | A | 4 | 122.86 | 93.58/102.05/85.03/96.10 | 94.84 | 104.14 | 104.14 | |
| Giant x1 | **B** | 4 | 117.13 | 99.10/89.78/97.55/78.77 | 93.66 | 104.92 | 104.92 | 0.99 |

Result: neutral within noise, as expected for a limit check. Huge is 0.84x
and Giant 0.99x; Medium is +0.27 ms (1.14x, 2 runs) and Small -0.02 ms. The
Huge B p95/max mean comes from one 100+ ms outlier in one run; the other five
B runs stay within 17 ms. The fix is kept because it is a correctness fix.

The calmer host (34-54% load against 88-100% in the earlier holds) puts
Giant x1 gpu-cpu at about 94 ms here. The 190 ms in the section above was
measured at 88-94% load. This hold ran the gpu-cpu lane only, so no same-hold
CPU ratio is claimed. Against the earlier cpu-only medians (351-443 ms) it
would be about 4x, still short of the 5x (79 ms) goal.

An earlier hold of the same A/B (19:29-19:32Z, CPU load 100%, first B build
with the domain check serial before the dispatch) was too noisy to use:
Huge runs of 13-480 ms. Its raw data are kept as `ab-limits-noisy-hold/`.
After it, the domain check was moved beside the upload (B above).

Competitor: N/A (no competitor has this exact embedding contract, see above).
gpu-only: N/A (the result is the CPU-materialized mesh and exact report).
Raw JSON: results/2026-11-08-windows-offset-screen.

### Phase trace (`CRATER_TRACE_OFFSET=1`), Giant x1

`CRATER_TRACE_OFFSET=1` (native only, read once per process, no effect
on results) prints per-phase wall times of `apply_gpu` and of the surface
materialization on stderr. Giant x1, 14 gpu-cpu calls of the first B build,
at 100% host CPU load. Times are medians, with the minimum in brackets
(giant-x1-phase-trace.log (`results/2026-11-08-windows-offset-screen/giant-x1-phase-trace.log`)).

| Phase | Median ms (min) |
|---|---:|
| `apply_without_embedding` total | 125.1 (94.0) |
| - surface positions (`surface_vertices`, parallel blocks, serial push) | 36.4 (26.6) |
| - triangle / attribute / material copies | 5.6 (4.5) |
| - `Mesh::new_with_attributes` | 5.9 (5.4) |
| - vertex and triangle provenance (serial, 1.33M + 2.65M entries) | 20.0 (16.6) |
| - `finish` (report assembly, diagnostics clones) | 43.5 (18.0) |
| position upload + BVH refit submit | 11.4 (9.7) |
| `screen_domain` | 0.9 (0.6) |
| GPU screen + readback (beside `ExactTriangles::new`, 3.9 ms) | 25.7 (20.9) |
| exact remainder on the CPU | 11.8 (2.4) |

`apply_without_embedding` is about 70% of the call. The GPU screen with its
readback is about 15%, and the exact decisions are under 10%. Step 1 of the
plan (an output template per `PreparedMeshOffset`, with only positions per
apply) is where the remaining 5x gap is.

### Step 1, first piece: parallel surface provenance (kept)

`surface_vertex_provenance` and `surface_triangle_provenance` used to fill
1.33M + 2.65M entries serially (17-20 ms in the trace above). Tables of 2^16
or more entries now fill in parallel with `par_extend` into the storage
already reserved by `try_vec_with_capacity`. There is no reallocation and the
allocation-failure behavior is unchanged. The entries and their order are the
same by construction, and each run checks that its result equals `apply`'s.
This also speeds up `apply` (cpu-only), because it builds the same tables.

A is `6236523b` (the limit fix above) and B adds this change. The lane is
gpu-cpu. The ABBA runs (Huge, then Giant twice) were in one hold, 20:13:08-20:15:05Z.
The host load rose to 100% during the second Giant ABBA. The last column is
the per-run **max** (8-12 samples), not a p99.

| Case | Build | Runs | One-hit ms | Median ms (per run, r1/r2) | Median | p95 ms (mean) | max ms (mean) | B/A median |
|---|---|---:|---:|---|---:|---:|---:|---:|
| Huge x1 | A | 2x2 | 22.91 | 16.73/17.20, 17.72/18.51 | 17.46 | 23.45 | 23.45 | |
| Huge x1 | **B** | 2x2 | 21.70 | 19.97/14.66, 17.43/16.48 | 16.96 | 31.63 | 31.63 | 0.97 |
| Giant x1, first ABBA | A | 2x2 | 76.03 | 90.86/74.38, 110.65/100.75 | 95.81 | | | |
| Giant x1, first ABBA | **B** | 2x2 | 67.45 | 62.95/62.71, 66.00/69.15 | 64.48 | | | 0.67 |
| Giant x1, second ABBA (100% load) | A | 2x2 | | 147.14/145.21, 121.38/147.84 | 146.18 | | | |
| Giant x1, second ABBA (100% load) | **B** | 2x2 | | 146.58/141.83, 151.10/141.45 | 144.21 | | | 0.99 |
| Giant x1, all | A | 4x2 | 76.03 | | 116.01 | 164.47 | 164.47 | |
| Giant x1, all | **B** | 4x2 | 67.45 | | 105.30 | 151.13 | 151.13 | 0.91 |

Result: kept. Giant x1 is 0.67x in the quieter ABBA, where B reaches
63-69 ms. That is under the 79 ms 5x mark, measured against the earlier
cpu-only medians (351-443 ms), not a same-hold CPU lane. The ABBA at 100%
load is neutral (0.99x), and so is Huge (0.97x). Overall, 0.91x median of
medians. Raw data: ab-provenance (`results/2026-11-08-windows-offset-screen/ab-provenance`).
The same-hold 5x verdict, with the cpu-only lane and the x10 cells, still
needs a calm-host hold (pending).

### Gates (this round, final code)

Logs are under results/2026-11-08-windows-offset-screen/tests.

- `tests/gpu_offset.rs`: 2 of 2 pass, natively and with `CRATER_GPU_LIMITS=webgpu-default`.
- `gpu_offset::tests` (lib): 3 of 3 pass under webgpu-default; they also pass natively in the full lib run.
- `gpu_offset_dx12`: passes. No shader changed.
- `cargo test --release -p crater-mesh --lib`: 572 passed, 0 failed, 52 ignored.
  This and all gates above were re-run after merging `origin/facenormals-group-tmp`
  `6470fd94` (merge `4fc59190`). No timing hold was run on the merged tree.
- `cargo check -p crater-wasm --target wasm32-unknown-unknown` and
  `cargo check --release -p crater-mesh --features gpu --target wasm32-unknown-unknown`:
  green. The one warning, `SWEEP_BLOCK` unused on wasm, was already there.

### Rejected or not done (this round)

- **Domain check serial before the dispatch:** replaced. It put about 1 ms of
  parallel work on the critical path, and the noisy first hold could not
  rule out a cost. It now runs beside the upload.
- **Shrinking only the readback when a list does not fit:** not possible for
  the lists themselves. A list the kernel appends to must hold every
  reported pair, so a list over the cap means the unscreened path. Only the
  combined readback window shrinks, because its overflow is read
  separately.
- **Step 1 (output template, positions only per apply): partly done.** The
  parallel surface provenance is kept (see above). Still pending:
  1. the `finish` phase (18-44 ms in the trace, not yet broken down);
  2. single-pass parallel positions with the lowest-index error kept
     (27-36 ms);
  3. the thicken provenance, which is still serial;
  4. a full per-`PreparedMeshOffset` output template.

  Each must keep `MeshOffsetResult` bit-identical and needs its own
  same-hold A/B.

## Wave 10 (2026-11-08, `gpu-w10/offset`): per-call output template and the same-hold 5x verdict

Base: `origin/facenormals-group-tmp` at `9bd7a8b0` (A, "before"). After:
`732efbef` (B, "after"). The base had not moved when this section was
written, so the measured tree is the final one.

### What changed

A surface offset's output topology, attributes, materials and provenance
are fixed per `PreparedMeshOffset`. Its template is the prepared source
mesh itself: the output triangles, attributes and materials are copies of
the source's. Each call now writes only what depends on the distance.

1. **Positions in place.** `surface_vertices` writes the positions in
   parallel straight into the output (`par_extend` into the reserved
   storage). A second parallel pass counts the moved vertices and finds the
   lowest overflowing vertex. A converted position is non-finite exactly
   when `convert_position` fails, and unconverted positions are the finite
   source positions, so the error is the one a serial pass reports. This
   replaces the parallel blocks with a serial push.
2. **Parallel copies** of the template tables (`try_clone_slice` of 2^16 or
   more entries: `par_extend` into the reserved storage, same
   allocation-failure behavior).
3. **No revalidation and no eager content hash.** The output mesh is built
   with `Mesh::from_boolean_output`. Its topology and attributes are the
   validated source's, and every position is finite. The mesh is equal
   (`PartialEq` on the data), and its lazily computed fingerprint equals the
   eager one. This is tested.
4. **The report beside the GPU check** (`apply_gpu`, surface offsets with an
   exact policy). `surface_mesh` builds the mesh. Then the CPU assembles the
   report (provenance, coordinate topology, input clones) while the GPU
   uploads, refits and screens and the CPU decides the exact remainder. A
   report error comes first, as in `apply`. The upload's topology check
   compares in parallel blocks.

`apply` (cpu-only) gains items 1-3. `ThickenOpenSheets` keeps its path.
`ExactTriangles` cannot be reused across calls (it is built from the
positions), but it already runs beside the GPU screen (2.5 ms, off the
critical path).

### Exactness

- `tests/gpu_offset.rs` now compares the whole GPU mesh (`gpu.mesh ==
  cpu.mesh`: positions, triangles, attributes, materials) and its
  fingerprint with `apply`'s, besides the report and the errors. It adds an
  overflowing distance (`1e300`), whose error (the lowest overflowing vertex)
  must equal `apply`'s. The far-sphere case covers the unscreened path.
  Natively and with `CRATER_GPU_LIMITS=webgpu-default`: pass.
- `offset::unit_tests::blocked_surface_vertices_match_serial_offset` adds
  overflow cases on a 41K-vertex mesh (`±1e300`, `±3.45e38`), checked against
  a serial reference. It also checks that the surface mesh equals the
  publicly constructed one, fingerprint included.
- Every benchmark run checks that the last result of each lane equals the
  CPU report.
- No shader changed. No new GPU buffer.

### Phase trace after (B, Giant x1, gpu-cpu, `CRATER_TRACE_OFFSET=1`)

32 calls in hold 2, at 22% host load. The first four (cold) calls are left
out. Median (min) ms:
trace-B-giant-x1.log (`results/2026-11-08-windows-w10-offset/hold2/trace-B-giant-x1.log`).

| Phase | Before (wave 9 trace, 100% load) | After |
|---|---:|---:|
| `apply_without_embedding` / `surface_mesh` (critical path) | 125.1 (94.0) | 6.3 (5.5) |
| - positions | 36.4 (26.6) | 3.3 (3.0) |
| - copies | 5.6 (4.5) | 2.8 (2.4) |
| - `Mesh` construction | 5.9 (5.4) | 0.1 (0.0) |
| report: provenance (beside the GPU) | 20.0 (16.6) serial | 6.6 (5.7) |
| report: `finish` (beside the GPU) | 43.5 (18.0) | 18.2 (15.0) |
| upload + refit submit + `screen_domain` | 11.4 (9.7) | 12.7 (11.6) |
| GPU screen + readback (beside `ExactTriangles::new`) | 25.7 (20.9) | 19.2 (19.0) |
| exact remainder | 11.8 (2.4) | 1.9 (1.7) |
| report + embedding (the joined step) | - | 36.4 (33.2) |

The CPU materialization left the critical path. A Giant call is now
`surface_mesh` (6 ms), then the GPU side: upload (13 ms), screen (19 ms) and
remainder (2 ms). The report side (provenance 7 ms plus `finish` 15-34 ms)
runs beside it and is sometimes the longer side (bimodal `finish`).

### Before / after, three lanes

`offset-gpu-screen SCALE COPIES SAMPLES WARMUPS`, default limits, Windows 11,
RTX 4090 (Vulkan), Ryzen 9 7950X. Every cell is a same-hold interleaved A/B,
ABBA, except Giant x10 (AB). Each run measures both lanes in both orders
(cpu-only first, then gpu-cpu first). "x vs same-build cpu-only" is the 5x
verdict: the gpu-cpu lane against the CPU fallback that ships with it.
"x vs base cpu-only" uses the before build's CPU lane. Medians are the
median over runs and rounds. p95 is the median of the per-run p95. With 2-30
samples per run, the **p99 column is the per-run maximum** (median over
runs), not a 500-sample p99: a Giant x10 call costs 0.5-2.7 s, so 500
samples do not fit in a 3-minute hold. One-hit is the first timed call of
the first run.

Holds and host CPU load at lock time (other agents compiling):
- hold 6 (Small, Medium, Giant x1): 22:42:15-22:43:28Z, 84%;
- hold 5 (Huge x1, Huge x10): 22:32:24-22:33:51Z, 32%;
- hold 2 (Small, Medium x10): 22:04:55-22:05:36Z, 22%;
- hold 4 (Giant x10): 22:24:08-22:27:04Z, 100%. The 175 s cap stopped this
  hold after the first A and B run, so this cell is AB only.

Competitor: N/A. No competitor (Trueform, MeshLib, Manifold) has an exact
embedding certificate for an offset surface (see the inventory).
gpu-only: N/A. The result is the CPU-materialized mesh and an exact report.

| Case | Build | Lane | Runs x rounds | One-hit ms | Median ms | p95 ms | p99 ms (max) | x vs same-build cpu-only (med / p95 / p99) | x vs base cpu-only (median) | after/before (median) |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| Small x1 (ExactlyEmbedded, 30/round) | before | cpu-only | 4 | 0.51 | 0.42 | 0.46 | 0.47 |  |  |  |
| Small x1 | before | gpu-cpu | 4 | 1.78 | 0.32 | 0.40 | 0.66 | 1.3x / 1.2x / 0.7x | 1.3x |  |
| Small x1 | **after** | cpu-only | 4 | 0.47 | 0.44 | 0.47 | 0.51 |  |  | 1.03 |
| Small x1 | **after** | gpu-cpu | 4 | 1.21 | 0.30 | 0.50 | 0.64 | 1.5x / 0.9x / 0.8x | 1.4x | 0.91 |
| Small x1 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |
| Medium x1 (ExactlyEmbedded, 20/round) | before | cpu-only | 4 | 4.34 | 4.21 | 4.84 | 5.07 |  |  |  |
| Medium x1 | before | gpu-cpu | 4 | 2.92 | 1.93 | 2.22 | 2.27 | 2.2x / 2.2x / 2.2x | 2.2x |  |
| Medium x1 | **after** | cpu-only | 4 | 4.26 | 4.25 | 4.61 | 4.74 |  |  | 1.01 |
| Medium x1 | **after** | gpu-cpu | 4 | 1.74 | 1.22 | 1.37 | 1.40 | 3.5x / 3.4x / 3.4x | 3.5x | 0.63 |
| Medium x1 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |
| Huge x1 (ExactlyEmbedded, 12/round) | before | cpu-only | 4 | 43.22 | 41.24 | 44.56 | 44.56 |  |  |  |
| Huge x1 | before | gpu-cpu | 4 | 13.57 | 12.50 | 13.95 | 13.95 | 3.3x / 3.2x / 3.2x | 3.3x |  |
| Huge x1 | **after** | cpu-only | 4 | 39.01 | 38.62 | 41.66 | 41.66 |  |  | 0.94 |
| Huge x1 | **after** | gpu-cpu | 4 | 8.46 | 8.27 | 9.71 | 9.71 | 4.7x / 4.3x / 4.3x | 5.0x | 0.66 |
| Huge x1 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |
| Giant x1 (NotEmbedded, 6/round) | before | cpu-only | 4 | 176.85 | 183.78 | 192.24 | 192.24 |  |  |  |
| Giant x1 | before | gpu-cpu | 4 | 104.96 | 70.95 | 77.39 | 77.39 | 2.6x / 2.5x / 2.5x | 2.6x |  |
| Giant x1 | **after** | cpu-only | 4 | 194.76 | 175.53 | 191.57 | 191.57 |  |  | 0.96 |
| Giant x1 | **after** | gpu-cpu | 4 | 71.90 | 43.74 | 45.13 | 45.13 | 4.0x / 4.2x / 4.2x | 4.2x | 0.62 |
| Giant x1 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |
| Small x10 (ExactlyEmbedded, 12/round) | before | cpu-only | 4 | 4.94 | 4.03 | 4.67 | 4.67 |  |  |  |
| Small x10 | before | gpu-cpu | 4 | 5.89 | 3.58 | 4.89 | 4.89 | 1.1x / 1.0x / 1.0x | 1.1x |  |
| Small x10 | **after** | cpu-only | 4 | 5.13 | 4.29 | 4.69 | 4.69 |  |  | 1.06 |
| Small x10 | **after** | gpu-cpu | 4 | 4.60 | 2.96 | 3.48 | 3.48 | 1.5x / 1.3x / 1.3x | 1.4x | 0.83 |
| Small x10 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |
| Medium x10 (ExactlyEmbedded, 8/round) | before | cpu-only | 4 | 46.44 | 42.48 | 43.75 | 43.75 |  |  |  |
| Medium x10 | before | gpu-cpu | 4 | 21.99 | 20.47 | 22.12 | 22.12 | 2.1x / 2.0x / 2.0x | 2.1x |  |
| Medium x10 | **after** | cpu-only | 4 | 46.78 | 41.69 | 44.29 | 44.29 |  |  | 0.98 |
| Medium x10 | **after** | gpu-cpu | 4 | 14.21 | 13.74 | 14.12 | 14.12 | 3.0x / 3.1x / 3.1x | 3.1x | 0.67 |
| Medium x10 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |
| Huge x10 (ExactlyEmbedded, 4/round) | before | cpu-only | 4 | 515.61 | 409.44 | 434.62 | 434.62 |  |  |  |
| Huge x10 | before | gpu-cpu | 4 | 247.39 | 170.12 | 173.41 | 173.41 | 2.4x / 2.5x / 2.5x | 2.4x |  |
| Huge x10 | **after** | cpu-only | 4 | 432.40 | 369.77 | 397.44 | 397.44 |  |  | 0.90 |
| Huge x10 | **after** | gpu-cpu | 4 | 197.60 | 120.74 | 138.79 | 138.79 | 3.1x / 2.9x / 2.9x | 3.4x | 0.71 |
| Huge x10 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |
| Giant x10 (NotEmbedded, 2/round, AB only, 100% load) | before | cpu-only | 2 | 3773.38 | 2706.49 | 3470.55 | 3470.55 |  |  |  |
| Giant x10 | before | gpu-cpu | 2 | 1511.12 | 1003.16 | 1175.39 | 1175.39 | 2.7x / 3.0x / 3.0x | 2.7x |  |
| Giant x10 | **after** | cpu-only | 2 | 2819.05 | 2392.11 | 2480.74 | 2480.74 |  |  | 0.88 |
| Giant x10 | **after** | gpu-cpu | 2 | 922.48 | 487.13 | 499.15 | 499.15 | 4.9x / 5.0x / 5.0x | 5.6x | 0.49 |
| Giant x10 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |

Other same-hold A/B holds point the same way. They were noisier because the
host was at 93-100% load, and they are kept as supporting data:
- hold 1 (x1, ABBA): gpu-cpu after/before 0.78 Small, 0.54 Medium,
  0.87 Huge. The Giant x1 runs hit the hold cap.
- hold g1 (Giant x1, 93% load): 52.2 against 78.8 ms (0.66x); 4.3x the
  same-build cpu-only lane.
- hold 3 (99% load): Giant x1 50.7 against 124.0 ms; Huge x1 11.5 against
  17.3 ms.

### Verdict

- **Kept.** The gpu-cpu lane is faster in every cell: 0.62x Giant x1, 0.49x
  Giant x10, 0.66x Huge x1, 0.71x Huge x10, 0.63-0.67x Medium, 0.83-0.91x
  Small (median after/before). Results are bit-identical: same mesh,
  fingerprint, report and errors.
- **5x against the shipped CPU fallback (same build, same hold):**
  - Giant x10: 4.9x median, 5.0x p95/max (5.6x against the base CPU lane;
    AB only, 100% load).
  - Huge x1: 4.7x (5.0x against the base CPU lane).
  - Giant x1: 4.0x (4.2x against the base CPU lane). 5x would need 35 ms;
    the call is 44 ms.
  - Huge x10: 3.1x. Medium: 3.1-3.5x. Small: 1.4-1.5x (latency-bound,
    accepted).

  The CPU lane itself got 0-12% faster from items 1-3 (Huge, Giant), which
  raises the bar the GPU lane is judged against.
- **What still bounds Huge and Giant:** the GPU side of the call. On Giant
  x1 that is the position upload with the refit submit (12.7 ms, 16 MB at
  the Gen1 link), the screen (19 ms) and the exact remainder (2 ms), after
  the 6 ms `surface_mesh`. CPU materialization is no longer on the critical
  path. The next steps are in "What is left".

### Rejected (this round)

- **Coordinate topology in one parallel pass, beside the provenance tables**
  (C: all volume terms in parallel, then the in-order serial sum on one
  thread beside a parallel degenerate count; provenance and topology joined).
  It was bit-identical by construction and passed the tests. Hold 3,
  interleaved with B (99% load): Giant x1 gpu-cpu 54.1 against 50.7 ms
  (C/B 1.07), Huge x1 13.6 against 11.5 ms (1.18). Not a win, so it was
  reverted. The report side runs beside the GPU, so shortening it only pays
  when it is the longer side.
- **Cached provenance tables in the template (clone per call):** not built.
  A clone writes the same 48 MB as generating the tables and also has to
  read them. Generation (6.6 ms, parallel) runs beside the GPU anyway.
- **Reusing `ExactTriangles` across calls:** not possible. It is built from
  the positions, which change on every call. It runs beside the GPU screen
  (2.5 ms) and is not on the critical path.

### What is left

- Giant x1 (4.0x) and Huge x10 (3.1x) miss 5x. The critical path is now
  the GPU side:
  - the upload: about 2.8 ms could overlap by starting the upload from the
    positions before the topology copies;
  - a persistent mapped upload ring for the 16 MB position write;
  - the screen kernel itself (19 ms on Giant).
- gpu-only stays N/A: the result is a CPU mesh and an exact report.
- No competitor has this exact contract, so the competitor columns stay N/A.

### Gates (at `732efbef`; the base had not moved, so no merge was needed)

Logs are in results/2026-11-08-windows-w10-offset/tests.

- `tests/gpu_offset.rs`: 2 of 2 pass, natively and with `CRATER_GPU_LIMITS=webgpu-default`.
- `gpu_offset::tests` (lib, webgpu-default): 3 of 3 pass.
- `offset` lib tests (gpu feature): 24 pass.
- `gpu_offset_dx12`: passes. No shader changed.
- `cargo test --release -p crater-mesh --lib`: 573 passed, 0 failed, 54 ignored.
- `cargo check -p crater-wasm --target wasm32-unknown-unknown` and
  `cargo check --release -p crater-mesh --features gpu --target wasm32-unknown-unknown`:
  green.

Raw JSON, hold logs and scripts:
results/2026-11-08-windows-w10-offset
(`main-table.md` is generated by `table.py`; runs the hold cap stopped are
kept as `*.killed-at-hold-cap.json`).

## Wave 11 (2026-11-09, `gpu-w11/offset`): early streamed upload, mapped upload ring, slot-pruned screen

Base: `origin/facenormals-group-tmp` at `baca2119` (A, "before"). After: the
commit that adds this section (J, "after"). The base had not moved when this
was written (fetched at 16:55Z), so no merge was needed.

Wave 10 left the GPU side of the call on the critical path. On Giant x1 that
was the 16 MB position upload with the refit submit (12.7 ms), the screen
(19 ms) and the exact remainder (2 ms). This round worked through the three
next steps in order.

### What changed

1. **The upload starts before the table copies** (surface offsets with an
   exact policy, 2^15 vertices or more). `PreparedMeshOffset::surface_mesh_with`
   computes the positions, then runs the caller's work (`beside`) next to the
   triangle, attribute and material copies (`rayon::join`). The upload and
   the refit submit go up beside the copies, and the provenance tables are
   built beside the upload. The report's `finish` still runs beside the GPU
   screen.
2. **A persistent mapped upload ring.** `GpuPreparedOffsetEmbedding` keeps one
   `MAP_WRITE | COPY_SRC` buffer of 12 bytes per vertex, created mapped. Each
   call writes into it, unmaps it, copies it into the packed query buffer
   (VRAM to VRAM, about 0.4 ms on Giant), submits the refit, and remaps it
   (`map_async`) for the next call. When the buffer is not mapped back yet,
   or `CRATER_OFFSET_STAGING=0` is set, or it would exceed
   `max_buffer_size`, the call uses the old `queue.write_buffer` path.
   - **Positions streamed into it.** On wgpu 30 / Vulkan the mapped buffer is
     device-local and host-visible (ReBAR), so the CPU write itself crosses
     the Gen1 link (about 2.2-2.9 GB/s, 6-7 ms for 16 MB). That write now
     happens while the positions are computed. The parallel position pass
     writes blocks of 4096 vertices into the output and hands each block to a
     sink, which copies it into the mapped range. The domain test
     (`coordinate_in_domain`, factored out of `screen_domain`) and the
     invalid-coordinate test are fused into the same copy.
   - **Topology check once per source.** The upload's topology check (the
     output's triangles against the prepared ones) runs once per source mesh.
     The embedding keeps a clone of the checked source (`Mesh` shares its
     data through an `Arc`), and `Mesh::shares_data` recognizes it.
3. **The screen kernel visits each unordered pair once.** Each node of the
   BVH gets the exclusive end of its leaf-slot range (`node_ends`, computed
   on the host bottom-up, binding 10). A triangle walks only subtrees that
   hold slots above its own, and starts each leaf after its own slot. It emits
   `(min, max)` of the two triangle ids. The old kernel found every pair from
   both sides. If the BVH order is unexpected (a child before its parent),
   every end is `u32::MAX` and nothing is skipped. The certified side test,
   the pair contract and the CPU remainder are unchanged.
4. **Smaller meshes keep the wave-10 order.** Below 2^15 vertices
   (`STREAMED_SURFACE_VERTICES`), `apply_gpu` builds the mesh, then uploads
   beside the report as before (it still uses the ring and the once-per-source
   topology check). Handing the small pieces of work to the pool cost more
   than it overlapped (see the rejected list).

`apply` (cpu-only) is unchanged apart from the shared position pass (the sink
is `None` there). The wasm build keeps its sequential path and the queue
upload.

### Exactness

- New test `gpu_surface_offset_streamed_upload_equals_cpu`
  (`tests/gpu_offset.rs`). It uses a 41K-vertex deformed sphere (over 2^15
  vertices) with one prepared embedding, and runs the distances `0.01, -0.3,
  1e300, 0.01, -0.6, 0.02` in sequence. The ring is remapped between calls,
  and the overflow error must not disturb later calls. Each result must equal
  `apply`: mesh, fingerprint, report, or the same error. After step 3, a
  source with the same vertices and reversed winding (a foreign topology of
  the same size) must fail with `GpuOffsetError::Gpu`, and the next calls
  must still be exact.
- `offset::unit_tests::blocked_surface_vertices_match_serial_offset` now also
  checks the sink. Every vertex must arrive exactly once, bit-equal to the
  `None` path, including the overflow cases.
- New `gpu_offset::tests::node_slot_ends_bound_every_subtree`. It checks the
  slot ends on a hand-built BVH, and the `u32::MAX` fallback for unordered or
  out-of-range children.
- In every benchmark run, the last result of each lane must equal the CPU
  report. The outcome counters (`candidate_pair_tests`,
  `index_adjacent_pair_tests`, `exact_intersections`, status) are identical
  between before and after in every final run, for example Giant: 19,755,503
  candidate tests and 1,153 exact intersections in both.

### Phase trace (Giant x1, gpu-cpu, `CRATER_TRACE_OFFSET=1`)

Before: A in hold 1 (41% host load). After: H (the same code as J above
2^15 vertices) in hold 6 (45% load). Cold calls are left out. Median (min)
ms:
hold1/trace-A-t1.log (`results/2026-11-09-windows-offset/hold1/trace-A-t1.log`),
hold6/trace-H-t1.log (`results/2026-11-09-windows-offset/hold6/trace-H-t1.log`).

| Phase | Before (A) | After (H) |
|---|---:|---:|
| positions (after: including the streamed 16 MB write) | 3.7 (3.1) | 7.2 (6.7) |
| copies (after: beside the upload and the provenance) | 2.8 (2.5) | 6.3 (5.6) |
| `surface_mesh` total | 6.7 (5.8) | 13.8 (12.4) |
| upload + refit submit + `screen_domain` (after: inside the copies step) | 13.1 (9.6) | 0.6 (0.4) |
| screen (`search_screened`, beside `ExactTriangles::new`) | 14.5 (9.7) | 12.6 (11.4) |
| exact remainder | 2.5 (1.8) | 1.8 (1.6) |
| report + embedding (the joined step) | 34.9 (27.2) | 15.6 (14.1) |
| report `finish` (beside the GPU) | 26.6 (16.1) | 13.7 (12.6) |

The upload left the critical path. The 16 MB PCIe write now overlaps the
position computation, which grows from 3.7 to 7.2 ms instead of adding
13 ms. Trace level 2 waits on each GPU stage. In hold 2 at high clocks it
measured refit 0.25 ms, box kernel 3.5 ms, adjacent kernel 1.2 ms and
readback about 1.3 ms. When the GPU duty cycle is low, the RTX 4090 drops to
P5 (about 700-800 MHz) inside the timed loops, and the same kernels take
about 3x longer (box kernel 9.5 ms in hold 6). The kernel numbers therefore
vary with the clock state, not with the code.

### Before / after, three lanes

`offset-gpu-screen SCALE COPIES SAMPLES WARMUPS`, default limits, Windows 11,
RTX 4090 (Vulkan, PCIe Gen1 x16), Ryzen 9 7950X. A is `baca2119`, J is this
commit. Every cell is a same-hold interleaved A/B, ABBA (Giant x10: AB and BA
in two holds). Each run measures both lanes in both orders.
- "x vs same-build cpu-only" is the 5x verdict: the gpu-cpu lane against the
  CPU fallback that ships with it.
- Medians are the median over runs and rounds. p95 and p99 are the median of
  the per-run values.
- With 500 samples per run (Small x1, Medium x1, Small x10) the p99 is a real
  p99. With 2-60 samples (Medium x10, Huge, Giant) **the p99 column is the
  per-run maximum**: a Giant x10 call takes 0.3-1.8 s, so 500 samples do not
  fit in a 3-minute hold.
- One-hit is the first timed call of the first run.

Holds and host CPU load. The 30-s gate (under 20%) never cleared: other
agents kept the host busy. Each hold ran after the capped wait, at the load
shown.
- final1b (Small x1, Medium x1, Small x10): 16:16:17-16:17:50Z, gate 71%, 97% at lock;
- final2b (Medium x10, Giant x1): 16:25:47-16:27:22Z, gate 61%, 63% at lock;
- final3 (Huge x1, Huge x10): 16:34:22-16:36:01Z, gate 63%, 62% at lock;
- final4 (Giant x10, AB): 16:43:49-16:45:30Z, gate 72%, 45% at lock;
- final5 (Giant x10, BA): 16:50:20-16:52:09Z, gate 39%, 5% at lock.

Competitor: N/A. No competitor has an exact embedding certificate for an
offset surface. gpu-only: N/A. The result is the CPU-materialized mesh and an
exact report.

| Case | Build | Lane | Runs x rounds | One-hit ms | Median ms | p95 ms | p99 ms (max) | x vs same-build cpu-only (med / p95 / p99) | x vs base cpu-only (median) | after/before (median) |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| Small x1 (ExactlyEmbedded, 500/round) | before | cpu-only | 4 | 0.47 | 0.42 | 0.47 | 0.51 |  |  |  |
| Small x1 | before | gpu-cpu | 4 | 1.19 | 0.30 | 0.36 | 0.39 | 1.4x / 1.3x / 1.3x | 1.4x |  |
| Small x1 | **after** | cpu-only | 4 | 0.47 | 0.42 | 0.48 | 0.52 |  |  | 1.01 |
| Small x1 | **after** | gpu-cpu | 4 | 1.44 | 0.23 | 0.27 | 0.33 | 1.9x / 1.8x / 1.6x | 1.8x | 0.75 |
| Small x1 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |
| Medium x1 (ExactlyEmbedded, 500/round) | before | cpu-only | 4 | 4.43 | 4.15 | 5.01 | 5.83 |  |  |  |
| Medium x1 | before | gpu-cpu | 4 | 2.44 | 1.21 | 1.34 | 1.57 | 3.4x / 3.7x / 3.7x | 3.4x |  |
| Medium x1 | **after** | cpu-only | 4 | 4.89 | 4.10 | 4.72 | 5.15 |  |  | 0.99 |
| Medium x1 | **after** | gpu-cpu | 4 | 2.59 | 1.21 | 1.37 | 1.50 | 3.4x / 3.4x / 3.4x | 3.4x | 0.99 |
| Medium x1 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |
| Huge x1 (ExactlyEmbedded, 40/round) | before | cpu-only | 4 | 35.51 | 35.97 | 39.13 | 39.71 |  |  |  |
| Huge x1 | before | gpu-cpu | 4 | 11.07 | 10.11 | 11.58 | 13.56 | 3.6x / 3.4x / 2.9x | 3.6x |  |
| Huge x1 | **after** | cpu-only | 4 | 38.36 | 37.57 | 40.04 | 42.21 |  |  | 1.04 |
| Huge x1 | **after** | gpu-cpu | 4 | 9.72 | 7.83 | 9.13 | 10.31 | 4.8x / 4.4x / 4.1x | 4.6x | 0.77 |
| Huge x1 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |
| Giant x1 (NotEmbedded, 6/round) | before | cpu-only | 4 | 193.93 | 190.15 | 203.29 | 203.29 |  |  |  |
| Giant x1 | before | gpu-cpu | 4 | 103.77 | 49.40 | 56.22 | 56.22 | 3.8x / 3.6x / 3.6x | 3.8x |  |
| Giant x1 | **after** | cpu-only | 4 | 169.32 | 175.97 | 196.87 | 196.87 |  |  | 0.93 |
| Giant x1 | **after** | gpu-cpu | 4 | 86.52 | 30.39 | 33.08 | 33.08 | 5.8x / 6.0x / 6.0x | 6.3x | 0.62 |
| Giant x1 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |
| Small x10 (ExactlyEmbedded, 500/round) | before | cpu-only | 4 | 5.32 | 4.37 | 5.17 | 5.82 |  |  |  |
| Small x10 | before | gpu-cpu | 4 | 6.73 | 2.98 | 3.57 | 4.84 | 1.5x / 1.4x / 1.2x | 1.5x |  |
| Small x10 | **after** | cpu-only | 4 | 5.31 | 4.38 | 5.31 | 5.80 |  |  | 1.00 |
| Small x10 | **after** | gpu-cpu | 4 | 7.39 | 2.99 | 3.58 | 4.84 | 1.5x / 1.5x / 1.2x | 1.5x | 1.00 |
| Small x10 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |
| Medium x10 (ExactlyEmbedded, 60/round) | before | cpu-only | 4 | 45.33 | 40.15 | 43.44 | 47.31 |  |  |  |
| Medium x10 | before | gpu-cpu | 4 | 19.35 | 13.35 | 15.24 | 18.18 | 3.0x / 2.9x / 2.6x | 3.0x |  |
| Medium x10 | **after** | cpu-only | 4 | 44.38 | 41.03 | 46.94 | 60.72 |  |  | 1.02 |
| Medium x10 | **after** | gpu-cpu | 4 | 15.35 | 13.23 | 18.82 | 25.88 | 3.1x / 2.5x / 2.3x | 3.0x | 0.99 |
| Medium x10 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |
| Huge x10 (ExactlyEmbedded, 5/round) | before | cpu-only | 4 | 403.13 | 372.04 | 391.75 | 391.75 |  |  |  |
| Huge x10 | before | gpu-cpu | 4 | 209.19 | 109.91 | 122.43 | 122.43 | 3.4x / 3.2x / 3.2x | 3.4x |  |
| Huge x10 | **after** | cpu-only | 4 | 437.64 | 376.86 | 393.57 | 393.57 |  |  | 1.01 |
| Huge x10 | **after** | gpu-cpu | 4 | 135.06 | 79.45 | 81.45 | 81.45 | 4.7x / 4.8x / 4.8x | 4.7x | 0.72 |
| Huge x10 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |
| Giant x10 (NotEmbedded, 2/round, AB + BA) | before | cpu-only | 4 | 1768.25 | 1741.15 | 1785.75 | 1785.75 |  |  |  |
| Giant x10 | before | gpu-cpu | 4 | 695.57 | 348.93 | 387.20 | 387.20 | 5.0x / 4.6x / 4.6x | 5.0x |  |
| Giant x10 | **after** | cpu-only | 4 | 1789.96 | 1620.07 | 1760.69 | 1760.69 |  |  | 0.93 |
| Giant x10 | **after** | gpu-cpu | 4 | 661.47 | 274.57 | 284.46 | 284.46 | 5.9x / 6.2x / 6.2x | 6.3x | 0.79 |
| Giant x10 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |

Medium x10 after has a wider p95 and max (18.8 / 25.9 against 15.2 /
18.2 ms) with the same median. The cpu-only lane of the same runs widened
the same way (p99 60.7 against 47.3 ms). This is host load during that hold,
not the change: below 2^15 vertices the after build runs the wave-10 order.

How the steps added up. These are earlier same-hold A/B holds of the
intermediate builds, gpu-cpu medians in ms, at 45-90% host load:

| Build | Giant x1 | Huge x1 | Huge x10 |
|---|---:|---:|---:|
| A (base) | 37.4-46.7 | 6.6-8.3 | 112.6 |
| B: upload beside the copies + mapped ring (queue fallback) | 31.5-34.0 | - | - |
| E: B + provenance beside the upload + topology once per source | 32.5-33.9 | 6.0-7.2 | 85.9 |
| G: E + slot-pruned screen kernel | 30.5-31.8 | 6.46-6.53 | 86.0-90.0 |
| H: G + positions streamed into the mapped buffer | 28.8-29.4 | 6.29-6.37 | 76.9-87.7 |

hold3 (`results/2026-11-09-windows-offset/hold3.log`) to
hold8 (`results/2026-11-09-windows-offset/hold8.log`).

### Verdict

- **Kept.** The gpu-cpu lane is faster where the call is large:
  - 0.62x Giant x1 (30.4 against 49.4 ms);
  - 0.79x Giant x10;
  - 0.77x Huge x1;
  - 0.72x Huge x10.

  Small and Medium are equal or faster (0.75-1.00x). Results are
  bit-identical: same mesh, fingerprint, report and errors.
- **5x against the shipped CPU fallback (same build, same hold):**
  - Giant x1: 5.8x median, 6.0x p95/max (wave 10: 4.0x).
  - Giant x10: 5.9x median, 6.2x p95/max (wave 10: 4.9x).
  - Huge x1: 4.8x median, 4.4x p95, 4.1x max (wave 10: 4.7x).
  - Huge x10: 4.7x median, 4.8x p95/max (wave 10: 3.1x).

  **Giant reaches 5x. Huge is at 4.7-4.8x and misses 5x by about 0.4 ms
  (x1) and 4 ms (x10).**
- **What bounds Huge now** (H trace, hold 7, Huge x1, median ms):
  - `surface_mesh`: 3.8 in total, of which positions with the streamed 3 MB
    write take 1.7, and copies with the provenance take 2.0;
  - the screen: 2.6 (1.3 at high clocks);
  - the joined report and embedding step: 3.6.

  At this size the fixed per-call costs (pool handoffs, the remap wait,
  submit and readback latency) are a large share of the call.

### Rejected (this round)

- **C: the upload beside the report instead of beside the copies** (hold 3).
  Giant x1 was 44.1 against 34.0 ms for B. In C the upload competes with
  the report's `finish` for the same cores and starts only after the
  copies. Reverted.
- **16 instead of 4 parallel writer blocks for the staged write** (holds 3
  and 4, `CRATER_OFFSET_STAGE_BLOCKS`):
  - Giant x1 was 42.8 against 44.1 ms (C) and 32.4 against 32.5 ms (E);
  - Huge x1 was 6.24 against 6.01 ms.

  There was no difference: the Gen1 link bounds the write, not the CPU. The
  default stays at 4.
- **I: the triangle, attribute and material copies concurrent with each
  other** (hold 8, against H): Giant x1 31.0 against 29.4 ms (1.06), Huge x1
  5.47 against 6.29 ms (0.87), Huge x10 85.6 against 76.9 ms (1.11). Mixed,
  and worse at both Giant and Huge x10. Reverted
  (`variant-i-concurrent-copies.patch` in the results).
- **The streamed order below 2^15 vertices** (F, holds final1/final2/diag1/
  diag2 against A). Medium x1 was 1.40 against 1.20 ms (final1) and Medium
  x10 was 14.6 against 13.5 ms (final2, slower in each of the 4
  rounds). The trace
  (trace-m10 (`results/2026-11-09-windows-offset/trace-m10`)) showed the
  cause: the provenance tables moved from beside the GPU onto the critical
  path, and the pool handoff costs more than a 15K-vertex mesh can overlap.
  J keeps the wave-10 order below 2^15 vertices (hold 9: Medium x1 1.25
  against 1.32 ms, Medium x10 14.0 against 15.8 ms, Small x10 2.84 against
  3.41 ms) and is the build that was measured above.
- **Not built:** a GPU-side position computation (the offset positions are
  computed on the GPU and read back once). It would move the 16 MB write off
  the link, but the CPU needs the positions anyway for the mesh, the report
  and the exact remainder. The readback costs as much as the upload at Gen1.

### What is left

- Huge x1 and x10 are 0.2-0.3x short of 5x. Candidates, all exact:
  - keep the GPU clocked up between calls, or check whether the P5 drop
    inside a loop is an artifact of the benchmark's duty cycle;
  - split the box kernel's readback so the CPU remainder starts on the first
    half;
  - move the attribute copies out of the call: they are template data, and
    a copy-on-write `Mesh` would need an API change.
- gpu-only stays N/A, and the competitor columns stay N/A (no exact
  contract).
- This hold ran at 5-97% host load (the 20% gate never cleared). A quiet-host
  re-measure of the table above would firm up the Huge ratios.

### Gates (final source)

Logs are in results/2026-11-09-windows-offset/tests.

- `gpu_offset_dx12`: 1 of 1 passes. The shader changed, and the test was run
  from the crate directory.
- `tests/gpu_offset.rs`: 3 of 3 pass, natively and with
  `CRATER_GPU_LIMITS=webgpu-default`.
- `gpu_offset::tests` (lib): 4 of 4 pass, natively and with webgpu-default.
- `offset` lib tests (gpu feature): 25 passed, 3 ignored.
- `cargo test --release -p crater-mesh --lib`: 577 passed, 0 failed, 54
  ignored.
- `cargo check -p crater-wasm --target wasm32-unknown-unknown` and
  `cargo check --release -p crater-mesh --features gpu --target wasm32-unknown-unknown`:
  green, with no new warnings.

Raw JSON, hold logs, trace logs and scripts:
results/2026-11-09-windows-offset.
`main-table.md` is generated by `table11.py`. `final1` and `final2` are the
F build (before the small-mesh order fix), kept as the evidence for that
rejection.

## Wave 12 (2026-11-09, `gpu-w12/offset`): early screen submit, report terms beside the copies

Base: `origin/facenormals-group-tmp` at `6141a9e9` (A, "before": wave 11
J plus the other wave-11 merges). After: the commit that adds this section.
The base had not moved at the last fetch before the final runs.

Wave 11 left Huge at 4.7-4.8x. Its trace showed `surface_mesh` (3.8 ms),
then the screen (2.6 ms) and the joined report step (3.6 ms) one after the
other. This round looked at what serialized those steps.

### What changed

1. **The screen is submitted right behind the refit** (surface offsets with
   an exact policy, 2^15 vertices or more, native). Wave 11 submitted the
   refit beside the table copies, but the screen kernels were only submitted
   when the embedding check started, after `surface_mesh` returned. Now
   `upload_positions` (with `early_screen`) submits both screen kernels and
   the copies into the combined readback buffer right after the refit, and
   requests the readback mapping (`submit_screen`). The kernels run on the
   GPU while the CPU finishes the copies and the provenance.
   `search_screened` reads that pending result on its first pass instead of
   dispatching again. Growth reruns are unchanged.
   - The early screen is only submitted when the upload certified every
     coordinate inside the screen domain. Out-of-domain outputs still take
     the unscreened path.
   - It is skipped at trace level 2, which waits on each kernel.
   - A pending screen that nobody reads is waited for and dropped before the
     next upload or unscreened search, so a later search never sees stale
     pairs. This happens only when an error ends the call between upload and
     search.
   - Measurement aid: `CRATER_OFFSET_EARLY_SCREEN=0` restores the
     wave-11 order.
2. **The report's coordinate terms run beside the copies.** The surface
   report's `topology_after` recomputes the degenerate-triangle count and
   the signed volume from the output coordinates (`coordinate_topology`).
   At Huge that took about 3 ms of the report's `finish`, which ran after
   `surface_mesh`, beside the embedding check. The output triangles are the
   source's, so the terms only need the final positions.
   `coordinate_topology_of(positions, source triangles)` now runs in the
   `beside` closure, next to the upload and the provenance, and
   `surface_report` takes the result.
   - `coordinate_topology_of`, `triangle_is_degenerate_in` and
     `triangle_volume_term_in` are the slice forms of the mesh functions.
     The mesh functions now call them, so both paths run the same code.
   - The terms are still summed serially in source triangle order, so the
     volume is bit-identical.

`apply` (cpu-only), the paths below 2^15 vertices and the wasm build are
unchanged.

### Exactness

- New `gpu_offset::tests::early_screen_equals_the_late_screen`. It runs a
  64x32 sphere offset to 0.01 and -0.6 for three rounds. Each round checks:
  - an early screen read right away;
  - an early screen left unread, then another upload: the result must be
    the second upload's;
  - an early screen left unread, then an unscreened `search_pairs`;
  - a late screen after that.

  Every result must equal a fresh embedding's late screen and pair list
  (box count and sorted uncertain pairs).
- `gpu_surface_offset_streamed_upload_equals_cpu` (`tests/gpu_offset.rs`,
  41K vertices, distances `0.01, -0.3, 1e300, 0.01, -0.6, 0.02`, then a
  foreign topology). It covers both changes on the streamed path, with
  overflow and topology errors between calls. The mesh, fingerprint, report
  (including `topology_after`'s degenerate count and signed volume) and
  errors must equal `apply`.
- In every benchmark run, the last result of each lane must equal the CPU
  report.
- The outcome counters are identical before and after in every final run
  (for example Huge x1 and x10: ExactlyEmbedded; Giant: NotEmbedded,
  19,755,503 candidate tests, 1,153 exact intersections).

### Phase trace (Huge x1, gpu-cpu, after, `CRATER_TRACE_OFFSET=1`)

From hold 3 (94% host load at the lock), 27 warm calls, median (min) ms. The
wave-11 numbers are the wave-11 H trace (hold 7) of the same phases.
hold3/trace-e2.err (`results/2026-11-09-windows-w12-offset/hold3/trace-e2.err`).

| Phase | Wave 11 (H) | Wave 12 |
|---|---:|---:|
| positions (with the streamed write) | 1.7 | 1.63 (1.56) |
| copies (beside: upload + refit + **screen submit**, provenance, **coordinate terms**) | 2.0 | 3.67 (3.28) |
| `surface_mesh` total | 3.6-3.8 | 5.35 (4.95) |
| `search_screened` (beside `ExactTriangles::new`) | 3.0-3.1 | **0.12 (0.08)** |
| exact remainder | 0.55 | 0.46 (0.40) |
| report `finish` (beside the GPU) | 2.9-3.1 | **0.08 (0.06)** |
| report + embedding (the joined step) | 3.8-4.0 | **1.27 (1.12)** |

The screen's readback is back before the CPU asks for it (0.12 ms instead of
3 ms), and the report's `finish` shrinks to 0.08 ms. The copies step grows by
about 1.7 ms because it now also carries the coordinate terms. The net gain
is about 1.5-2 ms per call at Huge x1 (see the A/B tables).

### Is the P5 clock drop a benchmark artifact?

`nvidia-smi` logged the P-state, graphics clock and utilization every 100 ms
during every hold (`clocks.csv` in each hold folder; `clocks.py` maps the
samples to the run windows). Hold 3 compared the benchmark's run (cpu-only
and gpu-cpu lanes in alternation, 40 calls per round) against a steady loop:
the gpu-cpu lane alone, 1,500 back-to-back calls per round, about 10 s per
round.

| Run (Huge x1) | Samples (100 ms) | P5 / P0 / P8 | Graphics clock median | GPU util median | Per-call median ms (rounds) | p99 ms |
|---|---:|---|---:|---:|---|---|
| benchmark, after (2 runs) | 98 + 72 | 82 / 46 / 42 | 750-780 MHz | 0% (the cpu lanes idle it) | 6.59, 6.38; 6.47, 6.53 | max 8.7-9.4 |
| steady loop, after | 238 | 205 / 28 / 5 | 825 MHz | 42% | 6.27, 6.34 | 9.06, 9.38 (real p99, 1,500 samples) |
| steady loop, before | 294 | 244 / 27 / 23 | 690 MHz | 41% | 7.61, 8.02 | 10.75, 10.80 (real p99) |
| steady loop, after, Huge x10 | 228 | 195 / 28 / 5 | 900 MHz | 43% | 70.3, 72.9 | 87.6, 91.3 (100 samples) |

- **It is not a benchmark artifact.** In a steady loop of back-to-back
  calls the RTX 4090 sits at P5 (about 700-900 MHz) for 86% of the samples,
  at about 42% utilization. That is the driver's choice for this duty
  cycle, not an effect of the benchmark's lane alternation. An application
  that calls the offset in a loop gets the same clocks.
- **The benchmark is representative.** The steady loop's per-call median
  (6.27-6.34 ms) matches the benchmark's gpu-cpu median in the same hold
  (6.38-6.59 ms).
- **After this round the clock state no longer matters at Huge.** The
  screen now runs beside `surface_mesh`, and its result is back when the
  CPU asks (0.12 ms in the trace). So the slow P5 kernels are off the
  critical path. In the trace run the GPU reported P0 at 2580 MHz for 23 of
  its 32 samples, and the per-call median was 6.21 ms, the same as at P5.
  The run is short, so it is not certain that the P0 samples cover the timed
  calls.
- Not done: keeping the GPU clocked up artificially (a keep-alive kernel
  from a second context would time-slice with the screen, and changing
  driver power settings is out of scope).

### Before / after, three lanes

`offset-gpu-screen SCALE COPIES SAMPLES WARMUPS`, default limits, Windows 11,
RTX 4090 (Vulkan, PCIe Gen1 x16), Ryzen 9 7950X. A is `6141a9e9` (bin-base),
"after" is this commit's code (bin-e2). Each cell is a same-hold
interleaved A/B:
- ABBA in final1 and final2;
- A, e1, e2, e2, e1, A in hold 2 (Huge; e1 is step 1 alone);
- Giant x10: AB in final3, then BA in final4.

Each run measures both lanes in both orders. How to read the table:
- "x vs same-build cpu-only" is the 5x verdict: gpu-cpu against the CPU
  fallback that ships with it. "x vs base cpu-only" uses the before build's
  CPU lane instead.
- Medians are over runs and rounds. p95 and p99 are the median of the
  per-run values.
- With 500 samples per run (Small x1, Medium x1, Small x10) the p99 is a real
  p99. With 2-60 samples (Medium x10, Huge, Giant) **the p99 column is the
  per-run maximum**: a Huge x10 call takes 70-400 ms, so 500 samples do not
  fit in a 3-minute hold.
- Huge x1 has a real gpu-cpu p99 from the 1,500-sample steady loops of
  hold 3 (see the P5 table): 9.06-9.38 ms after against 10.75-10.80 ms
  before (0.86).
- One-hit is the first timed call of the first run.

Holds and host CPU load. The 30-s gate (under 20%) never cleared because
other agents kept the host busy. Each hold ran after the capped wait, at the
load shown.
- hold 1 (Huge, A vs e1): 18:27:14-18:29:02Z, gate 63%, 48% at the lock;
- hold 2 (Huge, A vs e1 vs e2): 18:49:18-18:51:48Z, gate 51%, 13% at the lock;
- hold 3 (P5 study and trace): 19:04:22-19:06:10Z, gate 60%, 94% at the lock;
- final1 (Small x1, Medium x1, Small x10): 19:10:52-19:12:28Z, gate 65%, 60% at the lock;
- final2 (Medium x10, Giant x1): 19:29:17-19:30:52Z, gate 64%, 28% at the lock;
- final3 (Giant x10, AB): 19:50:04-19:51:57Z, gate 61%, 60% at the lock;
- final4 (Giant x10, BA): 19:58:24-20:00:19Z, gate 64%, 59% at the lock.

Competitor: N/A. No competitor has an exact embedding certificate for an
offset surface. gpu-only: N/A. The result is the CPU-materialized mesh and an
exact report.

| Case | Build | Lane | Runs x rounds | One-hit ms | Median ms | p95 ms | p99 ms (max) | x vs same-build cpu-only (med / p95 / p99) | x vs base cpu-only (median) | after/before (median) |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| Small x1 (ExactlyEmbedded, 500/round, final1) | before | cpu-only | 4 | 0.47 | 0.41 | 0.46 | 0.51 |  |  |  |
| Small x1 (ExactlyEmbedded, 500/round, final1) | before | gpu-cpu | 4 | 1.14 | 0.24 | 0.31 | 0.38 | 1.7x / 1.5x / 1.3x | 1.7x |  |
| Small x1 (ExactlyEmbedded, 500/round, final1) | **after** | cpu-only | 4 | 0.47 | 0.42 | 0.46 | 0.49 |  |  | 1.02 |
| Small x1 (ExactlyEmbedded, 500/round, final1) | **after** | gpu-cpu | 4 | 1.21 | 0.24 | 0.29 | 0.34 | 1.8x / 1.6x / 1.4x | 1.7x | 0.97 |
| Small x1 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |
| Medium x1 (ExactlyEmbedded, 500/round, final1) | before | cpu-only | 4 | 5.18 | 3.88 | 4.48 | 4.78 |  |  |  |
| Medium x1 (ExactlyEmbedded, 500/round, final1) | before | gpu-cpu | 4 | 2.54 | 1.18 | 1.33 | 1.53 | 3.3x / 3.4x / 3.1x | 3.3x |  |
| Medium x1 (ExactlyEmbedded, 500/round, final1) | **after** | cpu-only | 4 | 4.52 | 4.07 | 4.68 | 5.14 |  |  | 1.05 |
| Medium x1 (ExactlyEmbedded, 500/round, final1) | **after** | gpu-cpu | 4 | 4.46 | 1.17 | 1.32 | 1.51 | 3.5x / 3.5x / 3.4x | 3.3x | 0.99 |
| Medium x1 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |
| Huge x1 (ExactlyEmbedded, 40/round, hold2) | before | cpu-only | 4 | 38.52 | 37.53 | 42.19 | 46.20 |  |  |  |
| Huge x1 (ExactlyEmbedded, 40/round, hold2) | before | gpu-cpu | 4 | 10.58 | 8.21 | 9.94 | 11.05 | 4.6x / 4.2x / 4.2x | 4.6x |  |
| Huge x1 (ExactlyEmbedded, 40/round, hold2) | **after** | cpu-only | 4 | 42.08 | 40.02 | 44.47 | 46.82 |  |  | 1.07 |
| Huge x1 (ExactlyEmbedded, 40/round, hold2) | **after** | gpu-cpu | 4 | 11.58 | 6.26 | 8.29 | 9.02 | 6.4x / 5.4x / 5.2x | 6.0x | 0.76 |
| Huge x1 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |
| Giant x1 (NotEmbedded, 6/round, final2) | before | cpu-only | 4 | 172.01 | 177.31 | 199.30 | 199.30 |  |  |  |
| Giant x1 (NotEmbedded, 6/round, final2) | before | gpu-cpu | 4 | 70.01 | 29.51 | 35.47 | 35.47 | 6.0x / 5.6x / 5.6x | 6.0x |  |
| Giant x1 (NotEmbedded, 6/round, final2) | **after** | cpu-only | 4 | 221.49 | 177.53 | 189.37 | 189.37 |  |  | 1.00 |
| Giant x1 (NotEmbedded, 6/round, final2) | **after** | gpu-cpu | 4 | 68.33 | 27.85 | 29.71 | 29.71 | 6.4x / 6.4x / 6.4x | 6.4x | 0.94 |
| Giant x1 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |
| Small x10 (ExactlyEmbedded, 500/round, final1) | before | cpu-only | 4 | 5.21 | 4.23 | 4.71 | 5.15 |  |  |  |
| Small x10 (ExactlyEmbedded, 500/round, final1) | before | gpu-cpu | 4 | 4.28 | 2.58 | 3.29 | 4.35 | 1.6x / 1.4x / 1.2x | 1.6x |  |
| Small x10 (ExactlyEmbedded, 500/round, final1) | **after** | cpu-only | 4 | 5.25 | 4.27 | 4.80 | 5.25 |  |  | 1.01 |
| Small x10 (ExactlyEmbedded, 500/round, final1) | **after** | gpu-cpu | 4 | 7.00 | 2.61 | 3.30 | 4.49 | 1.6x / 1.5x / 1.2x | 1.6x | 1.01 |
| Small x10 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |
| Medium x10 (ExactlyEmbedded, 60/round, final2) | before | cpu-only | 4 | 43.80 | 41.42 | 45.87 | 48.45 |  |  |  |
| Medium x10 (ExactlyEmbedded, 60/round, final2) | before | gpu-cpu | 4 | 15.29 | 13.29 | 13.96 | 14.74 | 3.1x / 3.3x / 3.3x | 3.1x |  |
| Medium x10 (ExactlyEmbedded, 60/round, final2) | **after** | cpu-only | 4 | 44.84 | 41.35 | 46.13 | 49.41 |  |  | 1.00 |
| Medium x10 (ExactlyEmbedded, 60/round, final2) | **after** | gpu-cpu | 4 | 16.33 | 13.34 | 14.46 | 14.95 | 3.1x / 3.2x / 3.3x | 3.1x | 1.00 |
| Medium x10 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |
| Huge x10 (ExactlyEmbedded, 4/round, hold2) | before | cpu-only | 4 | 434.65 | 371.50 | 411.03 | 411.03 |  |  |  |
| Huge x10 (ExactlyEmbedded, 4/round, hold2) | before | gpu-cpu | 4 | 138.56 | 77.08 | 82.15 | 82.15 | 4.8x / 5.0x / 5.0x | 4.8x |  |
| Huge x10 (ExactlyEmbedded, 4/round, hold2) | **after** | cpu-only | 4 | 416.21 | 378.71 | 395.39 | 395.39 |  |  | 1.02 |
| Huge x10 (ExactlyEmbedded, 4/round, hold2) | **after** | gpu-cpu | 4 | 144.95 | 67.16 | 73.25 | 73.25 | 5.6x / 5.4x / 5.4x | 5.5x | 0.87 |
| Huge x10 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |
| Giant x10 (NotEmbedded, 2/round, final3) | before | cpu-only | 4 | 2113.69 | 1808.66 | 1901.93 | 1901.93 |  |  |  |
| Giant x10 (NotEmbedded, 2/round, final3) | before | gpu-cpu | 4 | 408.02 | 296.30 | 304.91 | 304.91 | 6.1x / 6.2x / 6.2x | 6.1x |  |
| Giant x10 (NotEmbedded, 2/round, final3) | **after** | cpu-only | 4 | 1956.87 | 1809.94 | 1880.00 | 1880.00 |  |  | 1.00 |
| Giant x10 (NotEmbedded, 2/round, final3) | **after** | gpu-cpu | 4 | 569.99 | 289.10 | 312.82 | 312.82 | 6.3x / 6.0x / 6.0x | 6.3x | 0.98 |
| Giant x10 | | gpu-only | | N/A | N/A | N/A | N/A | N/A | N/A | |

Small and Medium (below 2^15 vertices) run the same code as before. Their
after/before ratios (0.97-1.01) are noise. Medium x1's cpu-only lane was 5%
slower in the after runs of final1. The cpu-only code path differs only by
the slice forms of the coordinate terms, which compute the same thing, and
the same lane in final2 (Medium x10) is equal (1.00). In hold 1, where e1 did
not touch the CPU path at all, the after cpu-only lane was also 8-10% slower,
so this is host load and order, not code.

Step by step (hold 2, gpu-cpu median ms, same hold):

| Build | Huge x1 | Huge x10 |
|---|---:|---:|
| A (base, `6141a9e9`) | 8.21 | 77.08 |
| e1: screen submitted behind the refit | 6.77 | 68.94 |
| e2: e1 + coordinate terms beside the copies (this commit) | 6.26 | 67.16 |

Hold 1 (A against e1 alone, 48% load): Huge x1 8.25 against 6.78 ms (0.82),
Huge x10 80.6 against 75.9 ms (0.94).

### Verdict

- **Kept: both steps.** The gpu-cpu lane is faster where the streamed path
  runs:
  - Huge x1: 0.76x (8.21 to 6.26 ms);
  - Huge x10: 0.87x;
  - Giant x1: 0.94x;
  - Giant x10: 0.98x (296.3 to 289.1 ms), within the run-to-run spread
    (272-319 ms per round).

  Small and Medium are unchanged. Results are bit-identical: same mesh,
  fingerprint, report and errors.
- **5x against the shipped CPU fallback (same build, same hold):**
  - **Huge x1: 6.4x median, 5.4x p95, 5.2x max** (wave 11: 4.8x); 6.0x
    against the base build's CPU lane.
  - **Huge x10: 5.6x median, 5.4x p95/max** (wave 11: 4.7x); 5.5x against
    the base CPU lane.
  - Giant x1: 6.4x median, 6.4x p95/max (wave 11: 5.8x).
  - Giant x10: 6.3x median, 6.0x p95/max (wave 11: 5.9x).

  **Every Huge and Giant cell now clears 5x at median, p95 and max.** Small
  (1.6-1.8x) and Medium (3.1-3.5x) stay below 5x. At these sizes the call is
  latency-bound: a 0.24-ms call cannot hide a GPU round trip, and below
  2^15 vertices the wave-11 measurements showed that handing work to the
  pool costs more than it overlaps.

### Not done, or rejected (this round)

- **Splitting the box kernel's readback** so the CPU remainder starts on the
  first half: not built. After step 1, the screen's readback at Huge is back
  before the CPU asks for it (`search_screened` 0.12 ms). A split readback
  cannot gain there. Giant was not traced this round.
- **Cutting the ring remap wait and the pool handoffs**: not changed. The
  remap is requested right after the refit, and the next call's screen
  readback polls the device, so the remap callback has normally fired
  before the next call starts. The trace shows the whole upload step (stage,
  copy, refit submit, screen submit) at 0.3-0.5 ms, beside the 3.7-ms copies.
  The wait inside `begin_staged_upload` was not traced separately, so this
  is an argument, not a measurement. The remaining fixed cost at Huge is the
  copies step: the triangle, attribute and provenance tables are fresh
  allocations per call, and they compete with the coordinate terms. The
  concurrent-copies variant was rejected in wave 11 and was not revived.
- **Keeping the GPU clocked up** (a keep-alive kernel, or driver power
  settings): not done. See the P5 study: the clock no longer bounds Huge.

### What is left

- The copies step (3.3-3.7 ms at Huge x1) is now the largest phase. Moving
  the attribute and triangle copies out of the call needs a copy-on-write
  `Mesh`, which is an API change.
- gpu-only stays N/A, and the competitor columns stay N/A (no exact
  contract).
- These holds ran at 13-94% host load at the lock (the 20% gate never
  cleared). A quiet-host re-measure would firm up the ratios.

### Gates (final source)

Logs are in results/2026-11-09-windows-w12-offset/tests.

- `gpu_offset_dx12`: 1 of 1 passes. No shader changed; it was run anyway,
  from the crate directory.
- `tests/gpu_offset.rs`: 3 of 3 pass, natively and with
  `CRATER_GPU_LIMITS=webgpu-default`.
- `gpu_offset::tests` (lib): 5 of 5 pass (including the new
  `early_screen_equals_the_late_screen`), natively and with webgpu-default.
- `offset` lib tests (gpu feature): 26 passed, 3 ignored. `topology` lib
  tests: 35 passed, 1 ignored.
- `cargo test --release -p crater-mesh --lib`: 578 passed, 0 failed, 54
  ignored.
- `cargo check -p crater-wasm --target wasm32-unknown-unknown` and
  `cargo check --release -p crater-mesh --features gpu --target wasm32-unknown-unknown`:
  green, with no new warnings. The early screen is native-only, and its
  index arithmetic reuses the existing u64 window sizes.

Raw JSON, hold logs, `nvidia-smi` clock logs, traces and scripts are in
results/2026-11-09-windows-w12-offset.
`main-table.md` is generated by `scripts/table12.py`, and
`scripts/clocks.py` maps the clock samples to the runs.

## Legacy box screen (`DiagnosePotential` / `RejectPotential`)

The rest of this page describes the conservative box screen, which is still
available. In Wasm it is `diagnose-boxes` / `reject-boxes`.

## The CPU check

A single-threaded x-sweep over f64 triangle boxes visits every x-active
pair (13.8M on Medium). It counts index-adjacent pairs and keeps
non-adjacent box overlaps. It stops at the first rejected pair, or when the
100M test budget or the retained-pair budget is exceeded.

## GPU and replay

- **GPU pair search.** The output positions are uploaded and refit the BVH
  of the output topology, prepared once by `prepare_offset_embedding`. One
  thread per triangle then walks the BVH and emits every non-adjacent pair
  whose exact f32 boxes overlap inclusively, each pair once. Bounds are
  exact min/max of f32 coordinates, so every comparison equals the CPU's f64
  one.
- **CPU replay.** `EmbeddingSweep` reproduces the sweep from sorted
  x-intervals:
  - sweep order (min.x under `total_cmp`, then triangle), and each
    position's active-set size from a sorted max.x array, which gives the
    exact `candidate_pair_tests`;
  - the index-adjacent count from topology alone: every pair sharing an
    index overlaps in x, and the count is computed once at preparation;
  - the first failure: the test number of the first rejected pair, or of
    the retained-pair limit's critical pair, against the test budget.
- **Over-budget runs.** When the test budget will be exceeded, the GPU only
  searches triangles starting at or before the failing test's sweep
  position. That superset is harmless to the replay. It took Giant from 227
  to 182 ms.

`gpu_offset_embedding_equals_cpu` requires the report (`assert_eq!`) and
vertices, or the `Debug` error, to equal the CPU's. It runs natively and at
WebGPU default limits, on a deformed sphere at distances 0.01 and −0.3 and
on a thickened open sheet. Cases:
- `DiagnosePotential`, `RejectPotential` and `Unchecked`;
- test budgets of 5k, 200k, 400k and 1.2M;
- retained-pair budgets of 20, 2000 and 30000;
- `RejectPotential` with a 3-test budget.

## Lanes

- **gpu-cpu:** `apply_gpu` (the only GPU lane).
- **cpu-only:** `apply`.
- **gpu-only: N/A.** The operation's result is the CPU-materialized offset
  mesh and the report from the CPU replay; the GPU part (pair search) has no
  meaningful resident output on its own.

The replay (`EmbeddingSweep`) sorts two u32 total-order key arrays (minima
and maxima), computes the active-set sizes by a per-block merge, and builds
the triangle order only when a critical pair needs it (`RejectPotential` or
the retained-pair limit): 16.5 ms on Giant instead of 24.1 ms.

## Matrix (`offset-gpu-screen SCALE COPIES SAMPLES [WARMUPS]`, 2026-11-07, box screen)

`OFFSET_SCREEN_POLICY=potential` selects the box screen (the default is now
`exact`). A surface offset of 0.01 of a deformed sphere, for
COPIES independent prepared offsets. Both lanes include the CPU offset
materialization. With default limits, Huge and Giant exceed the 100M test
budget, and both lanes return the same `ResourceLimit` error.

Method: warmup at least 10 calls and 500 ms (fewer for slow cells), both
lane orders, worst GPU round against best CPU round; the last call of each
lane must equal the CPU result. Windows 11, RTX 4090 (Vulkan), Ryzen 9
7950X, host loaded by other benchmark agents. Raw JSON:
results/2026-11-07-windows-collision/offset
(October: results/2026-10-10-windows-offset-gpu-screen).

| Case | Triangles | Outcome | Lane | One-hit ms | med / p95 / p99 ms | vs CPU (med, p95, p99) |
|---|---:|---|---|---:|---|---|
| Small ×1 | 960 | 73,412 tests, 468 pairs | cpu-only | 0.58 | 0.42 / 0.44 / 0.47 | — |
|  |  |  | gpu-only | N/A | N/A | N/A |
|  |  |  | gpu-cpu | 1.98 | 0.48 / 0.65 / 0.78 | 0.9×, 0.7×, 0.6× |
| Medium ×1 | 30400 | 13,793,872 tests, 24,551 pairs | cpu-only | 56.50 | 56.89 / 59.61 / 67.12 | — |
|  |  |  | gpu-only | N/A | N/A | N/A |
|  |  |  | gpu-cpu | 4.91 | 3.56 / 5.43 / 6.54 | 16.0×, 11.0×, 10.3× |
| Huge ×1 | 523264 | test-limit error | cpu-only | 476.84 | 424.08 / 484.73 / 505.18 | — |
|  |  |  | gpu-only | N/A | N/A | N/A |
|  |  |  | gpu-cpu | 27.63 | 22.45 / 28.71 / 28.74 | 18.9×, 16.9×, 17.6× |
| Giant ×1 | 2651904 | test-limit error | cpu-only | 593.89 | 594.24 / 643.82 / 643.82 | — |
|  |  |  | gpu-only | N/A | N/A | N/A |
|  |  |  | gpu-cpu | 111.49 | 91.65 / 99.37 / 99.37 | 6.5×, 6.5×, 6.5× |
| Small ×10 | 960 | 73,412 tests, 468 pairs | cpu-only | 4.48 | 4.23 / 4.45 / 4.71 | — |
|  |  |  | gpu-only | N/A | N/A | N/A |
|  |  |  | gpu-cpu | 6.38 | 5.37 / 6.51 / 7.36 | 0.8×, 0.7×, 0.6× |
| Medium ×10 | 30400 | 13,793,872 tests, 24,551 pairs | cpu-only | 565.81 | 574.32 / 614.37 / 614.37 | — |
|  |  |  | gpu-only | N/A | N/A | N/A |
|  |  |  | gpu-cpu | 38.30 | 35.78 / 40.12 / 40.12 | 16.0×, 15.3×, 15.3× |
| Huge ×10 | 523264 | test-limit error | cpu-only | 4926.17 | 4359.84 / 4613.55 / 4613.55 | — |
|  |  |  | gpu-only | N/A | N/A | N/A |
|  |  |  | gpu-cpu | 278.74 | 246.76 / 258.03 / 258.03 | 17.7×, 17.9×, 17.9× |
| Giant ×10 | 2651904 | test-limit error | cpu-only | 6128.69 | 5985.98 / 7516.13 / 7516.13 | — |
|  |  |  | gpu-only | N/A | N/A | N/A |
|  |  |  | gpu-cpu | 1091.56 | 920.93 / 1001.76 / 1001.76 | 6.5×, 7.5×, 7.5× |

Results by size:
- **Medium:** 10–16× (×1 p95/p99 10–11×, ×10 15–16×).
- **Huge:** the same error 17–19× sooner (October: 9.9×).
- **Giant:** 6.5–7.5× (October: 2.8×), still bound by the CPU
  materialization of the offset mesh.
- **Small:** 0.6–0.9×; 960 triangles are below a GPU round trip.

This is a development screen, not certified competitor evidence. The
inventory lists no competitor offset with the same embedding contract.

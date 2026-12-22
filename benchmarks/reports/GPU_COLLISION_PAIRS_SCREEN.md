# GPU colliding triangle pairs vs CPU and Trueform (2026-11-07)

`GpuMeshDevice::prepare_collision(a, b)` (module `gpu_collision`,
`gpu_collision.wgsl`) prepares a hybrid
`MeshColliderInstance::colliding_pairs`. The result is the complete sorted
set of colliding source-triangle pairs, without witnesses.
- **GPU broad phase.** One thread per triangle of A transforms it into B's
  local frame. It walks B's GPU query BVH with the triangle's bounds,
  expanded by a margin. A B triangle is a candidate unless one of 11
  separating axes separates the pair by more than the margin: both normals
  and the nine edge×edge cross products.
- **Margin.** The larger of the requested tolerances (in B's local units)
  and 1e-5 of the pair's doubled extent. That is far above the f32
  projection error, so every pair the CPU can accept survives.
- **Candidate readback.** Candidates are appended atomically. The count and
  a window of candidates come back in **one** round trip. The window follows
  the last count; only overflow needs a second trip. Capacity regrows and the
  query reruns when the count exceeds it.
- **Exact narrow phase.** The CPU runs its exact f64 raw-contact test on the
  candidates (`exact_pairs_from_candidates`), with the same sort, dedup and
  parallel threshold as the CPU path. The returned pairs are therefore
  **identical** to the CPU's, not approximately equal.
- **Batching.** `submit` / `GpuCollisionQuery::colliding_pairs` keep several
  prepared pairs in flight at once.
- **Limits.** Self filters other than `Disabled` are refused; self
  collision stays on the CPU.

Test `gpu_collision_pairs_equal_cpu` requires `assert_eq!` against
`colliding_pairs`. It runs every coplanar policy, with no tolerance at
identity and with 1e-3 under a scaled and rotated instance. The cases are:
- overlapping spheres;
- face-touching cubes (coplanar contacts);
- separated spheres;
- coincident spheres, which exceed the initial capacity and readback window,
  exercising regrowth and the overflow readback.

## Matrix (`collision-gpu-screen SCALE COPIES SAMPLES [WARMUPS]`, 2026-11-07)

A deformed sphere against a second, anisotropically scaled deformed sphere.
The second is placed by a rotated and translated instance, giving deep
overlap with thousands of colliding pairs.

Lanes (the three-lane rule):
- **cpu-only:** `colliding_pairs`, which is the BVH broad phase plus the
  exact narrow phase, per pair.
- **gpu-cpu:** every pair is submitted, then each is finished (GPU
  candidates, one readback, the exact f64 narrow phase on the CPU); the
  pair list is in host memory inside the clock. This is the API's result.
- **gpu-only: N/A.** The result is defined by the exact f64 narrow phase,
  which runs on the CPU; the GPU's output is only a superset of candidates
  (2–15% more than the pairs), not the result. A resident candidate buffer
  would not be a usable answer, so no GPU-only lane is reported.
- **Trueform 0.7.0** `tf::gather_ids(tf::intersects_f)` on the same fixture
  and instance transform (`benchmarks/adapters/trueform-nonboolean`, the
  exported transform), 16 TBB threads, prepared trees outside the clock.
  It returns slightly more pairs (its touching/coplanar rule differs:
  204 vs 203 on Small, 11,478 vs 11,454 on Giant), so it is a speed
  reference, not an equal-contract one.

Method:
- Warmup is at least 20 calls and 500 ms (3 calls on Huge ×10 and Giant
  ×1, 1 on Giant ×10). Both lane orders; each cell compares the worst GPU
  round against the best CPU round. The last call of each lane must equal
  the CPU pairs exactly.
- Samples: Small 200/100, Medium 100/40, Huge 40/15, Giant 15/5.
- Windows 11, RTX 4090 (Vulkan, PCIe Gen1 x16), Ryzen 9 7950X with 16
  rayon threads, other agents compiling (loaded host: CPU and Trueform
  numbers are noisier than in the 2026-10-10 run).
- Script: `final_collision.sh` (owner-file lock protocol). Raw JSON:
  results/2026-11-07-windows-collision/collision-pairs.

| Case | Triangles | Pairs / GPU candidates | One-hit ms: cpu-only / gpu-cpu / Trueform | cpu-only med / p95 / p99 ms | gpu-cpu med / p95 / p99 ms | Trueform med / p95 / p99 ms | gpu-cpu vs cpu-only (med, p95, p99) | gpu-cpu vs Trueform (med, p95, p99) |
|---|---:|---|---|---|---|---|---|---|
| Small ×1 | 960 | 203 / 204 | 1.23 / 0.77 / 1.55 | 1.029 / 1.168 / 1.208 | 0.274 / 0.308 / 0.386 | 0.148 / 0.697 / 1.251 | 3.8×, 3.8×, 3.1× | 0.5×, 2.3×, 3.2× |
| Small ×10 | 960 | 203 / 204 | 10.96 / 3.47 / 2.72 | 10.344 / 11.507 / 11.635 | 1.982 / 2.241 / 2.618 | 1.076 / 1.869 / 2.341 | 5.2×, 5.1×, 4.4× | 0.5×, 0.8×, 0.9× |
| Medium ×1 | 30400 | 1174 / 1197 | 18.40 / 1.15 / 0.54 | 18.817 / 20.585 / 21.172 | 0.525 / 0.659 / 0.819 | 0.462 / 0.540 / 0.679 | 35.8×, 31.2×, 25.9× | 0.9×, 0.8×, 0.8× |
| Medium ×10 | 30400 | 1174 / 1197 | 211.88 / 7.34 / 6.65 | 190.167 / 219.749 / 253.305 | 4.776 / 12.252 / 25.930 | 6.765 / 13.808 / 19.823 | 39.8×, 17.9×, 9.8× | 1.4×, 1.1×, 0.8× |
| Huge ×1 | 523264 | 5080 / 5371 | 129.60 / 1.77 / 2.14 | 136.861 / 149.536 / 159.731 | 1.035 / 7.292 / 12.891 | 2.414 / 3.798 / 9.525 | 132.2×, 20.5×, 12.4× | 2.3×, 0.5×, 0.7× |
| Huge ×10 | 523264 | 5080 / 5371 | 1508.34 / 11.33 / 40.03 | 1388.832 / 1465.363 / 1465.363 | 8.639 / 15.235 / 15.235 | 30.393 / 39.174 / 39.174 | 160.8×, 96.2×, 96.2× | 3.5×, 2.6×, 2.6× |
| Giant ×1 | 2651904 | 11454 / 13136 | 387.86 / 2.69 / 3.58 | 386.047 / 399.718 / 399.718 | 2.176 / 2.535 / 2.535 | 3.368 / 3.772 / 3.772 | 177.4×, 157.7×, 157.7× | 1.5×, 1.5×, 1.5× |
| Giant ×10 | 2651904 | 11454 / 13136 | 7859.63 / 181.18 / 91.14 | 5055.552 / 5446.797 / 5446.797 | 46.023 / 63.635 / 63.635 | 106.138 / 170.192 / 170.192 | 109.8×, 85.6×, 85.6× | 2.3×, 2.7×, 2.7× |

**Against the CPU fallback (gpu-cpu, the host-facing lane), every cell from
Small ×10 up meets 5× at the median** (Medium to Giant 10–177×); Small ×1
is 3.1–3.8× and Small ×10 p99 4.4×, bound by launch and the `mapAsync`
round trip (about 0.2 ms) against a 1 ms CPU call. The Medium/Huge p95–p99
tails (Medium ×10 p99 9.8×, Huge ×1 p99 12×) are loaded-host stalls of
single calls.

**Against Trueform** the GPU wins from Huge up at the median (1.5–3.5×),
but not on Small and Medium (0.5–1.4×): Trueform's 16-thread CPU query
answers a 960- or 30k-triangle pair in 0.15–0.5 ms, which is the GPU lane's
fixed round trip plus the exact f64 narrow phase on ~1.2k candidates. The
earlier 2026-10-10 numbers (quiet host) are in the git history of this
file.

Two changes were kept during the screen:
- **One readback.** It replaced a count readback followed by a pair
  readback. Small ×1 went from 0.26 to 0.20 ms, a gain of 30%.
- **Submit-all-then-finish batching.** It replaced per-pair waits:
  - Small ×10: 2.06 → 1.48 ms;
  - Huge ×10: 10.0–15.0 → 8.2 ms;
  - Giant ×10: about 17.4 → 14.8 ms.

The CPU's dual-BVH broad phase is single threaded, which is why the ratio
grows with mesh size.

This is a development screen, not certified competitor evidence. The
certified moving-cube pair case (`2026-09-23-windows-collision-pairs`) has
only 12 faces, which is below where the GPU pays off.

## 2026-11-08: certified narrow phase on the GPU (branch `gpu-w9/collision`)

**Phase trace first** (`SCREEN_LANES=cand,gpu`). The `cand` lane is the GPU
candidates plus their readback only, without the exact narrow phase.
Base a84dcc24, gpu-cpu lane, x1, median of two rounds:

| Case | cand (GPU walk + readback) ms | full gpu-cpu call ms | host narrow phase (difference) |
|---|---:|---:|---:|
| Huge ×1 | 0.30–0.34 | 0.82–0.85 | ≈ 0.52 ms (63%) |
| Giant ×1 | 0.63–0.66 | 1.77 | ≈ 1.13 ms (64%) |

The exact f64 narrow phase on the CPU (13,136 candidates at Giant) was
the larger part, not the broad phase, so the plan's step 2 went ahead.
Raw: `results/2026-11-08-windows-w9-collision/trace-*.json`.

**What changed.**
- **GPU.** The candidate kernel also runs a one-sided certificate
  (`certify_contact` in `gpu_collision.wgsl`) on every pair it emits. It
  sets bit 31 of the A index when the pair is a certified contact.
- **Host.** `exact_pairs_from_certified_keys` sorts and dedups all
  candidates as before. It runs the CPU's exact `raw_triangle_contact`
  only on the undecided pairs, so the pair list and its order are
  unchanged.
- **Unchanged.** The broad phase, the margin SAT and the readback format
  (8 bytes per candidate).

**Why a certified pair is one the CPU accepts.**
- **Certified signs.** Every orientation `(q-p)·((r-p)×(s-p))` that the
  certificate uses has an adaptive bound, and the sign counts only when
  |value| > bound. The bound covers two errors:
  - **Difference vectors.** Each one's error is the two points' errors
    plus the subtraction's rounding (u·extent). The bound adds the
    permanent with that error included, minus the plain permanent, ×1.01.
  - **f32 evaluation of the determinant.** At most 5u of the permanent,
    in any order and with or without contraction. The bound adds 24u of
    the widened permanent.
  A floor of 1e-30 covers D3D12 subnormal flushing.
- **Point errors.** B's points are exact (B's local f32 vertices). A's
  vertices carry the transform error δ: 8u of the row's absolute terms,
  plus 2^-40 of the largest matrix entry times (|p|₁ + 1) for the f64
  inverse that built the matrix.
  **Superseded (wave 10, below):** the 2^-40 term was not a valid bound
  under a large world translation, and the exactness review blocked it.
- **NaN or Inf.** Either one fails every comparison, so the pair stays
  undecided.
- **Conditions.** Both triangles' vertices strictly straddle the other's
  plane. One edge of either triangle strictly crosses the other's open
  interior (three edge orientations of one certified sign).
- **Invariance.** These conditions hold under the affine map between the
  GPU's frame (A mapped into B) and the CPU's frame (B mapped into A),
  and under orientation flips.
- **The CPU's first, feature-tolerance pass then accepts the pair:**
  - `robust_triangle_normal_f64` is Some: |n| ≥ bound/extent, far above
    64·eps·edge².
  - `same_strict_side` fails for both triangles: the plane distances are
    at least bound/|n|, far above the feature tolerance (64·eps·edge).
  - The non-parallel branch is taken: a triangle that straddles a plane
    by that much has sin θ far above 64·eps.
  - The crossing edge's ends lie strictly on opposite sides.
  - The exact crossing point is at least bound/(3·extent²) ≥ 12·u·extent
    from every edge line of the other triangle.
  - The CPU's f64 crossing point is within about 1e-10·extent of the
    exact one. So `point_in_triangle` accepts it, a point is appended,
    and `raw_from_points` returns Some.
- **Coplanar policies.** They are never involved, because the parallel
  branch is excluded.
- **Undecided pairs.** The CPU decides these exactly as before:
  touching, grazing, coplanar and near-edge pairs, and the margin-SAT
  false positives.

**Census** (pairs / candidates / GPU-certified). The CPU test runs on the
candidates minus the certified pairs.

| Case | Pairs | Candidates | GPU-certified |
|---|---:|---:|---:|
| Small | 203 | 204 | 203 |
| Medium | 1,174 | 1,197 | 1,174 |
| Huge | 5,080 | 5,371 | 5,071 |
| Giant | 11,454 | 13,136 | 11,375 |

A first version used one crude bound for every orientation (6·dd³ terms)
and certified only 8,096 at Giant. The per-orientation permanent bound
certifies 99.3%.

**Exactness evidence.**
- **Screen runs.** The last call of every screen run equals the CPU pair
  list (an `assert`). No A/B run failed it.
- **`gpu_collision_pairs_equal_cpu`** (unchanged) passes `assert_eq`. It
  runs every coplanar policy, the face-touching cubes and the coincident
  spheres (overflow and regrowth).
- **New `gpu_collision_certificate_keeps_cpu_pairs`.** It also requires
  `assert_eq` against the CPU, and checks that the certificate fires. It
  covers:
  - meshes 1000 units from the origin, where the f32 transform error
    dominates;
  - grazing spheres and rotated cubes;
  - instance scales of 1e-3, 1 and 1e3;
  - identity-relative and rotated instance pairs.
- **Limits and backends.** The tests run natively and with
  `CRATER_GPU_LIMITS=webgpu-default`. The new `gpu_collision_dx12`
  test compiles the kernel through FXC. It also runs the certified path
  on a real D3D12 device (subnormal flushing, `mad`), with `assert_eq`
  against the CPU for spheres, the far-from-origin case and grazing
  spheres, at identity and under a scaled, rotated instance.
- **Buffers.** No buffer changed size, so the WebGPU-limit fallbacks are
  as before.
- **Fallback.** Certification is disabled (plain path) if A has 2^31 or
  more triangles.

**Before/after: same-lock-hold, interleaved A/B, base a84dcc24 vs
c4e0e5ef.**
- **Lane.** gpu-cpu (`SCREEN_LANES=gpu`): the pair list is in host
  memory inside the clock.
- **Rounds.** Each binary ran two rounds, and the table shows the worse
  one.
- **Samples per round.**
  - 500 for every x1 cell, Small ×10 and Medium ×10.
  - 200 for Huge ×10.
  - 40 for Giant ×10, so its p99 is effectively the maximum.
- **Holds.**
  - Hold 3 (Small ×10 and Medium ×10 again, used in the table):
    20:08–20:09Z, CPU load 65%.
  - Hold 1 (Huge and Giant): 19:54–19:55Z, CPU load 71% at the gate.
  - Hold 2 (Small and Medium): 19:57–19:58Z, CPU load 65%. This branch's
    own gate builds were compiling at the time.
- **Reference columns.** The cpu-only and Trueform numbers are the
  2026-11-07 Matrix above: same fixtures, not re-measured in these holds.
- **gpu-only.** Still N/A, as above.
- **"One-hit"** is each binary's first timed call.
- **"After vs before"** divides the base's best-round median by the new
  binary's worst-round median, which is conservative.

| Case | Pairs / candidates / certified | One-hit ms: before / after | gpu-cpu before med / p95 / p99 ms | gpu-cpu after med / p95 / p99 ms | after vs before (median) | after vs cpu-only (med, p95, p99) | after vs Trueform (med, p95, p99) |
|---|---|---|---|---|---|---|---|
| Small x1 | 203 / 204 / 203 | 0.50 / 0.38 | 0.284 / 0.336 / 0.602 | 0.186 / 0.225 / 0.298 | 1.28x | 5.5x, 5.2x, 4.1x | 0.8x, 3.1x, 4.2x |
| Small x10 | 203 / 204 / 203 | 2.99 / 5.54 | 1.598 / 1.913 / 2.115 | 1.012 / 1.151 / 1.410 | 1.54x | 10.2x, 10.0x, 8.3x | 1.1x, 1.6x, 1.7x |
| Medium x1 | 1174 / 1197 / 1174 | 1.07 / 0.63 | 0.469 / 0.593 / 0.792 | 0.293 / 0.482 / 0.759 | 1.55x | 64.1x, 42.7x, 27.9x | 1.6x, 1.1x, 0.9x |
| Medium x10 | 1174 / 1197 / 1174 | 5.51 / 3.28 | 3.584 / 4.378 / 6.253 | 1.840 / 2.002 / 2.240 | 1.86x | 103.4x, 109.8x, 113.1x | 3.7x, 6.9x, 8.8x |
| Huge x1 | 5080 / 5371 / 5071 | 1.12 / 0.96 | 0.887 / 1.093 / 1.369 | 0.637 / 0.794 / 0.943 | 1.32x | 214.9x, 188.3x, 169.4x | 3.8x, 4.8x, 10.1x |
| Huge x10 | 5080 / 5371 / 5071 | 9.05 / 6.03 | 11.466 / 38.543 / 50.306 | 4.949 / 6.005 / 6.350 | 1.42x | 280.7x, 244.0x, 230.8x | 6.1x, 6.5x, 6.2x |
| Giant x1 | 11454 / 13136 / 11375 | 2.16 / 1.44 | 1.686 / 1.986 / 2.279 | 1.027 / 1.224 / 1.288 | 1.63x | 376.0x, 326.5x, 310.4x | 3.3x, 3.1x, 2.9x |
| Giant x10 | 11454 / 13136 / 11375 | 58.26 / 11.17 | 14.657 / 15.305 / 16.433 | 9.030 / 9.370 / 10.026 | 1.56x | 559.8x, 581.3x, 543.3x | 11.8x, 18.2x, 17.0x |

**Reading.**
- **Medians.** Every median improved, by 1.3–1.8×. Against Trueform:

  | Case | gpu-cpu median after (before, this hold) | vs Trueform after | vs Trueform before (this hold) |
  |---|---:|---:|---:|
  | Giant ×1 | 1.03 ms (1.69) | 3.3× | 2.0× |
  | Huge ×1 | 0.64 ms (0.89) | 3.8× | 2.7× |
  | Giant ×10 | 9.0 ms (14.7) | 11.8× | 7.2× |
  | Huge ×10 | 4.9 ms (7.0, best round) | 6.1× | 4.3× |
  | Medium ×1 | 0.29 ms (0.47) | 1.6× | 1.0× |
  | Small ×1 | 0.19 ms (0.28) | 0.8× | 0.5× |

  Small ×1 is still one round trip: 0.19 ms against Trueform's 0.15 ms.
- **Huge ×10 "before".** The worse base round includes a host stall
  (median 11.5 ms, p95 38.5 ms). The other base round was 7.03 ms, and
  the A/B column uses it.
- **Small ×10 and Medium ×10.** Hold 2 ran while this branch's lib, wasm
  and dx12 gate builds were compiling, and its tails were noisy (Medium
  ×10 p95 8.3 vs 4.4 ms). Both cells were therefore re-run in hold 3
  (20:08Z, CPU load 65%, 500 samples per round), and the table uses hold
  3. The tails now improve too:
  - Medium ×10 p99: 6.25 → 2.24 ms.
  - Small ×10 p99: 2.12 → 1.41 ms.
  The Small ×10 one-hit (5.5 ms) is a single cold first call. Raw:
  `ab2-*` and `ab3-*`.
- **The plan's target is not reached at x1.** 5× vs Trueform at Giant ×1
  needs ≤ 0.67 ms. Of the 1.03 ms left:
  - About 0.63 ms is the GPU walk plus one readback.
  - The rest is the host's sort and dedup of 13k keys, plus the exact
    test on 1,761 undecided pairs. 1,682 of these are margin-SAT false
    positives, which a positive-only certificate cannot decide.
- **x10.** Huge ×10 and Giant ×10 now exceed 5× vs Trueform.

**After merging the wave-8 base (6470fd94; branch head a09c32e4).**
Hold 4 ran at 20:20Z while the lib-test gate was compiling. It is an
interleaved A/B of the a84dcc24 base binary against the merged binary
(gpu-cpu, worse round, 500 samples per round, 40 at Giant ×10):

| Case | Base median ms | Merged median ms | Merged p99 ms |
|---|---:|---:|---:|
| Giant ×1 | 1.88 | 1.10 | 1.45 |
| Huge ×1 | 0.88 | 0.56 | 0.87 |
| Giant ×10 | 16.15 | 10.20 | 14.1 (max-like) |

The gain holds after the merge. The census is unchanged (11,375
certified at Giant), and every last call equals the CPU. Raw: `pm-*`.

**Rejected or not done (with reasons).**
- **Crude uniform bound** (`6·dd³` terms, 2× slack). It was exact, but
  certified only 71% at Giant (8,096 / 11,454), because it charged the
  A-vertex transform error to every vector. The per-orientation
  permanent bound replaced it before any timing.
- **Negative certificate (certified separation).** Not attempted. It
  needs a proof that every acceptance path in `raw_triangle_contact`
  yields a point within O(tolerance) of both triangles: the degenerate,
  coplanar-clip and AnyIntersection paths. That is a longer audit. It is
  the next candidate, because the 1,682 Giant false positives are most of
  the remaining host work.
- **GPU sort of the candidate keys.** Not attempted in this wave.

## 2026-11-08 (wave 10): far-world certificate fix (branch `gpu-w9/collision`)

**The bug (exactness review, BLOCKED).** The certificate assumed that
the GPU matrix `inverse(T_b) * T_a`, built in f64, was accurate to 2^-40
of its largest entry. With a small instance scale and a large world
translation, the two translations cancel inside that product. The
matrix's translation error is then about |t|/scale × 2^-53. For scale
1e-3 and t = 5e6 that is ≈ 8e-7 in B's local units, far above the
assumed bound.

The reviewer's probe:
- Both instances share one similarity transform, so the CPU decides in
  the exact identity frame (`CandidateTransform::Identity`).
- A is a tilted triangle whose lowest vertex sits eps above B's plane.
- Result: 20 of 180 runs were certified by the GPU (gpu 1) and rejected
  by the CPU (cpu 0). The failures were at scale 1e-3 with t = 5e6 or
  1e6 (eps 1e-8 to 9e-7), and at scale 1 with t = 1e9.

The same error also made the broad-phase margin non-conservative in that
regime (8e-7 against a 4e-7 margin), so a pair could have been dropped.

**The fix: bound the matrices actually used, not the world transforms.**
New host function `collision::gpu_collision_frame`:

- **Equal transforms.** The GPU uses the exact identity matrix, as the
  CPU does. Its f32 evaluation `1·x + 0·y + 0·z + 0` is exact, so both
  transform bounds are 0.
- **Otherwise:**
  - Take the CPU's own f64 map `M = a.local_from_world ∘ T_b`, bit for
    bit. Set `G = f32(affine_inverse(M))`.
  - Compute the residual `Z = M·G − I` of these two matrices in f64,
    with a 4u₆₄ (8e-16) rounding bound per entry.
  - The world translation cancels inside M and G, but it does not appear
    in Z, so Z is small and rigorously bounded.
  - Map the CPU's configuration (A's f32 vertices and `fl(M·b)`) by the
    exact Y = M⁻¹. Every orientation sign is preserved (all of them flip
    when det M < 0), so the certificate's conditions are invariant.
  - **A's points:** |G·a − Y·a|∞ ≤ ‖Y_L‖ (‖Z_L‖ |a|∞ + |z_t|∞).
  - **B's points:** |b − Y·fl(M·b)|∞ ≤ ‖Y_L‖ · 8e-16 (‖M_L‖ |b|∞ + |m_t|∞).
  - The norm of Y_L comes from ‖Y_L‖ ≤ ‖G_L‖ / (1 − ‖Z_L‖), a Neumann
    bound. |a|∞ and |b|∞ are the meshes' largest coordinates, computed
    at prepare.
  - If ‖Z_L‖ ≥ 1/2, or any bound is not finite, `submit` returns an
    error. It never guesses. This cannot happen for the validated
    similarity transforms (‖Z_L‖ ≈ 1e-7).
- **Kernel** (`gpu_collision.wgsl`). `Params` gains `a_error` and
  `b_error`, and the uniform grows from 80 to 96 bytes.
  - A's point error is 8u of the row's absolute terms (the f32
    evaluation) plus `a_error`. This replaces the 2^-40 term.
  - B's points now carry `b_error` instead of 0.
  - The broad-phase margin grows by √3 (a_error + b_error), because a
    max-norm perturbation e moves any projection gap by at most
    e·|axis|₁ ≤ √3·e·|axis|₂.
- **Undecided cases.** A pair that a bound does not cover stays
  undecided, and the CPU's exact test decides it as before.

**Exactness evidence.**
- **New `gpu_collision_certificate_far_world_identity`.** This is the
  reviewer's probe, unchanged (180 runs, `assert_eq` with the CPU). It
  failed 20/180 before the fix
  (`C:/BoolComputeTrueformRunners/scratch-w9review/probe.log`) and
  passes now.
- **New `gpu_collision_certificate_far_world_sweep`** (1,188 runs,
  `assert_eq` with the CPU, and every certified count ≤ the CPU's pair
  count). It covers:
  - scale and world translation: (1e-3, 5e6), (1e-3, 1e6), (1, 1e9),
    (1, 1e6), (1e3, 1e7) and (1, 0);
  - three B frames:
    - equal transforms;
    - an offset frame (`T_b = T_a · translate(d)` with B's local mesh
      shifted by −d, so the CPU's f64 map carries the cancellation
      error);
    - a frame turned by 1e-3 rad;
  - 11 heights of A's lowest vertex: −1e-4, −3e-6, −1e-7, −1e-8, 0,
    1e-8, 1e-7, 5e-7, 9e-7, 3e-6 and 1e-4;
  - every axis permutation and side.

  The test also requires that the certificate fires. It does, on the
  crossing (negative) heights.
- **Existing tests still pass:** `gpu_collision_pairs_equal_cpu`,
  `gpu_collision_certificate_keeps_cpu_pairs` and the screen's last-call
  `assert` in every timed run below.
- **Census.** The GPU certified 11,370 of 11,454 Giant pairs (before:
  11,375). Candidates rose from 13,136 to 13,139 because of the slightly
  larger margin. Medium went from 1,174 to 1,173 certified. Small and
  Huge are unchanged.

**Gates** (all on the merged head, base 9bd7a8b0):

| Gate | Result |
|---|---|
| `cargo test --release -p crater-mesh --features gpu --test gpu_collision` (native) | 4 passed |
| same with `CRATER_GPU_LIMITS=webgpu-default` | 4 passed |
| `--test gpu_collision_dx12` (FXC compile, and the certified path on a real D3D12 device with `assert_eq`) | 2 passed |
| `cargo test --release -p crater-mesh --lib` | 573 passed, 0 failed |
| `cargo check -p crater-wasm --target wasm32-unknown-unknown` | ok |

No buffer other than the 96-byte uniform changed size, so the WebGPU-limit
fallbacks are as before.

**Timing.** gpu-cpu lane (`SCREEN_LANES=gpu`; the pair list is in host
memory inside the clock). Each hold is an interleaved run of three
binaries:
- **base:** integration base 9bd7a8b0, no certificate;
- **blocked:** the reviewed a09c32e4, with the unsound bound;
- **fixed:** this fix, 44ceddb2.

Each binary ran two rounds per cell:
- **Samples per round.** 500, except Huge ×10 (200) and Giant ×10 (40).
  At 40 samples, p99 is effectively the max.
- **Holds** (each 25–40 s):
  - hA (Huge and Giant ×1): 22:05Z;
  - hB (×10): 22:11Z;
  - hC (Small and Medium ×1): 22:17Z;
  - hD (×10): 22:21Z;
  - hE (Giant ×1 and Huge ×10 repeated): 22:28Z.

  CPU load at the gate was 51–62%.
- **Discarded hold.** A first hold (h1, 21:46Z) ran at 100% CPU load and
  took 6 minutes (base Giant ×1 median 4.8 ms). It is kept in the raw
  folder but not used.
- **How cells are compared.**
  - **fixed:** its worse round.
  - **"vs base" and "vs blocked":** the other binary's better round
    divided by fixed's worse round, which is conservative.
  - **cpu-only and Trueform:** the 2026-11-07 Matrix above (same
    fixtures, not re-measured).
- **gpu-only:** still N/A, as above.

| Case (hold) | Pairs / candidates / certified | Samples | One-hit ms: base / blocked / fixed | base gpu-cpu med / p95 / p99 ms | fixed gpu-cpu med / p95 / p99 ms | fixed vs base (med) | fixed vs blocked (med) | fixed vs cpu-only (med, p95, p99) | fixed vs Trueform (med, p95, p99) |
|---|---|---:|---|---|---|---:|---:|---|---|
| Small ×1 (hC) | 203 / 204 / 203 | 500 | 0.47 / 0.61 / 0.53 | 0.297 / 0.618 / 6.706 | 0.199 / 0.267 / 0.497 | 1.43× | 0.86× (noise, see hF) | 5.2×, 4.4×, 2.4× | 0.7×, 2.6×, 2.5× |
| Small ×10 (hD) | 203 / 204 / 203 | 500 | 2.57 / 2.62 / 2.21 | 1.779 / 2.599 / 3.837 | 0.997 / 1.169 / 2.753 | 1.72× | 1.00× | 10.4×, 9.8×, 4.2× | 1.1×, 1.6×, 0.9× |
| Medium ×1 (hC) | 1174 / 1197 / 1173 | 500 | 2.13 / 0.63 / 0.55 | 0.659 / 2.832 / 11.262 | 0.296 / 0.466 / 2.313 | 2.09× | 1.00× | 63.6×, 44.1×, 9.2× | 1.6×, 1.2×, 0.3× |
| Medium ×10 (hD) | 1174 / 1197 / 1173 | 500 | 6.28 / 5.69 / 4.85 | 3.502 / 4.500 / 5.630 | 1.904 / 2.108 / 2.962 | 1.82× | 1.00× | 99.9×, 104.3×, 85.5× | 3.6×, 6.6×, 6.7× |
| Huge ×1 (hA) | 5080 / 5371 / 5071 | 500 | 1.15 / 0.93 / 1.08 | 0.765 / 0.894 / 0.965 | 0.544 / 0.672 / 0.727 | 1.40× | 0.96× | 251.7×, 222.7×, 219.6× | 4.4×, 5.7×, 13.1× |
| Huge ×10 (hE) | 5080 / 5371 / 5071 | 200 | 9.08 / 6.50 / 5.95 | 7.500 / 8.502 / 9.662 | 4.885 / 5.840 / 6.051 | 1.43× | 0.96× | 284.3×, 250.9×, 242.2× | 6.2×, 6.7×, 6.5× |
| Giant ×1 (hE) | 11454 / 13139 / 11370 | 500 | 2.08 / 1.44 / 1.42 | 1.803 / 2.138 / 2.290 | 1.040 / 1.203 / 1.275 | 1.56× | 0.99× | 371.2×, 332.3×, 313.5× | 3.2×, 3.1×, 3.0× |
| Giant ×10 (hB) | 11454 / 13139 / 11370 | 40 | 15.97 / 11.04 / 38.54 | 14.815 / 15.987 / 16.362 | 9.003 / 9.576 / 9.775 | 1.53× | 0.99× | 561.5×, 568.8×, 557.2× | 11.8×, 17.8×, 17.4× |

**Reading.**
- **The gain survives the fix.** Every median is 1.4–2.1× faster than
  the base, the same as the blocked version.
- **The fix costs nothing measurable.** Fixed is within 0.96–1.00× of
  the blocked binary (both conservative ratios). The host frame
  computation is about a hundred flops per call. The census changed by
  only a handful of pairs.
- **Small ×1 recheck (hF1/hF2, 22:31Z and 22:33Z).** The 0.86× in hC is
  noise. Two more interleaved holds with swapped order gave these
  medians:
  - blocked: 0.144 / 0.182 and 0.146 / 0.156 ms;
  - fixed: 0.158 / 0.145 and 0.146 / 0.161 ms.
- **Giant ×10 one-hit.** Fixed's 38.5 ms is a single cold first call;
  its second round's first call was 9.3 ms.

**Against Trueform** (same caveat as above: Trueform returns slightly
more pairs):
- **Wins at the median:** Medium ×10 3.6×, Huge ×1 4.4×, Huge ×10 6.2×,
  Giant ×1 3.2× and Giant ×10 11.8×.
- **5× vs Trueform** is reached at Huge ×10 and Giant ×10.
- **Still not won:**
  - Small ×1: 0.7× at the median (one round trip of about 0.15–0.2 ms,
    against Trueform's 0.15 ms);
  - Small ×10: 1.1×;
  - Medium ×1: 1.6× at the median, but 0.3× at p99, where the loaded
    host's stalls of single calls dominate.

**Against the CPU fallback**, every cell is ≥ 5× at the median. The
Small ×1 tail is 4.4× at p95 and 2.4× at p99, and Small ×10 is 4.2× at
p99. These are launch and `mapAsync` round-trip bound (the accepted
small-workload limit).

Raw data: `results/2026-11-08-windows-w9-collision/wave10/`:
- `h{A..F}*`: the JSON and logs for each hold;
- `table.py`: builds the table above;
- the gate logs.

**Rejected or not done.**
- **Keeping the world-transform bound with a larger constant.** Rejected.
  Any fixed relative constant fails for some scale/translation ratio,
  because the cancellation error grows with |t|/scale without limit. The
  residual bound has no such regime.
- **Bounding the f64 4×4 `inverse()` by forward error analysis.**
  Rejected in favour of the residual. glam's general cofactor inverse
  has no simple forward bound, and the residual covers any G, including
  the f32 rounding.
- **Disabling the certificate for far-world transforms.** Not needed,
  because the residual bound stays tight there. In the reviewer's equal-
  transform case the bound is exactly 0.

## 2026-11-09 (wave 11): f32 error bounds for large local coordinates (branch `gpu-w9/collision`)

**The bug (exactness review of wave 10, held).** With large local
coordinates, the GPU broad phase dropped real contacts. In UTM-style data,
for example, a mesh sits around 1e6 in its own local frame and its
instance transform brings it back near the other mesh. GPU
`colliding_pairs` then differed from the CPU.

The wave-10 margin covered `a_error` and `b_error`, which bound the f32
matrix G against the exact inverse of the CPU's map. It did not cover the
f32 work the kernel itself does:
- **The evaluation of fl(G·a).** Its error is about u·(|G||a| + |t|). At
  1e6 that is roughly 0.1 in B's units.
- **The separating-axis projections fl(w·p).** Their error is about
  3u·|w|·|p|, and |p| is 1e6 when B is far.
- **The rounding of the box bounds `min(a) - margin`.** At 1e6 the margin
  (about 1e-3) disappeared completely.

All three scale with the coordinate magnitudes the GPU sees, not with the
mesh extent. The margin only had `1e-5 · extent`.

The reviewer's probe (`scratch-w10review-collision`):
- 4,000 small A triangles dip through a large B triangle, with A or B
  around 7.3e5 in local coordinates and a rotated transform;
- "far1e6 b-far depth 0.03" lost 1–2 real contacts on seeds 0 and 3.

**The fix: bound every f32 operation the kernel performs**
(`gpu_collision.wgsl`, `gpu_collision.rs`). P is the GPU's points, and P*
is the CPU's configuration mapped into B's frame by the exact inverse of
its f64 map (wave 10).
- **Point error per thread.** `point_error = delta + b_error`:
  - `delta` is the A point bound the certificate already used: 8u of
    the absolute terms of fl(G·a), plus `a_error`;
  - `b_error` is B's host bound.

  So |P − P*|∞ ≤ point_error, summed over both sides.
- **Box tests** (BVH nodes and B triangles' boxes):
  - The A box is widened by `(margin + point_error) · 1.00001`.
  - The result is then rounded outward: `y ∓ (4u|y| + 1e-30)` on y =
    fl(x ∓ r). This bounds the f32 rounding of the subtraction for any
    contraction. min/max and the comparisons are exact.
- **Separating axes.** w is any computed axis, taken as exact:
  - Each fl(w·p) is within γ₃·|w|₁·|p|∞ of w·p, for any order, fma
    contraction or reassociation of a 3-term dot product.
  - w·p is within |w|₁·point_error of w·p*.
  - The computed gap g is within u|g| of its exact difference.
  - With p_max = max(|a|∞ over the thread's A points, B's largest local
    coordinate `b_max`), the exact gap of P* is ≥ g(1 − 2u) − |w|₁·(2γ₃
    p_max + point_error).
  - Since |w|₁ ≤ √3·|w|₂, the per-thread `separation_margin` is
    `(margin + 1.7321 (point_error + 6.01 u p_max)) · 1.00001`.
  - A gap above `separation_margin · sqrt(fl(w·w)) + 1e-30` then proves
    an exact gap above `margin · |w|₂`. The 1.00001 factor covers
    sqrt/dot rounding and the bound's own rounding; 1e-30 covers D3D12
    subnormal flushing.
  - The per-axis cost is unchanged (one multiply-add, as before). The
    margin is computed once per thread.
- **NaN and Inf.** Every rejecting comparison is written so that NaN or
  Inf keeps the pair. `!(length_squared > 1e-30)` rejects tiny or NaN
  axes as separators.
- **Host.**
  - The wave-10 `1.75 (a_error + b_error)` margin term is removed. The
    kernel now adds those bounds per point, together with the f32 terms.
  - `margin`, `a_error`, `b_error` and the new `b_max` are rounded up to
    f32 with `next_up`.
  - The uniform keeps its 96 bytes (`b_max` takes word 21).
- **Exact CPU fallback.**
  - `submit` checks two things: that `gpu_collision_frame` succeeds, and
    that every coordinate the kernel can see stays ≤ 2^40. The bound is
    (|G|∞·a_max + |t|∞, B's `b_max`) + margin + errors.
  - At 2^40, edges are ≤ 2^41, axes ≤ 2^83 and projections < 2^125, so
    nothing overflows f32. Larger squared axis lengths overflow to Inf,
    and that only keeps pairs.
  - When either check fails, nothing is submitted, and
    `colliding_pairs` / `candidates` / `candidate_census` answer with the
    exact CPU path.
  - Before, `submit` returned an error when `gpu_collision_frame`
    failed. MeshCollider accepts B coordinates up to 1e18, so the range
    check is reachable.
- **The certificate** (`certify_contact`) is unchanged. It already used
  `delta` (f32 evaluation and `a_error`) and `b_error` per point, plus the
  rounding of every difference (u · extent of the six points). It was
  therefore magnitude-scaled already.

**Exactness evidence** (new `tests/gpu_collision_far_local.rs`; every case
asserts that the GPU list equals the CPU list, set and order):
- **`review_far_local_coordinates`.** The reviewer's probe, unchanged
  (18 configurations × 4 seeds × 4,000 triangles).
  - Before the fix (4a0927a8): 2 failures, all missing pairs.
  - After: 0 failures.
  - With `REVIEW_SEEDS=24` (432 runs, about 288k CPU pairs): 0 failures.
- **`gpu_collision_pairs_equal_cpu_across_coordinate_magnitudes`**, 288
  cases, 89,823 CPU pairs, every case with contacts. It sweeps:
  - local-coordinate magnitude: 1e0 … 1e7;
  - world translation: 0, 3.7e4 and 2.3e6;
  - uniform scales (A/B): 1/1, 1e-3/2.5 and 41/0.37;
  - layouts: A far, B far, both far in different frames, and both far in
    one shared frame (the CPU's exact-identity path);
  - random rotations, and depths of 0.3 and 0.03 of the triangle size.

  B is a 72-triangle grid, so the BVH walk is exercised. The geometry
  grows with the magnitude past 1e6, so f32 local coordinates still
  resolve the triangles.
  - **Before the fix (4a0927a8): 34 of 288 cases failed.** Every failure
    was a missing pair (1–28 per case), from 1e3 upward and in every
    layout. That includes the shared-frame identity path, which the
    probe did not cover.
  - **After: 0 of 288.**
  - `..._on_dx12` runs the same sweep on a D3D12 device (subnormal
    flushing, `mad`): 0 of 288.
- **`gpu_collision_beyond_kernel_range_answers_exactly`.** Magnitudes 3e12
  and 4e15, with B far and with a shared frame. The query takes the exact
  CPU path: the pairs and candidates equal the CPU's, and nothing is
  certified.
- **Census.** Candidates rose slightly from the magnitude terms:
  - Giant: 13,139 → 13,199;
  - Huge: 5,371 → 5,384;
  - Medium: 1,197 → 1,198;
  - Small: unchanged.

  Certified counts and pairs are unchanged (Giant 11,370 of 11,454). The
  screen's last-call `assert` passed in every timed run.
- **Certification far from the origin.** At 1e6 the certificate now
  certifies nothing (`certified 0` in the probe), because the
  certificate's per-point bound (~0.1) exceeds the geometry. Those pairs
  go to the exact CPU test. This is correct and only slower.
  Recentring would let them certify again (see "Not done").

Raw logs: `results/2026-11-09-windows-w9-collision/exactness/`
(`before-fix-4a0927a8.log`, `after-fix-probe-24-seeds.log`) and
`gates/`.

**Gates** (merged head with origin/facenormals-group-tmp baca2119):

| Gate | Result |
|---|---|
| `cargo test --release -p crater-mesh --features gpu --test gpu_collision` (native / `CRATER_GPU_LIMITS=webgpu-default`) | 4 passed / 4 passed |
| `--test gpu_collision_far_local` (new: probe, magnitude sweep on Vulkan and on D3D12, CPU-path range test), native / webgpu-default | 4 passed / 4 passed |
| `--test mesh_collision`, native / webgpu-default | 30 passed (1 ignored) / 30 passed (1 ignored) |
| `--test collision_competitor_contract`, native / webgpu-default | 2 passed / 2 passed |
| `--test gpu_collision_dx12` (FXC compile of the changed kernel; certified path on D3D12) | 2 passed |
| `cargo test --release -p crater-mesh --lib` | 576 passed, 0 failed (54 ignored) |
| `cargo check -p crater-wasm --target wasm32-unknown-unknown` | ok |

No buffer changed size (the uniform stays 96 bytes), so the WebGPU-limit
behaviour is as before.

**Timing: the gain survives.** gpu-cpu lane (`SCREEN_LANES=gpu`; the pair
list is in host memory inside the clock). Three binaries ran interleaved
in each hold:
- **base:** baca2119, no certificate;
- **w10:** 4a0927a8, the held wave-10 head;
- **w11:** this fix.

Method:
- **Rounds.** Each binary ran two rounds per cell, in four holds with
  the version order reversed between holds:
  - hA (×1), 13:40Z, base→w10→w11;
  - hB (×10), 13:50Z, same order;
  - hC (×1), 13:59Z, w11→w10→base;
  - hD (×10), 14:07Z, same order.
- **Hold times.** Each hold took 35–65 s.
- **CPU-load gate.** A 30-s mean under 20% was never reached within its
  300-s wait. The holds ran at the measured 44%, 50%, 64% and 72% 30-s
  means (WSL background plus other agents).
- **Samples.** 500 per round, except Huge ×10 (200; that p99 is the
  198th of 200) and Giant ×10 (40; that p99 is the max).
- **How cells are compared.**
  - **w11:** its worst round of four.
  - **"vs base":** base's best round divided by w11's worst round, which
    is conservative.
  - **"vs w10":** the median of the four round medians of each binary.
  - **cpu-only and Trueform:** the 2026-11-07 Matrix above (same
    fixtures, not re-measured: the CPU lane would load the shared host
    for minutes). Ratios are median/median, p95/p95 and p99/p99.
- **gpu-only:** N/A, as above.

| Case (holds) | Pairs / candidates / certified (w11) | Samples | One-hit ms: base / w10 / w11 | base gpu-cpu med / p95 / p99 ms (best round) | w11 gpu-cpu med / p95 / p99 ms (worst round) | w11 vs base (med) | w11 vs w10 (med of 4 rounds each) | w11 vs cpu-only (med, p95, p99) | w11 vs Trueform (med, p95, p99) |
|---|---|---:|---|---|---|---:|---:|---|---|
| Small ×1 (hA+hC) | 203 / 204 / 203 | 500 | 0.46 / 0.35 / 0.37 | 0.206 / 0.235 / 0.341 | 0.163 / 0.210 / 0.456 | 1.26× | 0.98× | 6.3×, 5.6×, 2.6× | 0.9×, 3.3×, 2.7× |
| Small ×10 (hB+hD) | 203 / 204 / 203 | 500 | 5.45 / 2.51 / 7.43 | 1.599 / 2.204 / 3.125 | 1.007 / 1.608 / 5.214 | 1.59× | 0.98× | 10.3×, 7.2×, 2.2× | 1.1×, 1.2×, 0.4× |
| Medium ×1 (hA+hC) | 1174 / 1198 / 1173 | 500 | 0.66 / 0.46 / 0.42 | 0.404 / 0.470 / 0.580 | 0.260 / 0.306 / 0.348 | 1.55× | 0.94× | 72.3×, 67.2×, 60.8× | 1.8×, 1.8×, 1.9× |
| Medium ×10 (hB+hD) | 1174 / 1198 / 1173 | 500 | 5.76 / 3.30 / 3.61 | 3.314 / 3.599 / 4.464 | 1.841 / 2.093 / 2.649 | 1.80× | 0.99× | 103.3×, 105.0×, 95.6× | 3.7×, 6.6×, 7.5× |
| Huge ×1 (hA+hC) | 5080 / 5384 / 5071 | 500 | 1.19 / 0.93 / 0.86 | 0.760 / 0.901 / 1.170 | 0.543 / 0.634 / 0.708 | 1.40× | 1.00× | 252.0×, 236.0×, 225.7× | 4.4×, 6.0×, 13.5× |
| Huge ×10 (hB+hD) | 5080 / 5384 / 5071 | 200 | 8.96 / 6.85 / 6.87 | 7.180 / 8.886 / 10.165 | 5.008 / 6.018 / 6.755 (p99 of 200) | 1.43× | 0.97× | 277.3×, 243.5×, 216.9× | 6.1×, 6.5×, 5.8× |
| Giant ×1 (hA+hC) | 11454 / 13199 / 11370 | 500 | 2.05 / 1.57 / 1.44 | 1.492 / 1.687 / 1.782 | 1.042 / 1.222 / 1.417 | 1.43× | 0.98× | 370.6×, 327.0×, 282.0× | 3.2×, 3.1×, 2.7× |
| Giant ×10 (hB+hD) | 11454 / 13199 / 11370 | 40 | 59.65 / 35.80 / 37.95 | 13.352 / 14.016 / 15.053 | 9.076 / 10.262 / 10.592 (p99 = max of 40) | 1.47× | 1.08× | 557.0×, 530.8×, 514.2× | 11.7×, 16.6×, 16.1× |

**Reading.**
- **vs base: 1.26–1.80× at the median in every cell** (wave 10:
  1.4–2.1× on a different host load).
- **vs w10: 0.94–1.08×.** Huge, Giant, Small and Medium ×10 are within
  0.97–1.08×. Medium ×1 is 0.94×: the medians of the four rounds were
  0.249 ms for w11 (0.238–0.260) and 0.234 ms for w10 (0.225–0.250).
  This may be a real cost of about 15 µs per call from the per-thread
  bound arithmetic. It is the price of exactness; the cell is still 1.55×
  faster than the base.
- **vs the CPU fallback: ≥ 5× at the median and p95 in every cell.**
  Below 5×:
  - Small ×1 p99: 2.6×;
  - Small ×10 p99: 2.2×.

  These are single-call stalls of a 0.16 ms (×1) or 1.0 ms (×10) round
  trip, on a host at 44–72% load.
- **vs Trueform:**
  - Wins at the median from Small ×10 up: Small ×10 1.1×, Medium ×1 1.8×,
    Medium ×10 3.7×, Huge ×1 4.4×, Huge ×10 6.1×, Giant ×1 3.2× and Giant
    ×10 11.7×.
  - Small ×1 is 0.9× at the median, against Trueform's 0.148 ms.
  - Small ×10 p99 is 0.4×.
- **One-hit.** The table shows the worse first call of the two holds.
  - **Small ×10, w11, 7.43 ms:** the first call of hB. Its hD first call
    was 2.37 ms; base's was 3.29 / 5.45 ms and w10's 2.20 / 2.51 ms.
  - **Giant ×10:** the cold first calls are 10.3 / 38.0 ms (w11), 35.8 /
    22.4 ms (w10) and 15.2 / 59.7 ms (base). The second rounds' first
    calls are 8.5–14.1 ms.

Raw data: `results/2026-11-09-windows-w9-collision/timing/`:
- `h{A..D}-{base,w10,w11}-*.json` and `.log`;
- `holds.log`;
- the scripts (`holds.sh`, `ab.sh`, `gate.sh`, `lock.sh`);
- `table.py`, which builds the table above from the repository root.

**Rejected or not done.**
- **A larger relative margin.** Rejected. No constant times the mesh
  extent covers errors that grow with |coordinates| / extent without
  limit. The probe needs about 1e-1 at extent 80, and 1e7 coordinates
  need about 1.
- **Recentring on the host** (exactly representable shifts, so that the
  GPU sees small magnitudes). Not done in this wave:
  - Correctness does not need it.
  - B's prepared positions would need a shifted copy, and A's shift
    must be exact in f32. That is only guaranteed with Sterbenz-style
    conditions, which a mesh spanning the origin breaks.
  - It is the route to certifying pairs far from the origin again,
    where the certificate now abstains, but only for data that is
    actually far from its local origin. The benchmark fixtures are not.
- **Per-pair p_max from B's three vertices.** Rejected in favour of B's
  mesh-wide `b_max`. The per-thread bound adds no per-pair ALU, and for
  UTM-style B meshes every vertex is near `b_max` anyway.

## 2026-11-09 (wave 12): exact host recentring, concurrent host narrow phase, same-hold references (branch `gpu-w12/collision`)

Base: origin/facenormals-group-tmp 6141a9e9 (wave 11 merged). Three things
were asked: re-measure cpu-only and Trueform in the same holds as the GPU
lane, recentre far-from-origin data exactly so the certificate works there
again, and cut the largest remaining fixed cost at Huge/Giant.

### 1. Same-hold references (the wave-11 Trueform ratios were too high)

The 2026-11-07 Matrix that waves 9-11 divided by was measured on a busier
host. In this wave cpu-only (`SCREEN_LANES=cpu`), Trueform 0.7.0
(`trueform_collision_pairs_bench.exe`, same fixtures and exported
transform) and both GPU binaries ran in the **same lock hold** per cell.
Trueform is now much faster than in the old Matrix. Medians, old Matrix →
same hold:
- Small: 0.148 → 0.075 ms.
- Huge ×10: 30.4 → 13.6 ms.
- Giant ×10: 106 → 32.6 ms.

So the honest wave-11 ratios against Trueform are lower than the ones
recorded in wave 11. The **base** (6141a9e9) against Trueform, same hold,
at the median:

| Case | S ×1 | S ×10 | M ×1 | M ×10 | H ×1 | H ×10 | G ×1 | G ×10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| wave 11 claimed (2026-11-07 Trueform) | 0.9× | 1.1× | 1.8× | 3.7× | 4.4× | 6.1× | 3.2× | 11.7× |
| base, same hold (this wave) | 0.49× | 0.66× | 1.60× | 1.86× | 2.32× | 2.91× | 2.96× | 3.71× |

cpu-only also moved (Giant ×1 386 → 376 ms; Huge ×10 1389 → 1163 ms).

### 2. Exact host recentring (far-from-origin data certifies again)

**Before.** With UTM-style data (a mesh around 1e4 to 1e15 in its own local
frame, brought back by its instance transform), the wave-11 kernel bounds
grow with the coordinate magnitude, not with the mesh extent:
- the bounds were correct, but the contact certificate abstained
  (`certified 0` at 1e6);
- the broad phase kept far more candidates;
- above 2^40 the GPU was skipped entirely.

The exact CPU test then decided every pair. That was correct, but slow:
Huge at 1e4 produced **1,457,951 candidates for 5,166 pairs**, and the
gpu-cpu call (54-59 ms) was barely faster than the CPU's own 126 ms.

**What changed** (`gpu_collision.rs` `gpu_vertices`, `collision.rs`
`gpu_collision_frame`). A mesh whose largest coordinate exceeds 4× its
extent is held on the GPU recentred. Otherwise the source vertices are kept
bit for bit, so the benchmark fixtures, which are near the origin, run the
same kernel inputs as before.
- **The shift.** It is the bounds centre, snapped to a multiple of a power
  of two q ≤ extent and then made an f32 value, so it is exactly
  representable. The shift is per mesh: `a_shift` and `b_shift`.
- **The shifted vertices.** Each is v' = fl32(v − shift).
  - The rounding is **measured exactly**: in f64, d + e = v − shift
    (two-sum), and d − v' is exact, so |v' − (v − shift)| ≤ |d − v'| + |e|.
  - The residual is the maximum over all vertices, with 1e-12 relative
    slack. It is 0 in the usual far-from-origin case (Sterbenz-like
    subtraction).
  - B's query BVH is built on the shifted vertices. A's positions buffer
    holds the shifted vertices.
- **The matrix** maps shifted A to shifted B:
  - Translation: Y·a_shift + y_t − b_shift, evaluated in f64 and rounded
    to f32. Its accuracy does not matter, because it is measured next.
  - Bound: with H(a') = G a' + b_shift, M H(a') − (a' + a_shift) =
    Z_L a' + z_t, where z_t = M (g_t + b_shift) − a_shift.
  - z_t is evaluated in f64. Its rounding is at most 1e-15 · (|M_L| |v| +
    |m_t| + |a_shift|) with v = g_t + b_shift: one rounding for v, then
    three products and four sums give γ₅ + u < 1e-15.
  - So `a_error` = ‖Y‖ (θ · a'_max + |z_t| + A's residual), the wave-10/11
    form with a'_max the **shifted** magnitude.
  - Without shifts, the old formula (and its result) is unchanged.
- **The identity path** (A and B share one transform, the CPU's exact
  identity). The GPU adds t = fl32(a_shift − b_shift). The error of t is
  measured exactly by two-sum and added to `a_error`, together with A's
  residual.
- **B's side.** `b_error` (the CPU's f64 rounding of fl(M b)) keeps the
  **unshifted** b_max: the CPU rounds at those magnitudes. B's residual is
  added to `b_error`.
- **The kernel** gets the shifted magnitudes: `b_max`, its own |a'|, and
  the range check against 2^40 (now on the shifted reach).
- **Every wave-11 kernel bound is unchanged**: the per-thread point error,
  the projection term, outward-rounded boxes, NaN/Inf keeping pairs, and
  the subnormal floor.
- The shader is unchanged (the same `gpu_collision.wgsl`). No buffer
  changed size: the uniform stays 96 bytes.
- **Fallback.** If the shifted reach still exceeds 2^40 (a mesh whose own
  extent is beyond the kernel range), the exact CPU path answers as
  before.

**Exactness evidence** (every case asserts GPU pairs == CPU pairs, set and
order). Native Vulkan and `CRATER_GPU_LIMITS=webgpu-default`:
- **The wave-11 magnitude sweep, 288 cases** (1e0-1e7, world translations
  up to 2.3e6, three scale pairs, four layouts including the shared far
  frame). 0 failures, on Vulkan and on D3D12
  (`..._on_dx12`). 79,366 of 89,823 CPU pairs are now certified.
- **The wave-10 review probe** (`review_far_local_coordinates`). 0
  failures. "far1e6" now certifies 7,313-7,994 of 7,335-7,994 pairs per
  configuration; wave 11 reported 0 certified at 1e6.
- **New `gpu_collision_far_data_is_recentred_and_certified`.** 40 cases:
  magnitudes 1e4, 1e6, 3e7, 3e12 and 4e15; world 0 and −2.3e6; layouts
  A far, B far, both far, and shared frame. Pairs equal the CPU's, and
  certified ≥ half of the CPU pairs. Actual: all but 0-2 per case, for
  example 4e15 shared frame 320 of 320. 3e12 and 4e15 ran on the CPU path
  before.
- **`gpu_collision_beyond_kernel_range_answers_exactly`.** Now uses meshes
  whose own extent (~2.4e12) exceeds 2^40, at 3e12 (not recentred) and
  4e15 (recentred, still beyond range). Pairs and candidates equal the CPU,
  and nothing is certified.
- The screen's last-call `assert` (pairs == CPU) passed in every timed run
  below.

**Timing, far data** (hold F, 19:54Z, 70% load).
- New screen option `SCREEN_FAR=1e4`: both meshes' local vertices sit near
  (1e4, −6e3, 3e3) and (−7e3, 5e3, 4e3), and the instance transforms bring
  them back.
- `basefar` is 6141a9e9 with only this screen change. gpu-cpu lane, worst
  round of two; cpu-only best round. gpu-only stays N/A, as in the earlier
  sections.

| Case (far 1e4) | Pairs / candidates / certified: base → w12 | Samples | One-hit ms: base / w12 / cpu | base gpu-cpu med / p95 / p99 | w12 gpu-cpu med / p95 / p99 | cpu-only med / p95 / p99 | w12 vs base (med) | w12 vs cpu (med) |
|---|---|---:|---|---|---|---|---:|---:|
| Small ×1 | 203 / 599 / 2 → 203 / 204 / 203 | 500 | 0.58 / 0.33 / 1.00 | 0.391 / 0.490 / 0.536 | 0.164 / 0.200 / 0.322 | 0.760 / 0.909 / 0.976 | 2.4× | 4.6× |
| Medium ×1 | 1184 / 27,754 / 0 → 1184 / 1200 / 1183 | 300 | 2.01 / 0.36 / 18.6 | 1.780 / 2.001 / 2.338 | 0.231 / 0.265 / 0.336 | 17.98 / 18.75 / 20.05 | 7.7× | 78× |
| Huge ×1 | 5166 / 1,457,951 / 0 → 5166 / 5485 / 5150 | 30 (p99 = max) | 58.1 / 1.06 / 141 | 59.14 / 64.58 / 65.47 | 0.583 / 0.989 / 1.123 | 125.7 / 138.4 / 141.0 (20) | 101× | 216× |

Far-from-origin data now runs at the speed of near-origin data: Huge far
0.58 ms against 0.53-0.58 ms for the near fixture.

### 3. The remaining Huge/Giant time, and the cut

**Phase trace of the base** (hold 18:26Z; and an instrumented build,
18:54Z, not committed).

| Giant ×1 (base) | ms |
|---|---:|
| `cand` lane (GPU walk + one readback, no narrow phase) | 0.60 |
| of it: leafless BVH walk (probe build that skips all leaf work) | 0.42 (round-trip floor 0.10) |
| full gpu-cpu call | 1.01-1.06 |
| host: wait + read candidates | ≈ 0.56 |
| host: sort of 13,199 keys | 0.11-0.14 |
| host: exact test of 1,829 undecided pairs (parallel) | 0.22 |
| host: merge / collect | 0.03-0.09 |

At Huge, the 313 undecided pairs were tested **serially**: 0.18 ms. They
are below the 512-pair parallel threshold, so that test was the largest
single host phase.

**What was kept** (`exact_pairs_from_certified_keys`, `GpuCollisionQuery`):
- **Split the keys.** Certified and undecided keys are separated in one
  pass. One rayon side sorts the certified pairs, while the other runs the
  exact test on the undecided pairs in parallel and sorts the accepted
  ones.
- **Merge.** A merge of the two sorted lists drops pairs present in both.
  The result is the sorted set of pairs that are certified in some copy or
  accepted by the exact test. That is exactly what sorting all keys,
  keeping each pair's certified copy and testing the rest gave before.
- **Thresholds.** The GPU path tests in parallel from 64 undecided pairs,
  and below that on one thread (waking the pool costs more). The CPU
  path's own threshold (512) is unchanged.
- **Sort.** An LSD radix sort on 8-bit digits, which skips digits that
  are equal in every key. It gives the same result as `sort_unstable` for
  u64 keys; unit test `radix_sort_equals_sort_unstable`.
- **Readback.** Candidates are read straight from the mapped readback
  into keys, with no intermediate copies.

**Timing, fixtures (gpu-cpu lane; same holds).**
- **Holds.** X1b (×1, 19:36Z, 56% load), X1c (×1, reversed order, 19:55Z,
  70%), X10a (S/M/H ×10, 19:43Z, 53%), X10b (Giant ×10, 19:49Z, 69%).
  The CPU-load gate (30-s mean under 20%) was never reached within its
  150-s wait. Each hold ran 40-90 s.
- **Lanes.** cpu-only is the base binary's `SCREEN_LANES=cpu`, best round
  of two. Trueform ran in the same hold. gpu-only is N/A: the result is
  defined by the exact narrow phase on the CPU, as in the earlier
  sections.
- **Samples.** 500 per GPU round, except Huge ×10 (200; p99 is the 198th)
  and Giant ×10 (40; p99 = max).
- **How cells are compared.** w12 is its worst round over the holds.
  "vs base" is the median of the round medians. Ratios are median/median,
  p95/p95 and p99/p99. A p99 marked (n) comes from n samples: Giant ×10
  cpu-only has 6 samples (= max), and Trueform 20 (= max).

| Case | Pairs / candidates / certified | Samples | One-hit ms: cpu-only / base / w12 / Trueform | cpu-only med / p95 / p99 ms (n) | Trueform med / p95 / p99 ms (n) | base gpu-cpu med / p95 / p99 ms (best round) | w12 gpu-cpu med / p95 / p99 ms (worst round) | w12 vs base | w12 vs cpu-only (med, p95, p99) | w12 vs Trueform (med, p95, p99) |
|---|---|---:|---|---|---|---|---|---:|---|---|
| Small ×1 | 203 / 204 / 203 | 500 | 0.97 / 0.18 / 0.45 / 0.94 | 0.762 / 0.886 / 0.988 (1000) | 0.075 / 0.086 / 0.097 (500) | 0.143 / 0.153 / 0.164 | 0.157 / 0.191 / 0.338 | 1.01× | 4.8×, 4.6×, 2.9× | 0.5×, 0.4×, 0.3× |
| Small ×10 | 203 / 204 / 203 | 500 | 8.64 / 0.98 / 2.19 / 1.84 | 7.455 / 8.692 / 9.274 (400) | 0.632 / 0.727 / 0.770 (500) | 0.956 / 0.986 / 1.125 | 0.967 / 1.065 / 1.645 | 1.00× | 7.7×, 8.2×, 5.6× | 0.7×, 0.7×, 0.5× |
| Medium ×1 | 1174 / 1198 / 1173 | 500 | 17.0 / 0.25 / 0.43 / 0.47 | 17.20 / 18.75 / 19.72 (600) | 0.378 / 0.448 / 0.614 (500) | 0.233 / 0.248 / 0.263 | 0.250 / 0.291 / 0.446 | 0.99× | 68.9×, 64.4×, 44.2× | 1.5×, 1.5×, 1.4× |
| Medium ×10 | 1174 / 1198 / 1173 | 500 | 168 / 1.83 / 3.20 / 3.63 | 166.9 / 171.8 / 172.0 (60) | 3.352 / 3.698 / 3.897 (200) | 1.797 / 1.846 / 2.274 | 1.775 / 1.891 / 2.501 | 1.02× | 94.0×, 90.9×, 68.8× | 1.9×, 2.0×, 1.6× |
| Huge ×1 | 5080 / 5384 / 5071 | 500 | 118 / 0.57 / 0.96 / 1.48 | 118.7 / 125.4 / 130.5 (120) | 1.237 / 1.339 / 1.396 (300) | 0.523 / 0.571 / 0.655 | 0.583 / 0.766 / 1.179 | 1.01× | 203.6×, 163.7×, 110.7× | 2.1×, 1.7×, 1.2× |
| Huge ×10 | 5080 / 5384 / 5071 | 200 | 1176 / 4.70 / 5.12 / 16.2 | 1162.6 / 1178.0 / 1178.0 (16) | 13.63 / 15.79 / 16.78 (60) | 4.665 / 5.122 / 5.688 | 4.006 / 4.403 / 4.841 | 1.19× | 290.2×, 267.5×, 243.4× | 3.4×, 3.6×, 3.5× |
| Giant ×1 | 11454 / 13199 / 11370 | 500 | 375 / 1.05 / 1.28 / 3.76 | 375.6 / 382.3 / 385.7 (50) | 3.127 / 5.195 / 6.586 (200) | 1.015 / 1.189 / 1.360 | 0.992 / 1.190 / 1.359 | 1.12× | 378.8×, 321.4×, 283.9× | 3.2×, 4.4×, 4.8× |
| Giant ×10 | 11454 / 13199 / 11370 | 40 | 3696 / 8.69 / 34.6 / 32.3 | 3706 / 3751 / 3751 (6) | 32.56 / 33.94 / 34.10 (20) | 8.770 / 9.093 / 9.257 | 7.843 / 8.334 / 8.743 | 1.12× | 472.6×, 450.1×, 429.0× | 4.2×, 4.1×, 3.9× |

Round medians, base → w12:
- **Giant ×1:** 1.059 / 1.052 / 1.101 / 1.097 → 0.943 / 0.901 / 0.939 /
  0.992 ms. Every w12 round is faster than every base round.
- **Giant ×10:** 8.78 / 8.77 → 7.83 / 7.84 ms.
- **Huge ×10:** 4.70 / 4.67 → 3.87 / 4.01 ms.
- **Huge ×1:** mixed, 0.526 / 0.523 / 0.534 / 0.546 → 0.499 / 0.490 /
  0.562 / 0.583. No clear change.
- **Small and Medium:** 0.97-1.02×, within noise. The host path there is
  the serial one, as before.

**Reading.**
- **vs cpu-only (gpu-cpu lane).**
  - ≥ 5× at the median from Medium up: 69-473×.
  - Small ×1: 4.8× med / 4.6× p95 / 2.9× p99.
  - Small ×10: 7.7× / 8.2× / 5.6×.
  - The Small ×1 cells are one ~0.15 ms submit/fence/map round trip
    against a 0.76 ms CPU call. This is the accepted round-trip limit for
    small workloads. Its p99 (0.34 ms) is single-call stalls on a host at
    56-70% load.
- **vs Trueform (same hold).**
  - The GPU wins from Medium up: Medium 1.5× / 1.9× (×10), Huge 2.1× /
    3.4×, Giant 3.2× / 4.2×. At Giant ×1 the p95/p99 ratios are 4.4× /
    4.8×.
  - It loses Small: 0.5× ×1 and 0.7× ×10. Trueform answers a 960-triangle
    pair in 0.075 ms on 16 threads, half our fixed round trip.
  - No cell reaches 5× against Trueform at the median. At Huge/Giant the
    GPU walk itself is now the larger part: Giant cand lane 0.60 ms, of
    which the leafless BVH walk is 0.32 ms above the round-trip floor.
- **One-hit.** w12 Giant ×10 34.6 ms and Small ×1 0.45 ms are cold first
  calls after the CPU lanes of the previous cell (clock ramp, see the
  brief). Base one-hits in the same holds are 8.7 and 0.18 ms. Earlier
  waves show both binaries hitting 10-60 ms cold Giant ×10 first calls.

Raw data: `results/2026-11-09-windows-w12-collision/`:
- `X1a/X1b/X1c/X10a/X10b-{base,fin,cpu,tf}-*.json` (`fin` = this
  branch);
- `F-*` (far);
- `trace-*`, `P-*` (phase probes);
- `Y1-*`, `Z1-*` (rejected variants);
- `gates/`, and the scripts (`hold.sh`, `holdF.sh`, `lock.sh`,
  `gate.sh`, `table.py`).

### Gates (branch head, base 6141a9e9 unchanged at the time)

| Gate | Result |
|---|---|
| `cargo test --release -p crater-mesh --features gpu --test gpu_collision` (native / `CRATER_GPU_LIMITS=webgpu-default`) | 4 passed / 4 passed |
| `--test gpu_collision_far_local` (probe, magnitude sweep on Vulkan and D3D12, new recentring test, range test), native / webgpu-default | 5 passed / 5 passed |
| `--test mesh_collision`, native / webgpu-default | 30 passed (1 ignored) / 30 passed (1 ignored) |
| `--test collision_competitor_contract`, native / webgpu-default | 2 passed / 2 passed |
| `--test gpu_collision_dx12` (FXC compile of the kernel, certified path on D3D12; the shader is unchanged) | 2 passed / 2 passed |
| `cargo test --release -p crater-mesh --lib` (includes the new `radix_sort_equals_sort_unstable`) | 578 passed, 0 failed (54 ignored) |
| `cargo check -p crater-wasm --target wasm32-unknown-unknown` | ok |
| `cargo check --release -p crater-mesh --features gpu --target wasm32-unknown-unknown` | ok |

No buffer changed size and no binding was added, so the WebGPU-limit
behaviour is as before. The new host index arithmetic is per-element
(`usize` indices into existing vectors, `u64` keys); `prepare_collision`'s initial capacity
product is now `saturating_mul` (wasm32).

### Rejected or not done in wave 12

- **Cluster cull pre-pass.** Rejected, and the code was reverted (kept in
  the raw folder as `gpu_collision.{rs,wgsl}.cull`).
  - **What it did.** A `cull_clusters` dispatch tested each 64-triangle
    workgroup's rigorously bounded box against B's BVH. Dead workgroups
    skipped the walk.
  - **Exactness.** It was conservative: the same 13,199 candidates.
  - **Timing.** `cand` lane, same hold: Giant 0.61 → 0.595 ms (−2.5%),
    Huge 0.30 → 0.31-0.34 ms (worse). gpu-cpu lane: Giant 0.918 / 0.978
    against 0.916 / 0.915 without it.
  - **Why.** Most workgroups along the deformed spheres stay live, so the
    walk cost the probe exposed (0.32 ms at Giant) is not in dead
    workgroups.
- **Radix sort and direct mapped read alone** (binary `new`). No
  measurable change: Giant 1.02-1.04 vs 1.02 ms in holds X1a and Y1. They
  stay as part of the kept change; on their own they cost nothing.
- **`rayon::join` at every size** (binary `new2`). Rejected:
  - Small 0.19-0.21 vs 0.15 ms;
  - Medium 0.28-0.29 vs 0.24 ms (pool wake-up).

  The kept version stays on one thread below 64 undecided pairs.
- **A tighter relative margin** (1e-5 of the extent), to cut the 1,682
  margin-SAT false positives at Giant. Not done. It needs the largest
  separation at which any `raw_triangle_contact` path accepts. That is the
  same audit the negative certificate needs (wave 9, "not done").
- **Recentring the fixtures.** Not done, by design. Meshes within 4× their
  extent of the origin keep their source coordinates bit for bit, so the
  near-origin kernel inputs, candidates and certificates are unchanged
  (census identical: 13,199 / 11,370 at Giant).


## Complete resident pair buffers

The prepared resident query returns ordered source triangle IDs in GPU storage when every candidate is decided on the device. Calls needing the CPU return an explicitly labeled host vector. See the public contract, physical full-buffer checks and measured workloads (`results/2026-11-19-windows-resident-collision-pairs/README.md`).

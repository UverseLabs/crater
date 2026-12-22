# Parallel independent-set simplification vs greedy and Trueform (2026-11-07)

Inventory row 12, wave 3. Development screen, not certified matrix evidence.
Raw JSON: results/2026-11-07-windows-simplifypar/
(timing files `<size>-x<copies>-<placement>.json`, Trueform `tf-*.json`,
quality `quality/*.json`). Code at `c4b88c0c` (branch `gpu-w3/simplifypar`).

**Update 2026-11-16:** the "vs greedy" speed-ups below are against the greedy
loop of 2026-11-07. Wave 15 made greedy about 6x faster at Giant; re-measured
on the round-4 code, the parallel strategy is 1.24x greedy at Giant, 1.07x at
Huge and 0.74x at Medium (see the round-4 review in
[GPU_SIMPLIFY_SCREEN.md](GPU_SIMPLIFY_SCREEN.md)).

## What it is

`SimplifyStrategy::ParallelIndependentSet` (opt-in; greedy stays the
default) is a QEM edge collapse built for parallel hardware:

1. **Score** every unlocked edge (same quadrics and placement rules as
   greedy). Scores are double-buffered CSR rows: rows of vertices outside the
   last round's changed rings are copied, and inside them only edges at a
   moved endpoint are re-scored.
2. **Threshold**: only edges no costlier than the cost at rank
   `ceil(0.5 x collapses still needed)` (from a deterministic strided sample
   of at most 16,384 edges) are candidates, so rounds follow the global cost
   order the way greedy's heap does.
3. **Select** a maximal set of collapses with pairwise-disjoint closed
   neighbourhoods `N[low] ∪ N[high]`: a candidate wins when no candidate with
   a smaller key `(cost, edge id)` touches its neighbourhood (rank scatter
   onto endpoints with `fetch_min`, neighbourhood gather). Winners are
   validated in the same parallel sweep; up to 8 passes per round re-try the
   candidates that are neither rejected nor blocked by an accepted collapse.
4. **Apply** all accepted collapses concurrently (disjoint rings, so no
   locks), then build the output concurrently.

Every step is deterministic: the result is identical for any thread count
(tested with 1, 3 and 8 threads; floating-point sums use fixed chunks).

**Exact validity.** Flip, degeneracy, minimum-area and normal-angle tests are
sign tests on exact polynomials of the f32 input coordinates:
- the normal-angle limit is `n0·n1 > 0` and `(n0·n1)² ≥ cos²·|n0|²·|n1|²`
  (no `acos`, no `sqrt`);
- each sign comes from a filtered f64 evaluation with a rigorous error bound,
  falling back to an exact big-integer (dyadic) evaluation when the filter
  cannot decide. The filter uses exact edge vectors (TwoSum-verified f32
  differences), so its bound scales with the triangle, not with the
  coordinates. Fallbacks are rare (they were about 2.5 per validation before
  that change).

Not done: an optional self-intersection guard (greedy does not have one either).

## Lanes

| Lane | Status |
|---|---|
| cpu-only | `ParallelIndependentSet` on the rayon pool (this screen) |
| gpu-cpu (GPU computes, CPU continues) | not built; see below |
| gpu-only | not built; see below |

Why no GPU lane was built:
- **Exactness needs f64.** The result must equal the CPU bit for bit, and
  the costs and placements are f64 quadric evaluations. WGSL has no f64.
  The wave-2 soft-f64 kernels ([GPU_SIMPLIFY_SCREEN.md](GPU_SIMPLIFY_SCREEN.md))
  need 9.7 ms of GPU time for Medium scoring that the CPU does in 2–3 ms on
  one core.
- **The exact fallbacks are big-integer arithmetic.** They are rare, but a
  GPU lane would have to emulate them or hand them back to the host.
- **Each round changes topology.** With 25–36 rounds per call and the host
  link measured at about 3.3 GB/s (PCIe Gen1 x16), either every round makes
  a round trip, or the whole collapse (incidence edits, provenance, cluster
  parents) has to live on the GPU.
- **The CPU already has the work.** Scoring plus selection plus validation
  is about 320 ms of the 373 ms Huge call on 32 threads, and all of it needs
  exact f64.

So the measured lanes are cpu-only, against the greedy CPU strategy and
against Trueform.

## Timing (cpu-only lane)

Windows, RTX 4090 host, 32 rayon threads. Each run was taken while holding
the shared GPU benchmark lock (holds of 34–137 s); the parallel and greedy
lanes are interleaved in the same process (2 rounds, lane order reversed,
except Huge x10 and Giant). The lock does not stop other agents' CPU work
(builds were running), so absolute times are noisy. Greedy Huge measured
1.94–2.07 s here, against about 1.65 s on a quiet machine.

Inputs and settings:
- the screens' deformed sphere at ratio 0.5: Small 960, Medium 30,400,
  Huge 523,264 and Giant 2,651,904 triangles;
- the parallel lane uses the default edge-constrained placement, and also
  unconstrained placement (Trueform's placement);
- every last sample is checked equal to a fresh reference run.

Copies:
- x10 "parallel" runs the copies one after another, each on all threads.
  Trueform's adapter does the same.
- x10 "parallel-batch" runs the copies concurrently, with nested parallelism.
- x10 greedy runs the copies concurrently on 16 threads, its best throughput.

Columns:
- median is the mean of the round medians;
- p95 and p99 are the worst over the rounds;
- "first" is the one-hit cold call of round 0, after the reference call
  (the reference call is the true cold call: `references.*.cold_ms` in the
  JSON);
- "vs" columns are speedups (> 1 means faster than the reference).

| Size | Copies | Lane | median / p95 / p99 ms (one-hit first) | n | vs greedy | vs Trueform parallel |
|---|---|---|---|---|---|---|
| small | x1 | parallel, edge placement | 1.58 / 2.54 / 3.21 (first 1.79) | 400 | 0.84x | 0.66x |
| small | x1 | parallel, unconstrained | 1.60 / 2.12 / 2.44 (first 1.84) | 400 | 0.82x | 0.65x |
| small | x1 | greedy CPU (reference) | 1.32 / 1.88 / 1.97 (first 1.97) | 400 | 1.00x | 0.79x |
| small | x1 | Trueform `tf::decimated` parallel | 1.04 / 2.30 / 3.24 (first 2.51) | 200 | | |
| small | x1 | Trueform sequential | 0.70 / 0.81 / 0.88 (first 1.32) | 200 | | |
| small | x10 | parallel, edge placement | 16.18 / 24.21 / 34.83 (first 15.97) | 120 | 0.14x | 0.51x |
| small | x10 | parallel, unconstrained | 17.08 / 20.90 / 21.43 (first 17.83) | 120 | 0.14x | 0.49x |
| small | x10 | parallel-batch (copies concurrent), edge | 2.30 / 2.69 / 2.98 (first 2.87) | 120 | 1.01x | 3.62x |
| small | x10 | greedy CPU (reference) | 2.33 / 2.63 / 4.47 (first 3.57) | 120 | 1.00x | 3.56x |
| small | x10 | Trueform `tf::decimated` parallel | 8.32 / 9.38 / 9.85 (first 17.80) | 60 | | |
| small | x10 | Trueform sequential | 7.33 / 9.20 / 11.45 (first 9.08) | 60 | | |
| medium | x1 | parallel, edge placement | 50.39 / 58.01 / 77.53 (first 49.02) | 120 | 1.36x | 0.16x |
| medium | x1 | parallel, unconstrained | 48.63 / 58.67 / 68.29 (first 46.19) | 120 | 1.41x | 0.16x |
| medium | x1 | greedy CPU (reference) | 68.58 / 88.67 / 116 (first 85.87) | 120 | 1.00x | 0.12x |
| medium | x1 | Trueform `tf::decimated` parallel | 7.97 / 9.41 / 10.35 (first 9.63) | 60 | | |
| medium | x1 | Trueform sequential | 9.56 / 12.24 / 14.37 (first 10.80) | 60 | | |
| medium | x10 | parallel, edge placement | 525 / 608 / 608 (first 499) | 30 | 0.20x | 0.17x |
| medium | x10 | parallel, unconstrained | 551 / 662 / 662 (first 506) | 30 | 0.19x | 0.16x |
| medium | x10 | parallel-batch (copies concurrent), edge | 164 / 224 / 224 (first 128) | 30 | 0.72x | 0.54x |
| medium | x10 | greedy CPU (reference) | 104 / 121 / 121 (first 102) | 30 | 1.00x | 0.85x |
| medium | x10 | Trueform `tf::decimated` parallel | 88.49 / 116 / 116 (first 108) | 15 | | |
| medium | x10 | Trueform sequential | 113 / 138 / 138 (first 143) | 15 | | |
| huge | x1 | parallel, edge placement | 449 / 516 / 516 (first 432) | 16 | 4.47x | 0.32x |
| huge | x1 | parallel, unconstrained | 427 / 538 / 538 (first 423) | 30 | 4.69x | 0.34x |
| huge | x1 | greedy CPU (reference) | 2,004 / 2,187 / 2,187 (first 2,105) | 16 | 1.00x | 0.07x |
| huge | x1 | Trueform `tf::decimated` parallel | 144 / 163 / 163 (first 159) | 15 | | |
| huge | x1 | Trueform sequential | 353 / 375 / 375 (first 443) | 8 | | |
| huge | x10 | parallel, edge placement | 4,229 / 4,847 / 4,847 (first 4,054) | 4 | 0.70x | 0.35x |
| huge | x10 | parallel, unconstrained | 4,097 / 4,308 / 4,308 (first 4,075) | 4 | 0.73x | 0.36x |
| huge | x10 | parallel-batch (copies concurrent), edge | 2,925 / 2,964 / 2,964 (first 3,015) | 4 | 1.03x | 0.50x |
| huge | x10 | greedy CPU (reference) | 2,974 / 3,024 / 3,024 (first 3,063) | 4 | 1.00x | 0.49x |
| huge | x10 | Trueform `tf::decimated` parallel | 1,466 / 1,603 / 1,603 (first 1,456) | 5 | | |
| giant | x1 | parallel, edge placement | 2,064 / 2,096 / 2,096 (first 2,183) | 3 | 6.34x | 0.54x |
| giant | x1 | parallel, unconstrained | 2,273 / 2,500 / 2,500 (first 2,181) | 5 | 5.76x | 0.49x |
| giant | x1 | greedy CPU (reference) | 13,092 / 13,403 / 13,403 (first 12,911) | 3 | 1.00x | 0.08x |
| giant | x1 | Trueform `tf::decimated` parallel | 1,110 / 1,175 / 1,175 (first 979) | 5 | | |
| giant | x1 | Trueform sequential | 2,631 / 2,696 / 2,696 (first 2,629) | 3 | | |
| giant | x10 | parallel, edge placement | 23,297 / 25,942 / 25,942 (first 29,281) | 2 | 0.89x | 0.47x |
| giant | x10 | parallel-batch (copies concurrent), edge | 18,262 / 19,315 / 19,315 (first 18,278) | 2 | 1.14x | 0.59x |
| giant | x10 | greedy CPU (reference) | 20,844 / 21,414 / 21,414 (first 21,899) | 2 | 1.00x | 0.52x |
| giant | x10 | Trueform `tf::decimated` parallel | 10,863 / 10,921 / 10,921 (first 10,322) | 3 | | |

## Quality (ratio 0.5, the same deformed spheres)

Columns:
- H: symmetric Hausdorff distance, sampled at vertices and centroids;
- RMS: source-to-output RMS distance;
- dV: relative volume change;
- q: quadric-error sum, BoolCompute only.

All outputs are closed manifolds with the target triangle count.

| Size | Placement | Parallel H / RMS / dV / q | Greedy H / RMS / dV / q | Trueform H / RMS / dV |
|---|---|---|---|---|
| Small | edge | 3.25e-2 / 8.43e-3 / -3.0e-3 / 7.22e-3 | 3.31e-2 / 9.06e-3 / -3.0e-3 / 7.13e-3 | 2.33e-2 / 6.55e-3 / -1.6e-3 |
| Small | unconstrained | 2.70e-2 / 7.05e-3 / -1.9e-3 / 5.55e-3 | 2.64e-2 / 6.68e-3 / -1.6e-3 / 5.48e-3 | (same) |
| Medium | edge | 1.83e-3 / 4.12e-4 / -7.5e-5 / 1.13e-5 | 2.06e-3 / 4.17e-4 / -7.6e-5 / 1.12e-5 | 1.72e-3 / 2.64e-4 / -6.0e-5 |
| Medium | unconstrained | 1.53e-3 / 2.72e-4 / -2.5e-5 / 7.04e-6 | 1.71e-3 / 2.74e-4 / -2.8e-5 / 6.99e-6 | (same) |
| Huge | edge | 1.25e-4 / 2.71e-5 / -8.0e-6 / 3.78e-8 | 1.22e-4 / 2.74e-5 / -7.1e-6 / 3.58e-8 | 1.04e-4 / 1.63e-5 / -7.1e-6 |
| Huge | unconstrained | 1.09e-4 / 1.64e-5 / -3.0e-6 / 2.29e-8 | 9.17e-5 / 1.64e-5 / -3.1e-6 / 2.17e-8 | (same) |
| Giant | edge | 2.87e-5 / 5.41e-6 / -1.7e-6 / 1.52e-9 | 2.81e-5 / 5.47e-6 / -1.4e-6 / 1.41e-9 | 2.07e-5 / 3.23e-6 / -1.4e-6 |
| Giant | unconstrained | 2.12e-5 / 3.28e-6 / -6.2e-7 / 9.13e-10 | 1.96e-5 / 3.23e-6 / -5.9e-7 / 8.51e-10 | (same) |

**The parallel mode tracks greedy closely.**
- RMS is within -7 % to +6 %.
- Hausdorff is within -12 % to +19 % (Medium better, Huge unconstrained worse).
- The QEM error sum is 1–8 % higher. This is expected, since each round
  works from the cost order of the round's start.

**Versus Trueform, with the same unconstrained placement:**
- RMS is within 0.7 % (Huge), 1.7 % (Giant), 3.4 % (Medium) and 7.7 %
  (Small);
- Hausdorff is better on Medium (−11 %), 2.3 % worse on Giant and 4–16 %
  worse on Huge and Small;
- the volume change is 2–2.4x smaller on Medium, Huge and Giant.

The default edge-constrained placement is restricted to the edge segment,
so its RMS is 1.6x Trueform's at Medium and larger. That is a property of the
placement and is the same for greedy.

## Verdict

**Target missed except on one cell.** The target was at least 5x the CPU and
faster than Trueform.

Against greedy CPU (single call):
- Giant x1: 6.3x (edge) and 5.8x (unconstrained). This meets the target.
- Huge x1: 4.5–4.7x.
- Medium x1: 1.4x.
- Small x1: 0.84x.

Against Trueform `tf::decimated` parallel:
- 0.54x on Giant x1, 0.32–0.34x on Huge and 0.16x on Medium;
- the only win is Small x10 parallel-batch, at 3.6x. That cell measures
  concurrent copies against Trueform's adapter, which runs copies
  sequentially.

The parallel mode does beat Trueform's sequential mode on Giant (2.06 vs
2.63 s). With x10 throughput, greedy's concurrent copies are already
efficient, so the parallel strategy brings only 1.0–1.14x there (Medium
0.72x).

Why the target was missed:
- **Rounds are many.** Huge needs 36 rounds and Medium 25. A round accepts
  about 10 % of its candidates, because 1-ring-disjoint winners are sparse
  under a cost threshold that preserves quality. Raising the threshold
  fraction above 0.5 only cut Huge to 27–28 rounds. Every round
  repeats O(E) work: re-scoring copies, thresholding and the candidate sort.
- **Exact validity costs more than Trueform's checks.** On Huge at 32
  threads, validation takes 67 ms and selection (neighbourhood gathers over
  up to 8 passes) takes 129 ms, out of 373 ms.
- **Medium does not scale past 8 threads.** Its rounds are about 1.7 ms,
  so synchronization is likely the limit. 8 threads (42 ms) are as fast as
  32 (43 ms).
- **Single-thread work is 1.17x greedy's** (Huge 1.93 s vs 1.65 s). So with
  x10, where greedy already runs copies concurrently, there is little to gain.

Progress over this wave: Huge on 32 threads went from 3,484 ms (first
version, `a2a7e050`) to 373 ms in a quiet lock hold, and 420–478 ms in the
noisy campaign.

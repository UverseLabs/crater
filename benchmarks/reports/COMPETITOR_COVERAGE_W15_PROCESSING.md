# Competitor coverage, wave 15: cleanup, orientation, subdivision, repair, duplicates, split, registration, deformation, outliers, hull, level sets, slice, simplification

Measured 2026-11-16 (UTC) on the Windows host (Ryzen 9 7950X, RTX 4090 on
Vulkan, PCIe Gen1 x16 host link), Crater `origin/dev` 06097e14 plus this
branch's measurement harness. No Crater library code is changed. Development
screens, not certified competitor-matrix evidence.

The site shows each operation against the fastest of Trueform, MeshLib and
Manifold that offers it. For the thirteen features below only one of the
three had been measured on Crater's current fixtures. This report adds the
missing competitors: a measured number where the library offers a comparable
operation, and "has no such operation" with the basis where it does not.
A competitor that is faster than Crater is reported as such.

## Method

- **Fixtures.** The screens' deformed spheres: Small 482, Medium 15,202, Huge
  261,634 and Giant 1,325,954 vertices (960 / 30,400 / 523,264 / 2,651,904
  triangles), x1. The derived inputs of each screen (soup, defective,
  scrambled, duplicate cloud, moved similarity source) are written by
  `scripts/crater/w15-fixtures.rs`, whose fixture functions are copied
  verbatim from the screens; the competitor runners read these SFP1 files
  (`scripts/fixtures.sha256`). Level sets use the screen's analytic field.
- **Crater.** The existing screen of each feature from `origin/dev`
  06097e14, linked against the release library built from that commit
  (rustc 1.93.0, opt-level 3, one codegen unit, ThinLTO, panic abort). Every
  screen runs its three lanes in two orders (the second reversed), after its
  own warmup, and checks the last call of every GPU lane against the CPU
  result outside the clock. Lanes: `cpu-only` (CPU fallback, result on the
  host), `gpu-cpu` (computed on the GPU and emitted to host memory inside the
  clock), `gpu-only` (result resident on the GPU, clock stopped at the
  completion fence).
- **Competitors.** MeshLib 3.2.0.29 through its Rust crate (`meshlib`
  3.2.0-29, non-commercial evaluation licence; no MeshLib binary is committed;
  MeshLib's default oneTBB arena, 32 logical processors); Manifold at
  0d9abcd7 (reports 3.5.1; `MANIFOLD_PAR`, 16 TBB threads); Trueform 0.9.17
  from an isolated copy of the pinned source (16 TBB threads). One runner per
  library (`scripts/meshlib/ml_w15p.rs`, `scripts/manifold/mf_w15p.cpp`,
  `scripts/trueform/tf_w15p.cpp`) with one protocol: the input container and
  everything Crater also prepares outside its clock (acceleration trees of
  prepared queries, the input solid) are built before the clock where the
  library's API separates them; the first call after that setup is the
  one-hit; then at least three warm calls and 500 ms; then up to 600 timed
  calls, stopped once five samples exist and the time budget of the cell is
  used (1.2 s at Small and Medium, 1.8 s at Huge, 2.5 s at Giant). Results
  are held until the clock stops. Each library's native operation is used; no
  operation was hand-written for a competitor. `scripts/<library>/NOTES.md`
  has the native calls, the timed span and every contract difference per
  operation.
- **Same hold.** Every cell (feature x size) runs inside one hold of
  `gpu-bench.lock`: competitors (round 1) -> the Crater screen (both lane
  orders) -> the same competitors in reverse order (round 2). The already
  listed competitor runs in the same hold as the new ones. One exception:
  at Giant, Manifold's subdivision takes 6 to 9 s per call, so the two
  subdivision cells were split into one hold per competitor (holds g01 to
  g03), each still interleaved as competitor -> Crater screen -> competitor;
  Manifold there ran 2 timed calls per round instead of the usual minimum
  of 5 (after its one-hit and three warm calls), and the Crater screen 3 to 5
  samples per lane and round. The detail tables name the hold of every row.
  The hold records the 10-second CPU load gate and the free memory
  (`holds.jsonl`); other agents were building during most holds, so the gate
  values are part of the evidence. Every hold stayed under 3 minutes.
- **Statistics.** Nearest-rank quantiles. Crater: the screens print median,
  p95 and p99 per round; the tables give the mean of the two round medians and
  the larger p95 and tail. Competitors: both rounds pooled. The tail is p99
  only with at least 500 samples; otherwise it is the maximum and labelled
  `max`. Where a Crater screen prints only p99 (no max) for rounds of 100 to
  499 samples, that p99 is shown and labelled `p99 of N, screen reports no
  max`; under 100 samples a nearest-rank p99 is the maximum.
- **Agreement.** `scripts/agreement/w15-reference.rs` writes Crater's CPU
  result with the screen's options; `scripts/agreement/agree.py` compares
  every competitor dump (round 2 of the hold) with it as far as the contracts
  allow: bit-identical vertex and triangle sets where the operation is
  deterministic topology, otherwise counts, area, volume and surface
  distances. Verdicts: `identical`, `equivalent` (within the stated
  tolerance), `differs` (with the documented contract difference, or
  UNEXPLAINED).
- **x10** was not measured: the lock was shared by about ten agents and x1 at
  four sizes for sixteen tables used the available holds.


## Result at Giant x1

Crater gpu-cpu median against the fastest measured competitor operation (comparable or nearest; "for information" and wrong-result columns never count). Lead above 1 = Crater is faster.

| Feature (site row) | Fastest competitor | Competitor ms | Crater gpu-cpu ms | Lead | Verdict |
|---|---|---:|---:|---:|---|
| Mesh cleanup | MeshLib (`ml-unite`) | 102.7 | 0.7991 | 128.53x | ahead |
| Mesh cleanup (soup note) | Trueform (`tf-cleaned`) | 399.7 | 32.206 | 12.41x | ahead |
| Orientation | MeshLib (`ml-probe`) | 2071.4 | 16.435 | 126.04x | ahead |
| Midpoint subdivision | Trueform (`tf-split-edges`) | 713.9 | 45.290 | 15.76x | ahead |
| Subdivision (Loop) | Manifold (`mf-smooth-refine2`) | 7312.3 | 52.033 | 140.53x | ahead |
| Mesh repair (lean) | MeshLib (`ml-lean`) | 224.5 | 39.433 | 5.69x | ahead |
| Mesh repair (full) | MeshLib (`ml-full`) | 191.0 | 180.1 | 1.06x | ahead |
| Duplicate points | Trueform (`tf-cleaned-points`) | 29.708 | 5.822 | 5.10x | ahead |
| Plane split | Trueform (`tf-embedded`) | 17.406 | 15.233 | 1.14x | ahead |
| Similarity registration | MeshLib (`ml-icp-plane`) | 8.707 | 8.947 | 0.97x | BEHIND |
| Harmonic deformation | — | — | — | — | Giant not measured |
| Radius outliers | Trueform (`tf-self`) | 60.572 | 7.161 | 8.46x | ahead |
| Convex hull | MeshLib (`ml-hull`) | 170.0 | 36.141 | 4.70x | ahead |
| Level sets | MeshLib (`ml-marching`) | 19.366 | 6.847 | 2.83x | ahead |
| Plane slice | MeshLib (`ml-aabb`) | 0.4648 | 0.3903 | 1.19x | ahead |
| Simplification | — | — | — | — | Giant not measured |

## Every cell where a competitor is faster than Crater

Median against median in the same hold (Giant subdivision: the competitor hold and the latest Crater screen, see that section), every size and lane, every measured competitor column (status as in the feature section; "info" and "fails" columns are listed for completeness and are not competitor numbers).

| Feature | Size | Crater lane | Crater ms | Competitor (variant, status) | Competitor ms | Competitor is faster by |
|---|---|---|---:|---|---:|---:|
| Mesh cleanup | Small | gpu-cpu | 0.1470 | Trueform (`tf-cleaned`, offers) | 0.0612 | 2.40x |
| Mesh cleanup | Small | gpu-only | 0.1522 | Trueform (`tf-cleaned`, offers) | 0.0612 | 2.49x |
| Mesh cleanup (soup note) | Small | cpu-only | 0.3419 | Trueform (`tf-cleaned`, offers) | 0.1600 | 2.14x |
| Mesh cleanup (soup note) | Small | gpu-cpu | 0.2025 | Trueform (`tf-cleaned`, offers) | 0.1600 | 1.27x |
| Mesh cleanup (soup note) | Small | cpu-only | 0.3419 | MeshLib (`ml-triples`, offers) | 0.2785 | 1.23x |
| Mesh cleanup (soup note) | Medium | cpu-only | 17.188 | Trueform (`tf-cleaned`, offers) | 2.025 | 8.49x |
| Mesh cleanup (soup note) | Medium | cpu-only | 17.188 | MeshLib (`ml-triples`, offers) | 6.445 | 2.67x |
| Mesh cleanup (soup note) | Medium | cpu-only | 17.188 | MeshLib (unite variant) (`ml-unite`, fails) | 11.445 | 1.50x |
| Mesh cleanup (soup note) | Huge | cpu-only | 312.9 | Trueform (`tf-cleaned`, offers) | 40.556 | 7.72x |
| Mesh cleanup (soup note) | Huge | cpu-only | 312.9 | MeshLib (`ml-triples`, offers) | 65.199 | 4.80x |
| Mesh cleanup (soup note) | Huge | cpu-only | 312.9 | MeshLib (unite variant) (`ml-unite`, fails) | 158.6 | 1.97x |
| Mesh cleanup (soup note) | Giant | cpu-only | 2381.9 | Trueform (`tf-cleaned`, offers) | 399.7 | 5.96x |
| Mesh cleanup (soup note) | Giant | cpu-only | 2381.9 | MeshLib (`ml-triples`, offers) | 477.6 | 4.99x |
| Mesh cleanup (soup note) | Giant | cpu-only | 2381.9 | MeshLib (unite variant) (`ml-unite`, fails) | 1128.3 | 2.11x |
| Orientation | Small | gpu-cpu | 0.1341 | Trueform (`tf-positive`, fails) | 0.0629 | 2.13x |
| Orientation | Small | gpu-only | 0.1192 | Trueform (`tf-positive`, fails) | 0.0629 | 1.89x |
| Orientation | Medium | cpu-only | 2.507 | Trueform (`tf-positive`, fails) | 1.241 | 2.02x |
| Orientation | Huge | cpu-only | 56.530 | Trueform (`tf-positive`, fails) | 16.541 | 3.42x |
| Orientation | Giant | cpu-only | 325.8 | Trueform (`tf-positive`, fails) | 105.6 | 3.08x |
| Midpoint subdivision | Medium | cpu-only | 21.510 | Trueform (`tf-split-edges`, offers) | 7.628 | 2.82x |
| Midpoint subdivision | Huge | cpu-only | 363.8 | Trueform (`tf-split-edges`, offers) | 111.0 | 3.28x |
| Midpoint subdivision | Giant | cpu-only | 1846.5 | Trueform (`tf-split-edges`, offers) | 713.9 | 2.59x |
| Mesh repair (lean) | Small | gpu-cpu | 0.2959 | Trueform (`tf-cleaned-boundary`, offers) | 0.2397 | 1.23x |
| Mesh repair (lean) | Small | gpu-only | 0.2562 | Trueform (`tf-cleaned-boundary`, offers) | 0.2397 | 1.07x |
| Mesh repair (lean) | Medium | cpu-only | 6.984 | Trueform (`tf-cleaned-boundary`, offers) | 1.693 | 4.13x |
| Mesh repair (lean) | Medium | cpu-only | 6.984 | MeshLib (`ml-lean`, offers) | 5.267 | 1.33x |
| Mesh repair (lean) | Huge | cpu-only | 164.4 | Trueform (`tf-cleaned-boundary`, offers) | 30.207 | 5.44x |
| Mesh repair (lean) | Huge | cpu-only | 164.4 | MeshLib (`ml-lean`, offers) | 38.062 | 4.32x |
| Mesh repair (lean) | Giant | cpu-only | 1193.0 | Trueform (`tf-cleaned-boundary`, offers) | 235.9 | 5.06x |
| Mesh repair (lean) | Giant | cpu-only | 1193.0 | MeshLib (`ml-lean`, offers) | 224.5 | 5.31x |
| Mesh repair (full) | Small | cpu-only | 2.894 | MeshLib (`ml-full`, nearest) | 0.2588 | 11.18x |
| Mesh repair (full) | Small | gpu-cpu | 2.140 | MeshLib (`ml-full`, nearest) | 0.2588 | 8.27x |
| Mesh repair (full) | Small | cpu-only | 2.894 | Trueform (`tf-cleaned-boundary`, info) | 0.1913 | 15.13x |
| Mesh repair (full) | Small | gpu-cpu | 2.140 | Trueform (`tf-cleaned-boundary`, info) | 0.1913 | 11.19x |
| Mesh repair (full) | Medium | cpu-only | 14.671 | MeshLib (`ml-full`, nearest) | 4.704 | 3.12x |
| Mesh repair (full) | Medium | gpu-cpu | 5.847 | MeshLib (`ml-full`, nearest) | 4.704 | 1.24x |
| Mesh repair (full) | Medium | cpu-only | 14.671 | Trueform (`tf-cleaned-boundary`, info) | 1.803 | 8.14x |
| Mesh repair (full) | Medium | gpu-cpu | 5.847 | Trueform (`tf-cleaned-boundary`, info) | 1.803 | 3.24x |
| Mesh repair (full) | Huge | cpu-only | 137.6 | MeshLib (`ml-full`, nearest) | 25.687 | 5.36x |
| Mesh repair (full) | Huge | gpu-cpu | 27.154 | MeshLib (`ml-full`, nearest) | 25.687 | 1.06x |
| Mesh repair (full) | Huge | cpu-only | 137.6 | Trueform (`tf-cleaned-boundary`, info) | 27.443 | 5.01x |
| Mesh repair (full) | Giant | cpu-only | 1026.5 | MeshLib (`ml-full`, nearest) | 191.0 | 5.37x |
| Mesh repair (full) | Giant | cpu-only | 1026.5 | Trueform (`tf-cleaned-boundary`, info) | 352.3 | 2.91x |
| Duplicate points | Small | cpu-only | 0.0466 | Trueform (`tf-cleaned-points`, offers) | 0.0131 | 3.55x |
| Duplicate points | Small | gpu-cpu | 0.2737 | Trueform (`tf-cleaned-points`, offers) | 0.0131 | 20.89x |
| Duplicate points | Small | gpu-only | 0.1953 | Trueform (`tf-cleaned-points`, offers) | 0.0131 | 14.90x |
| Duplicate points | Small | gpu-cpu | 0.2737 | MeshLib (`ml-close-vertices`, offers) | 0.0531 | 5.15x |
| Duplicate points | Small | gpu-only | 0.1953 | MeshLib (`ml-close-vertices`, offers) | 0.0531 | 3.68x |
| Duplicate points | Medium | cpu-only | 1.938 | Trueform (`tf-cleaned-points`, offers) | 0.2325 | 8.34x |
| Duplicate points | Medium | gpu-cpu | 0.5123 | Trueform (`tf-cleaned-points`, offers) | 0.2325 | 2.20x |
| Duplicate points | Medium | cpu-only | 1.938 | MeshLib (`ml-close-vertices`, offers) | 0.8164 | 2.37x |
| Duplicate points | Huge | cpu-only | 38.221 | Trueform (`tf-cleaned-points`, offers) | 3.861 | 9.90x |
| Duplicate points | Huge | cpu-only | 38.221 | MeshLib (`ml-close-vertices`, offers) | 13.354 | 2.86x |
| Duplicate points | Giant | cpu-only | 268.2 | Trueform (`tf-cleaned-points`, offers) | 29.708 | 9.03x |
| Duplicate points | Giant | cpu-only | 268.2 | MeshLib (`ml-close-vertices`, offers) | 69.005 | 3.89x |
| Plane split | Small | gpu-cpu | 0.2235 | MeshLib (`ml-trim-raw`, offers) | 0.1409 | 1.59x |
| Plane split | Medium | cpu-only | 3.222 | Trueform (`tf-embedded`, offers) | 1.850 | 1.74x |
| Plane split | Medium | cpu-only | 3.222 | MeshLib (`ml-trim-raw`, offers) | 0.9781 | 3.29x |
| Plane split | Huge | cpu-only | 43.857 | Trueform (`tf-embedded`, offers) | 3.850 | 11.39x |
| Plane split | Huge | cpu-only | 43.857 | MeshLib (`ml-trim-raw`, offers) | 11.235 | 3.90x |
| Plane split | Giant | cpu-only | 301.0 | Trueform (`tf-embedded`, offers) | 17.406 | 17.29x |
| Plane split | Giant | cpu-only | 301.0 | MeshLib (`ml-trim-raw`, offers) | 62.129 | 4.85x |
| Similarity registration | Small | cpu-only | 17.142 | MeshLib (`ml-icp-plane`, offers) | 1.092 | 15.70x |
| Similarity registration | Small | gpu-cpu | 2.306 | MeshLib (`ml-icp-plane`, offers) | 1.092 | 2.11x |
| Similarity registration | Small | gpu-only | 2.293 | MeshLib (`ml-icp-plane`, offers) | 1.092 | 2.10x |
| Similarity registration | Small | cpu-only | 17.142 | Trueform (`tf-paired-fit`, info) | 0.0035 | 4897.86x |
| Similarity registration | Small | gpu-cpu | 2.306 | Trueform (`tf-paired-fit`, info) | 0.0035 | 658.79x |
| Similarity registration | Small | gpu-only | 2.293 | Trueform (`tf-paired-fit`, info) | 0.0035 | 655.21x |
| Similarity registration | Medium | cpu-only | 44.913 | MeshLib (`ml-icp-plane`, offers) | 5.363 | 8.37x |
| Similarity registration | Medium | cpu-only | 44.913 | Trueform (`tf-paired-fit`, info) | 0.0344 | 1305.60x |
| Similarity registration | Medium | gpu-cpu | 5.321 | Trueform (`tf-paired-fit`, info) | 0.0344 | 154.69x |
| Similarity registration | Medium | gpu-only | 5.323 | Trueform (`tf-paired-fit`, info) | 0.0344 | 154.75x |
| Similarity registration | Huge | cpu-only | 61.639 | MeshLib (`ml-icp-plane`, offers) | 4.859 | 12.69x |
| Similarity registration | Huge | gpu-cpu | 7.025 | MeshLib (`ml-icp-plane`, offers) | 4.859 | 1.45x |
| Similarity registration | Huge | gpu-only | 7.008 | MeshLib (`ml-icp-plane`, offers) | 4.859 | 1.44x |
| Similarity registration | Huge | cpu-only | 61.639 | Trueform (`tf-paired-fit`, info) | 0.0344 | 1791.82x |
| Similarity registration | Huge | gpu-cpu | 7.025 | Trueform (`tf-paired-fit`, info) | 0.0344 | 204.21x |
| Similarity registration | Huge | gpu-only | 7.008 | Trueform (`tf-paired-fit`, info) | 0.0344 | 203.71x |
| Similarity registration | Giant | cpu-only | 154.1 | MeshLib (`ml-icp-plane`, offers) | 8.707 | 17.70x |
| Similarity registration | Giant | gpu-cpu | 8.947 | MeshLib (`ml-icp-plane`, offers) | 8.707 | 1.03x |
| Similarity registration | Giant | gpu-only | 8.932 | MeshLib (`ml-icp-plane`, offers) | 8.707 | 1.03x |
| Similarity registration | Giant | cpu-only | 154.1 | Trueform (`tf-paired-fit`, info) | 0.0341 | 4519.84x |
| Similarity registration | Giant | gpu-cpu | 8.947 | Trueform (`tf-paired-fit`, info) | 0.0341 | 262.38x |
| Similarity registration | Giant | gpu-only | 8.932 | Trueform (`tf-paired-fit`, info) | 0.0341 | 261.94x |
| Harmonic deformation | Small | cpu-only | 0.2805 | MeshLib (prefactorized) (`ml-prepared`, info) | 0.0192 | 14.61x |
| Harmonic deformation | Small | gpu-cpu | 0.2929 | MeshLib (prefactorized) (`ml-prepared`, info) | 0.0192 | 15.26x |
| Harmonic deformation | Small | gpu-only | 0.2884 | MeshLib (prefactorized) (`ml-prepared`, info) | 0.0192 | 15.02x |
| Harmonic deformation | Medium | cpu-only | 46.540 | MeshLib (prefactorized) (`ml-prepared`, info) | 1.353 | 34.39x |
| Harmonic deformation | Medium | gpu-cpu | 9.501 | MeshLib (prefactorized) (`ml-prepared`, info) | 1.353 | 7.02x |
| Harmonic deformation | Medium | gpu-only | 8.703 | MeshLib (prefactorized) (`ml-prepared`, info) | 1.353 | 6.43x |
| Harmonic deformation | Huge | cpu-only | 4423.7 | MeshLib (prefactorized) (`ml-prepared`, info) | 80.352 | 55.05x |
| Harmonic deformation | Huge | gpu-cpu | 133.3 | MeshLib (prefactorized) (`ml-prepared`, info) | 80.352 | 1.66x |
| Harmonic deformation | Huge | gpu-only | 92.772 | MeshLib (prefactorized) (`ml-prepared`, info) | 80.352 | 1.15x |
| Radius outliers | Small | gpu-cpu | 0.1543 | MeshLib (`ml-outliers`, offers) | 0.0654 | 2.36x |
| Radius outliers | Small | gpu-only | 0.1508 | MeshLib (`ml-outliers`, offers) | 0.0654 | 2.31x |
| Radius outliers | Small | gpu-cpu | 0.1543 | Trueform (`tf-search`, nearest) | 0.0487 | 3.17x |
| Radius outliers | Small | gpu-only | 0.1508 | Trueform (`tf-search`, nearest) | 0.0487 | 3.10x |
| Radius outliers | Medium | cpu-only | 1.137 | MeshLib (`ml-outliers`, offers) | 0.8927 | 1.27x |
| Radius outliers | Medium | cpu-only | 1.137 | Trueform (`tf-self`, nearest) | 0.7396 | 1.54x |
| Radius outliers | Huge | cpu-only | 21.919 | MeshLib (`ml-outliers`, offers) | 13.819 | 1.59x |
| Radius outliers | Huge | cpu-only | 21.919 | Trueform (`tf-self`, nearest) | 8.058 | 2.72x |
| Radius outliers | Giant | cpu-only | 139.5 | MeshLib (`ml-outliers`, offers) | 80.256 | 1.74x |
| Radius outliers | Giant | cpu-only | 139.5 | Trueform (`tf-self`, nearest) | 60.572 | 2.30x |
| Convex hull | Medium | cpu-only | 2.169 | MeshLib (`ml-hull`, offers) | 1.826 | 1.19x |
| Convex hull | Medium | gpu-cpu | 3.216 | MeshLib (`ml-hull`, offers) | 1.826 | 1.76x |
| Convex hull | Medium | gpu-cpu | 3.216 | Manifold (`mf-hull`, offers) | 2.575 | 1.25x |
| Level sets | Small | cpu-only | 2.351 | MeshLib (`ml-marching`, offers) | 0.1139 | 20.64x |
| Level sets | Small | gpu-cpu | 0.5326 | MeshLib (`ml-marching`, offers) | 0.1139 | 4.68x |
| Level sets | Small | gpu-only | 0.2847 | MeshLib (`ml-marching`, offers) | 0.1139 | 2.50x |
| Level sets | Medium | cpu-only | 11.344 | MeshLib (`ml-marching`, offers) | 0.3961 | 28.64x |
| Level sets | Medium | gpu-cpu | 0.9042 | MeshLib (`ml-marching`, offers) | 0.3961 | 2.28x |
| Level sets | Huge | cpu-only | 54.437 | MeshLib (`ml-marching`, offers) | 2.308 | 23.59x |
| Level sets | Giant | cpu-only | 294.3 | MeshLib (`ml-marching`, offers) | 19.366 | 15.20x |
| Plane slice | Small | gpu-cpu | 0.1366 | MeshLib (`ml-aabb`, offers) | 0.0152 | 8.99x |
| Plane slice | Small | gpu-only | 0.1008 | MeshLib (`ml-aabb`, offers) | 0.0152 | 6.63x |
| Plane slice | Small | cpu-only | 0.0134 | Manifold (`mf-slice`, offers) | 0.0056 | 2.39x |
| Plane slice | Small | gpu-cpu | 0.1366 | Manifold (`mf-slice`, offers) | 0.0056 | 24.39x |
| Plane slice | Small | gpu-only | 0.1008 | Manifold (`mf-slice`, offers) | 0.0056 | 18.01x |
| Plane slice | Medium | cpu-only | 0.1541 | MeshLib (`ml-aabb`, offers) | 0.0462 | 3.33x |
| Plane slice | Medium | gpu-cpu | 0.1939 | MeshLib (`ml-aabb`, offers) | 0.0462 | 4.20x |
| Plane slice | Medium | gpu-only | 0.0995 | MeshLib (`ml-aabb`, offers) | 0.0462 | 2.15x |
| Plane slice | Medium | cpu-only | 0.1541 | Manifold (`mf-slice`, offers) | 0.0368 | 4.19x |
| Plane slice | Medium | gpu-cpu | 0.1939 | Manifold (`mf-slice`, offers) | 0.0368 | 5.27x |
| Plane slice | Medium | gpu-only | 0.0995 | Manifold (`mf-slice`, offers) | 0.0368 | 2.70x |
| Plane slice | Huge | cpu-only | 2.631 | Trueform (`tf-isocontours`, offers) | 0.9002 | 2.92x |
| Plane slice | Huge | cpu-only | 2.631 | MeshLib (`ml-aabb`, offers) | 0.1819 | 14.46x |
| Plane slice | Huge | gpu-cpu | 0.2722 | MeshLib (`ml-aabb`, offers) | 0.1819 | 1.50x |
| Plane slice | Huge | cpu-only | 2.631 | Manifold (`mf-slice`, offers) | 0.2143 | 12.28x |
| Plane slice | Huge | gpu-cpu | 0.2722 | Manifold (`mf-slice`, offers) | 0.2143 | 1.27x |
| Plane slice | Giant | cpu-only | 12.806 | Trueform (`tf-isocontours`, offers) | 3.452 | 3.71x |
| Plane slice | Giant | cpu-only | 12.806 | MeshLib (`ml-aabb`, offers) | 0.4648 | 27.55x |
| Plane slice | Giant | cpu-only | 12.806 | Manifold (`mf-slice`, offers) | 0.5946 | 21.54x |
| Simplification | Small | cpu-only | 1.246 | Trueform (`tf-decimated`, offers) | 0.6760 | 1.84x |
| Simplification | Small | gpu-cpu | 2.972 | Trueform (`tf-decimated`, offers) | 0.6760 | 4.40x |
| Simplification | Small | gpu-cpu | 2.972 | Manifold (`mf-simplify-tol`, nearest) | 1.382 | 2.15x |
| Simplification | Medium | cpu-only | 60.449 | Trueform (`tf-decimated`, offers) | 6.586 | 9.18x |
| Simplification | Medium | gpu-cpu | 78.156 | Trueform (`tf-decimated`, offers) | 6.586 | 11.87x |
| Simplification | Medium | cpu-only | 60.449 | Manifold (`mf-simplify-tol`, nearest) | 28.122 | 2.15x |
| Simplification | Medium | gpu-cpu | 78.156 | Manifold (`mf-simplify-tol`, nearest) | 28.122 | 2.78x |
| Simplification | Huge | cpu-only | 1770.2 | Trueform (`tf-decimated`, offers) | 101.6 | 17.42x |
| Simplification | Huge | gpu-cpu | 1710.3 | Trueform (`tf-decimated`, offers) | 101.6 | 16.83x |
| Simplification | Huge | cpu-only | 1770.2 | Manifold (`mf-simplify-tol`, nearest) | 1418.6 | 1.25x |
| Simplification | Huge | gpu-cpu | 1710.3 | Manifold (`mf-simplify-tol`, nearest) | 1418.6 | 1.21x |

# Features

## Mesh cleanup: clean input (the site row)

**Crater.** `cleanup-gpu-screen SCALE 1 N clean`: `clean_exact` (exact weld, zero-area removal, same-winding duplicate removal, compaction) of the already clean deformed sphere; cpu-only = `cleanup_mesh_geometry`, gpu-cpu = `cleanup_resident` + `download`, gpu-only = `cleanup_resident` + `wait_retain`.

**Competitors.**

- **Trueform** (offers): `tf::cleaned(polygons)` (the listed competitor). Columns: `tf-cleaned`.
- **MeshLib** (offers): `Mesh::fromPointTriples` (bit-exact `VertexIdentifier` weld + half-edge builder) + `pack`; variant `unite` = `Mesh::fromTriangles` + `uniteCloseVertices(0)` + `pack`. The faster variant is MeshLib's number. Columns: `ml-triples`, `ml-unite`.
- **Manifold** (nearest operation (contract differs)): `MeshGL::Merge()` + `Manifold(MeshGL)` + `GetMeshGL()` (the import path). Columns: `mf-import`.

Site table: medians in ms, x1. A competitor cell is the faster of its listed variants in that hold; "—" = not run at that size.

| Size x1 | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib | Manifold (nearest op) | Fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small | 0.0126 | 0.1470 | 0.1522 | 0.0612 | 0.1671 | 0.4179 | Trueform 0.42x |
| Medium | 0.4727 | 0.1407 | 0.1553 | 0.9696 | 1.329 | 12.094 | Trueform 6.89x |
| Huge | 6.111 | 0.2530 | 0.2709 | 18.768 | 21.494 | 167.3 | Trueform 74.17x |
| Giant | 30.690 | 0.7991 | 0.8749 | 160.5 | 102.7 | 1046.1 | MeshLib 128.53x |

One-hit, median, p95 and tail per lane and competitor variant (ms). Crater: two rounds (lane orders) of N samples each, median = mean of the two round medians, p95 and tail = the larger round. Competitors: both rounds pooled. "max" = fewer than 500 samples.

| Size x1 | Lane / competitor variant | one-hit | median | p95 | tail | samples | round medians |
|---|---|---:|---:|---:|---:|---:|---|
| Small | Crater cpu-only | 0.0164 | 0.0126 | 0.0161 | 0.0188 (p99) | 2 x 500 | 0.0103 / 0.0148 |
| Small | Crater gpu-only | 1.357 | 0.1522 | 0.1879 | 0.2090 (p99) | 2 x 500 | 0.1437 / 0.1606 |
| Small | Crater gpu-cpu | 0.1642 | 0.1470 | 0.1870 | 0.2108 (p99) | 2 x 500 | 0.1307 / 0.1633 |
| Small | mf-import | 1.363 | 0.4179 | 0.5479 | 0.6292 (p99) | 1200 | 0.4252 / 0.4142 |
| Small | ml-triples | 1.463 | 0.1671 | 0.2045 | 0.2478 (p99) | 1200 | 0.1690 / 0.1659 |
| Small | ml-unite | 1.098 | 0.1752 | 0.2357 | 0.3607 (p99) | 1200 | 0.1713 / 0.1797 |
| Small | tf-cleaned | 1.911 | 0.0612 | 0.0769 | 0.1046 (p99) | 1200 | 0.0595 / 0.0647 |
| Medium | Crater cpu-only | 0.4271 | 0.4727 | 1.140 | 1.277 (p99) | 2 x 500 | 0.4219 / 0.5235 |
| Medium | Crater gpu-only | 0.7381 | 0.1553 | 0.1976 | 0.2134 (p99) | 2 x 500 | 0.1411 / 0.1695 |
| Medium | Crater gpu-cpu | 0.1596 | 0.1407 | 0.1899 | 0.2273 (p99) | 2 x 500 | 0.1373 / 0.1441 |
| Medium | mf-import | 15.571 | 12.094 | 13.964 | 20.145 (max) | 191 | 12.248 / 12.067 |
| Medium | ml-triples | 5.364 | 2.178 | 2.708 | 3.128 (p99) | 1076 | 2.086 / 2.294 |
| Medium | ml-unite | 4.760 | 1.329 | 1.725 | 2.476 (p99) | 1200 | 1.302 / 1.361 |
| Medium | tf-cleaned | 3.259 | 0.9696 | 1.185 | 1.296 (p99) | 1200 | 0.9620 / 0.9801 |
| Huge | Crater cpu-only | 8.014 | 6.111 | 7.306 | 8.041 (max) | 2 x 60 | 5.861 / 6.360 |
| Huge | Crater gpu-only | 0.8346 | 0.2709 | 0.3227 | 0.4165 (max) | 2 x 60 | 0.2486 / 0.2933 |
| Huge | Crater gpu-cpu | 0.3372 | 0.2530 | 0.3110 | 0.3543 (max) | 2 x 60 | 0.2469 / 0.2592 |
| Huge | mf-import | 159.1 | 167.3 | 184.6 | 186.8 (max) | 22 | 144.4 / 171.8 |
| Huge | ml-triples | 42.808 | 34.150 | 45.097 | 51.319 (max) | 101 | 31.529 / 40.262 |
| Huge | ml-unite | 26.034 | 21.494 | 27.858 | 33.055 (max) | 162 | 22.393 / 21.171 |
| Huge | tf-cleaned | 22.698 | 18.768 | 24.416 | 30.102 (max) | 189 | 20.655 / 17.495 |
| Giant | Crater cpu-only | 38.075 | 30.690 | 41.193 | 41.193 (max) | 2 x 10 | 30.255 / 31.125 |
| Giant | Crater gpu-only | 1.411 | 0.8749 | 1.472 | 1.472 (max) | 2 x 10 | 0.8624 / 0.8874 |
| Giant | Crater gpu-cpu | 1.228 | 0.7991 | 0.9996 | 0.9996 (max) | 2 x 10 | 0.7666 / 0.8316 |
| Giant | mf-import | 812.9 | 1046.1 | 1555.5 | 1555.5 (max) | 10 | 970.2 / 1298.5 |
| Giant | ml-triples | 223.0 | 190.4 | 258.7 | 275.9 (max) | 26 | 182.6 / 225.7 |
| Giant | ml-unite | 116.7 | 102.7 | 140.4 | 142.2 (max) | 46 | 97.559 / 124.6 |
| Giant | tf-cleaned | 134.6 | 160.5 | 270.3 | 273.2 (max) | 29 | 130.9 / 220.9 |

Holds: a01: CPU gate 19.0 %; c01: CPU gate 38.1 %; pilot01: CPU gate 36.8 %.

**Contract differences and basis.**

- **MeshLib offers it** through its mesh builder. Covered: exact weld (`triples`: bit equality; `unite`: float equality, so -0 = +0), repeated-index degenerates and same-winding duplicates (the half-edge builder skips such faces), compaction. Not covered: zero-area faces with three distinct vertices stay. The expansion of the indexed input into point triples (`triples`) is outside the clock, which favours MeshLib. f32, no provenance or report.
- **Manifold has no standalone cleanup.** The nearest operation is its import: `Merge()` welds open-edge vertices within a tolerance (about 1.3e-7 here), the constructor drops repeated-index faces, compacts vertices and validates manifoldness. It does not remove zero-area faces with three distinct vertices and it rejects same-winding duplicates (see the soup table). On the clean sphere `Merge()` changes nothing; the time is the construction of Manifold's halfedge solid and collider plus the export, which is more work than a cleanup needs.
- **Trueform** `tf::cleaned`: weld by value, duplicates of either winding removed (Crater: same winding only), points returned in sorted order, no provenance.
- Output agreement (clean input): every competitor's vertex set and triangle set is bit-identical to Crater's at all four sizes.

**Output agreement with the Crater CPU reference** (`scripts/agreement/agree.py`; counts are competitor/Crater).

| Size | Competitor variant | Verdict | Numbers |
|---|---|---|---|
| Small | mf-import | identical | V 482/482 T 960/960 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 3.92e-16, volume rel diff 1.07e-15, bbox diff 0 |
| Small | ml-triples | identical | V 482/482 T 960/960 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Small | ml-unite | identical | V 482/482 T 960/960 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Small | tf-cleaned | identical | V 482/482 T 960/960 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Medium | mf-import | identical | V 15202/15202 T 30400/30400 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 2.54e-16, volume rel diff 7.79e-15, bbox diff 0 |
| Medium | ml-triples | identical | V 15202/15202 T 30400/30400 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Medium | ml-unite | identical | V 15202/15202 T 30400/30400 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Medium | tf-cleaned | identical | V 15202/15202 T 30400/30400 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Huge | mf-import | identical | V 261634/261634 T 523264/523264 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 1.18e-14, volume rel diff 1.68e-15, bbox diff 0 |
| Huge | ml-triples | identical | V 261634/261634 T 523264/523264 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Huge | ml-unite | identical | V 261634/261634 T 523264/523264 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Huge | tf-cleaned | identical | V 261634/261634 T 523264/523264 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Giant | mf-import | identical | V 1325954/1325954 T 2651904/2651904 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 3.85e-14, bbox diff 0 |
| Giant | ml-triples | identical | V 1325954/1325954 T 2651904/2651904 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Giant | ml-unite | identical | V 1325954/1325954 T 2651904/2651904 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Giant | tf-cleaned | identical | V 1325954/1325954 T 2651904/2651904 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |

## Mesh cleanup: soup input (weld, degenerate and duplicate removal all act)

**Crater.** `cleanup-gpu-screen SCALE 1 N soup`: every triangle with its own three vertices, plus a same-winding duplicate and a repeated-index degenerate for every 8th triangle; same contract and lanes as the clean row.

**Competitors.**

- **Trueform** (offers): `tf::cleaned(polygons)`. Columns: `tf-cleaned`.
- **MeshLib** (offers): `Mesh::fromPointTriples` + `pack`. Columns: `ml-triples`.
- **MeshLib (unite variant)** (runs, wrong result): `Mesh::fromTriangles` + `uniteCloseVertices(0)` + `pack`: wrong result on this input. Columns: `ml-unite`.
- **Manifold** (has no such operation): rejects the input. Columns: `mf-import`.

Site table: medians in ms, x1. A competitor cell is the faster of its listed variants in that hold; "—" = not run at that size.

| Size x1 | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib | MeshLib (unite variant) (wrong result) | Manifold (rejected) | Fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | 0.3419 | 0.2025 | 0.1361 | 0.1600 | 0.2785 | 0.6397 | rejects input | Trueform 0.79x |
| Medium | 17.188 | 0.5169 | 0.1766 | 2.025 | 6.445 | 11.445 | rejects input | Trueform 3.92x |
| Huge | 312.9 | 5.937 | 0.3374 | 40.556 | 65.199 | 158.6 | rejects input | Trueform 6.83x |
| Giant | 2381.9 | 32.206 | 2.291 | 399.7 | 477.6 | 1128.3 | rejects input | Trueform 12.41x |

One-hit, median, p95 and tail per lane and competitor variant (ms). Crater: two rounds (lane orders) of N samples each, median = mean of the two round medians, p95 and tail = the larger round. Competitors: both rounds pooled. "max" = fewer than 500 samples.

| Size x1 | Lane / competitor variant | one-hit | median | p95 | tail | samples | round medians |
|---|---|---:|---:|---:|---:|---:|---|
| Small | Crater cpu-only | 0.3362 | 0.3419 | 0.4192 | 0.5082 (p99) | 2 x 500 | 0.2765 / 0.4074 |
| Small | Crater gpu-only | 0.7004 | 0.1361 | 0.1742 | 0.1979 (p99) | 2 x 500 | 0.1292 / 0.1429 |
| Small | Crater gpu-cpu | 0.3307 | 0.2025 | 0.2450 | 0.2902 (p99) | 2 x 500 | 0.2048 / 0.2002 |
| Small | mf-import | — | — | — | — | — | failed: mf_w15p: cleanup: Manifold(MeshGL) status "Not Manifold" after Merge() (changed=true, merge pairs 2398; input 2880 vertices, 1200 triangles); rejectin |
| Small | ml-triples | 3.887 | 0.2785 | 0.4207 | 0.7572 (p99) | 1200 | 0.2974 / 0.2677 |
| Small | ml-unite | 2.018 | 0.6397 | 0.7784 | 1.085 (p99) | 1200 | 0.6453 / 0.6348 |
| Small | tf-cleaned | 2.083 | 0.1600 | 0.2352 | 0.3019 (p99) | 1200 | 0.1797 / 0.1368 |
| Medium | Crater cpu-only | 17.262 | 17.188 | 21.091 | 23.881 (p99) | 2 x 500 | 17.549 / 16.828 |
| Medium | Crater gpu-only | 1.250 | 0.1766 | 0.2482 | 0.2651 (p99) | 2 x 500 | 0.2076 / 0.1455 |
| Medium | Crater gpu-cpu | 0.7042 | 0.5169 | 0.6492 | 0.7491 (p99) | 2 x 500 | 0.4967 / 0.5371 |
| Medium | mf-import | — | — | — | — | — | failed: mf_w15p: cleanup: Manifold(MeshGL) status "Not Manifold" after Merge() (changed=true, merge pairs 75998; input 91200 vertices, 38000 triangles); rejec |
| Medium | ml-triples | 10.233 | 6.445 | 8.589 | 12.192 (max) | 359 | 6.401 / 6.640 |
| Medium | ml-unite | 14.257 | 11.445 | 12.807 | 16.620 (max) | 208 | 11.602 / 11.366 |
| Medium | tf-cleaned | 3.931 | 2.025 | 2.427 | 2.924 (p99) | 1158 | 1.953 / 2.116 |
| Huge | Crater cpu-only | 272.3 | 312.9 | 357.5 | 375.2 (max) | 2 x 30 | 311.1 / 314.7 |
| Huge | Crater gpu-only | 3.784 | 0.3374 | 0.3716 | 0.3747 (max) | 2 x 30 | 0.3168 / 0.3579 |
| Huge | Crater gpu-cpu | 5.965 | 5.937 | 7.077 | 7.346 (max) | 2 x 30 | 6.140 / 5.735 |
| Huge | mf-import | — | — | — | — | — | failed: mf_w15p: cleanup: Manifold(MeshGL) status "Not Manifold" after Merge() (changed=true, merge pairs 1308158; input 1569792 vertices, 654080 triangles);  |
| Huge | ml-triples | 95.385 | 65.199 | 75.095 | 77.326 (max) | 55 | 62.732 / 70.837 |
| Huge | ml-unite | 189.6 | 158.6 | 170.5 | 178.5 (max) | 24 | 155.5 / 161.3 |
| Huge | tf-cleaned | 41.545 | 40.556 | 49.808 | 54.564 (max) | 87 | 41.778 / 38.950 |
| Giant | Crater cpu-only | 2490.9 | 2381.9 | 2641.9 | 2641.9 (max) | 2 x 5 | 2351.0 / 2412.8 |
| Giant | Crater gpu-only | 58.688 | 2.291 | 2.329 | 2.329 (max) | 2 x 5 | 2.306 / 2.276 |
| Giant | Crater gpu-cpu | 39.527 | 32.206 | 35.397 | 35.397 (max) | 2 x 5 | 31.782 / 32.629 |
| Giant | mf-import | — | — | — | — | — | failed: mf_w15p: cleanup: Manifold(MeshGL) status "Not Manifold" after Merge() (changed=true, merge pairs 6629758; input 7955712 vertices, 3314880 triangles); |
| Giant | ml-triples | 587.3 | 477.6 | 637.0 | 637.0 (max) | 11 | 554.6 / 463.0 |
| Giant | ml-unite | 1172.5 | 1128.3 | 1205.9 | 1205.9 (max) | 10 | 1140.2 / 1086.8 |
| Giant | tf-cleaned | 597.5 | 399.7 | 810.2 | 810.2 (max) | 13 | 689.1 / 284.4 |

Holds: a01: CPU gate 19.0 %; f01: CPU gate 47.3 %; f02: CPU gate 27.0 %; pilot01: CPU gate 36.8 %.

**Contract differences and basis.**

- **Manifold rejects this input**: `Manifold(MeshGL)` returns status "Not Manifold" after `Merge()` because of the same-winding duplicate faces (plain soup and soup with degenerates import correctly; duplicates do not). There is no Manifold number for this table; that is a final answer.
- **MeshLib `unite` variant returns a wrong mesh here** (at all four sizes): the right vertex set and face count, but 2 of Crater's faces are missing and 2 other faces appear twice (4 boundary, 3 non-manifold, 2 inconsistent edges). Its timing is shown for information and is not MeshLib's number; the `triples` path is bit-identical to Crater and is.
- Output agreement: Trueform and MeshLib `triples` are bit-identical to Crater (vertex and triangle sets) at all four sizes.

**Output agreement with the Crater CPU reference** (`scripts/agreement/agree.py`; counts are competitor/Crater).

| Size | Competitor variant | Verdict | Numbers |
|---|---|---|---|
| Small | ml-triples | identical | V 482/482 T 960/960 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Small | ml-unite | differs (UNEXPLAINED) | V 482/482 T 960/960 (competitor/Crater); position set bit-identical; triangles: 958 common, 2 only competitor, 2 only Crater, 0 of those reversed (2 of the competitor-only ones are repeated copies of a triangle both have); area rel diff 0.00025, volume rel diff 0.000306, bbox diff 0; boundary edges 4/0; boundary loops 2/0; non m |
| Small | tf-cleaned | identical | V 482/482 T 960/960 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Medium | ml-triples | identical | V 15202/15202 T 30400/30400 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Medium | ml-unite | differs (UNEXPLAINED) | V 15202/15202 T 30400/30400 (competitor/Crater); position set bit-identical; triangles: 30398 common, 2 only competitor, 2 only Crater, 0 of those reversed (2 of the competitor-only ones are repeated copies of a triangle both have); area rel diff 1.97e-06, volume rel diff 1.84e-06, bbox diff 0; boundary edges 4/0; boundary loops |
| Medium | tf-cleaned | identical | V 15202/15202 T 30400/30400 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Huge | ml-triples | identical | V 261634/261634 T 523264/523264 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Huge | ml-unite | differs (UNEXPLAINED) | V 261634/261634 T 523264/523264 (competitor/Crater); position set bit-identical; triangles: 523262 common, 2 only competitor, 2 only Crater, 0 of those reversed (2 of the competitor-only ones are repeated copies of a triangle both have); area rel diff 2.09e-08, volume rel diff 1.86e-08, bbox diff 0; boundary edges 4/0; boundary  |
| Huge | tf-cleaned | identical | V 261634/261634 T 523264/523264 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Giant | ml-triples | identical | V 1325954/1325954 T 2651904/2651904 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Giant | ml-unite | differs (UNEXPLAINED) | V 1325954/1325954 T 2651904/2651904 (competitor/Crater); position set bit-identical; triangles: 2651902 common, 2 only competitor, 2 only Crater, 0 of those reversed (2 of the competitor-only ones are repeated copies of a triangle both have); area rel diff 1.83e-09, volume rel diff 1.62e-09, bbox diff 0; boundary edges 4/0; boun |
| Giant | tf-cleaned | identical | V 1325954/1325954 T 2651904/2651904 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |

## Orientation (scrambled shell)

**Crater.** `orientation-gpu-screen SCALE 1 N scrambled`: `orient_mesh`, positive orientation, default options, on the deformed sphere with about a third of its faces flipped; output = oriented faces and per-face flip provenance.

**Competitors.**

- **Trueform** (runs, wrong result): `tf::ensure_positive_orientation` (the listed competitor): the result is not consistently oriented on this fixture. Columns: `tf-positive`.
- **MeshLib** (nearest operation (contract differs)): no orientation operation; composition `fromTrianglesDuplicatingNonManifoldVertices` + `findDisorientedFaces` + `flipOrientation(edges)` + `uniteCloseVertices(0)`. Columns: `ml-probe`.

Site table: medians in ms, x1. A competitor cell is the faster of its listed variants in that hold; "—" = not run at that size.

| Size x1 | cpu-only | gpu-cpu | gpu-only | Trueform (wrong result) | MeshLib (nearest op) | Fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---:|
| Small | 0.0532 | 0.1341 | 0.1192 | 0.0629 | 1.469 | MeshLib 10.95x |
| Medium | 2.507 | 0.2171 | 0.1399 | 1.241 | 19.911 | MeshLib 91.73x |
| Huge | 56.530 | 3.361 | 0.3062 | 16.541 | 278.3 | MeshLib 82.82x |
| Giant | 325.8 | 16.435 | 1.280 | 105.6 | 2071.4 | MeshLib 126.04x |

One-hit, median, p95 and tail per lane and competitor variant (ms). Crater: two rounds (lane orders) of N samples each, median = mean of the two round medians, p95 and tail = the larger round. Competitors: both rounds pooled. "max" = fewer than 500 samples.

| Size x1 | Lane / competitor variant | one-hit | median | p95 | tail | samples | round medians |
|---|---|---:|---:|---:|---:|---:|---|
| Small | Crater gpu-only | 0.7556 | 0.1192 | 0.1685 | 0.1912 (p99) | 2 x 500 | 0.0874 / 0.1509 |
| Small | Crater gpu-cpu | 0.1401 | 0.1341 | 0.1812 | 0.2106 (p99) | 2 x 500 | 0.1051 / 0.1632 |
| Small | Crater cpu-only | 0.1138 | 0.0532 | 0.0906 | 0.1219 (p99) | 2 x 500 | 0.0525 / 0.0539 |
| Small | ml-probe | 7.519 | 1.469 | 2.101 | 2.633 (p99) | 1200 | 1.546 / 1.407 |
| Small | tf-positive | 0.4658 | 0.0629 | 0.0745 | 0.0868 (p99) | 1200 | 0.0649 / 0.0588 |
| Medium | Crater gpu-only | 3.286 | 0.1399 | 0.1873 | 0.2484 (p99) | 2 x 500 | 0.1151 / 0.1647 |
| Medium | Crater gpu-cpu | 0.2245 | 0.2171 | 0.3212 | 0.4505 (p99) | 2 x 500 | 0.1703 / 0.2638 |
| Medium | Crater cpu-only | 3.004 | 2.507 | 3.430 | 3.872 (p99) | 2 x 500 | 2.704 / 2.311 |
| Medium | ml-probe | 23.185 | 19.911 | 22.251 | 24.550 (max) | 121 | 19.934 / 19.842 |
| Medium | tf-positive | 2.363 | 1.241 | 1.581 | 1.922 (p99) | 1200 | 1.270 / 1.218 |
| Huge | Crater gpu-only | 1.061 | 0.3062 | 0.3880 | 2.859 (max) | 2 x 40 | 0.2916 / 0.3208 |
| Huge | Crater gpu-cpu | 2.186 | 3.361 | 7.344 | 7.714 (max) | 2 x 40 | 2.070 / 4.652 |
| Huge | Crater cpu-only | 45.897 | 56.530 | 63.238 | 66.541 (max) | 2 x 40 | 56.539 / 56.521 |
| Huge | ml-probe | 303.6 | 278.3 | 317.6 | 317.6 (max) | 14 | 284.4 / 276.5 |
| Huge | tf-positive | 19.195 | 16.541 | 18.197 | 21.474 (max) | 217 | 16.508 / 16.579 |
| Giant | Crater gpu-only | 6.833 | 1.280 | 1.321 | 1.321 (max) | 2 x 10 | 1.275 / 1.284 |
| Giant | Crater gpu-cpu | 11.448 | 16.435 | 22.246 | 22.246 (max) | 2 x 10 | 11.041 / 21.829 |
| Giant | Crater cpu-only | 320.9 | 325.8 | 379.4 | 379.4 (max) | 2 x 10 | 317.0 / 334.7 |
| Giant | ml-probe | 1911.6 | 2071.4 | 2189.8 | 2189.8 (max) | 10 | 2095.5 / 2063.0 |
| Giant | tf-positive | 107.5 | 105.6 | 127.0 | 132.1 (max) | 49 | 106.6 / 102.8 |

Holds: b01: CPU gate 25.8 %; c02: CPU gate 36.0 %; e01: CPU gate 79.2 %; f03: CPU gate 59.9 %.

**Contract differences and basis.**

- **MeshLib has no such operation.** Basis: `MeshTopology::flipOrientation` flips all faces or whole components; `findDisorientedFaces` only detects faces by ray parity; the plain triangle builder skips faces that conflict with already added ones, so a `Mesh` cannot even hold the scrambled input. The measured column is the closest composition of five native calls (build with duplicated non-manifold vertices, detect by rays, flip the detected faces, weld back). It needs an AABB tree and ray casts per face, which a topological orientation does not. On this fixture its output equals Crater's exactly (every winding) at all four sizes, so the number is reported as MeshLib's nearest path.
- **Trueform's call does not solve this fixture**: after `ensure_positive_orientation` the mesh still has inconsistent edges (Small 472, Medium 16,955, Huge 309,825, Giant 1,568,545) and about a third of the faces are wound opposite to Crater's result. The earlier matrix already recorded failures of this call on partially flipped shells. The timing is of an operation that returns a wrong result here and cannot count as an equivalent competitor number.
- Crater's result is checked exactly against `orient_mesh` in every lane.

**Output agreement with the Crater CPU reference** (`scripts/agreement/agree.py`; counts are competitor/Crater).

| Size | Competitor variant | Verdict | Numbers |
|---|---|---|---|
| Small | ml-probe | identical | V 482/482 T 960/960 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Small | tf-positive | differs (documented) | V 482/482 T 960/960 (competitor/Crater); position set bit-identical; triangles: 680 common, 280 only competitor, 280 only Crater, 280 of those reversed; area rel diff 0, volume rel diff 0.586, bbox diff 0; inconsistent edges 472/0 |
| Medium | ml-probe | identical | V 15202/15202 T 30400/30400 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Medium | tf-positive | differs (documented) | V 15202/15202 T 30400/30400 (competitor/Crater); position set bit-identical; triangles: 21925 common, 8475 only competitor, 8475 only Crater, 8475 of those reversed; area rel diff 0, volume rel diff 0.549, bbox diff 0; inconsistent edges 16955/0 |
| Huge | ml-probe | identical | V 261634/261634 T 523264/523264 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Huge | tf-positive | differs (documented) | V 261634/261634 T 523264/523264 (competitor/Crater); position set bit-identical; triangles: 369957 common, 153307 only competitor, 153307 only Crater, 153307 of those reversed; area rel diff 0, volume rel diff 0.585, bbox diff 0; inconsistent edges 309825/0 |
| Giant | ml-probe | identical | V 1325954/1325954 T 2651904/2651904 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0 |
| Giant | tf-positive | differs (documented) | V 1325954/1325954 T 2651904/2651904 (competitor/Crater); position set bit-identical; triangles: 1876463 common, 775441 only competitor, 775441 only Crater, 775441 of those reversed; area rel diff 0, volume rel diff 0.585, bbox diff 0; inconsistent edges 1568545/0 |

## Midpoint subdivision (one step)

**Crater.** `loop-subdivision-gpu-screen SCALE 1 N` with `CRATER_SUBDIVISION_SCHEME=midpoint`: cpu-only = `subdivide_mesh` (mesh + report), gpu-cpu = `subdivide_resident` + `download` (mesh, vertex origins, triangle provenance), gpu-only = the dispatch waited on.

**Competitors.**

- **Manifold** (offers): `Manifold::Refine(2)` + `GetMeshGL()` (the listed competitor). Columns: `mf-refine2`.
- **Trueform** (offers): `tf::half_edges` + `tf::split_edges` (every edge, one pass) + `tf::make_faces_buffer`. Columns: `tf-split-edges`.
- **MeshLib** (for information only): no such operation; `subdivideMesh` analogue for information. Columns: `ml-analog`.

Site table: medians in ms, x1. A competitor cell is the faster of its listed variants in that hold; "—" = not run at that size.

| Size x1 | cpu-only | gpu-cpu | gpu-only | Manifold | Trueform | MeshLib (info) | Fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small | 0.4946 | 0.1101 | 0.0943 | 1.773 | 1.194 | 1.743 | Trueform 10.85x |
| Medium | 21.510 | 1.369 | 0.1333 | 79.439 | 7.628 | 61.596 | Trueform 5.57x |
| Huge | 363.8 | 11.304 | 0.2832 | 1270.3 | 111.0 | — | Trueform 9.82x |
| Giant | 1846.5 | 45.290 | 1.002 | 6728.6 | 713.9 | — | Trueform 15.76x |

One-hit, median, p95 and tail per lane and competitor variant (ms). Crater: two rounds (lane orders) of N samples each, median = mean of the two round medians, p95 and tail = the larger round. Competitors: both rounds pooled. "max" = fewer than 500 samples.

| Size x1 | Lane / competitor variant | one-hit | median | p95 | tail | samples | round medians |
|---|---|---:|---:|---:|---:|---:|---|
| Small | Crater cpu-only | 0.4310 | 0.4946 | 0.6107 | 0.7272 (p99) | 2 x 500 | 0.4197 / 0.5694 |
| Small | Crater gpu-cpu | 0.3031 | 0.1101 | 0.1451 | 0.1658 (p99) | 2 x 500 | 0.0953 / 0.1249 |
| Small | Crater gpu-only | 0.0961 | 0.0943 | 0.1181 | 0.1692 (p99) | 2 x 500 | 0.0841 / 0.1044 |
| Small | mf-refine2 | 4.466 | 1.773 | 2.640 | 2.982 (p99) | 1167 | 1.696 / 1.897 |
| Small | ml-analog | 1.757 | 1.743 | 1.968 | 2.152 (p99) | 1200 | 1.741 / 1.744 |
| Small | tf-split-edges | 7.239 | 1.194 | 1.673 | 1.926 (p99) | 1200 | 1.174 / 1.230 |
| Medium | Crater cpu-only | 16.975 | 21.510 | 26.154 | 29.315 (p99 of 100, screen reports no max) | 2 x 100 | 19.796 / 23.223 |
| Medium | Crater gpu-cpu | 2.221 | 1.369 | 1.630 | 1.894 (p99 of 100, screen reports no max) | 2 x 100 | 1.319 / 1.420 |
| Medium | Crater gpu-only | 0.1697 | 0.1333 | 0.1443 | 0.1489 (p99 of 100, screen reports no max) | 2 x 100 | 0.1398 / 0.1268 |
| Medium | mf-refine2 | 75.835 | 79.439 | 92.897 | 101.9 (max) | 30 | 76.189 / 88.885 |
| Medium | ml-analog | 76.668 | 61.596 | 69.805 | 71.505 (max) | 39 | 60.332 / 62.955 |
| Medium | tf-split-edges | 13.999 | 7.628 | 9.615 | 20.528 (max) | 306 | 7.759 / 7.524 |
| Huge | Crater cpu-only | 256.5 | 363.8 | 391.4 | 395.2 (max) | 2 x 20 | 362.2 / 365.5 |
| Huge | Crater gpu-cpu | 20.803 | 11.304 | 12.928 | 13.361 (max) | 2 x 20 | 12.034 / 10.574 |
| Huge | Crater gpu-only | 2.090 | 0.2832 | 0.2985 | 0.2996 (max) | 2 x 20 | 0.2801 / 0.2862 |
| Huge | mf-refine2 | 1226.1 | 1270.3 | 1305.9 | 1305.9 (max) | 10 | 1277.3 / 1247.7 |
| Huge | tf-split-edges | 131.2 | 111.0 | 178.4 | 190.2 (max) | 31 | 117.6 / 110.1 |
| Giant | Crater cpu-only | 1710.9 | 1846.5 | 1915.4 | 1915.4 (max) | 2 x 3 | 1817.5 / 1875.5 |
| Giant | Crater gpu-cpu | 122.7 | 45.290 | 51.346 | 51.346 (max) | 2 x 3 | 49.858 / 40.723 |
| Giant | Crater gpu-only | 9.022 | 1.002 | 1.016 | 1.016 (max) | 2 x 3 | 1.013 / 0.9908 |
| Giant | mf-refine2 | 6865.5 | 6728.6 | 7386.7 | 7386.7 (max) | 4 | 6679.1 / 6817.2 |
| Giant | tf-split-edges | 668.7 | 713.9 | 774.5 | 774.5 (max) | 10 | 734.8 / 713.9 |

Holds: b01: CPU gate 25.8 %; f08: CPU gate 9.8 %; g05: CPU gate 43.0 %; pilot01: CPU gate 36.8 %.

**Contract differences and basis.**

- **Trueform has no named subdivision**, but a 1-to-4 midpoint split follows from three public calls of its remesher (half-edge build, `split_edges` over every edge once, face buffer). The half-edge build is inside the clock (Crater's GPU lanes use a prepared plan; its cpu-only lane builds its topology inside the clock too). Output: same connectivity as Crater; new vertices are f32 `p0 + (p1 - p0) * 0.5`, within 1.5e-8 of Crater's midpoints. No vertex origins or triangle provenance.
- **MeshLib has no such operation.** Basis: the only refinement is `subdivideMesh` (edge-length driven, longest edge first, with Delaunay flips); a search of the API for loop, butterfly, catmull and 1-to-4 found nothing. The analogue (`maxEdgeLen 0`, `maxEdgeSplits = E`) reaches the same counts but a different mesh (only 181 of 3,840 triangles in common at Small); it is serial and takes seconds per call from Huge up, so it was run at Small and Medium only and is not a competitor number.
- **Manifold** `Refine(2)` gives the bit-identical vertex and triangle sets (Morton-sorted order); the input solid is built outside the clock, the export to `MeshGL` inside. No provenance arrays.
- **Giant ran in two holds** because `Refine(2)` takes about 7.6 s per call there: Trueform with its own Crater screen in g02 (5 samples per lane and round), Manifold with its own Crater screen in g05 (3 per lane and round; Manifold 2 timed calls per round after its one-hit and three warm calls). The Crater numbers in the site table are from the Manifold hold when both exist, as every cell uses its latest Crater screen; the detail table names the hold of every row.

**Output agreement with the Crater CPU reference** (`scripts/agreement/agree.py`; counts are competitor/Crater).

| Size | Competitor variant | Verdict | Numbers |
|---|---|---|---|
| Small | mf-refine2 | identical | V 1922/1922 T 3840/3840 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 3.92e-16, volume rel diff 2.15e-15, bbox diff 0 |
| Small | ml-analog | differs (documented) | V 1922/1922 T 3840/3840 (competitor/Crater); positions: 1119 bit-equal, 803 only competitor, 803 only Crater; 0 mapped within 1e-06 (max 0), 803 unmapped (nearest Crater vertex up to 0.0869); Crater-only vertices up to 0.067 from a competitor vertex; triangles: 181 common, 3659 only competitor, 3659 only Crater, 0 of those rever |
| Small | tf-split-edges | equivalent (documented) | V 1922/1922 T 3840/3840 (competitor/Crater); positions: 1858 bit-equal, 64 only competitor, 64 only Crater; 64 mapped within 1e-06 (max 1.49e-08), 0 unmapped (nearest Crater vertex up to 1.49e-08); Crater-only vertices up to 1.49e-08 from a competitor vertex; triangle set identical; area rel diff 1.29e-11, volume rel diff 1.06e- |
| Medium | mf-refine2 | identical | V 60802/60802 T 121600/121600 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 2.92e-15, volume rel diff 8.42e-15, bbox diff 0 |
| Medium | ml-analog | differs (documented) | V 60802/60802 T 121600/121600 (competitor/Crater); positions: 36875 bit-equal, 23927 only competitor, 23927 only Crater; 0 mapped within 1e-06 (max 0), 23927 unmapped (nearest Crater vertex up to 0.0155); Crater-only vertices up to 0.0125 from a competitor vertex; triangles: 5874 common, 115726 only competitor, 115726 only Crate |
| Medium | tf-split-edges | equivalent (documented) | V 60802/60802 T 121600/121600 (competitor/Crater); positions: 60391 bit-equal, 411 only competitor, 411 only Crater; 411 mapped within 1e-06 (max 3.73e-09), 0 unmapped (nearest Crater vertex up to 3.73e-09); Crater-only vertices up to 3.73e-09 from a competitor vertex; triangle set identical; area rel diff 3.29e-13, volume rel d |
| Huge | mf-refine2 | identical | V 1046530/1046530 T 2093056/2093056 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 4.95e-14, volume rel diff 5.58e-14, bbox diff 0 |
| Huge | tf-split-edges | equivalent (documented) | V 1046530/1046530 T 2093056/2093056 (competitor/Crater); positions: 1044394 bit-equal, 2136 only competitor, 2136 only Crater; 2136 mapped within 1e-06 (max 9.31e-10), 0 unmapped (nearest Crater vertex up to 9.31e-10); Crater-only vertices up to 9.31e-10 from a competitor vertex; triangle set identical; area rel diff 2.42e-14, v |
| Giant | mf-refine2 | identical | V 5303810/5303810 T 10607616/10607616 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 1.27e-13, volume rel diff 3.85e-14, bbox diff 0 |
| Giant | tf-split-edges | equivalent (documented) | V 5303810/5303810 T 10607616/10607616 (competitor/Crater); positions: 5299252 bit-equal, 4558 only competitor, 4558 only Crater; 4558 mapped within 1e-06 (max 4.66e-10), 0 unmapped (nearest Crater vertex up to 4.66e-10); Crater-only vertices up to 4.66e-10 from a competitor vertex; triangle set identical; area rel diff 1.4e-13,  |

## Loop subdivision (one step)

**Crater.** `loop-subdivision-gpu-screen SCALE 1 N`: one Loop step with the default boundary and irregular rules; lanes as for midpoint.

**Competitors.**

- **Manifold** (nearest operation (contract differs)): `SmoothOut().Refine(2)` + `GetMeshGL()` (the listed proxy; not Loop). Columns: `mf-smooth-refine2`.
- **Trueform** (has no such operation): has no such operation.
- **MeshLib** (for information only): no such operation; `subdivideMesh` smooth-mode analogue for information. Columns: `ml-analog`.

Site table: medians in ms, x1. A competitor cell is the faster of its listed variants in that hold; "—" = not run at that size.

| Size x1 | cpu-only | gpu-cpu | gpu-only | Manifold (nearest op) | MeshLib (info) | Fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---:|
| Small | 0.7558 | 0.1169 | 0.1144 | 4.049 | 3.971 | Manifold 34.65x |
| Medium | 33.109 | 1.068 | 0.1578 | 79.206 | 993.6 | Manifold 74.15x |
| Huge | 617.3 | 12.275 | 0.8617 | 1186.7 | — | Manifold 96.68x |
| Giant | 2822.0 | 52.033 | 3.758 | 7312.3 | — | Manifold 140.53x |

One-hit, median, p95 and tail per lane and competitor variant (ms). Crater: two rounds (lane orders) of N samples each, median = mean of the two round medians, p95 and tail = the larger round. Competitors: both rounds pooled. "max" = fewer than 500 samples.

| Size x1 | Lane / competitor variant | one-hit | median | p95 | tail | samples | round medians |
|---|---|---:|---:|---:|---:|---:|---|
| Small | Crater cpu-only | 0.6509 | 0.7558 | 0.9640 | 1.463 (p99) | 2 x 500 | 0.6228 / 0.8888 |
| Small | Crater gpu-cpu | 0.3412 | 0.1169 | 0.1376 | 0.1917 (p99) | 2 x 500 | 0.1121 / 0.1216 |
| Small | Crater gpu-only | 0.1208 | 0.1144 | 0.1509 | 0.1808 (p99) | 2 x 500 | 0.1031 / 0.1257 |
| Small | mf-smooth-refine2 | 6.564 | 4.049 | 4.861 | 5.223 (p99) | 576 | 4.017 / 4.070 |
| Small | ml-analog | 3.735 | 3.971 | 4.582 | 5.147 (p99) | 595 | 3.959 / 4.007 |
| Medium | Crater cpu-only | 32.400 | 33.109 | 43.289 | 45.891 (p99 of 100, screen reports no max) | 2 x 100 | 29.183 / 37.035 |
| Medium | Crater gpu-cpu | 2.410 | 1.068 | 1.429 | 1.514 (p99 of 100, screen reports no max) | 2 x 100 | 1.090 / 1.046 |
| Medium | Crater gpu-only | 0.2946 | 0.1578 | 0.1804 | 0.1902 (p99 of 100, screen reports no max) | 2 x 100 | 0.1673 / 0.1482 |
| Medium | mf-smooth-refine2 | 89.081 | 79.206 | 90.031 | 90.605 (max) | 30 | 78.342 / 79.378 |
| Medium | ml-analog | 757.4 | 993.6 | 1147.7 | 1147.7 (max) | 10 | 993.8 / 993.6 |
| Huge | Crater cpu-only | 512.5 | 617.3 | 890.6 | 907.6 (max) | 2 x 20 | 794.1 / 440.6 |
| Huge | Crater gpu-cpu | 25.550 | 12.275 | 14.345 | 14.526 (max) | 2 x 20 | 13.263 / 11.287 |
| Huge | Crater gpu-only | 3.304 | 0.8617 | 0.8946 | 1.374 (max) | 2 x 20 | 0.8506 / 0.8727 |
| Huge | mf-smooth-refine2 | 1128.1 | 1186.7 | 1309.1 | 1309.1 (max) | 10 | 1301.5 / 1121.2 |
| Giant | Crater cpu-only | 3271.7 | 2822.0 | 2955.5 | 2955.5 (max) | 2 x 3 | 2946.5 / 2697.4 |
| Giant | Crater gpu-cpu | 135.9 | 52.033 | 57.686 | 57.686 (max) | 2 x 3 | 56.439 / 47.626 |
| Giant | Crater gpu-only | 5.743 | 3.758 | 3.836 | 3.836 (max) | 2 x 3 | 3.766 / 3.750 |
| Giant | mf-smooth-refine2 | 8756.3 | 7312.3 | 8542.5 | 8542.5 (max) | 4 | 8200.3 / 6533.8 |

Holds: b01: CPU gate 25.8 %; f08: CPU gate 9.8 %; g03: CPU gate 78.6 %; pilot01: CPU gate 36.8 %.

**Contract differences and basis.**

- **Trueform has no such operation.** Basis: no Loop or any smoothing subdivision in `include/trueform/` (searched subdiv, refine, loop, split, tessellat, midpoint); only the remesher's edge split used for the midpoint row.
- **MeshLib has no such operation.** Basis as for midpoint; `subdivideMesh` with `smoothMode` is MeshLib's own curvature-based placement, not the Loop stencil, with different connectivity.
- **Manifold has no Loop subdivision** either. The already listed proxy is `SmoothOut().Refine(2)`: tangent-based Bezier placement that interpolates the old vertices. Same counts as one Loop step, a different surface (area differs by 5.2 % at Small and 0.34 % at Medium; Loop moves the old vertices, Manifold does not).
- **Giant**: `SmoothOut().Refine(2)` takes 6.5 to 8.8 s per call, so this cell had a hold of its own (g03) with 2 timed Manifold calls per round (after its one-hit and three warm calls) and 3 Crater samples per lane and round.

**Output agreement with the Crater CPU reference** (`scripts/agreement/agree.py`; counts are competitor/Crater).

| Size | Competitor variant | Verdict | Numbers |
|---|---|---|---|
| Small | mf-smooth-refine2 | differs (documented) | V 1922/1922 T 3840/3840 (competitor/Crater); positions: 0 bit-equal, 1922 only competitor, 1922 only Crater; 0 mapped within 1e-06 (max 0), 1922 unmapped (nearest Crater vertex up to 0.0438); Crater-only vertices up to 0.0438 from a competitor vertex; triangles: 0 common, 3840 only competitor, 3840 only Crater, 0 of those revers |
| Small | ml-analog | differs (documented) | V 1922/1922 T 3840/3840 (competitor/Crater); positions: 0 bit-equal, 1922 only competitor, 1922 only Crater; 0 mapped within 1e-06 (max 0), 1922 unmapped (nearest Crater vertex up to 0.0722); Crater-only vertices up to 0.0667 from a competitor vertex; triangles: 0 common, 3840 only competitor, 3840 only Crater, 0 of those revers |
| Medium | mf-smooth-refine2 | differs (documented) | V 60802/60802 T 121600/121600 (competitor/Crater); positions: 0 bit-equal, 60802 only competitor, 60802 only Crater; 0 mapped within 1e-06 (max 0), 60802 unmapped (nearest Crater vertex up to 0.00514); Crater-only vertices up to 0.00514 from a competitor vertex; triangles: 0 common, 121600 only competitor, 121600 only Crater, 0  |
| Medium | ml-analog | differs (documented) | V 60802/60802 T 121600/121600 (competitor/Crater); positions: 0 bit-equal, 60802 only competitor, 60802 only Crater; 0 mapped within 1e-06 (max 0), 60802 unmapped (nearest Crater vertex up to 0.0155); Crater-only vertices up to 0.0126 from a competitor vertex; triangles: 0 common, 121600 only competitor, 121600 only Crater, 0 of |
| Huge | mf-smooth-refine2 | differs (documented) | V 1046530/1046530 T 2093056/2093056 (competitor/Crater); positions: 0 bit-equal, 1046530 only competitor, 1046530 only Crater; 0 mapped within 1e-06 (max 5.05e-07), 1046530 unmapped (nearest Crater vertex up to 0.000961, sampled 100000 of 1046530); Crater-only vertices up to 0.000668 from a competitor vertex (sampled 100000 of 1 |
| Giant | mf-smooth-refine2 | differs (documented) | V 5303810/5303810 T 10607616/10607616 (competitor/Crater); positions: 0 bit-equal, 5303810 only competitor, 5303810 only Crater; 20683 mapped within 1e-06 (max 1e-06), 5283127 unmapped (nearest Crater vertex up to 0.000874); Crater-only vertices up to 0.000711 from a competitor vertex (sampled 100000 of 5303810); triangles: 3488 |

## Mesh repair, lean

**Crater.** `repair-gpu-screen SCALE 1 N lean`: `lean_repair_mesh` with `LeanRepairOptions::trueform_equivalent` (exact weld, degenerate and any-winding duplicate removal, compaction, boundary edges and loops) on the defective sphere (split seam, 8 holes, 8 duplicates, 4 degenerates, 4 free triangles).

**Competitors.**

- **Trueform** (offers): `tf::cleaned` + `tf::make_boundary_edges` + `tf::make_boundary_paths` (the listed competitor). Columns: `tf-cleaned-boundary`.
- **MeshLib** (offers): `Mesh::fromTriangles` + `uniteCloseVertices(0)` + `findRightBoundary` + `pack`. Columns: `ml-lean`.

Site table: medians in ms, x1. A competitor cell is the faster of its listed variants in that hold; "—" = not run at that size.

| Size x1 | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib | Fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---:|
| Small | 0.1782 | 0.2959 | 0.2562 | 0.2397 | 0.3155 | Trueform 0.81x |
| Medium | 6.984 | 0.8905 | 0.4274 | 1.693 | 5.267 | Trueform 1.90x |
| Huge | 164.4 | 7.459 | 0.6453 | 30.207 | 38.062 | Trueform 4.05x |
| Giant | 1193.0 | 39.433 | 4.653 | 235.9 | 224.5 | MeshLib 5.69x |

One-hit, median, p95 and tail per lane and competitor variant (ms). Crater: two rounds (lane orders) of N samples each, median = mean of the two round medians, p95 and tail = the larger round. Competitors: both rounds pooled. "max" = fewer than 500 samples.

| Size x1 | Lane / competitor variant | one-hit | median | p95 | tail | samples | round medians |
|---|---|---:|---:|---:|---:|---:|---|
| Small | Crater cpu-only | 0.2807 | 0.1782 | 0.2179 | 0.2707 (p99) | 2 x 500 | 0.1781 / 0.1783 |
| Small | Crater gpu-only | 2.440 | 0.2562 | 0.3164 | 0.4230 (p99) | 2 x 500 | 0.2540 / 0.2585 |
| Small | Crater gpu-cpu | 0.4415 | 0.2959 | 0.3425 | 0.4151 (p99) | 2 x 500 | 0.2903 / 0.3014 |
| Small | ml-lean | 2.938 | 0.3155 | 0.4369 | 0.5832 (p99) | 1200 | 0.3285 / 0.3042 |
| Small | tf-cleaned-boundary | 2.743 | 0.2397 | 0.3406 | 0.4240 (p99) | 1200 | 0.2532 / 0.2173 |
| Medium | Crater cpu-only | 7.234 | 6.984 | 9.023 | 9.983 (p99) | 2 x 500 | 6.810 / 7.159 |
| Medium | Crater gpu-only | 3.154 | 0.4274 | 0.5222 | 0.7692 (p99) | 2 x 500 | 0.4581 / 0.3967 |
| Medium | Crater gpu-cpu | 1.616 | 0.8905 | 1.044 | 1.296 (p99) | 2 x 500 | 0.8944 / 0.8866 |
| Medium | ml-lean | 7.907 | 5.267 | 7.302 | 10.352 (max) | 439 | 5.341 / 5.220 |
| Medium | tf-cleaned-boundary | 4.474 | 1.693 | 2.052 | 2.382 (p99) | 1200 | 1.591 / 1.784 |
| Huge | Crater cpu-only | 179.9 | 164.4 | 207.6 | 211.0 (max) | 2 x 40 | 166.5 / 162.4 |
| Huge | Crater gpu-only | 17.395 | 0.6453 | 3.555 | 4.492 (max) | 2 x 40 | 0.6502 / 0.6405 |
| Huge | Crater gpu-cpu | 8.117 | 7.459 | 8.034 | 9.571 (max) | 2 x 40 | 7.424 / 7.494 |
| Huge | ml-lean | 50.308 | 38.062 | 45.736 | 52.046 (max) | 94 | 37.454 / 39.234 |
| Huge | tf-cleaned-boundary | 33.680 | 30.207 | 36.228 | 38.856 (max) | 121 | 31.066 / 28.192 |
| Giant | Crater cpu-only | 1225.3 | 1193.0 | 1381.1 | 1381.1 (max) | 2 x 10 | 1212.3 / 1173.8 |
| Giant | Crater gpu-only | 104.0 | 4.653 | 24.188 | 24.188 (max) | 2 x 10 | 4.741 / 4.565 |
| Giant | Crater gpu-cpu | 41.043 | 39.433 | 40.987 | 40.987 (max) | 2 x 10 | 39.365 / 39.501 |
| Giant | ml-lean | 321.4 | 224.5 | 246.0 | 250.5 (max) | 23 | 239.5 / 212.7 |
| Giant | tf-cleaned-boundary | 354.3 | 235.9 | 308.3 | 313.5 (max) | 22 | 270.1 / 217.0 |

Holds: a01: CPU gate 19.0 %; c02: CPU gate 36.0 %; pilot01: CPU gate 36.8 %.

**Contract differences and basis.**

- **MeshLib offers it as a composition** of four native calls: build, weld coincident vertices (distance 0, float equality), list the boundary loops, compact. Duplicates and repeated-index degenerates are dropped by the builder. No report object.
- Output agreement: Trueform and MeshLib both return the bit-identical mesh, with the same 36 boundary edges in 12 loops as Crater, at all four sizes.

**Output agreement with the Crater CPU reference** (`scripts/agreement/agree.py`; counts are competitor/Crater).

| Size | Competitor variant | Verdict | Numbers |
|---|---|---|---|
| Small | ml-lean | identical | V 494/494 T 956/956 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0; boundary edges 36/36; boundary loops 12/12 |
| Small | tf-cleaned-boundary | identical | V 494/494 T 956/956 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0; boundary edges 36/36; boundary loops 12/12 |
| Medium | ml-lean | identical | V 15214/15214 T 30396/30396 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0; boundary edges 36/36; boundary loops 12/12 |
| Medium | tf-cleaned-boundary | identical | V 15214/15214 T 30396/30396 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0; boundary edges 36/36; boundary loops 12/12 |
| Huge | ml-lean | identical | V 261646/261646 T 523260/523260 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0; boundary edges 36/36; boundary loops 12/12 |
| Huge | tf-cleaned-boundary | identical | V 261646/261646 T 523260/523260 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0; boundary edges 36/36; boundary loops 12/12 |
| Giant | ml-lean | identical | V 1325966/1325966 T 2651900/2651900 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0; boundary edges 36/36; boundary loops 12/12 |
| Giant | tf-cleaned-boundary | identical | V 1325966/1325966 T 2651900/2651900 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 0, volume rel diff 0, bbox diff 0; boundary edges 36/36; boundary loops 12/12 |

## Mesh repair, full

**Crater.** `repair-gpu-screen SCALE 1 N flat`: `repair_mesh_flat` with certified duplicate removal, exact stitching of coincident boundary loops, planar hole filling by ear clipping (at most 64 edges per hole), self-intersections disabled; mesh + flat provenance report. There is no resident (gpu-only) full-repair lane.

**Competitors.**

- **MeshLib** (nearest operation (contract differs)): `Mesh::fromTriangles` + `uniteCloseVertices(0, boundary only)` + `findRightBoundary` + `fillHoles` (loops of at most 64 edges) + `pack`. Columns: `ml-full`.
- **Trueform** (for information only): the lean composition only (listed as not equivalent): no hole filling. Columns: `tf-cleaned-boundary`.

Site table: medians in ms, x1. A competitor cell is the faster of its listed variants in that hold; "—" = not run at that size.

| Size x1 | cpu-only | gpu-cpu | gpu-only | MeshLib (nearest op) | Trueform (info) | Fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---:|
| Small | 2.894 | 2.140 | n/a | 0.2588 | 0.1913 | MeshLib 0.12x |
| Medium | 14.671 | 5.847 | n/a | 4.704 | 1.803 | MeshLib 0.80x |
| Huge | 137.6 | 27.154 | n/a | 25.687 | 27.443 | MeshLib 0.95x |
| Giant | 1026.5 | 180.1 | n/a | 191.0 | 352.3 | MeshLib 1.06x |

One-hit, median, p95 and tail per lane and competitor variant (ms). Crater: two rounds (lane orders) of N samples each, median = mean of the two round medians, p95 and tail = the larger round. Competitors: both rounds pooled. "max" = fewer than 500 samples.

| Size x1 | Lane / competitor variant | one-hit | median | p95 | tail | samples | round medians |
|---|---|---:|---:|---:|---:|---:|---|
| Small | Crater cpu-only | 2.807 | 2.894 | 3.730 | 4.274 (p99) | 2 x 500 | 2.674 / 3.114 |
| Small | Crater gpu-cpu | 15.412 | 2.140 | 2.539 | 2.896 (p99) | 2 x 500 | 2.084 / 2.195 |
| Small | ml-full | 1.514 | 0.2588 | 0.3225 | 0.4028 (p99) | 1200 | 0.2782 / 0.2452 |
| Small | tf-cleaned-boundary | 0.7522 | 0.1913 | 0.2456 | 0.2930 (p99) | 1200 | 0.2123 / 0.1674 |
| Medium | Crater cpu-only | 14.912 | 14.671 | 17.888 | 19.983 (p99 of 200, screen reports no max) | 2 x 200 | 14.221 / 15.120 |
| Medium | Crater gpu-cpu | 17.656 | 5.847 | 6.998 | 8.029 (p99 of 200, screen reports no max) | 2 x 200 | 5.985 / 5.709 |
| Medium | ml-full | 8.750 | 4.704 | 6.967 | 9.969 (max) | 479 | 4.852 / 4.631 |
| Medium | tf-cleaned-boundary | 3.831 | 1.803 | 2.409 | 3.256 (p99) | 1200 | 1.733 / 1.871 |
| Huge | Crater cpu-only | 134.8 | 137.6 | 159.3 | 159.3 (max) | 2 x 10 | 135.5 / 139.7 |
| Huge | Crater gpu-cpu | 35.576 | 27.154 | 40.442 | 40.442 (max) | 2 x 10 | 27.164 / 27.144 |
| Huge | ml-full | 42.056 | 25.687 | 28.952 | 31.909 (max) | 140 | 25.503 / 25.973 |
| Huge | tf-cleaned-boundary | 31.429 | 27.443 | 36.130 | 40.992 (max) | 129 | 30.183 / 26.002 |
| Giant | Crater cpu-only | 1117.3 | 1026.5 | 1117.3 | 1117.3 (max) | 2 x 3 | 1067.1 / 986.0 |
| Giant | Crater gpu-cpu | 431.7 | 180.1 | 241.1 | 241.1 (max) | 2 x 3 | 214.2 / 146.1 |
| Giant | ml-full | 305.7 | 191.0 | 208.1 | 215.9 (max) | 28 | 198.6 / 177.4 |
| Giant | tf-cleaned-boundary | 382.7 | 352.3 | 444.3 | 444.3 (max) | 16 | 375.0 / 331.0 |

Holds: a01: CPU gate 19.0 %; e01: CPU gate 79.2 %; f03: CPU gate 59.9 %; pilot01: CPU gate 36.8 %.

**Contract differences and basis.**

- **MeshLib offers the steps, not the contract.** Its composition stitches the seam by welding boundary vertices, then fills every boundary loop of at most 64 edges with its metric hole triangulation (not ear clipping; identical for 3-edge holes). Differences: no certified duplicate decision and no provenance report (Crater's report records every removed, stitched and filled element); MeshLib also closes the four free triangles by giving them back faces and drops the repeated-index faces, so its result is closed (0 boundary edges) where Crater's conservative repair keeps those eight triangles (12 boundary edges). Same vertex set; 4 triangles only in each result.
- **Trueform has no full repair** (no hole filling or stitching beyond the weld); its column is the lean composition, shown for reference only.

**Output agreement with the Crater CPU reference** (`scripts/agreement/agree.py`; counts are competitor/Crater).

| Size | Competitor variant | Verdict | Numbers |
|---|---|---|---|
| Small | ml-full | differs (documented) | V 494/494 T 968/968 (competitor/Crater); position set bit-identical; triangles: 964 common, 4 only competitor, 4 only Crater, 0 of those reversed; area rel diff 5.07e-05, volume rel diff 8.33e-07, bbox diff 0; boundary edges 0/12; boundary loops 0/4; non manifold edges 0/4; repeated index triangles 0/4 |
| Small | tf-cleaned-boundary | differs (documented) | V 494/494 T 956/968 (competitor/Crater); position set bit-identical; triangles: 956 common, 0 only competitor, 12 only Crater, 0 of those reversed; area rel diff 0.0086, volume rel diff 0.0084, bbox diff 0; boundary edges 36/12; boundary loops 12/4; non manifold edges 0/4; repeated index triangles 0/4 |
| Medium | ml-full | differs (documented) | V 15214/15214 T 30408/30408 (competitor/Crater); position set bit-identical; triangles: 30404 common, 4 only competitor, 4 only Crater, 0 of those reversed; area rel diff 4.46e-05, volume rel diff 1.82e-06, bbox diff 0; boundary edges 0/12; boundary loops 0/4; non manifold edges 0/4; repeated index triangles 0/4 |
| Medium | tf-cleaned-boundary | differs (documented) | V 15214/15214 T 30396/30408 (competitor/Crater); position set bit-identical; triangles: 30396 common, 0 only competitor, 12 only Crater, 0 of those reversed; area rel diff 0.000278, volume rel diff 0.000267, bbox diff 0; boundary edges 36/12; boundary loops 12/4; non manifold edges 0/4; repeated index triangles 0/4 |
| Huge | ml-full | differs (documented) | V 261646/261646 T 523272/523272 (competitor/Crater); position set bit-identical; triangles: 523268 common, 4 only competitor, 4 only Crater, 0 of those reversed; area rel diff 4.5e-05, volume rel diff 1.84e-06, bbox diff 0; boundary edges 0/12; boundary loops 0/4; non manifold edges 0/4; repeated index triangles 0/4 |
| Huge | tf-cleaned-boundary | differs (documented) | V 261646/261646 T 523260/523272 (competitor/Crater); position set bit-identical; triangles: 523260 common, 0 only competitor, 12 only Crater, 0 of those reversed; area rel diff 1.44e-05, volume rel diff 1.41e-05, bbox diff 0; boundary edges 36/12; boundary loops 12/4; non manifold edges 0/4; repeated index triangles 0/4 |
| Giant | ml-full | differs (documented) | V 1325966/1325966 T 2651912/2651912 (competitor/Crater); position set bit-identical; triangles: 2651908 common, 4 only competitor, 4 only Crater, 0 of those reversed; area rel diff 4.49e-05, volume rel diff 1.84e-06, bbox diff 0; boundary edges 0/12; boundary loops 0/4; non manifold edges 0/4; repeated index triangles 0/4 |
| Giant | tf-cleaned-boundary | differs (documented) | V 1325966/1325966 T 2651900/2651912 (competitor/Crater); position set bit-identical; triangles: 2651900 common, 0 only competitor, 12 only Crater, 0 of those reversed; area rel diff 2.99e-06, volume rel diff 3.08e-06, bbox diff 0; boundary edges 36/12; boundary loops 12/4; non manifold edges 0/4; repeated index triangles 0/4 |

## Duplicate points

**Crater.** `point-filters-gpu-screen duplicates SCALE 1 N`: `consolidate_exact_duplicates` on the vertex cloud plus every fourth point again; gpu-cpu emits the flat groups (CSR rows, source map, positions, representatives). The screen also has `gpu-cpu-remap` (source map, representatives, positions: Trueform's output), reported in the detail table.

**Competitors.**

- **Trueform** (offers): `tf::cleaned(points, tf::return_index_map)` (the listed competitor). Columns: `tf-cleaned-points`.
- **MeshLib** (offers): `findSmallestCloseVertices(points, 0)`. Columns: `ml-close-vertices`.

Site table: medians in ms, x1. A competitor cell is the faster of its listed variants in that hold; "—" = not run at that size.

| Size x1 | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib | Fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---:|
| Small | 0.0466 | 0.2737 | 0.1953 | 0.0131 | 0.0531 | Trueform 0.05x |
| Medium | 1.938 | 0.5123 | 0.2036 | 0.2325 | 0.8164 | Trueform 0.45x |
| Huge | 38.221 | 1.948 | 0.2521 | 3.861 | 13.354 | Trueform 1.98x |
| Giant | 268.2 | 5.822 | 0.5745 | 29.708 | 69.005 | Trueform 5.10x |

One-hit, median, p95 and tail per lane and competitor variant (ms). Crater: two rounds (lane orders) of N samples each, median = mean of the two round medians, p95 and tail = the larger round. Competitors: both rounds pooled. "max" = fewer than 500 samples.

| Size x1 | Lane / competitor variant | one-hit | median | p95 | tail | samples | round medians |
|---|---|---:|---:|---:|---:|---:|---|
| Small | Crater cpu-only | 0.1106 | 0.0466 | 0.0525 | 0.0584 (p99) | 2 x 500 | 0.0443 / 0.0488 |
| Small | Crater gpu-only | 2.865 | 0.1953 | 0.2342 | 0.2917 (p99) | 2 x 500 | 0.1844 / 0.2061 |
| Small | Crater gpu-cpu | 0.5466 | 0.2737 | 0.3522 | 0.4181 (p99) | 2 x 500 | 0.2720 / 0.2754 |
| Small | Crater gpu-cpu-struct | 0.3424 | 0.1936 | 0.2427 | 0.2578 (p99) | 2 x 500 | 0.1665 / 0.2207 |
| Small | Crater gpu-cpu-remap | 0.1829 | 0.1784 | 0.2172 | 0.2738 (p99) | 2 x 500 | 0.1671 / 0.1898 |
| Small | ml-close-vertices | 1.050 | 0.0531 | 0.1393 | 0.5076 (p99) | 1200 | 0.0517 / 0.0566 |
| Small | tf-cleaned-points | 0.4334 | 0.0131 | 0.0207 | 0.0285 (p99) | 1200 | 0.0123 / 0.0150 |
| Medium | Crater cpu-only | 2.532 | 1.938 | 2.145 | 2.183 (p99) | 2 x 500 | 1.790 / 2.085 |
| Medium | Crater gpu-only | 0.8786 | 0.2036 | 0.2636 | 0.2870 (p99) | 2 x 500 | 0.1616 / 0.2455 |
| Medium | Crater gpu-cpu | 0.5946 | 0.5123 | 0.6663 | 0.7743 (p99) | 2 x 500 | 0.4759 / 0.5488 |
| Medium | Crater gpu-cpu-struct | 0.6333 | 0.4622 | 0.6890 | 0.9815 (p99) | 2 x 500 | 0.4034 / 0.5209 |
| Medium | Crater gpu-cpu-remap | 0.4216 | 0.2723 | 0.3434 | 0.4290 (p99) | 2 x 500 | 0.2766 / 0.2680 |
| Medium | ml-close-vertices | 2.203 | 0.8164 | 0.9245 | 1.015 (p99) | 1200 | 0.8286 / 0.7989 |
| Medium | tf-cleaned-points | 1.429 | 0.2325 | 0.2761 | 0.3364 (p99) | 1200 | 0.2424 / 0.2130 |
| Huge | Crater cpu-only | 42.410 | 38.221 | 44.711 | 48.580 (max) | 2 x 40 | 39.171 / 37.271 |
| Huge | Crater gpu-only | 2.976 | 0.2521 | 0.3229 | 0.3414 (max) | 2 x 40 | 0.2512 / 0.2530 |
| Huge | Crater gpu-cpu | 2.656 | 1.948 | 2.240 | 2.481 (max) | 2 x 40 | 1.902 / 1.994 |
| Huge | Crater gpu-cpu-struct | 4.813 | 4.299 | 5.126 | 10.597 (max) | 2 x 40 | 4.388 / 4.210 |
| Huge | Crater gpu-cpu-remap | 1.875 | 0.9687 | 1.184 | 1.764 (max) | 2 x 40 | 0.9481 / 0.9892 |
| Huge | ml-close-vertices | 15.540 | 13.354 | 14.633 | 15.933 (max) | 270 | 13.528 / 13.004 |
| Huge | tf-cleaned-points | 5.101 | 3.861 | 4.458 | 4.781 (p99) | 928 | 3.894 / 3.801 |
| Giant | Crater cpu-only | 286.8 | 268.2 | 398.7 | 398.7 (max) | 2 x 10 | 252.6 / 283.8 |
| Giant | Crater gpu-only | 8.507 | 0.5745 | 0.6052 | 0.6052 (max) | 2 x 10 | 0.5625 / 0.5864 |
| Giant | Crater gpu-cpu | 8.386 | 5.822 | 6.936 | 6.936 (max) | 2 x 10 | 6.048 / 5.596 |
| Giant | Crater gpu-cpu-struct | 32.929 | 28.570 | 89.624 | 89.624 (max) | 2 x 10 | 29.981 / 27.159 |
| Giant | Crater gpu-cpu-remap | 18.455 | 3.307 | 8.014 | 8.014 (max) | 2 x 10 | 3.335 / 3.279 |
| Giant | ml-close-vertices | 76.904 | 69.005 | 78.718 | 88.669 (max) | 73 | 68.119 / 70.487 |
| Giant | tf-cleaned-points | 32.991 | 29.708 | 35.394 | 40.525 (max) | 170 | 30.477 / 28.689 |

Holds: b01: CPU gate 25.8 %; f02: CPU gate 27.0 %; f04: CPU gate 9.7 %.

**Contract differences and basis.**

- **MeshLib offers it**: `findSmallestCloseVertices` with distance 0 returns, per point, the smallest index of its coincident group. The AABB tree of the points is built inside the call (no prepared form in the API). Output is only that map: no compacted unique array, no group rows. Float equality (-0 = +0), not bit equality.
- **Trueform**: value equality; unique points in sorted order rather than by lowest source.
- Output agreement: both give the identical source partition; Trueform's unique point set is bit-identical.

**Output agreement with the Crater CPU reference** (`scripts/agreement/agree.py`; counts are competitor/Crater).

| Size | Competitor variant | Verdict | Numbers |
|---|---|---|---|
| Small | ml-close-vertices | identical | unique 482/482 (competitor/Crater) of 603 sources; partition identical: yes |
| Small | tf-cleaned-points | identical | unique 482/482 (competitor/Crater) of 603 sources; partition identical: yes; unique point set bit-identical: yes |
| Medium | ml-close-vertices | identical | unique 15202/15202 (competitor/Crater) of 19003 sources; partition identical: yes |
| Medium | tf-cleaned-points | identical | unique 15202/15202 (competitor/Crater) of 19003 sources; partition identical: yes; unique point set bit-identical: yes |
| Huge | ml-close-vertices | identical | unique 261634/261634 (competitor/Crater) of 327043 sources; partition identical: yes |
| Huge | tf-cleaned-points | identical | unique 261634/261634 (competitor/Crater) of 327043 sources; partition identical: yes; unique point set bit-identical: yes |
| Giant | ml-close-vertices | identical | unique 1325954/1325954 (competitor/Crater) of 1657443 sources; partition identical: yes |
| Giant | tf-cleaned-points | identical | unique 1325954/1325954 (competitor/Crater) of 1657443 sources; partition identical: yes; unique point set bit-identical: yes |

## Plane split

**Crater.** `split-gpu-screen SCALE 1 N` (plane z = 0.125): `split_mesh_by_plane`, default options; both parts as exact meshes on the host; gpu-only keeps vertex ranks, triangle classes and the active list resident.

**Competitors.**

- **Trueform** (offers): `tf::embedded_isocurves` of the plane-distance field (listed; one labelled mesh) or `tf::make_isobands` twice (two compact meshes). Columns: `tf-embedded`, `tf-isobands`.
- **MeshLib** (offers): clone + `trimWithPlane(plane, eps 0, otherPart)`; `pack` variant compacts both parts inside the clock. Columns: `ml-trim-raw`, `ml-trim-pack`.
- **Manifold** (nearest operation (contract differs)): `Manifold::SplitByPlane` + `GetMeshGL()` of both halves (capped solids). Columns: `mf-split`.

Site table: medians in ms, x1. A competitor cell is the faster of its listed variants in that hold; "—" = not run at that size.

| Size x1 | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib | Manifold (nearest op) | Fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small | 0.1243 | 0.2235 | 0.1129 | 0.6967 | 0.1409 | 1.002 | MeshLib 0.63x |
| Medium | 3.222 | 0.6296 | 0.1514 | 1.850 | 0.9781 | 15.694 | MeshLib 1.55x |
| Huge | 43.857 | 3.405 | 0.1543 | 3.850 | 11.235 | 137.9 | Trueform 1.13x |
| Giant | 301.0 | 15.233 | 0.3175 | 17.406 | 62.129 | 720.9 | Trueform 1.14x |

One-hit, median, p95 and tail per lane and competitor variant (ms). Crater: two rounds (lane orders) of N samples each, median = mean of the two round medians, p95 and tail = the larger round. Competitors: both rounds pooled. "max" = fewer than 500 samples.

| Size x1 | Lane / competitor variant | one-hit | median | p95 | tail | samples | round medians |
|---|---|---:|---:|---:|---:|---:|---|
| Small | Crater cpu-only | 0.2198 | 0.1243 | 0.2703 | 0.2843 (p99) | 2 x 500 | 0.0845 / 0.1641 |
| Small | Crater gpu-cpu | 0.9899 | 0.2235 | 0.3055 | 0.3762 (p99) | 2 x 500 | 0.2010 / 0.2459 |
| Small | Crater gpu-only | 0.1269 | 0.1129 | 0.1344 | 0.1684 (p99) | 2 x 500 | 0.1142 / 0.1115 |
| Small | mf-split | 1.879 | 1.002 | 1.323 | 1.545 (p99) | 1200 | 1.010 / 0.9973 |
| Small | ml-trim-pack | 0.3776 | 0.2808 | 0.3383 | 0.3679 (p99) | 1200 | 0.2879 / 0.2712 |
| Small | ml-trim-raw | 0.2314 | 0.1409 | 0.1746 | 0.1906 (p99) | 1200 | 0.1411 / 0.1407 |
| Small | tf-embedded | 2.585 | 0.6967 | 0.8381 | 0.9063 (p99) | 1200 | 0.6891 / 0.7074 |
| Small | tf-isobands | 3.295 | 1.534 | 1.891 | 2.050 (p99) | 1200 | 1.467 / 1.592 |
| Medium | Crater cpu-only | 4.481 | 3.222 | 5.988 | 6.177 (p99) | 2 x 500 | 2.289 / 4.154 |
| Medium | Crater gpu-cpu | 1.648 | 0.6296 | 0.9415 | 1.031 (p99) | 2 x 500 | 0.5098 / 0.7493 |
| Medium | Crater gpu-only | 0.1480 | 0.1514 | 0.1772 | 0.2521 (p99) | 2 x 500 | 0.1547 / 0.1481 |
| Medium | mf-split | 18.667 | 15.694 | 18.258 | 19.944 (max) | 148 | 16.172 / 14.935 |
| Medium | ml-trim-pack | 2.421 | 1.716 | 1.971 | 2.111 (p99) | 1200 | 1.693 / 1.751 |
| Medium | ml-trim-raw | 1.818 | 0.9781 | 1.171 | 1.325 (p99) | 1200 | 0.9945 / 0.9672 |
| Medium | tf-embedded | 3.379 | 1.850 | 2.212 | 2.482 (p99) | 1200 | 1.822 / 1.872 |
| Medium | tf-isobands | 6.595 | 3.865 | 4.635 | 5.039 (p99) | 615 | 4.195 / 3.636 |
| Huge | Crater cpu-only | 39.855 | 43.857 | 64.909 | 81.919 (max) | 2 x 40 | 38.769 / 48.945 |
| Huge | Crater gpu-cpu | 10.195 | 3.405 | 5.232 | 6.534 (max) | 2 x 40 | 3.585 / 3.225 |
| Huge | Crater gpu-only | 0.7552 | 0.1543 | 0.2020 | 0.2060 (max) | 2 x 40 | 0.1737 / 0.1349 |
| Huge | mf-split | 144.4 | 137.9 | 147.8 | 151.3 (max) | 26 | 134.6 / 143.0 |
| Huge | ml-trim-pack | 20.851 | 17.956 | 19.540 | 24.772 (max) | 201 | 18.200 / 17.689 |
| Huge | ml-trim-raw | 15.210 | 11.235 | 13.423 | 14.530 (max) | 316 | 10.745 / 11.981 |
| Huge | tf-embedded | 7.893 | 3.850 | 4.744 | 5.425 (p99) | 911 | 3.749 / 4.000 |
| Huge | tf-isobands | 14.688 | 9.961 | 12.074 | 23.981 (max) | 355 | 10.541 / 9.460 |
| Giant | Crater cpu-only | 254.8 | 301.0 | 329.5 | 329.5 (max) | 2 x 10 | 295.0 / 307.1 |
| Giant | Crater gpu-cpu | 56.999 | 15.233 | 18.835 | 18.835 (max) | 2 x 10 | 17.340 / 13.127 |
| Giant | Crater gpu-only | 5.885 | 0.3175 | 0.4635 | 0.4635 (max) | 2 x 10 | 0.3143 / 0.3206 |
| Giant | mf-split | 859.1 | 720.9 | 784.6 | 784.6 (max) | 10 | 755.1 / 720.9 |
| Giant | ml-trim-pack | 145.7 | 95.987 | 107.8 | 111.3 (max) | 54 | 98.381 / 92.023 |
| Giant | ml-trim-raw | 91.682 | 62.129 | 70.147 | 75.166 (max) | 81 | 60.595 / 63.419 |
| Giant | tf-embedded | 53.079 | 17.406 | 23.471 | 59.785 (max) | 272 | 19.140 / 16.033 |
| Giant | tf-isobands | 61.741 | 40.525 | 61.444 | 86.469 (max) | 117 | 45.600 / 38.605 |

Holds: f03: CPU gate 59.9 %; f05: CPU gate 9.6 %.

**Contract differences and basis.**

- **MeshLib offers it**: `trimWithPlane` with `otherPart` returns both sides. It cuts in place, so the clone of the input is inside the clock (`clone_ms` in the raw files shows its share). In the `raw` variant both parts still share the full point array of the cut mesh; `pack` compacts them. f32 cut points within 1.5e-8 of the plane; a different triangulation of the cut triangles; no provenance.
- **Manifold offers a different operation**: `SplitByPlane` is a Boolean against a half-space, so both halves come back closed (the cut is capped), from an f64 epsilon-valid kernel, and it needs a closed manifold input. The position sets equal Crater's bit for bit; the triangle counts differ by the caps. The input solid is built outside the clock.
- **Trueform** has no plane-split call; the listed mapping cuts the plane-distance scalar field. f32 interpolated cut points (within 7.5e-9 of the plane).
- Crater's cut vertices are exactly on the plane and its result is checked exactly against `split_mesh_by_plane`.

**Output agreement with the Crater CPU reference** (`scripts/agreement/agree.py`; counts are competitor/Crater).

| Size | Competitor variant | Verdict | Numbers |
|---|---|---|---|
| Small | mf-split | differs (documented) | below: V 369/369 T 734/644 (competitor/Crater); position set bit-identical; triangles: 580 common, 154 only competitor, 64 only Crater, 0 of those reversed; area rel diff 0.297, volume rel diff 0.0546, bbox diff 0; boundary edges 0/92; boundary loops 0/1 | above: V 297/297 T 590/500 (competitor/Crater); position set bit-identica |
| Small | ml-trim-pack | differs (documented) | below: V 369/369 T 644/644 (competitor/Crater); positions: 308 bit-equal, 61 only competitor, 61 only Crater; 61 mapped within 1e-06 (max 1.2e-07), 0 unmapped (nearest Crater vertex up to 1.2e-07); Crater-only vertices up to 1.2e-07 from a competitor vertex; triangles: 630 common, 14 only competitor, 14 only Crater, 0 of those r |
| Small | ml-trim-raw | differs (documented) | below: V 369/369 T 644/644 (competitor/Crater); positions: 308 bit-equal, 61 only competitor, 61 only Crater; 61 mapped within 1e-06 (max 1.2e-07), 0 unmapped (nearest Crater vertex up to 1.2e-07); Crater-only vertices up to 1.2e-07 from a competitor vertex; triangles: 630 common, 14 only competitor, 14 only Crater, 0 of those r |
| Small | tf-embedded | differs (documented) | below: V 369/369 T 644/644 (competitor/Crater); positions: 348 bit-equal, 21 only competitor, 21 only Crater; 21 mapped within 1e-06 (max 5.96e-08), 0 unmapped (nearest Crater vertex up to 5.96e-08); Crater-only vertices up to 5.96e-08 from a competitor vertex; triangles: 578 common, 66 only competitor, 66 only Crater, 0 of thos |
| Small | tf-isobands | differs (documented) | below: V 369/369 T 644/644 (competitor/Crater); positions: 348 bit-equal, 21 only competitor, 21 only Crater; 21 mapped within 1e-06 (max 5.96e-08), 0 unmapped (nearest Crater vertex up to 5.96e-08); Crater-only vertices up to 5.96e-08 from a competitor vertex; triangles: 578 common, 66 only competitor, 66 only Crater, 0 of thos |
| Medium | mf-split | differs (documented) | below: V 9816/9816 T 19628/19030 (competitor/Crater); position set bit-identical; triangles: 18576 common, 1052 only competitor, 454 only Crater, 0 of those reversed; area rel diff 0.298, volume rel diff 0.0554, bbox diff 0; boundary edges 0/600; boundary loops 0/1 | above: V 6586/6586 T 13168/12570 (competitor/Crater); position |
| Medium | ml-trim-pack | differs (documented) | below: V 9816/9816 T 19030/19030 (competitor/Crater); positions: 9410 bit-equal, 406 only competitor, 406 only Crater; 406 mapped within 1e-06 (max 1.33e-07), 0 unmapped (nearest Crater vertex up to 1.33e-07); Crater-only vertices up to 1.33e-07 from a competitor vertex; triangles: 18880 common, 150 only competitor, 150 only Cra |
| Medium | ml-trim-raw | differs (documented) | below: V 9816/9816 T 19030/19030 (competitor/Crater); positions: 9410 bit-equal, 406 only competitor, 406 only Crater; 406 mapped within 1e-06 (max 1.33e-07), 0 unmapped (nearest Crater vertex up to 1.33e-07); Crater-only vertices up to 1.33e-07 from a competitor vertex; triangles: 18880 common, 150 only competitor, 150 only Cra |
| Medium | tf-embedded | differs (documented) | below: V 9816/9816 T 19030/19030 (competitor/Crater); positions: 9795 bit-equal, 21 only competitor, 21 only Crater; 21 mapped within 1e-06 (max 5.96e-08), 0 unmapped (nearest Crater vertex up to 5.96e-08); Crater-only vertices up to 5.96e-08 from a competitor vertex; triangles: 18580 common, 450 only competitor, 450 only Crater |
| Medium | tf-isobands | differs (documented) | below: V 9816/9816 T 19030/19030 (competitor/Crater); positions: 9795 bit-equal, 21 only competitor, 21 only Crater; 21 mapped within 1e-06 (max 5.96e-08), 0 unmapped (nearest Crater vertex up to 5.96e-08); Crater-only vertices up to 5.96e-08 from a competitor vertex; triangles: 18580 common, 450 only competitor, 450 only Crater |
| Huge | mf-split | differs (documented) | below: V 162026/162030 T 324048/321428 (competitor/Crater); positions: 162026 bit-equal, 0 only competitor, 4 only Crater; Crater-only vertices up to 0.000455 from a competitor vertex; triangles: 319258 common, 4790 only competitor, 2170 only Crater, 0 of those reversed; area rel diff 0.298, volume rel diff 0.0554, bbox diff 0;  |
| Huge | ml-trim-pack | differs (documented) | below: V 162030/162030 T 321428/321428 (competitor/Crater); positions: 160234 bit-equal, 1796 only competitor, 1796 only Crater; 1796 mapped within 1e-06 (max 1.33e-07), 0 unmapped (nearest Crater vertex up to 1.33e-07); Crater-only vertices up to 1.33e-07 from a competitor vertex; triangles: 320950 common, 478 only competitor,  |
| Huge | ml-trim-raw | differs (documented) | below: V 162030/162030 T 321428/321428 (competitor/Crater); positions: 160234 bit-equal, 1796 only competitor, 1796 only Crater; 1796 mapped within 1e-06 (max 1.33e-07), 0 unmapped (nearest Crater vertex up to 1.33e-07); Crater-only vertices up to 1.33e-07 from a competitor vertex; triangles: 320950 common, 478 only competitor,  |
| Huge | tf-embedded | differs (documented) | below: V 162030/162030 T 321428/321428 (competitor/Crater); positions: 162009 bit-equal, 21 only competitor, 21 only Crater; 21 mapped within 1e-06 (max 5.96e-08), 0 unmapped (nearest Crater vertex up to 5.96e-08); Crater-only vertices up to 5.96e-08 from a competitor vertex; triangles: 319296 common, 2132 only competitor, 2132  |
| Huge | tf-isobands | differs (documented) | below: V 162030/162030 T 321428/321428 (competitor/Crater); positions: 162009 bit-equal, 21 only competitor, 21 only Crater; 21 mapped within 1e-06 (max 5.96e-08), 0 unmapped (nearest Crater vertex up to 5.96e-08); Crater-only vertices up to 5.96e-08 from a competitor vertex; triangles: 319296 common, 2132 only competitor, 2132  |
| Giant | mf-split | differs (documented) | below: V 814187/814230 T 1628370/1622550 (competitor/Crater); positions: 814187 bit-equal, 0 only competitor, 43 only Crater; Crater-only vertices up to 0.00151 from a competitor vertex; triangles: 1617637 common, 10733 only competitor, 4913 only Crater, 0 of those reversed; area rel diff 0.298, volume rel diff 0.0555, bbox diff |
| Giant | ml-trim-pack | differs (documented) | below: V 814230/814230 T 1622550/1622550 (competitor/Crater); positions: 810236 bit-equal, 3994 only competitor, 3994 only Crater; 3994 mapped within 1e-06 (max 1.69e-07), 0 unmapped (nearest Crater vertex up to 1.69e-07); Crater-only vertices up to 1.69e-07 from a competitor vertex; triangles: 1621484 common, 1066 only competit |
| Giant | ml-trim-raw | differs (documented) | below: V 814230/814230 T 1622550/1622550 (competitor/Crater); positions: 810236 bit-equal, 3994 only competitor, 3994 only Crater; 3994 mapped within 1e-06 (max 1.69e-07), 0 unmapped (nearest Crater vertex up to 1.69e-07); Crater-only vertices up to 1.69e-07 from a competitor vertex; triangles: 1621484 common, 1066 only competit |
| Giant | tf-embedded | differs (documented) | below: V 814230/814230 T 1622550/1622550 (competitor/Crater); positions: 814205 bit-equal, 25 only competitor, 25 only Crater; 25 mapped within 1e-06 (max 2.98e-08), 0 unmapped (nearest Crater vertex up to 2.98e-08); Crater-only vertices up to 2.98e-08 from a competitor vertex; triangles: 1617760 common, 4790 only competitor, 47 |
| Giant | tf-isobands | differs (documented) | below: V 814230/814230 T 1622550/1622550 (competitor/Crater); positions: 814205 bit-equal, 25 only competitor, 25 only Crater; 25 mapped within 1e-06 (max 2.98e-08), 0 unmapped (nearest Crater vertex up to 2.98e-08); Crater-only vertices up to 2.98e-08 from a competitor vertex; triangles: 1617760 common, 4790 only competitor, 47 |

## Similarity registration (ICP)

**Crater.** `similarity-icp-gpu-screen SCALE 1 N MAX` (MAX = all at Small, 4096 otherwise): point-to-surface proper-similarity ICP, 50 iterations, trim 0.9, Huber 0.05, certified f64 closest points; prepared target outside the clock.

**Competitors.**

- **MeshLib** (offers): `ICP(source cloud, target mesh)` with `ICPMode::RigidScale`, iteration limit 50; `point` = point-to-point (closed-form similarity), `plane` = point-to-plane. Columns: `ml-icp-point`, `ml-icp-plane`.
- **Trueform** (for information only): has no such operation; shown: the closed-form paired fit and the rigid ICP (different operations). Columns: `tf-paired-fit`, `tf-rigid-icp`.

Site table: medians in ms, x1. A competitor cell is the faster of its listed variants in that hold; "—" = not run at that size.

| Size x1 | cpu-only | gpu-cpu | gpu-only | MeshLib | Trueform (info) | Fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---:|
| Small | 17.142 | 2.306 | 2.293 | 1.092 | 0.0035 | MeshLib 0.47x |
| Medium | 44.913 | 5.321 | 5.323 | 5.363 | 0.0344 | MeshLib 1.01x |
| Huge | 61.639 | 7.025 | 7.008 | 4.859 | 0.0344 | MeshLib 0.69x |
| Giant | 154.1 | 8.947 | 8.932 | 8.707 | 0.0341 | MeshLib 0.97x |

One-hit, median, p95 and tail per lane and competitor variant (ms). Crater: two rounds (lane orders) of N samples each, median = mean of the two round medians, p95 and tail = the larger round. Competitors: both rounds pooled. "max" = fewer than 500 samples.

| Size x1 | Lane / competitor variant | one-hit | median | p95 | tail | samples | round medians |
|---|---|---:|---:|---:|---:|---:|---|
| Small | Crater cpu-only | 14.510 | 17.142 | 25.676 | 27.472 (p99 of 100, screen reports no max) | 2 x 100 | 14.712 / 19.573 |
| Small | Crater gpu-cpu | 3.086 | 2.306 | 2.355 | 2.427 (p99 of 100, screen reports no max) | 2 x 100 | 2.323 / 2.289 |
| Small | Crater gpu-only | 2.336 | 2.293 | 2.330 | 2.627 (p99 of 100, screen reports no max) | 2 x 100 | 2.303 / 2.284 |
| Small | ml-icp-plane | 1.824 | 1.092 | 1.197 | 1.308 (p99) | 1200 | 1.103 / 1.083 |
| Small | ml-icp-point | 4.186 | 3.433 | 3.779 | 4.359 (p99) | 691 | 3.378 / 3.509 |
| Small | tf-paired-fit | 0.0158 | 0.0035 | 0.0038 | 0.0040 (p99) | 1200 | 0.0036 / 0.0035 |
| Small | tf-rigid-icp | 5.518 | 5.241 | 5.563 | 6.272 (max) | 456 | 5.282 / 5.212 |
| Medium | Crater cpu-only | 40.811 | 44.913 | 47.634 | 48.812 (p99 of 100, screen reports no max) | 2 x 100 | 44.368 / 45.457 |
| Medium | Crater gpu-cpu | 18.740 | 5.321 | 5.368 | 5.452 (p99 of 100, screen reports no max) | 2 x 100 | 5.312 / 5.331 |
| Medium | Crater gpu-only | 5.311 | 5.323 | 5.351 | 5.397 (p99 of 100, screen reports no max) | 2 x 100 | 5.333 / 5.314 |
| Medium | ml-icp-plane | 5.506 | 5.363 | 6.098 | 7.114 (max) | 442 | 5.298 / 5.452 |
| Medium | ml-icp-point | 14.737 | 14.281 | 15.354 | 16.754 (max) | 168 | 14.266 / 14.281 |
| Medium | tf-paired-fit | 0.4519 | 0.0344 | 0.0408 | 0.0488 (p99) | 1200 | 0.0356 / 0.0334 |
| Medium | tf-rigid-icp | 16.069 | 14.766 | 15.243 | 15.702 (max) | 164 | 14.929 / 14.537 |
| Huge | Crater cpu-only | 53.300 | 61.639 | 68.340 | 69.905 (max) | 2 x 30 | 59.425 / 63.852 |
| Huge | Crater gpu-cpu | 8.152 | 7.025 | 7.071 | 7.564 (max) | 2 x 30 | 7.019 / 7.030 |
| Huge | Crater gpu-only | 7.033 | 7.008 | 7.036 | 7.424 (max) | 2 x 30 | 7.005 / 7.011 |
| Huge | ml-icp-plane | 5.678 | 4.859 | 5.470 | 5.846 (p99) | 735 | 4.913 / 4.803 |
| Huge | ml-icp-point | 19.821 | 19.428 | 21.367 | 24.297 (max) | 185 | 19.480 / 19.245 |
| Huge | tf-paired-fit | 0.4921 | 0.0344 | 0.0386 | 0.0442 (p99) | 1200 | 0.0346 / 0.0343 |
| Huge | tf-rigid-icp | 33.316 | 32.729 | 34.008 | 34.979 (max) | 110 | 32.674 / 32.814 |
| Giant | Crater cpu-only | 140.7 | 154.1 | 173.0 | 173.0 (max) | 2 x 10 | 157.5 / 150.7 |
| Giant | Crater gpu-cpu | 42.336 | 8.947 | 8.986 | 8.986 (max) | 2 x 10 | 8.946 / 8.949 |
| Giant | Crater gpu-only | 8.918 | 8.932 | 8.981 | 8.981 (max) | 2 x 10 | 8.933 / 8.931 |
| Giant | ml-icp-plane | 9.613 | 8.707 | 10.695 | 11.920 (p99) | 558 | 9.419 / 8.415 |
| Giant | ml-icp-point | 39.579 | 38.418 | 46.632 | 52.324 (max) | 128 | 37.611 / 40.471 |
| Giant | tf-paired-fit | 0.5447 | 0.0341 | 0.0395 | 0.0474 (p99) | 1200 | 0.0337 / 0.0345 |
| Giant | tf-rigid-icp | 107.4 | 102.9 | 131.7 | 136.0 (max) | 48 | 104.1 / 102.0 |

Holds: f04: CPU gate 9.7 %; f05: CPU gate 9.6 %; f07: CPU gate 9.7 %.

**Contract differences and basis.**

- **MeshLib offers it**: its ICP has a rigid-plus-uniform-scale mode against a mesh target. The target AABB tree is outside the clock; ICP construction, pairing and the solve are inside. Same evenly sampled source indices as Crater. Differences: MeshLib's default pair rejection (distance threshold, 3 x RMS far-pair factor, boundary targets ignored) instead of trim 0.9 + Huber 0.05; it stops after 3 non-improving iterations instead of running the 50 iterations Crater's screen runs to `MaximumIterations`; f32 closest points, not certified.
- **Trueform has no such operation.** Basis: `tf::fit_icp_alignment` / `fit_knn_alignment` are rigid only and take a point-set target, not a triangle surface; `tf::fit_similarity_alignment` is a closed-form fit over known pairs and no ICP uses it. Shown for information: the paired fit over the known correspondences (one solve; the pairs are given to it) and the rigid ICP (cannot recover the 1.08 scale: RMS 0.08 to 0.11). Neither is a competitor number.
- Accuracy against the known correspondence (RMS, Small / Medium): Crater 3.78e-3 / 2.70e-3 at its 50-iteration limit (recovered scale 0.925701 / 0.925907, true 0.925926), MeshLib point-to-point 1.13e-3 / 5.7e-4, MeshLib point-to-plane 6.3e-8 / 6.8e-8. Transforms differ by up to 4.3e-3 per entry: beyond the screen's own 1e-4 tolerance, as expected from the different robust policies.

**Output agreement with the Crater CPU reference** (`scripts/agreement/agree.py`; counts are competitor/Crater).

| Size | Competitor variant | Verdict | Numbers |
|---|---|---|---|
| Small | ml-icp-plane | differs (documented) | max |entry diff| 0.00429; scale competitor 0.9259258 Crater 0.925701 (truth 0.9259259); RMS to the known correspondence competitor 6.29e-08 Crater 0.00378 (max 1.69e-07 / 0.00568); Crater 50 iterations, MaximumIterations |
| Small | ml-icp-point | differs (documented) | max |entry diff| 0.00306; scale competitor 0.9257991 Crater 0.925701 (truth 0.9259259); RMS to the known correspondence competitor 0.00113 Crater 0.00378 (max 0.00164 / 0.00568); Crater 50 iterations, MaximumIterations |
| Small | tf-paired-fit | differs (documented) | max |entry diff| 0.00429; scale competitor 0.9259259 Crater 0.925701 (truth 0.9259259); RMS to the known correspondence competitor 5.48e-08 Crater 0.00378 (max 1.65e-07 / 0.00568); Crater 50 iterations, MaximumIterations |
| Small | tf-rigid-icp | differs (documented) | max |entry diff| 0.0742; scale competitor 0.9999975 Crater 0.925701 (truth 0.9259259); RMS to the known correspondence competitor 0.0807 Crater 0.00378 (max 0.0982 / 0.00568); Crater 50 iterations, MaximumIterations |
| Medium | ml-icp-plane | differs (documented) | max |entry diff| 0.0032; scale competitor 0.9259258 Crater 0.9259068 (truth 0.9259259); RMS to the known correspondence competitor 6.84e-08 Crater 0.0027 (max 2.31e-07 / 0.00408); Crater 50 iterations, MaximumIterations |
| Medium | ml-icp-point | differs (documented) | max |entry diff| 0.00263; scale competitor 0.9259131 Crater 0.9259068 (truth 0.9259259); RMS to the known correspondence competitor 0.000573 Crater 0.0027 (max 0.000828 / 0.00408); Crater 50 iterations, MaximumIterations |
| Medium | tf-paired-fit | differs (documented) | max |entry diff| 0.0032; scale competitor 0.9259258 Crater 0.9259068 (truth 0.9259259); RMS to the known correspondence competitor 5.65e-08 Crater 0.0027 (max 1.96e-07 / 0.00408); Crater 50 iterations, MaximumIterations |
| Medium | tf-rigid-icp | differs (documented) | max |entry diff| 0.0771; scale competitor 1 Crater 0.9259068 (truth 0.9259259); RMS to the known correspondence competitor 0.111 Crater 0.0027 (max 0.167 / 0.00408); Crater 50 iterations, MaximumIterations |

## Harmonic deformation

**Crater.** `deformation-gpu-screen SCALE 1 N`: `PreparedMeshDeformation` (prepared once per mesh, outside the clock), uniform weights, conjugate gradient, at most 1024 iterations, relative tolerance 1e-10; cpu-only = serial f64 CG, gpu-cpu = double-f32 CG on the GPU with the result on the host.

**Competitors.**

- **MeshLib** (offers): `Laplacian` (unit edge weights, unit vertex mass): `init` + `fixVertex` + `apply`, all inside the clock. Columns: `ml-fresh`.
- **MeshLib (prefactorized)** (for information only): the same with `init` and `updateSolver` (the factorization for this handle set) before the clock. Columns: `ml-prepared`.
- **Trueform** (has no such operation): has no such operation.

Site table: medians in ms, x1. A competitor cell is the faster of its listed variants in that hold; "—" = not run at that size.

| Size x1 | cpu-only | gpu-cpu | gpu-only | MeshLib | MeshLib (prefactorized) (info) | Fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---:|
| Small | 0.2805 | 0.2929 | 0.2884 | 0.5186 | 0.0192 | MeshLib 1.77x |
| Medium | 46.540 | 9.501 | 8.703 | 52.860 | 1.353 | MeshLib 5.56x |
| Huge | 4423.7 | 133.3 | 92.772 | rejects input | 80.352 | — |

One-hit, median, p95 and tail per lane and competitor variant (ms). Crater: two rounds (lane orders) of N samples each, median = mean of the two round medians, p95 and tail = the larger round. Competitors: both rounds pooled. "max" = fewer than 500 samples.

| Size x1 | Lane / competitor variant | one-hit | median | p95 | tail | samples | round medians |
|---|---|---:|---:|---:|---:|---:|---|
| Small | Crater cpu-only | 0.2885 | 0.2805 | 0.3893 | 0.4097 (p99 of 200, screen reports no max) | 2 x 200 | 0.2799 / 0.2812 |
| Small | Crater gpu-cpu | 0.3150 | 0.2929 | 0.4574 | 0.4628 (p99 of 200, screen reports no max) | 2 x 200 | 0.2937 / 0.2921 |
| Small | Crater gpu-only | 0.2928 | 0.2884 | 0.2969 | 0.3425 (p99 of 200, screen reports no max) | 2 x 200 | 0.2884 / 0.2884 |
| Small | ml-fresh | 0.6807 | 0.5186 | 0.6226 | 0.7005 (p99) | 1200 | 0.5356 / 0.5040 |
| Small | ml-prepared | 0.0359 | 0.0192 | 0.0216 | 0.0251 (p99) | 1200 | 0.0192 / 0.0192 |
| Medium | Crater cpu-only | 40.763 | 46.540 | 67.223 | 68.723 (max) | 2 x 50 | 40.899 / 52.181 |
| Medium | Crater gpu-cpu | 25.243 | 9.501 | 12.301 | 12.523 (max) | 2 x 50 | 10.703 / 8.299 |
| Medium | Crater gpu-only | 7.904 | 8.703 | 9.875 | 9.920 (max) | 2 x 50 | 8.931 / 8.476 |
| Medium | ml-fresh | 53.666 | 52.860 | 56.391 | 57.015 (max) | 46 | 51.913 / 54.659 |
| Medium | ml-prepared | 2.144 | 1.353 | 1.946 | 2.145 (p99) | 1200 | 1.315 / 1.400 |
| Huge | Crater cpu-only | 4571.8 | 4423.7 | 4767.1 | 4767.1 (max) | 2 x 3 | 4319.4 / 4528.0 |
| Huge | Crater gpu-cpu | 219.5 | 133.3 | 160.1 | 160.1 (max) | 2 x 3 | 147.8 / 118.9 |
| Huge | Crater gpu-only | 92.993 | 92.772 | 101.8 | 101.8 (max) | 2 x 3 | 85.303 / 100.2 |
| Huge | ml-fresh | — | — | — | — | — | failed:  |
| Huge | ml-prepared | 79.941 | 80.352 | 103.4 | 107.5 (max) | 45 | 78.741 / 85.073 |

Holds: f06: CPU gate 9.6 %; f07: CPU gate 9.7 %; f08: CPU gate 9.8 %.

**Contract differences and basis.**

- **MeshLib offers it**: `MR::Laplacian` solves the same uniform-weight system with a direct sparse LDLT factorization (not CG). Its preparation depends on which vertices are free, so the like-for-like span (`fresh`) includes the factorization; Crater's preparation is per mesh only. The `prepared` variant factorizes for this exact handle set before the clock and times only the back-substitution: more than Crater prepares, shown as the bound most favourable to MeshLib and not as its number.
- **Trueform has no such operation.** Basis: no hit for deform, harmonic, arap, bilaplac, biharmonic in `include/trueform/`; `laplac` finds only smoothing, `solve` only a dense least-squares helper; there is no sparse solver and no constraint concept.
- Output agreement: MeshLib's positions equal Crater's within 1.19e-7 per coordinate (93 % of the vertices bit-equal at Small, 91 % at Medium); handle error 0 on both sides.

**Output agreement with the Crater CPU reference** (`scripts/agreement/agree.py`; counts are competitor/Crater).

| Size | Competitor variant | Verdict | Numbers |
|---|---|---|---|
| Small | ml-fresh | equivalent (documented) | 482 vertices, 176 handles; max |component diff| 1.19e-07, max Euclidean 1.19e-07, RMS 9.79e-09, 449 positions bit-equal; handle error competitor 0 Crater 0; Crater CG 57 iterations, converged True |
| Small | ml-prepared | equivalent (documented) | 482 vertices, 176 handles; max |component diff| 1.19e-07, max Euclidean 1.19e-07, RMS 9.79e-09, 449 positions bit-equal; handle error competitor 0 Crater 0; Crater CG 57 iterations, converged True |
| Medium | ml-fresh | equivalent (documented) | 15202 vertices, 5924 handles; max |component diff| 1.19e-07, max Euclidean 1.19e-07, RMS 1.11e-08, 13852 positions bit-equal; handle error competitor 0 Crater 0; Crater CG 295 iterations, converged True |
| Medium | ml-prepared | equivalent (documented) | 15202 vertices, 5924 handles; max |component diff| 1.19e-07, max Euclidean 1.19e-07, RMS 1.11e-08, 13852 positions bit-equal; handle error competitor 0 Crater 0; Crater CG 295 iterations, converged True |

## Radius outliers (neighbour counts)

**Crater.** `radius-gpu-screen SCALE 1 N`: neighbour counts within 2.5 average spacings for every point (outlier: fewer than 4), exact; prepared grid outside the clock.

**Competitors.**

- **MeshLib** (offers): `OutliersDetector` prepare + find (WeaklyConnected, max neighbours 3); cloud AABB tree before the clock. Columns: `ml-outliers`.
- **Trueform** (nearest operation (contract differs)): no outlier filter; native radius query (`tf::search` per point, or one `tf::search_self` pass) with the counting in adapter code. Columns: `tf-search`, `tf-self`.

Site table: medians in ms, x1. A competitor cell is the faster of its listed variants in that hold; "—" = not run at that size.

| Size x1 | cpu-only | gpu-cpu | gpu-only | MeshLib | Trueform (nearest op) | Fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---:|
| Small | 0.0456 | 0.1543 | 0.1508 | 0.0654 | 0.0487 | Trueform 0.32x |
| Medium | 1.137 | 0.2928 | 0.2630 | 0.8927 | 0.7396 | Trueform 2.53x |
| Huge | 21.919 | 1.756 | 1.159 | 13.819 | 8.058 | Trueform 4.59x |
| Giant | 139.5 | 7.161 | 4.189 | 80.256 | 60.572 | Trueform 8.46x |

One-hit, median, p95 and tail per lane and competitor variant (ms). Crater: two rounds (lane orders) of N samples each, median = mean of the two round medians, p95 and tail = the larger round. Competitors: both rounds pooled. "max" = fewer than 500 samples.

| Size x1 | Lane / competitor variant | one-hit | median | p95 | tail | samples | round medians |
|---|---|---:|---:|---:|---:|---:|---|
| Small | Crater cpu-only | 0.2374 | 0.0456 | 0.1672 | 0.3087 (p99) | 2 x 500 | 0.0411 / 0.0501 |
| Small | Crater cpu-upload | 3.181 | 0.2409 | 0.3662 | 0.4814 (p99) | 2 x 500 | 0.2317 / 0.2501 |
| Small | Crater gpu-only | 1.557 | 0.1508 | 0.1903 | 0.2274 (p99) | 2 x 500 | 0.1365 / 0.1651 |
| Small | Crater gpu-cpu | 0.1607 | 0.1543 | 0.2069 | 0.3075 (p99) | 2 x 500 | 0.1384 / 0.1702 |
| Small | ml-outliers | 1.062 | 0.0654 | 0.0919 | 0.1599 (p99) | 1200 | 0.0668 / 0.0643 |
| Small | tf-search | 0.9582 | 0.0487 | 0.0895 | 0.1652 (p99) | 1200 | 0.0498 / 0.0474 |
| Small | tf-self | 0.7696 | 0.0640 | 0.0914 | 0.1212 (p99) | 1200 | 0.0627 / 0.0658 |
| Medium | Crater cpu-only | 0.9521 | 1.137 | 1.328 | 1.429 (p99) | 2 x 500 | 1.006 / 1.268 |
| Medium | Crater cpu-upload | 4.199 | 1.276 | 1.422 | 1.454 (p99) | 2 x 500 | 1.192 / 1.360 |
| Medium | Crater gpu-only | 1.788 | 0.2630 | 0.2996 | 0.3136 (p99) | 2 x 500 | 0.2637 / 0.2623 |
| Medium | Crater gpu-cpu | 0.3061 | 0.2928 | 0.3330 | 0.3459 (p99) | 2 x 500 | 0.2892 / 0.2965 |
| Medium | ml-outliers | 5.548 | 0.8927 | 1.037 | 1.137 (p99) | 1200 | 0.8988 / 0.8827 |
| Medium | tf-search | 1.376 | 1.267 | 1.346 | 1.403 (p99) | 1200 | 1.241 / 1.298 |
| Medium | tf-self | 0.8701 | 0.7396 | 0.7969 | 0.8263 (p99) | 1200 | 0.7301 / 0.7483 |
| Huge | Crater cpu-only | 20.620 | 21.919 | 25.150 | 25.496 (max) | 2 x 40 | 19.239 / 24.598 |
| Huge | Crater cpu-upload | 20.703 | 23.481 | 26.102 | 26.619 (max) | 2 x 40 | 21.852 / 25.109 |
| Huge | Crater gpu-only | 4.114 | 1.159 | 1.292 | 1.404 (max) | 2 x 40 | 1.154 / 1.165 |
| Huge | Crater gpu-cpu | 1.928 | 1.756 | 1.897 | 2.012 (max) | 2 x 40 | 1.777 / 1.735 |
| Huge | ml-outliers | 14.183 | 13.819 | 15.269 | 16.546 (max) | 259 | 14.009 / 13.662 |
| Huge | tf-search | 22.138 | 22.476 | 24.439 | 25.617 (max) | 159 | 22.218 / 22.972 |
| Huge | tf-self | 8.115 | 8.058 | 8.770 | 9.595 (max) | 443 | 8.269 / 7.812 |
| Giant | Crater cpu-only | 129.4 | 139.5 | 143.1 | 143.1 (max) | 2 x 10 | 138.7 / 140.2 |
| Giant | Crater cpu-upload | 155.6 | 142.4 | 152.7 | 152.7 (max) | 2 x 10 | 141.4 / 143.4 |
| Giant | Crater gpu-only | 16.435 | 4.189 | 5.844 | 5.844 (max) | 2 x 10 | 4.152 / 4.226 |
| Giant | Crater gpu-cpu | 7.913 | 7.161 | 9.459 | 9.459 (max) | 2 x 10 | 7.389 / 6.933 |
| Giant | ml-outliers | 79.453 | 80.256 | 89.971 | 91.127 (max) | 62 | 83.955 / 78.201 |
| Giant | tf-search | 150.2 | 150.8 | 170.1 | 177.5 (max) | 34 | 152.2 / 150.2 |
| Giant | tf-self | 64.659 | 60.572 | 70.688 | 72.589 (max) | 81 | 60.567 / 60.572 |

Holds: c01: CPU gate 38.1 %; f02: CPU gate 27.0 %; f04: CPU gate 9.7 %; f05: CPU gate 9.6 %.

**Contract differences and basis.**

- **MeshLib offers it** (`OutliersDetector`). Counts are u8 capped at 255 and exclude the point itself; f32 distances.
- **Trueform has no outlier filter and no count query.** The nearest native operation is its radius search; the per-point loop, the counting and the threshold are adapter code around it (tree outside the clock). Reported as Trueform's nearest path, labelled.
- Output agreement: every count equals Crater's at Small and Medium for all three; at larger sizes MeshLib's cap applies near the poles (compared as min(count, 255)).

**Output agreement with the Crater CPU reference** (`scripts/agreement/agree.py`; counts are competitor/Crater).

| Size | Competitor variant | Verdict | Numbers |
|---|---|---|---|
| Small | ml-outliers | identical | 482 points; different counts 0 (largest 0); outlier flags different 0; count sum 10454/10454; max count 60/60; compared as min(count,255), 0 Crater counts >= 255 |
| Small | tf-search | identical | 482 points; different counts 0 (largest 0); outlier flags different 0; count sum 10454/10454; max count 60/60 |
| Small | tf-self | identical | 482 points; different counts 0 (largest 0); outlier flags different 0; count sum 10454/10454; max count 60/60 |
| Medium | ml-outliers | identical | 15202 points; different counts 0 (largest 0); outlier flags different 0; count sum 460380/460380; max count 243/243; compared as min(count,255), 0 Crater counts >= 255 |
| Medium | tf-search | identical | 15202 points; different counts 0 (largest 0); outlier flags different 0; count sum 460380/460380; max count 243/243 |
| Medium | tf-self | identical | 15202 points; different counts 0 (largest 0); outlier flags different 0; count sum 460380/460380; max count 243/243 |
| Huge | ml-outliers | equivalent (documented) | 261634 points; different counts 0 (largest 0); outlier flags different 0; count sum 8556602/10529880; max count 255/1027; compared as min(count,255), 6350 Crater counts >= 255 |
| Huge | tf-search | identical | 261634 points; different counts 0 (largest 0); outlier flags different 0; count sum 10529880/10529880; max count 1027/1027 |
| Huge | tf-self | identical | 261634 points; different counts 0 (largest 0); outlier flags different 0; count sum 10529880/10529880; max count 1027/1027 |

## Convex hull

**Crater.** `hull-gpu-screen SCALE 1 N`: cpu-only = `convex_hull_geometry_3d` (exact), gpu-cpu = `asset_hull_geometry_3d` on the resident asset; there is no gpu-only lane (the hull is finished on the CPU).

**Competitors.**

- **MeshLib** (offers): `makeConvexHull(Mesh)` (the listed competitor). Columns: `ml-hull`.
- **Manifold** (offers): `Manifold::Hull(points)` + `GetMeshGL()`. Columns: `mf-hull`.

Site table: medians in ms, x1. A competitor cell is the faster of its listed variants in that hold; "—" = not run at that size.

| Size x1 | cpu-only | gpu-cpu | gpu-only | MeshLib | Manifold | Fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---:|
| Small | 0.0659 | 0.0952 | n/a | 0.1421 | 0.1225 | Manifold 1.29x |
| Medium | 2.169 | 3.216 | n/a | 1.826 | 2.575 | MeshLib 0.57x |
| Huge | 19.643 | 11.169 | n/a | 23.364 | 39.742 | MeshLib 2.09x |
| Giant | 138.9 | 36.141 | n/a | 170.0 | 302.5 | MeshLib 4.70x |

One-hit, median, p95 and tail per lane and competitor variant (ms). Crater: two rounds (lane orders) of N samples each, median = mean of the two round medians, p95 and tail = the larger round. Competitors: both rounds pooled. "max" = fewer than 500 samples.

| Size x1 | Lane / competitor variant | one-hit | median | p95 | tail | samples | round medians |
|---|---|---:|---:|---:|---:|---:|---|
| Small | Crater cpu-only | 0.1648 | 0.0659 | 0.0688 | 0.0724 (p99) | 2 x 500 | 0.0654 / 0.0664 |
| Small | Crater gpu-cpu | 0.1787 | 0.0952 | 0.1060 | 0.1497 (p99) | 2 x 500 | 0.0947 / 0.0957 |
| Small | mf-hull | 0.9614 | 0.1225 | 0.2038 | 0.2786 (p99) | 1200 | 0.1345 / 0.1171 |
| Small | ml-hull | 0.5754 | 0.1421 | 0.1870 | 0.2381 (p99) | 1200 | 0.1419 / 0.1425 |
| Medium | Crater cpu-only | 1.903 | 2.169 | 2.671 | 2.970 (p99) | 2 x 500 | 1.762 / 2.576 |
| Medium | Crater gpu-cpu | 2.744 | 3.216 | 4.467 | 4.674 (p99) | 2 x 500 | 2.718 / 3.714 |
| Medium | mf-hull | 4.304 | 2.575 | 3.292 | 3.688 (p99) | 891 | 2.496 / 2.752 |
| Medium | ml-hull | 3.208 | 1.826 | 2.103 | 2.297 (p99) | 1200 | 1.809 / 1.847 |
| Huge | Crater cpu-only | 20.084 | 19.643 | 22.434 | 25.567 (max) | 2 x 40 | 18.091 / 21.196 |
| Huge | Crater gpu-cpu | 15.219 | 11.169 | 12.777 | 13.768 (max) | 2 x 40 | 10.890 / 11.447 |
| Huge | mf-hull | 39.525 | 39.742 | 43.782 | 47.068 (max) | 91 | 40.444 / 39.519 |
| Huge | ml-hull | 25.019 | 23.364 | 25.162 | 25.904 (max) | 153 | 23.727 / 23.256 |
| Giant | Crater cpu-only | 128.6 | 138.9 | 165.2 | 165.2 (max) | 2 x 10 | 132.1 / 145.6 |
| Giant | Crater gpu-cpu | 52.893 | 36.141 | 47.848 | 47.848 (max) | 2 x 10 | 36.870 / 35.412 |
| Giant | mf-hull | 329.0 | 302.5 | 388.9 | 388.9 (max) | 17 | 314.3 / 276.7 |
| Giant | ml-hull | 181.9 | 170.0 | 233.0 | 245.0 (max) | 31 | 170.8 / 157.5 |

Holds: b01: CPU gate 25.8 %; c01: CPU gate 38.1 %; f02: CPU gate 27.0 %; pilot01: CPU gate 36.8 %.

**Contract differences and basis.**

- **Manifold offers it**: quickhull in f64 with an epsilon (1e-7 x scale), no exact predicates; the result is built as a Manifold solid and exported to `MeshGL` inside the clock.
- **MeshLib** `makeConvexHull`: floating point, not exact.
- Output agreement: Small identical for both. Medium, Huge and MeshLib at Giant: the same hull vertices, a few coplanar facets triangulated differently (2 / 2 / 10 triangles; 6 for Manifold at Huge). Manifold at Giant drops 6 of the 47,566 exact hull vertices (47,560, as the earlier matrix recorded): 6 of its facets have an input vertex strictly outside them, by up to 1.05e-7 (its quickhull epsilon), so its result is not the exact hull there.

**Output agreement with the Crater CPU reference** (`scripts/agreement/agree.py`; counts are competitor/Crater).

| Size | Competitor variant | Verdict | Numbers |
|---|---|---|---|
| Small | mf-hull | identical | V 122/122 T 240/240 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 2.61e-16, volume rel diff 1.16e-15, bbox diff 0 |
| Small | ml-hull | identical | V 122/122 T 240/240 (competitor/Crater); position set bit-identical; triangle set identical; area rel diff 5.22e-16, volume rel diff 7.76e-16, bbox diff 0 |
| Medium | mf-hull | equivalent (documented) | V 883/883 T 1762/1762 (competitor/Crater); position set bit-identical; triangles: 1760 common, 2 only competitor, 2 only Crater, 0 of those reversed; area rel diff 5.08e-16, volume rel diff 7.44e-16, bbox diff 0 |
| Medium | ml-hull | equivalent (documented) | V 883/883 T 1762/1762 (competitor/Crater); position set bit-identical; triangles: 1760 common, 2 only competitor, 2 only Crater, 0 of those reversed; area rel diff 1.53e-15, volume rel diff 3.72e-16, bbox diff 0 |
| Huge | mf-hull | equivalent (documented) | V 10282/10282 T 20560/20560 (competitor/Crater); position set bit-identical; triangles: 20554 common, 6 only competitor, 6 only Crater, 0 of those reversed; area rel diff 7.49e-15, volume rel diff 1.86e-16, bbox diff 0 |
| Huge | ml-hull | equivalent (documented) | V 10282/10282 T 20560/20560 (competitor/Crater); position set bit-identical; triangles: 20558 common, 2 only competitor, 2 only Crater, 0 of those reversed; area rel diff 2.03e-15, volume rel diff 7.43e-16, bbox diff 0 |
| Giant | mf-hull | differs (documented) | V 47560/47566 T 95116/95128 (competitor/Crater); positions: 47560 bit-equal, 0 only competitor, 6 only Crater; Crater-only vertices up to 0.00316 from a competitor vertex; triangles: 95098 common, 18 only competitor, 30 only Crater, 0 of those reversed; area rel diff 5.58e-13, volume rel diff 2.43e-11, bbox diff 0 |
| Giant | ml-hull | equivalent (documented) | V 47566/47566 T 95128/95128 (competitor/Crater); position set bit-identical; triangles: 95118 common, 10 only competitor, 10 only Crater, 0 of those reversed; area rel diff 4.32e-15, volume rel diff 1.76e-14, bbox diff 0 |

## Level sets (isosurface extraction)

**Crater.** `level-set-gpu-screen SCALE 1 N`: `PreparedLevelSet::extract` of the dense f32 offset-sphere field (33 / 65 / 129 / 256 samples per axis) with the topology report; sampling outside the clock.

**Competitors.**

- **MeshLib** (offers): `marchingCubesAsTriMesh(SimpleVolume)`, iso 0 (the listed competitor). Columns: `ml-marching`.
- **Manifold** (nearest operation (contract differs)): `Manifold::LevelSet(callback, bounds, edge 2/(DIM-1), level 0)` + `GetMeshGL()`. Columns: `mf-levelset`.

Site table: medians in ms, x1. A competitor cell is the faster of its listed variants in that hold; "—" = not run at that size.

| Size x1 | cpu-only | gpu-cpu | gpu-only | MeshLib | Manifold (nearest op) | Fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---:|
| Small | 2.351 | 0.5326 | 0.2847 | 0.1139 | 6.157 | MeshLib 0.21x |
| Medium | 11.344 | 0.9042 | 0.2760 | 0.3961 | 28.097 | MeshLib 0.44x |
| Huge | 54.437 | 2.214 | 0.3965 | 2.308 | 122.2 | MeshLib 1.04x |
| Giant | 294.3 | 6.847 | 1.453 | 19.366 | 867.8 | MeshLib 2.83x |

One-hit, median, p95 and tail per lane and competitor variant (ms). Crater: two rounds (lane orders) of N samples each, median = mean of the two round medians, p95 and tail = the larger round. Competitors: both rounds pooled. "max" = fewer than 500 samples.

| Size x1 | Lane / competitor variant | one-hit | median | p95 | tail | samples | round medians |
|---|---|---:|---:|---:|---:|---:|---|
| Small | Crater cpu-only | 2.108 | 2.351 | 2.794 | 2.970 (p99) | 2 x 500 | 1.994 / 2.707 |
| Small | Crater gpu-only | 1.234 | 0.2847 | 0.3171 | 0.3385 (p99) | 2 x 500 | 0.2677 / 0.3017 |
| Small | Crater gpu-cpu | 0.6012 | 0.5326 | 0.6057 | 0.7110 (p99) | 2 x 500 | 0.5149 / 0.5503 |
| Small | mf-levelset | 10.407 | 6.157 | 7.175 | 8.144 (max) | 378 | 6.439 / 5.920 |
| Small | ml-marching | 1.593 | 0.1139 | 0.1828 | 0.2709 (p99) | 1200 | 0.1074 / 0.1209 |
| Medium | Crater cpu-only | 11.712 | 11.344 | 14.262 | 14.803 (p99 of 100, screen reports no max) | 2 x 100 | 9.812 / 12.877 |
| Medium | Crater gpu-only | 5.771 | 0.2760 | 0.3012 | 0.3107 (p99 of 100, screen reports no max) | 2 x 100 | 0.2620 / 0.2899 |
| Medium | Crater gpu-cpu | 1.626 | 0.9042 | 1.080 | 1.154 (p99 of 100, screen reports no max) | 2 x 100 | 0.9148 / 0.8937 |
| Medium | mf-levelset | 30.855 | 28.097 | 32.977 | 37.366 (max) | 84 | 29.667 / 26.659 |
| Medium | ml-marching | 5.510 | 0.3961 | 0.5750 | 1.532 (p99) | 1200 | 0.3773 / 0.4204 |
| Huge | Crater cpu-only | 43.934 | 54.437 | 64.149 | 64.189 (max) | 2 x 20 | 47.167 / 61.707 |
| Huge | Crater gpu-only | 6.480 | 0.3965 | 0.4306 | 0.4352 (max) | 2 x 20 | 0.3756 / 0.4173 |
| Huge | Crater gpu-cpu | 2.367 | 2.214 | 2.681 | 2.809 (max) | 2 x 20 | 2.393 / 2.036 |
| Huge | mf-levelset | 167.4 | 122.2 | 157.5 | 161.3 (max) | 29 | 119.2 / 123.9 |
| Huge | ml-marching | 6.599 | 2.308 | 2.793 | 3.156 (p99) | 1200 | 2.299 / 2.314 |
| Giant | Crater cpu-only | 236.5 | 294.3 | 337.4 | 337.4 (max) | 2 x 5 | 268.6 / 319.9 |
| Giant | Crater gpu-only | 5.114 | 1.453 | 1.482 | 1.482 (max) | 2 x 5 | 1.460 / 1.446 |
| Giant | Crater gpu-cpu | 7.223 | 6.847 | 7.441 | 7.441 (max) | 2 x 5 | 6.904 / 6.791 |
| Giant | mf-levelset | 1277.2 | 867.8 | 1104.1 | 1104.1 (max) | 10 | 867.8 / 983.8 |
| Giant | ml-marching | 30.094 | 19.366 | 22.392 | 24.869 (max) | 257 | 19.739 / 19.012 |

Holds: b01: CPU gate 25.8 %; c03: CPU gate 57.4 %; f03: CPU gate 59.9 %; pilot01: CPU gate 36.8 %.

**Contract differences and basis.**

- **Manifold offers a different input contract.** It has no mesher for given samples: `LevelSet` calls a field function itself on a body-centred grid (DIM^3 + (DIM+1)^3 evaluations, against the DIM^3 given samples), so the sampling of the analytic field is inside its clock, and it runs marching tetrahedra with surface snapping in f64. The same analytic field (negated: Manifold is positive inside), bounds and grid edge are used. Its mesh is a different triangulation of the same surface (surface distance up to 2.3e-3 at Small, 5.8e-4 at Medium).
- **MeshLib** marching cubes on the same dense samples: plain triangle mesh, no topology report; a third of Crater's triangle count (Crater's exact-topology extraction emits a finer, certified triangulation).
- Crater's GPU lanes are checked bit for bit against its CPU result.

**Output agreement with the Crater CPU reference** (`scripts/agreement/agree.py`; counts are competitor/Crater).

| Size | Competitor variant | Verdict | Numbers |
|---|---|---|---|
| Small | mf-levelset | differs (documented) | V 3452/5620 T 6900/11236 (competitor/Crater); positions: 999 bit-equal, 2453 only competitor, 4621 only Crater; 0 mapped within 1e-06 (max 0), 2453 unmapped (nearest Crater vertex up to 0.0443); Crater-only vertices up to 0.0328 from a competitor vertex; triangles: 0 common, 6900 only competitor, 11236 only Crater, 0 of those re |
| Small | ml-marching | equivalent (documented) | V 1876/5620 T 3748/11236 (competitor/Crater); positions: 1464 bit-equal, 412 only competitor, 4156 only Crater; 412 mapped within 1e-06 (max 6.66e-08), 0 unmapped (nearest Crater vertex up to 6.66e-08); Crater-only vertices up to 0.0482 from a competitor vertex; triangles: 131 common, 3617 only competitor, 11105 only Crater, 0 o |
| Medium | mf-levelset | differs (documented) | V 14138/22458 T 28272/44912 (competitor/Crater); positions: 3986 bit-equal, 10152 only competitor, 18472 only Crater; 0 mapped within 1e-06 (max 0), 10152 unmapped (nearest Crater vertex up to 0.023); Crater-only vertices up to 0.0164 from a competitor vertex; triangles: 0 common, 28272 only competitor, 44912 only Crater, 0 of t |
| Medium | ml-marching | differs (documented) | V 7498/22458 T 14992/44912 (competitor/Crater); positions: 5478 bit-equal, 2020 only competitor, 16980 only Crater; 2020 mapped within 1e-06 (max 6.83e-08), 0 unmapped (nearest Crater vertex up to 6.83e-08); Crater-only vertices up to 0.0247 from a competitor vertex; triangles: 522 common, 14470 only competitor, 44390 only Crate |
| Huge | mf-levelset | differs (documented) | V 54686/89978 T 109368/179952 (competitor/Crater); positions: 15720 bit-equal, 38966 only competitor, 74258 only Crater; 0 mapped within 1e-06 (max 0), 38966 unmapped (nearest Crater vertex up to 0.0115); Crater-only vertices up to 0.00834 from a competitor vertex; triangles: 0 common, 109368 only competitor, 179952 only Crater, |
| Huge | ml-marching | differs (documented) | V 30078/89978 T 60152/179952 (competitor/Crater); positions: 21254 bit-equal, 8800 only competitor, 68724 only Crater; 8770 mapped within 1e-06 (max 6.83e-08), 30 unmapped (nearest Crater vertex up to 7.81e-05); Crater-only vertices up to 0.0123 from a competitor vertex; triangles: 2124 common, 58028 only competitor, 177828 only |
| Giant | mf-levelset | differs (documented) | V 218695/358142 T 437386/716280 (competitor/Crater); positions: 62558 bit-equal, 156137 only competitor, 295584 only Crater; 267 mapped within 1e-06 (max 9.98e-07), 155870 unmapped (nearest Crater vertex up to 0.00607); Crater-only vertices up to 0.00423 from a competitor vertex (sampled 100000 of 295584); triangles: 0 common, 4 |
| Giant | ml-marching | differs (documented) | V 119688/358142 T 239372/716280 (competitor/Crater); positions: 4 bit-equal, 119684 only competitor, 358138 only Crater; 118496 mapped within 1e-06 (max 9.33e-07), 1188 unmapped (nearest Crater vertex up to 3.9e-05); Crater-only vertices up to 0.00635 from a competitor vertex (sampled 100000 of 358138); triangles: 8164 common, 2 |

## Plane slice

**Crater.** `slice-gpu-screen SCALE 1 N` (plane z = 0.125): `slice_plane`, default options; gpu-cpu = complete host `SliceResult` (f64 points, closed polylines, provenance); gpu-only = preparation only (active triangles and contour records resident).

**Competitors.**

- **Trueform** (offers): `tf::make_isocontours` of the plane-distance field (the listed competitor). Columns: `tf-isocontours`.
- **MeshLib** (offers): `extractXYPlaneSections`; `aabb` uses a tree built before the clock. Columns: `ml-scan`, `ml-aabb`.
- **Manifold** (offers): `Manifold::Slice(z)` -> `Polygons`. Columns: `mf-slice`.

Site table: medians in ms, x1. A competitor cell is the faster of its listed variants in that hold; "—" = not run at that size.

| Size x1 | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib | Manifold | Fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small | 0.0134 | 0.1366 | 0.1008 | 0.2526 | 0.0152 | 0.0056 | Manifold 0.04x |
| Medium | 0.1541 | 0.1939 | 0.0995 | 0.5510 | 0.0462 | 0.0368 | Manifold 0.19x |
| Huge | 2.631 | 0.2722 | 0.1556 | 0.9002 | 0.1819 | 0.2143 | MeshLib 0.67x |
| Giant | 12.806 | 0.3903 | 0.2394 | 3.452 | 0.4648 | 0.5946 | MeshLib 1.19x |

One-hit, median, p95 and tail per lane and competitor variant (ms). Crater: two rounds (lane orders) of N samples each, median = mean of the two round medians, p95 and tail = the larger round. Competitors: both rounds pooled. "max" = fewer than 500 samples.

| Size x1 | Lane / competitor variant | one-hit | median | p95 | tail | samples | round medians |
|---|---|---:|---:|---:|---:|---:|---|
| Small | Crater cpu-only | 0.0198 | 0.0134 | 0.0170 | 0.0175 (p99) | 2 x 500 | 0.0105 / 0.0163 |
| Small | Crater gpu-cpu | 0.4736 | 0.1366 | 0.1817 | 0.2516 (p99) | 2 x 500 | 0.1111 / 0.1621 |
| Small | Crater gpu-only | 0.1186 | 0.1008 | 0.1429 | 0.1580 (p99) | 2 x 500 | 0.1061 / 0.0956 |
| Small | mf-slice | 0.1575 | 0.0056 | 0.0066 | 0.0091 (p99) | 1200 | 0.0056 / 0.0056 |
| Small | ml-aabb | 0.0383 | 0.0152 | 0.0223 | 0.0313 (p99) | 1200 | 0.0157 / 0.0146 |
| Small | ml-scan | 0.0478 | 0.0182 | 0.0233 | 0.0312 (p99) | 1200 | 0.0185 / 0.0180 |
| Small | tf-isocontours | 5.715 | 0.2526 | 0.3734 | 0.4685 (p99) | 1200 | 0.2797 / 0.2242 |
| Medium | Crater cpu-only | 0.1558 | 0.1541 | 0.1913 | 0.2035 (p99) | 2 x 500 | 0.1260 / 0.1821 |
| Medium | Crater gpu-cpu | 0.5944 | 0.1939 | 0.2614 | 0.3237 (p99) | 2 x 500 | 0.1558 / 0.2320 |
| Medium | Crater gpu-only | 0.1148 | 0.0995 | 0.1299 | 0.1443 (p99) | 2 x 500 | 0.0974 / 0.1015 |
| Medium | mf-slice | 0.5970 | 0.0368 | 0.0429 | 0.0461 (p99) | 1200 | 0.0368 / 0.0370 |
| Medium | ml-aabb | 0.5005 | 0.0462 | 0.0792 | 0.1135 (p99) | 1200 | 0.0469 / 0.0451 |
| Medium | ml-scan | 0.8144 | 0.0632 | 0.1267 | 0.2365 (p99) | 1200 | 0.0663 / 0.0599 |
| Medium | tf-isocontours | 4.782 | 0.5510 | 0.6675 | 0.7863 (p99) | 1200 | 0.5666 / 0.5414 |
| Huge | Crater cpu-only | 2.086 | 2.631 | 3.790 | 3.913 (max) | 2 x 60 | 2.068 / 3.193 |
| Huge | Crater gpu-cpu | 0.7032 | 0.2722 | 0.3040 | 0.3090 (max) | 2 x 60 | 0.2500 / 0.2943 |
| Huge | Crater gpu-only | 0.2094 | 0.1556 | 0.2135 | 2.014 (max) | 2 x 60 | 0.1473 / 0.1639 |
| Huge | mf-slice | 0.7252 | 0.2143 | 0.2606 | 0.3276 (p99) | 1200 | 0.2238 / 0.2108 |
| Huge | ml-aabb | 0.6134 | 0.1819 | 0.2545 | 0.3486 (p99) | 1200 | 0.1848 / 0.1785 |
| Huge | ml-scan | 1.206 | 0.3305 | 0.4072 | 0.5069 (p99) | 1200 | 0.3228 / 0.3405 |
| Huge | tf-isocontours | 2.646 | 0.9002 | 1.019 | 1.148 (p99) | 1200 | 0.8908 / 0.9093 |
| Giant | Crater cpu-only | 10.329 | 12.806 | 16.141 | 16.174 (max) | 2 x 20 | 10.240 / 15.373 |
| Giant | Crater gpu-cpu | 0.9370 | 0.3903 | 0.4891 | 0.6273 (max) | 2 x 20 | 0.3482 / 0.4324 |
| Giant | Crater gpu-only | 0.2096 | 0.2394 | 0.2519 | 0.3054 (max) | 2 x 20 | 0.2388 / 0.2401 |
| Giant | mf-slice | 2.889 | 0.5946 | 0.9011 | 1.091 (p99) | 1200 | 0.5667 / 0.6476 |
| Giant | ml-aabb | 2.576 | 0.4648 | 0.7211 | 1.311 (p99) | 1200 | 0.4592 / 0.4740 |
| Giant | ml-scan | 5.238 | 3.963 | 5.884 | 7.147 (p99) | 1173 | 3.882 / 4.093 |
| Giant | tf-isocontours | 7.569 | 3.452 | 4.240 | 4.846 (p99) | 1200 | 3.346 / 3.577 |

Holds: b01: CPU gate 25.8 %; c02: CPU gate 36.0 %; f03: CPU gate 59.9 %; pilot01: CPU gate 36.8 %.

**Contract differences and basis.**

- **Manifold offers it** for z-aligned planes: `Slice(height)` returns closed 2D f64 polygons. It needs a closed manifold; the solid and its collider are built outside the clock (the collider is a prepared acceleration structure; Crater's cpu-only lane has none, its GPU lanes use the resident asset). No provenance.
- **MeshLib** returns edge-point contours (edge id + parameter); the `aabb` variant uses a prepared tree, `scan` nothing prepared. The faster variant is MeshLib's number.
- **Trueform**: f32 points, paths of point ids, no provenance, no prepared structure.
- Output agreement: one loop with the same number of points everywhere; contour points within 1.1e-7 of Crater's (Manifold 2.3e-16).

**Output agreement with the Crater CPU reference** (`scripts/agreement/agree.py`; counts are competitor/Crater).

| Size | Competitor variant | Verdict | Numbers |
|---|---|---|---|
| Small | mf-slice | equivalent (documented) | loops 1/1, points 92/92 (competitor/Crater); max |z - 0.125| competitor n/a Crater 1.39e-17; length 6.69323573/6.69323573 (rel diff 5.31e-16); 2D distance competitor points -> Crater polyline max 2.15e-16, Crater points -> competitor polyline max 2.16e-16 |
| Small | ml-aabb | equivalent (documented) | loops 1/1, points 92/92 (competitor/Crater); max |z - 0.125| competitor 7.45e-09 Crater 1.39e-17; length 6.69323561/6.69323573 (rel diff 1.9e-08); 2D distance competitor points -> Crater polyline max 7.5e-08, Crater points -> competitor polyline max 7.68e-08 |
| Small | ml-scan | equivalent (documented) | loops 1/1, points 92/92 (competitor/Crater); max |z - 0.125| competitor 7.45e-09 Crater 1.39e-17; length 6.69323561/6.69323573 (rel diff 1.9e-08); 2D distance competitor points -> Crater polyline max 7.5e-08, Crater points -> competitor polyline max 7.68e-08 |
| Small | tf-isocontours | equivalent (documented) | loops 1/1, points 92/92 (competitor/Crater); max |z - 0.125| competitor 7.45e-09 Crater 1.39e-17; length 6.69323576/6.69323573 (rel diff 3.37e-09); 2D distance competitor points -> Crater polyline max 4.9e-08, Crater points -> competitor polyline max 4.97e-08 |
| Medium | mf-slice | equivalent (documented) | loops 1/1, points 600/600 (competitor/Crater); max |z - 0.125| competitor n/a Crater 0; length 6.85057063/6.85057063 (rel diff 2.59e-16); 2D distance competitor points -> Crater polyline max 2.29e-16, Crater points -> competitor polyline max 2.29e-16 |
| Medium | ml-aabb | equivalent (documented) | loops 1/1, points 600/600 (competitor/Crater); max |z - 0.125| competitor 7.45e-09 Crater 0; length 6.85057064/6.85057063 (rel diff 1.84e-09); 2D distance competitor points -> Crater polyline max 1.09e-07, Crater points -> competitor polyline max 1.07e-07 |
| Medium | ml-scan | equivalent (documented) | loops 1/1, points 600/600 (competitor/Crater); max |z - 0.125| competitor 7.45e-09 Crater 0; length 6.85057064/6.85057063 (rel diff 1.84e-09); 2D distance competitor points -> Crater polyline max 1.09e-07, Crater points -> competitor polyline max 1.07e-07 |
| Medium | tf-isocontours | equivalent (documented) | loops 1/1, points 600/600 (competitor/Crater); max |z - 0.125| competitor 0 Crater 0; length 6.85057059/6.85057063 (rel diff 6.18e-09); 2D distance competitor points -> Crater polyline max 5.88e-08, Crater points -> competitor polyline max 5.89e-08 |
| Huge | mf-slice | equivalent (documented) | loops 1/1, points 2630/2630 (competitor/Crater); max |z - 0.125| competitor n/a Crater 0; length 6.85470354/6.85470354 (rel diff 1.17e-15); 2D distance competitor points -> Crater polyline max 2.29e-16, Crater points -> competitor polyline max 2.29e-16 |
| Huge | ml-aabb | equivalent (documented) | loops 1/1, points 2630/2630 (competitor/Crater); max |z - 0.125| competitor 7.45e-09 Crater 0; length 6.85470359/6.85470354 (rel diff 7.67e-09); 2D distance competitor points -> Crater polyline max 1.14e-07, Crater points -> competitor polyline max 1.14e-07 |
| Huge | ml-scan | equivalent (documented) | loops 1/1, points 2630/2630 (competitor/Crater); max |z - 0.125| competitor 7.45e-09 Crater 0; length 6.85470359/6.85470354 (rel diff 7.67e-09); 2D distance competitor points -> Crater polyline max 1.14e-07, Crater points -> competitor polyline max 1.14e-07 |
| Huge | tf-isocontours | equivalent (documented) | loops 1/1, points 2630/2630 (competitor/Crater); max |z - 0.125| competitor 0 Crater 0; length 6.85470355/6.85470354 (rel diff 1.44e-09); 2D distance competitor points -> Crater polyline max 5.94e-08, Crater points -> competitor polyline max 5.94e-08 |
| Giant | mf-slice | equivalent (documented) | loops 1/1, points 5908/5908 (competitor/Crater); max |z - 0.125| competitor n/a Crater 0; length 6.85496965/6.85496965 (rel diff 4.92e-15); 2D distance competitor points -> Crater polyline max 2.27e-16, Crater points -> competitor polyline max 2.28e-16 |
| Giant | ml-aabb | equivalent (documented) | loops 1/1, points 5908/5908 (competitor/Crater); max |z - 0.125| competitor 7.45e-09 Crater 0; length 6.85496967/6.85496965 (rel diff 3e-09); 2D distance competitor points -> Crater polyline max 1.31e-07, Crater points -> competitor polyline max 1.31e-07 |
| Giant | ml-scan | equivalent (documented) | loops 1/1, points 5908/5908 (competitor/Crater); max |z - 0.125| competitor 7.45e-09 Crater 0; length 6.85496967/6.85496965 (rel diff 3e-09); 2D distance competitor points -> Crater polyline max 1.31e-07, Crater points -> competitor polyline max 1.31e-07 |
| Giant | tf-isocontours | equivalent (documented) | loops 1/1, points 5908/5908 (competitor/Crater); max |z - 0.125| competitor 0 Crater 0; length 6.85496968/6.85496965 (rel diff 3.21e-09); 2D distance competitor points -> Crater polyline max 5.93e-08, Crater points -> competitor polyline max 5.93e-08 |

## Simplification (to 50 % of the triangles)

**Crater.** `simplify-gpu-screen SCALE 1 N`: `simplify_mesh`, ratio 0.5, conservative default options (deterministic greedy QEM with collapse checks); gpu-cpu = GPU seeding + the same sequential CPU loop; no resident simplified mesh (gpu-only n/a).

**Competitors.**

- **Trueform** (offers): `tf::decimated(polygons, 0.5)` (the listed competitor; parallel partitioned quadric collapse). Columns: `tf-decimated`.
- **Manifold** (nearest operation (contract differs)): `Manifold::Simplify(tolerance)` + `GetMeshGL()`, tolerance found by bisection so that 50 % of the triangles remain. Columns: `mf-simplify-tol`.

Site table: medians in ms, x1. A competitor cell is the faster of its listed variants in that hold; "—" = not run at that size.

| Size x1 | cpu-only | gpu-cpu | gpu-only | Trueform | Manifold (nearest op) | Fastest competitor / gpu-cpu |
|---|---:|---:|---:|---:|---:|---:|
| Small | 1.246 | 2.972 | n/a | 0.6760 | 1.382 | Trueform 0.23x |
| Medium | 60.449 | 78.156 | n/a | 6.586 | 28.122 | Trueform 0.08x |
| Huge | 1770.2 | 1710.3 | n/a | 101.6 | 1418.6 | Trueform 0.06x |

One-hit, median, p95 and tail per lane and competitor variant (ms). Crater: two rounds (lane orders) of N samples each, median = mean of the two round medians, p95 and tail = the larger round. Competitors: both rounds pooled. "max" = fewer than 500 samples.

| Size x1 | Lane / competitor variant | one-hit | median | p95 | tail | samples | round medians |
|---|---|---:|---:|---:|---:|---:|---|
| Small | Crater cpu-only | 1.327 | 1.246 | 1.319 | 1.341 (p99 of 100, screen reports no max) | 2 x 100 | 1.236 / 1.256 |
| Small | Crater gpu-cpu | 3.792 | 2.972 | 3.120 | 3.331 (p99 of 100, screen reports no max) | 2 x 100 | 2.960 / 2.985 |
| Small | Crater gpu-seed-only | 2.060 | 2.055 | 2.104 | 2.179 (p99 of 100, screen reports no max) | 2 x 100 | 2.048 / 2.063 |
| Small | mf-simplify-tol | 1.664 | 1.382 | 1.483 | 1.567 (p99) | 1200 | 1.391 / 1.377 |
| Small | tf-decimated | 1.490 | 0.6760 | 0.7413 | 0.7840 (p99) | 1200 | 0.6715 / 0.6817 |
| Medium | Crater cpu-only | 49.926 | 60.449 | 78.904 | 79.199 (max) | 2 x 30 | 46.729 / 74.168 |
| Medium | Crater gpu-cpu | 67.058 | 78.156 | 94.236 | 98.401 (max) | 2 x 30 | 84.010 / 72.302 |
| Medium | Crater gpu-seed-only | 33.232 | 9.776 | 9.864 | 9.875 (max) | 2 x 30 | 9.797 / 9.754 |
| Medium | mf-simplify-tol | 26.385 | 28.122 | 30.790 | 31.745 (max) | 85 | 28.423 / 28.018 |
| Medium | tf-decimated | 8.218 | 6.586 | 7.438 | 10.030 (max) | 366 | 6.181 / 6.897 |
| Huge | Crater cpu-only | 1540.5 | 1770.2 | 1998.4 | 1998.4 (max) | 2 x 3 | 1746.6 / 1793.8 |
| Huge | Crater gpu-cpu | 1604.6 | 1710.3 | 1819.2 | 1819.2 (max) | 2 x 3 | 1742.7 / 1677.9 |
| Huge | Crater gpu-seed-only | 214.7 | 35.671 | 35.681 | 35.681 (max) | 2 x 3 | 35.663 / 35.678 |
| Huge | mf-simplify-tol | 1298.6 | 1418.6 | 1536.6 | 1536.6 (max) | 10 | 1418.6 / 1448.6 |
| Huge | tf-decimated | 128.0 | 101.6 | 123.6 | 126.6 (max) | 36 | 97.987 / 103.3 |

Holds: f07: CPU gate 9.7 %; f08: CPU gate 9.8 %.

**Contract differences and basis.**

- **Manifold has no triangle-budget simplification.** `Simplify(tolerance)` bounds the geometric error; there is no target count or ratio and no QEM. To compare the same amount of reduction, the tolerance that leaves 50 % of the triangles was found per size by bisection outside the timed span (a user would have to do that search too; it is not included in the time). The input solid is built outside the clock.
- **Trueform** `tf::decimated` is a parallel partitioned collapse: not a deterministic greedy order, no per-collapse checks or provenance.
- Quality at the same triangle count (Small / Medium, max distance): simplified vertices to the input surface: Crater 0.0085 / 4.9e-4, Trueform 0.022 / 0.0016, Manifold 0.030 / 0.0016; input vertices to the simplified surface: Crater 0.0325 / 0.00195, Trueform 0.022 / 0.00138, Manifold 0.0245 / 0.0011. The three results are different meshes of the same size.

**Output agreement with the Crater CPU reference** (`scripts/agreement/agree.py`; counts are competitor/Crater).

| Size | Competitor variant | Verdict | Numbers |
|---|---|---|---|
| Small | mf-simplify-tol | differs (documented) | V 242/242 T 480/480 (competitor/Crater); positions: 62 bit-equal, 180 only competitor, 180 only Crater; 0 mapped within 1e-06 (max 0), 180 unmapped (nearest Crater vertex up to 0.244); Crater-only vertices up to 0.194 from a competitor vertex; triangles: 16 common, 464 only competitor, 464 only Crater, 0 of those reversed; area  |
| Small | tf-decimated | differs (documented) | V 242/242 T 480/480 (competitor/Crater); positions: 64 bit-equal, 178 only competitor, 178 only Crater; 0 mapped within 1e-06 (max 0), 178 unmapped (nearest Crater vertex up to 0.18); Crater-only vertices up to 0.203 from a competitor vertex; triangles: 11 common, 469 only competitor, 469 only Crater, 0 of those reversed; area r |
| Medium | mf-simplify-tol | differs (documented) | V 7602/7602 T 15200/15200 (competitor/Crater); positions: 2290 bit-equal, 5312 only competitor, 5312 only Crater; 0 mapped within 1e-06 (max 0), 5312 unmapped (nearest Crater vertex up to 0.0613); Crater-only vertices up to 0.0761 from a competitor vertex; triangles: 2710 common, 12490 only competitor, 12490 only Crater, 0 of th |
| Medium | tf-decimated | differs (documented) | V 7602/7602 T 15200/15200 (competitor/Crater); positions: 1952 bit-equal, 5650 only competitor, 5650 only Crater; 0 mapped within 1e-06 (max 0), 5650 unmapped (nearest Crater vertex up to 0.0553); Crater-only vertices up to 0.0596 from a competitor vertex; triangles: 2073 common, 13127 only competitor, 13127 only Crater, 0 of th |


## Host load and memory

| Hold | Lock (UTC) | Held s | CPU gate (10-s means, %) | Free RAM at lock GiB | Minimum free RAM GiB (at lock, before and after every job) | Cells |
|---|---|---:|---|---:|---:|---|
| pilot01 | 2026-11-16T01:38:32Z | 115.8 | 48.9, 40.6, 36.8 | 34.72 | 33.14 | cleanup-clean:small, cleanup-soup:small, repair-lean:small, repair-full:small, subdiv-midpoint:small, subdiv-loop:small, hull:small, levelset:small, slice:small |
| a01 | 2026-11-16T02:11:06Z | 175.4 | 19.0 | 39.77 | 36.52 | cleanup-clean:medium, cleanup-soup:medium, repair-lean:medium, repair-full:medium, subdiv-midpoint:medium (failed), subdiv-loop:medium (failed) |
| b01 | 2026-11-16T02:32:12Z | 135.1 | 28.1, 27.5, 25.8 | 36.2 | 34.83 | subdiv-midpoint:medium, subdiv-loop:medium, hull:medium, levelset:medium, slice:medium, orientation:small, duplicates:small |
| c01 | 2026-11-16T02:40:12Z | 143.6 | 47.1, 41.8, 38.1 | 32.02 | 31.99 | cleanup-clean:giant, hull:giant, cleanup-clean:huge, radius:small |
| c02 | 2026-11-16T02:55:08Z | 144.4 | 33.7, 38.0, 36.0 | 33.39 | 33.12 | slice:giant, repair-lean:giant, repair-lean:huge, orientation:medium |
| c03 | 2026-11-16T03:08:32Z | 156.5 | 55.7, 53.8, 57.4 | 33.53 | 27.8 | levelset:giant, mftol:giant (failed) |
| d01 | 2026-11-16T03:22:15Z | 168.0 | 62.7, 59.8, 55.3 | 30.14 | 30.14 | subdiv-midpoint:giant (failed) |
| e01 | 2026-11-16T03:36:07Z | 142.0 | 59.7, 63.1, 79.2 | 31.86 | 30.89 | repair-full:giant, orientation:giant |
| f01 | 2026-11-16T03:50:14Z | 147.3 | 47.3 | 30.45 | 30.44 | cleanup-soup:giant, mftol:huge |
| f02 | 2026-11-16T04:03:30Z | 154.7 | 27.0 | 34.7 | 34.64 | duplicates:giant, radius:giant, cleanup-soup:huge, hull:huge, duplicates:medium |
| f03 | 2026-11-16T04:12:36Z | 144.6 | 59.9 | 39.45 | 38.38 | split:giant, slice:huge, levelset:huge, repair-full:huge, orientation:huge |
| f04 | 2026-11-16T04:20:54Z | 155.0 | 9.7 | 40.12 | 40.11 | similarity:giant, duplicates:huge, radius:medium |
| f05 | 2026-11-16T04:25:21Z | 155.8 | 9.6 | 40.27 | 39.57 | split:huge, similarity:huge, radius:huge, split:medium, similarity:medium, split:small |
| f06 | 2026-11-16T04:29:29Z | 166.3 | 9.6 | 39.4 | 39.03 | deformation:huge (failed) |
| f07 | 2026-11-16T04:33:47Z | 143.2 | 9.7 | 39.25 | 38.85 | simplify:huge, deformation:medium, simplify:medium, similarity:small |
| f08 | 2026-11-16T04:37:42Z | 132.5 | 9.8 | 38.91 | 38.44 | subdiv-midpoint:huge, subdiv-loop:huge, deformation:small, simplify:small |
| g01 | 2026-11-16T13:49:28Z | 10.5 | 47.0 | 21.66 | 21.66 |  |
| g02 | 2026-11-16T13:52:04Z | 70.7 | 39.7 | 32.06 | 30.17 | subdiv-midpoint:giant, ref-cleanup-clean:huge, ref-cleanup-soup:huge, ref-orientation:huge, ref-repair-lean:huge, ref-repair-full:huge, ref-hull:huge, ref-levelset:huge, ref-slice:huge, ref-subdiv-midpoint:huge, ref-subdiv-loop:huge |
| g03 | 2026-11-16T13:54:50Z | 150.9 | 78.6 | 29.93 | 29.93 | subdiv-loop:giant, ref-cleanup-clean:giant, ref-hull:giant, ref-levelset:giant, ref-slice:giant |
| g04 | 2026-11-16T14:05:14Z | 22.6 | 52.2 | 26.32 | 25.02 | ref-cleanup-soup:giant, ref-orientation:giant, ref-repair-lean:giant, ref-repair-full:giant, ref-subdiv-midpoint:giant, ref-subdiv-loop:giant, ref-duplicates:huge, ref-split:huge, ref-radius:huge, ref-duplicates:giant, ref-split:giant |
| g05 | 2026-11-16T14:12:13Z | 128.5 | 43.0 | 27.34 | 25.17 | subdiv-midpoint:giant |


## Not measured in this run

- **Harmonic deformation, Giant**: not run. Crater's cpu-only lane takes about 220 s per call there (serial f64 CG), more than a whole hold; the cell needs a GPU-lanes-only screen or a hold of its own.
- **Harmonic deformation, Huge, MeshLib `fresh`**: the like-for-like MeshLib path (factorization inside the clock) did not finish its one-hit, three warm calls and five samples within the 60 s cap in either round (hold f06), so there is no MeshLib number at Huge; only the prefactorized bound (`ml-prepared`, information only) is listed.
- **Simplification, Giant**: not run. Crater takes about 11 s per call there, and the Manifold tolerance search (bisection for 50 % of the triangles) did not finish within 92 s, so there is no Manifold tolerance for Giant.
- **Agreement at Huge and Giant** covers the processing features (cleanup, orientation, subdivision, repair, hull, level set, slice) plus duplicate points and plane split. Similarity, deformation, simplification and radius outliers at Giant (and similarity, deformation, simplification at Huge) have no Crater reference yet; their agreement rows stop at Medium or Huge.
- **x10** was not measured.

# Bounded native smoothing pool

2026-09-07, `5aa16c5` plus the bounded-pool candidate, Ryzen 9 7950X / Windows.
This changes scheduling, not smoothing mathematics or source/output ownership.
For 4,096 through 65,536 vertices, a shared four-worker Rayon pool is entered
once per operation. Caller pools with four or fewer workers are preserved.
Small remains serial; larger meshes retain the caller's pool. Wasm is unchanged.
Pool creation failure falls back to the existing scheduling. The first applicable
preparation includes pool initialization; it is not a per-pass allocation.

The vertex-count policy is a measured heuristic, not a universal hardware or
valence optimum. The shared pool adds four native threads and may contend across
simultaneous smoothing calls. Concurrent correctness is tested, but mixed-library
concurrent throughput and other hardware have not been benchmarked.

## Serialized baseline A/B

Saved accepted baseline:
`.local/smoothing-threads-af26647/photonmesh-baseline.exe`.
Runner `.local/smoothing-displacement-ab.mjs`, output
`.local/smoothing-bounded-pool-5aa16c5/`. Both binary/scale orders, 20 warmups,
101 Small/Medium or 11 Huge/Giant samples; 48 processes, identical final position
hashes for every matching workload. No concurrent tests/builds or outlier removal.
Background desktop activity is uncontrolled. The maximum caller pool remains 16.

Median milliseconds, baseline -> candidate:

| Scale / passes | Round 0 | Round 1 |
| --- | ---: | ---: |
| Medium / 1 | .1941 -> .1136 | .1938 -> .1184 |
| Medium / 3 | .3067 -> .1475 | .2869 -> .1513 |
| Medium / 10 | .6502 -> .3007 | .6257 -> .2980 |
| Medium / 50 | 2.8059 -> 1.2832 | 2.7058 -> 1.1375 |
| Huge / 1 | 1.1710 -> 1.1196 | 1.1156 -> 1.0775 |
| Huge / 50 | 10.7898 -> 10.8605 | 11.0337 -> 10.3994 |
| Giant / 1 | 5.3170 -> 5.4104 | 5.1457 -> 5.1880 |
| Giant / 50 | 74.3355 -> 73.1740 | 72.8293 -> 73.1063 |

Medium one-shot, median, p95 and p99 improve at all four pass counts in both
orders. Small timings are broadly unchanged with mixed tails; its one-pass p99
is worse in both rounds. Giant one-pass median/tails are slightly worse in both
rounds despite not entering the bounded pool. Huge 50-pass tails are mixed.
This is a targeted Medium improvement, not a general all-scale speedup.

All 18 focused smoothing tests pass, including uneven one-versus-sixteen-worker
partitions, concurrent prepared calls, all-policy/report parity, non-manifold
constraints and non-finite result rejection.

## Native competitor comparison

The 101-sample development run in
`.local/smoothing-medium-bounded-5aa16c5-screen/` validates all 24 final outputs
against the independent scalar reference. Medium median improves relative to
MeshLib, while Trueform remains faster on shorter operations and 50-pass p99.
The matched contract, import checks, source copy timing and native finite-check
asymmetry remain those in `SMOOTHING_SMALL_NATIVE_SCREEN.md` and
`SMOOTHING_NATIVE_CONTRACT.md`. This is prepared position-only smoothing, not
end-to-end Boolean or full diagnostic mesh materialization.

Raw distributions, final positions, input/binary hashes and source status are
retained locally. These development results are not certified feature-matrix
additions; the published CPU total remains 93/102. No Manifold smoothing or GPU
speed claim follows from this experiment.

## 10,000-sample follow-up

Completed serialized development campaign:
`.local/smoothing-medium-bounded-5aa16c5-10k/`, 24 processes, two opposite
library/pass orders, one separate one-shot and 20 warmups before 10,000 timed
calls each. All 24 final outputs pass the independent reference tolerance;
maximum coordinate error is approximately 1.065e-6 (MeshLib). Full per-tick
output certification remains outside this development protocol.

Fixed final round, milliseconds (not best-of-two):

| Passes | Library | One-shot | Median | p95 | p99 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | PhotonMesh | .1845 | .0519 | .1134 | .1815 |
| 1 | Trueform | .1081 | .0360 | .0410 | .0441 |
| 1 | MeshLib | .1741 | .0654 | .1197 | .1574 |
| 3 | PhotonMesh | .1827 | .0964 | .1640 | .2134 |
| 3 | Trueform | .1606 | .0793 | .0881 | .0975 |
| 3 | MeshLib | .2942 | .1669 | .2179 | .2534 |
| 10 | PhotonMesh | .4039 | .2642 | .3323 | .3815 |
| 10 | Trueform | .3086 | .2326 | .2509 | .2660 |
| 10 | MeshLib | .7080 | .4942 | .5717 | .6084 |
| 50 | PhotonMesh | 1.3223 | 1.1094 | 1.2095 | 1.3737 |
| 50 | Trueform | 1.1813 | 1.1051 | 1.1678 | 1.2161 |
| 50 | MeshLib | 2.7683 | 2.4073 | 2.6162 | 2.7333 |

PhotonMesh's final-round median multiplier versus MeshLib is 1.26x / 1.73x /
1.87x / 2.17x for 1 / 3 / 10 / 50 passes. All three warm statistics beat MeshLib
for 3, 10 and 50 passes in both orders. One-pass p99 loses in the final round;
one-shot is also mixed. Trueform retains all four warm-statistic wins in both
orders: near median parity at 50 passes is not a p95/p99 win. For example,
round-0 50-pass PhotonMesh p99 is 1.9311 ms versus Trueform's 1.2111 ms.

The bounded scheduling change is retained for its baseline Medium improvement,
not as completion of the competitor smoothing gate. The preceding broad A/B
is short-run, not a 10k baseline comparison. Full-report policy throughput,
unprepared end-to-end cost, concurrent throughput and other hardware still need
coverage. Final focused clippy passes with warnings denied.

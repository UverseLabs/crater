# Original prepared plane-slice callers under quiet CPU conditions (2026-11-29)

One immutable deformed sphere was prepared before the clock. Each timed call returns one newly allocated contour with its points, segments, source-triangle IDs and diagnostics. Crater uses its original W15 prepared caller with 16 workers. The stock source diff from 8f3e29db consists of the crate rename and the 16-worker default becoming configurable. The two comparator programs are the native MeshLib 3.2.0.29 EdgePoint contour with AABB preparation and Manifold plane slice with its collider prepared. The two W15 sphere fixture directories contain identical bytes. Each engine returns one closed contour. MeshLib includes the closing point twice.

## Measurements on 2026-11-29

| Input | Crater release ms | Current Crater ms | MeshLib ms | Manifold ms |
|---|---:|---:|---:|---:|
| small | 0.01050 | 0.00680 | 0.01470 | 0.00530 |
| medium | 0.05180 | 0.037675 | 0.04310 | 0.03630 |
| huge | 0.12262 | 0.06260 | 0.15475 | 0.20710 |

Two reciprocal process orders were retained, with 600 post-warmup observations per lane-round. The original estimators are recorded in the JSON. For every admitted process, the preceding ten-second total CPU mean and actor-subtracted background during the call were each at most 20%. No compiler or linker was observed during an accepted member. The archive includes admissions, timestamps, process CPU accounting and the individual warm durations available from Crater and Manifold. MeshLib records the run median and tails.

The preceding shared-host campaign includes four ordinary integration tests, 10,800 public checks, 5,400 typed errors, and 4,800 moving oblique responses matched to cold geometry. The regular/long fan, alternating axes, repeated and caller-mutated outputs add 288 native field comparisons to the cold reference. Every ordered allocator trace and peak on the 27 unconstrained original cohorts agrees with released behavior. The archived allocator suite was then replayed in 144 independent process pairs on the actual released and selected native products. Both returned identical geometry in 86 cases, the same typed errors in 18, and the same process exit and diagnostic in 40. The two executables matched on fresh and retained destination allocations on both sides of the recorded boundaries. Full allocation outcomes

The fixed Medium oblique call also improved in both earlier reciprocal visits. Sweeping seven different heights increased medians from 0.03860 to 0.03950 and 0.03985 ms on the shared host. The optimization reuses numbering only when the complete sorted crossing classifications agree. Geometry, source allocations and link generation still run for each requested plane.

# Prepared oriented-point reconstruction

The released development baseline is `f4a9299e`. Its crate tree is identical
to the tested `52c8fc76` release. The native Crater driver links that retained
library and runs the normal prepared reconstruction call on the same input
bytes supplied to MeshLib 3.2.0.29. Each Crater process performed one first
call and two further calls. MeshLib records its own first call and warm sample
list. All six measurements used one shared benchmark hold on Windows.

| Input | Crater warm median | MeshLib fusion | MeshLib local | Crater / fusion / local triangles |
| --- | ---: | ---: | ---: | --- |
| Small, 482 samples, 32³ | 131.46 ms | 7.50 ms | 1.19 ms | 19,808 / 6,332 / 960 |
| Medium, 15,202 samples, 64³ | 3,027.68 ms | 48.61 ms | 28.95 ms | 94,464 / 31,392 / 29,892 |

Fusion uses matching voxel scale and a different fitted field. Local
triangulation connects the original points. Its Medium mesh has 452 boundary
edges. The Crater calls preserve the released 3,180,297 and 148,726,951
neighbor visits. First calls, raw warm observations, executable hashes and
input digests appear in `current-comparator.json`.

## Where the released CPU spends time

The profiled release module used separate clocks around grid fitting,
extraction, topology, vertex provenance, triangle provenance and source
residuals. Each process ran three complete reconstructions. The two warm
observations had median grid times of 61.49 ms on Small and 2,201.58 ms
on Medium, against complete-call medians of 94.39 and 2,392.47 ms. The
profile is recorded in `baseline-phases.json`.

An independent counter build observed 144,804,940 Medium grid visits
and 148,726,951 visits over the entire call. The search evaluated
60,312,583 scaled Euclidean norms, of which 14,168,722 satisfied its
current cutoff. It reached 61,258,009 terminal nodes. The Small call
evaluated 1,632,419 norms over 3,180,297 visits. Its complete field,
output, and error controls are maintained on the published baseline.
The structural run records counts in `traversal-counts.json`.

Two standalone controls support testing alternative traversal implementations.
`python trace-oracle.py` compares every visited node and ranked neighbor on
360 searches of the bundled Small positions with four additional exact ties
and signed zeros. It independently sorts the entire cloud by scaled distance
and source index. `python arithmetic.py` exercises 210,000 inputs with exact
cutoff ties and a wide range of exponents. Its recorded bounds describe the
sampled arithmetic and do not establish whole-operation equivalence.

## Search representation experiments

The balanced tree stores nodes in preorder. For clouds with at most 2³⁰
prepared samples, source `82ea9102` uses the node’s 16 bytes for the
sample index, split axis and three original binary32 coordinates. Child
ranges follow from the unchanged median partitions. Larger clouds keep
the original full-width sample index. Both encodings retain the original
distance operations, tie order and visit counter.

The reciprocal module screens summarize warmed complete prepared calls
after a separate first call. On a shared host the pivot prototype measured
87.47 → 80.82 ms on Small (eight warm calls per version) and 2,231.90 →
1,922.48 ms on Medium (two per version). Both orderings improved. Three
other screens tested a cheaper work-budget branch, a truncated split
coordinate and linear-time median selection during preparation. None
improved Medium in both orderings. The source variants, first calls,
stage clocks, full return hashes and all 64 ordinary result checks for
each variant are in `diagnostic-screens.zip`. These are instrumented
prototype measurements. The production candidate has its own release
build and comparison.

## MeshLib comparison on the matching point clouds

The 12 groups in `meshlib-matched.zip` measure weighted fusion on all four
tiers, plus local triangulation on Small and Medium. Each has a one-cloud
and ten-cloud result. The ten-cloud driver retains all ten returned meshes.
Entry load was 78.3% for this shared-host hold.

| Input | Fusion faces per cloud | One cloud median ms | Ten clouds median ms |
| --- | ---: | ---: | ---: |
| Small | 6,332 | 5.01 | 45.37 |
| Medium | 31,392 | 43.44 | 400.41 |
| Huge | 73,856 | 265.57 | 2,855.02 |
| Giant | 134,732 | 844.07 | 7,854.27 |

Small and Medium have nine warm one-cloud and five warm ten-cloud observations.
Huge and Giant each have two warm observations per row. The archive includes
process-first calls, raw samples, exact input hashes and every output count.

## Release output verification

The native release suite passed all 13 ordinary reconstruction tests. The
held timing check for prepared versus one-shot calls also passed. The public
driver linked the same release library and matched all 16 original option
configurations at 1, 2, 7 and 32 workers. This covers the complete successful
geometry, topology, source provenance, residuals, reports, and exact errors.
The scalar-field driver compiled the same module with a binary64 grid dump.
All six complete fields matched the independently exhaustive neighbor-search
reference at all four widths. Both pivot encodings passed the signed-zero,
subnormal, high-index, and configured-visit controls.
`release-checks.zip` contains the drivers, source pins, output hashes,
original references, and test transcripts.

## Release-library calls

The source candidate is `82ea9102`. The published release baseline is `f4a9299e`. Each reciprocal one-shot call includes preparing the input, sampling the field, extracting and auditing the mesh, and constructing provenance and fidelity reports. Ten-copy calls retain ten complete results. Prepared calls have a separate timing series in `complete-call-summary.json`. The host entry load ranged from 78.3% to 100.0%. Full distributions are in the accompanying JSON, including process-first medians and nearest-rank p95 and p99. With two warm calls, both tail values equal the observed maximum.

| Input | Copies | Released median ms | Candidate median ms | Ratio | Warm calls per version | MeshLib fusion median ms | Crater / fusion faces per cloud |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small | 1 | 92.37 | 85.13 | 1.09× | 12 | 5.01 | 19,808 / 6,332 |
| Small | 10 | 889.35 | 825.87 | 1.08× | 6 | 45.37 | 19,808 / 6,332 |
| Medium | 1 | 2,518.17 | 2,093.27 | 1.20× | 6 | 43.44 | 94,464 / 31,392 |
| Medium | 10 | 22,628.71 | 19,476.57 | 1.16× | 2 | 400.41 | 94,464 / 31,392 |

For Huge (96³) and Giant (128³), the default call reports `WorkLimitExceeded { consumed: 2000000001, limit: 2000000000 }` on the first requested cloud. The published baseline and candidate have the same typed outcome. The Giant ten-cloud check runs the ordinary one-shot API in order and stops on member one. It prepares each cloud when submitting its request. The historical driver retained ten prepared models before submitting its first request. Both comparisons record error outcomes. MeshLib fusion returns a mesh at each size. Its voxel-weighted field, extraction and face density differ from Crater’s. MeshLib local triangulation connects the original points and can leave open edges. These CPU-only comparisons also include the native library’s default threading behavior.

Run `python verify.py` beside the archives to check the 64 ordinary API records and 24 exhaustive scalar field records and regenerate checks against the raw measured returns and distributions. The payload checks include positions, winding, source weights and provenance, residual statistics, topology, ordinary configured limits and visited nodes.

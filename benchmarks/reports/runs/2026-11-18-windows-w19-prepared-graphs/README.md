# Prepared binary and self-intersection graphs

The selected Crater implementation had a lower warmed median than the published release in 16 of 16 cells. The previous-to-selected median ratio ranged from 1.10× to 2.49×. Crater had the lowest median among all native exporters in 0 cells. The benchmark used two opposite process orders on a shared Windows host, with 68.4% to 100.0% CPU occupancy at the start of a group.

Both prepared public Crater queries return ordered source features, barycentrics, paths and diagnostics. MeshLib and Trueform return native polylines. The signed f32 Crater curve coordinates and complete Crater output fingerprints matched the published observations in every cell. The peer curves also matched their archived exports byte for byte. The verified maximum aligned peer displacement was 1.20137002293744e−7 fixture units. Trueform returned one occurrence per Crater path. MeshLib returned both copies of each self path. The two binary exports had matching path multiplicities. [Cross-engine geometry certificates](../2026-11-18-windows-graph-inline-comparator/geometry.json)

Each ×10 sample measures ten successive complete queries, retaining all ten results to the end of the timed interval. Collider construction preceded the clock. The driver compared all ten Crater values on its last observation. Crater and Trueform each used 16 workers. MeshLib used its SDK default. The graph-returning API runs on CPU.

## Warm medians in milliseconds

| Query | Tier | Copies | Previous Crater | Selected Crater | MeshLib | Trueform | Previous / selected | Fastest exporter / selected | Warm n per implementation |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Binary | Small | 1 | 11.011 | 6.897 | 0.195 | 2.383 | 1.60× | 0.03× | 202 |
| Binary | Small | 10 | 111.325 | 72.963 | 2.023 | 31.892 | 1.53× | 0.03× | 202 |
| Binary | Medium | 1 | 8.543 | 4.633 | 0.717 | 4.786 | 1.84× | 0.15× | 122 |
| Binary | Medium | 10 | 74.878 | 39.766 | 6.493 | 47.508 | 1.88× | 0.16× | 122 |
| Binary | Huge | 1 | 34.503 | 13.875 | 3.461 | 13.426 | 2.49× | 0.25× | 38 |
| Binary | Huge | 10 | 250.456 | 147.236 | 31.134 | 142.573 | 1.70× | 0.21× | 38 |
| Binary | Giant | 1 | 66.397 | 30.720 | 10.208 | 19.208 | 2.16× | 0.33× | 22 |
| Binary | Giant | 10 | 541.960 | 302.894 | 74.332 | 244.738 | 1.79× | 0.25× | 22 |
| Self | Small | 1 | 2.649 | 2.415 | 0.641 | 2.946 | 1.10× | 0.27× | 202 |
| Self | Small | 10 | 27.507 | 23.838 | 6.339 | 40.616 | 1.15× | 0.27× | 202 |
| Self | Medium | 1 | 11.351 | 7.917 | 6.301 | 21.733 | 1.43× | 0.80× | 122 |
| Self | Medium | 10 | 119.494 | 81.620 | 69.163 | 193.063 | 1.46× | 0.85× | 80 |
| Self | Huge | 1 | 114.683 | 94.481 | 41.719 | 175.656 | 1.21× | 0.44× | 38 |
| Self | Huge | 10 | 1,077.848 | 894.436 | 433.323 | 1,664.774 | 1.21× | 0.48× | 8 |
| Self | Giant | 1 | 1,442.113 | 1,180.687 | 271.996 | 734.751 | 1.22× | 0.23× | 10 |
| Self | Giant | 10 | 14,047.310 | 11,133.553 | 2,408.631 | 7,444.613 | 1.26× | 0.22× | 2 |

The complete native distributions contain each first observation and every warmed sample. Quantiles use nearest ranks pooled across both process orders. Giant self ×10 has only two warmed batch observations per implementation. [Warm and first-call summaries](paired-summary.json) · Raw timed calls

## Return values and release tests

The actual native release library returned all 72 graph fingerprints, work counters and signed curve buffers in the original order at 1, 2, 7 and 32 workers. Its 848 configured option and limit records matched byte for byte. The 276 live-heap cases and 368 non-reclaiming arena cases preserved the original process status, typed errors and returned data. The Wasm release library returned all 18 complete graphs and reproduced 128 arena results. Both release Wasm products built. The separate source profile explains why Wasm keeps the general line–plane calculation. Profiles and numerical tests · Independent output and timing receipts

Run `python verify.py` from this directory to validate the 32 process groups, pooled numerical distributions, binary identities and exact curve buffers against the published reference. Complete curve buffers

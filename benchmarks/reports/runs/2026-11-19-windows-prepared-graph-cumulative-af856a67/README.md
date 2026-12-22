# Cumulative prepared graph comparison

Both native executables ran the complete public Small binary `trace_intersection` call with two immutable prepared meshes. Every candidate retained its full Crater graph through the end of the timed group. All Crater graphs matched the existing source occurrences, binary64 positions, topology, raw path order and diagnostics. Each library’s exported f32 curve coordinates reproduced its archived geometry. MeshLib and Trueform return native curve exports. The closest corresponding coordinate displacement on this fixture is covered by the original independent certificates. [Curve geometry certificates](../2026-11-18-windows-graph-inline-comparator/geometry.json)

| Queries | 2c6e5c98 | af856a67 | MeshLib | Trueform | Previous / current | Warm observations per library |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9.8651 | 2.5636 | 0.1994 | 2.4852 | 3.85× | 122 |
| 10 | 102.2665 | 22.6171 | 1.9254 | 36.2969 | 4.52× | 26 |

All times are nearest-rank pooled warm medians in milliseconds across two reversed orders. Default native thread pools were used by each library. Candidate Crater beat its predecessor in both process orders for both batch sizes. MeshLib was fastest on both workloads. At ten queries Crater was faster than Trueform in both orders. Their single-query rank reversed between orders. [First calls, process medians and tails](summary.json) · Raw observations

The production core SHA-256 values were `9d8df28cc43fe9ce4d1167ef8defcd3993680182dc77d173c20a2922fa9e93fa` (2c6e5c98) and `cef8167aa7df9f362660fbf52711207243e570a976cf3e2a2731664b9db970ca` (af856a67). Both have default/gpu features, opt-level 3, disabled debug assertions and a non-test library target. The old library was produced by Cargo test --no-run, the new by Cargo build --lib. Their Rayon dependency identities differ. The separate 5033dc4d comparison measures the scheduling change under matching build profiles. Compiler and binary provenance

Run `python verify.py` to reproduce distributions from per-process samples and verify the complete output hashes and signed curve bytes. Native executable identities · Exported streams

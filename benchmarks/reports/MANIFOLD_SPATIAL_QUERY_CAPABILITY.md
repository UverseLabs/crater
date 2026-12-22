# Manifold spatial-query capability correction

Audited source: Manifold `0d9abcd72a95a7b3c0ee937e16b644ef4028d40f`, the
`3.5.1-reported master` pin enforced by
[the adapter CMake configuration](../adapters/manifold-nonboolean/CMakeLists.txt).
This is a source audit, not a measured performance or equivalence certificate.

The previous registry statement that this pin has no native raycast API was
incorrect. `Manifold::RayCast(origin, endpoint)` is public in
`include/manifold/manifold.h:190`. It uses the maintained collider and returns
sorted all-hits (`src/boolean3.cpp:592`). `RayHit::distance` is a segment
parameter in the inclusive interval [0, 1]
(`include/manifold/common.h:179`). A bounded first-hit adapter can select the
first result and convert the parameter to distance. Selection, conversion and
any adapter-parallel scalar batching belong inside the timed operation. Input,
endpoint, nearest-hit and source-face semantics still require certification.
This does not establish native closest-point support.

`Warp` and `WarpBatch` are also public. `WarpBatch` copies the implementation
(`src/manifold.cpp:609`) and its maintenance calls `SortGeometry`
(`src/impl.cpp:581`). That sorts vertices/faces and builds a new collider
(`src/sort.cpp:237`); it is not an exposed source-ID sparse refit API.
Private `Collider::UpdateBoxes` is not a public adapter contract. Native rebuild
cost is not itself a reason to exclude a correctly certified comparison.

The public mesh constructor rejects inputs that are not oriented 2-manifolds
and collapses degenerate triangles and unnecessary vertices
(`src/manifold.cpp:209`). Consequently it cannot automatically satisfy the
unrestricted triangle-soup and source-index preservation requirements of
[BCREFIT1](REFIT_COMPARISON_PROTOCOL.md). A closed, topology-verified
`WarpBatch` plus `RayCast` subset remains plausible, but requires certified
source-ID mapping through reindexing and exact-input preservation. It is not
implemented or timed by this correction.

The spatial-query registry entry is therefore `adapter-missing`, not a blanket
`unsupported-by-library`. Copies of the erroneous capability statement in
assembled reports must be corrected without changing their measured samples,
comparisons or publication flags. Historical input-specific rejection evidence
remains valid; an unsupported or unimplemented lane never counts as a speed win.

# Live facet-map redundancy: original-path proof and census

CPU development evidence, 2026-10-03, clean parent
`7409011d8069b0570984284b25a3d1603159cb19`.
**No runtime optimization, elapsed-time result or competitor gap closure.**
The selected historical matrix remains 178/186 parity-or-better with eight gaps.
Root alone executed builds/tests; a helper prepared source-only drafts.

## Source argument and preserved checks

The sole external-map duplicate lookup runs only when an affected face replaces
the absorbed indexed vertex high with the surviving indexed vertex low.
Its new complete sorted three-index key therefore contains low. Every active
face with that key uses low and, if incidence is complete, belongs to affected:
the sorted union of all active faces incident to low or high. The existing
outside-affected predicate must consequently be false.

This depends on exact active indexed incidence, not equal coordinates or a
geometric weld. Initialization visits each source face and distinct vertex once.
Every accepted apply removes deleted faces from all old vertices; each remapped
face is removed from all old vertices and inserted uniquely into all new ones.
Untouched rows remain unchanged. Source/storage IDs do not change.

The local `mapped_faces` duplicate check remains essential: two surviving
affected faces can acquire the same new key, as in a tetrahedron collapse.
Neither this check nor the link, policy, area, normal, quadric, channel,
provenance or output-report work is removed by this diagnostic. All original
live-map construction, lookups and updates still execute.

## Independent observational checks

Opt-in cfg(test) thread-local capture reconstructs complete active incidence and
facet rows from triangle storage at initialization, after every accepted apply,
and at every observed lookup. It uses its own sorting network and distinct
vertex walk, not production key/incidence/map builders. It independently
reconstructs the complete affected union and matching indexed faces.

Full original observer-off/on public results are compared bit-for-bit, including
channels, material IDs, provenance, report fields and topology signed volumes.
Coverage includes closed surfaces, disconnected shells, high valence,
unreferenced vertices, materials, indexed seams, repeated indices, collinear
faces, same/reversed duplicate facets, disconnected fans, open/non-manifold/
orientation-conflicting inputs, both placements and policy/quality variants.

Negative tests deliberately omit incidence/map membership, add a stale row, or
supply an incomplete affected union. The matching-row synthetic positive test
checks a real matching face is in affected. Frozen productive fixtures below
have no matching rows, so their zero outside matches alone would not prove the
general statement; the indexed-incidence argument and negative tests matter.

The private RAII guard is thread-affine (!Send/!Sync), refuses nested captures,
resets on unwind and does not clear a later scope after finish. Disabled hooks
do not reconstruct or allocate. These hooks do not exist in production builds.

## Actual original-path work census

Counts are source operations, **not emitted instructions, cache misses,
elapsed cost or predicted savings**. Construction entries count source-face
insertions; erase calls count removals plus remaps, insertion calls count remaps.
Snapshots count initial state plus each accepted apply.

| Frozen input | Initial entries/keys | Accepted/snapshots | Lookups | Matching faces | Erases | Inserts | Peak valence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube-grid-8 | 768/768 | 96/97 | 363 | 0 | 555 | 363 | 12 |
| sphere-deformed-24x12 | 528/528 | 132/133 | 452 | 0 | 716 | 452 | 24 |
| sheet-grid-8 | 128/128 | 23/24 | 56 | 0 | 88 | 56 | 8 |
| nonmanifold-grid-8 | 384/384 | 54/55 | 144 | 0 | 240 | 144 | 11 |

All independent reconstructions and complete-result comparisons passed.
Cube and sphere are admitted closed; sheet and non-manifold are not.
For each fixture erases = inserts + initial faces - achieved faces.

## Verification and binding

- Correctness-profile simplification library scope: 32 passed, 2 manual ignored.
- Explicit ignored `frozen_face_map_shadow_census`: 1 passed, all four inputs.
- Correctness-profile `mesh_simplify` integration: 19 passed, 1 manual ignored.
- `cargo clippy --profile correctness -p crater-mesh --lib --tests -- -D warnings`: passed.
- `git diff --check`: passed.

Private local plan/logs: `.local/simplification-face-map-shadow-7409011d/`.
SFP1 inputs were reused unchanged from the earlier four-fixture screen:

| Input | SHA-256 |
| --- | --- |
| cube-grid-8.sfp | 28ebeacb95671c63985001bf6c6a081313f5f22f966af7dcaaf4403a00da598e |
| sphere-deformed-24x12.sfp | 973983d4ed87baee14371a66ad5cd6018f3e0e56d5466f8195440f86de0d4c54 |
| sheet-grid-8.sfp | 05d1b7e417aa9936132e797fbf8271b017b6cf1422fd0693207d303c3ebabbe1 |
| nonmanifold-grid-8.sfp | d74bdc950117a62f6cdd779f24b33d6ce831fcf28a56a3b356a3356e8f337482 |

Test source hashes after root review/formatting:
`simplify_face_map_shadow.rs`:
`df406098d0df3c3bc7f924189a354a9a65d6f759dd51be57b7384de75d237625`;
`simplify_face_map_shadow_tests.rs`:
`f64004bae59ccb1aebc16ffed12104e8f361492493eebb372359340a65c6f9b0`.

## Next actual runtime screen

This supports a separately frozen candidate that omits the live map only on
initially admitted closed inputs, retains original initial topology hashing and
the irregular path, and keeps the local duplicate check. Route once into
compile-time-specialized loop/validate/apply code; do not duplicate initialization
or add per-face dynamic routing. Preserve an original-map reference mode.

That candidate needs full-result equivalence and fresh immutable Release
control/candidate builds, four-fixture order-balanced timings and quality audits.
No timing from the rejected indexed-hash candidate may be reused. A passing
development screen is not a native competitor certificate or a closed gap.

// Only a guard for CURRENT PhotonMesh/PhotonMesh development timing. Historical
// geometry certificates remain replayable without these newer capture markers.
import assert from 'node:assert/strict';

export const SIMPLIFICATION_RICH_TIMED_SCOPE =
  'fresh-source-full-rich-simplification-and-owned-mesh-extraction';

export function assertCurrentSimplificationResultObserved(report) {
  assert.equal(report.library, 'photonmesh', 'rich-result marker is a PhotonMesh A/B contract');
  assert.equal(report.rich_output_observed, true, 'current simplification A/B requires a full-result timing barrier');
  assert.equal(report.timed_scope, SIMPLIFICATION_RICH_TIMED_SCOPE,
    'current simplification A/B requires the same rich-result timed scope');
}

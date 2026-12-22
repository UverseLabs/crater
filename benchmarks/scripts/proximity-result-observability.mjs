// Full-result observation guards for current runs, not historical replay.
import assert from 'node:assert/strict';

export const PROXIMITY_RICH_TIMED_SCOPE = 'prepared-fresh-full-rich-minimum-proximity-query';

export function assertCurrentProximityResultObserved(report, { sourceState = null, buildFlags = null } = {}) {
  assert.equal(report.library, 'photonmesh', 'rich-result timing guard is PhotonMesh-only');
  assert.equal(report.rich_output_observed, true, 'current proximity timing requires a full-result barrier');
  assert.equal(report.timed_scope, PROXIMITY_RICH_TIMED_SCOPE, 'current proximity timing requires the rich query scope');
  assert.match(report.binary_source_state, /^[0-9a-f]{40}-(?:clean|dirty)$/, 'full embedded source identity required');
  assert.equal(report.build_profile, 'release', 'current proximity timing requires Release');
  assert.ok(typeof report.build_flags === 'string' && report.build_flags.length <= 16384,
    'bounded build flags required');
  assert.match(report.build_flags,
    /^Cargo\.toml profile\.release; CARGO_ENCODED_RUSTFLAGS_HEX=(?:[0-9a-f]{2})*; CARGO_PROFILE_RELEASE_OVERRIDES_HEX=(?:[0-9a-f]{2})*$/,
    'complete embedded Release flag declaration required');
  if (sourceState !== null) assert.equal(report.binary_source_state, sourceState, 'producer source identity changed');
  if (buildFlags !== null) assert.equal(report.build_flags, buildFlags, 'old/new timing build flags differ');
  return Object.fromEntries(['rich_output_observed', 'timed_scope', 'binary_source_state', 'build_profile', 'build_flags']
    .map(key => [key, report[key]]));
}

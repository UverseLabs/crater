// Current harness marker guards; synthetic metadata is not timing evidence.
import assert from 'node:assert/strict';
import test from 'node:test';
import { assertCurrentProximityResultObserved, PROXIMITY_RICH_TIMED_SCOPE }
  from './proximity-result-observability.mjs';

const commit = '1'.repeat(40);
const flags = 'Cargo.toml profile.release; CARGO_ENCODED_RUSTFLAGS_HEX=; CARGO_PROFILE_RELEASE_OVERRIDES_HEX=';
const accepted = () => ({ library: 'photonmesh', rich_output_observed: true,
  timed_scope: PROXIMITY_RICH_TIMED_SCOPE, binary_source_state: `${commit}-clean`,
  build_profile: 'release', build_flags: flags });
function rebound(value) {
  const bytes = Buffer.from(JSON.stringify(value));
  return JSON.parse(bytes);
}
function pair(a, b) {
  const first = assertCurrentProximityResultObserved(rebound(a));
  return assertCurrentProximityResultObserved(rebound(b), { buildFlags: first.build_flags });
}
test('corrected old/new harness accepts both orders with distinct embedded source identities', () => {
  const old = accepted(), next = accepted(); next.binary_source_state = `${'2'.repeat(40)}-dirty`;
  assert.doesNotThrow(() => pair(old, next)); assert.doesNotThrow(() => pair(next, old));
});
test('legacy/legacy and mixed legacy/rich current timing fail closed in both orders', () => {
  const legacy = accepted(); delete legacy.rich_output_observed; delete legacy.timed_scope;
  for (const [a, b] of [[legacy, legacy], [legacy, accepted()], [accepted(), legacy]])
    assert.throws(() => pair(a, b), /full-result barrier/);
});
test('serialized missing or malformed full-result scope/observation cannot pass', () => {
  for (const field of ['rich_output_observed', 'timed_scope']) for (const value of
    [undefined, null, false, 1, 'true', 'prepared-scalar-distance-only', {}]) {
    const raw = accepted(); raw[field] = value;
    assert.throws(() => assertCurrentProximityResultObserved(rebound(raw)));
  }
});
test('build profile, complete source stamp and complete flags are mandatory', () => {
  for (const [field, values] of [
    ['build_profile', [undefined, null, 'debug', 'correctness']],
    ['binary_source_state', [undefined, null, commit, 'unknown', 'short-clean', `${commit}-dirty-development`]],
    ['build_flags', [undefined, null, '', 'release', flags + '; omitted-overrides', flags + '0', 'x'.repeat(16385)]],
  ]) for (const value of values) {
    const raw = accepted(); raw[field] = value;
    assert.throws(() => assertCurrentProximityResultObserved(rebound(raw)));
  }
});
test('current A/B cannot mix valid but different flag declarations', () => {
  const changed = accepted(); changed.build_flags = flags + '4142';
  for (const [a, b] of [[accepted(), changed], [changed, accepted()]])
    assert.throws(() => pair(a, b), /old\/new timing build flags differ/);
});
test('clean campaign binds producer identity to the independently supplied commit', () => {
  assert.doesNotThrow(() => assertCurrentProximityResultObserved(accepted(), { sourceState: `${commit}-clean` }));
  for (const binary_source_state of [`${commit}-dirty`, `${'2'.repeat(40)}-clean`])
    assert.throws(() => assertCurrentProximityResultObserved({ ...accepted(), binary_source_state },
      { sourceState: `${commit}-clean` }), /producer source identity changed/);
});
test('capture preserves markers verbatim without mutating input or inventing rich parity', () => {
  const raw = accepted(), before = JSON.stringify(raw), capture = assertCurrentProximityResultObserved(raw);
  const { library, ...metadata } = raw;
  assert.equal(library, 'photonmesh');
  assert.deepEqual(capture, metadata); assert.equal(JSON.stringify(raw), before);
  assert.equal(capture.rich_report_parity, undefined);
  assert.throws(() => assertCurrentProximityResultObserved({ ...raw, library: 'meshlib' }), /PhotonMesh-only/);
});

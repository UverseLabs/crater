import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import {
  collisionOraclePairs, decodeCollisionFixture, decodeCollisionTrace,
  encodeCollisionFixture, encodeCollisionOracleTrace, frozenCollisionFixture,
  frozenSheetCollisionFixture,
  properTransversePair, sha256,
} from './collision-workloads.mjs';
import { validateCollisionMoving } from './validate-collision-moving.mjs';

const inputHash = '68de181564bd92b1e71959b7706be6b6e3735e2b8bf84a86f96ba90c78a171a7';
const oracleHash = '7e607c3e2c417fd7957b16b5c3e14f8cffc4850ff361fec7905ae50ca422a285';

test('independent strict triangle oracle admits transverse and separated cases', () => {
  const a = [[-1, -1, 0], [1, -1, 0], [.2, 1, 0]];
  assert.equal(properTransversePair(a,
    [[0, -.5, -1], [0, -.5, 1], [0, .5, .5]]), true);
  assert.equal(properTransversePair(a,
    [[3, -.5, -1], [3, -.5, 1], [3, .5, .5]]), false);
  assert.equal(properTransversePair(a,
    [[-.8, -1, 0], [1.2, -1, 0], [.2, 1, 0]]), false);
});

test('independent oracle admits every open and nonmanifold probe face', () => {
  const vertices = [[-1, -1, 0], [1, -1, 0], [0, 1, 0],
    [0, 0, 1], [0, 0, -1]];
  const faces = [[0, 1, 2], [1, 0, 3], [0, 1, 4]];
  const cutter = [[.2, -.7, -1], [.2, -.7, 1], [.2, .4, .2]];
  assert.deepEqual(faces.map(face => properTransversePair(
    face.map(index => vertices[index]), cutter)), [true, true, true]);
});

test('frozen indexed cubes are closed and consistently oriented', () => {
  const fixture = frozenCollisionFixture();
  for (const mesh of [fixture.a, fixture.b]) {
    assert.equal(mesh.vertices.length, 8);
    assert.equal(mesh.faces.length, 12);
    const edges = new Map();
    for (const [a, b, c] of mesh.faces) {
      for (const [from, to] of [[a, b], [b, c], [c, a]]) {
        const key = [Math.min(from, to), Math.max(from, to)].join(':');
        const directions = edges.get(key) ?? [];
        directions.push(from < to ? 1 : -1);
        edges.set(key, directions);
      }
    }
    assert.equal(edges.size, 18);
    for (const directions of edges.values()) assert.deepEqual(directions.sort(), [-1, 1]);
  }
  assert.equal(new Set(fixture.poses.map(pose => pose.join(','))).size, 10_021);
});

test('frozen open and nonmanifold moving sheet has pinned all-pose oracle', () => {
  const fixture = frozenSheetCollisionFixture();
  assert.equal(fixture.a.vertices.length, 160);
  assert.equal(fixture.a.faces.length, 80);
  assert.equal(fixture.b.faces.length, 1);
  assert.equal(fixture.poses.length, 10_021);
  for (let tile = 0, faceOffset = 0; tile < 32; ++tile) {
    const count = tile % 2 === 0 ? 2 : 3;
    for (const face of fixture.a.faces.slice(faceOffset, faceOffset + count)) {
      assert.ok(face.every(index => Math.floor(index / 5) === tile));
    }
    faceOffset += count;
  }
  const input = encodeCollisionFixture(fixture);
  assert.equal(input.length, 123_204);
  assert.equal(sha256(input),
    '63fbe2652bf316dc8895e48ce21cccf661d74bb8a9ad56fe4266ace961b75301');
  assert.deepEqual(decodeCollisionFixture(input), fixture);
  const trace = encodeCollisionOracleTrace(fixture);
  assert.equal(trace.length, 190_404);
  assert.equal(sha256(trace),
    '6318b9f4709a29cc1f05722700529d3dd35975b2d1f593428287a1a88d48266f');
  const counts = [0, 0, 0, 0];
  const distribution = [0, 0, 0, 0];
  for (const [index, pairs] of decodeCollisionTrace(trace, fixture).entries()) {
    counts[index % 4] += pairs.length;
    ++distribution[pairs.length];
  }
  assert.deepEqual(counts, [6265, 6262, 0, 6262]);
  assert.deepEqual(distribution, [2505, 0, 3759, 3757]);
});

test('frozen input and all-pose face-pair oracle hashes stay pinned', () => {
  const fixture = frozenCollisionFixture();
  const input = encodeCollisionFixture(fixture);
  assert.equal(input.length, 120_756);
  assert.equal(sha256(input), inputHash);
  assert.deepEqual(decodeCollisionFixture(input), fixture);
  const trace = encodeCollisionOracleTrace(fixture);
  assert.equal(trace.length, 641_372);
  assert.equal(sha256(trace), oracleHash);
  const records = decodeCollisionTrace(trace, fixture);
  assert.equal(records.length, 10_021);
  assert.equal(records.reduce((count, pairs) => count + pairs.length, 0), 75_160);
  assert.deepEqual([0, 1, 2, 3].map(index => records[index].length), [10, 10, 0, 10]);
  for (const index of [0, 1, 2, 3, 100, 9999, 10_020]) {
    assert.deepEqual(records[index], collisionOraclePairs(fixture, index));
  }
});

test('trace reader rejects duplicate, truncated and trailing native output', () => {
  const fixture = frozenCollisionFixture();
  const trace = encodeCollisionOracleTrace(fixture);
  const duplicate = Buffer.from(trace);
  duplicate.writeUInt32LE(duplicate.readUInt32LE(12), 20);
  duplicate.writeUInt32LE(duplicate.readUInt32LE(16), 24);
  assert.throws(() => decodeCollisionTrace(duplicate, fixture), /unsorted or repeated pair/);
  assert.throws(() => decodeCollisionTrace(trace.subarray(0, -1), fixture), /short pairs/);
  assert.throws(() => decodeCollisionTrace(Buffer.concat([trace, Buffer.from([0])]), fixture),
    /trailing collision trace bytes/);
});

test('native report validator binds both producers to every oracle record', () => {
  const fixture = frozenCollisionFixture();
  const input = encodeCollisionFixture(fixture);
  const trace = encodeCollisionOracleTrace(fixture);
  const manifest = JSON.parse(fs.readFileSync(new URL('../collision-moving-workload-v1.json',
    import.meta.url)));
  const base = {
    schema: 'photonmesh-collision-moving-cube-1',
    feature: 'collision.triangle-mesh', case: manifest.case,
    input_format: manifest.input_format, output_format: manifest.output_format,
    input_sha256: manifest.input_sha256, trace_sha256: manifest.oracle_sha256,
    poses: 10_021, warmup: 20, samples: 10_000, outputs_checked: 10_021,
    exact_result_cache_hits: 0, one_shot_ms: .02, preparation_ms: .1,
    warm_ms: Array(10_000).fill(.01),
  };
  const photon = { ...base, library: 'photonmesh', source_state: `${'a'.repeat(40)}-clean`,
    build_profile: 'correctness' };
  const meshlib = { ...base, library: 'meshlib',
    meshlib_revision: '9009f67556f9d24ef9747a9292d1a0383b54bd03',
    build_configuration: 'Release' };
  const entries = [{ report: photon, trace }, { report: meshlib, trace }];
  assert.equal(validateCollisionMoving(input, entries, manifest).results.length, 2);
  const bad = Buffer.from(trace);
  bad.writeUInt32LE(11, 8);
  assert.throws(() => validateCollisionMoving(input,
    [{ report: photon, trace: bad }, entries[1]], manifest));
});

test('sheet report validator accepts the expanded schema and rejects a missing source pair', () => {
  const fixture = frozenSheetCollisionFixture();
  const input = encodeCollisionFixture(fixture);
  const trace = encodeCollisionOracleTrace(fixture);
  const manifest = JSON.parse(fs.readFileSync(new URL('../collision-sheet-workload-v1.json',
    import.meta.url)));
  const base = {
    schema: 'photonmesh-collision-moving-2',
    feature: 'collision.triangle-mesh', case: manifest.case,
    input_format: manifest.input_format, output_format: manifest.output_format,
    input_sha256: manifest.input_sha256, trace_sha256: manifest.oracle_sha256,
    poses: 10_021, warmup: 20, samples: 10_000, outputs_checked: 10_021,
    exact_result_cache_hits: 0, one_shot_ms: .02, preparation_ms: .1,
    warm_ms: Array(10_000).fill(.01),
  };
  const photon = { ...base, library: 'photonmesh', source_state: `${'a'.repeat(40)}-clean`,
    build_profile: 'release' };
  const meshlib = { ...base, library: 'meshlib',
    meshlib_revision: '9009f67556f9d24ef9747a9292d1a0383b54bd03',
    build_configuration: 'Release' };
  const entries = [{ report: photon, trace }, { report: meshlib, trace }];
  assert.equal(validateCollisionMoving(input, entries, manifest).results.length, 2);
  const missing = Buffer.from(trace);
  missing.writeUInt32LE(0, 8);
  assert.throws(() => validateCollisionMoving(input,
    [{ report: photon, trace: missing }, entries[1]], manifest));
});

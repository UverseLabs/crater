#!/usr/bin/env node
// Source-derived oracle for a generic non-coplanar XY-plane section. This is
// a capability gate, not a published performance comparison.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export function expectedSection(fixturePath, level = 0.125) {
  const data = readFileSync(fixturePath);
  assert.equal(data.toString('ascii', 0, 4), 'SFP1');
  const vertices = data.readUInt32LE(4), faces = data.readUInt32LE(8);
  assert.ok(vertices >= 3 && vertices <= 1_000_000);
  assert.ok(faces >= 1 && faces <= 2_000_000);
  assert.equal(data.length, 20 + 12 * (vertices + faces));
  const points = Array.from({ length: vertices }, (_, index) =>
    Array.from({ length: 3 }, (_, axis) => data.readFloatLE(20 + 12 * index + 4 * axis)));
  for (const point of points) {
    assert.ok(point.every(Number.isFinite));
    assert.notEqual(point[2], level, 'fixture has a plane vertex; use a separate degeneracy contract');
  }
  const crossings = new Map(), segments = new Set();
  for (let face = 0; face < faces; face++) {
    const offset = 20 + 12 * vertices + 12 * face;
    const indices = [0, 4, 8].map(shift => data.readUInt32LE(offset + shift));
    assert.ok(indices.every(index => index < vertices));
    assert.equal(new Set(indices).size, 3);
    const crossed = [];
    for (let edge = 0; edge < 3; edge++) {
      const a = indices[edge], b = indices[(edge + 1) % 3];
      const pa = points[a], pb = points[b];
      if ((pa[2] < level) === (pb[2] < level)) continue;
      const key = [Math.min(a, b), Math.max(a, b)].join(':');
      const t = (level - pa[2]) / (pb[2] - pa[2]);
      const position = pa.map((value, axis) => value + t * (pb[axis] - value));
      if (crossings.has(key)) {
        const prior = crossings.get(key);
        assert.ok(prior.every((value, axis) => Math.abs(value - position[axis]) < 1e-12));
      } else crossings.set(key, position);
      crossed.push(key);
    }
    assert.ok(crossed.length === 0 || crossed.length === 2);
    if (crossed.length === 2) {
      const key = crossed.toSorted().join('|');
      assert.ok(!segments.has(key), `duplicate section segment from source face ${face}`);
      segments.add(key);
    }
  }
  assert.ok(crossings.size > 0);
  const degree = new Map([...crossings.keys()].map(key => [key, 0]));
  for (const segment of segments) {
    const [a, b] = segment.split('|');
    degree.set(a, degree.get(a) + 1);
    degree.set(b, degree.get(b) + 1);
  }
  assert.ok([...degree.values()].every(value => value === 2), 'source section is not closed unbranched');
  return { crossings, segments, faces };
}

export function validateSection(report, expected, library, tolerance = 2e-6) {
  assert.equal(report.schema, 'photonmesh-slicing-probe-1');
  assert.equal(report.library, library);
  assert.equal(report.level, 0.125);
  assert.ok(Number.isFinite(report.one_shot_ms) && report.one_shot_ms > 0);
  assert.ok(Array.isArray(report.paths) && report.paths.length > 0);
  const observedVertices = new Set(), observedEdges = new Set();
  let maximum_error = 0;
  for (const path of report.paths) {
    assert.ok(Array.isArray(path) && path.length >= 4);
    const keys = path.map(point => {
      assert.ok(Array.isArray(point) && point.length === 3 && point.every(Number.isFinite));
      let match, error = Infinity;
      for (const [key, expectedPoint] of expected.crossings) {
        const distance = Math.hypot(...point.map((value, axis) => value - expectedPoint[axis]));
        if (distance < error) { match = key; error = distance; }
      }
      assert.ok(error <= tolerance, `${library}: displaced section point by ${error}`);
      maximum_error = Math.max(maximum_error, error);
      return match;
    });
    assert.equal(keys[0], keys.at(-1), `${library}: open path`);
    assert.equal(new Set(keys.slice(0, -1)).size, keys.length - 1, `${library}: duplicate path point`);
    for (const key of keys.slice(0, -1)) {
      assert.ok(!observedVertices.has(key), `${library}: point repeated across paths`);
      observedVertices.add(key);
    }
    for (let i = 1; i < keys.length; i++) {
      const edge = [keys[i - 1], keys[i]].toSorted().join('|');
      assert.ok(!observedEdges.has(edge), `${library}: duplicate path edge`);
      observedEdges.add(edge);
    }
  }
  assert.deepEqual(observedVertices, new Set(expected.crossings.keys()));
  assert.deepEqual(observedEdges, expected.segments);
  if (library === 'photonmesh') {
    assert.ok(report.closed.every(Boolean));
    assert.equal(report.crossing_triangles, expected.segments.size);
    assert.equal(report.coplanar_triangles, 0);
    assert.equal(report.tangents, 0);
    assert.equal(report.junctions, 0);
  }
  return { paths: report.paths.length, points: observedVertices.size,
    segments: observedEdges.size, maximum_error };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [photonExe, meshlibExe, fixturePath] = process.argv.slice(2);
  assert.ok(photonExe && meshlibExe && fixturePath,
    'usage: node probe-slicing-compatibility.mjs PHOTON_EXE MESHLIB_EXE MESH.sfp');
  const expected = expectedSection(fixturePath);
  for (const [library, executable] of [['photonmesh', photonExe], ['meshlib', meshlibExe]]) {
    const run = spawnSync(resolve(executable), [resolve(fixturePath)],
      { encoding: 'utf8', maxBuffer: 4 * 1024 * 1024 });
    assert.equal(run.status, 0, run.stderr);
    const audit = validateSection(JSON.parse(run.stdout), expected, library);
    process.stdout.write(`${library}: ${JSON.stringify(audit)}\n`);
  }
}

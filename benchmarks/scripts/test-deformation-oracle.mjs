// Adversarial tests. Root executes explicitly; importing the oracle
// itself performs no I/O, native operations, timings, or external processes.
import test from 'node:test';
import assert from 'node:assert/strict';
import { auditHarmonicFixture, compareHarmonicResults } from './deformation-reference-oracle.mjs';

const scratch = new DataView(new ArrayBuffer(4));
function bits(value) { scratch.setFloat32(0, value, true); return scratch.getUint32(0, true); }
function value(word) { scratch.setUint32(0, word, true); return scratch.getFloat32(0, true); }
function triplet(point) { return point.map(bits); }
function copy(object) { return structuredClone(object); }
function makeCase(n = 8, { displacement = () => [0, 0, 0], fixedMiddle = false } = {}) {
  const vertices = [], triangles = [], handles = [], free = [], output = [];
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) {
    const x = -1 + 2 * i / n, y = -1 + 2 * j / n, source = [x, y, x * y / 8];
    const target = source.map((v, axis) => v + displacement(i, j, n)[axis]);
    const vertex = vertices.length;
    vertices.push(triplet(source)); output.push(triplet(target));
    if (i === 0 || j === 0 || i === n || j === n) handles.push({ vertex, target: triplet(target) });
    else if (!fixedMiddle || j !== n / 2) free.push(vertex);
    else output[vertex] = triplet(source);
  }
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const a = j * (n + 1) + i, b = a + 1, c = a + n + 1, d = c + 1;
    triangles.push([a, b, c], [b, d, c]);
  }
  const attributes = {
    normals: vertices.map((_, i) => triplet([0, i % 2 ? -0 : 0, 1])),
    tangents: vertices.map((_, i) => [1, 0, -0, i % 2 ? -1 : 1].map(bits)),
    tex_coords_0: vertices.map((_, i) => [i / 2048, (i % 7) / 8].map(bits)),
    colors_0: vertices.map((_, i) => [(i % 3) / 4, 0.5, 0.75, 1].map(bits)),
  };
  const materials = triangles.map((_, i) => i % 5);
  const fixture = { cells: n, vertices, triangles, handles,
    free_vertices: fixedMiddle ? [...free] : null, attributes, materials };
  const result = { status: 'ok', vertices: output, triangles: copy(triangles),
    attributes: copy(attributes), materials: [...materials], provenance: {
      identity_vertex_map: true, identity_triangle_map: true,
      handle_vertices: handles.map(h => h.vertex), solved_free_vertices: free } };
  return { fixture, result };
}
function mutateVertex(result, vertex, axis, delta) {
  result.vertices[vertex][axis] = bits(value(result.vertices[vertex][axis]) + delta);
}
function expectReject(fixture, result, expression) {
  assert.throws(() => auditHarmonicFixture(fixture, result), expression);
}

test('exact zero and constant displacement fields pass both independently grounded gates', () => {
  for (const displacement of [() => [0, 0, 0], () => [1 / 8, -1 / 16, 3 / 32]]) {
    const { fixture, result } = makeCase(8, { displacement });
    const certificate = auditHarmonicFixture(fixture, result);
    assert.equal(certificate.residual_scaled_integer, '0');
    assert.equal(certificate.exact_n8_checked, true);
    assert.equal(certificate.maximum_exact_n8_error, 0);
    assert.equal(certificate.solved_free_vertices.length, 49);
    assert.equal(compareHarmonicResults(fixture, result, copy(result)).maximum_coordinate_difference, 0);
  }
});

test('n32 final-output certificate uses exact residual and frozen barrier', () => {
  const { fixture, result } = makeCase(32, { displacement: () => [1 / 8, -1 / 16, 3 / 32] });
  const certificate = auditHarmonicFixture(fixture, result);
  assert.equal(certificate.barrier, 64);
  assert.equal(certificate.residual_scaled_integer, '0');
  assert.equal(certificate.exact_n8_checked, false);
  assert.equal(certificate.solved_free_vertices.length, 961);
});

test('explicit fixed middle row and distant omitted vertices remain source-exact', () => {
  for (const n of [8, 32]) {
    // This affine harmonic field is zero on every omitted middle-row vertex.
    const { fixture, result } = makeCase(n, { fixedMiddle: true,
      displacement: (_i, j) => [0, 0, (j - n / 2) / 64] });
    assert.equal(auditHarmonicFixture(fixture, result).residual_scaled_integer, '0');
    const wrong = copy(result), fixed = (n / 2) * (n + 1) + n / 2;
    mutateVertex(wrong, fixed, 2, 1 / 1024);
    expectReject(fixture, wrong, /fixed\/unanchored/);
  }
});

test('grid graph and oriented cell coverage do not assume row-major vertex IDs', () => {
  const { fixture, result } = makeCase(8, { displacement: () => [1 / 8, -1 / 16, 3 / 32] });
  const count = fixture.vertices.length, remap = v => count - 1 - v;
  for (const mesh of [fixture, result]) {
    mesh.vertices.reverse();
    mesh.triangles = mesh.triangles.map(face => face.map(remap));
    for (const channel of Object.keys(mesh.attributes)) mesh.attributes[channel].reverse();
  }
  fixture.handles = fixture.handles.map(h => ({ vertex: remap(h.vertex), target: h.target }));
  result.provenance.handle_vertices = result.provenance.handle_vertices.map(remap).sort((a, b) => a - b);
  result.provenance.solved_free_vertices = result.provenance.solved_free_vertices.map(remap).sort((a, b) => a - b);
  assert.equal(auditHarmonicFixture(fixture, result).residual_scaled_integer, '0');
});

test('scalar drift is rejected, and a position-harmonic flat result is not displacement-harmonic', () => {
  const { fixture, result } = makeCase();
  const drift = copy(result); mutateVertex(drift, 40, 2, 1 / 1024);
  expectReject(fixture, drift, /harmonic solution tolerance/);
  // Boundary targets lie in z=0. The flat interior minimizes a POSITION
  // Laplacian, but the source saddle has a nonzero graph Laplacian, so the
  // correct DISPLACEMENT-harmonic output is not this flat surface.
  const flattenedFixture = copy(fixture), flattened = copy(result);
  for (const handle of flattenedFixture.handles) handle.target[2] = bits(0);
  for (const point of flattened.vertices) point[2] = bits(0);
  expectReject(flattenedFixture, flattened, /harmonic solution tolerance/);
});

test('pair tolerance remains independent and tighter than each solution certificate', () => {
  const { fixture, result } = makeCase(), nearby = copy(result), n = fixture.cells;
  for (let j = 1; j < n; j++) for (let i = 1; i < n; i++) {
    const wave = i * (n - i) * j * (n - j) * 2 ** -24;
    mutateVertex(nearby, j * (n + 1) + i, 2, wave);
  }
  auditHarmonicFixture(fixture, result);
  auditHarmonicFixture(fixture, nearby);
  assert.throws(() => compareHarmonicResults(fixture, result, nearby), /paired coordinate tolerance/);
});

test('handle targets and all retained channel/material bits cannot drift', () => {
  const { fixture, result } = makeCase();
  const handleDrift = copy(result); mutateVertex(handleDrift, fixture.handles[0].vertex, 0, 1 / 1024);
  expectReject(fixture, handleDrift, /handle/);
  for (const channel of Object.keys(fixture.attributes)) {
    const changed = copy(result); changed.attributes[channel][40][0] ^= 1;
    expectReject(fixture, changed, /exact payload changed/);
  }
  const removed = copy(result); removed.attributes.normals = null;
  expectReject(fixture, removed, /shape changed/);
  const materials = copy(result); materials.materials[0]++;
  expectReject(fixture, materials, /exact payload changed/);
  const signed = copy(result); signed.attributes.normals[0][1] = bits(-0);
  expectReject(fixture, signed, /exact payload changed/);
});

test('topology, indexed identity, and complete sorted provenance are mandatory', () => {
  const { fixture, result } = makeCase();
  const swappedFaces = copy(result);
  [swappedFaces.triangles[0], swappedFaces.triangles[1]] = [swappedFaces.triangles[1], swappedFaces.triangles[0]];
  expectReject(fixture, swappedFaces, /triangles/);
  const reversed = copy(result); reversed.triangles[0].reverse();
  expectReject(fixture, reversed, /triangles/);
  const swappedVertices = copy(result);
  [swappedVertices.vertices[40], swappedVertices.vertices[41]] = [swappedVertices.vertices[41], swappedVertices.vertices[40]];
  expectReject(fixture, swappedVertices, /harmonic solution tolerance/);
  for (const field of ['identity_vertex_map', 'identity_triangle_map']) {
    const changed = copy(result); changed.provenance[field] = false;
    expectReject(fixture, changed, /identity provenance/);
  }
  for (const field of ['handle_vertices', 'solved_free_vertices']) {
    const changed = copy(result);
    [changed.provenance[field][0], changed.provenance[field][1]] = [changed.provenance[field][1], changed.provenance[field][0]];
    expectReject(fixture, changed, /provenance/);
    const missing = copy(result); missing.provenance[field].pop();
    expectReject(fixture, missing, /provenance/);
  }
});

test('disconnected unanchored translated copy and isolated source vertex remain exact', () => {
  const { fixture, result } = makeCase(8, { displacement: () => [1 / 8, -1 / 16, 3 / 32] });
  const count = fixture.vertices.length, faces = copy(fixture.triangles);
  const second = fixture.vertices.map(point => triplet([value(point[0]) + 4, value(point[1]), value(point[2]) + 2]));
  fixture.vertices.push(...copy(second)); result.vertices.push(...copy(second));
  fixture.triangles.push(...faces.map(face => face.map(v => v + count)));
  result.triangles = copy(fixture.triangles);
  for (const channel of Object.keys(fixture.attributes)) {
    fixture.attributes[channel].push(...copy(fixture.attributes[channel]));
    result.attributes[channel] = copy(fixture.attributes[channel]);
  }
  fixture.materials.push(...[...fixture.materials]); result.materials = [...fixture.materials];
  const isolated = fixture.vertices.length;
  fixture.vertices.push(triplet([9, 9, 9])); result.vertices.push(triplet([9, 9, 9]));
  for (const channel of Object.keys(fixture.attributes)) {
    fixture.attributes[channel].push([...fixture.attributes[channel][0]]);
    result.attributes[channel] = copy(fixture.attributes[channel]);
  }
  const certificate = auditHarmonicFixture(fixture, result);
  assert.equal(certificate.component_count, 3);
  assert.equal(certificate.unchanged_unanchored_vertices, count + 1);
  for (const vertex of [count + 40, isolated]) {
    const changed = copy(result); mutateVertex(changed, vertex, 2, 1 / 1024);
    expectReject(fixture, changed, /fixed\/unanchored/);
  }
  const invented = copy(result); invented.provenance.solved_free_vertices.push(count + 40);
  expectReject(fixture, invented, /solved-free provenance/);
});

test('exact boundary signed-zero targets and an empty free set are legitimate', () => {
  const { fixture, result } = makeCase();
  const handle = fixture.handles.find(h => value(h.target[0]) === 0);
  handle.target[0] = bits(-0); result.vertices[handle.vertex][0] = bits(-0);
  assert.equal(auditHarmonicFixture(fixture, result).residual_scaled_integer, '0');
  const wrong = copy(result); wrong.vertices[handle.vertex][0] = bits(0);
  expectReject(fixture, wrong, /handle/);
  fixture.free_vertices = []; result.provenance.solved_free_vertices = [];
  result.vertices = copy(fixture.vertices);
  for (const fixedHandle of fixture.handles) result.vertices[fixedHandle.vertex] = [...fixedHandle.target];
  assert.equal(auditHarmonicFixture(fixture, result).solved_free_vertices.length, 0);
});

test('plain payload and all-handles controls need no free motion or solver variables', () => {
  const { fixture, result } = makeCase(8, { displacement: () => [1 / 32, 1 / 16, 1 / 8] });
  fixture.handles = result.vertices.map((target, vertex) => ({ vertex, target: [...target] }));
  result.provenance.handle_vertices = fixture.handles.map(h => h.vertex);
  result.provenance.solved_free_vertices = [];
  for (const channel of Object.keys(fixture.attributes)) {
    fixture.attributes[channel] = null; result.attributes[channel] = null;
  }
  fixture.materials = null; result.materials = null;
  const certificate = auditHarmonicFixture(fixture, result);
  assert.equal(certificate.solved_free_vertices.length, 0);
  assert.equal(certificate.residual_scaled_integer, '0');
  assert.equal(certificate.maximum_exact_n8_error, 0);
});

test('invalid numbers, malformed roles, and false barrier admission throw', () => {
  const { fixture, result } = makeCase();
  for (const badBits of [0x7f80_0000, 0xff80_0000, 0x7fc0_0001]) {
    const badSource = copy(fixture); badSource.vertices[40][2] = badBits;
    expectReject(badSource, result, /nonfinite/);
    const badHandle = copy(fixture); badHandle.handles[0].target[0] = badBits;
    expectReject(badHandle, result, /nonfinite/);
    const badResult = copy(result); badResult.vertices[40][2] = badBits;
    expectReject(fixture, badResult, /nonfinite/);
    const badAttribute = copy(fixture); badAttribute.attributes.colors_0[0][0] = badBits;
    expectReject(badAttribute, result, /nonfinite/);
  }
  const badWord = copy(fixture); badWord.vertices[0][0] = -1;
  expectReject(badWord, result, /expected u32/);
  const duplicate = copy(fixture); duplicate.handles.push(copy(duplicate.handles[0]));
  expectReject(duplicate, result, /duplicate handle/);
  const overlap = copy(fixture); overlap.free_vertices = [overlap.handles[0].vertex];
  expectReject(overlap, result, /handle\/free overlap/);
  const repeatFree = copy(fixture); repeatFree.free_vertices = [40, 40];
  expectReject(repeatFree, result, /duplicate free/);
  const missingBoundary = copy(fixture); missingBoundary.handles.splice(1, 1);
  expectReject(missingBoundary, result, /barrier invalid/);
  const saddleChanged = copy(fixture);
  saddleChanged.vertices[40][2] = bits(value(saddleChanged.vertices[40][2]) + 1 / 256);
  expectReject(saddleChanged, result, /translated z=x\*y\/8/);
  const wrongFace = copy(fixture); wrongFace.triangles[0].reverse();
  expectReject(wrongFace, result, /grid cell topology or winding/);
  const duplicateFace = copy(fixture); duplicateFace.triangles[1] = [...duplicateFace.triangles[0]];
  expectReject(duplicateFace, result, /duplicate facet/);
  const noHandles = copy(fixture); noHandles.handles = [];
  expectReject(noHandles, result, /no handles/);
  const failed = copy(result); failed.status = 'solver-failed';
  expectReject(fixture, failed, /status/);
  const irregular = copy(fixture); irregular.cells = 0;
  expectReject(irregular, result, /only cells 8 or 32/);
});

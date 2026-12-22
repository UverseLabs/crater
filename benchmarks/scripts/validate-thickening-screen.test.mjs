import assert from 'node:assert/strict';
import test from 'node:test';
import { validateThickening, validateSheetFixture } from './validate-thickening-screen.mjs';

function fixture(n) {
  const points = [], faces = [];
  for (let row = 0; row <= n; row++) for (let col = 0; col <= n; col++) {
    points.push([-1+2*col/n, -1+2*row/n, 0]);
  }
  for (let row = 0; row < n; row++) for (let col = 0; col < n; col++) {
    const a = row*(n+1)+col, b = a+1, c = a+n+1;
    faces.push([a,b,c], [b,c+1,c]);
  }
  const bytes = Buffer.alloc(20+12*(points.length+faces.length));
  bytes.write('SFP1'); bytes.writeUInt32LE(points.length, 4); bytes.writeUInt32LE(faces.length, 8);
  let offset = 20;
  for (const point of points) for (const value of point) { bytes.writeFloatLE(value, offset); offset += 4; }
  for (const face of faces) for (const value of face) { bytes.writeUInt32LE(value, offset); offset += 4; }
  return { bytes, points, faces };
}

function shell(n, alternateDiagonals = false) {
  const source = fixture(n), count = source.points.length;
  const points = [1/16,-1/16].flatMap(z => source.points.map(([x,y]) => [x,y,z]));
  const top = [];
  for (let row = 0; row < n; row++) for (let col = 0; col < n; col++) {
    const a = row*(n+1)+col, b = a+1, c = a+n+1, d = c+1;
    top.push(...(alternateDiagonals ? [[a,b,d],[a,d,c]] : [[a,b,c],[b,d,c]]));
  }
  const faces = [...top, ...top.map(([a,b,c]) => [c+count,b+count,a+count])];
  const boundary = [];
  for (let i = 0; i < n; i++) boundary.push([i,i+1]);
  for (let j = 0; j < n; j++) boundary.push([j*(n+1)+n,(j+1)*(n+1)+n]);
  for (let i = n; i > 0; i--) boundary.push([n*(n+1)+i,n*(n+1)+i-1]);
  for (let j = n; j > 0; j--) boundary.push([j*(n+1),(j-1)*(n+1)]);
  for (const [a,b] of boundary) faces.push([a,a+count,b+count],[a,b+count,b]);
  return { input: source.bytes, points, faces };
}

function trace(points, faces, records = 22) {
  const bytes = Buffer.alloc(20+12*(points.length+faces.length)+4*records);
  bytes.write('OFT1'); bytes.writeUInt32LE(records, 4); bytes.writeUInt32LE(1, 8);
  bytes.writeUInt32LE(points.length, 12); bytes.writeUInt32LE(faces.length, 16);
  let offset = 20;
  for (const point of points) for (const value of point) { bytes.writeFloatLE(value, offset); offset += 4; }
  for (const face of faces) for (const value of face) { bytes.writeUInt32LE(value, offset); offset += 4; }
  return bytes;
}

test('exact 8/32-grid shells prove complete coverage, positive volume and manifold links', () => {
  for (const n of [8,32]) {
    const { input, points, faces } = shell(n);
    const result = validateThickening(input, trace(points, faces), 22);
    assert.equal(result.outputs[0].exact_volume, 0.5);
    assert.equal(result.outputs[0].exact_area, 9);
    assert.equal(result.outputs[0].complete_nonoverlapping_face_coverage, true);
    assert.equal(result.outputs[0].manifold_vertex_links, true);
  }
});

test('alternative legal diagonals and permuted owned vertex order are admitted', () => {
  const { input, points, faces } = shell(8, true);
  const remapped = faces.map(face => face.map(index => points.length-1-index));
  assert.equal(validateThickening(input, trace(points.toReversed(), remapped), 22).unique_outputs, 1);
});

test('equal-area duplicate triangles cannot hide a positive-area coverage hole', () => {
  const { input, points, faces } = shell(8);
  faces[1] = [...faces[0]];
  assert.throws(() => validateThickening(input, trace(points, faces), 22), /overlapping triangles/);
});

test('inward triangles, wrong thickness and wrong indices are rejected', () => {
  const first = shell(8);
  first.faces[0].reverse();
  assert.throws(() => validateThickening(first.input, trace(first.points, first.faces), 22), /oriented/);
  const second = shell(8);
  second.points[0][2] = 0.07;
  assert.throws(() => validateThickening(second.input, trace(second.points, second.faces), 22), /lattice/);
  const third = shell(8);
  third.faces[0][0] = third.points.length;
  assert.throws(() => validateThickening(third.input, trace(third.points, third.faces), 22), /index out of range/);
});

test('coincident vertices, open output counts and source topology changes are rejected', () => {
  const first = shell(8);
  first.points[1] = [...first.points[0]];
  assert.throws(() => validateThickening(first.input, trace(first.points, first.faces), 22), /coincident/);
  const second = shell(8);
  second.faces.pop();
  assert.throws(() => validateThickening(second.input, trace(second.points, second.faces), 22));
  const source = fixture(8).bytes;
  source.writeUInt32LE(1, 20+12*81);
  assert.throws(() => validateSheetFixture(source), /source grid topology/);
});

test('deduplicated trace references and complete invocation count are checked', () => {
  const { input, points, faces } = shell(8);
  const bytes = trace(points, faces);
  assert.throws(() => validateThickening(input, bytes, 23), /output count/);
  bytes.writeUInt32LE(1, bytes.length-4);
  assert.throws(() => validateThickening(input, bytes, 22), /missing payload/);
  assert.throws(() => validateThickening(input, bytes.subarray(0,bytes.length-4), 22), /references/);
});

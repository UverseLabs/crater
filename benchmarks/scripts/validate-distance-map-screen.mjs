// Independent f64 brute-triangle oracle for the unsigned DMF1 9^3 grid.
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';

function assert(condition, message) {
  if (!condition) throw new Error(message);
}
const sub = (a, b) => a.map((value, axis) => value - b[axis]);
const dot = (a, b) => a.reduce((sum, value, axis) => sum + value * b[axis], 0);
const addScaled = (a, b, t) => a.map((value, axis) => value + t * b[axis]);
const normSq = (a) => dot(a, a);

// Closest point on triangle, using all vertex/edge/interior Voronoi regions.
function triangleDistanceSq(p, a, b, c) {
  const ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
  const d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return normSq(ap);
  const bp = sub(p, b), d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return normSq(bp);
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0)
    return normSq(sub(p, addScaled(a, ab, d1 / (d1 - d3))));
  const cp = sub(p, c), d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return normSq(cp);
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0)
    return normSq(sub(p, addScaled(a, ac, d2 / (d2 - d6))));
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0)
    return normSq(sub(p, addScaled(b, sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6)))));
  const denom = va + vb + vc;
  assert(denom > 0, 'degenerate source triangle');
  const v = vb / denom, w = vc / denom;
  return normSq(sub(p, addScaled(addScaled(a, ab, v), ac, w)));
}

export function validate(sourcePath, outputPath) {
  const source = readFileSync(sourcePath);
  const data = readFileSync(outputPath);
  assert(source.length >= 20 && source.toString('ascii', 0, 4) === 'SFP1', 'bad source header');
  const vertices = source.readUInt32LE(4), faces = source.readUInt32LE(8);
  assert(vertices >= 3 && vertices <= 1e6 && faces >= 1 && faces <= 2e6, 'source counts invalid');
  assert(source.length === 20 + 12 * (vertices + faces), 'bad source length');
  assert(data.length === 8 + 729 * 4 && data.toString('ascii', 0, 4) === 'DMF1' &&
    data.readUInt32LE(4) === 729, 'bad DMF1');
  const points = Array.from({ length: vertices }, (_, i) =>
    [0, 1, 2].map((axis) => source.readFloatLE(20 + 12 * i + 4 * axis)));
  assert(points.every((p) => p.every(Number.isFinite)), 'nonfinite source point');
  const triangles = [], edges = new Map();
  for (let i = 0; i < faces; i++) {
    const offset = 20 + 12 * vertices + 12 * i;
    const face = [0, 1, 2].map((axis) => source.readUInt32LE(offset + 4 * axis));
    assert(face.every((v) => v < vertices) && new Set(face).size === 3, 'bad triangle indices');
    const [a, b, c] = face.map((index) => points[index]);
    const u = sub(b, a), v = sub(c, a);
    assert(normSq([u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]) > 1e-24,
      'degenerate source triangle');
    triangles.push([a, b, c]);
    for (let j = 0; j < 3; j++) {
      const from = face[j], to = face[(j + 1) % 3];
      const key = `${Math.min(from, to)},${Math.max(from, to)}`;
      const entry = edges.get(key) ?? { count: 0, direction: 0 };
      entry.count++;
      entry.direction += from < to ? 1 : -1;
      edges.set(key, entry);
    }
  }
  assert([...edges.values()].every(({ count, direction }) => count === 2 && direction === 0),
    'source not closed oriented manifold');
  let maxError = 0, errorSquares = 0, worstIndex = -1;
  for (let index = 0; index < 729; index++) {
    const value = data.readFloatLE(8 + index * 4);
    assert(Number.isFinite(value) && value >= 0, `invalid grid value ${index}`);
    const x = index % 9, y = Math.floor(index / 9) % 9, z = Math.floor(index / 81);
    const p = [x, y, z].map((coordinate) => -1.5 + 0.375 * coordinate);
    let nearest = Infinity;
    for (const [a, b, c] of triangles)
      nearest = Math.min(nearest, triangleDistanceSq(p, a, b, c));
    const error = Math.abs(value - Math.sqrt(nearest));
    if (error > maxError) { maxError = error; worstIndex = index; }
    errorSquares += error * error;
  }
  assert(maxError <= 5e-5, `grid differs from triangle oracle: ${maxError} at ${worstIndex}`);
  const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');
  return { source_sha256: sha256(source), output_sha256: sha256(data), vertices,
    triangles: faces, edges: edges.size, voxels: 729, max_abs_error: maxError,
    rms_error: Math.sqrt(errorSquares / 729), worst_index: worstIndex };
}

if (process.argv[1]?.endsWith('validate-distance-map-screen.mjs')) {
  assert(process.argv.length === 4, 'usage: node validate-distance-map-screen.mjs INPUT.sfp OUTPUT.dmf');
  console.log(JSON.stringify(validate(process.argv[2], process.argv[3])));
}

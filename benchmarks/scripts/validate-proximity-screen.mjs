// Independent analytic minimum-distance oracle for a cube A and B translated
// +3 on X. The axis gap is a lower bound, and a B min-X vertex whose YZ
// projection lies on an A max-X face attains that bound.
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';

function assert(condition, message) {
  if (!condition) throw new Error(message);
}
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const sub = (a, b) => a.map((value, axis) => value - b[axis]);
const normSq = a => a.reduce((sum, value) => sum + value*value, 0);

function parseSource(bytes) {
  assert(bytes.length >= 20 && bytes.toString('ascii', 0, 4) === 'SFP1', 'bad SFP1 header');
  const vertices = bytes.readUInt32LE(4), faces = bytes.readUInt32LE(8);
  assert(vertices >= 3 && vertices <= 1e6 && faces >= 1 && faces <= 2e6, 'source count outside bounds');
  assert(bytes.length === 20 + 12*(vertices+faces), 'bad SFP1 length');
  const points = Array.from({ length: vertices }, (_, i) =>
    [0, 1, 2].map(axis => bytes.readFloatLE(20 + 12*i + 4*axis)));
  assert(points.every(p => p.every(Number.isFinite)), 'nonfinite source point');
  const triangles = [], edges = new Map();
  for (let i = 0; i < faces; i++) {
    const offset = 20 + 12*vertices + 12*i;
    const ids = [0, 1, 2].map(axis => bytes.readUInt32LE(offset + 4*axis));
    assert(ids.every(id => id < vertices) && new Set(ids).size === 3, 'invalid triangle indices');
    const tri = ids.map(id => points[id]);
    assert(normSq(cross(sub(tri[1], tri[0]), sub(tri[2], tri[0]))) > 1e-24,
      'degenerate source triangle');
    triangles.push(tri);
    for (let corner = 0; corner < 3; corner++) {
      const from = ids[corner], to = ids[(corner + 1) % 3];
      const key = `${Math.min(from,to)},${Math.max(from,to)}`;
      const use = edges.get(key) ?? { count: 0, direction: 0 };
      use.count++;
      use.direction += from < to ? 1 : -1;
      edges.set(key, use);
    }
  }
  assert([...edges.values()].every(({ count, direction }) => count === 2 && direction === 0),
    'source not closed oriented manifold');
  return { points, triangles, vertices, faces, edges: edges.size };
}

function coversYZ(triangle, point) {
  const [a,b,c] = triangle.map(p => [p[1],p[2]]);
  const det = (u,v) => u[0]*v[1]-u[1]*v[0];
  const ab = sub(b,a), ac = sub(c,a), ap = sub(point,a);
  const denominator = det(ab,ac);
  if (Math.abs(denominator) < 1e-20) return false;
  const u = det(ap,ac)/denominator, v = det(ab,ap)/denominator;
  return u >= -1e-9 && v >= -1e-9 && u+v <= 1+1e-9;
}

export function validateProximity(aPath, bPath, outputPath) {
  const aBytes = readFileSync(aPath), bBytes = readFileSync(bPath), output = readFileSync(outputPath);
  const a = parseSource(aBytes), b = parseSource(bBytes);
  assert(output.length === 12 && output.toString('ascii', 0, 4) === 'PDM1', 'bad PDM1');
  const actual = output.readDoubleLE(4);
  assert(Number.isFinite(actual) && actual > 0, 'invalid minimum distance');
  const maxAx = Math.max(...a.points.map(p => p[0]));
  const minBx = Math.min(...b.points.map(p => p[0]));
  const expected = 3 + minBx - maxAx;
  assert(expected > 0, 'the translated operands are not axis separated');
  const cap = a.triangles.filter(triangle => triangle.every(p => p[0] === maxAx));
  assert(cap.length > 0, 'A has no triangle on its max-X plane');
  const attaining = b.points.find(point => point[0] === minBx &&
    cap.some(triangle => coversYZ(triangle, [point[1],point[2]])));
  assert(attaining, 'no B min-X vertex projects onto an A max-X triangle');
  const error = Math.abs(actual - expected);
  assert(error <= 2e-5, `minimum differs from analytic bound/witness: ${error}`);
  return { a_sha256: sha256(aBytes), b_sha256: sha256(bBytes), output_sha256: sha256(output),
    a_vertices: a.vertices, a_triangles: a.faces, a_edges: a.edges,
    b_vertices: b.vertices, b_triangles: b.faces, b_edges: b.edges,
    translation_x: 3, distance: actual, analytic_distance: expected,
    absolute_error: error };
}

if (process.argv[1]?.endsWith('validate-proximity-screen.mjs')) {
  assert(process.argv.length === 5,
    'usage: node validate-proximity-screen.mjs A.sfp B.sfp OUTPUT.pdm');
  console.log(JSON.stringify(validateProximity(process.argv[2], process.argv[3], process.argv[4])));
}

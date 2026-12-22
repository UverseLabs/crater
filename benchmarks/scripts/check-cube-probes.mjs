import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const libraries = ['photonmesh', 'trueform', 'meshlib', 'manifold'];
const cross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const sub = (a, b) => a.map((value, i) => value - b[i]);
const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);

export function checkCase(mesh, size) {
  assert.equal(mesh.size, size);
  assert.equal(mesh.vertices.length, 8);
  assert.equal(mesh.triangles.length, 12);
  const half = size / 2;
  const corners = new Set();
  for (const point of mesh.vertices) {
    assert.equal(point.length, 3);
    for (const coordinate of point) {
      assert.ok(Number.isFinite(coordinate));
      assert.ok(Math.abs(coordinate) === half, 'vertex is not a cube corner');
    }
    corners.add(point.join(','));
  }
  assert.equal(corners.size, 8);

  const directedEdges = new Map();
  const faceAreas = new Map();
  let sixTimesVolume = 0;
  for (const triangle of mesh.triangles) {
    assert.equal(triangle.length, 3);
    assert.equal(new Set(triangle).size, 3);
    for (const index of triangle)
      assert.ok(Number.isInteger(index) && index >= 0 && index < 8);
    const [a, b, c] = triangle.map((index) => mesh.vertices[index]);
    const normal = cross(sub(b, a), sub(c, a));
    const area = Math.hypot(...normal) / 2;
    assert.ok(area > 0, 'degenerate triangle');
    const plane = [0, 1, 2].find((axis) =>
      a[axis] === b[axis] && b[axis] === c[axis]);
    assert.notEqual(plane, undefined, 'triangle crosses cube faces');
    assert.ok(normal[plane] * a[plane] > 0, 'inward-facing triangle');
    const face = `${plane}:${a[plane]}`;
    faceAreas.set(face, (faceAreas.get(face) ?? 0) + area);
    sixTimesVolume += dot(a, cross(b, c));
    for (let i = 0; i < 3; i++) {
      const from = triangle[i];
      const to = triangle[(i + 1) % 3];
      const edge = from < to ? `${from}:${to}` : `${to}:${from}`;
      const direction = from < to ? 1 : -1;
      const incidence = directedEdges.get(edge) ?? { count: 0, balance: 0 };
      incidence.count++;
      incidence.balance += direction;
      directedEdges.set(edge, incidence);
    }
  }
  assert.equal(faceAreas.size, 6);
  for (const area of faceAreas.values())
    assert.ok(Math.abs(area - size * size) < 1e-9);
  assert.ok(Math.abs(sixTimesVolume / 6 - size ** 3) < 1e-9);
  for (const incidence of directedEdges.values()) {
    assert.equal(incidence.count, 2);
    assert.equal(incidence.balance, 0);
  }
  assert.equal(directedEdges.size, 18);
}

if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1])) {
  const executables = process.argv.slice(2);
  assert.equal(executables.length, 4, 'pass PhotonMesh, Trueform, MeshLib, and Manifold probe executables');
  for (let i = 0; i < executables.length; i++) {
    const args = i === 0 ? [process.env.PHOTONMESH_SOURCE_REVISION ?? ''] : [];
    const output = execFileSync(executables[i], args, { encoding: 'utf8' });
    const probe = JSON.parse(output);
    assert.equal(probe.schema, 'photonmesh-cube-capability-1');
    assert.equal(probe.library, libraries[i]);
    assert.match(probe.revision, /^[0-9a-f]{40}$/);
    assert.equal(probe.cases.length, 3);
    for (const [index, size] of [0.5, 1, 2].entries())
      checkCase(probe.cases[index], size);
    console.log(`${probe.library}@${probe.revision.slice(0, 12)}: 3/3 centered, outward, closed cubes`);
  }
}

// Narrow native angle-defect equivalence gate, before any timing campaign.
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const sha256 = path => createHash('sha256').update(readFileSync(path)).digest('hex');
export const curvatureFixtures = [
  ['cube-grid-8.sfp', '28ebeacb95671c63985001bf6c6a081313f5f22f966af7dcaaf4403a00da598e'],
  ['sphere-deformed-24x12.sfp', '973983d4ed87baee14371a66ad5cd6018f3e0e56d5466f8195440f86de0d4c54'],
];
export function independentDefects(source) {
  const bytes = readFileSync(source);
  if (bytes.length < 20 || bytes.toString('ascii', 0, 4) !== 'SFP1')
    throw new Error('invalid SFP1 oracle input');
  const vertices = bytes.readUInt32LE(4), triangles = bytes.readUInt32LE(8);
  if (vertices < 3 || triangles < 1 || bytes.length !== 20 + 12 * (vertices + triangles))
    throw new Error('invalid SFP1 oracle length');
  const points = Array.from({ length: vertices }, (_, index) =>
    [0, 1, 2].map(axis => bytes.readFloatLE(20 + 12 * index + 4 * axis)));
  if (points.some(point => point.some(value => !Number.isFinite(value))))
    throw new Error('non-finite SFP1 oracle point');
  const sums = new Float64Array(vertices);
  const edges = new Map();
  for (let face = 0; face < triangles; face++) {
    const offset = 20 + 12 * (vertices + face);
    const ids = [0, 1, 2].map(axis => bytes.readUInt32LE(offset + 4 * axis));
    if (ids.some(id => id >= vertices) || new Set(ids).size !== 3)
      throw new Error('invalid SFP1 oracle triangle');
    for (let corner = 0; corner < 3; corner++) {
      const origin = points[ids[corner]];
      const first = points[ids[(corner + 1) % 3]].map((value, axis) => value - origin[axis]);
      const second = points[ids[(corner + 2) % 3]].map((value, axis) => value - origin[axis]);
      const cross = [first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0]];
      const dot = first.reduce((sum, value, axis) => sum + value * second[axis], 0);
      const area2 = Math.hypot(...cross);
      if (!(area2 > 0) || !Number.isFinite(area2))
        throw new Error('degenerate SFP1 oracle triangle');
      sums[ids[corner]] += Math.atan2(area2, dot);
      const from = ids[corner], to = ids[(corner + 1) % 3];
      const key = `${Math.min(from, to)},${Math.max(from, to)}`;
      const incidence = edges.get(key) ?? [0, 0];
      incidence[0]++;
      incidence[1] += from < to ? 1 : -1;
      edges.set(key, incidence);
    }
  }
  if ([...edges.values()].some(([count, direction]) => count !== 2 || direction !== 0))
    throw new Error('SFP1 oracle topology is not a closed oriented two-manifold');
  return Array.from(sums, value => 2 * Math.PI - value);
}
if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const [fixturesArg, photonArg, meshlibArg] = process.argv.slice(2);
  if (!fixturesArg || !photonArg || !meshlibArg)
    throw new Error('usage: node validate-curvature-probe.mjs FIXTURE_DIR PHOTON_EXE MESHLIB_EXE');
  const fixtures = resolve(fixturesArg);
  const executables = { photonmesh: resolve(photonArg), meshlib: resolve(meshlibArg) };
for (const [name, expectedHash] of curvatureFixtures) {
  const source = join(fixtures, name);
  if (sha256(source) !== expectedHash) throw new Error(`${name}: unexpected fixture hash`);
  const oracle = independentDefects(source);
  const outputs = {};
  for (const [library, executable] of Object.entries(executables)) {
    const run = spawnSync(executable, [source], { encoding: 'utf8', maxBuffer: 4 * 1024 * 1024 });
    if (run.status !== 0) throw new Error(`${name}/${library}: ${run.stderr || `exit ${run.status}`}`);
    const output = JSON.parse(run.stdout.trim());
    if (output.schema !== 'photonmesh-angle-defect-probe-1' || output.library !== library ||
        !Number.isSafeInteger(output.vertices) || !Number.isSafeInteger(output.triangles) ||
        !Array.isArray(output.angle_defects) || output.angle_defects.length !== output.vertices ||
        !output.angle_defects.every(Number.isFinite))
      throw new Error(`${name}/${library}: malformed angle-defect output`);
    outputs[library] = output;
  }
  const a = outputs.photonmesh, b = outputs.meshlib;
  if (a.vertices !== b.vertices || a.triangles !== b.triangles)
    throw new Error(`${name}: source topology counts differ`);
  if (oracle.length !== a.vertices)
    throw new Error(`${name}: oracle vertex count differs`);
  let maximumError = 0, worstVertex = -1;
  let maximumOracleError = 0;
  for (let index = 0; index < a.vertices; index++) {
    const error = Math.abs(a.angle_defects[index] - b.angle_defects[index]);
    if (error > maximumError) [maximumError, worstVertex] = [error, index];
    maximumOracleError = Math.max(maximumOracleError,
      Math.abs(a.angle_defects[index] - oracle[index]),
      Math.abs(b.angle_defects[index] - oracle[index]));
  }
  const photonSum = a.angle_defects.reduce((sum, value) => sum + value, 0);
  const meshlibSum = b.angle_defects.reduce((sum, value) => sum + value, 0);
  const fourPi = 4 * Math.PI;
  if (maximumError > 2e-6 || maximumOracleError > 2e-6 ||
      Math.abs(photonSum - fourPi) > 1e-4 ||
      Math.abs(meshlibSum - fourPi) > 1e-4)
    throw new Error(`${name}: angle defects fail per-vertex or Gauss-Bonnet gate`);
  console.log(JSON.stringify({ fixture: name, source_sha256: expectedHash,
    vertices: a.vertices, triangles: a.triangles, maximum_abs_error: maximumError,
    maximum_oracle_error: maximumOracleError, worst_vertex: worstVertex,
    photonmesh_sum: photonSum, meshlib_sum: meshlibSum }));
}
}

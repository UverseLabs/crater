#!/usr/bin/env node
// Independent development checker for all SFT1 outputs. Numeric fidelity is
// reported, not yet certified against a frozen cross-library threshold.
import { readFile } from "node:fs/promises";
import { decodeFixture, decodeTrace } from "./simplification-trace.mjs";

if (process.argv.length !== 4 &&
    !(process.argv.length === 5 && process.argv[4] === "--closed-quality")) {
  throw new Error("usage: node validate-simplification-screen.mjs INPUT.sfp OUTPUT.sft [--closed-quality]");
}
const closedQuality = process.argv[4] === "--closed-quality";


const sub = (a, b) => a.map((value, index) => value - b[index]);
const dot = (a, b) => a.reduce((sum, value, index) => sum + value * b[index], 0);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => Math.sqrt(dot(a, a));
const add = (a, b) => a.map((value, index) => value + b[index]);
const scale = (a, weight) => a.map((value) => value * weight);

function audit(mesh) {
  const edges = new Map();
  let area = 0;
  let signedVolume = 0;
  for (const point of mesh.points) {
    if (point.length !== 3 || point.some((value) => !Number.isFinite(value))) {
      throw new Error("non-finite output coordinate");
    }
  }
  for (const face of mesh.faces) {
    if (new Set(face).size !== 3 || face.some((index) => index >= mesh.points.length)) {
      throw new Error("invalid triangle indices");
    }
    const [a, b, c] = face.map((index) => mesh.points[index]);
    const twiceArea = norm(cross(sub(b, a), sub(c, a)));
    if (!(twiceArea > 0)) throw new Error("degenerate triangle");
    area += twiceArea * 0.5;
    signedVolume += dot(a, cross(b, c)) / 6;
    for (let corner = 0; corner < 3; corner += 1) {
      const u = face[corner];
      const v = face[(corner + 1) % 3];
      const key = `${Math.min(u, v)}:${Math.max(u, v)}`;
      const state = edges.get(key) ?? { count: 0, direction: 0 };
      state.count += 1;
      state.direction += u < v ? 1 : -1;
      edges.set(key, state);
    }
  }
  const states = [...edges.values()];
  return {
    area,
    signedVolume,
    boundaryEdges: states.filter(({ count }) => count === 1).length,
    nonmanifoldEdges: states.filter(({ count }) => count > 2).length,
    orientationConflicts: states.filter(({ count, direction }) =>
      count === 2 && direction !== 0).length,
  };
}

function pointTriangleDistanceSquared(point, a, b, c) {
  // Closest-point region tests in f64; source/output positions remain exact f32.
  const ab = sub(b, a), ac = sub(c, a), ap = sub(point, a);
  const d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return dot(ap, ap);
  const bp = sub(point, b), d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return dot(bp, bp);
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3);
    const delta = sub(point, add(a, scale(ab, v)));
    return dot(delta, delta);
  }
  const cp = sub(point, c), d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return dot(cp, cp);
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6);
    const delta = sub(point, add(a, scale(ac, w)));
    return dot(delta, delta);
  }
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const bc = sub(c, b), w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    const delta = sub(point, add(b, scale(bc, w)));
    return dot(delta, delta);
  }
  const denominator = 1 / (va + vb + vc);
  const v = vb * denominator, w = vc * denominator;
  const delta = sub(point, add(a, add(scale(ab, v), scale(ac, w))));
  return dot(delta, delta);
}

function sampledDirectedDistance(from, to) {
  let maximumSquared = 0;
  for (const face of from.faces) {
    const [a, b, c] = face.map((index) => from.points[index]);
    const samples = [a, b, c, scale(add(a, b), 0.5),
      scale(add(b, c), 0.5), scale(add(c, a), 0.5),
      scale(add(add(a, b), c), 1 / 3)];
    for (const point of samples) {
      let nearest = Infinity;
      for (const triangle of to.faces) {
        const [u, v, w] = triangle.map((index) => to.points[index]);
        nearest = Math.min(nearest, pointTriangleDistanceSquared(point, u, v, w));
      }
      maximumSquared = Math.max(maximumSquared, nearest);
    }
  }
  return Math.sqrt(maximumSquared);
}

const source = decodeFixture(await readFile(process.argv[2]));
const trace = decodeTrace(await readFile(process.argv[3]));
const sourceAudit = audit(source);
if (closedQuality && (sourceAudit.boundaryEdges !== 0 ||
    sourceAudit.nonmanifoldEdges !== 0 ||
    sourceAudit.orientationConflicts !== 0 || sourceAudit.signedVolume <= 0 ||
    source.policies !== 0)) {
  throw new Error("closed quality gate requires an outward regular closed source");
}
const unique = new Map();
for (const [index, output] of trace.unique.entries()) {
  if (output.faces.length < source.target || output.faces.length > source.faces.length) {
    throw new Error(`record ${index}: face budget not reached or exceeded`);
  }
  const topology = audit(output);
  if (topology.orientationConflicts !== 0 ||
      (sourceAudit.boundaryEdges === 0 &&
       (topology.boundaryEdges !== 0 || topology.nonmanifoldEdges !== 0 ||
        topology.signedVolume <= 0))) {
    throw new Error(`record ${index}: invalid output topology or closed-shell volume`);
  }
  if (!unique.has(output.sha256)) {
    unique.set(output.sha256, { output, topology });
  }
}
const evaluations = [...unique].map(([sha256, { output, topology }]) => ({
  sha256,
  vertices: output.points.length,
  faces: output.faces.length,
  ...topology,
  areaRatio: topology.area / sourceAudit.area,
  volumeRatio: sourceAudit.boundaryEdges === 0
    ? topology.signedVolume / sourceAudit.signedVolume : null,
  sourceToOutputSampledMax: sampledDirectedDistance(source, output),
  outputToSourceSampledMax: sampledDirectedDistance(output, source),
}));
if (closedQuality) {
  const minimum = [Infinity, Infinity, Infinity];
  const maximum = [-Infinity, -Infinity, -Infinity];
  for (const point of source.points) for (let axis = 0; axis < 3; axis += 1) {
    minimum[axis] = Math.min(minimum[axis], point[axis]);
    maximum[axis] = Math.max(maximum[axis], point[axis]);
  }
  const diagonal = norm(sub(maximum, minimum));
  if (!(diagonal > 0)) throw new Error("closed quality gate requires a nonzero source extent");
  for (const output of evaluations) {
    if (output.faces !== source.target || output.boundaryEdges !== 0 ||
        output.nonmanifoldEdges !== 0 || output.orientationConflicts !== 0 ||
        output.areaRatio < 0.98 || output.areaRatio > 1.02 ||
        output.volumeRatio < 0.98 || output.volumeRatio > 1.02 ||
        output.sourceToOutputSampledMax > diagonal * 0.025 ||
        output.outputToSourceSampledMax > diagonal * 0.025) {
      throw new Error(`closed quality gate failed for output ${output.sha256}`);
    }
  }
}
console.log(JSON.stringify({
  schema: "photonmesh-simplification-development-audit-1",
  records: trace.count,
  uniqueOutputs: unique.size,
  source: { vertices: source.points.length, faces: source.faces.length,
    target: source.target, policies: source.policies, ...sourceAudit },
  outputs: evaluations,
  ...(closedQuality ? { qualityGate: {
    contract: "closed-oriented-2pct-area-volume-2.5pct-diagonal-sampled-distance-v1",
    passed: true,
  } } : {}),
}));

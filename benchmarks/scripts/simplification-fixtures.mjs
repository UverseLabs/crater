#!/usr/bin/env node
// Small development fixtures only; production-sized fidelity workloads follow.
import { createHash } from "node:crypto";
import { mkdir, writeFile } from "node:fs/promises";
import { resolve } from "node:path";

const outputDir = process.argv[2];
if (!outputDir || process.argv.length !== 3) {
  throw new Error("usage: node simplification-fixtures.mjs OUTPUT_DIR");
}

const cube = {
  points: [
    [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
  ],
  faces: [
    [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
    [0, 1, 5], [0, 5, 4], [3, 7, 6], [3, 6, 2],
    [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
  ],
  target: 10,
  policies: 0,
};
const sheet = {
  points: [
    [-1, -1, 0], [1, -1, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1],
  ],
  faces: [[0, 1, 2], [1, 0, 3]],
  target: 1,
  policies: 1, // allow a boundary collapse
};
const nonmanifold = {
  ...sheet,
  faces: [...sheet.faces, [0, 1, 4]],
  target: 2,
  policies: 3, // allow boundary and non-manifold collapses
};

function gridBuilder() {
  const points = [];
  const faces = [];
  const indexByPoint = new Map();
  function vertex(point) {
    const stored = point.map((value) => {
      const rounded = Math.fround(value);
      return rounded === 0 ? 0 : rounded;
    });
    const key = stored.join(",");
    if (!indexByPoint.has(key)) {
      indexByPoint.set(key, points.length);
      points.push(stored);
    }
    return indexByPoint.get(key);
  }
  function patch(resolution, position, flip = false) {
    const ids = [];
    for (let v = 0; v <= resolution; v += 1) {
      for (let u = 0; u <= resolution; u += 1) {
        ids.push(vertex(position(u / resolution, v / resolution)));
      }
    }
    for (let v = 0; v < resolution; v += 1) {
      for (let u = 0; u < resolution; u += 1) {
        const a = ids[v * (resolution + 1) + u];
        const b = ids[v * (resolution + 1) + u + 1];
        const c = ids[(v + 1) * (resolution + 1) + u + 1];
        const d = ids[(v + 1) * (resolution + 1) + u];
        if (flip) faces.push([a, c, b], [a, d, c]);
        else faces.push([a, b, c], [a, c, d]);
      }
    }
  }
  return { points, faces, patch };
}

function denseCube(resolution) {
  const mesh = gridBuilder();
  const coord = (t) => 2 * t - 1;
  mesh.patch(resolution, (u, v) => [1, coord(u), coord(v)]);
  mesh.patch(resolution, (u, v) => [-1, coord(v), coord(u)]);
  mesh.patch(resolution, (u, v) => [coord(v), 1, coord(u)]);
  mesh.patch(resolution, (u, v) => [coord(u), -1, coord(v)]);
  mesh.patch(resolution, (u, v) => [coord(u), coord(v), 1]);
  mesh.patch(resolution, (u, v) => [coord(v), coord(u), -1]);
  return { points: mesh.points, faces: mesh.faces,
    target: Math.floor(mesh.faces.length * 0.75), policies: 0 };
}

function denseSheet(resolution) {
  const mesh = gridBuilder();
  mesh.patch(resolution, (u, v) => {
    const x = 2 * u - 1, y = 2 * v - 1;
    return [x, y, 0.15 * (1 - x * x) * (1 - y * y)];
  });
  return { points: mesh.points, faces: mesh.faces,
    target: Math.floor(mesh.faces.length * 0.75), policies: 1 };
}

function denseNonmanifold(resolution) {
  const mesh = gridBuilder();
  for (const [index, angle] of [0, 2 * Math.PI / 3, 4 * Math.PI / 3].entries()) {
    mesh.patch(resolution, (u, v) => [2 * u - 1,
      v * Math.cos(angle), v * Math.sin(angle)], index === 1);
  }
  return { points: mesh.points, faces: mesh.faces,
    target: Math.floor(mesh.faces.length * 0.75), policies: 3 };
}

function deformedSphere(segments, rings) {
  const points = [[0, 1, 0]];
  for (let ring = 1; ring < rings; ring += 1) {
    const phi = Math.PI * ring / rings;
    for (let segment = 0; segment < segments; segment += 1) {
      const theta = 2 * Math.PI * segment / segments;
      const direction = [Math.sin(phi) * Math.cos(theta),
        Math.cos(phi), Math.sin(phi) * Math.sin(theta)];
      const wave = 1 + 0.08 * Math.sin(direction[0] * 9) * Math.cos(direction[1] * 7)
        + 0.04 * Math.sin(direction[2] * 13);
      points.push(direction.map((value) => Math.fround(value * wave)));
    }
  }
  const bottom = points.length;
  points.push([0, -1, 0]);
  const faces = [];
  for (let segment = 0; segment < segments; segment += 1) {
    const next = (segment + 1) % segments;
    faces.push([0, 1 + next, 1 + segment]);
  }
  for (let ring = 0; ring < rings - 2; ring += 1) {
    const current = 1 + ring * segments;
    const nextRing = current + segments;
    for (let segment = 0; segment < segments; segment += 1) {
      const next = (segment + 1) % segments;
      faces.push([current + segment, current + next, nextRing + next]);
      faces.push([current + segment, nextRing + next, nextRing + segment]);
    }
  }
  const lastRing = 1 + (rings - 2) * segments;
  for (let segment = 0; segment < segments; segment += 1) {
    const next = (segment + 1) % segments;
    faces.push([lastRing + segment, lastRing + next, bottom]);
  }
  return { points, faces, target: faces.length / 2, policies: 0 };
}

function encode({ points, faces, target, policies }) {
  if (target >= faces.length || points.length < 3) {
    throw new Error("invalid fixture target or point count");
  }
  const data = Buffer.alloc(20 + 12 * (points.length + faces.length));
  data.write("SFP1", 0, "ascii");
  for (const [slot, value] of [points.length, faces.length, target, policies].entries()) {
    data.writeUInt32LE(value, 4 + 4 * slot);
  }
  let offset = 20;
  for (const point of points) {
    if (point.length !== 3 || point.some((value) => !Number.isFinite(value))) {
      throw new Error("invalid point");
    }
    for (const value of point) {
      data.writeFloatLE(value, offset);
      offset += 4;
    }
  }
  for (const face of faces) {
    if (face.length !== 3 || new Set(face).size !== 3 ||
        face.some((index) => !Number.isInteger(index) || index < 0 || index >= points.length)) {
      throw new Error("invalid face");
    }
    for (const index of face) {
      data.writeUInt32LE(index, offset);
      offset += 4;
    }
  }
  return data;
}

await mkdir(outputDir, { recursive: true });
for (const [name, fixture] of Object.entries({
  cube, sheet, nonmanifold,
  "cube-grid-8": denseCube(8),
  "sheet-grid-8": denseSheet(8),
  "nonmanifold-grid-8": denseNonmanifold(8),
  "sphere-deformed-24x12": deformedSphere(24, 12),
})) {
  const bytes = encode(fixture);
  await writeFile(resolve(outputDir, `${name}.sfp`), bytes, { flag: "wx" });
  console.log(JSON.stringify({
    case: name,
    vertices: fixture.points.length,
    faces: fixture.faces.length,
    target: fixture.target,
    policies: fixture.policies,
    sha256: createHash("sha256").update(bytes).digest("hex"),
  }));
}

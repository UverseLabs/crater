#!/usr/bin/env node
// Independently check every GFT1 path against the frozen indexed mesh and a
// separate edge-graph Dijkstra solve. Timings are deliberately not read here.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');

class MinHeap {
  values = [];
  push(item) {
    const heap = this.values;
    let index = heap.length;
    heap.push(item);
    while (index > 0) {
      const parent = (index - 1) >> 1;
      if (heap[parent][0] <= item[0]) break;
      heap[index] = heap[parent];
      index = parent;
    }
    heap[index] = item;
  }
  pop() {
    const heap = this.values;
    if (!heap.length) return null;
    const first = heap[0];
    const last = heap.pop();
    if (heap.length) {
      let index = 0;
      while (index * 2 + 1 < heap.length) {
        let child = index * 2 + 1;
        if (child + 1 < heap.length && heap[child + 1][0] < heap[child][0]) child++;
        if (last[0] <= heap[child][0]) break;
        heap[index] = heap[child];
        index = child;
      }
      heap[index] = last;
    }
    return first;
  }
}

function meshGraph(bytes) {
  assert.equal(bytes.toString('ascii', 0, 4), 'SFP1');
  const vertexCount = bytes.readUInt32LE(4);
  const faceCount = bytes.readUInt32LE(8);
  assert.ok(vertexCount >= 3 && vertexCount <= 1_000_000);
  assert.ok(faceCount >= 1 && faceCount <= 2_000_000);
  assert.equal(bytes.length, 20 + 12 * (vertexCount + faceCount));
  const points = Array.from({ length: vertexCount }, (_, index) => {
    const position = Array.from({ length: 3 }, (_, axis) =>
      bytes.readFloatLE(20 + 12 * index + 4 * axis));
    assert.ok(position.every(Number.isFinite));
    return position;
  });
  const edges = new Map();
  const key = (left, right) => Math.min(left, right) * vertexCount + Math.max(left, right);
  const faceStart = 20 + 12 * vertexCount;
  for (let index = 0; index < faceCount; index++) {
    const face = Array.from({ length: 3 }, (_, corner) =>
      bytes.readUInt32LE(faceStart + 12 * index + 4 * corner));
    assert.ok(face.every(vertex => vertex < vertexCount));
    assert.equal(new Set(face).size, 3);
    for (let corner = 0; corner < 3; corner++) {
      const left = face[corner];
      const right = face[(corner + 1) % 3];
      const edge = key(left, right);
      const delta = points[left].map((value, axis) => value - points[right][axis]);
      const length = Math.hypot(...delta);
      assert.ok(Number.isFinite(length) && length > 0, 'benchmark edge must be finite and nonzero');
      const previous = edges.get(edge);
      if (previous) {
        assert.ok(Math.abs(previous.length - length) <= 1e-12);
        previous.incidence++;
      } else edges.set(edge, { left, right, length, incidence: 1 });
    }
  }
  const adjacency = Array.from({ length: vertexCount }, () => []);
  for (const { left, right, length } of edges.values()) {
    adjacency[left].push([right, length]);
    adjacency[right].push([left, length]);
  }
  return { vertexCount, faceCount, edges, adjacency, key };
}

export function validateGeodesicSourceTopology(bytes) {
  const graph = meshGraph(bytes);
  const directions = new Map();
  const faceStart = 20 + 12 * graph.vertexCount;
  for (let index = 0; index < graph.faceCount; index++) {
    const face = Array.from({ length: 3 }, (_, corner) =>
      bytes.readUInt32LE(faceStart + 12 * index + 4 * corner));
    for (let corner = 0; corner < 3; corner++) {
      const left = face[corner];
      const right = face[(corner + 1) % 3];
      const key = graph.key(left, right);
      const counts = directions.get(key) ?? [0, 0];
      counts[left < right ? 0 : 1]++;
      directions.set(key, counts);
    }
  }
  return {
    boundary_edges: [...graph.edges.values()].filter(edge => edge.incidence === 1).length,
    non_manifold_edges: [...graph.edges.values()].filter(edge => edge.incidence > 2).length,
    orientation_conflicts: [...directions.values()].filter(([forward, backward]) =>
      forward + backward === 2 && (forward !== 1 || backward !== 1)).length,
  };
}

function shortestDistance(graph, source, target) {
  const distances = new Float64Array(graph.vertexCount);
  distances.fill(Infinity);
  distances[source] = 0;
  const queue = new MinHeap();
  queue.push([0, source]);
  for (let next; (next = queue.pop()) !== null;) {
    const [distance, vertex] = next;
    if (distance !== distances[vertex]) continue;
    if (vertex === target) return distance;
    for (const [neighbor, weight] of graph.adjacency[vertex]) {
      const proposed = distance + weight;
      if (proposed < distances[neighbor]) {
        distances[neighbor] = proposed;
        queue.push([proposed, neighbor]);
      }
    }
  }
  return Infinity;
}

export function validateGeodesicTrace(inputBytes, traceBytes, source, target, samples) {
  assert.ok(Number.isInteger(samples) && samples >= 1 && samples <= 10_000);
  const graph = meshGraph(inputBytes);
  assert.ok(Number.isInteger(source) && source >= 0 && source < graph.vertexCount);
  assert.ok(Number.isInteger(target) && target >= 0 && target < graph.vertexCount);
  assert.notEqual(source, target);
  assert.ok(traceBytes.length >= 16);
  assert.equal(traceBytes.toString('ascii', 0, 4), 'GFT1');
  assert.equal(traceBytes.readUInt32LE(4), samples + 21);
  assert.equal(traceBytes.readUInt32LE(8), source);
  assert.equal(traceBytes.readUInt32LE(12), target);
  const oracle = shortestDistance(graph, source, target);
  const tolerance = 1e-5 + 1e-6 * Math.abs(oracle);
  let offset = 16;
  let maxRecordedError = 0;
  let maxShortestError = 0;
  const unique = new Set();
  for (let record = 0; record < samples + 21; record++) {
    const start = offset;
    assert.ok(offset + 12 <= traceBytes.length, `record ${record} is truncated`);
    const count = traceBytes.readUInt32LE(offset);
    const claimed = traceBytes.readDoubleLE(offset + 4);
    offset += 12;
    assert.ok(count <= graph.vertexCount);
    assert.ok(offset + count * 4 <= traceBytes.length, `path ${record} is truncated`);
    if (!Number.isFinite(oracle)) {
      assert.equal(count, 0);
      assert.equal(claimed, Infinity);
    } else {
      assert.ok(count >= 2, `reachable path ${record} is empty`);
      const vertices = Array.from({ length: count }, (_, index) =>
        traceBytes.readUInt32LE(offset + index * 4));
      assert.equal(vertices[0], source);
      assert.equal(vertices.at(-1), target);
      assert.equal(new Set(vertices).size, count, `path ${record} repeats a vertex`);
      let length = 0;
      for (let index = 1; index < vertices.length; index++) {
        assert.ok(vertices[index] < graph.vertexCount);
        const edge = graph.edges.get(graph.key(vertices[index - 1], vertices[index]));
        assert.ok(edge, `path ${record} uses a non-source edge`);
        length += edge.length;
      }
      assert.ok(Number.isFinite(claimed) && claimed >= 0);
      const recordedError = Math.abs(claimed - length);
      const shortestError = Math.abs(length - oracle);
      assert.ok(recordedError <= tolerance, `path ${record} length misreported by ${recordedError}`);
      assert.ok(shortestError <= tolerance, `path ${record} exceeds Dijkstra optimum by ${shortestError}`);
      maxRecordedError = Math.max(maxRecordedError, recordedError);
      maxShortestError = Math.max(maxShortestError, shortestError);
    }
    offset += count * 4;
    unique.add(sha256(traceBytes.subarray(start, offset)));
  }
  assert.equal(offset, traceBytes.length, 'trailing GFT1 bytes');
  return {
    schema: 'photonmesh-geodesic-trace-audit-1',
    input_sha256: sha256(inputBytes), trace_sha256: sha256(traceBytes),
    source_vertices: graph.vertexCount, source_faces: graph.faceCount,
    boundary_edges: [...graph.edges.values()].filter(edge => edge.incidence === 1).length,
    non_manifold_edges: [...graph.edges.values()].filter(edge => edge.incidence > 2).length,
    source, target, records: samples + 21, oracle_distance: oracle,
    unique_outputs: unique.size, output_sha256: [...unique].sort(),
    max_recorded_length_error: maxRecordedError,
    max_shortest_path_error: maxShortestError,
    tolerance,
  };
}

if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1])) {
  const [inputPath, tracePath, sourceText, targetText, sampleText] = process.argv.slice(2);
  assert.ok(inputPath && tracePath && sourceText && targetText && sampleText && process.argv.length === 7,
    'usage: validate-geodesic-screen.mjs INPUT.sfp OUTPUT.gft SOURCE TARGET SAMPLES');
  const report = validateGeodesicTrace(readFileSync(inputPath), readFileSync(tracePath),
    Number(sourceText), Number(targetText), Number(sampleText));
  process.stdout.write(`${JSON.stringify(report)}\n`);
}

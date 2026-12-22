import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { decodeFixture, decodeTrace } from './simplification-trace.mjs';

export const VERTEX_LINK_CONTRACT = 'connected-simple-cycle-per-referenced-vertex-v1';

// Independent combinatorial check: an interior manifold vertex has one
// connected simple cycle as its triangle link. Edge incidence alone misses
// two otherwise closed shells pinched together at one indexed vertex.
export function closedVertexLinks(mesh) {
  const links = Array.from({ length: mesh.points.length }, () => new Map());
  const duplicated = new Set();
  for (const face of mesh.faces) {
    assert.ok(face.length === 3 && new Set(face).size === 3 &&
      face.every(index => Number.isInteger(index) && index >= 0 && index < links.length),
    'invalid triangle indices in vertex-link audit');
    for (let corner = 0; corner < 3; ++corner) {
      const vertex = face[corner], a = face[(corner + 1) % 3], b = face[(corner + 2) % 3];
      const link = links[vertex];
      if (!link.has(a)) link.set(a, new Set());
      if (!link.has(b)) link.set(b, new Set());
      if (link.get(a).has(b)) duplicated.add(vertex);
      link.get(a).add(b);
      link.get(b).add(a);
    }
  }
  let unreferenced = 0;
  const invalid = [];
  for (const [vertex, link] of links.entries()) {
    if (link.size === 0) { ++unreferenced; continue; }
    let valid = link.size >= 3 && !duplicated.has(vertex) &&
      [...link.values()].every(neighbors => neighbors.size === 2);
    if (valid) {
      const reached = new Set(), stack = [link.keys().next().value];
      while (stack.length !== 0) {
        const node = stack.pop();
        if (reached.has(node)) continue;
        reached.add(node);
        for (const next of link.get(node)) stack.push(next);
      }
      valid = reached.size === link.size;
    }
    if (!valid) invalid.push(vertex);
  }
  return { referenced_vertices: links.length - unreferenced,
    unreferenced_vertices: unreferenced, invalid_closed_vertex_links: invalid.length,
    invalid_vertex_ids: invalid };
}

export function certifyClosedVertexLinks(inputBytes, traceBytes) {
  const source = decodeFixture(inputBytes), trace = decodeTrace(traceBytes);
  const sourceAudit = closedVertexLinks(source);
  assert.equal(sourceAudit.invalid_closed_vertex_links, 0, 'source has a non-cycle vertex link');
  const outputs = trace.unique.map(mesh => {
    const audit = closedVertexLinks(mesh);
    assert.equal(audit.invalid_closed_vertex_links, 0,
      `output ${mesh.sha256} has a non-cycle vertex link`);
    return { output_sha256: mesh.sha256, ...audit };
  });
  const hash = bytes => createHash('sha256').update(bytes).digest('hex');
  return { schema: 'photonmesh-simplification-vertex-link-audit-1',
    contract: VERTEX_LINK_CONTRACT, input_sha256: hash(inputBytes),
    trace_sha256: hash(traceBytes), records: trace.count, source: sourceAudit, outputs,
    passed: true };
}

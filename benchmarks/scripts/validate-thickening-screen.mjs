// Independent integer-grid coverage oracle for the frozen planar thickening
// contract. No production geometry routines or area-only acceptance tests.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2],
  a[0]*b[1]-a[1]*b[0]];
const sub = (a, b) => a.map((x, i) => x-b[i]);
const dot = (a, b) => a.reduce((sum, x, i) => sum+x*b[i], 0);

export function validateSheetFixture(bytes) {
  assert.ok(bytes.length >= 20 && bytes.toString('ascii', 0, 4) === 'SFP1',
    'invalid sheet SFP1 header');
  const vertices = bytes.readUInt32LE(4), faces = bytes.readUInt32LE(8);
  const n = Math.sqrt(vertices)-1;
  assert.ok(n === 8 || n === 32, 'only frozen 8/32-cell square grids admitted');
  assert.equal(faces, 2*n*n);
  assert.equal(bytes.readUInt32LE(12), 0, 'unused target must be zero');
  assert.equal(bytes.readUInt32LE(16), 0, 'attributes/policies not admitted');
  assert.equal(bytes.length, 20+12*(vertices+faces));
  let offset = 20;
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) {
    assert.equal(bytes.readFloatLE(offset), -1+2*i/n);
    assert.equal(bytes.readFloatLE(offset+4), -1+2*j/n);
    assert.equal(bytes.readFloatLE(offset+8), 0);
    offset += 12;
  }
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const a = j*(n+1)+i, b = a+1, c = a+n+1, d = c+1;
    for (const face of [[a,b,c],[b,d,c]]) for (const index of face) {
      assert.equal(bytes.readUInt32LE(offset), index, 'source grid topology changed');
      offset += 4;
    }
  }
  return { cells_per_side: n, vertices, faces, sha256: hash(bytes) };
}

function auditMesh(payload, n) {
  const vertexCount = payload.readUInt32LE(0), faceCount = payload.readUInt32LE(4);
  assert.equal(vertexCount, 2*(n+1)*(n+1), 'layer vertices missing or duplicated');
  assert.equal(faceCount, 4*n*n+8*n, 'shell faces missing or duplicated');
  const points = [], coordinates = new Set();
  let offset = 8;
  for (let vertex = 0; vertex < vertexCount; vertex++) {
    const raw = [payload.readFloatLE(offset), payload.readFloatLE(offset+4),
      payload.readFloatLE(offset+8)];
    offset += 12;
    assert.ok(raw.every(Number.isFinite), 'non-finite shell vertex');
    const point = [(raw[0]+1)*n/2, (raw[1]+1)*n/2, (raw[2]+1/16)*8];
    assert.ok(point.every(Number.isInteger), 'output left the exact source/thickness lattice');
    assert.ok(point[0] >= 0 && point[0] <= n && point[1] >= 0 && point[1] <= n &&
      (point[2] === 0 || point[2] === 1), 'output outside the exact box');
    const key = point.join(',');
    assert.ok(!coordinates.has(key), 'coincident layer vertices');
    coordinates.add(key);
    points.push(point);
  }
  const cells = new Map(), edges = new Map(), referenced = new Set();
  const links = Array.from({ length: vertexCount }, () => new Map());
  const parent = Array.from({ length: vertexCount }, (_, i) => i);
  const find = vertex => {
    while (parent[vertex] !== vertex) {
      parent[vertex] = parent[parent[vertex]];
      vertex = parent[vertex];
    }
    return vertex;
  };
  let volumeNumerator = 0;
  for (let faceIndex = 0; faceIndex < faceCount; faceIndex++) {
    const face = [payload.readUInt32LE(offset), payload.readUInt32LE(offset+4),
      payload.readUInt32LE(offset+8)];
    offset += 12;
    assert.ok(face.every(index => index < vertexCount), 'face index out of range');
    assert.equal(new Set(face).size, 3, 'degenerate index face');
    const triangle = face.map(index => points[index]);
    const normal = cross(sub(triangle[1], triangle[0]), sub(triangle[2], triangle[0]));
    const axes = [0,1,2].filter(axis => normal[axis] !== 0);
    assert.equal(axes.length, 1, 'non-planar box face or geometric degeneracy');
    const axis = axes[0], side = triangle[0][axis], maximum = axis === 2 ? 1 : n;
    assert.ok(side === 0 || side === maximum, 'internal shell face');
    assert.ok(triangle.every(point => point[axis] === side), 'face not in box plane');
    assert.ok(normal[axis]*(side === 0 ? -1 : 1) > 0, 'incorrectly oriented face');
    const [u,v] = [0,1,2].filter(candidate => candidate !== axis);
    const minU = Math.min(...triangle.map(point => point[u]));
    const minV = Math.min(...triangle.map(point => point[v]));
    assert.equal(Math.max(...triangle.map(point => point[u]))-minU, 1,
      'triangle spans more/less than one frozen face cell');
    assert.equal(Math.max(...triangle.map(point => point[v]))-minV, 1,
      'triangle spans more/less than one frozen face cell');
    const corners = triangle.map(point => point[u]-minU+2*(point[v]-minV));
    assert.equal(new Set(corners).size, 3, 'repeated cell corner');
    const missingCorner = 6-corners.reduce((sum, corner) => sum+corner, 0);
    const key = `${axis}/${side}/${minU}/${minV}`;
    if (!cells.has(key)) cells.set(key, []);
    cells.get(key).push(missingCorner);

    const scaled = triangle.map(point => [2*point[0]-n, 2*point[1]-n, 2*point[2]-1]);
    volumeNumerator += dot(scaled[0], cross(scaled[1], scaled[2]));
    for (let k = 0; k < 3; k++) {
      const a = face[k], b = face[(k+1)%3], c = face[(k+2)%3];
      referenced.add(a);
      parent[find(b)] = find(a);
      const edgeKey = `${Math.min(a,b)}/${Math.max(a,b)}`;
      if (!edges.has(edgeKey)) edges.set(edgeKey, { count: 0, balance: 0 });
      const edge = edges.get(edgeKey);
      edge.count++;
      edge.balance += a < b ? 1 : -1;
      for (const [from,to] of [[b,c],[c,b]]) {
        if (!links[a].has(from)) links[a].set(from, []);
        links[a].get(from).push(to);
      }
    }
  }
  for (let axis = 0; axis < 3; axis++) {
    const [u,v] = [0,1,2].filter(candidate => candidate !== axis);
    const maxU = u === 2 ? 1 : n, maxV = v === 2 ? 1 : n;
    for (const side of [0,axis === 2 ? 1 : n]) {
      for (let i = 0; i < maxU; i++) for (let j = 0; j < maxV; j++) {
        const corners = cells.get(`${axis}/${side}/${i}/${j}`);
        assert.equal(corners?.length, 2, 'missing/overcovered box cell');
        // Opposite missing corners are the two complementary halves of a quad.
        // This proves no positive-area overlap as well as complete coverage.
        assert.equal(corners[0]^corners[1], 3, 'overlapping triangles leave a cell hole');
      }
    }
  }
  assert.equal(cells.size, 2*n*n+4*n, 'extra face cell');
  assert.equal(referenced.size, vertexCount, 'unreferenced output vertex');
  assert.ok([...edges.values()].every(edge => edge.count === 2 && edge.balance === 0),
    'open/non-manifold edge or orientation conflict');
  assert.equal(new Set([...referenced].map(find)).size, 1, 'disconnected shell');
  for (const link of links) {
    assert.ok([...link.values()].every(neighbors => neighbors.length === 2),
      'non-manifold vertex link degree');
    const stack = [link.keys().next().value], visited = new Set();
    while (stack.length) {
      const vertex = stack.pop();
      if (visited.has(vertex)) continue;
      visited.add(vertex);
      stack.push(...link.get(vertex));
    }
    assert.equal(visited.size, link.size, 'disconnected/non-manifold vertex link');
  }
  assert.equal(vertexCount-edges.size+faceCount, 2, 'wrong shell Euler characteristic');
  assert.equal(volumeNumerator, 48*n*n, 'wrong exact signed volume');
  return { vertices: vertexCount, faces: faceCount, edges: edges.size,
    closed: true, boundary_edges: 0, non_manifold_edges: 0,
    orientation_conflicts: 0, manifold_vertex_links: true, components: 1,
    euler_characteristic: 2, exact_volume: 0.5, exact_area: 9,
    exact_face_cells: cells.size, complete_nonoverlapping_face_coverage: true,
    payload_sha256: hash(payload) };
}

export function validateThickening(inputBytes, traceBytes, expectedRecords = 10_021) {
  const fixture = validateSheetFixture(inputBytes);
  assert.ok(Number.isInteger(expectedRecords) && expectedRecords >= 22 && expectedRecords <= 10_021);
  assert.ok(traceBytes.length >= 12 && traceBytes.toString('ascii', 0, 4) === 'OFT1',
    'invalid OFT1 header');
  const records = traceBytes.readUInt32LE(4), uniqueCount = traceBytes.readUInt32LE(8);
  assert.equal(records, expectedRecords, 'wrong cold/warmup/sample output count');
  assert.ok(uniqueCount > 0 && uniqueCount <= records, 'invalid unique output count');
  let offset = 12;
  const outputs = [], payloadHashes = new Set();
  for (let output = 0; output < uniqueCount; output++) {
    assert.ok(offset+8 <= traceBytes.length, 'truncated output header');
    const vertices = traceBytes.readUInt32LE(offset), faces = traceBytes.readUInt32LE(offset+4);
    assert.equal(vertices, 2*(fixture.cells_per_side+1)**2);
    assert.equal(faces, 4*fixture.cells_per_side**2+8*fixture.cells_per_side);
    const end = offset+8+12*(vertices+faces);
    assert.ok(end <= traceBytes.length, 'truncated output payload');
    const payload = traceBytes.subarray(offset, end);
    const audit = auditMesh(payload, fixture.cells_per_side);
    assert.ok(!payloadHashes.has(audit.payload_sha256), 'duplicate unique trace payload');
    payloadHashes.add(audit.payload_sha256);
    outputs.push(audit);
    offset = end;
  }
  assert.equal(traceBytes.length, offset+4*records, 'trailing/truncated record references');
  const referencedOutputs = new Set();
  for (let record = 0; record < records; record++) {
    const index = traceBytes.readUInt32LE(offset+4*record);
    assert.ok(index < uniqueCount, 'record references missing payload');
    referencedOutputs.add(index);
  }
  assert.equal(referencedOutputs.size, uniqueCount, 'unreferenced unique payload');
  return { schema: 'photonmesh-planar-thickening-audit-1', fixture,
    records, unique_outputs: uniqueCount,
    trace_semantics: 'full-output dictionary with per-call byte-equality-checked references',
    trace_sha256: hash(traceBytes), outputs };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  assert.ok(process.argv.length === 4 || process.argv.length === 5,
    'usage: node validate-thickening-screen.mjs INPUT.sfp OUTPUT.oft [RECORDS]');
  console.log(JSON.stringify(validateThickening(readFileSync(process.argv[2]),
    readFileSync(process.argv[3]), process.argv[4] === undefined ? 10_021 : Number(process.argv[4]))));
}

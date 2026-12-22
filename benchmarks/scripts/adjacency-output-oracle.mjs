// Independent source-index incidence oracle. No production adjacency routine,
// sphere-specific edge counts, welding, repair or favorable-input filtering.
import {createHash} from 'node:crypto';
const sha = bytes => createHash('sha256').update(bytes).digest('hex');

export function parseIndexedTriangleObj(text) {
  const vertices = [], faces = [];
  for (const [lineIndex, raw] of text.split(/\r?\n/).entries()) {
    const words = raw.split('#')[0].trim().split(/\s+/);
    if (!words[0]) continue;
    if (words[0] === 'v') {
      if (words.length !== 4 || words.slice(1).some(w => !/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(w)))
        throw Error(`invalid vertex at line ${lineIndex + 1}`);
      const v = words.slice(1).map(w => Math.fround(Number(w)));
      if (!v.every(Number.isFinite)) throw Error('nonfinite vertex');
      vertices.push(v);
    } else if (words[0] === 'f') {
      if (words.length !== 4 || words.slice(1).some(w => !/^[1-9][0-9]*$/.test(w)))
        throw Error(`invalid triangular source face at line ${lineIndex + 1}`);
      const f = words.slice(1).map(w => Number(w) - 1);
      if (f.some(i => !Number.isSafeInteger(i) || i >= vertices.length || i > 0xffffffff))
        throw Error('face index outside source vertices');
      faces.push(f);
    } else throw Error(`unsupported topology fixture token: ${words[0]}`);
  }
  return {vertices, faces};
}

export function adjacencyOracle(text) {
  const {vertices, faces} = parseIndexedTriangleObj(text);
  const input = Buffer.alloc(16 + 12 * vertices.length + 12 * faces.length);
  input.writeBigUInt64LE(BigInt(vertices.length), 0);
  input.writeBigUInt64LE(BigInt(faces.length), 8);
  let cursor = 16;
  for (const v of vertices) for (const value of v) { input.writeFloatLE(value, cursor); cursor += 4; }
  for (const f of faces) for (const id of f) { input.writeUInt32LE(id, cursor); cursor += 4; }
  const incidence = new Map();
  for (const [id, face] of faces.entries()) for (let corner = 0; corner < 3; corner++) {
    const a = face[corner], b = face[(corner + 1) % 3];
    const edge = [Math.min(a, b), Math.max(a, b)], key = edge.join(',');
    if (!incidence.has(key)) incidence.set(key, {edge, faces: [], direction: 0});
    const entry = incidence.get(key);
    entry.faces.push(id); // Retains repeated same-face/self-edge uses.
    entry.direction += a < b ? 1 : a > b ? -1 : 0;
  }
  const edges = [...incidence.values()].sort((a, b) => a.edge[0] - b.edge[0] || a.edge[1] - b.edge[1]);
  const uses = 3 * faces.length;
  const sidecar = Buffer.alloc(16 + 16 + 8 * edges.length + 8 * (edges.length + 1) + 4 * uses);
  sidecar.write('BCV1', 0, 'ascii'); sidecar.writeUInt32LE(12, 4);
  sidecar.writeBigUInt64LE(BigInt(edges.length), 8);
  sidecar.writeBigUInt64LE(BigInt(vertices.length), 16);
  sidecar.writeBigUInt64LE(BigInt(faces.length), 24);
  cursor = 32;
  for (const {edge} of edges) for (const id of edge) { sidecar.writeUInt32LE(id, cursor); cursor += 4; }
  let offset = 0;
  sidecar.writeBigUInt64LE(0n, cursor); cursor += 8;
  for (const entry of edges) { offset += entry.faces.length; sidecar.writeBigUInt64LE(BigInt(offset), cursor); cursor += 8; }
  for (const entry of edges) for (const id of entry.faces) { sidecar.writeUInt32LE(id, cursor); cursor += 4; }
  if (cursor !== sidecar.length || offset !== uses) throw Error('oracle shape error');
  return {input_exact_hash: sha(input), output_exact_hash: sha(sidecar.subarray(8)),
    sidecar_sha256: sha(sidecar), vertices: vertices.length, faces: faces.length,
    edges: edges.length, uses, sidecar};
}

export function verifyAdjacencySidecar(bytes, oracle) {
  if (!Buffer.isBuffer(bytes) || !bytes.equals(oracle.sidecar))
    throw Error('physical adjacency output differs from independent ordered source oracle');
}

import assert from 'node:assert/strict';

const mask = (1n << 64n) - 1n;
const offset = 14_695_981_039_346_656_037n;
const prime = 1_099_511_628_211n;
const floatWord = new DataView(new ArrayBuffer(8));

function addWord(hash, word) {
  for (let byte = 0; byte < 8; byte++) {
    hash ^= (word >> BigInt(byte * 8)) & 255n;
    hash = (hash * prime) & mask;
  }
  return hash;
}

function bitsOfF64(value) {
  floatWord.setFloat64(0, value, true);
  return floatWord.getBigUint64(0, true);
}

function hex(hash) {
  return hash.toString(16).padStart(16, '0');
}

export function expectedBatchTrace(mesh, count) {
  assert.ok(Number.isInteger(count) && count > 0);
  let meshHash = addWord(offset, BigInt(mesh.vertices.length));
  meshHash = addWord(meshHash, BigInt(mesh.triangles.length));
  for (const vertex of mesh.vertices) {
    assert.equal(vertex.length, 3);
    for (const coordinate of vertex) {
      assert.ok(Number.isFinite(coordinate));
      meshHash = addWord(meshHash, bitsOfF64(coordinate));
    }
  }
  for (const triangle of mesh.triangles) {
    assert.equal(triangle.length, 3);
    for (const index of triangle) {
      assert.ok(Number.isSafeInteger(index) && index >= 0);
      meshHash = addWord(meshHash, BigInt(index));
    }
  }
  let batchHash = offset;
  for (let operation = 0; operation < count; operation++)
    batchHash = addWord(batchHash, meshHash);
  return hex(batchHash);
}

export function verifyCubeOutputTraces(single, probeMesh, samples, warmup, operationsPerTick) {
  assert.equal(single.size, probeMesh.size);
  const oneShot = expectedBatchTrace(probeMesh, 1);
  const batch = expectedBatchTrace(probeMesh, operationsPerTick);
  assert.equal(single.one_shot_trace, oneShot, 'one-shot output trace mismatch');
  assert.equal(single.warmup_traces.length, warmup);
  assert.equal(single.warm_traces.length, samples);
  for (const [index, trace] of single.warmup_traces.entries())
    assert.equal(trace, batch, `warmup output trace mismatch at tick ${index}`);
  for (const [index, trace] of single.warm_traces.entries())
    assert.equal(trace, batch, `warm output trace mismatch at tick ${index}`);
}

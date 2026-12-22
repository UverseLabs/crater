#!/usr/bin/env node
// Serialized native development screen. Passing this oracle alone does not
// publish a feature-matrix row; clean binaries and assembly are still needed.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { delimiter, resolve } from 'node:path';

const [samplesText, directoryText, photonText, meshlibText, controlText] = process.argv.slice(2);
assert.ok(samplesText && directoryText && photonText && meshlibText &&
  (process.argv.length === 6 || process.argv.length === 7),
  'usage: compare-radius-outliers.mjs SAMPLES NEW_DIR PHOTON_BIN MESHLIB_BIN [OLD_PHOTON_BIN]');
const samples = Number(samplesText);
assert.ok(Number.isInteger(samples) && samples >= 1 && samples <= 10_000);
const directory = resolve(directoryText);
const binaries = { photonmesh: resolve(photonText), meshlib: resolve(meshlibText),
  ...(controlText ? { control: resolve(controlText) } : {}) };
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const workload = JSON.parse(readFileSync(
  new URL('../radius-outlier-workloads-v1.json', import.meta.url), 'utf8'));
assert.equal(workload.schema, 'photonmesh-radius-outlier-workloads-1');
assert.equal(workload.radius_f32, 1.25);
assert.equal(workload.minimum_neighbors, 5);
const binaryHashes = Object.fromEntries(Object.entries(binaries).map(([name, path]) =>
  [name, hash(readFileSync(path))]));
mkdirSync(directory);

function fixture(count) {
  assert.ok(count === 256 || count === 4096);
  const bytes = Buffer.alloc(20 + count * 12);
  bytes.write('RFP1');
  bytes.writeBigUInt64LE(BigInt(count), 4);
  bytes.writeFloatLE(1.25, 12);
  bytes.writeUInt32LE(5, 16);
  const side = count === 256 ? 8 : 16;
  const multiplier = count === 256 ? 73 : 977;
  let previous = [0, 0, 0];
  for (let i = 0; i < count; ++i) {
    const permuted = (i * multiplier) % count;
    const point = i > 0 && i % 17 === 0 ? previous :
      [permuted % side, Math.floor(permuted / side) % side,
        Math.floor(permuted / (side * side))];
    for (let axis = 0; axis < 3; ++axis)
      bytes.writeFloatLE(point[axis], 20 + i * 12 + axis * 4);
    previous = point;
  }
  return bytes;
}

function oracle(input) {
  const count = Number(input.readBigUInt64LE(4));
  const radius = input.readFloatLE(12);
  const minimum = input.readUInt32LE(16);
  const points = Array.from({ length: count }, (_, index) =>
    [0, 1, 2].map(axis => input.readFloatLE(20 + index * 12 + axis * 4)));
  const counts = new Uint32Array(count);
  const radiusSquared = radius * radius;
  for (let i = 0; i < count; ++i) for (let j = i + 1; j < count; ++j) {
    const squared = points[i].reduce((sum, value, axis) =>
      sum + (value - points[j][axis]) ** 2, 0);
    assert.ok(Math.abs(squared - radiusSquared) > 0.25,
      `pair ${i}/${j} is too close to the radius boundary`);
    if (squared <= radiusSquared) { ++counts[i]; ++counts[j]; }
  }
  const record = Buffer.alloc(count * 2);
  for (let i = 0; i < count; ++i) {
    assert.ok(counts[i] <= 254, 'MeshLib count saturation would make output non-equivalent');
    record[i] = counts[i];
    record[count + i] = Number(counts[i] < minimum);
  }
  return record;
}

function rank(values, fraction) {
  return [...values].sort((a, b) => a - b)[Math.ceil(values.length * fraction) - 1];
}

function validate(report, reportBytes, input, trace, expected, count) {
  assert.equal(report.schema, 'photonmesh-radius-outlier-screen-1');
  assert.equal(report.evidence_status, 'development-not-certified');
  assert.equal(report.count, count);
  assert.equal(report.radius, 1.25);
  assert.equal(report.minimum_neighbors, 5);
  assert.equal(report.samples, samples);
  assert.equal(report.warmup, 20);
  assert.equal(report.outputs_checked, samples + 21);
  assert.equal(report.input_sha256, hash(input));
  assert.equal(report.trace_sha256, hash(trace));
  assert.equal(report.warm_ms.length, samples);
  assert.ok(Number.isFinite(report.one_shot_ms) && report.one_shot_ms > 0);
  assert.ok(report.warm_ms.every(value => Number.isFinite(value) && value > 0));
  assert.ok(reportBytes.length < 8 * 1024 * 1024);
  assert.equal(trace.toString('ascii', 0, 4), 'RFT1');
  assert.equal(Number(trace.readBigUInt64LE(4)), samples + 21);
  assert.equal(trace.readUInt32LE(12), count);
  assert.equal(trace.length, 16 + (samples + 21) * expected.length);
  for (let index = 0; index < samples + 21; ++index) {
    const start = 16 + index * expected.length;
    assert.ok(trace.subarray(start, start + expected.length).equals(expected),
      `${report.library} output ${index} differs from independent brute-force oracle`);
  }
}

// Folders with MeshLib's DLLs, separated like PATH.
const meshlibRuntime = [process.env.MESHLIB_RUNTIME, process.env.PATH].filter(Boolean).join(delimiter);
const rows = [];
for (const count of [256, 4096]) {
  const input = fixture(count);
  assert.equal(hash(input), workload.fixtures[`cloud-${count}`].input_sha256,
    'generated fixture differs from frozen workload');
  const expected = oracle(input);
  const inputPath = `${directory}/cloud-${count}.rfp`;
  writeFileSync(inputPath, input, { flag: 'wx' });
  const orders = controlText ?
    [['control', 'photonmesh', 'meshlib'], ['meshlib', 'photonmesh', 'control']] :
    [['photonmesh', 'meshlib'], ['meshlib', 'photonmesh']];
  for (const [round, order] of orders.entries()) {
    const pair = {};
    for (const name of order) {
      const stem = `${directory}/r${round}-${name}-cloud-${count}`;
      const tracePath = `${stem}.rft`;
      const reportBytes = execFileSync(binaries[name], [inputPath, String(samples), tracePath], {
        maxBuffer: 8 * 1024 * 1024,
        env: name === 'meshlib' ? { ...process.env, PATH: meshlibRuntime } : process.env,
      });
      writeFileSync(`${stem}.json`, reportBytes, { flag: 'wx' });
      const report = JSON.parse(reportBytes.toString('utf8'));
      assert.equal(report.library, name === 'control' ? 'photonmesh' : name);
      const trace = readFileSync(tracePath);
      validate(report, reportBytes, input, trace, expected, count);
      pair[name] = { report, trace };
      process.stderr.write(`cloud-${count} round ${round + 1} ${name}: ` +
        `${report.outputs_checked} outputs independently validated\n`);
    }
    assert.ok(pair.photonmesh.trace.equals(pair.meshlib.trace),
      'libraries emitted different exact ordered traces');
    if (controlText) assert.ok(pair.photonmesh.trace.equals(pair.control.trace),
      'old/new PhotonMesh binaries emitted different exact ordered traces');
    const photon = pair.photonmesh.report;
    const meshlib = pair.meshlib.report;
    const row = { count, round, photon_median_ms: rank(photon.warm_ms, .5),
      meshlib_median_ms: rank(meshlib.warm_ms, .5),
      median_x: rank(meshlib.warm_ms, .5) / rank(photon.warm_ms, .5),
      p95_x: rank(meshlib.warm_ms, .95) / rank(photon.warm_ms, .95),
      p99_x: rank(meshlib.warm_ms, .99) / rank(photon.warm_ms, .99),
      one_shot_x: meshlib.one_shot_ms / photon.one_shot_ms,
      output_sha256: photon.trace_sha256 };
    if (controlText) {
      row.control_median_ms = rank(pair.control.report.warm_ms, .5);
      row.control_vs_new_median_x = row.control_median_ms / row.photon_median_ms;
      row.control_vs_new_p95_x = rank(pair.control.report.warm_ms, .95) /
        rank(photon.warm_ms, .95);
      row.control_vs_new_p99_x = rank(pair.control.report.warm_ms, .99) /
        rank(photon.warm_ms, .99);
    }
    rows.push(row);
    console.log(`cloud-${count} round ${round + 1}: ` +
      `MeshLib/Photon median ${row.median_x.toFixed(3)}x, ` +
      `p95 ${row.p95_x.toFixed(3)}x, p99 ${row.p99_x.toFixed(3)}x` +
      (controlText ? `; old/new median ${row.control_vs_new_median_x.toFixed(3)}x, ` +
        `p95 ${row.control_vs_new_p95_x.toFixed(3)}x` : ''));
  }
}
for (const [name, path] of Object.entries(binaries))
  assert.equal(hash(readFileSync(path)), binaryHashes[name], `${name} binary changed during campaign`);
writeFileSync(`${directory}/development-summary.json`, `${JSON.stringify({
  schema: 'photonmesh-radius-outlier-development-1',
  evidence_status: 'development-not-certified',
  samples_per_run: samples, binary_sha256: binaryHashes,
  orders: controlText ?
    [['control', 'photonmesh', 'meshlib'], ['meshlib', 'photonmesh', 'control']] :
    [['photonmesh', 'meshlib'], ['meshlib', 'photonmesh']], rows,
}, null, 2)}\n`, { flag: 'wx' });

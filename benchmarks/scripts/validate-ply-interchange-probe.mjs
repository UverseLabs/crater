#!/usr/bin/env node
// Independent byte-exact indexed-geometry check for the narrow binary-PLY
// interchange probe. It deliberately does not use either producer's parser.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const hash = bytes => createHash('sha256').update(bytes).digest('hex');

export function validatePlyGeometry(source, output) {
  assert.ok(source.length >= 20);
  assert.equal(source.toString('ascii', 0, 4), 'SFP1');
  const vertices = source.readUInt32LE(4);
  const triangles = source.readUInt32LE(8);
  assert.ok(vertices >= 3 && vertices <= 1_000_000);
  assert.ok(triangles >= 1 && triangles <= 2_000_000);
  assert.equal(source.length, 20 + 12 * (vertices + triangles));
  const headerEnd = output.indexOf(Buffer.from('end_header\n', 'ascii'));
  assert.ok(headerEnd >= 0 && headerEnd < 8192, 'PLY end_header is absent or unbounded');
  const header = output.toString('ascii', 0, headerEnd + 11);
  const lines = header.trimEnd().split('\n');
  assert.equal(lines[0], 'ply');
  assert.equal(lines[1], 'format binary_little_endian 1.0');
  assert.equal(lines.at(-1), 'end_header');
  const semantic = lines.slice(2, -1).filter(line => !line.startsWith('comment '));
  assert.equal(semantic.length, 6);
  assert.deepEqual(semantic.slice(0, 5), [
    `element vertex ${vertices}`,
    'property float x', 'property float y', 'property float z',
    `element face ${triangles}`,
  ]);
  assert.match(semantic[5], /^property list uchar (?:int|uint) vertex_indices$/);
  let offset = headerEnd + 11;
  assert.equal(output.length, offset + 12 * vertices + 13 * triangles);
  for (let vertex = 0; vertex < vertices; vertex++) {
    for (let axis = 0; axis < 3; axis++) {
      assert.equal(output.readUInt32LE(offset), source.readUInt32LE(20 + 12 * vertex + 4 * axis),
        `vertex ${vertex} axis ${axis} differs in f32 bits`);
      offset += 4;
    }
  }
  for (let face = 0; face < triangles; face++) {
    assert.equal(output.readUInt8(offset++), 3, `face ${face} is not triangular`);
    for (let corner = 0; corner < 3; corner++) {
      assert.equal(output.readUInt32LE(offset),
        source.readUInt32LE(20 + 12 * vertices + 12 * face + 4 * corner),
        `face ${face} corner ${corner} differs`);
      offset += 4;
    }
  }
  assert.equal(offset, output.length);
  return { schema: 'photonmesh-ply-indexed-probe-audit-1', vertices, triangles,
    source_sha256: hash(source), output_sha256: hash(output),
    format: 'binary_little_endian 1.0', vertex_coordinate_bits_equal: true,
    ordered_triangle_indices_equal: true };
}

if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1])) {
  assert.equal(process.argv.length, 4,
    'usage: validate-ply-interchange-probe.mjs INPUT.sfp OUTPUT.ply');
  process.stdout.write(`${JSON.stringify(validatePlyGeometry(
    readFileSync(process.argv[2]), readFileSync(process.argv[3])))}\n`);
}

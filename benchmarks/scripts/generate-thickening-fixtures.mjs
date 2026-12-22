// Frozen dyadic +Z square-sheet inputs; never overwrite an existing fixture set.
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { resolve, join } from 'node:path';

assert.equal(process.argv.length, 3,
  'usage: node generate-thickening-fixtures.mjs NEW_OUTPUT_DIR');
const directory = resolve(process.argv[2]);
assert.ok(!existsSync(directory), 'refusing to overwrite fixture directory');
mkdirSync(directory, { recursive: true });
for (const n of [8,32]) {
  const vertices = (n+1)**2, faces = 2*n*n;
  const bytes = Buffer.alloc(20+12*(vertices+faces));
  bytes.write('SFP1'); bytes.writeUInt32LE(vertices, 4); bytes.writeUInt32LE(faces, 8);
  let offset = 20;
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) {
    bytes.writeFloatLE(-1+2*i/n, offset); bytes.writeFloatLE(-1+2*j/n, offset+4);
    bytes.writeFloatLE(0, offset+8); offset += 12;
  }
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const a = j*(n+1)+i, b = a+1, c = a+n+1, d = c+1;
    for (const face of [[a,b,c],[b,d,c]]) for (const index of face) {
      bytes.writeUInt32LE(index, offset); offset += 4;
    }
  }
  writeFileSync(join(directory, `sheet-grid-${n}.sfp`), bytes, { flag: 'wx' });
}

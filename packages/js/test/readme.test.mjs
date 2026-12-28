import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import * as crater from '@uverse.dev/crater';
import { CraterGpu, GpuMesh, GpuMeshResident, GpuResident } from '@uverse.dev/crater/gpu';

/** The README says what runs where. It has to be complete and true. */
test('the list of operations in the README is the list in the package', () => {
  const readme = readFileSync(new URL('../README.md', import.meta.url), 'utf8');
  const table = readme.split('## All operations')[1].split('`outerShell` cannot')[0];
  const rows = table.split('\n').filter((line) => line.startsWith('| `')).map((line) => line.split('|').slice(1, -1).map((cell) => cell.trim()));
  const listed = rows.flatMap(([names, , cpu, gpu, stays]) => [...names.matchAll(/`(\w+)`/g)].map(([, name]) => ({ name, cpu: !!cpu, gpu: !!gpu, stays: /[✓◐]/.test(stays), copied: stays === '↑' })));
  const others = ['CraterError', 'configure', 'ready', 'release'];
  const names = Object.keys(crater).filter((name) => !others.includes(name)).sort();
  assert.deepEqual(listed.map(({ name }) => name).sort(), names);
  assert.ok(listed.every(({ cpu }) => cpu));
  for (const { name, gpu } of listed) assert.equal(name in CraterGpu.prototype, gpu, name);
  // Other names for the same thing, where a result stays on the GPU.
  const also = { shape: 'sphere', writeMesh: 'ply' };
  const keeping = [GpuResident, GpuMeshResident, GpuMesh].flatMap(({ prototype }) => Object.getOwnPropertyNames(prototype));
  for (const { name, gpu, stays, copied } of listed) {
    assert.equal(keeping.includes(also[name] ?? name), stays || copied, name);
    assert.equal(gpu, stays || copied, `${name} works on the GPU, but its result cannot stay there`);
  }
  const count = (key) => listed.filter((operation) => operation[key]).length;
  assert.ok(readme.includes(`All ${names.length} operations run on the CPU everywhere. With WebGPU, ${count('gpu')}\n`));
  assert.ok(readme.includes(`and ${count('stays')} of those can leave`));
  assert.ok(readme.includes(`The other ${count('copied')} are copied there`));
});

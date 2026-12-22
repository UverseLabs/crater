#!/usr/bin/env node
// Correctness-only native capability gate; never emits a timing row.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';

const [executable] = process.argv.slice(2);
if (!executable || process.argv.length !== 3)
  throw Error('usage: node benchmarks/scripts/check-meshlib-crease-capability.mjs PROBE_EXE');
const oneCubeEdges = [
  [0,1], [0,3], [0,4], [1,2], [1,5], [2,3],
  [2,6], [3,7], [4,5], [4,7], [5,6], [6,7],
];
const binaryHash = createHash('sha256').update(readFileSync(executable)).digest('hex');
for (const cubeCount of [1,64,1024]) {
  const report = JSON.parse(execFileSync(executable,[String(cubeCount)],{encoding:'utf8'}));
  const expected = Array.from({length:cubeCount},(_,cube)=>
    oneCubeEdges.map(([a,b])=>[a+cube*8,b+cube*8])).flat();
  assert.equal(report.schema,'photonmesh-crease-capability-probe-1');
  assert.equal(report.library,'meshlib');
  assert.equal(report.revision,'9009f67556f9d24ef9747a9292d1a0383b54bd03');
  assert.equal(report.cube_count,cubeCount);
  assert.equal(report.source_vertices,cubeCount*8);
  assert.equal(report.source_faces,cubeCount*12);
  assert.equal(report.skipped_faces,0);
  assert.ok(Math.abs(report.threshold_radians-Math.PI/6)<1e-6);
  assert.deepEqual(report.edges,expected);
}
console.log(JSON.stringify({status:'capability-only',library:'meshlib',
  cube_counts:[1,64,1024],crease_edges:[12,768,12288],
  executable_sha256:binaryHash}));

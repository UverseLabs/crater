#!/usr/bin/env node
// Serialized development screen. The matrix requires separate schema-1
// identity, raw-output certificates and clean-runtime publication gates.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {validateCreaseCapture} from './crease-output-oracle.mjs';

const [samplesText,directoryText,cpuText,meshlibText,mode,cubesText='1,64'] = process.argv.slice(2);
if (!samplesText || !directoryText || !cpuText || !meshlibText || !['full','compact'].includes(mode) || ![7,8].includes(process.argv.length))
  throw Error('usage: compare-crease-extraction.mjs SAMPLES NEW_DIR CPU_EXE MESHLIB_EXE full|compact [1,64,1024]');
const cubeCounts=cubesText.split(',').map(Number);
if (cubeCounts.length===0 || cubeCounts.some(value=>![1,64,1024].includes(value)) || new Set(cubeCounts).size!==cubeCounts.length)
  throw Error('cube list must contain distinct values drawn from 1,64,1024');
const samples = Number(samplesText);
if (!Number.isInteger(samples) || samples < 1 || samples > 10_000)
  throw Error('samples must be 1..10000');
const directory = resolve(directoryText);
const binaries = {photonmesh:resolve(cpuText),meshlib:resolve(meshlibText)};
const hash = bytes=>createHash('sha256').update(bytes).digest('hex');
const binary_sha256 = Object.fromEntries(Object.entries(binaries).map(([role,file])=>
  [role,hash(readFileSync(file))]));
mkdirSync(directory);
const rank = (values,fraction)=>[...values].sort((a,b)=>a-b)[Math.ceil(values.length*fraction)-1];
const orders = [['photonmesh','meshlib'],['meshlib','photonmesh']];
const rows=[];
for (const cubes of cubeCounts) {
  for (let round=0;round<2;round++) {
    const reports={},captures={};
    for(const role of orders[round]) {
      const args=role==='photonmesh'?[String(cubes),String(samples),mode]:[String(cubes),String(samples)];
      const bytes=execFileSync(binaries[role],args,
        {encoding:'utf8',maxBuffer:16*1024*1024});
      const report=JSON.parse(bytes);
      assert.equal(report.schema,'photonmesh-crease-screen-2');
      assert.equal(report.evidence_status,'development-not-certified');
      assert.equal(report.library,role);
      if(role==='photonmesh') assert.equal(report.mode,mode);
      assert.equal(report.cubes,cubes);
      assert.equal(report.source_vertices,cubes*8);
      assert.equal(report.source_faces,cubes*12);
      assert.equal(report.crease_edges,cubes*12);
      assert.equal(report.samples,samples);
      assert.equal(report.warmup,20);
      assert.equal(report.outputs_checked,samples+21);
      assert.equal(report.warm_ms.length,samples);
      assert.ok(Number.isFinite(report.one_shot_ms) && report.one_shot_ms>0);
      assert.ok(report.warm_ms.every(value=>Number.isFinite(value) && value>0));
      if(role==='meshlib') assert.equal(report.library_revision,
        '9009f67556f9d24ef9747a9292d1a0383b54bd03');
      captures[role]=validateCreaseCapture(report,cubes);
      writeFileSync(`${directory}/cubes-${cubes}-r${round}-${role}.json`,bytes,{flag:'wx'});
      reports[role]=report;
      process.stderr.write(`cubes=${cubes} round=${round} ${role}: ${samples+21} outputs checked\n`);
    }
    const cpu=reports.photonmesh, meshlib=reports.meshlib;
    assert.deepEqual(captures.photonmesh,captures.meshlib,'input/output capture identity differs');
    const row={cubes,round,
      capture:captures.photonmesh,
      cpu_one_shot_ms:cpu.one_shot_ms,meshlib_one_shot_ms:meshlib.one_shot_ms,
      cpu_median_ms:rank(cpu.warm_ms,.5),meshlib_median_ms:rank(meshlib.warm_ms,.5),
      median_x:rank(meshlib.warm_ms,.5)/rank(cpu.warm_ms,.5),
      p95_x:rank(meshlib.warm_ms,.95)/rank(cpu.warm_ms,.95),
      p99_x:rank(meshlib.warm_ms,.99)/rank(cpu.warm_ms,.99)};
    rows.push(row);
    console.log(`cubes=${cubes} round=${round}: median ${row.median_x.toFixed(3)}x, `+
      `p95 ${row.p95_x.toFixed(3)}x, p99 ${row.p99_x.toFixed(3)}x`);
  }
}
for (const [role,file] of Object.entries(binaries))
  assert.equal(hash(readFileSync(file)),binary_sha256[role],`${role} binary changed during campaign`);
writeFileSync(`${directory}/development-summary.json`,JSON.stringify({
  schema:'photonmesh-crease-development-1',evidence_status:'development-not-certified',
  samples,warmup:20,mode,cubeCounts,orders,binary_sha256,rows},null,2)+'\n',{flag:'wx'});

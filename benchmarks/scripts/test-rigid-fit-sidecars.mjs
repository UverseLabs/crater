// Independent JS encodings verify the Rust sidecar/validator boundary.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';
const binary=process.env.PHOTONMESH_RIGID_FIT_VALIDATOR;
const identity=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
const source=[[3,-0,0],[-3,0,0],[0,2,0],[0,-2,0],[0,0,1],[0,0,-1]];
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
function fixture(){
 const bytes=Buffer.alloc(140+source.length*24);bytes.write('RFP1');bytes.writeBigUInt64LE(BigInt(source.length),4);
 identity.forEach((v,i)=>bytes.writeDoubleLE(v,12+i*8));
 source.forEach((p,i)=>[...p,...p].forEach((v,k)=>bytes.writeFloatLE(v,140+i*24+k*4)));
 return bytes;
}
function transform(){const bytes=Buffer.alloc(80);bytes.write('BCV1');bytes.writeUInt32LE(14,4);bytes.writeBigUInt64LE(1n,8);identity.forEach((v,i)=>bytes.writeFloatLE(v,16+i*4));return bytes;}
test('paired bytes and typed transform validate and bind exact hashes',{skip:!binary},()=>{
 const directory=fs.mkdtempSync(path.join(os.tmpdir(),'photonmesh-rigid-sidecars-'));
 try {
  const input=path.join(directory,'input.rfp'),output=path.join(directory,'output.bcv');
  const a=fixture(),b=transform();fs.writeFileSync(input,a);fs.writeFileSync(output,b);
  const run=(ih=sha(a),oh=sha(b))=>spawnSync(binary,['--sidecars',input,output,ih,oh],{encoding:'utf8',windowsHide:true,timeout:30000});
  const success=run();assert.equal(success.status,0,success.stderr);
  const report=JSON.parse(success.stdout);assert.equal(report.schema,'photonmesh-rigid-fit-bound-validation-1');
  assert.equal(report.input_sha256,sha(a));assert.equal(report.output_sha256,sha(b));assert.equal(report.comparison.pairs_checked,6);
  const rejected=result=>{assert.equal(result.error,undefined);assert.notEqual(result.status,0);assert.equal(result.stdout,'');};
  rejected(run('0'.repeat(64)));rejected(run(sha(a),'0'.repeat(64)));rejected(run('A'.repeat(64)));
  // Signed-zero mutation changes identity even though geometry is identical.
  const zero=Buffer.from(a);zero.writeFloatLE(0,144);fs.writeFileSync(input,zero);rejected(run());
  assert.equal(run(sha(zero)).status,0);
  fs.writeFileSync(input,a);
  const changed=Buffer.from(b);changed.writeFloatLE(.1,28);fs.writeFileSync(output,changed);rejected(run());rejected(run(sha(a),sha(changed)));
  for(const kind of [4,13,0]){const wrong=Buffer.from(b);wrong.writeUInt32LE(kind,4);fs.writeFileSync(output,wrong);rejected(run(sha(a),sha(wrong)));}
  fs.writeFileSync(output,b);
  for(const bytes of [a.subarray(0,a.length-1),Buffer.concat([a,Buffer.from([0])])]){fs.writeFileSync(input,bytes);rejected(run(sha(bytes)));}
  const count=Buffer.from(a);count.writeBigUInt64LE(0xffffffffffffffffn,4);fs.writeFileSync(input,count);rejected(run(sha(count)));
  const expected=Buffer.from(a);expected.writeDoubleLE(1,36);fs.writeFileSync(input,expected);rejected(run(sha(expected)));
 } finally {
  assert.equal(path.dirname(path.resolve(directory)),path.resolve(os.tmpdir()));
  assert.ok(path.basename(directory).startsWith('photonmesh-rigid-sidecars-'));
  fs.rmSync(directory,{recursive:true,force:true});
 }
});

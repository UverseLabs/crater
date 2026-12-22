// Real producer/validator boundary tests; timing values here are not benchmark evidence.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';

const validator=process.env.PHOTONMESH_RIGID_FIT_VALIDATOR;
const producers=[['photonmesh',process.env.PHOTONMESH_RIGID_FIT_SCREEN],['trueform',process.env.TRUEFORM_RIGID_FIT_SCREEN]];
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const identity=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
const transforms=[identity,[0,-1,0,.25,1,0,0,-.5,0,0,1,1,0,0,0,1]];
function fixture(matrix,count=6) {
  const axes=[[3,-0,0],[-3,0,0],[0,2,0],[0,-2,0],[0,0,1],[0,0,-1]];
  const bytes=Buffer.alloc(140+count*24);
  bytes.write('RFP1');bytes.writeBigUInt64LE(BigInt(count),4);
  matrix.forEach((v,i)=>bytes.writeDoubleLE(v,12+8*i));
  for(let i=0;i<count;i++) {
    const source=axes[i%6].map(v=>v*(1+(Math.floor(i/6)%7)/8));
    const target=[0,1,2].map(r=>source.reduce((sum,v,k)=>sum+v*matrix[r*4+k],matrix[r*4+3]));
    [...source,...target].forEach((v,k)=>bytes.writeFloatLE(v,140+i*24+k*4));
  }
  return bytes;
}
const invoke=(binary,args)=>spawnSync(binary,args,{encoding:'utf8',windowsHide:true,timeout:60000});
function rejected(result) {
  assert.equal(result.error,undefined);
  assert.notEqual(result.status,0);
  assert.equal(result.stdout,'');
}

for(const [library,binary] of producers) {
  test(`${library}: fresh fits, exact hashes, independent geometry, and safe rejection`,{skip:!binary||!validator},()=>{
    const dir=fs.mkdtempSync(path.join(os.tmpdir(),'photonmesh-rigid-screen-'));
    try {
      const input=path.join(dir,'input.rfp'),output=path.join(dir,'output.bcv');
      let run=0;
      for(const count of [6,65,4096]) for(const matrix of transforms) {
        const bytes=fixture(matrix,count),sidecar=path.join(dir,`result-${run++}.bcv`);
        fs.writeFileSync(input,bytes);
        const samples=count===6&&matrix===identity?10000:3;
        const result=invoke(binary,[input,String(samples),sidecar]);
        assert.equal(result.status,0,result.stderr);
        const report=JSON.parse(result.stdout),actual=fs.readFileSync(sidecar);
        assert.equal(report.schema,'photonmesh-rigid-fit-screen-1');
        assert.equal(report.library,library);assert.equal(report.count,count);
        assert.equal(report.samples,samples);assert.equal(report.warmup,20);assert.equal(report.threads,16);
        assert.equal(report.outputs_checked,samples+21);
        assert.equal(report.validation,'all-call-bitwise-stability-v1');
        assert.equal(report.input_sha256,sha(bytes));
        assert.equal(report.output_sidecar_sha256,sha(actual));
        assert.equal(report.output_exact_sha256,sha(actual.subarray(8)));
        assert.equal(report.output_kind,'ordered-rigid-transform');
        assert.equal(actual.length,80);assert.equal(actual.toString('ascii',0,4),'BCV1');
        assert.equal(actual.readUInt32LE(4),14);assert.equal(actual.readBigUInt64LE(8),1n);
        assert.equal(report.matrix.length,16);
        report.matrix.forEach((v,i)=>assert.equal(Math.fround(v),actual.readFloatLE(16+4*i)));
        assert.equal(report.warm_ms.length,samples);
        for(const v of [report.preparation_ms,report.one_shot_ms,...report.warm_ms]) assert.ok(Number.isFinite(v)&&v>=0);
        const checked=invoke(validator,['--sidecars',input,sidecar,sha(bytes),sha(actual)]);
        assert.equal(checked.status,0,checked.stderr);
        assert.equal(JSON.parse(checked.stdout).comparison.pairs_checked,count);
        rejected(invoke(binary,[input,'1',sidecar]));
        assert.deepEqual(fs.readFileSync(sidecar),actual);
      }
      const valid=fixture(identity);fs.writeFileSync(input,valid);
      // Expected-transform metadata must never act as the solver's answer.
      const forged=Buffer.from(valid);forged.writeDoubleLE(10,36);
      fs.writeFileSync(input,forged);
      const forgedOutput=path.join(dir,'forged-metadata.bcv');
      const forgedResult=invoke(binary,[input,'1',forgedOutput]);
      assert.equal(forgedResult.status,0,forgedResult.stderr);
      const forgedReport=JSON.parse(forgedResult.stdout);
      assert.ok(Math.abs(forgedReport.matrix[3])<1e-5);
      rejected(invoke(validator,['--sidecars',input,forgedOutput,sha(forged),sha(fs.readFileSync(forgedOutput))]));
      fs.writeFileSync(input,valid);
      rejected(invoke(binary,[input,'1',input]));assert.deepEqual(fs.readFileSync(input),valid);
      for(const samples of ['0','10001','-1','1.5','+1','1x','']) {
        rejected(invoke(binary,[input,samples,output]));assert.ok(!fs.existsSync(output));
      }
      rejected(invoke(binary,[input,'1']));
      const badMagic=Buffer.from(valid);badMagic.write('NOPE');
      const badCount=Buffer.from(valid);badCount.writeBigUInt64LE(0xffffffffffffffffn,4);
      const badFloat=Buffer.from(valid);badFloat.writeFloatLE(NaN,140);
      const badExpected=Buffer.from(valid);badExpected.writeDoubleLE(Infinity,12);
      for(const bytes of [valid.subarray(0,139),valid.subarray(0,valid.length-1),Buffer.concat([valid,Buffer.from([0])]),badMagic,badCount,badFloat,badExpected]) {
        fs.writeFileSync(input,bytes);rejected(invoke(binary,[input,'1',output]));assert.ok(!fs.existsSync(output));
      }
    } finally {
      assert.equal(path.dirname(path.resolve(dir)),path.resolve(os.tmpdir()));
      assert.ok(path.basename(dir).startsWith('photonmesh-rigid-screen-'));
      fs.rmSync(dir,{recursive:true,force:true});
    }
  });
}

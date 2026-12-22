import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync,writeFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';

export const sha256=bytes=>createHash('sha256').update(bytes).digest('hex');
export const workloadBytes=readFileSync(new URL('../rigid-fit-workloads-v1.json',import.meta.url));
export const workloads=JSON.parse(workloadBytes);
const expected=[.36,-.48,.8,.25,.8,.6,0,-.5,-.48,.64,.6,.75,0,0,0,1];
const sizes={'pairs-1k':1024,'pairs-16k':16384,'pairs-128k':131072,'pairs-1m':1048576};
assert.equal(workloads.schema,'photonmesh-rigid-fit-workloads-1');
assert.equal(workloads.fixture_generator,'photonmesh-rigid-hashed-volume-v1');
assert.deepEqual(workloads.expected_transform,expected);
assert.deepEqual(workloads.fixtures,sizes);

function coordinate(index,salt) {
  let x=(index^salt)>>>0;
  x^=x>>>16;x=Math.imul(x,0x7feb352d);
  x^=x>>>15;x=Math.imul(x,0x846ca68b);
  x^=x>>>16;
  return ((x&65535)-32768)*2**-15;
}

export function generateRigidFixture(fixture) {
  assert.ok(Object.hasOwn(sizes,fixture),'undeclared rigid-fit fixture');
  const count=sizes[fixture],bytes=Buffer.alloc(140+count*24);
  bytes.write('RFP1');bytes.writeBigUInt64LE(BigInt(count),4);
  expected.forEach((v,i)=>bytes.writeDoubleLE(v,12+8*i));
  for(let i=0;i<count;i++) {
    const source=[0x243f6a88,0x85a308d3,0x13198a2e].map(s=>coordinate(i,s));
    for(let axis=0;axis<3;axis++) {
      bytes.writeFloatLE(source[axis],140+i*24+axis*4);
      const r=axis*4;
      const target=((expected[r]*source[0]+expected[r+1]*source[1])+expected[r+2]*source[2])+expected[r+3];
      bytes.writeFloatLE(Math.fround(target),152+i*24+axis*4);
    }
  }
  assert.equal(sha256(bytes),workloads.fixture_sha256[fixture],'fixture generator differs from frozen bytes');
  return bytes;
}

// Used outside benchmark timers: bind reports to the exact declared fixture,
// not an arbitrary easy input carrying the same count or filename.
export function auditRigidFixture(bytes,fixture) {
  const expectedBytes=generateRigidFixture(fixture);
  assert.ok(bytes.equals(expectedBytes),'input is not the declared paired fixture');
  return {fixture,count:sizes[fixture],input_sha256:sha256(bytes),
    workload_sha256:sha256(workloadBytes.toString('utf8').replace(/\r\n/g,'\n'))};
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href) {
  try {
    assert.equal(process.argv.length,4,'usage: rigid-fit-workloads.mjs FIXTURE NEW_OUTPUT.rfp');
    const fixture=process.argv[2],bytes=generateRigidFixture(fixture);
    writeFileSync(process.argv[3],bytes,{flag:'wx'});
    console.log(JSON.stringify(auditRigidFixture(bytes,fixture)));
  } catch(error) {console.error(error.message);process.exitCode=1;}
}

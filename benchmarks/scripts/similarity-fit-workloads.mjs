import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync,writeFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';

export const sha256=bytes=>createHash('sha256').update(bytes).digest('hex');
export const workloadBytes=readFileSync(new URL('../similarity-fit-workloads-v1.json',import.meta.url));
export const workloads=JSON.parse(workloadBytes);
const expected=[.63,-.84,1.4,.25,1.4,1.05,0,-.5,-.84,1.12,1.05,.75,0,0,0,1];
const sizes={'pairs-1k':1024,'pairs-16k':16384,'pairs-128k':131072,'pairs-1m':1048576};
assert.equal(workloads.schema,'photonmesh-similarity-fit-workloads-1');
assert.equal(workloads.fixture_generator,'photonmesh-similarity-hashed-volume-v1');
assert.deepEqual(workloads.expected_transform,expected);
assert.deepEqual(workloads.fixtures,sizes);

function coordinate(index,salt) {
  let value=(index^salt)>>>0;
  value^=value>>>16;value=Math.imul(value,0x7feb352d);
  value^=value>>>15;value=Math.imul(value,0x846ca68b);
  value^=value>>>16;
  return ((value&65535)-32768)*2**-15;
}

export function generateSimilarityFixture(fixture) {
  assert.ok(Object.hasOwn(sizes,fixture),'undeclared similarity-fit fixture');
  const count=sizes[fixture],bytes=Buffer.alloc(140+count*24);
  bytes.write('SFP1');bytes.writeBigUInt64LE(BigInt(count),4);
  expected.forEach((value,index)=>bytes.writeDoubleLE(value,12+8*index));
  for(let index=0;index<count;index++) {
    const source=[0x243f6a88,0x85a308d3,0x13198a2e].map(salt=>coordinate(index,salt));
    for(let axis=0;axis<3;axis++) {
      bytes.writeFloatLE(source[axis],140+index*24+axis*4);
      const row=axis*4;
      const target=((expected[row]*source[0]+expected[row+1]*source[1])+expected[row+2]*source[2])+expected[row+3];
      bytes.writeFloatLE(Math.fround(target),152+index*24+axis*4);
    }
  }
  assert.equal(sha256(bytes),workloads.fixture_sha256[fixture],'fixture generator differs from frozen bytes');
  return bytes;
}

export function auditSimilarityFixture(bytes,fixture) {
  const expectedBytes=generateSimilarityFixture(fixture);
  assert.ok(bytes.equals(expectedBytes),'input is not the declared paired fixture');
  return {fixture,count:sizes[fixture],input_sha256:sha256(bytes),
    workload_sha256:sha256(workloadBytes.toString('utf8').replace(/\r\n/g,'\n'))};
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href) {
  try {
    assert.equal(process.argv.length,4,'usage: similarity-fit-workloads.mjs FIXTURE NEW_OUTPUT.sfp');
    const fixture=process.argv[2],bytes=generateSimilarityFixture(fixture);
    writeFileSync(process.argv[3],bytes,{flag:'wx'});
    console.log(JSON.stringify(auditSimilarityFixture(bytes,fixture)));
  } catch(error) {console.error(error.message);process.exitCode=1;}
}

// Generate the whole frozen admission set, never a selected passing subset.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {existsSync,mkdirSync,readFileSync,realpathSync,writeFileSync} from 'node:fs';
import {basename,dirname,isAbsolute,join,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {SEGMENTATION_AXIS_CONTRACT,axisCubeFixture,analyzeAxisSegmentation,encodeAxisFixture} from './segmentation-axis-oracle.mjs';
assert.equal(process.argv.length,3,'usage: node generate-segmentation-axis-fixtures.mjs NEW_ABSOLUTE_DIRECTORY');
assert.ok(isAbsolute(process.argv[2]),'absolute output directory required');
const requested=resolve(process.argv[2]),output=join(realpathSync(dirname(requested)),basename(requested));
assert.equal(requested,output,'physically resolved output parent required');
assert.equal(existsSync(output),false,'refusing to overwrite existing fixture directory');
const hash=bytes=>createHash('sha256').update(bytes).digest('hex');
const sources=['generate-segmentation-axis-fixtures.mjs','segmentation-axis-oracle.mjs'].map(name=>({
  file:`benchmarks/scripts/${name}`,sha256:hash(readFileSync(fileURLToPath(new URL(name,import.meta.url))))}));
const fixtures=[];
// Construct and independently validate all cases before creating output.
for(const [n,copies,permuted] of [[1,1,false],[4,1,false],[8,1,false],[4,2,true]]) {
  const mesh=axisCubeFixture(n,copies,permuted),bytes=encodeAxisFixture(mesh);
  fixtures.push({id:`cube-grid-${n}-copies-${copies}${permuted?'-permuted':''}`,bytes,oracle:analyzeAxisSegmentation(mesh)});
}
mkdirSync(output);
const entries=fixtures.map(({id,bytes,oracle})=>{
  const file=`${id}.sgp`;writeFileSync(join(output,file),bytes,{flag:'wx'});
  return {id,file,bytes:bytes.length,sha256:hash(bytes),expected:oracle};
});
const manifest={schema:'photonmesh-segmentation-axis-fixture-manifest-development-1',contract:SEGMENTATION_AXIS_CONTRACT,
  source_files:sources,fixtures:entries,native_admission_completed:false,timing_authorized:false,
  benchmark_rows_publishable:false,matrix_registration_performed:false};
const bytes=Buffer.from(`${JSON.stringify(manifest,null,2)}\n`);
writeFileSync(join(output,'fixture-manifest.json'),bytes,{flag:'wx'});
console.log(JSON.stringify({output,fixtures:entries.length,manifest_sha256:hash(bytes),timing_authorized:false}));

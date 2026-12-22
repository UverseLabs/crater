// Serialized development evidence, not the certified feature-matrix protocol.
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { spawnSync, execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { resolve, join } from 'node:path';

const [inputArgument, outputArgument, sampleArgument = '101'] = process.argv.slice(2);
assert.ok(inputArgument && outputArgument, 'usage: node run-smoothing-screen.mjs INPUT.obj NEW_OUTPUT_DIR [SAMPLES]');
const samples = Number(sampleArgument);
assert.ok(Number.isInteger(samples) && samples >= 1 && samples <= 10000);
const input = resolve(inputArgument), directory = resolve(outputArgument);
const binaries = Object.fromEntries(['photonmesh','trueform','meshlib'].map(library => {
  const path = process.env[`${library.toUpperCase()}_SMOOTHING_SCREEN`];
  assert.ok(path, `Set ${library.toUpperCase()}_SMOOTHING_SCREEN`);
  return [library, resolve(path)];
}));
const hash = value => createHash('sha256').update(value).digest('hex');
const bytes = readFileSync(input), vertices = [], faces = [];
for (const line of bytes.toString('utf8').split(/\r?\n/)) {
  const fields = line.split('#')[0].trim().split(/\s+/);
  if (!fields[0]) continue;
  assert.equal(fields.length, 4);
  if (fields[0] === 'v') vertices.push(fields.slice(1).map(value => Math.fround(Number(value))));
  else { assert.equal(fields[0], 'f'); faces.push(fields.slice(1).map(value => Number(value)-1)); }
}
const adjacency = vertices.map(() => new Set());
for (const face of faces) for (const a of face) for (const b of face) {
  assert.ok(Number.isInteger(a) && a >= 0 && a < vertices.length);
  if (a !== b) adjacency[a].add(b);
}
const neighbors = adjacency.map(set => [...set].sort((a,b)=>a-b));
const exactInput = Buffer.alloc(16 + vertices.length * 12 + faces.length * 12);
exactInput.writeBigUInt64LE(BigInt(vertices.length),0);
exactInput.writeBigUInt64LE(BigInt(faces.length),8);
vertices.forEach((point,v)=>point.forEach((value,a)=>exactInput.writeFloatLE(value,16+12*v+4*a)));
faces.forEach((face,f)=>face.forEach((value,a)=>exactInput.writeUInt32LE(value,16+12*vertices.length+12*f+4*a)));
const inputExactHash = hash(exactInput);
const expected = new Map();
for (const passes of [1,3,10,50]) {
  let positions = vertices.map(v => [...v]);
  for (let pass=0; pass<passes; ++pass) positions = positions.map((point, id) =>
    neighbors[id].length ? point.map((value,axis) => value + 0.5 * (neighbors[id].reduce((sum,n)=>sum+positions[n][axis],0)/neighbors[id].length-value)) : [...point]);
  expected.set(passes, positions);
}
mkdirSync(directory); // Refuse to overwrite an earlier campaign.
const metadata = { schema:'photonmesh-smoothing-development-campaign-2', input, input_sha256:hash(bytes),
  source_revision:execFileSync('git',['rev-parse','HEAD'],{encoding:'utf8'}).trim(),
  source_status:execFileSync('git',['status','--short','--untracked-files=no'],{encoding:'utf8'}),
  samples, warmup:20, threads:16, exact_result_cache:false, moving_operations:false,
  binaries:Object.fromEntries(Object.entries(binaries).map(([library,path])=>[library,{path,sha256:hash(readFileSync(path))}])),
  commands:[], results:[], started:new Date().toISOString() };
const save = () => writeFileSync(join(directory,'audit.json'), JSON.stringify(metadata,null,2));
save();
const quantile = (v,p) => [...v].sort((a,b)=>a-b)[Math.ceil(v.length*p)-1];
const tolerance = 1e-5 * vertices.reduce((maximum, point) => Math.max(maximum, ...point.map(Math.abs)), 1);
for (const round of [0,1]) for (const passes of round ? [50,10,3,1] : [1,3,10,50]) {
  for (const library of round ? ['meshlib','trueform','photonmesh'] : ['photonmesh','trueform','meshlib']) {
    const name=`r${round}-${library}-${passes}`;
    const sidecar=join(directory,`${name}.bcv`);
    const args=[input,String(passes),String(samples),...(library==='photonmesh'?['16']:[]),sidecar];
    metadata.commands.push({round,library,args}); save();
    const result=spawnSync(binaries[library],args,{encoding:'utf8',maxBuffer:256*1024*1024});
    writeFileSync(join(directory,`${name}.stdout.json`),result.stdout??'');
    writeFileSync(join(directory,`${name}.stderr.txt`),result.stderr??'');
    assert.equal(result.status,0,result.stderr);
    const report=JSON.parse(result.stdout);
    assert.equal(report.schema,'photonmesh-smoothing-screen-2');
    assert.equal(report.validation,'all-call-bitwise-stability-v1');
    assert.equal(report.outputs_checked,1+20+samples);
    const outputBytes=readFileSync(sidecar);
    assert.equal(outputBytes.subarray(0,4).toString(),'BCV1');
    assert.equal(outputBytes.readUInt32LE(4),13);
    assert.equal(outputBytes.readBigUInt64LE(8),BigInt(vertices.length));
    assert.equal(outputBytes.length,16+12*vertices.length);
    assert.equal(report.output_kind,'ordered-positions');
    assert.equal(report.input_exact_sha256,inputExactHash);
    assert.equal(report.output_sidecar_sha256,hash(outputBytes));
    assert.equal(report.output_exact_sha256,hash(outputBytes.subarray(8)));
    assert.equal(report.library,library);
    if (library === 'photonmesh') {
      assert.match(report.boolcompute_source_state, /^[0-9a-f]{40}-(clean|dirty)$/);
    } else {
      for (const field of ['configured_library_revision','configured_adapter_revision','configuration','flags']) {
        assert.equal(typeof report.build_identity?.[field], 'string', `missing native build identity: ${field}`);
        assert.ok(report.build_identity[field].length > 0);
      }
    }
    assert.equal(report.passes,passes); assert.equal(report.samples,samples); assert.equal(report.warmup,20);
    assert.equal(report.vertices,vertices.length); assert.equal(report.triangles,faces.length);
    assert.equal(report.positions.length,vertices.length); assert.equal(report.warm_ms.length,samples);
    assert.ok([report.preparation_ms,report.one_shot_ms,...report.warm_ms].every(x=>Number.isFinite(x)&&x>=0));
    let error=0;
    for (let v=0;v<vertices.length;++v) {
      assert.equal(report.positions[v].length,3);
      for (let axis=0;axis<3;++axis) { const value=report.positions[v][axis]; assert.ok(Number.isFinite(value)); assert.ok(Object.is(outputBytes.readFloatLE(16+12*v+4*axis),Math.fround(value))); error=Math.max(error,Math.abs(value-expected.get(passes)[v][axis])); }
    }
    assert.ok(error<=tolerance,`${name}: independent f64 reference error ${error} exceeds ${tolerance}`);
    const median=quantile(report.warm_ms,.5);
    const row={round,passes,library,sidecar,input_exact_sha256:inputExactHash,output_exact_sha256:report.output_exact_sha256,output_sidecar_sha256:report.output_sidecar_sha256,outputs_checked:report.outputs_checked,validation:report.validation,one_shot_ms:report.one_shot_ms,median_ms:median,p95_ms:quantile(report.warm_ms,.95),p99_ms:quantile(report.warm_ms,.99),mad_ms:quantile(report.warm_ms.map(x=>Math.abs(x-median)),.5),max_error:error};
    row.build_identity = library === 'photonmesh'
      ? { boolcompute_source_state: report.boolcompute_source_state }
      : report.build_identity;
    metadata.results.push(row); save(); console.log(JSON.stringify(row));
  }
}
metadata.completed=new Date().toISOString(); save();

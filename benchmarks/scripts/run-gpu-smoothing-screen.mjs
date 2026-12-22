// Serialized development screen only, never automatic matrix promotion.
import fs from 'node:fs';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
const [binary, hugeInput, giantInput, output] = process.argv.slice(2);
assert.ok(binary && hugeInput && giantInput && output && process.argv.length === 6,
  'usage: run-gpu-smoothing-screen.mjs BINARY HUGE.obj GIANT.obj NEW_OUTPUT_DIR');
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const inputs = { huge: hugeInput, giant: giantInput };
const audit = { schema: 'photonmesh-gpu-smoothing-development-1',
  binary, binary_sha256: sha(fs.readFileSync(binary)),
  inputs: Object.fromEntries(Object.entries(inputs).map(([scale,path]) => [scale,{path,sha256:sha(fs.readFileSync(path))}])),
  samples: 11, warmup: 20, started_at: new Date().toISOString(), rows: [] };
fs.mkdirSync(output);
const save = () => fs.writeFileSync(`${output}/audit.json`, JSON.stringify(audit,null,2));
save();
const hashes = new Map();
for (const round of [0,1]) for (const scale of round ? ['giant','huge'] : ['huge','giant']) {
  for (const passes of round ? [50,1] : [1,50]) for (const lane of round ? ['gpu-readback','gpu-resident','cpu-upload','cpu'] : ['cpu','cpu-upload','gpu-resident','gpu-readback']) {
    const name = `r${round}-${scale}-p${passes}-${lane}`;
    console.log(`Starting ${name}`);
    assert.equal(sha(fs.readFileSync(binary)), audit.binary_sha256);
    const sidecar = `${output}/${name}.bcv`;
    const result = spawnSync(binary,[inputs[scale],String(passes),'11',lane,sidecar],{encoding:'utf8',windowsHide:true,maxBuffer:16*1024*1024});
    fs.writeFileSync(`${output}/${name}.json`,result.stdout??'');fs.writeFileSync(`${output}/${name}.stderr`,result.stderr??'');
    assert.equal(result.status,0,result.stderr);
    const report = JSON.parse(result.stdout);
    assert.equal(report.schema,'photonmesh-gpu-smoothing-screen-1');
    assert.equal(report.lane,lane);assert.equal(report.passes,passes);assert.equal(report.samples,11);
    assert.equal(report.threads,16);assert.equal(report.warmup,20);assert.equal(report.outputs_checked,32);
    assert.equal(report.violating_coordinates,0);
    const bytes = fs.readFileSync(sidecar);
    assert.equal(bytes.subarray(0,4).toString(),'BCV1');
    assert.equal(bytes.readUInt32LE(4),13);
    assert.equal(bytes.readBigUInt64LE(8),BigInt(report.vertices));
    assert.equal(bytes.length,16+12*report.vertices);
    assert.equal(report.output_kind,'ordered-positions');
    assert.equal(sha(bytes),report.output_sidecar_sha256);
    assert.equal(sha(bytes.subarray(8)),report.output_exact_sha256);
    assert.ok(report.maximum_coordinate_error <= report.allowed_coordinate_error);
    assert.equal(report.warm_ms.length,11);
    assert.ok([report.one_shot_ms,...report.warm_ms].every(x=>Number.isFinite(x)&&x>0));
    const key = `${scale}/${passes}/${lane.startsWith('cpu')?'cpu':'gpu'}`;
    if(hashes.has(key)) assert.equal(report.output_exact_sha256,hashes.get(key)); else hashes.set(key,report.output_exact_sha256);
    const sorted = [...report.warm_ms].sort((a,b)=>a-b);
    const row={round,scale,passes,lane,one_shot_ms:report.one_shot_ms,preparation_ms:report.preparation_ms,
      median_ms:sorted[5],p95_ms:sorted[10],p99_ms:sorted[10],output_exact_sha256:report.output_exact_sha256,
      source:report.boolcompute_source_state,maximum_error:report.maximum_coordinate_error,
      sidecar,output_sidecar_sha256:report.output_sidecar_sha256};
    audit.rows.push(row);save();console.log(JSON.stringify(row));
  }
}
audit.completed_at=new Date().toISOString();save();

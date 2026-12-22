import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {creaseResultFragment} from './crease-result-fragment.mjs';
import {expectedFixture} from './crease-output-oracle.mjs';

const manifest=JSON.parse(readFileSync('benchmarks/feature-workload-manifest-crease-longrun-v2.json','utf8'));
manifest.timing_protocol.warm_samples=11;
const manifestBytes=Buffer.from(JSON.stringify(manifest));
const commit='b'.repeat(40),meshlibRevision='9009f67556f9d24ef9747a9292d1a0383b54bd03';
const engines=[
  {id:'cpu',library:'BoolCompute',version:'0.1.0',commit,adapter_commit:commit,
    device:'cpu',build_flags:['cargo --release'],threads:16},
  {id:'meshlib',library:'MeshLib',version:'pinned',commit:meshlibRevision,adapter_commit:commit,
    device:'cpu',build_flags:['/O2'],threads:16},
];
const metadata={run_group_id:'crease-unit-test',boolcompute_commit:commit,dirty_worktree:false,engines};
const fixture=expectedFixture(1);
const base={schema:'photonmesh-crease-screen-2',evidence_status:'development-not-certified',
  cubes:1,source_vertices:8,source_faces:12,crease_edges:12,samples:11,warmup:20,
  outputs_checked:32,one_shot_ms:1,warm_ms:Array(11).fill(0.5),
  captured_input_vertices:fixture.vertices,captured_input_triangles:fixture.triangles,
  captured_output_edges:fixture.creases};
const cases=[
  [{...base,library:'photonmesh',mode:'compact',source_state:`${commit}-clean`},engines[0]],
  [{...base,library:'meshlib',library_revision:meshlibRevision,adapter_revision:commit,
    build_configuration:'Release',build_flags:'/O2'},engines[1]],
];
const make=(report,engine)=>creaseResultFragment({
  reportBytes:Buffer.from(JSON.stringify(report)),reportEvidence:'benchmarks/results/unit/crease.json',
  manifestBytes,metadata,engine,binarySha256:'a'.repeat(64),round:0,
});
const fragments=cases.map(([report,engine])=>make(report,engine));
assert.equal(fragments[0].matrix_identity.input_exact_hash,fragments[1].matrix_identity.input_exact_hash);
assert.equal(fragments[0].matrix_identity.output_exact_hash,fragments[1].matrix_identity.output_exact_hash);
assert.deepEqual(fragments.map(value=>value.matrix_lane.role),['boolcompute-cpu','meshlib']);
assert.ok(fragments.every(value=>value.matrix_lane.validation.samples_checked===32));
for(const [report,engine] of cases) for(const mutate of [
  value=>{value.captured_output_edges.pop();},
  value=>{value.captured_input_triangles[0]=[0,1,2];},
  value=>{value.warm_ms.pop();},
  value=>{value.outputs_checked=31;},
]) {
  const changed=structuredClone(report);
  mutate(changed);
  assert.throws(()=>make(changed,engine));
}
assert.throws(()=>make({...cases[0][0],source_state:`${commit}-dirty`},engines[0]));
assert.throws(()=>make({...cases[1][0],adapter_revision:'a'.repeat(40)},engines[1]));
console.log('crease result fragments: exact identity and mutation checks passed');

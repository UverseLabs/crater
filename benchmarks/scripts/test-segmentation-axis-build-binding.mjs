// Pure adversarial metadata tests; mocks never stand in for a measured build.
import assert from 'node:assert/strict';
import {test} from 'node:test';
import {createHash} from 'node:crypto';
import {resolve,join} from 'node:path';
import {verifySegmentationAxisBuild} from './segmentation-axis-build-binding.mjs';
const repository=resolve('metadata-test-root'),sourceState='1'.repeat(40)+'-clean',
  hash=s=>createHash('sha256').update(s).digest('hex'),sourceSha={'Cargo.toml':hash('manifest'),'Cargo.lock':hash('lock')},
  runtime={scope:'test-only'},binaries={photonmesh:{path:join(repository,'pm.exe'),sha256:hash('pm')},
    meshlib:{path:join(repository,'ml.exe'),sha256:hash('ml')}};
const record=(phase,args)=>({phase,args,command:phase==='cargo-build'?'cargo':'cmake',cwd:repository,source_commit:sourceState.slice(0,40),exit_code:0,signal:null,error:null,
  stdout_base64:'',stderr_base64:'',stdout_sha256:hash(''),stderr_sha256:hash('')});
const query=text=>({record:{exit_code:0,signal:null,error:null,stdout_base64:Buffer.from(text).toString('base64'),stdout_sha256:hash(text)}});
function baseline() {return {schema:'segmentation-axis-release-build-capture-1',source_state:sourceState,source_sha256:sourceSha,
  observation:{schema:'photonmesh-build-observation-1',runtime,rust:{requested_profile:'release',requested_target:'test-target',
    cargo_configuration_discovery_complete:true,executable:binaries.photonmesh,
    configuration_files:Object.entries(sourceSha).map(([file,sha256])=>({path:join(repository,file),sha256})),
    command_logs:[{record:record('cargo-build',['build','--release','--target','test-target','--bin','photon-segmentation-axis-probe'])}]},
    native:[{role:'meshlib',selected_configuration:'Release',executable:binaries.meshlib,cache:{path:join(repository,'build-dir','CMakeCache.txt')},
      cache_identity:{CRATER_ADAPTER_REVISION:{value:sourceState},MESHLIB_REVISION:{value:'9009f67556f9d24ef9747a9292d1a0383b54bd03'}},
      external_source:{revision_query:query('9009f67556f9d24ef9747a9292d1a0383b54bd03\n'),cleanliness_query:query('')},
      command_logs:[{record:record('native-configure',['-S',join(repository,'benchmarks/adapters/meshlib-nonboolean'),
        '-B',join(repository,'build-dir'),'-DBOOLCOMPUTE_ADAPTER_REVISION='+sourceState])},
        {record:record('native-build',['--build',join(repository,'build-dir'),'--config','Release','--target','meshlib_segmentation_axis_probe'])}]}]}};}
const options={sourceState,sourceSha,binaries,repository,runtime};
test('matched actual-build observation shape is admitted without certifying execution',()=>{
  const result=verifySegmentationAxisBuild(baseline(),options);
  assert.equal(result.benchmark_rows_publishable,false);assert.equal(result.loaded_module_attestation,false);
});
test('build identity, profile, source, runtime and actual command mismatches fail closed',()=>{
  const mutations=[b=>b.source_state='1'.repeat(40)+'-dirty',b=>b.source_sha256={},
    b=>b.observation.runtime={},b=>b.observation.rust.requested_profile='correctness',
    b=>b.observation.rust.cargo_configuration_discovery_complete=false,b=>b.observation.rust.executable.sha256='bad',
    b=>b.observation.rust.configuration_files[0].sha256='bad',b=>b.observation.rust.configuration_files=[],
    b=>b.observation.rust.command_logs[0].record.args=['build','--profile','correctness'],
    b=>b.observation.rust.command_logs[0].record.args[0]='check',
    b=>b.observation.rust.command_logs[0].record.args.push('--manifest-path','unrelated/Cargo.toml'),
    b=>b.observation.rust.command_logs[0].record.command='not-cargo',
    b=>b.observation.rust.command_logs[0].record.source_commit='0'.repeat(40),
    b=>b.observation.rust.command_logs[0].record.stderr_base64='Yg==',
    b=>b.observation.native[0].executable.path=join(repository,'wrong.exe'),
    b=>b.observation.native[0].cache_identity.CRATER_ADAPTER_REVISION.value='bad',
    b=>b.observation.native[0].external_source.cleanliness_query=query(' M native.cpp\n'),
    b=>b.observation.native[0].external_source.revision_query=query('0'.repeat(40)),
    b=>b.observation.native[0].command_logs[0].record.args=[],
    b=>b.observation.native[0].command_logs[0].record.args[1]=join(repository,'unrelated-adapter'),
    b=>b.observation.native[0].command_logs[0].record.args[3]=join(repository,'other-build'),
    b=>b.observation.native[0].command_logs[1].record.args[1]=join(repository,'other-build'),
    b=>b.observation.native[0].command_logs[1].record.args=['--build','dir','--config','Debug'],
    b=>b.observation.native[0].command_logs[1].record.exit_code=1];
  for(const mutate of mutations){const b=structuredClone(baseline());mutate(b);assert.throws(()=>verifySegmentationAxisBuild(b,options));}
});

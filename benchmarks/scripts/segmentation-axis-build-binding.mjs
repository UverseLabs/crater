// Checked build observations are evidence bindings, not execution attestation.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {resolve,dirname,basename} from 'node:path';
const hash=bytes=>createHash('sha256').update(bytes).digest('hex');
export function verifySegmentationAxisBuild(build,{sourceState,sourceSha,binaries,repository,runtime}={}) {
  assert.match(sourceState,/^[0-9a-f]{40}-clean$/);
  assert.equal(build.schema,'segmentation-axis-release-build-capture-1');
  assert.equal(build.source_state,sourceState);assert.deepEqual(build.source_sha256,sourceSha);
  const observed=build.observation;
  assert.equal(observed.schema,'photonmesh-build-observation-1');
  assert.deepEqual(observed.runtime,runtime);
  const rust=observed.rust;
  assert.equal(rust.requested_profile,'release');assert.equal(rust.cargo_configuration_discovery_complete,true);
  assert.equal(rust.executable.sha256,binaries.photonmesh.sha256);
  assert.equal(resolve(rust.executable.path),resolve(binaries.photonmesh.path));
  const native=observed.native;assert.equal(native.length,1);const ml=native[0];
  assert.equal(ml.role,'meshlib');assert.equal(ml.selected_configuration,'Release');
  assert.equal(ml.executable.sha256,binaries.meshlib.sha256);
  assert.equal(resolve(ml.executable.path),resolve(binaries.meshlib.path));
  assert.equal(ml.cache_identity.CRATER_ADAPTER_REVISION.value,sourceState);
  assert.equal(ml.cache_identity.MESHLIB_REVISION.value,'9009f67556f9d24ef9747a9292d1a0383b54bd03');
  const sourceDirectory=ml.cache_identity.MESHLIB_SOURCE_DIR?.value;
  if(sourceDirectory)assert.equal(resolve(ml.external_source.directory),resolve(sourceDirectory));
  for(const query of ['revision_query','cleanliness_query']) {
    const result=ml.external_source[query];assert.equal(result.record.exit_code,0);
    assert.equal(result.record.signal,null);assert.equal(result.record.error,null);
    const raw=Buffer.from(result.record.stdout_base64,'base64');
    assert.equal(hash(raw),result.record.stdout_sha256);
    if(query==='revision_query') assert.equal(raw.toString().trim(),'9009f67556f9d24ef9747a9292d1a0383b54bd03');
    else assert.equal(raw.toString().trim(),'');
  }
  for(const required of ['Cargo.toml','Cargo.lock'])assert.ok(rust.configuration_files.some(file=>
    resolve(file.path)===resolve(repository,required)&&file.sha256===sourceSha[required]),'manifest and lock observations required');
  for(const file of rust.configuration_files) {
    const relative=file.path.replaceAll('\\','/').slice(repository.replaceAll('\\','/').length+1);
    if(relative==='Cargo.toml'||relative==='Cargo.lock')assert.equal(file.sha256,sourceSha[relative]);
  }
  const logs=[...rust.command_logs,...ml.command_logs].map(log=>log.record);
  for(const record of logs) {
    assert.equal(record.source_commit,sourceState.slice(0,40));assert.equal(record.exit_code,0);
    assert.equal(record.signal,null);assert.equal(record.error,null);
    for(const stream of ['stdout','stderr'])assert.equal(hash(Buffer.from(record[stream+'_base64'],'base64')),record[stream+'_sha256']);
  }
  assert.ok(rust.command_logs.some(({record:r})=>r.phase==='cargo-build'&&resolve(r.cwd)===resolve(repository)&&
    /^cargo(?:\.exe)?$/i.test(basename(r.command))&&r.args[0]==='build'&&!r.args.some(arg=>arg.startsWith('--manifest-path'))&&
    r.args.includes('--release')&&!r.args.some(arg=>arg.startsWith('--profile'))&&
    r.args[r.args.indexOf('--target')+1]===rust.requested_target&&r.args.includes('--target')&&
    r.args[r.args.indexOf('--bin')+1]==='photon-segmentation-axis-probe'&&r.args.includes('--bin')),
  'actual Release cargo build with explicit target and producer required');
  assert.ok(ml.command_logs.some(({record:r})=>r.phase==='native-configure'&&
    /^cmake(?:\.exe)?$/i.test(basename(r.command))&&r.args.includes('-S')&&r.args.includes('-B')&&
    resolve(r.args[r.args.indexOf('-S')+1])===resolve(repository,'benchmarks/adapters/meshlib-nonboolean')&&
    resolve(r.args[r.args.indexOf('-B')+1])===dirname(resolve(ml.cache.path))&&
    r.args.includes('-DBOOLCOMPUTE_ADAPTER_REVISION='+sourceState)),'configure must stamp this clean source');
  assert.ok(ml.command_logs.some(({record:r})=>r.phase==='native-build'&&r.args.includes('--config')&&
    /^cmake(?:\.exe)?$/i.test(basename(r.command))&&r.args[0]==='--build'&&resolve(r.args[1])===dirname(resolve(ml.cache.path))&&
    r.args[r.args.indexOf('--config')+1]==='Release'&&r.args.includes('--target')&&
    r.args[r.args.indexOf('--target')+1]==='meshlib_segmentation_axis_probe'),'actual native Release target build required');
  return {actual_release_commands_bound:true,source_and_binary_hashes_bound:true,
    native_source_scope:sourceDirectory?'configured external source checkout':
      'installed dependency inventory; source checkout separately observed, not library rebuild proof',
    loaded_module_attestation:false,benchmark_rows_publishable:false};
}

// are replaced; no PowerShell/Cargo/Git/build/producer is run by this test file.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import childProcess from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import {resolve,join} from 'node:path';
import {syncBuiltinESMExports} from 'node:module';
import {test,mock} from 'node:test';
import {captureOrientationHost,captureOrientationBuild,snapshotNativeRuntime,
  projectOrientationMachine,makeOrientationBuildCommandRecord} from './orientation-capture-metadata.mjs';

const commit='0123456789abcdef0123456789abcdef01234567';
const sha=raw=>createHash('sha256').update(raw).digest('hex');
const result=text=>({status:0,signal:null,stdout:Buffer.from(text),stderr:Buffer.from([0xff,0x0d,0x0a])});
function buildRecord(phase='cargo-build',status=0) {
  return makeOrientationBuildCommandRecord({phase,command:phase==='cargo-build'?'cargo':'cmake',
    args:phase==='cargo-build'?['build','--release']:['--build','build','--config','Release'],
    cwd:resolve('/fake/repo'),sourceCommit:commit,startedAt:'2026-10-02T00:00:00.000Z',
    finishedAt:'2026-10-02T00:00:01.000Z',environment:{PATH:'/fake/tools',RUSTFLAGS:'',SECRET_TOKEN:'not captured',
      CARGO_REGISTRIES_CRATES_IO_TOKEN:'must not escape',CARGO_REGISTRY_TOKEN:'must not escape',
      CARGO_PROFILE_RELEASE_PASSWORD:'must not escape',CARGO_PROFILE_RELEASE_LTO:'thin',
      CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS:'-C target-cpu=native',
      RUST_SERVICE_TOKEN:'must not escape',RUSTUP_TOOLCHAIN:'mock-toolchain'},
    runResult:{...result('build stdout\r\n'),status}});
}

// One serial outer test makes builtin mocks safe and guarantees restoration,
// including named ESM builtin bindings, even when a subtest fails.
test('orientation metadata: bounded mocked observations, no retrospective facts',{concurrency:false},async t=>{
  let ac=1,physical=2,inventoryStatus=0,spawnCalls=[],readCalls=[];
  const repo=resolve('/fake/repo'),runtime=resolve('/fake/runtime');
  const files=new Map(),realpaths=new Map();
  const put=(path,raw)=>files.set(resolve(path),Buffer.isBuffer(raw)?raw:Buffer.from(raw));
  for(const name of ['platform','arch','type','release','cpus','availableParallelism','totalmem'])
    mock.method(os,name,()=>({platform:'win32',arch:'x64',type:'Windows_NT',release:'10.0.mock',
      cpus:Array.from({length:4},()=>({model:'Mock CPU'})),availableParallelism:4,totalmem:8192})[name]);
  mock.method(childProcess,'spawnSync',(command,args)=>{
    spawnCalls.push({command,args});
    if(command==='powershell.exe'&&args.at(-1).includes('Get-CimInstance'))
      return {...result(JSON.stringify({cpu:[{Name:'Mock CPU',NumberOfCores:physical,NumberOfLogicalProcessors:4}],affinity_decimal:'15'})),status:inventoryStatus};
    if(command==='powershell.exe') return result(JSON.stringify({success:true,ac_line_status:ac,battery_flag:128}));
    if(command==='powercfg.exe') return result('Mock active power scheme\r\n');
    if(command==='rustc') return result('rustc 1.mock\nhost: x86_64-pc-windows-msvc\n');
    if(command==='cargo') return result('cargo 1.mock\n');
    if(command==='git') return result(args.includes('rev-parse')?commit+'\n':'');
    throw new Error('Unexpected metadata subprocess: '+command);
  });
  mock.method(fs,'existsSync',path=>files.has(resolve(path)));
  mock.method(fs,'readFileSync',(path,encoding)=>{
    path=resolve(path);readCalls.push(path);assert.ok(files.has(path),'unexpected mock file '+path);
    return encoding?files.get(path).toString(encoding):Buffer.from(files.get(path));
  });
  mock.method(fs,'realpathSync',path=>realpaths.get(resolve(path))??resolve(path));
  mock.method(fs,'readdirSync',(path)=>{
    assert.equal(resolve(path),runtime);
    return [
      {name:'MRMesh.dll',isFile:()=>true,isSymbolicLink:()=>false},
      {name:'libtbb.so.12',isFile:()=>false,isSymbolicLink:()=>true},
      {name:'not-library.txt',isFile:()=>true,isSymbolicLink:()=>false},
    ];
  });
  syncBuiltinESMExports();
  try {
    await t.test('actual AC/physical/affinity and opaque raw stderr are observed',()=>{
      const host=captureOrientationHost({parentPid:1234});
      assert.equal(host.physical_cores.value,2);assert.equal(host.ac_power.value,true);
      assert.equal(host.affinity.value.mask_decimal,'15');
      assert.match(host.queries[0].args.at(-1),/-Id 1234/);
      assert.equal(host.queries[0].stderr_base64,Buffer.from([0xff,0x0d,0x0a]).toString('base64'));
      assert.equal(host.queries[0].stderr_sha256,sha(Buffer.from([0xff,0x0d,0x0a])));
      assert.throws(()=>projectOrientationMachine(host,{machineId:'mock',threadBudget:4}),/stabilization/);
      const projected=projectOrientationMachine(host,{machineId:'mock',threadBudget:4,thermalStabilizationSeconds:3});
      assert.equal(projected.power.plugged_in,true);assert.equal(projected.power.thermal_stabilization_seconds,3);
    });
    await t.test('AC unknown is not inferred from no-battery flag or converted to true',()=>{
      ac=255;const host=captureOrientationHost();assert.equal(host.ac_power.state,'unknown');assert.equal(host.ac_power.value,null);
      assert.throws(()=>projectOrientationMachine(host,{machineId:'mock',threadBudget:4,thermalStabilizationSeconds:0}),/AC-line/);
      ac=0;assert.equal(captureOrientationHost().ac_power.value,false);ac=1;
    });
    await t.test('unavailable physical inventory remains unknown',()=>{
      physical=null;const host=captureOrientationHost();assert.equal(host.physical_cores.state,'unknown');assert.equal(host.physical_cores.value,null);
      assert.throws(()=>projectOrientationMachine(host,{machineId:'mock',threadBudget:4,thermalStabilizationSeconds:0}),/physical/);
      physical=2;inventoryStatus=1;assert.equal(captureOrientationHost().physical_cores.state,'unknown');inventoryStatus=0;
    });
    await t.test('pure actual-build record keeps exact CRLF/non-UTF8 streams and excludes secrets',()=>{
      const record=buildRecord();assert.equal(Buffer.from(record.stdout_base64,'base64').toString(),'build stdout\r\n');
      assert.equal(record.stdout_sha256,sha(Buffer.from('build stdout\r\n')));
      for(const key of ['SECRET_TOKEN','CARGO_REGISTRIES_CRATES_IO_TOKEN','CARGO_REGISTRY_TOKEN',
        'CARGO_PROFILE_RELEASE_PASSWORD','RUST_SERVICE_TOKEN']) assert.equal(record.environment[key],undefined);
      assert.equal(record.environment.CARGO_PROFILE_RELEASE_LTO,'thin');
      assert.equal(record.environment.CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS,'-C target-cpu=native');
      assert.equal(record.environment.RUSTUP_TOOLCHAIN,'mock-toolchain');assert.equal(record.exit_code,0);
      assert.equal(buildRecord('cargo-build',1).exit_code,1,'failed command may be retained, not called successful');
      assert.throws(()=>makeOrientationBuildCommandRecord({runResult:{stdout:'decoded string',stderr:Buffer.alloc(0)}}),/buffers/);
    });
    const rustLog=join(repo,'rust-build.json'),nativeLog=join(repo,'native-build.json'),cache=join(repo,'CMakeCache.txt');
    put(join(repo,'Cargo.toml'),'[profile.release]\ncodegen-units=1\nlto="thin"\n');put(join(repo,'Cargo.lock'),'frozen mock lock');
    put(rustLog,JSON.stringify(buildRecord()));put(nativeLog,JSON.stringify(buildRecord('native-build')));
    put(cache,`CRATER_ADAPTER_REVISION:STRING=${commit}\nCMAKE_CONFIGURATION_TYPES:STRING=Debug;Release\nCMAKE_CXX_FLAGS_RELEASE:STRING=/O2\n`);
    put(join(repo,'photon.exe'),'photon executable');put(join(repo,'native.exe'),'native executable');
    put(join(runtime,'MRMesh.dll'),'meshlib DLL');put(join(runtime,'libtbb.so.12'),'resolved tbb library');
    realpaths.set(join(runtime,'libtbb.so.12'),resolve('/fake/actual/libtbb.so.12.0'));
    const options={repository:repo,rustBuild:{profile:'release',target:'x86_64-pc-windows-msvc',
      executable:join(repo,'photon.exe'),commandLogFiles:[rustLog]},nativeBuilds:[{role:'meshlib',configuration:'Release',
      cacheFile:cache,commandLogFiles:[nativeLog],executable:join(repo,'native.exe'),librarySourceDirectory:resolve('/fake/native-source')}],
      runtimeDirectories:[runtime]};
    await t.test('runtime symlinks and strict Release build/log/cache identity capture',()=>{
      const built=captureOrientationBuild(options);assert.equal(built.rust.command_logs[0].record.phase,'cargo-build');
      assert.equal(built.rust.cargo_configuration_discovery_complete,false,'no fake global-config completeness');
      assert.equal(built.native[0].cache_identity.CRATER_ADAPTER_REVISION.value,commit);
      assert.equal(built.native[0].selected_configuration,'Release');
      assert.equal(built.runtime.realpaths[join(runtime,'libtbb.so.12')],resolve('/fake/actual/libtbb.so.12.0'));
      assert.equal(built.runtime.sha256[join(runtime,'libtbb.so.12')],sha(Buffer.from('resolved tbb library')));
      assert.ok(!readCalls.includes(join(runtime,'not-library.txt')));
      const old=built.runtime.sha256[join(runtime,'libtbb.so.12')];put(join(runtime,'libtbb.so.12'),'changed library');
      assert.notEqual(snapshotNativeRuntime([runtime]).sha256[join(runtime,'libtbb.so.12')],old);
    });
    await t.test('bad build provenance fails closed rather than relabeling a build',()=>{
      put(rustLog,JSON.stringify(buildRecord('cargo-build',1)));assert.throws(()=>captureOrientationBuild(options));
      const wrong=buildRecord();wrong.stdout_sha256='0'.repeat(64);put(rustLog,JSON.stringify(wrong));
      assert.throws(()=>captureOrientationBuild(options),/bytes\/hash mismatch/);
      put(rustLog,JSON.stringify(buildRecord('native-build')));assert.throws(()=>captureOrientationBuild(options));
      put(rustLog,JSON.stringify(buildRecord()));put(nativeLog,JSON.stringify(buildRecord()));
      assert.throws(()=>captureOrientationBuild(options),/Cargo build record/);
      put(nativeLog,JSON.stringify(buildRecord('native-build')));
      assert.throws(()=>captureOrientationBuild({...options,nativeBuilds:[...options.nativeBuilds,...options.nativeBuilds]}),/duplicate native/);
    });
    assert.ok(spawnCalls.every(call=>['powershell.exe','powercfg.exe','rustc','cargo','git'].includes(call.command)));
    assert.ok(spawnCalls.filter(call=>call.command==='cargo').every(call=>call.args.join(' ')==='-Vv'),'no actual build invoked');
  } finally {mock.restoreAll();syncBuiltinESMExports();}
});

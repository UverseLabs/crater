// Metadata subprocesses are outside ALL producer/cold/warm measurement windows.
// No producer, build, benchmark, fixture generator or library pool is invoked.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';
import {existsSync,readFileSync,readdirSync,realpathSync} from 'node:fs';
import {join,resolve} from 'node:path';
import os from 'node:os';
import {TextDecoder} from 'node:util';

const hash=bytes=>createHash('sha256').update(bytes).digest('hex');
const decode=bytes=>new TextDecoder('utf-8',{fatal:true}).decode(bytes);
const unknown=reason=>({state:'unknown',value:null,reason});
const observed=(value,method)=>({state:'observed',value,method});
const psPrefix="$ErrorActionPreference='Stop'; [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false); ";
function query(command,args) {
  const run=spawnSync(command,args,{timeout:30000,maxBuffer:2*1024*1024,windowsHide:true});
  const stdout=Buffer.isBuffer(run.stdout)?run.stdout:Buffer.alloc(0),stderr=Buffer.isBuffer(run.stderr)?run.stderr:Buffer.alloc(0);
  const record={command,args,exit_code:run.status,signal:run.signal,error:run.error?String(run.error.message):null,
    stdout_sha256:hash(stdout),stderr_sha256:hash(stderr),stdout_base64:stdout.toString('base64'),stderr_base64:stderr.toString('base64')};
  let text=null; if(!run.error&&run.status===0&&run.signal===null) {
    try{text=decode(stdout);}catch(error){record.decode_error=String(error.message);}
  }
  return {record,text};
}
function fileRecord(path) {
  const absolute=resolve(path),bytes=readFileSync(absolute);
  return {path:absolute,realpath:realpathSync(absolute),bytes:bytes.length,sha256:hash(bytes)};
}

const buildEnvironmentKey=key=>!/(?:TOKEN|PASSWORD|CREDENTIAL|SECRET)/i.test(key)&&(
  /^CARGO_PROFILE_[A-Z0-9_]+_(?:OPT_LEVEL|DEBUG|SPLIT_DEBUGINFO|STRIP|DEBUG_ASSERTIONS|OVERFLOW_CHECKS|LTO|PANIC|INCREMENTAL|CODEGEN_UNITS|RPATH)$/.test(key)||
  /^CARGO_TARGET_[A-Z0-9_]+_(?:RUSTFLAGS|LINKER)$/.test(key)||
  ['CARGO_ENCODED_RUSTFLAGS','CARGO_HOME','CARGO_TARGET_DIR','CARGO_BUILD_TARGET','CARGO_BUILD_RUSTFLAGS',
    'CARGO_BUILD_RUSTC','CARGO_BUILD_RUSTC_WRAPPER','CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER','CARGO_INCREMENTAL',
    'RUSTFLAGS','RUSTDOCFLAGS','RUSTC','RUSTC_WRAPPER','RUSTC_WORKSPACE_WRAPPER','RUSTC_BOOTSTRAP','RUSTUP_TOOLCHAIN',
    'CC','CXX','CFLAGS','CXXFLAGS','LDFLAGS','CMAKE_GENERATOR','CMAKE_GENERATOR_PLATFORM',
    'CMAKE_GENERATOR_TOOLSET','PATH','Path','SystemRoot','INCLUDE','LIB','LIBPATH'].includes(key));
function checkBuildCommandRecord(record,{successful=false}={}) {
  const fields=['schema','phase','command','args','cwd','source_commit','started_at_utc','finished_at_utc',
    'environment','exit_code','signal','error','stdout_base64','stderr_base64','stdout_sha256','stderr_sha256'];
  assert.deepEqual(Object.keys(record).sort(),fields.sort(),'strict build-command record');
  assert.equal(record.schema,'photonmesh-orientation-build-command-1');
  assert.ok(['cargo-build','native-configure','native-build'].includes(record.phase));
  assert.ok(typeof record.command==='string'&&record.command.length>0);
  assert.ok(Array.isArray(record.args)&&record.args.every(value=>typeof value==='string'));
  assert.ok(typeof record.cwd==='string'&&record.cwd.length>0);
  assert.match(record.source_commit,/^[0-9a-f]{40}$/);
  assert.ok(Number.isFinite(Date.parse(record.started_at_utc))&&Number.isFinite(Date.parse(record.finished_at_utc)));
  assert.ok(Date.parse(record.finished_at_utc)>=Date.parse(record.started_at_utc));
  assert.ok(record.environment&&typeof record.environment==='object'&&!Array.isArray(record.environment));
  for(const [key,value] of Object.entries(record.environment)) {
    assert.ok(buildEnvironmentKey(key)); assert.ok(typeof value==='string');
  }
  for(const stream of ['stdout','stderr']) {
    assert.ok(typeof record[stream+'_base64']==='string');
    const raw=Buffer.from(record[stream+'_base64'],'base64');
    assert.equal(raw.toString('base64'),record[stream+'_base64'],'noncanonical build stream');
    assert.equal(hash(raw),record[stream+'_sha256'],'build stream bytes/hash mismatch');
  }
  assert.ok(record.exit_code===null||Number.isSafeInteger(record.exit_code));
  assert.ok(record.signal===null||typeof record.signal==='string');
  assert.ok(record.error===null||typeof record.error==='string');
  if(successful) {assert.equal(record.exit_code,0);assert.equal(record.signal,null);assert.equal(record.error,null);}
  return record;
}

// Pure construction from the parent's ACTUAL completed spawn result; this
// function neither executes nor synthesizes a build. Failed results can be
// retained, but captureOrientationBuild refuses them as successful provenance.
export function makeOrientationBuildCommandRecord({phase,command,args,cwd,sourceCommit,
  startedAt,finishedAt,environment,runResult}={}) {
  assert.ok(runResult&&Buffer.isBuffer(runResult.stdout)&&Buffer.isBuffer(runResult.stderr),
    'actual undecoded build stdout/stderr buffers required');
  const record={schema:'photonmesh-orientation-build-command-1',phase,command,args:[...args],cwd:resolve(cwd),
    source_commit:sourceCommit,started_at_utc:startedAt,finished_at_utc:finishedAt,
    environment:Object.fromEntries(Object.keys(environment).filter(buildEnvironmentKey).sort().map(key=>[key,environment[key]])),
    exit_code:runResult.status,signal:runResult.signal,error:runResult.error?String(runResult.error.message):null,
    stdout_base64:runResult.stdout.toString('base64'),stderr_base64:runResult.stderr.toString('base64'),
    stdout_sha256:hash(runResult.stdout),stderr_sha256:hash(runResult.stderr)};
  return checkBuildCommandRecord(record);
}
function buildLog(path,phase) {
  const raw=readFileSync(resolve(path)),record=checkBuildCommandRecord(JSON.parse(decode(raw)),{successful:true});
  if(phase) assert.equal(record.phase,phase);
  return {file:fileRecord(path),record};
}

export function snapshotNativeRuntime(directoryArgs) {
  const directories=[...new Set(directoryArgs.map(path=>resolve(path)))];
  assert.ok(directories.length>0,'include executable-adjacent and explicit native search directories');
  const paths=[...new Set(directories.flatMap(directory=>readdirSync(directory,{withFileTypes:true})
    .filter(file=>(file.isFile()||file.isSymbolicLink())&&/\.(?:dll|dylib|so(?:\.\d+)*)$/i.test(file.name))
    .map(file=>join(directory,file.name))))].sort();
  return {directories,sha256:Object.fromEntries(paths.map(path=>[path,hash(readFileSync(path))])),
    realpaths:Object.fromEntries(paths.map(path=>[path,realpathSync(path)])),
    scope:'Provided search/executable-adjacent native libraries, not a loader trace or reproducible OS image.'};
}

export function captureOrientationHost({parentPid=process.pid}={}) {
  assert.ok(Number.isSafeInteger(parentPid)&&parentPid>0);
  const queries=[],host={schema:'photonmesh-host-observation-1',captured_at_utc:new Date().toISOString(),
    platform:os.platform(),os_name:os.type(),os_release:os.release(),architecture:os.arch(),
    cpu_model:os.cpus().map(cpu=>cpu.model).filter((value,index,all)=>all.indexOf(value)===index).join('; '),
    logical_cores:os.cpus().length,available_parallelism:os.availableParallelism(),memory_bytes:os.totalmem(),
    physical_cores:unknown('Not yet observed'),affinity:unknown('Not yet observed'),
    ac_power:unknown('No reliable AC-line observation available'),power_mode:unknown('Not observed'),
    thermal_stabilization_seconds:unknown('No stabilization interval measured by this helper'),
    temperature_c:unknown('No temperature sensor read by this helper'),queries};
  const take=(command,args)=>{const result=query(command,args);queries.push(result.record);return result.text;};
  if(os.platform()==='win32') {
    const inventory=take('powershell.exe',['-NoProfile','-NonInteractive','-Command',psPrefix+
      '$processors=@(Get-CimInstance Win32_Processor); '+
      '[pscustomobject]@{cpu=@($processors | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors); '+
      `affinity_decimal=(Get-Process -Id ${parentPid}).ProcessorAffinity.ToInt64().ToString()} | ConvertTo-Json -Depth 5 -Compress`]);
    if(inventory!==null) {
      const data=JSON.parse(inventory),rows=data.cpu;
      assert.ok(Array.isArray(rows)&&rows.length>0,'CIM processor inventory');
      if(rows.every(row=>Number.isSafeInteger(row.NumberOfLogicalProcessors)&&row.NumberOfLogicalProcessors>0)) {
        const logical=rows.reduce((sum,row)=>sum+row.NumberOfLogicalProcessors,0);
        assert.equal(logical,host.logical_cores,'CIM/Node logical inventory differs; require explicit processor-group handling');
      }
      host.physical_cores=rows.every(row=>Number.isSafeInteger(row.NumberOfCores)&&row.NumberOfCores>0)?
        observed(rows.reduce((sum,row)=>sum+row.NumberOfCores,0),'Win32_Processor sum(NumberOfCores)'):
        unknown('CIM NumberOfCores missing/unavailable; do not infer from logical CPUs');
      assert.match(data.affinity_decimal,/^-?\d+$/);
      host.affinity=observed({process_id:parentPid,mask_decimal:data.affinity_decimal,
        mask_unsigned_hex:BigInt.asUintN(64,BigInt(data.affinity_decimal)).toString(16),
        limitation:'One Windows process-group mask; >64 logical cores require a richer group-aware capture.'},'Get-Process ProcessorAffinity');
    }
    const power=take('powershell.exe',['-NoProfile','-NonInteractive','-Command',psPrefix+
      "Add-Type -TypeDefinition 'using System; using System.Runtime.InteropServices; public static class PhotonPowerCapture { "+
      "[StructLayout(LayoutKind.Sequential)] public struct Status {public byte ACLineStatus; public byte BatteryFlag; public byte BatteryLifePercent; public byte Reserved; public uint BatteryLifeTime; public uint BatteryFullLifeTime;} "+
      "[DllImport(\"kernel32.dll\")] [return:MarshalAs(UnmanagedType.Bool)] public static extern bool GetSystemPowerStatus(out Status status); }'; "+
      '$status=New-Object PhotonPowerCapture+Status; $ok=[PhotonPowerCapture]::GetSystemPowerStatus([ref]$status); '+
      '[pscustomobject]@{success=$ok; ac_line_status=[int]$status.ACLineStatus; battery_flag=[int]$status.BatteryFlag} | ConvertTo-Json -Compress']);
    if(power!==null) {
      const data=JSON.parse(power);
      if(data.success===true&&(data.ac_line_status===0||data.ac_line_status===1))
        host.ac_power=observed(data.ac_line_status===1,'GetSystemPowerStatus ACLineStatus (not inferred from battery presence)');
      else host.ac_power=unknown('GetSystemPowerStatus failed/unknown/reserved ACLineStatus');
    }
    const mode=take('powercfg.exe',['/getactivescheme']);
    if(mode!==null&&mode.trim().length>0) host.power_mode=observed(mode.trim(),'powercfg /getactivescheme raw active-plan description');
  } else if(os.platform()==='linux') {
    const info='/proc/cpuinfo',status=`/proc/${parentPid}/status`;
    if(existsSync(info)) {
      const contents=readFileSync(info,'utf8'),pairs=contents.trim().split(/\n\s*\n/).map(block=>{
        const socket=block.match(/^physical id\s*:\s*(\d+)$/m),core=block.match(/^core id\s*:\s*(\d+)$/m);
        return socket&&core?`${socket[1]}:${core[1]}`:null;
      });
      if(pairs.length===host.logical_cores&&pairs.every(value=>value!==null))
        host.physical_cores=observed(new Set(pairs).size,'distinct /proc/cpuinfo physical id:core id');
      else host.physical_cores=unknown('Missing/partial physical-id/core-id topology; do not infer from logical CPUs');
      queries.push({file:info,...fileRecord(info)});
    }
    if(existsSync(status)) {
      const text=readFileSync(status,'utf8'),allowed=text.match(/^Cpus_allowed_list:\s*(.+)$/m);
      if(allowed) host.affinity=observed({process_id:parentPid,cpu_list:allowed[1].trim()},'/proc/<parent>/status Cpus_allowed_list');
      queries.push({file:status,...fileRecord(status)});
    }
    // cpufreq governor is not an AC-line state or global power-plan guarantee.
    // Linux battery/sysfs power-supply topology may be machine-specific: unknown
    // remains explicit until a narrowly reviewed platform observer is supplied.
  } else if(os.platform()==='darwin') {
    const physical=take('/usr/sbin/sysctl',['-n','hw.physicalcpu']);
    if(physical!==null&&/^\d+\s*$/.test(physical)&&Number(physical)>0)
      host.physical_cores=observed(Number(physical),'sysctl hw.physicalcpu');
    const battery=take('/usr/bin/pmset',['-g','batt']);
    if(battery!==null) {
      if(/Now drawing from 'AC Power'/.test(battery)) host.ac_power=observed(true,'pmset -g batt active source');
      else if(/Now drawing from 'Battery Power'/.test(battery)) host.ac_power=observed(false,'pmset -g batt active source');
    }
    // No portable per-process affinity/default power-mode API claimed here.
  }
  return host;
}

// Supply strict command-record JSON written DURING the actual fresh builds with
// makeOrientationBuildCommandRecord. These bindings are not execution attestation.
export function captureOrientationBuild({repository,rustc='rustc',cargo='cargo',
  rustBuild,nativeBuilds,runtimeDirectories}={}) {
  repository=resolve(repository);
  assert.ok(rustBuild&&rustBuild.profile==='release'&&typeof rustBuild.target==='string'&&rustBuild.target.length>0);
  assert.ok(Array.isArray(rustBuild.commandLogFiles)&&rustBuild.commandLogFiles.length>0);
  assert.ok(Array.isArray(nativeBuilds)&&nativeBuilds.length>0);
  const compiler=query(rustc,['-Vv']),cargoVersion=query(cargo,['-Vv']);
  assert.ok(compiler.text!==null&&cargoVersion.text!==null,'observe actual Rust/Cargo toolchain before run');
  const rustEnvKeys=Object.keys(process.env).filter(key=>buildEnvironmentKey(key)&&
    (key.startsWith('CARGO_')||key.startsWith('RUST'))).sort();
  const configurationFiles=[join(repository,'Cargo.toml'),join(repository,'Cargo.lock')];
  // Cargo config changes can override flags/target/compiler; parent passes any
  // additional discovered global config files, and reports discovery completeness.
  for(const file of rustBuild.cargoConfigFiles??[]) configurationFiles.push(resolve(file));
  const rust={requested_profile:rustBuild.profile,requested_target:rustBuild.target,
    compiler:compiler.record,compiler_verbose:compiler.text,cargo:cargoVersion.record,cargo_verbose:cargoVersion.text,
    environment:Object.fromEntries(rustEnvKeys.map(key=>[key,process.env[key]])),
    configuration_files:[...new Set(configurationFiles)].map(fileRecord),
    cargo_configuration_discovery_complete:rustBuild.cargoConfigurationDiscoveryComplete===true,
    command_logs:rustBuild.commandLogFiles.map(path=>buildLog(path,'cargo-build')),executable:fileRecord(rustBuild.executable),
    profile_resolution:'Bind manifest/config/environment/actual build argv and producer build flags; do not treat PROFILE env alone as a custom-profile proof.'};
  assert.equal(new Set(nativeBuilds.map(build=>build.role)).size,nativeBuilds.length,'duplicate native role metadata');
  const native=nativeBuilds.map(build=>{
    assert.ok(['meshlib','trueform'].includes(build.role)); assert.equal(build.configuration,'Release');
    assert.ok(Array.isArray(build.commandLogFiles)&&build.commandLogFiles.length>0);
    const cachePath=resolve(build.cacheFile),cache=readFileSync(cachePath,'utf8'),entries={};
    for(const line of cache.split(/\r?\n/)) {
      if(!line||line.startsWith('//')||line.startsWith('#')) continue;
      const match=line.match(/^([^:=]+):([^=]+)=(.*)$/); if(match) entries[match[1]]={type:match[2],value:match[3]};
    }
    const wanted=['CRATER_ADAPTER_REVISION','CMAKE_BUILD_TYPE','CMAKE_CONFIGURATION_TYPES',
      'CMAKE_GENERATOR','CMAKE_GENERATOR_PLATFORM','CMAKE_GENERATOR_TOOLSET','CMAKE_CXX_COMPILER',
      'CMAKE_CXX_COMPILER_LAUNCHER','CMAKE_CXX_FLAGS','CMAKE_CXX_FLAGS_RELEASE',
      'CMAKE_INTERPROCEDURAL_OPTIMIZATION','CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE',
      'CMAKE_MSVC_RUNTIME_LIBRARY','MESHLIB_REVISION','MESHLIB_SOURCE_DIR','MESHLIB_BUILD_DIR',
      'TRUEFORM_VERSION','TRUEFORM_REVISION','TRUEFORM_SOURCE_DIR','trueform_DIR','TBB_DIR'];
    const commandLogs=build.commandLogFiles.map(path=>buildLog(path));
    assert.ok(commandLogs.every(log=>['native-configure','native-build'].includes(log.record.phase)),
      'native provenance cannot use a Cargo build record');
    assert.ok(commandLogs.some(log=>log.record.phase==='native-build'),'actual native build record required');
    return {role:build.role,selected_configuration:build.configuration,cache:fileRecord(cachePath),
      cache_identity:Object.fromEntries(wanted.map(key=>[key,entries[key]??null])),
      compiler_identity_files:(build.compilerIdentityFiles??[]).map(fileRecord),
      command_logs:commandLogs,executable:fileRecord(build.executable),
      external_source:{directory:resolve(build.librarySourceDirectory),
        revision_query:query('git',['-C',resolve(build.librarySourceDirectory),'rev-parse','HEAD']),
        cleanliness_query:query('git',['-C',resolve(build.librarySourceDirectory),'status','--porcelain=v1','--untracked-files=all'])}};
  });
  return {schema:'photonmesh-build-observation-1',captured_at_utc:new Date().toISOString(),rust,native,
    runtime:snapshotNativeRuntime(runtimeDirectories),
    proof_limit:'Contemporaneous source/build/file observations; not cryptographic execution attestation or a loaded-library trace.'};
}

// Strict projection for CURRENT schema. Unknown is retained in observations and
// BLOCKS formal publication rather than becoming fake plugged_in:true or 0 wait.
export function projectOrientationMachine(host,{machineId,threadBudget,thermalStabilizationSeconds}={}) {
  assert.ok(host.physical_cores.state==='observed','physical core observation required by current schema');
  assert.ok(host.ac_power.state==='observed','known AC-line observation required by current schema');
  assert.ok(host.power_mode.state==='observed','known power-mode observation required by current schema');
  assert.ok(typeof machineId==='string'&&machineId.length>0);
  assert.ok(Number.isSafeInteger(threadBudget)&&threadBudget>0,'recorded default budget, not observed workers');
  assert.ok(Number.isFinite(thermalStabilizationSeconds)&&thermalStabilizationSeconds>=0,
    'parent-measured stabilization interval required; never default to zero');
  return {machine_id:machineId,os:{name:host.os_name,version:host.os_release,architecture:host.architecture},
    cpu:{model:host.cpu_model,physical_cores:host.physical_cores.value,logical_cores:host.logical_cores,
      thread_budget:threadBudget,affinity:host.affinity.state==='observed'?JSON.stringify(host.affinity.value):'unknown: '+host.affinity.reason},
    memory:{bytes:host.memory_bytes},gpu:null,power:{mode:host.power_mode.value,
      plugged_in:host.ac_power.value,thermal_stabilization_seconds:thermalStabilizationSeconds}};
}

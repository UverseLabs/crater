// Root-only serialized materializing screen, including independent full-output
// quality gates. Promotion to schema-1 matrix evidence is a separate step.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { distribution } from './feature-matrix-statistics.mjs';
import { validateSheetFixture, validateThickening } from './validate-thickening-screen.mjs';

const development = process.argv.length === 10 && process.argv[8] === '--development-ab';
assert.ok(process.argv.length === 8 || development,
  'usage: node run-thickening-screen.mjs FIXTURE_DIR MESHLIB_EXE PHOTON_EXE NEW_OUTPUT_DIR SAMPLES THREADS [--development-ab BASELINE_EXE]');
const [, , fixtureArg, meshlibArg, photonArg, outputArg, samplesArg, threadsArg] = process.argv;
assert.match(samplesArg, /^(1|10000)$/);
assert.match(threadsArg, /^(1|16)$/);
const samples = Number(samplesArg), threads = Number(threadsArg);
const fixtureDir = resolve(fixtureArg), outputDir = resolve(outputArg);
const executables = { photonmesh: resolve(photonArg), meshlib: resolve(meshlibArg) };
if (development) executables.baseline = resolve(process.argv[9]);
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const git = args => {
  const result = spawnSync('git', args, { encoding: 'utf8' });
  assert.equal(result.status, 0, `git ${args.join(' ')} failed`);
  return result.stdout.trim();
};
const commit = git(['rev-parse','HEAD']);
assert.match(commit, /^[0-9a-f]{40}$/);
const clean = [['diff','--quiet'],['diff','--cached','--quiet']].every(args =>
  spawnSync('git', args).status === 0);
if (samples === 10_000 && !development) assert.ok(clean, 'long campaign requires tracked-clean source');
assert.ok(!existsSync(outputDir), 'refusing to overwrite evidence directory');
const binaryHashes = {};
for (const [library, file] of Object.entries(executables)) {
  assert.ok(existsSync(file), `missing ${library} executable`);
  binaryHashes[library] = hash(readFileSync(file));
}
const sources = new Map();
for (const n of [8,32]) {
  const file = join(fixtureDir, `sheet-grid-${n}.sfp`), bytes = readFileSync(file);
  sources.set(n, { file, bytes, audit: validateSheetFixture(bytes) });
}
mkdirSync(outputDir, { recursive: true });
const entries = [], commands = [];
const orders = development ? [['baseline','photonmesh','meshlib'],['meshlib','photonmesh','baseline']] :
  [['photonmesh','meshlib'],['meshlib','photonmesh']];
for (const n of [8,32]) for (let round = 0; round < 2; round++) {
  const order = orders[round];
  for (const library of order) {
    const name = `sheet-grid-${n}-r${round}-${library}`;
    const output = join(outputDir, `${name}.oft`), source = sources.get(n);
    const args = [source.file,String(samples),output,String(threads)];
    commands.push({ executable: executables[library], args });
    const process = spawnSync(executables[library], args, {
      encoding: 'utf8', maxBuffer: 4*1024*1024, env: globalThis.process.env,
    });
    assert.equal(process.status, 0, `${name}: ${process.stderr}`);
    const rawBytes = Buffer.from(process.stdout), raw = JSON.parse(process.stdout.trim());
    assert.equal(raw.schema, 'photonmesh-planar-thickening-screen-1');
    assert.equal(raw.library, library === 'baseline' ? 'photonmesh' : library);
    assert.equal(raw.contract_id, 'planar-sheet-centered-thickening-f32-v1');
    assert.equal(raw.cells, n);
    assert.equal(raw.samples, samples);
    assert.equal(raw.untimed_warmup_count, 20);
    assert.equal(raw.thread_budget, threads);
    assert.equal(raw.thickness, 0.125);
    assert.equal(raw.placement, 'centered');
    assert.equal(raw.intersection_policy, 'unchecked');
    assert.equal(raw.exact_result_cache_hits, 0);
    assert.equal(raw.input_sha256, source.audit.sha256);
    assert.equal(raw.source_vertices, source.audit.vertices);
    assert.equal(raw.source_faces, source.audit.faces);
    assert.equal(raw.output_vertices, 2*(n+1)**2);
    assert.equal(raw.output_faces, 4*n*n+8*n);
    assert.equal(raw.fresh_outputs_compared, samples+21);
    assert.equal(raw.trace_record_count, samples+21);
    assert.equal(raw.trace_unique_count, 1);
    assert.equal(raw.trace_format, 'OFT1');
    assert.equal(raw.trace_semantics, 'deduplicated-full-output-trace');
    assert.equal(raw.output_quality_certified, false);
    assert.equal(raw.publishable, false);
    assert.ok(raw.warm_ms.length === samples &&
      raw.warm_ms.every(ms => Number.isFinite(ms) && ms > 0));
    assert.ok(Number.isFinite(raw.one_shot_ms) && raw.one_shot_ms > 0);
    if (library !== 'meshlib') {
      assert.equal(raw.boundary_wall_seams, 'share-layer-vertices');
      if (samples === 10_000 && !development) assert.equal(raw.source_state, `${commit}-clean`);
      assert.equal(raw.build_profile, 'release');
      assert.equal(typeof raw.build_flags, 'string');
    } else {
      assert.equal(raw.revision, '9009f67556f9d24ef9747a9292d1a0383b54bd03');
      if (samples === 10_000 && !development) assert.equal(raw.adapter_revision, commit);
      assert.equal(raw.build_configuration, 'Release');
      assert.equal(raw.outside_offset, 0.0625);
      assert.equal(raw.inside_offset, 0.0625);
      assert.equal(raw.normals_trust_factor, 0);
    }
    const traceBytes = readFileSync(output);
    assert.equal(hash(traceBytes), raw.trace_sha256);
    const audit = validateThickening(source.bytes, traceBytes, samples+21);
    const warm = distribution(raw.warm_ms);
    const reportFile = `${name}.raw.json`;
    writeFileSync(join(outputDir, reportFile), rawBytes, { flag: 'wx' });
    entries.push({ case: `sheet-grid-${n}`, round, library,
      executable_sha256: binaryHashes[library], raw_report_file: reportFile,
      raw_report_sha256: hash(rawBytes), trace_file: `${name}.oft`,
      trace_sha256: hash(traceBytes), input_sha256: source.audit.sha256,
      source_state: library !== 'meshlib' ? raw.source_state : raw.adapter_revision,
      one_shot_ms: raw.one_shot_ms, warm, audit });
    console.log(`${name}: ${JSON.stringify({ one_shot_ms: raw.one_shot_ms,
      median_ms: warm.median, p95_ms: warm.p95, p99_ms: warm.p99,
      outputs_checked: audit.records, exact_volume: audit.outputs[0].exact_volume })}`);
  }
}
writeFileSync(join(outputDir, 'report.json'), JSON.stringify({
  schema: 'photonmesh-planar-thickening-campaign-1',
  evidence_status: development ? 'development-ab-not-certified' : 'quality-checked-not-matrix-promoted',
  publishable: false,
  source_commit: commit, source_state: clean ? 'tracked-clean' : 'development-dirty',
  contract_id: 'planar-sheet-centered-thickening-f32-v1',
  samples_per_lane: samples, warmups_per_lane: 20, threads_per_lane: threads,
  serialized: true, benchmark_processes: 1, benchmark_agents: 1,
  orders,
  binary_sha256: binaryHashes, outlier_removal: 'none', result_cache_allowed: false,
  oracle_sha256: hash(readFileSync(new URL('./validate-thickening-screen.mjs', import.meta.url))),
  commands, entries,
}, null, 2)+'\n', { flag: 'wx' });

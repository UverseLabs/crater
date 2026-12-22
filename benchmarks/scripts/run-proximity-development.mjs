// Serialized three-binary A/B screen; explicitly development evidence only.
// The clean-source final campaign must be rerun after an optimization is accepted.
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { validateProximity } from './validate-proximity-screen.mjs';
import { assertCurrentProximityResultObserved } from './proximity-result-observability.mjs';

const [fixtureArg, nativeArg, optimizedArg, baselineArg, outputArg] = process.argv.slice(2);
if (!fixtureArg || !nativeArg || !optimizedArg || !baselineArg || !outputArg)
  throw new Error('usage: node run-proximity-development.mjs FIXTURE_DIR MESHLIB_EXE OPTIMIZED_EXE BASELINE_EXE OUTPUT_DIR');
const fixtureDir = resolve(fixtureArg), outputDir = resolve(outputArg);
const executables = { meshlib: resolve(nativeArg), optimized: resolve(optimizedArg),
  baseline: resolve(baselineArg) };
for (const file of Object.values(executables))
  if (!existsSync(file)) throw new Error(`missing producer: ${file}`);
if (existsSync(outputDir)) throw new Error(`refusing to overwrite: ${outputDir}`);
mkdirSync(outputDir, { recursive: true });
const sha256 = file => createHash('sha256').update(readFileSync(file)).digest('hex');
const summarize = values => {
  const sorted = values.toSorted((a,b) => a-b);
  const at = fraction => sorted[Math.ceil(fraction*sorted.length)-1];
  const median = at(.5);
  const deviations = values.map(x => Math.abs(x-median)).toSorted((a,b) => a-b);
  return { median_ms: median, p95_ms: at(.95), p99_ms: at(.99),
    mad_ms: deviations[Math.ceil(.5*deviations.length)-1] };
};
const cases = [
  { name: 'cube-cube', b: 'cube-grid-8.sfp' },
  { name: 'cube-sphere', b: 'sphere-deformed-24x12.sfp' },
];
const a = join(fixtureDir, 'cube-grid-8.sfp');
const entries = [];
const photonSourceStates = new Map();
let photonBuildFlags = null;
for (const testCase of cases) {
  const b = join(fixtureDir, testCase.b);
  for (let round = 0; round < 2; round++) {
    const order = round === 0 ? ['meshlib','optimized','baseline'] :
      ['baseline','optimized','meshlib'];
    for (const library of order) {
      const output = join(outputDir, `${testCase.name}-r${round}-${library}.pdm`);
      const process = spawnSync(executables[library], [a,b,output,'10000'], {
        encoding: 'utf8', maxBuffer: 4*1024*1024, env: globalThis.process.env,
      });
      if (process.status !== 0)
        throw new Error(`${testCase.name}/r${round}/${library}: exit ${process.status}: ${process.stderr}`);
      const raw = JSON.parse(process.stdout.trim());
      if (raw.schema !== 'photonmesh-proximity-screen-1' || raw.samples !== 10_000 ||
          raw.library !== (library === 'meshlib' ? 'meshlib' : 'photonmesh') ||
          raw.warmups !== 20 || raw.warm_ms.length !== 10_000 ||
          !raw.warm_ms.every(x => Number.isFinite(x) && x > 0) ||
          !Number.isFinite(raw.one_shot_ms) || raw.one_shot_ms <= 0)
        throw new Error(`${testCase.name}/r${round}/${library}: malformed timing report`);
      const capture = library === 'meshlib' ? {} : assertCurrentProximityResultObserved(raw, {
        sourceState: photonSourceStates.get(library) ?? null, buildFlags: photonBuildFlags,
      });
      if (library !== 'meshlib') {
        photonSourceStates.set(library, capture.binary_source_state);
        photonBuildFlags ??= capture.build_flags;
      }
      // Retain the complete producer metadata as well as the summary entries.
      writeFileSync(join(outputDir, `${testCase.name}-r${round}-${library}.json`),
        process.stdout, { flag: 'wx' });
      if (library !== 'meshlib' && (
          !Number.isSafeInteger(raw.triangle_pair_tests) || raw.triangle_pair_tests < 1 ||
          !Number.isSafeInteger(raw.node_pair_tests) || raw.node_pair_tests < 0 ||
          raw.triangle_pair_tests > raw.a_triangles * raw.b_triangles))
        throw new Error(`${testCase.name}/r${round}/${library}: malformed work counters`);
      const audit = validateProximity(a,b,output);
      const entry = { case: testCase.name, round, library,
        ...capture,
        executable_sha256: sha256(executables[library]),
        a_sha256: sha256(a), b_sha256: sha256(b), output_sha256: sha256(output),
        one_shot_ms: raw.one_shot_ms, ...summarize(raw.warm_ms), audit,
        warm_ms: raw.warm_ms,
        ...(raw.triangle_pair_tests !== undefined ? {
          work: { triangle_pair_tests: raw.triangle_pair_tests,
            node_pair_tests: raw.node_pair_tests },
        } : {}),
        ...(raw.thread_policy ? { thread_policy: raw.thread_policy } : {}) };
      entries.push(entry);
      console.log(`${testCase.name} r${round} ${library}: ${JSON.stringify({
        one_shot_ms: entry.one_shot_ms, median_ms: entry.median_ms,
        p95_ms: entry.p95_ms, p99_ms: entry.p99_ms,
        absolute_error: audit.absolute_error })}`);
    }
  }
}
writeFileSync(join(outputDir, 'report.json'), JSON.stringify({
  schema: 'photonmesh-proximity-development-1', evidence_status: 'development-not-certified',
  samples_per_lane: 10_000, warmups_per_lane: 20, serialized: true,
  contract: 'prepared exact mesh-to-mesh unsigned minimum scalar distance, B translated +3 X',
  entries,
}, null, 2) + '\n', { flag: 'wx' });

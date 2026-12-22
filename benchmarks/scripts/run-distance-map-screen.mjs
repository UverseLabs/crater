// Serialized same-hardware capability-and-timing screen. Results stay local
// until reviewed and explicitly promoted; never compare MeshLib's 2D depth map.
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve, join } from 'node:path';
import { validate } from './validate-distance-map-screen.mjs';

const [fixtureDirArg, meshlibArg, photonmeshArg, outputArg, roundArg] = process.argv.slice(2);
if (!fixtureDirArg || !meshlibArg || !photonmeshArg || !outputArg || !['0', '1'].includes(roundArg))
  throw new Error('usage: node run-distance-map-screen.mjs FIXTURE_DIR MESHLIB_EXE PHOTONMESH_EXE OUTPUT_DIR ROUND_0_OR_1');
const commit = spawnSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' });
if (commit.status !== 0 || !/^[0-9a-f]{40}$/.test(commit.stdout.trim()))
  throw new Error('cannot identify source commit');
for (const args of [['diff', '--quiet'], ['diff', '--cached', '--quiet']]) {
  const check = spawnSync('git', args, { encoding: 'utf8' });
  if (check.status !== 0) throw new Error('tracked source must be clean before a certified run');
}
const round = Number(roundArg);
const rayonThreads = process.env.RAYON_NUM_THREADS === undefined ? null :
  Number(process.env.RAYON_NUM_THREADS);
if (rayonThreads !== null && (!Number.isSafeInteger(rayonThreads) || rayonThreads < 1 || rayonThreads > 256))
  throw new Error('RAYON_NUM_THREADS must be an integer in 1..256');
const order = round === 0 ? ['meshlib', 'photonmesh'] : ['photonmesh', 'meshlib'];
const fixtureDir = resolve(fixtureDirArg), outputDir = resolve(outputArg);
const executables = { meshlib: resolve(meshlibArg), photonmesh: resolve(photonmeshArg) };
for (const path of Object.values(executables))
  if (!existsSync(path)) throw new Error(`missing producer: ${path}`);
if (existsSync(outputDir)) throw new Error(`refusing to overwrite output directory: ${outputDir}`);
mkdirSync(outputDir, { recursive: true });
const sha256 = (path) => createHash('sha256').update(readFileSync(path)).digest('hex');
const percentile = (sorted, p) => sorted[Math.ceil(sorted.length * p) - 1];
const summarize = (samples) => {
  const sorted = samples.toSorted((a, b) => a - b);
  const median = percentile(sorted, 0.5);
  const deviations = samples.map((x) => Math.abs(x - median)).toSorted((a, b) => a - b);
  return { median_ms: median, p95_ms: percentile(sorted, 0.95),
    p99_ms: percentile(sorted, 0.99), mad_ms: percentile(deviations, 0.5) };
};
const entries = [];
for (const fixture of ['cube-grid-8.sfp', 'sphere-deformed-24x12.sfp']) {
  const source = join(fixtureDir, fixture);
  if (!existsSync(source)) throw new Error(`missing fixture: ${source}`);
  for (const library of order) {
    const output = join(outputDir, `${fixture}-${library}.dmf`);
    const command = spawnSync(executables[library], [source, output, '10000'], {
      encoding: 'utf8', maxBuffer: 4 * 1024 * 1024,
      env: process.env,
    });
    if (command.status !== 0)
      throw new Error(`${library}/${fixture}: exit ${command.status}: ${command.stderr}`);
    const raw = JSON.parse(command.stdout.trim());
    if (raw.schema !== 'photonmesh-distance-map-screen-1' || raw.library !== library ||
        raw.samples !== 10_000 || raw.warmups !== 20 || raw.voxels !== 729 ||
        raw.warm_ms.length !== 10_000 ||
        !raw.warm_ms.every((x) => Number.isFinite(x) && x > 0))
      throw new Error(`${library}/${fixture}: malformed timing report`);
    const audit = validate(source, output);
    entries.push({ fixture, library, round, executable_sha256: sha256(executables[library]),
      source_sha256: sha256(source), one_shot_ms: raw.one_shot_ms,
      ...summarize(raw.warm_ms), audit, warm_ms: raw.warm_ms });
    console.log(`${fixture} ${library}: ${JSON.stringify({ one_shot_ms: raw.one_shot_ms,
      ...summarize(raw.warm_ms), max_abs_error: audit.max_abs_error })}`);
  }
}
const result = { schema: 'photonmesh-distance-map-campaign-2', source_commit: commit.stdout.trim(),
  source_state: 'tracked-clean', round, order, rayon_threads: rayonThreads,
  contract: 'prepared source, fresh owned 9x9x9 unsigned 3D Euclidean grid, no sign/provenance',
  meshlib_operation: 'native findProjection composed with adapter-owned voxel loop, not MeshLib 2D depth map',
  samples_per_row: 10_000, warmups_per_row: 20, serialized: true, entries };
writeFileSync(join(outputDir, 'report.json'), JSON.stringify(result, null, 2) + '\n', { flag: 'wx' });

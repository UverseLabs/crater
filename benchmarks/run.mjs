#!/usr/bin/env node
// Measures Crater on this machine and writes the raw output, one JSON file per
// row and every sample in it, to benchmarks/results/<date>-<system>/ (not in
// Git), with the medians as a table in summary.md.
//
//   node benchmarks/run.mjs                          every operation, Small and Medium
//   node benchmarks/run.mjs --scale small,huge       other sizes: small medium huge giant
//   node benchmarks/run.mjs --only boolean,hull      operations whose name contains one of these
//   node benchmarks/run.mjs --samples 30 --out dir   more samples, another folder
//   node benchmarks/run.mjs --list                   the operations
import { execFileSync, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { arch, cpus, platform, release } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const repo = resolve(dirname(fileURLToPath(import.meta.url)), '..');
// Operations of crater-feature-matrix, with the GPU lanes each one has:
// `gpu-readback` returns the result to the host, `gpu-resident` leaves it on the GPU.
const OPERATIONS = [
  ['adjacency_build_edge_face_csr', 'gpu-readback'],
  ['adjacency_build_edge_face_csr_resident', 'gpu-resident'],
  ['neighborhoods_within2'],
  ['bvh_build'],
  ['closest_point_parallel_4096'],
  ['closest_point_parallel_4096_resident', 'gpu-resident'],
  ['pointcloud_closest_parallel_4096'],
  ['pointcloud_closest_parallel_4096_resident', 'gpu-resident'],
  ['raycast_first_parallel_4096'],
  ['raycast_first_parallel_4096_resident', 'gpu-resident'],
  ['components_edge'],
  ['components_vertex'],
  ['face_normals'],
  ['face_normals_resident', 'gpu-resident'],
  ['vertex_normals_uniform'],
  ['vertex_normals_uniform_resident', 'gpu-resident'],
  ['vertex_normals_area', 'gpu-readback'],
  ['vertex_normals_area_resident', 'gpu-resident'],
  ['mesh_subset_compact_mask_25pct'],
  ['surface_area'],
  ['signed_volume'],
  ['area_and_volume'],
  ['clean_exact'],
  ['subdivision_midpoint_refine2'],
  ['subdivision_midpoint_resident', 'gpu-resident'],
  ['convex_hull'],
];
const SCALES = ['small', 'medium', 'huge', 'giant'];

const options = { scale: 'small,medium', only: '', samples: '10', out: '' };
for (let i = 2; i < process.argv.length; i++) {
  const name = process.argv[i].replace(/^--/, '');
  if (name === 'list') {
    console.log(['boolean', ...OPERATIONS.map(([n]) => n)].join('\n'));
    process.exit(0);
  }
  if (!(name in options) || process.argv[i + 1] === undefined) {
    console.error(`Unknown or incomplete option: ${process.argv[i]}. The top of this file lists them.`);
    process.exit(2);
  }
  options[name] = process.argv[++i];
}
const scales = options.scale.split(',');
const wrong = scales.find((s) => !SCALES.includes(s));
if (wrong) {
  console.error(`Unknown scale: ${wrong}. Use ${SCALES.join(', ')}.`);
  process.exit(2);
}
const wanted = options.only.split(',').filter(Boolean);
const chosen = (name) => !wanted.length || wanted.some((w) => name.includes(w));
const rows = [
  ...(chosen('boolean') ? scales.flatMap((scale) => ['cpu', 'gpu'].map((lane) => ({ name: 'boolean', scale, lane }))) : []),
  ...OPERATIONS.filter(([name]) => chosen(name)).flatMap(([name, gpu]) =>
    scales.flatMap((scale) => (gpu === 'gpu-resident' ? [gpu] : gpu ? ['cpu', gpu] : ['cpu']).map((lane) => ({ name, scale, lane }))),
  ),
];
if (!rows.length) {
  console.error('No operation matches --only. See --list.');
  process.exit(2);
}

console.log('Building the runner (release)…');
execFileSync('cargo', ['build', '--release', '-p', 'crater-bench', '--bin', 'crater-bench', '--bin', 'crater-feature-matrix'], { cwd: repo, stdio: 'inherit' });
const { target_directory: target } = JSON.parse(execFileSync('cargo', ['metadata', '--no-deps', '--format-version', '1'], { cwd: repo, encoding: 'utf8', maxBuffer: 1 << 28 }));
const program = (name) => join(target, 'release', name + (platform() === 'win32' ? '.exe' : ''));

const out = resolve(options.out || join(repo, 'benchmarks/results', `${new Date().toISOString().slice(0, 16).replace(/[T:]/g, '-')}-${platform()}`));
mkdirSync(out, { recursive: true });

/** The median of repeated calls, in ms. */
function median(file) {
  const report = JSON.parse(readFileSync(file, 'utf8'));
  if (report.cases) return report.cases[0].warm.median_total_ms;
  const times = [...report.warm_operation_ms].sort((a, b) => a - b);
  const middle = times.length >> 1;
  return times.length % 2 ? times[middle] : (times[middle - 1] + times[middle]) / 2;
}

const table = [];
let failed = 0;
for (const row of rows) {
  const file = join(out, `${[row.name, row.scale, row.lane].join('-')}.json`);
  const label = [row.name, row.scale, row.lane].join(' ');
  process.stdout.write(`${label} … `);
  const [command, args] = row.name !== 'boolean'
    ? [program('crater-feature-matrix'), ['--operation', row.name, '--scale', row.scale, '--lane', row.lane, '--samples', options.samples, '--output', file, ...(/bvh|closest|raycast/.test(row.name) ? ['--export-queries', file.replace(/json$/, 'queries')] : [])]]
    : [program('crater-bench'), ['--algorithm', 'surface', '--scale', row.scale, '--backend', row.lane, '--moving-poses', '--iterations', options.samples, '--output', file]];
  const run = spawnSync(command, args, { cwd: repo, encoding: 'utf8', maxBuffer: 1 << 28 });
  if (run.status !== 0 || !existsSync(file)) {
    failed++;
    const reason = (run.stderr || String(run.error ?? '')).trim().split('\n').at(-1);
    console.log(`failed: ${reason}`);
    table.push(`| ${row.name} | ${row.scale} | ${row.lane} | failed |`);
    continue;
  }
  const text = `${median(file).toPrecision(3)} ms`;
  console.log(text);
  table.push(`| ${row.name} | ${row.scale} | ${row.lane} | ${text} |`);
}

let commit = 'unknown';
try {
  commit = execFileSync('git', ['rev-parse', '--short', 'HEAD'], { cwd: repo, encoding: 'utf8' }).trim();
} catch {}
writeFileSync(
  join(out, 'summary.md'),
  `# Crater on this machine\n\nCommit ${commit}, median of ${options.samples} calls per row. The Boolean moves its cutter on every call, ${cpus()[0]?.model ?? arch()}, ${platform()} ${release()}.\n\n| Operation | Size | Lane | Median |\n| --- | --- | --- | ---: |\n${table.join('\n')}\n`,
);
console.log(`\nWritten to ${out}${failed ? `, ${failed} of ${rows.length} rows failed` : ''}`);
process.exit(failed ? 1 : 0);

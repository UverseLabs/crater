// SOURCE-ONLY draft. Root owns execution, baseline/source/build freeze and gate.
// Usage: node benchmarks/scripts/generate-minkowski-prism-fixtures.mjs NEW_ABSOLUTE_DIRECTORY
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
import { generatePrismFixtures, analyzePrismPair, publicPrismAnalysis } from './minkowski-prism-exact-oracle.mjs';

if (process.argv.length !== 3 || !path.isAbsolute(process.argv[2])) throw new Error('Supply exactly one new absolute output directory');
const requested = path.resolve(process.argv[2]);
const parent = fs.realpathSync(path.dirname(requested));
const output = path.join(parent, path.basename(requested));
if (requested !== output) throw new Error('Output parent must be physically resolved; no symlinked/aliased output path');
if (fs.existsSync(output)) throw new Error('Output directory already exists; refusing overwrite');
fs.mkdirSync(output); // Non-recursive: new leaf only. No deletion on any outcome.
const hash = (bytes) => createHash('sha256').update(bytes).digest('hex');
const scriptPath = fileURLToPath(import.meta.url), oraclePath = fileURLToPath(new URL('./minkowski-prism-exact-oracle.mjs', import.meta.url));
const manifest = {
  schema: 'photonmesh-minkowski-prism-fixture-manifest-development-1', evidence_status: 'development-not-certified',
  operation: 'sum', input_schema: 'MIP1-v1-sum-two-f32-point-buffers', coordinate_domain: 'actual-source-and-all-pair-sums-exactly-f32-dyadic64',
  common_semantics: 'complete-fresh-convex-prismatic-SUM-solid; right convex body must contain origin',
  provenance_equivalence: 'not-claimed; PhotonMesh complete rich provenance audited separately',
  input_byte_bound: 131072, points_per_operand_bound: 4096, candidate_pair_bound: 1048576,
  implementation_sources: [{ path: scriptPath, sha256: hash(fs.readFileSync(scriptPath)) }, { path: oraclePath, sha256: hash(fs.readFileSync(oraclePath)) }],
  fixtures: [], publication_eligible: false, matrix_eligible: false,
};
for (const fixture of generatePrismFixtures()) {
  const file = `${fixture.id}.mip`;
  const analysis = analyzePrismPair(fixture.bytes, { requireRightOrigin: !fixture.id.includes('out-of-contract') });
  const proof = publicPrismAnalysis(analysis);
  fs.writeFileSync(path.join(output, file), fixture.bytes, { flag: 'wx' });
  manifest.fixtures.push({ id: fixture.id, file, input_bytes: fixture.bytes.length, input_sha256: hash(fixture.bytes), timed_admission: analysis.rightPrism.originContained, descriptor: fixture.descriptor, actual_input_proof: proof });
}
const raw = Buffer.from(`${JSON.stringify(manifest, null, 2)}\n`);
fs.writeFileSync(path.join(output, 'fixture-manifest.json'), raw, { flag: 'wx' });
console.log(JSON.stringify({ output, fixture_count: manifest.fixtures.length, admitted_count: manifest.fixtures.filter((f) => f.timed_admission).length, manifest_sha256: hash(raw), publication_eligible: false, matrix_eligible: false }));

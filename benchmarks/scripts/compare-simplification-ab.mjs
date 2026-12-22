#!/usr/bin/env node
// Serialized old/new development screen. Exact traces match by default;
// --closed-quality admits different approximate outputs only through the
// frozen closed-surface oracle. Neither mode publishes a competitor row.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { assertCurrentSimplificationResultObserved, SIMPLIFICATION_RICH_TIMED_SCOPE }
  from "./simplification-result-observability.mjs";

const [samplesText, directoryText, fixtureText, controlText, candidateText, oneFixture, qualityFlag] =
  process.argv.slice(2);
assert.ok(samplesText && directoryText && fixtureText && controlText && candidateText &&
  (process.argv.length === 7 || process.argv.length === 8 || process.argv.length === 9),
  "usage: compare-simplification-ab.mjs SAMPLES NEW_DIR FIXTURE_DIR CONTROL_EXE CANDIDATE_EXE [FIXTURE [--closed-quality]]");
const samples = Number(samplesText);
assert.ok(Number.isInteger(samples) && samples >= 1 && samples <= 10_000);
const directory = resolve(directoryText);
const fixtures = resolve(fixtureText);
const binaries = { control: resolve(controlText), candidate: resolve(candidateText) };
const here = dirname(fileURLToPath(import.meta.url));
const fixtureNames = ["cube-grid-8", "sphere-deformed-24x12", "sheet-grid-8",
  "nonmanifold-grid-8"];
assert.ok(oneFixture === undefined || fixtureNames.includes(oneFixture));
assert.ok(qualityFlag === undefined || qualityFlag === "--closed-quality");
const closedQuality = qualityFlag === "--closed-quality";
assert.ok(!closedQuality || ["cube-grid-8", "sphere-deformed-24x12"].includes(oneFixture),
  "bounded quality mode requires one frozen closed-surface fixture");
const hash = bytes => createHash("sha256").update(bytes).digest("hex");
async function hashFile(path) {
  const digest = createHash("sha256");
  for await (const chunk of createReadStream(path)) digest.update(chunk);
  return digest.digest("hex");
}
function execute(program, args) {
  return execFileSync(program, args, { maxBuffer: 16 * 1024 * 1024, windowsHide: true });
}
function rank(values, fraction) {
  return [...values].sort((a, b) => a - b)[Math.ceil(values.length * fraction) - 1];
}
function distribution(values) {
  assert.equal(values.length, samples);
  assert.ok(values.every(value => Number.isFinite(value) && value > 0));
  const median = rank(values, .5);
  return { median, p95: rank(values, .95), p99: rank(values, .99),
    mad: rank(values.map(value => Math.abs(value - median)), .5) };
}

await mkdir(directory);
const binarySha256 = Object.fromEntries(await Promise.all(
  Object.entries(binaries).map(async ([name, path]) => [name, await hashFile(path)])));
const source = execute("git", ["rev-parse", "HEAD"]).toString().trim();
const sourceChanges = execute("git", ["status", "--porcelain", "--untracked-files=normal"])
  .toString().split(/\r?\n/).filter(Boolean)
  .filter(line => !line.slice(3).replaceAll("\\", "/").startsWith(".local/"));
const summary = { schema: "photonmesh-simplification-ab-development-1",
  evidence_status: "development-not-certified",
  source_state: `${source}-${sourceChanges.length ? "dirty" : "clean"}`,
  samples, warmups: 20,
  comparison_contract: closedQuality ? "bounded-closed-geometry" : "exact-output-trace",
  rich_output_observed: true, timed_scope: SIMPLIFICATION_RICH_TIMED_SCOPE,
  binary_sha256: binarySha256, rows: [] };
for (const name of oneFixture === undefined ? fixtureNames : [oneFixture]) {
  const input = join(fixtures, `${name}.sfp`);
  const inputSha256 = hash(await readFile(input));
  let controlTrace;
  for (const [round, role] of ["control", "candidate", "candidate", "control"].entries()) {
    const stem = `${name}-${round}-${role}`;
    const trace = join(directory, `${stem}.sft`);
    const reportBytes = execute(binaries[role], [input, String(samples), trace]);
    const report = JSON.parse(reportBytes);
    assert.equal(report.schema, "photonmesh-simplification-screen-1");
    assert.equal(report.library, "photonmesh");
    // Every control/candidate lane must use the current full-result barrier.
    assertCurrentSimplificationResultObserved(report);
    assert.equal(report.samples, samples);
    assert.equal(report.input_sha256, inputSha256);
    assert.ok(Number.isFinite(report.one_shot_ms) && report.one_shot_ms > 0);
    const auditBytes = execute(process.execPath,
      [join(here, "validate-simplification-screen.mjs"), input, trace,
        ...(closedQuality ? ["--closed-quality"] : [])]);
    const audit = JSON.parse(auditBytes);
    assert.equal(audit.records, samples + 21);
    assert.equal(audit.uniqueOutputs, 1);
    assert.equal(report.source_faces, audit.source.faces);
    assert.equal(report.target_faces, audit.source.target);
    assert.equal(report.policies, audit.source.policies);
    const traceSha256 = await hashFile(trace);
    if (controlTrace === undefined) controlTrace = traceSha256;
    if (closedQuality) assert.equal(audit.qualityGate.passed, true);
    else assert.equal(traceSha256, controlTrace, `${stem}: old/new exact output differs`);
    await writeFile(join(directory, `${stem}.json`), reportBytes, { flag: "wx" });
    await writeFile(join(directory, `${stem}-audit.json`), auditBytes, { flag: "wx" });
    const row = { fixture: name, round, role, input_sha256: inputSha256,
      trace_sha256: traceSha256, one_shot_ms: report.one_shot_ms,
      ...distribution(report.warm_ms) };
    summary.rows.push(row);
    console.log(`${stem}: ${audit.records} ${closedQuality ? "quality-gated outputs" : "audited exact outputs"}; ` +
      `median ${row.median.toFixed(4)} ms, p95 ${row.p95.toFixed(4)} ms, ` +
      `p99 ${row.p99.toFixed(4)} ms`);
  }
}
for (const [name, path] of Object.entries(binaries))
  assert.equal(await hashFile(path), binarySha256[name], `${name} binary changed during run`);
await writeFile(join(directory, "development-summary.json"),
  `${JSON.stringify(summary, null, 2)}\n`, { flag: "wx" });

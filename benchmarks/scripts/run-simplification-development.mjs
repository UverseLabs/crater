#!/usr/bin/env node
// Serialized development A/B. Quality numbers are not yet frozen acceptance
// limits, so this script cannot publish a feature-matrix performance row.
import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import { createReadStream } from "node:fs";
import { mkdir, writeFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";
import { simplificationThreadPolicy } from "./simplification-thread-policy.mjs";

const here = dirname(fileURLToPath(import.meta.url));
if (process.argv.length !== 7) {
  throw new Error("usage: node run-simplification-development.mjs OUTPUT_DIR SAMPLES FIXTURE_DIR PHOTON_EXE MESHLIB_EXE");
}
const [, , outputArgument, sampleArgument, fixtureArgument,
  photonArgument, meshlibArgument] = process.argv;
const outputDir = resolve(outputArgument);
const fixtureDir = resolve(fixtureArgument);
const executables = { photonmesh: resolve(photonArgument), meshlib: resolve(meshlibArgument) };
const samples = Number(sampleArgument);
const frozenInputs = {
  "cube-grid-8": "28ebeacb95671c63985001bf6c6a081313f5f22f966af7dcaaf4403a00da598e",
  "sheet-grid-8": "05d1b7e417aa9936132e797fbf8271b017b6cf1422fd0693207d303c3ebabbe1",
  "sphere-deformed-24x12": "973983d4ed87baee14371a66ad5cd6018f3e0e56d5466f8195440f86de0d4c54",
};
if (!Number.isInteger(samples) || samples < 1 || samples > 10_000) {
  throw new Error("samples must be 1..10000");
}

function execute(program, args, cwd = process.cwd()) {
  const result = spawnSync(program, args, {
    cwd,
    encoding: "utf8",
    maxBuffer: 16 * 1024 * 1024,
    windowsHide: true,
  });
  if (result.error || result.status !== 0) {
    throw new Error(`${program} failed (${result.status}): ${result.error ?? result.stderr}`);
  }
  return result.stdout;
}

async function hashFile(path) {
  const hash = createHash("sha256");
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return hash.digest("hex");
}

function distribution(values) {
  if (!Array.isArray(values) || values.length !== samples ||
      values.some((value) => !Number.isFinite(value) || value < 0)) {
    throw new Error("invalid or incomplete warm timing array");
  }
  const sorted = [...values].sort((a, b) => a - b);
  const rank = (fraction) => sorted[Math.ceil(fraction * sorted.length) - 1];
  const median = rank(0.5);
  const deviations = values.map((value) => Math.abs(value - median)).sort((a, b) => a - b);
  return {
    median,
    p95: rank(0.95),
    p99: rank(0.99),
    mad: deviations[Math.ceil(0.5 * deviations.length) - 1],
  };
}

await mkdir(outputDir);
const source = execute("git", ["rev-parse", "HEAD"]).trim();
const sourceChanges = execute("git", ["status", "--porcelain", "--untracked-files=normal"])
  .split(/\r?\n/)
  .filter(Boolean)
  .filter((line) => !line.slice(3).replaceAll("\\", "/").startsWith(".local/"));
const summary = {
  schema: "photonmesh-simplification-development-campaign-1",
  evidence_status: "development-not-certified",
  source_state: `${source}-${sourceChanges.length ? "dirty" : "clean"}`,
  samples,
  warmups: 20,
  binary_sha256: {
    photonmesh: await hashFile(executables.photonmesh),
    meshlib: await hashFile(executables.meshlib),
  },
  thread_policies: {},
  excluded: [{ case: "nonmanifold-grid-8",
    reason: "pinned MeshLib fresh builder skips 15 of 384 source faces" }],
  rows: [],
};

for (const caseName of ["cube-grid-8", "sheet-grid-8", "sphere-deformed-24x12"]) {
  const fixture = join(fixtureDir, `${caseName}.sfp`);
  const inputSha256 = await hashFile(fixture);
  if (inputSha256 !== frozenInputs[caseName]) {
    throw new Error(`${caseName}: fixture differs from the frozen input`);
  }
  for (const [round, order] of [[0, ["meshlib", "photonmesh"]],
                                [1, ["photonmesh", "meshlib"]]]) {
    const results = {};
    for (const library of order) {
      const stem = `r${round}-${library}-${caseName}`;
      const trace = join(outputDir, `${stem}.sft`);
      const reportBytes = execute(executables[library], [fixture, String(samples), trace]);
      const report = JSON.parse(reportBytes);
      if (report.library !== library || report.samples !== samples) {
        throw new Error(`${stem}: inconsistent producer report`);
      }
      const threadPolicy = simplificationThreadPolicy(report);
      if (summary.thread_policies[library] === undefined)
        summary.thread_policies[library] = threadPolicy;
      else assert.deepEqual(threadPolicy, summary.thread_policies[library],
        `${stem}: native thread policy changed between lanes`);
      const requireClosedQuality = caseName === "cube-grid-8" ||
        caseName === "sphere-deformed-24x12";
      const auditBytes = execute(process.execPath,
        [join(here, "validate-simplification-screen.mjs"), fixture, trace,
          ...(requireClosedQuality ? ["--closed-quality"] : [])]);
      const audit = JSON.parse(auditBytes);
      if (audit.records !== samples + 21 || audit.uniqueOutputs < 1 ||
          report.source_faces !== audit.source.faces ||
          report.target_faces !== audit.source.target ||
          report.policies !== audit.source.policies ||
          (requireClosedQuality && audit.qualityGate?.passed !== true)) {
        throw new Error(`${stem}: incomplete output audit`);
      }
      await writeFile(join(outputDir, `${stem}.json`), reportBytes, { flag: "wx" });
      await writeFile(join(outputDir, `${stem}-audit.json`), auditBytes, { flag: "wx" });
      results[library] = {
        one_shot_ms: report.one_shot_ms,
        ...distribution(report.warm_ms),
        trace_sha256: await hashFile(trace),
        output_sha256: audit.outputs.map((item) => item.sha256),
        quality: audit.outputs.map(({ areaRatio, volumeRatio,
          sourceToOutputSampledMax, outputToSourceSampledMax }) => ({
          areaRatio, volumeRatio, sourceToOutputSampledMax, outputToSourceSampledMax,
        })),
      };
      console.log(`${caseName} round ${round} ${library} validated ${audit.records} outputs`);
    }
    const cpu = results.photonmesh;
    const meshlib = results.meshlib;
    summary.rows.push({
      case: caseName,
      round,
      order,
      input_sha256: inputSha256,
      photonmesh: cpu,
      meshlib,
      meshlib_over_photonmesh: {
        median: meshlib.median / cpu.median,
        p95: meshlib.p95 / cpu.p95,
        p99: meshlib.p99 / cpu.p99,
      },
    });
  }
}
await writeFile(join(outputDir, "summary.json"), `${JSON.stringify(summary, null, 2)}\n`,
  { flag: "wx" });
console.log(JSON.stringify({
  source_state: summary.source_state,
  samples,
  rows: summary.rows.map(({ case: caseName, round, meshlib_over_photonmesh }) => ({
    case: caseName, round, meshlib_over_photonmesh,
  })),
}));

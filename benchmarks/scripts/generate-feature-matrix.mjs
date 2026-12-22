#!/usr/bin/env node

import { readFile, writeFile } from "node:fs/promises";
import { readFileSync } from "node:fs";
import { customFixtureRegistry } from "./custom-fixture-binding.mjs";
import { dirname, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { renderCpuComparisonSummary, summarizeCpuComparisons } from "./cpu-comparison-summary.mjs";
import { formatMilliseconds, verifyDistribution } from "./feature-matrix-statistics.mjs";

const SCRIPT_DIR = dirname(fileURLToPath(import.meta.url));
const DEFAULT_CONTRACTS = resolve(SCRIPT_DIR, "..", "feature-contracts.json");
const DEFAULT_OUTPUT = resolve(SCRIPT_DIR, "..", "FEATURE_COMPETITOR_MATRIX.md");
const ROLES = [
  "boolcompute-cpu",
  "boolcompute-gpu",
  "trueform",
  "meshlib",
  "manifold",
];
const SPEEDUP_DEFINITION = "baseline_ms / candidate_ms";
const TIMINGS = new Set(["one_shot_ms", "warm_operation_ms"]);
const STATISTICS = new Set(["median", "p95", "p99"]);
const BARE_REASONS = new Set(["", "-", "—", "n/a", "na", "none", "unavailable"]);

function fail(message) {
  throw new Error(message);
}

function asArray(value, path) {
  if (!Array.isArray(value)) fail(`${path} must be an array`);
  return value;
}

function asObject(value, path) {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    fail(`${path} must be an object`);
  }
  return value;
}

function explainedReason(value, path) {
  if (typeof value !== "string" || BARE_REASONS.has(value.trim().toLowerCase())) {
    fail(`${path} must explain the status; a bare dash/status word is not evidence`);
  }
}

function rejectUntrackedEvidence(value, path = "artifact") {
  if (typeof value === "string") {
    if (/(^|[\\/])\.local([\\/]|$)/i.test(value)) {
      fail(`${path} references .local; permanent matrix evidence must be tracked`);
    }
    return;
  }
  if (Array.isArray(value)) {
    value.forEach((item, index) => rejectUntrackedEvidence(item, `${path}[${index}]`));
    return;
  }
  if (value && typeof value === "object") {
    for (const [key, item] of Object.entries(value)) {
      rejectUntrackedEvidence(item, `${path}.${key}`);
    }
  }
}

function parseArguments(argv) {
  let contracts = DEFAULT_CONTRACTS;
  let output = DEFAULT_OUTPUT;
  let check = false;
  let evidenceList;
  const artifacts = [];
  const supplements = [];
  for (let index = 0; index < argv.length; index += 1) {
    const argument = argv[index];
    if (argument === "--contracts") {
      contracts = resolve(argv[++index] ?? fail("--contracts requires a path"));
    } else if (argument === "--output") {
      output = resolve(argv[++index] ?? fail("--output requires a path"));
    } else if (argument === "--check") {
      check = true;
    } else if (argument === "--evidence-list") {
      if (evidenceList) fail("--evidence-list may only be supplied once");
      evidenceList = resolve(argv[++index] ?? fail("--evidence-list requires a path"));
    } else if (argument === "--supplement") {
      supplements.push(resolve(argv[++index] ?? fail("--supplement requires a path")));
    } else if (argument === "--help" || argument === "-h") {
      process.stdout.write(
        "Usage: node benchmarks/scripts/generate-feature-matrix.mjs " +
          "[--contracts FILE] [--output FILE] [--check] [--evidence-list FILE | RUN.json ... [--supplement RUN.json] ...]\n",
      );
      process.exit(0);
    } else if (argument.startsWith("-")) {
      fail(`unknown option ${argument}`);
    } else {
      artifacts.push(resolve(argument));
    }
  }
  if (evidenceList && (artifacts.length || supplements.length)) fail("cannot mix --evidence-list and positional artifacts or supplements");
  return { contracts, output, check, artifacts, supplements, evidenceList };
}

async function selectedArtifactPaths(options) {
  if (!options.evidenceList) return [
    ...options.artifacts.map(path => ({ path, supplemental: false })),
    ...options.supplements.map(path => ({ path, supplemental: true })),
  ];
  const selection = await readJson(options.evidenceList);
  rejectUntrackedEvidence(selection, "evidence selection");
  if (selection.schema !== "boolcompute-feature-matrix-evidence-1") fail("invalid evidence-list schema");
  if (selection.selection_policy !== "ordered-last-case-wins") fail("invalid evidence selection policy");
  const entries = asArray(selection.artifacts, "evidence artifacts");
  if (!entries.length) fail("evidence list must not be empty");
  const supplementalEntries = asArray(selection.supplemental_artifacts ?? [], "supplemental artifacts");
  const paths = [...entries, ...supplementalEntries].map((entry, index) => {
    if (typeof entry !== "string" || !entry.length) fail("evidence paths must be nonempty strings");
    return { path: resolve(dirname(options.evidenceList), entry), supplemental: index >= entries.length };
  });
  if (new Set(paths.map(entry => entry.path)).size !== paths.length) fail("duplicate artifact in evidence list");
  return paths;
}

async function readJson(path) {
  let text;
  try {
    text = await readFile(path, "utf8");
  } catch (error) {
    fail(`cannot read ${path}: ${error.message}`);
  }
  try {
    return JSON.parse(text);
  } catch (error) {
    fail(`invalid JSON in ${path}: ${error.message}`);
  }
}

export function validateContracts(contracts) {
  asObject(contracts, "contracts");
  if (contracts.schema !== "boolcompute-feature-contracts-1") {
    fail("contracts.schema must be boolcompute-feature-contracts-1");
  }
  const statuses = new Set(asArray(contracts.status_taxonomy, "contracts.status_taxonomy"));
  const features = asArray(contracts.features, "contracts.features");
  if (features.length !== contracts.frozen_feature_count || features.length !== 44) {
    fail(`feature registry must contain the frozen 44 rows; found ${features.length}`);
  }
  const ids = new Set();
  for (const [index, feature] of features.entries()) {
    const path = `contracts.features[${index}]`;
    asObject(feature, path);
    if (typeof feature.id !== "string" || feature.id.length === 0) fail(`${path}.id is required`);
    if (ids.has(feature.id)) fail(`duplicate feature id ${feature.id}`);
    ids.add(feature.id);
    for (const key of ["title", "category", "module", "required_exactness", "required_output_residency"]) {
      if (typeof feature[key] !== "string" || feature[key].length === 0) fail(`${path}.${key} is required`);
    }
    const capability = asObject(feature.competitor_capability, `${path}.competitor_capability`);
    for (const competitor of ["trueform", "meshlib", "manifold"]) {
      const record = asObject(capability[competitor], `${path}.competitor_capability.${competitor}`);
      if (!statuses.has(record.status)) fail(`${path}.${competitor} uses unknown status ${record.status}`);
      explainedReason(record.reason, `${path}.competitor_capability.${competitor}.reason`);
    }
  }
  return { statuses, features, ids };
}

function measuredLane(lane) {
  return lane.status === "measured-valid" || lane.status === "measured-invalid";
}

function summaryValue(lane, timing, statistic, path) {
  const value = lane.summaries?.[timing]?.[statistic];
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) {
    fail(`${path}.summaries.${timing}.${statistic} must be a positive finite number`);
  }
  return value;
}

function approximatelyEqual(actual, expected) {
  return Math.abs(actual - expected) <= Math.max(1e-9, Math.abs(expected) * 1e-6);
}

function validateLane(lane, path, statuses, feature, workload) {
  asObject(lane, path);
  if (!ROLES.includes(lane.role)) fail(`${path}.role is not a recognized matrix role`);
  if (!statuses.has(lane.status)) fail(`${path}.status is not in the frozen taxonomy`);
  explainedReason(lane.reason, `${path}.reason`);
  if (typeof lane.publishable !== "boolean") fail(`${path}.publishable must be boolean`);
  if (lane.publishable && lane.status !== "measured-valid") {
    fail(`${path} is publishable but its status is ${lane.status}`);
  }
  if (lane.status === "measured-invalid" && lane.publishable) {
    fail(`${path} publishes an invalid lane`);
  }
  if (!measuredLane(lane)) {
    if (lane.publishable) fail(`${path} cannot publish an unmeasured status`);
    return;
  }

  asObject(lane.observations, `${path}.observations`);
  asObject(lane.summaries, `${path}.summaries`);
  const validation = asObject(lane.validation, `${path}.validation`);
  const cache = asObject(lane.cache, `${path}.cache`);
  for (const timing of ["one_shot_ms", "warm_operation_ms"]) {
    const samples = asArray(lane.observations[timing], `${path}.observations.${timing}`);
    if (samples.length === 0) fail(`${path}.observations.${timing} must retain raw samples`);
    const summary = asObject(lane.summaries[timing], `${path}.summaries.${timing}`);
    verifyDistribution(samples, summary, `${path}.summaries.${timing}`);
  }
  if (lane.status === "measured-valid" && validation.passed !== true) {
    fail(`${path} is measured-valid but validation did not pass`);
  }
  if (lane.status === "measured-invalid" && validation.passed !== false) {
    fail(`${path} is measured-invalid but validation is not explicitly failed`);
  }
  if (lane.publishable && validation.passed !== true) fail(`${path} publishes a failed validation`);
  if (!workload.exact_result_cache_allowed && cache.exact_result_hits !== 0) {
    fail(`${path} has exact-result cache hits in a non-repeat workload`);
  }
  if (lane.publishable) {
    if (lane.exactness_class !== feature.required_exactness) {
      fail(`${path} exactness differs from feature contract`);
    }
    if (lane.output_residency !== feature.required_output_residency) {
      fail(`${path} output residency differs from feature contract`);
    }
  }
}

function validateComparison(comparison, path, lanes) {
  asObject(comparison, path);
  if (comparison.speedup_definition !== SPEEDUP_DEFINITION) {
    fail(`${path} reverses the multiplier; required direction is ${SPEEDUP_DEFINITION}`);
  }
  if (!TIMINGS.has(comparison.timing)) fail(`${path}.timing is invalid`);
  if (!STATISTICS.has(comparison.statistic)) fail(`${path}.statistic is invalid`);
  const candidate = lanes.get(comparison.candidate_lane_id);
  const baseline = lanes.get(comparison.baseline_lane_id);
  if (!candidate || !baseline) fail(`${path} references an unknown lane`);
  if (candidate.status !== "measured-valid" || baseline.status !== "measured-valid") {
    if (comparison.classification !== "withheld") {
      fail(`${path} compares a non-valid lane without withholding it`);
    }
    return;
  }
  const expected =
    summaryValue(baseline, comparison.timing, comparison.statistic, `${path}.baseline`) /
    summaryValue(candidate, comparison.timing, comparison.statistic, `${path}.candidate`);
  if (!approximatelyEqual(comparison.speedup_x, expected)) {
    fail(`${path}.speedup_x must be baseline/candidate (${expected}), got ${comparison.speedup_x}`);
  }
}

function validateGpuAcceptance(lane, path, lanes) {
  const acceptance = lane.gpu_acceptance;
  if (!acceptance) return;
  asObject(acceptance, `${path}.gpu_acceptance`);
  if (!TIMINGS.has(acceptance.timing)) fail(`${path}.gpu_acceptance.timing is invalid`);
  const cpu = lanes.get(acceptance.cpu_lane_id);
  if (!cpu || cpu.role !== "boolcompute-cpu") fail(`${path} GPU acceptance lacks its CPU control`);
  if (lane.status !== "measured-valid" || cpu.status !== "measured-valid") {
    fail(`${path} cannot classify GPU acceptance without two valid lanes`);
  }
  if (lane.exactness_class !== cpu.exactness_class || lane.output_residency !== cpu.output_residency) {
    fail(`${path} GPU acceptance compares non-equivalent output contracts`);
  }
  const median =
    summaryValue(cpu, acceptance.timing, "median", `${path}.cpu`) /
    summaryValue(lane, acceptance.timing, "median", path);
  const p95 =
    summaryValue(cpu, acceptance.timing, "p95", `${path}.cpu`) /
    summaryValue(lane, acceptance.timing, "p95", path);
  if (!approximatelyEqual(acceptance.median_speedup_x, median) || !approximatelyEqual(acceptance.p95_speedup_x, p95)) {
    fail(`${path} GPU acceptance multipliers must be recomputed as CPU/GPU`);
  }
  const accepted = acceptance.classification.startsWith("accepted-");
  if (accepted && (!lane.publishable || median < 1.5 || p95 < 1.5)) {
    fail(`${path} accepts a GPU lane below the 1.5x median-and-p95 gate`);
  }
  if (acceptance.classification === "accepted-2x" && (median < 2 || p95 < 2)) {
    fail(`${path} labels a GPU lane 2x without clearing the 2x median-and-p95 gate`);
  }
  if (acceptance.classification === "accepted-5x" && (median < 5 || p95 < 5)) {
    fail(`${path} labels a GPU lane 5x without clearing the 5x median-and-p95 gate`);
  }
  if (acceptance.classification === "rejected-below-1.5x" && median >= 1.5 && p95 >= 1.5) {
    fail(`${path} rejects a GPU lane that clears the declared 1.5x gate`);
  }
}

export function validateArtifact(artifact, source, registry) {
  rejectUntrackedEvidence(artifact, source);
  asObject(artifact, source);
  if (artifact.schema !== "boolcompute-feature-matrix-run-1") fail(`${source} has the wrong schema`);
  if (artifact.speedup_definition !== SPEEDUP_DEFINITION) {
    fail(`${source} must declare ${SPEEDUP_DEFINITION}`);
  }
  if (artifact.execution?.serialized !== true || artifact.execution?.benchmark_processes !== 1 || artifact.execution?.benchmark_agents !== 1) {
    fail(`${source} was not executed by one serialized benchmark executor`);
  }
  const rows = asArray(artifact.feature_rows, `${source}.feature_rows`);
  const rowIds = new Set(rows.map((row) => row.feature_id));
  for (const id of registry.ids) {
    if (!rowIds.has(id)) fail(`${source} is missing feature row ${id}`);
  }
  for (const id of rowIds) {
    if (!registry.ids.has(id)) fail(`${source} contains unregistered feature row ${id}`);
  }
  if (rowIds.size !== rows.length) fail(`${source} contains duplicate feature rows`);

  const featureById = new Map(registry.features.map((feature) => [feature.id, feature]));
  for (const [rowIndex, row] of rows.entries()) {
    const rowPath = `${source}.feature_rows[${rowIndex}]`;
    const feature = featureById.get(row.feature_id);
    const cases = asArray(row.cases, `${rowPath}.cases`);
    if (cases.length === 0) fail(`${rowPath} has no explicit benchmark/status case`);
    for (const [caseIndex, benchmarkCase] of cases.entries()) {
      const casePath = `${rowPath}.cases[${caseIndex}]`;
      const workload = asObject(benchmarkCase.workload, `${casePath}.workload`);
      if (workload.custom_fixture_id !== undefined || benchmarkCase.id.includes("/custom/") || benchmarkCase.id.endsWith("/custom")) {
        const entries = customFixtureRegistry(JSON.parse(readFileSync(resolve(SCRIPT_DIR, "..", "custom-fixtures.json"), "utf8")));
        const entry = entries.get(workload.custom_fixture_id);
        if (!entry || !benchmarkCase.id.endsWith(`/custom/${entry.id}`)
          || !workload.fixture_ids?.includes(`exact-input/${entry.input_exact_hash}`))
          fail(`${casePath} custom fixture ID/case/exact-input binding is not registered`);
      }
      const laneList = asArray(benchmarkCase.lanes, `${casePath}.lanes`);
      const lanes = new Map();
      const seenRoles = new Set();
      for (const [laneIndex, lane] of laneList.entries()) {
        const lanePath = `${casePath}.lanes[${laneIndex}]`;
        if (lanes.has(lane.id)) fail(`${casePath} duplicates lane id ${lane.id}`);
        if (seenRoles.has(lane.role)) fail(`${casePath} duplicates role ${lane.role}`);
        lanes.set(lane.id, lane);
        seenRoles.add(lane.role);
        validateLane(lane, lanePath, registry.statuses, feature, workload);
      }
      for (const role of ROLES) {
        if (!seenRoles.has(role)) fail(`${casePath} is missing explicit role ${role}`);
      }
      for (const [comparisonIndex, comparison] of asArray(benchmarkCase.comparisons, `${casePath}.comparisons`).entries()) {
        validateComparison(comparison, `${casePath}.comparisons[${comparisonIndex}]`, lanes);
      }
      for (const [laneIndex, lane] of laneList.entries()) {
        if (lane.role === "boolcompute-gpu") {
          validateGpuAcceptance(lane, `${casePath}.lanes[${laneIndex}]`, lanes);
        }
      }
    }
  }
}

function escapeCell(value) {
  return String(value).replaceAll("|", "\\|").replaceAll("\n", " ");
}

function statusText(status, reason) {
  return `\`${status}\` — ${escapeCell(reason)}`;
}

export function coverageText(cases, role, fallback) {
  // Status-only artifacts are historical snapshots. Once a feature has no
  // measured case, the current frozen registry is the authoritative source
  // for competitor capability, not whichever snapshot appeared first.
  if (fallback && cases.every(benchmarkCase => benchmarkCase.id === "status-only")) {
    return statusText(fallback.status, fallback.reason);
  }
  const lanes = cases.flatMap(benchmarkCase => benchmarkCase.lanes.filter(lane => lane.role === role));
  const valid = lanes.filter(lane => lane.status === "measured-valid");
  if (valid.length) {
    const suffix = lanes.some(lane => lane.status !== "measured-valid")
      ? "; other case/run statuses remain below" : "";
    if (role === "boolcompute-gpu") {
      const accepted = valid.filter(lane => lane.gpu_acceptance?.classification.startsWith("accepted-"));
      return `${valid.length} validated case/run lanes; ${accepted.length} clear the 1.5x median-and-p95 gate${suffix}`;
    }
    return `${valid.length} validated case/run lanes${suffix}`;
  }
  const statuses = [...new Set(lanes.map(lane => statusText(lane.status, lane.reason)))];
  return statuses.length ? statuses.join("<br>")
    : fallback ? statusText(fallback.status, fallback.reason)
    : "`not-run` — No serialized lane was supplied.";
}

export function latestCases(artifacts) {
  const byFeature = new Map();
  for (const [selectionOrder, artifact] of artifacts.entries()) {
    for (const row of artifact.feature_rows) {
      const measuredCases = row.cases.filter((benchmarkCase) => benchmarkCase.id !== "status-only");
      if (measuredCases.length === 0) {
        if (!byFeature.has(row.feature_id)) byFeature.set(row.feature_id, new Map([["status-only", row.cases[0]]]));
        continue;
      }

      const cases = byFeature.get(row.feature_id) ?? new Map();
      cases.delete("status-only");
      for (const benchmarkCase of measuredCases) {
        const group = artifact.selectionSupplemental
          ? benchmarkCase.lanes.filter(measuredLane).map(lane => lane.role).sort().join(",") : null;
        const key = group === null ? benchmarkCase.id : `${benchmarkCase.id}\0supplement:${group}`;
        cases.set(key, group === null ? { ...benchmarkCase, selectionOrder } : {
          ...benchmarkCase, selectionOrder, supplementalRun: artifact.run_group_id, supplementalSource: artifact.selectionSource,
        });
      }
      byFeature.set(row.feature_id, cases);
    }
  }
  return new Map(
    [...byFeature].map(([featureId, cases]) => [
      featureId,
      [...cases.values()].sort((left, right) => left.id.localeCompare(right.id)),
    ]),
  );
}

function renderMarkdown(contracts, artifacts, evidenceList) {
  const casesByFeature = latestCases(artifacts);
  const cpuSummary = summarizeCpuComparisons(casesByFeature);
  const lines = [
    "<!-- Generated by benchmarks/scripts/generate-feature-matrix.mjs. Do not edit timings manually. -->",
    "# PhotonMesh Per-Feature Competitor Matrix",
    "",
    "This report freezes all 44 non-Boolean feature groups. A timing is publishable only after an equivalent-output correctness gate passes. No timing is inferred from an unsupported, invalid, unavailable, or untracked result.",
    "",
    "## Protocol",
    "",
    "- Runs are serialized: one benchmark process and one benchmark executor at a time.",
    "- Speedup is always `baseline_ms / PhotonMesh_ms`; values above 1.0 favor PhotonMesh.",
    "- One-shot is the first operation after immutable input preparation and must have zero exact-result cache hits.",
    "- Warm workload identity follows each artifact's contract: prepared-query repetitions are not moving Booleans. Exact-result caching is a separate workload and is not a moving-operation speedup.",
    "- GPU options are listed as accepted only when equivalent output clears both 1.5x median and 1.5x p95 versus CPU. Stronger 2x and ideal 5x labels require both statistics to clear their respective thresholds.",
    "- GPU-resident, GPU-to-CPU, and CPU-assisted paths are distinct output contracts.",
    "- Non-measured statuses inside older artifacts describe those historical runs, not current adapter availability. Later certified rows and current capability notes take precedence; no old timing is silently rewritten.",
    "",
    "## Evidence state",
    "",
    artifacts.length === 0
      ? "No schema-1 run artifact is supplied yet. The table therefore contains explicit capability/status rows and **no timing claims**. Legacy README summaries remain historical context until their tracked raw observations are imported."
      : `Generated from ${artifacts.length} tracked schema-1 run artifact${artifacts.length === 1 ? "" : "s"}.`,
    "",
    ...renderCpuComparisonSummary(casesByFeature),
    "## Status legend",
    "",
    "`measured-valid`, `measured-invalid`, `unsupported-by-library`, `adapter-missing`, `unavailable-on-platform`, `unavailable-license`, `build-failed`, `runtime-failed`, `timed-out`, `not-equivalent`, `not-run`, and `not-applicable` are distinct states. A dash without one of these explained states is forbidden.",
    "",
    "## Executive matrix",
    "",
    "Coverage below counts validated lanes across all selected cases, including separate supplemental runs. Counts are not completed features or performance wins. No single case's timing represents a whole feature. Per-case timings, output destinations, limitations and matched-run multipliers follow below; missing statuses from one run do not erase measurements in another.",
    "",
    "| Feature | Contract | PhotonMesh CPU | PhotonMesh GPU | Trueform | MeshLib | Manifold |",
    "| --- | --- | --- | --- | --- | --- | --- |",
  ];

  for (const feature of contracts.features) {
    const cases = casesByFeature.get(feature.id) ?? [];
    lines.push(
      `| ${escapeCell(feature.title)} | \`${feature.id}\`<br>${escapeCell(feature.required_exactness)} / ${escapeCell(feature.required_output_residency)} | ` +
        `${coverageText(cases, "boolcompute-cpu")} | ${coverageText(cases, "boolcompute-gpu")} | ` +
        `${coverageText(cases, "trueform", feature.competitor_capability.trueform)} | ` +
        `${coverageText(cases, "meshlib", feature.competitor_capability.meshlib)} | ` +
        `${coverageText(cases, "manifold", feature.competitor_capability.manifold)} |`,
    );
  }

  const measuredCases = [];
  for (const feature of contracts.features) {
    for (const benchmarkCase of casesByFeature.get(feature.id) ?? []) {
      if (benchmarkCase.lanes.some((lane) => measuredLane(lane))) measuredCases.push([feature, benchmarkCase]);
    }
  }
  lines.push("", "## Measured case details", "");
  if (measuredCases.length === 0) {
    lines.push("No tracked schema-1 measured cases are present yet.", "");
  } else {
    for (const [feature, benchmarkCase] of measuredCases) {
      lines.push(`### ${feature.title}: \`${benchmarkCase.id}\`${benchmarkCase.supplementalRun ? " — supplemental matched run" : ""}`, "");
      const superseded = cpuSummary.superseded.get(benchmarkCase);
      if (superseded) lines.push(`CPU progress summary: ${superseded.join(", ")} comparison(s) below are superseded by later declared matched runs. Historical timings remain visible and are not counted twice.`, "");
      if (benchmarkCase.supplementalRun) lines.push(
        `Run \`${benchmarkCase.supplementalRun}\`; [tracked artifact](${benchmarkCase.supplementalSource}). This is a separate matched comparison; its CPU timings are not substituted into other runs. Non-measured statuses below apply to this run only, not to the other tables.`, "");
      lines.push("| Lane | One-shot median / p95 / p99 / MAD | Warm median / p95 / p99 / MAD | Status |", "| --- | ---: | ---: | --- |");
      for (const lane of benchmarkCase.lanes) {
        if (!measuredLane(lane)) {
          lines.push(`| ${lane.role} | not measured | not measured | ${statusText(lane.status, lane.reason)} |`);
          continue;
        }
        const one = lane.summaries.one_shot_ms;
        const warm = lane.summaries.warm_operation_ms;
        lines.push(
          `| ${lane.role} | ${[one.median, one.p95, one.p99, one.mad].map(formatMilliseconds).join(" / ")} ms | ` +
            `${[warm.median, warm.p95, warm.p99, warm.mad].map(formatMilliseconds).join(" / ")} ms | ${statusText(lane.status, lane.reason)} |`,
        );
      }
      lines.push("", "| Candidate | Baseline | Timing/statistic | Speedup | Classification |", "| --- | --- | --- | ---: | --- |");
      for (const comparison of benchmarkCase.comparisons) {
        lines.push(
          `| ${comparison.candidate_lane_id} | ${comparison.baseline_lane_id} | ${comparison.timing}.${comparison.statistic} | ` +
            `${comparison.speedup_x.toFixed(2)}x | ${comparison.classification} |`,
        );
      }
      lines.push("");
    }
  }

  lines.push(
    "## Reproduction",
    "",
    "```text",
    `node benchmarks/scripts/generate-feature-matrix.mjs ${evidenceList ? `--evidence-list ${JSON.stringify(relative(process.cwd(), evidenceList).replaceAll("\\", "/"))}` : "[tracked-run.json ...]"} --check`,
    `node benchmarks/scripts/generate-feature-matrix.mjs ${evidenceList ? `--evidence-list ${JSON.stringify(relative(process.cwd(), evidenceList).replaceAll("\\", "/"))}` : "[tracked-run.json ...]"}`,
    "```",
    "",
    "The first command validates the registry, every explicit status, raw-sample coverage, multiplier direction, correctness publication gates, and GPU 1.5x/2x/5x acceptance gates. The second rewrites this report from the same evidence.",
    "The tracked evidence list is ordered: later artifacts replace earlier cases with the same feature/case identity. It is a historical selection, not a complete current-HEAD rerun. Explicit RUN.json arguments remain available for separate reports; do not mix them with --evidence-list.",
    "Explicit supplemental artifacts retain separate matched-run tables without replacing the primary case. Within supplements, the last case with the same feature/case and measured-role set wins. No lane or multiplier is combined across runs.",
    "",
  );
  return lines.join("\n");
}

async function main() {
  const options = parseArguments(process.argv.slice(2));
  const contracts = await readJson(options.contracts);
  const registry = validateContracts(contracts);
  rejectUntrackedEvidence(contracts, options.contracts);
  const artifacts = [];
  for (const { path, supplemental } of await selectedArtifactPaths(options)) {
    const artifact = await readJson(path);
    validateArtifact(artifact, path, registry);
    artifacts.push({ ...artifact, selectionSupplemental: supplemental,
      selectionSource: relative(dirname(options.output), path).replaceAll("\\", "/") });
  }
  const markdown = renderMarkdown(contracts, artifacts, options.evidenceList);
  if (options.check) {
    const existing = await readFile(options.output, "utf8");
    if (existing.replaceAll("\r\n", "\n") !== markdown) fail(`${options.output} is stale; regenerate it`);
    process.stdout.write(`validated ${registry.features.length} feature rows\n`);
    return;
  }
  await writeFile(options.output, markdown, "utf8");
  process.stdout.write(`wrote ${options.output} from ${artifacts.length} run artifact(s)\n`);
}

if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1])) {
  main().catch((error) => {
    process.stderr.write(`${error.message}\n`);
    process.exitCode = 1;
  });
}

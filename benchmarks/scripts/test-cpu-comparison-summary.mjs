import assert from "node:assert/strict";
import { test } from "node:test";
import { renderCpuComparisonSummary, summarizeCpuComparisons } from "./cpu-comparison-summary.mjs";

function fixture(selectionOrder, speedups = [2, 2, 2], role = "trueform") {
  return {
    id: "small", selectionOrder,
    lanes: ["boolcompute-cpu", role].map(role => ({
      id: role, role, status: "measured-valid", publishable: true,
    })),
    comparisons: ["median", "p95", "p99"].map((statistic, index) => ({
      candidate_lane_id: "boolcompute-cpu", baseline_lane_id: role,
      timing: "warm_operation_ms", statistic, speedup_x: speedups[index],
      classification: speedups[index] > 1.02 ? "faster" : speedups[index] < 0.98 ? "slower" : "parity",
    })),
  };
}
const summarize = cases => summarizeCpuComparisons(new Map([["feature", cases]]));

test("latest declared matched triplet wins, never fastest or display order", () => {
  const old = fixture(0), latest = fixture(1, [3, 3, 0.9]);
  for (const cases of [[old, latest], [latest, old]]) {
    const summary = summarize(cases);
    assert.deepEqual(summary.total, { pairs: 1, faster: 0, mixed: 1, incomplete: 0 });
    assert.deepEqual(summary.displayedTotal, { pairs: 2, faster: 1, mixed: 1, incomplete: 0 });
    assert.deepEqual(summary.superseded.get(old), ["trueform"]);
    assert.ok(!summary.superseded.has(latest));
  }
});

test("a narrow later competitor run preserves the other matched CPU control", () => {
  const oldTrueform = fixture(0, [0.9, 0.9, 0.9]);
  const oldMeshlib = fixture(0, [1.1, 1.1, 1.1], "meshlib");
  const latest = fixture(1);
  const summary = summarize([oldTrueform, oldMeshlib, latest]);
  assert.deepEqual(summary.total, { pairs: 2, faster: 2, mixed: 0, incomplete: 0 });
  assert.equal(summary.counts.meshlib.faster, 1);
  assert.equal(summary.featureCount, 1);
});

test("incomplete newer triplets cannot borrow older statistics", () => {
  const latest = fixture(1);
  latest.comparisons.pop();
  assert.deepEqual(summarize([fixture(0), latest]).total,
    { pairs: 1, faster: 0, mixed: 0, incomplete: 1 });
});

test("invalid, withheld, nonpublishable, one-shot and GPU comparisons never pass", () => {
  for (const mutate of [
    row => { row.lanes[1].status = "measured-invalid"; },
    row => { row.lanes[0].publishable = false; },
    row => { row.comparisons.forEach(c => { c.classification = "withheld"; }); },
    row => { row.comparisons.forEach(c => { c.timing = "one_shot_ms"; }); },
    row => { row.lanes[0].role = "boolcompute-gpu"; },
  ]) {
    const row = fixture(0); mutate(row);
    assert.equal(summarize([row]).total.pairs, 0);
  }
});

test("summary respects campaign classification rather than imposing a new threshold", () => {
  const row = fixture(0, [1.01, 1.01, 1.01]);
  row.comparisons.forEach(c => { c.classification = "faster"; });
  assert.equal(summarize([row]).total.faster, 1);
  row.comparisons[2].classification = "parity";
  assert.equal(summarize([row]).total.mixed, 1);
});

test("selected gap table excludes superseded failures and shows each warm statistic", () => {
  const old = fixture(0, [0.9, 0.9, 0.9]);
  const latest = fixture(1, [1.1, 1.1, 0.9]);
  const cases = new Map([["feature", [old, latest]]]);
  const summary = summarizeCpuComparisons(cases);
  assert.equal(summary.selectedGaps.length, 1);
  assert.equal(summary.selectedGaps[0].caseId, "small");
  assert.equal(summary.selectedGaps[0].statistics.median.speedup_x, 1.1);
  assert.equal(summary.selectedGaps[0].statistics.p99.speedup_x, 0.9);
  const markdown = renderCpuComparisonSummary(cases).join("\n");
  assert.match(markdown, /Selected CPU gaps/);
  assert.match(markdown, /1\.10x faster \| 1\.10x faster \| 0\.90x slower/);
  assert.doesNotMatch(markdown, /0\.90x slower \| 0\.90x slower/);
});

test("missing warm statistics remain visible as incomplete selected gaps", () => {
  const row = fixture(0);
  row.comparisons.pop();
  const summary = summarize([row]);
  assert.equal(summary.selectedGaps.length, 1);
  assert.equal(summary.selectedGaps[0].statistics.p99, null);
  assert.match(renderCpuComparisonSummary(new Map([["feature", [row]]])).join("\n"),
    /2\.00x faster \| 2\.00x faster \| incomplete/);
});

test("ambiguous selections and duplicate statistics fail closed", () => {
  assert.throws(() => summarize([fixture(0), fixture(0)]), /ambiguous/);
  const row = fixture(0);
  row.comparisons.push(row.comparisons[0]);
  assert.throws(() => summarize([row]), /duplicate CPU warm statistic/);
});

test("parity-or-better is separate from strict faster and never borrows superseded statistics", () => {
  const old = fixture(0, [2,2,0.9]);
  const latest = fixture(1, [1.01,1.01,1.2]);
  const summary = summarize([old, latest]);
  assert.equal(summary.total.faster, 0);
  assert.equal(summary.total.mixed, 1);
  assert.equal(summary.parityOrBetter.trueform, 1);
  assert.equal(summary.parityOrBetterTotal, 1);
  assert.equal(summary.selectedGaps.length, 1, 'parity is still not a strict faster win');
  const markdown = renderCpuComparisonSummary(new Map([["feature", [old, latest]]])).join("\n");
  assert.match(markdown, /1\/1 selected pairs have all three warm statistics classified faster or parity/);
  assert.match(markdown, /does not establish statistical equivalence, stable performance across both run orders/);
});

test("one slower, unrecognized or incomplete statistic never qualifies for parity-or-better", () => {
  for (const classification of ["slower", "unknown"]) {
    const latest = fixture(1);
    latest.comparisons[2].classification = classification;
    assert.equal(summarize([fixture(0), latest]).parityOrBetterTotal, 0);
  }
  const latest = fixture(1);
  latest.comparisons.pop();
  assert.equal(summarize([fixture(0), latest]).parityOrBetterTotal, 0);
});

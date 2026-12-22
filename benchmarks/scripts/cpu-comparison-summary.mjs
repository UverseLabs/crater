// Summarize selected, matched case/run comparisons, never cross-run timings.
export const CPU_COMPETITORS = ["trueform", "meshlib", "manifold"];
const WARM_STATISTICS = ["median", "p95", "p99"];

export function summarizeCpuComparisons(casesByFeature) {
  const emptyCounts = () => Object.fromEntries(CPU_COMPETITORS.map(role => [role, {
    pairs: 0, faster: 0, mixed: 0, incomplete: 0,
  }]));
  const counts = emptyCounts();
  const displayed = emptyCounts();
  const selected = new Map();
  const superseded = new Map();
  const features = new Set();
  function record(count, statistics) {
    count.pairs += 1;
    if (!WARM_STATISTICS.every(statistic => statistics.has(statistic))) {
      count.incomplete += 1;
    } else if (WARM_STATISTICS.every(statistic => {
      const comparison = statistics.get(statistic);
      return comparison.classification === "faster";
    })) {
      count.faster += 1;
    } else {
      count.mixed += 1;
    }
  }
  function markSuperseded(benchmarkCase, role) {
    if (!superseded.has(benchmarkCase)) superseded.set(benchmarkCase, []);
    superseded.get(benchmarkCase).push(role);
  }
  for (const [featureId, cases] of casesByFeature) {
    for (const benchmarkCase of cases) {
      const lanes = new Map(benchmarkCase.lanes.map(lane => [lane.id, lane]));
      const pairs = new Map();
      for (const comparison of benchmarkCase.comparisons) {
        const candidate = lanes.get(comparison.candidate_lane_id);
        const baseline = lanes.get(comparison.baseline_lane_id);
        if (candidate?.role !== "boolcompute-cpu" || !CPU_COMPETITORS.includes(baseline?.role)
          || !candidate.publishable || !baseline.publishable
          || candidate.status !== "measured-valid" || baseline.status !== "measured-valid"
          || comparison.timing !== "warm_operation_ms" || comparison.classification === "withheld") continue;
        const key = JSON.stringify([candidate.id, baseline.id]);
        if (!pairs.has(key)) pairs.set(key, { role: baseline.role, statistics: new Map() });
        const pair = pairs.get(key);
        if (pair.statistics.has(comparison.statistic)) {
          throw new Error(`duplicate CPU warm statistic in ${featureId}/${benchmarkCase.id}: ${comparison.statistic}`);
        }
        pair.statistics.set(comparison.statistic, comparison);
      }
      for (const { role, statistics } of pairs.values()) {
        features.add(featureId);
        record(displayed[role], statistics);
        const key = JSON.stringify([featureId, benchmarkCase.id, role]);
        const previous = selected.get(key);
        if (previous && previous.benchmarkCase.selectionOrder === benchmarkCase.selectionOrder) {
          throw new Error(`ambiguous CPU comparison selection for ${featureId}/${benchmarkCase.id}/${role}`);
        }
        if (!previous || benchmarkCase.selectionOrder > previous.benchmarkCase.selectionOrder) {
          if (previous) markSuperseded(previous.benchmarkCase, role);
          selected.set(key, { featureId, role, statistics, benchmarkCase });
        } else {
          markSuperseded(benchmarkCase, role);
        }
      }
    }
  }
  const selectedGaps = [];
  const parityOrBetter = Object.fromEntries(CPU_COMPETITORS.map(role => [role, 0]));
  for (const { featureId, role, statistics, benchmarkCase } of selected.values()) {
    record(counts[role], statistics);
    if (WARM_STATISTICS.every(statistic =>
      ["faster", "parity"].includes(statistics.get(statistic)?.classification))) {
      parityOrBetter[role] += 1;
    }
    if (!WARM_STATISTICS.every(statistic => statistics.get(statistic)?.classification === "faster")) {
      selectedGaps.push({ featureId, caseId: benchmarkCase.id, role,
        statistics: Object.fromEntries(WARM_STATISTICS.map(statistic => [statistic,
          statistics.get(statistic) ?? null])) });
    }
  }
  selectedGaps.sort((left, right) => left.featureId.localeCompare(right.featureId)
    || left.caseId.localeCompare(right.caseId) || left.role.localeCompare(right.role));
  const sum = values => Object.values(values).reduce((total, count) => {
    for (const key of Object.keys(total)) total[key] += count[key];
    return total;
  }, { pairs: 0, faster: 0, mixed: 0, incomplete: 0 });
  return { counts, total: sum(counts), displayedTotal: sum(displayed), superseded,
    featureCount: features.size, selectedGaps, parityOrBetter,
    parityOrBetterTotal: Object.values(parityOrBetter).reduce((sum, count) => sum + count, 0) };
}

export function renderCpuComparisonSummary(casesByFeature) {
  const { counts, total, displayedTotal, featureCount, selectedGaps,
    parityOrBetterTotal } = summarizeCpuComparisons(casesByFeature);
  const names = { trueform: "Trueform", meshlib: "MeshLib", manifold: "Manifold" };
  const row = (name, count) => `| ${name} | ${count.pairs} | ${count.faster} | ${count.mixed} | ${count.incomplete} |`;
  const cell = value => String(value).replaceAll("|", "\\|").replaceAll("`", "\\`");
  const gapStatistic = comparison => comparison
    ? `${comparison.speedup_x.toFixed(2)}x ${comparison.classification}` : "incomplete";
  return [
    "## Selected CPU comparison totals", "",
    "Generated from the selected detailed comparisons below. For each feature/case/competitor, the last declared matched comparison supplies the CPU control and all three warm statistics together. Primary artifacts precede supplements in the evidence list. Selection follows declaration order, never the best timing; older duplicate comparisons remain visible but do not count again. These counts are neither completed features nor a current-HEAD rerun. A strict speed win requires median, p95 and p99 to be classified faster under that campaign's rules; one-shot is separate. Incomplete triplets never pass.", "",
    "| Competitor | Unique selected pairs | Faster on all three | Slower, parity or mixed | Incomplete |",
    "| --- | ---: | ---: | ---: | ---: |",
    ...CPU_COMPETITORS.map(role => row(names[role], counts[role])),
    row("Total", total), "",
    `For the CPU goal of parity or better, ${parityOrBetterTotal}/${total.pairs} selected pairs have all three warm statistics classified faster or parity. The other ${total.pairs - parityOrBetterTotal} have a slower, unrecognized or incomplete statistic. This uses each campaign's declared classification/parity band; it does not establish statistical equivalence, stable performance across both run orders, or full-feature completion. Strict faster counts above are unchanged by this additional view.`, "",
    `The detailed tables retain ${displayedTotal.pairs} matched case/run pairs: ${displayedTotal.faster} faster on all three warm statistics, ${displayedTotal.mixed} slower/parity/mixed, and ${displayedTotal.incomplete} incomplete. The ${displayedTotal.pairs - total.pairs} superseded pair(s) are historical context, not additional current-summary gaps or passes.`, "",
    `${featureCount} of 44 feature groups have at least one publishable CPU competitor comparison. This is coverage, not completion.`, "",
    "### Selected CPU gaps", "",
    "These are the latest declared matched pairs without a faster classification on all three warm statistics. A parity statistic remains a strict speed-win gap, not a failure of the parity-or-better classification above. Incomplete statistics never qualify; older superseded rows are excluded. Ratios are competitor / PhotonMesh within the same run.", "",
    "| Feature / case | Competitor | Median | p95 | p99 |",
    "| --- | --- | ---: | ---: | ---: |",
    ...selectedGaps.map(gap => `| \`${cell(gap.featureId)}\` / \`${cell(gap.caseId)}\` | ${names[gap.role]} | ${WARM_STATISTICS.map(statistic => gapStatistic(gap.statistics[statistic])).join(" | ")} |`),
    ...(selectedGaps.length ? [] : ["| None | — | — | — | — |"]),
    "",
  ];
}

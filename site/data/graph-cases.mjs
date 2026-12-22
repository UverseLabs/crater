const directory = "benchmarks/reports/runs/2026-11-18-windows-w19-prepared-graphs";
const summary = directory + "/paired-summary.json";
const cumulative = "benchmarks/reports/runs/2026-11-19-windows-prepared-graph-cumulative-af856a67";
const names = { meshlib: "MeshLib", trueform: "Trueform" };

export function buildGraphTables(load) {
  const records = load(summary);
  if (!Array.isArray(records) || records.length !== 16) throw new Error("Expected 16 prepared graph comparisons");
  const cells = new Map(records.map(cell => [[cell.op, cell.size, cell.copies].join("/"), cell]));
  const rows = [];
  for (const operation of ["Binary", "Self"]) {
    for (const tier of ["Small", "Medium", "Huge", "Giant"]) {
      for (const batch of [1, 10]) {
        const key = [operation.toLowerCase(), tier.toLowerCase(), batch].join("/");
        const cell = cells.get(key);
        if (!cell) throw new Error("Missing graph benchmark " + key);
        const { base, selected, meshlib, trueform } = cell.distributions;
        for (const result of [base, selected, meshlib, trueform]) {
          if (!(Number.isInteger(result.warm_n) && result.warm_n >= 2 && Number.isFinite(result.p50) && result.p50 > 0)) {
            throw new Error("Invalid graph benchmark samples for " + key);
          }
        }
        const fastest = meshlib.p50 <= trueform.p50 ? "meshlib" : "trueform";
        const previous = base.p50;
        const current = selected.p50;
        const rivalMs = cell.distributions[fastest].p50;
        if (fastest !== cell.fastest_exporter || previous / current !== cell.speedup ||
            rivalMs / current !== cell.peer_over_selected) {
          throw new Error("Inconsistent graph benchmark comparison for " + key);
        }
        const row = { label: operation + " · " + tier + " ×" + batch, previous, current, competitor: names[fastest], rivalMs };
        if (operation === "Self") {
          if (cell.same_multiplicity_peer !== "trueform") throw new Error("Missing one-copy curve comparison for " + key);
          row.detail = "Trueform returned one copy of each path in " + trueform.p50.toFixed(3) + " ms.";
        }
        rows.push(row);
      }
    }
  }
  const smallBinary = load(cumulative + "/summary.json");
  if (smallBinary.length !== 2) throw new Error("Expected two cumulative Small binary batches");
  for (const copies of [1, 10]) {
    const cell = smallBinary.find(c => c.operation === "binary" && c.size === "small" && c.copies === copies);
    if (!cell) throw new Error("Missing cumulative Small binary batch " + copies);
    const { base, "integrated-af856a67-prod": current, meshlib, trueform } = cell.runs;
    for (const { pooled } of [base, current, meshlib, trueform]) {
      if (!Number.isInteger(pooled.n) || pooled.n < 2 || !Number.isFinite(pooled.p50) || pooled.p50 <= 0) {
        throw new Error("Invalid cumulative Small binary measurements for batch " + copies);
      }
    }
    const fastest = meshlib.pooled.p50 <= trueform.pooled.p50 ? "meshlib" : "trueform";
    const row = rows.find(row => row.label === "Binary · Small ×" + copies);
    row.previous = base.pooled.p50;
    row.current = current.pooled.p50;
    row.competitor = names[fastest];
    row.rivalMs = cell.runs[fastest].pooled.p50;
  }
  return [{
    id: "graph-current",
    title: "Prepared binary and self-intersection graphs",
    caption: "Median time for one or ten complete CPU queries on prepared meshes. Each batch retained all results.",
    note: 'MeshLib returns each self-intersection path twice. Giant self ×10 had two warm samples per library on a shared host.',
    sources: [cumulative + "/README.md", cumulative + "/summary.json", directory + "/README.md", summary, "benchmarks/reports/runs/2026-11-18-windows-graph-inline-comparator/geometry.json"],
    rows,
  }];
}

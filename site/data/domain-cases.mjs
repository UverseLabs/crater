const directory = "benchmarks/reports/runs/2026-11-18-windows-domain-edge-directory";
const pooledPath = directory + "/pooled.json";
const outputsPath = directory + "/ordinary-outputs.json";
const sides = { Small: 6536, Medium: 87608, Huge: 1333480, Giant: 5288400 };

export function buildDomainTables(load) {
  const matrix = load(pooledPath);
  const { source_codes } = load(outputsPath);
  if (source_codes.candidate.source !== "96440d518accd92dfbde285f43c5a698ea2ca28e" ||
      source_codes.base.source !== "66490df70973d336a191e9dc227987fcb28135c7") {
    throw new Error("Unexpected measured revision for ordered domain labels");
  }
  const rows = [];
  for (const copies of [1, 10]) {
    for (const [size, sideCount] of Object.entries(sides)) {
      const matches = matrix.filter(m => m.size === size.toLowerCase() && m.copies === copies);
      if (matches.length !== 1) throw new Error("Expected one domain comparison for " + size + " ×" + copies);
      const [cell] = matches;
      const { base, head, tf16, tf32 } = cell.distributions;
      const peer = tf16.warm.p50 <= tf32.warm.p50 ? "tf16" : "tf32";
      const current = head.warm.p50;
      const previous = base.warm.p50;
      const rivalMs = cell.distributions[peer].warm.p50;
      if (cell.fastest_trueform !== peer || head.warm.n < 4 ||
          ![base, head, tf16, tf32].every(d => d.warm.n === head.warm.n && Number.isFinite(d.warm.p50) && d.warm.p50 > 0) ||
          cell.base_over_candidate !== previous / current || cell.candidate_over_trueform !== current / rivalMs) {
        throw new Error("Invalid ordered domain comparison for " + size + " ×" + copies);
      }
      rows.push({
        label: size + " ×" + copies,
        previous, current, competitor: "Trueform " + peer.slice(2) + " workers", rivalMs,
        detail: sideCount.toLocaleString("en-US") + " ordered sides per mesh · " +
                head.warm.n + " warm batch samples per implementation",
      });
    }
  }
  return [{
    id: "domains-current",
    title: "Ordered domain labels on the CPU",
    caption: "Median time for one or ten prepared meshes on a shared CPU. Crater used 32 workers. Each Trueform cell shows its faster worker count.",
    note: "Crater reproduced the released side labels in face order. Trueform’s labels matched after renumbering.",
    sources: [pooledPath, outputsPath, directory + "/README.md"],
    rows,
  }];
}

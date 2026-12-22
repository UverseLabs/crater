const directory = 'benchmarks/reports/runs/2026-11-18-windows-w19-remesh-relaxation';
const file = directory + '/public-observations.json';
const median = (values) => {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = sorted.length >> 1;
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
};

/** Both process orders of each implementation, pooled. */
export function buildRemeshTables(load) {
  const { reciprocalSourceModuleAndPeers: runs, sources } = load(file);
  const pooled = (shape, copies, implementation, source) => {
    const found = runs.filter((r) => r.shape === shape && r.copies === copies && r.implementation === implementation && (!source || r.source === source));
    if (found.length !== 2 || new Set(found.map((r) => r.order)).size !== 2) throw new Error(`Expected both orders of ${implementation} for remeshing ${shape} ×${copies}`);
    return median(found.flatMap((r) => r.warm_ms));
  };
  const rows = [['small', 1], ['small', 10], ['medium', 1]].map(([shape, copies]) => {
    const peers = ['Trueform', 'MeshLib'].map((name) => [name, pooled(shape, copies, name)]).sort((a, b) => a[1] - b[1]);
    return {
      label: `${shape[0].toUpperCase()}${shape.slice(1)} ×${copies}`,
      previous: pooled(shape, copies, 'Crater', sources.released.slice(0, 8)),
      current: pooled(shape, copies, 'Crater', sources.selected.slice(0, 8)),
      competitor: peers[0][0],
      rivalMs: peers[0][1],
    };
  });
  return [{
    id: 'remesh',
    title: 'Remeshing on the CPU',
    caption: 'Median time to remesh one or ten meshes to a given edge length, on a shared Windows machine with 16 threads for Crater.',
    note: 'Manifold has no such operation. The libraries return different triangles. Crater’s time includes the report and the source of every vertex and triangle. On the Small mesh its result stayed closer to the original surface than the other two at the points checked.',
    sources: [file, directory + '/README.md'],
    rows,
  }];
}

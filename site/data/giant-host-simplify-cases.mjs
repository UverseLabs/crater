const directory = 'benchmarks/reports/runs/2026-11-18-windows-w18-simplification-incidence/direct';
const file = directory + '/giant-ten-host.json';

export function buildGiantSimplificationTables(load) {
  const packet = load(file);
  const { input, holds, complete_host_warm_row: measured } = packet;
  if (holds.length !== 2 || input.independent_assets !== 10 || measured.unit !== 'ms per ten meshes') {
    throw new Error('Expected two measured Giant ten-mesh batches');
  }
  const first = holds.map(hold => hold.execution_order.filter(role => role !== 'seed').join('/'));
  if (first.join(',') !== 'trueform/host,host/trueform') throw new Error('Unexpected Giant simplification run order');
  const rows = holds.map((hold, index) => {
    const current = hold.complete_host.crater.warm_ms;
    const rivalMs = hold.complete_host.trueform.warm_ms;
    const seedMs = hold.resident_seed_only.warm_ms;
    if (![current, rivalMs, seedMs].every(value => Number.isFinite(value) && value > 0) ||
        current !== measured.crater[index] || rivalMs !== measured.trueform[index]) {
      throw new Error('Incomplete Giant simplification timing');
    }
    return {
      label: index === 0 ? 'Giant ×10 · Trueform before Crater' : 'Giant ×10 · Crater before Trueform',
      previous: null, current, rivalMs, competitor: packet.hardware.competitor,
    };
  });
  const faces = n => n.toLocaleString('en-US');
  return [{
    id: 'simplify-giant-host', title: 'GPU-seeded simplification of ten Giant meshes',
    caption: 'Elapsed milliseconds for one warm batch in each process order on an ' + packet.hardware.adapter +
      ' with ' + packet.hardware.host_threads + ' host threads. Ten prepared meshes of ' +
      faces(input.faces_per_input) + ' faces each were simplified sequentially to a target of ' +
      faces(input.target_faces_per_asset) + ' faces. All ten native results stayed in memory through the timer.',
    note: 'The GPU seeds edge priorities. The CPU performs the collapses and returns the mesh and provenance.',
    sources: [file, directory + '/README.md'],
    rows,
  }];
}

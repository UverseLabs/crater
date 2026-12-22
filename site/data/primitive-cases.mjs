const directory = 'benchmarks/reports/runs/2026-11-18-windows-w19-serial-sphere-finish';
const summaryPath = directory + '/summary.json';
const quietCpuPath = 'benchmarks/reports/runs/2026-11-29-windows-w34-sphere-quiet/measured-cells.json';
const deviceDirectory = 'benchmarks/reports/runs/2026-11-19-windows-w24-resident-uv-sphere';
const devicePath = deviceDirectory + '/results.json';

export function buildPrimitiveTables(load) {
  const packet = load(summaryPath);
  const devicePacket = load(devicePath);
  const quietCpu = load(quietCpuPath);
  if (quietCpu.originalTableID !== 'primitive-current' || quietCpu.rows.length !== 2 ||
      quietCpu.candidate !== '60b499368ca97b00edd3920609d311182da810a8') {
    throw Error('Unexpected Giant UV sphere constructor measurements');
  }
  if (packet.released !== 'afc6951caee94e81481d50a00a145b2ff5e56f3a' ||
      packet.candidate !== '14c915a5e1c0a56880f0261d52b37e70d41cfb69' || packet.timings.length !== 8) {
    throw Error('Unexpected UV sphere measurements');
  }
  const rows = [];
  if (devicePacket.metadata.source !== '71ca31d24eb0343fb8c89777a6d0c34281d60171' || devicePacket.rows.length !== 8) {
    throw Error('Unexpected completed GPU sphere measurements');
  }
  for (const size of ['small', 'medium', 'huge', 'giant']) {
    for (const copies of [1, 10]) {
      const cell = packet.timings.find(v => v.size === size && v.copies === copies);
      if (!cell || cell.orders.length !== 2) throw Error('Missing UV sphere comparison');
      for (const role of ['released', 'candidate', 'Trueform']) {
        const timing = cell[role];
        const n = cell.orders.reduce((sum, order) => sum + order.warm_sample_counts[role], 0);
        if (timing.n !== n || n < 2 || !Number.isFinite(timing.median) || timing.median <= 0) {
          throw Error('Invalid UV sphere timing');
        }
      }
      const device = devicePacket.rows.find(v => v.size === size && v.copies === copies);
      if (!device || device.visits !== 2) throw Error('Missing reciprocal GPU sphere measurements');
      for (const lane of [device.lanes.emit, device.lanes.gpu]) {
        if (!Number.isInteger(lane.samples) || lane.samples < 2 || lane.visit_medians_ms.length !== 2 || !(lane.warm_median_ms > 0) || !Number.isFinite(lane.warm_median_ms)) {
          throw Error('Invalid complete GPU sphere timing');
        }
      }
      const label = 'UV sphere · ' + size[0].toUpperCase() + size.slice(1) + ' ×' + copies;
      const trial = size === 'giant' ? quietCpu.rows.find(row => row.label === label) : null;
      if (size === 'giant' && (!trial || trial.competitor !== 'Trueform 0.9.17' ||
          ![trial.previous, trial.current, trial.rivalMs].every(ms => Number.isFinite(ms) && ms > 0))) {
        throw Error('Missing reciprocal Giant UV sphere host measurement');
      }
      rows.push({
        label,
        previous: trial?.previous ?? cell.released.median, current: trial?.current ?? cell.candidate.median,
        competitor: 'Trueform 0.9.17', rivalMs: trial?.rivalMs ?? cell.Trueform.median,
        emitMs: device.lanes.emit.warm_median_ms, residentMs: device.lanes.gpu.warm_median_ms, gpuSource: devicePath,
      });
    }
  }
  return [{
    id: 'primitive-current', title: 'Serial UV sphere construction',
    caption: 'Warm medians in milliseconds for one indexed sphere or ten independently allocated spheres. Each batch retained all outputs.',
    note: 'The lead compares the CPU and Trueform measurements. The GPU study timed fresh coordinate and index buffers through the device fence. GPU → CPU also downloaded the complete mesh and computed its fingerprint.',
    peerComparedWithCpuOnly: true,
    sources: [directory + '/README.md', summaryPath, deviceDirectory + '/README.md', devicePath, quietCpuPath], rows,
  }];
}

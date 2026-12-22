const directory = 'benchmarks/reports/runs/2026-11-18-windows-manifold-tolerance-simplification';
const dataFile = directory + '/public-cases.json';
const expected = [
  ['small', 480, 0],
  ['medium', 15200, -2],
  ['huge', 261632, 0],
  ['giant', 1325952, 40],
];

export function buildToleranceTables(load) {
  const data = load(dataFile);
  if (data.manifold_revision !== 'bf2a603432de12421a1267fce080ceca9bf25960' ||
      data.crater_revision !== '35190292e5e7832d7baded64c4fb325dc9772dbb' ||
      data.cases.length !== expected.length) {
    throw new Error('Unexpected tolerance simplification benchmark sources');
  }
  const rows = data.cases.map((cell, index) => {
    const [size, target, difference] = expected[index];
    const c = cell.quality.crater;
    const m = cell.quality.mf;
    const timed = [cell.x1, cell.x10];
    if (cell.size !== size || cell.target_faces !== target ||
        cell.manifold_faces !== target + difference || c.triangles !== target ||
        m.triangles !== cell.manifold_faces ||
        !timed.every(t => t.series === 2 && t.observations >= 2 &&
          [t.crater_ms, t.manifold_ms].every(value => Number.isFinite(value) && value > 0)) ||
        !(c.rms_source_to_output > 0 && c.rms_source_to_output < m.rms_source_to_output)) {
      throw new Error('Invalid matched or near-count comparison for ' + size);
    }
    const title = size[0].toUpperCase() + size.slice(1);
    const faces = n => n.toLocaleString('en-US');
    return {
      label: title + ' ×1',
      previous: null,
      current: cell.x1.crater_ms,
      competitor: 'Manifold 3.4.0',
      rivalMs: cell.x1.manifold_ms,
      detail: 'Faces returned: ' + faces(target) + ' Crater, ' + faces(cell.manifold_faces) +
        ' Manifold. Source-to-output RMS: ' + c.rms_source_to_output.toPrecision(3) +
        ' Crater, ' + m.rms_source_to_output.toPrecision(3) + ' Manifold.',
    };
  });
  return [{
    id: 'simplify-tolerance', title: 'Simplification at a calibrated tolerance',
    caption: 'Warm median milliseconds per CPU call on a shared Windows host. Crater requested half the input faces. Manifold used a separately calibrated geometric tolerance. Timings start with prepared native inputs and end with owned native outputs. Mesh export follows the clock.',
    note: 'Medium and Giant reached slightly different face counts.',
    sources: [directory + '/README.md', dataFile],
    rows,
  }];
}

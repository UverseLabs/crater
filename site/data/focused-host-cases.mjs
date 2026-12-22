const coldResults = 'benchmarks/reports/runs/2026-11-18-windows-cold-boolean-ordering';
const simplifyResults = 'benchmarks/reports/runs/2026-11-18-windows-w18-simplification-incidence/direct';

function positive(value, description) {
  if (!Number.isFinite(value) || value <= 0) throw new Error(`Invalid timing for ${description}`);
  return value;
}

function balancedGiantRuns(data) {
  if (data.parent !== '119bb941b0b24b4d83d10cd1d1a9d4b21de6a7fa' ||
      data.source !== 'b9597fea0ca5de7a058121f4b3b0a20106fd83d9' ||
      data.visits.length !== 2) {
    throw new Error('Unexpected balanced Giant Difference source');
  }
  const roles = {};
  const names = { base: 'previous', cumulative: 'crater', meshlib: 'meshlib', trueform: 'trueform', manifold: 'manifold' };
  for (const [role, name] of Object.entries(names)) {
    const { cold_by_visit, moving_pooled_median } = data.results[role];
    if (cold_by_visit.length !== 2) throw new Error('Missing first call for ' + role);
    const [a, b] = cold_by_visit.map(ms => positive(ms, role));
    roles[name] = { first_ms: (a + b) / 2, moving_ms: positive(moving_pooled_median, role) };
  }
  return { full_runs: 2, moving_observations_per_engine: 16, roles };
}

function booleanTable(load) {
  const main = `${coldResults}/shared-latencies.json`;
  const extra = `${coldResults}/shared-extra-latencies.json`;
  const summary = load(main).rows.filter(row => row.lane === 'flat');
  const extended = load(extra).rows;
  const directory = 'benchmarks/reports/runs/2026-11-19-windows-flat-difference-peers';
  const file = directory + '/comparison.json';
  const measured = load(file).cases;
  const balancedDirectory = 'benchmarks/reports/runs/2026-11-19-windows-integrated-giant-difference';
  const balancedFile = balancedDirectory + '/complete.json';
  const balanced = balancedGiantRuns(load(balancedFile));
  const cases = [
    ['Small, 960 / 960 faces', extended, 'small-dense'],
    ['Medium, 30,400 / 30,400 faces', summary, 'medium-fixed'],
    ['Huge, 523,264 / 523,264 faces', summary, 'huge-dense'],
    ['Giant, 2,651,904 / 30,400 faces', extended, 'giant-fixed'],
    ['Giant, 2,651,904 / 2,651,904 faces', extended, 'giant-dense'],
  ];
  const rows = [];
  for (const [pair, records, key] of cases) {
    const historical = records.filter(row => (row.input_case ?? row.scale) === key && row.variant === 'latest');
    if (historical.length !== 1) throw new Error(`Expected one previous Crater timing for ${key}`);
    const sample = key === 'giant-dense' ? balanced : measured[key];
    if (sample.full_runs !== 2 || sample.moving_observations_per_engine !== 16) throw new Error(`Incomplete reciprocal runs for ${key}`);
    const moving = records === summary ? 'moving' : 'eight_moving_poses';
    for (const [phase, field, previousField] of [['first call', 'first_ms', 'cold'], ['moving', 'moving_ms', moving]]) {
      const peers = ['MeshLib', 'Trueform', 'Manifold'].map(name => ({
        name, ms: positive(sample.roles[name.toLowerCase()][field], `${key} / ${phase} / ${name}`),
      }));
      const fastest = peers.reduce((a, b) => a.ms <= b.ms ? a : b);
      rows.push({
        label: `${pair}, ${phase}`,
        previous: sample === balanced ? positive(sample.roles.previous[field], key) : positive(historical[0][previousField].median_ns, key) / 1e6,
        current: positive(sample.roles.crater[field], `${key} / ${phase} / Crater`),
        competitor: fastest.name, rivalMs: fastest.ms,
      });
    }
  }
  return {
    id: 'booleans', title: 'CPU mesh Difference',
    caption: 'One pair of indexed meshes per call. The first call includes both imports, the solve and a flat host mesh. Moving calls use retained operands and return the same kind of mesh.',
    note: 'Shared host. Median of two first calls or 16 moving poses. The equal-size Giant pair includes a same-visit baseline.',
    sources: [file, directory + '/method.json', main, extra, balancedFile, balancedDirectory + '/visit-0.json', balancedDirectory + '/visit-1.json'], rows,
  };
}

function simplifyTable(load) {
  const file = `${simplifyResults}/summary.json`;
  const groups = load(file).groups;
  const rows = [];
  for (const size of ['Small', 'Medium', 'Huge', 'Giant']) {
    for (const copies of [1, 10]) {
      const samples = groups.filter(group => group.scale === size.toLowerCase() && group.copies === copies);
      const cpu = samples.find(group => group.lane === 'cpu');
      const peers = samples.filter(group => group.lane === 'ml' || group.lane === 'tf');
      if (!cpu || !peers.length) throw new Error(`Missing complete CPU comparison for ${size} ×${copies}`);
      for (const entry of [cpu, ...peers]) positive(entry.median_ms, `${entry.lane} / ${size} ×${copies}`);
      const fastest = peers.reduce((best, row) => row.median_ms < best.median_ms ? row : best);
      rows.push({
        label: `${size} ×${copies}`, previous: null, previousStatus: 'Unmeasured',
        current: cpu.median_ms, competitor: fastest.lane === 'ml' ? 'MeshLib' : 'Trueform',
        rivalMs: fastest.median_ms, detail: `${cpu.warm_samples} warm Crater observations`,
      });
    }
  }
  return {
    id: 'simplify', title: 'Default greedy simplification to half the faces',
    caption: 'Warm CPU median with native inputs prepared. Each batch retains every returned mesh. Crater includes the collapse history and source mappings.',
    note: 'Shared host. Only Trueform was timed at Huge and Giant.',
    sources: [file, `${simplifyResults}/README.md`, 'benchmarks/reports/SIMPLIFY_GREEDY_INCIDENCE_W18.md'], rows,
  };
}

function plyImportTable(load) {
  const directory = 'benchmarks/reports/runs/2026-11-18-windows-w19-ply-preflight';
  const file = `${directory}/summary.json`;
  const samples = load(file).rows;
  const rows = [];
  for (const size of ['Small', 'Medium', 'Huge', 'Giant']) {
    for (const copies of [1, 10]) {
      const matches = samples.filter(row => row.size === size.toLowerCase() && row.copies === copies);
      if (matches.length !== 1) throw new Error(`Expected one PLY import result for ${size} ×${copies}`);
      const { base, head, meshlib, triangles } = matches[0];
      const label = `${size} ×${copies}`;
      rows.push({
        label, previous: positive(base.median, label), current: positive(head.median, label),
        competitor: 'MeshLib', rivalMs: positive(meshlib.median, label),
        detail: `${triangles.toLocaleString('en-US')} triangles per mesh`,
      });
    }
  }
  return {
    id: 'ply-import', title: 'Binary PLY import on the CPU',
    caption: 'Median time to read one or ten files from a warm filesystem cache and return all meshes in host memory.',
    note: 'Crater also returns topology and provenance.',
    sources: [file, `${directory}/README.md`], rows,
  };
}

function objImportTable(load) {
  const directory = 'benchmarks/reports/runs/2026-11-18-windows-w19-grouped-obj-prefix';
  const file = directory + '/summary.json';
  const { full_file: timings } = load(file);
  const rows = [];
  for (const input of ['Small', 'Medium', 'Huge', 'Giant', 'Lion']) {
    for (const copies of [1, 10]) {
      const label = input + ' ×' + copies;
      const row = timings[input.toLowerCase() + '-' + copies];
      rows.push({
        label, previous: positive(row.base.warm_p50, label), current: positive(row.prefix.warm_p50, label),
        rivalMs: positive(row.trueform.warm_p50, label), competitor: 'Trueform',
      });
    }
  }
  return {
    id: 'obj-import', title: 'OBJ import on the CPU',
    caption: 'Median time to read one or ten OBJ files and return the meshes in host memory.',
    note: 'Shared Windows host. The ten-file Giant and Lion rankings reversed between run orders.',
    sources: [file, directory + '/README.md'], rows,
  };
}

export function buildFocusedHostTables(load) {
  return [booleanTable(load), simplifyTable(load), plyImportTable(load), objImportTable(load)];
}

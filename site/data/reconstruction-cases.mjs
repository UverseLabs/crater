const directory = 'benchmarks/reports/runs/2026-11-18-windows-w19-reconstruction-traversal';
const summaries = directory + '/complete-call-summary.json';
const release = directory + '/release.json';
const previousCases = 'benchmarks/reports/runs/2026-11-18-windows-w18-reconstruction-allocation-order/public-cases.json';
const integer = value => value.toLocaleString('en-US');
const time = value => value.toLocaleString('en-US', { maximumSignificantDigits: 4 });

export function buildReconstructionTables(load) {
  const source = load(release);
  const runs = load(summaries);
  const cases = load(previousCases).cases;
  if (source.base !== 'f4a9299e2f077f39e35026f289266ea29e4199e3' ||
      source.production !== '82ea91023f6f36b23cafe835bc237d85c8c241be' || cases.length !== 8) {
    throw new Error('Unexpected reconstruction measurement source');
  }
  const currentStudy = 'benchmarks/reports/runs/2026-12-09-windows-reconstruction-post-c82/';
  const rows = cases.map(({ fixture, copies, grid_resolution, candidate: original }) => {
    const measured = runs.filter(r => r.size === fixture && r.copies === copies);
    const run = (library, mode) => measured.find(r => r.library === library && r.mode === mode);
    const current = run('fixed', 'one-shot');
    const previous = run('base', 'one-shot');
    const fusion = run('meshlib', 'fusion');
    const local = run('meshlib', 'local');
    const limit = original.status === 'work_limit';
    if (!current || fusion?.outcome !== 'mesh' || (limit
      ? current.outcome !== `error WorkLimitExceeded { consumed: ${original.consumed}, limit: ${original.limit} }` || current.median_ms !== null
      : previous?.outcome !== 'mesh' || current.outcome !== 'mesh' ||
        current.faces_per_cloud !== previous.faces_per_cloud || local?.outcome !== 'mesh')) {
      throw new Error('Incomplete reconstruction comparison for ' + fixture);
    }
    const clocks = fixture === 'medium' && copies === 1;
    let previousMs = previous?.median_ms ?? null;
    let currentMs = current.median_ms;
    let fusionMs = fusion.median_ms;
    let localMs = local?.median_ms;
    if (clocks) {
      const study = load(currentStudy + 'summary.json');
      const measured = study.measured_row;
      if (limit || measured.public_api !== 'reconstruct_oriented_point_cloud' ||
          measured.peer !== 'MeshLib pointsToMeshFusion' || measured.case !== 'Reconstruction Medium ×1') {
        throw new Error('Unexpected Medium ×1 reconstruction result');
      }
      previousMs = measured.published_ms;
      currentMs = measured.candidate_ms;
      fusionMs = measured.peer_ms;
      localMs = study.separate_control.ms;
    }
    const details = limit
      ? [`Crater reached ${integer(original.consumed)} visits against a limit of ${integer(original.limit)} on the first cloud.`]
      : [`Grid ${grid_resolution}³. Crater returned ${integer(current.faces_per_cloud)} triangles per cloud and MeshLib fusion returned ${integer(fusion.faces_per_cloud)}.`];
    if (local) {
      details.push(`MeshLib local triangulation took ${time(localMs)} ms for ${integer(local.faces_per_cloud)} triangles per cloud.`);
    }
    if (!clocks && current.n_warm === 2) details.push('Two warm Crater batches per build.');
    return {
      label: fixture[0].toUpperCase() + fixture.slice(1) + ' ×' + copies,
      previous: previousMs, current: currentMs,
      ...(limit ? { previousStatus: 'Visit limit', currentStatus: 'Visit limit' } : {}),
      competitor: 'MeshLib fusion', rivalMs: fusionMs, detail: details.join(' '),
    };
  });
  return [{
    id: 'reconstruction-current', title: 'Reconstructing oriented point clouds',
    caption: 'Warm CPU medians in milliseconds on a shared Windows host. Each timed Crater call includes preparation. Successful ×10 batches retain all ten output meshes and their source provenance until the clock stops.',
    note: 'MeshLib uses different fusion weights and extraction. Its local triangulation left an open boundary on Medium.',
    sources: [directory + '/README.md', release, summaries, previousCases,
      'benchmarks/reports/runs/2026-11-29-windows-reconstruction-grid-search/quiet-medium-1.md',
      'benchmarks/reports/runs/2026-12-01-windows-registered-reconstruction/medium-one.json',
      currentStudy + 'primary.md', currentStudy + 'summary.json'], rows,
  }];
}

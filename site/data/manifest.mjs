// What the site shows, and where every number on it comes from.
//
// This file holds words and *locators*, never measured numbers. A locator
// names a benchmark document, the table inside it and the cell to read;
// `npm run data` (scripts/build-data.mjs) resolves every locator against the
// repository and writes src/data/crater.json, which the pages render from.
// When a benchmark document is re-measured, rerun the script: the numbers,
// dates, comparison rows and recommendations follow. When a document is
// restructured so a locator no longer matches, the script stops and names
// the locator, the file and what it looked for.
//
// Locator fields (see scripts/lib/mdtables.mjs):
//   section  text or regex one heading above the table must contain
//   table    header text the table must have (in addition to col/where)
//   row      first cell of the row; "Small x1" matches "Small ×1" but not "Small x10"
//   where    { header: cell } extra row conditions
//   rowCol   header of the column `row` is matched in (default the first)
//   col      header text (substring, case-insensitive) or regex; an array
//            lists fallbacks for empty cells
//   n        which number inside the cell (0 = first), 'max', or a list
//            of indices whose mean is taken ([0, 1]: two lane orders)
//   nth      which matching table (default the first)
// A `text` locator reads a capture group from a file instead: { file, text: /re/ }.
// Lanes and competitors take it too, with `text: (size) => /re/` per size,
// for same-hold references a doc prints in prose. Competitors, like lanes,
// may list locators scoped by `sizes`.

export const SIZES = ['Small', 'Medium', 'Huge', 'Giant'];

/** The three libraries every operation is compared with. No others are added. */
export const COMPETITORS = ['Trueform', 'MeshLib', 'Manifold'];

/**
 * A competitor's status for a feature where the feature's own `competitors`
 * holds no locator for it (a feature's own entry wins over this table):
 *
 *   'n/a'           it has no such operation. This is final and is printed
 *                   ("Trueform, MeshLib and Manifold have no such
 *                   operation"), so it needs a basis: a repository document
 *                   that says so, or a public API that plainly has nothing
 *                   comparable. The basis is the comment on the line.
 *   'not measured'  it offers something comparable, or nothing establishes
 *                   that it does not. These are open gaps: a later coverage
 *                   round measures them on the current fixtures, and the
 *                   locator then replaces the status in the feature.
 *
 * Manifold's public API (the basis where a line says "API"): Booleans, hull,
 * Minkowski sum, Refine and smoothing-by-tangents, Slice and SplitByPlane,
 * LevelSet, Simplify, Decompose and Compose, volume and surface area,
 * normals and curvature, MinGap, RayCast (MANIFOLD_SPATIAL_QUERY_CAPABILITY.md),
 * primitives and 2D cross-sections. It has no point clouds, registration,
 * geodesics, segmentation, sampling, distance grids, repair or adjacency API.
 * Trueform and MeshLib 'n/a' entries in the features follow the notes of the
 * feature's own benchmark document.
 */
export const competitorStatus = {
  cleanup: { Manifold: 'not measured' }, // its mesh import merges vertices; a comparable weld exists
  segmentation: { Manifold: 'n/a' }, // API: no segmentation
  geodesic: { Manifold: 'n/a' }, // API: no geodesics
  distance: { Manifold: 'n/a' }, // API: no distance grid of a mesh
  orientation: { Manifold: 'n/a' }, // API: accepts oriented manifolds only, orients nothing
  slice: { Manifold: 'not measured' }, // Manifold::Slice
  levelset: { Manifold: 'not measured' }, // Manifold::LevelSet
  crease: { Manifold: 'n/a' }, // API: no feature-edge extraction
  adjacency: { Manifold: 'n/a' }, // API: no adjacency queries
  components: { Manifold: 'not measured' }, // Manifold::Decompose
  sampling: { Manifold: 'n/a' }, // API: no surface sampling
  icp: { Manifold: 'n/a' }, // FEATURE_COMPETITOR_MATRIX.md: unsupported-by-library (no rigid-fit API)
  icpplane: { Manifold: 'n/a' }, // as icp
  collision: { Manifold: 'n/a' }, // API: no triangle-pair collision output
  offset: { Manifold: 'n/a' }, // API: no surface offset with an embedding check (2D cross-sections only)
  closest: { Manifold: 'n/a' }, // MANIFOLD_SPATIAL_QUERY_CAPABILITY.md: RayCast only, no closest point
  rays: { Manifold: 'not measured' }, // Manifold::RayCast (MANIFOLD_SPATIAL_QUERY_CAPABILITY.md)
  signed: { Manifold: 'n/a' }, // as closest: no distance query
  refit: { Manifold: 'not measured' }, // WarpBatch + RayCast is plausible (MANIFOLD_SPATIAL_QUERY_CAPABILITY.md)
  knn: { Manifold: 'n/a' }, // API: no point clouds
  normals: { Manifold: 'n/a' }, // point-cloud normals: no point clouds
  meshops: { Manifold: 'n/a' }, // COMPETITOR_COVERAGE_W15_POINTS.md: Compose is deprecated and forwards to BatchBoolean(Add), a union, not a concatenation
  smoothing: { Manifold: 'n/a' }, // COMPETITOR_COVERAGE_W15_SURFACE.md: SmoothOut and SmoothByNormals build tangents for refinement; nothing moves the vertices
  curvature: { Manifold: 'not measured' }, // Manifold::CalculateCurvature
  angledefects: { Manifold: 'not measured' }, // Gaussian curvature of CalculateCurvature
  measure: { Manifold: 'not measured' }, // volume and surface area
  repair: { Manifold: 'n/a' }, // API: rejects non-manifold input, repairs nothing
  voxels: { Manifold: 'n/a' }, // API: no point clouds
  duplicates: { Manifold: 'n/a' }, // API: no point clouds
  outliers: { Manifold: 'n/a' }, // API: no point clouds
  hull: { Manifold: 'not measured' }, // Manifold::Hull
  simplify: { Manifold: 'not measured' }, // Manifold::Simplify
  fidelity: { Manifold: 'n/a' }, // API: MinGap only, no Chamfer or Hausdorff measure
  split: { Manifold: 'not measured' }, // Manifold::SplitByPlane
  similarity: { Manifold: 'n/a' }, // FEATURE_COMPETITOR_MATRIX.md: unsupported-by-library (no similarity-fit API)
  deformation: { Manifold: 'n/a' }, // API: no deformation solver
  radius: { Manifold: 'n/a' }, // API: no point clouds
  neighbourhoods: { Manifold: 'n/a' }, // API: no neighbourhood queries
};

// The 5x scorecard's section 4 holds the quiet-host re-measure of
// 2026-11-09 (CPU-load gate before every hold). Where it re-timed a cell,
// the site prefers it over the earlier loaded hold.
const SCORECARD = 'benchmarks/reports/GPU_5X_SCORECARD_2026-11-08.md';

// Wave 15 competitor coverage (2026-11-15 and 2026-11-16): Crater's three
// lanes (origin/dev 06097e14) and every competitor that offers the operation,
// interleaved in the same lock holds on the screens' fixtures, x1 at every
// size. A feature that takes a competitor from these documents takes its
// lanes from the same table. Busy holds: ratios inside a cell compare,
// absolute times are not quiet-host values.
const W15_POINTS = 'benchmarks/reports/COMPETITOR_COVERAGE_W15_POINTS.md';
const W15_SURFACE = 'benchmarks/reports/COMPETITOR_COVERAGE_W15_SURFACE.md';
const W15_QUERIES = 'benchmarks/reports/COMPETITOR_COVERAGE_W15_QUERIES.md';
const W15_PROCESSING = 'benchmarks/reports/COMPETITOR_COVERAGE_W15_PROCESSING.md';
// POINTS: a feature section's per-size table (rows "Small x1"), the one with
// the "fastest competitor / gpu-cpu" column.
const w15pt = (section, col, more = {}) => ({ file: W15_POINTS, section, table: /^fastest competitor \/ gpu-cpu$/, col, ...more });
// SURFACE: the "<operation>: medians (ms)" tables (rows "Small x1").
const w15s = (section, col, more = {}) => ({ file: W15_SURFACE, section, col, ...more });
const originalCrease = (section, col) => [
  {
    file: 'benchmarks/reports/runs/2026-11-29-windows-w38-crease-release/primary.md',
    sizes: ['Small'], row: size => `${size} x1`, section, col,
  },
  {
    file: 'benchmarks/reports/runs/2026-11-29-windows-w38-crease-medium/primary.md',
    sizes: ['Medium'], row: size => `${size} x1`, section, col,
  },
  w15s(section, col),
];
// QUERIES: a feature section's medians table, the one with the lead column
// (rows are bare size names). `nth` picks the second such table of a section.
const w15q = (section, col, more = {}) => ({ file: W15_QUERIES, section, table: /^crater gpu-cpu lead$/, row: (s) => s, col, ...more });
// PROCESSING: a feature section's site table (rows are bare size names). A
// competitor cell is the faster of its valid variants in that hold; columns
// marked "(info)", "(wrong result)" or "(rejected)" are never read.
const w15p = (section, col, more = {}) => ({ file: W15_PROCESSING, section, table: /^fastest competitor \/ gpu-cpu$/, row: (s) => s, col, ...more });
// Harmonic deformation, wave 16 coverage: the site table's Huge row (rows
// "Huge (1024 cap / 1175)"), the converged lanes and MeshLib `fresh`.
const smallHarmonic = col => ({
  file: 'benchmarks/reports/runs/2026-11-19-windows-w31-cumulative-native-harmonic/primary.md',
  section: /^single-copy solve/, row: 'Small', sizes: ['Small'], col,
});
const defW16 = (col) => ({ file: 'benchmarks/reports/COMPETITOR_COVERAGE_W16.md', section: /^harmonic deformation$/, table: /^lead, converged gpu-cpu$/, row: /^huge \(/, col, sizes: ['Huge'] });
const w15Lanes = (at, section, cols = [/^cpu-only$/, /^gpu-cpu$/, /^gpu-only$/]) => ({ cpu: at(section, cols[0]), emit: at(section, cols[1]), resident: at(section, cols[2]) });
const measuredCurvature = col => ({
  file: 'benchmarks/reports/runs/2026-11-29-windows-original-curvature/curvature-primary.md',
  sizes: ['Small', 'Medium'], row: size => size, col,
});
const currentNativeMediumAngleDefects = col => ({
  file: 'benchmarks/reports/runs/2026-12-02-windows-c51-angle-defects/primary.md',
  sizes: ['Medium'], row: 'Medium x1', col,
});
const mediumAngleDefects = col => ({
  file: 'benchmarks/reports/runs/2026-11-29-windows-original-curvature/angle-medium-primary.md',
  sizes: ['Medium'], row: 'Medium', col,
});
const smallAngleDefects = col => ({
  file: 'benchmarks/reports/runs/2026-11-29-windows-original-curvature/primary.md',
  sizes: ['Small'], row: 'Small', col,
});
const mediumAdjacency = col => ({
  file: 'benchmarks/reports/runs/2026-11-19-windows-owned-adjacency/primary.md',
  row: 'Medium', sizes: ['Medium'], col,
});
const currentDuplicateLane = col => ({
  file: 'benchmarks/reports/runs/2026-12-09-windows-w75-current-duplicate-consolidation/README.md',
  sizes: ["Small", "Medium", "Huge", "Giant"], row: size => size, col,
});
const mediumDuplicates = col => ({
  file: 'benchmarks/reports/runs/2026-11-19-windows-w32-duplicate-measurements/primary.md',
  row: 'Medium x1', sizes: ['Medium'], col,
});
const sourceOrderedVoxel = col => [
  { file: 'benchmarks/reports/runs/2026-12-01-windows-w45-cumulative-voxel/primary-small.md', sizes: ['Small'], row: 'Small', col },
  { file: 'benchmarks/reports/runs/2026-12-02-windows-dense-voxel-original/primary-medium.md', sizes: ['Medium'], row: 'Medium', col },
];
const voxelPrimary = (col) => ({
  file: 'benchmarks/reports/runs/2026-11-19-windows-w24-voxel-primary/README.md',
  section: /^complete prepared operations/, sizes: ['Small', 'Medium'], col,
});
const splitMeasuredSizes = ['Small', 'Medium', 'Huge', 'Giant'];
const splitCompleted = (col) => ({
  file: 'benchmarks/reports/runs/2026-11-19-windows-resident-plane-split/primary.md',
  section: /^complete plane splits/, sizes: splitMeasuredSizes, row: (size) => size, col,
});
// The earlier MeshOps campaign supplies peer timings and fixture sizes.
const MESH_OPS = 'benchmarks/reports/GPU_MESH_OPS_THREE_LANES.md';
const MESH_OPS_LANES = 'benchmarks/reports/runs/2026-11-16-windows-w15-meshops/lanes.md';
const meshOpsExact = (op) => {
  const lane = { cpu: 'cpu-only', emit: 'gpu-cpu', resident: 'gpu-only' };
  const lib = { Trueform: 'tf', MeshLib: 'ml', Manifold: 'mf' };
  return {
    file: 'benchmarks/reports/runs/2026-11-16-windows-w15-meshops/results.json',
    lane: (size, k) => ['screens', 'new', 'pos', size.toLowerCase(), 'ops', op, 'lanes', lane[k], 'median_ms'],
    competitor: (size, name) => ['competitors', lib[name], op, size.toLowerCase(), 'median_ms'],
  };
};
const canonicalMinkowski = col => ({
  file: 'benchmarks/reports/runs/2026-11-19-windows-canonical-prepared-minkowski/README.md',
  sizes: ['Small', 'Medium', 'Huge'], row: size => size, col,
});
const SUBSET_RUN = 'benchmarks/reports/runs/2026-11-19-windows-ordered-compact-subset';
const subsetCell = col => ({ file: `${SUBSET_RUN}/README.md`, rowCol: /^fixture$/, row: size => size, where: { copies: /^1$/ }, col });
const subsetExact = (size, actor) => ({
  file: `${SUBSET_RUN}/summary.json`,
  path: [2 * ['Small', 'Medium', 'Huge', 'Giant'].indexOf(size), 'outcomes', actor, 'warm_ms', 'median'],
});
const meshOpsRival = (operation, col) => ({ file: MESH_OPS_LANES, section: /^positions and triangles only/, rowCol: /^size$/, row: (s) => `${s} x1`, where: { operation }, col });
// QUERIES, first-hit rays re-measured on 2026-11-16 with the one-submission
// emit (rows are bare size names; a cell is "sb2 (sb1)", n 0 reads sb2).
const sourceRays = col => ({ file: 'benchmarks/reports/runs/2026-12-02-windows-first-hit-rays/primary.md', sourceRevision: '755b9a696188f96804eba2903b799e0ce234cd0a', sizes: ['Small', 'Medium'], row: size => size, col });
const RAYS_REMEASURE = (col, more = {}) => ({ file: W15_QUERIES, section: /^re-measured with the one-submission emit/, row: (s) => s, col, ...more });
// Wave 15 host route for small meshes (GPU_HOST_ROUTE_SMALL_W15.md): at most
// 4,096 triangles, the gpu-cpu lane of adjacency and components computes on
// the CPU. The doc's table holds the head gpu-cpu lane, MeshLib and
// Manifold; its raw table (same hold) the head cpu-only and gpu-only lanes.
const HOST_ROUTE = 'benchmarks/reports/GPU_HOST_ROUTE_SMALL_W15.md';
const HOST_ROUTE_AB = 'benchmarks/reports/runs/2026-11-16-windows-w15-host-route-small/ab/table.md';
const componentsSmall = (col) => ({ file: 'benchmarks/reports/runs/2026-11-19-windows-w20-component-prefix-fallback/small-x1.md', row: 'Small', col, sizes: ['Small'] });
const hostRoute = (feature, col) => ({ file: HOST_ROUTE, row: feature, where: { size: /^small$/ }, col, sizes: ['Small'] });
// Convex hull, CPU_CONVEX_HULL_SCREEN.md section 8, final hold `devab-r4`:
// one lane's "Branch ms" or the hold's MeshLib cell, Medium x1 only.
const hostRouteLane = (feature, lane) => ({ file: HOST_ROUTE_AB, row: feature, where: { size: /^small$/, lane: new RegExp(`^head ${lane}$`) }, col: /^median$/, sizes: ['Small'] });
// Segmentation, wave 15 "the CPU lane" (GPU_SEGMENTATION_SCREEN.md). The
// Giant Crater rows follow a blank line in the doc, outside the parsed
// table, so every lane is read from the prose with a section-anchored
// pattern: the "med / p95" cell of the row `| <Size> | <lane> | new |`.
const SEG = 'benchmarks/reports/GPU_SEGMENTATION_SCREEN.md';
const segLane = (lane) => ({
  file: SEG,
  text: (s) => new RegExp(`## 2026-11-16 \\(wave 15\\): the CPU lane[\\s\\S]*?\\n\\| ${s} \\| ${lane} \\| (?:\\*\\*)?new(?:\\*\\*)? \\| [\\d.]+ \\| (?:\\*\\*)?([\\d.]+) /`),
});
// MeshLib 3.2.0.29 in the same section: the seg-ab table row ("Small
// (960)") and the seg-p6check hold quoted in prose (where the CPU partition
// rows come from); the site takes the faster of the two.
const SEG_ML_AB = { file: SEG, text: (s) => new RegExp(`## 2026-11-16 \\(wave 15\\): the CPU lane[\\s\\S]*?\\n\\| ${s} \\([\\d,]+\\) \\| MeshLib 3\\.2\\.0\\.29 \\| [^|]* \\| [\\d.]+ \\| ([\\d.]+) /`) };
const SEG_ML_P6 = { file: SEG, text: (s) => new RegExp(`MeshLib runs in the same hold:[\\s\\S]*?${s} ([\\d.]+)`) };
// Segmentation, wave 16 ("2026-11-17 (wave 16): gpu-cpu host route for small
// meshes; the CPU lanes re-measured"): the "Unseeded x1, same holds" table,
// rows "<Size> x1", the head's rows ("new"; GPU -> CPU at Small takes its
// default CPU route) and MeshLib 3.2.0.29 in the same holds.
const SEG16 = /^2026-11-17 \(wave 16\): gpu-cpu host route/;
const segLane16 = (lane, build = /^new/) => ({ file: SEG, section: SEG16, row: (s) => `${s} x1`, where: { lane, ...(build ? { build } : {}) }, col: /^med \/ p95/ });
// Level sets, wave 15 "CPU lane: parallel slabs" (GPU_LEVEL_SET_SCREEN.md):
// the three-lane summary table (rows are bare size names) and the MeshLib
// medians of the GPU lanes' `ls-ab` holds, quoted in prose.
const LS = 'benchmarks/reports/GPU_LEVEL_SET_SCREEN.md';
const lsLane = (col) => ({ file: LS, section: /^cpu lane: parallel slabs/, table: /^meshlib 3\.2\.0\.29$/, row: (s) => s, col });
// Level sets, wave 16 ("CPU lane: cell-ownership lattice and block
// skipping; gpu-cpu host route"): the "x1, same holds" table (rows "<Size>
// x1"; the x10 table that follows has the same columns, so `nth: 0`), the
// head's rows ("new"; GPU -> CPU on its default route) and MeshLib 3.2.0.29.
const lsLane16 = (lane, build) => ({ file: LS, section: /^cpu lane: cell-ownership lattice/, nth: 0, row: (s) => `${s} x1`, where: { lane, ...(build ? { build } : {}) }, col: /^med \/ p95/ });
const lsLane16x10 = (lane, build, more = {}) => ({ ...lsLane16(lane, build), row: 'Giant x10', nth: 1, ...more });
const LS_ML_AB = { file: LS, text: (s) => new RegExp(`with MeshLib medians of\\s+(?:[\\d.]+ \\/ ){${['Small', 'Medium', 'Huge', 'Giant'].indexOf(s)}}([\\d.]+)`) };
// Unsigned distance grid, wave 16 (GPU_DISTANCE_MAP_SCREEN.md, 2026-11-17):
// the full table, rows "<Size> x1", one row per engine and lane.
const w16Exact = (feature) => ({
  file: 'benchmarks/reports/runs/2026-11-17-windows-w16-cpu-distance-icp-slice/site-medians.json',
  lane: (size, lane) => [feature, size.toLowerCase(), lane],
  competitor: (size, name) => [feature, size.toLowerCase(), name],
});
const currentPointPlaneSizes = ['Small', 'Medium'];
    const currentPointPlaneStudy = 'benchmarks/reports/runs/2026-12-01-windows-original-point-plane-icp';
    const currentPointPlaneCells = col => currentPointPlaneSizes.map(size => ({
      file: currentPointPlaneStudy + (size === 'Small' ? '/primary.md' : '/primary-medium.md'),
      sourceRevision: size === 'Small' ? '43afa88f1b19e19335f882d0f135683a6ddca91d' : undefined,
      sizes: [size], row: size + ' ×1', col,
    }));
    const originalPointPlaneExact = w16Exact('plane');
    const currentPointPlaneValue = (size, key) => ({
      file: currentPointPlaneStudy + '/' + size.toLowerCase() + '.json', path: ['values_ms', key],
    });
    const currentPointPlaneExact = {
      ...originalPointPlaneExact,
      lane: (size, lane) => currentPointPlaneSizes.includes(size)
        ? currentPointPlaneValue(size, { cpu: 'cpu', emit: 'gpu_host', resident: 'gpu_resident' }[lane])
        : originalPointPlaneExact.lane(size, lane),
      competitor: (size, name) => name === 'MeshLib' && currentPointPlaneSizes.includes(size)
        ? currentPointPlaneValue(size, 'meshlib') : originalPointPlaneExact.competitor(size, name),
    };
    const w16Icp = (engine) => ({ section: /^wave 16: cpu lane on the exact closest-triangle hierarchy/, col: /^median$/, where: { engine } });
const measuredDistanceCases = {
  "Small": {
    "primary": "benchmarks/reports/runs/2026-12-09-windows-released-distance-grid/small/primary.md",
    "summary": "benchmarks/reports/runs/2026-12-09-windows-released-distance-grid/small/summary.json",
    "commit": "88128b2ea1d97f805b8343e8426dbdf288e03410"
  },
  "Medium": {
    "primary": "benchmarks/reports/runs/2026-12-09-windows-released-distance-grid/medium/primary.md",
    "summary": "benchmarks/reports/runs/2026-12-09-windows-released-distance-grid/medium/summary.json",
    "commit": "acc0e150dffd13feb6b332a3db89144fd729952d"
  },
  "Huge": {
    "primary": "benchmarks/reports/runs/2026-12-09-windows-released-distance-grid/huge/primary.md",
    "summary": "benchmarks/reports/runs/2026-12-09-windows-released-distance-grid/huge/summary.json",
    "commit": "acc0e150dffd13feb6b332a3db89144fd729952d"
  },
  "Giant": {
    "primary": "benchmarks/reports/runs/2026-12-09-windows-released-distance-grid/giant/primary.md",
    "summary": "benchmarks/reports/runs/2026-12-09-windows-released-distance-grid/giant/summary.json",
    "commit": "acc0e150dffd13feb6b332a3db89144fd729952d"
  }
};
const measuredDistanceRows = {"cpu": "Crater CPU", "emit": "Crater GPU to host", "resident": "Crater GPU resident", "MeshLib": "MeshLib 3.2.0.29", "Trueform": "Trueform 0.9.17"};
const measuredDistance = field => Object.entries(measuredDistanceCases).map(([size, study]) => ({
  sizes: [size], file: study.primary, sourceRevision: study.commit, row: measuredDistanceRows[field], col: /^selected median ms$/,
}));
const previousDistanceExact = w16Exact('distance');
const measuredDistanceExact = (size, key) => ({
  file: measuredDistanceCases[size].summary, path: ['median_ms', key],
});
const currentDistanceExact = {
  ...previousDistanceExact,
  lane: (size, lane) => measuredDistanceCases[size] ? measuredDistanceExact(size, lane) : previousDistanceExact.lane(size, lane),
  competitor: (size, name) => measuredDistanceCases[size] && (name === 'MeshLib' || name === 'Trueform')
    ? measuredDistanceExact(size, name) : previousDistanceExact.competitor(size, name),
};
// Plane slice, wave 15 continued, "Final matrix (commit 8f3e29db …)": one
// plane through a prepared mesh, rows "<Size> x1", the 8f3e29db Crater rows
// and MeshLib 3.2.0.29 in the same holds.
const sliceFinal = (lane) => ({ file: 'benchmarks/reports/GPU_PLANE_SLICE_SCREEN.md', section: /^final matrix \(commit 8f3e29db/, where: { 'lane / output': lane }, col: /^median \(range\)/ });
const currentPreparedSlice = col => ({
  file: 'benchmarks/reports/runs/2026-12-01-windows-original-prepared-slice/README.md',
  sizes: ['Small', 'Medium'], row: size => size.toLowerCase(), col,
});
const quietPreparedSlice = col => ({
  file: 'benchmarks/reports/runs/2026-11-29-windows-original-quiet-prepared-slice/README.md',
  sizes: ['Small', 'Medium', 'Huge'], row: size => size, col,
});

// Mesh normals, wave 15 (MESH_NORMALS_W15.md): the summary table (rows by
// operation and bare size) and each kind's medians table (rows "<Size> x1").
const NORMALS = 'benchmarks/reports/MESH_NORMALS_W15.md';
const normalsLane = (operation, col, more = {}) => ({ file: NORMALS, section: /^summary: crater's three lanes/, rowCol: /^size$/, row: (s) => s, where: { operation }, col, ...more });
// Round 2 (MESH_NORMALS_W15_R2.md, guarded vertex kernels) re-measured
// face, area and uniform normals at Medium, Huge and Giant, every lane and
// the competitors in the same holds (busy host); Small keeps round 1. Its
// three-lane table and medians tables are in the run's tables.md (the
// review checked that tables_r2.py reproduces it byte for byte); the GPU
// lane is read from the document's own summary, the same cells. Angle
// weighting was not re-measured and keeps round 1.
const NORMALS_R2 = 'benchmarks/reports/MESH_NORMALS_W15_R2.md';
const NORMALS_R2_TABLES = 'benchmarks/reports/runs/2026-11-16-windows-w15-mesh-normals-r2/tables.md';
const R2_SIZES = ['Medium', 'Huge', 'Giant'];
const normalsLane2 = (operation, col, more = {}) => ({ file: NORMALS_R2_TABLES, section: /^three lanes against the fastest competitor/, rowCol: /^size$/, row: (s) => s, where: { operation }, col, sizes: R2_SIZES, ...more });
const normalsLanes = (operation, r2 = false) => {
  const r1 = { cpu: normalsLane(operation, /^cpu$/), emit: normalsLane(operation, /^gpu-cpu$/), resident: normalsLane(operation, /^gpu-only$/) };
  if (!r2) return r1;
  return {
    cpu: [normalsLane2(operation, /^cpu$/), r1.cpu],
    emit: [normalsLane2(operation, /^gpu-cpu$/), r1.emit],
    resident: [{ file: NORMALS_R2, section: /^summary: gpu-only against/, rowCol: /^size$/, row: (s) => s, where: { operation }, col: /^head gpu-only$/, sizes: R2_SIZES }, r1.resident],
  };
};
// The summaries' printed ratios (fastest competitor over each lane), computed
// from the unrounded medians: leads use them (`exact`), so a Small cell
// printed 0.003 / 0.009 leads by the measured 3.26x, not 3.0x.
const normalsExact = (operation, r2 = false) => {
  const r1 = { cpu: normalsLane(operation, /^competitor \/ cpu$/), emit: normalsLane(operation, /^competitor \/ gpu-cpu$/) };
  if (!r2) return { ratios: r1 };
  return { ratios: { cpu: [normalsLane2(operation, /^competitor \/ cpu$/), r1.cpu], emit: [normalsLane2(operation, /^competitor \/ gpu-cpu$/), r1.emit] } };
};
const measuredAreaMedium = (row) => ({
  file: 'benchmarks/reports/runs/2026-11-19-windows-w24-clean-area-normals/README.md',
  sizes: ['Medium'], row, col: /^selected median/,
});
const smoothingMatched = col => [
  ['Small', 'final-closed-smoothing-rebind'],
  ['Huge', 'clean-smoothing-release-rebind'],
].map(([size, study]) => ({
  file: `benchmarks/reports/runs/2026-11-19-windows-w24-${study}/primary.md`,
  section: /^ten uniform laplacian/, sizes: [size], row: size => size, col,
}));
// Wave 16 (W16_FACE_NORMALS_SIMILARITY.md): face normals re-measured at every
// size (caller-participating AVX2 streaming kernel, GPU -> CPU overlap) in
// three holds with Trueform interleaved; each cell is the median over the
// holds (Medium, Huge, Giant). MeshLib was not re-run and keeps rounds 1 and 2.
const W16 = 'benchmarks/reports/W16_FACE_NORMALS_SIMILARITY.md';
// Small keeps round 1: the head's kernel change starts at 262 144 triangles,
// and at Small MeshLib (round 1) is the fastest competitor.
const W16_SIZES = ['Medium', 'Huge', 'Giant'];
const normalsSpread16 = (row, lane, col) => ({ file: W16, section: /^face normals: hold spread against trueform/, rowCol: /^size$/, row, where: { lane }, col, format: 'ratio', digits: 2 });
const normalsRival = (kind, col, r2 = false) => {
  const r1 = { file: NORMALS, section: new RegExp(`^${kind}: medians`), col };
  return r2 ? [{ file: NORMALS_R2_TABLES, section: new RegExp(`^${kind}: medians`), col, sizes: R2_SIZES }, r1] : r1;
};

/** Fixture sizes, read from the orientation screen (same meshes everywhere). */
export const fixtures = {
  file: 'benchmarks/reports/GPU_ORIENTATION_SCREEN.md',
  locator: { section: /^inward: times/, col: /^faces$/ },
  unit: 'triangles',
};

// Two facts `repairFull<name>Lo` / `Hi`: the lowest and highest number of one
// cell of the final-holds table of the wave-15 third pass
// (GPU_REPAIR_SCREEN.md, "2026-11-17: full repair, the diagnosis after the
// hole fill derived ...", "Final holds"). `col` counts the cells after the
// row label: 1 gpu-cpu head, 3 cpu-only head, 5 Trueform, 6 head vs Trueform
// (gpu-cpu; its leading "LO-HIx" range).
const repairFinal = (name, row, col) => {
  const text = new RegExp(String.raw`## 2026-11-17: full repair[\s\S]*?### Final holds \(ms[\s\S]*?\n\| ${row} \|(?:[^|\n]*\|){${col - 1}}` + (col === 6 ? String.raw` ([\d.]+-[\d.]+)x` : String.raw`([^|\n]*)\|`));
  const fact = (pick) => ({ file: 'benchmarks/reports/GPU_REPAIR_SCREEN.md', text, pick });
  return { [`repairFull${name}Lo`]: fact('min'), [`repairFull${name}Hi`]: fact('max') };
};
/** Constants quoted in copy, read from the library source. */
const BOOL_COLD_RAW = 'benchmarks/reports/runs/2026-11-15-windows-w14r-meshlib-3.2/boolean/raw/b-giant-x1-difference';
const BOOL_COLD_CRATER = `${BOOL_COLD_RAW}-cpu-only-giant-x1-difference-r1.json`;
const BOOL_COLD_ML = `${BOOL_COLD_RAW}-ml29-giant-x1-difference-r1.json`;

export const facts = {
  proximityUlpLow: {
    file: 'benchmarks/reports/PROXIMITY_CUMULATIVE_W17.md',
    text: /minimum by (\d+)–\d+ ULPs/,
  },
  proximityUlpHigh: {
    file: 'benchmarks/reports/PROXIMITY_CUMULATIVE_W17.md',
    text: /minimum by \d+–(\d+) ULPs/,
  },
  pcaGiantPoints: {
    file: 'benchmarks/reports/PCA_BOX_W17.md',
    text: /^\| Giant \| ([\d,]+) \| \d+ \| \d+ \| 0 \| \d+ \|$/m,
  },
  pcaOutputWords: {
    file: 'benchmarks/reports/PCA_BOX_W17.md',
    text: /all (\d+) output words/,
  },
  domainsVerifiedSides: {
    file: 'benchmarks/reports/runs/2026-11-17-windows-w17-domains/oracle/sphere-result.json',
    text: /"sides":\s*(\d+)/,
  },
  minkowskiGpuMinPairs: {
    file: 'crates/crater/src/gpu_minkowski.rs',
    text: /pub const GPU_MINIMUM_PAIRS: usize = ([\d_]+);/,
  },
  // Exact geodesic (CPU only): single-field medians and MeshLib's fast
  // marching error against the exact field, Huge with one source.
  exactGeodesicMediumMs: {
    file: 'benchmarks/reports/EXACT_GEODESIC.md',
    text: /#### medium[^\n]*1 source[\s\S]*?Crater `Exact`, one thread per field \| [\d.]+ \| ([\d.]+) \|/,
  },
  exactGeodesicHugeSeconds: {
    file: 'benchmarks/reports/EXACT_GEODESIC.md',
    text: /#### huge[^\n]*1 source[\s\S]*?Crater `Exact`, one thread per field \| [\d.]+ \| ([\d.]+) \|/,
    scale: 0.001,
    digits: 0,
  },
  meshlibFmmHugeErrorPercent: {
    file: 'benchmarks/reports/EXACT_GEODESIC.md',
    text: /\| huge \| 1 \| [\d,]+ \| [\d,]+ \| [\d.]+ \/ [\d.]+ \| ([\d.]+) \//,
    scale: 100,
    digits: 2,
  },
  meshlibFmmHugeBelowExact: {
    file: 'benchmarks/reports/EXACT_GEODESIC.md',
    text: /\| huge \| 1 \|[^\n]*\| (\d+) of \d+ \|/,
  },
  offsetGiantContacts: {
    file: 'benchmarks/reports/GPU_OFFSET_EMBEDDING_SCREEN.md',
    text: /\| Giant \| [^|]*\| `NotEmbedded`: ([\d,]+) contacts/,
  },
  // PLY import with its face-corner array reserved up front (wave 15
  // reservation audit): binary PLY of the Giant fixture, before and after.
  plyImportGiantBeforeS: {
    file: 'benchmarks/reports/PREP_RESERVATION_AUDIT_W15.md',
    text: /\| `import_mesh` of a PLY file, binary and ASCII \|[^|\n]*\| ([\d.]+) s \|/,
  },
  plyImportGiantMs: {
    file: 'benchmarks/reports/PREP_RESERVATION_AUDIT_W15.md',
    text: /\| `import_mesh` of a PLY file, binary and ASCII \|[^|\n]*\| [\d.]+ s \| ([\d,]+) ms \|/,
  },
  // Parallel independent-set simplification against the greedy default
  // (GPU_SIMPLIFY_PARALLEL_SCREEN.md, x1, edge placement, 32 threads).
  // Exact point filters and certified oriented bounds (wave 3 exactfilters):
  // the three-lane re-measures of the exact paths.
  statLeadMedium: { file: 'benchmarks/reports/GPU_STATISTICAL_OUTLIER_SCREEN.md', text: /### Three-lane re-measure of the exact path[\s\S]*?\| Medium x1 \| `gpu-cpu` \|(?:[^|]*\|){5} ([\d.]+)x \|/, digits: 1 },
  statLeadHuge10: { file: 'benchmarks/reports/GPU_STATISTICAL_OUTLIER_SCREEN.md', text: /### Three-lane re-measure of the exact path[\s\S]*?\| Huge x10 \| `gpu-cpu` \|(?:[^|]*\|){5} ([\d.]+)x \|/, digits: 1 },
  radiusLeadGiant: { file: 'benchmarks/reports/GPU_RADIUS_OUTLIER_SCREEN.md', text: /### Three-lane re-measure of the exact path[\s\S]*?\| Giant x1 \| `gpu-cpu` \|(?:[^|]*\|){5} ([\d.]+)x \|/, digits: 1 },
  radiusLeadGiant10: { file: 'benchmarks/reports/GPU_RADIUS_OUTLIER_SCREEN.md', text: /### Three-lane re-measure of the exact path[\s\S]*?\| Giant x10 \| `gpu-cpu` \|(?:[^|]*\|){5} ([\d.]+)x \|/, digits: 1 },
  obbMediumEmit: { file: 'benchmarks/reports/GPU_ORIENTED_BOUNDS_SCREEN.md', text: /### Three-lane re-measure of the exact path[\s\S]*?\| Medium x1 \| `gpu-cpu` \| [\d.]+ \| ([\d.]+) \|/ },
  obbMediumCpu: { file: 'benchmarks/reports/GPU_ORIENTED_BOUNDS_SCREEN.md', text: /### Three-lane re-measure of the exact path[\s\S]*?\| Medium x1 \| `cpu-only` \| [\d.]+ \| ([\d.]+) \|/ },
  obbMediumLead: { file: 'benchmarks/reports/GPU_ORIENTED_BOUNDS_SCREEN.md', text: /### Three-lane re-measure of the exact path[\s\S]*?\| Medium x1 \| `gpu-cpu` \|(?:[^|]*\|){5} ([\d.]+)x \|/, digits: 0 },
  obbGiantSelected: { file: 'benchmarks/reports/GPU_ORIENTED_BOUNDS_SCREEN.md', text: /- Giant: (\d+) of \d+ frames evaluated exactly/ },
  obbGiantFrames: { file: 'benchmarks/reports/GPU_ORIENTED_BOUNDS_SCREEN.md', text: /- Giant: \d+ of (\d+) frames evaluated exactly/ },
  // Huge and Giant on the quiet host (scorecard section 4, 2026-11-09):
  // gpu-cpu medians (slower lane order) and the quiet Huge cpu-only median
  // (12 calls). The 2026-10-10 idle CPU reference is not reproduced on this
  // tree, and the quiet Giant cpu-only lane was not run, so the CPU time is
  // quoted at Huge.
  obbGiantEmit: { file: SCORECARD, text: /### Oriented bounds \(row 24\)[\s\S]*?\| Giant x1 \| [^|]*\| [\d.]+ \/ ([\d.]+) \// },
  obbHugeEmitQuiet: { file: SCORECARD, text: /### Oriented bounds \(row 24\)[\s\S]*?\| Huge x1 \| [^|]*\| [\d.]+ \/ ([\d.]+) \// },
  obbHugeCpuSeconds: { file: SCORECARD, text: /### Oriented bounds \(row 24\)[\s\S]*?\| Huge x1 \| [\d.]+ \/ ([\d.]+) \//, scale: 0.001, digits: 1 },
  // Mesh repair, wave 3 (GPU_REPAIR_SCREEN.md): Trueform ratios of the
  // gpu-cpu and gpu-only lanes, the full-contact self-intersection rows,
  // and the full repair against Crater's own CPU.
  // The lean-repair leads over Trueform are no longer quoted as the doc's
  // ratios: those used the wave-3 Trueform run, and the quiet re-run of the
  // same composite (scorecard section 4) is faster. The docs quote both times.
  repairSiMedium10Lead: { file: 'benchmarks/reports/GPU_REPAIR_SCREEN.md', text: /### si\s[\s\S]*?\| medium \| x10 \|(?:[^|]*\|){5} [\d.]+x \/ ([\d.]+)x \|/, digits: 1 },
  repairSiHugeLead: { file: 'benchmarks/reports/GPU_REPAIR_SCREEN.md', text: /### si\s[\s\S]*?\| huge \| x1 \|(?:[^|]*\|){5} [\d.]+x \/ ([\d.]+)x \|/, digits: 1 },
  repairSiHuge10Lead: { file: 'benchmarks/reports/GPU_REPAIR_SCREEN.md', text: /### si\s[\s\S]*?\| huge \| x10 \|(?:[^|]*\|){5} [\d.]+x \/ ([\d.]+)x \|/, digits: 1 },
  repairSiGiant10Lead: { file: 'benchmarks/reports/GPU_REPAIR_SCREEN.md', text: /### si\s[\s\S]*?\| giant \| x10 \|(?:[^|]*\|){5} [\d.]+x \/ ([\d.]+)x \|/, digits: 1 },
  repairSiHugeContacts: { file: 'benchmarks/reports/GPU_REPAIR_SCREEN.md', text: /### si\s[\s\S]*?- huge: [^\n]*? contacts (\d+);/ },
  repairSiGiantContacts: { file: 'benchmarks/reports/GPU_REPAIR_SCREEN.md', text: /### si\s[\s\S]*?- giant: [^\n]*? contacts (\d+);/ },
  // Full repair, wave 15 third pass (GPU_REPAIR_SCREEN.md, "2026-11-17",
  // final holds f1/f2, Trueform interleaved, busy machine): the flat
  // provenance report (`repair_mesh_flat` / `GpuMeshRepair::repair_flat`) of
  // the head build, each the lowest and highest median across rounds and
  // pairings. Below 60,000 triangles the gpu-cpu lane runs the CPU pipeline
  // (Small and Medium). Small x1 is copy-level only: one of four head
  // medians is level with the nearer composite run (review). Trueform's
  // composite ran at Small, Medium and Huge; it does less work (the doc lists
  // what it does and does not do).
  ...repairFinal('SmallEmit', 'Small x1', 1),
  ...repairFinal('SmallTrueform', 'Small x1', 5),
  ...repairFinal('Small10VsTrueform', 'Small x10', 6),
  ...repairFinal('MediumEmit', 'Medium x1', 1),
  ...repairFinal('MediumTrueform', 'Medium x1', 5),
  ...repairFinal('MediumVsTrueform', 'Medium x1', 6),
  ...repairFinal('Medium10VsTrueform', 'Medium x10', 6),
  ...repairFinal('HugeEmit', 'Huge x1', 1),
  ...repairFinal('HugeCpu', 'Huge x1', 3),
  ...repairFinal('HugeVsTrueform', 'Huge x1', 6),
  ...repairFinal('GiantEmit', 'Giant x1', 1),
  ...repairFinal('GiantCpu', 'Giant x1', 3),
  // Giant against Trueform: the 2026-11-15 holds (Trueform did not run at
  // Giant on 2026-11-16 or 2026-11-17; the GPU pipeline there runs the same
  // code in every later hold): Trueform's composite / ours on the median.
  repairFlatGiantVsTrueform: { file: 'benchmarks/reports/GPU_REPAIR_SCREEN.md', text: /## 2026-11-15: full repair, derived stitch diagnosis[\s\S]*?\| G x1 \| after \([^)]*\) \|(?:[^|]*\|){8} [\d.]+ \/ ([\d.]+) \//, digits: 1 },
  // Diagnosis at Huge: the quiet-host re-measure (scorecard section 4,
  // 2026-11-09): medians of cpu-only, gpu-cpu and gpu-only in one hold.
  repairDiagnoseHugeCpu: { file: SCORECARD, text: /### Repair, diagnose \(row 50\)[\s\S]*?\| Huge x1 \| [\d.]+ \/ ([\d.]+) \// },
  repairDiagnoseHugeEmit: { file: SCORECARD, text: /### Repair, diagnose \(row 50\)[\s\S]*?\| Huge x1 \|(?:[^|]*\|){2} [\d.]+ \/ ([\d.]+) \// },
  repairDiagnoseHugeResident: { file: SCORECARD, text: /### Repair, diagnose \(row 50\)[\s\S]*?\| Huge x1 \|(?:[^|]*\|){1} [\d.]+ \/ ([\d.]+) \// },
  // Parallel strategy against the greedy default, re-measured on the wave 15
  // merge (GPU_SIMPLIFY_SCREEN.md round 4, Review); the 2026-11-07 screen's
  // figures predate the faster greedy loop. At Medium greedy is faster.
  simplifyParallelGiant: { file: 'benchmarks/reports/GPU_SIMPLIFY_SCREEN.md', text: /\| Giant \(2 samples\) \|[^|]*\|[^|]*\| \*\*([\d.]+)x\*\* \|/, digits: 2 },
  simplifyParallelHuge: { file: 'benchmarks/reports/GPU_SIMPLIFY_SCREEN.md', text: /\| Huge \| [\d.,]+ \/ [\d.,]+ \| [\d.,]+ \/ [\d.,]+ \| \*\*([\d.]+)x\*\* \|/, digits: 2 },
  simplifyParallelMedium: { file: 'benchmarks/reports/GPU_SIMPLIFY_SCREEN.md', text: /\| Medium \| [\d.,]+ \/ [\d.,]+ \| [\d.,]+ \/ [\d.,]+ \| \*\*([\d.]+)x\*\* \(greedy faster\) \|/, digits: 2 },
  // Exact containment: the GPU lane against Trueform at x10 (median ratio).
  signedHuge10Trueform: { file: 'benchmarks/reports/GPU_EXACT_CONTAINMENT.md', text: /\| Huge ×10 \|[^\n]*\| [\d.]+× \/ ([\d.]+)× \| [\d,]+ \/ [\d,]+ \|/ },
  signedGiant10Trueform: { file: 'benchmarks/reports/GPU_EXACT_CONTAINMENT.md', text: /\| Giant ×10 \|[^\n]*\| [\d.]+× \/ ([\d.]+)× \| [\d,]+ \/ [\d,]+ \|/ },
  sliceCpuBelowActive: {
    file: 'crates/crater/src/gpu_slice.rs',
    text: /const TOPOLOGY_MIN_ACTIVE: usize = ([\d_]+);/,
  },
  // Exact-predicate surface Boolean (EXACT_BOOLEAN_DESIGN.md): the poses of
  // the every-pose topology audit and the degenerate-facet threshold
  // (Section 10); the cluster graph's Giant x1 GPU median before and after,
  // and the same-hold A/B against the previous robust path (Section 11,
  // docs only).
  // Point-to-plane ICP (GPU_POINT_TO_PLANE_ICP_SCREEN.md): the batch
  // ranges of the 2026-11-08 matrix, and the cost of the exact tie rule on
  // Medium x1 (Cost of exactness).
  planeBatchCpuLo: { file: 'benchmarks/reports/GPU_POINT_TO_PLANE_ICP_SCREEN.md', text: /batches are \*\*([\d.]+)–[\d.]+×\*\*/ },
  planeBatchCpuHi: { file: 'benchmarks/reports/GPU_POINT_TO_PLANE_ICP_SCREEN.md', text: /batches are \*\*[\d.]+–([\d.]+)×\*\*/ },
  planeBatchTfLo: { file: 'benchmarks/reports/GPU_POINT_TO_PLANE_ICP_SCREEN.md', text: /batches \*\*([\d.]+)–[\d.]+×\*\*/ },
  planeBatchTfHi: { file: 'benchmarks/reports/GPU_POINT_TO_PLANE_ICP_SCREEN.md', text: /batches \*\*[\d.]+–([\d.]+)×\*\*/ },
  planeSingleCpuLo: { file: 'benchmarks/reports/GPU_POINT_TO_PLANE_ICP_SCREEN.md', text: /single runs are \*\*([\d.]+)–[\d.]+×\*\*/ },
  planeSingleCpuHi: { file: 'benchmarks/reports/GPU_POINT_TO_PLANE_ICP_SCREEN.md', text: /single runs are \*\*[\d.]+–([\d.]+)×\*\*/ },
  planeTieCostNow: { file: 'benchmarks/reports/GPU_POINT_TO_PLANE_ICP_SCREEN.md', text: /The rule now costs ([\d.]+) ms per Medium registration/ },
  planeTieCostBefore: { file: 'benchmarks/reports/GPU_POINT_TO_PLANE_ICP_SCREEN.md', text: /per Medium registration, down from ([\d.]+) ms/ },
  planeMediumGpu: { file: 'benchmarks/reports/GPU_POINT_TO_PLANE_ICP_SCREEN.md', text: /\| Medium ×1 \(11 it\) \| [\d.]+ \| [\d.]+ \| ([\d.]+) \|/ },
  planeMediumCpu: { file: 'benchmarks/reports/GPU_POINT_TO_PLANE_ICP_SCREEN.md', text: /\| Medium ×1 \(11 it\) \| [\d.]+ \| [\d.]+ \| [\d.]+ \| ([\d.]+) \|/ },
  // A cold single Boolean at Giant x1 (Difference, fixed cutter), round 1 of
  // the 2026-11-15 MeshLib 3.2.0.29 holds (MESHLIB_3_2_COMPARISON.md, raw
  // records in results/2026-11-15-windows-w14r-meshlib-3.2/boolean/raw/).
  // Crater CPU mode: input preparation plus the first Boolean of the process
  // (one_hit_ms). MeshLib: the first load's import plus the first Boolean's
  // operation and export. The repeated-call medians of the table exclude both.
  booleanColdPrep: { file: BOOL_COLD_CRATER, text: /"input_preparation_ms":\s*([\d.]+)/, digits: 0, dated: false },
  booleanColdOneHit: { file: BOOL_COLD_CRATER, text: /"one_hit_ms":\s*([\d.]+)/, digits: 1, dated: false },
  booleanColdCrater: { sum: ['booleanColdPrep', 'booleanColdOneHit'], digits: 0 },
  booleanColdMlImport: { file: BOOL_COLD_ML, text: /"import_ms":\s*([\d.]+)/, dated: false },
  booleanColdMlCutterImport: { file: BOOL_COLD_ML, text: /"loads":\s*\[\s*\{[^}]*\},\s*\{[^}]*?"import_ms":\s*([\d.]+)/, dated: false },
  booleanColdMlOperation: { file: BOOL_COLD_ML, text: /"operation_ms":\s*([\d.]+)/, dated: false },
  booleanColdMlExport: { file: BOOL_COLD_ML, text: /"export_ms":\s*([\d.]+)/, dated: false },
  booleanColdMeshLib: { sum: ['booleanColdMlImport', 'booleanColdMlCutterImport', 'booleanColdMlOperation', 'booleanColdMlExport'], digits: 0 },
  booleanPoses: { file: 'benchmarks/reports/EXACT_BOOLEAN_DESIGN.md', text: /no non-manifold edge, boundary edge or orientation\s+conflict on any of the ([\d,]+) poses/ },
  booleanRadialCases: {
    file: 'benchmarks/reports/runs/2026-11-17-windows-w17-boolean-signed-zero/hash-verification.json',
    text: /"normal_poses":\s*(\d+)/,
  },
  booleanZeroGeometryCases: {
    file: 'benchmarks/reports/runs/2026-11-17-windows-w17-boolean-signed-zero/field-attribution.json',
    text: /"unique_output_cases":\s*(\d+)/,
  },
  booleanZeroIndexedHashes: {
    file: 'benchmarks/reports/runs/2026-11-17-windows-w17-boolean-signed-zero/hash-verification.json',
    text: /"indexed_poses":\s*(\d+)/,
  },
  booleanZeroDrawChecks: {
    file: 'benchmarks/reports/runs/2026-11-17-windows-w17-boolean-signed-zero/hash-verification.json',
    text: /"draws":\s*(\d+)/,
  },
  booleanZeroFaceVertices: {
    file: 'benchmarks/reports/runs/2026-11-17-windows-w17-boolean-signed-zero/fix-zero.txt',
    text: /generated_x_delta=(\d+)/,
  },
  booleanRadialPose: {
    file: 'benchmarks/reports/runs/2026-11-17-windows-w17-boolean-stages/normal-oracle.json',
    text: /"pose":\s*(\d+)/,
  },
  booleanNeedleArea: { file: 'benchmarks/reports/EXACT_BOOLEAN_DESIGN.md', text: /relative area below (1e-\d+)/ },
  // Wave 12 (Section 20): the competitor / Crater median ratios the doc
  // prints per lane (Trueform / after, MeshLib / after), for the copy's
  // "best mode per size" sentence.
  // MeshLib 3.2.0.29 (Rust crate 3.2.0-29), 2026-11-15: the MeshLib / Crater
  // lane median ratio the comparison prints per row ("median / p95"), Giant
  // x1 Difference, same hold.
  booleanVsMeshLib32GiantCpu: { file: 'benchmarks/reports/MESHLIB_3_2_COMPARISON.md', text: /#### Exact Boolean Difference \(wave 14 resume\)[\s\S]*?\| giant x1 \| Crater cpu-only \|(?:[^|]*\|){7} ([\d.]+)x \// },
  booleanVsMeshLib32GiantEmit: { file: 'benchmarks/reports/MESHLIB_3_2_COMPARISON.md', text: /#### Exact Boolean Difference \(wave 14 resume\)[\s\S]*?\| giant x1 \| Crater gpu-cpu \(GPU->CPU\) \|(?:[^|]*\|){7} ([\d.]+)x \// },
  booleanVsMeshLib32GiantGpu: { file: 'benchmarks/reports/MESHLIB_3_2_COMPARISON.md', text: /#### Exact Boolean Difference \(wave 14 resume\)[\s\S]*?\| giant x1 \| Crater gpu-only \(GPU\) \|(?:[^|]*\|){7} ([\d.]+)x \// },
  // ICP: one cold construction of the CPU target tree at Giant, in a fresh
  // process, before and after the tree reserves its exact node count
  // ("Exact reservation of the CPU target tree", 2026-11-15). ms → s.
  // `dated: false`: quoted in a note of the ICP page; it must not move the
  // date printed under that page's table, whose rows are older.
  icpPrepGiantBeforeSeconds: { file: 'benchmarks/reports/GPU_POINT_TO_PLANE_ICP_SCREEN.md', text: /\*\*One-hit: the first construction in a fresh process\*\*[\s\S]*?\| Giant \([\d,]+\) \| ([\d,.]+) \(/, scale: 0.001, digits: 1, dated: false },
  icpPrepGiantSeconds: { file: 'benchmarks/reports/GPU_POINT_TO_PLANE_ICP_SCREEN.md', text: /\*\*One-hit: the first construction in a fresh process\*\*[\s\S]*?\| Giant \([\d,]+\) \| [\d,.]+ \([^|]*\| ([\d,.]+) \(/, scale: 0.001, digits: 2, dated: false },
  booleanReuseHashes: { file: 'benchmarks/reports/EXACT_BOOLEAN_DESIGN.md', text: /all ([\d,]+) hashes of\s+\w+ equal the base/ },
  // Measurement leads (median), from the w5 speedup tables: shuffle 1 (general
  // order) for the CPU leads, shuffle 0 for Trueform at Giant x10.
  measureGiantCpuLead: { file: 'benchmarks/reports/runs/2026-11-08-windows-w5-measure/tables-shuffle1.md', text: /\| Giant x1 \| [\d.]+x, [\d.]+x, [\d.]+x \| ([\d.]+)x, / },
  measureGiantStreamLead: { file: 'benchmarks/reports/runs/2026-11-08-windows-w5-measure/tables-shuffle1.md', text: /\| Giant x1 \| [\d.]+x, [\d.]+x, [\d.]+x \| [\d.]+x, [\d.]+x, [\d.]+x \| ([\d.]+)x, / },
  measureGiant10CpuLead: { file: 'benchmarks/reports/runs/2026-11-08-windows-w5-measure/tables-shuffle1.md', text: /\| Giant x10 \| [\d.]+x, [\d.]+x, [\d.]+x \| ([\d.]+)x, / },
  measureHuge10CpuLead: { file: 'benchmarks/reports/runs/2026-11-08-windows-w5-measure/tables-shuffle1.md', text: /\| Huge x10 \| [\d.]+x, [\d.]+x, [\d.]+x \| ([\d.]+)x, / },
  measureHuge10StreamLead: { file: 'benchmarks/reports/runs/2026-11-08-windows-w5-measure/tables-shuffle1.md', text: /\| Huge x10 \| [\d.]+x, [\d.]+x, [\d.]+x \| [\d.]+x, [\d.]+x, [\d.]+x \| ([\d.]+)x, / },
  measureGiant10TrueformLead: { file: 'benchmarks/reports/runs/2026-11-08-windows-w5-measure/tables-shuffle0.md', text: /\| Giant x10 \|(?:[^|\n]*\|){6} ([\d.]+)x \|/, digits: 0 },
  measureBitsMeshes: { file: 'benchmarks/reports/GPU_MEASUREMENT_SCREEN.md', text: /`measure-gpu-bits` matches on (\d+ of \d+) meshes/ },
  booleanClusterMin: { file: 'benchmarks/reports/EXACT_BOOLEAN_DESIGN.md', text: /Operands of ([\d,]+) or more\s+triangles get a\s+per-mesh cluster graph/ },
  booleanClusterBefore: { file: 'benchmarks/reports/runs/2026-11-08-windows-w4-exactbool-speed/tables.txt', text: /\| giant x1 Difference \| gpu-only \| [\d.]+ \| ([\d.]+) \|/ },
  booleanClusterAfter: { file: 'benchmarks/reports/runs/2026-11-08-windows-w4-exactbool-speed/tables.txt', text: /\| giant x1 Difference \| gpu-only \| (?:[\d.]+ \| ){5}([\d.]+) \|/ },
  booleanAbGiantRobust: { file: 'benchmarks/reports/EXACT_BOOLEAN_DESIGN.md', text: /\n\| gpu-cpu \| ([\d.]+) \| [\d.]+ \| [\d.]+ \| [\d.]+ \| [\d.]+ \|/ },
  booleanAbGiantExact: { file: 'benchmarks/reports/EXACT_BOOLEAN_DESIGN.md', text: /\n\| gpu-cpu \| [\d.]+ \| [\d.]+ \| ([\d.]+) \| [\d.]+ \| [\d.]+ \|/ },
  booleanAbGiantRobustGpu: { file: 'benchmarks/reports/EXACT_BOOLEAN_DESIGN.md', text: /\n\| gpu-only \| ([\d.]+) \| [\d.]+ \| [\d.]+ \| [\d.]+ \| [\d.]+ \|/ },
  booleanAbGiantExactGpu: { file: 'benchmarks/reports/EXACT_BOOLEAN_DESIGN.md', text: /\n\| gpu-only \| [\d.]+ \| [\d.]+ \| ([\d.]+) \| [\d.]+ \| [\d.]+ \|/ },
};

/**
 * What the pages print about the project. Visitors only ever see "Crater":
 * code samples use the library `crater`, the install command `crater-mesh`, and
 * the workspace's internal crate name never appears on a page.
 *
 * `repository` is the URL behind every "Source" and "View on GitHub" link,
 * `license` the license name the pages and JSON-LD print. Crater is open
 * source under MIT; the install commands are `cargo add <crate>` from crates.io,
 * `npm install <npm>`, `pip install <pypi>` and `dotnet add package <nuget>`.
 *
 * `published` is the launch switch. While it is false, the repository is private
 * and the crate is not on crates.io, so no page prints the install command or a
 * repository, crates.io or docs.rs link (the build checks this). At
 * launch: set it to true, run `npm run data`, build and deploy.
 *
 * `support` lists the ways to donate, the preferred one first: `{ name, url,
 * text }`. With at least one there is a /support/ page, and every page links to
 * it. Open each address before adding it; keep README.md and the FUNDING.yml of
 * UverseLabs/.github in step.
 *
 * `site` is the public origin: canonical URLs, Open Graph and Twitter tags,
 * the JSON-LD block, robots.txt and sitemap.xml all use it.
 *
 * `contact` is the address of the footers' contact line; `contactSubject` is the subject
 * the mail opens with. `organization` is who makes Crater: the linked name
 * in the hero and the footers, and the JSON-LD creator and publisher. Its
 * `description` says once what Uverse is (hero audience line, JSON-LD); keep
 * it to what Uverse is, without its roadmap, status or users.
 */
export const project = {
  published: true,
  repository: 'https://github.com/UverseLabs/crater',
  crate: 'crater-mesh',
  npm: '@uverse.dev/crater',
  pypi: 'crater-mesh',
  nuget: 'Crater.Mesh',
  site: 'https://crater.uverse.dev',
  contact: 'hello@uverse.dev',
  contactSubject: 'Crater',
  support: [
    { name: 'PayPal', url: 'https://www.paypal.com/donate/?hosted_button_id=U4RT5BQWNBTRC', text: 'once, monthly or yearly, with PayPal or a debit or credit card.' },
    { name: 'bunq', url: 'https://bunq.me/crater', text: 'once, by credit card, iDEAL, Wero or Bancontact, and Apple Pay on an iPhone or in Safari. You need no bunq account.' },
  ],
  license: 'MIT',
  organization: { name: 'Uverse', url: 'https://uverse.dev', description: 'the browser-first game engine' },
};

/**
 * The sharing card (public/og.jpg, written by `npm run cover`). Its proof
 * lines are baked into the image, so they are templates filled from the data
 * like every other figure: `npm run data` writes them to crater.json, the
 * cover page prints them, and `npm run cover` records what it rendered in
 * data/cover.json. The build fails when the two differ: rerun `npm run cover`.
 */
export const cover = {
  lines: [
    'Repeated Boolean, {{ mega:boolean.sizes.Giant }} triangles: {{ ms:boolean.modes.Giant.resident }} ms.',
    'Light travels {{ km:boolean.modes.Giant.resident }} km meanwhile.',
  ],
};

/** The feature groups of the library, one per inventory row. */
export const inventory = {
  file: 'benchmarks/reports/FEATURE_OPERATION_INVENTORY.md',
  row: /^\| (\d+) \| \[([^\]]+)\]\(([^)]+)\):/gm,
};

// Lane keys: cpu = `cpu-only`, emit = `gpu-cpu` (GPU -> CPU), resident =
// `gpu-only` (shown as GPU; "GPU preview" in the benchmark documents).
// Every lane and competitor locator is resolved once per size, with
// `row` defaulting to "<Size> x1" unless the locator gives `row(size)`.

// The lead operation of the home page's three-mode section: the
// exact-predicate surface Boolean (BooleanAlgorithm::Surface): every
// decision an exact predicate on the input f32 coordinates, constructed
// points rounded once (EXACT_BOOLEAN_DESIGN.md). Call it an "exact-predicate
// surface Boolean". For closed, non-self-intersecting operands the output is
// closed, consistently oriented and edge-manifold; needle facets (relative
// area below 1e-12) can remain. Never take numbers or claims from the field
// Boolean (BooleanAlgorithm::Field), which is an approximation.
//
// Numbers: MESHLIB_3_2_COMPARISON.md, 2026-11-15 run: Crater's three lanes
// (origin/dev 06097e14) and MeshLib 3.2.0.29 (Rust crate 3.2.0-29)
// interleaved in the same holds, every size, x1 and x10, all three ops.
// Trueform 0.9.17 was not re-run: it stays on the 2026-11-14 tables of the
// same document, and the notes name each competitor's run.
// Manifold stays on the Section 12 reuse run's tables-final.txt; the
// full-size cutter stays on the Section 10 full three-lane run; input sizes
// from BOOLEAN_THREE_LANE.md. The Section 11 cluster-graph
// before/after and the same-hold A/B with the robust path are quoted in
// the docs only.
const BOOLEAN_FILE = 'benchmarks/reports/BOOLEAN_THREE_LANE.md';
const MEASURE_S0 = 'benchmarks/reports/runs/2026-11-08-windows-w5-measure/tables-shuffle0.md';
const MEASURE_S1 = 'benchmarks/reports/runs/2026-11-08-windows-w5-measure/tables-shuffle1.md';
const measureLane = (file, col, sizes) => ({ file, section: /^after: three lanes/, col, ...(sizes ? { sizes } : {}) });
const BOOLEAN_SUMMARY = /^site summary: difference medians, fixed 30,400-triangle cutter/;
const EXACT_BOOLEAN = 'benchmarks/reports/EXACT_BOOLEAN_DESIGN.md';
const FULL_RUN = /^full three-lane run/;
const BOOLEAN_SPEED = 'benchmarks/reports/runs/2026-11-08-windows-w4-exactbool-speed/tables.txt';
const BOOLEAN_REUSE = 'benchmarks/reports/runs/2026-11-08-windows-w5-exactbool-reuse/tables-final.txt';
// MESHLIB_3_2_COMPARISON.md holds two runs of the same harness.
//
// 2026-11-15 ("wave 14 resume"): MeshLib 3.2.0.29 through its Rust crate
// `meshlib` 3.2.0-29 against Crater's three lanes (origin/dev 06097e14), every
// engine of a cell interleaved in one hold: exact Boolean, plane slice, level
// set, convex hull, graph geodesic and the unsigned distance grid, at every
// size. The host was loaded during these holds, so only ratios inside a cell
// compare: a feature that takes its MeshLib time from this run takes its
// Crater lanes from the same table, never from a quieter run.
//
// 2026-11-14: MeshLib 3.2.0.3 and Trueform 0.9.17 against Crater at 55a3b091.
// Trueform was not re-run on 2026-11-15, so its Boolean times stay on these
// tables; the notes say so.
const MESHLIB32 = 'benchmarks/reports/MESHLIB_3_2_COMPARISON.md';
const ML32_CPU = /^crater cpu-only/;
const ML32_EMIT = /^crater gpu-cpu/;
const ML32_GPU = /^crater gpu-only/;
const ML329 = /^meshlib 3\.2\.0\.29/;
// One cell of a 2026-11-15 engine table (x1 median unless `more` says
// otherwise). `name` is the section heading without "(wave 14 resume)".
const w14r = (name, engine, more = {}) => ({ file: MESHLIB32, section: new RegExp(`^${name} \\(wave 14 resume\\)$`), col: /^median$/, where: { engine }, ...more });
// The Mesh Boolean per-op tables: Crater's lanes and MeshLib 3.2.0.29 from
// the 2026-11-15 holds, Trueform from the 2026-11-14 ones.
const ml32Bool = (op, row, engine, col = /^median$/) => w14r(`exact boolean ${op}`, engine, { row, col });
// Exact Boolean round two (EXACT_BOOLEAN_DESIGN.md Section 24, holds q1/q2,
// 2026-11-16): Difference x1 with the fixed cutter at Small and Medium, the
// kept code ("r6") and MeshLib 3.2.0.29 interleaved in one hold per size.
// Huge and Giant stay on the 2026-11-15 tables (round two left their
// medians unchanged, q4/q5).
const r6Bool = (where) => ({ file: EXACT_BOOLEAN, sizes: ['Small', 'Medium'], section: /^small and medium: r6 against the scale-fix head and meshlib$/, row: (s) => `${s.toLowerCase()} x1`, col: /^median$/, where });
const ml32BoolTrueform = (op, row) => ({ file: MESHLIB32, section: new RegExp(`^exact boolean ${op}$`), row, col: /^median$/, where: { engine: /^trueform/ } });
const preparedBooleanStudies = {
  "Small": {
    "table": "benchmarks/reports/runs/2026-12-09-windows-c75-original-prepared-boolean/primary-small.md",
    "json": "benchmarks/reports/runs/2026-12-09-windows-c75-original-prepared-boolean/selected-small.json",
    "commit": "f514175a660099b3f3efeac3fb7ed555beae21e5"
  }
};
const preparedBooleanColumns = {"cpu": "CPU ms", "emit": "GPU to host ms", "resident": "Fenced GPU ms", "MeshLib": "MeshLib ms", "Trueform": "Trueform ms", "Manifold": "Manifold ms"};
const preparedBooleanLocator = (size, field) => ({
  file: preparedBooleanStudies[size].table, sourceRevision: preparedBooleanStudies[size].commit,
  sizes: [size], row: size, col: preparedBooleanColumns[field],
});
const measuredBooleanField = (field, prior) => [
  ...Object.keys(preparedBooleanStudies).map(size => preparedBooleanLocator(size, field)), ...[].concat(prior),
];
const preparedBooleanExact = {
  sizes: Object.keys(preparedBooleanStudies),
  lane: (size, key) => ({ file: preparedBooleanStudies[size].json, path: ['selected', key] }),
  competitor: (size, key) => ({ file: preparedBooleanStudies[size].json, path: ['selected', 'competitors', key] }),
};
const pairedReport = 'benchmarks/reports/runs/2026-12-14-windows-gpu-destinations/primary.md';
export const lead = {
  id: 'boolean',
  name: 'Mesh Boolean',
  animation: { module: 'boolean', cadence: 'frame', visual: 'A sphere tool moves through the body; union, difference and intersection recomputed every frame (WebGPU, or the CPU lane drawn by the plate without it)' },
  measurement: {
    file: pairedReport,
    workload: 'Difference of two closed meshes, 2,682,304 triangles in all, with a 30,400-triangle cutter',
    lanes: {
      cpu: { row: 'boolean Giant', col: /^cpu ms$/ },
      emit: { row: 'boolean Giant', col: /^gpu to host ms$/ },
      resident: { row: 'boolean Giant', col: /^gpu resident ms$/ },
    },
  },
};

// `animation`: the feature's live module in src/live/registry.ts, recomputed
// every frame ('frame') or once per before → after loop ('loop'). The build
// fails for a feature without one; see the coverage table in UPDATING.md.
// `gpuBitExact`: true only where the exactness audit
// (reviews/exactness-audit.md) marks the GPU lanes bit-identical to the CPU.
// The site says "same answer, any mode" only for those features.
const simplifiedMeshReport = 'benchmarks/reports/runs/2026-12-14-windows-simplification-gpu/primary.md';
const simplificationRow = (size, col) => ({
  file: simplifiedMeshReport, sourceRevision: 'f73aa1e7012a443041dbf8e2e2cbc3d99de87b5c', sizes: [size], row: size + ' ×1', col,
});
const simplificationColumn = col => ['Small', 'Medium', 'Huge', 'Giant'].map(size => simplificationRow(size, col));
const greedyReport = 'benchmarks/reports/runs/2026-12-14-windows-matched-simplification/primary.md';
// One case selects both GPU timestamps. The CPU and peer controls may have
// their own sources when the same input was too costly to rerun.
const hullSection = size => ['Small', 'Medium'].includes(size) ? /^hull .*2026-11-19/ : /^hull .*2026-11-29/;
const pairedCases = (id, sizes = SIZES, cpuSizes = sizes) => Object.fromEntries(sizes.map(size => [size, {
  file: id === 'simplify' ? greedyReport : pairedReport,
  row: `${id === 'simplify' ? 'Simplify' : id} ${size}`,
  section: id === 'hull' ? hullSection(size)
    : id === 'minkowski' && size === 'Medium' ? /^minkowski .*2026-11-30/ : undefined,
  cpu: cpuSizes.includes(size),
}]));
const greedyPeer = sizes => ({ file: greedyReport, sizes, row: size => `Simplify ${size}`, col: /^competitor ms$/ });
const hullPeer = (col, sizes = SIZES) => sizes.map(size => ({ file: pairedReport, section: hullSection(size), sizes: [size], row: `hull ${size}`, col }));

const giantHostReport = 'benchmarks/reports/runs/2026-12-15-windows-hull-split/primary.md';
const giantHostCell = (id, col) => ({ file: giantHostReport, sizes: ['Giant'], row: `${id} Giant`, col });

export const features = [
  {
    // The lead's full size table; its Giant x1 row is the lead.
    id: 'boolean',
    paired: pairedCases('boolean'),
    name: 'Mesh Boolean',
    plate: 'csg',
    animation: lead.animation,
    // Oriented triangles and position bits match. Face order and metadata can differ.
    gpuBitExact: false,
    workload: 'Exact-predicate surface Boolean, repeated on a prepared mesh: Difference with a fixed 30,400-triangle cutter, {{sizes.Giant}}',
    // The leads hold for repeated Booleans on a mesh prepared before the
    // clock. The separate first-call figures include preparation.
    condition: 'repeated Booleans on a prepared mesh',
    caption:
      'Exact-predicate surface Boolean, Difference of two closed meshes with a fixed 30,400-triangle cutter. Every decision is an exact predicate on the input coordinates; for closed, non-self-intersecting operands the output is closed, consistently oriented and edge-manifold, in every mode.',
    file: EXACT_BOOLEAN,
    // The second block of the three-mode section's per-size table.
    modesSection: true,
    sizeLocator: { unit: 'triangles', locator: { file: BOOLEAN_FILE, section: BOOLEAN_SUMMARY, col: /^input triangles$/ } },
    exact: preparedBooleanExact,
    lanes: {},
    competitors: {
      // Not re-run on 2026-11-15: the 2026-11-14 tables of the same harness.
      Trueform: measuredBooleanField('Trueform', ml32BoolTrueform('difference', (s) => `${s} x1`)),
      // MeshLib 3.2.0.29 through its Rust crate `meshlib` 3.2.0-29, in the
      // same holds as Crater's three lanes (q1/q2 at Small and Medium).
      MeshLib: measuredBooleanField('MeshLib', [r6Bool({ lane: /^competitor$/, binary: /^meshlib 3.2.0.29$/ }), ml32Bool('difference', (s) => `${s} x1`, ML329)]),
      // Manifold was in neither run: Section 12 reuse run.
      Manifold: measuredBooleanField('Manifold', { file: BOOLEAN_REUSE, row: (s) => `${s} x1 Difference`, col: /^manifold$/, where: { lane: /^gpu-cpu$/ } }),
    },
    note: 'Repeated Differences on prepared, closed meshes with a fixed 30,400-triangle cutter. The CPU and GPU-to-host calls return a host mesh. The fenced GPU call returns a drawable surface. Each peer times its operation and geometry export. In the earlier Giant cold-start benchmark, Crater took about {{time:facts.booleanColdCrater}} to prepare both meshes and return the first CPU result in host memory, including {{time:facts.booleanColdPrep}} for preparation and {{time:facts.booleanColdOneHit}} for the call. MeshLib took about {{time:facts.booleanColdMeshLib}} to import both meshes, run the first Difference and export flat vertex and triangle arrays. Both totals exclude fixture file I/O.',
    extra: {
      // Giant x10, the GPU first call, p95/p99, Union and Intersection:
      // Crater and MeshLib 3.2.0.29 from the same 2026-11-15 holds, Trueform
      // from its 2026-11-14 ones. p99 is a true p99 there (500 samples).
      // The full-size cutter stays on Section 10.
      giant10Cpu: ml32Bool('difference', 'giant x10', ML32_CPU),
      giant10Emit: ml32Bool('difference', 'giant x10', ML32_EMIT),
      giant10Resident: ml32Bool('difference', 'giant x10', ML32_GPU),
      giant10MeshLib: ml32Bool('difference', 'giant x10', ML329),
      giant10Trueform: ml32BoolTrueform('difference', 'giant x10'),
      giantResidentOneHit: ml32Bool('difference', 'giant x1', ML32_GPU, /^one-hit$/),
      giantResidentP95: ml32Bool('difference', 'giant x1', ML32_GPU, /^p95$/),
      giantResidentP99: ml32Bool('difference', 'giant x1', ML32_GPU, /^p99 \/ max$/),
      unionGiantEmit: ml32Bool('union', 'giant x1', ML32_EMIT),
      unionGiantMeshLib: ml32Bool('union', 'giant x1', ML329),
      unionGiantTrueform: ml32BoolTrueform('union', 'giant x1'),
      intersectionGiantEmit: ml32Bool('intersection', 'giant x1', ML32_EMIT),
      intersectionGiantMeshLib: ml32Bool('intersection', 'giant x1', ML329),
      intersectionGiantTrueform: ml32BoolTrueform('intersection', 'giant x1'),
      scaledGiantEmit: { section: FULL_RUN, row: 'Giant x1 scaled', col: /^after median$/, where: { op: /^difference$/, lane: /^gpu-cpu$/ } },
      scaledGiantTrueform: { section: FULL_RUN, row: 'Giant x1 scaled', col: /^trueform$/, where: { op: /^difference$/, lane: /^gpu-cpu$/ } },
    },
  },
  {
    id: 'cleanup',
    paired: pairedCases('cleanup'),
    name: 'Mesh cleanup',
    plate: 'cleanup',
    animation: { module: 'cleanup', cadence: 'loop', visual: 'Before → after: a fresh soup with duplicate faces, pulled apart; Crater welds it and the faces settle together' },
    gpuBitExact: true,
    workload: 'Exact weld, zero-area and duplicate removal',
    caption: 'Exact cleanup of an already-clean mesh (`clean_exact` options).',
    // Wave 15 (COMPETITOR_COVERAGE_W15_PROCESSING.md): lanes and all three
    // competitors from the same holds. MeshLib is the faster of its two
    // builders (exact `fromPointTriples` weld, or `uniteCloseVertices(0)`);
    // Manifold's import is its nearest path. On clean input every
    // competitor's output is bit-identical to Crater's. The soup note reads
    // the soup table, where MeshLib's `unite` variant returns a wrong result
    // and Manifold rejects the input: neither is read.
    file: W15_PROCESSING,
    lanes: w15Lanes(w15p, /^mesh cleanup: clean input/),
    competitors: {
      Trueform: w15p(/^mesh cleanup: clean input/, /^trueform$/),
      MeshLib: w15p(/^mesh cleanup: clean input/, /^meshlib$/),
      Manifold: w15p(/^mesh cleanup: clean input/, /^manifold/),
    },
    extra: {
      soupEmitGiant: w15p(/^mesh cleanup: soup input/, /^gpu-cpu$/, { row: 'Giant' }),
      soupTrueformGiant: w15p(/^mesh cleanup: soup input/, /^trueform$/, { row: 'Giant' }),
      soupLeadGiant: w15p(/^mesh cleanup: soup input/, /^fastest competitor/, { row: 'Giant', format: 'ratio' }),
    },
    note: 'On this clean input the GPU confirms the mesh is unchanged. The download reuses the host mesh.',
  },
  {
    id: 'segmentation',
    paired: pairedCases('segmentation', SIZES.slice(0, 1)),
    name: 'Segmentation',
    plate: 'segmentation',
    animation: { module: 'segmentation', cadence: 'frame', visual: 'The dihedral limit sweeps; the part is re-segmented every frame, one plaster tone per region' },
    gpuBitExact: true,
    workload: '35° dihedral regions, unseeded',
    caption: 'Unseeded segmentation at 35°, one mesh per call.',
    file: 'benchmarks/reports/GPU_SEGMENTATION_SCREEN.md',
    lanes: {
      cpu: segLane16(/^cpu-partition/),
      emit: segLane16(/^gpu-cpu/),
      resident: segLane16(/^gpu-only/),
    },
    competitors: {
      Trueform: 'n/a',
      MeshLib: segLane16(/^meshlib/, null),
    },
    extra: {
      fullReportGiant: { ...segLane16(/^cpu-only/), row: 'Giant x1' },
      partitionHugeLead: { ...segLane16(/^cpu-partition/), row: 'Huge x1', col: /^ml\/x$/, format: 'ratio' },
      partitionGiantLead: { ...segLane16(/^cpu-partition/), row: 'Giant x1', col: /^ml\/x$/, format: 'ratio' },
    },
    note: 'Both GPU modes produce face labels.',
    tableNote: 'CPU timings cover face labels. `segment_mesh` also returns region areas and boundaries.',
  },
  {
    id: 'geodesic',
    paired: pairedCases('geodesic'),
    name: 'Edge-graph geodesic distance',
    plate: 'geodesic',
    animation: { module: 'geodesic', cadence: 'frame', visual: 'One source walks over the body; the edge-graph field and its isolines are recomputed every frame' },
    gpuBitExact: true,
    workload: 'Edge-graph geodesic field from 4 sources, {{sizes.Giant}}',
    caption: 'Edge-graph geodesic distances from four sources, bit-identical on CPU and GPU.',
    file: 'benchmarks/reports/GPU_GEODESIC_SCREEN.md',
    sizeLocator: {
      unit: 'vertices',
      locator: { section: /^x1 \(ms/, col: /^scale$/, where: { lane: /cpu-only/ }, row: (s) => new RegExp(`^${s.toLowerCase()} \\(`) },
    },
    // The 2026-11-15 holds of MESHLIB_3_2_COMPARISON.md ("Graph geodesic"),
    // all three lanes and MeshLib from the same table. GPU -> CPU is the
    // `gpu-emit` lane there (one call, the field emitted into host memory in
    // the compute submission), not the pipelined lane of the wave-12 matrix.
    //
    // MeshLib: that table holds three MeshLib rows. 3.2.0.29 and 3.2.0.3 run
    // through the Rust crate, which adds a per-call cost the document names;
    // the C++ build 9009f675 pays none and is the fastest of the three at
    // every size. The site shows the fastest measured figure, so the lead is
    // the smaller, safer one. The 3.2.0.29 time is quoted in the note.
    lanes: {
      cpu: w14r('graph geodesic', ML32_CPU),
      emit: w14r('graph geodesic', ML32_EMIT),
      resident: w14r('graph geodesic', ML32_GPU),
    },
    competitors: {
      Trueform: 'n/a',
      MeshLib: w14r('graph geodesic', /^meshlib 9009f675/),
    },
    extra: {
      meshlib329Giant: w14r('graph geodesic', ML329),
    },
    note: 'Crater computes an f64 edge-graph field. MeshLib uses f32 through its C++ API.',
    tableNote: 'The MeshLib figure uses its C++ API.',
  },
  {
    id: 'distance',
    name: 'Distance field',
    plate: 'distance',
    animation: { module: 'distance', cadence: 'frame', visual: 'A field plane sweeps through the part; the distance grid is recomputed every frame' },
    gpuBitExact: false,
    workload: 'Unsigned, 64³ grid around the mesh',
    caption: 'Unsigned distance on a 64³ grid around the mesh, every value on the host for GPU → CPU.',
    file: measuredDistanceCases.Small.primary,
    exact: currentDistanceExact,
    lanes: {
      cpu: measuredDistance('cpu'),
      emit: measuredDistance('emit'),
      resident: measuredDistance('resident'),
    },
    competitors: {
      Trueform: measuredDistance('Trueform'),
      MeshLib: measuredDistance('MeshLib'),
    },
    note: 'Crater’s CPU projector selects the nearest source triangle in f64 and stores f32 distances. MeshLib uses `PointsToMeshProjector` and Trueform uses `tf::neighbor_search`.',
    tableNote: 'GPU distances were checked within 1e-5 of the mesh diagonal.',
  },
  {
    id: 'orientation',
    name: 'Orientation',
    plate: 'orientation',
    animation: { module: 'orientation', cadence: 'loop', visual: 'Before → after: new patches of faces flipped (hatched); Crater orients the mesh and they settle back' },
    gpuBitExact: true,
    workload: 'Orient a closed shell with a third of its faces flipped',
    caption: 'A closed shell with about a third of its faces flipped, oriented consistently and made positive, with per-face flip provenance.',
    // Wave 15 (COMPETITOR_COVERAGE_W15_PROCESSING.md, scrambled shell):
    // lanes and MeshLib in the same holds. MeshLib has no orientation call;
    // its composition (`fromTrianglesDuplicatingNonManifoldVertices`,
    // `findDisorientedFaces`, `flipOrientation`, `uniteCloseVertices`) is
    // its nearest path and returns Crater's faces bit for bit.
    // Trueform: `ensure_positive_orientation` leaves this shell
    // inconsistently oriented (a wrong result), so it is not compared; it
    // has no operation that orients a scrambled shell.
    file: W15_PROCESSING,
    lanes: w15Lanes(w15p, /^orientation \(scrambled shell\)/),
    competitors: {
      Trueform: 'n/a',
      MeshLib: w15p(/^orientation \(scrambled shell\)/, /^meshlib/),
    },
    note: 'MeshLib has no orientation call; its nearest path finds the disoriented faces and flips them, with the same result as Crater, in the same holds as Crater’s modes. Trueform’s `ensure_positive_orientation` does not orient this shell consistently, so it is not compared.',
  },
  {
    id: 'slice',
    paired: pairedCases('slice'),
    name: 'Plane slice',
    plate: 'slice',
    animation: { module: 'slice', cadence: 'frame', visual: 'A plane sweeps and tilts; the contour is recomputed every frame' },
    gpuBitExact: true,
    workload: 'Repeated slices of a prepared mesh, {{extra.segmentsGiant}} contour segments',
    condition: 'repeated slices of a prepared mesh',
    caption: 'Repeated slices of a prepared mesh with complete contours.',
    file: 'benchmarks/reports/GPU_PLANE_SLICE_SCREEN.md',
    sizeLocator: { unit: 'triangles', locator: { section: /^results/, col: /^triangles \/ segments/, n: 0 } },
    lanes: {},
    competitors: {
      Trueform: w15p(/^plane slice$/, /^trueform$/),
      MeshLib: [currentPreparedSlice(/^meshlib ms$/), quietPreparedSlice(/^meshlib ms$/), sliceFinal(/^meshlib 3\.2\.0\.29/)],
      Manifold: [currentPreparedSlice(/^manifold ms$/), quietPreparedSlice(/^manifold ms$/), w15p(/^plane slice$/, /^manifold$/)],
    },
    extra: {
      coldGiantBefore: { section: /^wave 16: cold slices/, row: 'Giant x1', col: /^median$/, where: { engine: /^crater cpu-only, base/ } },
      coldGiantAfter: { section: /^wave 16: cold slices/, row: 'Giant x1', col: /^median$/, where: { engine: /^crater cpu-only, new$/ } },
      segmentsGiant: { section: /^results/, col: /^triangles \/ segments/, n: 1, row: 'Giant x1', format: 'int' },
    },
    note: 'Both GPU modes return the same certified closed contours with source mappings.',
  },
  {
    id: 'minkowski',
    paired: pairedCases('minkowski', SIZES.slice(0, 2)),
    name: 'Minkowski sum',
    plate: 'minkowski',
    animation: { module: 'minkowski', cadence: 'frame', visual: 'Ball points stream in while the tetrahedron turns; the hull of all pairwise sums is recomputed every frame' },
    gpuBitExact: true,
    workload: 'Mesh points ⊕ icosahedron, {{sizes.Giant}}',
    caption: 'Convex sum of the fixture vertices and a 12-vertex icosahedron.',
    file: 'benchmarks/reports/GPU_MINKOWSKI_SCREEN.md',
    sizeLocator: { unit: 'pairs', locator: { section: /^lanes/, col: /^pairs$/, where: { lane: /^gpu-only/ } } },
    lanes: {
      cpu: [canonicalMinkowski(/^cpu ms$/), { sizes: ['Giant'], file: 'benchmarks/reports/runs/2026-11-19-windows-prepared-minkowski/native-x1.md', row: size => size, col: /^cpu$/ }],
      emit: 'n/a',
      resident: 'n/a',
    },
    competitors: {
      Trueform: 'n/a',
      MeshLib: 'n/a',
      Manifold: [
        { file: pairedReport, section: /^minkowski .*2026-11-30/, sizes: ['Medium'], row: 'minkowski Medium', col: /^manifold ms$/ },
        canonicalMinkowski(/^manifold ms$/),
        { sizes: ['Giant'], section: /^lanes/, col: [/^median$/, /^one-hit$/], where: { lane: /^manifold prepared/ } },
      ],
    },
    note: 'Manifold returns geometry only. Medium uses the November 30 measurements.',
    tableNote: 'The full device hull exceeds the pair limit at Huge and Giant.',
    extra: {
      groupedMedium: { section: /^2026-11-08 \(wave 8\): depth-first direct/, rowCol: /^case$/, row: 'Medium x10', col: /^median ms$/, where: { hold: /^1\b/, lane: /^gpu-cpu-group$/, arm: /^depth-first$/ } },
      groupedMediumLead: { section: /^2026-11-08 \(wave 8\): depth-first direct/, rowCol: /^case$/, row: 'Medium x10', col: /^vs manifold/, where: { hold: /^1\b/, lane: /^gpu-cpu-group$/, arm: /^depth-first$/ } },
      groupedGiant: { section: /^matrix at head/, row: 'Giant x10', col: /^median$/, where: { lane: /grouped/ } },
    },
  },
  {
    id: 'levelset',
    paired: pairedCases('levelset', SIZES.slice(0, 3)),
    name: 'Level sets',
    plate: 'levelset',
    animation: { module: 'levelset', cadence: 'frame', visual: 'The gyroid shell breathes; the isosurface is extracted from the sampled field every frame' },
    gpuBitExact: true,
    workload: 'Isosurface of a dense field, {{sizes.Giant}}',
    caption: 'Isosurface of a dense field. Crater’s Freudenthal extraction emits about 3× the triangles of MeshLib’s marching cubes.',
    sizeText: {
      file: 'benchmarks/reports/GPU_LEVEL_SET_SCREEN.md',
      unit: '',
      text: /\*\*Sizes:\*\* small (\d+³) samples, medium (\d+³), huge (\d+³), giant (\d+³)/,
      suffix: ' samples',
    },
    file: LS,
    lanes: {
      cpu: lsLane16(/^cpu-only \(cpu\)$/, /^new$/),
      emit: lsLane16(/^gpu-cpu \(gpu->cpu\)$/, /\(default\)/),
      resident: lsLane16(/^gpu-only \(gpu preview\)$/, /^new$/),
    },
    competitors: {
      Trueform: 'n/a',
      MeshLib: lsLane16(/^meshlib 3\.2\.0\.29$/),
      Manifold: w15p(/^level sets/, /^manifold/),
    },
    note: 'The GPU extracts the surface from sampled values. Manifold samples the field on its own grid.',
    extra: {
      // Giant x10, GPU -> CPU on its default (GPU) route, wave 16 same holds.
      giant10Emit: lsLane16x10(/^gpu-cpu \(gpu->cpu\)$/, /\(default\)/),
      giant10EmitFps: lsLane16x10(/^gpu-cpu \(gpu->cpu\)$/, /\(default\)/, { format: 'fps' }),
      giant10EmitKm: lsLane16x10(/^gpu-cpu \(gpu->cpu\)$/, /\(default\)/, { format: 'km' }),
      giant10VsMeshLib: lsLane16x10(/^gpu-cpu \(gpu->cpu\)$/, /\(default\)/, { col: /^ml\/x$/, format: 'ratio' }),
    },
  },
  {
    id: 'crease',
    name: 'Crease edges',
    plate: 'csg',
    animation: { module: 'crease', cadence: 'frame', visual: 'A turned knob with chamfers and fillets of mixed sizes; the crease angle sweeps from 10° to 74° and the crease edges are recomputed every frame, in ink' },
    gpuBitExact: true,
    workload: 'Every edge sharper than 30°',
    caption: 'Crease edges at 30°: exactly the CPU’s crease list, in every mode.',
    file: 'benchmarks/reports/GPU_CREASE_EDGES_SCREEN.md',
    // Wave 15 (COMPETITOR_COVERAGE_W15_SURFACE.md, 30 degrees): the exact
    // path's three lanes, Trueform `make_sharp_edges` (manifold edge link
    // built before the clock) and MeshLib `findCreaseEdges` in the same
    // holds. The x10 note keeps the screen's own 2026-11-07 matrix (Crater
    // only).
    lanes: w15Lanes(originalCrease, /^crease edges at 30 degrees: medians/),
    competitors: {
      Trueform: originalCrease(/^crease edges at 30 degrees: medians/, /^trueform$/),
      MeshLib: originalCrease(/^crease edges at 30 degrees: medians/, /^meshlib$/),
    },
    note: 'Trueform `make_sharp_edges` and MeshLib `findCreaseEdges` on the same meshes, in the same holds as Crater’s three modes.',
    extra: {
      denseEmitGiant: w15s(/^crease edges at 0\.25 degrees: medians/, /^gpu-cpu$/, { row: 'Giant x1' }),
      denseTrueformGiant: w15s(/^crease edges at 0\.25 degrees: medians/, /^trueform$/, { row: 'Giant x1' }),
      residentGiant10: { section: /^update 2026-11-07: exactly/, row: 'Giant x10', col: /^l1 gpu-only med/, n: 1 },
      cpuGiant10: { section: /^update 2026-11-07: exactly/, row: 'Giant x10', col: /^l3 cpu-only/ },
    },
  },
  {
    id: 'adjacency',
    paired: pairedCases('adjacency', SIZES.slice(0, 1)),
    name: 'Adjacency',
    plate: 'remesh',
    animation: { module: 'adjacency', cadence: 'frame', visual: 'A bite moves over the part; the incidence is rebuilt every frame and the boundary edges drawn in ink' },
    gpuBitExact: true,
    workload: 'Edge-to-face incidence, compressed rows',
    caption: 'Canonical edge-to-face incidence (CSR), one mesh per call.',
    file: W15_QUERIES,
    lanes: {
      cpu: [hostRouteLane('adjacency', 'cpu-only'), w15q(/^adjacency$/, /^cpu-only$/)],
      emit: [mediumAdjacency(/^current crater /), hostRoute('adjacency', /^head gpu-cpu$/), w15q(/^adjacency$/, /^gpu-cpu$/)],
      resident: [hostRouteLane('adjacency', 'gpu-only'), w15q(/^adjacency$/, /^gpu-only$/)],
    },
    competitors: {
      Trueform: [mediumAdjacency(/^trueform /), w15q(/^adjacency$/, /^trueform$/)],
      MeshLib: [mediumAdjacency(/^meshlib /), hostRoute('adjacency', /^meshlib$/), w15q(/^adjacency$/, /^meshlib$/)],
    },
    note: 'Crater returns sorted adjacency lists. MeshLib builds a half-edge mesh.',
    tableNote: 'MeshLib builds a half-edge structure. Crater and Trueform also return sorted adjacency lists.',
    extra: {
      reuseGiant: { section: /^adjacency$/, table: /^gpu-cpu \(reused outputs\)$/, row: 'Giant', col: /^gpu-cpu \(reused outputs\)$/, n: 1 },
    },
  },
  {
    id: 'components',
    paired: pairedCases('components', SIZES.slice(0, 1)),
    name: 'Connected components',
    plate: 'orientation',
    animation: { module: 'components', cadence: 'frame', visual: 'Two slabs cut through the part; the components are relabelled every frame, one tone each' },
    gpuBitExact: true,
    workload: 'Edge-connected component label per triangle',
    caption: 'Edge-connected component labels, one per triangle, and the component count, one mesh per call.',
    file: W15_QUERIES,
    lanes: {
      cpu: [componentsSmall(/^cpu$/), w15q(/^connected components$/, /^cpu-only$/)],
      emit: [componentsSmall(/^gpu to cpu$/), w15q(/^connected components$/, /^gpu-cpu$/)],
      resident: [componentsSmall(/^gpu resident$/), w15q(/^connected components$/, /^gpu-only$/)],
    },
    competitors: {
      Trueform: [componentsSmall(/^trueform$/), w15q(/^connected components$/, /^trueform$/)],
      MeshLib: [componentsSmall(/^meshlib$/), w15q(/^connected components$/, /^meshlib$/)],
      Manifold: [componentsSmall(/^manifold$/), w15q(/^connected components$/, /^manifold$/)],
    },
    note: 'Each GPU call produces triangle component labels. MeshLib uses prepared topology.',
  },
  {
    id: 'sampling',
    name: 'Surface sampling',
    plate: 'remesh',
    animation: { module: 'sampling', cadence: 'frame', visual: 'A new seed every frame and a breathing count; area-weighted samples as ink points' },
    gpuBitExact: true,
    workload: 'One sample per triangle, positions returned',
    caption: 'Area-weighted surface samples, one per triangle of the fixture, prepared once; GPU → CPU returns the positions, bit for bit the CPU’s.',
    file: W15_POINTS,
    // Wave 15 (COMPETITOR_COVERAGE_W15_POINTS.md section 3, hold h8): the
    // positions-only emit against MeshLib `meshToDensePointCloud` without
    // normals, the like-for-like output, all lanes in the same hold. MeshLib
    // is a covering sampler chosen by a radius, not an area-weighted one; its
    // radius was bisected to Crater's sample count. Trueform has no sampler
    // (doc: "What each library offers").
    lanes: w15Lanes(w15pt, /^positions only, like for like/),
    competitors: {
      Trueform: 'n/a',
      MeshLib: w15pt(/^positions only, like for like/, /^meshlib 3\.2\.0\.29$/),
    },
    note: 'MeshLib 3.2.0.29 `meshToDensePointCloud` without normals, its radius bisected until it returns as many points as Crater samples: a covering set chosen by a radius rather than an area-weighted draw, with no seed or provenance. Crater’s positions are bit for bit the CPU’s and keep their order; the provenance of every sample stays on the GPU. Preparation builds, sorts and scans its area records in parallel, which cut a one-shot preparation at Giant ×1 from about {{time:extra.prepOldGiant}} to about {{time:extra.prepNewGiant}}. Trueform has no surface sampler.',
    extra: {
      prepOldGiant: { file: 'benchmarks/reports/GPU_SURFACE_SAMPLING_SCREEN.md', section: /^parallel preparation/, col: /^preparation ms/, n: 0, row: 'Giant x1', format: 'int' },
      prepNewGiant: { file: 'benchmarks/reports/GPU_SURFACE_SAMPLING_SCREEN.md', section: /^parallel preparation/, col: /^preparation ms/, n: 2, row: 'Giant x1', format: 'int' },
    },
    tableNote: 'MeshLib’s covering sampler matches the sample count and omits normals.',
  },
  {
    id: 'icp',
    paired: pairedCases('icp'),
    name: 'Rigid registration (ICP)',
    plate: 'csg',
    animation: { module: 'icp', cadence: 'frame', visual: 'A misplaced scan registers onto the part; every frame reruns ICP with one more iteration allowed' },
    gpuBitExact: false,
    workload: 'Point-to-surface ICP, up to 4,096 samples, 50 iterations',
    caption: 'Rigid point-to-surface ICP, one registration per call; GPU results match the CPU transform within 1e-4.',
    file: 'benchmarks/reports/GPU_RIGID_ICP_SCREEN.md',
    exact: w16Exact('rigid'),
    lanes: {
      cpu: w16Icp(/^crater cpu-only, new$/),
      emit: w16Icp(/^crater gpu-cpu, new$/),
      resident: w16Icp(/^crater gpu-only, new$/),
    },
    competitors: {
      Trueform: { json: (s) => `benchmarks/reports/runs/2026-11-07-windows-icp/tf-rigid-${s.toLowerCase()}-x1.json`, key: 'median_ms' },
      MeshLib: w16Icp(/^meshlib 3\.2\.0\.29$/),
    },
    extra: {
      batchGiant: { section: /^matrix \(2026-11-07/, col: /^med \/ p95/, where: { lane: /^gpu-cpu, batch$/ }, row: 'Giant x10' },
      batchGiantVsTrueform: { section: /^matrix \(2026-11-07/, col: /^vs trueform/, where: { lane: /^gpu-cpu, batch$/ }, row: 'Giant x10' },
      batchMedium: { section: /^before\/after matrix \(2026-11-08/, row: 'Medium x10', col: /^after med \/ p95/, where: { lane: /^gpu-cpu, batch$/ } },
      batchMediumFps: { section: /^before\/after matrix \(2026-11-08/, row: 'Medium x10', col: /^after med \/ p95/, where: { lane: /^gpu-cpu, batch$/ }, format: 'fps' },
      batchMediumVsCpu: { section: /^before\/after matrix \(2026-11-08/, row: 'Medium x10', col: /^vs cpu/, where: { lane: /^gpu-cpu, batch$/ }, format: 'ratio', digits: 0 },
      batchMediumVsTrueform: { section: /^before\/after matrix \(2026-11-08/, row: 'Medium x10', col: /^vs trueform/, where: { lane: /^gpu-cpu, batch$/ }, format: 'ratio' },
    },
    note: 'Crater runs 50 iterations. With the same cap MeshLib reported 51. The GPU transform agrees with the CPU within 1e-4.',
  },
  {
    id: 'icpplane',
    name: 'Point-to-plane registration',
    plate: 'csg',
    animation: { module: 'icpplane', cadence: 'frame', visual: 'A misplaced scan registers onto the bell by its tangent planes; every frame reruns point-to-plane ICP with one more iteration allowed' },
    // Every closest-triangle decision is the CPU's; the pose is f32 on the
    // GPU, within 1e-4 of the CPU transform.
    gpuBitExact: false,
    workload: 'Point-to-plane ICP, 4,096 samples, exact closest-triangle ties',
    caption: 'Rigid point-to-plane ICP, one registration per call. On the GPU every closest-triangle decision is the CPU’s, ties included; the transform matches the CPU’s within 1e-4 with the same termination and iteration count.',
    file: 'benchmarks/reports/GPU_POINT_TO_PLANE_ICP_SCREEN.md',
    exact: currentPointPlaneExact,
    lanes: {
      cpu: [...currentPointPlaneCells(/^crater cpu$/), w16Icp(/^crater cpu-only, new$/)],
      emit: [...currentPointPlaneCells(/^crater gpu→cpu$/), w16Icp(/^crater gpu-cpu, new$/)],
      resident: [...currentPointPlaneCells(/^crater gpu resident$/), w16Icp(/^crater gpu-only, new$/)],
    },
    competitors: {
      Trueform: { json: (s) => `benchmarks/reports/runs/2026-11-07-windows-icp/tf-plane-${s.toLowerCase()}-x1.json`, key: 'median_ms' },
      MeshLib: [...currentPointPlaneCells(/^meshlib$/), w16Icp(/^meshlib 3\.2\.0\.29$/)],
    },
    extra: {
      batchHuge: { file: SCORECARD, section: /^point-to-plane icp \(row 37\)/, row: 'Huge x10', col: /^gpu-cpu, batch$/, n: 1 },
      batchHugeCpu: { file: SCORECARD, section: /^point-to-plane icp \(row 37\)/, row: 'Huge x10', col: /^cpu-only$/, n: 1 },
      batchMedium: { section: /^before\/after matrix \(2026-11-08/, row: 'Medium x10', col: /^after med \/ p95/, where: { lane: /^gpu-cpu, batch$/ } },
      batchMediumFps: { section: /^before\/after matrix \(2026-11-08/, row: 'Medium x10', col: /^after med \/ p95/, where: { lane: /^gpu-cpu, batch$/ }, format: 'fps' },
      batchMediumCpu: { section: /^before\/after matrix \(2026-11-08/, row: 'Medium x10', col: /^after med \/ p95/, where: { lane: /^cpu-only$/ } },
      batchMediumVsCpu: { section: /^before\/after matrix \(2026-11-08/, row: 'Medium x10', col: /^vs cpu/, where: { lane: /^gpu-cpu, batch$/ }, format: 'ratio' },
      batchMediumVsTrueform: { section: /^before\/after matrix \(2026-11-08/, row: 'Medium x10', col: /^vs trueform/, where: { lane: /^gpu-cpu, batch$/ }, format: 'ratio' },
      batchSmall: { section: /^before\/after matrix \(2026-11-08/, row: 'Small x10', col: /^after med \/ p95/, where: { lane: /^gpu-cpu, batch$/ } },
      batchSmallFps: { section: /^before\/after matrix \(2026-11-08/, row: 'Small x10', col: /^after med \/ p95/, where: { lane: /^gpu-cpu, batch$/ }, format: 'fps' },
      batchSmallVsTrueform: { section: /^before\/after matrix \(2026-11-08/, row: 'Small x10', col: /^vs trueform/, where: { lane: /^gpu-cpu, batch$/ }, format: 'ratio' },
    },
    note: 'Crater and MeshLib 3.2.0.29 ran in the same holds on a heavily loaded host. MeshLib converged after three iterations. Crater took 19 iterations at Small and 11 at larger sizes. Trueform 0.9.17 used Crater’s iteration counts in a separate hold. GPU lanes keep the CPU’s closest-triangle choices and match its transform within 1e-4.',
  },
  {
    id: 'collision',
    paired: pairedCases('collision'),
    name: 'Collision pairs',
    plate: 'csg',
    animation: { module: 'collision', cadence: 'frame', visual: 'A second solid passes through the part; every colliding pair is recomputed every frame, faces hatched' },
    gpuBitExact: false,
    workload: 'Every colliding triangle pair of two meshes',
    caption: 'All colliding source-triangle pairs in sorted order, on the host or in a certified device buffer.',
    file: W15_QUERIES,
    // The W15 host-return and rival columns use their original matched visits.
    lanes: {},
    competitors: {
      Trueform: w15q(/^collision pairs$/, /^trueform$/),
      MeshLib: w15q(/^collision pairs$/, /^meshlib$/),
    },
    note: 'The two GPU timings cover the same intersecting triangle pairs in the prepared meshes.',
  },
  {
    id: 'offset',
    paired: pairedCases('offset'),
    name: 'Offset check',
    plate: 'remesh',
    animation: { module: 'offset', cadence: 'loop', visual: 'Before → after: a new offset distance each loop; the surface glides out or in and the exact embedding check reports its verdict' },
    gpuBitExact: true,
    workload: 'Exact embedding check of a 0.01 surface offset',
    caption: 'Surface offset with an exact embedding check.',
    file: 'benchmarks/reports/GPU_OFFSET_EMBEDDING_SCREEN.md',
    lanes: {},
    competitors: {
      Trueform: 'n/a',
      MeshLib: 'n/a',
    },
    note: 'The 0.01 offset includes an exact embedding check and a complete contact report.',
  },
  // Mesh queries: wave 15's three lanes against every competitor that offers
  // the query (4,096 queries per call). f32 on the GPU, within tolerance of
  // the CPU (exactness audit rows 1 and 2).
  {
    id: 'closest',
    name: 'Closest point',
    plate: 'csg',
    animation: { module: 'closest', cadence: 'frame', visual: 'A ring of query points orbits the part; every frame Crater finds each closest surface point, drawn as an ink tie' },
    gpuBitExact: false,
    workload: '4,096 closest-point queries per call',
    caption: 'The closest surface point for each of 4,096 query points; f32 on the GPU, within 2e-5 of the CPU.',
    file: W15_QUERIES,
    // Wave 15 (COMPETITOR_COVERAGE_W15_QUERIES.md): the three lanes, Trueform
    // and MeshLib in the same holds, trees prepared before the clock.
    lanes: w15Lanes(w15q, /^closest point$/),
    competitors: {
      Trueform: w15q(/^closest point$/, /^trueform$/),
      MeshLib: w15q(/^closest point$/, /^meshlib$/),
    },
    note: 'Trueform 0.9.17 and MeshLib 3.2.0.29 on the same 4,096 query points and prepared trees, in the same holds as Crater’s three modes. GPU times include the submit and fence round trip of one call.',
  },
  // Mesh queries: wave 15's three lanes against every competitor that offers
  // the query (4,096 queries per call). f32 on the GPU, within tolerance of
  // the CPU (exactness audit rows 1 and 2).
  {
    id: 'rays',
    name: 'First-hit rays',
    plate: 'csg',
    animation: { module: 'rays', cadence: 'frame', visual: 'A scanner orbits the part and casts a block of rays every frame; the first hits are drawn as fading ink points' },
    gpuBitExact: false,
    workload: '4,096 first-hit rays per call',
    caption: 'The first hit of each of 4,096 rays, with a watertight edge test on the GPU; f32, within 2e-5 of the CPU.',
    file: W15_QUERIES,
    // The re-measure of 2026-11-16 (COMPETITOR_COVERAGE_W15_QUERIES.md,
    // "Re-measured with the one-submission emit", GPU_FIRST_HIT_GPU_CPU_W15.md):
    // gpu-cpu is `raycast_first_download` (one submission, rows bit-identical
    // to the old resident + download path); the three lanes and MeshLib
    // `multiRayMeshIntersect` alternate in the same holds. Hold sb2 (the
    // lower-load one, the first figure of each cell; sb1 in parentheses).
    // Trueform and Manifold were not re-run and keep the wave 15 coverage
    // holds; neither is the fastest at any size. Manifold's Huge and Giant
    // cells ran in their own holds (one call takes 15 to 78 s).
    lanes: {
      cpu: [sourceRays(/^cpu ms$/), RAYS_REMEASURE(/^cpu-only$/)],
      emit: [sourceRays(/^gpu to cpu ms$/), RAYS_REMEASURE(/^gpu-cpu \(one-submission emit\)$/)],
      resident: [sourceRays(/^fenced gpu ms$/), RAYS_REMEASURE(/^gpu-only$/)],
    },
    competitors: {
      Trueform: w15q(/^first-hit rays$/, /^trueform$/),
      MeshLib: [sourceRays(/^meshlib ms$/), RAYS_REMEASURE(/^meshlib$/)],
      Manifold: w15q(/^first-hit rays$/, /^manifold$/),
    },
    note: 'Crater and MeshLib 3.2.0.29 `multiRayMeshIntersect` use the same 4,096 rays and prepared trees. GPU → CPU downloads all hits in one submission. Trueform 0.9.17 and Manifold `RayCast` use the original coverage holds.',
    extra: {
      pipelinedGiant: RAYS_REMEASURE(/^gpu-cpu-pipelined/, { row: 'Giant' }),
    },
  },
  // Mesh queries: wave 15's three lanes against every competitor that offers
  // the query (4,096 queries per call). f32 on the GPU, within tolerance of
  // the CPU (exactness audit rows 1 and 2).
  {
    id: 'signed',
    name: 'Signed distance',
    plate: 'csg',
    animation: { module: 'signed', cadence: 'frame', visual: 'A sheet of points sweeps through the part; every frame Crater signs each point inside or outside and measures its distance' },
    gpuBitExact: false,
    workload: '4,096 signed-distance queries per call, exact EvenOdd sign',
    caption: 'Signed distance of 4,096 query points with the default EvenOdd rule: the inside/outside sign is exact, and the GPU returns the CPU’s sign bit for bit; distances are f32 on the GPU, within 1e-5 of the CPU.',
    // The exact-containment re-measure (random queries, first table):
    // cells are median / p95 / p99, so n 0 is the median.
    file: W15_QUERIES,
    // Wave 15 (COMPETITOR_COVERAGE_W15_QUERIES.md): the section's second lead
    // table (`nth: 1`), Crater's exact-sign EvenOdd rule against the same
    // competitor runs; the first table is the OrientedSheet rule.
    lanes: w15Lanes((section, col) => w15q(section, col, { nth: 1 }), /^signed distance$/),
    competitors: {
      Trueform: w15q(/^signed distance$/, /^trueform$/, { nth: 1 }),
      MeshLib: w15q(/^signed distance$/, /^meshlib$/, { nth: 1 }),
    },
    note: 'Trueform 0.9.17 and MeshLib 3.2.0.29 on the same query points and prepared trees, in the same holds as Crater’s three modes; each has one sign rule. Crater’s EvenOdd sign is exact in every mode.',
  },
  // Mesh queries: wave 15's three lanes against every competitor that offers
  // the query (4,096 queries per call). f32 on the GPU, within tolerance of
  // the CPU (exactness audit rows 1 and 2).
  {
    id: 'refit',
    paired: pairedCases('refit'),
    name: 'Moving-mesh queries',
    plate: 'csg',
    animation: { module: 'refit', cadence: 'frame', visual: 'The part ripples; every frame Crater refits its search tree to the new positions and casts the rays again' },
    gpuBitExact: false,
    workload: 'Position update and refit, then 4,096 first-hit rays',
    caption: 'One frame of a deforming mesh: new positions, a refitted search tree, then 4,096 first-hit rays; f32 on the GPU, within tolerance of the CPU.',
    file: W15_QUERIES,
    // Wave 15 (COMPETITOR_COVERAGE_W15_QUERIES.md, "Refittable queries"): the
    // second lead table (`nth: 1`) is refit + first-hit rays; the first is
    // refit + closest point (tableNote). Manifold moves vertices only through
    // `WarpBatch` (a copy with a rebuilt collider), measured as its route.
    lanes: w15Lanes((section, col) => w15q(section, col, { nth: 1 }), /^refittable queries$/),
    competitors: {
      Trueform: w15q(/^refittable queries$/, /^trueform$/, { nth: 1 }),
      MeshLib: w15q(/^refittable queries$/, /^meshlib$/, { nth: 1 }),
      // Only the rays table has a Manifold column, so it is the first match.
      Manifold: w15q(/^refittable queries$/, /^manifold$/),
    },
    note: 'Each call updates all positions and casts 4,096 rays. Both GPU modes use the same traversal.',
    extra: {
      closestEmitGiant: w15q(/^refittable queries$/, /^gpu-cpu$/, { row: 'Giant' }),
      closestMeshLibGiant: w15q(/^refittable queries$/, /^meshlib$/, { row: 'Giant' }),
      closestLeadGiant: w15q(/^refittable queries$/, /^crater gpu-cpu lead$/, { row: 'Giant', format: 'ratio' }),
    },
  },
  // Point clouds: the three-lane matrices of the kNN and normal screens
  // (2026-11-07, deformed-sphere vertex clouds, 4,096 queries for kNN). f32
  // on the GPU, tested within 1e-5 of the CPU (exactness audit: TOL).
  {
    id: 'knn',
    name: 'k nearest neighbours',
    plate: 'csg',
    animation: { module: 'knn', cadence: 'frame', visual: 'A ring of probes drifts through a cloud of surface samples; every frame each probe is tied to its k nearest samples' },
    gpuBitExact: false,
    workload: '4,096 queries, k = 8',
    caption: 'The 8 nearest samples of each of 4,096 query points, sorted by distance; f32 on the GPU, every rank within 1e-5 of the CPU.',
    file: 'benchmarks/reports/GPU_POINTCLOUD_KNN_SCREEN.md',
    sizeText: {
      file: 'benchmarks/reports/GPU_POINTCLOUD_KNN_SCREEN.md',
      text: /\(Small ([\d,]+), Medium ([\d,]+), Huge\s+([\d,]+), Giant ([\d,]+) points\)/,
      suffix: ' points',
    },
    lanes: {
      cpu: { section: /^three-lane matrix/, row: (s) => `K=8 ${s} x1`, col: /^cpu-only med/ },
      emit: { section: /^three-lane matrix/, row: (s) => `K=8 ${s} x1`, col: /^gpu-cpu med/ },
      resident: { section: /^three-lane matrix/, row: (s) => `K=8 ${s} x1`, col: /^gpu-only med/ },
    },
    competitors: {
      Trueform: { section: /^three-lane matrix/, row: (s) => `K=8 ${s} x1`, col: /^trueform med/ },
      MeshLib: 'n/a',
    },
    note: 'Trueform 0.9.17 `tf::neighbor_search` on its AABB tree, TBB-parallel over the queries, rows in a host array. MeshLib offers the single nearest sample only (k = 1), so it has no k = 8 row.',
    extra: {
      groupGiant: { section: /^three-lane matrix/, row: 'K=8 giant x10', col: /^gpu-cpu med/ },
      groupGiantTrueform: { section: /^three-lane matrix/, row: 'K=8 giant x10', col: /^trueform med/ },
    },
  },
  {
    id: 'normals',
    name: 'Point normals',
    plate: 'csg',
    animation: { module: 'normals', cadence: 'frame', visual: 'A rippling cloud of surface samples; every frame Crater re-indexes it and fits a PCA normal to every sample, drawn as ink strokes' },
    gpuBitExact: false,
    workload: 'One PCA normal per sample, 16 neighbours',
    caption: 'A PCA plane through the 16 nearest neighbours of every sample of the cloud, canonical orientation; f32 on the GPU, within tolerance of the CPU.',
    file: W15_SURFACE,
    // Same deformed-sphere vertex clouds as the kNN screen.
    sizeText: {
      file: 'benchmarks/reports/GPU_POINTCLOUD_KNN_SCREEN.md',
      text: /\(Small ([\d,]+), Medium ([\d,]+), Huge\s+([\d,]+), Giant ([\d,]+) points\)/,
      suffix: ' points',
    },
    // Wave 15 (COMPETITOR_COVERAGE_W15_SURFACE.md, "Point normals"): the three
    // lanes and MeshLib in the same holds. Trueform has no point-cloud normal
    // estimation (`compute_point_normals` averages mesh face normals).
    lanes: w15Lanes(w15s, /^point normals: medians/),
    competitors: {
      Trueform: 'n/a',
      MeshLib: w15s(/^point normals: medians/, /^meshlib$/),
    },
    note: 'MeshLib 3.2.0.29 `findNClosestPointsPerPoint(16)` with `makeUnorientedNormals`, its tree built before the clock as Crater’s index is, in the same holds as Crater’s three modes. Trueform has no point-cloud normal estimation. Small clouds are best on the CPU; from Medium up the GPU leads.',
  },
  // Mesh normals, wave 15 (MESH_NORMALS_W15.md): exact GPU kernels. The
  // lanes come from the summary table ("cpu" is the faster of `cpu-only`
  // and `cpu-prepared`; the GPU lanes are the slower of two observations),
  // each competitor from its kind's medians table in the same holds (the
  // faster of its two observations). Face, area-weighted and uniform return
  // the CPU's bits on every lane; angle-weighted keeps the earlier GPU
  // kernel, whose `atan2` differs, and its GPU -> CPU lane is the download.
  {
    id: 'facenormals',
    paired: pairedCases('facenormals'),
    name: 'Face normals',
    plate: 'csg',
    animation: { module: 'facenormals', cadence: 'loop', visual: 'Line segments at triangle centres show the face normals' },
    gpuBitExact: true,
    workload: 'One unit normal per triangle, {{sizes.Giant}}',
    caption: 'One unit normal per triangle of the deformed sphere; every mode returns the CPU’s bits.',
    file: NORMALS,
    lanes: {},
    competitors: {
      Trueform: [{ file: W16, section: /^face normals: medians/, col: /^trueform$/, sizes: W16_SIZES }, ...normalsRival('face normals', /^trueform$/, true)],
      MeshLib: normalsRival('face normals', /^meshlib$/, true),
      Manifold: 'n/a',
    },
    extra: {
      // GPU -> CPU at Huge, the lowest and highest hold of the three.
      hugeEmitLow: normalsSpread16('Huge', 'gpu-cpu', /^lowest$/),
      hugeEmitHigh: normalsSpread16('Huge', 'gpu-cpu', /^highest$/),
      // GPU -> CPU at Giant: ahead in every hold, lowest and highest.
      giantEmitLow: normalsSpread16('Giant', 'gpu-cpu', /^lowest$/),
      giantEmitHigh: normalsSpread16('Giant', 'gpu-cpu', /^highest$/),
    },
    note: 'Trueform and MeshLib compute one normal per face.',
  },
  {
    id: 'vertexnormals',
    paired: pairedCases('vertexnormals'),
    name: 'Vertex normals',
    plate: 'csg',
    animation: { module: 'vertexnormals', cadence: 'loop', visual: 'The model shows area, uniform and angle-weighted vertex normals' },
    gpuBitExact: true,
    workload: 'Area-weighted (the default), one normal per vertex',
    caption: 'Area-weighted vertex normals, the default `VertexNormalWeighting::Area`: each incident face adds its cross product. Every mode returns the CPU’s bits.',
    file: NORMALS,
    lanes: {},
    competitors: {
      Trueform: 'n/a',
      MeshLib: [measuredAreaMedium('meshlib:vert-normals'), ...normalsRival('vertex normals, area-weighted', /^meshlib$/, true)],
      Manifold: 'n/a',
    },
    note: 'Area-weighted vertex normals with prepared incidence.',
  },
  // The other two weightings: tables on the vertex normals page only
  // (`variantOf`), not operations of their own.
  {
    id: 'vertexnormalsuniform',
    paired: pairedCases('vertexnormalsuniform'),
    variantOf: 'vertexnormals',
    name: 'Vertex normals, uniform',
    plate: 'csg',
    animation: null,
    gpuBitExact: true,
    workload: 'Uniform weighting, one normal per vertex',
    caption: 'Uniform weighting (`VertexNormalWeighting::Uniform`): every incident face adds its unit normal. Every mode returns the CPU’s bits.',
    file: NORMALS,
    lanes: {},
    competitors: {
      // `tf::compute_point_normals` on prepared topology (its one-shot form is slower).
      Trueform: normalsRival('vertex normals, uniform', /^trueform$/, true),
      MeshLib: 'n/a',
      Manifold: 'n/a',
    },
    note: 'Uniform vertex normals with prepared topology.',
    tableNote: 'Trueform uses prepared topology.',
    extra: {
      // Round 1's Huge Trueform median (quieter host); round 2's doc reads the
      // Huge GPU cell as level against it, not won.
      trueformHugeQuiet: { file: NORMALS, section: /^vertex normals, uniform: medians/, row: 'Huge x1', col: /^trueform$/ },
    },
  },
  {
    id: 'vertexnormalsangle',
    variantOf: 'vertexnormals',
    name: 'Vertex normals, angle-weighted',
    plate: 'csg',
    animation: null,
    gpuBitExact: false,
    workload: 'Angle weighting, one normal per vertex',
    caption: 'Angle weighting (`VertexNormalWeighting::Angle`): each incident face adds its unit normal times its corner angle. GPU → CPU downloads the GPU’s field, which is not the CPU’s bits (`atan2` differs).',
    file: NORMALS,
    lanes: normalsLanes(/^vertex normals, angle-weighted$/),
    exact: normalsExact(/^vertex normals, angle-weighted$/),
    competitors: {
      Trueform: 'n/a',
      MeshLib: normalsRival('vertex normals, angle-weighted', /^meshlib$/),
      // `CalculateNormals(0, 180)`, which copies the mesh into a new Manifold.
      Manifold: normalsRival('vertex normals, angle-weighted', /^manifold$/),
    },
    note: 'MeshLib 3.2.0.29 `computePerVertPseudoNormals` and Manifold `CalculateNormals`, in the same holds.',
    tableNote: 'GPU and CPU results can differ in rounding.',
  },
  // Subdivision: Loop keeps the wave-2 three-lane tables of the Loop screen
  // (2026-11-07, deformed-sphere fixtures); no competitor has Loop. Midpoint
  // takes wave 15's coverage holds.
  // Loop is bitwise by construction since 2026-11-07 (certified sums with a
  // software-binary64 fallback, correctly rounded normalization), asserted
  // with to_bits on Vulkan and D3D12 FXC/DXC on the 4090 and WARP; audit row
  // 11 marks it BIT-EXACT. Midpoint is tested bitwise.
  {
    id: 'subdivision',
    name: 'Loop subdivision',
    plate: 'csg',
    animation: { module: 'subdivision', cadence: 'frame', visual: 'A low-poly wet-floor sign twists as a coarse cage; every frame Crater Loop-subdivides it again, stepping through levels 0 → 1 → 2 → 3' },
    gpuBitExact: true,
    workload: 'One Loop step with full provenance',
    caption: 'One Loop step (Warren β, smooth boundaries) with vertex origins and triangle provenance; every GPU position, channel, normal and tangent equals the CPU’s bit for bit.',
    file: 'benchmarks/reports/GPU_LOOP_SUBDIVISION_SCREEN.md',
    sizeLocator: { unit: 'vertices', locator: { section: /^loop \(one step/, col: /^vertices in/, where: { lane: /^cpu-only/ } } },
    lanes: {
      cpu: { section: /^loop \(one step/, col: /^median$/, where: { lane: /^cpu-only/ } },
      emit: { section: /^loop \(one step/, col: /^median$/, where: { lane: /^gpu-cpu/ } },
      resident: { section: /^loop \(one step/, col: /^median$/, where: { lane: /^gpu-only/ } },
    },
    // COMPETITOR_COVERAGE_W15_PROCESSING.md, "Loop subdivision": Trueform has
    // no such operation; MeshLib's `subdivideMesh` is a different scheme (for
    // information only); Manifold's `SmoothOut().Refine(2)` is a proxy, not Loop.
    competitors: {
      Manifold: 'n/a',
      Trueform: 'n/a',
      MeshLib: 'n/a',
    },
    note: 'Manifold’s nearest call, `SmoothOut().Refine(2)`, is a different smooth refinement, not Loop. The CPU lane ran on a loaded host.',
  },
  {
    id: 'midpoint',
    name: 'Midpoint subdivision',
    plate: 'csg',
    animation: { module: 'midpoint', cadence: 'frame', visual: 'A low-poly cement bag twists as a coarse cage; every frame Crater splits every triangle in four again, stepping through levels 0 → 1 → 2 → 3' },
    gpuBitExact: true,
    workload: 'One midpoint step with full provenance',
    caption: 'Every edge split at its midpoint, every triangle into four, with vertex origins and triangle provenance; the GPU mesh equals the CPU mesh bit for bit.',
    file: W15_PROCESSING,
    sizeLocator: { unit: 'vertices', locator: { file: 'benchmarks/reports/GPU_LOOP_SUBDIVISION_SCREEN.md', section: /^midpoint \(one step/, col: /^vertices in/, where: { lane: /^cpu-only/ } } },
    // Wave 15 (COMPETITOR_COVERAGE_W15_PROCESSING.md): the three lanes,
    // Trueform `split_edges` and Manifold `Refine(2)`; at Giant one hold per
    // competitor (a Manifold call takes 6 to 9 s). MeshLib has no one-step
    // midpoint split (its `subdivideMesh` is shown for information only).
    lanes: w15Lanes(w15p, /^midpoint subdivision/),
    competitors: {
      Manifold: w15p(/^midpoint subdivision/, /^manifold$/),
      Trueform: w15p(/^midpoint subdivision/, /^trueform$/),
      MeshLib: 'n/a',
    },
    note: 'Trueform 0.9.17 splits every edge in one pass (`tf::split_edges`) and Manifold `Refine(2)` returns a new manifold, both in the same holds as Crater’s three modes; neither returns vertex origins or triangle provenance. MeshLib has no one-step midpoint split.',
  },
  // The transformed GPU positions agree within 2e-5.
  {
    id: 'meshops',
    paired: pairedCases('meshops'),
    name: 'Mesh copy and concatenation',
    plate: 'csg',
    animation: { module: 'meshops', cadence: 'frame', visual: 'Crater concatenates transformed copies of a hex nut into one turning ring every frame, growing from one to twelve copies and back' },
    gpuBitExact: false,
    workload: 'Two transformed instances, positions and triangles',
    caption: 'Concatenate two transformed instances, one reflected. GPU positions agree with CPU within 2e-5.',
    file: MESH_OPS,
    sizeText: {
      file: MESH_OPS,
      text: /\(Small ([\d,]+) \/ Medium ([\d,]+) \/ Huge ([\d,]+) \/\s+Giant ([\d,]+) vertices\)/,
      suffix: ' vertices',
    },
    lanes: {},
    exact: meshOpsExact('concat'),
    competitors: {
      Trueform: meshOpsRival(/^concat$/, /^trueform$/),
      MeshLib: meshOpsRival(/^concat$/, /^meshlib$/),
      // lanes.md: n/a (Compose forwards to a Boolean union).
      Manifold: 'n/a',
    },
    note: 'Concatenate transformed instances with source mappings.',
    tableNote: 'These timings cover positions and triangle indices.',
  },
  // Copy with a transform and the compact subset (every fourth triangle,
  // descending): the same table and holds. Trueform has no copy (the doc);
  // Manifold has no triangle subset (lanes.md: n/a).
  {
    id: 'meshopscopy',
    paired: pairedCases('meshopscopy'),
    variantOf: 'meshops',
    name: 'Mesh copy',
    plate: 'csg',
    animation: null,
    gpuBitExact: false,
    workload: 'One transformed instance, positions and triangles',
    caption: 'Copy and transform one mesh. GPU positions agree with CPU within 2e-5.',
    file: MESH_OPS,
    sizeText: {
      file: MESH_OPS,
      text: /\(Small ([\d,]+) \/ Medium ([\d,]+) \/ Huge ([\d,]+) \/\s+Giant ([\d,]+) vertices\)/,
      suffix: ' vertices',
    },
    lanes: {},
    exact: meshOpsExact('copy'),
    competitors: {
      Trueform: 'n/a',
      MeshLib: meshOpsRival(/^copy$/, /^meshlib$/),
      Manifold: meshOpsRival(/^copy$/, /^manifold$/),
    },
    note: 'Copy and transform the indexed mesh.',
    tableNote: 'MeshLib copies the mesh before transforming it.',
  },
  {
    id: 'meshopssubset',
    paired: pairedCases('meshopssubset'),
    variantOf: 'meshops',
    name: 'Mesh subset, compact',
    plate: 'csg',
    animation: null,
    gpuBitExact: false,
    workload: 'Every fourth triangle, compact vertices',
    caption: 'Take every fourth triangle in descending order and compact the vertex indices.',
    file: MESH_OPS,
    sizeText: {
      file: MESH_OPS,
      text: /\(Small ([\d,]+) \/ Medium ([\d,]+) \/ Huge ([\d,]+) \/\s+Giant ([\d,]+) vertices\)/,
      suffix: ' vertices',
    },
    lanes: {},
    exact: {
      ...meshOpsExact('unique'),
      lane: (size, mode) => mode === 'cpu' ? subsetExact(size, 'head') : meshOpsExact('unique').lane(size, mode),
      competitor: (size, name) => subsetExact(size, name.toLowerCase()),
    },
    competitors: {
      Trueform: subsetCell(/^trueform ms$/),
      MeshLib: subsetCell(/^meshlib ms$/),
      Manifold: 'n/a',
    },
    note: 'Extract a compact subset with source mappings.',
  },
  // Smoothing, curvature and angle defects: the wave-2 three-lane matrices
  // (2026-11-07, deformed-sphere fixtures). All f32 within tolerance of the
  // CPU (audit rows 10 and 33), so gpuBitExact is false. Smoothing compares
  // with Trueform where it shines: many passes on a large mesh.
  {
    id: 'smoothing',
    name: 'Mesh smoothing',
    plate: 'csg',
    animation: { module: 'smoothing', cadence: 'frame', visual: 'A roughened vase; every frame Crater smooths it again from the noisy source, sweeping 0 → 40 passes and back' },
    gpuBitExact: false,
    workload: '10 Laplacian passes, every policy',
    caption: 'Ten Laplacian passes (λ = 0.5, uniform weights, features fixed) from a prepared source; f32 on the GPU, within 1e-5 of the mesh diagonal of the CPU.',
    file: W15_SURFACE,
    sizeLocator: { unit: 'vertices', locator: { file: 'benchmarks/reports/GPU_MESH_SMOOTHING_POLICY_SCREEN.md', section: /^policy smoothing/, col: /^case$/, n: 1, where: { lane: /^cpu-only/ } } },
    // Wave 15 (COMPETITOR_COVERAGE_W15_SURFACE.md, "Smoothing"): the policy
    // screen's three lanes, Trueform `laplacian_smoothed` and MeshLib `relax`
    // in the same holds; the compare row is the 50-pass uniform table at Giant.
    lanes: {
      cpu: [...smoothingMatched(/^cpu host/), w15s(/^policy smoothing, 10 iterations: medians/, /^cpu-only$/)],
      emit: [...smoothingMatched(/^gpu full host/), w15s(/^policy smoothing, 10 iterations: medians/, /^gpu-cpu$/)],
      resident: [...smoothingMatched(/^gpu resident/), w15s(/^policy smoothing, 10 iterations: medians/, /^gpu-only$/)],
    },
    competitors: {
      Trueform: [...smoothingMatched(/^trueform/), w15s(/^policy smoothing, 10 iterations: medians/, /^trueform$/)],
      MeshLib: [...smoothingMatched(/^meshlib/), w15s(/^policy smoothing, 10 iterations: medians/, /^meshlib$/)],
    },
    compare: {
      workload: 'Uniform Laplacian, 50 passes',
      size: 'Giant, 50 passes',
      lanes: {
        cpu: w15s(/^uniform smoothing, 50 passes: medians/, /^cpu-only$/, { row: 'Giant x1' }),
        emit: w15s(/^uniform smoothing, 50 passes: medians/, /^gpu-cpu$/, { row: 'Giant x1' }),
        resident: w15s(/^uniform smoothing, 50 passes: medians/, /^gpu-only$/, { row: 'Giant x1' }),
      },
      competitors: {
        Trueform: w15s(/^uniform smoothing, 50 passes: medians/, /^trueform$/, { row: 'Giant x1' }),
        MeshLib: w15s(/^uniform smoothing, 50 passes: medians/, /^meshlib$/, { row: 'Giant x1' }),
      },
    },
    note: 'Trueform 0.9.17 `laplacian_smoothed` and MeshLib 3.2.0.29 `relax` (force 0.5) on the same meshes, in the same holds as Crater’s three modes. Smoothing is best on the GPU for many passes or large meshes.',
    tableNote: 'The final Giant row uses 50 passes of uniform smoothing.',
    extra: {
      resident50: w15s(/^uniform smoothing, 50 passes: medians/, /^gpu-only$/, { row: 'Giant x1' }),
    },
  },
  {
    id: 'curvature',
    name: 'Curvature',
    plate: 'csg',
    animation: { module: 'curvature', cadence: 'frame', visual: 'A torus knot breathes under a travelling wave; every frame Crater measures the signed mean curvature of every vertex again, drawn as isolines' },
    gpuBitExact: false,
    workload: 'Mean and Gaussian curvature per vertex',
    caption: 'Signed mean and Gaussian curvature of every vertex from the full analysis (angle sums, mixed areas, principal directions); GPU → CPU returns the two scalars, the same f32 values as the full analysis, within 1e-5 relative of the CPU.',
    file: W15_SURFACE,
    sizeLocator: { unit: 'vertices', locator: { file: 'benchmarks/reports/GPU_CURVATURE_ANALYSIS_SCREEN.md', section: /^matrix 2026-11-07: three lanes, after the d3d12/, col: /^case$/, n: 1, where: { lane: /^cpu-only/ } } },
    // Wave 15 (COMPETITOR_COVERAGE_W15_SURFACE.md, "Curvature"): GPU -> CPU is
    // the mean + Gaussian emit (`download_mean_gaussian`, two scalars per
    // vertex, as every competitor returns). The document asks for claims
    // against each competitor's fastest campaign median: the faster of its
    // branch hold and its origin/dev hold (`fastest`).
    lanes: {
      cpu: [measuredCurvature(/^cpu$/), w15s(/^curvature: medians/, /^cpu-only$/)],
      emit: [measuredCurvature(/^gpu to cpu, scalars$/), w15s(/^curvature: medians/, /^gpu-cpu-scalars$/)],
      resident: [measuredCurvature(/^fenced gpu$/), w15s(/^curvature: medians/, /^gpu-only$/)],
    },
    competitors: {
      Trueform: [measuredCurvature(/^trueform$/), { file: W15_SURFACE, fastest: [w15s(/^curvature: medians/, /^trueform$/), w15s(/^curvature on origin\/dev: medians/, /^trueform$/)] }],
      MeshLib: [measuredCurvature(/^meshlib$/), { file: W15_SURFACE, fastest: [w15s(/^curvature: medians/, /^meshlib$/), w15s(/^curvature on origin\/dev: medians/, /^meshlib$/)] }],
      Manifold: [measuredCurvature(/^manifold$/), { file: W15_SURFACE, fastest: [w15s(/^curvature: medians/, /^manifold$/), w15s(/^curvature on origin\/dev: medians/, /^manifold$/)] }],
    },
    note: 'Trueform 0.9.17 `make_principal_curvatures` (a quadric fit), MeshLib 3.2.0.29 `discreteMeanCurvatures` with `discreteGaussianCurvatures` and Manifold `CalculateCurvature`, each returning two scalars per vertex; each competitor’s fastest median of the campaign. The full analysis with every per-vertex quantity is best kept on the GPU.',
  },
  {
    id: 'angledefects',
    name: 'Angle defects',
    plate: 'csg',
    animation: { module: 'angledefects', cadence: 'frame', visual: 'A faceted dome is pressed and twisted; every frame Crater measures 2π minus the angle sum at every vertex again, drawn as ink needles that always add up to 4π' },
    gpuBitExact: false,
    workload: '2π minus the angle sum, per vertex',
    caption: 'The interior angle defect of every vertex (discrete Gaussian curvature), with compensated sums; f32 on the GPU, within 1e-5 relative of the CPU.',
    file: W15_SURFACE,
    sizeLocator: { unit: 'vertices', locator: { file: 'benchmarks/reports/GPU_ANGLE_DEFECT_SCREEN.md', section: /^matrix 2026-11-07: three lanes, after precise_atan2/, col: /^case$/, n: 1, where: { lane: /^cpu-only/ } } },
    // Wave 15 (COMPETITOR_COVERAGE_W15_SURFACE.md, "Angle defects"): the three
    // lanes of the branch hold; each competitor at its fastest campaign
    // median (branch or origin/dev hold), as the document asks for claims.
    // Trueform has no angle-defect operation (its curvature is a quadric fit).
    lanes: {
      cpu: [smallAngleDefects(/^cpu$/), currentNativeMediumAngleDefects(/^cpu$/), w15s(/^angle defects: medians/, /^cpu-only$/)],
      emit: [smallAngleDefects(/^gpu to cpu$/), currentNativeMediumAngleDefects(/^gpu to cpu$/), w15s(/^angle defects: medians/, /^gpu-cpu$/)],
      resident: [smallAngleDefects(/^fenced gpu$/), currentNativeMediumAngleDefects(/^fenced gpu$/), w15s(/^angle defects: medians/, /^gpu-only$/)],
    },
    competitors: {
      Trueform: 'n/a',
      MeshLib: [smallAngleDefects(/^meshlib$/), currentNativeMediumAngleDefects(/^meshlib$/), { file: W15_SURFACE, fastest: [w15s(/^angle defects: medians/, /^meshlib$/), w15s(/^angle defects on origin\/dev: medians/, /^meshlib$/)] }],
      Manifold: [smallAngleDefects(/^manifold$/), mediumAngleDefects(/^manifold$/), { file: W15_SURFACE, fastest: [w15s(/^angle defects: medians/, /^manifold$/), w15s(/^angle defects on origin\/dev: medians/, /^manifold$/)] }],
    },
    note: 'MeshLib 3.2.0.29 `discreteGaussianCurvatures` (the same quantity) and Manifold `CalculateCurvature` (area-normalised, into a new Manifold), each at its fastest median of the campaign. Trueform has no angle-defect operation.',
  },
  // Area and volume (GPU_MEASUREMENT_SCREEN.md, 2026-11-08 deterministic
  // campaign, gpu-w5/measure-5x): every GPU lane emits the bits of the CPU
  // definition `gpu_measure::reference_measurement` (tests on Vulkan and
  // D3D12; 15 of 16 corpus meshes, the 16th is the documented subnormal
  // allowance, quoted in the docs only). The CPU lane is the f32 continuity
  // path (`surface_area_f32` + `signed_volume_f32`). Times: wave 15's
  // coverage holds (COMPETITOR_COVERAGE_W15_QUERIES.md).
  {
    id: 'measure',
    paired: pairedCases('measure'),
    name: 'Area and volume',
    plate: 'csg',
    animation: { module: 'measure', cadence: 'frame', visual: 'A turned part swells and pinches; every frame Crater measures its surface area and signed volume again, with two ink rings tracing the sphere of the same volume' },
    gpuBitExact: false,
    workload: 'Surface area and signed volume of a closed mesh',
    caption: 'Surface area and signed volume in one pass; every GPU mode returns the bits of its CPU definition.',
    file: W15_QUERIES,
    // Wave 15 (COMPETITOR_COVERAGE_W15_QUERIES.md, "Measurements"): the three
    // lanes (cpu-only is the f32 CPU contract), MeshLib, Manifold and Trueform
    // in the same holds.
    lanes: w15Lanes(w15q, /^measurements/),
    competitors: {
      Trueform: w15q(/^measurements/, /^trueform$/),
      MeshLib: w15q(/^measurements/, /^meshlib$/),
      Manifold: w15q(/^measurements/, /^manifold$/),
    },
    note: 'The GPU modes use the same reference arithmetic. The timed CPU call evaluates triangle contributions in f32.',
    extra: {
      streamGiant: { section: /^measurements/, table: /^gpu-cpu \(stream\)$/, row: 'Giant', col: /^gpu-cpu \(stream\)$/, n: 1 },
    },
  },
  // Repair (GPU_REPAIR_SCREEN.md, wave 3): the lanes are the like-for-like
  // lean preset, `LeanRepairOptions::trueform_equivalent()`, which does
  // exactly the steps of Trueform's repair composite (counts equal at every
  // size; GPU output equals the CPU's, asserted). Times: wave 15's coverage
  // holds. The full repair (stitch, fill, report) is quoted in the docs
  // prose from its own holds (facts repairFull*, wave 15). Its GPU -> CPU
  // call runs the CPU pipeline below 60,000 triangles. The lean resident
  // clock stops before the host traces the boundary loops.
  {
    id: 'repair',
    paired: pairedCases('repair'),
    name: 'Mesh repair',
    plate: 'csg',
    animation: { module: 'repair', cadence: 'loop', visual: 'A horse-head scan arrives open at the neck, with doubled faces and a shard through it; Crater diagnoses it, then repairs it: the hole filled, duplicates removed, contacts reported' },
    gpuBitExact: true,
    workload: 'Lean repair: exact weld, duplicate removal, boundary loops',
    caption: 'The `trueform_equivalent()` lean repair of a damaged mesh: exact position weld, degenerate and duplicate facets removed, then the boundary edges and loops of the cleaned mesh. The same counts as Trueform at every size, and the same output in every mode.',
    file: W15_PROCESSING,
    sizeText: {
      file: 'benchmarks/reports/GPU_REPAIR_SCREEN.md',
      text: /- small: V=\d+ F=(\d+);[\s\S]*?- medium: V=\d+ F=(\d+);[\s\S]*?- huge: V=\d+ F=(\d+);[\s\S]*?- giant: V=\d+ F=(\d+);/,
      suffix: ' triangles',
    },
    lanes: {},
    competitors: {
      Trueform: w15p(/^mesh repair, lean$/, /^trueform$/),
      MeshLib: w15p(/^mesh repair, lean$/, /^meshlib$/),
    },
    note: 'Both GPU timings cover the complete repair result.',
  },
  // Point filters (GPU_POINT_FILTERS_SCREEN.md, deformed-sphere clouds).
  // Voxels and duplicates are exact (the struct emit is checked equal to
  // the CPU). Outliers: the exact paths of GPU_STATISTICAL_OUTLIER_SCREEN.md
  // and GPU_RADIUS_OUTLIER_SCREEN.md (wave 3), bit for bit with the CPU.
  {
    id: 'voxels',
    name: 'Voxel downsampling',
    plate: 'csg',
    animation: { module: 'voxels', cadence: 'frame', visual: 'A pawn sampled as a dense cloud; every frame Crater voxel-downsamples it again while the voxel size sweeps, the centroids drawn in ink' },
    gpuBitExact: true,
    workload: 'Voxel centroids, 3 average spacings',
    caption: 'One centroid per occupied voxel (voxel size three average spacings) with the source map of every sample; the same groups as the CPU.',
    file: W15_POINTS,
    sizeText: {
      file: 'benchmarks/reports/GPU_POINTCLOUD_KNN_SCREEN.md',
      text: /\(Small ([\d,]+), Medium ([\d,]+), Huge\s+([\d,]+), Giant ([\d,]+) points\)/,
      suffix: ' samples',
    },
    // Wave 15 (COMPETITOR_COVERAGE_W15_POINTS.md section 2): the three lanes
    // and MeshLib `pointGridSampling` in the same holds. Trueform has no voxel
    // downsampling ("What each library offers").
    lanes: {
      cpu: [...sourceOrderedVoxel(/^cpu ms$/), voxelPrimary(/^cpu$/), w15pt(/^2\. voxel downsampling/, /^cpu-only$/)],
      emit: [...sourceOrderedVoxel(/^gpu to cpu \(flat\) ms$/), voxelPrimary(/^gpu to cpu$/), w15pt(/^2\. voxel downsampling/, /^gpu-cpu$/)],
      resident: [...sourceOrderedVoxel(/^gpu resident ms$/), voxelPrimary(/^gpu resident$/), w15pt(/^2\. voxel downsampling/, /^gpu-only$/)],
    },
    competitors: {
      Trueform: 'n/a',
      MeshLib: [...sourceOrderedVoxel(/^meshlib source ids ms$/), voxelPrimary(/^meshlib$/), w15pt(/^2\. voxel downsampling/, /^meshlib 3\.2\.0\.29$/)],
    },
    note: 'MeshLib 3.2.0.29 `pointGridSampling` keeps one source point per voxel on a grid from the cloud’s bounds; Crater returns an exact centroid per voxel with the groups and the source map. Trueform has no voxel downsampling. The CPU function’s own result struct takes {{time:extra.structGiant}} GPU → CPU at Giant; small clouds are best in CPU mode.',
    // The x10 rows: the one-round-trip emit's before/after matrix (2026-11-08).
    extra: {
      structGiant: { section: /^2\. voxel downsampling/, table: /^lane or library$/, row: 'Giant x1', where: { 'lane or library': /^gpu-cpu-struct$/ }, col: /^one-hit \/ median/, n: 1 },
      giant10Emit: { file: 'benchmarks/reports/GPU_POINT_FILTERS_SCREEN.md', section: /^voxel downsample \(before\/after\)/, row: 'Giant x10', col: /^median/, where: { lane: /^gpu-cpu$/ } },
      giant10EmitFps: { file: 'benchmarks/reports/GPU_POINT_FILTERS_SCREEN.md', section: /^voxel downsample \(before\/after\)/, row: 'Giant x10', col: /^median/, where: { lane: /^gpu-cpu$/ }, format: 'fps' },
      giant10VsCpu: { file: 'benchmarks/reports/GPU_POINT_FILTERS_SCREEN.md', section: /^voxel downsample \(before\/after\)/, row: 'Giant x10', col: /^vs cpu/, where: { lane: /^gpu-cpu$/ }, format: 'ratio' },
    },
  },
  {
    id: 'duplicates',
    name: 'Exact duplicate consolidation',
    plate: 'csg',
    animation: { module: 'duplicates', cadence: 'frame', visual: 'Three overlapping scan patches turn around a bell; every frame Crater merges the samples that arrive twice, drawn large' },
    gpuBitExact: true,
    workload: 'Cloud plus every fourth sample again',
    caption: 'Exactly coincident samples merged into one, with the source map of every sample and the lowest source as representative; the same partition as the CPU (and as Trueform’s).',
    file: W15_PROCESSING,
    sizeText: {
      file: 'benchmarks/reports/GPU_POINTCLOUD_KNN_SCREEN.md',
      text: /\(Small ([\d,]+), Medium ([\d,]+), Huge\s+([\d,]+), Giant ([\d,]+) points\)/,
      suffix: ' samples + 25 % copies',
    },
    // Wave 15 (COMPETITOR_COVERAGE_W15_PROCESSING.md, "Duplicate points"): the
    // three lanes (GPU -> CPU emits the flat groups), Trueform and MeshLib in
    // the same holds; the remap emit from the same hold's detail table.
    lanes: {
      cpu: [currentDuplicateLane(/^selected cpu ms$/), w15p(/^duplicate points$/, /^cpu-only$/)],
      resident: [currentDuplicateLane(/^gpu resident ms$/), w15p(/^duplicate points$/, /^gpu-only$/)],
      emit: [currentDuplicateLane(/^gpu to cpu \(flat\) ms$/), mediumDuplicates(/^current complete groups$/), w15p(/^duplicate points$/, /^gpu-cpu$/)],
    },
    competitors: {
      Trueform: [currentDuplicateLane(/^trueform ms$/), mediumDuplicates(/^trueform$/), w15p(/^duplicate points$/, /^trueform$/)],
      MeshLib: [currentDuplicateLane(/^meshlib ms$/), mediumDuplicates(/^meshlib$/), w15p(/^duplicate points$/, /^meshlib$/)],
    },
    note: 'Trueform 0.9.17 `tf::cleaned` with its index map and MeshLib 3.2.0.29 `findSmallestCloseVertices(0)` on the same clouds. Small clouds are best in CPU mode.',
    extra: {
      remapGiant: { section: /^duplicate points$/, table: /^lane \/ competitor variant$/, row: 'Giant', where: { 'lane / competitor variant': /^crater gpu-cpu-remap$/ }, col: /^median$/ },
    },
  },
  {
    id: 'outliers',
    paired: pairedCases('outliers'),
    name: 'Outlier removal',
    plate: 'csg',
    animation: { module: 'outliers', cadence: 'frame', visual: 'Stray samples drift around a rock’s cloud; every frame Crater scores every sample by its 8 nearest neighbours and flags the outliers, drawn large and faint' },
    gpuBitExact: false,
    workload: 'Statistical outliers, 8 neighbours',
    caption: 'Statistical classification using eight neighbours.',
    file: 'benchmarks/reports/GPU_STATISTICAL_OUTLIER_SCREEN.md',
    sizeText: {
      file: 'benchmarks/reports/GPU_POINTCLOUD_KNN_SCREEN.md',
      text: /\(Small ([\d,]+), Medium ([\d,]+), Huge\s+([\d,]+), Giant ([\d,]+) points\)/,
      suffix: ' samples',
    },
    lanes: {},
    competitors: {
      Trueform: 'n/a',
      MeshLib: 'n/a',
    },
    note: 'The device returns the complete statistical outlier classification.',
    extra: {
      radiusEmit: { file: 'benchmarks/reports/GPU_RADIUS_OUTLIER_SCREEN.md', section: /^three-lane re-measure of the exact path/, row: 'Giant x1', col: /^median ms$/, where: { lane: /^gpu-cpu$/ } },
      radiusCpu: { file: 'benchmarks/reports/GPU_RADIUS_OUTLIER_SCREEN.md', section: /^three-lane re-measure of the exact path/, row: 'Giant x1', col: /^median ms$/, where: { lane: /^cpu-only$/ } },
    },
  },
  // The Giant CPU and MeshLib results have a separate head-to-head run.
  {
    id: 'hull',
    paired: pairedCases('hull', SIZES, ['Small', 'Medium']),
    name: 'Convex hull',
    plate: 'csg',
    animation: { module: 'hull', cadence: 'frame', visual: 'A coil spring squeezes, bends and twists; every frame Crater builds the exact convex hull of all its vertices again, drawn as an ink cage' },
    gpuBitExact: true,
    workload: 'Exact 3D hull geometry of a point cloud',
    caption: 'CPU measures `convex_hull_geometry_3d`. Both GPU modes also return provenance.',
    file: W15_PROCESSING,
    sizeText: {
      file: 'benchmarks/reports/GPU_POINTCLOUD_KNN_SCREEN.md',
      text: /\(Small ([\d,]+), Medium ([\d,]+), Huge\s+([\d,]+), Giant ([\d,]+) points\)/,
      suffix: ' points',
    },
    lanes: { cpu: [giantHostCell('hull', /^cpu ms$/), w15p(/^convex hull$/, /^cpu-only$/)] },
    competitors: {
      // TRUEFORM_CONVEX_HULL_CAPABILITY.md: the audited Trueform 0.9.17 has 2D hull filling, no 3D hull.
      Trueform: 'n/a',
      MeshLib: [...hullPeer(/^meshlib ms$/, SIZES.slice(0, -1)), giantHostCell('hull', /^meshlib ms$/)],
      Manifold: [...hullPeer(/^manifold ms$/, ['Small', 'Medium']), w15p(/^convex hull$/, /^manifold$/)],
    },
    note: 'Giant CPU and MeshLib were measured together. The GPU and Manifold timings come from earlier runs.',
  },
  {
    id: 'simplify',
    name: 'Mesh simplification',
    plate: 'csg',
    animation: { module: 'simplify', cadence: 'frame', visual: 'A dense knot is simplified again every frame while the target triangle count sweeps down and back' },
    paired: pairedCases('simplify'),
    gpuBitExact: true,
    workload: 'Greedy edge collapse to half the triangles',
    caption: 'Greedy collapse to half the triangles.',
    file: greedyReport,
    lanes: {},
    competitors: {
      Manifold: simplificationColumn('Manifold ms'),
      Trueform: [greedyPeer(['Medium', 'Huge', 'Giant']), ...simplificationColumn('Trueform ms')],
      MeshLib: [greedyPeer(['Small']), ...simplificationColumn('MeshLib ms')],
    },
    note: 'Both GPU timings use the same greedy reduction.',
  },
  {
    id: 'simplifySurface',
    variantOf: 'simplify',
    name: 'Surface fitting',
    plate: 'csg',
    animation: null,
    gpuBitExact: true,
    workload: 'Surface fitting to half the triangles',
    caption: 'Fit each mesh to half its triangles.',
    file: simplifiedMeshReport,
    lanes: {
      cpu: simplificationColumn('CPU ms'),
      emit: simplificationColumn('GPU to host ms'),
      resident: 'n/a',
    },
    competitors: {
      Manifold: simplificationColumn('Manifold ms'),
      Trueform: simplificationColumn('Trueform ms'),
      MeshLib: simplificationColumn('MeshLib ms'),
    },
    note: 'Surface fitting returns a host mesh.',
  },
  {
    id: 'fidelity',
    paired: pairedCases('fidelity'),
    name: 'Sampled surface fidelity',
    plate: 'distance',
    animation: { module: 'fidelity', cadence: 'frame', visual: 'A copy of a sweet-potato scan ripples; every frame Crater measures how far it is from the original: Chamfer mean and RMS and the Hausdorff bounds, drawn as a ruler to scale' },
    gpuBitExact: false,
    workload: 'Directed Chamfer and Hausdorff bounds, one sample per triangle',
    caption: 'Directed sampled fidelity between a mesh and its moved copy; GPU results agree with the CPU within 2e-5 relative.',
    file: W15_QUERIES,
    // Wave 15 (COMPETITOR_COVERAGE_W15_QUERIES.md, "Sampled surface
    // fidelity"): the three lanes, MeshLib and Trueform compositions in the
    // same holds (neither has the measure as one call).
    lanes: w15Lanes(w15q, /^sampled surface fidelity$/),
    competitors: {
      Trueform: w15q(/^sampled surface fidelity$/, /^trueform$/),
      MeshLib: w15q(/^sampled surface fidelity$/, /^meshlib$/),
    },
    note: 'Both GPU modes compute the same totals. The competitor calls combine projection and reduction using the same samples.',
  },
  {
    id: 'split',
    paired: { ...pairedCases('split'), Giant: { file: giantHostReport, row: 'split Giant', cpu: true } },
    name: 'Plane splitting',
    plate: 'slice',
    animation: { module: 'split', cadence: 'frame', visual: 'A plane sweeps and tilts through a rubber duck; every frame Crater splits it into the two sides, drawn apart with the cut contour in ink, capped on request' },
    gpuBitExact: true,
    workload: 'Split by one plane into both sides',
    caption: 'Crater returns two uncapped meshes. On Giant, Trueform labels both sides in one mesh.',
    file: W15_PROCESSING,
    lanes: {},
    competitors: {
      Trueform: [{ ...splitCompleted(/^trueform/), sizes: SIZES.slice(0, -1) }, giantHostCell('split', /^trueform ms$/)],
      MeshLib: [splitCompleted(/^meshlib/), w15p(/^plane split$/, /^meshlib$/)],
      Manifold: [splitCompleted(/^manifold/), w15p(/^plane split$/, /^manifold/)],
    },
    note: 'Both GPU modes output the same two indexed meshes and provenance, without caps.',
  },
  {
    id: 'similarity',
    name: 'Similarity registration',
    plate: 'csg',
    animation: { module: 'similarity', cadence: 'frame', visual: 'A scan starts out of place and at the wrong size; every frame reruns similarity ICP with one more iteration allowed, and the points walk onto a ceramic pot and scale to fit' },
    gpuBitExact: false,
    workload: 'Similarity point-to-surface ICP, 4,096 samples, 50 iterations',
    caption: 'Point-to-surface ICP with a uniform scale, one registration per call; GPU results match the CPU transform within 1e-4.',
    file: W15_PROCESSING,
    // Wave 15 (COMPETITOR_COVERAGE_W15_PROCESSING.md, "Similarity
    // registration"): the three lanes and MeshLib ICP (RigidScale, the faster
    // of point-to-point and point-to-plane) in the same holds. Trueform has no
    // similarity registration (its paired fit and rigid ICP are info only).
    // Wave 16 (W16_FACE_NORMALS_SIMILARITY.md, "Similarity registration:
    // summary"): the ICP warm start, GPU lanes re-measured in six holds
    // (medians over the holds). The CPU lane is unchanged code and keeps
    // wave 15's; MeshLib keeps wave 15's quiet-host medians (the wave-16
    // holds ran on a busy host, which slowed MeshLib far more).
    lanes: (() => {
      const w15 = w15Lanes(w15p, /^similarity registration/);
      const w16 = (col) => ({ file: W16, section: /^similarity registration: summary/, table: /^fastest competitor \/ gpu-cpu$/, row: (s) => s, col });
      return { cpu: w15.cpu, emit: [w16(/^gpu-cpu$/), w15.emit], resident: [w16(/^gpu-only$/), w15.resident] };
    })(),
    // Against MeshLib's quiet-host medians, GPU -> CPU leads by 1.01-1.09x at
    // Medium and 1.02x at Huge across the six holds: level, as the document reads it.
    emitLevelAt: ['Medium', 'Huge'],
    levelAt: ['Medium', 'Huge'],
    competitors: {
      Trueform: 'n/a',
      MeshLib: w15p(/^similarity registration/, /^meshlib$/),
    },
    note: 'MeshLib 3.2.0.29 `ICP` in its rigid-plus-scale mode, the faster of point-to-point and point-to-plane, on a quiet host; Crater’s GPU modes were re-measured later on a busier one, which only favours MeshLib. It stops after three iterations without improvement and uses its own pair rejection; Crater runs every iteration with trimming, a Huber loss and certified f64 closest points. Trueform has no similarity registration.',
  },
  {
    id: 'deformation',
    name: 'Harmonic deformation',
    plate: 'remesh',
    animation: { module: 'deformation', cadence: 'frame', visual: 'The bottom of a rubber duck is pinned and its top is a handle that moves; every frame Crater solves the harmonic displacement of every other vertex again' },
    gpuBitExact: false,
    workload: 'Harmonic displacement solve, default options',
    caption: 'One harmonic solve per call; GPU positions agree with the CPU within 2e-6.',
    file: W15_PROCESSING,
    sizeLocator: { unit: 'vertices', locator: { file: 'benchmarks/reports/GPU_DEFORMATION_SCREEN.md', section: /^matrix \(deformation-gpu-screen/, col: /^vertices$/, where: { lane: /^cpu-only$/ } } },
    // Wave 15 (COMPETITOR_COVERAGE_W15_PROCESSING.md, "Harmonic deformation"):
    // Small to Huge, the three lanes and MeshLib `Laplacian` (factorized inside
    // the clock, as its handle-dependent preparation requires) in the same
    // holds; MeshLib rejects the Huge input. Giant was not run there, so its
    // row stays on the 2026-11-07 screen (same fixture, no competitor).
    // Trueform has no deformation solver.
    // Huge: wave 16 coverage (COMPETITOR_COVERAGE_W16.md, "Harmonic
    // deformation" site table): the solve run to convergence (1,175
    // iterations), like-for-like with MeshLib's direct solve, in the same
    // holds. MeshLib did not finish a Giant call (> 85 s), so Giant stays
    // without a competitor.
    lanes: {
      cpu: [smallHarmonic(/^cpu ms$/i), defW16(/^crater cpu-only \(converged\)$/), { file: 'benchmarks/reports/GPU_DEFORMATION_SCREEN.md', sizes: ['Giant'], section: /^matrix \(deformation-gpu-screen/, col: /^med \/ p95/, where: { lane: /^cpu-only$/ } }, w15p(/^harmonic deformation/, /^cpu-only$/)],
      emit: [smallHarmonic(/^gpu to cpu ms$/i), defW16(/^gpu-cpu \(converged\)$/), { file: 'benchmarks/reports/GPU_DEFORMATION_SCREEN.md', sizes: ['Giant'], section: /^matrix \(deformation-gpu-screen/, col: /^med \/ p95/, where: { lane: /^gpu-cpu$/ } }, w15p(/^harmonic deformation/, /^gpu-cpu$/)],
      resident: [smallHarmonic(/^gpu resident ms$/i), defW16(/^gpu-only \(converged\)$/), { file: 'benchmarks/reports/GPU_DEFORMATION_SCREEN.md', sizes: ['Giant'], section: /^matrix \(deformation-gpu-screen/, col: /^med \/ p95/, where: { lane: /^gpu-only$/ } }, w15p(/^harmonic deformation/, /^gpu-only$/, { sizes: ['Medium'] })],
    },
    competitors: {
      Trueform: 'n/a',
      MeshLib: [smallHarmonic(/^meshlib fresh ms$/i), defW16(/^meshlib fresh$/), w15p(/^harmonic deformation/, /^meshlib$/, { optional: true })],
    },
    note: 'MeshLib 3.2.0.29 `Laplacian` (a direct sparse factorization for the handle set, inside the clock) on the same meshes and handles, in the same holds as Crater’s three modes; its positions match Crater’s to f32 rounding. Trueform has no deformation solver.',
    // UPDATING.md: the Huge and Giant rows are not a converged solve; say so, and feature no speed-up there.
    tableNote: 'The Giant solve reached the iteration limit. MeshLib exceeded 85 seconds there.',
  },
  {
    id: 'radius',
    name: 'Radius outliers',
    plate: 'remesh',
    animation: { module: 'radius', cadence: 'frame', visual: 'Stray samples drift around a rock’s cloud; every frame Crater counts each sample’s neighbours within the radius and flags the sparse ones, drawn large and faint' },
    gpuBitExact: true,
    workload: 'Neighbour counts within 2.5 average spacings',
    caption: 'Neighbour counts of every sample within one radius; every count equals the CPU’s bit for bit.',
    file: W15_PROCESSING,
    sizeText: {
      file: 'benchmarks/reports/GPU_POINTCLOUD_KNN_SCREEN.md',
      text: /\(Small ([\d,]+), Medium ([\d,]+), Huge\s+([\d,]+), Giant ([\d,]+) points\)/,
      suffix: ' samples',
    },
    // Wave 15 (COMPETITOR_COVERAGE_W15_PROCESSING.md, "Radius outliers"): the
    // three lanes, MeshLib `OutliersDetector` and Trueform's radius search
    // with the counting composed around it (the fastest at every size; it has
    // no outlier filter) in the same holds.
    lanes: w15Lanes(w15p, /^radius outliers/),
    competitors: {
      Trueform: w15p(/^radius outliers/, /^trueform/),
      MeshLib: w15p(/^radius outliers/, /^meshlib$/),
    },
    note: 'MeshLib 3.2.0.29 `OutliersDetector` (its tree built before the clock) and Trueform 0.9.17’s radius search with the counting composed around it (it has no outlier filter), on the same clouds in the same holds as Crater’s three modes. The cloud is the deformed sphere’s vertices; small clouds are best in CPU mode.',
  },
  {
    id: 'neighbourhoods',
    paired: pairedCases('neighbourhoods', SIZES.slice(0, 1)),
    name: 'Euclidean vertex neighbourhoods',
    plate: 'remesh',
    animation: { module: 'neighbourhoods', cadence: 'frame', visual: 'The radius sweeps over a torus knot; every frame Crater returns every vertex’s neighbours within it, and walking probes show their rows as ink ties inside the ball' },
    gpuBitExact: true,
    workload: 'Every vertex’s neighbours within one radius, ids',
    caption: 'For every vertex, the ids of the vertices within the radius; the rows equal the CPU’s bit for bit.',
    file: W15_QUERIES,
    // Wave 15 (COMPETITOR_COVERAGE_W15_QUERIES.md, "Euclidean
    // neighbourhoods"): the three lanes, MeshLib (one `findPointsInBall` per
    // vertex on 16 threads: no batch call exists) and Trueform in the same holds.
    lanes: w15Lanes(w15q, /^euclidean neighbourhoods$/),
    competitors: {
      Trueform: w15q(/^euclidean neighbourhoods$/, /^trueform$/),
      MeshLib: w15q(/^euclidean neighbourhoods$/, /^meshlib$/),
    },
    note: 'Both GPU modes compute the same neighbour IDs. The download returns sorted rows.',
  },
  {
    id: 'obb',
    paired: pairedCases('obb', SIZES, ['Small', 'Medium']),
    name: 'Oriented bounds',
    plate: 'remesh',
    animation: { module: 'obb', cadence: 'frame', visual: 'A drill tumbles; every frame Crater bounds its vertices again, by the world axes, the principal axes or every hull facet frame, drawn as an ink cage' },
    gpuBitExact: true,
    workload: 'Smallest box over every hull facet frame',
    caption: 'The hull-facet-frame box of the deformed sphere’s vertices; the GPU → CPU box is the CPU’s bit for bit.',
    file: 'benchmarks/reports/GPU_ORIENTED_BOUNDS_SCREEN.md',
    lanes: { cpu: { sizes: ['Huge', 'Giant'], section: /^huge and giant in three lanes/, col: /^median ms$/, where: { lane: /^cpu-only$/ } } },
    competitors: { Trueform: 'n/a', MeshLib: 'n/a', Manifold: 'n/a' },
    note: 'Both GPU modes produce the frame, six source-point witnesses and box metrics.',
    tableNote: 'Huge and Giant CPU timings use three calls and one call, respectively.',
  },
];

/**
 * CPU case studies: operations without a GPU path, measured on the CPU
 * against the competitors on named cases. One compact table per docs page
 * (`id` is the page id), separate from the four-size tables and outside the
 * scoreboard: these are earlier, small-case campaigns. `date` reads the
 * campaign date from the document. Every row gives Crater's locator and, per
 * competitor, a locator or a status.
 */
const originalProximityStudy = 'benchmarks/reports/runs/2026-11-29-windows-quiet-shipping-proximity';
const MATRIX = 'benchmarks/reports/FEATURE_COMPETITOR_MATRIX.md';
const matrixCase = (section, nth = 0) => ({
  crater: { file: MATRIX, section, nth, row: 'boolcompute-cpu', col: /^warm median/ },
  lane: (name) => ({ file: MATRIX, section, nth, row: name.toLowerCase(), col: /^warm median/ }),
});
const cube = (edge) => {
  // The later pair run re-timed Crater and Trueform; MeshLib and Manifold are the four-library run of the same day.
  const pair = matrixCase(new RegExp(`centered_cube_indexed_f32/edge-${edge.replace('.', '\\.')} `), 1);
  const four = matrixCase(new RegExp(`centered_cube_indexed_f32/edge-${edge.replace('.', '\\.')} `), 0);
  return { label: `Cube, edge ${edge}`, crater: pair.crater, competitors: { Trueform: pair.lane('Trueform'), MeshLib: four.lane('MeshLib'), Manifold: four.lane('Manifold') } };
};
const EXACT = 'benchmarks/reports/EXACT_GEODESIC.md';
const exactField = (label, section) => ({
  label,
  crater: { file: EXACT, section, row: 'x1', col: /^median ms/, where: { implementation: /^crater exact, one thread per field/ } },
});

// The wave-16 binary operations matched curve counts and cut-mesh sizes on these fixtures.
// In the archived run arrays, Crater and MeshLib's prepared rows are 1 and 3.
// Trueform's fastest run was one-shot (4) on Small and prepared (5) on Medium.
const binaryCases = ['Small', 'Medium'].flatMap(size => [
  { label: `Graph, ${size}`, size, run: 'binary-graph', section: /^binary intersection graph/ },
  { label: `Arrangement, ${size}`, size, run: 'arrangement', section: /^binary arrangement/ },
]);
const binaryCaseMedian = (label, library) => {
  const { size, run } = binaryCases.find(row => row.label === label);
  const index = { Crater: 1, MeshLib: 3, Trueform: size === 'Small' ? 4 : 5 }[library];
  return [run, size.toLowerCase(), index, 'median_ms'];
};

export const caseTables = [
  {
    id: 'proximity',
    showCpuOnlyLanes: true,
    title: 'Prepared CPU measurements',
    caption: 'One prepared exterior-separated pair per call (×1), at zero contact tolerance. CPU times are pooled warm medians from two quiet process orders. MeshLib returns an f32 squared minimum and f32 witness points. Its adapter reports the f64 square root after timing.',
    file: `${originalProximityStudy}/primary.md`,
    date: { text: /(2026-11-\d{2})/ },
    competitors: { Manifold: 'n/a' },
    rows: SIZES.flatMap(size => [false, true].map(signed => {
      const label = `${signed ? 'Signed' : 'Minimum'}, ${size}`;
      const cell = col => ({ row: label, col });
      return {
        label,
        crater: cell(/^shipping crater$/),
        competitors: { MeshLib: cell(/^meshlib$/), Trueform: signed ? 'n/a' : cell(/^trueform$/) },
      };
    })),
    note: 'Search trees were prepared before timing. MeshLib and Trueform return f32 witnesses. Manifold returns a radius-limited scalar.',
  },
  {
    id: 'collision',
    title: 'Earlier binary graph and arrangement measurements',
    caption: 'One mesh pair per call (×1), median CPU time for the fastest measured variant of each library. These runs predate the exact transverse construction.',
    file: 'benchmarks/reports/COMPETITOR_COVERAGE_W16.md',
    date: { text: /Measured (\d{4}-\d{2}-\d{2}) \(UTC\)/ },
    exact: {
      file: 'benchmarks/reports/runs/2026-11-17-windows-w16-coverage/isect/results.json',
      lane: (label) => binaryCaseMedian(label, 'Crater'),
      competitor: binaryCaseMedian,
    },
    competitors: { Manifold: 'n/a' },
    rows: binaryCases.map(({ label, size, section }) => {
      const cell = { section, row: size.toLowerCase() };
      return { label, crater: { ...cell, col: /^crater cpu-only$/ }, competitors: { Trueform: { ...cell, col: /^trueform$/ }, MeshLib: { ...cell, col: /^meshlib$/ } } };
    }),
    note: 'Crater returns an f64 graph with source features, MeshLib returns f32 polylines, and Trueform returns a merged arrangement for the cut.',
  },
  {
    id: 'domains',
    title: 'CPU measurements',
    caption: 'Label both sides of each triangle on one prepared arrangement (×1). CPU computation, median ms.',
    file: 'benchmarks/reports/COMPETITOR_COVERAGE_W16.md',
    date: { text: /Measured (\d{4}-\d{2}-\d{2}) \(UTC\)/ },
    exact: {
      file: 'benchmarks/reports/runs/2026-11-17-windows-w16-coverage/isect/results.json',
      lane: (size) => ['domains', size.toLowerCase(), 0, 'median_ms'],
      competitor: (size) => ['domains', size.toLowerCase(), 1, 'median_ms'],
    },
    competitors: { MeshLib: 'n/a', Manifold: 'n/a' },
    rows: ['Small', 'Medium', 'Huge'].map(label => {
      const cell = { section: /^per-side domains/, row: label.toLowerCase() };
      return { label, crater: { ...cell, col: /^crater cpu-only$/ }, competitors: { Trueform: { ...cell, col: /^trueform$/ } } };
    }),
    note: 'These timings cover the original CPU implementation.',
  },
  {
    id: 'exactgeodesic',
    title: 'Measured',
    caption: 'One exact distance field per call, single source, on the CPU. Median ms.',
    file: EXACT,
    date: { file: EXACT, text: /## Performance \((\d{4}-\d{2}-\d{2})/ },
    // EXACT_GEODESIC.md: MeshLib's distance and path calls are fast-marching approximations (f32); none of the three computes the exact polyhedral field.
    competitors: { Trueform: 'n/a', MeshLib: 'n/a', Manifold: 'n/a' },
    // Said precisely, not as a bare "no such operation": one of them has an approximation.
    absence: 'No exact polyhedral geodesic in Trueform, MeshLib or Manifold; MeshLib offers a fast-marching approximation',
    rows: [
      exactField('Small, 1 source', /^small \(482 v, 960 f\), 1 source/),
      exactField('Medium, 1 source', /^medium \(15202 v, 30400 f\), 1 source/),
      exactField('Huge, 1 source', /^huge \(261634 v, 523264 f\), 1 source/),
    ],
  },
  {
    id: 'indexed-construction',
    title: 'Earlier cylinder and plane measurements',
    caption: 'One plain indexed mesh per call, before the cylinder and plane buffer changes. Historical CPU medians in milliseconds.',
    showCpuOnlyLanes: true,
    file: 'benchmarks/reports/COMPETITOR_COVERAGE_W16.md',
    date: { text: /Measured (\d{4}-\d{2}-\d{2}) \(UTC\)/ },
    rows: ['cylinder', 'plane'].flatMap(shape => SIZES.map((size, index) => {
      const section = shape === 'cylinder' ? /^construction: cylinder/ : /^construction: subdivided plane/;
      const hold = ['h03', 'h06', 'h11', 'h21'][index];
      const stem = `benchmarks/reports/runs/2026-11-17-windows-w16-coverage/geom/raw/${hold}/make-${shape}-${size.toLowerCase()}`;
      const measurement = (col, variant, rounds) => ({
        section, table: /^crater cpu-only \(plain\)$/, row: size.toLowerCase(), col,
        pooledReceipts: rounds.map(round => `${stem}-${variant}-r${round}.json`),
      });
      return {
        label: `${shape === 'cylinder' ? 'Cylinder' : 'Grid plane'}, ${size}`,
        crater: measurement(/^crater cpu-only \(plain\)$/, 'crater-plain', [1]),
        competitors: {
          Trueform: measurement(/^trueform \(default\)$/, 'trueform-default', [1, 2]),
          MeshLib: shape === 'cylinder' ? measurement(/^meshlib \(default\)$/, 'meshlib-default', [1, 2]) : 'n/a',
          Manifold: shape === 'cylinder' ? measurement(/^manifold \(default\)$/, 'manifold-default', [1, 2]) : 'n/a',
        },
      };
    })),
    note: 'Manifold uses a different cap triangulation. Only Crater and Trueform offer the subdivided plane.',
  },
  {
    id: 'construction',
    title: 'CPU case study',
    caption: 'One indexed, centred cube per call, on the CPU. Median nanoseconds per cube.',
    unit: 'ns',
    scale: 1e6,
    file: MATRIX,
    date: { file: MATRIX, text: /results\/(\d{4}-\d{2}-\d{2})-windows-cube-high-batch/ },
    rows: [cube('1')],
    note: 'The cube comparison uses centred cubes.',
  },
  {
    id: 'interchange',
    title: 'Binary PLY export',
    caption: 'Binary PLY export of positions and triangles. Median microseconds.',
    unit: 'µs',
    file: 'benchmarks/reports/runs/2026-11-19-windows-w24-resident-binary-ply/primary.md',
    date: { text: /native export \((\d{4}-\d{2}-\d{2})\)/i },
    competitors: { Trueform: 'not measured', Manifold: 'not measured' },
    rows: ['Cube grid', 'Deformed sphere'].map(label => {
      const cell = col => ({ section: /^native export/, row: label, col });
      return { label, crater: cell(/^cpu$/), emit: cell(/^gpu to cpu$/), resident: cell(/^gpu resident$/),
        competitors: { MeshLib: cell(/^meshlib$/) } };
    }),
  },
  {
    id: 'triangulation',
    title: 'CPU case study',
    caption: 'Constrained Delaunay triangulation of one concave contour with a hole, on the CPU. Median microseconds.',
    unit: 'µs',
    scale: 1e3,
    file: MATRIX,
    date: { file: MATRIX, text: /results\/(\d{4}-\d{2}-\d{2})-windows-triangulation/ },
    competitors: { Trueform: 'not measured', Manifold: 'not measured' },
    rows: [
      { label: 'Concave contour with a hole', ...(() => { const c = matrixCase(/triangulation-contours\/concave-hole-v1/); return { crater: c.crater, competitors: { MeshLib: c.lane('MeshLib') } }; })() },
    ],
  },
];

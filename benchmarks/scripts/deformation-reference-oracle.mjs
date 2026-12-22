// Correctness-only independent oracle; never used inside compute timing.
// All acceptance inequalities use exact BigInt arithmetic, not float diagnostics.
const SCALE = 1n << 149n;
const SOLUTION_TOLERANCE = SCALE >> 14n;
const PAIR_TOLERANCE = SCALE >> 19n;
const CHANNELS = { normals: 3, tangents: 4, tex_coords_0: 2, colors_0: 4 };
const MAX_EXACT_FREE = 196; // Exact-oracle admission bound, not a relaxed gate.
function requireThat(condition, message) { if (!condition) throw new Error(message); }
function u32(value, label) {
  requireThat(Number.isInteger(value) && value >= 0 && value <= 0xffff_ffff, `${label}: expected u32`);
  return value;
}
function abs(value) { return value < 0n ? -value : value; }
function scaledF32(bits, label) {
  u32(bits, label);
  const exponent = (bits >>> 23) & 255;
  requireThat(exponent !== 255, `${label}: nonfinite f32`);
  const fraction = BigInt(bits & 0x7f_ffff);
  const magnitude = exponent === 0 ? fraction : ((1n << 23n) + fraction) << BigInt(exponent - 1);
  return bits >>> 31 ? -magnitude : magnitude;
}
function bitRows(rows, count, width, label) {
  requireThat(Array.isArray(rows) && rows.length === count, `${label}: row count`);
  return rows.map((row, index) => {
    requireThat(Array.isArray(row) && row.length === width, `${label}[${index}]: width`);
    return row.map((bits, axis) => scaledF32(bits, `${label}[${index}][${axis}]`));
  });
}
function payload(mesh, vertices, faces, label) {
  requireThat(mesh.attributes && typeof mesh.attributes === 'object', `${label}: attributes missing`);
  requireThat(Object.keys(mesh.attributes).sort().join('|') === Object.keys(CHANNELS).sort().join('|'),
    `${label}: unexpected/missing attribute channels`);
  for (const [channel, width] of Object.entries(CHANNELS)) {
    const rows = mesh.attributes[channel];
    if (rows !== null) bitRows(rows, vertices, width, `${label}.${channel}`);
  }
  requireThat(mesh.materials === null || (Array.isArray(mesh.materials) && mesh.materials.length === faces),
    `${label}: materials shape`);
  mesh.materials?.forEach((material, index) => u32(material, `${label}.materials[${index}]`));
}
function exactEqual(actual, expected, label) {
  if (Array.isArray(expected)) {
    requireThat(Array.isArray(actual) && actual.length === expected.length, `${label}: shape changed`);
    expected.forEach((value, index) => exactEqual(actual[index], value, `${label}[${index}]`));
  } else requireThat(actual === expected, `${label}: exact payload changed`);
}
function cycleKey(face) {
  const first = face.indexOf(Math.min(...face));
  return [face[first], face[(first + 1) % 3], face[(first + 2) % 3]].join(',');
}

function analyzeFixture(fixture) {
  requireThat(fixture && [8, 32].includes(fixture.cells), 'fixture: only cells 8 or 32 admitted');
  requireThat(Array.isArray(fixture.vertices) && fixture.vertices.length > 0, 'fixture: empty vertices');
  requireThat(Array.isArray(fixture.triangles) && fixture.triangles.length > 0, 'fixture: empty triangles');
  const n = fixture.cells, count = fixture.vertices.length;
  requireThat(count <= 10_000 && fixture.triangles.length <= 20_000,
    'fixture: oracle resource bounds exceeded');
  const source = bitRows(fixture.vertices, count, 3, 'fixture.vertices');
  payload(fixture, count, fixture.triangles.length, 'fixture');
  const graph = Array.from({ length: count }, () => new Set());
  const uniqueFaces = new Set();
  fixture.triangles.forEach((face, triangle) => {
    requireThat(Array.isArray(face) && face.length === 3, `fixture triangle ${triangle}: width`);
    face.forEach(vertex => requireThat(u32(vertex, 'triangle vertex') < count, 'triangle index out of range'));
    requireThat(new Set(face).size === 3, 'out-of-contract repeated-index facet');
    const unordered = [...face].sort((a, b) => a - b).join(',');
    requireThat(!uniqueFaces.has(unordered), 'out-of-contract duplicate facet');
    uniqueFaces.add(unordered);
    for (let edge = 0; edge < 3; edge++) {
      const a = face[edge], b = face[(edge + 1) % 3];
      graph[a].add(b); graph[b].add(a);
    }
  });
  requireThat(Array.isArray(fixture.handles) && fixture.handles.length > 0, 'fixture: no handles');
  const handles = new Map();
  fixture.handles.forEach(handle => {
    requireThat(handle && u32(handle.vertex, 'handle vertex') < count, 'handle index out of range');
    requireThat(!handles.has(handle.vertex), 'duplicate handle vertex');
    bitRows([handle.target], 1, 3, 'handle target');
    handles.set(handle.vertex, handle.target);
  });
  const role = Array(count).fill('fixed');
  if (fixture.free_vertices === null) role.fill('candidate');
  else {
    requireThat(Array.isArray(fixture.free_vertices), 'free_vertices must be null or an array');
    const seen = new Set();
    fixture.free_vertices.forEach(vertex => {
      requireThat(u32(vertex, 'free vertex') < count, 'free vertex out of range');
      requireThat(!seen.has(vertex), 'duplicate free vertex'); seen.add(vertex);
      requireThat(!handles.has(vertex), 'handle/free overlap'); role[vertex] = 'candidate';
    });
  }
  handles.forEach((_, vertex) => { role[vertex] = 'handle'; });

  const components = [], componentOf = Array(count).fill(-1);
  for (let start = 0; start < count; start++) {
    if (componentOf[start] !== -1) continue;
    const id = components.length, component = [], stack = [start]; componentOf[start] = id;
    while (stack.length) {
      const vertex = stack.pop(); component.push(vertex);
      for (const neighbor of graph[vertex]) if (componentOf[neighbor] === -1) {
        componentOf[neighbor] = id; stack.push(neighbor);
      }
    }
    components.push(component);
  }
  const facesByComponent = components.map(() => []);
  for (const face of fixture.triangles) {
    requireThat(face.every(vertex => componentOf[vertex] === componentOf[face[0]]), 'face crosses components');
    facesByComponent[componentOf[face[0]]].push(face);
  }
  const gridPosition = Array(count).fill(null);
  for (let id = 0; id < components.length; id++) {
    const component = components[id], faces = facesByComponent[id];
    if (component.length === 1 && graph[component[0]].size === 0) {
      requireThat(faces.length === 0, 'isolated vertex unexpectedly has facets'); continue;
    }
    requireThat(component.length === (n + 1) ** 2 && faces.length === 2 * n * n,
      'out-of-contract component is not a complete rectangular grid');
    const minX = component.reduce((m, v) => source[v][0] < m ? source[v][0] : m, source[component[0]][0]);
    const minY = component.reduce((m, v) => source[v][1] < m ? source[v][1] : m, source[component[0]][1]);
    const step = 2n * SCALE / BigInt(n), slots = new Map(); let zTranslation;
    for (const vertex of component) {
      const dx = source[vertex][0] - minX, dy = source[vertex][1] - minY;
      requireThat(dx >= 0n && dy >= 0n && dx % step === 0n && dy % step === 0n,
        'out-of-contract grid coordinates');
      const i = Number(dx / step), j = Number(dy / step);
      requireThat(i <= n && j <= n, 'out-of-contract grid extent');
      const key = `${i},${j}`;
      requireThat(!slots.has(key), 'duplicate coordinate inside indexed grid component'); slots.set(key, vertex);
      gridPosition[vertex] = [i, j];
      const localX = -SCALE + BigInt(i) * step, localY = -SCALE + BigInt(j) * step;
      const product = localX * localY;
      requireThat(product % (8n * SCALE) === 0n, 'non-exact saddle coordinate');
      const shift = source[vertex][2] - product / (8n * SCALE);
      if (zTranslation === undefined) zTranslation = shift;
      requireThat(shift === zTranslation, 'out-of-contract source is not translated z=x*y/8 grid');
    }
    const expected = new Set();
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const a = slots.get(`${i},${j}`), b = slots.get(`${i + 1},${j}`);
      const c = slots.get(`${i},${j + 1}`), d = slots.get(`${i + 1},${j + 1}`);
      requireThat([a, b, c, d].every(v => v !== undefined), 'grid cell missing vertex');
      expected.add(cycleKey([a, b, c])); expected.add(cycleKey([b, d, c]));
    }
    for (const face of faces) requireThat(expected.delete(cycleKey(face)),
      'out-of-contract grid cell topology or winding');
    requireThat(expected.size === 0, 'grid face coverage incomplete');
  }

  // Traverse candidate-free subgraphs, not face components or spatial proximity.
  const visited = new Set();
  for (let start = 0; start < count; start++) {
    if (role[start] !== 'candidate' || visited.has(start)) continue;
    const cluster = [], stack = [start]; visited.add(start); let anchored = false;
    while (stack.length) {
      const vertex = stack.pop(); cluster.push(vertex);
      for (const neighbor of graph[vertex]) {
        if (role[neighbor] === 'fixed' || role[neighbor] === 'handle') anchored = true;
        else if (!visited.has(neighbor)) { visited.add(neighbor); stack.push(neighbor); }
      }
    }
    for (const vertex of cluster) role[vertex] = anchored ? 'active' : 'unanchored';
  }
  const active = [];
  for (let vertex = 0; vertex < count; vertex++) if (role[vertex] === 'active') {
    const ij = gridPosition[vertex];
    requireThat(ij && ij.every(coordinate => coordinate > 0 && coordinate < n),
      'barrier invalid: active vertex is not grid interior');
    requireThat(graph[vertex].size === 6, 'barrier invalid: active vertex degree is not six');
    // Check the actual graph barrier equation independently, before using max(h).
    const h8 = ([i, j]) => BigInt(i * (n - i) + j * (n - j));
    let laplacianH8 = 6n * h8(ij);
    for (const neighbor of graph[vertex]) {
      requireThat(gridPosition[neighbor], 'barrier neighbor outside grid');
      laplacianH8 -= h8(gridPosition[neighbor]);
    }
    requireThat(laplacianH8 === 8n, 'barrier invalid: Lh is not one');
    active.push(vertex);
  }
  return { n, count, source, graph, role, handles, active, components };
}

function gcd(a, b) { a = abs(a); b = abs(b); while (b) [a, b] = [b, a % b]; return a; }
function fraction(num, den = 1n) {
  requireThat(den !== 0n, 'exact solver: zero denominator');
  if (den < 0n) { num = -num; den = -den; }
  const divisor = gcd(num, den); return [num / divisor, den / divisor];
}
function subtract(a, b) { return fraction(a[0] * b[1] - b[0] * a[1], a[1] * b[1]); }

function exactN8Reference(model) {
  const { active, graph, handles, source } = model, size = active.length;
  requireThat(size <= MAX_EXACT_FREE, 'n8 exact oracle resource limit: too many grounded free vertices');
  if (!size) return [];
  const local = new Map(active.map((vertex, i) => [vertex, i]));
  const rows = active.map((vertex, i) => {
    const row = Array(size + 3).fill(0n); row[i] = BigInt(graph[vertex].size);
    for (const neighbor of graph[vertex]) {
      if (local.has(neighbor)) row[local.get(neighbor)] -= 1n;
      else if (handles.has(neighbor)) for (let axis = 0; axis < 3; axis++) {
        row[size + axis] += scaledF32(handles.get(neighbor)[axis], 'exact RHS') - source[neighbor][axis];
      }
    }
    return row;
  });
  // Independent fraction-free Bareiss elimination of integer L_ff and all RHS.
  // Grounded graph Laplacian is SPD; natural leading pivots cannot be zero.
  let previousPivot = 1n;
  for (let k = 0; k < size - 1; k++) {
    const pivot = rows[k][k]; requireThat(pivot !== 0n, 'exact solver: singular grounded matrix');
    for (let i = k + 1; i < size; i++) {
      const factor = rows[i][k];
      for (let j = k + 1; j < size + 3; j++) {
        const numerator = pivot * rows[i][j] - factor * rows[k][j];
        requireThat(numerator % previousPivot === 0n, 'exact solver: nonintegral Bareiss step');
        rows[i][j] = numerator / previousPivot;
      }
      rows[i][k] = 0n;
    }
    previousPivot = pivot;
  }
  const solution = Array.from({ length: size }, () => Array(3));
  for (let i = size - 1; i >= 0; i--) {
    requireThat(rows[i][i] !== 0n, 'exact solver: singular final pivot');
    for (let axis = 0; axis < 3; axis++) {
      let value = fraction(rows[i][size + axis]);
      for (let j = i + 1; j < size; j++) value = subtract(value,
        fraction(rows[i][j] * solution[j][axis][0], solution[j][axis][1]));
      solution[i][axis] = fraction(value[0], value[1] * rows[i][i]);
    }
  }
  return solution;
}

export function auditHarmonicFixture(fixture, result) {
  const model = analyzeFixture(fixture);
  requireThat(result && (result.status === undefined || result.status === 'ok'), 'result status is not ok');
  const output = bitRows(result.vertices, model.count, 3, 'result.vertices');
  payload(result, model.count, fixture.triangles.length, 'result');
  exactEqual(result.triangles, fixture.triangles, 'result.triangles');
  exactEqual(result.materials, fixture.materials, 'result.materials');
  for (const channel of Object.keys(CHANNELS)) exactEqual(result.attributes[channel],
    fixture.attributes[channel], `result.${channel}`);
  requireThat(result.provenance?.identity_vertex_map === true &&
    result.provenance?.identity_triangle_map === true, 'identity provenance missing/false');
  exactEqual(result.provenance.handle_vertices, [...model.handles.keys()].sort((a, b) => a - b),
    'handle provenance');
  exactEqual(result.provenance.solved_free_vertices, model.active, 'solved-free provenance');
  for (let vertex = 0; vertex < model.count; vertex++) {
    if (model.handles.has(vertex)) exactEqual(result.vertices[vertex], model.handles.get(vertex),
      `handle ${vertex}`);
    else if (model.role[vertex] !== 'active') exactEqual(result.vertices[vertex], fixture.vertices[vertex],
      `fixed/unanchored ${vertex}`);
  }
  const displacements = output.map((point, vertex) => point.map((value, axis) => value - model.source[vertex][axis]));
  let maxResidual = 0n;
  for (const vertex of model.active) for (let axis = 0; axis < 3; axis++) {
    let residual = BigInt(model.graph[vertex].size) * displacements[vertex][axis];
    for (const neighbor of model.graph[vertex]) residual -= displacements[neighbor][axis];
    if (abs(residual) > maxResidual) maxResidual = abs(residual);
  }
  const barrier = BigInt(model.n * model.n / 16);
  requireThat(barrier * maxResidual <= SOLUTION_TOLERANCE,
    'harmonic solution tolerance failed: exact grounded residual/barrier');
  let maxExactError = 0;
  if (model.n === 8) {
    const exact = exactN8Reference(model);
    for (let local = 0; local < model.active.length; local++) for (let axis = 0; axis < 3; axis++) {
      const [num, den] = exact[local][axis];
      const numerator = abs(displacements[model.active[local]][axis] * den - num);
      requireThat(numerator <= SOLUTION_TOLERANCE * den, 'n8 exact-rational solution tolerance failed');
      maxExactError = Math.max(maxExactError, Number(numerator) / Number(den) / Number(SCALE));
    }
  }
  // Floating diagnostics are informational ONLY; acceptance above is exact.
  return { cells: model.n, vertex_count: model.count, triangle_count: fixture.triangles.length,
    unique_edges: model.graph.reduce((sum, neighbors) => sum + neighbors.size, 0) / 2,
    component_count: model.components.length, handle_count: model.handles.size,
    solved_free_vertices: [...model.active],
    unchanged_unanchored_vertices: model.role.filter(role => role === 'unanchored').length,
    residual_scaled_integer: maxResidual.toString(), residual_scale_power: 149,
    barrier: Number(barrier), certified_error_bound: Number(barrier * maxResidual) / Number(SCALE),
    exact_n8_checked: model.n === 8, maximum_exact_n8_error: model.n === 8 ? maxExactError : null };
}

export function compareHarmonicResults(fixture, a, b) {
  const auditA = auditHarmonicFixture(fixture, a), auditB = auditHarmonicFixture(fixture, b);
  let maximum = 0n;
  for (let vertex = 0; vertex < fixture.vertices.length; vertex++) for (let axis = 0; axis < 3; axis++) {
    const difference = abs(scaledF32(a.vertices[vertex][axis], 'pair A') -
      scaledF32(b.vertices[vertex][axis], 'pair B'));
    requireThat(difference <= PAIR_TOLERANCE, 'paired coordinate tolerance 2^-19 failed');
    if (difference > maximum) maximum = difference;
  }
  return { a: auditA, b: auditB, maximum_coordinate_difference: Number(maximum) / Number(SCALE),
    solution_tolerance: 2 ** -14, pair_tolerance: 2 ** -19 };
}

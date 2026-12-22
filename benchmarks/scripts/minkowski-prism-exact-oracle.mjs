// SOURCE-ONLY DEVELOPMENT DRAFT. Root owns every execution and promotion gate.
// Independent integer geometry: no PhotonMesh/Manifold predicates or hull code.
import { createHash } from 'node:crypto';

export const INPUT_SCHEMA = 'MIP1-v1-sum-two-f32-point-buffers';
export const UNIT_EXPONENT = 1074; // A unit is exactly 2^-1074, including f64 subnormals.
const F32_UNIT_SHIFT = 925n;
const MAX_BYTES = 128 * 1024;
const MAX_POINTS = 4096;
const MAX_PAIRS = 1_048_576;
const MAX_MESH_VERTICES = 16_384;
const MAX_MESH_TRIANGLES = 32_768;
const fail = (message) => { throw new Error(`Minkowski exact oracle: ${message}`); };
const check = (condition, message) => { if (!condition) fail(message); };
const abs = (n) => n < 0n ? -n : n;
const sign = (n) => n < 0n ? -1 : n > 0n ? 1 : 0;
const cmp = (a, b) => a < b ? -1 : a > b ? 1 : 0;
const key = (point) => point.join(',');
const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
const add = (a, b) => a.map((v, i) => v + b[i]);
const sub = (a, b) => a.map((v, i) => v - b[i]);
const dot = (a, b) => a.reduce((sum, v, i) => sum + v * b[i], 0n);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const orient2 = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
const lex = (a, b) => cmp(a[0], b[0]) || cmp(a[1], b[1]) || (a.length === 3 ? cmp(a[2], b[2]) : 0);
const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');
const integer = (n, min, max, name) => check(Number.isSafeInteger(n) && n >= min && n <= max, `${name} is outside ${min}..${max}`);
const sourceStateShape = (value) => typeof value === 'string' && /^[0-9a-f]{40}(?:-clean|-dirty|-scratch-development)?$/.test(value);
const exactTagAt = (bytes, offset, tag) => bytes.subarray(offset, offset + tag.length).equals(Buffer.from(tag, 'ascii'));

export function decodeF32Bits(bits) {
  integer(bits, 0, 0xffff_ffff, 'f32 bits');
  const exponent = (bits >>> 23) & 0xff;
  const fraction = BigInt(bits & 0x7f_ffff);
  check(exponent !== 0xff, 'non-finite f32 coordinate');
  const magnitude = exponent === 0 ? fraction << F32_UNIT_SHIFT : (0x80_0000n + fraction) << (BigInt(exponent - 1) + F32_UNIT_SHIFT);
  return (bits >>> 31) === 0 ? magnitude : -magnitude;
}

export function decodeF64Hex(hex) {
  check(typeof hex === 'string' && /^[0-9a-f]{16}$/.test(hex), 'f64 bit string must be sixteen lower-case hexadecimal digits');
  const bits = BigInt(`0x${hex}`);
  const exponent = Number((bits >> 52n) & 0x7ffn);
  const fraction = bits & 0x000f_ffff_ffff_ffffn;
  check(exponent !== 0x7ff, 'non-finite f64 coordinate');
  const magnitude = exponent === 0 ? fraction : (0x0010_0000_0000_0000n + fraction) << BigInt(exponent - 1);
  return (bits >> 63n) === 0n ? magnitude : -magnitude;
}

// Proves exact representability, rather than casting a double after the fact.
export function exactF32Bits(units) {
  check(typeof units === 'bigint', 'exactF32Bits requires an integer dyadic coordinate');
  const negative = units < 0n;
  let magnitude = abs(units);
  if (magnitude === 0n) return 0; // Geometric zero canonicalization only.
  const lowMask = (1n << F32_UNIT_SHIFT) - 1n;
  check((magnitude & lowMask) === 0n, 'coordinate needs sub-f32 precision');
  magnitude >>= F32_UNIT_SHIFT;
  let payload;
  if (magnitude < 0x80_0000n) {
    payload = Number(magnitude);
  } else {
    const shift = BigInt(magnitude.toString(2).length - 24);
    const roundingMask = (1n << shift) - 1n;
    check((magnitude & roundingMask) === 0n, 'coordinate requires rounded f32 arithmetic');
    const exponent = Number(shift) + 1;
    check(exponent <= 254, 'coordinate overflows finite f32');
    const mantissa = magnitude >> shift;
    check(mantissa >= 0x80_0000n && mantissa <= 0xff_ffffn, 'invalid exact f32 significand');
    payload = exponent * 0x80_0000 + Number(mantissa - 0x80_0000n);
  }
  return (payload + (negative ? 0x8000_0000 : 0)) >>> 0;
}

function decodePoints(values, representation, label) {
  check(Array.isArray(values) && values.length <= MAX_MESH_VERTICES, `${label} must be a bounded point array`);
  const decode = representation === 'f32-u32' ? decodeF32Bits : representation === 'f64-hex' ? decodeF64Hex : null;
  check(decode !== null, 'unknown point coordinate representation');
  return values.map((point, index) => {
    check(Array.isArray(point) && point.length === 3, `${label}[${index}] must have three coordinates`);
    return point.map(decode);
  });
}

export function encodePairInput(leftBits, rightBits, operation = 0) {
  integer(operation, 0, 0, 'operation (only SUM is admitted)');
  for (const [label, values] of [['left', leftBits], ['right', rightBits]]) {
    integer(values.length, 0, MAX_POINTS, `${label} count`);
    decodePoints(values, 'f32-u32', label);
  }
  check(leftBits.length * rightBits.length <= MAX_PAIRS, 'candidate pair bound exceeded');
  const bytes = Buffer.alloc(32 + 12 * (leftBits.length + rightBits.length));
  bytes.write('MIP1', 0, 'ascii'); bytes.writeUInt32LE(1, 4); bytes.writeUInt32LE(operation, 8);
  let offset = 12;
  for (const [tag, values] of [['LPTS', leftBits], ['RPTS', rightBits]]) {
    bytes.write(tag, offset, 'ascii'); bytes.writeUInt32LE(values.length, offset + 4); offset += 8;
    for (const point of values) for (const bits of point) { bytes.writeUInt32LE(bits, offset); offset += 4; }
  }
  bytes.write('END1', offset, 'ascii');
  check(offset + 4 === bytes.length && bytes.length <= MAX_BYTES, 'bad encoded pair framing');
  return bytes;
}

export function decodePairInput(bytes) {
  check(Buffer.isBuffer(bytes) || bytes instanceof Uint8Array, 'pair input must be bytes');
  const data = Buffer.from(bytes);
  check(data.length >= 32 && data.length <= MAX_BYTES, 'pair input byte bound');
  check(exactTagAt(data, 0, 'MIP1'), 'pair input magic');
  check(data.readUInt32LE(4) === 1, 'pair input version');
  check(data.readUInt32LE(8) === 0, 'pair input operation is not SUM');
  let offset = 12;
  const readOperand = (tag) => {
    check(offset + 8 <= data.length && exactTagAt(data, offset, tag), `${tag} tag`);
    const count = data.readUInt32LE(offset + 4); offset += 8;
    integer(count, 0, MAX_POINTS, `${tag} count`);
    check(offset + 12 * count + 4 <= data.length, `${tag} point payload truncated`);
    const bits = Array.from({ length: count }, () => Array.from({ length: 3 }, () => { const value = data.readUInt32LE(offset); offset += 4; return value; }));
    const points = decodePoints(bits, 'f32-u32', tag);
    return { bits, points };
  };
  const left = readOperand('LPTS'); const right = readOperand('RPTS');
  check(left.points.length * right.points.length <= MAX_PAIRS, 'candidate pair bound exceeded');
  check(offset + 4 === data.length && exactTagAt(data, offset, 'END1'), 'pair input END1/exact EOF');
  return { schema: INPUT_SCHEMA, operation: 'sum', left_bits: left.bits, right_bits: right.bits, left: left.points, right: right.points, input_sha256: sha256(data), input_bytes: data.length };
}

function lensBits(m, shear, translation64) {
  integer(m, 1, 32, 'lens m');
  const ring = [];
  for (let k = -m; k <= m; ++k) ring.push([4 * k, 4 * (k * k - m * m)]);
  for (let k = m - 1; k > -m; --k) ring.push([4 * k, 4 * (m * m - k * k)]);
  check(ring.length === 4 * m, 'lens ring count');
  const factor = 1n << 1068n; // exact units for one sixty-fourth
  return [-4 * m, 4 * m].flatMap((z) => ring.map(([x, y]) => {
    const sx = shear ? x + y / 4 : x;
    check(Number.isInteger(sx), 'shear left the exact denominator-64 lattice');
    return [sx + translation64[0], y + translation64[1], z + translation64[2]].map((n) => exactF32Bits(BigInt(n) * factor));
  }));
}

export function generatePrismFixtures() {
  const definitions = [
    ['lens16x24-aligned', 2, 3, false], ['lens16x24-sheared', 2, 3, true],
    ['lens32x48-aligned', 4, 6, false], ['lens32x48-sheared', 4, 6, true],
  ];
  const fixtures = definitions.map(([id, leftM, rightM, shear]) => {
    const leftBits = lensBits(leftM, false, [24, -40, 28]);
    const rightBits = lensBits(rightM, shear, [0, 0, 0]);
    const bytes = encodePairInput(leftBits, rightBits);
    return { id, bytes, descriptor: { generator: 'exact-prismatic-lens-dyadic64-v1', left_m: leftM, right_m: rightM, shear_right_xy: shear, left_translation_sixty_fourths: [24, -40, 28], right_translation_sixty_fourths: [0, 0, 0], left_count: leftBits.length, right_count: rightBits.length, input_sha256: sha256(bytes) } };
  });
  const leftBits = lensBits(2, false, [24, -40, 28]);
  const rightBits = lensBits(3, true, [256, 0, 0]);
  const bytes = encodePairInput(leftBits, rightBits);
  fixtures.push({ id: 'lens16x24-right-translated-out-of-contract', bytes, descriptor: { generator: 'exact-prismatic-lens-dyadic64-v1', timed: false, reason: 'right body excludes origin; native A-union-(A+B) is not an unrestricted SUM', right_translation_sixty_fourths: [256, 0, 0], left_count: leftBits.length, right_count: rightBits.length, input_sha256: sha256(bytes) } });
  return fixtures;
}

function unique(points) { return [...new Map(points.map((point) => [key(point), point])).values()].sort(lex); }
export function exactHull2(points) {
  const values = unique(points);
  check(values.length >= 3, 'prism XY set has fewer than three distinct points');
  const chain = (ordered) => {
    const result = [];
    for (const point of ordered) {
      while (result.length >= 2 && orient2(result.at(-2), result.at(-1), point) <= 0n) result.pop();
      result.push(point);
    }
    return result;
  };
  const lower = chain(values); const upper = chain([...values].reverse());
  const hull = lower.slice(0, -1).concat(upper.slice(0, -1));
  check(hull.length >= 3 && polygonArea2(hull) > 0n, 'prism XY hull is not strictly two-dimensional');
  return hull;
}

function polygonArea2(polygon) { return polygon.reduce((sum, point, i) => { const next = polygon[(i + 1) % polygon.length]; return sum + point[0] * next[1] - point[1] * next[0]; }, 0n); }
function cyclicEqual(a, b) {
  if (a.length !== b.length) return false;
  const first = b.findIndex((point) => same(a[0], point));
  return first >= 0 && a.every((point, i) => same(point, b[(first + i) % b.length]));
}

function derivePrism(points, label) {
  check(points.length >= 6, `${label} prism needs at least six stored points`);
  const zMin = points.reduce((z, p) => p[2] < z ? p[2] : z, points[0][2]);
  const zMax = points.reduce((z, p) => p[2] > z ? p[2] : z, points[0][2]);
  check(zMin < zMax, `${label} prism has zero height`);
  const polygon = exactHull2(points.map((p) => p.slice(0, 2)));
  const bottom = exactHull2(points.filter((p) => p[2] === zMin).map((p) => p.slice(0, 2)));
  const top = exactHull2(points.filter((p) => p[2] === zMax).map((p) => p.slice(0, 2)));
  check(cyclicEqual(polygon, bottom) && cyclicEqual(polygon, top), `${label} actual stored points do not induce a prism`);
  // The entire point hull is a prism: both extreme rings exist; all points are
  // within their common XY convex hull and the exact z interval. Interior points
  // and duplicates are allowed without trusting a generator descriptor.
  const originInsideXY = polygon.every((p, i) => orient2(p, polygon[(i + 1) % polygon.length], [0n, 0n]) >= 0n);
  const originInteriorXY = polygon.every((p, i) => orient2(p, polygon[(i + 1) % polygon.length], [0n, 0n]) > 0n);
  return { polygon, zMin, zMax, originContained: originInsideXY && zMin <= 0n && zMax >= 0n, originInterior: originInteriorXY && zMin < 0n && zMax > 0n };
}

function gcd(a, b) { a = abs(a); b = abs(b); while (b !== 0n) { [a, b] = [b, a % b]; } return a; }
function supportFacet(polygon, id) {
  const normal = cross(sub(polygon[1], polygon[0]), sub(polygon[2], polygon[0]));
  check(normal.some((n) => n !== 0n), 'expected support facet is degenerate');
  const distance = dot(normal, polygon[0]);
  let divisor = 0n; for (const n of [...normal, distance]) divisor = gcd(divisor, n);
  const n = normal.map((v) => v / divisor); const d = distance / divisor;
  const drop = n.findIndex((v) => v !== 0n);
  const project = (point) => point.filter((_, axis) => axis !== drop);
  const projected = polygon.map(project);
  return { id, polygon, normal: n, distance: d, planeKey: [...n, d].join(','), project, projected, area2: abs(polygonArea2(projected)), projectedWinding: sign(polygonArea2(projected)) };
}

function prismBoundary(polygon, zMin, zMax) {
  const bottom = polygon.map(([x, y]) => [x, y, zMin]); const top = polygon.map(([x, y]) => [x, y, zMax]);
  const facets = [supportFacet([...bottom].reverse(), 'bottom'), supportFacet(top, 'top')];
  for (let i = 0; i < polygon.length; ++i) { const j = (i + 1) % polygon.length; facets.push(supportFacet([bottom[i], bottom[j], top[j], top[i]], `side-${i}`)); }
  const expectedVertices = [...bottom, ...top];
  for (const vertex of expectedVertices) check(facets.every((facet) => dot(facet.normal, vertex) <= facet.distance), 'independent expected facet winding error');
  return { polygon, zMin, zMax, facets, expectedVertices, volume6: 3n * polygonArea2(polygon) * (zMax - zMin) };
}

export function analyzePrismPair(input, { requireRightOrigin = true } = {}) {
  const pair = Buffer.isBuffer(input) || input instanceof Uint8Array ? decodePairInput(input) : input;
  check(pair && pair.operation === 'sum' && Array.isArray(pair.left) && Array.isArray(pair.right), 'decoded SUM pair required');
  const leftPrism = derivePrism(pair.left, 'left'); const rightPrism = derivePrism(pair.right, 'right');
  if (requireRightOrigin) check(rightPrism.originContained, 'right convex body does not contain the origin (native semantic admission fails)');
  const candidates = new Map(); const provenance = new Map();
  for (let i = 0; i < pair.left.length; ++i) for (let j = 0; j < pair.right.length; ++j) {
    const point = add(pair.left[i], pair.right[j]);
    // Every actual pair must be exactly f32-representable, not just hull extrema.
    point.forEach(exactF32Bits);
    const coordinateKey = key(point); candidates.set(coordinateKey, point);
    if (!provenance.has(coordinateKey)) provenance.set(coordinateKey, []);
    provenance.get(coordinateKey).push({ left_point: i, right_point: j });
  }
  const sortedCandidates = [...candidates.values()].sort(lex);
  const polygon = exactHull2(sortedCandidates.map((p) => p.slice(0, 2)));
  const zMin = leftPrism.zMin + rightPrism.zMin; const zMax = leftPrism.zMax + rightPrism.zMax;
  return { pair, leftPrism, rightPrism, ...prismBoundary(polygon, zMin, zMax), sortedCandidates, provenance, counts: { source_pair_count: pair.left.length * pair.right.length, candidate_pair_count: unique(pair.left).length * unique(pair.right).length, unique_candidate_count: candidates.size } };
}

const unorderedEdge = (a, b) => a < b ? `${a}:${b}` : `${b}:${a}`;
function addEdge(map, a, b, triangle) {
  const k = unorderedEdge(a, b); if (!map.has(k)) map.set(k, []); map.get(k).push({ a, b, triangle });
}
function between(value, a, b) { return value >= (a < b ? a : b) && value <= (a > b ? a : b); }
function onSegment(point, a, b) { return orient2(a, b, point) === 0n && between(point[0], a[0], b[0]) && between(point[1], a[1], b[1]); }
function segmentsIntersect(a, b, c, d) {
  const oa = orient2(a, b, c), ob = orient2(a, b, d), oc = orient2(c, d, a), od = orient2(c, d, b);
  return (sign(oa) * sign(ob) < 0 && sign(oc) * sign(od) < 0) || (oa === 0n && onSegment(c, a, b)) || (ob === 0n && onSegment(d, a, b)) || (oc === 0n && onSegment(a, c, d)) || (od === 0n && onSegment(b, c, d));
}
function positiveTriangleOverlap(a, b) {
  for (const triangle of [a, b]) for (let i = 0; i < 3; ++i) {
    const p = triangle[i], q = triangle[(i + 1) % 3]; const axis = [p[1] - q[1], q[0] - p[0]];
    const av = a.map((v) => dot(axis, v)), bv = b.map((v) => dot(axis, v));
    const minA = av.reduce((x, y) => x < y ? x : y), maxA = av.reduce((x, y) => x > y ? x : y);
    const minB = bv.reduce((x, y) => x < y ? x : y), maxB = bv.reduce((x, y) => x > y ? x : y);
    if (maxA <= minB || maxB <= minA) return false;
  }
  return true;
}

function auditFacetCoverage(facet, triangleIds, points, triangles) {
  check(triangleIds.length > 0, `support facet ${facet.id} is missing`);
  const edgeMap = new Map(); let area2 = 0n;
  const projected = new Map(triangleIds.map((t) => [t, triangles[t].map((v) => facet.project(points[v]))]));
  for (const t of triangleIds) {
    const tri = triangles[t], p = projected.get(t);
    const signed = orient2(...p);
    check(sign(signed) === facet.projectedWinding, `wrong facet winding ${facet.id}/${t}`);
    area2 += abs(signed);
    for (const v of p) for (let j = 0; j < facet.projected.length; ++j) check(sign(orient2(facet.projected[j], facet.projected[(j + 1) % facet.projected.length], v)) * facet.projectedWinding >= 0, `triangle leaves facet ${facet.id}`);
    for (let j = 0; j < 3; ++j) addEdge(edgeMap, tri[j], tri[(j + 1) % 3], t);
  }
  check(area2 === facet.area2, `facet projected area mismatch/gap/overlap ${facet.id}`);
  // Exact convex SAT forbids positive-area overlap. Boundary contacts must be
  // actual shared indexed vertices/full edges, not T-junctions or partial seams.
  for (let i = 0; i < triangleIds.length; ++i) for (let j = i + 1; j < triangleIds.length; ++j) {
    const ti = triangleIds[i], tj = triangleIds[j]; const a = projected.get(ti), b = projected.get(tj);
    check(!positiveTriangleOverlap(a, b), `positive-area overlapping facet triangles ${facet.id}/${ti}/${tj}`);
    for (let ei = 0; ei < 3; ++ei) for (let ej = 0; ej < 3; ++ej) {
      const ai = triangles[ti][ei], aj = triangles[ti][(ei + 1) % 3], bi = triangles[tj][ej], bj = triangles[tj][(ej + 1) % 3];
      const p = a[ei], q = a[(ei + 1) % 3], r = b[ej], s = b[(ej + 1) % 3];
      if (!segmentsIntersect(p, q, r, s)) continue;
      if ((ai === bi && aj === bj) || (ai === bj && aj === bi)) continue;
      const common = [ai, aj].filter((id) => id === bi || id === bj);
      check(common.length === 1, `crossing/unindexed facet contact ${facet.id}`);
      const shared = facet.project(points[common[0]]);
      // Every other endpoint must be off the other segment. Otherwise the
      // intersection includes a partial collinear overlap or a T-junction.
      for (const id of [ai, aj]) if (id !== common[0]) check(!onSegment(facet.project(points[id]), r, s), `partial overlap/T-junction ${facet.id}`);
      for (const id of [bi, bj]) if (id !== common[0]) check(!onSegment(facet.project(points[id]), p, q), `partial overlap/T-junction ${facet.id}`);
      check(onSegment(shared, p, q) && onSegment(shared, r, s), 'shared boundary contact inconsistency');
    }
  }
  const perimeterSegments = facet.polygon.map(() => []);
  for (const edges of edgeMap.values()) {
    if (edges.length === 2) { check(edges[0].a === edges[1].b && edges[0].b === edges[1].a, `non-cancelling facet interior edge ${facet.id}`); continue; }
    check(edges.length === 1, `non-manifold facet edge ${facet.id}`);
    const { a, b } = edges[0]; const pa = facet.project(points[a]), pb = facet.project(points[b]);
    const side = facet.projected.findIndex((p, i) => onSegment(pa, p, facet.projected[(i + 1) % facet.projected.length]) && onSegment(pb, p, facet.projected[(i + 1) % facet.projected.length]));
    check(side >= 0, `internal uncancelled facet edge/gap ${facet.id}`);
    const start = facet.projected[side], end = facet.projected[(side + 1) % facet.projected.length]; const delta = sub(end, start);
    const ta = dot(sub(pa, start), delta), tb = dot(sub(pb, start), delta);
    check(ta < tb, `facet perimeter edge points backwards ${facet.id}`);
    perimeterSegments[side].push([ta, tb]);
  }
  for (let i = 0; i < perimeterSegments.length; ++i) {
    const segments = perimeterSegments[i].sort((a, b) => cmp(a[0], b[0]));
    const delta = sub(facet.projected[(i + 1) % facet.projected.length], facet.projected[i]); let position = 0n;
    for (const [a, b] of segments) { check(a === position, `facet perimeter gap/overlap ${facet.id}/${i}`); position = b; }
    check(position === dot(delta, delta), `incomplete expected facet perimeter ${facet.id}/${i}`);
  }
}

// Focused oracle regression seam. Not a replacement for the whole solid gate.
export function auditFacetCellsForTests(analysis, facetIndex, mesh) {
  integer(facetIndex, 0, analysis.facets.length - 1, 'test facet index');
  const points = decodePoints(mesh.vertices_bits, 'f32-u32', 'test facet vertices');
  const triangles = mesh.triangles.map((triangle) => {
    check(Array.isArray(triangle) && triangle.length === 3, 'test facet triangle framing');
    triangle.forEach((v) => integer(v, 0, points.length - 1, 'test facet vertex index'));
    check(new Set(triangle).size === 3, 'test facet repeated vertex'); return triangle;
  });
  const facet = analysis.facets[facetIndex];
  check(triangles.every((t) => t.every((v) => dot(facet.normal, points[v]) === facet.distance)), 'test facet point leaves the support plane');
  auditFacetCoverage(facet, triangles.map((_, i) => i), points, triangles);
  return 'exact-facet-cell-coverage-pass';
}

export function auditIndexedSurfaceTopology(vertexCount, triangles) {
  integer(vertexCount, 4, MAX_MESH_VERTICES, 'topology vertex count');
  integer(triangles.length, 4, MAX_MESH_TRIANGLES, 'topology triangle count');
  const allEdges = new Map(), used = new Set(), triangleKeys = new Set();
  for (let t = 0; t < triangles.length; ++t) {
    const ids = triangles[t]; check(Array.isArray(ids) && ids.length === 3, 'topology triangle framing');
    ids.forEach((v) => integer(v, 0, vertexCount - 1, 'topology vertex index')); check(new Set(ids).size === 3, 'topology triangle repeats an index');
    const tk = [...ids].sort((a, b) => a - b).join(':'); check(!triangleKeys.has(tk), 'topology duplicate facet'); triangleKeys.add(tk);
    for (let j = 0; j < 3; ++j) { used.add(ids[j]); addEdge(allEdges, ids[j], ids[(j + 1) % 3], t); }
  }
  check(used.size === vertexCount, 'unreferenced output mesh vertex');
  for (const edges of allEdges.values()) check(edges.length === 2 && edges[0].a === edges[1].b && edges[0].b === edges[1].a, 'mesh edge is open, non-manifold, or has a directed winding conflict');
  const adjacency = Array.from({ length: vertexCount }, () => new Set());
  for (const triangle of triangles) for (let i = 0; i < 3; ++i) { adjacency[triangle[i]].add(triangle[(i + 1) % 3]); adjacency[triangle[i]].add(triangle[(i + 2) % 3]); }
  const reached = new Set([0]), pending = [0]; while (pending.length) for (const v of adjacency[pending.pop()]) if (!reached.has(v)) { reached.add(v); pending.push(v); }
  check(reached.size === vertexCount, 'mesh surface has an extra disconnected component');
  for (let vertex = 0; vertex < vertexCount; ++vertex) {
    const link = new Map(); const linkEdges = new Set();
    for (const triangle of triangles) if (triangle.includes(vertex)) {
      const other = triangle.filter((id) => id !== vertex); const ek = unorderedEdge(...other);
      check(!linkEdges.has(ek), `duplicate vertex-link edge at ${vertex}`); linkEdges.add(ek);
      for (let i = 0; i < 2; ++i) { if (!link.has(other[i])) link.set(other[i], new Set()); link.get(other[i]).add(other[1 - i]); }
    }
    check(link.size >= 3 && [...link.values()].every((neighbors) => neighbors.size === 2), `vertex ${vertex} link is not a cycle`);
    const first = link.keys().next().value, visited = new Set([first]), stack = [first];
    while (stack.length) for (const v of link.get(stack.pop())) if (!visited.has(v)) { visited.add(v); stack.push(v); }
    check(visited.size === link.size, `bow-tie/disconnected vertex link at ${vertex}`);
  }
  check(vertexCount - allEdges.size + triangles.length === 2, 'mesh Euler characteristic is not two');
  return { vertex_count: vertexCount, edge_count: allEdges.size, triangle_count: triangles.length, euler: 2 };
}

export function auditPrismMesh(analysis, mesh, { representation = 'f32-u32', requireExtremeVerticesOnly = false } = {}) {
  check(mesh && Array.isArray(mesh.vertices_bits) && Array.isArray(mesh.triangles), 'mesh must contain vertices_bits and triangles');
  integer(mesh.vertices_bits.length, 4, MAX_MESH_VERTICES, 'mesh vertex count');
  integer(mesh.triangles.length, 4, MAX_MESH_TRIANGLES, 'mesh triangle count');
  const points = decodePoints(mesh.vertices_bits, representation, 'mesh vertices');
  const pointKeys = points.map(key); check(new Set(pointKeys).size === points.length, 'duplicate geometric mesh vertices (no implicit weld/repair admitted)');
  const expectedKeys = new Set(analysis.expectedVertices.map(key));
  for (const expected of expectedKeys) check(pointKeys.includes(expected), 'missing exact extreme vertex');
  if (requireExtremeVerticesOnly) check(points.length === expectedKeys.size && pointKeys.every((k) => expectedKeys.has(k)), 'rich hull emitted a non-extreme support vertex');
  for (const point of points) {
    check(analysis.facets.every((f) => dot(f.normal, point) <= f.distance), 'mesh vertex lies outside exact expected solid');
    check(analysis.facets.some((f) => dot(f.normal, point) === f.distance), 'mesh vertex is inside the solid rather than on its boundary');
  }
  const triangles = mesh.triangles.map((triangle, index) => {
    check(Array.isArray(triangle) && triangle.length === 3, `triangle ${index} is not an index triple`);
    triangle.forEach((v) => integer(v, 0, points.length - 1, `triangle ${index} vertex`));
    check(new Set(triangle).size === 3, `triangle ${index} repeats an index`);
    return [...triangle];
  });
  const facetTriangles = analysis.facets.map(() => []), triangleFacet = [], triangleKeys = new Set();
  let volume6 = 0n;
  for (let t = 0; t < triangles.length; ++t) {
    const ids = triangles[t], p = ids.map((id) => points[id]); const normal = cross(sub(p[1], p[0]), sub(p[2], p[0]));
    check(normal.some((n) => n !== 0n), `zero-area triangle ${t}`);
    const tk = [...ids].sort((a, b) => a - b).join(':'); check(!triangleKeys.has(tk), `duplicate triangle ${t}`); triangleKeys.add(tk);
    const matching = analysis.facets.map((f, i) => p.every((v) => dot(f.normal, v) === f.distance) ? i : -1).filter((i) => i >= 0);
    check(matching.length === 1, `triangle ${t} is not on exactly one expected supporting facet`);
    const f = matching[0]; check(dot(normal, analysis.facets[f].normal) > 0n, `inward triangle ${t}`);
    facetTriangles[f].push(t); triangleFacet.push(f);
    volume6 += dot(p[0], cross(p[1], p[2]));
  }
  const topology = auditIndexedSurfaceTopology(points.length, triangles);
  check(volume6 > 0n && volume6 === analysis.volume6, 'exact signed volume mismatch');
  analysis.facets.forEach((facet, i) => auditFacetCoverage(facet, facetTriangles[i], points, triangles));
  return { status: 'exact-prismatic-solid-pass', representation, ...topology, support_facet_count: analysis.facets.length, boundary_edges: 0, non_manifold_edges: 0, orientation_conflicts: 0, exact_volume6_units: volume6.toString(), coordinate_unit_exponent: UNIT_EXPONENT, triangleFacet, points, triangles };
}

export function auditPhotonMinkowskiRecord(analysis, record, { expectedSourceState } = {}) {
  check(record && record.operation === 'sum', 'PhotonMesh record operation is not SUM');
  if (expectedSourceState !== undefined) {
    check(sourceStateShape(expectedSourceState), 'expected full source state must be bound explicitly (exact commit plus declared state suffix)');
    check(record.schema === 'minkowski-capability-output-1' && record.library === 'photonmesh' && record.library_revision === null && record.source_state === expectedSourceState, 'PhotonMesh source/library envelope identity');
    check(record.timed === false && record.result_cache_hits === 0 && record.status === 'ok' && record.message === '', 'PhotonMesh capability status/timer/cache contract');
    exactFields(record, ['schema', 'library', 'library_revision', 'source_state', 'build_profile', 'build_flags', 'operation', 'timed', 'result_cache_hits', 'repeat', 'input', 'status', 'message', 'mesh', 'attributes', 'materials', 'candidate_hull', 'vertex_provenance', 'source_pair_count', 'candidate_pair_count', 'unique_candidate_count'], 'complete PhotonMesh capability envelope');
    check(typeof record.build_profile === 'string' && record.build_profile.length > 0 && typeof record.build_flags === 'string', 'PhotonMesh build metadata shape');
    integer(record.repeat, 0, 2, 'PhotonMesh repeat index');
    exactFields(record.input, ['left_bits', 'right_bits'], 'PhotonMesh recorded input');
    check(equalJson(record.input.left_bits, analysis.pair.left_bits) && equalJson(record.input.right_bits, analysis.pair.right_bits), 'PhotonMesh record actual input bits differ from the tagged fixture');
  }
  for (const [name, value] of Object.entries(analysis.counts)) check(record[name] === value, `forged/missing ${name}`);
  const hull = record.candidate_hull;
  exactFields(hull, ['dimension', 'geometry_kind', 'vertices_bits', 'vertex_sources', 'input_disposition', 'facets', 'triangle_facets', 'planar_normal_bits'], 'PhotonMesh full candidate hull');
  check(hull.dimension === 'Volume' && hull.geometry_kind === 'solid' && hull.planar_normal_bits === null, 'PhotonMesh hull classification/normal');
  exactFields(record.mesh, ['vertices_bits', 'triangles'], 'PhotonMesh complete indexed mesh');
  check(equalJson(record.mesh.vertices_bits, hull.vertices_bits), 'PhotonMesh mesh alias differs from candidate hull positions');
  exactFields(record.attributes, ['normals', 'tangents', 'tex_coords_0', 'colors_0'], 'PhotonMesh full mesh attributes');
  check(Object.values(record.attributes).every((value) => value === null) && record.materials === null, 'point-set hull unexpectedly emits attributes/materials');
  const geometry = auditPrismMesh(analysis, record.mesh, { requireExtremeVerticesOnly: true });
  check(Array.isArray(hull.vertex_sources) && hull.vertex_sources.length === geometry.points.length, 'hull vertex source cardinality');
  const candidateIndex = new Map(analysis.sortedCandidates.map((p, i) => [key(p), i]));
  const vertexIndex = new Map(geometry.points.map((p, i) => [key(p), i]));
  for (let i = 0; i < geometry.points.length; ++i) check(hull.vertex_sources[i] === candidateIndex.get(key(geometry.points[i])), 'hull vertex_sources do not name the exact sorted unique candidate');
  check(Array.isArray(hull.input_disposition) && hull.input_disposition.length === analysis.sortedCandidates.length, 'candidate disposition cardinality');
  for (let i = 0; i < analysis.sortedCandidates.length; ++i) {
    const d = hull.input_disposition[i]; const v = vertexIndex.get(key(analysis.sortedCandidates[i]));
    if (v === undefined) check(d && Object.keys(d).length === 1 && d.kind === 'not-hull-vertex', `incorrect non-support disposition ${i}`);
    else check(d && Object.keys(d).length === 2 && d.kind === 'hull-vertex' && d.vertex === v, `incorrect support disposition ${i}`);
  }
  check(Array.isArray(record.vertex_provenance) && record.vertex_provenance.length === geometry.points.length, 'support provenance cardinality');
  for (let i = 0; i < geometry.points.length; ++i) {
    const actual = record.vertex_provenance[i], expected = analysis.provenance.get(key(geometry.points[i]));
    exactFields(actual, ['output_vertex', 'source_pairs'], 'support provenance record');
    check(actual && actual.output_vertex === i && Array.isArray(actual.source_pairs) && actual.source_pairs.length === expected.length, `support provenance ${i} cardinality/output index`);
    for (let j = 0; j < expected.length; ++j) check(actual.source_pairs[j] && Object.keys(actual.source_pairs[j]).length === 2 && actual.source_pairs[j].left_point === expected[j].left_point && actual.source_pairs[j].right_point === expected[j].right_point, `missing/reordered/forged support source pair ${i}/${j}`);
  }
  check(Array.isArray(hull.facets) && hull.facets.length === analysis.facets.length, 'maximal hull facet cardinality');
  check(Array.isArray(hull.triangle_facets) && hull.triangle_facets.length === geometry.triangles.length, 'triangle-to-facet cardinality');
  const triangleOwned = Array(geometry.triangles.length).fill(false), expectedFacetSeen = new Set();
  for (let id = 0; id < hull.facets.length; ++id) {
    const facet = hull.facets[id]; check(facet && Array.isArray(facet.vertices) && Array.isArray(facet.source_points), `facet ${id} perimeter/source array`);
    exactFields(facet, ['vertices', 'source_points', 'triangles'], 'complete hull facet');
    facet.vertices.forEach((v) => integer(v, 0, geometry.points.length - 1, 'facet perimeter vertex'));
    check(new Set(facet.vertices).size === facet.vertices.length, 'facet perimeter repeats an index');
    const polygon = facet.vertices.map((v) => geometry.points[v]); const expectedId = analysis.facets.findIndex((f) => cyclicEqual(polygon, f.polygon));
    check(expectedId >= 0 && !expectedFacetSeen.has(expectedId), 'facet perimeter is not a unique complete outward expected facet'); expectedFacetSeen.add(expectedId);
    check(facet.source_points.length === facet.vertices.length && facet.source_points.every((v, i) => v === hull.vertex_sources[facet.vertices[i]]), 'facet source points do not align with perimeter vertex sources');
    const range = facet.triangles; check(Array.isArray(range) && range.length === 2, 'facet triangle range framing');
    integer(range[0], 0, geometry.triangles.length - 1, 'facet range start'); integer(range[1], range[0] + 1, geometry.triangles.length, 'facet range end');
    for (let t = range[0]; t < range[1]; ++t) { check(!triangleOwned[t] && hull.triangle_facets[t] === id && geometry.triangleFacet[t] === expectedId, 'facet range ownership/triangle facet metadata mismatch'); triangleOwned[t] = true; }
  }
  check(triangleOwned.every(Boolean), 'facet triangle ranges leave an unowned triangle');
  return { ...geometry, rich_report: 'complete-source-pair-counts-dispositions-facets-provenance-pass', counts: analysis.counts, input_sha256: analysis.pair.input_sha256 };
}

const NATIVE_MESH_FIELDS = ['num_prop', 'vertex_count', 'triangle_count', 'run_count', 'vert_properties_bits', 'tri_verts', 'merge_from_vert', 'merge_to_vert', 'run_index', 'run_original_id', 'run_transform_bits', 'run_flags', 'face_id', 'halfedge_tangent_bits', 'tolerance_bits'];
function exactFields(object, fields, label) {
  check(object && typeof object === 'object' && !Array.isArray(object), `${label} must be an object`);
  check(same(Object.keys(object).sort(), [...fields].sort()), `${label} fields are missing/unknown`);
}
function equalJson(a, b) { return JSON.stringify(a) === JSON.stringify(b); }

export function auditNativeFullMeshLayout(full, representation) {
  exactFields(full, NATIVE_MESH_FIELDS, 'full native MeshGL export');
  integer(full.num_prop, 3, 3, 'point-Hull native property stride (no input extra channels)');
  integer(full.vertex_count, 4, MAX_MESH_VERTICES, 'native vertex count');
  integer(full.triangle_count, 4, MAX_MESH_TRIANGLES, 'native triangle count');
  integer(full.run_count, 1, MAX_MESH_TRIANGLES, 'native run count');
  for (const field of NATIVE_MESH_FIELDS.filter((name) => name.endsWith('_bits') && name !== 'tolerance_bits')) {
    check(Array.isArray(full[field]), `${field} must be an array`);
    check(full[field].length <= 12 * MAX_MESH_TRIANGLES + 12 * MAX_MESH_VERTICES, `${field} exceeds the output resource bound`);
    full[field].forEach(representation === 'f32-u32' ? decodeF32Bits : decodeF64Hex);
  }
  check(full.vert_properties_bits.length === 3 * full.vertex_count, 'native interleaved property cardinality');
  const vertices_bits = Array.from({ length: full.vertex_count }, (_, i) => full.vert_properties_bits.slice(3 * i, 3 * i + 3));
  check(Array.isArray(full.tri_verts) && full.tri_verts.length === 3 * full.triangle_count, 'native flat triangle cardinality');
  full.tri_verts.forEach((v) => integer(v, 0, full.vertex_count - 1, 'native triangle vertex'));
  const triangles = Array.from({ length: full.triangle_count }, (_, i) => full.tri_verts.slice(3 * i, 3 * i + 3));
  check(Array.isArray(full.merge_from_vert) && Array.isArray(full.merge_to_vert) && full.merge_from_vert.length === full.merge_to_vert.length, 'native merge-vector cardinality');
  for (const field of ['merge_from_vert', 'merge_to_vert']) full[field].forEach((v) => integer(v, 0, full.vertex_count - 1, field));
  // Native merge metadata is retained. This first probe admits the raw indexed
  // geometry only; a non-empty quotient is a capability blocker, NOT repaired.
  check(full.merge_from_vert.length === 0, 'native merge quotient is outside the frozen raw-index mesh admission (preserve and investigate, do not weld)');
  check(Array.isArray(full.run_index) && full.run_index.length === full.run_count + 1 && Array.isArray(full.run_original_id) && full.run_original_id.length === full.run_count, 'native run metadata cardinality');
  full.run_index.forEach((v, i) => { integer(v, 0, full.tri_verts.length, 'run index'); check(v % 3 === 0 && (i === 0 || v >= full.run_index[i - 1]), 'run indices must be nondecreasing triangle boundaries'); });
  check(full.run_index[0] === 0 && full.run_index.at(-1) === full.tri_verts.length, 'native runs do not cover the complete triangle array');
  full.run_original_id.forEach((v, i) => { integer(v, 0, 0xffff_ffff, 'native OriginalID'); check(i === 0 || v >= full.run_original_id[i - 1], 'native runs are not sorted by OriginalID'); });
  check(full.run_transform_bits.length === 0 || full.run_transform_bits.length === 12 * full.run_count, 'native run transform cardinality');
  check(Array.isArray(full.run_flags) && (full.run_flags.length === 0 || full.run_flags.length === full.run_count), 'native run flags cardinality');
  full.run_flags.forEach((v) => integer(v, 0, 255, 'native run flag'));
  check(Array.isArray(full.face_id) && full.face_id.length === full.triangle_count, 'native returned face-ID cardinality');
  full.face_id.forEach((v) => integer(v, 0, 0xffff_ffff, 'native face ID'));
  check(full.halfedge_tangent_bits.length === 0 || full.halfedge_tangent_bits.length === 12 * full.triangle_count, 'native halfedge tangent cardinality');
  const tolerance = representation === 'f32-u32' ? decodeF32Bits(full.tolerance_bits) : decodeF64Hex(full.tolerance_bits);
  check(tolerance >= 0n, 'native tolerance is negative');
  return { vertices_bits, triangles };
}

function auditNativeDualExport(analysis, object) {
  exactFields(object, ['mesh_f32', 'mesh_f64'], 'native dual export');
  const mesh32 = auditNativeFullMeshLayout(object.mesh_f32, 'f32-u32');
  const mesh64 = auditNativeFullMeshLayout(object.mesh_f64, 'f64-hex');
  for (const name of ['num_prop', 'vertex_count', 'triangle_count', 'run_count', 'tri_verts', 'merge_from_vert', 'merge_to_vert', 'run_index', 'run_original_id', 'run_flags', 'face_id']) check(equalJson(object.mesh_f32[name], object.mesh_f64[name]), `native f32/f64 ${name} changed between exports`);
  const result32 = auditPrismMesh(analysis, mesh32); const result64 = auditPrismMesh(analysis, mesh64, { representation: 'f64-hex' });
  for (const [full, result] of [[object.mesh_f32, result32], [object.mesh_f64, result64]]) {
    const partitions = new Map();
    for (let run = 0; run < full.run_count; ++run) for (let t = full.run_index[run] / 3; t < full.run_index[run + 1] / 3; ++t) {
      const partition = `${run}:${full.face_id[t]}`, facet = result.triangleFacet[t];
      check(!partitions.has(partition) || partitions.get(partition) === facet, 'native run/face-ID partition spans different exact supporting planes');
      partitions.set(partition, facet);
    }
  }
  return { mesh32, result32, result64 };
}

export function inputPrismBoundary(analysis, operand) {
  check(operand === 'left' || operand === 'right', 'input prism operand');
  const prism = operand === 'left' ? analysis.leftPrism : analysis.rightPrism;
  return prismBoundary(prism.polygon, prism.zMin, prism.zMax);
}

export function auditNativeMinkowskiRecord(analysis, record, { expectedSourceState, expectedNativeRevision } = {}) {
  check(sourceStateShape(expectedSourceState), 'expected full source state must be bound explicitly (exact commit plus declared state suffix)');
  check(typeof expectedNativeRevision === 'string' && /^[0-9a-f]{40}$/.test(expectedNativeRevision), 'expected native revision must be bound explicitly');
  check(record && record.schema === 'minkowski-capability-output-1' && record.library === 'manifold', 'native envelope schema/library');
  exactFields(record, ['schema', 'library', 'library_revision', 'source_state', 'build_configuration', 'build_flags', 'operation', 'timed', 'result_cache_hits', 'repeat', 'status', 'message', 'input', 'native_status', 'native_inputs', 'mesh', 'mesh_f32', 'mesh_f64'], 'complete native capability envelope');
  check(typeof record.build_configuration === 'string' && record.build_configuration.length > 0 && typeof record.build_flags === 'string', 'native build metadata shape');
  check(record.source_state === expectedSourceState && record.library_revision === expectedNativeRevision, 'native envelope source/pin identity');
  check(record.operation === 'sum' && record.timed === false && record.result_cache_hits === 0, 'native capability is not an untimed cache-free SUM');
  integer(record.repeat, 0, 2, 'native repeat index');
  check(record.status === 'ok' && record.message === '', 'native admitted operation status is not ok');
  exactFields(record.native_status, ['left', 'right', 'result'], 'native statuses');
  check(Object.values(record.native_status).every((status) => status === 0), 'native input/result status contains an error');
  exactFields(record.input, ['left_bits', 'right_bits'], 'native recorded input');
  check(equalJson(record.input.left_bits, analysis.pair.left_bits) && equalJson(record.input.right_bits, analysis.pair.right_bits), 'native record actual input bits differ from the tagged fixture');
  exactFields(record.native_inputs, ['left', 'right'], 'native input hull exports');
  const leftExpected = inputPrismBoundary(analysis, 'left');
  const rightExpected = inputPrismBoundary(analysis, 'right');
  const left = auditNativeDualExport(leftExpected, record.native_inputs.left), right = auditNativeDualExport(rightExpected, record.native_inputs.right);
  const output = auditNativeDualExport(analysis, { mesh_f32: record.mesh_f32, mesh_f64: record.mesh_f64 });
  exactFields(record.mesh, ['vertices_bits', 'triangles'], 'native common mesh alias');
  check(equalJson(record.mesh, output.mesh32), 'native common mesh is not an exact alias of the full owned f32 export');
  return { output_f32: output.result32, output_f64: output.result64, input_left_f32: left.result32, input_left_f64: left.result64, input_right_f32: right.result32, input_right_f64: right.result64, native_full_metadata_preserved: true, native_original_ids: [...record.mesh_f32.run_original_id], provenance_equivalence: 'not-claimed; native OriginalIDs are not original-point-pair provenance' };
}

export function publicMeshAudit(result) {
  const { points, triangles, triangleFacet, ...report } = result;
  return report;
}

export function publicNativeAudit(result) {
  const report = { ...result };
  for (const name of ['output_f32', 'output_f64', 'input_left_f32', 'input_left_f64', 'input_right_f32', 'input_right_f64']) report[name] = publicMeshAudit(result[name]);
  return report;
}

// Test/probe fixture helper ONLY. Never substitutes for a library operation or
// supplies its mesh to a timed/native lane. The oracle independently checks it.
export function analyticPrismTestMesh(analysis) {
  const points = analysis.expectedVertices; const index = new Map(points.map((p, i) => [key(p), i]));
  const triangles = [], facets = [], triangleFacets = [];
  for (let f = 0; f < analysis.facets.length; ++f) {
    const perimeter = analysis.facets[f].polygon.map((p) => index.get(key(p))); const start = triangles.length;
    for (let i = 1; i + 1 < perimeter.length; ++i) { triangles.push([perimeter[0], perimeter[i], perimeter[i + 1]]); triangleFacets.push(f); }
    facets.push({ vertices: perimeter, source_points: [], triangles: [start, triangles.length] });
  }
  return { vertices_bits: points.map((p) => p.map(exactF32Bits)), triangles, facets, triangle_facets: triangleFacets };
}

export function analyticPhotonTestRecord(analysis) {
  const mesh = analyticPrismTestMesh(analysis); const lookup = new Map(analysis.sortedCandidates.map((p, i) => [key(p), i]));
  const vertex_sources = analysis.expectedVertices.map((p) => lookup.get(key(p)));
  const vertexIndex = new Map(analysis.expectedVertices.map((p, i) => [key(p), i]));
  const input_disposition = analysis.sortedCandidates.map((p) => vertexIndex.has(key(p)) ? { kind: 'hull-vertex', vertex: vertexIndex.get(key(p)) } : { kind: 'not-hull-vertex' });
  for (const f of mesh.facets) f.source_points = f.vertices.map((v) => vertex_sources[v]);
  return { operation: 'sum', ...analysis.counts, mesh: { vertices_bits: mesh.vertices_bits, triangles: mesh.triangles }, attributes: { normals: null, tangents: null, tex_coords_0: null, colors_0: null }, materials: null, candidate_hull: { dimension: 'Volume', geometry_kind: 'solid', vertices_bits: mesh.vertices_bits, facets: mesh.facets, triangle_facets: mesh.triangle_facets, planar_normal_bits: null, vertex_sources, input_disposition }, vertex_provenance: analysis.expectedVertices.map((p, i) => ({ output_vertex: i, source_pairs: analysis.provenance.get(key(p)).map((pair) => ({ ...pair })) })) };
}

export function publicPrismAnalysis(analysis) {
  return { schema: 'photonmesh-minkowski-independent-prism-proof-1', evidence_status: 'development-not-certified', operation: 'sum', input_sha256: analysis.pair.input_sha256, input_bytes: analysis.pair.input_bytes, ...analysis.counts, left_count: analysis.pair.left.length, right_count: analysis.pair.right.length, right_origin_contained: analysis.rightPrism.originContained, right_origin_interior: analysis.rightPrism.originInterior, all_original_pair_sums_exactly_f32: true, expected_extreme_vertices: analysis.expectedVertices.length, expected_support_facets: analysis.facets.length, exact_volume6_units: analysis.volume6.toString(), coordinate_unit_exponent: UNIT_EXPONENT, expected_vertices_f32_bits: analysis.expectedVertices.map((p) => p.map(exactF32Bits)), provenance_equivalence: 'not-claimed-cross-library; PhotonMesh rich output audited separately', publication_eligible: false, matrix_eligible: false };
}

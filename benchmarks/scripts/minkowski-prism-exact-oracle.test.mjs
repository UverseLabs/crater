// Independent oracle regressions; analytic fixtures are not native outputs.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import {
  generatePrismFixtures, encodePairInput, decodePairInput, analyzePrismPair,
  exactF32Bits, decodeF32Bits, decodeF64Hex, auditPrismMesh,
  auditPhotonMinkowskiRecord, analyticPhotonTestRecord, analyticPrismTestMesh,
  auditFacetCellsForTests, auditIndexedSurfaceTopology,
  auditNativeFullMeshLayout, auditNativeMinkowskiRecord, inputPrismBoundary,
  publicPrismAnalysis,
} from './minkowski-prism-exact-oracle.mjs';

const clone = (value) => JSON.parse(JSON.stringify(value));
const fixtures = generatePrismFixtures();
const base = () => analyzePrismPair(fixtures[0].bytes);
const rejected = (fn, pattern = /Minkowski exact oracle:/) => assert.throws(fn, pattern);
const SOURCE = '00d92d6a5c0cc427b5496709534e7de4812d7983';
const NATIVE = '0d9abcd72a95a7b3c0ee937e16b644ef4028d40f';

function f64HexFromF32(bits) {
  const single = Buffer.alloc(4); single.writeUInt32LE(bits);
  const double = Buffer.alloc(8); double.writeDoubleBE(single.readFloatLE());
  return double.toString('hex');
}
function mockFullMesh(mesh, precision, id) {
  const float = precision === 32 ? (v) => v : f64HexFromF32;
  return {
    num_prop: 3, vertex_count: mesh.vertices_bits.length, triangle_count: mesh.triangles.length, run_count: 1,
    vert_properties_bits: mesh.vertices_bits.flat().map(float), tri_verts: mesh.triangles.flat(),
    merge_from_vert: [], merge_to_vert: [], run_index: [0, 3 * mesh.triangles.length], run_original_id: [id],
    run_transform_bits: [], run_flags: [0], face_id: mesh.triangle_facets ? [...mesh.triangle_facets] : mesh.triangles.map((_, i) => i),
    halfedge_tangent_bits: [], tolerance_bits: float(0),
  };
}
function mockNativeRecord(analysis) {
  const output = analyticPrismTestMesh(analysis), left = analyticPrismTestMesh(inputPrismBoundary(analysis, 'left')), right = analyticPrismTestMesh(inputPrismBoundary(analysis, 'right'));
  return {
    schema: 'minkowski-capability-output-1', library: 'manifold', library_revision: NATIVE, source_state: SOURCE,
    build_configuration: 'Release', build_flags: 'test-only-analytic-fixture-not-a-native-output',
    operation: 'sum', timed: false, result_cache_hits: 0, repeat: 0, status: 'ok', message: '',
    input: { left_bits: analysis.pair.left_bits, right_bits: analysis.pair.right_bits }, native_status: { left: 0, right: 0, result: 0 },
    native_inputs: { left: { mesh_f32: mockFullMesh(left, 32, 1), mesh_f64: mockFullMesh(left, 64, 1) }, right: { mesh_f32: mockFullMesh(right, 32, 2), mesh_f64: mockFullMesh(right, 64, 2) } },
    mesh: { vertices_bits: output.vertices_bits, triangles: output.triangles },
    mesh_f32: mockFullMesh(output, 32, 3), mesh_f64: mockFullMesh(output, 64, 3),
  };
}
const nativeOptions = { expectedSourceState: SOURCE, expectedNativeRevision: NATIVE };

for (let fixtureIndex = 0; fixtureIndex < 4; ++fixtureIndex) {
  test(`actual tagged bytes prove exact prism and complete mesh: ${fixtures[fixtureIndex].id}`, () => {
    const fixture = fixtures[fixtureIndex], analysis = analyzePrismPair(fixture.bytes);
    assert.equal(analysis.pair.left.length, fixtureIndex < 2 ? 16 : 32);
    assert.equal(analysis.pair.right.length, fixtureIndex < 2 ? 24 : 48);
    assert.equal(analysis.rightPrism.originInterior, true);
    const publicProof = publicPrismAnalysis(analysis);
    assert.equal(publicProof.publication_eligible, false);
    assert.equal(publicProof.matrix_eligible, false);
    assert.equal(publicProof.all_original_pair_sums_exactly_f32, true);
    assert.equal(auditPhotonMinkowskiRecord(analysis, analyticPhotonTestRecord(analysis)).status, 'exact-prismatic-solid-pass');
    assert.equal(auditNativeMinkowskiRecord(analysis, mockNativeRecord(analysis), nativeOptions).output_f64.status, 'exact-prismatic-solid-pass');
    assert.deepEqual(encodePairInput(analysis.pair.left_bits, analysis.pair.right_bits), fixture.bytes);
  });
}

test('input lens area/volume has an independent analytic integer formula', () => {
  const one64 = 1n << 1068n;
  for (const fixture of fixtures.slice(0, 4)) {
    const analysis = analyzePrismPair(fixture.bytes);
    for (const [prism, m] of [[analysis.leftPrism, fixture.descriptor.left_m], [analysis.rightPrism, fixture.descriptor.right_m]]) {
      const coordinates = prism.polygon.map(([x, y]) => [x / one64, y / one64]);
      const area2 = coordinates.reduce((sum, [x, y], i) => { const [nx, ny] = coordinates[(i + 1) % coordinates.length]; return sum + x * ny - y * nx; }, 0n);
      assert.equal(area2, 32n * (8n * BigInt(m) ** 3n - 2n * BigInt(m)) / 3n);
      assert.equal(prism.polygon.length, 4 * m);
      assert.equal(prism.zMax - prism.zMin, BigInt(8 * m) * one64);
    }
  }
});

test('right-translated control is retained but not admitted as equivalent native SUM', () => {
  const bytes = fixtures[4].bytes;
  rejected(() => analyzePrismPair(bytes), /does not contain the origin/);
  const unrestricted = analyzePrismPair(bytes, { requireRightOrigin: false });
  assert.equal(unrestricted.rightPrism.originContained, false);
  // The mathematical sum still has an independently verifiable mesh. This does
  // not claim that the native A-union-(A+B) implementation returns that mesh.
  assert.equal(auditPrismMesh(unrestricted, analyticPrismTestMesh(unrestricted)).status, 'exact-prismatic-solid-pass');
});

test('signed zero is canonical only for geometry, actual recorded bits stay intact', () => {
  const original = decodePairInput(fixtures[0].bytes), right = clone(original.right_bits);
  const point = right.find((p) => p.includes(0)); assert.ok(point);
  const axis = point.indexOf(0); point[axis] = 0x8000_0000;
  const analysis = analyzePrismPair(encodePairInput(original.left_bits, right));
  assert.equal(analysis.pair.right_bits.some((p) => p.includes(0x8000_0000)), true);
  assert.equal(auditPhotonMinkowskiRecord(analysis, analyticPhotonTestRecord(analysis)).status, 'exact-prismatic-solid-pass');
  const record = mockNativeRecord(analysis); record.input.right_bits = clone(record.input.right_bits);
  record.input.right_bits.find((p) => p.includes(0x8000_0000))[axis] = 0;
  rejected(() => auditNativeMinkowskiRecord(analysis, record, nativeOptions), /actual input bits differ/);
});

test('duplicates, interior points and permutations retain the same full solid and complete original pair provenance', () => {
  const decoded = decodePairInput(fixtures[0].bytes);
  const interiorLeft = [24, -40, 28].map((v) => exactF32Bits(BigInt(v) << 1068n));
  const left = [interiorLeft, ...clone(decoded.left_bits).reverse(), clone(decoded.left_bits[0]), clone(decoded.left_bits[0])];
  const right = [...clone(decoded.right_bits), [0, 0, 0], clone(decoded.right_bits[0])];
  const analysis = analyzePrismPair(encodePairInput(left, right)), result = analyticPhotonTestRecord(analysis);
  assert.equal(auditPhotonMinkowskiRecord(analysis, result).status, 'exact-prismatic-solid-pass');
  assert.equal(analysis.counts.source_pair_count, left.length * right.length);
  assert.ok(analysis.counts.candidate_pair_count < analysis.counts.source_pair_count);
  assert.deepEqual(publicPrismAnalysis(analysis).expected_vertices_f32_bits, publicPrismAnalysis(base()).expected_vertices_f32_bits);
  const multi = result.vertex_provenance.find((p) => p.source_pairs.length > 1); assert.ok(multi);
  const omitted = clone(result); omitted.vertex_provenance[multi.output_vertex].source_pairs.pop();
  rejected(() => auditPhotonMinkowskiRecord(analysis, omitted), /provenance.*cardinality/);
  const reordered = clone(result); reordered.vertex_provenance[multi.output_vertex].source_pairs.reverse();
  rejected(() => auditPhotonMinkowskiRecord(analysis, reordered), /reordered.*source pair/);
});

test('all original pair sums must fit f32 exactly, including non-extreme interior points', () => {
  const decoded = decodePairInput(fixtures[0].bytes), right = [...decoded.right_bits, [1, 0, 0]];
  rejected(() => analyzePrismPair(encodePairInput(decoded.left_bits, right)), /rounded f32 arithmetic|sub-f32 precision/);
});

test('tiny exact f32 drift cannot pass an epsilon/hash-extrema gate', () => {
  const analysis = base(), mesh = analyticPrismTestMesh(analysis);
  mesh.vertices_bits[0][0] += 1;
  rejected(() => auditPrismMesh(analysis, mesh), /missing exact extreme vertex|outside exact expected/);
});

test('MeshGL64 sub-f32 drift is independently rejected, not hidden by f32 cast', () => {
  const analysis = base(), record = mockNativeRecord(analysis);
  const first = record.mesh_f64.vert_properties_bits[0];
  record.mesh_f64.vert_properties_bits[0] = (BigInt(`0x${first}`) + 1n).toString(16).padStart(16, '0');
  rejected(() => auditNativeMinkowskiRecord(analysis, record, nativeOptions), /missing exact extreme vertex|outside exact expected/);
});

test('missing face, duplicate face, zero area, flipped face and invalid index all fail', () => {
  const analysis = base(), baseline = analyticPrismTestMesh(analysis);
  for (const mutate of [
    (m) => m.triangles.pop(), (m) => m.triangles.push([...m.triangles[0]]),
    (m) => { m.triangles[0][2] = m.triangles[0][1]; },
    (m) => { [m.triangles[0][1], m.triangles[0][2]] = [m.triangles[0][2], m.triangles[0][1]]; },
    (m) => { m.triangles[0][0] = m.vertices_bits.length; },
  ]) { const mesh = clone(baseline); mutate(mesh); rejected(() => auditPrismMesh(analysis, mesh)); }
});

test('balanced-area overlap plus gap is rejected by exact triangle SAT', () => {
  const analysis = base(), all = analyticPrismTestMesh(analysis), p = all.facets[2].vertices;
  const mesh = { vertices_bits: all.vertices_bits, triangles: [[p[0], p[1], p[2]], [p[0], p[1], p[3]]] };
  rejected(() => auditFacetCellsForTests(analysis, 2, mesh), /positive-area overlapping/);
});

test('facet T-junction and partial collinear overlap are rejected even with exact total area', () => {
  const analysis = base(), all = analyticPrismTestMesh(analysis), p = all.facets[2].vertices;
  const middle = analysis.expectedVertices[p[0]].map((v, axis) => (v + analysis.expectedVertices[p[2]][axis]) / 2n).map(exactF32Bits);
  const mid = all.vertices_bits.length;
  const mesh = { vertices_bits: [...all.vertices_bits, middle], triangles: [[p[0], p[1], p[2]], [p[0], mid, p[3]], [mid, p[2], p[3]]] };
  rejected(() => auditFacetCellsForTests(analysis, 2, mesh), /partial overlap\/T-junction|crossing\/unindexed/);
});

test('legal extra coplanar interior vertex is accepted only after full exact coverage', () => {
  const analysis = base(), mesh = analyticPrismTestMesh(analysis), perimeter = mesh.facets[2].vertices;
  const center = analysis.expectedVertices[perimeter[0]].map((v, axis) => (v + analysis.expectedVertices[perimeter[2]][axis]) / 2n).map(exactF32Bits);
  const c = mesh.vertices_bits.length; mesh.vertices_bits.push(center);
  const [start, end] = mesh.facets[2].triangles;
  mesh.triangles.splice(start, end - start, ...perimeter.map((v, i) => [v, perimeter[(i + 1) % perimeter.length], c]));
  assert.equal(auditPrismMesh(analysis, mesh).status, 'exact-prismatic-solid-pass');
  rejected(() => auditPrismMesh(analysis, mesh, { requireExtremeVerticesOnly: true }), /non-extreme support vertex/);
});

test('shared support-edge subdivision passes, but unwelded or one-sided subdivision fails', () => {
  const analysis = base(), original = analyticPrismTestMesh(analysis);
  const [a, b] = original.triangles[0], middle = original.vertices_bits.length;
  assert.equal(original.facets.filter((facet) => facet.vertices.includes(a) && facet.vertices.includes(b)).length, 2);
  const midpoint = original.vertices_bits[a].map((bits, axis) =>
    exactF32Bits((decodeF32Bits(bits) + decodeF32Bits(original.vertices_bits[b][axis])) / 2n));
  let incident = 0;
  const split = (triangle) => {
    for (let i = 0; i < 3; ++i) {
      const u = triangle[i], v = triangle[(i + 1) % 3], w = triangle[(i + 2) % 3];
      if ((u === a && v === b) || (u === b && v === a)) {
        ++incident;
        return [[u, middle, w], [middle, v, w]];
      }
    }
    return [triangle];
  };
  const mesh = { vertices_bits: [...original.vertices_bits, midpoint], triangles: original.triangles.flatMap(split) };
  assert.equal(incident, 2);
  assert.equal(auditPrismMesh(analysis, mesh).status, 'exact-prismatic-solid-pass');
  rejected(() => auditPrismMesh(analysis, mesh, { requireExtremeVerticesOnly: true }), /non-extreme support vertex/);
  const unwelded = clone(mesh), duplicate = unwelded.vertices_bits.length;
  unwelded.vertices_bits.push([...midpoint]);
  // Rebind both triangles on one side without changing their geometry.
  unwelded.triangles[0] = unwelded.triangles[0].map((v) => v === middle ? duplicate : v);
  unwelded.triangles[1] = unwelded.triangles[1].map((v) => v === middle ? duplicate : v);
  rejected(() => auditPrismMesh(analysis, unwelded), /duplicate geometric mesh vertices/);
  const oneSided = { vertices_bits: mesh.vertices_bits, triangles: [...mesh.triangles.slice(0, 2), ...original.triangles.slice(1)] };
  rejected(() => auditPrismMesh(analysis, oneSided), /mesh edge is open/);
});

test('exact prism audit is scale, reflection and left-translation equivariant through subnormal f32', () => {
  const original = base(), originalMesh = analyticPrismTestMesh(original);
  for (const exponent of [-140, 0, 120]) {
    const scale = (value) => {
      if (exponent >= 0) return value << BigInt(exponent);
      const divisor = 1n << BigInt(-exponent);
      assert.equal(value % divisor, 0n, 'test transform must not round dyadic coordinates');
      return value / divisor;
    };
    const offset = [1n, -2n, 3n].map((v) => scale(v << 1068n));
    const transform = (bits, translated) => bits.map((value, axis) =>
      exactF32Bits(scale(decodeF32Bits(value)) * (axis === 0 ? -1n : 1n) + (translated ? offset[axis] : 0n)));
    const analysis = analyzePrismPair(encodePairInput(
      original.pair.left_bits.map((p) => transform(p, true)),
      original.pair.right_bits.map((p) => transform(p, false)),
    ));
    // Transform an independently retained mesh, not a fresh analytic mesh
    // generated from the transformed analysis. Reflection reverses winding.
    const mesh = { vertices_bits: originalMesh.vertices_bits.map((p) => transform(p, true)),
      triangles: originalMesh.triangles.map(([a, b, c]) => [a, c, b]) };
    if (exponent === -140) assert.ok(mesh.vertices_bits.flat().some((bits) =>
      (bits & 0x7f80_0000) === 0 && (bits & 0x007f_ffff) !== 0));
    assert.deepEqual(analysis.counts, original.counts);
    const expectedVolume = exponent < 0 ? original.volume6 >> BigInt(-3 * exponent) : original.volume6 << BigInt(3 * exponent);
    assert.equal(analysis.volume6, expectedVolume);
    assert.equal(auditPrismMesh(analysis, mesh).status, 'exact-prismatic-solid-pass');
    const doubleMesh = { ...mesh, vertices_bits: mesh.vertices_bits.map((p) => p.map(f64HexFromF32)) };
    assert.equal(auditPrismMesh(analysis, doubleMesh, { representation: 'f64-hex' }).status, 'exact-prismatic-solid-pass');
    const drift = clone(mesh); drift.vertices_bits[0][0] += 1;
    rejected(() => auditPrismMesh(analysis, drift));
  }
});

const tetraTriangles = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
test('directed edge incidence catches winding conflict at count exactly two', () => {
  assert.equal(auditIndexedSurfaceTopology(4, tetraTriangles).euler, 2);
  const flipped = clone(tetraTriangles); flipped[0].reverse();
  rejected(() => auditIndexedSurfaceTopology(4, flipped), /directed winding conflict/);
});

test('edge-manifold bow-tie vertex is rejected through its disconnected link', () => {
  const second = tetraTriangles.map((t) => t.map((v) => v === 0 ? 0 : v + 3));
  rejected(() => auditIndexedSurfaceTopology(7, [...tetraTriangles, ...second]), /bow-tie\/disconnected vertex link/);
});

test('extra disconnected closed component is rejected', () => {
  const second = tetraTriangles.map((t) => t.map((v) => v + 4));
  rejected(() => auditIndexedSurfaceTopology(8, [...tetraTriangles, ...second]), /extra disconnected component/);
});

test('complete hull dispositions, source indices, facet perimeter/ranges and triangle mapping cannot be forged', () => {
  const analysis = base(), baseline = analyticPhotonTestRecord(analysis);
  for (const mutate of [
    (r) => { r.candidate_hull.vertex_sources[0] += 1; },
    (r) => { r.candidate_hull.input_disposition.pop(); },
    (r) => { r.candidate_hull.input_disposition[r.candidate_hull.vertex_sources[0]] = { kind: 'not-hull-vertex' }; },
    (r) => { r.candidate_hull.facets[0].vertices.reverse(); },
    (r) => { r.candidate_hull.facets[0].source_points[0] += 1; },
    (r) => { r.candidate_hull.facets[0].triangles[1] -= 1; },
    (r) => { r.candidate_hull.triangle_facets[0] = 1; },
    (r) => { r.candidate_hull.planar_normal_bits = ['0000000000000000', '0000000000000000', '3ff0000000000000']; },
    (r) => { r.attributes.normals = []; },
    (r) => { r.materials = []; },
    (r) => { r.candidate_hull.unobserved_report = []; },
    (r) => { r.candidate_hull.facets[0].unobserved_report = []; },
    (r) => { r.vertex_provenance[0].unobserved_report = []; },
  ]) { const record = clone(baseline); mutate(record); rejected(() => auditPhotonMinkowskiRecord(analysis, record)); }
});

test('wrong operation and all three count fields are rejected without geometry changes', () => {
  const analysis = base(), baseline = analyticPhotonTestRecord(analysis);
  for (const field of ['source_pair_count', 'candidate_pair_count', 'unique_candidate_count']) {
    const r = clone(baseline); r[field] += 1; rejected(() => auditPhotonMinkowskiRecord(analysis, r), /forged\/missing/);
  }
  const wrong = clone(baseline); wrong.operation = 'difference'; rejected(() => auditPhotonMinkowskiRecord(analysis, wrong), /not SUM/);
});

test('rehashed trace/report fraud does not replace independent semantic validation', () => {
  const analysis = base(), edited = analyticPhotonTestRecord(analysis); edited.candidate_pair_count -= 1;
  const raw = Buffer.from(JSON.stringify(edited));
  const honestNewHash = createHash('sha256').update(raw).digest('hex'); assert.equal(honestNewHash.length, 64);
  const reparsed = JSON.parse(raw); rejected(() => auditPhotonMinkowskiRecord(analysis, reparsed), /forged\/missing candidate_pair_count/);
});

test('native full metadata fields, layouts, aliases, pin and cache claims are audited', () => {
  const analysis = base(), baseline = mockNativeRecord(analysis);
  for (const mutate of [
    (r) => { r.mesh_f32.run_index[1] -= 3; },
    (r) => { r.mesh_f32.face_id.pop(); },
    (r) => { r.mesh_f32.run_flags = [256]; },
    (r) => { r.mesh_f32.merge_from_vert = [0]; r.mesh_f32.merge_to_vert = [1]; },
    (r) => { r.mesh_f32.halfedge_tangent_bits = [0]; },
    (r) => { r.mesh_f32.vert_properties_bits[0] += 1; },
    (r) => { r.mesh.triangles[0].reverse(); },
    (r) => { r.mesh_f64.run_original_id[0] += 1; },
    (r) => { r.library_revision = '0'.repeat(40); },
    (r) => { r.result_cache_hits = 1; },
    (r) => { r.native_status.result = 1; },
  ]) { const record = clone(baseline); mutate(record); rejected(() => auditNativeMinkowskiRecord(analysis, record, nativeOptions)); }
});

test('native per-call globally allocated IDs are preserved, not mislabeled source pairs', () => {
  const analysis = base();
  const resultIds = [];
  for (let repeat = 0; repeat < 3; ++repeat) {
    const record = mockNativeRecord(analysis); record.repeat = repeat;
    record.mesh_f32.run_original_id[0] = record.mesh_f64.run_original_id[0] = 100 + repeat;
    const report = auditNativeMinkowskiRecord(analysis, record, nativeOptions);
    assert.deepEqual(report.native_original_ids, [100 + repeat]); resultIds.push(report.native_original_ids[0]);
  }
  assert.deepEqual(resultIds, [100, 101, 102]);
});

test('exact full source-state suffixes are admitted only when explicitly bound', () => {
  const analysis = base();
  const native = mockNativeRecord(analysis); native.source_state = `${SOURCE}-scratch-development`;
  assert.equal(auditNativeMinkowskiRecord(analysis, native, { ...nativeOptions, expectedSourceState: native.source_state }).output_f32.status, 'exact-prismatic-solid-pass');
  rejected(() => auditNativeMinkowskiRecord(analysis, native, nativeOptions), /source\/pin identity/);
  const photon = {
    ...analyticPhotonTestRecord(analysis), schema: 'minkowski-capability-output-1', library: 'photonmesh', library_revision: null,
    source_state: `${SOURCE}-dirty`, build_profile: 'correctness', build_flags: 'test-only-not-a-native-output',
    timed: false, result_cache_hits: 0, repeat: 0, status: 'ok', message: '',
    input: { left_bits: analysis.pair.left_bits, right_bits: analysis.pair.right_bits },
  };
  assert.equal(auditPhotonMinkowskiRecord(analysis, photon, { expectedSourceState: photon.source_state }).status, 'exact-prismatic-solid-pass');
  rejected(() => auditPhotonMinkowskiRecord(analysis, photon, { expectedSourceState: SOURCE }), /envelope identity/);
});

test('native layout rejects non-finite metadata float bits independently of positions', () => {
  const mesh = mockFullMesh(analyticPrismTestMesh(base()), 32, 7); mesh.tolerance_bits = 0x7f80_0000;
  rejected(() => auditNativeFullMeshLayout(mesh, 'f32-u32'), /non-finite/);
});

test('f32 exact representation proof covers zero, subnormal, normal, max finite and rounding refusal', () => {
  for (const bits of [0, 1, 0x007f_ffff, 0x0080_0000, 0x3f80_0000, 0x7f7f_ffff, 0x8000_0001, 0xbf80_0000]) assert.equal(exactF32Bits(decodeF32Bits(bits)), bits);
  assert.equal(exactF32Bits(decodeF32Bits(0x8000_0000)), 0);
  rejected(() => exactF32Bits(decodeF32Bits(0x3f80_0000) + decodeF32Bits(1)), /rounded f32 arithmetic/);
  rejected(() => decodeF32Bits(0x7fc0_0001), /non-finite/);
  rejected(() => decodeF64Hex('7ff0000000000000'), /non-finite/);
  assert.equal(decodeF64Hex('0000000000000001'), 1n);
});

test('strict binary framing rejects truncation, trailing bytes, wrong tags/version/op and non-finite coordinates', () => {
  const valid = fixtures[0].bytes;
  const mutations = [
    valid.subarray(0, valid.length - 1), Buffer.concat([valid, Buffer.from([0])]),
    (() => { const b = Buffer.from(valid); b.writeUInt32LE(2, 4); return b; })(),
    (() => { const b = Buffer.from(valid); b.writeUInt32LE(1, 8); return b; })(),
    (() => { const b = Buffer.from(valid); b.write('RPTS', 12); return b; })(),
    (() => { const b = Buffer.from(valid); b.writeUInt32LE(0x7f80_0000, 20); return b; })(),
  ];
  for (const bytes of mutations) rejected(() => decodePairInput(bytes));
  const empty = encodePairInput([], []); assert.equal(empty.length, 32); assert.equal(decodePairInput(empty).left.length, 0);
  rejected(() => analyzePrismPair(empty), /at least six stored points/);
});

test('binary tags compare exact bytes, never ASCII high-bit-masked strings', () => {
  const original = fixtures[0].bytes, leftCount = original.readUInt32LE(16);
  for (const tagOffset of [0, 12, 20 + 12 * leftCount, original.length - 4]) {
    const bytes = Buffer.from(original); bytes[tagOffset] |= 0x80;
    rejected(() => decodePairInput(bytes));
  }
});

test('clean source identities pass only with exact whole-string bindings; altered clean identity fails', () => {
  const analysis = base(), cleanState = `${SOURCE}-clean`;
  const native = mockNativeRecord(analysis); native.source_state = cleanState;
  assert.equal(auditNativeMinkowskiRecord(analysis, native, { ...nativeOptions, expectedSourceState: cleanState }).output_f32.status, 'exact-prismatic-solid-pass');
  native.source_state = `${'0'.repeat(40)}-clean`;
  rejected(() => auditNativeMinkowskiRecord(analysis, native, { ...nativeOptions, expectedSourceState: cleanState }), /source\/pin identity/);
  const photon = {
    ...analyticPhotonTestRecord(analysis), schema: 'minkowski-capability-output-1', library: 'photonmesh', library_revision: null,
    source_state: cleanState, build_profile: 'correctness', build_flags: 'test-only-not-a-native-output',
    timed: false, result_cache_hits: 0, repeat: 0, status: 'ok', message: '',
    input: { left_bits: analysis.pair.left_bits, right_bits: analysis.pair.right_bits },
  };
  assert.equal(auditPhotonMinkowskiRecord(analysis, photon, { expectedSourceState: cleanState }).status, 'exact-prismatic-solid-pass');
  photon.source_state = `${'0'.repeat(40)}-clean`;
  rejected(() => auditPhotonMinkowskiRecord(analysis, photon, { expectedSourceState: cleanState }), /envelope identity/);
});

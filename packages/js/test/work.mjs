import { Matrix4 } from 'three';
import { toMeshData } from '@uverse.dev/crater/three';
import { shapes } from './shapes.mjs';

/** The same work everywhere. Returns one checksum per step, so that a difference names its step. */
export async function work(crater) {
  const sums = {};
  const note = (name, value) => (sums[name] = checksum(value));
  const data = (name) => toMeshData(shapes[name]());
  const matrix = new Matrix4().makeRotationX(0.7).setPosition(0.31, 0.27, 0.13).toArray();
  for (const [a, b] of [['box', 'sphere'], ['knot', 'cone'], ['loose', 'cylinder'], ['torus', 'capsule']]) {
    for (const operation of ['union', 'subtract', 'intersect']) note(`${operation} ${a} ${b}`, await crater[operation](data(a), { mesh: data(b), matrix }));
  }
  const knot = data('knot');
  note('simplify', await crater.simplify(knot, { ratio: 0.2 }));
  note('repair', await crater.repair({ positions: knot.positions, indices: knot.indices.slice(300) }));
  note('split', await crater.split(knot, { point: [0, 0, 0], normal: [1, 1, 0] }));
  note('slice', await crater.slice(knot, { points: [[0, 0, 0], [0, 0, 0.1]], normal: [0, 0, 1] }));
  const rays = Float32Array.from({ length: 6000 }, (_, i) => [((i * 7) % 100) / 100 - 0.5, ((i * 13) % 100) / 100 - 0.5, 3, 0, 0, -1][i % 6]);
  note('raycast', await crater.raycast(knot, rays));
  note('closestPoints', await crater.closestPoints(knot, rays));
  note('contains', await crater.contains(knot, rays));
  note('inspect', await crater.inspect(knot));
  note('file', await crater.readMesh(await crater.writeMesh(knot, 'stl')));
  const [ball, box] = [data('sphere'), data('box')];
  const placed = { mesh: ball, matrix };
  const heights = Float64Array.from({ length: knot.positions.length / 3 }, (_, i) => knot.positions[i * 3 + 1]);
  const plane = await crater.shape('plane', { width: 2, depth: 3, segments: 8 });
  const scan = await crater.sampleSurface(ball, 1500, 4);
  const field = await crater.distanceField(ball, { size: [16, 16, 16] });
  const twisted = await crater.offset(knot, -0.3);
  const steps = {
    remesh: () => crater.remesh(ball, { edgeLength: 0.1 }), smooth: () => crater.smooth(knot), subdivide: () => crater.subdivide(knot), offset: () => twisted,
    thicken: () => crater.thicken(plane, 0.1), weld: () => crater.weld(knot, 0.01), orient: () => crater.orient(knot), merge: () => crater.merge([box, placed]),
    extract: () => crater.extract(knot, [5, 6, 7]), deform: () => crater.deform(ball, [0, 200], [0, 1, 0, 0, -1, 0]), outerShell: () => crater.outerShell(ball),
    separate: () => crater.separate(knot), volumes: () => crater.volumes(ball), isobands: () => crater.isobands(knot, heights, [-0.2, 0, 0.2]), components: () => crater.components(knot),
    segment: () => crater.segment(box), curvature: () => crater.curvature(knot), geodesicDistances: () => crater.geodesicDistances(knot, [0]),
    'geodesicDistances, exact': () => crater.geodesicDistances(ball, [0], { exact: true }), geodesicPath: () => crater.geodesicPath(ball, 0, 300), collisions: () => crater.collisions(box, placed),
    selfCollisions: () => crater.selfCollisions(twisted), intersectionLines: () => crater.intersectionLines(box, placed), selfIntersectionLines: () => crater.selfIntersectionLines(ball),
    distance: () => crater.distance(box, placed), compare: () => crater.compare(box, placed), align: () => crater.align(knot, knot, { start: matrix, iterations: 5 }).catch((error) => error.code),
    sharpEdges: () => crater.sharpEdges(box), openEdges: () => crater.openEdges(plane), isolines: () => crater.isolines(knot, heights, [0, 0.1]), vertexNormals: () => crater.vertexNormals(knot),
    faceNormals: () => crater.faceNormals(knot), sampleSurface: () => scan, signedDistances: () => crater.signedDistances(knot, rays), distanceField: () => field,
    vertexNeighbors: () => crater.vertexNeighbors(ball, { rings: 2 }), raycastAll: () => crater.raycastAll(knot, rays), convexHull: () => crater.convexHull(knot),
    convexHull2d: () => crater.convexHull2d(rays), minkowskiSum: () => crater.minkowskiSum(box, ball), minkowskiDifference: () => crater.minkowskiDifference(box, ball),
    levelSet: () => crater.levelSet(field), reconstruct: () => crater.reconstruct(scan.points, scan.normals, 16), orientedBox: () => crater.orientedBox(knot, { tight: true }),
    triangulate: () => crater.triangulate([0, 0, 4, 0, 4, 4, 0, 4], [[1, 1, 1, 2, 2, 2]], { minAngle: 20 }), shape: () => crater.shape('capsule'),
    pointNeighbors: () => crater.pointNeighbors(scan.points, undefined, { count: 4 }), estimateNormals: () => crater.estimateNormals(scan.points), downsample: () => crater.downsample(scan.points, 0.2),
    uniquePoints: () => crater.uniquePoints(scan.points), outliers: () => crater.outliers(scan.points),
    contacts: () => crater.contacts(box, placed),
    booleanChain: () => crater.booleanChain(box, [{ operation: 'subtract', mesh: placed }, { operation: 'union', mesh: ball }]), fieldBoolean: () => crater.fieldBoolean('subtract', box, placed, { resolution: 24 }),
    flip: () => crater.flip(box), segmentFrom: () => crater.segmentFrom(knot, [0, 9]), curvatureDirections: () => crater.curvatureDirections(ball), nearestSources: () => crater.nearestSources(knot, [0, 50]),
    intersectionNetwork: () => crater.intersectionNetwork([box, placed, ball]), imprint: () => crater.imprint(box, placed), selfImprint: () => crater.selfImprint(twisted),
    alignPoints: () => crater.alignPoints(scan.points, scan.points, { method: 'soft', start: matrix, iterations: 5 }), fitPoints: () => crater.fitPoints(rays.slice(0, 300), rays.slice(300, 600)), featureLines: () => crater.featureLines(box),
    edges: () => crater.edges(knot), triangleNeighbors: () => crater.triangleNeighbors(knot), measure: () => crater.measure(knot), windingNumbers: () => crater.windingNumbers(knot, rays),
    triangulatePoints: () => crater.triangulatePoints(scan.points.slice(0, 200)), fromPolygons: () => crater.fromPolygons({ points: [0, 0, 0, 2, 0, 0, 2, 2, 0, 0, 2, 0], sizes: [4], corners: [0, 1, 2, 3] }),
    comparePoints: () => crater.comparePoints(scan.points, rays), measurePoints: () => crater.measurePoints(scan.points),
  };
  for (const [name, step] of Object.entries(steps)) note(name, await step());
  const moving = data('sphere');
  await crater.moveVertices(moving, moving.positions.map((value) => value * 1.5));
  note('moveVertices', await crater.raycast(moving, rays));
  return sums;
}

function checksum(value) {
  let hash = 2166136261;
  const byte = (b) => (hash = Math.imul(hash ^ b, 16777619));
  const visit = (item) => {
    if (ArrayBuffer.isView(item)) new Uint8Array(item.buffer, item.byteOffset, item.byteLength).forEach(byte);
    else if (item && typeof item === 'object') for (const key of Object.keys(item).sort()) visit(key), visit(item[key]);
    else for (const char of String(item)) byte(char.charCodeAt(0));
  };
  visit(value);
  return (hash >>> 0).toString(16);
}

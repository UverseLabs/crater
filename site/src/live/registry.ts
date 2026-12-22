// Every live operation, by id. Each names the plate it draws on, how it
// animates, and its driver. data/manifest.mjs maps every benchmarked feature
// to one of these ids, and `npm run data` fails for a feature without one.
// `liveModel(feature, fallback)` picks the feature's real model from
// data/models.json when it has one (src/models), else the procedural model.
// `roles` are the models an operation runs on: each is a dropdown under the
// docs preview (src/live/picker.ts) listing every model that meets its
// `needs`; the driver factory takes the picked names by role key. A feature
// without a model of its own may start on another feature's real model
// ('model:<feature>' as its fallback), as the previews added last do.
import type { PlateKind } from '../lib/plate';
import { liveModel } from '../models';
import { adjacencyDriver } from './adjacency';
import { angleDefectsDriver } from './angledefects';
import { booleanDriver, SPHERE_CUTTER } from './boolean';
import { cleanupDriver } from './cleanup';
import { closestDriver } from './closest';
import { collisionDriver } from './collision';
import { componentsDriver } from './components';
import { constructionDriver } from './construction';
import type { LiveDriver } from './controller';
import { creaseDriver } from './crease';
import { curvatureDriver } from './curvature';
import { deformationDriver } from './deformation';
import { distanceDriver } from './distance';
import { domainsDriver } from './domains';
import { exactGeodesicDriver } from './exactgeodesic';
import { fidelityDriver } from './fidelity';
import { duplicatesDriver } from './duplicates';
import { geodesicDriver } from './geodesic';
import { hullDriver } from './hull';
import { icpDriver } from './icp';
import { icpPlaneDriver } from './icpplane';
import { interchangeDriver } from './interchange';
import { knnDriver } from './knn';
import { levelsetDriver } from './levelset';
import { measureDriver } from './measure';
import { meshOpsDriver } from './meshops';
import { midpointDriver } from './midpoint';
import { BALL_SHAPE, CONVEX_SOLIDS, minkowskiDriver, TETRA_SHAPE } from './minkowski';
import { neighbourhoodsDriver } from './neighbourhoods';
import { meshNormals } from './facenormals';
import { vertexNormalsDriver } from './vertexnormals';
import { normalsDriver } from './normals';
import { obbDriver } from './obb';
import type { Choice, ModelChoices, ModelRole, Needs } from './picker';
import { offsetDriver } from './offset';
import { proximityDriver } from './proximity';
import { orientationDriver } from './orientation';
import { outliersDriver } from './outliers';
import { radiusDriver } from './radius';
import { raysDriver } from './rays';
import { refitDriver } from './refit';
import { remeshDriver } from './remesh';
import { reconstructionDriver } from './reconstruction';
import { repairDriver, TURNED_VASE } from './repair';
import { samplingDriver } from './sampling';
import { segmentationDriver } from './segmentation';
import { signedDriver } from './signed';
import { similarityDriver } from './similarity';
import { simplifyDriver } from './simplify';
import { smoothingDriver } from './smoothing';
import { splitDriver } from './split';
import { subdivisionDriver, TORUS_CAGE } from './subdivision';
import { triangulationDriver } from './triangulation';
import { voxelsDriver } from './voxels';
import { sliceDriver } from './slice';

export interface LiveEntry {
  plate: PlateKind;
  /** The models the operation runs on, each a dropdown under the docs preview. */
  roles?: ModelRole[];
  /** Read-only: the model is drawn unchanged, so it may wear its original texture. */
  material?: boolean;
  driver: (models: ModelChoices) => LiveDriver;
}

/** The single "Model" role of most operations. */
function model(feature: string, fallback: string, needs: Needs, label = 'Model'): ModelRole[] {
  return [{ key: 'model', label, default: liveModel(feature, fallback), needs }];
}

const CUTTERS: Choice[] = [{ name: SPHERE_CUTTER, label: 'Sphere' }];
const SOLIDS: Choice[] = Object.entries(CONVEX_SOLIDS).map(([name, s]) => ({ name, label: s.label }));
const convex: Needs = { convex: true, closed: true, connected: true, maxTriangles: 800 };

export const liveOps: Record<string, LiveEntry> = {
  boolean: {
    plate: 'csg',
    roles: [
      { key: 'body', label: 'Body', default: liveModel('boolean', 'gear'), needs: { closed: true, maxTriangles: 30000 } },
      { key: 'cutter', label: 'Cutter', default: SPHERE_CUTTER, extras: CUTTERS, needs: { closed: true, connected: true, maxTriangles: 6000 } },
    ],
    driver: (m) => booleanDriver(m.body, m.cutter),
  },
  slice: { plate: 'slice', roles: model('slice', 'blade', { maxTriangles: 60000 }), driver: (m) => sliceDriver(m.model) },
  distance: { plate: 'csg', roles: model('distance', 'nut', { maxTriangles: 60000 }), material: true, driver: (m) => distanceDriver(m.model) },
  rays: { plate: 'csg', roles: model('rays', 'vase', { maxTriangles: 60000 }), material: true, driver: (m) => raysDriver(m.model) },
  closest: { plate: 'csg', roles: model('closest', 'knot', { maxTriangles: 60000 }), material: true, driver: (m) => closestDriver(m.model) },
  signed: { plate: 'csg', roles: model('signed', 'terrain', { closed: true, maxTriangles: 30000 }), material: true, driver: (m) => signedDriver(m.model) },
  refit: { plate: 'csg', roles: model('refit', 'spring', { maxTriangles: 20000 }), driver: (m) => refitDriver(m.model) },
  knn: { plate: 'csg', roles: model('knn', 'column', { maxTriangles: 60000 }), material: true, driver: (m) => knnDriver(m.model) },
  facenormals: { plate: 'csg', roles: model('facenormals', 'model:curvature', { maxTriangles: 60000 }), material: true, driver: (m) => meshNormals(m.model) },
  vertexnormals: { plate: 'csg', roles: model('vertexnormals', 'model:curvature', { maxTriangles: 60000 }), material: true, driver: (m) => vertexNormalsDriver(m.model) },
  normals: { plate: 'csg', roles: model('normals', 'rock', { maxTriangles: 60000 }), material: true, driver: (m) => normalsDriver(m.model) },
  subdivision: { plate: 'csg', roles: model('subdivision', TORUS_CAGE, { maxTriangles: 1200 }, 'Cage'), driver: (m) => subdivisionDriver(m.model, 'loop') },
  midpoint: { plate: 'csg', roles: model('midpoint', TORUS_CAGE, { maxTriangles: 1200 }, 'Cage'), driver: (m) => midpointDriver(m.model) },
  meshops: { plate: 'csg', roles: model('meshops', 'nut', { maxTriangles: 15000 }), driver: (m) => meshOpsDriver(m.model) },
  smoothing: { plate: 'csg', roles: model('smoothing', 'vase', { maxTriangles: 30000 }), driver: (m) => smoothingDriver(m.model) },
  curvature: { plate: 'csg', roles: model('curvature', 'knot', { maxTriangles: 30000 }), driver: (m) => curvatureDriver(m.model) },
  angledefects: { plate: 'csg', roles: model('angledefects', 'dome', { maxTriangles: 30000 }), driver: (m) => angleDefectsDriver(m.model) },
  measure: { plate: 'csg', roles: model('measure', 'pawn', { closed: true, maxTriangles: 60000 }), driver: (m) => measureDriver(m.model) },
  segmentation: { plate: 'segmentation', roles: model('segmentation', 'pawn', { maxTriangles: 30000 }), driver: (m) => segmentationDriver(m.model) },
  crease: { plate: 'csg', roles: model('crease', 'knob', { maxTriangles: 30000 }), driver: (m) => creaseDriver(m.model) },
  components: { plate: 'csg', roles: model('components', 'chain', { minComponents: 2, maxTriangles: 30000 }), driver: (m) => componentsDriver(m.model) },
  adjacency: { plate: 'csg', roles: model('adjacency', 'dome', { maxTriangles: 30000 }), driver: (m) => adjacencyDriver(m.model) },
  sampling: { plate: 'csg', roles: model('sampling', 'column', { maxTriangles: 60000 }), material: true, driver: (m) => samplingDriver(m.model) },
  geodesic: { plate: 'geodesic', roles: model('geodesic', 'shell', { connected: true, maxTriangles: 20000 }), driver: (m) => geodesicDriver(m.model) },
  levelset: { plate: 'levelset', driver: () => levelsetDriver() },
  minkowski: {
    plate: 'minkowski',
    roles: [
      { key: 'a', label: 'A (turns)', default: TETRA_SHAPE, extras: SOLIDS, needs: convex },
      { key: 'b', label: 'B (swept)', default: BALL_SHAPE, extras: SOLIDS, needs: convex },
    ],
    driver: (m) => minkowskiDriver(m.a, m.b),
  },
  icp: { plate: 'csg', roles: model('icp', 'rock', { maxTriangles: 30000 }, 'Target'), driver: (m) => icpDriver(m.model) },
  icpplane: { plate: 'csg', roles: model('icpplane', 'bell', { maxTriangles: 30000 }, 'Target'), driver: (m) => icpPlaneDriver(m.model) },
  collision: {
    plate: 'csg',
    roles: [
      { key: 'body', label: 'Body', default: liveModel('collision', 'gear'), needs: { closed: true, maxTriangles: 15000 } },
      { key: 'tool', label: 'Tool', default: liveModel('collision', 'gear'), needs: { closed: true, maxTriangles: 15000 } },
    ],
    driver: (m) => collisionDriver(m.body, m.tool),
  },
  offset: { plate: 'csg', roles: model('offset', 'blob', { closed: true, maxTriangles: 20000 }), driver: (m) => offsetDriver(m.model) },
  orientation: { plate: 'orientation', roles: model('orientation', 'bell', { closed: true, maxTriangles: 20000 }), driver: (m) => orientationDriver(m.model) },
  cleanup: { plate: 'cleanup', roles: model('cleanup', 'gear', { maxTriangles: 20000 }), driver: (m) => cleanupDriver(m.model) },
  remesh: { plate: 'remesh', roles: model('remesh', 'minkowski', { maxTriangles: 10000 }), driver: (m) => remeshDriver(m.model) },
  reconstruction: { plate: 'csg', driver: () => reconstructionDriver() },
  repair: { plate: 'csg', roles: model('repair', TURNED_VASE, { maxTriangles: 20000 }), driver: (m) => repairDriver(m.model) },
  voxels: { plate: 'csg', roles: model('voxels', 'pawn', { maxTriangles: 40000 }), driver: (m) => voxelsDriver(m.model) },
  duplicates: { plate: 'csg', roles: model('duplicates', 'bell', { maxTriangles: 20000 }), driver: (m) => duplicatesDriver(m.model) },
  outliers: { plate: 'csg', roles: model('outliers', 'rock', { maxTriangles: 30000 }), driver: (m) => outliersDriver(m.model) },
  radius: { plate: 'csg', roles: model('radius', 'rock', { maxTriangles: 30000 }), driver: (m) => radiusDriver(m.model) },
  hull: { plate: 'csg', roles: model('hull', 'spring', { maxTriangles: 30000 }), driver: (m) => hullDriver(m.model) },
  simplify: { plate: 'csg', roles: [{ key: 'model', label: 'Model', default: 'knot', needs: { minTriangles: 2000, maxTriangles: 60000 } }], driver: (m) => simplifyDriver(m.model) },
  exactgeodesic: { plate: 'csg', roles: model('exactgeodesic', 'blob', { connected: true, maxTriangles: 6000 }), driver: (m) => exactGeodesicDriver(m.model) },
  fidelity: { plate: 'csg', roles: model('fidelity', 'model:exactgeodesic', { maxTriangles: 8000 }, 'Original'), driver: (m) => fidelityDriver(m.model) },
  split: { plate: 'csg', roles: model('split', 'model:meshops', { closed: true, maxTriangles: 30000 }), driver: (m) => splitDriver(m.model) },
  similarity: { plate: 'csg', roles: model('similarity', 'model:orientation', { maxTriangles: 30000 }, 'Target'), driver: (m) => similarityDriver(m.model) },
  neighbourhoods: { plate: 'csg', roles: model('neighbourhoods', 'knot', { maxTriangles: 9000 }), driver: (m) => neighbourhoodsDriver(m.model) },
  obb: { plate: 'csg', roles: model('obb', 'model:cleanup', { maxTriangles: 4500 }), driver: (m) => obbDriver(m.model) },
  deformation: { plate: 'csg', roles: model('deformation', 'model:distance', { connected: true, maxTriangles: 10000 }), driver: (m) => deformationDriver(m.model) },
  construction: { plate: 'csg', driver: () => constructionDriver() },
  domains: { plate: 'csg', driver: () => domainsDriver() },
  proximity: { plate: 'csg', driver: () => proximityDriver() },
  interchange: { plate: 'csg', roles: model('interchange', 'model:angledefects', { maxTriangles: 12000 }), driver: (m) => interchangeDriver(m.model) },
  triangulation: { plate: 'csg', driver: () => triangulationDriver() },
};

/** Each role's default model. */
export function defaultModels(entry: LiveEntry): ModelChoices {
  return Object.fromEntries((entry.roles ?? []).map((r) => [r.key, r.default]));
}

/** The entry's driver with its default models, overridden by `chosen`. */
export function makeDriver(entry: LiveEntry, chosen: ModelChoices = {}): LiveDriver {
  return entry.driver({ ...defaultModels(entry), ...chosen });
}

/** Which settings each operation has, besides its own arguments. A test compares the list with what the Rust side reads. */
import { CraterError } from './types.ts';
import type { Numbers } from './types.ts';

const icp = 'allowMirrored degenerate limits maxDistance minMove minPoints minTurn robust robustSize samples share stopBelow';
const meet = 'flat limits relativeTolerance tolerance';
const segment = 'curvature curvatureStep groups limits materials normalAngle';
const offset = 'crossings limits normals stopOnCrossing unclear';

/** @internal */
export const SETTINGS = {
  align: `${icp} damping maxMoveStep maxScale maxTurnStep minCorrelation minScale minScaleStep normals rank scaleLimit`,
  alignPoints: `${icp} maxScale minScale neighbors scale softness`,
  booleanChain: meet,
  collisions: 'flat relativeTolerance tolerance',
  compare: 'limits oneWay',
  comparePoints: 'limits maxDistance pairs samples share',
  components: 'connectedBy',
  contacts: 'first flat relativeTolerance tolerance',
  contains: 'onSurface sheet',
  convexHull: 'duplicates invalid',
  convexHull2d: 'duplicates invalid',
  curvature: 'areas details flatBelow',
  curvatureDirections: 'areas limits roundBelow',
  deform: 'absoluteTolerance free iterations limits tolerance weights',
  distance: 'exact limits tolerance',
  distanceField: 'limits triangles',
  downsample: 'keep limits origin',
  estimateNormals: 'unoriented',
  extract: 'keepVertices limits',
  fitPoints: 'allowMirrored degenerate limits maxScale minCorrelation minScale scaleLimit',
  fromPolygons: 'bent limits maxDent method recenter',
  geodesicDistances: 'edgesOnly flat',
  geodesicPath: 'edgesOnly flat',
  imprint: meet,
  intersectionLines: meet,
  intersectionNetwork: meet,
  isobands: 'limits',
  isolines: 'flatEdges limits tolerance',
  levelSet: 'limits',
  measure: 'crossings limits',
  merge: 'limits',
  minkowski: 'limits',
  nearestSources: 'edgesOnly exact flat',
  offset,
  orient: 'outwards',
  orientedBox: 'limits',
  outerShell: `fill ${meet}`,
  outliers: 'limits',
  readMesh: 'ignoreTrailing limits polygons strict weld',
  reconstruct: 'degenerateScale details duplicates falloff level limits neighbors padding radius',
  remesh: 'collapseBelow creases flips keepBorders limits maxTurn protect regions splitAbove strength',
  repair: 'duplicates holeMaterial join limits maxHoleEdges strict',
  sampleSurface: 'attempts exactCount minDistance pattern',
  segment,
  segmentFrom: segment,
  selfCollisions: 'flat relativeTolerance skip tolerance',
  selfImprint: `${meet} skip`,
  selfIntersectionLines: `${meet} skip`,
  separate: 'connectedBy',
  signedDistances: 'sheet',
  simplify: 'blend branching conflicting fast keepBorders keepSeams keepUnused maxError maxTurn minArea onEdges',
  slice: 'flatEdges tolerance',
  smooth: 'borders branching conflicting flat maxBend stopBelow strength weights',
  split: 'tolerance',
  subdivide: 'irregular keepBorders limits',
  thicken: `${offset} wallMaterial walls`,
  triangulate: 'limits maxPoints strict',
  triangulatePoints: 'duplicates limits',
  uniquePoints: 'limits normalAngle normals',
  vertexNeighbors: 'limits self',
  vertexNormals: 'weights',
  volumes: 'keepStacks limits open outside',
  weld: 'average duplicates flatBelow keepUnused',
} as const;

const uints = (values: Numbers) => (values instanceof Uint32Array ? values : Uint32Array.from(values));
const doubles = (values: Numbers) => (values instanceof Float64Array ? values : Float64Array.from(values));
const whole = new Set(['protect', 'regions', 'free', 'groups']);
const real = new Set(['curvature', 'origin']);
/** `reject` works for every mesh, before the operation starts. */
const common = new Set(['reject', 'creaseAngle']);
/** These work with points or make a mesh, so there is none to look at. */
const meshless = new Set(['alignPoints', 'comparePoints', 'convexHull', 'convexHull2d', 'downsample', 'estimateNormals', 'fitPoints', 'fromPolygons', 'levelSet', 'minkowski', 'orientedBox', 'outliers', 'readMesh', 'reconstruct', 'triangulate', 'triangulatePoints', 'uniquePoints']);
/** Settings that do nothing without another one, or one of several. */
const needs: Partial<Record<keyof typeof SETTINGS, [names: string, ...others: string[]]>> = {
  sampleSurface: ['attempts exactCount', 'minDistance'],
  curvature: ['flatBelow', 'details'],
  fitPoints: ['limits maxScale minCorrelation minScale scaleLimit', 'scale'],
  orientedBox: ['limits', 'tight'],
  outerShell: [meet, 'fill'],
  remesh: ['limits', 'protect', 'regions'],
  segment: ['curvature', 'curvatureStep'],
  segmentFrom: ['curvature', 'curvatureStep'],
};

/** What is left of the options after the usual ones, the way the engine reads them. A name that the operation does not know is an error. `usual` are those that others can depend on. @internal */
export function extras(operation: keyof typeof SETTINGS, options: object = {}, usual: object = {}): object {
  const names = SETTINGS[operation].split(' ');
  const set = Object.entries(options).filter(([name, value]) => value !== undefined && (meshless.has(operation) || !common.has(name)));
  for (const [name] of set) if (!names.includes(name)) throw new CraterError(`${operation} has no setting "${name}"`);
  const [some, ...others] = needs[operation] ?? [''];
  const all: Record<string, unknown> = { ...options, ...usual };
  if (!others.some((name) => all[name])) without(options, some, `needs \`${others.join('` or `')}\``);
  return Object.fromEntries(set.map(([name, value]) => [name, whole.has(name) ? uints(value) : real.has(name) || (name === 'normals' && typeof value === 'object') ? doubles(value as Numbers) : value]));
}

/** For operations without settings of their own. @internal */
export function none(operation: string, options: object = {}): void {
  for (const [name, value] of Object.entries(options)) if (value !== undefined && !common.has(name)) throw new CraterError(`${operation} has no setting "${name}"`);
}

/** Says so when a setting has no effect together with another one, instead of ignoring it. @internal */
export function without(options: object, names: string, reason: string): void {
  for (const name of names.split(' ')) if (name && (options as Record<string, unknown>)[name] !== undefined) throw new CraterError(`"${name}" ${reason}`);
}

/** For the GPU, which must not ignore what it cannot do. @internal */
export const onCpuOnly = (options: object, names: string) => without(options, names, 'exists on the CPU only');

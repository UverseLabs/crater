/** Turns the arguments of the operations into what the WebAssembly files take. */
import { floats } from './decode.ts';
import { CraterError } from './types.ts';
import type { AlignOptions, AlignPointsOptions, BooleanOptions, Field, FieldOptions, MeshData, Numbers } from './types.ts';

/** @internal */
export const uints = (values: Numbers) => (values instanceof Uint32Array ? values : Uint32Array.from(values));
/** @internal */
export const doubles = (values: Numbers) => (values instanceof Float64Array ? values : Float64Array.from(values));
const whole = new Set(['protect', 'regions', 'free', 'groups']);
const real = new Set(['curvature', 'origin']);
const names = new Set(
  'allowMirrored areas average bent borders connectedBy curvature curvatureStep damping falloff fast flat flatEdges free groups keep keepBorders keepSeams materials maxDistance maxError maxScale maxTurn method minDistance minScale neighbors normalAngle normals onEdges open origin outwards padding pattern protect radius recenter regions robust robustSize samples scale share sheet softness strength tolerance unclear wallMaterial weights'.split(' '),
);
/** Says so when a setting has a value that does not exist, instead of using another one. @internal */
export function oneOf<T>(name: string, value: T, known: readonly unknown[]): T {
  if (!known.includes(value)) throw new CraterError(`${name} must be one of ${known.join(', ')}`);
  return value;
}
/** What is left of the options after the usual ones, the way the engine reads them. A name that no operation knows is an error. @internal */
export function extras(options: object = {}): object {
  const set = Object.entries(options).filter(([, value]) => value !== undefined);
  for (const [name] of set) if (!names.has(name)) throw new CraterError(`There is no setting "${name}"`);
  return Object.fromEntries(set.map(([name, value]) => [name, whole.has(name) ? uints(value) : real.has(name) || (name === 'normals' && typeof value === 'object') ? doubles(value as Numbers) : value]));
}
const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
/** Says so when a setting belongs to another method, instead of ignoring it. */
function only(method: string, options: object, others: Record<string, string[]>): void {
  for (const name of others[method] ?? []) {
    if ((options as Record<string, unknown>)[name] !== undefined) throw new CraterError(`The method "${method}" has no setting "${name}"`);
  }
}
/** @internal */
export function alignment({ method = 'planes', start = IDENTITY, iterations = 50, ...rest }: AlignOptions = {}): [string, Float32Array, number, object] {
  only(method, rest, { planes: ['minScale', 'maxScale'], points: ['minScale', 'maxScale', 'normals', 'damping'], scaled: ['normals', 'damping'] });
  return [method, floats(start), iterations, extras(rest)];
}
/** @internal */
export function cloudAlignment({ method = 'both', start, iterations = 50, ...rest }: AlignPointsOptions = {}): { method: string; start: Float32Array; iterations: number; settings: object } {
  only(method, { ...rest, start }, { boxes: ['start', 'neighbors', 'softness', 'maxDistance'], both: ['start'], soft: ['scale'] });
  return { method, start: floats(start ?? IDENTITY), iterations, settings: extras(rest) };
}

/** Which of the two meshes are open sheets. @internal */
export function sheetsOf(sheets: BooleanOptions['sheets'], first: boolean): Uint8Array {
  if (sheets !== undefined) oneOf('sheets', sheets, ['first', 'others']);
  return Uint8Array.of(+(first && sheets === 'first'), +(sheets === 'others'));
}
/** @internal */
export const signRule = (signed: FieldOptions['signed'] = true) => (signed === true ? 'parity' : signed || 'none');

/** Points, or the vertices of a mesh. @internal */
export const pointsOf = (source: Numbers | MeshData) => ('positions' in source ? source.positions : floats(source));
/** @internal */
export const fieldSize = (field: Field) => uints(field.size);

/** The largest side of the box around a mesh. @internal */
export function boxOf({ positions }: MeshData): number {
  let size = 0;
  for (let axis = 0; axis < 3; axis++) {
    let [low, high] = [Infinity, -Infinity];
    for (let i = axis; i < positions.length; i += 3) {
      low = Math.min(low, positions[i]);
      high = Math.max(high, positions[i]);
    }
    size = Math.max(size, high - low);
  }
  return size;
}

/** Close both ends or none, or only one of them. `start` is the bottom of a cylinder, a cone or an extrusion, and the first point of a tube or profile. */
export type Caps = boolean | 'start' | 'end';

/** The shapes that Crater can make, and their options. y points up. */
export interface Shapes {
  box: { width?: number; height?: number; depth?: number };
  sphere: { radius?: number; segments?: number; rings?: number };
  /** `segments` along the width, and along the depth unless `depthSegments` says otherwise. */
  plane: { width?: number; depth?: number; segments?: number; depthSegments?: number };
  cylinder: { radius?: number; height?: number; segments?: number; heightSegments?: number; caps?: Caps };
  /** `topRadius` above 0 cuts the tip off. */
  cone: { radius?: number; topRadius?: number; height?: number; segments?: number; heightSegments?: number; caps?: Caps };
  /** `height` is that of the straight part. */
  capsule: { radius?: number; height?: number; segments?: number; rings?: number; heightSegments?: number };
  torus: { radius?: number; tube?: number; segments?: number; tubeSegments?: number };
  /** A pipe along points (x, y, z). */
  tube: { path: Numbers; radius?: number; segments?: number; closed?: boolean; caps?: Caps };
  /** A flat outline (x, z per corner) pulled up along y. */
  extrude: { outline: Numbers; height?: number; caps?: Caps };
  /** A profile (distance from the axis, y per corner, from bottom to top) turned around the y axis. `caps` closes the ends. */
  revolve: { profile: Numbers; segments?: number; caps?: Caps };
}

type Made = { sizes?: number[]; segments?: number[]; path?: Numbers; caps?: Caps };

/** @internal */
export const shapes: { [K in keyof Shapes]: (options: Shapes[K]) => Made } = {
  box: ({ width = 1, height = 1, depth = 1 }) => ({ sizes: [width, height, depth] }),
  sphere: ({ radius = 1, segments = 32, rings = 16 }) => ({ sizes: [radius], segments: [segments, rings] }),
  plane: ({ width = 1, depth = 1, segments = 1, depthSegments = segments }) => ({ sizes: [width, depth], segments: [segments, depthSegments] }),
  cylinder: ({ radius = 1, height = 1, segments = 32, heightSegments = 1, caps }) => ({ sizes: [radius, height], segments: [segments, heightSegments], caps }),
  cone: ({ radius = 1, topRadius = 0, height = 1, segments = 32, heightSegments = 1, caps }) => ({ sizes: [radius, topRadius, height], segments: [segments, heightSegments], caps }),
  capsule: ({ radius = 1, height = 1, segments = 32, rings = 8, heightSegments = 1 }) => ({ sizes: [radius, height], segments: [segments, rings, heightSegments] }),
  torus: ({ radius = 1, tube = 0.4, segments = 48, tubeSegments = 16 }) => ({ sizes: [radius, tube], segments: [segments, tubeSegments] }),
  tube: ({ path, radius = 1, segments = 8, closed = false, caps }) => ({ sizes: [radius], segments: [segments, closed ? 1 : 0], path, caps }),
  extrude: ({ outline, height = 1, caps }) => ({ sizes: [height], path: outline, caps }),
  revolve: ({ profile, segments = 32, caps }) => ({ segments: [segments], path: profile, caps }),
};

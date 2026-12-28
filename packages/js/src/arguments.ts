/** Turns the arguments of the operations into what the WebAssembly files take. */
import { floats } from './decode.ts';
import type { Field, MeshData, Numbers } from './types.ts';

/** @internal */
export const uints = (values: Numbers) => (values instanceof Uint32Array ? values : Uint32Array.from(values));
/** @internal */
export const doubles = (values: Numbers) => (values instanceof Float64Array ? values : Float64Array.from(values));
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

/** The shapes that Crater can make, and their options. y points up. */
export interface Shapes {
  box: { width?: number; height?: number; depth?: number };
  sphere: { radius?: number; segments?: number; rings?: number };
  plane: { width?: number; depth?: number; segments?: number };
  cylinder: { radius?: number; height?: number; segments?: number; caps?: boolean };
  /** `topRadius` above 0 cuts the tip off. */
  cone: { radius?: number; topRadius?: number; height?: number; segments?: number; caps?: boolean };
  /** `height` is that of the straight part. */
  capsule: { radius?: number; height?: number; segments?: number; rings?: number };
  torus: { radius?: number; tube?: number; segments?: number; tubeSegments?: number };
  /** A pipe along points (x, y, z). */
  tube: { path: Numbers; radius?: number; segments?: number; closed?: boolean; caps?: boolean };
  /** A flat outline (x, z per corner) pulled up along y. */
  extrude: { outline: Numbers; height?: number; caps?: boolean };
  /** A profile (distance from the axis, y per corner, from bottom to top) turned around the y axis. `caps` closes both ends. */
  revolve: { profile: Numbers; segments?: number; caps?: boolean };
}

type Made = { sizes?: number[]; segments?: number[]; path?: Numbers; caps?: boolean };

/** @internal */
export const shapes: { [K in keyof Shapes]: (options: Shapes[K]) => Made } = {
  box: ({ width = 1, height = 1, depth = 1 }) => ({ sizes: [width, height, depth] }),
  sphere: ({ radius = 1, segments = 32, rings = 16 }) => ({ sizes: [radius], segments: [segments, rings] }),
  plane: ({ width = 1, depth = 1, segments = 1 }) => ({ sizes: [width, depth], segments: [segments, segments] }),
  cylinder: ({ radius = 1, height = 1, segments = 32, caps }) => ({ sizes: [radius, height], segments: [segments, 1], caps }),
  cone: ({ radius = 1, topRadius = 0, height = 1, segments = 32, caps }) => ({ sizes: [radius, topRadius, height], segments: [segments, 1], caps }),
  capsule: ({ radius = 1, height = 1, segments = 32, rings = 8 }) => ({ sizes: [radius, height], segments: [segments, rings, 1] }),
  torus: ({ radius = 1, tube = 0.4, segments = 48, tubeSegments = 16 }) => ({ sizes: [radius, tube], segments: [segments, tubeSegments] }),
  tube: ({ path, radius = 1, segments = 8, closed = false, caps }) => ({ sizes: [radius], segments: [segments, closed ? 1 : 0], path, caps }),
  extrude: ({ outline, height = 1, caps }) => ({ sizes: [height], path: outline, caps }),
  revolve: ({ profile, segments = 32, caps }) => ({ segments: [segments], path: profile, caps }),
};

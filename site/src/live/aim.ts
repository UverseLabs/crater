// What the pointer points at, in the model's own space. The view can be
// orbited and the model turned, so a position on the tile alone says nothing
// about the model: every demo that follows the pointer asks here.
import { Matrix4, Vector3 } from 'three';
import type { LiveContext, PointerInput } from './controller';

export type Vec3 = [number, number, number];

export interface Aim {
  /** The camera's position. */
  origin: Vec3;
  /** Unit direction from the camera through the pointer. */
  dir: Vec3;
  /** Unit direction from the model's centre back to the camera's image plane. */
  back: Vec3;
}

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const along = (a: Vec3, d: Vec3, s: number): Vec3 => [a[0] + d[0] * s, a[1] + d[1] * s, a[2] + d[2] * s];
const minus = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));

/** The pointer's ray through the current view. */
export function aimAt(ctx: Pick<LiveContext, 'plate' | 'model'>, pointer: PointerInput): Aim {
  const camera = ctx.plate.view;
  camera.updateMatrixWorld();
  ctx.model.updateWorldMatrix(true, false);
  const toModel = new Matrix4().copy(ctx.model.matrixWorld).invert();
  const eye = new Vector3().setFromMatrixPosition(camera.matrixWorld);
  const through = new Vector3(pointer.x, pointer.y, 0.5).unproject(camera);
  const back = camera.getWorldDirection(new Vector3()).negate().transformDirection(toModel);
  const origin = eye.applyMatrix4(toModel);
  const dir = through.applyMatrix4(toModel).sub(origin).normalize();
  return { origin: origin.toArray(), dir: dir.toArray(), back: back.toArray() };
}

/** A scanner at `distance` from the centre whose middle ray meets what is under the pointer. */
export function scannerAt(aim: Aim, centre: Vec3, distance: number): { eye: Vec3; dir: Vec3 } {
  const nearest = dot(minus(centre, aim.origin), aim.dir);
  return { eye: along(aim.origin, aim.dir, nearest - distance), dir: aim.dir };
}

/** The point under the pointer on the plane through `centre` that faces the viewer. */
export function onFacingPlane(aim: Aim, centre: Vec3): Vec3 {
  return along(aim.origin, aim.dir, dot(minus(centre, aim.origin), aim.back) / dot(aim.dir, aim.back));
}

/** How far along `axis` (a unit vector) from `centre` the pointer is. */
export function alongAxis(aim: Aim, centre: Vec3, axis: Vec3): number {
  const w = minus(aim.origin, centre);
  const b = dot(axis, aim.dir);
  // Seen end on, an axis has no direction on screen; the floor keeps it calm there.
  return (dot(w, axis) - b * dot(w, aim.dir)) / Math.max(0.12, 1 - b * b);
}

/** The view's level directions: to its right, and towards the viewer. */
export function levelFrame(aim: Aim): { right: Vec3; near: Vec3 } {
  const l = Math.hypot(aim.back[0], aim.back[2]) || 1;
  const near: Vec3 = [aim.back[0] / l, 0, aim.back[2] / l];
  return { right: [near[2], 0, -near[0]], near };
}

/** The vertex under the pointer; off the model, the one closest to the pointer's ray. */
export function vertexAt(aim: Aim, positions: Float32Array, indices: ArrayLike<number>): number {
  const { origin: o, dir: d } = aim;
  let hit = -1;
  let first = Infinity;
  for (let f = 0; f < indices.length; f += 3) {
    const a = indices[f] * 3;
    const b = indices[f + 1] * 3;
    const c = indices[f + 2] * 3;
    const ux = positions[b] - positions[a];
    const uy = positions[b + 1] - positions[a + 1];
    const uz = positions[b + 2] - positions[a + 2];
    const vx = positions[c] - positions[a];
    const vy = positions[c + 1] - positions[a + 1];
    const vz = positions[c + 2] - positions[a + 2];
    const px = d[1] * vz - d[2] * vy;
    const py = d[2] * vx - d[0] * vz;
    const pz = d[0] * vy - d[1] * vx;
    const det = ux * px + uy * py + uz * pz;
    if (Math.abs(det) < 1e-14) continue;
    const sx = o[0] - positions[a];
    const sy = o[1] - positions[a + 1];
    const sz = o[2] - positions[a + 2];
    const u = (sx * px + sy * py + sz * pz) / det;
    if (u < 0 || u > 1) continue;
    const qx = sy * uz - sz * uy;
    const qy = sz * ux - sx * uz;
    const qz = sx * uy - sy * ux;
    const v = (d[0] * qx + d[1] * qy + d[2] * qz) / det;
    if (v < 0 || u + v > 1) continue;
    const t = (vx * qx + vy * qy + vz * qz) / det;
    if (t <= 0 || t >= first) continue;
    first = t;
    hit = u + v < 0.5 ? a / 3 : u > v ? b / 3 : c / 3;
  }
  if (hit >= 0) return hit;
  let best = 0;
  let least = Infinity;
  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i] - o[0];
    const y = positions[i + 1] - o[1];
    const z = positions[i + 2] - o[2];
    const s = x * d[0] + y * d[1] + z * d[2];
    const off = (x * x + y * y + z * z - s * s) / (s * s);
    if (off < least) {
      least = off;
      best = i / 3;
    }
  }
  return best;
}

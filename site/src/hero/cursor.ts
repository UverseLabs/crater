// The visitor's tool: it follows the pointer over the body, deep in the
// surface on its normal (about seven tenths of it under), so moving drags
// a cutaway a third of the Moon wide along, open onto the glowing interior.
// Holding the button (or a long press) grows it, sinks it down to the core
// and morphs its shape continuously
// (src/hero/morph.ts); letting go eases it back to its resting size and
// depth, keeping the shape, and the next hold carries the morph on. Off the
// body, or over a shape the visitor placed, it rises out and shrinks away.
import { bodyRadius } from './body';
import type { CursorPlacement } from './impactors';

type V3 = [number, number, number];

/** Resting half-extent and depth (half-extents under the surface; 2: all):
 * a third of the Moon's diameter across, deep enough that a fresh cut
 * opens through the crust and mantle onto the glowing rock below
 * (src/hero/interior.ts). */
const REST_SIZE = 0.34;
const REST_SINK = 2 * 0.71;
/** Fully grown: over half the radius, sunk until its floor reaches the
 * yellow-white inner core. */
const MAX_SIZE = 0.54;
const MAX_SINK = 2 * 0.86;
/** Above the surface as it leaves. */
const OUT_SINK = -0.1;
/** Key shapes per second of holding. */
const MORPH_RATE = 0.42;

const normalize = (v: V3): V3 => {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
};
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

export class CursorImpactor {
  /** The pointer is over the body. */
  over = false;
  holding = false;
  /** Over a shape the visitor placed: the tool steps aside. */
  blocked = false;
  /** Body-space unit direction under the pointer (the last one while out). */
  private dir: V3 | null = null;
  private tangent: V3 = [1, 0, 0];
  private presence = 0;
  size = REST_SIZE;
  private sink = REST_SINK;
  morph = 0;

  /** Points the tool at a body-space direction (null: off the body). */
  aim(dir: V3 | null) {
    this.over = !!dir;
    if (dir) this.dir = normalize(dir);
    else this.holding = false;
  }

  private get wanted() {
    return this.over && !this.blocked;
  }

  /** Advances the easing by dt seconds; `still` (reduced motion) jumps. */
  step(dt: number, still: boolean) {
    if (still) {
      this.presence = this.wanted ? 1 : 0;
      this.size = this.holding ? MAX_SIZE : REST_SIZE;
      this.sink = this.holding ? MAX_SINK : REST_SINK;
      return;
    }
    const ease = (rate: number) => 1 - Math.exp(-dt * rate);
    // In and out within about half a second, so the tool grows over many
    // Booleans rather than landing half grown in the first.
    this.presence += ((this.wanted ? 1 : 0) - this.presence) * ease(this.wanted ? 5 : 7);
    if (this.holding) {
      this.size += (MAX_SIZE - this.size) * ease(0.8);
      this.sink += (MAX_SINK - this.sink) * ease(0.8);
      this.morph += dt * MORPH_RATE;
    } else {
      // About half a second back to rest.
      this.size += (REST_SIZE - this.size) * ease(7);
      this.sink += (REST_SINK - this.sink) * ease(7);
    }
  }

  /** Reduced motion: each hold shows the next key shape at full size. */
  stepShape() {
    this.morph = Math.floor(this.morph + 1e-6) + 1;
  }

  /** Where the Boolean puts it now, or null while it is out; `any` gives
   * it even while it is stepping aside (a click places it anyway). */
  placement(any = false): CursorPlacement | null {
    if (!this.dir || (this.presence < 0.01 && !any)) return null;
    const { point, normal, tangent } = surfaceFrame(this.dir, this.tangent);
    this.tangent = tangent;
    const p = 1 - (1 - this.presence) * (1 - this.presence);
    return {
      point,
      normal,
      tangent,
      size: this.size,
      scale: p,
      sink: OUT_SINK + (this.sink - OUT_SINK) * p,
      morph: this.morph,
    };
  }
}

/** The surface point over a body-space direction, its normal from the relief
 * around it and `hint` carried onto it as the tangent (no flips). */
export function surfaceFrame(dir: V3, hint: V3): { point: V3; normal: V3; tangent: V3 } {
  const d = normalize(dir);
  const r = bodyRadius(d[0], d[1], d[2]);
  const point: V3 = [d[0] * r, d[1] * r, d[2] * r];
  const t1 = normalize(cross(Math.abs(d[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0], d));
  const t2 = cross(d, t1);
  const e = 0.02;
  const at = (u: number, v: number): V3 => {
    const q = normalize([d[0] + t1[0] * u + t2[0] * v, d[1] + t1[1] * u + t2[1] * v, d[2] + t1[2] * u + t2[2] * v]);
    const rq = bodyRadius(q[0], q[1], q[2]);
    return [q[0] * rq, q[1] * rq, q[2] * rq];
  };
  const a = at(e, 0), b = at(-e, 0), c = at(0, e), f = at(0, -e);
  let normal = normalize(cross([a[0] - b[0], a[1] - b[1], a[2] - b[2]], [c[0] - f[0], c[1] - f[1], c[2] - f[2]]));
  if (dot(normal, d) < 0) normal = [-normal[0], -normal[1], -normal[2]];
  const along = dot(hint, normal);
  let tangent: V3 = [hint[0] - normal[0] * along, hint[1] - normal[1] * along, hint[2] - normal[2] * along];
  if (Math.hypot(tangent[0], tangent[1], tangent[2]) < 1e-3) tangent = t1;
  return { point, normal, tangent: normalize(tangent) };
}

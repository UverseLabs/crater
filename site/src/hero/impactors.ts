// The impactors, all closed meshes the Boolean subtracts from the body:
//
// - Automatic ones (spheres, cubes, pyramids, tori and more) each live one
//   slow dive: they appear just above the surface, sink in, rise out again
//   and shrink away as they clear it, then come back elsewhere with a new
//   shape, size, turn and timing, so the field keeps changing and nothing
//   hangs above the surface.
// - The visitor's tool under the pointer (src/hero/cursor.ts).
// - Up to ten the visitor placed, each a snapshot of the tool, deep in the
//   surface and breathing between about 70% and 90% submerged. An eleventh
//   sends the oldest out: it rises and shrinks away while the new one eases
//   in.
//
// The Boolean takes them all at once as one tool mesh, so they never overlap
// (the tool operand must be disjoint closed shells): placed ones come first
// (the newest wins), then the tool, and automatic ones near either rise out
// and shrink away before they would touch.
import { bodyRadius } from './body';
import { surfaceFrame } from './cursor';
import { MORPH_CODE, PLACED_DIVISIONS, morphMesh, morphMeshById, type MorphParams } from './morph';
import { KINDS, unitShape, type ShapeKind } from './shapes';

type V3 = [number, number, number];

interface Auto {
  /** Unit direction of the site, in the body's own space. */
  x: number;
  y: number;
  z: number;
  kind: ShapeKind;
  /** Bounding radius, body radii. */
  size: number;
  /** One dive: when it starts (animation seconds) and how long it lasts. */
  born: number;
  life: number;
  /** Deepest sink, as a fraction of how far the shape reaches below its centre. */
  depth: number;
  /** Turn about the surface normal: start angle and rate (rad/s). */
  spin: number;
  spinRate: number;
  big: boolean;
  /** Identity of this dive (a new one each time the impactor comes back). */
  uid: number;
}

/** The visitor's tool at one moment (from src/hero/cursor.ts). */
export interface CursorPlacement {
  /** Surface point under the pointer, body space. */
  point: V3;
  /** Surface normal there, and a unit tangent for the shape's x axis. */
  normal: V3;
  tangent: V3;
  /** Half-extent, body radii, and the eased scale (0: gone). */
  size: number;
  scale: number;
  /** Depth below the surface as a fraction of the half-extent (2: all of it). */
  sink: number;
  /** Morph position (src/hero/morph.ts). */
  morph: number;
}

interface Placed {
  point: V3;
  normal: V3;
  tangent: V3;
  /** Morph mesh id (src/hero/morph.ts). */
  mesh: number;
  size: number;
  born: number;
  period: number;
  phase: number;
  /** The tool's state when it was placed, eased from. */
  fromSink: number;
  fromScale: number;
  /** When it started to leave, else NaN. */
  leaving: number;
  uid: number;
}

/** One impactor at one moment, ready for the Boolean and the shader. */
export interface PlacedImpactor {
  /** Which kind: automatic, the visitor's tool, or one the visitor placed. */
  role: 'auto' | 'cursor' | 'placed';
  /** Stable identity across updates (ghosts follow it, never a list slot). */
  id: number;
  code: number;
  /** Morph mesh id of a visitor shape, else −1. */
  mesh: number;
  /** Morph parameters of a visitor shape, else zeros. */
  params: MorphParams;
  size: number;
  centre: V3;
  /** World (body space) to shape frame: rows x, y (the surface normal), z. */
  rot: [number, number, number, number, number, number, number, number, number];
  /** Surface height on the axis, and the deepest point's height (for occlusion). */
  rim: number;
  floor: number;
  /** Farthest reach from the centre, body radii. */
  reach: number;
}

export interface ImpactorSet {
  placed: PlacedImpactor[];
  /** The tool mesh: every impactor's shell, in body space. */
  positions: Float32Array;
  indices: Uint32Array;
  /** First tool triangle of each impactor, and the total at the end. */
  triangleStart: Uint32Array;
  /** The visitor's tool touches a placed impactor (it steps aside). */
  cursorBlocked: boolean;
}

/** Just above the surface where a dive starts and ends (fraction of the reach). */
const RIM_LIFT = 0.08;
/** Grow in and shrink away at the ends of a dive (seconds). */
const APPEAR = 0.45;
const VANISH = 0.55;
/** Placed shapes at most: each is a cutaway a third of the Moon across, so
 * a few keep the body whole and readable (the oldest leave first). */
export const PLACED_MAX = 4;
/** Placed: submerged between these fractions of the height. */
const PLACED_SUBMERGED: [number, number] = [0.7, 0.9];
const PLACED_ENTER = 0.4;
const PLACED_EXIT = 0.35;
/** Exits starting together are spread this far apart (seconds). */
const EXIT_STAGGER = 0.07;
/** Per shape: deepest sink as a fraction of its reach, so pits stay about a
 * fifth as deep as they are wide. */
const SINK: Record<ShapeKind, [number, number]> = {
  sphere: [0.2, 0.3],
  cube: [0.3, 0.4],
  pyramid: [0.65, 0.9],
  tetra: [0.55, 0.8],
  octa: [0.5, 0.75],
  cylinder: [0.6, 0.85],
  prism: [0.5, 0.75],
  torus: [0.45, 0.7],
};
const BIG_KINDS: ShapeKind[] = ['sphere', 'cube', 'torus'];

/** The visitor's tool's identity (placed and automatic ones count up). */
const CURSOR_ID = 1;
let nextUid = 2;
/** The tool steps aside within this margin of a placed shape, and comes
 * back only beyond the wider one (at its full size: its own shrinking must
 * not bring it back, or it pulses). */
const BLOCK_NEAR = 0.12;
const BLOCK_CLEAR = 0.2;

const easeIn = (u: number) => u * u;
const easeOut = (u: number) => 1 - (1 - u) * (1 - u);
const clamp01 = (u: number) => Math.max(0, Math.min(1, u));

function rand(seed: number) {
  let s = seed >>> 0 || 1;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/** An automatic impactor's sink and scale at time t (scale 0: absent). */
function autoState(m: Auto, t: number): { sink: number; scale: number } {
  const age = t - m.born;
  if (age <= 0 || age >= m.life) return { sink: -RIM_LIFT, scale: 0 };
  const sink = -RIM_LIFT + (m.depth + RIM_LIFT) * Math.sin((Math.PI * age) / m.life);
  const scale = Math.min(easeOut(clamp01(age / APPEAR)), 1 - easeIn(clamp01((age - (m.life - VANISH)) / VANISH)));
  return { sink, scale };
}

/** The centre's distance from the body centre over a whole dive. */
function reachRange(m: Auto): [number, number] {
  const down = unitShape(m.kind).down * m.size;
  return [0.95 + down * (1 - m.depth), 1.06 + down * (1 + RIM_LIFT)];
}

/** Facing the camera on the sunlit side or the terminator when the page
 * opens (body turned by about −0.4 rad, sun low on −x). */
function onLitFace(x: number, y: number, z: number): boolean {
  const wx = x * Math.cos(0.4) - z * Math.sin(0.4);
  const wz = x * Math.sin(0.4) + z * Math.cos(0.4);
  return wx > -0.82 && wx < 0.08 && wz > 0.4 && Math.abs(y) < 0.62;
}

export class Impactors {
  private auto: Auto[] = [];
  private placedList: Placed[] = [];
  private r: () => number;
  /** How far each automatic impactor has stepped aside for the visitor's (0..1). */
  private yielded = new Map<Auto, number>();
  private lastT = Number.NaN;
  private lastExit = -Infinity;
  /** The visitor's tool stood aside at the last update. */
  private cursorBlocked = false;
  /** Body-space directions where big ones should come back (lit, in view). */
  favour: (x: number, y: number, z: number) => boolean = onLitFace;

  constructor(seed = 11) {
    this.r = rand(seed);
    // A few large impact features on the lit face and the terminator, then
    // a scatter of small ones for scale; their dives start spread out.
    for (let i = 0; i < 3; i++) this.spawn(true, 0, true);
    for (let i = 0; i < 9; i++) this.spawn(false, 0, true);
  }

  /** A new automatic impactor (or a reborn one) clear of the others. */
  private spawn(big: boolean, t: number, first = false, reuse?: Auto) {
    const r = this.r;
    const others = this.auto.filter((o) => o !== reuse);
    let m: Auto | null = null;
    for (let guard = 0; guard < 600 && !m; guard++) {
      const kind = big ? BIG_KINDS[Math.floor(r() * BIG_KINDS.length)] : KINDS[Math.floor(r() * KINDS.length)];
      const size = big ? 0.28 + 0.06 * r() : 0.06 + 0.08 * r() ** 1.4;
      const u = r() * 2 - 1;
      const phi = r() * Math.PI * 2;
      const s = Math.sqrt(1 - u * u);
      let x = s * Math.cos(phi), y = u * 0.85, z = s * Math.sin(phi);
      const l = Math.hypot(x, y, z);
      x /= l; y /= l; z /= l;
      if (big && guard < 400 && !(first ? onLitFace(x, y, z) : this.favour(x, y, z))) continue;
      const [lo, hi] = SINK[kind];
      const life = (big ? 11 : 8) + 5 * r();
      const candidate: Auto = {
        x, y, z, kind, size, life, big,
        // The first dives are under way already, at spread-out stages; later
        // ones start after a short, varying pause.
        born: first ? -r() * life : t + 0.3 + 1.6 * r(),
        depth: lo + (hi - lo) * r(),
        spin: r() * Math.PI * 2,
        spinRate: (r() < 0.5 ? -1 : 1) * (0.08 + 0.14 * r()),
        uid: 0,
      };
      const margin = big ? 0.06 : 0.04;
      if (!others.every((o) => apart(candidate, o, margin))) continue;
      if (!first && !this.clearOfVisitor(candidate, t)) continue;
      m = candidate;
    }
    if (!m) return;
    m.uid = nextUid++;
    if (reuse) Object.assign(reuse, m);
    else this.auto.push(m);
  }

  /** A new site keeps away from the visitor's placed impactors. */
  private clearOfVisitor(m: Auto, t: number) {
    const [, far] = reachRange(m);
    return this.placedList.every((p) => {
      const c = this.placedFrame(p, t);
      if (!c) return true;
      return Math.hypot(m.x * far - c.centre[0], m.y * far - c.centre[1], m.z * far - c.centre[2]) > m.size + c.reach + 0.1;
    });
  }

  /** Places the visitor's tool as it is now: it stays, deep in the surface. */
  place(c: CursorPlacement, t: number) {
    const live = this.placedList.filter((p) => Number.isNaN(p.leaving));
    // Beyond the limit the oldest leave, a little apart from each other.
    for (let i = 0; i <= live.length - PLACED_MAX; i++) this.leave(live[i], t);
    const mesh = morphMesh(c.morph, PLACED_DIVISIONS).id;
    // The shells must stay apart: onto another one, it lands just beside it.
    const staying = this.placedList.filter((p) => Number.isNaN(p.leaving));
    const spot = clearSpot(c, mesh, staying);
    const moved = spot !== c;
    this.placedList.push({
      point: [...spot.point],
      normal: [...spot.normal],
      tangent: [...spot.tangent],
      mesh,
      size: c.size,
      born: t,
      period: 5 + 3 * this.r(),
      phase: this.r() * Math.PI * 2,
      fromSink: moved ? 0 : c.sink,
      fromScale: moved ? 0.05 : Math.max(0.05, c.scale),
      leaving: Number.NaN,
      uid: nextUid++,
    });
  }

  private leave(p: Placed, t: number) {
    if (!Number.isNaN(p.leaving)) return;
    p.leaving = Math.max(t, this.lastExit + EXIT_STAGGER);
    this.lastExit = p.leaving;
  }

  /** How many the visitor has placed (not counting those leaving). */
  get placedCount() {
    return this.placedList.filter((p) => Number.isNaN(p.leaving)).length;
  }

  /** A placed impactor at time t, or null once it has left. */
  private placedFrame(p: Placed, t: number): PlacedImpactor | null {
    const age = t - p.born;
    const [lo, hi] = PLACED_SUBMERGED;
    // Breathing between the two depths; sink counts half-extents (2: all).
    const bob = 2 * (lo + (hi - lo) * (0.5 + 0.5 * Math.sin((2 * Math.PI * age) / p.period + p.phase)));
    const enter = easeOut(clamp01(age / PLACED_ENTER));
    let sink = p.fromSink + (bob - p.fromSink) * enter;
    let scale = p.fromScale + (1 - p.fromScale) * enter;
    if (!Number.isNaN(p.leaving)) {
      const u = clamp01((t - p.leaving) / PLACED_EXIT);
      if (u >= 1) return null;
      // Rises out of the surface and shrinks to nothing, easing in.
      sink += (-0.3 - sink) * easeIn(u);
      scale *= 1 - easeIn(u);
    }
    if (scale < 0.01) return null;
    return frame('placed', p.uid, p.point, p.normal, p.tangent, p.mesh, p.size * scale, sink);
  }

  /** The impactors at time t, the visitor's tool among them when given. */
  at(t: number, still = false, cursor: CursorPlacement | null = null): ImpactorSet {
    const dt = Number.isNaN(this.lastT) ? 1 : Math.max(0, Math.min(0.25, t - this.lastT));
    this.lastT = t;
    const placed: PlacedImpactor[] = [];

    // Placed ones, the newest first: an older one a newer one touches leaves.
    const kept: Placed[] = [];
    for (let i = this.placedList.length - 1; i >= 0; i--) {
      const p = this.placedList[i];
      const f = this.placedFrame(p, t);
      if (!f) continue;
      kept.unshift(p);
      if (placed.some((q) => touches(f, q, 0.01))) {
        this.leave(p, t);
        continue;
      }
      placed.push(f);
    }
    this.placedList = kept;

    // The visitor's tool. Near a shape the visitor placed it steps aside
    // (src/hero/cursor.ts eases it out); until then it shrinks just enough to
    // stay clear, so it never pops out of the Boolean.
    let cursorBlocked = false;
    if (cursor) {
      const id = morphMesh(cursor.morph).id;
      const whole = frame('cursor', CURSOR_ID, cursor.point, cursor.normal, cursor.tangent, id, cursor.size, cursor.sink);
      cursorBlocked = placed.some((q) => touches(whole, q, this.cursorBlocked ? BLOCK_CLEAR : BLOCK_NEAR));
      if (cursor.scale > 0.01) {
        const f = fit((s) => frame('cursor', CURSOR_ID, cursor.point, cursor.normal, cursor.tangent, id, cursor.size * cursor.scale * s, cursor.sink), placed);
        if (f) placed.push(f);
      }
    }
    this.cursorBlocked = cursorBlocked;
    const visitors = placed.slice();

    // Automatic ones: a finished dive starts again elsewhere; near the
    // visitor's shapes they rise out and shrink away first.
    for (const m of this.auto) {
      if (!still && t - m.born >= m.life) this.spawn(m.big, t, false, m);
      // A still frame shows every dive under way.
      const state = autoState(m, still ? m.born + ((((t - m.born) % m.life) + m.life) % m.life) : t);
      let target = 0;
      if (visitors.length && state.scale > 0) {
        const probe = autoFrame(m, t, state.sink, 1);
        target = visitors.some((q) => touches(probe, q, 0.14)) ? 1 : 0;
      }
      const was = this.yielded.get(m) ?? 0;
      const y = still ? target : was + (target - was) * (1 - Math.exp(-dt * 8));
      this.yielded.set(m, y < 1e-3 ? 0 : y);
      const scale = state.scale * (1 - easeIn(y));
      if (scale < 0.01) continue;
      // Faster than it can yield, the visitor's shape shrinks it to fit
      // rather than dropping it from the Boolean.
      const sink = state.sink + (-RIM_LIFT - state.sink) * y;
      const f = fit((s) => autoFrame(m, t, sink, scale * s), visitors);
      if (f) placed.push(f);
    }

    // The tool mesh: each shell in body space.
    const unit = (p: PlacedImpactor) => (p.mesh >= 0 ? morphMeshById(p.mesh) : unitShape(KINDS[p.code]));
    let vertices = 0;
    let triangles = 0;
    for (const p of placed) {
      const shape = unit(p);
      vertices += shape.positions.length / 3;
      triangles += shape.indices.length / 3;
    }
    const positions = new Float32Array(vertices * 3);
    const indices = new Uint32Array(triangles * 3);
    const triangleStart = new Uint32Array(placed.length + 1);
    let v = 0;
    let f = 0;
    placed.forEach((p, k) => {
      const shape = unit(p);
      const [cx, cy, cz] = p.centre;
      const [ax, ay, az, bx, by, bz, ex, ey, ez] = p.rot;
      const s = p.size;
      const sp = shape.positions;
      for (let i = 0; i < sp.length; i += 3) {
        const lx = sp[i] * s, ly = sp[i + 1] * s, lz = sp[i + 2] * s;
        // Shape frame to body space: the transpose of `rot`.
        positions[(v + i / 3) * 3] = cx + ax * lx + bx * ly + ex * lz;
        positions[(v + i / 3) * 3 + 1] = cy + ay * lx + by * ly + ey * lz;
        positions[(v + i / 3) * 3 + 2] = cz + az * lx + bz * ly + ez * lz;
      }
      triangleStart[k] = f / 3;
      for (let i = 0; i < shape.indices.length; i++) indices[f + i] = shape.indices[i] + v;
      v += sp.length / 3;
      f += shape.indices.length;
    });
    triangleStart[placed.length] = f / 3;
    return { placed, positions, indices, triangleStart, cursorBlocked };
  }
}

/** The nearest spot to the tool's where a new shape of this mesh stays clear
 * of the placed ones at every depth they bob to (the tool's own when clear;
 * when nothing near is, the tool's, and the ones it touches leave). */
function clearSpot(c: CursorPlacement, mesh: number, placed: Placed[]): CursorPlacement {
  const [lo, hi] = PLACED_SUBMERGED;
  const sinks = [2 * lo, 2 * hi];
  const shells = placed.flatMap((p) => sinks.map((k) => frame('placed', 0, p.point, p.normal, p.tangent, p.mesh, p.size, k)));
  const clear = (point: V3, normal: V3, tangent: V3) =>
    sinks.every((k) => {
      const f = frame('placed', 0, point, normal, tangent, mesh, c.size, k);
      return shells.every((q) => Math.hypot(f.centre[0] - q.centre[0], f.centre[1] - q.centre[1], f.centre[2] - q.centre[2]) > f.reach + q.reach + 0.02);
    });
  if (clear(c.point, c.normal, c.tangent)) return c;
  const l = Math.hypot(c.point[0], c.point[1], c.point[2]);
  const d: V3 = [c.point[0] / l, c.point[1] / l, c.point[2] / l];
  const u = normalized(cross3(Math.abs(d[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0], d));
  const w = cross3(d, u);
  // Rings outward from the click, up to about a radius away.
  for (let ring = 1; ring <= 24; ring++) {
    const a = ring * 0.045;
    for (let j = 0; j < 24; j++) {
      const phi = (j / 24) * Math.PI * 2 + ring * 0.37;
      const s = Math.sin(a) * Math.cos(phi), r = Math.sin(a) * Math.sin(phi), k = Math.cos(a);
      const q = surfaceFrame([d[0] * k + u[0] * s + w[0] * r, d[1] * k + u[1] * s + w[1] * r, d[2] * k + u[2] * s + w[2] * r], c.tangent);
      if (clear(q.point, q.normal, q.tangent)) return { ...c, ...q };
    }
  }
  return c;
}

const cross3 = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const normalized = (v: V3): V3 => {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
};

/** A visitor shape on the surface normal at `point`. */
function frame(role: 'cursor' | 'placed', uid: number, point: V3, normal: V3, tangent: V3, id: number, size: number, sink: number): PlacedImpactor {
  const [nx, ny, nz] = normal;
  const [tx, ty, tz] = tangent;
  // z = x × y completes a right-handed frame.
  const zx = ty * nz - tz * ny, zy = tz * nx - tx * nz, zz = tx * ny - ty * nx;
  const lift = size * (1 - sink);
  const rim = point[0] * nx + point[1] * ny + point[2] * nz;
  const mesh = morphMeshById(id);
  return {
    role,
    id: uid,
    code: MORPH_CODE,
    mesh: id,
    params: mesh.params,
    size,
    centre: [point[0] + nx * lift, point[1] + ny * lift, point[2] + nz * lift],
    rot: [tx, ty, tz, nx, ny, nz, zx, zy, zz],
    rim,
    floor: rim - size * Math.max(0, sink),
    reach: size * mesh.bound,
  };
}

/** An automatic impactor's frame and centre at time t. */
function autoFrame(m: Auto, t: number, sink: number, scale: number): PlacedImpactor {
  const shape = unitShape(m.kind);
  const surface = bodyRadius(m.x, m.y, m.z);
  const size = m.size * scale;
  const down = shape.down * size;
  // A shrinking shape keeps its sink, as a fraction of its own reach.
  const d = surface + down * (1 - sink);
  const ny = [m.x, m.y, m.z];
  const ref = Math.abs(m.y) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  let x0 = [ref[1] * ny[2] - ref[2] * ny[1], ref[2] * ny[0] - ref[0] * ny[2], ref[0] * ny[1] - ref[1] * ny[0]];
  const l = Math.hypot(x0[0], x0[1], x0[2]);
  x0 = x0.map((c) => c / l);
  const z0 = [x0[1] * ny[2] - x0[2] * ny[1], x0[2] * ny[0] - x0[0] * ny[2], x0[0] * ny[1] - x0[1] * ny[0]];
  const angle = m.spin + t * m.spinRate;
  const c = Math.cos(angle), s = Math.sin(angle);
  const xa = [0, 1, 2].map((i) => c * x0[i] - s * z0[i]);
  const za = [0, 1, 2].map((i) => s * x0[i] + c * z0[i]);
  return {
    role: 'auto',
    id: m.uid,
    code: shape.code,
    mesh: -1,
    params: [0, 0, 0],
    size,
    centre: [m.x * d, m.y * d, m.z * d],
    rot: [xa[0], xa[1], xa[2], ny[0], ny[1], ny[2], za[0], za[1], za[2]],
    rim: surface,
    floor: d - down,
    reach: size,
  };
}

const touches = (a: PlacedImpactor, b: PlacedImpactor, margin: number) =>
  Math.hypot(a.centre[0] - b.centre[0], a.centre[1] - b.centre[1], a.centre[2] - b.centre[2]) < a.reach + b.reach + margin;

/** The impactor `make(1)`, or `make(s)` at the largest s in (0, 1) clear of
 * `others` (a bisection; the shells must stay disjoint), or null when only a
 * sliver would fit. Its size then follows the distance continuously. */
function fit(make: (s: number) => PlacedImpactor, others: PlacedImpactor[], margin = 0.01): PlacedImpactor | null {
  const full = make(1);
  if (!others.some((q) => touches(full, q, margin))) return full;
  let lo = 0;
  let hi = 1;
  for (let i = 0; i < 8; i++) {
    const mid = (lo + hi) / 2;
    if (others.some((q) => touches(make(mid), q, margin))) hi = mid;
    else lo = mid;
  }
  return lo > 0.04 ? make(lo) : null;
}

/** True when two automatic impactors can never touch over their dives. */
function apart(a: Auto, b: Auto, margin: number): boolean {
  const cos = a.x * b.x + a.y * b.y + a.z * b.z;
  const [a0, a1] = reachRange(a);
  const [b0, b1] = reachRange(b);
  let closest = Infinity;
  for (let i = 0; i <= 6; i++) {
    const ra = a0 + ((a1 - a0) * i) / 6;
    for (let j = 0; j <= 6; j++) {
      const rb = b0 + ((b1 - b0) * j) / 6;
      closest = Math.min(closest, Math.sqrt(Math.max(0, ra * ra + rb * rb - 2 * ra * rb * cos)));
    }
  }
  return closest > a.size + b.size + margin;
}

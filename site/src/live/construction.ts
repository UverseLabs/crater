// Construction, live every frame: Crater builds a procedural mesh again from
// its options: a cylinder, an XZ grid, a cone or frustum, a capsule, a torus, a tube
// along a polyline, an extruded polygon and a revolved profile, in turn. The
// mesh is drawn as returned, flat-shaded with every edge in ink, so the
// segment counts read. Options: the shape, its proportion (a radius or a
// taper, per shape), its segment count, and caps (CapMode) for the shapes
// that have ends.
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { PrimitiveCall, SphereArgs } from './protocol';
import type { LiveContext, LiveDriver } from './controller';
import { fmt } from './filters';
import { LiveLines, LiveSurface, takeOver, wireEdges } from './kit';

interface Built {
  positions: Float32Array;
  indices: Uint32Array;
}

const TAU = Math.PI * 2;

function sphereArgs(p: number, n: number): SphereArgs {
  return [0.45 + 0.5 * p, n, Math.max(3, n >> 1)];
}

const SHAPES = [
  { value: 'cylinder', label: 'Cylinder' },
  { value: 'sphere', label: 'UV sphere' },
  { value: 'plane', label: 'Grid plane' },
  { value: 'cone', label: 'Cone' },
  { value: 'capsule', label: 'Capsule' },
  { value: 'torus', label: 'Torus' },
  { value: 'tube', label: 'Tube' },
  { value: 'extrusion', label: 'Extrusion' },
  { value: 'revolution', label: 'Revolution' },
];

/** A rising helix: the tube's path, xyz per point. */
function helix(turns: number, points: number): Float32Array {
  const out = new Float32Array(points * 3);
  for (let i = 0; i < points; i++) {
    const u = i / (points - 1);
    const a = u * turns * TAU;
    out.set([0.62 * Math.cos(a), -0.8 + 1.6 * u, 0.62 * Math.sin(a)], i * 3);
  }
  return out;
}

/** A star: the extrusion's polygon, xz per point; `inner` is the notch radius. */
function star(tips: number, inner: number): Float32Array {
  const out = new Float32Array(tips * 4);
  for (let i = 0; i < tips * 2; i++) {
    const a = (i / (tips * 2)) * TAU;
    const r = i % 2 ? inner : 0.95;
    out.set([r * Math.cos(a), r * Math.sin(a)], i * 2);
  }
  return out;
}

/** A vase: the revolution's profile, radius and y per point; `belly` widens it. */
function vase(belly: number, points: number): Float32Array {
  const out = new Float32Array(points * 2);
  for (let i = 0; i < points; i++) {
    const u = i / (points - 1);
    const r = 0.28 + belly * Math.sin(Math.PI * Math.min(1, u * 1.25)) ** 2 + 0.14 * u * u;
    out.set([r, -0.9 + 1.8 * u], i * 2);
  }
  return out;
}

/** Edges used by one triangle only. */
function boundaryEdges(indices: Uint32Array, vertices: number): number {
  const uses = new Map<number, number>();
  for (let f = 0; f < indices.length; f += 3) {
    for (let k = 0; k < 3; k++) {
      const a = indices[f + k];
      const b = indices[f + ((k + 1) % 3)];
      const key = a < b ? a * vertices + b : b * vertices + a;
      uses.set(key, (uses.get(key) ?? 0) + 1);
    }
  }
  let open = 0;
  for (const n of uses.values()) if (n === 1) open++;
  return open;
}

export function constructionDriver(): LiveDriver {
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  let surface: LiveSurface | undefined;
  let wires: LiveLines | undefined;
  let restore = () => {};
  let shape = 'cylinder';
  let vertices = 0;
  let triangles = 0;
  let open = 0;
  /** The most segments this device keeps up with. */
  let limit = 64;

  /** The generator call of a shape: `p` in 0..1 is its proportion, `n` its segment count. */
  function generator(p: number, n: number, capped: boolean): PrimitiveCall {
    const fn = (call: string, ...args: PrimitiveCall['args']) => ({ call, args });
    switch (shape) {
      case 'cylinder':
        return fn('generateCylinder', 0.3 + 0.5 * p, 1.7, n, Math.max(1, n >> 3), capped);
      case 'sphere':
        return fn('generateUvSphere', ...sphereArgs(p, n));
      case 'plane':
        return fn('generatePlane', 1.8, 0.7 + 1.1 * p, n, Math.max(2, n >> 1));
      case 'cone':
        return fn('generateCone', 0.85, 0.7 * p, 1.7, n, Math.max(1, n >> 3), capped);
      case 'capsule': {
        const radius = 0.28 + 0.4 * p;
        return fn('generateCapsule', radius, 1.9 - 2 * radius, n, Math.max(2, n >> 2));
      }
      case 'torus':
        return fn('generateTorus', 0.68, 0.1 + 0.2 * p, n, Math.max(3, n >> 1));
      case 'tube':
        return fn('generateTube', helix(1.5 + 1.5 * p, 12 + n), 0.11, Math.max(3, n >> 2), false, capped);
      case 'extrusion':
        return fn('generateExtrusion', star(Math.max(3, n >> 2), 0.3 + 0.5 * p), 0.5, capped);
      default:
        return fn('generateRevolution', vase(0.15 + 0.45 * p, Math.max(4, n >> 1)), n, capped);
    }
  }

  return {
    lanes: typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function'
      ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function' ? undefined
      : 'This browser cannot draw the mesh directly on the GPU.',
    preferred: 'cpu',
    params: [
      { kind: 'choice', key: 'shape', label: 'Shape', hint: 'Choose the indexed mesh to construct.', options: SHAPES, value: 'cylinder', period: 4.5 },
      { kind: 'range', key: 'proportion', label: 'Proportion', hint: 'Changes the grid depth, cylinder radius or the selected shape’s proportion.', min: 0, max: 100, value: 50, step: 1, unit: '%', period: 7 },
      { kind: 'range', key: 'segments', label: 'Segments', hint: 'Sets grid columns or radial segments. The other counts follow it.', min: 6, max: 64, value: 28, step: 1, sweep: [0, 0.8], period: 16 },
      { kind: 'toggle', key: 'caps', label: 'Caps', hint: 'CapMode: both ends closed, or none, which leaves boundary loops. Grid planes have an open perimeter. Spheres, capsules and tori have no ends.', value: true, period: 9 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      surface = new LiveSurface(ctx.plate, ctx.model, {}, true);
      wires = new LiveLines(ctx.model, 0.5, 'mesh');
      restore = takeOver(ctx.plate);
    },
    async step(_t, lane, _pointer, params) {
      const ctx = context;
      if (!ctx) return null;
      shape = params.shape as string;
      const n = Math.min(limit, params.segments as number);
      const p = (params.proportion as number) / 100;
      const primitive = generator(p, n, params.caps as boolean);
      if (lane === 'resident') {
        direct ??= new SimplifiedView(ctx);
        let ms: number;
        if (shape === 'sphere') {
          const reply = await direct.sphere(sphereArgs(p, n));
          if (ctx !== context) return null;
          triangles = reply.value;
          // The UV sphere has two poles and two triangles per interior ring vertex.
          vertices = triangles / 2 + 2;
          open = 0;
          ms = reply.ms;
        } else {
          type Counts = { vertices: number; triangles: number; boundary: number };
          const reply = await direct.present<Counts>({ op: 'primitive-resident', primitive });
          if (ctx !== context) return null;
          ({ vertices, triangles, boundary: open } = reply.value);
          ms = reply.ms;
        }
        surface!.visible = false;
        wires!.visible = false;
        return ms;
      }
      const reply = lane === 'cpu'
        ? await crater().siteFn<Built>(primitive.call, ...primitive.args)
        : shape === 'sphere'
          ? await crater().call<Built>({ op: 'sphere-emit', sphere: sphereArgs(p, n) })
          : await crater().call<Built>({ op: 'primitive-emit', primitive });
      if (ctx !== context) return null;
      direct?.hide();
      surface!.visible = true;
      wires!.visible = true;
      const mesh = reply.value;
      vertices = mesh.positions.length / 3;
      triangles = mesh.indices.length / 3;
      open = boundaryEdges(mesh.indices, vertices);
      surface?.setFaces(mesh.positions, mesh.indices);
      wires?.setSegments(wireEdges(mesh.positions, mesh.indices, 20000));
      return reply.ms;
    },
    degrade() {
      if (limit <= 16) return false;
      limit = Math.max(16, limit >> 1);
      return true;
    },
    status: () => `${SHAPES.find((s) => s.value === shape)?.label.toLowerCase()} · ${fmt(vertices)} vertices · ${fmt(triangles)} triangles · ${open ? `${fmt(open)} boundary edges` : 'closed'}`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      wires?.dispose();
      restore();
    },
  };
}

// Recompute a contour with holes, its quality refinement, or an f64 soup of
// independent concave faces. WebGPU classifies constrained face regions.
// Crater keeps exact construction, certification and final mesh assembly.
import { crater } from './client';
import type { LiveContext, LiveDriver } from './controller';
import { fmt } from './filters';
import { LiveLines, LivePoints, LiveSurface, takeOver, wireEdges } from './kit';

interface Triangulated {
  /** xy per vertex. */
  vertices: Float64Array;
  triangles: Uint32Array;
  /** Steiner points added by the refinement. */
  added: number;
  /** The refined output's certified smallest angle, in degrees (NaN without refinement). */
  minAngle: number;
}

const TAU = Math.PI * 2;
const OUTER = 56;
const HOLE = 14;
/** The plate leans back to face the camera, which looks down on the model. */
const LEAN = 0.37;

/** The smallest corner angle of a triangulation, in degrees. */
function smallestAngle(xy: Float64Array, triangles: Uint32Array): number {
  let least = Math.PI;
  for (let f = 0; f < triangles.length; f += 3) {
    for (let k = 0; k < 3; k++) {
      const a = triangles[f + k] * 2;
      const b = triangles[f + ((k + 1) % 3)] * 2;
      const c = triangles[f + ((k + 2) % 3)] * 2;
      const ux = xy[b] - xy[a], uy = xy[b + 1] - xy[a + 1];
      const vx = xy[c] - xy[a], vy = xy[c + 1] - xy[a + 1];
      least = Math.min(least, Math.abs(Math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)));
    }
  }
  return (least * 180) / Math.PI;
}

export function triangulationDriver(): LiveDriver {
  let ctx: LiveContext | undefined;
  let surface: LiveSurface | undefined;
  let edges: LiveLines | undefined;
  let rings: LiveLines | undefined;
  let dots: LivePoints | undefined;
  let restore = () => {};
  let last: Triangulated | null = null;
  let input = 0;
  let angle = 0;
  let refined = false;
  let soupFaces = 0;
  let holeCount = 0;
  /** Set when Crater rejected this frame's polygon (its typed error). */
  let rejected = '';

  /** The polygon at time `t`: xy pairs, the outer ring first, then each hole. */
  function polygon(t: number, holes: number): { xy: Float64Array; sizes: Uint32Array } {
    const xy = new Float64Array((OUTER + holes * HOLE) * 2);
    for (let i = 0; i < OUTER; i++) {
      const a = (i / OUTER) * TAU;
      const r = 0.78 + 0.14 * Math.sin(5 * a + 0.6 * t) + 0.05 * Math.sin(11 * a - 0.9 * t);
      xy[i * 2] = r * Math.cos(a);
      xy[i * 2 + 1] = r * Math.sin(a);
    }
    for (let h = 0; h < holes; h++) {
      const at = 0.5 * t + (h / holes) * TAU;
      const radius = 0.11 + 0.02 * Math.sin(1.3 * t + h);
      for (let i = 0; i < HOLE; i++) {
        const a = (i / HOLE) * TAU;
        const k = (OUTER + h * HOLE + i) * 2;
        xy[k] = 0.34 * Math.cos(at) + radius * Math.cos(a);
        xy[k + 1] = 0.34 * Math.sin(at) + radius * Math.sin(a);
      }
    }
    return { xy, sizes: new Uint32Array([OUTER, ...Array.from({ length: holes }, () => HOLE)]) };
  }

  /** Nine disjoint concave faces, with their own winding and corner count. */
  function polygonSoup(t: number): { xy: Float64Array; sizes: Uint32Array } {
    const sizes = Uint32Array.from({ length: 9 }, (_, i) => 8 + 2 * (i % 3));
    const xy = new Float64Array(2 * sizes.reduce((sum, n) => sum + n, 0));
    let at = 0;
    for (let f = 0; f < sizes.length; f++) {
      const cx = (f % 3 - 1) * 0.59;
      const cy = (Math.floor(f / 3) - 1) * 0.59;
      const winding = f % 2 === 0 ? 1 : -1;
      for (let i = 0; i < sizes[f]; i++) {
        const angle = winding * i * TAU / sizes[f] + 0.22 * Math.sin(t + f);
        const radius = i % 2 === 0 ? 0.25 : 0.14 + 0.025 * Math.sin(t + i + f);
        xy[at++] = cx + radius * Math.cos(angle);
        xy[at++] = cy + radius * Math.sin(angle);
      }
    }
    return { xy, sizes };
  }

  /** xy on the leaning plate, in model space. */
  function lift(xy: Float64Array): Float32Array {
    const out = new Float32Array((xy.length / 2) * 3);
    for (let i = 0; i < xy.length / 2; i++) {
      out[i * 3] = xy[i * 2];
      out[i * 3 + 1] = xy[i * 2 + 1] * Math.cos(LEAN);
      out[i * 3 + 2] = -xy[i * 2 + 1] * Math.sin(LEAN);
    }
    return out;
  }

  /** The closed rings of the input as segment endpoints. */
  function outline(points: Float32Array, sizes: Uint32Array): Float32Array {
    const out = new Float32Array(points.length * 2);
    let first = 0;
    let k = 0;
    for (const size of sizes) {
      for (let i = 0; i < size; i++) {
        out.set(points.subarray((first + i) * 3, (first + i) * 3 + 3), k);
        out.set(points.subarray((first + ((i + 1) % size)) * 3, (first + ((i + 1) % size)) * 3 + 3), k + 3);
        k += 6;
      }
      first += size;
    }
    return out;
  }

  return {
    lanes: ['cpu', 'emit'],
    gpuHint: 'Crater checks and assembles the selected triangles on the CPU.',
    gpuBlocked: p => p.method === 'soup' ? 'Choose a contour to classify its regions on the GPU.' : undefined,
    preferred: 'cpu',
    budget: 40,
    params: [
      {
        kind: 'choice', key: 'method', label: 'Triangulation', hint: 'Choose a contour, its refinement, or independent polygon faces.',
        options: [{ value: 'contour', label: 'Contour' }, { value: 'refine', label: 'Refined contour' }, { value: 'soup', label: 'N-gon soup' }],
        value: 'contour', period: 6,
      },
      { kind: 'range', key: 'angle', label: 'Minimum angle', hint: 'min_angle_degrees: the refinement’s lower bound on every triangle angle.', min: 5, max: 20, value: 20, step: 1, unit: '°', period: 19 },
      { kind: 'range', key: 'area', label: 'Maximum area', hint: 'max_triangle_area: the refinement’s upper bound on every triangle’s area.', min: 0.01, max: 0.06, value: 0.02, step: 0.002, digits: 3, period: 14 },
      { kind: 'stepper', key: 'holes', label: 'Holes', hint: 'Hole rings inside the outer ring.', min: 0, max: 3, value: 2, period: 9 },
    ],
    async open(c: LiveContext) {
      ctx = c;
      surface = new LiveSurface(c.plate, c.model, {}, true);
      edges = new LiveLines(c.model, 0.6, 'mesh');
      rings = new LiveLines(c.model, 1, 'result');
      dots = new LivePoints(c.model, 2.6);
      restore = takeOver(c.plate);
    },
    async step(t, lane, _pointer, params) {
      // A flat plate reads face on: it stays towards the camera (drag still orbits).
      ctx?.plate.setTurntable(false);
      refined = params.method === 'refine';
      const soup = params.method === 'soup';
      const { xy, sizes } = soup ? polygonSoup(t) : polygon(t, params.holes as number);
      if (soup && lane !== 'cpu') throw new Error('GPU preview unavailable: Choose a contour for GPU region selection.');
      soupFaces = soup ? sizes.length : 0;
      holeCount = soup ? 0 : sizes.length - 1;
      input = xy.length / 2;
      rings?.setSegments(outline(lift(xy), sizes));
      const t0 = performance.now();
      try {
        let ms: number;
        if (soup) {
          const reply = await crater().siteFn<Uint32Array>('triangulateNgonSoup', xy, sizes);
          last = { vertices: xy, triangles: reply.value, added: 0, minAngle: NaN };
          ms = reply.ms;
        } else {
          const angleTarget = params.angle as number;
          const area = params.area as number;
          const reply = lane === 'cpu'
            ? await crater().siteFn<Triangulated>('triangulatePolygon', xy, sizes, refined, angleTarget, area)
            : await crater().call<Triangulated>({ op: 'planar-emit', xy, sizes, refine: refined, angle: angleTarget, area });
          last = reply.value;
          ms = reply.ms;
        }
        rejected = '';
        angle = Number.isNaN(last.minAngle) ? smallestAngle(last.vertices, last.triangles) : last.minAngle;
        const points = lift(last.vertices);
        surface?.setFaces(points, last.triangles);
        edges?.setSegments(wireEdges(points, last.triangles, 50000));
        dots?.set(points);
        return ms;
      } catch (error) {
        // An invalid or ambiguous polygon is rejected with a typed error, not guessed.
        rejected = (error as Error).message;
        if (/is not a function/.test(rejected) || rejected.startsWith('GPU preview unavailable: ')) throw error;
        if (lane !== 'cpu') throw new Error('GPU preview unavailable: ' + rejected);
        return performance.now() - t0;
      }
    },
    status: () => {
      if (rejected) return `rejected: ${rejected}`;
      if (!last) return '';
      if (soupFaces) return `${soupFaces} n-gons · ${fmt(input)} corners → ${fmt(last.triangles.length / 3)} triangles · cpu-only`;
      const head = `${fmt(input)} ring vertices → ${fmt(last.triangles.length / 3)} triangles · ${holeCount} ${holeCount === 1 ? 'hole' : 'holes'}`;
      return refined
        ? `${head} · ${fmt(last.added)} Steiner points · smallest angle ${angle.toFixed(1)}°`
        : `${head} · constrained Delaunay · smallest angle ${angle.toFixed(1)}°`;
    },
    close() {
      surface?.dispose();
      edges?.dispose();
      rings?.dispose();
      dots?.dispose();
      restore();
      ctx?.plate.setTurntable(true);
    },
  };
}

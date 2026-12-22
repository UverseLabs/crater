// Live mesh Boolean: a cutter (a sphere, or any closed model the visitor
// picks) moves through the part and Crater recomputes the exact surface
// Boolean every frame. Its options: the
// operation (Difference, Union, Intersection) and the cutter's path radius. Crater's own WebGPU preview draws the result
// (in the worker, on an OffscreenCanvas), in every mode:
//   CPU           the CPU Boolean, its mesh uploaded and drawn;
//   GPU → CPU     the GPU engine's Boolean, mesh handed to the host, drawn;
//   GPU           the GPU engine's Boolean drawn from GPU buffers, no readback.
// Without WebGPU (Safari before 26, Firefox on macOS) the CPU lane runs the
// same robust surface Boolean in wasm (`CpuBoolean`, boolean-cpu.ts) and the
// plate draws the result with its own renderer; the tool is tessellated more
// coarsely when frames run long.
// A frame whose extraction fails is skipped (the last good mesh stays, the
// pose is logged); it never ends the preview.
// The pointer moves the tool (position is the point here); a drag turns the camera.
import { CpuBoolean, CpuBooleanSurface, fitCutter, TOOL_LEVELS, type CutterMesh } from './boolean-cpu';
import { crater } from './client';
import { LiveWire, sphereWire, wireEdges } from './kit';
import { useMesh } from './models';
import type { LiveContext, LiveDriver, PointerInput } from './controller';
import type { BooleanOp, Lane, Vec3 } from './protocol';

const OP_NAMES: Record<BooleanOp, string> = { union: 'Union', difference: 'Difference', intersection: 'Intersection' };
const CYCLE = 7; // seconds per operation while autoplaying
const FOV = (38 * Math.PI) / 180; // Crater's preview camera
const RADIUS = 0.5; // tool radius; the part's longest extent is 2

/** Tile background and plaster, as the preview's RGB. */
function colour(css: string): Vec3 {
  const m = /#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})/i.exec(css.trim());
  if (!m) return [0.89, 0.89, 0.88];
  return [parseInt(m[1], 16) / 255, parseInt(m[2], 16) / 255, parseInt(m[3], 16) / 255];
}

/** Logs a failed frame with its input, so the Boolean owners can reproduce it. */
const reported = new Set<string>();
let skippedTotal = 0;
function report(error: unknown, operation: BooleanOp, tool: Vec3, lane: Lane) {
  const input = JSON.stringify({ operation, tool, lane });
  // For QA: how many frames were skipped in this page.
  (globalThis as { craterSkippedFrames?: number }).craterSkippedFrames = ++skippedTotal;
  if (reported.has(input) || reported.size >= 25) return;
  reported.add(input);
  console.warn('Crater Boolean frame skipped:', (error as Error).message, input);
}

/** The default cutter: Crater's own tessellated sphere. */
export const SPHERE_CUTTER = 'sphere';

export function booleanDriver(meshName = 'csg', cutterName = SPHERE_CUTTER): LiveDriver {
  let ctx: LiveContext | undefined;
  let canvas: HTMLCanvasElement | undefined;
  let resize: ResizeObserver | undefined;
  let theme: MutationObserver | undefined;
  let op: BooleanOp = 'difference';
  let orbit = 0.7;
  let lastT = 0;
  // The CPU draw path (no WebGPU): the Boolean in wasm, drawn by the plate.
  let cpu: CpuBoolean | undefined;
  let cpuSurface: CpuBooleanSurface | undefined;
  let level = 0;
  let applied = 0;
  let failures = 0;
  // The cutter as a subtle wire that moves with it (CPU draw path; Crater's
  // own preview draws the same wire on the GPU path).
  let wire: LiveWire | undefined;

  /** The picked cutter's wire, endpoint pairs around its origin. */
  function cutterWire(cutter: CutterMesh | undefined, radius: number): Float32Array {
    return cutter ? wireEdges(cutter.positions, cutter.indices, 600) : sphereWire(radius);
  }

  /** The picked cutter as a mesh of `radius`, or undefined for the sphere. */
  async function cutterMesh(radius: number, meshBase: string): Promise<CutterMesh | undefined> {
    if (cutterName === SPHERE_CUTTER) return undefined;
    const { positions, indices } = await useMesh(cutterName, meshBase);
    return fitCutter(positions, indices, radius);
  }

  function eye(): Vec3 {
    const d = ctx?.host.matches('[data-preview-frame]') ? 3.9 : 4.4;
    return [Math.sin(orbit) * d, 1.55, Math.cos(orbit) * d];
  }

  /** The pointer, on the plane through the origin facing the camera. */
  function toolFromPointer(p: PointerInput): Vec3 {
    const [ex, ey, ez] = eye();
    const len = Math.hypot(ex, ey, ez);
    const f = [-ex / len, -ey / len, -ez / len];
    const rl = Math.hypot(f[2], f[0]);
    const r = [-f[2] / rl, 0, f[0] / rl];
    const u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
    const rect = canvas!.getBoundingClientRect();
    const aspect = rect.width / Math.max(1, rect.height);
    const half = Math.tan(FOV / 2) * len;
    const x = p.x * half * aspect;
    const y = p.y * half;
    return [r[0] * x + u[0] * y, r[1] * x + u[1] * y, r[2] * x + u[2] * y];
  }

  // The CPU path works in the plate's model units: the tool's path and radius
  // follow the part's own centre and size (the GPU path normalises to extent 2).
  let fit = { c: [0, 0, 0], s: 1 };
  function toolAt(t: number, reach = 1): Vec3 {
    const p = [0.95 * reach * Math.sin(t * 0.62), 0.42 * Math.sin(t * 0.9 + 0.6), 0.75 * reach * Math.cos(t * 0.62)];
    return [fit.c[0] + p[0] * fit.s, fit.c[1] + p[1] * fit.s, fit.c[2] + p[2] * fit.s];
  }

  return {
    lanes: ['cpu', 'emit', 'resident'],
    preferred: 'resident',
    get timingHint() {
      return cpu ? 'Boolean compute time.' : 'Boolean time through completion of the preview draw.';
    },
    // A full surface Boolean per frame: live while it fits a 30 fps frame.
    budget: 33,
    pointer: true,
    params: [
      {
        kind: 'choice',
        key: 'op',
        label: 'Operation',
        hint: 'BooleanOperation: what is kept of the part and the cutter.',
        options: [
          { value: 'difference', label: 'Difference' },
          { value: 'union', label: 'Union' },
          { value: 'intersection', label: 'Intersection' },
        ],
        value: 'difference',
        period: CYCLE,
      },
      { kind: 'range', key: 'reach', label: 'Cutter path', hint: 'How far from the centre the cutter travels; smaller cuts deeper.', min: 0.4, max: 1.3, value: 1, step: 0.01, unit: '×', period: 11 },
    ],
    async open(c) {
      ctx = c;
      failures = 0;
      if (!c.gpu || typeof HTMLCanvasElement.prototype.transferControlToOffscreen !== 'function') {
        if (c.gpu) {
          this.lanes = ['cpu'];
          this.gpuHint = 'This browser cannot draw the Boolean in a WebGPU worker.';
        }
        const { positions } = await useMesh(meshName, c.meshBase);
        const lo = [Infinity, Infinity, Infinity];
        const hi = [-Infinity, -Infinity, -Infinity];
        for (let i = 0; i < positions.length; i++) {
          lo[i % 3] = Math.min(lo[i % 3], positions[i]);
          hi[i % 3] = Math.max(hi[i % 3], positions[i]);
        }
        fit = { c: lo.map((v, k) => (v + hi[k]) / 2), s: Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2 };
        const cutter = await cutterMesh(RADIUS * fit.s, c.meshBase);
        cpu = await CpuBoolean.open(meshName, c.meshBase, RADIUS * fit.s, level, cutter);
        wire = new LiveWire(c.model, cutterWire(cutter, RADIUS * fit.s));
        const t0 = toolAt(0);
        wire.at(t0[0], t0[1], t0[2]);
        applied = level;
        cpuSurface = new CpuBooleanSurface(c.plate, c.model);
        // Draw the first result now, so the tile never shows an empty frame.
        try {
          cpuSurface.draw(await cpu.compute(op, toolAt(0)));
        } catch (error) {
          report(error, op, toolAt(0), 'cpu');
        }
        return;
      }
      this.lanes = ['cpu', 'emit', 'resident'];
      this.gpuHint = undefined;
      canvas = document.createElement('canvas');
      canvas.className = 'live-canvas';
      canvas.setAttribute('aria-label', 'Live mesh Boolean, drawn by Crater');
      c.host.insertBefore(canvas, c.host.querySelector('.live-ui'));
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(devicePixelRatio, 2);
      const width = Math.max(1, Math.round(rect.width * dpr));
      const height = Math.max(1, Math.round(rect.height * dpr));
      canvas.width = width;
      canvas.height = height;
      const { positions, indices } = await useMesh(meshName, c.meshBase);
      const cutter = await cutterMesh(RADIUS, c.meshBase);
      const styles = getComputedStyle(c.host);
      const plate = () => styles.getPropertyValue('--plate') || '#e3e3e1';
      const initial = plate();
      try {
        const offscreen = canvas.transferControlToOffscreen();
        await crater().call(
          {
            op: 'boolean-open',
            canvas: offscreen,
            width,
            height,
            name: meshName,
            positions,
            indices,
            cutterRadius: RADIUS,
            cutter,
            wire: cutter ? cutterWire(cutter, RADIUS) : undefined,
            background: colour(initial),
          },
          [offscreen],
        );
      } catch (error) {
        console.info('Crater could not open the WebGPU Boolean preview:', error);
        this.close();
        this.lanes = ['cpu'];
        this.gpuHint = 'The WebGPU canvas could not start on this device.';
        return this.open({ ...c, gpu: false });
      }
      c.plate.setHidden(true);
      resize = new ResizeObserver(() => {
        const r = canvas!.getBoundingClientRect();
        void crater().call({ op: 'boolean-resize', width: Math.round(r.width * dpr), height: Math.round(r.height * dpr) });
      });
      resize.observe(canvas);
      // This canvas is opaque. Change its clear colour without restarting the demo.
      const repaint = () => {
        void crater().call({ op: 'boolean-background', background: colour(plate()) })
          .catch((error) => console.info('Crater kept the previous preview frame:', error));
      };
      theme = new MutationObserver(repaint);
      theme.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
      if (plate() !== initial) repaint();
    },
    async step(t: number, lane: Lane, pointer: PointerInput | null, params) {
      if (!pointer && !cpu) orbit += (t - lastT) * 0.12;
      op = params.op as BooleanOp;
      lastT = t;
      const tool = pointer ? (cpu ? cpuSurface!.toolFromPointer(pointer, ctx!.model) : toolFromPointer(pointer)) : toolAt(t, params.reach as number);
      try {
        let ms: number;
        if (cpu) {
          if (applied !== level) {
            applied = level;
            await cpu.setLevel(level);
          }
          const frame = await cpu.compute(op, tool);
          cpuSurface?.draw(frame); // closed while the frame was computing: nothing to draw
          wire?.at(tool[0], tool[1], tool[2]);
          this.triangleCount = frame.indices.length / 3;
          ms = frame.ms;
        } else {
          const reply = await crater().call<number>({ op: 'boolean', lane, operation: op, tool, eye: eye(), target: [0, 0, 0] });
          this.triangleCount = reply.value;
          ms = reply.ms;
        }
        failures = 0;
        return ms;
      } catch (error) {
        // One bad frame: skip it, keep the last good mesh and keep animating.
        report(error, op, tool, lane);
        if (++failures > 300) throw error;
        return null;
      }
    },
    degrade() {
      if (!cpu || cpu.fixed || level + 1 >= TOOL_LEVELS.length) return false;
      level++;
      return true;
    },
    status() {
      return OP_NAMES[op];
    },
    resetView() {
      orbit = 0.7;
    },
    rotate(radians: number) {
      if (cpu) ctx?.plate.rotateBy(radians);
      else orbit -= radians;
    },
    close() {
      resize?.disconnect();
      theme?.disconnect();
      canvas?.remove();
      cpuSurface?.dispose();
      cpuSurface = undefined;
      wire?.dispose();
      wire = undefined;
      cpu = undefined;
      ctx?.plate.setHidden(false);
    },
  };
}

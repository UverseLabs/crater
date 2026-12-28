// The robust surface Boolean on the CPU, drawn with the plate's own renderer:
// the lane for browsers without WebGPU (Safari before 26, Firefox on macOS)
// and the CPU mode everywhere. Reusable: the home tile, the docs Boolean and
// the hero all drive the same worker function, `boolean-cpu` in
// crater.worker.ts (wasm `SiteBoolean.compute`), through `CpuBoolean`.
import { Vector3 } from 'three';
import type { Plate } from '../lib/plate';
import { crater } from './client';
import type { PointerInput } from './controller';
import { LiveSurface, takeOver } from './kit';
import { useMesh } from './models';
import type { BooleanOp, Vec3 } from './protocol';

/** Tool tessellations, finest first: UV sphere segments x rings. Each step is
 * roughly half the triangles of the one before; the driver steps down when
 * frames run long. */
export const TOOL_LEVELS: ReadonlyArray<readonly [number, number]> = [
  [56, 32],
  [40, 24],
  [28, 16],
  [20, 12],
];

export interface CpuBooleanFrame {
  positions: Float32Array;
  indices: Uint32Array;
  /** 1 per triangle that comes from the tool, 0 from the part. */
  tool: Uint8Array;
  /** Crater's own time for the Boolean, measured in the worker. */
  ms: number;
}

let keys = 0;

/** A closed cutter mesh, centred on the tool's origin. */
export interface CutterMesh {
  positions: Float32Array;
  indices: Uint32Array;
}

/** `positions` centred on their box and scaled so the longest half extent is `radius`. */
export function fitCutter(positions: Float32Array, indices: Uint32Array, radius: number): CutterMesh {
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < positions.length; i++) {
    lo[i % 3] = Math.min(lo[i % 3], positions[i]);
    hi[i % 3] = Math.max(hi[i % 3], positions[i]);
  }
  const c = lo.map((v, k) => (v + hi[k]) / 2);
  const s = radius / (Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2 || 1);
  const out = new Float32Array(positions.length);
  for (let i = 0; i < positions.length; i++) out[i] = (positions[i] - c[i % 3]) * s;
  return { positions: out, indices: indices.slice() };
}

/** A part, a tool (a sphere, or any closed cutter mesh) and the CPU Boolean between them, in the worker. */
export class CpuBoolean {
  level = 0;
  private constructor(
    private key: string,
    private radius: number,
    /** A mesh cutter has one tessellation: setLevel keeps it. */
    readonly fixed: boolean,
  ) {}

  /** Registers the part (a baked mesh, in the plate's model space) and the tool. */
  static async open(meshName: string, meshBase: string, radius: number, level = 0, cutter?: CutterMesh): Promise<CpuBoolean> {
    await useMesh(meshName, meshBase);
    const boolean = new CpuBoolean(`cpu-boolean-${keys++}`, radius, !!cutter);
    boolean.level = cutter ? 0 : Math.min(level, TOOL_LEVELS.length - 1);
    const [segments, rings] = TOOL_LEVELS[boolean.level];
    const tool = cutter ? { positions: cutter.positions.slice(), indices: cutter.indices.slice() } : undefined;
    await crater().call({ op: 'boolean-cpu-open', key: boolean.key, name: meshName, radius, segments, rings, cutter: tool });
    return boolean;
  }

  /** The Boolean of the part and the tool centred at `tool`. Rejects with the
   * library's error when the extraction fails; the caller skips that frame. */
  async compute(operation: BooleanOp, tool: Vec3): Promise<CpuBooleanFrame> {
    const reply = await crater().call<{ positions: Float32Array; indices: Uint32Array; tool: Uint8Array }>({
      op: 'boolean-cpu',
      key: this.key,
      operation,
      tool,
    });
    return { ...reply.value, ms: reply.ms };
  }

  /** Re-tessellates the tool at `level` (0 = finest). */
  async setLevel(level: number): Promise<void> {
    if (this.fixed) return;
    this.level = Math.max(0, Math.min(level, TOOL_LEVELS.length - 1));
    const [segments, rings] = TOOL_LEVELS[this.level];
    await crater().call({ op: 'boolean-cpu-tool', key: this.key, radius: this.radius, segments, rings });
  }

  get triangles(): number {
    const [segments, rings] = TOOL_LEVELS[this.level];
    return 2 * segments * (rings - 1);
  }
}

const TOOL_TONE = 0.22;

/** The CPU Boolean's result as a plaster surface in the plate, the tool's own
 * faces a shade darker. Also maps the pointer to a tool position. */
export class CpuBooleanSurface {
  private surface: LiveSurface;
  private restore: () => void;
  private tone = new Float32Array(0);
  constructor(private plate: Plate, model: import('three').Group) {
    this.surface = new LiveSurface(plate, model, { region: true });
    this.restore = takeOver(plate);
  }

  draw(frame: CpuBooleanFrame) {
    const faces = frame.indices.length / 3;
    if (this.tone.length !== faces) this.tone = new Float32Array(faces);
    for (let f = 0; f < faces; f++) this.tone[f] = frame.tool[f] ? TOOL_TONE : 1;
    this.surface.setFaces(frame.positions, frame.indices, { region: this.tone });
  }

  /** The pointer on the plane through the model's origin that faces the
   * camera, in the model's space. */
  toolFromPointer(p: PointerInput, model: import('three').Object3D): Vec3 {
    const camera = this.plate.view;
    camera.updateMatrixWorld();
    model.updateWorldMatrix(true, false);
    const origin = new Vector3().setFromMatrixPosition(model.matrixWorld);
    const normal = camera.getWorldDirection(new Vector3());
    const ray = new Vector3(p.x, p.y, 0.5).unproject(camera).sub(camera.position).normalize();
    const denom = ray.dot(normal);
    const along = denom === 0 ? 1 : origin.clone().sub(camera.position).dot(normal) / denom;
    const world = camera.position.clone().add(ray.multiplyScalar(along));
    const local = model.worldToLocal(world);
    return [local.x, local.y, local.z];
  }

  dispose() {
    this.surface.dispose();
    this.restore();
  }
}

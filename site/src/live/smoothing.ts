// Smoothing, live: a vase roughened by deterministic noise is prepared once,
// and every frame Crater smooths it again from that noisy source. Its
// options: the passes (MeshSmoothingOptions::iterations, sweeping 1 → 40 → 1;
// many passes over the whole mesh are where prepared smoothing shines) and
// the roughness of the noisy source, which re-prepares the smoothing.
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import { LiveSurface, rng, takeOver } from './kit';
import { vertexNormals } from './models/geometry';
import { useMesh } from './models';

let nextView = 0;

// CPU smoothing pins boundary, non-manifold and misoriented edges. The GPU
// moves every referenced vertex, so each edge must occur once each way.
function freeTopology(indices: Uint32Array, vertices: number): boolean {
  if (!vertices || vertices > 4_000_000 || !indices.length || indices.length % 3) return false;
  const edges = new Map<number, number>();
  for (let i = 0; i < indices.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      const a = indices[i + k], b = indices[i + (k + 1) % 3];
      if (a === b || a >= vertices || b >= vertices) return false;
      const key = Math.min(a, b) * vertices + Math.max(a, b);
      const sign = a < b ? 1 : -1;
      const prior = edges.get(key);
      if (prior === undefined) edges.set(key, sign);
      else if (prior === -sign) edges.set(key, 0);
      else return false;
    }
  }
  for (const balance of edges.values()) if (balance !== 0) return false;
  return true;
}

// CPU also pins the vertices of degenerate triangles. Check the actual
// noisy f32 input, with a small safety margin on Crater's relative area test.
function regularFaces(p: Float32Array, indices: Uint32Array): boolean {
  for (const v of p) if (!(Math.abs(v) <= 1e20)) return false;
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i] * 3, b = indices[i + 1] * 3, c = indices[i + 2] * 3;
    const x = p[b] - p[a], y = p[b + 1] - p[a + 1], z = p[b + 2] - p[a + 2];
    const u = p[c] - p[a], v = p[c + 1] - p[a + 1], w = p[c + 2] - p[a + 2];
    const nx = y * w - z * v, ny = z * u - x * w, nz = x * v - y * u;
    const longest2 = Math.max(x * x + y * y + z * z, u * u + v * v + w * w,
      (u - x) ** 2 + (v - y) ** 2 + (w - z) ** 2);
    if (!(nx * nx + ny * ny + nz * nz > 1.000001e-12 * longest2 * longest2)) return false;
  }
  return true;
}

export function smoothingDriver(meshName = 'vase', maxPasses = 40): LiveDriver {
  const id = ++nextView;
  let surface: LiveSurface | undefined;
  let indices: Uint32Array = new Uint32Array(0);
  let restore = () => {};
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  let passes = 0;
  let vertices = 0;
  let source: Float32Array = new Float32Array(0);
  let normals: Float32Array = new Float32Array(0);
  let noise: Float32Array = new Float32Array(0);
  let roughness = -1;
  let noisy: Float32Array = new Float32Array(0);
  let cpuInput: Float32Array | undefined;
  let gpuInput: Float32Array | undefined;
  let gpuUsed = false;
  let closed = false;
  let eligible = false;

  /** A new array on each noise change keeps each lane's preparation distinct. */
  function roughen(amount: number): Float32Array {
    if (Math.abs(amount - roughness) <= 1e-6) return noisy;
    roughness = amount;
    noisy = new Float32Array(source.length);
    for (let v = 0; v < noisy.length; v += 3) {
      const d = noise[v / 3] * amount;
      noisy[v] = source[v] + normals[v] * d;
      noisy[v + 1] = source[v + 1] + normals[v + 1] * d;
      noisy[v + 2] = source[v + 2] + normals[v + 2] * d;
    }
    eligible = closed && regularFaces(noisy, indices);
    return noisy;
  }

  return {
    lanes: typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function'
      ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function'
      ? undefined : 'This browser cannot draw the GPU mesh directly.',
    preferred: 'cpu',
    gpuBlocked(params) {
      if (!params.iterations) return 'Set Passes above zero to run GPU smoothing.';
      if (!closed) return 'GPU smoothing needs a closed mesh with consistent winding.';
      roughen(params.roughness as number);
      return eligible ? undefined : 'Change Noise to avoid degenerate triangles on the GPU.';
    },
    budget: 30,
    params: [
      // A range, not a stepper: 41 values are too many pips. The sweep's
      // automatic sweep skips zero, which would drop the active GPU lane.
      { kind: 'range', key: 'iterations', label: 'Passes', hint: 'iterations: Laplacian passes from the noisy source.', min: 0, max: 40, value: 6, step: 1, unit: 'passes', sweep: [1 / 40, 1], period: 10 },
      { kind: 'range', key: 'roughness', label: 'Noise', hint: 'How far the source vertices are pushed along their normals (input).', min: 0.02, max: 0.2, value: 0.12, step: 0.01, period: 17 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const mesh = await useMesh(meshName, ctx.meshBase);
      indices = mesh.indices;
      source = mesh.positions;
      vertices = mesh.positions.length / 3;
      // Roughen along the normals: the same noise every load.
      normals = vertexNormals(mesh.positions, mesh.indices);
      const r = rng(17);
      noise = new Float32Array(vertices);
      for (let v = 0; v < vertices; v++) noise[v] = r() - 0.5;
      roughness = -1;
      closed = ctx.gpu && freeTopology(indices, vertices);
      cpuInput = roughen(0.12);
      await crater().site(meshName, 'setSmoothing', cpuInput);
      surface = new LiveSurface(ctx.plate, ctx.model);
      surface.setIndexed(cpuInput, indices);
      restore = takeOver(ctx.plate);
    },
    async step(_t, lane, _pointer, params) {
      const input = roughen(params.roughness as number);
      passes = Math.min(maxPasses, params.iterations as number);
      if (lane === 'resident' && context) {
        if (!eligible) throw new Error('GPU smoothing cannot preserve these constraints.');
        gpuUsed = true;
        direct ??= new SimplifiedView(context);
        const reply = await direct.present({
          op: 'smooth-resident', name: meshName, sourceId: id, passes, noisy: input === gpuInput ? undefined : input,
        });
        if (!context) return null;
        gpuInput = input;
        if (surface) surface.visible = false;
        return reply.ms;
      }
      direct?.hide();
      if (surface) surface.visible = true;
      if (lane === 'emit') {
        if (!eligible) throw new Error('GPU smoothing cannot preserve these constraints.');
        gpuUsed = true;
        const reply = await crater().gpu<Float32Array>(meshName, 'smooth', id, passes, input === gpuInput ? undefined : input);
        if (reply.value.length !== input.length || !reply.value.every(Number.isFinite)) {
          throw new Error('Invalid GPU smoothing result.');
        }
        gpuInput = input;
        surface?.setIndexed(reply.value, indices);
        return reply.ms;
      }
      let prepared = 0;
      if (input !== cpuInput) {
        prepared = (await crater().site(meshName, 'setSmoothing', input)).ms;
        cpuInput = input;
      }
      const reply = await crater().site<Float32Array>(meshName, 'smooth', passes);
      surface?.setIndexed(reply.value, indices);
      return reply.ms + prepared;
    },
    degrade() {
      if (maxPasses <= 10) return false;
      maxPasses = Math.round(maxPasses / 2);
      return true;
    },
    get triangleCount() { return surface?.triangleCount; },
    status: () => `${passes} passes · ${vertices.toLocaleString('en-US')} vertices`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      if (gpuUsed) void crater().call({ op: 'smoothing-close', name: meshName, id });
      gpuUsed = false;
      gpuInput = undefined;
      surface?.dispose();
      surface = undefined;
      restore();
    },
  };
}

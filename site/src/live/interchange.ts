// Interchange, live every frame: a file format has no picture of its own, so
// the preview is a round trip. The part ripples; every frame Crater exports
// it to a file's bytes in the chosen format, imports those bytes again
// (format detected), and the mesh that comes back is what is drawn. Around
// its foot stand the file's first bytes, one ink tick each, as tall as the
// byte's value. The readout gives the file size, what came back, and whether
// every triangle corner returned bit for bit. Options: the format, and how
// far the part ripples.
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import { fmt } from './filters';
import { LiveLines, LiveSurface, takeOver } from './kit';
import { useMesh } from './models';
import { vertexNormals } from './models/geometry';

interface Imported {
  positions: Float32Array;
  indices: Uint32Array;
  format: string;
  sourcePositions: number;
  sourceFaces: number;
  boundaryEdges: number;
  warnings: number;
}

const FORMATS = [
  { value: 'obj', label: 'OBJ' },
  { value: 'ply-ascii', label: 'PLY, ASCII' },
  { value: 'ply-binary', label: 'PLY, binary' },
  { value: 'stl-ascii', label: 'STL, ASCII' },
  { value: 'stl-binary', label: 'STL, binary' },
  { value: 'native', label: 'Native' },
];
const nameOf = (format: string) => FORMATS.find((f) => f.value === format)?.label ?? format;

/** Bytes of the file drawn around the foot. */
const SHOWN = 192;

/** True when both meshes have the same triangles with bit-identical corner positions, in order. */
function sameCorners(a: Float32Array, ai: Uint32Array, b: Float32Array, bi: Uint32Array): boolean {
  if (ai.length !== bi.length) return false;
  for (let i = 0; i < ai.length; i++) {
    const p = ai[i] * 3;
    const q = bi[i] * 3;
    if (!Object.is(a[p], b[q]) || !Object.is(a[p + 1], b[q + 1]) || !Object.is(a[p + 2], b[q + 2])) return false;
  }
  return true;
}

export function interchangeDriver(meshName = 'nut'): LiveDriver {
  let surface: LiveSurface | undefined;
  let crown: LiveLines | undefined;
  let restore = () => {};
  let rest: Float32Array = new Float32Array(0);
  let normals: Float32Array = new Float32Array(0);
  let indices: Uint32Array = new Uint32Array(0);
  let floor = -1;
  let reach = 1;
  let format = 'ply-binary';
  let bytes = 0;
  let back: { format: string; vertices: number; triangles: number } | null = null;
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  const canDraw = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let lossless = false;

  function ripple(t: number, amplitude: number): Float32Array {
    const out = new Float32Array(rest.length);
    for (let v = 0; v < rest.length; v += 3) {
      const d = amplitude * Math.sin(4 * rest[v + 1] + 1.6 * t + 2 * rest[v]);
      out[v] = rest[v] + normals[v] * d;
      out[v + 1] = rest[v + 1] + normals[v + 1] * d;
      out[v + 2] = rest[v + 2] + normals[v + 2] * d;
    }
    return out;
  }

  /** The file's first bytes as ticks on a ring around the foot: height is the byte's value. */
  function ticks(file: Uint8Array): Float32Array {
    const n = Math.min(SHOWN, file.length);
    const out = new Float32Array(n * 6);
    for (let i = 0; i < n; i++) {
      const a = (i / SHOWN) * Math.PI * 2;
      const x = Math.cos(a) * reach;
      const z = Math.sin(a) * reach;
      out.set([x, floor, z, x, floor + 0.02 + (file[i] / 255) * 0.2, z], i * 6);
    }
    return out;
  }

  return {
    lanes: canDraw ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canDraw ? undefined : 'This browser cannot draw the GPU result directly.',
    gpuBlocked: (params) => params.format === 'ply-binary' ? undefined : 'Select binary PLY for GPU modes.',
    preferred: 'cpu',
    budget: 40,
    params: [
      { kind: 'choice', key: 'format', label: 'Format', hint: 'MeshFileFormat of the export: OBJ, PLY and STL as text or binary, or the native container. The import detects it from the bytes.', options: FORMATS, value: 'ply-binary' },
      { kind: 'range', key: 'amplitude', label: 'Ripple', hint: 'How far the part ripples, so every frame writes a different file.', min: 0, max: 0.08, value: 0.03, step: 0.002, digits: 3, period: 13 },
    ],
    async open(ctx: LiveContext) {
      context = ctx;
      const mesh = await useMesh(meshName, ctx.meshBase);
      rest = mesh.positions;
      indices = mesh.indices;
      normals = vertexNormals(rest, indices);
      floor = Infinity;
      reach = 0;
      for (let v = 0; v < rest.length; v += 3) {
        floor = Math.min(floor, rest[v + 1]);
        reach = Math.max(reach, Math.hypot(rest[v], rest[v + 2]));
      }
      floor -= 0.12;
      reach += 0.12;
      surface = new LiveSurface(ctx.plate, ctx.model);
      crown = new LiveLines(ctx.model, 0.9, 'helper');
      restore = takeOver(ctx.plate);
    },
    async step(t, lane, _pointer, params) {
      format = params.format as string;
      const sent = ripple(t, params.amplitude as number);
      if (lane === 'resident') {
        if (!context) return null;
        direct ??= new SimplifiedView(context);
        const reply = await direct.present<Omit<Imported, 'positions' | 'indices'> & { bytes: number; lossless: boolean }>({
          op: 'ply-resident', name: meshName, positions: sent, format, floor, reach,
        });
        if (!context) return null;
        if (surface) surface.visible = false;
        if (crown) crown.visible = false;
        const result = reply.value;
        back = { format: result.format, vertices: result.sourcePositions, triangles: result.sourceFaces };
        bytes = result.bytes;
        lossless = result.lossless;
        return reply.ms;
      }
      const file = lane === 'cpu'
        ? await crater().siteFn<Uint8Array>('exportMesh', sent, indices, format)
        : await crater().call<Uint8Array>({ op: 'ply-emit', positions: sent, indices, format });
      bytes = file.value.length;
      crown?.setSegments(ticks(file.value));
      const reply = await crater().siteFn<Imported>('importMesh', file.value);
      if (!context) return null;
      direct?.hide();
      if (surface) surface.visible = true;
      if (crown) crown.visible = true;
      const { positions, indices: faces } = reply.value;
      back = { format: reply.value.format, vertices: positions.length / 3, triangles: faces.length / 3 };
      lossless = sameCorners(sent, indices, positions, faces);
      // Smooth where the file kept shared vertices; an STL comes back as a triangle soup, so it draws faceted.
      surface?.setIndexed(positions, faces);
      return file.ms + reply.ms;
    },
    status: () => {
      if (!back) return '';
      const detected = back.format === format ? '' : ` (read as ${nameOf(back.format)})`;
      return `${nameOf(format)}${detected} · ${fmt(bytes)} bytes · back: ${fmt(back.triangles)} triangles on ${fmt(back.vertices)} vertices · ${
        lossless ? 'every corner bit-identical' : 'corners differ'
      }`;
    },
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      surface?.dispose();
      crown?.dispose();
      restore();
    },
  };
}

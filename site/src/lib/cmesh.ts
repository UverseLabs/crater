// Loader for `.cmesh` files written by scripts/pack-meshes.mjs.
import { MeshoptDecoder } from 'meshoptimizer/decoder';
import {
  BufferAttribute,
  BufferGeometry,
  InterleavedBuffer,
  InterleavedBufferAttribute,
  Sphere,
  Vector3,
} from 'three';

interface Chunk { offset: number; byteLength: number }
interface AttrHeader extends Chunk { name: string; type: string; components: number; stride: number }
interface Header {
  name: string;
  facts: Record<string, string | number>;
  vertexCount: number;
  indexCount: number;
  position?: { center: number[]; half: number };
  attributes: AttrHeader[];
  indices?: Chunk;
  lines?: { pointCount: number; indexCount: number; points: Chunk; pairs: Chunk };
  grid?: Chunk & { size: number; lo: number; hi: number; extent: number };
}

export interface CMesh {
  name: string;
  facts: Record<string, string | number>;
  geometry?: BufferGeometry;
  lines?: BufferGeometry;
  /** Distance plate: signed distances on a square grid, metres per texel. */
  grid?: { size: number; values: Float32Array; extent: number; lo: number; hi: number };
  /** Centre and scale that map the quantized positions back to model units. */
  center: Vector3;
  scale: number;
}

const cache = new Map<string, Promise<CMesh>>();

export function loadCMesh(url: string): Promise<CMesh> {
  let pending = cache.get(url);
  if (!pending) {
    pending = fetchAndDecode(url);
    cache.set(url, pending);
  }
  return pending;
}

async function fetchAndDecode(url: string): Promise<CMesh> {
  const [response] = await Promise.all([fetch(url), MeshoptDecoder.ready]);
  if (!response.ok) throw new Error(`Could not load ${url}: HTTP ${response.status}`);
  const buffer = await response.arrayBuffer();
  const view = new DataView(buffer);
  const magic = String.fromCharCode(...new Uint8Array(buffer, 0, 4));
  if (magic !== 'CMH1') throw new Error(`${url} is not a Crater mesh file`);
  const headerLength = view.getUint32(4, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, headerLength))) as Header;
  const base = 8 + headerLength;
  const slice = (c: Chunk) => new Uint8Array(buffer, base + c.offset, c.byteLength);

  const center = new Vector3(...((header.position?.center ?? [0, 0, 0]) as [number, number, number]));
  const scale = header.position?.half ?? 1;
  const result: CMesh = { name: header.name, facts: header.facts, center, scale };

  if (header.grid) {
    const { size, lo, hi, extent } = header.grid;
    const raw = new Uint8Array(size * size * 4);
    MeshoptDecoder.decodeVertexBuffer(raw, size * size, 4, slice(header.grid));
    const u16 = new Uint16Array(raw.buffer);
    const values = new Float32Array(size * size);
    for (let i = 0; i < values.length; i++) values[i] = lo + (u16[i * 2] / 65535) * (hi - lo);
    result.grid = { size, values, extent, lo, hi };
    return result;
  }

  const count = header.vertexCount;
  const geometry = new BufferGeometry();
  for (const attr of header.attributes) {
    const raw = new Uint8Array(count * attr.stride);
    MeshoptDecoder.decodeVertexBuffer(raw, count, attr.stride, slice(attr));
    const name = attr.name === 'ao' ? 'aoValue' : attr.name;
    if (attr.type === 'snorm16') {
      const data = new Int16Array(raw.buffer);
      const interleaved = new InterleavedBuffer(data, 4);
      geometry.setAttribute(name, new InterleavedBufferAttribute(interleaved, 3, 0, true));
    } else if (attr.type === 'snorm8') {
      const data = new Int8Array(raw.buffer);
      geometry.setAttribute(name, new InterleavedBufferAttribute(new InterleavedBuffer(data, 4), 3, 0, true));
    } else if (attr.type === 'unorm8') {
      geometry.setAttribute(name, new InterleavedBufferAttribute(new InterleavedBuffer(raw, 4), 1, 0, true));
    } else if (attr.type === 'unorm16') {
      const data = new Uint16Array(raw.buffer);
      geometry.setAttribute(name, new InterleavedBufferAttribute(new InterleavedBuffer(data, 2), 1, 0, true));
    }
  }
  if (header.indices) {
    const indices = new Uint32Array(header.indexCount);
    MeshoptDecoder.decodeIndexBuffer(new Uint8Array(indices.buffer), header.indexCount, 4, slice(header.indices));
    geometry.setIndex(new BufferAttribute(indices, 1));
  }
  // Quantized positions live in [-1, 1]; the scene scales them back.
  geometry.boundingSphere = new Sphere(new Vector3(), Math.sqrt(3));
  result.geometry = geometry;

  if (header.lines) {
    const { pointCount, indexCount } = header.lines;
    const raw = new Uint8Array(pointCount * 8);
    MeshoptDecoder.decodeVertexBuffer(raw, pointCount, 8, slice(header.lines.points));
    const pairs = new Uint32Array(indexCount);
    MeshoptDecoder.decodeIndexSequence(new Uint8Array(pairs.buffer), indexCount, 4, slice(header.lines.pairs));
    const lines = new BufferGeometry();
    lines.setAttribute(
      'position',
      new InterleavedBufferAttribute(new InterleavedBuffer(new Int16Array(raw.buffer), 4), 3, 0, true),
    );
    lines.setIndex(new BufferAttribute(pairs, 1));
    lines.boundingSphere = new Sphere(new Vector3(), Math.sqrt(3));
    result.lines = lines;
  }
  return result;
}

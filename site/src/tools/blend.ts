// Reads the meshes of a Blender file (2.5 to 5.x) in the browser.
//
// A .blend is a dump of Blender's memory: blocks of C structs, and at the end
// the "DNA", a description of every struct. So fields are looked up by name,
// and one reader works across versions. Modifiers are code inside Blender and
// are not part of the file: the mesh comes out as it is in edit mode.
import { Euler, Matrix4, Quaternion, Vector3, type EulerOrder } from 'three';
import { transformed, triangulate } from './mesh';
import type { MeshData } from './types';

interface Field { type: string; pointer: boolean; at: number; length: number }
interface Struct { name: string; size: number; fields: Map<string, Field> }
/** `data`: what the blocks after an ID (an object, a mesh…) hold for it, by address. */
interface Block { code: string; struct: Struct; count: number; at: number; size: number; data: Map<bigint, Block> }
export interface BlendObject { name: string; mesh: MeshData }

const OB_MESH = 1;
const ORDERS: EulerOrder[] = ['XYZ', 'XZY', 'YXZ', 'YZX', 'ZXY', 'ZYX'];

class Blend {
  readonly view: DataView;
  readonly blocks: Block[] = [];
  /** Every struct by its type name, also those that only live inside others. */
  readonly all: Map<string, Struct>;
  private ids = new Map<bigint, Block>();
  /** Addresses are only unique within one ID, so its data is looked up there. */
  private scope = new Map<bigint, Block>();
  private pointer = 8;
  private little = true;

  constructor(readonly bytes: Uint8Array) {
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const text = (from: number, to: number) => String.fromCharCode(...bytes.subarray(from, to));
    // Blender 5 writes "BLENDER17-01v0500", older ones "BLENDER-v306".
    const wide = /^\d\d$/.test(text(7, 9));
    let at = wide ? Number(text(7, 9)) : 12;
    if (!wide) this.pointer = text(7, 8) === '_' ? 4 : 8;
    this.little = wide || text(8, 9) === 'v';
    const heads: { code: string; sdna: number; address: bigint; count: number; at: number; size: number }[] = [];
    const head = wide ? 32 : 16 + this.pointer;
    while (at + head <= bytes.length) {
      const code = text(at, at + 4).replace(/\0+$/, '');
      const [size, sdna, address, count] = wide
        ? [Number(this.view.getBigInt64(at + 16, true)), this.int(at + 4), this.address(at + 8), Number(this.view.getBigInt64(at + 24, true))]
        : [this.int(at + 4), this.int(at + 8 + this.pointer), this.address(at + 8), this.int(at + 12 + this.pointer)];
      at += head;
      if (code === 'ENDB') break;
      if (size < 0 || at + size > bytes.length) throw new Error('truncated');
      heads.push({ code, sdna, address, count, at, size });
      at += size;
    }
    const dna = heads.find((h) => h.code === 'DNA1');
    if (!dna) throw new Error('format');
    const structs = this.dna(dna.at);
    this.all = new Map(structs.map((s) => [s.name, s]));
    let data = new Map<bigint, Block>();
    for (const h of heads) {
      const struct = structs[h.sdna];
      if (!struct) continue;
      if (h.code !== 'DATA') data = new Map();
      const block = { code: h.code, struct, count: h.count, at: h.at, size: h.size, data };
      this.blocks.push(block);
      (h.code === 'DATA' ? data : this.ids).set(h.address, block);
    }
  }

  private dna(start: number): Struct[] {
    let at = start + 4; // SDNA
    const strings = () => {
      const n = this.int(at + 4);
      at += 8;
      const list: string[] = [];
      for (let i = 0; i < n; i++) {
        const from = at;
        while (this.bytes[at]) at++;
        list.push(String.fromCharCode(...this.bytes.subarray(from, at++)));
      }
      at = start + Math.ceil((at - start) / 4) * 4;
      return list;
    };
    const names = strings();
    const types = strings();
    at += 4; // TLEN
    const lengths = types.map((_, i) => this.view.getUint16(at + i * 2, this.little));
    at = start + Math.ceil((at + types.length * 2 - start) / 4) * 4 + 4; // STRC
    const structs: Struct[] = [];
    const count = this.int(at);
    at += 4;
    for (let s = 0; s < count; s++) {
      const type = this.view.getUint16(at, this.little);
      const n = this.view.getUint16(at + 2, this.little);
      at += 4;
      const fields = new Map<string, Field>();
      let offset = 0;
      for (let f = 0; f < n; f++, at += 4) {
        const t = this.view.getUint16(at, this.little);
        const full = names[this.view.getUint16(at + 2, this.little)];
        const pointer = full[0] === '*' || full[0] === '(';
        const length = [...full.matchAll(/\[(\d+)\]/g)].reduce((a, m) => a * Number(m[1]), 1);
        fields.set(full.replace(/[*()]|\[\d+\]/g, ''), { type: types[t], pointer, at: offset, length });
        offset += (pointer ? this.pointer : lengths[t]) * length;
      }
      structs.push({ name: types[type], size: lengths[type], fields });
    }
    return structs;
  }

  int = (at: number) => this.view.getInt32(at, this.little);
  float = (at: number) => this.view.getFloat32(at, this.little);
  private address = (at: number) => (this.pointer === 8 ? this.view.getBigUint64(at, this.little) : BigInt(this.view.getUint32(at, this.little)));

  /** Where a field of the struct at `at` starts. */
  field(struct: Struct, at: number, name: string): number | undefined {
    const f = struct.fields.get(name);
    return f && at + f.at;
  }
  number(struct: Struct, at: number, name: string): number | undefined {
    const f = struct.fields.get(name);
    if (!f) return undefined;
    const p = at + f.at;
    if (f.type === 'float') return this.float(p);
    if (f.type === 'short') return this.view.getInt16(p, this.little);
    if (f.type === 'ushort') return this.view.getUint16(p, this.little);
    if (/^(char|uchar|int8_t)$/.test(f.type)) return this.view.getInt8(p);
    if (/^u?int64_t$/.test(f.type)) return Number(this.view.getBigInt64(p, this.little));
    return this.int(p);
  }
  floats(struct: Struct, at: number, name: string, fallback: number[]): number[] {
    const p = this.field(struct, at, name);
    return p === undefined ? fallback : fallback.map((_, i) => this.float(p + i * 4));
  }
  follow(struct: Struct, at: number, name: string): Block | undefined {
    const p = this.field(struct, at, name);
    if (p === undefined) return undefined;
    const address = this.address(p);
    return address ? this.scope.get(address) ?? this.ids.get(address) : undefined;
  }
  /** The blocks that belong to this ID come first from here on. */
  enter(id: Block) {
    this.scope = id.data;
  }
  string(at: number, limit = 1024): string {
    let end = at;
    while (this.bytes[end] && end - at < limit) end++;
    return new TextDecoder().decode(this.bytes.subarray(at, end));
  }
}

/** The data of one named layer of a mesh, from any of the places Blender has kept it. */
function layer(b: Blend, mesh: Block, domain: 'vdata' | 'ldata' | 'pdata', name: string): number | undefined {
  // Blender 5: Mesh.attribute_storage → Attribute → AttributeArray.
  const storage = mesh.struct.fields.get('attribute_storage');
  if (storage) {
    const outer = b.all.get(storage.type)!;
    const at = mesh.at + storage.at;
    const list = b.follow(outer, at, 'dna_attributes');
    const n = b.number(outer, at, 'dna_attributes_num') ?? 0;
    for (let i = 0; list && i < n; i++) {
      const p = list.at + i * list.struct.size;
      const label = b.follow(list.struct, p, 'name');
      if (!label || b.string(label.at) !== name) continue;
      const array = b.follow(list.struct, p, 'data');
      const data = array && b.follow(array.struct, array.at, 'data');
      if (data) return data.at;
    }
  }
  // Before that: CustomData layers.
  const custom = mesh.struct.fields.get(domain);
  if (!custom) return undefined;
  const outer = b.all.get(custom.type)!;
  const at = mesh.at + custom.at;
  const layers = b.follow(outer, at, 'layers');
  for (let i = 0; layers && i < (b.number(outer, at, 'totlayer') ?? 0); i++) {
    const p = layers.at + i * layers.struct.size;
    if (b.string(b.field(layers.struct, p, 'name')!, 68) === name) return b.follow(layers.struct, p, 'data')?.at;
  }
  return undefined;
}

function readMesh(b: Blend, mesh: Block): MeshData | undefined {
  b.enter(mesh);
  const get = (...names: string[]) => names.map((n) => b.number(mesh.struct, mesh.at, n)).find((v) => v !== undefined) ?? 0;
  const verts = get('totvert', 'verts_num');
  const corners = get('totloop', 'corners_num');
  const faces = get('totpoly', 'faces_num');
  const positions = new Float32Array(verts * 3);
  const direct = layer(b, mesh, 'vdata', 'position');
  const old = b.follow(mesh.struct, mesh.at, 'mvert');
  if (direct !== undefined) for (let i = 0; i < positions.length; i++) positions[i] = b.float(direct + i * 4);
  else if (old) {
    const co = old.struct.fields.get('co')!.at;
    for (let v = 0; v < verts; v++) for (let k = 0; k < 3; k++) positions[v * 3 + k] = b.float(old.at + v * old.struct.size + co + k * 4);
  } else return undefined;

  const corner = new Uint32Array(corners);
  const flat = layer(b, mesh, 'ldata', '.corner_vert');
  const loops = b.follow(mesh.struct, mesh.at, 'mloop');
  if (flat !== undefined) for (let i = 0; i < corners; i++) corner[i] = b.int(flat + i * 4);
  else if (loops) {
    const v = loops.struct.fields.get('v')!.at;
    for (let i = 0; i < corners; i++) corner[i] = b.int(loops.at + i * loops.struct.size + v);
  } else return undefined;

  const starts = new Uint32Array(faces + 1);
  const offsets = b.follow(mesh.struct, mesh.at, 'poly_offset_indices') ?? b.follow(mesh.struct, mesh.at, 'face_offset_indices');
  const polys = b.follow(mesh.struct, mesh.at, 'mpoly');
  starts[faces] = corners;
  if (offsets) for (let f = 0; f <= faces; f++) starts[f] = b.int(offsets.at + f * 4);
  else if (polys) {
    const s = polys.struct.fields.get('loopstart')!.at;
    for (let f = 0; f < faces; f++) starts[f] = b.int(polys.at + f * polys.struct.size + s);
  } else return undefined;
  for (const v of corner) if (v >= verts) throw new Error('format');
  return { positions, indices: triangulate(positions, corner, starts) };
}

function placeOf(b: Blend, object: Block, depth = 0): Matrix4 {
  b.enter(object);
  const at = (name: string, fallback: number[]) => b.floats(object.struct, object.at, name, fallback);
  const add = (a: number[], c: number[]) => new Vector3(a[0] + c[0], a[1] + c[1], a[2] + c[2]);
  const mode = b.number(object.struct, object.at, 'rotmode') ?? 1;
  const turn = new Quaternion();
  const extra = new Quaternion();
  if (mode === 0) {
    const [q, d] = [at('quat', [1, 0, 0, 0]), at('dquat', [1, 0, 0, 0])];
    turn.set(q[1], q[2], q[3], q[0]).normalize();
    extra.set(d[1], d[2], d[3], d[0]).normalize();
  } else if (mode === -1) {
    turn.setFromAxisAngle(new Vector3(...at('rotAxis', [0, 1, 0])).normalize(), at('rotAngle', [0])[0]);
    extra.setFromAxisAngle(new Vector3(...at('drotAxis', [0, 1, 0])).normalize(), at('drotAngle', [0])[0]);
  } else {
    // Blender's XYZ turns around X first; three names the same order from the other side.
    const order = [...ORDERS[mode - 1] ?? 'XYZ'].reverse().join('') as EulerOrder;
    const [r, d] = [at('rot', [0, 0, 0]), at('drot', [0, 0, 0])];
    turn.setFromEuler(new Euler(r[0], r[1], r[2], order));
    extra.setFromEuler(new Euler(d[0], d[1], d[2], order));
  }
  const [size, delta] = [at('size', [1, 1, 1]), at('dscale', [1, 1, 1])];
  const own = new Matrix4().compose(add(at('loc', [0, 0, 0]), at('dloc', [0, 0, 0])), extra.multiply(turn), new Vector3(size[0] * delta[0], size[1] * delta[1], size[2] * delta[2]));
  const parent = b.follow(object.struct, object.at, 'parent');
  if (!parent || depth > 64) return own;
  return placeOf(b, parent, depth + 1).multiply(new Matrix4().fromArray(at('parentinv', new Matrix4().toArray()))).multiply(own);
}

/** Blender packs files with gzip (up to 2.93) or in Zstandard frames. */
async function unpacked(bytes: Uint8Array): Promise<Uint8Array> {
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) return new Uint8Array(await new Response(new Blob([bytes as BlobPart]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
  if (bytes[0] !== 0x28 || bytes[1] !== 0xb5) return bytes;
  const { ZSTDDecoder } = await import('three/examples/jsm/libs/zstddec.module.js');
  const decoder = new ZSTDDecoder();
  await decoder.init();
  // The seek table at the end lists the packed and full size of every frame.
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const end = bytes.length;
  if (view.getUint32(end - 4, true) !== 0x8f92eab1) return decoder.decode(bytes);
  const frames = view.getUint32(end - 9, true);
  const entry = view.getUint8(end - 5) & 0x80 ? 12 : 8;
  const table = end - 9 - frames * entry;
  const sizes = Array.from({ length: frames }, (_, i) => [view.getUint32(table + i * entry, true), view.getUint32(table + i * entry + 4, true)]);
  const out = new Uint8Array(sizes.reduce((n, s) => n + s[1], 0));
  let [from, to] = [0, 0];
  for (const [packed, full] of sizes) {
    out.set(decoder.decode(bytes.subarray(from, from + packed), full), to);
    from += packed;
    to += full;
  }
  return out;
}

export async function readBlend(packed: Uint8Array): Promise<{ objects: BlendObject[]; modifiers: number; skipped: number }> {
  const bytes = await unpacked(packed);
  if (String.fromCharCode(...bytes.subarray(0, 7)) !== 'BLENDER') throw new Error('format');
  const b = new Blend(bytes);
  const objects: BlendObject[] = [];
  let [modifiers, skipped] = [0, 0];
  for (const object of b.blocks) {
    if (object.code !== 'OB' || object.struct.name !== 'Object') continue;
    b.enter(object);
    const type = b.number(object.struct, object.at, 'type');
    // Curves, texts and metaballs become meshes only inside Blender.
    if (type !== OB_MESH) {
      if (type && type >= 2 && type <= 5) skipped++;
      continue;
    }
    const data = b.follow(object.struct, object.at, 'data');
    const mesh = data?.struct.name === 'Mesh' ? readMesh(b, data) : undefined;
    if (!mesh?.indices.length) continue;
    b.enter(object);
    // A ListBase starts with the pointer to its first entry.
    if (b.follow(object.struct, object.at, 'modifiers')) modifiers++;
    const id = b.all.get(object.struct.fields.get('id')!.type)!;
    const name = b.string(b.field(id, object.at, 'name')!, 258).slice(2);
    objects.push({ name, mesh: transformed(mesh, placeOf(b, object).elements) });
  }
  return { objects, modifiers, skipped };
}

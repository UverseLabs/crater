// Reading and writing model files, in the page. STL, OBJ and PLY go through
// Crater; GLB through three's glTF classes, loaded when first needed.
import { loadModelAsset, modelEntry } from '../models';
import { engine } from './engine';
import { layDown, merged, standUp, transformed } from './mesh';
import type { MeshData } from './types';

export const ACCEPT = '.stl,.obj,.ply,.glb,.gltf';
export const FILE_LIMIT = 256 * 1024 * 1024;

export interface NamedMesh {
  name: string;
  mesh: MeshData;
}

export const FORMATS = [
  { id: 'stl', label: 'STL', tip: '3D printing. Triangles only.' },
  { id: 'obj', label: 'OBJ', tip: 'Most 3D programs.' },
  { id: 'ply', label: 'PLY', tip: 'Scans and research. Compact and connected.' },
  { id: 'glb', label: 'GLB', tip: 'Web, games and AR.' },
] as const;
export type Format = (typeof FORMATS)[number]['id'];

export const stem = (file: string) => file.replace(/(-crater)?\.[^.]+$/, '') || 'model';

export async function readFile(file: File): Promise<NamedMesh[]> {
  if (file.size > FILE_LIMIT) throw new Error('limit');
  const extension = file.name.split('.').pop()!.toLowerCase();
  if (extension === 'glb' || extension === 'gltf') return readGltf(file);
  const { value } = await engine.call('open', { bytes: new Uint8Array(await file.arrayBuffer()) });
  if (!value.indices.length) throw new Error('This file has no triangles.');
  const mesh = { positions: value.positions, indices: value.indices };
  return [{ name: stem(file.name), mesh: value.format.startsWith('obj') ? standUp(mesh) : mesh }];
}

async function readGltf(file: File): Promise<NamedMesh[]> {
  const { GLTFLoader } = await import('three/examples/jsm/loaders/GLTFLoader.js');
  const { MeshoptDecoder } = await import('meshoptimizer/decoder');
  const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  const { scene } = await loader.parseAsync(await file.arrayBuffer(), '');
  scene.updateMatrixWorld(true);
  const found: { name: string; mesh: MeshData }[] = [];
  scene.traverse((node) => {
    const mesh = node as import('three').Mesh;
    if (!mesh.isMesh) return;
    const at = mesh.geometry.getAttribute('position');
    const positions = new Float32Array(at.count * 3);
    for (let i = 0; i < at.count; i++) positions.set([at.getX(i), at.getY(i), at.getZ(i)], i * 3);
    const index = mesh.geometry.index;
    const indices = index ? Uint32Array.from(index.array) : Uint32Array.from({ length: at.count }, (_, i) => i);
    if (indices.length) found.push({ name: mesh.name || stem(file.name), mesh: standUp(transformed({ positions, indices }, mesh.matrixWorld.elements)) });
  });
  if (!found.length) throw new Error('This file has no triangles.');
  return Promise.all(found.map(async (f) => ({ name: f.name, mesh: (await engine.call('weld', { mesh: f.mesh })).value })));
}

export async function writeFile(parts: NamedMesh[], format: Format): Promise<Uint8Array> {
  if (format === 'glb') {
    const [{ GLTFExporter }, { BufferAttribute, BufferGeometry, Mesh, MeshStandardMaterial, Scene }] = await Promise.all([import('three/examples/jsm/exporters/GLTFExporter.js'), import('three')]);
    const scene = new Scene();
    const material = new MeshStandardMaterial({ color: '#d4d4d1', roughness: 0.9, metalness: 0 });
    for (const part of parts) {
      const mesh = layDown(part.mesh);
      const geometry = new BufferGeometry();
      geometry.setAttribute('position', new BufferAttribute(mesh.positions, 3));
      geometry.setIndex(new BufferAttribute(mesh.indices, 1));
      const node = new Mesh(geometry, material);
      node.name = part.name;
      scene.add(node);
    }
    return new Uint8Array((await new GLTFExporter().parseAsync(scene, { binary: true })) as ArrayBuffer);
  }
  if (format === 'obj' && parts.length > 1) return groupedObj(parts);
  const whole = parts.length === 1 ? parts[0].mesh : merged(parts.map((p) => p.mesh));
  const mesh = format === 'obj' ? layDown(whole) : whole;
  return (await engine.call('export', { mesh, format: { stl: 'stl-binary', obj: 'obj', ply: 'ply-binary' }[format] })).value.bytes;
}

/** Several objects in one OBJ, each under its own name. */
function groupedObj(parts: NamedMesh[]): Uint8Array {
  const chunks: string[] = ['# Crater, https://crater.uverse.dev\n'];
  let first = 1;
  for (const { name, mesh } of parts) {
    const { positions: p, indices: t } = layDown(mesh);
    const lines = [`o ${name.replace(/\s+/g, '_')}`];
    for (let i = 0; i < p.length; i += 3) lines.push(`v ${p[i]} ${p[i + 1]} ${p[i + 2]}`);
    for (let i = 0; i < t.length; i += 3) lines.push(`f ${t[i] + first} ${t[i + 1] + first} ${t[i + 2] + first}`);
    chunks.push(`${lines.join('\n')}\n`);
    first += p.length / 3;
  }
  return new TextEncoder().encode(chunks.join(''));
}

export function download(bytes: BlobPart, name: string, type = 'application/octet-stream') {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([bytes], { type }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 30_000);
}

/** One of the site’s CC0 models, upright, its longest side 100 units. */
export async function readSample(feature: string): Promise<NamedMesh> {
  const { positions, indices } = await loadModelAsset(feature);
  const mesh = standUp({ positions, indices });
  for (let i = 0; i < mesh.positions.length; i++) mesh.positions[i] *= 50;
  return { name: modelEntry(feature)!.name.replace(/ \d+$/, ''), mesh };
}

/** Files dropped anywhere on the page; `root` carries `is-drop` while they hover. */
export function onDrop(root: HTMLElement, open: (files: File[]) => void) {
  let depth = 0;
  const has = (e: DragEvent) => e.dataTransfer?.types.includes('Files');
  document.addEventListener('dragenter', (e) => {
    if (!has(e)) return;
    depth++;
    root.classList.add('is-drop');
  });
  document.addEventListener('dragleave', (e) => {
    if (!has(e)) return;
    depth = Math.max(0, depth - 1);
    if (!depth) root.classList.remove('is-drop');
  });
  document.addEventListener('dragover', (e) => has(e) && e.preventDefault());
  document.addEventListener('drop', (e) => {
    if (!has(e)) return;
    e.preventDefault();
    depth = 0;
    root.classList.remove('is-drop');
    const files = [...e.dataTransfer!.files];
    if (files.length) open(files);
  });
}

/** Shades as vertex colours in a PLY, which most mesh programs show. */
export function shadedPly(mesh: MeshData, tone: Float32Array): Uint8Array {
  const n = mesh.positions.length / 3;
  const faces = mesh.indices.length / 3;
  const sum = new Float32Array(n);
  const count = new Uint16Array(n);
  mesh.indices.forEach((v, i) => {
    sum[v] += tone[(i / 3) | 0];
    count[v]++;
  });
  const head = new TextEncoder().encode(
    `ply\nformat binary_little_endian 1.0\ncomment Crater, https://crater.uverse.dev\nelement vertex ${n}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face ${faces}\nproperty list uchar int vertex_indices\nend_header\n`,
  );
  const out = new Uint8Array(head.length + n * 15 + faces * 13);
  out.set(head);
  const view = new DataView(out.buffer);
  let at = head.length;
  for (let v = 0; v < n; v++) {
    for (let k = 0; k < 3; k++, at += 4) view.setFloat32(at, mesh.positions[v * 3 + k], true);
    out.fill(Math.round(255 * (count[v] ? sum[v] / count[v] : 1)), at, at + 3);
    at += 3;
  }
  for (let f = 0; f < faces; f++) {
    out[at++] = 3;
    for (let k = 0; k < 3; k++, at += 4) view.setInt32(at, mesh.indices[f * 3 + k], true);
  }
  return out;
}

/** Several files in one uncompressed ZIP. */
export function zip(files: { name: string; bytes: Uint8Array }[]): Blob {
  const table = Uint32Array.from({ length: 256 }, (_, n) => {
    for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1;
    return n;
  });
  const crc = (bytes: Uint8Array) => {
    let c = ~0;
    for (const b of bytes) c = table[(c ^ b) & 255] ^ (c >>> 8);
    return ~c >>> 0;
  };
  const chunks: BlobPart[] = [];
  const directory: BlobPart[] = [];
  let [offset, size] = [0, 0];
  for (const { name, bytes } of files) {
    const label = new TextEncoder().encode(name);
    const local = new DataView(new ArrayBuffer(30));
    const entry = new DataView(new ArrayBuffer(46));
    local.setUint32(0, 0x04034b50, true);
    entry.setUint32(0, 0x02014b50, true);
    entry.setUint16(4, 20, true);
    for (const [view, at] of [[local, 4], [entry, 6]] as const) {
      view.setUint16(at, 20, true);
      view.setUint16(at + 2, 0x0800, true); // UTF-8 names
      view.setUint16(at + 8, 0x21, true); // 1 January 1980, no real date
      view.setUint32(at + 10, crc(bytes), true);
      view.setUint32(at + 14, bytes.length, true);
      view.setUint32(at + 18, bytes.length, true);
      view.setUint16(at + 22, label.length, true);
    }
    entry.setUint32(42, offset, true);
    chunks.push(local.buffer, label, bytes as BlobPart);
    directory.push(entry.buffer, label);
    offset += 30 + label.length + bytes.length;
    size += 46 + label.length;
  }
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true);
  end.setUint16(8, files.length, true);
  end.setUint16(10, files.length, true);
  end.setUint32(12, size, true);
  end.setUint32(16, offset, true);
  return new Blob([...chunks, ...directory, end.buffer], { type: 'application/zip' });
}

/** Saves objects under `name`: one file, or a ZIP where the format holds only one object. */
export async function saveAs(parts: NamedMesh[], format: Format, name: string, apart = format === 'stl' || format === 'ply') {
  const single = parts.length === 1 || !apart;
  if (single) return download((await writeFile(parts, format)) as BlobPart, `${name}.${format}`);
  const files = [];
  for (const [i, part] of parts.entries()) files.push({ name: `${name}-${String(i + 1).padStart(2, '0')}.${format}`, bytes: await writeFile([part], format) });
  download(zip(files), `${name}.zip`);
}

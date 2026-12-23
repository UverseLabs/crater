// Files that hold a whole scene, read through three's loaders. Only the shape
// is taken: textures and materials are never loaded. Meshes come out with Z up.
import { LoadingManager, Matrix4, MeshBasicMaterial, Vector3, type Mesh, type Object3D, type SkinnedMesh } from 'three';
import type { NamedMesh } from './files';
import { transformed, triangulate } from './mesh';

/** Every picture a loader asks for: one clear pixel. */
const PIXEL = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7';
const quiet = () => new LoadingManager().setURLModifier(() => PIXEL);
const Y_UP = new Matrix4().set(1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1);

function collect(scene: Object3D, up: 'Y' | 'Z', scale = 1): NamedMesh[] {
  scene.updateMatrixWorld(true);
  const place = new Matrix4().makeScale(scale, scale, scale);
  if (up === 'Y') place.multiply(Y_UP);
  const found: NamedMesh[] = [];
  const p = new Vector3();
  scene.traverse((node) => {
    const mesh = node as Mesh;
    const at = mesh.isMesh && mesh.geometry.getAttribute('position');
    if (!at) return;
    // A character in the pose of its bones, everything else as stored.
    const posed = (mesh as SkinnedMesh).isSkinnedMesh && (mesh as SkinnedMesh).skeleton;
    const positions = new Float32Array(at.count * 3);
    for (let i = 0; i < at.count; i++) (posed ? mesh.getVertexPosition(i, p) : p.fromBufferAttribute(at, i)).toArray(positions, i * 3);
    const index = mesh.geometry.index;
    const indices = index ? Uint32Array.from(index.array) : Uint32Array.from({ length: at.count - (at.count % 3) }, (_, i) => i);
    if (indices.length) found.push({ name: mesh.name || mesh.parent?.name || '', mesh: transformed({ positions, indices }, new Matrix4().multiplyMatrices(place, mesh.matrixWorld).elements) });
  });
  return found;
}

/** `beside`: the files opened together with it, for the .bin of a .gltf. */
export async function readGltf(bytes: ArrayBuffer, beside: File[]): Promise<NamedMesh[]> {
  const [{ GLTFLoader }, { DRACOLoader }, { MeshoptDecoder }, { default: wrapper }, { default: wasm }] = await Promise.all([
    import('three/examples/jsm/loaders/GLTFLoader.js'),
    import('three/examples/jsm/loaders/DRACOLoader.js'),
    import('meshoptimizer/decoder'),
    import('three/examples/jsm/libs/draco/gltf/draco_wasm_wrapper.js?url'),
    import('three/examples/jsm/libs/draco/gltf/draco_decoder.wasm?url'),
  ]);
  const urls: string[] = [];
  const manager = new LoadingManager().setURLModifier((url) => {
    if (/^(data|blob):/.test(url)) return url;
    const name = decodeURIComponent(url).split('/').pop()!.toLowerCase();
    const file = beside.find((f) => f.name.split('/').pop()!.toLowerCase() === name);
    if (!file) throw new Error(`This glTF keeps its shape in a second file, ${name}. Open both together, or the ZIP they came in.`);
    urls.push(URL.createObjectURL(file));
    return urls.at(-1)!;
  });
  const draco = new DRACOLoader(new LoadingManager().setURLModifier((url) => new URL(url.endsWith('.wasm') ? wasm : wrapper, document.baseURI).href)).setDecoderPath('/');
  const loader = new GLTFLoader(manager).setMeshoptDecoder(MeshoptDecoder).setDRACOLoader(draco);
  const bare = new MeshBasicMaterial();
  loader.register(() => ({ name: 'shape-only', loadMaterial: () => Promise.resolve(bare) }));
  try {
    const { scene } = await loader.parseAsync(bytes, '');
    return collect(scene, 'Y');
  } finally {
    draco.dispose();
    for (const url of urls) URL.revokeObjectURL(url);
  }
}

/** FBX, in metres. */
export async function readFbx(bytes: ArrayBuffer): Promise<NamedMesh[]> {
  const { FBXLoader } = await import('three/examples/jsm/loaders/FBXLoader.js');
  const scene = new FBXLoader(quiet()).parse(bytes, '');
  // Which way is up is in the settings, which the loader does not pass on.
  const head = new TextDecoder('latin1').decode(bytes.slice(0, 1 << 20));
  const up = /(?<!Original)UpAxis(?:S[^]{4}intS[^]{4}IntegerS\0{4}I([^])|",\s*"int",\s*"(?:Integer)?",\s*"",\s*(\d))/.exec(head);
  const axis = up?.[1] !== undefined ? up[1].charCodeAt(0) : Number(up?.[2] ?? 1);
  // One unit is `unitScaleFactor` centimetres.
  return collect(scene, axis === 2 ? 'Z' : 'Y', (Number(scene.userData.unitScaleFactor) || 1) / 100);
}

/** Collada, in metres; the loader applies the file's unit and up axis. */
export async function readDae(text: string): Promise<NamedMesh[]> {
  const { ColladaLoader } = await import('three/examples/jsm/loaders/ColladaLoader.js');
  const parsed = new ColladaLoader(quiet()).parse(text, '');
  if (!parsed?.scene) throw new Error('format');
  return collect(parsed.scene, 'Y');
}

export async function read3ds(bytes: ArrayBuffer): Promise<NamedMesh[]> {
  const { TDSLoader } = await import('three/examples/jsm/loaders/TDSLoader.js');
  return collect(new TDSLoader(quiet()).parse(bytes, ''), 'Z');
}

/** AMF, in millimetres; the loader applies the file's unit. */
export async function readAmf(bytes: ArrayBuffer): Promise<NamedMesh[]> {
  const { AMFLoader } = await import('three/examples/jsm/loaders/AMFLoader.js');
  return collect(new AMFLoader().parse(bytes), 'Z');
}

export async function readWrl(text: string): Promise<NamedMesh[]> {
  const { VRMLLoader } = await import('three/examples/jsm/loaders/VRMLLoader.js');
  return collect(new VRMLLoader(quiet()).parse(text, ''), 'Y');
}

/** OFF, as text: corners, then faces with any number of corners. */
export function readOff(text: string): NamedMesh[] {
  const words = text.replace(/#.*/g, '').trim();
  const head = /^\s*(?:ST)?C?N?(?:OFF)?\s*(\d+)\s+(\d+)(?:\s+(\d+))?[^\S\n]*\n/.exec(words);
  if (!head) throw new Error('format');
  const lines = words.slice(head[0].length).split('\n').map((l) => l.trim()).filter(Boolean);
  const [verts, faces] = [Number(head[1]), Number(head[2])];
  if (lines.length < verts + faces) throw new Error('truncated');
  const positions = new Float32Array(verts * 3);
  for (let v = 0; v < verts; v++) positions.set(lines[v].split(/\s+/, 3).map(Number), v * 3);
  const corners: number[] = [];
  const starts = [0];
  for (let f = 0; f < faces; f++) {
    const row = lines[verts + f].split(/\s+/).map(Number);
    corners.push(...row.slice(1, row[0] + 1));
    starts.push(corners.length);
  }
  if (corners.some((c) => !(c < verts))) throw new Error('format');
  return [{ name: '', mesh: { positions, indices: triangulate(positions, Uint32Array.from(corners), Uint32Array.from(starts)) } }];
}

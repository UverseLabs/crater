// Real preview models (Poly Haven and other CC0 sources), one per feature.
//
// data/models.json lists them; scripts/convert-model.mjs writes both the
// entry and its asset, public/models/<feature>.bin. Adding or replacing a
// feature's model is that one command: nothing here changes per model.
//
// API
//   modelEntry(feature)          the models.json entry, or undefined
//   liveModel(feature, fallback) the name a live driver should load: the
//                                feature's real model ('model:<feature>')
//                                when models.json has one, else `fallback`
//                                (a procedural model or baked mesh name)
//   isAssetModel(name)           true for a 'model:<feature>' name
//   loadModelAsset(name|feature, meshBase?)
//                                the decoded mesh: { positions, indices,
//                                entry }; positions in model space (centred,
//                                longest extent 2), u32 triangle indices.
//                                Cached per name; meshBase is the page's
//                                meshes/ URL, models/ sits next to it.
//   MODEL_ENTRIES                every entry, for credits
//   hasModelTexture(feature)     true when the entry has an optional texture
//   loadModelTexture(feature, meshBase?)
//                                lazy, cached; null without a texture. Only
//                                call it when the visitor turns textures on:
//                                it fetches the image and the UV mesh.
//                                { uvs, image, vertex, indices }: UVs are
//                                per UV vertex (OpenGL convention, v up, so a
//                                default THREE.Texture(image) with flipY maps
//                                right; set colorSpace = SRGBColorSpace).
//                                The exact weld merged UV seams, so the UV
//                                mesh has its own vertices: vertex[i] is the
//                                model vertex UV vertex i sits on, and
//                                indices are the model's triangles in the
//                                same order over UV vertices.
//   texturedArrays(mesh, tex)    { positions, uvs, indices } for one
//                                BufferGeometry: positions gathered from the
//                                model vertices, so the textured draw is
//                                exactly the mesh Crater computes on.
//
// In live drivers, use src/live/models' useMesh(name, meshBase) and
// showModel(ctx, name): both accept these names and register the mesh with
// the worker once, like the procedural models.
import { MeshoptDecoder } from 'meshoptimizer/decoder';
import catalog from '../../data/models.json';

export interface ModelEntry {
  feature: string;
  file: string;
  source: string;
  id?: string;
  name: string;
  authors: string[];
  url: string;
  license: string;
  reason: string;
  shading?: 'flat' | 'smooth';
  triangles: number;
  vertices: number;
  closed: boolean;
  components: number;
  boundaryEdges: number;
  boundaryLoops: number;
  nonManifoldEdges: number;
  genus?: number;
  /** Set for a Crater-simplified level of a denser scan: the scan's count. */
  sourceTriangles?: number;
  derived?: string;
  /** The asset is ready but its live driver does not load it yet. */
  pending?: string;
  bytes: number;
  gzipBytes: number;
  /** Optional texture (read-only previews only); see loadModelTexture. */
  texture?: ModelTextureInfo;
}

export interface ModelTextureInfo {
  /** public/models/<image>: the diffuse/albedo map (WebP). */
  image: string;
  /** public/models/<uvs>: the CMUV UV mesh. */
  uvs: string;
  width?: number;
  height?: number;
  quality?: number;
  sourceImage: string;
  uvVertices: number;
  imageBytes: number;
  uvBytes: number;
  uvGzipBytes: number;
}

export interface ModelTexture {
  /** Two floats per UV vertex, OpenGL convention (v up). */
  uvs: Float32Array;
  /** The model vertex (ModelMesh.positions index / 3) under each UV vertex. */
  vertex: Uint32Array;
  /** Triangles over UV vertices; triangle t is the model's triangle t. */
  indices: Uint32Array;
  image: HTMLImageElement;
}

export interface ModelMesh {
  positions: Float32Array;
  indices: Uint32Array;
  entry: ModelEntry;
}

export const MODEL_ENTRIES: readonly ModelEntry[] = (catalog as { models: ModelEntry[] }).models;
const byFeature = new Map(MODEL_ENTRIES.map((m) => [m.feature, m]));
const PREFIX = 'model:';

export function modelEntry(feature: string): ModelEntry | undefined {
  return byFeature.get(feature);
}

export function liveModel(feature: string, fallback: string): string {
  return byFeature.has(feature) ? PREFIX + feature : fallback;
}

export function isAssetModel(name: string): boolean {
  return name.startsWith(PREFIX) && byFeature.has(name.slice(PREFIX.length));
}

function entryOf(nameOrFeature: string): ModelEntry {
  const feature = nameOrFeature.startsWith(PREFIX) ? nameOrFeature.slice(PREFIX.length) : nameOrFeature;
  const entry = byFeature.get(feature);
  if (!entry) throw new Error(`no model for ${nameOrFeature} in data/models.json`);
  return entry;
}

const cache = new Map<string, Promise<ModelMesh>>();

export function loadModelAsset(nameOrFeature: string, meshBase?: string): Promise<ModelMesh> {
  const entry = entryOf(nameOrFeature);
  let hit = cache.get(entry.feature);
  if (!hit) {
    const meshes = new URL(meshBase ?? 'meshes/', document.baseURI);
    hit = decode(new URL(`../models/${entry.file}`, meshes).href, entry);
    cache.set(entry.feature, hit);
    hit.catch(() => cache.delete(entry.feature));
  }
  return hit;
}

export function hasModelTexture(feature: string): boolean {
  return !!byFeature.get(feature)?.texture;
}

const textures = new Map<string, Promise<ModelTexture | null>>();

export function loadModelTexture(feature: string, meshBase?: string): Promise<ModelTexture | null> {
  const entry = byFeature.get(feature);
  const info = entry?.texture;
  if (!info) return Promise.resolve(null);
  let hit = textures.get(feature);
  if (!hit) {
    const models = new URL('../models/', new URL(meshBase ?? 'meshes/', document.baseURI));
    hit = Promise.all([decodeUV(new URL(info.uvs, models).href), loadImage(new URL(info.image, models).href)]).then(([uv, image]) => ({ ...uv, image }));
    textures.set(feature, hit);
    hit.catch(() => textures.delete(feature));
  }
  return hit;
}

/** Positions, UVs and indices for one textured BufferGeometry of `mesh`. */
export function texturedArrays(mesh: ModelMesh, tex: ModelTexture): { positions: Float32Array; uvs: Float32Array; indices: Uint32Array } {
  const positions = new Float32Array(tex.vertex.length * 3);
  for (let i = 0; i < tex.vertex.length; i++) {
    const v = tex.vertex[i] * 3;
    positions[i * 3] = mesh.positions[v];
    positions[i * 3 + 1] = mesh.positions[v + 1];
    positions[i * 3 + 2] = mesh.positions[v + 2];
  }
  return { positions, uvs: tex.uvs, indices: tex.indices };
}

async function loadImage(url: string): Promise<HTMLImageElement> {
  const image = new Image();
  image.decoding = 'async';
  image.src = url;
  await image.decode();
  return image;
}

async function decodeUV(url: string): Promise<Omit<ModelTexture, 'image'>> {
  const [response] = await Promise.all([fetch(url), MeshoptDecoder.ready]);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  const buf = new Uint8Array(await response.arrayBuffer());
  const head = new Uint32Array(buf.buffer.slice(0, 24));
  if (head[0] !== 0x56554d43 || head[1] !== 1) throw new Error(`${url}: not a CMUV v1 UV mesh`);
  const [uMin, vMin, uSize, vSize] = new Float32Array(buf.buffer.slice(24, 40));
  const [, , vertexCount, indexCount, vbBytes, ibBytes] = head;
  const raw = new Uint32Array(vertexCount * 2);
  MeshoptDecoder.decodeVertexBuffer(new Uint8Array(raw.buffer), vertexCount, 8, buf.subarray(40, 40 + vbBytes));
  const indices = new Uint32Array(indexCount);
  MeshoptDecoder.decodeIndexBuffer(new Uint8Array(indices.buffer), indexCount, 4, buf.subarray(40 + vbBytes, 40 + vbBytes + ibBytes));
  const half = new Uint16Array(raw.buffer);
  const vertex = new Uint32Array(vertexCount);
  const uvs = new Float32Array(vertexCount * 2);
  for (let i = 0; i < vertexCount; i++) {
    vertex[i] = raw[i * 2];
    uvs[i * 2] = uMin + (half[i * 4 + 2] / 65535) * uSize;
    uvs[i * 2 + 1] = vMin + (half[i * 4 + 3] / 65535) * vSize;
  }
  return { uvs, vertex, indices };
}

async function decode(url: string, entry: ModelEntry): Promise<ModelMesh> {
  const [response] = await Promise.all([fetch(url), MeshoptDecoder.ready]);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  const buf = new Uint8Array(await response.arrayBuffer());
  const head = new Uint32Array(buf.buffer.slice(0, 24));
  if (head[0] !== 0x4c444d43 || head[1] !== 1) throw new Error(`${url}: not a CMDL v1 model`);
  const [, , vertexCount, indexCount, vbBytes, ibBytes] = head;
  const q = new Int16Array(vertexCount * 4);
  MeshoptDecoder.decodeVertexBuffer(new Uint8Array(q.buffer), vertexCount, 8, buf.subarray(24, 24 + vbBytes));
  const indices = new Uint32Array(indexCount);
  MeshoptDecoder.decodeIndexBuffer(new Uint8Array(indices.buffer), indexCount, 4, buf.subarray(24 + vbBytes, 24 + vbBytes + ibBytes));
  const positions = new Float32Array(vertexCount * 3);
  for (let v = 0; v < vertexCount; v++) {
    positions[v * 3] = q[v * 4] / 32767;
    positions[v * 3 + 1] = q[v * 4 + 1] / 32767;
    positions[v * 3 + 2] = q[v * 4 + 2] / 32767;
  }
  return { positions, indices, entry };
}

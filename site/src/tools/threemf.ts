// 3MF, the slicers' project format: XML in a ZIP. Reads what Bambu Studio,
// OrcaSlicer, PrusaSlicer, Cura and CAD programs write, and saves named objects.
import { strFromU8, strToU8, unzipSync, zipSync } from 'three/examples/jsm/libs/fflate.module.js';
import type { NamedMesh } from './files';
import { subset, transformed } from './mesh';
import type { MeshData } from './types';

const MILLIMETRES: Record<string, number> = { micron: 0.001, millimeter: 1, centimeter: 10, inch: 25.4, foot: 304.8, meter: 1000 };

interface Part { id: string; path?: string; matrix: number[] }
interface Obj { name: string; mesh?: MeshData; parts: Part[] }
interface Model { unit: number; objects: Map<string, Obj>; build: Part[] }

const ENTITIES: Record<string, string> = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'" };
const plain = (s: string) => s.replace(/&(#x?[\da-f]+|\w+);/gi, (all, e: string) => (e[0] === '#' ? String.fromCodePoint(Number(e[1] === 'x' ? `0${e.slice(1)}` : e.slice(1)) || 32) : ENTITIES[e] ?? all));
const xml = (s: string) => s.replace(/[&<>"]/g, (c) => `&${{ '&': 'amp', '<': 'lt', '>': 'gt', '"': 'quot' }[c]};`).replace(/[\0-\x1f]/g, ' ');
/** An attribute, with or without a namespace in front. */
const attribute = (tag: string, name: string) => {
  const m = new RegExp(`(?:^|[\\s:])${name}\\s*=\\s*(?:"([^"]*)"|'([^']*)')`).exec(tag);
  return m ? plain(m[1] ?? m[2]) : undefined;
};

/** Twelve numbers, row by row, as a column-major 4x4. */
function matrixOf(text?: string): number[] {
  const m = text?.trim().split(/\s+/).map(Number);
  if (!m || m.length !== 12 || m.some(Number.isNaN)) return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  return [m[0], m[1], m[2], 0, m[3], m[4], m[5], 0, m[6], m[7], m[8], 0, m[9], m[10], m[11], 1];
}
const times = (a: number[], b: number[]) => Array.from({ length: 16 }, (_, i) => [0, 1, 2, 3].reduce((n, k) => n + a[k * 4 + (i % 4)] * b[(i - (i % 4)) + k], 0));

/** Three numbers from every `tag`. Nearly every program writes them in this order; the rest take the slow way. */
function triples(text: string, tag: string, names: [string, string, string]): number[] {
  const out: number[] = [];
  const quick = new RegExp(`<(?:\\w+:)?${tag}\\s+${names.map((n) => `${n}="([^"]*)"`).join('\\s+')}`, 'g');
  for (let m = quick.exec(text); m; m = quick.exec(text)) out.push(Number(m[1]), Number(m[2]), Number(m[3]));
  const any = new RegExp(`<(?:\\w+:)?${tag}\\s([^>]*)>`, 'g');
  let count = 0;
  while (any.exec(text)) count++;
  if (count * 3 === out.length) return out;
  out.length = 0;
  any.lastIndex = 0;
  for (let m = any.exec(text); m; m = any.exec(text)) out.push(...names.map((n) => Number(attribute(m![1], n))));
  return out;
}

function parse(text: string): Model {
  const root = /<(?:\w+:)?model\b([^>]*)>/.exec(text);
  if (!root) throw new Error('format');
  const model: Model = { unit: MILLIMETRES[attribute(root[1], 'unit') ?? 'millimeter'] ?? 1, objects: new Map(), build: [] };
  const part = (tag: string): Part => ({ id: attribute(tag, 'objectid') ?? '', path: attribute(tag, 'path')?.replace(/^\//, ''), matrix: matrixOf(attribute(tag, 'transform')) });
  for (const [, head, body] of text.matchAll(/<(?:\w+:)?object\b([^>]*[^/])>([\s\S]*?)<\/(?:\w+:)?object>/g)) {
    // A support a program added on its own is not part of the model.
    if (/^(solid)?support$/.test(attribute(head, 'type') ?? '')) continue;
    const entry: Obj = { name: attribute(head, 'name') ?? '', parts: [...body.matchAll(/<(?:\w+:)?component\s([^>]*)>/g)].map((m) => part(m[1])) };
    if (/<(?:\w+:)?mesh\b/.test(body)) {
      const positions = Float32Array.from(triples(body, 'vertex', ['x', 'y', 'z']));
      const indices = Uint32Array.from(triples(body, 'triangle', ['v1', 'v2', 'v3']));
      const count = positions.length / 3;
      if (indices.some((v) => v >= count)) throw new Error('format');
      if (indices.length) entry.mesh = { positions, indices };
    }
    model.objects.set(attribute(head, 'id') ?? '', entry);
  }
  const build = /<(?:\w+:)?build\b[^>]*>([\s\S]*?)<\/(?:\w+:)?build>/.exec(text);
  for (const m of build?.[1].matchAll(/<(?:\w+:)?item\s([^>]*)>/g) ?? []) model.build.push(part(m[1]));
  return model;
}

/** Names, and what is a helper of the slicer instead of the model: modifiers, negative parts, support blockers. */
function slicerNotes(files: Record<string, Uint8Array>) {
  const names = new Map<string, string>();
  const helpers = new Set<string>();
  const ranges = new Map<string, [number, number][]>();
  const text = (end: string) => {
    const key = Object.keys(files).find((f) => f.toLowerCase().endsWith(end));
    return key ? strFromU8(files[key]) : '';
  };
  const value = (body: string, key: string) => {
    const tag = [...body.matchAll(/<metadata\s([^>]*)>/g)].find((m) => attribute(m[1], 'key') === key);
    return tag && attribute(tag[1], 'value');
  };
  // Bambu Studio and OrcaSlicer: the parts of an object are the objects it is made of.
  for (const [, head, body] of text('metadata/model_settings.config').matchAll(/<object\s([^>]*)>([\s\S]*?)<\/object>/g)) {
    const id = attribute(head, 'id');
    names.set(`${id}`, value(body.split('<part')[0], 'name') ?? '');
    for (const [, tag, inner] of body.matchAll(/<part\s([^>]*)>([\s\S]*?)<\/part>/g)) {
      const key = `${id}/${attribute(tag, 'id')}`;
      names.set(key, value(inner, 'name') ?? '');
      if ((attribute(tag, 'subtype') ?? 'normal_part') !== 'normal_part') helpers.add(key);
    }
  }
  // PrusaSlicer: one mesh for the object, and which triangles belong to which volume.
  for (const [, head, body] of text('metadata/slic3r_pe_model.config').matchAll(/<object\s([^>]*)>([\s\S]*?)<\/object>/g)) {
    const id = attribute(head, 'id')!;
    names.set(id, value(body.split('<volume')[0], 'name') ?? '');
    for (const [, tag, inner] of body.matchAll(/<volume\s([^>]*)>([\s\S]*?)<\/volume>/g)) {
      if ((value(inner, 'volume_type') ?? 'ModelPart') === 'ModelPart' && value(inner, 'modifier') !== '1') continue;
      ranges.set(id, [...(ranges.get(id) ?? []), [Number(attribute(tag, 'firstid')), Number(attribute(tag, 'lastid'))]]);
    }
  }
  return { names, helpers, ranges };
}

/** The objects on the plates, in millimetres. */
export function read3mf(bytes: Uint8Array): NamedMesh[] {
  const files = unzipSync(bytes, { filter: (f) => /\.(model|rels|config)$/i.test(f.name) });
  const find = (path: string) => Object.keys(files).find((f) => f.toLowerCase() === path.toLowerCase());
  const target = /Target="\/?([^"]+\.model)"/i.exec(files['_rels/.rels'] ? strFromU8(files['_rels/.rels']) : '')?.[1];
  const main = (target && find(target)) ?? find('3D/3dmodel.model') ?? Object.keys(files).find((f) => /\.model$/i.test(f));
  if (!main) throw new Error('format');
  const models = new Map<string, Model>();
  const model = (path: string) => {
    const key = find(path);
    if (!key) throw new Error('format');
    if (!models.has(key)) models.set(key, parse(strFromU8(files[key])));
    return models.get(key)!;
  };
  const { names, helpers, ranges } = slicerNotes(files);
  const out: NamedMesh[] = [];
  const add = (path: string, id: string, matrix: number[], top: string, label: string, depth = 0) => {
    const found = model(path).objects.get(id);
    if (!found || depth > 32) return;
    const name = label || found.name;
    if (found.mesh) {
      const skip = ranges.get(id);
      const mesh = skip && path === main ? subset(found.mesh, (f) => !skip.some(([a, b]) => f >= a && f <= b)) : found.mesh;
      if (mesh.indices.length) out.push({ name: name || `Object ${out.length + 1}`, mesh: transformed(mesh, matrix) });
    }
    for (const p of found.parts) {
      const key = `${top}/${p.id}`;
      if (helpers.has(key)) continue;
      // An object of one part goes by the name of the object.
      add(p.path ?? path, p.id, times(matrix, p.matrix), top, (found.parts.length > 1 && names.get(key)) || name, depth + 1);
    }
  };
  const root = model(main);
  const k = root.unit;
  const scale = [k, 0, 0, 0, 0, k, 0, 0, 0, 0, k, 0, 0, 0, 0, 1];
  const items = root.build.length ? root.build : [...root.objects.keys()].map((id) => ({ id, matrix: matrixOf() }) as Part);
  for (const item of items) add(item.path ?? main, item.id, times(scale, item.matrix), item.id, names.get(item.id) ?? '');
  return out;
}

export function write3mf(parts: NamedMesh[]): Uint8Array {
  const number = (v: number) => String(Number(v.toPrecision(9)));
  const chunks: string[] = ['<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n<metadata name="Application">Crater, https://crater.uverse.dev</metadata>\n<resources>\n'];
  parts.forEach(({ name, mesh: { positions: p, indices: t } }, i) => {
    const lines = [`<object id="${i + 1}" name="${xml(name)}" type="model"><mesh><vertices>`];
    for (let v = 0; v < p.length; v += 3) lines.push(`<vertex x="${number(p[v])}" y="${number(p[v + 1])}" z="${number(p[v + 2])}"/>`);
    lines.push('</vertices><triangles>');
    for (let f = 0; f < t.length; f += 3) lines.push(`<triangle v1="${t[f]}" v2="${t[f + 1]}" v3="${t[f + 2]}"/>`);
    lines.push('</triangles></mesh></object>\n');
    chunks.push(lines.join('\n'));
  });
  chunks.push(`</resources>\n<build>${parts.map((_, i) => `<item objectid="${i + 1}"/>`).join('')}</build>\n</model>\n`);
  return zipSync(
    {
      '[Content_Types].xml': strToU8('<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>'),
      '_rels/.rels': strToU8('<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'),
      '3D/3dmodel.model': strToU8(chunks.join('')),
    },
    { level: 4 },
  );
}

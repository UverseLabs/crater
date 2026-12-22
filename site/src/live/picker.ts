// The model picker under the docs preview: one dropdown per model an
// operation runs on (the Boolean's body and cutter, collision's body and
// tool …), listing every model of the pool the operation can take, the
// assigned model first. Plus, for read-only operations, the "Material"
// switch: the model's original texture, fetched only when it is turned on.
//
// The pool: every real model in data/models.json (whatever feature it was
// assigned to) and the procedural models (src/live/models/catalog.ts). An
// operation's roles state what a model must be (closed, connected, at most
// so many triangles …); a model that fails is not listed. Facts of the real
// models come from models.json; the procedural ones are measured once, on
// the page, when the browser is idle.
import { BufferAttribute, BufferGeometry, Mesh, MeshStandardMaterial, SRGBColorSpace, Texture, type Group } from 'three';
import { hasModelTexture, isAssetModel, loadModelAsset, loadModelTexture, MODEL_ENTRIES, modelEntry, texturedArrays } from '../models';
import { MODELS } from './models/catalog';

/** What a model must be for a role. */
export interface Needs {
  /** Watertight: every edge shared by exactly two triangles. */
  closed?: boolean;
  /** One connected piece. */
  connected?: boolean;
  /** At least this many connected pieces. */
  minComponents?: number;
  maxTriangles?: number;
  minTriangles?: number;
  /** Convex (procedural models are tested on the page; scans never are). */
  convex?: boolean;
}

export interface Choice {
  name: string;
  label: string;
}

export interface ModelRole {
  key: string;
  /** The dropdown's label: "Model", "Body", "Cutter" … */
  label: string;
  /** The assigned model: listed first, always offered. */
  default: string;
  needs?: Needs;
  /** Choices that are not pool models (the sphere cutter, convex solids). */
  extras?: Choice[];
  /** Only the extras (and models meeting `needs`), no other pool models. */
  hint?: string;
}

export type ModelChoices = Record<string, string>;

interface Facts {
  triangles: number;
  closed: boolean;
  components: number;
  convex: boolean;
}

const LABELS: Record<string, string> = {
  gear: 'Gear',
  bracket: 'Bracket',
  knot: 'Torus knot',
  blob: 'Blob',
  rock: 'Rock',
  blade: 'Blade',
  vase: 'Vase',
  column: 'Column',
  chain: 'Chain',
  dome: 'Dome',
  shell: 'Shell',
  pawn: 'Pawn',
  spring: 'Spring',
  terrain: 'Terrain',
  nut: 'Hex nut',
  bell: 'Bell',
  knob: 'Knob',
  'torus-cage': 'Torus cage',
  'turned-vase': 'Turned vase',
  sphere: 'Sphere',
  minkowski: 'Rounded solid',
};

/** A display name for any model name. */
export function modelLabel(name: string, extras: Choice[] = []): string {
  const extra = extras.find((e) => e.name === name);
  if (extra) return extra.label;
  if (isAssetModel(name)) return modelEntry(name.slice('model:'.length))!.name;
  return LABELS[name] ?? name.replace(/[-_]/g, ' ').replace(/^./, (c) => c.toUpperCase());
}

/** One credit line for a model: name, authors, source and licence, with a link. */
export function modelCredit(name: string, extras: Choice[] = []): string {
  if (isAssetModel(name)) {
    const e = modelEntry(name.slice('model:'.length))!;
    const by = e.authors.length ? ` by ${escape(e.authors.join(', '))}` : '';
    return `<a href="${escape(e.url)}" target="_blank" rel="noopener">${escape(e.name)}</a>${by} · ${escape(e.source)} · ${escape(e.license)}`;
  }
  return `${escape(modelLabel(name, extras))} · procedural, built in your browser`;
}

function escape(s: string): string {
  return s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);
}

// ------------------------------------------------------------------ facts

const procedural = new Map<string, Facts>();
let measuring: Promise<void> | undefined;

/** Measures the procedural models once, from an idle moment, one per task (a few ms each). */
function measureProcedural(): Promise<void> {
  measuring ??= (async () => {
    await idle();
    for (const name of Object.keys(MODELS)) {
      const m = MODELS[name]();
      procedural.set(name, facts(m.positions, m.indices));
      await new Promise((r) => setTimeout(r));
    }
  })();
  return measuring;
}

function idle(): Promise<void> {
  return new Promise((resolve) => {
    const ric = (globalThis as { requestIdleCallback?: (cb: () => void, o?: { timeout: number }) => number }).requestIdleCallback;
    if (ric) ric(() => resolve(), { timeout: 400 });
    else setTimeout(resolve, 16);
  });
}

/** Closed (every edge used exactly twice), pieces, and convexity for small meshes. */
export function facts(positions: Float32Array, indices: Uint32Array): Facts {
  const triangles = indices.length / 3;
  const vertices = positions.length / 3;
  const edges = new Map<number, number>();
  for (let f = 0; f < triangles; f++) {
    for (let k = 0; k < 3; k++) {
      const a = indices[f * 3 + k];
      const b = indices[f * 3 + ((k + 1) % 3)];
      const key = a < b ? a * vertices + b : b * vertices + a;
      edges.set(key, (edges.get(key) ?? 0) + 1);
    }
  }
  let closed = triangles > 0;
  for (const n of edges.values()) if (n !== 2) closed = false;
  const parent = new Int32Array(vertices).map((_, i) => i);
  const find = (x: number) => {
    while (parent[x] !== x) x = parent[x] = parent[parent[x]];
    return x;
  };
  for (let f = 0; f < triangles; f++) {
    const a = find(indices[f * 3]);
    parent[find(indices[f * 3 + 1])] = a;
    parent[find(indices[f * 3 + 2])] = a;
  }
  const roots = new Set<number>();
  for (let i = 0; i < indices.length; i++) roots.add(find(indices[i]));
  return { triangles, closed, components: roots.size, convex: closed && roots.size === 1 && triangles * vertices <= 2e6 && isConvex(positions, indices) };
}

function isConvex(p: Float32Array, idx: Uint32Array): boolean {
  let extent = 0;
  for (let i = 0; i < p.length; i++) extent = Math.max(extent, Math.abs(p[i]));
  const eps = extent * 1e-4;
  for (let f = 0; f < idx.length; f += 3) {
    const a = idx[f] * 3, b = idx[f + 1] * 3, c = idx[f + 2] * 3;
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
    const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz);
    if (!len) continue;
    nx /= len;
    ny /= len;
    nz /= len;
    for (let v = 0; v < p.length; v += 3) {
      if ((p[v] - p[a]) * nx + (p[v + 1] - p[a + 1]) * ny + (p[v + 2] - p[a + 2]) * nz > eps) return false;
    }
  }
  return true;
}

function factsOf(name: string): Facts | undefined {
  if (isAssetModel(name)) {
    const e = modelEntry(name.slice('model:'.length))!;
    return { triangles: e.triangles, closed: e.closed, components: e.components, convex: false };
  }
  return procedural.get(name);
}

function passes(f: Facts, n: Needs = {}): boolean {
  if (n.closed && !f.closed) return false;
  if (n.connected && f.components !== 1) return false;
  if (n.minComponents && f.components < n.minComponents) return false;
  if (n.maxTriangles && f.triangles > n.maxTriangles) return false;
  if (n.minTriangles && f.triangles < n.minTriangles) return false;
  if (n.convex && !f.convex) return false;
  return true;
}

interface Listed {
  real: Choice[];
  procedural: Choice[];
}

/** The pool models a role can take, without its default and extras. */
function listFor(role: ModelRole): Listed {
  const taken = new Set([role.default, ...(role.extras ?? []).map((e) => e.name)]);
  const real = MODEL_ENTRIES.map((e) => `model:${e.feature}`)
    .filter((name) => !taken.has(name) && passes(factsOf(name)!, role.needs))
    .map((name) => ({ name, label: modelLabel(name) }))
    .sort((a, b) => a.label.localeCompare(b.label));
  const proc = Object.keys(MODELS)
    .filter((name) => !taken.has(name) && procedural.has(name) && passes(procedural.get(name)!, role.needs))
    .map((name) => ({ name, label: modelLabel(name) }))
    .sort((a, b) => a.label.localeCompare(b.label));
  return { real, procedural: proc };
}

/** Every name a role lists, for QA: default, extras, real, procedural. */
export async function roleChoices(role: ModelRole): Promise<string[]> {
  await measureProcedural();
  const l = listFor(role);
  return [role.default, ...(role.extras ?? []).map((e) => e.name), ...l.real.map((c) => c.name), ...l.procedural.map((c) => c.name)];
}

// ------------------------------------------------------------- the panel

export interface PickerOptions {
  roles: ModelRole[];
  /** Read-only operation: offer the Material switch when the model has a texture. */
  material: boolean;
  chosen: ModelChoices;
  onPick: (chosen: ModelChoices) => void;
  onMaterial: (on: boolean) => void;
  materialOn: boolean;
}

/** The dropdowns and the Material switch, as one block for the Options panel. */
export class ModelPicker {
  readonly el: HTMLElement;
  private selects = new Map<string, HTMLSelectElement>();
  private materialRow: HTMLElement | undefined;
  private materialButton: HTMLButtonElement | undefined;

  constructor(private o: PickerOptions) {
    this.el = document.createElement('div');
    this.el.className = 'live-models';
    for (const role of o.roles) this.el.appendChild(this.row(role));
    if (o.material) this.el.appendChild(this.material());
    this.syncMaterial();
    void measureProcedural().then(() => this.fill());
  }

  private row(role: ModelRole): HTMLElement {
    const row = document.createElement('div');
    row.className = 'control control--model';
    const id = `model-${role.key}-${Math.random().toString(36).slice(2, 7)}`;
    row.innerHTML = `<div class="control-head"><label class="control-label" for="${id}">${role.label}</label></div>
      <div class="control-input"><div class="select"><select id="${id}"></select></div></div>
      ${role.hint ? `<p class="control-hint">${role.hint}</p>` : ''}`;
    const select = row.querySelector('select')!;
    select.dataset.needs = JSON.stringify(role.needs ?? {}); // read by QA
    select.addEventListener('change', () => {
      this.o.chosen = { ...this.o.chosen, [role.key]: select.value };
      this.syncMaterial();
      this.o.onPick(this.o.chosen);
    });
    this.selects.set(role.key, select);
    this.fillRole(role, select);
    return row;
  }

  private fill() {
    for (const role of this.o.roles) this.fillRole(role, this.selects.get(role.key)!);
  }

  private fillRole(role: ModelRole, select: HTMLSelectElement) {
    const list = listFor(role);
    const option = (c: Choice, suffix = '') => `<option value="${escape(c.name)}">${escape(c.label)}${suffix}</option>`;
    const extras = (role.extras ?? []).filter((e) => e.name !== role.default);
    select.innerHTML =
      option({ name: role.default, label: modelLabel(role.default, role.extras) }, ' · default') +
      (extras.length ? `<optgroup label="Shapes">${extras.map((c) => option(c)).join('')}</optgroup>` : '') +
      (list.real.length ? `<optgroup label="Scans and models (CC0)">${list.real.map((c) => option(c)).join('')}</optgroup>` : '') +
      (list.procedural.length ? `<optgroup label="Procedural">${list.procedural.map((c) => option(c)).join('')}</optgroup>` : '');
    select.value = this.o.chosen[role.key] ?? role.default;
  }

  private material(): HTMLElement {
    const row = document.createElement('div');
    row.className = 'control control--toggle control--material';
    const id = `material-${Math.random().toString(36).slice(2, 7)}`;
    row.innerHTML = `<div class="control-head"><label class="control-label" for="${id}">Material</label><output class="control-value" for="${id}"></output></div>
      <div class="control-input"><button type="button" class="toggle" id="${id}" role="switch"><span class="toggle-knob"></span></button></div>
      <p class="control-hint">The scan’s original texture, loaded only when turned on.</p>`;
    const button = row.querySelector('button')!;
    button.addEventListener('click', () => {
      this.o.materialOn = !this.o.materialOn;
      this.syncMaterial();
      this.o.onMaterial(this.o.materialOn);
    });
    this.materialRow = row;
    this.materialButton = button;
    return row;
  }

  /** The model the Material switch applies to (the first role), if it has a texture. */
  texturedModel(): string | undefined {
    if (!this.o.material) return undefined;
    const role = this.o.roles[0];
    const name = role ? (this.o.chosen[role.key] ?? role.default) : undefined;
    return name && isAssetModel(name) && hasModelTexture(name.slice('model:'.length)) ? name : undefined;
  }

  private syncMaterial() {
    if (!this.materialRow || !this.materialButton) return;
    this.materialRow.hidden = !this.texturedModel();
    this.materialButton.setAttribute('aria-checked', String(this.o.materialOn));
    this.materialRow.querySelector('.control-value')!.textContent = this.o.materialOn ? 'on' : 'off';
  }
}

// --------------------------------------------------------- the texture

/**
 * The model's original texture, drawn over the plaster at the same
 * positions (it wins the depth test by a polygon offset). The data overlays
 * (rays, points, normals) stay on top.
 */
export class MaterialLayer {
  private mesh: Mesh | undefined;
  private token = 0;
  private visible = true;

  constructor(
    private group: Promise<Group>,
    private meshBase: string,
    private invalidate: () => void,
  ) {}

  /** Shows `name`'s texture, or nothing for undefined. */
  async show(name: string | undefined): Promise<void> {
    const token = ++this.token;
    this.clear();
    if (!name) return;
    const feature = name.slice('model:'.length);
    const [model, tex, group] = await Promise.all([loadModelAsset(name, this.meshBase), loadModelTexture(feature, this.meshBase), this.group]);
    if (!tex || token !== this.token) return;
    const { positions, uvs, indices } = texturedArrays(model, tex);
    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new BufferAttribute(positions, 3));
    geometry.setAttribute('uv', new BufferAttribute(uvs, 2));
    // Normals of the welded model, so UV seams do not show as creases.
    geometry.setAttribute('normal', new BufferAttribute(gatherNormals(model.positions, model.indices, tex.vertex), 3));
    geometry.setIndex(new BufferAttribute(indices, 1));
    const texture = new Texture(tex.image);
    texture.colorSpace = SRGBColorSpace;
    texture.anisotropy = 4;
    texture.needsUpdate = true;
    const material = new MeshStandardMaterial({
      map: texture,
      roughness: 0.78,
      metalness: 0,
      flatShading: model.entry.shading === 'flat',
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -2,
    });
    const mesh = new Mesh(geometry, material);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.visible = this.visible;
    mesh.name = 'crater-material';
    group.add(mesh);
    this.mesh = mesh;
    this.invalidate();
  }

  /** Hidden while the plate is not live (the baked replay shows another mesh). */
  setVisible(on: boolean) {
    this.visible = on;
    if (this.mesh) {
      this.mesh.visible = on;
      this.invalidate();
    }
  }

  clear() {
    const mesh = this.mesh;
    if (!mesh) return;
    this.mesh = undefined;
    mesh.removeFromParent();
    mesh.geometry.dispose();
    const material = mesh.material as MeshStandardMaterial;
    material.map?.dispose();
    material.dispose();
    this.invalidate();
  }

  dispose() {
    this.token++;
    this.clear();
  }
}

/** Area-weighted vertex normals of the model, gathered per UV vertex. */
function gatherNormals(positions: Float32Array, indices: Uint32Array, vertex: Uint32Array): Float32Array {
  const n = new Float32Array(positions.length);
  for (let f = 0; f < indices.length; f += 3) {
    const a = indices[f] * 3, b = indices[f + 1] * 3, c = indices[f + 2] * 3;
    const ux = positions[b] - positions[a], uy = positions[b + 1] - positions[a + 1], uz = positions[b + 2] - positions[a + 2];
    const vx = positions[c] - positions[a], vy = positions[c + 1] - positions[a + 1], vz = positions[c + 2] - positions[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (const v of [a, b, c]) {
      n[v] += nx;
      n[v + 1] += ny;
      n[v + 2] += nz;
    }
  }
  const out = new Float32Array(vertex.length * 3);
  for (let i = 0; i < vertex.length; i++) {
    const v = vertex[i] * 3;
    const len = Math.hypot(n[v], n[v + 1], n[v + 2]) || 1;
    out[i * 3] = n[v] / len;
    out[i * 3 + 1] = n[v + 1] / len;
    out[i * 3 + 2] = n[v + 2] / len;
  }
  return out;
}

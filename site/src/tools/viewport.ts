// The 3D view of the editor and the tool pages: matte plaster on a grey
// ground with a hairline grid, ink for everything that is data, Z up. The
// light turns with the view, as if the model stood on a turntable. Frames are
// drawn on demand only.
import {
  BackSide,
  BufferAttribute,
  BufferGeometry,
  Color,
  AlwaysStencilFunc,
  DirectionalLight,
  DoubleSide,
  FrontSide,
  Group,
  HemisphereLight,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  type MeshStandardMaterial,
  MOUSE,
  NeutralToneMapping,
  NotEqualStencilFunc,
  Object3D,
  OrthographicCamera,
  PCFShadowMap,
  PerspectiveCamera,
  PlaneGeometry,
  Plane as ThreePlane,
  Raycaster,
  ReplaceStencilOp,
  Scene,
  ShaderMaterial,
  ShadowMaterial,
  Sphere,
  SRGBColorSpace,
  Vector2,
  Vector3,
  WebGLRenderer,
} from 'three';
import { endless } from '../live/endless';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { cavity } from '../live/kit';
import { plaster } from '../lib/plate';
import { inkPixelRatio, InkLines, type InkKind } from '../lib/render/ink';
import { Grid } from './grid';
import { Scale } from './scale';
import { lengthText, type Unit } from './units';
import { edgesOf } from './mesh';
import type { MeshData } from './types';

export type Shading = 'solid' | 'edges' | 'wire' | 'xray';
const PLASTER = 0xdedcd7;
/** Corners smoother than this share a normal; sharper edges stay sharp. */
const CREASE = Math.cos((35 * Math.PI) / 180);
/** Above this many triangles the edge view would be solid ink; it fades. */
const DENSE = 60_000;

const isDark = () => document.documentElement.dataset.theme === 'dark';

/** Flat triangles with normals that are smooth across soft edges and split at sharp ones. */
function surfaceGeometry(mesh: MeshData): BufferGeometry {
  const { positions, indices } = mesh;
  const faces = indices.length / 3;
  const flat = new Float32Array(faces * 9);
  const face = new Float32Array(faces * 3);
  for (let i = 0; i < indices.length; i++) {
    const v = indices[i] * 3;
    flat[i * 3] = positions[v];
    flat[i * 3 + 1] = positions[v + 1];
    flat[i * 3 + 2] = positions[v + 2];
  }
  // Face normals weighted by area.
  const unit = new Float32Array(faces * 3);
  for (let f = 0; f < faces; f++) {
    const o = f * 9;
    const [ux, uy, uz] = [flat[o + 3] - flat[o], flat[o + 4] - flat[o + 1], flat[o + 5] - flat[o + 2]];
    const [vx, vy, vz] = [flat[o + 6] - flat[o], flat[o + 7] - flat[o + 1], flat[o + 8] - flat[o + 2]];
    const x = uy * vz - uz * vy;
    const y = uz * vx - ux * vz;
    const z = ux * vy - uy * vx;
    const length = Math.hypot(x, y, z) || 1;
    face.set([x, y, z], f * 3);
    unit.set([x / length, y / length, z / length], f * 3);
  }
  // The corners at each vertex.
  const start = new Uint32Array(positions.length / 3 + 1);
  for (const v of indices) start[v + 1]++;
  for (let v = 1; v < start.length; v++) start[v] += start[v - 1];
  const at = start.slice();
  const around = new Uint32Array(indices.length);
  for (let i = 0; i < indices.length; i++) around[at[indices[i]]++] = (i / 3) | 0;
  const normals = new Float32Array(faces * 9);
  for (let i = 0; i < indices.length; i++) {
    const f = ((i / 3) | 0) * 3;
    let [x, y, z] = [0, 0, 0];
    const v = indices[i];
    // A vertex shared by hundreds of faces (the tip of a cone) costs no more than 64.
    const end = Math.min(start[v + 1], start[v] + 64);
    for (let k = start[v]; k < end; k++) {
      const g = around[k] * 3;
      if (unit[f] * unit[g] + unit[f + 1] * unit[g + 1] + unit[f + 2] * unit[g + 2] < CREASE) continue;
      x += face[g];
      y += face[g + 1];
      z += face[g + 2];
    }
    const length = Math.hypot(x, y, z);
    normals[i * 3] = length ? x / length : unit[f];
    normals[i * 3 + 1] = length ? y / length : unit[f + 1];
    normals[i * 3 + 2] = length ? z / length : unit[f + 2];
  }
  const shade = cavity(positions, indices);
  const ao = new Float32Array(indices.length);
  for (let i = 0; i < indices.length; i++) ao[i] = shade[indices[i]];
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(flat, 3));
  geometry.setAttribute('normal', new BufferAttribute(normals, 3));
  geometry.setAttribute('aoValue', new BufferAttribute(ao, 1));
  geometry.computeBoundingSphere();
  return geometry;
}

/** The silhouette of a selected object: its back faces, pushed outward by two CSS pixels. */
const outline = {
  uSize: { value: new Vector2(1, 1) },
  uInk: { value: new Color(0) },
};
const outlineMaterial = new ShaderMaterial({
  side: BackSide,
  uniforms: outline,
  vertexShader: /* glsl */ `
    uniform vec2 uSize;
    void main() {
      vec4 clip = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      vec2 n = (projectionMatrix * vec4(normalize(normalMatrix * normal), 0.0)).xy;
      clip.xy += normalize(n + 1e-6) * 2.0 * 2.2 / uSize * clip.w;
      gl_Position = clip;
    }`,
  fragmentShader: 'uniform vec3 uInk; void main() { gl_FragColor = vec4(uInk, 1.0); }',
});
/** Where the surface is not there to cover the inside of the outline, its shape is cut out instead. */
const cutOutlineMaterial = outlineMaterial.clone();
cutOutlineMaterial.uniforms = outline;
cutOutlineMaterial.stencilWrite = true;
cutOutlineMaterial.stencilRef = 1;
cutOutlineMaterial.stencilFunc = NotEqualStencilFunc;
const cutMaterial = new MeshBasicMaterial({
  side: DoubleSide,
  colorWrite: false,
  depthWrite: false,
  depthTest: false,
  stencilWrite: true,
  stencilRef: 1,
  stencilFunc: AlwaysStencilFunc,
  stencilZPass: ReplaceStencilOp,
});

/** One object in the view. */
export class Item {
  readonly group = new Group();
  readonly surface: Mesh<BufferGeometry, MeshStandardMaterial>;
  /** Everything drawn in the object's own space on top of it. */
  readonly ink: InkLines;
  private hull: Mesh;
  /** The shape cut out of the outline in the see-through views. */
  private cut: Mesh;
  private chosen = false;
  private wire: InkLines;
  private material: MeshStandardMaterial;
  private uniforms: Record<string, { value: number }>;
  private edges?: Uint32Array;
  private drawn?: MeshData;
  private shading: Shading = 'solid';
  private toned = false;
  /** Only a faint wire: a part of the work, not of the result. */
  private faint = false;
  /** The edges to draw while the mesh is edited, instead of all of them. */
  private own?: Uint32Array;
  mesh: MeshData;

  constructor(
    private view: Viewport,
    mesh: MeshData,
  ) {
    this.mesh = mesh;
    this.uniforms = { uAoIndirect: { value: 1 }, uAoDirect: { value: 0.45 } };
    this.material = plaster(PLASTER, { region: true }, this.uniforms);
    this.material.shadowSide = DoubleSide;
    this.surface = new Mesh(new BufferGeometry(), this.material);
    this.surface.castShadow = this.surface.receiveShadow = true;
    this.surface.userData.item = this;
    this.hull = new Mesh(new BufferGeometry(), outlineMaterial);
    this.hull.visible = false;
    this.hull.renderOrder = -1;
    this.hull.raycast = () => {};
    this.cut = new Mesh(this.hull.geometry, cutMaterial);
    this.cut.visible = false;
    this.cut.renderOrder = -2;
    this.cut.raycast = () => {};
    this.group.add(this.surface, this.hull, this.cut);
    this.wire = new InkLines(this.group, 'mesh', 0.5);
    this.ink = new InkLines(this.group, 'result');
    this.group.matrixAutoUpdate = false;
    this.setMesh(mesh);
  }

  setMesh(mesh: MeshData, tone?: Float32Array) {
    this.mesh = mesh;
    if (this.drawn !== mesh) {
      this.drawn = mesh;
      this.edges = undefined;
      this.surface.geometry.dispose();
      const geometry = (this.surface.geometry = surfaceGeometry(mesh));
      geometry.setAttribute('region', new BufferAttribute(new Float32Array(mesh.indices.length).fill(1), 1));
      this.toned = false;
      // The plaster's grain keeps its look at any size of model.
      const size = (geometry.boundingSphere!.radius || 1) / 1.2;
      this.uniforms.uMicro.value = 0.0012 * size;
      this.uniforms.uMicroFreq.value = 70 / size;
      this.uniforms.uMottleFreq.value = 3.2 / size;
      this.hull.geometry.dispose();
      this.hull.geometry = this.cut.geometry = new BufferGeometry();
      if (this.chosen) this.selected = true;
      this.refreshWire();
    }
    this.setTone(tone);
  }

  /** A shade for every face, or plain plaster. */
  setTone(tone?: Float32Array) {
    if (!tone && !this.toned) return this.view.invalidate();
    const region = this.surface.geometry.getAttribute('region') as BufferAttribute;
    const a = region.array as Float32Array;
    for (let f = 0; f < a.length / 3; f++) a[f * 3] = a[f * 3 + 1] = a[f * 3 + 2] = tone ? tone[f] : 1;
    region.needsUpdate = true;
    this.toned = !!tone;
    this.view.invalidate();
  }

  set selected(value: boolean) {
    this.chosen = value;
    this.outlined();
    if (value && !this.hull.geometry.getAttribute('position')) {
      const g = this.hull.geometry;
      g.setAttribute('position', new BufferAttribute(this.mesh.positions, 3));
      g.setIndex(new BufferAttribute(this.mesh.indices, 1));
      g.computeVertexNormals();
    }
    this.view.invalidate();
  }

  private outlined() {
    const open = this.faint || this.shading === 'wire' || this.shading === 'xray';
    this.hull.visible = this.chosen;
    this.hull.material = open ? cutOutlineMaterial : outlineMaterial;
    this.cut.visible = this.chosen && open;
  }

  set matrix(m: ArrayLike<number>) {
    this.group.matrix.fromArray(m as number[]);
    this.group.matrixWorldNeedsUpdate = true;
    // A mirrored object needs nothing: three turns its faces the right way.
    this.view.invalidate();
  }

  /** Moves the corners without new shading: cheap enough for every frame of a drag. */
  move(positions: Float32Array) {
    const flat = this.surface.geometry.getAttribute('position') as BufferAttribute;
    const a = flat.array as Float32Array;
    const { indices } = this.mesh;
    for (let i = 0; i < indices.length; i++) {
      const v = indices[i] * 3;
      a[i * 3] = positions[v];
      a[i * 3 + 1] = positions[v + 1];
      a[i * 3 + 2] = positions[v + 2];
    }
    flat.needsUpdate = true;
    if (this.own) this.wire.setEdges(positions, this.own);
    this.view.invalidate();
  }

  /** Edges to show in every shading, or none to follow the shading again. */
  set editing(edges: Uint32Array | undefined) {
    this.own = edges;
    this.refreshWire();
    this.view.invalidate();
  }

  set ghost(value: boolean) {
    this.faint = value;
    this.setShading(this.shading);
  }

  setShading(shading: Shading) {
    this.shading = shading;
    const clear = shading === 'wire' || shading === 'xray';
    this.surface.visible = shading !== 'wire' && !this.faint;
    this.surface.castShadow = !clear;
    this.material.transparent = shading === 'xray';
    this.material.opacity = shading === 'xray' ? 0.38 : 1;
    this.material.depthWrite = shading !== 'xray';
    this.material.side = shading === 'xray' ? DoubleSide : FrontSide;
    this.material.needsUpdate = true;
    this.outlined();
    this.refreshWire();
    this.view.invalidate();
  }

  refreshWire() {
    const on = this.shading !== 'solid' || this.faint || !!this.own;
    this.wire.visible = on;
    if (!on) return;
    if (!this.own) this.edges ??= edgesOf(this.mesh);
    const edges = this.own ?? this.edges!;
    this.wire.setEdges(this.mesh.positions, edges);
    const bare = this.shading === 'wire' || this.faint;
    this.wire.opacity = (this.faint ? 0.14 : bare ? 0.75 : 0.5) * Math.min(1, Math.max(0.25, Math.sqrt(DENSE / edges.length)));
    this.wire.level = bare && isDark() ? 0.75 : 0;
  }

  dispose() {
    this.group.removeFromParent();
    this.surface.geometry.dispose();
    this.hull.geometry.dispose();
    this.material.dispose();
    this.wire.dispose();
    this.ink.dispose();
    this.view.invalidate();
  }
}

export type Side = 'front' | 'back' | 'right' | 'left' | 'top' | 'bottom' | 'home';
const SIDES: Record<Side, [number, number, number]> = {
  front: [0, -1, 0],
  back: [0, 1, 0],
  right: [1, 0, 0],
  left: [-1, 0, 0],
  top: [0, -0.0001, 1],
  bottom: [0, -0.0001, -1],
  home: [0.62, -0.92, 0.52],
};

/** The colour of X, Y or Z in the current theme, from the tokens. */
export const axisColor = (k: number) => getComputedStyle(document.documentElement).getPropertyValue(`--axis-${'xyz'[k]}`).trim();

export class Viewport {
  readonly scene = new Scene();
  readonly items = new Set<Item>();
  readonly controls: OrbitControls;
  readonly overlay: InkLines;
  camera: PerspectiveCamera | OrthographicCamera;
  /** Called before each frame, for things that follow the view. */
  readonly onFrame = new Set<() => void>();
  private renderer: WebGLRenderer;
  private perspective = new PerspectiveCamera(28, 1, 0.1, 1000);
  private ortho = new OrthographicCamera(-1, 1, 1, -1, 0.1, 1000);
  private rig = new Group();
  private sun = new DirectionalLight(0xffffff, 2.6);
  private ground: Mesh;
  private grid = new Grid();
  private scale = new Scale();
  private sheet: Group;
  private sheetFill: MeshBasicMaterial;
  private queued = false;
  private bounds = new Sphere(new Vector3(), 50);
  private shading: Shading = 'solid';
  private raycaster = new Raycaster();
  private flight?: { from: Vector3; to: Vector3; targetFrom: Vector3; targetTo: Vector3; sizeFrom: number; sizeTo: number; start: number };
  private width = 1;
  private height = 1;

  constructor(readonly canvas: HTMLCanvasElement) {
    // Throws where WebGL is off; the page then says so.
    this.renderer = new WebGLRenderer({ canvas, antialias: true, alpha: true, stencil: true, powerPreference: 'high-performance' });
    const r = this.renderer;
    r.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    r.outputColorSpace = SRGBColorSpace;
    r.toneMapping = NeutralToneMapping;
    r.shadowMap.enabled = true;
    r.shadowMap.type = PCFShadowMap;

    this.camera = this.perspective;
    this.perspective.up.set(0, 0, 1);
    this.ortho.up.set(0, 0, 1);
    // Turning and moving the view does not stop at the edge of the screen.
    // Not while a gizmo or a frame has the mouse: they follow it.
    let turning = false;
    endless(canvas, () => turning && this.controls.enabled);
    const capture = canvas.setPointerCapture.bind(canvas);
    canvas.setPointerCapture = (id) => {
      try {
        capture(id);
      } catch {
        // While the last lock is still ending.
      }
    };
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.addEventListener('start', () => (turning = true));
    this.controls.addEventListener('end', () => (turning = false));
    this.controls.enableDamping = false;
    this.controls.screenSpacePanning = true;
    this.controls.zoomToCursor = true;
    this.controls.mouseButtons = { LEFT: MOUSE.ROTATE, MIDDLE: MOUSE.ROTATE, RIGHT: MOUSE.PAN };
    this.controls.addEventListener('change', () => this.invalidate());
    this.controls.addEventListener('start', () => (this.flight = undefined));

    // The docs' studio, with Z up: a soft key, a sky, a low fill and a rim.
    const sun = this.sun;
    sun.position.set(-2.4, -2.6, 4.2);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    sun.shadow.bias = -0.0002;
    sun.shadow.radius = 9;
    const sky = new HemisphereLight(0xffffff, 0xc9c9c6, 0.62);
    sky.position.set(0, 0, 1);
    const fill = new DirectionalLight(0xffffff, 0.38);
    fill.position.set(-3.2, -2.6, 0.6);
    const rim = new DirectionalLight(0xffffff, 0.9);
    rim.position.set(2.5, 4.5, 2.2);
    this.rig.add(sun, sun.target, fill, rim);
    this.scene.add(this.rig, sky, this.grid.mesh, this.scale.group);

    this.ground = new Mesh(new PlaneGeometry(1, 1), new ShadowMaterial({ opacity: 0.16, depthWrite: false }));
    this.ground.receiveShadow = true;
    this.ground.raycast = () => {};
    this.ground.renderOrder = -3;
    this.scene.add(this.ground);

    // The cutting plane: a pale sheet with an ink frame.
    this.sheetFill = new MeshBasicMaterial({ transparent: true, opacity: 0.1, side: DoubleSide, depthWrite: false });
    this.sheet = new Group();
    const fillMesh = new Mesh(new PlaneGeometry(1, 1), this.sheetFill);
    fillMesh.raycast = () => {};
    fillMesh.renderOrder = 5;
    this.sheet.add(fillMesh);
    const frame = new InkLines(this.sheet, 'helper');
    frame.setSegments(new Float32Array([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0, -0.5, 0.5, 0, -0.5, -0.5, 0]));
    this.sheet.visible = false;
    this.scene.add(this.sheet);

    this.overlay = new InkLines(this.scene, 'helper', 1, { overlay: true });

    // The camera needs a place before the first frame.
    this.look('home', this.bounds, false);
    this.resize();
    this.retheme();
    // Safari on iPhones can be here before the stylesheet with the axis colours.
    if (document.readyState !== 'complete') window.addEventListener('load', () => this.retheme(), { once: true });
    new ResizeObserver(() => this.resize()).observe(canvas);
    new MutationObserver(() => this.retheme()).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  }

  add(mesh: MeshData): Item {
    const item = new Item(this, mesh);
    item.setShading(this.shading);
    this.items.add(item);
    this.scene.add(item.group);
    return item;
  }

  remove(item: Item) {
    this.items.delete(item);
    item.dispose();
  }

  setShading(shading: Shading) {
    this.shading = shading;
    for (const item of this.items) item.setShading(shading);
  }

  lines(kind: InkKind = 'result', overlay = false): InkLines {
    return new InkLines(this.scene, kind, 1, { overlay });
  }

  /** Shows the cutting plane through `point`, or hides it. */
  setPlane(plane?: { point: number[]; normal: number[] }, size = 1) {
    this.sheet.visible = !!plane;
    if (plane) {
      this.sheet.position.fromArray(plane.point);
      this.sheet.quaternion.setFromUnitVectors(new Vector3(0, 0, 1), new Vector3().fromArray(plane.normal));
      this.sheet.scale.set(size, size, 1);
    }
    this.invalidate();
  }

  /** The sphere around the given items (all visible ones by default). */
  sphere(items: Iterable<Item> = this.items): Sphere {
    const sphere = new Sphere().makeEmpty();
    for (const item of items) {
      if (!item.group.visible || !item.surface.geometry.boundingSphere) continue;
      item.group.updateWorldMatrix(true, false);
      sphere.union(item.surface.geometry.boundingSphere.clone().applyMatrix4(item.group.matrixWorld));
    }
    return sphere.isEmpty() || !(sphere.radius > 0) ? new Sphere(new Vector3(), 50) : sphere;
  }

  /** Where the grid lies (tool pages put it under the model). */
  set floor(z: number) {
    this.origin = [0, 0, z];
  }

  /** Where the axes cross, on the floor. */
  set origin(p: number[]) {
    this.grid.origin.fromArray(p);
    this.ground.position.z = p[2];
    this.invalidate();
  }

  /** What one unit of the scene is, for the lengths along the axes. */
  get unit() {
    return this.scale.unit;
  }
  set unit(unit: Unit) {
    this.scale.unit = unit;
    this.invalidate();
  }

  /** The width of one grid square in words. */
  get gridText() {
    return lengthText(this.gridSize, this.unit);
  }

  /** Moves the camera along with everything in the scene, so the picture stays. */
  shift(by: number[]) {
    this.flight = undefined;
    const d = new Vector3().fromArray(by);
    this.camera.position.add(d);
    this.controls.target.add(d);
    this.controls.update();
    this.invalidate();
  }

  /** Turns to a side and frames `sphere`. */
  look(side: Side | 'keep', sphere = this.sphere(), animate = true) {
    const direction = side === 'keep' ? this.camera.position.clone().sub(this.controls.target).normalize() : new Vector3(...SIDES[side]).normalize();
    const half = Math.tan((this.perspective.fov * Math.PI) / 360) * Math.min(1, this.width / this.height);
    const distance = (sphere.radius * 1.12) / Math.sin(Math.atan(half));
    const target = sphere.center.clone();
    this.fly(target.clone().addScaledVector(direction, distance), target, animate);
  }

  private fly(to: Vector3, target: Vector3, animate: boolean) {
    const from = this.camera.position.clone();
    const size = (d: number) => d * Math.tan((this.perspective.fov * Math.PI) / 360);
    this.flight = { from, to, targetFrom: this.controls.target.clone(), targetTo: target, sizeFrom: this.ortho.top / this.ortho.zoom, sizeTo: size(to.distanceTo(target)), start: performance.now() };
    if (!animate || matchMedia('(prefers-reduced-motion: reduce)').matches) this.flight.start = -1e9;
    this.invalidate();
  }

  private advance() {
    const f = this.flight;
    if (!f) return;
    const t = Math.min(1, (performance.now() - f.start) / 260);
    const e = 1 - (1 - t) ** 3;
    // Along an arc: the direction turns, the distance changes evenly.
    const target = f.targetFrom.clone().lerp(f.targetTo, e);
    const a = f.from.clone().sub(f.targetFrom);
    const b = f.to.clone().sub(f.targetTo);
    const length = a.length() + (b.length() - a.length()) * e;
    const direction = a.normalize().lerp(b.normalize(), e);
    if (direction.lengthSq() < 1e-4) direction.set(0, -1, 0.2);
    this.camera.position.copy(target).addScaledVector(direction.normalize(), length);
    this.controls.target.copy(target);
    this.ortho.zoom = 1;
    this.ortho.top = f.sizeFrom + (f.sizeTo - f.sizeFrom) * e;
    if (t === 1) this.flight = undefined;
    else this.invalidate();
  }

  /** Turns the view by a drag of so many pixels, as a drag in the view does. */
  turn(dx: number, dy: number) {
    this.flight = undefined;
    const target = this.controls.target;
    const at = this.camera.position.clone().sub(target);
    const far = at.length();
    const step = (2 * Math.PI) / this.height;
    const around = Math.atan2(at.y, at.x) - dx * step;
    const down = Math.min(Math.PI - 1e-3, Math.max(1e-3, Math.acos(at.z / far) - dy * step));
    this.camera.position.set(Math.sin(down) * Math.cos(around), Math.sin(down) * Math.sin(around), Math.cos(down)).multiplyScalar(far).add(target);
    this.controls.update();
    this.invalidate();
  }

  get orthographic() {
    return this.camera === this.ortho;
  }

  set orthographic(value: boolean) {
    const next = value ? this.ortho : this.perspective;
    if (next === this.camera) return;
    const k = Math.tan((this.perspective.fov * Math.PI) / 360);
    const offset = this.camera.position.clone().sub(this.controls.target);
    if (value) {
      this.ortho.top = offset.length() * k;
      this.ortho.zoom = 1;
    } else offset.setLength(this.ortho.top / this.ortho.zoom / k);
    next.position.copy(this.controls.target).add(offset);
    this.camera = next;
    this.controls.object = next;
    this.controls.update();
    this.invalidate();
  }

  // ------------------------------------------------------------- picking

  /** Canvas pixels to −1..1. */
  ndc(x: number, y: number) {
    return new Vector2((x / this.width) * 2 - 1, 1 - (y / this.height) * 2);
  }

  get size() {
    return { width: this.width, height: this.height };
  }

  ray(x: number, y: number) {
    this.camera.updateMatrixWorld();
    this.raycaster.setFromCamera(this.ndc(x, y), this.camera);
    return this.raycaster.ray;
  }

  pick(x: number, y: number, items: Iterable<Item> = this.items): { item: Item; face: number; point: Vector3 } | undefined {
    this.ray(x, y);
    const targets = [...items].filter((i) => i.group.visible).map((i) => i.surface);
    const hit = this.raycaster.intersectObjects(targets, false)[0];
    return hit ? { item: hit.object.userData.item as Item, face: hit.faceIndex!, point: hit.point } : undefined;
  }

  /** World units per CSS pixel at a point. */
  unitsPerPixel(at: Vector3) {
    if (this.orthographic) return (this.ortho.top * 2) / this.ortho.zoom / this.height;
    return (2 * Math.tan((this.perspective.fov * Math.PI) / 360) * at.distanceTo(this.camera.position)) / this.height;
  }

  /** A world point in canvas pixels. */
  project(p: Vector3) {
    const q = p.clone().project(this.camera);
    return { x: ((q.x + 1) / 2) * this.width, y: ((1 - q.y) / 2) * this.height, behind: q.z > 1 };
  }

  /** Where the pointer's ray meets the plane through `point` that faces the camera. */
  onScreenPlane(x: number, y: number, point: Vector3): Vector3 {
    const normal = this.camera.getWorldDirection(new Vector3());
    const out = new Vector3();
    return this.ray(x, y).intersectPlane(new ThreePlane().setFromNormalAndCoplanarPoint(normal, point), out) ?? point.clone();
  }

  // ------------------------------------------------------------- drawing

  private resize() {
    this.width = Math.max(1, this.canvas.clientWidth);
    this.height = Math.max(1, this.canvas.clientHeight);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(this.width, this.height, false);
    // At once: a resized canvas is blank until it is drawn.
    this.draw();
  }

  /** The colour behind the transparent canvas. */
  private paper() {
    for (let el: Element | null = this.canvas; el; el = el.parentElement) {
      const color = getComputedStyle(el).backgroundColor;
      if (!/^(transparent|rgba\(.*, 0\))$/.test(color)) return color;
    }
    return '#fff';
  }

  private retheme() {
    const dark = isDark();
    outline.uInk.value.set(dark ? 0xffffff : 0x000000);
    this.sheetFill.color.set(dark ? 0xffffff : 0x000000);
    (this.ground.material as ShadowMaterial).opacity = dark ? 0.4 : 0.16;
    // The engine's red and green on dark; on light the deeper ones, which stay readable there.
    this.grid.paint(dark, dark ? ['#e63333', '#33e633'] : [axisColor(0), axisColor(1)]);
    this.scale.paint(dark ? '#a3a3a3' : '#6b6b6b', this.paper());
    for (const item of this.items) item.refreshWire();
    this.invalidate();
  }

  /** The width of one grid square, in the units of the scene. */
  get gridSize() {
    return this.grid.size;
  }

  invalidate() {
    if (this.queued) return;
    this.queued = true;
    requestAnimationFrame(() => {
      this.queued = false;
      this.draw();
    });
  }

  /** How deep in the view the nearest visible point of the floor is. */
  private floorDepth() {
    const [forward, up] = [this.camera.getWorldDirection(new Vector3()), new Vector3().setFromMatrixColumn(this.camera.matrixWorld, 1)];
    const k = Math.tan((this.perspective.fov * Math.PI) / 360);
    const height = this.grid.origin.z - this.camera.position.z;
    const depths = [-k, k].map((e) => height / (forward.z + up.z * e)).filter((d) => d > 0);
    return Math.min(...depths, Infinity);
  }

  private draw() {
    this.advance();
    const sphere = (this.bounds = this.sphere());
    const camera = this.camera;
    const target = this.controls.target;
    camera.lookAt(target);
    const distance = camera.position.distanceTo(target);
    const far = distance + camera.position.distanceTo(sphere.center) + sphere.radius * 4;
    if (camera === this.ortho) {
      this.ortho.right = (this.ortho.top * this.width) / this.height;
      this.ortho.left = -this.ortho.right;
      this.ortho.bottom = -this.ortho.top;
      camera.near = -far;
      camera.far = far * 2;
    } else {
      this.perspective.aspect = this.width / this.height;
      // As far out as it can be, for exact depth, but before the models, the gizmo and the floor in view.
      camera.updateMatrixWorld();
      const nearest = Math.min(distance * 0.6, camera.position.distanceTo(sphere.center) - sphere.radius * 6, this.floorDepth() * 0.9);
      camera.near = Math.max(distance / 400, nearest);
      camera.far = far * 6;
    }
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    camera.matrixWorldInverse.copy(camera.matrixWorld).invert();
    this.grid.update(camera, this.width, this.height, this.renderer.getPixelRatio(), this.unitsPerPixel(target));
    this.scale.update(camera, this.grid.origin, target, this.unitsPerPixel(target), this.width, this.height);

    // The studio follows the view around the vertical axis and fits its shadow to the scene.
    const away = camera.position.clone().sub(target);
    this.rig.position.copy(sphere.center);
    this.rig.rotation.z = Math.atan2(away.y, away.x) + Math.PI / 2;
    const r = sphere.radius;
    this.sun.position.set(-2.4, -2.6, 4.2).setLength(r * 4);
    this.sun.target.position.set(0, 0, 0);
    this.sun.shadow.normalBias = r * 0.012;
    const s = this.sun.shadow.camera;
    s.left = s.bottom = -r * 1.5;
    s.right = s.top = r * 1.5;
    s.near = r;
    s.far = r * 9;
    s.updateProjectionMatrix();
    this.ground.scale.setScalar(r * 12);
    this.ground.position.x = sphere.center.x;
    this.ground.position.y = sphere.center.y;
    this.ground.visible = this.shading === 'solid' || this.shading === 'edges';

    outline.uSize.value.set(this.width, this.height);
    inkPixelRatio.value = this.renderer.getPixelRatio();
    this.scene.updateMatrixWorld();
    for (const f of this.onFrame) f();
    this.renderer.render(this.scene, camera);
  }

  /** A small picture of the current view, for the list of projects. */
  snapshot(width = 320, height = 200): string {
    this.draw();
    const out = document.createElement('canvas');
    out.width = width;
    out.height = height;
    const c = out.getContext('2d')!;
    c.fillStyle = isDark() ? '#242424' : '#dcdcda';
    c.fillRect(0, 0, width, height);
    const [w, h] = [this.canvas.width, this.canvas.height];
    const k = Math.max(width / w, height / h);
    c.drawImage(this.canvas, (width - w * k) / 2, (height - h * k) / 2, w * k, h * k);
    return out.toDataURL('image/webp', 0.8);
  }
}

export { Matrix4, Object3D, Vector3 };

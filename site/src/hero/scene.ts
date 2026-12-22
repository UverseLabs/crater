// The hero: a planetoid under a low, drifting sun, carved live by Crater.
// Impactors (closed meshes: spheres, cubes, pyramids, tori, ...) sink into
// the body and rise out of it on sine waves, turning slowly; every update is
// one robust surface Boolean (difference) recomputed in a worker. Three
// lanes: with WebGPU the result stays in GPU buffers and the worker draws it
// there (GPU), or comes back to be drawn here (GPU -> CPU); without it the
// CPU engine carves it. The scene draws at the display's rate; the Boolean
// lands at up to 30 updates a second, and the impactor ghosts are drawn
// where the Boolean on screen put them.
//
// Pointer: over the body the visitor's own impactor follows it and carves
// as it moves (src/hero/cursor.ts); holding grows it and morphs its shape.
// A right-drag, a shift-drag or a drag in the dark turns the body; on touch
// one finger carves, a long press grows and morphs, two fingers turn it, and
// a swipe up or down scrolls the page.
import {
  AdditiveBlending,
  AgXToneMapping,
  BufferAttribute,
  BufferGeometry,
  ClampToEdgeWrapping,
  Color,
  DataTexture,
  DirectionalLight,
  DynamicDrawUsage,
  Group,
  HemisphereLight,
  LinearFilter,
  Matrix4,
  Mesh,
  PCFShadowMap,
  PerspectiveCamera,
  Ray,
  Raycaster,
  RepeatWrapping,
  RGBAFormat,
  Scene,
  ShaderMaterial,
  Sphere,
  SRGBColorSpace,
  Vector2,
  Vector3,
  Vector4,
  WebGLRenderer,
} from 'three';
import { lightKm } from '../lib/light';
import { NIGHT_SURFACE, plaster } from '../lib/plate';
import { COMPRESS_GLSL, PostPipeline, compressUniform, type PostLook } from '../lib/render/post';
import { externalLoad, FRAME_BUDGET } from '../live/controller';
import { modePicker } from '../live/modes';
import type { Lane } from '../live/protocol';
import { timing } from '../live/timing';
import { quality } from '../lib/render/quality';
import { installSoftShadows } from '../lib/render/shadows';
import { bodyRadius, makeBody, MOON_MAP_HEIGHT, MOON_MAP_WIDTH, moonMap, moonShader } from './body';
import { interiorShader } from './interior';
import { CursorImpactor } from './cursor';
import { Impactors, type ImpactorSet, type PlacedImpactor } from './impactors';
import { morphMeshById } from './morph';
import { BOUNCE } from './protocol';
import type { CarveResult, FrameState, GhostShape, GhostState, HeroLane, HeroPresented, HeroRequest, HeroResponse, OpenResult, RenderSettings, ResidentImpactor } from './protocol';
import { KINDS, unitShape } from './shapes';

installSoftShadows();

const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const LANE_NAMES: Record<HeroLane, string> = { resident: 'GPU', gpu: 'GPU → CPU', cpu: 'CPU' };
/** Booleans per second at most; the render runs at the display's rate. */
const UPDATE_HZ = 30;
/** Seconds of the animation clock shown as the reduced-motion still. */
const STILL_TIME = 4.2;
const BODY_COLOR = 0xa4a4a0;

/** The sun: a waxing gibbous Moon, lit from the viewer's right (view-space
 * azimuth and elevation, rad), so the maria read and the terminator still
 * rakes the western craters. */
const SUN_AZ = 0.3;
const SUN_EL = 0.12;
/** How far the body rocks about the near side at rest (rad). */
const LIBRATION = { yaw: 0.12, pitch: 0.07 };

/** The Moon's albedo map as a texture: linear, wrapping round in longitude,
 * no mipmaps (the resident lane samples level 0 alike). */
function moonTexture(data: Uint8Array, width: number, height: number) {
  const t = new DataTexture(data, width, height, RGBAFormat);
  t.magFilter = LinearFilter;
  t.minFilter = LinearFilter;
  t.wrapS = RepeatWrapping;
  t.wrapT = ClampToEdgeWrapping;
  t.generateMipmaps = false;
  t.needsUpdate = true;
  return t;
}
/** `?heroLevel=5|6` pins the body's detail (for measuring the lanes alike). */
/** QA: ?heroPlanner=0 plans the resident lane in the drawing worker. */
const PLANNER = new URLSearchParams(location.search).get('heroPlanner') !== '0';
const PINNED_LEVEL = ((l) => (l === 5 || l === 6 ? l : 0))(Number(new URLSearchParams(location.search).get('heroLevel')));
/** `?heroTrace=1` records every frame (QA: scripts/qa-hero-perf.mjs). */
const TRACE = new URLSearchParams(location.search).has('heroTrace');
interface TraceFrame {
  /** Main-thread time, the lane and what is on screen. */
  t: number;
  lane: HeroLane;
  showing: string;
  /** The visitor's tool as the Boolean on screen cut it: size (0: none). */
  tool: number;
  /** The tool's ghost: size and strength. */
  ghost: number;
  ghostStrength: number;
  /** Every ghost slot: role initial, size and strength (identity swaps show). */
  slots: string;
}
// `booleans[].ms` is the uniform clock (cut taken to result on screen);
// `workMs` is Crater's work in the worker alone.
const trace = TRACE ? { frames: [] as TraceFrame[], presented: [] as number[], booleans: [] as { t: number; ms: number; workMs: number; planMs?: number; lane: HeroLane; blockMs: number }[] } : null;
if (trace) (window as unknown as { __heroTrace: unknown }).__heroTrace = trace;

class HeroWorker {
  private worker = new Worker(new URL('./hero.worker.ts', import.meta.url), { type: 'module' });
  private next = 1;
  private pending = new Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void }>();
  constructor(onPresented: (message: HeroPresented) => void) {
    this.worker.onmessage = (event: MessageEvent<HeroResponse | HeroPresented>) => {
      const data = event.data;
      if (!('id' in data)) return onPresented(data);
      const reply = data;
      const entry = this.pending.get(reply.id);
      if (!entry) return;
      this.pending.delete(reply.id);
      if (reply.ok) entry.resolve(reply.value);
      else entry.reject(new Error(reply.error));
    };
  }
  call<T>(req: HeroRequest, transfer: Transferable[] = []): Promise<T> {
    const id = this.next++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve: resolve as (v: unknown) => void, reject });
      this.worker.postMessage({ id, req }, transfer);
    });
  }
  /** A frame for the resident renderer (the latest one wins). */
  frame(state: FrameState) {
    this.worker.postMessage({ frame: state });
  }
  terminate() {
    this.worker.terminate();
  }
}

/** Index and vertex buffers that grow, reused across Boolean updates. */
class LiveGeometry {
  readonly geometry = new BufferGeometry();
  private vertexCapacity = 0;
  private indexCapacity = 0;

  constructor() {
    this.geometry.boundingSphere = new Sphere(new Vector3(), 1.6);
  }

  set(r: { positions: Float32Array; normals: Float32Array; ao: Uint8Array; bounce: Uint8Array; indices: Uint32Array }) {
    const vertices = r.positions.length / 3;
    const g = this.geometry;
    if (vertices > this.vertexCapacity || r.indices.length > this.indexCapacity) {
      this.vertexCapacity = Math.max(this.vertexCapacity, Math.ceil(vertices * 1.3));
      this.indexCapacity = Math.max(this.indexCapacity, Math.ceil(r.indices.length * 1.3));
      g.dispose();
      const attribute = (array: Float32Array | Uint8Array, size: number, normalized = false) =>
        new BufferAttribute(array, size, normalized).setUsage(DynamicDrawUsage);
      g.setAttribute('position', attribute(new Float32Array(this.vertexCapacity * 3), 3));
      g.setAttribute('normal', attribute(new Float32Array(this.vertexCapacity * 3), 3));
      g.setAttribute('aoValue', attribute(new Uint8Array(this.vertexCapacity), 1, true));
      g.setAttribute('bounce', attribute(new Uint8Array(this.vertexCapacity), 1, true));
      g.setIndex(new BufferAttribute(new Uint32Array(this.indexCapacity), 1).setUsage(DynamicDrawUsage));
    }
    const put = (name: 'position' | 'normal' | 'aoValue' | 'bounce', data: Float32Array | Uint8Array) => {
      const a = g.getAttribute(name) as BufferAttribute;
      (a.array as Float32Array | Uint8Array).set(data);
      a.clearUpdateRanges();
      a.addUpdateRange(0, data.length);
      a.needsUpdate = true;
    };
    put('position', r.positions);
    put('normal', r.normals);
    put('aoValue', r.ao);
    put('bounce', r.bounce);
    const index = g.getIndex()!;
    (index.array as Uint32Array).set(r.indices);
    index.clearUpdateRanges();
    index.addUpdateRange(0, r.indices.length);
    index.needsUpdate = true;
    g.setDrawRange(0, r.indices.length);
  }
}

/** The Moon's outline for the ghosts: centre (world) and limb radius. */
const ghostMoon = { value: new Vector4(0, 0, 0, 1) };

/** The impactor's ghost: a faint additive glass rim, so the tool of the
 * Boolean shows as a silhouette over the surface and over the cut. It draws
 * only where its view ray meets the Moon: past the limb it adds nothing, so
 * no grey shape hangs in space (a shape standing mostly out of the surface
 * fades out as well, see fadeGhosts). */
function ghostMaterial() {
  return new ShaderMaterial({
    uniforms: { strength: { value: 0 }, uMoon: ghostMoon, uCompress: compressUniform },
    vertexShader: /* glsl */ `
      varying vec3 vN;
      varying vec3 vV;
      varying vec3 vW;
      void main() {
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vN = normalize(normalMatrix * normal);
        vV = -mv.xyz;
        vW = (modelMatrix * vec4(position, 1.0)).xyz;
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: /* glsl */ `
      uniform float strength;
      uniform vec4 uMoon;
      uniform float uCompress;
      varying vec3 vN;
      varying vec3 vV;
      varying vec3 vW;
      void main() {
        float facing = abs(dot(normalize(vN), normalize(vV)));
        float rim = pow(1.0 - facing, 3.0);
        // How near the view ray passes the Moon's centre: past the limb
        // (space behind) the ghost adds nothing.
        vec3 ray = normalize(vW - cameraPosition);
        vec3 toMoon = uMoon.xyz - cameraPosition;
        float miss = length(toMoon - ray * dot(toMoon, ray));
        float over = 1.0 - smoothstep(0.975 * uMoon.w, 0.995 * uMoon.w, miss);
        gl_FragColor = vec4(vec3(0.9 * rim * over) * strength, 1.0);
        ${COMPRESS_GLSL}
      }`,
    transparent: true,
    depthWrite: false,
    blending: AdditiveBlending,
  });
}

/** Ghost geometry per impactor shape (its code). */
const ghostGeometries = new Map<number, BufferGeometry>();
/** Ghost codes of visitor shapes: this plus the morph mesh id. */
const MORPH_GHOST = 1_000_000;
function ghostGeometry(code: number) {
  let g = ghostGeometries.get(code);
  if (!g) {
    const shape = code >= MORPH_GHOST ? morphMeshById(code - MORPH_GHOST) : unitShape(KINDS[code]);
    g = new BufferGeometry();
    g.setAttribute('position', new BufferAttribute(shape.positions, 3));
    g.setAttribute('normal', new BufferAttribute(shape.normals, 3));
    g.setIndex(new BufferAttribute(shape.indices, 1));
    g.boundingSphere = new Sphere(new Vector3(), 2);
    ghostGeometries.set(code, g);
  }
  return g;
}

const ghostCode = (p: PlacedImpactor) => (p.mesh >= 0 ? MORPH_GHOST + p.mesh : p.code);

/** Shape frame to body space: the transpose of `rot`, scaled, at the centre. */
function placedMatrix(p: { rot: number[]; size: number; centre: [number, number, number] }, out = new Matrix4()) {
  const [ax, ay, az, bx, by, bz, ex, ey, ez] = p.rot;
  const s = p.size;
  const [cx, cy, cz] = p.centre;
  return out.set(ax * s, bx * s, ex * s, cx, ay * s, by * s, ey * s, cy, az * s, bz * s, ez * s, cz, 0, 0, 0, 1);
}

function toResident(p: PlacedImpactor): ResidentImpactor {
  return { code: p.code, size: p.size, centre: p.centre, rot: [...p.rot], rim: p.rim, floor: p.floor, params: [...p.params], core: p.role === 'auto' ? 0 : 1 };
}

/** One ghost: an impactor of the Boolean on screen, followed by its id (a
 * ghost never jumps to another impactor when the set changes). */
interface Ghost {
  /** The impactor's id, while it is in the Boolean on screen. */
  id: number;
  /** In the Boolean on screen; else it fades out where it was. */
  alive: boolean;
  placed: PlacedImpactor | null;
  strength: number;
  /** How much of the shape's height stands above the surface (0 to 1). */
  exposed: number;
  mesh: Mesh;
}

/** The share of an impactor's height above the surface it cuts. */
function exposure(p: PlacedImpactor): number {
  const out = Math.hypot(p.centre[0], p.centre[1], p.centre[2]) + p.reach - p.rim;
  return Math.max(0, Math.min(1, out / (2 * p.reach || 1)));
}

function renderSettings(): RenderSettings {
  const t = quality.settings;
  return {
    // Always multisampled: the WebGL path antialiases on every tier too.
    samples: 4,
    ao: t.ao && t.post,
    shadowMap: t.heroShadowMap,
    search: t.shadowSearch,
    filter: t.shadowFilter,
    octaves: quality.compiled.samples > 0 ? 3 : 2,
  };
}

export interface HeroOptions {
  /** The hero section (gets `is-lit` when the body first draws). */
  hero: HTMLElement;
  canvas: HTMLCanvasElement;
  /** Where the live readout goes. */
  readout: HTMLElement;
}

export class HeroScene {
  private renderer: WebGLRenderer;
  private scene = new Scene();
  private camera = new PerspectiveCamera(18, 1, 1, 30);
  private pivot = new Group();
  private sun = new DirectionalLight(0xffffff, 5.4);
  private live = new LiveGeometry();
  private body: Mesh;
  /** The Moon's albedo map (src/hero/body.ts), baked off this thread. */
  private moon = { value: moonTexture(new Uint8Array([0, 0, 255, 255]), 1, 1) };
  private ghosts: Ghost[] = [];
  /** The visitor's impactor, under the pointer. */
  private cursor = new CursorImpactor();
  /** The pointer over the canvas (client px), while it can carve. */
  private pointer: { x: number; y: number } | null = null;
  /** The visitor's shape last sent to the worker (its morph key). */
  /** Visitor ghost shapes the worker has (codes). */
  private sentShapes = new Set<number>();
  /** A press on the body: a short one places the tool, a long one grows it. */
  private down: { x: number; y: number; at: number } | null = null;
  private carving = false;
  private carveAgain = false;
  private post = new PostPipeline();
  private impactors = new Impactors();
  private worker?: HeroWorker;
  private lane: HeroLane = 'cpu';
  private adapter: string | null = null;
  private gpuIssue: OpenResult['gpuIssue'];
  private level = 6;
  /** The resident lane's canvas (the worker draws into it), once attached. */
  private gpuCanvas: HTMLCanvasElement | null = null;
  /** What is on screen: this page's WebGL drawing, or the worker's. */
  private showing: 'webgl' | 'resident' = 'webgl';
  /** The worker holds a resident result to draw. */
  private residentMesh = false;
  private presentedStamps: number[] = [];
  /** Crater's work per update in the worker (steers the detail level). */
  private workMs: number[] = [];
  /** WebGL lanes' results handed to the renderer, waiting to be on screen
   * (`drawn`: a frame has drawn it). A result replaced before any frame drew
   * it never reached the screen and is not timed. */
  private awaitingShow: { sampled: number; drawn: boolean; lane: HeroLane; workMs: number }[] = [];
  /** Resident results a worker without animation frames reported done on
   * the GPU (absolute ms); stamped at the page's next animation frame. */
  private fencedShow: { shown: number; sampled: number; workMs: number; blockMs: number; planMs: number }[] = [];
  /** The resident lane's last result, until the worker says it is shown. */
  /** Booleans waiting for the next frame to take their cut. */
  private frameWaiters: (() => void)[] = [];

  private time = 0;
  private last = 0;
  private raf = 0;
  private visible = false;
  private running = false;
  private pumping = false;
  private lit = false;
  private disposed = false;
  private viewShift = 0;

  // Orbit, with inertia; at rest the Moon's near side faces the viewer.
  private yaw = 0;
  private pitch = 0;
  private yawVelocity = 0;
  private pitchVelocity = 0;
  // Sun: azimuth / elevation in view space, eased toward a target.
  private sunAz = SUN_AZ;
  private sunEl = SUN_EL;
  /** A gentle lean of the sun toward the pointer. */
  private sunBias = { az: 0, el: 0 };

  private hover = false;
  private drag: { mode: 'orbit' | 'touch'; x: number; y: number; id: number } | null = null;
  private touches = new Map<number, { x: number; y: number }>();
  private holdTimer = 0;
  private raycaster = new Raycaster();

  // Readout.
  private booleanMs: number[] = [];
  private updateStamps: number[] = [];
  private frameStamps: number[] = [];
  private triangles = 0;
  private shownAt = 0;
  private failures = 0;

  constructor(private options: HeroOptions) {
    const { canvas } = options;
    this.renderer = new WebGLRenderer({ canvas, antialias: !quality.settings.post, alpha: false, powerPreference: 'high-performance' });
    const r = this.renderer;
    r.setPixelRatio(Math.min(devicePixelRatio, quality.settings.pixelRatio));
    r.outputColorSpace = SRGBColorSpace;
    r.toneMapping = AgXToneMapping;
    r.shadowMap.enabled = true;
    r.shadowMap.type = PCFShadowMap;
    this.scene.background = new Color(0x000000);

    // Light: one low sun with soft-edged (PCSS) shadows, earthshine, and a
    // faint rims from behind so the night limb does not vanish.
    const map = quality.settings.heroShadowMap;
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(map, map);
    this.sun.shadow.bias = -0.00015;
    this.sun.shadow.normalBias = 0.008;
    this.sun.shadow.radius = 5 * (map / 4096);
    const reach = 1.5;
    Object.assign(this.sun.shadow.camera, { left: -reach, right: reach, top: reach, bottom: -reach, near: 4, far: 8 });
    this.scene.add(this.sun, this.sun.target);
    this.scene.add(new HemisphereLight(0x9a9a9a, 0x000000, 0.07));
    const rim = new DirectionalLight(0xffffff, 0.16);
    rim.position.set(2.5, 1.5, -5);
    // A second, fainter rim from behind and below closes the outline where
    // the terminator wraps under the body, so the limb reads as a sphere.
    const under = new DirectionalLight(0xffffff, 0.22);
    under.position.set(-1.5, -3, -5);
    this.scene.add(rim, under);

    const uniforms: Record<string, { value: unknown }> = {
      uAoIndirect: { value: 1 },
      uAoDirect: { value: 0.35 },
      uIsoCount: { value: 0 },
      uOriented: { value: 0 },
      uExplode: { value: 0 },
      uMoonMap: this.moon,
    };
    const material = plaster(BODY_COLOR, {}, uniforms, { ...NIGHT_SURFACE, micro: 0.0016, microFreq: 90, mottle: 0.4, mottleFreq: 1.7, craters: { freq: 8, slope: 1 }, bounce: BOUNCE });
    // The Moon's baked albedo (src/hero/body.ts): maria, rays and young
    // craters, as in the resident renderer's shader.
    const compile = material.onBeforeCompile.bind(material);
    const key = material.customProgramCacheKey.bind(material);
    material.customProgramCacheKey = () => `${key()}:moon:interior`;
    material.onBeforeCompile = (shader, renderer) => {
      compile(shader, renderer);
      const before = shader.fragmentShader;
      shader.fragmentShader = before
        .replace('float surfaceMottle() {', `${moonShader('glsl')}
${interiorShader('glsl')}
float surfaceMottle() {`)
        .replace(
          '  float m = craterFbm(vObj * uMottleFreq, 2);\n  float maria = smoothstep(0.37, 0.45, m);',
          '  vec4 moon = heroMoon(vObj);\n  cfGrad *= moon.b;\n  cfAlbedo *= moon.b;',
        )
        .replace('return (1.0 - uMottle * maria) * (1.0 + 0.3 * mid + 0.14 * fine)', 'return heroAlbedo(moon) * (1.0 + 0.5 * mid + 0.3 * fine)');
      // The visitor's cut walls (the worker flags them 255, automatic
      // craters' walls 254: Boolean provenance, else the impactor's surface)
      // show the interior's shells; the hot ones glow. Both replacements or
      // neither, so a three.js change leaves the hero lit, not broken.
      const mottled = shader.fragmentShader.replace(
        'diffuseColor.rgb *= surfaceMottle();',
        `diffuseColor.rgb *= surfaceMottle();
vec3 heroEmit = vec3(0.0);
float heroCool = 1.0;
if (vBounce > 0.998) {
  vec4 heroL = heroLayer(vObj);
  diffuseColor.rgb = mix(heroL.rgb, diffuseColor.rgb, heroL.a);
  heroEmit = heroGlow(vObj);
  heroCool = 1.0 - heroHot(vObj);
}`,
      );
      const emitted = mottled
        .replace('outgoingLight = mix(outgoingLight, vec3(0.012), ink);', 'outgoingLight += heroEmit; outgoingLight = mix(outgoingLight, vec3(0.012), ink);')
        // Glowing rock has no sheen: the sun's specular would grey it.
        .replace(
          'reflectedLight.directDiffuse *= mix(1.0, occlusion, uAoDirect);',
          `reflectedLight.directDiffuse *= mix(1.0, occlusion, uAoDirect);
reflectedLight.directSpecular *= heroCool;
reflectedLight.indirectSpecular *= heroCool;`,
        );
      if (mottled !== shader.fragmentShader && emitted.includes('outgoingLight += heroEmit')) shader.fragmentShader = emitted;
      else console.info('Crater hero: the interior is not in the WebGL shader');
      if (!shader.fragmentShader.includes('heroAlbedo(moon) *')) console.info('Crater hero: the Moon map is not in the WebGL shader');
    };
    this.body = new Mesh(this.live.geometry, material);
    this.body.castShadow = true;
    this.body.receiveShadow = true;
    this.body.frustumCulled = false;
    this.pivot.add(this.body);
    this.scene.add(this.pivot);
    // Big automatic impactors come back where they show: in view, lit or
    // on the terminator.
    this.impactors.favour = (x, y, z) => {
      const v = new Vector3(x, y, z).applyQuaternion(this.pivot.quaternion);
      const lit = v.dot(this.sun.position.clone().normalize());
      return v.z > 0.35 && Math.abs(v.y) < 0.7 && lit > -0.15 && lit < 0.8;
    };

    this.resize();
    new ResizeObserver(() => {
      this.resize();
      this.requestFrame();
    }).observe(canvas);
    quality.onChange(() => {
      this.renderer.setPixelRatio(Math.min(devicePixelRatio, quality.settings.pixelRatio));
      this.resize();
      if (this.gpuCanvas) void this.worker?.call({ op: 'settings', settings: renderSettings() });
    });
    new IntersectionObserver((entries) => {
      for (const e of entries) this.visible = e.isIntersecting;
      this.update();
    }).observe(canvas);
    document.addEventListener('visibilitychange', () => this.update());
    reducedMotion.addEventListener('change', () => this.update());
    this.bindPointer();
    void this.open();
  }

  /** Horizontal framing offset in fractions of the canvas width. */
  setViewShift(shift: number) {
    this.viewShift = shift;
    this.resize();
    this.requestFrame();
  }

  private resize() {
    const canvas = this.options.canvas;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return;
    this.renderer.setSize(width, height, false);
    this.fitGpuCanvas();
    const cam = this.camera;
    cam.aspect = width / height;
    // Frame the body (radius about 1) at 62% of the view's half height, or
    // of its half width on narrow views.
    const half = Math.tan((cam.fov * Math.PI) / 360);
    const fill = this.viewShift ? 0.6 : 0.74;
    const fitHeight = 1.06 / (fill * half);
    const fitWidth = 1.06 / (fill * half * Math.min(1, cam.aspect));
    const distance = Math.max(fitHeight, fitWidth);
    cam.position.set(0, 0, distance);
    cam.near = distance - 3;
    cam.far = distance + 3;
    cam.lookAt(0, 0, 0);
    if (this.viewShift) cam.setViewOffset(width, height, -this.viewShift * width, 0, width, height);
    else cam.clearViewOffset();
    cam.updateProjectionMatrix();
  }

  // ------------------------------------------------------------- lifecycle

  private async open() {
    const pkg = new URL('live/pkg/', document.baseURI).href;
    let available = false;
    try {
      available = (await fetch(`${pkg}crater_wasm.js`, { method: 'HEAD' })).ok;
    } catch {
      available = false;
    }
    if (!available) return this.staticBody();
    try {
      this.worker = new HeroWorker((message) => this.onPresented(message));
      const gpu = 'gpu' in navigator && !!navigator.gpu;
      // Desktops carve the finer body; others start a level coarser and
      // move up when the device has room.
      this.level = PINNED_LEVEL || (gpu || quality.tier === 'high' ? 6 : 5);
      const opened = await this.worker.call<OpenResult>({ op: 'open', pkg, gpu, level: this.level, planner: PLANNER });
      this.adapter = opened.adapter;
      this.gpuIssue = opened.gpuIssue;
      this.lane = opened.adapter ? 'gpu' : 'cpu';
      // With WebGPU the result stays on the GPU by default.
      if (opened.adapter && (await this.attachResident()) && this.adapter && this.gpuCanvas) this.lane = 'resident';
      this.renderLanes();
      // The worker bakes the Moon's albedo (the resident lane already has).
      void this.worker.call<Uint8Array>({ op: 'moon' }).then((map) => this.setMoon(map), () => this.setMoon(moonMap()));
      await this.carve();
      this.update();
    } catch (error) {
      console.info('Crater hero stays still:', (error as Error).message);
      this.worker?.terminate();
      this.worker = undefined;
      this.staticBody();
    }
  }

  /** The baked albedo map arrives (or is baked here, without the worker). */
  private setMoon(map: Uint8Array) {
    const old = this.moon.value;
    this.moon.value = moonTexture(map, MOON_MAP_WIDTH, MOON_MAP_HEIGHT);
    old.dispose();
    this.requestFrame();
  }

  /** Without the wasm build: the body alone, no live craters, no readout. */
  private staticBody() {
    this.setMoon(moonMap());
    const body = makeBody(5);
    const normals = new Float32Array(body.positions.length);
    const g = new BufferGeometry();
    g.setAttribute('position', new BufferAttribute(body.positions, 3));
    g.setIndex(new BufferAttribute(body.indices, 1));
    g.computeVertexNormals();
    normals.set(g.getAttribute('normal').array as Float32Array);
    this.live.set({ positions: body.positions, normals, ao: new Uint8Array(body.positions.length / 3).fill(255), bounce: new Uint8Array(body.positions.length / 3), indices: body.indices });
    this.options.readout.hidden = true;
    // Nothing is computed here: the page drops its "live in your browser" line.
    this.options.hero.classList.add('is-still');
    this.light();
    this.update();
  }

  /** The resident lane's canvas covers the WebGL one exactly. */
  private fitGpuCanvas() {
    const g = this.gpuCanvas;
    if (!g) return;
    const c = this.options.canvas;
    g.style.left = `${c.offsetLeft}px`;
    g.style.top = `${c.offsetTop}px`;
    g.style.width = `${c.offsetWidth}px`;
    g.style.height = `${c.offsetHeight}px`;
  }

  /** Hands the worker a canvas over the WebGL one for the resident lane. */
  private async attachResident(): Promise<boolean> {
    const canvas = this.options.canvas;
    if (!this.worker || !('transferControlToOffscreen' in canvas)) return false;
    const gpuCanvas = document.createElement('canvas');
    gpuCanvas.className = 'hero-canvas hero-canvas--gpu';
    gpuCanvas.setAttribute('aria-hidden', 'true');
    gpuCanvas.hidden = true;
    canvas.after(gpuCanvas);
    try {
      const offscreen = gpuCanvas.transferControlToOffscreen();
      await this.worker.call({ op: 'attach', canvas: offscreen, settings: renderSettings() }, [offscreen]);
      this.gpuCanvas = gpuCanvas;
      this.fitGpuCanvas();
      return true;
    } catch (error) {
      console.info('Crater hero: the GPU lane draws through the page instead:', (error as Error).message);
      gpuCanvas.remove();
      return false;
    }
  }

  private onPresented(message: HeroPresented) {
    if ('renderError' in message) {
      // A failed canvas still permits readback. Losing the shared device disables both GPU modes.
      console.info('Crater hero: GPU drawing stopped:', message.renderError);
      this.gpuCanvas?.remove();
      this.gpuCanvas = null;
      this.residentMesh = false;
      this.show('webgl');
      if (message.deviceLost) {
        this.adapter = null;
        this.gpuIssue = 'lost';
      }
      if (!this.adapter) this.setLane('cpu');
      else if (this.lane === 'resident') this.setLane('gpu');
      this.renderLanes();
      this.requestCarve();
      return;
    }
    if ('shown' in message) {
      // The resident lane's uniform clock: the worker stamped when the first
      // frame showing the result was on screen, with that result's own work
      // times. A worker without animation frames only knows when the GPU
      // finished the frame; the page's next animation frame stamps those.
      if (message.fence) this.fencedShow.push(message);
      else this.recordShown(message.shown - message.sampled, 'resident', message.workMs, message.blockMs, message.planMs);
      return;
    }
    trace?.presented.push(message.presented);
    // The worker's drawing is what the visitor sees: its GPU time steers the
    // quality tier (pixel ratio, shadows, occlusion) as the WebGL lanes'
    // frame times do.
    if (message.gpuMs > 0 && this.lane === 'resident' && this.showing === 'resident') quality.addGpu(message.gpuMs);
    this.presentedStamps.push(message.presented);
    if (this.presentedStamps.length > 61) this.presentedStamps.shift();
    if (this.lane === 'resident' && this.residentMesh) this.show('resident');
  }

  private show(what: 'webgl' | 'resident') {
    if (this.showing === what) return;
    this.showing = what;
    if (this.gpuCanvas) this.gpuCanvas.hidden = what !== 'resident';
    this.requestFrame();
  }

  private light() {
    if (this.lit) return;
    this.lit = true;
    this.options.hero.classList.add('is-lit');
  }

  private update() {
    if (this.disposed) return;
    const show = this.visible && !document.hidden;
    if (!show) {
      externalLoad.delete('hero');
      this.running = false;
      cancelAnimationFrame(this.raf);
      this.raf = 0;
      return;
    }
    if (reducedMotion.matches) {
      // A still: one Boolean at a settled moment, redrawn on demand.
      this.running = false;
      this.time = STILL_TIME;
      void this.carve().then(() => this.requestFrame());
      return;
    }
    if (!this.running) {
      this.running = true;
      this.last = 0;
      this.raf = requestAnimationFrame(this.frame);
    }
    // The canvas can come into view before the worker is open: the pump
    // then ends at once, so every later update makes sure one is running.
    void this.pump();
  }

  /** One frame when the loop is not running (still mode, resizes). */
  private requestFrame() {
    if (this.running || this.raf || !this.visible) return;
    this.raf = requestAnimationFrame((now) => {
      this.raf = 0;
      this.last = 0;
      this.frame(now, true);
    });
  }

  // ------------------------------------------------------------- Booleans

  /** Booleans back to back, at most UPDATE_HZ a second, while running. */
  private async pump() {
    if (this.pumping) return;
    this.pumping = true;
    try {
      while (this.running && this.worker && !this.disposed) {
        const started = performance.now();
        // Every lane takes its cut at the start of a frame: the result then
        // has the most of a frame to land before the next one draws it.
        await this.nextFrame();
        await this.carve();
        const wait = 1000 / UPDATE_HZ - (performance.now() - started);
        if (wait > 1) await new Promise((r) => setTimeout(r, wait));
      }
    } finally {
      this.pumping = false;
    }
  }

  /** Resolves at the start of the next frame of the running loop (at once
   * when it is not running). */
  private nextFrame(): Promise<void> {
    if (!this.running) return Promise.resolve();
    return new Promise((resolve) => {
      this.frameWaiters.push(resolve);
      // A hidden or stalled loop does not hold the Booleans up.
      setTimeout(resolve, 100);
    });
  }

  /** A Boolean now, or right after the one in flight (pointer-driven
   * updates while the loop is not running). */
  private requestCarve() {
    if (!this.running) void this.carve();
  }

  private async carve() {
    if (!this.worker || this.disposed) return;
    if (this.carving) {
      this.carveAgain = true;
      return;
    }
    this.carving = true;
    try {
      await this.carveOnce();
    } finally {
      this.carving = false;
      // A device loss can request a CPU redraw while a still frame is pending.
      if (this.carveAgain) {
        this.carveAgain = false;
        this.requestCarve();
      }
    }
  }

  private async carveOnce() {
    if (!this.worker) return;
    // The uniform clock starts here, as the cut is taken.
    const sampledAt = performance.now();
    // The tool's placement even while it is stepped aside, so whether it
    // may come back is judged at every update (a scale near 0 keeps it out
    // of the Boolean).
    const set: ImpactorSet = this.impactors.at(this.time, reducedMotion.matches, this.cursor.placement(true));
    this.cursor.blocked = set.cursorBlocked;
    // Visitor shapes the worker has not drawn yet (their ghosts).
    const shapes: GhostShape[] = [];
    for (const p of set.placed) {
      const code = ghostCode(p);
      if (p.mesh < 0 || this.sentShapes.has(code)) continue;
      this.sentShapes.add(code);
      const m = morphMeshById(p.mesh);
      const data = new Float32Array(m.positions.length * 2);
      for (let i = 0; i < m.positions.length / 3; i++) {
        data.set(m.positions.subarray(i * 3, i * 3 + 3), i * 6);
        data.set(m.normals.subarray(i * 3, i * 3 + 3), i * 6 + 3);
      }
      shapes.push({ code, data, indices: m.indices });
    }
    let result: CarveResult;
    try {
      result = await this.worker.call<CarveResult>({
        op: 'carve',
        positions: set.positions,
        indices: set.indices,
        triangleStart: set.triangleStart,
        impactors: set.placed.map(toResident),
        lane: this.lane,
        sampled: performance.timeOrigin + sampledAt,
        shapes,
      });
    } catch (error) {
      // A configuration the robust Boolean declines: keep the last result.
      this.failures++;
      if (this.failures < 4) console.info('Crater hero kept its last frame:', (error as Error).message);
      return;
    }
    if (this.disposed) return;
    if (result.lane === 'resident') {
      this.residentMesh = this.lane === 'resident';
    } else {
      this.live.set(result);
      this.residentMesh = false;
      this.show('webgl');
      // On screen one frame after the next frame draws it (frame()).
      this.awaitingShow = this.awaitingShow.filter((a) => a.drawn);
      this.awaitingShow.push({ sampled: sampledAt, drawn: false, lane: result.lane, workMs: result.ms });
    }
    this.placeGhosts(set);
    // A lane change while this update ran: its figures belong to the old one.
    if (result.lane !== this.lane) return;
    this.triangles = result.triangles;
    this.workMs.push(result.ms);
    if (this.workMs.length > 30) this.workMs.shift();
    this.updateStamps.push(performance.now());
    if (this.updateStamps.length > 31) this.updateStamps.shift();
    (window as unknown as { __heroStats: unknown }).__heroStats = {
      lane: this.lane,
      showing: this.showing,
      level: result.level,
      ms: result.ms,
      shownMs: this.booleanMs[this.booleanMs.length - 1] ?? 0,
      shadeMs: result.shadeMs,
      triangles: result.triangles,
      adapter: this.adapter,
      tier: quality.tier,
      placed: this.impactors.placedCount,
      cursor: { over: this.cursor.over, holding: this.cursor.holding, blocked: this.cursor.blocked, size: +this.cursor.size.toFixed(3) },
    };
    this.adapt(result);
    this.light();
    this.showReadout();
    if (!this.running) this.requestFrame();
  }

  /** One update on the uniform clock: from the cut taken to the first frame
   * showing its result on screen, the same span in every lane. */
  private recordShown(ms: number, lane: HeroLane, workMs: number, blockMs: number, planMs?: number) {
    if (lane !== this.lane || !(ms >= 0)) return;
    this.booleanMs.push(ms);
    if (this.booleanMs.length > 30) this.booleanMs.shift();
    trace?.booleans.push({ t: performance.now(), ms, workMs, planMs, lane, blockMs });
    const stats = (window as unknown as { __heroStats?: { shownMs?: number } }).__heroStats;
    if (stats) stats.shownMs = ms;
    this.showReadout();
  }

  /** Fits the body's detail to the measured Boolean time. */
  private adapt(result: CarveResult) {
    if (this.workMs.length < 16 || !this.worker || PINNED_LEVEL) return;
    const sorted = [...this.workMs].sort((a, b) => a - b);
    const median = sorted[sorted.length >> 1];
    // The hero's carve runs in its own worker: it counts for half in the
    // frame budget the home plates share with it.
    externalLoad.set('hero', Math.min(median, FRAME_BUDGET) * 0.5);
    let level = this.level;
    // Level 5 (20k triangles) is the floor: below it the limb turns
    // faceted, and a GPU round trip costs about the same at any size.
    if (median > 40 && level > 5) level--;
    else if (median < 9 && level < 6 && quality.tier !== 'low') level++;
    if (level === this.level || result.level !== this.level) return;
    this.level = level;
    this.booleanMs = [];
    this.workMs = [];
    void this.worker.call<OpenResult>({ op: 'level', level });
  }

  private makeGhost(): Ghost {
    const mesh = new Mesh(ghostGeometry(0), ghostMaterial());
    mesh.renderOrder = 2;
    mesh.matrixAutoUpdate = false;
    mesh.visible = false;
    this.pivot.add(mesh);
    return { id: -1, alive: false, placed: null, strength: 0, exposed: 0, mesh };
  }

  private placeGhosts(set: ImpactorSet) {
    const byId = new Map<number, Ghost>();
    for (const g of this.ghosts) {
      if (g.alive) byId.set(g.id, g);
      g.alive = false;
    }
    for (const placed of set.placed) {
      // Its own ghost, else one that has faded out, else a new one.
      let ghost = byId.get(placed.id);
      if (!ghost || ghost.alive) ghost = this.ghosts.find((g) => !g.alive && !byId.has(g.id) && g.strength <= 0.004);
      if (!ghost) {
        ghost = this.makeGhost();
        this.ghosts.push(ghost);
      }
      if (ghost.id !== placed.id) ghost.strength = 0;
      ghost.id = placed.id;
      ghost.alive = true;
      ghost.placed = placed;
      ghost.exposed = exposure(placed);
      ghost.mesh.geometry = ghostGeometry(ghostCode(placed));
      placedMatrix(placed, ghost.mesh.matrix);
      ghost.mesh.matrixWorldNeedsUpdate = true;
    }
  }

  /** Ghosts show the Boolean's tools faintly while the visitor is over the
   * hero; the visitor's own shows a little more, and more while it grows.
   * A shape standing mostly out of the surface shows none: its outline would
   * hang in space off the limb. */
  private fadeGhosts(dt: number) {
    const k = 1 - Math.pow(0.004, dt || 0.016);
    for (const ghost of this.ghosts) {
      // Gone from the Boolean: it fades out where it was.
      const role = ghost.alive ? ghost.placed?.role : undefined;
      const cursorShown = this.cursor.over && !this.cursor.blocked;
      const shown = !role ? 0 : role === 'cursor' ? (cursorShown ? (this.cursor.holding ? 0.6 : 0.3) : 0) : this.hover ? (role === 'placed' ? 0.18 : 0.12) : 0;
      const u = Math.max(0, Math.min(1, (ghost.exposed - 0.35) / 0.15));
      const target = shown * (1 - u * u * (3 - 2 * u));
      ghost.strength += (target - ghost.strength) * k;
      if (Math.abs(target - ghost.strength) > 0.01) this.requestFrame();
      ghost.mesh.visible = !!ghost.placed && ghost.strength > 0.004;
      (ghost.mesh.material as ShaderMaterial).uniforms.strength.value = ghost.strength;
    }
  }

  private ghostStates(): GhostState[] {
    const out: GhostState[] = [];
    for (const g of this.ghosts) {
      if (!g.placed || g.strength <= 0.004) continue;
      out.push({ code: ghostCode(g.placed), size: g.placed.size, centre: g.placed.centre, rot: [...g.placed.rot], strength: g.strength });
    }
    return out;
  }

  // ------------------------------------------------------------- frames

  private frame = (now: number, single = false) => {
    if (!single) this.raf = 0;
    if (this.frameWaiters.length) {
      const waiters = this.frameWaiters;
      this.frameWaiters = [];
      for (const w of waiters) w();
    }
    // The uniform clock's end for the WebGL lanes: the result the last frame
    // drew is on screen now.
    if (this.awaitingShow.some((a) => a.drawn)) {
      const at = performance.now();
      for (const a of this.awaitingShow) if (a.drawn) this.recordShown(at - a.sampled, a.lane, a.workMs, 0);
      this.awaitingShow = this.awaitingShow.filter((a) => !a.drawn);
    }
    if (this.fencedShow.length) {
      const at = performance.timeOrigin + performance.now();
      for (const f of this.fencedShow) this.recordShown(Math.max(at, f.shown) - f.sampled, 'resident', f.workMs, f.blockMs, f.planMs);
      this.fencedShow = [];
    }
    const dt = this.last ? Math.min(0.05, (now - this.last) / 1000) : 0;
    this.last = now;
    const still = reducedMotion.matches;
    if (!still && this.running) {
      this.time += dt;
      if (dt) quality.sample(dt * 1000);
    }

    // Orbit: drag velocity, decaying, then libration.
    if (!this.drag || this.drag.mode !== 'orbit') {
      this.yaw += this.yawVelocity;
      this.pitch += this.pitchVelocity;
      this.yawVelocity *= Math.pow(0.04, dt);
      this.pitchVelocity *= Math.pow(0.04, dt);
      // Libration: once a turn has spent itself the body eases back to the
      // near side and rocks gently about it, as the Moon does seen from
      // Earth. It rests while the visitor carves, so the crater stays under
      // the pointer.
      const coasting = Math.abs(this.yawVelocity) > 0.002 || Math.abs(this.pitchVelocity) > 0.002;
      if (!coasting && !this.cursor.over && dt) {
        const turn = 2 * Math.PI;
        this.yaw -= turn * Math.round(this.yaw / turn);
        const t = still ? 0 : this.time;
        const k = 1 - Math.exp(-0.9 * dt);
        this.yaw += (LIBRATION.yaw * Math.sin(t * 0.11) - this.yaw) * k;
        this.pitch += (LIBRATION.pitch * Math.sin(t * 0.083) - this.pitch) * k;
      }
    }
    this.pitch = Math.max(-1.1, Math.min(1.1, this.pitch));
    this.pivot.rotation.set(this.pitch, this.yaw, 0, 'XYZ');

    // The visitor's impactor: under the pointer as the body turns, easing.
    if (this.pointer && this.running) this.aim();
    this.cursor.step(dt, still);

    // Sun: a slow drift along the terminator, leaning a little toward the
    // pointer.
    const drift = { az: SUN_AZ + 0.1 * Math.sin(this.time * 0.07), el: SUN_EL + 0.05 * Math.sin(this.time * 0.05 + 1.3) };
    const target = { az: drift.az + this.sunBias.az, el: drift.el + this.sunBias.el };
    const k = 1 - Math.pow(0.02, dt || 0.016);
    this.sunAz += (target.az - this.sunAz) * k;
    this.sunEl += (target.el - this.sunEl) * k;
    const d = 6;
    this.sun.position.set(
      Math.sin(this.sunAz) * Math.cos(this.sunEl) * d,
      Math.sin(this.sunEl) * d,
      Math.cos(this.sunAz) * Math.cos(this.sunEl) * d,
    );

    this.fadeGhosts(dt);
    this.pivot.updateMatrixWorld();
    const m = this.pivot.matrixWorld.elements;
    ghostMoon.value.set(m[12], m[13], m[14], this.pivot.matrixWorld.getMaxScaleOnAxis());
    const size = this.renderer.getDrawingBufferSize(new Vector2());
    if (this.residentMesh && this.lane === 'resident' && this.worker) {
      // The worker draws the result where it lies, in GPU buffers.
      this.pivot.updateMatrixWorld();
      this.camera.updateMatrixWorld();
      const s = this.sun.position;
      this.worker.frame({
        width: size.x,
        height: size.y,
        view: this.camera.matrixWorldInverse.toArray(),
        proj: this.camera.projectionMatrix.toArray(),
        model: this.pivot.matrixWorld.toArray(),
        camera: [this.camera.position.x, this.camera.position.y, this.camera.position.z],
        sun: [s.x, s.y, s.z],
        time: still ? 0 : this.time,
        grain: quality.settings.post ? quality.settings.grain * 1.1 : 0,
        ghosts: this.ghostStates(),
      });
    }
    if (this.showing === 'webgl') {
      const look: PostLook = { toneMapping: AgXToneMapping, exposure: 1.3, aoRadius: 0.07, aoStrength: 0.7, groundAo: 0, vignette: 0.28, grain: 1.1, opaque: true, compress: true };
      this.post.render(this.renderer, this.scene, this.camera, size.x, size.y, look, still ? 0 : dt);
      if (this.awaitingShow.some((a) => !a.drawn)) {
        for (const a of this.awaitingShow) a.drawn = true;
        // At rest one more frame takes the on-screen stamp.
        if (!this.running) this.requestFrame();
      }
    }

    this.frameStamps.push(now);
    if (this.frameStamps.length > 61) this.frameStamps.shift();
    if (trace && trace.frames.length < 20000) {
      const tool = this.ghosts.find((g) => g.alive && g.placed?.role === 'cursor');
      trace.frames.push({
        t: now,
        lane: this.lane,
        showing: this.showing,
        tool: tool?.placed?.size ?? 0,
        ghost: tool && tool.mesh.visible ? tool.placed!.size : 0,
        ghostStrength: tool?.strength ?? 0,
        slots: this.ghosts.map((g) => (g.mesh.visible && g.placed ? `${g.placed.role[0]}${g.placed.size.toFixed(3)}@${g.strength.toFixed(2)}` : '-')).join(' '),
      });
    }
    if (this.running && !single) this.raf = requestAnimationFrame(this.frame);
  };

  // ------------------------------------------------------------- readout

  private renderLanes() {
    const lanes = this.options.readout.querySelector<HTMLElement>('[data-hero-lanes]');
    if (!lanes) return;
    const available: Lane[] = this.adapter ? (this.gpuCanvas ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit']) : ['cpu'];
    const heroLane = (id: Lane): HeroLane => id === 'emit' ? 'gpu' : id;
    modePicker(lanes, this.lane === 'gpu' ? 'emit' : this.lane, available, {
      supported: ['cpu', 'emit', 'resident'],
      issue: this.gpuIssue,
      blocked: 'This browser could not draw the GPU result directly. Use GPU → CPU.',
    }, (id) => {
      this.setLane(heroLane(id));
      if (!this.running) void this.carve();
    }, heroLane);
  }

  private setLane(lane: HeroLane) {
    if (lane !== this.lane) {
      this.lane = lane;
      const figures = this.options.readout.querySelector<HTMLElement>('[data-hero-figures]');
      const context = this.options.readout.querySelector<HTMLElement>('[data-hero-context]');
      if (figures) figures.textContent = `Running ${LANE_NAMES[lane]}…`;
      if (context) context.textContent = '';
      this.booleanMs = [];
      this.workMs = [];
      this.awaitingShow = [];
      this.fencedShow = [];
      this.updateStamps = [];
      this.presentedStamps = [];
      this.frameStamps = [];
      if (lane !== 'resident') this.residentMesh = false;
    }
    const lanes = this.options.readout.querySelector<HTMLElement>('[data-hero-lanes]');
    for (const o of lanes?.querySelectorAll<HTMLButtonElement>('button') ?? []) o.setAttribute('aria-pressed', String(o.dataset.lane === lane));
  }

  private showReadout() {
    const now = performance.now();
    if (this.running && now - this.shownAt < 300 && this.booleanMs.length > 1) return;
    this.shownAt = now;
    const figures = this.options.readout.querySelector<HTMLElement>('[data-hero-figures]');
    const context = this.options.readout.querySelector<HTMLElement>('[data-hero-context]');
    if (!figures || !context) return;
    // On a phone the controls can be visible while the canvas is off-screen.
    // Until a frame is actually presented, only the worker has a real timing.
    const presented = this.booleanMs.length > 0;
    const samples = presented ? this.booleanMs : this.workMs;
    if (!samples.length) return;
    const ms = samples.reduce((a, b) => a + b, 0) / samples.length;
    const rate = (stamps: number[]) => (stamps.length > 2 ? ((stamps.length - 1) * 1000) / (stamps[stamps.length - 1] - stamps[0]) : 0);
    const updates = this.running ? rate(this.updateStamps) : 0;
    const fps = this.running ? rate(this.showing === 'resident' ? this.presentedStamps : this.frameStamps) : 0;
    const { text, hint } = timing(ms, presented ? fps : 0);
    figures.textContent = `${presented ? 'Live' : 'Compute'} · ${text}` + (updates ? ` · ${Math.round(updates)} cuts/s` : '');
    figures.title = `${presented ? 'Boolean to first displayed frame' : 'Boolean compute time'} on this device. ${hint}`;
    context.textContent = `${this.triangles.toLocaleString('en-US')} triangles · ${LANE_NAMES[this.lane]} · ≈ ${lightKm(ms)} km of light`;
  }

  // ------------------------------------------------------------- pointer

  /** The body-space direction under the pointer, or null off the body. */
  private pick(clientX: number, clientY: number): Vector3 | null {
    const rect = this.options.canvas.getBoundingClientRect();
    const ndc = new Vector2(((clientX - rect.left) / rect.width) * 2 - 1, 1 - ((clientY - rect.top) / rect.height) * 2);
    this.raycaster.setFromCamera(ndc, this.camera);
    this.pivot.updateMatrixWorld();
    const inverse = this.pivot.matrixWorld.clone().invert();
    const ray: Ray = this.raycaster.ray.clone().applyMatrix4(inverse);
    // Intersect the relief: a sphere of the surface radius found so far.
    let radius = 1;
    let hit: Vector3 | null = null;
    for (let i = 0; i < 3; i++) {
      const point = ray.intersectSphere(new Sphere(new Vector3(), radius), new Vector3());
      if (!point) return hit;
      hit = point.normalize();
      radius = bodyRadius(hit.x, hit.y, hit.z);
    }
    return hit;
  }

  /** Points the visitor's impactor at the body under the pointer. */
  private aim() {
    const p = this.pointer;
    const dir = p && this.worker ? this.pick(p.x, p.y) : null;
    this.cursor.aim(dir ? [dir.x, dir.y, dir.z] : null);
    this.options.canvas.style.cursor = dir ? 'crosshair' : 'grab';
  }

  /** A short press on the body places the tool where it is. */
  private placeTool() {
    // Even while the tool steps aside, a click lands a shape (beside the others).
    const c = this.cursor.placement(true);
    if (!c || !this.cursor.over) return;
    this.impactors.place(c, this.time);
    if (!this.running) this.requestCarve();
  }

  /** The start of a press on the body: held on, it grows and morphs. */
  private pressStart(x: number, y: number, delay: number) {
    this.down = { x, y, at: performance.now() };
    clearTimeout(this.holdTimer);
    this.holdTimer = window.setTimeout(() => this.press(true), delay);
  }

  /** The end of a press: a short, still one places the tool. */
  private pressEnd(x: number, y: number, slop: number) {
    clearTimeout(this.holdTimer);
    const down = this.down;
    this.down = null;
    // Tapped or held: the visitor knows, so the hint under the moon goes.
    if (down) this.options.hero.classList.add('is-touched');
    if (down && !this.cursor.holding && Math.hypot(x - down.x, y - down.y) < slop) this.placeTool();
    this.press(false);
  }

  /** Holding grows and morphs the visitor's impactor. */
  private press(on: boolean) {
    if (on && !this.cursor.over) return;
    if (on === this.cursor.holding) return;
    this.cursor.holding = on;
    if (reducedMotion.matches) {
      if (on) this.cursor.stepShape();
      this.cursor.step(0, true);
      this.requestCarve();
      this.requestFrame();
    }
  }

  private orbitBy(dx: number, dy: number) {
    this.yawVelocity = dx * 0.006;
    this.pitchVelocity = dy * 0.006;
    this.yaw += this.yawVelocity;
    this.pitch += this.pitchVelocity;
    this.requestFrame();
  }

  private bindPointer() {
    const canvas = this.options.canvas;
    // The copy sits over the canvas, so the events arrive on the hero itself
    // (captured ones bubble up from the canvas to it).
    const surface = this.options.hero;
    surface.addEventListener('contextmenu', (e) => {
      if (!(e.target as HTMLElement).closest('a, button, input, table, code, [data-hero-readout]')) e.preventDefault();
    });
    const moveTo = (x: number, y: number) => {
      this.pointer = { x, y };
      this.aim();
      if (!this.running) {
        this.cursor.step(0, true);
        this.requestCarve();
      }
    };
    const leave = () => {
      this.pointer = null;
      this.cursor.aim(null);
      this.sunBias = { az: 0, el: 0 };
      if (!this.running) {
        this.cursor.step(0, true);
        this.requestCarve();
      }
      this.requestFrame();
    };
    surface.addEventListener('pointerdown', (e) => {
      // Links, buttons, the lane table and code keep their own behaviour.
      if ((e.target as HTMLElement).closest('a, button, input, table, code, [data-hero-readout]')) return;
      // A drag across the hero must not select the headline behind it.
      if (e.pointerType !== 'touch') e.preventDefault();
      window.getSelection()?.removeAllRanges();
      document.documentElement.classList.add('is-dragging-plate');
      if (e.pointerType === 'touch') {
        this.touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
        canvas.setPointerCapture(e.pointerId);
        clearTimeout(this.holdTimer);
        if (this.touches.size >= 2) {
          // Two fingers turn the body.
          this.down = null;
          this.press(false);
          leave();
          this.drag = { mode: 'touch', x: 0, y: 0, id: -1 };
          return;
        }
        moveTo(e.clientX, e.clientY);
        // A tap places the tool; a long press grows and morphs it.
        if (this.cursor.over) this.pressStart(e.clientX, e.clientY, 280);
        return;
      }
      const onBody = !!this.pick(e.clientX, e.clientY);
      if (e.button === 2 || (e.button === 0 && (e.shiftKey || !onBody))) {
        this.drag = { mode: 'orbit', x: e.clientX, y: e.clientY, id: e.pointerId };
        canvas.classList.add('is-dragging');
        canvas.setPointerCapture(e.pointerId);
        return;
      }
      if (e.button === 0) {
        canvas.setPointerCapture(e.pointerId);
        moveTo(e.clientX, e.clientY);
        // A click places the tool; held on, it grows and morphs.
        this.pressStart(e.clientX, e.clientY, 200);
      }
    });
    surface.addEventListener('pointermove', (e) => {
      if (e.pointerType === 'touch') {
        const before = this.touches.get(e.pointerId);
        if (!before) return;
        if (this.touches.size >= 2) {
          // The fingers' mean movement turns the body.
          this.touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
          this.orbitBy((e.clientX - before.x) / this.touches.size, (e.clientY - before.y) / this.touches.size);
          return;
        }
        this.touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
        if (this.drag?.mode !== 'touch') moveTo(e.clientX, e.clientY);
        return;
      }
      const drag = this.drag;
      if (drag && drag.id === e.pointerId && drag.mode === 'orbit') {
        this.orbitBy(e.clientX - drag.x, e.clientY - drag.y);
        drag.x = e.clientX;
        drag.y = e.clientY;
        return;
      }
      moveTo(e.clientX, e.clientY);
      if (e.pointerType !== 'mouse') return;
      // The sun leans a little toward the pointer, never round to the front.
      const rect = canvas.getBoundingClientRect();
      const centre = new Vector3(0, 0, 0).project(this.camera);
      const edge = new Vector3(1, 0, 0).project(this.camera);
      const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      const ny = 1 - ((e.clientY - rect.top) / rect.height) * 2;
      const scale = Math.max(0.05, edge.x - centre.x);
      const clamp = (v: number) => Math.max(-1, Math.min(1, v));
      const ux = clamp((nx - centre.x) / scale);
      const uy = clamp(((ny - centre.y) / scale) * (rect.height / rect.width));
      this.sunBias = { az: 0.22 * ux, el: 0.12 * uy };
      this.requestFrame();
    });
    const end = (e: PointerEvent) => {
      document.documentElement.classList.remove('is-dragging-plate');
      if (e.pointerType === 'touch') {
        this.touches.delete(e.pointerId);
        if (this.touches.size === 0) {
          // The finger lifts: a tap places the tool; then it eases out.
          // A cancelled touch became a scroll of the page and places nothing.
          if (this.drag?.mode !== 'touch' && e.type !== 'pointercancel') this.pressEnd(e.clientX, e.clientY, 14);
          else {
            clearTimeout(this.holdTimer);
            this.press(false);
          }
          this.down = null;
          this.drag = null;
          leave();
        }
        return;
      }
      if (this.drag?.id === e.pointerId) {
        this.drag = null;
        canvas.classList.remove('is-dragging');
        return;
      }
      this.pressEnd(e.clientX, e.clientY, 8);
    };
    // The canvas lets a vertical swipe scroll the page (touch-action: pan-y).
    // Once a press is held or two fingers are down, the gesture is the moon's.
    canvas.addEventListener(
      'touchmove',
      (e) => {
        if (e.cancelable && (this.cursor.holding || e.touches.length > 1)) e.preventDefault();
      },
      { passive: false },
    );
    surface.addEventListener('pointerup', end);
    surface.addEventListener('pointercancel', end);
    surface.addEventListener('pointerenter', (e) => {
      if (e.pointerType === 'mouse') this.hover = true;
    });
    surface.addEventListener('pointerleave', (e) => {
      if (e.pointerType === 'touch') return;
      this.hover = false;
      clearTimeout(this.holdTimer);
      this.down = null;
      this.press(false);
      leave();
    });
  }

  dispose() {
    this.disposed = true;
    this.running = false;
    cancelAnimationFrame(this.raf);
    this.worker?.terminate();
    this.post.dispose();
    this.renderer.dispose();
  }
}

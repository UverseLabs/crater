// Real-time plates: one small three.js scene per canvas, rendered only while
// the canvas is on screen and the tab is visible.
import {
  Color,
  DataTexture,
  DirectionalLight,
  DoubleSide,
  FloatType,
  Group,
  HemisphereLight,
  LinearFilter,
  Mesh,
  MeshStandardMaterial,
  Object3D,
  NeutralToneMapping,
  AgXToneMapping,
  PCFShadowMap,
  PerspectiveCamera,
  PlaneGeometry,
  RedFormat,
  Scene,
  ShaderMaterial,
  ShadowMaterial,
  SRGBColorSpace,
  Vector2,
  Vector3,
  WebGLRenderer,
} from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { loadCMesh, type CMesh } from './cmesh';
import { InkLines, inkPixelRatio, segmentsOf } from './render/ink';
import { COMPRESS_GLSL, PostPipeline, compressUniform, type PostLook } from './render/post';
import { quality } from './render/quality';
import { installSoftShadows } from './render/shadows';
import { SURFACE_GLSL } from './render/surface';

installSoftShadows();

export type PlateKind =
  | 'hero'
  | 'geodesic'
  | 'segmentation'
  | 'slice'
  | 'remesh'
  | 'csg'
  | 'levelset'
  | 'minkowski'
  | 'orientation'
  | 'cleanup'
  | 'distance';

export interface PlateOptions {
  kind: PlateKind;
  /** Pointer orbit (docs preview). Home plates stay still for scrolling. */
  interactive?: boolean;
  /** Called after the first frame with the asset's facts. */
  onReady?: (facts: Record<string, string | number>) => void;
  /** Base URL of the packed meshes. */
  meshBase?: string;
  /** Draw through the page's one shared WebGL renderer (mosaic tiles),
   * instead of a context per canvas. */
  shared?: boolean;
  /** Frame the model closer (> 1) or farther (< 1) than its kind's default,
   * e.g. the hero body in a small square (brand page). */
  zoom?: number;
}

/** A live operation's hooks into a plate (see src/live). */
export interface PlateHooks {
  /** Called every frame the plate draws; return true to keep animating. */
  frame?(dt: number): boolean;
}

const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');

// ---------------------------------------------------------------------------
// One requestAnimationFrame loop drives every visible plate.
const active = new Set<Plate>();
let rafId = 0;
let last = 0;

function schedule() {
  if (rafId || document.hidden) return;
  rafId = requestAnimationFrame(tick);
}

function tick(now: number) {
  rafId = 0;
  const dt = last ? Math.min(0.05, (now - last) / 1000) : 0;
  last = now;
  let again = false;
  for (const plate of active) again = plate.frame(dt) || again;
  shared?.draw(dt);
  if (again) {
    if (dt) quality.sample(dt * 1000);
    schedule();
  }
  else last = 0;
}

// ---------------------------------------------------------------------------
// The shared surface: one fixed, viewport-sized WebGL canvas above the page
// (pointer-events: none). Each shared plate draws into its tile's rectangle
// with viewport and scissor, so a mosaic of plates costs one context.
class SharedSurface {
  readonly canvas = document.createElement('canvas');
  readonly renderer: WebGLRenderer;
  private dirty = true;

  constructor() {
    this.canvas.className = 'plate-surface';
    this.canvas.setAttribute('aria-hidden', 'true');
    Object.assign(this.canvas.style, {
      position: 'fixed',
      inset: '0',
      width: '100%',
      height: '100%',
      pointerEvents: 'none',
      zIndex: '1',
    });
    document.body.appendChild(this.canvas);
    // With post-processing the final pass resolves edges; the canvas needs
    // no multisampling of its own.
    const renderer = new WebGLRenderer({ canvas: this.canvas, antialias: !quality.settings.post, alpha: true, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, quality.settings.pixelRatio));
    renderer.outputColorSpace = SRGBColorSpace;
    renderer.toneMapping = NeutralToneMapping;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = PCFShadowMap;
    renderer.setClearColor(0x000000, 0);
    this.renderer = renderer;
    this.resize();
    addEventListener('resize', () => this.resize());
    quality.onChange((tier) => {
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, quality.settings.pixelRatio));
      this.resize();
      void tier;
    });
    addEventListener('scroll', () => this.invalidate(), { passive: true });
  }

  private resize() {
    this.renderer.setSize(innerWidth, innerHeight, false);
    this.invalidate();
  }

  invalidate() {
    this.dirty = true;
    schedule();
  }

  private post = new PostPipeline();

  draw(dt = 0) {
    const plates = [...active].filter((p) => p.options.shared && p.isDrawable());
    let pending = false;
    for (const p of plates) pending = p.consumeDraw() || pending;
    if (!this.dirty && !pending) return;
    this.dirty = false;
    const r = this.renderer;
    const height = innerHeight;
    r.setScissorTest(false);
    r.clear();
    r.setScissorTest(true);
    for (const plate of plates) {
      const rect = plate.canvas.getBoundingClientRect();
      if (rect.bottom < 0 || rect.top > height || rect.width < 2 || rect.height < 2) continue;
      const y = height - rect.bottom;
      r.setViewport(rect.left, y, rect.width, rect.height);
      r.setScissor(rect.left, y, rect.width, rect.height);
      plate.renderInto(r, this.post, rect.width * r.getPixelRatio(), rect.height * r.getPixelRatio(), dt);
    }
    r.setScissorTest(false);
  }
}

let shared: SharedSurface | undefined;
function sharedSurface(): SharedSurface {
  shared ??= new SharedSurface();
  return shared;
}

document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    cancelAnimationFrame(rafId);
    rafId = 0;
    last = 0;
  } else schedule();
});

// ---------------------------------------------------------------------------
// Materials.

export interface InkOptions {
  field?: boolean;
  region?: boolean;
  flipped?: boolean;
  centroid?: boolean;
}

/** Surface uniforms of a plaster material: micro relief and mottle. */
export interface SurfaceLook {
  /** Bump strength and frequency (cycles per model unit). */
  micro: number;
  microFreq: number;
  /** Albedo mottle amplitude and frequency. */
  mottle: number;
  mottleFreq: number;
  roughness: number;
  /** Regolith: shader craters at this frequency and slope (hero only). */
  craters?: { freq: number; slope: number };
  /** Hero craters: light bounced inside them, as a fraction of the sun on
   * the surface around (vertices flagged by a `bounce` attribute). */
  bounce?: number;
  /** Studio stone (day plates): a fresnel rim of this strength, so the
   * silhouette catches the light as stone does (the cavity term comes from
   * the per-vertex occlusion). */
  studio?: { rim: number };
}

const DAY_SURFACE: SurfaceLook = { micro: 0.0012, microFreq: 70, mottle: 0.05, mottleFreq: 3.2, roughness: 0.82, studio: { rim: 0.3 } };
export const NIGHT_SURFACE: SurfaceLook = { micro: 0.0035, microFreq: 48, mottle: 0.32, mottleFreq: 1.7, roughness: 0.97 };

/** Plaster: physically based (GGX) matte material with procedural micro
 * relief and mottle, baked occlusion and ink overlays. */
export function plaster(color: number, ink: InkOptions, uniforms: Record<string, { value: unknown }>, surface: SurfaceLook = DAY_SURFACE) {
  const material = new MeshStandardMaterial({ color, roughness: surface.roughness, metalness: 0 });
  uniforms.uMicro ??= { value: surface.micro };
  uniforms.uMicroFreq ??= { value: surface.microFreq };
  uniforms.uMottle ??= { value: surface.mottle };
  uniforms.uMottleFreq ??= { value: surface.mottleFreq };
  if (surface.bounce) uniforms.uBounce ??= { value: surface.bounce };
  if (surface.studio) {
    uniforms.uRim ??= { value: surface.studio.rim };
  }
  if (surface.craters) {
    uniforms.uCraterFreq ??= { value: surface.craters.freq };
    uniforms.uCraterSlope ??= { value: surface.craters.slope };
  }
  material.polygonOffset = true;
  material.polygonOffsetFactor = 1;
  material.polygonOffsetUnits = 1;
  // Plates share one renderer on the home page; the program cache must tell
  // the ink variants apart (their onBeforeCompile source is identical).
  material.customProgramCacheKey = () => `plaster:${JSON.stringify(ink)}:${surface.craters ? 'regolith' : ''}:${surface.bounce ? 'bounce' : ''}:${surface.studio ? 'studio' : ''}`;
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms, { uCompress: compressUniform, uInkPx: inkPixelRatio });
    const defines = [
      ink.field ? '#define USE_FIELD' : '',
      ink.region ? '#define USE_REGION' : '',
      ink.flipped ? '#define USE_FLIPPED' : '',
      ink.centroid ? '#define USE_CENTROID' : '',
      surface.craters ? '#define USE_CRATER_FIELD' : '',
      surface.bounce ? '#define USE_BOUNCE' : '',
      surface.studio ? '#define USE_STUDIO' : '',
    ].join('\n');
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `${defines}
#include <common>
attribute float aoValue;
varying float vAo;
varying vec3 vObj;
#ifdef USE_FIELD
attribute float field;
varying float vField;
#endif
#ifdef USE_REGION
attribute float region;
varying float vRegion;
#endif
#ifdef USE_FLIPPED
attribute float flipped;
varying float vFlipped;
uniform float uOriented;
#endif
#ifdef USE_CENTROID
attribute vec3 aCentroid;
uniform float uExplode;
#endif
#ifdef USE_BOUNCE
attribute float bounce;
varying float vBounce;
varying vec3 vRadial;
#endif`,
      )
      .replace(
        '#include <beginnormal_vertex>',
        `#include <beginnormal_vertex>
#ifdef USE_FLIPPED
objectNormal *= mix(1.0, 1.0 - 2.0 * flipped, uOriented);
#endif`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
vAo = aoValue;
vObj = position;
#ifdef USE_FIELD
vField = field;
#endif
#ifdef USE_REGION
vRegion = region;
#endif
#ifdef USE_FLIPPED
vFlipped = flipped;
#endif
#ifdef USE_CENTROID
transformed += aCentroid * uExplode;
#endif
#ifdef USE_BOUNCE
vBounce = bounce;
vRadial = normalMatrix * position;
#endif`,
      );
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `${defines}
#include <common>
${SURFACE_GLSL}
uniform float uCompress;
// Device pixels per CSS pixel: ink drawn in the shader keeps its CSS width.
uniform float uInkPx;
varying float vAo;
uniform float uAoIndirect;
uniform float uAoDirect;
#ifdef USE_BOUNCE
varying float vBounce;
varying vec3 vRadial;
uniform float uBounce;
#endif
#ifdef USE_FIELD
varying float vField;
uniform float uIsoCount;
#endif
#ifdef USE_REGION
varying float vRegion;
#endif
#ifdef USE_FLIPPED
varying float vFlipped;
uniform float uOriented;
#endif
#ifdef USE_STUDIO
uniform float uRim;
#endif`,
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
diffuseColor.rgb *= surfaceMottle();
#ifdef USE_REGION
diffuseColor.rgb *= 0.44 + 0.56 * vRegion;
#endif`,
      )
      .replace('#include <dithering_fragment>', `#include <dithering_fragment>
${COMPRESS_GLSL}`)
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
normal = surfaceMicro(normal, -vViewPosition);`,
      )
      .replace(
        '#include <aomap_fragment>',
        `#include <aomap_fragment>
float occlusion = clamp(vAo, 0.0, 1.0);
#if defined(USE_BOUNCE) && NUM_DIR_LIGHTS > 0
// Light bounced inside a crater from the sun (the first, shadow-casting
// directional light) on the surface around it.
reflectedLight.indirectDiffuse += vBounce * uBounce * max(dot(normalize(vRadial), directionalLights[0].direction), 0.0) * directionalLights[0].color * BRDF_Lambert(diffuseColor.rgb);
#endif
reflectedLight.indirectDiffuse *= mix(1.0, occlusion, uAoIndirect);
reflectedLight.directDiffuse *= mix(1.0, occlusion, uAoDirect);
#ifdef USE_STUDIO
reflectedLight.directSpecular *= mix(1.0, occlusion, 0.6);
#endif`,
      )
      .replace(
        '#include <opaque_fragment>',
        `float ink = 0.0;
#ifdef USE_STUDIO
{
  // A soft fresnel rim: the silhouette catches the studio's light, as stone does.
  float facing = clamp(dot(normal, normalize(vViewPosition)), 0.0, 1.0);
  float rim = pow(1.0 - facing, 3.0);
  outgoingLight += uRim * rim * mix(1.0, occlusion, 0.7) * diffuseColor.rgb;
}
#endif
#ifdef USE_FIELD
{
  float f = vField * uIsoCount;
  float w = max(fwidth(f), 1e-4);
  float d = abs(fract(f + 0.5) - 0.5);
  // Isolines 1.3 CSS px wide at any pixel ratio, a one-device-pixel AA band
  // (dense curvature bands stay lines, not a mass).
  float h = 0.65 * uInkPx;
  ink = max(ink, 1.0 - smoothstep((h - 0.5) * w, (h + 0.5) * w, d));
  // Sources: small solid discs.
  float s = fwidth(vField);
  ink = max(ink, 1.0 - smoothstep(0.004, 0.004 + s, vField));
}
#endif
#ifdef USE_FLIPPED
{
  // Faces the orientation pass will flip: diagonal hatching until oriented.
  vec2 p = gl_FragCoord.xy / uInkPx;
  float h = abs(fract((p.x + p.y) / 7.0) - 0.5) * 7.0;
  float aa = 0.5 / uInkPx;
  float hatch = (1.0 - smoothstep(0.75 - aa, 0.75 + aa, h)) * vFlipped * (1.0 - uOriented);
  ink = max(ink, hatch * 0.85);
}
#endif
outgoingLight = mix(outgoingLight, vec3(0.012), ink);
#include <opaque_fragment>`,
      );
  };
  return material;
}

/** Distance plate: a plane coloured by the signed-distance grid. */
export function distanceMaterial(texture: DataTexture, lo: number, hi: number) {
  return new ShaderMaterial({
    uniforms: { uField: { value: texture }, uLo: { value: lo }, uHi: { value: hi }, uInkPx: inkPixelRatio },
    transparent: true,
    side: DoubleSide,
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }
    `,
    fragmentShader: /* glsl */ `
      uniform sampler2D uField; uniform float uLo; uniform float uHi; uniform float uInkPx;
      varying vec2 vUv;
      void main() {
        float d = texture2D(uField, vUv).r;
        float f = d * 26.0;
        float w = max(fwidth(f), 1e-4);
        float g = abs(fract(f + 0.5) - 0.5);
        // CSS-pixel widths (isolines 1.6 px, the zero set 2.8 px).
        float hl = 0.8 * uInkPx;
        float line = 1.0 - smoothstep((hl - 0.5) * w, (hl + 0.5) * w, g);
        float hz = 1.4 * uInkPx;
        float wd = max(fwidth(d), 1e-6);
        float zero = 1.0 - smoothstep((hz - 0.5) * wd, (hz + 0.5) * wd, abs(d));
        // Inside the surface: a darker plaster, outside: paper.
        vec3 inside = vec3(0.80);
        vec3 outside = vec3(0.955);
        vec3 base = d < 0.0 ? inside : outside;
        float fade = smoothstep(0.5, 0.36, length(vUv - 0.5));
        vec3 col = mix(base, vec3(0.02), max(line * 0.55, zero));
        gl_FragColor = vec4(col, fade);
        #include <colorspace_fragment>
      }
    `,
  });
}

// ---------------------------------------------------------------------------

const DAY_PLASTER = 0xdedcd7;
const NIGHT_BODY = 0x9c9c98;

interface Look {
  night: boolean;
  fov: number;
  turntable: number;
  distanceScale: number;
}

const looks: Record<PlateKind, Look> = {
  hero: { night: true, fov: 18, turntable: 0.012, distanceScale: 1.72 },
  geodesic: { night: false, fov: 22, turntable: 0.07, distanceScale: 1.08 },
  segmentation: { night: false, fov: 22, turntable: 0.07, distanceScale: 1.08 },
  slice: { night: false, fov: 22, turntable: 0.07, distanceScale: 1.08 },
  remesh: { night: false, fov: 22, turntable: 0.07, distanceScale: 1.08 },
  csg: { night: false, fov: 22, turntable: 0.09, distanceScale: 1.1 },
  levelset: { night: false, fov: 22, turntable: 0.06, distanceScale: 1.06 },
  minkowski: { night: false, fov: 22, turntable: 0.09, distanceScale: 1.15 },
  orientation: { night: false, fov: 22, turntable: 0.07, distanceScale: 1.1 },
  cleanup: { night: false, fov: 22, turntable: 0.07, distanceScale: 1.25 },
  distance: { night: false, fov: 22, turntable: 0.05, distanceScale: 1.25 },
};

/** The light pipeline's settings for a plate of this look and size. */
function postLook(look: Look, radius: number): PostLook {
  return look.night
    ? { toneMapping: AgXToneMapping, exposure: 1.25, aoRadius: radius * 0.1, aoStrength: 0.75, groundAo: 0, vignette: 0.3, grain: 1, opaque: true }
    : { toneMapping: NeutralToneMapping, exposure: 1.0, aoRadius: radius * 0.14, aoStrength: 0.8, groundAo: 0.5, vignette: 0, grain: 0.7 };
}

export class Plate {
  readonly canvas: HTMLCanvasElement;
  readonly options: PlateOptions;
  private renderer?: WebGLRenderer;
  private scene = new Scene();
  private ground?: Mesh;
  private framing = 1;
  private camera = new PerspectiveCamera(22, 1, 0.1, 50);
  private pivot = new Group();
  private sun?: DirectionalLight;
  private controls?: OrbitControls;
  private uniforms: Record<string, { value: number }> = {
    uAoIndirect: { value: 1 },
    uAoDirect: { value: 0.45 },
    uIsoCount: { value: 34 },
    uOriented: { value: 0 },
    uExplode: { value: 0 },
  };
  private visible = false;
  private dirty = true;
  private time = 0;
  private ready = false;
  private observer: IntersectionObserver;
  private resizeObserver: ResizeObserver;
  /** Animation targets for state toggles (orientation, cleanup). */
  private targets: Record<string, number> = {};
  private lookAt = new Vector3();
  private viewShift = 0;
  /** Framing: camera distance for a square view, and its direction. */
  private frameDistance = 0;
  private frameDir = new Vector3(0, 0, 1);
  /** Shared plates: a frame is waiting for the shared surface. */
  private pendingDraw = false;
  private turntable = true;
  /** Multiplier of the turntable speed (a card easing in or out of play). */
  private turntableRate = 1;
  /** A still card: nothing advances and nothing asks for another frame. */
  private idle = false;
  private hidden = false;
  private hooks = new Set<PlateHooks>();
  private bakedLines?: InkLines;
  private radius = 1;
  private post?: PostPipeline;
  private offQuality?: () => void;
  private bakedMesh?: Object3D;
  private modelResolve!: (m: { group: Group; asset: CMesh }) => void;
  /** The model's own space (cmesh units): live overlays go here. */
  readonly model: Promise<{ group: Group; asset: CMesh }> = new Promise((r) => (this.modelResolve = r));

  constructor(canvas: HTMLCanvasElement, options: PlateOptions) {
    this.canvas = canvas;
    this.options = options;
    this.observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) this.setVisible(entry.isIntersecting);
      },
      { rootMargin: '200px 0px' },
    );
    this.observer.observe(canvas);
    this.resizeObserver = new ResizeObserver(() => {
      this.resize();
      this.dirty = true;
      if (this.visible) active.add(this), schedule();
    });
    this.resizeObserver.observe(canvas);
  }

  private setVisible(visible: boolean) {
    this.visible = visible;
    if (visible) {
      if (!this.renderer) void this.init();
      active.add(this);
      this.dirty = true;
      schedule();
    } else {
      active.delete(this);
    }
  }

  /** Horizontal framing offset in fractions of the canvas width (hero). */
  setViewShift(shift: number) {
    this.viewShift = shift;
    this.resize();
    this.dirty = true;
    schedule();
  }

  /** State toggles: `oriented` (0/1) and `explode` (0..1). */
  setState(name: 'oriented' | 'explode', value: number) {
    this.targets[name] = value;
    if (reducedMotion.matches) {
      if (name === 'oriented') this.uniforms.uOriented.value = value;
      if (name === 'explode') this.uniforms.uExplode.value = value * 0.22;
    }
    this.dirty = true;
    if (this.visible) active.add(this), schedule();
  }

  private async init() {
    const look = looks[this.options.kind];
    let renderer: WebGLRenderer;
    try {
      renderer = this.options.shared
        ? sharedSurface().renderer
        : new WebGLRenderer({
            canvas: this.canvas,
            antialias: !quality.settings.post,
            alpha: !look.night,
            powerPreference: 'high-performance',
          });
    } catch {
      this.canvas.dataset.state = 'unsupported';
      return;
    }
    this.renderer = renderer;
    if (!this.options.shared) {
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, quality.settings.pixelRatio));
      renderer.outputColorSpace = SRGBColorSpace;
      renderer.toneMapping = look.night ? AgXToneMapping : NeutralToneMapping;
      renderer.toneMappingExposure = look.night ? 1.25 : 1.0;
      renderer.shadowMap.enabled = true;
      renderer.shadowMap.type = PCFShadowMap;
      this.post = new PostPipeline();
      this.offQuality = quality.onChange(() => {
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, quality.settings.pixelRatio));
        this.resize();
        this.invalidate();
      });
    }
    if (look.night) this.scene.background = new Color(0x000000);
    this.camera.fov = look.fov;
    this.scene.add(this.pivot);
    this.resize();

    const base = this.options.meshBase ?? new URL('meshes/', document.baseURI).href;
    let asset: CMesh;
    try {
      asset = await loadCMesh(`${base}${this.options.kind}.cmesh`);
    } catch (error) {
      console.warn(error);
      this.canvas.dataset.state = 'error';
      return;
    }
    this.build(asset);
    if (this.options.interactive) {
      const controls = new OrbitControls(this.camera, this.canvas);
      controls.enableDamping = true;
      controls.dampingFactor = 0.08;
      controls.enablePan = false;
      controls.minDistance = this.camera.position.length() * 0.55;
      controls.maxDistance = this.camera.position.length() * 1.6;
      controls.target.copy(this.lookAt);
      controls.addEventListener('change', () => {
        this.dirty = true;
        schedule();
      });
      controls.addEventListener('start', () => this.canvas.classList.add('is-dragging'));
      controls.addEventListener('end', () => this.canvas.classList.remove('is-dragging'));
      controls.saveState();
      this.controls = controls;
    }
    this.ready = true;
    this.dirty = true;
    schedule();
  }

  private build(asset: CMesh) {
    const kind = this.options.kind;
    const look = looks[kind];
    const scene = this.scene;

    // Lights: a key with soft (PCSS) shadows, a sky fill, and a rim light
    // from behind that separates the silhouette from the ground.
    const sun = new DirectionalLight(0xffffff, look.night ? 5.2 : 2.6);
    sun.castShadow = true;
    const map = look.night ? quality.settings.heroShadowMap : quality.settings.shadowMap;
    sun.shadow.mapSize.set(map, map);
    sun.shadow.bias = -0.0002;
    sun.shadow.normalBias = look.night ? 0.012 : 0.014;
    // Largest penumbra in texels: a soft studio key by day, a crisp sun by night.
    sun.shadow.radius = (look.night ? 3 : 11) * (map / 2048);
    scene.add(sun, sun.target);
    this.sun = sun;
    if (look.night) {
      // Earthshine: barely there, so the night side is not a hole.
      scene.add(new HemisphereLight(0x8a8a8a, 0x000000, 0.07));
      const rim = new DirectionalLight(0xffffff, 0.22);
      rim.position.set(3, 1.2, -4);
      scene.add(rim);
      this.uniforms.uAoDirect.value = 0.2;
    } else {
      // A calm studio: the soft key above, a sky fill, a low fill from the
      // front left that opens the shadow side, and a rim from behind that
      // separates the silhouette from the ground.
      scene.add(new HemisphereLight(0xffffff, 0xc9c9c6, 0.62));
      const fill = new DirectionalLight(0xffffff, 0.38);
      fill.position.set(-3.2, 0.6, 2.6);
      scene.add(fill);
      const rim = new DirectionalLight(0xffffff, 0.9);
      rim.position.set(2.5, 2.2, -4.5);
      scene.add(rim);
    }

    const object = new Group();
    let radius = 1;

    if (asset.grid) {
      // Distance plate: the grid plane plus a ghost of the body's outline.
      const { size, values, lo, hi, extent } = asset.grid;
      const texture = new DataTexture(values, size, size, RedFormat, FloatType);
      texture.magFilter = LinearFilter;
      texture.minFilter = LinearFilter;
      texture.needsUpdate = true;
      const plane = new Mesh(new PlaneGeometry(extent * 2, extent * 2), distanceMaterial(texture, lo, hi));
      object.add(plane);
      this.bakedMesh = plane;
      radius = extent * 1.05;
      this.pivot.rotation.x = -0.55;
    } else if (asset.geometry) {
      const geometry = asset.geometry;
      // `centroid` is a reserved word in GLSL ES 3.0: the shader reads aCentroid.
      const centroid = geometry.getAttribute('centroid');
      if (centroid) {
        geometry.setAttribute('aCentroid', centroid);
        geometry.deleteAttribute('centroid');
      }
      const ink: InkOptions = {
        field: kind === 'geodesic',
        region: kind === 'segmentation',
        flipped: kind === 'orientation',
        centroid: kind === 'cleanup',
      };
      const material = plaster(look.night ? NIGHT_BODY : DAY_PLASTER, ink, this.uniforms, look.night ? NIGHT_SURFACE : DAY_SURFACE);
      if (kind === 'orientation') material.side = DoubleSide;
      const mesh = new Mesh(geometry, material);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.scale.setScalar(asset.scale);
      mesh.position.copy(asset.center);
      object.add(mesh);
      this.bakedMesh = mesh;
      radius = asset.scale * Math.sqrt(kind === 'csg' || kind === 'minkowski' ? 2.2 : 1.05);
      if (asset.lines) {
        // Baked replays draw in the same ink as the live lines that replace
        // them: the remesh wireframe and the Minkowski sum's edges as mesh
        // veils, the slice stack as helper lines, the rest as result edges.
        const holder = new Group();
        holder.scale.setScalar(asset.scale);
        holder.position.copy(asset.center);
        object.add(holder);
        const segments = segmentsOf(asset.lines.getAttribute('position'), asset.lines.index?.array ?? null);
        // A dense wireframe is fainter, so the form reads, not the lines.
        const veil = Math.min(0.42, Math.max(0.14, 0.42 * Math.sqrt(6000 / Math.max(1, segments.length / 6))));
        // The slice stack is dozens of contours: at result weight it reads
        // as a black mass, not as lines on the form.
        const weight = kind === 'remesh' || kind === 'minkowski' ? 'mesh' : kind === 'slice' ? 'helper' : 'result';
        // Minkowski: the live preview's edge veil (live/minkowski.ts).
        const strength = kind === 'remesh' ? veil : kind === 'minkowski' ? Math.min(0.26, veil) : kind === 'slice' ? 0.92 : 1;
        const lines = new InkLines(holder, weight, strength);
        lines.setSegments(segments);
        asset.lines.dispose();
        this.bakedLines = lines;
      }
    }
    this.pivot.add(object);
    const model = new Group();
    model.scale.setScalar(asset.scale);
    model.position.copy(asset.center);
    object.add(model);
    this.modelResolve({ group: model, asset });

    // Ground: a soft contact shadow for the day plates.
    if (!look.night && kind !== 'distance') {
      const ground = new Mesh(new PlaneGeometry(12, 12), new ShadowMaterial({ opacity: 0.085 }));
      ground.rotation.x = -Math.PI / 2;
      ground.position.y = -radius * 1.02;
      ground.receiveShadow = true;
      this.ground = ground;
      scene.add(ground);
    }

    // Camera framing.
    const distance = (radius / Math.sin(((this.camera.fov * Math.PI) / 180) / 2)) * look.distanceScale / (this.options.zoom ?? 1);
    if (look.night) {
      this.camera.position.set(0, 0.0, distance * 1.02);
      this.lookAt.set(0, 0, 0);
    } else {
      this.camera.position.set(0, distance * 0.36, distance * 0.93);
      this.lookAt.set(0, -radius * 0.05, 0);
    }
    this.frameDistance = distance;
    this.frameDir.copy(this.camera.position).sub(this.lookAt).normalize();
    this.camera.near = distance * 0.2;
    this.camera.far = distance * 4;
    this.fit();
    this.camera.lookAt(this.lookAt);
    // A tight light frustum around the model: sharp maps, and depth gaps
    // that mean the same distance on every plate (the soft-shadow width).
    const reach = look.night ? radius * 1.15 : radius * 1.75;
    Object.assign(sun.shadow.camera, { left: -reach, right: reach, top: reach, bottom: -reach });
    this.radius = radius;
    this.placeSun(0);
    if (kind === 'hero') this.pivot.rotation.set(0.32, -0.6, 0.12);
    this.options.onReady?.(asset.facts);
  }

  private placeSun(t: number) {
    const sun = this.sun;
    if (!sun) return;
    this.placeSunAt(t);
    // Keep the light's frustum tight around the model at any sun position.
    const d = sun.position.length();
    const r = this.radius;
    sun.shadow.camera.near = Math.max(0.05, d - r * 2.2);
    sun.shadow.camera.far = d + r * 2.2;
    sun.shadow.camera.updateProjectionMatrix();
  }

  private placeSunAt(t: number) {
    const sun = this.sun!;
    if (looks[this.options.kind].night) {
      // Raking light: low and from the left, drifting slowly so crater
      // shadows lengthen and shorten. One cycle every ~90 s.
      const azimuth = -1.5 + 0.14 * Math.sin(t * 0.07);
      const elevation = 0.34 + 0.05 * Math.sin(t * 0.05 + 1.3);
      const d = 6;
      sun.position.set(
        Math.sin(azimuth) * Math.cos(elevation) * d,
        Math.sin(elevation) * d,
        Math.cos(azimuth) * Math.cos(elevation) * d,
      );
    } else {
      sun.position.set(-3.2, 5.2, 3.4);
    }
  }

  /** Keeps the model in frame on narrow (tall) canvases: tiles of the mosaic
   * have mixed aspect ratios, and the framing above assumes width >= height. */
  private fit() {
    if (!this.frameDistance || this.options.kind === 'hero') return;
    const aspect = this.camera.aspect || 1;
    const distance = this.frameDistance * this.framing * Math.max(1, 1.14 / aspect);
    this.camera.position.copy(this.lookAt).addScaledVector(this.frameDir, distance);
    if (this.controls) {
      this.controls.minDistance = distance * 0.55;
      this.controls.maxDistance = distance * 1.6;
    }
  }

  private resize() {
    const renderer = this.renderer;
    const width = this.canvas.clientWidth;
    const height = this.canvas.clientHeight;
    if (!width || !height) return;
    this.camera.aspect = width / height;
    this.fit();
    if (this.viewShift) {
      this.camera.setViewOffset(width, height, -this.viewShift * width, 0, width, height);
    } else {
      this.camera.clearViewOffset();
    }
    this.camera.updateProjectionMatrix();
    if (!this.options.shared) renderer?.setSize(width, height, false);
  }

  // -------------------------------------------------------------- live hooks

  /** Return to the original view, leaving the operation and its parameters alone. */
  resetView() {
    if (!this.ready || !this.controls) return;
    // Clear any pending orbit delta before applying the initial pose.
    const damping = this.controls.enableDamping;
    this.controls.enableDamping = false;
    this.controls.update();
    this.controls.enableDamping = damping;
    this.controls.reset();
    this.controls.target.copy(this.lookAt);
    this.pivot.rotation.y = 0;
    this.fit();
    this.camera.lookAt(this.lookAt);
    this.controls.update();
    this.invalidate();
  }

  /** Fit one source for a whole reduction sequence, so edits never pump the camera. */
  frameSource(radius: number, ground: number): () => void {
    const oldY = this.ground?.position.y;
    if (this.ground) this.ground.position.y = ground;
    this.framing = Math.max(0.65, Math.min(1.1, radius / this.radius));
    this.fit();
    this.invalidate();
    return () => {
      if (this.ground && oldY != null) this.ground.position.y = oldY;
      this.framing = 1;
      this.fit();
      this.invalidate();
    };
  }

  /** Adds per-frame hooks (live operations). */
  addHooks(hooks: PlateHooks): () => void {
    this.hooks.add(hooks);
    this.invalidate();
    return () => {
      this.hooks.delete(hooks);
      this.invalidate();
    };
  }

  /** Requests a redraw (a live result arrived). */
  invalidate() {
    this.dirty = true;
    if (this.visible) active.add(this), schedule();
  }

  /** Turntable rotation on or off (off while a visitor steers a live plate). */
  setTurntable(on: boolean) {
    this.turntable = on;
    this.invalidate();
  }

  /** Turntable speed as a fraction of its own (0 holds the model still). */
  setTurntableRate(rate: number) {
    this.turntableRate = rate;
  }

  /** A still plate draws once and then waits: no clock, no turntable, no grain. */
  setIdle(on: boolean) {
    this.idle = on;
    this.invalidate();
  }

  /** Rotates the model about the vertical axis (drag on a live tile). */
  rotateBy(radians: number) {
    this.pivot.rotation.y += radians;
    this.invalidate();
  }

  /** Shows or hides the baked overlay lines (a live result replaces them). */
  setBakedLines(visible: boolean) {
    if (this.bakedLines) this.bakedLines.visible = visible;
    this.invalidate();
  }

  /** Shows or hides the baked mesh (a live result draws in its place). */
  setBakedMesh(visible: boolean) {
    if (this.bakedMesh) this.bakedMesh.visible = visible;
    this.invalidate();
  }

  /** The plate's plaster for a live mesh, with its own state uniforms. */
  liveMaterial(ink: InkOptions = {}): { material: MeshStandardMaterial; uniforms: Record<string, { value: number }> } {
    const uniforms = {
      uAoIndirect: { value: 1 },
      uAoDirect: { value: 0.45 },
      uIsoCount: { value: 34 },
      uOriented: { value: 0 },
      uExplode: { value: 0 },
    };
    const material = plaster(looks[this.options.kind].night ? NIGHT_BODY : DAY_PLASTER, ink, uniforms, looks[this.options.kind].night ? NIGHT_SURFACE : DAY_SURFACE);
    return { material, uniforms };
  }

  /** World-space camera of this plate (for picking). */
  get view(): PerspectiveCamera {
    return this.camera;
  }

  get isVisible(): boolean {
    return this.visible;
  }

  /** Orbit controls on or off (docs: a live plate takes the pointer). */
  setOrbit(enabled: boolean) {
    if (this.controls) this.controls.enabled = enabled;
  }

  isDrawable(): boolean {
    return this.ready && this.visible && !this.hidden;
  }

  /** Hides the plate while another renderer (Crater's own) draws the tile. */
  setHidden(hidden: boolean) {
    this.hidden = hidden;
    if (!this.options.shared) this.canvas.style.visibility = hidden ? 'hidden' : '';
    this.invalidate();
    shared?.invalidate();
  }

  consumeDraw(): boolean {
    const pending = this.pendingDraw;
    this.pendingDraw = false;
    return pending;
  }

  /** Draws into the renderer's current viewport (`width` × `height` device
   * pixels) through `post` (the shared surface's light pipeline). */
  renderInto(renderer: WebGLRenderer, post: PostPipeline, width: number, height: number, dt = 0) {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width && rect.height && Math.abs(this.camera.aspect - rect.width / rect.height) > 1e-3) {
      this.camera.aspect = rect.width / rect.height;
      this.camera.updateProjectionMatrix();
      this.fit();
      this.camera.lookAt(this.lookAt);
    }
    inkPixelRatio.value = renderer.getPixelRatio();
    post.render(renderer, this.scene, this.camera, width, height, postLook(looks[this.options.kind], this.radius), reducedMotion.matches || this.idle ? 0 : dt);
  }

  /** Advances and renders one frame. Returns whether it wants another. */
  frame(dt: number): boolean {
    const renderer = this.renderer;
    if (!renderer || !this.ready || !this.visible) return false;
    const look = looks[this.options.kind];
    const still = reducedMotion.matches;
    let animating = false;
    if (!still && !this.idle) {
      this.time += dt;
      if (this.turntable) this.pivot.rotation.y += look.turntable * this.turntableRate * dt;
      if (look.night) this.placeSun(this.time);
      animating = true;
    }
    for (const hooks of this.hooks) if (hooks.frame?.(dt)) animating = true;
    // Ease state toggles.
    const ease = (uniform: { value: number }, target: number | undefined, scale = 1) => {
      if (target === undefined) return;
      const goal = target * scale;
      const next = uniform.value + (goal - uniform.value) * Math.min(1, dt * 4.5);
      uniform.value = Math.abs(next - goal) < 1e-3 ? goal : next;
      if (uniform.value !== goal) animating = true;
    };
    ease(this.uniforms.uOriented, this.targets.oriented);
    ease(this.uniforms.uExplode, this.targets.explode, 0.22);
    if (this.controls) {
      this.controls.update();
    } else {
      this.camera.lookAt(this.lookAt);
    }
    if (animating || this.dirty) {
      if (this.options.shared) this.pendingDraw = true;
      else {
        const size = renderer.getDrawingBufferSize(new Vector2());
        inkPixelRatio.value = renderer.getPixelRatio();
        this.post!.render(renderer, this.scene, this.camera, size.x, size.y, postLook(look, this.radius), still ? 0 : dt);
      }
      if (!this.canvas.dataset.state) this.canvas.dataset.state = 'ready';
      this.dirty = false;
    }
    return animating || (this.controls?.enableDamping ?? false) && this.canvas.classList.contains('is-dragging');
  }

  dispose() {
    this.observer.disconnect();
    this.resizeObserver.disconnect();
    active.delete(this);
    this.controls?.dispose();
    // The baked replay's ink (its own geometry and materials, which a
    // shared renderer would otherwise keep).
    this.bakedLines?.dispose();
    this.bakedLines = undefined;
    if (!this.options.shared) {
      this.offQuality?.();
      this.post?.dispose();
      this.renderer?.dispose();
      this.renderer?.forceContextLoss();
    }
  }
}

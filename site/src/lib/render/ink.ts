// Ink lines: every edge, contour, glyph and wireframe the previews draw.
//
// WebGL draws GL lines one device pixel wide whatever `linewidth` says: half
// a CSS pixel on a Retina screen. Ink lines are screen-space quads instead,
// one per segment, with a width in CSS pixels that holds at any canvas
// size, pixel ratio and quality tier (the AA band is one device pixel, from
// the renderer's pixel ratio). Each quad is four plain indexed vertices that
// all carry both endpoints (the corner comes from gl_VertexID), not an
// instance: software rasterisers pay per instance, and a dense wireframe
// has tens of thousands; only the segments that changed are uploaded.
// Coverage is computed in the shader, so lines stay smooth with or without
// MSAA in the post pipeline.
//
// Two weights:
//   solid   result edges and helper glyphs: an opaque ink core with round
//           caps, so polylines join without gaps, and its coverage blended
//           over whatever lies under it (exact antialiasing on lit clay,
//           in shadow and over the page alike; an opaque core never
//           darkens twice where segments meet). A solid line is never
//           translucent: a weaker one (a helper at 0.85, a border fading
//           out) is thinner, still ink, so it can never turn paler than
//           a dark ground, and fading joins never bead. Result edges add a
//           mid-grey rim beside the core, never under it, with max
//           blending: it lifts only ground darker than mid grey, so a line
//           parts from a shadowed cavity or a dark region, and lit clay
//           stays as it is. Where an edge runs along a silhouette the rim
//           lies over the transparent page and lands there as a soft mid
//           grey at the rim's coverage (the plate composites over the
//           page), never as a white line of its own; a rim pixel tests
//           its own depth, so a hidden edge does not peek past a silhouette.
//   veil    hidden inputs and dense mesh wireframes: thin, translucent ink
//           with alpha blending and butt ends (joins barely overlap).
//
// Every line is pulled toward the camera, by more the wider it is: a quad
// that spans a valley crease must clear the faces that rise on either side,
// or it breaks into dashes. Every pass of a set shares one pull and one
// depth ramp along the line (carried exactly past each end, under the round
// caps), so a casing never passes the depth test where its core fails, and
// a steep segment is not half pushed behind the surface. Hidden-input wires
// that lie on the result (the part before an offset) add a slack in model
// units, so they read as one wire in front rather than as dashes flipping
// between the two passes. Result edges and helpers stop at the surface
// (matte clay is opaque: an edge from the far side would read as a ghost
// through it). Hidden-input wires alone draw their occluded parts again,
// faintly, in a second pass with the depth test reversed. Lines never write
// depth, so the occlusion pass and picking see only the meshes.
//
// Dense solid sets (a crease pass over a tessellated handle, a fan of
// neighbour links) thin toward 70% of their width, so the form under them
// still reads; every line thins a little on small canvases (a phone
// preview, a home card), down to 80% below 256 CSS px.
import {
  BufferAttribute,
  CustomBlending,
  DynamicDrawUsage,
  GreaterDepth,
  Group,
  BufferGeometry,
  InterleavedBuffer,
  InterleavedBufferAttribute,
  LessEqualDepth,
  MaxEquation,
  Mesh,
  NormalBlending,
  OneFactor,
  DoubleSide,
  ShaderMaterial,
  Vector2,
  Vector3,
  Vector4,
  type Object3D,
  type WebGLRenderer,
} from 'three';

/** The weight of a set of lines; see `INK_KINDS`. */
export type InkKind = 'result' | 'helper' | 'mesh' | 'wire';

export interface InkStyle {
  /** Core width in CSS pixels. */
  width: number;
  /** Mid-grey rim on each side of the core, CSS pixels (solid only). */
  casing: number;
  /** Strength of the occluded parts relative to the visible ones (0: hidden). */
  behind: number;
  /** Order-free min/max blending with a casing (else translucent alpha ink). */
  solid: boolean;
  /** Fainter with depth through the wire's own bounds (hidden inputs). */
  depthFade?: boolean;
  /** Solid sets thin above this many segments (width x sqrt(dense / n), at least 0.7). */
  dense?: number;
}

/**
 * The hierarchy: result edges are the strongest, helper glyphs (normals,
 * neighbour links, closest-point ties, rays, measures) a step lighter, mesh
 * wireframes thin and translucent, hidden inputs the thinnest and faintest.
 */
export const INK_KINDS: Record<InkKind, InkStyle> = {
  result: { width: 2.2, casing: 0.8, behind: 0, solid: true, dense: 700 },
  helper: { width: 1.5, casing: 0, behind: 0, solid: true, dense: 400 },
  mesh: { width: 1.0, casing: 0, behind: 0, solid: false },
  wire: { width: 1.0, casing: 0, behind: 0.4, solid: false, depthFade: true },
};

/** Linear grey levels: ink (0x050505) and the rim (0.32 linear, mid grey:
 * lit clay is lighter, so a rim changes only shadow and dark regions on the
 * part; over the transparent page it composites as a soft grey edge). */
const INK = 0.0015;
const HALO = 0.32;
/** The thinnest a dense solid set gets, as a fraction of its width. */
const THIN = 0.7;
/** A solid line's rim narrows from full width at strength 1 to nothing at
 * this strength (a halo without a line is noise). */
const RIM_FROM = 0.35;
/** Canvases whose short side is under this (CSS px) draw thinner lines. */
const SMALL = 400;
const SMALL_MIN = 0.8;
/** View-space pull toward the camera, as a fraction of the distance (plus
 * a part that scales with the line's half width on screen). */
const BIAS = 0.0025;

/** Device pixels per CSS pixel of the current draw, for ink drawn inside
 * surface shaders (isolines, hatching); plates set it before they render. */
export const inkPixelRatio = { value: 1 };

/** Shared per-draw view uniforms, set by each ink mesh before it draws. */
const view = {
  uResolution: { value: new Vector2(1, 1) },
  uAa: { value: 0.5 },
  uScale: { value: 1 },
};
const viewport = new Vector4();

const VERTEX = /* glsl */ `
attribute vec3 segStart;
attribute vec3 segEnd;
uniform vec2 uResolution;
uniform float uCore;
uniform float uRim;
uniform float uReach;
uniform float uAa;
uniform float uScale;
uniform float uBias;
uniform float uSlack;
varying vec3 vLocal;
varying float vLength;
#ifdef INK_FADE
uniform float uFadeRadius;
varying float vFade;
#endif

// A segment that crosses the near plane is cut there (three's LineMaterial).
void trimSegment(const in vec4 start, inout vec4 end) {
  float a = projectionMatrix[2][2];
  float b = projectionMatrix[3][2];
  float nearEstimate = -0.5 * b / a;
  float alpha = (nearEstimate - start.z) / (end.z - start.z);
  end.xyz = mix(start.xyz, end.xyz, alpha);
}

void main() {
  // The corner from the vertex index (four per segment): along 0|1, across -1|1.
  int k = gl_VertexID % 4;
  vec2 corner = vec2(float(k / 2), k % 2 == 1 ? 1.0 : -1.0);
  // The quad: this pass's half width and a margin just past the AA band
  // (coverage is zero half a device pixel out), so no fragment is wasted.
#ifdef INK_CASING
  float extent = (uCore + uRim) * uScale + 1.25 * uAa;
#else
  float extent = uCore * uScale + 1.25 * uAa;
#endif
  // The set's full reach (core and full rim): every pass takes its pull and
  // its round caps from it, so the passes agree on depth pixel for pixel.
  float reach = uReach * uScale + 1.25 * uAa;
  bool perspective = projectionMatrix[2][3] == -1.0;
  // A surface sloped at up to ~63 degrees to the view plane, the reach
  // in CSS px beside the line, is this much nearer (as a fraction of the distance).
  float pull = uBias + (perspective ? 4.0 * reach / (projectionMatrix[1][1] * uResolution.y) : 0.0);
  float slack = uSlack * length(modelViewMatrix[0].xyz);
  vec4 s = modelViewMatrix * vec4(segStart, 1.0);
  vec4 e = modelViewMatrix * vec4(segEnd, 1.0);
  // Toward the eye along each point's own view ray: same pixels, nearer
  // depth (and the slack, a fixed distance in model units, on top).
  s.xyz *= max(0.05, 1.0 - pull - slack / max(length(s.xyz), 1e-6));
  e.xyz *= max(0.05, 1.0 - pull - slack / max(length(e.xyz), 1e-6));
  if (perspective) {
    if (s.z < 0.0 && e.z >= 0.0) trimSegment(s, e);
    else if (e.z < 0.0 && s.z >= 0.0) trimSegment(e, s);
  }
  vec4 cs = projectionMatrix * s;
  vec4 ce = projectionMatrix * e;
  vec2 hr = 0.5 * uResolution;
  vec2 ps = cs.xy / cs.w * hr;
  vec2 pe = ce.xy / ce.w * hr;
  vec2 d = pe - ps;
  float len = length(d);
  vec2 dir = len > 1e-4 ? d / len : vec2(1.0, 0.0);
  vec2 nrm = vec2(-dir.y, dir.x);
#ifdef INK_ROUND
  float cap = reach;
#else
  float cap = 1.25 * uAa;
#endif
  float along = corner.x < 0.5 ? -cap : len + cap;
  float across = corner.y * extent;
  vec2 p = ps + dir * along + nrm * across;
  vec4 c = corner.x < 0.5 ? cs : ce;
  // Depth is affine in screen position along a projected segment: carry it
  // exactly past the ends, so a cap does not stretch the depth ramp.
  float zs = cs.z / cs.w;
  float ze = ce.z / ce.w;
  float z = len > 1e-4 ? mix(zs, ze, along / len) : (corner.x < 0.5 ? zs : ze);
  gl_Position = vec4(p / hr * c.w, clamp(z, -1.0, 1.0) * c.w, c.w);
  // Screen-space offsets interpolate linearly: carry them times w (GLSL ES
  // has no noperspective), and divide by the interpolated w per fragment.
  vLocal = vec3(along, across, 1.0) * c.w;
  vLength = len;
#ifdef INK_FADE
  vec4 centre = modelViewMatrix * vec4(0.0, 0.0, 0.0, 1.0);
  float scale = length(modelViewMatrix[0].xyz) * uFadeRadius;
  vFade = (centre.z - (corner.x < 0.5 ? s.z : e.z)) / max(scale, 1e-6);
#endif
}
`;

const FRAGMENT = /* glsl */ `
uniform float uCore;
uniform float uRim;
uniform float uAa;
uniform float uScale;
uniform float uLevel;
uniform vec3 uTint;
uniform float uAlpha;
varying vec3 vLocal;
varying float vLength;
#ifdef INK_FADE
varying float vFade;
#endif

// Box-filtered coverage of the band |y| < h by a pixel centred d off its axis.
float band(float h, float d) {
  return clamp((min(h, d + uAa) - max(-h, d - uAa)) / (2.0 * uAa), 0.0, 1.0);
}

void main() {
  vec2 l = vLocal.xy / vLocal.z;
  float core = uCore * uScale;
  float a = uAlpha;
#ifdef INK_FADE
  a *= 1.0 - 0.6 * smoothstep(-1.0, 1.0, vFade);
#endif
#ifdef INK_ROUND
  // Capsule: round ends, so polylines join without gaps.
  float dist = length(vec2(l.x - clamp(l.x, 0.0, vLength), l.y));
  float ends = 1.0;
#else
  // Butt ends (translucent ink: neighbours must not overlap).
  float dist = abs(l.y);
  float ends = 1.0 - smoothstep(-uAa, uAa, max(-l.x, l.x - vLength));
#endif
#if defined(INK_CASING)
  // The rim alone: the band beside the core, never under it.
  float cover = band(core + uRim * uScale, dist) - band(core, dist);
#else
  float cover = band(core, dist) * ends * a;
#endif
  if (cover <= 0.0) discard;
  // The output transforms run on the straight colour and coverage
  // premultiplies after them (a draw straight to the canvas encodes, the
  // post pipeline does not), so antialiased pixels keep their grey level.
  gl_FragColor = vec4(vec3(uLevel) + uTint, 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
  gl_FragColor = vec4(gl_FragColor.rgb * cover, cover);
}
`;

type Pass = 'behind' | 'casing' | 'core';

/** Floats per vertex: start, end. */
const STRIDE = 6;

/** Writes segment `i`'s endpoints into its four vertices; false when they
 * already held them. */
function put(out: Float32Array, i: number, ax: number, ay: number, az: number, bx: number, by: number, bz: number): boolean {
  let o = i * 4 * STRIDE;
  if (out[o] === ax && out[o + 1] === ay && out[o + 2] === az && out[o + 3] === bx && out[o + 4] === by && out[o + 5] === bz) return false;
  for (let k = 0; k < 4; k++, o += STRIDE) {
    out[o] = ax;
    out[o + 1] = ay;
    out[o + 2] = az;
    out[o + 3] = bx;
    out[o + 4] = by;
    out[o + 5] = bz;
  }
  return true;
}

function onBeforeRender(this: Mesh, renderer: WebGLRenderer) {
  renderer.getViewport(viewport);
  view.uResolution.value.set(Math.max(1, viewport.z), Math.max(1, viewport.w));
  const ratio = renderer.getPixelRatio();
  view.uAa.value = 0.5 / ratio;
  // The viewport is in CSS pixels (three's own, before the pixel ratio).
  const short = Math.min(viewport.z, viewport.w);
  view.uScale.value = Math.min(1, Math.max(SMALL_MIN, Math.sqrt(short / SMALL)));
  // No uniformsNeedUpdate: every pass has its own material, and three
  // uploads a material's uniforms whenever the material changes (and on the
  // first draw of every render), which is every ink draw.
}

function noRaycast() {}

/**
 * Line segments in ink (`InkKind` sets the weight). Owns a group with up to
 * three draws (occluded, casing, core) over one quad geometry that
 * grows as needed and is reused for same-size or smaller updates.
 */
export class InkLines {
  readonly group = new Group();
  readonly style: InkStyle;
  private geometry: BufferGeometry;
  private buffer: InterleavedBuffer;
  private capacity = 0;
  private count = 0;
  private alpha = 1;
  private shown = true;
  private meshes: Partial<Record<Pass, Mesh>> = {};
  private uniforms: Record<Pass, Record<string, { value: unknown }>>;
  private fadeRadius = { value: 1 };
  private overlay = false;
  private shape: { uCore: { value: number }; uRim: { value: number }; uReach: { value: number } };
  /** Half the core width before the strength thins it (CSS px). */
  private core: number;
  private slack = { value: 0 };

  constructor(
    parent: Object3D,
    kind: InkKind | InkStyle = 'result',
    opacity = 1,
    options: { overlay?: boolean } = {},
  ) {
    this.style = typeof kind === 'string' ? INK_KINDS[kind] : kind;
    this.overlay = options.overlay ?? false;
    const style = this.style;
    const casing = style.solid ? style.casing : 0;
    this.core = style.width / 2;
    this.shape = { uCore: { value: this.core }, uRim: { value: casing }, uReach: { value: this.core + casing } };
    const shape = { ...this.shape, uBias: { value: BIAS }, uSlack: this.slack, uFadeRadius: this.fadeRadius };
    const passUniforms = () => ({ ...view, ...shape, uLevel: { value: INK }, uTint: { value: new Vector3() }, uAlpha: { value: 1 } });
    this.uniforms = { behind: passUniforms(), casing: passUniforms(), core: passUniforms() };
    ({ geometry: this.geometry, buffer: this.buffer } = this.allocate(64));
    const passes: Pass[] = ['core'];
    if (style.behind > 0 && !this.overlay) passes.push('behind');
    if (casing > 0) passes.push('casing');
    for (const pass of passes) {
      const mesh = new Mesh(this.geometry, this.material(pass));
      mesh.frustumCulled = false;
      mesh.raycast = noRaycast;
      mesh.onBeforeRender = onBeforeRender;
      // Occluded parts first, then every casing, then every core (and
      // points after: kit's LivePoints draw at 40).
      mesh.renderOrder = pass === 'behind' ? 30 : pass === 'casing' ? 31 : 32;
      this.meshes[pass] = mesh;
      this.group.add(mesh);
    }
    parent.add(this.group);
    this.opacity = opacity;
  }

  private allocate(segments: number) {
    const geometry = new BufferGeometry();
    // Per vertex: start (3), end (3); the shader takes the corner from the
    // vertex index (k = index % 4: along k >> 1, across k & 1 ? 1 : -1).
    const data = new Float32Array(segments * 4 * STRIDE);
    const index = new Uint32Array(segments * 6);
    for (let i = 0, v = 0, o = 0; i < segments; i++, v += 4, o += 6) {
      index[o] = v;
      index[o + 1] = v + 2;
      index[o + 2] = v + 1;
      index[o + 3] = v + 2;
      index[o + 4] = v + 3;
      index[o + 5] = v + 1;
    }
    const buffer = new InterleavedBuffer(data, STRIDE);
    // Some sets change every frame (slice's contour): a dynamic store.
    buffer.setUsage(DynamicDrawUsage);
    geometry.setAttribute('segStart', new InterleavedBufferAttribute(buffer, 3, 0));
    geometry.setAttribute('segEnd', new InterleavedBufferAttribute(buffer, 3, 3));
    geometry.setIndex(new BufferAttribute(index, 1));
    geometry.setDrawRange(0, 0);
    this.capacity = segments;
    return { geometry, buffer };
  }

  private material(pass: Pass): ShaderMaterial {
    const style = this.style;
    const defines: Record<string, string> = {};
    if (style.solid) defines.INK_ROUND = '';
    if (pass === 'casing') defines.INK_CASING = '';
    if (style.depthFade) defines.INK_FADE = '';
    const material = new ShaderMaterial({
      // The strips face the view; inside a mirrored object they come out turned over.
      side: DoubleSide,
      uniforms: this.uniforms[pass],
      defines,
      vertexShader: VERTEX,
      fragmentShader: FRAGMENT,
      transparent: true,
      depthWrite: false,
      depthTest: !this.overlay,
      depthFunc: pass === 'behind' ? GreaterDepth : LessEqualDepth,
    });
    if (pass === 'casing') {
      // Order-free and idempotent: rims that meet or cross never stack.
      material.blending = CustomBlending;
      material.blendEquation = MaxEquation;
      material.blendEquationAlpha = MaxEquation;
      material.blendSrc = material.blendDst = OneFactor;
      material.blendSrcAlpha = material.blendDstAlpha = OneFactor;
    } else {
      material.blending = NormalBlending;
      material.premultipliedAlpha = true;
    }
    return material;
  }

  /** Makes room for `segments` and returns the vertex array to write into. */
  private reserve(segments: number): Float32Array {
    if (segments > this.capacity) {
      const old = this.geometry;
      const grown = this.allocate(Math.max(segments, Math.ceil(this.capacity * 1.5)));
      this.geometry = grown.geometry;
      this.buffer = grown.buffer;
      for (const mesh of Object.values(this.meshes)) mesh!.geometry = this.geometry;
      old.dispose();
    }
    return this.buffer.array as Float32Array;
  }

  /** Draws `segments`, uploading `first..last` (inclusive; nothing when
   * last < first); `weight` is the count the density rule sees. */
  private commit(segments: number, first: number, last: number, weight = segments) {
    this.count = segments;
    this.geometry.setDrawRange(0, segments * 6);
    if (last >= first) {
      // Added to, never cleared: a range from an earlier call that has not
      // been drawn yet still has to reach the GPU (put() already wrote it,
      // so it would compare as unchanged from then on). three uploads the
      // pending ranges, merging overlaps, and clears them itself.
      this.buffer.addUpdateRange(first * 4 * STRIDE, (last - first + 1) * 4 * STRIDE);
      this.buffer.needsUpdate = true;
    }
    // Dense solid sets thin, so the form under them still reads.
    const style = this.style;
    const thin = style.solid && style.dense ? Math.min(1, Math.max(THIN, Math.sqrt(style.dense / Math.max(1, weight)))) : 1;
    this.core = (style.width * thin) / 2;
    this.shape.uReach.value = this.core + (style.solid ? style.casing : 0);
    this.applyStrength();
  }

  /** Segments as endpoint pairs (six floats per segment). `weight` is the
   * count the density rule sees (default: all of them), for a set that
   * draws some edges more than once. */
  setSegments(endpoints: Float32Array, weight?: number) {
    const n = Math.floor(endpoints.length / 6);
    const out = this.reserve(n);
    let first = n;
    let last = -1;
    for (let i = 0; i < n; i++) {
      const s = i * 6;
      if (put(out, i, endpoints[s], endpoints[s + 1], endpoints[s + 2], endpoints[s + 3], endpoints[s + 4], endpoints[s + 5])) {
        if (i < first) first = i;
        last = i;
      }
    }
    this.commit(n, first, last, weight);
  }

  /** Edges as vertex-index pairs into `positions`. */
  setEdges(positions: ArrayLike<number>, pairs: ArrayLike<number>) {
    const n = Math.floor(pairs.length / 2);
    const out = this.reserve(n);
    let first = n;
    let last = -1;
    for (let i = 0; i < n; i++) {
      const a = pairs[i * 2] * 3;
      const b = pairs[i * 2 + 1] * 3;
      if (put(out, i, positions[a], positions[a + 1], positions[a + 2], positions[b], positions[b + 1], positions[b + 2])) {
        if (i < first) first = i;
        last = i;
      }
    }
    this.commit(n, first, last);
  }

  get segments(): number {
    return this.count;
  }

  /** A fixed pull toward the camera, in the group's own units: a hidden
   * input that lies on the result (the part before an offset) counts as in
   * front of it within this distance, instead of flickering between passes. */
  setSlack(distance: number) {
    this.slack.value = Math.max(0, distance);
  }

  /** The radius the depth fade spans (wires), in the group's own units. */
  setFadeRadius(radius: number) {
    this.fadeRadius.value = radius;
  }

  /** The core's grey, 0 ink to 1 white: light lines where no surface lies behind them on a dark page. */
  set level(value: number) {
    this.uniforms.core.uLevel.value = this.uniforms.behind.uLevel.value = Math.max(INK, value);
  }

  /** A hue for the core, linear RGB: only the X, Y and Z axes have one. */
  set tint([r, g, b]: [number, number, number]) {
    for (const u of [this.uniforms.core, this.uniforms.behind]) (u.uTint.value as Vector3).set(r, g, b);
  }

  /** Strength 0..1: a solid line thins (still ink, its rim narrowing
   * away); a veil fades. */
  set opacity(value: number) {
    this.alpha = Math.min(1, Math.max(0, value));
    this.applyStrength();
  }

  private applyStrength() {
    const a = this.alpha;
    const style = this.style;
    const u = this.uniforms;
    u.casing.uLevel.value = HALO;
    if (style.solid) {
      this.shape.uCore.value = this.core * a;
      this.shape.uRim.value = this.meshes.casing ? style.casing * smoothstep(RIM_FROM, 1, a) : 0;
      u.core.uAlpha.value = 1;
      u.behind.uAlpha.value = style.behind;
    } else {
      this.shape.uCore.value = this.core;
      u.core.uAlpha.value = a;
      u.behind.uAlpha.value = a * style.behind;
    }
    this.updateVisibility();
  }

  get opacity(): number {
    return this.alpha;
  }

  set visible(value: boolean) {
    this.shown = value;
    this.updateVisibility();
  }

  get visible(): boolean {
    return this.shown;
  }

  private updateVisibility() {
    const on = this.shown && this.count > 0 && this.alpha > 0.002;
    this.group.visible = on;
    // A faded solid line has no rim left to draw.
    if (this.meshes.casing) this.meshes.casing.visible = this.shape.uRim.value > 0.01;
  }

  dispose() {
    this.group.removeFromParent();
    this.geometry.dispose();
    for (const mesh of Object.values(this.meshes)) (mesh!.material as ShaderMaterial).dispose();
  }
}

function smoothstep(from: number, to: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - from) / (to - from)));
  return t * t * (3 - 2 * t);
}

/** Endpoint pairs of an indexed line geometry's position attribute (baked plates). */
export function segmentsOf(positions: { count: number; getX(i: number): number; getY(i: number): number; getZ(i: number): number }, index: ArrayLike<number> | null): Float32Array {
  const n = index ? index.length : positions.count;
  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const v = index ? index[i] : i;
    out[i * 3] = positions.getX(v);
    out[i * 3 + 1] = positions.getY(v);
    out[i * 3 + 2] = positions.getZ(v);
  }
  return out;
}

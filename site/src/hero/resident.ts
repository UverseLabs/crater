/// <reference types="@webgpu/types" />
// The hero's GPU lane: Crater's Boolean result never leaves the GPU. The
// engine (wasm, in the hero worker) writes the result into render-ready
// buffers, and this renderer draws them where they are, on the engine's own
// GPUDevice, into a canvas the page handed to the worker. Nothing is read
// back and nothing is uploaded again.
//
// It reproduces the shared render kit's look for the hero (src/lib/render
// and the plaster material): GGX plaster with the regolith crater field,
// mottle and micro relief; a low sun with percentage-closer soft shadows,
// earthshine and two faint rims; multisampled HDR with resolve-safe
// compression; screen-space occlusion at half resolution; AgX, sRGB, a
// vignette and grain. The result buffers hold positions only, so the shader
// works out the rest: a fragment on an impactor's surface (by the shapes'
// signed distances) is a crater wall and takes the shape's normal; anything
// else is the body and takes the body's normal from a map baked once from
// the body mesh.
import { MOON_MAP_HEIGHT, MOON_MAP_WIDTH, moonMap, moonShader } from './body';
import { interiorShader } from './interior';
import { morphWgsl } from './morph';
import { shapeWgsl, unitShape, KINDS } from './shapes';
import { BOUNCE, type FrameState, type RenderSettings, type ResidentImpactor } from './protocol';

const MAX_IMPACTORS = 32;

const BAKE_SIZE = 512;
/** A point is on an impactor's wall when its signed distance to the shape
 * (in shape radii) lies in this band; shared with the worker's shading. */
export const WALL_INSIDE = 0.08;
export const WALL_OUTSIDE = 0.004;
const BODY_COLOR = srgbToLinear(0xa4 / 255);
const BODY_COLOR_B = srgbToLinear(0xa0 / 255);
const SKY = srgbToLinear(0x9a / 255) * 0.07;

function srgbToLinear(c: number) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

// ----------------------------------------------------------------- matrices
// Column-major 4×4, as WGSL and three.js store them.
type M4 = Float32Array;
function mul(a: ArrayLike<number>, b: ArrayLike<number>): M4 {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++)
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      o[c * 4 + r] = s;
    }
  return o;
}
function invert(m: ArrayLike<number>): M4 {
  const [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = Array.from(m);
  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  const det = 1 / (b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06);
  return Float32Array.from([
    (a11 * b11 - a12 * b10 + a13 * b09) * det, (a02 * b10 - a01 * b11 - a03 * b09) * det,
    (a31 * b05 - a32 * b04 + a33 * b03) * det, (a22 * b04 - a21 * b05 - a23 * b03) * det,
    (a12 * b08 - a10 * b11 - a13 * b07) * det, (a00 * b11 - a02 * b08 + a03 * b07) * det,
    (a32 * b02 - a30 * b05 - a33 * b01) * det, (a20 * b05 - a22 * b02 + a23 * b01) * det,
    (a10 * b10 - a11 * b08 + a13 * b06) * det, (a01 * b08 - a00 * b10 - a03 * b06) * det,
    (a30 * b04 - a31 * b02 + a33 * b00) * det, (a21 * b02 - a20 * b04 - a23 * b00) * det,
    (a11 * b07 - a10 * b09 - a12 * b06) * det, (a00 * b09 - a01 * b07 + a02 * b06) * det,
    (a31 * b01 - a30 * b03 - a32 * b00) * det, (a20 * b03 - a21 * b01 + a22 * b00) * det,
  ]);
}
/** GL clip depth (−w..w) to WebGPU's (0..w). */
const GL_TO_WEBGPU = Float32Array.from([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0.5, 0, 0, 0, 0.5, 1]);
function lookAt(eye: number[], target: number[], up: number[]): M4 {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  let l = Math.hypot(zx, zy, zz);
  zx /= l; zy /= l; zz /= l;
  let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  l = Math.hypot(xx, xy, xz);
  xx /= l; xy /= l; xz /= l;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  return Float32Array.from([
    xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]), -(yx * eye[0] + yy * eye[1] + yz * eye[2]), -(zx * eye[0] + zy * eye[1] + zz * eye[2]), 1,
  ]);
}
/** Orthographic projection with WebGPU depth (0..1). */
function ortho(l: number, r: number, b: number, t: number, n: number, f: number): M4 {
  return Float32Array.from([2 / (r - l), 0, 0, 0, 0, 2 / (t - b), 0, 0, 0, 0, -1 / (f - n), 0, -(r + l) / (r - l), -(t + b) / (t - b), -n / (f - n), 1]);
}

// ----------------------------------------------------------------- shaders

const COMMON = /* wgsl */ `
struct Frame {
  viewProj: mat4x4f,
  model: mat4x4f,
  lightViewProj: mat4x4f,
  invProj: mat4x4f,
  camPos: vec4f,
  sunDir: vec4f,     // xyz, w: intensity
  shadow: vec4f,     // x: search radius (texels), y: map size, z: bias, w: normal bias
  misc: vec4f,       // x: time, y: impactor count, z: projScale, w: ao radius
  post: vec4f,       // x: exposure, y: grain, z: vignette, w: ao strength (0: none)
  size: vec4f,       // x, y: canvas size, z, w: 1 / size
};
struct Imp { rx: vec4f, ry: vec4f, rz: vec4f, centre: vec4f, info: vec4f };
@group(0) @binding(0) var<uniform> frame: Frame;
`;

function beautyShader(octaves: number, search: number, filter: number) {
  return /* wgsl */ `
${COMMON}
@group(0) @binding(1) var<uniform> imps: array<Imp, ${MAX_IMPACTORS}>;
@group(0) @binding(2) var bodyNormals: texture_2d_array<f32>;
@group(0) @binding(3) var linearSampler: sampler;
@group(0) @binding(4) var shadowMap: texture_depth_2d;
@group(0) @binding(5) var shadowSampler: sampler_comparison;

${shapeWgsl()}
${morphWgsl()}

struct VOut { @builtin(position) clip: vec4f, @location(0) obj: vec3f, @location(1) world: vec3f };

@vertex fn vs(@location(0) position: vec4f) -> VOut {
  var o: VOut;
  let w = frame.model * vec4f(position.xyz, 1.0);
  o.clip = frame.viewProj * w;
  o.obj = position.xyz;
  o.world = w.xyz;
  return o;
}

// --- surface detail (src/lib/render/surface.ts, regolith)
fn craterHash(q: vec3f) -> f32 {
  var p = fract(q * 0.3183099 + vec3f(0.71, 0.113, 0.419));
  p = p * 17.0;
  return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
fn craterNoise(x: vec3f) -> f32 {
  let i = floor(x);
  var f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(craterHash(i), craterHash(i + vec3f(1.0, 0.0, 0.0)), f.x),
        mix(craterHash(i + vec3f(0.0, 1.0, 0.0)), craterHash(i + vec3f(1.0, 1.0, 0.0)), f.x), f.y),
    mix(mix(craterHash(i + vec3f(0.0, 0.0, 1.0)), craterHash(i + vec3f(1.0, 0.0, 1.0)), f.x),
        mix(craterHash(i + vec3f(0.0, 1.0, 1.0)), craterHash(i + vec3f(1.0, 1.0, 1.0)), f.x), f.y),
    f.z);
}
fn craterFbm(q: vec3f, octaves: i32) -> f32 {
  var p = q;
  var sum = 0.0;
  var amp = 0.5;
  for (var i = 0; i < ${octaves}; i++) {
    if (i >= octaves) { break; }
    sum += amp * craterNoise(p);
    p = p * 2.07 + vec3f(17.1, 3.3, 9.7);
    amp *= 0.5;
  }
  return sum;
}

var<private> cfGrad: vec3f = vec3f(0.0);
var<private> cfAlbedo: f32 = 0.0;

fn craterOctave(p: vec3f, fade: f32, density: f32) {
  if (fade <= 0.0) { return; }
  let base = floor(p - 0.5);
  for (var i = 0; i < 8; i++) {
    let cell = base + vec3f(f32(i & 1), f32((i >> 1u) & 1), f32((i >> 2u) & 1));
    var w = craterHash(cell + 0.37);
    if (w > density) { continue; }
    w = w / density;
    let f = cell + vec3f(craterHash(cell + 11.3), craterHash(cell + 23.9), craterHash(cell + 41.1));
    let r = 0.14 + 0.34 * pow(fract(w * 13.7), 2.0);
    let d = p - f;
    let dist = length(d);
    let t = dist / r;
    if (t >= 1.9 || dist < 1e-5) { continue; }
    let fresh = pow(fract(w * 7.31), 1.6);
    let depth = 0.07 + 0.3 * fresh;
    let rim = 0.02 + 0.07 * fresh;
    let e = (t - 1.0) / 0.22;
    let ring = exp(-e * e);
    var dh = -rim * ring * 2.0 * e / 0.22;
    if (t < 1.0) { dh += depth * 2.0 * t; }
    cfGrad += fade * dh * d / (dist * r) * r;
    let halo = exp(-max(t - 1.0, 0.0) * 2.5) * step(1.0, t);
    var inside = 0.0;
    if (t < 1.0) { inside = 1.0; }
    cfAlbedo += fade * fresh * (0.2 * ring + 0.1 * halo + 0.08 * inside);
  }
}

const MICRO = 0.0016;
const MICRO_FREQ = 90.0;
const MOTTLE_FREQ = 1.7;
const CRATER_FREQ = 8.0;
const CRATER_SLOPE = 1.0;
const ROUGHNESS = 0.97;
const PI = 3.141592653589793;

fn F_Schlick(f0: vec3f, f90: f32, dotVH: f32) -> vec3f {
  let fresnel = exp2((-5.55473 * dotVH - 6.98316) * dotVH);
  return f0 * (1.0 - fresnel) + (f90 * fresnel);
}
fn V_GGX(alpha: f32, dotNL: f32, dotNV: f32) -> f32 {
  let a2 = alpha * alpha;
  let gv = dotNL * sqrt(a2 + (1.0 - a2) * dotNV * dotNV);
  let gl = dotNV * sqrt(a2 + (1.0 - a2) * dotNL * dotNL);
  return 0.5 / max(gv + gl, 1e-6);
}
fn D_GGX(alpha: f32, dotNH: f32) -> f32 {
  let a2 = alpha * alpha;
  let denom = dotNH * dotNH * (a2 - 1.0) + 1.0;
  return (1.0 / PI) * a2 / (denom * denom);
}
fn brdfGGX(l: vec3f, v: vec3f, n: vec3f, roughness: f32) -> vec3f {
  let alpha = roughness * roughness;
  let h = normalize(l + v);
  let dotNL = saturate(dot(n, l));
  let dotNV = saturate(dot(n, v));
  let dotNH = saturate(dot(n, h));
  let dotVH = saturate(dot(v, h));
  return F_Schlick(vec3f(0.04), 1.0, dotVH) * V_GGX(alpha, dotNL, dotNV) * D_GGX(alpha, dotNH);
}

/** Body normal from the baked map: the six faces of a cube around the body. */
fn bodyNormal(p: vec3f) -> vec3f {
  let a = abs(p);
  var layer = 0;
  var uv = vec2f(0.0);
  var m = 1.0;
  if (a.x >= a.y && a.x >= a.z) {
    m = a.x; uv = p.yz;
    if (p.x >= 0.0) { layer = 0; } else { layer = 1; }
  } else if (a.y >= a.z) {
    m = a.y; uv = p.zx;
    if (p.y >= 0.0) { layer = 2; } else { layer = 3; }
  } else {
    m = a.z; uv = p.xy;
    if (p.z >= 0.0) { layer = 4; } else { layer = 5; }
  }
  let t = vec2f(uv.x / m * 0.5 + 0.5, 0.5 - uv.y / m * 0.5);
  return normalize(textureSampleLevel(bodyNormals, linearSampler, t, layer, 0.0).xyz);
}

fn toolNormal(code: u32, l: vec3f, k: vec3f) -> vec3f {
  let e = 1e-3;
  return normalize(vec3f(
    toolDistance(code, l + vec3f(e, 0.0, 0.0), k) - toolDistance(code, l - vec3f(e, 0.0, 0.0), k),
    toolDistance(code, l + vec3f(0.0, e, 0.0), k) - toolDistance(code, l - vec3f(0.0, e, 0.0), k),
    toolDistance(code, l + vec3f(0.0, 0.0, e), k) - toolDistance(code, l - vec3f(0.0, 0.0, e), k)));
}

fn interleaved(px: vec2f) -> f32 {
  return fract(52.9829189 * fract(dot(px, vec2f(0.06711056, 0.00583715))));
}

/** Percentage-closer soft shadows (src/lib/render/shadows.ts). */
fn sunShadow(world: vec3f, n: vec3f, px: vec2f) -> f32 {
  let c = frame.lightViewProj * vec4f(world + n * frame.shadow.w, 1.0);
  let s = c.xyz / c.w;
  let uv = vec2f(s.x * 0.5 + 0.5, 0.5 - s.y * 0.5);
  let z = s.z + frame.shadow.z;
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || z > 1.0) { return 1.0; }
  let size = frame.shadow.y;
  let texel = 1.0 / size;
  let spin = 6.2831853 * interleaved(px);
  let rot = mat2x2f(cos(spin), sin(spin), -sin(spin), cos(spin));
  let searchRadius = max(frame.shadow.x, 1.0);
  var blockers = 0.0;
  var blockerDepth = 0.0;
  for (var i = 0; i < ${search}; i++) {
    let r = sqrt((f32(i) + 0.5) / ${search}.0);
    let a = f32(i) * 2.39996323;
    let o = rot * vec2f(cos(a), sin(a)) * r * searchRadius * texel;
    let q = clamp(vec2i((uv + o) * size), vec2i(0), vec2i(i32(size) - 1));
    let d = textureLoad(shadowMap, q, 0);
    if (d < z) { blockers += 1.0; blockerDepth += d; }
  }
  if (blockers == 0.0) { return 1.0; }
  let gap = z - blockerDepth / blockers;
  let penumbra = clamp(gap * 90.0 * searchRadius, 1.25, searchRadius);
  var lit = 0.0;
  for (var i = 0; i < ${filter}; i++) {
    let r = sqrt((f32(i) + 0.5) / ${filter}.0);
    let a = f32(i) * 2.39996323 + 1.1;
    let o = rot * vec2f(cos(a), sin(a)) * r * penumbra * texel;
    lit += textureSampleCompareLevel(shadowMap, shadowSampler, uv + o, z);
  }
  return lit / ${filter}.0;
}

@group(0) @binding(6) var moonMap: texture_2d<f32>;
@group(0) @binding(7) var moonSampler: sampler;
${moonShader('wgsl')}
${interiorShader('wgsl')}
@fragment fn fs(in: VOut) -> @location(0) vec4f {
  let p = in.obj;
  // Derivatives first, in uniform control flow.
  let dpx = dpdx(in.world);
  let dpy = dpdy(in.world);
  let cp = p * CRATER_FREQ;
  let craterFootprint = length(fwidth(cp));
  let mp = p * MICRO_FREQ;
  let microFootprint = length(fwidth(mp)) * ${(1 << (octaves - 1)).toFixed(1)};
  let h = craterFbm(mp, ${octaves});
  let dh0 = vec2f(dpdx(h), dpdy(h));

  // Body or crater wall: which impactor's surface this fragment lies on.
  let model3 = mat3x3f(frame.model[0].xyz, frame.model[1].xyz, frame.model[2].xyz);
  var nObj = vec3f(0.0);
  var occlusion = 1.0;
  var best = 1e9;
  var owner = -1;
  let count = i32(frame.misc.y);
  for (var k = 0; k < count; k++) {
    let im = imps[k];
    let q = p - im.centre.xyz;
    // Far outside its bounds (every shape reaches under 2 half-extents).
    if (dot(q, q) > 4.0 * im.centre.w * im.centre.w) { continue; }
    let l = vec3f(dot(im.rx.xyz, q), dot(im.ry.xyz, q), dot(im.rz.xyz, q)) / im.centre.w;
    // On the shape (tessellations lie a little inside curved ones; the body
    // never reaches far inside an impactor, so the inner band can be wide).
    let d = toolDistance(u32(im.info.x), l, vec3f(im.rx.w, im.ry.w, im.rz.w));
    if (d > ${-WALL_INSIDE} && d < ${WALL_OUTSIDE} && abs(d) < best) { best = abs(d); owner = k; }
  }
  if (owner >= 0) {
    let im = imps[owner];
    let q = p - im.centre.xyz;
    let l = vec3f(dot(im.rx.xyz, q), dot(im.ry.xyz, q), dot(im.rz.xyz, q)) / im.centre.w;
    let g = toolNormal(u32(im.info.x), l, vec3f(im.rx.w, im.ry.w, im.rz.w));
    // Into the cavity: the result's outward normal on a crater wall.
    nObj = -normalize(im.rx.xyz * g.x + im.ry.xyz * g.y + im.rz.xyz * g.z);
    let height = dot(p, im.ry.xyz);
    let x = clamp((im.info.y - height) / max(1e-4, im.info.y - im.info.z), 0.0, 1.0);
    occlusion = 1.0 - 0.42 * pow(x, 1.4);
  } else {
    nObj = bodyNormal(p);
  }
  let geometryNormal = normalize(model3 * nObj);

  // Albedo: the Moon's baked map (maria, rays, young craters), mid and
  // fine mottle, and the fine crater field, densest in the highlands.
  craterOctave(cp, 1.0 - smoothstep(0.12, 0.3, craterFootprint), 0.22);
  craterOctave(cp * 2.31 + 7.7, 0.85 * (1.0 - smoothstep(0.12, 0.3, craterFootprint * 2.31)), 0.42);
  craterOctave(cp * 5.17 + 3.1, 0.65 * (1.0 - smoothstep(0.12, 0.3, craterFootprint * 5.17)), 0.6);
  let moon = heroMoon(p);
  cfGrad *= moon.b;
  cfAlbedo *= moon.b;
  let mid = craterFbm(p * MOTTLE_FREQ * 3.1 + 5.0, 2) - 0.375;
  let fine = craterFbm(p * MOTTLE_FREQ * 11.0, 2) - 0.375;
  let mottle = heroAlbedo(moon) * (1.0 + 0.5 * mid + 0.3 * fine) * (1.0 + cfAlbedo);
  var diffuse = vec3f(${BODY_COLOR.toFixed(6)}, ${BODY_COLOR.toFixed(6)}, ${BODY_COLOR_B.toFixed(6)}) * mottle;
  // The visitor's cut walls show the interior's shells (src/hero/interior.ts);
  // the hot ones glow. Automatic craters keep the surface's albedo.
  var emit = vec3f(0.0);
  var cool = 1.0;
  if (owner >= 0 && imps[owner].info.w > 0.5) {
    let layer = heroLayer(p);
    diffuse = mix(layer.rgb, diffuse, layer.a);
    emit = heroGlow(p);
    cool = 1.0 - heroHot(p);
  }

  // Normal: crater-field slopes, then the micro relief.
  var n = geometryNormal;
  let cg = model3 * cfGrad * CRATER_SLOPE;
  n = normalize(n - (cg - dot(cg, n) * n));
  let fade = 1.0 - smoothstep(0.3, 0.8, microFootprint);
  let dh = dh0 * MICRO * fade;
  let r1 = cross(dpy, n);
  let r2 = cross(n, dpx);
  let det = dot(dpx, r1);
  let grad = sign(det) * (dh.x * r1 + dh.y * r2);
  n = normalize(abs(det) * n - grad);

  let v = normalize(frame.camPos.xyz - in.world);
  var direct = vec3f(0.0);
  var specular = vec3f(0.0);
  // Sun, with soft shadows.
  let sun = normalize(frame.sunDir.xyz);
  let shadow = sunShadow(in.world, geometryNormal, in.clip.xy);
  let sunIrr = saturate(dot(n, sun)) * frame.sunDir.w * shadow;
  direct += sunIrr * diffuse / PI;
  specular += sunIrr * brdfGGX(sun, v, n, ROUGHNESS);
  // Rims from behind.
  let rimA = normalize(vec3f(2.5, 1.5, -5.0));
  let rimB = normalize(vec3f(-1.5, -3.0, -5.0));
  let irrA = saturate(dot(n, rimA)) * 0.16;
  let irrB = saturate(dot(n, rimB)) * 0.22;
  direct += (irrA + irrB) * diffuse / PI;
  specular += irrA * brdfGGX(rimA, v, n, ROUGHNESS) + irrB * brdfGGX(rimB, v, n, ROUGHNESS);
  // Earthshine: a hemisphere light from above.
  let hemi = mix(0.0, ${SKY.toFixed(6)}, 0.5 * dot(n, vec3f(0.0, 1.0, 0.0)) + 0.5);
  var indirect = hemi * diffuse / PI;
  // Inside a crater: light bounced from its sunlit walls and floor, as much
  // as the sun gives the surface around it.
  if (owner >= 0) {
    let up = normalize(model3 * p);
    indirect += ${BOUNCE} * saturate(dot(up, sun)) * frame.sunDir.w * diffuse / PI;
  }
  indirect *= occlusion;
  direct *= mix(1.0, occlusion, 0.35);
  // Glowing rock has no sheen: the sun's specular would grey it.
  var c = direct + indirect + specular * cool + emit;
  // Resolve-safe HDR (src/lib/render/post.ts): the final pass expands it.
  c = c / (1.0 + max(max(c.r, c.g), c.b));
  return vec4f(c, 1.0);
}
`;
}

const SHADOW_SHADER = /* wgsl */ `
${COMMON}
@vertex fn vs(@location(0) position: vec4f) -> @builtin(position) vec4f {
  return frame.lightViewProj * frame.model * vec4f(position.xyz, 1.0);
}
`;

const GHOST_SHADER = /* wgsl */ `
${COMMON}
struct Ghost { model: mat4x4f, strength: vec4f };
@group(1) @binding(0) var<uniform> ghost: Ghost;
struct VOut { @builtin(position) clip: vec4f, @location(0) n: vec3f, @location(1) v: vec3f, @location(2) w: vec3f };
@vertex fn vs(@location(0) position: vec3f, @location(1) normal: vec3f) -> VOut {
  var o: VOut;
  let w = ghost.model * vec4f(position, 1.0);
  o.clip = frame.viewProj * w;
  o.n = (ghost.model * vec4f(normal, 0.0)).xyz;
  o.v = frame.camPos.xyz - w.xyz;
  o.w = w.xyz;
  return o;
}
@fragment fn fs(in: VOut) -> @location(0) vec4f {
  let facing = abs(dot(normalize(in.n), normalize(in.v)));
  let rim = pow(1.0 - facing, 3.0);
  // Additive glass rim, as on the WebGL lane, only where the view ray meets
  // the Moon: past the limb (space behind) it adds nothing.
  let radius = length(frame.model[0].xyz);
  let ray = normalize(in.w - frame.camPos.xyz);
  let toMoon = frame.model[3].xyz - frame.camPos.xyz;
  let miss = length(toMoon - ray * dot(toMoon, ray));
  let over = 1.0 - smoothstep(0.975 * radius, 0.995 * radius, miss);
  var c = vec3f(0.9 * rim * over) * ghost.strength.x;
  c = c / (1.0 + max(max(c.r, c.g), c.b));
  return vec4f(c, 1.0);
}
`;

const BAKE_SHADER = /* wgsl */ `
struct Face { axis: vec4f };
@group(0) @binding(0) var<uniform> face: Face;
struct VOut { @builtin(position) clip: vec4f, @location(0) n: vec3f };
@vertex fn vs(@location(0) position: vec3f, @location(1) normal: vec3f) -> VOut {
  // Layer: +x, −x, +y, −y, +z, −z; (u, v) as bodyNormal() reads them.
  let layer = i32(face.axis.x);
  var u = 0.0; var v = 0.0; var m = 0.0;
  switch layer {
    case 0: { u = position.y; v = position.z; m = position.x; }
    case 1: { u = position.y; v = position.z; m = -position.x; }
    case 2: { u = position.z; v = position.x; m = position.y; }
    case 3: { u = position.z; v = position.x; m = -position.y; }
    case 4: { u = position.x; v = position.y; m = position.z; }
    default: { u = position.x; v = position.y; m = -position.z; }
  }
  var o: VOut;
  o.clip = vec4f(u, v, 0.5 * m, m);
  o.n = normal;
  return o;
}
@fragment fn fs(in: VOut) -> @location(0) vec4f { return vec4f(normalize(in.n), 1.0); }
`;

const QUAD = /* wgsl */ `
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = array<vec2f, 3>(vec2f(-1.0, -3.0), vec2f(-1.0, 1.0), vec2f(3.0, 1.0));
  return vec4f(p[i], 0.0, 1.0);
}
`;

function aoShader(multisampled: boolean, taps: number) {
  const depthType = multisampled ? 'texture_depth_multisampled_2d' : 'texture_depth_2d';
  return /* wgsl */ `
${COMMON}
${QUAD}
@group(0) @binding(1) var depth: ${depthType};
fn depthAt(q: vec2i) -> f32 {
  let c = clamp(q, vec2i(0), vec2i(frame.size.xy) - 1);
  return textureLoad(depth, c, 0);
}
fn viewAt(q: vec2i, d: f32) -> vec3f {
  let uv = (vec2f(q) + 0.5) * frame.size.zw;
  let clip = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
  let v = frame.invProj * clip;
  return v.xyz / v.w;
}
@fragment fn fs(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  // Half resolution: one full-resolution depth texel per output pixel.
  let q = vec2i(floor(frag.xy)) * 2;
  let d = depthAt(q);
  if (d >= 0.99999) { return vec4f(1.0); }
  let p = viewAt(q, d);
  let pr = viewAt(q + vec2i(1, 0), depthAt(q + vec2i(1, 0)));
  let pl = viewAt(q - vec2i(1, 0), depthAt(q - vec2i(1, 0)));
  let pu = viewAt(q - vec2i(0, 1), depthAt(q - vec2i(0, 1)));
  let pd = viewAt(q + vec2i(0, 1), depthAt(q + vec2i(0, 1)));
  var dx = p - pl;
  if (abs(pr.z - p.z) < abs(p.z - pl.z)) { dx = pr - p; }
  var dy = p - pd;
  if (abs(pu.z - p.z) < abs(p.z - pd.z)) { dy = pu - p; }
  let n = normalize(cross(dx, dy));
  let radius = frame.misc.w;
  let ssr = radius * frame.misc.z / max(-p.z, 1e-3);
  let spin = 6.2831853 * fract(52.9829189 * fract(dot(frag.xy, vec2f(0.06711056, 0.00583715))));
  var sum = 0.0;
  let rr = radius * radius;
  for (var i = 0; i < ${taps}; i++) {
    let t = (f32(i) + 0.5) / ${taps}.0;
    let a = t * 6.2831853 * 7.0 + spin;
    let o = vec2f(cos(a), -sin(a)) * t * ssr;
    let s = q + vec2i(round(o));
    let qq = viewAt(s, depthAt(s));
    let w = qq - p;
    let vv = dot(w, w);
    let cosine = dot(w, n) * inverseSqrt(vv + 1e-8);
    let f = max(rr - vv, 0.0) / rr;
    sum += f * max(cosine - 0.12, 0.0);
  }
  let ao = max(0.0, 1.0 - 1.6 * 2.2 * sum / ${taps}.0);
  return vec4f(ao, ao, ao, 1.0);
}
`;
}

function blurShader(multisampled: boolean) {
  const depthType = multisampled ? 'texture_depth_multisampled_2d' : 'texture_depth_2d';
  return /* wgsl */ `
${COMMON}
${QUAD}
@group(0) @binding(1) var ao: texture_2d<f32>;
@group(0) @binding(2) var depth: ${depthType};
fn depthAt(q: vec2i) -> f32 {
  return textureLoad(depth, clamp(q, vec2i(0), vec2i(frame.size.xy) - 1), 0);
}
@fragment fn fs(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let q = vec2i(floor(frag.xy));
  let edge = vec2i(textureDimensions(ao)) - 1;
  let centre = depthAt(q * 2);
  var sum = 0.0;
  var weight = 0.0;
  for (var x = -2; x < 2; x++) {
    for (var y = -2; y < 2; y++) {
      let s = clamp(q + vec2i(x, y), vec2i(0), edge);
      let d = depthAt(s * 2);
      let w = 1.0 / (1e-4 + abs(d - centre) * 4000.0);
      sum += textureLoad(ao, s, 0).r * w;
      weight += w;
    }
  }
  let a = sum / weight;
  return vec4f(a, a, a, 1.0);
}
`;
}

const FINAL_SHADER = /* wgsl */ `
${COMMON}
${QUAD}
@group(0) @binding(1) var scene: texture_2d<f32>;
@group(0) @binding(2) var ao: texture_2d<f32>;
@group(0) @binding(3) var linearSampler: sampler;

fn agxContrast(x: vec3f) -> vec3f {
  let x2 = x * x;
  let x4 = x2 * x2;
  return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}
fn agx(c0: vec3f) -> vec3f {
  let toRec2020 = mat3x3f(vec3f(0.6274, 0.0691, 0.0164), vec3f(0.3293, 0.9195, 0.0880), vec3f(0.0433, 0.0113, 0.8956));
  let fromRec2020 = mat3x3f(vec3f(1.6605, -0.1246, -0.0182), vec3f(-0.5876, 1.1329, -0.1006), vec3f(-0.0728, -0.0083, 1.1187));
  let inset = mat3x3f(vec3f(0.856627153315983, 0.137318972929847, 0.11189821299995), vec3f(0.0951212405381588, 0.761241990602591, 0.0767994186031903), vec3f(0.0482516061458583, 0.101439036467562, 0.811302368396859));
  let outset = mat3x3f(vec3f(1.1271005818144368, -0.1413297634984383, -0.14132976349843826), vec3f(-0.11060664309660323, 1.157823702216272, -0.11060664309660294), vec3f(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405));
  let minEv = -12.47393;
  let maxEv = 4.026069;
  var c = inset * (toRec2020 * c0);
  c = max(c, vec3f(1e-10));
  c = clamp((log2(c) - minEv) / (maxEv - minEv), vec3f(0.0), vec3f(1.0));
  c = agxContrast(c);
  c = outset * c;
  c = pow(max(vec3f(0.0), c), vec3f(2.2));
  c = fromRec2020 * c;
  return clamp(c, vec3f(0.0), vec3f(1.0));
}
fn toSrgb(c: vec3f) -> vec3f {
  let lo = c * 12.92;
  let hi = pow(c, vec3f(0.41666)) * 1.055 - 0.055;
  return select(hi, lo, c <= vec3f(0.0031308));
}
fn hash(p: vec2f) -> f32 {
  var p3 = fract(vec3f(p.x, p.y, p.x) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
@fragment fn fs(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let q = vec2i(floor(frag.xy));
  var c = textureLoad(scene, q, 0).rgb;
  c = c / max(1.0 - max(max(c.r, c.g), c.b), 1e-3);
  if (frame.post.w > 0.0) {
    let uv = frag.xy * frame.size.zw;
    let a = textureSampleLevel(ao, linearSampler, uv, 0.0).r;
    c *= mix(1.0, a, frame.post.w);
  }
  c *= frame.post.x;
  c = toSrgb(agx(c));
  let vuv = frag.xy * frame.size.zw;
  let d = vuv - 0.5;
  c *= 1.0 - frame.post.z * smoothstep(0.25, 0.95, dot(d, d) * 2.0);
  let l = dot(c, vec3f(0.333));
  let t = frame.misc.x;
  let g = hash(frag.xy + fract(t) * 97.0) + hash(frag.yx * 1.31 + fract(t * 1.7) * 61.0) - 1.0;
  c += g * frame.post.y * (0.35 + 2.6 * l * (1.0 - l));
  return vec4f(max(c, vec3f(0.0)), 1.0);
}
`;

// ----------------------------------------------------------------- renderer

interface ResidentMesh {
  vertices: GPUBuffer;
  indices: GPUBuffer;
  indirect: GPUBuffer;
  triangles: number;
}


export class ResidentRenderer {
  private context: GPUCanvasContext;
  private format: GPUTextureFormat;
  private frameBuffer: GPUBuffer;
  private impBuffer: GPUBuffer;
  private ghostBuffer: GPUBuffer;
  private bodyNormals: GPUTexture;
  private moonTexture: GPUTexture;
  private moonSampler: GPUSampler;
  private shadowTexture: GPUTexture;
  private linear: GPUSampler;
  private compare: GPUSampler;
  private beautyPipeline: GPURenderPipeline;
  private shadowPipeline: GPURenderPipeline;
  private ghostPipeline: GPURenderPipeline;
  private aoPipeline: GPURenderPipeline;
  private blurPipeline: GPURenderPipeline;
  private finalPipeline: GPURenderPipeline;
  private ghostMeshes = new Map<number, { vb: GPUBuffer; ib: GPUBuffer; count: number }>();
  private targets: { width: number; height: number; color: GPUTexture; resolve: GPUTexture; depth: GPUTexture; ao: GPUTexture; blur: GPUTexture } | null = null;
  private mesh: ResidentMesh | null = null;
  private impactors: ResidentImpactor[] = [];
  private readonly ms: boolean;

  constructor(
    private device: GPUDevice,
    canvas: OffscreenCanvas,
    private settings: RenderSettings,
  ) {
    this.ms = settings.samples > 1;
    this.context = canvas.getContext('webgpu') as GPUCanvasContext;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device, format: this.format, alphaMode: 'opaque' });
    this.frameBuffer = device.createBuffer({ size: 16 * 4 * 4 + 6 * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.impBuffer = device.createBuffer({ size: MAX_IMPACTORS * 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.ghostBuffer = device.createBuffer({ size: 256 * (MAX_IMPACTORS + 1), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bodyNormals = device.createTexture({
      size: [BAKE_SIZE, BAKE_SIZE, 6],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    // The Moon's albedo (src/hero/body.ts): the same bytes the WebGL lane
    // samples, wrapping round in longitude.
    this.moonTexture = device.createTexture({
      size: [MOON_MAP_WIDTH, MOON_MAP_HEIGHT],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: this.moonTexture }, moonMap() as Uint8Array<ArrayBuffer>, { bytesPerRow: MOON_MAP_WIDTH * 4 }, [MOON_MAP_WIDTH, MOON_MAP_HEIGHT]);
    this.moonSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'clamp-to-edge' });
    this.shadowTexture = device.createTexture({
      size: [settings.shadowMap, settings.shadowMap],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.linear = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    this.compare = device.createSampler({ compare: 'less-equal', magFilter: 'linear', minFilter: 'linear' });

    const positions: GPUVertexBufferLayout = { arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] };
    const beauty = device.createShaderModule({ code: beautyShader(settings.octaves, settings.search, settings.filter) });
    const multisample: GPUMultisampleState = { count: this.ms ? 4 : 1 };
    const depthState: GPUDepthStencilState = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' };
    this.beautyPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: beauty, entryPoint: 'vs', buffers: [positions] },
      fragment: { module: beauty, entryPoint: 'fs', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
      depthStencil: depthState,
      multisample,
    });
    const shadow = device.createShaderModule({ code: SHADOW_SHADER });
    this.shadowPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: shadow, entryPoint: 'vs', buffers: [positions] },
      // Back faces into the map, as three.js does for front-sided materials.
      primitive: { topology: 'triangle-list', cullMode: 'front', frontFace: 'ccw' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });
    const ghost = device.createShaderModule({ code: GHOST_SHADER });
    this.ghostPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: {
        module: ghost,
        entryPoint: 'vs',
        buffers: [{ arrayStride: 24, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' }] }],
      },
      fragment: {
        module: ghost,
        entryPoint: 'fs',
        targets: [{ format: 'rgba16float', blend: { color: { srcFactor: 'one', dstFactor: 'one' }, alpha: { srcFactor: 'one', dstFactor: 'one' } } }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less' },
      multisample,
    });
    const quad = (code: string, format: GPUTextureFormat) => {
      const module = device.createShaderModule({ code });
      return device.createRenderPipeline({
        layout: 'auto',
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format }] },
        primitive: { topology: 'triangle-list' },
      });
    };
    this.aoPipeline = quad(aoShader(this.ms, this.ms ? 12 : 8), 'rgba8unorm');
    this.blurPipeline = quad(blurShader(this.ms), 'rgba8unorm');
    this.finalPipeline = quad(FINAL_SHADER, this.format);
    for (const kind of KINDS) {
      const shape = unitShape(kind);
      const n = shape.positions.length / 3;
      const data = new Float32Array(n * 6);
      for (let i = 0; i < n; i++) {
        data.set(shape.positions.subarray(i * 3, i * 3 + 3), i * 6);
        data.set(shape.normals.subarray(i * 3, i * 3 + 3), i * 6 + 3);
      }
      const vb = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(vb, 0, data);
      const ib = device.createBuffer({ size: shape.indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(ib, 0, shape.indices as Uint32Array<ArrayBuffer>);
      this.ghostMeshes.set(shape.code, { vb, ib, count: shape.indices.length });
    }
  }

  /** Bakes the body's smooth normals (from its mesh) into six faces. */
  bakeBody(positions: Float32Array, indices: Uint32Array) {
    const device = this.device;
    const n = positions.length / 3;
    const normals = new Float32Array(positions.length);
    for (let f = 0; f < indices.length; f += 3) {
      const a = indices[f] * 3, b = indices[f + 1] * 3, c = indices[f + 2] * 3;
      const ux = positions[b] - positions[a], uy = positions[b + 1] - positions[a + 1], uz = positions[b + 2] - positions[a + 2];
      const vx = positions[c] - positions[a], vy = positions[c + 1] - positions[a + 1], vz = positions[c + 2] - positions[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      for (const i of [a, b, c]) { normals[i] += nx; normals[i + 1] += ny; normals[i + 2] += nz; }
    }
    const data = new Float32Array(n * 6);
    for (let i = 0; i < n; i++) {
      const l = Math.hypot(normals[i * 3], normals[i * 3 + 1], normals[i * 3 + 2]) || 1;
      data.set([positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2], normals[i * 3] / l, normals[i * 3 + 1] / l, normals[i * 3 + 2] / l], i * 6);
    }
    const vb = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(vb, 0, data);
    const ib = device.createBuffer({ size: indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(ib, 0, indices as Uint32Array<ArrayBuffer>);
    const module = device.createShaderModule({ code: BAKE_SHADER });
    const pipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: {
        module,
        entryPoint: 'vs',
        buffers: [{ arrayStride: 24, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' }] }],
      },
      fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const encoder = device.createCommandEncoder();
    const faces: GPUBuffer[] = [];
    for (let layer = 0; layer < 6; layer++) {
      const ub = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(ub, 0, Float32Array.from([layer, 0, 0, 0]));
      faces.push(ub);
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: this.bodyNormals.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1 }),
          clearValue: { r: 0, g: 0, b: 1, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: ub } }] }));
      pass.setVertexBuffer(0, vb);
      pass.setIndexBuffer(ib, 'uint32');
      pass.drawIndexed(indices.length);
      pass.end();
    }
    device.queue.submit([encoder.finish()]);
    void device.queue.onSubmittedWorkDone().then(() => {
      vb.destroy();
      ib.destroy();
      for (const f of faces) f.destroy();
    });
  }

  /** A visitor shape for its ghost: interleaved positions and normals. */
  setGhostShape(code: number, data: Float32Array, indices: Uint32Array) {
    const device = this.device;
    const old = this.ghostMeshes.get(code);
    if (old && old.vb.size === data.byteLength && old.count === indices.length) {
      device.queue.writeBuffer(old.vb, 0, data as Float32Array<ArrayBuffer>);
      return;
    }
    if (old) {
      old.vb.destroy();
      old.ib.destroy();
    }
    const vb = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(vb, 0, data as Float32Array<ArrayBuffer>);
    const ib = device.createBuffer({ size: indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(ib, 0, indices as Uint32Array<ArrayBuffer>);
    this.ghostMeshes.set(code, { vb, ib, count: indices.length });
  }

  /** The Boolean's latest resident result and the impactors that cut it. */
  setMesh(mesh: ResidentMesh, impactors: ResidentImpactor[]) {
    this.mesh = mesh;
    this.impactors = impactors.slice(0, MAX_IMPACTORS);
  }

  /** Frees what this renderer made (the result's buffers are the engine's). */
  dispose() {
    for (const b of [this.frameBuffer, this.impBuffer, this.ghostBuffer]) b.destroy();
    this.bodyNormals.destroy();
    this.moonTexture.destroy();
    this.shadowTexture.destroy();
    if (this.targets) for (const t of [this.targets.color, this.targets.resolve, this.targets.depth, this.targets.ao, this.targets.blur]) t.destroy();
    this.targets = null;
    for (const g of this.ghostMeshes.values()) {
      g.vb.destroy();
      g.ib.destroy();
    }
    this.ghostMeshes.clear();
  }

  get hasMesh() {
    return this.mesh !== null;
  }

  private ensureTargets(width: number, height: number) {
    if (this.targets && this.targets.width === width && this.targets.height === height) return this.targets;
    if (this.targets) for (const t of [this.targets.color, this.targets.resolve, this.targets.depth, this.targets.ao, this.targets.blur]) t.destroy();
    const device = this.device;
    const count = this.ms ? 4 : 1;
    const hw = Math.max(1, Math.ceil(width / 2));
    const hh = Math.max(1, Math.ceil(height / 2));
    this.targets = {
      width,
      height,
      color: device.createTexture({ size: [width, height], format: 'rgba16float', sampleCount: count, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }),
      resolve: device.createTexture({ size: [width, height], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }),
      depth: device.createTexture({ size: [width, height], format: 'depth32float', sampleCount: count, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }),
      ao: device.createTexture({ size: [hw, hh], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }),
      blur: device.createTexture({ size: [hw, hh], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }),
    };
    return this.targets;
  }

  render(state: FrameState, canvas: OffscreenCanvas) {
    const mesh = this.mesh;
    if (!mesh) return false;
    const device = this.device;
    const width = Math.max(1, Math.round(state.width));
    const height = Math.max(1, Math.round(state.height));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const t = this.ensureTargets(width, height);

    // Frame uniforms.
    const proj = mul(GL_TO_WEBGPU, state.proj);
    const viewProj = mul(proj, state.view);
    const sunPos = state.sun;
    const lightView = lookAt(sunPos, [0, 0, 0], [0, 1, 0]);
    const reach = 1.5;
    const sunDistance = Math.hypot(sunPos[0], sunPos[1], sunPos[2]);
    const lightViewProj = mul(ortho(-reach, reach, -reach, reach, sunDistance - 2, sunDistance + 2), lightView);
    const map = this.settings.shadowMap;
    const f = new Float32Array(16 * 4 + 6 * 4);
    f.set(viewProj, 0);
    f.set(state.model, 16);
    f.set(lightViewProj, 32);
    f.set(invert(proj), 48);
    f.set([state.camera[0], state.camera[1], state.camera[2], 0], 64);
    f.set([sunPos[0], sunPos[1], sunPos[2], 5.4], 68);
    // Same texel penumbra and biases as the WebGL hero (its light frustum
    // is 4 units deep too).
    f.set([5 * (map / 4096), map, -0.00015, 0.008], 72);
    f.set([state.time, this.impactors.length, (state.proj[5] * height) / 2, 0.07], 76);
    f.set([1.3, state.grain, 0.28, this.settings.ao ? 0.7 : 0], 80);
    f.set([width, height, 1 / width, 1 / height], 84);
    device.queue.writeBuffer(this.frameBuffer, 0, f);
    const imps = new Float32Array(MAX_IMPACTORS * 20);
    this.impactors.forEach((m, k) => {
      const r = m.rot;
      const mp = m.params;
      imps.set([r[0], r[1], r[2], mp[0], r[3], r[4], r[5], mp[1], r[6], r[7], r[8], mp[2], m.centre[0], m.centre[1], m.centre[2], m.size, m.code, m.rim, m.floor, m.core], k * 20);
    });
    device.queue.writeBuffer(this.impBuffer, 0, imps);
    const ghosts = state.ghosts.filter((g) => g.strength > 0.004).slice(0, MAX_IMPACTORS + 1);
    const ghostData = new Float32Array((256 / 4) * Math.max(1, ghosts.length));
    ghosts.forEach((g, i) => {
      const r = g.rot, s = g.size;
      // Shape frame to body space (transpose of rot, scaled), then the body's turn.
      const local = Float32Array.from([
        r[0] * s, r[1] * s, r[2] * s, 0,
        r[3] * s, r[4] * s, r[5] * s, 0,
        r[6] * s, r[7] * s, r[8] * s, 0,
        g.centre[0], g.centre[1], g.centre[2], 1,
      ]);
      ghostData.set(mul(state.model, local), i * 64);
      ghostData[i * 64 + 16] = g.strength;
    });
    if (ghosts.length) device.queue.writeBuffer(this.ghostBuffer, 0, ghostData);

    const encoder = device.createCommandEncoder();
    // Shadow map: the result, from the sun.
    {
      const pass = encoder.beginRenderPass({
        colorAttachments: [],
        depthStencilAttachment: { view: this.shadowTexture.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
      });
      pass.setPipeline(this.shadowPipeline);
      pass.setBindGroup(0, device.createBindGroup({ layout: this.shadowPipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.frameBuffer } }] }));
      pass.setVertexBuffer(0, mesh.vertices);
      pass.setIndexBuffer(mesh.indices, 'uint32');
      pass.drawIndexedIndirect(mesh.indirect, 0);
      pass.end();
    }
    // Beauty: the result where it lies, then the impactor ghosts.
    {
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: t.color.createView(),
          resolveTarget: this.ms ? t.resolve.createView() : undefined,
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          loadOp: 'clear',
          storeOp: this.ms ? 'discard' : 'store',
        }],
        depthStencilAttachment: { view: t.depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
      });
      pass.setPipeline(this.beautyPipeline);
      pass.setBindGroup(0, device.createBindGroup({
        layout: this.beautyPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.frameBuffer } },
          { binding: 1, resource: { buffer: this.impBuffer } },
          { binding: 2, resource: this.bodyNormals.createView({ dimension: '2d-array' }) },
          { binding: 3, resource: this.linear },
          { binding: 4, resource: this.shadowTexture.createView() },
          { binding: 5, resource: this.compare },
          { binding: 6, resource: this.moonTexture.createView() },
          { binding: 7, resource: this.moonSampler },
        ],
      }));
      pass.setVertexBuffer(0, mesh.vertices);
      pass.setIndexBuffer(mesh.indices, 'uint32');
      pass.drawIndexedIndirect(mesh.indirect, 0);
      if (ghosts.length) {
        pass.setPipeline(this.ghostPipeline);
        pass.setBindGroup(0, device.createBindGroup({ layout: this.ghostPipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.frameBuffer } }] }));
        ghosts.forEach((g, i) => {
          const geometry = this.ghostMeshes.get(g.code);
          if (!geometry) return;
          pass.setBindGroup(1, device.createBindGroup({
            layout: this.ghostPipeline.getBindGroupLayout(1),
            entries: [{ binding: 0, resource: { buffer: this.ghostBuffer, offset: i * 256, size: 80 } }],
          }));
          pass.setVertexBuffer(0, geometry.vb);
          pass.setIndexBuffer(geometry.ib, 'uint32');
          pass.drawIndexed(geometry.count);
        });
      }
      pass.end();
    }
    const sceneTexture = this.ms ? t.resolve : t.color;
    if (this.settings.ao) {
      const pass = encoder.beginRenderPass({ colorAttachments: [{ view: t.ao.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 1, g: 1, b: 1, a: 1 } }] });
      pass.setPipeline(this.aoPipeline);
      pass.setBindGroup(0, device.createBindGroup({
        layout: this.aoPipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: this.frameBuffer } }, { binding: 1, resource: t.depth.createView() }],
      }));
      pass.draw(3);
      pass.end();
      const blur = encoder.beginRenderPass({ colorAttachments: [{ view: t.blur.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 1, g: 1, b: 1, a: 1 } }] });
      blur.setPipeline(this.blurPipeline);
      blur.setBindGroup(0, device.createBindGroup({
        layout: this.blurPipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: this.frameBuffer } }, { binding: 1, resource: t.ao.createView() }, { binding: 2, resource: t.depth.createView() }],
      }));
      blur.draw(3);
      blur.end();
    }
    {
      const pass = encoder.beginRenderPass({
        colorAttachments: [{ view: this.context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      });
      pass.setPipeline(this.finalPipeline);
      pass.setBindGroup(0, device.createBindGroup({
        layout: this.finalPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.frameBuffer } },
          { binding: 1, resource: sceneTexture.createView() },
          { binding: 2, resource: (this.settings.ao ? t.blur : t.ao).createView() },
          { binding: 3, resource: this.linear },
        ],
      }));
      pass.draw(3);
      pass.end();
    }
    device.queue.submit([encoder.finish()]);
    return true;
  }
}

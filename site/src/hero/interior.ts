// The Moon's interior, for the walls the visitor's tool cuts: nested shells
// by distance from the centre, after the classic cutaway illustration. A
// thin grey crust (the surface's own albedo), a thick, clearly dark mantle,
// then rock glowing deep red to orange hotter inward, an orange-to-yellow
// outer core and a yellow-white inner core, each shell edged by a darker
// seam. Soft, grainy boundaries, so the shells read as layers rather than
// one gradient. The only colour in the hero: what the Boolean reveals.
//
// Both renderers take the same functions (GLSL for WebGL, WGSL for the
// resident lane) at body-space positions, so every lane shows the same
// layers. Which faces are cut walls is decided as each renderer already
// decides its crater walls: Boolean provenance (the CPU lane reports the
// tool triangle each result face came from), else the face lying on an
// impactor's surface by its signed distance (GPU lanes). Only the visitor's
// tools (the cursor and the shapes it placed) open onto the interior; the
// automatic craters keep the surface's albedo however deep they dive.
//
// The glow is emitted light in the HDR pass, before AgX (src/lib/render/
// post.ts and the resident final pass). AgX desaturates bright colours
// strongly, so the emitted colours are AgX's preimages of the target display
// colours (solved numerically against three.js's AgX at exposure 1.3,
// sampled from the reference cutaway illustration): saturated
// orange and yellow need slightly negative blue going in, which the
// half-float targets of both lanes carry through to the tone map.

/** Shell radii (body radii, the mean surface at 1). */
export const INTERIOR = {
  /** Crust down to here (below the lowest mare floor). */
  crust: 0.93,
  /** Mantle down to here. */
  mantle: 0.71,
  /** Outer core (orange to yellow) and inner core (yellow-white). */
  outer: 0.42,
  inner: 0.235,
};

/** Mantle albedo: dark grey rock, about a fifth of the highlands' grey. */
const MANTLE_ALBEDO = 0.0075;

/**
 * The emitted light by radius: linear-sRGB scene values that AgX at the
 * hero's exposure (1.3) turns into these display colours. The hot rock runs
 * from deep red at the mantle's foot, 0.71 (96,22,14), through 0.66
 * (165,40,18), 0.6 (212,76,20) and 0.53 (240,112,22) to 0.47 (254,145,20),
 * so a fresh cut, whose floor lies near 0.5, glows orange at its heart and
 * dims to red at its rim; then 0.43 (255,160,16). The outer core runs from
 * 0.41 (255,170,24) to 0.25 (255,208,52) yellow; the inner core from 0.22
 * (253,240,130) to the centre (255,252,225), white hot.
 */
const GLOW_KEYS: [number, [number, number, number]][] = [
  [0.71, [0.0705, 0.0075, 0.0048]],
  [0.66, [0.2541, 0.0027, -0.0039]],
  [0.6, [0.6129, -0.0023, -0.03]],
  [0.53, [1.1719, 0.0036, -0.0807]],
  [0.47, [1.8983, 0.0482, -0.1613]],
  [0.43, [2.1473, 0.1203, -0.2019]],
  [0.41, [2.4163, 0.1789, -0.2384]],
  [0.25, [3.6066, 0.77, -0.4712]],
  [0.22, [5.5751, 3.4189, -1.0683]],
  [0.06, [16.508, 10.198, -1.3154]],
];

const f = (v: number) => v.toFixed(4);

/** `heroLayer(p)`: wall albedo (rgb) and how much is crust (a: 1 keeps the
 * surface's albedo); `heroGlow(p)`: the hot shells' emitted light (linear
 * HDR); `heroHot(p)`: how much is glowing (1), where the renderers drop the
 * specular sheen that would grey the glow. */
export function interiorShader(lang: 'glsl' | 'wgsl'): string {
  const { crust, mantle, outer, inner } = INTERIOR;
  const glsl = lang === 'glsl';
  const v3 = glsl ? 'vec3' : 'vec3f';
  const key = ([r, g, b]: [number, number, number]) => `${v3}(${f(r)}, ${f(g)}, ${f(b)})`;
  // The keys, as a chain of soft steps down the radius.
  const chain = GLOW_KEYS.slice(1)
    .map(([r, c], i) => `  c = mix(c, ${key(c)}, hiStep(${f(GLOW_KEYS[i][0])}, ${f(r)}, r));`)
    .join('\n');
  // A darker seam where one shell meets the next.
  const seam = (at: number) => `exp(-((r - ${f(at)}) * (r - ${f(at)})) * ${f(1 / 0.009 ** 2)})`;
  const glow = `
  c = ${key(GLOW_KEYS[0][1])};
${chain}
  // The shells' seams, the grain's hotter and cooler patches, and nothing
  // above the mantle's foot.
  let seams = 1.0 - 0.45 * ${seam(outer)} - 0.4 * ${seam(inner)};
  return c * seams * (0.82 + 0.36 * g) * hiStep(${f(mantle + 0.012)}, ${f(mantle - 0.008)}, r);`;
  const layer = (decl: string) => `
  // Mantle rock: dark grey with a coarse, irregular grain (no regular
  // strata), a little darker still at its foot; the hot rock below is
  // near black but for its glow.
  ${decl} rock = 0.75 + 0.5 * hiNoise(p * 23.0 + 1.7) * g;
  ${decl} foot = hiStep(${f(mantle + 0.05)}, ${f(mantle)}, r);`;
  if (glsl)
    return `
float hiHash(vec3 p) {
  p = fract(p * 0.3183099 + vec3(0.71, 0.113, 0.419));
  p *= 17.0;
  return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
float hiNoise(vec3 x) {
  vec3 i = floor(x);
  vec3 u = fract(x);
  u = u * u * (3.0 - 2.0 * u);
  return mix(
    mix(mix(hiHash(i), hiHash(i + vec3(1.0, 0.0, 0.0)), u.x), mix(hiHash(i + vec3(0.0, 1.0, 0.0)), hiHash(i + vec3(1.0, 1.0, 0.0)), u.x), u.y),
    mix(mix(hiHash(i + vec3(0.0, 0.0, 1.0)), hiHash(i + vec3(1.0, 0.0, 1.0)), u.x), mix(hiHash(i + vec3(0.0, 1.0, 1.0)), hiHash(i + vec3(1.0, 1.0, 1.0)), u.x), u.y),
    u.z);
}
// Smoothstep that also runs downhill (a > b), which the built-in leaves undefined.
float hiStep(float a, float b, float x) { float t = clamp((x - a) / (b - a), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }
float heroGrain(vec3 p) { return 0.55 * hiNoise(p * 11.0) + 0.3 * hiNoise(p * 37.0 + 5.3) + 0.15 * hiNoise(p * 110.0 - 2.1); }
vec4 heroLayer(vec3 p) {
  float g = heroGrain(p);
  float r = length(p) + 0.02 * (g - 0.5);${layer('float')}
  vec3 mantleRock = vec3(${f(MANTLE_ALBEDO)}, ${f(MANTLE_ALBEDO * 0.98)}, ${f(MANTLE_ALBEDO * 0.95)}) * rock * (1.0 - 0.35 * foot);
  vec3 hotRock = vec3(0.0025, 0.0012, 0.001);
  vec3 a = mix(hotRock, mantleRock, hiStep(${f(mantle - 0.01)}, ${f(mantle + 0.01)}, r));
  return vec4(a, hiStep(${f(crust - 0.012)}, ${f(crust + 0.012)}, r));
}
float heroHot(vec3 p) { return hiStep(${f(mantle + 0.012)}, ${f(mantle - 0.008)}, length(p) + 0.02 * (heroGrain(p) - 0.5)); }
vec3 heroGlow(vec3 p) {
  float g = heroGrain(p);
  float r = length(p) + 0.02 * (g - 0.5);
  vec3 c;${glow.replace('let seams', 'float seams')}
}
`;
  return `
fn hiHash(q: vec3f) -> f32 {
  var p = fract(q * 0.3183099 + vec3f(0.71, 0.113, 0.419));
  p *= 17.0;
  return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
fn hiNoise(x: vec3f) -> f32 {
  let i = floor(x);
  var u = fract(x);
  u = u * u * (3.0 - 2.0 * u);
  return mix(
    mix(mix(hiHash(i), hiHash(i + vec3f(1.0, 0.0, 0.0)), u.x), mix(hiHash(i + vec3f(0.0, 1.0, 0.0)), hiHash(i + vec3f(1.0, 1.0, 0.0)), u.x), u.y),
    mix(mix(hiHash(i + vec3f(0.0, 0.0, 1.0)), hiHash(i + vec3f(1.0, 0.0, 1.0)), u.x), mix(hiHash(i + vec3f(0.0, 1.0, 1.0)), hiHash(i + vec3f(1.0, 1.0, 1.0)), u.x), u.y),
    u.z);
}
fn hiStep(a: f32, b: f32, x: f32) -> f32 { let t = clamp((x - a) / (b - a), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }
fn heroGrain(p: vec3f) -> f32 { return 0.55 * hiNoise(p * 11.0) + 0.3 * hiNoise(p * 37.0 + 5.3) + 0.15 * hiNoise(p * 110.0 - 2.1); }
fn heroLayer(p: vec3f) -> vec4f {
  let g = heroGrain(p);
  let r = length(p) + 0.02 * (g - 0.5);${layer('let')}
  let mantleRock = vec3f(${f(MANTLE_ALBEDO)}, ${f(MANTLE_ALBEDO * 0.98)}, ${f(MANTLE_ALBEDO * 0.95)}) * rock * (1.0 - 0.35 * foot);
  let hotRock = vec3f(0.0025, 0.0012, 0.001);
  let a = mix(hotRock, mantleRock, hiStep(${f(mantle - 0.01)}, ${f(mantle + 0.01)}, r));
  return vec4f(a, hiStep(${f(crust - 0.012)}, ${f(crust + 0.012)}, r));
}
fn heroHot(p: vec3f) -> f32 { return hiStep(${f(mantle + 0.012)}, ${f(mantle - 0.008)}, length(p) + 0.02 * (heroGrain(p) - 0.5)); }
fn heroGlow(p: vec3f) -> vec3f {
  let g = heroGrain(p);
  let r = length(p) + 0.02 * (g - 0.5);
  var c: vec3f;${glow}
}
`;
}

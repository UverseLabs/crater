// Surface detail shared by every plaster and regolith material: procedural
// noise in the model's own space (so it sticks to a turning model), used for
// a faint albedo mottle and a micro-relief bump in the shader. No textures,
// no extra geometry; the bump fades out where it would alias.
import { quality } from './quality';

const OCTAVES = quality.compiled.samples > 0 ? 3 : 2;

/** Declarations: include after `#include <common>` in a fragment shader that
 * has `varying vec3 vObj` (model-space position). */
export const SURFACE_GLSL = /* glsl */ `
varying vec3 vObj;
uniform float uMicro;
uniform float uMicroFreq;
uniform float uMottle;
uniform float uMottleFreq;

float craterHash(vec3 p) {
  p = fract(p * 0.3183099 + vec3(0.71, 0.113, 0.419));
  p *= 17.0;
  return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}

float craterNoise(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(craterHash(i), craterHash(i + vec3(1.0, 0.0, 0.0)), f.x),
        mix(craterHash(i + vec3(0.0, 1.0, 0.0)), craterHash(i + vec3(1.0, 1.0, 0.0)), f.x), f.y),
    mix(mix(craterHash(i + vec3(0.0, 0.0, 1.0)), craterHash(i + vec3(1.0, 0.0, 1.0)), f.x),
        mix(craterHash(i + vec3(0.0, 1.0, 1.0)), craterHash(i + vec3(1.0, 1.0, 1.0)), f.x), f.y),
    f.z);
}

float craterFbm(vec3 p, int octaves) {
  float sum = 0.0;
  float amp = 0.5;
  for (int i = 0; i < ${OCTAVES}; i++) {
    if (i >= octaves) break;
    sum += amp * craterNoise(p);
    p = p * 2.07 + vec3(17.1, 3.3, 9.7);
    amp *= 0.5;
  }
  return sum;
}

#ifdef USE_CRATER_FIELD
// Regolith: a dense population of small craters in the shader, three sizes
// of them, as an analytic slope field (smooth per pixel, no derivative
// blocks). A crater is a sphere's cross-section with the surface: bowl,
// raised rim, a faint bright ring. The live Boolean cuts the big ones.
uniform float uCraterFreq;
uniform float uCraterSlope;
uniform mat3 normalMatrix;
vec3 cfGrad = vec3(0.0);
float cfAlbedo = 0.0;

void craterOctave(vec3 p, float fade, float density) {
  if (fade <= 0.0) return;
  vec3 base = floor(p - 0.5);
  for (int i = 0; i < 8; i++) {
    vec3 cell = base + vec3(float(i & 1), float((i >> 1) & 1), float((i >> 2) & 1));
    float w = craterHash(cell + 0.37);
    if (w > density) continue;
    w /= density;
    vec3 f = cell + vec3(craterHash(cell + 11.3), craterHash(cell + 23.9), craterHash(cell + 41.1));
    float r = 0.14 + 0.34 * pow(fract(w * 13.7), 2.0);
    vec3 d = p - f;
    float dist = length(d);
    float t = dist / r;
    if (t >= 1.9 || dist < 1e-5) continue;
    float fresh = pow(fract(w * 7.31), 1.6);
    float depth = 0.07 + 0.3 * fresh;
    float rim = 0.02 + 0.07 * fresh;
    float e = (t - 1.0) / 0.22;
    float ring = exp(-e * e);
    // dh/dt: bowl depth·(t² − 1) inside, plus the rim's Gaussian ring.
    float dh = (t < 1.0 ? depth * 2.0 * t : 0.0) - rim * ring * 2.0 * e / 0.22;
    cfGrad += fade * dh * d / (dist * r) * r;
    // Fresh craters: a bright rim and floor; old ones sink into the mare.
    float halo = exp(-max(t - 1.0, 0.0) * 2.5) * step(1.0, t);
    cfAlbedo += fade * fresh * (0.2 * ring + 0.1 * halo + 0.08 * (t < 1.0 ? 1.0 : 0.0));
  }
}

void craterField() {
  vec3 p = vObj * uCraterFreq;
  float footprint = length(fwidth(p));
  // Three sizes, each fading out before its craters shrink under ~3 px.
  // Few large craters, many small ones.
  craterOctave(p, 1.0 - smoothstep(0.12, 0.3, footprint), 0.22);
  craterOctave(p * 2.31 + 7.7, 0.85 * (1.0 - smoothstep(0.12, 0.3, footprint * 2.31)), 0.42);
  craterOctave(p * 5.17 + 3.1, 0.65 * (1.0 - smoothstep(0.12, 0.3, footprint * 5.17)), 0.6);
}
#endif

/** Albedo multiplier: a broad, soft mottle around 1 (plaster), or maria and
 * crater rays (regolith). */
float surfaceMottle() {
#ifdef USE_CRATER_FIELD
  craterField();
  float m = craterFbm(vObj * uMottleFreq, 2);
  float maria = smoothstep(0.37, 0.45, m);
  float mid = craterFbm(vObj * uMottleFreq * 3.1 + 5.0, 2) - 0.375;
  float fine = craterFbm(vObj * uMottleFreq * 11.0, 2) - 0.375;
  return (1.0 - uMottle * maria) * (1.0 + 0.3 * mid + 0.14 * fine) * (1.0 + cfAlbedo);
#else
  if (uMottle <= 0.0) return 1.0;
  float n = craterFbm(vObj * uMottleFreq, 2) - 0.5;
  return 1.0 + uMottle * n;
#endif
}

/** Micro relief: perturbs a view-space normal by the gradient of a noise
 * height field, measured with screen-space derivatives. */
vec3 surfaceMicro(vec3 n, vec3 viewPos) {
#ifdef USE_CRATER_FIELD
  // The crater slopes, from model space into view space, then tilted onto
  // the surface's tangent plane.
  vec3 g = normalMatrix * cfGrad * uCraterSlope;
  n = normalize(n - (g - dot(g, n) * n));
#endif
  if (uMicro <= 0.0) return n;
  vec3 p = vObj * uMicroFreq;
  // Derivatives first, in uniform control flow.
  vec3 dpdx = dFdx(viewPos);
  vec3 dpdy = dFdy(viewPos);
  float footprint = length(fwidth(p)) * ${(1 << (OCTAVES - 1)).toFixed(1)};
  float h = craterFbm(p, ${OCTAVES});
  vec2 dh = vec2(dFdx(h), dFdy(h));
  // Fade where one pixel spans a noise cell of the finest octave: there the
  // bump only shimmers.
  float fade = 1.0 - smoothstep(0.3, 0.8, footprint);
  dh *= uMicro * fade;
  vec3 r1 = cross(dpdy, n);
  vec3 r2 = cross(n, dpdx);
  float det = dot(dpdx, r1);
  vec3 grad = sign(det) * (dh.x * r1 + dh.y * r2);
  return normalize(abs(det) * n - grad);
}
`;

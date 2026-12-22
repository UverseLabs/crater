// A short film with Crater's own cuts, rendered frame by frame: every picture is
// the mean of many with a moved lens, light and time, for depth of field, soft
// shadows and motion blur.
import '../../src/styles/tokens.css';
import { mountLogos } from '../../src/lib/common';
import * as T from 'three';
import { engine } from '../../src/tools/engine';
import { readSample } from '../../src/tools/files';
import { lookOf } from '../../src/tools/look';
import type { MeshData } from '../../src/tools/types';

const canvas = document.querySelector('canvas')!;
const renderer = new T.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
const [W, H] = [innerWidth, innerHeight];
renderer.setPixelRatio(1);
renderer.setSize(W, H, false);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = T.PCFShadowMap;
renderer.toneMapping = T.NoToneMapping;

const target = new T.WebGLRenderTarget(W, H, { type: T.HalfFloatType, samples: 4 });
const sum = new T.WebGLRenderTarget(W, H, { type: T.FloatType, depthBuffer: false });
const quad = new T.Mesh(new T.PlaneGeometry(2, 2));
quad.frustumCulled = false;
const flat = new T.OrthographicCamera(-1, 1, 1, -1, 0, 1);
const vertexShader = 'varying vec2 u; void main() { u = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }';
const add = new T.ShaderMaterial({ vertexShader, uniforms: { t: { value: target.texture }, w: { value: 1 } }, fragmentShader: 'varying vec2 u; uniform sampler2D t; uniform float w; void main() { gl_FragColor = vec4(min(texture2D(t, u).rgb, vec3(12.0)) * w, 1.0); }', blending: T.CustomBlending, blendSrc: T.OneFactor, blendDst: T.OneFactor, depthTest: false, depthWrite: false });
const [bw, bh] = [Math.ceil(W / 6), Math.ceil(H / 6)];
const small = () => new T.WebGLRenderTarget(bw, bh, { type: T.HalfFloatType, depthBuffer: false });
const [bright, swap, near, wide] = [small(), small(), small(), small()];
const pick = new T.ShaderMaterial({ vertexShader, depthTest: false, uniforms: { t: { value: sum.texture }, px: { value: new T.Vector2(1 / W, 1 / H) } }, fragmentShader: `varying vec2 u; uniform sampler2D t; uniform vec2 px;
  void main() { vec3 g = vec3(0.0); for (int y = 0; y < 6; y++) for (int x = 0; x < 6; x++) { vec3 c = texture2D(t, u + (vec2(float(x), float(y)) - 2.5) * px).rgb; float l = max(c.r, max(c.g, c.b)); g += c * max(l - 0.8, 0.0) / max(l, 0.001); } gl_FragColor = vec4(g / 36.0, 1.0); }` });
const blur = new T.ShaderMaterial({ vertexShader, depthTest: false, uniforms: { t: { value: bright.texture }, d: { value: new T.Vector2() }, s: { value: 5 } }, fragmentShader: `varying vec2 u; uniform sampler2D t; uniform vec2 d; uniform float s;
  void main() { vec3 g = vec3(0.0); float n = 0.0; for (int i = -48; i <= 48; i++) { float k = float(i) / 48.0 * 3.0; float w = exp(-0.5 * k * k); g += texture2D(t, u + d * k * s).rgb * w; n += w; } gl_FragColor = vec4(g / n, 1.0); }` });
function soften(into: T.WebGLRenderTarget, size: number) {
  quad.material = blur;
  blur.uniforms.s.value = size;
  blur.uniforms.t.value = bright.texture;
  blur.uniforms.d.value.set(1 / bw, 0);
  renderer.setRenderTarget(swap);
  renderer.render(quad, flat);
  blur.uniforms.t.value = swap.texture;
  blur.uniforms.d.value.set(0, 1 / bh);
  renderer.setRenderTarget(into);
  renderer.render(quad, flat);
}
const show = new T.ShaderMaterial({
  vertexShader, depthTest: false, uniforms: { t: { value: sum.texture }, near: { value: near.texture }, wide: { value: wide.texture }, fade: { value: 1 }, seed: { value: 0 } },
  fragmentShader: `varying vec2 u; uniform sampler2D t, near, wide; uniform float fade, seed;
  float r(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233)) + seed) * 43758.5453); }
  vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
  void main() {
    vec3 c = texture2D(t, u).rgb + texture2D(near, u).rgb * 0.22 + texture2D(wide, u).rgb * vec3(0.5, 0.42, 0.3);
    vec2 d = u - 0.5; c *= 1.0 - dot(d, d) * 0.7;
    c = pow(aces(c * 0.95), vec3(1.0 / 2.2));
    c += (r(gl_FragCoord.xy) - 0.5) * 0.02;
    gl_FragColor = vec4(c * fade, 1.0);
  }`,
});

export const scene = new T.Scene();
scene.background = new T.Color(0x000000);
scene.fog = new T.Fog(0x000000, 240, 520);
export const camera = new T.PerspectiveCamera(30, W / H, 1, 2000);
camera.up.set(0, 0, 1);
const key = new T.SpotLight(0xfff3e4, 1, 0, 0.5, 0.6, 0);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
key.shadow.radius = 2;
key.shadow.bias = -0.0004;
key.shadow.normalBias = 0.25;
const rim = new T.DirectionalLight(0x9db8ff, 1);
const fill = new T.HemisphereLight(0x8fa0c0, 0x101014, 0.05);
const ember = new T.PointLight(0xff8238, 0, 0, 1.6);
ember.castShadow = true;
ember.shadow.mapSize.set(1024, 1024);
ember.shadow.bias = -0.002;
ember.shadow.normalBias = 0.3;
ember.shadow.camera.near = 0.5;
ember.shadow.camera.far = 400;
scene.add(key, key.target, rim, fill, ember);
const floor = new T.Mesh(new T.CircleGeometry(700, 96), new T.MeshLambertMaterial({ color: 0x15151a }));
floor.receiveShadow = true;
scene.add(floor);
const orb = new T.Mesh(new T.SphereGeometry(1, 64, 48), new T.ShaderMaterial({
  uniforms: { power: { value: 1 } }, vertexShader: 'varying vec3 n, v; varying vec3 q; void main() { vec4 p = modelViewMatrix * vec4(position, 1.0); n = normalize(normalMatrix * normal); v = normalize(-p.xyz); q = position; gl_Position = projectionMatrix * p; }',
  fragmentShader: 'varying vec3 n, v, q; uniform float power; void main() { float f = pow(max(dot(normalize(n), normalize(v)), 0.0), 0.9); vec3 c = mix(vec3(0.9, 0.05, 0.004), vec3(3.4, 0.95, 0.12), f * f); gl_FragColor = vec4(c * power, 1.0); }',
}));
scene.add(orb);

export const stone = (color = 0xd9d5cd, flatShading = false) => new T.MeshPhysicalMaterial({ color, roughness: 0.62, sheen: 0.25, sheenRoughness: 0.6, flatShading });
export function solid(mesh: MeshData, material: T.Material = stone(), into?: T.Mesh, fix?: (positions: Float32Array, normals: Float32Array) => void): T.Mesh {
  const look = lookOf(mesh);
  fix?.(look.positions, look.normals);
  const g = new T.BufferGeometry();
  g.setAttribute('position', new T.BufferAttribute(look.positions, 3));
  g.setAttribute('normal', new T.BufferAttribute(look.normals, 3));
  if (into) { into.geometry.dispose(); into.geometry = g; return into; }
  const m = new T.Mesh(g, material);
  m.castShadow = m.receiveShadow = true;
  return m;
}
/** A sample, standing in the middle of the floor and 100 high or wide. */
export async function model(name: string, smooth = 0, size = 100): Promise<MeshData> {
  let { mesh } = await readSample(name);
  if (smooth) mesh = (await engine.call('subdivide', { mesh, levels: smooth, smooth: true })).value;
  const p = mesh.positions.slice();
  const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
  for (let i = 0; i < p.length; i++) lo[i % 3] = Math.min(lo[i % 3], p[i]), hi[i % 3] = Math.max(hi[i % 3], p[i]);
  const s = size / Math.max(...hi.map((v, k) => v - lo[k]));
  for (let i = 0; i < p.length; i++) p[i] = (p[i] - (i % 3 === 2 ? lo[2] : (lo[i % 3] + hi[i % 3]) / 2)) * s;
  return { positions: p, indices: mesh.indices.slice() };
}

const halton = (i: number, b: number) => { let f = 1, r = 0; while (i > 0) (f /= b), (r += f * (i % b)), (i = Math.floor(i / b)); return r; };
export const mix = (a: number, b: number, t: number) => a + (b - a) * t;
export const ease = (a: number, b: number, t: number) => { const x = Math.min(1, Math.max(0, (t - a) / (b - a))); return x * x * x * (x * (6 * x - 15) + 10); };

export interface Pose { eye: number[]; look: number[]; fov: number; lens: number; focus?: number[]; key: number; keyAt: number[]; rim: number; fill: number; orb?: { at: number[]; r: number; power: number; light?: number }; soft?: number; rimAt?: number[]; fade?: number; tall?: number; lift?: number }
/** `pose` and `move` get the time within the open shutter. */
export async function expose(t: number, n: number, shutter: number, pose: (t: number) => Pose, move?: (t: number) => Promise<void> | void, moves = 4) {
  renderer.setRenderTarget(sum);
  renderer.setClearColor(0, 1);
  renderer.clear();
  let p!: Pose;
  for (let i = 0; i < n; i++) {
    const step = Math.floor((i * moves) / n);
    if (move && i === Math.ceil((step * n) / moves)) await move(t + (step / moves) * shutter);
    const at = t + ((i + 0.5) / n) * shutter;
    p = pose(at);
    const eye = new T.Vector3(...p.eye), look = new T.Vector3(...p.look), focus = new T.Vector3(...(p.focus ?? p.look));
    const dir = look.clone().sub(eye).normalize();
    const right = dir.clone().cross(camera.up).normalize(), up = right.clone().cross(dir);
    const far = focus.clone().sub(eye).dot(dir);
    const a = halton(i + 1, 2) * Math.PI * 2, r = Math.sqrt(halton(i + 1, 3)) * p.lens;
    const [ox, oy] = [Math.cos(a) * r, Math.sin(a) * r];
    camera.fov = W < H ? p.fov * (p.tall ?? 1.36) : p.fov;
    camera.position.copy(eye).addScaledVector(right, ox).addScaledVector(up, oy);
    camera.up.set(0, 0, 1);
    camera.lookAt(camera.position.clone().add(dir));
    camera.updateProjectionMatrix();
    // The plane in focus stays where it is while the lens moves.
    const half = Math.tan((camera.fov * Math.PI) / 360) * far;
    camera.projectionMatrix.elements[8] += -ox / (half * camera.aspect) + (halton(i + 1, 5) - 0.5) * 2 / W;
    camera.projectionMatrix.elements[9] += -oy / half + (halton(i + 1, 7) - 0.5) * 2 / H;
    if (W < H) camera.projectionMatrix.elements[9] -= p.lift ?? 0.2;
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    const b = halton(i + 1, 3) * Math.PI * 2, q = Math.sqrt(halton(i + 1, 2)) * (p.soft ?? 26);
    key.position.set(p.keyAt[0] + Math.cos(b) * q, p.keyAt[1] + Math.sin(b) * q * 0.5, p.keyAt[2] + Math.sin(b) * q);
    key.target.position.copy(look);
    key.intensity = p.key;
    rim.intensity = p.rim;
    rim.position.set(...((p.rimAt ?? [-eye.x * 0.7 - 60, -eye.y, 60]) as [number, number, number]));
    fill.intensity = p.fill;
    orb.visible = !!p.orb && p.orb.r > 0;
    ember.intensity = 0;
    if (p.orb) {
      orb.position.set(...(p.orb.at as [number, number, number]));
      orb.scale.setScalar(p.orb.r);
      (orb.material as T.ShaderMaterial).uniforms.power.value = p.orb.power;
      ember.position.set(p.orb.at[0] + (halton(i + 1, 5) - 0.5) * p.orb.r, p.orb.at[1] + (halton(i + 1, 7) - 0.5) * p.orb.r, p.orb.at[2] + (halton(i + 1, 3) - 0.5) * p.orb.r);
      ember.intensity = (p.orb.light ?? 520) * p.orb.power;
    }
    renderer.setRenderTarget(target);
    renderer.clear();
    renderer.render(scene, camera);
    renderer.setRenderTarget(sum);
    renderer.autoClear = false;
    quad.material = add;
    add.uniforms.w.value = 1 / n;
    renderer.render(quad, flat);
    renderer.autoClear = true;
  }
  quad.material = pick;
  renderer.setRenderTarget(bright);
  renderer.render(quad, flat);
  soften(near, H / 6 / 45);
  soften(wide, H / 6 / 12);
  renderer.setRenderTarget(null);
  quad.material = show;
  show.uniforms.fade.value = p.fade ?? 1;
  show.uniforms.seed.value = (t * 91.7) % 10;
  renderer.render(quad, flat);
}
import { shots } from './shots';
Object.assign(window, { shots });
Object.assign(window, { film: { T, scene, camera, solid, stone, model, expose, engine, mix, ease, floor, orb } });

mountLogos();

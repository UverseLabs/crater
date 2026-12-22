// A short film with Crater's own cuts, rendered frame by frame: every picture is
// the mean of many with a moved lens, light and time, for depth of field, soft
// shadows and motion blur.
import '../../src/styles/tokens.css';
import { mountLogos } from '../../src/lib/common';
import * as T from 'three';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js';
import { engine } from '../../src/tools/engine';
import { lookOf } from '../../src/tools/look';
import type { MeshData } from '../../src/tools/types';

// The value that the tone curve turns into #f0f0f0, the paper of the site without its last trace of colour.
const PAPER = (() => { let a = 0, b = 20; for (let i = 0; i < 60; i++) { const m = (a + b) / 2, x = m * 0.95; if ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14) < Math.pow(240 / 255, 2.2)) a = m; else b = m; } return a; })();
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
  vertexShader, depthTest: false, uniforms: { t: { value: sum.texture }, near: { value: near.texture }, wide: { value: wide.texture }, fade: { value: 1 }, seed: { value: 0 }, night: { value: 0 } },
  fragmentShader: `varying vec2 u; uniform sampler2D t, near, wide; uniform float fade, seed, night;
  float r(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233)) + seed) * 43758.5453); }
  vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
  void main() {
    vec3 c = texture2D(t, u).rgb + night * (texture2D(near, u).rgb * 0.5 + texture2D(wide, u).rgb * vec3(1.6, 1.1, 0.6));
    vec2 d = u - 0.5; c *= 1.0 - dot(d, d) * 0.7 * night;
    c = pow(aces(c * 0.95), vec3(1.0 / 2.2));
    c += (r(gl_FragCoord.xy) - 0.5) * 0.012;
    gl_FragColor = vec4(c * fade, 1.0);
  }`,
});

export const scene = new T.Scene();
scene.background = new T.Color(PAPER, PAPER, PAPER);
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
const shade = new T.ShadowMaterial({ opacity: 0.42 });
// Only near the model: no horizon.
shade.onBeforeCompile = (shader) => {
  shader.vertexShader = shader.vertexShader.replace('#include <common>', '#include <common>\nvarying vec2 vOn;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvOn = position.xy;');
  shader.fragmentShader = shader.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec2 vOn;').replace(/gl_FragColor = vec4\( color,[^;]*;/, (line) => `${line}\ngl_FragColor.a *= smoothstep(150.0, 25.0, length(vOn));`);
};
const floor = new T.Mesh(new T.CircleGeometry(700, 96), shade);
floor.receiveShadow = true;
scene.add(floor);
const orb = new T.Mesh(new T.SphereGeometry(1, 64, 48), new T.ShaderMaterial({
  uniforms: { power: { value: 1 } }, vertexShader: 'varying vec3 n, v; varying vec3 q; void main() { vec4 p = modelViewMatrix * vec4(position, 1.0); n = normalize(normalMatrix * normal); v = normalize(-p.xyz); q = position; gl_Position = projectionMatrix * p; }',
  fragmentShader: 'varying vec3 n, v, q; uniform float power; void main() { float f = pow(max(dot(normalize(n), normalize(v)), 0.0), 0.9); vec3 c = mix(vec3(0.9, 0.05, 0.004), vec3(3.4, 0.95, 0.12), f * f); gl_FragColor = vec4(c * power, 1.0); }',
}));
scene.add(orb);

renderer.localClippingEnabled = true;
// Softboxes for the reflections.
{
  const room = new T.Scene();
  const panel = (color: number, power: number, at: number[], w: number, h: number) => {
    const m = new T.Mesh(new T.PlaneGeometry(w, h), new T.MeshBasicMaterial({ color: new T.Color(color).multiplyScalar(power), side: T.DoubleSide }));
    m.position.set(at[0], at[1], at[2]);
    m.lookAt(0, 0, 0);
    room.add(m);
  };
  panel(0xffe8d0, 9, [-6, -4, 5], 3, 6);
  panel(0x9db8ff, 7, [7, 5, 2], 2, 8);
  panel(0x9db8ff, 5, [-5, 7, 1], 2, 7);
  panel(0xffffff, 2.5, [0, 0, 9], 5, 5);
  scene.environment = new T.PMREMGenerator(renderer).fromScene(room, 0.03).texture;
}
const NOISE = `
float h3(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float n3(vec3 x) { vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f); return mix(mix(mix(h3(i), h3(i + vec3(1,0,0)), f.x), mix(h3(i + vec3(0,1,0)), h3(i + vec3(1,1,0)), f.x), f.y), mix(mix(h3(i + vec3(0,0,1)), h3(i + vec3(1,0,1)), f.x), mix(h3(i + vec3(0,1,1)), h3(i + vec3(1,1,1)), f.x), f.y), f.z); }
float fb(vec3 p) { return n3(p) * 0.5 + n3(p * 2.1) * 0.25 + n3(p * 4.3) * 0.125 + n3(p * 9.1) * 0.0625; }`;
/** What a fresh cut looks like: the raw material, finely ground. */
export function raw(color: number, metalness = 0, roughness = 0.6) {
  const m = new T.MeshStandardMaterial({ color, metalness, roughness, side: T.DoubleSide });
  m.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vAt;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvAt = position;');
    shader.fragmentShader = shader.fragmentShader.replace('#include <common>', `#include <common>\nvarying vec3 vAt;${NOISE}`)
      .replace('#include <color_fragment>', '#include <color_fragment>\n{ float v = fb(vAt * 0.16); float q = fb(vAt * vec3(0.05, 0.05, 0.09) + v * 2.5); diffuseColor.rgb *= 0.78 + 0.4 * v - 0.3 * smoothstep(0.02, 0.0, abs(q - 0.46)); }')
      .replace('#include <normal_fragment_maps>', '#include <normal_fragment_maps>\n{ vec3 p = vAt * 2.6; float e = 0.15; float o = fb(p); vec3 g = vec3(fb(p + vec3(e, 0, 0)) - o, fb(p + vec3(0, e, 0)) - o, fb(p + vec3(0, 0, e)) - o) / e; normal = normalize(normal - (viewMatrix * vec4(g, 0.0)).xyz * 0.16); }');
  };
  return m;
}

const textures = new T.TextureLoader();
const read = async (url: string, color = false) => {
  const t = await textures.loadAsync(url);
  t.flipY = false;
  t.anisotropy = 16;
  t.wrapS = t.wrapT = T.RepeatWrapping;
  if (color) t.colorSpace = T.SRGBColorSpace;
  return t;
};
/** A model with its surface images. `skin` finds a point of it again after any cut. */
export interface Model { mesh: MeshData; skin: T.Material; paint(mesh: MeshData, normals: Float32Array): { uv: Float32Array; on: Uint8Array } }
export async function model(id: string, { size = 100, turn = 0, tint = 0xffffff, bump = 1, parts = undefined as number[] | undefined } = {}): Promise<Model> {
  const base = `/film-assets/${id}/`;
  const gltf = await (await fetch(`${base}${id}.gltf`)).json();
  const bin = await (await fetch(base + gltf.buffers[0].uri)).arrayBuffer();
  const get = (i: number) => {
    const a = gltf.accessors[i], v = gltf.bufferViews[a.bufferView], n = a.count * ({ SCALAR: 1, VEC2: 2, VEC3: 3 } as Record<string, number>)[a.type];
    const at = (v.byteOffset ?? 0) + (a.byteOffset ?? 0);
    return a.componentType === 5126 ? new Float32Array(bin, at, n) : a.componentType === 5125 ? new Uint32Array(bin, at, n) : new Uint16Array(bin, at, n);
  };
  const P: number[] = [], N: number[] = [], U: number[] = [], I: number[] = [];
  const [cs, sn] = [Math.cos(turn), Math.sin(turn)];
  const up = (v: ArrayLike<number>, i: number) => { const [x, y, z] = [v[i], -v[i + 2], v[i + 1]]; return [x * cs - y * sn, x * sn + y * cs, z]; };
  for (const [k, part] of gltf.meshes[0].primitives.entries()) {
    if (parts && !parts.includes(k)) continue;
    const [p, n, u, ix] = [get(part.attributes.POSITION), get(part.attributes.NORMAL), get(part.attributes.TEXCOORD_0), get(part.indices)];
    const from = P.length / 3;
    for (let i = 0; i < p.length; i += 3) P.push(...up(p, i)), N.push(...up(n, i));
    for (const v of u) U.push(v);
    for (const v of ix) I.push(v + from);
  }
  const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
  P.forEach((v, i) => { lo[i % 3] = Math.min(lo[i % 3], v); hi[i % 3] = Math.max(hi[i % 3], v); });
  const s = size / Math.max(...hi.map((v, k) => v - lo[k]));
  const p = Float32Array.from(P, (v, i) => (v - (i % 3 === 2 ? lo[2] : (lo[i % 3] + hi[i % 3]) / 2)) * s);
  const { value } = await engine.call('weld', { mesh: { positions: p, indices: Uint32Array.from(I) } });
  const images = gltf.images.map((i: { uri: string }) => i.uri) as string[];
  const file = (kind: string) => base + images.find((u) => u.includes(kind));
  const [map, normalMap, arm] = await Promise.all([read(file('_diff'), true), read(file('_nor_gl')), read(file('_arm'))]);
  const skin = new T.MeshStandardMaterial({ map, normalMap, roughnessMap: arm, metalnessMap: arm, aoMap: arm, metalness: 1, roughness: 1, color: tint });
  skin.normalScale.setScalar(bump);
  skin.shadowSide = T.DoubleSide;

  // Which triangles cross a cell of space.
  const CELL = 1.5, cells = new Map<number, number[]>();
  const key = (x: number, y: number, z: number) => (Math.floor(x / CELL) + 512) * 1048576 + (Math.floor(y / CELL) + 512) * 1024 + Math.floor(z / CELL) + 512;
  for (let t = 0; t < I.length; t += 3) {
    const r = [0, 1, 2].map((k) => { const v = [p[I[t] * 3 + k], p[I[t + 1] * 3 + k], p[I[t + 2] * 3 + k]]; return [Math.floor((Math.min(...v) - 0.02) / CELL), Math.floor((Math.max(...v) + 0.02) / CELL)]; });
    for (let x = r[0][0]; x <= r[0][1]; x++) for (let y = r[1][0]; y <= r[1][1]; y++) for (let z = r[2][0]; z <= r[2][1]; z++) {
      const k = (x + 512) * 1048576 + (y + 512) * 1024 + z + 512;
      const c = cells.get(k);
      if (c) c.push(t); else cells.set(k, [t]);
    }
  }
  const paint = ({ positions: q, indices: ix }: MeshData, normals: Float32Array) => {
    const uv = new Float32Array(ix.length * 2), on = new Uint8Array(ix.length / 3);
    for (let f = 0; f < ix.length; f += 3) {
      const c = [0, 1, 2].map((k) => (q[ix[f] * 3 + k] + q[ix[f + 1] * 3 + k] + q[ix[f + 2] * 3 + k]) / 3);
      let best = 0.03, hit = -1;
      for (const t of cells.get(key(c[0], c[1], c[2])) ?? []) {
        const w = bary(p, I, t, c[0], c[1], c[2]);
        const out = Math.max(0, -w[0], -w[1], -w[2]);
        const d = w[3] + out * 2;
        if (d < best) (best = d), (hit = t);
      }
      if (hit < 0) continue;
      on[f / 3] = 1;
      for (let k = 0; k < 3; k++) {
        const v = ix[f + k] * 3, w = bary(p, I, hit, q[v], q[v + 1], q[v + 2]);
        for (let e = 0; e < 2; e++) uv[(f + k) * 2 + e] = w[0] * U[I[hit] * 2 + e] + w[1] * U[I[hit + 1] * 2 + e] + w[2] * U[I[hit + 2] * 2 + e];
        for (let e = 0; e < 3; e++) normals[(f + k) * 3 + e] = w[0] * N[I[hit] * 3 + e] + w[1] * N[I[hit + 1] * 3 + e] + w[2] * N[I[hit + 2] * 3 + e];
      }
    }
    return { uv, on };
  };
  return { mesh: { positions: value.positions, indices: value.indices }, skin, paint };
}
/** Weights of a point in a triangle, and its distance to the triangle's plane. */
function bary(p: Float32Array, I: number[], t: number, x: number, y: number, z: number): [number, number, number, number] {
  const a = I[t] * 3, b = I[t + 1] * 3, c = I[t + 2] * 3;
  const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2], vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
  const wx = x - p[a], wy = y - p[a + 1], wz = z - p[a + 2];
  const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, l = nx * nx + ny * ny + nz * nz || 1e-20;
  const g = ((uy * wz - uz * wy) * nx + (uz * wx - ux * wz) * ny + (ux * wy - uy * wx) * nz) / l;
  const h = ((wy * vz - wz * vy) * nx + (wz * vx - wx * vz) * ny + (wx * vy - wy * vx) * nz) / l;
  return [1 - g - h, h, g, Math.abs(wx * nx + wy * ny + wz * nz) / Math.sqrt(l)];
}

/** A model on the stage: its old surface with the images, new faces raw. */
export class Body {
  group = new T.Group();
  private skin: T.Mesh;
  private cut: T.Mesh;
  constructor(private from: Model, inside: T.Material) {
    this.skin = new T.Mesh(new T.BufferGeometry(), from.skin);
    this.cut = new T.Mesh(new T.BufferGeometry(), inside);
    for (const m of [this.skin, this.cut]) (m.castShadow = m.receiveShadow = true), (m.frustumCulled = false), this.group.add(m);
    scene.add(this.group);
  }
  set(mesh: MeshData, fix?: (positions: Float32Array, normals: Float32Array) => void) {
    const { positions, normals } = lookOf(mesh);
    fix?.(positions, normals);
    const { uv, on } = this.from.paint(mesh, normals);
    for (const [target, want] of [[this.skin, 1], [this.cut, 0]] as const) {
      const count = on.reduce((n, v) => n + (v === want ? 1 : 0), 0);
      const P = new Float32Array(count * 9), N = new Float32Array(count * 9), U = new Float32Array(count * 6);
      for (let f = 0, o = 0; f < on.length; f++) if (on[f] === want) (P.set(positions.subarray(f * 9, f * 9 + 9), o * 9), N.set(normals.subarray(f * 9, f * 9 + 9), o * 9), U.set(uv.subarray(f * 6, f * 6 + 6), o * 6), o++);
      const g = new T.BufferGeometry();
      g.setAttribute('position', new T.BufferAttribute(P, 3)).setAttribute('normal', new T.BufferAttribute(N, 3)).setAttribute('uv', new T.BufferAttribute(U, 2));
      target.geometry.dispose();
      target.geometry = g;
      target.visible = count > 0;
    }
    return this;
  }
  end() { scene.remove(this.group); }
}
/** Glowing edges. */
export function wires(positions: Float32Array, indices: ArrayLike<number>, angle: number, width: number, color: number[]) {
  const g = new T.BufferGeometry();
  g.setAttribute('position', new T.BufferAttribute(positions, 3));
  g.setIndex([...(indices as number[])]);
  const edges = new T.EdgesGeometry(g, angle);
  return strokes(edges.attributes.position.array as Float32Array, width, color);
}
export function strokes(points: Float32Array, width: number, color: number[]) {
  const line = new LineSegments2(new LineSegmentsGeometry().setPositions(points), new LineMaterial({ linewidth: width, color: 0xffffff }));
  line.material.color.setRGB(color[0], color[1], color[2]);
  line.frustumCulled = false;
  return line;
}

const halton = (i: number, b: number) => { let f = 1, r = 0; while (i > 0) (f /= b), (r += f * (i % b)), (i = Math.floor(i / b)); return r; };
export const mix = (a: number, b: number, t: number) => a + (b - a) * t;
export const ease = (a: number, b: number, t: number) => { const x = Math.min(1, Math.max(0, (t - a) / (b - a))); return x * x * x * (x * (6 * x - 15) + 10); };

export interface Pose { eye: number[]; look: number[]; fov: number; lens: number; focus?: number[]; key: number; keyAt: number[]; rim: number; fill: number; orb?: { at: number[]; r: number; power: number; light?: number }; soft?: number; rimAt?: number[]; fade?: number; tall?: number; lift?: number; env?: number; night?: number }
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
    const night = p.night ?? 0;
    scene.environmentIntensity = mix(Math.max(0.55, (p.env ?? 0.12) * 1.5), p.env ?? 0.12, night);
    key.intensity = mix(p.key * 0.8 + 1.4, p.key, night);
    fill.intensity = mix(0.9, p.fill, night);
    rim.intensity = mix(p.rim * 0.5, p.rim, night);
    shade.opacity = mix(0.42, 0.9, night);
    (scene.background as T.Color).setRGB(PAPER, PAPER, PAPER).multiplyScalar((1 - night) ** 2.6);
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
  show.uniforms.night.value = Math.max(0, ((p.night ?? 0) - 0.6) / 0.4);
  show.uniforms.fade.value = p.fade ?? 1;
  show.uniforms.seed.value = (t * 91.7) % 10;
  renderer.render(quad, flat);
}
import { shots } from './shots';
import { race } from './race';
Object.assign(window, { race });
Object.assign(window, { shots });
Object.assign(window, { film: { T, scene, camera, model, raw, Body, wires, strokes, expose, engine, mix, ease, floor, orb } });

mountLogos();

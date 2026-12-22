// The scene grid of the Uverse engine, drawn by one shader without geometry:
// three levels of lines and small plus marks that blend into one another as the
// zoom changes, the axes, and a mark at the origin. The widths are the engine's
// defaults; the levels step by ten, so that every line is a round length.
import { BufferAttribute, BufferGeometry, Color, GLSL3, Matrix4, Mesh, type OrthographicCamera, type PerspectiveCamera, RawShaderMaterial, Vector2, Vector3 } from 'three';

const vertexShader = /* glsl */ `
precision highp float;
in vec3 position;
uniform mat4 uFromClip; // clip space to the world, seen from the camera
out vec3 vNear;
out vec3 vRay;
uniform bool uOrtho;
void main() {
  gl_Position = vec4(position.xy, 0.0, 1.0);
  vec4 a = uFromClip * vec4(position.xy, -1.0, 1.0);
  vec4 b = uFromClip * vec4(position.xy, 1.0, 1.0);
  // Both are linear across the screen, so nothing is lost between the corners.
  vNear = uOrtho ? a.xyz / a.w : vec3(0.0);
  vRay = uOrtho ? b.xyz / b.w - a.xyz / a.w : a.xyz / a.w;
}`;

const fragmentShader = /* glsl */ `
precision highp float;
in vec3 vNear;
in vec3 vRay;
uniform mat4 uToClip;
uniform vec3 uCamera;
uniform float uRatio;
uniform vec2 uOrigin;
uniform bool uOriginSeen;
uniform vec4 uMacro;
uniform vec4 uStandard;
uniform vec4 uMicro;
uniform vec4 uMarker;
uniform vec4 uAxisX;
uniform vec4 uAxisY;
uniform vec4 uMiddle;
out vec4 color;

const float TARGET = 100.0; // the widest standard square, in pixels
const float TINY = 1e-30;

float lines(vec2 uv, vec2 d, float spacing, float thick) {
  float scale = mix(0.22, 0.82, smoothstep(0.5, 32.0 * uRatio, spacing / max(d.x, d.y)));
  vec2 cell = abs(fract(uv / spacing - 0.5) - 0.5) * spacing;
  float away = min(cell.x / d.x, cell.y / d.y);
  float w = max(thick * scale * uRatio, 0.01) * 0.5;
  return 1.0 - smoothstep(w - 0.5, w + 0.5, away);
}
/** Lines of one spacing: the further apart on the screen, the stronger, so a level grows into the next one. */
vec4 level(vec2 uv, vec2 d, float spacing) {
  float px = spacing / (max(d.x, d.y) * uRatio);
  float w = clamp(log(px / 6.0) / log(60.0 / 6.0), 0.0, 1.0);
  vec4 c = w < 0.5 ? mix(uMicro, uStandard, w * 2.0) : mix(uStandard, uMacro, w * 2.0 - 1.0);
  return vec4(c.rgb, c.a * smoothstep(4.0, 9.0, px) * lines(uv, d, spacing, mix(0.4, 0.8, w)));
}
float box(vec2 p, vec2 half_, vec2 d) {
  vec2 c = 1.0 - smoothstep(vec2(-0.5), vec2(0.5), (abs(p) - half_) / d);
  return c.x * c.y;
}
/** Plus marks of 11 by 1 pixels on the crossings, flat on the floor. */
float marks(vec2 uv, vec2 d, float spacing) {
  float pixel = max(d.x, d.y) * uRatio;
  vec2 p = (fract(uv / spacing + 0.5) - 0.5) * spacing;
  vec2 s = vec2(5.5, 0.5) * pixel;
  return max(box(p, s.xy, d), box(p, s.yx, d)) * smoothstep(55.0, 95.0, spacing / pixel);
}
void over(inout vec4 sum, vec4 c, float cover) {
  float a = clamp(c.a * cover, 0.0, 1.0);
  sum = vec4(c.rgb * a + sum.rgb * (1.0 - a), a + sum.a * (1.0 - a));
}

void main() {
  float t = (-uCamera.z - vNear.z) / (abs(vRay.z) < TINY ? TINY : vRay.z);
  vec3 at = vNear + vRay * t; // from the camera
  vec2 uv = at.xy + uCamera.xy;
  vec2 dx = dFdx(uv);
  vec2 dy = dFdy(uv);
  vec2 d = max(abs(dx) + abs(dy), vec2(TINY));
  vec4 clip = uToClip * vec4(at, 1.0);
  if (t < 0.0 || clip.w <= 0.0) discard;

  // How many units a pixel is here picks the step, so far lines are wider apart.
  float value = clamp(log(TARGET * max(d.x, d.y) * uRatio) / log(10.0), -12.0, 30.0);
  float s = pow(10.0, floor(value));
  float seen = smoothstep(0.004, 0.035, abs(normalize(vRay).z));

  vec4 sum = vec4(0.0);
  for (float step_ = 0.1; step_ < 200.0; step_ *= 10.0) over(sum, level(uv, d, step_ * s), seen);
  over(sum, uMarker, max(marks(uv, d, s), marks(uv, d, 10.0 * s)) * seen);
  vec2 axis = abs(uv) / max(vec2(length(vec2(dx.x, dy.x)), length(vec2(dx.y, dy.y))), vec2(TINY));
  over(sum, uAxisX, 1.0 - smoothstep(0.05, 0.05 + uRatio, axis.y));
  over(sum, uAxisY, 1.0 - smoothstep(0.05, 0.05 + uRatio, axis.x));
  if (uOriginSeen) {
    vec2 p = abs(gl_FragCoord.xy - uOrigin) / uRatio;
    vec2 long_ = 1.0 - smoothstep(vec2(4.5), vec2(5.5), p);
    vec2 thin = 1.0 - smoothstep(vec2(1.0), vec2(2.0), p);
    over(sum, uMiddle, max(long_.x * thin.y, long_.y * thin.x));
  }
  if (sum.a < 0.0005) discard;
  color = vec4(sum.rgb / sum.a, sum.a);
  gl_FragDepth = clamp(clip.z / clip.w * 0.5 + 0.5 - 0.00001, 0.0, 1.0);
}`;

type Tone = [value: number | string, opacity: number];
/** The engine's levels stand this far off its dark scene; Crater keeps the distance, in grey, from its own floor. */
const TONES: Record<'light' | 'dark', Record<'Macro' | 'Standard' | 'Micro' | 'Marker' | 'Middle', Tone>> = {
  dark: { Macro: [0.4, 0.9], Standard: [0.29, 0.5], Micro: [0.21, 0.25], Marker: [0.64, 0.55], Middle: [0.94, 1] },
  light: { Macro: [0.64, 0.9], Standard: [0.76, 0.5], Micro: [0.83, 0.25], Marker: [0.4, 0.55], Middle: [0.11, 1] },
};

export class Grid {
  readonly mesh: Mesh<BufferGeometry, RawShaderMaterial>;
  /** Where the axes cross; its z is the floor. */
  readonly origin = new Vector3();
  /** The width of one standard square where the view looks, in units. */
  size = 1;
  private colors = Object.fromEntries(['Macro', 'Standard', 'Micro', 'Marker', 'AxisX', 'AxisY', 'Middle'].map((k) => [`u${k}`, { value: [0, 0, 0, 0] }]));
  private u = {
    uFromClip: { value: new Matrix4() },
    uToClip: { value: new Matrix4() },
    uCamera: { value: new Vector3() },
    uRatio: { value: 1 },
    uOrtho: { value: false },
    uOrigin: { value: new Vector2() },
    uOriginSeen: { value: false },
    ...this.colors,
  };

  constructor() {
    const material = new RawShaderMaterial({ vertexShader, fragmentShader, uniforms: this.u, glslVersion: GLSL3, transparent: true, depthWrite: false });
    this.mesh = new Mesh(new BufferGeometry().setAttribute('position', new BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3)), material);
    this.mesh.frustumCulled = false;
    this.mesh.raycast = () => {};
    this.mesh.renderOrder = -2;
  }

  paint(dark: boolean, axes: [string, string]) {
    for (const [name, [value, opacity]] of Object.entries(TONES[dark ? 'dark' : 'light'])) this.colors[`u${name}`].value = [+value, +value, +value, opacity];
    axes.forEach((axis, k) => {
      const { r, g, b } = new Color(axis).convertLinearToSRGB();
      this.colors[k ? 'uAxisY' : 'uAxisX'].value = [r, g, b, 0.9];
    });
  }

  /** `perPixel`: units per CSS pixel where the view looks. */
  update(camera: PerspectiveCamera | OrthographicCamera, width: number, height: number, ratio: number, perPixel: number) {
    const u = this.u;
    u.uCamera.value.setFromMatrixPosition(camera.matrixWorld).sub(this.origin);
    // Without the camera's place the numbers stay small, however far out it is.
    const turn = new Matrix4().extractRotation(camera.matrixWorld);
    u.uFromClip.value.multiplyMatrices(turn, camera.projectionMatrixInverse);
    u.uToClip.value.multiplyMatrices(camera.projectionMatrix, turn.clone().transpose());
    u.uRatio.value = ratio;
    u.uOrtho.value = !('isPerspectiveCamera' in camera);
    const middle = this.origin.clone().applyMatrix4(camera.matrixWorldInverse);
    u.uOriginSeen.value = u.uOrtho.value || middle.z < 0;
    middle.applyMatrix4(camera.projectionMatrix);
    u.uOrigin.value.set(((middle.x + 1) / 2) * width * ratio, ((middle.y + 1) / 2) * height * ratio);
    this.size = 10 ** Math.floor(Math.log10(100 * perPixel));
  }
}

// The site's light pipeline after the scene draw: screen-space ambient
// occlusion, then one final pass for tone mapping, sRGB output, a vignette
// (night) and film grain. One pipeline serves many views in turn (the home
// mosaic draws every tile through the same one): its targets grow to the
// largest view and each view uses the lower-left corner.
//
//   beauty   scene → half-float target (MSAA on high), with a depth texture
//   ao       half resolution, scalable ambient obscurance from depth alone
//            (normals reconstructed from depth), 12 or 8 spiral taps
//   blur     one depth-aware 4×4 pass
//   final    beauty × occlusion, tone map, sRGB, grain → the view's viewport
//
// Day plates have a transparent background over the page's plaster tile:
// the final pass keeps premultiplied alpha, and occlusion on the invisible
// ground plane becomes alpha (a contact shadow that darkens the tile).
import {
  DepthTexture,
  HalfFloatType,
  LinearFilter,
  Matrix4,
  NearestFilter,
  NoBlending,
  type PerspectiveCamera,
  RGBAFormat,
  type Scene,
  ShaderMaterial,
  UnsignedByteType,
  FloatType,
  Vector2,
  Vector4,
  type ToneMapping,
  WebGLRenderTarget,
  type WebGLRenderer,
} from 'three';
import { FullScreenQuad } from 'three/examples/jsm/postprocessing/Pass.js';
import { gpuTimer, quality } from './quality';

/**
 * Resolve-safe HDR. A multisampled beauty pass averages its samples before
 * tone mapping, so a silhouette between a sunlit surface (several times
 * white) and black space resolves to a pixel that is still far over white:
 * the edge stays aliased. Scenes that opt in (`PostLook.compress`) write
 * c / (1 + max(c)) from their materials (`COMPRESS_GLSL`, driven by this
 * shared uniform) and the final pass expands c / (1 - max(c)) before tone
 * mapping, so the average is taken on bounded values.
 */
export const compressUniform = { value: 0 };
export const COMPRESS_GLSL = /* glsl */ `gl_FragColor.rgb /= 1.0 + uCompress * max(max(gl_FragColor.r, gl_FragColor.g), gl_FragColor.b);`;

export interface PostLook {
  /** Tone mapping for the final pass. */
  toneMapping: ToneMapping;
  exposure: number;
  /** Occlusion radius in world units and strength (0..1). */
  aoRadius: number;
  aoStrength: number;
  /** How much occlusion on the transparent ground darkens the tile (day). */
  groundAo: number;
  /** Radial darkening toward the corners (0: none). */
  vignette: number;
  /** Multiplier on the tier's grain. */
  grain: number;
  /** An opaque view (night): no alpha to keep, additive glows add freely. */
  opaque?: boolean;
  /** Resolve-safe HDR (see `compressUniform`); for opaque views only. */
  compress?: boolean;
}

const VERTEX = /* glsl */ `
  varying vec2 vUv;
  void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }
`;

const AO_FRAGMENT = /* glsl */ `
  uniform sampler2D tDepth;
  uniform vec2 uvScale;      // view size / target size
  uniform vec2 depthTexel;   // 1 / target size (full resolution)
  uniform mat4 projInv;
  uniform float projScale;   // pixels per world unit at distance 1 (view height)
  uniform float radius;
  uniform float bias;
  uniform float intensity;
  varying vec2 vUv;

  // Positions are rebuilt at depth-texel centres: a depth read at one point
  // and placed at another tilts planes, which then occlude themselves.
  vec2 snap(vec2 uv) { return (floor(clamp(uv, vec2(0.0), uvScale - depthTexel * 0.5) / depthTexel) + 0.5) * depthTexel; }
  float depthAt(vec2 uv) { return texture2D(tDepth, uv).x; }
  vec3 viewAt(vec2 uv, float depth) {
    vec4 clip = vec4((uv / uvScale) * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
    vec4 v = projInv * clip;
    return v.xyz / v.w;
  }

  void main() {
    vec2 uv = snap(vUv * uvScale);
    float d = depthAt(uv);
    if (d >= 0.99999) { gl_FragColor = vec4(1.0); return; }
    vec3 p = viewAt(uv, d);
    vec2 tx = vec2(depthTexel.x, 0.0);
    vec2 ty = vec2(0.0, depthTexel.y);
    vec3 pr = viewAt(uv + tx, depthAt(uv + tx));
    vec3 pl = viewAt(uv - tx, depthAt(uv - tx));
    vec3 pu = viewAt(uv + ty, depthAt(uv + ty));
    vec3 pd = viewAt(uv - ty, depthAt(uv - ty));
    vec3 dx = abs(pr.z - p.z) < abs(p.z - pl.z) ? pr - p : p - pl;
    vec3 dy = abs(pu.z - p.z) < abs(p.z - pd.z) ? pu - p : p - pd;
    vec3 n = normalize(cross(dx, dy));

    // Screen-space radius in target uv.
    float ssr = radius * projScale / max(-p.z, 1e-3);
    vec2 r2uv = vec2(ssr) * depthTexel;
    float spin = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float sum = 0.0;
    float rr = radius * radius;
    for (int i = 0; i < AO_TAPS; i++) {
      float t = (float(i) + 0.5) / float(AO_TAPS);
      float a = t * 6.2831853 * 7.0 + spin;
      vec2 suv = snap(uv + vec2(cos(a), sin(a)) * t * r2uv);
      vec3 q = viewAt(suv, depthAt(suv));
      vec3 v = q - p;
      float vv = dot(v, v);
      // Cosine to the sample, less an angle bias: depth noise on flat or
      // grazing surfaces stays under it, so planes do not occlude themselves.
      float cosine = dot(v, n) * inversesqrt(vv + 1e-8);
      float f = max(rr - vv, 0.0) / rr;
      sum += f * max(cosine - bias, 0.0);
    }
    float ao = max(0.0, 1.0 - intensity * 2.2 * sum / float(AO_TAPS));
    gl_FragColor = vec4(ao, ao, ao, 1.0);
  }
`;

const BLUR_FRAGMENT = /* glsl */ `
  uniform sampler2D tAo;
  uniform sampler2D tDepth;
  uniform vec2 aoScale;      // ao view size / ao target size
  uniform vec2 aoTexel;
  uniform vec2 depthScale;
  varying vec2 vUv;
  void main() {
    float center = texture2D(tDepth, vUv * depthScale).x;
    float sum = 0.0;
    float weight = 0.0;
    for (int x = -2; x < 2; x++) {
      for (int y = -2; y < 2; y++) {
        vec2 o = (vec2(float(x), float(y)) + 0.5) * aoTexel;
        vec2 uv = clamp(vUv * aoScale + o, vec2(0.0), aoScale - aoTexel * 0.5);
        float d = texture2D(tDepth, (uv / aoScale) * depthScale).x;
        float w = 1.0 / (1e-4 + abs(d - center) * 4000.0);
        sum += texture2D(tAo, uv).r * w;
        weight += w;
      }
    }
    float ao = sum / weight;
    gl_FragColor = vec4(ao, ao, ao, 1.0);
  }
`;

const FINAL_FRAGMENT = /* glsl */ `
  uniform sampler2D tScene;
  uniform sampler2D tAo;
  uniform vec2 uvScale;
  uniform vec2 aoScale;
  uniform float useAo;
  uniform float opaque;
  uniform float expand;
  uniform float aoStrength;
  uniform float groundAo;
  uniform float exposure;
  uniform float vignette;
  uniform float grain;
  uniform float time;
  varying vec2 vUv;

  float hash(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }

  void main() {
    vec4 c = texture2D(tScene, vUv * uvScale);
    if (expand > 0.5) c.rgb /= max(1.0 - max(max(c.r, c.g), c.b), 1e-3);
    float ao = useAo > 0.5 ? texture2D(tAo, vUv * aoScale).r : 1.0;
    ao = mix(1.0, ao, aoStrength);
    // Occlusion on the ground (transparent, shadow-only) darkens the tile.
    float alpha = c.a + (1.0 - c.a) * (1.0 - ao) * groundAo;
    vec3 col = c.a > 1e-4 ? c.rgb / c.a : vec3(0.0);
    if (opaque > 0.5) {
      col = c.rgb;
      alpha = 1.0;
    }
    col *= ao * exposure;
    gl_FragColor = vec4(col, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
    vec2 q = vUv - 0.5;
    gl_FragColor.rgb *= 1.0 - vignette * smoothstep(0.25, 0.95, dot(q, q) * 2.0);
    // Grain in display space, centred, a touch stronger in the mid-tones.
    float l = dot(gl_FragColor.rgb, vec3(0.333));
    float g = hash(gl_FragCoord.xy + fract(time) * 97.0) + hash(gl_FragCoord.yx * 1.31 + fract(time * 1.7) * 61.0) - 1.0;
    gl_FragColor.rgb += g * grain * (0.35 + 2.6 * l * (1.0 - l));
    gl_FragColor = vec4(max(gl_FragColor.rgb, 0.0) * alpha, alpha);
  }
`;

function target(width: number, height: number, options: ConstructorParameters<typeof WebGLRenderTarget>[2]) {
  const rt = new WebGLRenderTarget(width, height, { depthBuffer: false, ...options });
  return rt;
}

export class PostPipeline {
  private beauty?: WebGLRenderTarget;
  private ao?: WebGLRenderTarget;
  private blur?: WebGLRenderTarget;
  private samples = -1;
  private width = 0;
  private height = 0;
  private quad = new FullScreenQuad();
  private aoMaterial: ShaderMaterial;
  private blurMaterial: ShaderMaterial;
  private finalMaterial: ShaderMaterial;
  private saved = { viewport: new Vector4(), scissor: new Vector4(), scissorTest: false };
  private time = 0;

  constructor() {
    const taps = quality.compiled.samples > 0 ? 12 : 8;
    this.aoMaterial = new ShaderMaterial({
      defines: { AO_TAPS: taps },
      uniforms: {
        tDepth: { value: null },
        uvScale: { value: new Vector2(1, 1) },
        depthTexel: { value: new Vector2() },
        projInv: { value: new Matrix4() },
        projScale: { value: 1 },
        radius: { value: 0.2 },
        bias: { value: 0.002 },
        intensity: { value: 1 },
      },
      vertexShader: VERTEX,
      fragmentShader: AO_FRAGMENT,
      depthTest: false,
      depthWrite: false,
      blending: NoBlending,
      toneMapped: false,
    });
    this.blurMaterial = new ShaderMaterial({
      uniforms: {
        tAo: { value: null },
        tDepth: { value: null },
        aoScale: { value: new Vector2(1, 1) },
        aoTexel: { value: new Vector2() },
        depthScale: { value: new Vector2(1, 1) },
      },
      vertexShader: VERTEX,
      fragmentShader: BLUR_FRAGMENT,
      depthTest: false,
      depthWrite: false,
      blending: NoBlending,
      toneMapped: false,
    });
    this.finalMaterial = new ShaderMaterial({
      uniforms: {
        tScene: { value: null },
        tAo: { value: null },
        uvScale: { value: new Vector2(1, 1) },
        aoScale: { value: new Vector2(1, 1) },
        useAo: { value: 1 },
        opaque: { value: 0 },
        expand: { value: 0 },
        aoStrength: { value: 1 },
        groundAo: { value: 0 },
        exposure: { value: 1 },
        vignette: { value: 0 },
        grain: { value: 0 },
        time: { value: 0 },
      },
      vertexShader: VERTEX,
      fragmentShader: FINAL_FRAGMENT,
      depthTest: false,
      depthWrite: false,
      blending: NoBlending,
    });
  }

  /** Grows the targets to hold a `width` × `height` view (device pixels). */
  private ensure(width: number, height: number) {
    const samples = quality.settings.samples;
    if (this.beauty && width <= this.width && height <= this.height && samples === this.samples) return;
    // Grow in steps so a scroll through tiles of mixed sizes settles quickly.
    const w = Math.max(width, this.width, 64);
    const h = Math.max(height, this.height, 64);
    this.width = Math.ceil(w / 64) * 64;
    this.height = Math.ceil(h / 64) * 64;
    this.samples = samples;
    this.dispose();
    const depthTexture = new DepthTexture(this.width, this.height, FloatType);
    depthTexture.minFilter = NearestFilter;
    depthTexture.magFilter = NearestFilter;
    this.beauty = target(this.width, this.height, {
      type: HalfFloatType,
      format: RGBAFormat,
      samples,
      depthBuffer: true,
      depthTexture,
      minFilter: LinearFilter,
      magFilter: LinearFilter,
    });
    const hw = Math.ceil(this.width / 2);
    const hh = Math.ceil(this.height / 2);
    const small = { type: UnsignedByteType, minFilter: LinearFilter, magFilter: LinearFilter } as const;
    this.ao = target(hw, hh, small);
    this.blur = target(hw, hh, small);
  }

  /**
   * Draws `scene` from `camera` into the renderer's current viewport (and
   * scissor) through the pipeline. `width` × `height` is that viewport in
   * device pixels; `dt` advances the grain (0 keeps it still).
   */
  render(renderer: WebGLRenderer, scene: Scene, camera: PerspectiveCamera, width: number, height: number, look: PostLook, dt = 0) {
    // The GPU time of the draw is what the quality governor watches.
    const timer = gpuTimer(renderer);
    timer?.begin();
    this.draw(renderer, scene, camera, width, height, look, dt);
    timer?.end();
  }

  private draw(renderer: WebGLRenderer, scene: Scene, camera: PerspectiveCamera, width: number, height: number, look: PostLook, dt: number) {
    const tier = quality.settings;
    width = Math.max(1, Math.round(width));
    height = Math.max(1, Math.round(height));
    if (!tier.post) {
      compressUniform.value = 0;
      renderer.toneMapping = look.toneMapping;
      renderer.toneMappingExposure = look.exposure;
      renderer.render(scene, camera);
      return;
    }
    this.ensure(width, height);
    const beauty = this.beauty!;
    const ao = this.ao!;
    const blur = this.blur!;
    renderer.getViewport(this.saved.viewport);
    renderer.getScissor(this.saved.scissor);
    this.saved.scissorTest = renderer.getScissorTest();
    const previousTarget = renderer.getRenderTarget();
    const autoClear = renderer.autoClear;

    // Beauty: the lower-left width × height of the target.
    beauty.viewport.set(0, 0, width, height);
    beauty.scissor.set(0, 0, width, height);
    beauty.scissorTest = true;
    renderer.setRenderTarget(beauty);
    compressUniform.value = look.compress && look.opaque ? 1 : 0;
    renderer.autoClear = true;
    renderer.render(scene, camera);
    renderer.autoClear = false;

    const uvScale = new Vector2(width / this.width, height / this.height);
    const hw = Math.ceil(width / 2);
    const hh = Math.ceil(height / 2);
    const aoScale = new Vector2(hw / ao.width, hh / ao.height);
    const useAo = tier.ao && look.aoStrength > 0;
    if (useAo) {
      const m = this.aoMaterial.uniforms;
      m.tDepth.value = beauty.depthTexture;
      m.uvScale.value.copy(uvScale);
      m.depthTexel.value.set(1 / this.width, 1 / this.height);
      m.projInv.value.copy(camera.projectionMatrixInverse);
      // Pixels (full-res) per world unit at view distance 1.
      m.projScale.value = (camera.projectionMatrix.elements[5] * height) / 2;
      m.radius.value = look.aoRadius;
      m.bias.value = 0.12;
      m.intensity.value = 1.6;
      ao.viewport.set(0, 0, hw, hh);
      renderer.setRenderTarget(ao);
      this.quad.material = this.aoMaterial;
      this.quad.render(renderer);

      const b = this.blurMaterial.uniforms;
      b.tAo.value = ao.texture;
      b.tDepth.value = beauty.depthTexture;
      b.aoScale.value.copy(aoScale);
      b.aoTexel.value.set(1 / ao.width, 1 / ao.height);
      b.depthScale.value.copy(uvScale);
      blur.viewport.set(0, 0, hw, hh);
      renderer.setRenderTarget(blur);
      this.quad.material = this.blurMaterial;
      this.quad.render(renderer);
    }

    // Final: into the caller's viewport.
    renderer.setRenderTarget(previousTarget);
    renderer.setViewport(this.saved.viewport);
    renderer.setScissor(this.saved.scissor);
    renderer.setScissorTest(this.saved.scissorTest);
    renderer.toneMapping = look.toneMapping;
    renderer.toneMappingExposure = 1;
    this.time += dt;
    const f = this.finalMaterial.uniforms;
    f.tScene.value = beauty.texture;
    f.tAo.value = blur.texture;
    f.uvScale.value.copy(uvScale);
    f.aoScale.value.copy(aoScale);
    f.useAo.value = useAo ? 1 : 0;
    f.opaque.value = look.opaque ? 1 : 0;
    f.expand.value = compressUniform.value;
    f.aoStrength.value = look.aoStrength;
    f.groundAo.value = look.groundAo;
    f.exposure.value = look.exposure;
    f.vignette.value = look.vignette;
    f.grain.value = tier.grain * look.grain;
    f.time.value = this.time;
    this.quad.material = this.finalMaterial;
    this.quad.render(renderer);
    renderer.autoClear = autoClear;
  }

  dispose() {
    this.beauty?.depthTexture?.dispose();
    this.beauty?.dispose();
    this.ao?.dispose();
    this.blur?.dispose();
    this.beauty = this.ao = this.blur = undefined;
  }
}

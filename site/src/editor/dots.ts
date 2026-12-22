// Vertices as round dots: small while free, large with a light rim when selected.
import { BufferAttribute, BufferGeometry, Points, ShaderMaterial } from 'three';
import { inkPixelRatio } from '../lib/render/ink';

export class Dots {
  readonly points: Points<BufferGeometry, ShaderMaterial>;

  constructor() {
    this.points = new Points(
      new BufferGeometry(),
      new ShaderMaterial({
        uniforms: { uRatio: inkPixelRatio, uShrink: { value: 1 } },
        transparent: true,
        depthWrite: false,
        vertexShader: /* glsl */ `
          attribute float chosen; varying float vChosen; varying float vSize; uniform float uRatio; uniform float uShrink;
          void main() {
            vChosen = chosen;
            vec4 seen = modelViewMatrix * vec4(position, 1.0);
            // A step toward the eye, so a dot is not half inside its surface.
            seen.xyz *= 0.996;
            gl_Position = projectionMatrix * seen;
            vSize = (chosen > 0.5 ? 10.0 : 5.0 * uShrink) * uRatio;
            gl_PointSize = vSize;
          }`,
        fragmentShader: /* glsl */ `
          varying float vChosen; varying float vSize;
          void main() {
            float d = length(gl_PointCoord - 0.5) * vSize;
            float edge = vSize * 0.5;
            float a = 1.0 - smoothstep(edge - 1.0, edge, d);
            float core = 1.0 - smoothstep(edge * 0.66 - 1.0, edge * 0.66, d);
            gl_FragColor = vec4(vec3(vChosen > 0.5 ? 1.0 - core : 0.0), a);
          }`,
      }),
    );
    this.points.raycast = () => {};
    this.points.frustumCulled = false;
    this.points.renderOrder = 40;
  }

  set(positions: Float32Array, chosen: Set<number>) {
    const n = positions.length / 3;
    const g = this.points.geometry;
    if (g.getAttribute('position')?.count !== n) {
      g.dispose();
      this.points.geometry = new BufferGeometry();
      this.points.geometry.setAttribute('chosen', new BufferAttribute(new Float32Array(n), 1));
    }
    this.points.geometry.setAttribute('position', new BufferAttribute(positions, 3));
    const attribute = this.points.geometry.getAttribute('chosen') as BufferAttribute;
    const a = attribute.array as Float32Array;
    a.fill(0);
    for (const v of chosen) a[v] = 1;
    attribute.needsUpdate = true;
    // Thousands of free dots would hide the model.
    this.points.material.uniforms.uShrink.value = n > 20_000 ? 0.4 : n > 4000 ? 0.6 : 1;
  }
}

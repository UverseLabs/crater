import { DataTexture, FloatType, LinearFilter, Mesh, PlaneGeometry, RedFormat, type Group } from 'three';
import { aimAt, alongAxis, clamp } from './aim';
import { distanceMaterial } from '../lib/plate';
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver, PointerInput } from './controller';
import type { Lane, Vec3 } from './protocol';
import { showModel, useMesh } from './models';

const EXTENT = 1.35;
const SIZES = [64, 48, 32];

export function distanceDriver(meshName = 'csg'): LiveDriver {
  let ctx: LiveContext | undefined;
  let undo = () => {};
  let group: Group | undefined;
  let plane: Mesh | undefined;
  let texture: DataTexture | undefined;
  let level = 0;
  let gridSize = 0;
  let direct: SimplifiedView | undefined;
  const canPresent = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let shown = { height: 0, axis: 'Y' };

  function build(size: number) {
    gridSize = size;
    texture?.dispose();
    texture = new DataTexture(new Float32Array(size * size), size, size, RedFormat, FloatType);
    texture.magFilter = LinearFilter;
    texture.minFilter = LinearFilter;
    texture.needsUpdate = true;
    if (plane) (plane.material as ReturnType<typeof distanceMaterial>).uniforms.uField.value = texture;
  }

  return {
    lanes: canPresent ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canPresent ? undefined : 'This browser cannot draw the distance field directly on the GPU.',
    preferred: 'emit',
    pointer: true,
    params: [
      { kind: 'range', key: 'height', label: 'Plane height', hint: 'Where the plane of query points cuts the part.', min: -0.85, max: 0.85, value: 0, step: 0.01 },
      { kind: 'choice', key: 'axis', label: 'Slice axis', hint: 'Move the sampled grid along this axis.', options: ['X', 'Y', 'Z'].map(value => ({ value, label: value })), value: 'Y', period: 12 },
    ],
    async open(c) {
      ctx = c;
      const { indices } = await useMesh(meshName, c.meshBase);
      this.triangleCount = indices.length / 3;
      undo = await showModel(c, meshName);
      group = c.model;
      build(SIZES[level]);
      plane = new Mesh(new PlaneGeometry(EXTENT * 2, EXTENT * 2), distanceMaterial(texture!, 0, 1));
      plane.rotation.x = -Math.PI / 2;
      group.add(plane);
    },
    async step(_t: number, lane: Lane, pointer: PointerInput | null, params) {
      const axis = params.axis as 'X' | 'Y' | 'Z';
      const fixed = { X: 0, Y: 1, Z: 2 }[axis];
      const direction: Vec3 = [0, 0, 0];
      direction[fixed] = 1;
      // The plane goes to where the pointer is along its axis.
      const height = pointer && ctx ? clamp(alongAxis(aimAt(ctx, pointer), [0, 0, 0], direction), -0.9, 0.9) : (params.height as number);
      const n = gridSize;
      // Texel centres span the displayed rectangle. The wire format is X-major.
      const edge = EXTENT * (1 - 1 / n);
      const min: Vec3 = [-edge, -edge, -edge];
      const max: Vec3 = [edge, edge, edge];
      const dimensions: Vec3 = [n, n, n];
      min[fixed] = max[fixed] = height;
      dimensions[fixed] = 1;
      if (lane === 'resident') {
        if (!ctx) return null;
        direct ??= new SimplifiedView(ctx);
        const result = await direct.present({
          op: 'distance-resident', name: meshName, min, max, dimensions, extent: EXTENT, ratio: Math.min(2, devicePixelRatio),
        });
        if (!ctx) return null;
        plane!.visible = false;
        shown = { height, axis };
        return result.ms;
      }
      const reply = await crater().call<Float32Array>({ op: 'distance-grid', name: meshName, lane, min, max, dimensions });
      if (!ctx) return null;
      direct?.hide();
      plane!.visible = true;
      if (reply.value.length === n * n) {
        (texture!.image.data as Float32Array).set(reply.value);
        texture!.needsUpdate = true;
      }
      // Texture columns follow the first varying axis, rows the second.
      if (axis === 'X') plane!.quaternion.set(0.5, 0.5, 0.5, 0.5);
      else plane!.rotation.set(axis === 'Y' ? Math.PI / 2 : 0, 0, 0);
      plane!.position.set(0, 0, 0).setComponent(fixed, height);
      shown = { height, axis };
      return reply.ms;
    },
    degrade() {
      if (level + 1 >= SIZES.length) return false;
      level++;
      build(SIZES[level]);
      return true;
    },
    status: () => `${shown.axis} = ${shown.height.toFixed(2)} · ${gridSize} × ${gridSize} distance samples`,
    close() {
      undo();
      if (plane) group?.remove(plane);
      texture?.dispose();
      direct?.close();
      direct = undefined;
      ctx = undefined;
    },
  };
}

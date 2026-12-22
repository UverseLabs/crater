// Live plane slice: a plane cuts the carved body and Crater returns the
// contour every frame. Its options are the slice plane itself: its height
// along the normal and its tilt about the depth axis; both sweep on their own.
import { DoubleSide, Mesh, MeshBasicMaterial, PlaneGeometry, Vector3, type Group } from 'three';
import { InkLines } from '../lib/render/ink';
import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import type { LiveContext, LiveDriver } from './controller';
import type { Lane, Vec3 } from './protocol';
import { showModel, useMesh } from './models';

export function sliceDriver(meshName = 'slice'): LiveDriver {
  let ctx: LiveContext | undefined;
  let undo = () => {};
  let group: Group | undefined;
  let contour: InkLines | undefined;
  let plane: Mesh | undefined;
  let resultLane: Lane = 'cpu';
  let segments = 0;
  let height = 0;
  const normal = new Vector3();
  const zAxis = new Vector3(0, 0, 1);

  // A new contour every frame: the ink's buffer grows once and is reused.
  function setContour(points: Float32Array) {
    if (!contour) return;
    contour.setSegments(points);
    segments = contour.segments;
  }

  let direct: SimplifiedView | undefined;
  const canDraw = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  return {
    lanes: canDraw ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canDraw ? undefined : 'This browser cannot draw the GPU result directly.',
    pauseOnGpu: true,
    preferred: 'emit',
    params: [
      { kind: 'range', key: 'height', label: 'Height', hint: 'Where the plane cuts, along its normal (the plane point).', min: -0.95, max: 0.95, value: 0, step: 0.01, sweep: [0.03, 0.97], period: 11 },
      { kind: 'range', key: 'tilt', label: 'Tilt', hint: 'The plane normal’s turn away from straight up.', min: -32, max: 32, value: 0, step: 1, unit: '°', period: 27 },
    ],
    async open(c) {
      ctx = c;
      const { indices } = await useMesh(meshName, c.meshBase);
      this.triangleCount = indices.length / 3;
      undo = await showModel(c, meshName);
      group = c.model;
      plane = new Mesh(
        new PlaneGeometry(2.7, 2.7),
        new MeshBasicMaterial({ color: 0x111111, transparent: true, opacity: 0.06, side: DoubleSide, depthWrite: false }),
      );
      group.add(plane);
      contour = new InkLines(group, 'result');
      c.plate.setBakedLines(false);
    },
    async step(_t, lane: Lane, _pointer, params) {
      height = params.height as number;
      const tilt = ((params.tilt as number) * Math.PI) / 180;
      normal.set(Math.sin(tilt), Math.cos(tilt), 0);
      const point: Vec3 = [normal.x * height, normal.y * height, 0];
      const direction: Vec3 = [normal.x, normal.y, normal.z];
      let ms: number;
      if (lane === 'resident') {
        if (!ctx) return null;
        direct ??= new SimplifiedView(ctx);
        const reply = await direct.present({
          op: 'cut-resident', name: meshName, kind: 'slice', point, normal: direction,
        });
        if (!ctx) return null;
        if (contour) contour.visible = false;
        segments = reply.value;
        ms = reply.ms;
      } else {
        const reply = await crater().call<Float32Array>({ op: 'slice', name: meshName, lane, point, normal: direction });
        if (!ctx) return null;
        direct?.hide();
        if (contour) contour.visible = true;
        setContour(reply.value);
        ms = reply.ms;
      }
      resultLane = lane;
      plane!.position.set(...point);
      plane!.quaternion.setFromUnitVectors(zAxis, normal);
      return ms;
    },
    status: () => `height ${height.toFixed(2)} · ${segments.toLocaleString('en-US')} contour segments · ${resultLane === 'cpu' ? 'one-shot CPU slice' : resultLane === 'emit' ? 'GPU → CPU contours' : 'GPU contours'}`,
    close() {
      direct?.close();
      direct = undefined;
      undo();
      contour?.dispose();
      contour = undefined;
      if (plane) group?.remove(plane);
      plane?.geometry.dispose();
      (plane?.material as MeshBasicMaterial | undefined)?.dispose();
      ctx?.plate.setBakedLines(true);
      ctx = undefined;
    },
  };
}

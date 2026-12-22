import { crater } from './client';
import { SimplifiedView } from './resident-canvas';
import { bounds } from './closest';
import type { LiveContext, LiveDriver } from './controller';
import { LiveLines } from './kit';
import { showModel, useMesh } from './models';
import type { ChoiceSpec } from './params';

/** Draw a legible sample of the full vector field returned by Crater. */
export function meshNormals(meshName: string, weighting?: ChoiceSpec): LiveDriver {
  const method = weighting ? 'vertexNormals' : 'faceNormals';
  let lines: LiveLines | undefined;
  let origins: Float32Array;
  let length = 0;
  let restore = () => {};
  let context: LiveContext | undefined;
  let direct: SimplifiedView | undefined;
  const canDraw = typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
  let shown = '';

  return {
    lanes: canDraw ? ['cpu', 'emit', 'resident'] : ['cpu', 'emit'],
    gpuHint: canDraw ? undefined : 'This browser cannot draw the GPU field directly.',
    preferred: 'cpu',
    cadence: 'cycle',
    params: weighting ? [weighting] : [],
    async open(ctx: LiveContext) {
      context = ctx;
      const { positions, indices } = await useMesh(meshName, ctx.meshBase);
      this.triangleCount = indices.length / 3;
      restore = await showModel(ctx, meshName);
      length = bounds(positions).r * 0.075;
      origins = weighting ? positions : new Float32Array(indices.length);
      if (!weighting) {
        // One vector per triangle, starting at the triangle's centroid.
        for (let i = 0; i < indices.length; i += 3) {
          for (let k = 0; k < 3; k++) {
            origins[i + k] = (positions[3 * indices[i] + k] + positions[3 * indices[i + 1] + k] + positions[3 * indices[i + 2] + k]) / 3;
          }
        }
      }
      shown = '';
      lines = new LiveLines(ctx.model, 0.9, 'helper');
    },
    async step(_t, lane, _pointer, params) {
      const key = lane + (params.weighting ?? '');
      if (shown === key) return null;
      shown = '';
      if (lane === 'resident') {
        if (!context) return null;
        direct ??= new SimplifiedView(context);
        const reply = await direct.present(weighting
          ? { op: 'field-resident', name: meshName, kind: 'vertex', weighting: String(params.weighting), length }
          : { op: 'field-resident', name: meshName, kind: 'face', length });
        if (lines) lines.visible = false;
        shown = key;
        return reply.ms;
      }
      direct?.hide();
      const args = weighting ? [params.weighting] : [];
      const reply = lane === 'cpu'
        ? await crater().site<Float32Array>(meshName, method, ...args)
        : await crater().gpu<Float32Array>(meshName, method, ...args);
      const field = reply.value;
      if (field.length !== origins.length) throw new Error('Unexpected normal count');
      const stride = 3 * Math.max(1, Math.ceil(field.length / (3 * 850)));
      const points = new Float32Array(Math.ceil(field.length / stride) * 6);
      for (let i = 0, p = 0; i < field.length; i += stride, p += 6) {
        for (let k = 0; k < 3; k++) {
          points[p + k] = origins[i + k];
          points[p + k + 3] = origins[i + k] + field[i + k] * length;
        }
      }
      lines?.setSegments(points);
      if (lines) lines.visible = true;
      shown = key;
      return reply.ms;
    },
    status: () => `${(origins.length / 3).toLocaleString('en-US')} ${weighting ? 'vertex' : 'face'} normals`,
    close() {
      context = undefined;
      direct?.close();
      direct = undefined;
      lines?.dispose();
      lines = undefined;
      restore();
    },
  };
}

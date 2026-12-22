import { Matrix4 } from 'three';
import { crater } from './client';
import type { LiveContext } from './controller';
import type { ResidentSource, SphereArgs } from './protocol';

let nextView = 0;

/** The plate still owns orbit, zoom and framing. Only camera transforms
 * cross to the worker. The indexed mesh stays on the WebGPU device. */
export class SimplifiedView {
  private id = ++nextView;
  private canvas = document.createElement('canvas');
  private unhook: () => void;
  private camera = new Matrix4();
  private model = new Matrix4();
  private width = 0;
  private height = 0;
  private dark = false;
  private pending = false;
  private active = false;
  private closed = false;
  private attached = false;

  constructor(private ctx: LiveContext) {
    this.canvas.className = 'live-canvas simplified-view';
    this.canvas.setAttribute('aria-hidden', 'true');
    this.canvas.hidden = true;
    ctx.host.append(this.canvas);
    this.unhook = ctx.plate.addHooks({ frame: () => {
      if (this.active && !this.pending) {
        void this.paint().catch((error) => {
          if (!this.closed) console.info('Crater kept the previous preview frame:', error);
        });
      }
      return false;
    } });
  }

  solve(name: string, target: number) {
    return this.present({ op: 'simplify-resident', name, target });
  }

  sphere(sphere: SphereArgs) {
    return this.present({ op: 'sphere-resident', sphere });
  }

  async present<T = number>(source: ResidentSource) {
    const canvas = this.attached ? undefined : this.canvas.transferControlToOffscreen();
    this.attached = true;
    const result = await crater().call<T>(
      { ...source, id: this.id, canvas }, canvas ? [canvas] : [],
    );
    if (!this.closed) {
      await this.paint(true);
      if (!this.closed) {
        this.canvas.hidden = false;
        this.active = true;
      }
    }
    return result;
  }

  private async paint(force = false) {
    const { plate, model, host } = this.ctx;
    const view = plate.view;
    const ratio = Math.min(devicePixelRatio, 2);
    const w = Math.max(1, Math.round(host.clientWidth * ratio));
    const h = Math.max(1, Math.round(host.clientHeight * ratio));
    const dark = document.documentElement.dataset.theme === 'dark';
    model.updateWorldMatrix(true, false);
    view.updateMatrixWorld();
    const mv = new Matrix4().multiplyMatrices(view.matrixWorldInverse, model.matrixWorld);
    if (!force && w === this.width && h === this.height && dark === this.dark &&
        this.model.equals(mv) && this.camera.equals(view.projectionMatrix)) return;
    this.width = w;
    this.height = h;
    this.dark = dark;
    this.camera.copy(view.projectionMatrix);
    this.model.copy(mv);
    this.pending = true;
    try {
      await crater().call({
        op: 'simplify-draw', id: this.id, width: w, height: h, dark,
        matrix: new Float32Array(mv.premultiply(view.projectionMatrix).elements),
        modelView: new Float32Array(this.model.elements),
      });
    } finally {
      this.pending = false;
      // A paused drag can end while the previous draw is still in flight.
      if (!this.closed && this.active) plate.invalidate();
    }
  }

  set opacity(value: number) {
    this.canvas.style.opacity = String(value);
  }

  hide() {
    this.active = false;
    this.canvas.hidden = true;
  }

  close() {
    this.closed = true;
    this.unhook();
    this.canvas.remove();
    if (this.attached) void crater().call({ op: 'simplify-close', id: this.id });
  }
}

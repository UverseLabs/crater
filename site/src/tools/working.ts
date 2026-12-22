// The line and bar that show while the engine works. The engine cannot report
// how far it is, so the bar fills only when the same operation already ran in
// this visit and its time per triangle is known; else it just moves.
import { element } from './ui';
import type { MeshData } from './types';

/** Milliseconds per triangle of each operation's last long run. */
const pace = new Map<string, number>();
/** Shorter runs say little about longer ones. */
const TELLING = 300;
const seconds = (ms: number) => Math.max(1, Math.round(ms / 1000));

export class Working {
  private started = performance.now();
  private triangles: number;
  private timer?: ReturnType<typeof setTimeout>;

  /** `show` puts a message and the bar on the page, 0.4 s after the start and then every half second. */
  constructor(private id: string, meshes: MeshData[], private show: (text: string, bar: HTMLElement) => void) {
    this.triangles = meshes.reduce((n, m) => n + m.indices.length / 3, 0);
    this.timer = setTimeout(() => this.tick(), 400);
  }

  private tick() {
    const passed = performance.now() - this.started;
    const expected = (pace.get(this.id) ?? 0) * this.triangles;
    const known = expected > 2000;
    // Too short a guess stops just before the end instead of claiming to be done.
    const share = known ? Math.min(0.95, passed / expected) : undefined;
    const bar = element('span', share === undefined ? 'working-bar' : 'working-bar is-known');
    bar.setAttribute('aria-hidden', 'true');
    if (share !== undefined) bar.style.setProperty('--share', String(share));
    this.show(known && passed < expected ? `Working… ${seconds(passed)} of about ${seconds(expected)} s` : passed < 2000 ? 'Working…' : `Working… ${seconds(passed)} s`, bar);
    this.timer = setTimeout(() => this.tick(), 500);
  }

  /** Call when the operation ended by itself (`ms`: how long the engine took), failed or was stopped. */
  end(ms?: number) {
    clearTimeout(this.timer);
    if (ms !== undefined && ms > TELLING && this.triangles) pace.set(this.id, ms / this.triangles);
  }
}

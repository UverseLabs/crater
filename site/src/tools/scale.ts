// How long the grid is: distances from the origin written along its two axes,
// at steps of 1, 2 or 5 that keep them apart at every zoom.
import { type Camera, CanvasTexture, Group, LinearFilter, Sprite, SpriteMaterial, SRGBColorSpace, Vector3 } from 'three';
import { lengthText, type Unit } from './units';

/** Text height in the texture; twice the size on screen keeps it sharp. */
const FONT = 22;
const APART = 92;
const EACH_WAY = 14;

export class Scale {
  readonly group = new Group();
  unit: Unit = 'mm';
  private sprites: Sprite[] = [];
  private textures = new Map<string, CanvasTexture>();
  private colors = ['#000', '#fff'];

  /** `ink` for the text, `paper` for the rim that keeps lines off it. */
  paint(ink: string, paper: string) {
    this.colors = [ink, paper];
    this.forget();
  }

  private forget() {
    for (const s of this.sprites) s.material.map = null;
    for (const t of this.textures.values()) t.dispose();
    this.textures.clear();
  }

  private texture(label: string) {
    let made = this.textures.get(label);
    if (made) return made;
    if (this.textures.size > 160) this.forget();
    const canvas = document.createElement('canvas');
    const g = canvas.getContext('2d')!;
    const font = `500 ${FONT}px ${getComputedStyle(document.body).fontFamily}`;
    g.font = font;
    canvas.width = Math.ceil(g.measureText(label).width) + 12;
    canvas.height = FONT + 12;
    g.font = font;
    g.textBaseline = 'middle';
    g.lineJoin = 'round';
    g.lineWidth = 7;
    [g.fillStyle, g.strokeStyle] = this.colors;
    g.strokeText(label, 6, canvas.height / 2 + 1);
    g.fillText(label, 6, canvas.height / 2 + 1);
    made = new CanvasTexture(canvas);
    made.colorSpace = SRGBColorSpace;
    made.minFilter = LinearFilter;
    made.generateMipmaps = false;
    this.textures.set(label, made);
    return made;
  }

  private sprite(i: number) {
    let s = this.sprites[i];
    if (!s) {
      s = this.sprites[i] = new Sprite(new SpriteMaterial({ transparent: true, depthWrite: false, toneMapped: false }));
      s.center.set(0.5, 1.12);
      s.raycast = () => {};
      s.renderOrder = -1;
      this.group.add(s);
    }
    return s;
  }

  /** `origin`: zero, on the floor. `target`: what the view looks at. */
  update(camera: Camera, origin: Vector3, target: Vector3, perPixel: number, width: number, height: number) {
    const least = APART * perPixel;
    const ten = 10 ** Math.floor(Math.log10(least));
    const step = [1, 2, 5, 10].map((k) => k * ten).find((s) => s >= least * 0.999)!;
    const eye = new Vector3().setFromMatrixPosition(camera.matrixWorld);
    const forward = new Vector3().setFromMatrixColumn(camera.matrixWorld, 2).negate();
    const reach = eye.distanceTo(target);
    let used = 0;
    const taken: { x: number; y: number }[] = [];
    const flat = !('isPerspectiveCamera' in camera);
    const screen = (at: Vector3) => {
      const p = at.clone().project(camera);
      return { x: ((p.x + 1) / 2) * width, y: ((1 - p.y) / 2) * height };
    };
    // Further away only the rounder numbers: 2, 4, 6 … then 10, 20 …
    const next = 10 ** Math.floor(Math.log10(step * 1.001) + 1);
    const levels = [step, next, next * 10];
    for (const axis of [0, 1]) {
      // Around the place in view, however far along the axis that is.
      const middle = Math.round((target.getComponent(axis) - origin.getComponent(axis)) / step);
      const near = Array.from({ length: EACH_WAY * 2 + 1 }, (_, i) => middle - EACH_WAY + i);
      const far = levels.slice(1).flatMap((level) => {
        const [each, from] = [Math.round(level / step), Math.round((middle * step) / level)];
        return Array.from({ length: 21 }, (_, i) => (from - 10 + i) * each);
      });
      for (const k of new Set([...near, ...far])) {
        if (!k) continue; // zero has its own mark, and belongs to both axes
        const at = origin.clone();
        at.setComponent(axis, at.getComponent(axis) + k * step);
        const depth = at.clone().sub(eye).dot(forward);
        if (!flat && (depth < reach * 0.05 || depth > reach * 12)) continue;
        const { x, y } = screen(at);
        if (x < -40 || y < -20 || x > width + 40 || y > height + 20) continue;
        // The finest level whose numbers are not too close here.
        const level = levels.find((l) => {
          const a = screen(at.clone().setComponent(axis, at.getComponent(axis) + l * 0.1));
          return Math.hypot(a.x - x, (a.y - y) * 2) * 10 > 66;
        });
        if (!level || Math.abs(Math.round((k * step) / level) * level - k * step) > step * 0.01) continue;
        if (taken.some((o) => Math.abs(o.x - x) < 50 && Math.abs(o.y - y) < 16)) continue;
        taken.push({ x, y });
        const s = this.sprite(used++);
        const map = this.texture(lengthText(k * step, this.unit));
        if (s.material.map !== map) {
          // The first texture changes the shader.
          if (!s.material.map) s.material.needsUpdate = true;
          s.material.map = map;
        }
        const pixel = flat ? perPixel : (perPixel * depth) / reach;
        s.scale.set((map.image.width / 2) * pixel, (map.image.height / 2) * pixel, 1);
        s.position.copy(at);
        s.visible = true;
      }
    }
    for (let i = used; i < this.sprites.length; i++) this.sprites[i].visible = false;
  }
}

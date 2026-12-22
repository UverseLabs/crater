// The transform gizmo as the Uverse engine draws it: slim shafts with a small
// cone (a cube for scale), filled squares for the planes, thin full rings, a
// ring at the origin, and orange for the handle under the pointer. The numbers
// are the engine's own, in pixels at its size of 157.5.
import { BoxGeometry, type BufferGeometry, CylinderGeometry, type Material, Mesh, MeshBasicMaterial, type Object3D, TorusGeometry, Vector3 } from 'three';
import type { TransformControls } from 'three/examples/jsm/controls/TransformControls.js';
import { element } from './ui';
import type { Viewport } from './viewport';

/** The engine's colours for X, Y, Z and the handle in use. */
const COLORS = ['#ff3333', '#33ff33', '#3399ff', '#fb923c'] as const;
/** The dark rims its axis balls have: on Crater's light background the handles wear them too. */
const RIMS = ['#4d0505', '#063d12', '#05334d'] as const;

const LENGTH = 157.5;
const px = (n: number) => n / LENGTH;
const THICK = px(3.5);
const HEAD = 0.08;
const SHAFT = 1 - HEAD * 0.15;
const RADIUS = 0.65;
const RIM = px(1);

type Name = 'X' | 'Y' | 'Z' | 'XY' | 'YZ' | 'XZ' | 'XYZ';
type Mode = 'translate' | 'rotate' | 'scale';

/** Lays a shape that points along Y along axis `k`. */
const along = (g: BufferGeometry, k: number) => (k === 0 ? g.rotateZ(-Math.PI / 2) : k === 2 ? g.rotateX(Math.PI / 2) : g);
/** `rim`: how much larger on every side. */
const shaft = (rim = 0) => {
  const w = THICK * 0.7 + rim * 2;
  return new BoxGeometry(w, SHAFT, w).translate(0, SHAFT / 2, 0);
};
const cone = (rim = 0) => new CylinderGeometry(0, THICK * 1.8 + rim * 1.6, HEAD + rim * 3, 16).translate(0, SHAFT - HEAD / 2 + rim * 0.5, 0);
const cube = (rim = 0) => new BoxGeometry(...([0, 0, 0].map(() => THICK * 4.4 + rim * 2) as [number, number, number])).translate(0, 1 - HEAD * 0.1, 0);
const ring = (k: number, rim = 0) => {
  const g = new TorusGeometry(RADIUS, THICK * 0.225 + rim * 0.7, 6, 96);
  return k === 0 ? g.rotateY(Math.PI / 2) : k === 1 ? g.rotateX(Math.PI / 2) : g;
};
/** The square between two axes, as thin as the engine's; `k` is the axis it faces. */
const square = (k: number, size: number, thick: number) => {
  const at = [0.3, 0.3, 0.3];
  const box = [size, size, size];
  at[k] = 0;
  box[k] = thick;
  return new BoxGeometry(box[0], box[1], box[2]).translate(at[0], at[1], at[2]);
};

const PLANES: Name[] = ['YZ', 'XZ', 'XY'];

export function styleGizmo(gizmo: TransformControls, view: Viewport, { letters: lettered = false } = {}) {
  const parts = (gizmo.getHelper().children.find((c) => 'materialLib' in c) ?? gizmo.getHelper()) as unknown as {
    gizmo: Record<Mode, Object3D>;
    picker: Record<Mode, Object3D>;
    helper: Record<Mode, Object3D>;
    materialLib: Record<string, MeshBasicMaterial>;
  };
  const lib = parts.materialLib;
  const solid = [lib.xAxis, lib.yAxis, lib.zAxis];
  const plane = [lib.xAxisTransparent, lib.yAxisTransparent, lib.zAxisTransparent];
  const plain = (color: string) => new MeshBasicMaterial({ color, depthTest: false, depthWrite: false, fog: false, toneMapped: false, transparent: true });
  const rims = RIMS.map(plain);
  const middle = plain('#f2f2f2');
  const hidden = plain('#000000');
  for (const m of plane) m.opacity = 0.85;

  const put = (to: Object3D, name: Name, geometry: BufferGeometry, material: Material, under = false) => {
    const mesh = new Mesh(geometry, material);
    mesh.name = name;
    mesh.renderOrder = under ? 1e6 : 1e6 + 1;
    to.add(mesh);
    return mesh;
  };
  const clear = (o: Object3D) => {
    for (const c of [...o.children] as Mesh[]) o.remove(c), c.geometry.dispose();
  };
  const facing = (mesh: Mesh) => {
    const update = mesh.updateMatrixWorld;
    mesh.updateMatrixWorld = function (force) {
      this.quaternion.copy(view.camera.quaternion);
      update.call(this, force);
    };
  };

  for (const mode of ['translate', 'rotate', 'scale'] as const) {
    const seen = parts.gizmo[mode];
    const pick = parts.picker[mode];
    // Three's own guide lines are not in the engine.
    clear(seen), clear(pick), clear(parts.helper[mode]);
    (['X', 'Y', 'Z'] as const).forEach((name, k) => {
      if (mode === 'rotate') {
        put(seen, name, ring(k, RIM), rims[k], true);
        put(seen, name, ring(k), solid[k]);
        // The same shape, thick enough for a finger. Three turns the handle, a full ring does not mind.
        const grab = new TorusGeometry(RADIUS, 0.055, 4, 32);
        put(pick, name, k === 0 ? grab.rotateY(Math.PI / 2) : k === 1 ? grab.rotateX(Math.PI / 2) : grab, hidden);
        return;
      }
      const head = mode === 'scale' ? cube : cone;
      for (const shape of [shaft, head]) {
        put(seen, name, along(shape(RIM), k), rims[k], true);
        put(seen, name, along(shape(), k), solid[k]);
      }
      put(seen, PLANES[k], square(k, 0.15 + RIM * 2, 1e-4), rims[k], true);
      put(seen, PLANES[k], square(k, 0.15, 1e-4), plane[k]);
      put(pick, name, along(new CylinderGeometry(0.085, 0.05, 0.95, 6).translate(0, 0.585, 0), k), hidden);
      put(pick, PLANES[k], square(k, 0.19, 0.01), hidden);
    });
    facing(put(seen, 'XYZ', new TorusGeometry(px(11.2), px(0.7), 6, 32), middle));
    // The ring moves freely, or scales all three at once.
    if (mode !== 'rotate') put(pick, 'XYZ', new BoxGeometry(0.13, 0.13, 0.13), hidden);
  }

  const paint = () => {
    const dark = document.documentElement.dataset.theme === 'dark';
    gizmo.setColors(...COLORS);
    for (const m of rims) m.visible = !dark;
    // The engine's is near white, on its dark scene.
    for (const c of [middle.color, (middle as unknown as { _color?: MeshBasicMaterial['color'] })._color]) c?.set(dark ? '#f2f2f2' : '#1c1c1c');
    view.invalidate();
  };
  paint();
  new MutationObserver(paint).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  gizmo.addEventListener('change', () => view.invalidate());

  /** How long an axis is on screen: the engine's length, less where the view is small. */
  const reach = () => Math.min(LENGTH, view.size.height * 0.27, view.size.width * 0.3);
  const letters = (lettered ? ['X', 'Y', 'Z'] : []).map((name) => {
    const el = element('span', 'axis-letter', name);
    el.hidden = true;
    el.style.color = `var(--axis-${name.toLowerCase()})`;
    view.canvas.parentElement!.append(el);
    return el;
  });
  const axes = [new Vector3(1, 0, 0), new Vector3(0, 1, 0), new Vector3(0, 0, 1)];
  view.onFrame.add(() => {
    gizmo.camera = view.camera;
    // Three makes one unit this part of the height, at size 1.
    gizmo.setSize(reach() / view.size.height / (view.orthographic ? 0.25 : 0.2375));
    if (!lettered) return;
    const o = gizmo.object;
    const on = !!o && gizmo.enabled && gizmo.getHelper().visible && gizmo.mode !== 'rotate';
    if (!on) return letters.forEach((l) => (l.hidden = true));
    const at = o.getWorldPosition(new Vector3());
    const far = view.unitsPerPixel(at) * (reach() + 12);
    const center = view.project(at);
    letters.forEach((letter, k) => {
      const p = view.project(at.clone().addScaledVector(gizmo.space === 'local' || gizmo.mode === 'scale' ? axes[k].clone().applyQuaternion(o.quaternion) : axes[k], far));
      // An axis that points at the viewer has no room for its letter.
      letter.hidden = p.behind || Math.hypot(p.x - center.x, p.y - center.y) < 24;
      letter.style.transform = `translate(${p.x}px, ${p.y + view.canvas.offsetTop}px) translate(-50%, -50%)`;
    });
  });
}

// Three arrows at the origin: dragging them moves zero, not the model.
import { Object3D } from 'three';
import { TransformControls } from 'three/examples/jsm/controls/TransformControls.js';
import { styleGizmo } from './gizmo';
import type { Viewport } from './viewport';

export class OriginHandle {
  readonly gizmo: TransformControls;
  private at = new Object3D();
  dragging = false;

  constructor(private view: Viewport, moved: (point: number[]) => void) {
    const gizmo = (this.gizmo = new TransformControls(view.camera, view.canvas));
    styleGizmo(gizmo, view, { letters: true });
    gizmo.addEventListener('dragging-changed', (e) => {
      this.dragging = !!e.value;
      view.controls.enabled = !e.value;
    });
    gizmo.addEventListener('objectChange', () => moved(this.at.position.toArray()));
    // Whole grid steps while Ctrl is down. Before the gizmo sees the move.
    view.canvas.addEventListener('pointermove', (e) => gizmo.setTranslationSnap(e.ctrlKey || e.metaKey ? view.gridSize : null), true);
    view.scene.add(this.at, gizmo.getHelper());
  }

  /** Puts the arrows there; without a point they go away. */
  set point(p: number[] | undefined) {
    if (!p) this.gizmo.detach();
    else if (!this.dragging) {
      this.at.position.fromArray(p);
      this.at.updateMatrixWorld(true);
      this.gizmo.attach(this.at);
    }
    this.view.invalidate();
  }
}

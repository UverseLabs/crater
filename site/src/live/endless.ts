// Mouse drags without an end. While one runs the browser locks the mouse: it
// is hidden, never reaches the edge of the screen, and is back where it was
// afterwards. Whoever listens to the drag needs to know nothing about it: the
// positions in the events simply go on past the edge.

/** No hand moves this far between two events: some browsers report such a jump around the lock. */
const JUMP = 300;
/** Pixels before a press counts as a drag. */
const SLACK = 3;

/** `wanted` is asked once, when the press has become a drag. */
export function endless(area: HTMLElement, wanted: () => boolean = () => true) {
  const root = document.documentElement;
  let drag: { id: number; x: number; y: number; realX: number; realY: number; far: number; on: boolean } | undefined;

  const end = () => {
    if (drag?.on) root.classList.remove('is-scrubbing');
    drag = undefined;
    if (document.pointerLockElement === area) document.exitPointerLock();
  };
  // A lock may be granted after a quick drag is over.
  document.addEventListener('pointerlockchange', () => {
    if (!drag && document.pointerLockElement === area) document.exitPointerLock();
  });
  area.addEventListener(
    'pointerdown',
    (e) => {
      if (e.pointerType !== 'mouse' || drag) return;
      drag = { id: e.pointerId, x: e.clientX, y: e.clientY, realX: e.clientX, realY: e.clientY, far: 0, on: false };
    },
    true,
  );
  // First of all listeners, so that the others read the new positions.
  window.addEventListener(
    'pointermove',
    (e) => {
      if (!drag || e.pointerId !== drag.id) return;
      const locked = document.pointerLockElement === area;
      if (!e.buttons) return end();
      let dx = locked ? e.movementX : e.clientX - drag.realX;
      let dy = locked ? e.movementY : e.clientY - drag.realY;
      if (locked && Math.max(Math.abs(dx), Math.abs(dy)) > JUMP) dx = dy = 0;
      drag.realX = e.clientX;
      drag.realY = e.clientY;
      drag.x += dx;
      drag.y += dy;
      const { x, y } = drag;
      Object.defineProperties(e, { clientX: { value: x }, clientY: { value: y } });
      if (drag.on) return;
      drag.far += Math.hypot(dx, dy);
      if (drag.far < SLACK) return;
      if (!wanted()) return void (drag = undefined);
      drag.on = true;
      root.classList.add('is-scrubbing');
      // Without a lock (the browser may refuse) the drag goes on as far as the screen does.
      try {
        void Promise.resolve(area.requestPointerLock?.() as unknown).catch(() => {});
      } catch {
        // Nothing to do: see above.
      }
    },
    true,
  );
  const up = (e: PointerEvent) => {
    if (e.pointerId !== drag?.id) return;
    // The others still hear of this event, at the place the drag got to.
    Object.defineProperties(e, { clientX: { value: drag.x }, clientY: { value: drag.y } });
    end();
  };
  window.addEventListener('pointerup', up, true);
  window.addEventListener('pointercancel', up, true);
  window.addEventListener('blur', end);
}

// Works in the editor the way a person does (mouse, keys, menus, files) and
// checks the scene after each step. Needs a running `npm run dev`.
//
//   CHROMIUM_PATH=/path/to/chrome [SHOTS=dir] node scripts/check-editor.mjs [url]
//   ONLY='shading' runs just the steps with that in their name
//   BROWSER=firefox (or webkit, which is Safari's engine) with Playwright's own browsers
import * as playwright from 'playwright-core';
import { mkdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const base = process.argv[2] ?? 'http://127.0.0.1:5180';
const shots = process.env.SHOTS;
if (shots) mkdirSync(shots, { recursive: true });
const kind = process.env.BROWSER ?? 'chromium';
const browser = await playwright[kind].launch(kind === 'chromium' ? { executablePath: process.env.CHROMIUM_PATH, args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] } : {});
const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, acceptDownloads: true });
const page = await context.newPage();
const errors = [];
let failed = 0;
page.setDefaultTimeout(10_000);
page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
page.on('pageerror', (e) => errors.push(e.stack));
// The file dialog cannot be driven: the download path is checked instead.
await page.addInitScript(() => delete window.showSaveFilePicker);

const shot = (name) => shots && page.screenshot({ path: join(shots, `editor-${name}.png`) });
const state = () => page.evaluate(() => {
  const e = window.editor;
  return {
    objects: e.scene.objects.map((o) => ({ name: o.name, triangles: o.mesh.indices.length / 3, sum: o.mesh.positions.reduce((t, v, i) => t + v * (1 + (i % 7)), 0), matrix: [...o.matrix], visible: o.visible, modifiers: (o.modifiers ?? []).map((m) => ({ ...m, target: e.scene.objects.findIndex((x) => x.id === m.target) })) })),
    selected: e.scene.state.selected.length,
    chosen: e.edit ? e.edit.chosen.size : -1,
    mode: e.edit?.mode,
    status: e.status.textContent,
    op: e.op?.id,
  };
});
const step = async (name, run) => {
  if (process.env.ONLY && !name.includes(process.env.ONLY)) return;
  try {
    const wrong = await run();
    await page.waitForTimeout(60);
    const found = [...errors.splice(0), ...(wrong ? [wrong] : [])];
    console.log(`${found.length ? 'FAIL' : 'ok  '} ${name}`);
    for (const e of found) console.log(`       ${String(e).slice(0, 400)}`);
    if (found.length) failed++;
  } catch (e) {
    failed++;
    console.log(`FAIL ${name}\n       ${e.message.slice(0, 400)}`, errors.splice(0));
  }
};
const settled = async () => {
  await page.evaluate(() => window.editor.stack.settled());
  await page.waitForTimeout(80);
};
/** The objects with their modifiers done: triangles, a sum that every corner changes, size and problems. */
const shown = () => page.evaluate(() => {
  const e = window.editor;
  return e.scene.objects.map((o) => {
    const mesh = e.stack.mesh(o);
    const b = e.boxAround([o]);
    return { triangles: mesh.indices.length / 3, sum: mesh.positions.reduce((t, v, i) => t + v * (1 + (i % 7)), 0), size: b.max.map((v, k) => v - b.min[k]), min: b.min, errors: (o.modifiers ?? []).map((m) => e.stack.step(o, m)?.error).filter(Boolean) };
  });
});
const tab = (name) => page.click(`.panel-tabs [data-tab="${name}"]`);
const modify = async (op) => {
  await tab('tools');
  const n = await page.evaluate(() => window.editor.scene.objects.reduce((t, o) => t + (o.modifiers?.length ?? 0), 0));
  await page.click(`[data-op="${op}"]`);
  await page.waitForFunction((k) => window.editor.scene.objects.reduce((t, o) => t + (o.modifiers?.length ?? 0), 0) > k, n);
  await settled();
};
const card = async (op, entry) => {
  await page.click(`[data-modifier="${op}"] [aria-label^="More for"]`);
  await page.click(`.menu-item:has-text("${entry}")`);
  await settled();
};
const pick = (...at) => page.evaluate((at) => { const e = window.editor; e.scene.select(at.map((i) => e.scene.objects[i].id)); }, at);
const expect = (ok, text) => (ok ? undefined : text);
const key = (k) => page.keyboard.press(k);
const menu = async (name, entry) => {
  await page.click(`.editor-menus button:text-is("${name}")`);
  await page.click(`.menu-item:has-text("${entry}")`);
};
const at = async (x, y) => {
  const r = await page.locator('.editor-stage canvas').boundingBox();
  return [r.x + r.width * x, r.y + r.height * y];
};
const click = async (x, y, options) => page.mouse.click(...(await at(x, y)), options);
const move = async (x, y) => page.mouse.move(...(await at(x, y)), { steps: 5 });

await page.goto(`${base}/editor/`, { waitUntil: 'domcontentloaded' });
await page.waitForFunction(() => window.editor?.scene.objects.length === 2, undefined, { timeout: 15_000 });
await page.waitForTimeout(900);

await step('starts with a live cut: the ball is dragged, the cat follows, the time shows', async () => {
  await page.evaluate(() => window.editor.stack.settled());
  const cut = () => page.evaluate(() => { const e = window.editor; const cat = e.scene.objects[1]; const m = e.stack.mesh(cat); return { name: cat.name, own: cat.mesh.indices.length, cut: m.indices.length, sum: m.positions.reduce((t, v, i) => t + v * (1 + (i % 7)), 0), error: e.stack.step(cat, cat.modifiers[0])?.error, sample: !!e.sample, selected: e.scene.selection[0]?.name }; });
  const before = await cut();
  await shot('start');
  await page.evaluate(() => { const e = window.editor; const ball = e.scene.objects[0]; const m = [...ball.matrix]; m[12] -= 6; e.stack.drag(new Map([[ball.id, m]])); });
  await page.waitForFunction(() => document.querySelector('.editor-pace.on'), undefined, { timeout: 5000 });
  await page.evaluate(() => window.editor.stack.settled());
  const during = await cut();
  const pace = await page.textContent('.editor-pace');
  await shot('pace');
  await page.evaluate(() => window.editor.stack.drag());
  await page.evaluate(() => window.editor.stack.settled());
  const after = await cut();
  // The rest works on the cat alone.
  await page.evaluate(() => { const e = window.editor; const { modifiers, id, ...cat } = e.scene.objects[1]; e.scene.reset([cat], 1); e.setTool('select'); e.view.look('home', undefined, false); });
  await page.waitForTimeout(300);
  return expect(before.name === 'Cat' && before.selected === 'Ball' && before.sample && !before.error && before.cut !== before.own && during.sum !== before.sum && after.sum === before.sum && /^Boolean in [\d.]+ ms$/.test(pace), JSON.stringify({ before, during, after, pace }));
});

await step('starts with a sample', async () => expect((await state()).objects[0].name === 'Cat', 'no cat'));
await step('click on nothing deselects, click selects', async () => {
  await click(0.05, 0.9);
  const a = await state();
  await click(0.5, 0.65);
  const b = await state();
  return expect(a.selected === 0 && b.selected === 1, JSON.stringify([a.selected, b.selected]));
});
await step('G X 5 Enter moves by 5', async () => {
  await key('g'), await key('x'), await key('5');
  await shot('move');
  await key('Enter');
  const s = await state();
  return expect(Math.abs(s.objects[0].matrix[12] - 5) < 1e-6, s.objects[0].matrix[12]);
});
await step('undo and redo', async () => {
  await key('Control+z');
  const a = (await state()).objects[0].matrix[12];
  await key('Control+Shift+z');
  const b = (await state()).objects[0].matrix[12];
  await key('Control+z');
  return expect(a === 0 && Math.abs(b - 5) < 1e-6, `${a} ${b}`);
});
await step('R Z 90 rotates, S 2 scales, Escape cancels', async () => {
  for (const k of ['r', 'z', '9', '0', 'Enter', 's', '2', 'Enter']) await key(k);
  const m = (await state()).objects[0].matrix;
  await key('g');
  await move(0.2, 0.2);
  await key('Escape');
  const same = (await state()).objects[0].matrix.join() === m.join();
  await key('Control+z'), await key('Control+z');
  return expect(Math.abs(m[1] - 2) < 1e-6 && Math.abs(m[0]) < 1e-6 && same, `${m} ${same}`);
});
await step('the arrow of the gizmo moves along its axis', async () => {
  await page.click('.editor-tools [aria-label="Move"]');
  await page.waitForTimeout(100);
  const p = await page.evaluate(() => {
    const e = window.editor;
    const target = e.target().pivot;
    const c = e.view.project(target);
    const end = target.clone();
    end.x += e.view.unitsPerPixel(target) * 157;
    const t = e.view.project(end);
    const r = e.view.canvas.getBoundingClientRect();
    return { a: [c.x + r.left, c.y + r.top], b: [t.x + r.left, t.y + r.top] };
  });
  const on = (t) => [p.a[0] + (p.b[0] - p.a[0]) * t, p.a[1] + (p.b[1] - p.a[1]) * t];
  await page.mouse.move(...on(0.6));
  await page.mouse.down();
  await page.mouse.move(...on(1.6), { steps: 6 });
  await page.mouse.up();
  const m = (await state()).objects[0].matrix;
  await key('Control+z');
  return expect(m[12] > 1 && m[13] === 0 && m[14] === 0, m.slice(12).join());
});
await step('compass: a ball looks along its axis, a drag turns the view', async () => {
  const at = () => page.evaluate(() => { const v = window.editor.view; return v.camera.position.clone().sub(v.controls.target).normalize().toArray(); });
  const start = await at();
  const b = await page.locator('.compass').boundingBox();
  await page.mouse.move(b.x + b.width / 2, b.y + b.height - 4);
  await page.mouse.down();
  await page.mouse.move(b.x + b.width / 2 - 90, b.y + b.height + 20, { steps: 6 });
  await shot('compass-drag');
  await page.mouse.up();
  const turned = await at();
  await page.click('.compass [aria-label="View from the top"]');
  await page.waitForTimeout(700);
  const top = await at();
  await shot('compass-top');
  await page.evaluate(() => window.editor.view.look('home'));
  await page.waitForTimeout(700);
  return expect(Math.hypot(...start.map((v, k) => v - turned[k])) > 0.3 && top[2] > 0.999, JSON.stringify({ start, turned, top }));
});
await step('view drags have no end: middle, right and the compass lock the mouse, a right click does not', async () => {
  const camera = () => page.evaluate(() => { const v = window.editor.view; return [...v.camera.position.toArray(), ...v.controls.target.toArray()]; });
  const far = (a, b) => Math.hypot(...a.map((v, i) => v - b[i]));
  const start = await camera();
  const r = await page.locator('canvas').first().boundingBox();
  const ball = await page.locator('.compass').boundingBox();
  const out = {};
  for (const [name, button, x, y] of [['middle', 'middle', r.x + r.width * 0.3, r.y + r.height * 0.8], ['right', 'right', r.x + r.width * 0.3, r.y + r.height * 0.8], ['compass', 'left', ball.x + ball.width / 2, ball.y + ball.height / 2]]) {
    const before = await camera();
    await page.mouse.move(x, y);
    await page.mouse.down({ button });
    await page.mouse.move(x + 8, y, { steps: 2 });
    await page.waitForTimeout(150);
    await page.mouse.move(x + 60, y + 10, { steps: 8 });
    await page.waitForTimeout(80);
    const during = await page.evaluate(() => [getComputedStyle(document.body).cursor, !!document.pointerLockElement]);
    const moved = far(before, await camera());
    await page.mouse.up({ button });
    await page.waitForTimeout(150);
    const after = await page.evaluate(() => [getComputedStyle(document.body).cursor, !!document.pointerLockElement, document.querySelectorAll('.menu-item').length]);
    out[name] = { during, moved, after };
  }
  await page.mouse.click(r.x + r.width * 0.3, r.y + r.height * 0.8, { button: 'right' });
  await page.waitForTimeout(150);
  const click = await page.evaluate(() => [!!document.pointerLockElement, document.querySelectorAll('.menu-item').length]);
  await page.keyboard.press('Escape');
  await page.evaluate((c) => { const v = window.editor.view; v.camera.position.fromArray(c); v.controls.target.fromArray(c, 3); v.controls.update(); }, start);
  const good = Object.values(out).every((o) => o.during[0] === 'none' && (kind === 'webkit' || o.during[1]) && o.moved > 0.1 && o.after[0] !== 'none' && !o.after[1] && !o.after[2]);
  return expect(good && !click[0] && click[1] > 0, JSON.stringify({ out, click }));
});
await step('Shift D duplicates and follows the mouse', async () => {
  await move(0.5, 0.5);
  await key('Shift+D');
  await move(0.7, 0.5);
  await click(0.7, 0.5);
  const s = await state();
  await shot('duplicate');
  return expect(s.objects.length === 2 && s.objects[1].name === 'Cat 2' && s.objects[1].matrix[12] !== 0, JSON.stringify(s.objects.map((o) => [o.name, o.matrix[12]])));
});
await step('X deletes', async () => {
  await key('x');
  return expect((await state()).objects.length === 1, 'still there');
});
await step('adds every shape', async () => {
  await menu('File', 'New project');
  for (const s of ['Cube', 'Sphere', 'Cylinder', 'Cone', 'Torus', 'Capsule', 'Plane']) {
    await menu('Add', s);
    await page.waitForFunction((n) => window.editor.scene.objects.some((o) => o.name === n), s);
  }
  const s = await state();
  await key('Control+a');
  const all = (await state()).selected;
  await key('x');
  return expect(s.objects.length === 7 && all === 7 && !(await state()).objects.length, `${s.objects.length} ${all}`);
});
await step('Tab edits a cube; a click takes the whole square side', async () => {
  await menu('Add', 'Cube');
  await page.waitForFunction(() => window.editor.scene.objects.length === 1);
  await page.waitForTimeout(700);
  await page.click('.editor-tools [aria-label="Select"]');
  await page.locator('.editor-stage canvas').focus();
  await key('Tab');
  await key('3');
  await page.evaluate(() => window.editor.edit.none());
  const p = await page.evaluate(() => {
    const e = window.editor;
    const v = e.edit.middle().set(0, 0, 0);
    const box = e.boxAround(e.scene.objects);
    v.set((box.min[0] + box.max[0]) / 2, (box.min[1] + box.max[1]) / 2, box.max[2]);
    const q = e.view.project(v);
    const r = e.view.canvas.getBoundingClientRect();
    return [q.x + r.left, q.y + r.top];
  });
  await page.mouse.click(...p);
  const s = await state();
  await shot('edit-face');
  return expect(s.chosen === 2 && s.mode === 'face', JSON.stringify(s));
});
await step('E extrudes along the normal, undo is one step', async () => {
  const before = (await state()).objects[0].triangles;
  await key('e'), await key('5'), await key('Enter');
  const s = await state();
  const high = await page.evaluate(() => window.editor.boxAround(window.editor.scene.objects).max[2]);
  await shot('extrude');
  await key('Control+z');
  const back = (await state()).objects[0].triangles;
  await key('Control+Shift+z');
  return expect(s.objects[0].triangles === before + 8 && s.chosen === 2 && back === before && high > 20, `${before} ${s.objects[0].triangles} ${s.chosen} ${back} ${high}`);
});
await step('inset, cancelled and kept', async () => {
  await key('Escape');
  await page.locator('.editor-stage canvas').focus();
  await key('Tab');
  await page.evaluate(() => { const e = window.editor; e.edit.chosen = new Set([0, 1]); e.edit.show(); e.refresh(false); });
  const before = (await state()).objects[0].triangles;
  await key('i'), await key('.'), await key('5'), await key('Escape');
  const cancelled = await state();
  await key('i'), await key('.'), await key('5'), await key('Enter');
  const kept = await state();
  await shot('inset');
  return expect(cancelled.objects[0].triangles === before && cancelled.chosen === 2 && kept.objects[0].triangles === before + 8, `${before} ${JSON.stringify([cancelled, kept])}`);
});
await step('vertices and edges: all, invert, delete, open edges, fill', async () => {
  await key('1'), await key('a');
  const all = (await state()).chosen;
  await key('Control+i');
  const none = (await state()).chosen;
  await key('3');
  await page.evaluate(() => { const e = window.editor; e.edit.chosen = new Set([0, 1]); e.edit.show(); e.refresh(false); });
  const before = (await state()).objects[0].triangles;
  await key('x');
  const cut = (await state()).objects[0].triangles;
  await page.click('.tool-grid button:has-text("Open edges")');
  const rim = await state();
  await shot('open-edges');
  await key('Shift+F');
  const filled = await state();
  return expect(all > 8 && none === 0 && cut === before - 2 && rim.chosen === 4 && rim.mode === 'edge' && filled.objects[0].triangles === before, `${all} ${none} ${before} ${cut} ${rim.chosen} ${filled.objects[0].triangles} ${filled.status}`);
});
await step('soft edit pulls a neighbourhood along', async () => {
  await key('Escape');
  await menu('File', 'New project');
  await menu('Add', 'Sphere');
  await page.waitForFunction(() => window.editor.scene.objects.length === 1);
  await page.waitForTimeout(700);
  await page.locator('.editor-stage canvas').focus();
  await key('Tab'), await key('1');
  await page.click('.edit-soft .toggle');
  await page.evaluate(() => { const e = window.editor; const p = e.edit.topology.mesh.positions; let top = 0; for (let v = 0; v < p.length / 3; v++) if (p[v * 3 + 2] > p[top * 3 + 2]) top = v; e.edit.chosen = new Set([top]); e.edit.show(); e.refresh(false); });
  const old = await page.evaluate(() => [...window.editor.scene.objects[0].mesh.positions]);
  await key('g'), await key('z'), await key('3');
  await shot('soft');
  await key('Enter');
  const moved = await page.evaluate((o) => { const p = window.editor.scene.objects[0].mesh.positions; let n = 0; for (let i = 2; i < p.length; i += 3) if (p[i] !== o[i]) n++; return n; }, old);
  return expect(moved > 5 && moved < old.length / 3, `${moved} of ${old.length / 3}`);
});
await step('separate makes two objects', async () => {
  await key('3');
  await page.evaluate(() => { const e = window.editor; e.edit.chosen = new Set([0, 1, 2, 3]); e.edit.show(); e.refresh(false); });
  await key('p');
  const s = await state();
  return expect(s.objects.length === 2 && s.objects[1].triangles === 4, JSON.stringify(s.objects.map((o) => o.triangles)));
});

// ------------------------------------------------------------ every operation
await menu('File', 'New project');
await menu('Add', 'A sample');
await page.click('.sample-grid button:has-text("Duck")');
await page.waitForFunction(() => window.editor.scene.objects.length === 1);
await menu('Add', 'Sphere');
await page.waitForFunction(() => window.editor.scene.objects.length === 2);
// The sphere into the duck, slightly turned: the operations work on what the view shows.
await page.evaluate(() => { const e = window.editor; const [duck, ball] = e.scene.objects; const b = e.boxAround([duck]); const m = [...ball.matrix]; for (let k = 0; k < 3; k++) m[12 + k] = (b.min[k] + b.max[k]) / 2 + (k === 2 ? b.max[2] * 0.2 : 0); e.scene.update('Move', new Map([[ball.id, { matrix: m }]])); });
await page.waitForTimeout(600);
const ids = await page.evaluate(() => { const e = window.editor; e.scene.select([e.scene.objects[0].id]); return [...document.querySelectorAll('[data-op]')].map((b) => b.dataset.op); });
const shows = ['check', 'curvature', 'compare', 'slice'];
const kept = ['repair', 'watertight', 'simplify', 'remesh', 'subdivide', 'smooth', 'offset', 'hollow', 'boolean', 'hull', 'minkowski'];
for (const id of ids.filter((x) => kept.includes(x))) {
  await step(`modifier: ${id}, applied, undone`, async () => {
    await pick(0);
    const before = [await state(), await shown()];
    await modify(id);
    await shot(`modifier-${id}`);
    const with_ = [await state(), await shown()];
    await card(id, 'Apply');
    const after = [await state(), await shown()];
    await page.locator('.editor-stage canvas').focus();
    await key('Control+z'), await key('Control+z');
    await settled();
    const back = [await state(), await shown()];
    const base = with_[0].objects[0].triangles === before[0].objects[0].triangles && with_[0].objects[0].sum === before[0].objects[0].sum;
    const changed = with_[1][0].sum !== before[1][0].sum;
    const same = after[0].objects[0].sum === with_[1][0].sum && !after[0].objects[0].modifiers.length && after[0].objects.length === (id === 'boolean' ? 1 : 2);
    const undone = JSON.stringify([back[0].objects, back[1]]) === JSON.stringify([before[0].objects, before[1]]);
    return expect(!with_[1][0].errors.length && base && (changed || ['repair', 'watertight'].includes(id)) && same && undone, JSON.stringify({ errors: with_[1][0].errors, base, changed, same, undone, status: after[0].status }));
  });
}
await tab('tools');
// Units has its own step below: with nothing changed there is nothing to apply.
for (const id of ids.filter((x) => !kept.includes(x) && x !== 'units')) {
  await step(`operation: ${id}`, async () => {
    const before = await state();
    await page.evaluate(() => { const e = window.editor; e.scene.select([e.scene.objects[0].id]); });
    await page.click(`[data-op="${id}"]`);
    if (id !== 'align') await page.waitForFunction(() => window.editor.op?.outcome && !window.editor.op.busy, undefined, { timeout: 25_000 }).catch(() => {});
    await page.waitForTimeout(150);
    await shot(`op-${id}`);
    const line = await page.textContent('.op-status');
    if (id !== 'align' && !(await page.evaluate(() => !!window.editor.op?.outcome))) return `no result: ${line}`;
    if (shows.includes(id)) {
      await page.click('.op-foot .button');
      const s = await state();
      return expect(!s.op && s.objects.length === before.objects.length, 'did not close');
    }
    if (id === 'separate' && (await page.isDisabled('#op-apply'))) {
      // One connected part: nothing to do, and it says so.
      await page.click('.op-foot .button--line');
      return expect(line.includes('one connected part'), line);
    }
    await page.click('#op-apply');
    await page.waitForFunction(() => !window.editor.op, undefined, { timeout: 25_000 });
    const s = await state();
    const changed = JSON.stringify(s.objects) !== JSON.stringify(before.objects);
    await page.locator('.editor-stage canvas').focus();
    await key('Control+z');
    const back = await state();
    return expect((changed || ['repair', 'watertight'].includes(id)) && JSON.stringify(back.objects) === JSON.stringify(before.objects), `changed ${changed}, undone ${JSON.stringify(back.objects) === JSON.stringify(before.objects)}: ${s.status}`);
  });
}

// ------------------------------------------------------------------- the rest
await step('undo while an operation is opening', async () => {
  await menu('Add', 'Cube');
  await page.waitForFunction(() => window.editor.scene.objects.length === 3);
  const open = await page.evaluate(async () => {
    document.querySelector('[data-op="subdivide"]').click();
    window.editor.undo();
    await new Promise((r) => setTimeout(r, 700));
    return !!window.editor.op;
  });
  const s = await state();
  return expect(!open && s.objects.length === 2 && !s.objects.some((o) => o.modifiers.length), `panel open: ${open}`);
});
await step('two operations asked for at once: the last one opens', async () => {
  await page.evaluate(() => {
    const e = window.editor;
    e.scene.select([e.scene.objects[1].id]);
    for (const id of ['segment', 'split']) void e.openOp(id);
  });
  await page.waitForFunction(() => window.editor.op?.outcome && !window.editor.op.busy);
  const { op } = await state();
  const extra = await page.evaluate(() => window.editor.view.items?.size ?? 0);
  await page.click('.op-foot .button--line');
  return expect(op === 'split', `${op} ${extra}`);
});
await step('split closes a sphere at its exact middle', async () => {
  await tab('tools');
  await page.click('[data-op="split"]');
  await page.waitForFunction(() => window.editor.op?.outcome && !window.editor.op.busy);
  await page.click('#op-apply');
  await page.waitForFunction(() => !window.editor.op);
  await tab('object');
  await page.waitForFunction(() => document.querySelector('.object-panel')?.textContent.includes('Watertight'));
  const text = await page.textContent('.object-panel');
  const n = (await state()).objects.length;
  await page.locator('.editor-stage canvas').focus();
  await key('Control+z');
  return expect(n === 3 && text.includes('WatertightYes'), `${n} ${text}`);
});
await step('the panel is wider after a drag, keeps its width, and goes back', async () => {
  const width = () => page.evaluate(() => [document.querySelector('.editor-side').offsetWidth, document.querySelector('.editor-stage canvas').clientWidth, document.querySelector('.editor-stage').clientWidth]);
  const drag = async (dx) => {
    const [w] = await width();
    const x = 1440 - w;
    await page.mouse.move(x, 500);
    await page.mouse.down();
    await page.mouse.move(x + dx / 2, 510);
    await page.mouse.move(x + dx, 520);
    await page.mouse.up();
    return width();
  };
  const start = await width();
  const wide = await drag(-200);
  await tab('tools');
  await shot('wide-panel');
  const most = await drag(-700);
  const least = await drag(620);
  await shot('slim-panel');
  await page.focus('.editor-sizer');
  for (let i = 0; i < 2; i++) await key('ArrowLeft');
  const [keys] = await width();
  const kept = await page.evaluate(() => localStorage.getItem('crater-side'));
  await page.dblclick('.editor-sizer');
  const [end] = await width();
  return expect(start[0] === 300 && wide[0] === 500 && wide[1] === wide[2] && wide[2] === start[2] - 200 && most[0] === 640 && least[0] === 280 && keys === 320 && kept === '320' && end === 300, JSON.stringify([start, wide, most, least, keys, kept, end]));
});
await step('turning the view and coming back is no click', async () => {
  await page.click('.editor-tools [aria-label="Select"]');
  await page.evaluate(() => { const e = window.editor; e.scene.select([e.scene.objects[0].id]); });
  await move(0.04, 0.9);
  await page.mouse.down();
  await move(0.2, 0.8);
  await move(0.04, 0.9);
  await page.mouse.up();
  return expect((await state()).selected === 1, 'deselected');
});
await step('transform fields: typed, with Tab, arrow keys, proportions', async () => {
  await pick(1);
  await page.fill('[aria-label="Position X"]', '12.5');
  await key('Tab');
  const next = await page.evaluate(() => document.activeElement.getAttribute('aria-label'));
  await page.fill('[aria-label="Rotation Z"]', '45');
  await key('Enter');
  const m = (await state()).objects[1].matrix;
  const z = await page.inputValue('[aria-label="Rotation Z"]');
  const steps = await page.evaluate(() => window.editor.scene.history.length);
  await page.focus('[aria-label="Rotation Z"]');
  for (let i = 0; i < 5; i++) await key('ArrowUp');
  const arrows = [await page.inputValue('[aria-label="Rotation Z"]'), (await page.evaluate(() => window.editor.scene.history.length)) - steps];
  await page.fill('[aria-label="Scale Y"]', '2');
  await key('Enter');
  const all = await page.evaluate(() => ['X', 'Y', 'Z'].map((a) => document.querySelector(`[aria-label="Scale ${a}"]`).value).join());
  await page.click('.numbers [aria-label="Keep the proportions"]');
  await page.fill('[aria-label="Scale Y"]', '3');
  await key('Enter');
  const one = await page.evaluate(() => ['X', 'Y', 'Z'].map((a) => document.querySelector(`[aria-label="Scale ${a}"]`).value).join());
  await page.click('.numbers [aria-label="Keep the proportions"]');
  await shot('numbers');
  await page.locator('.editor-stage canvas').focus();
  for (let i = 0; i < 3; i++) await key('Control+z');
  return expect(m[12] === 12.5 && next === 'Position Y' && Math.abs(m[0] - Math.SQRT1_2) < 1e-6 && z === '45' && arrows.join() === '50,1' && all === '2,2,2' && one === '2,3,2', JSON.stringify({ m, next, z, arrows, all, one }));
});
await step('transform fields follow a drag', async () => {
  await key('g'), await key('y'), await key('7');
  const during = await page.inputValue('[aria-label="Position Y"]');
  await key('Escape');
  const after = await page.inputValue('[aria-label="Position Y"]');
  return expect(during !== after && Math.abs(Number(during) - Number(after) - 7) < 0.01, `${during} ${after}`);
});
await step('number fields: dragged by the mouse, one step back, Escape, a click types', async () => {
  await pick(1);
  // Playwright's artificial mouse jumps in Firefox while it is locked, a real one does not.
  if (kind === 'firefox') await page.evaluate(() => (Element.prototype.requestPointerLock = undefined));
  const field = (label) => page.locator(`[aria-label="${label}"]`);
  const value = async (label) => Number(await page.inputValue(`[aria-label="${label}"]`));
  const history = () => page.evaluate(() => window.editor.scene.history.length);
  const drag = async (label, dx, { end = true, hold } = {}) => {
    const r = await field(label).boundingBox();
    const [x, y] = [r.x + r.width / 2, r.y + r.height / 2];
    await page.mouse.move(x, y);
    await page.mouse.down();
    if (hold) await page.keyboard.down(hold);
    await page.mouse.move(x + 4 * Math.sign(dx), y);
    await page.waitForTimeout(150);
    await page.mouse.move(x + 4 * Math.sign(dx) + dx, y, { steps: 10 });
    await page.waitForTimeout(80);
    if (end) await page.mouse.up();
    if (hold) await page.keyboard.up(hold);
  };
  const at = await value('Rotation Z');
  const near = (a, b) => Math.abs(a - b) <= 3;
  await drag('Rotation Z', -60, { end: false });
  const during = { value: await value('Rotation Z'), cursor: await page.evaluate(() => getComputedStyle(document.body).cursor), locked: await page.evaluate(() => !!document.pointerLockElement) };
  await page.mouse.up();
  const turned = await value('Rotation Z');
  const after = await page.evaluate(() => [getComputedStyle(document.body).cursor, !!document.pointerLockElement, document.activeElement.tagName]);
  await key('Control+z');
  const undone = await value('Rotation Z');
  // Past 90 degrees around Y the other two stay as they are.
  await drag('Rotation Y', -240);
  const over = [await value('Rotation X'), await value('Rotation Y'), await value('Rotation Z')];
  await key('Control+z');
  // Let go at once: the mouse comes back all the same.
  const r = await field('Rotation X').boundingBox();
  await page.mouse.move(r.x + 20, r.y + 9);
  await page.mouse.down();
  await page.mouse.move(r.x + 40, r.y + 9, { steps: 2 });
  await page.mouse.up();
  await page.waitForTimeout(400);
  const free = await page.evaluate(() => !document.pointerLockElement && getComputedStyle(document.body).cursor !== 'none');
  await page.evaluate((x) => { const e = window.editor; if (Number(document.querySelector('[aria-label="Rotation X"]').value) !== x) e.scene.undo(); }, over[0]);
  // Far to the left a scale stops before zero.
  const scale = await value('Scale X');
  await drag('Scale X', -700);
  const least = await value('Scale X');
  await key('Control+z');
  // Escape takes it back.
  const x = await value('Position X');
  const kept = await history();
  await drag('Position X', 50, { end: false });
  const moved = await value('Position X');
  await key('Escape');
  await page.mouse.up();
  await page.waitForTimeout(100);
  const escaped = [await value('Position X'), (await history()) - kept, (await state()).selected];
  await field('Position X').click();
  await page.waitForTimeout(50);
  const typing = await page.evaluate(() => [document.activeElement.getAttribute('aria-label'), getSelection().toString().length > 0 || document.activeElement.selectionEnd > document.activeElement.selectionStart]);
  await key('Escape');
  return expect(near(during.value, at - 30) && during.cursor === 'none' && turned === during.value && after[0] !== 'none' && !after[1] && undone === at && near(over[1], -120) && over[0] === 0 && over[2] === at && least > 0 && least < scale && moved !== x && escaped[0] === x && !escaped[1] && escaped[2] === 1 && free && typing[0] === 'Position X' && typing[1], JSON.stringify({ at, during, turned, after, undone, over, scale, least, x, moved, escaped, free, typing }));
});
await step('origin to the middle: the numbers change, the model stays', async () => {
  const before = await page.evaluate(() => { const e = window.editor; e.scene.update('Move', new Map([[e.scene.objects[1].id, { mesh: { positions: e.scene.objects[1].mesh.positions.map((v) => v + 100), indices: e.scene.objects[1].mesh.indices } }]])); return e.boxAround([e.scene.objects[1]]); });
  await page.click('.numbers [aria-label="Origin and reset"]');
  await page.click('.menu-item:has-text("Origin to the middle")');
  const after = await page.evaluate(() => { const e = window.editor; return e.boxAround([e.scene.objects[1]]); });
  const middle = await page.evaluate(() => ['X', 'Y', 'Z'].map((a) => Number(document.querySelector(`[aria-label="Position ${a}"]`).value)));
  await page.locator('.editor-stage canvas').focus();
  await key('Control+z'), await key('Control+z');
  const near = (a, b, e) => a.every((v, k) => Math.abs(v - b[k]) < e);
  return expect(near(before.min, after.min, 1e-3) && near(before.max, after.max, 1e-3) && near(middle, after.min.map((v, k) => (v + after.max[k]) / 2), 1e-2), JSON.stringify({ before, after, middle }));
});

// ----------------------------------------------------------------- modifiers
/** A cube with a cylinder through its top. */
const cutCube = async () => {
  await menu('File', 'New project');
  for (const s of ['Cube', 'Cylinder']) {
    await menu('Add', s);
    await page.waitForFunction((n) => window.editor.scene.objects.some((o) => o.name === n), s);
  }
  await page.evaluate(() => { const e = window.editor; const [a, b] = e.scene.objects; const m = [...a.matrix]; m[0] = m[5] = 0.5; m[14] += 6; e.scene.update('Move', new Map([[b.id, { matrix: m }]])); });
  await modify('boolean');
};
await step('Boolean stays editable: moving the tool cuts anew, also during the move', async () => {
  await cutCube();
  const a = await shown();
  await shot('modifier-cut');
  await pick(1);
  await page.locator('.editor-stage canvas').focus();
  await key('g'), await key('x'), await key('4');
  await settled();
  const during = await shown();
  await key('Escape');
  await settled();
  const cancelled = await shown();
  await key('g'), await key('x'), await key('4'), await key('Enter');
  await settled();
  const moved = await shown();
  return expect(!a[0].errors.length && during[0].sum !== a[0].sum && cancelled[0].sum === a[0].sum && moved[0].sum === during[0].sum, JSON.stringify([a, during, cancelled, moved].map((x) => x[0])));
});
await step('a tool that is turned, stretched or mirrored cuts like the same shape made there', async () => {
  const out = await page.evaluate(async () => {
    const e = window.editor;
    const volume = ({ positions: p, indices: x }) => { let v = 0; for (let i = 0; i < x.length; i += 3) { const [a, b, c] = [x[i] * 3, x[i + 1] * 3, x[i + 2] * 3]; v += p[a] * (p[b + 1] * p[c + 2] - p[b + 2] * p[c + 1]) - p[a + 1] * (p[b] * p[c + 2] - p[b + 2] * p[c]) + p[a + 2] * (p[b] * p[c + 1] - p[b + 1] * p[c]); } return v / 6; };
    const [cube, tool] = e.scene.objects;
    const old = { matrix: tool.matrix, mesh: tool.mesh };
    const [c, s] = [Math.cos(0.5), Math.sin(0.5)];
    const at = tool.matrix.slice(12, 15);
    const rows = [];
    for (const [x, y, z] of [[1, 1, 1], [1.4, 0.8, 1], [-1.2, 0.9, 1.1], [1.3, 1.3, 1.3]]) {
      const m = [c * x, s * x, 0, 0, -s * y, c * y, 0, 0, 0, 0, z, 0, ...at, 1];
      e.scene.update('Check', new Map([[tool.id, { matrix: m, mesh: old.mesh }]]));
      await e.stack.settled();
      const placed = volume(e.stack.mesh(e.scene.get(cube.id)));
      const error = e.stack.step(e.scene.get(cube.id), e.scene.get(cube.id).modifiers[0])?.error;
      const positions = old.mesh.positions.slice();
      for (let i = 0; i < positions.length; i += 3) { const [a, b, d] = [positions[i], positions[i + 1], positions[i + 2]]; for (let k = 0; k < 3; k++) positions[i + k] = m[k] * a + m[4 + k] * b + m[8 + k] * d + m[12 + k]; }
      const indices = old.mesh.indices.slice();
      if (x * y * z < 0) for (let i = 0; i < indices.length; i += 3) [indices[i + 1], indices[i + 2]] = [indices[i + 2], indices[i + 1]];
      e.scene.update('Check', new Map([[tool.id, { matrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], mesh: { positions, indices } }]]));
      await e.stack.settled();
      rows.push({ error, placed, made: volume(e.stack.mesh(e.scene.get(cube.id))), whole: volume(cube.mesh) });
    }
    e.scene.update('Check', new Map([[tool.id, old]]));
    await e.stack.settled();
    return rows;
  });
  return expect(out.every((r) => !r.error && r.placed < r.whole * 0.999 && Math.abs(r.placed - r.made) < r.whole * 1e-5), JSON.stringify(out));
});
await step('a tool object says what it cuts, and leads there', async () => {
  await cutCube();
  await pick(1);
  await page.locator('.panel-tabs [data-tab="tools"]').click();
  const line = page.locator('.panel-uses button');
  const said = (await line.textContent()).trim();
  await line.click();
  const now = await page.evaluate(() => { const e = window.editor; return [e.scene.active.name, !!document.activeElement.closest('[data-modifier="boolean"]'), document.querySelectorAll('.panel-uses button').length]; });
  return expect(said === 'Cuts Cube' && now.join() === 'Cube,true,0', JSON.stringify([said, now]));
});
await step('the tool dragged by its arrow: every drop shows the cut where it now is', async () => {
  await cutCube();
  await pick(1);
  await page.locator('.editor-tools [aria-label="Move"]').click();
  const bad = [];
  for (const by of [-9, 5, -4, 14, -12]) {
    const [from, to] = await page.evaluate((by) => {
      const e = window.editor, m = e.scene.active.matrix, r = e.view.canvas.getBoundingClientRect();
      const at = (x) => { const v = e.view.camera.position.clone().set(m[12] + x, m[13], m[14]).project(e.view.camera); return [r.x + ((v.x + 1) / 2) * r.width, r.y + ((1 - v.y) / 2) * r.height]; };
      const [a, b, c] = [at(0), at(1), at(by)], l = Math.hypot(b[0] - a[0], b[1] - a[1]);
      const grip = [a[0] + ((b[0] - a[0]) / l) * 95, a[1] + ((b[1] - a[1]) / l) * 95];
      return [grip, [grip[0] + c[0] - a[0], grip[1] + c[1] - a[1]]];
    }, by);
    const before = await page.evaluate(() => window.editor.scene.active.matrix[12]);
    await page.mouse.move(...from), await page.waitForTimeout(60), await page.mouse.down();
    for (let k = 1; k <= 8; k++) await page.mouse.move(from[0] + ((to[0] - from[0]) * k) / 8, from[1] + ((to[1] - from[1]) * k) / 8), await page.waitForTimeout(15);
    await page.mouse.up(), await settled();
    const [x, right] = await page.evaluate(() => { const e = window.editor, o = e.scene.objects[0]; return [e.scene.active.matrix[12], e.stack.mesh(o) === e.stack.walk(o, e.scene.objects).result?.mesh && e.items.get(o.id).mesh === e.stack.view(o)]; });
    if (!right || Math.abs(x - before - by) > Math.abs(by) / 2) bad.push([by, x - before, right]);
  }
  return expect(!bad.length, JSON.stringify(bad));
});
await step('moving the model and its tool together calculates nothing', async () => {
  const same = await page.evaluate(async () => {
    const e = window.editor;
    const mesh = e.stack.mesh(e.scene.objects[0]);
    e.scene.update('Move', new Map(e.scene.objects.map((o) => { const m = [...o.matrix]; m[12] += 3; m[13] -= 1; return [o.id, { matrix: m }]; })));
    const at = e.stack.mesh(e.scene.objects[0]) === mesh && !e.stack.running;
    await e.stack.settled();
    return at;
  });
  return expect(same, 'calculated again');
});
await step('order: dragged with the mouse, moved with the keys, undone', async () => {
  await pick(0);
  await modify('smooth'), await modify('hull');
  const order = async () => (await state()).objects[0].modifiers.map((m) => m.op).join();
  const a = [await order(), await shown()];
  const grip = async (op) => { const b = await page.locator(`[data-modifier="${op}"] .modifier-grip`).boundingBox(); return [b.x + b.width / 2, b.y + b.height / 2]; };
  await page.locator('[data-modifier="hull"]').scrollIntoViewIfNeeded();
  await page.mouse.move(...(await grip('hull')));
  await page.mouse.down();
  const [x, y] = await grip('boolean');
  await page.mouse.move(x, y + 20, { steps: 4 });
  await shot('modifier-drag');
  await page.mouse.move(x, y - 6, { steps: 3 });
  await page.mouse.up();
  await settled();
  const b = [await order(), await shown()];
  await page.focus('[data-modifier="hull"] .modifier-grip');
  await key('ArrowDown');
  await settled();
  const c = await order();
  await key('Control+z'), await key('Control+z');
  const d = [await order(), await shown()];
  return expect(a[0] === 'boolean,smooth,hull' && b[0] === 'hull,boolean,smooth' && c === 'boolean,hull,smooth' && d[0] === a[0] && b[1][0].sum !== a[1][0].sum && d[1][0].sum === a[1][0].sum, JSON.stringify([a[0], b[0], c, d[0]]));
});
await step('order: Escape during a drag leaves it as it was', async () => {
  const b = await page.locator('[data-modifier="hull"] .modifier-grip').boundingBox();
  await page.mouse.move(b.x + 10, b.y + 10);
  await page.mouse.down();
  await page.mouse.move(b.x + 10, b.y - 120, { steps: 3 });
  await key('Escape');
  await page.mouse.up();
  return expect((await state()).objects[0].modifiers.map((m) => m.op).join() === 'boolean,smooth,hull', 'moved');
});
await step('switched off, on, removed', async () => {
  const a = (await shown())[0].sum;
  await page.click('[data-modifier="hull"] [aria-label="Switch off"]');
  await settled();
  const off = (await shown())[0].sum;
  await page.click('[data-modifier="hull"] [aria-label="Switch on"]');
  await settled();
  const on = (await shown())[0].sum;
  await card('hull', 'Remove');
  const s = await state();
  return expect(off !== a && on === a && (await shown())[0].sum === off && s.objects[0].modifiers.length === 2, `${a} ${off} ${on}`);
});
await step('cards, transform and tool groups fold; a new modifier folds the others', async () => {
  const open = () => page.evaluate(() => [...document.querySelectorAll('.modifier-name')].map((b) => b.getAttribute('aria-expanded')).join());
  const a = await open();
  await page.click('[data-modifier="smooth"] .modifier-name');
  const b = await open();
  const seen = await page.isVisible('[data-modifier="smooth"] input[type=range]');
  await page.click('.numbers .fold');
  const numbers = await page.isVisible('[aria-label="Position X"]');
  await page.click('.numbers .fold');
  await tab('tools');
  await page.click('.tool-list .fold >> nth=0');
  const [closed] = [await page.isVisible('[data-op="repair"]')];
  await shot('folded');
  await page.click('.tool-list .fold >> nth=0');
  await tab('modifiers');
  return expect(a === 'false,false' && b === 'false,true' && seen && !numbers && !closed && (await page.isVisible('[aria-label="Position X"]')), JSON.stringify({ a, b, seen, numbers, closed }));
});
await step('a slider: live, one step back, and never replaced under the pointer', async () => {
  await page.locator('[data-modifier="smooth"] input[type=range]').scrollIntoViewIfNeeded();
  const steps = await page.evaluate(() => (window.slider = document.querySelector('[data-modifier="smooth"] input[type=range]'), window.editor.scene.history.length));
  const before = (await state()).objects[0].modifiers[1].values.iterations;
  const b = await page.locator('[data-modifier="smooth"] input[type=range]').boundingBox();
  await page.mouse.move(b.x + b.width * 0.12, b.y + b.height / 2);
  await page.mouse.down();
  for (let i = 1; i <= 8; i++) await page.mouse.move(b.x + b.width * (0.12 + i * 0.08), b.y + b.height / 2), await page.waitForTimeout(40);
  await page.mouse.up();
  await settled();
  const after = (await state()).objects[0].modifiers[1].values.iterations;
  const [same, more] = await page.evaluate((n) => [window.slider === document.querySelector('[data-modifier="smooth"] input[type=range]'), window.editor.scene.history.length - n], steps);
  await page.locator('.editor-stage canvas').focus();
  await key('Control+z');
  await settled();
  const back = (await state()).objects[0].modifiers[1].values.iterations;
  return expect(after > before + 10 && same && more === 1 && back === before, JSON.stringify({ before, after, same, more, back }));
});
await step('edit mode shows the plain mesh and brings the modifiers back', async () => {
  const now = () => page.evaluate(() => { const e = window.editor; return e.items.get(e.scene.objects[0].id).mesh === e.scene.objects[0].mesh; });
  const before = await now();
  await page.locator('.editor-stage canvas').focus();
  await key('Tab');
  const during = await now();
  await key('Tab');
  return expect(!before && during && !(await now()), `${before} ${during}`);
});
await step('the tool is gone: the card says so, undo brings it back', async () => {
  await pick(1);
  await key('x');
  await settled();
  await pick(0);
  const text = await page.textContent('[data-modifier="boolean"] .modifier-status');
  await page.locator('.editor-stage canvas').focus();
  await key('Control+z');
  await settled();
  return expect(text.includes('Choose a second object') && !(await shown())[0].errors.length, text);
});
await step('two objects cannot cut each other', async () => {
  await pick(1);
  await tab('modifiers');
  const n = await page.evaluate(() => { const e = window.editor; return e.modifiers.host.partners(e.scene.objects[1]).length; });
  await pick(0);
  await card('boolean', 'Swap');
  const s = await state();
  const names = [s.objects[0].modifiers.map((m) => m.op).join(), s.objects[1].modifiers.map((m) => `${m.op}${m.target}`).join()];
  await key('Control+z');
  return expect(n === 0 && names[0] === 'smooth' && names[1] === 'boolean0', `${n} ${names}`);
});
await step('copies of a model and its tool belong together', async () => {
  await pick(0, 1);
  await page.locator('.editor-stage canvas').focus();
  await key('Shift+D'), await key('x'), await key('4'), await key('0'), await key('Enter');
  await settled();
  const s = await state();
  const v = await shown();
  await key('Control+z');
  if ((await state()).objects.length > 2) await key('Control+z');
  return expect(s.objects.length === 4 && s.objects[2].modifiers[0].target === 3 && v[2].triangles === v[0].triangles, JSON.stringify(s.objects.map((o) => o.modifiers)));
});
await step('an open model: the card offers the repair and puts it first', async () => {
  await menu('File', 'New project');
  await menu('Add', 'A sample');
  await page.click('.sample-grid button:has-text("Horse")');
  await page.waitForFunction(() => window.editor.scene.objects.length === 1);
  await page.evaluate(() => { const e = window.editor; e.scene.select([e.scene.objects[0].id]); });
  await modify('hollow');
  const text = await page.textContent('[data-modifier="hollow"] .modifier-status');
  await shot('modifier-open');
  await page.click('[data-modifier="hollow"] .tool-link');
  await settled();
  const s = await state();
  return expect(text.includes('not watertight') && s.objects[0].modifiers.map((m) => m.op).join() === 'watertight,hollow' && !(await shown())[0].errors.length, `${text} ${JSON.stringify(s.objects[0].modifiers)} ${JSON.stringify(await shown())}`);
});
await step('units and origin: the tool and the wall thickness come along', async () => {
  await cutCube();
  await modify('offset');
  const before = await shown();
  const d = (await state()).objects[0].modifiers[1].values.distance;
  await tab('tools');
  await page.click('[data-op="units"]');
  await page.waitForFunction(() => window.editor.op?.outcome && !window.editor.op.busy);
  await page.click('.tool-settings .control:first-child [data-v="in"]');
  await page.waitForFunction(() => window.editor.op?.outcome?.place?.factor === 25.4 && !window.editor.op.busy);
  await shot('units');
  await page.click('#op-apply');
  await settled();
  const after = await shown();
  const s = await state();
  await page.locator('.editor-stage canvas').focus();
  await key('Control+z');
  await settled();
  const undone = JSON.stringify(await shown()) === JSON.stringify(before);
  const grown = after[0].size.every((v, k) => Math.abs(v / before[0].size[k] - 25.4) < 0.01) && after[1].size.every((v, k) => Math.abs(v / before[1].size[k] - 25.4) < 0.01);
  return expect(grown && undone && Math.abs(after[0].min[2]) < 1e-3 && Math.abs(s.objects[0].modifiers[1].values.distance - d * 25.4) < 1e-6 && Math.abs(s.objects[0].matrix[0] - 1) < 1e-9 && !after[0].errors.length, JSON.stringify({ before, after, undone, m: s.objects[0].modifiers }));
});
await step('units and origin: arrows, typed numbers, and a picture that stays', async () => {
  const read = () => page.evaluate(() => [...document.querySelectorAll('.tool-settings .fields input')].map((i) => Number(i.value)));
  const type = async (n, v) => {
    await page.locator('.tool-settings .fields input').nth(n).fill(String(v));
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => !window.editor.op.busy);
  };
  await page.click('[data-op="units"]');
  await page.waitForFunction(() => window.editor.op?.outcome && !window.editor.op.busy);
  const size = (await read()).slice(0, 3);
  // Twice as wide, then the origin 7 to the side, then an arrow by the mouse.
  await type(0, size[0] * 2);
  const twice = await read();
  await type(4, 7);
  const typed = await read();
  const p = await page.evaluate(() => {
    const { view, zero } = window.editor;
    const at = zero.at.position.clone();
    const c = view.project(at);
    at.x += view.unitsPerPixel(at) * 157;
    const t = view.project(at);
    const r = view.canvas.getBoundingClientRect();
    return { a: [c.x + r.left, c.y + r.top], b: [t.x + r.left, t.y + r.top] };
  });
  const on = (t) => [p.a[0] + (p.b[0] - p.a[0]) * t, p.a[1] + (p.b[1] - p.a[1]) * t];
  await page.mouse.move(...on(0.6));
  await page.mouse.down();
  await page.mouse.move(...on(1.2), { steps: 6 });
  await page.mouse.up();
  await page.waitForFunction(() => !window.editor.op.busy);
  const dragged = await read();
  const chosen = await page.getAttribute('.tool-settings [data-v="custom"]', 'aria-checked');
  await shot('units-origin');
  // One corner of the box, in pixels: the same before and after.
  const seen = () => page.evaluate(() => {
    const { view, items, scene } = window.editor;
    const g = items.get(scene.active.id).group;
    g.updateWorldMatrix(true, true);
    const box = items.get(scene.active.id).surface.geometry.boundingSphere.center.clone().applyMatrix4(g.matrixWorld);
    const q = view.project(box);
    return [q.x, q.y];
  });
  const a = await seen();
  const low = (await shown())[0];
  await page.click('#op-apply');
  await settled();
  await page.waitForTimeout(100);
  const b = await seen();
  const after = (await shown())[0];
  await page.locator('.editor-stage canvas').focus();
  await key('Control+z');
  await settled();
  const back = (await shown())[0];
  const near = (x, y, e = 0.02) => Math.abs(x - y) < e * Math.max(1, Math.abs(y));
  return expect(
    near(twice[1], size[1] * 2) && near(twice[3], 2) && typed[4] === 7 && near(typed[5], twice[5]) && dragged[4] > 7.5 && dragged[5] === typed[5] && chosen === 'true' &&
      Math.hypot(a[0] - b[0], a[1] - b[1]) < 1.5 && after.size.every((v, k) => near(v, low.size[k] * 2)) && near(after.min[0], low.min[0] * 2 - dragged[4]) && near(back.size[0], low.size[0]),
    JSON.stringify({ size, twice, typed, dragged, chosen, a, b, low, after, back }),
  );
});
await step('the grid says how long it is, in the unit of the project', async () => {
  const text = () => page.evaluate(() => { const { view } = window.editor; view.draw(); return [document.querySelector('.grid-size').textContent, view.gridSize, view.scale.group.children.filter((s) => s.visible).length]; });
  const unit = async (label) => { await page.click('.editor-status .grid-size'); await page.click(`.menu-item >> text="${label}"`); await page.waitForTimeout(80); };
  const mm = await text();
  await unit('Metres');
  const m = await text();
  await unit('Inches');
  const inch = await text();
  await unit('Millimetres');
  const long = (n) => (n >= 1000 ? `${n / 1000} m` : n >= 10 ? `${n / 10} cm` : `${n} mm`);
  return expect(mm[0] === `Grid ${long(mm[1])}` && m[0] === `Grid ${m[1] >= 1000 ? `${m[1] / 1000} km` : m[1] >= 1 ? `${m[1]} m` : `${m[1] * 100} cm`}` && inch[0] === `Grid ${inch[1]} in` && mm[2] > 2, JSON.stringify([mm, m, inch]));
});
await step('export leaves the cutter out', async () => {
  await page.click('.editor-export');
  const note = await page.textContent('.export-note');
  const n = (await shown())[0].triangles;
  await key('Escape');
  return expect(note.startsWith(`1 object, ${n.toLocaleString('en-US')} triangles`), `${note} ${n}`);
});
await step('modifiers survive a reload and a .crater file', async () => {
  const before = JSON.stringify([(await state()).objects, await shown()]);
  await page.waitForFunction(() => document.querySelector('.editor-saved').textContent.startsWith('Saved'), undefined, { timeout: 5000 });
  await page.reload();
  await page.waitForFunction(() => window.editor?.scene.objects.length === 2, undefined, { timeout: 10_000 });
  await settled();
  const reloaded = JSON.stringify([(await state()).objects, await shown()]);
  const [d] = await Promise.all([page.waitForEvent('download'), menu('File', 'Save project file')]);
  const to = join(tmpdir(), `crater-modifiers-${kind}.crater`);
  await d.saveAs(to);
  await menu('File', 'New project');
  const [chooser] = await Promise.all([page.waitForEvent('filechooser'), menu('File', 'Open…')]);
  await chooser.setFiles(to);
  await page.waitForFunction(() => window.editor.scene.objects.length === 2);
  await settled();
  const opened = JSON.stringify([(await state()).objects, await shown()]);
  return expect(reloaded === before && opened === before, `reload ${reloaded === before}, file ${opened === before}`);
});
await menu('File', 'New project');
for (const s of ['Cube', 'Sphere']) await menu('Add', s);
await page.waitForFunction(() => window.editor.scene.objects.length === 2);
await page.waitForTimeout(600);
await step('frame selection, hide, show, join', async () => {
  await page.click('.editor-tools [aria-label="Box select"]');
  await move(0.02, 0.12);
  await page.mouse.down();
  await move(0.98, 0.98);
  await shot('frame');
  await page.mouse.up();
  const two = (await state()).selected;
  await key('h');
  const hidden = (await state()).objects.filter((o) => !o.visible).length;
  await key('Alt+h');
  await key('Control+a'), await key('Control+j');
  const joined = (await state()).objects.length;
  await key('Control+z');
  return expect(two === 2 && hidden === 2 && joined === 1, `${two} ${hidden} ${joined}`);
});
await step('F focuses on the selection, Shift F shows everything, also from the list and with a tool open', async () => {
  await page.locator('.editor-stage canvas').focus();
  const away = () => page.evaluate(() => { const e = window.editor; return { target: e.view.controls.target.toArray(), distance: e.view.camera.position.distanceTo(e.view.controls.target), radius: e.view.sphere([e.items.get(e.scene.objects[0].id)]).radius, center: e.view.sphere([e.items.get(e.scene.objects[0].id)]).center.toArray() }; });
  const saved = await page.evaluate(() => { const e = window.editor; const state = e.scene.objects; const o = state[0]; const far = [...o.matrix]; far[12] += 500; e.scene.reset([o, { ...o, name: 'Far', matrix: far }], 2); e.scene.select([e.scene.objects[0].id]); return o.name; });
  const near = (v) => Math.hypot(...v.target.map((x, k) => x - v.center[k])) < v.radius * 0.01 && v.distance < v.radius * 6;
  const results = {};
  const tryIt = async (name, action, close) => {
    await page.evaluate(() => window.editor.view.look('home', undefined, false));
    await page.waitForTimeout(60);
    const before = near(await away());
    await action();
    await page.waitForTimeout(450);
    results[name] = !before && near(await away()) === close;
  };
  await tryIt('F', () => key('f'), true);
  await tryIt('number pad', () => key('NumpadDecimal'), true);
  await tryIt('button', () => page.click('.editor-over [aria-label="Focus"]'), true);
  await tryIt('list', async () => { await page.hover('.outliner li'); await page.click('.outliner li .outliner-focus'); }, true);
  await tryIt('menu', () => menu('View', 'Focus on the selection'), true);
  await page.evaluate(() => window.editor.openOp('split'));
  await page.waitForFunction(() => window.editor.op);
  await page.locator('.editor-stage canvas').focus();
  await tryIt('open tool', () => key('f'), true);
  results.stillOpen = (await state()).op === 'split';
  await page.evaluate(() => window.editor.closeOp(true));
  await page.locator('.editor-stage canvas').focus();
  await key('f'), await page.waitForTimeout(450);
  await key('Shift+F'), await page.waitForTimeout(450);
  results.everything = !near(await away());
  await page.evaluate(() => { const e = window.editor; e.scene.reset([e.scene.objects[0]], 1); e.setTool('select'); e.view.look('home', undefined, false); });
  await page.locator('.editor-stage canvas').focus();
  await key('?');
  await shot('keys');
  const caps = await page.$$eval('.keys kbd', (l) => l.map((k) => k.textContent));
  await key('Escape');
  results.caps = caps.length > 30 && caps.every((k) => /^(.|Shift|Ctrl|Alt|Tab)$/.test(k));
  const wrong = Object.keys(results).filter((k) => !results[k]);
  return expect(!wrong.length && saved, `not right: ${wrong.join(', ')} ${JSON.stringify(caps)}`);
});
await step('shading modes and side views', async () => {
  for (const s of ['edges', 'wire', 'xray', 'solid']) {
    await page.click(`.editor-over [data-value="${s}"]`);
    await page.waitForTimeout(80);
    await shot(`shading-${s}`);
  }
  await key('5'), await key('Alt+7');
  await page.waitForTimeout(500);
  await shot('top');
  await key('5'), await key('Home');
});
// What the picture shows: the share of black pixels, the mean, and how much ink each fifth of the height has.
const look = () => page.evaluate(() => {
  const e = window.editor;
  e.view.draw();
  const c = document.createElement('canvas');
  [c.width, c.height] = [400, 300];
  const g = c.getContext('2d', { willReadFrequently: true });
  g.fillStyle = '#fff';
  g.fillRect(0, 0, 400, 300);
  g.drawImage(e.view.canvas, 0, 0, 400, 300);
  const d = g.getImageData(0, 0, 400, 300).data;
  let [black, sum] = [0, 0];
  const rows = [0, 0, 0, 0, 0];
  for (let i = 0; i < d.length; i += 4) {
    const v = (d[i] + d[i + 1] + d[i + 2]) / 3;
    if (v < 30) black++;
    if (v < 253) rows[Math.floor(i / 4 / 400 / 60)]++;
    sum += v;
  }
  return { black: black / 120000, mean: sum / 120000, rows };
});
await step('picture: a selected object is outlined, never filled, in every shading', async () => {
  await menu('File', 'New project');
  await menu('Add', 'Cylinder');
  await page.waitForFunction(() => window.editor.scene.objects.length === 1);
  await page.waitForTimeout(700);
  const found = [];
  for (const s of ['solid', 'edges', 'wire', 'xray']) {
    await page.click(`.editor-over [data-value="${s}"]`);
    found.push([s, (await look()).black]);
  }
  await page.click('.editor-over [data-value="solid"]');
  return expect(found.every(([, black]) => black < 0.06), JSON.stringify(found));
});
await step('picture: the cutter of a Boolean stays see-through when selected', async () => {
  await menu('Add', 'Cube');
  await page.waitForFunction(() => window.editor.scene.objects.length === 2);
  await page.evaluate(() => { const e = window.editor; const [a, b] = e.scene.objects; const m = [...a.matrix]; m[12] += 8; m[14] += 8; e.scene.update('Move', new Map([[b.id, { matrix: m }]])); e.view.look('home', undefined, false); });
  await modify('boolean');
  for (const name of ['Cylinder', 'Cube']) await page.click(`.outliner li:has-text("${name}") .outliner-name`);
  await shot('boolean-selected');
  const { black } = await look();
  return expect(black < 0.04, black);
});
await step('picture: the floor fills the view when zoomed out', async () => {
  await page.evaluate(() => window.editor.scene.select([]));
  const wrong = [];
  for (const k of [1, 3, 10, 40, 200]) {
    await page.evaluate((k) => { const v = window.editor.view; v.look('home', undefined, false); v.draw(); v.camera.position.sub(v.controls.target).multiplyScalar(k).add(v.controls.target); v.draw(); }, k);
    const { rows } = await look();
    if (rows.some((n) => n < 300)) wrong.push([k, rows]);
  }
  await page.evaluate(() => window.editor.view.look('home', undefined, false));
  return expect(!wrong.length, JSON.stringify(wrong));
});
await step('a long operation counts the seconds and can be stopped', async () => {
  const seen = await page.evaluate(async () => {
    const { Working } = await import('/src/tools/working.ts');
    const big = [{ positions: new Float32Array(9), indices: new Uint32Array(3e6) }];
    const run = (ms, end) => new Promise((done) => {
      const texts = [];
      const work = new Working('test', big, (text, bar) => texts.push([text, bar.classList.contains('is-known')]));
      setTimeout(() => (work.end(end), done(texts)), ms);
    });
    return [await run(2600, 8000), await run(700)];
  });
  const [first, second] = seen;
  return expect(first[0][0] === 'Working…' && /^Working… [2-9] s$/.test(first.at(-1)[0]) && /^Working… [1-3] of about 8 s$/.test(second[0][0]) && second[0][1], JSON.stringify(seen));
});
await step('picture: a mirrored object is not inside out', async () => {
  // Seen from above, a cube shows its top; inside out it would show its far walls.
  await menu('File', 'New project');
  await menu('Add', 'Cube');
  await page.waitForFunction(() => window.editor.scene.objects.length === 1);
  await page.waitForTimeout(700);
  await page.evaluate(() => window.editor.scene.select([]));
  const middle = () => page.evaluate(() => {
    const e = window.editor;
    e.view.look('home', undefined, false);
    e.view.draw();
    const b = e.boxAround(e.scene.objects);
    const q = e.view.project(e.view.controls.target.clone().set((b.min[0] + b.max[0]) / 2, (b.min[1] + b.max[1]) / 2, b.max[2]));
    return e.view.pick(q.x, q.y)?.point.z.toFixed(3) + ' ' + b.max[2].toFixed(3);
  });
  const before = [await look(), await middle()];
  await page.evaluate(() => { const e = window.editor; const [o] = e.scene.objects; const m = [...o.matrix]; m[0] *= -1; e.scene.update('Mirror', new Map([[o.id, { matrix: m }]])); });
  const after = [await look(), await middle()];
  return expect(Math.abs(before[0].mean - after[0].mean) < 0.6 && before[1] === after[1], JSON.stringify([before, after]));
});
await menu('File', 'New project');
for (const s of ['Cube', 'Sphere']) await menu('Add', s);
await page.waitForFunction(() => window.editor.scene.objects.length === 2);
await step('rename in the list', async () => {
  await page.dblclick('.outliner li:first-child .outliner-name');
  await page.keyboard.type('Rubber duck');
  await key('Enter');
  return expect((await state()).objects[0].name === 'Rubber duck', (await state()).objects[0].name);
});
await step('project comes back after a reload', async () => {
  const before = JSON.stringify((await state()).objects);
  await page.waitForFunction(() => document.querySelector('.editor-saved').textContent.startsWith('Saved'), undefined, { timeout: 5000 });
  await page.reload();
  await page.waitForFunction(() => window.editor?.scene.objects.length === 2, undefined, { timeout: 10_000 });
  await page.waitForTimeout(500);
  return expect(JSON.stringify((await state()).objects) === before, 'differs');
});
const file = join(tmpdir(), `crater-check-${kind}`);
mkdirSync(file, { recursive: true });
await step('.crater file: saved and opened again', async () => {
  const [d] = await Promise.all([page.waitForEvent('download'), key('Control+s')]);
  await d.saveAs(join(file, 'a.crater'));
  const before = JSON.stringify((await state()).objects);
  await menu('File', 'New project');
  const [chooser] = await Promise.all([page.waitForEvent('filechooser'), menu('File', 'Open…')]);
  await chooser.setFiles(join(file, 'a.crater'));
  await page.waitForFunction(() => window.editor.scene.objects.length === 2);
  return expect(JSON.stringify((await state()).objects) === before, 'differs');
});
await step('projects list opens and deletes', async () => {
  await menu('File', 'Projects');
  await page.waitForSelector('.project-card');
  await page.waitForTimeout(200);
  await shot('projects');
  const n = await page.locator('.project-card').count();
  await page.click('.project-card:last-child > .tool-icon');
  await page.click('.project-card:last-child > .tool-icon');
  await page.waitForFunction((k) => document.querySelectorAll('.project-card').length === k - 1, n);
  await key('Escape');
});
for (const format of ['stl', 'obj', 'ply', 'glb']) {
  await step(`export and import ${format}`, async () => {
    await page.click('.editor-export');
    await page.click(`.export-box [data-value="${format}"]`);
    if (format === 'stl') await shot('export');
    const [d] = await Promise.all([page.waitForEvent('download'), page.click('.box-foot .button--dark')]);
    const to = join(file, d.suggestedFilename());
    await d.saveAs(to);
    const n = (await state()).objects.reduce((t, o) => t + o.triangles, 0);
    await menu('File', 'New project');
    const [chooser] = await Promise.all([page.waitForEvent('filechooser'), menu('File', 'Open…')]);
    await chooser.setFiles(to);
    await page.waitForFunction(() => window.editor.scene.objects.length > 0, undefined, { timeout: 8000 });
    const s = await state();
    await page.waitForTimeout(100);
    return expect(Math.abs(s.objects.reduce((t, o) => t + o.triangles, 0) - n) < n * 0.01, `${n} became ${JSON.stringify(s.objects.map((o) => o.triangles))}`);
  });
}
await step('a file that is no mesh says so', async () => {
  writeFileSync(join(file, 'broken.stl'), 'hello');
  const [chooser] = await Promise.all([page.waitForEvent('filechooser'), menu('File', 'Open…')]);
  await chooser.setFiles(join(file, 'broken.stl'));
  await page.waitForTimeout(500);
  const { status } = await state();
  return expect(status && !status.startsWith('Reading') && !status.startsWith('Opened'), status);
});
await step('keyboard help', async () => {
  await page.locator('.editor-stage canvas').focus();
  await key('?');
  await page.waitForSelector('.keys');
  await shot('keys');
  await key('Escape');
});
await step('dark theme', async () => {
  await page.click('.theme-toggle');
  await page.waitForTimeout(400);
  await shot('dark');
});
const phone = await browser.newContext({ viewport: { width: 390, height: 844 }, hasTouch: true });
const narrow = await phone.newPage();
narrow.on('pageerror', (e) => errors.push(e.stack));
await step('phone', async () => {
  await narrow.goto(`${base}/editor/`);
  await narrow.waitForFunction(() => window.editor?.scene.objects.length > 0);
  await narrow.waitForTimeout(900);
  if (shots) await narrow.screenshot({ path: join(shots, 'editor-phone.png') });
  return expect(await narrow.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'wider than the screen');
});
await step('phone: transform fields and modifiers, sorted with a finger', async () => {
  await narrow.evaluate(() => { const e = window.editor; e.scene.select([e.scene.objects[0].id]); });
  await narrow.tap('.panel-tabs [data-tab="object"]');
  if (shots) await narrow.screenshot({ path: join(shots, 'editor-phone-object.png') });
  await narrow.fill('[aria-label="Position X"]', '5');
  await narrow.keyboard.press('Enter');
  const x = await narrow.evaluate(() => window.editor.scene.objects[0].matrix[12]);
  await narrow.keyboard.press('Control+z');
  for (const op of ['smooth', 'simplify']) {
    await narrow.tap('.panel-tabs [data-tab="tools"]');
    await narrow.tap(`[data-op="${op}"]`);
    await narrow.waitForSelector(`[data-modifier="${op}"]`);
    await narrow.evaluate(() => window.editor.stack.settled());
  }
  if (shots) await narrow.screenshot({ path: join(shots, 'editor-phone-modifiers.png') });
  await narrow.evaluate(() => {
    const grip = document.querySelector('[data-modifier="simplify"] .modifier-grip');
    const b = grip.getBoundingClientRect();
    const at = (type, y) => grip.dispatchEvent(new PointerEvent(type, { bubbles: true, cancelable: true, pointerId: 1, pointerType: 'touch', button: 0, clientX: b.x + 10, clientY: y }));
    grip.setPointerCapture = () => {};
    at('pointerdown', b.y + 10);
    at('pointermove', document.querySelector('.modifier-list').getBoundingClientRect().top + 5);
    at('pointerup', 0);
  });
  await narrow.evaluate(() => window.editor.stack.settled());
  const order = await narrow.evaluate(() => window.editor.scene.objects[0].modifiers.map((m) => m.op).join());
  const wide = await narrow.evaluate(() => document.documentElement.scrollWidth > innerWidth);
  return expect(x === 5 && order === 'simplify,smooth' && !wide, `${x} ${order} ${wide}`);
});
await step('phone: a tap selects, another beside it deselects', async () => {
  const r = await narrow.locator('.editor-stage canvas').boundingBox();
  const chosen = () => narrow.evaluate(() => window.editor.scene.state.selected.length);
  await narrow.touchscreen.tap(r.x + 12, r.y + r.height - 12);
  const none = await chosen();
  await narrow.waitForTimeout(400);
  const [x, y] = await narrow.evaluate(() => { const e = window.editor; const b = e.boxAround(e.scene.objects); const v = e.target().pivot.clone().set(...b.min.map((n, k) => (n + b.max[k]) / 2)); const q = e.view.project(v); return [q.x, q.y]; }).catch(() => [r.width / 2, r.height * 0.6]);
  await narrow.touchscreen.tap(r.x + x, r.y + y);
  return expect(none === 0 && (await chosen()) === 1, `${none} ${await chosen()}`);
});
await browser.close();
console.log(failed ? `${failed} failed` : 'all ok');
if (failed) process.exitCode = 1;

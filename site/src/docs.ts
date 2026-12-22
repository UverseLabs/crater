import './styles/tokens.css';
import './styles/base.css';
import './styles/docs.css';
import './styles/live.css';
import { mountCopyButtons, mountLogos, escapeHtml } from './lib/common';
import { mountTheme } from './lib/theme';
import './lib/visits';
import renders from './data/renders.json';
import { Plate, type PlateKind } from './lib/plate';
import { fittedSimplification, pages, type DocPage } from './docs/content';
import { articleHtml, navHtml, pageTitle } from './docs/render';
import { defaultModels, liveOps, makeDriver, type LiveEntry } from './live/registry';
import { wasmAvailable } from './live/client';
import { simplifyDriver } from './live/simplify';
import { LivePlate } from './live/controller';
import { isModel, useMesh } from './live/models';
import { MaterialLayer, modelCredit, ModelPicker, type ModelChoices } from './live/picker';

mountTheme();
mountLogos();

const nav = document.querySelector<HTMLElement>('[data-docs-nav]')!;
const article = document.querySelector<HTMLElement>('[data-docs-article]')!;
const frame = document.querySelector<HTMLElement>('[data-preview-frame]')!;
const controls = document.querySelector<HTMLElement>('[data-preview-controls]')!;
const states = document.querySelector<HTMLElement>('[data-preview-states]')!;
const caption = document.querySelector<HTMLElement>('[data-preview-caption]')!;
const liveSlot = document.querySelector<HTMLElement>('[data-live]')!;
const credit = document.querySelector<HTMLElement>('[data-preview-credit]')!;
const toggle = document.querySelector<HTMLButtonElement>('[data-preview-toggle]')!;
const previewBody = document.querySelector<HTMLElement>('[data-preview-body]')!;

// The article and the contents are strings from docs/render.ts. The served
// HTML already holds them (prerendered at build time from the same
// functions): every page as a `[data-doc-page]` section, of which the boot
// script in the page's head shows one. Routing replaces them with the
// current page alone, which is the same markup, so nothing moves.
function renderNav(current: string) {
  // `data-live-page` is not shown: the QA scripts use it to find the pages with a live preview.
  nav.innerHTML = navHtml(current, { live: (p) => !!(p.live && liveOps[p.live]) });
}

function renderArticle(page: DocPage) {
  article.innerHTML = articleHtml(page);
  mountCopyButtons();
}

let fitted = true;
article.addEventListener('click', (event) => {
  const button = (event.target as Element).closest<HTMLButtonElement>('[data-simplify-method]');
  if (!button || current().id !== 'simplify' || button.getAttribute('aria-pressed') === 'true') return;
  fitted = button.dataset.simplifyMethod === 'surface';
  const page = current();
  renderArticle(page);
  if (live) {
    // Reuse the model picker's serialized swap. Preserve the current ratio,
    // camera and model even while the original driver is still opening.
    const mesh = picked.get('simplify')?.model ?? defaultModels(liveOps.simplify).model;
    void live.swapDriver(simplifyDriver(mesh, fitted ? 'surface' : 'greedy'));
  } else {
    renderPreview(page);
  }
  article.querySelector<HTMLButtonElement>('[data-simplify-method][aria-pressed="true"]')?.focus({ preventScroll: true });
});

// ---------------------------------------------------------------- Preview
let plate: Plate | undefined;
let plateKind: string | undefined;
let live: LivePlate | undefined;
const hint = document.querySelector<HTMLElement>('.preview-hint');
/** The wasm package is optional; live demos appear only when it was built. */
const hasWasm = wasmAvailable();
const viewer = document.querySelector<HTMLElement>('[data-viewer]')!;
const dialog = document.querySelector<HTMLDialogElement>('.viewer-dialog')!;
const expand = viewer.querySelector<HTMLButtonElement>('[data-expand-view]')!;
const reset = viewer.querySelector<HTMLButtonElement>('[data-reset-view]')!;
const modes = viewer.querySelector<HTMLElement>('[data-viewer-modes]')!;
const status = viewer.querySelector<HTMLElement>('[data-viewer-status]')!;

function expandPreview(open: boolean) {
  if (open === dialog.open) return;
  const label = open ? 'Exit expanded view' : 'Expand preview';
  expand.title = label;
  expand.setAttribute('aria-label', label);
  if (open) {
    dialog.append(viewer);
    dialog.showModal();
  } else {
    dialog.close();
    dialog.before(viewer);
  }
  expand.focus({ preventScroll: true });
}

expand.addEventListener('click', () => expandPreview(!dialog.open));
dialog.addEventListener('cancel', (event) => {
  event.preventDefault();
  expandPreview(false);
});
dialog.addEventListener('click', (event) => {
  if (event.target === dialog) expandPreview(false);
});
reset.addEventListener('click', () => {
  plate?.resetView();
  live?.resetView();
});
const narrow = matchMedia('(max-width: 1099px)');

// Contents: always open on wide screens (no summary there). On narrow ones it
// starts folded, so the page opens on the article without a shift, and folds
// again after a pick.
const fold = document.querySelector<HTMLDetailsElement>('.docs-nav-fold');
const syncFold = () => fold && (fold.open = !narrow.matches);
syncFold();
narrow.addEventListener('change', syncFold);
nav.addEventListener('click', (event) => {
  if (fold && narrow.matches && (event.target as Element).closest('a')) fold.open = false;
});

function previewOpen(): boolean {
  return !narrow.matches || toggle.getAttribute('aria-expanded') === 'true';
}

/** The visitor's picks per operation (models, Material), for this visit. */
const picked = new Map<string, ModelChoices>();
const materialOn = new Map<string, boolean>();
let material: MaterialLayer | undefined;

function dropLive() {
  live?.dispose();
  live = undefined;
  material?.dispose();
  material = undefined;
  credit.hidden = true;
}

/** "Model: …" (or one line per role) under the preview. */
function showCredit(entry: LiveEntry, chosen: ModelChoices) {
  const roles = entry.roles ?? [];
  credit.hidden = !roles.length;
  credit.innerHTML = roles
    .map((r) => `<span class="credit-line"><span class="credit-role">${r.label.replace(/ \(.*\)$/, '')}</span> ${modelCredit(chosen[r.key] ?? r.default, r.extras)}</span>`)
    .join('');
}

/** The live preview with the model picker and, for read-only operations, the Material switch. */
function mountLive(id: string, entry: LiveEntry) {
  const chosen = { ...defaultModels(entry), ...(picked.get(id) ?? {}) };
  const view = plate!;
  const layer = entry.material ? new MaterialLayer(view.model.then((m) => m.group), '../meshes/', () => view.invalidate()) : undefined;
  material = layer;
  let picker: ModelPicker | undefined;
  let selection = 0;
  const applyMaterial = () => void layer?.show(materialOn.get(id) ? picker?.texturedModel() : undefined);
  if (entry.roles?.length) {
    picker = new ModelPicker({
      roles: entry.roles,
      material: !!entry.material,
      chosen,
      materialOn: materialOn.get(id) ?? false,
      onPick: async (next) => {
        const revision = ++selection;
        picked.set(id, next);
        showCredit(entry, next);
        layer?.clear();
        const plateLive = live;
        // Load the new models first, so the swap does not show the baked plate meanwhile.
        await Promise.all(Object.values(next).filter(isModel).map((name) => useMesh(name, '../meshes/').catch(() => undefined)));
        if (revision !== selection || live !== plateLive || !plateLive) return;
        await plateLive.swapDriver(makeDriver(entry, next));
        if (revision === selection && live === plateLive) applyMaterial();
      },
      onMaterial: (on) => {
        materialOn.set(id, on);
        applyMaterial();
      },
    });
  }
  const driver = makeDriver(entry, chosen);
  live = new LivePlate(frame, view, driver, {
    meshBase: '../meshes/',
    dragRotates: false,
    controls,
    viewer: { modes, status },
    header: picker?.el,
    onLive: (on) => layer?.setVisible(on),
  });
  showCredit(entry, chosen);
  applyMaterial();
  return driver;
}

function mountPlate(kind: PlateKind, title: string) {
  if (kind === plateKind && plate) {
    plate.canvas.setAttribute('aria-label', 'Interactive 3D preview: ' + title);
    plate.resetView();
    return;
  }
  dropLive();
  plate?.dispose();
  frame.innerHTML = `<canvas aria-label="Interactive 3D preview: ${escapeHtml(title)}"></canvas>`;
  plate = new Plate(frame.querySelector('canvas')!, { kind, interactive: true, meshBase: '../meshes/', zoom: kind === 'csg' ? 1.06 : 1 });
  plateKind = kind;
}

function renderPreview(page: DocPage) {
  dropLive();
  frame.dataset.operation = page.id;
  const kind = (page.plate ?? 'remesh') as PlateKind;
  if (previewOpen()) mountPlate(kind, page.title);
  states.innerHTML = (page.states ?? [])
    .map((s, i) => `<button type="button" class="state" aria-pressed="${i === 0}" data-state="${s.state}" data-value="${s.value}">${s.label}</button>`)
    .join('');
  for (const button of states.querySelectorAll<HTMLButtonElement>('button')) {
    button.addEventListener('click', () => {
      for (const b of states.querySelectorAll('button')) b.setAttribute('aria-pressed', String(b === button));
      plate?.setState(button.dataset.state as 'oriented' | 'explode', Number(button.dataset.value));
    });
  }
  const first = page.states?.[0];
  if (first) plate?.setState(first.state, first.value);
  const r = (renders as Record<string, Record<string, string | number>>)[kind];
  // A page without a live module says so: its plate is the baked one.
  const baked = r?.triangles ? `Baked by Crater: ${Number(r.triangles).toLocaleString('en-US')} triangles.` : 'Baked by Crater.';
  caption.textContent = page.live ? baked : `${baked} No live preview for this operation yet.`;
  if (hint) hint.textContent = 'Drag to orbit, scroll or pinch to zoom.';
  liveSlot.hidden = true;

  // A live operation replaces the baked view once the wasm package is known
  // to exist; it autoplays while the preview is on screen.
  const entry: LiveEntry | undefined = page.id === 'simplify'
    ? { ...liveOps.simplify, driver: m => simplifyDriver(m.model, fitted ? 'surface' : 'greedy') }
    : page.live ? liveOps[page.live] : undefined;
  if (!entry || !previewOpen()) return;
  void hasWasm.then((ok) => {
    // Multiple renders of this page can await the same capability check.
    if (!ok || live || current() !== page || !previewOpen()) return;
    mountPlate(entry.plate, page.title);
    const driver = mountLive(page.live!, entry);
    caption.textContent = '';
    if (hint) {
      hint.textContent = driver.pointer
        ? 'Move to steer the tool. Drag to rotate.'
        : 'Drag to rotate. Scroll or pinch to zoom.';
    }
  });
}

toggle.addEventListener('click', () => {
  const open = toggle.getAttribute('aria-expanded') !== 'true';
  toggle.setAttribute('aria-expanded', String(open));
  toggle.textContent = open ? 'Hide 3D preview' : 'Show 3D preview';
  previewBody.classList.toggle('is-open', open);
  if (open) renderPreview(current());
  else dropLive();
});

/** The hash, else the page this URL was prerendered for (`/docs/<id>/`), else the overview. */
function current(): DocPage {
  const byId = (id: string | undefined) => pages.find((p) => p.id === id);
  const page = byId(location.hash.slice(1)) ?? byId(document.documentElement.dataset.docsCurrent) ?? pages[0];
  return fitted && page.id === 'simplify' ? fittedSimplification : page;
}

function route(focus: boolean) {
  expandPreview(false);
  const page = current();
  renderNav(page.id);
  renderArticle(page);
  renderPreview(page);
  document.title = pageTitle(page);
  if (focus) {
    document.querySelector<HTMLElement>('#doc')?.focus({ preventScroll: true });
    window.scrollTo({ top: 0, behavior: 'auto' });
  }
}

window.addEventListener('hashchange', () => route(true));
narrow.addEventListener('change', () => {
  expandPreview(false);
  renderPreview(current());
});
route(false);

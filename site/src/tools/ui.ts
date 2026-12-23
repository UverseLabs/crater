// The few interface parts the tools share: tooltips, menus, dialogs and
// option rows. Styles in styles/tools.css, all from the site's tokens.
import { used } from '../lib/visits';
import { ParamModel, ParamPanel, type ParamSpec, type ParamValues, type ParamValue } from '../live/params';
import { icon, type IconName } from './icons';

export const $ = <T extends HTMLElement = HTMLElement>(selector: string, root: ParentNode = document) => root.querySelector<T>(selector)!;

export function element<K extends keyof HTMLElementTagNameMap>(tag: K, className = '', html = ''): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  if (className) el.className = className;
  el.innerHTML = html;
  return el;
}

/** An icon button. The tooltip carries the words, and the shortcut when there is one. */
export function iconButton(name: IconName, label: string, options: { tip?: string; key?: string; className?: string } = {}) {
  const b = element('button', `tool-icon ${options.className ?? ''}`.trim(), icon(name));
  b.type = 'button';
  b.setAttribute('aria-label', label);
  b.dataset.tip = options.tip ? `${label}. ${options.tip}` : label;
  if (options.key) b.dataset.key = options.key;
  return b;
}

/** One tooltip for the page: anything with `data-tip` shows it on hover, on focus and on a tap of an ⓘ. */
export function mountTips() {
  const tip = element('div', 'tip');
  tip.role = 'tooltip';
  tip.id = 'tip';
  tip.hidden = true;
  document.body.append(tip);
  let owner: HTMLElement | undefined;
  let timer = 0;
  let warm = 0;
  const hide = () => {
    clearTimeout(timer);
    if (!tip.hidden) warm = performance.now();
    tip.hidden = true;
    owner?.removeAttribute('aria-describedby');
    owner = undefined;
  };
  const show = (el: HTMLElement) => {
    owner = el;
    tip.textContent = el.dataset.tip!;
    if (el.dataset.key) tip.append(element('kbd', '', el.dataset.key));
    tip.hidden = false;
    el.setAttribute('aria-describedby', 'tip');
    // Beside a tall toolbar, else under the control; always inside the window.
    const host = el.closest('dialog[open]') ?? document.body;
    if (tip.parentElement !== host) host.append(tip);
    const a = el.getBoundingClientRect();
    const t = tip.getBoundingClientRect();
    const side = !!el.closest('[data-tips="right"]');
    let x = side ? a.right + 8 : a.left + a.width / 2 - t.width / 2;
    let y = side ? a.top + a.height / 2 - t.height / 2 : a.bottom + 8;
    if (y + t.height > innerHeight - 8) y = a.top - t.height - 8;
    x = Math.max(8, Math.min(innerWidth - t.width - 8, x));
    tip.style.transform = `translate(${Math.round(x)}px, ${Math.round(Math.max(8, y))}px)`;
  };
  const target = (e: Event) => (e.target as Element).closest?.<HTMLElement>('[data-tip]') ?? undefined;
  document.addEventListener('pointerover', (e) => {
    if (e.pointerType === 'touch') return;
    const el = target(e);
    if (el === owner) return;
    hide();
    if (!el || e.buttons) return;
    owner = el;
    // Moving along a toolbar shows the next one at once.
    timer = window.setTimeout(() => show(el), el.classList.contains('info') || performance.now() - warm < 300 ? 0 : 450);
  });
  document.addEventListener('focusin', (e) => {
    const el = target(e);
    if (el?.matches(':focus-visible')) hide(), show(el);
  });
  document.addEventListener('focusout', hide);
  document.addEventListener('pointerdown', (e) => {
    const el = target(e);
    const again = el && el === owner && !tip.hidden;
    hide();
    if (el?.classList.contains('info') && !again) show(el);
  });
  document.addEventListener('keydown', (e) => e.key === 'Escape' && hide());
  document.addEventListener('scroll', hide, true);
}

/** A line of text with one thing to press, and the bar of a running calculation. */
export function sayIn(line: Element, text: string, action?: string, run?: () => void, bar?: HTMLElement) {
  // The button stays the same one while the seconds count, so a click never misses it.
  const running = bar && line.querySelector('.working-bar');
  if (running) {
    line.firstChild!.textContent = text;
    running.replaceWith(bar);
    return;
  }
  line.textContent = text;
  if (!action) return;
  const b = element('button', 'tool-link', action);
  b.type = 'button';
  b.addEventListener('click', run!);
  line.append(' ', b);
  if (bar) line.append(bar);
}

/** A heading that folds what belongs to it, and remembers that on this device. */
export function folding(title: string, key: string, changed: (open: boolean) => void): HTMLButtonElement {
  const at = `crater-folded-${key}`;
  const b = element('button', 'fold', `<span>${title}</span>${icon('more', 16)}`);
  b.type = 'button';
  const show = () => {
    const open = !localStorage.getItem(at);
    b.setAttribute('aria-expanded', String(open));
    changed(open);
  };
  b.addEventListener('click', () => {
    if (localStorage.getItem(at)) localStorage.removeItem(at);
    else localStorage.setItem(at, '1');
    show();
  });
  show();
  return b;
}

const infoButton = (hint: string) => {
  const b = element('button', 'info', icon('info', 14));
  b.type = 'button';
  b.dataset.tip = hint;
  b.setAttribute('aria-label', 'What is this?');
  return b;
};

/** The settings of an operation, in the site's own controls; hints move into tooltips. */
export class Options {
  readonly model: ParamModel;
  readonly el: HTMLElement;
  private panel: ParamPanel;

  /** `link`: what else changes with one setting. */
  constructor(specs: ParamSpec[], private onInput: (values: ParamValues) => void, private link?: (values: ParamValues, key: string) => ParamValues) {
    this.model = new ParamModel(specs.map((s) => ({ ...s, period: 0 })));
    this.panel = new ParamPanel(this.model, (key) => {
      this.follow(key);
      this.panel.sync();
      onInput(this.model.values);
    });
    this.el = this.panel.el;
    // The first values may already hang together.
    if (link && specs.length) this.follow(specs[0].key);
    this.el.hidden = !specs.length;
    this.el.querySelectorAll('.control').forEach((row, i) => {
      row.querySelector('.control-hint')?.remove();
      if (specs[i].hint) row.querySelector('.control-label')!.append(infoButton(specs[i].hint));
    });
  }

  get values() {
    return this.model.values;
  }

  /** A change from outside the panel, by a handle in the view. */
  move(key: string, value: ParamValue) {
    this.set(key, value);
    this.onInput(this.model.values);
  }

  private follow(key: string) {
    if (this.link) for (const [k, v] of Object.entries(this.link(this.model.values, key))) this.model.set(k, v);
  }

  set(key: string, value: ParamValue) {
    this.model.set(key, value);
    this.follow(key);
    this.panel.sync();
  }
}

export interface MenuEntry {
  label: string;
  icon?: IconName;
  key?: string;
  tip?: string;
  disabled?: boolean;
  /** Ticked entries: a setting that is on or off. */
  checked?: boolean;
  run: () => void;
}

let openMenu: (() => void) | undefined;

/** A menu under a button (or at a point), with arrow keys, typing and Escape. */
export function showMenu(anchor: HTMLElement | { x: number; y: number }, entries: (MenuEntry | 'line')[]) {
  const same = anchor instanceof HTMLElement && anchor.getAttribute('aria-expanded') === 'true';
  openMenu?.();
  if (same) return;
  const menu = element('div', 'menu');
  menu.role = 'menu';
  for (const entry of entries) {
    if (entry === 'line') {
      menu.append(element('hr'));
      continue;
    }
    const b = element('button', 'menu-item', `${entry.checked !== undefined ? `<span class="menu-check">${entry.checked ? '✓' : ''}</span>` : entry.icon ? icon(entry.icon, 18) : ''}<span></span>${entry.key ? `<kbd>${entry.key}</kbd>` : ''}`);
    b.type = 'button';
    b.role = entry.checked !== undefined ? 'menuitemcheckbox' : 'menuitem';
    if (entry.checked !== undefined) b.setAttribute('aria-checked', String(entry.checked));
    b.querySelector('span:not(.menu-check)')!.textContent = entry.label;
    if (entry.tip) b.dataset.tip = entry.tip;
    b.disabled = !!entry.disabled;
    b.addEventListener('click', () => {
      close();
      entry.run();
    });
    menu.append(b);
  }
  document.body.append(menu);
  const box = anchor instanceof HTMLElement ? anchor.getBoundingClientRect() : { left: anchor.x, right: anchor.x, top: anchor.y, bottom: anchor.y };
  const size = menu.getBoundingClientRect();
  const x = Math.max(8, Math.min(innerWidth - size.width - 8, box.left));
  const y = box.bottom + size.height > innerHeight - 8 ? Math.max(8, box.top - size.height) : box.bottom;
  menu.style.transform = `translate(${x}px, ${y}px)`;
  if (anchor instanceof HTMLElement) anchor.setAttribute('aria-expanded', 'true');
  const items = () => [...menu.querySelectorAll<HTMLButtonElement>('.menu-item:not(:disabled)')];
  const outside = (e: Event) => {
    if (!menu.contains(e.target as Node) && !(anchor instanceof HTMLElement && anchor.contains(e.target as Node))) close();
  };
  const keys = (e: KeyboardEvent) => {
    const list = items();
    const at = list.indexOf(document.activeElement as HTMLButtonElement);
    if (e.key === 'ArrowDown') list[(at + 1) % list.length]?.focus();
    else if (e.key === 'ArrowUp') list[(at - 1 + list.length) % list.length]?.focus();
    else if (e.key === 'Home') list[0]?.focus();
    else if (e.key === 'End') list[list.length - 1]?.focus();
    else if (e.key === 'Escape' || e.key === 'Tab') {
      close();
      if (anchor instanceof HTMLElement) anchor.focus();
    } else return e.stopPropagation();
    e.preventDefault();
    e.stopPropagation();
  };
  const close = () => {
    menu.remove();
    openMenu = undefined;
    document.removeEventListener('pointerdown', outside, true);
    window.removeEventListener('blur', close);
    if (anchor instanceof HTMLElement) anchor.setAttribute('aria-expanded', 'false');
  };
  openMenu = close;
  menu.addEventListener('keydown', keys);
  document.addEventListener('pointerdown', outside, true);
  window.addEventListener('blur', close);
  items()[0]?.focus({ preventScroll: true });
}

export const menuOpen = () => !!openMenu;

/** A modal in the site's style; resolves with the value of the button that closed it. */
export function dialog(title: string, body: HTMLElement | string, buttons: { label: string; value: string; dark?: boolean }[] = []): { el: HTMLDialogElement; closed: Promise<string> } {
  const el = element('dialog', 'box');
  el.setAttribute('aria-label', title);
  el.innerHTML = `<header class="box-head"><h2></h2><button type="button" class="tool-icon" aria-label="Close">${icon('close')}</button></header><div class="box-body"></div>${buttons.length ? '<footer class="box-foot"></footer>' : ''}`;
  $('h2', el).textContent = title;
  if (typeof body === 'string') $('.box-body', el).innerHTML = body;
  else $('.box-body', el).append(body);
  $('.tool-icon', el).addEventListener('click', () => el.close());
  for (const b of buttons) {
    const button = element('button', `button ${b.dark ? 'button--dark' : 'button--line'}`);
    button.type = 'button';
    button.textContent = b.label;
    button.addEventListener('click', () => el.close(b.value));
    $('.box-foot', el).append(button);
  }
  el.addEventListener('click', (e) => e.target === el && el.close());
  document.body.append(el);
  const closed = new Promise<string>((resolve) =>
    el.addEventListener('close', () => {
      // The page's tooltip may sit in here; it outlives the dialog.
      const tip = el.querySelector('#tip');
      if (tip) document.body.append(tip);
      el.remove();
      resolve(el.returnValue);
    }),
  );
  el.showModal();
  return { el, closed };
}

/** A file picker that needs no element on the page. */
export function pickFiles(accept: string, multiple = false): Promise<File[]> {
  return new Promise((resolve) => {
    const input = element('input');
    input.type = 'file';
    input.accept = accept;
    input.multiple = multiple;
    input.addEventListener('change', () => resolve([...(input.files ?? [])]));
    input.addEventListener('cancel', () => resolve([]));
    input.click();
  });
}

/** After a save, for someone who may like to give something back: the way to the repository, as in the page's header. */
export function starLink(text: string) {
  const link = element('a', 'star-link', text);
  link.href = document.querySelector<HTMLAnchorElement>('.github-link')?.href ?? 'https://github.com/UverseLabs/crater';
  link.target = '_blank';
  link.rel = 'noopener';
  link.addEventListener('click', () => used('Star link: opened'));
  return link;
}

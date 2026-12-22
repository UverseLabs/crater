import { LOGO_MARK, LOGO_VIEWBOX, LOGO_WORD, LOGO_WORD_TRANSLATE } from '../data/logo';
import { HARDWARE } from '../data/bench';

/** The logo as inline SVG (currentColor). */
export function logoHtml(): string {
  return `<svg viewBox="${LOGO_VIEWBOX}" aria-hidden="true" focusable="false"><path fill="currentColor" fill-rule="evenodd" d="${LOGO_MARK}"/><g transform="${LOGO_WORD_TRANSLATE}"><path fill="currentColor" d="${LOGO_WORD}"/></g></svg>`;
}

/** Inline logo wherever `[data-logo]` appears, and the hardware line. The
    served HTML already holds both (prerendered); this fills what is empty. */
export function mountLogos() {
  for (const el of document.querySelectorAll<HTMLElement>('[data-logo]')) {
    if (!el.firstElementChild) el.innerHTML = logoHtml();
  }
  for (const el of document.querySelectorAll<HTMLElement>('[data-hardware]')) {
    if (!el.textContent) el.textContent = HARDWARE;
  }
}

/** Copy-to-clipboard buttons: `[data-copy]` with a `[data-copy-label]`. */
export function mountCopyButtons() {
  for (const button of document.querySelectorAll<HTMLButtonElement>('[data-copy]')) {
    const label = button.querySelector<HTMLElement>('[data-copy-label]');
    button.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(button.dataset.copy ?? '');
        if (label) label.textContent = 'Copied';
      } catch {
        if (label) label.textContent = 'Select and copy';
      }
      window.setTimeout(() => label && (label.textContent = 'Copy'), 1800);
    });
  }
}

export function escapeHtml(text: string): string {
  return text.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]!);
}

/** Backtick spans become <code>. */
export function inline(text: string): string {
  return escapeHtml(text).replace(/`([^`]+)`/g, '<code>$1</code>');
}

import { escapeHtml } from '../lib/common';

const KEYWORDS = new Set(['let', 'mut', 'use', 'await', 'async', 'fn', 'if', 'Some', 'None', 'for', 'in', 'return', 'pub', 'impl', 'match']);

const JS_KEYWORDS = new Set(['import', 'from', 'const', 'let', 'await', 'async', 'function', 'if', 'return', 'new', 'true', 'false']);

/** Two-tone Rust: comments dim, keywords bright. Matches the home code block. */
export const highlightRust = (source: string) => highlight(source, KEYWORDS);
export const highlightJs = (source: string) => highlight(source, JS_KEYWORDS);

function highlight(source: string, keywords: Set<string>): string {
  return source
    .split('\n')
    .map((line) => {
      const at = line.indexOf('//');
      const code = at >= 0 ? line.slice(0, at) : line;
      const comment = at >= 0 ? line.slice(at) : '';
      const body = escapeHtml(code).replace(/\b([A-Za-z_]+)\b/g, (w) => (keywords.has(w) ? `<span class="k">${w}</span>` : w));
      return body + (comment ? `<span class="c">${escapeHtml(comment)}</span>` : '');
    })
    .join('\n');
}

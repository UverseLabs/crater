// Minimal Markdown table reader for the benchmark documents.
//
// A document becomes a list of tables. Each table remembers the headings
// above it, its header cells and its rows. Rows whose first cell is empty
// continue the row above (the Minkowski screen groups lanes that way), so
// they inherit its first cell.

const NUMBER = /-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?/g;

export function normalize(text) {
  return String(text)
    .replace(/<!--.*?-->/g, '')
    .replace(/\*\*|`/g, '')
    .replace(/×/g, 'x')
    .replace(/\s+/g, ' ')
    .trim()
    .toLowerCase();
}

function splitRow(line) {
  let inner = line.trim();
  inner = inner.replace(/<!--.*?-->\s*$/, '').trim();
  if (inner.startsWith('|')) inner = inner.slice(1);
  if (inner.endsWith('|')) inner = inner.slice(0, -1);
  return inner.split('|').map((c) => c.trim());
}

export function parseTables(markdown) {
  const lines = markdown.split(/\r?\n/);
  const tables = [];
  const headings = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const h = /^(#{1,6})\s+(.*)$/.exec(line);
    if (h) {
      const level = h[1].length;
      headings.length = level - 1;
      headings[level - 1] = h[2].trim();
      i++;
      continue;
    }
    if (line.trim().startsWith('|') && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
      const header = splitRow(line);
      const rows = [];
      let j = i + 2;
      let carry = '';
      while (j < lines.length && lines[j].trim().startsWith('|')) {
        const cells = splitRow(lines[j]);
        if (cells[0] === '' && carry) cells[0] = carry;
        else carry = cells[0];
        rows.push({ line: j + 1, cells });
        j++;
      }
      tables.push({ line: i + 1, headings: headings.filter(Boolean).slice(), header, rows });
      i = j;
      continue;
    }
    i++;
  }
  return tables;
}

function asRegex(pattern) {
  if (pattern instanceof RegExp) return pattern;
  // Plain strings match a whole normalised cell, so "Small x1" does not
  // also match "Small x10".
  const escaped = normalize(pattern).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return new RegExp(`^${escaped}(?:\\b|$)(?!\\d)`);
}

function columnIndex(table, col) {
  if (typeof col === 'number') return col;
  const re = asRegexLoose(col);
  return table.header.findIndex((h) => re.test(normalize(h)));
}

function asRegexLoose(pattern) {
  if (pattern instanceof RegExp) return pattern;
  return new RegExp(normalize(pattern).replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
}

export function numbersIn(cell) {
  const clean = String(cell).replace(/<!--.*?-->/g, '').replace(/\*\*/g, '');
  return [...clean.matchAll(NUMBER)].map((m) => Number(m[0].replace(/,/g, '')));
}

/**
 * Find one number. Locator fields:
 * - section: regex or text that some heading above the table must contain
 * - table: header text/regex every listed entry must match one header cell
 * - row: first-cell text (whole-cell match, × and x equivalent) or regex
 * - where: { headerText: cellText|RegExp } further row conditions
 * - rowCol: header of the column `row` is matched against (default the first)
 * - col: header text/regex (substring) or column index; an array lists
 *   fallbacks, used in order when a cell is empty
 * - n: index of the number inside the cell (default 0), 'max' for the
 *   largest (e.g. the worse of two rounds in "5.84 / 5.49"), or a list of
 *   indices whose mean is taken (e.g. [0, 1] for two lane orders)
 * - nth: which matching table to use when several match (default 0)
 * - range: 'high' reads the upper end where a cell opens with a range
 *   ("1,583–1,695 / 1,724" gives 1,695): the conservative figure of a
 *   median reported over two rounds
 */
export function locate(tables, loc) {
  const section = loc.section ? asRegexLoose(loc.section) : null;
  const tableNeeds = [].concat(loc.table ?? [], loc.col ?? [], loc.rowCol ?? [], Object.keys(loc.where ?? {}));
  const candidates = tables.filter(
    (t) =>
      (!section || t.headings.some((h) => section.test(normalize(h)))) &&
      tableNeeds.every((need) => typeof need === 'number' || columnIndex(t, need) >= 0),
  );
  const table = candidates[loc.nth ?? 0];
  if (!table) throw new Error(`no table matches ${describe(loc)}`);
  const rowRe = asRegex(loc.row);
  const rc = loc.rowCol == null ? 0 : columnIndex(table, loc.rowCol);
  const row = table.rows.find((r) => {
    if (!rowRe.test(normalize(r.cells[rc]))) return false;
    for (const [h, want] of Object.entries(loc.where ?? {})) {
      const idx = columnIndex(table, h);
      if (!asRegexLoose(want).test(normalize(r.cells[idx] ?? ''))) return false;
    }
    return true;
  });
  if (!row) throw new Error(`no row "${loc.row}" in table at line ${table.line} for ${describe(loc)}`);
  // `col` may list fallbacks: the first column whose cell holds the number.
  let ci = -1;
  let value;
  for (const col of [].concat(loc.col)) {
    ci = columnIndex(table, col);
    const found = numbersIn(row.cells[ci] ?? '');
    if (loc.n === 'max') value = found.length ? Math.max(...found) : undefined;
    else if (Array.isArray(loc.n)) {
      // The mean of the listed numbers (two lane orders' medians, "33.1 / 36.7").
      const picked = loc.n.map((i) => found[i]);
      value = picked.every((v) => v !== undefined) ? Number((picked.reduce((a, b) => a + b, 0) / picked.length).toPrecision(4)) : undefined;
    } else if (loc.range === 'high' && /^\s*\**[\d.,]+\s*[–-]\s*[\d.,]+/.test(String(row.cells[ci] ?? ''))) value = found[1];
    else value = found[loc.n ?? 0];
    if (value !== undefined) break;
  }
  if (value === undefined || Number.isNaN(value)) {
    throw new Error(`no number #${loc.n ?? 0} in "${row.cells[ci]}" (line ${row.line}) for ${describe(loc)}`);
  }
  return { value, cell: row.cells[ci], line: row.line };
}

function describe(loc) {
  return JSON.stringify(loc, (k, v) => (v instanceof RegExp ? v.toString() : v));
}

// Comparison tables on phones: one line per operation (`rowBrief`, a button
// that opens the row's figures) and the first rows until "Show all". The
// styles apply below 900px only; without scripts every row stays visible.

const FIRST_ROWS = 8;

/** Crater's time against the rival's, on one line; hidden on wide screens. */
export function rowBrief(feature: string, crater: string, rival: string): string {
  return `<button class="row-brief" type="button" aria-expanded="false" aria-label="${feature}: details"><b>${crater}</b> vs ${rival}</button>`;
}

export function mountCompactTable(table: HTMLTableElement | null) {
  if (!table) return;
  table.addEventListener('click', (event) => {
    const brief = (event.target as Element).closest('.row-brief');
    if (!brief) return;
    const open = brief.closest('tr')!.classList.toggle('is-open');
    brief.setAttribute('aria-expanded', String(open));
  });
  const rows = table.tBodies[0].rows;
  if (rows.length <= FIRST_ROWS + 2) return;
  [...rows].slice(FIRST_ROWS).forEach((row) => row.classList.add('is-more'));
  table.classList.add('is-cut');
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'button button--line table-more';
  button.setAttribute('aria-expanded', 'false');
  button.textContent = `Show all ${rows.length} operations`;
  button.addEventListener('click', () => {
    const cut = table.classList.toggle('is-cut');
    button.setAttribute('aria-expanded', String(!cut));
    button.textContent = cut ? `Show all ${rows.length} operations` : 'Show fewer';
    if (cut) table.scrollIntoView({ block: 'start' });
  });
  table.after(button);
}

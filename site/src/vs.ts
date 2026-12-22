// "Crater vs <competitor>" pages (/vs/<id>/) and their hub (/vs/): one row per
// operation of the home comparison, Crater's host time (the faster of CPU and
// GPU → CPU, as in the home table) against that one competitor at the largest
// fixture. Every figure comes from crater.json; nothing measured is typed here.
// Only the competitors' licence lines are words, checked against their
// licence pages (see RIVALS).
import { inline } from './lib/common';
import { rowBrief } from './lib/compact-table';
import { COMPETITORS, HARDWARE, featureById, features, greedyRow, leadBasis, ms, times, type Cell, type LaneRow } from './data/bench';
import data from './data/crater.json';

const project = (data as unknown as { project: { published: boolean; site: string; repository: string; install: string; crates: string; license: string } }).project;

const gpu = (data as unknown as { gpu: string }).gpu;

type Name = (typeof COMPETITORS)[number];

/** Licence facts, from each project's licence page (checked 2026-12-21). */
export const RIVALS: Record<Name, { id: string; license: string; url: string }> = {
  Manifold: { id: 'manifold', license: 'Apache-2.0: free for commercial use.', url: 'https://github.com/elalish/manifold' },
  MeshLib: { id: 'meshlib', license: 'Free for non-commercial use only; commercial use needs a paid licence.', url: 'https://meshlib.io/license/' },
  Trueform: { id: 'trueform', license: 'PolyForm Noncommercial; commercial use needs a paid licence.', url: 'https://github.com/polydera/trueform' },
};

/** Rows whose competitor call answers a different question: the time is shown
    with the reason, without a lead, and stays out of every count. Reasons are
    from benchmarks/reports/COMPETITOR_COVERAGE_W15_QUERIES.md. */
const NOT_LIKE_FOR_LIKE: Partial<Record<Name, Record<string, string>>> = {
  Manifold: {
    rays: 'Manifold’s `RayCast` collects and sorts every hit along each ray; Crater returns the first hit. The times are not like for like, so this row has no lead and is not counted.',
    refit: 'Manifold’s `RayCast` collects and sorts every hit along each ray; Crater returns the first hit. The times are not like for like, so this row has no lead and is not counted.',
  },
};

export interface VsRow {
  id: string;
  note: string;
  /** Set when the two calls answer different questions. */
  caveat?: string;
  feature: string;
  workload: string;
  crater: number;
  rival: Cell;
  lead: number | null;
}

export interface VsPage {
  id: string;
  name: Name | null;
  title: string;
  description: string;
  html: string;
}

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

/** The home comparison's operations, against one competitor. */
export function vsRows(name: Name): VsRow[] {
  const rows = features
    .map((entry) => ({ entry, f: featureById[entry.derived.comparisonId ?? entry.id] }))
    .filter(({ f }) => f.derived.giantRival && f.derived.giantHost)
    .map(({ entry, f }) => {
      const g: LaneRow = f.compare?.row ?? f.rows.Giant;
      const basis = leadBasis(g);
      const crater = Math.min(...[basis.cpu, basis.emit].filter((v): v is number => v != null));
      const exact = g.exact?.competitors[name];
      const rival = g.competitors[name] ?? 'n/a';
      const rivalMs = typeof exact === 'number' ? exact : typeof rival === 'number' ? rival : null;
      const caveat = NOT_LIKE_FOR_LIKE[name]?.[entry.id];
      return {
        id: entry.id,
        note: f.note ?? '',
        caveat,
        feature: f === entry ? f.name : `${entry.name} · ${f.name}`,
        workload: f.compare?.workload ?? f.workload,
        crater,
        rival,
        lead: rivalMs == null || caveat ? null : rivalMs / crater,
      };
    });
  // Rows with a lead first, then the ones without a comparable result.
  return [...rows.filter((r) => r.lead != null), ...rows.filter((r) => r.lead == null)];
}

const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

export function vsSummary(name: Name) {
  const rows = vsRows(name);
  const measured = rows.filter((r) => r.lead != null);
  const ahead = measured.filter((r) => r.lead! > 1);
  const missing = rows.filter((r) => r.rival === 'n/a');
  return { rows, measured: measured.length, ahead: ahead.length, missing: missing.length, median: measured.length ? median(measured.map((r) => r.lead!)) : null };
}

const cell = (v: Cell) => (typeof v === 'number' ? ms(v) : v === 'n/a' ? '<span class="na" title="No directly comparable result in this suite">no comparable result</span>' : '<span class="na">not measured</span>');

function table(name: Name, rows: VsRow[]): string {
  const body = rows
    .map(
      (r) => `<tr>
        <th scope="row"><a class="row-feature" href="./docs/${r.id === 'boolean' ? 'booleans' : r.id}/">${r.feature}</a>${rowBrief(esc(r.feature), `${ms(r.crater)} ms`, typeof r.rival === 'number' ? `${name} ${ms(r.rival)} ms` : `${name}: no result`)}<span class="row-workload" title="${esc(r.workload)}">${r.workload}</span>${r.caveat || r.note ? `<details class="vs-note"><summary>How it was measured</summary><p>${inline([r.caveat, r.note].filter(Boolean).join(' '))}</p></details>` : ''}</th>
        <td class="num num--key" data-label="Crater">${ms(r.crater)}</td>
        <td class="num" data-label="${name}">${cell(r.rival)}</td>
        <td class="num vs-ratio" data-label="Lead">${r.caveat ? '<span class="na">not like for like</span>' : r.lead == null ? '—' : times(r.lead)}</td>
      </tr>`,
    )
    .join('\n');
  return `<div class="table-scroll"><table class="compare-table vs-table">
      <caption>Median milliseconds at the largest fixture. Crater: the faster of CPU and GPU → CPU. Lead: ${name}’s time divided by Crater’s; below 1×, ${name} wins.</caption>
      <thead><tr><th scope="col">Operation</th><th scope="col" class="num">Crater</th><th scope="col" class="num">${name}</th><th scope="col" class="num">Lead</th></tr></thead>
      <tbody>${body}</tbody>
    </table></div>`;
}

const actions = `<p class="vs-actions">
      ${project.published ? `<a class="button button--dark" href="${project.repository}" target="_blank" rel="noopener">View on GitHub</a>` : '<a class="button button--dark" href="./editor/">Try your mesh</a>'}
      <a class="button button--line" href="./docs/">Read the docs</a>
      ${project.published ? `<code class="vs-install">${project.install}</code>` : ''}
    </p>`;

function rivalPage(name: Name): VsPage {
  const r = RIVALS[name];
  const s = vsSummary(name);
  const title = `Crater vs ${name}: mesh Boolean and geometry benchmarks`;
  const lead = s.median == null ? '' : `, median lead ${times(s.median)}`;
  const description = `Same meshes, same machine: Crater is faster than ${name} on ${s.ahead} of ${s.measured} operations compared${lead}. Full table, licenses and method.`;
  const losses = s.measured - s.ahead;
  const greedy = greedyRow();
  const greedyRival = greedy.rivals.find((x) => x.name === name);
  const html = `<header class="wrap vs-intro">
      <p class="vs-kicker"><a href="./vs/">Comparisons</a></p>
      <h1>Crater vs ${name}</h1>
      <p class="vs-lead">Same meshes, same machine, medians of repeated calls. Of the ${s.measured} operations measured against both, Crater is faster on <strong>${s.ahead}</strong>${lead}.${losses > 0 ? ` ${name} is faster on ${losses}; those rows are in the table too.` : ''}${greedyRival ? ` The table counts simplification by surface fitting. With <a href="./docs/simplify/">greedy simplification</a>, ${name} is ${times(greedy.crater / greedyRival.ms)} faster.` : ''}${s.missing ? ` ${s.missing} more ${s.missing === 1 ? 'operation has' : 'operations have'} no directly comparable ${name} result in this suite.` : ''}</p>
      ${actions}
    </header>
    <section class="wrap vs-section" aria-labelledby="vs-numbers">
      <h2 id="vs-numbers">Measured</h2>
      ${table(name, s.rows)}
      <p class="footnote">${esc(HARDWARE)} GPU: ${esc(gpu)}. Repeated calls on a prepared mesh exclude the first call’s preparation.</p>
    </section>
    <section class="wrap vs-section" aria-labelledby="vs-license">
      <h2 id="vs-license">License</h2>
      <dl class="vs-facts">
        <dt>Crater</dt><dd>MIT: free for any use, commercial included. ${project.published ? `<code>${project.install}</code>` : 'The package and source code are coming soon.'}</dd>
        <dt>${name}</dt><dd>${r.license} <a href="${r.url}" target="_blank" rel="noopener">Source</a></dd>
      </dl>
    </section>
    <section class="wrap vs-section" aria-labelledby="vs-where">
      <h2 id="vs-where">Where Crater runs</h2>
      <p>One Rust API in three modes: <strong>CPU</strong>, <strong>GPU → CPU</strong> (computed on the GPU, returned to CPU code) and <strong>GPU</strong> (results stay in GPU buffers, ready to draw). Metal, Vulkan and DirectX 12 through wgpu, and browsers through WebGPU and WebAssembly. No CUDA required.</p>
    </section>`;
  return { id: r.id, name, title, description, html };
}

function hubPage(): VsPage {
  const items = COMPETITORS.map((name) => {
    const s = vsSummary(name);
    return `<li><a href="./vs/${RIVALS[name].id}/"><strong>Crater vs ${name}</strong></a><span>Faster on ${s.ahead} of ${s.measured} operations measured against both${s.median == null ? '' : `, median lead ${times(s.median)}`}. ${name}: ${RIVALS[name].license}</span></li>`;
  }).join('\n');
  const html = `<header class="wrap vs-intro">
      <h1>Crater compared</h1>
      <p class="vs-lead">Crater measured against ${COMPETITORS.join(', ').replace(/, ([^,]*)$/, ' and $1')} on the same meshes and the same machine. Each page lists every operation in the comparison, with how it was measured.</p>
      ${actions}
    </header>
    <section class="wrap vs-section"><ul class="vs-list">${items}</ul></section>`;
  return {
    id: '',
    name: null,
    title: `Crater vs ${COMPETITORS.join(', ').replace(/, ([^,]*)$/, ' and $1')}: benchmarks`,
    description: `Crater compared with ${COMPETITORS.join(', ').replace(/, ([^,]*)$/, ' and $1')} on mesh Booleans and geometry operations, measured on the same meshes. MIT licensed.`,
    html,
  };
}

/** The hub first, then one page per competitor. */
export function vsPages(): VsPage[] {
  return [hubPage(), ...COMPETITORS.map(rivalPage)];
}

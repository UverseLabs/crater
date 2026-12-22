// The docs article and contents as HTML strings, from content.ts and
// crater.json. No DOM here: the page script (src/docs.ts) writes these into
// the document, and the build prerenders the same strings into the served
// HTML (src/prerender.ts), so the two cannot diverge.
import { escapeHtml } from '../lib/common';
import { caseTableById, COMPETITORS, crater, featureById, hostLane, ms, rate, rateSuffix, times, type Feature, type LaneKey, type Size } from '../data/bench';
import renders from '../data/renders.json';
import { resultsPerSecond } from '../data/rates.mjs';
import { caseMeasurementRows, caseRecommendation, renderCaseTable, renderLaneTable } from '../lib/tables';
import { fittedSimplification, pages, type DocPage } from './content';
import { creditLinks, creditsTable } from './credits';
import { highlightRust } from './highlight';
import { searchTitle } from './seo';

export const MODE_NAMES = { cpu: 'CPU', emit: 'GPU → CPU', resident: 'GPU' } as const;

/** {{facts.x}} / {{renders.hero.craters}} in prose, resolved from the data files. */
export function fill(text: string): string {
  return text.replace(/\{\{\s*([\w.]+)\s*\}\}/g, (_, path: string) => {
    const root = { ...crater, renders } as Record<string, unknown>;
    const v = path.split('.').reduce<unknown>((o, k) => (o as Record<string, unknown> | undefined)?.[k], root);
    // Tiny tolerances (2e-7) keep their exponent; toLocaleString would print 0.
    if (typeof v === 'number') return v !== 0 && Math.abs(v) < 1e-3 ? String(v) : v.toLocaleString('en-US');
    return String(v ?? '');
  });
}

/** **bold** and `code` in prose. */
function prose(text: string): string {
  return escapeHtml(fill(text))
    .replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>')
    .replace(/`([^`]+)`/g, '<code>$1</code>');
}

export interface NavOptions {
  /** A page's link: `#id` in the running page, a real URL in the served HTML. */
  href?: (page: DocPage) => string;
  /** Marks the pages with a live preview (`data-live-page`, for the QA scripts; not shown). */
  live?: (page: DocPage) => boolean;
}

/** The contents: both groups, the current page marked. */
export function navHtml(current: string, { href = (p) => `#${p.id}`, live = () => false }: NavOptions = {}): string {
  const groups = ['Start', 'Operations'] as const;
  return groups
    .map(
      (g) => `<p class="nav-group">${g === 'Start' ? 'Getting started' : 'Operations'}</p><ul>${pages
        .filter((p) => p.group === g)
        .map((p) => `<li><a href="${href(p)}"${p.id === current ? ' aria-current="page"' : ''}${live(p) ? ' data-live-page' : ''}>${p.title}</a></li>`)
        .join('')}</ul>`,
    )
    .join('');
}

/** Recommended mode per size, derived from the measured medians. */
function recommendation(f: Feature): string {
  const sizes = crater.sizes;
  if (sizes.some(size => f.rows[size].cpu == null)) {
    return '<p>Host timing comparisons await CPU measurements for the corrected implementation.</p>';
  }
  type Pick = { mode: string; ms: number; lane: LaneKey; fps: number | null };
  const host = (s: Size): Pick => {
    const r = f.rows[s];
    return hostLane(f, s) === 'cpu'
      ? { mode: 'CPU', ms: r.cpu!, lane: 'cpu', fps: r.fps.cpu }
      : { mode: 'GPU → CPU', ms: r.emit!, lane: 'emit', fps: r.fps.emit };
  };
  const draw = (s: Size): Pick => {
    const r = f.rows[s];
    if (r.resident == null) return host(s);
    if (f.compareScreenWithHostAt?.includes(s)) {
      const fallback = host(s);
      if (fallback.ms < r.resident) return fallback;
    }
    return r.cpu == null || r.resident <= r.cpu ? { mode: 'GPU', ms: r.resident, lane: 'resident', fps: r.fps.resident } : { mode: 'CPU', ms: r.cpu!, lane: 'cpu', fps: r.fps.cpu };
  };
  const cell = (pick: Pick) =>
    `<td><span class="rec-mode">${pick.mode}</span><span class="rec-ms">${ms(pick.ms)} ms${rate(pick.fps, pick.lane)}</span></td>`;
  return `<div class="table-scroll"><table class="rec-table">
    <caption>Recommended mode by mesh size: the fastest measured mode for where the result is needed.</caption>
    <thead><tr><th scope="col">Size</th><th scope="col">Result in host memory</th><th scope="col">Result on screen</th></tr></thead>
    <tbody>${sizes
      .map((s) => `<tr><th scope="row">${s}<span class="row-workload">${f.sizes[s]}</span></th>${cell(host(s))}${cell(draw(s))}</tr>`)
      .join('')}</tbody></table></div>`;
}

function modeCards(page: DocPage): string {
  if (!page.modes) return '';
  return `<div class="mode-cards">${(['cpu', 'emit', 'resident'] as const)
    .filter((k) => page.modes![k])
    .map((k) => {
      const m = page.modes![k]!;
      return `<section class="mode-card" aria-label="${MODE_NAMES[k]}">
        <h3>${MODE_NAMES[k]}</h3>
        <p class="best"><span>Best for</span> ${prose(m.best)}</p>
        <div class="code-wrap"><pre class="code" tabindex="0"><code>${highlightRust(fill(m.code))}</code></pre>
        <button class="code-copy" type="button" data-copy="${escapeHtml(fill(m.code))}"><span data-copy-label>Copy</span></button></div>
      </section>`;
    })
    .join('')}</div>`;
}

/** The call of a CPU-only operation, in the mode cards' form. */
function cpuCard(code: string): string {
  return `<div class="mode-cards"><section class="mode-card" aria-label="CPU">
    <h3>CPU</h3>
    <p class="best"><span>Runs on</span> the CPU, with the result in host memory.</p>
    <div class="code-wrap"><pre class="code" tabindex="0"><code>${highlightRust(fill(code))}</code></pre>
    <button class="code-copy" type="button" data-copy="${escapeHtml(fill(code))}"><span data-copy-label>Copy</span></button></div>
  </section></div>`;
}

/** How the GPU modes' answer relates to the CPU's, from the audit flag. */
function agreement(f: Feature): string {
  if (f.gpuBitExact && f.residentOutput === 'preparation') return '<p class="doc-agree is-same"><b>Same complete result on the host.</b> CPU and GPU → CPU return the same result, bit for bit.</p>';
  return f.gpuBitExact
    ? `<p class="doc-agree is-same"><b>Same answer, any mode.</b> ${
        f.rows.Giant.resident == null ? 'CPU and GPU → CPU return' : 'CPU, GPU → CPU and GPU return'
      } the same result, bit for bit.</p>`
    : '<p class="doc-agree"><b>GPU modes within tolerance.</b> The GPU computes in f32; its results agree with the CPU’s within the tolerance stated above, not bit for bit.</p>';
}

/** The "Choosing a mode" page: every operation's crossover in one table. */
function summaryTable(): string {
  const rows = crater.features
    .map((entry) => {
      const f = entry.id === 'simplify' ? featureById.simplifySurface : entry;
      const name = f === entry ? entry.name : `${entry.name} · ${f.name}`;
      const from = f.derived.gpuFromSize;
      return `<tr><th scope="row"><a href="#${pages.find((p) => p.data === entry.id)?.id ?? ''}">${name}</a></th>
        <td>${from ? `${from}<span class="row-workload">${f.sizes[from]}</span>` : crater.sizes.some(size => f.rows[size].cpu == null) ? 'CPU timing pending' : crater.sizes.some(size => hostLane(f, size) === 'emit') ? 'Varies by size' : 'CPU at every size'}</td>
        <td class="num">${ms(f.rows.Giant.emit)}${rate(f.rows.Giant.fps.emit, 'emit')}</td><td class="num">${ms(f.rows.Giant.resident)}${rate(f.rows.Giant.fps.resident, 'resident')}</td></tr>`;
    })
    .join('');
  return `<h2>Where GPU → CPU takes over</h2>
    <div class="table-scroll"><table class="lane-table">
    <caption>The smallest size from which GPU → CPU stays faster than CPU. Both GPU times are medians in ms for ${crater.fixtures.Giant}.</caption>
    <thead><tr><th scope="col">Operation</th><th scope="col">GPU → CPU from</th><th scope="col" class="num">GPU → CPU, Giant</th><th scope="col" class="num">GPU, Giant</th></tr></thead>
    <tbody>${rows}</tbody></table></div>`;
}

function pager(page: DocPage): string {
  const i = pages.findIndex(p => p.id === page.id);
  const prev = pages[i - 1];
  const next = pages[i + 1];
  return `<nav class="pager" aria-label="Previous and next">
    ${prev ? `<a href="#${prev.id}" rel="prev"><span>Previous</span>${prev.title}</a>` : '<span></span>'}
    ${next ? `<a href="#${next.id}" rel="next"><span>Next</span>${next.title}</a>` : ''}
  </nav>`;
}

export function articleHtml(page: DocPage): string {
  const f = page.data ? featureById[page.data] : undefined;
  const studyId = page.measurement ?? page.id;
  const measured = f ? renderLaneTable(f.id) : renderCaseTable(studyId);
  const recommended = f ? recommendation(f) : caseRecommendation(studyId);
  return `
    <p class="doc-group">${page.group === 'Start' ? 'Getting started' : 'Operation'}</p>
    <h1>${page.title}</h1>
    <p class="doc-lede">${prose(page.lede)}</p>
    ${page.id === 'simplify' ? `<div class="simplify-method" role="group" aria-label="Simplification algorithm">
      <button type="button" data-simplify-method="surface" aria-pressed="${f?.id === 'simplifySurface'}">Surface fitting</button>
      <button type="button" data-simplify-method="greedy" aria-pressed="${f?.id === 'simplify'}">Greedy</button>
    </div>` : ''}
    ${page.body.map((p) => `<p>${creditLinks(prose(p))}</p>`).join('')}
    ${(page.notes ?? []).map((n) => `<p class="doc-agree">${prose(n)}</p>`).join('')}
    ${page.agreement ? `<p class="doc-agree${page.agreementSame ? ' is-same' : ''}">${prose(page.agreement)}</p>` : f && page.agreement === undefined ? agreement(f) : ''}
    ${recommended ? `<h2>Recommended mode</h2>${recommended}` : ''}
    ${page.modes ? `<h2>${page.modes.resident ? 'The three calls' : 'The two calls'}</h2>${modeCards(page)}` : ''}
    ${page.cpuCode ? `<h2>The call</h2>${cpuCard(page.cpuCode)}` : ''}
    ${measured ? `<h2>Measured</h2>${measured}` : ''}
    ${page.id === 'modes' ? summaryTable() : ''}
    ${page.id === 'credits' ? creditsTable((feature) => pages.find((p) => p.group === 'Operations' && p.live === feature)) : ''}
    ${pager(page)}
  `;
}

/** The page's tab title, as the running page sets it. */
export function pageTitle(page: DocPage): string {
  return searchTitle(page.id, page.title);
}

/** Plain text of a prose string: tokens filled, markup marks dropped. */
export function plain(text: string): string {
  return fill(text)
    .replace(/\*\*([^*]+)\*\*/g, '$1')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/\[([^\]]+)\]\((https:\/\/[^)\s]+)\)/g, '$1');
}

/** The page's description for search and sharing: its lede. */
export function pageDescription(page: DocPage): string {
  return plain(page.lede);
}

// ---------------------------------------------------------------- Markdown
// The same pages as plain Markdown (llms-full.txt): prose, calls and the
// measured tables, from the same content and data as the HTML.

const md = (text: string) => fill(text);
const cellMs = (v: number | null | undefined) => (v == null ? '—' : ms(v) + rateSuffix(resultsPerSecond(v)));

function measuredMarkdown(f: Feature): string {
  const features = f.id === 'simplify' ? [f] : [f, ...(f.variants ?? [])];
  const shown = features.flatMap(feature => {
    const prefix = features.length > 1 ? feature.name + ' · ' : '';
    return [
      ...crater.sizes.map(size => ({ feature, label: `${prefix}${size} (${feature.sizes[size]})`, r: feature.rows[size] })),
      ...(feature.compare ? [{ feature, label: `${prefix}Giant (${feature.compare.size})`, r: feature.compare.row }] : []),
    ];
  });
  // The plain-text reference keeps every competitor: its figure, "not measured" or "—" (no such operation).
  const names = [...COMPETITORS];
  const head = ['Size', 'CPU', 'GPU → CPU', 'GPU', ...names];
  const rows = shown.map(({ feature, label, r }) => [
    label,
    r.cpu == null ? 'pending' : cellMs(r.cpu),
    cellMs(r.emit),
    cellMs(r.resident),
    ...names.map((n) => {
      const c = r.competitors[n];
      return typeof c === 'number' ? `${feature.derivedCompetitors.includes(n) ? '≈' : ''}${cellMs(c)}` : c === 'n/a' ? '—' : 'not measured';
    }),
  ]);
  const rival = f.derived.giantRival;
  return [
    '### Measured (median ms)',
    '',
    plain(f.caption),
    '',
    `| ${head.join(' | ')} |`,
    `| ${head.map(() => '---').join(' | ')} |`,
    ...rows.map((r) => `| ${r.join(' | ')} |`),
    '',
    ...(f.derived.leadsAtGiant && rival ? [`At Giant, ${f.condition ? `for ${f.condition}, ` : ''}${f.derived.giantHost === 'cpu' ? 'CPU' : 'GPU → CPU'} is ${times(rival.lead)} faster than ${rival.name}.`, ''] : []),
    ...(f.tableNote ? [plain(f.tableNote), ''] : []),
  ].join('\n');
}

/** One docs page as Markdown. */
export function pageMarkdown(page: DocPage): string {
  const f = page.data ? featureById[page.data] : undefined;
  const agree = page.agreement !== undefined
    ? md(page.agreement)
    : f
      ? f.gpuBitExact
        ? f.residentOutput === 'preparation'
          ? '**Same complete result on the host.** CPU and GPU → CPU return the same result, bit for bit.'
          : `**Same answer, any mode.** ${f.rows.Giant.resident == null ? 'CPU and GPU → CPU return' : 'CPU, GPU → CPU and GPU return'} the same result, bit for bit.`
        : '**GPU modes within tolerance.** The GPU computes in f32; its results agree with the CPU’s within the tolerance stated above, not bit for bit.'
      : '';
  const calls = page.modes
    ? [
        page.modes.resident ? '### The three calls' : '### The two calls',
        '',
        ...(['cpu', 'emit', 'resident'] as const)
          .filter((k) => page.modes![k])
          .flatMap((k) => [`**${MODE_NAMES[k]}.** Best for: ${md(page.modes![k]!.best)}`, '', '```rust', fill(page.modes![k]!.code), '```', '']),
      ]
    : [];
  const cpuCall = page.cpuCode ? ['### The call (CPU)', '', '```rust', fill(page.cpuCode), '```', ''] : [];
  const study = !f && caseTableById[page.measurement ?? page.id];
  const cases = study ? [
    '### Measured', '', plain(study.caption), '',
    '| Case | CPU | GPU → CPU | GPU | Fastest competitor | Lead |',
    '| --- | --- | --- | --- | --- | --- |',
    ...caseMeasurementRows(study).map(row => {
      const lanes = (['cpu', 'emit', 'resident'] as const).map(lane => row[lane] + rateSuffix(row.fps[lane]));
      const peer = [row.peerTime + rateSuffix(row.fps.rival), row.peer].filter(Boolean).join(' · ');
      const cells = [row.label, ...lanes, peer, row.lead];
      return `| ${cells.map(text => plain(text).replaceAll('|', '\\|')).join(' | ')} |`;
    }), '',
  ] : [];
  const title = f?.id === 'simplify' ? 'Mesh simplification · Greedy' : f?.id === 'simplifySurface' ? 'Mesh simplification · Surface fitting' : page.title;
  const first = f?.id === 'simplify' ? [pageMarkdown(fittedSimplification), ''] : [];
  return [...first, `## ${title}`, '', md(page.lede), '', ...page.body.flatMap((p) => [md(p), '']), ...(page.notes ?? []).flatMap((n) => [md(n), '']), ...(agree ? [agree, ''] : []), ...calls, ...cpuCall, ...(f ? [measuredMarkdown(f), ''] : []), ...cases]
    .join('\n')
    .trimEnd();
}

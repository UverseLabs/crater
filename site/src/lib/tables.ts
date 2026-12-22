// The site's tables as HTML strings. Compact by rule: Crater's modes against
// ONE competitor figure per row, the fastest of Trueform, MeshLib and
// Manifold measured there, named next to its number. build-data picks it
// (`rival` of each row); the other competitors' figures stay in crater.json
// and in the benchmark documents the source line names.
import { mountCompactTable, rowBrief } from './compact-table';
import { caseTableById, comparisonTime, compareRows, cpuMs, leadBasis, COMPETITOR_LIST, crater, featureById, greedyText, hostLane, ms, rate, smallRows, times, type Rival, type Size, type Feature, type CaseTable, type TimedComparison } from '../data/bench';
import { inline } from './common';
import { resultsPerSecond } from '../data/rates.mjs';
import { lightKm } from './light';

const approx = (derived: boolean) => (derived ? '<span class="approx" title="Crater’s median times the printed ratio">≈</span>' : '');

/** The words for a row without a competitor figure. */
export const NO_COMPETITOR = 'No directly comparable result in this suite';

/** The one competitor cell of a row: "61.8 · Trueform", or why there is none. */
function rivalCell(rival: Rival, derived: (name: string) => boolean, fastest = false): string {
  const head = ' data-label="Fastest competitor"';
  if (rival.state === 'none') return `<td class="num rival rival--none"${head}>${NO_COMPETITOR}</td>`;
  if (rival.state === 'not measured') return `<td class="num rival nm"${head}>not measured</td>`;
  return `<td class="num rival${fastest ? ' num--key' : ''}"${head}>${approx(derived(rival.name!))}${ms(rival.ms)}<span class="num-label"> · ${rival.name}</span>${rate(resultsPerSecond(rival.ms), 'rival')}</td>`;
}

function measurementNotes(note?: string | null): string {
  return note ? `<details class="table-source"><summary>How this was measured</summary><p>${inline(note)}</p></details>` : '';
}

/** The mark of a row whose GPU modes return the CPU's answer bit for bit (one legend line explains it). */
function sameMark(gpuBitExact: boolean, residentOutput: 'complete' | 'preparation'): string {
  if (!gpuBitExact) return '';
  const title = residentOutput === 'preparation' ? 'CPU and GPU → CPU return the same complete result, bit for bit' : 'Same answer, any mode: the GPU modes return the CPU’s answer bit for bit';
  return `<span class="row-same" title="${title}" aria-label="${title}">≡</span>`;
}

/** Every measured Giant comparison. Only results delivered to the host compete. */
export function compareTableHtml(): string {
  const sub = (...parts: string[]) => {
    const shown = parts.filter(Boolean);
    return shown.length ? `<span class="num-sub">${shown.join(' · ')}</span>` : '';
  };
  const brief = (row: (typeof compareRows)[number]) =>
    rowBrief(row.feature, `${ms(row[row.host])} ms`, typeof row.rival.ms === 'number' ? `${row.rival.name} ${ms(row.rival.ms)} ms` : 'no competitor');
  const rows = compareRows
    .map((row, i) => {
      const mark = (lane: 'cpu' | 'emit') => row.host === lane && row.lead >= 1 ? ' num--key' : '';
      const distance = row.emit == null ? '' : `<span class="num-light" title="How far light travels in that time">${lightKm(row.emit)} km</span>`;
      return `<tr>
        <th scope="row"><span class="row-feature">${row.feature}<a class="fn" href="#cn-${i + 1}" aria-label="Note ${i + 1}">${i + 1}</a>${sameMark(row.gpuBitExact, row.residentOutput)}</span>${brief(row)}<span class="row-workload" title="${row.workload}">${row.workload}</span></th>
        <td class="num${mark('cpu')}" data-label="CPU">${cpuMs(row.cpu)}${sub(rate(row.fps.cpu, 'cpu'))}</td>
        <td class="num${mark('emit')}" data-label="GPU → CPU">${ms(row.emit)}${sub(rate(row.fps.emit, 'emit'), distance)}</td>
        <td class="num" data-label="GPU">${ms(row.resident)}${sub(rate(row.fps.resident, 'resident'))}</td>
        ${rivalCell(row.rival, (n) => row.derived.includes(n), row.lead <= 1)}
        <td class="num lead" data-label="Lead">${times(row.lead)}</td>
      </tr>`;
    })
    .join('');
  return `<table class="compare-table">
    <caption class="sr">Median milliseconds by operation and execution mode, against the fastest competitor measured</caption>
    <thead>
      <tr><th scope="col">Operation</th><th scope="col" class="num">CPU</th><th scope="col" class="num">GPU → CPU</th><th scope="col" class="num">GPU</th><th scope="col" class="num">Fastest competitor</th><th scope="col" class="num">Lead</th></tr>
    </thead>
    <tbody>${rows}</tbody>
  </table>`;
}

/** Under the table: one quiet key line; everything else (how to read the
    columns, what was measured against what, the counts, every row's note) sits in a single closed disclosure. */
export function compareNotesHtml(): string {
  const s = crater.scoreboard;
  return `<p class="notes-key">≡ same answer in every mode, bit for bit · small figures: results per second, and how far light travels meanwhile · each row’s number leads to its note.</p>${greedyText() ? `
    <p class="notes-key">Simplification is counted by surface fitting. Crater’s <a href="./docs/simplify/">greedy simplification</a> loses: ${greedyText()}.</p>` : ''}
    <details class="notes-fold">
      <summary><span>Notes</span><span class="notes-count">${compareRows.length} rows</span></summary>
      <p class="notes-legend">Lead is the fastest measured time from ${COMPETITOR_LIST} divided by Crater’s best CPU or GPU → CPU time. Below 1×, the competitor wins. GPU-only results stay on the device and are excluded. ${s.awaiting} pending · ${s.onlyCrater} without a direct comparison. Remeshing, distances between meshes, intersection graphs, surface reconstruction and enclosed volumes aren’t in this table: there a competitor is faster, and their pages show by how much.</p>
      <ol class="notes">${compareRows
        .map((row, i) => `<li id="cn-${i + 1}"><b>${row.feature}.</b> ${inline(row.note ?? '')}</li>`)
        .join('')}</ol>
      <p class="notes-legend">≈ : calculated from Crater’s median and the measured ratio. fps: 1000 ÷ the time in ms for the operation or step shown. GPU rates in the table count complete results on the device. GPU → CPU counts complete results delivered to host memory. km: how far light travels in Crater’s GPU → CPU time. ≡ : the GPU modes return the CPU’s answer bit for bit for the modes marked. See each operation’s docs for other output guarantees.</p>
    </details>`;
}

/** Fills the comparison (unless the served HTML already holds it, prerendered
    from the same functions) and wires the notes: a row's footnote number
    opens the disclosure before it jumps. */
export function renderCompare(target: HTMLElement, notes: HTMLElement) {
  if (!target.firstElementChild) target.innerHTML = compareTableHtml();
  if (!notes.firstElementChild) notes.innerHTML = compareNotesHtml();

  mountCompactTable(target.querySelector('.compare-table'));
  const fold = notes.querySelector<HTMLDetailsElement>('details')!;
  const isNote = (hash: string) => /^#cn-\d+$/.test(hash);
  target.addEventListener('click', (event) => {
    const link = (event.target as Element).closest<HTMLAnchorElement>('a.fn');
    if (link && isNote(link.hash)) fold.open = true;
  });
  const reveal = () => {
    if (!isNote(location.hash)) return;
    fold.open = true;
    document.querySelector(location.hash)?.scrollIntoView();
  };
  window.addEventListener('hashchange', reveal);
  reveal();
}

/** Small meshes on the CPU path, where it leads the fastest competitor. */
export function smallTableHtml(): string {
  const rows = smallRows
    .map(
      (row) => `<tr>
      <th scope="row"><span class="row-feature">${row.feature}</span><span class="row-workload">${row.size}</span></th>
      <td class="num num--key">${ms(row.cpu)}${rate(row.cpuFps, 'cpu')}</td>
      <td class="num">${approx(row.competitor.derived)}${ms(row.competitor.ms)}<span class="num-label">${row.competitor.name}</span>${rate(resultsPerSecond(row.competitor.ms), 'rival')}</td>
    </tr>`,
    )
    .join('');
  return `<table class="small-table">
    <caption>Small meshes on Crater’s CPU path, median ms</caption>
    <thead><tr><th scope="col">Operation</th><th scope="col" class="num num--key">Crater CPU</th><th scope="col" class="num">Fastest competitor</th></tr></thead>
    <tbody>${rows}</tbody>
  </table>`;
}

export function renderSmall(target: HTMLElement) {
  if (!target.firstElementChild) target.innerHTML = smallTableHtml();
}

function measuredHeader(firstColumn: 'Size' | 'Case'): string {
  return `<thead><tr><th scope="col">${firstColumn}</th>${['CPU', 'GPU → CPU', 'GPU', 'Fastest competitor', 'Lead']
    .map(label => `<th scope="col" class="num">${label}</th>`).join('')}</tr></thead>`;
}

function laneRows(f: Feature, labelVariant: boolean): string {
  const rowsShown = [...crater.sizes.map((s) => ({ label: s as string, workload: f.sizes[s], r: f.rows[s] })), ...(f.compare ? [{ label: 'Giant', workload: f.compare.size, r: f.compare.row }] : [])];
  return rowsShown
    .map(({ label, workload, r }) => {
      // Bold marks the recommended host mode, or the faster lane on the extra workload.
      const pick = f.compare && r === f.compare.row ? (r.cpu != null && (r.emit == null || r.cpu <= r.emit) ? 'cpu' : 'emit') : hostLane(f, label as Size);
      const mark = (lane: 'cpu' | 'emit') => (lane === pick ? ' num--best' : '');
      // The size table's own rows only: the heavier `compare` row is never level.
      const level = !f.compare || r !== f.compare.row ? f.levelAt?.includes(label as Size) : false;
      // A size where GPU → CPU's faster median is too thin to recommend (`cpuPreferredAt`): the lead is the CPU mode's.
      const cpuOnly = (!f.compare || r !== f.compare.row) && !!f.cpuPreferredAt?.includes(label as Size);
      const basis = leadBasis(r);
      const hostTime = basis.cpu == null ? basis.emit : cpuOnly || basis.emit == null ? basis.cpu : Math.min(basis.cpu, basis.emit);
      const lead =
        r.rival.state !== 'measured' || hostTime == null
          ? '<td class="num na" data-label="Lead">—</td>'
          : level
            ? '<td class="num" data-label="Lead" title="Within run-to-run noise of each other">level</td>'
            : `<td class="num" data-label="Lead">${times(basis.rival! / hostTime)}</td>`;
      return `<tr><th scope="row">${label}<span class="row-workload">${labelVariant ? inline(f.name) + ' · ' : ''}${workload}</span></th>
        <td class="num${mark('cpu')}" data-label="CPU">${cpuMs(r.cpu)}${rate(r.fps.cpu, 'cpu')}</td>
        <td class="num${mark('emit')}" data-label="GPU → CPU">${ms(r.emit)}${rate(r.fps.emit, 'emit')}</td>
        <td class="num" data-label="GPU">${ms(r.resident)}${rate(r.fps.resident, 'resident')}</td>
        ${r.rival.state === 'none' ? '<td class="num rival na" data-label="Fastest competitor">—</td>' : rivalCell(r.rival, n => f.derivedCompetitors.includes(n))}${lead}
      </tr>`;
    })
    .join('');
}

/** One measured table per feature, including the measured rows of its variants. */
export function renderLaneTable(id: string): string {
  const f = featureById[id];
  if (!f) return '';
  const features = f.id === 'simplify' ? [f] : [f, ...(f.variants ?? [])];
  const offered = features.some(v => Object.values(v.rows).some(r => r.rival.state !== 'none') || (v.compare && v.compare.row.rival.state !== 'none'));
  const notes = features.flatMap(v => {
    if (features.length === 1) return v.tableNote ? [v.tableNote] : [];
    return [v.caption, v.tableNote].filter(Boolean);
  });
  const caption = features.length === 1 ? inline(f.caption) + ' ' : '';
  return `<div class="table-scroll"><table class="lane-table lane-table--stack">
    <caption>${caption}Median ms; bold marks the recommended host-facing mode.</caption>
    ${measuredHeader('Size')}
    ${features.map(v => `<tbody>${laneRows(v, features.length > 1)}</tbody>`).join('')}</table></div>
    ${offered ? '' : `<p class="table-note">${NO_COMPETITOR}.</p>`}
    ${measurementNotes(notes.join(' '))}`;
}

export function caseMeasurementRows(t: CaseTable | TimedComparison) {
  if (t.kind === 'comparison') {
    return t.rows.map(r => {
      const useEmit = r.emitMs != null && (r.current == null || r.emitMs < r.current);
      const hostMs = useEmit ? r.emitMs : r.current;
      const comparedMs = t.peerComparedWithCpuOnly ? r.current : hostMs;
      return {
        label: r.label, useEmit, hostAvailable: hostMs != null,
        fps: {
          cpu: resultsPerSecond(r.current), emit: resultsPerSecond(r.emitMs),
          resident: resultsPerSecond(r.residentMs), rival: resultsPerSecond(r.rivalMs),
        },
        cpu: r.current == null ? comparisonTime(null, r.currentStatus) : comparisonTime(r.current) + ' ms',
        emit: r.emitMs == null ? 'n/a' : comparisonTime(r.emitMs) + ' ms',
        resident: r.residentMs == null ? 'n/a' : comparisonTime(r.residentMs) + ' ms',
        peer: r.competitor,
        peerTime: r.rivalMs == null ? comparisonTime(null, r.rivalStatus) : comparisonTime(r.rivalMs) + ' ms',
        lead: comparedMs != null && comparedMs > 0 && r.rivalMs != null ? times(r.rivalMs / comparedMs) : '—',
      };
    });
  }
  return t.rows.map(r => ({
    label: r.label,
    fps: {
      cpu: resultsPerSecond(r.crater, t.unit), emit: resultsPerSecond(r.emit, t.unit),
      resident: resultsPerSecond(r.resident, t.unit), rival: resultsPerSecond(r.rival.ms, t.unit),
    },
    cpu: `${ms(r.crater)} ${t.unit}`,
    useEmit: r.emit != null && r.emit < r.crater, hostAvailable: true,
    emit: r.emit == null ? 'n/a' : `${comparisonTime(r.emit)} ${t.unit}`,
    resident: r.resident == null ? 'n/a' : `${comparisonTime(r.resident)} ${t.unit}`,
    peer: r.rival.name,
    peerTime: r.rival.ms == null ? (r.rival.state === 'none' ? '—' : 'not measured') : `${ms(r.rival.ms)} ${t.unit}`,
    lead: r.lead == null ? '—' : times(r.lead),
  }));
}

/** Offer an on-screen mode only when complete drawable geometry was timed. */
export function caseRecommendation(id: string): string {
  const t = caseTableById[id];
  if (t?.kind !== 'comparison' || !t.rows.some(r => r.emitMs != null || r.residentMs != null)) return '';
  const rows = caseMeasurementRows(t).map(r => {
    const cell = (mode: string, lane: 'cpu' | 'emit' | 'resident') =>
      `<td><span class="rec-mode">${mode}</span><span class="rec-ms">${inline(r[lane])}${rate(r.fps[lane], lane)}</span></td>`;
    const host = !r.hostAvailable ? '<td>—</td>' : r.useEmit ? cell('GPU → CPU', 'emit') : cell('CPU', 'cpu');
    const draw = r.resident === 'n/a' ? '<td>—</td>' : cell('GPU', 'resident');
    return `<tr><th scope="row">${inline(r.label)}</th>${host}${draw}</tr>`;
  });
  return `<div class="table-scroll"><table class="rec-table">
    <caption>Recommended mode by case and result location.</caption>
    <thead><tr><th scope="col">Case</th><th scope="col">Result in host memory</th><th scope="col">Result on screen</th></tr></thead>
    <tbody>${rows.join('')}</tbody></table></div>`;
}

/** Primary measurements for named cases. */
export function renderCaseTable(id: string): string {
  const t = caseTableById[id];
  if (!t) return '';
  const rows = caseMeasurementRows(t).map(r => `<tr><th scope="row">${inline(r.label)}</th>
    <td class="num${r.useEmit ? '' : ' num--best'}" data-label="CPU">${inline(r.cpu)}${rate(r.fps.cpu, 'cpu')}</td>
    <td class="num${r.useEmit ? ' num--best' : ''}" data-label="GPU → CPU">${inline(r.emit)}${rate(r.fps.emit, 'emit')}</td><td class="num" data-label="GPU">${inline(r.resident)}${rate(r.fps.resident, 'resident')}</td>
    <td class="num rival" data-label="Fastest competitor">${inline(r.peerTime)}${r.peer ? `<span class="num-label">${inline(r.peer)}</span>` : ''}${rate(r.fps.rival, 'rival')}</td>
    <td class="num" data-label="Lead">${inline(r.lead)}</td></tr>`).join('');
  return `<div class="table-scroll"><table class="lane-table lane-table--stack lane-table--case">
    <caption>${inline(t.caption)}</caption>
    ${measuredHeader('Case')}
    <tbody>${rows}</tbody></table></div>${measurementNotes(t.note)}`;
}

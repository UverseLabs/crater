import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';
import { resultsPerSecond, fpsText } from '../src/data/rates.mjs';
import { measurementDateAt, lineOffset, completeResultLane, measuredResidentLocator, assertComparableLocator } from './lib/provenance.mjs';
import { locate, parseTables } from './lib/mdtables.mjs';

const original = '# Benchmark\n\n## Measured (2026-11-09)\n### Native\n| Case | median |\n|---|---|\n| Huge x1 | 1.25 |\n';
const appended = original + '\n## Rejected experiment (2026-11-14)\n| Case | median |\n|---|---|\n| Huge x1 | 0.01 |\n';
const loc = { section: /^measured/, row: 'Huge x1', col: /^median$/ };
for (const source of [original, appended]) {
  const cell = locate(parseTables(source), loc);
  assert.equal(cell.value, 1.25);
  assert.equal(measurementDateAt(source, lineOffset(source, cell.line)), '2026-11-09');
}
const prose = /Huge x1 \| (1\.25)/.exec(appended);
assert.equal(measurementDateAt(appended, prose.index + prose[0].length), '2026-11-09');
const undated = '# No measurement date\nValue: 1.25\n';
assert.equal(measurementDateAt(undated, undated.length), null);
const sibling = '# Benchmark\n## Old run (2026-11-09)\nvalue\n## Undated run\nvalue\n';
assert.equal(measurementDateAt(sibling, sibling.length), null);
const nested = '# Run (2026-11-07)\n## Remeasured (2026-11-09)\nvalue\n';
assert.equal(measurementDateAt(nested, nested.length), '2026-11-09');
const ambiguous = '# Run 2026-11-07 to 2026-11-09\nvalue\n';
assert.equal(measurementDateAt(ambiguous, ambiguous.length), null);
for (const [open, body, close] of [
  ['```md', '# Example (2026-12-31)', '```'],
  ['~~~md', '# Example (2026-12-31)', '~~~'],
  ['````md', '```\n# Example (2026-12-31)\n```', '````'],
  ['   ~~~md', '# Example (2026-12-31)', '   ~~~~'],
]) {
  const fenced = `# Benchmark\n## Measured (2026-11-09)\n${open}\n${body}\n${close}\nValue: 1.25\n`;
  assert.equal(measurementDateAt(fenced, fenced.length), '2026-11-09');
}
const commented = '# Benchmark\n## Measured (2026-11-09)\n<!--\n# Unpublished proposal (2099-12-31)\n-->\nvalue = 1.25\n';
assert.equal(measurementDateAt(commented, commented.length), '2026-11-09');
const inlineComment = '# Benchmark\n## Measured (2026-11-09) <!-- proposal 2099-12-31 -->\nvalue = 1.25\n';
assert.equal(measurementDateAt(inlineComment, inlineComment.length), '2026-11-09');
const codeComment = '# Benchmark\n```html\n<!-- an example\n```\n## Measured (2026-11-09)\nvalue = 1.25\n';
assert.equal(measurementDateAt(codeComment, codeComment.length), '2026-11-09');
assert.equal(completeResultLane('resident', 'preparation'), false);
assert.equal(completeResultLane('emit', 'preparation'), true);
assert.equal(completeResultLane('resident', 'complete'), true);
assert.throws(() => assertComparableLocator({ comparisonEligible: false, optional: true }, 'offset'), /ineligible output contract/);
assert.throws(() => assertComparableLocator({ product: [{ comparisonEligible: false, col: 'median' }, { col: 'ratio' }] }, 'offset'), /ineligible output contract/);
assert.throws(() => assertComparableLocator({ product: [{ col: 'median' }, { product: [{ comparisonEligible: false }] }] }, 'offset'), /ineligible output contract/);
assert.doesNotThrow(() => assertComparableLocator({}, 'matched output'));

const data = JSON.parse(readFileSync(new URL('../src/data/crater.json', import.meta.url), 'utf8'));
// Rates follow the measured numeric time, including slow calls and sub-ms cases.
for (const [value, unit, expected] of [
  [100, 'ms', 10], [125, 'ms', 8], [8690.46735, 'ms', 0.115],
  [200, 'µs', 5000], [250, 'ns', 4000000],
]) assert.equal(resultsPerSecond(value, unit), expected);
for (const invalid of [null, undefined, 0, -1, NaN, Infinity, 'n/a']) assert.equal(resultsPerSecond(invalid), null);
assert.equal(fpsText(resultsPerSecond(294247)), '0.0034');
assert.equal(fpsText(resultsPerSecond(250, 'ns')), '4M');
for (const f of data.features.flatMap(feature => [feature, ...feature.variants])) {
  const rows = [...Object.values(f.rows), ...(f.compare ? [f.compare.row] : []), ...(f.modes ? data.sizes.map(s => f.modes[s]) : [])];
  for (const row of rows) {
    for (const lane of ['cpu', 'emit', 'resident']) {
      assert.equal(row.fps[lane], row[lane] > 0 ? Number((1000 / row[lane]).toPrecision(3)) : null, `${f.id} ${lane}`);
    }
  }
}
const completed = { file: 'completed.md', row: 'Small x1', col: /^resident$/ };
const partial = { id: 'partial', residentOutput: 'preparation', lanes: { resident: { file: 'seeding.md' } }, completedResident: { Small: completed } };
assert.equal(measuredResidentLocator(partial, 'Small'), completed);
for (const size of ['Medium', 'Huge', 'Giant']) assert.equal(measuredResidentLocator(partial, size), null);
assert.throws(() => measuredResidentLocator({ ...partial, completedResident: { Small: { row: 'Small' } } }, 'Small'), /needs file, row and column/);
const slice = data.features.find(f => f.id === 'slice');
assert.equal(slice.residentOutput, 'complete');
assert.ok(data.agreement.sameAnswer.includes('slice'));
assert.ok(!data.agreement.preparation.includes('slice'));
const pairedFeatures = data.features.flatMap(feature => [feature, ...feature.variants]);
let pairs = 0;
for (const feature of pairedFeatures) {
  for (const [size, row] of Object.entries(feature.rows)) {
    if (row.resident != null) {
      assert.equal(feature.residentOutput, 'complete', feature.id);
      assert.ok(!feature.emitOnCpu.includes(size), feature.id);
      assert.ok(row.emit != null && row.emit >= row.resident, `${feature.id} ${size}: review GPU clocks`);
    }
    if (!row.pairedSource) continue;
    pairs++;
    assert.ok(data.sources[row.pairedSource] && row.pairedSource === row.residentSource);
    const tied = row.emit === row.resident && ['cleanup', 'measure', 'fidelity'].includes(feature.id);
    assert.ok(row.resident > 0 && (row.emit > row.resident || tied), `${feature.id} ${size}: fence before download`);
  }
}
assert.equal(pairs, 97);
const boolean = pairedFeatures.find(f => f.id === 'boolean');
for (const lane of ['cpu', 'emit', 'resident']) {
  assert.equal(data.lead[lane], boolean.rows.Giant[lane], 'the lead and measured row must use the same Giant Boolean');
}
assert.equal(data.lead.source, boolean.rows.Giant.pairedSource);
const missing = pairedFeatures.find(f => f.id === 'minkowski');
for (const size of ['Huge', 'Giant']) {
  assert.equal(missing.rows[size].resident, null);
  assert.equal(missing.rows[size].emit, null);
}
for (const f of data.features.flatMap(feature => [feature, ...feature.variants])) {
  if (f.residentOutput !== 'preparation') continue;
  for (const [size, row] of Object.entries(f.rows)) {
    if (row.residentSource) {
      assert.ok([f.source, ...f.laneSources, ...Object.values(f.competitorSources)].includes(row.residentSource) && data.sources[row.residentSource], f.id);
      assert.ok(Number.isFinite(row.resident) && row.resident > 0, f.id);
    } else {
      assert.equal(row.resident, null, f.id);
      assert.equal(row.fps.resident, null, f.id);
    }
    if (f.modes) assert.equal(f.modes[size].resident, row.resident, f.id);
  }
  if (f.compare) assert.equal(f.compare.row.resident, null, f.id);
}
for (const [id, partialSource] of [
  ['repair', 'benchmarks/reports/COMPETITOR_COVERAGE_W15_PROCESSING.md'],
  ['outliers', 'benchmarks/reports/GPU_STATISTICAL_OUTLIER_SCREEN.md'],
]) {
  const feature = data.features.find(f => f.id === id);
  for (const row of Object.values(feature.rows)) {
    if (row.resident !== null) {
      assert.ok(row.resident > 0 && data.sources[row.residentSource], `${id}: a completed resident result needs its own measured source`);
      assert.notEqual(row.residentSource, partialSource, `${id}: the historical fence precedes host completion`);
    }
    assert.ok(row.emit > 0, `${id}: retain the complete host result`);
  }
}
for (const source of Object.values(data.sources)) {
  assert.equal(source.measured, source.measurementDates.at(-1) ?? null);
}
const home = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
const docs = readFileSync(new URL('../src/docs/content.ts', import.meta.url), 'utf8');
assert.doesNotMatch(home + docs, /Every GPU operation in Crater works this way|Anything that ends on screen|fastest way to a picture at every size|Each GPU-accelerated operation has three entry points/);
assert.match(home, /light travels \{\{ km:boolean\.modes\.Giant\.resident \}\} (?:km|kilometres)/);
const server = await createServer({
  root: fileURLToPath(new URL('../', import.meta.url)),
  configFile: false,
  server: { middlewareMode: true, hmr: false, ws: false, watch: null },
  optimizeDeps: { noDiscovery: true, include: [] },
  appType: 'custom',
});
try {
  const { docs: renderDocs, home: renderHome, llmsFullTxt } = await server.ssrLoadModule('/src/prerender.ts');
  const { caseMeasurementRows } = await server.ssrLoadModule('/src/lib/tables.ts');
  const probe = { kind: 'comparison', rows: [
    { label: 'complete', current: 8, rivalMs: 4, emitMs: 2, residentMs: 0.125 },
    { label: 'resident only', current: 8, rivalMs: 4, residentMs: 0.125 },
    { label: 'unmeasured', current: null, rivalMs: 4 },
  ] };
  const [complete, resident, missing] = caseMeasurementRows(probe);
  assert.deepEqual([complete.useEmit, complete.emit, complete.resident, complete.lead], [true, '2 ms', '0.125 ms', '2.0×']);
  assert.deepEqual(complete.fps, { cpu: 125, emit: 500, resident: 8000, rival: 250 });
  assert.deepEqual(missing.fps, { cpu: null, emit: null, resident: null, rival: 250 });
  const [separate] = caseMeasurementRows({ ...probe, peerComparedWithCpuOnly: true });
  assert.deepEqual([separate.useEmit, separate.emit, separate.lead], [true, '2 ms', '0.5×']);
  assert.deepEqual([resident.useEmit, resident.emit, resident.lead], [false, 'n/a', '0.5×']);
  assert.deepEqual([missing.hostAvailable, missing.emit, missing.resident, missing.lead], [false, 'n/a', 'n/a', '—']);
  const { pages } = renderDocs();
  const { compare, small, notes } = renderHome();
  for (const html of [compare, small, ...pages.map(page => page.html)]) {
    for (const [, attrs, body] of html.matchAll(/<td\b([^>]*)>([\s\S]*?)<\/td>/g)) {
      if (attrs.includes('data-label="Lead"')) continue;
      const recommended = body.includes('class="rec-ms"');
      if (!recommended && !attrs.includes('class="num')) continue;
      const hasTime = recommended || /^≈?\d/.test(body.replace(/<[^>]+>/g, '').trim());
      assert.equal((body.match(/class="num-rate"/g) ?? []).length, Number(hasTime), body);
    }
  }
  for (const text of [notes, llmsFullTxt()]) {
    assert.doesNotMatch(text, /\d ms\b(?! \([\d,.]+M? fps\))/);
  }
  for (const id of ['booleans', 'simplify', 'meshops', 'vertexnormals', 'reconstruction']) {
    const { html } = pages.find(page => page.id === id);
    assert.equal(html.match(/<table class="lane-table\b/g)?.length, 1, id);
    assert.equal(html.includes('<table class="rec-table">'), id !== 'reconstruction', id);
    if (id !== 'reconstruction') {
      assert.match(html, /<h2>Recommended mode<\/h2>/);
      assert.match(html, /Result in host memory<\/th><th scope="col">Result on screen<\/th>/);
    }
    assert.match(html, /<h2>Measured<\/h2>/);
    assert.match(html, /Fastest competitor<\/th>/);
    assert.match(html, /Lead<\/th>/);
  }
  const { featureById, ms, compareRows } = await server.ssrLoadModule('/src/data/bench.ts');
  // Check a single comparison per operation, including the competitors' wins.
  const boardRows = [...compare.matchAll(/<tr>\s*<th scope="row">([\s\S]*?)<\/tr>/g)];
  assert.equal(boardRows.length, data.scoreboard.measured);
  assert.equal(new Set(compareRows.map(row => row.id)).size, data.scoreboard.measured);
  const wins = [];
  for (const [i, row] of compareRows.entries()) {
    const entry = featureById[row.id === 'simplify' ? 'simplifySurface' : row.id];
    const giant = entry.compare?.row ?? entry.rows.Giant;
    const precise = giant.exact ?? giant;
    const cpu = precise.cpu ?? Infinity;
    const emit = !entry.compare && entry.cpuPreferredAt.includes('Giant') ? Infinity : (precise.emit ?? Infinity);
    const rival = Math.min(...Object.values(precise.competitors).filter(Number.isFinite));
    const best = Math.min(cpu, emit, rival);
    assert.equal(row.lead, rival / Math.min(cpu, emit), entry.name);
    const expected = [cpu, emit, Infinity, rival].map(t => t === best);
    const cells = [...boardRows[i][1].matchAll(/<td class="([^"]+)"/g)];
    assert.deepEqual(cells.slice(0, 4).map(cell => cell[1].includes('num--key')), expected, entry.name);
    if (best < rival && !(entry.levelAt.includes('Giant') || (emit === best && entry.emitLevelAt.includes('Giant')))) wins.push(row.id);
  }
  assert.deepEqual(wins, data.scoreboard.aheadIds);
  assert.equal(wins.length, data.scoreboard.ahead);
  const { fittedSimplification, pages: docPages } = await server.ssrLoadModule('/src/docs/content.ts');
  const { articleHtml } = await server.ssrLoadModule('/src/docs/render.ts');
  const fitted = pages.find(page => page.id === 'simplify').html;
  const greedy = articleHtml(docPages.find(page => page.id === 'simplify'));
  assert.equal(fitted, articleHtml(fittedSimplification));
  const summary = pages.find(page => page.id === 'modes').html;
  const fitRow = summary.split('<tr>').find(row => row.includes('href="#simplify"')).split('</tr>')[0];
  assert.ok(fitRow.includes('Mesh simplification · Surface fitting'));
  assert.ok(fitRow.includes(featureById.simplifySurface.derived.gpuFromSize));
  assert.ok(fitRow.includes(`<td class="num">${ms(featureById.simplifySurface.rows.Giant.emit)}<`));
  assert.equal(fitRow.split('<td class="num">').at(-1).replace(/<[^>]*>/g, ''), '—');
  assert.match(llmsFullTxt(), /## Mesh simplification · Surface fitting[\s\S]*## Mesh simplification · Greedy/);
  for (const id of ['slice', 'simplifySurface', 'simplify', 'split']) {
    const html = id === 'simplifySurface' ? fitted : id === 'simplify' ? greedy : pages.find(page => page.id === id).html;
    const gpuCells = [...html.matchAll(/<td[^>]+data-label="GPU">([\s\S]*?)<\/td>/g)];
    assert.equal(gpuCells.length, 4, id);
    const f = featureById[id];
    gpuCells.forEach(([, cell], i) => {
      const row = f.rows[data.sizes[i]];
      assert.equal(cell.replace(/<[^>]*>/g, '') === '—', !row.residentSource, id);
    });
    assert.doesNotMatch(html, /preparation only/i);
  }
  assert.match(fitted, /data-simplify-method="surface" aria-pressed="true"/);
  assert.match(greedy, /data-simplify-method="greedy" aria-pressed="true"/);
  assert.ok(fitted.includes('simplified_surface') && !fitted.includes('prepare_large_resident_simplifier'));
  assert.ok(!greedy.includes('simplified_surface') && greedy.includes('prepare_large_resident_simplifier'));
  for (const html of [greedy, fitted]) {
    assert.deepEqual([...html.matchAll(/data-simplify-method="(\w+)"/g)].map(m => m[1]), ['surface', 'greedy']);
    assert.equal(html.match(/<table class="rec-table"/g)?.length, 1);
    assert.equal(html.match(/<table class="lane-table/g)?.length, 1);
    assert.equal(html.match(/data-label="GPU"/g)?.length, 4);
  }
  for (const size of data.sizes) {
    assert.equal(featureById.simplifySurface.rows[size].resident, null);
    assert.ok(featureById.simplify.rows[size].pairedSource);
  }
  const { hostLane } = await server.ssrLoadModule('/src/data/bench.ts');
  for (const feature of pairedFeatures) {
    for (const [size, row] of Object.entries(feature.rows)) {
      if (row.cpu == null || row.emit == null || feature.cpuPreferredAt?.includes(size)) continue;
      assert.equal(row[hostLane(feature, size)], Math.min(row.cpu, row.emit), `${feature.id} ${size} host recommendation`);
    }
  }
  const { rows } = featureById.slice;
  const originalSmall = rows.Small;
  const before = pages.find(page => page.id === 'slice').html;
  try {
    rows.Small = { ...originalSmall, resident: 0.001, residentSource: completed.file, fps: { ...originalSmall.fps, resident: 1000000 } };
    const after = renderDocs().pages.find(page => page.id === 'slice').html;
    const cellTexts = html => [...html.matchAll(/<td[^>]+data-label="([^"]+)">([\s\S]*?)<\/td>/g)].map(([, label, text]) => [label, text]);
    const oldCells = cellTexts(before), newCells = cellTexts(after);
    assert.equal(newCells.length, oldCells.length);
    const gpu = newCells.findIndex(([label]) => label === 'GPU');
    assert.ok(gpu >= 0 && newCells[gpu][1].includes('0.001'), 'only the first GPU cell uses the completed operation');
    assert.deepEqual(newCells.filter((_, i) => i !== gpu), oldCells.filter((_, i) => i !== gpu), 'each host time, peer and multiplier is retained');
    assert.match(after, /rec-mode">GPU<\/span>/);
  } finally {
    rows.Small = originalSmall;
  }
  assert.doesNotMatch(pages.find(page => page.id === 'reconstruction').html, />0\.0×</);
} finally {
  await server.close();
}
console.log('data contracts: provenance, complete results, recommendations and benchmark rates pass');

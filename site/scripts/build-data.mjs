// Resolve data/manifest.mjs against the repository's benchmark documents
// and write src/data/crater.json.
//
//   node scripts/build-data.mjs            write the data file
//   node scripts/build-data.mjs --check    fail if the data file is stale
//   node scripts/build-data.mjs --probe benchmarks/GPU_X_SCREEN.md
//                                          list the tables a locator can see
//
// Every number the site prints is read here; nothing is typed by hand.
import { execFileSync } from 'node:child_process';
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseTables, locate, normalize } from './lib/mdtables.mjs';
import { measurementDateAt, lineOffset, completeResultLane, measuredResidentLocator, assertComparableLocator } from './lib/provenance.mjs';
import { fillTokens } from './lib/html-data.mjs';
import { resultsPerSecond as rate, fpsText, rateSuffix } from '../src/data/rates.mjs';
import { SIZES, COMPETITORS, competitorStatus, caseTables, features, fixtures, facts, project, inventory, lead, cover } from '../data/manifest.mjs';

import { buildToleranceTables } from '../data/manifold-tolerance-cases.mjs';
import { buildGiantSimplificationTables } from '../data/giant-host-simplify-cases.mjs';
import { buildGraphTables } from '../data/graph-cases.mjs';
import { buildPrimitiveTables } from '../data/primitive-cases.mjs';
import { buildRemeshTables } from '../data/remesh-cases.mjs';
import { buildReconstructionTables } from '../data/reconstruction-cases.mjs';
import { buildDomainTables } from '../data/domain-cases.mjs';
import { buildFocusedHostTables } from '../data/focused-host-cases.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const site = resolve(here, '..');
const repo = resolve(site, '..');
const out = join(site, 'src/data/crater.json');

const args = process.argv.slice(2);

const docs = new Map();
function doc(file) {
  if (!docs.has(file)) {
    const path = join(repo, file);
    if (!existsSync(path)) throw new Error(`missing source file ${file}`);
    const text = readFileSync(path, 'utf8');
    docs.set(file, { text, tables: parseTables(text) });
  }
  return docs.get(file);
}

if (args[0] === '--probe') {
  const { tables } = doc(args[1]);
  for (const [i, t] of tables.entries()) {
    console.log(`#${i} line ${t.line}  [${t.headings.map(normalize).join(' > ')}]`);
    console.log(`   cols: ${t.header.map((h, j) => `${j}:${normalize(h)}`).join(' | ')}`);
    console.log(`   rows: ${t.rows.slice(0, 12).map((r) => normalize(r.cells[0])).join(' | ')}`);
  }
  process.exit(0);
}

function git(...a) {
  try {
    return execFileSync('git', a, { cwd: repo, encoding: 'utf8' }).trim();
  } catch {
    return '';
  }
}

// The public history starts at 0.9.0. For reports measured before it, the commit
// recorded in the data so far stays: Git no longer knows it.
const recorded = (() => {
  try {
    return JSON.parse(readFileSync(resolve(repo, 'site/src/data/crater.json'), 'utf8')).sources ?? {};
  } catch {
    return {};
  }
})();
const known = (revision) => git('cat-file', '-t', revision) === 'commit';

const sources = {};
function noteSource(file, sourceRevision) {
  if (sources[file]) return;
  // Freshness checks compare measured data and omit Git metadata.
  // A restored report may have a later Git history entry with different contents.
  if (args[0] !== '--check' && sourceRevision && known(sourceRevision) && git('rev-parse', sourceRevision + ':' + file) !== git('rev-parse', 'HEAD:' + file)) {
    throw new Error('Source revision differs from the measured report: ' + file);
  }
  const revision = args[0] === '--check' ? '' : sourceRevision
    ? git('show', '-s', '--format=%h%n%cs', sourceRevision)
    : git('log', '-1', '--follow', '--invert-grep', '--grep=^Rename to Crater', '--format=%h%n%cs', '--', file);
  let [commit = '', committed = ''] = revision.split(/\r?\n/);
  const root = git('rev-list', '--max-parents=0', '--abbrev-commit', 'HEAD');
  if (args[0] !== '--check' && recorded[file]?.commit && (!commit || root.startsWith(commit) || commit.startsWith(root))) ({ commit, committed } = recorded[file]);
  sources[file] = {
    measured: null,
    measurementDates: [],
    commit,
    committed,
  };
}

function noteMeasurement(file, offset) {
  noteSource(file);
  const date = measurementDateAt(doc(file).text, offset);
  if (!date) return;
  const source = sources[file];
  if (!source.measurementDates.includes(date)) source.measurementDates.push(date);
  source.measurementDates.sort();
  source.measured = source.measurementDates.at(-1);
}

const errors = [];

// A Small-table entry must lead the fastest competitor by at least this much.
const SMALL_LEAD_MIN = 1.1;
// In the three-mode section, a mode is the fastest of a row (or takes over
// from another) only with at least this lead; closer is within noise.
const MODE_LEAD_MIN = 1.1;
// Every file a feature's numbers are read from, for its source line.
let featureFiles = null;
function read(file, loc, size, what) {
  const target = loc.file ?? file;
  noteSource(target, loc.sourceRevision);
  featureFiles?.add(target);
  // A `text` locator reads a capture group from prose (a doc that prints a
  // same-hold reference in a sentence, not a table); `text(size)` may build
  // the pattern per size.
  if (loc.text) {
    const m = readText(target, typeof loc.text === 'function' ? loc.text(size) : loc.text, what);
    return m ? Number(m[0].replace(/,/g, '')) : null;
  }
  const row = typeof loc.row === 'function' ? loc.row(size) : loc.row ?? `${size} x1`;
  try {
    const found = locate(doc(target).tables, { ...loc, row });
    noteMeasurement(target, lineOffset(doc(target).text, found.line));
    if (loc.medianReceipts || loc.pooledReceipts) {
      const receipts = (loc.medianReceipts ?? loc.pooledReceipts).map(path => {
        noteSource(path);
        return JSON.parse(readFileSync(join(repo, path), 'utf8'));
      });
      // The construction campaign pooled both rounds and used nearest rank.
      const values = loc.pooledReceipts
        ? receipts.flatMap(receipt => receipt.samples_ms)
        : receipts.map(receipt => receipt.median_ms);
      if (!values.length || values.some(value => !Number.isFinite(value) || value <= 0)) {
        throw new Error('invalid timing receipt');
      }
      const value = loc.pooledReceipts
        ? values.sort((a, b) => a - b)[Math.ceil(values.length / 2) - 1]
        : Math.min(...values);
      const decimals = (found.cell.trim().split('.')[1] ?? '').length;
      if (Math.abs(value - found.value) > 0.5000001 * 10 ** -decimals) throw new Error(`raw median ${value} disagrees with printed ${found.cell}`);
      return value;
    }
    return found.value;
  } catch (e) {
    errors.push(`${what}: ${target}: ${e.message}`);
    return null;
  }
}

// A competitor is either a located cell, or, where a document prints only
// Crater's median and the competitor's ratio to it, their product
// ({ product: [medianLocator, ratioLocator] }), or one key of a raw result
// file ({ json: (size) => path, key: 'median_ms' }), or the fastest of
// several runs of the same library ({ fastest: [locator, ...] }: a document
// that measured it in more than one hold and asks for its fastest median).
// `optional` cells that hold no number (a size the competitor was not run
// at) become 'not measured'.
function readCompetitor(f, loc, size, name) {
  const what = `${f.id} ${size} ${name}`;
  assertComparableLocator(loc, what);
  const before = errors.length;
  let value;
  if (loc.fastest) {
    const found = loc.fastest.map((l) => readCompetitor(f, l, size, name)).filter((v) => typeof v === 'number');
    value = found.length === loc.fastest.length ? Math.min(...found) : null;
  } else if (loc.product) {
    const [a, b] = loc.product.map((l) => read(f.file, l, size, what));
    value = a != null && b != null ? Number((a * b).toPrecision(3)) : null;
  } else if (loc.json) {
    const m = readText(loc.json(size), new RegExp(`"${loc.key}":\\s*(-?[\\d.]+(?:e-?\\d+)?)`), what);
    value = m ? Number(Number(m[0]).toPrecision(4)) : null;
  } else {
    value = read(f.file, loc, size, what);
  }
  if (value == null && loc.optional) {
    errors.length = before;
    return 'not measured';
  }
  return value;
}

// `dated: false`: the match does not count towards the document's
// measurement date (a figure quoted in a note, from a section newer than the
// rows a feature's table reads from the same document).
function readText(file, re, what, dated = true) {
  noteSource(file);
  const m = re.exec(doc(file).text);
  if (!m) {
    errors.push(`${what}: ${file}: no match for ${re}`);
    return null;
  }
  if (dated) noteMeasurement(file, m.index + m[0].length);
  return m.slice(1);
}

const int = (v) => (v == null ? '' : Math.round(v).toLocaleString('en-US'));
function ms(value) {
  if (value == null) return '';
  if (value >= 1000) return Math.round(value).toLocaleString('en-US');
  if (value >= 100) return value.toFixed(0);
  if (value >= 10) return value.toFixed(1);
  if (value >= 1) return value.toFixed(2);
  return value.toFixed(3);
}

// How an `extra` cell is printed in copy. Default: a time in ms.
//   int    whole number with separators
//   ratio  a speed-up, one decimal ("4.0"), or `digits` decimals
//   fps    1000 / ms, as in the tables
//   km     light distance of a time in ms, as src/lib/light.ts
function extraFormat(format, v, digits = 1) {
  if (v == null) return '';
  if (format === 'int') return int(v);
  if (format === 'ratio') return v.toFixed(digits);
  if (format === 'fps') return fpsText(rate(v));
  if (format === 'km') {
    const km = v * 299.792458;
    if (km < 10) return km.toFixed(1);
    if (km < 1000) return Math.round(km).toLocaleString('en-US');
    const step = 10 ** (Math.floor(Math.log10(km)) - 2);
    return (Math.round(km / step) * step).toLocaleString('en-US');
  }
  return ms(v);
}

// Fixtures and facts.
const fixtureSizes = {};
for (const size of SIZES) fixtureSizes[size] = read(fixtures.file, fixtures.locator, size, `fixture ${size}`);
const factValues = {};
const factRaw = {};
// `sum: [keys]`: the sum of other facts, each before its own rounding;
// resolved after every read fact, rounded by its own `digits`.
for (const [key, f] of Object.entries(facts)) {
  if (f.sum) continue;
  const m = readText(f.file, f.text, `fact ${key}`, f.dated !== false);
  // `scale` converts units (ms → s, ratio → %), `digits` rounds after it.
  // `pick: 'min' | 'max'` reads every number in the capture (a cell such as
  // "1.99 / 2.05, 1.64 / 1.56" or a range "0.77-1.04") and keeps one end.
  const nums = m && f.pick ? (m[0].match(/\d[\d,]*(?:\.\d+)?/g) ?? []).map((s) => Number(s.replace(/,/g, ''))) : null;
  if (nums && !nums.length) errors.push(`fact ${key}: no number in "${m[0]}"`);
  const raw = nums ? (nums.length ? Math[f.pick](...nums) : null) : m ? Number(m[0].replace(/[_,]/g, '')) : null;
  const n = raw == null ? null : raw * (f.scale ?? 1);
  factRaw[key] = n;
  factValues[key] = n == null ? null : f.digits == null ? n : Number(n.toFixed(f.digits));
}
for (const [key, f] of Object.entries(facts)) {
  if (!f.sum) continue;
  const parts = f.sum.map((k) => factRaw[k]);
  if (parts.some((v) => typeof v !== 'number')) {
    errors.push(`fact ${key}: sum of ${f.sum.join(', ')} has a missing part`);
    factValues[key] = null;
    continue;
  }
  const n = parts.reduce((a, b) => a + b, 0);
  factRaw[key] = n;
  factValues[key] = f.digits == null ? n : Number(n.toFixed(f.digits));
}

// The site's own project metadata (data/manifest.mjs); not read from Cargo.toml.
const repository = project.repository ?? null;
noteSource(inventory.file);
// Only the count and the names reach the pages; the module paths stay in the inventory.
const groups = [...doc(inventory.file).text.matchAll(inventory.row)].map((m) => ({
  n: Number(m[1]),
  name: m[2],
}));
if (groups.length < 10) errors.push(`inventory: only ${groups.length} rows matched in ${inventory.file}`);

// Only lanes with a completed measurement have a rate.
const rates = (r) => ({ cpu: rate(r.cpu), emit: rate(r.emit), resident: rate(r.resident) });

// Each operation is compared with the same three libraries. A feature's own
// `competitors` win; `competitorStatus` (data/manifest.mjs) fills the rest.
// Every one of the three must end up with a locator or an explicit status.
function competitorSpec(id, own) {
  const spec = { ...(competitorStatus[id] ?? {}), ...own };
  for (const name of COMPETITORS) {
    if (!(name in spec)) errors.push(`${id}: no status for ${name} (a locator, 'not measured' or 'n/a' in data/manifest.mjs)`);
  }
  return Object.fromEntries(COMPETITORS.filter((n) => n in spec).map((n) => [n, spec[n]]));
}

// The one competitor figure a row shows: the fastest of the three measured
// there. 'none': none of them has such an operation (final). 'not measured':
// at least one offers it, and none was measured at this size.
function rivalOf(competitors) {
  const measured = Object.entries(competitors).filter(([, v]) => typeof v === 'number').sort((a, b) => a[1] - b[1]);
  if (measured.length) return { state: 'measured', name: measured[0][0], ms: measured[0][1] };
  return { state: Object.values(competitors).every((v) => v === 'n/a') ? 'none' : 'not measured', name: null, ms: null };
}

// Every feature, and the lead, names its live animation module
// (src/live/registry.ts), or says `animation: null`: no live preview yet (its
// docs page shows the baked plate; UPDATING.md lists these).
const registryText = readFileSync(join(site, 'src/live/registry.ts'), 'utf8');
function checkAnimation(id, animation) {
  if (animation === null) return;
  if (!animation?.module) return errors.push(`${id}: no animation module (set \`animation\` in data/manifest.mjs, or null for "no live preview yet")`);
  if (!['frame', 'loop'].includes(animation.cadence)) errors.push(`${id}: animation.cadence must be 'frame' or 'loop'`);
  if (!new RegExp(`^\\s+${animation.module}: \\{`, 'm').test(registryText)) {
    errors.push(`${id}: animation module '${animation.module}' is not in src/live/registry.ts`);
  }
  if (!existsSync(join(site, `src/live/${animation.module}.ts`))) errors.push(`${id}: src/live/${animation.module}.ts is missing`);
}
checkAnimation(lead.id, lead.animation);

// `exact`: where a source keeps the unrounded medians behind its printed
// cells (a run's results.json), leads are computed from those, so a lead is
// never larger or smaller than the data behind the printed cells supports
// (0.022 / 0.003 printed is 0.0216 / 0.0032 measured: 6.75x, not 7.3x). The
// tables still print the document's cells; each unrounded value must round
// to its printed cell.
// A source that keeps no raw file but prints the ratios it computed from the
// unrounded medians (`exact: { ratios: { cpu, emit } }`, locators of the
// fastest competitor's ratio to each lane) gives the same leads: the rival's
// figure becomes ratio(cpu) x cpu, and GPU -> CPU's that figure / ratio(emit).
const jsonDocs = new Map();
function readExact(f, size, row) {
  if (f.exact.ratios) {
    const rival = row.rival;
    if (rival.state !== 'measured') return undefined;
    const ratio = (k) => {
      const loc = [].concat(f.exact.ratios[k]).find((l) => !l.sizes || l.sizes.includes(size));
      return loc ? read(f.file, loc, size, `${f.id} ${size} exact ratio ${k}`) : null;
    };
    const [rc, re] = [ratio('cpu'), ratio('emit')];
    if (rc == null || re == null) return undefined;
    const rivalMs = rc * row.cpu;
    // Within the rounding of the printed cells (half a unit of a 3-decimal
    // CPU cell, scaled by the ratio, and of the rival's cell), plus 5%.
    if (Math.abs(rivalMs - rival.ms) > rc * 0.0005 + 0.0005 + rival.ms * 0.05) errors.push(`${f.id} ${size} exact: the printed ratio ${rc} does not fit ${rival.name} ${rival.ms} / ${row.cpu}`);
    return { cpu: row.cpu, emit: rivalMs / re, resident: row.resident, competitors: { ...row.competitors, [rival.name]: rivalMs } };
  }
  const { lane, competitor } = f.exact;
  const at = (locator, shown, what) => {
    if (typeof shown !== 'number') return shown;
    const file = locator.file ?? f.exact.file;
    const path = locator.path ?? locator;
    noteSource(file);
    featureFiles?.add(file);
    if (!jsonDocs.has(file)) jsonDocs.set(file, JSON.parse(readFileSync(join(repo, file), 'utf8')));
    const v = path.reduce((o, k) => o?.[k], jsonDocs.get(file));
    if (typeof v !== 'number') {
      errors.push(`${f.id} ${size} exact ${what}: ${file}: no number at ${path.join('.')}`);
      return shown;
    }
    if (Math.abs(v - shown) > Math.max(0.0005, Math.abs(shown) * 0.005)) errors.push(`${f.id} ${size} exact ${what}: ${v} does not round to the printed ${shown}`);
    return v;
  };
  const exact = row.pairedSource
    ? { cpu: row.cpu, emit: row.emit, resident: row.resident, competitors: {} }
    : { cpu: at(lane(size, 'cpu'), row.cpu, 'cpu'), emit: at(lane(size, 'emit'), row.emit, 'emit'), resident: row.residentSource ? row.resident : at(lane(size, 'resident'), row.resident, 'resident'), competitors: {} };
  for (const [name, v] of Object.entries(row.competitors)) exact.competitors[name] = typeof v === 'number' ? at(competitor(size, name), v, name) : v;
  return exact;
}
// The figures a lead is computed from: the unrounded ones where known.
const exactOf = (r) => r.exact ?? r;

const resolved = [];
for (const f of features) {
  featureFiles = new Set();
  const residentOutput = f.residentOutput ?? 'complete';
  if (!['complete', 'preparation'].includes(residentOutput)) throw new Error(`${f.id}: invalid residentOutput`);
  for (const size of Object.keys(f.completedResident ?? {})) {
    if (!SIZES.includes(size)) throw new Error(`${f.id}: unknown completed resident size ${size}`);
  }
  checkAnimation(f.id, f.animation);
  if (typeof f.gpuBitExact !== 'boolean') throw new Error(`${f.id}: gpuBitExact must be true or false (see the exactness audit)`);
  noteSource(f.file);
  const rows = {};
  for (const size of SIZES) {
    // 'n/a': the operation has no such mode (e.g. no resident result).
    // A lane may be a list of locators; the first whose `sizes` (if any)
    // includes this size applies, so a newer table can cover some sizes only.
    const pair = f.paired?.[size];
    const lane = (k) => {
      if (pair && (k !== 'cpu' || pair.cpu)) {
        const col = { cpu: /^cpu ms$/, emit: /^gpu to host ms$/, resident: /^gpu resident ms$/ }[k];
        return read(pair.file, { row: pair.row, section: pair.section, col }, size, `${f.id} ${size} paired ${k}`);
      }
      if (k === 'resident') {
        const loc = measuredResidentLocator(f, size);
        return loc ? read(f.file, loc, size, `${f.id} ${size} resident`) : null;
      }
      if (f.lanes[k] === 'n/a') return null;
      // No locator for this size: the mode was not measured there.
      const loc = [].concat(f.lanes[k]).find((l) => !l.sizes || l.sizes.includes(size));
      return loc ? read(f.file, loc, size, `${f.id} ${size} ${k}`) : null;
    };
    const competitors = {};
    for (const [name, entry] of Object.entries(competitorSpec(f.id, f.competitors))) {
      // Like a lane, a competitor may list locators scoped by `sizes`.
      const loc = typeof entry === 'string' ? entry : [].concat(entry).find((l) => !l.sizes || l.sizes.includes(size));
      competitors[name] = loc == null ? 'not measured' : typeof loc === 'string' ? loc : readCompetitor(f, loc, size, name);
    }
    rows[size] = { cpu: lane('cpu'), emit: lane('emit'), resident: lane('resident'), competitors, rival: rivalOf(competitors) };
    if (pair) {
      const { cpu, emit, resident } = rows[size];
      // Scalar totals and an unchanged host mesh can fit in the same timer tick.
      const tied = emit === resident && ['cleanup', 'measure', 'fidelity'].includes(f.id);
      if (!(cpu > 0 && (emit > resident || tied) && resident > 0) || ![cpu, emit, resident].every(Number.isFinite)) {
        throw new Error(`${f.id} ${size}: invalid paired CPU, GPU and downloaded timings`);
      }
      if (f.emitOnCpu?.includes(size)) throw new Error(`${f.id} ${size}: paired result marked as CPU fallback`);
      rows[size].pairedSource = rows[size].residentSource = pair.file;
    } else if (f.completedResident?.[size]) {
      if (!(rows[size].resident > 0) || !Number.isFinite(rows[size].resident)) throw new Error(`${f.id} ${size}: completed resident measurement must be finite and positive`);
      rows[size].residentSource = f.completedResident[size].file;
    }
    rows[size].fps = rates(rows[size]);
    // Older printed ratios are relative to a different CPU timing. Use the
    // measured peer cell directly when that CPU control has been replaced.
    if (f.exact && !(pair && f.exact.ratios) && (!f.exact.sizes || f.exact.sizes.includes(size))) {
      const exact = readExact(f, size, rows[size]);
      if (exact) rows[size].exact = exact;
    }
  }

  const sizes = {};
  if (f.sizeLocator) {
    for (const size of SIZES) {
      const v = read(f.file, f.sizeLocator.locator, size, `${f.id} ${size} size`);
      sizes[size] = `${int(v)} ${f.sizeLocator.unit}`;
    }
  } else if (f.sizeText) {
    const m = readText(f.sizeText.file ?? f.file, f.sizeText.text, `${f.id} sizes`) ?? [];
    // Bare digit captures get thousands separators ("2651912" → "2,651,912").
    const fmt = (v) => (v != null && /^\d+$/.test(v) ? int(Number(v)) : v ?? '?');
    SIZES.forEach((size, i) => (sizes[size] = `${fmt(m[i])}${f.sizeText.suffix}`));
  } else {
    for (const size of SIZES) sizes[size] = `${int(fixtureSizes[size])} ${fixtures.unit}`;
  }

  const extra = {};
  const extraRaw = {};
  for (const [key, loc] of Object.entries(f.extra ?? {})) {
    const v = read(f.file, loc, loc.row ?? 'Giant', `${f.id} extra ${key}`);
    extraRaw[key] = v;
    extra[key] = extraFormat(loc.format, v, loc.digits);
  }

  const competitorSources = {};
  const derivedCompetitors = [];
  for (const [name, loc] of [...Object.entries(f.competitors), ...Object.entries(f.compare?.competitors ?? {})]) {
    if (typeof loc !== 'string') competitorSources[name] = [].concat(loc).at(-1).file ?? f.file;
    if ([].concat(loc).some((l) => l?.product)) derivedCompetitors.push(name);
  }

  // A feature may compare at Giant on a heavier workload than its size
  // table (smoothing: many passes); `compare` names it and its locators.
  let compare = null;
  if (f.compare) {
    const c = f.compare;
    const lane = (k) => (!completeResultLane(k, residentOutput) || c.lanes[k] === 'n/a' ? null : read(f.file, c.lanes[k], 'Giant', `${f.id} compare ${k}`));
    const competitors = {};
    for (const [name, loc] of Object.entries(competitorSpec(f.id, c.competitors))) {
      competitors[name] = typeof loc === 'string' ? loc : readCompetitor(f, loc, 'Giant', name);
    }
    const row = { cpu: lane('cpu'), emit: lane('emit'), resident: lane('resident'), competitors, rival: rivalOf(competitors) };
    row.fps = rates(row);
    compare = { workload: c.workload, size: c.size, row };
  }

  // Derived facts the copy relies on, computed rather than typed.
  const measured = (c) => typeof c === 'number';
  const giant = compare?.row ?? rows.Giant;
  const rivals = Object.entries(giant.competitors).filter(([, v]) => measured(v));
  const fastestRival = rivals.sort((a, b) => a[1] - b[1])[0];
  // `emitOnCpu`: sizes at which the GPU -> CPU call computes on the CPU (a
  // host route for small inputs). Its time is shown, labelled, and never
  // counts as the GPU taking over.
  const emitOnCpu = f.emitOnCpu ?? [];
  // `levelAt`: sizes whose lead over the fastest competitor is within
  // run-to-run noise by the source document's own reading; the table says
  // "level" instead of a ratio.
  const levelAt = f.levelAt ?? [];
  // `emitLevelAt`: sizes at which GPU -> CPU against the fastest competitor
  // is within noise (holds that disagree). A tied GPU download does not
  // count as a win when selected for the Giant comparison.
  const emitLevelAt = f.emitLevelAt ?? [];
  // `cpuPreferredAt`: sizes at which GPU -> CPU's faster median rests on too
  // few samples to recommend it; the recommended host mode stays CPU.
  const cpuPreferredAt = f.cpuPreferredAt ?? [];
  // Compare equivalent, complete host results using the source precision.
  // Never substitute the time to leave a mesh resident on the device.
  const host = exactOf(giant);
  const canEmit = measured(host.emit) && (compare || !cpuPreferredAt.includes('Giant'));
  const giantHost = canEmit && (!measured(host.cpu) || host.emit < host.cpu) ? 'emit' : measured(host.cpu) ? 'cpu' : null;
  const hostLead = fastestRival && giantHost ? host.competitors[fastestRival[0]] / host[giantHost] : null;
  const level = !compare && (levelAt.includes('Giant') || (giantHost === 'emit' && emitLevelAt.includes('Giant')));
  for (const s of [...emitOnCpu, ...levelAt, ...emitLevelAt, ...cpuPreferredAt]) if (!SIZES.includes(s)) errors.push(`${f.id}: emitOnCpu/levelAt names an unknown size ${s}`);
  // GPU -> CPU "takes over" at the smallest size from which it stays ahead of
  // the CPU lane at every larger size (a single faster size followed by a
  // slower one is not a crossover).
  const emitAhead = (s) => emitOnCpu.includes(s) || (rows[s].emit != null && rows[s].emit < rows[s].cpu);
  const crossover = SIZES.find((s, i) => !emitOnCpu.includes(s) && SIZES.slice(i).every(emitAhead)) ?? null;
  const smallRivals = Object.entries(rows.Small.competitors).filter(([, v]) => measured(v));
  const smallFastest = smallRivals.sort((a, b) => a[1] - b[1])[0];

  // The three-mode section ("Choose where the answer lives") shows one kind
  // of call at every size. `perCallLanes` replaces a lane whose size table
  // switches call kind (adjacency's GPU -> CPU decodes into reused outputs
  // from Huge up; the section shows the plain download on every call).
  let modes = null;
  if (f.modesSection) {
    const LANES = ['cpu', 'emit', 'resident'];
    modes = {};
    for (const size of SIZES) {
      const r = { cpu: rows[size].cpu, emit: rows[size].emit, resident: rows[size].resident };
      for (const [k, loc] of Object.entries(f.perCallLanes ?? {})) {
        if (completeResultLane(k, residentOutput)) r[k] = read(f.file, loc, size, `${f.id} ${size} per-call ${k}`);
      }
      r.fps = rates(r);
      // The fastest mode, and any within MODE_LEAD_MIN of it (closer is
      // run-to-run noise: both count as fastest).
      const best = Math.min(...LANES.map((k) => r[k]).filter(measured));
      r.best = Object.fromEntries(LANES.map((k) => [k, measured(r[k]) && r[k] <= best * MODE_LEAD_MIN]));
      // GPU (the result stays on the device) always does less than GPU -> CPU
      // (the same work plus the download): a row that says otherwise is a bug
      // or a measurement artefact to explain, never a figure to show.
      if (measured(r.emit) && measured(r.resident) && r.resident >= r.emit) {
        errors.push(`${f.id} ${size}: the modes section would show GPU (${r.resident} ms) no faster than GPU -> CPU (${r.emit} ms)`);
      }
      modes[size] = r;
    }
    // The smallest size from which `lane` leads each of `others` by at least
    // MODE_LEAD_MIN at that size and every larger one (null: never).
    const leadsFrom = (lane, others) => {
      let from = null;
      for (const s of [...SIZES].reverse()) {
        const r = modes[s];
        if (!others.every((o) => measured(r[o]) && measured(r[lane]) && r[o] >= r[lane] * MODE_LEAD_MIN)) break;
        from = s;
      }
      return from;
    };
    const g = modes.Giant;
    const rival = Object.entries(rows.Giant.competitors)
      .filter(([, v]) => measured(v))
      .sort((a, b) => a[1] - b[1])[0];
    modes.derived = {
      emitOverCpuFrom: leadsFrom('emit', ['cpu']),
      residentFastestFrom: leadsFrom('resident', ['cpu', 'emit']),
      giantOverCpu: Object.fromEntries(['emit', 'resident'].map((k) => [k, measured(g.cpu) && measured(g[k]) ? g.cpu / g[k] : null])),
      giantRival: rival ? { name: rival[0], ms: rival[1] } : null,
      giantLeads: rival ? Object.fromEntries(LANES.map((k) => [k, measured(g[k]) ? rival[1] / g[k] : null])) : null,
    };
  }

  const ctx = { sizes, extra, facts: factValues, competitorSources, sources, raw: { extra: extraRaw, facts: factRaw } };
  const fill = (s) => (s ? template(s, ctx, f) : s);

  resolved.push({
    id: f.id,
    name: f.name,
    plate: f.plate,
    // True only where the exactness audit marks the GPU lanes bit-identical.
    gpuBitExact: f.gpuBitExact === true,
    residentOutput,
    emitOnCpu,
    levelAt,
    emitLevelAt,
    cpuPreferredAt,
    ...(f.compareScreenWithHostAt && { compareScreenWithHostAt: f.compareScreenWithHostAt }),
    // `condition`: the condition the lead holds under, as a plural noun
    // phrase (repeated calls on a prepared input); lead lines carry it.
    condition: f.condition ?? null,
    // `variantOf`: another weighting or form of an operation, shown as an
    // extra table on that operation's page (`variants`), never as an
    // operation of its own (home rows, scoreboard, mode summary).
    variantOf: f.variantOf ?? null,
    variants: [],
    animation: f.animation,
    workload: fill(f.workload),
    caption: fill(f.caption),
    note: fill(f.note),
    tableNote: fill(f.tableNote),
    source: f.file,
    competitorSources,
    // Other documents its lanes, sizes and table notes read (quiet-host
    // re-measures, newer sections in another file).
    laneSources: [...featureFiles].filter((s) => s !== f.file && !Object.values(competitorSources).includes(s)),
    // Competitors computed as Crater median x printed ratio (3 significant digits).
    derivedCompetitors,
    sizes,
    rows,
    compare,
    // The three-mode section's rows (modesSection features only).
    modes,
    derived: {
      // Smallest fixture from which GPU -> CPU beats the CPU lane at every size.
      gpuFromSize: crossover,
      // Giant: the fastest measured competitor and Crater's lead over it.
      giantHost,
      giantRival: hostLead != null ? { name: fastestRival[0], ms: fastestRival[1], lead: hostLead } : null,
      // Giant: that rival's median over each Crater mode's (null: no such mode).
      giantLeads: fastestRival
        ? Object.fromEntries(['cpu', 'emit', 'resident'].map((k) => [k, typeof giant[k] === 'number' ? exactOf(giant).competitors[fastestRival[0]] / exactOf(giant)[k] : null]))
        : null,
      leadsAtGiant: hostLead != null && hostLead > 1 && !level,
      // Does a competitor offer the operation at all, and is one measured at
      // Giant: 'measured', 'not measured' (offered, a gap) or 'none' (only
      // Crater has it).
      rivalState: giant.rival.state,
      // Small: Crater's CPU lane against the fastest measured competitor.
      // `leads` (the home page's Small table) needs a lead of at least
      // SMALL_LEAD_MIN: closer than that is within run-to-run noise.
      // `smallTable: false` in the manifest keeps a feature out regardless.
      smallRival: smallFastest
        ? { name: smallFastest[0], ms: smallFastest[1], leads: measured(rows.Small.cpu) && f.smallTable !== false && exactOf(rows.Small).competitors[smallFastest[0]] >= exactOf(rows.Small).cpu * SMALL_LEAD_MIN }
        : null,
    },
  });
}

// Variants move under their operation; only operations stay top-level.
for (const v of resolved.filter((f) => f.variantOf)) {
  const parent = resolved.find((f) => f.id === v.variantOf && !f.variantOf);
  if (parent) parent.variants.push(v);
  else errors.push(`${v.id}: variantOf names no operation (${v.variantOf})`);
}
resolved.splice(0, resolved.length, ...resolved.filter((f) => !f.variantOf));

// The lead operation (exact-predicate surface Boolean) of the three-mode section.
const leadData = { id: lead.id, name: lead.name, animation: lead.animation, placeholder: true };
if (lead.measurement) {
  const m = lead.measurement;
  if (existsSync(join(repo, m.file))) noteSource(m.file);
  const lane = (k) => (m.values ? m.values[k] : read(m.file, m.lanes[k], m.lanes[k].row, `${lead.id} ${k}`));
  for (const k of ['cpu', 'emit', 'resident']) {
    if (m.values && !(typeof m.values[k] === 'number' && m.values[k] > 0)) errors.push(`${lead.id}: values.${k} must be a positive number`);
  }
  Object.assign(leadData, {
    placeholder: false,
    workload: m.workload,
    source: m.file,
    cpu: lane('cpu'),
    emit: lane('emit'),
    resident: lane('resident'),
  });
  leadData.fps = rates(leadData);
}

function template(s, ctx, f) {
  return s.replace(/\{\{\s*([^}]+?)\s*\}\}/g, (_, expr) => {
    if (expr.startsWith('date:')) {
      const path = expr.slice(5);
      if (path.startsWith('competitors.')) {
        const file = ctx.competitorSources[path.slice(12)];
        return ctx.sources[file]?.measured ?? '?';
      }
      return ctx.sources[f.file]?.measured ?? '?';
    }
    // Timing notes keep their original precision. Derive the rate before rounding.
    const timed = expr.startsWith('time:');
    const path = (timed ? expr.slice(5) : expr).split('.');
    const lookup = root => path.reduce((o, k) => o?.[k], root);
    const v = lookup(ctx);
    if (v == null) {
      errors.push(`${f.id}: template {{${expr}}} is empty`);
      return '?';
    }
    // Whole numbers get separators; facts already rounded keep their digits.
    const text = typeof v === 'number' && Number.isInteger(v) ? int(v) : String(v);
    if (!timed) return text;
    const fps = rate(lookup(ctx.raw));
    if (fps == null) errors.push(`${f.id}: no positive duration for {{${expr}}}`);
    return `${text} ms${rateSuffix(fps)}`;
  });
}

// Count one method per operation. Match the default on the operation page.
const comparisons = resolved.map((entry) => {
  const selected = entry.id === 'simplify' ? entry.variants.find((v) => v.id === 'simplifySurface') : entry;
  if (!selected) throw new Error(`Missing default comparison for ${entry.id}`);
  entry.derived.comparisonId = selected.id;
  return selected;
});
const ahead = comparisons.filter((f) => f.derived.leadsAtGiant && f.derived.giantRival);
const leadsSorted = ahead.map((f) => f.derived.giantRival.lead).sort((a, b) => a - b);
const middle = leadsSorted.length >> 1;
const medianLead = leadsSorted.length % 2 ? leadsSorted[middle] : (leadsSorted[middle - 1] + leadsSorted[middle]) / 2;
// Every competitor measured in those rows, most often the fastest one first.
const rivalRows = {};
for (const f of ahead) {
  for (const [name, v] of Object.entries((f.compare?.row ?? f.rows.Giant).competitors)) if (typeof v === 'number') rivalRows[name] ??= 0;
  rivalRows[f.derived.giantRival.name] += 1;
}
const competitors = Object.keys(rivalRows).sort((a, b) => rivalRows[b] - rivalRows[a] || a.localeCompare(b));
const listText = (names) => (names.length > 1 ? `${names.slice(0, -1).join(', ')} and ${names.at(-1)}` : (names[0] ?? ''));
const leadFeature = ahead.find((f) => f.id === lead.id);
// The copy says "ahead", names the Boolean's lead and gives a median: each
// needs the data behind it, or the copy has to change first.
if (ahead.length < 2) errors.push('scoreboard: fewer than two operations lead at Giant; rewrite the scoreboard copy in index.html');
if (!leadFeature) errors.push(`scoreboard: ${lead.name} no longer leads at Giant; the hero and scoreboard copy name its lead (index.html)`);
if (!(medianLead > 1)) errors.push('scoreboard: the median lead is not above 1; rewrite the scoreboard copy in index.html');
// Which operations count: "ahead" is counted over the operations that at
// least one of the three competitors offers and that were measured at Giant.
// Operations only Crater has are their own figure; offered but unmeasured
// ones are the open gaps.
const stateOf = (f) => f.derived.rivalState;
const offeredMeasured = comparisons.filter((f) => stateOf(f) === 'measured');
const onlyCrater = comparisons.filter((f) => stateOf(f) === 'none');
const awaiting = comparisons.filter((f) => stateOf(f) === 'not measured');
const scoreboard = {
  // Operations a competitor offers and that were measured, and how many of them lead.
  measured: offeredMeasured.length,
  ahead: ahead.length,
  // Operations none of the three has, and operations offered but not measured yet.
  onlyCrater: onlyCrater.length,
  onlyCraterIds: onlyCrater.map((f) => f.id),
  awaiting: awaiting.length,
  awaitingIds: awaiting.map((f) => f.id),
  // Every operation with benchmark rows on the site.
  operations: resolved.length,
  aheadIds: ahead.map((f) => f.variantOf ?? f.id),
  minLead: leadsSorted[0] ?? null,
  maxLead: leadsSorted.at(-1) ?? null,
  medianLead: medianLead ?? null,
  // GPU modes return the CPU's answer bit for bit (agreement.sameAnswer).
  sameAnswer: resolved.filter((f) => f.gpuBitExact && f.residentOutput === 'complete').length,
  competitors,
  competitorList: listText(competitors),
  // The field every row draws its competitor from, named once in the comparison lead.
  field: listText(COMPETITORS),
  boolean: leadFeature ? { name: leadFeature.name, lead: leadFeature.derived.giantRival.lead, rival: leadFeature.derived.giantRival.name } : null,
};

if (errors.length) {
  console.error(`build-data: ${errors.length} locator(s) failed:\n- ${errors.join('\n- ')}`);
  process.exit(1);
}

const base = git('rev-parse', '--short', 'HEAD');
const data = {
  $comment: 'Generated by scripts/build-data.mjs from data/manifest.mjs and the benchmark documents. Do not edit by hand.',
  base,
  hardware:
    'Measured on Windows 11. Times are medians of repeated calls unless stated.',
  // The GPU of that machine, for footnotes. Hardware stays out of headline and description text.
  gpu: 'RTX 4090',
  project: {
    published: project.published,
    repository,
    crate: project.crate,
    install: `cargo add ${project.crate}`,
    installJs: `npm install ${project.npm}`,
    npm: `https://www.npmjs.com/package/${project.npm}`,
    installPython: `pip install ${project.pypi}`,
    pypi: `https://pypi.org/project/${project.pypi}/`,
    installCsharp: `dotnet add package ${project.nuget}`,
    nuget: `https://www.nuget.org/packages/${project.nuget}`,
    support: project.support,
    sponsoring: project.support.length > 0,
    license: project.license,
    crates: `https://crates.io/crates/${project.crate}`,
    site: project.site,
    contact: project.contact,
    // The mail link of the footers' contact line.
    contactHref: `mailto:${project.contact}?subject=${encodeURIComponent(project.contactSubject)}`,
    organization: project.organization,
  },
  scoreboard,
  inventory: { source: inventory.file, groups },
  sizes: SIZES,
  fixtures: Object.fromEntries(SIZES.map((s) => [s, `${int(fixtureSizes[s])} ${fixtures.unit}`])),
  fixtureCounts: fixtureSizes,
  facts: factValues,
  sources,
  lead: leadData,
  // Per-feature GPU agreement, from the exactness audit (manifest `gpuBitExact`).
  agreement: {
    sameAnswer: resolved.filter((f) => f.gpuBitExact && f.residentOutput === 'complete').map((f) => f.id),
    tolerance: resolved.filter((f) => !f.gpuBitExact).map((f) => f.id),
    preparation: resolved.filter((f) => f.residentOutput === 'preparation').map((f) => f.id),
    all: resolved.map((f) => f.id),
  },
  features: resolved,
};

// The animation coverage checklist in UPDATING.md, between its markers.
function writeCoverage() {
  const file = join(site, 'UPDATING.md');
  const text = readFileSync(file, 'utf8');
  const start = '<!-- coverage:start -->';
  const end = '<!-- coverage:end -->';
  const a = text.indexOf(start);
  const b = text.indexOf(end);
  if (a < 0 || b < a) return;
  const row = (id, name, anim) =>
    anim
      ? `| ${name} | \`${id}\` | \`src/live/${anim.module}.ts\` | live, ${anim.cadence === 'loop' ? 'before → after loop' : 'every frame'} | ${anim.visual} |`
      : `| ${name} | \`${id}\` | none | no live preview yet | The docs page shows the baked plate |`;
  // The lead's own size table shares its id; list it once.
  const rows = [row(lead.id, lead.name, lead.animation), ...features.filter((f) => f.id !== lead.id && !f.variantOf).map((f) => row(f.id, f.name, f.animation))];
  const table = ['| Feature | crater.json | Module | Mode | Animation |', '|---|---|---|---|---|', ...rows].join('\n');
  writeFileSync(file, `${text.slice(0, a + start.length)}\n${table}\n${text.slice(b)}`);
}

// CPU case studies: operations without a GPU path, measured on the CPU
// against the competitors on named cases. One row per case: Crater's median
// and each competitor's, the fastest of them, and the lead.
data.caseTables = caseTables.map((t) => {
  featureFiles = new Set();
  const rows = t.rows.map((r) => {
    const what = `${t.id} ${r.label}`;
    const crater = read(t.file, r.crater, r.label, `${what} Crater`);
    const competitors = {};
    for (const name of COMPETITORS) {
      const loc = r.competitors?.[name] ?? t.competitors?.[name];
      if (loc == null) errors.push(`${what}: no status for ${name}`);
      competitors[name] = typeof loc === 'string' || loc == null ? (loc ?? 'not measured') : readCompetitor({ id: t.id, file: t.file }, loc, r.label, name);
    }
    const exact = t.exact ? readExact(t, r.label, { cpu: crater, competitors }) : { cpu: crater, competitors };
    const rival = rivalOf(exact.competitors);
    const device = {};
    for (const lane of ['emit', 'resident']) {
      if (!r[lane]) continue;
      const value = read(t.file, r[lane], r.label, `${what} ${lane}`);
      if (!(value > 0) || !Number.isFinite(value)) errors.push(`${what}: invalid complete ${lane} timing`);
      device[lane] = value;
    }
    const host = device.emit == null ? exact.cpu : Math.min(exact.cpu, device.emit);
    return { label: r.label, detail: r.detail ?? null, crater: exact.cpu, ...device, competitors: exact.competitors, rival, lead: rival.state === 'measured' && host ? rival.ms / host : null };
  });
  // The campaign's date, read from the document; values scaled to the table's unit (ms by default).
  const date = t.date ? (readText(t.date.file ?? t.file, t.date.text, `${t.id} date`)?.[0] ?? null) : null;
  const scale = t.scale ?? 1;
  for (const r of rows) {
    for (const lane of ['crater', 'emit', 'resident']) {
      if (r[lane] != null) r[lane] = Number((r[lane] * scale).toPrecision(4));
    }
    for (const [n, v] of Object.entries(r.competitors)) if (typeof v === 'number') r.competitors[n] = Number((v * scale).toPrecision(4));
    if (r.rival.ms != null) r.rival.ms = Number((r.rival.ms * scale).toPrecision(4));
  }
  const out = { id: t.id, title: t.title, caption: t.caption, unit: t.unit ?? 'ms', date, note: t.note ?? null, absence: t.absence ?? null, source: t.file, sources: [...featureFiles], rows };
  if (t.showCpuOnlyLanes) out.showCpuOnlyLanes = true;
  featureFiles = null;
  return out;
});
if (errors.length) {
  console.error(`build-data: ${errors.length} locator(s) failed:\n- ${errors.join('\n- ')}`);
  process.exit(1);
}

// These shared-host case studies retain first calls, warm medians and explicit
// limit outcomes as reported by each campaign. They do not enter the scoreboard.
for (const build of [buildFocusedHostTables, buildDomainTables, buildToleranceTables, buildGraphTables, buildPrimitiveTables, buildReconstructionTables, buildRemeshTables, buildGiantSimplificationTables]) {
  const used = new Set();
  function load(file) {
    used.add(file);
    const text = readFileSync(join(repo, file), 'utf8').replace(/^\uFEFF/, '');
    return file.endsWith('.json') ? JSON.parse(text) : text;
  }
  const tables = build(load);
  const declared = new Set(tables.flatMap(t => t.sources));
  for (const file of used) {
    if (!declared.has(file)) throw new Error(`Missing case-table source: ${file}`);
  }
  for (const t of tables) {
    if (data.caseTables.some(old => old.id === t.id) || !t.rows.length) {
      throw new Error(`Duplicate or empty case table: ${t.id}`);
    }
    for (const file of t.sources) {
      if (!existsSync(join(repo, file))) throw new Error(`Missing case-table source file: ${file}`);
      noteSource(file);
    }
    for (const r of t.rows) {
      for (const value of [r.emitMs, r.residentMs]) {
        if (value !== undefined && (!(value > 0) || !Number.isFinite(value) || !t.sources.includes(r.gpuSource))) {
          throw new Error(`Unverified GPU case timing: ${t.id} / ${r.label}`);
        }
      }
      if (!r.label || [r.previous, r.current, r.rivalMs].some(v => v !== null && (!Number.isFinite(v) || v < 0)) ||
          (r.rivalMs !== null && !r.competitor)) {
        throw new Error(`Incomplete case timing: ${t.id} / ${r.label}`);
      }
    }
    data.caseTables.push({ kind: 'comparison', ...t });
  }
}

// The sharing card's proof lines, filled like the pages' {{ format:path }} tokens.
{
  const filled = cover.lines.map((line) => fillTokens(line, data));
  const missing = filled.flatMap((f) => f.missing);
  if (missing.length) {
    console.error(`build-data: cover line: unresolved ${missing.join(', ')}`);
    process.exit(1);
  }
  data.cover = { lines: filled.map((f) => f.html) };
}

// Static files that name the public origin must agree with `project.site`
// (sitemap.xml is generated from it, with the docs pages: scripts/lib/prerender.mjs).
for (const file of ['public/robots.txt']) {
  const path = join(site, file);
  if (!existsSync(path) || !readFileSync(path, 'utf8').includes(`${project.site}/`)) {
    console.error(`build-data: ${file} is missing or does not name ${project.site}/ (data/manifest.mjs \`project.site\`).`);
    process.exit(1);
  }
}

// The figures baked into public/og.jpg (recorded by `npm run cover`).
function coverIsCurrent() {
  const path = join(site, 'data/cover.json');
  const baked = existsSync(path) ? JSON.parse(readFileSync(path, 'utf8')) : null;
  return !!baked && JSON.stringify(baked.lines) === JSON.stringify(data.cover.lines) && existsSync(join(site, baked.image ?? ''));
}

const json = JSON.stringify(data, null, 2) + '\n';
const strip = (t) => t.replace(/"base": "[^"]*",?/, '').replace(/"(commit|committed)": "[^"]*",?/g, '');
if (args[0] === '--check') {
  const current = existsSync(out) ? readFileSync(out, 'utf8') : '';
  if (strip(current) !== strip(json)) {
    console.error('build-data: src/data/crater.json is stale; run `npm run data`.');
    process.exit(1);
  }
  if (!coverIsCurrent()) {
    console.error(`build-data: the sharing card (public/og.jpg) does not show the current figures:\n  ${data.cover.lines.join(' ')}\nRun \`npm run cover\` and commit public/og.jpg with data/cover.json.`);
    process.exit(1);
  }
  console.log('build-data: crater.json and the sharing card are current.');
} else {
  writeFileSync(out, json);
  writeCoverage();
  const dates = Object.values(sources).map((s) => s.measured).filter(Boolean).sort();
  console.log(`build-data: ${resolved.length} features, ${Object.keys(sources).length} sources (measured ${dates[0]} to ${dates.at(-1)}), base ${base}.`);
  console.log(`build-data: scoreboard: ahead on ${scoreboard.ahead} of ${scoreboard.measured}, median lead ${scoreboard.medianLead.toFixed(1)}x (${scoreboard.minLead.toFixed(1)}x to ${scoreboard.maxLead.toFixed(1)}x), same answer ${scoreboard.sameAnswer}.`);
  if (!coverIsCurrent()) console.warn('build-data: the sharing card is out of date: run `npm run cover` (the build will refuse until then).');
}

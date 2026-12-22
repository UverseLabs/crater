// Frame pacing QA of the home hero's three lanes: per lane, a few seconds of
// pointer play over the body with Booleans running, then the histogram of
// the intervals between the frames on screen (for the resident lane, the
// frames the worker presented; for the others, the page's frames), the
// frame rate, the share of intervals longer than 1.5 display intervals
// ("missed"), and Boolean ms and updates per second.
//   HEADED=1 UNCAPPED=1 DPR=2 W=1728 H=1117 SECS=5 node scripts/qa-hero-pace.mjs OUT_DIR [base URL]
// UNCAPPED=1 (default) launches Chromium with --disable-gpu-vsync and
// --disable-frame-rate-limit: rAF then runs as fast as the frames are made,
// which shows how a lane's present chain is built. The check then holds
// every lane to TARGET_HZ (default 120, a ProMotion display): at least 95%
// of that frame rate, and an interval over 1.5 target intervals (12.5 ms at
// 120 Hz) counts as missed. UNCAPPED=0 runs at the display's own rate and
// holds the lanes to it instead. Either way the GPU lane must keep up with
// the slowest of the others and miss no more intervals than the worst of
// them plus 2% (CHECK=1 exits 1 when it does not).
// Headed runs need a desktop session (a real display); hold the GPU lock.
import { chromium } from 'playwright-core';
import { mkdirSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const [out, base = 'http://127.0.0.1:5191'] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const root = join(process.env.LOCALAPPDATA, 'ms-playwright');
const dir = readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort().reverse()[0];
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const headed = process.env.HEADED !== '0';
const uncapped = process.env.UNCAPPED !== '0';
const dpr = Number(process.env.DPR ?? 2);
const width = Number(process.env.W ?? 1728);
const height = Number(process.env.H ?? 1117);
const secs = Number(process.env.SECS ?? 5);
const tag = process.env.TAG ?? (uncapped ? 'uncapped' : 'vsync');
const targetHz = Number(process.env.TARGET_HZ ?? 120);
const args = ['--enable-gpu', '--use-angle=d3d11', '--ignore-gpu-blocklist', '--enable-gpu-rasterization', '--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU'];
if (uncapped) args.push('--disable-gpu-vsync', '--disable-frame-rate-limit');
const browser = await chromium.launch({ executablePath: join(root, dir, 'chrome-win64', 'chrome.exe'), headless: !headed, args });
const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: dpr });
const page = await context.newPage();
const logs = [];
page.on('console', (m) => ['error', 'warning'].includes(m.type()) && logs.push(`[${m.type()}] ${m.text()}`.slice(0, 200)));
page.on('pageerror', (e) => logs.push(`[pageerror] ${e.message}`));
// QUERY: extra page parameters (for example &heroPlanner=0 or &heroLevel=6).
await page.goto(base + '/?heroTrace=1' + (process.env.QUERY ?? ''), { waitUntil: 'load' });
await wait(6500);
const canvas = await (await page.$('#hero-canvas')).boundingBox();
const body = { x: canvas.x + canvas.width * (width > 900 ? 0.68 : 0.5), y: canvas.y + canvas.height * 0.5 };
const available = await page.evaluate(() => [...document.querySelectorAll('[data-hero-lanes] button[aria-disabled="false"]')].map((b) => b.dataset.lane));
const lanes = (process.env.LANES ?? 'resident,gpu,cpu').split(',').filter((l) => available.includes(l));

const q = (xs, p) => {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b);
  return +s[Math.min(s.length - 1, Math.floor(s.length * p))].toFixed(2);
};
const intervals = (ts) => ts.slice(1).map((t, i) => t - ts[i]);
// Bins in ms: 240, 144, 120, 100, 80, 60, 50, 40, 30, 20 Hz and slower.
const EDGES = [4.2, 7, 8.4, 10, 12.5, 16.8, 20, 25, 33.4, 50, Infinity];
const histogram = (xs) => {
  const h = EDGES.map(() => 0);
  for (const x of xs) h[EDGES.findIndex((e) => x <= e)]++;
  return Object.fromEntries(EDGES.map((e, i) => [e === Infinity ? '>50' : `<=${e}`, h[i]]));
};
const summary = (ts, display) => {
  const iv = intervals(ts);
  const span = ts.length > 1 ? ts[ts.length - 1] - ts[0] : 1;
  return {
    fps: +(((ts.length - 1) * 1000) / span).toFixed(1),
    p50: q(iv, 0.5),
    p90: q(iv, 0.9),
    p99: q(iv, 0.99),
    max: iv.length ? +Math.max(...iv).toFixed(1) : null,
    missed: display ? iv.filter((x) => x > display * 1.5).length : null,
    n: iv.length,
    histogram: histogram(iv),
  };
};

// The display's own interval: the page's rAF with the hero at rest.
const display = uncapped
  ? null
  : await page.evaluate(
      () =>
        new Promise((resolve) => {
          const ts = [];
          const step = (t) => {
            ts.push(t);
            if (ts.length < 90) requestAnimationFrame(step);
            else {
              const iv = ts.slice(1).map((x, i) => x - ts[i]).sort((a, b) => a - b);
              resolve(iv[Math.floor(iv.length / 2)]);
            }
          };
          requestAnimationFrame(step);
        }),
    );

// The interval a lane is held to: the display's, or uncapped the target's.
const interval = uncapped ? 1000 / targetHz : display;

const results = {};
for (const lane of lanes) {
  if (lanes.length > 1) await page.click(`[data-hero-lanes] button[data-lane="${lane}"]`);
  await page.mouse.move(body.x, body.y);
  await wait(2000);
  await page.evaluate(() => {
    const t = globalThis.__heroTrace;
    t.frames.length = 0;
    t.presented.length = 0;
    t.booleans.length = 0;
  });
  const t0 = Date.now();
  const r = Math.min(canvas.width, canvas.height) * 0.12;
  let i = 0;
  while (Date.now() - t0 < secs * 1000) {
    const a = (i++ / 120) * Math.PI * 4;
    await page.mouse.move(body.x + r * Math.cos(a), body.y + r * Math.sin(a));
    await wait(16);
  }
  const d = await page.evaluate(() => {
    const t = globalThis.__heroTrace;
    return {
      frames: t.frames.map((f) => f.t),
      showing: t.frames.map((f) => f.showing),
      presented: [...t.presented],
      booleans: t.booleans.map((b) => ({ t: b.t, ms: b.ms, workMs: b.workMs, lane: b.lane, blockMs: b.blockMs })),
      readout: `${document.querySelector('[data-hero-figures]')?.textContent} | ${document.querySelector('[data-hero-context]')?.textContent}`,
    };
  });
  const resident = lane === 'resident' && d.showing.some((s) => s === 'resident');
  const shown = resident ? d.presented : d.frames;
  const bs = d.booleans.filter((b) => b.lane === lane);
  const span = bs.length > 1 ? bs[bs.length - 1].t - bs[0].t : 0;
  results[lane] = {
    shown: summary(shown, interval),
    page: summary(d.frames, interval),
    boolean: {
      n: bs.length,
      // ms: the uniform clock (cut taken to result on screen) on builds that
      // have it; workMs: Crater's work in the worker alone.
      p50: q(bs.map((b) => b.ms), 0.5),
      p90: q(bs.map((b) => b.ms), 0.9),
      p95: q(bs.map((b) => b.ms), 0.95),
      max: bs.length ? +Math.max(...bs.map((b) => b.ms)).toFixed(1) : null,
      workP50: bs.some((b) => b.workMs != null) ? q(bs.map((b) => b.workMs ?? 0), 0.5) : null,
      workP95: bs.some((b) => b.workMs != null) ? q(bs.map((b) => b.workMs ?? 0), 0.95) : null,
      histogram: histogram(bs.map((b) => b.ms)),
      perSecond: span ? +(((bs.length - 1) * 1000) / span).toFixed(1) : null,
      blockP50: lane === 'resident' ? q(bs.map((b) => b.blockMs ?? 0), 0.5) : null,
      blockP90: lane === 'resident' ? q(bs.map((b) => b.blockMs ?? 0), 0.9) : null,
    },
    readout: d.readout,
  };
  writeFileSync(join(out, `pace-raw-${tag}-${lane}.json`), JSON.stringify(d));
}
await browser.close();

// The check: the GPU lane keeps up with the others at the display's rate,
// or uncapped at TARGET_HZ (the others run far above it there).
let verdict = null;
if (results.resident) {
  // Its frame rate within 5% of the slowest other lane (uncapped: of
  // TARGET_HZ, when that is lower), and no more missed intervals than the
  // worst other lane plus 2% of the intervals.
  const others = lanes.filter((l) => l !== 'resident').map((l) => results[l].shown);
  const slowest = others.length ? Math.min(...others.map((o) => o.fps)) : Infinity;
  const floor = Math.min(slowest, uncapped ? targetHz : Infinity);
  const missedOther = others.length ? Math.max(...others.map((o) => o.missed)) : 0;
  const r = results.resident.shown;
  const ok = Number.isFinite(floor) && r.fps >= floor * 0.95 && r.missed <= missedOther + Math.ceil(r.n * 0.02);
  verdict = { ok, target: uncapped ? targetHz : null, intervalMs: +interval.toFixed(2), resident: r.fps, slowestOther: slowest, floor, missed: r.missed, n: r.n, missedOther };
}
const report = { tag, headed, uncapped, targetHz: uncapped ? targetHz : null, dpr, width, height, display, results, verdict, logs: logs.slice(0, 30) };
writeFileSync(join(out, `pace-${tag}.json`), JSON.stringify(report, null, 1));
for (const [lane, r] of Object.entries(results)) {
  console.log(
    `${tag} ${lane}: ${r.shown.fps} fps (p50 ${r.shown.p50} ms, p90 ${r.shown.p90}, p99 ${r.shown.p99}${r.shown.missed != null ? `, missed ${r.shown.missed}/${r.shown.n}` : ''}), Boolean p50 ${r.boolean.p50} ms p95 ${r.boolean.p95} (work p50 ${r.boolean.workP50}), ${r.boolean.perSecond} per s`,
  );
}
if (verdict)
  console.log(
    `check${verdict.target ? ` at ${verdict.target} Hz` : ' at the display rate'} (missed: over ${+(verdict.intervalMs * 1.5).toFixed(1)} ms): GPU lane ${verdict.resident} fps (missed ${verdict.missed}/${verdict.n}) vs floor ${verdict.floor} fps (slowest other ${verdict.slowestOther}, missed ${verdict.missedOther}): ${verdict.ok ? 'ok' : 'FAILS'}`,
  );
if (verdict && !verdict.ok && process.env.CHECK === '1') process.exit(1);

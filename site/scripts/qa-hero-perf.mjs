// Frame-time QA of the home hero's three lanes, and the visitor tool's size
// on hover (frame by frame):
//   MODE=gpu|nowebgpu PART=perf|hover node scripts/qa-hero-perf.mjs OUT_DIR [base URL]
// perf: per lane, 6 s of pointer play over the body (move, hold, release,
// leave), then main-thread frame intervals, the frames the resident lane
// presented, Boolean ms and updates per second. DPR=2 renders at a Retina
// pixel ratio; CPU=4 throttles the CPU four times (a slower machine).
// hover: enter, move, hold, leave, with the tool's size every frame and a
// screenshot every 80 ms. Hold the GPU lock while it runs.
import { chromium } from 'playwright-core';
import { mkdirSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const [out, base = 'http://127.0.0.1:5191'] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const root = join(process.env.LOCALAPPDATA, 'ms-playwright');
const dir = readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort().reverse()[0];
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const mode = process.env.MODE ?? 'gpu';
const part = process.env.PART ?? 'perf';
const dpr = Number(process.env.DPR ?? 1);
const cpu = Number(process.env.CPU ?? 1);
const width = Number(process.env.WIDTH ?? 1440);
const height = Number(process.env.HEIGHT ?? 1000);

const args = ['--enable-gpu', '--use-angle=d3d11', '--ignore-gpu-blocklist', '--enable-gpu-rasterization'];
if (mode === 'gpu') args.push('--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU');
else args.push('--disable-features=WebGPU,Vulkan');
const browser = await chromium.launch({ executablePath: join(root, dir, 'chrome-win64', 'chrome.exe'), headless: true, args });
const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: dpr });
if (mode !== 'gpu') {
  await context.addInitScript(() => {
    delete Navigator.prototype.gpu;
  });
  await context.route(/\.worker/, async (route) => {
    const response = await route.fetch();
    const body = await response.text();
    await route.fulfill({ response, body: `delete WorkerNavigator.prototype.gpu;\n${body}` });
  });
}
await context.addInitScript(() => {
  globalThis.__longTasks = [];
  try {
    new PerformanceObserver((l) => {
      for (const e of l.getEntries()) globalThis.__longTasks.push([e.startTime, e.duration]);
    }).observe({ entryTypes: ['longtask'] });
  } catch {}
});
const page = await context.newPage();
const logs = [];
page.on('console', (m) => ['error', 'warning', 'info'].includes(m.type()) && logs.push(`[${m.type()}] ${m.text()}`.slice(0, 200)));
page.on('pageerror', (e) => logs.push(`[pageerror] ${e.message}`));
if (cpu > 1) {
  const cdp = await context.newCDPSession(page);
  await cdp.send('Emulation.setCPUThrottlingRate', { rate: cpu });
}
await page.goto(base + '/?heroTrace=1', { waitUntil: 'load' });
await wait(6500);
const hero = await page.$('.hero');
const box = await hero.boundingBox();
const canvas = await (await page.$('#hero-canvas')).boundingBox();
// The body's centre on screen (it sits right of centre on wide views).
const centre = await page.evaluate(() => {
  const c = document.querySelector('#hero-canvas').getBoundingClientRect();
  return { x: c.left + c.width * 0.5, y: c.top + c.height * 0.5 };
});
const body = { x: canvas.x + canvas.width * (width > 900 ? 0.68 : 0.5), y: canvas.y + canvas.height * 0.5 };
void centre;
const q = (xs, p) => {
  if (!xs.length) return 0;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(s.length * p))];
};
const intervals = (ts) => ts.slice(1).map((t, i) => t - ts[i]);
const summary = (ts) => {
  const iv = intervals(ts);
  const span = ts.length > 1 ? ts[ts.length - 1] - ts[0] : 1;
  return {
    fps: +(((ts.length - 1) * 1000) / span).toFixed(1),
    p50: +q(iv, 0.5).toFixed(1),
    p95: +q(iv, 0.95).toFixed(1),
    max: +Math.max(0, ...iv).toFixed(1),
    over25: iv.filter((x) => x > 25).length,
    over40: iv.filter((x) => x > 40).length,
    n: iv.length,
  };
};
const lanes = await page.evaluate(() => [...document.querySelectorAll('[data-hero-lanes] button[aria-disabled="false"]')].map((b) => b.dataset.lane));
const play = async () => {
  // Enter from the left, circle over the body, hold, release, leave.
  await page.mouse.move(box.x + 20, body.y);
  await wait(200);
  for (let i = 0; i <= 20; i++) {
    await page.mouse.move(box.x + 20 + ((body.x - box.x - 20) * i) / 20, body.y);
    await wait(16);
  }
  const r = Math.min(canvas.width, canvas.height) * 0.12;
  for (let i = 0; i < 120; i++) {
    const a = (i / 120) * Math.PI * 4;
    await page.mouse.move(body.x + r * Math.cos(a), body.y + r * Math.sin(a));
    await wait(16);
  }
  await page.mouse.down();
  await wait(1500);
  await page.mouse.up();
  await wait(600);
  await page.mouse.move(box.x + box.width - 5, box.y + 5, { steps: 10 });
  await page.mouse.move(box.x + box.width + 50, box.y + box.height + 50);
  await wait(800);
};

const results = [];
if (part === 'perf') {
  for (const lane of lanes.length ? lanes : ['cpu']) {
    if (lanes.length > 1) await page.click(`[data-hero-lanes] button[data-lane="${lane}"]`);
    await wait(2500);
    await page.evaluate(() => {
      const t = globalThis.__heroTrace;
      t.frames.length = 0;
      t.presented.length = 0;
      t.booleans.length = 0;
      globalThis.__longTasks.length = 0;
    });
    const t0 = await page.evaluate(() => performance.now());
    await play();
    const data = await page.evaluate(() => ({ trace: globalThis.__heroTrace, long: globalThis.__longTasks, figures: document.querySelector('[data-hero-figures]')?.textContent, context: document.querySelector('[data-hero-context]')?.textContent }));
    const ms = data.trace.booleans.filter((b) => b.lane === lane).map((b) => b.ms);
    const bt = data.trace.booleans.map((b) => b.t);
    const presenting = lane === 'resident';
    results.push({
      lane,
      main: summary(data.trace.frames.map((f) => f.t)),
      shown: presenting ? summary(data.trace.presented) : summary(data.trace.frames.map((f) => f.t)),
      boolean: { p50: +q(ms, 0.5).toFixed(1), p95: +q(ms, 0.95).toFixed(1), blockP50: +q(data.trace.booleans.map((b) => b.blockMs ?? 0), 0.5).toFixed(1), blockMax: +Math.max(0, ...data.trace.booleans.map((b) => b.blockMs ?? 0)).toFixed(1), perS: bt.length > 1 ? +(((bt.length - 1) * 1000) / (bt[bt.length - 1] - bt[0])).toFixed(1) : 0 },
      longTasksMs: Math.round(data.long.filter(([s]) => s >= t0).reduce((a, [, d]) => a + d, 0)),
      readout: `${data.figures} | ${data.context}`,
    });
  }
  writeFileSync(join(out, `perf-${mode}-dpr${dpr}-cpu${cpu}.json`), JSON.stringify(results, null, 1));
  console.log(JSON.stringify({ mode, dpr, cpu, results, logs: logs.slice(0, 10) }, null, 1));
} else {
  // Hover: enter, move, hold, leave, a screenshot every 80 ms.
  const lane = process.env.LANE;
  if (lane && lanes.length > 1 && lanes.includes(lane)) await page.click(`[data-hero-lanes] button[data-lane="${lane}"]`);
  await page.mouse.move(box.x + 30, body.y);
  await wait(1500);
  await page.evaluate(() => {
    globalThis.__heroTrace.frames.length = 0;
  });
  const shots = [];
  let shooting = true;
  const shoot = (async () => {
    let i = 0;
    while (shooting) {
      const name = `hover-${mode}-${String(i++).padStart(3, '0')}.png`;
      await page.screenshot({ path: join(out, name), clip: { x: body.x - 260, y: body.y - 260, width: 520, height: 520 } });
      shots.push(name);
      await wait(50);
    }
  })();
  for (let i = 0; i <= 12; i++) {
    await page.mouse.move(box.x + 30 + ((body.x - box.x - 30) * i) / 12, body.y);
    await wait(16);
  }
  for (let i = 0; i < 60; i++) {
    await page.mouse.move(body.x + 40 * Math.sin(i / 10), body.y + 30 * Math.cos(i / 13));
    await wait(16);
  }
  await page.mouse.down();
  await wait(1200);
  await page.mouse.up();
  await wait(700);
  // Place two, then hover beside them.
  await page.mouse.click(body.x - 60, body.y - 40);
  await wait(500);
  await page.mouse.click(body.x + 70, body.y + 50);
  await wait(500);
  for (let i = 0; i < 90; i++) {
    await page.mouse.move(body.x - 130 + i * 3, body.y + 10 * Math.sin(i / 7));
    await wait(16);
  }
  await page.mouse.move(box.x + box.width + 40, body.y, { steps: 6 });
  await wait(900);
  shooting = false;
  await shoot;
  const frames = await page.evaluate(() => globalThis.__heroTrace.frames);
  // Jumps: frame to frame changes of the tool's size larger than an eased
  // step could make (the Boolean lands at most 30 times a second).
  const jumps = [];
  for (let i = 1; i < frames.length; i++) {
    const a = frames[i - 1], b = frames[i];
    if (Math.abs(b.tool - a.tool) > 0.03 || Math.abs(b.ghostStrength - a.ghostStrength) > 0.12) jumps.push({ i, t: Math.round(b.t), from: a.tool.toFixed(3), to: b.tool.toFixed(3), s0: a.ghostStrength.toFixed(2), s1: b.ghostStrength.toFixed(2) });
  }
  writeFileSync(join(out, `hover-${mode}-trace.json`), JSON.stringify(frames));
  console.log(JSON.stringify({ mode, frames: frames.length, shots: shots.length, jumps: jumps.slice(0, 40), nJumps: jumps.length, logs: logs.slice(0, 10) }, null, 1));
}
await browser.close();

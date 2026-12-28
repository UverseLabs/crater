// Sharing cards of every page but the homepage: public/og-vs*.jpg and
// public/og/*.jpg (1200 x 630). Each shows its own picture: the live 3D view of
// the page itself, or for a page without one, that of a docs page. No figures
// are printed, so the cards never go out of date with the data.
//
//   CHROMIUM_PATH=/path/to/chrome node scripts/make-cards.mjs [url] [card …]
//
// A card is named as its file (`og/docs-repair`), or by the start of several
// (`tool-`).
//
// The url is a running `npm run dev` (the default). Rerun when a page is added
// or renamed; the build fails while a page has no card. Titles come from the
// pages themselves. The homepage's card is made by `npm run cover`.
import { chromium } from 'playwright-core';
import { mkdirSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const site = join(dirname(fileURLToPath(import.meta.url)), '..');
const [base = 'http://127.0.0.1:5180', ...only] = process.argv.slice(2);
const font = readFileSync(join(site, 'node_modules/@fontsource-variable/geologica/files/geologica-latin-full-normal.woff2')).toString('base64');

const { createServer } = await import('vite');
const loader = await createServer({ configFile: false, root: site, logLevel: 'error', optimizeDeps: { noDiscovery: true, include: [] }, server: { middlewareMode: true, watch: null, ws: false, hmr: false }, appType: 'custom' });
const { pages } = await loader.ssrLoadModule('/src/docs/content.ts');
const { guides } = await loader.ssrLoadModule('/src/guides.ts');
const { tools } = await loader.ssrLoadModule('/src/tools/catalog.ts');
const { logoHtml } = await loader.ssrLoadModule('/src/lib/common.ts');
await loader.close();

/** The live view of a docs page, on another model than its own where one is named. */
const docs = (id, model) => ({ page: `docs/${id}/`, view: '.preview-frame', ready: '.preview-frame.is-live', model });
const tool = (slug) => ({ page: `tools/${slug}/`, view: '.tool-stage', ready: '.tool[data-state]:not(.is-busy)' });
/** Docs pages without an operation of their own, or with the same picture as another. */
const MODELS = {
  overview: docs('remesh', 'Jug 01'),
  modes: docs('simplify', 'Lion Head'),
  exactness: docs('booleans', 'Baseball 01'),
  credits: docs('geodesic', 'Bull Head'),
  vertexnormals: docs('vertexnormals', 'Croissant'),
};
const GUIDES = {
  'choose-mesh-boolean-library': docs('booleans', 'Concrete Cat Statue'),
  'mesh-boolean-threejs': docs('booleans', 'Marble Bust 01'),
  'mesh-boolean-rust': docs('booleans', 'Rubber Duck Toy'),
  'convert-stl-obj-ply': docs('interchange', 'Bronze Shark Statue'),
  'gpu-mesh-processing-rust': docs('smoothing', 'Horse Statue 01'),
  'repair-stl-rust': docs('cleanup', 'Marble Bust 01'),
  'simplify-mesh-lod-rust': docs('simplify', 'Horse Head'),
  'slice-stl-layers-rust': docs('slice', 'Garden Gnome'),
  'watertight-mesh': docs('adjacency', 'Concrete Cat Statue'),
  'fix-non-manifold-edges': docs('repair', 'Rubber Duck Toy'),
  'reduce-stl-file-size': docs('simplify', 'Rubber Duck Toy'),
  'split-stl-for-printing': tool('split-mesh'),
  'merge-stl-files': docs('booleans', 'Jug 01'),
  'stl-wrong-size': docs('sampling', 'Concrete Cat Statue'),
  'convert-3mf-to-stl': tool('convert-3d-files'),
  'convert-glb-fbx-blend-to-stl': docs('crease', 'Bull Head'),
  'meshmixer-alternative': docs('crease', 'Horse Head'),
};

const compare = 'Same meshes. Same machine.';
const cards = {
  'og-vs': ['Crater compared', compare, docs('booleans', 'Lambis Shell')],
  'og-vs-manifold': ['Crater vs Manifold', compare, docs('booleans', 'Bull Head')],
  'og-vs-meshlib': ['Crater vs MeshLib', compare, docs('offset', 'Rubber Duck Toy')],
  'og-vs-trueform': ['Crater vs Trueform', compare, docs('slice', 'Bronze Shark Statue')],
  'og/tools': ['Free 3D mesh tools', 'In your browser. No upload, no account.', docs('split', 'Concrete Cat Statue')],
  'og/editor': ['Free 3D mesh editor', 'In your browser. No upload, no account.', { page: 'tools/', view: '.editor-card img', ready: '.editor-card img' }],
  ...Object.fromEntries(tools.map((t) => [`og/tool-${t.slug}`, [t.title, 'Free, in your browser. No upload.', tool(t.slug)]])),
  'og/guides': ['Guides', 'For your files and for your code.', docs('crease', 'Gothic Statue')],
  ...Object.fromEntries(guides.map((g) => [`og/guide-${g.id}`, [g.title, g.audience === 'files' ? 'Free, in your browser. No upload.' : 'A Crater guide, with complete code.', GUIDES[g.id] ?? docs('remesh', 'Horse Head')]])),
  'og/docs': ['Docs', 'Every operation, with a live preview.', docs('segmentation', 'Drill 01')],
  ...Object.fromEntries(pages.map((p) => [`og/docs-${p.id}`, [p.title, p.group === 'Operations' ? 'Code, guarantees, measured times.' : 'Crater docs.', MODELS[p.id] ?? docs(p.id)]])),
  'og/brand': ['Brand', 'Logo, colours and typeface.', undefined],
  'og/support': ['Support Crater', 'Donate or become a sponsor.', docs('sampling', 'Garden Gnome')],
  'og/support-thank-you': ['Thank you, really!', 'Your donation helps keep Crater free.', docs('knn', 'Rubber Duck Toy')],
  'og/support-cancelled': ['No worries!', 'Crater stays free for you either way.', docs('signed', 'Rubber Duck Toy')],
  'og/privacy': ['Privacy', 'No cookies. Your files stay with you.', docs('crease', 'Wooden Lantern 01')],
};
mkdirSync(join(site, 'public/og'), { recursive: true });

const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH, args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist', '--enable-unsafe-webgpu'] });
const context = await browser.newContext({ viewport: { width: 1360, height: 900 }, deviceScaleFactor: 2 });

async function picture({ page: path, view, ready, model }) {
  const page = await context.newPage();
  try {
    await page.goto(`${base}/${path}`);
    await page.waitForSelector(ready, { timeout: 20_000 });
    // Only the model: no buttons, handles or numbers over it.
    await page.addStyleTag({ content: '.tool-stage > :not(canvas), .preview-frame > :not(canvas) { visibility: hidden !important; }' });
    if (model) {
      const select = page.locator('select').filter({ has: page.locator('option', { hasText: model }) }).first();
      await select.selectOption({ label: (await select.locator('option', { hasText: model }).first().textContent()).trim() });
    }
    await page.waitForTimeout(model ? 5500 : 3000);
    return (await page.locator(view).first().screenshot({ type: 'png' })).toString('base64');
  } finally {
    await page.close();
  }
}

const card = ([title, line], image, wide) => `<style>
  @font-face { font-family: G; src: url(data:font/woff2;base64,${font}); font-weight: 100 900; }
  * { margin: 0; box-sizing: border-box; }
  body { width: 1200px; height: 630px; background: #e6e6e4; font-family: G; color: #000; overflow: hidden; }
  .picture { position: absolute; top: 0; right: ${wide ? -110 : 0}px; height: 630px; width: ${wide ? 900 : 680}px; background: url(data:image/png;base64,${image}) ${wide ? '58%' : '50%'} 50% / cover; -webkit-mask: linear-gradient(90deg, transparent, #000 ${wide ? 45 : 12}%); }
  .logo { position: absolute; left: 64px; top: 60px; color: #000; }
  .logo svg, .logo img { height: 40px; width: auto; display: block; }
  h1 { position: absolute; left: 64px; bottom: 160px; width: 530px; font-size: ${title.length > 34 ? 52 : title.length > 22 ? 58 : 70}px; line-height: 1.02; font-weight: 620; letter-spacing: -0.02em; text-wrap: balance; }
  p { position: absolute; left: 65px; bottom: 58px; font-size: 26px; line-height: 1.45; width: 560px; }
  p span { color: #6b6b6b; }
  .mark { position: absolute; right: 90px; top: 135px; }
  .mark svg { height: 360px; width: 360px; }
</style>${image ? '<div class="picture"></div>' : `<div class="mark">${readFileSync(join(site, 'public/favicon.svg'), 'utf8')}</div>`}
<div class="logo">${logoHtml()}</div>
<h1>${title.replace(' vs ', '<br>vs ').replace(' compared', '<br>compared')}</h1><p>${line}<br><span>Open source, MIT.</span></p>`;

const queue = Object.entries(cards).filter(([file]) => !only.length || only.some((o) => (o.endsWith('-') ? file.includes(o) : file === o)));
const total = queue.length;
let failed = 0;
// Four at a time: one graphics card.
await Promise.all(Array.from({ length: 4 }, async () => {
  const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, deviceScaleFactor: 1 });
  while (queue.length) {
    const [file, [title, line, source]] = queue.shift();
    try {
      await page.setContent(card([title, line], source && (await picture(source)), source?.view === '.tool-stage' || source?.page === 'tools/'));
      await page.evaluate(() => document.fonts.ready);
      await page.screenshot({ path: join(site, 'public', `${file}.jpg`), type: 'jpeg', quality: 84 });
    } catch (error) {
      failed++;
      console.log(`FAIL ${file}: ${error.message.split('\n')[0]}`);
    }
  }
}));
console.log(`${total - failed} cards`);
await browser.close();
if (failed) process.exitCode = 1;

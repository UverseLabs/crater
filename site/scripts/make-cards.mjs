// Sharing cards of the comparison, guide, tool and docs pages:
// public/og-vs*.jpg and public/og/*.jpg (1200 x 630).
// The moon and logo come from public/og.jpg; only the words change. No
// figures are printed, so the cards never go out of date with the data.
//
//   CHROMIUM_PATH=/path/to/chrome node scripts/make-cards.mjs
//
// Rerun after `npm run cover`, or when a page is added or renamed; the build
// fails while a page has no card. Titles come from the pages themselves.
import { chromium } from 'playwright-core';
import { mkdirSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const site = join(dirname(fileURLToPath(import.meta.url)), '..');
const b64 = (path) => readFileSync(join(site, path)).toString('base64');
const cover = b64('public/og.jpg');
const font = b64('node_modules/@fontsource-variable/geologica/files/geologica-latin-full-normal.woff2');

const { createServer } = await import('vite');
const loader = await createServer({ configFile: false, root: site, logLevel: 'error', optimizeDeps: { noDiscovery: true, include: [] }, server: { middlewareMode: true, watch: null }, appType: 'custom' });
const { pages } = await loader.ssrLoadModule('/src/docs/content.ts');
const { guides } = await loader.ssrLoadModule('/src/guides.ts');
const { tools } = await loader.ssrLoadModule('/src/tools/catalog.ts');
await loader.close();

const compare = 'Same meshes. Same machine.';
const cards = {
  'og-vs': ['Crater compared', compare],
  'og-vs-manifold': ['Crater vs Manifold', compare],
  'og-vs-meshlib': ['Crater vs MeshLib', compare],
  'og-vs-trueform': ['Crater vs Trueform', compare],
  'og/tools': ['Free 3D mesh tools', 'In your browser. No upload, no account.'],
  'og/editor': ['Free 3D mesh editor', 'In your browser. No upload, no account.'],
  ...Object.fromEntries(tools.map((t) => [`og/tool-${t.slug}`, [t.title, 'Free, in your browser. No upload.']])),
  'og/guides': ['Guides', 'Mesh processing in Rust, with complete programs.'],
  ...Object.fromEntries(guides.map((g) => [`og/guide-${g.id}`, [g.title, 'A Crater guide, with complete code.']])),
  ...Object.fromEntries(pages.map((p) => [`og/docs-${p.id}`, [p.title, p.group === 'Operations' ? 'Code, guarantees, measured times.' : 'Crater docs.']])),
};
mkdirSync(join(site, 'public/og'), { recursive: true });

const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
try {
  const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, deviceScaleFactor: 1 });
  for (const [file, [title, line]] of Object.entries(cards)) {
    await page.setContent(`<style>
      @font-face { font-family: G; src: url(data:font/woff2;base64,${font}); font-weight: 100 900; }
      * { margin: 0; }
      body { width: 1200px; height: 630px; background: url(data:image/jpeg;base64,${cover}); font-family: G; color: #fff; overflow: hidden; }
      i { position: absolute; background: #000; }
      h1 { position: absolute; left: 64px; bottom: 160px; width: 580px; font-size: ${title.length > 34 ? 56 : title.length > 22 ? 64 : 76}px; line-height: 1; font-weight: 620; letter-spacing: -0.02em; }
      p { position: absolute; left: 65px; bottom: 58px; font-size: 27px; line-height: 1.45; }
      p span { color: #8d8d8d; }
    </style><i style="left:0;top:130px;width:654px;height:350px"></i><i style="left:0;top:480px;width:705px;height:150px"></i>
    <h1>${title.replace(' vs ', '<br>vs ').replace(' compared', '<br>compared')}</h1><p>${line}<br><span>Open source, MIT.</span></p>`);
    await page.evaluate(() => document.fonts.ready);
    await page.screenshot({ path: join(site, 'public', `${file}.jpg`), type: 'jpeg', quality: 82 });
  }
  console.log(`${Object.keys(cards).length} cards`);
} finally {
  await browser.close();
}

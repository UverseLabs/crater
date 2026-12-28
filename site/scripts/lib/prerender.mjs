// Vite plugin: the site reads without JavaScript.
//
// The page scripts fill the comparison table, its notes, the size table, the
// logos and the whole docs article in the browser. Assistants, link
// previewers and many crawlers do not run scripts, so this plugin writes the
// same markup into the served HTML, at dev-serve time and at build time. It
// calls the very functions the page scripts call (src/prerender.ts, loaded
// through Vite's SSR loader), on the same crater.json, so the served HTML and
// the running page cannot diverge; the scripts then only take over.
//
//   every page   [data-logo], [data-hardware]
//   home         [data-compare], [data-compare-notes], [data-small], [data-sponsors]
//   docs         [data-docs-nav], [data-docs-article]: every docs page as a
//                `[data-doc-page]` section; a boot script in the head shows
//                one, as the running page does
//   /docs/<id>/  one HTML file per docs page (that page alone), with its own
//                title, description and canonical URL, and `<base href="../">`
//                so every relative URL and every `#id` link resolves against
//                /docs/ (a contents link there opens /docs/#id, the running page)
//   /vs/, /guides/  one HTML file per comparison and guide, from vs/index.html
//   /tools/, /es/, /pt/, /de/, /ja/  the tool pages, in English and the other languages
//   /docs/<id>.md, /guides/<id>.md   the same pages as plain Markdown
//   /llms.txt, /llms-full.txt, /sitemap.xml
//
// In a build the extra files are written after the bundle, from the built
// docs/index.html, so they carry the hashed asset URLs.
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

/** crater.json records which report each figure was read from. That is for the generator; the site doesn't ship it. */
const SOURCE_KEYS = new Set(['base', 'source', 'sources', 'laneSources', 'competitorSources', 'residentSource', 'pairedSource', 'gpuSource']);
export function withoutSources(value) {
  if (Array.isArray(value)) return value.map(withoutSources);
  if (!value || typeof value !== 'object') return value;
  return Object.fromEntries(Object.entries(value).filter(([key]) => !SOURCE_KEYS.has(key)).map(([key, v]) => [key, withoutSources(v)]));
}

const escape = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

/** Puts `content` into every empty element that carries the attribute. */
function fillSlot(html, attribute, content) {
  const slot = new RegExp(`(<([a-z]+)\\b[^>]*\\s${attribute}(?![\\w-])[^>]*>)\\s*(</\\2>)`, 'g');
  return html.replace(slot, (_, open, _tag, close) => `${open}${content}${close}`);
}

const between = (html, start, end, content) => {
  const a = html.indexOf(start);
  const b = html.indexOf(end, a);
  if (a < 0 || b < 0) throw new Error(`crater-prerender: marker ${start} is missing`);
  return html.slice(0, a + start.length) + content + html.slice(b);
};

const section = (page) => `<section data-doc-page="${page.id}" id="${page.id}">${page.html}</section>`;

/** Runs before first paint: with scripts on, one docs page shows (the hash,
    else the page this URL was prerendered for, else the first), as the page
    script will render it; without scripts every page stays readable. */
const bootScript = (ids) =>
  `<script>(function(d){var ids=${JSON.stringify(ids)},id=location.hash.slice(1);if(ids.indexOf(id)<0)id=d.getAttribute('data-docs-current');if(ids.indexOf(id)<0)id=ids[0];d.className+=' js';var s=document.createElement('style');s.textContent='[data-doc-page]:not([data-doc-page="'+id+'"]){display:none}';document.head.appendChild(s);})(document.documentElement)</script>`;

/** Right after the contents: marks the current page and folds the contents
    on narrow screens, before first paint (the page script does both again). */
const navScript = (ids) =>
  `<script>(function(fold,d){var ids=${JSON.stringify(ids)},id=location.hash.slice(1);if(ids.indexOf(id)<0)id=d.getAttribute('data-docs-current');if(ids.indexOf(id)<0)id=ids[0];var a=fold.querySelectorAll('a[aria-current]'),i;for(i=0;i<a.length;i++)a[i].removeAttribute('aria-current');a=fold.querySelector('a[href="./'+id+'/"]');if(a)a.setAttribute('aria-current','page');if(matchMedia('(max-width: 1099px)').matches)fold.open=false;})(document.currentScript.previousElementSibling,document.documentElement)</script>`;

const pageHref = (id) => `./${id}/`;

/** A comparison, guide or tool page (`ArticlePage` in src/guides.ts) from the (filled)
    vs/index.html or tools/index.html template. The template sits one level deep; a page two levels
    deep gets `<base href="../../">`. */
function articleVariant(templateHtml, page, site, render) {
  let html = templateHtml.split('__VS_TITLE__').join(escape(page.title)).split('__VS_DESCRIPTION__').join(escape(page.description));
  html = fillSlot(html, 'data-vs-article', page.html);
  html = html.replace(/(<link rel="canonical" href=")[^"]*(")/, `$1${site}${page.path}$2`);
  html = setMeta(html, 'property', 'og:url', `${site}${page.path}`);
  html = setCard(html, `${site}/${page.card}`, page.cardAlt);
  html = addHead(html, [render.alternates(page.path), page.noindex ? '<meta name="robots" content="noindex" />' : '', ldJson(page.jsonLd), page.path.startsWith('/guides/') && page.path !== '/guides/' ? markdownLink(`${site}${page.path.slice(0, -1)}.md`) : '']);
  if (page.path.split('/').length > 3) html = html.replace('<base href="../" />', '<base href="../../" />');
  if (page.locale) html = render.localFrame(html, page.locale);
  const section = page.path.split('/')[1];
  html = html.replace(`href="../${section}/">`, `href="../${section}/" aria-current="page">`);
  return html.replace('href="#main"', `href=".${page.path}#main"`);
}

const ldJson = (value) => `<script type="application/ld+json">${JSON.stringify(value).replace(/</g, '\\u003c')}</script>`;
const markdownLink = (url) => `<link rel="alternate" type="text/markdown" href="${url}" />`;
const addHead = (html, parts) => html.replace('</head>', () => `${parts.filter(Boolean).map((p) => `  ${p}\n`).join('')}  </head>`);

function setCard(html, card, alt) {
  let out = html;
  for (const [key, prefix] of [['property', 'og'], ['name', 'twitter']]) {
    out = setMeta(out, key, `${prefix}:image`, card);
    out = setMeta(out, key, `${prefix}:image:alt`, alt);
  }
  return out;
}

/** The prerendered blocks of whichever page this is (slots that are absent stay untouched). */
function fillPage(html, render) {
  const { logo, hardware, themeBoot, themeButton, social } = render.shared();
  let out = fillSlot(fillSlot(html, 'data-logo', logo), 'data-hardware', escape(hardware));
  out = out.replace('<!--theme:boot-->', themeBoot).replace('<!--theme:button-->', themeButton).replace('<!--footer:social-->', social);
  if (out.includes('<!--editor:json-ld-->')) out = out.replace('<!--editor:json-ld-->', `${render.alternates('/editor/')}\n    ${ldJson(render.editorJsonLd())}`);
  if (/\sdata-compare(?![\w-])/.test(out)) {
    const home = render.home();
    out = fillSlot(fillSlot(fillSlot(fillSlot(out, 'data-compare', home.compare), 'data-compare-notes', home.notes), 'data-small', home.small), 'data-faq', home.faq);
    out = fillSlot(out, 'data-sponsors', home.sponsors);
  }
  if (/\sdata-docs-article(?![\w-])/.test(out)) {
    for (const attribute of ['data-viewer-modes', 'data-preview-frame', 'data-viewer-status']) {
      if (out.split(attribute).length !== 2) throw new Error(`crater-prerender: expected one ${attribute} in docs/index.html`);
    }
    const docs = render.docs();
    const ids = docs.pages.map((p) => p.id);
    out = fillSlot(out, 'data-docs-nav', `<!--docs:nav-->${docs.nav('', pageHref)}<!--/docs:nav-->`);
    out = fillSlot(out, 'data-docs-article', `<!--docs:pages-->${docs.pages.map(section).join('\n')}<!--/docs:pages-->`);
    if (!out.includes('<!--docs:boot-->') || !out.includes('<!--docs:nav-script-->')) throw new Error('crater-prerender: docs/index.html lost its <!--docs:boot--> or <!--docs:nav-script--> marker');
    out = out.replace('<!--docs:boot-->', bootScript(ids)).replace('<!--docs:nav-script-->', navScript(ids));
  }
  return out;
}

const setMeta = (html, key, name, value) => {
  const tag = new RegExp(`(<meta ${key}="${name}" content=")[^"]*(")`);
  if (!tag.test(html)) throw new Error(`crater-prerender: <meta ${key}="${name}"> is missing from the page template`);
  return html.replace(tag, (_, a, b) => `${a}${escape(value)}${b}`);
};

/** /docs/<id>/ from the (filled) docs index: that page alone, with its own head. */
function docsVariant(indexHtml, page, docs, site) {
  const url = `${site}/docs/${page.id}/`;
  let html = indexHtml.replace(/<html lang="en"[^>]*>/, `<html lang="en" data-docs-current="${page.id}">`);
  // Relative URLs (assets, links, `#id`) resolve against /docs/, as on the index.
  html = html.replace(/(<meta charset="utf-8" \/>)/, `$1\n    <base href="../" />`);
  html = between(html, '<!--docs:pages-->', '<!--/docs:pages-->', section(page));
  html = between(html, '<!--docs:nav-->', '<!--/docs:nav-->', docs.nav(page.id, pageHref));
  html = html.replace(/<title>[^<]*<\/title>/, `<title>${escape(page.documentTitle)}</title>`);
  html = html.replace(/(<link rel="canonical" href=")[^"]*(")/, `$1${url}$2`);
  html = setMeta(html, 'name', 'description', page.description);
  html = setMeta(html, 'property', 'og:url', url);
  html = setMeta(html, 'property', 'og:title', page.documentTitle);
  html = setMeta(html, 'property', 'og:description', page.description);
  html = setMeta(html, 'name', 'twitter:title', page.documentTitle);
  html = setMeta(html, 'name', 'twitter:description', page.description);
  html = setCard(html, `${site}/${page.card}`, `${page.title}, in the Crater docs`);
  html = addHead(html, [ldJson(page.jsonLd), markdownLink(`${url.slice(0, -1)}.md`)]);
  // The skip link stays on this page (a bare `#doc` would resolve against the base).
  return html.replace('href="#doc"', `href="./${page.id}/#doc"`);
}

/** Date of the last commit that touched any of the files (paths from the repository root). */
function lastCommit(files) {
  try {
    const date = execFileSync('git', ['log', '-1', '--format=%cs', '--', ...files.map((f) => `:/${f}`)], { encoding: 'utf8' }).trim();
    return date || undefined;
  } catch {
    return undefined; // not a git checkout
  }
}

export default function craterPrerender({ root }) {
  let config;
  let devServer;
  let inner;
  let cached;

  /** src/prerender.ts: fresh from the dev server's module graph, or loaded once for a build. */
  async function render() {
    if (devServer) return devServer.ssrLoadModule('/src/prerender.ts');
    if (!cached) {
      const { createServer } = await import('vite');
      // A bare loader: no config file (this plugin must not start itself again), no HTTP, no watcher.
      inner = await createServer({
        configFile: false,
        root,
        logLevel: 'error',
        appType: 'custom',
        server: { middlewareMode: true, hmr: false, ws: false, watch: null },
        optimizeDeps: { noDiscovery: true, include: [] },
      });
      cached = await inner.ssrLoadModule('/src/prerender.ts');
    }
    return cached;
  }

  const site = () => JSON.parse(readFileSync(join(root, 'src/data/crater.json'), 'utf8')).project.site;
  const measurements = () => {
    const { hardware, gpu, sizes, fixtures, fixtureCounts, features, caseTables } = withoutSources(
      JSON.parse(readFileSync(join(root, 'src/data/crater.json'), 'utf8')),
    );
    return JSON.stringify({ hardware, gpu, sizes, fixtures, fixtureCounts, features, caseTables }, null, 2);
  };

  return {
    name: 'crater-prerender',
    configResolved(resolved) {
      config = resolved;
    },
    load(id) {
      if (id.split('?')[0].endsWith('/src/data/crater.json')) return JSON.stringify(withoutSources(JSON.parse(readFileSync(id.split('?')[0], 'utf8'))));
    },
    transformIndexHtml: {
      // After crater-data filled the {{ format:path }} tokens of the page itself.
      order: 'pre',
      async handler(html) {
        const filled = fillPage(html, await render());
        if (!devServer) return filled;
        // The dev server delivers the styles through the page script, so prerendered
        // text would show unstyled for a moment (a build links its stylesheets and has
        // no such moment). Hold the page until the entry module, and with it the styles,
        // has run; module scripts run in document order, so the second tag runs after it.
        return {
          html: filled,
          tags: [
            { tag: 'style', attrs: { id: 'dev-unstyled' }, children: 'body{visibility:hidden}', injectTo: 'head' },
            { tag: 'noscript', children: '<style>body{visibility:visible}</style>', injectTo: 'head' },
            { tag: 'script', attrs: { type: 'module' }, children: "document.getElementById('dev-unstyled')?.remove();", injectTo: 'body' },
          ],
        };
      },
    },
    configureServer(server) {
      devServer = server;
      const send = (res, type, body) => {
        res.statusCode = 200;
        res.setHeader('Content-Type', type);
        res.end(body);
      };
      server.middlewares.use(async (req, res, next) => {
        try {
          const path = (req.url ?? '').split('?')[0];
          const r = await render();
          if (path === '/docs/measurements.json') return send(res, 'application/json', measurements());
          if (path === '/llms.txt') return send(res, 'text/plain; charset=utf-8', r.llmsTxt());
          if (path === '/llms-full.txt') return send(res, 'text/plain; charset=utf-8', r.llmsFullTxt());
          if (path === '/sitemap.xml') return send(res, 'application/xml', r.sitemapXml());
          const article = [...r.vsPages(), ...r.guidePages(), ...r.toolPages(), ...r.localPages(), ...r.privacyPages()].find((p) => p.path === path || p.path === `${path}/`);
          if (article) {
            const from = article.tool ? 'tools/index.html' : 'vs/index.html';
            const template = await server.transformIndexHtml(`/${from}`, readFileSync(join(root, from), 'utf8'));
            return send(res, 'text/html; charset=utf-8', articleVariant(template, article, site(), r));
          }
          if (path.endsWith('.md')) {
            const file = r.markdownFiles().find((f) => f.path === path);
            if (file) return send(res, 'text/markdown; charset=utf-8', file.text);
          }
          const match = /^\/docs\/([\w-]+)\/?$/.exec(path);
          const docs = match && r.docs();
          const page = docs?.pages.find((p) => p.id === match[1]);
          if (!page) return next();
          if (!path.endsWith('/')) {
            res.statusCode = 301;
            res.setHeader('Location', `${path}/`);
            return res.end();
          }
          const index = await server.transformIndexHtml('/docs/index.html', readFileSync(join(root, 'docs/index.html'), 'utf8'));
          return send(res, 'text/html; charset=utf-8', docsVariant(index, page, docs, site()));
        } catch (error) {
          next(error);
        }
      });
    },
    async closeBundle() {
      if (config.command !== 'build') return;
      try {
        const r = await render();
        const out = join(root, config.build.outDir);
        const docs = r.docs();
        const index = readFileSync(join(out, 'docs/index.html'), 'utf8');
        for (const page of docs.pages) {
          mkdirSync(join(out, 'docs', page.id), { recursive: true });
          writeFileSync(join(out, 'docs', page.id, 'index.html'), docsVariant(index, page, docs, site()));
        }
        writeFileSync(join(out, 'docs/measurements.json'), measurements());
        const vsTemplate = readFileSync(join(out, 'vs/index.html'), 'utf8');
        const toolTemplate = readFileSync(join(out, 'tools/index.html'), 'utf8');
        const articles = [...r.vsPages(), ...r.guidePages(), ...r.toolPages(), ...r.localPages(), ...r.privacyPages()];
        for (const page of articles) {
          mkdirSync(join(out, page.path), { recursive: true });
          writeFileSync(join(out, page.path, 'index.html'), articleVariant(page.tool ? toolTemplate : vsTemplate, page, site(), r));
        }
        const markdown = r.markdownFiles();
        for (const file of markdown) writeFileSync(join(out, file.path), file.text);
        for (const card of [...docs.pages, ...articles].map((p) => p.card)) {
          if (!existsSync(join(out, card))) throw new Error(`crater-prerender: the sharing card public/${card} is missing; run scripts/make-cards.mjs`);
        }
        writeFileSync(join(out, 'llms.txt'), r.llmsTxt());
        writeFileSync(join(out, 'llms-full.txt'), r.llmsFullTxt());
        writeFileSync(join(out, 'sitemap.xml'), r.sitemapXml(lastCommit));
        // Before the launch nothing served may name the package or the private repository.
        if (!JSON.parse(readFileSync(join(root, 'src/data/crater.json'), 'utf8')).project.published) {
          const licenses = join(out, 'licenses.txt');
          writeFileSync(licenses, readFileSync(licenses, 'utf8').replace(/^Source: https:\/\/github\.com\/UverseLabs\/crater\r?\n/m, ''));
          const early = readdirSync(out, { recursive: true }).filter((f) => /\.(html|md|txt)$/.test(f)
            && /cargo add|crater-mesh|npm install|npmjs|github\.com\/(sponsors\/)?UverseLabs|View on GitHub/.test(readFileSync(join(out, f), 'utf8')));
          if (early.length) throw new Error(`crater-prerender: project.published is false, but these files name the package or repository: ${early.join(', ')}`);
        }
        config.logger.info(`crater-prerender: ${docs.pages.length} docs pages, ${articles.length} comparison, guide and tool pages, ${markdown.length} Markdown files, llms.txt, llms-full.txt, sitemap.xml`);
      } finally {
        await inner?.close();
        inner = undefined;
        cached = undefined;
      }
    },
  };
}

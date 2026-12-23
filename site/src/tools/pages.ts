// The Free tools hub and one page per operation, as HTML for the build.
import { escapeHtml } from '../lib/common';
import { breadcrumbs, graph, type ArticlePage } from '../guides';
import data from '../data/crater.json';
import { faqOf, GROUPS, toolById, tools, type Tool } from './catalog';
import { icon } from './icons';

const { project } = data;
const app = (name: string, description: string, path: string) => ({
  '@type': 'WebApplication',
  name,
  description,
  url: `${project.site}${path}`,
  applicationCategory: 'DesignApplication',
  operatingSystem: 'Any',
  browserRequirements: 'Requires WebAssembly and WebGL 2',
  offers: { '@type': 'Offer', price: '0', priceCurrency: 'USD' },
  publisher: { '@type': 'Organization', name: 'Uverse', url: 'https://uverse.dev' },
});

const card = (t: Tool) => `<li><a class="tool-card" href="./tools/${t.slug}/">${icon(t.icon, 24)}<strong>${t.name}</strong><span>${escapeHtml(t.tip)}</span></a></li>`;

/** Tools worth a click after this one: the rest of its group, then the usual next steps. */
const related = (tool: Tool) => {
  const next = ['watertight', 'repair', 'simplify', 'boolean', 'convert', 'check'].map((id) => toolById.get(id)!);
  return [...new Set([...tools.filter((t) => t.group === tool.group), ...next])].filter((t) => t !== tool).slice(0, 4);
};

function toolPage(tool: Tool): ArticlePage & { tool: string } {
  const path = `/tools/${tool.slug}/`;
  const faq = faqOf(tool);
  const guide = tool.guide ? `<a href="./guides/${tool.guide}/">the guide</a>` : '';
  return {
    tool: tool.id,
    path,
    title: tool.search,
    description: tool.description,
    card: `og/tool-${tool.slug}.jpg`,
    cardAlt: `${tool.title}, a free Crater tool in the browser`,
    jsonLd: graph(app(tool.title, tool.description, path), breadcrumbs(['Crater', '/'], ['Free tools', '/tools/'], [tool.title, path]), {
      '@type': 'FAQPage',
      mainEntity: faq.map(([name, text]) => ({ '@type': 'Question', name, acceptedAnswer: { '@type': 'Answer', text } })),
    }),
    html: `<header class="wrap tool-intro">
        <p class="vs-kicker"><a href="./tools/">Free tools</a></p>
        <h1>${escapeHtml(tool.title)}</h1>
        <p>${escapeHtml(tool.tip)} Your file stays on your device.</p>
      </header>
      <section class="wrap" aria-label="${escapeHtml(tool.title)}">
        <div class="tool viewer" data-tool-app="${tool.id}">
          <div class="tool-stage"><canvas aria-label="3D view of the model"></canvas></div>
          <div class="tool-panel"></div>
        </div>
        <noscript><p>This tool needs JavaScript: the work happens in your browser.</p></noscript>
      </section>
      <section class="wrap vs-section tool-about">
        <h2>Questions</h2>
        <div class="faq">${faq.map(([q, a]) => `<details class="faq-item"><summary>${escapeHtml(q)}</summary><p>${escapeHtml(a)}</p></details>`).join('\n')}</div>
        <p class="tool-more">${tool.id === 'watertight' ? 'Crater, our Rust library, finds the problems and closes flat holes with a guarantee; the curved ones are closed right on the page.' : tool.id === 'units' ? 'The numbers are changed right on the page. For everything that works on the surface itself there is Crater, our Rust library.' : 'The same operation is a function in Crater, our Rust library.'} See <a href="./docs/${tool.docs}/">the docs</a>${guide ? ` and ${guide}` : ''}, or <a href="${project.repository}" target="_blank" rel="noopener">the source on GitHub</a>.</p>
      </section>
      <section class="wrap vs-section" aria-labelledby="more-tools">
        <h2 id="more-tools">More free tools</h2>
        <ul class="tool-cards">${related(tool).map(card).join('\n')}</ul>
        <p class="tool-more"><a href="./tools/">All tools</a> or <a href="./editor/">open the editor</a>, which has them in one place.</p>
      </section>`,
  };
}

function hub(): ArticlePage {
  const title = 'Free 3D mesh tools in your browser';
  const description = 'Make watertight, repair, simplify, cut, hollow, smooth, split, convert and measure STL, 3MF, OBJ and GLB files, or edit them in a 3D editor. Free, no upload.';
  return {
    path: '/tools/',
    title: `${title}: STL, 3MF, OBJ and GLB`,
    description,
    card: 'og/tools.jpg',
    cardAlt: 'Crater free tools',
    jsonLd: graph(
      { '@type': 'CollectionPage', name: title, description, url: `${project.site}/tools/`, hasPart: [{ '@type': 'WebApplication', name: 'Crater editor', url: `${project.site}/editor/` }, ...tools.map((t) => ({ '@type': 'WebApplication', name: t.title, url: `${project.site}/tools/${t.slug}/` }))] },
      breadcrumbs(['Crater', '/'], ['Free tools', '/tools/']),
    ),
    html: `<header class="wrap vs-intro tools-intro">
      <h1>Free tools</h1>
      <p class="vs-lead">Open a 3D model, change it, save it again. Everything runs in your browser and your files stay on your device.</p>
    </header>
    <section class="wrap" aria-label="Editor">
      <a class="editor-card" href="./editor/">
        <img src="./tools/editor.webp" width="1600" height="900" alt="The Crater editor with a model, its tools and its settings" loading="eager" />
        <span class="editor-card-text"><strong>Editor</strong><span>All tools in one 3D workspace. Move, rotate and scale objects, edit vertices, edges and faces, and keep your projects in the browser.</span><span class="button button--dark">Open the editor</span></span>
      </a>
    </section>
    ${GROUPS.map((g) => `<section class="wrap vs-section tools-group"><h2>${g}</h2><ul class="tool-cards">${tools.filter((t) => t.group === g).map(card).join('\n')}</ul></section>`).join('\n')}`,
  };
}

export const toolPages = () => [hub(), ...tools.map(toolPage)];
export const editorJsonLd = () => graph(app('Crater editor', 'A free 3D mesh editor in the browser.', '/editor/'), breadcrumbs(['Crater', '/'], ['Free tools', '/tools/'], ['Editor', '/editor/']));

// The guides (/guides/ and /guides/<id>/): docs/guides/*.md of the repository,
// rendered at build time. Their Rust samples are doctests of the crate
// (crates/crater/src/lib.rs), so nothing here can show code that does not
// compile. Links between guides are plain `other-guide.md`, which also works
// on GitHub.
import { Marked } from 'marked';
import { escapeHtml } from './lib/common';
import { highlightJs, highlightRust } from './docs/highlight';
import data from './data/crater.json';

const sources = import.meta.glob('../../docs/guides/*.md', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;
const project = (data as unknown as { project: { published: boolean; site: string; repository: string; install: string } }).project;

// Until the launch (`project.published`), the guides read without the package and
// the repository. A phrase that is no longer in its guide fails the build.
const BEFORE_LAUNCH: Record<string, [from: string, to: string][]> = {
  'mesh-boolean-rust': [
    ['## Install\n\n```sh\ncargo add crater-mesh\n```\n\nThe package is `crater-mesh`; in code the library is `crater`.', '## Install\n\nThe Rust package is coming soon. In code the library is `crater`.'],
  ],
  'choose-mesh-boolean-library': [
    [`[Crater](${project.repository})`, `[Crater](${project.site}/)`],
    [` [One script](${project.repository}/blob/dev/benchmarks/run.mjs) times Crater on your machine.`, ''],
    [`[send us the case](${project.repository}/issues/new?template=benchmark.yml)`, '[send us the case](mailto:hello@uverse.dev?subject=Crater)'],
  ],
  'gpu-mesh-processing-rust': [
    [` Run the [\`gpu_boolean\` example](${project.repository}/blob/dev/crates/crater/examples/gpu_boolean.rs) to see your own machine.`, ''],
  ],
  'slice-stl-layers-rust': [
    [` The repository also has a complete program, [\`slice_layers\`](${project.repository}/blob/dev/crates/crater/examples/slice_layers.rs).`, ''],
  ],
};

function forNow(id: string, markdown: string): string {
  if (project.published) return markdown;
  return (BEFORE_LAUNCH[id] ?? []).reduce((text, [from, to]) => {
    if (!text.includes(from)) throw new Error(`docs/guides/${id}.md no longer contains "${from}" (src/guides.ts BEFORE_LAUNCH)`);
    return text.replace(from, () => to);
  }, markdown);
}

export interface Guide {
  id: string;
  title: string;
  /** The title for search results and tabs. */
  search: string;
  description: string;
  order: number;
  markdown: string;
  /** `files`: for people with a model and no code; `js`: for three.js; otherwise for Rust. */
  audience: 'rust' | 'js' | 'files';
}

function parse(path: string, source: string): Guide | undefined {
  const id = path.split('/').pop()!.replace(/\.md$/, '');
  const front = /^---\n([\s\S]*?)\n---\n/.exec(source);
  if (!front) return undefined; // the folder's README
  const field = (name: string) => {
    const value = new RegExp(`^${name}: *(.*)$`, 'm').exec(front[1])?.[1].replace(/^"(.*)"$/, '$1');
    if (!value) throw new Error(`docs/guides/${id}.md has no "${name}"`);
    return value;
  };
  return { id, title: field('title'), search: field('search'), description: field('description'), order: Number(field('order')), audience: (/^for: *(files|js)$/m.exec(front[1])?.[1] ?? 'rust') as Guide['audience'], markdown: forNow(id, source.slice(front[0].length).trim()) };
}

export const guides: Guide[] = Object.entries(sources)
  .map(([path, source]) => parse(path, source))
  .filter((g): g is Guide => g !== undefined)
  .sort((a, b) => a.order - b.order);

const slug = (text: string) => text.toLowerCase().replace(/<[^>]+>|`/g, '').replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');

/** A link's address in the page (its base is the site root). */
function address(href: string): string {
  const guide = /^([\w-]+)\.md(#.*)?$/.exec(href);
  if (guide) {
    if (!guides.some((g) => g.id === guide[1])) throw new Error(`A guide links to ${href}, which does not exist`);
    return `./guides/${guide[1]}/${guide[2] ?? ''}`;
  }
  return href.startsWith(`${project.site}/`) ? `./${href.slice(project.site.length + 1)}` : href;
}

const marked = new Marked({
  renderer: {
    heading({ tokens, depth, text }) {
      return `<h${depth} id="${slug(text)}">${this.parser.parseInline(tokens)}</h${depth}>`;
    },
    link({ href, tokens }) {
      const to = address(href);
      return `<a href="${escapeHtml(to)}"${/^https?:/.test(to) ? ' target="_blank" rel="noopener"' : ''}>${this.parser.parseInline(tokens)}</a>`;
    },
    code({ text, lang }) {
      const paint = lang?.startsWith('rust') ? highlightRust : lang === 'js' ? highlightJs : escapeHtml;
      return `<div class="code-wrap"><pre class="code" tabindex="0"><code>${paint(text)}</code></pre>
        <button class="code-copy" type="button" data-copy="${escapeHtml(text)}"><span data-copy-label>Copy</span></button></div>`;
    },
    table(token) {
      const cells = (row: typeof token.header, tag: 'th' | 'td') => row.map((c) => `<${tag}${tag === 'th' ? ' scope="col"' : ''}>${this.parser.parseInline(c.tokens)}</${tag}>`).join('');
      return `<div class="table-scroll"><table><thead><tr>${cells(token.header, 'th')}</tr></thead><tbody>${token.rows.map((r) => `<tr>${cells(r, 'td')}</tr>`).join('')}</tbody></table></div>`;
    },
  },
});

export interface ArticlePage {
  /** The page's path, from `/` to `/`. */
  path: string;
  title: string;
  description: string;
  /** Its sharing card, a file in public/. */
  card: string;
  cardAlt: string;
  html: string;
  jsonLd: object;
  /** Not for search engines: a page only a link from elsewhere leads to. */
  noindex?: boolean;
}

export const breadcrumbs = (...trail: [name: string, path: string][]) => ({
  '@type': 'BreadcrumbList',
  itemListElement: trail.map(([name, path], i) => ({ '@type': 'ListItem', position: i + 1, name, item: `${project.site}${path}` })),
});

export const techArticle = (headline: string, description: string, path: string, card: string) => ({
  '@type': 'TechArticle',
  headline,
  description,
  url: `${project.site}${path}`,
  image: `${project.site}/${card}`,
  author: { '@type': 'Organization', name: 'Uverse', url: 'https://uverse.dev' },
  publisher: { '@type': 'Organization', name: 'Uverse', url: 'https://uverse.dev' },
});

export const graph = (...items: object[]) => ({ '@context': 'https://schema.org', '@graph': items });

function guidePage(guide: Guide): ArticlePage {
  const path = `/guides/${guide.id}/`;
  const card = `og/guide-${guide.id}.jpg`;
  const group = guides.filter((g) => g.audience === guide.audience);
  const next = group.length > 1 ? group[(group.indexOf(guide) + 1) % group.length] : guides.find((g) => g.id === 'choose-mesh-boolean-library')!;
  return {
    path,
    title: guide.search,
    description: guide.description,
    card,
    cardAlt: `${guide.title}, a Crater guide`,
    jsonLd: graph(techArticle(guide.title, guide.description, path, card), breadcrumbs(['Crater', '/'], ['Guides', '/guides/'], [guide.title, path])),
    html: `<article class="wrap guide">
      <p class="vs-kicker"><a href="./guides/">Guides</a></p>
      <h1>${escapeHtml(guide.title)}</h1>
      <div class="guide-body">${marked.parse(guide.markdown)}</div>
      <nav class="guide-next" aria-label="More">
        <a href="./guides/${next.id}/"><span>Next guide</span>${escapeHtml(next.title)}</a>
        <a href="./tools/"><span>In your browser</span>Free tools for your own mesh</a>
        ${project.published ? `<a href="${project.repository}/blob/dev/docs/guides/${guide.id}.md" target="_blank" rel="noopener"><span>Found a mistake?</span>Edit this guide on GitHub</a>` : ''}
      </nav>
    </article>`,
  };
}

function hubPage(): ArticlePage {
  const title = 'Mesh guides';
  const description = 'Fix non-manifold edges, shrink, split and merge STL files in your browser. And mesh Booleans, repair, LODs and slicing in Rust and three.js, with complete code.';
  const list = (audience: Guide['audience']) => guides.filter((g) => g.audience === audience).map((g) => `<li><a href="./guides/${g.id}/"><strong>${escapeHtml(g.title)}</strong></a><span>${escapeHtml(g.description)}</span></li>`).join('\n');
  return {
    path: '/guides/',
    title: `${title}: fix STL files, and mesh processing in Rust and three.js`,
    description,
    card: 'og/guides.jpg',
    cardAlt: 'Crater guides',
    jsonLd: graph(
      { '@type': 'CollectionPage', name: title, description, url: `${project.site}/guides/`, hasPart: guides.map((g) => ({ '@type': 'TechArticle', headline: g.title, url: `${project.site}/guides/${g.id}/` })) },
      breadcrumbs(['Crater', '/'], ['Guides', '/guides/']),
    ),
    html: `<header class="wrap vs-intro">
      <h1>Guides</h1>
      <p class="vs-lead">Common mesh tasks, for your files and for your code.</p>
    </header>
    <section class="wrap vs-section"><h2>In Rust</h2><p>Each with a complete program. Every sample is compiled and run with Crater’s tests.</p><ul class="vs-list guide-list">
      ${list('rust')}
    </ul></section>
    <section class="wrap vs-section"><h2>In three.js</h2><p>With the npm package, in the browser and in Node.</p><ul class="vs-list guide-list">
      ${list('js')}
    </ul></section>
    <section class="wrap vs-section"><h2>For your files</h2><p>No code: free tools in your browser.</p><ul class="vs-list guide-list">
      ${list('files')}
    </ul></section>`,
  };
}

export const guidePages = (): ArticlePage[] => [hubPage(), ...guides.map(guidePage)];

/** A guide as plain Markdown with absolute links, for /guides/<id>.md and llms-full.txt. */
export function guideMarkdown(guide: Guide): string {
  const body = guide.markdown.replace(/\]\(([\w-]+)\.md(#[\w-]*)?\)/g, (_, id, hash = '') => `](${project.site}/guides/${id}/${hash})`);
  return `# ${guide.title}\n\n${body}\n`;
}

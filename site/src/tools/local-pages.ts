// The pages of locales.ts as HTML for the build: per language a list of its
// tools, one page per tool and one about the editor. A tool's page runs the
// same script as the English one.
import { escapeHtml } from '../lib/common';
import { breadcrumbs, graph, type ArticlePage } from '../guides';
import data from '../data/crater.json';
import { toolById } from './catalog';
import { icon, type IconName } from './icons';
import { languageGroups, languagesOf, LOCAL_TOOLS, locales, type Locale } from './locales';

const { project } = data;

export interface LocalPage extends ArticlePage {
  tool?: string;
  locale: Locale;
}

const app = (l: Locale, name: string, description: string, path: string) => ({
  '@type': 'WebApplication',
  name,
  description,
  url: `${project.site}${path}`,
  inLanguage: l.code,
  applicationCategory: 'DesignApplication',
  operatingSystem: 'Any',
  browserRequirements: 'Requires WebAssembly and WebGL 2',
  offers: { '@type': 'Offer', price: '0', priceCurrency: 'USD' },
  publisher: { '@type': 'Organization', name: 'Uverse', url: 'https://uverse.dev' },
});
const faqPage = (faq: [string, string][]) => ({ '@type': 'FAQPage', mainEntity: faq.map(([name, text]) => ({ '@type': 'Question', name, acceptedAnswer: { '@type': 'Answer', text } })) });

const questions = (l: Locale, faq: [string, string][]) => `<h2>${escapeHtml(l.ui.questions)}</h2>
        <div class="faq">${faq.map(([q, a]) => `<details class="faq-item"><summary>${escapeHtml(q)}</summary><p>${escapeHtml(a)}</p></details>`).join('\n')}</div>`;
const how = ({ title, steps }: { title: string; steps: string[] }, list: 'ol' | 'ul') => `<h2>${escapeHtml(title)}</h2>
        <${list} class="tool-steps">${steps.map((s) => `<li>${escapeHtml(s)}</li>`).join('')}</${list}>`;

const card = (path: string, name: IconName, title: string, tip: string) => `<li><a class="tool-card" href=".${path}">${icon(name, 24)}<strong>${escapeHtml(title)}</strong><span>${escapeHtml(tip)}</span></a></li>`;
const toolCards = (l: Locale, except?: string) => LOCAL_TOOLS.filter((id) => id !== except).map((id) => card(`/${l.code}/${l.tools[id].slug}/`, toolById.get(id)!.icon, l.tools[id].name, l.tools[id].tip));
const editorCard = (l: Locale) => card(`/${l.code}/${l.editor.slug}/`, 'move', l.editor.name, l.editor.tip);

const languages = (l: Locale, path: string) => `<nav class="wrap languages" aria-label="${escapeHtml(l.ui.languages)}">${languagesOf(path)
  .map((p) => (p.lang === l.code ? `<span aria-current="true">${p.name}</span>` : `<a href=".${p.path}" hreflang="${p.lang}" lang="${p.lang}">${p.name}</a>`))
  .join('')}</nav>`;

function toolPage(l: Locale, id: (typeof LOCAL_TOOLS)[number]): LocalPage {
  const t = l.tools[id];
  const tool = toolById.get(id)!;
  const path = `/${l.code}/${t.slug}/`;
  const faq: [string, string][] = [...t.faq, l.ui.uploaded];
  const title = escapeHtml(t.title);
  return {
    tool: id, locale: l, path,
    title: t.search,
    description: t.description,
    card: `og/tool-${tool.slug}.jpg`,
    cardAlt: t.title,
    jsonLd: graph(app(l, t.title, t.description, path), breadcrumbs(['Crater', '/'], [l.ui.freeTools, `/${l.code}/`], [t.title, path]), faqPage(faq)),
    html: `<header class="wrap tool-intro">
        <p class="vs-kicker"><a href="./${l.code}/">${escapeHtml(l.ui.freeTools)}</a></p>
        <h1>${title}</h1>
        <p>${escapeHtml(t.tip)}${l.code === 'ja' ? '' : ' '}${escapeHtml(l.ui.stays)}</p>
      </header>
      <section class="wrap" aria-label="${title}">
        <div class="tool viewer" data-tool-app="${id}" style="--drop-text: '${l.ui.drop}'">
          <div class="tool-stage"><canvas aria-label="${escapeHtml(l.ui.canvas)}"></canvas></div>
          <div class="tool-panel"></div>
        </div>
        <noscript><p>${escapeHtml(l.ui.noScript)}</p></noscript>
      </section>
      <section class="wrap vs-section tool-about">
        ${how(t.how, 'ol')}
      </section>
      <section class="wrap vs-section tool-about">
        ${questions(l, faq)}
        <p class="tool-more">${escapeHtml(l.ui.library).replace('{docs}', `<a href="./docs/${tool.docs}/">${escapeHtml(l.ui.docs)}</a>`)}</p>
      </section>
      <section class="wrap vs-section" aria-labelledby="more-tools">
        <h2 id="more-tools">${escapeHtml(l.ui.more)}</h2>
        <ul class="tool-cards">${[...toolCards(l, id), editorCard(l)].join('\n')}</ul>
        <p class="tool-more"><a href="./tools/">${escapeHtml(l.ui.allEnglish)}</a></p>
      </section>
      ${languages(l, path)}`,
  };
}

const editorPicture = (l: Locale, title: string, text: string) => `<a class="editor-card" href="./editor/">
        <img src="./tools/editor.webp" width="1600" height="900" alt="${escapeHtml(l.editor.picture)}" loading="eager" />
        <span class="editor-card-text"><strong>${escapeHtml(title)}</strong><span>${escapeHtml(text)}</span><span class="button button--dark">${escapeHtml(l.ui.openEditor)}</span></span>
      </a>`;

function editorPage(l: Locale): LocalPage {
  const e = l.editor;
  const path = `/${l.code}/${e.slug}/`;
  const faq: [string, string][] = [...e.faq, l.ui.uploaded];
  return {
    locale: l, path,
    title: e.search,
    description: e.description,
    card: 'og/editor.jpg',
    cardAlt: e.picture,
    jsonLd: graph({ ...app(l, e.title, e.description, path), inLanguage: 'en' }, breadcrumbs(['Crater', '/'], [l.ui.freeTools, `/${l.code}/`], [e.title, path]), faqPage(faq)),
    html: `<header class="wrap vs-intro tools-intro">
      <p class="vs-kicker"><a href="./${l.code}/">${escapeHtml(l.ui.freeTools)}</a></p>
      <h1>${escapeHtml(e.title)}</h1>
      <p class="vs-lead">${escapeHtml(l.ui.stays)}</p>
    </header>
    <section class="wrap" aria-label="${escapeHtml(e.name)}">
      ${editorPicture(l, e.name, e.lead)}
    </section>
    <section class="wrap vs-section tool-about">
        ${how(e.how, 'ul')}
    </section>
    <section class="wrap vs-section tool-about">
        ${questions(l, faq)}
    </section>
    <section class="wrap vs-section" aria-labelledby="more-tools">
      <h2 id="more-tools">${escapeHtml(l.ui.more)}</h2>
      <ul class="tool-cards">${toolCards(l).join('\n')}</ul>
      <p class="tool-more"><a href="./tools/">${escapeHtml(l.ui.allEnglish)}</a></p>
    </section>
    ${languages(l, path)}`,
  };
}

function hub(l: Locale): LocalPage {
  const path = `/${l.code}/`;
  return {
    locale: l, path,
    title: l.hub.search,
    description: l.hub.description,
    card: 'og/tools.jpg',
    cardAlt: l.hub.title,
    jsonLd: graph(
      { '@type': 'CollectionPage', name: l.hub.title, description: l.hub.description, url: `${project.site}${path}`, inLanguage: l.code, hasPart: [l.editor, ...LOCAL_TOOLS.map((id) => l.tools[id])].map((p) => ({ '@type': 'WebApplication', name: p.title, url: `${project.site}${path}${p.slug}/` })) },
      breadcrumbs(['Crater', '/'], [l.ui.freeTools, path]),
    ),
    html: `<header class="wrap vs-intro tools-intro">
      <h1>${escapeHtml(l.hub.title)}</h1>
      <p class="vs-lead">${escapeHtml(l.hub.lead)}</p>
    </header>
    <section class="wrap vs-section tools-group" aria-label="${escapeHtml(l.ui.tools)}">
      <ul class="tool-cards">${[...toolCards(l), editorCard(l)].join('\n')}</ul>
      <p class="tool-more"><a href="./tools/">${escapeHtml(l.ui.allEnglish)}</a></p>
    </section>
    ${languages(l, path)}`,
  };
}

export const localPages = (): LocalPage[] => locales.flatMap((l) => [hub(l), editorPage(l), ...LOCAL_TOOLS.map((id) => toolPage(l, id))]);

/** The page's other languages, for its <head>; nothing for a page that has none. */
export const alternates = (path: string): string => {
  const all = languagesOf(path);
  return [...all.map((p) => [p.lang, p.path]), ...all.slice(0, 1).map((p) => ['x-default', p.path])].map(([lang, to]) => `<link rel="alternate" hreflang="${lang}" href="${project.site}${to}" />`).join('\n  ');
};

export const localPaths = languageGroups.flatMap((g) => g.filter((p) => p.lang !== 'en').map((p) => p.path)).sort();

/** Header and footer of a page in another language. Every text must be found: a
    menu that changes its words has to change here too. */
export function localFrame(html: string, { code, og, ui }: Locale): string {
  const [start, end] = [html.indexOf('<main'), html.indexOf('</main>')];
  let around = [html.slice(0, start), html.slice(end)];
  const swap = (from: string | RegExp, to: string) => {
    const before = around.join('');
    around = around.map((part) => (typeof from === 'string' ? part.split(from).join(to) : part.replace(from, to)));
    if (around.join('') === before && String(from) !== to) throw new Error(`local-pages: "${from}" is not in the page's frame any more`);
  };
  swap(/<html lang="en"/, `<html lang="${code}"`);
  swap('content="en_US"', `content="${og}"`);
  swap('>Skip to content<', `>${ui.skip}<`);
  swap('aria-label="Dark mode"', `aria-label="${ui.darkMode}"`);
  swap(/(<a [^>]*)href="(?!https:)[^"]*\/tools\/"/g, `$1href="./${code}/"`);
  const words: [string, string][] = [['Home', ui.home], ['Docs', ui.docs], ['Guides', ui.guides], ['Tools', ui.tools], ['Benchmarks', ui.benchmarks], ['Compare', ui.compare], ['Licenses', ui.licenses], ['Privacy', ui.privacy], ...((project as { sponsoring?: boolean }).sponsoring ? [['Support', ui.support] as [string, string]] : [])];
  for (const [from, to] of words) if (from !== to) swap(`>${from}</a>`, `>${to}</a>`);
  const [before, after] = ui.contact.split('{uverse}');
  swap(/(<span class="footer-contact">)Crater is a (<a [^>]*>[^<]*<\/a>) library\. Contact:/, `$1${before}$2${after}`);
  // The test machine belongs to the measurements, which these pages do not show.
  swap(/\s*<span data-hardware[^>]*>[^<]*<\/span>/, '');
  // Longer words: on a phone the two English sections stay in the footer.
  swap(/(<nav class="site-nav"[^>]*>\s*)<a (href="[^"]*\/docs\/"[^>]*>[^<]*<\/a>\s*)<a (href="[^"]*\/guides\/")/, '$1<a class="nav-wide" $2<a class="nav-wide" $3');
  return around[0] + html.slice(start, end) + around[1];
}

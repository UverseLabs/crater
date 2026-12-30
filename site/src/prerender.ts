// What the build writes into the served HTML and beside it, so the site
// reads without JavaScript (assistants, link previews, crawlers): the same
// strings the page scripts render, from the same functions and the same
// crater.json. Loaded by scripts/lib/prerender.mjs through Vite's SSR
// loader; nothing here touches the DOM.
import { compareNotesHtml, compareTableHtml, smallTableHtml } from './lib/tables';
import { lightKm } from './lib/light';
import { logoHtml } from './lib/common';
import { socialHtml } from './lib/social';
import { themeBoot, themeButton } from './lib/theme';
import { compareRows, COMPETITORS, greedyText, rateSuffix, HARDWARE, ms, smallRows, times, type Cell } from './data/bench';
import data from './data/crater.json';
import { resultsPerSecond } from './data/rates.mjs';
import { fittedSimplification, pages } from './docs/content';
import { vsPages as comparisonPages } from './vs';
import { privacyPage } from './privacy';
import { homeSponsorsHtml } from './sponsors';
import { supportPages } from './support';
import { breadcrumbs, graph, guideMarkdown, guidePages as allGuidePages, guides, techArticle, type ArticlePage } from './guides';
import { faq, faqHtml } from './faq';
import { toolPages as allToolPages } from './tools/pages';
import { tools } from './tools/catalog';
import { alternates, localFrame, localPages as allLocalPages, localPaths } from './tools/local-pages';

export { editorJsonLd } from './tools/pages';
export { alternates, localFrame };
import { articleHtml, navHtml, pageDescription, pageMarkdown, pageTitle, plain } from './docs/render';

/** The repository, in the header of every page: GitHub's own mark, left of the theme button. */
const githubLink = data.project.published
  ? `<a class="github-link" href="${data.project.repository}" target="_blank" rel="noopener" aria-label="Crater on GitHub" title="Crater on GitHub"><svg aria-hidden="true" width="20" height="20" viewBox="0 0 16 16" fill="currentColor"><path d="M8 0c4.42 0 8 3.58 8 8a8.013 8.013 0 0 1-5.45 7.59c-.4.08-.55-.17-.55-.38 0-.27.01-1.13.01-2.2 0-.75-.25-1.23-.54-1.48 1.78-.2 3.65-.88 3.65-3.95 0-.88-.31-1.59-.82-2.15.08-.2.36-1.02-.08-2.12 0 0-.67-.22-2.2.82-.64-.18-1.32-.27-2-.27-.68 0-1.36.09-2 .27-1.53-1.03-2.2-.82-2.2-.82-.44 1.1-.16 1.92-.08 2.12-.51.56-.82 1.28-.82 2.15 0 3.06 1.86 3.75 3.64 3.95-.23.2-.44.55-.51 1.07-.46.21-1.61.55-2.33-.66-.15-.24-.6-.83-1.23-.82-.67.01-.27.38.01.53.34.19.73.9.82 1.13.16.45.68 1.31 2.69.94 0 .67.01 1.3.01 1.49 0 .21-.15.45-.55.38A7.995 7.995 0 0 1 0 8c0-4.42 3.58-8 8-8Z"/></svg></a>\n`
  : '';

/** Shared blocks for every page. */
export const shared = () => ({ logo: logoHtml(), hardware: HARDWARE, themeBoot, themeButton: githubLink + themeButton, social: socialHtml });

/** The home page's script-filled blocks. */
export const home = () => ({ compare: compareTableHtml(), notes: compareNotesHtml(), small: smallTableHtml(), faq: faqHtml(), sponsors: homeSponsorsHtml() });

export interface PrerenderedPage {
  id: string;
  title: string;
  /** The tab title the running page sets. */
  documentTitle: string;
  description: string;
  html: string;
  card: string;
  jsonLd: object;
}

const START_DESCRIPTIONS: Record<string, string> = {
  overview: 'Install Crater, build a mesh, run the first operation, and learn the three modes: CPU, GPU → CPU and GPU. For Rust 1.93 or newer.',
  modes: 'When the GPU beats the CPU for mesh processing, measured per operation and mesh size, and which mode to pick by where you need the result.',
  exactness: 'Which Crater results are exact, which are within a tolerance, and what closed inputs guarantee about the output, for the CPU and GPU modes.',
  credits: 'The CC0 models in Crater’s previews, their authors and sources, and the papers and projects its operations build on.',
};

/** A docs page's description for search: its lede, and what the page holds when the lede is short. */
function searchDescription(p: (typeof pages)[number]): string {
  const own = START_DESCRIPTIONS[p.id];
  if (own) return own;
  const lede = pageDescription(p);
  if (p.group !== 'Operations' || lede.length > 110) return lede;
  return `${lede} Rust code${p.modes ? ' for CPU and GPU' : ''}, guarantees and measured times.`;
}

/** Every docs page, and the contents with real URLs (`href` builds one from a page id). */
export function docs() {
  return {
    pages: pages.map((p): PrerenderedPage => {
      const html = articleHtml(p.id === 'simplify' ? fittedSimplification : p);
      if (p.group === 'Operations' && (html.match(/<table class="lane-table\b/g)?.length !== 1 || !html.includes('<h2>Measured</h2>'))) {
        throw new Error(`Expected one Measured table on the ${p.id} feature page`);
      }
      const path = `/docs/${p.id}/`;
      const card = `og/docs-${p.id}.jpg`;
      const description = searchDescription(p);
      const jsonLd = graph(techArticle(pageTitle(p).replace(' | Crater', ''), description, path, card), breadcrumbs(['Crater', '/'], ['Docs', '/docs/'], [p.title, path]));
      return { id: p.id, title: p.title, documentTitle: pageTitle(p), description, html, card, jsonLd };
    }),
    nav: (current: string, href: (id: string) => string) => navHtml(current, { href: (p) => href(p.id) }),
  };
}

// ------------------------------------------------------------------ llms.txt

interface Project {
  published: boolean;
  site: string;
  contact: string;
  repository: string;
  install: string;
  installJs: string;
  installPython: string;
  installCsharp: string;
  pypi: string;
  nuget: string;
  crates: string;
  npm: string;
  sponsoring: boolean;
  organization: { name: string; url: string; description: string };
}
interface Scoreboard {
  measured: number;
  ahead: number;
  onlyCrater: number;
  awaiting: number;
  operations: number;
  minLead: number;
  maxLead: number;
  medianLead: number;
  sameAnswer: number;
  competitorList: string;
  field: string;
  boolean: { name: string; lead: number; rival: string };
}
interface Modes {
  Giant: { cpu: number; emit: number; resident: number; fps: { cpu: number | null; emit: number | null; resident: number | null } };
  derived: { giantRival: { name: string; ms: number } };
}

const project = (data as unknown as { project: Project }).project;
const board = (data as unknown as { scoreboard: Scoreboard }).scoreboard;
const groups = (data as unknown as { inventory: { groups: unknown[] } }).inventory.groups.length;
const boolean = (data as unknown as { features: { id: string; name: string; sizes: Record<string, string>; modes: Modes | null }[] }).features.find((f) => f.id === 'boolean' && f.modes)!;
const text = (html: string) => html.replace(/<[^>]+>/g, '');
const withRate = (value: number, fps = resultsPerSecond(value)) => `${text(ms(value))} ms${rateSuffix(fps)}`;

/** The opening every llms file shares: what Crater is, for whom, and the generated figures. */
function summary(): string[] {
  const g = boolean.modes!.Giant;
  const rival = boolean.modes!.derived.giantRival;
  const platforms = 'Windows, macOS, Linux, iOS and Android through Vulkan, Metal and Direct3D 12, and the browser through WebGPU and WebAssembly';
  return [
    '# Crater',
    '',
    `> Geometry at the speed of light. Crater is a mesh geometry engine: exact-predicate Booleans and ${groups} groups of mesh operations in Rust, on the CPU, on the GPU and in the browser. It is ahead of the fastest measured competitor on ${board.ahead} of the ${board.measured} operations benchmarked against one, drawn from ${board.field}.`,
    '',
    `Crater is built as the geometry engine for ${project.organization.name}, ${project.organization.description} (${project.organization.url}): for high-performance games and game engines first, then CAD, 3D printing and simulation. Every operation offers up to three modes, chosen per call: CPU (computed on the CPU, result in host memory), GPU → CPU (GPU-assisted, result delivered to host memory) and GPU (the result stays on the GPU).`,
    '',
    '## Key figures',
    '',
    `Medians of repeated calls, with the same meshes on the same machine for every library. ${HARDWARE}`,
    '',
    `- On the largest inputs, Crater’s best CPU or GPU → CPU time beats the fastest measured competitor on ${board.ahead} of ${board.measured} operations. The comparison covers ${board.field}. Pending comparisons total ${board.awaiting}, and ${board.onlyCrater} operations have no direct comparison. Other libraries are faster at remeshing, distances between meshes, intersection graphs, surface reconstruction and enclosed volumes; those pages show the times.${greedyText() ? ` Simplification is counted by surface fitting; Crater’s greedy method loses: ${greedyText()}.` : ''}`,
    `- Among those wins the median lead is ${times(board.medianLead)}, ranging from ${times(board.minLead)} to ${times(board.maxLead)}. ${board.boolean.name} leads ${board.boolean.rival} by ${times(board.boolean.lead)}.`,
    `- Giant Boolean (a Difference on ${boolean.sizes.Giant}, fixed cutter): CPU ${withRate(g.cpu, g.fps.cpu)}, GPU → CPU ${withRate(g.emit, g.fps.emit)}, GPU ${withRate(g.resident, g.fps.resident)}. ${rival.name} takes ${withRate(rival.ms)} for the same Difference. In the ${withRate(g.resident, g.fps.resident)} of the GPU Boolean, light travels ${lightKm(g.resident)} km.`,
    `- Same answer, any mode: for ${board.sameAnswer} of the ${board.operations} operations, every available mode returns the same answer, bit for bit. See each operation’s docs for other output guarantees.`,
    `- Platforms: Crater runs on ${platforms}. Available modes depend on the operation and device. No CUDA required.`,
    '',
  ];
}

const url = (path: string) => `${project.site}${path}`;

/** Install, one complete program, and when Crater fits: what an assistant needs to answer with. */
function starter(): string[] {
  return [
    '## Install and first program',
    '',
    ...(project.published ? ['```sh', project.install, '```'] : ['The Rust package and the source code are coming soon; neither can be installed or downloaded yet.']),
    '',
    `${project.published ? 'The package is `crater-mesh`; in code' : 'In code'} the library is \`crater\` (\`use crater::…\`). Rust 1.93 or newer. CPU only: \`default-features = false\`.`,
    '',
    ...(project.published ? [`For JavaScript and three.js: \`${project.installJs}\`. It takes and returns three.js meshes; see [Mesh Booleans in three.js](${url('/guides/mesh-boolean-threejs.md')}).`, '', `For Python 3.10 and newer: \`${project.installPython}\`. It takes and returns NumPy arrays and has every operation.`, '', `For C# and .NET: \`${project.installCsharp}\`. It has every operation and can write into the GPU buffers of a game engine.`, ''] : []),
    '```rust',
    'use crater::{BooleanOperation, BooleanRequest, Engine, primitives};',
    '',
    'fn main() -> crater::Result<()> {',
    '    let body = primitives::cube(2.0)?;',
    '    let tool = primitives::uv_sphere(1.2, 96, 48)?;',
    '    let request = BooleanRequest { operation: BooleanOperation::Difference, ..Default::default() };',
    '    let result = Engine::default().boolean(&body, &tool, request)?;',
    '    println!("{} triangles", result.mesh.triangle_count());',
    '    Ok(())',
    '}',
    '```',
    '',
    '## When to use Crater',
    '',
    '- Good fit: triangle meshes in Rust; closed (watertight) Boolean results; large meshes or many edits per second; GPU work without CUDA; results that go straight to a wgpu renderer; commercial products (MIT).',
    '- Not a fit: STEP or NURBS solids (use a CAD kernel such as Open CASCADE); C++ projects (no bindings yet); 3MF files in the Rust library (the website\'s tools read and write them). Crater is version 1.x and follows semantic versioning.',
    '',
  ];
}

const questions = (): string[] => ['## Questions', '', ...faq.flatMap((q) => [`### ${q.question}`, '', plain(q.answer.replace(/\]\(\.\//g, `](${project.site}/`)), ''])];

/** What people ask an assistant, and the tool that answers it. */
const PROBLEMS: [problem: string, tool: string, guide?: string][] = [
  ['Slicer reports non-manifold edges, the model has holes or is not watertight', 'make-watertight', 'fix-non-manifold-edges'],
  ['Check whether an STL is watertight; measure its volume, size and weight', 'check-mesh', 'watertight-mesh'],
  ['STL file is too large, or has too many polygons', 'simplify-mesh', 'reduce-stl-file-size'],
  ['Model is larger than the print bed; cut an STL in half', 'split-mesh', 'split-stl-for-printing'],
  ['One STL holds several loose pieces', 'separate-parts'],
  ['Merge two STL files into one solid, or subtract one from the other', 'mesh-boolean', 'merge-stl-files'],
  ['STL opens tiny or huge; inches to millimetres; origin in the wrong place', 'convert-units', 'stl-wrong-size'],
  ['3MF to STL, STL to 3MF; open a Bambu Studio, OrcaSlicer or PrusaSlicer project without the slicer', 'convert-3d-files', 'convert-3mf-to-stl'],
  ['GLB, glTF, FBX, OBJ, DAE, 3DS or Blender (.blend) to STL for 3D printing, without installing Blender', 'convert-3d-files', 'convert-glb-fbx-blend-to-stl'],
  ['STL to OBJ, PLY, GLB or glTF; any of them to USDZ for AR on iPhone', 'convert-3d-files'],
  ['Hollow a model to save resin', 'hollow-stl'],
  ['Rough 3D scan', 'smooth-mesh'],
  ['STL to SVG, for laser cutting', 'slice-to-svg'],
  ['See what changed between two versions of a model', 'compare-meshes'],
];

/** The questions of every tool page, for llms-full.txt. */
const toolQuestions = (): string[] => ['# Free tools', '', ...tools.flatMap((t) => [`## ${t.title}`, '', t.description, '', ...t.faq.flatMap(([q, a]) => [`**${q}** ${a}`, '']), `Page: ${url(`/tools/${t.slug}/`)}`, ''])];

/** /llms.txt: what Crater is, how to start, and where to read more. */
export function llmsTxt(): string {
  const group = (name: 'Start' | 'Operations') => pages.filter((p) => p.group === name).map((p) => `- [${p.title}](${url(`/docs/${p.id}.md`)}): ${pageDescription(p)}`);
  return [
    ...summary(),
    ...starter(),
    '## Which free tool solves which problem',
    '',
    'For people with a model file and no code. Each runs in the browser on any system, free, without an account; the file is not uploaded.',
    '',
    ...PROBLEMS.map(([problem, slug, guide]) => `- ${problem}: ${url(`/tools/${slug}/`)}${guide ? ` (guide: ${url(`/guides/${guide}.md`)})` : ''}`),
    '',
    '## Guides',
    '',
    ...guides.map((g) => `- [${g.title}](${url(`/guides/${g.id}.md`)}): ${g.description}`),
    '',
    '## Docs: getting started',
    '',
    ...group('Start'),
    '',
    '## Docs: operations',
    '',
    ...group('Operations'),
    '',
    '## Comparisons',
    '',
    ...comparisonPages().map((p) => `- [${p.name ? `Crater vs ${p.name}` : 'All comparisons'}](${url(p.id ? `/vs/${p.id}/` : '/vs/')}): ${p.description}`),
    '',
    '## Free tools',
    '',
    `They run in the browser. They open STL, 3MF, OBJ, PLY, GLB, glTF, FBX, BLEND, DAE, 3DS, AMF, OFF and WRL files and save STL, 3MF, OBJ, PLY, GLB, glTF and USDZ. Shape only, no textures. No upload, no account.`,
    '',
    `- [Editor](${url('/editor/')}): a 3D mesh editor with every tool below, object and mesh editing, undo and projects kept in the browser`,
    ...tools.map((t) => `- [${t.title}](${url(`/tools/${t.slug}/`)}): ${t.description}`),
    '',
    ...questions(),
    '## Links',
    '',
    ...(project.published
      ? [
          `- [Source, MIT](${project.repository}) and [runnable examples](${project.repository}/tree/dev/crates/crater/examples)`,
          `- [Package](${project.crates}) and [API reference](https://docs.rs/crater-mesh)`,
          `- [JavaScript package](${project.npm}) and [its documentation](${project.repository}/blob/main/packages/js/README.md)`,
          `- [Python package](${project.pypi}) and [its documentation](${project.repository}/blob/main/packages/python/README.md)`,
          `- [C# package](${project.nuget}) and [its documentation](${project.repository}/blob/main/packages/csharp/README.md)`,
          ...(project.sponsoring ? [`- [Support Crater](${url('/support/')})`] : []),
        ]
      : []),
    '- Questions and chat: [Uverse on Discord](https://discord.gg/Rgt3SFs5nD)',
    `- Contact: ${project.contact}`,
    '',
    '## Optional',
    '',
    `- [Everything in one file](${url('/llms-full.txt')}): the comparison table, all docs pages and all guides as Markdown`,
    `- [Measurements as JSON](${url('/docs/measurements.json')})`,
    `- [Brand](${url('/brand/')}): mark, wordmark, colour, type and wording rules`,
    '',
  ].join('\n');
}

/** /llms-full.txt: the summary, the comparison table and every docs page as Markdown. */
export function llmsFullTxt(): string {
  const cell = (v: number | string | null) => (typeof v === 'number' ? text(ms(v)) + rateSuffix(resultsPerSecond(v)) : v == null || v === 'n/a' ? '—' : String(v));
  const rivals = (competitors: Record<string, Cell>, derived: string[]) => COMPETITORS.map((n) => `${derived.includes(n) && typeof competitors[n] === 'number' ? '≈' : ''}${cell(competitors[n] ?? 'n/a')}`).join(' | ');
  const compare = [
    '## Comparison at the largest fixture (median ms)',
    '',
    `Lead is the fastest measured competitor time divided by Crater’s best CPU or GPU → CPU time. Below 1×, the competitor wins. The GPU column shows device results and is excluded.`,
    '',
    `| Operation | Workload | CPU | GPU → CPU | GPU | ${COMPETITORS.join(' | ')} | Lead |`,
    `| --- | --- | --- | --- | --- | ${COMPETITORS.map(() => '---').join(' | ')} | --- |`,
    ...compareRows.map(
      (r) =>
        `| ${r.feature} | ${r.workload} | ${r.cpu == null ? 'pending' : cell(r.cpu)} | ${cell(r.emit)} | ${cell(r.resident)} | ${rivals(r.competitors, r.derived)} | ${times(r.lead)} vs ${r.versus} |`,
    ),
    '',
    '— : no direct comparison in this suite. not measured: it offers the operation and was not measured on these fixtures. ≈ : the source prints Crater’s median and the competitor’s ratio to it; the figure is their product.',
    '',
    '### Notes',
    '',
    ...compareRows.filter((r) => r.note).map((r) => `- **${r.feature}.** ${plain(r.note!)}`),
    '',
    '## Small meshes on the CPU (median ms)',
    '',
    '| Operation | Size | Crater CPU | Fastest competitor |',
    '| --- | --- | --- | --- |',
    ...smallRows.map((r) => `| ${r.feature} | ${r.size} | ${cell(r.cpu)} | ${r.competitor.derived ? '≈' : ''}${cell(r.competitor.ms)} (${r.competitor.name}) |`),
    '',
  ];
  return [...summary(), ...starter(), ...questions(), ...compare, ...toolQuestions(), '# Guides', '', ...guides.flatMap((g) => [guideMarkdown(g).replace(/^#/gm, '##'), `Page: ${project.site}/guides/${g.id}/`, '']), '# Docs', '', ...pages.flatMap((p) => [pageMarkdown(p), '', `Page: ${project.site}/docs/${p.id}/`, '']), ''].join('\n').replace(/\n{3,}/g, '\n\n');
}

/** The comparison pages: /vs/ and /vs/<competitor>/. */
export const vsPages = (): ArticlePage[] =>
  comparisonPages().map((p) => {
    const path = p.id ? `/vs/${p.id}/` : '/vs/';
    const trail: [string, string][] = [['Crater', '/'], ['Comparisons', '/vs/']];
    if (p.name) trail.push([`Crater vs ${p.name}`, path]);
    return {
      path,
      title: p.title,
      description: p.description,
      card: `og-vs${p.id ? `-${p.id}` : ''}.jpg`,
      cardAlt: `${p.name ? `Crater vs ${p.name}` : 'Crater compared'}, beside a cratered moon carved by Crater’s own mesh Booleans.`,
      html: p.html,
      jsonLd: graph({ '@type': 'WebPage', name: p.title, description: p.description, url: `${project.site}${path}` }, breadcrumbs(...trail)),
    };
  });

/** The guides: /guides/ and /guides/<id>/. */
export const guidePages = () => allGuidePages();

/** /privacy/, and /support/ when there is a way to donate. */
export const privacyPages = () => [privacyPage(), ...supportPages()];

/** The free tools: /tools/ and /tools/<slug>/. */
export const toolPages = () => allToolPages();

/** Some of them in other languages: /es/, /pt/, /de/ and /ja/. */
export const localPages = () => allLocalPages();

/** Plain Markdown beside the pages, by path: /docs/<id>.md and /guides/<id>.md. */
export function markdownFiles(): { path: string; text: string }[] {
  return [
    ...pages.map((p) => ({ path: `/docs/${p.id}.md`, text: `${pageMarkdown(p).replace(/^#+ /, '# ')}\n\nPage: ${project.site}/docs/${p.id}/\n` })),
    ...guides.map((g) => ({ path: `/guides/${g.id}.md`, text: `${guideMarkdown(g)}\nPage: ${project.site}/guides/${g.id}/\n` })),
  ];
}

/** Every page of the site, for sitemap.xml. `changed` gives a page's source files' last
    commit date, or nothing when it is not known: a wrong date is worse than none. */
export function sitemapXml(changed: (files: string[]) => string | undefined = () => undefined): string {
  const bench = 'site/src/data/crater.json';
  const urls: [path: string, files: string[]][] = [
    ['/', ['site/index.html', bench]],
    ['/editor/', ['site/editor/index.html', 'site/src/editor']],
    ['/tools/', ['site/src/tools/pages.ts', 'site/src/tools/catalog.ts']],
    ...tools.map((t): [string, string[]] => [`/tools/${t.slug}/`, ['site/src/tools/catalog.ts']]),
    ...localPaths.map((path): [string, string[]] => [path, ['site/src/tools/locales.ts', 'site/src/tools/local-pages.ts']]),
    ['/guides/', ['docs/guides']],
    ...guides.map((g): [string, string[]] => [`/guides/${g.id}/`, [`docs/guides/${g.id}.md`]]),
    ['/vs/', ['site/src/vs.ts', bench]],
    ...comparisonPages().filter((p) => p.id).map((p): [string, string[]] => [`/vs/${p.id}/`, ['site/src/vs.ts', bench]]),
    ['/docs/', ['site/src/docs/content.ts']],
    // The docs pages share one source file, so its date would be wrong for most of them.
    ...pages.map((p): [string, string[]] => [`/docs/${p.id}/`, []]),
    ['/brand/', ['site/brand/index.html']],
    ['/privacy/', ['site/src/privacy.ts']],
    ...(project.sponsoring ? [['/support/', ['site/src/support.ts', 'site/src/sponsors.ts', 'site/src/data/sponsors.json']] as [string, string[]]] : []),
  ];
  const entry = ([path, files]: [string, string[]]) => {
    const date = files.length ? changed(files) : undefined;
    return `  <url><loc>${project.site}${path}</loc>${date ? `<lastmod>${date}</lastmod>` : ''}</url>`;
  };
  return `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${urls.map(entry).join('\n')}\n</urlset>\n`;
}

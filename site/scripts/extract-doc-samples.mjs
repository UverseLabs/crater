// Compile-checks every Rust sample on the site.
//
//   node scripts/extract-doc-samples.mjs          writes crates/crater-doc-samples/src/samples.rs
//   node scripts/extract-doc-samples.mjs --check  writes it, runs `cargo check -p crater-doc-samples`
//                                                 and names the page and card of every error
//
// Other arguments go to cargo (`npm run check:samples -- --offline`). The
// cargo environment (CARGO_HOME, CARGO_TARGET_DIR, ...) is inherited.
//
// The docs samples come from src/docs/content.ts, loaded through Vite's SSR
// loader like scripts/lib/prerender.mjs, and pass through the same `fill` as
// the rendered page; the home and brand pages' `<pre class="code">` blocks are
// read from their HTML. Each docs page's cards read top to bottom (CPU, then
// GPU → CPU, then GPU), so a card is compiled after the cards above it on its
// page, each later card in a block nested inside the one above (its `use`
// lines may repeat an earlier card's). Every sample is one `async fn` returning
// `Result<(), Box<dyn Error>>`, type-checked and never called: no GPU is
// needed. A dropped future or `Result` is an error (`unused_must_use`).
//
// What a sample uses but does not define is listed in CONTEXT below, page by
// page, with its type: `let name: Type = given();`, where `given` is a stub
// that is never run. Context only declares inputs a reader already has (the
// mesh, a ray, options chosen elsewhere); it never defines a call's result.
// The other stubs are `bind!(...)` and `draw!(...)` for the samples'
// placeholder calls `bind(...)` and `draw(...)`: handing GPU buffers to the
// caller's renderer. The stubs live in the crate's lib.rs.
import { spawnSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const siteRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const repoRoot = resolve(siteRoot, '..');
const crateDir = join(repoRoot, 'crates/crater-doc-samples');
const outFile = join(crateDir, 'src/samples.rs');

// Imports every page may rely on: the Overview introduces `GpuMeshDevice`
// with its `use`, and the operation pages start a session with it.
const SITE_IMPORTS = ['use crater::gpu_asset::GpuMeshDevice;'];

// Inputs per page. `page` entries come before the CPU card (or the call);
// `emit` and `resident` entries come right before that card, for names the
// card uses as given that no card above it defines.
const CONTEXT = {
  overview: { page: ['vertices: Vec<[f32; 3]>', 'triangles: Vec<[u32; 3]>'] },
  booleans: {
    page: ['block: crater::Mesh', 'tool: crater::Mesh'],
    // The caller's render pass. In real code it begins after the preview
    // exists; ManuallyDrop keeps this earlier declaration from outliving it.
    resident: ["mut pass: std::mem::ManuallyDrop<wgpu::RenderPass<'_>>"],
  },
  segmentation: { page: ['mesh: crater::Mesh', 't: usize'] },
  geodesic: { page: ['mesh: crater::Mesh', 'seed_a: u32', 'seed_b: u32'] },
  slice: { page: ['mesh: crater::Mesh', 'point: crater::Vec3', 'normal: crater::Vec3'] },
  cleanup: { page: ['mesh: crater::Mesh'] },
  orientation: { page: ['mesh: crater::Mesh'] },
  distance: {
    page: ['mesh: crater::Mesh', 'request: crater::distance_map::DistanceMapRequest'],
    emit: ['grid: crater::distance_map::DistanceGrid'],
  },
  minkowski: { page: ['a: Vec<[f32; 3]>', 'b: Vec<[f32; 3]>'] },
  levelset: { page: ['field: crater::level_set::PreparedLevelSet'] },
  crease: { page: ['mesh: crater::Mesh'], resident: ['angle: f64'] },
  components: { page: ['mesh: crater::Mesh'] },
  adjacency: { page: ['mesh: crater::Mesh'], emit: ['vertex_count: u32', 'edge_capacity: u32'] },
  sampling: { page: ['mesh: crater::Mesh', 'options: crater::sampling::SurfaceSamplingOptions'] },
  rays: { page: ['mesh: crater::Mesh', 'origin: crater::Vec3', 'direction: crater::Vec3'], emit: ['rays: Vec<(crater::Ray, f32)>'] },
  closest: { page: ['mesh: crater::Mesh', 'points: Vec<crater::Vec3>'] },
  signed: { page: ['mesh: crater::Mesh', 'points: Vec<crater::Vec3>'] },
  refit: {
    page: ['mesh: crater::Mesh', 'moved: Vec<[f32; 3]>', 'ray: crater::Ray'],
    emit: ['batch: Vec<(crater::Ray, f32)>'],
    resident: ['positions_buffer: wgpu::Buffer'],
  },
  knn: { page: ['samples: Vec<crater::Vec3>', 'queries: Vec<crater::Vec3>'] },
  normals: { page: ['samples: Vec<crater::Vec3>'] },
  subdivision: { page: ['mesh: crater::Mesh'] },
  midpoint: { page: ['mesh: crater::Mesh'] },
  meshops: { page: ['part: crater::Mesh', 'offset: crater::Vec3'] },
  smoothing: { page: ['mesh: crater::Mesh'] },
  curvature: { page: ['mesh: crater::Mesh'], resident: ['positions: Vec<[f32; 3]>'] },
  angledefects: { page: ['mesh: crater::Mesh'] },
  measure: { page: ['mesh: crater::Mesh'] },
  facenormals: { page: ['mesh: crater::Mesh'] },
  vertexnormals: { page: ['mesh: crater::Mesh'] },
  simplify: { page: ['mesh: crater::Mesh'] },
  simplifySurface: { page: ['mesh: crater::Mesh'] },
  reconstruction: { page: ['samples: Vec<crater::pointcloud_reconstruction::OrientedPoint>'] },
  remesh: { page: ['mesh: crater::Mesh'] },
  repair: { page: ['mesh: crater::Mesh'] },
  voxels: { page: ['points: Vec<crater::Vec3>'] },
  duplicates: { page: ['points: Vec<crater::Vec3>'] },
  outliers: { page: ['cloud: crater::pointcloud::PointCloud'] },
  hull: { page: ['points: Vec<[f32; 3]>'] },
  icp: { page: ['target: crater::Mesh', 'scan: Vec<crater::Vec3>'] },
  icpplane: { page: ['target: crater::Mesh', 'scan: Vec<crater::Vec3>'] },
  collision: { page: ['part: crater::Mesh', 'fixture: crater::Mesh', 'pose_a: crater::Mat4', 'pose_b: crater::Mat4'] },
  proximity: { page: ['part: crater::Mesh', 'fixture: crater::Mesh', 'pose_a: crater::Mat4', 'pose_b: crater::Mat4', 'clearance: f64'] },
  offset: { page: ['mesh: crater::Mesh'] },
  similarity: { page: ['target: crater::Mesh', 'scan: Vec<crater::Vec3>'] },
  fidelity: { page: ['simplified: crater::Mesh', 'original: crater::Mesh'] },
  split: { page: ['mesh: crater::Mesh', 'point: crater::Vec3', 'normal: crater::Vec3'] },
  obb: { page: ['points: Vec<[f32; 3]>'] },
  radius: { page: ['cloud: crater::pointcloud::PointCloud'] },
  deformation: { page: ['mesh: crater::Mesh'] },
  neighbourhoods: { page: ['mesh: crater::Mesh', 'radius: f64', 'v: u32'] },
  construction: { page: ['path: Vec<[f32; 3]>', 'profile: Vec<[f32; 2]>'] },
  domains: { page: ['arrangement: crater::Mesh', 'face_id: u32'] },
  interchange: { page: ['bytes: Vec<u8>'] },
  triangulation: {},
  // index.html: a teaser that shows calls, not imports; its imports are context.
  home: {
    page: ['use crater::segmentation::{segment_mesh, FaceSegmentationSignals, SegmentationOptions};', 'mesh: crater::Mesh'],
  },
  // brand/index.html: one line of the code style specimen (the adjacency page's call).
  brand: { page: ['mut gpu: crater::gpu_adjacency::GpuPreparedAdjacency'] },
};

const CARDS = [
  ['cpu', 'CPU'],
  ['emit', 'GPU → CPU'],
  ['resident', 'GPU'],
];

async function loadPages() {
  const { createServer } = await import('vite');
  // A bare loader, as in scripts/lib/prerender.mjs: no config file, no HTTP, no watcher.
  const server = await createServer({
    configFile: false,
    root: siteRoot,
    logLevel: 'error',
    appType: 'custom',
    server: { middlewareMode: true, hmr: false, ws: false, watch: null },
    optimizeDeps: { noDiscovery: true, include: [] },
  });
  try {
    const { pages, fittedSimplification } = await server.ssrLoadModule('/src/docs/content.ts');
    const { fill } = await server.ssrLoadModule('/src/docs/render.ts');
    return [...pages, { ...fittedSimplification, id: 'simplifySurface' }].map((page) => ({ id: page.id, cards: cardsOf(page, fill) }));
  } finally {
    await server.close();
  }
}

/** A docs page's cards in reading order: [{ key, label, code }]. */
function cardsOf(page, fill) {
  if (page.cpuCode) return [{ key: 'call', label: 'The call', code: fill(page.cpuCode) }];
  if (!page.modes) return [];
  return CARDS.filter(([k]) => page.modes[k]).map(([key, label]) => ({ key, label, code: fill(page.modes[key].code) }));
}

// Rust blocks written straight into the HTML pages: `<pre class="code"><code>`.
const HTML_PAGES = [
  ['home', 'index.html'],
  ['brand', 'brand/index.html'],
];

const decode = (html) =>
  html
    .replace(/\r\n?/g, '\n')
    .replace(/<[^>]+>/g, '')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&amp;/g, '&');

function htmlPages() {
  return HTML_PAGES.map(([id, file]) => {
    const html = readFileSync(join(siteRoot, file), 'utf8');
    const blocks = [...html.matchAll(/<pre class="code"[^>]*>\s*<code>([\s\S]*?)<\/code>\s*<\/pre>/g)].map((m) => decode(m[1]));
    for (const b of blocks) if (b.includes('{{')) throw new Error(`${file}: a code block holds a {{ }} data token; teach the extractor to fill it.`);
    // Each block stands alone: one card per block.
    return blocks.map((code, i) => ({ id: blocks.length > 1 ? `${id}${i + 1}` : id, cards: [{ key: 'code', label: file, code }] }));
  }).flat();
}

const rustIdent = (s) => s.replace(/[^A-Za-z0-9_]/g, '_');
const contextLines = (entries = []) => entries.map((e) => (e.startsWith('use ') ? e : `let ${e} = given();`));

/** The sample text as Rust: the placeholder calls `bind(...)` and `draw(...)` are the crate's macro stubs. */
const asRust = (code) => code.replace(/(^|[^\w.:])(bind|draw)\(/g, '$1$2!(');

function generate(pages) {
  const lines = [
    '// @generated by site/scripts/extract-doc-samples.mjs from site/src/docs/content.ts',
    `// and the code blocks of ${HTML_PAGES.map(([, f]) => `site/${f}`).join(' and ')}.`,
    '// Do not edit: change the docs and run `npm run check:samples` in site/.',
    '',
    'use crate::SampleResult;',
    ...SITE_IMPORTS,
    '',
    '/// Context stub: a value the sample assumes the reader already has. Never called.',
    'fn given<T>() -> T {',
    '    unreachable!("doc samples are compiled, never run")',
    '}',
  ];
  /** Ranges of generated lines: { page, card, from, to } (1-based, inclusive). */
  const ranges = [];
  let count = 0;
  const missing = [];
  for (const page of pages) {
    const { cards } = page;
    if (!cards.length) continue;
    const ctx = CONTEXT[page.id];
    if (!ctx) missing.push(page.id);
    for (let upto = 0; upto < cards.length; upto++) {
      const card = cards[upto];
      count++;
      lines.push('', `/// \`${page.id}\`, ${card.label}${upto ? ` (after ${cards.slice(0, upto).map((c) => c.label).join(', ')})` : ''}.`);
      lines.push(`async fn ${rustIdent(page.id)}__${card.key}() -> SampleResult {`);
      // Each later card opens a block inside the one above: its `let`s see
      // everything above, and its `use` lines may repeat an import of an
      // earlier card (each card shows its own) without a name clash.
      const push = (text, owner, depth) => {
        const from = lines.length + 1;
        const pad = '    '.repeat(depth);
        for (const l of text.split('\n')) lines.push(l ? `${pad}${l}` : '');
        ranges.push({ page: page.id, card: owner, from, to: lines.length });
      };
      const pageContext = contextLines(ctx?.page);
      if (pageContext.length) push(pageContext.join('\n'), 'context', 1);
      for (let i = 0; i <= upto; i++) {
        const depth = i + 1;
        if (i > 0) lines.push(`${'    '.repeat(i)}{`);
        const before = contextLines(ctx?.[cards[i].key]);
        if (i > 0 && before.length) push(before.join('\n'), 'context', depth);
        push(`// ---- ${cards[i].label}\n${asRust(cards[i].code)}`, cards[i].key, depth);
      }
      for (let i = upto; i > 0; i--) lines.push(`${'    '.repeat(i)}}`);
      lines.push('    Ok(())', '}');
    }
  }
  return { text: lines.join('\n') + '\n', ranges, count, missing };
}

function check(ranges, cargoArgs) {
  const run = spawnSync('cargo', ['check', '-p', 'crater-doc-samples', '--message-format=json', ...cargoArgs], {
    cwd: repoRoot,
    encoding: 'utf8',
    maxBuffer: 1 << 28,
    shell: process.platform === 'win32',
  });
  const seen = new Map();
  const other = [];
  for (const line of run.stdout.split('\n')) {
    if (!line.startsWith('{')) continue;
    const msg = JSON.parse(line);
    if (msg.reason !== 'compiler-message' || msg.message.level !== 'error') continue;
    const span = msg.message.spans.find((s) => s.is_primary && s.file_name.replace(/\\/g, '/').endsWith('src/samples.rs'));
    const at = span && ranges.find((r) => span.line_start >= r.from && span.line_start <= r.to);
    if (!at) {
      if (!/aborting due to|could not compile/.test(msg.message.message)) other.push(msg.message.rendered);
      continue;
    }
    // A card is compiled once per later card on its page: report each error once.
    const key = `${at.page}/${at.card}/${span.line_start - at.from}/${msg.message.message}`;
    if (!seen.has(key)) seen.set(key, { ...at, line: span.line_start - at.from, text: msg.message.message, rendered: msg.message.rendered });
  }
  const errors = [...seen.values()];
  for (const e of errors) console.log(`\n${e.page}/${e.card}: ${e.text}\n${e.rendered}`);
  for (const r of other) console.log(`\n(outside the samples)\n${r}`);
  const failing = new Set(errors.map((e) => `${e.page}/${e.card}`));
  console.log(`\n${errors.length} errors in ${failing.size} cards${other.length ? `, ${other.length} outside the samples` : ''}.`);
  if (run.status !== 0 && !errors.length && !other.length) process.stderr.write(run.stderr);
  return run.status === 0 && !errors.length;
}

const args = process.argv.slice(2);
const checking = args.includes('--check');
const cargoArgs = args.filter((a) => a !== '--check' && a !== '--');

const pages = [...(await loadPages()), ...htmlPages()];
const { text, ranges, count, missing } = generate(pages);
if (missing.length) {
  console.error(`No CONTEXT entry for page(s): ${missing.join(', ')}. Add one in scripts/extract-doc-samples.mjs.`);
  process.exit(1);
}
const previous = (() => {
  try {
    return readFileSync(outFile, 'utf8');
  } catch {
    return '';
  }
})();
if (previous !== text) writeFileSync(outFile, text);
console.log(`${count} samples from ${new Set(ranges.map((r) => r.page)).size} pages -> ${outFile}`);
if (checking) process.exit(check(ranges, cargoArgs) ? 0 : 1);

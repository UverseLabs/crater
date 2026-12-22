// Writes the benchmark table of the root README from the site's data, between
// the "figures" markers, so no measured number is typed there.
//   node scripts/readme-figures.mjs          rewrite the table
//   node scripts/readme-figures.mjs --check  fail when it is out of date
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const ROWS = ['boolean', 'cleanup', 'simplify', 'slice', 'segmentation', 'rays', 'closest', 'distance', 'icp'];
const readme = fileURLToPath(new URL('../../README.md', import.meta.url));
const root = fileURLToPath(new URL('..', import.meta.url));

const server = await createServer({
  configFile: false, root, logLevel: 'error', appType: 'custom',
  optimizeDeps: { noDiscovery: true, include: [] },
  server: { middlewareMode: true, watch: null, hmr: false },
});
const b = await server.ssrLoadModule('/src/data/bench.ts');
const { default: data } = await server.ssrLoadModule('/src/data/crater.json');
await server.close();

const leads = b.features
  .map((entry) => {
    const f = b.featureById[entry.derived.comparisonId ?? entry.id];
    if (!f.derived.giantRival || !f.derived.giantHost) return null;
    const g = f.compare?.row ?? f.rows.Giant;
    const basis = b.leadBasis(g);
    const host = Math.min(...[basis.cpu, basis.emit].filter((v) => v != null));
    if (g.rival.state !== 'measured') return null;
    const exact = g.exact?.competitors?.[g.rival.name];
    const rival = typeof exact === 'number' ? exact : g.rival.ms;
    return { id: entry.id, name: entry.name, host, rival, rivalName: g.rival.name, lead: rival / host };
  })
  .filter(Boolean);
const closest = leads.reduce((a, c) => (c.lead < a.lead ? c : a));
const shown = [...ROWS.filter((id) => id !== closest.id), closest.id].map((id) => {
  const row = leads.find((l) => l.id === id);
  if (!row) throw new Error(`no comparison row "${id}"`);
  return row;
});
const s = data.scoreboard;
const table = [
  '| Operation | Crater | Fastest competitor measured | Lead |',
  '| --- | ---: | ---: | ---: |',
  ...shown.map((r) => `| [${r.name}](https://crater.uverse.dev/docs/${r.id === 'boolean' ? 'booleans' : r.id}/) | ${b.ms(r.host)} ms | ${r.rivalName} ${b.ms(r.rival)} ms | ${b.times(r.lead)} |`),
  '',
  `Crater is ahead on ${s.ahead} of the ${s.measured} operations in [the full comparison](https://crater.uverse.dev/#compare), each at its largest size. The last row is its narrowest lead.`,
  '',
  ...(b.greedyText() ? [`Simplification is counted by surface fitting. Crater’s [greedy method](https://crater.uverse.dev/docs/simplify/) loses: ${b.greedyText()}.`, ''] : []),
  'Other libraries are faster at [remeshing](https://crater.uverse.dev/docs/remesh/), [distances between meshes](https://crater.uverse.dev/docs/proximity/), intersection graphs, [surface reconstruction](https://crater.uverse.dev/docs/reconstruction/) and [enclosed volumes](https://crater.uverse.dev/docs/domains/). Those pages show by how much.',
].join('\n');

const text = readFileSync(readme, 'utf8');
const marked = /(<!-- figures:start[^>]*-->\n)[\s\S]*?(\n?<!-- figures:end -->)/;
if (!marked.test(text)) throw new Error('README.md has no figures markers');
const next = text.replace(marked, (_, a) => a + table + '\n<!-- figures:end -->');
if (process.argv.includes('--check')) {
  if (next !== text) { console.error('README.md figures are out of date: run npm run readme'); process.exit(1); }
} else writeFileSync(readme, next);
console.log(table);
process.exit(0);

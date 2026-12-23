// Writes the benchmark table of the root README from the site's data, between
// the "figures" markers, so no measured number is typed there. Also writes the
// sponsors into the README and the backers into BACKERS.md (data/sponsors.json).
//   node scripts/readme-figures.mjs          rewrite the table
//   node scripts/readme-figures.mjs --check  fail when it is out of date
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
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

const people = JSON.parse(readFileSync(new URL('../src/data/sponsors.json', import.meta.url), 'utf8'));
const HEIGHT = { platinum: 72, gold: 48, silver: 34, bronze: 24 };
const attr = (t) => t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/"/g, '&quot;');
const image = (s, height) => {
  const file = (f) => `site/public/sponsors/${attr(f)}`;
  const img = `<img src="${file(s.logo)}" alt="${attr(s.name)}" height="${height}">`;
  return `<a href="${attr(s.url)}">${s.logoDark ? `<picture><source media="(prefers-color-scheme: dark)" srcset="${file(s.logoDark)}">${img}</picture>` : img}</a>`;
};
const row = (id) => {
  const list = people.sponsors.filter((s) => s.tier === id);
  return list.length ? `<p align="center">\n  ${list.map((s) => image(s, HEIGHT[id])).join('\n  ')}\n</p>` : '';
};
// Platinum stands at the top of the README, the other logos below the film. The
// prices stay under "Support Crater".
const platinum = row('platinum');
const others = people.tiers.filter((t) => t.readme && t.id !== 'platinum').map((t) => row(t.id)).filter(Boolean).join('\n\n');
const price = (n) => people.currency + n.toLocaleString('en-US');
const tiers = [
  '| Sponsor tier | Monthly | Yearly | Your logo |',
  '| --- | ---: | ---: | --- |',
  ...people.tiers.map((t) => `| **${t.name}** | ${price(t.monthly)} | ${price(t.yearly)} | ${t.logo}: ${t.places.replace(/this page/i, 'Support page')} |`),
].join('\n');

// One placeholder until there is a first sponsor.
const logos = others || (people.sponsors.length ? '' : [
  '<p align="center">',
  '  <a href="https://crater.uverse.dev/support/#sponsors"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/sponsor-slot-dark.svg"><img src=".github/assets/sponsor-slot.svg" alt="Your logo here: become a sponsor" height="64"></picture></a>',
  '</p>',
].join('\n'));

function mark(text, name, content) {
  const marked = new RegExp(`(<!-- ${name}:start[^>]*-->\\n)[\\s\\S]*?(<!-- ${name}:end -->)`);
  if (!marked.test(text)) throw new Error(`README.md has no ${name} markers`);
  return text.replace(marked, (_, start, end) => `${start}${content ? `${content}\n` : ''}${end}`);
}

const backers = `# Backers

Thank you to everyone who helps keep Crater free.

${people.backers.length ? people.backers.map((n) => `- ${n.replace(/([\\`*_[\]<>#])/g, '\\$1')}`).join('\n') : 'Nobody is listed yet. Be the first!'}

Anyone who [donates](https://crater.uverse.dev/support/) can be listed here,
whatever the amount. We only add you if you ask: write to <hello@uverse.dev>
with the name to show.
`;
const files = [
  [readme, mark(mark(mark(mark(readFileSync(readme, 'utf8'), 'figures', table), 'platinum', platinum), 'logos', logos), 'sponsors', tiers)],
  [fileURLToPath(new URL('../../BACKERS.md', import.meta.url)), backers],
];
for (const [path, next] of files) {
  const now = existsSync(path) ? readFileSync(path, 'utf8') : '';
  if (next === now) continue;
  if (process.argv.includes('--check')) { console.error(`${path} is out of date: run npm run readme`); process.exit(1); }
  writeFileSync(path, next);
}
console.log(table);
process.exit(0);

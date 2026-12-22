// The "Model credits" docs page: every real preview model (data/models.json),
// its source, author and licence, and why it suits its operation. The table
// follows models.json, so a model added with scripts/convert-model.mjs is
// credited without touching this file.
import { escapeHtml } from '../lib/common';
// The catalogue itself, not src/models (which also loads the mesh decoder):
// this file is rendered at build time too, where there is no browser.
import catalog from '../../data/models.json';
import type { ModelEntry } from '../models';

const MODEL_ENTRIES = (catalog as unknown as { models: ModelEntry[] }).models;
import type { DocPage } from './content';

export const creditsPage: DocPage = {
  id: 'credits',
  title: 'Model credits',
  group: 'Start',
  plate: 'geodesic',
  live: 'geodesic',
  lede: 'The preview models are published under CC0.',
  body: [
    'Mesh counts refer to the files used in the browser. Some models include textures.',
    'Thank you to [Poly Haven](https://polyhaven.com), its artists and scanners, and to the [Virtual Museums of Małopolska](https://sketchfab.com/WirtualneMuzeaMalopolski), whose CC0 scans make previews like these possible.',
  ],
};

function link(text: string, url: string): string {
  return `<a href="${escapeHtml(url)}" rel="noopener">${escapeHtml(text)}</a>`;
}

/** Inline [text](url) links, for the credits page prose. */
export function creditLinks(html: string): string {
  return html.replace(/\[([^\]]+)\]\((https:\/\/[^)\s]+)\)/g, (_, text: string, url: string) => `<a href="${url}" rel="noopener">${text}</a>`);
}

function facts(m: ModelEntry): string {
  const holes = m.boundaryLoops ? `open, ${m.boundaryLoops} ${m.boundaryLoops === 1 ? 'hole' : 'holes'}` : 'no holes';
  const nonManifold = m.nonManifoldEdges ? `, ${m.nonManifoldEdges} non-manifold ${m.nonManifoldEdges === 1 ? 'edge' : 'edges'}` : '';
  const shape = m.closed ? 'closed' : holes + nonManifold;
  const parts = m.components === 1 ? '1 part' : `${m.components} parts`;
  const from = m.sourceTriangles;
  const tris = `${m.triangles.toLocaleString('en-US')} triangles${from ? ` (a Crater level of the ${from.toLocaleString('en-US')}-triangle scan)` : ''}`;
  return `${tris} · ${shape} · ${parts}`;
}

/** One row per model: operation, model, author, licence, facts and the reason. */
export function creditsTable(pageFor: (feature: string) => { id: string; title: string } | undefined): string {
  const rows = MODEL_ENTRIES.filter((m) => !m.pending).map((m) => {
    const page = pageFor(m.feature);
    const op = page ? `<a href="#${page.id}">${escapeHtml(page.title)}</a>` : escapeHtml(m.feature);
    return `<tr><th scope="row">${op}</th>
      <td>${link(m.name, m.url)}<span class="row-workload">${escapeHtml(m.authors.join(', '))} · ${escapeHtml(m.source)} · ${escapeHtml(m.license)}</span></td>
      <td>${escapeHtml(m.reason)}<span class="row-workload">${facts(m)}</span></td></tr>`;
  }).join('');
  return `<h2>Models</h2>
    <div class="table-scroll"><table class="lane-table">
    <caption>Scans and models used in the previews</caption>
    <thead><tr><th scope="col">Preview</th><th scope="col">Model</th><th scope="col">Why this model</th></tr></thead>
    <tbody>${rows}</tbody></table></div>`;
}

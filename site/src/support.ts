// /support/: the ways to give money, from `project.support` of the manifest.
// Without any, there is no page and nothing links to one.
import data from './data/crater.json';
import { breadcrumbs, graph, type ArticlePage } from './guides';
import { escapeHtml } from './lib/common';

interface Way {
  name: string;
  url: string;
  text: string;
}
const { site, repository, contact, support } = (data as unknown as { project: { site: string; repository: string; contact: string; support: Way[] } }).project;

export function supportPages(): ArticlePage[] {
  if (!support.length) return [];
  const title = 'Support Crater';
  const description = 'Crater is free and open source. A donation helps pay for test hardware, tools and the time to work on it.';
  const path = '/support/';
  return [
    {
      path,
      title: 'Support Crater with a donation',
      description,
      card: 'og.jpg',
      cardAlt: 'Crater: geometry at the speed of light',
      jsonLd: graph({ '@type': 'WebPage', name: title, description, url: `${site}${path}` }, breadcrumbs(['Crater', '/'], [title, path])),
      html: `<article class="wrap guide">
      <h1>${title}</h1>
      <div class="guide-body">
        <p>Crater is free and open source, also for commercial use. If it helps you, you can help pay for it.</p>
        <p class="support-ways">${support.map((w, i) => `<a class="button button--${i ? 'line' : 'dark'}" href="${escapeHtml(w.url)}" target="_blank" rel="noopener">${support.length > 1 ? `Donate with ${escapeHtml(w.name)}` : 'Donate'}</a>`).join('\n')}</p>
        <ul>${support.map((w) => `<li><strong>${escapeHtml(w.name)}:</strong> ${escapeHtml(w.text)}</li>`).join('\n')}</ul>
        <h2>What it pays for</h2>
        <ul>
          <li><strong>Test hardware.</strong> The published times come from one RTX 4090. AMD, Intel and Apple GPUs are next.</li>
          <li><strong>Tools.</strong> The software and services Crater is built, tested and hosted with.</li>
          <li><strong>Time.</strong> Living costs, food and plenty of coffee while working on it.</li>
        </ul>
        <p>The more help there is, the more we can give away: we would love to publish more free tools and open-source libraries for 3D work, also beyond Crater.</p>
        <p>A donation is a gift: it buys no support contract and no extra features. You pay on the page of the payment service, and this site never sees your payment details.</p>
        <h2>Become a sponsor</h2>
        <p>Sponsors support Crater every month. We thank them with their name or logo on this page and in the README. There are none yet, so you would be the first.</p>
        <p>Choose “Monthly” on the PayPal page, then send your name or logo to <a href="mailto:${contact}?subject=Sponsoring%20Crater">${contact}</a>. Write to us first if you need an invoice. Sponsors have no influence on the benchmarks or the comparisons.</p>
        <h2>Without money</h2>
        <p><a href="${repository}" target="_blank" rel="noopener">Star the repository</a>, so other people find it, or write to the address at the bottom of this page and tell us what you built.</p>
      </div>
    </article>`,
    },
    // Where PayPal sends people afterwards. The addresses are in the settings of
    // its donation page, so keep them.
    after('/support/thank-you/', 'Thank you, really!', 'Your donation helps keep Crater free.', `
        <p>You just made my day. Crater is free, so nobody has to do this, and you did it anyway.</p>
        <p>It goes into test hardware, tools and, honestly, a lot of coffee. And it brings the next free 3D tool a bit closer.</p>
        <p>Want your name in the README, or want to show me what you’re making? Write to <a href="mailto:${contact}?subject=Donation%20to%20Crater">${contact}</a>. I’d love to see it.</p>
        <p class="support-ways"><a class="button button--dark" href="./editor/">Back to the editor</a>
        <a class="button button--line" href="${repository}" target="_blank" rel="noopener">Crater on GitHub</a></p>`),
    after('/support/cancelled/', 'No worries!', 'The donation was cancelled, and that is fine.', `
        <p>Changed your mind? That’s completely fine. Thanks for even thinking about it.</p>
        <p>Crater stays free for you either way. If you like it, a star on GitHub makes me happy too.</p>
        <p>Did something go wrong with the payment? Tell me: <a href="mailto:${contact}?subject=Donation%20to%20Crater">${contact}</a>.</p>
        <p class="support-ways"><a class="button button--dark" href="${repository}" target="_blank" rel="noopener">Star on GitHub</a>
        <a class="button button--line" href="./editor/">Back to the editor</a></p>`),
  ];
}

function after(path: string, title: string, description: string, body: string): ArticlePage {
  return {
    path,
    title: `${title} | Crater`,
    description,
    card: 'og.jpg',
    cardAlt: 'Crater: geometry at the speed of light',
    noindex: true,
    jsonLd: graph({ '@type': 'WebPage', name: title, description, url: `${site}${path}` }),
    html: `<article class="wrap guide">
      <h1>${title}</h1>
      <div class="guide-body">${body}
      </div>
    </article>`,
  };
}

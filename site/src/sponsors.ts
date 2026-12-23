// Sponsors and backers (data/sponsors.json) as the website shows them: a tier
// appears once it has a sponsor, and a higher tier has a larger logo.
import data from './data/sponsors.json';
import { escapeHtml } from './lib/common';

export interface Tier { id: string; name: string; monthly: number; yearly: number; logo: string; home: boolean; readme: boolean; places: string }
export interface Sponsor { name: string; tier: string; url: string; logo: string; logoDark?: string }

export const tiers = data.tiers as Tier[];
export const sponsors = data.sponsors as Sponsor[];
export const backers = data.backers as string[];

for (const s of sponsors) if (!tiers.some((t) => t.id === s.tier)) throw new Error(`sponsors.json: ${s.name} has no known tier`);

const price = (n: number) => `${data.currency}${n.toLocaleString('en-US')}`;

function logo(s: Sponsor): string {
  const image = (file: string, kind: string) => `<img${kind} src="./sponsors/${escapeHtml(file)}" alt="${escapeHtml(s.name)}" decoding="async">`;
  return `<li><a href="${escapeHtml(s.url)}" target="_blank" rel="sponsored noopener">${s.logoDark ? image(s.logo, ' class="on-light"') + image(s.logoDark, ' class="on-dark"') : image(s.logo, '')}</a></li>`;
}

/** The logos of these tiers, the highest first; nothing without a sponsor. */
function logos(shown: Tier[], heading: (t: Tier) => string): string {
  return shown
    .map((t) => ({ t, list: sponsors.filter((s) => s.tier === t.id) }))
    .filter(({ list }) => list.length)
    .map(({ t, list }) => `${heading(t)}<ul class="sponsors sponsors--${t.id}" aria-label="${t.name} sponsors">${list.map(logo).join('')}</ul>`)
    .join('\n');
}

/** For the homepage: Platinum and Gold. */
export function homeSponsorsHtml(): string {
  const html = logos(tiers.filter((t) => t.home), () => '');
  return html ? `<div class="home-sponsors"><p class="footnote">These <a href="./support/#sponsors">sponsors</a> help keep Crater free.</p>${html}</div>` : '';
}

/** For /support/: who sponsors, the tiers, and the backers. */
export function sponsorSectionHtml(contact: string): string {
  const mail = (subject: string) => `mailto:${contact}?subject=${encodeURIComponent(subject)}`;
  const current = logos(tiers, (t) => `<h3>${t.name}</h3>`);
  return `<h2 id="sponsors">Sponsors</h2>
        <p>For companies and people who want to help regularly. We thank them with their logo: the higher the tier, the larger it is.</p>
        ${current || `<p>There are none yet. Be the first!</p><a class="sponsor-slot" href="${mail('Sponsoring Crater')}">Your logo here</a>`}
        <div class="table-scroll"><table class="tiers">
          <thead><tr><th scope="col">Tier</th><th scope="col">Monthly</th><th scope="col">Yearly</th><th scope="col">Your logo</th></tr></thead>
          <tbody>${tiers
            .map((t) => `<tr><th scope="row">${t.name}</th><td>${price(t.monthly)}</td><td>${price(t.yearly)}</td><td><strong>${t.logo}</strong><span>${t.places}</span></td></tr>`)
            .join('')}</tbody>
        </table></div>
        <p class="tiers-note">Yearly means twelve months for the price of ten.</p>
        <h3 id="become-a-sponsor">How to become a sponsor</h3>
        <ol>
          <li><strong>Choose a tier</strong> from the table.</li>
          <li><strong>Pay with PayPal.</strong> On the <a href="${escapeHtml(data.pay)}" target="_blank" rel="noopener">payment page</a>, choose Monthly or Yearly and type the amount of your tier. A debit or credit card works too.</li>
          <li><strong>Send us your logo</strong> and your link: <a href="${mail('Sponsoring Crater')}">${contact}</a>. Tell us the name you paid with.</li>
        </ol>
        <p class="support-ways"><a class="button button--dark" href="${escapeHtml(data.pay)}" target="_blank" rel="noopener">Sponsor with PayPal</a>
        <a class="button button--line" href="${mail('Sponsoring Crater')}">Send your logo</a></p>
        <p>Does your company need an invoice, or another way to pay? <a href="${mail('Sponsoring Crater: invoice')}">Write to us first</a>.</p>
        <ul>
          <li>Your logo stays for as long as the sponsorship runs. You can stop at any time.</li>
          <li>Sponsors have no influence on the benchmarks or the comparisons.</li>
          <li>We may decline a sponsor that does not fit Crater. Links are marked as sponsored.</li>
        </ul>
        <h2 id="backers">Backers</h2>
        <p>Everyone who donates can be listed here and in <a href="${repositoryFile('BACKERS.md')}" target="_blank" rel="noopener">BACKERS.md</a>, whatever the amount, also once. We only add you if you ask: <a href="${mail('List me as a backer')}">send us the name to show</a>. We take it off again whenever you like.</p>
        ${backers.length ? `<p class="backers">${backers.map(escapeHtml).join(' · ')}</p>` : ''}`;
}

const repositoryFile = (file: string) => `https://github.com/UverseLabs/crater/blob/main/${file}`;

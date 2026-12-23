// /privacy/: what the site counts. Keep it true to src/lib/visits.ts.
import data from './data/crater.json';
import { breadcrumbs, graph, type ArticlePage } from './guides';

const { site } = (data as unknown as { project: { site: string } }).project;

export function privacyPage(): ArticlePage {
  const title = 'Privacy';
  const description = 'What crater.uverse.dev counts about a visit, how long it is kept, and how to switch it off. No cookies, and your 3D files never leave your device.';
  const path = '/privacy/';
  return {
    path,
    title: 'Privacy: no cookies, no uploads | Crater',
    description,
    card: 'og/privacy.jpg',
    cardAlt: 'Crater privacy: no cookies, no uploads',
    jsonLd: graph({ '@type': 'WebPage', name: title, description, url: `${site}${path}` }, breadcrumbs(['Crater', '/'], [title, path])),
    html: `<article class="wrap guide">
      <h1>${title}</h1>
      <div class="guide-body">
        <p>Your 3D files stay on your device. The tools and the editor work on them in your browser, and nothing about a file is sent to us, not even its name.</p>
        <h2>What we count</h2>
        <p>To see which pages and tools are useful, we count visits ourselves. There are no cookies, no advertising and no other company’s tracker. For each page view we keep:</p>
        <ul>
          <li>the page, the time, and how long it was open</li>
          <li>the page or campaign link that led here</li>
          <li>country, region and city, as Cloudflare estimates them from the connection</li>
          <li>type of device, browser, system and window width</li>
          <li>which tool was used, and which link to another website was clicked</li>
          <li>a code that tells visitors apart on one day</li>
        </ul>
        <p>That code is made from the IP address and the browser’s name, and changes every day, so nobody can be followed from one day to the next. The IP address itself is not kept. Our host, Cloudflare, handles it to deliver the page and stores the counts for us. They are deleted after 13 months.</p>
        <h2>What stays in your browser</h2>
        <p>The light or dark theme, the editor’s projects and settings. They are never sent. Clearing this site’s data in your browser removes them.</p>
        <h2>Not to be counted</h2>
        <p>Open <a data-notrack href="./privacy/?notrack=1">this link</a> once in each browser you use. Browsers that send the Global Privacy Control signal are never counted.</p>
        <h2>Questions</h2>
        <p>Crater is made by Uverse. Write to the address at the bottom of this page, also to use your data protection rights.</p>
      </div>
    </article>`,
  };
}

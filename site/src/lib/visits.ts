// Counts visits to crater.uverse.dev: which page, where the visitor came from,
// how long the page stayed open, and which tool was used. No cookies, nothing
// about the visitor's files, and nothing kept in the browser except the wish
// not to be counted: open any page with ?notrack=1 (?notrack=0 undoes it).
// What is kept, and for how long, is on /privacy/.
const URL_ = '/api/hit';
const query = new URLSearchParams(location.search);
let on = location.hostname === 'crater.uverse.dev' && !(navigator as { globalPrivacyControl?: boolean }).globalPrivacyControl;
try {
  if (query.has('notrack')) query.get('notrack') === '0' ? localStorage.removeItem('notrack') : localStorage.setItem('notrack', '1');
  if (localStorage.getItem('notrack')) on = false;
} catch {
  // Storage is switched off: counted like a first visit.
}

// The privacy page says that it worked.
const optOut = document.querySelector<HTMLAnchorElement>('[data-notrack]');
if (optOut && query.get('notrack') === '1') {
  optOut.parentElement!.firstChild!.textContent = 'Done: this browser is not counted any more. ';
  optOut.textContent = 'Undo';
  optOut.href = './privacy/?notrack=0';
  optOut.nextSibling!.textContent = '. Browsers that send the Global Privacy Control signal are never counted.';
}

/** The docs show every page in one document, by hash. */
const here = () => (location.pathname.startsWith('/docs/') && /^#(?!main$|doc$)[a-z\d]+$/.test(location.hash) ? `/docs/${location.hash.slice(1)}/` : location.pathname);
const outside = document.referrer && !document.referrer.startsWith(location.origin) ? document.referrer : '';

function send(type: string, more: object = {}, page = here()) {
  if (!on) return;
  const body = JSON.stringify({ t: type, p: page, r: outside, us: query.get('utm_source') ?? '', um: query.get('utm_medium') ?? '', uc: query.get('utm_campaign') ?? '', w: Math.round(innerWidth), ...more });
  try {
    // A beacon also arrives when the page is being left.
    if (!navigator.sendBeacon?.(URL_, body)) void fetch(URL_, { method: 'POST', body, keepalive: true }).catch(() => {});
  } catch {
    // Counting must never break a page.
  }
}

/** A tool was used: `what` is its name and what was done, never a file name. */
export const used = (what: string) => send('tool', { n: what });

let page = here();
let since = document.visibilityState === 'visible' ? performance.now() : 0;
let open = 0;
const pause = () => {
  if (since) open += performance.now() - since;
  since = 0;
};
const leave = () => {
  pause();
  if (open > 1000) send('leave', { d: Math.round(open / 1000) }, page);
  open = 0;
};
send('pageview');
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible') since = performance.now();
  else leave();
});
window.addEventListener('hashchange', () => {
  if (here() === page) return;
  leave();
  page = here();
  since = performance.now();
  send('pageview');
});
document.addEventListener('click', (e) => {
  const link = (e.target as Element).closest?.<HTMLAnchorElement>('a[href^="http"]');
  if (link && link.origin !== location.origin) send('click', { n: link.hostname.replace(/^www\./, '') + link.pathname.replace(/\/$/, '') });
}, true);

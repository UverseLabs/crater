const key = 'crater-theme';

// The head script runs before the first stylesheet, including on direct docs links.
// Only a saved preference opts in. A dark OS setting alone keeps the light default.
export const themeBoot = `<script>try{if(localStorage.getItem('${key}')==='dark')document.documentElement.dataset.theme='dark'}catch{}</script>`;

export const themeButton = `<button type="button" class="theme-toggle" aria-label="Dark mode" aria-pressed="false" hidden>
  <svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
    <path class="theme-moon" d="M21.3 14A9.5 9.5 0 1 1 10 2.7 8 8 0 0 0 21.3 14Z"/>
    <g class="theme-sun">
      <circle cx="12" cy="12" r="4"/>
      <path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>
    </g>
  </svg>
</button>`;

export function mountTheme() {
  const button = document.querySelector<HTMLButtonElement>('.theme-toggle');
  if (!button) return;
  const root = document.documentElement;
  // On home the header always sits over the black moon scene.
  const meta = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]');
  const light = document.querySelector('.hero') ? null : meta?.content;

  const apply = (dark: boolean) => {
    const theme = dark ? 'dark' : 'light';
    if (root.dataset.theme !== theme) root.dataset.theme = theme;
    button.setAttribute('aria-pressed', String(dark));
    button.title = dark ? 'Switch to light mode' : 'Switch to dark mode';
    if (meta && light) meta.content = dark ? '#161616' : light;
    return theme;
  };

  function restore() {
    try {
      apply(localStorage.getItem(key) === 'dark');
    } catch {
      // Storage can be disabled. Keep the current page's choice usable.
      apply(root.dataset.theme === 'dark');
    }
  }

  restore();
  button.hidden = false;
  button.addEventListener('click', () => {
    const theme = apply(root.dataset.theme !== 'dark');
    try {
      localStorage.setItem(key, theme);
    } catch {
      // The preference lasts for this page only.
    }
  });
  window.addEventListener('storage', (event) => {
    if (event.key === key || event.key === null) restore();
  });
  window.addEventListener('pageshow', (event) => {
    if (event.persisted) restore();
  });
}

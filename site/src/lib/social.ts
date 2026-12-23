/** Uverse's accounts, in the footer of every page and as `sameAs` in the home page's JSON-LD. */
const accounts = [
  {
    name: 'X',
    url: 'https://x.com/uverse_dev',
    mark: '<path fill="currentColor" d="M18.901 1.153h3.68l-8.04 9.19L24 22.846h-7.406l-5.8-7.584-6.638 7.584H.474l8.6-9.83L0 1.154h7.594l5.243 6.932ZM17.61 20.644h2.039L6.486 3.24H4.298Z"/>',
  },
  {
    name: 'Bluesky',
    url: 'https://bsky.app/profile/uverse.dev',
    mark: '<path fill="currentColor" d="M12 10.8c-1.087-2.114-4.046-6.053-6.798-7.995C2.566.944 1.561 1.266.902 1.565.139 1.908 0 3.08 0 3.768c0 .69.378 5.65.624 6.479.815 2.736 3.713 3.66 6.383 3.364-3.912.58-7.387 2.005-2.83 7.078 5.013 5.19 6.87-1.113 7.823-4.308.953 3.195 2.05 9.271 7.733 4.308 4.267-4.308 1.172-6.498-2.74-7.078 2.67.297 5.568-.628 6.383-3.364.246-.828.624-5.79.624-6.478 0-.69-.139-1.861-.902-2.206-.659-.298-1.664-.62-4.3 1.24C16.046 4.748 13.087 8.687 12 10.8Z"/>',
  },
  {
    name: 'Instagram',
    url: 'https://www.instagram.com/uverse_dev/',
    mark: '<rect x="1.5" y="1.5" width="21" height="21" rx="6" fill="none" stroke="currentColor" stroke-width="2.2"/><circle cx="12" cy="12" r="4.8" fill="none" stroke="currentColor" stroke-width="2.2"/><circle cx="17.9" cy="6.1" r="1.4" fill="currentColor"/>',
  },
];

export const socialHtml = `<span class="footer-social">${accounts
  .map(
    ({ name, url, mark }) =>
      `<a href="${url}" target="_blank" rel="me noopener"><svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24">${mark}</svg>${name}</a>`,
  )
  .join('')}</span>`;

import { resolve } from 'node:path';
import { defineConfig } from 'vite';
import craterData from './scripts/lib/html-data.mjs';
import craterPrerender from './scripts/lib/prerender.mjs';

// Multi-page static site: home, docs, the editor and the browser tools, comparisons and brand guidelines.
export default defineConfig({
  base: './',
  // crater-data fills the {{ format:path }} tokens; crater-prerender then writes what the
  // page scripts render into the served HTML, and the docs pages, llms.txt and sitemap.xml.
  plugins: [craterData(resolve(__dirname, 'src/data/crater.json'), resolve(__dirname, 'src/data/renders.json')), craterPrerender({ root: __dirname })],
  build: {
    target: 'es2022',
    rollupOptions: {
      input: {
        home: resolve(__dirname, 'index.html'),
        docs: resolve(__dirname, 'docs/index.html'),
        brand: resolve(__dirname, 'brand/index.html'),
        vs: resolve(__dirname, 'vs/index.html'),
        editor: resolve(__dirname, 'editor/index.html'),
        tools: resolve(__dirname, 'tools/index.html'),
        try: resolve(__dirname, 'try/index.html'),
        notFound: resolve(__dirname, '404.html'),
      },
    },
  },
  // The tools use packages/js/src/seal.ts.
  server: { host: '127.0.0.1', port: 5180, strictPort: true, fs: { allow: ['..'] } },
  preview: { port: 5182, strictPort: true },
});

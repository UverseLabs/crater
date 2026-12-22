import { defineConfig } from 'vite'

const isolationHeaders = {
  'Cross-Origin-Embedder-Policy': 'require-corp',
  'Cross-Origin-Opener-Policy': 'same-origin',
}

// The production Sites/SPA plugins intentionally rewrite clean URLs. This
// isolated config serves the standalone worker test as HTML while retaining
// the cross-origin isolation required by the threaded Wasm build.
export default defineConfig({
  worker: { format: 'es' },
  server: { headers: isolationHeaders },
})

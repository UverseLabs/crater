# Crater production deployment

Production URL: https://crater.uverse.dev

Cloudflare Worker: `crater`, account `fb3321f992efd28a9c8ebd4183b8cd72`.
The custom domain is managed by Cloudflare Workers. Other DNS records and the
local preview at `127.0.0.1:5180` are independent of this deployment.

## Automatic builds

`UverseLabs/crater` is connected to Cloudflare Workers Builds with automatic
production builds enabled and preview builds disabled. The saved settings are:

- Production branch: `main`; disable other branch deployments.
- Root directory: `/`.
- Build command: `bash site/scripts/cloudflare-build.sh`.
- Deploy command: `node site/scripts/cloudflare-deploy.mjs`.
- Node version: `22.16.0` (build variable `NODE_VERSION`).
- Build token: `crater-builds-production`, a user-owned token with only Workers
  Scripts edit access on the account above, with no expiration; never commit it.
  Workers Builds currently requires a user-owned token, not an account-owned one.
- Watch all paths: benchmark documents and Rust sources also affect the site.

The scripts require a Linux x86_64 build host. They bootstrap checksum-pinned
rustup 1.28.2 if missing, install Rust 1.93.0 and
download checksum-pinned wasm-pack 0.14.0, wasm-bindgen 0.2.127 and Binaryen 117
from their official releases. Cargo uses `Cargo.lock`, npm uses
`site/package-lock.json`, and the existing data freshness, TypeScript and Vite
checks run before deployment. Wasm is freshly built from the same commit;
the ignored local package is not an input. Git history is fetched when the
checkout is shallow so source dates remain meaningful.

`deployment.json` records the source commit, wasm SHA-256 and tool versions.
The deploy step rejects a mismatched source or wasm artifact, uploads all assets,
and switches the Worker only after the complete asset set is available.
No local build or manual package copying is needed for future branch pushes.

## Verification and rollback

Check `/`, `/docs/`, `/docs/booleans/`, `/brand/` and `/live/pkg/crater_wasm_bg.wasm` over HTTPS.
`/robots.txt`, `/llms.txt` and `/llms-full.txt` must answer `text/plain` and
`/sitemap.xml` `application/xml`: the deploy script sets each asset's type from
its extension (`mime` in `scripts/cloudflare-deploy.mjs`), and an extension
missing there is served as `application/octet-stream`.
The wasm response must use `application/wasm`; compare its SHA-256 with
`/deployment.json`. The initial verified upload on 2026-11-15 preceded the
automatic-build configuration: source `1ee5a9b763f22445e585785d30b5a893a10668e9`,
wasm `e7f9e62a53d8829fec01ad76856de8af2556a7b390b5c75b57f864bef394aa40`.

For rollback, select a previous complete version in the Worker's Deployments
page. A failed build does not replace the last successful deployment.

Configuration files alone do not establish that automatic deployment is active.
Confirm the repository connection and production trigger in Cloudflare, then
verify a successful push-triggered build and its public `deployment.json`.

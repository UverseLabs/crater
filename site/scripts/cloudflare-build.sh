#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ "${WORKERS_CI_BRANCH:-main}" == main ]] || { echo 'Production builds require main'; exit 1; }
[[ "$(uname -s)-$(uname -m)" == Linux-x86_64 ]] || { echo 'This CI build requires Linux x86_64'; exit 1; }
# Source dates in the benchmark inventory require history, not a shallow checkout.
if [[ "$(git rev-parse --is-shallow-repository)" == true ]]; then git fetch --unshallow origin; fi
tools=$(mktemp -d)
trap 'rm -rf "$tools"' EXIT
download() {
  curl --fail --location --retry 3 --max-time 180 "$1" --output "$tools/$2.tar.gz"
  echo "$3  $tools/$2.tar.gz" | sha256sum --check -
  mkdir "$tools/$2"
  tar -xzf "$tools/$2.tar.gz" -C "$tools/$2" --strip-components=1
}
download https://github.com/wasm-bindgen/wasm-pack/releases/download/v0.14.0/wasm-pack-v0.14.0-x86_64-unknown-linux-musl.tar.gz pack 278a8d668085821f4d1a637bd864f1713f872b0ae3a118c77562a308c0abfe8d
download https://github.com/wasm-bindgen/wasm-bindgen/releases/download/0.2.127/wasm-bindgen-0.2.127-x86_64-unknown-linux-musl.tar.gz bindgen 61d4a7dc85acfa0d2354ccc0b8361928c7e52a746d17f28ebaa795ed3dc1614a
download https://github.com/WebAssembly/binaryen/releases/download/version_117/binaryen-version_117-x86_64-linux.tar.gz binaryen 3dc677006555b355ea2da5e82602065a161d5e83eaefd3f759afa00b96e83212
export PATH="$tools/pack:$tools/bindgen:$tools/binaryen/bin:$HOME/.cargo/bin:$PATH"
if ! command -v rustup >/dev/null; then
  curl --fail --location --retry 3 --max-time 180 https://static.rust-lang.org/rustup/archive/1.28.2/x86_64-unknown-linux-gnu/rustup-init --output "$tools/rustup-init"
  echo "20a06e644b0d9bd2fbdbfd52d42540bdde820ea7df86e92e533c073da0cdd43c  $tools/rustup-init" | sha256sum --check -
  chmod +x "$tools/rustup-init"
  "$tools/rustup-init" -y --no-modify-path --profile minimal --default-toolchain none
fi
rustup toolchain install 1.93.0 --profile minimal --target wasm32-unknown-unknown
export RUSTUP_TOOLCHAIN=1.93.0 CARGO_BUILD_JOBS=1
wasm-pack --version
wasm-bindgen --version
wasm-opt --version
cargo fetch --locked --target wasm32-unknown-unknown
# No checked-in or previously generated wasm is used for a deployment.
wasm-pack build crates/crater-wasm --target web --out-dir "$tools/package" --out-name crater_wasm --release --no-pack --mode no-install -- --locked --offline -j 1
mkdir -p site/public/live/pkg
cp "$tools/package/"* site/public/live/pkg/
npm --prefix site ci
npm --prefix site run build
node --input-type=module - <<'NODE'
import fs from 'node:fs';
import crypto from 'node:crypto';
import {execFileSync} from 'node:child_process';
const sha = execFileSync('git',['rev-parse','HEAD'],{encoding:'utf8'}).trim();
const wasm=fs.readFileSync('site/dist/live/pkg/crater_wasm_bg.wasm');
if(wasm.subarray(0,8).toString('hex')!=='0061736d01000000')throw Error('Invalid wasm');
fs.writeFileSync('site/dist/deployment.json',JSON.stringify({source_commit:sha,branch:'main',wasm_sha256:crypto.createHash('sha256').update(wasm).digest('hex'),rust:'1.93.0',wasm_pack:'0.14.0',wasm_bindgen:'0.2.127',wasm_opt:'117'},null,2)+'\n');
NODE

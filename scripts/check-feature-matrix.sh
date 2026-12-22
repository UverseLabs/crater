#!/bin/sh
# Check every feature combination of the Crater crates that must build.
#
#   native  : default, gpu only, no default features, screen (with and
#             without gpu; the bench crate builds with `screen`)
#   wasm32  : default, gpu only, no default features
#   wasm    : crater-wasm (wasm32, default features)
#
# Usage: scripts/check-feature-matrix.sh [extra cargo args, e.g. --offline]
#
# Honours CARGO, CARGO_TARGET_DIR, CARGO_HOME and CARGO_BUILD_JOBS from the
# environment. Set SKIP_WASM=1 to skip the wasm32 rows when the
# wasm32-unknown-unknown target is not installed. Every row runs even when an
# earlier one fails; the script exits non-zero if any row failed.

set -u

CARGO=${CARGO:-cargo}
WASM=--target=wasm32-unknown-unknown
failed=""
passed=0

run() {
    label=$1
    shift
    printf '==> %s\n    %s check %s\n' "$label" "$CARGO" "$*"
    if "$CARGO" check "$@"; then
        passed=$((passed + 1))
    else
        failed="$failed
    $label"
    fi
}

cd "$(dirname "$0")/.." || exit 2

run "native default" -p crater-mesh --all-targets "$@"
run "native gpu" -p crater-mesh --no-default-features --features gpu "$@"
run "native no-default" -p crater-mesh --no-default-features "$@"
run "native screen" -p crater-mesh --features screen "$@"
run "native screen no-default" -p crater-mesh --no-default-features --features screen "$@"

if [ "${SKIP_WASM:-0}" = 1 ]; then
    printf '==> skipping wasm32 rows (SKIP_WASM=1)\n'
else
    run "wasm32 default" -p crater-mesh "$WASM" --release "$@"
    run "wasm32 gpu" -p crater-mesh --no-default-features --features gpu "$WASM" --release "$@"
    run "wasm32 no-default" -p crater-mesh --no-default-features "$WASM" --release "$@"
    run "crater-wasm" -p crater-wasm "$WASM" --release "$@"
fi

if [ -n "$failed" ]; then
    printf '\nFeature matrix FAILED (%s passed). Failing rows:%s\n' "$passed" "$failed"
    exit 1
fi
printf '\nFeature matrix OK (%s rows).\n' "$passed"

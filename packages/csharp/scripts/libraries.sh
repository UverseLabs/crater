#!/bin/sh
# Builds the C library for every system that the package has, on one Mac, into
# packages/csharp/native. Needs the Rust targets, uv (for zig, which links for
# Linux) and mingw-w64 (which links for Windows). Pass names to build only some:
#
#   sh libraries.sh osx-arm64 win-x64
set -eu
cd "$(dirname "$0")/../../.."
[ $# -gt 0 ] || set -- osx-arm64 osx-x64 linux-x64 linux-arm64 win-x64
for system in "$@"; do
  build="cargo build -q" glibc=
  case $system in
    osx-arm64) target=aarch64-apple-darwin file=libcrater_c.dylib ;;
    osx-x64) target=x86_64-apple-darwin file=libcrater_c.dylib ;;
    linux-x64) target=x86_64-unknown-linux-gnu file=libcrater_c.so ;;
    linux-arm64) target=aarch64-unknown-linux-gnu file=libcrater_c.so ;;
    win-x64) target=x86_64-pc-windows-gnu file=crater_c.dll ;;
    *) echo "$system is not one of the systems" >&2; exit 1 ;;
  esac
  case $system in
    # Works with every Linux from 2014 on that has glibc.
    linux-*) build="uvx --from cargo-zigbuild --with ziglang cargo-zigbuild build -q" glibc=.2.17 ;;
    # Nothing of mingw has to be on the computer that runs it.
    win-*) export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_RUSTFLAGS="-C target-feature=+crt-static -C link-arg=-static" ;;
    osx-arm64) export MACOSX_DEPLOYMENT_TARGET=11.0 ;;
    osx-x64) export MACOSX_DEPLOYMENT_TARGET=10.12 ;;
  esac
  $build -p crater-c --lib --profile c --target "$target$glibc"
  mkdir -p "packages/csharp/native/$system"
  cp "target/$target/c/$file" "packages/csharp/native/$system/"
  echo "$system: $(du -h "packages/csharp/native/$system/$file" | cut -f1)"
done

#!/bin/sh
# Installs what the C and C# packages need besides Rust. It can run again at
# any time: whatever is there already stays as it is.
#
#   .NET SDK 10      into ~/.dotnet, with Microsoft's own script
#
# With --libraries also what libraries.sh needs, on a Mac with Homebrew:
#
#   Rust targets     for the five systems, with rustup
#   mingw-w64        links for Windows
#   uv               runs cargo-zigbuild and zig, which link for Linux
#
# The two generators, cbindgen (the C header) and csbindgen (the low-level C#
# code), are ordinary dependencies of crates/crater-c-gen, with their versions
# in Cargo.lock. Cargo gets them by itself.
set -eu
channel=10.0
home=${DOTNET_ROOT:-$HOME/.dotnet}

if "$home/dotnet" --list-sdks 2>/dev/null | grep -q "^${channel%.*}\."; then
  echo ".NET SDK: already there, $("$home/dotnet" --version)"
else
  script=$(mktemp)
  trap 'rm -f "$script"' EXIT
  curl --fail --silent --show-error --location --retry 3 https://dot.net/v1/dotnet-install.sh --output "$script"
  bash "$script" --channel "$channel" --install-dir "$home" --no-path
  echo ".NET SDK: installed $("$home/dotnet" --version) into $home"
fi
if [ "${1:-}" = --libraries ]; then
  rustup target add aarch64-apple-darwin x86_64-apple-darwin x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu x86_64-pc-windows-gnu
  command -v uvx >/dev/null || brew install uv
  command -v x86_64-w64-mingw32-gcc >/dev/null || brew install mingw-w64
fi
echo "Add it to this shell with: export DOTNET_ROOT=$home PATH=\"$home:\$PATH\""

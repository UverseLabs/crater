#!/bin/sh
# Builds the C library, and the programs in C and C++ that use it.
# With a folder as argument it takes the library from there.
set -eu
cd "$(dirname "$0")/../../.."
folder=${1:-target/c}
[ $# -gt 0 ] || cargo build -p crater-c --profile c
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
# The example of the README runs, too.
awk '/^```c$/ { on = 1; next } /^```$/ { on = 0 } on' crates/crater-c/README.md > "$out/readme.c"
warnings="-Wall -Wextra -Werror -pedantic"
for language in "c++ -std=c++11 -pthread cut.cpp" "cc -std=c99 header.c" "cc -std=c99 $out/readme.c"; do
  set -- $language
  tool=$1
  shift
  for last; do :; done
  flags=$(echo "$*" | sed "s| $last||")
  case $last in /*) ;; *) last=crates/crater-c/tests/$last ;; esac
  # shellcheck disable=SC2086
  $tool $flags $warnings -Icrates/crater-c/include "$last" \
    -L"$folder" -lcrater_c -Wl,-rpath,"$PWD/$folder" -o "$out/program"
  "$out/program"
done

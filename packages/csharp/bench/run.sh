#!/bin/sh
# How long some operations take in plain Rust and in C#, on this computer.
set -e
cd "$(dirname "$0")/../../.."
cargo build -q -p crater-c --profile c --lib --example plain
(cd packages/csharp/bench && dotnet build -v quiet -c Release -o "$PWD/../../../target/csharp-bench")
target/c/examples/plain > target/plain.txt
dotnet target/csharp-bench/Bench.dll > target/csharp.txt
echo "operation triangles rust-ms csharp-ms difference"
paste -d ' ' target/plain.txt target/csharp.txt |
    awk '{ printf "%-13s %7d %10.4f %10.4f %+7.1f%%\n", $1, $2, $3, $6, ($6 / $3 - 1) * 100 }'

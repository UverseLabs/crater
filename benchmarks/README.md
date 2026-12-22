# Benchmarks

Measure Crater on your machine. You need [Rust](https://rustup.rs) and Node 22 or
newer.

```sh
node benchmarks/run.mjs                        # every operation, Small and Medium
node benchmarks/run.mjs --scale huge,giant     # larger meshes, several GB of memory
node benchmarks/run.mjs --only boolean,hull    # only these operations
node benchmarks/run.mjs --list                 # what there is to measure
```

The script builds the runner, measures one operation at a time and writes a table
to `benchmarks/results/<date>-<system>/summary.md`, next to one JSON file per row
with every sample. `benchmarks/results` is ignored by Git.

Close other programs first. Compare two versions only on the same machine with the
same options.

## What is here

| Path | Contents |
| --- | --- |
| `run.mjs` | The script above |
| `reports` | The tables behind the figures on the website, with how each was measured. Notes from the time of the measurement; the raw runs they name are not in Git |
| `adapters` | Small C++ programs that run the same work in Manifold, MeshLib and Trueform |
| `fixtures`, `assets` | Test meshes. [Licences](assets/README.md) |
| `*.json` | Workloads: which meshes, sizes and options a row uses |
| `scripts` | Checks for results, and runners for single comparisons |

[How we benchmark](../docs/benchmarking.md) has the rules a comparison must meet.

Found a mesh where Crater is slower?
[Send us the case](https://github.com/UverseLabs/crater/issues/new?template=benchmark.yml).

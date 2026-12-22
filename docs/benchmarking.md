# Benchmarking

How the figures on [crater.uverse.dev](https://crater.uverse.dev/#compare) are
measured, and what a comparison has to meet before it is listed.

## Rules

- Release builds with pinned versions of every library.
- The same meshes on the same machine. Every library runs natively in C++ or
  Rust, never through a slower binding.
- Loading a mesh and building its search structures is timed apart from the
  operation. Where a row uses a prepared mesh, that holds for every library in it.
- The table shows the median of repeated calls. The runner also records p95, p99
  and the spread.
- Results are checked. A wrong or incomplete result is a failure, however fast.
- Comparisons use calls that return the same thing. If a library has no such
  call, the row says so and doesn't count.
- GPU times end when the device has finished, not when the work was submitted.

## Sizes

| Name | Triangles going in |
| --- | ---: |
| Small | about 1 thousand to 10 thousand |
| Medium | about 50 thousand to 250 thousand |
| Huge | about 500 thousand to 2 million |
| Giant | from about 2.5 million |

The exact size is in each table.

## Measure it yourself

```sh
node benchmarks/run.mjs
```

See [benchmarks](../benchmarks/README.md) for the options. When you change
performance, include the numbers before and after, measured with the same options
on the same machine.

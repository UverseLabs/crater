# Native immutable-operation sampling

The Trueform, MeshLib and Manifold `*_nonboolean_adapter` executables accept
optional trailing `--samples N` and `--warmup N` arguments, in either order.
Existing positional arguments, including optional query/output paths and `-`
placeholders, must come before these options. Each option may appear only once.

- `--samples`: 1 through 1,000,000 measured calls after the one-shot; default 11.
- `--warmup`: 0 through 1,000,000 discarded, validated calls between the
  one-shot and measured distribution.
- Counts received in native `argv` must contain ASCII decimal digits only. Signs, spaces, fractions, exponents,
  missing values, unknown options and out-of-range counts fail before input I/O.
- Without `--warmup`, historical behavior is retained: Trueform 0, MeshLib 1,
  Manifold 1 for matrix operations and 0 for legacy operations.

Windows' narrow C++ entry point may perform code-page best-fit conversion before
the parser receives arguments (for example, full-width digits can become ASCII
digits). The parser does not establish strict Unicode rejection at the original
shell boundary. Use ASCII arguments in recorded benchmark commands.

For a new matched 10,000-tick comparison, explicitly pass the same settings to
each competitor and the BoolCompute harness, for example:

```text
trueform_nonboolean_adapter surface_area small input.obj 16 - tf.bcv --samples 10000 --warmup 20
meshlib_nonboolean_adapter area_and_volume small input.obj 16 - ml.bcv --samples 10000 --warmup 20
manifold_nonboolean_adapter surface_area small input.obj 16 mf.bcv --samples 10000 --warmup 20
```

These illustrate argument placement only: area alone and area-plus-volume are
different contracts and must not be compared as equivalent performance rows.
All existing workload identity environment variables and output certification
requirements still apply. A new sample count does not make a fixture certified.

The first operation remains a separately reported one-shot, not a process-start
or end-to-end loading measurement. Validation and input preparation stay outside
operation timing. Each discarded warmup is validated but excluded from both
`warm_samples_ms` and `numeric_output_samples`; numeric evidence contains the
one-shot plus measured calls only. `untimed_warmup_count`, `warm_sample_count`
and `validation.samples_checked` report the actual counts. No results are
substituted from an exact-result cache.

All three adapters derive median, p95, p99 and MAD with nearest-rank statistics
(`ceil(N * p) - 1`, clamped to the sample range). Manifold previously used
`ceil((N - 1) * p)` and the upper median for MAD. Its historical 11-sample
statistics are unchanged; even-sized distributions now match BoolCompute,
Trueform, MeshLib and the matrix assembler. Old artifacts are not rewritten.

These are repeated immutable-operation calls, including prepared query lanes.
They are **not** moving Boolean poses and do not replace the separate moving
Boolean or `BCREFIT1` campaign. Run timing processes serially, with no concurrent
builds, tests, profiles or input generation. Retain raw samples, exact executable
and input identities, output sidecars and independent certification before
promoting performance claims.

## Versioned long-run publication

The schema-2 matrix protocol now supports
explicit long-run timing and certificate counts. Historical schema-1 manifests
still require eleven measured calls. Use the new tracked long-run manifest
variant consistently across producers, certifier and assembler; do not relabel
a long run as an eleven-sample manifest or truncate its evidence. Completing the
full hardware campaign remains separate from enabling this publication path.

## Validation record (2026-09-06)

All three Release adapters built successfully with MSVC 19.51 on the current
Windows Ryzen 9 7950X host, at adapter source `9e72f5f-dirty` plus this change.
The main executor alone built and ran
`benchmarks/scripts/test-nonboolean-sampling.mjs`; source-only agent preparation
did not execute native work. No builds or other benchmark jobs overlapped tests.

The final suite reports **137 passing tests, zero failures/skips** (133 leaf
checks plus four grouping tests). Coverage includes historical defaults,
1/2/3/11/10,000 measured calls, 0/2 discarded warmups, both flag orders, omitted
optional positional arguments, malformed counts, duplicate/unknown options,
and inclusive upper parser bounds checked without executing a million calls.
It recomputes statistics, checks exact scalar values and one-shot/sample counts,
and validates physical/semantic BCV hashes plus analytic normals or hull points
on a tiny closed cube. Geometric-output checks repeat across fresh processes.
Legacy Manifold's default zero warmup is separately exercised.

Initial test failures were incorrect Manifold hash-field assumptions and the
Windows pre-parser Unicode conversion described above. The final tests use the
actual declared sidecar fields and explicitly diagnose that conversion; they
do not claim strict rejection of the original full-width Unicode arguments.

Test executable SHA-256 identities:

| Adapter | SHA-256 |
| --- | --- |
| Trueform | `e34b111fecf73482128b0dd6b0bec82870e1f695c0e1136d803bcf275784bde1` |
| MeshLib | `683dd120915d84afc58262d693baf66148a1484599dbd58830201e7990e46226` |
| Manifold | `1bcdb1ebfe393548d96f3de92d02738f0c74fc72c4c4d1322c123780126a44a3` |

Run with already-built native adapters and their dependencies on `PATH`:

```text
node benchmarks/scripts/test-nonboolean-sampling.mjs --trueform PATH/trueform_nonboolean_adapter.exe --meshlib PATH/meshlib_nonboolean_adapter.exe --manifold PATH/manifold_nonboolean_adapter.exe
```

The suite does not build dependencies or publish timings. Its synthetic cube,
single-worker execution and analytic checks do not substitute for the full
procedural/custom-fixture campaign or independent cross-library certification.
No CPU/GPU runtime optimization, matrix speedup increment or deployment is
claimed from this harness change.

# Grouped OBJ import with prefix resumption

Native x86-64 source `e77a9635` builds on the published `b6377599` importer. It checks plain face rows in 16-byte blocks and resumes the original scalar preflight at the first unverified row. The integer and float parsers, relative-index resolution, geometry validation, working-set checks, provenance and topology calculation run as before. Other architectures follow the original scalar preflight. The initial implementation restarted the scan after a late directive. Its source, full-file drivers, standard fixture hashes and independent measurements are in the adjacent first-trial packet.

The corrected implementation finished faster than the released importer in both orders of every size, including the Lion scene. Against Trueform, Crater finished faster in both orders on Huge ×1, Huge ×10, Giant ×1 and Lion ×1. Giant ×10 and Lion ×10 changed order. Trueform remained faster in each order on Small and Medium.

## Complete file calls

| Fixture | Copies | Released ms | Prefix ms | Trueform ms | Relative decrease | Prefix minus released ms, each order |
|---|---:|---:|---:|---:|---:|---:|
| Small | 1 | 0.263 | 0.222 | 0.128 | 15.6% | -0.043 / -0.036 |
| Small | 10 | 2.518 | 2.284 | 1.308 | 9.3% | -0.368 / -0.221 |
| Medium | 1 | 7.959 | 6.045 | 3.086 | 24.0% | -2.483 / -1.668 |
| Medium | 10 | 75.643 | 61.824 | 32.335 | 18.3% | -8.304 / -19.691 |
| Huge | 1 | 65.836 | 45.910 | 58.668 | 30.3% | -22.260 / -15.404 |
| Huge | 10 | 746.671 | 514.085 | 586.448 | 31.1% | -330.881 / -177.984 |
| Giant | 1 | 342.658 | 260.533 | 306.850 | 24.0% | -56.578 / -118.610 |
| Giant | 10 | 3944.087 | 2947.903 | 3050.614 | 25.3% | -1423.597 / -1064.812 |
| Lion | 1 | 45.193 | 33.512 | 36.332 | 25.8% | -9.055 / -17.737 |
| Lion | 10 | 381.252 | 349.670 | 341.352 | 8.3% | -44.063 / -28.484 |

Each cell is a lower median of all warm samples in two fresh process orders. Both orders timed filesystem reads and returned complete meshes. Crater additionally builds its source mappings, material/warning metadata and topology report. Trueform 0.9.17 returns indexed geometry through its fixed-triangle OBJ API. Both use mimalloc and 16 configured threads. The OS filesystem cache remained enabled. Each measured series followed at least three warmups and 500 ms of warmup time. First-call values are reported for each process in summary.json. A batch of ten opens and imports the file ten times and retains all ten meshes until timing ends. Geometry summaries are computed afterward.

Lion is the repository's CC0 static sculpture conversion at `benchmarks/fixtures/custom-lion-static/input.obj`. Its 176,331 positions and 300,000 faces retain the original open connectivity, node transforms and indexing of the conversion. The remaining four size tiers are the common saved position-only files used by the previous import comparisons. Each pair of Crater runtimes agreed on the post-clock counts and geometric checksums. The JSON retains maximum numerical differences from Trueform as well as first, median, p95, p99 where sample count allowed, maximum and sample counts.

## Grouped preflight and general input controls

| Fixture | Released preflight ms | Original delimiter trial ms | Prefix-resuming preflight ms |
|---|---:|---:|---:|
| Small | 0.039 | 0.010 | 0.018 |
| Medium | 1.789 | 0.634 | 0.600 |
| Huge | 30.973 | 11.152 | 10.524 |
| Giant | 165.763 | 53.943 | 54.057 |

These stage medians come from a separate instrumented hold. The adjacent first-trial record also separates actual file-read time, position parsing, face decoding, provenance construction and the topology sort. The paid tables use the uninstrumented binaries.

| Input | Released ms by order | Original trial ms by order | Prefix ms by order |
|---|---:|---:|---:|
| permuted | 9.136 / 9.446 | 7.553 / 7.523 | 7.984 / 7.666 |
| disconnected | 9.378 / 9.423 | 8.404 / 5.102 | 7.768 / 8.228 |
| fan | 9.374 / 9.330 | 7.706 / 7.440 | 7.835 / 4.857 |
| late-material | 14.877 / 12.756 | 17.215 / 11.903 | 14.954 / 15.047 |
| uv | 29.624 / 29.940 | 31.669 / 30.339 | 29.597 / 29.833 |

The late-material file contains 30,392 plain face rows before the directive. The prefix count allows the ordinary reader to resume from that directive. The UV file enters the general reader before the grouped face recognizer. The directed comparisons include unchanged paths as controls for host variability.

In the first two late-material comparisons the prefix took 14.95 versus 14.88 ms and 15.05 versus 12.76 ms for the published path. A follow-up ran all six possible orders of the released, original-trial and prefix binaries. The prefix was faster than the released importer in 5 of six groups, with a median paired reduction of 0.880 ms (5.4%). It also beat the original delimiter trial in 5 groups. The UV control uses the general reader. Its median paired difference was +0.522 ms (+1.6%), with the order changing the result. Individual process medians and CPU utilization are in fallback-summary.json. The mixed general-input controls warrant a speed claim limited to the measured grouped layouts.

## Output verification

The same-source comparison covered 30 files and 193,127,748 serialized bytes per revision, including 6 typed errors with their line numbers and messages. The remaining complete outputs matched coordinate and channel bits, ordered triangles, materials, every corner/vertex/face provenance entry, warnings, returned counts and topology including signed-volume bits. The corresponding manifests retain individual source hashes, both output hashes and output lengths. A focused three-way check compared the current bytes to both the published importer and the previous experiment's independently generated receipt.

The native mesh I/O suite passed 34 cases with one ignored. A direct differential classifier check exercised 96,768 combinations of complete, partial and rejected face prefixes plus 32 fully recognized controls. The release wasm32 wrapper built from the same source. Its Node binding matched the grouped/general outputs on Small and Medium, signed zero, relative indices and four returned error messages. The SSE2 recognizer runs only on native x86-64.

Run `python verify_prefix.py` and `python verify_fallback.py` in this folder to reproduce the reported statistics and geometry comparisons.

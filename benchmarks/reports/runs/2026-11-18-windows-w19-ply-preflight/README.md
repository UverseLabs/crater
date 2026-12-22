# PLY import working-memory preflight

CPU-only native file imports on AMD Ryzen 9 7950X 16-Core Processor, Windows. The baseline is the public crate tree at `f4a9299e`. Candidate `42bfd5b7` reuses the existing full-triangle working-byte check when it covers the current prefix of faces. Both use the original property parser, PLY triangulation, validation, mesh storage and import reporting.

For a prefix containing P faces and T output triangles, its corner count is T + 2P. If the header declares F faces and the standard reservation preflight admits F triangles and 3F corners, any prefix with T ≤ F satisfies both checked bounds. Larger prefixes and low-budget inputs continue through the original per-face check.

## Native file results

Each process opens the same binary little-endian PLY file for every copy. The timed section includes reading, constructing the mesh and producing the usual host return value. The harness retains all copies until the clock stops. The Crater result includes its normal provenance and topology report. MeshLib 3.2.0.29 uses its ordinary file importer. Both return CPU data. MeshLib is the available native PLY competitor in the comparison inventory. See the binary PLY coverage record for the supplier APIs and comparison scope.

Each size and copy count has two reciprocal Crater orderings with MeshLib between them. A first call in each fresh process precedes at least two warmups spanning 400 ms. The samples use a primed filesystem cache. The table pools both orders with nearest-rank medians. A ratio greater than one favors the candidate. First-call, order-specific, p95 and maximum measurements are in summary.json. It includes p99 for at least 500 samples.

The recorded host busy rate ranged from 68.6% to 92.2% across the holds. The measurements describe this shared workstation. Crater had `RAYON_NUM_THREADS=32` and MeshLib used its default oneTBB scheduler.

| Size | Copies | Faces per copy | Public ms | Candidate ms | MeshLib ms | Public / candidate | MeshLib / candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small | 1 | 960 | 0.182 | 0.160 | 0.218 | 1.14× | 1.36× |
| Small | 10 | 960 | 1.766 | 1.778 | 2.196 | 0.99× | 1.24× |
| Medium | 1 | 30,400 | 5.743 | 5.346 | 2.415 | 1.07× | 0.45× |
| Medium | 10 | 30,400 | 55.175 | 52.426 | 22.095 | 1.05× | 0.42× |
| Huge | 1 | 523,264 | 77.475 | 68.453 | 29.018 | 1.13× | 0.42× |
| Huge | 10 | 523,264 | 729.965 | 709.077 | 303.707 | 1.03× | 0.43× |
| Giant | 1 | 2,651,904 | 390.203 | 348.922 | 129.773 | 1.12× | 0.37× |
| Giant | 10 | 2,651,904 | 3563.115 | 3343.775 | 1416.434 | 1.07× | 0.42× |

The candidate had a lower pooled median than public Crater in 7 of eight cells and a lower median in 13 of 16 individual visits.

The original-to-candidate measurements with equal or longer medians were Small ×10, visit 2 (1.444 → 1.709 ms), Medium ×10, visit 2 (49.411 → 50.249 ms), Huge ×1, visit 1 (80.298 → 80.392 ms).

The candidate produced a lower pooled median than MeshLib for Small ×1, Small ×10.

## Validation

The retained native role outputs agree on the full ordered geometry digest for every copy at every size. The normal native differential compares each mesh channel bitwise, every provenance vector and report field, and both debug and display forms of every returned error. It includes the four canonical files, 16,404 generated format and limit cases, and 25,488 additional mixed polygon and working-budget cases across ASCII and both binary byte orders. The repository mesh I/O suite passed in native and WebGPU-default configurations. An independent comparison of 5,872 public import and re-export calls reproduced both formats and complete reported errors.

The core and wrapper Wasm products were built together with the same Cargo invocation as the reference release. Node replay compared the public import result and its errors on 5,772 distinct inputs plus Small, Medium and Huge canonical files.

To recompute the figures and verify the recorded identities, run `python verify.py` in this directory. samples.zip contains individual raw timings, the runner, the corpus generators, the public checks and compiler identity records.

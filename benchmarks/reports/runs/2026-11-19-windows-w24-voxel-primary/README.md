# Voxel downsampling on the released native library

## Complete prepared operations (2026-11-19)

Warm milliseconds for one input cloud on the Windows RTX 4090 host. Each row uses the original W15 runner, clocks, role order and estimator.

| Input | CPU | GPU to CPU | GPU resident | MeshLib | Structured readback |
|---|---:|---:|---:|---:|---:|
| Small x1 | 0.0131 | 0.2421 | 0.25125 | 0.0134 | 0.239 |
| Medium x1 | 0.5095 | 0.53665 | 0.4689 | 0.2378 | 0.6031 |

The original `06097e14` Crater driver links to the stock `71ded73e` release Cargo library, with panic abort, ThinLTO, one codegen unit, mimalloc and the driver's 16 Rayon workers. It warms each physical or native lane for three calls and at least 300 ms, then records two opposite lane orders with 600 warm observations each. The CPU, flat GPU readback, fenced resident and structured GPU readback cells use the mean of the two round medians. MeshLib 3.2.0.29 runs before and after the Crater process, with up to 3,000 calls and 1,500 ms per bracket. Its column uses the pooled nearest-rank median. First calls and both round summaries are in the download.

Crater returns exact centroid positions, cell membership and source maps on a world-origin grid. The GPU returns resident point groups, including source indices and centroid positions. The flat readback returns those same groups to the host. The additional structured readback also reconstructs the public sample records. MeshLib's native pointGridSampling selects original indices on a bounds-relative grid. Its selected indices match the original W15 output byte for byte. All four original Crater lanes ran on the same generated geometry as the on-disk peer fixture. An untimed readback checked every output cell, position and source group against the native result. The native outputs under all three representative policies match the archived field-by-field baseline byte for byte.

The ten-second host CPU readings before timing were 71.6%, 69.8%, 74.3%, 81.7%. The two MeshLib brackets supplied 6000 warm Small and 6000 warm Medium observations in total.

Complete measurements and both order medians · Frozen actors, toolchain, timings, field and selection bytes · Portable verification

Reproduce the original reducer and independent field, peer and clock checks with `python verify.py` from this directory. The native archive SHA-256 is `3aaa1e0d49961ce08bf370a2959098f5bfe2f177391fb24852563df9cdb5866b`. The raw packet SHA-256 is `512f5195c2a94ab2251475cd245ff64a5e3a1ede53c85941ca67dfc28d803b5b`.

# Native UV sphere completion

The sphere builder validates every emitted position component by comparing the maximum sign-cleared float bit pattern with positive infinity. A failing check calls the original public validator, preserving the first invalid index. For a passing check, the generator establishes the index range when emitting each cap and triangle band. It stores the resulting mesh with the original eager content identity. The optimization applies to native spheres with at least 4,096 interior vertices.

## Matched CPU endpoints

Each endpoint allocated and retained one or ten complete indexed spheres. Both Crater constructors produced a fingerprint within the timed interval. The bare Trueform constructor produced an equal triangle count. Every cell used both process orders, with three or more warmups over at least 500 ms. Measurements include all ordinary CPU work. The two GPU lanes have no dedicated implementation.

| Size | Copies | cpu-only rows ms | cpu-only completion trial ms | cpu-only Trueform ms | gpu-only | gpu-cpu |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Small | 1 | 0.0038 | 0.0044 | 0.0089 | Unavailable | Unavailable |
| Medium | 1 | 0.096 | 0.0737 | 0.2092 | Unavailable | Unavailable |
| Huge | 1 | 1.8344 | 1.2815 | 2.9631 | Unavailable | Unavailable |
| Giant | 1 | 10.9109 | 7.8622 | 2.3281 | Unavailable | Unavailable |
| Small | 10 | 0.048 | 0.0471 | 0.0847 | Unavailable | Unavailable |
| Medium | 10 | 1.0215 | 0.6061 | 2.0598 | Unavailable | Unavailable |
| Huge | 10 | 15.6347 | 15.6334 | 31.8777 | Unavailable | Unavailable |
| Giant | 10 | 102.6037 | 68.4007 | 32.3621 | Unavailable | Unavailable |

Giant with 1 copies went from 10.9109 to 7.8622 ms (-27.9417%). Trueform took 2.3281 ms.

Giant with 10 copies went from 102.6037 to 68.4007 ms (-33.335%). Trueform took 32.3621 ms.

Start-of-hold CPU utilization ranged from 67.4316% to 73.5158%.

The direction of the candidate-to-rows timing difference reversed when the process order changed for small x1, huge x1, huge x10.

## Profiling and verification

A staged copy of the preceding native generator, linked to its actual public mesh constructor, spent 2.0332 ms filling Giant vertices, 3.5228 ms filling triangles, 6.1311 ms in validation, eager fingerprinting and final storage, and 0.0002 ms obtaining the populated fingerprint. The complete unmodified public constructor in that hold took 12.0009 ms.

For 192 native inputs at 1, 2, 7 and 32 workers, the public geometry bits, triangle order, topology invariants, signed volume, area, fingerprint and typed outcomes matched. The real Wasm core passed 1,236 ordinary cases and 20 materialized sphere, cylinder and plane fixture/channel checks. The public JavaScript binding also matched the reference position, index and provenance attributes and nonfinite-radius message. A transparent counting allocator recorded identical ordinary request layouts, geometry fingerprints and errors for 40 inputs at normal process capacity. Both native generator test modes and the complete native library suite passed.

A separate measurement on identical Giant payloads measured the first complete public fingerprint at 2.1997 ms and the preceding scalar vertex/index validation scan at 2.4537 ms. These stages were profiled separately at 82.959% host CPU use.

The independently verified pooled Small one-sphere time moved from 0.0038 to 0.0044 ms. Both runs use the scalar constructor below the threshold. The Huge ten-sphere result was effectively flat at 15.63465 and 15.63345 ms. The proof archive includes individual process medians and all recorded sample times.

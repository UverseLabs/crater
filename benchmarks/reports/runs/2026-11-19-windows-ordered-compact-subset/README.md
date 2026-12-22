# Compact triangle subsets with strictly ordered IDs

On the shared Windows host, three native CPU batches had a lower warm median than both the previous Crater and the fastest tested peer in both process orders. Huge ×10 improved from 10.690 to 8.690 ms, Giant ×1 from 3.899 to 3.809 ms, and Giant ×10 from 48.344 to 44.974 ms. Each value is the nearest-rank median over the two orders. The Giant ×10 advantage over previous Crater was only 0.4% in the first order. These are observations on this host and workload.

| Fixture | Copies | Warm samples per actor, pooled | Previous Crater ms | Candidate Crater ms | Trueform ms | MeshLib ms | Previous / candidate | Fastest peer / candidate | Interpretation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Small | 1 | 602 | 0.0026 | 0.0018 | 0.0111 | 0.0815 | 1.444× | 6.167× | Unchanged path |
| Small | 10 | 602 | 0.0168 | 0.0267 | 0.1155 | 0.8475 | 0.629× | 4.326× | Unchanged path |
| Medium | 1 | 602 | 0.0490 | 0.0522 | 0.1500 | 1.0001 | 0.939× | 2.874× | Unchanged path |
| Medium | 10 | 602 | 0.5551 | 0.5159 | 1.6729 | 9.7634 | 1.076× | 3.243× | Unchanged path |
| Huge | 1 | 54 | 0.6493 | 0.6660 | 0.6802 | 19.2205 | 0.975× | 1.021× | Old/new ordering reversed |
| Huge | 10 | 18 | 10.6895 | 8.6898 | 10.4892 | 165.2708 | 1.230× | 1.207× | Lower in both orders |
| Giant | 1 | 54 | 3.8994 | 3.8092 | 5.2804 | 127.6175 | 1.024× | 1.386× | Lower in both orders |
| Giant | 10 | 18 | 48.3438 | 44.9735 | 60.9554 | 1532.4845 | 1.075× | 1.355× | Lower in both orders |

## What was measured

The native Rust `extract_unique_mesh_triangles` call uses compact vertex indexing and descending triangle IDs starting at the last source face and stepping by four. Candidate `107ec478` retains the scratch reservation and skips inverse-map traffic after establishing that the IDs are strictly ordered. The previous Crater was `b9597fea`. The comparison used 16 Rayon workers. The changed path requires at least 65,536 input vertices and multiple native workers. Small has 482 vertices, Medium 15,202, Huge 261,634 and Giant 1,325,954. Wasm uses the serial implementation. No device timing is included.

The eight fixture/batch combinations ran twice, reversing all four actors in separate shared-host FIFO holds. Every actor prepared one or ten independently owned input meshes outside the timer. Each sample included complete extraction and retained all returned meshes until the clock stopped. Ten copies means ten calls on the same fixture geometry. The Crater output includes direct vertex and triangle maps. Trueform 0.9.17 uses 16 TBB workers and returns a reindexed mesh. MeshLib 3.2.0.29 uses its default runtime pool and returns a mesh cloned from a region bitset. Their common comparison covers compact, oriented geometry. First calls, the warm distributions and medians by order accompany the table. The p95 and p99 of an 18-sample pool both equal its maximum. [Distributions](summary.json) · Actor sources and raw records

## Published CPU row and process-order comparisons

The public comparison row `meshopssubset` describes `extract_unique_mesh_triangles`, compact indexing, descending every-fourth IDs and positions and triangles for the same four input vertex counts. The historical CPU screen selects its `unique` arm with `MESH_OPS_SCREEN_CHANNELS=positions`. The ordinary driver in this packet calls that same public API. The interactive preserve-index subset example uses a separate API path. GPU-to-host and resident GPU measurements retain their original source and dates.

| Fixture and copies | Forward previous / candidate / Trueform / MeshLib (ms) | Reverse previous / candidate / Trueform / MeshLib (ms) |
|---|---:|---:|
| Small ×1 | 0.0027 / 0.0017 / 0.0110 / 0.0797 | 0.0017 / 0.0027 / 0.0112 / 0.0837 |
| Small ×10 | 0.0170 / 0.0171 / 0.1209 / 0.7848 | 0.0167 / 0.0269 / 0.1140 / 0.8827 |
| Medium ×1 | 0.0490 / 0.0765 / 0.1386 / 0.9703 | 0.0490 / 0.0480 / 0.1569 / 1.0485 |
| Medium ×10 | 0.7509 / 0.4993 / 1.6518 / 10.1745 | 0.5018 / 0.7751 / 1.7140 / 9.4517 |
| Huge ×1 | 0.6847 / 0.6693 / 0.6927 / 20.6584 | 0.6036 / 0.6660 / 0.6663 / 17.5687 |
| Huge ×10 | 10.2099 / 9.4726 / 12.5145 / 163.0389 | 13.1333 / 8.2752 / 9.8965 / 166.4585 |
| Giant ×1 | 3.9737 / 3.9217 / 5.6189 / 124.6677 | 3.7930 / 3.7203 / 4.9876 / 129.8639 |
| Giant ×10 | 45.7893 / 45.6006 / 55.0184 / 1534.6134 | 49.7542 / 43.6531 / 66.0290 / 1532.4845 |

The candidate's warm median was numerically below both peer medians in all eight cells in both visits. Huge ×1 had 0.6693 ms against Trueform's 0.6927 ms in the forward order, and 0.6660 ms against 0.6663 ms in reverse. The 0.0003 ms reverse margin is effectively a tie on this shared host. Previous Crater's medians were 0.6847 and 0.6036 ms respectively, so this row does not support a gain over the predecessor. The four Small and Medium cells use unchanged code, leaving Huge ×10 and the two Giant cells as the only measured reciprocal gains attributable to the changed native path.

## Output checks

An independent reference reconstructed selected faces in input selection order, compacted vertices in source order and rebuilt all four direct maps. Its serialized positions, triangles, absent-channel and material flags and remaps matched the SHA-256 of each complete timed Crater batch in both orders. The Giant ×10 comparison covered 477,297,480 bytes per Crater revision and order. Trueform's checked mesh exactly matched the reference triangle and coordinate array order. MeshLib's indexing may differ. The geometry verifier compares coordinate-bit multisets and all oriented triangles, permitting a cyclic rotation of the three coordinates within each face. Reference reconstruction · Expected outputs

The timed peer actors exported the first retained mesh. An additional untimed replay used the same extraction code and checked all ten returned meshes against their first one, including the original coordinate bits and triangle indices. Across four sizes and two peer libraries all 80 returned meshes passed. Each replay's first mesh had the same SHA-256 as the corresponding timed export. The archive includes timed and verification actor source, build commands, binary identities and MeshLib's release-archive check.

On attributed meshes the previous and candidate API calls also returned identical ordered geometry, all four attribute channels, face materials, remaps and error records. The audit compared 52 Small and 112 Huge selections/limit combinations at each of 1, 2, 7 and 32 workers, or 656 paired results. Cases include ascending and descending selections, adjacent swaps, repeated and invalid IDs at the 4,096 comparison and 16,384 work boundaries, and mixed-error precedence. The ordinary subset and concatenate integration suite passed its 13 enabled tests at each worker count and on the WebGPU-default limits configuration at 16 workers. Its manual performance test remained ignored.

Run `python -B verify.py` in this directory to reduce the recorded observations and check the identities. Supply `--fixtures DIRECTORY` to reconstruct all expected arrays directly from the four original SFP1 files. The archive and summary contain no third-party libraries.

The combined release replay matched the shipping output on native and scalar Wasm. Complete public API and website results

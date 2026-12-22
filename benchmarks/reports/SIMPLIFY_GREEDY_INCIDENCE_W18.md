# Ordered greedy simplification on the deformed sphere

This development screen compares the shipped default from `2fde6be9` with `35190292`. Both use edge-constrained QEM placement and return the complete host mesh and provenance report. The source change merges the retired vertex's sorted face list into the surviving vertex's list once per accepted collapse. The original loops repeatedly searched and shifted those lists for individual remapped faces.

## Native CPU comparison

Each row averages the two per-process warm medians at each revision. The order column gives the revision sequence, with A for the shipped source and B for the changed source. The apply columns come from separate calls with phase instrumentation. Each complete instrumented result matched the uninstrumented result by digest. Tests used eight Rayon workers. The host was shared, and the raw receipts record CPU load and memory headroom.

| Input | Order | Shipped, ms | Changed, ms | Shipped apply, ms | Changed apply, ms |
|---|---|---:|---:|---:|---:|
| Huge | ABBA | 482.69 | 470.78 | 73.57 | 63.22 |
| Huge | BAAB | 503.86 | 449.66 | 82.22 | 57.48 |
| Giant | BAAB | 2,708.17 | 2,498.88 | 414.70 | 315.39 |

On Giant the source contains 2,651,904 faces. Both revisions returned 1,325,952 faces, accepted 662,976 collapses, attempted 663,017 current candidates and rejected 3,291,121 stale candidates. In the last changed process, heap pops and lookahead batch filling took 691 ms, validation took 697 ms and face updates took 322 ms. The entire operation includes the indexed output and its detailed source-to-output maps.

The first two reciprocal two-process screens also covered a Small sphere, Medium sphere, Medium open grid and Medium chain. Initial Huge medians changed sign between orders, −12.61% and +9.95%. Small and chain pooled medians rose 1.55% and 0.36% on this host. Results support a Giant incidence-update saving. These small and shared-host samples do not establish a universal throughput gain.

## GPU-seeded host call

The existing `simplify-gpu-screen` harness used an eight-thread outer worker pool even for one mesh. This disables the root-thread lookahead used in the native CPU measurements above. Both orders used the same GPU-assisted API and compared the complete resulting host mesh and report with the CPU reference. Medians are nearest rank over two warm Giant samples and three warm Huge samples per process. Relative comparisons apply within each row.

| Order | Input | Shipped, ms | Changed, ms |
|---|---|---:|---:|
| AB | Huge | 1,085.10 | 972.20 |
| BA | Huge | 1,031.20 | 1,016.30 |
| AB | Giant | 5,244.50 | 5,231.70 |
| BA | Giant | 6,559.70 | 5,981.20 |

## Geometry and release evidence

The two builds passed 19 enabled public integration cases and produced identical complete-result digests on eight extra attributed cases at one and eight workers. Those cases cover both public strategies, interpolation and representative attributes, optional compaction, reordered source faces, unused vertices and material assignments. The 24-process native screen compared mesh and report SHA-256 for all six workloads, including the closed sphere and open fixtures. Build artifacts used Rust 1.93.0, optimization level 3, thin LTO, a single codegen unit and the same dependencies and allocator. The private screen did not change a public default.

The archived Giant quality screen for the shipped placement measured a symmetric vertex-and-centroid sampled distance of 0.0000281288 and source-to-output RMS of 0.00000547043. Trueform 0.9.17 parallel decimation on the same target measured 0.0000207444 and 0.00000322686, respectively. The two libraries choose different collapses. The GPU seed produces quadrics and initial edge costs. Returning a simplified mesh requires the host collapse loop.

[Build identities, CPU hashes and compressed raw process receipts](runs/2026-11-18-windows-w18-simplification-incidence)

## Matched Giant comparison with Trueform

The first direct Giant block used all three builds against the same SFP1 arrays and half-face target. Both libraries held every independently returned native output until timing stopped. Input conversion, output hashing and quality checks were measured outside the operation. Crater ran the default edge-constrained ordered greedy operation from the calling thread with a 16-worker Rayon pool. Trueform ran its parallel decimator with a 16-worker TBB limit. Each column below contains a single observation, under shared-host load.

| Complete native host output | First call, ms | Next call, ms |
|---|---:|---:|
| Crater incidence change `35190292` | 2,668.33 | 2,335.07 |
| Crater incidence and lookahead reuse `3053efe3` | 2,480.90 | 2,329.77 |
| Trueform 0.9.17 parallel | 1,313.73 | 929.92 |

The second Crater change reuses the validated plan's sorted vertex list when recording which vertices a prediction read. The 5.30 ms difference between the two Crater second calls is small beside variation between runs. The incidence change took 2.51 times the Trueform second-call time.

All three results had 662,978 referenced vertices and 1,325,952 faces. Both Crater builds had identical ordered geometry and complete report digests. The two Trueform operations returned distinct indexed-geometry hashes. The following quality values refer specifically to the first output saved by each library. Both were closed with zero boundary edges, non-manifold edges, orientation conflicts, degenerate faces and unreferenced vertices. Valence is incident triangle count on the verified closed manifold.

| First output | Symmetric sampled max | Source-to-output RMS | Relative volume change | Valence p95 / max |
|---|---:|---:|---:|---:|
| Crater incidence | 0.0000281288 | 0.00000547043 | −0.00000138549 | 7 / 10 |
| Trueform parallel | 0.0000206707 | 0.00000322416 | −0.00000135532 | 7 / 33 |

The source pole reached valence 1,152. The quality check queried both meshes at every vertex and triangle centroid. The public Crater report includes per-source provenance and collapse records. Trueform returns its native mesh and half-edge result. No full-output GPU result is resident in this API.

[Direct native measurements, identities and the saved-output quality audit](runs/2026-11-18-windows-w18-simplification-incidence/direct)



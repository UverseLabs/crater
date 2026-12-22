# Complete host comparison for ordered greedy simplification

The source under test is the incident-face update in `35190292`. Its optional lookahead follow-on is `3053efe3`. The shipped baseline is `2fde6be9`. Every call uses one of four canonical SFP1 deformed spheres, the public default edge-constrained placement and a half-face target. The raw export hashes and sampled surface errors below identify the representative used for each quality comparison.

Each process reads the same vertices and face indices. It processes independently constructed native inputs sequentially and keeps every returned native result alive until the batch clock stops. A ×10 time covers all ten results. Crater produces the mesh plus complete provenance report. Trueform 0.9.17 returns its decimated native mesh and half-edge representation. For MeshLib 3.2.0.29 we clone each prepared native input inside the clock, call its destructive `decimateMesh` with `ShortestEdgeFirst`, and retain each mesh. MeshLib is included directly at Small and Medium. The historical matched screen identified Trueform parallel as fastest on Huge and Giant.

Crater’s CPU and GPU-assisted host calls run from the caller thread with 16 Rayon workers. Trueform uses its parallel option with a 16-worker TBB limit. MeshLib runs with its native runtime defaults. Every sphere cell uses the exact same on-disk input across libraries, including the target metadata bytes. The GPU was an NVIDIA GeForce RTX 4090. Preparation and correctness audits fall outside the operation clock. GPU host emission includes GPU seeding, the priority readback, the CPU collapse loop and complete native host output. The resident-only measurement stops at the completion fence for initial edge priorities and quadrics. It has no simplified mesh output.

## Native result times

The first-call column lists the observed range over fresh processes. It excludes native preparation. Warm median, p95 and p99 use nearest rank after removing each initial call. A high percentile on a cell with very few observations records an observed extreme and cannot estimate tail latency reliably. “Cold prepare” is the range of summed per-process native and device preparation timers, measured before the first call. Crater and Trueform exclude SFP file reading from that total. MeshLib includes it. Separate per-phase durations, all clocks, ambient loads, exact output hashes and peak resources are stored in the process receipts.

| Input | Copies | Native result | Cold prepare, ms | First call, ms | Warm median, ms | p95, ms | p99, ms | Warm n |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Small | 1 | Crater CPU | 0.03–0.04 | 1.50–1.87 | 1.37 | 1.56 | 1.69 | 30 |
| Small | 1 | Crater GPU-seeded host | 460.43–663.34 | 5.53–6.45 | 2.41 | 2.67 | 2.76 | 30 |
| Small | 1 | Trueform parallel | 0.07–0.09 | 1.68–2.01 | 0.99 | 2.20 | 3.02 | 30 |
| Small | 1 | MeshLib shortest edge | 0.73–0.75 | 0.37–0.42 | 0.39 | 0.89 | 0.90 | 30 |
| Small | 10 | Crater CPU | 0.13–0.14 | 15.57–15.83 | 14.49 | 16.26 | 16.87 | 30 |
| Small | 10 | Crater GPU-seeded host | 680.11–724.92 | 25.77–28.02 | 25.15 | 27.33 | 27.63 | 30 |
| Small | 10 | Trueform parallel | 0.30–0.60 | 16.38–25.99 | 18.91 | 38.53 | 73.97 | 30 |
| Small | 10 | MeshLib shortest edge | 2.51 | 6.70–11.28 | 3.27 | 5.40 | 6.21 | 30 |
| Medium | 1 | Crater CPU | 0.18–0.25 | 33.45–37.86 | 33.58 | 38.47 | 38.47 | 12 |
| Medium | 1 | Crater GPU-seeded host | 559.81–632.35 | 38.02–42.51 | 36.03 | 47.59 | 47.59 | 12 |
| Medium | 1 | Trueform parallel | 0.66–0.68 | 10.68–12.96 | 9.65 | 15.60 | 15.60 | 12 |
| Medium | 1 | MeshLib shortest edge | 3.29–3.46 | 10.59–12.34 | 9.89 | 13.23 | 13.23 | 12 |
| Medium | 10 | Crater CPU | 2.04–2.36 | 360.62–389.89 | 349.97 | 431.49 | 431.49 | 6 |
| Medium | 10 | Crater GPU-seeded host | 727.19–938.75 | 386.54–461.64 | 409.28 | 467.66 | 467.66 | 6 |
| Medium | 10 | Trueform parallel | 5.74–5.92 | 114.42–135.14 | 104.91 | 123.72 | 123.72 | 6 |
| Medium | 10 | MeshLib shortest edge | 16.12–17.71 | 114.99–126.54 | 118.27 | 128.26 | 128.26 | 6 |
| Huge | 1 | Crater CPU | 2.11–3.11 | 418.40–445.54 | 436.70 | 468.14 | 468.14 | 4 |
| Huge | 1 | Crater GPU-seeded host | 665.55–743.88 | 438.13–564.34 | 456.22 | 505.16 | 505.16 | 4 |
| Huge | 1 | Crater CPU with private follow-on | 3.31–3.33 | 426.25–479.64 | 421.30 | 472.82 | 472.82 | 4 |
| Huge | 1 | Trueform parallel | 5.61–9.70 | 129.88–145.51 | 112.90 | 125.48 | 125.48 | 4 |
| Huge | 10 | Crater CPU | 33.43–34.90 | 4,730.86–5,688.39 | 4,967.44 | 5,074.91 | 5,074.91 | 2 |
| Huge | 10 | Crater GPU-seeded host | 2,175.32–2,289.95 | 5,417.23–5,731.41 | 6,250.41 | 6,271.92 | 6,271.92 | 2 |
| Huge | 10 | Crater CPU with private follow-on | 31.22–31.35 | 4,544.87–4,928.21 | 4,520.71 | 4,895.03 | 4,895.03 | 2 |
| Huge | 10 | Trueform parallel | 59.68–89.83 | 1,253.15–1,590.55 | 1,532.44 | 1,626.72 | 1,626.72 | 2 |
| Giant | 1 | Crater CPU | 16.22–16.48 | 2,528.33–2,668.33 | 2,335.07 | 2,567.44 | 2,567.44 | 2 |
| Giant | 1 | Crater GPU-seeded host | 1,260.46–2,595.12 | 2,407.51–2,431.69 | 2,621.51 | 2,646.33 | 2,646.33 | 2 |
| Giant | 1 | Crater CPU with private follow-on | 12.74–15.30 | 2,304.12–2,480.90 | 2,329.77 | 2,644.30 | 2,644.30 | 2 |
| Giant | 1 | Trueform parallel | 45.23–51.03 | 1,092.93–1,313.73 | 860.43 | 929.92 | 929.92 | 2 |
| Giant | 10 | Crater CPU | 145.42–163.83 | 23,502.68–24,242.07 | 24,063.10 | 24,792.03 | 24,792.03 | 2 |
| Giant | 10 | Crater GPU-seeded host | 8,212.34–8,873.00 | 25,271.45–26,405.37 | 26,868.66 | 34,333.14 | 34,333.14 | 2 |
| Giant | 10 | Crater CPU with private follow-on | 139.93–150.88 | 23,785.54–25,477.29 | 23,507.11 | 24,686.19 | 24,686.19 | 2 |
| Giant | 10 | Trueform parallel | 426.89–518.65 | 9,152.51–11,652.86 | 9,992.63 | 11,624.48 | 11,624.48 | 6 |

## Resident seed stage

After the fence, the audit downloads and hashes every returned edge-cost buffer. The corresponding GPU-host path separately checks the final indexed mesh and complete report.

| Input | Copies | First seed, ms | Warm median, ms | p95, ms | p99, ms | Warm n |
|---|---:|---:|---:|---:|---:|---:|
| Small | 1 | 3.90–4.98 | 1.69 | 1.75 | 1.77 | 30 |
| Small | 10 | 15.66–16.66 | 15.00 | 16.10 | 16.12 | 30 |
| Medium | 1 | 10.86–15.34 | 7.81 | 7.92 | 7.92 | 12 |
| Medium | 10 | 77.53–79.18 | 76.68 | 76.92 | 76.92 | 6 |
| Huge | 1 | 31.40–31.64 | 29.04 | 29.09 | 29.09 | 4 |
| Huge | 10 | 278.52–280.10 | 273.74 | 276.81 | 276.81 | 2 |
| Giant | 1 | 97.22–118.54 | 73.50 | 73.72 | 73.72 | 2 |
| Giant | 10 | 770.88–857.48 | 732.18 | 734.44 | 734.44 | 2 |

## Giant ten simultaneously prepared assets

Each Crater hardware process kept ten independent prepared inputs alive. The host call returned a complete simplified mesh and provenance report for every input. All ten results stayed live until the timer stopped. The seed-only call retained ten GPU buffers until their completion fences, then downloaded and checked the priority arrays. Each row is one shared-lock interval on the RTX 4090 Vulkan adapter.

| Execution order | Native result | Preparation, ms | First ×10, ms | Second ×10, ms | Peak working set, GiB | Peak private, GiB | Minimum free commit, GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Trueform, Crater host, resident seed | Trueform native host | 442.47 | 9,567.22 | 9,667.55 | 2.46 | 2.51 | 18.73 |
| Trueform, Crater host, resident seed | Crater GPU-seeded host | 7,961.69 | 26,405.37 | 26,868.66 | 6.82 | 13.68 | 7.56 |
| Trueform, Crater host, resident seed | Crater resident quadrics and edge priorities | 7,566.71 | 857.48 | 734.44 | 4.17 | 13.26 | 7.57 |
| Resident seed, Crater host, Trueform | Trueform native host | 518.65 | 11,652.86 | 11,433.83 | 2.33 | 2.43 | 15.70 |
| Resident seed, Crater host, Trueform | Crater GPU-seeded host | 7,446.69 | 25,271.45 | 34,333.14 | 6.68 | 13.65 | 6.79 |
| Resident seed, Crater host, Trueform | Crater resident quadrics and edge priorities | 7,042.85 | 770.88 | 732.18 | 4.07 | 12.86 | 10.30 |

Preparation in this table covers native input construction for Trueform and device mesh/simplifier preparation for Crater. Crater records SFP conversion and device startup separately in the raw logs. Each of its returned meshes has 662,978 vertices and 1,325,952 faces. Every mesh and report agrees with the Giant single-input CPU reference, and every downloaded seed priority array agrees with the corresponding single-input hardware result.

## Giant ten-copy asset streaming

This additional workload prepares and drops one independent set of GPU resources per input, processes all ten meshes sequentially and holds all ten returned host meshes and reports through the end of each timed batch. Both asset preparation and simplification are inside the batch timer. Wall time also includes resource teardown. The per-member subtotals cover only the named calls. The physical adapter label and preparation times are in the raw record.

| Batch | Crater GPU assets plus host results, ms | Asset preparation subtotal, ms | Native simplify subtotal, ms | Trueform native results, ms |
|---|---:|---:|---:|---:|
| First | 35,067.85 | 7,742.27 | 27,265.05 | 11,051.63 |
| Next | 36,407.13 | 7,783.19 | 28,553.24 | 11,149.32 |

Trueform initially converted its ten host meshes in 503.75 ms. Crater initially read its ten native input meshes in 191.09 ms and acquired its device in 1,311.15 ms. For this control the Crater process peaked at 5.06 GiB of observed private memory, and all twenty returned meshes and reports matched the indexed CPU run.

## Geometry at the same face target

Distances use every vertex and face centroid, querying the closest point on the opposing triangle surface. The maximum pools both directions. RMS uses the source-to-output direction. Valence counts incident triangles, which equals the neighbor count on these verified closed manifolds. Every listed mesh has zero degenerate faces, open edges, non-manifold edges, orientation conflicts and unreferenced vertices. The native Trueform parallel outputs can differ between repeated calls. Each of its quality rows identifies one saved output, the first copy of the first measured epoch. Crater outputs agree across all worker counts established by the accompanying public probes and all batch members in this screen.

| Input | Library | Faces | Max sampled distance | RMS | Relative area change | Relative volume change | Valence p95 / max |
|---|---|---:|---:|---:|---:|---:|---:|
| Small | Crater | 480 | 0.033069681 | 0.0090630304 | -0.0035529314 | -0.0029957932 | 8 / 9 |
| Small | Trueform | 480 | 0.021978969 | 0.0065148722 | 0.0025227468 | -0.0017770187 | 8 / 9 |
| Small | MeshLib | 480 | 0.051887967 | 0.0098387912 | -0.0048582915 | -0.0045201489 | 8 / 10 |
| Medium | Crater | 15,200 | 0.0020634143 | 0.00041724158 | -0.00029172421 | -7.5899773e-05 | 7 / 9 |
| Medium | Trueform | 15,200 | 0.0014160769 | 0.00026588321 | 0.00010246673 | -7.3438369e-05 | 7 / 10 |
| Medium | MeshLib | 15,200 | 0.0039768489 | 0.00044543735 | 0.00016284149 | -1.1322141e-05 | 7 / 9 |
| Huge | Crater | 261,632 | 0.00012200154 | 2.7434393e-05 | -3.1091747e-05 | -7.0530135e-06 | 7 / 10 |
| Huge | Trueform | 261,632 | 0.00010438993 | 1.6188634e-05 | 5.6063548e-06 | -6.8495883e-06 | 7 / 9 |
| Giant | Crater | 1,325,952 | 2.8128756e-05 | 5.4704276e-06 | -5.986282e-06 | -1.3854895e-06 | 7 / 10 |
| Giant | Trueform | 1,325,952 | 2.0670699e-05 | 3.2241625e-06 | 1.274437e-06 | -1.3553176e-06 | 7 / 33 |

## Evidence scope

The large first ×1 CPU/Trueform block was followed by a separate GPU block after the first harness moved a prepared asset. The corrected harness uses a stable allocation. The evidence-only GPU identity control reproduces the release behavior when a public asset is moved or replaced in its original slot. The source branches preserve that behavior. An attempted ten-asset Giant GPU preparation on a busy host reached the 6 GiB available-commit reserve. This run produced no timing or output. Its resource record is archived even when a later attempt succeeds.

The 19 enabled public integration cases, attributed meshes and complete state comparisons are documented in the [incidence review](../../../SIMPLIFY_GREEDY_INCIDENCE_W18.md). The raw process receipts, [summary](summary.json) and input-specific quality files retain the exact numbers.

A later 335-second admission window deferred new optional compilers while existing work continued. Its 194 readings recorded up to 20.65 GiB physical and 14.88 GiB available system commit. The ten simultaneously prepared Giant GPU assets required 26 and 20 GiB, respectively, to start. The runner took no GPU ticket in this window. The Trueform control from the earlier interrupted GPU hold completed and is included in the Trueform distribution. Its interrupted GPU counterpart has no timing.

The memory estimates use actual Huge one- and ten-asset peaks and actual Giant one-asset peaks in both trial orders. The Giant-to-Huge face-count ratio is 5.068. Multiplying the entire Huge ten-asset peak working set by that ratio gives 8.46 GiB. Adding the scaled nine-asset increment to the actual Giant single-asset peak gives 7.25 GiB working set and 14.41 GiB private memory. Later runs require 18 GiB of available physical memory and 21 GiB of available system commit. The runner stops if either falls below 6 GiB. The estimates describe this adapter and fixture.

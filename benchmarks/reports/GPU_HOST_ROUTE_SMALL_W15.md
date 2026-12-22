# gpu-cpu host route for small meshes (wave 15)

**Lane note.** For meshes of at most 4,096 triangles, the gpu-cpu lane computes on the CPU. Edge adjacency and connected components on a mesh that small finish on the host before a GPU submit plus readback would return. This is the faster route, and its output matches the GPU path byte for byte.

## What changed

- `GpuHostEmitter` gained a host route, on by default for adjacency and components sources. It applies when `triangles <= 4096`.
  - The cutoff can be overridden natively with `CRATER_HOST_EMIT_CPU_MAX_TRIANGLES` (`0` turns the route off).
  - `set_host_emit_route(false)` turns it off for one source.
- The adjacency route uses a lean CPU CSR builder in `gpu_adjacency.rs`. The components route reuses `MeshComponents::labels`.
- The gpu-only lane is unchanged and still runs on the GPU.
- Exactness:
  - `tests/gpu_host_emit_route.rs` compares the routed output with the GPU output byte for byte.
  - `gpu_host_emit` and `gpu_components` pass with the route on and off.
  - `gpu_adjacency`, `gpu_mesh_query` and `gpu_first_hit_owned_copy` pass (see `results/2026-11-16-windows-w15-host-route-small/gpu-tests.log`).
- With the route on, readback bytes are 0 for every routed run.

## Head against base and competitors, same hold

Timings are medians in ms, measured on Windows with an RTX 4090. Crater lanes ran 2,000 samples each, and the competitors 1,000. Full p95 and p99 figures are in `results/2026-11-16-windows-w15-host-route-small/ab/table.md`.

| Feature | Size | base gpu-cpu | head gpu-cpu | head/base | MeshLib | Manifold | Fastest competitor / head |
|---|---|---:|---:|---:|---:|---:|---:|
| adjacency | Small | 0.1316 | 0.0321 | 4.10x | 0.1029 | doesn't have it | 3.21x (MeshLib) |
| adjacency | Medium | 0.7490 | 0.7201 | level (route off) | 0.6665 | doesn't have it | 0.93x (MeshLib) |
| components | Small | 0.1083 | 0.0110 | 9.85x | 0.0209 | 0.0077 | 0.70x (Manifold) |

- The gpu-cpu stream and reuse variants follow the same pattern. At Small, head stream is 0.0323 for adjacency and 0.0111 for components.
- Components at Small is ahead of MeshLib (1.90x). Manifold still leads it, at 0.0077 against 0.0110.
- In the gpu-only lane at Medium, adjacency stays ahead of MeshLib at 0.147 ms.

## Crossover (route forced on against off)

Results are in `results/2026-11-16-windows-w15-host-route-small/crossover/table.md`. Each lane ran 1,200 samples, and figures are gpu-cpu medians in ms.

| Grid | Triangles | adjacency on / off | components on / off |
|---|---:|---:|---:|
| 32x16 | 960 | 0.0325 / 0.1364 | 0.0111 / 0.1093 |
| 64x32 | 3,968 | 0.1512 / 0.1740 | 0.0435 / 0.1554 |
| 96x48 | 9,024 | 0.3692 / 0.2341 | 0.0974 / 0.1085 |
| 128x64 | 16,128 | 0.8982 / 0.2982 | 0.1735 / 0.1206 |

- Adjacency crosses over between 3,968 and 9,024 triangles, so the 4,096 cutoff keeps the route only where it wins.

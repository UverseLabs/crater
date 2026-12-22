# Real-world benchmark assets

This directory contains small, pinned geometry-only fixtures used to test
Crater beyond its deterministic procedural suite. Every committed asset
must have an explicit redistributable license, immutable file hashes, a stable
source page, and independently checked geometry counts in `manifest.json`.

## Poly Haven Rock 07

`polyhaven/rock_07` is the 1K glTF package for Poly Haven's weathered boulder
scan by Jenelle van Heerden. Poly Haven publishes the asset under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Attribution is
not required, but the benchmark keeps author and source metadata for provenance.

Only the original `.gltf` and shared geometry `.bin` are retained. Referenced
textures are intentionally absent: positions, indices, scene transforms, and
topology are the only inputs to a mesh Boolean. The generic benchmark loader
therefore never opens image or material resources.

The source uses split indices at rendering seams, so its indexed topology is an
open triangle soup even though its triangles describe the boulder's continuous
surface. This is intentional coverage for Crater's non-manifold/open-input
path. Benchmark output still has to pass the normal closed-manifold and semantic
checks before a timing can be published.

Poly Haven provides the metadata and file endpoints used to pin this fixture.
Powered by Poly Haven: <https://polyhaven.com>.

Run it natively:

```bash
cargo run --release -p crater-bench -- \
  --mesh-a benchmarks/assets/polyhaven/rock_07/rock_07_1k.gltf \
  --fixture-label real-rock-07 --resolution 96 \
  --backend gpu --iterations 10
```

Export the exact normalized rock/sphere pair for an Open Boolean Benchmark
competitor runner by adding `--export-fixtures target/real-rock-fixtures`.

## Sketchfab CC0 stress fixtures

The web workbench also pins three Sketchfab glTF packages under
`sketchfab/`: danielpett's Lion sculpture, Digital Atlas of Ancient Life's T.
rex skull, and Zacxophone's animated Triceratops skeleton. Each archive declares
CC0 1.0 and retains its original `license.txt` beside the geometry.

Only `scene.gltf`, `scene.bin`, and the license are committed. Textures are
intentionally omitted because Boolean evaluation consumes positions, indices,
scene transforms, and—for the Triceratops—skin weights and animation channels.
The worker validates the exact vertex and triangle counts before registration.

The animated preset samples eight real poses from the source `Armature|Walk`
clip. Each pose is skinned off the UI thread and registered as immutable input
geometry, so the visible Boolean output changes with the actual animated mesh;
it is not a render-only overlay.

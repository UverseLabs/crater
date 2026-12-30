# Crater

**Geometry at the speed of light.** Crater is a mesh geometry engine for
games and game engines, CAD, 3D printing and simulation, written in Rust.
It runs on the CPU, on GPUs through `wgpu` (Metal, Vulkan, DirectX 12) and
in the browser through WebGPU. No CUDA required.

- **Try it on your own mesh, in the browser:** <https://crater.uverse.dev/tools/>
- **Docs:** <https://crater.uverse.dev/docs/>
- **Guides:** <https://crater.uverse.dev/guides/>
- **Source, benchmarks and live workbench:** <https://github.com/UverseLabs/crater>

## Install

```sh
cargo add crater-mesh
```

The package is `crater-mesh`; in code the library is `crater`.

## Quick start

Cut a sphere out of a cube on the GPU, with `async`:

```rust,no_run
use crater::{BooleanOperation, BooleanRequest, GpuEngine, primitives};

async fn cut() -> crater::Result<()> {
    let body = primitives::cube(2.0)?;
    let tool = primitives::uv_sphere(1.2, 96, 48)?;

    // Create the engine once and keep it.
    let gpu = GpuEngine::new().await?;
    let request = BooleanRequest {
        operation: BooleanOperation::Difference,
        ..BooleanRequest::default()
    };

    // The result is on the GPU, ready to draw: `preview.draw(&mut render_pass)`.
    let preview = gpu.prepare_surface_preview(&body, &tool, request).await?;

    // Or bring it back to the CPU.
    let mesh = gpu.readback_surface_preview(preview).await?;
    println!("{} triangles", mesh.triangle_count());
    Ok(())
}
```

While the GPU works, `await` gives the thread back to your other tasks. It works
with every async runtime, such as Tokio. Without one, call
`pollster::block_on(cut())`.

The CPU engine needs no GPU and no `async`, and is often faster for small
meshes:

```rust,no_run
use crater::{BooleanOperation, BooleanRequest, Engine, primitives};

fn main() -> crater::Result<()> {
    let body = primitives::cube(2.0)?;
    let tool = primitives::uv_sphere(1.2, 96, 48)?;

    let engine = Engine::default();
    let request = BooleanRequest {
        operation: BooleanOperation::Difference,
        ..BooleanRequest::default()
    };
    let result = engine.boolean(&body, &tool, request)?;

    println!("{} triangles", result.mesh.triangle_count());
    Ok(())
}
```

More: [mesh Booleans](https://crater.uverse.dev/guides/mesh-boolean-rust/),
[repairing an STL](https://crater.uverse.dev/guides/repair-stl-rust/),
[simplification and LODs](https://crater.uverse.dev/guides/simplify-mesh-lod-rust/),
[slicing for printing](https://crater.uverse.dev/guides/slice-stl-layers-rust/),
[converting STL, OBJ and PLY](https://crater.uverse.dev/guides/convert-stl-obj-ply/)
and [running on the GPU](https://crater.uverse.dev/guides/gpu-mesh-processing-rust/).

For a CPU-only build, turn off the default `gpu` feature:
`cargo add crater-mesh --no-default-features`. To build only some graphics systems,
add `--features` with `dx12`, `vulkan`, `metal` or `gles`. OpenGL has no tests yet.

## Three modes, one API

| Mode | Use it for |
| --- | --- |
| **CPU** | Small meshes and one-off results. |
| **GPU → CPU** | Large meshes whose result goes back to CPU code: export, physics, the next operation. |
| **GPU** | Results that stay in GPU buffers, ready to draw: previews, editors, interactive tools. |

## What it does

- **Booleans:** exact-predicate surface Booleans (union, difference,
  intersection), chained and n-ary, with closed, consistently oriented output
  for closed inputs.
- **Queries:** rays, closest points, signed distance, k-nearest neighbours,
  collision pairs, refittable BVHs for moving meshes.
- **Processing:** cleanup, repair, orientation, smoothing, subdivision,
  simplification, isotropic remeshing, offsets and thickening, Minkowski sums.
- **Analysis:** components, adjacency, curvature, normals, measurements,
  geodesics, segmentation, plane slicing, level sets, oriented bounds.
- **Points and registration:** sampling, filters, reconstruction, convex
  hulls, rigid and similarity ICP.
- **Files:** OBJ, PLY, STL and Crater's checksummed binary format.

Crater is measured against Manifold, MeshLib and Trueform on the same meshes
and the same machine: <https://crater.uverse.dev/vs/>.

## License

MIT (see `LICENSE`), copyright Uverse. Third-party notices are in
`THIRD-PARTY-NOTICES.md`.

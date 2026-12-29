---
title: GPU mesh processing without CUDA
search: "GPU mesh processing in Rust with wgpu, no CUDA"
description: Run mesh Booleans on Metal, Vulkan, DirectX 12 and WebGPU from Rust. When the GPU is faster, when it is not, and how to draw a result without copying it back.
order: 7
---

Most GPU geometry libraries need CUDA, and with it an NVIDIA card. Crater uses [`wgpu`](https://wgpu.rs), so the same code runs on Metal, Vulkan, DirectX 12, and WebGPU in the browser.

## A Boolean on the GPU

```rust,no_run
use crater::{BooleanOperation, BooleanRequest, GpuEngine, primitives};

async fn cut() -> crater::Result<()> {
    let body = primitives::uv_sphere(1.0, 1024, 512)?;
    let tool = primitives::cube(1.4)?;
    let request = BooleanRequest { operation: BooleanOperation::Difference, ..Default::default() };

    // Create the engine once and keep it.
    let gpu = GpuEngine::new().await?;
    let preview = gpu.prepare_surface_preview(&body, &tool, request).await?;

    // Draw it: `preview.draw(&mut render_pass)`. Or bring it back to the CPU:
    let mesh = gpu.readback_surface_preview(preview).await?;
    println!("{} triangles", mesh.triangle_count());
    Ok(())
}
```

## What `await` does

While the GPU works, an `async` call gives its thread back, so other tasks can run on it. This works with every async runtime. Without one, use the `_blocking` functions or `pollster::block_on`.

The CPU part of an operation still runs on the thread that polls the future, for example preparing the meshes. In a server or a user interface, run it on a worker thread, such as Tokio's `spawn_blocking`.

Some functions that are not `async` wait for the GPU too, for example `prepare_plane_slicer`. In async code, use the version that ends in `_async`, such as `prepare_plane_slicer_async`.

## Three places for the result

| Mode | Computed on | Result in | Use it for |
| --- | --- | --- | --- |
| CPU | CPU | Host memory | Small meshes, one-off work |
| GPU → CPU | GPU | Host memory | Large meshes you save or simulate |
| GPU | GPU | GPU buffers | Anything you draw next |

Copying back is often the slowest part. If the next step is drawing, leave the result on the GPU.

## When the CPU wins

Starting GPU work has a fixed cost. For small meshes the CPU has finished before the GPU has started. The first call also uploads and prepares both meshes; the calls after it reuse that. A cutter that moves on every call also costs more than a repeated one: on an Apple M1 Max, moving a cube through a million triangles took 80 to 230 ms, the same on the CPU as on the GPU. Run the [`gpu_boolean` example](https://github.com/UverseLabs/crater/blob/dev/crates/crater/examples/gpu_boolean.rs) to see your own machine. Every [operation page](https://crater.uverse.dev/docs/modes/) names the size from which the GPU is faster, as measured.

## Are the results the same?

For most operations every mode returns the same answer, bit for bit. GPUs compute in `f32` and without strict rules for rounding, so this is a design goal and not a given. Where a GPU mode differs within a tolerance, its page says so.

## Draw with the same device

A GPU result can only be drawn by the device that made it. The engine opens that device itself, so build your renderer on `gpu.device()` and `gpu.queue()`, and use the re-exported `crater::wgpu` so both sides have the same version.

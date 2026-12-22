//! The same Boolean on the CPU and through the GPU, compared.
//!
//! ```sh
//! cargo run --release --example gpu_boolean
//! ```
//!
//! Runs on Metal, Vulkan or DirectX 12 through `wgpu`; no CUDA required.

use std::{error::Error, time::Instant};

use crater::{BooleanOperation, BooleanRequest, Engine, GpuEngine, MeshInstance, Vec3, primitives};

fn main() -> Result<(), Box<dyn Error>> {
    pollster::block_on(run())
}

async fn run() -> Result<(), Box<dyn Error>> {
    let body = primitives::uv_sphere(1.0, 1024, 512)?;
    let tool = primitives::cube(1.4)?;
    let request = BooleanRequest { operation: BooleanOperation::Difference, ..Default::default() };
    println!("body: {} triangles", body.triangle_count());

    let cpu = Engine::default();
    let gpu = GpuEngine::new().await?;

    // The first call prepares both meshes; the ones after it reuse that work.
    // The cube moves each time, so every call computes a new cut.
    for call in 1..=4 {
        let (a, b) = (MeshInstance::new(&body), MeshInstance::translated(&tool, Vec3::X * (0.07 * call as f32)));

        let start = Instant::now();
        let host = cpu.boolean_instances(a, b, request)?;
        let cpu_time = start.elapsed();

        let start = Instant::now();
        // `preview` holds vertex and index buffers, ready for `preview.draw(&mut pass)`.
        let preview = gpu.prepare_surface_preview_instances(a, b, request).await?;
        let gpu_time = start.elapsed();
        let start = Instant::now();
        let mesh = gpu.readback_surface_preview(preview).await?;
        println!(
            "call {call}: CPU {cpu_time:.2?} ({} triangles)  GPU ready to draw {gpu_time:.2?}  download {:.2?} ({} triangles)",
            host.mesh.triangle_count(),
            start.elapsed(),
            mesh.triangle_count(),
        );
    }
    Ok(())
}

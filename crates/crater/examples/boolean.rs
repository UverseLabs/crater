//! Union, difference and intersection of two closed meshes, on the CPU.
//!
//! ```sh
//! cargo run --release --example boolean
//! ```
//!
//! Writes `union.stl`, `difference.stl` and `intersection.stl` to the current
//! directory (or to the directory given as the first argument).

use std::{error::Error, path::PathBuf, time::Instant};

use crater::{
    BooleanOperation, BooleanRequest, Engine, measure_mesh,
    mesh_io::{MeshExportOptions, MeshFileFormat, export_mesh},
    primitives,
};

fn main() -> Result<(), Box<dyn Error>> {
    let out = PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| ".".into()));

    let cube = primitives::cube(2.0)?;
    let sphere = primitives::uv_sphere(1.3, 192, 96)?;
    let engine = Engine::default();

    for (name, operation) in [
        ("union", BooleanOperation::Union),
        ("difference", BooleanOperation::Difference),
        ("intersection", BooleanOperation::Intersection),
    ] {
        let start = Instant::now();
        let result = engine.boolean(&cube, &sphere, BooleanRequest { operation, ..Default::default() })?;
        let elapsed = start.elapsed();

        let measured = measure_mesh(&result.mesh);
        println!(
            "{name:<12} {:>6} triangles  volume {:.4}  closed: {}  {elapsed:.2?}",
            result.mesh.triangle_count(),
            measured.volume.signed_volume,
            measured.topology.is_closed_oriented(),
        );

        let file = export_mesh(&result.mesh, MeshFileFormat::StlBinary, MeshExportOptions::default())?;
        std::fs::write(out.join(format!("{name}.stl")), file.bytes)?;
    }
    Ok(())
}

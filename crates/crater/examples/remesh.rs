//! Give a mesh even triangles of one size, for example for a simulation.
//!
//! ```sh
//! cargo run --release --example remesh -- part.stl remeshed.stl
//! ```
//!
//! Without arguments it remeshes a generated sphere.

use std::{error::Error, time::Instant};

use crater::{
    DegenerateFacePolicy, IsotropicRemeshOptions, Mesh, MeshCleanupOptions, VertexWeld, cleanup_mesh,
    edge_length_statistics, isotropic_remesh,
    mesh_io::{MeshExportOptions, MeshFileFormat, MeshImportOptions, export_mesh, import_mesh},
    primitives,
};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let source = match args.next() {
        // STL stores three separate corners per triangle: weld them first.
        // Remeshing refuses triangles without area, so drop those too.
        Some(path) => {
            let import = import_mesh(&std::fs::read(path)?, None, MeshImportOptions::default())?;
            let cleanup = MeshCleanupOptions {
                weld: VertexWeld::Exact,
                degenerate_faces: DegenerateFacePolicy::Remove { minimum_area: 0.0 },
                ..Default::default()
            };
            cleanup_mesh(&import.mesh, cleanup)?.mesh
        }
        None => primitives::uv_sphere(1.0, 128, 64)?,
    };
    let output = args.next().unwrap_or_else(|| "remeshed.stl".into());
    report("before", &source);

    // More iterations give more even triangles, but take longer.
    let options = IsotropicRemeshOptions {
        target_edge_length: edge_length_statistics(&source).mean as f32,
        iterations: 30,
        ..Default::default()
    };
    let start = Instant::now();
    let remeshed = isotropic_remesh(&source, options)?;
    let elapsed = start.elapsed();
    report("after", &remeshed.mesh);

    let file = export_mesh(&remeshed.mesh, MeshFileFormat::StlBinary, MeshExportOptions::default())?;
    std::fs::write(&output, file.bytes)?;
    println!("{elapsed:.2?} -> {output}");
    Ok(())
}

fn report(label: &str, mesh: &Mesh) {
    let edges = edge_length_statistics(mesh);
    // Standard deviation of the edge lengths, relative to their average.
    let spread = ((edges.root_mean_square / edges.mean).powi(2) - 1.0).max(0.0).sqrt();
    println!(
        "{label:<6} {:>8} triangles, average edge {:.4}, spread {:.0}%",
        mesh.triangle_count(),
        edges.mean,
        spread * 100.0,
    );
}

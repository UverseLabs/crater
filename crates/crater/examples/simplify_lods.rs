//! Build a chain of levels of detail for a game mesh.
//!
//! ```sh
//! cargo run --release --example simplify_lods -- model.obj
//! ```
//!
//! Without an argument it simplifies a generated sphere.

use std::{error::Error, time::Instant};

use crater::{
    MeshSimplifyOptions,
    mesh_io::{MeshExportOptions, MeshFileFormat, MeshImportOptions, export_mesh, import_mesh},
    primitives, simplify_mesh,
};

fn main() -> Result<(), Box<dyn Error>> {
    let input = std::env::args().nth(1);
    let source = match &input {
        Some(path) => import_mesh(&std::fs::read(path)?, None, MeshImportOptions::default())?.mesh,
        None => primitives::uv_sphere(1.0, 256, 128)?,
    };
    println!("LOD 0  {:>8} triangles", source.triangle_count());

    for (level, ratio) in [0.5, 0.25, 0.1, 0.02].into_iter().enumerate() {
        let start = Instant::now();
        let lod = simplify_mesh(&source, MeshSimplifyOptions::triangle_ratio(ratio))?;
        println!("LOD {}  {:>8} triangles  {:.2?}", level + 1, lod.mesh.triangle_count(), start.elapsed());

        if input.is_some() {
            let file = export_mesh(&lod.mesh, MeshFileFormat::Obj, MeshExportOptions::default())?;
            std::fs::write(format!("lod{}.obj", level + 1), file.bytes)?;
        }
    }
    Ok(())
}

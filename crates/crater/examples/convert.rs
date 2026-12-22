//! Convert between STL, OBJ, PLY and Crater's binary format.
//!
//! ```sh
//! cargo run --release --example convert -- part.stl part.obj
//! ```
//!
//! The input format is detected from the file's contents, the output format
//! from the extension (`.stl`, `.obj`, `.ply` or `.crater`).

use std::{error::Error, path::Path};

use crater::mesh_io::{MeshExportOptions, MeshFileFormat, MeshImportOptions, export_mesh, import_mesh};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output] = args.as_slice() else {
        return Err("usage: convert <input> <output.stl|.obj|.ply|.crater>".into());
    };

    let extension = Path::new(output).extension().and_then(|e| e.to_str()).unwrap_or_default();
    let format = match extension.to_ascii_lowercase().as_str() {
        "stl" => MeshFileFormat::StlBinary,
        "obj" => MeshFileFormat::Obj,
        "ply" => MeshFileFormat::PlyBinaryLittleEndian,
        "crater" => MeshFileFormat::CraterBinary,
        other => return Err(format!("unknown output extension: {other:?}").into()),
    };

    let import = import_mesh(&std::fs::read(input)?, None, MeshImportOptions::default())?;
    println!(
        "read  {:?}: {} vertices, {} triangles",
        import.report.format, import.report.output_vertices, import.report.output_triangles
    );
    let export = export_mesh(&import.mesh, format, MeshExportOptions::default())?;
    println!("wrote {:?}: {} bytes", export.report.format, export.report.output_bytes);
    std::fs::write(output, export.bytes)?;
    Ok(())
}

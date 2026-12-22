//! Slice a mesh into 3D-printing layers and write them as one SVG.
//!
//! ```sh
//! cargo run --release --example slice_layers -- part.stl layers.svg
//! ```

use std::{error::Error, fmt::Write};

use crater::{
    BooleanOperation, BooleanRequest, Engine, MeshCleanupOptions, SliceOptions, SlicePlane, VertexWeld,
    cleanup_mesh,
    mesh_io::{MeshImportOptions, import_mesh},
    primitives, slice_plane,
};

const LAYERS: usize = 24;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let mesh = match args.next() {
        // STL stores three separate corners per triangle: weld them, so the
        // contours join up.
        Some(path) => {
            let import = import_mesh(&std::fs::read(path)?, None, MeshImportOptions::default())?;
            cleanup_mesh(&import.mesh, MeshCleanupOptions { weld: VertexWeld::Exact, ..Default::default() })?.mesh
        }
        // A cube with a spherical cavity.
        None => {
            let request = BooleanRequest { operation: BooleanOperation::Difference, ..Default::default() };
            Engine::default().boolean(&primitives::cube(2.0)?, &primitives::uv_sphere(1.2, 96, 48)?, request)?.mesh
        }
    };
    let output = args.next().unwrap_or_else(|| "layers.svg".into());

    let bounds = mesh.bounds();
    let (min, size) = (bounds.min, bounds.max - bounds.min);
    let mut paths = String::new();
    let mut contours = 0;
    for layer in 0..LAYERS {
        let z = min.z + size.z * (layer as f32 + 0.5) / LAYERS as f32;
        let plane = SlicePlane::from_point_normal([0.0, 0.0, z.into()], [0.0, 0.0, 1.0])?;
        let slice = slice_plane(&mesh, plane, SliceOptions::default())?;
        contours += slice.polylines.len();
        for line in &slice.polylines {
            write!(paths, "<path d=\"")?;
            for (i, &point) in line.points.iter().enumerate() {
                let [x, y, _] = slice.points[point as usize].position;
                write!(paths, "{}{x:.4} {y:.4}", if i == 0 { "M" } else { "L" })?;
            }
            writeln!(paths, "{}\"/>", if line.closed { "Z" } else { "" })?;
        }
    }

    let svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"{} {} {} {}\" fill=\"none\" stroke=\"#000\" stroke-width=\"{}\">\n{paths}</svg>\n",
        min.x, min.y, size.x, size.y, size.x.max(size.y) * 0.002,
    );
    std::fs::write(&output, svg)?;
    println!("{LAYERS} layers, {contours} contours -> {output}");
    Ok(())
}

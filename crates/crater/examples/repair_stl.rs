//! Repair a mesh for 3D printing: weld the corners, remove duplicate faces,
//! stitch coincident borders, fill flat holes and make the faces agree.
//!
//! ```sh
//! cargo run --release --example repair_stl -- broken.stl fixed.stl
//! ```
//!
//! Without arguments it breaks a cube (one face missing, one doubled) and
//! repairs that.

use std::error::Error;

use crater::{
    DuplicateFacePolicy, Mesh, MeshCleanupOptions, OrientationOptions, VertexWeld, cleanup_mesh,
    mesh_io::{MeshExportOptions, MeshFileFormat, MeshImportOptions, export_mesh, import_mesh},
    orient_mesh, primitives,
    repair::{
        BoundaryStitchPolicy, DuplicateFacetPolicy, HoleFillPolicy, HoleMaterialPolicy,
        MeshRepairOptions, UnfillableHolePolicy, repair_mesh,
    },
};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let input = match args.first() {
        Some(path) => import_mesh(&std::fs::read(path)?, None, MeshImportOptions::default())?.mesh,
        None => broken_cube()?,
    };
    report("before", &input);

    // STL stores three separate corners per triangle: weld them first.
    let welded = cleanup_mesh(
        &input,
        MeshCleanupOptions {
            weld: VertexWeld::Exact,
            duplicate_faces: DuplicateFacePolicy::SameWinding,
            ..Default::default()
        },
    )?;
    let repaired = repair_mesh(
        &welded.mesh,
        MeshRepairOptions {
            boundary_stitch: BoundaryStitchPolicy::ExactCoincidentLoops,
            hole_fill: HoleFillPolicy::PlanarEarClipping {
                max_edges_per_hole: 256,
                material: HoleMaterialPolicy::MajorityBoundary,
                unfillable: UnfillableHolePolicy::Preserve,
            },
            duplicate_facets: DuplicateFacetPolicy::RemoveCertified,
            ..Default::default()
        },
    )?;
    let oriented = orient_mesh(&repaired.mesh, OrientationOptions::default())?;
    report("after", &oriented.mesh);

    if let Some(path) = args.get(1) {
        let file = export_mesh(&oriented.mesh, MeshFileFormat::StlBinary, MeshExportOptions::default())?;
        std::fs::write(path, file.bytes)?;
        println!("wrote {path}");
    }
    Ok(())
}

fn report(label: &str, mesh: &Mesh) {
    let topology = mesh.topology_report();
    println!(
        "{label:<6} {} triangles, {} open edges, {} non-manifold edges, closed: {}",
        mesh.triangle_count(),
        topology.boundary_edges,
        topology.non_manifold_edges,
        topology.is_closed_oriented(),
    );
}

fn broken_cube() -> crater::Result<Mesh> {
    let cube = primitives::cube(2.0)?;
    let mut triangles = cube.triangles()[..cube.triangle_count() - 2].to_vec();
    triangles.push(triangles[0]);
    Mesh::new(cube.vertices().to_vec(), triangles)
}

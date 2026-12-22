---
title: Repair an STL in Rust
search: "Repair an STL in Rust: fill holes and make it watertight"
description: Load a broken STL, weld its corners, remove duplicate faces, close holes and make the faces agree, so it prints and works in Booleans. Complete Rust code.
order: 2
---

Most STL files that fail in a slicer or a Boolean have one of four problems: corners that are not connected, duplicate faces, holes, or faces that point the wrong way. This guide fixes them in that order.

## The whole repair

```rust,no_run
use crater::{
    DuplicateFacePolicy, MeshCleanupOptions, OrientationOptions, VertexWeld, cleanup_mesh,
    mesh_io::{MeshExportOptions, MeshFileFormat, MeshImportOptions, export_mesh, import_mesh},
    orient_mesh,
    repair::{
        BoundaryStitchPolicy, DuplicateFacetPolicy, HoleFillPolicy, HoleMaterialPolicy,
        MeshRepairOptions, UnfillableHolePolicy, repair_mesh,
    },
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = import_mesh(&std::fs::read("broken.stl")?, None, MeshImportOptions::default())?;

    // 1. Weld: connect corners that share a position, drop repeated faces.
    let welded = cleanup_mesh(
        &input.mesh,
        MeshCleanupOptions {
            weld: VertexWeld::Exact,
            duplicate_faces: DuplicateFacePolicy::SameWinding,
            ..Default::default()
        },
    )?;

    // 2. Repair: stitch borders that coincide, fill flat holes.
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

    // 3. Orient: make the faces agree and point outward.
    let fixed = orient_mesh(&repaired.mesh, OrientationOptions::default())?;

    let topology = fixed.mesh.topology_report();
    println!("open edges: {}", topology.boundary_edges);
    println!("closed: {}", topology.is_closed_oriented());

    let file = export_mesh(&fixed.mesh, MeshFileFormat::StlBinary, MeshExportOptions::default())?;
    std::fs::write("fixed.stl", file.bytes)?;
    Ok(())
}
```

## Why welding comes first

An STL lists every triangle with its own three corners. Two neighbouring triangles share an edge only by having the same numbers, so before welding every edge counts as open. `VertexWeld::Exact` connects corners with identical coordinates and moves nothing.

## What gets filled

Only flat holes whose border does not cross itself are filled. A curved hole has no single right answer, so it is left open and reported: read `repaired.report.hole_fills` for the outcome of each one. A guess here would give you a closed mesh with the wrong shape.

## Only look, change nothing

```rust
use crater::{
    primitives,
    repair::{RepairResourceLimits, SelfIntersectionPolicy, diagnose_mesh_repair},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mesh = primitives::cube(1.0)?;
    let found = diagnose_mesh_repair(&mesh, SelfIntersectionPolicy::Diagnose, RepairResourceLimits::default())?;

    assert_eq!(found.topology.boundary_edges, 0);
    assert_eq!(found.topology.non_manifold_edges, 0);
    assert!(found.duplicate_facets.is_empty());
    assert!(found.self_intersections.contacts.is_empty());
    Ok(())
}
```

## What it does not do

Self-intersections are found and listed, not removed. If a model is made of overlapping solids, join them with a [union](mesh-boolean-rust.md) instead: that gives one clean outer surface.

---
title: Mesh Booleans in Rust
search: "Mesh Boolean in Rust: union, difference and intersection"
description: Cut, join and intersect triangle meshes in Rust with exact predicates. A complete program, what the result guarantees, and the fixes for the usual problems.
order: 1
---

A mesh Boolean combines two closed triangle meshes into one: **union** joins them, **difference** cuts the second out of the first, and **intersection** keeps what both share. This guide does all three in Rust with Crater and writes the result as an STL.

## Install

```sh
cargo add crater-mesh
```

The package is `crater-mesh`; in code the library is `crater`.

## Cut one mesh out of another

```rust,no_run
use crater::{
    BooleanOperation, BooleanRequest, Engine,
    mesh_io::{MeshExportOptions, MeshFileFormat, export_mesh},
    primitives,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let body = primitives::cube(2.0)?;
    let tool = primitives::uv_sphere(1.3, 192, 96)?;

    let engine = Engine::default();
    let request = BooleanRequest {
        operation: BooleanOperation::Difference,
        ..Default::default()
    };
    let result = engine.boolean(&body, &tool, request)?;

    let file = export_mesh(&result.mesh, MeshFileFormat::StlBinary, MeshExportOptions::default())?;
    std::fs::write("difference.stl", file.bytes)?;
    Ok(())
}
```

Change the operation to `BooleanOperation::Union` or `BooleanOperation::Intersection` for the other two.

## Use your own meshes

`Mesh::new` takes vertex positions and triangle indices, so any loader works:

```rust
use crater::Mesh;

fn main() -> crater::Result<()> {
    // A tetrahedron, with every face wound counter-clockwise from outside.
    let vertices = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let triangles = vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
    let mesh = Mesh::new(vertices, triangles)?;
    assert!(mesh.topology_report().is_closed_oriented());
    Ok(())
}
```

For files, see [converting between STL, OBJ and PLY](convert-stl-obj-ply.md).

## Move the tool without rebuilding it

In an editor the tool moves and the body stays. Pass each mesh with a transform, and keep the `Engine`: it reuses the search structures it built for both meshes on the first call.

```rust
use crater::{BooleanOperation, BooleanRequest, Engine, MeshInstance, Vec3, primitives};

fn main() -> crater::Result<()> {
    let body = primitives::cube(2.0)?;
    let tool = primitives::uv_sphere(0.7, 96, 48)?;
    let engine = Engine::default();
    let request = BooleanRequest { operation: BooleanOperation::Difference, ..Default::default() };

    for step in 0..10 {
        let offset = Vec3::new(step as f32 * 0.1, 1.0, 0.0);
        let result = engine.boolean_instances(
            MeshInstance::new(&body),
            MeshInstance::translated(&tool, offset),
            request,
        )?;
        assert!(result.mesh.topology_report().is_closed_oriented());
    }
    Ok(())
}
```

## What you can rely on

- **Exact decisions.** Which triangles touch, where a cut runs and which side a piece lies on are decided with exact predicates on your coordinates. There is no epsilon to tune.
- **A closed result.** Closed, non-self-intersecting inputs give a closed, consistently oriented, edge-manifold mesh. Rounding the new points to `f32` can leave a few zero-area triangles in it.
- **Untouched triangles stay.** Faces away from the cut are kept as they were, not remeshed.

## When it goes wrong

- **The input has holes.** A Boolean needs to know what is inside. [Repair the mesh](repair-stl-rust.md) first.
- **The input is a raw STL.** STL stores three separate corners per triangle, so nothing is connected until you weld it. The same guide shows how.
- **A face normal points inwards.** `orient_mesh` turns every closed shell outward.
- **Large meshes, many cuts per second.** Let the [GPU do the work](gpu-mesh-processing-rust.md).

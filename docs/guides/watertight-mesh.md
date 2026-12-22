---
title: What makes a mesh watertight
search: "Watertight and manifold meshes: what they are and how to check"
description: Watertight, manifold and oriented are three different things. What each one means, why slicers and Booleans need them, and how to test a mesh in Rust.
order: 3
---

A mesh is **watertight** when it has no holes: pour water in and none runs out. In terms of triangles, every edge is shared by exactly two of them. Slicers, physics engines and Booleans need this, because without it "inside" has no meaning.

## Four checks

| Check | Problem if it fails | Field |
| --- | --- | --- |
| No open edges | An edge with one triangle is the rim of a hole | `boundary_edges` |
| No non-manifold edges | Three or more triangles meet at one edge, so there are two insides | `non_manifold_edges` |
| No orientation conflicts | Neighbouring faces disagree about which way is out | `orientation_conflicts` |
| No zero-area triangles | Normals and shading break; slicers may complain | `degenerate_triangles` |

The first three make a mesh closed and oriented, which is what decides inside from outside. Zero-area triangles are a matter of quality: they do not open the surface.

## Test a mesh

```rust
use crater::{Mesh, primitives};

fn main() -> crater::Result<()> {
    let cube = primitives::cube(2.0)?;
    let report = cube.topology_report();
    assert!(report.is_closed_oriented());
    // The enclosed volume, positive when the faces point outward.
    assert_eq!(report.signed_volume, 8.0);

    // Remove one triangle and the cube has a hole with three open edges.
    let open = Mesh::new(cube.vertices().to_vec(), cube.triangles()[1..].to_vec())?;
    assert_eq!(open.topology_report().boundary_edges, 3);
    assert!(!open.topology_report().is_closed_oriented());
    Ok(())
}
```

## My STL says every edge is open

That is normal for a file you just loaded. STL stores separate corners for every triangle and no connections. Weld equal corners first, then check. [Repairing an STL](repair-stl-rust.md) shows both steps.

## A closed mesh can still be wrong

A closed surface can pass through itself. Every edge has its two triangles, and yet some points are inside twice. `diagnose_mesh_repair` lists those contacts, and a [union](mesh-boolean-rust.md) of the separate parts removes them.

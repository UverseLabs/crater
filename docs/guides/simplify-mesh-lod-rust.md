---
title: Simplify a mesh and build LODs
search: "Mesh simplification in Rust: reduce triangles and build LODs"
description: Reduce the triangle count of a mesh in Rust and build a chain of levels of detail for a game, keeping borders and seams. Complete code, and which method to choose.
order: 4
---

Simplification removes triangles while keeping the shape. Games use it to draw distant objects with fewer triangles (levels of detail, or LODs); web pages use it to load faster.

## A chain of LODs

```rust
use crater::{MeshSimplifyOptions, primitives, simplify_mesh};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let source = primitives::uv_sphere(1.0, 128, 64)?;

    for ratio in [0.5, 0.25, 0.1] {
        let lod = simplify_mesh(&source, MeshSimplifyOptions::triangle_ratio(ratio))?;
        println!("{ratio}: {} triangles", lod.mesh.triangle_count());
        assert!(lod.mesh.triangle_count() < source.triangle_count());
    }
    Ok(())
}
```

Always simplify from the original, not from the previous level: errors add up otherwise.

For an exact budget use `MeshSimplifyOptions::triangle_count(5_000)`. Both are targets. If the mesh cannot be reduced further without breaking a border or a seam, simplification stops early, and `lod.report` says why.

## Two methods

- **`simplify_mesh`** collapses the edge with the smallest error, one after another (quadric error metrics). It handles open borders, texture seams and materials, and is the right default.
- **`mesh.simplified_surface(target)`** then fits the remaining points to the original surface. It costs more and follows curved, closed shapes more closely.

The [simplification page](https://crater.uverse.dev/docs/simplify/) shows both on a model, with their measured times.

## How far can I go?

Measure it instead of guessing: [surface fidelity](https://crater.uverse.dev/docs/fidelity/) gives the distance between the original and the simplified surface. Turn that into pixels at the distance where the level is shown. Below about one pixel nobody sees the switch.

## Even triangles instead of fewer

Simulation often needs triangles of similar size and shape, not the fewest. That is remeshing: use `isotropic_remesh` with a target edge length.

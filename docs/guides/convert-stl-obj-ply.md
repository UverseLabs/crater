---
title: Convert STL, OBJ and PLY
search: "Convert STL, OBJ and PLY in Rust"
description: Read and write STL, OBJ and PLY in Rust, with the format detected from the file's contents. What each format can store, and what is lost on the way.
order: 5
---

Crater reads and writes STL (binary and ASCII), OBJ and PLY (binary and ASCII). No other crate is needed.

## Convert a file

```rust,no_run
use crater::mesh_io::{MeshExportOptions, MeshFileFormat, MeshImportOptions, export_mesh, import_mesh};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // `None`: detect the format from the contents, not from the file name.
    let input = import_mesh(&std::fs::read("part.stl")?, None, MeshImportOptions::default())?;
    println!("{:?}, {} triangles", input.report.format, input.report.output_triangles);

    let output = export_mesh(&input.mesh, MeshFileFormat::Obj, MeshExportOptions::default())?;
    std::fs::write("part.obj", output.bytes)?;
    Ok(())
}
```

## What each format keeps

| Format | Connected triangles | Normals, texture coordinates | Good for |
| --- | --- | --- | --- |
| STL | No, three corners per triangle | No | 3D printing |
| OBJ | Yes | Yes | Exchange between modelling tools |
| PLY | Yes | Yes, and vertex colours | Scans |

Check `output.report.dropped_channels` after an export: it names everything the mesh had and the format could not hold.

## After loading an STL

An STL has no connections between its triangles. Weld it before anything that needs neighbours, such as Booleans, smoothing or simplification:

```rust
use crater::{MeshCleanupOptions, VertexWeld, cleanup_mesh, mesh_io::*, primitives};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A cube written as STL and read back has 36 separate corners.
    let file = export_mesh(&primitives::cube(1.0)?, MeshFileFormat::StlBinary, MeshExportOptions::default())?;
    let soup = import_mesh(&file.bytes, None, MeshImportOptions::default())?.mesh;
    assert_eq!(soup.vertices().len(), 36);

    let options = MeshCleanupOptions { weld: VertexWeld::Exact, ..Default::default() };
    let cube = cleanup_mesh(&soup, options)?.mesh;
    assert_eq!(cube.vertices().len(), 8);
    Ok(())
}
```

## Files from strangers

Sizes in a file header can lie. The importer checks them against the real length before it allocates, and `MeshImportOptions` has limits for bytes, vertices and faces.

---
title: Slice a mesh into layers
search: "Slice an STL into layers in Rust"
description: Cut a mesh with a plane, or into all the layers of a 3D print, and get closed contours. Complete Rust code that writes a layer as SVG.
order: 6
---

Slicing cuts a mesh with a plane and returns the outline: one closed line per outer border and one per hole. 3D printers need it for every layer, CAD for section views.

## One layer as SVG

```rust
use std::fmt::Write;

use crater::{SliceOptions, SlicePlane, primitives, slice_plane};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mesh = primitives::uv_sphere(1.0, 64, 32)?;
    let plane = SlicePlane::from_point_normal([0.0, 0.0, 0.25], [0.0, 0.0, 1.0])?;
    let slice = slice_plane(&mesh, plane, SliceOptions::default())?;

    let mut svg = String::from("<svg xmlns='http://www.w3.org/2000/svg' viewBox='-1 -1 2 2'>");
    for line in &slice.polylines {
        assert!(line.closed);
        write!(svg, "<path fill='none' stroke='#000' stroke-width='.01' d='")?;
        for (i, &point) in line.points.iter().enumerate() {
            let [x, y, _] = slice.points[point as usize].position;
            write!(svg, "{}{x} {y}", if i == 0 { 'M' } else { 'L' })?;
        }
        svg.push_str("Z'/>");
    }
    svg.push_str("</svg>");
    assert_eq!(slice.polylines.len(), 1);
    Ok(())
}
```

A closed mesh gives closed lines. If `line.closed` is false, the mesh has a hole at that height, or it is an STL that was not welded: see [repairing an STL](repair-stl-rust.md).

## Many layers

For a whole print, prepare the mesh once with `PreparedPlaneSlicer` and slice it at each height. The [slicing page](https://crater.uverse.dev/docs/slice/) has the calls for the CPU and the GPU. The repository also has a complete program, [`slice_layers`](https://github.com/UverseLabs/crater/blob/dev/crates/crater/examples/slice_layers.rs).

## Planes through vertices

Layer heights often hit vertices and flat faces exactly. Slicers that compare with a tolerance drop or double lines there. Crater decides each case exactly and lists faces that lie in the plane in `coplanar_triangles`.

## Two halves instead of an outline

To cut a model into two solids, for example to fit a print bed, use `split_mesh_by_plane`. It returns both sides and can close the cut.

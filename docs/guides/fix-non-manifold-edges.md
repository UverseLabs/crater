---
title: Fix non-manifold edges
search: "How to fix non-manifold edges in an STL (Bambu Studio, Cura)"
description: Your slicer reports non-manifold edges? What the message means, how to fix the file free in your browser on any system, and what to do when it comes back.
order: 20
for: files
---

A non-manifold edge is an edge that does not join exactly two faces. The slicer can no longer tell what is inside the model and what is outside, so it warns you, or prints walls and gaps you did not draw.

**The quick fix:** open the file in [Make watertight](https://crater.uverse.dev/tools/make-watertight/), wait until it says "Watertight", and save. It is free, runs in your browser on any system, and your file is not uploaded.

## What is wrong with the model

| Problem | What it looks like | Fixed by |
| --- | --- | --- |
| Open edge: one face | A hole, or a scan without a bottom | [Make watertight](https://crater.uverse.dev/tools/make-watertight/) |
| Three or more faces on one edge | A wall inside the model, or two bodies that share an edge | [Make watertight](https://crater.uverse.dev/tools/make-watertight/) |
| Flipped faces | Parts of the surface look dark or see-through | [Repair](https://crater.uverse.dev/tools/repair-stl/) or Make watertight |
| Two bodies pushed into each other | Every edge is fine, but walls run through the inside | [Join them](merge-stl-files.md) into one body |

Slicers often count both of the first two as "non-manifold edges".

## Fix it step by step

1. Open [Make watertight](https://crater.uverse.dev/tools/make-watertight/) and drop your STL, OBJ, PLY or GLB on it.
2. Look at the result. The page draws the rim of every hole it closed, so you can see where the problem was.
3. Turn the model around. A closed hole gets the smallest surface that fits its rim. For a missing piece with detail, such as half an ear, that is a plain patch.
4. Save as STL and open the new file in your slicer.

To see the problems without changing anything, use [Check](https://crater.uverse.dev/tools/check-mesh/): it draws every bad edge on the model.

## In Bambu Studio

Bambu Studio has a repair of its own, but [Mac users report](https://forum.bambulab.com/t/non-manifold-edges-on-mac/152944) a message that it only works on Windows. In that case, fix the STL in the browser and import it again.

If your project is a 3MF file, export the model from the slicer as STL first. Our tools do not read 3MF.

## When the warning comes back

- **You opened the old file.** Delete the model from the plate and import the repaired one.
- **The problem comes from the design.** Two bodies that touch in only one edge or one corner always make one. Move them a little into each other, then [join them](merge-stl-files.md).
- **The model was cut or simplified afterwards.** Repair last, right before slicing.

## Can I just print it?

Often, yes. Slicers close small gaps on their own, and one or two bad edges may not show. Look at the layer preview: if no wall is missing and nothing is filled that should be empty, print it.

[What makes a mesh watertight](watertight-mesh.md) explains the terms in more depth.

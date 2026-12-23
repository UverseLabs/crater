---
title: Convert 3MF to STL
search: "Convert 3MF to STL online, free and without a slicer"
description: Turn a 3MF from Bambu Studio, OrcaSlicer, PrusaSlicer or Cura into an STL, or an STL into a 3MF, in your browser. What stays, what is lost, and when 3MF is better.
order: 25
for: files
---

A 3MF is a ZIP with the models, their places on the plate and the slicer's settings inside. An STL holds one thing: triangles.

**The quick way:** open the file in the [3D model converter](https://crater.uverse.dev/tools/convert-3d-files/) and save it as STL. It is free, runs in your browser, and your file is not uploaded.

## 3MF to STL

1. Open the [converter](https://crater.uverse.dev/tools/convert-3d-files/) and drop your .3mf on it.
2. Leave the unit at **Keep**. The size already comes out in millimetres.
3. Choose **STL** and save.

Everything on the plates ends up in one STL, where it stood. To get single objects, open the 3MF in the [editor](https://crater.uverse.dev/editor/): every object is in the list under its own name. Select the ones you want, press **Export** and keep **Only the selection** on.

## What stays and what is lost

| | In the 3MF | In the STL |
| --- | --- | --- |
| Shape and size | Yes | Yes |
| Separate objects and their names | Yes | No, one body of triangles |
| Unit | Written in the file | Not stored; slicers assume millimetres |
| Colours and filaments | Yes | No |
| Print settings, supports, plates | Yes | No |

Modifiers, negative parts and support blockers are left out: they are instructions for the slicer, not part of the model. A hole made with a negative part is therefore filled again. Cut it for real with [Mesh Boolean](https://crater.uverse.dev/tools/mesh-boolean/).

## STL to 3MF

The same page does it: open the STL and choose **3MF**. The file gets a unit and is usually much smaller. It has no print settings; your slicer adds its own.

## Which one should you send?

Send a 3MF when the other person uses a slicer: objects, names and units arrive as you see them. Send an STL when a program or a printing service asks for one.

---
title: Convert GLB, FBX or Blender files to STL
search: "GLB, FBX or BLEND to STL: convert online, free, for printing"
description: Turn a GLB, glTF, FBX, OBJ or .blend file into an STL for 3D printing in your browser, in the right size and watertight. No Blender needed, nothing is uploaded.
order: 26
for: files
---

Models from games, websites and AI generators come as GLB or FBX, and slicers want STL or 3MF. Converting takes a moment. Two things decide whether it prints: the size, and whether the model is closed.

**The quick way:** open the file in the [3D model converter](https://crater.uverse.dev/tools/convert-3d-files/), choose **m → mm**, and save it as STL. It is free, runs in your browser, and your file is not uploaded.

## Step by step

1. Open the [converter](https://crater.uverse.dev/tools/convert-3d-files/) and drop your file on it. A download in a ZIP works as it is.
2. Look at **New size**. GLB, glTF, FBX and Blender files count in metres, slicers in millimetres, so choose **m → mm** if the numbers are tiny.
3. Choose **STL** or **3MF** and save.

If a person or a building is now real-size and too large for the printer, set an exact size with [Units and origin](https://crater.uverse.dev/tools/convert-units/).

## Make it printable

Game models are often open underneath or made of loose shells. Check with [Check a mesh](https://crater.uverse.dev/tools/check-mesh/), and close the holes with [Make watertight](https://crater.uverse.dev/tools/make-watertight/).

## What each format brings along

| Format | Good to know |
| --- | --- |
| GLB | Everything in one file. Compressed ones (Draco, Meshopt) work too. |
| glTF | Often two files. Open the .gltf and the .bin together, or the ZIP. |
| FBX | Characters come out in the pose stored in the file. |
| BLEND | The mesh without modifiers. Apply those in Blender first, or export from there. |
| DAE, 3DS, AMF, OFF, WRL | Older formats, opened the same way. |

Colours, textures, bones and animation are not converted: an STL cannot store them.

## The other direction

An STL can become a GLB for a website or a game, or a USDZ that opens in AR on an iPhone. The page is the same: choose the format before you save.

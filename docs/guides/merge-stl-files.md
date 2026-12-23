---
title: Merge STL files into one
search: "Merge STL files into one, online and free: combine or subtract"
description: Combine two or more STL files into one solid model, or subtract one from another. The difference between joining and just grouping, and a free tool in your browser.
order: 23
for: files
---

Two files can become one in two ways, and only one of them gives you a single solid.

| | What you get | Good for |
| --- | --- | --- |
| **Join** | One body with one outer surface. Walls inside are gone. | Printing parts that overlap |
| **Group** | One file with several bodies that keep their own walls | Parts that do not touch, laid out on one plate |

**The quick way:** open both files in [Mesh Boolean](https://crater.uverse.dev/tools/mesh-boolean/), choose **Join**, and save. It is free, runs in your browser, and your files are not uploaded.

## Join two STL files

1. Open the first model in [Mesh Boolean](https://crater.uverse.dev/tools/mesh-boolean/), then the second as the tool.
2. Move the second into place. The two must overlap a little: bodies that only touch do not become one.
3. Choose **Join** and save as STL.

Both models must be closed. If the page says one is open, [make it watertight](https://crater.uverse.dev/tools/make-watertight/) first.

## Subtract one STL from another

The same page does it: choose **Cut**. The second model is taken out of the first, for a hole, a slot or a fitting pocket. If a part has to fit into the pocket, make the tool a little larger first with [Offset](https://crater.uverse.dev/tools/offset-mesh/), so there is room around it.

## More than two files

Join two, save the result, and join it with the next one.

## Only group them

Open all the files in the [editor](https://crater.uverse.dev/editor/), move them into place, select them and choose **Join into one** in the Object menu. That makes one object, and every body keeps its own walls.

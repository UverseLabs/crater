---
title: Split an STL for printing
search: "Split an STL into parts for 3D printing, or cut it in half"
description: Cut a model that is too large for your printer into parts that fit, or in half for a flat side without supports. Free, in your browser, with closed cuts.
order: 22
for: files
---

There are two reasons to cut a model: it is larger than your print bed, or it prints better in halves, each lying on its flat cut.

**The quick way:** open the file in [Split](https://crater.uverse.dev/tools/split-mesh/), choose the direction and the position, and save both parts. It is free, runs in your browser, and your file is not uploaded.

## Cut a model in half

1. Open [Split](https://crater.uverse.dev/tools/split-mesh/) and drop your model on it.
2. Choose the **Direction** the plane cuts across, and drag **Position** to where the cut should be. 50% is the middle.
3. Leave **Close the cut** on. Both parts get a flat, closed face there, so they can be printed.
4. Save. As STL, each part becomes its own file, together in one ZIP.

If the page says the cut stays open, the model has holes. [Make it watertight](https://crater.uverse.dev/tools/make-watertight/) first, then cut.

## Cut it into more than two parts

Save a part, open it again and cut once more. Or use the [editor](https://crater.uverse.dev/editor/), where all parts stay in one scene.

## Where to cut

- **Along a line that is there already**, such as a belt, a collar or the edge of a base. The seam disappears.
- **Where the cut is large.** More area means more glue.
- **Not through a face or fine detail.**

## Pegs and connectors

Split makes flat cuts without pegs. For a simple connection, put a cylinder into both halves in the [editor](https://crater.uverse.dev/editor/) and cut it out, then print a pin that is a little thinner than the hole.

## The file already has several pieces

If the pieces are not connected, you do not need to cut. [Separate parts](https://crater.uverse.dev/tools/separate-parts/) finds the loose pieces in one STL and saves each as its own file in one ZIP.

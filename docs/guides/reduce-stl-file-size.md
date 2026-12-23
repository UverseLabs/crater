---
title: Make an STL file smaller
search: "Reduce STL file size online, free: fewer triangles, same shape"
description: Make a large STL smaller without losing its shape. Why the size depends only on the triangle count, how many you need for printing, and a free tool in your browser.
order: 21
for: files
---

The size of an STL depends on one thing: how many triangles it has. A simple shape made of a million triangles is as large as a detailed one. So the way to a smaller file is fewer triangles.

**The quick way:** open the file in [Simplify](https://crater.uverse.dev/tools/simplify-mesh/), move the slider, and save. It is free, runs in your browser, and your file is not uploaded.

## How large is an STL?

A binary STL needs 50 bytes per triangle.

| Triangles | Binary STL |
| --- | --- |
| 10,000 | 0.5 MB |
| 100,000 | 5 MB |
| 500,000 | 25 MB |
| 1,000,000 | 50 MB |

To get under a limit, divide it by 50 bytes: a program that takes 25 MB can open 500,000 triangles.

## Step by step

1. Open [Simplify](https://crater.uverse.dev/tools/simplify-mesh/) and drop your model on it.
2. Move **Keep** down. The model changes while you drag.
3. Watch the outline, not the surface. When a curve gets visible corners, go back a little.
4. For a model with fine detail, switch on **Closer fit**.
5. Save as STL.

## How far can I go for a 3D print?

A printer can only show what is larger than its nozzle and its layers. Scans and sculpted models often keep their look with a tenth of their triangles. Flat parts with sharp corners need very few to begin with.

## Three other reasons for a large file

- **It is a text STL.** The same model as a binary STL is several times smaller. Open it in [Convert](https://crater.uverse.dev/tools/convert-3d-files/) and save it again.
- **It could be another format.** A PLY stores every corner once instead of several times, so it is usually smaller than an STL of the same model. [Convert](https://crater.uverse.dev/tools/convert-3d-files/) writes both.
- **It holds more than you need.** [Separate parts](https://crater.uverse.dev/tools/separate-parts/) splits a file into its loose pieces, so you can keep only the one you want.

## In Rust

[Simplify a mesh and build LODs](simplify-mesh-lod-rust.md) does the same in code.

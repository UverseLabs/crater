---
title: Choosing a mesh Boolean library
search: "Which mesh Boolean library? Manifold, CGAL, MeshLib, Crater and more"
description: How Manifold, CGAL, MeshLib, Trueform, three-bvh-csg and Crater differ in license, language, robustness and speed, and which questions decide the choice.
order: 8
---

We make Crater, so read this with that in mind. Every library here is good at something, and for some projects the right answer is another one.

## Four questions

1. **May you use it?** Check the license before the speed. Some of these need a paid license, or GPL terms, in a commercial product.
2. **Must the result be closed?** For 3D printing and CAD, yes. For a visual effect, maybe not.
3. **What language are you in?**
4. **How large are your meshes, and how often do they change?**

## The libraries

| Library | Language | License | Choose it when |
| --- | --- | --- | --- |
| [Manifold](https://github.com/elalish/manifold) | C++, with JavaScript and Python bindings | Apache-2.0 | You want a mature, closed result from C++, Python or a web page |
| [CGAL](https://www.cgal.org) | C++ | GPL or commercial for its mesh Booleans | You need exact constructions and a broad research library |
| [MeshLib](https://meshlib.io) | C++, with bindings | Free for non-commercial use, else paid | You want many tools with commercial support |
| [Trueform](https://github.com/polydera/trueform) | C++, with bindings | PolyForm Noncommercial, else paid | You want speed from C++ and the license fits |
| [three-bvh-csg](https://github.com/gkjohnson/three-bvh-csg) | JavaScript | MIT | You cut three.js geometry for display |
| [Crater](https://github.com/UverseLabs/crater) | Rust, on CPU, GPU and WebGPU | MIT | You use Rust, or want results on the GPU, or the largest meshes |

## Closed or not

three-bvh-csg is quick to add to a three.js scene, but its results can have open edges; its users are [pointed to Manifold](https://discourse.threejs.org/t/unable-to-generate-a-viable-stl-mesh-for-3d-printing/92933) when they need to print. Manifold and Crater return closed results for closed inputs.

## Speed

We measured Crater against [Manifold](https://crater.uverse.dev/vs/manifold/), [MeshLib](https://crater.uverse.dev/vs/meshlib/) and [Trueform](https://crater.uverse.dev/vs/trueform/) on the same meshes and the same machine. Crater is ahead in every row of those tables that could be timed for both; rows where the calls do not compare are marked and not counted. The tables leave out some operations where the others are faster, such as [remeshing](https://crater.uverse.dev/docs/remesh/) and [distances between meshes](https://crater.uverse.dev/docs/proximity/). We did not measure CGAL or three-bvh-csg.

That should make you suspicious, because authors pick their own meshes. [One script](https://github.com/UverseLabs/crater/blob/dev/benchmarks/run.mjs) times Crater on your machine. Test with your meshes, and if Crater loses, [send us the case](https://github.com/UverseLabs/crater/issues/new?template=benchmark.yml): we add it to the comparison.

## When not to choose Crater

- You need curved CAD surfaces (STEP, NURBS). Crater works on triangles; look at Open CASCADE.
- You need a stable 1.0 API. Crater is at 0.9 and still changes between minor versions.
- You work in C++ or Python. Crater has no bindings for them yet.

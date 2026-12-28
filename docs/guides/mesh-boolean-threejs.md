---
title: Mesh Booleans in three.js
search: "three.js Boolean: cut, join and repair meshes (CSG) with npm"
description: Subtract, join and split three.js meshes with one npm package. Keeps UVs, colours and materials, runs in a worker or on the GPU, with complete code.
order: 1
for: js
---

A mesh Boolean, often called CSG, cuts one mesh out of another, joins them, or keeps what both share. This guide does it with three.js meshes and Crater, one of the fastest mesh engines. It is written in Rust and runs in the browser as WebAssembly. In native Rust it is [ahead of MeshLib, Trueform and Manifold](https://crater.uverse.dev/#compare) in our main comparison.

## Install

```sh
npm install @uverse.dev/crater
```

It works with three.js r150 and newer. There is nothing to set up: the first call loads the WebAssembly file and starts a worker.

## Cut a hole

```js
import * as THREE from 'three';
import { subtract } from '@uverse.dev/crater/three';

const wall = new THREE.Mesh(new THREE.BoxGeometry(4, 3, 0.3), new THREE.MeshStandardMaterial({ color: 'white' }));
const door = new THREE.Mesh(new THREE.BoxGeometry(1, 2, 1), new THREE.MeshStandardMaterial({ color: 'orange' }));
door.position.y = -0.6;

const result = await subtract(wall, door);
scene.add(result);
```

Both meshes can be moved, turned, scaled and nested in groups, and the result stands where the first one stands. UVs, colours and materials stay. The cut faces show the material of the mesh that cut them, so here the inside of the door frame is orange. Give both meshes the same material if you want one.

`union(mesh, others)` joins meshes and `intersect(mesh, others)` keeps what they share. `others` can be one mesh or a list.

## Cut while something moves

The first cut prepares both meshes, and Crater keeps that work. Moving the cutter and cutting again is much faster. Write each result into the same mesh, and start the next cut when the last one is done:

```js
const shown = body.clone();
scene.add(shown);
let cutting = false;

async function cut() {
  if (cutting) return;
  cutting = true;
  await subtract(body, tool, { into: shown });
  cutting = false;
}
```

The work runs in a worker, so the page keeps drawing meanwhile.

## Use the GPU

With WebGPU the result can stay in GPU memory, and three.js draws it from there without a copy:

```js
import { WebGPURenderer } from 'three/webgpu';
import { LiveBoolean, loadGpu } from '@uverse.dev/crater/three-gpu';

const gpu = await loadGpu();
const renderer = new WebGPURenderer({ device: gpu.device });

const live = new LiveBoolean(gpu, renderer, 'subtract', body, tool);
scene.add(live.mesh);

tool.position.x += 0.1;
await live.update();              // cut again, ready to draw
const mesh = await live.toMesh(); // an ordinary mesh, to save or edit
```

This is the time for one more cut after moving the tool, on an Apple M1 Max in Chromium:

| Triangles | CPU | GPU | GPU, copied to the CPU |
| ---: | ---: | ---: | ---: |
| 16,000 | 8 ms | 7 ms | 7 ms |
| 200,000 | 42 ms | 9 ms | 12 ms |
| 1 million | 190 ms | 15 ms | 32 ms |
| 2.7 million | 503 ms | 22 ms | 69 ms |

The first cut takes about 2 seconds for a million triangles, and in GPU mode the page waits for it. Without WebGPU, `loadGpu` rejects with the `code` `no-gpu`. Use the functions above then; they work everywhere.

## When a mesh has holes

A model with holes has no clear inside, so a Boolean refuses it with a `CraterError` whose `code` is `open-mesh`. Repair it first:

```js
import { repair, subtract } from '@uverse.dev/crater/three';

const { mesh, closed } = await repair(scan);
const result = await subtract(mesh, tool);
```

`closed` tells you whether the repair closed everything. For more about this, read [What makes a mesh watertight](watertight-mesh.md).

## Split, simplify and the rest

```js
import { simplify, split } from '@uverse.dev/crater/three';

const { front, back } = await split(statue, new THREE.Plane(new THREE.Vector3(0, 1, 0), 0));
const light = await simplify(statue, { ratio: 0.1 }); // a tenth of the triangles
```

There are 85 operations, among them remeshing, smoothing, slicing, offsets, distances and curvature. All of them run on the CPU, and 56 run on the GPU too. [The package's README](https://github.com/UverseLabs/crater/blob/main/packages/js/README.md#all-operations) lists each one, where it runs, and its limits.

## Another library may fit better

For small meshes that only have to look right, [three-bvh-csg](https://github.com/gkjohnson/three-bvh-csg) is a much smaller download. [Choosing a mesh Boolean library](choose-mesh-boolean-library.md) compares the options.

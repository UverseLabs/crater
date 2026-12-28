# @uverse.dev/crater

Fast mesh geometry for JavaScript and three.js: cut, join, repair, simplify,
remesh, smooth, slice and measure 3D models, in the browser and in Node. 64
operations, each for plain arrays and for three.js meshes.

- **Solid results.** Booleans use exact decisions. Closed models that do not
  cross themselves give a closed result, with no tolerance to tune.
- **Your page stays smooth.** The work runs in the background, in one worker
  that starts by itself.
- **Nothing gets lost.** Normals, UVs, colours and materials follow their
  triangles through every cut.
- **CPU or GPU.** All 64 operations run on the CPU everywhere. With WebGPU, 48
  of them also run on the GPU, and 24 of those can leave their result in GPU
  memory. [The full list](#all-operations) shows which.
- **The same everywhere.** On the CPU, Chrome, Firefox, WebKit (the engine of
  Safari) and Node give the same result, byte for byte.

[Try Crater in your browser](https://crater.uverse.dev/editor/) ·
[Source](https://github.com/UverseLabs/crater/tree/main/packages/js) · MIT

```sh
npm install @uverse.dev/crater
```

## With three.js

```js
import { subtract } from '@uverse.dev/crater/three';

const result = await subtract(wall, door); // three.js meshes in, mesh out
wall.parent.add(result);
wall.removeFromParent();
```

The meshes can be moved, turned, scaled and nested in groups. The result stands
where the first mesh stands, and the cut faces show the material of the mesh
that cut them. Give both meshes the same material to get one material.

| Function | What it does |
| --- | --- |
| `subtract(mesh, others)` | The mesh without the others |
| `union(mesh, others)` | All meshes as one |
| `intersect(mesh, others)` | What all meshes share |
| `split(mesh, plane, { cap })` | `{ front, back }`, closed with the material `cap` |
| `simplify(mesh, { ratio })` | Fewer triangles, for example for `LOD` |
| `repair(mesh)` | `{ mesh, closed, holesFilled, … }` |
| `raycast(mesh, rays)`, `closestPoints(mesh, points)` | Hits and nearest places, in world space |
| `toMeshData(geometry)`, `toGeometry(data)` | From and to plain arrays |

[All other operations](#all-operations) are there too, under the same names.
Three rules hold for all of them:

- New meshes keep the place and the material of the old one. Lengths that you
  pass in, such as `edgeLength`, count in the mesh's own space, before its scale.
- Rays, points, planes, distances and lines are in world space.
- `{ gpu }` as an option moves the work to the GPU and brings the result back:
  `await smooth(mesh, { gpu })`, with `gpu` from `loadGpu()`.

`others` is one mesh or a list. For a cut that follows the pointer, reuse one
mesh and start the next cut when the last one is done:

```js
let cutting = false;

async function cut() {
  if (cutting) return;
  cutting = true;
  await subtract(body, tool, { into: shown });
  cutting = false;
}
```

What Crater prepares for a mesh is kept, so moving a cutter is much faster than
the first cut. [The live cut example](https://github.com/UverseLabs/crater/blob/main/packages/js/examples/live-cut/main.js) shows all of
it: run `npm run example` in this folder. `npm run example:gpu` starts the same
on the GPU.

## On the GPU

For large models that are cut again and again, keep the result on the GPU.
three.js draws it from there without a copy:

```js
import { WebGPURenderer } from 'three/webgpu';
import { LiveBoolean, loadGpu } from '@uverse.dev/crater/three-gpu';

const gpu = await loadGpu();
const renderer = new WebGPURenderer({ device: gpu.device }); // one device for both

const live = new LiveBoolean(gpu, renderer, 'subtract', body, tool);
scene.add(live.mesh);

tool.position.x += 0.1;
await live.update();              // GPU: cut again, ready to draw
const mesh = await live.toMesh(); // GPU to CPU: an ordinary mesh, to save or edit
```

Time for one more cut after moving the tool, on an Apple M1 Max in Chromium:

| Triangles | CPU | GPU | GPU, copied to the CPU |
| ---: | ---: | ---: | ---: |
| 16,000 | 8 ms | 7 ms | 7 ms |
| 200,000 | 42 ms | 9 ms | 12 ms |
| 1 million | 190 ms | 15 ms | 32 ms |
| 2.7 million | 503 ms | 22 ms | 69 ms |

`npm run test:gpu -- --measure` in this folder repeats the measurement.

- The CPU decides the cut in both modes, with the same exact code, so both give
  the same solid. The GPU puts the result together and keeps it.
- GPU cuts run on the page's own thread, because GPU buffers cannot leave it.
  The first cut prepares both meshes and holds up the page: about 0.3 seconds
  for 200,000 triangles and 2 seconds for a million.
- `LiveBoolean` takes two meshes. Join several tools with `union` first.
- The first call of each GPU operation is slower, because the browser compiles
  its shaders.
- `live.mesh` has no triangles on the CPU, so raycast against the original
  meshes, and use `toMesh` for `wireframe`.
- Without WebGPU, `loadGpu` rejects with the `code` `no-gpu`. Use the functions
  above there. It works in Chrome and in Safari's engine, and has not been
  tested in Firefox.
- When the graphics card refuses some work, or a mesh is too large for it, the
  call rejects with the `code` `gpu-failed`. Do the same on the CPU then.
  `inspect` and `repair` need one very large shader, which the virtual Macs of
  GitHub refuse to compile, so other weak drivers may do so too.
- For TypeScript, install `@webgpu/types`, unless you have `@types/three`.

Other results can stay on the GPU as well, and three.js draws them from there:

```js
import { toMeshData } from '@uverse.dev/crater/three';
import { toGpuGeometry } from '@uverse.dev/crater/three-gpu';

const scan = gpu.mesh(toMeshData(mesh.geometry)); // prepared once, for many calls
const smoothed = await scan.smooth();             // stays on the GPU
scene.add(new Mesh(await toGpuGeometry(gpu, renderer, smoothed), material));
const data = await smoothed.read();               // back to arrays, if you need them
```

`toGpuGeometry` takes the results of `smooth`, `extract`, `merge`, `levelSet`
and `sphere` for a `Mesh`, of `sampleSurface` for `Points` and of `sharpEdges`
for `LineSegments`. The rest are numbers, such as distances and curvature, in
buffers for your own shaders. What needs no single mesh is in `gpu.resident`.

Without three.js, `@uverse.dev/crater/gpu` gives you the `GPUBuffer`s:

```js
import { loadGpu } from '@uverse.dev/crater/gpu';

const gpu = await loadGpu();
const cut = gpu.boolean('subtract', part, drill);
await cut.update(matrix);       // from the drill's space to the part's
draw(cut.buffers, cut.groups);  // positions, normals, uvs, …, indices
const mesh = await cut.read();  // back to arrays
```

## With plain arrays

```js
import { readMesh, repair, subtract, writeMesh } from '@uverse.dev/crater';

const part = await readMesh(await file.arrayBuffer()); // STL, OBJ or PLY
const { mesh, closed } = await repair(part);
const drilled = await subtract(mesh, { mesh: drill, matrix });
const stl = await writeMesh(drilled, 'stl');
```

A mesh is an object with `positions` (`Float32Array`), `indices`
(`Uint32Array`) and, when you have them, `normals`, `tangents`, `uvs`, `colors`
and `materials`.

`loadGpu()` from `@uverse.dev/crater/gpu` returns an object with the same
functions for the GPU: `await gpu.repair(part)`.

## All operations

**CPU** works everywhere. **GPU → CPU** means `gpu.name(…)`, or `{ gpu }` in
three.js: the GPU works and you get arrays or a mesh. **Stays on GPU** means
that the result can remain in GPU memory. ◐ marks operations where the GPU does
a part of the work and the CPU the rest.

| Operation | What it does | CPU | GPU → CPU | Stays on GPU |
| --- | --- | :-: | :-: | :-: |
| `subtract`, `union`, `intersect` | Booleans of two or more meshes | ✓ | ◐ | ✓ two meshes |
| `split` | Both halves, closed | ✓ | ◐ | |
| `slice` | The outlines on one plane or many | ✓ | ◐ | |
| `repair` | Joins loose triangles, fills holes, turns faces outwards | ✓ | ◐ | |
| `simplify` | Fewer triangles for nearly the same shape | ✓ | ◐ | |
| `remesh` | Even triangles of one size | ✓ | | |
| `subdivide` | More triangles, rounder or in the same shape | ✓ | ◐ | |
| `smooth` | Takes noise and steps out of a surface | ✓ | ✓ | ✓ |
| `offset` | Moves the surface outwards or inwards | ✓ | ◐ | |
| `thicken` | A closed plate from an open surface | ✓ | ◐ | |
| `weld` | Joins equal vertices; on the CPU also near ones | ✓ | ◐ | |
| `orient` | Turns all faces outwards | ✓ | ◐ | |
| `deform` | Pulls some vertices, the surface follows | ✓ | ◐ | |
| `merge` | Several meshes as one, without cutting | ✓ | ✓ | ✓ |
| `extract` | Only some of the triangles | ✓ | ✓ | ✓ |
| `separate` | One mesh for each connected part | ✓ | ◐ | |
| `outerShell` | Only what can be seen from outside | ✓ | | |
| `volumes` | One mesh for each enclosed space | ✓ | | |
| `inspect` | Open edges, area, volume and size | ✓ | ◐ | |
| `raycast` | The first triangle on each ray | ✓ | ✓ | ✓ |
| `raycastAll` | All triangles on each ray | ✓ | | |
| `closestPoints` | The nearest place on the surface | ✓ | ✓ | ✓ |
| `contains` | Whether points are inside | ✓ | ✓ | ✓ |
| `signedDistances` | Distances to the surface, negative inside | ✓ | ✓ | ✓ |
| `distanceField` | The same on a grid | ✓ | ✓ | ✓ |
| `levelSet` | The surface of a field | ✓ | ✓ | ✓ |
| `collisions` | Triangles of two meshes that touch | ✓ | ◐ | |
| `selfCollisions` | Triangles of one mesh that cut each other | ✓ | | |
| `intersectionLines`, `selfIntersectionLines` | The lines where surfaces cross | ✓ | | |
| `distance` | The smallest distance between two meshes | ✓ | | |
| `compare` | How different two surfaces are | ✓ | ◐ | |
| `align` | Lays a scan onto a mesh | ✓ | ◐ | |
| `components`, `segment` | Connected parts, and parts between sharp edges | ✓ | ✓ | ✓ |
| `sharpEdges` | The edges above an angle | ✓ | ✓ | ✓ |
| `openEdges` | The rims of holes | ✓ | | |
| `curvature` | How strongly the surface bends | ✓ | ✓ | ✓ |
| `geodesicDistances` | The way along the surface; `exact` on the CPU only | ✓ | ✓ | ✓ |
| `geodesicPath` | The shortest way between two vertices | ✓ | | |
| `isolines`, `isobands` | Lines and strips of equal values | ✓ | | |
| `vertexNormals`, `faceNormals` | Normals | ✓ | ✓ | ✓ |
| `vertexNeighbors` | Vertices nearby; more than two rings on the CPU only | ✓ | ◐ | |
| `moveVertices` | New positions for an animated mesh, without preparing it again | ✓ | ✓ | ✓ |
| `sampleSurface` | Evenly spread points | ✓ | ✓ | ✓ |
| `convexHull`, `minkowskiSum`, `minkowskiDifference` | Convex shapes | ✓ | ◐ | |
| `orientedBox` | The box that fits best | ✓ | ◐ | |
| `convexHull2d`, `triangulate` | Flat outlines | ✓ | | |
| `pointNeighbors` | The nearest points of a cloud, or all within a distance | ✓ | ✓ up to 32 | ✓ up to 32 |
| `estimateNormals` | Normals for a point cloud | ✓ | ✓ up to 31 neighbours | ✓ |
| `downsample`, `uniquePoints`, `outliers` | Cleans a point cloud | ✓ | ◐ | |
| `reconstruct` | A surface through scanned points | ✓ | | |
| `shape` | Box, sphere, cylinder, torus and more | ✓ | ✓ sphere | ✓ sphere |
| `readMesh` | Opens STL, OBJ and PLY | ✓ | | |
| `writeMesh` | Writes STL, OBJ and PLY | ✓ | ◐ PLY | |

`outerShell` cannot solve a connected part that cuts through itself.

The GPU is not always the faster choice. The time in milliseconds for a mesh
with 200,000 triangles, or a cloud with 100,000 points, once everything is
prepared, on an Apple M1 Max in Chromium:

| Operation | CPU | GPU → CPU |
| --- | ---: | ---: |
| `smooth` | 75 | 3 |
| `curvature` | 77 | 3 |
| `signedDistances`, 100,000 points | 767 | 31 |
| `sampleSurface`, 100,000 points | 59 | 3 |
| `compare`, `detail` 1 | 5,292 | 311 |
| `distanceField`, 64³ | 1,169 | 72 |
| `segment` | 54 | 4 |
| `align`, 100,000 points | 156 | 20 |
| `weld` | 51 | 7 |
| `deform` | 1,232 | 176 |
| `estimateNormals` | 356 | 67 |
| `outliers` | 342 | 68 |
| `pointNeighbors`, 8 each | 198 | 63 |
| `orient` | 29 | 10 |
| `geodesicDistances` | 222 | 76 |
| `subdivide` | 329 | 120 |
| `offset` | 281 | 227 |
| `separate`, `vertexNeighbors`, `orientedBox`, `shape` | 3 to 42 | about the same |
| `writeMesh` | 3 | 5 |
| `downsample` | 6 | 11 |
| `collisions` | 183 | 277 |
| `merge` | 4 | 77 |

`npm run test:gpu -- --only=speed-operations` in this folder repeats it. The
slowest on the CPU are `compare` (25 seconds for this mesh with the usual
`detail` of 2), `orientedBox` with `tight` (more than a minute), `reconstruct`
(7 seconds) and `remesh` (3 seconds). They run in the worker, so the page goes
on meanwhile.

## Good to know

**Open models.** A model with holes has no clear inside, so Booleans refuse it
with a `CraterError` whose `code` is `open-mesh`. Call `repair` first, or pass
`{ allowOpen: true }` if you can live with holes in the result.

**Changed geometry.** Crater remembers a mesh by its object. In three.js, set
`needsUpdate` as usual. With plain arrays, call `release(mesh)` after changing
them.

**In your own worker, or in a script.** `@uverse.dev/crater/sync` has the same
functions without promises:

```js
import { load } from '@uverse.dev/crater/sync';

const crater = await load();
const result = crater.subtract(a, b);
```

**Vite.** The dev server needs one line, the build needs none:

```js
export default { optimizeDeps: { exclude: ['@uverse.dev/crater'] } };
```

**Other bundlers.** webpack 5 finds the worker and the WebAssembly file by
itself. If yours does not, as with esbuild, copy
`@uverse.dev/crater/crater.wasm`, bundle `@uverse.dev/crater/worker` into a file of its
own, and say where they are:

```js
import { configure } from '@uverse.dev/crater';

configure({ wasm: '/assets/crater.wasm', worker: () => new Worker('/assets/crater-worker.js', { type: 'module' }) });
```

The WebAssembly file is 1.9 MB with gzip (1.4 MB with Brotli) and is loaded with
the first call, or earlier with `ready()`. `loadGpu` loads a second file of
2.9 MB (2.0 MB).

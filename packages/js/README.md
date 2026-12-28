# @uverse.dev/crater

Fast mesh geometry for JavaScript and three.js: cut, join, repair, simplify,
slice and measure 3D models, in the browser and in Node.

- **Solid results.** Booleans use exact decisions. Closed models that do not
  cross themselves give a closed result, with no tolerance to tune.
- **Your page stays smooth.** The work runs in the background, in one worker
  that starts by itself.
- **Nothing gets lost.** Normals, UVs, colours and materials follow their
  triangles through every cut.
- **CPU or GPU.** Cuts run on the CPU everywhere. With WebGPU, live cuts can
  stay in GPU memory and be drawn from there.
- **The same everywhere.** Chrome, Firefox, Safari and Node give the same
  result, byte for byte.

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
| `toMeshData(geometry)`, `toGeometry(data)` | From and to plain arrays |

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
- `live.mesh` has no triangles on the CPU, so raycast against the original
  meshes, and use `toMesh` for `wireframe`.
- Without WebGPU, `loadGpu` rejects with the `code` `no-gpu`. Use the functions
  above there. It works in Chrome and in Safari's engine, and has not been
  tested in Firefox.
- For TypeScript, install `@webgpu/types`, unless you have `@types/three`.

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

| Function | What it does |
| --- | --- |
| `subtract`, `union`, `intersect` | Booleans of two or more meshes, each at its own place |
| `repair(mesh, { holes })` | Joins loose triangles, fills holes, turns faces outwards |
| `simplify(mesh, { ratio } or { triangles })` | Fewer triangles for nearly the same shape |
| `split(mesh, { point, normal })` | Both halves, closed |
| `slice(mesh, { point, normal })` | The outlines on a plane, or on many with `points` |
| `raycast(mesh, rays)` | The first triangle on each ray; a ray is six numbers: `x, y, z` of its start, then of its direction |
| `closestPoints(mesh, points)` | The nearest place on the surface, for points as `x, y, z, x, y, z, …` |
| `contains(mesh, points)` | Whether points are inside |
| `inspect(mesh)` | Open edges, area, volume and size |
| `readMesh`, `writeMesh` | STL, OBJ and PLY |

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

The WebAssembly file is about 0.8 MB compressed and is loaded with the first
call, or earlier with `ready()`. `loadGpu` loads a second file of about 0.9 MB.

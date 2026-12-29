# Crater for Python

[![PyPI](https://img.shields.io/pypi/v/crater-mesh.svg)](https://pypi.org/project/crater-mesh/)
[![Python versions](https://img.shields.io/pypi/pyversions/crater-mesh.svg)](https://pypi.org/project/crater-mesh/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/UverseLabs/crater/blob/main/LICENSE)

Fast mesh geometry for NumPy arrays: cut, join, repair, simplify, remesh, smooth,
slice and measure 3D models, on the CPU and the GPU. Crater is one of the fastest
mesh libraries. On an RTX 4090 its Rust engine cuts two meshes in 12.8 ms, where
the next library in [our comparison](https://github.com/UverseLabs/crater#benchmarks)
needs 56.3 ms. This package runs the same engine. With a million triangles on an
Apple M1 Max, Python adds 1 to 3 ms to `subtract` with a moving cutter, 7 ms to
`smooth` on the GPU, and up to 50 ms to `smooth` on the CPU, which takes 170 ms.

- **Solid results.** Booleans use exact decisions. Closed models that do not cross
  themselves give a closed result, with no tolerance to tune.
- **CPU or GPU.** All 96 operations run on the CPU. 56 of them also run on the GPU,
  through Metal, Vulkan or DirectX 12. No CUDA.
- **Results can stay on the GPU**, and twelve operations take them from there without
  a copy. [The full list](#all-operations) shows which.
- **One wheel for every Python from 3.10 on**, also inside Blender. It needs only
  NumPy.

```sh
pip install crater-mesh
```

The package is `crater-mesh`, and in code it is `crater`. Another project on PyPI is
called `crater` and uses the same import name, so do not install both.

## Quick start

```python
import crater

body = crater.box(width=2, height=2, depth=2)
drill = crater.cylinder(radius=0.5, height=3)

part = crater.subtract(body, drill)
print(part.triangle_count, part.positions.shape)  # float32 (n, 3), shared with the mesh

crater.write_mesh(part, "part.stl")
```

A mesh from your own arrays, and a cutter in another place:

```python
import numpy as np

mesh = crater.Mesh(part.positions, part.indices)

place = np.eye(4)
place[:3, 3] = 0.4, 0.2, 0  # the movement is in the last column
smaller = crater.subtract(mesh, (drill, place))
```

A mesh can also have `normals`, `uvs`, `colors`, `tangents` and `materials`. They
follow their triangles through every cut. A `Mesh` never changes, so Crater keeps
what it prepared for it, and several threads can use it at the same time.

Repair a file:

```python
loose = crater.read_mesh("part.stl")  # STL, OBJ or PLY
fixed = crater.repair(loose)
print(fixed.closed, fixed.holes_filled)
crater.write_mesh(fixed.mesh, "fixed.ply")
```

## On the GPU

`crater.Gpu()` has the same functions. There are three ways to work:

```python
gpu = crater.Gpu()
ball = crater.sphere(segments=256, rings=128)

on_cpu = crater.smooth(ball)  # CPU: NumPy in, NumPy out
back = gpu.smooth(ball)  # GPU to CPU: computed there, returned as NumPy
stays = gpu.smooth(ball, keep=True)  # GPU: the result stays there

copied = stays.numpy()  # copied only when you ask
```

Some operations take a result that is still on the GPU, so nothing is copied in
between:

```python
cut = gpu.subtract(ball, (drill, place), keep=True)
smooth = gpu.smooth(cut, keep=True)
normals = gpu.vertex_normals(smooth)
```

These are `smooth`, `vertex_normals`, `face_normals`, `components`, `curvature`,
`edges`, `sharp_edges`, `triangle_neighbors`, `split` and `move_vertices`, and for a
mesh that `move_vertices` made also `raycast` and `closest_points`. All others stop with an
error that asks for `.numpy()`. Crater never copies behind your back.

Time after a cut that stayed on the GPU, on an Apple M1 Max:

| Triangles | `edges` with a copy | without | `curvature` with a copy | without |
| ---: | ---: | ---: | ---: | ---: |
| 18,000 | 7 ms | 3 ms | 9 ms | 4 ms |
| 280,000 | 44 ms | 6 ms | 112 ms | 8 ms |
| 1.1 million | 169 ms | 18 ms | 456 ms | 26 ms |

Without a GPU that Crater can use, `crater.Gpu()` raises `GpuUnavailableError`. It
never switches to the CPU by itself, and the functions of the module work anyway.

### Meshes that move

`move_vertices` takes positions that are already on the GPU. The result stays there
and is ready for rays and nearest points. Pass the newest mesh in each step, because
it takes over what the last one had prepared:

```python
moved = gpu.move_vertices(ball, gpu.smooth(ball, keep=True))
points = np.random.default_rng(1).normal(size=(1000, 3))
nearest = gpu.closest_points(moved, points)
moved = gpu.move_vertices(moved, ball.positions * 2)
```

### Many meshes

`many` runs one operation on a list of meshes. The settings go to all of them, and a
tuple has the arguments of one call:

```python
meshes = [crater.sphere(radius=1 + i / 100) for i in range(100)]
many_normals = gpu.many(gpu.vertex_normals, meshes)
cuts = gpu.many(gpu.subtract, [(mesh, body) for mesh in meshes])
```

Time per mesh on an Apple M1 Max, for meshes that the GPU has not seen before:

| | One by one | `many` |
| --- | ---: | ---: |
| `subtract`, 400 triangles | 0.65 ms | 0.11 ms |
| `simplify`, 400 triangles | 3.0 ms | 0.8 ms |
| `vertex_normals`, 400 triangles | 1.2 ms | 0.4 ms |
| `smooth`, 400 triangles | 1.3 ms | 1.0 ms |
| `subtract`, 260,000 triangles | 103 ms | 38 ms |
| `vertex_normals`, 260,000 triangles | 77 ms | 73 ms |

Large meshes gain little, except where the CPU helps, as in `subtract` and
`simplify`. `inspect` and `repair` gain nothing, because they check one mesh at a time.

### Live previews

A preview holds both meshes on the GPU. Moving the cutter uploads neither of them
again, and `read_into` fills arrays that you already have:

```python
with gpu.preview("subtract", ball, drill) as preview:
    positions = np.empty((200_000, 3), np.float32)
    indices = np.empty((200_000, 3), np.uint32)
    for x in np.linspace(0, 0.5, 10):
        place[0, 3] = x
        preview.move(place)
        size = preview.read_into(positions=positions, indices=indices)
        # Draw positions[:size.vertices] and indices[:size.triangles].
    result = preview.numpy()  # a mesh of its own, to save or edit
```

`read_into` takes any of `positions`, `normals` and `indices`, and copies only
those. For one million triangles, moving the cutter and reading both arrays takes
3 to 11 ms on an Apple M1 Max, depending on how much of the mesh it cuts away.
[A complete example](https://github.com/UverseLabs/crater/blob/main/packages/python/examples/live_cut.py)
measures it on your computer.

### Memory

The memory on the GPU is freed when the object is deleted, or earlier with
`.close()` or a `with` block. What the GPU prepared for a mesh goes with the mesh,
or with `gpu.release(mesh)`. `crater.clear_cache()` frees what the CPU remembers
from recent Booleans.

## Where a result comes from

`details` collects what the engine knows about its work: the triangle and the vertex
of yours that each new one comes from, and the reports of the Rust library with all
their numbers.

```python
with crater.details() as calls:
    small = crater.simplify(part, ratio=0.5)

source = calls[0].source
print(source.triangles[:5])  # the triangle of `part` that each new one comes from
report = calls[0].report("MeshSimplifyReport")
print(report.achieved_triangle_count, dir(report))
```

A source also has the vertices: the triangle that each one lies on, and the weights
of its corners. `calls` has one entry for each operation inside the block. Without
the block nothing is collected, so it costs no time.

## All operations

**CPU** is `crater.name(…)`, **GPU → CPU** is `gpu.name(…)`, and **stays** is
`gpu.name(…, keep=True)`. **Chains** means that it also takes a mesh that is still
on the GPU.

◐ marks operations where the CPU does a part of the work, always or for some meshes
and settings. ↑ means that the CPU finishes the result and copies it to the GPU.
`uploaded` on every kept result says which it was.

| Operation | What it does | CPU | GPU → CPU | Stays | Chains |
| --- | --- | :-: | :-: | :-: | :-: |
| `subtract`, `union`, `intersect` | Booleans of two or more meshes | ✓ | ◐ | ✓ | |
| `boolean_chain` | Several different Booleans, one after another | ✓ | ✓ | ✓ | |
| `field_boolean` | A Boolean on a grid, for shapes that are not clean; rounds edges | ✓ | ◐ | ✓ | |
| `imprint`, `self_imprint` | Draws the lines where surfaces cross into the mesh | ✓ | | | |
| `split` | Both halves, closed | ✓ | ◐ | ◐ | ✓ |
| `slice`, `slice_layers` | The outlines on one plane or many | ✓ | ◐ | ↑ | |
| `repair` | Joins loose triangles, fills holes, turns faces outwards | ✓ | ◐ | ↑ | |
| `simplify` | Fewer triangles for nearly the same shape | ✓ | ◐ | ◐ | |
| `remesh` | Even triangles of one size | ✓ | | | |
| `subdivide` | More triangles, rounder or in the same shape | ✓ | ◐ | ✓ | |
| `smooth` | Takes noise and steps out of a surface | ✓ | ✓ | ✓ | ✓ |
| `offset` | Moves the surface outwards or inwards | ✓ | ◐ | ◐ | |
| `thicken` | A closed plate from an open surface | ✓ | ◐ | ↑ | |
| `weld` | Joins equal vertices; on the CPU also near ones | ✓ | ◐ | ✓ | |
| `orient` | Turns all faces outwards | ✓ | ◐ | ✓ | |
| `flip` | Turns all faces around | ✓ | | | |
| `deform` | Pulls some vertices, the surface follows | ✓ | ◐ | ◐ | |
| `merge` | Several meshes as one, without cutting | ✓ | ✓ | ✓ | |
| `extract` | Only some of the triangles | ✓ | ✓ | ✓ | |
| `separate` | One mesh for each connected part | ✓ | ◐ | ✓ | |
| `outer_shell` | Only what can be seen from outside | ✓ | | | |
| `volumes` | One mesh for each enclosed space | ✓ | | | |
| `move_vertices` | New positions for an animated mesh, without preparing it again; it stays where the positions are | ✓ | ✓ | ✓ | ✓ |
| `inspect` | Open edges, area, volume and size | ✓ | ◐ | ◐ | |
| `measure` | Centre of mass, edges, tunnels and more | ✓ | | | |
| `raycast` | The first triangle on each ray; chains after `move_vertices` | ✓ | ✓ | ✓ | ✓ |
| `raycast_all` | All triangles on each ray | ✓ | | | |
| `closest_points` | The nearest place on the surface; chains after `move_vertices` | ✓ | ✓ | ✓ | ✓ |
| `contains` | Whether points are inside | ✓ | ✓ | ✓ | |
| `locate` | Whether points are inside, outside or on the surface | ✓ | | | |
| `winding_numbers` | How often the surface goes around each point | ✓ | | | |
| `signed_distances` | Distances to the surface, negative inside | ✓ | ✓ | ✓ | |
| `distance_field` | The same on a grid | ✓ | ✓ | ✓ | |
| `level_set` | The surface of a field | ✓ | ✓ | ✓ | |
| `collisions` | Triangles of two meshes that touch | ✓ | ◐ | ◐ | |
| `contacts` | The same, with the points where they meet | ✓ | | | |
| `self_collisions` | Triangles of one mesh that cut each other | ✓ | | | |
| `intersection_lines`, `self_intersection_lines` | The lines where surfaces cross | ✓ | | | |
| `intersection_network` | The same lines for many meshes at once | ✓ | | | |
| `distance` | The smallest distance between two meshes | ✓ | | | |
| `compare` | How different two surfaces are | ✓ | ◐ | ✓ | |
| `align` | Lays a scan onto a mesh | ✓ | ◐ | ✓ | |
| `components` | Connected parts | ✓ | ✓ | ✓ | ✓ |
| `segment` | Parts between sharp edges | ✓ | ✓ | ✓ | |
| `segment_from` | Parts that grow from triangles you choose | ✓ | ◐ | ◐ | |
| `sharp_edges` | The edges above an angle | ✓ | ✓ | ✓ | ✓ |
| `open_edges` | The rims of holes | ✓ | ◐ | ↑ | |
| `feature_lines` | Sharp, open and material edges as lines, and the patches between them | ✓ | | | |
| `edges`, `triangle_neighbors` | All edges, and the triangles next to each one | ✓ | ◐ | ✓ | ✓ |
| `vertex_neighbors` | Vertices nearby | ✓ | ◐ | ◐ | |
| `curvature` | How strongly the surface bends | ✓ | ✓ | ✓ | ✓ |
| `curvature_directions` | The directions of the strongest and weakest bend | ✓ | | | |
| `geodesic_distances` | The way along the surface | ✓ | ✓ | ✓ | |
| `geodesic_path` | The shortest way between two vertices; on the GPU up to a few percent longer | ✓ | ◐ | ↑ | |
| `nearest_sources` | Which of some vertices is nearest along the surface | ✓ | ◐ | ✓ | |
| `isolines`, `isobands` | Lines and strips of equal values | ✓ | | | |
| `vertex_normals`, `face_normals` | Normals | ✓ | ✓ | ✓ | ✓ |
| `sample_surface` | Evenly spread points | ✓ | ✓ | ✓ | |
| `convex_hull`, `minkowski_sum`, `minkowski_difference` | Convex shapes | ✓ | ◐ | ◐ | |
| `oriented_box` | The box that fits best | ✓ | ◐ | ◐ | |
| `convex_hull_2d`, `triangulate`, `triangulate_points` | Flat outlines and points | ✓ | | | |
| `from_polygons` | A mesh from faces with any number of corners | ✓ | | | |
| `point_neighbors` | The nearest points of a cloud, or all within a distance | ✓ | ✓ | ✓ | |
| `estimate_normals` | Normals for a point cloud | ✓ | ✓ | ✓ | |
| `downsample`, `unique_points` | Fewer points | ✓ | ◐ | ✓ | |
| `outliers` | Points far away from the others | ✓ | ◐ | ◐ | |
| `align_points`, `fit_points`, `compare_points`, `measure_points` | Lays clouds onto each other, and compares and measures them | ✓ | | | |
| `reconstruct` | A surface through scanned points | ✓ | | | |
| `sphere` | A ball | ✓ | ✓ | ✓ | |
| `box`, `plane`, `cylinder`, `cone`, `capsule`, `torus`, `tube`, `extrude`, `revolve` | Other shapes | ✓ | | | |
| `read_mesh`, `write_mesh` | STL, OBJ and PLY files; `gpu.to_ply` writes PLY on the GPU | ✓ | | | |

Every function has type hints and explains its settings: try
`help(crater.simplify)`.

## Limits

**No GPU version.** Operations without a mark under GPU run on the CPU in the Rust
engine as well. It has no GPU code for them.

**Settings that only the CPU has.** The GPU refuses them with an error and never
ignores them:

- `weld`: `distance` and `average`
- `simplify`: `keep_borders`, `keep_seams`, `max_error`, `max_turn`, `min_area`,
  `fast`, `on_edges`, `branching`, `conflicting`, `blend`
- `sample_surface`: `min_distance`, `attempts`, `exact_count`
- `segment`, `segment_from`, `unique_points`: `normal_angle`
- `vertex_neighbors`: `only`, and more than two `rings`
- `geodesic_distances`, `geodesic_path`, `nearest_sources`: `exact`
- `boolean_chain`: `tolerance`, `relative_tolerance`, `flat`, `limits`
- `estimate_normals`: `unoriented`
- `compare`, `outliers`: `limits`

On the GPU, `point_neighbors` finds up to 32 neighbours, `estimate_normals` uses up
to 31 and `outliers` up to 30.

**When a result comes from the CPU.** The GPU part of `simplify` is small, and the
CPU does most of the work. With `keep`, it finishes on the CPU when the mesh has
normals, UVs, colours or materials. `split` stays on the GPU only with `cap=False`
and a mesh of positions and indices. `offset`, `deform` and `collisions` finish on the CPU for
small meshes and wherever the GPU is not sure. `uploaded` is `True` then.

**Chains.** An operation on a `GpuMesh` joins vertices only where they are at exactly
the same place. With a `Mesh`, it can also close tiny gaps. `split` needs
`cap=False`, a mesh with positions only and a plane that cuts it cleanly. `curvature` gives no `details`. `vertex_normals` and
`curvature` have a row for unused vertices too, which `.numpy()` leaves out of a
mesh.

**Not in Python.** You can reach every operation and setting of the Rust engine,
except the ones that only choose how the engine works. Missing are:

- how the engine worked: some of its steps, timings and memory
- one batch for many meshes inside the engine. It has such a batch for a few
  operations, and `many` starts them side by side instead
- 3MF, glTF and the other files that the Crater website opens

Two lists give a reason for everything that is left out:
[functions, settings and choices](https://github.com/UverseLabs/crater/blob/main/packages/js/test/engine.json),
which the JavaScript package shares, and
[fields of results](https://github.com/UverseLabs/crater/blob/main/packages/python/tests/engine.json).
A test fails when the engine gets something that is neither in Python nor in them.

**Details.** They need the mesh on the CPU, so inside `details` a `GpuMesh` gives an
error. With `keep=True` the result comes back to the CPU and is uploaded again. `inspect`, `raycast`, `closest_points`, `distance_field`, `nearest_sources`,
`collisions` and `self_collisions` have no report, because everything the engine says
is already in their result. New shapes such as `sphere` have none either.

**Drawing from GPU memory.** Blender, PyTorch and CuPy cannot use the memory of a
`GpuMesh` yet. Copy it with `.numpy()` or `read_into`.

**Lost attributes.** `smooth` and `simplify` drop tangents. `field_boolean`,
`level_set`, `reconstruct`, `convex_hull` and the Minkowski operations return new
surfaces without UVs, colours or materials. `repair` keeps only the materials.

**Threads.** Several threads can use the CPU functions, one mesh and one `Gpu` at the
same time, because long work releases Python's lock. `close()` waits for the others.

**What is tested.** Every operation and setting, with the GPU compared to the CPU:

| System | Python | GPU |
| --- | --- | --- |
| macOS, Apple M1 Max | 3.10, 3.13, 3.14 | Metal |
| macOS on an Intel processor, emulated | 3.12 | Metal, Apple M1 Max |
| Windows 11, 64-bit Intel and AMD | 3.14 | Vulkan, RTX 4090 |
| Linux (Debian 12), ARM | 3.10, 3.13 | Vulkan, in software only |
| Linux (Debian 12), 64-bit Intel and AMD, emulated | 3.12, 3.13 | none |
| Blender 5.0 on macOS | 3.11 | Metal, a short test only |

Not tested: a real graphics card on Linux, AMD and Intel graphics, DirectX 12, a
real Mac with an Intel processor, and Alpine Linux. The long loops that look for memory leaks
ran on macOS, and on Linux for the CPU functions.

## Errors

Wrong input gives a `ValueError` or a `TypeError` that names the problem, such as
an index out of range or a position that is not a number. The rest are kinds of
`crater.CraterError`:

| Error | Meaning |
| --- | --- |
| `OpenMeshError` | The mesh has holes, so it has no clear inside. Call `repair` first, or pass `allow_open=True`. |
| `GpuUnavailableError` | There is no GPU that Crater can use. |
| `GpuMemoryError` | It did not fit into the memory of the GPU. |
| `GpuLostError` | The GPU stopped. Make a new `Gpu`. |

```python
try:
    crater.subtract(crater.plane(), body)
except crater.OpenMeshError as error:
    print(error)
```

Every operation on a mesh takes `reject`, a list of faults that should be an error
instead of being worked around: `crater.smooth(part, reject=["open", "crossing"])`.

## From source

With Rust and [maturin](https://www.maturin.rs), in `packages/python`:

```sh
maturin build --out dist
pip install dist/*.whl pytest
pytest
```

Leave out `--release`: the package has its own profile for wheels.

MIT licensed. [Source](https://github.com/UverseLabs/crater/tree/main/packages/python) ·
[Rust library](https://crates.io/crates/crater-mesh) ·
[JavaScript package](https://www.npmjs.com/package/@uverse.dev/crater)

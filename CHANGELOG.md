# Changelog

## [Unreleased]

## [1.2.1] - 2026-12-30

The Rust library, the Python package and the C# package. Code written for 1.2.0 keeps working.

### Every package

#### Fixed

- A GPU now keeps the shaders it has prepared. Before, many operations prepared them again on every call. That takes milliseconds when the graphics driver remembers them, but it can take seconds when it does not, for example the first time that someone starts a program. On an RTX 4090 with a new program, every `align` took 1.3 seconds instead of 0.02, and every `level_set` took 23 seconds. Now only the first call takes that long. The results were always right.

### Rust library

#### Fixed

- In debug builds, `scalar_isobands` no longer panics when a triangle names the same vertex twice. Release builds never did.

## JavaScript package 1.3.2 - 2026-12-30

No breaking changes: code written for 1.3.1 keeps working.

### Fixed

- A GPU keeps the shaders it has prepared, as in 1.2.1 above. Before, many operations prepared them again on every call.

## [1.2.0] - 2026-12-30

The Rust library, the Python package and the C# package. Code written for 1.1.1 keeps working, apart from one renamed field in Python's `details`, which is described below.

### Splitting a mesh, in every package

#### Fixed

- A plane through vertices, such as one through the center of a sphere, no longer leaves triangles without area along the cut. In Rust, set `SliceOptions::tolerance` to the new `plane_split_tolerance(&mesh)`. The other packages do this on their own. The exception is a split of a `GpuMesh`, which can still leave such triangles.
- Closing a cut with many outlines or with holes is much faster. A cut near the top of a wavy torus with 496,000 triangles took 25 seconds and now takes a fraction of a second.
- `split_mesh_by_plane_keeping_flat` closes cut faces with holes, and cuts along vertices and edges. Before, only an exact Boolean could do that.

### Rust library

#### Added

- The Cargo features `dx12`, `vulkan`, `metal` and `gles` choose which graphics systems are built in. `gpu` still turns on all of them, and nothing changes if you keep the defaults.
- `gpu_share` copies between Crater and the GPU buffers of another program in the same process, such as a game engine, without the CPU. It works with Metal, DirectX 12 and Vulkan. `GpuEngineBuilder::shared_device` and `GpuMeshDevice::request_shared` open the device of that program.

#### Fixed

- With DirectX 12, `gpu_geodesic` left vertices out, so distances were infinite and paths were missing. It affects Windows computers without Vulkan, also in the Python package. Vulkan and Metal always gave the right result.
- With DirectX 12, smoothing a mesh that is only on the GPU, some kinds of splitting and `prepare_resident_simplifier` failed with an error.

### C interface

#### Added

- `crates/crater-c`, a C library and a header with the same operations. The header works in C++, too. It can also share GPU buffers with a game engine.

### Python package

#### Fixed

- In `details`, two kinds of intersection sources lost the kind of the report itself, because one of their fields has the same name. That field is now `contact_kind`.

### C# package

#### Changed

- The package brings Microsoft's shader compiler for DirectX 12. With it `new Gpu()` takes about 3 seconds instead of 20.

#### Fixed

- `GpuPreview.HasMaterials` was always `false`, also when the result had materials.

## JavaScript package 1.3.1 - 2026-12-30

No breaking changes: code written for 1.3.0 keeps working.

### Fixed

- `split` through vertices, such as through the center of a sphere, no longer leaves triangles without area along the cut. A split of a mesh that is only on the GPU can still leave some.
- `split` closes a cut with many outlines or with holes much faster. A cut near the top of a wavy torus with 496,000 triangles took 25 seconds in the Rust library and now takes a fraction of a second.

## C# package 1.1.1 - 2026-12-30

The first version, with the engine of the Rust library 1.1.1 and most of the changes that are listed under 1.2.0 above. The ones to splitting came later.

### Added

- `Crater.Mesh`, a package for .NET with all 96 operations on the CPU and 56 of them on the GPU. Results can stay on the GPU, and twelve operations take them from there. Every operation also has an `Async` version. The [README](packages/csharp/README.md) lists what the engine has and the package does not.
- `GpuPlugin` lets your own GPU code override every operation, also the 40 that Crater has only on the CPU. Without a plugin these throw a `NoGpuVersionException`.
- `new Gpu(device)` opens the graphics device of a game engine with Metal, DirectX 12 or Vulkan. `CopyTo` then writes results into its vertex and index buffers, and `FromBuffers` reads meshes from there, all on the GPU.

## [1.1.1] - 2026-12-29

No breaking changes: code written for 1.1.0 compiles unchanged.

### Rust library

#### Added

- `close_mesh` closes every hole of a mesh, curved ones too, and says where its triangles and vertices went. The npm package already did this in `repair`.
- `RefittableMeshQuery` and `RefitTopology` implement `Clone` and `Debug`.

#### Changed

- Components, sharp edges, curvature, smoothing and splitting on the GPU prepare a second mesh faster, because the device keeps the compiled shaders.

#### Fixed

- `simplify_packed_async`, which simplifies on the GPU and leaves the result there, never ended outside of a browser.

### Python package, the first version

`crater-mesh` for Python 3.10 and newer: 96 operations with NumPy arrays on the CPU, 56 of them also on the GPU. Results can stay on the GPU, and twelve operations take them from there without a copy. `many` runs an operation on a list of meshes, and `details` tells where every triangle and vertex of a result comes from, with the reports of the Rust library. [Quick start, table and limits](packages/python/README.md).

## JavaScript package 1.3.0 - 2026-12-29

No breaking changes: code written for 1.2.0 keeps working.

### Added

- `simplify`: `branching` and `conflicting` say what happens to vertices where the surface branches or where triangles disagree about the outside. `minArea` leaves out steps that make a triangle too small, `blend: false` keeps original UVs and colours instead of mixing them, and `keepUnused` keeps vertices that no triangle uses.
- `compare`: `oneWay` measures only from the first mesh to the second, on the CPU and the GPU.
- `distance`: `exact` rounds only the result, and `limits` allows larger meshes.
- `contains`: `onSurface` marks points that lie on the surface.
- `align` on the GPU: a result that stays there also has `rms` and `converged`.
- `orientedBox`: `limits` allows shapes with more faces when `tight` is set, on the CPU and the GPU.

`keepUnused` also works with the GPU. The GPU refuses the other new settings of `simplify`, and `onSurface`, with an error.

### Changed

- `components`, `sharpEdges`, `curvature`, `smooth` and `split` on the GPU start faster on every mesh after the first one.

### Fixed

- The README of 1.2.0 said that the package has every setting of the Rust engine, but the ones above were missing. The test that compares the two now reads the whole engine, and it also runs on Windows.
- `orientedBox` gives an error for a setting that does not exist, as the other operations do.
- `maxTurn` and `maxBend` outside of their range give an error that names them. `maxBend` below 0 was accepted before.
- `align` on the GPU uses the normals of the target when it has some, as the CPU does. It ignored them before, so results can change a little. `normals: 'smooth'` gave an error there.
- A result of `closestPoints` that stays on the GPU no longer changes when the mesh moves on with `moveVertices` before you read it.
- A `tolerance` or `relativeTolerance` below 0 gives an error everywhere. `collisions`, `distance`, `booleanChain`, `outerShell` and others accepted it before.

### Not in JavaScript yet

- Python's `details` and `many`: where every triangle and vertex of a result comes from, the reports of the Rust library, and one call for many meshes.
- `moveVertices` takes arrays only. The Rust engine can also move a mesh straight from a buffer on the GPU.

## [1.1.0] - 2026-12-29

No breaking changes: code written for 1.0.0 compiles unchanged.

### Added

- Async versions of the functions that wait for the GPU on the calling thread: `prepare_surface_inputs_async`, `prepare_mesh_cleanup_async` and `prepare_plane_slicer_async`, `wait_resident_async` of `GpuRepairDiagnosis` and `GpuLeanRepair`, and `submit_async` and `submit_resident_async` of the registrations and their batches. They give the thread back while the GPU works and return the same results.

## [1.0.1] - 2026-12-29

No breaking changes: code written for 1.0.0 compiles unchanged.

### Added

- `arrange_intersection_rounded`, `arrange_self_intersection_rounded` and `trace_nary_mesh_intersection_rounded` also give a result where rounding the new points to `f32` leaves triangles without area.
- `GpuEngine::select_surface_instances` returns which source triangles an exact Boolean keeps and the new triangles along the cut, for renderers that hold the inputs with their attributes.
- `split_mesh_by_plane_keeping_flat` cuts and closes dense meshes that `split_mesh_by_plane` refuses to cap. It keeps the triangles that rounding leaves without area.
- `GpuPreparedMeshQuery::first_hits` leaves the nearest hit of each ray in GPU buffers. `GpuEngine::mesh_device` runs the other GPU operations on the engine's own device, and in the browser `preview_queue` returns the queue of a preview.

### Fixed

- A Boolean that puts more than 1,024 points on one flat triangle no longer takes so long that it seems to hang.

### Changed

- Native `async` GPU functions no longer block their thread while the GPU works, and a dropped future leaves the prepared objects usable. Before, almost every such wait held the thread. CPU steps still run on the calling thread, and functions that are not `async` still wait on it.
- On the web, `GpuEngine` asks for the device features that a renderer may need, such as compressed textures.

## JavaScript package 1.0 to 1.2.0 - 2026-12-28

### Added

- `packages/js`: the JavaScript package `@uverse.dev/crater`. Booleans, repair, simplification, splitting, slicing, rays, nearest points and STL, OBJ and PLY files, in a background worker or in Node. `@uverse.dev/crater/three` takes and returns three.js meshes and keeps their UVs, colours and materials.
- `@uverse.dev/crater` 1.1.0: live Booleans on WebGPU. `/three-gpu` draws the result in three.js from GPU memory, `/gpu` hands out the buffers, and both copy the result back to the CPU on request. The GPU code is a second WebAssembly file that is loaded only when it is used.
- `@uverse.dev/crater` 1.2.0: 72 more operations, 85 in all, among them remeshing, smoothing, offsets, hulls, distances, curvature, collisions, registration and point clouds. 56 of the 85 run on the GPU too, 51 can leave their result there, and all have three.js helpers. `toGpuGeometry` draws such results in three.js without a copy. The package's README lists what runs where, and what is not in JavaScript. A setting that does not exist is an error.
- `@uverse.dev/crater` 1.2.0: the engine's settings, tolerances and size limits, `reject` for meshes with faults, and more details in the results, such as the old triangle of each repaired one, the kind of every crossing, or the scan points behind each vertex of `reconstruct`.

### Fixed

- `@uverse.dev/crater`: `split` closes some cuts that it could not close before, and a cut with more than 1,024 points on one flat triangle no longer hangs.
- `@uverse.dev/crater`: `repair` keeps the materials.
- `@uverse.dev/crater`: when the graphics card fails during a cut, there is an error with the code `gpu-failed`. Before, the result could be wrong without a word.

### Changed

- The WebAssembly file of `@uverse.dev/crater` grew to 2.1 MB with gzip, the one for the GPU to 3.4 MB.
- `@uverse.dev/crater` puts normals, UVs, colours and materials back faster after a cut.

## [1.0.0] - 2026-12-23

The first stable release. The library code is the same as in 0.9.0. From here on, breaking public API changes advance the major version.

## [0.9.0] - 2026-12-22

During the 0.x series, breaking public API changes advance the minor version.

### Changed

- Crater is open source under the MIT License, for this release and every earlier commit. It was previously PolyForm Noncommercial with a separate commercial licence.
- Renamed the Rust mesh format variant `MeshFileFormat::BoolComputeBinary` to `MeshFileFormat::CraterBinary`. Update format selections and match arms to use the new name. Imports accept both `BCMESH01` and `BCMESH02`, and exports continue to write `BCMESH02`.
- Native benchmark tuning and diagnostic overrides require the `screen` Cargo feature. `CRATER_GPU_LIMITS` and its legacy alias remain available for device limit selection.
- Surface Booleans now use the exact plan for vertex channels, oriented sheets and far-offset inputs. A finite oriented sheet that cannot be certified to cover the cut returns `Error::UnsupportedSheetExtent`.
- Transferred Boolean previews retain generated vertex channels. Geometry-only version 2 previews remain readable.
- Per-side domain decomposition now distinguishes nearly parallel faces around a shared edge using exact orientation predicates.

### Added

- `TopologyReport::is_closed_oriented` is public: the surface Boolean's guarantee, which allows the zero-area triangles that `f32` rounding can leave.
- Examples: `boolean`, `gpu_boolean`, `repair_stl`, `simplify_lods`, `slice_layers` and `convert`.

### Fixed

- After `GpuResidentPlaneSplit::download_all` returned an error, the next split could fail because another member's readback buffer was still mapped.
- GPU surface area, volume and other double-f32 results lost precision on Metal, whose compiler reordered the error terms. Area and volume again equal their CPU definition bit for bit.
- Generated spheres are the same on every platform: their sines and cosines are rounded from f64, not taken from the platform's f32 math library.
- `face_normals` returned uninitialized values for meshes on the packed path (medium sizes) on processors other than x86, such as Apple Silicon.
- GPU crease extraction could drop creases at the exact threshold angle on Metal, where neighbouring host records overwrote each other.
- Completing a downloaded or resident simplification seed now honors `SimplifyStrategy::ParallelIndependentSet` and its constraint policies. These calls previously ran sequential greedy simplification.

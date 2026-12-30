# Crater for C#

[![NuGet](https://img.shields.io/nuget/v/Crater.Mesh.svg)](https://www.nuget.org/packages/Crater.Mesh)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/UverseLabs/crater/blob/main/LICENSE)

Fast mesh geometry for .NET: cut, join, repair, simplify, remesh, smooth, slice and
measure 3D models, on the CPU and the GPU. Crater is one of the fastest mesh
libraries. On an RTX 4090 its Rust engine cuts two meshes in 12.8 ms, where the next
library in [our comparison](https://github.com/UverseLabs/crater#benchmarks) needs
56.3 ms. This package runs the same engine. With a million triangles on an Apple M1
Max, C# adds about 2 ms to `Subtract` with a moving cutter, on the CPU and the GPU.

- **Solid results.** Booleans use exact decisions. Closed models that do not cross
  themselves give a closed result, with no tolerance to tune.
- **CPU or GPU.** All 96 operations run on the CPU. 56 of them also run on the GPU,
  through Metal, Vulkan or DirectX 12. No CUDA.
- **Results can stay on the GPU**, and twelve operations take them from there without
  a copy. [The full list](#all-operations) shows which.
- **Your own GPU code fits in.** [A plugin](#plugins) can override every operation, also
  the 40 that Crater has only on the CPU.
- **netstandard2.1**, no dependencies, and no code that is generated at run time.

```sh
dotnet add package Crater.Mesh
```

## Quick start

```csharp
using System.Numerics;
using Crater;

using Mesh body = Cpu.Box(2, 2, 2);
using Mesh drill = Cpu.Cylinder(radius: 0.5, height: 3);

using Mesh part = Cpu.Subtract(body, drill);
Console.WriteLine($"{part.TriangleCount} triangles, the first corner is {part.Positions[0]}");

part.Write("part.stl");
```

Unity, Godot and some other libraries have a `Mesh`, too. When the compiler reports an
ambiguous reference (CS0104), write `Crater.Mesh`, or put `using Mesh = Crater.Mesh;` at
the top of the file. The same works for `Cpu` and `Gpu`.

A mesh from your own arrays, and a cutter in another place:

```csharp
Vector3[] positions = part.Positions.ToArray();
uint[] indices = part.Indices.ToArray();
using var mesh = new Mesh(positions, indices);

var place = Matrix4x4.CreateTranslation(0.4f, 0.2f, 0);
using Mesh smaller = Cpu.Subtract(mesh, (drill, place));
```

`new Mesh` takes arrays, spans or pointers, and makes one copy. A mesh can also have
normals, UVs, colours, tangents and materials. They follow their triangles through
every cut. A `Mesh` never changes, so Crater keeps what it prepared for it, and
several threads can use it at the same time.

Repair a file, with a setting:

```csharp
using Mesh loose = Mesh.Read("part.stl"); // STL, OBJ or PLY
using var repaired = Cpu.Repair(loose, new RepairSettings { Holes = Holes.Flat });
Console.WriteLine($"closed: {repaired.Closed}, holes filled: {repaired.HolesFilled}");
repaired.Mesh.Write("fixed.ply");
```

A setting that you leave out keeps the default of the engine.

## On the GPU

A `Gpu` has the same methods. There are three ways to work:

```csharp
using var gpu = new Gpu(); // GpuUnavailableException without a GPU
using Mesh ball = Cpu.Sphere(1, 256, 128);

using Mesh onCpu = Cpu.Smooth(ball);         // CPU
using Mesh back = gpu.Smooth(ball);          // GPU to CPU: computed there, copied back
using GpuMesh stays = gpu.Kept.Smooth(ball); // GPU: the result stays there

using Mesh copied = stays.ToMesh();          // copied only when you ask
```

Some operations take a result that is still on the GPU, so nothing is copied in
between:

```csharp
using GpuMesh cut = gpu.Kept.Subtract(ball, (drill, place));
using GpuMesh smooth = gpu.Kept.Smooth(cut);
using Values<Vector3> normals = gpu.VertexNormals(smooth);
```

These are `Smooth`, `VertexNormals`, `FaceNormals`, `Components`, `Curvature`,
`Edges`, `SharpEdges`, `TriangleNeighbors`, `Split` and `MoveVertices`, and for a mesh
that `MoveVertices` made also `Raycast` and `ClosestPoints`. Everything else throws a
`GpuChainException` for a `GpuMesh`, unless [a plugin](#plugins) can do it. Crater never
copies behind your back.

A `Gpu` has the 40 operations without a GPU version, too. They throw a
`NoGpuVersionException` until a plugin brings one, and never run on the CPU instead.

Without a GPU that Crater can use, `new Gpu()` throws `GpuUnavailableException`. It
never switches to the CPU by itself, and `Cpu` works anyway.

### Async

Every operation has an `Async` version, also on the GPU. It runs in the background
and takes a copy of your arrays first, so you can go on using them:

```csharp
using Mesh small = await Cpu.SimplifyAsync(ball, new SimplifySettings { Ratio = 0.5 });
using GpuMesh later = await gpu.Kept.SubtractAsync(small, drill);
```

A `CancellationToken` stops a call that has not begun. One that runs goes on to its
end.

### Meshes that move

`MoveVertices` takes positions that are already on the GPU. The result stays there
and is ready for rays and nearest points. Pass the newest mesh in each step, because
it takes over what the last one had prepared:

```csharp
Vector3[] points = { new(2, 0, 0), new(0, 3, 0) };
using GpuMesh moved = gpu.Kept.MoveVertices(ball, stays);
using NearestPoints nearest = gpu.ClosestPoints(moved, points);
using GpuMesh next = gpu.Kept.MoveVertices(moved, ball.Positions);
```

### Many meshes

`gpu.Many()` collects calls, and the GPU works on them at the same time. That helps
with many small meshes:

```csharp
Mesh[] meshes = Enumerable.Range(1, 100).Select(i => Cpu.Sphere(i / 100.0)).ToArray();
using GpuMany many = gpu.Many();
Pending<Values<Vector3>>[] pending = meshes.Select(one => many.VertexNormals(one)).ToArray();
many.Run();
Console.WriteLine(pending[99].Result[0]);
```

It has the 13 operations for which the engine can do this: `Smooth`,
`VertexNormals`, `FaceNormals`, `Components`, `Curvature`, `Segment`, `SharpEdges`,
`GeodesicDistances`, `SampleSurface`, `SignedDistances`, `Raycast`, `ClosestPoints`
and `Contains`. For the others, start several `Async` calls.

### Live previews

A preview holds both meshes on the GPU. Moving the cutter uploads neither of them
again, and `CopyTo` fills memory that you already have:

```csharp
using GpuPreview preview = gpu.Preview(BooleanOperation.Subtract, ball, drill);
var frame = new Vector3[200_000];
var corners = new uint[600_000];
for (int i = 0; i < 10; i++)
{
    preview.Move(Matrix4x4.CreateTranslation(i * 0.05f, 0, 0));
    preview.CopyTo(new MeshMemory { Positions = frame, Indices = corners });
    // Draw preview.VertexCount positions and 3 * preview.TriangleCount indices.
}
using Mesh result = preview.ToMesh(); // a mesh of its own, to save or edit
```

[A complete example](https://github.com/UverseLabs/crater/blob/main/packages/csharp/examples/LiveCut/Program.cs)

### In the buffers of a game engine

Crater can open the graphics device of a game engine or renderer in the same process.
It then writes results straight into the engine's vertex and index buffers, and reads
meshes from there:

```csharp
static ulong Show(IntPtr device, IntPtr vertices, IntPtr indices, IntPtr fence, Mesh ball, Mesh drill)
{
    using var gpu = new Gpu(new GpuDevice(GpuSystem.DirectX12, device)); // keep it in a real program
    using GpuMesh cut = gpu.Kept.Subtract(ball, drill);
    cut.CopyTo(new GpuBuffers
    {
        Positions = new GpuRows(vertices, offset: 0, stride: 32), // a vertex has 32 bytes
        Normals = new GpuRows(vertices, offset: 12, stride: 32),
        Indices = new GpuRows(indices),
    }, signal: new GpuEvent(fence, 1));
    return 1; // draw when the fence has this value
}
```

| | Metal | DirectX 12 | Vulkan |
|---|---|---|---|
| Device | `id<MTLDevice>` | `ID3D12Device*` | `VkDevice` from `GpuDevice.CreateVulkan` |
| Buffer | `id<MTLBuffer>` | `ID3D12Resource*` | `VkBuffer` |
| Event | `id<MTLSharedEvent>` | `ID3D12Fence*` | timeline `VkSemaphore` |

- `GpuMesh`, `GpuPreview` and `GpuResult` have `CopyTo` for buffers, and
  `gpu.Kept.FromBuffers` makes a `GpuMesh` from yours. Nothing goes through the CPU. The
  GPU copies the arrays once, so the buffers stay yours and Crater never holds on to them.
- `cut.VertexCount` and `cut.TriangleCount` say how large the buffers have to be. Indices
  can have 16 or 32 bits, and colours 8 or 32. What is between the rows stays as it was.
- With `signal`, `CopyTo` returns at once, and your queue waits for the event. Without
  it, `CopyTo` waits until the copy is there. `wait` is for the other direction: Crater's
  queue waits until your GPU work is done.
- Everything that Crater does after a `wait` waits, too. Submit the work that reaches the
  event first, and only then call something in Crater that brings a result back to the
  CPU. Otherwise both wait forever.
- The buffers and events have to live until the copy is done.
- With Vulkan, Crater needs a queue of its own. Call `GpuDevice.CreateVulkan` where the
  engine calls `vkCreateDevice`, with the same arguments. One `Gpu` can use such a device
  at a time.

On an RTX 4090, 4 million triangles are in the engine's buffers after 1.5 ms with Vulkan
and 4.2 ms with DirectX 12. Only reading them into the CPU takes about 55 ms, and an
upload would follow. A call costs about 0.1 ms with Vulkan and 1 ms with DirectX 12, so a
mesh with a few thousand triangles gains nothing.

## Plugins

A plugin brings your own GPU code, such as the compute shaders of a game engine. It
overrides the operations that it has, and everybody calls them as before. This one adds
`Locate`, which Crater has only on the CPU, with distances from the GPU:

```csharp
sealed class LocatePlugin : GpuPlugin
{
    public override Values<byte> Locate(Mesh mesh, Points points, double onSurface, LocateSettings? settings = null)
    {
        if (settings != null) throw new NotSupportedException("LocatePlugin has no settings");
        using Values<float> distances = Gpu.SignedDistances(mesh, points);
        var places = new byte[points.Count]; // 0 is outside
        for (int i = 0; i < places.Length; i++)
        {
            if (Math.Abs(distances[i]) <= onSurface) places[i] = 2;
            else if (distances[i] < 0) places[i] = 1;
        }
        return new Values<byte>(places);
    }
}
```

```csharp
gpu.Use(new LocatePlugin());
using Values<byte> located = gpu.Locate(ball, new[] { new Vector3(0, 0, 0), new Vector3(0, 3, 0) }, 0.001);
Console.WriteLine($"{located[0]} {located[1]}"); // 1 0
```

- `GpuPlugin` has every method of `gpu`, and with `Keep` before the name every method of
  `gpu.Kept`: `KeepRemesh` is `gpu.Kept.Remesh`.
- The normal and the `Async` method are apart, and so are the ones for a `Mesh` and for a
  `GpuMesh`. Override each one that you have. The others go on to the plugin before, and
  then to Crater. `base.Locate(…)` does the same.
- When your code runs on the graphics device that you gave to `new Gpu(device)`, `CopyTo`
  and `FromBuffers` bring meshes from Crater and back without the CPU.
- A result can stay in your own GPU memory. Derive from `PluginMesh` or `PluginResult<T>`,
  and return `new GpuMesh(own)` or `new GpuResult<T>(own)`. `Plugin` gives you your object
  back when it comes in again. The operations of Crater cannot read such a mesh, and
  throw a `GpuChainException`.
- Booleans and other operations on several meshes pass a `Placed`. Its `GpuMesh` is set
  when the mesh is only on the GPU.
- `Many`, `Preview` and `Details` do not use plugins.

## Memory

Meshes and results are `IDisposable`. `using` frees them at once, and the garbage
collector frees the rest later. Crater tells it the size of every `Mesh` and every result
that is one array, from 64 KB on, so that it runs in time. It does not know the size of
other results, or of anything on the GPU. So use `using` wherever you make many, above all
for `GpuMesh`, `GpuResult` and `GpuPreview`.

`mesh.Positions` and the other `Values` look into the memory of Crater without a
copy. `Span` gives you a view, `ToArray` a copy, and `CopyTo` writes into your own
memory. After `Dispose` of the mesh they throw an `ObjectDisposedException`. A `Span`
that you took before cannot notice that, so do not keep it longer than the mesh.

What the GPU prepared for a mesh goes with the mesh, or with `gpu.Release(mesh)`.
`Cpu.ClearCache()` frees what the CPU remembers from recent Booleans.

## Where a result comes from

`Details.Collect` tells what the engine knows about its work: the triangle and the
vertex of yours that each new one comes from, and the reports of the Rust library
with all their numbers.

```csharp
var calls = Details.Collect(() => Cpu.Simplify(ball, new SimplifySettings { Ratio = 0.5 }).Dispose());
Console.WriteLine(calls[0].Source.Triangles[0]); // the triangle of `ball` it comes from
var report = calls[0].Report<Crater.Reports.MeshSimplifyReport>();
Console.WriteLine(report.AchievedTriangleCount);
```

## All operations

**CPU** is `Cpu.Name(…)`, **GPU → CPU** is `gpu.Name(…)`, and **stays** is
`gpu.Kept.Name(…)`. **Chains** means that it also takes a mesh that is still on the
GPU.

◐ marks operations where the CPU does a part of the work, always or for some meshes
and settings. ↑ means that the CPU finishes the result and copies it to the GPU.
`Uploaded` on every kept result says which it was.

| Operation | What it does | CPU | GPU → CPU | Stays | Chains |
| --- | --- | :-: | :-: | :-: | :-: |
| `Subtract`, `Union`, `Intersect` | Booleans of two or more meshes | ✓ | ◐ | ✓ | |
| `BooleanChain` | Several different Booleans, one after another | ✓ | ✓ | ✓ | |
| `FieldBoolean` | A Boolean on a grid, for shapes that are not clean; rounds edges | ✓ | ◐ | ✓ | |
| `Imprint`, `SelfImprint` | Draws the lines where surfaces cross into the mesh | ✓ | | | |
| `Split` | Both halves, closed | ✓ | ◐ | ◐ | ✓ |
| `Slice`, `SliceLayers` | The outlines on one plane or many | ✓ | ◐ | ↑ | |
| `Repair` | Joins loose triangles, fills holes, turns faces outwards | ✓ | ◐ | ↑ | |
| `Simplify` | Fewer triangles for nearly the same shape | ✓ | ◐ | ◐ | |
| `Remesh` | Even triangles of one size | ✓ | | | |
| `Subdivide` | More triangles, rounder or in the same shape | ✓ | ◐ | ✓ | |
| `Smooth` | Takes noise and steps out of a surface | ✓ | ✓ | ✓ | ✓ |
| `Offset` | Moves the surface outwards or inwards | ✓ | ◐ | ◐ | |
| `Thicken` | A closed plate from an open surface | ✓ | ◐ | ↑ | |
| `Weld` | Joins equal vertices; on the CPU also near ones | ✓ | ◐ | ✓ | |
| `Orient` | Turns all faces outwards | ✓ | ◐ | ✓ | |
| `Flip` | Turns all faces around | ✓ | | | |
| `Deform` | Pulls some vertices, the surface follows | ✓ | ◐ | ◐ | |
| `Merge` | Several meshes as one, without cutting | ✓ | ✓ | ✓ | |
| `Extract` | Only some of the triangles | ✓ | ✓ | ✓ | |
| `Separate` | One mesh for each connected part | ✓ | ◐ | ✓ | |
| `OuterShell` | Only what can be seen from outside | ✓ | | | |
| `Volumes` | One mesh for each enclosed space | ✓ | | | |
| `MoveVertices` | New positions for an animated mesh, without preparing it again; it stays where the positions are | ✓ | ✓ | ✓ | ✓ |
| `Inspect` | Open edges, area, volume and size | ✓ | ◐ | ◐ | |
| `Measure` | Centre of mass, edges, tunnels and more | ✓ | | | |
| `Raycast` | The first triangle on each ray; chains after `MoveVertices` | ✓ | ✓ | ✓ | ✓ |
| `RaycastAll` | All triangles on each ray | ✓ | | | |
| `ClosestPoints` | The nearest place on the surface; chains after `MoveVertices` | ✓ | ✓ | ✓ | ✓ |
| `Contains` | Whether points are inside | ✓ | ✓ | ✓ | |
| `Locate` | Whether points are inside, outside or on the surface | ✓ | | | |
| `WindingNumbers` | How often the surface goes around each point | ✓ | | | |
| `SignedDistances` | Distances to the surface, negative inside | ✓ | ✓ | ✓ | |
| `DistanceField` | The same on a grid | ✓ | ✓ | ✓ | |
| `LevelSet` | The surface of a field | ✓ | ✓ | ✓ | |
| `Collisions` | Triangles of two meshes that touch | ✓ | ◐ | ◐ | |
| `Contacts` | The same, with the points where they meet | ✓ | | | |
| `SelfCollisions` | Triangles of one mesh that cut each other | ✓ | | | |
| `IntersectionLines`, `SelfIntersectionLines` | The lines where surfaces cross | ✓ | | | |
| `IntersectionNetwork` | The same lines for many meshes at once | ✓ | | | |
| `Distance` | The smallest distance between two meshes | ✓ | | | |
| `Compare` | How different two surfaces are | ✓ | ◐ | ✓ | |
| `Align` | Lays a scan onto a mesh | ✓ | ◐ | ✓ | |
| `Components` | Connected parts | ✓ | ✓ | ✓ | ✓ |
| `Segment` | Parts between sharp edges | ✓ | ✓ | ✓ | |
| `SegmentFrom` | Parts that grow from triangles you choose | ✓ | ◐ | ◐ | |
| `SharpEdges` | The edges above an angle | ✓ | ✓ | ✓ | ✓ |
| `OpenEdges` | The rims of holes | ✓ | ◐ | ↑ | |
| `FeatureLines` | Sharp, open and material edges as lines, and the patches between them | ✓ | | | |
| `Edges`, `TriangleNeighbors` | All edges, and the triangles next to each one | ✓ | ◐ | ✓ | ✓ |
| `VertexNeighbors` | Vertices nearby | ✓ | ◐ | ◐ | |
| `Curvature` | How strongly the surface bends | ✓ | ✓ | ✓ | ✓ |
| `CurvatureDirections` | The directions of the strongest and weakest bend | ✓ | | | |
| `GeodesicDistances` | The way along the surface | ✓ | ✓ | ✓ | |
| `GeodesicPath` | The shortest way between two vertices; on the GPU up to a few percent longer | ✓ | ◐ | ↑ | |
| `NearestSources` | Which of some vertices is nearest along the surface | ✓ | ◐ | ✓ | |
| `Isolines`, `Isobands` | Lines and strips of equal values | ✓ | | | |
| `VertexNormals`, `FaceNormals` | Normals | ✓ | ✓ | ✓ | ✓ |
| `SampleSurface` | Evenly spread points | ✓ | ✓ | ✓ | |
| `ConvexHull`, `MinkowskiSum`, `MinkowskiDifference` | Convex shapes | ✓ | ◐ | ◐ | |
| `OrientedBox` | The box that fits best | ✓ | ◐ | ◐ | |
| `ConvexHull2D`, `Triangulate`, `TriangulatePoints` | Flat outlines and points | ✓ | | | |
| `FromPolygons` | A mesh from faces with any number of corners | ✓ | | | |
| `PointNeighbors` | The nearest points of a cloud, or all within a distance | ✓ | ✓ | ✓ | |
| `EstimateNormals` | Normals for a point cloud | ✓ | ✓ | ✓ | |
| `Downsample`, `UniquePoints` | Fewer points | ✓ | ◐ | ✓ | |
| `Outliers` | Points far away from the others | ✓ | ◐ | ◐ | |
| `AlignPoints`, `FitPoints`, `ComparePoints`, `MeasurePoints` | Lays clouds onto each other, and compares and measures them | ✓ | | | |
| `Reconstruct` | A surface through scanned points | ✓ | | | |
| `Sphere` | A ball | ✓ | ✓ | ✓ | |
| `Box`, `Plane`, `Cylinder`, `Cone`, `Capsule`, `Torus`, `Tube`, `Extrude`, `Revolve` | Other shapes | ✓ | | | |
| `Mesh.Read`, `mesh.Write` | STL, OBJ and PLY files; `gpu.ToPly` writes PLY on the GPU | ✓ | | | |

Your editor shows what each setting does.

## Errors

| Exception | Meaning |
| --- | --- |
| `InvalidInputException` | An argument or a setting makes no sense, such as an index out of range. |
| `OpenMeshException` | The mesh has holes, so it has no clear inside. Call `Repair` first, or set `AllowOpen`. |
| `GpuUnavailableException` | There is no GPU that Crater can use. |
| `NoGpuVersionException` | Crater has this only on the CPU. Call `Cpu` instead, or use a plugin. |
| `GpuMemoryException` | It did not fit into the memory of the GPU. |
| `GpuLostException` | The GPU stopped. Make a new `Gpu`. |
| `GpuChainException` | This cannot go on with a mesh that is only on the GPU. Call `ToMesh()` first. |

They are all kinds of `CraterException`. A file that cannot be opened gives an
`IOException`.

```csharp
using Mesh open = Cpu.Plane();
try
{
    Cpu.Subtract(open, drill);
}
catch (OpenMeshException error)
{
    Console.WriteLine(error.Message);
}
```

Every operation on a mesh takes `Reject`, the faults that should be an error instead
of being worked around: `new SmoothSettings { Reject = Defects.Open | Defects.Crossing }`.

## Limits

**No GPU version.** 40 operations have no mark under GPU, because the Rust engine has no
GPU code for them either. A `Gpu` has their methods, but they only throw a
`NoGpuVersionException` until [a plugin](#plugins) overrides them.

**Sharing with a game engine.** DirectX 11 and OpenGL cannot do it, and `new Gpu(device)`
throws a `GpuUnavailableException`. An engine that has already created its Vulkan device
without `CreateVulkan` cannot share it either, and some integrated and mobile GPUs have
no second Vulkan queue for Crater. `CreateVulkan` then throws an error. Operations take meshes from your buffers,
but points and other arrays come from the CPU. Vulkan does not tell Crater what a
buffer may be used for, so a missing `TRANSFER_SRC` or `TRANSFER_DST` is not an error
there. An engine with DirectX 12 should also bring the faster
compiler that is described below.

**Settings that only the CPU has.** The GPU refuses them with an error and never
ignores them:

- `Weld`: `Distance` and `Average`
- `Simplify`: `KeepBorders`, `KeepSeams`, `MaxError`, `MaxTurn`, `MinArea`,
  `Fast`, `OnEdges`, `Branching`, `Conflicting`, `Blend`
- `SampleSurface`: `MinDistance`, `Attempts`, `ExactCount`
- `Segment`, `SegmentFrom`, `UniquePoints`: `NormalAngle`
- `VertexNeighbors`: `Only`, and more than two `Rings`
- `GeodesicDistances`, `GeodesicPath`, `NearestSources`: `Exact`
- `BooleanChain`: `Tolerance`, `RelativeTolerance`, `Flat`, `Limits`
- `EstimateNormals`: `Unoriented`
- `Compare`, `Outliers`: `Limits`

On the GPU, `PointNeighbors` finds up to 32 neighbours, `EstimateNormals` uses up to
31 and `Outliers` up to 30.

**When a result comes from the CPU.** The GPU part of `Simplify` is small, and the
CPU does most of the work. With `Kept`, it finishes on the CPU when the mesh has
normals, UVs, colours or materials. `Split` stays on the GPU only with `Cap = false`
and a mesh of positions and indices. `Offset`, `Deform` and `Collisions` finish on
the CPU for small meshes and wherever the GPU is not sure. `Uploaded` is `true` then.

**Chains.** An operation on a `GpuMesh` joins vertices only where they are at exactly
the same place. With a `Mesh`, it can also close tiny gaps. `Split` needs
`Cap = false`, a mesh with positions only and a plane that cuts it cleanly.
`Curvature` gives no details. `VertexNormals` and `Curvature` have a row for unused
vertices too, which `ToMesh()` leaves out of a mesh.

**Details.** They need the mesh on the CPU, so inside `Details.Collect` a `GpuMesh`
gives an error, and so does every `Async` method. A `GpuPreview` tells nothing. With
`Kept` the result comes back to the CPU and is uploaded again. `Inspect`, `Raycast`,
`ClosestPoints`, `DistanceField`, `NearestSources`, `Collisions` and `SelfCollisions`
have no report, because everything the engine says is already in their result.

**Not in C#.** You can reach every operation and setting of the Rust engine, except
the ones that only choose how the engine works. Missing are:

- how the engine worked: some of its steps, timings and memory
- 3MF, glTF and the other files that the Crater website opens
- Crater's own buffers on the GPU. `CopyTo` copies them into yours

[This list](https://github.com/UverseLabs/crater/blob/main/packages/js/test/engine.json)
gives a reason for everything that is left out. A test fails when the engine gets
something that is neither in C# nor in the lists.

**Lost attributes.** `Smooth` and `Simplify` drop tangents. `FieldBoolean`,
`LevelSet`, `Reconstruct`, `ConvexHull` and the Minkowski operations return new
surfaces without UVs, colours or materials. `Repair` keeps only the materials.

**DirectX 12.** Crater uses Vulkan on Windows when the driver has it. Without Vulkan, or
with an engine that uses DirectX 12, it gives the same results except for rounding. When
several triangles are equally near, it can name another one of them. The package brings
Microsoft's shader compiler, `dxcompiler.dll`, and `new Gpu()` takes about 3 seconds with
it. Keep it next to `crater_c.dll` when you copy the files yourself. Without it Crater uses
the compiler of Windows, where `new Gpu()` takes about 20 seconds and the first call of
some operations takes minutes.

**Systems.** The package has libraries for Windows (x64), macOS 11 and newer, and
Linux with glibc 2.17 or newer. Alpine, Windows on ARM, iOS, Android and WebAssembly
are missing. It needs .NET Core 3.0 or newer, and .NET Framework does not work.

## What is tested

Every operation runs with every setting, in its normal and its `Async` version. The
results have to be those of the Python package, which uses the same engine.

| System | GPU |
| --- | --- |
| macOS 26, Apple silicon | Metal, M1 Max |
| macOS, Intel version on Apple silicon | Metal, M1 Max |
| Windows 11, x64 | Vulkan and DirectX 12, RTX 4090 |
| Linux (Debian 12), ARM | Vulkan, in software only |
| Linux (Debian 12), x64, emulated | none |

Not tested: a graphics card on Linux, AMD and Intel graphics, and a real Intel Mac.
When the mesh or the settings leave a tie, such as two triangles that are equally
near, different computers can choose differently.

## C and C++

The package uses a [C interface](https://github.com/UverseLabs/crater/tree/main/crates/crater-c)
that has the same operations, for every language that can call C.

## From source

In `packages/csharp`, on a Mac:

```sh
sh scripts/setup.sh --libraries
sh scripts/libraries.sh
dotnet pack src/Crater -c Release -o dist
```

MIT licensed, except `dxcompiler.dll`, which has [Microsoft's terms](https://github.com/UverseLabs/crater/blob/main/packages/csharp/LICENSE-DXC.txt). [Source](https://github.com/UverseLabs/crater/tree/main/packages/csharp) ·
[Rust library](https://crates.io/crates/crater-mesh) ·
[Python package](https://pypi.org/project/crater-mesh/) ·
[JavaScript package](https://www.npmjs.com/package/@uverse.dev/crater)

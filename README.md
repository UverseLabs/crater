<p align="center">
  <a href="https://crater.uverse.dev"><img src=".github/assets/banner.webp" alt="Crater. Geometry at the speed of light. A mesh geometry engine in Rust, on the CPU, the GPU and in the browser. Beside it, a moon being cut open to its glowing core." width="100%"></a>
</p>

<p align="center">
  <a href="https://crater.uverse.dev/editor/"><strong>Try it on your own mesh</strong></a> ·
  <a href="https://crater.uverse.dev/docs/">Docs</a> ·
  <a href="https://crater.uverse.dev/guides/">Guides</a> ·
  <a href="https://crater.uverse.dev/vs/">Comparisons</a>
</p>

<p align="center">
  <a href="https://crates.io/crates/crater-mesh"><img src="https://img.shields.io/crates/v/crater-mesh.svg" alt="crates.io"></a>
  <a href="https://www.npmjs.com/package/@uverse.dev/crater"><img src="https://img.shields.io/npm/v/%40uverse.dev%2Fcrater.svg" alt="npm"></a>
  <a href="https://pypi.org/project/crater-mesh/"><img src="https://img.shields.io/pypi/v/crater-mesh.svg" alt="PyPI"></a>
  <a href="https://www.nuget.org/packages/Crater.Mesh"><img src="https://img.shields.io/nuget/v/Crater.Mesh.svg" alt="NuGet"></a>
  <a href="https://docs.rs/crater-mesh"><img src="https://img.shields.io/docsrs/crater-mesh" alt="docs.rs"></a>
  <a href="https://github.com/UverseLabs/crater/actions/workflows/ci.yml"><img src="https://github.com/UverseLabs/crater/actions/workflows/ci.yml/badge.svg?branch=dev" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
</p>

<!-- platinum:start (written by `npm --prefix site run readme`) -->
<!-- platinum:end -->

# Crater

Mesh Booleans, repair, simplification, queries and more, for games and game
engines, CAD, 3D printing and simulation.

- **Exact decisions.** Booleans use exact predicates. Closed inputs that do not
  cross themselves give a closed result, with no tolerance to tune.
- **Your hardware, not one vendor's.** Metal, Vulkan and DirectX 12 through
  `wgpu`, WebGPU in the browser, and a CPU mode that needs no GPU. No CUDA.
- **One of the fastest.** Ahead of MeshLib, Trueform and Manifold in
  [our main comparison](#benchmarks), and we list where others win.
- **Rust, Python, C# and JavaScript.** Use the Rust library, the Python package that
  works with NumPy arrays, the .NET package, or the npm package that takes and returns
  your three.js meshes.
- **Free to ship.** MIT, commercial use included.

<table>
<tr><th align="left">JavaScript and three.js</th><th align="left">Python</th><th align="left">C# and .NET</th><th align="left">Rust</th></tr>
<tr>
<td valign="top">

```sh
npm install @uverse.dev/crater
```

[Documentation](packages/js/README.md) · [three.js guide](docs/guides/mesh-boolean-threejs.md)

</td>
<td valign="top">

```sh
pip install crater-mesh
```

[Documentation](packages/python/README.md)

</td>
<td valign="top">

```sh
dotnet add package Crater.Mesh
```

[Documentation](packages/csharp/README.md)

</td>
<td valign="top">

```sh
cargo add crater-mesh
```

[API reference](https://docs.rs/crater-mesh) · [First program](#install)

</td>
</tr>
</table>

https://github.com/user-attachments/assets/3ac6070c-0942-4b66-b8f2-a328c8382d4c

## Sponsors

<!-- logos:start (written by `npm --prefix site run readme`) -->
Crater is free and MIT licensed. Sponsors help keep it that way, and their logos
stand here.

<p align="center">
  <a href="https://crater.uverse.dev/support/#sponsors"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/sponsor-slot-dark.svg"><img src=".github/assets/sponsor-slot.svg" alt="Your logo here" height="80"></picture></a>
</p>

<p align="center">
  <a href="https://crater.uverse.dev/support/#become-a-sponsor"><strong>Become a sponsor</strong></a> ·
  <a href="https://crater.uverse.dev/support/">Donate</a> ·
  <a href="BACKERS.md">Backers</a>
</p>
<!-- logos:end -->

## Who uses Crater

| Project | What it uses Crater for |
| --- | --- |
| [Uverse](https://uverse.dev) | The geometry engine of a browser-first game engine |
| **Your project here** | [Tell us what you built](https://github.com/UverseLabs/crater/issues/new?title=We+use+Crater) and we add it, for free |

Hobby projects, research and commercial products are all welcome.

## Install

```sh
cargo add crater-mesh
```

The package is `crater-mesh`; in code the library is `crater`. It needs Rust
1.93 or newer. For a CPU-only build, turn off the default `gpu` feature:

```sh
cargo add crater-mesh --no-default-features
```

With `gpu`, Crater uses DirectX 12, Vulkan, Metal or OpenGL. To build only some of
them, turn off the default and name them: `--features vulkan`, `dx12`, `metal` or
`gles`. OpenGL has no tests yet.

For Python 3.10 and newer, on Windows, macOS and Linux:

```sh
pip install crater-mesh
```

```python
import crater

part = crater.subtract(crater.box(), crater.cylinder(radius=0.2, height=2))
crater.write_mesh(part, "part.stl")
```

It takes and returns NumPy arrays, needs nothing else, and has 96 operations. 56 of
them also run on the GPU: [how to use it, and what runs where](packages/python/README.md).

For C# and .NET Core 3.0 or newer, on Windows (x64), macOS and Linux:

```sh
dotnet add package Crater.Mesh
```

```csharp
using Crater;

using Mesh part = Cpu.Subtract(Cpu.Box(), Cpu.Cylinder(0.2, 2));
part.Write("part.stl");
```

It has the same 96 operations, 56 of them also on the GPU, and can write its results
straight into the GPU buffers of a game engine:
[how to use it, and what runs where](packages/csharp/README.md).

For JavaScript and three.js:

```sh
npm install @uverse.dev/crater
```

```js
import { subtract } from '@uverse.dev/crater/three';

const result = await subtract(wall, door); // three.js meshes in, mesh out
```

It runs in the browser and in Node, and has 85 operations. 56 of them also run
on the GPU: [how to use it, and what runs where](packages/js/README.md).

## Quick start

Cut a sphere out of a cube on the GPU, with `async`:

```rust
use crater::{BooleanOperation, BooleanRequest, GpuEngine, primitives};

async fn cut() -> crater::Result<()> {
    let body = primitives::cube(2.0)?;
    let tool = primitives::uv_sphere(1.2, 96, 48)?;

    // Create the engine once and keep it.
    let gpu = GpuEngine::new().await?;
    let request = BooleanRequest {
        operation: BooleanOperation::Difference,
        ..BooleanRequest::default()
    };

    // The result is on the GPU, ready to draw: `preview.draw(&mut render_pass)`.
    let preview = gpu.prepare_surface_preview(&body, &tool, request).await?;

    // Or bring it back to the CPU.
    let mesh = gpu.readback_surface_preview(preview).await?;
    println!("{} triangles", mesh.triangle_count());
    Ok(())
}
```

While the GPU works, `await` gives the thread back to your other tasks. It works
with every async runtime, such as Tokio. Without one, call
`pollster::block_on(cut())`.

The CPU engine needs no GPU and no `async`, and is often faster for small
meshes:

```rust
use crater::{BooleanOperation, BooleanRequest, Engine, primitives};

fn main() -> crater::Result<()> {
    let body = primitives::cube(2.0)?;
    let tool = primitives::uv_sphere(1.2, 96, 48)?;

    let engine = Engine::default();
    let request = BooleanRequest {
        operation: BooleanOperation::Difference,
        ..BooleanRequest::default()
    };
    let result = engine.boolean(&body, &tool, request)?;

    println!("{} triangles", result.mesh.triangle_count());
    Ok(())
}
```

More complete programs, each run with one command from a clone:

| Example | What it does |
| --- | --- |
| [`boolean`](crates/crater/examples/boolean.rs) | Union, difference and intersection, saved as STL |
| [`repair_stl`](crates/crater/examples/repair_stl.rs) | Weld, clean and close a broken STL |
| [`simplify_lods`](crates/crater/examples/simplify_lods.rs) | Build levels of detail |
| [`remesh`](crates/crater/examples/remesh.rs) | Give a mesh even triangles of one size, saved as STL |
| [`slice_layers`](crates/crater/examples/slice_layers.rs) | Slice a mesh into closed contours for printing |
| [`convert`](crates/crater/examples/convert.rs) | Convert between STL, OBJ and PLY |
| [`gpu_boolean`](crates/crater/examples/gpu_boolean.rs) | Compare CPU and GPU on your machine: a cutter moving through a million triangles |

```sh
cargo run --release -p crater-mesh --example boolean
```

The [guides](docs/guides/README.md) explain each task step by step.

## Three modes

| Mode | Where the result ends up | Good for |
| --- | --- | --- |
| **CPU** | Host memory | Small meshes, one-off results |
| **GPU → CPU** | Computed on the GPU, returned to host memory | Large meshes, export, physics |
| **GPU** | Stays in GPU buffers, ready to draw | Previews, editors, interactive tools |

Not every operation has all three. Each [docs page](https://crater.uverse.dev/docs/)
lists the modes, the guarantees and the measured times for its operation.

## What it does

- **Booleans:** exact-predicate union, difference and intersection, chained
  and n-ary
- **Queries:** rays, closest points, signed distance, nearest neighbours,
  collision pairs, refitting for moving meshes
- **Processing:** cleanup, repair, orientation, smoothing, subdivision,
  simplification, remeshing, offsets, Minkowski sums
- **Analysis:** components, adjacency, curvature, normals, geodesics,
  segmentation, slicing, level sets, oriented bounds
- **Points and registration:** sampling, filters, reconstruction, convex
  hulls, rigid and similarity ICP
- **Files:** OBJ, PLY, STL and a checksummed binary format

## Benchmarks

Medians of repeated calls at the largest input of each operation, on the same
meshes and the same machine (Windows 11, RTX 4090). Crater's time is the faster of CPU
and GPU → CPU, with the result back in CPU memory.

<!-- figures:start (written by `npm --prefix site run readme`) -->
| Operation | Crater | Fastest competitor measured | Lead |
| --- | ---: | ---: | ---: |
| [Mesh Boolean](https://crater.uverse.dev/docs/booleans/) | 12.8 ms | MeshLib 56.3 ms | 4.4× |
| [Mesh cleanup](https://crater.uverse.dev/docs/cleanup/) | 1.08 ms | MeshLib 103 ms | 94.9× |
| [Mesh simplification](https://crater.uverse.dev/docs/simplify/) | 267 ms | Trueform 722 ms | 2.7× |
| [Plane slice](https://crater.uverse.dev/docs/slice/) | 0.149 ms | MeshLib 0.459 ms | 3.1× |
| [Segmentation](https://crater.uverse.dev/docs/segmentation/) | 3.31 ms | MeshLib 38.0 ms | 11.5× |
| [Closest point](https://crater.uverse.dev/docs/closest/) | 0.568 ms | MeshLib 6.67 ms | 11.7× |
| [Distance field](https://crater.uverse.dev/docs/distance/) | 16.6 ms | MeshLib 236 ms | 14.2× |
| [Rigid registration (ICP)](https://crater.uverse.dev/docs/icp/) | 5.95 ms | Trueform 34.7 ms | 5.8× |
| [First-hit rays](https://crater.uverse.dev/docs/rays/) | 0.133 ms | MeshLib 0.144 ms | 1.1× |

Crater is ahead on 40 of the 40 operations in [the full comparison](https://crater.uverse.dev/#compare), each at its largest size. The last row is its narrowest lead.

Simplification is counted by surface fitting. Crater’s [greedy method](https://crater.uverse.dev/docs/simplify/) loses: Trueform is 2.1× faster and MeshLib 1.5×.

Other libraries are faster at [remeshing](https://crater.uverse.dev/docs/remesh/), [distances between meshes](https://crater.uverse.dev/docs/proximity/), intersection graphs, [surface reconstruction](https://crater.uverse.dev/docs/reconstruction/) and [enclosed volumes](https://crater.uverse.dev/docs/domains/). Those pages show by how much.
<!-- figures:end -->

[Every row, with how it was measured](https://crater.uverse.dev/#compare) ·
[vs Manifold](https://crater.uverse.dev/vs/manifold/) ·
[vs MeshLib](https://crater.uverse.dev/vs/meshlib/) ·
[vs Trueform](https://crater.uverse.dev/vs/trueform/) ·
[measure it yourself](benchmarks/README.md)

We chose the meshes, so test with yours. If Crater loses,
[send us the case](https://github.com/UverseLabs/crater/issues/new?template=benchmark.yml)
and we add it.

## Is it for you?

Crater works on triangle meshes. For curved CAD surfaces (STEP, NURBS), look at
Open CASCADE. For C++ bindings today, look at
[Manifold](https://github.com/elalish/manifold).
[Choosing a mesh Boolean library](docs/guides/choose-mesh-boolean-library.md)
compares the options.

## Status

Version 1.0. Crater follows semantic versioning: breaking API changes raise the
major version and are listed in the [changelog](CHANGELOG.md).

## Repository

| Path | Contents |
| --- | --- |
| [`crates/crater`](crates/crater) | The library, published as `crater-mesh` |
| [`crates/crater-wasm`](crates/crater-wasm) | WebAssembly bindings for the website and the workbench |
| [`packages/js`](packages/js) | The JavaScript package `@uverse.dev/crater`, with helpers for three.js |
| [`crates/crater-js`](crates/crater-js) | Its WebAssembly half |
| [`packages/python`](packages/python) | The Python package `crater-mesh` |
| [`crates/crater-py`](crates/crater-py) | Its Rust half |
| [`packages/csharp`](packages/csharp) | The C# package `Crater.Mesh` |
| [`crates/crater-c`](crates/crater-c) | The C interface, and its Rust half |
| [`crates/crater-c-gen`](crates/crater-c-gen) | Writes the C header and the C# code from Rust |
| [`crates/crater-bind`](crates/crater-bind) | What all packages share |
| [`crates/crater-bench`](crates/crater-bench) | Benchmark runner |
| [`benchmarks`](benchmarks) | A script to measure Crater yourself, the reports and the competitor adapters |
| [`site`](site), [`web`](web) | The website and the live workbench |
| [`docs`](docs) | [Architecture](docs/architecture.md) and [benchmarking](docs/benchmarking.md) |

## Contributing

Bug reports and pull requests are welcome: see
[CONTRIBUTING.md](.github/CONTRIBUTING.md). Report security problems privately
as described in [SECURITY.md](.github/SECURITY.md).

## Support Crater

Crater is made by [Uverse](https://uverse.dev), where it is the geometry engine
of a browser-first game engine.

Crater is free to use. Your support helps pay for:

- **Test hardware.** The published times come from one RTX 4090. AMD, Intel and
  Apple GPUs are next.
- **Tools.** The software and services Crater is built, tested and hosted with.
- **Time.** Living costs, food and plenty of coffee while working on it.
- **Bindings.** JavaScript and Python are here. C++ comes next.

The more help there is, the more we can give away: we would love to publish more
free tools and open-source libraries for 3D work, also beyond Crater.

**Donate** with [PayPal](https://www.paypal.com/donate/?hosted_button_id=U4RT5BQWNBTRC)
(once, monthly or yearly) or [bunq](https://bunq.me/crater) (credit card, iDEAL,
Wero or Bancontact, no account needed).

**Become a sponsor:** the higher the tier, the larger your logo.

1. Choose a tier from the table. Yearly means twelve months for the price of ten.
2. Pay with [PayPal](https://www.paypal.com/donate/?hosted_button_id=U4RT5BQWNBTRC):
   choose **Monthly** or **Yearly** and type the amount of your tier. A debit or
   credit card works too.
3. Send your logo and your link to <hello@uverse.dev>, with the name you paid
   with.

Does your company need an invoice, or another way to pay? Write to
<hello@uverse.dev> first.

<!-- sponsors:start (written by `npm --prefix site run readme`) -->
| Sponsor tier | Monthly | Yearly | Your logo |
| --- | ---: | ---: | --- |
| **Platinum** | $500 | $5,000 | Largest: Homepage, Support page, top of the README |
| **Gold** | $250 | $2,500 | Large: Homepage, Support page, README |
| **Silver** | $100 | $1,000 | Medium: Support page, README |
| **Bronze** | $50 | $500 | Small: Support page |
<!-- sponsors:end -->

Sponsors have no influence on the benchmarks. Everyone who donates can be listed
in [BACKERS.md](BACKERS.md), whatever the amount.

Without money you can help too:

- Star the repository, so other people find it
- Tell us what you built: open an issue or write to <hello@uverse.dev>

## License

[MIT](LICENSE), copyright Uverse. This covers every version in this
repository's history, including commits made before the license file changed
to MIT. Code derived from third-party sources keeps its notice in
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

# Crater for C and C++

The C interface of [Crater](https://github.com/UverseLabs/crater): 96 operations on
triangle meshes on the CPU, 56 of them also on the GPU. Crater is one of the fastest
mesh libraries. On an RTX 4090 its Rust engine cuts two meshes in 12.8 ms, where the
next library in [our comparison](https://github.com/UverseLabs/crater#benchmarks)
needs 56.3 ms. The C interface adds about a microsecond to a call.

There is no download yet. With Rust, build it from a clone:

```sh
cargo build -p crater-c --profile c
```

The library is `crater_c` in `target/c`, and the header is `include/crater.h`, which
also works in C++. The usual release profile does not work here: it ends the program
when the engine has a bug, and this one returns an error.

## Quick start

```c
#include <stdio.h>
#include "crater.h"

int main(void) {
  CraterMesh *body = NULL, *drill = NULL, *part = NULL, *smooth = NULL;
  crater_box(2, 2, 2, &body);
  crater_cylinder(0.5, 3, 32, 1, CRATER_CAPS_BOTH, &drill);

  const CraterMesh *others[] = {drill};
  CraterStatus status = crater_subtract(body, others, 1, NULL, &part);
  if (status != CRATER_OK) {
    printf("%d: %s\n", status, crater_last_error());
    return 1;
  }

  /* Settings begin with their defaults. Every one that you change has a bit. */
  CraterSmoothSettings settings = CRATER_SMOOTH_SETTINGS_INIT;
  settings.set = CRATER_SMOOTH_ITERATIONS;
  settings.iterations = 3;
  crater_smooth(part, &settings, &smooth);

  CraterMeshArrays arrays;
  crater_mesh_arrays(part, &arrays);
  printf("%zu triangles, the first corner is at %g\n", arrays.triangle_count, arrays.positions[0]);

  crater_mesh_free(smooth);
  crater_mesh_free(part);
  crater_mesh_free(drill);
  crater_mesh_free(body);
  return 0;
}
```

## The rules

- **Errors.** Every function returns a `CraterStatus`. `crater_last_error()` explains
  the last one of this thread. An error leaves `NULL` in `out`.
- **Memory.** Crater copies what you pass in. What you get through `out` is yours, and
  you free it with its own function, such as `crater_mesh_free`. Pointers into an
  object are valid until you free it.
- **Threads.** Any thread can use any object, also several at once. Free it only once,
  when nobody uses it any more.
- **Settings** are structs that begin with their size, so a program keeps working
  with a newer library that has more of them. `NULL` means all defaults.
- **Matrices** have 16 numbers, column after column, with the movement at the end.

## On the GPU

There are three ways to work, with the same arguments and settings:

| | Function | Result |
| --- | --- | --- |
| CPU | `crater_smooth` | `CraterMesh` |
| GPU to CPU | `crater_gpu_smooth` | `CraterMesh` |
| GPU only | `crater_gpu_keep_smooth` | `CraterGpuMesh`, which stays there until `crater_gpu_mesh_read` copies it |

`crater_gpu_chain_…` functions take a mesh that is still on the GPU. Twelve
operations have them. `crater_gpu_new` gives an error without a GPU that Crater can
use, and nothing switches to the CPU by itself.

The [README of the C# package](../../packages/csharp/README.md#all-operations) has
the table of all operations and the [limits](../../packages/csharp/README.md#limits).
They are the same here, with names such as `crater_field_boolean`.

## In the buffers of a game engine

`crater_gpu_new_shared` opens the graphics device of another program in the same
process. Results then go straight into its buffers, and meshes come from there, without
the CPU:

| Function | What it does |
| --- | --- |
| `crater_gpu_mesh_copy_to_buffers` | Copies a mesh on the GPU into your vertex and index buffers |
| `crater_gpu_mesh_from_buffers` | Makes a mesh on the GPU from your buffers |
| `crater_gpu_preview_copy_to_buffers` | Copies the result of the last move |
| `crater_gpu_result_copy_to_buffer` | Copies one array of a result |
| `crater_vulkan_create_device` | Creates your `VkDevice` with what Crater needs |

It works with Metal, DirectX 12 and Vulkan. DirectX 11 and OpenGL cannot share. With
Vulkan, the program has to create its device with `crater_vulkan_create_device`. The
buffers and events are yours, and have to live until the copy is done.
[The README of the C# package](../../packages/csharp/README.md#in-the-buffers-of-a-game-engine)
explains the events that put the work of both programs in order.

## Graphics systems

The Cargo features `metal`, `vulkan`, `dx12` and `gles` are all on. Choose some of
them for a smaller library: `--no-default-features --features vulkan`. Without any,
everything runs on the CPU.

With DirectX 12, put Microsoft's `dxcompiler.dll`
([1.8.2502 or newer](https://www.nuget.org/packages/Microsoft.Direct3D.DXC)) next to
`crater_c.dll`. Then `crater_gpu_new` takes about 3 seconds. With the compiler of
Windows it takes about 20.

## Changing it

`cargo run -p crater-c-gen` writes the functions, the header and most of the C#
package from one table, `crates/crater-c-gen/src/table.rs`. The tests in C and C++
run with `sh crates/crater-c/tests/run.sh`.

MIT licensed.

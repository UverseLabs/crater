# Architecture

Crater is one Rust library, `crates/crater` (published as `crater-mesh`), with
five consumers in this repository: the JavaScript package in `packages/js`, the
Python package in `packages/python`, the bindings for the website in
`crates/crater-wasm`, the benchmark runner in `crates/crater-bench` and the
website in `site`.

Both packages share `crates/crater-bind`. It turns their settings into the
engine's options, keeps UVs, colours and materials, and leaves results on the
GPU. `crates/crater-js` compiles it to WebAssembly, and `crates/crater-py` wraps
it for Python and NumPy.

## The mesh

`Mesh` holds `f32` positions and `u32` triangle indices, with optional normals,
texture coordinates, tangents, colours and material ids. It is immutable once
built. Operations take meshes by reference and return a new mesh together with a
report: what changed, and which source triangle or vertex each output element
came from.

`TopologyReport` describes a mesh: boundary edges, non-manifold edges,
orientation conflicts and signed volume. Open and non-manifold meshes are valid
inputs; each operation documents what it guarantees for them.

## Three modes

| Mode | Where the work runs | What you get |
| --- | --- | --- |
| CPU | Rust, on all cores | A result in host memory |
| GPU → CPU | wgpu, with a CPU part where an operation needs one | A result in host memory |
| GPU | wgpu | Buffers on the device, ready to draw or to compute with |

`Engine` runs the CPU Boolean and `GpuEngine` the Boolean on a wgpu device. The
other GPU operations have their own engines (`gpu_*` modules), all built on a
shared `GpuMeshDevice`: a mesh is uploaded once and used by many operations.
Shaders are in `crates/crater/src/shaders`.

Where a page in the documentation says the modes return the same answer, tests
compare the results bit for bit.

## The Boolean

1. **Prepare.** Validate each mesh and build its bounding volume hierarchy. Both
   are cached by the mesh's content, so moving an object rebuilds nothing.
2. **Find contacts.** Walk both hierarchies for pairs of triangles that may
   touch. The GPU does this for larger inputs; it may report too many pairs,
   never too few.
3. **Cut.** Decide with exact predicates on the input coordinates which triangles
   really touch and where a cut runs, then triangulate each cut face locally.
   Triangles without a cut stay as they are.
4. **Keep or drop.** Classify every fragment as inside or outside the other mesh.
5. **Assemble.** Stitch the fragments into one indexed mesh. Each constructed
   point is rounded to `f32` once.

`BooleanAlgorithm::Field` is a separate method that samples both meshes on a grid
and extracts an approximate surface. Crater uses it only when you ask for it.

`Engine::boolean_chain` applies several operations in a row without returning the
meshes in between.

## Tests

- The CPU implementation is the reference. GPU results are compared with it.
- Exact predicates and constructed points are checked against exact arithmetic.
- Output meshes are checked for closed edges, orientation, volume and bounds.
- `scripts/check-feature-matrix.sh` builds every supported combination of
  features, native and for WebAssembly.

Files named `*_trial*`, `*_observer*` and `*_screen*` hold earlier variants that
tests and benchmarks compare the current code with. They are not part of the API.

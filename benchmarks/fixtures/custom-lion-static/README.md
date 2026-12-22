# Detailed static Lion feature fixture

Registered as `lion-static` in [custom-fixtures.json](../../custom-fixtures.json).
176,331 source vertices, 300,000 source triangles. CC0 asset metadata and license
are retained in [assets/manifest.json](../../assets/manifest.json).

This is a position-only static conversion of the default glTF scene, with node
transforms baked and center/longest extent normalized to 2.0. Source primitive
and index order are retained; no welding, repair or animation is applied.
The indexed mesh is **open** (52,458 boundary edges), so it cannot supply valid
closed-solid Boolean performance rows. Adjacency and other explicitly
open-input contracts may use it. General importer or adapter refusals remain
visible; no silent repair is permitted to pass a performance gate.

The registry records source checkout and pinned hashes separately because Git
may check text assets out with CRLF. Pinned text verification uses LF bytes.
`input.obj` is marked `-text` to retain its exact conversion byte stream.
Its ordered indexed and orientation-preserving canonical geometry hashes are
independently recomputed before assembly. A fixture label alone is insufficient.

`input.obj` (12.6 MB) is not stored in Git. Make it from the glTF model in this
repository, from a clean checkout (export-only, no Boolean solve):

```sh
cargo run --release -p crater-bench --bin crater-bench -- \
  --mesh-a benchmarks/assets/sketchfab/lion_sculpture/scene.gltf \
  --fixture-label custom-lion-static --export-fixtures target/lion
cp target/lion/custom-lion-static-a.obj benchmarks/fixtures/custom-lion-static/input.obj
```

Its SHA-256 must be the registry's `obj_sha256`
(`eafa70fa956d5806211b03064f16e44ad20e7665b70ed917d26600610ed9071e`).

Only `custom-lion-static-a.obj` is this feature fixture. The auxiliary sphere
and Boolean-oriented `fixtures.json` are deliberately not promoted here.

# Prepared interior angle defects measured 2026-12-01 through 2026-12-02 UTC

One copy of the Medium deformed sphere has 15,202 vertices and 30,400 triangles. Each CPU call evaluates the stored corners in their original order and returns one binary64 value per vertex. The native GPU readback returns an ordered binary32 field. The resident clock stops at the device completion fence and the actor reads the final field afterward. MeshLib 3.2.0.29 returns an ordered binary32 field.

| Size | CPU | GPU to CPU | Fenced GPU | MeshLib |
| --- | ---: | ---: | ---: | ---: |
| Medium x1 | 0.0849 | 0.1347 | 0.1012 | 0.0785 |

Times are milliseconds. The W15 selector uses the lowest of four CPU round medians, the highest of four medians for each GPU lane, and the lower of the two MeshLib visit medians. Each lane-round or peer visit represented 1,000 warm calls. Forward and reverse visits changed actor order.

The previous CPU result was 0.1102 ms. All four corresponding CPU rounds improved, and MeshLib retained the fastest measured result. The native change reduces the minimum Rayon grain from 128 vertices to 16 on inputs of at least 4,096 vertices. The GPU cells record the original physical controls. The work per vertex and the Wasm sampler are identical in both revisions.

The timing products are the released and selected ordinary native binaries from the W42 source investigation. C50 and C51 carry their respective curvature implementations. The C51 verification records the independent cumulative native and registered-browser checks and the separate larger-input observations.

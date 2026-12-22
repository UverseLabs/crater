# Medium angle defects (2026-11-30 UTC)

One prepared deformed sphere. Values are warmed milliseconds under the original W15 selector. Crater returns f64 defects on the CPU and f32 defects on the GPU. The resident clock ends at the fence, and the runner downloads the retained result for verification.

| Size | CPU | GPU to CPU | Fenced GPU | MeshLib | Manifold |
|---|---:|---:|---:|---:|---:|
| Medium | 0.1113 | 0.1333 | 0.0995 | 0.0795 | 1.6670 |

Each size used the first complete qualifying visit of both estimator variants, with the original and reverse process order. The branch variant supplies the lowest CPU and highest GPU medians. Each peer supplies its lowest median across both variants. All these visits also passed the additional W19 quiet window after the final process. Peer methods, returned quantities and full output comparisons are documented in the raw measurements.

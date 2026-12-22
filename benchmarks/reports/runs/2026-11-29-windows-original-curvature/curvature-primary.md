# Surface curvature (2026-11-30 UTC)

One prepared deformed sphere. Values are warmed milliseconds for the original W15 mixed-Voronoi curvature workload. Crater returns the full CPU analysis, downloads scalar GPU fields, or waits for the resident result. The runner validates a separate GPU evaluation after timing.

| Size | CPU | GPU to CPU, scalars | Fenced GPU | MeshLib | Manifold | Trueform |
|---|---:|---:|---:|---:|---:|---:|
| Small | 0.1661 | 0.1541 | 0.1421 | 0.0324 | 0.0885 | 0.0741 |
| Medium | 8.3398 | 0.4586 | 0.4018 | 0.2440 | 1.5172 | 1.0093 |

Each size used the first complete qualifying visit of both estimator variants, with the original and reverse process order. The branch variant supplies the lowest CPU and highest GPU medians. Each peer supplies its lowest median across both variants. All these visits also passed the additional W19 quiet window after the final process. Peer methods, returned quantities and full output comparisons are documented in the raw measurements.

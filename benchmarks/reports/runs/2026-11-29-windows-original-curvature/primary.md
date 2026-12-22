# Small angle defects (2026-11-29 UTC)

One prepared deformed sphere, 482 vertices and 960 triangles. Values are warmed milliseconds under the original W15 selector.

| Size | CPU | GPU to CPU | Fenced GPU | MeshLib | Manifold |
|---|---:|---:|---:|---:|---:|
| Small | 0.0248 | 0.0822 | 0.0753 | 0.0118 | 0.0903 |

The CPU returned 482 f64 defects. The GPU host lane downloaded 482 f32 values. The resident clock ended at the submission fence, with the final retained values downloaded afterwards for verification. MeshLib returned integrated Gaussian defects. Manifold returned area-normalised values on a new mesh. Trueform has no corresponding operation.

The two estimator holds each ran both process orders. The branch supplied all three Crater lanes, using the smallest CPU median and largest GPU medians. Each peer used its smallest median across both holds. Both holds had 16 Rayon workers for Crater, a 30-second entry average of at most 20% CPU, no compiler detected and at most 20% external CPU during every measured process.

| Hold | Entry CPU | Highest external CPU during a process | CPU in the following 30 seconds |
|---|---:|---:|---:|
| angle2-small-x1 | 14.55% | 19.80% | 32.66% |
| angle-small-x1 | 19.15% | 19.61% | 13.80% |

The separate W19 sensitivity requires a quiet 30-second window after the last process. As of the source measurement packet `24242ca1`, only the origin estimator qualified under that rule.

The native W32 measurement used release `95d5542e`. The warmed CPU routine, native submission, fence and full readback, compute shader, and dependency lock match released W35 `85e5b164`. Fixture construction and initial GPU mesh upload took place before timing. The Small sphere's 480 interior vertices fall below both W35 sphere optimisations. The W35 native mesh upload uses the original mapped route.

The full returned arrays and vertex provenance passed on the original fixture. Fixture SHA-256 is `f6c9d34aaf491799969c727d8c4ff4a68633e87d9c9350b542c73f69a1745c82`. The downloaded GPU defect array SHA-256 is `bba85ea7ecc5a3002b77bfb79203bd5f9a2c7e997ebcb2a59d017c74c57d591a`. See eligible-w32-rows.json for both estimator reductions and verify_series.py for the raw visit replay.

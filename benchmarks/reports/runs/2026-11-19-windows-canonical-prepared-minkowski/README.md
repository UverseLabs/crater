# Prepared convex Minkowski sum

These are single-result calls on the original deformed-sphere and 12-point tool. The Crater benchmark prepares both operands before timing. CPU and GPU → CPU return the full hull and source-pair map. GPU returns geometry and stops after the upload fence. Native Manifold prepares the operand hulls before timing and measures MinkowskiSum, GetMeshGL, status and destruction of the returned mesh inside each call.

| Size | CPU ms | GPU → CPU ms | GPU ms | Manifold ms |
|---|---:|---:|---:|---:|
| Small | 1.2537 | 1.2658 | 1.3817 | 1.2659 |
| Medium | 31.6984 | 2.9362 | 2.9203 | 8.0122 |
| Huge | 531.3612 | 13.1551 | 12.7835 | 16477.1545 |

The table uses nearest-rank warm medians on a shared Windows host with a Ryzen 9 7950X and RTX 4090. Small includes 404 samples per lane across four visits. Medium includes 50 across two and Huge includes four across two. Small uses CPU candidate work through all three Crater interfaces. Medium and Huge execute device work through both GPU interfaces.

Small CPU led Manifold in three of four visits. In the fourth it took 1.3473 ms versus 1.2453 ms. The pooled difference is 0.0122 ms. The separate ten-retained-mesh study uses a different Manifold result lifetime.

Both libraries return 214 vertices at Small and 1,130 at Medium. At Huge, Crater returns 11,134 and Manifold returns 11,227. Crater supplies ordered source-pair provenance on its host paths. The official harness checks each Crater host result and the downloaded resident geometry against the CPU reference after timing.

## Reproduction

The current Crater release build is `fddd1855`, using `crates/crater-bench/src/bin/minkowski-gpu-screen.rs`. Manifold uses the original executable built from `benchmarks/adapters/manifold-minkowski-timing/main.cpp` at its existing library pin `0d9abcd72a95a7b3c0ee937e16b644ef4028d40f`. The peer column selects the native-prepared interval.

Run `python verify.py` to reduce all intervals. `pooled.json` contains the exact pooled medians and tails. `orders.json` records every visit, first call, p50/p95/p99 and product hashes. `calls.zip` stores each stdout with every measured interval. This sweep covers Small through Huge.

A separate Small ×10 check used the same two programs in both orders. Across 62 warm batches, the CPU median was 13.3092 ms, GPU → CPU 13.2149 ms, GPU 13.5639 ms and Manifold 11.9019 ms. Manifold had the lower CPU comparison time in both orders. Crater retained its ten outputs through the clock and validated them afterwards. The original Manifold program destroyed each exported mesh as each operation returned. The individual intervals and tails are in `ten.json` and `ten-calls.zip`.

Two subsequent checks linked the same original Crater benchmark caller to the final `62c16438` native crate and used the same original Manifold executable. The respective Small CPU/Manifold medians were 1.2897/1.2760 ms and 0.9450/1.2464 ms. The associated p95 pairs were 1.5527/1.7530 ms and 1.3167/1.4850 ms. Both visits are preserved separately from the displayed four-visit study in `final-confirmation.json` and `final-confirmation.zip`.

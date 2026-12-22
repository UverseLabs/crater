# Resident indexed UV sphere construction

The native Vulkan call generates all ordered vertex positions and triangle indices and waits for completion. The GPU column ends at that fence. GPU → CPU additionally downloads every coordinate and index and constructs the host mesh with its eager fingerprint. The generator pipeline is prepared once. Each timed call computes its own angular factors and allocates independent output buffers. Each batch retains every returned mesh.

| Input | GPU (ms) | GPU → CPU (ms) |
|---|---:|---:|
| Small ×1 | 0.09225 | 0.24315 |
| Small ×10 | 0.90050 | 2.38590 |
| Medium ×1 | 0.09475 | 0.52280 |
| Medium ×10 | 1.00700 | 5.12660 |
| Huge ×1 | 0.11645 | 4.93390 |
| Huge ×10 | 1.14105 | 50.74055 |
| Giant ×1 | 0.16660 | 23.29220 |
| Giant ×10 | 15.42630 | 229.45380 |

The entries are pooled warm medians from the two opposite actor orders. The retained GPU results were exported in full before warm-up and after the last timed call in each visit and compared byte for byte with Crater’s CPU mesh. The stock Trueform actor returned the expected face counts. Its output order is not an identity oracle. Each call’s first time, warm observations, p95 and p99 are retained in the records. These device lanes can be compared by output location. The existing public CPU and peer rows come from their original host-facing benchmark.

The native Vulkan, WebGPU-default and hardware D3D12 tests cover signed zeros, subnormal and extreme radii, tessellation clamping, nonfinite inputs, index limits and all face indices. The released Wasm CPU constructor independently supplied the geometry bytes for both the Chrome shader check and the public browser API readback. In the Giant case each check compares 47,734,296 bytes.

[Reduced measurements](results.json) · Raw visits and executable verification

To replay the reduction, extract the archive and run `python verify.py` in the extracted directory.

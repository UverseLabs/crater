# Ordered-domain labeling through the public CPU operation

Crater `96440d51` groups ordinary low-degree edge fans in the existing working buffers. A connected graph of up to sixteen consistently oriented manifold fragments needs two side nodes per fragment. Domain labels still follow source order, and signed volumes accumulate in the original triangle order.

## Standard fixtures

The table gives whole-call warm median milliseconds. The harness builds each indexed mesh before starting the timer and verifies the complete output after timing. A ten-mesh call computes all ten domain results from independent inputs. Crater used an ambient 32-worker setting for this CPU route. The TBB column identifies the fastest of the two measured Trueform 0.9.17 worker widths in that cell.

| Size | Meshes | Crater 66490df7 | Crater 96440d51 | Trueform | TBB workers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small | 1 | 0.2527 | 0.1992 | 0.7609 | 16 |
| Small | 10 | 2.3984 | 1.4473 | 7.8123 | 32 |
| Medium | 1 | 4.6123 | 3.539 | 2.8424 | 16 |
| Medium | 10 | 49.0286 | 34.7778 | 23.735 | 16 |
| Huge | 1 | 122.4032 | 84.5976 | 22.6151 | 16 |
| Huge | 10 | 1020.9328 | 759.7465 | 187.2988 | 32 |
| Giant | 1 | 298.8847 | 202.2285 | 52.9173 | 32 |
| Giant | 10 | 2700.4384 | 1671.3461 | 499.0575 | 32 |

Crater's pooled median fell in all eight standard comparisons. Crater led Trueform on Small, and Trueform led at Medium, Huge and Giant. Small ×10 varied with run order. Its forward median rose from 2.059 to 2.143 ms, and its reverse median fell from 2.429 to 1.360 ms.

## Additional Giant inputs

Each entry is one complete Crater call. Source face 1,252,008 of the corrected Giant has its first two vertex IDs exchanged in the reversed-face fixture, placing the resulting orientation conflict late in sorted edge order. The historical x-shifted arrangement has its own geometry and output.

| Input | Crater f4a9299e | Crater 66490df7 | Crater 96440d51 |
| --- | ---: | ---: | ---: |
| Reversed face | 443.1969 | 469.847 | 440.6708 |
| Historical x-shifted arrangement | 375.9309 | 291.1689 | 200.0394 |

Four FIFO reservations on Windows with a 16-core AMD Ryzen 9 7950X exercised both revision orders at each batch size. Rust 1.93.0 built the default GPU-enabled release profile. All listed operations ran on the CPU. Observed CPU load at the beginning and end ranged from 72.4% to 95.5%. Each role recorded a first call, warmed for at least 500 ms and its configured minimum number of calls, then measured each additional complete call. Reciprocal warm samples are pooled by nearest rank. The raw rows preserve first calls, individual warm times, all output identities and the exact commands. These are shared-host measurements.

## Geometry checks

The frozen native artifacts matched all 31,732,752 ordered side labels across six Giant inputs, including the indexed-box region oracle, the corrected sphere, the reversed-face input and three historical arrangements. The corrected sphere also matched Trueform on all 5,288,400 ordered sides under a single domain-ID permutation. Each of four native worker configurations reproduced 6,144 geometry and declared-option results. The Wasm wrapper matched all eight normal calls, including exclusion of the outer domain and the declared one-domain limit. Both native domain-suite profiles reported twelve passes and one ignored manual benchmark.

Run `python verify.py` to reproduce the ten timing rows and check the shipped output comparisons. [Pooled distributions](pooled.json) · [Geometry receipts](ordinary-outputs.json) · Public API runners

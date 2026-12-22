# Crease edges at 30 degrees on November 30, 2026 (2026-11-30, BRT)

#### Crease edges at 30 degrees: medians (ms)

| Size | cpu-only | gpu-cpu | gpu-only | Trueform | MeshLib |
|---|---:|---:|---:|---:|---:|
| Medium x1 | 0.8654 | 0.1206 | 0.1063 | 0.1201 | 0.0719 |

The original W15 caller links the W38 shipping core `dde9c9fe` and its W37 predecessor `70e0bf23`. The measured Medium fixture has 30,400 faces and returns an empty ordered list on all four engines/products. The separate output checks include all 350 ordered pairs on Small (960 faces). Each of the four round medians per Crater lane and two process medians per peer contains 1,000 warm calls. The W15 rule chooses the lowest CPU and peer medians and the highest GPU medians.

GPU-to-CPU includes complete host emission. Resident includes the fresh compute submission and 20-byte completion read. The caller downloads and compares each resident round’s last output after timing. Every candidate process reported zero host-decided edges on its checked resident output. Both original Crater GPU routes used the NVIDIA RTX 4090.

Trueform returns sharp-edge pairs using a prepared manifold link. MeshLib returns a native bitset. Both historical peer adapters converted the results to sorted vertex pairs after timing for comparison. The original Trueform executable and the original MeshLib program relinked to its recorded SDK and DLL replayed both opposite orders.

The compact CPU implementation also matched the original feature algorithm on irregular, open, nonmanifold, high-valence and sparse-index inputs, option errors and the three fallible allocation positions. The separate registered browser package matched original arrays and error strings. The original GPU allocation and shader paths were source-identical.

The archive contains all accepted and excluded Medium observations, source and package bindings, complete fixture and endpoint streams, and the original selector. From the extracted archive run `python check-w38.py`.

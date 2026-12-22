# Medium area-weighted vertex normals

Final PLY-free native and genuine production facade. The two official normal suites completed. Supplementary per-case GPU measurement integration checks are tracked separately.

Native inputs are `62c16438ffddefba11e7062da01336bbdeab1e22` and `bfbd6ecdbb8d349d85e003b99b7dc6bc68620b88`. The two ordinary GPU-enabled Rust release test dependencies share Cargo target profile `6f0c891f23c70234`. The physical NVIDIA browser loaded each production package verified in verified.zip.

The input has 15,202 vertices and 30,400 triangles. Six actor visits ran in the order MeshLib, original Crater, current Crater, current Crater, original Crater, MeshLib. Each Crater visit ran two rounds, each with one first observation and 301 warm calls per lane. Each MeshLib visit ran one first observation and 301 warm calls. The W15 estimator retains the lowest CPU or competitor median and highest GPU median over visits and rounds. The first column below is the earliest first call. Full input/output and direct normal field references precede timing.

| Lane | First, ms | Selected median, ms | p95, ms |
|---|---:|---:|---:|
| meshlib:vert-normals | 0.1528 | 0.1020 | 0.1334 |
| base:cpu-only | 0.3056 | 0.2242 | 0.3613 |
| base:cpu-prepared | 0.3959 | 0.1912 | 0.2676 |
| base:gpu-only | 3.5232 | 0.1850 | 0.2124 |
| base:gpu-cpu | 0.3587 | 0.3022 | 0.4686 |
| base:gpu-cpu-download | 0.3323 | 0.3287 | 0.3690 |
| head:cpu-only | 0.2501 | 0.2315 | 0.3656 |
| head:cpu-prepared | 0.2193 | 0.1175 | 0.2064 |
| head:gpu-only | 1.2761 | 0.1840 | 0.1937 |
| head:gpu-cpu | 0.2846 | 0.2360 | 0.2773 |
| head:gpu-cpu-download | 0.3181 | 0.3350 | 0.4003 |

The prepared CPU calculation and GPU/host twin return ordered area-weighted fields. The standalone CPU call includes its setup. The GPU-only lane fences completed device fields. The explicitly downloaded GPU lane includes copying the result to the host. MeshLib computes an area-weighted host field on a prebuilt mesh. Hardware and host scheduling varied during this shared-host measurement.

The ordinary oracles cover seven input classes, three weight modes and 1, 2, 7 and 32 CPU workers. Default and DX12 hardware results, scalar field bytes, invalid counts and unsupported resident mutations matched the parent. The real browser bindings matched normal vectors and all 0/1/10-pass device smoothing outputs plus malformed requests. The raw shipped package hashes and completed integration test logs are in the archive.

All six original gpu_measure cases also passed on the clean release-test product. Running verify-gpu-measure.py checks their archived per-case outputs.

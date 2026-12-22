# Mesh normals, wave 15 round 2: guarded vertex kernels and FXC-lean face kernels (2026-11-16)

Branch `gpu-w15/normals-r2`, from `c3f10532` (the round-1 head,
[MESH_NORMALS_W15.md](MESH_NORMALS_W15.md)) with the review fix of
`31240df9` merged. Every lane still returns the bits of the CPU's
`face_normals` / `vertex_normals`; nothing here is approximate.

Windows 11, RTX 4090 (Vulkan, PCIe Gen1 x16 host link), Ryzen 9 7950X.
Raw results:
[results/2026-11-16-windows-w15-mesh-normals-r2](runs/2026-11-16-windows-w15-mesh-normals-r2).

## Summary: `gpu-only` against `c3f10532` and the fastest competitor

Same-hold A/B (`ecd7ed3f` against `c3f10532`, with the competitors).
Each cell is one kind at one size inside one lock hold: the competitors,
then the `c3f10532` screen, then the head screen, then the same in reverse
order. Crater's GPU lanes show the slower of their two observations; the
competitors show the faster. Medians in ms; the ratio is competitor / head
(above 1.00x: Crater ahead).

| Operation | Size | c3f10532 gpu-only | head gpu-only | Fastest competitor | competitor / head gpu-only |
|---|---|---:|---:|---|---:|
| Face normals | Giant | 0.237 | 0.238 | Trueform 2.46 | 10.33x |
| Face normals | Huge | 0.127 | 0.136 | Trueform 0.266 | 1.96x |
| Face normals | Medium | 0.091 | 0.085 | Trueform 0.030 | 0.35x |
| Vertex normals, area-weighted | Giant | 2.60 | 0.804 | MeshLib 6.23 | 7.75x |
| Vertex normals, area-weighted | Huge | 0.869 | 0.329 | MeshLib 0.782 | 2.38x |
| Vertex normals, area-weighted | Medium | 0.287 | 0.205 | MeshLib 0.078 | 0.38x |
| Vertex normals, uniform | Giant | 2.60 | 1.07 | Trueform 5.54 | 5.19x |
| Vertex normals, uniform | Huge | 0.892 | 0.402 | Trueform 0.525 | 1.31x |
| Vertex normals, uniform | Medium | 0.294 | 0.235 | Trueform 0.066 | 0.28x |

- **Area and uniform vertex normals, `gpu-only`:** 2.2 to 2.6x faster than
  `c3f10532` at Huge and 2.4 to 3.2x faster at Giant, with the same bits.
  Area-weighted is ahead of MeshLib at Huge (2.38x) and Giant (7.75x).
- **Uniform at Huge** is ahead in this hold (Trueform 0.525 ms against 0.402
  ms), but the competitors ran on a busy host. The CPU gate was at 58 %
  before the hold (other agents' builds outside the lock). In round 1, on a
  quieter host, Trueform's prepared uniform normals measured 0.326 ms. That
  is faster than the head's 0.402 ms, so treat this cell as level, not won.
  What remains is mostly the guarded pass itself. In a diagnostic build
  the software passes do no work, though their dispatches still run, and
  the path then takes about 0.27 ms for uniform weights at Huge (0.22 ms
  for area). On top of that, 2,175 vertices still go to software.
- **Medium is not won.** `gpu-only` is 0.205 to 0.235 ms against 0.066 to
  0.078 ms for the CPU competitors. The vertex path is three dispatches in
  one submission, and on this host a submission's round trip alone is about
  0.08 to 0.1 ms. The CPU lanes (0.188 to 0.200 ms) are also behind
  MeshLib's and Trueform's prepared forms.
- **Face normals** are unchanged at Huge and Giant, within noise (the first
  build of the interpreter cost 0.36 ms at Huge, see section 2).
- The CPU lanes are the same code as `c3f10532`. In `gpu-cpu` the GPU
  fills the resident field while the CPU writes the host copy with that
  same code; the CPU half is the longer one, so this lane did not move
  either. The same-hold differences of these lanes are host noise (CPU
  gate 49 to 62 %). `gpu-cpu-download`, which waits for the GPU kernels and
  then downloads, did gain from the guarded pass: at Huge 2.05 to 2.20 ms
  became 1.54 to 1.70 ms (area and uniform), at Giant 8.27 to 8.62 ms
  became 6.79 to 7.22 ms (raw `rounds`, all four observations per build).

Full tables (one-hit, median, p95 of every lane, both builds):
[tables.md](runs/2026-11-16-windows-w15-mesh-normals-r2/tables.md).

## 1. Guarded hardware vertex pass

Round 1's two-pass vertex kernels computed every triangle's f64 term and
every vertex's f64 sum and normalization in software binary64. Round 2 puts
a hardware pass in front:

- **Guarded pass** (`vertex_normals_area_guarded` /
  `vertex_normals_uniform_guarded`), one thread per vertex: the CPU's terms,
  sum and `normalized_f32` in double-f32 arithmetic (unevaluated `hi + lo`
  f32 pairs, about 44 bits, every intermediate opaque to the compiler so
  nothing is fused or regrouped), with a rigorous bound on how far that value
  and the CPU's binary64 value can be apart (cross product, collinearity
  test, unit terms, every addition, the normalization; the bounds are in the
  shader). The f32 result is written only when the approximation is farther
  than that bound from every f32 rounding boundary, so the CPU's correctly
  rounded quotient narrows to the same f32; everything else is flagged.
  The normalizations use the hardware square root and division, each
  refined by one Newton step. The bound assumes only WGSL's accuracy for
  them: division within 2.5 ULP and the square root within 4.5 ULP
  (inherited from `1 / inverseSqrt`), relative errors up to `2^-21.7` and
  `2^-20.8`. After the steps that is about `2^-41` relative per component
  (below `2^-42` with a correctly rounded square root), and the bound
  allows `2^-39`. A backend whose division or square root is worse than
  WGSL requires would break the bound. Checked on Vulkan and D3D12
  hardware; Metal is untested.
- **No infinities or NaNs on this path.** The pass takes a vertex only when
  every coordinate of its triangles is `+-0` or in `[2^-30, 2^29)`.
  Differences are then exact as `hi + lo` and at least `2^-53`, products at
  least `2^-106`, and nothing overflows. The CPU's own vertex path is binary64 on finite f32
  coordinates, so its values are finite as well (below `2^530`). The f32
  face path's inf/NaN fallbacks (the review fix) do not exist in the vertex
  contract; the software face pass keeps them.
- **Collinearity** (`|n|^2 <= |ab|^2 |ac|^2 1e-12` skips a triangle) is
  decided only with a margin (`max|n_k| > 4e-6 max|ab_k| max|ac_k|`
  certainly kept, `< 0.25e-6 ...` certainly skipped); in between the vertex
  is flagged.
- **Software passes for the rest.** The term pass computes a triangle's term
  only when one of its corners is flagged; the sum pass sums only flagged
  vertices. On the Huge sphere 453 of 261,634 vertices are flagged for
  area weights and 2,175 for uniform weights. 116 of them fail the
  coordinate guard (an incident triangle has a nonzero coordinate below
  `2^-30`). Nearly all the others have a normal component close to zero,
  on the sphere's symmetry planes, where a rounding boundary of the f32
  result is nearer than the error bound allows.
- **Sum pass.** Three threads per vertex, one per component, 42 vertices
  per 128-thread workgroup. A pole's row of hundreds of triangles was one
  thread's chain of three additions per triangle. Each thread loads eight
  terms ahead and adds them with `f64_add_normal`, a branch-free binary64
  addition for normal operands and results. It declines subnormal,
  infinite and NaN operands and sums that would be subnormal or overflow,
  and `f64_add` then runs. As first pushed (`c30a2e7d`) it did not decline
  every overflow: `a + a` at the top exponent was taken for an exact
  cancellation and returned a NaN pattern. The normals sums never come near
  that range, so no normal changed, but the function is shared; the review
  fixed it (see the review section) and `gpu_softf64` now checks
  that it either declines or returns the CPU's bits, overflows included.
  One `workgroupBarrier`, outside any loop, joins the three
  components. The vertex's first thread then normalizes, in double-f32 when
  the quotient is clear of rounding boundaries by the normalization errors
  alone, else in software binary64.

## 2. FXC compile time (D3D12)

**What makes FXC slow here.** Not barriers: the round-1 normal kernels
have no workgroup memory and no barrier. Not short-circuit operators
either: rewriting `&&`/`||` as non-short-circuit `select`s made every
kernel slower to compile (v4 in the table). FXC inlines every call, so its
time grows with the number of software binary64 operations written out in a
kernel: each `f64_add`, `f64_mul`, `f64_div` or `f64_sqrt` call site is
inlined in full, even inside rolled loops. The software f32 face kernel,
rolled per vector step, still took 27 s offline. In screens that removed
parts of a kernel, compile time fell roughly with the call sites removed.
For example, the normalization's square root and divisions cost about 2.8 s
and the cross product about 3.5 s.

**The fix.** The face kernels' software paths, and the one-pass vertex
kernels', are now short programs (a constant array of
`(operation, destination, a, b)` words) for one interpreter loop, `vm_run`.
The loop holds exactly one call site each of add, mul, div and sqrt
whatever the program, and its trip count is opaque to the compiler. A
register array holds binary64 bit patterns. An instruction flagged
`VM_F32` rounds its result to f32 and widens it back, which is exact: it
is the CPU's f32 operation. Check instructions stop a program where the CPU
leaves the path. The software f32 program stops on any infinite or NaN
f32 intermediate, the CPU's own fallback condition, which includes the
review's `inf * 0` case. No operation ever sees a non-finite operand. The
bits are unchanged: all exactness tests pass on Vulkan and D3D12 hardware,
including the review's `overflowing_lengths` mesh.

D3D12 first-use compile per pipeline, seconds, on the RTX 4090 device
(`tests/gpu_normals_fxc_times.rs`, a fresh device per pipeline). `c3f10532`
and the head ran in the same hold, one hold for the face kernels and one
for the vertex kernels. The host was busy with other agents' builds, so
both columns run slower than on an idle machine, but the ratios hold. The
face hold measured `59406b0c`, whose face kernels differ from the head's
only in where the interpreter's registers live. The head's face kernels
took 0.08, 1.85 and 1.58 s in the vertex hold, and 0.11, 2.29 and 1.89 s in
a quieter one.

| Pipeline | c3f10532 | head | |
|---|---:|---:|---:|
| `face_normals_exact` (hardware pass) | 0.12 | 0.16 | |
| `face_normals_soft_f32_exact` | 68.1 | 4.26 | 16x |
| `face_normals_f64_exact` | 35.7 | 3.85 | 9.3x |
| `vertex_normals_area_guarded` | (new) | 0.32 | |
| `vertex_normals_uniform_guarded` | (new) | 0.39 | |
| `face_terms_area_exact` | 6.04 | 1.71 | 3.5x |
| `face_terms_unit_exact` | 11.1 | 1.68 | 6.6x |
| `vertex_normals_from_terms_exact` | 2.12 | 3.32 | 0.64x |
| `vertex_normals_area_exact` (one-pass fallback) | 26.7 | 4.55 | 5.9x |
| `vertex_normals_uniform_exact` (one-pass fallback) | 31.9 | 4.81 | 6.6x |

So a first face-normal call compiles in about 4 to 8 s instead of about
104 s on this busy host (44 s idle in round 1). A first area or uniform
vertex-normal call compiles in about 5.4 s instead of 8.2 s (area) or 13.2 s
(uniform). The sum kernel compiles more slowly than round 1's: it gained the
three-thread sum, the normal-operand addition and the double-f32
normalization. That code is what makes it fast on the GPU.

**The register file is function-local.** The first version kept the
interpreter's 34 registers in a module-scope `var<private>` array. WGSL
zero-initializes such a variable, and the backends do it at every
thread's start (naga's HLSL is `static uint2 vm[34] = (uint2[34])0;`).
That is 272 bytes written per thread. In the face passes almost every
thread exits after reading one flag, so the zeroing dominated: the face
path at Huge went from 0.13 to 0.36 ms, and the term kernels were slower in
the same way. The registers are now a local `var` in the function that runs
a program, passed to `vm_run` by pointer, so only threads that run a program
pay. In the same lab hold the face path at Huge dropped from 0.364 to
0.150-0.160 ms. The vertex term kernels as programs then run within noise
of the written-out ones for area weights (0.374 against 0.367-0.377 ms) and
within about 0.02 ms for uniform weights (0.473 against 0.440-0.452 ms).
They compile in 1.6 to 1.7 s (the table above and `gates/n2-fxc.txt`;
the written-out area term kernel of `59406b0c` took 16.9 s in the busy face
hold, `fxc/face-hold-59406b0c.txt`), so they are programs too.
The sum pass keeps its written-out fallback normalization: as a program it
saved no compile time there.

## 3. Angle-weighted CPU lane, `atan2`

Not changed. The CPU result is defined by the CRT's `f64::atan2`, one call per triangle
corner, which is already the minimum. Every other part of the lane is
vectorized. A faster `atan2` (a polynomial, or a vectorized library) would
round differently in some cases and change the bits, so there is no
bit-identical speedup to take.

## Gates

`ecd7ed3f`: `gpu_normals_exact` (native limits and `webgpu-default`),
`gpu_normals_exact_dx12` (D3D12 hardware; the WARP test stays ignored, see
round 1), `gpu_softf64`, `gpu_mesh_asset` (18 passed), lib tests (584
passed), `wasm32-unknown-unknown --features gpu` check. The
`--no-default-features` wasm32 check fails in `engine.rs` (`surface_trace_enabled`
not imported without the `gpu` feature). That predates this branch (it
failed the same way in round 1) and is not in a file this branch touches.
Lab: 0 mismatches of 261,634 (Huge) and 15,202 (Medium) vertices for area
and uniform weights, and of 523,264 and 30,400 face normals. The screen in
every A/B cell also compares each lane's bits with the CPU's.

## Review (2026-11-16)

Review of `c30a2e7d` on `gpu-w15/normals-r2-review`, merged with
`origin/dev` `6261d5eb`. Receipts under
results/2026-11-16-windows-w15-mesh-normals-r2/review:
`c30a2e7d/` (the branch as pushed), `fix/` (with the fixes below), and
`merge-gates/` (the merge with `origin/dev`).
`tests/review_normals_r2_probe.rs` holds the three ignored probes.

**Found and fixed.**

- **`f64_add_normal` overflow (shared library).** `a + a` with `a`'s
  biased exponent `0x7FE` was taken for an exact cancellation (`x - y = 0`
  also when the signs agree) and accepted, returning a NaN pattern where
  the CPU gives an infinity: `0x7FEFFFFFFFFFFFFF + 0x7FEFFFFFFFFFFFFF` gave
  `0x7FFFFFFFFFFFFFFF`. 20 of 6,000,000 probe pairs, all `a + a`, on Vulkan
  and D3D12 (`c30a2e7d/add-*.txt`). The normals sums never reach that
  range, so no normal changed. Fix: `cancelled & !same` in the overflow
  test; 0 wrong afterwards (`fix/add-*.txt`). The new non-ignored test
  `gpu_softf64::f64_add_normal_declines_or_matches_the_cpu` (400,000
  pairs, a + a at the top exponent first) fails on the old line and passes
  on the new one (`fix/softf64-oldshader.txt`, `fix/softf64-fixed.txt`).
- **`df_round_f32` power-of-two margin.** Below a power of two the
  rounding interval reaches only ulp/4 toward zero. The halved side was
  used only when `q.lo` pointed toward zero; with `q.lo` pointing away and
  `|q.lo| < ulp/8` the margin exceeded the distance to the lower boundary
  (safe only through the bounds' slack). The halved side is now used
  whichever way `q.lo` points. This only flags more vertices: the probe's
  meshes went from 2,930,521 to 2,924,218 vertices decided by the guarded
  pass, 0 wrong either way, Vulkan and D3D12 (`c30a2e7d/guarded-*.txt`,
  `fix/guarded-*.txt`); the screen's Medium and Huge spheres are not
  affected.
- **Accuracy assumptions written down.** The guarded pass relies on WGSL's
  accuracy for the hardware division (2.5 ULP) and square root (4.5 ULP),
  and on nothing better; worst case about `2^-41` relative after the
  Newton steps against the `2^-39` allowance (section 1 and the comment at
  `df_unit3`). The shader's own figures (`2^-41.5`, `2^-42`) hold for a
  correctly rounded square root, not for WGSL's worst case; the allowance
  covers both. Metal is untested.

**Doc corrections.** Section 1 said `f64_add_normal` "reports when it
cannot decide" and that `gpu_softf64` checked its bits; at `c30a2e7d` it
did not decline the `a + a` overflow and no test covered it (now
corrected). The summary said `gpu-cpu` and the CPU lanes are the same code
as `c3f10532`; `gpu-cpu` also runs the new GPU kernels (hidden behind its
CPU half), and `gpu-cpu-download` did get faster (now stated with the raw
numbers). Section 2 gave the term programs' compile time as "about 1.3 s
instead of 3 to 5 s"; the receipts show 1.6 to 1.7 s, and the written-out
kernel 16.9 s in a busy hold (now corrected). Checked against the raw
results and unchanged: the summary table (`tables_r2.py raw OUT`
reproduces `tables.md` byte for byte), the speedup ranges, the CPU gate
figures, the FXC table and totals, the lab numbers, round 1's Trueform
0.326 ms, and the flagged counts: 453 (area) and 2,175 (uniform) of
261,634 Huge vertices, 116 of them outside the coordinate guard
(`merge-gates/probe-guarded-vulkan.txt`, `screen-huge`). Not backed by a
committed receipt (lab notes of the author, plausible, not re-measured):
the 27 s offline compile, the 2.8 s / 3.5 s compile shares, and the
diagnostic build's 0.27 / 0.22 ms.

**Scripts.** `tables_r2.py` and `hold_ab.py` imported round 1's
`tables_nc.py` and `hold.py` from outside the repo; those and
`campaign.py` are now copied beside them. `tables_r2.py RAW OUT_DIR` runs
from the repo, and `hold_ab.py plan` runs (it reports nothing left to do,
every cell having `complete.json`); `hold_ab.py run` needs the two screen
binaries named in its header and the competitor builds under
`C:/BoolComputeTrueformRunners`.

**Gates on the merge** (RTX 4090, release, GPU lock held):

| Gate | Native limits | `webgpu-default` |
|---|---|---|
| lib tests (`--features gpu`) | 623 passed, 57 ignored | |
| `gpu_softf64` | 2 passed | 2 passed |
| `gpu_normals_exact` | 1 passed | 1 passed |
| `gpu_mesh_asset` | 18 passed, 1 ignored | 18 passed, 1 ignored |
| `prepared_vertex_normals` | 2 passed | 2 passed |
| `face_normals_streaming` | 1 passed | 1 passed |
| `gpu_normals_exact_dx12` (D3D12 hardware; WARP ignored as before) | 1 passed, 1 ignored | |
| probe: guarded pass, Vulkan | 3,475,092 decided, 0 wrong | |
| wasm32 release build, `-p crater-wasm` | built (warnings only) | |
| wasm32 release build, `-p crater-mesh --features gpu` | built (warnings only) | |

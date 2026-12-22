# Qualified exact-power2 correction capsule

This is an isolated benchmark/qualification source capsule, not an installed
production backend or standalone crate. It preserves the actual sources qualified
on RTX 4090/Vulkan with Rust 1.93.0. The default library/browser is unchanged.
Performance acceptance of the optional fresh-normalization pass is separate.

The correction removes floating coefficient multiplication from coordinate
normalization. Original padded source buffers are viewed as vec4<u32> without
upload, transcode or source mutation. Accepted normal values retain sign/mantissa
and receive the exact exponent shift; signed zero is preserved. Invalid source
or range cases carry explicit per-vertex refusal flags, never global unused-vertex
flags. All downstream geometry, conditioning, reduction and result guards remain.

Keep all 13 files together. The Rust hosts are gpu_asset child modules; the shared
Rust validator/composer is a private child of each host. WGSL body files require
the shared helper prefix supplied by compose_shader; they are not standalone
shader programs. Parent GpuMeshAsset/runtime/error types and the pinned library
snapshot are prerequisites, not reproduced by this capsule.

The Edge and Compact hosts are corrected per-triangle controls. The Normalize
host is an experimental fresh-per-vertex candidate that recomputes on every
genuine geometry invocation. It keeps full original assets/services and charges
16 bytes per source vertex, an extra pass and one dispatch per member. Scalar
uploads and resident downloads do not normalize. No geometry/answer caching.

Original Edge/Compact legacy test modules are preserved verbatim. The additional
Normalize test modules cover 24 serialized jobs: independent source-word/CPU
normalization reference, full result/f64 checks, extreme scales, explicit refusal
policy, actual GPU writers, unused poisoned vertices, invalid-face precedence,
counts 1/10, all five canonical fixtures, mapping/ownership and allocation checks.
These are algebraic area/volume tests, not valid-solid Boolean certificates.
Trailing blank lines are deliberately retained to preserve qualified file bytes;
this capsule is not a claim of production formatting/clippy acceptance.

Actual QA receipt SHA256:
`1c74af9865ffddcf28e123992a03543f4524f6cec7b240f77ae62eaf2d456d35`.
Test executable SHA256:
`d12c62d60749b705c30f210d1effd9376dd9e3be0645e423fa6963dd97279d6c`.
Independent QA replay SHA256:
`a663b7f87ccbbed88a0a2f90fd9b4203cc9b88a011a59b2a58ec3f75c5119091`.

Stage references: `.local/exact-power2-root-qa-20261006` and
`.local/exact-power2-ab-release-build-20261006`. Do not substitute source intent or
this README for the actual receipts. No 5x, competitor, deployed-site, full-feature
or goal-completion claim follows from this correctness capsule.

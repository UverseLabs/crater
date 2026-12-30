#![cfg(feature = "gpu-core")]
//! The GPU hull must equal the CPU hull exactly: geometry, provenance,
//! facets, and input dispositions, including on degenerate and adversarial
//! inputs. `gpu_convex_webgpu_limits.rs` reruns these cases with the WebGPU
//! default limits.

#[path = "gpu_convex_support/cases.rs"]
mod cases;

#[test]
fn gpu_hull_matches_cpu_on_volumetric_inputs() {
    cases::volumetric_inputs();
}

#[test]
fn gpu_hull_matches_cpu_on_degenerate_inputs_and_errors() {
    cases::degenerate_inputs_and_errors();
}

#[test]
fn gpu_hull_supports_overlapping_calls() {
    cases::overlapping_calls();
}

#[test]
fn gpu_hull_kernel_variants_and_direction_counts_match_cpu() {
    cases::kernel_variants_and_direction_counts();
}

#![cfg(feature = "gpu-core")]
//! The GPU Minkowski operations must equal the CPU results exactly: hull,
//! distinct-candidate ranks, dispositions, facets, provenance and counts, or
//! the CPU's error. `gpu_minkowski_webgpu_limits.rs` reruns these cases with
//! the WebGPU default limits.

#[path = "gpu_minkowski_support/cases.rs"]
mod cases;

#[test]
fn gpu_minkowski_matches_cpu_on_volumetric_inputs() {
    cases::volumetric_inputs();
}

#[test]
fn gpu_minkowski_matches_cpu_on_degenerate_inputs_and_errors() {
    cases::degenerate_inputs_and_errors();
}

#[test]
fn gpu_minkowski_supports_overlapping_calls() {
    cases::overlapping_calls();
}

#[test]
fn opt_in_prepared_report_preserves_ordered_source_groups() {
    cases::opt_in_report();
}

#![cfg(feature = "gpu-core")]
//! The GPU Minkowski cases under the WebGPU default limits that every browser
//! guarantees (own test binary: the limits are read from the environment
//! when the device is requested).

#[path = "gpu_minkowski_support/cases.rs"]
mod cases;

#[test]
fn gpu_minkowski_matches_cpu_under_webgpu_default_limits() {
    // SAFETY: this binary has a single test, so no other thread reads the
    // environment concurrently.
    unsafe { std::env::set_var("CRATER_GPU_LIMITS", "webgpu-default") };
    cases::volumetric_inputs();
    cases::degenerate_inputs_and_errors();
    cases::overlapping_calls();
    cases::opt_in_report();
}

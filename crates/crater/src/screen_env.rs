//! Screen-only environment overrides.
//!
//! Native benchmark screens use environment variables to select kernel and
//! upload strategies and enable traces and diagnostic audits. The `screen`
//! feature enables these reads for `crater-bench`. Other builds use the
//! default value of each switch.

/// The value of the screen override `name`, or `None` when it is unset, not
/// valid Unicode, or screen overrides are compiled out.
#[cfg_attr(any(not(feature = "gpu-core"), target_arch = "wasm32"), allow(dead_code))]
#[inline]
pub(crate) fn var(name: &str) -> Option<String> {
    #[cfg(all(feature = "screen", not(target_arch = "wasm32")))]
    {
        std::env::var(name).ok()
    }
    #[cfg(not(all(feature = "screen", not(target_arch = "wasm32"))))]
    {
        let _ = name;
        None
    }
}

/// Whether the screen override `name` is set to anything (including a value
/// that is not valid Unicode); `false` when screen overrides are compiled out.
#[cfg_attr(any(not(feature = "gpu-core"), target_arch = "wasm32"), allow(dead_code))]
#[inline]
pub(crate) fn is_set(name: &str) -> bool {
    #[cfg(all(feature = "screen", not(target_arch = "wasm32")))]
    {
        std::env::var_os(name).is_some()
    }
    #[cfg(not(all(feature = "screen", not(target_arch = "wasm32"))))]
    {
        let _ = name;
        false
    }
}

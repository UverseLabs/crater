//! Optional counters for filter hit rates (`CRATER_EXACT_STATS=1`).
//! Only the uncertain (cold) paths record, so the fast path stays untouched.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy)]
pub(crate) enum Stage {
    /// Static filter of an explicit orient2d/orient3d failed.
    Explicit,
    /// Forward-error filter of an indirect predicate failed.
    Indirect,
}

static EXPLICIT_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static INDIRECT_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static EXACT_EVALUATIONS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn enabled() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| crate::screen_env::is_set("CRATER_EXACT_STATS"))
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = OnceLock::<bool>::new;
        false
    }
}

#[inline]
pub(crate) fn record_fallback(stage: Stage) {
    if enabled() {
        match stage {
            Stage::Explicit => EXPLICIT_FALLBACKS.fetch_add(1, Ordering::Relaxed),
            Stage::Indirect => INDIRECT_FALLBACKS.fetch_add(1, Ordering::Relaxed),
        };
    }
}

#[inline]
pub(crate) fn record_exact() {
    if enabled() {
        EXACT_EVALUATIONS.fetch_add(1, Ordering::Relaxed);
    }
}

/// `(explicit static-filter misses, indirect filter misses, exact big-integer
/// evaluations)` since the last call; resets the counters.
pub(crate) fn take() -> (u64, u64, u64) {
    (
        EXPLICIT_FALLBACKS.swap(0, Ordering::Relaxed),
        INDIRECT_FALLBACKS.swap(0, Ordering::Relaxed),
        EXACT_EVALUATIONS.swap(0, Ordering::Relaxed),
    )
}

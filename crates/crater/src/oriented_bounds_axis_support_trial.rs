//! SOURCE-ONLY private correctness prototype. No production dispatch/timing.
//! Parent oriented_bounds; each AVX lane is ONE AXIS, never another point.
use super::*;
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Step {
    pub(super) source: usize,
    pub(super) projection: [u64; 3],
    pub(super) minimum: [u64; 3],
    pub(super) maximum: [u64; 3],
    pub(super) min_source: [usize; 3],
    pub(super) max_source: [usize; 3],
}

#[derive(Clone, Debug)]
pub(super) struct SupportScan {
    pub(super) minimum: [f64; 3],
    pub(super) maximum: [f64; 3],
    pub(super) min_source: [usize; 3],
    pub(super) max_source: [usize; 3],
}

// Caller: runtime AVX2 check, validated finite f32 points/u32 point count,
// original complete valid index order, finite original anchor/PCA frame.
// Function is private test-only at this stage; trace None builds no snapshots.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn scan_avx2(
    points: &[[f32; 3]],
    order: &[usize],
    anchor: [f64; 3],
    axes: [[f64; 3]; 3],
    mut trace: Option<&mut Vec<Step>>,
) -> Option<SupportScan> {
    let &first = order.first()?;
    debug_assert!(points.len() <= u32::MAX as usize);
    debug_assert!(order.iter().all(|&i| i < points.len()));
    let ax = _mm256_setr_pd(axes[0][0], axes[1][0], axes[2][0], 0.0);
    let ay = _mm256_setr_pd(axes[0][1], axes[1][1], axes[2][1], 0.0);
    let az = _mm256_setr_pd(axes[0][2], axes[1][2], axes[2][2], 0.0);
    let active = _mm256_castsi256_pd(_mm256_setr_epi64x(-1, -1, -1, 0));
    // Separate mul/add intrinsics; NO FMA/reciprocal approximation/reassociation.
    let project = |delta: [f64; 3]| {
        _mm256_add_pd(
            _mm256_add_pd(
                _mm256_mul_pd(_mm256_set1_pd(delta[0]), ax),
                _mm256_mul_pd(_mm256_set1_pd(delta[1]), ay),
            ),
            _mm256_mul_pd(_mm256_set1_pd(delta[2]), az),
        )
    };
    let mut minimum = project(sub(points[first].map(f64::from), anchor));
    let mut maximum = minimum;
    let mut min_source = _mm256_set1_epi64x(first as i64);
    let mut max_source = min_source;
    macro_rules! record {
        ($source:expr,$projection:expr) => {
            if let Some(trace) = trace.as_deref_mut() {
                let mut p = [0.0; 4];
                let mut lo = [0.0; 4];
                let mut hi = [0.0; 4];
                let mut li = [0_i64; 4];
                let mut hi_index = [0_i64; 4];
                // SAFETY: four initialized writable slots; unaligned stores.
                unsafe {
                    _mm256_storeu_pd(p.as_mut_ptr(), $projection);
                    _mm256_storeu_pd(lo.as_mut_ptr(), minimum);
                    _mm256_storeu_pd(hi.as_mut_ptr(), maximum);
                    _mm256_storeu_si256(li.as_mut_ptr().cast(), min_source);
                    _mm256_storeu_si256(hi_index.as_mut_ptr().cast(), max_source);
                }
                trace.push(Step {
                    source: $source,
                    projection: std::array::from_fn(|i| p[i].to_bits()),
                    minimum: std::array::from_fn(|i| lo[i].to_bits()),
                    maximum: std::array::from_fn(|i| hi[i].to_bits()),
                    min_source: std::array::from_fn(|i| li[i] as usize),
                    max_source: std::array::from_fn(|i| hi_index[i] as usize),
                });
            }
        };
    }
    record!(first, minimum);
    for &source in &order[1..] {
        let projection = project(sub(points[source].map(f64::from), anchor));
        // Signed i64 compare EXACTLY unsigned usize source ordering in admitted
        // domain: every source is <points.len()<=u32::MAX, hence nonnegative.
        let source_vector = _mm256_set1_epi64x(source as i64);
        let lower_min_source = _mm256_castsi256_pd(_mm256_cmpgt_epi64(min_source, source_vector));
        let lower_max_source = _mm256_castsi256_pd(_mm256_cmpgt_epi64(max_source, source_vector));
        let replace_min = _mm256_and_pd(
            active,
            _mm256_or_pd(
                _mm256_cmp_pd::<{ _CMP_LT_OQ }>(projection, minimum),
                _mm256_and_pd(
                    _mm256_cmp_pd::<{ _CMP_EQ_OQ }>(projection, minimum),
                    lower_min_source,
                ),
            ),
        );
        let replace_max = _mm256_and_pd(
            active,
            _mm256_or_pd(
                _mm256_cmp_pd::<{ _CMP_GT_OQ }>(projection, maximum),
                _mm256_and_pd(
                    _mm256_cmp_pd::<{ _CMP_EQ_OQ }>(projection, maximum),
                    lower_max_source,
                ),
            ),
        );
        // Bit-select, not native floating min/max: signed-zero witness follows
        // exact original predicate and copies winning projection's raw bits.
        minimum = _mm256_blendv_pd(minimum, projection, replace_min);
        maximum = _mm256_blendv_pd(maximum, projection, replace_max);
        min_source =
            _mm256_blendv_epi8(min_source, source_vector, _mm256_castpd_si256(replace_min));
        max_source =
            _mm256_blendv_epi8(max_source, source_vector, _mm256_castpd_si256(replace_max));
        record!(source, projection);
    }
    let mut lo = [0.0; 4];
    let mut hi = [0.0; 4];
    let mut li = [0_i64; 4];
    let mut hi_index = [0_i64; 4];
    // SAFETY: valid four-slot stack buffers; AVX2 guarded by caller.
    unsafe {
        _mm256_storeu_pd(lo.as_mut_ptr(), minimum);
        _mm256_storeu_pd(hi.as_mut_ptr(), maximum);
        _mm256_storeu_si256(li.as_mut_ptr().cast(), min_source);
        _mm256_storeu_si256(hi_index.as_mut_ptr().cast(), max_source);
    }
    Some(SupportScan {
        minimum: std::array::from_fn(|i| lo[i]),
        maximum: std::array::from_fn(|i| hi[i]),
        min_source: std::array::from_fn(|i| li[i] as usize),
        max_source: std::array::from_fn(|i| hi_index[i] as usize),
    })
}

#[path = "oriented_bounds_axis_support_evaluator.rs"]
pub(super) mod evaluator;

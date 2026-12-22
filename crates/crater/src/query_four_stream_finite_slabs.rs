//! Shared candidate cross-ray slabs, extracted unchanged from 06803b34.
//! Original finite proof and scalar fallback remain unchanged.
use super::*;
use glam::Vec4;

// Match glam 0.33.5 Vec3's explicit comparison/else selection exactly.
// Native Vec4 min/max is deliberately not the arithmetic specification.
pub(super) fn original_min(a: Vec4, b: Vec4) -> Vec4 {
    Vec4::select(a.cmplt(b), a, b)
}
pub(super) fn original_max(a: Vec4, b: Vec4) -> Vec4 {
    Vec4::select(a.cmpgt(b), a, b)
}

// Caller invariant: every active lane has the ORIGINAL finite dispatch/root
// proof and its node is contained by that proven root. No admission is widened.
// Inactive lanes can contain arbitrary values; sanitize BEFORE arithmetic.
pub(super) fn finite_slab_batch(
    traversals: [RayTraversal; 4],
    nodes: [PackedBvhNode; 4],
    limits: [f32; 4],
    active: [bool; 4],
) -> [Option<(f32, f32)>; 4] {
    const RELATIVE_ERROR: f32 = 4.0 * f32::EPSILON;
    const ABSOLUTE_ERROR: f32 = f32::from_bits(4);
    let mut lower = [Vec4::ZERO; 3];
    let mut upper = [Vec4::ZERO; 3];
    for axis in 0..3 {
        let origin = Vec4::from_array(std::array::from_fn(|lane| {
            if active[lane] {
                traversals[lane].ray.origin[axis]
            } else {
                0.0
            }
        }));
        let inverse = Vec4::from_array(std::array::from_fn(|lane| {
            if active[lane] {
                traversals[lane].inverse_direction[axis]
            } else {
                1.0
            }
        }));
        let minimum = Vec4::from_array(std::array::from_fn(|lane| {
            if active[lane] {
                nodes[lane].min[axis]
            } else {
                0.0
            }
        }));
        let maximum = Vec4::from_array(std::array::from_fn(|lane| {
            if active[lane] {
                nodes[lane].max[axis]
            } else {
                0.0
            }
        }));
        let a = (minimum - origin) * inverse;
        let b = (maximum - origin) * inverse;
        let aa = a.to_array();
        let bb = b.to_array();
        for lane in 0..4 {
            if active[lane] {
                debug_assert!(!traversals[lane].has_parallel_axis());
                // Same finite-product precondition as the copied original.
                // Envelope overflow to infinity is NOT excluded.
                debug_assert!(aa[lane].is_finite() && bb[lane].is_finite());
            }
        }
        let lo = original_min(a, b);
        let hi = original_max(a, b);
        lower[axis] = lo - (lo.abs() * Vec4::splat(RELATIVE_ERROR) + Vec4::splat(ABSOLUTE_ERROR));
        upper[axis] = hi + (hi.abs() * Vec4::splat(RELATIVE_ERROR) + Vec4::splat(ABSOLUTE_ERROR));
    }
    // Original Vec3 reduction is right-nested; preserve that exact grouping.
    // These vectors still represent FOUR RAYS, never four coordinates of one.
    let near = original_max(lower[0], original_max(lower[1], lower[2])).to_array();
    let far = original_min(upper[0], original_min(upper[1], upper[2])).to_array();
    std::array::from_fn(|lane| {
        if !active[lane] {
            return None;
        }
        // Keep the original scalar f32 max/min operations and operand order.
        let near = near[lane].max(0.0);
        let far = far[lane].min(limits[lane]);
        (far >= near).then_some((near, far))
    })
}

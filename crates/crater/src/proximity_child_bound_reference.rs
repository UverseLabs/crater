//! Child of child_bound_trial. Independent frozen arithmetic from current
//! proximity.rs (source SHA256 recorded in companion integration note).
//! No numerical call to production/candidate transform or lower helpers.
use super::*;

fn outward(bounds: Bounds64) -> Bounds64 {
    Bounds64 {
        minimum: DVec3::new(
            bounds.minimum.x.next_down(),
            bounds.minimum.y.next_down(),
            bounds.minimum.z.next_down(),
        ),
        maximum: DVec3::new(
            bounds.maximum.x.next_up(),
            bounds.maximum.y.next_up(),
            bounds.maximum.z.next_up(),
        ),
    }
}

fn transform_point(transform: Affine64, point: DVec3) -> DVec3 {
    transform.linear * point + transform.translation
}

pub(in crate::proximity) fn transform_bounds(transform: Affine64, bounds: Bounds64) -> Bounds64 {
    if transform.linear == DMat3::IDENTITY {
        if transform.translation == DVec3::ZERO {
            return bounds;
        }
        return outward(Bounds64 {
            minimum: bounds.minimum + transform.translation,
            maximum: bounds.maximum + transform.translation,
        });
    }
    // Independently enumerate the corners for the expansion audit.
    let mut result = Bounds64::empty();
    for x in [bounds.minimum.x, bounds.maximum.x] {
        for y in [bounds.minimum.y, bounds.maximum.y] {
            for z in [bounds.minimum.z, bounds.maximum.z] {
                let p = transform_point(transform, DVec3::new(x, y, z));
                result.minimum = result.minimum.min(p);
                result.maximum = result.maximum.max(p);
            }
        }
    }
    outward(result)
}

fn positive_difference_lower(larger: f64, smaller: f64) -> f64 {
    nonnegative_next_down(larger - smaller)
}

fn nonnegative_next_down(value: f64) -> f64 {
    if value > 0.0 {
        value.next_down().max(0.0)
    } else {
        0.0
    }
}

pub(in crate::proximity) fn squared_distance_lower(bounds: Bounds64, other: Bounds64) -> f64 {
    let mut total = 0.0;
    for axis in 0..3 {
        let delta = if bounds.maximum[axis] < other.minimum[axis] {
            positive_difference_lower(other.minimum[axis], bounds.maximum[axis])
        } else if other.maximum[axis] < bounds.minimum[axis] {
            positive_difference_lower(bounds.minimum[axis], other.maximum[axis])
        } else {
            0.0
        };
        total = nonnegative_next_down(total + nonnegative_next_down(delta * delta));
    }
    total
}

pub(in crate::proximity) fn expansion<const N: usize>(
    source: [(u32, u32); N],
    a: ProximityInstance<'_>,
    b: ProximityInstance<'_>,
    from_a: Affine64,
    from_b: Affine64,
) -> Expansion<N> {
    let operands = source.map(|(node_a, node_b)| {
        (
            transform_bounds(from_a, a.prepared.nodes[node_a as usize].bounds),
            transform_bounds(from_b, b.prepared.nodes[node_b as usize].bounds),
        )
    });
    let mut pairs = std::array::from_fn(|i| NodePair {
        a: source[i].0,
        b: source[i].1,
        lower: squared_distance_lower(operands[i].0, operands[i].1),
    });
    pairs.sort_unstable_by(|left, right| {
        right
            .lower
            .total_cmp(&left.lower)
            .then_with(|| right.a.cmp(&left.a))
            .then_with(|| right.b.cmp(&left.b))
    });
    Expansion {
        sorted: pairs,
        operands,
        calls_a: N,
        calls_b: N,
        reused: false,
    }
}

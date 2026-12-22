//! Test-only expansion-local bound reuse; no runtime/query selection.
use super::*;

pub(super) struct Expansion<const N: usize> {
    pub(super) sorted: [NodePair; N],
    // Actual original-input-order operands fed to SAME lower expression.
    pub(super) operands: [(Bounds64, Bounds64); N],
    pub(super) calls_a: usize,
    pub(super) calls_b: usize,
    pub(super) reused: bool,
}

pub(super) fn expansion<const N: usize>(
    pairs: [(u32, u32); N],
    a: ProximityInstance<'_>,
    b: ProximityInstance<'_>,
    from_a: Affine64,
    from_b: Affine64,
) -> Expansion<N> {
    let mut calls_a = 0;
    let mut calls_b = 0;
    let mut bound_a = |id: u32| {
        calls_a += 1;
        from_a.transform_bounds(a.prepared.nodes[id as usize].bounds)
    };
    let mut bound_b = |id: u32| {
        calls_b += 1;
        from_b.transform_bounds(b.prepared.nodes[id as usize].bounds)
    };
    let mut operands = [(Bounds64::empty(), Bounds64::empty()); N];
    let mut reused = false;
    if N == 4
        && pairs[0].0 == pairs[1].0
        && pairs[2].0 == pairs[3].0
        && pairs[0].1 == pairs[2].1
        && pairs[1].1 == pairs[3].1
    {
        let a0 = bound_a(pairs[0].0);
        let a1 = if pairs[2].0 == pairs[0].0 {
            a0
        } else {
            bound_a(pairs[2].0)
        };
        let b0 = bound_b(pairs[0].1);
        let b1 = if pairs[1].1 == pairs[0].1 {
            b0
        } else {
            bound_b(pairs[1].1)
        };
        operands[0] = (a0, b0);
        operands[1] = (a0, b1);
        operands[2] = (a1, b0);
        operands[3] = (a1, b1);
        reused = true;
    } else if N == 2 && pairs[0].0 == pairs[1].0 {
        let av = bound_a(pairs[0].0);
        let b0 = bound_b(pairs[0].1);
        let b1 = if pairs[1].1 == pairs[0].1 {
            b0
        } else {
            bound_b(pairs[1].1)
        };
        operands[0] = (av, b0);
        operands[1] = (av, b1);
        reused = true;
    } else if N == 2 && pairs[0].1 == pairs[1].1 {
        let bv = bound_b(pairs[0].1);
        let a0 = bound_a(pairs[0].0);
        let a1 = bound_a(pairs[1].0);
        operands[0] = (a0, bv);
        operands[1] = (a1, bv);
        reused = true;
    } else {
        // ALL unrecognized N/tuple patterns retain original per-pair work.
        for (i, &(ai, bi)) in pairs.iter().enumerate() {
            operands[i] = (bound_a(ai), bound_b(bi));
        }
    }
    let mut sorted = std::array::from_fn(|i| NodePair {
        a: pairs[i].0,
        b: pairs[i].1,
        lower: operands[i].0.squared_distance_lower(operands[i].1),
    });
    sorted.sort_unstable_by(|left, right| {
        right
            .lower
            .total_cmp(&left.lower)
            .then_with(|| right.a.cmp(&left.a))
            .then_with(|| right.b.cmp(&left.b))
    });
    Expansion {
        sorted,
        operands,
        calls_a,
        calls_b,
        reused,
    }
}
#[path = "proximity_child_bound_reference.rs"]
pub(super) mod reference;

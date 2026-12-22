//! Private previous-triangle projection reuse proof; no production dispatch.
//! Root executes correctness and actual-query census separately from timing.
use super::*;

#[path = "proximity_original_leaf_observer.rs"]
pub(super) mod original_leaf_observer;

#[derive(Default, Debug)]
struct Census {
    pairs: usize,
    intersection_attempts: usize,
    intersection_returns: usize,
    projection_calls: usize,
    hits: usize,
    edge_pairs: usize,
    original_projection_calls: usize,
    original_intersection_attempts: usize,
    original_edge_pairs: usize,
}

#[derive(Clone, Copy)]
struct Entry {
    vertex: u32,
    // Proof-only point payload checks that the caller supplies valid source IDs.
    point: DVec3,
    barycentric: [f64; 3],
}

struct RowMemo {
    triangle_a: Triangle64,
    a: [DVec3; 3],
    previous: Option<[Entry; 3]>,
    census: Census,
}

impl RowMemo {
    fn new(triangle_a: Triangle64, a: [DVec3; 3]) -> Self {
        Self {
            triangle_a,
            a,
            previous: None,
            census: Census::default(),
        }
    }

    /// Caller starts a new RowMemo for EVERY actual A row in a leaf pair.
    /// IDs come from prepared_b.mesh.triangles()[triangle_b.index], never from
    /// approximate positions, geometric welding, or a sentinel ID.
    fn pair<const REUSE: bool>(
        &mut self,
        triangle_b: Triangle64,
        b: [DVec3; 3],
        ids: [u32; 3],
        disjoint: bool,
    ) -> PairCandidate {
        let triangle_a = self.triangle_a;
        let a = self.a;
        let edges = [(0, 1), (1, 2), (2, 0)];
        self.census.pairs += 1;
        let mut intersection: Option<PairCandidate> = None;
        if !disjoint {
            for &(first, second) in &edges {
                self.census.intersection_attempts += 1;
                if let Some((parameter, barycentric_b)) =
                    segment_triangle_intersection(a[first], a[second], b)
                {
                    let mut barycentric_a = [0.0; 3];
                    barycentric_a[first] = 1.0 - parameter;
                    barycentric_a[second] = parameter;
                    let position = a[first].lerp(a[second], parameter);
                    let candidate = PairCandidate {
                        squared_distance: 0.0,
                        triangle_a: triangle_a.index,
                        triangle_b: triangle_b.index,
                        local_a: position,
                        local_b: position,
                        barycentric_a,
                        barycentric_b,
                    };
                    if intersection.is_none_or(|best| candidate.precedes(best)) {
                        intersection = Some(candidate);
                    }
                }
                self.census.intersection_attempts += 1;
                if let Some((parameter, barycentric_a)) =
                    segment_triangle_intersection(b[first], b[second], a)
                {
                    let mut barycentric_b = [0.0; 3];
                    barycentric_b[first] = 1.0 - parameter;
                    barycentric_b[second] = parameter;
                    let position = b[first].lerp(b[second], parameter);
                    let candidate = PairCandidate {
                        squared_distance: 0.0,
                        triangle_a: triangle_a.index,
                        triangle_b: triangle_b.index,
                        local_a: position,
                        local_b: position,
                        barycentric_a,
                        barycentric_b,
                    };
                    if intersection.is_none_or(|best| candidate.precedes(best)) {
                        intersection = Some(candidate);
                    }
                }
            }
            if let Some(intersection) = intersection {
                self.census.intersection_returns += 1;
                // No point projection occurred. Preserve the previous evaluated
                // non-intersection triangle, not fabricated empty entries.
                return intersection;
            }
        }
        self.census.projection_calls += 1;
        let mut best = pair_from_point_triangle(
            a[0],
            [1.0, 0.0, 0.0],
            b,
            triangle_a.index,
            triangle_b.index,
            true,
        );
        for (index, barycentric) in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            .into_iter()
            .enumerate()
            .skip(1)
        {
            self.census.projection_calls += 1;
            let candidate = pair_from_point_triangle(
                a[index],
                barycentric,
                b,
                triangle_a.index,
                triangle_b.index,
                true,
            );
            if candidate.precedes(best) {
                best = candidate;
            }
        }
        // Snapshot old entries; never overwrite them during the current corner
        // lookup. Duplicate IDs in either triangle are valid.
        let previous = self.previous;
        let mut next = [Entry {
            vertex: 0,
            point: DVec3::ZERO,
            barycentric: [0.0; 3],
        }; 3];
        for (index, barycentric_b) in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            .into_iter()
            .enumerate()
        {
            let found = if REUSE {
                previous
                    .as_ref()
                    .and_then(|entries| entries.iter().find(|entry| entry.vertex == ids[index]))
            } else {
                None
            };
            let barycentric_a = if let Some(entry) = found {
                assert_eq!(
                    entry.point.to_array().map(f64::to_bits),
                    b[index].to_array().map(f64::to_bits),
                    "same source vertex ID must supply bit-identical point"
                );
                self.census.hits += 1;
                entry.barycentric
            } else {
                self.census.projection_calls += 1;
                closest_triangle_barycentric(b[index], a)
            };
            next[index] = Entry {
                vertex: ids[index],
                point: b[index],
                barycentric: barycentric_a,
            };
            // Same statements/operand order as point_is_a=false original helper.
            let local_a = barycentric_position(a, barycentric_a);
            let local_b = b[index];
            let candidate = PairCandidate {
                squared_distance: squared_distance(local_a, local_b),
                triangle_a: triangle_a.index,
                triangle_b: triangle_b.index,
                local_a,
                local_b,
                barycentric_a,
                barycentric_b,
            };
            if candidate.precedes(best) {
                best = candidate;
            }
        }
        self.previous = Some(next);
        for &(a0, a1) in &edges {
            for &(b0, b1) in &edges {
                self.census.edge_pairs += 1;
                let (parameter_a, parameter_b) =
                    closest_segment_parameters(a[a0], a[a1], b[b0], b[b1]);
                let local_a = a[a0].lerp(a[a1], parameter_a);
                let local_b = b[b0].lerp(b[b1], parameter_b);
                let mut barycentric_a = [0.0; 3];
                barycentric_a[a0] = 1.0 - parameter_a;
                barycentric_a[a1] = parameter_a;
                let mut barycentric_b = [0.0; 3];
                barycentric_b[b0] = 1.0 - parameter_b;
                barycentric_b[b1] = parameter_b;
                let candidate = PairCandidate {
                    squared_distance: squared_distance(local_a, local_b),
                    triangle_a: triangle_a.index,
                    triangle_b: triangle_b.index,
                    local_a,
                    local_b,
                    barycentric_a,
                    barycentric_b,
                };
                if candidate.precedes(best) {
                    best = candidate;
                }
            }
        }
        best
    }
}

fn assert_candidate_bits(left: PairCandidate, right: PairCandidate) {
    assert_eq!(left.triangle_a, right.triangle_a);
    assert_eq!(left.triangle_b, right.triangle_b);
    assert_eq!(
        left.squared_distance.to_bits(),
        right.squared_distance.to_bits()
    );
    assert_eq!(
        left.local_a.to_array().map(f64::to_bits),
        right.local_a.to_array().map(f64::to_bits)
    );
    assert_eq!(
        left.local_b.to_array().map(f64::to_bits),
        right.local_b.to_array().map(f64::to_bits)
    );
    assert_eq!(
        left.barycentric_a.map(f64::to_bits),
        right.barycentric_a.map(f64::to_bits)
    );
    assert_eq!(
        left.barycentric_b.map(f64::to_bits),
        right.barycentric_b.map(f64::to_bits)
    );
}

fn triangle(index: u32, vertices: [DVec3; 3]) -> Triangle64 {
    Triangle64::new(index, vertices[0], vertices[1], vertices[2])
}

fn checked_pair(row: &mut RowMemo, b: [DVec3; 3], ids: [u32; 3], index: u32, disjoint: bool) {
    let source = triangle(index, b);
    let original = triangle_pair_distance_transformed(row.triangle_a, source, row.a, b, disjoint);
    // The literal public kernel is the bit oracle. The separately executed
    // const-false draft counts original-body source operations, NOT instructions
    // or production observer events. Assert that its rich bits agree too.
    let mut counted_original = RowMemo::new(row.triangle_a, row.a);
    let counted = counted_original.pair::<false>(source, b, ids, disjoint);
    assert_candidate_bits(original, counted);
    let actual = row.pair::<true>(source, b, ids, disjoint);
    assert_candidate_bits(original, actual);
    row.census.original_projection_calls += counted_original.census.projection_calls;
    row.census.original_intersection_attempts += counted_original.census.intersection_attempts;
    row.census.original_edge_pairs += counted_original.census.edge_pairs;
}

#[test]
fn shared_edge_reuses_two_completed_projections_and_preserves_b_corner_basis() {
    let a = [DVec3::ZERO, DVec3::X, DVec3::Y];
    let p = [
        DVec3::new(-1.0, -1.0, 2.0),
        DVec3::new(2.0, -1.0, 2.0),
        DVec3::new(-1.0, 2.0, 2.0),
        DVec3::new(2.0, 2.0, 2.0),
    ];
    let mut row = RowMemo::new(triangle(u32::MAX, a), a);
    checked_pair(&mut row, [p[0], p[1], p[2]], [10, 11, 12], 1, true);
    checked_pair(&mut row, [p[2], p[1], p[3]], [12, 11, 13], 2, true);
    assert_eq!(row.census.hits, 2);
    assert_eq!(row.census.projection_calls, 10); // Original executes twelve.
    assert_eq!(row.census.original_projection_calls, 12);
    assert_eq!(row.census.edge_pairs, 18);
    assert_eq!(row.census.intersection_attempts, 0);
}

#[test]
fn identical_positions_with_distinct_source_ids_do_not_hit() {
    let a = [DVec3::ZERO, DVec3::X, DVec3::Y];
    let b = a.map(|p| p + DVec3::Z);
    let mut row = RowMemo::new(triangle(5, a), a);
    checked_pair(&mut row, b, [1, 2, 3], 6, true);
    checked_pair(&mut row, b, [4, 5, 6], 7, true);
    assert_eq!(row.census.hits, 0);
    assert_eq!(row.census.projection_calls, 12);
}

#[test]
fn degenerate_repeated_reversed_and_nonmanifold_incidence_rows_match_original() {
    let source = [
        DVec3::new(-0.0, 0.0, 2.0),
        DVec3::new(1.0, 0.0, 2.0),
        DVec3::new(0.0, 1.0, 2.0),
        DVec3::new(0.0, -1.0, 2.0),
        DVec3::new(0.0, 0.0, 3.0),
    ];
    // Three faces share the indexed 0--1 edge (no manifold assumption), plus
    // reversed duplicates, repeated vertices, a line and a point.
    let faces = [
        [0, 1, 2],
        [1, 0, 3],
        [0, 1, 4],
        [2, 1, 0],
        [0, 0, 1],
        [0, 1, 1],
        [0, 0, 0],
    ];
    for a in [
        [DVec3::ZERO, DVec3::X, DVec3::Y],
        [DVec3::ZERO, DVec3::X, DVec3::X * 2.0],
        [DVec3::ZERO; 3],
    ] {
        for disjoint in [false, true] {
            let mut row = RowMemo::new(triangle(42, a), a);
            for (index, face) in faces.into_iter().enumerate() {
                checked_pair(
                    &mut row,
                    face.map(|i| source[i]),
                    face.map(|i| i as u32),
                    index as u32,
                    disjoint,
                );
            }
            assert!(row.census.hits > 0);
            assert_eq!(
                row.census.projection_calls + row.census.hits,
                6 * faces.len()
            );
            assert_eq!(row.census.original_projection_calls, 6 * faces.len());
            assert_eq!(row.census.original_edge_pairs, row.census.edge_pairs);
            assert_eq!(
                row.census.original_intersection_attempts,
                row.census.intersection_attempts
            );
            assert_eq!(row.census.edge_pairs, 9 * faces.len());
        }
    }
}

#[test]
fn overlapping_intersection_keeps_original_first_feature_and_previous_cache() {
    let a = [DVec3::ZERO, DVec3::X, DVec3::Y];
    let b = [
        DVec3::new(0.25, 0.25, -1.0),
        DVec3::new(0.25, 0.25, 1.0),
        DVec3::new(0.75, 0.25, 0.0),
    ];
    let mut row = RowMemo::new(triangle(0, a), a);
    checked_pair(&mut row, b, [u32::MAX, 8, 9], 10, false);
    assert_eq!(row.census.intersection_returns, 1);
    assert_eq!(row.census.intersection_attempts, 6);
    assert_eq!(row.census.projection_calls, 0);
    assert_eq!(row.census.edge_pairs, 0);
    assert!(row.previous.is_none());
}

#[test]
fn new_a_row_is_cold_and_source_id_zero_and_max_are_real_keys() {
    let a = [DVec3::ZERO, DVec3::X, DVec3::Y];
    let b = a.map(|p| p + DVec3::Z);
    for target in [a, a.map(|p| p + DVec3::X * 4.0)] {
        let mut row = RowMemo::new(triangle(1, target), target);
        checked_pair(&mut row, b, [0, u32::MAX, 2], 2, true);
        assert_eq!(row.census.hits, 0);
        checked_pair(&mut row, [b[2], b[0], b[1]], [2, 0, u32::MAX], 3, true);
        assert_eq!(row.census.hits, 3);
        assert_eq!(row.census.projection_calls, 9);
    }
}

#[test]
#[should_panic(expected = "same source vertex ID must supply bit-identical point")]
fn proof_observer_refuses_an_invalid_source_id_alias() {
    let a = [DVec3::ZERO, DVec3::X, DVec3::Y];
    let b = a.map(|p| p + DVec3::Z);
    let mut row = RowMemo::new(triangle(1, a), a);
    checked_pair(&mut row, b, [0, 1, 2], 2, true);
    row.pair::<true>(triangle(3, b), b.map(|p| p + DVec3::X), [0, 1, 2], true);
}

#[test]
fn deterministic_finite_f32_clouds_and_corner_permutations_keep_all_bits() {
    let permutations = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut state = 0x36a7_291d_u32;
    for sample in 0..128 {
        let mut source = [DVec3::ZERO; 7];
        for point in &mut source {
            let mut coordinates = [0.0_f32; 3];
            for coordinate in &mut coordinates {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                *coordinate = ((state % 1001) as f32 - 500.0) / 31.0;
            }
            *point = point64(coordinates);
        }
        let a = [source[0], source[1], source[2]];
        let faces = [[3, 4, 5], [5, 4, 6], [3, 6, 4], [4, 4, 3]];
        for permutation in permutations {
            // disjoint=true route is used only for positive conservative AABB
            // gaps. Original false route remains independently compared too.
            let mut row = RowMemo::new(triangle(sample, a), a);
            for (index, face) in faces.into_iter().enumerate() {
                let ids = permutation.map(|corner| face[corner]);
                let b = ids.map(|id| source[id]);
                let disjoint =
                    Bounds64::from_points(a).squared_distance_lower(Bounds64::from_points(b)) > 0.0;
                checked_pair(&mut row, b, ids.map(|id| id as u32), index as u32, disjoint);
            }
            assert_eq!(
                row.census.original_projection_calls,
                row.census.projection_calls + row.census.hits
            );
            assert_eq!(row.census.original_edge_pairs, row.census.edge_pairs);
            assert_eq!(
                row.census.original_intersection_attempts,
                row.census.intersection_attempts
            );
        }
    }
}

#[test]
fn microscopic_maximum_and_signed_zero_vertices_are_not_approximately_keyed() {
    for scale in [f64::from(f32::from_bits(1)), f64::from(f32::MAX), 1.0] {
        let a = [
            DVec3::new(-0.0, 0.0, 0.0),
            DVec3::X * scale,
            DVec3::Y * scale,
        ];
        let source = [
            DVec3::new(-0.0, 0.0, scale * 3.0),
            DVec3::new(scale, 0.0, scale * 3.0),
            DVec3::new(0.0, scale, scale * 3.0),
            DVec3::new(scale, scale, scale * 3.0),
        ];
        let mut row = RowMemo::new(triangle(1, a), a);
        for (index, ids) in [[0, 1, 2], [2, 1, 3], [3, 1, 0], [0, 0, 0]]
            .into_iter()
            .enumerate()
        {
            checked_pair(
                &mut row,
                ids.map(|id| source[id]),
                ids.map(|id| id as u32),
                index as u32,
                true,
            );
        }
        assert!(row.census.hits > 0);
        assert_eq!(
            row.census.original_projection_calls,
            row.census.projection_calls + row.census.hits
        );
    }
}

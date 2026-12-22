//! Public compact-projection contract checks, independent of leaf layout/SIMD.
//! These are deterministic correctness fixtures, never benchmark assertions.

use crater::Vec3;
use crater::pointcloud::{PointCloud, PointCloudError, PointProjection};

fn distance_f32(query: Vec3, point: Vec3) -> f32 {
    let [qx, qy, qz] = query.to_array();
    let [px, py, pz] = point.to_array();
    let dx = qx - px;
    let dy = qy - py;
    let dz = qz - pz;
    // Preserve the compact scalar contract's rounding at each f32 operation.
    // No production traversal, vector dot product, widening or fused multiply-add.
    (dx * dx + dy * dy) + dz * dz
}

fn distance_f64(query: Vec3, point: Vec3) -> f64 {
    let [qx, qy, qz] = query.to_array().map(f64::from);
    let [px, py, pz] = point.to_array().map(f64::from);
    let dx = qx - px;
    let dy = qy - py;
    let dz = qz - pz;
    (dx * dx + dy * dy) + dz * dz
}

fn exhaustive_wide(points: &[Vec3], query: Vec3) -> (u32, f64) {
    let mut best = (u32::MAX, f64::INFINITY);
    for (index, &point) in points.iter().enumerate() {
        let distance = distance_f64(query, point);
        if distance < best.1 || (distance == best.1 && index < best.0 as usize) {
            best = (index as u32, distance);
        }
    }
    best
}

fn exhaustive_compact(points: &[Vec3], query: Vec3) -> PointProjection {
    let mut best = PointProjection {
        index: u32::MAX,
        distance_squared: f32::INFINITY,
    };
    for (index, &point) in points.iter().enumerate() {
        let distance = distance_f32(query, point);
        if distance < best.distance_squared
            || (distance == best.distance_squared && index < best.index as usize)
        {
            best = PointProjection {
                index: index as u32,
                distance_squared: distance,
            };
        }
    }
    if !best.distance_squared.is_finite() {
        let (index, distance) = exhaustive_wide(points, query);
        best = PointProjection {
            index,
            distance_squared: distance as f32,
        };
    }
    best
}

fn assert_projection(actual: PointProjection, expected: PointProjection, context: &str) {
    assert_eq!(actual.index, expected.index, "source ID: {context}");
    assert_eq!(
        actual.distance_squared.to_bits(),
        expected.distance_squared.to_bits(),
        "compact distance bits: {context}"
    );
}

fn assert_scalar_queries(cloud: &PointCloud, queries: &[Vec3]) {
    for (index, &query) in queries.iter().enumerate() {
        let context = format!("{} points, query {index}: {query:?}", cloud.len());
        assert_projection(
            cloud.nearest_projection(query).unwrap(),
            exhaustive_compact(cloud.points(), query),
            &context,
        );
        // Rich nearest remains its independent f64 contract, not compact-f32
        // parity. Rounded compact ties are allowed to choose another source ID.
        let expected = exhaustive_wide(cloud.points(), query);
        let rich = cloud.nearest(query).unwrap();
        assert_eq!(rich.index, expected.0, "rich source ID: {context}");
        assert_eq!(
            rich.distance_squared.to_bits(),
            expected.1.to_bits(),
            "rich distance: {context}"
        );
        assert_eq!(
            rich.position.to_array().map(f64::to_bits),
            cloud.points()[expected.0 as usize]
                .to_array()
                .map(|value| f64::from(value).to_bits()),
            "rich source position: {context}"
        );
    }
}

fn assert_batch(cloud: &PointCloud, queries: &[Vec3]) {
    let actual = cloud.nearest_projection_batch(queries).unwrap();
    assert_eq!(actual.len(), queries.len());
    for (index, (&query, projection)) in queries.iter().zip(actual).enumerate() {
        assert_projection(
            projection,
            exhaustive_compact(cloud.points(), query),
            &format!(
                "{} points, batch {} at index {index}",
                cloud.len(),
                queries.len()
            ),
        );
    }
}

fn scattered_points(count: usize) -> Vec<Vec3> {
    (0..count)
        .map(|index| {
            // Source order intentionally differs from all coordinate sort orders.
            // Distinct prime periods and non-power-of-two divisors exercise f32
            // rounding, while each stream is stable and far from overflow.
            Vec3::new(
                ((index * 73 + 19) % 8191) as f32 / 37.0 - 90.0,
                ((index * 151 + 7) % 8191) as f32 / 53.0 - 65.0,
                ((index * 47 + 31) % 8191) as f32 / 71.0 - 45.0,
            )
        })
        .collect()
}

fn varied_queries(points: &[Vec3], count: usize) -> Vec<Vec3> {
    (0..count)
        .map(|index| {
            let point = points[(index * 97 + 13) % points.len()];
            match index % 5 {
                0 => point,
                1 => point + Vec3::new(0.03125, -0.09375, 0.15625),
                2 => Vec3::new(-200.0 + (index % 173) as f32, 103.25, -19.5),
                3 => point * 0.5,
                _ => Vec3::new(89.125, (index % 101) as f32 - 43.0, -113.75),
            }
        })
        .collect()
}

#[test]
fn every_short_tail_and_large_leaf_boundary_matches_exhaustive_projection() {
    let counts = (1..=40).chain([63, 64, 65, 255, 256, 257, 481, 482, 483, 4095, 4096, 4097]);
    for count in counts {
        let points = scattered_points(count);
        let mut queries = varied_queries(&points, 19);
        // Exact queries exercise every short leaf lane and tail, not just the
        // globally nearest source. Larger cases sample both source-order ends.
        if count <= 65 {
            queries.extend_from_slice(&points);
        } else {
            queries.extend_from_slice(&points[..17]);
            queries.extend_from_slice(&points[count - 17..]);
        }
        let cloud = PointCloud::new(points).unwrap();
        assert_scalar_queries(&cloud, &queries);
        assert_batch(&cloud, &queries);
    }
}

#[test]
fn batches_preserve_order_across_serial_parallel_and_compact_pool_boundaries() {
    for count in [17, 257, 481, 4096, 4097] {
        let points = scattered_points(count);
        let queries = varied_queries(&points, 257);
        let cloud = PointCloud::new(points).unwrap();
        for batch in [0, 1, 255, 256, 257] {
            assert_batch(&cloud, &queries[..batch]);
        }
    }
    let points = scattered_points(483);
    let queries = varied_queries(&points, 4096);
    let cloud = PointCloud::new(points).unwrap();
    assert_batch(&cloud, &queries);
    let reversed: Vec<_> = queries.into_iter().rev().collect();
    assert_batch(&cloud, &reversed);
}

#[test]
fn duplicates_equidistant_sources_and_signed_zero_always_use_lower_source_id() {
    for count in [
        3, 4, 5, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257, 481, 482, 483,
    ] {
        let shell = [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z];
        let points: Vec<_> = (0..count)
            .map(|index| shell[(index * 5 + 3) % shell.len()])
            .collect();
        let cloud = PointCloud::new(points).unwrap();
        assert_scalar_queries(
            &cloud,
            &[Vec3::ZERO, Vec3::new(-0.0, 0.0, -0.0), shell[0], shell[3]],
        );
        assert_eq!(cloud.nearest_projection(Vec3::ZERO).unwrap().index, 0);
        assert_batch(&cloud, &vec![Vec3::ZERO; 257]);
    }
    let cloud = PointCloud::new(vec![
        Vec3::new(-0.0, 0.0, -0.0),
        Vec3::ZERO,
        Vec3::new(0.0, -0.0, 0.0),
        Vec3::X,
        -Vec3::X,
    ])
    .unwrap();
    assert_scalar_queries(&cloud, &[Vec3::ZERO, Vec3::new(-0.0, -0.0, -0.0)]);
    let projected = cloud.nearest_projection(Vec3::ZERO).unwrap();
    assert_eq!(projected.index, 0);
    assert_eq!(projected.distance_squared.to_bits(), 0.0_f32.to_bits());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn compact_batch_covers_tails_with_more_workers_than_blocks() {
    // Bypass the compact-cloud pool so every requested worker count is exercised.
    let points = scattered_points(4097);
    let queries = varied_queries(&points, 257);
    let cloud = PointCloud::new(points).unwrap();
    for threads in [1, 3, 16, 33] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            for length in [256, 257] {
                assert_batch(&cloud, &queries[..length]);
                let mut invalid = queries[..length].to_vec();
                invalid[length - 1].x = f32::NAN;
                invalid[1].y = f32::INFINITY;
                assert_eq!(
                    cloud.nearest_projection_batch(&invalid).unwrap_err(),
                    PointCloudError::NonFiniteBatchQuery { index: 1 }
                );
            }
        });
    }
}

#[test]
fn compact_rounded_ties_do_not_change_rich_nearest_semantics() {
    let cloud = PointCloud::new(vec![Vec3::new(1.0, 1.0 / 4096.0, 0.0), Vec3::X]).unwrap();
    // 1 + 2^-24 rounds to 1 in f32; the extra term remains visible in f64.
    assert_scalar_queries(&cloud, &[Vec3::ZERO]);
    assert_eq!(cloud.nearest_projection(Vec3::ZERO).unwrap().index, 0);
    assert_eq!(cloud.nearest(Vec3::ZERO).unwrap().index, 1);
    assert_batch(&cloud, &vec![Vec3::ZERO; 257]);
}

#[test]
fn subnormal_inputs_and_underflowed_distances_keep_f32_tie_contract() {
    let tiny = f32::from_bits(1);
    let points = vec![
        Vec3::splat(f32::MIN_POSITIVE),
        Vec3::ZERO,
        Vec3::new(tiny, -tiny, 0.0),
        Vec3::new(-tiny, tiny, -0.0),
        Vec3::new(1e-22, -1e-22, 1e-22),
        Vec3::new(-1e-20, 1e-20, 0.0),
    ];
    let queries = vec![
        Vec3::ZERO,
        Vec3::splat(tiny),
        Vec3::splat(-tiny),
        Vec3::splat(f32::MIN_POSITIVE),
        Vec3::new(1e-22, 0.0, -1e-22),
    ];
    let cloud = PointCloud::new(points).unwrap();
    assert_scalar_queries(&cloud, &queries);
    assert_eq!(cloud.nearest_projection(Vec3::ZERO).unwrap().index, 0);
    assert_eq!(cloud.nearest(Vec3::ZERO).unwrap().index, 1);
    let batch: Vec<_> = queries.iter().copied().cycle().take(257).collect();
    assert_batch(&cloud, &batch);
}

#[test]
fn extreme_finite_points_use_wide_fallback_only_when_all_compact_distances_overflow() {
    let maximum = f32::MAX;
    for count in [3, 4, 5, 16, 17, 31, 33, 65] {
        let points: Vec<_> = (0..count)
            .map(|index| match index % 4 {
                0 => Vec3::splat(maximum),
                1 => Vec3::splat(maximum / 2.0),
                2 => Vec3::new(maximum, maximum / 2.0, maximum),
                _ => Vec3::splat(maximum / 2.0),
            })
            .collect();
        let cloud = PointCloud::new(points).unwrap();
        let queries = [
            Vec3::splat(-maximum),
            Vec3::ZERO,
            Vec3::splat(maximum),
            Vec3::splat(maximum / 2.0),
        ];
        assert_scalar_queries(&cloud, &queries);
        for query in &queries[..2] {
            assert!(
                cloud
                    .points()
                    .iter()
                    .all(|&point| !distance_f32(*query, point).is_finite())
            );
            let actual = cloud.nearest_projection(*query).unwrap();
            assert_eq!(
                actual.index, 1,
                "wide fallback must not retain first infinite-distance source"
            );
            assert_eq!(actual.distance_squared.to_bits(), f32::INFINITY.to_bits());
        }
        let batch: Vec<_> = queries.into_iter().cycle().take(257).collect();
        assert_batch(&cloud, &batch);
    }
    // Some SIMD lanes overflow in subtraction/squaring, but another is finite.
    let cloud = PointCloud::new(vec![
        Vec3::splat(maximum),
        Vec3::splat(-maximum),
        Vec3::new(2e19, 0.0, 0.0),
        Vec3::new(1e19, 0.0, 0.0),
        Vec3::new(1e19, 1.0, 0.0),
    ])
    .unwrap();
    assert_scalar_queries(
        &cloud,
        &[Vec3::ZERO, Vec3::splat(maximum), Vec3::splat(-maximum)],
    );
    assert_batch(&cloud, &vec![Vec3::ZERO; 257]);
}

#[test]
fn invalid_queries_report_the_earliest_input_index_before_and_after_parallel_threshold() {
    for point_count in [17, 4097] {
        let cloud = PointCloud::new(scattered_points(point_count)).unwrap();
        for invalid in [
            Vec3::new(f32::NAN, 0.0, 0.0),
            Vec3::new(0.0, f32::INFINITY, 0.0),
            Vec3::new(0.0, 0.0, f32::NEG_INFINITY),
        ] {
            assert_eq!(
                cloud.nearest_projection(invalid),
                Err(PointCloudError::NonFiniteQuery)
            );
        }
        for count in [1, 255, 256, 257, 4096] {
            for first in [0, count / 2, count - 1] {
                let mut queries = vec![Vec3::ZERO; count];
                // Write later errors first so construction order cannot be the oracle.
                queries[count - 1] = Vec3::new(0.0, 0.0, f32::NEG_INFINITY);
                if first + 1 < count {
                    queries[first + 1] = Vec3::new(0.0, f32::INFINITY, 0.0);
                }
                queries[first] = Vec3::new(f32::NAN, 0.0, 0.0);
                assert_eq!(
                    cloud.nearest_projection_batch(&queries),
                    Err(PointCloudError::NonFiniteBatchQuery { index: first })
                );
            }
        }
        // An error must not poison a subsequent ordinary or empty batch.
        assert_batch(&cloud, &[]);
        assert_batch(&cloud, &[Vec3::ZERO]);
    }
}

#[test]
fn finite_bit_patterns_and_adjacent_bounds_match_exhaustive_projection() {
    // Broad exponent coverage plus narrow clouds: the latter keep distances
    // competitive enough that pruning, rather than just overflow fallback, runs.
    let mut state = 0x73b9_142d_u32;
    let mut next_bits = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for exponent in [
        None,
        Some(0),
        Some(1),
        Some(50),
        Some(100),
        Some(127),
        Some(190),
        Some(254),
    ] {
        for count in [15, 16, 17, 31, 32, 33, 257] {
            let mut points = Vec::with_capacity(count);
            for _ in 0..count {
                let components = std::array::from_fn(|_| {
                    let bits = next_bits();
                    let exponent = exponent.unwrap_or((bits >> 23) % 255);
                    f32::from_bits((bits & 0x807f_ffff) | (exponent << 23))
                });
                points.push(Vec3::from_array(components));
            }
            let mut queries = vec![Vec3::ZERO, Vec3::splat(-0.0)];
            for point in points.iter().take(17) {
                queries.push(*point);
                for axis in 0..3 {
                    for upward in [false, true] {
                        let mut query = point.to_array();
                        query[axis] = if upward {
                            query[axis].next_up()
                        } else {
                            query[axis].next_down()
                        };
                        if query[axis].is_finite() {
                            queries.push(Vec3::from_array(query));
                        }
                    }
                }
            }
            for reverse in [false, true] {
                if reverse {
                    points.reverse();
                }
                let cloud = PointCloud::new(points.clone()).unwrap();
                assert_scalar_queries(&cloud, &queries);
                let batch: Vec<_> = queries.iter().copied().cycle().take(257).collect();
                assert_batch(&cloud, &batch);
            }
        }
    }
}

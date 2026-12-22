use std::collections::{BTreeSet, VecDeque};
use std::hint::black_box;
use std::time::{Duration, Instant};

use crater::{
    IsobandVertexSource, KRingSelection, Mesh, MeshAttributes, MultiContourLimits,
    MultiContourResource, NeighborhoodError, NeighborhoodLimits, NeighborhoodOptions,
    NeighborhoodResource, SliceError, SliceOptions, VertexNeighborhoodIndex,
    all_vertex_euclidean_neighborhoods, all_vertex_k_ring_neighborhoods, primitives,
    scalar_isobands, scalar_isocontours, scalar_multilevel_isocontours,
};

#[test]
fn multilevel_matches_repeated_single_levels_and_prunes_triangle_visits() {
    let mesh = primitives::deformed_sphere(1.0, 64, 32).unwrap();
    let scalars = mesh
        .vertices()
        .iter()
        .map(|position| f64::from(position[1]))
        .collect::<Vec<_>>();
    let levels = [-0.8, -0.4, 0.0, 0.4, 0.8, 0.0, -0.0];
    let actual = scalar_multilevel_isocontours(
        &mesh,
        &scalars,
        &levels,
        SliceOptions::default(),
        MultiContourLimits::default(),
    )
    .unwrap();

    assert_eq!(actual.levels.len(), levels.len());
    for (entry, &level) in actual.levels.iter().zip(&levels) {
        assert_eq!(
            entry.contour,
            scalar_isocontours(&mesh, &scalars, level, SliceOptions::default()).unwrap()
        );
    }
    assert_eq!(actual.diagnostics.unique_levels, 5);
    assert_eq!(actual.diagnostics.reused_level_results, 2);
    assert!(
        actual.diagnostics.active_triangle_visits
            < actual.diagnostics.repeated_scan_triangle_visits / 2,
        "{:#?}",
        actual.diagnostics
    );
}

#[test]
fn multilevel_preserves_open_and_non_manifold_junction_semantics() {
    let mesh = Mesh::new(
        vec![
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap();
    let scalars = mesh
        .vertices()
        .iter()
        .map(|position| f64::from(position[0]))
        .collect::<Vec<_>>();
    let result = scalar_multilevel_isocontours(
        &mesh,
        &scalars,
        &[0.0, 0.5],
        SliceOptions::default(),
        MultiContourLimits::default(),
    )
    .unwrap();
    assert_eq!(result.levels[0].contour.junctions.len(), 1);
    assert_eq!(
        result.levels[0].contour,
        scalar_isocontours(&mesh, &scalars, 0.0, SliceOptions::default()).unwrap()
    );
    assert!(
        result.levels[1]
            .contour
            .polylines
            .iter()
            .all(|polyline| !polyline.closed)
    );
}

#[test]
fn isobands_clip_once_per_active_band_and_preserve_attributes_and_provenance() {
    let source = Mesh::new_with_attributes(
        vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
        MeshAttributes {
            normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
            tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; 4]),
            tex_coords_0: Some(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
            colors_0: Some(vec![[1.0, 0.5, 0.25, 1.0]; 4]),
        },
        Some(vec![7, 11]),
    )
    .unwrap();
    let scalars = source
        .vertices()
        .iter()
        .map(|position| f64::from(position[0]))
        .collect::<Vec<_>>();
    let result = scalar_isobands(
        &source,
        &scalars,
        &[0.5, -0.5, 0.0],
        SliceOptions::default(),
        MultiContourLimits::default(),
    )
    .unwrap();

    assert_eq!(result.boundaries, [-0.5, 0.0, 0.5]);
    assert_eq!(result.bands.len(), 2);
    for band in &result.bands {
        let mesh = band.mesh.as_ref().unwrap();
        assert_eq!(band.vertex_provenance.len(), mesh.vertex_count());
        assert_eq!(band.triangle_provenance.len(), mesh.triangle_count());
        assert_eq!(
            mesh.triangle_materials().unwrap().len(),
            mesh.triangle_count()
        );
        assert_eq!(
            mesh.attributes().normals.as_ref().unwrap().len(),
            mesh.vertex_count()
        );
        assert!(mesh.vertices().iter().all(|position| {
            let x = f64::from(position[0]);
            x >= band.lower - 1.0e-6 && x <= band.upper + 1.0e-6
        }));
        assert!(
            band.vertex_provenance
                .iter()
                .any(|source| matches!(source, IsobandVertexSource::Edge { .. }))
        );
    }
    assert!(
        result.diagnostics.active_triangle_band_visits
            <= result.diagnostics.repeated_scan_triangle_visits
    );
}

#[test]
fn isoband_keeps_one_shared_boundary_edge_for_a_non_manifold_fan() {
    let mesh = Mesh::new(
        vec![
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap();
    let scalars = mesh
        .vertices()
        .iter()
        .map(|position| f64::from(position[0]))
        .collect::<Vec<_>>();
    let result = scalar_isobands(
        &mesh,
        &scalars,
        &[-0.5, 0.5],
        SliceOptions::default(),
        MultiContourLimits::default(),
    )
    .unwrap();
    let band = &result.bands[0];
    let output = band.mesh.as_ref().unwrap();
    assert!(output.topology_report().non_manifold_edges > 0);
    assert_eq!(
        band.vertex_provenance
            .iter()
            .filter(|source| matches!(
                source,
                IsobandVertexSource::Edge {
                    vertices: [0, 1],
                    ..
                }
            ))
            .count(),
        2
    );
    assert_eq!(
        band.triangle_provenance
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>(),
        [0, 1, 2].into_iter().collect()
    );
}

#[test]
fn extreme_finite_scalars_and_typed_limits_are_handled_without_overflow() {
    let mesh = Mesh::new(
        vec![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let scalars = [-f64::MAX, f64::MAX, 0.0];
    let result = scalar_isobands(
        &mesh,
        &scalars,
        &[-f64::MAX * 0.5, 0.0, f64::MAX * 0.5],
        SliceOptions::default(),
        MultiContourLimits::default(),
    )
    .unwrap();
    assert!(
        result
            .bands
            .iter()
            .all(|band| band.mesh.as_ref().is_none_or(|mesh| {
                mesh.vertices()
                    .iter()
                    .flatten()
                    .all(|component| component.is_finite())
            }))
    );

    let error = scalar_multilevel_isocontours(
        &mesh,
        &scalars,
        &[0.0, 0.25],
        SliceOptions::default(),
        MultiContourLimits {
            max_levels: 1,
            ..MultiContourLimits::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        SliceError::ResourceLimit {
            resource: MultiContourResource::Levels,
            requested: 2,
            limit: 1
        }
    ));
}

#[test]
fn all_vertex_k_rings_are_deterministic_on_open_non_manifold_soup() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap();
    let index = VertexNeighborhoodIndex::new(&mesh, NeighborhoodLimits::default()).unwrap();
    assert_eq!(index.adjacent_vertices(0).unwrap(), [1, 2, 3, 4]);
    assert_eq!(index.adjacent_vertices(1).unwrap(), [0, 2, 3, 4]);
    let first = index
        .all_k_ring_neighborhoods(
            1,
            KRingSelection::Within,
            NeighborhoodOptions::default(),
            NeighborhoodLimits::default(),
        )
        .unwrap();
    let second = all_vertex_k_ring_neighborhoods(
        &mesh,
        1,
        KRingSelection::Within,
        NeighborhoodOptions::default(),
        NeighborhoodLimits::default(),
    )
    .unwrap();
    assert_eq!(first, second);
    assert_eq!(first.neighbor_vertices(0).unwrap(), [1, 2, 3, 4]);
    assert_eq!(first.hop_distances(0).unwrap(), [1, 1, 1, 1]);
}

#[test]
fn euclidean_neighborhoods_match_bruteforce_and_prune_candidates() {
    let mesh = primitives::uv_sphere(1.0, 32, 16).unwrap();
    let actual = all_vertex_euclidean_neighborhoods(
        &mesh,
        0.2,
        NeighborhoodOptions::default(),
        NeighborhoodLimits::default(),
    )
    .unwrap();
    for center in 0..mesh.vertex_count() {
        let position = mesh.vertices()[center].map(f64::from);
        let expected = mesh
            .vertices()
            .iter()
            .enumerate()
            .filter_map(|(candidate, value)| {
                if center == candidate {
                    return None;
                }
                let value = value.map(f64::from);
                let distance = ((position[0] - value[0]).powi(2)
                    + (position[1] - value[1]).powi(2)
                    + (position[2] - value[2]).powi(2))
                .sqrt();
                (distance <= 0.2).then_some(candidate as u32)
            })
            .collect::<Vec<_>>();
        assert_eq!(actual.neighbor_vertices(center as u32).unwrap(), expected);
    }
    assert!(actual.diagnostics.candidate_tests < actual.diagnostics.brute_force_candidate_tests);

    let error = all_vertex_euclidean_neighborhoods(
        &mesh,
        100.0,
        NeighborhoodOptions::default(),
        NeighborhoodLimits {
            max_output_entries: 1,
            ..NeighborhoodLimits::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        NeighborhoodError::ResourceLimit {
            resource: NeighborhoodResource::OutputEntries,
            ..
        }
    ));
}

#[test]
#[ignore = "manual optimized-vs-repeated contour timing A/B"]
fn multilevel_ab_timing() {
    let mesh = primitives::deformed_sphere(1.0, 384, 192).unwrap();
    let scalars = mesh
        .vertices()
        .iter()
        .map(|position| f64::from(position[1]))
        .collect::<Vec<_>>();
    let levels = (0..64)
        .map(|index| -0.96 + f64::from(index) * 1.92 / 63.0)
        .collect::<Vec<_>>();
    let mut optimized_times = Vec::new();
    let mut repeated_times = Vec::new();
    let mut diagnostics = None;
    for sample in 0..11 {
        let run_optimized = || {
            let started = Instant::now();
            let result = black_box(
                scalar_multilevel_isocontours(
                    &mesh,
                    &scalars,
                    &levels,
                    SliceOptions::default(),
                    MultiContourLimits::default(),
                )
                .unwrap(),
            );
            (started.elapsed(), result)
        };
        let run_repeated = || {
            let started = Instant::now();
            let result = black_box(
                levels
                    .iter()
                    .map(|&level| {
                        scalar_isocontours(&mesh, &scalars, level, SliceOptions::default()).unwrap()
                    })
                    .collect::<Vec<_>>(),
            );
            (started.elapsed(), result)
        };
        let (optimized_time, optimized, repeated_time, repeated) = if sample % 2 == 0 {
            let (optimized_time, optimized) = run_optimized();
            let (repeated_time, repeated) = run_repeated();
            (optimized_time, optimized, repeated_time, repeated)
        } else {
            let (repeated_time, repeated) = run_repeated();
            let (optimized_time, optimized) = run_optimized();
            (optimized_time, optimized, repeated_time, repeated)
        };
        assert_eq!(optimized.levels.len(), repeated.len());
        for (optimized_level, repeated_level) in optimized.levels.iter().zip(&repeated) {
            assert_eq!(&optimized_level.contour, repeated_level);
        }
        diagnostics = Some(optimized.diagnostics);
        optimized_times.push(optimized_time);
        repeated_times.push(repeated_time);
    }
    let optimized = contour_distribution(&optimized_times);
    let repeated = contour_distribution(&repeated_times);
    let diagnostics = diagnostics.unwrap();
    eprintln!(
        "multilevel optimized median/p95/p99/MAD={:.3}/{:.3}/{:.3}/{:.3}ms; repeated={:.3}/{:.3}/{:.3}/{:.3}ms; speedup={:.3}x active_visits={} repeated_visits={}",
        milliseconds(optimized.median),
        milliseconds(optimized.p95),
        milliseconds(optimized.p99),
        milliseconds(optimized.mad),
        milliseconds(repeated.median),
        milliseconds(repeated.p95),
        milliseconds(repeated.p99),
        milliseconds(repeated.mad),
        repeated.median.as_secs_f64() / optimized.median.as_secs_f64(),
        diagnostics.active_triangle_visits,
        diagnostics.repeated_scan_triangle_visits
    );
    assert!(optimized.median < repeated.median);
}

struct ContourDistribution {
    median: Duration,
    p95: Duration,
    p99: Duration,
    mad: Duration,
}

fn contour_distribution(samples: &[Duration]) -> ContourDistribution {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let median = sorted[sorted.len() / 2];
    let percentile = |percent: usize| {
        let rank = sorted.len().saturating_mul(percent).div_ceil(100);
        sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
    };
    let mut deviations = sorted
        .iter()
        .map(|&sample| sample.abs_diff(median))
        .collect::<Vec<_>>();
    deviations.sort_unstable();
    ContourDistribution {
        median,
        p95: percentile(95),
        p99: percentile(99),
        mad: deviations[deviations.len() / 2],
    }
}

fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

#[derive(Debug)]
struct NeighborhoodReference {
    k_ring_vertices: Vec<Vec<u32>>,
    k_ring_hops: Vec<Vec<u32>>,
    euclidean_vertices: Vec<Vec<u32>>,
    euclidean_distances: Vec<Vec<f64>>,
}

fn straightforward_neighborhoods(mesh: &Mesh, rings: u32, radius: f64) -> NeighborhoodReference {
    let mut adjacency = vec![BTreeSet::new(); mesh.vertex_count()];
    for &triangle in mesh.triangles() {
        for [left, right] in [
            [triangle[0], triangle[1]],
            [triangle[1], triangle[2]],
            [triangle[2], triangle[0]],
        ] {
            if left != right {
                adjacency[left as usize].insert(right);
                adjacency[right as usize].insert(left);
            }
        }
    }

    let mut k_ring_vertices = Vec::with_capacity(mesh.vertex_count());
    let mut k_ring_hops = Vec::with_capacity(mesh.vertex_count());
    for center in 0..mesh.vertex_count() {
        let mut hops = vec![u32::MAX; mesh.vertex_count()];
        let mut queue = VecDeque::new();
        hops[center] = 0;
        queue.push_back(center as u32);
        while let Some(current) = queue.pop_front() {
            let next_hop = hops[current as usize] + 1;
            if next_hop > rings {
                continue;
            }
            for &neighbor in &adjacency[current as usize] {
                if hops[neighbor as usize] == u32::MAX {
                    hops[neighbor as usize] = next_hop;
                    queue.push_back(neighbor);
                }
            }
        }
        let mut vertices = Vec::new();
        let mut distances = Vec::new();
        for (vertex, &hop) in hops.iter().enumerate() {
            if vertex != center && hop <= rings {
                vertices.push(vertex as u32);
                distances.push(hop);
            }
        }
        k_ring_vertices.push(vertices);
        k_ring_hops.push(distances);
    }

    let squared_radius = radius * radius;
    let positions = mesh
        .vertices()
        .iter()
        .map(|position| position.map(f64::from))
        .collect::<Vec<_>>();
    let mut euclidean_vertices = Vec::with_capacity(mesh.vertex_count());
    let mut euclidean_distances = Vec::with_capacity(mesh.vertex_count());
    for center in 0..mesh.vertex_count() {
        let mut vertices = Vec::new();
        let mut distances = Vec::new();
        for candidate in 0..mesh.vertex_count() {
            if candidate == center {
                continue;
            }
            let delta = [
                positions[candidate][0] - positions[center][0],
                positions[candidate][1] - positions[center][1],
                positions[candidate][2] - positions[center][2],
            ];
            let squared_distance = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
            if squared_distance <= squared_radius {
                vertices.push(candidate as u32);
                distances.push(squared_distance.sqrt());
            }
        }
        euclidean_vertices.push(vertices);
        euclidean_distances.push(distances);
    }

    NeighborhoodReference {
        k_ring_vertices,
        k_ring_hops,
        euclidean_vertices,
        euclidean_distances,
    }
}

fn assert_neighborhoods_equal(
    actual_k_ring: &crater::KRingNeighborhoods,
    actual_euclidean: &crater::EuclideanNeighborhoods,
    expected: &NeighborhoodReference,
) {
    assert_eq!(actual_k_ring.vertex_count(), expected.k_ring_vertices.len());
    assert_eq!(
        actual_euclidean.vertex_count(),
        expected.euclidean_vertices.len()
    );
    let mut k_ring_entries = 0;
    let mut euclidean_entries = 0;
    for center in 0..expected.k_ring_vertices.len() {
        assert_eq!(
            actual_k_ring.neighbor_vertices(center as u32).unwrap(),
            expected.k_ring_vertices[center]
        );
        assert_eq!(
            actual_k_ring.hop_distances(center as u32).unwrap(),
            expected.k_ring_hops[center]
        );
        assert_eq!(
            actual_euclidean.neighbor_vertices(center as u32).unwrap(),
            expected.euclidean_vertices[center]
        );
        assert_eq!(
            actual_euclidean.distances(center as u32).unwrap(),
            expected.euclidean_distances[center]
        );
        k_ring_entries += expected.k_ring_vertices[center].len();
        euclidean_entries += expected.euclidean_vertices[center].len();
    }
    assert_eq!(actual_k_ring.entry_count(), k_ring_entries);
    assert_eq!(actual_euclidean.entry_count(), euclidean_entries);
}

#[derive(Clone, Copy)]
struct TimingDistribution {
    one_shot_ms: f64,
    median_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    mad_ms: f64,
}

fn timing_distribution(samples: &[u128]) -> TimingDistribution {
    assert_eq!(samples.len(), 11);
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let median = sorted[sorted.len() / 2];
    let mut deviations = sorted
        .iter()
        .map(|&sample| sample.abs_diff(median))
        .collect::<Vec<_>>();
    deviations.sort_unstable();
    let percentile = |percent: usize| {
        let rank = (sorted.len() * percent).div_ceil(100);
        sorted[rank.saturating_sub(1)]
    };
    let milliseconds = |nanoseconds: u128| nanoseconds as f64 / 1.0e6;
    TimingDistribution {
        one_shot_ms: milliseconds(samples[0]),
        median_ms: milliseconds(median),
        p95_ms: milliseconds(percentile(95)),
        p99_ms: milliseconds(percentile(99)),
        mad_ms: milliseconds(deviations[deviations.len() / 2]),
    }
}

#[test]
#[ignore = "manual all-neighborhood prepared-index versus straightforward CPU distribution"]
fn neighborhood_index_vs_straightforward_cpu_distribution() {
    let mesh = primitives::deformed_sphere(1.0, 96, 48).unwrap();
    let rings = 2;
    let radius = 0.09;
    let options = NeighborhoodOptions::default();
    let limits = NeighborhoodLimits::default();
    let mut optimized_times = Vec::with_capacity(11);
    let mut reference_times = Vec::with_capacity(11);

    for sample in 0..11 {
        let run_optimized = || {
            let started = Instant::now();
            let index = VertexNeighborhoodIndex::new(&mesh, limits).unwrap();
            let k_ring = index
                .all_k_ring_neighborhoods(rings, KRingSelection::Within, options, limits)
                .unwrap();
            let euclidean = index
                .all_euclidean_neighborhoods(radius, options, limits)
                .unwrap();
            let elapsed = started.elapsed();
            (elapsed, black_box((k_ring, euclidean)))
        };
        let run_reference = || {
            let started = Instant::now();
            let result = straightforward_neighborhoods(&mesh, rings, radius);
            let elapsed = started.elapsed();
            (elapsed, black_box(result))
        };
        let (optimized_time, optimized, reference_time, reference) = if sample % 2 == 0 {
            let (optimized_time, optimized) = run_optimized();
            let (reference_time, reference) = run_reference();
            (optimized_time, optimized, reference_time, reference)
        } else {
            let (reference_time, reference) = run_reference();
            let (optimized_time, optimized) = run_optimized();
            (optimized_time, optimized, reference_time, reference)
        };

        // The timing row is accepted only after every packed neighborhood,
        // hop, exact f64 distance, and total output count agrees.
        assert_neighborhoods_equal(&optimized.0, &optimized.1, &reference);
        optimized_times.push(optimized_time.as_nanos());
        reference_times.push(reference_time.as_nanos());
    }

    let optimized = timing_distribution(&optimized_times);
    let reference = timing_distribution(&reference_times);
    eprintln!(
        "neighborhood CPU A/B (11 samples): optimized one-shot={:.3}ms median={:.3}ms p95={:.3}ms p99={:.3}ms MAD={:.3}ms; straightforward one-shot={:.3}ms median={:.3}ms p95={:.3}ms p99={:.3}ms MAD={:.3}ms; median speedup={:.3}x",
        optimized.one_shot_ms,
        optimized.median_ms,
        optimized.p95_ms,
        optimized.p99_ms,
        optimized.mad_ms,
        reference.one_shot_ms,
        reference.median_ms,
        reference.p95_ms,
        reference.p99_ms,
        reference.mad_ms,
        reference.median_ms / optimized.median_ms,
    );
    assert!(optimized.median_ms < reference.median_ms);
}

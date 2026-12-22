//! Adversarial contracts for deterministic, non-mutating mesh segmentation.

pub use crater::{Mesh, MeshAttributes, MeshFingerprint};

#[path = "../src/segmentation.rs"]
#[allow(dead_code)]
mod segmentation;

use std::hint::black_box;
use std::time::{Duration, Instant};

use segmentation::{
    DisconnectedInputPolicy, FaceSegmentationSignals, SegmentationBuildStrategy,
    SegmentationCriteria, SegmentationError, SegmentationInputPolicy, SegmentationLimits,
    SegmentationOptions, SegmentationSeed, UnseededFacePolicy, segment_mesh,
    segment_mesh_from_seeds,
};

fn mesh(vertices: &[[f32; 3]], triangles: &[[u32; 3]]) -> Mesh {
    Mesh::new(vertices.to_vec(), triangles.to_vec()).unwrap()
}

fn quad() -> Mesh {
    mesh(
        &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        &[[0, 1, 2], [0, 2, 3]],
    )
}

fn connected_options() -> SegmentationOptions {
    SegmentationOptions {
        criteria: SegmentationCriteria::connected_components(),
        ..SegmentationOptions::default()
    }
}

#[test]
fn coplanar_quad_is_one_stably_provenanced_region() {
    let source = quad();
    let result = segment_mesh(
        &source,
        FaceSegmentationSignals::default(),
        connected_options(),
    )
    .unwrap();
    assert_eq!(result.regions.len(), 1);
    assert_eq!(result.regions[0].region, 0);
    assert_eq!(result.regions[0].source_triangles, [0, 1]);
    assert_eq!(result.faces[0].source_vertices, [0, 1, 2]);
    assert_eq!(result.faces[1].source_vertices, [0, 2, 3]);
    assert_eq!(result.diagnostics.boundary_edges, 4);
    assert_eq!(result.diagnostics.topology_face_components, 1);
    assert_eq!(result.source_fingerprint, source.fingerprint());
}

#[test]
fn disconnected_soup_stays_separate_or_is_rejected() {
    let source = mesh(
        &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
        ],
        &[[0, 1, 2], [3, 4, 5]],
    );
    let result = segment_mesh(
        &source,
        FaceSegmentationSignals::default(),
        connected_options(),
    )
    .unwrap();
    assert_eq!(result.regions.len(), 2);
    assert_eq!(result.faces[0].region, Some(0));
    assert_eq!(result.faces[1].region, Some(1));

    let error = segment_mesh(
        &source,
        FaceSegmentationSignals::default(),
        SegmentationOptions {
            disconnected_policy: DisconnectedInputPolicy::Reject,
            ..connected_options()
        },
    )
    .unwrap_err();
    assert_eq!(error, SegmentationError::DisconnectedRejected { count: 2 });
}

#[test]
fn closed_oriented_tetrahedron_is_supported_without_special_casing() {
    let source = mesh(
        &[
            [1.0, 1.0, 1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [1.0, -1.0, -1.0],
        ],
        &[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    );
    let result = segment_mesh(
        &source,
        FaceSegmentationSignals::default(),
        connected_options(),
    )
    .unwrap();
    assert_eq!(result.regions.len(), 1);
    assert_eq!(result.regions[0].source_triangles, [0, 1, 2, 3]);
    assert_eq!(result.diagnostics.boundary_edges, 0);
    assert_eq!(result.diagnostics.non_manifold_edges, 0);
    assert_eq!(result.diagnostics.orientation_conflict_edges, 0);
    assert!(result.boundaries.is_empty());
}

#[test]
fn geometric_crease_is_a_reported_barrier() {
    let source = mesh(
        &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        &[[0, 1, 2], [1, 0, 3]],
    );
    let result = segment_mesh(
        &source,
        FaceSegmentationSignals::default(),
        SegmentationOptions {
            criteria: SegmentationCriteria {
                max_dihedral_angle_radians: Some(0.25),
                preserve_material_boundaries: false,
                preserve_feature_boundaries: false,
                ..SegmentationCriteria::connected_components()
            },
            ..SegmentationOptions::default()
        },
    )
    .unwrap();
    assert_eq!(result.regions.len(), 2);
    assert_eq!(result.diagnostics.geometric_feature_edges, 1);
    let shared = result
        .edges
        .iter()
        .find(|edge| edge.source_vertices == [0, 1])
        .unwrap();
    assert!(shared.barrier.geometric_feature);
    assert!(shared.topology_traversable);
    assert!(!shared.traversable);
}

#[test]
fn material_feature_and_curvature_signals_are_orthogonal_barriers() {
    let base = quad();
    let attributed = Mesh::new_with_attributes(
        base.vertices().to_vec(),
        base.triangles().to_vec(),
        MeshAttributes::default(),
        Some(vec![4, 9]),
    )
    .unwrap();
    let curvature = [0.0, 2.0];
    let features = [7, 8];
    let result = segment_mesh(
        &attributed,
        FaceSegmentationSignals {
            curvature: Some(&curvature),
            feature_labels: Some(&features),
        },
        SegmentationOptions {
            criteria: SegmentationCriteria {
                max_dihedral_angle_radians: None,
                max_shading_normal_angle_radians: None,
                max_curvature_difference: Some(0.5),
                preserve_material_boundaries: true,
                preserve_feature_boundaries: true,
            },
            ..SegmentationOptions::default()
        },
    )
    .unwrap();
    let shared = result
        .edges
        .iter()
        .find(|edge| edge.source_vertices == [0, 2])
        .unwrap();
    assert!(shared.barrier.material_boundary);
    assert!(shared.barrier.curvature_boundary);
    assert!(shared.barrier.feature_label_boundary);
    assert_eq!(result.diagnostics.material_boundaries, 1);
    assert_eq!(result.diagnostics.curvature_boundaries, 1);
    assert_eq!(result.diagnostics.feature_label_boundaries, 1);
    assert_eq!(result.regions.len(), 2);
}

#[test]
fn averaged_vertex_normal_signal_can_split_geometrically_flat_faces() {
    let source = quad();
    let normals = vec![
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ];
    let source = Mesh::new_with_attributes(
        source.vertices().to_vec(),
        source.triangles().to_vec(),
        MeshAttributes {
            normals: Some(normals),
            ..MeshAttributes::default()
        },
        None,
    )
    .unwrap();
    let result = segment_mesh(
        &source,
        FaceSegmentationSignals::default(),
        SegmentationOptions {
            criteria: SegmentationCriteria {
                max_dihedral_angle_radians: None,
                max_shading_normal_angle_radians: Some(0.5),
                max_curvature_difference: None,
                preserve_material_boundaries: false,
                preserve_feature_boundaries: false,
            },
            ..SegmentationOptions::default()
        },
    )
    .unwrap();
    assert_eq!(result.regions.len(), 2);
    assert_eq!(result.diagnostics.shading_normal_boundaries, 1);
}

#[test]
fn missing_and_nonfinite_signals_fail_before_segmentation() {
    let source = quad();
    let options = SegmentationOptions {
        criteria: SegmentationCriteria {
            max_curvature_difference: Some(1.0),
            ..SegmentationCriteria::connected_components()
        },
        ..SegmentationOptions::default()
    };
    assert_eq!(
        segment_mesh(&source, FaceSegmentationSignals::default(), options).unwrap_err(),
        SegmentationError::MissingFaceCurvature
    );
    let curvature = [0.0, f64::NAN];
    assert_eq!(
        segment_mesh(
            &source,
            FaceSegmentationSignals {
                curvature: Some(&curvature),
                feature_labels: None,
            },
            options,
        )
        .unwrap_err(),
        SegmentationError::NonFiniteSignal {
            signal: "curvature",
            triangle: 1,
        }
    );
}

fn five_face_fan() -> Mesh {
    let mut vertices = vec![[0.0, 0.0, 0.0]];
    for index in 0..=5 {
        let angle = (index as f32) * std::f32::consts::TAU / 5.0;
        vertices.push([angle.cos(), angle.sin(), 0.0]);
    }
    let triangles = (0..5)
        .map(|index| [0, index + 1, index + 2])
        .collect::<Vec<_>>();
    Mesh::new(vertices, triangles).unwrap()
}

#[test]
fn seeded_growth_is_order_independent_and_uses_documented_tie_break() {
    let source = five_face_fan();
    let forward = [
        SegmentationSeed {
            source_triangle: 0,
            label: 9,
        },
        SegmentationSeed {
            source_triangle: 4,
            label: 3,
        },
    ];
    let reverse = [forward[1], forward[0]];
    let a = segment_mesh_from_seeds(
        &source,
        FaceSegmentationSignals::default(),
        &forward,
        connected_options(),
    )
    .unwrap();
    let b = segment_mesh_from_seeds(
        &source,
        FaceSegmentationSignals::default(),
        &reverse,
        connected_options(),
    )
    .unwrap();
    assert_eq!(a.faces, b.faces);
    assert_eq!(a.regions, b.regions);
    assert_eq!(a.faces[2].seed_label, Some(3));
    assert!(a.boundaries.iter().any(|edge| edge.partition_boundary));
}

#[test]
fn seeded_unreachable_faces_are_explicitly_unassigned_or_automatic() {
    let source = mesh(
        &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
        ],
        &[[0, 1, 2], [3, 4, 5]],
    );
    let seeds = [SegmentationSeed {
        source_triangle: 0,
        label: 44,
    }];
    let left = segment_mesh_from_seeds(
        &source,
        FaceSegmentationSignals::default(),
        &seeds,
        connected_options(),
    )
    .unwrap();
    assert_eq!(left.faces[1].region, None);
    assert_eq!(left.diagnostics.unassigned_triangles, 1);
    let automatic = segment_mesh_from_seeds(
        &source,
        FaceSegmentationSignals::default(),
        &seeds,
        SegmentationOptions {
            unseeded_face_policy: UnseededFacePolicy::AutomaticRegions,
            ..connected_options()
        },
    )
    .unwrap();
    assert_eq!(automatic.faces[1].region, Some(1));
    assert_eq!(automatic.regions[1].seed_label, None);
}

#[test]
fn conflicting_seeds_are_rejected_independent_of_input_order() {
    let source = quad();
    let error = segment_mesh_from_seeds(
        &source,
        FaceSegmentationSignals::default(),
        &[
            SegmentationSeed {
                source_triangle: 1,
                label: 8,
            },
            SegmentationSeed {
                source_triangle: 1,
                label: 2,
            },
        ],
        connected_options(),
    )
    .unwrap_err();
    assert_eq!(
        error,
        SegmentationError::ConflictingSeeds {
            triangle: 1,
            first: 2,
            second: 8,
        }
    );
}

#[test]
fn orientation_conflict_is_never_silently_crossed() {
    let source = mesh(
        &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        &[[0, 1, 2], [0, 1, 3]],
    );
    let preserved = segment_mesh(
        &source,
        FaceSegmentationSignals::default(),
        connected_options(),
    )
    .unwrap();
    assert_eq!(preserved.regions.len(), 2);
    assert_eq!(preserved.diagnostics.orientation_conflict_edges, 1);
    let error = segment_mesh(
        &source,
        FaceSegmentationSignals::default(),
        SegmentationOptions {
            orientation_conflict_policy: SegmentationInputPolicy::Reject,
            ..connected_options()
        },
    )
    .unwrap_err();
    assert_eq!(
        error,
        SegmentationError::OrientationConflictRejected { count: 1 }
    );
}

#[test]
fn non_manifold_edge_is_a_multi_incidence_barrier_with_provenance() {
    let source = mesh(
        &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        &[[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    );
    let result = segment_mesh(
        &source,
        FaceSegmentationSignals::default(),
        connected_options(),
    )
    .unwrap();
    let edge_index = result
        .edges
        .iter()
        .position(|edge| edge.source_vertices == [0, 1])
        .unwrap();
    assert!(result.edges[edge_index].barrier.non_manifold);
    assert_eq!(result.edge_incidents(edge_index).unwrap().len(), 3);
    assert_eq!(result.regions.len(), 3);
    assert_eq!(result.diagnostics.non_manifold_edges, 1);
}

#[test]
fn duplicate_and_degenerate_facets_remain_isolated_or_rejectable() {
    let duplicate = mesh(
        &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        &[[0, 1, 2], [2, 1, 0]],
    );
    let result = segment_mesh(
        &duplicate,
        FaceSegmentationSignals::default(),
        connected_options(),
    )
    .unwrap();
    assert_eq!(result.diagnostics.duplicate_triangles, 2);
    assert_eq!(result.regions.len(), 2);
    assert_eq!(
        segment_mesh(
            &duplicate,
            FaceSegmentationSignals::default(),
            SegmentationOptions {
                duplicate_policy: SegmentationInputPolicy::Reject,
                ..connected_options()
            },
        )
        .unwrap_err(),
        SegmentationError::DuplicateRejected { count: 2 }
    );

    let degenerate = mesh(
        &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        &[[0, 0, 1], [0, 1, 2]],
    );
    let result = segment_mesh(
        &degenerate,
        FaceSegmentationSignals::default(),
        connected_options(),
    )
    .unwrap();
    assert_eq!(result.diagnostics.degenerate_triangles, 1);
    assert_eq!(result.regions.len(), 2);
}

#[test]
fn boundary_policy_and_junction_output_are_explicit() {
    let source = quad();
    let result = segment_mesh(
        &source,
        FaceSegmentationSignals::default(),
        connected_options(),
    )
    .unwrap();
    assert_eq!(result.boundaries.len(), 4);
    assert!(result.junctions.is_empty());
    assert_eq!(
        segment_mesh(
            &source,
            FaceSegmentationSignals::default(),
            SegmentationOptions {
                boundary_policy: SegmentationInputPolicy::Reject,
                ..connected_options()
            },
        )
        .unwrap_err(),
        SegmentationError::BoundaryRejected { count: 4 }
    );
}

#[test]
fn boundary_graph_junctions_retain_all_incident_regions() {
    let source = mesh(
        &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, -1.0, 0.0],
        ],
        &[[0, 1, 2], [0, 3, 4], [0, 5, 6]],
    );
    let result = segment_mesh(
        &source,
        FaceSegmentationSignals::default(),
        connected_options(),
    )
    .unwrap();
    let center = result
        .junctions
        .iter()
        .find(|junction| junction.source_vertex == 0)
        .unwrap();
    assert_eq!(center.boundary_edges.len(), 6);
    assert_eq!(center.adjacent_regions, [0, 1, 2]);
}

#[test]
fn uniform_scale_translation_and_reflection_preserve_topological_labels() {
    let source = five_face_fan();
    let transformed_vertices = source
        .vertices()
        .iter()
        .map(|&[x, y, z]| [-7.0 * x + 13.0, 7.0 * y - 5.0, 7.0 * z + 2.0])
        .collect::<Vec<_>>();
    let transformed = Mesh::new(transformed_vertices, source.triangles().to_vec()).unwrap();
    let a = segment_mesh(
        &source,
        FaceSegmentationSignals::default(),
        connected_options(),
    )
    .unwrap();
    let b = segment_mesh(
        &transformed,
        FaceSegmentationSignals::default(),
        connected_options(),
    )
    .unwrap();
    assert_eq!(
        a.faces.iter().map(|face| face.region).collect::<Vec<_>>(),
        b.faces.iter().map(|face| face.region).collect::<Vec<_>>()
    );
    assert_eq!(a.diagnostics, b.diagnostics);
}

#[test]
fn very_small_and_large_uniform_scales_preserve_valid_face_classification() {
    let source = quad();
    for scale in [1.0e-30_f32, 1.0e30_f32] {
        let scaled = Mesh::new(
            source
                .vertices()
                .iter()
                .map(|&[x, y, z]| [x * scale, y * scale, z * scale])
                .collect(),
            source.triangles().to_vec(),
        )
        .unwrap();
        let result = segment_mesh(
            &scaled,
            FaceSegmentationSignals::default(),
            connected_options(),
        )
        .unwrap();
        assert_eq!(result.regions.len(), 1, "scale={scale:e}");
        assert_eq!(
            result.diagnostics.degenerate_triangles, 0,
            "scale={scale:e}"
        );
    }
}

#[test]
fn deterministic_parallel_normal_preparation_matches_sequential_output() {
    let source = grid(50, 50, 0.3);
    let sequential = segment_mesh(
        &source,
        FaceSegmentationSignals::default(),
        SegmentationOptions {
            execution: segmentation::SegmentationExecution::Sequential,
            ..SegmentationOptions::default()
        },
    )
    .unwrap();
    let mut parallel = segment_mesh(
        &source,
        FaceSegmentationSignals::default(),
        SegmentationOptions {
            execution: segmentation::SegmentationExecution::Parallel,
            ..SegmentationOptions::default()
        },
    )
    .unwrap();
    parallel.options.execution = sequential.options.execution;
    assert_eq!(parallel, sequential);
}

#[test]
fn segmentation_does_not_modify_geometry_or_any_attribute_channel() {
    let base = quad();
    let source = Mesh::new_with_attributes(
        base.vertices().to_vec(),
        base.triangles().to_vec(),
        MeshAttributes {
            normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
            tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; 4]),
            tex_coords_0: Some(vec![[0.0, 0.0]; 4]),
            colors_0: Some(vec![[1.0, 0.5, 0.25, 1.0]; 4]),
        },
        Some(vec![5, 5]),
    )
    .unwrap();
    let snapshot = source.clone();
    let fingerprint = source.fingerprint();
    let result = segment_mesh(
        &source,
        FaceSegmentationSignals::default(),
        connected_options(),
    )
    .unwrap();
    assert_eq!(source, snapshot);
    assert_eq!(source.fingerprint(), fingerprint);
    assert_eq!(result.source_fingerprint, fingerprint);
}

#[test]
fn resource_limits_reject_before_large_working_allocations() {
    let source = quad();
    let error = segment_mesh(
        &source,
        FaceSegmentationSignals::default(),
        SegmentationOptions {
            limits: SegmentationLimits {
                max_working_bytes: 1,
                ..SegmentationLimits::default()
            },
            ..connected_options()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        SegmentationError::ResourceLimitExceeded {
            resource: "conservative working bytes",
            ..
        }
    ));
    let error = segment_mesh_from_seeds(
        &source,
        FaceSegmentationSignals::default(),
        &[SegmentationSeed {
            source_triangle: 0,
            label: 0,
        }],
        SegmentationOptions {
            limits: SegmentationLimits {
                max_seeds: 0,
                ..SegmentationLimits::default()
            },
            ..connected_options()
        },
    )
    .unwrap_err();
    assert_eq!(
        error,
        SegmentationError::ResourceLimitExceeded {
            resource: "segmentation seeds",
            count: 1,
            maximum: 0,
        }
    );
}

#[test]
fn sorted_and_reference_builds_are_equivalent() {
    let source = five_face_fan();
    let sorted = segment_mesh(
        &source,
        FaceSegmentationSignals::default(),
        connected_options(),
    )
    .unwrap();
    let mut reference = segment_mesh(
        &source,
        FaceSegmentationSignals::default(),
        SegmentationOptions {
            build_strategy: SegmentationBuildStrategy::ReferenceLinear,
            ..connected_options()
        },
    )
    .unwrap();
    reference.options.build_strategy = sorted.options.build_strategy;
    assert_eq!(sorted, reference);
}

fn next_random(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 32) as u32
}

#[test]
fn randomized_triangle_soups_match_the_linear_oracle_exactly() {
    let mut state = 0x517c_c1b7_2722_0a95_u64;
    for case in 0..1_000 {
        let vertex_count = 3 + next_random(&mut state) as usize % 13;
        let triangle_count = 1 + next_random(&mut state) as usize % 31;
        let vertices = (0..vertex_count)
            .map(|_| {
                std::array::from_fn(|_| {
                    let integer = (next_random(&mut state) % 2_001) as i32 - 1_000;
                    integer as f32 * 0.03125
                })
            })
            .collect::<Vec<_>>();
        let triangles = (0..triangle_count)
            .map(|_| std::array::from_fn(|_| next_random(&mut state) % vertex_count as u32))
            .collect::<Vec<_>>();
        let source = Mesh::new(vertices, triangles).unwrap();
        let sorted = segment_mesh(
            &source,
            FaceSegmentationSignals::default(),
            connected_options(),
        )
        .unwrap();
        let mut reference = segment_mesh(
            &source,
            FaceSegmentationSignals::default(),
            SegmentationOptions {
                build_strategy: SegmentationBuildStrategy::ReferenceLinear,
                ..connected_options()
            },
        )
        .unwrap();
        reference.options.build_strategy = SegmentationBuildStrategy::SortedEdgeEvents;
        assert_eq!(sorted, reference, "random soup case {case}");
    }
}

fn grid(width: u32, height: u32, phase: f32) -> Mesh {
    let mut vertices = Vec::new();
    for y in 0..=height {
        for x in 0..=width {
            let z = ((x as f32) * 0.13 + phase).sin() * ((y as f32) * 0.09).cos() * 0.02;
            vertices.push([x as f32, y as f32, z]);
        }
    }
    let stride = width + 1;
    let mut triangles = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let a = y * stride + x;
            let b = a + 1;
            let d = (y + 1) * stride + x;
            let c = d + 1;
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

fn distribution(mut values: Vec<Duration>) -> (f64, f64, f64, f64) {
    values.sort_unstable();
    let milliseconds = values
        .iter()
        .map(|value| value.as_secs_f64() * 1_000.0)
        .collect::<Vec<_>>();
    let median = milliseconds[milliseconds.len() / 2];
    let p95 = milliseconds
        [((milliseconds.len() as f64 * 0.95).ceil() as usize - 1).min(milliseconds.len() - 1)];
    let p99 = milliseconds
        [((milliseconds.len() as f64 * 0.99).ceil() as usize - 1).min(milliseconds.len() - 1)];
    let mut deviations = milliseconds
        .iter()
        .map(|value| (value - median).abs())
        .collect::<Vec<_>>();
    deviations.sort_by(f64::total_cmp);
    let mad = deviations[deviations.len() / 2];
    (median, p95, p99, mad)
}

#[test]
#[ignore = "manual exact-output internal A/B benchmark"]
fn benchmark_sorted_events_against_reference_linear() {
    let mut sorted_times = Vec::new();
    let mut reference_times = Vec::new();
    for sample in 0..11 {
        let source = grid(24, 24, sample as f32 * 0.07);
        let sorted_options = connected_options();
        let reference_options = SegmentationOptions {
            build_strategy: SegmentationBuildStrategy::ReferenceLinear,
            ..sorted_options
        };
        let start = Instant::now();
        let sorted = segment_mesh(
            black_box(&source),
            FaceSegmentationSignals::default(),
            sorted_options,
        )
        .unwrap();
        sorted_times.push(start.elapsed());
        let start = Instant::now();
        let reference = segment_mesh(
            black_box(&source),
            FaceSegmentationSignals::default(),
            reference_options,
        )
        .unwrap();
        reference_times.push(start.elapsed());
        assert_eq!(sorted.faces, reference.faces);
        assert_eq!(sorted.edges, reference.edges);
        assert_eq!(sorted.incidents, reference.incidents);
        assert_eq!(sorted.regions, reference.regions);
        assert_eq!(sorted.boundaries, reference.boundaries);
        assert_eq!(sorted.junctions, reference.junctions);
        assert_eq!(sorted.diagnostics, reference.diagnostics);
    }
    let sorted = distribution(sorted_times);
    let reference = distribution(reference_times);
    println!(
        "segmentation sorted events: median={:.3} ms p95={:.3} ms p99={:.3} ms MAD={:.3} ms",
        sorted.0, sorted.1, sorted.2, sorted.3
    );
    println!(
        "segmentation reference linear: median={:.3} ms p95={:.3} ms p99={:.3} ms MAD={:.3} ms ratio={:.2}x",
        reference.0,
        reference.1,
        reference.2,
        reference.3,
        reference.0 / sorted.0
    );
}

// ---------------------------------------------------------------------------
// Differential tests against the frozen implementation (`segment_mesh_reference`):
// the complete result under every execution policy, and the prepared partition.
// ---------------------------------------------------------------------------

/// The complete result and the prepared partition, under every execution
/// policy, against the frozen reference; errors must be equal too.
fn assert_matches_frozen_reference(
    source: &Mesh,
    signals: FaceSegmentationSignals<'_>,
    seeds: &[SegmentationSeed],
    options: SegmentationOptions,
    case: &str,
) {
    let seeded = !seeds.is_empty();
    let expected = segmentation::segment_mesh_reference(source, signals, seeds, options);
    let expected_partition = expected
        .as_ref()
        .map(|complete| segmentation::SegmentationPartition::from_segmentation(complete, seeded))
        .map_err(Clone::clone);
    for execution in [
        segmentation::SegmentationExecution::Auto,
        segmentation::SegmentationExecution::Sequential,
        segmentation::SegmentationExecution::Parallel,
    ] {
        let run = SegmentationOptions { execution, ..options };
        let actual = if seeded {
            segment_mesh_from_seeds(source, signals, seeds, run)
        } else {
            segment_mesh(source, signals, run)
        }
        .map(|mut complete| {
            complete.options.execution = options.execution;
            complete
        });
        assert_eq!(actual, expected, "complete result, {case}, {execution:?}");
        let partition = segmentation::PreparedMeshSegmentation::new(source, run.limits).and_then(
            |prepared| {
                if seeded {
                    prepared.partition_from_seeds(signals, seeds, run)
                } else {
                    prepared.partition(signals, run)
                }
            },
        );
        assert_eq!(partition, expected_partition, "partition, {case}, {execution:?}");
    }
}

/// `grid` with a deterministic permutation of the triangle order, so that
/// adjacent triangles are far apart in index and most pairs cross the
/// parallel blocks.
fn shuffled_grid(width: u32, height: u32, phase: f32, seed: u64) -> Mesh {
    let source = grid(width, height, phase);
    let mut triangles = source.triangles().to_vec();
    let mut state = seed;
    for index in (1..triangles.len()).rev() {
        let other = next_random(&mut state) as usize % (index + 1);
        triangles.swap(index, other);
    }
    Mesh::new(source.vertices().to_vec(), triangles).unwrap()
}

/// A soup with every barrier kind: a crease, a boundary, a non-manifold fan,
/// an orientation conflict, a duplicate pair, a degenerate triangle, an
/// unreferenced vertex, and materials.
fn barrier_soup() -> Mesh {
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.5, 1.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.3],
        [3.0, 0.5, 0.0],
        [9.0, 9.0, 9.0],
        [2.0, 2.0, 0.0],
        [4.0, 0.0, 0.0],
        [5.0, 0.0, 0.0],
        [6.0, 0.0, 0.0],
    ];
    let triangles = vec![
        [0, 1, 2],
        [0, 2, 3],
        [0, 2, 4],  // third face on edge 0-2: non-manifold
        [1, 5, 2],
        [5, 6, 2],
        [5, 6, 7],  // same direction on edge 5-6 as the face before: conflict
        [2, 6, 9],
        [2, 6, 9],  // duplicate
        [10, 11, 12], // collinear: degenerate
        [3, 2, 9],
    ];
    let materials = vec![0, 0, 1, 1, 1, 2, 2, 2, 3, 0];
    Mesh::new_with_attributes(
        vertices.clone(),
        triangles,
        MeshAttributes {
            normals: Some(
                (0..vertices.len())
                    .map(|index| if index % 3 == 0 { [0.0, 0.0, 1.0] } else { [0.0, 0.6, 0.8] })
                    .collect(),
            ),
            ..MeshAttributes::default()
        },
        Some(materials),
    )
    .unwrap()
}

#[test]
fn optimized_paths_equal_the_frozen_reference_on_fixed_meshes() {
    let fan = five_face_fan();
    let soup = barrier_soup();
    let plane = grid(70, 60, 0.3); // 8,400 triangles: above the parallel threshold
    let folded = grid(90, 50, 2.1);
    let shuffled = shuffled_grid(80, 70, 0.9, 0x2545_f491_4f6c_dd1d);
    let meshes: [(&str, &Mesh); 6] = [
        ("quad", &quad()),
        ("fan", &fan),
        ("barrier soup", &soup),
        ("grid", &plane),
        ("folded grid", &folded),
        ("shuffled grid", &shuffled),
    ];
    for (name, source) in meshes {
        let count = source.triangle_count();
        let curvature: Vec<f64> = (0..count).map(|face| ((face * 37) % 11) as f64 * 0.25).collect();
        let labels: Vec<u32> = (0..count).map(|face| (face / 97) as u32 % 3).collect();
        let signals = FaceSegmentationSignals {
            curvature: Some(&curvature),
            feature_labels: Some(&labels),
        };
        let has_normals = source.attributes().normals.is_some();
        let criteria = [
            SegmentationCriteria::default(),
            SegmentationCriteria::connected_components(),
            SegmentationCriteria {
                max_dihedral_angle_radians: Some(0.0),
                ..SegmentationCriteria::connected_components()
            },
            SegmentationCriteria {
                max_dihedral_angle_radians: Some(std::f64::consts::PI),
                ..SegmentationCriteria::connected_components()
            },
            SegmentationCriteria {
                max_dihedral_angle_radians: Some(0.004),
                max_curvature_difference: Some(1.0),
                preserve_material_boundaries: true,
                preserve_feature_boundaries: true,
                max_shading_normal_angle_radians: has_normals.then_some(0.2),
            },
        ];
        let seeds: Vec<SegmentationSeed> = (0..count.min(9))
            .map(|index| SegmentationSeed {
                source_triangle: ((index * 7_919) % count) as u32,
                label: (index % 4) as u32 * 10,
            })
            .collect();
        for (index, criteria) in criteria.into_iter().enumerate() {
            for unseeded_face_policy in [
                UnseededFacePolicy::LeaveUnassigned,
                UnseededFacePolicy::AutomaticRegions,
            ] {
                let options = SegmentationOptions {
                    criteria,
                    unseeded_face_policy,
                    ..SegmentationOptions::default()
                };
                let case = format!("{name}, criteria {index}, {unseeded_face_policy:?}");
                assert_matches_frozen_reference(source, signals, &[], options, &case);
                assert_matches_frozen_reference(source, signals, &seeds, options, &case);
            }
        }
    }
}

#[test]
fn optimized_paths_equal_the_frozen_reference_for_rejections_and_limits() {
    let soup = barrier_soup();
    let signals = FaceSegmentationSignals::default();
    let reject = SegmentationInputPolicy::Reject;
    let base = SegmentationOptions::default();
    let policies = [
        SegmentationOptions { boundary_policy: reject, ..base },
        SegmentationOptions { non_manifold_policy: reject, ..base },
        SegmentationOptions { orientation_conflict_policy: reject, ..base },
        SegmentationOptions { duplicate_policy: reject, ..base },
        SegmentationOptions { degenerate_policy: reject, ..base },
        SegmentationOptions { disconnected_policy: DisconnectedInputPolicy::Reject, ..base },
    ];
    for (index, options) in policies.into_iter().enumerate() {
        assert_matches_frozen_reference(&soup, signals, &[], options, &format!("policy {index}"));
    }
    // A closed input passes every rejecting policy and takes the same path.
    let tetrahedron = mesh(
        &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        &[[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
    );
    let strict = SegmentationOptions {
        boundary_policy: reject,
        non_manifold_policy: reject,
        orientation_conflict_policy: reject,
        duplicate_policy: reject,
        degenerate_policy: reject,
        disconnected_policy: DisconnectedInputPolicy::Reject,
        ..base
    };
    assert_matches_frozen_reference(&tetrahedron, signals, &[], strict, "strict tetrahedron");
    // The region limit is reported with the same count by both labellings.
    for max_regions in [0, 1, 2, 3] {
        let options = SegmentationOptions {
            limits: SegmentationLimits { max_regions, ..SegmentationLimits::default() },
            ..base
        };
        assert_matches_frozen_reference(&soup, signals, &[], options, &format!("limit {max_regions}"));
        let folded = grid(70, 60, 2.1);
        assert_matches_frozen_reference(&folded, signals, &[], options, &format!("grid limit {max_regions}"));
    }
    // Limits at the region count of a many-region mesh across parallel blocks.
    let shuffled = shuffled_grid(90, 60, 0.7, 0x9e37_79b9_7f4a_7c15);
    let creased = SegmentationOptions {
        criteria: SegmentationCriteria {
            max_dihedral_angle_radians: Some(0.0002),
            ..SegmentationCriteria::connected_components()
        },
        ..SegmentationOptions::default()
    };
    let regions = segment_mesh(&shuffled, signals, creased).unwrap().regions.len();
    assert!(regions > 8, "the limit case needs many regions, got {regions}");
    for max_regions in [regions / 2, regions - 1, regions, regions + 1] {
        let options = SegmentationOptions {
            limits: SegmentationLimits { max_regions, ..SegmentationLimits::default() },
            ..creased
        };
        assert_matches_frozen_reference(&shuffled, signals, &[], options, &format!("shuffled limit {max_regions}"));
    }
}

#[test]
fn angle_decisions_at_the_limit_equal_the_frozen_reference() {
    // Two triangles hinged on an edge; the limit is swept across the exact
    // reported angle, in steps down to one unit in the last place, so the
    // cosine shortcut and the `acos` comparison must agree on every side.
    for (case, lift) in [0.0_f32, 1.0e-4, 0.03, 0.37, 1.0, 5.0, -0.8, 40.0].into_iter().enumerate() {
        let source = mesh(
            &[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.5, 1.0, 0.0],
                [0.5, -1.0, lift],
            ],
            &[[0, 1, 2], [1, 0, 3]],
        );
        let signals = FaceSegmentationSignals::default();
        let reported = segment_mesh(&source, signals, SegmentationOptions::default()).unwrap();
        let angle = reported
            .edges
            .iter()
            .find_map(|edge| edge.dihedral_angle_radians)
            .expect("hinge angle");
        let mut limits = vec![angle, f64::from_bits(angle.to_bits() + 1)];
        if angle > 0.0 {
            limits.push(f64::from_bits(angle.to_bits() - 1));
        }
        for step in [1.0e-15, 1.0e-13, 1.0e-11, 5.0e-10, 1.0e-9, 2.0e-9, 1.0e-7, 1.0e-3] {
            limits.push(angle + step);
            limits.push(angle - step);
        }
        for limit in limits {
            if !(0.0..=std::f64::consts::PI).contains(&limit) {
                continue;
            }
            let options = SegmentationOptions {
                criteria: SegmentationCriteria {
                    max_dihedral_angle_radians: Some(limit),
                    ..SegmentationCriteria::connected_components()
                },
                ..SegmentationOptions::default()
            };
            assert_matches_frozen_reference(
                &source,
                signals,
                &[],
                options,
                &format!("hinge {case}, limit {limit:e}"),
            );
        }
    }
}

#[test]
fn randomized_soups_and_grids_equal_the_frozen_reference() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    for case in 0..400 {
        let vertex_count = 3 + next_random(&mut state) as usize % 13;
        let triangle_count = 1 + next_random(&mut state) as usize % 31;
        let vertices = (0..vertex_count)
            .map(|_| {
                std::array::from_fn(|_| {
                    let integer = (next_random(&mut state) % 2_001) as i32 - 1_000;
                    integer as f32 * 0.03125
                })
            })
            .collect::<Vec<_>>();
        let triangles = (0..triangle_count)
            .map(|_| std::array::from_fn(|_| next_random(&mut state) % vertex_count as u32))
            .collect::<Vec<_>>();
        let materials = (0..triangle_count)
            .map(|_| next_random(&mut state) % 3)
            .collect::<Vec<_>>();
        let source = Mesh::new_with_attributes(
            vertices,
            triangles,
            MeshAttributes::default(),
            Some(materials),
        )
        .unwrap();
        let seeds = (0..next_random(&mut state) as usize % 4)
            .map(|index| SegmentationSeed {
                source_triangle: next_random(&mut state) % triangle_count as u32,
                label: index as u32,
            })
            .collect::<Vec<_>>();
        // Two seeds on one triangle with different labels are rejected alike.
        let options = SegmentationOptions {
            criteria: SegmentationCriteria {
                max_dihedral_angle_radians: Some((next_random(&mut state) % 3_142) as f64 / 1_000.0),
                ..SegmentationCriteria::default()
            },
            unseeded_face_policy: if case % 2 == 0 {
                UnseededFacePolicy::LeaveUnassigned
            } else {
                UnseededFacePolicy::AutomaticRegions
            },
            ..SegmentationOptions::default()
        };
        let signals = FaceSegmentationSignals::default();
        assert_matches_frozen_reference(&source, signals, &[], options, &format!("soup {case}"));
        assert_matches_frozen_reference(&source, signals, &seeds, options, &format!("seeded soup {case}"));
    }
    // Larger shuffled grids: many regions, most pairs across parallel blocks.
    for case in 0..6_u64 {
        let source = shuffled_grid(60 + 7 * case as u32, 50, 0.4 * case as f32, 0xd1b5_4a32_d192_ed03 + case);
        let options = SegmentationOptions {
            criteria: SegmentationCriteria {
                max_dihedral_angle_radians: Some(0.002 + 0.001 * case as f64),
                ..SegmentationCriteria::connected_components()
            },
            ..SegmentationOptions::default()
        };
        assert_matches_frozen_reference(
            &source,
            FaceSegmentationSignals::default(),
            &[],
            options,
            &format!("shuffled grid {case}"),
        );
    }
}

#[test]
fn parallel_region_numbering_above_its_threshold_equals_the_frozen_reference() {
    // 270,400 triangles: above the size from which the union-find numbers
    // its regions in parallel; a crease limit that yields many regions.
    let source = grid(520, 260, 1.3);
    let options = SegmentationOptions {
        criteria: SegmentationCriteria {
            max_dihedral_angle_radians: Some(0.0002),
            ..SegmentationCriteria::connected_components()
        },
        ..SegmentationOptions::default()
    };
    let signals = FaceSegmentationSignals::default();
    let regions = segment_mesh(&source, signals, options).unwrap().regions.len();
    assert!(regions > 64, "the case needs many regions, got {regions}");
    assert_matches_frozen_reference(&source, signals, &[], options, "large grid");
    let limited = SegmentationOptions {
        limits: SegmentationLimits { max_regions: regions - 1, ..SegmentationLimits::default() },
        ..options
    };
    assert_matches_frozen_reference(&source, signals, &[], limited, "large grid at the limit");
}

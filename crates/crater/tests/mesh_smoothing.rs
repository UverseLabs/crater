use crater::{
    Mesh, MeshAttributes, MeshSmoothingOptions, SmoothingConstraint, SmoothingMethod,
    SmoothingWeighting, TopologyReport, smooth_mesh,
};

use std::collections::{BTreeMap, BTreeSet};
use std::hint::black_box;
use std::time::{Duration, Instant};

use approx::assert_abs_diff_eq;

const TRIANGLE_PERMUTATIONS: [[u32; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

#[test]
fn extreme_triangle_classification_is_robust_permutation_invariant_and_conservative() {
    for scale in [f32::MAX, f32::from_bits(1)] {
        for triangle in TRIANGLE_PERMUTATIONS {
            let mesh = Mesh::new(
                vec![[0.0, 0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]],
                vec![triangle],
            )
            .unwrap();
            let result = smooth_mesh(&mesh, MeshSmoothingOptions::default()).unwrap();
            assert_eq!(result.report.topology_before.degenerate_triangles, 0);
            assert_eq!(result.report.vertex_classes.degenerate, 0);
            assert_eq!(result.report.vertex_classes.boundary, 3);
            assert_eq!(result.mesh.vertices(), mesh.vertices());
        }
    }

    for triangle in TRIANGLE_PERMUTATIONS {
        let mesh = Mesh::new(
            vec![[-f32::MAX, 0.0, 0.0], [0.0, 0.0, 0.0], [f32::MAX, 0.0, 0.0]],
            vec![triangle],
        )
        .unwrap();
        let result = smooth_mesh(
            &mesh,
            MeshSmoothingOptions {
                boundary: SmoothingConstraint::Free,
                ..MeshSmoothingOptions::default()
            },
        )
        .unwrap();
        assert_eq!(result.report.vertex_classes.degenerate, 3);
        assert_eq!(result.report.moved_vertices, 0);
        assert_eq!(result.mesh.vertices(), mesh.vertices());
    }
}

#[test]
fn smoothing_is_exactly_power_of_two_scale_equivariant() {
    let options = MeshSmoothingOptions {
        method: SmoothingMethod::Laplacian { relaxation: 0.5 },
        boundary: SmoothingConstraint::Free,
        ..MeshSmoothingOptions::default()
    };
    let mut expected = None;
    for scale in [2.0_f32.powi(-100), 1.0, 2.0_f32.powi(100)] {
        let mesh = Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [4.0 * scale, 0.0, 0.0],
                [0.0, 4.0 * scale, 0.0],
            ],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let result = smooth_mesh(&mesh, options).unwrap();
        let normalized = result
            .mesh
            .vertices()
            .iter()
            .map(|position| position.map(|component| component / scale))
            .collect::<Vec<_>>();
        if let Some(expected) = &expected {
            assert_eq!(&normalized, expected);
        } else {
            expected = Some(normalized);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn extreme_classification_and_smoothing_are_thread_width_deterministic() {
    let mut vertices = Vec::with_capacity(4_098);
    let mut triangles = Vec::with_capacity(1_366);
    for triangle in 0..1_366_u32 {
        let scale = if triangle % 2 == 0 {
            f32::MAX
        } else {
            f32::from_bits(1)
        };
        let base = triangle * 3;
        vertices.extend([[0.0, 0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]]);
        triangles.push([base, base + 1, base + 2]);
    }
    let mesh = Mesh::new(vertices, triangles).unwrap();
    let options = MeshSmoothingOptions {
        boundary: SmoothingConstraint::Free,
        method: SmoothingMethod::Laplacian { relaxation: 1.0 },
        ..MeshSmoothingOptions::default()
    };
    let evaluate = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| smooth_mesh(&mesh, options).unwrap())
    };
    let one = evaluate(1);
    let four = evaluate(4);
    assert_eq!(one.mesh, four.mesh);
    assert_eq!(one.report, four.report);
    assert_eq!(one.report.topology_before.degenerate_triangles, 0);
    assert_eq!(one.report.vertex_classes.degenerate, 0);
}

fn attributed_grid(width: usize, height: usize, raised_center: bool) -> Mesh {
    assert!(width >= 2 && height >= 2);
    let mut vertices = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let center = x == width / 2 && y == height / 2;
            vertices.push([
                x as f32,
                y as f32,
                if raised_center && center { 1.0 } else { 0.0 },
            ]);
        }
    }
    let mut triangles = Vec::with_capacity((width - 1) * (height - 1) * 2);
    for y in 0..height - 1 {
        for x in 0..width - 1 {
            let a = (y * width + x) as u32;
            let b = a + 1;
            let c = a + width as u32;
            let d = c + 1;
            triangles.push([a, b, d]);
            triangles.push([a, d, c]);
        }
    }
    let vertex_count = vertices.len();
    let triangle_count = triangles.len();
    let attributes = MeshAttributes {
        normals: Some(vec![[0.0, 0.0, 1.0]; vertex_count]),
        tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; vertex_count]),
        tex_coords_0: Some(
            vertices
                .iter()
                .map(|position| {
                    [
                        position[0] / (width - 1) as f32,
                        position[1] / (height - 1) as f32,
                    ]
                })
                .collect(),
        ),
        colors_0: Some(
            (0..vertex_count)
                .map(|index| [index as f32 / vertex_count as f32, 0.25, 0.75, 1.0])
                .collect(),
        ),
    };
    Mesh::new_with_attributes(
        vertices,
        triangles,
        attributes,
        Some(
            (0..triangle_count)
                .map(|index| (index % 7) as u32)
                .collect(),
        ),
    )
    .unwrap()
}

fn assert_connectivity_diagnostics_unchanged(before: &TopologyReport, after: &TopologyReport) {
    assert_eq!(before.vertex_count, after.vertex_count);
    assert_eq!(before.triangle_count, after.triangle_count);
    assert_eq!(before.boundary_edges, after.boundary_edges);
    assert_eq!(before.non_manifold_edges, after.non_manifold_edges);
    assert_eq!(before.orientation_conflicts, after.orientation_conflicts);
    assert_eq!(before.unreferenced_vertices, after.unreferenced_vertices);
}

#[test]
fn prepared_smoothing_retains_source_channels_and_is_concurrently_reusable() {
    let source = attributed_grid(7, 7, true);
    let options = MeshSmoothingOptions {
        iterations: 3,
        boundary: SmoothingConstraint::Free,
        ..MeshSmoothingOptions::default()
    };
    let expected = smooth_mesh(&source, options).unwrap();
    let prepared = crater::PreparedMeshSmoothing::new(&source);
    drop(source);
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..4)
            .map(|_| scope.spawn(|| prepared.smooth(options).unwrap()))
            .collect();
        for worker in workers {
            let actual = worker.join().unwrap();
            assert_eq!(actual.mesh, expected.mesh);
            assert_eq!(actual.report, expected.report);
        }
    });
}

#[test]
fn prepared_position_scratch_is_concurrently_reusable_without_chaining_results() {
    let source = attributed_grid(97, 97, true);
    let prepared = crater::PreparedMeshSmoothing::new(&source);
    let options = MeshSmoothingOptions {
        iterations: 3,
        boundary: SmoothingConstraint::Free,
        non_manifold: SmoothingConstraint::Free,
        orientation_conflict: SmoothingConstraint::Free,
        degenerate: SmoothingConstraint::Free,
        ..MeshSmoothingOptions::default()
    };
    let expected = smooth_mesh(&source, options)
        .unwrap()
        .mesh
        .vertices()
        .to_vec();
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..8)
            .map(|_| scope.spawn(|| prepared.smooth_positions(options).unwrap()))
            .collect();
        for worker in workers {
            assert_eq!(worker.join().unwrap(), expected);
        }
    });
    assert_eq!(prepared.smooth_positions(options).unwrap(), expected);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn large_prepared_position_calls_remain_exact_and_concurrently_progress() {
    let source = attributed_grid(257, 257, true);
    let prepared = crater::PreparedMeshSmoothing::new(&source);
    let options = MeshSmoothingOptions {
        iterations: 10,
        boundary: SmoothingConstraint::Free,
        non_manifold: SmoothingConstraint::Free,
        orientation_conflict: SmoothingConstraint::Free,
        degenerate: SmoothingConstraint::Free,
        ..MeshSmoothingOptions::default()
    };
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let expected = one.install(|| prepared.smooth_positions(options).unwrap());
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..4)
            .map(|_| scope.spawn(|| prepared.smooth_positions(options).unwrap()))
            .collect();
        for worker in workers {
            assert_eq!(worker.join().unwrap(), expected);
        }
    });
    assert_eq!(prepared.smooth_positions(options).unwrap(), expected);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn prepared_smoothing_uneven_parallel_partitions_match_one_worker() {
    let source = attributed_grid(97, 97, true);
    let prepared = crater::PreparedMeshSmoothing::new(&source);
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let many = rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build()
        .unwrap();
    for weighting in [
        SmoothingWeighting::Uniform,
        SmoothingWeighting::InverseDistance,
    ] {
        for method in [
            SmoothingMethod::Laplacian { relaxation: 0.5 },
            SmoothingMethod::Taubin {
                forward_relaxation: 0.5,
                reverse_relaxation: -0.53,
            },
        ] {
            let options = MeshSmoothingOptions {
                iterations: 3,
                method,
                weighting,
                boundary: SmoothingConstraint::Free,
                non_manifold: SmoothingConstraint::Free,
                orientation_conflict: SmoothingConstraint::Free,
                degenerate: SmoothingConstraint::Free,
                ..MeshSmoothingOptions::default()
            };
            let expected = one.install(|| prepared.smooth(options).unwrap());
            let actual = many.install(|| prepared.smooth(options).unwrap());
            assert_eq!(actual.mesh, expected.mesh);
            assert_eq!(actual.report, expected.report);
            assert_eq!(
                many.install(|| prepared.smooth_positions(options).unwrap()),
                expected.mesh.vertices()
            );
        }
    }
}

#[test]
#[ignore = "manual serialized prepared/end-to-end smoothing screen, not competitor evidence"]
fn prepared_smoothing_amortization_screen() {
    for width in [33, 129] {
        let source = attributed_grid(width, width, true);
        let start = Instant::now();
        let prepared = crater::PreparedMeshSmoothing::new(&source);
        let preparation_ms = start.elapsed().as_secs_f64() * 1000.0;
        for iterations in [1, 3, 10, 50] {
            let options = MeshSmoothingOptions {
                iterations,
                boundary: SmoothingConstraint::Free,
                ..MeshSmoothingOptions::default()
            };
            let expected = smooth_mesh(&source, options).unwrap();
            let actual = prepared.smooth(options).unwrap();
            assert_eq!(actual.mesh, expected.mesh);
            assert_eq!(actual.report, expected.report);
            for reverse in [false, true] {
                let mut full = Vec::new();
                let mut cached = Vec::new();
                for _ in 0..11 {
                    for is_prepared in [reverse, !reverse] {
                        let start = Instant::now();
                        let output = if is_prepared {
                            prepared.smooth(options)
                        } else {
                            smooth_mesh(&source, options)
                        }
                        .unwrap();
                        let elapsed = start.elapsed();
                        black_box(&output);
                        if is_prepared {
                            cached.push(elapsed);
                        } else {
                            full.push(elapsed);
                        }
                        assert_eq!(output.mesh, expected.mesh);
                        assert_eq!(output.report, expected.report);
                    }
                }
                let full = distribution(&full);
                let cached = distribution(&cached);
                eprintln!(
                    "prepared-smoothing width={width} passes={iterations} reverse={reverse} preparation_ms={preparation_ms:.4} full_median={:.4} prepared_median={:.4} full_p95={:.4} prepared_p95={:.4} ratio={:.3}",
                    full.median_ms,
                    cached.median_ms,
                    full.p95_ms,
                    cached.p95_ms,
                    full.median_ms / cached.median_ms
                );
            }
        }
    }
}

#[test]
fn open_grid_smooths_interior_and_preserves_every_channel() {
    let source = attributed_grid(3, 3, true);
    let result = smooth_mesh(
        &source,
        MeshSmoothingOptions {
            method: SmoothingMethod::Laplacian { relaxation: 1.0 },
            ..MeshSmoothingOptions::default()
        },
    )
    .unwrap();

    assert_eq!(result.report.vertex_classes.boundary, 8);
    assert_eq!(result.report.vertex_classes.interior, 1);
    assert_eq!(result.mesh.vertices()[4], [1.0, 1.0, 0.0]);
    for boundary in [0, 1, 2, 3, 5, 6, 7, 8] {
        assert_eq!(
            result.mesh.vertices()[boundary],
            source.vertices()[boundary]
        );
    }
    assert_eq!(result.mesh.triangles(), source.triangles());
    assert_eq!(result.mesh.attributes(), source.attributes());
    assert_eq!(
        result.mesh.triangle_materials(),
        source.triangle_materials()
    );
    assert_eq!(result.report.moved_vertices, 1);
    assert_abs_diff_eq!(result.report.maximum_displacement, 1.0, epsilon = 1.0e-12);
    assert_connectivity_diagnostics_unchanged(
        &result.report.topology_before,
        &result.report.topology_after,
    );
}

fn non_manifold_fan() -> Mesh {
    Mesh::new(
        vec![
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, -1.0, 0.0],
            [2.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap()
}

#[test]
fn non_manifold_edge_is_diagnosed_and_conservatively_fixed() {
    let source = non_manifold_fan();
    let fixed = smooth_mesh(
        &source,
        MeshSmoothingOptions {
            method: SmoothingMethod::Laplacian { relaxation: 1.0 },
            boundary: SmoothingConstraint::Free,
            ..MeshSmoothingOptions::default()
        },
    )
    .unwrap();

    assert_eq!(fixed.report.vertex_classes.non_manifold, 2);
    assert_eq!(fixed.mesh.vertices()[0], source.vertices()[0]);
    assert_eq!(fixed.mesh.vertices()[1], source.vertices()[1]);
    assert_eq!(fixed.report.topology_after.non_manifold_edges, 1);

    let free = smooth_mesh(
        &source,
        MeshSmoothingOptions {
            method: SmoothingMethod::Laplacian { relaxation: 1.0 },
            non_manifold: SmoothingConstraint::Free,
            ..MeshSmoothingOptions::default()
        },
    )
    .unwrap();
    assert_ne!(free.mesh.vertices()[0], source.vertices()[0]);
    assert_ne!(free.mesh.vertices()[1], source.vertices()[1]);
    assert_eq!(free.report.topology_after.non_manifold_edges, 1);
}

#[test]
fn same_direction_two_face_edge_has_its_own_policy() {
    let source = Mesh::new(
        vec![
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [2.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 1, 3]],
    )
    .unwrap();
    let fixed = smooth_mesh(
        &source,
        MeshSmoothingOptions {
            method: SmoothingMethod::Laplacian { relaxation: 1.0 },
            boundary: SmoothingConstraint::Free,
            ..MeshSmoothingOptions::default()
        },
    )
    .unwrap();
    assert_eq!(fixed.report.vertex_classes.orientation_conflict, 2);
    assert_eq!(fixed.mesh.vertices()[0], source.vertices()[0]);
    assert_eq!(fixed.mesh.vertices()[1], source.vertices()[1]);
    assert_eq!(fixed.report.topology_after.orientation_conflicts, 1);

    let free = smooth_mesh(
        &source,
        MeshSmoothingOptions {
            method: SmoothingMethod::Laplacian { relaxation: 1.0 },
            boundary: SmoothingConstraint::Free,
            orientation_conflict: SmoothingConstraint::Free,
            ..MeshSmoothingOptions::default()
        },
    )
    .unwrap();
    assert_ne!(free.mesh.vertices()[0], source.vertices()[0]);
    assert_ne!(free.mesh.vertices()[1], source.vertices()[1]);
}

#[test]
fn degenerate_facet_vertices_are_explicit_and_fixed_by_default() {
    let source = Mesh::new(
        vec![[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [1.0, 1.0, 0.0]],
        vec![[0, 0, 1], [0, 1, 2]],
    )
    .unwrap();
    let result = smooth_mesh(
        &source,
        MeshSmoothingOptions {
            method: SmoothingMethod::Laplacian { relaxation: 1.0 },
            non_manifold: SmoothingConstraint::Free,
            ..MeshSmoothingOptions::default()
        },
    )
    .unwrap();
    assert_eq!(result.report.vertex_classes.degenerate, 2);
    assert_eq!(result.mesh.vertices()[0], source.vertices()[0]);
    assert_eq!(result.mesh.vertices()[1], source.vertices()[1]);
    assert_eq!(result.report.topology_after.degenerate_triangles, 1);
}

#[test]
fn feature_tangent_allows_chain_motion_without_normal_drift() {
    let mut vertices = attributed_grid(3, 2, false).vertices().to_vec();
    vertices[1] = [0.7, 0.2, 0.0];
    let source = Mesh::new(vertices, attributed_grid(3, 2, false).triangles().to_vec()).unwrap();
    let result = smooth_mesh(
        &source,
        MeshSmoothingOptions {
            method: SmoothingMethod::Laplacian { relaxation: 1.0 },
            boundary: SmoothingConstraint::FeatureTangent,
            ..MeshSmoothingOptions::default()
        },
    )
    .unwrap();

    assert_ne!(result.mesh.vertices()[1][0], source.vertices()[1][0]);
    assert_eq!(result.mesh.vertices()[1][1], source.vertices()[1][1]);
    assert_eq!(result.mesh.vertices()[1][2], source.vertices()[1][2]);
}

#[test]
fn feature_tangent_holds_sharp_corner_fixed() {
    let source = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let result = smooth_mesh(
        &source,
        MeshSmoothingOptions {
            method: SmoothingMethod::Laplacian { relaxation: 1.0 },
            boundary: SmoothingConstraint::FeatureTangent,
            feature_tangent_minimum_opposition: 0.5,
            ..MeshSmoothingOptions::default()
        },
    )
    .unwrap();
    assert_eq!(result.mesh.vertices()[0], source.vertices()[0]);
    assert_eq!(result.report.fixed_vertices, 3);
}

fn octahedron() -> Mesh {
    Mesh::new(
        vec![
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        vec![
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ],
    )
    .unwrap()
}

fn radial_sum(mesh: &Mesh) -> f32 {
    mesh.vertices()
        .iter()
        .map(|position| {
            (position[0] * position[0] + position[1] * position[1] + position[2] * position[2])
                .sqrt()
        })
        .sum()
}

#[test]
fn taubin_pair_reduces_laplacian_shrinkage() {
    let source = octahedron();
    let laplacian = smooth_mesh(
        &source,
        MeshSmoothingOptions {
            method: SmoothingMethod::Laplacian { relaxation: 0.5 },
            ..MeshSmoothingOptions::default()
        },
    )
    .unwrap();
    let taubin = smooth_mesh(
        &source,
        MeshSmoothingOptions {
            method: SmoothingMethod::Taubin {
                forward_relaxation: 0.5,
                reverse_relaxation: -0.53,
            },
            ..MeshSmoothingOptions::default()
        },
    )
    .unwrap();
    assert!(radial_sum(&taubin.mesh) > radial_sum(&laplacian.mesh));
    assert!(radial_sum(&taubin.mesh) < radial_sum(&source));
    assert_eq!(taubin.report.completed_passes, 2);
    assert_eq!(taubin.report.topology_after.boundary_edges, 0);
    assert_eq!(taubin.report.topology_after.non_manifold_edges, 0);
}

#[test]
fn results_are_bitwise_deterministic_for_both_weightings() {
    // Exceeds the native parallel threshold so this also checks deterministic
    // indexed collection across Rayon worker scheduling.
    let source = attributed_grid(73, 61, true);
    for weighting in [
        SmoothingWeighting::Uniform,
        SmoothingWeighting::InverseDistance,
    ] {
        let options = MeshSmoothingOptions {
            iterations: 4,
            method: SmoothingMethod::Taubin {
                forward_relaxation: 0.45,
                reverse_relaxation: -0.47,
            },
            weighting,
            ..MeshSmoothingOptions::default()
        };
        let first = smooth_mesh(&source, options).unwrap();
        let second = smooth_mesh(&source, options).unwrap();
        assert_eq!(first.mesh, second.mesh);
        assert_eq!(first.report, second.report);
    }
}

#[test]
fn convergence_and_zero_iteration_are_reported_without_hidden_changes() {
    let flat = attributed_grid(3, 3, false);
    let converged = smooth_mesh(
        &flat,
        MeshSmoothingOptions {
            iterations: 10,
            convergence_threshold: 1.0e-6,
            ..MeshSmoothingOptions::default()
        },
    )
    .unwrap();
    assert!(converged.report.converged);
    assert_eq!(converged.report.completed_iterations, 1);
    assert_eq!(converged.report.moved_vertices, 0);
    assert_eq!(converged.mesh, flat);

    let skipped = smooth_mesh(
        &flat,
        MeshSmoothingOptions {
            iterations: 0,
            ..MeshSmoothingOptions::default()
        },
    )
    .unwrap();
    assert_eq!(skipped.report.completed_iterations, 0);
    assert_eq!(skipped.report.completed_passes, 0);
    assert_eq!(skipped.report.maximum_displacement, 0.0);
    assert_eq!(skipped.mesh, flat);
}

#[test]
fn invalid_numeric_options_are_rejected() {
    let source = octahedron();
    for options in [
        MeshSmoothingOptions {
            method: SmoothingMethod::Laplacian { relaxation: 1.1 },
            ..MeshSmoothingOptions::default()
        },
        MeshSmoothingOptions {
            method: SmoothingMethod::Taubin {
                forward_relaxation: 0.5,
                reverse_relaxation: 0.1,
            },
            ..MeshSmoothingOptions::default()
        },
        MeshSmoothingOptions {
            feature_tangent_minimum_opposition: f32::NAN,
            ..MeshSmoothingOptions::default()
        },
        MeshSmoothingOptions {
            convergence_threshold: -1.0,
            ..MeshSmoothingOptions::default()
        },
    ] {
        assert!(smooth_mesh(&source, options).is_err());
    }
}

fn benchmark_grid(width: usize, height: usize) -> Mesh {
    let mut vertices = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let xf = x as f32 * 0.025;
            let yf = y as f32 * 0.025;
            vertices.push([xf, yf, (xf * 2.3).sin() * (yf * 1.7).cos() * 0.08]);
        }
    }
    let mut triangles = Vec::with_capacity((width - 1) * (height - 1) * 2);
    for y in 0..height - 1 {
        for x in 0..width - 1 {
            let a = (y * width + x) as u32;
            let b = a + 1;
            let c = a + width as u32;
            let d = c + 1;
            triangles.push([a, b, d]);
            triangles.push([a, d, c]);
        }
    }
    let vertex_count = vertices.len();
    let triangle_count = triangles.len();
    Mesh::new_with_attributes(
        vertices,
        triangles,
        MeshAttributes {
            normals: Some(vec![[0.0, 0.0, 1.0]; vertex_count]),
            colors_0: Some(vec![[0.2, 0.4, 0.8, 1.0]; vertex_count]),
            ..MeshAttributes::default()
        },
        Some(vec![11; triangle_count]),
    )
    .unwrap()
}

fn reference_uniform_fixed_boundary(
    mesh: &Mesh,
    iterations: u32,
) -> (Mesh, TopologyReport, TopologyReport) {
    let topology_before = mesh.topology_report();
    let mut neighbors = vec![BTreeSet::<u32>::new(); mesh.vertex_count()];
    let mut incidence = BTreeMap::<(u32, u32), usize>::new();
    for &[a, b, c] in mesh.triangles() {
        for (from, to) in [(a, b), (b, c), (c, a)] {
            if from == to {
                continue;
            }
            neighbors[from as usize].insert(to);
            neighbors[to as usize].insert(from);
            let key = if from < to { (from, to) } else { (to, from) };
            *incidence.entry(key).or_default() += 1;
        }
    }
    let mut boundary = vec![false; mesh.vertex_count()];
    for (&(a, b), &count) in &incidence {
        if count == 1 {
            boundary[a as usize] = true;
            boundary[b as usize] = true;
        }
    }
    let mut positions = mesh.vertices().to_vec();
    for _ in 0..iterations {
        let mut next = positions.clone();
        for vertex in 0..positions.len() {
            if boundary[vertex] || neighbors[vertex].is_empty() {
                continue;
            }
            let mut sum = [0.0_f32; 3];
            for &neighbor in &neighbors[vertex] {
                let position = positions[neighbor as usize];
                sum[0] += position[0];
                sum[1] += position[1];
                sum[2] += position[2];
            }
            let inverse = 1.0 / neighbors[vertex].len() as f32;
            let target = [sum[0] * inverse, sum[1] * inverse, sum[2] * inverse];
            for component in 0..3 {
                next[vertex][component] = positions[vertex][component]
                    + (target[component] - positions[vertex][component]) * 0.5;
            }
        }
        positions = next;
    }
    let output = Mesh::new_with_attributes(
        positions,
        mesh.triangles().to_vec(),
        mesh.attributes().clone(),
        mesh.triangle_materials().map(<[u32]>::to_vec),
    )
    .unwrap();
    let topology_after = output.topology_report();
    (output, topology_before, topology_after)
}

#[derive(Clone, Copy)]
struct TimingDistribution {
    median_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    mad_ms: f64,
}

fn distribution(samples: &[Duration]) -> TimingDistribution {
    let mut milliseconds = samples
        .iter()
        .map(|sample| sample.as_secs_f64() * 1_000.0)
        .collect::<Vec<_>>();
    milliseconds.sort_by(f64::total_cmp);
    let median = milliseconds[milliseconds.len() / 2];
    let percentile = |probability: f64| {
        let rank = (probability * milliseconds.len() as f64).ceil() as usize;
        milliseconds[rank.saturating_sub(1).min(milliseconds.len() - 1)]
    };
    let mut deviations = milliseconds
        .iter()
        .map(|sample| (sample - median).abs())
        .collect::<Vec<_>>();
    deviations.sort_by(f64::total_cmp);
    TimingDistribution {
        median_ms: median,
        p95_ms: percentile(0.95),
        p99_ms: percentile(0.99),
        mad_ms: deviations[deviations.len() / 2],
    }
}

/// Manual A/B lane. Correctness, connectivity, channels, and materials are
/// validated before either implementation is timed. Timings are 11 complete
/// one-shot operations, including adjacency construction and reports.
#[test]
#[ignore = "manual 11-sample same-hardware smoothing A/B benchmark"]
fn smoothing_sorted_csr_parallel_ab_benchmark() {
    let source = benchmark_grid(257, 257);
    let options = MeshSmoothingOptions {
        iterations: 4,
        method: SmoothingMethod::Laplacian { relaxation: 0.5 },
        ..MeshSmoothingOptions::default()
    };

    let accepted = smooth_mesh(&source, options).unwrap();
    let (reference, reference_before, reference_after) =
        reference_uniform_fixed_boundary(&source, options.iterations);
    let maximum_coordinate_difference = accepted
        .mesh
        .vertices()
        .iter()
        .zip(reference.vertices())
        .flat_map(|(accepted, reference)| {
            accepted
                .iter()
                .zip(reference)
                .map(|(accepted, reference)| (accepted - reference).abs())
        })
        .fold(0.0_f32, f32::max);
    assert!(
        maximum_coordinate_difference <= 2.0e-6,
        "maximum coordinate difference was {maximum_coordinate_difference}"
    );
    assert_eq!(accepted.mesh.triangles(), reference.triangles());
    assert_eq!(accepted.mesh.attributes(), reference.attributes());
    assert_eq!(
        accepted.mesh.triangle_materials(),
        reference.triangle_materials()
    );
    assert_eq!(accepted.report.topology_before, reference_before);
    assert_connectivity_diagnostics_unchanged(&accepted.report.topology_after, &reference_after);
    assert_abs_diff_eq!(
        accepted.report.topology_after.signed_volume,
        reference_after.signed_volume,
        epsilon = 1.0e-5
    );
    assert_eq!(
        accepted.report.topology_after.degenerate_triangles,
        reference_after.degenerate_triangles
    );
    assert_eq!(accepted.report.topology_after.degenerate_triangles, 0);

    let mut accepted_samples = Vec::with_capacity(11);
    let mut reference_samples = Vec::with_capacity(11);
    for sample in 0..11 {
        if sample % 2 == 0 {
            let start = Instant::now();
            black_box(smooth_mesh(black_box(&source), black_box(options)).unwrap());
            accepted_samples.push(start.elapsed());
            let start = Instant::now();
            black_box(reference_uniform_fixed_boundary(
                black_box(&source),
                black_box(options.iterations),
            ));
            reference_samples.push(start.elapsed());
        } else {
            let start = Instant::now();
            black_box(reference_uniform_fixed_boundary(
                black_box(&source),
                black_box(options.iterations),
            ));
            reference_samples.push(start.elapsed());
            let start = Instant::now();
            black_box(smooth_mesh(black_box(&source), black_box(options)).unwrap());
            accepted_samples.push(start.elapsed());
        }
    }
    let accepted = distribution(&accepted_samples);
    let reference = distribution(&reference_samples);
    eprintln!(
        "smoothing A/B: vertices={} triangles={} iterations={} samples=11\n  sorted CSR+parallel median={:.3}ms p95={:.3}ms p99={:.3}ms MAD={:.3}ms\n  straightforward BTree median={:.3}ms p95={:.3}ms p99={:.3}ms MAD={:.3}ms\n  median speedup={:.2}x",
        source.vertex_count(),
        source.triangle_count(),
        options.iterations,
        accepted.median_ms,
        accepted.p95_ms,
        accepted.p99_ms,
        accepted.mad_ms,
        reference.median_ms,
        reference.p95_ms,
        reference.p99_ms,
        reference.mad_ms,
        reference.median_ms / accepted.median_ms,
    );
}

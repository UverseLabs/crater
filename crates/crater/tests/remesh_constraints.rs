use crater::{
    IsotropicRemeshConstraints, IsotropicRemeshOptions, Mesh, RemeshFeaturePolicy,
    RemeshNonManifoldPolicy, isotropic_remesh, isotropic_remesh_with_constraints, primitives,
};

fn one_cycle(target_edge_length: f32) -> IsotropicRemeshOptions {
    IsotropicRemeshOptions {
        target_edge_length,
        iterations: 1,
        split_threshold: 10.0,
        collapse_threshold: 0.01,
        relaxation: 0.5,
        features: RemeshFeaturePolicy::Ignore,
        ..IsotropicRemeshOptions::default()
    }
}

#[test]
fn empty_constraints_preserve_the_existing_default_result_exactly() {
    let mesh = primitives::deformed_sphere(1.0, 12, 6).unwrap();
    let options = IsotropicRemeshOptions {
        target_edge_length: 0.45,
        iterations: 2,
        features: RemeshFeaturePolicy::Ignore,
        ..IsotropicRemeshOptions::default()
    };
    let baseline = isotropic_remesh(&mesh, options).unwrap();
    let constrained =
        isotropic_remesh_with_constraints(&mesh, options, IsotropicRemeshConstraints::default())
            .unwrap();

    assert_eq!(constrained.mesh, baseline.mesh);
    assert_eq!(constrained.report, baseline.report);
    assert_eq!(constrained.report.constraints.peak_workspace_bytes, 0);

    let no_pins = vec![false; mesh.vertex_count()];
    let one_region = vec![u32::MAX; mesh.triangle_count()];
    let semantically_empty = isotropic_remesh_with_constraints(
        &mesh,
        options,
        IsotropicRemeshConstraints {
            protected_vertices: &no_pins,
            face_regions: &one_region,
            ..IsotropicRemeshConstraints::default()
        },
    )
    .unwrap();
    assert_eq!(semantically_empty.mesh, baseline.mesh);
    assert_eq!(semantically_empty.report, baseline.report);
}

#[test]
fn constraint_lengths_and_workspace_are_validated_before_mutation() {
    let mesh = primitives::cube(2.0).unwrap();
    let options = IsotropicRemeshOptions {
        iterations: 0,
        ..IsotropicRemeshOptions::default()
    };
    for constraints in [
        IsotropicRemeshConstraints {
            protected_vertices: &[true],
            ..IsotropicRemeshConstraints::default()
        },
        IsotropicRemeshConstraints {
            face_regions: &[7],
            ..IsotropicRemeshConstraints::default()
        },
    ] {
        assert!(isotropic_remesh_with_constraints(&mesh, options, constraints).is_err());
    }

    let mut protected = vec![false; mesh.vertex_count()];
    protected[0] = true;
    let limited = isotropic_remesh_with_constraints(
        &mesh,
        options,
        IsotropicRemeshConstraints {
            protected_vertices: &protected,
            max_workspace_bytes: 0,
            ..IsotropicRemeshConstraints::default()
        },
    );
    assert!(limited.is_err());

    // Empty metadata has zero logical constraint cost and therefore remains
    // usable under a zero-byte constraint budget.
    let empty = isotropic_remesh_with_constraints(
        &mesh,
        options,
        IsotropicRemeshConstraints {
            max_workspace_bytes: 0,
            ..IsotropicRemeshConstraints::default()
        },
    )
    .unwrap();
    assert_eq!(empty.mesh, mesh);
}

#[test]
fn protected_vertex_is_neither_moved_removed_nor_reindexed_away() {
    let mesh = planar_fan();
    let mut mask = vec![false; mesh.vertex_count()];
    mask[4] = true;
    let options = one_cycle(10.0);

    let unprotected = isotropic_remesh(&mesh, options).unwrap();
    assert_ne!(
        pure_source_position(&unprotected, 4),
        Some(mesh.vertices()[4])
    );

    let first = isotropic_remesh_with_constraints(
        &mesh,
        options,
        IsotropicRemeshConstraints {
            protected_vertices: &mask,
            ..IsotropicRemeshConstraints::default()
        },
    )
    .unwrap();
    let second = isotropic_remesh_with_constraints(
        &mesh,
        options,
        IsotropicRemeshConstraints {
            protected_vertices: &mask,
            ..IsotropicRemeshConstraints::default()
        },
    )
    .unwrap();

    assert_eq!(first.mesh, second.mesh);
    assert_eq!(first.report, second.report);
    assert_eq!(pure_source_position(&first, 4), Some(mesh.vertices()[4]));
    assert_eq!(first.report.constraints.protected_source_vertices, 1);
    assert!(first.report.constraints.peak_workspace_bytes > 0);
    assert!(first.report.iterations[0].rejections.protected_vertex > 0);
    assert_eq!(first.report.topology_after.boundary_edges, 4);

    // The same invariant holds when the protected endpoint would otherwise
    // participate in a legal closed-manifold collapse.
    let closed = skewed_octahedron();
    let mut closed_mask = vec![false; closed.vertex_count()];
    closed_mask[0] = true;
    let closed_result = isotropic_remesh_with_constraints(
        &closed,
        IsotropicRemeshOptions {
            target_edge_length: 1.0,
            iterations: 1,
            split_threshold: 10.0,
            collapse_threshold: 0.8,
            relaxation: 0.2,
            features: RemeshFeaturePolicy::Ignore,
            ..IsotropicRemeshOptions::default()
        },
        IsotropicRemeshConstraints {
            protected_vertices: &closed_mask,
            ..IsotropicRemeshConstraints::default()
        },
    )
    .unwrap();
    assert_eq!(
        pure_source_position(&closed_result, 0),
        Some(closed.vertices()[0])
    );
    assert!(closed_result.report.topology_after.is_closed_manifold());
    assert!(
        closed_result.report.iterations[0]
            .rejections
            .protected_vertex
            > 0
    );
}

#[test]
fn face_region_boundaries_remain_immutable_and_provenance_never_crosses_them() {
    let mesh = region_grid();
    let regions = [10, 10, 20, 20, 10, 10, 20, 20];
    let options = IsotropicRemeshOptions {
        target_edge_length: 0.7,
        iterations: 2,
        relaxation: 0.5,
        features: RemeshFeaturePolicy::Ignore,
        ..IsotropicRemeshOptions::default()
    };
    let result = isotropic_remesh_with_constraints(
        &mesh,
        options,
        IsotropicRemeshConstraints {
            face_regions: &regions,
            ..IsotropicRemeshConstraints::default()
        },
    )
    .unwrap();

    assert_eq!(result.report.constraints.initial_region_boundary_edges, 2);
    assert!(result.report.constraints.peak_workspace_bytes > 0);
    assert_eq!(pure_source_position(&result, 4), Some(mesh.vertices()[4]));
    assert!(
        result
            .report
            .iterations
            .iter()
            .any(|iteration| iteration.rejections.protected_region > 0)
    );
    assert!(
        result
            .report
            .iterations
            .iter()
            .any(|entry| entry.split_edges > 0)
    );
    for output in &result.report.triangle_provenance {
        let expected = regions[output.source_triangles[0] as usize];
        assert!(
            output
                .source_triangles
                .iter()
                .all(|&source| regions[source as usize] == expected)
        );
    }
    assert!(output_region_boundary_edges(&result, &regions) >= 2);
    assert!(
        result
            .report
            .source_triangle_outputs
            .iter()
            .all(|outputs| !outputs.is_empty())
    );
}

fn output_region_boundary_edges(
    result: &crater::IsotropicRemeshResult,
    source_regions: &[u32],
) -> usize {
    use std::collections::BTreeMap;

    let triangle_regions = result
        .report
        .triangle_provenance
        .iter()
        .map(|entry| source_regions[entry.source_triangles[0] as usize])
        .collect::<Vec<_>>();
    let mut uses = BTreeMap::<[u32; 2], Vec<u32>>::new();
    for (triangle, &[a, b, c]) in result.mesh.triangles().iter().enumerate() {
        for [from, to] in [[a, b], [b, c], [c, a]] {
            uses.entry([from.min(to), from.max(to)])
                .or_default()
                .push(triangle_regions[triangle]);
        }
    }
    uses.values()
        .filter(|regions| {
            regions
                .first()
                .is_some_and(|first| regions.iter().skip(1).any(|region| region != first))
        })
        .count()
}

#[test]
fn constraints_preserve_open_non_manifold_and_extreme_coordinate_semantics() {
    let mesh = non_manifold_three_sheet_edge();
    let protected = [true, false, false, false, false];
    let regions = [0, 1, 2];
    let result = isotropic_remesh_with_constraints(
        &mesh,
        IsotropicRemeshOptions {
            target_edge_length: 0.8,
            iterations: 1,
            relaxation: 0.3,
            non_manifold: RemeshNonManifoldPolicy::Preserve,
            ..IsotropicRemeshOptions::default()
        },
        IsotropicRemeshConstraints {
            protected_vertices: &protected,
            face_regions: &regions,
            ..IsotropicRemeshConstraints::default()
        },
    )
    .unwrap();
    assert_eq!(pure_source_position(&result, 0), Some(mesh.vertices()[0]));
    assert_eq!(result.report.topology_before.non_manifold_edges, 1);
    assert!(result.report.topology_after.non_manifold_edges >= 2);
    assert!(result.report.topology_after.boundary_edges > 0);
    assert_eq!(result.report.topology_after.degenerate_triangles, 0);

    for scale in [f32::from_bits(1), f32::MAX] {
        let extreme = Mesh::new(
            vec![[-0.0, 0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let constrained = isotropic_remesh_with_constraints(
            &extreme,
            IsotropicRemeshOptions {
                iterations: 0,
                ..IsotropicRemeshOptions::default()
            },
            IsotropicRemeshConstraints {
                protected_vertices: &[true, false, false],
                face_regions: &[u32::MAX],
                ..IsotropicRemeshConstraints::default()
            },
        )
        .unwrap();
        assert_eq!(constrained.mesh, extreme);
        let protected_position = pure_source_position(&constrained, 0).unwrap();
        assert_eq!(protected_position[0].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(protected_position[1..], [0.0, 0.0]);
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "manual release-mode 11-sample constrained-metadata A/B distribution"]
fn benchmark_uniform_constraints_have_no_material_runtime_regression() {
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    let mesh = primitives::deformed_sphere(1.0, 48, 24).unwrap();
    let options = IsotropicRemeshOptions {
        target_edge_length: 0.11,
        iterations: 2,
        relaxation: 0.1,
        features: RemeshFeaturePolicy::Ignore,
        ..IsotropicRemeshOptions::default()
    };
    let protected = vec![false; mesh.vertex_count()];
    let regions = vec![7; mesh.triangle_count()];
    let constraints = IsotropicRemeshConstraints {
        protected_vertices: &protected,
        face_regions: &regions,
        ..IsotropicRemeshConstraints::default()
    };
    let baseline = isotropic_remesh(&mesh, options).unwrap();
    let constrained = isotropic_remesh_with_constraints(&mesh, options, constraints).unwrap();
    assert_exact_result(&baseline, &constrained);

    let baseline_warmup = black_box(isotropic_remesh(&mesh, options).unwrap());
    let constrained_warmup =
        black_box(isotropic_remesh_with_constraints(&mesh, options, constraints).unwrap());
    assert_exact_result(&baseline_warmup, &constrained_warmup);
    let mut baseline_samples = Vec::with_capacity(11);
    let mut constrained_samples = Vec::with_capacity(11);
    for sample in 0..11 {
        let (baseline_sample, constrained_sample) = if sample & 1 == 0 {
            let baseline = measure(|| isotropic_remesh(&mesh, options).unwrap());
            let constrained =
                measure(|| isotropic_remesh_with_constraints(&mesh, options, constraints).unwrap());
            (baseline, constrained)
        } else {
            let constrained =
                measure(|| isotropic_remesh_with_constraints(&mesh, options, constraints).unwrap());
            let baseline = measure(|| isotropic_remesh(&mesh, options).unwrap());
            (baseline, constrained)
        };
        assert_exact_result(&baseline_sample.1, &constrained_sample.1);
        baseline_samples.push(baseline_sample.0);
        constrained_samples.push(constrained_sample.0);
    }
    let baseline_distribution = distribution(&baseline_samples);
    let constrained_distribution = distribution(&constrained_samples);
    eprintln!(
        "remesh constraint A/B: {}v/{}t baseline median/p95/p99/MAD={:.3}/{:.3}/{:.3}/{:.3} ms uniform caller metadata={:.3}/{:.3}/{:.3}/{:.3} ms median-ratio={:.3}x peak-metadata={} bytes",
        mesh.vertex_count(),
        mesh.triangle_count(),
        baseline_distribution[0],
        baseline_distribution[1],
        baseline_distribution[2],
        baseline_distribution[3],
        constrained_distribution[0],
        constrained_distribution[1],
        constrained_distribution[2],
        constrained_distribution[3],
        constrained_distribution[0] / baseline_distribution[0],
        constrained.report.constraints.peak_workspace_bytes,
    );
    assert!(constrained_distribution[0] <= baseline_distribution[0] * 1.25);

    fn assert_exact_result(
        baseline: &crater::IsotropicRemeshResult,
        constrained: &crater::IsotropicRemeshResult,
    ) {
        assert_eq!(constrained.mesh, baseline.mesh);
        assert_eq!(
            constrained.report.vertex_provenance,
            baseline.report.vertex_provenance
        );
        assert_eq!(
            constrained.report.triangle_provenance,
            baseline.report.triangle_provenance
        );
        assert_eq!(constrained.report.constraints, baseline.report.constraints);
        assert_eq!(constrained.report, baseline.report);
    }

    fn measure<T>(operation: impl FnOnce() -> T) -> (Duration, T) {
        let start = Instant::now();
        let output = operation();
        (start.elapsed(), black_box(output))
    }

    fn distribution(samples: &[Duration]) -> [f64; 4] {
        let mut milliseconds = samples
            .iter()
            .map(|sample| sample.as_secs_f64() * 1_000.0)
            .collect::<Vec<_>>();
        milliseconds.sort_by(f64::total_cmp);
        let median = milliseconds[milliseconds.len() / 2];
        let p95 = milliseconds[percentile_index(milliseconds.len(), 0.95)];
        let p99 = milliseconds[percentile_index(milliseconds.len(), 0.99)];
        let mut deviations = milliseconds
            .iter()
            .map(|sample| (sample - median).abs())
            .collect::<Vec<_>>();
        deviations.sort_by(f64::total_cmp);
        [median, p95, p99, deviations[deviations.len() / 2]]
    }

    fn percentile_index(count: usize, percentile: f64) -> usize {
        ((count as f64 * percentile).ceil() as usize)
            .saturating_sub(1)
            .min(count - 1)
    }
}

fn pure_source_position(
    result: &crater::IsotropicRemeshResult,
    source_vertex: u32,
) -> Option<[f32; 3]> {
    result.report.vertex_provenance.iter().find_map(|entry| {
        (entry.contributions.as_slice()
            == [crater::RemeshVertexContribution {
                source_vertex,
                weight: 1.0,
            }])
        .then_some(result.mesh.vertices()[entry.output_vertex as usize])
    })
}

fn planar_fan() -> Mesh {
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.65, 0.8, 0.0],
        ],
        vec![[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
    )
    .unwrap()
}

fn region_grid() -> Mesh {
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.8, 0.4, 0.0],
            [2.0, 1.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.8, 2.0, 0.0],
            [2.0, 2.0, 0.0],
        ],
        vec![
            [0, 1, 4],
            [0, 4, 3],
            [1, 2, 5],
            [1, 5, 4],
            [3, 4, 7],
            [3, 7, 6],
            [4, 5, 8],
            [4, 8, 7],
        ],
    )
    .unwrap()
}

fn non_manifold_three_sheet_edge() -> Mesh {
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap()
}

fn skewed_octahedron() -> Mesh {
    Mesh::new(
        vec![
            [0.95, 0.0, 0.05],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![
            [0, 2, 3],
            [0, 3, 4],
            [0, 4, 5],
            [0, 5, 2],
            [1, 3, 2],
            [1, 4, 3],
            [1, 5, 4],
            [1, 2, 5],
        ],
    )
    .unwrap()
}

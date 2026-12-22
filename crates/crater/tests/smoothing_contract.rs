//! Shared native-comparison corpus; this test alone does not certify competitors.
use crater::{Mesh, MeshSmoothingOptions, SmoothingConstraint, SmoothingMethod, smooth_mesh};
use std::collections::BTreeSet;

#[test]
fn single_pass_returns_owned_positions_without_mutating_prepared_source() {
    use crater::PreparedMeshSmoothing;
    for (_, mesh) in corpus() {
        let source = mesh.vertices().to_vec();
        let prepared = PreparedMeshSmoothing::new(&mesh);
        let options = MeshSmoothingOptions {
            iterations: 1,
            method: SmoothingMethod::Laplacian { relaxation: 0.5 },
            boundary: SmoothingConstraint::Free,
            ..MeshSmoothingOptions::default()
        };
        let mut first = prepared.smooth_positions(options).unwrap();
        let expected = first.clone();
        if let Some(position) = first.first_mut() {
            *position = [123.0; 3];
        }
        assert_eq!(prepared.smooth_positions(options).unwrap(), expected);
        assert_eq!(mesh.vertices(), source);
        assert_eq!(
            prepared
                .smooth_positions(MeshSmoothingOptions {
                    iterations: 0,
                    ..options
                })
                .unwrap(),
            source
        );
    }
}

#[test]
fn prepared_smoothing_preserves_all_policies_and_reports_without_chaining() {
    use crater::{PreparedMeshSmoothing, SmoothingWeighting};
    for (name, mesh) in corpus() {
        let prepared = PreparedMeshSmoothing::new(&mesh);
        for policy in [
            SmoothingConstraint::Free,
            SmoothingConstraint::Fixed,
            SmoothingConstraint::FeatureTangent,
        ] {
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
                    for iterations in [0, 1, 3, 10, 50] {
                        for convergence_threshold in [0.0, 0.01] {
                            let options = MeshSmoothingOptions {
                                iterations,
                                method,
                                weighting,
                                boundary: policy,
                                non_manifold: policy,
                                orientation_conflict: policy,
                                degenerate: policy,
                                convergence_threshold,
                                ..MeshSmoothingOptions::default()
                            };
                            let expected = smooth_mesh(&mesh, options).unwrap();
                            let result = prepared.smooth(options).unwrap();
                            assert_eq!(
                                prepared.smooth_positions(options).unwrap(),
                                expected.mesh.vertices(),
                                "{name}: {options:?}"
                            );
                            assert_eq!(result.mesh, expected.mesh, "{name}: {options:?}");
                            assert_eq!(result.report, expected.report, "{name}: {options:?}");
                        }
                    }
                }
            }
        }
        let invalid = MeshSmoothingOptions {
            convergence_threshold: f32::NAN,
            ..MeshSmoothingOptions::default()
        };
        assert_eq!(
            prepared.smooth(invalid).unwrap_err().to_string(),
            smooth_mesh(&mesh, invalid).unwrap_err().to_string()
        );
        assert_eq!(
            prepared.smooth_positions(invalid).unwrap_err().to_string(),
            prepared.smooth(invalid).unwrap_err().to_string()
        );
    }
}

#[test]
fn prepared_positions_reject_nonfinite_generated_positions_like_full_mesh() {
    let mesh = Mesh::new(
        vec![
            [f32::MAX, 0.0, 0.0],
            [f32::MAX, 1.0, 0.0],
            [f32::MAX, 0.0, 1.0],
        ],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let prepared = crater::PreparedMeshSmoothing::new(&mesh);
    let options = MeshSmoothingOptions {
        boundary: SmoothingConstraint::Free,
        degenerate: SmoothingConstraint::Free,
        ..MeshSmoothingOptions::default()
    };
    let full = prepared.smooth(options).unwrap_err().to_string();
    assert_eq!(
        prepared.smooth_positions(options).unwrap_err().to_string(),
        full
    );
    assert_eq!(
        prepared
            .smooth_positions(MeshSmoothingOptions {
                iterations: 0,
                ..options
            })
            .unwrap(),
        mesh.vertices()
    );
}

fn corpus() -> Vec<(String, Mesh)> {
    let mut cases = Vec::new();
    let mut name = None;
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for line in include_str!("../../../benchmarks/fixtures/smoothing-contract.txt").lines() {
        let fields: Vec<_> = line.split_whitespace().collect();
        if fields.is_empty() || fields[0].starts_with('#') {
            continue;
        }
        match fields[0] {
            "case" => {
                assert!(name.is_none());
                assert_eq!(fields.len(), 2);
                name = Some(fields[1].to_owned());
            }
            "v" => {
                assert!(name.is_some());
                assert_eq!(fields.len(), 4);
                vertices.push([
                    fields[1].parse().unwrap(),
                    fields[2].parse().unwrap(),
                    fields[3].parse().unwrap(),
                ]);
            }
            "f" => {
                assert!(name.is_some());
                assert_eq!(fields.len(), 4);
                triangles.push([
                    fields[1].parse().unwrap(),
                    fields[2].parse().unwrap(),
                    fields[3].parse().unwrap(),
                ]);
            }
            "end" => {
                assert_eq!(fields.len(), 1);
                cases.push((
                    name.take().unwrap(),
                    Mesh::new(
                        std::mem::take(&mut vertices),
                        std::mem::take(&mut triangles),
                    )
                    .unwrap(),
                ));
            }
            _ => panic!("unknown corpus record: {line}"),
        }
    }
    assert!(name.is_none());
    assert_eq!(cases.len(), 9);
    cases
}

// Independent source-index adjacency, scalar arithmetic, and synchronous updates.
// This deliberately does not use the production stencil or vector arithmetic.
fn reference(mesh: &Mesh, passes: u32, relaxation: f32) -> Vec<[f32; 3]> {
    let mut neighbors = vec![BTreeSet::new(); mesh.vertex_count()];
    for face in mesh.triangles() {
        for &a in face {
            for &b in face {
                if a != b {
                    neighbors[a as usize].insert(b as usize);
                }
            }
        }
    }
    let mut positions = mesh.vertices().to_vec();
    for _ in 0..passes {
        positions = positions
            .iter()
            .enumerate()
            .map(|(index, point)| {
                if neighbors[index].is_empty() {
                    return *point;
                }
                std::array::from_fn(|axis| {
                    let sum = neighbors[index]
                        .iter()
                        .fold(0.0_f32, |sum, &id| sum + positions[id][axis]);
                    point[axis] + (sum / neighbors[index].len() as f32 - point[axis]) * relaxation
                })
            })
            .collect();
    }
    positions
}

#[test]
fn free_uniform_smoothing_matches_shared_source_oracle() {
    for (name, mesh) in corpus() {
        for reordered in [false, true] {
            let source = if reordered {
                Mesh::new(
                    mesh.vertices().to_vec(),
                    mesh.triangles()
                        .iter()
                        .rev()
                        .map(|f| [f[2], f[0], f[1]])
                        .collect(),
                )
                .unwrap()
            } else {
                mesh.clone()
            };
            for iterations in [0, 1, 3, 10, 50] {
                for relaxation in [0.0, 0.37, 0.5, 1.0] {
                    let result = smooth_mesh(
                        &source,
                        MeshSmoothingOptions {
                            iterations,
                            method: SmoothingMethod::Laplacian { relaxation },
                            boundary: SmoothingConstraint::Free,
                            non_manifold: SmoothingConstraint::Free,
                            orientation_conflict: SmoothingConstraint::Free,
                            degenerate: SmoothingConstraint::Free,
                            ..MeshSmoothingOptions::default()
                        },
                    )
                    .unwrap();
                    let expected = reference(&source, iterations, relaxation);
                    assert_eq!(
                        result.mesh.vertices(),
                        expected,
                        "{name}, {iterations}, {relaxation}, reordered={reordered}"
                    );
                    assert_eq!(result.mesh.triangles(), source.triangles());
                    assert_eq!(result.report.completed_passes, iterations);
                    assert_eq!(result.report.completed_iterations, iterations);
                    assert!(!result.report.converged);
                }
            }
        }
    }
}

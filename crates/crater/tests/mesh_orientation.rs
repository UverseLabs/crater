use crater::{
    Mesh, MeshAttributes, NonManifoldEdgePolicy, OrientationError, OrientationOptions,
    PositiveOrientationStatus, orient_mesh, primitives, reverse_winding,
};

#[test]
fn reverse_winding_preserves_attributes_materials_and_source_face_order() {
    let mesh = attributed_quad();
    let reversed = reverse_winding(&mesh).unwrap();

    assert_eq!(reversed.vertices(), mesh.vertices());
    assert_eq!(reversed.attributes(), mesh.attributes());
    assert_eq!(reversed.triangle_materials(), mesh.triangle_materials());
    assert_eq!(reversed.triangles(), &[[0, 2, 1], [0, 3, 2]]);
    assert_eq!(reversed.reversed_winding().unwrap(), mesh);
}

#[test]
fn scrambled_closed_cube_is_restored_outward_with_face_provenance() {
    let expected = primitives::cube(2.0).unwrap();
    let mut triangles = expected.triangles().to_vec();
    let scrambled = [1_usize, 4, 9];
    for &triangle in &scrambled {
        triangles[triangle].swap(1, 2);
    }
    let input = Mesh::new(expected.vertices().to_vec(), triangles).unwrap();

    let result = orient_mesh(&input, OrientationOptions::default()).unwrap();

    assert_eq!(result.mesh, expected);
    assert!(result.mesh.topology_report().is_closed_manifold());
    assert!(result.mesh.topology_report().signed_volume > 0.0);
    assert_eq!(result.report.region_count, 1);
    assert_eq!(result.report.flipped_triangles, [1, 4, 9]);
    assert_eq!(result.report.regions[0].flipped_triangle_count, 3);
    assert!(result.report.regions[0].is_valid_closed_component());
    assert!(result.report.is_consistently_oriented());
    for (triangle, provenance) in result.report.provenance.iter().enumerate() {
        assert_eq!(provenance.source_triangle, triangle as u32);
        assert_eq!(provenance.region, 0);
        assert_eq!(provenance.flipped, scrambled.contains(&triangle));
    }
}

#[test]
fn inward_closed_components_are_independently_made_positive() {
    let left = primitives::cube(2.0).unwrap();
    let right = left
        .transformed(crater::Mat4::from_translation(
            crater::Vec3::X * 4.0,
        ))
        .unwrap();
    let expected = concatenate(&left, &right);
    let input = reverse_winding(&expected).unwrap();

    let result = input.oriented(OrientationOptions::default()).unwrap();

    assert_eq!(result.mesh, expected);
    assert_eq!(result.report.region_count, 2);
    assert_eq!(result.report.flipped_triangles.len(), 24);
    assert!(result.report.regions.iter().all(|region| {
        region.positive_orientation == PositiveOrientationStatus::Flipped
            && region.signed_volume_after > 0.0
            && region.is_valid_closed_component()
    }));
}

#[test]
fn positive_orientation_can_be_disabled_for_an_inward_closed_component() {
    let outward = primitives::cube(2.0).unwrap();
    let inward = reverse_winding(&outward).unwrap();
    let result = orient_mesh(
        &inward,
        OrientationOptions {
            ensure_positive_volume: false,
            ..OrientationOptions::default()
        },
    )
    .unwrap();

    assert_eq!(result.mesh, inward);
    assert!(result.mesh.topology_report().signed_volume < 0.0);
    assert_eq!(
        result.report.regions[0].positive_orientation,
        PositiveOrientationStatus::NotRequested
    );
    assert!(result.report.flipped_triangles.is_empty());
}

#[test]
fn open_input_is_oriented_but_never_guessed_to_be_outward() {
    let input = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 3, 2]],
    )
    .unwrap();

    let result = orient_mesh(&input, OrientationOptions::default()).unwrap();

    assert_eq!(result.mesh.triangles(), &[[0, 1, 2], [0, 2, 3]]);
    assert_eq!(result.report.flipped_triangles, [1]);
    assert!(result.report.input_is_open());
    assert_eq!(result.report.boundary_edges.len(), 4);
    assert_eq!(result.report.regions[0].boundary_edge_count, 4);
    assert_eq!(
        result.report.regions[0].positive_orientation,
        PositiveOrientationStatus::SkippedOpen
    );
    assert_eq!(result.mesh.topology_report().orientation_conflicts, 0);
}

#[test]
fn non_orientable_strip_reports_conflicts_without_losing_faces() {
    // Three triangulated strip segments. The final cross-section identifies
    // top with bottom, introducing the odd orientation-parity cycle of a
    // Moebius band while leaving the long sides open.
    let input = Mesh::new(
        vec![
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [-0.5, 1.0, 0.0],
            [-0.5, 2.0, 0.0],
            [0.5, 2.0, 0.0],
        ],
        vec![
            [0, 1, 2],
            [1, 3, 2],
            [2, 3, 4],
            [3, 5, 4],
            [4, 5, 1],
            [5, 0, 1],
        ],
    )
    .unwrap();
    let result = orient_mesh(&input, OrientationOptions::default()).unwrap();

    assert_eq!(result.mesh.triangle_count(), input.triangle_count());
    assert_eq!(result.report.provenance.len(), input.triangle_count());
    assert_eq!(result.report.region_count, 1);
    assert!(result.report.input_is_open());
    assert!(!result.report.orientation_conflicts.is_empty());
    assert!(!result.report.is_consistently_oriented());
    assert_eq!(
        result.report.regions[0].constraint_conflict_count,
        result.report.orientation_conflicts.len()
    );
    assert_eq!(
        result.report.regions[0].positive_orientation,
        PositiveOrientationStatus::SkippedNonOrientable
    );
    assert!(result.report.provenance.iter().all(|entry| {
        let [a, b, c] = input.triangles()[entry.source_triangle as usize];
        result.mesh.triangles()[entry.source_triangle as usize]
            == if entry.flipped { [a, c, b] } else { [a, b, c] }
    }));
}

#[test]
fn non_manifold_edges_are_deterministic_barriers_without_face_loss() {
    let input = non_manifold_fan();
    let source_triangles = input.triangles().to_vec();

    let result = orient_mesh(&input, OrientationOptions::default()).unwrap();

    assert_eq!(result.mesh.triangle_count(), input.triangle_count());
    assert_eq!(result.mesh.triangles(), source_triangles);
    assert!(result.report.input_is_non_manifold());
    assert_eq!(result.report.region_count, 3);
    assert_eq!(result.report.blocked_non_manifold_edges.len(), 1);
    assert_eq!(result.report.blocked_non_manifold_edges[0].vertices, [0, 1]);
    assert_eq!(
        result.report.blocked_non_manifold_edges[0].incident_triangles,
        [0, 1, 2]
    );
    assert_eq!(result.report.provenance.len(), input.triangle_count());
    assert!(
        result
            .report
            .regions
            .iter()
            .all(|region| region.blocked_non_manifold_edge_count == 1)
    );
}

#[test]
fn reject_policy_returns_exact_non_manifold_provenance() {
    let input = non_manifold_fan();
    let error = orient_mesh(
        &input,
        OrientationOptions {
            non_manifold_edges: NonManifoldEdgePolicy::Reject,
            ensure_positive_volume: true,
        },
    )
    .unwrap_err();

    let OrientationError::NonManifoldEdges { edges } = error else {
        panic!("expected non-manifold rejection");
    };
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].vertices, [0, 1]);
    assert_eq!(edges[0].incident_triangles, [0, 1, 2]);
}

#[test]
fn no_op_orientation_reuses_the_immutable_mesh_and_preserves_all_channels() {
    let input = attributed_quad();
    let result = orient_mesh(
        &input,
        OrientationOptions {
            ensure_positive_volume: false,
            ..OrientationOptions::default()
        },
    )
    .unwrap();

    assert_eq!(result.mesh.fingerprint(), input.fingerprint());
    assert_eq!(result.mesh.attributes(), input.attributes());
    assert_eq!(result.mesh.triangle_materials(), input.triangle_materials());
    assert!(result.report.flipped_triangles.is_empty());
}

#[test]
fn degenerate_faces_and_edges_are_preserved_and_reported() {
    let input = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 0, 1], [0, 1, 2]],
    )
    .unwrap();
    let result = orient_mesh(&input, OrientationOptions::default()).unwrap();

    assert_eq!(result.mesh.triangle_count(), 2);
    assert_eq!(result.report.degenerate_triangles, [0]);
    assert!(!result.report.blocked_degenerate_edges.is_empty());
    assert!(result.report.provenance.iter().all(|entry| {
        result.mesh.triangles()[entry.source_triangle as usize]
            == if entry.flipped {
                let [a, b, c] = input.triangles()[entry.source_triangle as usize];
                [a, c, b]
            } else {
                input.triangles()[entry.source_triangle as usize]
            }
    }));
}

fn attributed_quad() -> Mesh {
    Mesh::new_with_attributes(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
        MeshAttributes {
            normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
            tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; 4]),
            tex_coords_0: Some(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
            colors_0: Some(vec![[1.0, 0.5, 0.25, 1.0]; 4]),
        },
        Some(vec![7, 9]),
    )
    .unwrap()
}

fn non_manifold_fan() -> Mesh {
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap()
}

fn concatenate(a: &Mesh, b: &Mesh) -> Mesh {
    let mut vertices = a.vertices().to_vec();
    let offset = vertices.len() as u32;
    vertices.extend_from_slice(b.vertices());
    let mut triangles = a.triangles().to_vec();
    triangles.extend(
        b.triangles()
            .iter()
            .map(|&[a, b, c]| [a + offset, b + offset, c + offset]),
    );
    Mesh::new(vertices, triangles).unwrap()
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "manual release-mode 11-sample orientation A/B benchmark"]
fn benchmark_csr_orientation_against_straightforward_flood_fill() {
    use std::collections::{HashMap, VecDeque};
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    let source = primitives::deformed_sphere(1.0, 1_024, 512).unwrap();
    let mut triangles = source.triangles().to_vec();
    for (triangle, indices) in triangles.iter_mut().enumerate() {
        if triangle.wrapping_mul(2_654_435_761) % 11 == 0 {
            indices.swap(1, 2);
        }
    }
    let mesh = Mesh::new(source.vertices().to_vec(), triangles).unwrap();
    let options = OrientationOptions {
        ensure_positive_volume: false,
        ..OrientationOptions::default()
    };
    let expected = reference_orient(&mesh);
    let actual = orient_mesh(&mesh, options).unwrap();
    assert_eq!(actual.mesh.triangles(), expected);

    let mut control = Vec::with_capacity(11);
    let mut candidate = Vec::with_capacity(11);
    for sample in 0..11 {
        if sample & 1 == 0 {
            control.push(measure(|| {
                black_box(reference_orient(&mesh));
            }));
            candidate.push(measure(|| {
                black_box(orient_mesh(&mesh, options).unwrap());
            }));
        } else {
            candidate.push(measure(|| {
                black_box(orient_mesh(&mesh, options).unwrap());
            }));
            control.push(measure(|| {
                black_box(reference_orient(&mesh));
            }));
        }
    }
    let control = distribution(&mut control);
    let candidate = distribution(&mut candidate);
    eprintln!(
        "orientation A/B: triangles={} flood-fill median/p95/p99/MAD={:.3}/{:.3}/{:.3}/{:.3} ms CSR median/p95/p99/MAD={:.3}/{:.3}/{:.3}/{:.3} ms median-speedup={:.2}x",
        mesh.triangle_count(),
        milliseconds(control.median),
        milliseconds(control.p95),
        milliseconds(control.p99),
        milliseconds(control.mad),
        milliseconds(candidate.median),
        milliseconds(candidate.p95),
        milliseconds(candidate.p99),
        milliseconds(candidate.mad),
        control.median.as_secs_f64() / candidate.median.as_secs_f64(),
    );
    assert!(candidate.median < control.median);

    fn reference_orient(mesh: &Mesh) -> Vec<[u32; 3]> {
        let mut edges: HashMap<(u32, u32), Vec<(u32, bool)>> = HashMap::new();
        for (triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
            for (from, to) in [(a, b), (b, c), (c, a)] {
                if from != to {
                    edges
                        .entry((from.min(to), from.max(to)))
                        .or_default()
                        .push((triangle as u32, from < to));
                }
            }
        }
        let mut adjacency = vec![Vec::new(); mesh.triangle_count()];
        for incident in edges.values().filter(|incident| incident.len() == 2) {
            let relation = incident[0].1 == incident[1].1;
            adjacency[incident[0].0 as usize].push((incident[1].0, relation));
            adjacency[incident[1].0 as usize].push((incident[0].0, relation));
        }
        let mut visited = vec![false; mesh.triangle_count()];
        let mut flips = vec![false; mesh.triangle_count()];
        for start in 0..mesh.triangle_count() {
            if visited[start] {
                continue;
            }
            visited[start] = true;
            let mut pending = VecDeque::from([start as u32]);
            while let Some(triangle) = pending.pop_front() {
                for &(neighbor, relation) in &adjacency[triangle as usize] {
                    if !visited[neighbor as usize] {
                        visited[neighbor as usize] = true;
                        flips[neighbor as usize] = flips[triangle as usize] ^ relation;
                        pending.push_back(neighbor);
                    }
                }
            }
        }
        mesh.triangles()
            .iter()
            .zip(flips)
            .map(|(&[a, b, c], flip)| if flip { [a, c, b] } else { [a, b, c] })
            .collect()
    }

    fn measure(mut operation: impl FnMut()) -> Duration {
        let start = Instant::now();
        operation();
        start.elapsed()
    }

    #[derive(Clone, Copy)]
    struct Distribution {
        median: Duration,
        p95: Duration,
        p99: Duration,
        mad: Duration,
    }

    fn distribution(samples: &mut [Duration]) -> Distribution {
        samples.sort_unstable();
        let median = samples[samples.len() / 2];
        let percentile = |percent: usize| {
            let rank = samples.len().saturating_mul(percent).div_ceil(100);
            samples[rank.saturating_sub(1).min(samples.len() - 1)]
        };
        let mut deviations = samples
            .iter()
            .map(|&sample| sample.abs_diff(median))
            .collect::<Vec<_>>();
        deviations.sort_unstable();
        Distribution {
            median,
            p95: percentile(95),
            p99: percentile(99),
            mad: deviations[deviations.len() / 2],
        }
    }

    fn milliseconds(duration: Duration) -> f64 {
        duration.as_secs_f64() * 1_000.0
    }
}

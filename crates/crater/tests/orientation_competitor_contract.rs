//! Independent fixtures for distinct single-shell and positive-component contracts.
//! These tests execute PhotonMesh only; they do not certify or execute Trueform.
//! The admission helper is deliberately test-only and limited to supplied known
//! convex, outward reference fixtures. It is not a general self-intersection test.

use std::collections::{BTreeMap, VecDeque};

use crater::{Mesh, NonManifoldEdgePolicy, OrientationOptions, orient_mesh};

type Point = [f32; 3];
type Face = [u32; 3];
type Edges = BTreeMap<(u32, u32), Vec<(usize, bool)>>;

fn sub(a: Point, b: Point) -> [f64; 3] {
    std::array::from_fn(|i| f64::from(a[i]) - f64::from(b[i]))
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn edges(faces: &[Face]) -> Edges {
    let mut result = Edges::new();
    for (id, &[a, b, c]) in faces.iter().enumerate() {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            result
                .entry((u.min(v), u.max(v)))
                .or_default()
                .push((id, u < v));
        }
    }
    result
}

fn signed_volume(points: &[Point], faces: &[Face]) -> f64 {
    faces
        .iter()
        .map(|&[a, b, c]| {
            let a = points[a as usize].map(f64::from);
            let b = points[b as usize].map(f64::from);
            let c = points[c as usize].map(f64::from);
            dot(a, cross(b, c)) / 6.0
        })
        .sum()
}

/// Reusable fixture admission checks, before constructing/timing an operation.
/// Call on the known outward reference, then scramble only face order, cyclic
/// starts and winding. Supporting-plane checks restrict this suite to convex
/// fixtures; they do not purport to admit arbitrary production meshes.
fn admit_reference(points: &[Point], faces: &[Face]) -> Result<(), &'static str> {
    if points.is_empty() || faces.is_empty() {
        return Err("empty");
    }
    if points.iter().flatten().any(|v| !v.is_finite()) {
        return Err("non-finite");
    }
    for &[a, b, c] in faces {
        if [a, b, c].iter().any(|&v| v as usize >= points.len()) {
            return Err("index");
        }
        let normal = cross(
            sub(points[b as usize], points[a as usize]),
            sub(points[c as usize], points[a as usize]),
        );
        if dot(normal, normal) == 0.0 {
            return Err("degenerate");
        }
    }
    let incidence = edges(faces);
    if incidence.values().any(|uses| uses.len() != 2) {
        return Err("edge-incidence");
    }
    let mut adjacency = vec![Vec::new(); faces.len()];
    for uses in incidence.values() {
        adjacency[uses[0].0].push(uses[1].0);
        adjacency[uses[1].0].push(uses[0].0);
    }
    let mut seen = vec![false; faces.len()];
    seen[0] = true;
    let mut queue = VecDeque::from([0]);
    while let Some(face) = queue.pop_front() {
        for &neighbor in &adjacency[face] {
            if !seen[neighbor] {
                seen[neighbor] = true;
                queue.push_back(neighbor);
            }
        }
    }
    if seen.contains(&false) {
        return Err("disconnected");
    }
    if incidence.values().any(|uses| uses[0].1 == uses[1].1) {
        return Err("reference-winding");
    }
    // Fixed fixtures use exact binary coordinates with volumes far above zero.
    // This bound is intentionally fixture-specific, not a scale-free predicate.
    if signed_volume(points, faces) <= 1.0e-6 {
        return Err("volume");
    }
    for &[a, b, c] in faces {
        let normal = cross(
            sub(points[b as usize], points[a as usize]),
            sub(points[c as usize], points[a as usize]),
        );
        if points
            .iter()
            .any(|&p| dot(normal, sub(p, points[a as usize])) > 0.0)
        {
            return Err("non-convex-reference");
        }
    }
    Ok(())
}

fn tetrahedron() -> (Vec<Point>, Vec<Face>) {
    (
        vec![
            [-0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    )
}

fn cube() -> (Vec<Point>, Vec<Face>) {
    (
        vec![
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
    )
}

fn certify_variants(points: Vec<Point>, reference: Vec<Face>, volume: f64) {
    admit_reference(&points, &reference).unwrap();
    assert!((signed_volume(&points, &reference) - volume).abs() < 1.0e-12);
    // Identity, reversal, and nontrivial coprime permutations of source faces.
    for permutation in 0..3 {
        for start in 0..3 {
            for flip_pattern in 0..4 {
                let mut expected = Vec::new();
                let mut input_faces = Vec::new();
                for slot in 0..reference.len() {
                    let source = match permutation {
                        0 => slot,
                        1 => reference.len() - 1 - slot,
                        _ => (slot * 5 + 1) % reference.len(),
                    };
                    let mut face = reference[source];
                    face.rotate_left((slot + start) % 3);
                    expected.push(face);
                    let flip = match flip_pattern {
                        0 => false,
                        1 => true,
                        2 => slot % 2 == 0,
                        _ => (slot * 7 + 3) % 5 < 2,
                    };
                    if flip {
                        face.swap(1, 2);
                    }
                    input_faces.push(face);
                }
                let input = Mesh::new(points.clone(), input_faces.clone()).unwrap();
                let result = orient_mesh(
                    &input,
                    OrientationOptions {
                        non_manifold_edges: NonManifoldEdgePolicy::Reject,
                        ensure_positive_volume: true,
                    },
                )
                .unwrap();
                let output_points = result.mesh.vertices().to_vec();
                assert_eq!(output_points.len(), points.len());
                for (actual, original) in output_points.iter().zip(&points) {
                    assert_eq!(actual.map(f32::to_bits), original.map(f32::to_bits));
                }
                assert_eq!(
                    result.mesh.triangles(),
                    expected.as_slice(),
                    "permutation={permutation}, start={start}, flips={flip_pattern}"
                );
                for (actual, original) in result.mesh.triangles().iter().zip(&input_faces) {
                    let mut a = *actual;
                    let mut b = *original;
                    a.sort_unstable();
                    b.sort_unstable();
                    assert_eq!(a, b, "source-face membership changed");
                    assert_eq!(actual[0], original[0], "source cyclic start changed");
                }
                // Independent edge-direction, connectedness, and volume checks.
                admit_reference(&output_points, result.mesh.triangles()).unwrap();
                assert!(
                    (signed_volume(&output_points, result.mesh.triangles()) - volume).abs()
                        < 1.0e-12
                );
                assert_eq!(input.triangles(), input_faces.as_slice(), "input mutated");
            }
        }
    }
}

#[test]
fn known_outward_tetrahedron_contract() {
    let (points, faces) = tetrahedron();
    certify_variants(points, faces, 1.0 / 6.0);
}

#[test]
fn known_outward_cube_contract() {
    let (points, faces) = cube();
    certify_variants(points, faces, 8.0);
}

#[test]
fn unsupported_fixture_domains_are_rejected_before_operation() {
    let (points, faces) = tetrahedron();
    assert_eq!(admit_reference(&points, &faces[..3]), Err("edge-incidence"));

    let mut duplicate_face = faces.clone();
    duplicate_face.push(faces[0]);
    assert_eq!(
        admit_reference(&points, &duplicate_face),
        Err("edge-incidence")
    );

    let mut degenerate = faces.clone();
    degenerate[0] = [0, 0, 1];
    assert_eq!(admit_reference(&points, &degenerate), Err("degenerate"));

    let mut disconnected_points = points.clone();
    disconnected_points.extend(points.iter().map(|&[x, y, z]| [x + 4.0, y, z]));
    let mut disconnected_faces = faces.clone();
    disconnected_faces.extend(faces.iter().map(|&[a, b, c]| [a + 4, c + 4, b + 4]));
    assert_eq!(
        admit_reference(&disconnected_points, &disconnected_faces),
        Err("disconnected")
    );

    let flat = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    assert_eq!(admit_reference(&flat, &faces), Err("volume"));

    let mut nonfinite = points.clone();
    nonfinite[0][0] = f32::NAN;
    assert_eq!(admit_reference(&nonfinite, &faces), Err("non-finite"));
}

// Separate operation: every input component is already consistently wound.
// Nested components become independently positive, not negative cavity shells.
struct PositiveShellFixture {
    points: Vec<Point>,
    faces: Vec<Face>,
    volume: f64,
}

fn positive_shell_fixture(
    (points, faces): (Vec<Point>, Vec<Face>),
    scale: f32,
    translation: Point,
    volume: f64,
) -> PositiveShellFixture {
    let points: Vec<Point> = points
        .into_iter()
        .map(|point| {
            std::array::from_fn(|axis| {
                let scaled = point[axis] * scale;
                // Preserve the tetrahedron fixture's stored negative zero.
                if translation[axis] == 0.0 {
                    scaled
                } else {
                    scaled + translation[axis]
                }
            })
        })
        .collect();
    // Admit each known convex shell before concatenation. The existing
    // admission helper deliberately continues to reject disconnected input.
    admit_reference(&points, &faces).unwrap();
    assert!((signed_volume(&points, &faces) - volume).abs() < 1.0e-12);
    PositiveShellFixture {
        points,
        faces,
        volume,
    }
}

fn certify_positive_components(name: &str, shells: Vec<PositiveShellFixture>) -> [usize; 3] {
    let mut points = Vec::new();
    let mut outward_faces = Vec::new();
    let mut outward_components = Vec::new();
    let mut point_offsets = Vec::new();
    for (component, shell) in shells.iter().enumerate() {
        let offset = points.len() as u32;
        point_offsets.push(offset);
        points.extend_from_slice(&shell.points);
        outward_faces.extend(shell.faces.iter().map(|face| face.map(|v| v + offset)));
        outward_components.extend(std::iter::repeat_n(component, shell.faces.len()));
    }
    if shells.len() > 1 {
        // Retaining this rejection guards the old single-shell contract.
        assert_eq!(
            admit_reference(&points, &outward_faces),
            Err("disconnected")
        );
    }
    let expected_position_bits: Vec<_> = points.iter().map(|p| p.map(f32::to_bits)).collect();
    // Cases, checked components, flipped components.
    let mut checked = [0; 3];
    for signs in 0..(1_usize << shells.len()) {
        for permutation in 0..3 {
            for start in 0..3 {
                let context =
                    format!("{name}, signs={signs}, permutation={permutation}, start={start}");
                let mut expected_faces = Vec::new();
                let mut input_faces = Vec::new();
                let mut source_components = Vec::new();
                let mut first_sources = vec![usize::MAX; shells.len()];
                for slot in 0..outward_faces.len() {
                    let source = match permutation {
                        0 => slot,
                        1 => outward_faces.len() - 1 - slot,
                        // Five is coprime to the fixture face counts 4/12/16/24/28.
                        _ => (slot * 5 + 1) % outward_faces.len(),
                    };
                    let component = outward_components[source];
                    source_components.push(component);
                    first_sources[component] = first_sources[component].min(slot);
                    let mut face = outward_faces[source];
                    face.rotate_left((slot + start) % 3);
                    expected_faces.push(face);
                    if signs & (1 << component) != 0 {
                        face.swap(1, 2);
                    }
                    input_faces.push(face);
                }
                // Every input shell is already consistently wound. This case
                // family never asks a competitor to repair mixed face signs.
                assert!(
                    edges(&input_faces)
                        .values()
                        .all(|uses| uses.len() == 2 && uses[0].1 != uses[1].1)
                );
                let mut component_order: Vec<_> = (0..shells.len()).collect();
                component_order.sort_unstable_by_key(|&component| first_sources[component]);
                let mut component_regions = vec![0; shells.len()];
                for (region, &component) in component_order.iter().enumerate() {
                    component_regions[component] = region as u32;
                }
                let expected_flips: Vec<u32> = source_components
                    .iter()
                    .enumerate()
                    .filter_map(|(source, &component)| {
                        (signs & (1 << component) != 0).then_some(source as u32)
                    })
                    .collect();
                let input = Mesh::new(points.clone(), input_faces.clone()).unwrap();
                let result = orient_mesh(
                    &input,
                    OrientationOptions {
                        non_manifold_edges: NonManifoldEdgePolicy::Reject,
                        ensure_positive_volume: true,
                    },
                )
                .unwrap();
                assert_eq!(
                    result
                        .mesh
                        .vertices()
                        .iter()
                        .map(|p| p.map(f32::to_bits))
                        .collect::<Vec<_>>(),
                    expected_position_bits,
                    "position bits changed: {context}"
                );
                assert_eq!(
                    result.mesh.triangles(),
                    expected_faces.as_slice(),
                    "{context}"
                );
                let report = &result.report;
                assert_eq!(report.triangle_count, input_faces.len(), "{context}");
                assert_eq!(report.region_count, shells.len(), "{context}");
                assert_eq!(report.regions.len(), shells.len(), "{context}");
                assert_eq!(report.provenance.len(), input_faces.len(), "{context}");
                assert_eq!(report.flipped_triangles, expected_flips, "{context}");
                assert!(report.boundary_edges.is_empty(), "{context}");
                assert!(report.blocked_non_manifold_edges.is_empty(), "{context}");
                assert!(report.blocked_degenerate_edges.is_empty(), "{context}");
                assert!(report.orientation_conflicts.is_empty(), "{context}");
                assert!(report.degenerate_triangles.is_empty(), "{context}");
                assert!(!report.input_is_open(), "{context}");
                assert!(!report.input_is_non_manifold(), "{context}");
                assert!(report.is_consistently_oriented(), "{context}");
                for (source, provenance) in report.provenance.iter().enumerate() {
                    let component = source_components[source];
                    assert_eq!(provenance.source_triangle, source as u32, "{context}");
                    assert_eq!(provenance.region, component_regions[component], "{context}");
                    assert_eq!(
                        provenance.flipped,
                        signs & (1 << component) != 0,
                        "{context}"
                    );
                    assert_eq!(
                        result.mesh.triangles()[source][0],
                        input_faces[source][0],
                        "{context}"
                    );
                }
                for (region_index, &component) in component_order.iter().enumerate() {
                    let region = &report.regions[region_index];
                    let shell = &shells[component];
                    let negative = signs & (1 << component) != 0;
                    let expected_before = if negative {
                        -shell.volume
                    } else {
                        shell.volume
                    };
                    let tolerance = 1.0e-12 * shell.volume.max(1.0);
                    assert_eq!(region.region, region_index as u32, "{context}");
                    assert_eq!(
                        region.first_source_triangle, first_sources[component] as u32,
                        "{context}"
                    );
                    assert_eq!(region.triangle_count, shell.faces.len(), "{context}");
                    assert_eq!(
                        region.flipped_triangle_count,
                        if negative { shell.faces.len() } else { 0 },
                        "{context}"
                    );
                    assert_eq!(region.boundary_edge_count, 0, "{context}");
                    assert_eq!(region.blocked_non_manifold_edge_count, 0, "{context}");
                    assert_eq!(region.blocked_degenerate_edge_count, 0, "{context}");
                    assert_eq!(region.degenerate_triangle_count, 0, "{context}");
                    assert_eq!(region.constraint_conflict_count, 0, "{context}");
                    assert!(region.is_valid_closed_component(), "{context}");
                    assert!(
                        (region.signed_volume_before - expected_before).abs() < tolerance,
                        "{context}"
                    );
                    assert_eq!(
                        region.signed_volume_before.to_bits(),
                        region.signed_volume_consistent.to_bits(),
                        "{context}"
                    );
                    assert!(
                        (region.signed_volume_after - shell.volume).abs() < tolerance,
                        "{context}"
                    );
                    assert_eq!(
                        region.positive_orientation,
                        if negative {
                            crater::PositiveOrientationStatus::Flipped
                        } else {
                            crater::PositiveOrientationStatus::AlreadyPositive
                        },
                        "{context}"
                    );
                    let local_faces: Vec<Face> = result
                        .mesh
                        .triangles()
                        .iter()
                        .zip(&source_components)
                        .filter_map(|(face, &owner)| {
                            if owner == component {
                                Some(face.map(|v| v - point_offsets[component]))
                            } else {
                                None
                            }
                        })
                        .collect();
                    admit_reference(&shell.points, &local_faces).unwrap();
                    assert!(
                        (signed_volume(&shell.points, &local_faces) - shell.volume).abs()
                            < tolerance,
                        "{context}"
                    );
                    checked[1] += 1;
                    checked[2] += usize::from(negative);
                }
                assert!(
                    (signed_volume(result.mesh.vertices(), result.mesh.triangles())
                        - shells.iter().map(|s| s.volume).sum::<f64>())
                    .abs()
                        < 1.0e-10,
                    "{context}"
                );
                assert_eq!(
                    input.triangles(),
                    input_faces.as_slice(),
                    "input faces changed: {context}"
                );
                assert_eq!(
                    input
                        .vertices()
                        .iter()
                        .map(|p| p.map(f32::to_bits))
                        .collect::<Vec<_>>(),
                    expected_position_bits,
                    "input positions changed: {context}"
                );
                checked[0] += 1;
            }
        }
    }
    checked
}

#[test]
fn independent_closed_component_signs_preserve_exact_faces_and_provenance() {
    let fixtures = [
        (
            "tetrahedron",
            vec![positive_shell_fixture(
                tetrahedron(),
                1.0,
                [0.0; 3],
                1.0 / 6.0,
            )],
        ),
        (
            "cube",
            vec![positive_shell_fixture(cube(), 1.0, [0.0; 3], 8.0)],
        ),
        (
            "disjoint-tetrahedron-cube-unequal-volumes",
            vec![
                positive_shell_fixture(tetrahedron(), 1.0, [-4.0, 0.0, 0.0], 1.0 / 6.0),
                positive_shell_fixture(cube(), 1.0, [4.0, 0.0, 0.0], 8.0),
            ],
        ),
        (
            "disjoint-cubes-unequal-volumes",
            vec![
                positive_shell_fixture(cube(), 0.5, [-4.0, 0.0, 0.0], 1.0),
                positive_shell_fixture(cube(), 1.0, [4.0, 0.0, 0.0], 8.0),
            ],
        ),
        (
            "nested-independent-cubes-positive-per-component",
            vec![
                positive_shell_fixture(cube(), 2.0, [0.0; 3], 64.0),
                positive_shell_fixture(cube(), 0.5, [0.0; 3], 1.0),
            ],
        ),
        (
            "three-disjoint-components-unequal-volumes",
            vec![
                positive_shell_fixture(tetrahedron(), 0.5, [-6.0, 0.0, 0.0], 1.0 / 48.0),
                positive_shell_fixture(cube(), 0.5, [0.0; 3], 1.0),
                positive_shell_fixture(cube(), 1.0, [6.0, 0.0, 0.0], 8.0),
            ],
        ),
    ];
    let mut checked = [0; 3];
    for (name, shells) in fixtures {
        let counts = certify_positive_components(name, shells);
        for (total, count) in checked.iter_mut().zip(counts) {
            *total += count;
        }
    }
    assert_eq!(checked, [216, 468, 234]);
}

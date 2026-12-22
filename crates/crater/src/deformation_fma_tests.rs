//! Test-only child module of deformation.rs; no timing or benchmark tests.
//! Direct target-feature calls
//! are x86_64-only and require runtime detection of BOTH AVX and FMA.
//! Bit comparisons are scalar-versus-dispatch on one host, not a claim of
//! cross-architecture frozen bits. Reference roles/residual run on every host.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

struct Fixture {
    mesh: Mesh,
    handles: Vec<DeformationHandle>,
    free: Option<Vec<u32>>,
    options: MeshDeformationOptions,
}

impl Fixture {
    fn constraints(&self) -> DeformationConstraints<'_> {
        DeformationConstraints {
            handles: &self.handles,
            free_vertices: self.free.as_deref(),
        }
    }
}

fn options(weighting: DeformationWeighting) -> MeshDeformationOptions {
    MeshDeformationOptions {
        weighting,
        maximum_iterations: 4096,
        relative_tolerance: 1.0e-12,
        absolute_tolerance: 0.0,
        ..MeshDeformationOptions::default()
    }
}

fn grid(
    cells: usize,
    source_scale: f32,
    weighting: DeformationWeighting,
    fixed_row: bool,
) -> Fixture {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    let mut handles = Vec::new();
    let mut free = Vec::new();
    for j in 0..=cells {
        for i in 0..=cells {
            let x = -1.0 + 2.0 * i as f32 / cells as f32;
            let y = -1.0 + 2.0 * j as f32 / cells as f32;
            let point = [
                x * source_scale,
                y * source_scale,
                x * y * source_scale / 8.0,
            ];
            let vertex = vertices.len() as u32;
            vertices.push(point);
            let interior_handle = i == j && [cells / 4, cells / 2, 3 * cells / 4].contains(&i);
            if i == 0 || j == 0 || i == cells || j == cells || interior_handle {
                let displacement = if interior_handle {
                    let sign = if i == cells / 2 { -1.0 } else { 1.0 };
                    [sign / 32.0, -sign / 64.0, sign / 8.0]
                } else {
                    [x * y / 32.0, (x * x - y * y) / 64.0, (x - y + x * y) / 16.0]
                };
                handles.push(DeformationHandle {
                    vertex,
                    target: std::array::from_fn(|axis| {
                        point[axis] + displacement[axis] * source_scale
                    }),
                });
            } else if !fixed_row || j != cells / 2 {
                free.push(vertex);
            }
        }
    }
    for j in 0..cells {
        for i in 0..cells {
            let a = (j * (cells + 1) + i) as u32;
            let b = a + 1;
            let c = a + cells as u32 + 1;
            triangles.push([a, b, c]);
            triangles.push([b, c + 1, c]);
        }
    }
    Fixture {
        mesh: Mesh::new(vertices, triangles).unwrap(),
        handles,
        free: fixed_row.then_some(free),
        options: options(weighting),
    }
}

fn assert_solve_bits(actual: &SolveResult, expected: &SolveResult) {
    assert_eq!(actual.displacements.len(), expected.displacements.len());
    for (a, b) in actual.displacements.iter().zip(&expected.displacements) {
        assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
    }
    assert_eq!(actual.iterations, expected.iterations);
    assert_eq!(actual.converged, expected.converged);
    assert_eq!(
        actual.initial_residual.to_bits(),
        expected.initial_residual.to_bits()
    );
    assert_eq!(
        actual.final_residual.to_bits(),
        expected.final_residual.to_bits()
    );
}

// Rebuild the distinct source graph independently: no EdgeGraph fields or
// production weighting/selection/matrix helpers are used to derive it.
fn reference_graph(fixture: &Fixture) -> Vec<Vec<(u32, f64)>> {
    let mut edges = BTreeSet::new();
    for &[a, b, c] in fixture.mesh.triangles() {
        for (a, b) in [(a, b), (b, c), (c, a)] {
            if a != b {
                edges.insert((a.min(b), a.max(b)));
            }
        }
    }
    let mut graph = vec![Vec::new(); fixture.mesh.vertex_count()];
    for (a, b) in edges {
        let weight = match fixture.options.weighting {
            DeformationWeighting::Uniform => 1.0,
            DeformationWeighting::InverseSourceEdgeLength => {
                let a = fixture.mesh.vertices()[a as usize];
                let b = fixture.mesh.vertices()[b as usize];
                let squared = (0..3)
                    .map(|axis| {
                        let delta = f64::from(a[axis]) - f64::from(b[axis]);
                        delta * delta
                    })
                    .sum::<f64>();
                assert!(squared.is_finite() && squared > 0.0);
                1.0 / squared.sqrt()
            }
        };
        graph[a as usize].push((b, weight));
        graph[b as usize].push((a, weight));
    }
    for row in &mut graph {
        row.sort_unstable_by_key(|entry| entry.0);
    }
    graph
}

// 0 fixed, 1 handle, 2 candidate/unanchored, 3 active. Traversal starts from
// caller roles and only counts an actual fixed/handle graph neighbor as anchor.
fn reference_roles(fixture: &Fixture, graph: &[Vec<(u32, f64)>]) -> Vec<u8> {
    let mut roles = vec![if fixture.free.is_none() { 2 } else { 0 }; graph.len()];
    if let Some(free) = &fixture.free {
        for &vertex in free {
            roles[vertex as usize] = 2;
        }
    }
    for handle in &fixture.handles {
        roles[handle.vertex as usize] = 1;
    }
    let mut visited = vec![false; graph.len()];
    for start in 0..graph.len() {
        if roles[start] != 2 || visited[start] {
            continue;
        }
        let mut stack = vec![start];
        let mut component = Vec::new();
        let mut anchored = false;
        visited[start] = true;
        while let Some(vertex) = stack.pop() {
            component.push(vertex);
            for &(neighbor, _) in &graph[vertex] {
                let neighbor = neighbor as usize;
                if roles[neighbor] < 2 {
                    anchored = true;
                } else if !visited[neighbor] {
                    visited[neighbor] = true;
                    stack.push(neighbor);
                }
            }
        }
        if anchored {
            for vertex in component {
                roles[vertex] = 3;
            }
        }
    }
    roles
}

fn audit_portable(
    fixture: &Fixture,
    graph: &EdgeGraph,
    selection: &Selection,
    solve: &SolveResult,
) {
    let reference = reference_graph(fixture);
    let roles = reference_roles(fixture, &reference);
    let active: Vec<_> = roles
        .iter()
        .enumerate()
        .filter_map(|(vertex, &role)| (role == 3).then_some(vertex as u32))
        .collect();
    assert_eq!(selection.active_free, active);
    assert_eq!(solve.displacements.len(), active.len());
    for (vertex, row) in reference.iter().enumerate() {
        assert_eq!(row.len(), graph.neighbors(vertex).len());
        for (&(id, weight), actual) in row.iter().zip(graph.neighbors(vertex)) {
            assert_eq!(id, actual.vertex);
            // Reference uses ordinary multiply/sum; source uses fused length
            // arithmetic. This is a numerical graph check, not a bit claim.
            assert!((actual.weight - weight).abs() <= 8.0 * f64::EPSILON * weight.abs());
        }
        let expected = match roles[vertex] {
            0 => VertexRole::Fixed,
            1 => VertexRole::Handle,
            2 => VertexRole::CandidateFree,
            3 => VertexRole::ActiveFree,
            _ => unreachable!(),
        };
        assert_eq!(selection.roles[vertex], expected);
        if roles[vertex] != 3 {
            assert_eq!(selection.active_mapping[vertex], UNMAPPED);
        }
    }
    let handles: BTreeMap<_, _> = fixture
        .handles
        .iter()
        .map(|handle| {
            let source = fixture.mesh.vertices()[handle.vertex as usize];
            let displacement: [f64; 3] = std::array::from_fn(|axis| {
                f64::from(handle.target[axis]) - f64::from(source[axis])
            });
            (handle.vertex, displacement)
        })
        .collect();
    let displacement: BTreeMap<_, _> = active
        .iter()
        .copied()
        .zip(solve.displacements.iter().copied())
        .collect();
    let at = |vertex: u32| {
        displacement
            .get(&vertex)
            .or_else(|| handles.get(&vertex))
            .copied()
            .unwrap_or([0.0; 3])
    };
    let mut fresh_residual_squared = 0.0;
    let mut flux_magnitude_squared = 0.0;
    for &vertex in &active {
        let value = at(vertex);
        let mut residual = [0.0; 3];
        let mut magnitude = [0.0; 3];
        for &(neighbor, weight) in &reference[vertex as usize] {
            let adjacent = at(neighbor);
            for axis in 0..3 {
                let flux = weight * (value[axis] - adjacent[axis]);
                residual[axis] += flux;
                magnitude[axis] += flux.abs();
            }
        }
        fresh_residual_squared += residual.iter().map(|v| v * v).sum::<f64>();
        flux_magnitude_squared += magnitude.iter().map(|v| v * v).sum::<f64>();
    }
    assert!(fresh_residual_squared.is_finite());
    assert!(
        solve
            .displacements
            .iter()
            .flatten()
            .all(|value| value.is_finite())
    );
    assert!(solve.initial_residual.is_finite() && solve.final_residual.is_finite());
    assert!(solve.iterations <= fixture.options.maximum_iterations);
    if solve.converged {
        let tolerance = fixture
            .options
            .absolute_tolerance
            .max(fixture.options.relative_tolerance * solve.initial_residual);
        let rounding = 128.0 * f64::EPSILON * flux_magnitude_squared.sqrt();
        assert!(
            fresh_residual_squared.sqrt() <= 8.0 * tolerance + rounding,
            "converged recursive residual does not match independent weighted edge flux"
        );
    }
}

fn check(fixture: &Fixture) -> (SolveResult, Selection) {
    let events =
        checked_edge_event_count(&fixture.mesh, fixture.options.maximum_edge_events).unwrap();
    let graph = EdgeGraph::build(&fixture.mesh, fixture.options, events).unwrap();
    let selection = Selection::build(&fixture.mesh, &graph, fixture.constraints()).unwrap();
    let scalar = solve_displacements_impl(
        &fixture.mesh,
        &graph,
        &selection,
        fixture.options.maximum_iterations,
        fixture.options.relative_tolerance,
        fixture.options.absolute_tolerance,
    )
    .unwrap();
    audit_portable(fixture, &graph, &selection, &scalar);
    let dispatch = solve_displacements(
        &fixture.mesh,
        &graph,
        &selection,
        fixture.options.maximum_iterations,
        fixture.options.relative_tolerance,
        fixture.options.absolute_tolerance,
    )
    .unwrap();
    assert_solve_bits(&dispatch, &scalar);
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("fma") {
        // SAFETY: both features required by the wrapper were runtime-detected;
        // all borrowed inputs were independently validated above.
        let hardware = unsafe {
            solve_displacements_fma(
                &fixture.mesh,
                &graph,
                &selection,
                fixture.options.maximum_iterations,
                fixture.options.relative_tolerance,
                fixture.options.absolute_tolerance,
            )
        }
        .unwrap();
        assert_solve_bits(&hardware, &scalar);
        audit_portable(fixture, &graph, &selection, &hardware);
    }
    (scalar, selection)
}

#[test]
fn guarded_fma_large_non_affine_grid_keeps_every_displacement_and_telemetry_bit() {
    let fixture = grid(32, 1.0, DeformationWeighting::Uniform, false);
    let (solve, selection) = check(&fixture);
    assert!(selection.active_free.len() >= 900);
    assert!(solve.converged && solve.iterations > 1);
    assert!(
        solve
            .displacements
            .windows(2)
            .any(|pair| pair[0].map(f64::to_bits) != pair[1].map(f64::to_bits))
    );
}

#[test]
fn guarded_fma_inverse_length_and_explicit_fixed_row_keep_exact_solver_bits() {
    let fixture = grid(10, 1.0, DeformationWeighting::InverseSourceEdgeLength, true);
    let (solve, selection) = check(&fixture);
    assert!(solve.converged && !selection.active_free.is_empty());
    let middle = 5 * 11 + 4;
    assert_eq!(selection.roles[middle], VertexRole::Fixed);
    assert_eq!(selection.active_mapping[middle], UNMAPPED);
}

#[test]
fn guarded_fma_irregular_disconnected_and_isolated_roles_match_independent_graph() {
    let mesh = Mesh::new(
        vec![
            [0.0, -0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 1.0, 0.25],
            [4.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [4.0, 1.0, 0.0],
            [9.0, 9.0, 9.0],
        ],
        vec![
            [0, 1, 2],
            [1, 0, 3],
            [0, 1, 4],
            [0, 2, 5],
            [0, 1, 2],
            [2, 2, 5],
            [6, 7, 8],
        ],
    )
    .unwrap();
    for weighting in [
        DeformationWeighting::Uniform,
        DeformationWeighting::InverseSourceEdgeLength,
    ] {
        let fixture = Fixture {
            mesh: mesh.clone(),
            handles: vec![
                DeformationHandle {
                    vertex: 0,
                    target: [1.0 / 32.0, 1.0 / 16.0, 1.0 / 8.0],
                },
                DeformationHandle {
                    vertex: 3,
                    target: [-1.0 / 16.0, 1.0 / 32.0, 0.875],
                },
            ],
            free: None,
            options: options(weighting),
        };
        let (solve, selection) = check(&fixture);
        assert!(solve.converged);
        assert_eq!(selection.active_free, [1, 2, 4, 5]);
        for vertex in 6..=9 {
            assert_eq!(selection.active_mapping[vertex], UNMAPPED);
        }
        // Materialization also checks hard handles and unchanged unanchored bits.
        let prepared = PreparedMeshDeformation::new(&fixture.mesh, fixture.options).unwrap();
        let result = prepared.assemble(selection, solve).unwrap();
        for handle in &fixture.handles {
            assert_eq!(
                result.mesh.vertices()[handle.vertex as usize].map(f32::to_bits),
                handle.target.map(f32::to_bits)
            );
        }
        for vertex in 6..=9 {
            assert_eq!(
                result.mesh.vertices()[vertex].map(f32::to_bits),
                fixture.mesh.vertices()[vertex].map(f32::to_bits)
            );
        }
        assert_eq!(result.report.unchanged_unanchored_vertices, 4);
    }
}

#[test]
fn guarded_fma_signed_zero_initial_residual_has_exact_zero_iteration_telemetry() {
    let fixture = Fixture {
        mesh: Mesh::new(
            vec![[0.0, -0.0, 0.0], [1.0, 0.0, -0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap(),
        handles: vec![DeformationHandle {
            vertex: 0,
            target: [-0.0, 0.0, -0.0],
        }],
        free: None,
        options: options(DeformationWeighting::Uniform),
    };
    let (solve, selection) = check(&fixture);
    assert_eq!(solve.iterations, 0);
    assert!(solve.converged);
    assert_eq!(solve.initial_residual.to_bits(), 0.0_f64.to_bits());
    assert_eq!(solve.final_residual.to_bits(), 0.0_f64.to_bits());
    assert!(
        solve
            .displacements
            .iter()
            .all(|value| value.map(f64::to_bits) == [0; 3])
    );
    let result = PreparedMeshDeformation::new(&fixture.mesh, fixture.options)
        .unwrap()
        .assemble(selection, solve)
        .unwrap();
    assert_eq!(
        result.mesh.vertices()[0].map(f32::to_bits),
        fixture.handles[0].target.map(f32::to_bits)
    );
}

#[test]
fn guarded_fma_empty_free_and_all_handle_controls_do_not_solve() {
    let mut fixture = grid(4, 1.0, DeformationWeighting::Uniform, false);
    fixture.free = Some(Vec::new());
    let (solve, selection) = check(&fixture);
    assert!(selection.active_free.is_empty() && solve.displacements.is_empty());
    assert!(solve.converged);
    assert_eq!(solve.iterations, 0);
    fixture.free = None;
    fixture.handles = fixture
        .mesh
        .vertices()
        .iter()
        .enumerate()
        .map(|(vertex, &target)| DeformationHandle {
            vertex: vertex as u32,
            target,
        })
        .collect();
    let (solve, _) = check(&fixture);
    assert!(solve.displacements.is_empty() && solve.converged);
    assert_eq!(solve.iterations, 0);
}

#[test]
fn guarded_fma_low_iteration_limit_keeps_exact_nonconvergence_telemetry() {
    let mut fixture = grid(12, 1.0, DeformationWeighting::Uniform, false);
    fixture.options.maximum_iterations = 1;
    let (solve, _) = check(&fixture);
    assert_eq!(solve.iterations, 1);
    assert!(!solve.converged);
    assert!(solve.final_residual > 0.0);
}

#[test]
fn guarded_fma_finite_subnormal_and_huge_source_scales_keep_solver_bits() {
    for source_scale in [
        f32::from_bits(1 << 9),
        f32::MIN_POSITIVE,
        2.0_f32.powi(-100),
        2.0_f32.powi(100),
        2.0_f32.powi(120),
    ] {
        for weighting in [
            DeformationWeighting::Uniform,
            DeformationWeighting::InverseSourceEdgeLength,
        ] {
            let fixture = grid(4, source_scale, weighting, false);
            assert!(
                fixture
                    .mesh
                    .vertices()
                    .iter()
                    .flatten()
                    .all(|value| value.is_finite())
            );
            assert!(
                fixture
                    .handles
                    .iter()
                    .flat_map(|handle| handle.target)
                    .all(|value| value.is_finite())
            );
            let (solve, _) = check(&fixture);
            assert!(solve.converged);
        }
    }
}

#[test]
fn guarded_fma_dispatch_boundary_preserves_exact_solver_bits() {
    for count in [255, 256, 257] {
        let mut fixture = grid(32, 1.0, DeformationWeighting::Uniform, false);
        let handles: BTreeSet<_> = fixture.handles.iter().map(|h| h.vertex).collect();
        fixture.free = Some(
            (0..fixture.mesh.vertex_count() as u32)
                .filter(|v| !handles.contains(v))
                .take(count)
                .collect(),
        );
        let (solve, selection) = check(&fixture);
        assert_eq!(selection.active_free.len(), count);
        assert!(solve.converged);
    }
}

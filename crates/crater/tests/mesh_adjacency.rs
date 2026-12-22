use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::{Duration, Instant};

use crater::{
    AdjacencyBuildStrategy, EdgeDirection, EulerValidity, Mesh, MeshAdjacency,
    NO_MANIFOLD_NEIGHBOR, primitives,
};

#[test]
fn closed_cube_has_compact_oriented_manifold_adjacency() {
    let mesh = primitives::cube(2.0).unwrap();
    let adjacency = mesh.adjacency().unwrap();

    assert_eq!(adjacency.vertex_count(), 8);
    assert_eq!(adjacency.referenced_vertex_count(), 8);
    assert_eq!(adjacency.triangle_count(), 12);
    assert_eq!(adjacency.edge_count(), 18);
    assert!(adjacency.boundary_edges().is_empty());
    assert_eq!(adjacency.boundary_path_count(), 0);
    assert_eq!(adjacency.non_manifold_edge_count(), 0);
    assert_eq!(adjacency.orientation_conflict_count(), 0);
    assert!(adjacency.non_manifold_vertices().is_empty());
    assert!((0..8).all(|vertex| adjacency.vertex_fan_count(vertex) == Some(1)));

    for triangle in 0..12 {
        assert_eq!(adjacency.triangle_edges(triangle).unwrap().len(), 3);
        for local_edge in 0..3 {
            assert_ne!(
                adjacency.triangle_manifold_neighbor(triangle, local_edge),
                None
            );
        }
    }
    let euler = adjacency.euler_characteristic();
    assert_eq!(euler.value, 2);
    assert_eq!(euler.validity, EulerValidity::ClosedManifold);
}

#[test]
fn open_quad_reports_one_oriented_boundary_loop() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap();
    let adjacency = MeshAdjacency::build(&mesh).unwrap();

    assert_eq!(adjacency.edge_count(), 5);
    assert_eq!(adjacency.boundary_edges().len(), 4);
    assert_eq!(adjacency.boundary_path_count(), 1);
    assert_eq!(adjacency.boundary_loop_count(), 1);
    let boundary = adjacency.boundary_path(0).unwrap();
    assert!(boundary.is_closed());
    assert_eq!(boundary.edges().len(), 4);
    assert_eq!(boundary.vertices().len(), 5);
    assert_eq!(boundary.vertices().first(), boundary.vertices().last());
    assert_eq!(adjacency.boundary_loops().count(), 1);

    let shared = adjacency
        .edges()
        .iter()
        .position(|edge| *edge == [0, 2])
        .unwrap() as u32;
    let fan = adjacency.edge_incidents(shared).unwrap();
    assert_eq!(fan.len(), 2);
    assert_eq!(fan.direction(0), Some(EdgeDirection::Reverse));
    assert_eq!(fan.direction(1), Some(EdgeDirection::Forward));
    assert_eq!(adjacency.triangle_manifold_neighbor(0, 2), Some(1));
    assert_eq!(adjacency.triangle_manifold_neighbor(1, 0), Some(0));

    let euler = adjacency.euler_characteristic();
    assert_eq!(euler.value, 1);
    assert_eq!(
        euler.validity,
        EulerValidity::ManifoldWithBoundary { boundary_loops: 1 }
    );
}

#[test]
fn non_manifold_edge_exposes_every_incident_triangle_and_open_trails() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap();
    let adjacency = MeshAdjacency::build(&mesh).unwrap();

    assert_eq!(adjacency.non_manifold_edge_count(), 1);
    let fans = adjacency.non_manifold_edge_fans().collect::<Vec<_>>();
    assert_eq!(fans.len(), 1);
    assert_eq!(fans[0].vertices(), [0, 1]);
    assert_eq!(fans[0].triangles(), &[0, 1, 2]);
    assert_eq!(fans[0].local_edge(0), Some(0));
    assert!(fans[0].direction(0).is_some());
    assert_eq!(adjacency.boundary_edges().len(), 6);
    assert_eq!(
        adjacency
            .boundary_paths()
            .map(|path| path.edges().len())
            .sum::<usize>(),
        6
    );
    assert!(adjacency.boundary_paths().any(|path| !path.is_closed()));
    assert_eq!(adjacency.non_manifold_vertices(), &[0, 1]);

    let euler = adjacency.euler_characteristic();
    assert!(!euler.is_valid_manifold());
    let EulerValidity::Invalid(invalidity) = euler.validity else {
        panic!("non-manifold soup must be explicitly invalid")
    };
    assert_eq!(invalidity.non_manifold_edges, 1);
    assert_eq!(invalidity.non_manifold_vertices, 2);
    assert!(invalidity.open_boundary_trails > 0);
}

#[test]
fn bow_tie_vertex_retains_two_separate_incident_fans() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 3, 4]],
    )
    .unwrap();
    let adjacency = MeshAdjacency::build(&mesh).unwrap();

    assert_eq!(adjacency.non_manifold_edge_count(), 0);
    assert_eq!(adjacency.non_manifold_vertices(), &[0]);
    assert_eq!(adjacency.vertex_fan_count(0), Some(2));
    let fans = adjacency.vertex_incident_fans(0).unwrap();
    assert_eq!(fans.len(), 2);
    assert_eq!(fans[0].vertex(), 0);
    assert_eq!(fans[0].triangles(), &[0]);
    assert_eq!(fans[1].triangles(), &[1]);
    assert_eq!(adjacency.boundary_loop_count(), 2);
    assert!(matches!(
        adjacency.euler_characteristic().validity,
        EulerValidity::Invalid(_)
    ));
}

#[test]
fn directed_conflict_is_not_exposed_as_a_manifold_neighbor() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 1, 3]],
    )
    .unwrap();
    let adjacency = MeshAdjacency::build(&mesh).unwrap();

    assert_eq!(adjacency.orientation_conflict_count(), 1);
    assert_eq!(adjacency.triangle_manifold_neighbor(0, 0), None);
    assert_eq!(adjacency.triangle_manifold_neighbor(1, 0), None);
    let EulerValidity::Invalid(invalidity) = adjacency.euler_characteristic().validity else {
        panic!("orientation conflict must be explicitly invalid")
    };
    assert_eq!(invalidity.orientation_conflicts, 1);
}

#[test]
fn degenerate_corner_and_edge_uses_are_preserved_verbatim() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [9.0, 9.0, 9.0],
        ],
        vec![[0, 0, 1], [0, 1, 2]],
    )
    .unwrap();
    let adjacency = MeshAdjacency::build(&mesh).unwrap();

    assert_eq!(adjacency.degenerate_triangle_count(), 1);
    assert_eq!(adjacency.vertex_triangles(0), Some(&[0, 0, 1][..]));
    assert_eq!(adjacency.vertex_triangles(3), Some(&[][..]));
    assert_eq!(adjacency.referenced_vertex_count(), 3);
    assert_eq!(adjacency.triangle_edges(0).unwrap().len(), 3);

    let self_edge = adjacency
        .edges()
        .iter()
        .position(|edge| *edge == [0, 0])
        .unwrap() as u32;
    let self_fan = adjacency.edge_incidents(self_edge).unwrap();
    assert_eq!(self_fan.len(), 1);
    assert_eq!(self_fan.triangle(0), Some(0));
    assert_eq!(self_fan.direction(0), Some(EdgeDirection::Degenerate));

    let euler = adjacency.euler_characteristic();
    assert_eq!(euler.vertices, 3);
    assert!(matches!(euler.validity, EulerValidity::Invalid(_)));
}

#[test]
fn sequential_parallel_and_auto_builds_are_byte_logically_deterministic() {
    let mesh = grid_mesh(144);
    let sequential =
        MeshAdjacency::build_with_strategy(&mesh, AdjacencyBuildStrategy::Sequential).unwrap();
    let parallel =
        MeshAdjacency::build_with_strategy(&mesh, AdjacencyBuildStrategy::Parallel).unwrap();
    let automatic = MeshAdjacency::build(&mesh).unwrap();

    assert_eq!(sequential, parallel);
    assert_eq!(parallel, automatic);
    assert_eq!(sequential.memory_stats(), parallel.memory_stats());
    assert_eq!(parallel.memory_stats(), automatic.memory_stats());
    let memory = automatic.memory_stats();
    assert_eq!(
        memory.logical_heap_bytes,
        memory.edge_tables_bytes
            + memory.triangle_tables_bytes
            + memory.vertex_tables_bytes
            + memory.boundary_tables_bytes
    );
    assert_eq!(
        memory.total_logical_bytes,
        memory.inline_bytes + memory.logical_heap_bytes
    );
}

#[test]
fn out_of_range_queries_are_total_and_do_not_alias_the_sentinel() {
    let adjacency = MeshAdjacency::build(&primitives::cube(1.0).unwrap()).unwrap();
    assert_eq!(adjacency.edge_vertices(u32::MAX), None);
    assert!(adjacency.edge_incidents(u32::MAX).is_none());
    assert_eq!(adjacency.triangle_edges(u32::MAX), None);
    assert_eq!(adjacency.triangle_manifold_neighbor(u32::MAX, 0), None);
    assert_eq!(adjacency.triangle_manifold_neighbor(0, 3), None);
    assert_eq!(adjacency.vertex_triangles(u32::MAX), None);
    assert_eq!(adjacency.vertex_fan_count(u32::MAX), None);
    assert_eq!(NO_MANIFOLD_NEIGHBOR, u32::MAX);
}

/// Manual optimized-vs-reference A/B. It first verifies every compact core
/// table at eleven deterministic scales, then measures eleven alternating
/// samples on the 999,698-triangle case. The BTreeMap builder is intentionally
/// direct and allocation-heavy, providing a readable semantic oracle and a
/// conservative performance baseline.
#[test]
#[ignore = "manual alternating 11-sample adjacency A/B reaches roughly one million triangles"]
fn benchmark_sorted_csr_adjacency_against_btree_reference() {
    let grid_sides = [4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 707];
    for side in grid_sides {
        let mesh = grid_mesh(side);
        let optimized = MeshAdjacency::build(&mesh).unwrap();
        let reference = ReferenceAdjacency::build(&mesh);
        reference.assert_matches(&optimized);
    }

    let mesh = grid_mesh(707);
    let expected = ReferenceAdjacency::build(&mesh);
    let actual = MeshAdjacency::build(&mesh).unwrap();
    expected.assert_matches(&actual);

    let mut control = Vec::with_capacity(11);
    let mut candidate = Vec::with_capacity(11);
    for sample in 0..11 {
        if sample & 1 == 0 {
            control.push(measure(|| ReferenceAdjacency::build(black_box(&mesh))));
            candidate.push(measure(|| MeshAdjacency::build(black_box(&mesh)).unwrap()));
        } else {
            candidate.push(measure(|| MeshAdjacency::build(black_box(&mesh)).unwrap()));
            control.push(measure(|| ReferenceAdjacency::build(black_box(&mesh))));
        }
    }
    let control = distribution(&mut control);
    let candidate = distribution(&mut candidate);
    println!(
        "adjacency A/B: triangles={} BTree median/p95/p99/MAD={:.3}/{:.3}/{:.3}/{:.3} ms sorted-CSR median/p95/p99/MAD={:.3}/{:.3}/{:.3}/{:.3} ms median-speedup={:.2}x",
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
    assert!(
        candidate.median < control.median,
        "sorted CSR build should beat the allocation-heavy reference"
    );
}

#[derive(Clone, Copy)]
struct Distribution {
    median: Duration,
    p95: Duration,
    p99: Duration,
    mad: Duration,
}

fn measure<T>(operation: impl FnOnce() -> T) -> Duration {
    let start = Instant::now();
    black_box(operation());
    start.elapsed()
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

#[derive(Debug)]
struct ReferenceEdgeUse {
    triangle: u32,
    local_edge: u8,
    direction: EdgeDirection,
}

#[derive(Debug)]
struct ReferenceAdjacency {
    edges: BTreeMap<[u32; 2], Vec<ReferenceEdgeUse>>,
    vertex_triangles: Vec<Vec<u32>>,
    triangle_edges: Vec<[u32; 3]>,
    neighbors: Vec<[u32; 3]>,
}

impl ReferenceAdjacency {
    fn build(mesh: &Mesh) -> Self {
        let mut edges = BTreeMap::<[u32; 2], Vec<ReferenceEdgeUse>>::new();
        let mut vertex_triangles = vec![Vec::new(); mesh.vertex_count()];
        for (triangle_index, &[a, b, c]) in mesh.triangles().iter().enumerate() {
            let triangle = triangle_index as u32;
            for vertex in [a, b, c] {
                vertex_triangles[vertex as usize].push(triangle);
            }
            for (local_edge, (from, to)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
                edges
                    .entry([from.min(to), from.max(to)])
                    .or_default()
                    .push(ReferenceEdgeUse {
                        triangle,
                        local_edge: local_edge as u8,
                        direction: if from < to {
                            EdgeDirection::Forward
                        } else if from > to {
                            EdgeDirection::Reverse
                        } else {
                            EdgeDirection::Degenerate
                        },
                    });
            }
        }
        for uses in edges.values_mut() {
            uses.sort_by_key(|usage| (usage.triangle, usage.local_edge));
        }
        let mut triangle_edges = vec![[0; 3]; mesh.triangle_count()];
        let mut neighbors = vec![[NO_MANIFOLD_NEIGHBOR; 3]; mesh.triangle_count()];
        for (edge_index, (&vertices, uses)) in edges.iter().enumerate() {
            for usage in uses {
                triangle_edges[usage.triangle as usize][usage.local_edge as usize] =
                    edge_index as u32;
            }
            if uses.len() == 2
                && vertices[0] != vertices[1]
                && uses[0].triangle != uses[1].triangle
                && (uses[0].direction as i8) == -(uses[1].direction as i8)
            {
                neighbors[uses[0].triangle as usize][uses[0].local_edge as usize] =
                    uses[1].triangle;
                neighbors[uses[1].triangle as usize][uses[1].local_edge as usize] =
                    uses[0].triangle;
            }
        }
        Self {
            edges,
            vertex_triangles,
            triangle_edges,
            neighbors,
        }
    }

    fn assert_matches(&self, optimized: &MeshAdjacency) {
        assert_eq!(self.edges.len(), optimized.edge_count());
        for (edge_index, (&vertices, uses)) in self.edges.iter().enumerate() {
            assert_eq!(optimized.edge_vertices(edge_index as u32), Some(vertices));
            let optimized_uses = optimized.edge_incidents(edge_index as u32).unwrap();
            assert_eq!(optimized_uses.len(), uses.len());
            for (incident, usage) in uses.iter().enumerate() {
                assert_eq!(optimized_uses.triangle(incident), Some(usage.triangle));
                assert_eq!(optimized_uses.local_edge(incident), Some(usage.local_edge));
                assert_eq!(optimized_uses.direction(incident), Some(usage.direction));
            }
        }
        for (vertex, reference_triangles) in self.vertex_triangles.iter().enumerate() {
            assert_eq!(
                optimized.vertex_triangles(vertex as u32),
                Some(reference_triangles.as_slice())
            );
        }
        for triangle in 0..self.triangle_edges.len() {
            assert_eq!(
                optimized.triangle_edges(triangle as u32),
                Some(self.triangle_edges[triangle].as_slice())
            );
            for local_edge in 0..3 {
                let neighbor = self.neighbors[triangle][local_edge];
                assert_eq!(
                    optimized.triangle_manifold_neighbor(triangle as u32, local_edge as u8),
                    (neighbor != NO_MANIFOLD_NEIGHBOR).then_some(neighbor)
                );
            }
        }
    }
}

fn grid_mesh(side: u32) -> Mesh {
    let row = side + 1;
    let mut vertices = Vec::with_capacity(row as usize * row as usize);
    for y in 0..=side {
        for x in 0..=side {
            vertices.push([x as f32, y as f32, 0.0]);
        }
    }
    let mut triangles = Vec::with_capacity(side as usize * side as usize * 2);
    for y in 0..side {
        for x in 0..side {
            let a = y * row + x;
            let b = a + 1;
            let d = (y + 1) * row + x;
            let c = d + 1;
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

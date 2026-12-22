//! Small independent graph-oracle regressions for prepared all-vertex k-rings.
//! Floyd-Warshall avoids duplicating the implementation's visited/queue/frontier logic.

use crater::{
    KRingNeighborhoods, KRingSelection, Mesh, NeighborhoodError, NeighborhoodLimits,
    NeighborhoodOptions, NeighborhoodResource, VertexNeighborhoodIndex,
};

struct Oracle {
    distances: Vec<Vec<usize>>,
    degrees: Vec<usize>,
}

impl Oracle {
    fn from_source(mesh: &Mesh) -> Self {
        let count = mesh.vertex_count();
        let mut adjacency = vec![vec![false; count]; count];
        for &[a, b, c] in mesh.triangles() {
            for (a, b) in [(a, b), (b, c), (c, a)] {
                if a != b {
                    adjacency[a as usize][b as usize] = true;
                    adjacency[b as usize][a as usize] = true;
                }
            }
        }
        let degrees = adjacency
            .iter()
            .map(|row| row.iter().filter(|&&edge| edge).count())
            .collect();
        let mut distances = vec![vec![usize::MAX; count]; count];
        for (source, row) in adjacency.iter().enumerate() {
            distances[source][source] = 0;
            for (target, &edge) in row.iter().enumerate() {
                if edge {
                    distances[source][target] = 1;
                }
            }
        }
        for intermediate in 0..count {
            let from_intermediate = distances[intermediate].clone();
            for row in &mut distances {
                let to_intermediate = row[intermediate];
                for (distance, &remaining) in row.iter_mut().zip(&from_intermediate) {
                    *distance = (*distance).min(to_intermediate.saturating_add(remaining));
                }
            }
        }
        Self { distances, degrees }
    }

    fn row(
        &self,
        center: usize,
        rings: u32,
        selection: KRingSelection,
        include_center: bool,
    ) -> Vec<(u32, u32)> {
        self.distances[center]
            .iter()
            .enumerate()
            .filter_map(|(target, &distance)| {
                if distance == usize::MAX || (!include_center && target == center) {
                    return None;
                }
                let selected = match selection {
                    KRingSelection::Exact => distance == rings as usize,
                    KRingSelection::Within => distance <= rings as usize,
                };
                selected.then_some((target as u32, distance as u32))
            })
            .collect()
    }

    fn check(
        &self,
        actual: &KRingNeighborhoods,
        rings: u32,
        selection: KRingSelection,
        include_center: bool,
    ) -> Vec<usize> {
        assert_eq!(actual.rings, rings);
        assert_eq!(actual.selection, selection);
        assert_eq!(actual.vertex_count(), self.distances.len());
        let mut row_counts = Vec::new();
        for center in 0..self.distances.len() {
            let expected = self.row(center, rings, selection, include_center);
            let ids = actual.neighbor_vertices(center as u32).unwrap();
            let hops = actual.hop_distances(center as u32).unwrap();
            assert_eq!(ids.len(), hops.len());
            assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
            assert_eq!(
                ids.iter()
                    .copied()
                    .zip(hops.iter().copied())
                    .collect::<Vec<_>>(),
                expected,
                "center={center}, rings={rings}, selection={selection:?}, include_center={include_center}",
            );
            row_counts.push(expected.len());
        }
        assert_eq!(actual.entry_count(), row_counts.iter().sum::<usize>());
        assert_eq!(actual.neighbor_vertices(self.distances.len() as u32), None);
        assert_eq!(actual.hop_distances(self.distances.len() as u32), None);
        // Every reachable vertex strictly before the final frontier expands its
        // unique incident edges once. Selection/center inclusion do not change work.
        let expanded_edges = self
            .distances
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .filter(|&(_, &distance)| distance != usize::MAX && distance < rings as usize)
                    .map(|(vertex, _)| self.degrees[vertex])
                    .sum::<usize>()
            })
            .sum::<usize>();
        assert_eq!(actual.diagnostics.traversed_edges, expanded_edges);
        row_counts
    }
}

fn mesh(count: usize, triangles: Vec<[u32; 3]>) -> Mesh {
    // Coincident coordinates deliberately remain different topological source IDs.
    Mesh::new(
        (0..count).map(|id| [(id % 3) as f32, 0.0, 0.0]).collect(),
        triangles,
    )
    .unwrap()
}

fn fixtures() -> Vec<Mesh> {
    vec![
        // Non-monotonic ID path, reversed duplicate edges, self-edges and an isolate.
        mesh(
            8,
            vec![
                [4, 1, 1],
                [1, 6, 6],
                [6, 0, 0],
                [0, 5, 5],
                [5, 2, 2],
                [2, 3, 3],
                [1, 4, 4],
                [6, 6, 6],
            ],
        ),
        // Three-face non-manifold edge fan with a tail, disconnected edge and isolate.
        mesh(
            11,
            vec![
                [0, 1, 2],
                [1, 0, 3],
                [0, 1, 4],
                [2, 1, 0],
                [4, 5, 5],
                [5, 6, 6],
                [6, 7, 7],
                [8, 9, 9],
                [0, 0, 0],
            ],
        ),
        // Open triangulated patch with multiple routes of different lengths and isolate.
        mesh(
            10,
            vec![
                [0, 1, 3],
                [1, 4, 3],
                [1, 2, 4],
                [2, 5, 4],
                [3, 4, 6],
                [4, 7, 6],
                [4, 5, 7],
                [5, 8, 7],
            ],
        ),
        // A non-empty triangle soup that nevertheless has no topological edges.
        mesh(4, vec![[0, 0, 0], [2, 2, 2]]),
    ]
}

#[test]
fn all_ring_modes_match_independent_shortest_paths_and_expansion_counts() {
    for mesh in fixtures() {
        let index = VertexNeighborhoodIndex::new(&mesh, NeighborhoodLimits::default()).unwrap();
        let oracle = Oracle::from_source(&mesh);
        for rings in [0, 1, 2, 3, u32::MAX] {
            for selection in [KRingSelection::Exact, KRingSelection::Within] {
                for include_center in [false, true] {
                    let actual = index
                        .all_k_ring_neighborhoods(
                            rings,
                            selection,
                            NeighborhoodOptions { include_center },
                            NeighborhoodLimits::default(),
                        )
                        .unwrap();
                    oracle.check(&actual, rings, selection, include_center);
                }
            }
        }
    }
}

#[test]
fn output_limits_count_selected_entries_and_preserve_reusable_index_after_failure() {
    for mesh in fixtures() {
        let index = VertexNeighborhoodIndex::new(&mesh, NeighborhoodLimits::default()).unwrap();
        let oracle = Oracle::from_source(&mesh);
        for rings in [0, 1, 2, 3, u32::MAX] {
            for selection in [KRingSelection::Exact, KRingSelection::Within] {
                for include_center in [false, true] {
                    let options = NeighborhoodOptions { include_center };
                    let row_counts = (0..mesh.vertex_count())
                        .map(|center| oracle.row(center, rings, selection, include_center).len())
                        .collect::<Vec<_>>();
                    let total = row_counts.iter().sum::<usize>();
                    let mut bounds = vec![0, total / 2, total.saturating_sub(1), total];
                    bounds.sort_unstable();
                    bounds.dedup();
                    for limit in bounds {
                        let actual = index.all_k_ring_neighborhoods(
                            rings,
                            selection,
                            options,
                            NeighborhoodLimits {
                                max_output_entries: limit,
                                ..NeighborhoodLimits::default()
                            },
                        );
                        if limit >= total {
                            oracle.check(&actual.unwrap(), rings, selection, include_center);
                        } else {
                            let mut requested = 0;
                            for &count in &row_counts {
                                requested += count;
                                if requested > limit {
                                    break;
                                }
                            }
                            assert_eq!(
                                actual.unwrap_err(),
                                NeighborhoodError::ResourceLimit {
                                    resource: NeighborhoodResource::OutputEntries,
                                    requested,
                                    limit,
                                }
                            );
                        }
                    }
                    // An error must not leave a visited epoch or partial result in the index.
                    let after = index
                        .all_k_ring_neighborhoods(
                            rings,
                            selection,
                            options,
                            NeighborhoodLimits::default(),
                        )
                        .unwrap();
                    oracle.check(&after, rings, selection, include_center);
                }
            }
        }
    }
}

#[test]
fn source_face_order_orientation_and_multiplicity_do_not_change_k_rings_or_work() {
    for source in fixtures() {
        let mut triangles = source
            .triangles()
            .iter()
            .rev()
            .map(|&[a, b, c]| [c, b, a])
            .collect::<Vec<_>>();
        triangles.extend_from_slice(source.triangles());
        let reordered = Mesh::new(source.vertices().to_vec(), triangles).unwrap();
        let baseline =
            VertexNeighborhoodIndex::new(&source, NeighborhoodLimits::default()).unwrap();
        let candidate =
            VertexNeighborhoodIndex::new(&reordered, NeighborhoodLimits::default()).unwrap();
        for rings in [0, 1, 2, 3, u32::MAX] {
            for selection in [KRingSelection::Exact, KRingSelection::Within] {
                for include_center in [false, true] {
                    let options = NeighborhoodOptions { include_center };
                    assert_eq!(
                        baseline
                            .all_k_ring_neighborhoods(
                                rings,
                                selection,
                                options,
                                NeighborhoodLimits::default()
                            )
                            .unwrap(),
                        candidate
                            .all_k_ring_neighborhoods(
                                rings,
                                selection,
                                options,
                                NeighborhoodLimits::default()
                            )
                            .unwrap(),
                    );
                }
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod parallel_regressions {
    use super::*;

    fn sparse_fixture() -> Mesh {
        let mut triangles = Vec::new();
        for component in 0..512_u32 {
            let local: &[[u32; 3]] = match component % 4 {
                // Long component with IDs deliberately unrelated to hop order.
                0 => &[
                    [4, 1, 1],
                    [1, 6, 6],
                    [6, 0, 0],
                    [0, 5, 5],
                    [5, 2, 2],
                    [2, 3, 3],
                    [3, 7, 7],
                    [1, 4, 4],
                ],
                // Non-manifold edge fan, open tail, duplicate face and isolate.
                1 => &[
                    [0, 1, 2],
                    [1, 0, 3],
                    [0, 1, 4],
                    [2, 1, 0],
                    [4, 5, 5],
                    [5, 6, 6],
                    [0, 0, 0],
                ],
                // An open patch with several shortest paths to the same vertex.
                2 => &[
                    [0, 1, 3],
                    [1, 4, 3],
                    [1, 2, 4],
                    [2, 5, 4],
                    [3, 4, 6],
                    [4, 7, 6],
                ],
                // Multiple disconnected sets and repeated/self indices within one block.
                _ => &[[0, 1, 1], [2, 3, 3], [3, 4, 5], [5, 4, 3], [6, 6, 6]],
            };
            triangles.extend(
                local
                    .iter()
                    .map(|triangle| triangle.map(|id| id + component * 8)),
            );
        }
        // Non-divisible chunk boundaries plus a completely empty trailing output region.
        mesh(4129, triangles)
    }

    fn pool(threads: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    }

    #[test]
    fn parallel_and_workspace_fallback_match_serial_for_every_ring_policy() {
        let mesh = sparse_fixture();
        let index = VertexNeighborhoodIndex::new(&mesh, NeighborhoodLimits::default()).unwrap();
        let serial = pool(1);
        let pools = [pool(2), pool(3), pool(4)];
        let serial_workspace = 20 * mesh.vertex_count();
        for rings in [0, 1, 2, 3, u32::MAX] {
            for selection in [KRingSelection::Exact, KRingSelection::Within] {
                for include_center in [false, true] {
                    let options = NeighborhoodOptions { include_center };
                    // The serial implementation is separately checked against Floyd-Warshall
                    // above. Avoid constructing an O(n^2) oracle for this scheduling fixture.
                    let expected = serial.install(|| {
                        index
                            .all_k_ring_neighborhoods(
                                rings,
                                selection,
                                options,
                                NeighborhoodLimits::default(),
                            )
                            .unwrap()
                    });
                    for parallel in &pools {
                        for budget in [
                            serial_workspace,
                            NeighborhoodLimits::default().max_workspace_bytes,
                        ] {
                            let limits = NeighborhoodLimits {
                                max_workspace_bytes: budget,
                                ..NeighborhoodLimits::default()
                            };
                            for repetition in 0..2 {
                                let actual = parallel.install(|| {
                                    index
                                        .all_k_ring_neighborhoods(rings, selection, options, limits)
                                        .unwrap()
                                });
                                assert_eq!(
                                    actual,
                                    expected,
                                    "threads={}, rings={rings}, selection={selection:?}, center={include_center}, budget={budget}, repetition={repetition}",
                                    parallel.current_num_threads()
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn parallel_output_limits_keep_serial_prefix_errors_and_recover_after_each_failure() {
        let mesh = sparse_fixture();
        let index = VertexNeighborhoodIndex::new(&mesh, NeighborhoodLimits::default()).unwrap();
        let serial = pool(1);
        let pools = [pool(2), pool(3), pool(4)];
        for (rings, selection, include_center) in [
            (2, KRingSelection::Within, false),
            (2, KRingSelection::Exact, false),
            (3, KRingSelection::Exact, true),
            (u32::MAX, KRingSelection::Within, true),
        ] {
            let options = NeighborhoodOptions { include_center };
            let expected = serial.install(|| {
                index
                    .all_k_ring_neighborhoods(
                        rings,
                        selection,
                        options,
                        NeighborhoodLimits::default(),
                    )
                    .unwrap()
            });
            let mut prefix = Vec::with_capacity(mesh.vertex_count());
            let mut total = 0;
            for center in 0..mesh.vertex_count() {
                total += expected.neighbor_vertices(center as u32).unwrap().len();
                prefix.push(total);
            }
            assert!(total > 0);
            let mut bounds = vec![0, total - 1, total];
            for center in [
                mesh.vertex_count() / 4,
                mesh.vertex_count() / 2,
                mesh.vertex_count() * 3 / 4,
            ] {
                if prefix[center] != 0 {
                    bounds.push(prefix[center] - 1);
                }
            }
            bounds.sort_unstable();
            bounds.dedup();
            for limit in bounds {
                let limits = NeighborhoodLimits {
                    max_output_entries: limit,
                    ..NeighborhoodLimits::default()
                };
                let serial_result = serial
                    .install(|| index.all_k_ring_neighborhoods(rings, selection, options, limits));
                if limit < total {
                    let requested = prefix.iter().copied().find(|&value| value > limit).unwrap();
                    assert_eq!(
                        serial_result.as_ref().unwrap_err(),
                        &NeighborhoodError::ResourceLimit {
                            resource: NeighborhoodResource::OutputEntries,
                            requested,
                            limit,
                        }
                    );
                } else {
                    assert_eq!(serial_result.as_ref().unwrap(), &expected);
                }
                for parallel in &pools {
                    for budget in [
                        20 * mesh.vertex_count(),
                        NeighborhoodLimits::default().max_workspace_bytes,
                    ] {
                        let limited = NeighborhoodLimits {
                            max_workspace_bytes: budget,
                            ..limits
                        };
                        let actual = parallel.install(|| {
                            index.all_k_ring_neighborhoods(rings, selection, options, limited)
                        });
                        assert_eq!(
                            actual,
                            serial_result,
                            "threads={}, rings={rings}, selection={selection:?}, center={include_center}, budget={budget}, output limit={limit}",
                            parallel.current_num_threads()
                        );
                    }
                    let after = parallel.install(|| {
                        index
                            .all_k_ring_neighborhoods(
                                rings,
                                selection,
                                options,
                                NeighborhoodLimits::default(),
                            )
                            .unwrap()
                    });
                    assert_eq!(
                        after, expected,
                        "failed output reservation must not poison the next count/fill traversal"
                    );
                }
            }
        }
    }
}

//! Independent set-expansion checks retained after rejecting staged traversal.
#![cfg(not(target_arch = "wasm32"))]

use std::collections::{BTreeMap, BTreeSet};

use crater::{
    KRingSelection, Mesh, NeighborhoodError, NeighborhoodLimits, NeighborhoodOptions,
    NeighborhoodResource, VertexNeighborhoodIndex,
};

struct Oracle {
    rows: Vec<Vec<(u32, u32)>>,
    traversed: usize,
}

fn oracle(mesh: &Mesh, rings: u32, selection: KRingSelection, include_center: bool) -> Oracle {
    let n = mesh.vertex_count();
    let mut adjacency = vec![BTreeSet::new(); n];
    for &[a, b, c] in mesh.triangles() {
        for (a, b) in [(a, b), (b, c), (c, a)] {
            if a != b {
                adjacency[a as usize].insert(b);
                adjacency[b as usize].insert(a);
            }
        }
    }
    let mut rows = Vec::with_capacity(n);
    let mut traversed = 0;
    for center in 0..n {
        let mut reached = BTreeMap::from([(center as u32, 0)]);
        for hop in 1..=rings {
            let expanded: BTreeSet<u32> = reached
                .keys()
                .flat_map(|&vertex| adjacency[vertex as usize].iter().copied())
                .collect();
            for vertex in expanded {
                reached.entry(vertex).or_insert(hop);
            }
        }
        // Only vertices strictly inside the outer frontier are expanded by BFS.
        traversed += reached
            .iter()
            .filter(|(_, hop)| **hop < rings)
            .map(|(&vertex, _)| adjacency[vertex as usize].len())
            .sum::<usize>();
        rows.push(
            reached
                .into_iter()
                .filter(|&(vertex, hop)| {
                    (include_center || vertex != center as u32)
                        && (selection == KRingSelection::Within || hop == rings)
                })
                .collect(),
        );
    }
    Oracle { rows, traversed }
}

fn check(mesh: &Mesh, rings: u32, selection: KRingSelection, include_center: bool) {
    let expected = oracle(mesh, rings, selection, include_center);
    let index = VertexNeighborhoodIndex::new(mesh, NeighborhoodLimits::default()).unwrap();
    let total = expected.rows.iter().map(Vec::len).sum::<usize>();
    // 20*n forces serial traversal; default permits the parallel path.
    for workspace in [
        20 * mesh.vertex_count(),
        NeighborhoodLimits::default().max_workspace_bytes,
    ] {
        let result = index
            .all_k_ring_neighborhoods(
                rings,
                selection,
                NeighborhoodOptions { include_center },
                NeighborhoodLimits {
                    max_workspace_bytes: workspace,
                    max_output_entries: total,
                    ..NeighborhoodLimits::default()
                },
            )
            .unwrap();
        assert_eq!(result.rings, rings);
        assert_eq!(result.selection, selection);
        assert_eq!(result.entry_count(), total);
        assert_eq!(result.diagnostics.traversed_edges, expected.traversed);
        let mut offsets = vec![0];
        for (center, expected_row) in expected.rows.iter().enumerate() {
            let actual: Vec<_> = result
                .neighbor_vertices(center as u32)
                .unwrap()
                .iter()
                .copied()
                .zip(result.hop_distances(center as u32).unwrap().iter().copied())
                .collect();
            assert_eq!(
                &actual, expected_row,
                "seed={center}, workspace={workspace}"
            );
            offsets.push(offsets.last().unwrap() + expected_row.len());
        }
        assert_eq!(result.packed_offsets(), offsets);
        for limit in [0, total / 2, total.saturating_sub(1)] {
            let mut requested = 0;
            let mut quota_error = None;
            for row in &expected.rows {
                requested += row.len();
                if requested > limit {
                    quota_error = Some(NeighborhoodError::ResourceLimit {
                        resource: NeighborhoodResource::OutputEntries,
                        requested,
                        limit,
                    });
                    break;
                }
            }
            let actual = index.all_k_ring_neighborhoods(
                rings,
                selection,
                NeighborhoodOptions { include_center },
                NeighborhoodLimits {
                    max_workspace_bytes: workspace,
                    max_output_entries: limit,
                    ..NeighborhoodLimits::default()
                },
            );
            match quota_error {
                Some(error) => assert_eq!(actual.unwrap_err(), error),
                None => assert_eq!(actual.unwrap().entry_count(), total),
            }
        }
    }
}

#[test]
fn traversal_preserves_source_sets_hops_diagnostics_and_quota_errors() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    pool.install(|| {
        let fixtures = [
            vec![[0, 1, 2]],
            vec![[0, 0, 1], [1, 2, 1], [2, 2, 2], [3, 4, 4]],
            vec![[0, 1, 2], [0, 1, 2], [2, 1, 0], [0, 3, 4], [0, 1, 5]],
            vec![[0, 1023, 1024], [1024, 1025, 2046], [2046, 1, 2]],
            (2..42)
                .map(|v| if v % 2 == 0 { [0, 1, v] } else { [1, 0, v] })
                .collect(),
            (0..80).map(|v| [v, v + 1, v + 2]).collect(),
        ];
        for n in [2047, 2048, 2049, 4097] {
            for faces in &fixtures {
                for permuted in [false, true] {
                    let triangles = if permuted {
                        faces
                            .iter()
                            .rev()
                            .map(|&[a, b, c]| {
                                [n as u32 - 1 - b, n as u32 - 1 - c, n as u32 - 1 - a]
                            })
                            .collect()
                    } else {
                        faces.clone()
                    };
                    let mesh = Mesh::new(vec![[0.0; 3]; n], triangles).unwrap();
                    for selection in [KRingSelection::Exact, KRingSelection::Within] {
                        for include_center in [false, true] {
                            check(&mesh, 2, selection, include_center);
                        }
                    }
                }
            }
        }
        // 8194 vertices exercise three uneven two-hop work chunks in this pool.
        // The connected chain crosses both chunk boundaries.
        for n in [4097, 8194] {
            let mesh = Mesh::new(
                vec![[0.0; 3]; n],
                (0..n as u32 - 2).map(|v| [v, v + 1, v + 2]).collect(),
            )
            .unwrap();
            for selection in [KRingSelection::Exact, KRingSelection::Within] {
                for include_center in [false, true] {
                    check(&mesh, 2, selection, include_center);
                }
            }
        }
    });
}

#[test]
fn dense_clique_does_not_invent_exact_two_hop_neighbors() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    pool.install(|| {
        // The 48-vertex clique has degree 47. Its raw bound is 47*47,
        // exceeding n-1, while every actual neighbor is only one hop away.
        // Repeated-corner faces encode the edges without adding other vertices.
        let triangles = (0..48)
            .flat_map(|a| ((a + 1)..48).map(move |b| [a, b, b]))
            .collect();
        let mesh = Mesh::new(vec![[0.0; 3]; 2048], triangles).unwrap();
        for selection in [KRingSelection::Exact, KRingSelection::Within] {
            for include_center in [false, true] {
                check(&mesh, 2, selection, include_center);
            }
        }
    });
}

#[test]
fn other_rings_and_empty_sets_match_independent_expansion() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    pool.install(|| {
        for triangles in [vec![[1, 1, 1]], vec![[0, 1, 2], [2, 3, 4], [4, 5, 6]]] {
            let mesh = Mesh::new(vec![[0.0; 3]; 2048], triangles).unwrap();
            for rings in [0, 1, 2, 3] {
                for selection in [KRingSelection::Exact, KRingSelection::Within] {
                    for include_center in [false, true] {
                        check(&mesh, rings, selection, include_center);
                    }
                }
            }
        }
    });
}

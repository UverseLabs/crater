use super::*;

const FACETS: usize = 256;

fn incidence_fixture() -> Mesh {
    let mut positions = Vec::with_capacity(FACETS * 3 + 1);
    let mut triangles = Vec::with_capacity(FACETS + 3);
    for index in 0..FACETS {
        let x = (index % 16) as f32 * 4.0;
        let y = (index / 16) as f32 * 4.0;
        let first = positions.len() as u32;
        positions.extend([[x, y, 0.0], [x + 1.0, y, 0.0], [x, y + 1.0, 0.0]]);
        triangles.push([first, first + 1, first + 2]);
    }
    // Preserve source-corner multiplicity, not just unique incident faces.
    triangles.extend([[0, 1, 2], [3, 3, 4], [6, 6, 6]]);
    positions.push([-8.0, -9.0, -10.0]); // Deliberately isolated.
    let attributes = crate::MeshAttributes {
        normals: Some(vec![[0.0, 0.0, 1.0]; positions.len()]),
        tangents: Some(vec![[1.0, 0.0, 0.0, -1.0]; positions.len()]),
        tex_coords_0: Some(vec![[0.25, 0.75]; positions.len()]),
        colors_0: Some(vec![[1.0, 0.5, 0.0, 1.0]; positions.len()]),
    };
    let materials = Some((0..triangles.len()).map(|face| (face % 3) as u32).collect());
    Mesh::new_with_attributes(positions, triangles, attributes, materials).unwrap()
}

struct IncidenceIdentity {
    offsets_pointer: *const usize,
    triangles_pointer: *const u32,
    offsets_capacity: usize,
    triangles_capacity: usize,
    offsets: Vec<usize>,
    triangles: Vec<u32>,
}

impl IncidenceIdentity {
    fn capture(query: &RefittableMeshQuery) -> Self {
        Self {
            offsets_pointer: query.topology.vertex_triangle_offsets.as_ptr(),
            triangles_pointer: query.topology.vertex_triangles.as_ptr(),
            offsets_capacity: query.topology.vertex_triangle_offsets.capacity(),
            triangles_capacity: query.topology.vertex_triangles.capacity(),
            offsets: query.topology.vertex_triangle_offsets.clone(),
            triangles: query.topology.vertex_triangles.clone(),
        }
    }

    fn assert_retained(&self, query: &RefittableMeshQuery) {
        assert_eq!(
            query.topology.vertex_triangle_offsets.as_ptr(),
            self.offsets_pointer
        );
        assert_eq!(
            query.topology.vertex_triangles.as_ptr(),
            self.triangles_pointer
        );
        assert_eq!(
            query.topology.vertex_triangle_offsets.capacity(),
            self.offsets_capacity
        );
        assert_eq!(
            query.topology.vertex_triangles.capacity(),
            self.triangles_capacity
        );
        assert_eq!(query.topology.vertex_triangle_offsets, self.offsets);
        assert_eq!(query.topology.vertex_triangles, self.triangles);
    }
}

fn assert_source_incidence(query: &RefittableMeshQuery) {
    // Independent list-of-lists oracle: no production counts/prefix/scatter.
    let mut expected = vec![Vec::new(); query.positions().len()];
    for (triangle, corners) in query.triangles().iter().enumerate() {
        for &vertex in corners {
            expected[vertex as usize].push(triangle as u32);
        }
    }
    let offsets = &query.topology.vertex_triangle_offsets;
    let incidence = &query.topology.vertex_triangles;
    assert_eq!(offsets.len(), expected.len() + 1);
    assert_eq!(offsets[0], 0);
    assert_eq!(incidence.len(), query.triangles().len() * 3);
    let mut cursor = 0;
    for (vertex, faces) in expected.iter().enumerate() {
        assert_eq!(offsets[vertex], cursor);
        cursor += faces.len();
        assert_eq!(offsets[vertex + 1], cursor);
        assert_eq!(&incidence[offsets[vertex]..cursor], faces.as_slice());
    }
    assert_eq!(cursor, incidence.len());
    assert_eq!(expected[0], [0, 256]);
    assert_eq!(expected[3], [1, 257, 257]);
    assert_eq!(expected[6], [2, 258, 258, 258]);
    assert!(expected.last().unwrap().is_empty());
}

fn assert_hierarchy(query: &RefittableMeshQuery) {
    assert_eq!(query.topology.parents.len(), query.nodes.len());
    assert_eq!(
        query.topology.triangle_to_leaf.len(),
        query.triangles().len()
    );
    assert_eq!(query.triangle_order.len(), query.triangles().len());
    let mut seen_nodes = vec![false; query.nodes.len()];
    let mut seen_triangles = vec![false; query.triangles().len()];
    let mut expected_bounds = vec![crate::Bounds::empty(); query.nodes.len()];
    let mut traversal = Vec::new();
    let mut deepest = 0;
    let mut stack = vec![(0_usize, u32::MAX, 0_u32)];
    while let Some((index, parent, depth)) = stack.pop() {
        assert!(!seen_nodes[index], "node visited twice");
        seen_nodes[index] = true;
        traversal.push(index);
        deepest = deepest.max(depth);
        assert_eq!(query.topology.parents[index], parent);
        let node = query.nodes[index];
        if node.is_leaf() {
            let first = node.left_or_first as usize;
            for &triangle in &query.triangle_order[first..first + node.count() as usize] {
                assert!(
                    !seen_triangles[triangle as usize],
                    "source face visited twice"
                );
                seen_triangles[triangle as usize] = true;
                assert_eq!(
                    query.topology.triangle_to_leaf[triangle as usize],
                    index as u32
                );
                for &vertex in &query.triangles()[triangle as usize] {
                    expected_bounds[index]
                        .include_point(Vec3::from(query.positions()[vertex as usize]));
                }
            }
        } else {
            stack.push((node.right_or_count as usize, index as u32, depth + 1));
            stack.push((node.left_or_first as usize, index as u32, depth + 1));
        }
    }
    assert!(seen_nodes.into_iter().all(|seen| seen));
    assert!(seen_triangles.into_iter().all(|seen| seen));
    assert_eq!(deepest, query.max_depth());
    assert_eq!(
        query.topology.contiguous_preorder,
        traversal.iter().copied().eq(0..query.nodes.len())
    );
    for &index in traversal.iter().rev() {
        let node = query.nodes[index];
        if !node.is_leaf() {
            expected_bounds[index] = expected_bounds[node.left_or_first as usize]
                .union(expected_bounds[node.right_or_count as usize]);
        }
        assert_eq!(
            node.min.map(f32::to_bits),
            expected_bounds[index].min.to_array().map(f32::to_bits)
        );
        assert_eq!(
            node.max.map(f32::to_bits),
            expected_bounds[index].max.to_array().map(f32::to_bits)
        );
    }
}

fn scattering_updates(mesh: &Mesh, stride: usize) -> Vec<(u32, [f32; 3])> {
    let mut updates = Vec::new();
    for triangle in (0..FACETS).step_by(stride) {
        // Widely separated destinations force new spatial order. Alternating
        // signs inflate retained internal boxes for the quality-trigger case.
        let sign = if (triangle / stride).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        let delta = Vec3::new(sign * 4096.0, sign * 3072.0, 32.0);
        for &vertex in &mesh.triangles()[triangle] {
            updates.push((
                vertex,
                (Vec3::from(mesh.vertices()[vertex as usize]) + delta).to_array(),
            ));
        }
    }
    updates
}

fn assert_fresh_query_parity(query: &RefittableMeshQuery) {
    let mesh = query.try_materialize_mesh().unwrap();
    assert_eq!(mesh.attributes(), query.source_mesh().attributes());
    assert_eq!(
        mesh.triangle_materials(),
        query.source_mesh().triangle_materials()
    );
    let fresh = MeshQuery::new_with_strategy(&mesh, query.options().build_strategy);
    for triangle in [0_u32, 1, 4, 17, 64, 129, 200, 255] {
        let [a, b, c] = mesh.triangle_vertices(triangle);
        let surface = a * 0.25 + b * 0.25 + c * 0.5;
        let point = surface + Vec3::new(0.0, 0.0, 3.0);
        assert_eq!(query.closest_point(point), fresh.closest_point(point));
        let ray = Ray::new(point, -Vec3::Z).unwrap();
        assert_eq!(query.raycast_max(ray, 8.0), fresh.raycast_max(ray, 8.0));
        assert_eq!(query.raycast_all(ray, 8.0), fresh.raycast_all(ray, 8.0));
    }
    let miss = Ray::new(Vec3::new(100_000.0, 100_000.0, 100.0), Vec3::Z).unwrap();
    assert_eq!(query.raycast_max(miss, 8.0), None);
    assert_eq!(query.raycast_max(miss, 8.0), fresh.raycast_max(miss, 8.0));
}

#[derive(Clone, Copy, Debug)]
enum RebuildCase {
    Explicit,
    DirtyFraction,
    Quality,
}

#[test]
fn source_corner_incidence_is_retained_across_all_rebuild_reasons() {
    let mesh = incidence_fixture();
    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        for case in [
            RebuildCase::Explicit,
            RebuildCase::DirtyFraction,
            RebuildCase::Quality,
        ] {
            let mut query = RefittableMeshQuery::new_with_options(
                &mesh,
                MeshQueryRefitOptions {
                    build_strategy: strategy,
                    rebuild_dirty_triangle_fraction: if matches!(case, RebuildCase::Explicit) {
                        1.0
                    } else {
                        0.35
                    },
                    rebuild_quality_ratio: if matches!(case, RebuildCase::Quality) {
                        1.01
                    } else {
                        f64::MAX
                    },
                    minimum_quality_rebuild_triangles: if matches!(case, RebuildCase::Quality) {
                        1
                    } else {
                        usize::MAX
                    },
                },
            )
            .unwrap();
            let identity = IncidenceIdentity::capture(&query);
            let original_order = query.triangle_order.clone();
            assert_source_incidence(&query);
            assert_hierarchy(&query);
            let stride = if matches!(case, RebuildCase::DirtyFraction) {
                2
            } else {
                4
            };
            let updated = query
                .update_vertices(&scattering_updates(&mesh, stride))
                .unwrap();
            let report = if matches!(case, RebuildCase::Explicit) {
                assert_eq!(updated.kind, MeshQueryUpdateKind::Refit);
                identity.assert_retained(&query);
                query.rebuild().unwrap()
            } else {
                updated
            };
            let expected_reason = match case {
                RebuildCase::Explicit => MeshQueryRebuildReason::Explicit,
                RebuildCase::DirtyFraction => MeshQueryRebuildReason::DirtyTriangleFraction,
                RebuildCase::Quality => MeshQueryRebuildReason::HierarchyQuality,
            };
            assert_eq!(
                report.kind,
                MeshQueryUpdateKind::Rebuild,
                "{strategy:?}/{case:?}: {report:?}"
            );
            assert_eq!(
                report.rebuild_reason,
                Some(expected_reason),
                "{strategy:?}/{case:?}"
            );
            assert!(!report.rebuild_deferred);
            assert_eq!(report.cumulative_rebuilds, 1);
            assert_ne!(
                query.triangle_order, original_order,
                "{strategy:?}/{case:?} must change hierarchy order"
            );
            if matches!(case, RebuildCase::Quality) {
                assert!(report.quality_after_refit >= report.quality_before * 1.01);
            }
            identity.assert_retained(&query);
            assert_source_incidence(&query);
            assert_hierarchy(&query);
            // The former rebuild path materialized current positions first.
            // Match its exact compact layout and metadata, not just ray hits.
            let materialized = query.try_materialize_mesh().unwrap();
            let (nodes, order, depth, hierarchy) =
                build_refit_layout(&materialized, strategy, build_refit_hierarchy).unwrap();
            assert_eq!(query.triangle_order, order);
            assert_eq!(query.max_depth, depth);
            assert_eq!(query.nodes.len(), nodes.len());
            assert_eq!(query.nodes.capacity(), nodes.capacity());
            for (actual, expected) in query.nodes.iter().zip(&nodes) {
                assert_eq!(actual.min.map(f32::to_bits), expected.min.map(f32::to_bits));
                assert_eq!(actual.max.map(f32::to_bits), expected.max.map(f32::to_bits));
                assert_eq!(actual.left_or_first, expected.left_or_first);
                assert_eq!(actual.right_or_count, expected.right_or_count);
            }
            assert_eq!(query.topology.parents, hierarchy.parents);
            assert_eq!(query.topology.triangle_to_leaf, hierarchy.triangle_to_leaf);
            assert_eq!(
                query.topology.contiguous_preorder,
                hierarchy.contiguous_preorder
            );
            assert_fresh_query_parity(&query);
            assert_eq!(query.source_mesh(), &mesh);
            assert_eq!(query.triangles(), mesh.triangles());
            assert_eq!(report.memory, query.memory());

            // Exercise the retained source-ID CSR against the NEW leaf map.
            // The isolated edit must not introduce any spurious dirty face.
            query.options.rebuild_dirty_triangle_fraction = 1.0;
            query.options.rebuild_quality_ratio = f64::MAX;
            query.options.minimum_quality_rebuild_triangles = usize::MAX;
            let vertex = 17 * 3 + 1;
            let mut position = query.positions()[vertex];
            position[2] += 0.25;
            let sparse = query.update_vertices(&[(vertex as u32, position)]).unwrap();
            assert_eq!(sparse.kind, MeshQueryUpdateKind::Refit);
            assert_eq!(sparse.dirty_triangles, 1);
            let isolated = (query.positions().len() - 1) as u32;
            let positions_only = query
                .update_vertices(&[(isolated, [-10.0, -11.0, -12.0])])
                .unwrap();
            assert_eq!(positions_only.kind, MeshQueryUpdateKind::PositionsOnly);
            assert_eq!(positions_only.dirty_triangles, 0);
            assert_eq!(positions_only.dirty_nodes, 0);
            identity.assert_retained(&query);
            assert_source_incidence(&query);
            assert_hierarchy(&query);
            assert_fresh_query_parity(&query);
        }
    }
}

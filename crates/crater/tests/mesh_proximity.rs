//! Adversarial contracts for exhaustive mesh proximity and sampled fidelity.

pub use crater::{Mat4, Mesh, MeshInstance, TopologyReport, Vec3};

#[path = "../src/exact/big.rs"]
#[allow(dead_code)]
pub(crate) mod proximity_big;
mod exact {
    pub(crate) use super::proximity_big as big;
}
#[path = "../src/proximity.rs"]
#[allow(dead_code)]
mod proximity;

use std::hint::black_box;
use std::time::{Duration, Instant};

use approx::assert_relative_eq;
use crater::{Quat, primitives};
use proximity::{
    PreparedProximityMesh, ProximityBroadPhase, ProximityBuildOptions, ProximityError,
    ProximityOptions, SignedSeparation, SignedSeparationIndeterminacy, SignedSolidRelation,
    SurfaceFidelityOptions, UnsignedSurfaceRelation, minimum_surface_distance,
    sampled_symmetric_surface_fidelity,
};

fn triangle(vertices: [[f32; 3]; 3]) -> Mesh {
    Mesh::new(vertices.to_vec(), vec![[0, 1, 2]]).unwrap()
}

fn complete_options() -> ProximityOptions {
    ProximityOptions {
        broad_phase: ProximityBroadPhase::CompletePairs,
        contact_tolerance: 1.0e-12,
    }
}

fn accelerated_options() -> ProximityOptions {
    ProximityOptions {
        broad_phase: ProximityBroadPhase::Bvh,
        contact_tolerance: 1.0e-12,
    }
}

#[test]
fn rounded_witness_outside_the_face_cannot_fabricate_contact() {
    let source = triangle([[0.0, 3.0, 0.0], [5.0, 3.0, 0.0], [0.0, 3.0, -1.0]]);
    let a = PreparedProximityMesh::new(&source).unwrap();
    for height in [0.0, 2.0_f32.powi(-52)] {
        let mut points = vec![[1.0, 2.0_f32.powi(-51), 0.0], [0.0, 0.0, height]];
        points.extend((2..9).map(|i| [i as f32 + 6.0, 10.0, 0.0]));
        let vertices = points.iter().enumerate().flat_map(|(i, &[x, y, z])| {
            let end = if i == 1 { x - 1.0 } else { x + 1.0 };
            [[x, y, z], [x, y, z + 1.0], [end, y, z + 1.0]]
        }).collect();
        let target = Mesh::new(vertices, (0..9).map(|i| [3*i, 3*i+1, 3*i+2]).collect()).unwrap();
        let b = PreparedProximityMesh::new(&target).unwrap();
        let b = b.instance(Mat4::from_translation(Vec3::Y * 3.0)).unwrap();
        let reference = a.identity().minimum_distance(b, ProximityOptions {
            broad_phase: ProximityBroadPhase::CompletePairs,
            ..Default::default()
        }).unwrap();
        let accelerated = a.identity().minimum_distance(b, Default::default()).unwrap();
        assert_eq!(reference.witness_b.triangle, 1);
        assert_eq!(reference.distance, f64::from(height));
        assert_eq!(accelerated.distance.to_bits(), reference.distance.to_bits());
        assert_eq!(accelerated.relation, reference.relation);
        assert_eq!(accelerated.witness_a, reference.witness_a);
        assert_eq!(accelerated.witness_b, reference.witness_b);
    }
}

#[test]
fn zero_distance_witness_is_on_both_original_affine_triangles() {
    let source = triangle([[0.0, 3.0, 0.0], [5.0, 3.0, -5.0], [0.0, 3.0, -5.0]]);
    let h = 2.0_f32.powi(-56);
    let target = triangle([[1.0, 0.0, -2.0], [2.0, h, -3.0], [1.0, h, -3.0]]);
    let a = PreparedProximityMesh::new(&source).unwrap();
    let b = PreparedProximityMesh::new(&target).unwrap();
    let b = b.instance(Mat4::from_translation(Vec3::Y * 3.0)).unwrap();
    for broad_phase in [ProximityBroadPhase::Bvh, ProximityBroadPhase::CompletePairs] {
        let opts = ProximityOptions { broad_phase, contact_tolerance: 0.0 };
        let r = a.identity().minimum_distance(b, opts).unwrap();
        assert_eq!(r.distance, 0.0);
        assert_eq!(r.witness_a.position, [1.0, 3.0, -2.0]);
        assert_eq!(r.witness_b.position, r.witness_a.position);
        assert_eq!(r.witness_b.barycentric, [1.0, 0.0, 0.0]);
    }
}

#[test]
fn separated_closed_tetrahedra_return_the_true_sub_ulp_gap() {
    fn tetrahedra(corners: &[[[f32; 3]; 4]]) -> Mesh {
        let mut vertices = Vec::new();
        let mut faces = Vec::new();
        for &tetra in corners {
            let p = tetra.map(Vec3::from_array);
            let outward = (p[1] - p[0]).cross(p[2] - p[0]).dot(p[3] - p[0]) > 0.0;
            let base = vertices.len() as u32;
            for mut face in [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]] {
                if !outward {
                    face.swap(1, 2);
                }
                faces.push(face.map(|v| base + v));
            }
            vertices.extend(tetra);
        }
        Mesh::new(vertices, faces).unwrap()
    }
    // The first target is above y=3 by 2^-51. The second is above z=0
    // by 2^-52 and supplies the actual nearest pair.
    let gap = 2.0_f32.powi(-52);
    let a = tetrahedra(&[[
        [0.0, 3.0, 0.0], [5.0, 3.0, 0.0], [0.0, 3.0, -1.0], [0.0, 2.0, 0.0],
    ]]);
    let b = tetrahedra(&[
        [[1.0, 2.0 * gap, 0.0], [1.0, 2.0 * gap, 1.0], [2.0, 2.0 * gap, 1.0], [1.0, 1.0, 0.0]],
        [[0.0, 0.0, gap], [0.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
    ]);
    let a = PreparedProximityMesh::new(&a).unwrap();
    let b = PreparedProximityMesh::new(&b).unwrap();
    let b = b.instance(Mat4::from_translation(Vec3::Y * 3.0)).unwrap();
    for broad_phase in [ProximityBroadPhase::CompletePairs, ProximityBroadPhase::Bvh] {
        let options = ProximityOptions { broad_phase, contact_tolerance: 0.0 };
        let SignedSeparation::Determinate { signed_distance, relation, unsigned } =
            a.identity().signed_separation(b, options).unwrap()
        else {
            panic!("closed separated tetrahedra must have a determinate relation");
        };
        assert_eq!(relation, SignedSolidRelation::ExteriorSeparated);
        assert_eq!(signed_distance, f64::from(gap));
        assert_eq!(unsigned.witness_a.position, [0.0, 3.0, 0.0]);
        assert_eq!(unsigned.witness_b.position, [0.0, 3.0, f64::from(gap)]);
        assert_eq!(unsigned.witness_b.triangle, 4);
        let swapped = b.minimum_distance(a.identity(), options).unwrap();
        assert_eq!(swapped.distance, f64::from(gap));
        assert_eq!(swapped.witness_a.position, unsigned.witness_b.position);
        assert_eq!(swapped.witness_b.position, unsigned.witness_a.position);
        let exact = a.identity().minimum_distance_exact(b, options).unwrap();
        assert_eq!(exact.distance, f64::from(gap));
        assert_eq!(exact.squared_distance, f64::from(gap).powi(2));
        assert_eq!(exact.relation, UnsignedSurfaceRelation::Separated);
        assert_eq!((exact.witness_a.triangle, exact.witness_b.triangle), (0, 4));
    }
}

#[test]
fn positive_tolerance_uses_the_original_affine_gap() {
    let source = triangle([[0., 3., 0.], [1., 3., 0.], [0., 3., 1.]]);
    let a = PreparedProximityMesh::new(&source).unwrap();
    // Adding 3 to the target ordinate rounds a 1.125-ULP gap down, and a
    // 1.5-ULP gap up. Both signs of threshold error need certification.
    for gap in [9.0 * 2.0_f32.powi(-54), 3.0 * 2.0_f32.powi(-52)] {
        let target = triangle([[0., gap, 0.], [1., gap, 0.], [0., gap, 1.]]);
        let b = PreparedProximityMesh::new(&target).unwrap();
        let b = b.instance(Mat4::from_translation(Vec3::Y * 3.)).unwrap();
        let exact = f64::from(gap);
        for broad_phase in [ProximityBroadPhase::Bvh, ProximityBroadPhase::CompletePairs] {
            for tolerance in [exact.next_down(), exact, exact.next_up()] {
                let options = ProximityOptions { broad_phase, contact_tolerance: tolerance };
                for result in [a.identity().minimum_distance(b, options), b.minimum_distance(a.identity(), options)] {
                    let result = result.unwrap();
                    let expected = if exact <= tolerance {
                        UnsignedSurfaceRelation::ContactOrOverlap
                    } else {
                        UnsignedSurfaceRelation::Separated
                    };
                    assert_eq!(result.relation, expected);
                    assert_eq!(result.distance.to_bits(), exact.to_bits());
                }
            }
            let at_zero = a.identity().minimum_distance(b, ProximityOptions { broad_phase, contact_tolerance: 0.0 }).unwrap();
            assert_eq!(at_zero.distance.to_bits(), exact.to_bits());
            assert_eq!(at_zero.relation, UnsignedSurfaceRelation::Separated);
        }
    }
}

#[test]
fn positive_threshold_compares_the_unrounded_squared_gap() {
    let point = |xyz| Mesh::new(vec![xyz], vec![[0, 0, 0]]).unwrap();
    let a = PreparedProximityMesh::new(&point([0., 0., 0.])).unwrap();
    let b = PreparedProximityMesh::new(&point([1., 1., 1.])).unwrap();
    // The binary64 sqrt(3) rounds below the exact distance.
    let rounded = 3.0_f64.sqrt();
    for broad_phase in [ProximityBroadPhase::Bvh, ProximityBroadPhase::CompletePairs] {
        let query = |tolerance| a.identity().minimum_distance(b.identity(), ProximityOptions {
            broad_phase, contact_tolerance: tolerance,
        }).unwrap();
        let below = query(rounded);
        let above = query(rounded.next_up());
        assert_eq!(below.relation, UnsignedSurfaceRelation::Separated);
        assert_eq!(above.relation, UnsignedSurfaceRelation::ContactOrOverlap);
        assert_eq!(below.distance.to_bits(), above.distance.to_bits());
        assert_eq!(below.witness_a, above.witness_a);
        assert_eq!(below.witness_b, above.witness_b);
    }
}

#[test]
fn exact_metric_rounds_squared_distance_independently_and_orders_equal_faces() {
    let repeated_point = |p| Mesh::new(vec![p], vec![[0, 0, 0]; 11]).unwrap();
    let a = PreparedProximityMesh::new(&repeated_point([0., 0., 0.])).unwrap();
    let b = PreparedProximityMesh::new(&repeated_point([1., 1., 1.])).unwrap();
    let distance = 3.0_f64.sqrt();
    for broad_phase in [ProximityBroadPhase::Bvh, ProximityBroadPhase::CompletePairs] {
        for (tol, relation) in [(distance, UnsignedSurfaceRelation::Separated),
                                (distance.next_up(), UnsignedSurfaceRelation::ContactOrOverlap)] {
            let r = a.identity().minimum_distance_exact(b.identity(), ProximityOptions {
                broad_phase, contact_tolerance: tol,
            }).unwrap();
            assert_eq!(r.distance, distance);
            assert_eq!(r.squared_distance, 3.0);
            assert_eq!(r.relation, relation);
            assert_eq!((r.witness_a.triangle, r.witness_b.triangle), (0, 0));
            assert_eq!(r.witness_a.barycentric, [1., 0., 0.]);
            assert_eq!(r.witness_b.barycentric, [1., 0., 0.]);
        }
    }
}

#[test]
fn fidelity_byte_limit_covers_evaluations_and_source_areas() {
    let facet = triangle([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    let prepared = PreparedProximityMesh::new(&facet).unwrap();
    let limit = (25 * 2 + 1) * size_of::<f64>();
    let query = |maximum_working_bytes| {
        prepared.identity().directed_fidelity_to(prepared.identity(), SurfaceFidelityOptions {
            subdivisions_per_edge: 5,
            maximum_working_bytes,
            ..Default::default()
        })
    };
    assert_eq!(query(limit).unwrap().sample_count, 25);
    assert_eq!(query(limit - 1).unwrap_err(), ProximityError::ResourceLimit {
        resource: "fidelity working bytes",
        required: limit,
        limit: limit - 1,
    });
}

#[test]
fn transformed_asymmetric_box_keeps_the_near_endpoint() {
    // The first face seeds distance 1. The second touches the target at x=-2.
    // A center/half-extent transform loses the root's small negative endpoint.
    let mixed = Mesh::new(
        vec![[-0.5, 0.0, 0.0], [-1.0, 0.0, 0.0], [1.0e20, 0.0, 0.0], [-1.0, 1.0, 0.0]],
        vec![[0, 0, 0], [1, 2, 3]],
    ).unwrap();
    let source = PreparedProximityMesh::new(&mixed).unwrap();
    let source = source.instance(Mat4::from_scale(Vec3::splat(2.0))).unwrap();
    let target = PreparedProximityMesh::new(&triangle([[-2.0, 0.0, 0.0]; 3])).unwrap();
    let complete = source.minimum_distance(target.identity(), complete_options()).unwrap();
    let actual = source.minimum_distance(target.identity(), accelerated_options()).unwrap();
    assert_eq!(complete.distance, 0.0);
    assert_eq!(complete.witness_a.triangle, 1);
    assert_eq!(actual.distance.to_bits(), complete.distance.to_bits());
    assert_eq!(actual.witness_a, complete.witness_a);
    assert_eq!(actual.witness_b, complete.witness_b);
}

#[test]
fn separated_closed_cubes_prune_leaf_pairs_without_changing_witnesses() {
    let cube = primitives::cube(2.0).unwrap();
    let prepared_a = PreparedProximityMesh::new(&cube).unwrap();
    let prepared_b = PreparedProximityMesh::new(&cube).unwrap();
    let a = prepared_a.identity();
    let b = prepared_b
        .instance(Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0)))
        .unwrap();
    let complete = a.minimum_distance(b, complete_options()).unwrap();
    let accelerated = a.minimum_distance(b, accelerated_options()).unwrap();
    assert_eq!(accelerated.distance.to_bits(), 1.0_f64.to_bits());
    assert_eq!(accelerated.squared_distance, complete.squared_distance);
    assert_eq!(accelerated.witness_a, complete.witness_a);
    assert_eq!(accelerated.witness_b, complete.witness_b);
    assert!(accelerated.triangle_pair_tests < complete.triangle_pair_tests);
}

#[test]
fn extreme_scale_separated_face_does_not_fabricate_projected_contact() {
    let tiny = f32::from_bits(1);
    let a = triangle([[0.0, 0.0, 0.0], [f32::MAX, 0.0, 0.0], [0.0, f32::MAX, 0.0]]);
    let b = triangle([[0.0, 0.0, 0.0], [tiny, 0.0, 0.0], [0.0, tiny, 0.0]]);
    let transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(f32::MAX),
        Quat::from_rotation_x(-0.493),
        Vec3::Z,
    );
    let pa = PreparedProximityMesh::new(&a).unwrap();
    let pb = PreparedProximityMesh::new(&b).unwrap();
    let ia = pa.identity();
    let ib = pb.instance(transform).unwrap();
    // B's lowest vertex projects inside A's XY triangle. Thus its positive
    // Z height is both an axis lower bound and an attained analytic minimum.
    let expected = 1.0 + f64::from(transform.y_axis.z) * f64::from(tiny);
    assert!(expected > 0.0 && expected < 1.0);
    for (a, b) in [(ia, ib), (ib, ia)] {
        let complete = a.minimum_distance(b, complete_options()).unwrap();
        let accelerated = a.minimum_distance(b, accelerated_options()).unwrap();
        assert_relative_eq!(complete.distance, expected, epsilon = 1.0e-15);
        assert_eq!(complete.relation, UnsignedSurfaceRelation::Separated);
        assert_eq!(accelerated.distance.to_bits(), complete.distance.to_bits());
        assert_eq!(accelerated.witness_a, complete.witness_a);
        assert_eq!(accelerated.witness_b, complete.witness_b);
    }
}

#[test]
fn separated_triangles_return_global_dual_witnesses() {
    let a = triangle([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]);
    let b = triangle([[0.5, 0.5, 3.0], [1.5, 0.5, 3.0], [0.5, 1.5, 3.0]]);
    let result = minimum_surface_distance(
        MeshInstance::new(&a),
        MeshInstance::new(&b),
        accelerated_options(),
    )
    .unwrap();

    assert_relative_eq!(result.distance, 3.0, epsilon = 1.0e-12);
    assert_eq!(result.relation, UnsignedSurfaceRelation::Separated);
    for barycentric in [result.witness_a.barycentric, result.witness_b.barycentric] {
        assert_relative_eq!(barycentric.iter().sum::<f64>(), 1.0, epsilon = 1.0e-13);
        assert!(barycentric.into_iter().all(|weight| weight >= -1.0e-14));
    }
    let pa = Vec3::from_array(result.witness_a.position.map(|value| value as f32));
    let pb = Vec3::from_array(result.witness_b.position.map(|value| value as f32));
    assert_relative_eq!(f64::from(pa.distance(pb)), 3.0, epsilon = 1.0e-6);
}

#[test]
fn crossing_and_coplanar_containment_are_contact_like_without_solid_assumptions() {
    let sheet = triangle([[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [0.0, 2.0, 0.0]]);
    let crossing = triangle([[0.0, -1.0, -1.0], [0.0, -1.0, 1.0], [0.0, 1.0, 0.0]]);
    let contained = triangle([[-0.2, -0.2, 0.0], [0.2, -0.2, 0.0], [0.0, 0.2, 0.0]]);
    for target in [&crossing, &contained] {
        let result = minimum_surface_distance(
            MeshInstance::new(&sheet),
            MeshInstance::new(target),
            accelerated_options(),
        )
        .unwrap();
        assert!(result.distance <= 1.0e-12, "distance={}", result.distance);
        assert_eq!(result.relation, UnsignedSurfaceRelation::ContactOrOverlap);
    }
}

#[test]
fn transverse_edge_through_face_interior_is_not_missed_by_feature_distance() {
    let face = triangle([[-10.0, -10.0, 0.0], [10.0, -10.0, 0.0], [0.0, 10.0, 0.0]]);
    // The vertical edge pierces well inside the large face; no source vertex
    // lies on the other triangle and no pair of boundary edges intersects.
    let piercer = triangle([[0.0, 0.0, -2.0], [0.0, 0.0, 2.0], [0.2, 0.1, 2.0]]);
    let result = minimum_surface_distance(
        MeshInstance::new(&face),
        MeshInstance::new(&piercer),
        ProximityOptions {
            contact_tolerance: 0.0,
            ..accelerated_options()
        },
    )
    .unwrap();
    assert_eq!(result.distance.to_bits(), 0.0_f64.to_bits());
    assert_eq!(result.relation, UnsignedSurfaceRelation::ContactOrOverlap);
}

#[test]
fn extreme_scale_transverse_piercing_retains_tiny_face_and_convex_witnesses() {
    let tiny_face = triangle([[0.0, 0.0, 0.0], [1.0e-43, 0.0, 0.0], [0.0, 1.0e-43, 0.0]]);
    let piercer = triangle([
        [2.5e-44, 2.5e-44, -1.0e38],
        [2.5e-44, 2.5e-44, 1.0e38],
        [5.0e-44, 2.5e-44, 1.0e38],
    ]);
    let mut results = Vec::new();
    for broad_phase in [ProximityBroadPhase::CompletePairs, ProximityBroadPhase::Bvh] {
        let result = minimum_surface_distance(
            MeshInstance::new(&tiny_face),
            MeshInstance::new(&piercer),
            ProximityOptions {
                broad_phase,
                contact_tolerance: 0.0,
            },
        )
        .unwrap();
        assert_eq!(result.distance.to_bits(), 0.0_f64.to_bits());
        assert_eq!(result.relation, UnsignedSurfaceRelation::ContactOrOverlap);
        for barycentric in [result.witness_a.barycentric, result.witness_b.barycentric] {
            assert_relative_eq!(barycentric.iter().sum::<f64>(), 1.0, epsilon = 4.0e-15);
            assert!(
                barycentric
                    .into_iter()
                    .all(|weight| (0.0..=1.0).contains(&weight))
            );
        }
        results.push(result);
    }
    assert_eq!(results[0].witness_a, results[1].witness_a);
    assert_eq!(results[0].witness_b, results[1].witness_b);
}

#[test]
fn degenerate_points_segments_and_duplicate_facets_remain_observable() {
    let soup = Mesh::new(
        vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        vec![[0, 1, 1], [2, 2, 2], [0, 1, 1]],
    )
    .unwrap();
    let point = Mesh::new(vec![[1.0, 3.0, 0.0]], vec![[0, 0, 0]]).unwrap();
    let accelerated = minimum_surface_distance(
        MeshInstance::new(&soup),
        MeshInstance::new(&point),
        accelerated_options(),
    )
    .unwrap();
    let complete = minimum_surface_distance(
        MeshInstance::new(&soup),
        MeshInstance::new(&point),
        complete_options(),
    )
    .unwrap();
    assert_eq!(accelerated, proximity_without_counts(complete, accelerated));
    assert_relative_eq!(accelerated.distance, 3.0, epsilon = 1.0e-12);
    assert_eq!(accelerated.witness_a.triangle, 0);
}

fn proximity_without_counts(
    mut expected: proximity::MeshProximity,
    observed: proximity::MeshProximity,
) -> proximity::MeshProximity {
    expected.node_pair_tests = observed.node_pair_tests;
    expected.triangle_pair_tests = observed.triangle_pair_tests;
    expected.broad_phase = observed.broad_phase;
    expected
}

#[test]
fn accelerated_and_complete_pair_search_are_bitwise_equivalent_under_instances() {
    let a = primitives::deformed_sphere(1.3, 18, 9).unwrap();
    let b = primitives::cube(0.7).unwrap();
    let prepared_a = PreparedProximityMesh::new(&a).unwrap();
    let prepared_b = PreparedProximityMesh::new(&b).unwrap();
    for index in 0..24 {
        let rotation = Quat::from_rotation_x(index as f32 * 0.071)
            * Quat::from_rotation_y(index as f32 * -0.043);
        let transform_a = Mat4::from_scale_rotation_translation(
            Vec3::splat(0.73),
            rotation,
            Vec3::new(100_000.0, -200_000.0, 300_000.0),
        );
        let transform_b = Mat4::from_scale_rotation_translation(
            Vec3::splat(1.17),
            Quat::from_rotation_z(index as f32 * 0.053),
            Vec3::new(100_001.5 + index as f32 * 0.011, -199_999.7, 299_999.4),
        );
        let instance_a = prepared_a.instance(transform_a).unwrap();
        let instance_b = prepared_b.instance(transform_b).unwrap();
        let accelerated = instance_a
            .minimum_distance(instance_b, accelerated_options())
            .unwrap();
        let complete = instance_a
            .minimum_distance(instance_b, complete_options())
            .unwrap();
        assert_eq!(accelerated.distance.to_bits(), complete.distance.to_bits());
        assert_eq!(accelerated.witness_a, complete.witness_a);
        assert_eq!(accelerated.witness_b, complete.witness_b);
        assert!(accelerated.triangle_pair_tests <= complete.triangle_pair_tests);
        let pairs = a.triangle_count() * b.triangle_count();
        let zero_threshold = instance_a.minimum_distance(instance_b, ProximityOptions {
            contact_tolerance: 0.0, ..complete_options()
        }).unwrap();
        assert_eq!(zero_threshold.triangle_pair_tests, pairs);
        assert_eq!(complete.distance.to_bits(), zero_threshold.distance.to_bits());
        assert_eq!(complete.witness_a, zero_threshold.witness_a);
        assert_eq!(complete.witness_b, zero_threshold.witness_b);
        // Every pair contributes exactly once to the ordinary enumeration.
        // Threshold certification may test each surviving pair once more.
        assert!((pairs..=2 * pairs).contains(&complete.triangle_pair_tests));
    }
}

#[test]
fn operand_swap_preserves_metric_and_swaps_source_provenance() {
    let a = primitives::deformed_sphere(1.1, 20, 10).unwrap();
    let b = primitives::cube(0.8).unwrap();
    let pa = PreparedProximityMesh::new(&a).unwrap();
    let pb = PreparedProximityMesh::new(&b).unwrap();
    let ia = pa
        .instance(Mat4::from_scale_rotation_translation(
            Vec3::splat(1.3),
            Quat::from_rotation_z(0.23),
            Vec3::new(-0.4, 0.7, 0.2),
        ))
        .unwrap();
    let ib = pb
        .instance(Mat4::from_scale_rotation_translation(
            Vec3::splat(0.7),
            Quat::from_rotation_y(-0.31),
            Vec3::new(2.7, -0.1, 0.4),
        ))
        .unwrap();
    let forward = ia.minimum_distance(ib, accelerated_options()).unwrap();
    let reverse = ib.minimum_distance(ia, accelerated_options()).unwrap();
    assert_relative_eq!(forward.distance, reverse.distance, max_relative = 2.0e-14);
    assert_eq!(forward.witness_a.triangle, reverse.witness_b.triangle);
    assert_eq!(forward.witness_b.triangle, reverse.witness_a.triangle);
    for axis in 0..3 {
        assert_relative_eq!(
            forward.witness_a.position[axis],
            reverse.witness_b.position[axis],
            epsilon = 2.0e-14
        );
        assert_relative_eq!(
            forward.witness_b.position[axis],
            reverse.witness_a.position[axis],
            epsilon = 2.0e-14
        );
    }
}

#[test]
fn source_triangle_ties_choose_lowest_ids_across_tree_layout() {
    let duplicate = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [100.0, 0.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 1, 2], [0, 1, 2], [3, 3, 3]],
    )
    .unwrap();
    let point = Mesh::new(vec![[0.2, 0.2, 1.0]], vec![[0, 0, 0]]).unwrap();
    let result = minimum_surface_distance(
        MeshInstance::new(&duplicate),
        MeshInstance::new(&point),
        accelerated_options(),
    )
    .unwrap();
    assert_eq!(result.witness_a.triangle, 0);
}

#[test]
fn internal_tree_ties_and_degenerate_soups_preserve_complete_witness_bits() {
    let make_soup = |count: usize, z: f32| {
        let vertices = vec![
            [-0.0, 0.0, z],
            [1.0, 0.0, z],
            [0.0, 1.0, z],
            [64.0, 64.0, z],
        ];
        let triangles = (0..count)
            .map(|index| match index % 5 {
                0 | 1 => [0, 1, 2],
                2 => [0, 2, 1],
                3 => [0, 0, 0],
                _ => [3, 3, 3],
            })
            .collect();
        Mesh::new(vertices, triangles).unwrap()
    };
    let assert_bits = |actual: proximity::MeshProximity, expected: proximity::MeshProximity| {
        assert_eq!(actual.distance.to_bits(), expected.distance.to_bits());
        assert_eq!(
            actual.squared_distance.to_bits(),
            expected.squared_distance.to_bits()
        );
        assert_eq!(actual.relation, expected.relation);
        for (actual, expected) in [
            (actual.witness_a, expected.witness_a),
            (actual.witness_b, expected.witness_b),
        ] {
            assert_eq!(actual.triangle, expected.triangle);
            assert_eq!(
                actual.position.map(f64::to_bits),
                expected.position.map(f64::to_bits)
            );
            assert_eq!(
                actual.barycentric.map(f64::to_bits),
                expected.barycentric.map(f64::to_bits)
            );
        }
    };
    for (count_a, count_b) in [(9, 9), (17, 33), (65, 9), (9, 65)] {
        for z in [0.0, 1.0] {
            let a = PreparedProximityMesh::new(&make_soup(count_a, 0.0)).unwrap();
            let b = PreparedProximityMesh::new(&make_soup(count_b, z)).unwrap();
            for (a, b) in [(a.identity(), b.identity()), (b.identity(), a.identity())] {
                let expected = a.minimum_distance(b, complete_options()).unwrap();
                let actual = a.minimum_distance(b, accelerated_options()).unwrap();
                assert_bits(actual, expected);
                assert_eq!(actual.witness_a.triangle, 0);
                assert_eq!(actual.witness_b.triangle, 0);
                assert_bits(
                    a.minimum_distance(b, accelerated_options()).unwrap(),
                    expected,
                );
            }
        }
    }
}

#[test]
fn invalid_nonuniform_shear_singular_and_nonfinite_instances_are_rejected() {
    let mesh = primitives::cube(1.0).unwrap();
    let prepared = PreparedProximityMesh::new(&mesh).unwrap();
    for transform in [
        Mat4::from_scale(Vec3::new(1.0, 1.0001, 1.0)),
        Mat4::from_cols_array(&[
            1.0, 0.0, 0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]),
        Mat4::from_scale(Vec3::ZERO),
        Mat4::from_translation(Vec3::new(f32::NAN, 0.0, 0.0)),
    ] {
        assert_eq!(
            prepared.instance(transform).unwrap_err(),
            ProximityError::UnsupportedTransform
        );
    }
    // Reflection and uniform scale remain valid similarity transforms.
    prepared
        .instance(Mat4::from_scale(Vec3::splat(-2.0)))
        .unwrap();
}

#[test]
fn huge_common_translation_and_microscopic_geometry_preserve_distance() {
    let a = triangle([[0.0, 0.0, 0.0], [1.0e-20, 0.0, 0.0], [0.0, 1.0e-20, 0.0]]);
    let b = triangle([
        [0.0, 0.0, 2.0e-20],
        [1.0e-20, 0.0, 2.0e-20],
        [0.0, 1.0e-20, 2.0e-20],
    ]);
    let pa = PreparedProximityMesh::new(&a).unwrap();
    let pb = PreparedProximityMesh::new(&b).unwrap();
    let common = Vec3::new(1.0e30, -2.0e30, 3.0e30);
    let result = pa
        .instance(Mat4::from_translation(common))
        .unwrap()
        .minimum_distance(
            pb.instance(Mat4::from_translation(common)).unwrap(),
            accelerated_options(),
        )
        .unwrap();
    assert_relative_eq!(
        result.distance,
        2.0e-20,
        epsilon = 0.0,
        max_relative = 2.0e-6
    );

    let fidelity = pa
        .instance(Mat4::from_translation(common))
        .unwrap()
        .directed_fidelity_to(
            pb.instance(Mat4::from_translation(common)).unwrap(),
            SurfaceFidelityOptions::default(),
        )
        .unwrap();
    assert_relative_eq!(
        fidelity.sampled_chamfer_mean_distance,
        2.0e-20,
        epsilon = 0.0,
        max_relative = 3.0e-6
    );
}

#[test]
fn build_and_sampling_resource_limits_fail_before_work() {
    let mesh = primitives::cube(1.0).unwrap();
    let error = PreparedProximityMesh::with_options(
        &mesh,
        ProximityBuildOptions {
            maximum_acceleration_bytes: 1,
            maximum_build_bytes: usize::MAX,
        },
    )
    .unwrap_err();
    assert!(matches!(error, ProximityError::ResourceLimit { .. }));

    let prepared = PreparedProximityMesh::new(&mesh).unwrap();
    let error = prepared
        .identity()
        .directed_fidelity_to(
            prepared.identity(),
            SurfaceFidelityOptions {
                subdivisions_per_edge: 100,
                maximum_samples: 10,
                maximum_working_bytes: usize::MAX,
            },
        )
        .unwrap_err();
    assert!(matches!(error, ProximityError::ResourceLimit { .. }));
    let error = prepared
        .identity()
        .directed_fidelity_to(
            prepared.identity(),
            SurfaceFidelityOptions {
                subdivisions_per_edge: 0,
                ..SurfaceFidelityOptions::default()
            },
        )
        .unwrap_err();
    assert_eq!(error, ProximityError::InvalidSubdivisions);
}

#[test]
fn eighteen_triangle_median_tree_preflights_all_seven_nodes() {
    // 18 -> 9+9 -> (4+5)+(4+5), so the exact recurrence has four leaves and
    // seven total nodes. ceil(18/8) would incorrectly predict only five nodes.
    let mesh = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]; 18],
    )
    .unwrap();
    let requirements = PreparedProximityMesh::memory_requirements(&mesh).unwrap();
    assert_eq!(requirements.triangle_count, 18);
    assert_eq!(requirements.node_count, 7);

    let prepared = PreparedProximityMesh::new(&mesh).unwrap();
    assert_eq!(
        prepared.acceleration_byte_size(),
        requirements.acceleration_bytes
    );

    let acceleration_error = PreparedProximityMesh::with_options(
        &mesh,
        ProximityBuildOptions {
            maximum_acceleration_bytes: requirements.acceleration_bytes - 1,
            maximum_build_bytes: usize::MAX,
        },
    )
    .unwrap_err();
    assert_eq!(
        acceleration_error,
        ProximityError::ResourceLimit {
            resource: "acceleration bytes",
            required: requirements.acceleration_bytes,
            limit: requirements.acceleration_bytes - 1,
        }
    );

    let build_error = PreparedProximityMesh::with_options(
        &mesh,
        ProximityBuildOptions {
            maximum_acceleration_bytes: requirements.acceleration_bytes,
            maximum_build_bytes: requirements.peak_build_bytes - 1,
        },
    )
    .unwrap_err();
    assert_eq!(
        build_error,
        ProximityError::ResourceLimit {
            resource: "peak build bytes",
            required: requirements.peak_build_bytes,
            limit: requirements.peak_build_bytes - 1,
        }
    );
}

#[test]
fn open_and_nonmanifold_signed_queries_are_explicitly_indeterminate() {
    let open = triangle([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    let solid = primitives::cube(1.0).unwrap();
    let po = PreparedProximityMesh::new(&open).unwrap();
    let ps = PreparedProximityMesh::new(&solid).unwrap();
    let result = po
        .identity()
        .signed_separation(
            ps.instance(Mat4::from_translation(Vec3::splat(5.0)))
                .unwrap(),
            accelerated_options(),
        )
        .unwrap();
    assert!(matches!(
        result,
        SignedSeparation::Indeterminate {
            reason: SignedSeparationIndeterminacy::OperandAOpen,
            ..
        }
    ));

    let nonmanifold = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap();
    let pn = PreparedProximityMesh::new(&nonmanifold).unwrap();
    let result = pn
        .identity()
        .signed_separation(ps.identity(), accelerated_options())
        .unwrap();
    assert!(matches!(
        result,
        SignedSeparation::Indeterminate {
            reason: SignedSeparationIndeterminacy::OperandANonManifold,
            ..
        }
    ));
}

#[test]
fn closed_oriented_solids_report_exterior_nested_and_contact_signs() {
    let outer = primitives::cube(4.0).unwrap();
    let inner = primitives::cube(1.0).unwrap();
    let po = PreparedProximityMesh::new(&outer).unwrap();
    let pi = PreparedProximityMesh::new(&inner).unwrap();

    let exterior = po
        .identity()
        .signed_separation(
            pi.instance(Mat4::from_translation(Vec3::new(5.0, 0.0, 0.0)))
                .unwrap(),
            accelerated_options(),
        )
        .unwrap();
    assert!(matches!(
        exterior,
        SignedSeparation::Determinate {
            signed_distance,
            relation: SignedSolidRelation::ExteriorSeparated,
            ..
        } if signed_distance > 0.0
    ));

    let nested = po
        .identity()
        .signed_separation(pi.identity(), accelerated_options())
        .unwrap();
    assert!(matches!(
        nested,
        SignedSeparation::Determinate {
            signed_distance,
            relation: SignedSolidRelation::NestedOrSolidOverlap,
            ..
        } if signed_distance < 0.0
    ));

    let contact = po
        .identity()
        .signed_separation(
            pi.instance(Mat4::from_translation(Vec3::new(2.5, 0.0, 0.0)))
                .unwrap(),
            accelerated_options(),
        )
        .unwrap();
    assert!(matches!(
        contact,
        SignedSeparation::Determinate {
            signed_distance: 0.0,
            relation: SignedSolidRelation::SurfaceContact,
            ..
        }
    ));
}

#[test]
fn sampled_fidelity_is_zero_for_identical_surfaces_and_bounds_parallel_offset() {
    let mesh = primitives::deformed_sphere(1.0, 16, 8).unwrap();
    let prepared = PreparedProximityMesh::new(&mesh).unwrap();
    let identical = prepared
        .identity()
        .symmetric_fidelity(
            prepared.identity(),
            SurfaceFidelityOptions {
                subdivisions_per_edge: 2,
                ..SurfaceFidelityOptions::default()
            },
        )
        .unwrap();
    assert!(identical.sampled_symmetric_chamfer_mean_distance < 1.0e-14);
    assert!(identical.sampled_symmetric_hausdorff_lower_bound < 1.0e-14);

    let a = triangle([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]);
    let b = triangle([[0.0, 0.0, 3.0], [2.0, 0.0, 3.0], [0.0, 2.0, 3.0]]);
    let fidelity = sampled_symmetric_surface_fidelity(
        MeshInstance::new(&a),
        MeshInstance::new(&b),
        SurfaceFidelityOptions {
            subdivisions_per_edge: 4,
            ..SurfaceFidelityOptions::default()
        },
    )
    .unwrap();
    assert_relative_eq!(
        fidelity.sampled_symmetric_chamfer_mean_distance,
        3.0,
        epsilon = 1.0e-12
    );
    assert_relative_eq!(
        fidelity.sampled_symmetric_hausdorff_lower_bound,
        3.0,
        epsilon = 1.0e-12
    );
    assert!(fidelity.covering_symmetric_hausdorff_upper_bound >= 3.0);
}

#[test]
fn fidelity_certificate_uses_actual_accepted_transform_metric() {
    let source = Mesh::new(vec![[1.0, 0.0, 0.0]], vec![[0, 0, 0]]).unwrap();
    let target = Mesh::new(vec![[0.0, 0.0, 0.0]], vec![[0, 0, 0]]).unwrap();
    let source = PreparedProximityMesh::new(&source).unwrap();
    let target = PreparedProximityMesh::new(&target).unwrap();
    let target = target
        .instance(Mat4::from_scale(Vec3::new(0.999_995, 1.0, 1.0)))
        .unwrap();
    let fidelity = source
        .identity()
        .directed_fidelity_to(target, SurfaceFidelityOptions::default())
        .unwrap();
    assert_eq!(
        fidelity.sampled_chamfer_mean_distance.to_bits(),
        1.0_f64.to_bits()
    );
    assert_eq!(
        fidelity.hausdorff.sampled_lower_bound.to_bits(),
        1.0_f64.to_bits()
    );
    assert_eq!(
        fidelity.hausdorff.covering_upper_bound.to_bits(),
        1.0_f64.to_bits()
    );
}

#[test]
fn extreme_finite_transformed_area_uses_overflow_safe_norm_and_reduction() {
    let maximum = f32::MAX;
    let source = triangle([
        [maximum, maximum, 0.0],
        [maximum, -maximum, 0.0],
        [-maximum, maximum, 0.0],
    ]);
    let target = Mesh::new(vec![[-maximum, -maximum, 0.0]], vec![[0, 0, 0]]).unwrap();
    let source = PreparedProximityMesh::new(&source).unwrap();
    let target = PreparedProximityMesh::new(&target).unwrap();
    let transform = Mat4::from_scale(Vec3::splat(maximum));
    let fidelity = source
        .instance(transform)
        .unwrap()
        .directed_fidelity_to(
            target.instance(transform).unwrap(),
            SurfaceFidelityOptions::default(),
        )
        .unwrap();
    assert!(fidelity.source_surface_area.is_finite());
    assert!(fidelity.source_surface_area > 1.0e154);
    assert!(fidelity.sampled_chamfer_mean_distance.is_finite());
    assert!(
        fidelity
            .sampled_chamfer_root_mean_square_distance
            .is_finite()
    );
    assert!(fidelity.hausdorff.sampled_lower_bound.is_finite());
    assert!(fidelity.hausdorff.covering_upper_bound.is_finite());
}

#[test]
fn increasing_sampling_resolution_tightens_covering_certificate() {
    let source = triangle([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]);
    let target = triangle([[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [0.0, 2.0, 1.0]]);
    let ps = PreparedProximityMesh::new(&source).unwrap();
    let pt = PreparedProximityMesh::new(&target).unwrap();
    let coarse = ps
        .identity()
        .directed_fidelity_to(pt.identity(), SurfaceFidelityOptions::default())
        .unwrap();
    let fine = ps
        .identity()
        .directed_fidelity_to(
            pt.identity(),
            SurfaceFidelityOptions {
                subdivisions_per_edge: 8,
                ..SurfaceFidelityOptions::default()
            },
        )
        .unwrap();
    assert_eq!(fine.sample_count, 64);
    assert!(fine.hausdorff.source_covering_radius < coarse.hausdorff.source_covering_radius);
    assert!(fine.hausdorff.covering_upper_bound < coarse.hausdorff.covering_upper_bound);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn parallel_fidelity_reduction_is_bitwise_deterministic() {
    let a = primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let b = primitives::deformed_sphere(0.9, 28, 14).unwrap();
    let pa = PreparedProximityMesh::new(&a).unwrap();
    let pb = PreparedProximityMesh::new(&b).unwrap();
    let options = SurfaceFidelityOptions {
        subdivisions_per_edge: 2,
        ..SurfaceFidelityOptions::default()
    };
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            pa.identity()
                .symmetric_fidelity(pb.identity(), options)
                .unwrap()
        });
    let four = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            pa.identity()
                .symmetric_fidelity(pb.identity(), options)
                .unwrap()
        });
    assert_eq!(one, four);
}

#[derive(Clone, Copy)]
struct Distribution {
    median_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    mad_ms: f64,
}

fn distribution(mut samples: Vec<Duration>) -> Distribution {
    samples.sort_unstable();
    let values = samples
        .iter()
        .map(|sample| sample.as_secs_f64() * 1_000.0)
        .collect::<Vec<_>>();
    let median = values[values.len() / 2];
    let percentile = |fraction: f64| {
        let index = ((values.len() - 1) as f64 * fraction).ceil() as usize;
        values[index]
    };
    let mut deviations = values
        .iter()
        .map(|value| (value - median).abs())
        .collect::<Vec<_>>();
    deviations.sort_by(f64::total_cmp);
    Distribution {
        median_ms: median,
        p95_ms: percentile(0.95),
        p99_ms: percentile(0.99),
        mad_ms: deviations[deviations.len() / 2],
    }
}

#[test]
#[ignore = "manual cold/warm exact-equivalence performance A/B"]
fn benchmark_prepared_bvh_against_complete_pair_reference() {
    const SAMPLES: usize = 11;
    let a = primitives::deformed_sphere(1.0, 48, 24).unwrap();
    let b = primitives::cube(0.55).unwrap();
    let transforms = (0..SAMPLES)
        .map(|index| {
            Mat4::from_rotation_translation(
                Quat::from_rotation_y(index as f32 * 0.037),
                Vec3::new(1.35 + index as f32 * 0.003, 0.17, -0.08),
            )
        })
        .collect::<Vec<_>>();

    let pa = PreparedProximityMesh::new(&a).unwrap();
    let pb = PreparedProximityMesh::new(&b).unwrap();
    let mut warm_bvh = Vec::with_capacity(SAMPLES);
    let mut warm_complete = Vec::with_capacity(SAMPLES);
    for &transform in &transforms {
        let ib = pb.instance(transform).unwrap();
        let start = Instant::now();
        let accelerated = black_box(
            pa.identity()
                .minimum_distance(ib, accelerated_options())
                .unwrap(),
        );
        warm_bvh.push(start.elapsed());
        let start = Instant::now();
        let complete = black_box(
            pa.identity()
                .minimum_distance(ib, complete_options())
                .unwrap(),
        );
        warm_complete.push(start.elapsed());
        assert_eq!(accelerated.distance.to_bits(), complete.distance.to_bits());
        assert_eq!(accelerated.witness_a, complete.witness_a);
        assert_eq!(accelerated.witness_b, complete.witness_b);
    }

    let mut cold_bvh = Vec::with_capacity(SAMPLES);
    let mut cold_complete = Vec::with_capacity(SAMPLES);
    for &transform in &transforms {
        let start = Instant::now();
        let accelerated = black_box(
            minimum_surface_distance(
                MeshInstance::new(&a),
                MeshInstance::with_transform(&b, transform),
                accelerated_options(),
            )
            .unwrap(),
        );
        cold_bvh.push(start.elapsed());
        let start = Instant::now();
        let complete = black_box(
            minimum_surface_distance(
                MeshInstance::new(&a),
                MeshInstance::with_transform(&b, transform),
                complete_options(),
            )
            .unwrap(),
        );
        cold_complete.push(start.elapsed());
        assert_eq!(accelerated.distance.to_bits(), complete.distance.to_bits());
        assert_eq!(accelerated.witness_a, complete.witness_a);
        assert_eq!(accelerated.witness_b, complete.witness_b);
    }

    let warm_bvh = distribution(warm_bvh);
    let warm_complete = distribution(warm_complete);
    let cold_bvh = distribution(cold_bvh);
    let cold_complete = distribution(cold_complete);
    println!(
        "internal exact-equivalence A/B only (not a vendor comparison)\n\
         warm prepared BVH ms median={:.3} p95={:.3} p99={:.3} MAD={:.3}\n\
         warm complete-pair reference ms median={:.3} p95={:.3} p99={:.3} MAD={:.3}\n\
         cold build+BVH ms median={:.3} p95={:.3} p99={:.3} MAD={:.3}\n\
         cold build+complete-pair reference ms median={:.3} p95={:.3} p99={:.3} MAD={:.3}",
        warm_bvh.median_ms,
        warm_bvh.p95_ms,
        warm_bvh.p99_ms,
        warm_bvh.mad_ms,
        warm_complete.median_ms,
        warm_complete.p95_ms,
        warm_complete.p99_ms,
        warm_complete.mad_ms,
        cold_bvh.median_ms,
        cold_bvh.p95_ms,
        cold_bvh.p99_ms,
        cold_bvh.mad_ms,
        cold_complete.median_ms,
        cold_complete.p95_ms,
        cold_complete.p99_ms,
        cold_complete.mad_ms,
    );
}

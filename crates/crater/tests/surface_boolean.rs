use crater::primitives::{cube, deformed_sphere, sheet, uv_sphere};
use crater::{
    Backend, BooleanAlgorithm, BooleanOperand, BooleanOperation, BooleanRequest, Engine, FillRule,
    Mat4, Mesh, MeshAttributes, MeshInstance, Vec3,
};

#[test]
fn surface_is_the_default_and_disjoint_union_is_source_exact() {
    let a = cube(1.0).unwrap();
    let b = cube(1.0).unwrap();
    let result = Engine::default()
        .boolean_instances(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::new(3.0, 0.0, 0.0)),
            BooleanRequest {
                operation: BooleanOperation::Union,
                backend: Backend::Cpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap();

    assert_eq!(result.diagnostics.algorithm, BooleanAlgorithm::Surface);
    assert!(!result.diagnostics.approximate);
    assert_eq!(result.stats.field_samples, 0);
    assert_eq!(result.mesh.triangle_count(), 24);
    assert_eq!(&result.mesh.vertices()[..a.vertex_count()], a.vertices());
    assert_eq!(
        &result.mesh.triangles()[..a.triangle_count()],
        a.triangles()
    );
}

#[test]
fn nested_surfaces_select_whole_fragments_without_remeshing() {
    let outer = cube(2.0).unwrap();
    let inner = cube(1.0).unwrap();
    let engine = Engine::default();

    let run = |operation| {
        engine
            .boolean(
                &outer,
                &inner,
                BooleanRequest {
                    operation,
                    backend: Backend::Cpu,
                    ..BooleanRequest::default()
                },
            )
            .unwrap()
    };

    let union = run(BooleanOperation::Union);
    assert_eq!(union.mesh, outer);

    let intersection = run(BooleanOperation::Intersection);
    assert_eq!(intersection.mesh, inner);

    let difference = run(BooleanOperation::Difference);
    assert_eq!(difference.mesh.triangle_count(), 24);
    assert!(difference.diagnostics.output.is_closed_manifold());
    assert!((difference.diagnostics.output.absolute_volume() - 7.0).abs() < 1.0e-5);
    assert_eq!(
        &difference.mesh.vertices()[..outer.vertex_count()],
        outer.vertices()
    );
}

#[test]
fn coplanar_surface_is_overlaid_without_field_reconstruction() {
    let a = cube(2.0).unwrap();
    let b = cube(2.0).unwrap();
    let engine = Engine::default();
    let run = |operation| {
        engine
            .boolean_instances(
                MeshInstance::new(&a),
                MeshInstance::translated(&b, Vec3::new(0.75, 0.25, 0.0)),
                BooleanRequest {
                    operation,
                    backend: Backend::Cpu,
                    ..BooleanRequest::default()
                },
            )
            .unwrap()
    };
    let result = run(BooleanOperation::Difference);

    assert!(!result.diagnostics.approximate);
    assert!(
        result.diagnostics.output.is_closed_manifold(),
        "{:#?}",
        result.diagnostics.output
    );
    assert!((result.diagnostics.output.absolute_volume() - 3.625).abs() < 1.0e-5);

    let union = run(BooleanOperation::Union);
    let intersection = run(BooleanOperation::Intersection);
    assert!(
        union.diagnostics.output.is_closed_manifold(),
        "union: {:#?}",
        union.diagnostics.output
    );
    assert!(
        intersection.diagnostics.output.is_closed_manifold(),
        "intersection: {:#?}",
        intersection.diagnostics.output
    );
    assert!((union.diagnostics.output.absolute_volume() - 11.625).abs() < 1.0e-5);
    assert!((intersection.diagnostics.output.absolute_volume() - 4.375).abs() < 1.0e-5);
}

#[test]
fn identical_coplanar_surfaces_have_set_theoretic_results() {
    let mesh = cube(2.0).unwrap();
    let engine = Engine::default();
    let run = |operation| {
        engine
            .boolean(
                &mesh,
                &mesh,
                BooleanRequest {
                    operation,
                    backend: Backend::Cpu,
                    ..BooleanRequest::default()
                },
            )
            .unwrap()
    };
    let union = run(BooleanOperation::Union);
    let intersection = run(BooleanOperation::Intersection);
    let difference = run(BooleanOperation::Difference);
    assert!(union.diagnostics.output.is_closed_manifold());
    assert!(intersection.diagnostics.output.is_closed_manifold());
    assert!((union.diagnostics.output.absolute_volume() - 8.0).abs() < 1.0e-5);
    assert!((intersection.diagnostics.output.absolute_volume() - 8.0).abs() < 1.0e-5);
    assert_eq!(difference.mesh.triangle_count(), 0);
}

#[test]
fn face_touching_solids_resolve_without_a_zero_width_internal_shell() {
    let a = cube(2.0).unwrap();
    let b = cube(2.0).unwrap();
    let engine = Engine::default();
    let run = |operation| {
        engine
            .boolean_instances(
                MeshInstance::new(&a),
                MeshInstance::translated(&b, Vec3::new(2.0, 0.0, 0.0)),
                BooleanRequest {
                    operation,
                    backend: Backend::Cpu,
                    ..BooleanRequest::default()
                },
            )
            .unwrap()
    };

    let union = run(BooleanOperation::Union);
    assert!(
        union.diagnostics.output.is_closed_manifold(),
        "{:#?}",
        union.diagnostics.output
    );
    assert!((union.diagnostics.output.absolute_volume() - 16.0).abs() < 1.0e-5);

    let difference = run(BooleanOperation::Difference);
    assert!(difference.diagnostics.output.is_closed_manifold());
    assert!((difference.diagnostics.output.absolute_volume() - 8.0).abs() < 1.0e-5);

    let intersection = run(BooleanOperation::Intersection);
    assert_eq!(intersection.mesh.triangle_count(), 0);
}

#[test]
fn oriented_open_sheet_is_a_direct_surface_cutter() {
    let solid = cube(2.0).unwrap();
    let cutter = sheet(4.0).unwrap();
    let result = Engine::default()
        .boolean(
            &solid,
            &cutter,
            BooleanRequest {
                operation: BooleanOperation::Difference,
                fill_rule_b: FillRule::OrientedSheet,
                backend: Backend::Cpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap();

    assert!(
        result.diagnostics.output.is_closed_manifold(),
        "{:#?}",
        result.diagnostics.output
    );
    assert!((result.diagnostics.output.absolute_volume() - 4.0).abs() < 1.0e-5);
}

#[test]
fn distant_oriented_sheet_classification_avoids_query_distance_overflow() {
    let unit = cube(1.0).unwrap();
    let cutter = sheet(0.01).unwrap();
    let engine = Engine::default();
    let positioned_cube = |scale: f32, center: Vec3| {
        Mesh::new(
            unit.vertices()
                .iter()
                .map(|&position| (Vec3::from(position) * scale + center).to_array())
                .collect(),
            unit.triangles().to_vec(),
        )
        .unwrap()
    };
    let run = |solid: &Mesh| {
        engine
            .boolean(
                solid,
                &cutter,
                BooleanRequest {
                    operation: BooleanOperation::Difference,
                    fill_rule_b: FillRule::OrientedSheet,
                    backend: Backend::Cpu,
                    ..BooleanRequest::default()
                },
            )
            .unwrap()
    };

    let control_solid = positioned_cube(1.0, Vec3::new(0.0, -10.0, 0.0));
    let control = run(&control_solid);
    assert_eq!(control.mesh.triangle_count(), 0);

    let extreme_solid = positioned_cube(1.0e13, Vec3::new(0.0, -1.0e19, 0.0));
    let extreme = run(&extreme_solid);
    assert_eq!(extreme.mesh.triangle_count(), 0);
    assert_eq!(extreme.diagnostics.output.absolute_volume(), 0.0);
}

#[test]
fn extreme_aspect_oriented_sheet_retains_its_source_normal() {
    let x = 1.0e38_f32;
    let z = 1.0e-40_f32;
    let cutter = Mesh::new(
        vec![[-x, 0.0, -z], [x, 0.0, -z], [x, 0.0, z], [-x, 0.0, z]],
        vec![[0, 2, 1], [0, 3, 2]],
    )
    .unwrap();
    let solid = cube(0.1).unwrap();
    let result = Engine::default()
        .boolean_instances(
            MeshInstance::translated(&solid, Vec3::new(0.0, -1.0, 0.0)),
            MeshInstance::new(&cutter),
            BooleanRequest {
                operation: BooleanOperation::Difference,
                fill_rule_b: FillRule::OrientedSheet,
                backend: Backend::Cpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap();

    assert_eq!(result.mesh.triangle_count(), 0);
    assert_eq!(result.diagnostics.output.absolute_volume(), 0.0);
}

#[test]
fn field_reconstruction_remains_an_explicit_optional_algorithm() {
    let a = cube(2.0).unwrap();
    let b = cube(1.0).unwrap();
    let result = Engine::default()
        .boolean(
            &a,
            &b,
            BooleanRequest {
                algorithm: BooleanAlgorithm::Field,
                operation: BooleanOperation::Difference,
                backend: Backend::Cpu,
                resolution: 24,
                ..BooleanRequest::default()
            },
        )
        .unwrap();

    assert_eq!(result.diagnostics.algorithm, BooleanAlgorithm::Field);
    assert!(result.diagnostics.approximate);
    assert!(result.stats.field_samples > 0);
}

#[test]
fn crossing_non_coplanar_cubes_are_locally_split_and_stitched() {
    let a = cube(2.0).unwrap();
    let b = cube(1.6).unwrap();
    let transform = Mat4::from_translation(Vec3::new(0.45, 0.1, 0.2))
        * Mat4::from_rotation_y(0.37)
        * Mat4::from_rotation_x(0.23);
    let engine = Engine::default();
    let run = |operation| {
        engine
            .boolean_instances(
                MeshInstance::new(&a),
                MeshInstance::with_transform(&b, transform),
                BooleanRequest {
                    operation,
                    backend: Backend::Cpu,
                    ..BooleanRequest::default()
                },
            )
            .unwrap()
    };
    let result = run(BooleanOperation::Difference);

    assert_eq!(result.diagnostics.algorithm, BooleanAlgorithm::Surface);
    assert!(!result.diagnostics.approximate);
    assert!(result.mesh.triangle_count() > a.triangle_count());
    assert!(
        result.diagnostics.output.is_closed_manifold(),
        "{:#?}",
        result.diagnostics.output
    );
    let volume = result.diagnostics.output.absolute_volume();
    assert!(volume > 0.0 && volume < 8.0, "volume={volume}");

    let union = run(BooleanOperation::Union);
    let intersection = run(BooleanOperation::Intersection);
    assert!(union.diagnostics.output.is_closed_manifold());
    assert!(intersection.diagnostics.output.is_closed_manifold());
    let union_volume = union.diagnostics.output.absolute_volume();
    let intersection_volume = intersection.diagnostics.output.absolute_volume();
    assert!((volume + intersection_volume - 8.0).abs() < 1.0e-4);
    assert!((union_volume + intersection_volume - 12.096).abs() < 1.0e-4);
}

#[test]
fn uniformly_scaled_cubes_match_unit_surface_boolean_topology_and_volume() {
    let mesh = cube(1.0).unwrap();
    let engine = Engine::default();
    let run = |scale: f32, operation| {
        let a_transform = Mat4::from_scale(Vec3::splat(scale));
        let b_transform = Mat4::from_translation(Vec3::new(0.25 * scale, 0.0, 0.0)) * a_transform;
        engine
            .boolean_instances(
                MeshInstance::with_transform(&mesh, a_transform),
                MeshInstance::with_transform(&mesh, b_transform),
                BooleanRequest {
                    operation,
                    backend: Backend::Cpu,
                    ..BooleanRequest::default()
                },
            )
            .unwrap()
    };
    let run_baked = |scale: f32, operation| {
        let scaled = Mesh::new(
            mesh.vertices()
                .iter()
                .map(|&point| (Vec3::from(point) * scale).to_array())
                .collect(),
            mesh.triangles().to_vec(),
        )
        .unwrap();
        let translation = Vec3::new(0.25 * scale, 0.0, 0.0);
        let shifted = Mesh::new(
            scaled
                .vertices()
                .iter()
                .map(|&point| (Vec3::from(point) + translation).to_array())
                .collect(),
            scaled.triangles().to_vec(),
        )
        .unwrap();
        engine
            .boolean(
                &scaled,
                &shifted,
                BooleanRequest {
                    operation,
                    backend: Backend::Cpu,
                    ..BooleanRequest::default()
                },
            )
            .unwrap()
    };

    for operation in [
        BooleanOperation::Difference,
        BooleanOperation::Union,
        BooleanOperation::Intersection,
    ] {
        let control = run(1.0, operation);
        if operation == BooleanOperation::Difference {
            assert_eq!(control.mesh.triangle_count(), 20);
        }
        for (scale, baked) in [
            (1.0e-4, true),
            (1.0e-6, true),
            (1.0e-8, true),
            (1.0e10, false),
            (5.0e9, true),
            (1.0e10, true),
            (f32::MAX, true),
        ] {
            let extreme = if baked {
                run_baked(scale, operation)
            } else {
                run(scale, operation)
            };
            let topology = &extreme.diagnostics.output;
            assert!(
                topology.is_closed_manifold(),
                "{operation:?} scale={scale:e} baked={baked}: {topology:#?}"
            );
            assert_eq!(
                extreme.mesh.triangle_count(),
                control.mesh.triangle_count(),
                "{operation:?} scale={scale:e} baked={baked}"
            );
            if scale <= 1.0e10 {
                let compare_position = |left: &[f32; 3], right: &[f32; 3]| {
                    left.iter()
                        .zip(right)
                        .map(|(left, right)| left.total_cmp(right))
                        .find(|ordering| !ordering.is_eq())
                        .unwrap_or(std::cmp::Ordering::Equal)
                };
                let canonical_triangles = |result: &crater::BooleanResult, scale: f32| {
                    let mut triangles = result
                        .mesh
                        .triangles()
                        .iter()
                        .map(|indices| {
                            let mut positions = indices.map(|index| {
                                (Vec3::from(result.mesh.vertices()[index as usize]) / scale)
                                    .to_array()
                            });
                            let first = (1..3)
                                .min_by(|&left, &right| {
                                    compare_position(&positions[left], &positions[right])
                                })
                                .filter(|&index| {
                                    compare_position(&positions[index], &positions[0]).is_lt()
                                })
                                .unwrap_or(0);
                            positions.rotate_left(first);
                            positions
                        })
                        .collect::<Vec<_>>();
                    triangles.sort_by(|left, right| {
                        left.iter()
                            .zip(right)
                            .map(|(left, right)| compare_position(left, right))
                            .find(|ordering| !ordering.is_eq())
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                    triangles
                };
                let normalized_triangles = canonical_triangles(&extreme, scale);
                let control_triangles = canonical_triangles(&control, 1.0);
                let maximum_coordinate_error = normalized_triangles
                    .iter()
                    .zip(&control_triangles)
                    .flat_map(|(actual, expected)| actual.iter().zip(expected))
                    .flat_map(|(actual, expected)| {
                        actual
                            .iter()
                            .zip(expected)
                            .map(|(actual, expected)| (actual - expected).abs())
                    })
                    .fold(0.0_f32, f32::max);
                assert!(
                    maximum_coordinate_error <= f32::EPSILON,
                    "{operation:?} scale={scale:e} baked={baked} normalized coordinate error={maximum_coordinate_error:e}"
                );
                let provenance_keys = |result: &crater::BooleanResult| {
                    let mut keys = result
                        .triangle_provenance
                        .as_ref()
                        .unwrap()
                        .iter()
                        .map(|entry| {
                            (
                                match entry.operand {
                                    BooleanOperand::A => 0_u8,
                                    BooleanOperand::B => 1,
                                },
                                entry.source_triangle,
                                entry.material_id,
                            )
                        })
                        .collect::<Vec<_>>();
                    keys.sort_unstable();
                    keys
                };
                assert_eq!(
                    provenance_keys(&extreme),
                    provenance_keys(&control),
                    "{operation:?} scale={scale:e} baked={baked} provenance multiset"
                );
            }
            assert_eq!(
                topology.boundary_edges, 0,
                "{operation:?} scale={scale:e} baked={baked}"
            );
            assert_eq!(
                topology.non_manifold_edges, 0,
                "{operation:?} scale={scale:e} baked={baked}"
            );
            assert_eq!(
                topology.orientation_conflicts, 0,
                "{operation:?} scale={scale:e} baked={baked}"
            );
            let scale64 = f64::from(scale);
            let normalized_volume = topology.absolute_volume() / scale64.powi(3);
            let control_volume = control.diagnostics.output.absolute_volume();
            assert!(
                (normalized_volume - control_volume).abs() <= 2.0e-7,
                "{operation:?} scale={scale:e} baked={baked}: normalized={normalized_volume}, control={control_volume}"
            );
        }
    }
}

#[test]
fn uniform_instance_transform_extremes_match_baked_surface_geometry() {
    let unit = cube(1.0).unwrap();
    let engine = Engine::default();
    for scale in [
        1.0e-20_f32,
        1.0e-14,
        1.0e-8,
        1.0e10,
        1.0e13,
        1.0e20,
        1.0e30,
        f32::MAX,
    ] {
        let translation = Vec3::new(0.25 * scale, 0.0, 0.0);
        let baked_a = Mesh::new(
            unit.vertices()
                .iter()
                .map(|&position| (Vec3::from(position) * scale).to_array())
                .collect(),
            unit.triangles().to_vec(),
        )
        .unwrap();
        let baked_b = Mesh::new(
            baked_a
                .vertices()
                .iter()
                .map(|&position| (Vec3::from(position) + translation).to_array())
                .collect(),
            unit.triangles().to_vec(),
        )
        .unwrap();
        for operation in [
            BooleanOperation::Difference,
            BooleanOperation::Union,
            BooleanOperation::Intersection,
        ] {
            let request = BooleanRequest {
                operation,
                backend: Backend::Cpu,
                ..BooleanRequest::default()
            };
            let transformed = engine
                .boolean_instances(
                    MeshInstance::with_transform(&unit, Mat4::from_scale(Vec3::splat(scale))),
                    MeshInstance::with_transform(
                        &unit,
                        Mat4::from_translation(translation) * Mat4::from_scale(Vec3::splat(scale)),
                    ),
                    request,
                )
                .unwrap();
            let baked = engine.boolean(&baked_a, &baked_b, request).unwrap();
            assert_eq!(
                transformed.mesh, baked.mesh,
                "{operation:?} scale={scale:e}"
            );
            assert_eq!(
                transformed.triangle_provenance, baked.triangle_provenance,
                "{operation:?} scale={scale:e}"
            );
            assert_eq!(
                transformed.diagnostics.output, baked.diagnostics.output,
                "{operation:?} scale={scale:e}"
            );
        }
    }
}

#[test]
fn disparate_uniform_instance_scales_match_baked_nested_and_disjoint_geometry() {
    let unit = cube(1.0).unwrap();
    let engine = Engine::default();
    let small_scale = 1.0e-20_f32;
    let large_scale = 1.0e20_f32;
    let baked = |scale: f32, translation: Vec3| {
        Mesh::new(
            unit.vertices()
                .iter()
                .map(|&position| (Vec3::from(position) * scale + translation).to_array())
                .collect(),
            unit.triangles().to_vec(),
        )
        .unwrap()
    };
    for large_translation in [Vec3::ZERO, Vec3::new(2.0e20, 0.0, 0.0)] {
        for (a_scale, a_translation, b_scale, b_translation) in [
            (small_scale, Vec3::ZERO, large_scale, large_translation),
            (large_scale, large_translation, small_scale, Vec3::ZERO),
        ] {
            let baked_a = baked(a_scale, a_translation);
            let baked_b = baked(b_scale, b_translation);
            for operation in [
                BooleanOperation::Difference,
                BooleanOperation::Union,
                BooleanOperation::Intersection,
            ] {
                let request = BooleanRequest {
                    operation,
                    backend: Backend::Cpu,
                    ..BooleanRequest::default()
                };
                let transformed = engine
                    .boolean_instances(
                        MeshInstance::with_transform(
                            &unit,
                            Mat4::from_translation(a_translation)
                                * Mat4::from_scale(Vec3::splat(a_scale)),
                        ),
                        MeshInstance::with_transform(
                            &unit,
                            Mat4::from_translation(b_translation)
                                * Mat4::from_scale(Vec3::splat(b_scale)),
                        ),
                        request,
                    )
                    .unwrap();
                let baked = engine.boolean(&baked_a, &baked_b, request).unwrap();
                assert_eq!(
                    transformed.mesh, baked.mesh,
                    "{operation:?} A={a_scale:e}@{a_translation:?} B={b_scale:e}@{b_translation:?}"
                );
                assert_eq!(
                    transformed.triangle_provenance, baked.triangle_provenance,
                    "{operation:?} A={a_scale:e}@{a_translation:?} B={b_scale:e}@{b_translation:?}"
                );
                assert_eq!(
                    transformed.diagnostics.output, baked.diagnostics.output,
                    "{operation:?} A={a_scale:e}@{a_translation:?} B={b_scale:e}@{b_translation:?}"
                );
            }
        }
    }
}

#[test]
fn equal_column_length_shear_is_rejected_by_surface_instances() {
    let a = cube(1.0).unwrap();
    let b = cube(1.0).unwrap();
    let shear = Mat4::from_cols_array(&[
        1.0, 0.0, 0.0, 0.0, 0.6, 0.8, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]);
    let error = Engine::default()
        .boolean_instances(
            MeshInstance::with_transform(&a, shear),
            MeshInstance::translated(&b, Vec3::splat(3.0)),
            BooleanRequest {
                backend: Backend::Cpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap_err();
    assert!(matches!(error, crater::Error::UnsupportedTransform));
}

#[test]
fn instance_transform_with_overflowing_world_bounds_is_rejected() {
    let a = cube(1.0).unwrap();
    let b = cube(1.0).unwrap();
    let overflow = Mat4::from_translation(Vec3::new(f32::MAX, 0.0, 0.0))
        * Mat4::from_scale(Vec3::splat(f32::MAX));
    let error = Engine::default()
        .boolean_instances(
            MeshInstance::with_transform(&a, overflow),
            MeshInstance::new(&b),
            BooleanRequest {
                backend: Backend::Cpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap_err();
    assert!(matches!(error, crater::Error::UnsupportedTransform));
}

#[test]
fn reflected_instance_extremes_match_baked_attributes_and_provenance() {
    fn bake_reflected(source: &Mesh, scale: f32, translation: Vec3) -> Mesh {
        let reflect = |direction: [f32; 3]| {
            let direction = Vec3::from(direction);
            Vec3::new(-direction.x, direction.y, direction.z).to_array()
        };
        let source_attributes = source.attributes();
        let attributes = MeshAttributes {
            normals: source_attributes
                .normals
                .as_ref()
                .map(|normals| normals.iter().copied().map(reflect).collect()),
            tangents: source_attributes.tangents.as_ref().map(|tangents| {
                tangents
                    .iter()
                    .map(|tangent| {
                        let direction = reflect([tangent[0], tangent[1], tangent[2]]);
                        [direction[0], direction[1], direction[2], -tangent[3]]
                    })
                    .collect()
            }),
            tex_coords_0: source_attributes.tex_coords_0.clone(),
            colors_0: source_attributes.colors_0.clone(),
        };
        Mesh::new_with_attributes(
            source
                .vertices()
                .iter()
                .map(|&position| {
                    let position = Vec3::from(position);
                    (Vec3::new(-position.x, position.y, position.z) * scale + translation)
                        .to_array()
                })
                .collect(),
            source.triangles().to_vec(),
            attributes,
            source.triangle_materials().map(<[u32]>::to_vec),
        )
        .unwrap()
    }

    let a = attributed_cube(1.0, 11);
    let b = attributed_cube(1.0, 29);
    let engine = Engine::default();
    for scale in [1.0e-20_f32, 1.0e20] {
        let translation = Vec3::new(0.25 * scale, 0.0, 0.0);
        let reflected_scale = Mat4::from_scale(Vec3::new(-scale, scale, scale));
        let baked_a = bake_reflected(&a, scale, Vec3::ZERO);
        let baked_b = bake_reflected(&b, scale, translation);
        for operation in [
            BooleanOperation::Difference,
            BooleanOperation::Union,
            BooleanOperation::Intersection,
        ] {
            let request = BooleanRequest {
                operation,
                backend: Backend::Cpu,
                ..BooleanRequest::default()
            };
            let transformed = engine
                .boolean_instances(
                    MeshInstance::with_transform(&a, reflected_scale),
                    MeshInstance::with_transform(
                        &b,
                        Mat4::from_translation(translation) * reflected_scale,
                    ),
                    request,
                )
                .unwrap();
            let baked = engine.boolean(&baked_a, &baked_b, request).unwrap();
            assert_eq!(
                transformed.mesh, baked.mesh,
                "{operation:?} reflected scale={scale:e}"
            );
            assert_eq!(
                transformed.triangle_provenance, baked.triangle_provenance,
                "{operation:?} reflected scale={scale:e}"
            );
            assert_eq!(
                transformed.diagnostics.output, baked.diagnostics.output,
                "{operation:?} reflected scale={scale:e}"
            );
        }
    }
}

#[test]
fn normal_scale_surface_output_remains_byte_exact() {
    let a = deformed_sphere(1.0, 32, 20).unwrap();
    let b = uv_sphere(0.82, 28, 16).unwrap();
    let transform =
        Mat4::from_translation(Vec3::new(0.51, 0.08, -0.04)) * Mat4::from_rotation_y(0.31);
    // Baseline of the exact surface Boolean (exact predicates, implicit
    // points rounded once, no welds; `benchmarks/reports/EXACT_BOOLEAN_DESIGN.md`).
    // Vertex/triangle counts equal the former welded arrangement's; the
    // coordinates and triangulation are the exact construction's. The
    // fingerprint is independent of the thread count.
    // Two generated vertices lie on source-A edges with z exactly zero.
    // Their positive-zero bits are part of the golden for every operation.
    let expected = [
        (BooleanOperation::Union, 910, 1_816, 0x7822_ac44_8043_2e4c),
        (
            BooleanOperation::Difference,
            932,
            1_860,
            0xded7_b3d7_2a1d_e73c,
        ),
        (
            BooleanOperation::Intersection,
            524,
            1_044,
            0xf372_53f4_7cbe_1a0b,
        ),
    ];
    let actual = expected.map(|(operation, ..)| {
        let result = Engine::default()
            .boolean_instances(
                MeshInstance::new(&a),
                MeshInstance::with_transform(&b, transform),
                BooleanRequest {
                    operation,
                    backend: Backend::Cpu,
                    ..BooleanRequest::default()
                },
            )
            .unwrap();
        (
            operation,
            result.mesh.vertex_count(),
            result.mesh.triangle_count(),
            surface_result_fingerprint(&result),
        )
    });
    // Compared together so a change reports every operation at once.
    assert_eq!(actual, expected);
}

#[test]
fn curved_cutter_preserves_a_closed_triangle_surface() {
    let a = cube(2.0).unwrap();
    let b = uv_sphere(0.85, 20, 12).unwrap();
    let result = Engine::default()
        .boolean_instances(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::new(0.65, 0.07, 0.03)),
            BooleanRequest {
                operation: BooleanOperation::Difference,
                backend: Backend::Cpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap();

    assert!(result.mesh.triangle_count() > a.triangle_count());
    assert!(
        result.diagnostics.output.is_closed_manifold(),
        "{:#?}",
        result.diagnostics.output
    );
    let volume = result.diagnostics.output.absolute_volume();
    assert!(volume > 0.0 && volume < 8.0, "volume={volume}");

    let provenance = result.triangle_provenance.as_ref().unwrap();
    for source_triangle in [10_u32, 11] {
        let output_triangle = provenance
            .iter()
            .position(|provenance| {
                provenance.operand == BooleanOperand::A
                    && provenance.source_triangle == source_triangle
            })
            .expect("the untouched negative-X face must remain in the result");
        let output_positions = result.mesh.triangles()[output_triangle]
            .map(|index| result.mesh.vertices()[index as usize]);
        let source_positions =
            a.triangles()[source_triangle as usize].map(|index| a.vertices()[index as usize]);
        assert_eq!(output_positions, source_positions);
    }
}

#[test]
fn dense_curved_intersections_triangulate_skinny_local_fragments() {
    let a = cube(2.0).unwrap();
    let b = uv_sphere(0.85, 96, 56).unwrap();
    let transform = Mat4::from_translation(Vec3::new(0.65, 0.07, 0.03));
    let result = Engine::default()
        .boolean_instances(
            MeshInstance::new(&a),
            MeshInstance::with_transform(&b, transform),
            BooleanRequest {
                operation: BooleanOperation::Difference,
                backend: Backend::Cpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap();

    assert!(result.mesh.triangle_count() > a.triangle_count());
    assert!(
        result.diagnostics.output.is_closed_manifold(),
        "{:#?}",
        result.diagnostics.output
    );
}

#[test]
fn dense_curved_surfaces_stitch_the_complete_intersection_loop() {
    let a = deformed_sphere(1.0, 96, 56).unwrap();
    let b = uv_sphere(0.82, 72, 40).unwrap();
    let engine = Engine::default();
    let operations = [
        BooleanOperation::Union,
        BooleanOperation::Difference,
        BooleanOperation::Intersection,
    ];
    let volume_a = a.topology_report().absolute_volume();
    let volume_b = b.topology_report().absolute_volume();
    for translation in [
        Vec3::new(0.2, 0.04, -0.03),
        Vec3::new(0.55, 0.08, 0.0),
        Vec3::new(1.35, -0.06, 0.04),
        Vec3::new(1.72, 0.02, -0.02),
    ] {
        let transform = Mat4::from_translation(translation);
        let mut volumes = [0.0_f64; 3];
        for (index, operation) in operations.into_iter().enumerate() {
            let result = engine
                .boolean_instances(
                    MeshInstance::new(&a),
                    MeshInstance::with_transform(&b, transform),
                    BooleanRequest {
                        operation,
                        backend: Backend::Cpu,
                        ..BooleanRequest::default()
                    },
                )
                .unwrap();

            // B's theta = pi meridian lies at z = -r*sin(pi_f32), 1.4e-8 off
            // A's z = 0 meridian: the exact arrangement has seam edges that
            // short (see `assert_exact_closed`).
            assert_exact_closed(
                &result,
                &format!("translation={translation:?}, {operation:?}"),
            );
            volumes[index] = result.diagnostics.output.absolute_volume();
        }
        assert!((volumes[1] + volumes[2] - volume_a).abs() < 1.0e-3);
        assert!((volumes[0] + volumes[2] - volume_a - volume_b).abs() < 1.0e-3);
    }
}

#[test]
fn coarse_dense_surface_tangent_ribbon_is_watertight() {
    let a = deformed_sphere(1.0, 32, 16).unwrap();
    let b = uv_sphere(0.82, 160, 96).unwrap();
    let result = Engine::default()
        .boolean_instances(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::new(0.476_713_72, 0.023_960_054, 0.022_040_777)),
            BooleanRequest {
                operation: BooleanOperation::Difference,
                backend: Backend::Cpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap();

    assert!(
        result.diagnostics.output.is_closed_manifold(),
        "{:#?}",
        result.diagnostics.output
    );
    assert_eq!(result.diagnostics.output.boundary_edges, 0);
}

#[test]
fn coarse_dense_surface_10000_pose_endpoint_constraint_regression() {
    let a = deformed_sphere(1.0, 32, 16).unwrap();
    let b = uv_sphere(0.82, 160, 96).unwrap();
    let translation = Vec3::new(0.516_441_94, 0.076_310_66, -0.022_847_166);
    let engine = Engine::default();
    let mut volumes = [0.0; 3];

    for (index, operation) in [
        BooleanOperation::Union,
        BooleanOperation::Difference,
        BooleanOperation::Intersection,
    ]
    .into_iter()
    .enumerate()
    {
        let result = engine
            .boolean_instances(
                MeshInstance::new(&a),
                MeshInstance::translated(&b, translation),
                BooleanRequest {
                    operation,
                    backend: Backend::Cpu,
                    ..BooleanRequest::default()
                },
            )
            .unwrap();
        assert!(
            result.diagnostics.output.is_closed_manifold(),
            "{operation:?}: {:#?}",
            result.diagnostics.output
        );
        volumes[index] = result.diagnostics.output.absolute_volume();
    }

    let volume_a = a.topology_report().absolute_volume();
    let volume_b = b.topology_report().absolute_volume();
    assert!((volumes[1] - 2.424_360_200_152_06).abs() < 1.0e-7);
    assert!((volumes[1] + volumes[2] - volume_a).abs() < 1.0e-4);
    assert!((volumes[0] + volumes[2] - volume_a - volume_b).abs() < 1.0e-4);
}

#[test]
fn medium_dense_surface_difference_is_watertight_and_volume_accurate() {
    let a = deformed_sphere(1.0, 160, 96).unwrap();
    let b = uv_sphere(0.82, 160, 96).unwrap();
    let result = Engine::default()
        .boolean_instances(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::new(0.55, 0.08, 0.0)),
            BooleanRequest {
                operation: BooleanOperation::Difference,
                backend: Backend::Cpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap();

    assert!(result.mesh.triangle_count() > 42_000);
    // Same 1.4e-8 meridian offset as in
    // `dense_curved_surfaces_stitch_the_complete_intersection_loop`.
    assert_exact_closed(&result, "medium dense difference");
    let volume = result.diagnostics.output.absolute_volume();
    assert!(
        (volume - 2.564_476_953_941_124_7).abs() < 1.0e-7,
        "volume={volume:.15}"
    );
}

#[test]
fn medium_dense_surface_moving_poses_are_watertight() {
    let a = deformed_sphere(1.0, 160, 96).unwrap();
    let b = uv_sphere(0.82, 160, 96).unwrap();
    let engine = Engine::default();

    for translation in [
        Vec3::new(0.607_983_4, 0.067_558_676, 0.029_961_495),
        Vec3::new(0.602_109_8, 0.009_649_675, -0.029_654_05),
    ] {
        let result = engine
            .boolean_instances(
                MeshInstance::new(&a),
                MeshInstance::translated(&b, translation),
                BooleanRequest {
                    operation: BooleanOperation::Difference,
                    backend: Backend::Cpu,
                    ..BooleanRequest::default()
                },
            )
            .unwrap();

        let mut edge_uses = std::collections::HashMap::<(u32, u32), Vec<(usize, [u32; 2])>>::new();
        for (triangle_index, triangle) in result.mesh.triangles().iter().enumerate() {
            for edge in [
                [triangle[0], triangle[1]],
                [triangle[1], triangle[2]],
                [triangle[2], triangle[0]],
            ] {
                let key = if edge[0] < edge[1] {
                    (edge[0], edge[1])
                } else {
                    (edge[1], edge[0])
                };
                edge_uses
                    .entry(key)
                    .or_default()
                    .push((triangle_index, edge));
            }
        }
        let provenance = result.triangle_provenance.as_deref().unwrap();
        let defects = edge_uses
            .iter()
            .filter(|entry| {
                let (&(a, b), incidents) = *entry;
                incidents.len() != 2
                    || incidents
                        .iter()
                        .map(|(_, edge)| if edge == &[a, b] { 1 } else { -1 })
                        .sum::<i32>()
                        != 0
            })
            .map(|(&(first, second), incidents)| {
                (
                    [
                        result.mesh.vertices()[first as usize],
                        result.mesh.vertices()[second as usize],
                    ],
                    incidents
                        .iter()
                        .map(|&(triangle, edge)| (triangle, edge, provenance[triangle]))
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>();

        assert!(
            result.diagnostics.output.is_closed_manifold(),
            "translation={translation:?}: {:#?}\ndefects={defects:#?}",
            result.diagnostics.output,
        );
    }
}

#[test]
#[ignore = "million-triangle release regression; run explicitly"]
fn huge_dense_surface_difference_is_watertight_and_volume_accurate() {
    let a = deformed_sphere(1.0, 512, 512).unwrap();
    let b = uv_sphere(0.82, 512, 512).unwrap();
    let result = Engine::default()
        .boolean_instances(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::new(0.55, 0.08, 0.0)),
            BooleanRequest {
                operation: BooleanOperation::Difference,
                backend: Backend::Cpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap();

    assert!(result.mesh.triangle_count() > 705_000);
    assert!(
        result.diagnostics.output.is_closed_manifold(),
        "{:#?}",
        result.diagnostics.output
    );
    let volume = result.diagnostics.output.absolute_volume();
    assert!(
        (volume - 2.566_384_393_476_896_6).abs() < 1.0e-7,
        "volume={volume:.15}"
    );
}

#[test]
#[ignore = "million-triangle moving-pose release regression; run explicitly"]
fn huge_dense_surface_moving_pose_is_watertight() {
    let a = deformed_sphere(1.0, 512, 512).unwrap();
    let b = uv_sphere(0.82, 512, 512).unwrap();
    let engine = Engine::default();
    for translation in [
        Vec3::new(0.480_717_96, 0.019_999_996, 0.025_980_761),
        Vec3::new(0.497_890_2, 0.009_649_675, 0.029_654_05),
    ] {
        let result = engine
            .boolean_instances(
                MeshInstance::new(&a),
                MeshInstance::translated(&b, translation),
                BooleanRequest {
                    operation: BooleanOperation::Difference,
                    backend: Backend::Cpu,
                    ..BooleanRequest::default()
                },
            )
            .unwrap();

        let mut edge_uses = std::collections::HashMap::<(u32, u32), Vec<(usize, [u32; 2])>>::new();
        for (triangle_index, triangle) in result.mesh.triangles().iter().enumerate() {
            for edge in [
                [triangle[0], triangle[1]],
                [triangle[1], triangle[2]],
                [triangle[2], triangle[0]],
            ] {
                let key = if edge[0] < edge[1] {
                    (edge[0], edge[1])
                } else {
                    (edge[1], edge[0])
                };
                edge_uses
                    .entry(key)
                    .or_default()
                    .push((triangle_index, edge));
            }
        }
        let provenance = result.triangle_provenance.as_deref().unwrap();
        let defects = edge_uses
            .iter()
            .filter(|(_, incidents)| incidents.len() != 2)
            .map(|(&(first, second), incidents)| {
                (
                    [
                        result.mesh.vertices()[first as usize],
                        result.mesh.vertices()[second as usize],
                    ],
                    incidents
                        .iter()
                        .map(|&(triangle, edge)| (triangle, edge, provenance[triangle]))
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>();
        assert!(
            result.diagnostics.output.is_closed_manifold(),
            "translation={translation:?}: {:#?}\ndefects={defects:#?}",
            result.diagnostics.output,
        );
    }
}

#[test]
#[ignore = "multi-million-triangle release regression; run explicitly"]
fn giant_dense_surface_difference_is_watertight_and_volume_accurate() {
    let a = deformed_sphere(1.0, 1152, 1152).unwrap();
    let b = uv_sphere(0.82, 1152, 1152).unwrap();
    let result = Engine::default()
        .boolean_instances(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::new(0.55, 0.08, 0.0)),
            BooleanRequest {
                operation: BooleanOperation::Difference,
                backend: Backend::Cpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap();

    assert!(result.mesh.triangle_count() > 3_547_000);
    assert!(
        result.diagnostics.output.is_closed_manifold(),
        "{:#?}",
        result.diagnostics.output
    );
    let volume = result.diagnostics.output.absolute_volume();
    assert!(
        (volume - 2.566_494_054_633_761).abs() < 1.0e-7,
        "volume={volume:.15}"
    );
}

#[test]
#[ignore = "multi-million-triangle moving-pose release regression; run explicitly"]
fn giant_dense_surface_moving_pose_is_watertight() {
    let a = deformed_sphere(1.0, 1152, 1152).unwrap();
    let b = uv_sphere(0.82, 1152, 1152).unwrap();
    let engine = Engine::default();
    let mut failures = Vec::new();
    for translation in [
        Vec3::new(0.486_737_94, 0.015_515_761, 0.029_042_315),
        Vec3::new(0.492_016_58, 0.067_558_677, -0.029_961_495),
        Vec3::new(0.504_298_57, 0.072_830_538, -0.028_132_564),
        Vec3::new(0.518_451_5, 0.076_758_31, -0.021_743_784),
        Vec3::new(0.625_020_15, 0.053_892_21, 0.019_541_174),
        Vec3::new(0.482_108_47, 0.061_158_56, -0.026_934_136),
        Vec3::new(0.484_270_22, 0.017_198_712, 0.028_101_068),
    ] {
        let result = engine
            .boolean_instances(
                MeshInstance::new(&a),
                MeshInstance::translated(&b, translation),
                BooleanRequest {
                    operation: BooleanOperation::Difference,
                    backend: Backend::Cpu,
                    ..BooleanRequest::default()
                },
            )
            .unwrap();

        let topology = &result.diagnostics.output;
        let volume = topology.absolute_volume();
        if !topology.is_closed_manifold() || !(2.3..2.8).contains(&volume) {
            failures.push(format!(
                "translation={translation:?}, volume={volume:.15}: {topology:#?}"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[ignore = "slow multi-million-triangle reference-classifier regression; run explicitly"]
fn giant_dense_surface_tangent_pose_matches_reference_classifier() {
    let a = deformed_sphere(1.0, 1152, 1152).unwrap();
    let b = uv_sphere(0.82, 1152, 1152).unwrap();
    let translation = Vec3::new(0.486_737_94, 0.015_515_761, 0.029_042_315);
    let result = Engine::builder()
        .surface_region_classification(false)
        .build()
        .boolean_instances(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, translation),
            BooleanRequest {
                operation: BooleanOperation::Difference,
                backend: Backend::Cpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap();

    assert!(
        result.diagnostics.output.is_closed_manifold(),
        "translation={translation:?}: {:#?}",
        result.diagnostics.output
    );
}

#[test]
fn disjoint_non_manifold_surface_is_accepted_and_preserved_exactly() {
    // Four faces share edge 0-1. Surface Boolean must not reject or silently
    // repair caller topology when no intersection requires a local split.
    let non_manifold = Mesh::new(
        vec![
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4], [1, 0, 5]],
    )
    .unwrap();
    assert_eq!(non_manifold.topology_report().non_manifold_edges, 1);
    let distant = cube(0.5).unwrap();
    let result = Engine::default()
        .boolean_instances(
            MeshInstance::new(&non_manifold),
            MeshInstance::translated(&distant, Vec3::new(5.0, 0.0, 0.0)),
            BooleanRequest {
                operation: BooleanOperation::Union,
                backend: Backend::Cpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap();

    assert_eq!(
        &result.mesh.vertices()[..non_manifold.vertex_count()],
        non_manifold.vertices()
    );
    assert_eq!(
        &result.mesh.triangles()[..non_manifold.triangle_count()],
        non_manifold.triangles()
    );
    assert_eq!(result.diagnostics.output.non_manifold_edges, 1);
}

#[test]
fn transformed_cube_sweep_remains_watertight_and_set_consistent() {
    let a = cube(2.0).unwrap();
    let b = cube(1.45).unwrap();
    let engine = Engine::default();
    let volume_a = 8.0_f64;
    let volume_b = f64::from(1.45_f32.powi(3));

    for step in 0..24 {
        let t = step as f32 / 23.0;
        let transform = Mat4::from_translation(Vec3::new(
            -0.72 + t * 1.44,
            0.19 * (t * 11.0).sin(),
            -0.16 + 0.31 * t,
        )) * Mat4::from_rotation_y(0.07 + 0.83 * t)
            * Mat4::from_rotation_x(0.11 + 0.39 * t);
        let run = |operation| {
            engine
                .boolean_instances(
                    MeshInstance::new(&a),
                    MeshInstance::with_transform(&b, transform),
                    BooleanRequest {
                        operation,
                        backend: Backend::Cpu,
                        ..BooleanRequest::default()
                    },
                )
                .unwrap()
        };
        let difference = run(BooleanOperation::Difference);
        let intersection = run(BooleanOperation::Intersection);
        let union = run(BooleanOperation::Union);
        for (name, result) in [
            ("difference", &difference),
            ("intersection", &intersection),
            ("union", &union),
        ] {
            assert!(
                result.diagnostics.output.is_closed_manifold(),
                "step {step} {name}: {:#?}",
                result.diagnostics.output
            );
        }
        let difference_volume = difference.diagnostics.output.absolute_volume();
        let intersection_volume = intersection.diagnostics.output.absolute_volume();
        let union_volume = union.diagnostics.output.absolute_volume();
        assert!(
            (difference_volume + intersection_volume - volume_a).abs() < 2.0e-4,
            "step {step}: A identity failed: difference={difference_volume}, intersection={intersection_volume}"
        );
        assert!(
            (union_volume + intersection_volume - volume_a - volume_b).abs() < 2.0e-4,
            "step {step}: union identity failed: union={union_volume}, intersection={intersection_volume}"
        );
    }
}

#[test]
fn connected_region_classifier_matches_reference_surface_geometry() {
    let reference = Engine::builder()
        .surface_region_classification(false)
        .build();
    let optimized = Engine::builder()
        .surface_region_classification(true)
        .build();
    let a = deformed_sphere(1.0, 32, 20).unwrap();
    let b = uv_sphere(0.82, 28, 16).unwrap();
    for operation in [
        BooleanOperation::Union,
        BooleanOperation::Difference,
        BooleanOperation::Intersection,
    ] {
        let transform =
            Mat4::from_translation(Vec3::new(0.51, 0.08, -0.04)) * Mat4::from_rotation_y(0.31);
        let request = BooleanRequest {
            operation,
            backend: Backend::Cpu,
            ..BooleanRequest::default()
        };
        let control = reference
            .boolean_instances(
                MeshInstance::new(&a),
                MeshInstance::with_transform(&b, transform),
                request,
            )
            .unwrap();
        let candidate = optimized
            .boolean_instances(
                MeshInstance::new(&a),
                MeshInstance::with_transform(&b, transform),
                request,
            )
            .unwrap();

        assert_eq!(
            canonical_surface_triangles(&candidate),
            canonical_surface_triangles(&control),
            "{operation:?}"
        );
        let candidate_topology = &candidate.diagnostics.output;
        let control_topology = &control.diagnostics.output;
        assert_eq!(
            candidate_topology.vertex_count,
            control_topology.vertex_count
        );
        assert_eq!(
            candidate_topology.triangle_count,
            control_topology.triangle_count
        );
        assert_eq!(
            candidate_topology.degenerate_triangles,
            control_topology.degenerate_triangles
        );
        assert_eq!(
            candidate_topology.boundary_edges,
            control_topology.boundary_edges
        );
        assert_eq!(
            candidate_topology.non_manifold_edges,
            control_topology.non_manifold_edges
        );
        assert_eq!(
            candidate_topology.orientation_conflicts,
            control_topology.orientation_conflicts
        );
        assert!(
            (candidate_topology.signed_volume - control_topology.signed_volume).abs()
                < f64::EPSILON * 32.0
        );
    }
}

#[test]
fn surface_boolean_interpolates_attributes_and_retains_face_provenance() {
    let a = attributed_cube(2.0, 11);
    let b = attributed_cube(1.6, 29);
    let transform = Mat4::from_translation(Vec3::new(0.45, 0.1, 0.2))
        * Mat4::from_rotation_y(0.37)
        * Mat4::from_rotation_x(0.23);
    let result = Engine::default()
        .boolean_instances(
            MeshInstance::new(&a),
            MeshInstance::with_transform(&b, transform),
            BooleanRequest {
                operation: BooleanOperation::Difference,
                backend: Backend::Cpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap();

    let attributes = result.mesh.attributes();
    assert_eq!(
        attributes.normals.as_ref().unwrap().len(),
        result.mesh.vertex_count()
    );
    assert_eq!(
        attributes.tex_coords_0.as_ref().unwrap().len(),
        result.mesh.vertex_count()
    );
    assert!(
        attributes
            .normals
            .as_ref()
            .unwrap()
            .iter()
            .all(|normal| (Vec3::from(*normal).length() - 1.0).abs() < 1.0e-5)
    );
    assert!(
        attributes
            .tex_coords_0
            .as_ref()
            .unwrap()
            .iter()
            .flatten()
            .all(|component| (-1.0e-5..=1.00001).contains(component))
    );

    let provenance = result.triangle_provenance.as_ref().unwrap();
    assert_eq!(provenance.len(), result.mesh.triangle_count());
    assert!(
        provenance
            .iter()
            .any(|entry| entry.operand == BooleanOperand::A)
    );
    assert!(
        provenance
            .iter()
            .any(|entry| entry.operand == BooleanOperand::B)
    );
    assert!(provenance.iter().all(|entry| {
        entry.material_id
            == Some(match entry.operand {
                BooleanOperand::A => 11,
                BooleanOperand::B => 29,
            })
    }));
    assert_eq!(
        result.mesh.triangle_materials().unwrap(),
        provenance
            .iter()
            .map(|entry| entry.material_id.unwrap())
            .collect::<Vec<_>>()
    );
}

type CanonicalSurfaceTriangle = ([[u32; 3]; 3], u8, u32, Option<u32>);

fn surface_result_fingerprint(result: &crater::BooleanResult) -> u64 {
    fn feed(hash: &mut u64, bytes: &[u8]) {
        for &byte in bytes {
            *hash ^= u64::from(byte);
            *hash = hash.wrapping_mul(0x100_0000_01b3);
        }
    }

    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for vertex in result.mesh.vertices() {
        for component in vertex.map(f32::to_bits) {
            feed(&mut hash, &component.to_le_bytes());
        }
    }
    for triangle in result.mesh.triangles() {
        for index in triangle {
            feed(&mut hash, &index.to_le_bytes());
        }
    }
    for provenance in result.triangle_provenance.as_ref().unwrap() {
        feed(
            &mut hash,
            &[match provenance.operand {
                BooleanOperand::A => 0,
                BooleanOperand::B => 1,
            }],
        );
        feed(&mut hash, &provenance.source_triangle.to_le_bytes());
        match provenance.material_id {
            Some(material) => {
                feed(&mut hash, &[1]);
                feed(&mut hash, &material.to_le_bytes());
            }
            None => feed(&mut hash, &[0]),
        }
    }
    hash
}

fn canonical_surface_triangles(
    result: &crater::BooleanResult,
) -> Vec<CanonicalSurfaceTriangle> {
    let provenance = result.triangle_provenance.as_ref().unwrap();
    let mut triangles = result
        .mesh
        .triangles()
        .iter()
        .zip(provenance)
        .map(|(triangle, provenance)| {
            let mut vertices =
                triangle.map(|index| result.mesh.vertices()[index as usize].map(f32::to_bits));
            vertices.sort_unstable();
            (
                vertices,
                match provenance.operand {
                    BooleanOperand::A => 0,
                    BooleanOperand::B => 1,
                },
                provenance.source_triangle,
                provenance.material_id,
            )
        })
        .collect::<Vec<_>>();
    triangles.sort_unstable();
    triangles
}

fn attributed_cube(size: f32, material: u32) -> Mesh {
    let source = cube(size).unwrap();
    let attributes = MeshAttributes {
        normals: Some(
            source
                .vertices()
                .iter()
                .map(|position| Vec3::from(*position).normalize().to_array())
                .collect(),
        ),
        tangents: Some(
            source
                .vertices()
                .iter()
                .map(|position| {
                    let normal = Vec3::from(*position).normalize();
                    let tangent = Vec3::Y.cross(normal).normalize();
                    [tangent.x, tangent.y, tangent.z, 1.0]
                })
                .collect(),
        ),
        tex_coords_0: Some(
            source
                .vertices()
                .iter()
                .map(|position| {
                    let position = Vec3::from(*position) / size + Vec3::splat(0.5);
                    [position.x, position.y]
                })
                .collect(),
        ),
        colors_0: Some(vec![[1.0, 0.5, 0.25, 1.0]; source.vertex_count()]),
    };
    Mesh::new_with_attributes(
        source.vertices().to_vec(),
        source.triangles().to_vec(),
        attributes,
        Some(vec![material; source.triangle_count()]),
    )
    .unwrap()
}

/// Closed, consistently oriented two-manifold output of the exact surface
/// Boolean. Facets below the shared relative-area contract
/// (`degenerate_triangles`) are allowed only as needles whose shortest edge
/// is under 2^-20 of their longest: those are edges of the exact
/// arrangement itself (two distinct cut points closer than that), which no
/// triangulation avoids without moving vertices, i.e. without the tolerance
/// welds the exact Boolean removed. Every facet keeps a nonzero area.
fn assert_exact_closed(result: &crater::BooleanResult, context: &str) {
    let report = &result.diagnostics.output;
    assert_eq!(report.boundary_edges, 0, "{context}: {report:#?}");
    assert_eq!(report.non_manifold_edges, 0, "{context}: {report:#?}");
    assert_eq!(report.orientation_conflicts, 0, "{context}: {report:#?}");
    let vertices = result.mesh.vertices();
    let mut slivers = 0;
    for triangle in result.mesh.triangles() {
        let p = triangle.map(|index| vertices[index as usize].map(f64::from));
        let edge = |a: [f64; 3], b: [f64; 3]| [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let squared = |d: [f64; 3]| d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let (ab, ac, bc) = (edge(p[0], p[1]), edge(p[0], p[2]), edge(p[1], p[2]));
        let normal = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let lengths = [squared(ab), squared(ac), squared(bc)];
        let longest = lengths.into_iter().fold(0.0, f64::max);
        let shortest = lengths.into_iter().fold(f64::INFINITY, f64::min);
        assert!(squared(normal) > 0.0, "{context}: zero-area facet {p:?}");
        if squared(normal) <= longest * longest * 1.0e-12 {
            slivers += 1;
            assert!(
                shortest < longest * 2.0_f64.powi(-40),
                "{context}: avoidable sliver {p:?}"
            );
        }
    }
    assert_eq!(slivers, report.degenerate_triangles, "{context}");
}

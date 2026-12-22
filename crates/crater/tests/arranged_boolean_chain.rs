use std::collections::HashMap;
use std::time::Instant;

use crater::proximity::{
    SurfaceFidelityOptions, sampled_directed_surface_fidelity, sampled_symmetric_surface_fidelity,
};
use crater::{
    ArrangedBooleanChainError, ArrangedBooleanChainOptions, Backend, BooleanAlgorithm,
    BooleanOperation, BooleanRequest, BooleanStage, Engine, FillRule, Mat4, Mesh, MeshAttributes,
    MeshConcatenationOptions, MeshInstance, Quat, Vec3, concatenate_mesh_instances, primitives,
};

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

fn request() -> BooleanRequest {
    BooleanRequest {
        algorithm: BooleanAlgorithm::Surface,
        backend: Backend::Cpu,
        fill_rule_a: FillRule::EvenOdd,
        fill_rule_b: FillRule::EvenOdd,
        ..BooleanRequest::default()
    }
}

fn assert_certified(result: &crater::ArrangedBooleanChainResult, expected_volume: f64) {
    let topology = result.mesh.topology_report();
    assert!(topology.is_closed_manifold(), "{topology:#?}");
    assert_eq!(topology, result.report.output_topology);
    assert_eq!(result.report.arranged_boundary_edges, 0);
    assert!(result.report.certification.arrangement_complete);
    assert!(result.report.certification.fill_cycle_certified);
    assert!(result.report.certification.regularized_boundary_certified);
    assert!(result.report.certification.materialization_certified);
    assert!(result.report.certification.closed_oriented_two_manifold);
    assert!(result.report.certification.globally_self_intersection_free);
    assert!(
        (topology.signed_volume - expected_volume).abs() <= expected_volume.max(1.0) * 1.0e-6,
        "volume={}, expected={expected_volume}",
        topology.signed_volume
    );
    assert_eq!(
        result.report.triangle_provenance.len(),
        result.mesh.triangle_count()
    );
    assert!(result.report.triangle_provenance.iter().all(|entry| {
        entry.owner.input < result.report.input_topologies.len() as u32
            && entry.contributors.iter().all(|contribution| {
                contribution.source.input < result.report.input_topologies.len() as u32
            })
    }));
}

#[test]
fn one_stage_arrangement_supports_every_boolean_operation() -> TestResult {
    let base = primitives::cube(2.0)?;
    let operand = primitives::cube(2.0)?;
    for (operation, expected_volume) in [
        (BooleanOperation::Union, 12.0),
        (BooleanOperation::Difference, 4.0),
        (BooleanOperation::Intersection, 4.0),
    ] {
        let stages = [BooleanStage::translated(
            &operand,
            Vec3::new(1.0, 0.0, 0.0),
            operation,
        )];
        let result = Engine::default().boolean_chain_arranged(
            &base,
            &stages,
            request(),
            ArrangedBooleanChainOptions::default(),
        )?;
        let control = Engine::default().boolean_instances(
            MeshInstance::new(&base),
            MeshInstance::translated(&operand, Vec3::new(1.0, 0.0, 0.0)),
            BooleanRequest {
                operation,
                ..request()
            },
        )?;
        assert_certified(&result, expected_volume);
        // The arrangement and the exact pairwise surface Boolean triangulate
        // the same planar regions independently; compare the regions (area
        // per oriented plane) and the vertex positions, not the diagonals.
        let (arranged_planes, arranged_vertices) = planar_region_signature(&result.mesh);
        let (control_planes, control_vertices) = planar_region_signature(&control.mesh);
        assert_eq!(arranged_vertices, control_vertices, "{operation:?}");
        assert_eq!(
            arranged_planes.keys().collect::<Vec<_>>(),
            control_planes.keys().collect::<Vec<_>>(),
            "{operation:?}"
        );
        for (plane, area) in &arranged_planes {
            assert!(
                (area - control_planes[plane]).abs() <= 1.0e-12 * area.max(1.0),
                "{operation:?} plane {plane:?}: {area} vs {}",
                control_planes[plane]
            );
        }
        assert_eq!(result.report.input_topologies.len(), 2);
        assert_eq!(result.report.source_triangle_outputs.len(), 2);
        assert_eq!(
            result.report.source_triangle_outputs[0].len(),
            base.triangle_count()
        );
        assert_eq!(
            result.report.source_triangle_outputs[1].len(),
            operand.triangle_count()
        );
    }
    Ok(())
}

#[test]
fn three_input_mixed_program_is_left_associative() -> TestResult {
    let base = primitives::cube(2.0)?;
    let joined = primitives::cube(2.0)?;
    let cavity = primitives::cube(0.6)?;
    let stages = [
        BooleanStage::translated(&joined, Vec3::new(1.0, 0.0, 0.0), BooleanOperation::Union),
        BooleanStage::translated(
            &cavity,
            Vec3::new(0.5, 0.0, 0.0),
            BooleanOperation::Difference,
        ),
    ];
    let result = Engine::default().boolean_chain_arranged(
        &base,
        &stages,
        request(),
        ArrangedBooleanChainOptions::default(),
    )?;
    assert_certified(&result, 12.0 - 0.6_f64.powi(3));
    assert!(
        result
            .report
            .triangle_provenance
            .iter()
            .any(|entry| entry.owner.input == 2 && entry.output_reversed_from_owner)
    );
    let repeated = Engine::default().boolean_chain_arranged(
        &base,
        &stages,
        request(),
        ArrangedBooleanChainOptions::default(),
    )?;
    assert_eq!(repeated, result);
    Ok(())
}

#[test]
fn empty_intermediate_then_union_uses_the_restoring_input_as_owner() -> TestResult {
    let base = attributed_cube(2.0, 1_000)?;
    let subtractor = attributed_cube(2.0, 2_000)?;
    let restoring = attributed_cube(2.0, 3_000)?;
    let stages = [
        BooleanStage::new(&subtractor, BooleanOperation::Difference),
        BooleanStage::new(&restoring, BooleanOperation::Union),
    ];
    let sequential = Engine::default().boolean_chain(&base, &stages, request())?;
    let arranged = Engine::default().boolean_chain_arranged(
        &base,
        &stages,
        request(),
        ArrangedBooleanChainOptions::default(),
    )?;
    assert_certified(&arranged, 8.0);
    assert_eq!(
        canonical_triangle_geometry(&arranged.mesh),
        canonical_triangle_geometry(&sequential.mesh)
    );
    assert_eq!(
        arranged.mesh.triangle_materials(),
        sequential.mesh.triangle_materials()
    );
    assert!(
        arranged
            .report
            .triangle_provenance
            .iter()
            .all(|entry| entry.owner.input == 2)
    );
    assert!(
        arranged
            .mesh
            .triangle_materials()
            .unwrap()
            .iter()
            .all(|&material| (3_000..3_012).contains(&material))
    );
    Ok(())
}

#[test]
fn signed_zero_triangle_soup_is_a_closed_parity_cycle() -> TestResult {
    let tetrahedron = signed_zero_tetrahedron_soup()?;
    assert!(tetrahedron.topology_report().boundary_edges > 0);
    let cube = primitives::cube(2.0)?;
    let stages = [BooleanStage::translated(
        &cube,
        Vec3::new(4.0, 0.0, 0.0),
        BooleanOperation::Union,
    )];
    let result = Engine::default().boolean_chain_arranged(
        &tetrahedron,
        &stages,
        request(),
        ArrangedBooleanChainOptions::default(),
    )?;
    assert_certified(&result, 8.0 + 1.0 / 6.0);
    Ok(())
}

#[test]
fn transformed_attributed_inputs_map_provenance_to_original_ids() -> TestResult {
    let base = attributed_cube(2.0, 1000)?;
    let operand = attributed_cube(1.6, 2000)?;
    let base_transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(1.1),
        Quat::from_rotation_z(0.17),
        Vec3::new(-0.15, 0.1, 0.05),
    );
    let operand_transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(0.9),
        Quat::from_rotation_y(-0.23),
        Vec3::new(4.0, -0.08, 0.12),
    );
    let stages = [BooleanStage::with_transform(
        &operand,
        operand_transform,
        BooleanOperation::Union,
    )];
    let result = Engine::default().boolean_chain_arranged_instances(
        MeshInstance::with_transform(&base, base_transform),
        &stages,
        request(),
        ArrangedBooleanChainOptions::default(),
    )?;
    assert!(result.mesh.topology_report().is_closed_manifold());
    let materials = result.mesh.triangle_materials().unwrap();
    for (output, provenance) in result.report.triangle_provenance.iter().enumerate() {
        let source_mesh = if provenance.owner.input == 0 {
            &base
        } else {
            &operand
        };
        assert!((provenance.owner.triangle as usize) < source_mesh.triangle_count());
        assert_eq!(
            materials[output],
            source_mesh.triangle_materials().unwrap()[provenance.owner.triangle as usize]
        );
        assert!(provenance.contributors.iter().all(|contribution| {
            let triangle_count = if contribution.source.input == 0 {
                base.triangle_count()
            } else {
                operand.triangle_count()
            };
            contribution.source.input <= 1
                && (contribution.source.triangle as usize) < triangle_count
        }));
    }
    assert!(result.mesh.attributes().normals.is_some());
    assert!(result.mesh.attributes().tangents.is_some());
    assert!(result.mesh.attributes().tex_coords_0.is_some());
    assert!(result.mesh.attributes().colors_0.is_some());
    for occurrences in &result.report.vertex_provenance {
        for occurrence in occurrences {
            match occurrence {
                crater::BooleanChainVertexOccurrence::SourceVertex { input, vertex } => {
                    let vertex_count = if *input == 0 {
                        base.vertex_count()
                    } else {
                        operand.vertex_count()
                    };
                    assert!(*input <= 1 && (*vertex as usize) < vertex_count);
                }
                crater::BooleanChainVertexOccurrence::SourceTriangle { source, .. } => {
                    let triangle_count = if source.input == 0 {
                        base.triangle_count()
                    } else {
                        operand.triangle_count()
                    };
                    assert!(source.input <= 1 && (source.triangle as usize) < triangle_count);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn closed_non_manifold_mod2_input_is_supported() -> TestResult {
    let cube = primitives::cube(2.0)?;
    let touching = cube.transformed(Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0)))?;
    let base = weld_exact(&[&cube, &touching]);
    let base_topology = base.topology_report();
    assert_eq!(base_topology.boundary_edges, 0);
    assert!(base_topology.non_manifold_edges > 0, "{base_topology:#?}");

    let distant = primitives::cube(2.0)?;
    let stages = [BooleanStage::translated(
        &distant,
        Vec3::new(5.0, 0.0, 0.0),
        BooleanOperation::Union,
    )];
    let result = Engine::default().boolean_chain_arranged(
        &base,
        &stages,
        request(),
        ArrangedBooleanChainOptions::default(),
    )?;
    assert_certified(&result, 24.0);
    assert!(result.report.input_topologies[0].non_manifold_edges > 0);
    Ok(())
}

#[test]
fn seven_stage_transverse_triple_program_matches_sequential_deterministically() -> TestResult {
    let fixture = ChainFixture::new()?;
    let stages = fixture.stages(7);
    let sequential = Engine::default().boolean_chain(&fixture.base, &stages, request())?;
    let arranged = Engine::default().boolean_chain_arranged(
        &fixture.base,
        &stages,
        request(),
        ArrangedBooleanChainOptions::default(),
    )?;
    let repeated = Engine::default().boolean_chain_arranged(
        &fixture.base,
        &stages,
        request(),
        ArrangedBooleanChainOptions::default(),
    )?;
    assert_eq!(repeated, arranged);
    let sequential_topology = sequential.mesh.topology_report();
    let arranged_topology = arranged.mesh.topology_report();
    assert!(
        sequential_topology.is_closed_manifold(),
        "{sequential_topology:#?}"
    );
    assert!(
        arranged_topology.is_closed_manifold(),
        "{arranged_topology:#?}"
    );
    let volume_tolerance = sequential_topology.absolute_volume().max(1.0) * 1.0e-6;
    assert!(
        (sequential_topology.absolute_volume() - arranged_topology.absolute_volume()).abs()
            <= volume_tolerance
    );
    let fidelity = sampled_symmetric_surface_fidelity(
        MeshInstance::new(&sequential.mesh),
        MeshInstance::new(&arranged.mesh),
        SurfaceFidelityOptions {
            subdivisions_per_edge: 1,
            ..SurfaceFidelityOptions::default()
        },
    )?;
    assert!(
        fidelity.sampled_symmetric_hausdorff_lower_bound <= 1.0e-6,
        "{fidelity:#?}"
    );
    Ok(())
}

#[test]
fn ineligible_requests_fail_with_typed_errors() -> TestResult {
    let cube = primitives::cube(2.0)?;
    let stage = [BooleanStage::new(&cube, BooleanOperation::Union)];
    let mut field = request();
    field.algorithm = BooleanAlgorithm::Field;
    assert!(matches!(
        Engine::default().boolean_chain_arranged(
            &cube,
            &stage,
            field,
            ArrangedBooleanChainOptions::default()
        ),
        Err(ArrangedBooleanChainError::UnsupportedAlgorithm { .. })
    ));

    let open = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )?;
    let open_stage = [BooleanStage::new(&cube, BooleanOperation::Union)];
    assert!(matches!(
        Engine::default().boolean_chain_arranged(
            &open,
            &open_stage,
            request(),
            ArrangedBooleanChainOptions::default()
        ),
        Err(ArrangedBooleanChainError::InputNotClosedParityCycle { input: 0, .. })
    ));

    let oriented = [
        BooleanStage::new(&cube, BooleanOperation::Union).with_fill_rule(FillRule::OrientedSheet)
    ];
    assert!(matches!(
        Engine::default().boolean_chain_arranged(
            &cube,
            &oriented,
            request(),
            ArrangedBooleanChainOptions::default()
        ),
        Err(ArrangedBooleanChainError::UnsupportedFillRule { input: 1, .. })
    ));

    let limited = ArrangedBooleanChainOptions {
        max_operands: 1,
        ..ArrangedBooleanChainOptions::default()
    };
    assert!(matches!(
        Engine::default().boolean_chain_arranged(&cube, &stage, request(), limited),
        Err(ArrangedBooleanChainError::OperandLimit {
            operands: 2,
            limit: 1
        })
    ));
    let workspace_limited = ArrangedBooleanChainOptions {
        max_workspace_bytes: 1,
        ..ArrangedBooleanChainOptions::default()
    };
    assert!(matches!(
        Engine::default().boolean_chain_arranged(&cube, &stage, request(), workspace_limited),
        Err(ArrangedBooleanChainError::WorkspaceLimit { limit: 1, .. })
    ));
    Ok(())
}

#[test]
#[ignore = "manual exact 1/3/10/50 sequential-vs-global-arrangement differential and A/B"]
fn arranged_chain_matches_sequential_at_all_requested_depths() -> TestResult {
    let fixture = ChainFixture::new()?;
    for count in [1, 3, 10, 50] {
        let stages = fixture.stages(count);
        let sequential_started = Instant::now();
        let sequential = Engine::default().boolean_chain(&fixture.base, &stages, request())?;
        let sequential_elapsed = sequential_started.elapsed();
        let arranged_started = Instant::now();
        let arranged = Engine::default().boolean_chain_arranged(
            &fixture.base,
            &stages,
            request(),
            ArrangedBooleanChainOptions::default(),
        )?;
        let arranged_elapsed = arranged_started.elapsed();
        let sequential_topology = sequential.mesh.topology_report();
        let arranged_topology = arranged.mesh.topology_report();
        assert!(sequential_topology.is_closed_manifold(), "{count} stages");
        assert!(arranged_topology.is_closed_manifold(), "{count} stages");
        let volume_tolerance = sequential_topology.absolute_volume().max(1.0) * 1.0e-6;
        assert!(
            (sequential_topology.absolute_volume() - arranged_topology.absolute_volume()).abs()
                <= volume_tolerance,
            "{count} stages: sequential={} arranged={}",
            sequential_topology.absolute_volume(),
            arranged_topology.absolute_volume()
        );
        let fidelity = sampled_symmetric_surface_fidelity(
            MeshInstance::new(&sequential.mesh),
            MeshInstance::new(&arranged.mesh),
            SurfaceFidelityOptions {
                subdivisions_per_edge: 1,
                ..SurfaceFidelityOptions::default()
            },
        )?;
        let mut original_instances = Vec::with_capacity(stages.len() + 1);
        original_instances.push(MeshInstance::new(&fixture.base));
        original_instances.extend(stages.iter().map(|stage| stage.operand));
        let original_surfaces =
            concatenate_mesh_instances(&original_instances, MeshConcatenationOptions::default())?
                .mesh;
        let arranged_to_sources = sampled_directed_surface_fidelity(
            MeshInstance::new(&arranged.mesh),
            MeshInstance::new(&original_surfaces),
            SurfaceFidelityOptions {
                subdivisions_per_edge: 1,
                ..SurfaceFidelityOptions::default()
            },
        )?;
        let source_extent = mesh_extent(&original_surfaces);
        // Sequential stages rematerialize f32 vertices before the following
        // Boolean and can therefore accumulate one source-extent rounding
        // envelope per depth. The fused arrangement always interpolates from
        // an original input and keeps the independent tight source gate.
        let sequential_rematerialization_bound =
            count as f64 * source_extent * f64::from(f32::EPSILON);
        assert!(
            arranged_to_sources.hausdorff.sampled_lower_bound <= 1.0e-6,
            "{count} stages arranged-to-original: {arranged_to_sources:#?}"
        );
        assert!(
            fidelity.sampled_symmetric_hausdorff_lower_bound
                <= 1.0e-6 + sequential_rematerialization_bound,
            "{count} stages: {fidelity:#?}"
        );
        println!(
            "{count:>2} stages: sequential={:.3} ms arranged={:.3} ms triangles={}/{} fidelity={:.3e} arranged->sources={:.3e} sequential-bound={sequential_rematerialization_bound:.3e}",
            sequential_elapsed.as_secs_f64() * 1_000.0,
            arranged_elapsed.as_secs_f64() * 1_000.0,
            sequential.mesh.triangle_count(),
            arranged.mesh.triangle_count(),
            fidelity.sampled_symmetric_hausdorff_lower_bound,
            arranged_to_sources.hausdorff.sampled_lower_bound,
        );
    }
    Ok(())
}

fn mesh_extent(mesh: &Mesh) -> f64 {
    let mut minimum = [f64::INFINITY; 3];
    let mut maximum = [f64::NEG_INFINITY; 3];
    for position in mesh.vertices() {
        for axis in 0..3 {
            minimum[axis] = minimum[axis].min(f64::from(position[axis]));
            maximum[axis] = maximum[axis].max(f64::from(position[axis]));
        }
    }
    maximum
        .into_iter()
        .zip(minimum)
        .map(|(maximum, minimum)| (maximum - minimum).powi(2))
        .sum::<f64>()
        .sqrt()
}

struct ChainFixture {
    base: Mesh,
    cutter: Mesh,
    container: Mesh,
}

impl ChainFixture {
    fn new() -> crater::Result<Self> {
        Ok(Self {
            base: primitives::uv_sphere(1.0, 16, 8)?,
            cutter: primitives::uv_sphere(0.28, 12, 6)?,
            container: primitives::cube(3.5)?,
        })
    }

    fn stages(&self, count: usize) -> Vec<BooleanStage<'_>> {
        (0..count)
            .map(|stage| {
                let direction = chain_stage_direction(stage);
                match stage % 3 {
                    0 => BooleanStage::translated(
                        &self.cutter,
                        direction * 0.42,
                        BooleanOperation::Difference,
                    ),
                    1 => BooleanStage::translated(
                        &self.cutter,
                        direction * 0.91,
                        BooleanOperation::Union,
                    ),
                    _ => BooleanStage::new(&self.container, BooleanOperation::Intersection),
                }
            })
            .collect()
    }
}

fn chain_stage_direction(stage: usize) -> Vec3 {
    let phase = stage as f32 * 2.399_963_1;
    let y = 1.0 - 2.0 * ((stage * 37 % 101) as f32 + 0.5) / 101.0;
    let radius = (1.0 - y * y).sqrt();
    Vec3::new(radius * phase.cos(), y, radius * phase.sin()).normalize()
}

/// Area per oriented supporting plane (unit normal and offset, quantized)
/// and the sorted distinct vertex positions: independent of how each planar
/// region is triangulated.
fn planar_region_signature(
    mesh: &Mesh,
) -> (std::collections::BTreeMap<[i64; 4], f64>, Vec<[u32; 3]>) {
    let mut planes = std::collections::BTreeMap::new();
    let vertices = mesh.vertices();
    for triangle in mesh.triangles() {
        let [a, b, c] = triangle.map(|index| {
            let v = vertices[index as usize];
            [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])]
        });
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            u[1] * w[2] - u[2] * w[1],
            u[2] * w[0] - u[0] * w[2],
            u[0] * w[1] - u[1] * w[0],
        ];
        let length = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        let unit = n.map(|value| value / length);
        let offset = unit[0] * a[0] + unit[1] * a[1] + unit[2] * a[2];
        let quantize = |value: f64| (value * 1.0e9).round() as i64;
        let key = [
            quantize(unit[0]),
            quantize(unit[1]),
            quantize(unit[2]),
            quantize(offset),
        ];
        *planes.entry(key).or_insert(0.0) += 0.5 * length;
    }
    let mut positions = vertices
        .iter()
        .map(|vertex| vertex.map(|value| if value == 0.0 { 0 } else { value.to_bits() }))
        .collect::<Vec<_>>();
    positions.sort_unstable();
    positions.dedup();
    (planes, positions)
}

fn canonical_triangle_geometry(mesh: &Mesh) -> Vec<[[u32; 3]; 3]> {
    let mut triangles = mesh
        .triangles()
        .iter()
        .map(|triangle| {
            let mut positions = triangle.map(|vertex| {
                mesh.vertices()[vertex as usize]
                    .map(|value| if value == 0.0 { 0 } else { value.to_bits() })
            });
            positions.sort_unstable();
            positions
        })
        .collect::<Vec<_>>();
    triangles.sort_unstable();
    triangles
}

fn attributed_cube(size: f32, material_base: u32) -> crater::Result<Mesh> {
    let source = primitives::cube(size)?;
    let attributes = MeshAttributes {
        normals: Some(
            source
                .vertices()
                .iter()
                .map(|&position| Vec3::from(position).normalize().to_array())
                .collect(),
        ),
        tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; source.vertex_count()]),
        tex_coords_0: Some(
            source
                .vertices()
                .iter()
                .map(|position| [position[0] / size + 0.5, position[1] / size + 0.5])
                .collect(),
        ),
        colors_0: Some(
            (0..source.vertex_count())
                .map(|vertex| [vertex as f32, 0.25, 0.75, 1.0])
                .collect(),
        ),
    };
    Mesh::new_with_attributes(
        source.vertices().to_vec(),
        source.triangles().to_vec(),
        attributes,
        Some(
            (0..source.triangle_count())
                .map(|triangle| material_base + triangle as u32)
                .collect(),
        ),
    )
}

fn signed_zero_tetrahedron_soup() -> crater::Result<Mesh> {
    let positions = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let faces = [[1, 2, 3], [0, 2, 1], [0, 1, 3], [0, 3, 2]];
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for (face_index, face) in faces.into_iter().enumerate() {
        let mut triangle = [0_u32; 3];
        for (corner, source) in face.into_iter().enumerate() {
            let mut position = positions[source];
            for (axis, value) in position.iter_mut().enumerate() {
                if *value == 0.0 && (face_index + corner + axis) % 2 == 1 {
                    *value = -0.0;
                }
            }
            triangle[corner] = vertices.len() as u32;
            vertices.push(position);
        }
        triangles.push(triangle);
    }
    Mesh::new(vertices, triangles)
}

fn weld_exact(meshes: &[&Mesh]) -> Mesh {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    let mut vertex_ids = HashMap::<[u32; 3], u32>::new();
    for mesh in meshes {
        let mut remap = Vec::with_capacity(mesh.vertex_count());
        for &position in mesh.vertices() {
            let key = position.map(f32::to_bits);
            let vertex = *vertex_ids.entry(key).or_insert_with(|| {
                let vertex = vertices.len() as u32;
                vertices.push(position);
                vertex
            });
            remap.push(vertex);
        }
        triangles.extend(
            mesh.triangles()
                .iter()
                .map(|triangle| triangle.map(|vertex| remap[vertex as usize])),
        );
    }
    Mesh::new(vertices, triangles).unwrap()
}

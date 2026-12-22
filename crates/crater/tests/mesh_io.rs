use std::collections::HashSet;
#[cfg(not(target_arch = "wasm32"))]
use std::hint::black_box;
#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant};

use crater::{Mesh, MeshAttributes, TopologyReport, primitives};

#[path = "../src/mesh_io.rs"]
mod mesh_io;

use mesh_io::{
    MeshExportOptions, MeshFileFormat, MeshImportOptions, MeshIoError, MeshIoLimits, MeshIoWarning,
    ObjPolygonPolicy, ObjTextureCoordinatePolicy, PartialAttributePolicy, StlVertexPolicy,
    detect_mesh_format, export_mesh, import_mesh,
};

fn attributed_mesh() -> Mesh {
    Mesh::new_with_attributes(
        vec![
            [-0.0, 0.0, 0.0],
            [1.25, 0.0, 0.0],
            [0.0, 2.5, 0.0],
            [0.0, 0.0, -3.75],
        ],
        vec![[0, 1, 2], [0, 3, 1], [0, 2, 3]],
        MeshAttributes {
            normals: Some(vec![
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [-1.0, 0.0, 0.0],
            ]),
            tangents: Some(vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, -1.0],
                [0.0, 0.0, 1.0, 1.0],
                [-1.0, 0.0, 0.0, -1.0],
            ]),
            tex_coords_0: Some(vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]),
            colors_0: Some(vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 0.75],
                [0.0, 0.0, 1.0, 0.5],
                [1.0, 1.0, 1.0, 0.25],
            ]),
        },
        Some(vec![7, u32::MAX, 42]),
    )
    .unwrap()
}

#[test]
fn boolcompute_binary_is_deterministic_checksummed_and_bit_exact() {
    let source = attributed_mesh();
    let first = export_mesh(
        &source,
        MeshFileFormat::CraterBinary,
        MeshExportOptions::default(),
    )
    .unwrap();
    let second = export_mesh(
        &source,
        MeshFileFormat::CraterBinary,
        MeshExportOptions::default(),
    )
    .unwrap();
    assert_eq!(first, second);
    assert_eq!(&first.bytes[..8], b"BCMESH02");
    assert_eq!(
        detect_mesh_format(&first.bytes).unwrap(),
        MeshFileFormat::CraterBinary
    );
    assert_eq!(first.report.dropped_channels, Default::default());

    let imported = import_mesh(&first.bytes, None, MeshImportOptions::default()).unwrap();
    assert_eq!(imported.mesh, source);
    assert_eq!(imported.mesh.fingerprint(), source.fingerprint());
    assert_eq!(imported.report.source_positions, source.vertex_count());
    assert_eq!(imported.report.source_faces, source.triangle_count());
    assert_eq!(
        imported.report.source_corner_to_output_vertex,
        source
            .triangles()
            .iter()
            .flat_map(|triangle| triangle.iter().copied())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        imported
            .report
            .output_triangle_sources
            .iter()
            .map(|source| source.source_face)
            .collect::<Vec<_>>(),
        vec![0, 1, 2]
    );

    let mut corrupted = first.bytes.clone();
    corrupted[44] ^= 0x80;
    let error = import_mesh(&corrupted, None, MeshImportOptions::default()).unwrap_err();
    assert!(error.to_string().contains("checksum"));

    // Version 2 protects semantic headers as well as payload. Tangents and
    // colors have equal strides, so this mutation remains structurally valid
    // and can only be caught by header integrity.
    let tangent_only = Mesh::new_with_attributes(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
        MeshAttributes {
            tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; 3]),
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let mut header_corrupted = export_mesh(
        &tangent_only,
        MeshFileFormat::CraterBinary,
        Default::default(),
    )
    .unwrap()
    .bytes;
    let mut flags = u32::from_le_bytes(header_corrupted[8..12].try_into().unwrap());
    flags ^= (1 << 1) | (1 << 3);
    header_corrupted[8..12].copy_from_slice(&flags.to_le_bytes());
    let error = import_mesh(&header_corrupted, None, Default::default()).unwrap_err();
    assert!(error.to_string().contains("checksum"));

    // Exact version-1 magic is import-only compatibility: its checksum covers
    // only the payload. Other versions are identified, then rejected clearly.
    let mut legacy = first.bytes.clone();
    legacy[..8].copy_from_slice(b"BCMESH01");
    refresh_binary_checksum(&mut legacy);
    assert_eq!(
        import_mesh(&legacy, None, Default::default()).unwrap().mesh,
        source
    );
    let mut future = first.bytes.clone();
    future[..8].copy_from_slice(b"BCMESH03");
    let error = import_mesh(&future, None, Default::default()).unwrap_err();
    assert!(error.to_string().contains("unsupported"));
}

#[test]
fn boolcompute_binary_revalidates_nonfinite_vertices_and_indices() {
    let source = attributed_mesh();
    let encoded = export_mesh(
        &source,
        MeshFileFormat::CraterBinary,
        MeshExportOptions::default(),
    )
    .unwrap();

    let mut nonfinite = encoded.bytes.clone();
    nonfinite[44..48].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
    refresh_binary_checksum(&mut nonfinite);
    let error = import_mesh(&nonfinite, None, Default::default()).unwrap_err();
    assert!(error.to_string().contains("non-finite"));

    let mut bad_index = encoded.bytes;
    let first_triangle = 44 + source.vertex_count() * 12;
    bad_index[first_triangle..first_triangle + 4].copy_from_slice(&999_u32.to_le_bytes());
    refresh_binary_checksum(&mut bad_index);
    let error = import_mesh(&bad_index, None, Default::default()).unwrap_err();
    assert!(error.to_string().contains("references vertex"));
}

#[test]
fn obj_roundtrip_preserves_supported_channels_material_ids_and_signed_zero() {
    let source = attributed_mesh();
    let exported = export_mesh(&source, MeshFileFormat::Obj, MeshExportOptions::default()).unwrap();
    assert!(exported.report.dropped_channels.tangents);
    assert!(!exported.report.dropped_channels.normals);
    let imported = import_mesh(
        &exported.bytes,
        Some(MeshFileFormat::Obj),
        MeshImportOptions::default(),
    )
    .unwrap();

    assert_eq!(imported.mesh.vertices(), source.vertices());
    assert_eq!(imported.mesh.triangles(), source.triangles());
    assert_eq!(
        imported.mesh.attributes().normals,
        source.attributes().normals
    );
    assert_eq!(
        imported.mesh.attributes().tex_coords_0,
        source.attributes().tex_coords_0
    );
    assert_eq!(
        imported.mesh.attributes().colors_0,
        source.attributes().colors_0
    );
    assert_eq!(imported.mesh.attributes().tangents, None);
    assert_eq!(
        imported.mesh.triangle_materials(),
        source.triangle_materials()
    );
    assert_eq!(
        imported.mesh.vertices()[0][0].to_bits(),
        (-0.0_f32).to_bits()
    );
    assert_eq!(
        imported
            .report
            .materials
            .iter()
            .map(|mapping| mapping.id)
            .collect::<Vec<_>>(),
        vec![7, 42, u32::MAX]
    );
}

#[test]
fn aligned_obj_roundtrip_retains_unreferenced_vertices_and_attributes() {
    let source = Mesh::new_with_attributes(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [9.0, 8.0, 7.0],
        ],
        vec![[0, 1, 2]],
        MeshAttributes {
            normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
            tex_coords_0: Some(vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.25, 0.75]]),
            colors_0: Some(vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
                [0.25, 0.5, 0.75, 0.125],
            ]),
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let encoded = export_mesh(&source, MeshFileFormat::Obj, Default::default()).unwrap();
    let imported = import_mesh(&encoded.bytes, None, Default::default()).unwrap();

    assert_eq!(imported.mesh, source);
    assert_eq!(imported.report.output_vertices, 4);
    assert_eq!(imported.report.topology.unreferenced_vertices, 1);
    assert_eq!(
        imported.report.output_vertex_sources[3].first_source_corner,
        None
    );
}

#[test]
fn position_only_triangles_keep_source_indices_colors_and_first_corner() {
    let obj = b"v -0 0 0 1 0 0\nv 1 0 0 0 1 0\nv 0 1 0 0 0 1\n\
                f -1/ -3// -2\nv 9 8 7 1 1 1\nf 2 1 3\n";
    let imported = import_mesh(obj, Some(MeshFileFormat::Obj), Default::default()).unwrap();
    assert_eq!(imported.mesh.triangles(), &[[2, 0, 1], [1, 0, 2]]);
    assert_eq!(imported.mesh.vertices()[0][0].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(imported.mesh.vertices()[3], [9.0, 8.0, 7.0]);
    assert_eq!(imported.mesh.attributes().colors_0.as_deref().unwrap(), &[
        [1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0],
    ]);
    assert_eq!(imported.report.source_corner_to_output_vertex, [2, 0, 1, 1, 0, 2]);
    let first: Vec<_> = imported.report.output_vertex_sources.iter()
        .map(|v| (v.source_position, v.first_source_corner)).collect();
    assert_eq!(first, [(0, Some(1)), (1, Some(2)), (2, Some(0)), (3, None)]);
    assert_eq!(imported.report.source_positions, 4);
}

#[test]
fn obj_material_ids_are_injective_and_unassigned_faces_use_a_distinct_id() {
    let obj = b"\
v 0 0 0\n\
v 1 0 0\n\
v 0 1 0\n\
f 1 2 3\n\
usemtl arbitrary\n\
f 1 3 2\n\
usemtl boolcompute_material_0\n\
f 2 1 3\n\
usemtl boolcompute_material_4294967295\n\
f 2 3 1\n";
    let imported = import_mesh(obj, Some(MeshFileFormat::Obj), Default::default()).unwrap();
    let mappings = &imported.report.materials;
    assert_eq!(mappings.len(), 3);
    let ids = mappings
        .iter()
        .map(|mapping| mapping.id)
        .collect::<HashSet<_>>();
    assert_eq!(ids.len(), mappings.len());
    assert!(ids.contains(&u32::MAX));
    let unassigned = imported.report.unassigned_material_id.unwrap();
    assert!(!ids.contains(&unassigned));
    let triangle_materials = imported.mesh.triangle_materials().unwrap();
    assert_eq!(triangle_materials[0], unassigned);
    assert_ne!(triangle_materials[1], triangle_materials[2]);
    assert_eq!(triangle_materials[3], u32::MAX);

    // A state change after the last face is not a face assignment and must not
    // manufacture either a material channel or an unassigned sentinel.
    let trailing_only = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\nusemtl unused\n";
    let imported =
        import_mesh(trailing_only, Some(MeshFileFormat::Obj), Default::default()).unwrap();
    assert!(imported.mesh.triangle_materials().is_none());
    assert_eq!(imported.report.unassigned_material_id, None);
}

#[test]
fn obj_concave_polygon_is_ear_clipped_with_face_provenance() {
    let obj = b"\
v 0 0 0\n\
v 2 0 0\n\
v 2 2 0\n\
v 1 1 0\n\
v 0 2 0\n\
f 1 2 3 4 5\n";
    let imported = import_mesh(obj, None, MeshImportOptions::default()).unwrap();
    assert_eq!(imported.mesh.vertex_count(), 5);
    assert_eq!(imported.mesh.triangle_count(), 3);
    assert_eq!(imported.report.source_corner_to_output_vertex.len(), 5);
    assert_eq!(
        imported
            .report
            .output_triangle_sources
            .iter()
            .map(|source| (source.source_face, source.triangle_in_source_face))
            .collect::<Vec<_>>(),
        vec![(0, 0), (0, 1), (0, 2)]
    );
    let area = imported
        .mesh
        .triangles()
        .iter()
        .map(|&[a, b, c]| {
            let a = imported.mesh.vertices()[a as usize];
            let b = imported.mesh.vertices()[b as usize];
            let c = imported.mesh.vertices()[c as usize];
            ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs() * 0.5
        })
        .sum::<f32>();
    assert_eq!(area, 3.0);
}

#[test]
fn obj_negative_indices_retain_non_manifold_triangle_incidence() {
    let obj = b"\
v 0 0 0\n\
v 1 0 0\n\
v 0 1 0\n\
v 0 0 1\n\
v 0 -1 0\n\
f 1 2 3\n\
f -5 -4 -2\n\
f 2 1 5\n";
    let imported = import_mesh(obj, Some(MeshFileFormat::Obj), Default::default()).unwrap();
    assert_eq!(
        imported.mesh.triangles(),
        &[[0, 1, 2], [0, 1, 3], [1, 0, 4]]
    );
    assert_eq!(imported.report.topology.non_manifold_edges, 1);
    assert!(!imported.report.topology.is_closed_manifold());
}

#[test]
fn grouped_obj_block_boundaries_preserve_complete_geometry_and_provenance() {
    use std::fmt::Write;
    // Leading whitespace on the first position forces the general reader.
    // Both inputs have the same byte count, including their different line endings.
    let mut grouped = String::from("# grouped\r\nv -0 0 0\r\n");
    for i in 1..32_769 {
        writeln!(grouped, "v {} {} -0", i % 2, i / 2).unwrap();
    }
    for face in 0..32_771 {
        let a = face % 32_765 + 1;
        writeln!(grouped, "f +{} -{} {}", a + 2, 32_769 - a, a).unwrap();
    }
    let fallback = grouped.replacen("v -0 0 0\r\n", " v -0 0 0\n", 1);
    assert_eq!(grouped.len(), fallback.len());
    let read =
        |s: &str| import_mesh(s.as_bytes(), Some(MeshFileFormat::Obj), Default::default()).unwrap();
    let plain = read(&grouped);
    let general = read(&fallback);
    assert_eq!(plain.mesh.triangles(), general.mesh.triangles());
    assert_eq!(plain.report, general.report);
    for (left, right) in plain.mesh.vertices().iter().zip(general.mesh.vertices()) {
        assert_eq!(left.map(f32::to_bits), right.map(f32::to_bits));
    }
}

#[test]
fn partial_obj_channels_are_rejected_or_explicitly_dropped() {
    let obj = b"\
v 0 0 0\n\
v 1 0 0\n\
v 0 1 0\n\
vn 0 0 1\n\
f 1//1 2 3//1\n";
    let error = import_mesh(obj, None, MeshImportOptions::default()).unwrap_err();
    assert!(error.to_string().contains("incomplete normal"));

    let imported = import_mesh(
        obj,
        None,
        MeshImportOptions {
            partial_attributes: PartialAttributePolicy::DropIncomplete,
            ..MeshImportOptions::default()
        },
    )
    .unwrap();
    assert!(imported.mesh.attributes().normals.is_none());
    assert!(
        imported
            .report
            .warnings
            .contains(&MeshIoWarning::IncompleteNormalsDropped)
    );
}

#[test]
fn three_component_obj_texture_coordinates_require_an_explicit_loss_policy() {
    let obj = b"\
v 0 0 0\n\
v 1 0 0\n\
v 0 1 0\n\
vt 0.25 0.5 0.75\n\
f 1/1 2/1 3/1\n";
    let error = import_mesh(obj, Some(MeshFileFormat::Obj), Default::default()).unwrap_err();
    assert!(error.to_string().contains("third component"));

    let imported = import_mesh(
        obj,
        Some(MeshFileFormat::Obj),
        MeshImportOptions {
            obj_texture_coordinates: ObjTextureCoordinatePolicy::DropThirdComponent,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        imported.mesh.attributes().tex_coords_0.as_deref(),
        Some(&[[0.25, 0.5], [0.25, 0.5], [0.25, 0.5]][..])
    );
    assert!(
        imported
            .report
            .warnings
            .contains(&MeshIoWarning::ObjTextureCoordinateThirdComponentDropped)
    );
}

#[test]
fn obj_rejects_self_intersection_and_can_reject_all_polygons() {
    let bow_tie = b"\
v 0 0 0\n\
v 1 1 0\n\
v 0 1 0\n\
v 1 0 0\n\
f 1 2 3 4\n";
    assert!(import_mesh(bow_tie, None, Default::default()).is_err());
    let square = b"\
v 0 0 0\n\
v 1 0 0\n\
v 1 1 0\n\
v 0 1 0\n\
f 1 2 3 4\n";
    let error = import_mesh(
        square,
        None,
        MeshImportOptions {
            obj_polygons: ObjPolygonPolicy::Reject,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(error.to_string().contains("polygon policy"));
    let fan = import_mesh(
        square,
        None,
        MeshImportOptions {
            obj_polygons: ObjPolygonPolicy::Fan,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(fan.mesh.triangles(), &[[0, 1, 2], [0, 2, 3]]);
}

#[test]
fn obj_ear_predicates_are_translation_and_scale_robust() {
    fn concave_obj(origin: f32, scale: f32) -> String {
        let points = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (1.0, 1.0), (0.0, 2.0)];
        let mut obj = String::new();
        for (x, y) in points {
            obj.push_str(&format!(
                "v {} {} 0\n",
                origin + x * scale,
                origin + y * scale
            ));
        }
        obj.push_str("f 1 2 3 4 5\n");
        obj
    }

    for (origin, scale) in [(0.0, 1.0e-20), (1.0e20, 1.0e14)] {
        let obj = concave_obj(origin, scale);
        let imported = import_mesh(
            obj.as_bytes(),
            Some(MeshFileFormat::Obj),
            Default::default(),
        )
        .unwrap();
        assert_eq!(imported.mesh.triangle_count(), 3);
    }
}

#[test]
fn obj_tokens_slash_fields_and_polygon_work_are_bounded() {
    let polygon = b"\
v 0 0 0\n\
v 2 0 0\n\
v 2 2 0\n\
v 1 1 0\n\
v 0 2 0\n\
f 1 2 3 4 5\n";
    let error = import_mesh(
        polygon,
        Some(MeshFileFormat::Obj),
        MeshImportOptions {
            limits: MeshIoLimits {
                max_obj_polygon_work: 2,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        MeshIoError::ResourceLimit {
            resource: "OBJ polygon triangulation operations",
            ..
        }
    ));

    let long_token = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1111 2 3\n";
    let error = import_mesh(
        long_token,
        Some(MeshFileFormat::Obj),
        MeshImportOptions {
            limits: MeshIoLimits {
                max_obj_token_bytes: 3,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(error, MeshIoError::ResourceLimit { .. }));

    let too_many_slashes = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1////2 2 3\n";
    let error = import_mesh(
        too_many_slashes,
        Some(MeshFileFormat::Obj),
        Default::default(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("invalid face reference"));
}

#[test]
fn obj_numeric_tokens_are_preflighted_before_input_derived_reservations() {
    let mut obj = String::new();
    for _ in 0..20_000 {
        obj.push_str("v 0 0 0\n");
    }
    obj.push_str("v ");
    obj.push_str(&"1".repeat(128));
    obj.push_str(" 0 0\n");

    let error = import_mesh(
        obj.as_bytes(),
        Some(MeshFileFormat::Obj),
        MeshImportOptions {
            limits: MeshIoLimits {
                max_working_bytes: 1,
                max_vertices: 20_001,
                max_obj_token_bytes: 16,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        MeshIoError::ResourceLimit {
            resource: "bytes in one OBJ token",
            requested: 128,
            limit: 16,
        }
    ));
}

#[test]
fn obj_material_tokens_are_preflighted_before_input_derived_reservations() {
    let material = "m".repeat(128);
    let obj = format!("usemtl {material}\n");
    let error = import_mesh(
        obj.as_bytes(),
        Some(MeshFileFormat::Obj),
        MeshImportOptions {
            limits: MeshIoLimits {
                max_working_bytes: 0,
                max_obj_token_bytes: 16,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        MeshIoError::ResourceLimit {
            resource: "bytes in one OBJ token",
            requested: 128,
            limit: 16,
        }
    ));
}

#[test]
fn malformed_short_obj_face_is_rejected_allocation_free_in_preflight() {
    for obj in ["f\n", "f 1\n", "f 1 2\n"] {
        let error = import_mesh(
            obj.as_bytes(),
            Some(MeshFileFormat::Obj),
            MeshImportOptions {
                limits: MeshIoLimits {
                    max_working_bytes: 0,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(matches!(
            error,
            MeshIoError::InvalidData {
                format: MeshFileFormat::Obj,
                line: Some(1),
                ref message,
            } if message == "face needs at least 3 vertices"
        ));
    }
}

#[test]
fn stl_topology_choice_is_explicit_and_both_encodings_roundtrip_geometry() {
    let cube = primitives::cube(2.0).unwrap();
    for format in [MeshFileFormat::StlAscii, MeshFileFormat::StlBinary] {
        let exported = export_mesh(&cube, format, Default::default()).unwrap();
        assert_eq!(detect_mesh_format(&exported.bytes).unwrap(), format);
        let soup =
            import_mesh(&exported.bytes, Some(format), MeshImportOptions::default()).unwrap();
        assert_eq!(soup.mesh.vertex_count(), cube.triangle_count() * 3);
        assert_eq!(soup.mesh.triangle_count(), cube.triangle_count());
        assert!(soup.mesh.attributes().normals.is_some());
        assert!(soup.report.topology.boundary_edges > 0);

        let welded = import_mesh(
            &exported.bytes,
            Some(format),
            MeshImportOptions {
                stl_vertices: StlVertexPolicy::WeldExact,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(welded.mesh.vertex_count(), cube.vertex_count());
        assert!(welded.report.topology.is_closed_manifold());
        assert!(welded.mesh.attributes().normals.is_none());
        assert!(
            welded
                .report
                .warnings
                .contains(&MeshIoWarning::StlFacetNormalsDroppedByWeld)
        );
        assert_eq!(welded.report.source_corner_to_output_vertex.len(), 36);
    }
}

#[test]
fn stl_vertex_limits_are_checked_before_facet_storage_for_both_encodings() {
    let limits = MeshIoLimits {
        max_vertices: 5,
        max_triangles: 2,
        ..Default::default()
    };
    let mut binary = vec![0_u8; 84];
    binary[80..84].copy_from_slice(&2_u32.to_le_bytes());
    let error = import_mesh(
        &binary,
        Some(MeshFileFormat::StlBinary),
        MeshImportOptions {
            limits,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        MeshIoError::ResourceLimit {
            resource: "STL corners",
            ..
        }
    ));

    let ascii = b"\
solid x\n\
facet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\n\
facet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\n\
endsolid x\n";
    let error = import_mesh(
        ascii,
        Some(MeshFileFormat::StlAscii),
        MeshImportOptions {
            limits,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        MeshIoError::ResourceLimit {
            resource: "STL corners",
            ..
        }
    ));
}

#[test]
fn malformed_ascii_stl_errors_do_not_allocate_input_sized_messages() {
    let keyword = "x".repeat(4_096);
    let error = import_mesh(
        keyword.as_bytes(),
        Some(MeshFileFormat::StlAscii),
        MeshImportOptions {
            limits: MeshIoLimits {
                max_working_bytes: 0,
                max_line_bytes: keyword.len(),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        MeshIoError::InvalidData {
            format: MeshFileFormat::StlAscii,
            line: Some(1),
            ref message,
        } if message == "unexpected ASCII STL keyword"
    ));

    let numeric_token = "x".repeat(4_000);
    let stl = format!("facet normal {numeric_token} 0 1");
    let error = import_mesh(
        stl.as_bytes(),
        Some(MeshFileFormat::StlAscii),
        MeshImportOptions {
            limits: MeshIoLimits {
                max_working_bytes: 0,
                max_line_bytes: stl.len(),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        MeshIoError::InvalidData {
            format: MeshFileFormat::StlAscii,
            line: Some(1),
            ref message,
        } if message == "invalid number"
    ));
}

#[test]
fn ascii_stl_weld_warning_vector_is_working_set_accounted() {
    let warning_bytes = std::mem::size_of::<MeshIoWarning>();
    assert!(warning_bytes > 0);
    let error = import_mesh(
        b"solid empty\nendsolid empty\n",
        Some(MeshFileFormat::StlAscii),
        MeshImportOptions {
            limits: MeshIoLimits {
                max_working_bytes: warning_bytes - 1,
                ..Default::default()
            },
            stl_vertices: StlVertexPolicy::WeldExact,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        MeshIoError::ResourceLimit {
            resource: "working bytes",
            requested,
            limit,
        } if requested == warning_bytes && limit == warning_bytes - 1
    ));
}

#[test]
fn stl_export_normals_remain_finite_for_extreme_finite_vertices() {
    let maximum = f32::MAX;
    let mesh = Mesh::new(
        vec![
            [-maximum, -maximum, 0.0],
            [maximum, -maximum, 0.0],
            [-maximum, maximum, 0.0],
        ],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let binary = export_mesh(&mesh, MeshFileFormat::StlBinary, Default::default())
        .unwrap()
        .bytes;
    let normal = [
        f32::from_le_bytes(binary[84..88].try_into().unwrap()),
        f32::from_le_bytes(binary[88..92].try_into().unwrap()),
        f32::from_le_bytes(binary[92..96].try_into().unwrap()),
    ];
    assert!(normal.iter().all(|value| value.is_finite()));
    assert_eq!(normal, [0.0, 0.0, 1.0]);
    let ascii = export_mesh(&mesh, MeshFileFormat::StlAscii, Default::default())
        .unwrap()
        .bytes;
    let text = std::str::from_utf8(&ascii).unwrap();
    assert!(!text.contains("NaN"));
    assert!(!text.contains("inf"));
}

#[test]
fn binary_stl_detection_is_not_fooled_by_a_solid_header() {
    let triangle = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let mut bytes = export_mesh(&triangle, MeshFileFormat::StlBinary, Default::default())
        .unwrap()
        .bytes;
    bytes[..5].copy_from_slice(b"solid");
    assert_eq!(
        detect_mesh_format(&bytes).unwrap(),
        MeshFileFormat::StlBinary
    );
    let imported = import_mesh(&bytes, None, Default::default()).unwrap();
    assert_eq!(imported.mesh.vertices(), triangle.vertices());
    assert_eq!(imported.mesh.triangles(), triangle.triangles());
}

#[test]
fn auto_detection_matches_explicit_obj_for_tab_separated_statements() {
    let bytes = b"v\t0\t0\t0\nv\t1\t0\t0\nv\t0\t1\t0\nf\t1\t2\t3\n";
    assert_eq!(detect_mesh_format(bytes).unwrap(), MeshFileFormat::Obj);
    let automatic = import_mesh(bytes, None, Default::default()).unwrap();
    let explicit = import_mesh(bytes, Some(MeshFileFormat::Obj), Default::default()).unwrap();
    assert_eq!(automatic.mesh, explicit.mesh);
    assert_eq!(automatic.report, explicit.report);
}

#[test]
fn relaxed_auto_detection_prefers_valid_utf8_binary_stl_prefix() {
    // Zero-valued components and the one-facet count encode as valid UTF-8;
    // `solid` in the arbitrary binary header and OBJ-looking permitted trailing
    // bytes make text-first detection ambiguous by construction.
    let source = Mesh::new(vec![[0.0; 3]; 3], vec![[0, 1, 2]]).unwrap();
    let mut bytes = export_mesh(&source, MeshFileFormat::StlBinary, Default::default())
        .unwrap()
        .bytes;
    bytes[..5].copy_from_slice(b"solid");
    bytes.extend_from_slice(b"\nv\t0\t0\t0\n");
    assert!(std::str::from_utf8(&bytes).is_ok());

    let options = MeshImportOptions {
        reject_trailing_data: false,
        ..Default::default()
    };
    let automatic = import_mesh(&bytes, None, options).unwrap();
    let explicit = import_mesh(&bytes, Some(MeshFileFormat::StlBinary), options).unwrap();
    assert_eq!(automatic.mesh, explicit.mesh);
    assert_eq!(automatic.report, explicit.report);
    assert_eq!(automatic.report.format, MeshFileFormat::StlBinary);
}

#[test]
fn import_limits_and_malformed_counts_fail_before_large_allocations() {
    let obj = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
    let limits = MeshIoLimits {
        max_input_bytes: obj.len() - 1,
        ..MeshIoLimits::default()
    };
    assert!(matches!(
        import_mesh(
            obj,
            Some(MeshFileFormat::Obj),
            MeshImportOptions {
                limits,
                ..Default::default()
            }
        ),
        Err(MeshIoError::InputTooLarge { .. })
    ));

    let mut binary_stl = vec![0_u8; 84];
    binary_stl[80..84].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        import_mesh(
            &binary_stl,
            Some(MeshFileFormat::StlBinary),
            Default::default()
        ),
        Err(MeshIoError::ResourceLimit {
            resource: "triangles",
            ..
        })
    ));

    let long_line = format!("v {} 0 0\n", "1".repeat(100));
    let error = import_mesh(
        long_line.as_bytes(),
        Some(MeshFileFormat::Obj),
        MeshImportOptions {
            limits: MeshIoLimits {
                max_line_bytes: 32,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(error, MeshIoError::ResourceLimit { .. }));

    let encoded = export_mesh(
        &attributed_mesh(),
        MeshFileFormat::CraterBinary,
        Default::default(),
    )
    .unwrap();
    let error = import_mesh(
        &encoded.bytes,
        Some(MeshFileFormat::CraterBinary),
        MeshImportOptions {
            limits: MeshIoLimits {
                max_working_bytes: 64,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        MeshIoError::ResourceLimit {
            resource: "working bytes",
            ..
        }
    ));
}

#[test]
#[cfg(target_pointer_width = "64")]
fn obj_per_face_provenance_rejects_indices_beyond_u32_even_with_custom_limits() {
    let error = mesh_io::checked_obj_triangle_provenance(u32::MAX as usize + 1).unwrap_err();
    assert!(matches!(
        error,
        MeshIoError::ResourceLimit {
            resource: "OBJ per-face triangle provenance indices addressable by u32",
            requested,
            limit,
        } if requested == u32::MAX as usize + 1 && limit == u32::MAX as usize
    ));
}

#[test]
fn obj_one_based_export_index_handles_the_u32_boundary() {
    assert_eq!(
        mesh_io::checked_obj_one_based_index(u32::MAX).unwrap(),
        4_294_967_296_u64
    );
}

#[test]
fn nonfinite_zero_and_out_of_range_obj_references_are_rejected() {
    for input in [
        "v NaN 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 2 3\n",
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf -4 2 3\n",
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n",
    ] {
        assert!(
            import_mesh(
                input.as_bytes(),
                Some(MeshFileFormat::Obj),
                Default::default()
            )
            .is_err(),
            "input unexpectedly accepted: {input}"
        );
    }
}

#[test]
fn adversarial_byte_sequences_never_panic() {
    let limits = MeshIoLimits {
        max_input_bytes: 256,
        max_output_bytes: 1024,
        max_working_bytes: 16 * 1024,
        max_vertices: 32,
        max_triangles: 32,
        max_obj_face_vertices: 16,
        max_obj_polygon_work: 1_024,
        max_obj_token_bytes: 64,
        max_line_bytes: 128,
    };
    let options = MeshImportOptions {
        limits,
        ..Default::default()
    };
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    for length in 0..256 {
        let mut bytes = vec![0_u8; length];
        for byte in &mut bytes {
            state ^= state << 7;
            state ^= state >> 9;
            state ^= state << 8;
            *byte = state as u8;
        }
        for format in [
            MeshFileFormat::Obj,
            MeshFileFormat::StlAscii,
            MeshFileFormat::StlBinary,
            MeshFileFormat::CraterBinary,
        ] {
            let outcome = std::panic::catch_unwind(|| import_mesh(&bytes, Some(format), options));
            assert!(outcome.is_ok(), "{format:?} panicked for {length} bytes");
        }
    }
}

#[test]
fn export_respects_output_limit_without_partial_success() {
    let cube = primitives::cube(2.0).unwrap();
    for format in [
        MeshFileFormat::Obj,
        MeshFileFormat::StlAscii,
        MeshFileFormat::StlBinary,
        MeshFileFormat::CraterBinary,
    ] {
        let error = export_mesh(
            &cube,
            format,
            MeshExportOptions {
                limits: MeshIoLimits {
                    max_output_bytes: 32,
                    ..Default::default()
                },
            },
        )
        .unwrap_err();
        assert!(matches!(error, MeshIoError::OutputTooLarge { .. }));
    }

    let error = export_mesh(
        &cube,
        MeshFileFormat::CraterBinary,
        MeshExportOptions {
            limits: MeshIoLimits {
                max_output_bytes: usize::MAX,
                max_working_bytes: 32,
                ..Default::default()
            },
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        MeshIoError::ResourceLimit {
            resource: "working bytes",
            ..
        }
    ));
}

#[test]
fn text_export_formatting_obeys_output_and_working_limits_without_panics() {
    let maximum = f32::MAX;
    let mesh = Mesh::new(
        vec![
            [-maximum, -maximum, 0.0],
            [maximum, -maximum, 0.0],
            [-maximum, maximum, 0.0],
        ],
        vec![[0, 1, 2]],
    )
    .unwrap();

    for format in [MeshFileFormat::Obj, MeshFileFormat::StlAscii] {
        let working = std::panic::catch_unwind(|| {
            export_mesh(
                &mesh,
                format,
                MeshExportOptions {
                    limits: MeshIoLimits {
                        max_output_bytes: usize::MAX,
                        max_working_bytes: 40,
                        ..Default::default()
                    },
                },
            )
        });
        assert!(working.is_ok(), "{format:?} working-limit path panicked");
        assert!(matches!(
            working.unwrap().unwrap_err(),
            MeshIoError::ResourceLimit {
                resource: "working bytes",
                ..
            }
        ));

        let output = std::panic::catch_unwind(|| {
            export_mesh(
                &mesh,
                format,
                MeshExportOptions {
                    limits: MeshIoLimits {
                        max_output_bytes: 40,
                        max_working_bytes: usize::MAX,
                        ..Default::default()
                    },
                },
            )
        });
        assert!(output.is_ok(), "{format:?} output-limit path panicked");
        assert!(matches!(
            output.unwrap().unwrap_err(),
            MeshIoError::OutputTooLarge { .. }
        ));
    }
}

#[test]
#[ignore = "manual 11-sample format-level serialization throughput comparison"]
#[cfg(not(target_arch = "wasm32"))]
fn boolcompute_binary_vs_obj_roundtrip_throughput_distribution() {
    let mesh = grid_mesh(180);
    let options = MeshImportOptions::default();
    let export_options = MeshExportOptions::default();

    let binary = export_mesh(&mesh, MeshFileFormat::CraterBinary, export_options).unwrap();
    let obj = export_mesh(&mesh, MeshFileFormat::Obj, export_options).unwrap();
    assert_eq!(
        import_mesh(&binary.bytes, None, options).unwrap().mesh,
        mesh
    );
    assert_eq!(import_mesh(&obj.bytes, None, options).unwrap().mesh, mesh);

    let mut binary_samples = Vec::with_capacity(11);
    let mut obj_samples = Vec::with_capacity(11);
    for sample in 0..11 {
        // Alternate order to distribute cache/thermal bias across formats.
        if sample % 2 == 0 {
            binary_samples.push(roundtrip_duration(
                &mesh,
                MeshFileFormat::CraterBinary,
                options,
                export_options,
            ));
            obj_samples.push(roundtrip_duration(
                &mesh,
                MeshFileFormat::Obj,
                options,
                export_options,
            ));
        } else {
            obj_samples.push(roundtrip_duration(
                &mesh,
                MeshFileFormat::Obj,
                options,
                export_options,
            ));
            binary_samples.push(roundtrip_duration(
                &mesh,
                MeshFileFormat::CraterBinary,
                options,
                export_options,
            ));
        }
        eprintln!("mesh I/O format timing sample {sample}: complete");
    }
    let binary_stats = distribution(&binary_samples);
    let obj_stats = distribution(&obj_samples);
    eprintln!(
        "mesh I/O format-level roundtrip timings: vertices={} triangles={} samples=11 alternating_order=true\n  binary median/max/MAD={:.3}/{:.3}/{:.3} ms bytes={}\n  OBJ median/max/MAD={:.3}/{:.3}/{:.3} ms bytes={}",
        mesh.vertex_count(),
        mesh.triangle_count(),
        milliseconds(binary_stats.median),
        milliseconds(binary_stats.max),
        milliseconds(binary_stats.mad),
        binary.bytes.len(),
        milliseconds(obj_stats.median),
        milliseconds(obj_stats.max),
        milliseconds(obj_stats.mad),
        obj.bytes.len(),
    );
}

#[cfg(not(target_arch = "wasm32"))]
fn roundtrip_duration(
    mesh: &Mesh,
    format: MeshFileFormat,
    import_options: MeshImportOptions,
    export_options: MeshExportOptions,
) -> Duration {
    let started = Instant::now();
    let encoded = export_mesh(black_box(mesh), format, export_options).unwrap();
    black_box(import_mesh(&encoded.bytes, Some(format), import_options).unwrap());
    started.elapsed()
}

#[cfg(not(target_arch = "wasm32"))]
fn grid_mesh(resolution: u32) -> Mesh {
    let side = resolution + 1;
    let mut vertices = Vec::with_capacity((side * side) as usize);
    for y in 0..side {
        for x in 0..side {
            vertices.push([
                x as f32 / resolution as f32,
                y as f32 / resolution as f32,
                ((x * 17 + y * 31) % 19) as f32 * 0.0001,
            ]);
        }
    }
    let mut triangles = Vec::with_capacity((resolution * resolution * 2) as usize);
    for y in 0..resolution {
        for x in 0..resolution {
            let a = y * side + x;
            let b = a + 1;
            let c = a + side;
            let d = c + 1;
            triangles.push([a, b, d]);
            triangles.push([a, d, c]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

#[derive(Clone, Copy)]
#[cfg(not(target_arch = "wasm32"))]
struct Distribution {
    median: Duration,
    max: Duration,
    mad: Duration,
}

#[cfg(not(target_arch = "wasm32"))]
fn distribution(samples: &[Duration]) -> Distribution {
    assert_eq!(samples.len(), 11);
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let median = sorted[5];
    let mut deviations = samples
        .iter()
        .map(|sample| sample.abs_diff(median))
        .collect::<Vec<_>>();
    deviations.sort_unstable();
    Distribution {
        median,
        max: sorted[10],
        mad: deviations[5],
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn refresh_binary_checksum(bytes: &mut [u8]) {
    let mut crc = !0_u32;
    let ranges = if bytes.starts_with(b"BCMESH01") {
        [&bytes[44..], &bytes[0..0], &bytes[0..0]]
    } else {
        [&bytes[..36], &bytes[40..], &bytes[0..0]]
    };
    for range in ranges {
        for &byte in range {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xedb8_8320_u32 & (0_u32.wrapping_sub(crc & 1)));
            }
        }
    }
    bytes[36..40].copy_from_slice(&(!crc).to_le_bytes());
}

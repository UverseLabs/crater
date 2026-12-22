use crater::mesh_io::{
    AttributeChannels, MeshExportOptions, MeshFileFormat, MeshImportOptions, MeshIoError,
    MeshIoLimits, MeshIoWarning, PartialAttributePolicy, PlyPolygonPolicy, detect_mesh_format,
    export_mesh, import_mesh,
};
use crater::{Mesh, MeshAttributes};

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
            tangents: None,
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
fn all_ply_encodings_round_trip_exactly_and_deterministically() {
    let source = attributed_mesh();
    for format in [
        MeshFileFormat::PlyAscii,
        MeshFileFormat::PlyBinaryLittleEndian,
        MeshFileFormat::PlyBinaryBigEndian,
    ] {
        let first = export_mesh(&source, format, MeshExportOptions::default()).unwrap();
        let second = export_mesh(&source, format, MeshExportOptions::default()).unwrap();
        assert_eq!(first, second);
        assert_eq!(detect_mesh_format(&first.bytes).unwrap(), format);
        assert_eq!(first.report.format, format);
        assert_eq!(
            first.report.preserved_channels,
            AttributeChannels {
                normals: true,
                tangents: false,
                tex_coords_0: true,
                colors_0: true,
                triangle_materials: true,
            }
        );
        assert_eq!(first.report.dropped_channels, AttributeChannels::default());

        let imported = import_mesh(&first.bytes, None, MeshImportOptions::default()).unwrap();
        assert_eq!(imported.mesh, source, "{format:?}");
        assert_eq!(imported.report.format, format);
        assert_eq!(imported.report.source_positions, 4);
        assert_eq!(imported.report.source_faces, 3);
        assert_eq!(imported.report.source_corner_to_output_vertex.len(), 9);
        assert_eq!(imported.report.output_vertex_sources.len(), 4);
        assert_eq!(imported.report.output_triangle_sources.len(), 3);
        assert_eq!(
            imported
                .report
                .output_triangle_sources
                .iter()
                .map(|source| (source.source_face, source.triangle_in_source_face))
                .collect::<Vec<_>>(),
            vec![(0, 0), (1, 0), (2, 0)]
        );
    }
}

#[test]
fn ply_export_reports_only_unrepresentable_tangents_as_dropped() {
    let mut attributes = attributed_mesh().attributes().clone();
    attributes.tangents = Some(vec![[1.0, 0.0, 0.0, 1.0]; 4]);
    let source = Mesh::new_with_attributes(
        attributed_mesh().vertices().to_vec(),
        attributed_mesh().triangles().to_vec(),
        attributes,
        Some(vec![7, u32::MAX, 42]),
    )
    .unwrap();
    let exported = export_mesh(&source, MeshFileFormat::PlyAscii, Default::default()).unwrap();
    assert_eq!(
        exported.report.dropped_channels,
        AttributeChannels {
            tangents: true,
            ..Default::default()
        }
    );
}

#[test]
fn ascii_ply_accepts_common_aliases_normalizes_integer_colors_and_reports_skips() {
    let ply = b"ply\nformat ascii 1.0\ncomment test\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty float s\nproperty float t\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\nproperty float confidence\nelement face 1\nproperty list uchar int vertex_index\nproperty uint material_id\nproperty uchar quality\nelement edge 1\nproperty int vertex1\nproperty list uchar int samples\nend_header\n0 0 0 0 0 1 0 0 255 0 0 255 .5\n1 0 0 0 0 1 1 0 0 128 0 128 .6\n0 1 0 0 0 1 0 1 0 0 64 0 .7\n3 0 1 2 9 4\n0 2 5 6\n";
    let imported = import_mesh(ply, None, Default::default()).unwrap();
    assert_eq!(imported.mesh.triangles(), &[[0, 1, 2]]);
    assert_eq!(imported.mesh.triangle_materials(), Some(&[9][..]));
    assert_eq!(
        imported.mesh.attributes().colors_0.as_ref().unwrap()[1],
        [0.0, 128.0 / 255.0, 0.0, 128.0 / 255.0]
    );
    assert!(
        imported
            .report
            .warnings
            .contains(&MeshIoWarning::PlyElementIgnored("edge".into()))
    );
    assert!(
        imported
            .report
            .warnings
            .contains(&MeshIoWarning::PlyPropertyIgnored {
                element: "vertex".into(),
                property: "confidence".into(),
            })
    );
    assert!(
        imported
            .report
            .warnings
            .contains(&MeshIoWarning::PlyPropertyIgnored {
                element: "face".into(),
                property: "quality".into(),
            })
    );
}

#[test]
fn concave_polygon_policy_is_explicit_and_provenance_is_exhaustive() {
    let ply = b"ply\nformat ascii 1.0\nelement vertex 5\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar uint vertex_indices\nend_header\n0 0 0\n2 0 0\n1 1 0\n2 2 0\n0 2 0\n5 0 1 2 3 4\n";
    let imported = import_mesh(ply, None, Default::default()).unwrap();
    assert_eq!(imported.mesh.triangle_count(), 3);
    assert_eq!(
        imported.report.source_corner_to_output_vertex,
        vec![0, 1, 2, 3, 4]
    );
    assert_eq!(
        imported
            .report
            .output_triangle_sources
            .iter()
            .map(|source| (source.source_face, source.triangle_in_source_face))
            .collect::<Vec<_>>(),
        vec![(0, 0), (0, 1), (0, 2)]
    );
    let rejected = import_mesh(
        ply,
        None,
        MeshImportOptions {
            ply_polygons: PlyPolygonPolicy::Reject,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(rejected, MeshIoError::InvalidData { .. }));
    let fan = import_mesh(
        ply,
        None,
        MeshImportOptions {
            ply_polygons: PlyPolygonPolicy::Fan,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(fan.mesh.triangles(), &[[0, 1, 2], [0, 2, 3], [0, 3, 4]]);
}

#[test]
fn open_non_manifold_and_degenerate_topology_is_retained_and_measured() {
    let ply = b"ply\nformat ascii 1.0\nelement vertex 5\nproperty float x\nproperty float y\nproperty float z\nelement face 4\nproperty list uchar uint vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n0 -1 0\n0 0 1\n3 0 1 2\n3 1 0 3\n3 0 1 4\n3 2 2 3\n";
    let imported = import_mesh(ply, None, Default::default()).unwrap();
    assert_eq!(imported.mesh.triangle_count(), 4);
    assert_eq!(imported.report.topology.non_manifold_edges, 1);
    assert!(imported.report.topology.boundary_edges > 0);
    assert_eq!(imported.report.topology.degenerate_triangles, 1);
}

#[test]
fn partial_vertex_channels_follow_the_explicit_policy() {
    let ply = b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nelement face 1\nproperty list uchar uint vertex_indices\nend_header\n0 0 0 1\n1 0 0 1\n0 1 0 1\n3 0 1 2\n";
    assert!(matches!(
        import_mesh(ply, None, Default::default()),
        Err(MeshIoError::InvalidData { .. })
    ));
    let imported = import_mesh(
        ply,
        None,
        MeshImportOptions {
            partial_attributes: PartialAttributePolicy::DropIncomplete,
            ..Default::default()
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
fn malformed_and_adversarial_ply_inputs_are_rejected() {
    let cases: &[&[u8]] = &[
        b"ply\nformat ascii 1.1\nelement vertex 0\nend_header\n",
        b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list float int vertex_indices\nend_header\n",
        b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nproperty float u\nproperty float s\nelement face 1\nproperty list uchar uint vertex_indices\nend_header\n",
        b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 NaN 0\n3 0 1 2\n",
        b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 -1 2\n",
        b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 9\n",
    ];
    for bytes in cases {
        assert!(import_mesh(bytes, None, Default::default()).is_err());
    }
}

#[test]
fn bounded_adversarial_byte_sequences_never_panic_in_any_ply_decoder() {
    let limits = MeshIoLimits {
        max_input_bytes: 256,
        max_output_bytes: 1_024,
        max_working_bytes: 16 * 1_024,
        max_vertices: 32,
        max_triangles: 32,
        max_obj_face_vertices: 16,
        max_obj_polygon_work: 1_024,
        max_obj_token_bytes: 64,
        max_line_bytes: 128,
    };
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    for length in 0..128 {
        let mut bytes = vec![0_u8; length];
        for byte in &mut bytes {
            state ^= state << 7;
            state ^= state >> 9;
            state ^= state << 8;
            *byte = state as u8;
        }
        for format in [
            MeshFileFormat::PlyAscii,
            MeshFileFormat::PlyBinaryLittleEndian,
            MeshFileFormat::PlyBinaryBigEndian,
        ] {
            let _ = import_mesh(
                &bytes,
                Some(format),
                MeshImportOptions {
                    limits,
                    ..Default::default()
                },
            );
        }
    }
}

#[test]
fn binary_truncation_encoding_mismatch_and_trailing_data_are_rejected() {
    let source = attributed_mesh();
    let mut binary = export_mesh(
        &source,
        MeshFileFormat::PlyBinaryBigEndian,
        Default::default(),
    )
    .unwrap()
    .bytes;
    binary.pop();
    assert!(import_mesh(&binary, None, Default::default()).is_err());

    let little = export_mesh(
        &source,
        MeshFileFormat::PlyBinaryLittleEndian,
        Default::default(),
    )
    .unwrap();
    assert!(
        import_mesh(
            &little.bytes,
            Some(MeshFileFormat::PlyBinaryBigEndian),
            Default::default()
        )
        .is_err()
    );

    let mut ascii = export_mesh(&source, MeshFileFormat::PlyAscii, Default::default())
        .unwrap()
        .bytes;
    ascii.extend_from_slice(b"junk");
    assert!(import_mesh(&ascii, None, Default::default()).is_err());
    let accepted = import_mesh(
        &ascii,
        None,
        MeshImportOptions {
            reject_trailing_data: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(accepted.mesh, source);
}

#[test]
fn import_and_export_limits_preflight_resource_use() {
    let header = b"ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar uint vertex_indices\nend_header\n";
    let error = import_mesh(
        header,
        None,
        MeshImportOptions {
            limits: MeshIoLimits {
                max_vertices: 3,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        MeshIoError::ResourceLimit {
            resource: "vertices",
            ..
        }
    ));

    let error = import_mesh(
        header,
        None,
        MeshImportOptions {
            limits: MeshIoLimits {
                max_working_bytes: 1,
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

    let oversized_list = b"ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar uint vertex_indices\nend_header\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n4 0 1 2 3\n";
    let error = import_mesh(
        oversized_list,
        None,
        MeshImportOptions {
            limits: MeshIoLimits {
                max_obj_face_vertices: 3,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(error, MeshIoError::ResourceLimit { .. }));

    let error = import_mesh(
        oversized_list,
        None,
        MeshImportOptions {
            limits: MeshIoLimits {
                max_triangles: 1,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        MeshIoError::ResourceLimit {
            resource: "triangles",
            ..
        }
    ));

    let error = import_mesh(
        oversized_list,
        None,
        MeshImportOptions {
            limits: MeshIoLimits {
                max_obj_polygon_work: 1,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        MeshIoError::ResourceLimit {
            resource: "PLY polygon triangulation operations",
            ..
        }
    ));

    let source = attributed_mesh();
    let error = export_mesh(
        &source,
        MeshFileFormat::PlyBinaryLittleEndian,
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

#[test]
fn format_detection_requires_a_real_ply_header_encoding() {
    assert_eq!(
        detect_mesh_format(b"ply\nformat ascii 1.0\nend_header\n").unwrap(),
        MeshFileFormat::PlyAscii
    );
    assert_eq!(
        detect_mesh_format(b"ply\r\nformat binary_little_endian 1.0\r\nend_header\r\n").unwrap(),
        MeshFileFormat::PlyBinaryLittleEndian
    );
    assert_eq!(
        detect_mesh_format(b"ply\nformat binary_big_endian 1.0\nend_header\n").unwrap(),
        MeshFileFormat::PlyBinaryBigEndian
    );
    assert!(detect_mesh_format(b"ply\nformat ascii 2.0\nend_header\n").is_err());
}

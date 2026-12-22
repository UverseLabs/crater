use std::collections::{BTreeMap, BTreeSet};
use std::hint::black_box;
use std::time::Instant;

use crater::{
    ElementReindexMap, Mat4, Mesh, MeshAttributes, MeshConcatenation, MeshConcatenationMaps,
    MeshConcatenationOptions, MeshElementSource, MeshInstance, MeshOpsError, MeshOpsLimits,
    MeshReindexMaps, MeshSubset, MeshSubsetOptions, Vec3, VertexIndexingPolicy,
    concatenate_mesh_instances, extract_mesh_triangle_mask, extract_mesh_triangles,
    extract_unique_mesh_triangle_mask, extract_unique_mesh_triangles, primitives,
};

fn attributed_soup() -> Mesh {
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [9.0, 9.0, 9.0],
    ];
    let vertex_count = vertices.len();
    Mesh::new_with_attributes(
        vertices,
        vec![[4, 2, 4], [5, 4, 2], [5, 4, 3], [5, 4, 3]],
        MeshAttributes {
            normals: Some(vec![[0.0, 0.0, 1.0]; vertex_count]),
            tangents: Some(
                (0..vertex_count)
                    .map(|index| [1.0, 0.0, 0.0, if index % 2 == 0 { 1.0 } else { -1.0 }])
                    .collect(),
            ),
            tex_coords_0: Some(
                (0..vertex_count)
                    .map(|index| [index as f32, index as f32 + 0.5])
                    .collect(),
            ),
            colors_0: Some(
                (0..vertex_count)
                    .map(|index| [index as f32, 0.25, 0.75, 1.0])
                    .collect(),
            ),
        },
        Some(vec![10, 11, 12, 13]),
    )
    .unwrap()
}

#[test]
fn id_subset_compacts_in_source_order_and_maps_repeated_ids() {
    let source = attributed_soup();
    let result = extract_mesh_triangles(
        &source,
        &[2, 0, 2],
        MeshSubsetOptions {
            vertex_indexing: VertexIndexingPolicy::Compact,
            ..MeshSubsetOptions::default()
        },
    )
    .unwrap();

    assert_eq!(result.maps.vertices.output_to_source, vec![2, 3, 4, 5]);
    assert_eq!(
        result.mesh.vertices(),
        &[
            source.vertices()[2],
            source.vertices()[3],
            source.vertices()[4],
            source.vertices()[5],
        ]
    );
    assert_eq!(result.mesh.triangles(), &[[3, 2, 1], [2, 0, 2], [3, 2, 1]]);
    assert_eq!(result.mesh.triangle_materials(), Some(&[12, 10, 12][..]));
    assert_eq!(result.maps.vertices.outputs_for_source(0), Some(&[][..]));
    assert_eq!(result.maps.vertices.outputs_for_source(2), Some(&[0][..]));
    assert_eq!(result.maps.triangles.output_to_source, vec![2, 0, 2]);
    assert_eq!(
        result.maps.triangles.outputs_for_source(2),
        Some(&[0, 2][..])
    );
    assert_eq!(
        result.mesh.attributes().tex_coords_0.as_deref().unwrap(),
        &[
            source.attributes().tex_coords_0.as_ref().unwrap()[2],
            source.attributes().tex_coords_0.as_ref().unwrap()[3],
            source.attributes().tex_coords_0.as_ref().unwrap()[4],
            source.attributes().tex_coords_0.as_ref().unwrap()[5],
        ]
    );
}

#[test]
fn preserving_all_triangles_leaves_pathological_soup_bit_identical() {
    let source = attributed_soup();
    let topology = source.topology_report();
    assert!(topology.boundary_edges > 0);
    assert!(topology.non_manifold_edges > 0);
    assert!(topology.degenerate_triangles > 0);

    let result = extract_mesh_triangle_mask(
        &source,
        &[true; 4],
        MeshSubsetOptions {
            vertex_indexing: VertexIndexingPolicy::Preserve,
            ..MeshSubsetOptions::default()
        },
    )
    .unwrap();
    assert_eq!(result.mesh, source);
}

#[test]
fn mask_subset_can_preserve_the_complete_vertex_index_space() {
    let source = attributed_soup();
    let result = extract_mesh_triangle_mask(
        &source,
        &[true, false, false, true],
        MeshSubsetOptions {
            vertex_indexing: VertexIndexingPolicy::Preserve,
            ..MeshSubsetOptions::default()
        },
    )
    .unwrap();

    assert_eq!(result.mesh.vertices(), source.vertices());
    assert_eq!(result.mesh.attributes(), source.attributes());
    assert_eq!(
        result.mesh.triangles(),
        &[source.triangles()[0], source.triangles()[3]]
    );
    assert_eq!(result.mesh.triangle_materials(), Some(&[10, 13][..]));
    assert_eq!(
        result.maps.vertices.output_to_source,
        (0..source.vertex_count() as u32).collect::<Vec<_>>()
    );
    assert_eq!(result.maps.triangles.output_to_source, vec![0, 3]);
    assert_eq!(result.maps.triangles.outputs_for_source(1), Some(&[][..]));
}

#[test]
fn unique_mask_subset_matches_general_subset_and_direct_maps() {
    let source = attributed_soup();
    let mask = [true, false, true, false];

    for vertex_indexing in [
        VertexIndexingPolicy::Compact,
        VertexIndexingPolicy::Preserve,
    ] {
        let options = MeshSubsetOptions {
            vertex_indexing,
            ..MeshSubsetOptions::default()
        };
        let general = extract_mesh_triangle_mask(&source, &mask, options).unwrap();
        let unique = extract_unique_mesh_triangle_mask(&source, &mask, options).unwrap();

        assert_eq!(unique.mesh, general.mesh);
        assert_eq!(unique.maps.triangles.output_to_source(), &[0, 2]);
        assert_eq!(
            unique.maps.triangles.source_to_output(),
            &[0, u32::MAX, 1, u32::MAX]
        );
        assert_eq!(unique.maps.triangles.source_for_output(1), Some(2));
        assert_eq!(unique.maps.triangles.source_for_output(2), None);
        assert_eq!(unique.maps.triangles.output_for_source(2), Some(1));
        assert_eq!(unique.maps.triangles.output_for_source(1), None);
        assert_eq!(unique.maps.triangles.output_for_source(99), None);

        let expanded = unique.into_csr().unwrap();
        assert_eq!(expanded.mesh, general.mesh);
        assert_eq!(expanded.maps.vertices, general.maps.vertices);
        assert_eq!(expanded.maps.triangles, general.maps.triangles);
    }
}

#[test]
fn unique_mask_subset_preserves_attributes_materials_and_unreferenced_vertices() {
    let source = attributed_soup();
    let compact = extract_unique_mesh_triangle_mask(
        &source,
        &[false, false, true, false],
        MeshSubsetOptions::default(),
    )
    .unwrap();
    assert_eq!(compact.maps.vertices.output_to_source(), &[3, 4, 5]);
    assert_eq!(compact.maps.vertices.output_for_source(6), None);
    assert_eq!(compact.mesh.triangle_materials(), Some(&[12][..]));
    assert_eq!(
        compact.mesh.attributes().colors_0.as_ref().unwrap(),
        &[
            source.attributes().colors_0.as_ref().unwrap()[3],
            source.attributes().colors_0.as_ref().unwrap()[4],
            source.attributes().colors_0.as_ref().unwrap()[5],
        ]
    );

    let preserved = extract_unique_mesh_triangle_mask(
        &source,
        &[true; 4],
        MeshSubsetOptions {
            vertex_indexing: VertexIndexingPolicy::Preserve,
            ..MeshSubsetOptions::default()
        },
    )
    .unwrap();
    assert_eq!(preserved.mesh, source);
    assert_eq!(preserved.maps.vertices.output_for_source(6), Some(6));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn parallel_unique_mask_path_matches_general_subset_exactly() {
    let vertex_count = 140_003_usize;
    let triangle_count = 210_007_usize;
    let vertices = (0..vertex_count)
        .map(|vertex| [vertex as f32, (vertex % 17) as f32, (vertex % 31) as f32])
        .collect();
    let triangles = (0..triangle_count)
        .map(|triangle| {
            let first = triangle % (vertex_count - 2);
            [first as u32, (first + 1) as u32, (first + 2) as u32]
        })
        .collect();
    let source = Mesh::new(vertices, triangles).unwrap();
    let mask = vec![true; triangle_count];

    let unique =
        extract_unique_mesh_triangle_mask(&source, &mask, MeshSubsetOptions::default()).unwrap();
    let general = extract_mesh_triangle_mask(&source, &mask, MeshSubsetOptions::default()).unwrap();
    let expanded = unique.into_csr().unwrap();

    assert_eq!(expanded.mesh, general.mesh);
    assert_eq!(expanded.maps.vertices, general.maps.vertices);
    assert_eq!(expanded.maps.triangles, general.maps.triangles);
}

#[test]
fn subset_rejects_empty_invalid_and_over_budget_requests() {
    let source = attributed_soup();

    assert!(matches!(
        extract_mesh_triangles(&source, &[], MeshSubsetOptions::default()),
        Err(MeshOpsError::EmptySelection)
    ));
    assert!(matches!(
        extract_mesh_triangle_mask(&source, &[false; 4], MeshSubsetOptions::default()),
        Err(MeshOpsError::EmptySelection)
    ));
    assert!(matches!(
        extract_mesh_triangle_mask(&source, &[true], MeshSubsetOptions::default()),
        Err(MeshOpsError::InvalidMaskLength { .. })
    ));
    assert!(matches!(
        extract_unique_mesh_triangle_mask(&source, &[false; 4], MeshSubsetOptions::default()),
        Err(MeshOpsError::EmptySelection)
    ));
    assert!(matches!(
        extract_unique_mesh_triangle_mask(&source, &[true], MeshSubsetOptions::default()),
        Err(MeshOpsError::InvalidMaskLength { .. })
    ));
    assert!(matches!(
        extract_mesh_triangles(&source, &[4], MeshSubsetOptions::default()),
        Err(MeshOpsError::InvalidTriangleId {
            selection_index: 0,
            triangle: 4,
            ..
        })
    ));

    let mut options = MeshSubsetOptions::default();
    options.limits.max_output_vertices = 2;
    assert!(matches!(
        extract_mesh_triangles(&source, &[2], options),
        Err(MeshOpsError::ResourceLimit {
            resource: "output vertices",
            ..
        })
    ));
    let mut options = MeshSubsetOptions::default();
    options.limits.max_workspace_bytes = 1;
    assert!(matches!(
        extract_mesh_triangles(&source, &[2], options),
        Err(MeshOpsError::ResourceLimit {
            resource: "workspace bytes",
            ..
        })
    ));
    assert!(matches!(
        extract_unique_mesh_triangle_mask(&source, &[false, false, true, false], options),
        Err(MeshOpsError::ResourceLimit {
            resource: "workspace bytes",
            ..
        })
    ));
}

fn directional_mesh(material: u32) -> Mesh {
    Mesh::new_with_attributes(
        vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        vec![[0, 1, 2], [0, 0, 1]],
        MeshAttributes {
            normals: Some(vec![[1.0, 0.0, 0.0]; 3]),
            tangents: Some(vec![[0.0, 1.0, 0.0, 1.0]; 3]),
            tex_coords_0: Some(vec![[0.25, 0.75]; 3]),
            colors_0: Some(vec![[0.1, 0.2, 0.3, 1.0]; 3]),
        },
        Some(vec![material, material + 1]),
    )
    .unwrap()
}

#[test]
fn concatenation_transforms_directions_and_preserves_soup_and_channels() {
    let first = directional_mesh(7);
    let second = directional_mesh(17);
    let transform = Mat4::from_translation(Vec3::new(5.0, 6.0, 7.0))
        * Mat4::from_scale(Vec3::new(-2.0, 3.0, 4.0));
    let result = concatenate_mesh_instances(
        &[
            MeshInstance::new(&first),
            MeshInstance::with_transform(&second, transform),
        ],
        MeshConcatenationOptions::default(),
    )
    .unwrap();

    assert_eq!(result.mesh.vertex_count(), 6);
    assert_eq!(
        result.mesh.triangles(),
        &[[0, 1, 2], [0, 0, 1], [3, 4, 5], [3, 3, 4]]
    );
    assert_eq!(result.mesh.triangle_materials(), Some(&[7, 8, 17, 18][..]));
    assert_eq!(result.mesh.vertices()[3], [3.0, 6.0, 7.0]);
    assert_eq!(
        result.mesh.attributes().normals.as_ref().unwrap()[3],
        [-1.0, 0.0, 0.0]
    );
    assert_eq!(
        result.mesh.attributes().tangents.as_ref().unwrap()[3],
        [0.0, 1.0, 0.0, -1.0]
    );
    assert_eq!(
        result.mesh.attributes().tex_coords_0.as_ref().unwrap()[3],
        [0.25, 0.75]
    );
    assert_eq!(result.maps.vertex_offsets, vec![0, 3, 6]);
    assert_eq!(result.maps.triangle_offsets, vec![0, 2, 4]);
    assert_eq!(result.maps.output_vertex(1, 2), Some(5));
    assert_eq!(result.maps.output_vertex(1, 3), None);
    assert_eq!(result.maps.output_triangle(1, 1), Some(3));
    assert_eq!(
        result.maps.output_triangle_sources[2],
        crater::MeshElementSource {
            input: 1,
            element: 0,
        }
    );
}

#[test]
fn concatenation_rejects_missing_channels_materials_and_invalid_transforms() {
    let attributed = directional_mesh(3);
    let plain = Mesh::new(
        attributed.vertices().to_vec(),
        attributed.triangles().to_vec(),
    )
    .unwrap();
    let no_materials = Mesh::new_with_attributes(
        attributed.vertices().to_vec(),
        attributed.triangles().to_vec(),
        attributed.attributes().clone(),
        None,
    )
    .unwrap();

    assert!(matches!(
        concatenate_mesh_instances(
            &[MeshInstance::new(&attributed), MeshInstance::new(&plain)],
            MeshConcatenationOptions::default()
        ),
        Err(MeshOpsError::IncompatibleChannelLayout {
            input: 1,
            channel: "normal channel",
            ..
        })
    ));
    assert!(matches!(
        concatenate_mesh_instances(
            &[
                MeshInstance::new(&attributed),
                MeshInstance::new(&no_materials)
            ],
            MeshConcatenationOptions::default()
        ),
        Err(MeshOpsError::IncompatibleChannelLayout {
            input: 1,
            channel: "triangle-material channel",
            ..
        })
    ));
    assert!(matches!(
        concatenate_mesh_instances(
            &[MeshInstance::with_transform(
                &attributed,
                Mat4::from_scale(Vec3::new(1.0, 0.0, 1.0))
            )],
            MeshConcatenationOptions::default()
        ),
        Err(MeshOpsError::InvalidTransform { input: 0 })
    ));
}

/// A source large enough for the parallel append path (vertices plus
/// triangles above its threshold), with direction channels that a general
/// transform changes.
#[cfg(not(target_arch = "wasm32"))]
fn large_directional_source() -> Mesh {
    let geometry = primitives::deformed_sphere(1.0, 384, 192).unwrap();
    let vertex_count = geometry.vertex_count();
    let triangle_count = geometry.triangle_count();
    assert!(vertex_count + triangle_count >= 131_072);
    let normals: Vec<[f32; 3]> = geometry
        .vertices()
        .iter()
        .map(|&position| Vec3::from(position).normalize_or(Vec3::Z).to_array())
        .collect();
    let tangents = normals
        .iter()
        .enumerate()
        .map(|(index, &normal)| {
            let normal = Vec3::from(normal);
            let axis = if normal.x.abs() < 0.5 { Vec3::X } else { Vec3::Y };
            let direction = normal.cross(axis).normalize_or(Vec3::X);
            let handedness = if index % 3 == 0 { -1.0 } else { 1.0 };
            [direction.x, direction.y, direction.z, handedness]
        })
        .collect();
    Mesh::new_with_attributes(
        geometry.vertices().to_vec(),
        geometry.triangles().to_vec(),
        MeshAttributes {
            normals: Some(normals),
            tangents: Some(tangents),
            tex_coords_0: Some(
                (0..vertex_count)
                    .map(|index| [index as f32 / 7.0, (index % 13) as f32 / 3.0])
                    .collect(),
            ),
            colors_0: Some(
                (0..vertex_count)
                    .map(|index| [index as f32 % 17.0 / 17.0, 0.25, 0.75, 1.0])
                    .collect(),
            ),
        },
        Some(
            (0..triangle_count)
                .map(|triangle| (triangle % 11) as u32)
                .collect(),
        ),
    )
    .unwrap()
}

/// The same call on a one-thread pool, which takes the serial append path.
#[cfg(not(target_arch = "wasm32"))]
fn serial_concatenation(
    instances: &[MeshInstance<'_>],
) -> Result<MeshConcatenation, MeshOpsError> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| concatenate_mesh_instances(instances, MeshConcatenationOptions::default()))
}

#[cfg(not(target_arch = "wasm32"))]
fn parallel_concatenation(
    instances: &[MeshInstance<'_>],
) -> Result<MeshConcatenation, MeshOpsError> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap()
        .install(|| concatenate_mesh_instances(instances, MeshConcatenationOptions::default()))
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn parallel_concatenation_matches_the_serial_path_bit_for_bit() {
    let attributed = large_directional_source();
    let geometry_only = Mesh::new(
        attributed.vertices().to_vec(),
        attributed.triangles().to_vec(),
    )
    .unwrap();
    // A general (non-dyadic) affine map and a reflected one.
    let general = Mat4::from_translation(Vec3::new(0.3, -1.7, 2.9))
        * Mat4::from_rotation_y(0.61)
        * Mat4::from_rotation_x(-1.13)
        * Mat4::from_scale(Vec3::new(1.37, 0.71, 2.3));
    let reflected = Mat4::from_translation(Vec3::new(-4.0, 0.125, 0.0))
        * Mat4::from_rotation_z(2.2)
        * Mat4::from_scale(Vec3::new(-0.9, 1.1, 0.45));

    for source in [&attributed, &geometry_only] {
        for transforms in [vec![general], vec![general, reflected, Mat4::IDENTITY]] {
            let instances: Vec<_> = transforms
                .iter()
                .map(|&transform| MeshInstance::with_transform(source, transform))
                .collect();
            let serial = serial_concatenation(&instances).unwrap();
            let parallel = parallel_concatenation(&instances).unwrap();

            let bits3 = |values: &[[f32; 3]]| -> Vec<[u32; 3]> {
                values.iter().map(|value| value.map(f32::to_bits)).collect()
            };
            let bits4 = |values: &[[f32; 4]]| -> Vec<[u32; 4]> {
                values.iter().map(|value| value.map(f32::to_bits)).collect()
            };
            assert_eq!(bits3(parallel.mesh.vertices()), bits3(serial.mesh.vertices()));
            assert_eq!(parallel.mesh.triangles(), serial.mesh.triangles());
            assert_eq!(
                parallel.mesh.triangle_materials(),
                serial.mesh.triangle_materials()
            );
            let (actual, expected) = (parallel.mesh.attributes(), serial.mesh.attributes());
            assert_eq!(
                actual.normals.as_deref().map(bits3),
                expected.normals.as_deref().map(bits3)
            );
            assert_eq!(
                actual.tangents.as_deref().map(bits4),
                expected.tangents.as_deref().map(bits4)
            );
            assert_eq!(actual.tex_coords_0, expected.tex_coords_0);
            assert_eq!(
                actual.colors_0.as_deref().map(bits4),
                expected.colors_0.as_deref().map(bits4)
            );
            assert_eq!(parallel.maps.vertex_offsets, serial.maps.vertex_offsets);
            assert_eq!(parallel.maps.triangle_offsets, serial.maps.triangle_offsets);
            assert_eq!(
                parallel.maps.output_vertex_sources,
                serial.maps.output_vertex_sources
            );
            assert_eq!(
                parallel.maps.output_triangle_sources,
                serial.maps.output_triangle_sources
            );
            assert_eq!(
                parallel.mesh.vertex_count(),
                source.vertex_count() * transforms.len()
            );
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn parallel_concatenation_reports_the_serial_first_error() {
    let source = large_directional_source();
    // Two positions that a doubling transform pushes past f32: the lower
    // source vertex is the error, in whichever chunk it lies.
    let (low, high) = (40_001_usize, 70_003_usize);
    let mut vertices = source.vertices().to_vec();
    vertices[low] = [3.0e38, 0.0, 0.0];
    vertices[high] = [0.0, -3.0e38, 0.0];
    let overflowing = Mesh::new_with_attributes(
        vertices,
        source.triangles().to_vec(),
        source.attributes().clone(),
        source.triangle_materials().map(<[u32]>::to_vec),
    )
    .unwrap();
    let doubling = Mat4::from_scale(Vec3::splat(2.0));

    let first = [MeshInstance::with_transform(&overflowing, doubling)];
    let second = [
        MeshInstance::with_transform(&overflowing, Mat4::IDENTITY),
        MeshInstance::with_transform(&overflowing, doubling),
    ];
    for (instances, input) in [(&first[..], 0_usize), (&second[..], 1_usize)] {
        let serial = serial_concatenation(instances).unwrap_err();
        let parallel = parallel_concatenation(instances).unwrap_err();
        assert_eq!(format!("{parallel:?}"), format!("{serial:?}"));
        assert!(matches!(
            parallel,
            MeshOpsError::UnrepresentableTransformedValue {
                input: actual_input,
                channel: "position",
                element,
            } if actual_input == input && element == low
        ));
    }
}

/// A synthetic mesh with the given element counts (around the chunk and
/// parallel thresholds of the kernels) and channel mix, with some `-0.0`
/// coordinates.
fn channel_mix_source(
    vertex_count: usize,
    triangle_count: usize,
    channels: [bool; 4],
    materials: bool,
) -> Mesh {
    let vertices: Vec<[f32; 3]> = (0..vertex_count)
        .map(|vertex| {
            let angle = vertex as f32 * 0.37;
            let height = if vertex % 5 == 0 { -0.0 } else { vertex as f32 * 1.0e-4 };
            [angle.cos() * 1.7, angle.sin() * 0.9, height]
        })
        .collect();
    let triangles: Vec<[u32; 3]> = (0..triangle_count)
        .map(|triangle| {
            let first = (triangle * 7) % (vertex_count - 2);
            [first as u32, (first + 1) as u32, (first + 2) as u32]
        })
        .collect();
    let unit = |vertex: usize| {
        Vec3::new(
            (vertex % 11) as f32 - 5.0,
            (vertex % 7) as f32 - 3.2,
            (vertex % 3) as f32 + 0.25,
        )
        .normalize()
    };
    Mesh::new_with_attributes(
        vertices,
        triangles,
        MeshAttributes {
            normals: channels[0].then(|| (0..vertex_count).map(|v| unit(v).to_array()).collect()),
            tangents: channels[1].then(|| {
                (0..vertex_count)
                    .map(|v| {
                        let direction = unit(v + 3);
                        let handedness = if v % 3 == 0 { -1.0 } else { 1.0 };
                        [direction.x, direction.y, direction.z, handedness]
                    })
                    .collect()
            }),
            tex_coords_0: channels[2]
                .then(|| (0..vertex_count).map(|v| [v as f32 / 7.0, (v % 13) as f32 / 3.0]).collect()),
            colors_0: channels[3].then(|| {
                (0..vertex_count)
                    .map(|v| [v as f32 % 17.0 / 17.0, 0.25, 0.75, 1.0])
                    .collect()
            }),
        },
        materials.then(|| (0..triangle_count).map(|t| (t % 11) as u32).collect()),
    )
    .unwrap()
}

/// The sequential per-element concatenation that the chunked kernel must
/// reproduce bit for bit: one loop over the vertices and one over the
/// triangles of each instance, pushing every value.
fn sequential_concatenation(mesh: &Mesh, transforms: &[Mat4]) -> MeshConcatenation {
    let source = mesh.attributes();
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    let mut normals = source.normals.as_ref().map(|_| Vec::new());
    let mut tangents = source.tangents.as_ref().map(|_| Vec::new());
    let mut tex_coords_0 = source.tex_coords_0.as_ref().map(|_| Vec::new());
    let mut colors_0 = source.colors_0.as_ref().map(|_| Vec::new());
    let mut materials = mesh.triangle_materials().map(|_| Vec::new());
    let mut maps = MeshConcatenationMaps {
        vertex_offsets: Vec::new(),
        triangle_offsets: Vec::new(),
        output_vertex_sources: Vec::new(),
        output_triangle_sources: Vec::new(),
    };
    for (input, &transform) in transforms.iter().enumerate() {
        maps.vertex_offsets.push(vertices.len());
        maps.triangle_offsets.push(triangles.len());
        let vertex_offset = vertices.len() as u32;
        let linear = glam::Mat3::from_mat4(transform);
        let normal_transform = linear.inverse().transpose();
        let orientation_sign = linear.determinant().signum();
        for (vertex, &position) in mesh.vertices().iter().enumerate() {
            vertices.push(transform.transform_point3(Vec3::from(position)).to_array());
            maps.output_vertex_sources.push(MeshElementSource {
                input: input as u32,
                element: vertex as u32,
            });
            if let (Some(source), Some(output)) = (&source.normals, &mut normals) {
                output.push(
                    (normal_transform * Vec3::from(source[vertex]))
                        .normalize_or_zero()
                        .to_array(),
                );
            }
            if let (Some(source), Some(output)) = (&source.tangents, &mut tangents) {
                let tangent = source[vertex];
                let direction =
                    (linear * Vec3::new(tangent[0], tangent[1], tangent[2])).normalize_or_zero();
                output.push([
                    direction.x,
                    direction.y,
                    direction.z,
                    tangent[3] * orientation_sign,
                ]);
            }
            if let (Some(source), Some(output)) = (&source.tex_coords_0, &mut tex_coords_0) {
                output.push(source[vertex]);
            }
            if let (Some(source), Some(output)) = (&source.colors_0, &mut colors_0) {
                output.push(source[vertex]);
            }
        }
        for (triangle, &corners) in mesh.triangles().iter().enumerate() {
            triangles.push(corners.map(|vertex| vertex + vertex_offset));
            maps.output_triangle_sources.push(MeshElementSource {
                input: input as u32,
                element: triangle as u32,
            });
            if let (Some(source), Some(output)) = (mesh.triangle_materials(), &mut materials) {
                output.push(source[triangle]);
            }
        }
    }
    maps.vertex_offsets.push(vertices.len());
    maps.triangle_offsets.push(triangles.len());
    MeshConcatenation {
        mesh: Mesh::new_with_attributes(
            vertices,
            triangles,
            MeshAttributes {
                normals,
                tangents,
                tex_coords_0,
                colors_0,
            },
            materials,
        )
        .unwrap(),
        maps,
    }
}

/// The preserve-indexing subset written element by element.
fn sequential_preserve_subset(mesh: &Mesh, selected: &[u32]) -> MeshSubset {
    let triangles = selected
        .iter()
        .map(|&triangle| mesh.triangles()[triangle as usize])
        .collect();
    let materials = mesh
        .triangle_materials()
        .map(|materials| selected.iter().map(|&t| materials[t as usize]).collect());
    MeshSubset {
        mesh: Mesh::new_with_attributes(
            mesh.vertices().to_vec(),
            triangles,
            mesh.attributes().clone(),
            materials,
        )
        .unwrap(),
        maps: MeshReindexMaps {
            vertices: reference_element_map(
                mesh.vertex_count(),
                (0..mesh.vertex_count() as u32).collect(),
            ),
            triangles: reference_element_map(mesh.triangle_count(), selected.to_vec()),
        },
    }
}

/// Every float of a mesh as its bits, so `-0.0` and `0.0` differ.
fn mesh_bits(mesh: &Mesh) -> Vec<u32> {
    let attributes = mesh.attributes();
    let mut bits: Vec<u32> = mesh.vertices().iter().flatten().map(|v| v.to_bits()).collect();
    bits.push(u32::MAX);
    bits.extend(mesh.triangles().iter().flatten());
    bits.push(u32::MAX);
    bits.extend(attributes.normals.iter().flatten().flatten().map(|v| v.to_bits()));
    bits.push(u32::MAX);
    bits.extend(attributes.tangents.iter().flatten().flatten().map(|v| v.to_bits()));
    bits.push(u32::MAX);
    bits.extend(attributes.tex_coords_0.iter().flatten().flatten().map(|v| v.to_bits()));
    bits.push(u32::MAX);
    bits.extend(attributes.colors_0.iter().flatten().flatten().map(|v| v.to_bits()));
    bits.push(u32::MAX);
    bits.extend(mesh.triangle_materials().into_iter().flatten());
    bits
}

#[cfg(not(target_arch = "wasm32"))]
fn on_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(work)
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn chunked_kernels_match_the_sequential_references_for_every_operation_and_channel_mix() {
    let general = Mat4::from_translation(Vec3::new(0.3, -1.7, 2.9))
        * Mat4::from_rotation_y(0.61)
        * Mat4::from_rotation_x(-1.13)
        * Mat4::from_scale(Vec3::new(1.37, 0.71, 2.3));
    let reflected = Mat4::from_translation(Vec3::new(-4.0, 0.125, 0.0))
        * Mat4::from_rotation_z(2.2)
        * Mat4::from_scale(Vec3::new(-0.9, 1.1, 0.45));
    let preserve = MeshSubsetOptions {
        vertex_indexing: VertexIndexingPolicy::Preserve,
        ..Default::default()
    };
    // One chunk, the chunk boundary, below and above the parallel threshold.
    let sizes = [
        (5, 3),
        (16_384, 16_385),
        (16_385, 40_000),
        (65_535, 65_536),
        (70_001, 140_003),
    ];
    let mixes = [
        ([false, false, false, false], false),
        ([true, false, false, false], false),
        ([true, true, false, false], true),
        ([false, false, true, true], false),
        ([false, false, false, false], true),
        ([true, true, true, true], true),
    ];
    for (vertex_count, triangle_count) in sizes {
        for (channels, materials) in mixes {
            let mesh = channel_mix_source(vertex_count, triangle_count, channels, materials);
            let label = format!("{vertex_count} vertices, channels {channels:?}, materials {materials}");

            // Copy (one transformed instance) and concatenation.
            for transforms in [vec![general], vec![general, reflected, Mat4::IDENTITY]] {
                let expected = sequential_concatenation(&mesh, &transforms);
                let instances: Vec<_> = transforms
                    .iter()
                    .map(|&transform| MeshInstance::with_transform(&mesh, transform))
                    .collect();
                for threads in [1, 8] {
                    let actual = on_pool(threads, || {
                        concatenate_mesh_instances(&instances, Default::default()).unwrap()
                    });
                    assert_eq!(
                        mesh_bits(&actual.mesh),
                        mesh_bits(&expected.mesh),
                        "{label}, {} instances, {threads} threads",
                        transforms.len()
                    );
                    assert_eq!(actual.maps, expected.maps, "{label} maps, {threads} threads");
                }
            }

            // Preserve-indexing subset: ascending, descending, irregular
            // descending, and an unordered selection with repeats.
            let count = triangle_count as u32;
            let mut irregular: Vec<u32> = (0..count)
                .filter(|triangle| triangle.wrapping_mul(2_654_435_761) >> 30 == 0)
                .collect();
            irregular.reverse();
            let selections: [Vec<u32>; 5] = [
                (0..count).step_by(3).collect(),
                (0..count).rev().step_by(4).collect(),
                irregular,
                (0..count).map(|triangle| (triangle * 5) % count).collect(),
                (0..count).collect(),
            ];
            for selected in selections.iter().filter(|selected| !selected.is_empty()) {
                let expected = sequential_preserve_subset(&mesh, selected);
                for threads in [1, 8] {
                    let actual =
                        on_pool(threads, || extract_mesh_triangles(&mesh, selected, preserve).unwrap());
                    assert_eq!(
                        mesh_bits(&actual.mesh),
                        mesh_bits(&expected.mesh),
                        "{label}, subset of {}, {threads} threads",
                        selected.len()
                    );
                    assert_eq!(actual.maps.vertices, expected.maps.vertices, "{label} vertex map");
                    assert_eq!(
                        actual.maps.triangles, expected.maps.triangles,
                        "{label} triangle map of {}, {threads} threads",
                        selected.len()
                    );
                }
                // The compact subset shares the gather helpers.
                let serial = on_pool(1, || {
                    extract_mesh_triangles(&mesh, selected, MeshSubsetOptions::default()).unwrap()
                });
                let parallel = on_pool(8, || {
                    extract_mesh_triangles(&mesh, selected, MeshSubsetOptions::default()).unwrap()
                });
                assert_eq!(mesh_bits(&parallel.mesh), mesh_bits(&serial.mesh), "{label} compact");
                assert_eq!(parallel.maps.vertices, serial.maps.vertices, "{label} compact map");
                assert_eq!(parallel.maps.triangles, serial.maps.triangles, "{label} compact map");
                // ... and both equal the ordered-set reference.
                let reference = straightforward_compact_subset(&mesh, selected);
                assert_eq!(mesh_bits(&serial.mesh), mesh_bits(&reference.mesh), "{label} compact reference");
                assert_eq!(serial.maps.vertices, reference.maps.vertices, "{label} compact reference map");
                assert_eq!(serial.maps.triangles, reference.maps.triangles, "{label} compact reference map");
                // Distinct IDs: the unique-map subset equals the general one
                // for both vertex policies, serial and parallel; a selection
                // with repeats is refused at its first repeat.
                let mut seen = vec![false; mesh.triangle_count()];
                let first_repeat = selected
                    .iter()
                    .position(|&triangle| std::mem::replace(&mut seen[triangle as usize], true));
                for policy in [VertexIndexingPolicy::Compact, VertexIndexingPolicy::Preserve] {
                    let options = MeshSubsetOptions {
                        vertex_indexing: policy,
                        ..Default::default()
                    };
                    let general = extract_mesh_triangles(&mesh, selected, options).unwrap();
                    for threads in [1, 8] {
                        let unique = on_pool(threads, || {
                            extract_unique_mesh_triangles(&mesh, selected, options)
                        });
                        match first_repeat {
                            Some(selection_index) => assert!(
                                matches!(unique, Err(MeshOpsError::RepeatedTriangleId { selection_index: index, triangle })
                                    if index == selection_index && triangle == selected[selection_index]),
                                "{label} {policy:?} repeat, {threads} threads"
                            ),
                            None => {
                                let unique = unique.unwrap();
                                assert_eq!(
                                    mesh_bits(&unique.mesh),
                                    mesh_bits(&general.mesh),
                                    "{label} {policy:?} unique, {threads} threads"
                                );
                                for (unique, general) in [
                                    (&unique.maps.vertices, &general.maps.vertices),
                                    (&unique.maps.triangles, &general.maps.triangles),
                                ] {
                                    assert_eq!(unique.output_to_source(), general.output_to_source);
                                    assert_eq!(unique.source_count(), general.source_count());
                                    for source in 0..general.source_count() as u32 {
                                        let outputs = general.outputs_for_source(source).unwrap();
                                        assert_eq!(
                                            unique.output_for_source(source),
                                            outputs.first().copied(),
                                            "{label} {policy:?} unique map of {source}"
                                        );
                                        assert!(outputs.len() <= 1);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // The first invalid ID wins over a repeat and over later invalid
        // IDs, on the large-mesh path as on the general one.
        let mesh = channel_mix_source(vertex_count, triangle_count, [false; 4], false);
        let count = triangle_count as u32;
        let mut selected: Vec<u32> = (0..count).rev().step_by(3).collect();
        if selected.len() < 4 {
            continue;
        }
        let middle = selected.len() / 2;
        selected[1] = selected[0];
        selected[middle] = count + 7;
        selected.push(count);
        for policy in [VertexIndexingPolicy::Compact, VertexIndexingPolicy::Preserve] {
            let options = MeshSubsetOptions {
                vertex_indexing: policy,
                ..Default::default()
            };
            for threads in [1, 8] {
                let unique = on_pool(threads, || extract_unique_mesh_triangles(&mesh, &selected, options));
                assert!(
                    matches!(unique, Err(MeshOpsError::InvalidTriangleId { selection_index, triangle, triangle_count: total })
                        if selection_index == middle && triangle == count + 7 && total == triangle_count),
                    "{vertex_count} vertices {policy:?} invalid ID, {threads} threads"
                );
            }
        }
    }
}

#[test]
fn concatenation_rejects_empty_and_resource_limited_requests() {
    assert!(matches!(
        concatenate_mesh_instances(&[], MeshConcatenationOptions::default()),
        Err(MeshOpsError::EmptyInputs)
    ));

    let mesh = directional_mesh(1);
    let limits = MeshOpsLimits {
        max_inputs: 1,
        ..MeshOpsLimits::default()
    };
    assert!(matches!(
        concatenate_mesh_instances(
            &[MeshInstance::new(&mesh), MeshInstance::new(&mesh)],
            MeshConcatenationOptions { limits }
        ),
        Err(MeshOpsError::ResourceLimit {
            resource: "inputs",
            ..
        })
    ));

    let limits = MeshOpsLimits {
        max_workspace_bytes: 1,
        ..MeshOpsLimits::default()
    };
    assert!(matches!(
        concatenate_mesh_instances(
            &[MeshInstance::new(&mesh)],
            MeshConcatenationOptions { limits }
        ),
        Err(MeshOpsError::ResourceLimit {
            resource: "workspace bytes",
            ..
        })
    ));
}

fn benchmark_source() -> Mesh {
    let geometry = primitives::deformed_sphere(1.0, 128, 64).unwrap();
    let vertex_count = geometry.vertex_count();
    let triangle_count = geometry.triangle_count();
    Mesh::new_with_attributes(
        geometry.vertices().to_vec(),
        geometry.triangles().to_vec(),
        MeshAttributes {
            // Exact unit axes remain bit-identical when the translation-only
            // concatenation lane applies its inverse-transpose normalization.
            normals: Some(vec![[0.0, 0.0, 1.0]; vertex_count]),
            tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; vertex_count]),
            tex_coords_0: Some(
                (0..vertex_count)
                    .map(|index| {
                        let value = index as f32 / vertex_count as f32;
                        [value, 1.0 - value]
                    })
                    .collect(),
            ),
            colors_0: Some(
                (0..vertex_count)
                    .map(|index| [index as f32 % 17.0 / 17.0, 0.25, 0.75, 1.0])
                    .collect(),
            ),
        },
        Some(
            (0..triangle_count)
                .map(|triangle| (triangle % 11) as u32)
                .collect(),
        ),
    )
    .unwrap()
}

fn reference_element_map(source_count: usize, output_to_source: Vec<u32>) -> ElementReindexMap {
    let mut rows = BTreeMap::<u32, Vec<u32>>::new();
    for (output, &source) in output_to_source.iter().enumerate() {
        rows.entry(source).or_default().push(output as u32);
    }
    let mut source_to_output_offsets = Vec::with_capacity(source_count + 1);
    let mut source_to_output = Vec::with_capacity(output_to_source.len());
    source_to_output_offsets.push(0);
    for source in 0..source_count {
        if let Some(outputs) = rows.get(&(source as u32)) {
            source_to_output.extend_from_slice(outputs);
        }
        source_to_output_offsets.push(source_to_output.len());
    }
    ElementReindexMap {
        output_to_source,
        source_to_output_offsets,
        source_to_output,
    }
}

fn straightforward_compact_subset(source: &Mesh, selected: &[u32]) -> MeshSubset {
    let mut referenced = BTreeSet::new();
    for &triangle in selected {
        referenced.extend(source.triangles()[triangle as usize]);
    }
    let vertex_sources = referenced.into_iter().collect::<Vec<_>>();
    let remap = vertex_sources
        .iter()
        .enumerate()
        .map(|(output, &source)| (source, output as u32))
        .collect::<BTreeMap<_, _>>();
    let vertices = vertex_sources
        .iter()
        .map(|&source_vertex| source.vertices()[source_vertex as usize])
        .collect();
    let triangles = selected
        .iter()
        .map(|&source_triangle| {
            source.triangles()[source_triangle as usize].map(|source_vertex| remap[&source_vertex])
        })
        .collect();
    let copy_vertex_channel = |channel: &[[f32; 4]]| {
        vertex_sources
            .iter()
            .map(|&source_vertex| channel[source_vertex as usize])
            .collect::<Vec<_>>()
    };
    let source_attributes = source.attributes();
    let attributes = MeshAttributes {
        normals: source_attributes.normals.as_ref().map(|channel| {
            vertex_sources
                .iter()
                .map(|&source_vertex| channel[source_vertex as usize])
                .collect()
        }),
        tangents: source_attributes
            .tangents
            .as_ref()
            .map(|channel| copy_vertex_channel(channel)),
        tex_coords_0: source_attributes.tex_coords_0.as_ref().map(|channel| {
            vertex_sources
                .iter()
                .map(|&source_vertex| channel[source_vertex as usize])
                .collect()
        }),
        colors_0: source_attributes
            .colors_0
            .as_ref()
            .map(|channel| copy_vertex_channel(channel)),
    };
    let triangle_materials = source.triangle_materials().map(|materials| {
        selected
            .iter()
            .map(|&triangle| materials[triangle as usize])
            .collect()
    });
    MeshSubset {
        mesh: Mesh::new_with_attributes(vertices, triangles, attributes, triangle_materials)
            .unwrap(),
        maps: MeshReindexMaps {
            vertices: reference_element_map(source.vertex_count(), vertex_sources),
            triangles: reference_element_map(source.triangle_count(), selected.to_vec()),
        },
    }
}

fn straightforward_concatenate(mesh: &Mesh, transforms: &[Mat4]) -> MeshConcatenation {
    let vertex_count = mesh.vertex_count() * transforms.len();
    let triangle_count = mesh.triangle_count() * transforms.len();
    let mut vertices = Vec::with_capacity(vertex_count);
    let mut triangles = Vec::with_capacity(triangle_count);
    let mut normals = Vec::with_capacity(vertex_count);
    let mut tangents = Vec::with_capacity(vertex_count);
    let mut tex_coords_0 = Vec::with_capacity(vertex_count);
    let mut colors_0 = Vec::with_capacity(vertex_count);
    let mut materials = Vec::with_capacity(triangle_count);
    let mut vertex_offsets = Vec::with_capacity(transforms.len() + 1);
    let mut triangle_offsets = Vec::with_capacity(transforms.len() + 1);
    let mut output_vertex_sources = Vec::with_capacity(vertex_count);
    let mut output_triangle_sources = Vec::with_capacity(triangle_count);
    let attributes = mesh.attributes();

    for (input, &transform) in transforms.iter().enumerate() {
        vertex_offsets.push(vertices.len());
        triangle_offsets.push(triangles.len());
        let vertex_offset = vertices.len() as u32;
        for (source_vertex, &position) in mesh.vertices().iter().enumerate() {
            vertices.push(transform.transform_point3(Vec3::from(position)).to_array());
            normals.push(attributes.normals.as_ref().unwrap()[source_vertex]);
            tangents.push(attributes.tangents.as_ref().unwrap()[source_vertex]);
            tex_coords_0.push(attributes.tex_coords_0.as_ref().unwrap()[source_vertex]);
            colors_0.push(attributes.colors_0.as_ref().unwrap()[source_vertex]);
            output_vertex_sources.push(MeshElementSource {
                input: input as u32,
                element: source_vertex as u32,
            });
        }
        for (source_triangle, &triangle) in mesh.triangles().iter().enumerate() {
            triangles.push(triangle.map(|vertex| vertex + vertex_offset));
            materials.push(mesh.triangle_materials().unwrap()[source_triangle]);
            output_triangle_sources.push(MeshElementSource {
                input: input as u32,
                element: source_triangle as u32,
            });
        }
    }
    vertex_offsets.push(vertices.len());
    triangle_offsets.push(triangles.len());
    MeshConcatenation {
        mesh: Mesh::new_with_attributes(
            vertices,
            triangles,
            MeshAttributes {
                normals: Some(normals),
                tangents: Some(tangents),
                tex_coords_0: Some(tex_coords_0),
                colors_0: Some(colors_0),
            },
            Some(materials),
        )
        .unwrap(),
        maps: MeshConcatenationMaps {
            vertex_offsets,
            triangle_offsets,
            output_vertex_sources,
            output_triangle_sources,
        },
    }
}

struct MeshOpsPipeline {
    subset: MeshSubset,
    concatenation: MeshConcatenation,
}

fn public_mesh_ops_pipeline(
    source: &Mesh,
    selected: &[u32],
    transforms: &[Mat4],
) -> MeshOpsPipeline {
    let subset = extract_mesh_triangles(
        source,
        selected,
        MeshSubsetOptions {
            vertex_indexing: VertexIndexingPolicy::Compact,
            ..MeshSubsetOptions::default()
        },
    )
    .unwrap();
    let instances = transforms
        .iter()
        .map(|&transform| MeshInstance::with_transform(&subset.mesh, transform))
        .collect::<Vec<_>>();
    let concatenation =
        concatenate_mesh_instances(&instances, MeshConcatenationOptions::default()).unwrap();
    MeshOpsPipeline {
        subset,
        concatenation,
    }
}

fn straightforward_mesh_ops_pipeline(
    source: &Mesh,
    selected: &[u32],
    transforms: &[Mat4],
) -> MeshOpsPipeline {
    let subset = straightforward_compact_subset(source, selected);
    let concatenation = straightforward_concatenate(&subset.mesh, transforms);
    MeshOpsPipeline {
        subset,
        concatenation,
    }
}

fn assert_pipeline_equal(actual: &MeshOpsPipeline, expected: &MeshOpsPipeline) {
    assert_eq!(actual.subset.mesh, expected.subset.mesh);
    assert_eq!(actual.subset.maps.vertices, expected.subset.maps.vertices);
    assert_eq!(actual.subset.maps.triangles, expected.subset.maps.triangles);
    assert_eq!(actual.concatenation.mesh, expected.concatenation.mesh);
    assert_eq!(
        actual.concatenation.maps.vertex_offsets,
        expected.concatenation.maps.vertex_offsets
    );
    assert_eq!(
        actual.concatenation.maps.triangle_offsets,
        expected.concatenation.maps.triangle_offsets
    );
    assert_eq!(
        actual.concatenation.maps.output_vertex_sources,
        expected.concatenation.maps.output_vertex_sources
    );
    assert_eq!(
        actual.concatenation.maps.output_triangle_sources,
        expected.concatenation.maps.output_triangle_sources
    );
}

#[derive(Clone, Copy)]
struct MeshOpsTimingDistribution {
    one_shot_ms: f64,
    median_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    mad_ms: f64,
}

fn mesh_ops_timing_distribution(samples: &[u128]) -> MeshOpsTimingDistribution {
    assert_eq!(samples.len(), 11);
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let median = sorted[sorted.len() / 2];
    let mut deviations = sorted
        .iter()
        .map(|&sample| sample.abs_diff(median))
        .collect::<Vec<_>>();
    deviations.sort_unstable();
    let percentile = |percent: usize| {
        let rank = (sorted.len() * percent).div_ceil(100);
        sorted[rank.saturating_sub(1)]
    };
    let milliseconds = |nanoseconds: u128| nanoseconds as f64 / 1.0e6;
    MeshOpsTimingDistribution {
        one_shot_ms: milliseconds(samples[0]),
        median_ms: milliseconds(median),
        p95_ms: milliseconds(percentile(95)),
        p99_ms: milliseconds(percentile(99)),
        mad_ms: milliseconds(deviations[deviations.len() / 2]),
    }
}

#[test]
#[ignore = "manual subset/reindex/concatenate public path versus straightforward CPU distribution"]
fn subset_reindex_concatenate_vs_straightforward_cpu_distribution() {
    let source = benchmark_source();
    let mut selected = source
        .triangles()
        .iter()
        .enumerate()
        .filter_map(|(triangle, _)| (triangle % 3 == 0).then_some(triangle as u32))
        .collect::<Vec<_>>();
    selected.extend(
        (0..source.triangle_count())
            .step_by(997)
            .map(|id| id as u32),
    );
    let transforms = [
        Mat4::IDENTITY,
        Mat4::from_translation(Vec3::new(2.5, -0.25, 0.5)),
        Mat4::from_translation(Vec3::new(-1.75, 3.0, -0.75)),
        Mat4::from_translation(Vec3::new(0.125, -2.0, 4.0)),
    ];
    let mut optimized_times = Vec::with_capacity(11);
    let mut reference_times = Vec::with_capacity(11);

    for sample in 0..11 {
        let run_optimized = || {
            let started = Instant::now();
            let result = public_mesh_ops_pipeline(&source, &selected, &transforms);
            (started.elapsed(), black_box(result))
        };
        let run_reference = || {
            let started = Instant::now();
            let result = straightforward_mesh_ops_pipeline(&source, &selected, &transforms);
            (started.elapsed(), black_box(result))
        };
        let (optimized_time, optimized, reference_time, reference) = if sample % 2 == 0 {
            let (optimized_time, optimized) = run_optimized();
            let (reference_time, reference) = run_reference();
            (optimized_time, optimized, reference_time, reference)
        } else {
            let (reference_time, reference) = run_reference();
            let (optimized_time, optimized) = run_optimized();
            (optimized_time, optimized, reference_time, reference)
        };

        // Full geometry, attributes, materials, both bidirectional reindex
        // maps, instance offsets, and reverse element provenance must agree
        // before a timing ratio is emitted.
        assert_pipeline_equal(&optimized, &reference);
        optimized_times.push(optimized_time.as_nanos());
        reference_times.push(reference_time.as_nanos());
    }

    let optimized = mesh_ops_timing_distribution(&optimized_times);
    let reference = mesh_ops_timing_distribution(&reference_times);
    eprintln!(
        "subset/reindex/concatenate CPU A/B (11 samples): optimized one-shot={:.3}ms median={:.3}ms p95={:.3}ms p99={:.3}ms MAD={:.3}ms; straightforward one-shot={:.3}ms median={:.3}ms p95={:.3}ms p99={:.3}ms MAD={:.3}ms; median speedup={:.3}x",
        optimized.one_shot_ms,
        optimized.median_ms,
        optimized.p95_ms,
        optimized.p99_ms,
        optimized.mad_ms,
        reference.one_shot_ms,
        reference.median_ms,
        reference.p95_ms,
        reference.p99_ms,
        reference.mad_ms,
        reference.median_ms / optimized.median_ms,
    );
    assert!(optimized.median_ms < reference.median_ms);
}

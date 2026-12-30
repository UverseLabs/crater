#![cfg(feature = "gpu-core")]
use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_split::{GpuPlaneSplitOutput, GpuSplitError};
use crater::{
    Mesh, MeshAttributes, PlaneSplitOptions, SliceOptions, SlicePlane, SplitTriangleSource,
    primitives, split_mesh_by_plane,
};

#[test]
fn complete_resident_meshes_contours_and_fallbacks() {
    let device = match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => device,
        Err(GpuMeshAssetError::AdapterUnavailable) => return,
        Err(e) => panic!("{e}"),
    };
    let cube = primitives::cube(1.0).unwrap();
    let mut positions = cube.vertices().to_vec();
    let mut faces = cube.triangles().to_vec();
    let n = positions.len() as u32;
    positions.extend(cube.vertices().iter().map(|p| [p[0] + 3., p[1], p[2]]));
    faces.extend(cube.triangles().iter().map(|face| face.map(|v| v + n)));
    let mesh = Mesh::new(positions, faces).unwrap();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let mut prepared = device.prepare_split_meshes(&asset).unwrap();
    for (normal, offset) in [
        ([0., 0., 1.], 0.125),
        ([1., -0.075, 0.54], 0.06),
        ([0., 0., 1.], 4.),
    ] {
        let plane = SlicePlane::from_point_normal([0., 0., offset], normal).unwrap();
        let opts = PlaneSplitOptions {
            slice: SliceOptions {
                tolerance: -0.,
                ..Default::default()
            },
            ..Default::default()
        };
        let reference = split_mesh_by_plane(&mesh, plane, opts).unwrap();
        let GpuPlaneSplitOutput::Resident(mut g) =
            pollster::block_on(prepared.split_complete(&asset, plane, opts)).unwrap()
        else {
            panic!("expected resident output")
        };
        let contour = pollster::block_on(g.readback_contour()).unwrap().unwrap();
        assert_eq!(contour, reference.contour);
        assert_eq!(
            contour
                .points
                .iter()
                .map(|p| p.position.map(f64::to_bits))
                .collect::<Vec<_>>(),
            reference
                .contour
                .points
                .iter()
                .map(|p| p.position.map(f64::to_bits))
                .collect::<Vec<_>>()
        );
        let sides = pollster::block_on(g.readback()).unwrap().unwrap();
        for ((vertices, faces), side) in sides
            .into_iter()
            .zip([reference.negative, reference.positive])
        {
            let Some(mesh) = side.mesh else {
                assert!(vertices.is_empty() && faces.is_empty());
                continue;
            };
            assert_eq!(vertices.len(), mesh.vertex_count());
            assert_eq!(faces.len(), mesh.triangle_count());
            for (v, expected) in vertices.iter().zip(mesh.vertices()) {
                assert_eq!(
                    [v[0], v[1], v[2]].map(f32::to_bits),
                    expected.map(f32::to_bits)
                );
            }
            for ((f, index), source) in faces
                .iter()
                .zip(mesh.triangles())
                .zip(side.triangle_provenance)
            {
                assert_eq!(&f[..3], index);
                assert_eq!(source, SplitTriangleSource::Source { triangle: f[3] });
            }
        }
    }
    let z = mesh.vertices()[0][2] as f64;
    let plane = SlicePlane::from_point_normal([0., 0., z], [0., 0., 1.]).unwrap();
    let GpuPlaneSplitOutput::Host(host) =
        pollster::block_on(prepared.split_complete(&asset, plane, Default::default())).unwrap()
    else {
        panic!("coplanar cut must use the general splitter")
    };
    let cpu = split_mesh_by_plane(&mesh, plane, Default::default()).unwrap();
    assert_eq!(host.contour, cpu.contour);
    let attrs = MeshAttributes {
        colors_0: Some(vec![[1., 0., 0., 1.]; mesh.vertex_count()]),
        ..Default::default()
    };
    let colored = Mesh::new_with_attributes(
        mesh.vertices().to_vec(),
        mesh.triangles().to_vec(),
        attrs,
        Some(vec![3; mesh.triangle_count()]),
    )
    .unwrap();
    let colored_asset = device.prepare_mesh(&colored).unwrap();
    let mut colored_split = device.prepare_split_meshes(&colored_asset).unwrap();
    let plane = SlicePlane::from_point_normal([0., 0., 0.125], [0., 0., 1.]).unwrap();
    let opts = PlaneSplitOptions {
        cap: true,
        cap_material: Some(9),
        ..Default::default()
    };
    let reference = split_mesh_by_plane(&colored, plane, opts).unwrap();
    let GpuPlaneSplitOutput::Host(host) =
        pollster::block_on(colored_split.split_complete(&colored_asset, plane, opts)).unwrap()
    else {
        panic!("expected attributed fallback")
    };
    assert_eq!(host.negative.mesh, reference.negative.mesh);
    assert_eq!(host.positive.mesh, reference.positive.mesh);
    assert_eq!(
        host.negative.triangle_provenance,
        reference.negative.triangle_provenance
    );
    assert_eq!(
        host.positive.triangle_provenance,
        reference.positive.triangle_provenance
    );
    assert_eq!(host.capped, reference.capped);
    assert_eq!(host.contour, reference.contour);
    let bad = PlaneSplitOptions {
        slice: SliceOptions {
            tolerance: f64::NAN,
            ..Default::default()
        },
        ..Default::default()
    };
    let Err(GpuSplitError::Slice(gpu_error)) =
        pollster::block_on(colored_split.split_complete(&colored_asset, plane, bad))
    else {
        panic!("invalid tolerance")
    };
    assert_eq!(
        gpu_error.to_string(),
        split_mesh_by_plane(&colored, plane, bad)
            .unwrap_err()
            .to_string()
    );
}

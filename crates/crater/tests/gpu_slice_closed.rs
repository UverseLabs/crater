#![cfg(feature = "gpu-core")]

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_slice::GpuSliceError;
use crater::{
    SliceError, SliceOptions, SlicePlane, SlicePointSource, SliceSegmentKind, primitives,
    slice_plane,
};

#[test]
fn owned_closed_contour_matches_all_public_fields() {
    pollster::block_on(async {
        let device = match GpuMeshDevice::request().await {
            Ok(device) => device,
            Err(GpuMeshAssetError::AdapterUnavailable)
                if std::env::var_os("W13_SLICE_REQUIRE_GPU").is_none() =>
            {
                return;
            }
            Err(e) => panic!("GPU initialization failed: {e}"),
        };
        let mesh = primitives::deformed_sphere(1.0, 32, 16).unwrap();
        let plane = SlicePlane::from_point_normal([0.0, 0.0, 0.125], [0.0, 0.0, 1.0]).unwrap();
        let options = SliceOptions::default();
        let expected = slice_plane(&mesh, plane, options).unwrap();
        let asset = device.prepare_mesh(&mesh).unwrap();
        let mut slicer = device.prepare_plane_slicer(&asset).unwrap();
        let contour = slicer
            .try_slice_closed_resident(&asset, plane, options)
            .await
            .unwrap()
            .unwrap();

        let empty_plane = SlicePlane::from_point_normal([0.0, 0.0, 5.0], plane.normal()).unwrap();
        let empty = slicer
            .try_slice_closed_resident(&asset, empty_plane, options)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(empty.point_count(), 0);
        assert_eq!(empty.polyline_count(), 0);

        // Read the earlier contour after a different submission on the same slicer.
        let w = contour.read_words().await.unwrap();
        let n = expected.points.len();
        assert_eq!(n, expected.segments.len());
        assert_eq!(contour.point_count() as usize, n);
        assert_eq!(contour.polyline_count() as usize, expected.polylines.len());
        assert_eq!(
            &w[..8],
            &[
                0,
                n as u32,
                n as u32,
                contour.polyline_count(),
                expected.diagnostics.positive_triangles as u32,
                expected.diagnostics.negative_triangles as u32,
                0,
                0
            ]
        );
        assert_eq!(expected.diagnostics.crossing_triangles, n);
        assert_eq!(expected.diagnostics.coplanar_triangles, 0);
        assert_eq!(expected.diagnostics.tangent_triangles, 0);
        assert!(expected.coplanar_triangles.is_empty() && expected.on_contour_edges.is_empty());
        assert!(expected.junctions.is_empty() && expected.tangents.is_empty());
        for (i, p) in expected.points.iter().enumerate() {
            let record = &w[8 + 8 * i..8 + 8 * (i + 1)];
            for (k, v) in p.position.into_iter().enumerate() {
                assert_eq!(
                    v.to_bits(),
                    (u64::from(record[2 * k]) << 32) | u64::from(record[2 * k + 1])
                );
            }
            let SlicePointSource::Edge { vertices } = p.source else {
                panic!("expected edge crossing")
            };
            assert_eq!(&record[6..8], &vertices);
        }
        let seg = 8 + 8 * n;
        for (i, s) in expected.segments.iter().enumerate() {
            let record = &w[seg + 3 * i..seg + 3 * i + 3];
            assert_eq!(s.kind, SliceSegmentKind::Crossing);
            assert_eq!(s.points, record[..2]);
            assert_eq!(s.source_triangles, record[2..]);
        }
        let desc = seg + 3 * n;
        let pids = desc + 2 * n;
        let sids = pids + 2 * n;
        for (i, path) in expected.polylines.iter().enumerate() {
            let start = w[desc + 2 * i] as usize;
            let length = w[desc + 2 * i + 1] as usize;
            assert!(path.closed);
            assert_eq!(path.segments, w[sids + start..sids + start + length]);
            assert_eq!(path.points, w[pids + start + i..=pids + start + i + length]);
        }
        let invalid = SliceOptions {
            tolerance: -1.0,
            ..options
        };
        assert!(matches!(
            slicer
                .try_slice_closed_resident(&asset, plane, invalid)
                .await,
            Err(GpuSliceError::Slice(SliceError::InvalidTolerance))
        ));
        let sheet = primitives::sheet(2.0).unwrap();
        let flat_asset = device.prepare_mesh(&sheet).unwrap();
        assert!(matches!(
            slicer
                .try_slice_closed_resident(&flat_asset, plane, options)
                .await,
            Err(GpuSliceError::ForeignAsset)
        ));
        let mut flat = device.prepare_plane_slicer(&flat_asset).unwrap();
        let z0 = SlicePlane::from_point_normal([0.0; 3], plane.normal()).unwrap();
        assert!(
            flat.try_slice_closed_resident(&flat_asset, z0, options)
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(
            flat.slice_resident(&flat_asset, z0, options)
                .unwrap()
                .download()
                .await
                .unwrap(),
            slice_plane(&sheet, z0, options).unwrap()
        );
    });
}

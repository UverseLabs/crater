#![cfg(feature = "gpu-core")]

// Full CSR comparisons below exercise the combined staging download as well as
// repeated builds/uploads. Layout arithmetic and size-limit fallback selection
// are checked by source-local unit tests without allocating oversized buffers.

use crater::gpu_adjacency::{GpuAdjacencyError, GpuEdgeFaceCsr};
use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use std::collections::BTreeMap;

// Independent source oracle: no library adjacency, GPU output or repair.
fn expected(triangles: &[[u32; 3]]) -> GpuEdgeFaceCsr {
    let mut map = BTreeMap::<[u32; 2], Vec<u32>>::new();
    for (face, &[a, b, c]) in triangles.iter().enumerate() {
        for (a, b) in [(a, b), (b, c), (c, a)] {
            map.entry([a.min(b), a.max(b)])
                .or_default()
                .push(face as u32);
        }
    }
    let mut output = GpuEdgeFaceCsr {
        edges: Vec::new(),
        offsets: vec![0],
        face_ids: Vec::new(),
    };
    for (edge, faces) in map {
        output.edges.push(edge);
        output.face_ids.extend(faces);
        output.offsets.push(output.face_ids.len() as u64);
    }
    output
}

#[test]
fn exact_source_csr_and_resident_counts() {
    pollster::block_on(async {
        let device = match GpuMeshDevice::request().await {
            Ok(device) => device,
            Err(GpuMeshAssetError::AdapterUnavailable) => return,
            Err(error) => panic!("GPU request failed: {error}"),
        };
        let mut cases = vec![
            (0, vec![]),
            (17, vec![]),
            (1, vec![[0, 0, 0]]),
            (8, vec![[0, 1, 1], [1, 0, 1], [0, 1, 1], [3, 3, 4]]),
            (9, vec![[0, 1, 2], [1, 0, 3], [0, 1, 4], [0, 1, 5]]),
            (4, vec![[0, 1, 2], [0, 3, 1], [1, 3, 2], [0, 2, 3]]),
            // Full key width with sparse source IDs, without allocating vertices.
            (u32::MAX, vec![[u32::MAX - 1, 0, 2], [2, u32::MAX - 1, 0]]),
        ];
        // Crosses multiple scan hierarchy levels and partial workgroups.
        cases.push((6003, (2..6003).map(|i| [0, 1, i]).collect()));
        // 3F = 126/129 and 16383/16386 straddle block/hierarchy boundaries.
        // 3F = 4095/4098 also straddle the single-workgroup path's limit.
        for face_count in [42, 43, 1365, 1366, 5461, 5462] {
            cases.push((
                97,
                (0..face_count)
                    .map(|i| [i % 97, (i * 11) % 97, (i * 7) % 97])
                    .collect(),
            ));
        }
        let mut seed = 7u32;
        let soup = (0..513)
            .map(|_| {
                std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    seed % 31
                })
            })
            .collect();
        cases.push((40, soup));
        // 4096 and 4097 vertices: either side of the single-workgroup limit.
        for vertices in [4096u32, 4097] {
            let soup = (0..1000)
                .map(|_| {
                    std::array::from_fn(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        (seed >> 8) % vertices
                    })
                })
                .collect();
            cases.push((vertices, soup));
        }
        // Bucketed ordering: a three-level vertex scan, unreferenced vertices,
        // repeated and degenerate uses. The 6003-vertex fan above is skewed
        // enough to keep the radix path.
        let soup = (0..30_000)
            .map(|_| {
                std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 8) % 20_011
                })
            })
            .collect();
        cases.push((20_017, soup));
        for (vertices, triangles) in cases {
            let oracle = expected(&triangles);
            let mut prepared = device
                .prepare_adjacency(vertices, &triangles, oracle.edges.len() as u32)
                .await
                .unwrap();
            assert_eq!(prepared.vertex_count(), vertices);
            assert_eq!(prepared.face_count() as usize, triangles.len());
            let mut uploaded = prepared
                .upload_cpu_csr_resident(vertices, triangles.len() as u32, &oracle)
                .unwrap();
            assert!(uploaded.buffers().is_err());
            uploaded.wait_retain().await.unwrap();
            assert_eq!(
                uploaded.counts().unwrap(),
                (oracle.edges.len() as u32, triangles.len() as u32 * 3)
            );
            assert_eq!(uploaded.download().await.unwrap(), oracle);
            for _ in 0..3 {
                let mut resident = prepared.compute_resident().unwrap();
                assert!(resident.buffers().is_err());
                assert!(resident.counts().is_err());
                resident.wait_retain().await.unwrap();
                resident.wait_retain().await.unwrap();
                assert_eq!(
                    resident.counts().unwrap(),
                    (oracle.edges.len() as u32, triangles.len() as u32 * 3)
                );
                let (edges, offsets, faces) = resident.buffers().unwrap();
                assert!(edges.size() >= oracle.edges.len() as u64 * 8);
                assert!(offsets.size() >= (oracle.edges.len() as u64 + 1) * 8);
                assert!(faces.size() >= oracle.face_ids.len() as u64 * 4);
                assert_eq!(resident.download().await.unwrap(), oracle);
            }
            if !oracle.edges.is_empty() {
                let capacity = oracle.edges.len() as u32 - 1;
                let mut prepared = device
                    .prepare_adjacency(vertices, &triangles, capacity)
                    .await
                    .unwrap();
                assert!(
                    matches!(prepared.upload_cpu_csr_resident(vertices, triangles.len() as u32, &oracle),
                    Err(GpuAdjacencyError::OutputQuota { required, capacity: actual })
                    if required == oracle.edges.len() as u32 && actual == capacity)
                );
                for _ in 0..2 {
                    let mut resident = prepared.compute_resident().unwrap();
                    assert!(matches!(resident.wait_retain().await,
                        Err(GpuAdjacencyError::OutputQuota { required, capacity: actual })
                        if required == oracle.edges.len() as u32 && actual == capacity));
                    assert!(resident.buffers().is_err());
                    assert!(resident.download().await.is_err());
                }
            }
        }
        assert!(matches!(
            device.prepare_adjacency(2, &[[0, 1, 2]], 3).await,
            Err(GpuAdjacencyError::Gpu(
                GpuMeshAssetError::InvalidIndex { .. }
            ))
        ));
        assert!(matches!(
            device.prepare_adjacency(0, &[[0, 0, 0]], 1).await,
            Err(GpuAdjacencyError::Gpu(
                GpuMeshAssetError::InvalidIndex { .. }
            ))
        ));
        assert!(matches!(
            device.prepare_adjacency(0, &[], u32::MAX).await,
            Err(GpuAdjacencyError::Gpu(
                GpuMeshAssetError::DeviceLimit { .. }
            ))
        ));
    });
}

#[test]
fn cpu_transport_rejects_invalid_csr() {
    pollster::block_on(async {
        let device = match GpuMeshDevice::request().await {
            Ok(device) => device,
            Err(GpuMeshAssetError::AdapterUnavailable) => return,
            Err(error) => panic!("GPU request failed: {error}"),
        };
        let source = [[0, 1, 2], [0, 1, 3], [0, 1, 1]];
        let valid = expected(&source);
        let mut prepared = device
            .prepare_adjacency(5, &source, valid.edges.len() as u32)
            .await
            .unwrap();
        assert!(matches!(
            prepared.upload_cpu_csr_resident(4, 3, &valid),
            Err(GpuAdjacencyError::InvalidUpload(_))
        ));
        assert!(matches!(
            prepared.upload_cpu_csr_resident(5, 2, &valid),
            Err(GpuAdjacencyError::InvalidUpload(_))
        ));
        let mut invalid = Vec::new();
        let mut csr = valid.clone();
        csr.edges[0].swap(0, 1);
        invalid.push(csr);
        let mut csr = valid.clone();
        csr.edges[0] = [0, 5];
        invalid.push(csr);
        let mut csr = valid.clone();
        csr.edges.swap(0, 1);
        invalid.push(csr);
        let mut csr = valid.clone();
        csr.edges[1] = csr.edges[0];
        invalid.push(csr);
        let mut csr = valid.clone();
        csr.offsets.pop();
        invalid.push(csr);
        let mut csr = valid.clone();
        csr.offsets[0] = 1;
        invalid.push(csr);
        let mut csr = valid.clone();
        csr.offsets[1] = 0;
        invalid.push(csr);
        let mut csr = valid.clone();
        csr.offsets[1] = u64::MAX;
        invalid.push(csr);
        let mut csr = valid.clone();
        *csr.offsets.last_mut().unwrap() -= 1;
        invalid.push(csr);
        let mut csr = valid.clone();
        csr.face_ids.pop();
        invalid.push(csr);
        let mut csr = valid.clone();
        csr.face_ids[0] = 3;
        invalid.push(csr);
        let mut csr = valid.clone();
        csr.face_ids.swap(0, 1);
        invalid.push(csr);
        for csr in invalid {
            assert!(matches!(
                prepared.upload_cpu_csr_resident(5, 3, &csr),
                Err(GpuAdjacencyError::InvalidUpload(_))
            ));
        }
        // Caller arrays can be dropped immediately; duplicate face uses survive.
        let resident = {
            let owned = valid.clone();
            prepared.upload_cpu_csr_resident(5, 3, &owned).unwrap()
        };
        assert_eq!(resident.download().await.unwrap(), valid);
        // Transport does not alter the independent GPU computation path.
        assert_eq!(
            prepared
                .compute_resident()
                .unwrap()
                .download()
                .await
                .unwrap(),
            valid
        );
    });
}

#[test]
fn empty_combined_download_with_spare_output_capacity() {
    pollster::block_on(async {
        let device = match GpuMeshDevice::request().await {
            Ok(device) => device,
            Err(GpuMeshAssetError::AdapterUnavailable) => return,
            Err(error) => panic!("GPU request failed: {error}"),
        };
        let expected = expected(&[]);
        let mut prepared = device.prepare_adjacency(17, &[], 19).await.unwrap();
        for _ in 0..3 {
            // Only the terminal offset is copied: edge and face logical sizes
            // are zero even when their physical allocations have spare capacity.
            assert_eq!(
                prepared
                    .compute_resident()
                    .unwrap()
                    .download()
                    .await
                    .unwrap(),
                expected
            );
            assert_eq!(
                prepared
                    .upload_cpu_csr_resident(17, 0, &expected)
                    .unwrap()
                    .download()
                    .await
                    .unwrap(),
                expected
            );
        }
    });
}

#[test]
fn group_builds_match_singletons_with_one_submission() {
    use crater::gpu_adjacency::GpuPreparedAdjacency;
    pollster::block_on(async {
        let device = match GpuMeshDevice::request().await {
            Ok(device) => device,
            Err(GpuMeshAssetError::AdapterUnavailable) => return,
            Err(error) => panic!("GPU request failed: {error}"),
        };
        let mut seed = 11u32;
        let mut soup = |faces: usize, vertices: u32| -> Vec<[u32; 3]> {
            (0..faces)
                .map(|_| {
                    std::array::from_fn(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        (seed >> 8) % vertices
                    })
                })
                .collect()
        };
        // Bucketed, radix (skewed fan), empty and sparse-ID members together.
        let sources: Vec<(u32, Vec<[u32; 3]>)> = vec![
            (5000, soup(7000, 4999)),
            (6003, (2..6003).map(|i| [0, 1, i]).collect()),
            (17, vec![]),
            (u32::MAX, vec![[u32::MAX - 1, 0, 2], [2, u32::MAX - 1, 0]]),
            (40, soup(513, 31)),
        ];
        let oracles: Vec<_> = sources.iter().map(|(_, t)| expected(t)).collect();
        let mut prepared = Vec::new();
        for ((vertices, triangles), oracle) in sources.iter().zip(&oracles) {
            prepared.push(
                device
                    .prepare_adjacency(*vertices, triangles, oracle.edges.len() as u32 + 3)
                    .await
                    .unwrap(),
            );
        }
        for _ in 0..3 {
            let mut group =
                GpuPreparedAdjacency::compute_resident_group(prepared.iter_mut()).unwrap();
            assert_eq!(group.len(), sources.len());
            assert!(group.counts(0).is_err(), "counts before the fence");
            group.wait_retain().await.unwrap();
            group.wait_retain().await.unwrap();
            for (member, oracle) in oracles.iter().enumerate() {
                assert_eq!(
                    group.counts(member).unwrap(),
                    (oracle.edges.len() as u32, oracle.face_ids.len() as u32)
                );
                let (edges, offsets, faces) = group.buffers(member).unwrap();
                assert!(edges.size() >= oracle.edges.len() as u64 * 8);
                assert!(offsets.size() >= (oracle.edges.len() as u64 + 1) * 8);
                assert!(faces.size() >= oracle.face_ids.len() as u64 * 4);
            }
            assert!(matches!(
                group.counts(sources.len()),
                Err(GpuAdjacencyError::GroupMemberRange { .. })
            ));
            assert_eq!(group.download_all().await.unwrap(), oracles);
            // Singletons on the same prepared members still agree.
            for (batch, oracle) in prepared.iter_mut().zip(&oracles) {
                assert_eq!(
                    &batch.compute_resident().unwrap().download().await.unwrap(),
                    oracle
                );
            }
        }
        // One member over quota fails the group wait; the others stay readable.
        let (vertices, triangles) = &sources[0];
        let mut tight = [
            device
                .prepare_adjacency(*vertices, triangles, oracles[0].edges.len() as u32 - 1)
                .await
                .unwrap(),
            device
                .prepare_adjacency(40, &sources[4].1, oracles[4].edges.len() as u32)
                .await
                .unwrap(),
        ];
        let mut group = GpuPreparedAdjacency::compute_resident_group(tight.iter_mut()).unwrap();
        assert!(matches!(
            group.wait_retain().await,
            Err(GpuAdjacencyError::OutputQuota { .. })
        ));
        assert!(group.buffers(0).is_err());
        assert_eq!(
            group.counts(1).unwrap(),
            (
                oracles[4].edges.len() as u32,
                oracles[4].face_ids.len() as u32
            )
        );
        drop(group);
        assert!(matches!(
            GpuPreparedAdjacency::compute_resident_group(std::iter::empty()),
            Err(GpuAdjacencyError::EmptyGroup)
        ));
        let other = match GpuMeshDevice::request().await {
            Ok(other) => other,
            Err(error) => panic!("second GPU request failed: {error}"),
        };
        let mut foreign = other
            .prepare_adjacency(40, &sources[4].1, 1000)
            .await
            .unwrap();
        let mut members = vec![&mut tight[1], &mut foreign];
        assert!(matches!(
            GpuPreparedAdjacency::compute_resident_group(members.drain(..)),
            Err(GpuAdjacencyError::ForeignGroupMember { index: 1 })
        ));
    });
}

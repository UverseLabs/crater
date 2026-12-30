#![cfg(feature = "gpu-core")]

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_euclidean_neighborhood::{EuclideanNeighborIds, GpuEuclideanNeighborhoodError};
use crater::neighborhood::{NeighborhoodLimits, NeighborhoodOptions, VertexNeighborhoodIndex};
use crater::{Mesh, primitives};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

/// `mesh` far from the origin, with every vertex of the first 50 triangles
/// duplicated as an unreferenced vertex (exact duplicates).
fn shifted_with_duplicates(mesh: &Mesh) -> Mesh {
    let mut vertices: Vec<[f32; 3]> = mesh
        .vertices()
        .iter()
        .map(|&[x, y, z]| [x + 1000.0, y - 250.0, z * 3.0])
        .collect();
    let duplicates: Vec<[f32; 3]> = mesh.triangles()[..50]
        .iter()
        .flat_map(|t| t.map(|v| vertices[v as usize]))
        .collect();
    vertices.extend(duplicates);
    Mesh::new(vertices, mesh.triangles().to_vec()).unwrap()
}

/// `mesh` with its vertices in a fixed pseudo-random order, so neighbor
/// indices lie far from their center's (rows the GPU packs one per word).
fn shuffled(mesh: &Mesh) -> Mesh {
    let count = mesh.vertices().len();
    let mut order: Vec<u32> = (0..count as u32).collect();
    let mut state = 0x2545_f491_4f6c_dd1du64;
    for i in (1..count).rev() {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        order.swap(i, (state >> 33) as usize % (i + 1));
    }
    let mut position = vec![0u32; count];
    for (new, &old) in order.iter().enumerate() {
        position[old as usize] = new as u32;
    }
    let vertices = order
        .iter()
        .map(|&old| mesh.vertices()[old as usize])
        .collect();
    let triangles = mesh
        .triangles()
        .iter()
        .map(|t| t.map(|v| position[v as usize]))
        .collect();
    Mesh::new(vertices, triangles).unwrap()
}

/// Rows packed one entry per word (indices more than 32767 apart) and rows
/// longer than the GPU sort capacity give the CPU's rows.
#[test]
fn euclidean_neighbor_ids_far_and_long_rows_match_cpu() {
    let Some(device) = device() else { return };
    let mesh = shuffled(&primitives::deformed_sphere(1.0, 256, 160).unwrap());
    assert!(mesh.vertices().len() > 40_000);
    let limits = NeighborhoodLimits::default();
    let index = VertexNeighborhoodIndex::new(&mesh, limits).unwrap();
    let mut gpu = index.prepare_gpu_euclidean(&device).unwrap();
    for radius in [0.0, 0.02, 0.1] {
        for include_center in [false, true] {
            let options = NeighborhoodOptions { include_center };
            let cpu = index
                .all_euclidean_neighborhoods(radius, options, limits)
                .unwrap();
            let ids = pollster::block_on(
                index.all_euclidean_neighbor_ids_gpu(&mut gpu, radius, options, limits),
            )
            .unwrap();
            assert_eq!(ids.packed_offsets(), cpu.packed_offsets(), "{radius}");
            assert_eq!(
                ids.packed_neighbor_vertices(),
                cpu.packed_neighbor_vertices(),
                "{radius} {include_center}"
            );
            if radius == 0.1 {
                let longest = cpu.packed_offsets().windows(2).map(|w| w[1] - w[0]).max();
                assert!(longest.unwrap() > 256, "{longest:?}");
                let full = pollster::block_on(
                    index.all_euclidean_neighborhoods_gpu(&mut gpu, radius, options, limits),
                )
                .unwrap();
                assert_eq!(full, cpu, "{radius} {include_center}");
            }
        }
    }
}

/// `all_euclidean_neighbor_ids_gpu_into` reusing one output across radii
/// whose results grow and shrink (stale entries of a longer earlier result
/// must not survive) gives the CPU's rows; the largest radius has rows of
/// both long-row classes (257..=2048 and over 2048 entries).
#[test]
fn euclidean_neighbor_ids_into_reused_output_matches_cpu() {
    let Some(device) = device() else { return };
    let mesh = primitives::deformed_sphere(1.0, 256, 160).unwrap();
    let limits = NeighborhoodLimits::default();
    let index = VertexNeighborhoodIndex::new(&mesh, limits).unwrap();
    let mut gpu = index.prepare_gpu_euclidean(&device).unwrap();
    let mut output = EuclideanNeighborIds::default();
    for (step, radius) in [0.1, 0.02, 0.3, 0.0, 0.05, 0.3, 0.1].into_iter().enumerate() {
        let options = NeighborhoodOptions {
            include_center: step % 2 == 1,
        };
        let cpu = index
            .all_euclidean_neighborhoods(radius, options, limits)
            .unwrap();
        pollster::block_on(index.all_euclidean_neighbor_ids_gpu_into(
            &mut gpu,
            radius,
            options,
            limits,
            &mut output,
        ))
        .unwrap();
        assert_eq!(output.radius_bits, radius.to_bits());
        assert_eq!(output.packed_offsets(), cpu.packed_offsets(), "{step} {radius}");
        assert_eq!(
            output.packed_neighbor_vertices(),
            cpu.packed_neighbor_vertices(),
            "{step} {radius}"
        );
        if radius == 0.3 {
            let lengths: Vec<usize> = cpu.packed_offsets().windows(2).map(|w| w[1] - w[0]).collect();
            assert!(lengths.iter().any(|&l| l > 2048), "{:?}", lengths.iter().max());
            assert!(lengths.iter().any(|&l| l > 256 && l <= 2048));
        }
    }
    // An error leaves the output empty; the next call fills it again.
    let tight = NeighborhoodLimits {
        max_output_entries: 10,
        ..limits
    };
    let options = NeighborhoodOptions::default();
    assert!(
        pollster::block_on(index.all_euclidean_neighbor_ids_gpu_into(
            &mut gpu,
            0.1,
            options,
            tight,
            &mut output,
        ))
        .is_err()
    );
    assert_eq!(output.packed_neighbor_vertices().len(), 0);
    let cpu = index.all_euclidean_neighborhoods(0.05, options, limits).unwrap();
    pollster::block_on(index.all_euclidean_neighbor_ids_gpu_into(
        &mut gpu,
        0.05,
        options,
        limits,
        &mut output,
    ))
    .unwrap();
    assert_eq!(output.packed_offsets(), cpu.packed_offsets());
    assert_eq!(output.packed_neighbor_vertices(), cpu.packed_neighbor_vertices());
}

#[test]
fn euclidean_neighborhoods_match_cpu() {
    let Some(device) = device() else { return };
    let sphere = primitives::deformed_sphere(1.0, 96, 64).unwrap();
    let meshes = [
        ("sphere", sphere.clone()),
        ("shifted", shifted_with_duplicates(&sphere)),
        ("small", primitives::deformed_sphere(1.0, 8, 4).unwrap()),
    ];
    let limits = NeighborhoodLimits::default();
    for (name, mesh) in &meshes {
        let index = VertexNeighborhoodIndex::new(mesh, limits).unwrap();
        let mut gpu = index.prepare_gpu_euclidean(&device).unwrap();
        let scale = if *name == "shifted" { 3.0 } else { 1.0 };
        for radius in [0.0, 0.01, 0.05, 0.2].map(|r| r * scale) {
            for include_center in [false, true] {
                let options = NeighborhoodOptions { include_center };
                let cpu = index
                    .all_euclidean_neighborhoods(radius, options, limits)
                    .unwrap();
                let result = pollster::block_on(
                    index.all_euclidean_neighborhoods_gpu(&mut gpu, radius, options, limits),
                )
                .unwrap();
                assert_eq!(
                    result, cpu,
                    "{name} radius {radius} center {include_center}"
                );
                let ids = pollster::block_on(
                    index.all_euclidean_neighbor_ids_gpu(&mut gpu, radius, options, limits),
                )
                .unwrap();
                assert_eq!(ids.vertex_count(), cpu.vertex_count());
                assert_eq!(
                    ids.packed_offsets(),
                    cpu.packed_offsets(),
                    "{name} {radius}"
                );
                assert_eq!(
                    ids.packed_neighbor_vertices(),
                    cpu.packed_neighbor_vertices(),
                    "{name} {radius}"
                );
            }
        }
    }
}

#[test]
fn euclidean_neighborhood_errors_match_cpu() {
    let Some(device) = device() else { return };
    let mesh = primitives::deformed_sphere(1.0, 96, 64).unwrap();
    let limits = NeighborhoodLimits::default();
    let index = VertexNeighborhoodIndex::new(&mesh, limits).unwrap();
    let mut gpu = index.prepare_gpu_euclidean(&device).unwrap();
    let options = NeighborhoodOptions::default();
    let tight = NeighborhoodLimits {
        max_output_entries: 1000,
        ..limits
    };
    let cpu = index
        .all_euclidean_neighborhoods(0.3, options, tight)
        .unwrap_err();
    match pollster::block_on(index.all_euclidean_neighborhoods_gpu(&mut gpu, 0.3, options, tight)) {
        Err(GpuEuclideanNeighborhoodError::Neighborhood(error)) => assert_eq!(error, cpu),
        other => panic!("unexpected {other:?}"),
    }
    match pollster::block_on(index.all_euclidean_neighbor_ids_gpu(&mut gpu, 0.3, options, tight)) {
        Err(GpuEuclideanNeighborhoodError::Neighborhood(error)) => assert_eq!(error, cpu),
        other => panic!("unexpected {other:?}"),
    }
    for radius in [f64::NAN, -1.0, f64::INFINITY] {
        let cpu = index
            .all_euclidean_neighborhoods(radius, options, limits)
            .unwrap_err();
        match pollster::block_on(
            index.all_euclidean_neighborhoods_gpu(&mut gpu, radius, options, limits),
        ) {
            Err(GpuEuclideanNeighborhoodError::Neighborhood(error)) => assert_eq!(error, cpu),
            other => panic!("unexpected {other:?}"),
        }
    }
}

/// Rows left resident and then downloaded equal the host-emitted rows (and
/// the CPU's), also below the CPU-scan vertex count, for far rows and rows
/// longer than the GPU sort capacity; limit errors match the CPU.
#[test]
fn resident_euclidean_neighbor_ids_download_matches() {
    let Some(device) = device() else { return };
    let sphere = primitives::deformed_sphere(1.0, 96, 64).unwrap();
    let meshes = [
        ("sphere", sphere.clone()),
        ("small", primitives::deformed_sphere(1.0, 8, 4).unwrap()),
        ("shuffled", shuffled(&primitives::deformed_sphere(1.0, 256, 160).unwrap())),
    ];
    let limits = NeighborhoodLimits::default();
    for (name, mesh) in &meshes {
        let index = VertexNeighborhoodIndex::new(mesh, limits).unwrap();
        let mut gpu = index.prepare_gpu_euclidean(&device).unwrap();
        for radius in [0.0, 0.02, 0.1] {
            for include_center in [false, true] {
                let options = NeighborhoodOptions { include_center };
                let cpu = index
                    .all_euclidean_neighborhoods(radius, options, limits)
                    .unwrap();
                let resident = pollster::block_on(
                    index.all_euclidean_neighbor_ids_gpu_resident(&mut gpu, radius, options, limits),
                )
                .unwrap();
                assert_eq!(resident.entry_count(), cpu.entry_count(), "{name} {radius}");
                assert_eq!(resident.buffers().is_some(), cpu.entry_count() > 0);
                let ids = pollster::block_on(resident.download()).unwrap();
                assert_eq!(ids.packed_offsets(), cpu.packed_offsets(), "{name} {radius}");
                assert_eq!(
                    ids.packed_neighbor_vertices(),
                    cpu.packed_neighbor_vertices(),
                    "{name} {radius} {include_center}"
                );
                let host = pollster::block_on(
                    index.all_euclidean_neighbor_ids_gpu(&mut gpu, radius, options, limits),
                )
                .unwrap();
                assert_eq!(host, ids, "{name} {radius} {include_center}");
            }
        }
    }
    let index = VertexNeighborhoodIndex::new(&sphere, limits).unwrap();
    let mut gpu = index.prepare_gpu_euclidean(&device).unwrap();
    let options = NeighborhoodOptions::default();
    let tight = NeighborhoodLimits {
        max_output_entries: 1000,
        ..limits
    };
    let cpu = index
        .all_euclidean_neighborhoods(0.3, options, tight)
        .unwrap_err();
    match pollster::block_on(
        index.all_euclidean_neighbor_ids_gpu_resident(&mut gpu, 0.3, options, tight),
    ) {
        Err(GpuEuclideanNeighborhoodError::Neighborhood(error)) => assert_eq!(error, cpu),
        Err(other) => panic!("unexpected {other:?}"),
        Ok(_) => panic!("limit error expected"),
    }
}

/// Thousands of pairs within f32 error of the radius (a lattice whose x
/// spacing is the radius, rounded to f32): more than the uncertain pairs
/// copied back with the counts on the first call, fewer on the next (the
/// piece adapts), and again more after a call without any; the f64 rule
/// keeps some and rejects others. Every call gives the CPU's rows.
#[test]
fn euclidean_neighbor_ids_many_boundary_pairs_match_cpu() {
    let Some(device) = device() else { return };
    let mut vertices = Vec::new();
    for i in 0..16 {
        for j in 0..16 {
            for k in 0..17 {
                vertices.push([i as f32 * 0.1 + 0.7, j as f32 * 0.5, k as f32 * 0.5 - 3.0]);
            }
        }
    }
    let mesh = Mesh::new(vertices, vec![[0, 1, 17]]).unwrap();
    let limits = NeighborhoodLimits::default();
    let index = VertexNeighborhoodIndex::new(&mesh, limits).unwrap();
    let mut gpu = index.prepare_gpu_euclidean(&device).unwrap();
    for (step, radius) in [0.1, 0.1, 0.0, 0.1, 0.3, 0.1].into_iter().enumerate() {
        for include_center in [false, true] {
            let options = NeighborhoodOptions { include_center };
            let cpu = index
                .all_euclidean_neighborhoods(radius, options, limits)
                .unwrap();
            let ids = pollster::block_on(
                index.all_euclidean_neighbor_ids_gpu(&mut gpu, radius, options, limits),
            )
            .unwrap();
            assert_eq!(ids.packed_offsets(), cpu.packed_offsets(), "{step} {radius}");
            assert_eq!(
                ids.packed_neighbor_vertices(),
                cpu.packed_neighbor_vertices(),
                "{step} {radius} {include_center}"
            );
            let resident = pollster::block_on(
                index.all_euclidean_neighbor_ids_gpu_resident(&mut gpu, radius, options, limits),
            )
            .unwrap();
            let resident = pollster::block_on(resident.download()).unwrap();
            assert_eq!(resident, ids, "{step} {radius} {include_center}");
        }
    }
}

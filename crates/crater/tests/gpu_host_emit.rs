#![cfg(feature = "gpu-core")]
//! `GpuHostEmitter` (explicit GPU->CPU emit, single and pipelined frames)
//! returns exactly the resident outputs' `download`, including frames whose
//! variable-length output exceeds the count hint (follow-up copy when no
//! later frame is in flight, recompute when one is).
//!
//! These tests exercise the GPU frames (packed and wide encodings, hint
//! overflow, groups), so adjacency and components sources turn the host route
//! off (`set_host_emit_route(false)`); `gpu_host_emit_route.rs` checks that
//! the host route equals these frames.

use crater::gpu_adjacency::GpuPreparedAdjacency;
use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_components::GpuPreparedComponents;
use crater::gpu_creases::GpuPreparedCreases;
use crater::gpu_host_emit::GpuHostEmitter;
use crater::neighborhood::{NeighborhoodLimits, VertexNeighborhoodIndex};
use crater::{
    ComponentConnectivity, GpuNeighborhoodOptions, GpuPreparedVertexNeighborhoods, Mesh,
    MeshAdjacency, primitives,
};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

/// Two shells of different sizes, so members differ.
fn meshes() -> Vec<Mesh> {
    vec![
        primitives::deformed_sphere(1.0, 48, 24).unwrap(),
        primitives::deformed_sphere(1.0, 96, 64).unwrap(),
    ]
}

#[test]
fn emitted_components_match_download() {
    let Some(device) = device() else { return };
    let meshes = meshes();
    let assets: Vec<_> = meshes.iter().map(|m| device.prepare_mesh(m).unwrap()).collect();
    for connectivity in [ComponentConnectivity::Edge, ComponentConnectivity::Vertex] {
        let mut prepared: Vec<_> = assets
            .iter()
            .map(|asset| {
                let mut prepared = device.prepare_components(asset, connectivity).unwrap();
                prepared.set_host_emit_route(false);
                prepared
            })
            .collect();
        let expected: Vec<_> = prepared
            .iter_mut()
            .map(|p| pollster::block_on(p.analyze_resident().unwrap().download()).unwrap())
            .collect();
        let mut emitter = GpuHostEmitter::<GpuPreparedComponents>::new();
        let single = pollster::block_on(emitter.emit(&mut prepared[0], ())).unwrap();
        assert_eq!(single, expected[0]);
        for _ in 0..3 {
            emitter.submit_group(prepared.iter_mut(), ()).unwrap();
        }
        assert_eq!(emitter.in_flight(), 3);
        for _ in 0..3 {
            let frame = pollster::block_on(emitter.receive_group(prepared.iter_mut())).unwrap();
            assert_eq!(frame, expected);
        }
        assert!(pollster::block_on(emitter.receive(&mut prepared[0])).is_err());
    }
}

/// `count` disjoint triangles: `count` components.
fn separate_triangles(count: u32) -> Mesh {
    let mut vertices = Vec::with_capacity(count as usize * 3);
    let mut triangles = Vec::with_capacity(count as usize);
    for i in 0..count {
        let x = i as f32 * 2.0;
        vertices.extend([[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0]]);
        triangles.push([i * 3, i * 3 + 1, i * 3 + 2]);
    }
    Mesh::new(vertices, triangles).unwrap()
}

/// Labels are emitted as u8, u16 or u32 by the count hint: counts above
/// 256 and 65536 overflow the first hint and widen the labels, and the
/// wide (unpacked) emit matches too.
#[test]
fn emitted_component_label_widths_match_download() {
    let Some(device) = device() else { return };
    for count in [200, 300, 70_000] {
        let asset = device.prepare_mesh(&separate_triangles(count)).unwrap();
        let mut prepared = device
            .prepare_components(&asset, ComponentConnectivity::Edge)
            .unwrap();
        prepared.set_host_emit_route(false);
        let expected = pollster::block_on(prepared.analyze_resident().unwrap().download()).unwrap();
        assert_eq!(expected.component_sizes.len(), count as usize);
        let mut emitter = GpuHostEmitter::<GpuPreparedComponents>::new();
        for _ in 0..2 {
            assert_eq!(pollster::block_on(emitter.emit(&mut prepared, ())).unwrap(), expected);
        }
        let mut pipelined = GpuHostEmitter::<GpuPreparedComponents>::new();
        for _ in 0..3 {
            pipelined.submit(&mut prepared, ()).unwrap();
        }
        for _ in 0..3 {
            assert_eq!(pollster::block_on(pipelined.receive(&mut prepared)).unwrap(), expected);
        }
        prepared.set_emit_packed(false);
        assert_eq!(pollster::block_on(emitter.emit(&mut prepared, ())).unwrap(), expected);
    }
}

#[test]
fn emitted_creases_match_download_across_hint_overflow() {
    let Some(device) = device() else { return };
    // A fine sphere at a small angle has more creases than the first hint.
    let mesh = primitives::deformed_sphere(1.0, 192, 128).unwrap();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let mut prepared = device.prepare_creases(&asset).unwrap();
    let download = |prepared: &mut GpuPreparedCreases, angle: f64| {
        pollster::block_on(prepared.extract_resident(angle).unwrap().download()).unwrap()
    };
    let (low, high) = (0.5f64.to_radians(), 20f64.to_radians());
    let many = download(&mut prepared, low);
    let few = download(&mut prepared, high);
    assert!(many.len() > 4096 && few.len() < many.len(), "{} {}", many.len(), few.len());

    // Overflow of the first hint with no later frame: follow-up copy.
    let mut emitter = GpuHostEmitter::<GpuPreparedCreases>::new();
    assert_eq!(pollster::block_on(emitter.emit(&mut prepared, low)).unwrap(), many);
    // The hint shrinks to the few creases of the high angle.
    assert_eq!(pollster::block_on(emitter.emit(&mut prepared, high)).unwrap(), few);
    // Frame 0 overflows while frames 1 and 2 are in flight (recomputed from
    // its own angle); frame 2 overflows as the newest frame (follow-up copy).
    for angle in [low, high, low] {
        emitter.submit(&mut prepared, angle).unwrap();
    }
    for angle in [low, high, low] {
        let edges = pollster::block_on(emitter.receive(&mut prepared)).unwrap();
        assert_eq!(edges, if angle == low { many.clone() } else { few.clone() });
    }
    assert!(pollster::block_on(emitter.emit(&mut prepared, 4.0)).is_err());
    assert_eq!(emitter.in_flight(), 0);
}

#[test]
fn emitted_adjacency_matches_cpu_csr() {
    let Some(device) = device() else { return };
    for mesh in meshes() {
        let native = MeshAdjacency::build(&mesh).unwrap();
        let mut prepared = pollster::block_on(device.prepare_adjacency(
            mesh.vertex_count() as u32,
            mesh.triangles(),
            native.edge_count() as u32,
        ))
        .unwrap();
        prepared.set_host_emit_route(false);
        let expected = pollster::block_on(prepared.compute_resident().unwrap().download()).unwrap();
        assert_eq!(expected.edges, native.edges());
        let mut emitter = GpuHostEmitter::<GpuPreparedAdjacency>::new();
        for _ in 0..2 {
            emitter.submit(&mut prepared, ()).unwrap();
        }
        for _ in 0..2 {
            assert_eq!(pollster::block_on(emitter.receive(&mut prepared)).unwrap(), expected);
        }
        assert_eq!(pollster::block_on(emitter.emit(&mut prepared, ())).unwrap(), expected);
        // The packed encoding moves fewer bytes than the wide one.
        let packed_bytes = emitter.readback_bytes();
        prepared.set_emit_packed(false);
        let mut wide = GpuHostEmitter::<GpuPreparedAdjacency>::new();
        for _ in 0..3 {
            assert_eq!(pollster::block_on(wide.emit(&mut prepared, ())).unwrap(), expected);
        }
        assert!(packed_bytes < wide.readback_bytes() * 3 / 4);
        prepared.set_emit_packed(true);
        assert_eq!(pollster::block_on(emitter.emit(&mut prepared, ())).unwrap(), expected);
    }
}

/// Vertex deltas beyond u16 flag the packed frame; it is emitted wide, by a
/// follow-up copy alone and by a recompute when later frames are in flight.
#[test]
fn emitted_adjacency_falls_back_to_wide_layout() {
    let Some(device) = device() else { return };
    let far = 70_000u32;
    let triangles = [[0, 1, far], [1, 0, far + 1], [2, 3, 4], [3, 2, 5]];
    let mut prepared =
        pollster::block_on(device.prepare_adjacency(far + 2, &triangles, 12)).unwrap();
    prepared.set_host_emit_route(false);
    let expected = pollster::block_on(prepared.compute_resident().unwrap().download()).unwrap();
    assert_eq!(expected.face_ids.len(), 12);
    let mut emitter = GpuHostEmitter::<GpuPreparedAdjacency>::new();
    assert_eq!(pollster::block_on(emitter.emit(&mut prepared, ())).unwrap(), expected);
    let mut fresh = GpuHostEmitter::<GpuPreparedAdjacency>::new();
    for _ in 0..3 {
        fresh.submit(&mut prepared, ()).unwrap();
    }
    for _ in 0..3 {
        assert_eq!(pollster::block_on(fresh.receive(&mut prepared)).unwrap(), expected);
    }
}

#[test]
fn emitted_neighborhoods_match_download() {
    let Some(device) = device() else { return };
    let meshes = meshes();
    let indices: Vec<_> = meshes
        .iter()
        .map(|mesh| VertexNeighborhoodIndex::new(mesh, NeighborhoodLimits::default()).unwrap())
        .collect();
    let mut prepared: Vec<_> = indices
        .iter()
        .map(|index| {
            pollster::block_on(device.prepare_vertex_neighborhoods(
                index,
                GpuNeighborhoodOptions {
                    local_heap: false,
                    output_capacity: index.vertex_count() as u32 * 32,
                    max_merge_steps: 262_144,
                    // Eight storage bindings at WebGPU defaults.
                    merge_scratch: false,
                },
            ))
            .unwrap()
        })
        .collect();
    let expected = pollster::block_on(
        GpuPreparedVertexNeighborhoods::compute_resident_group(prepared.iter_mut())
            .unwrap()
            .download_all(),
    )
    .unwrap();
    let mut emitter = GpuHostEmitter::<GpuPreparedVertexNeighborhoods>::new();
    for _ in 0..2 {
        emitter.submit_group(prepared.iter_mut(), ()).unwrap();
    }
    for _ in 0..2 {
        let frame = pollster::block_on(emitter.receive_group(prepared.iter_mut())).unwrap();
        assert_eq!(frame, expected);
    }
    // Members received in another order are refused and stay in flight.
    emitter.submit_group(prepared.iter_mut(), ()).unwrap();
    let (a, b) = prepared.split_at_mut(1);
    assert!(pollster::block_on(emitter.receive_group([&mut b[0], &mut a[0]])).is_err());
    assert_eq!(emitter.in_flight(), 1);
    pollster::block_on(emitter.discard_all()).unwrap();
    // Single-member emit equals the single download.
    let single = pollster::block_on(prepared[1].compute_resident().unwrap().download()).unwrap();
    assert_eq!(pollster::block_on(emitter.emit(&mut prepared[1], ())).unwrap(), single);
    // The packed encoding moves fewer bytes than the wide one.
    let mut packed = GpuHostEmitter::<GpuPreparedVertexNeighborhoods>::new();
    for _ in 0..3 {
        assert_eq!(pollster::block_on(packed.emit(&mut prepared[1], ())).unwrap(), single);
    }
    prepared[1].set_emit_packed(false);
    let mut wide = GpuHostEmitter::<GpuPreparedVertexNeighborhoods>::new();
    for _ in 0..3 {
        assert_eq!(pollster::block_on(wide.emit(&mut prepared[1], ())).unwrap(), single);
    }
    assert!(packed.readback_bytes() < wide.readback_bytes() * 3 / 4);
}

/// IDs farther than i16 from their center flag the packed frame; it is
/// emitted wide, by a follow-up copy and by a recompute.
#[test]
fn emitted_neighborhoods_fall_back_to_wide_layout() {
    let Some(device) = device() else { return };
    let far = 40_000u32;
    let mut vertices = vec![[0.0f32; 3]; far as usize + 2];
    vertices[1] = [1.0, 0.0, 0.0];
    vertices[far as usize] = [0.0, 1.0, 0.0];
    vertices[far as usize + 1] = [1.0, 1.0, 0.0];
    let mesh = Mesh::new(vertices, vec![[0, 1, far], [1, far + 1, far]]).unwrap();
    let index = VertexNeighborhoodIndex::new(&mesh, NeighborhoodLimits::default()).unwrap();
    let mut prepared = pollster::block_on(device.prepare_vertex_neighborhoods(
        &index,
        GpuNeighborhoodOptions {
            local_heap: false,
            output_capacity: 64,
            max_merge_steps: 262_144,
            merge_scratch: false,
        },
    ))
    .unwrap();
    let expected = pollster::block_on(prepared.compute_resident().unwrap().download()).unwrap();
    assert_eq!(expected.vertices.len(), 12);
    let mut emitter = GpuHostEmitter::<GpuPreparedVertexNeighborhoods>::new();
    assert_eq!(pollster::block_on(emitter.emit(&mut prepared, ())).unwrap(), expected);
    let mut pipelined = GpuHostEmitter::<GpuPreparedVertexNeighborhoods>::new();
    for _ in 0..3 {
        pipelined.submit(&mut prepared, ()).unwrap();
    }
    for _ in 0..3 {
        assert_eq!(pollster::block_on(pipelined.receive(&mut prepared)).unwrap(), expected);
    }
}

/// `receive_into` / `receive_group_into` / `emit_into` decode into reused
/// outputs: identical to `download`, whatever the outputs held before
/// (another member's larger or smaller CSR), and with the allocation kept
/// once the size is stable. The 256x256 sphere takes the parallel decode.
#[test]
fn emitted_adjacency_into_reused_outputs_matches_download() {
    let Some(device) = device() else { return };
    let mut meshes = meshes();
    meshes.push(primitives::deformed_sphere(1.0, 256, 256).unwrap());
    let mut prepared: Vec<_> = meshes
        .iter()
        .map(|mesh| {
            let edges = MeshAdjacency::build(mesh).unwrap().edge_count() as u32;
            let mut prepared = pollster::block_on(device.prepare_adjacency(
                mesh.vertex_count() as u32,
                mesh.triangles(),
                edges,
            ))
            .unwrap();
            prepared.set_host_emit_route(false);
            prepared
        })
        .collect();
    let expected: Vec<_> = prepared
        .iter_mut()
        .map(|p| pollster::block_on(p.compute_resident().unwrap().download()).unwrap())
        .collect();
    // Start from stale outputs of other members (sizes differ both ways).
    let mut outputs: Vec<_> = expected.iter().rev().cloned().collect();
    let mut emitter = GpuHostEmitter::<GpuPreparedAdjacency>::new();
    for _ in 0..2 {
        emitter.submit_group(prepared.iter_mut(), ()).unwrap();
    }
    for _ in 0..2 {
        pollster::block_on(emitter.receive_group_into(prepared.iter_mut(), &mut outputs)).unwrap();
        assert_eq!(outputs, expected);
    }
    let kept = outputs[2].face_ids.as_ptr();
    pollster::block_on(emitter.emit_into(&mut prepared[2], (), &mut outputs[2])).unwrap();
    assert_eq!(outputs[2], expected[2]);
    assert_eq!(outputs[2].face_ids.as_ptr(), kept);
    // Wide layout into reused outputs.
    prepared[2].set_emit_packed(false);
    let mut wide = GpuHostEmitter::<GpuPreparedAdjacency>::new();
    let mut output = expected[0].clone();
    for _ in 0..2 {
        pollster::block_on(wide.emit_into(&mut prepared[2], (), &mut output)).unwrap();
        assert_eq!(output, expected[2]);
    }
    // Mismatched output count is refused.
    emitter.submit_group(prepared.iter_mut(), ()).unwrap();
    assert!(
        pollster::block_on(emitter.receive_group_into(prepared.iter_mut(), &mut outputs[..2]))
            .is_err()
    );
}

/// Packed-overflow frames (wide fallback by follow-up copy and by
/// recompute) decode into reused outputs exactly.
#[test]
fn emitted_into_wide_fallback_matches_download() {
    let Some(device) = device() else { return };
    let far = 70_000u32;
    let triangles = [[0, 1, far], [1, 0, far + 1], [2, 3, 4], [3, 2, 5]];
    let mut prepared =
        pollster::block_on(device.prepare_adjacency(far + 2, &triangles, 12)).unwrap();
    prepared.set_host_emit_route(false);
    let expected = pollster::block_on(prepared.compute_resident().unwrap().download()).unwrap();
    let mut emitter = GpuHostEmitter::<GpuPreparedAdjacency>::new();
    let mut output = Default::default();
    for _ in 0..3 {
        emitter.submit(&mut prepared, ()).unwrap();
    }
    for _ in 0..3 {
        pollster::block_on(emitter.receive_into(&mut prepared, &mut output)).unwrap();
        assert_eq!(output, expected);
    }

    let far = 40_000u32;
    let mut vertices = vec![[0.0f32; 3]; far as usize + 2];
    vertices[1] = [1.0, 0.0, 0.0];
    vertices[far as usize] = [0.0, 1.0, 0.0];
    vertices[far as usize + 1] = [1.0, 1.0, 0.0];
    let mesh = Mesh::new(vertices, vec![[0, 1, far], [1, far + 1, far]]).unwrap();
    let index = VertexNeighborhoodIndex::new(&mesh, NeighborhoodLimits::default()).unwrap();
    let mut prepared = pollster::block_on(device.prepare_vertex_neighborhoods(
        &index,
        GpuNeighborhoodOptions {
            local_heap: false,
            output_capacity: 64,
            max_merge_steps: 262_144,
            merge_scratch: false,
        },
    ))
    .unwrap();
    let expected = pollster::block_on(prepared.compute_resident().unwrap().download()).unwrap();
    let mut emitter = GpuHostEmitter::<GpuPreparedVertexNeighborhoods>::new();
    let mut output = Default::default();
    for _ in 0..3 {
        emitter.submit(&mut prepared, ()).unwrap();
    }
    for _ in 0..3 {
        pollster::block_on(emitter.receive_into(&mut prepared, &mut output)).unwrap();
        assert_eq!(output, expected);
    }
}

#[test]
fn emitted_neighborhoods_into_reused_outputs_match_download() {
    let Some(device) = device() else { return };
    let mut meshes = meshes();
    meshes.push(primitives::deformed_sphere(1.0, 256, 256).unwrap());
    let indices: Vec<_> = meshes
        .iter()
        .map(|mesh| VertexNeighborhoodIndex::new(mesh, NeighborhoodLimits::default()).unwrap())
        .collect();
    let mut prepared: Vec<_> = indices
        .iter()
        .map(|index| {
            pollster::block_on(device.prepare_vertex_neighborhoods(
                index,
                GpuNeighborhoodOptions {
                    local_heap: false,
                    output_capacity: index.vertex_count() as u32 * 32,
                    max_merge_steps: 262_144,
                    merge_scratch: false,
                },
            ))
            .unwrap()
        })
        .collect();
    let expected = pollster::block_on(
        GpuPreparedVertexNeighborhoods::compute_resident_group(prepared.iter_mut())
            .unwrap()
            .download_all(),
    )
    .unwrap();
    let mut outputs: Vec<_> = expected.iter().rev().cloned().collect();
    let mut emitter = GpuHostEmitter::<GpuPreparedVertexNeighborhoods>::new();
    for _ in 0..2 {
        emitter.submit_group(prepared.iter_mut(), ()).unwrap();
    }
    for _ in 0..2 {
        pollster::block_on(emitter.receive_group_into(prepared.iter_mut(), &mut outputs)).unwrap();
        assert_eq!(outputs, expected);
    }
    let kept = outputs[2].vertices.as_ptr();
    pollster::block_on(emitter.emit_into(&mut prepared[2], (), &mut outputs[2])).unwrap();
    assert_eq!(outputs[2], expected[2]);
    assert_eq!(outputs[2].vertices.as_ptr(), kept);
    prepared[2].set_emit_packed(false);
    let mut wide = GpuHostEmitter::<GpuPreparedVertexNeighborhoods>::new();
    let mut output = expected[0].clone();
    for _ in 0..2 {
        pollster::block_on(wide.emit_into(&mut prepared[2], (), &mut output)).unwrap();
        assert_eq!(output, expected[2]);
    }
}

/// One frame holds every member in one host buffer and decodes the members
/// on several threads; a member whose packed frame overflows (wide fallback)
/// is completed alone while its neighbours decode from the shared buffer.
#[test]
fn emitted_group_with_overflowing_member_matches_download() {
    let Some(device) = device() else { return };
    let far = 70_000u32;
    let wide_triangles = [[0, 1, far], [1, 0, far + 1], [2, 3, 4], [3, 2, 5]];
    let mut prepared = vec![
        pollster::block_on(device.prepare_adjacency(far + 2, &wide_triangles, 12)).unwrap(),
    ];
    // The 256 x 256 shell puts the frame above the parallel decode size.
    let mut shells = meshes();
    shells.push(primitives::deformed_sphere(1.0, 256, 256).unwrap());
    for mesh in shells {
        let edges = MeshAdjacency::build(&mesh).unwrap().edge_count() as u32;
        prepared.push(
            pollster::block_on(device.prepare_adjacency(
                mesh.vertex_count() as u32,
                mesh.triangles(),
                edges,
            ))
            .unwrap(),
        );
    }
    prepared.swap(0, 1);
    for member in &mut prepared {
        member.set_host_emit_route(false);
    }
    let expected: Vec<_> = prepared
        .iter_mut()
        .map(|p| pollster::block_on(p.compute_resident().unwrap().download()).unwrap())
        .collect();
    // Owned outputs: the overflowing member by follow-up copy (newest
    // frame) and by recompute (later frames in flight).
    let mut emitter = GpuHostEmitter::<GpuPreparedAdjacency>::new();
    emitter.submit_group(prepared.iter_mut(), ()).unwrap();
    assert_eq!(
        pollster::block_on(emitter.receive_group(prepared.iter_mut())).unwrap(),
        expected
    );
    let mut fresh = GpuHostEmitter::<GpuPreparedAdjacency>::new();
    for _ in 0..3 {
        fresh.submit_group(prepared.iter_mut(), ()).unwrap();
    }
    for _ in 0..3 {
        assert_eq!(
            pollster::block_on(fresh.receive_group(prepared.iter_mut())).unwrap(),
            expected
        );
    }
    // Reused outputs, starting from other members' stale outputs.
    let mut outputs: Vec<_> = expected.iter().rev().cloned().collect();
    let mut reuse = GpuHostEmitter::<GpuPreparedAdjacency>::new();
    for _ in 0..3 {
        reuse.submit_group(prepared.iter_mut(), ()).unwrap();
    }
    for _ in 0..3 {
        pollster::block_on(reuse.receive_group_into(prepared.iter_mut(), &mut outputs)).unwrap();
        assert_eq!(outputs, expected);
    }
    assert_eq!(reuse.in_flight(), 0);
}

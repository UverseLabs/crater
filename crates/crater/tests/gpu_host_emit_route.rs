#![cfg(feature = "gpu-core")]
//! The host route of `GpuHostEmitter` (small adjacency and components
//! sources computed on the CPU at receive) returns exactly what the GPU
//! route emits: every frame of the same sources prepared with the route off
//! (`CRATER_HOST_EMIT_CPU_MAX_TRIANGLES=0`) and on (forced for every
//! size), single and grouped, owned and into reused outputs, pipelined, and
//! the same capacity error. Its own test binary, because it sets a process
//! environment variable before each preparation.

use crater::gpu_adjacency::{
    ADJACENCY_HOST_ROUTE_MAX_TRIANGLES, GpuAdjacencyError, GpuEdgeFaceCsr, GpuPreparedAdjacency,
};
use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_components::{
    COMPONENTS_HOST_ROUTE_MAX_TRIANGLES, GpuComponentLabels, GpuPreparedComponents,
};
use crater::gpu_host_emit::GpuHostEmitter;
use crater::{ComponentConnectivity, Mesh, primitives};

const ROUTE: &str = "CRATER_HOST_EMIT_CPU_MAX_TRIANGLES";

/// Runs `prepare` with the route variable set to `value` (`None`: unset).
fn with_route<T>(value: Option<&str>, prepare: impl FnOnce() -> T) -> T {
    // SAFETY: this test binary has a single test; nothing else reads the
    // environment concurrently.
    unsafe {
        match value {
            Some(value) => std::env::set_var(ROUTE, value),
            None => std::env::remove_var(ROUTE),
        }
    }
    let prepared = prepare();
    unsafe { std::env::remove_var(ROUTE) };
    prepared
}

fn soup(seed: &mut u32, faces: usize, vertices: u32) -> Vec<[u32; 3]> {
    (0..faces)
        .map(|_| {
            std::array::from_fn(|_| {
                *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (*seed >> 8) % vertices
            })
        })
        .collect()
}

fn adjacency_cases() -> Vec<(u32, Vec<[u32; 3]>)> {
    let mut cases = vec![
        (0, vec![]),
        (17, vec![]),
        (1, vec![[0, 0, 0]]),
        (8, vec![[0, 1, 1], [1, 0, 1], [0, 1, 1], [3, 3, 4]]),
        (9, vec![[0, 1, 2], [1, 0, 3], [0, 1, 4], [0, 1, 5]]),
        (4, vec![[0, 1, 2], [0, 3, 1], [1, 3, 2], [0, 2, 3]]),
        (u32::MAX, vec![[u32::MAX - 1, 0, 2], [2, u32::MAX - 1, 0]]),
        (6003, (2..6003).map(|i| [0, 1, i]).collect()),
    ];
    for face_count in [42u32, 43, 1365, 1366, 4096, 4097] {
        cases.push((97, (0..face_count).map(|i| [i % 97, (i * 11) % 97, (i * 7) % 97]).collect()));
    }
    let mut seed = 7u32;
    cases.push((40, soup(&mut seed, 513, 31)));
    for vertices in [4096u32, 4097] {
        cases.push((vertices, soup(&mut seed, 1000, vertices)));
    }
    for mesh in [
        primitives::deformed_sphere(1.0, 32, 16).unwrap(),
        primitives::deformed_sphere(1.0, 64, 32).unwrap(),
    ] {
        cases.push((mesh.vertex_count() as u32, mesh.triangles().to_vec()));
    }
    cases
}

fn unique_edges(triangles: &[[u32; 3]]) -> u32 {
    let mut keys: Vec<[u32; 2]> = triangles
        .iter()
        .flat_map(|&[a, b, c]| [(a, b), (b, c), (c, a)])
        .map(|(a, b)| [a.min(b), a.max(b)])
        .collect();
    keys.sort_unstable();
    keys.dedup();
    keys.len() as u32
}

fn prepare_adjacency(
    device: &GpuMeshDevice,
    route: Option<&str>,
    vertices: u32,
    triangles: &[[u32; 3]],
    capacity: u32,
) -> GpuPreparedAdjacency {
    with_route(route, || {
        pollster::block_on(device.prepare_adjacency(vertices, triangles, capacity)).unwrap()
    })
}

/// Owned, into-reused and pipelined emits of one source.
fn adjacency_frames(prepared: &mut GpuPreparedAdjacency) -> Vec<GpuEdgeFaceCsr> {
    let mut emitter = GpuHostEmitter::<GpuPreparedAdjacency>::new();
    let mut frames = vec![pollster::block_on(emitter.emit(prepared, ())).unwrap()];
    let mut reused = GpuEdgeFaceCsr {
        edges: vec![[9, 9]; 3],
        offsets: vec![5; 7],
        face_ids: vec![1; 2],
    };
    pollster::block_on(emitter.emit_into(prepared, (), &mut reused)).unwrap();
    frames.push(reused.clone());
    for _ in 0..3 {
        emitter.submit(prepared, ()).unwrap();
    }
    for _ in 0..3 {
        frames.push(pollster::block_on(emitter.receive(prepared)).unwrap());
    }
    assert!(pollster::block_on(emitter.receive(prepared)).is_err());
    frames
}

fn component_meshes() -> Vec<Mesh> {
    let sphere = primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let n = sphere.vertex_count() as u32;
    // Two shells, interleaved, touching at one vertex, plus a collapsed
    // triangle and a duplicate.
    let mut vertices = sphere.vertices().to_vec();
    vertices.extend(sphere.vertices().iter().map(|&[x, y, z]| [x + 3.0, y, z]));
    let mut triangles = Vec::new();
    for t in sphere.triangles() {
        triangles.push(*t);
        triangles.push(t.map(|v| v + n));
    }
    triangles.push([0, n, n + 1]);
    triangles.push([2, 2, 3]);
    triangles.push(triangles[1]);
    let two = Mesh::new(vertices, triangles).unwrap();
    // Strips of 50 triangles: many components.
    let mut base = 0;
    let mut strip = Vec::new();
    for i in 0..4000u32 {
        if i % 50 == 0 {
            base += 3;
        }
        strip.push([base + i, base + i + 1, base + i + 2]);
    }
    let strip_vertices = (0..base + 4000 + 2).map(|v| [v as f32, (v % 2) as f32, 0.0]).collect();
    vec![
        sphere,
        two,
        Mesh::new(strip_vertices, strip).unwrap(),
        primitives::deformed_sphere(1.0, 64, 32).unwrap(),
    ]
}

fn component_frames(prepared: &mut GpuPreparedComponents) -> Vec<GpuComponentLabels> {
    let mut emitter = GpuHostEmitter::<GpuPreparedComponents>::new();
    let mut frames = vec![pollster::block_on(emitter.emit(prepared, ())).unwrap()];
    let mut reused = GpuComponentLabels {
        triangle_components: vec![7; 5],
        component_sizes: vec![3; 9],
    };
    pollster::block_on(emitter.emit_into(prepared, (), &mut reused)).unwrap();
    frames.push(reused.clone());
    for _ in 0..3 {
        emitter.submit(prepared, ()).unwrap();
    }
    for _ in 0..3 {
        frames.push(pollster::block_on(emitter.receive(prepared)).unwrap());
    }
    frames
}

#[test]
fn host_route_emits_equal_the_gpu_route() {
    let device = match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => device,
        Err(GpuMeshAssetError::AdapterUnavailable) => {
            eprintln!("skipped because no WebGPU adapter is available");
            return;
        }
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    };
    let forced = u32::MAX.to_string();
    let mut host_frames = 0usize;
    for (vertices, triangles) in adjacency_cases() {
        let capacity = unique_edges(&triangles);
        let mut gpu = prepare_adjacency(&device, Some("0"), vertices, &triangles, capacity);
        let mut host = prepare_adjacency(&device, Some(&forced), vertices, &triangles, capacity);
        let mut default = prepare_adjacency(&device, None, vertices, &triangles, capacity);
        let expected = adjacency_frames(&mut gpu);
        assert!(expected.iter().all(|frame| *frame == expected[0]));
        // The resident download agrees with the GPU emit.
        assert_eq!(pollster::block_on(gpu.compute_resident().unwrap().download()).unwrap(), expected[0]);
        assert_eq!(adjacency_frames(&mut host), expected, "{} faces", triangles.len());
        assert_eq!(adjacency_frames(&mut default), expected, "{} faces", triangles.len());
        host_frames += 1;
        // An edge capacity one short fails the same way on both routes.
        if capacity > 0 {
            let mut gpu = prepare_adjacency(&device, Some("0"), vertices, &triangles, capacity - 1);
            let mut host = prepare_adjacency(&device, Some(&forced), vertices, &triangles, capacity - 1);
            let mut emitter = GpuHostEmitter::<GpuPreparedAdjacency>::new();
            let gpu_error = pollster::block_on(emitter.emit(&mut gpu, ())).unwrap_err();
            let host_error = pollster::block_on(emitter.emit(&mut host, ())).unwrap_err();
            assert!(matches!(gpu_error, GpuAdjacencyError::OutputQuota { .. }), "{gpu_error}");
            assert_eq!(gpu_error.to_string(), host_error.to_string());
        }
    }
    // A group of host-route members is one host frame; a group with one
    // member above the cutoff is a GPU frame. Both equal the GPU route.
    let small = primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let large = primitives::deformed_sphere(1.0, 96, 64).unwrap();
    assert!(small.triangle_count() <= ADJACENCY_HOST_ROUTE_MAX_TRIANGLES);
    assert!(large.triangle_count() > ADJACENCY_HOST_ROUTE_MAX_TRIANGLES);
    let prepare_mesh = |mesh: &Mesh, route: Option<&str>| {
        prepare_adjacency(&device, route, mesh.vertex_count() as u32, mesh.triangles(), unique_edges(mesh.triangles()))
    };
    for group in [vec![&small, &small], vec![&small, &large]] {
        let mut gpu: Vec<_> = group.iter().map(|m| prepare_mesh(m, Some("0"))).collect();
        let mut default: Vec<_> = group.iter().map(|m| prepare_mesh(m, None)).collect();
        let mut emitter = GpuHostEmitter::<GpuPreparedAdjacency>::new();
        emitter.submit_group(gpu.iter_mut(), ()).unwrap();
        let expected = pollster::block_on(emitter.receive_group(gpu.iter_mut())).unwrap();
        for _ in 0..2 {
            emitter.submit_group(default.iter_mut(), ()).unwrap();
        }
        for _ in 0..2 {
            assert_eq!(pollster::block_on(emitter.receive_group(default.iter_mut())).unwrap(), expected);
        }
        let mut reused = vec![GpuEdgeFaceCsr::default(); group.len()];
        emitter.submit_group(default.iter_mut(), ()).unwrap();
        pollster::block_on(emitter.receive_group_into(default.iter_mut(), &mut reused)).unwrap();
        assert_eq!(reused, expected);
    }
    // Components: both connectivities, every mesh, both routes.
    for mesh in component_meshes() {
        let asset = device.prepare_mesh(&mesh).unwrap();
        for connectivity in [ComponentConnectivity::Edge, ComponentConnectivity::Vertex] {
            let prepare = |route: Option<&str>| {
                with_route(route, || device.prepare_components(&asset, connectivity).unwrap())
            };
            let mut gpu = prepare(Some("0"));
            let mut host = prepare(Some(&forced));
            let mut default = prepare(None);
            let expected = component_frames(&mut gpu);
            assert!(expected.iter().all(|frame| *frame == expected[0]));
            assert_eq!(pollster::block_on(gpu.analyze_resident().unwrap().download()).unwrap(), expected[0]);
            assert_eq!(component_frames(&mut host), expected, "{} triangles {connectivity:?}", mesh.triangle_count());
            assert_eq!(component_frames(&mut default), expected, "{} triangles {connectivity:?}", mesh.triangle_count());
            host_frames += 1;
        }
    }
    assert!(COMPONENTS_HOST_ROUTE_MAX_TRIANGLES >= small.triangle_count());
    eprintln!("host route compared on {host_frames} sources");
}

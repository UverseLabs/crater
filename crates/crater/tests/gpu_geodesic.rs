#![cfg(feature = "gpu-core")]
//! The GPU field must equal `SurfaceGeodesic::distances` bit for bit: every
//! node's f64 distance, nearest source and predecessor. Run once more with
//! `CRATER_GPU_LIMITS=webgpu-default` for the browser limits.

use crater::geodesic::{
    DegenerateTrianglePolicy, GeodesicField, GeodesicMode, GeodesicOptions, SurfaceGeodesic,
};
use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_geodesic::{GpuGeodesicTuning, GpuPreparedGeodesic};
use crater::{Mesh, primitives};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

fn assert_same(name: &str, gpu: &GeodesicField, cpu: &GeodesicField) {
    assert_eq!(gpu.source_vertices(), cpu.source_vertices(), "{name}");
    let gpu_bits: Vec<u64> = gpu.node_distances().iter().map(|d| d.to_bits()).collect();
    let cpu_bits: Vec<u64> = cpu.node_distances().iter().map(|d| d.to_bits()).collect();
    let first = gpu_bits.iter().zip(&cpu_bits).position(|(a, b)| a != b);
    assert!(
        first.is_none(),
        "{name}: distance of node {first:?} differs: gpu {:?} cpu {:?}",
        first.map(|i| gpu.node_distances()[i]),
        first.map(|i| cpu.node_distances()[i])
    );
    let first = gpu
        .node_sources()
        .iter()
        .zip(cpu.node_sources())
        .position(|(a, b)| a != b);
    assert!(first.is_none(), "{name}: nearest source of node {first:?} differs");
    let first = gpu
        .node_predecessors()
        .iter()
        .zip(cpu.node_predecessors())
        .position(|(a, b)| a != b);
    assert!(
        first.is_none(),
        "{name}: predecessor of node {first:?} differs: gpu {:?} cpu {:?}",
        first.map(|i| gpu.node_predecessors()[i]),
        first.map(|i| cpu.node_predecessors()[i])
    );
}

/// Flat `columns` x `rows` unit grid: many mathematically equal routes.
fn grid(columns: u32, rows: u32) -> Mesh {
    let mut vertices = Vec::new();
    for y in 0..=rows {
        for x in 0..=columns {
            vertices.push([x as f32, y as f32, 0.0]);
        }
    }
    let stride = columns + 1;
    let mut triangles = Vec::new();
    for y in 0..rows {
        for x in 0..columns {
            let a = y * stride + x;
            let (b, c, d) = (a + 1, a + stride, a + stride + 1);
            if (x + y) % 2 == 0 {
                triangles.extend([[a, b, d], [a, d, c]]);
            } else {
                triangles.extend([[a, b, c], [b, d, c]]);
            }
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

/// `mesh` and a shifted copy: two components, so one stays unreached.
fn two_copies(mesh: &Mesh) -> Mesh {
    let n = mesh.vertex_count() as u32;
    let mut vertices = mesh.vertices().to_vec();
    vertices.extend(mesh.vertices().iter().map(|&[x, y, z]| [x + 5.0, y, z]));
    let mut triangles = mesh.triangles().to_vec();
    triangles.extend(mesh.triangles().iter().map(|t| t.map(|v| v + n)));
    Mesh::new(vertices, triangles).unwrap()
}

/// Duplicate vertex positions joined by edges: zero-length edges.
fn zero_length_edges() -> Mesh {
    let base = grid(20, 20);
    let mut vertices = base.vertices().to_vec();
    let mut triangles = base.triangles().to_vec();
    let duplicate = vertices.len() as u32;
    vertices.push(vertices[50]);
    triangles.push([50, duplicate, 51]);
    Mesh::new(vertices, triangles).unwrap()
}

/// A chain of `count` fans of `spokes` triangles: fan i's center is vertex
/// i * (spokes + 1) and its rim starts with the next fan's center, so
/// high-degree nodes are adjacent (and more of them than heavy blocks).
fn hub_chain(count: u32, spokes: u32) -> Mesh {
    let stride = spokes + 1;
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for fan in 0..=count {
        let center = [3.0 * fan as f32, 0.1 * (fan % 3) as f32, 0.0];
        vertices.push(center);
        if fan == count {
            break;
        }
        for spoke in 1..=spokes {
            let angle = std::f32::consts::PI * spoke as f32 / (spokes + 1) as f32;
            vertices.push([center[0] + angle.cos(), center[1] + angle.sin(), 0.05 * spoke as f32]);
        }
        let rim = |k: u32| if k == 0 { (fan + 1) * stride } else { fan * stride + k };
        for k in 0..spokes {
            triangles.push([fan * stride, rim(k), rim(k + 1)]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

fn junction() -> Mesh {
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap()
}

#[test]
fn gpu_geodesic_distances_match_cpu_exactly() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let sphere = primitives::deformed_sphere(1.0, 300, 230).unwrap();
    let uv = primitives::uv_sphere(1.0, 96, 48).unwrap();
    let sheet = grid(160, 120);
    let steiner = GeodesicOptions {
        mode: GeodesicMode::TriangleSteiner,
        ..GeodesicOptions::default()
    };
    let cases: Vec<(&str, Mesh, GeodesicOptions, Vec<Vec<u32>>)> = vec![
        (
            "deformed sphere",
            sphere.clone(),
            GeodesicOptions::default(),
            vec![vec![0], vec![12_345, 3, 40_000, 3], vec![1, 2, 3, 4, 5, 6, 7, 8]],
        ),
        (
            "uv sphere poles",
            uv.clone(),
            GeodesicOptions::default(),
            vec![vec![0, uv.vertex_count() as u32 - 1], vec![17, 900, 2_000]],
        ),
        (
            "unit grid",
            sheet.clone(),
            GeodesicOptions::default(),
            vec![vec![0], vec![0, 160, 19_000, 19_320], vec![9_000, 9_001, 9_161]],
        ),
        (
            "hub chain",
            hub_chain(100, 40),
            GeodesicOptions::default(),
            vec![vec![0], vec![50 * 41, 7, 4_000], vec![100 * 41]],
        ),
        (
            "steiner sphere",
            primitives::deformed_sphere(1.0, 96, 64).unwrap(),
            steiner,
            vec![vec![0], vec![5, 1_000, 3_000]],
        ),
        (
            "steiner grid",
            grid(40, 30),
            steiner,
            vec![vec![0, 40, 1_200]],
        ),
        (
            "two components",
            two_copies(&uv),
            GeodesicOptions::default(),
            vec![vec![3], vec![3, 5_000]],
        ),
        (
            "zero-length edges",
            zero_length_edges(),
            GeodesicOptions::default(),
            vec![vec![0], vec![50, 300]],
        ),
        (
            "junction",
            junction(),
            GeodesicOptions::default(),
            vec![vec![2], vec![3, 4]],
        ),
        (
            "collinear kept",
            Mesh::new(
                vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                vec![[0, 1, 2]],
            )
            .unwrap(),
            GeodesicOptions::default(),
            vec![vec![0]],
        ),
        (
            "collinear skipped",
            Mesh::new(
                vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                vec![[0, 1, 2]],
            )
            .unwrap(),
            GeodesicOptions {
                degenerate_policy: DegenerateTrianglePolicy::Skip,
                ..GeodesicOptions::default()
            },
            vec![vec![0, 2]],
        ),
        (
            "extreme coordinates",
            Mesh::new(
                vec![
                    [f32::MAX, 0.0, 0.0],
                    [f32::MAX, f32::MAX, 0.0],
                    [0.0, f32::MAX, 0.0],
                    [0.0, 0.0, 0.0],
                ],
                vec![[0, 1, 2], [0, 2, 3]],
            )
            .unwrap(),
            steiner,
            vec![vec![1], vec![0, 3]],
        ),
    ];
    for (name, mesh, options, source_sets) in &cases {
        let graph = SurfaceGeodesic::new(mesh, *options).unwrap();
        let mut prepared = device.prepare_geodesic(&graph).unwrap();
        for sources in source_sets {
            let cpu = graph.distances(sources).unwrap();
            // Twice: the second call uses the first call's round count.
            for call in 0..2 {
                let mut resident = prepared.distances_resident(sources).unwrap();
                let stats = pollster::block_on(resident.wait()).unwrap();
                eprintln!("{name} {} nodes {sources:?} call {call}: {stats:?}", graph.node_count());
                let gpu = pollster::block_on(resident.download()).unwrap();
                assert_same(&format!("{name} {sources:?} call {call} {stats:?}"), &gpu, &cpu);
                for target in (0..mesh.vertex_count() as u32).step_by(97) {
                    assert_eq!(
                        gpu.shortest_path_to(target).unwrap(),
                        cpu.shortest_path_to(target).unwrap()
                    );
                }
                if *name == "zero-length edges" {
                    assert!(stats.cpu_finish, "{name}: zero-length edges need the CPU finish");
                } else if !name.starts_with("collinear") && !name.starts_with("extreme") {
                    assert!(!stats.cpu_finish, "{name} {sources:?}: unexpected CPU finish");
                }
            }
        }
        // Vertex-only download agrees with the full field.
        let resident = prepared.distances_resident(&source_sets[0]).unwrap();
        let vertex = pollster::block_on(resident.download_vertex_distances()).unwrap().remove(0);
        let cpu = graph.distances(&source_sets[0]).unwrap();
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&vertex), bits(cpu.vertex_distances()), "{name}");
    }

    // One submission for several prepared objects.
    let graphs = [
        SurfaceGeodesic::new(&sphere, GeodesicOptions::default()).unwrap(),
        SurfaceGeodesic::new(&uv, GeodesicOptions::default()).unwrap(),
        SurfaceGeodesic::new(&sheet, GeodesicOptions::default()).unwrap(),
    ];
    let source_sets: [&[u32]; 3] = [&[7, 60_000], &[0], &[100, 200]];
    let member_sets: Vec<[&[u32]; 1]> = source_sets.iter().map(|&set| [set]).collect();
    let mut prepared: Vec<_> = graphs
        .iter()
        .map(|graph| device.prepare_geodesic(graph).unwrap())
        .collect();
    let fields = GpuPreparedGeodesic::distances_resident_group(
        prepared
            .iter_mut()
            .zip(&member_sets)
            .map(|(object, sets)| (object, &sets[..])),
    )
    .unwrap();
    for ((field, graph), sources) in fields.into_iter().zip(&graphs).zip(source_sets) {
        let gpu = pollster::block_on(field.download()).unwrap();
        assert_same("group", &gpu, &graph.distances(sources).unwrap());
    }

    // The same graphs as members of one object, relaxed together; twice
    // with different sources, and with a shared source set.
    let steiner_graph = SurfaceGeodesic::new(&grid(40, 30), steiner).unwrap();
    let members = [&graphs[0], &graphs[1], &graphs[2], &steiner_graph];
    let mut joint = device.prepare_geodesic_group(&members).unwrap();
    for sets in [
        [&[7u32, 60_000][..], &[0][..], &[100, 200][..], &[0, 40, 1_200][..]],
        [&[3][..], &[4_000, 17][..], &[19_000][..], &[5][..]],
    ] {
        let resident = joint.distances_resident_members(&sets).unwrap();
        let gpu = pollster::block_on(resident.download_members()).unwrap();
        for ((field, graph), sources) in gpu.iter().zip(members).zip(sets) {
            assert_same("members", field, &graph.distances(sources).unwrap());
        }
    }
    // Host emits of the members, both emit formats (whole field / packed
    // predecessor tree rebuilt on the host), pipelined and synchronous.
    let joint_sets = [
        [&[7u32, 60_000][..], &[0][..], &[100, 200][..], &[0, 40, 1_200][..]],
        [&[3][..], &[4_000, 17][..], &[19_000][..], &[5][..]],
    ];
    for compact_emit_max_nodes in [0, usize::MAX] {
        let knobs = GpuGeodesicTuning {
            compact_emit_min_nodes: 0,
            compact_emit_max_nodes,
            ..GpuGeodesicTuning::default()
        };
        let mut emits = device.prepare_geodesic_group_tuned(&members, knobs).unwrap();
        for sets in joint_sets.iter().chain(&joint_sets) {
            emits.submit_to_host_members(sets).unwrap();
        }
        for sets in joint_sets.iter().chain(&joint_sets) {
            let fields = pollster::block_on(emits.receive_to_host()).unwrap().unwrap();
            for ((field, graph), sources) in fields.iter().zip(members).zip(sets) {
                assert_same("member emit", field, &graph.distances(sources).unwrap());
            }
        }
        let fields = pollster::block_on(emits.distances_to_host_members(&joint_sets[1])).unwrap();
        for ((field, graph), sources) in fields.iter().zip(members).zip(joint_sets[1]) {
            assert_same("member emit", field, &graph.distances(sources).unwrap());
        }
        assert_eq!(emits.compact_host_emit(), compact_emit_max_nodes != 0);
        assert_eq!(emits.host_rebuild_fallbacks(), 0);
    }
    let resident = joint.distances_resident(&[1, 2]).unwrap();
    let vertex = pollster::block_on(resident.download_vertex_distances()).unwrap();
    for (values, graph) in vertex.iter().zip(members) {
        let cpu = graph.distances(&[1, 2]).unwrap();
        assert!(values.iter().zip(cpu.vertex_distances()).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}

#[test]
fn gpu_geodesic_rejects_invalid_sources_like_the_cpu() {
    let Some(device) = device() else {
        return;
    };
    let graph = SurfaceGeodesic::new(&grid(4, 4), GeodesicOptions::default()).unwrap();
    let mut prepared = device.prepare_geodesic(&graph).unwrap();
    for sources in [&[][..], &[25][..], &[0, 99][..]] {
        let gpu = prepared.distances_resident(sources).err().unwrap().to_string();
        let cpu = graph.distances(sources).unwrap_err().to_string();
        assert_eq!(gpu, cpu);
    }
}

/// The shader's binary64 addition against the CPU's, including subnormal,
/// tie, carry and overflow cases.
#[test]
fn gpu_f64_addition_is_bit_exact() {
    let instance = wgpu::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let source = format!(
        "{}\n{}",
        include_str!("../src/shaders/gpu_geodesic.wgsl"),
        r#"
@group(0) @binding(12) var<storage, read> test_pairs: array<vec4<u32>>;
@group(0) @binding(13) var<storage, read_write> test_sums: array<vec2<u32>>;
@compute @workgroup_size(64)
fn test_add(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x + id.y * 65536u;
    if index < arrayLength(&test_pairs) {
        let pair = test_pairs[index];
        test_sums[index] = add_f64(pair.xy, pair.zw);
    }
}
"#
    );
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mantissa = (1u64 << 52) - 1;
    let mut pairs: Vec<(f64, f64)> = Vec::new();
    for _ in 0..(1 << 20) {
        let ea = next() % 2047;
        let delta = match next() % 4 {
            0 => next() % 4,
            1 => next() % 64,
            2 => 50 + next() % 10,
            _ => next() % 2047,
        };
        let eb = ea.saturating_sub(delta);
        let a = f64::from_bits((ea << 52) | (next() & mantissa));
        let b = f64::from_bits((eb << 52) | (next() & mantissa));
        pairs.push((a, b));
    }
    for (a, b) in [
        (0.0, 0.0),
        (0.0, 1.0),
        (1.0, 2f64.powi(-53)),
        (1.0 + f64::EPSILON, 2f64.powi(-53)),
        (1.0, 2f64.powi(-53) + 2f64.powi(-105)),
        (f64::MAX, f64::MAX),
        (f64::MAX, f64::MAX * 2f64.powi(-53)),
        (f64::MAX, f64::MAX * 2f64.powi(-54)),
        (f64::MIN_POSITIVE, f64::MIN_POSITIVE),
        (f64::from_bits(1), f64::from_bits(1)),
        (f64::from_bits(mantissa), f64::from_bits(1)),
        (f64::from_bits(mantissa), f64::MIN_POSITIVE),
        (2.0f64.sqrt(), 3.0f64.sqrt()),
    ] {
        pairs.push((a, b));
        pairs.push((b, a));
    }
    let words: Vec<u32> = pairs
        .iter()
        .flat_map(|&(a, b)| {
            let (a, b) = (a.to_bits(), b.to_bits());
            [(a >> 32) as u32, a as u32, (b >> 32) as u32, b as u32]
        })
        .collect();
    use wgpu::util::DeviceExt;
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&words),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let size = pairs.len() as u64 * 8;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("test_add"),
        compilation_options: Default::default(),
        cache: None,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 12,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 13,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        let groups = pairs.len().div_ceil(64) as u32;
        pass.dispatch_workgroups(groups.min(1024), groups.div_ceil(1024), 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
    queue.submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |result| result.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = readback.slice(..).get_mapped_range().unwrap().to_vec();
    let sums: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    let mut failures = 0;
    for (index, &(a, b)) in pairs.iter().enumerate() {
        let gpu = (u64::from(sums[2 * index]) << 32) | u64::from(sums[2 * index + 1]);
        let cpu = (a + b).to_bits();
        if gpu != cpu {
            failures += 1;
            if failures < 10 {
                eprintln!("{a:e} + {b:e}: gpu {gpu:016x} cpu {cpu:016x}");
            }
        }
    }
    assert_eq!(failures, 0);
}

/// Small deterministic generator (no extra dependency).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }

    fn unit(&mut self) -> f32 {
        self.next() as f32 / (1u64 << 31) as f32
    }
}

/// `columns` x `rows` grid with jittered vertices scaled by `scale`.
fn jittered_grid(random: &mut Lcg, columns: u32, rows: u32, scale: f32) -> Mesh {
    let base = grid(columns, rows);
    let vertices = base
        .vertices()
        .iter()
        .map(|&[x, y, _]| {
            [
                (x + 0.4 * (random.unit() - 0.5)) * scale,
                (y + 0.4 * (random.unit() - 0.5)) * scale,
                0.3 * random.unit() * scale,
            ]
        })
        .collect();
    Mesh::new(vertices, base.triangles().to_vec()).unwrap()
}

fn gpu_field(
    device: &GpuMeshDevice,
    graph: &SurfaceGeodesic,
    knobs: GpuGeodesicTuning,
    sources: &[u32],
) -> (GeodesicField, crater::gpu_geodesic::GpuGeodesicStats) {
    let mut prepared = device.prepare_geodesic_group_tuned(&[graph], knobs).unwrap();
    let mut resident = prepared.distances_resident(sources).unwrap();
    let stats = pollster::block_on(resident.wait()).unwrap();
    let field = pollster::block_on(resident.download()).unwrap();
    // The one-round-trip emit gives the same field (also on its fallbacks).
    let emitted = pollster::block_on(prepared.distances_to_host(sources)).unwrap();
    assert_same(&format!("emit {stats:?}"), &emitted, &field);
    // Pipelined emits on a fresh object (first calls use the knobs' first
    // chunk): three calls in flight, alternating source sets, each equal to
    // the CPU field (also on the continuation and CPU-finish fallbacks).
    for compact_emit_max_nodes in [0, usize::MAX] {
        let knobs = GpuGeodesicTuning {
            compact_emit_min_nodes: 0,
            compact_emit_max_nodes,
            ..knobs
        };
        stream_fields(device, graph, knobs, sources, &field, stats);
    }
    (field, stats)
}

/// Pipelined emits of `sources` on a fresh object, each equal to the CPU
/// field and to `field`.
fn stream_fields(
    device: &GpuMeshDevice,
    graph: &SurfaceGeodesic,
    knobs: GpuGeodesicTuning,
    sources: &[u32],
    field: &GeodesicField,
    stats: crater::gpu_geodesic::GpuGeodesicStats,
) {
    let mut stream = device.prepare_geodesic_group_tuned(&[graph], knobs).unwrap();
    let sets = [sources, &sources[..1], sources, &sources[..1]];
    for (call, set) in sets.iter().enumerate() {
        stream.submit_to_host_members(&[set]).unwrap();
        if stream.host_calls_in_flight() == 3 || call + 1 == sets.len() {
            let done = call + 1 - stream.host_calls_in_flight();
            let mut fields = pollster::block_on(stream.receive_to_host()).unwrap().unwrap();
            assert_eq!(fields.len(), 1);
            let cpu = graph.distances(sets[done]).unwrap();
            assert_same(&format!("stream call {done} {stats:?}"), &fields.pop().unwrap(), &cpu);
        }
    }
    let mut done = sets.len() - stream.host_calls_in_flight();
    while let Some(mut fields) = pollster::block_on(stream.receive_to_host()).unwrap() {
        let cpu = graph.distances(sets[done]).unwrap();
        assert_same(&format!("stream drain {done} {stats:?}"), &fields.pop().unwrap(), &cpu);
        done += 1;
    }
    assert_eq!(done, sets.len());
    // The synchronous emit refuses to run while pipelined calls are in flight.
    stream.submit_to_host_members(&[sources]).unwrap();
    assert!(pollster::block_on(stream.distances_to_host(sources)).is_err());
    let last = pollster::block_on(stream.receive_to_host()).unwrap().unwrap();
    assert_same("stream after refusal", &last[0], field);
    assert_eq!(stream.compact_host_emit(), knobs.compact_emit_max_nodes != 0);
    assert_eq!(stream.host_rebuild_fallbacks(), 0);
}

#[test]
fn gpu_geodesic_fallback_paths_match_cpu_exactly() {
    let Some(device) = device() else {
        return;
    };
    let defaults = GpuGeodesicTuning::default();
    let graph = SurfaceGeodesic::new(&grid(60, 50), GeodesicOptions::default()).unwrap();
    let sources = [0, 1_000, 3_000];
    let cpu = graph.distances(&sources).unwrap();

    // A two-round first submission: continuation submissions finish it.
    let knobs = GpuGeodesicTuning { first_chunk: Some(2), ..defaults };
    let (gpu, stats) = gpu_field(&device, &graph, knobs, &sources);
    assert_same("continuation", &gpu, &cpu);
    assert!(stats.submissions > 1 && !stats.cpu_finish, "{stats:?}");

    // One local round per relaxation: blocks re-activate themselves.
    let knobs = GpuGeodesicTuning { inner_rounds: 1, ..defaults };
    let (gpu, stats) = gpu_field(&device, &graph, knobs, &sources);
    assert_same("one local round", &gpu, &cpu);
    assert!(!stats.cpu_finish, "{stats:?}");

    // Listed (indirect) dispatch on a small graph.
    let knobs = GpuGeodesicTuning { listed_blocks: 1, ..defaults };
    let (gpu, stats) = gpu_field(&device, &graph, knobs, &sources);
    assert_same("listed", &gpu, &cpu);
    assert!(!stats.cpu_finish, "{stats:?}");

    // THETA steps of zero: one step per distinct waiting distance, so the
    // iteration cap is reached and the CPU finishes exactly.
    let mut random = Lcg(7);
    let jittered = SurfaceGeodesic::new(&jittered_grid(&mut random, 70, 70, 1.0), GeodesicOptions::default())
        .unwrap();
    let knobs = GpuGeodesicTuning { delta_edges: 0.0, ..defaults };
    let (gpu, stats) = gpu_field(&device, &jittered, knobs, &[0]);
    assert_same("iteration cap", &gpu, &jittered.distances(&[0]).unwrap());
    assert!(stats.cpu_finish && stats.iterations >= 4096, "{stats:?}");

    // An edge of 1e-20 next to distances of ~1e3 is absorbed by the sum: an
    // equal-distance tight edge, finished on the CPU.
    let absorbed = Mesh::new(
        vec![[1.0e3, 0.0, 0.0], [1.0e-20, 0.0, 0.0], [2.0e-20, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 3], [1, 2, 3]],
    )
    .unwrap();
    let absorbed = SurfaceGeodesic::new(&absorbed, GeodesicOptions::default()).unwrap();
    let (gpu, stats) = gpu_field(&device, &absorbed, defaults, &[0]);
    assert_same("absorbed edge", &gpu, &absorbed.distances(&[0]).unwrap());
    assert!(stats.cpu_finish, "{stats:?}");
}

#[test]
fn gpu_geodesic_random_fields_match_cpu_exactly() {
    let Some(device) = device() else {
        return;
    };
    let mut random = Lcg(0x5eed);
    let defaults = GpuGeodesicTuning::default();
    for case in 0..12u32 {
        let columns = 8 + random.next() % 90;
        let rows = 8 + random.next() % 90;
        let scale = [1.0e-30, 1.0e-3, 1.0, 7.0e4, 1.0e30][case as usize % 5];
        let mesh = jittered_grid(&mut random, columns, rows, scale);
        let mode = if case % 3 == 2 {
            GeodesicMode::TriangleSteiner
        } else {
            GeodesicMode::Edge
        };
        let graph = SurfaceGeodesic::new(
            &mesh,
            GeodesicOptions {
                mode,
                ..GeodesicOptions::default()
            },
        )
        .unwrap();
        let n = mesh.vertex_count() as u32;
        let count = 1 + random.next() % 12;
        let sources: Vec<u32> = (0..count).map(|_| random.next() % n).collect();
        let knobs = GpuGeodesicTuning {
            listed_blocks: if case % 2 == 0 { 1 } else { defaults.listed_blocks },
            inner_rounds: [48, 3, 1][case as usize % 3],
            ..defaults
        };
        let (gpu, stats) = gpu_field(&device, &graph, knobs, &sources);
        let name = format!("random case {case} {columns}x{rows} scale {scale} {mode:?} {stats:?}");
        assert_same(&name, &gpu, &graph.distances(&sources).unwrap());
    }
}

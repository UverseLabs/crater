#![cfg(feature = "gpu-core")]
//! The GPU sampler must reproduce `PreparedSurfaceSampler::sample` bit for
//! bit: positions, normals, attributes, provenance and barycentric f64.
//! Run with and without `CRATER_GPU_LIMITS=webgpu-default`.

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_sampling::{
    GpuPreparedSurfaceSampler, GpuResidentSurfaceSamples, GpuSampleArrays,
    GpuSurfaceSamplingError, GpuSurfaceSamplingKernel,
};
use crater::sampling::{
    MinimumDistanceOptions, PreparedSurfaceSampler, SurfaceSample, SurfaceSampleSet,
    SurfaceSamplingError, SurfaceSamplingExecution, SurfaceSamplingOptions,
    SurfaceSamplingPattern,
};
use crater::{Mesh, MeshAttributes, primitives};

fn kernel() -> Option<GpuSurfaceSamplingKernel> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device.surface_sampling_kernel().unwrap()),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

/// Every float as its bits, so -0.0 and +0.0 differ.
fn sample_bits(sample: &SurfaceSample) -> Vec<u64> {
    let mut bits = Vec::new();
    let f32s = |bits: &mut Vec<u64>, values: &[f32]| {
        bits.extend(values.iter().map(|value| u64::from(value.to_bits())))
    };
    f32s(&mut bits, &sample.position);
    f32s(&mut bits, &sample.geometric_normal);
    for (present, values) in [
        (sample.normal.is_some(), sample.normal.map(|v| v.to_vec())),
        (sample.tangent.is_some(), sample.tangent.map(|v| v.to_vec())),
        (sample.tex_coords_0.is_some(), sample.tex_coords_0.map(|v| v.to_vec())),
        (sample.color_0.is_some(), sample.color_0.map(|v| v.to_vec())),
    ] {
        bits.push(u64::from(present));
        f32s(&mut bits, &values.unwrap_or_default());
    }
    bits.push(sample.material.map_or(u64::MAX, u64::from));
    bits.push(u64::from(sample.provenance.triangle));
    bits.extend(sample.provenance.vertices.map(u64::from));
    bits.extend(sample.provenance.barycentric.map(f64::to_bits));
    bits
}

fn assert_identical(label: &str, gpu: &SurfaceSampleSet, cpu: &SurfaceSampleSet) {
    assert_eq!(gpu.samples.len(), cpu.samples.len(), "{label}: count");
    for (index, (gpu_sample, cpu_sample)) in gpu.samples.iter().zip(&cpu.samples).enumerate() {
        assert_eq!(
            sample_bits(gpu_sample),
            sample_bits(cpu_sample),
            "{label}: sample {index}\nGPU {gpu_sample:?}\nCPU {cpu_sample:?}"
        );
    }
    assert_eq!(gpu, cpu, "{label}: sample-set fields");
}

/// The compact arrays must hold the CPU's positions and provenance bit for
/// bit (barycentric weights aligned with the source triangle's row).
fn assert_compact(label: &str, mesh: &Mesh, gpu: &GpuSampleArrays, cpu: &SurfaceSampleSet) {
    assert_eq!(gpu.len(), cpu.samples.len(), "{label}: sample count");
    assert_eq!(gpu.triangles.len(), gpu.len(), "{label}: triangle count");
    assert_eq!(gpu.barycentric.len(), gpu.len(), "{label}: barycentric count");
    assert_eq!(
        gpu.used_parallel_execution, cpu.used_parallel_execution,
        "{label}: execution flag"
    );
    for (index, sample) in cpu.samples.iter().enumerate() {
        assert_eq!(
            gpu.positions[index].map(f32::to_bits),
            sample.position.map(f32::to_bits),
            "{label}: position of sample {index}"
        );
        assert_eq!(gpu.triangles[index], sample.provenance.triangle, "{label}: triangle of sample {index}");
        assert_eq!(
            gpu.barycentric[index].map(f64::to_bits),
            sample.provenance.barycentric.map(f64::to_bits),
            "{label}: barycentric of sample {index}"
        );
        assert_eq!(
            mesh.triangles()[gpu.triangles[index] as usize],
            sample.provenance.vertices,
            "{label}: vertices of sample {index}"
        );
    }
}

fn options(count: usize, seed: u64, pattern: SurfaceSamplingPattern) -> SurfaceSamplingOptions {
    SurfaceSamplingOptions {
        count,
        seed,
        pattern,
        // Auto: sequential below 4,096 samples, parallel above, on both.
        execution: SurfaceSamplingExecution::Auto,
        minimum_distance: None,
    }
}

fn check(kernel: &GpuSurfaceSamplingKernel, name: &str, mesh: &Mesh, requests: &[(usize, u64)]) {
    let cpu = PreparedSurfaceSampler::new(mesh, Default::default()).unwrap();
    let mut gpu = kernel.prepare(cpu.clone()).unwrap();
    for pattern in [SurfaceSamplingPattern::Stratified, SurfaceSamplingPattern::QuasiRandom] {
        for &(count, seed) in requests {
            let request = options(count, seed, pattern);
            let expected = cpu.sample(request).unwrap();
            let label = format!("{name} {pattern:?} count {count} seed {seed}");
            let compact =
                pollster::block_on(gpu.sample_resident(request).unwrap().download()).unwrap();
            assert_identical(&format!("{label} (selection download)"), &compact, &expected);
            let mut resident = gpu.sample_resident(request).unwrap();
            pollster::block_on(resident.wait_retain()).unwrap();
            let full = pollster::block_on(resident.download_resident()).unwrap();
            assert_identical(&format!("{label} (resident channels)"), &full, &expected);
            let mut arrays = GpuSampleArrays::default();
            pollster::block_on(gpu.sample_resident(request).unwrap().download_compact_into(&mut arrays))
                .unwrap();
            assert_compact(&format!("{label} (compact arrays)"), mesh, &arrays, &expected);
        }
    }
}

const REQUESTS: [(usize, u64); 8] = [
    (1, 0),
    (2, 7),
    (63, 42),
    (65, u64::MAX),
    (257, 0x0123_4567_89ab_cdef),
    (4_096, 0),
    (10_007, 3),
    (100_003, 0x9e37_79b9_7f4a_7c15),
];

#[test]
fn gpu_samples_match_cpu_bitwise_on_meshes_with_every_channel() {
    let Some(kernel) = kernel() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let attributed = Mesh::new_with_attributes(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.3, 0.2, -0.0]],
        vec![[0, 1, 2], [1, 3, 2]],
        MeshAttributes {
            normals: Some(vec![
                [0.0, 0.0, 2.0],
                [0.0, -0.0, 4.0],
                [1.0e-30, 0.0, 8.0],
                [-0.0, -0.0, -0.0],
            ]),
            tangents: Some(vec![
                [2.0, 0.0, 0.0, 1.0],
                [4.0, 1.0, 0.0, 1.0],
                [1.0, 3.0, 0.0, -1.0],
                [0.0, 0.0, 0.0, 0.0],
            ]),
            tex_coords_0: Some(vec![[-0.0, 0.0], [1.0, -0.0], [-0.0, 1.0], [0.25, 0.75]]),
            colors_0: Some(vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
                [0.5, 0.5, 0.5, 0.0],
            ]),
        },
        Some(vec![91, 7]),
    )
    .unwrap();
    check(&kernel, "attributed", &attributed, &REQUESTS);

    let extent = f32::MAX * 0.25;
    let huge = Mesh::new_with_attributes(
        vec![[-extent, -extent, 0.0], [extent, -extent, 0.0], [0.0, extent, 0.0]],
        vec![[0, 1, 2]],
        MeshAttributes {
            normals: Some(vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0; 3]]),
            tangents: Some(vec![[1.0, 0.0, 0.0, 1.0], [-1.0, 0.0, 0.0, -1.0], [0.0; 4]]),
            ..Default::default()
        },
        None,
    )
    .unwrap();
    check(&kernel, "huge coordinates", &huge, &REQUESTS[..6]);

    // f32 subnormal coordinates and normals: subnormal widening and narrowing.
    let tiny = 1.0e-40_f32;
    let subnormal = Mesh::new_with_attributes(
        vec![[0.0, 0.0, 0.0], [tiny * 3.0, 0.0, tiny], [0.0, tiny * 5.0, -tiny], [3.0e-39, 2.0e-39, 1.0e-45]],
        vec![[0, 1, 2], [0, 3, 1]],
        MeshAttributes {
            normals: Some(vec![[tiny, 0.0, 0.0], [0.0, tiny, 0.0], [0.0, 0.0, tiny], [1.0e-45, 1.0e-45, 0.0]]),
            ..Default::default()
        },
        None,
    )
    .unwrap();
    check(&kernel, "subnormal coordinates", &subnormal, &REQUESTS[..6]);
}

#[test]
fn gpu_samples_match_cpu_bitwise_on_soups_and_spheres() {
    let Some(kernel) = kernel() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    // Duplicates, a zero-area facet, unequal areas and an unreferenced vertex.
    let soup = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [10.0, 0.0, 0.0],
            [14.0, 0.0, 0.0],
            [10.0, 2.0, 0.0],
            [2.0, 2.0, 2.0],
            [1.0e7, -3.0, 0.5],
        ],
        vec![[0, 1, 2], [3, 4, 5], [0, 1, 2], [2, 1, 0], [0, 1, 1], [1, 3, 6]],
    )
    .unwrap();
    check(&kernel, "soup", &soup, &REQUESTS);
    let sphere = primitives::deformed_sphere(1.0, 160, 96).unwrap();
    check(&kernel, "deformed sphere", &sphere, &REQUESTS);
    let offset_sphere = Mesh::new(
        sphere
            .vertices()
            .iter()
            .map(|&[x, y, z]| [x * 1.0e5 + 3.25e6, y * 1.0e-3 - 7.0, z])
            .collect(),
        sphere.triangles().to_vec(),
    )
    .unwrap();
    check(&kernel, "offset sphere", &offset_sphere, &REQUESTS[..6]);
}

#[test]
fn multi_chunk_group_and_uploaded_outputs_match_cpu() {
    let Some(kernel) = kernel() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = primitives::deformed_sphere(1.0, 64, 48).unwrap();
    let cpu = PreparedSurfaceSampler::new(&mesh, Default::default()).unwrap();
    let mut chunked = kernel.prepare(cpu.clone()).unwrap();
    chunked.limit_chunk_capacity_for_test(1_000);
    assert_eq!(chunked.chunk_capacity(), 1_024);
    // Growing and shrinking requests reuse or replace chunk buffers.
    for count in [5_000, 100, 3_073, 5_000] {
        let request = options(count, count as u64, SurfaceSamplingPattern::Stratified);
        let expected = cpu.sample(request).unwrap();
        let resident = chunked.sample_resident(request).unwrap();
        assert_eq!(resident.chunk_count(), count.div_ceil(1_024));
        let last = resident.chunk(resident.chunk_count() - 1).unwrap();
        assert_eq!(last.first + last.len, count);
        let got = pollster::block_on(resident.download()).unwrap();
        assert_identical(&format!("chunked {count}"), &got, &expected);
        let full = pollster::block_on(chunked.sample_resident(request).unwrap().download_resident())
            .unwrap();
        assert_identical(&format!("chunked resident {count}"), &full, &expected);
    }

    // Several pipelined readback slices (131,072 samples each), then 684
    // chunks of 1,024 samples, one slice each, through the 6-slice ring.
    let request = options(700_001, 5, SurfaceSamplingPattern::Stratified);
    let expected = cpu.sample(request).unwrap();
    let mut whole = kernel.prepare(cpu.clone()).unwrap();
    let got = pollster::block_on(whole.sample_resident(request).unwrap().download()).unwrap();
    assert_identical("pipelined slices", &got, &expected);
    let got = pollster::block_on(chunked.sample_resident(request).unwrap().download()).unwrap();
    assert_identical("pipelined slices across chunks", &got, &expected);

    let request = options(20_000, 11, SurfaceSamplingPattern::QuasiRandom);
    let expected = cpu.sample(request).unwrap();
    let mut members: Vec<GpuPreparedSurfaceSampler> =
        (0..3).map(|_| kernel.prepare(cpu.clone()).unwrap()).collect();
    let group = GpuPreparedSurfaceSampler::sample_resident_group(members.iter_mut(), request)
        .unwrap();
    for (member, resident) in group.into_iter().enumerate() {
        let got = pollster::block_on(resident.download()).unwrap();
        assert_identical(&format!("group member {member}"), &got, &expected);
    }
    // One pipelined readback for every member, mixed with an empty request
    // and a member whose selection was replaced by uploaded CPU samples.
    let mut group = GpuPreparedSurfaceSampler::sample_resident_group(members.iter_mut(), request)
        .unwrap();
    let mut extra = kernel.prepare(cpu.clone()).unwrap();
    let mut empty = kernel.prepare(cpu.clone()).unwrap();
    group.push(extra.upload_cpu_samples_resident(&expected).unwrap());
    group.push(empty.sample_resident(options(0, 1, SurfaceSamplingPattern::Stratified)).unwrap());
    let sets = pollster::block_on(GpuResidentSurfaceSamples::download_group(group)).unwrap();
    assert_eq!(sets.len(), 5);
    for (member, got) in sets[..4].iter().enumerate() {
        assert_identical(&format!("group download {member}"), got, &expected);
    }
    assert!(sets[4].samples.is_empty());

    let mut uploaded = kernel.prepare(cpu.clone()).unwrap();
    let mut resident = uploaded.upload_cpu_samples_resident(&expected).unwrap();
    pollster::block_on(resident.wait_retain()).unwrap();
    let got = pollster::block_on(resident.download()).unwrap();
    assert_identical("uploaded CPU samples", &got, &expected);

    // The one-shot convenience call.
    let one_shot = pollster::block_on(kernel.sample_surface(&mesh, Default::default(), request))
        .unwrap();
    assert_identical("one-shot", &one_shot, &expected);
}

#[test]
fn compact_arrays_match_cpu_across_chunks_groups_and_reuse() {
    let Some(kernel) = kernel() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = primitives::deformed_sphere(1.0, 64, 48).unwrap();
    let cpu = PreparedSurfaceSampler::new(&mesh, Default::default()).unwrap();
    let mut chunked = kernel.prepare(cpu.clone()).unwrap();
    chunked.limit_chunk_capacity_for_test(1_000);
    // One set of arrays reused through growing and shrinking requests, then
    // several readback slices in one chunk and across 684 chunks.
    let mut arrays = GpuSampleArrays::default();
    for count in [5_000, 100, 3_073, 0, 700_001, 5_000] {
        let request = options(count, count as u64, SurfaceSamplingPattern::Stratified);
        let expected = cpu.sample(request).unwrap();
        let resident = chunked.sample_resident(request).unwrap();
        pollster::block_on(resident.download_compact_into(&mut arrays)).unwrap();
        assert_compact(&format!("chunked compact {count}"), &mesh, &arrays, &expected);
    }
    let request = options(700_001, 5, SurfaceSamplingPattern::QuasiRandom);
    let expected = cpu.sample(request).unwrap();
    let mut whole = kernel.prepare(cpu.clone()).unwrap();
    pollster::block_on(whole.sample_resident(request).unwrap().download_compact_into(&mut arrays))
        .unwrap();
    assert_compact("pipelined compact slices", &mesh, &arrays, &expected);

    // A group mixed with uploaded CPU samples (no selection channel) and an
    // empty request, into a vector of arrays that is first too long, then
    // too short.
    let request = options(20_000, 11, SurfaceSamplingPattern::QuasiRandom);
    let expected = cpu.sample(request).unwrap();
    let mut members: Vec<GpuPreparedSurfaceSampler> =
        (0..3).map(|_| kernel.prepare(cpu.clone()).unwrap()).collect();
    let mut extra = kernel.prepare(cpu.clone()).unwrap();
    let mut empty = kernel.prepare(cpu.clone()).unwrap();
    let mut outputs = vec![GpuSampleArrays::default(); 7];
    for round in 0..2 {
        let mut group =
            GpuPreparedSurfaceSampler::sample_resident_group(members.iter_mut(), request).unwrap();
        group.push(extra.upload_cpu_samples_resident(&expected).unwrap());
        group.push(empty.sample_resident(options(0, 1, SurfaceSamplingPattern::Stratified)).unwrap());
        pollster::block_on(GpuResidentSurfaceSamples::download_group_compact_into(
            group,
            &mut outputs,
        ))
        .unwrap();
        assert_eq!(outputs.len(), 5);
        for (member, got) in outputs[..4].iter().enumerate() {
            assert_compact(&format!("round {round} group compact {member}"), &mesh, got, &expected);
        }
        assert!(outputs[4].is_empty());
        outputs.truncate(2);
    }
    // The selection download still works after compact downloads shared
    // the readback ring.
    let got = pollster::block_on(whole.sample_resident(request).unwrap().download()).unwrap();
    assert_identical("selection download after compact", &got, &expected);
}

fn position_bits(positions: &[[f32; 3]]) -> Vec<[u32; 3]> {
    positions.iter().map(|position| position.map(f32::to_bits)).collect()
}

fn cpu_position_bits(set: &SurfaceSampleSet) -> Vec<[u32; 3]> {
    set.samples.iter().map(|sample| sample.position.map(f32::to_bits)).collect()
}

#[test]
fn position_emit_matches_cpu_across_chunks_groups_and_reuse() {
    let Some(kernel) = kernel() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = primitives::deformed_sphere(1.0, 64, 48).unwrap();
    let cpu = PreparedSurfaceSampler::new(&mesh, Default::default()).unwrap();
    let mut chunked = kernel.prepare(cpu.clone()).unwrap();
    chunked.limit_chunk_capacity_for_test(1_000);
    // One vector reused through growing and shrinking requests, across 701
    // chunks of 1,000 samples.
    let mut positions = Vec::new();
    for count in [5_000, 100, 3_073, 0, 700_001, 5_000] {
        for pattern in [SurfaceSamplingPattern::Stratified, SurfaceSamplingPattern::QuasiRandom] {
            let request = options(count, count as u64, pattern);
            let expected = cpu.sample(request).unwrap();
            let resident = chunked.sample_resident(request).unwrap();
            pollster::block_on(resident.download_positions_into(&mut positions)).unwrap();
            assert_eq!(
                position_bits(&positions),
                cpu_position_bits(&expected),
                "chunked positions {count} {pattern:?}"
            );
        }
    }
    // Several position slices of one chunk (a slice holds 131,072 samples),
    // more than the readback ring, the last one partial.
    let request = options(1_000_003, 5, SurfaceSamplingPattern::QuasiRandom);
    let expected = cpu.sample(request).unwrap();
    let mut whole = kernel.prepare(cpu.clone()).unwrap();
    pollster::block_on(whole.sample_resident(request).unwrap().download_positions_into(&mut positions))
        .unwrap();
    assert_eq!(position_bits(&positions), cpu_position_bits(&expected), "pipelined position slices");

    // A group mixed with uploaded CPU samples and an empty request, into a
    // vector of outputs that is first too long, then too short.
    let request = options(20_000, 11, SurfaceSamplingPattern::QuasiRandom);
    let expected = cpu.sample(request).unwrap();
    let mut members: Vec<GpuPreparedSurfaceSampler> =
        (0..3).map(|_| kernel.prepare(cpu.clone()).unwrap()).collect();
    let mut extra = kernel.prepare(cpu.clone()).unwrap();
    let mut empty = kernel.prepare(cpu.clone()).unwrap();
    let mut outputs = vec![vec![[0.0_f32; 3]; 3]; 7];
    for round in 0..2 {
        let mut group =
            GpuPreparedSurfaceSampler::sample_resident_group(members.iter_mut(), request).unwrap();
        group.push(extra.upload_cpu_samples_resident(&expected).unwrap());
        group.push(empty.sample_resident(options(0, 1, SurfaceSamplingPattern::Stratified)).unwrap());
        pollster::block_on(GpuResidentSurfaceSamples::download_group_positions_into(
            group,
            &mut outputs,
        ))
        .unwrap();
        assert_eq!(outputs.len(), 5);
        for (member, got) in outputs[..4].iter().enumerate() {
            assert_eq!(
                position_bits(got),
                cpu_position_bits(&expected),
                "round {round} group positions {member}"
            );
        }
        assert!(outputs[4].is_empty());
        outputs.truncate(2);
    }
    // The compact and selection emits still work after position downloads
    // shared the readback ring.
    let mut arrays = GpuSampleArrays::default();
    pollster::block_on(whole.sample_resident(request).unwrap().download_compact_into(&mut arrays))
        .unwrap();
    assert_compact("compact after positions", &mesh, &arrays, &expected);
    let got = pollster::block_on(whole.sample_resident(request).unwrap().download()).unwrap();
    assert_identical("selection download after positions", &got, &expected);
}

#[test]
fn gpu_requests_keep_the_cpu_error_contract() {
    let Some(kernel) = kernel() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = primitives::cube(2.0).unwrap();
    let cpu = PreparedSurfaceSampler::new(&mesh, Default::default()).unwrap();
    let mut gpu = kernel.prepare(cpu.clone()).unwrap();
    let empty = options(0, 3, SurfaceSamplingPattern::Stratified);
    let got = pollster::block_on(gpu.sample_resident(empty).unwrap().download()).unwrap();
    assert_eq!(got, cpu.sample(empty).unwrap());
    let spaced = SurfaceSamplingOptions {
        minimum_distance: Some(MinimumDistanceOptions::default()),
        ..options(10, 0, SurfaceSamplingPattern::Stratified)
    };
    assert!(matches!(
        gpu.sample_resident(spaced),
        Err(GpuSurfaceSamplingError::Unsupported(_))
    ));

    let flat = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let cpu = PreparedSurfaceSampler::new(&flat, Default::default()).unwrap();
    let mut gpu = kernel.prepare(cpu.clone()).unwrap();
    let request = options(4, 0, SurfaceSamplingPattern::Stratified);
    assert_eq!(cpu.sample(request), Err(SurfaceSamplingError::NoSampleableArea));
    assert!(matches!(
        gpu.sample_resident(request),
        Err(GpuSurfaceSamplingError::Sampling(SurfaceSamplingError::NoSampleableArea))
    ));
    let got = pollster::block_on(gpu.sample_resident(empty).unwrap().download()).unwrap();
    assert_eq!(got, cpu.sample(empty).unwrap());
}

#[test]
fn gpu_results_report_the_cpu_execution_flag() {
    let Some(kernel) = kernel() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = primitives::deformed_sphere(1.0, 24, 16).unwrap();
    let cpu = PreparedSurfaceSampler::new(&mesh, Default::default()).unwrap();
    let mut gpu = kernel.prepare(cpu.clone()).unwrap();
    for execution in [
        SurfaceSamplingExecution::Auto,
        SurfaceSamplingExecution::Sequential,
        SurfaceSamplingExecution::Parallel,
    ] {
        for count in [10, 5_000] {
            let request = SurfaceSamplingOptions {
                count,
                execution,
                ..Default::default()
            };
            let expected = cpu.sample(request).unwrap();
            let label = format!("{execution:?} count {count}");
            let selection =
                pollster::block_on(gpu.sample_resident(request).unwrap().download()).unwrap();
            assert_eq!(selection, expected, "{label} (selection download)");
            let mut resident = gpu.sample_resident(request).unwrap();
            pollster::block_on(resident.wait_retain()).unwrap();
            let full = pollster::block_on(resident.download_resident()).unwrap();
            assert_eq!(full, expected, "{label} (resident channels)");
            let uploaded = gpu.upload_cpu_samples_resident(&expected).unwrap();
            let uploaded = pollster::block_on(uploaded.download_resident()).unwrap();
            assert_eq!(uploaded, expected, "{label} (uploaded)");
        }
    }
}

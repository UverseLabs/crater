#![cfg(feature = "gpu-core")]
//! `GpuPreparedLevelSet` must reproduce `PreparedLevelSet::extract` exactly:
//! bit-identical f32 vertices in the same order, the same triangles, counts,
//! topology report (including the f64 signed volume) and errors. Run also
//! with `CRATER_GPU_LIMITS=webgpu-default`.
use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_level_set::{
    GpuLevelSetError, GpuLevelSetKernels, GpuPreparedLevelSet, GpuResidentLevelSet,
};
use crater::level_set::{
    LevelSetError, LevelSetGrid, LevelSetLimits, LevelSetMesh, LevelSetOptions, PreparedLevelSet,
};
use crater::{Bounds, Vec3};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn kernels() -> Option<GpuLevelSetKernels> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device.level_set_kernels().expect("level-set kernels")),
        Err(error) => {
            eprintln!("skipping GPU level-set test: {error}");
            None
        }
    }
}

fn bounds(min: [f32; 3], max: [f32; 3]) -> Bounds {
    Bounds::new(Vec3::from_array(min), Vec3::from_array(max))
}

fn dense(
    bounds: Bounds,
    dimensions: [u32; 3],
    field: impl Fn(usize, [f64; 3]) -> f64,
) -> PreparedLevelSet {
    let grid = LevelSetGrid::from_dimensions(bounds, dimensions).unwrap();
    let samples: Vec<f64> = (0..grid.sample_count())
        .map(|index| field(index, grid.sample_position(index).unwrap()))
        .collect();
    PreparedLevelSet::from_dense_samples(grid, &samples, LevelSetOptions::default().limits)
        .unwrap()
}

fn sphere(position: [f64; 3], center: [f64; 3], radius_squared: f64) -> f64 {
    let d = [
        position[0] - center[0],
        position[1] - center[1],
        position[2] - center[2],
    ];
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - radius_squared
}

/// Deterministic pseudo-random small integers: many exact-isovalue samples,
/// ambiguous cells, grid-boundary crossings and orientation conflicts.
fn noise(index: usize, levels: u64) -> f64 {
    let mut state = (index as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    state ^= state >> 29;
    state = state.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    state ^= state >> 32;
    (state % levels) as f64 - (levels / 2) as f64
}

fn assert_same(cpu: &LevelSetMesh, gpu: &LevelSetMesh, label: &str) {
    assert_eq!(
        cpu.mesh.vertex_count(),
        gpu.mesh.vertex_count(),
        "{label}: vertex count"
    );
    let bits = |mesh: &LevelSetMesh| -> Vec<[u32; 3]> {
        mesh.mesh
            .vertices()
            .iter()
            .map(|v| v.map(f32::to_bits))
            .collect()
    };
    let (cpu_bits, gpu_bits) = (bits(cpu), bits(gpu));
    if let Some(index) = (0..cpu_bits.len()).find(|&i| cpu_bits[i] != gpu_bits[i]) {
        panic!(
            "{label}: vertex {index} differs: CPU {:?} GPU {:?}",
            cpu.mesh.vertices()[index],
            gpu.mesh.vertices()[index]
        );
    }
    if let Some(index) =
        (0..cpu.mesh.triangle_count()).find(|&i| cpu.mesh.triangles()[i] != gpu.mesh.triangles()[i])
    {
        panic!(
            "{label}: triangle {index} differs: CPU {:?} GPU {:?}",
            cpu.mesh.triangles()[index],
            gpu.mesh.triangles()[index]
        );
    }
    assert_eq!(cpu.mesh.triangle_count(), gpu.mesh.triangle_count(), "{label}");
    assert_eq!(cpu.topology, gpu.topology, "{label}: topology");
    assert_eq!(
        cpu.topology.signed_volume.to_bits(),
        gpu.topology.signed_volume.to_bits(),
        "{label}: volume bits"
    );
    assert_eq!(cpu.metrics.counts, gpu.metrics.counts, "{label}: counts");
    assert_eq!(
        cpu.metrics.source_sampling, gpu.metrics.source_sampling,
        "{label}: sampling"
    );
    assert!(gpu.metrics.reused_prepared_samples);
}

fn extract(
    prepared: &mut GpuPreparedLevelSet,
    options: LevelSetOptions,
) -> Result<LevelSetMesh, GpuLevelSetError> {
    let resident = prepared.extract_resident(options)?;
    pollster::block_on(resident.download())
}

fn check(kernels: &GpuLevelSetKernels, cpu: PreparedLevelSet, isos: &[f64], label: &str) {
    let mut gpu = kernels.prepare(cpu).unwrap();
    for &iso_value in isos {
        let options = LevelSetOptions {
            iso_value,
            ..LevelSetOptions::default()
        };
        let label = format!("{label} iso {iso_value}");
        match (gpu.cpu().extract(options), extract(&mut gpu, options)) {
            (Ok(cpu), Ok(result)) => assert_same(&cpu, &result, &label),
            (Err(cpu), Err(GpuLevelSetError::LevelSet(error))) => assert_eq!(cpu, error, "{label}"),
            (cpu, result) => panic!("{label}: CPU {:?} GPU {:?}", cpu.map(|_| ()), result.map(|_| ())),
        }
    }
}

#[test]
fn spheres_and_ellipsoids_match_the_cpu_exactly() -> TestResult {
    let Some(kernels) = kernels() else {
        return Ok(());
    };
    for cells in [32_u32, 64] {
        let center = [1.0 / 16.0, -1.0 / 32.0, 3.0 / 64.0];
        let sphere_field = dense(bounds([-1.0; 3], [1.0; 3]), [cells + 1; 3], |_, p| {
            sphere(p, center, 25.0 / 64.0)
        });
        check(&kernels, sphere_field, &[0.0, 0.1, -0.2], &format!("sphere {cells}"));
        let ellipsoid = dense(bounds([-1.0; 3], [1.0; 3]), [cells + 1; 3], |_, p| {
            let d = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
            9.0 * d[0] * d[0] + 16.0 * d[1] * d[1] + 25.0 * d[2] * d[2] - 9.0 / 4.0
        });
        check(&kernels, ellipsoid, &[0.0], &format!("ellipsoid {cells}"));
    }
    Ok(())
}

#[test]
fn noisy_anisotropic_fields_with_exact_isovalue_samples_match() -> TestResult {
    let Some(kernels) = kernels() else {
        return Ok(());
    };
    for (dimensions, levels) in [([2, 2, 2], 3), ([5, 17, 9], 3), ([23, 11, 30], 5), ([40, 40, 40], 7)] {
        let field = dense(bounds([-3.0, 0.5, 2.0], [4.0, 1.25, 9.5]), dimensions, |index, _| {
            noise(index, levels)
        });
        check(
            &kernels,
            field,
            &[0.0, 0.5, -1.0, 1.0],
            &format!("noise {dimensions:?}"),
        );
    }
    Ok(())
}

/// Noise slices wider than 65,536 vertices: 64-triangle blocks span more
/// than u16 offsets, so the download falls back to plain indices (and
/// spans several readback chunks).
#[test]
fn wide_noise_blocks_fall_back_to_plain_indices() -> TestResult {
    let Some(kernels) = kernels() else {
        return Ok(());
    };
    let field = dense(bounds([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]), [200, 200, 8], |index, _| {
        noise(index, 3)
    });
    check(&kernels, field, &[0.0, 0.5], "wide noise");
    Ok(())
}

#[test]
fn extreme_magnitudes_scales_and_translations_match() -> TestResult {
    let Some(kernels) = kernels() else {
        return Ok(());
    };
    let center = [0.1, -0.2, 0.05];
    // Tiny, subnormal-ratio, and huge sample magnitudes.
    for scale in [1.0e-300, 1.0e-310, 3.0e-8, 7.0e250] {
        let field = dense(bounds([-1.0; 3], [1.0; 3]), [19, 21, 17], |index, p| {
            let base = sphere(p, center, 0.3);
            if index % 7 == 0 { base * scale * 1.0e-15 } else { base * scale }
        });
        check(&kernels, field, &[0.0], &format!("scale {scale:e}"));
    }
    // Far-translated and small-scale bounds round through f32.
    for (min, max) in [
        ([1.0e6, -2.5e6, 3.0e5], [1.0e6 + 3.0, -2.5e6 + 2.0, 3.0e5 + 5.0]),
        ([1.0e-3, 2.0e-3, -4.0e-3], [1.1e-3, 2.3e-3, -3.9e-3]),
        ([-1.0e30, -1.0e30, -1.0e30], [1.0e30, 1.0e30, 1.0e30]),
    ] {
        let field = dense(bounds(min, max), [24, 18, 20], |index, _| {
            let x = (index % 24) as f64 / 23.0 - 0.4;
            let y = ((index / 24) % 18) as f64 / 17.0 - 0.55;
            let z = (index / (24 * 18)) as f64 / 19.0 - 0.5;
            x * x + 1.5 * y * y + 0.75 * z * z - 0.12
        });
        check(&kernels, field, &[0.0, 0.03], &format!("bounds {min:?}"));
    }
    // An open plane sheet crossing the grid boundary.
    let plane = dense(bounds([-1.0; 3], [1.0; 3]), [12, 9, 15], |_, p| {
        0.3 * p[0] - 0.7 * p[1] + 0.2 * p[2] + 0.05
    });
    check(&kernels, plane, &[0.0, 0.4], "plane");
    Ok(())
}

#[test]
fn errors_and_limits_match_the_cpu() -> TestResult {
    let Some(kernels) = kernels() else {
        return Ok(());
    };
    let field = dense(bounds([-1.0; 3], [1.0; 3]), [17; 3], |_, p| {
        sphere(p, [0.0; 3], 0.4)
    });
    // No surface either side, and a non-finite isovalue.
    check(&kernels, field.clone(), &[-5.0, 5.0], "no surface");
    let mut gpu = kernels.prepare(field)?;
    let invalid = LevelSetOptions {
        iso_value: f64::NAN,
        ..LevelSetOptions::default()
    };
    assert!(matches!(
        extract(&mut gpu, invalid),
        Err(GpuLevelSetError::LevelSet(LevelSetError::InvalidIsoValue))
    ));
    let defaults = LevelSetOptions::default();
    let full = gpu.cpu().extract(defaults)?;
    for limits in [
        LevelSetLimits {
            max_output_vertices: full.mesh.vertex_count() - 1,
            ..defaults.limits
        },
        LevelSetLimits {
            max_output_triangles: full.mesh.triangle_count() - 1,
            ..defaults.limits
        },
        LevelSetLimits {
            max_workspace_bytes: 17 * 17 * 17 * 8 + 4096,
            ..defaults.limits
        },
    ] {
        let options = LevelSetOptions { limits, ..defaults };
        let cpu = gpu.cpu().extract(options).unwrap_err();
        match extract(&mut gpu, options) {
            Err(GpuLevelSetError::LevelSet(error)) => assert_eq!(error, cpu),
            other => panic!("expected {cpu:?}, got {:?}", other.map(|_| ())),
        }
    }
    // The prepared field still extracts exactly afterwards.
    assert_same(&full, &extract(&mut gpu, defaults)?, "after errors");
    Ok(())
}

#[test]
fn growth_reruns_and_groups_match() -> TestResult {
    let Some(kernels) = kernels() else {
        return Ok(());
    };
    // Dense noise overflows the initial surface-sized output capacity.
    let noisy = dense(bounds([0.0; 3], [1.0; 3]), [48; 3], |index, _| noise(index, 4));
    check(&kernels, noisy, &[0.0, 0.0, -1.0], "growth");

    let members: Vec<PreparedLevelSet> = (0..4)
        .map(|member| {
            let shift = member as f64 / 16.0;
            dense(bounds([-1.0; 3], [1.0; 3]), [29 + member as u32; 3], move |_, p| {
                sphere(p, [shift, -shift, 0.0], 0.36)
            })
        })
        .collect();
    let expected: Vec<LevelSetMesh> = members
        .iter()
        .map(|field| field.extract(LevelSetOptions::default()).unwrap())
        .collect();
    let mut gpu: Vec<GpuPreparedLevelSet> = members
        .into_iter()
        .map(|field| kernels.prepare(field).unwrap())
        .collect();
    for _ in 0..2 {
        let residents =
            GpuPreparedLevelSet::extract_resident_group(gpu.iter_mut(), LevelSetOptions::default())?;
        let meshes = pollster::block_on(GpuResidentLevelSet::download_all(residents))?;
        for (index, (cpu, result)) in expected.iter().zip(&meshes).enumerate() {
            assert_same(cpu, result, &format!("group member {index}"));
        }
    }
    Ok(())
}

#[test]
fn large_sphere_matches_and_stays_resident() -> TestResult {
    let Some(kernels) = kernels() else {
        return Ok(());
    };
    let field = dense(bounds([-1.0; 3], [1.0; 3]), [129; 3], |_, p| {
        sphere(p, [1.0 / 16.0, -1.0 / 32.0, 3.0 / 64.0], 25.0 / 64.0)
    });
    let cpu = field.extract(LevelSetOptions::default())?;
    let mut gpu = kernels.prepare(field)?;
    let mut resident = gpu.extract_resident(LevelSetOptions::default())?;
    let counts = pollster::block_on(resident.wait_retain())?;
    assert_eq!(counts, cpu.metrics.counts);
    assert!(resident.vertex_buffer().size() >= counts.output_vertices as u64 * 12);
    assert!(resident.triangle_buffer().size() >= counts.output_triangles as u64 * 12);
    let result = pollster::block_on(resident.download())?;
    assert_same(&cpu, &result, "129 sphere");
    Ok(())
}

/// Groups mixing small members (several per readback chunk), members of
/// many interleaved vertex and triangle slices and a plain-index member, in
/// orders that put each kind last (the member whose signed volume is summed
/// while it downloads), over isovalues that grow and shrink the output
/// between calls (pre-faulted host output of the wrong size).
#[test]
fn mixed_groups_stream_in_interleaved_chunks() -> TestResult {
    let Some(kernels) = kernels() else {
        return Ok(());
    };
    let small = |shift: f64| {
        dense(bounds([-1.0; 3], [1.0; 3]), [17; 3], move |_, p| sphere(p, [shift, 0.0, -shift], 0.3))
    };
    let large = || {
        dense(bounds([-1.0; 3], [1.0; 3]), [129; 3], |_, p| {
            sphere(p, [1.0 / 16.0, -1.0 / 32.0, 3.0 / 64.0], 25.0 / 64.0)
        })
    };
    let plain = || {
        dense(bounds([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]), [200, 200, 8], |index, _| noise(index, 3))
    };
    let groups: [Vec<PreparedLevelSet>; 3] = [
        vec![small(0.0), large(), plain(), small(0.125)],
        vec![small(0.25), small(0.0), plain()],
        vec![plain(), small(0.125), large()],
    ];
    for (group, members) in groups.into_iter().enumerate() {
        let mut gpu: Vec<GpuPreparedLevelSet> = members
            .into_iter()
            .map(|field| kernels.prepare(field).unwrap())
            .collect();
        for iso_value in [0.0, 0.25, -0.125, 0.0] {
            let options = LevelSetOptions {
                iso_value,
                ..LevelSetOptions::default()
            };
            let expected: Vec<LevelSetMesh> = gpu
                .iter()
                .map(|field| field.cpu().extract(options).unwrap())
                .collect();
            let residents = GpuPreparedLevelSet::extract_resident_group(gpu.iter_mut(), options)?;
            let meshes = pollster::block_on(GpuResidentLevelSet::download_all(residents))?;
            assert_eq!(meshes.len(), expected.len());
            for (index, (cpu, result)) in expected.iter().zip(&meshes).enumerate() {
                assert_same(cpu, result, &format!("group {group} iso {iso_value} member {index}"));
            }
        }
    }
    Ok(())
}

#[test]
fn download_group_routes_match_the_cpu() -> TestResult {
    let Some(kernels) = kernels() else {
        return Ok(());
    };
    // 24^3 cells takes the CPU route by default (it is below the cutoff of
    // one thread); the larger fields depend on the host's threads.
    let fields = |dimension: u32| -> Vec<PreparedLevelSet> {
        (0..3)
            .map(|member| {
                let shift = member as f64 / 10.0;
                dense(bounds([-1.0; 3], [1.0; 3]), [dimension + member; 3], move |_, p| {
                    sphere(p, [shift, 0.0, -shift], 0.4)
                })
            })
            .collect()
    };
    for (dimension, routed) in [(25, Some(true)), (73, None)] {
        let members = fields(dimension);
        let expected: Vec<LevelSetMesh> = members
            .iter()
            .map(|field| field.extract(LevelSetOptions::default()).unwrap())
            .collect();
        let mut gpu: Vec<GpuPreparedLevelSet> = members
            .into_iter()
            .map(|field| kernels.prepare(field).unwrap())
            .collect();
        let default_route = !cfg!(all(feature = "screen", not(target_arch = "wasm32")))
            || std::env::var_os("CRATER_LEVEL_SET_HOST_EMIT_MAX_CELLS").is_none();
        if let (true, Some(routed)) = (default_route, routed) {
            assert_eq!(gpu.iter().all(GpuPreparedLevelSet::host_emit_route), routed);
        }
        for route in [true, false] {
            for member in &mut gpu {
                member.set_host_emit_route(route);
            }
            let meshes = pollster::block_on(GpuPreparedLevelSet::extract_download_group(
                gpu.iter_mut(),
                LevelSetOptions::default(),
            ))?;
            assert_eq!(meshes.len(), expected.len());
            for (index, (cpu, result)) in expected.iter().zip(&meshes).enumerate() {
                assert_same(cpu, result, &format!("{dimension} route {route} member {index}"));
            }
        }
    }
    let none: Vec<&mut GpuPreparedLevelSet> = Vec::new();
    assert!(pollster::block_on(GpuPreparedLevelSet::extract_download_group(none, LevelSetOptions::default()))?.is_empty());
    Ok(())
}

/// A group fails with the same error on both gpu-cpu routes: every member's
/// options are validated before any member is extracted (here member 0 has
/// no surface and member 1 exceeds the grid-sample limit).
#[test]
fn download_group_routes_fail_alike() -> TestResult {
    let Some(kernels) = kernels() else {
        return Ok(());
    };
    let members = [
        dense(bounds([-1.0; 3], [1.0; 3]), [9; 3], |_, _| 1.0),
        dense(bounds([-1.0; 3], [1.0; 3]), [11; 3], |_, p| sphere(p, [0.0; 3], 0.25)),
    ];
    let mut gpu: Vec<GpuPreparedLevelSet> = members
        .into_iter()
        .map(|field| kernels.prepare(field).unwrap())
        .collect();
    let options = LevelSetOptions {
        limits: LevelSetLimits {
            max_grid_samples: 1000,
            ..LevelSetLimits::default()
        },
        ..LevelSetOptions::default()
    };
    let expected = gpu[1].cpu().extract(options).unwrap_err();
    for route in [true, false] {
        for member in &mut gpu {
            member.set_host_emit_route(route);
        }
        match pollster::block_on(GpuPreparedLevelSet::extract_download_group(gpu.iter_mut(), options)) {
            Err(GpuLevelSetError::LevelSet(error)) => assert_eq!(error, expected, "route {route}"),
            other => panic!("route {route}: {:?}", other.map(|meshes| meshes.len())),
        }
    }
    Ok(())
}

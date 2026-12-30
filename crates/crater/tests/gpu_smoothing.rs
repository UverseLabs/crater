#![cfg(feature = "gpu-core")]

use std::collections::BTreeSet;

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::{
    Backend, BooleanOperation, BooleanRequest, Engine, Mesh, MeshInstance, MeshSmoothingOptions,
    PreparedMeshSmoothing, SmoothingConstraint, SmoothingMethod, SmoothingWeighting, Vec3,
    primitives,
};

fn options(iterations: u32) -> MeshSmoothingOptions {
    MeshSmoothingOptions {
        iterations,
        method: SmoothingMethod::Laplacian { relaxation: 0.5 },
        weighting: SmoothingWeighting::Uniform,
        boundary: SmoothingConstraint::Free,
        non_manifold: SmoothingConstraint::Free,
        orientation_conflict: SmoothingConstraint::Free,
        degenerate: SmoothingConstraint::Free,
        convergence_threshold: 0.0,
        ..MeshSmoothingOptions::default()
    }
}

// Independent source-index oracle: no production adjacency or smoothing helpers.
fn reference(source: &Mesh, passes: u32) -> Vec<[f64; 3]> {
    let mut neighbors = vec![BTreeSet::new(); source.vertex_count()];
    for &[a, b, c] in source.triangles() {
        for (a, b) in [(a, b), (b, c), (c, a)] {
            if a != b {
                neighbors[a as usize].insert(b as usize);
                neighbors[b as usize].insert(a as usize);
            }
        }
    }
    let mut positions: Vec<_> = source.vertices().iter().map(|p| p.map(f64::from)).collect();
    for _ in 0..passes {
        positions = neighbors
            .iter()
            .enumerate()
            .map(|(vertex, row)| {
                if row.is_empty() {
                    return positions[vertex];
                }
                std::array::from_fn(|axis| {
                    let average =
                        row.iter().map(|&id| positions[id][axis]).sum::<f64>() / row.len() as f64;
                    positions[vertex][axis] + 0.5 * (average - positions[vertex][axis])
                })
            })
            .collect();
    }
    positions
}

fn tolerance(source: &Mesh) -> f64 {
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for p in source.vertices() {
        for axis in 0..3 {
            low[axis] = low[axis].min(f64::from(p[axis]));
            high[axis] = high[axis].max(f64::from(p[axis]));
        }
    }
    (0..3)
        .map(|axis| (high[axis] - low[axis]).powi(2))
        .sum::<f64>()
        .sqrt()
        * 1e-6
}

fn grid() -> Mesh {
    // 289 vertices: dispatches must also handle a partially occupied workgroup.
    let vertices = (0..17)
        .flat_map(|y| (0..17).map(move |x| [x as f32, y as f32, ((x * y) % 7) as f32]))
        .collect();
    let mut faces = Vec::new();
    for y in 0..16 {
        for x in 0..16 {
            let a = y * 17 + x;
            faces.extend([[a, a + 1, a + 17], [a + 1, a + 18, a + 17]]);
        }
    }
    Mesh::new(vertices, faces).unwrap()
}

fn non_manifold_with_isolate() -> Mesh {
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, -2.0, 0.0],
            [0.0, 0.0, 4.0],
            [7.0, -9.0, 3.0],
        ],
        // Three sheets share 0--1; duplicate/reversed facets and repeated indices
        // must not reweight neighbors or introduce a self-neighbor.
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4], [2, 1, 0], [0, 0, 1]],
    )
    .unwrap()
}

fn empty_source() -> Mesh {
    let cube = primitives::cube(1.0).unwrap();
    Engine::default()
        .boolean_instances(
            MeshInstance::new(&cube),
            MeshInstance::translated(&cube, Vec3::new(4.0, 0.0, 0.0)),
            BooleanRequest {
                operation: BooleanOperation::Intersection,
                backend: Backend::Cpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap()
        .mesh
}

/// Positions of `mesh` scrambled across signs, exponents and mantissas
/// (finite, within the uniform smoothing's +/-1e20 domain).
fn scrambled_positions(mesh: &Mesh) -> Vec<[f32; 3]> {
    let mut state = 0x9e37_79b9u32;
    mesh.vertices()
        .iter()
        .map(|p| {
            p.map(|v| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                match state % 4 {
                    0 => v,
                    1 => -v * 3.0,
                    2 => v * f32::from_bits(0x3f80_0000 + (state >> 9)),
                    _ => f32::from_bits((state & 0x8fff_ffff) | 0x0080_0000),
                }
            })
        })
        .collect()
}

/// Large downloads use the compressed format; uploaded positions of every
/// sign, exponent and mantissa come back bit for bit.
#[test]
fn encoded_uniform_download_returns_uploaded_positions() {
    let device = match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => device,
        Err(GpuMeshAssetError::AdapterUnavailable) => return,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    };
    let mesh = primitives::deformed_sphere(1.0, 301, 257).unwrap();
    assert!(mesh.vertex_count() > 1 << 16);
    let mut prepared = pollster::block_on(device.prepare_uniform_smoothing(&mesh)).unwrap();
    let positions = scrambled_positions(&mesh);
    let downloaded = pollster::block_on(
        prepared
            .upload_positions_resident(&positions)
            .unwrap()
            .download(),
    )
    .unwrap();
    assert_eq!(downloaded.len(), positions.len());
    assert!(
        downloaded
            .iter()
            .flatten()
            .zip(positions.iter().flatten())
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    // And a smoothing run from the source still matches the CPU.
    let gpu = pollster::block_on(prepared.smooth_resident(50).unwrap().download()).unwrap();
    let cpu = PreparedMeshSmoothing::new(&mesh)
        .smooth_positions(options(50))
        .unwrap();
    let worst = cpu
        .iter()
        .zip(&gpu)
        .map(|(a, b)| (Vec3::from(*a) - Vec3::from(*b)).length())
        .fold(0.0f32, f32::max);
    assert!(worst < 1.0e-5, "worst {worst}");
}

/// One-submission groups equal each member smoothed alone, bit for bit, for
/// members of different sizes and topology, and keep every result resident.
#[test]
fn resident_smoothing_group_equals_single_members() {
    let device = match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => device,
        Err(GpuMeshAssetError::AdapterUnavailable) => return,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    };
    let meshes = [grid(), non_manifold_with_isolate(), grid()];
    let mut prepared: Vec<_> = meshes
        .iter()
        .map(|mesh| pollster::block_on(device.prepare_uniform_smoothing(mesh)).unwrap())
        .collect();
    for passes in [0, 1, 7, 50] {
        let singles: Vec<_> = prepared
            .iter_mut()
            .map(|member| {
                pollster::block_on(member.smooth_resident(passes).unwrap().download()).unwrap()
            })
            .collect();
        let mut group = crater::GpuPreparedUniformSmoothing::smooth_resident_group(
            prepared.iter_mut(),
            passes,
        )
        .unwrap();
        assert!(
            group.buffer(0).is_err(),
            "unwaited outputs must not be exposed"
        );
        pollster::block_on(group.wait_retain()).unwrap();
        assert_eq!(group.len(), meshes.len());
        assert!(group.buffer(meshes.len()).is_err());
        let outputs = pollster::block_on(group.download_all()).unwrap();
        for (output, single) in outputs.iter().zip(&singles) {
            assert_eq!(output.len(), single.len());
            assert!(
                output
                    .iter()
                    .flatten()
                    .zip(single.iter().flatten())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }
    assert!(
        crater::GpuPreparedUniformSmoothing::smooth_resident_group(std::iter::empty(), 1)
            .is_err()
    );
}

#[test]
fn resident_uniform_smoothing_matches_cpu_and_source_oracle_without_chaining() {
    // One test/device keeps this suite's GPU submissions serial.
    let device = match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => device,
        Err(GpuMeshAssetError::AdapterUnavailable) => {
            eprintln!("skipped because no WebGPU adapter is available");
            return;
        }
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    };
    eprintln!("GPU smoothing adapter: {}", device.adapter_name());
    pollster::block_on(async {
        let empty = empty_source();
        assert_eq!(empty.vertex_count(), 0);
        assert!(device.prepare_uniform_smoothing(&empty).await.is_err());
        let outside_domain = Mesh::new(vec![[1e21, 0.0, 0.0]], vec![[0, 0, 0]]).unwrap();
        assert!(
            device
                .prepare_uniform_smoothing(&outside_domain)
                .await
                .is_err()
        );

        let fixtures = [
            ("cube", primitives::cube(1.0).unwrap()),
            ("open-grid", grid()),
            ("non-manifold-and-isolated", non_manifold_with_isolate()),
            (
                "zero-neighbor-buffer",
                Mesh::new(vec![[1.0, -2.0, 3.0], [4.0, 5.0, 6.0]], vec![[0, 0, 0]]).unwrap(),
            ),
        ];
        for (name, source) in fixtures {
            let cpu = PreparedMeshSmoothing::new(&source);
            let mut prepared = device.prepare_uniform_smoothing(&source).await.unwrap();
            assert!(prepared.smooth_resident(51).is_err(), "{name}");
            assert!(prepared.smooth_resident(u32::MAX).is_err(), "{name}");
            let bound = tolerance(&source);
            assert!(prepared.upload_positions_resident(&[]).is_err());
            let mut invalid_upload = source.vertices().to_vec();
            invalid_upload[0][0] = f32::NAN;
            assert!(prepared.upload_positions_resident(&invalid_upload).is_err());
            let mut first_one_pass = None;
            // Deliberately revisit one pass after fifty: repeated calls start at
            // original source, not the previous resident result.
            for passes in [0, 1, 3, 10, 50, 1, 0] {
                let expected_cpu = cpu.smooth_positions(options(passes)).unwrap();
                let uploaded = prepared
                    .upload_positions_resident(&expected_cpu)
                    .unwrap()
                    .download()
                    .await
                    .unwrap();
                assert_eq!(
                    uploaded
                        .iter()
                        .map(|p| p.map(f32::to_bits))
                        .collect::<Vec<_>>(),
                    expected_cpu
                        .iter()
                        .map(|p| p.map(f32::to_bits))
                        .collect::<Vec<_>>()
                );
                let oracle = reference(&source, passes);
                let mut resident = prepared.smooth_resident(passes).unwrap();
                assert!(resident.buffer().is_err());
                resident.wait_retain().await.unwrap();
                resident.wait_retain().await.unwrap();
                assert!(resident.buffer().is_ok());
                let actual = resident.download().await.unwrap();
                // Direct download must fence the pending compute itself and
                // safely reuse staging left by the previous download.
                let direct = prepared
                    .smooth_resident(passes)
                    .unwrap()
                    .download()
                    .await
                    .unwrap();
                assert_eq!(
                    actual
                        .iter()
                        .map(|p| p.map(f32::to_bits))
                        .collect::<Vec<_>>(),
                    direct
                        .iter()
                        .map(|p| p.map(f32::to_bits))
                        .collect::<Vec<_>>()
                );
                assert_eq!(actual.len(), source.vertex_count());
                for (vertex, p) in actual.iter().enumerate() {
                    for (axis, &coordinate) in p.iter().enumerate() {
                        assert!(
                            coordinate.is_finite(),
                            "{name}, pass {passes}, vertex {vertex}"
                        );
                        let error = (f64::from(coordinate) - oracle[vertex][axis]).abs();
                        assert!(
                            error <= bound,
                            "{name}, pass {passes}, vertex {vertex}, axis {axis}: oracle error {error} > {bound}"
                        );
                        let cpu_error =
                            (f64::from(coordinate) - f64::from(expected_cpu[vertex][axis])).abs();
                        assert!(
                            cpu_error <= 2.0 * bound,
                            "{name}, pass {passes}, vertex {vertex}, axis {axis}: CPU discrepancy {cpu_error}"
                        );
                        if passes == 0
                            || (name == "non-manifold-and-isolated" && vertex == 5)
                            || name == "zero-neighbor-buffer"
                        {
                            assert_eq!(
                                coordinate.to_bits(),
                                source.vertices()[vertex][axis].to_bits()
                            );
                        }
                    }
                }
                if passes == 1 {
                    let bits: Vec<_> = actual.iter().map(|p| p.map(f32::to_bits)).collect();
                    if let Some(first) = &first_one_pass {
                        assert_eq!(&bits, first, "{name}: prepared calls chained or changed");
                    } else {
                        first_one_pass = Some(bits);
                    }
                }
            }
        }
    });
}

#[test]
#[ignore = "manual serial GPU/CPU smoothing screen, not certified competitor evidence"]
fn resident_uniform_smoothing_performance_screen() {
    use std::time::Instant;
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()
        .expect("run this screen alone with a fresh global pool");
    let device = pollster::block_on(GpuMeshDevice::request()).expect("actual GPU required");
    pollster::block_on(async {
        for (name, segments, rings) in [
            ("small", 32, 16),
            ("medium", 160, 96),
            ("huge", 512, 512),
            ("giant", 1152, 1152),
        ] {
            let source = primitives::deformed_sphere(1.0, segments, rings).unwrap();
            let cpu = PreparedMeshSmoothing::new(&source);
            let mut gpu = device.prepare_uniform_smoothing(&source).await.unwrap();
            for passes in [1, 50] {
                let expected = cpu.smooth_positions(options(passes)).unwrap();
                let bound = tolerance(&source) * 2.0;
                let mut cpu_ms = Vec::new();
                let mut gpu_ms = Vec::new();
                for sample in 0..13 {
                    let start = Instant::now();
                    let actual_cpu = cpu.smooth_positions(options(passes)).unwrap();
                    let elapsed_cpu = start.elapsed().as_secs_f64() * 1000.0;
                    let start = Instant::now();
                    let mut resident = gpu.smooth_resident(passes).unwrap();
                    resident.wait_retain().await.unwrap();
                    let elapsed_gpu = start.elapsed().as_secs_f64() * 1000.0;
                    // Full validation/readback excluded from the resident timer.
                    let actual_gpu = resident.download().await.unwrap();
                    assert_eq!(actual_cpu, expected);
                    for (a, b) in actual_gpu.iter().zip(&expected) {
                        for axis in 0..3 {
                            assert!((f64::from(a[axis]) - f64::from(b[axis])).abs() <= bound);
                        }
                    }
                    if sample >= 2 {
                        cpu_ms.push(elapsed_cpu);
                        gpu_ms.push(elapsed_gpu);
                    }
                }
                cpu_ms.sort_by(f64::total_cmp);
                gpu_ms.sort_by(f64::total_cmp);
                eprintln!(
                    "{name} passes={passes} CPU median/p95={:.4}/{:.4} GPU-resident median/p95={:.4}/{:.4} speedup={:.2}x",
                    cpu_ms[5],
                    cpu_ms[10],
                    gpu_ms[5],
                    gpu_ms[10],
                    cpu_ms[5] / gpu_ms[5]
                );
            }
        }
    });
}

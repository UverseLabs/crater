#![cfg(feature = "gpu-core")]
use crater::convex::{
    ConvexHullOptions, DuplicatePointPolicy, NonFinitePointPolicy, convex_hull_3d,
};
use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_convex::{GpuConvexHullError, GpuHullOutput, GpuResidentHullBuilder};

#[test]
fn whole_cloud_retains_original_placement_errors_and_provenance() {
    pollster::block_on(async {
        let device = match GpuMeshDevice::request().await {
            Ok(device) => device,
            Err(GpuMeshAssetError::AdapterUnavailable) => return,
            Err(error) => panic!("{error}"),
        };
        let original = GpuResidentHullBuilder::new(&device).unwrap();
        let complete = original.complete_resident();
        let options = ConvexHullOptions::default();
        let mut points = Vec::new();
        for x in [-1.0, 1.0] {
            for y in [-1.0, 1.0] {
                for z in [-1.0, 1.0] {
                    points.push([x, y, z]);
                }
            }
        }
        points.extend((0..16_384).map(|i| [i as f32 / 32_768.0, 0.125, -0.375]));
        let reference = convex_hull_3d(&points, options).unwrap();
        let GpuHullOutput::Host(old) = original.hull_3d(&points, options).await.unwrap() else {
            panic!("large inputs retain the original host placement")
        };
        assert_eq!(old, reference);
        let GpuHullOutput::Resident(first) = complete.hull_3d(&points, options).await.unwrap()
        else {
            panic!("the cube with distinct interior points qualifies")
        };
        assert_eq!(first.input_count(), points.len());
        assert_eq!(first.buffer().size(), 4 * (8 + 27 * points.len() as u64));
        points.reverse();
        let reordered = convex_hull_3d(&points, options).unwrap();
        let GpuHullOutput::Resident(second) = complete.hull_3d(&points, options).await.unwrap()
        else {
            panic!("source-order permutation qualifies")
        };
        assert_eq!(second.materialize().await.unwrap(), reordered);
        assert_eq!(first.materialize().await.unwrap(), reference);

        // Mixed policy errors must retain the original variant and source ID.
        points.push(points[0]);
        points.push([f32::NAN, 0.0, 0.0]);
        for non_finite in [NonFinitePointPolicy::Reject, NonFinitePointPolicy::Ignore] {
            for duplicates in [
                DuplicatePointPolicy::Reject,
                DuplicatePointPolicy::MergeKeepFirst,
            ] {
                let opts = ConvexHullOptions {
                    non_finite,
                    duplicates,
                };
                let want = convex_hull_3d(&points, opts);
                for got in [
                    original.hull_3d(&points, opts).await,
                    complete.hull_3d(&points, opts).await,
                ] {
                    match (&want, got) {
                        (Ok(expected), Ok(GpuHullOutput::Host(actual))) => {
                            assert_eq!(expected, &actual)
                        }
                        (Err(expected), Err(GpuConvexHullError::Hull(actual))) => {
                            assert_eq!(expected, &actual)
                        }
                        _ => panic!("input policy outcome differed"),
                    }
                }
            }
        }

        let planar: Vec<_> = (0..16_400)
            .map(|i| [(i % 128) as f32, (i / 128) as f32, -0.0])
            .collect();
        let GpuHullOutput::Host(actual) = complete.hull_3d(&planar, options).await.unwrap() else {
            panic!("the exact seed declines affine dimension two")
        };
        assert_eq!(actual, convex_hull_3d(&planar, options).unwrap());
    });
}

#[test]
fn downstream_gpu_pass_reads_owned_hulls_after_builder_drop() {
    use crater::gpu_convex::GpuResidentConvexHull;
    use std::num::NonZeroU64;
    use wgpu::BufferUsages as Usage;

    fn read_header(hull: &GpuResidentConvexHull) -> [u32; 6] {
        let device = hull.device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("read complete hull topology and first source ID"),
            source: wgpu::ShaderSource::Wgsl(
                r#"
                @group(0) @binding(0) var<storage, read> hull: array<u32>;
                @group(0) @binding(1) var<storage, read_write> result: array<u32>;
                @compute @workgroup_size(1) fn inspect() {
                    result[0] = hull[0];
                    result[1] = hull[1];
                    result[2] = hull[2];
                    result[3] = hull[3];
                    result[4] = hull[4] - hull[3] * 2u;
                    result[5] = hull[11];
                }
            "#
                .into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("inspect"),
            compilation_options: Default::default(),
            cache: None,
        });
        let make_buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 24,
                usage,
                mapped_at_creation: false,
            })
        };
        let output = make_buffer(Usage::STORAGE | Usage::COPY_SRC);
        let staging = make_buffer(Usage::COPY_DST | Usage::MAP_READ);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: hull.buffer(),
                        offset: 0,
                        size: NonZeroU64::new(48),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, 24);
        hull.queue().submit([encoder.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |outcome| {
            tx.send(outcome).unwrap()
        });
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        let view = slice.get_mapped_range().unwrap();
        let result = bytemuck::cast_slice::<u8, u32>(&view).try_into().unwrap();
        drop(view);
        staging.unmap();
        result
    }

    pollster::block_on(async {
        let device = match GpuMeshDevice::request().await {
            Ok(device) => device,
            Err(GpuMeshAssetError::AdapterUnavailable) => return,
            Err(error) => panic!("{error}"),
        };
        let builder = GpuResidentHullBuilder::new(&device)
            .unwrap()
            .into_complete_resident();
        let mut points = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [0., 0., 0.]];
        let GpuHullOutput::Resident(first) =
            builder.hull_3d(&points, Default::default()).await.unwrap()
        else {
            panic!("distinct tetrahedron qualifies");
        };
        points.reverse();
        let GpuHullOutput::Resident(second) =
            builder.hull_3d(&points, Default::default()).await.unwrap()
        else {
            panic!("reversed tetrahedron qualifies");
        };
        drop(builder);
        drop(device);
        assert_eq!(read_header(&first), [1, 4, 4, 4, 4, 3]);
        assert_eq!(read_header(&second), [1, 4, 4, 4, 4, 0]);
    });
}

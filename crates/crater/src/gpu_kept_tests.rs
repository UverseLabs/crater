//! See [`crate::gpu_kept`].

use crate::gpu_asset::GpuMeshDevice;

#[test]
fn a_second_call_builds_nothing() {
    let Ok(device) = pollster::block_on(GpuMeshDevice::request()) else {
        return;
    };
    let _first = device.level_set_kernels().unwrap();
    let after_one = device.raw_device().counts();
    let _second = device.level_set_kernels().unwrap();
    assert_eq!(device.raw_device().counts(), after_one);
}

#[test]
fn different_constants_are_different_pipelines() {
    let made = || pollster::block_on(GpuMeshDevice::request());
    // Two devices, because one must not get what belongs to the other.
    let (Ok(one), Ok(two)) = (made(), made()) else {
        return;
    };
    for raw in [one.raw_device(), two.raw_device()] {
        let module = raw.kept_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                "override SIZE: u32 = 1u; @group(0) @binding(0) var<storage, read_write> to: u32;
                @compute @workgroup_size(1) fn go() { to = SIZE; }"
                    .into(),
            ),
        });
        let pipeline = |size: f64| {
            raw.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: Some("go"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("SIZE", size)],
                    ..Default::default()
                },
                cache: None,
            })
        };
        assert_eq!(pipeline(2.0), pipeline(2.0));
        assert_ne!(pipeline(2.0), pipeline(3.0));
    }
}

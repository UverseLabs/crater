//! Copies from and to the buffers of another program, once for each graphics
//! system. The other program is played by a queue of its own.
#![cfg(any(
    all(feature = "metal", target_os = "macos"),
    all(feature = "dx12", windows),
    all(feature = "vulkan", any(windows, target_os = "linux"))
))]
use std::time::{Duration, Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_share::{SharedBuffer, SharedEvent};

#[cfg(all(feature = "dx12", windows))]
#[path = "gpu_share_support/dx12.rs"]
mod other;
// One of the two at a time: `--no-default-features --features vulkan`.
#[cfg(all(
    feature = "vulkan",
    not(all(feature = "dx12", windows)),
    any(windows, target_os = "linux")
))]
#[path = "gpu_share_support/vulkan.rs"]
mod other;
#[cfg(all(feature = "metal", target_os = "macos"))]
#[path = "gpu_share_support/metal.rs"]
mod other;
use other::Other;

fn start() -> Option<(Other, GpuMeshDevice)> {
    let other = Other::new()?;
    let device = unsafe { GpuMeshDevice::request_shared(other.shared()) };
    Some((other, pollster::block_on(device).unwrap()))
}

fn read(device: &GpuMeshDevice, buffer: &wgpu::Buffer) -> Vec<u32> {
    let (d, q) = (device.preview_device(), device.preview_queue());
    let to = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = d.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &to, 0, buffer.size());
    q.submit([encoder.finish()]);
    to.map_async(wgpu::MapMode::Read, .., |done| done.unwrap());
    d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = to.get_mapped_range(..).unwrap();
    bytemuck::pod_collect_to_vec(&bytes)
}

const COUNT: usize = 1 << 20;

#[test]
fn the_gpu_waits_for_the_other_program() {
    let Some((other, device)) = start() else {
        return;
    };
    let event = other.event();
    let source = other.buffer(COUNT + 3);
    source.words().fill(7);
    for round in 1..=5_u32 {
        let stage = device.shared_stage(COUNT as u64 * 4).unwrap();
        let from = SharedBuffer {
            raw: source.raw(),
            offset: 12,
        };
        let moment = SharedEvent {
            raw: event.raw(),
            value: u64::from(round),
        };
        let start = Instant::now();
        unsafe {
            device
                .copy_shared_in(&[(&stage, from)], Some(moment))
                .unwrap()
        };
        assert!(
            start.elapsed() < Duration::from_millis(40),
            "it blocked the caller"
        );
        // The data arrives only now.
        std::thread::sleep(Duration::from_millis(80));
        for (i, word) in source.words().iter_mut().enumerate() {
            *word = i as u32 * 3 + round;
        }
        event.signal(u64::from(round));
        let found = read(&device, stage.buffer());
        assert!(
            found
                .iter()
                .enumerate()
                .all(|(i, &v)| v == (i as u32 + 3) * 3 + round),
            "round {round}"
        );
    }
}

#[test]
fn the_other_program_waits_for_crater() {
    let Some((other, device)) = start() else {
        return;
    };
    let event = other.event();
    let (target, seen) = (other.buffer(COUNT + 2), other.buffer(COUNT + 2));
    // Others use Crater's queue at the same time.
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        for _ in 0..3 {
            scope.spawn(|| {
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    let stage = device.shared_stage(4096).unwrap();
                    device
                        .preview_queue()
                        .write_buffer(stage.buffer(), 0, &[1; 4096]);
                    device.preview_queue().submit([]);
                }
            });
        }
        for round in 1..=100_u32 {
            let value = u64::from(round);
            // The other program is ready first.
            let copy = other.copy_after(&event, value, &target, &seen);
            let stage = device.shared_stage(COUNT as u64 * 4).unwrap();
            let data: Vec<u32> = (0..COUNT as u32).map(|i| i ^ round).collect();
            device
                .preview_queue()
                .write_buffer(stage.buffer(), 0, bytemuck::cast_slice(&data));
            device.preview_queue().submit([]);
            let to = SharedBuffer {
                raw: target.raw(),
                offset: 4,
            };
            let moment = SharedEvent {
                raw: event.raw(),
                value,
            };
            unsafe {
                device
                    .copy_shared_out(&[(&stage, to)], None, Some(moment))
                    .unwrap()
            };
            drop(stage);
            copy.wait();
            let found = seen.words();
            assert_eq!((found[0], found[COUNT + 1]), (0, 0));
            assert!(found[1..=COUNT] == data[..], "round {round}");
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
    });
    // Without an event the call waits.
    let stage = device.shared_stage(16).unwrap();
    device
        .preview_queue()
        .write_buffer(stage.buffer(), 0, &[9; 16]);
    device.preview_queue().submit([]);
    let to = SharedBuffer {
        raw: target.raw(),
        offset: 0,
    };
    unsafe { device.copy_shared_out(&[(&stage, to)], None, None).unwrap() };
    assert_eq!(target.words()[..4], [0x0909_0909; 4]);
}

#[test]
fn wrong_buffers_are_errors() {
    let Some((other, device)) = start() else {
        return;
    };
    let small = other.buffer(4);
    let stage = device.shared_stage(16).unwrap();
    let text = |raw, offset| {
        let place = SharedBuffer { raw, offset };
        unsafe { device.copy_shared_in(&[(&stage, place)], None) }
            .unwrap_err()
            .to_string()
    };
    assert!(text(small.raw(), 4).contains("too small"));
    assert!(text(small.raw(), u64::MAX - 3).contains("too small"));
    assert!(text(small.raw(), 2).contains("multiple of 4"));
    assert!(text(std::ptr::null_mut(), 0).contains("null"));
    let null = SharedEvent {
        raw: std::ptr::null_mut(),
        value: 1,
    };
    let place = SharedBuffer {
        raw: small.raw(),
        offset: 0,
    };
    assert!(unsafe { device.copy_shared_in(&[(&stage, place)], Some(null)) }.is_err());
    assert!(device.shared_stage(0).is_err() && device.shared_stage(6).is_err());
    assert!(other.wrong_device().is_none_or(|device| {
        let found = pollster::block_on(unsafe { GpuMeshDevice::request_shared(device) });
        found.is_err()
    }));
}

#[cfg(all(
    feature = "vulkan",
    not(all(feature = "dx12", windows)),
    any(windows, target_os = "linux")
))]
#[test]
fn every_kind_of_vulkan_device() {
    use other::Style::{AllQueues, Collections, Old, Plain, Single};
    for style in [Plain, Collections, Single, AllQueues, Old] {
        let Some(other) = Other::with(style) else {
            continue;
        };
        println!(
            "{style:?} on {}, queue families {:?}",
            other.name(),
            other.families
        );
        // Again and again, because the queue is free after each.
        for round in 1..4 {
            let device = unsafe { GpuMeshDevice::request_shared(other.shared()) };
            let device = pollster::block_on(device).unwrap();
            let (from, to, event) = (other.buffer(300), other.buffer(300), other.event());
            from.words()
                .iter_mut()
                .enumerate()
                .for_each(|(i, w)| *w = i as u32 * round);
            let stage = device.shared_stage(1200).unwrap();
            let place = |raw| SharedBuffer { raw, offset: 0 };
            let done = SharedEvent {
                raw: event.raw(),
                value: 1,
            };
            unsafe {
                device
                    .copy_shared_in(&[(&stage, place(from.raw()))], None)
                    .unwrap();
                device
                    .copy_shared_out(&[(&stage, place(to.raw()))], None, Some(done))
                    .unwrap();
            }
            let seen = other.buffer(300);
            other.copy_after(&event, 1, &to, &seen).wait();
            assert_eq!(from.words(), seen.words(), "{style:?}");
        }
    }
}

//! In DirectX 12, a process has one device for each graphics card, and all of
//! its queues can use its buffers.
use std::ffi::c_void;
use std::mem::ManuallyDrop;

use wgpu::hal::api::Dx12;
use windows::Win32::Foundation::CloseHandle;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::{Error, Interface};

use super::{GpuMeshDevice, Raw, Result, SharedCopy, SharedEvent, Way, failed};

pub(super) struct Buffer(ID3D12Resource);

// SAFETY: Resources, queues and fences of DirectX 12 work from every thread.
unsafe impl Send for Buffer {}
// SAFETY: As above.
unsafe impl Sync for Buffer {}

/// What has to live until the GPU is done.
struct Busy {
    _allocator: ID3D12CommandAllocator,
    _list: ID3D12GraphicsCommandList,
    _buffers: Vec<ID3D12Resource>,
    _events: Vec<ID3D12Fence>,
}

// SAFETY: Nobody uses the list any more, it is only dropped.
unsafe impl Send for Busy {}

fn wrong(error: Error) -> crate::gpu_asset::GpuMeshAssetError {
    failed(format!("DirectX 12: {}", error.message()))
}

/// The object behind a pointer, held.
unsafe fn held<T: Interface>(raw: *mut c_void, what: &str) -> Result<T> {
    // SAFETY: The caller promises that it is an object of DirectX.
    let own = unsafe { windows::core::IUnknown::from_raw_borrowed(&raw) };
    own.and_then(|own| own.cast().ok())
        .ok_or_else(|| failed(format!("{what} is not of DirectX 12")))
}

pub(super) unsafe fn is_on(adapter: &wgpu::Adapter, raw: *mut c_void) -> bool {
    // SAFETY: The caller promises that it is a device, and nothing destroys it.
    unsafe {
        let own = adapter.as_hal::<Dx12>();
        let own = own.and_then(|own| own.raw_adapter().GetDesc2().ok());
        let other = held::<ID3D12Device>(raw, "the device").ok();
        own.zip(other)
            .is_some_and(|(own, other)| own.AdapterLuid == other.GetAdapterLuid())
    }
}

fn same(a: &impl Interface, b: &impl Interface) -> bool {
    let known = |own: Option<windows::core::IUnknown>| own.map(|own| own.as_raw());
    known(a.cast().ok()) == known(b.cast().ok())
}

pub(super) unsafe fn check(own: &wgpu::Device, raw: *mut c_void) -> Result<()> {
    // SAFETY: The caller promises that it is a device, and nothing destroys it.
    let (own, other) = unsafe {
        (
            own.as_hal::<Dx12>(),
            held::<ID3D12Device>(raw, "the device")?,
        )
    };
    match own {
        Some(own) if same(own.raw_device(), &other) => Ok(()),
        _ => Err(failed(
            "the other program has a DirectX 12 device of its own, which cannot share buffers \
             with Crater",
        )),
    }
}

/// `None` when the device does not use DirectX 12.
pub(super) fn stage(
    device: &GpuMeshDevice,
    descriptor: &wgpu::BufferDescriptor,
) -> Option<Result<(wgpu::Buffer, Buffer)>> {
    // SAFETY: Nothing here destroys the device.
    let own = unsafe { device.raw_device().as_hal::<Dx12>() }?;
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let shape = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: descriptor.size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut raw: Option<ID3D12Resource> = None;
    // SAFETY: The description is that of a usual buffer.
    let made = unsafe {
        own.raw_device().CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &shape,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut raw,
        )
    };
    if let Err(error) = made {
        return Some(Err(wrong(error)));
    }
    let raw = raw?;
    // SAFETY: The buffer is of this device, new, and of the size that the
    // descriptor says. It allows every use that the descriptor has.
    let buffer = unsafe {
        let hal = wgpu::hal::dx12::Device::buffer_from_raw(raw.clone(), descriptor.size);
        device
            .raw_device()
            .create_buffer_from_hal::<Dx12>(hal, descriptor)
    };
    Some(Ok((buffer, Buffer(raw))))
}

pub(super) unsafe fn copy(
    device: &GpuMeshDevice,
    copies: &[SharedCopy],
    way: Way,
    wait: Option<SharedEvent>,
    signal: Option<SharedEvent>,
) -> Result<()> {
    // SAFETY: Nothing here destroys them.
    let (own, queue) = unsafe {
        (
            device.raw_device().as_hal::<Dx12>(),
            device.raw_queue().as_hal::<Dx12>(),
        )
    };
    let (Some(own), Some(queue)) = (own, queue) else {
        return Err(failed("the device does not use DirectX 12"));
    };
    let (own, queue) = (own.raw_device(), queue.as_raw());
    let is_here = |other: &ID3D12DeviceChild| {
        let mut found: Option<ID3D12Device> = None;
        // SAFETY: It only asks for the device.
        let _ = unsafe { other.GetDevice(&mut found) };
        found.is_some_and(|found| same(&found, own))
    };
    let event = |from: Option<SharedEvent>| -> Result<Option<(ID3D12Fence, u64)>> {
        let Some(from) = from else { return Ok(None) };
        // SAFETY: The caller promises that it is a fence.
        let fence: ID3D12Fence = unsafe { held(from.raw, "a shared event") }?;
        if !is_here(&fence.cast().map_err(wrong)?) {
            return Err(failed("a shared event is of another device"));
        }
        Ok(Some((fence, from.value)))
    };
    let (wait, signal) = (event(wait)?, event(signal)?);
    let mut buffers = Vec::new();
    for (stage, other) in copies {
        // SAFETY: The caller promises that it is a buffer.
        let raw: ID3D12Resource = unsafe { held(other.raw, "a shared buffer") }?;
        if !is_here(&raw.cast().map_err(wrong)?) {
            return Err(failed("a shared buffer is of another device"));
        }
        // SAFETY: Both only ask.
        let (shape, heap) = unsafe {
            let mut heap = D3D12_HEAP_PROPERTIES::default();
            let _ = raw.GetHeapProperties(Some(&mut heap), None);
            (raw.GetDesc(), heap.Type)
        };
        if shape.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
            return Err(failed("a shared buffer is a texture"));
        }
        let end = other.offset.checked_add(stage.bytes);
        if end.is_none_or(|end| end > shape.Width) {
            return Err(failed("a shared buffer is too small"));
        }
        let never = match way {
            Way::In => D3D12_HEAP_TYPE_READBACK,
            Way::Out => D3D12_HEAP_TYPE_UPLOAD,
        };
        if heap == never {
            return Err(failed(
                "a shared buffer is in memory that the GPU cannot use this way",
            ));
        }
        buffers.push(raw);
    }
    // SAFETY: All are objects of this device. `Busy` holds them until the GPU
    // is done. Buffers need no transitions from and to the common state.
    unsafe {
        let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let allocator: ID3D12CommandAllocator = own.CreateCommandAllocator(kind).map_err(wrong)?;
        let list: ID3D12GraphicsCommandList = own
            .CreateCommandList(0, kind, &allocator, None)
            .map_err(wrong)?;
        // What shaders wrote before is there.
        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: ManuallyDrop::new(None),
                }),
            },
        }]);
        for (i, (stage, place)) in copies.iter().enumerate() {
            let Raw::Dx12(Buffer(stage_raw)) = &stage.raw else {
                continue;
            };
            let other = &buffers[i];
            match way {
                Way::In => {
                    list.CopyBufferRegion(stage_raw, 0, other, place.offset, stage.bytes);
                }
                Way::Out => {
                    list.CopyBufferRegion(other, place.offset, stage_raw, 0, stage.bytes);
                }
            }
        }
        list.Close().map_err(wrong)?;
        if let Some((fence, value)) = &wait {
            queue.Wait(fence, *value).map_err(wrong)?;
        }
        queue.ExecuteCommandLists(&[Some(list.cast().map_err(wrong)?)]);
        let events = [&wait, &signal].into_iter().flatten();
        let mut events: Vec<_> = events.map(|(fence, _)| fence.clone()).collect();
        let mut result = Ok(());
        if let Some((fence, value)) = &signal {
            result = queue.Signal(fence, *value).map_err(wrong);
        } else if way == Way::Out {
            let done: ID3D12Fence = own.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(wrong)?;
            result = queue.Signal(&done, 1).map_err(wrong).and_then(|()| {
                let handle = CreateEventW(None, false, false, None).map_err(wrong)?;
                let set = done.SetEventOnCompletion(1, handle).map_err(wrong);
                if set.is_ok() {
                    WaitForSingleObject(handle, INFINITE);
                }
                let _ = CloseHandle(handle);
                set
            });
            events.push(done);
        }
        let stages = copies.iter().filter_map(|(stage, _)| match &stage.raw {
            Raw::Dx12(Buffer(raw)) => Some(raw.clone()),
            _ => None,
        });
        buffers.extend(stages);
        let busy = Busy {
            _allocator: allocator,
            _list: list,
            _buffers: buffers,
            _events: events,
        };
        // Later in the same queue, so the copy is done by then.
        device.raw_queue().submit([]);
        device
            .raw_queue()
            .on_submitted_work_done(move || drop(busy));
        result
    }
}

//! In Metal, all queues of a device can use its buffers.
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLDevice, MTLResource, MTLResourceOptions, MTLSharedEvent,
};
use wgpu::hal::api::Metal;

use super::{GpuMeshDevice, Raw, Result, SharedCopy, SharedEvent, Way, failed};

pub(super) struct Buffer(Retained<ProtocolObject<dyn MTLBuffer>>);

// SAFETY: Metal's buffers and queues work from every thread.
unsafe impl Send for Buffer {}
// SAFETY: As above.
unsafe impl Sync for Buffer {}

pub(super) unsafe fn is_on(adapter: &wgpu::Adapter, raw: *mut std::ffi::c_void) -> bool {
    // SAFETY: The caller promises that it is a device, and nothing destroys it.
    let (own, other) = unsafe {
        (
            adapter.as_hal::<Metal>(),
            Retained::retain(raw.cast::<ProtocolObject<dyn MTLDevice>>()),
        )
    };
    own.zip(other)
        .is_some_and(|(own, other)| own.raw_device().registryID() == other.registryID())
}

/// `None` when the device does not use Metal.
pub(super) fn stage(
    device: &GpuMeshDevice,
    descriptor: &wgpu::BufferDescriptor,
) -> Option<Result<(wgpu::Buffer, Buffer)>> {
    // SAFETY: Nothing here destroys the device.
    let own = unsafe { device.raw_device().as_hal::<Metal>() }?;
    let raw = own.raw_device().newBufferWithLength_options(
        descriptor.size as usize,
        MTLResourceOptions::StorageModePrivate,
    );
    let Some(raw) = raw else {
        return Some(Err(failed("the GPU has not enough memory")));
    };
    // SAFETY: The buffer is of this device, new, and of the size that the
    // descriptor says. Every kind of use is possible in Metal.
    let buffer = unsafe {
        let hal = wgpu::hal::metal::Device::buffer_from_raw(raw.clone(), descriptor.size);
        device
            .raw_device()
            .create_buffer_from_hal::<Metal>(hal, descriptor)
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
    // SAFETY: The caller promises that it is an event.
    let event = |from: SharedEvent| -> Option<Retained<ProtocolObject<dyn MTLSharedEvent>>> {
        unsafe { Retained::retain(from.raw.cast()) }
    };
    // SAFETY: Nothing here destroys the queue.
    let queue = unsafe { device.raw_queue().as_hal::<Metal>() };
    let queue = queue.ok_or_else(|| failed("the device does not use Metal"))?;
    let queue = queue.as_raw();
    autoreleasepool(|_| {
        let mut others: Vec<Retained<ProtocolObject<dyn MTLBuffer>>> = Vec::new();
        for (stage, other) in copies {
            // SAFETY: The caller promises that it is a buffer.
            let raw =
                unsafe { Retained::retain(other.raw.cast::<ProtocolObject<dyn MTLBuffer>>()) }
                    .ok_or_else(|| failed("a shared buffer is null"))?;
            if raw.device().registryID() != queue.device().registryID() {
                return Err(failed("a shared buffer is on another graphics card"));
            }
            let end = other.offset.checked_add(stage.bytes);
            if end.is_none_or(|end| end > raw.length() as u64) {
                return Err(failed("a shared buffer is too small"));
            }
            others.push(raw);
        }
        let commands = queue.commandBuffer();
        let commands = commands.ok_or_else(|| failed("Metal gave no command buffer"))?;
        if let Some((event, from)) = wait.and_then(|from| Some((event(from)?, from))) {
            commands.encodeWaitForEvent_value(event.as_ref(), from.value);
        }
        let blit = commands.blitCommandEncoder();
        let blit = blit.ok_or_else(|| failed("Metal gave no encoder"))?;
        for ((stage, place), other) in copies.iter().zip(&others) {
            let Raw::Metal(Buffer(own)) = &stage.raw else {
                continue;
            };
            let (offset, bytes) = (place.offset as usize, stage.bytes as usize);
            let (from, from_offset, to, to_offset) = match way {
                Way::In => (other, offset, own, 0),
                Way::Out => (own, 0, other, offset),
            };
            // SAFETY: Both are large enough, and the caller promises that
            // nobody else writes them now.
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    from,
                    from_offset,
                    to,
                    to_offset,
                    bytes,
                );
            }
        }
        blit.endEncoding();
        // In the same commands, so it cannot happen before the copy.
        if let Some((event, from)) = signal.and_then(|from| Some((event(from)?, from))) {
            commands.encodeSignalEvent_value(event.as_ref(), from.value);
        }
        commands.commit();
        if way == Way::Out && signal.is_none() {
            commands.waitUntilCompleted();
            if commands.status() == MTLCommandBufferStatus::Error {
                return Err(failed("Metal could not copy to a shared buffer"));
            }
        }
        Ok(())
    })
}

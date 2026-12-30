//! Copies between Crater and the GPU buffers of another program in the same
//! process, such as a game engine. Nothing goes through ordinary memory.
//!
//! Both use the same graphics card with a queue of their own. An event of the
//! graphics system tells one queue when the other is done, so that no thread
//! has to wait.
use std::ffi::c_void;

use crate::gpu_asset::{GpuMeshAssetError, GpuMeshAssetResult as Result, GpuMeshDevice};

#[cfg(all(feature = "dx12", windows))]
mod dx12;
#[cfg(all(feature = "metal", target_vendor = "apple"))]
mod metal;
#[cfg(all(
    feature = "vulkan",
    any(windows, target_os = "linux", target_os = "android")
))]
mod vulkan;
#[cfg(all(
    feature = "vulkan",
    any(windows, target_os = "linux", target_os = "android")
))]
pub use vulkan::VulkanRequest;

/// The graphics device of another program in this process. Crater opens the
/// same graphics card with the same graphics system.
#[derive(Clone, Copy, Debug)]
pub enum SharedDevice {
    /// An `id<MTLDevice>`.
    Metal(*mut c_void),
    /// An `ID3D12Device*`.
    Dx12(*mut c_void),
    /// A `VkDevice` that `create_vulkan_device` made. One GPU of Crater can use
    /// it at a time. It and its instance have to live longer than that.
    Vulkan(*mut c_void),
}

// SAFETY: Whoever makes one promises that the device is alive, and the devices
// of all graphics systems work from every thread.
unsafe impl Send for SharedDevice {}
// SAFETY: As above.
unsafe impl Sync for SharedDevice {}

/// Creates a `VkDevice` for another program, in the place of `vkCreateDevice`,
/// so that both can share buffers. It has all that the program asks for. Crater
/// adds a queue for itself, and the extensions and features that it needs.
///
/// Returns the device, which belongs to the program, and the queue family of
/// Crater. When that is another family than the program draws with, its shared
/// buffers need `VK_SHARING_MODE_CONCURRENT` for both.
///
/// # Safety
///
/// Everything is as `vkCreateDevice` needs it, and the memory of the create
/// info can be written during the call.
#[cfg(all(
    feature = "vulkan",
    any(windows, target_os = "linux", target_os = "android")
))]
pub unsafe fn create_vulkan_device(request: VulkanRequest) -> Result<(*mut c_void, u32)> {
    // SAFETY: The caller promises the same.
    unsafe { vulkan::create_device(request) }
}

/// The adapter that this device is on.
pub(crate) async unsafe fn adapter_of(
    device: SharedDevice,
) -> Result<(wgpu::Instance, wgpu::Adapter)> {
    let (raw, backend) = match device {
        SharedDevice::Metal(raw) => (raw, wgpu::Backends::METAL),
        SharedDevice::Dx12(raw) => (raw, wgpu::Backends::DX12),
        SharedDevice::Vulkan(raw) => (raw, wgpu::Backends::VULKAN),
    };
    if raw.is_null() {
        return Err(failed("the device of the other program is null"));
    }
    if !wgpu::Instance::enabled_backend_features().contains(backend) {
        return Err(failed(format!("this build of Crater has no {backend:?}")));
    }
    #[cfg(all(
        feature = "vulkan",
        any(windows, target_os = "linux", target_os = "android")
    ))]
    if let SharedDevice::Vulkan(raw) = device {
        // SAFETY: The caller promises that it is alive.
        return unsafe { vulkan::adapter(raw) };
    }
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = backend;
    let instance = wgpu::Instance::new(descriptor);
    let all = instance.enumerate_adapters(backend).await;
    let same = |adapter: &wgpu::Adapter| {
        let _ = adapter;
        match device {
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            // SAFETY: The caller promises that it is a device.
            SharedDevice::Metal(raw) => unsafe { metal::is_on(adapter, raw) },
            #[cfg(all(feature = "dx12", windows))]
            // SAFETY: The caller promises that it is a device.
            SharedDevice::Dx12(raw) => unsafe { dx12::is_on(adapter, raw) },
            #[allow(unreachable_patterns)]
            _ => false,
        }
    };
    let found = all.into_iter().find(same);
    let found = found.ok_or_else(|| failed("Crater does not find the other program's GPU"))?;
    Ok((instance, found))
}

/// A device that shares buffers with the other one.
pub(crate) async unsafe fn device_of(
    other: SharedDevice,
    adapter: &wgpu::Adapter,
    descriptor: &wgpu::DeviceDescriptor<'_>,
) -> Result<(wgpu::Device, wgpu::Queue)> {
    #[cfg(all(
        feature = "vulkan",
        any(windows, target_os = "linux", target_os = "android")
    ))]
    if let SharedDevice::Vulkan(raw) = other {
        // SAFETY: The caller promises that it is alive.
        return unsafe { vulkan::device(raw, adapter, descriptor) };
    }
    let own = adapter.request_device(descriptor).await;
    let own = own.map_err(|error| GpuMeshAssetError::DeviceRequest(error.to_string()))?;
    #[cfg(all(feature = "dx12", windows))]
    if let SharedDevice::Dx12(raw) = other {
        // SAFETY: The caller promises that it is a device.
        unsafe { dx12::check(&own.0, raw) }?;
    }
    let _ = other;
    Ok(own)
}

/// A part of a buffer that belongs to another program.
///
/// `raw` is an `id<MTLBuffer>` on Metal, an `ID3D12Resource*` on DirectX
/// 12, and a `VkBuffer` on Vulkan. Vulkan does not say what a buffer is for,
/// so nothing checks that there: it needs the usage `TRANSFER_SRC` or
/// `TRANSFER_DST`.
#[derive(Clone, Copy, Debug)]
pub struct SharedBuffer {
    pub raw: *mut c_void,
    /// Where the part starts, a multiple of 4 bytes.
    pub offset: u64,
}

/// A moment in the work of the GPU: when the event reaches the value.
///
/// `raw` is an `id<MTLSharedEvent>` on Metal, an `ID3D12Fence*` on DirectX 12,
/// and a timeline `VkSemaphore` on Vulkan.
#[derive(Clone, Copy, Debug)]
pub struct SharedEvent {
    pub raw: *mut c_void,
    pub value: u64,
}

/// Memory of Crater that both the engine and copies from and to other programs
/// can use.
pub struct SharedStage {
    buffer: wgpu::Buffer,
    raw: Raw,
    bytes: u64,
}

enum Raw {
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    Metal(metal::Buffer),
    #[cfg(all(feature = "dx12", windows))]
    Dx12(dx12::Buffer),
    #[cfg(all(
        feature = "vulkan",
        any(windows, target_os = "linux", target_os = "android")
    ))]
    Vulkan,
    /// Never made. A build can have no graphics system that shares.
    #[allow(dead_code)]
    None,
}

impl SharedStage {
    /// For shaders and copies of the engine.
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }
}

/// One copy between the start of a stage and the memory of another program.
pub type SharedCopy<'a> = (&'a SharedStage, SharedBuffer);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Way {
    In,
    Out,
}

fn failed(text: impl Into<String>) -> GpuMeshAssetError {
    GpuMeshAssetError::Execution(text.into())
}

impl GpuMeshDevice {
    /// The device of the graphics card that another program in this process
    /// uses, so that both can share buffers.
    ///
    /// # Safety
    ///
    /// The device of the other program is alive during the call. With Vulkan,
    /// it has to live longer than this one.
    pub async unsafe fn request_shared(other: SharedDevice) -> Result<Self> {
        // SAFETY: The caller promises the same.
        let (_, adapter) = unsafe { adapter_of(other) }.await?;
        let descriptor = Self::descriptor(&adapter)?;
        // SAFETY: As above.
        let (device, queue) = unsafe { device_of(other, &adapter, &descriptor) }.await?;
        let info = adapter.get_info();
        let limits = descriptor.required_limits;
        Self::from_device(device, queue, limits, info.name, info.backend).await
    }

    /// Memory for copies from and to other programs. What is in it at the
    /// start is not defined.
    pub fn shared_stage(&self, bytes: u64) -> Result<SharedStage> {
        self.check_device()?;
        let limit = self.raw_limits().max_buffer_size;
        if bytes == 0 || !bytes.is_multiple_of(4) || bytes > limit {
            return Err(failed(format!(
                "{bytes} bytes cannot be shared: it has to be a multiple of 4, and at most {limit}"
            )));
        }
        let descriptor = wgpu::BufferDescriptor {
            label: Some("BoolCompute shared stage"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        };
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        if let Some(made) = metal::stage(self, &descriptor) {
            let (buffer, raw) = made?;
            let raw = Raw::Metal(raw);
            return Ok(SharedStage { buffer, raw, bytes });
        }
        #[cfg(all(feature = "dx12", windows))]
        if let Some(made) = dx12::stage(self, &descriptor) {
            let (buffer, raw) = made?;
            let raw = Raw::Dx12(raw);
            return Ok(SharedStage { buffer, raw, bytes });
        }
        #[cfg(all(
            feature = "vulkan",
            any(windows, target_os = "linux", target_os = "android")
        ))]
        if self.adapter_backend() == wgpu::Backend::Vulkan {
            let buffer = self.raw_device().create_buffer(&descriptor);
            let raw = Raw::Vulkan;
            return Ok(SharedStage { buffer, raw, bytes });
        }
        let _ = descriptor;
        Err(failed(format!(
            "sharing GPU memory does not work with {:?}",
            self.adapter_backend()
        )))
    }

    /// Copies from another program, after `wait`. Everything that the engine
    /// does later with the stages sees the copy.
    ///
    /// # Safety
    ///
    /// The pointers are alive and of the kind that the graphics system of this
    /// device has. Without `wait`, the GPU has finished writing the buffers.
    pub unsafe fn copy_shared_in(
        &self,
        copies: &[SharedCopy],
        wait: Option<SharedEvent>,
    ) -> Result<()> {
        // SAFETY: The caller promises the same.
        unsafe { self.copy_shared(copies, Way::In, wait, None) }
    }

    /// Copies to another program, after `wait` and after everything that the
    /// engine did before with the stages. `signal` happens when the copies are
    /// there. Without it, the call waits until then.
    ///
    /// # Safety
    ///
    /// As in [`Self::copy_shared_in`]. Without `wait`, the GPU does not use the
    /// buffers of the other program any more.
    pub unsafe fn copy_shared_out(
        &self,
        copies: &[SharedCopy],
        wait: Option<SharedEvent>,
        signal: Option<SharedEvent>,
    ) -> Result<()> {
        // SAFETY: The caller promises the same.
        unsafe { self.copy_shared(copies, Way::Out, wait, signal) }
    }

    unsafe fn copy_shared(
        &self,
        copies: &[SharedCopy],
        way: Way,
        wait: Option<SharedEvent>,
        signal: Option<SharedEvent>,
    ) -> Result<()> {
        self.check_device()?;
        for (_, other) in copies {
            if other.raw.is_null() || !other.offset.is_multiple_of(4) {
                return Err(failed(
                    "a shared buffer is null, or its offset is not a multiple of 4",
                ));
            }
        }
        if [wait, signal]
            .iter()
            .flatten()
            .any(|event| event.raw.is_null())
        {
            return Err(failed("a shared event is null"));
        }
        match self.adapter_backend() {
            #[cfg(all(
                feature = "vulkan",
                any(windows, target_os = "linux", target_os = "android")
            ))]
            // SAFETY: The caller promises the same.
            wgpu::Backend::Vulkan => unsafe { vulkan::copy(self, copies, way, wait, signal) },
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            // SAFETY: The caller promises the same.
            wgpu::Backend::Metal => unsafe { metal::copy(self, copies, way, wait, signal) },
            #[cfg(all(feature = "dx12", windows))]
            // SAFETY: The caller promises the same.
            wgpu::Backend::Dx12 => unsafe { dx12::copy(self, copies, way, wait, signal) },
            other => Err(failed(format!(
                "sharing GPU memory does not work with {other:?}"
            ))),
        }
    }
}

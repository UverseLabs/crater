//! Meshes and arrays in the GPU buffers of another program, without a copy in
//! ordinary memory.
use std::ffi::c_void;

use crater_bind::Result;
use crater_bind::calls::gpu::{Gpu, GpuMesh};
use crater_bind::gpu_ops::share::{Format, Place, Rows};
use engine::gpu_share::{SharedBuffer, SharedDevice, SharedEvent};

use crate::gpu::{CraterGpu, CraterGpuMesh, CraterGpuPreview, CraterGpuResult};
use crate::status::{CraterStatus, call, give, object, place, wrong};

/// The graphics system of another program.
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterGpuSystem {
    /// The device is an `id<MTLDevice>`.
    CRATER_GPU_SYSTEM_METAL = 0,
    /// The device is an `ID3D12Device*`.
    CRATER_GPU_SYSTEM_DX12 = 1,
    /// The device is a `VkDevice` from `crater_vulkan_create_device`.
    CRATER_GPU_SYSTEM_VULKAN = 2,
}

/// Opens the graphics device of another program in this process, such as a game
/// engine, so that both can share buffers. `system` is a `CraterGpuSystem`. An
/// error says when that is not possible: DirectX 11 and OpenGL cannot.
///
/// With Vulkan, only one `CraterGpu` can use a device at a time, and everything
/// of it has to be freed before the device is destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_new_shared(
    system: i32,
    device: *mut c_void,
    out: *mut *mut CraterGpu,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let device = match system {
            0 => SharedDevice::Metal(device),
            1 => SharedDevice::Dx12(device),
            2 => SharedDevice::Vulkan(device),
            other => return Err(wrong(format!("unknown graphics system {other}")).into()),
        };
        #[cfg(all(windows, feature = "dx12"))]
        crate::compiler::load();
        give(out, CraterGpu::new(Gpu::start_shared(device)?)?);
        Ok(())
    })
}

/// What a program is about to give to `vkCreateDevice`. The types are those of
/// Vulkan, but without its header.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterVulkanRequest {
    /// `vkGetInstanceProcAddr`.
    pub get_instance_proc_addr: *const c_void,
    /// The `VkInstance`.
    pub instance: *mut c_void,
    /// The `VkPhysicalDevice`.
    pub physical_device: *mut c_void,
    /// The `const VkDeviceCreateInfo*`. Its memory changes during the call, and
    /// is then as before.
    pub create_info: *const c_void,
    /// The `const VkAllocationCallbacks*`, or NULL.
    pub allocator: *const c_void,
    /// The `apiVersion` of the instance. Crater needs 1.2 or later.
    pub api_version: u32,
}

/// Creates a `VkDevice` in the place of `vkCreateDevice`, so that Crater can
/// share buffers with it. It has all that `create_info` asks for. Crater adds a
/// queue for itself, and the extensions and features that it needs.
///
/// `out` gets the `VkDevice`, which is yours. `queue_family` gets the family of
/// Crater's queue, and can be NULL. When you draw in another family, shared
/// buffers need `VK_SHARING_MODE_CONCURRENT` for both.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_vulkan_create_device(
    request: *const CraterVulkanRequest,
    out: *mut *mut c_void,
    queue_family: *mut u32,
) -> CraterStatus {
    call(|| unsafe {
        let own = object(request, "request")?;
        let out = place(out)?;
        let (device, family) = create(own)?;
        *out = device;
        if let Some(to) = queue_family.as_mut() {
            *to = family;
        }
        Ok(())
    })
}

#[cfg(all(
    feature = "vulkan",
    any(windows, target_os = "linux", target_os = "android")
))]
unsafe fn create(own: &CraterVulkanRequest) -> Result<(*mut c_void, u32)> {
    let request = engine::gpu_share::VulkanRequest {
        get_instance_proc_addr: own.get_instance_proc_addr,
        instance: own.instance,
        api_version: own.api_version,
        physical_device: own.physical_device,
        create_info: own.create_info,
        allocator: own.allocator,
    };
    unsafe { engine::gpu_share::create_vulkan_device(request) }
        .map_err(|error| wrong(error.to_string()))
}

#[cfg(not(all(
    feature = "vulkan",
    any(windows, target_os = "linux", target_os = "android")
)))]
unsafe fn create(_: &CraterVulkanRequest) -> Result<(*mut c_void, u32)> {
    Err(wrong("this build of Crater has no Vulkan"))
}

/// How the numbers of an array look in a buffer of another program.
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Clone, Copy)]
pub enum CraterGpuFormat {
    /// 32 bits for each number.
    CRATER_GPU_FORMAT_DEFAULT = 0,
    /// Only for indices: 16 bits for each.
    CRATER_GPU_FORMAT_UINT16 = 1,
    /// Only for colours: 8 bits for each part, from 0 to 1.
    CRATER_GPU_FORMAT_UNORM8 = 2,
}

/// Where another program in this process has an array on the GPU, such as the
/// vertex buffer of a game engine.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterGpuRows {
    /// An `id<MTLBuffer>`, an `ID3D12Resource*` or a `VkBuffer`. NULL when
    /// there is no such array. Vulkan needs the usage `TRANSFER_SRC` for
    /// reading and also `TRANSFER_DST` for writing.
    pub buffer: *mut c_void,
    /// Where the first number is, in bytes. A multiple of 4.
    pub offset: u64,
    /// Bytes from one vertex to the next, or 0 when there is nothing between
    /// them. What is between them stays as it is.
    pub stride: u32,
    /// A `CraterGpuFormat`.
    pub format: i32,
}

/// Where another program has the arrays of a mesh. They can share a buffer.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterGpuMeshBuffers {
    /// Three numbers for each vertex.
    pub positions: CraterGpuRows,
    /// Three corners for each triangle, without gaps.
    pub indices: CraterGpuRows,
    pub normals: CraterGpuRows,
    /// Two numbers for each vertex.
    pub uvs: CraterGpuRows,
    /// Four numbers for each vertex.
    pub colors: CraterGpuRows,
    /// Four numbers for each vertex.
    pub tangents: CraterGpuRows,
    /// A number for each triangle.
    pub materials: CraterGpuRows,
}

/// A moment in the work of the GPU: when an event reaches a value.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CraterGpuEvent {
    /// An `id<MTLSharedEvent>`, an `ID3D12Fence*` or a timeline `VkSemaphore`.
    pub event: *mut c_void,
    pub value: u64,
}

unsafe fn event(from: *const CraterGpuEvent) -> Option<SharedEvent> {
    let own = unsafe { from.as_ref() }?;
    Some(SharedEvent {
        raw: own.event,
        value: own.value,
    })
}

impl CraterGpuMeshBuffers {
    fn places(&self) -> Result<Vec<Place<'static>>> {
        let all = [
            ("positions", 3, self.positions),
            ("indices", 3, self.indices),
            ("normals", 3, self.normals),
            ("uvs", 2, self.uvs),
            ("colors", 4, self.colors),
            ("tangents", 4, self.tangents),
            ("materials", 1, self.materials),
        ];
        let used = all.into_iter().filter(|own| !own.2.buffer.is_null());
        used.map(|(name, columns, own)| {
            let format = match own.format {
                0 => Format::Words,
                1 => Format::Shorts,
                2 => Format::Bytes,
                other => return Err(wrong(format!("{name} has the unknown format {other}"))),
            };
            let buffer = SharedBuffer {
                raw: own.buffer,
                offset: own.offset,
            };
            let stride = own.stride;
            Ok((
                name,
                columns,
                Rows {
                    buffer,
                    stride,
                    format,
                },
            ))
        })
        .collect()
    }
}

/// Copies arrays of the mesh into buffers of another program on the same GPU.
/// Nothing goes through ordinary memory.
///
/// Crater has a queue of its own. `wait` says when the other program no longer
/// needs what is in the buffers. NULL when that is already so. `signal` happens
/// when the copy is there. With NULL, this function waits for the copy.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_mesh_copy_to_buffers(
    mesh: *const CraterGpuMesh,
    buffers: *const CraterGpuMeshBuffers,
    wait: *const CraterGpuEvent,
    signal: *const CraterGpuEvent,
) -> CraterStatus {
    call(|| unsafe {
        let places = object(buffers, "buffers")?.places()?;
        Ok(object(mesh, "mesh")?
            .0
            .share(&places, event(wait), event(signal))?)
    })
}

/// A mesh from buffers of another program on the same GPU. It is a copy, made
/// after `wait`, or at once when that is NULL. The buffers have to live until
/// then. Every index has to be below `vertex_count`: Crater does not check it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_mesh_from_buffers(
    gpu: *const CraterGpu,
    buffers: *const CraterGpuMeshBuffers,
    vertex_count: usize,
    triangle_count: usize,
    wait: *const CraterGpuEvent,
    out: *mut *mut CraterGpuMesh,
) -> CraterStatus {
    call(|| unsafe {
        let out = place(out)?;
        let gpu = &object(gpu, "gpu")?.0;
        let places = object(buffers, "buffers")?.places()?;
        let size = (vertex_count, triangle_count);
        let mesh = GpuMesh::from_shared(gpu, size, &places, event(wait))?;
        give(out, CraterGpuMesh::new(mesh));
        Ok(())
    })
}

/// As `crater_gpu_mesh_copy_to_buffers`, with the result of the last move.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_preview_copy_to_buffers(
    preview: *const CraterGpuPreview,
    buffers: *const CraterGpuMeshBuffers,
    wait: *const CraterGpuEvent,
    signal: *const CraterGpuEvent,
) -> CraterStatus {
    call(|| unsafe {
        let places = object(buffers, "buffers")?.places()?;
        Ok(object(preview, "preview")?
            .0
            .share(&places, event(wait), event(signal))?)
    })
}

/// Copies one array of a result into a buffer of another program, from this
/// offset on. `wait` and `signal` as in `crater_gpu_mesh_copy_to_buffers`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_gpu_result_copy_to_buffer(
    result: *const CraterGpuResult,
    index: usize,
    buffer: *mut c_void,
    offset: u64,
    wait: *const CraterGpuEvent,
    signal: *const CraterGpuEvent,
) -> CraterStatus {
    call(|| unsafe {
        let kept = object(result, "result")?.array(index)?;
        let to = SharedBuffer {
            raw: buffer,
            offset,
        };
        Ok(kept.share_part(index, to, event(wait), event(signal))?)
    })
}

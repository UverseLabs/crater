//! In Vulkan, buffers belong to one device, and a queue belongs to one thread
//! at a time. So the other program lets Crater create its device, and Crater
//! gets a queue of its own there.
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::sync::{LazyLock, Mutex, PoisonError};

use ash::vk::{self, Handle, TaggedStructure};
use wgpu::hal::api::Vulkan;

use super::{GpuMeshDevice, Result, SharedCopy, SharedEvent, Way, failed};

/// All that Crater asks for when there is more than it needs.
const WANTED: wgpu::Features = wgpu::Features::TIMESTAMP_QUERY
    .union(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
    .union(wgpu::Features::SHADER_F64);

/// A device that [`create_device`] made.
#[derive(Clone)]
struct Made {
    entry: ash::Entry,
    instance: ash::Instance,
    version: u32,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    extensions: Vec<&'static CStr>,
    family: u32,
    index: u32,
    /// A queue cannot have two users.
    taken: bool,
}

static MADE: LazyLock<Mutex<HashMap<u64, Made>>> = LazyLock::new(Mutex::default);

fn wrong(error: vk::Result) -> crate::gpu_asset::GpuMeshAssetError {
    failed(format!("Vulkan: {error}"))
}

type Hal = wgpu::hal::vulkan::Instance;

/// The instance of the other program, which stays its own.
unsafe fn hal(entry: &ash::Entry, instance: &ash::Instance, version: u32) -> Result<Hal> {
    // SAFETY: The caller promises that the instance is alive. Crater shows
    // nothing, so it needs no extensions of it.
    let made = unsafe {
        Hal::from_raw(
            entry.clone(),
            instance.clone(),
            version,
            0,
            None,
            Vec::new(),
            wgpu::InstanceFlags::empty(),
            wgpu::MemoryBudgetThresholds::default(),
            false,
            Some(Box::new(|| {})),
        )
    };
    made.map_err(|error| failed(error.to_string()))
}

/// The start of every structure that extends another. With features, only
/// switches follow.
type Node = vk::BaseOutStructure<'static>;

/// What this module changed in the memory of the other program, to put back.
#[derive(Default)]
struct Undo(Vec<(*mut u32, u32)>, Vec<(*mut *mut Node, *mut Node)>);

impl Undo {
    unsafe fn on(&mut self, switch: *mut vk::Bool32) {
        // SAFETY: The caller promises that it is one.
        unsafe {
            self.0.push((switch, *switch));
            *switch = vk::TRUE;
        }
    }
}

impl Drop for Undo {
    fn drop(&mut self) {
        for (at, old) in self.0.drain(..).rev() {
            // SAFETY: It was read from there.
            unsafe { *at = old };
        }
        for (at, old) in self.1.drain(..).rev() {
            // SAFETY: As above.
            unsafe { *at = old };
        }
    }
}

/// How many switches a structure has, and where they are when the other
/// program uses the collections of Vulkan 1.1 to 1.3.
macro_rules! features {
    ($($own:ident => $($all:ident { $($to:ident),+ })?;)+) => {
        fn switches(kind: vk::StructureType) -> Option<usize> {
            $(if kind == vk::$own::STRUCTURE_TYPE {
                let bytes = size_of::<vk::$own>() - size_of::<Node>();
                return Some(bytes / size_of::<vk::Bool32>());
            })+
            None
        }

        /// The collection with the same switches, and their places in it.
        unsafe fn collected(
            kind: vk::StructureType,
            find: &dyn Fn(vk::StructureType) -> Option<*mut Node>,
        ) -> Option<Vec<*mut vk::Bool32>> {
            $($(if kind == vk::$own::STRUCTURE_TYPE {
                let all = find(vk::$all::STRUCTURE_TYPE)?.cast::<vk::$all>();
                // SAFETY: Its first field says that it is this structure.
                return Some(vec![$(unsafe { &raw mut (*all).$to }),+]);
            })?)+
            None
        }
    };
}

features! {
    PhysicalDevice16BitStorageFeatures => PhysicalDeviceVulkan11Features {
        storage_buffer16_bit_access, uniform_and_storage_buffer16_bit_access,
        storage_push_constant16, storage_input_output16
    };
    PhysicalDeviceMultiviewFeatures => PhysicalDeviceVulkan11Features {
        multiview, multiview_geometry_shader, multiview_tessellation_shader
    };
    PhysicalDeviceSamplerYcbcrConversionFeatures => PhysicalDeviceVulkan11Features {
        sampler_ycbcr_conversion
    };
    PhysicalDeviceShaderDrawParametersFeatures => PhysicalDeviceVulkan11Features {
        shader_draw_parameters
    };
    PhysicalDeviceTimelineSemaphoreFeatures => PhysicalDeviceVulkan12Features {
        timeline_semaphore
    };
    PhysicalDeviceShaderFloat16Int8Features => PhysicalDeviceVulkan12Features {
        shader_float16, shader_int8
    };
    PhysicalDeviceVulkanMemoryModelFeatures => PhysicalDeviceVulkan12Features {
        vulkan_memory_model, vulkan_memory_model_device_scope,
        vulkan_memory_model_availability_visibility_chains
    };
    PhysicalDeviceShaderAtomicInt64Features => PhysicalDeviceVulkan12Features {
        shader_buffer_int64_atomics, shader_shared_int64_atomics
    };
    PhysicalDeviceBufferDeviceAddressFeatures => PhysicalDeviceVulkan12Features {
        buffer_device_address, buffer_device_address_capture_replay,
        buffer_device_address_multi_device
    };
    PhysicalDeviceImageRobustnessFeatures => PhysicalDeviceVulkan13Features {
        robust_image_access
    };
    PhysicalDeviceZeroInitializeWorkgroupMemoryFeatures => PhysicalDeviceVulkan13Features {
        shader_zero_initialize_workgroup_memory
    };
    PhysicalDeviceSubgroupSizeControlFeatures => PhysicalDeviceVulkan13Features {
        subgroup_size_control, compute_full_subgroups
    };
    PhysicalDeviceMaintenance4Features => PhysicalDeviceVulkan13Features {
        maintenance4
    };
    PhysicalDeviceShaderIntegerDotProductFeatures => PhysicalDeviceVulkan13Features {
        shader_integer_dot_product
    };
    PhysicalDeviceDescriptorIndexingFeatures => ;
    PhysicalDeviceRobustness2FeaturesEXT => ;
    PhysicalDevicePortabilitySubsetFeaturesKHR => ;
}

const CORE: usize = size_of::<vk::PhysicalDeviceFeatures>() / size_of::<vk::Bool32>();

/// The device of another program, as it is about to create it.
#[derive(Clone, Copy, Debug)]
pub struct VulkanRequest {
    /// `vkGetInstanceProcAddr`.
    pub get_instance_proc_addr: *const c_void,
    /// The `VkInstance`.
    pub instance: *mut c_void,
    /// The `apiVersion` that it was made with, 1.1 or later.
    pub api_version: u32,
    /// The `VkPhysicalDevice`.
    pub physical_device: *mut c_void,
    /// The `const VkDeviceCreateInfo*`.
    pub create_info: *const c_void,
    /// The `const VkAllocationCallbacks*`, or null.
    pub allocator: *const c_void,
}

/// See [`super::create_vulkan_device`].
pub(super) unsafe fn create_device(from: VulkanRequest) -> Result<(*mut c_void, u32)> {
    if from.get_instance_proc_addr.is_null()
        || from.instance.is_null()
        || from.physical_device.is_null()
        || from.create_info.is_null()
    {
        return Err(failed("a pointer for the Vulkan device is null"));
    }
    if from.api_version < vk::API_VERSION_1_1 {
        return Err(failed(
            "Crater needs a Vulkan instance of version 1.1 or later",
        ));
    }
    // SAFETY: The caller promises that all pointers are what they say.
    let (entry, instance, physical, info, allocator) = unsafe {
        let entry = ash::Entry::from_static_fn(ash::StaticFn {
            get_instance_proc_addr: std::mem::transmute::<
                *const c_void,
                vk::PFN_vkGetInstanceProcAddr,
            >(from.get_instance_proc_addr),
        });
        let raw = vk::Instance::from_raw(from.instance as u64);
        let instance = ash::Instance::load(entry.static_fn(), raw);
        (
            entry,
            instance,
            vk::PhysicalDevice::from_raw(from.physical_device as u64),
            &*from.create_info.cast::<vk::DeviceCreateInfo>(),
            from.allocator
                .cast::<vk::AllocationCallbacks<'static>>()
                .as_ref(),
        )
    };
    // SAFETY: The instance is alive.
    let exposed = unsafe { hal(&entry, &instance, from.api_version) }?.expose_adapter(physical);
    let exposed = exposed.ok_or_else(|| failed("this Vulkan driver is too old for Crater"))?;
    let features = exposed.features & WANTED;
    let mut own = exposed.adapter.required_device_extensions(features);

    // SAFETY: The caller promises a valid description.
    let theirs = unsafe {
        list(
            info.pp_enabled_extension_names,
            info.enabled_extension_count,
        )
    };
    // SAFETY: As above.
    let has = |name: &CStr| {
        theirs
            .iter()
            .any(|&own| unsafe { CStr::from_ptr(own) } == name)
    };
    // Crater does not show anything.
    own.retain(|&name| name != ash::khr::swapchain::NAME || has(name));
    let mut names: Vec<*const c_char> = theirs.to_vec();
    names.extend(
        own.iter()
            .filter(|name| !has(name))
            .map(|name| name.as_ptr()),
    );

    // SAFETY: As above.
    let (queues, family, index) = unsafe { queues(&instance, physical, info) }?;
    let mut priorities: Vec<Vec<f32>> = Vec::new();
    let queue_infos: Vec<_> = queues
        .iter()
        .map(|(info, more)| {
            let mut info = *info;
            if *more {
                // SAFETY: As above. A new one has none yet.
                let old = unsafe { list(info.p_queue_priorities, info.queue_count) };
                let mut all = old.to_vec();
                all.push(1.0);
                info.queue_count += 1;
                info.p_queue_priorities = all.as_ptr();
                priorities.push(all);
            }
            info
        })
        .collect();

    let mut needs = exposed.adapter.physical_device_features(&own, features);
    let core = needs.get_core();
    let ours = needs.add_to_device_create(vk::DeviceCreateInfo::default());
    let mut undo = Undo::default();
    let mut info = *info;
    info.queue_create_info_count = queue_infos.len() as u32;
    info.p_queue_create_infos = queue_infos.as_ptr();
    info.enabled_extension_count = names.len() as u32;
    info.pp_enabled_extension_names = names.as_ptr();
    let mut both = vk::PhysicalDeviceFeatures::default();
    // SAFETY: Both are chains of Vulkan's structures. Every place that changes
    // is a switch or a link, and `undo` puts it back.
    unsafe {
        let chain = |start: *const c_void| {
            let first = (!start.is_null()).then_some(start.cast_mut().cast::<Node>());
            std::iter::successors(first, |&node| {
                let next = (*node).p_next;
                (!next.is_null()).then_some(next)
            })
        };
        let start = info.p_next;
        let find = |kind| chain(start).find(|&node| (*node).s_type == kind);
        let core = (&raw const core).cast::<vk::Bool32>();
        let to = if let Some(node) = find(vk::PhysicalDeviceFeatures2::STRUCTURE_TYPE) {
            (&raw mut (*node.cast::<vk::PhysicalDeviceFeatures2>()).features).cast()
        } else {
            if let Some(old) = info.p_enabled_features.as_ref() {
                both = *old;
            }
            let both = &raw mut both;
            info.p_enabled_features = both;
            both.cast::<vk::Bool32>()
        };
        for i in (0..CORE).filter(|&i| *core.add(i) != 0) {
            undo.on(to.add(i));
        }
        for node in chain(ours.p_next).collect::<Vec<_>>() {
            let kind = (*node).s_type;
            let count = switches(kind)
                .ok_or_else(|| failed(format!("Crater cannot turn on {kind:?} yet")))?;
            let from = node.add(1).cast::<vk::Bool32>();
            let wanted = (0..count).filter(|&i| *from.add(i) == vk::TRUE);
            let wanted: Vec<_> = wanted.collect();
            if wanted.is_empty() {
                continue;
            }
            if let Some(same) = find(kind) {
                let to = same.add(1).cast::<vk::Bool32>();
                wanted.iter().for_each(|&i| undo.on(to.add(i)));
            } else if let Some(to) = collected(kind, &find) {
                wanted.iter().for_each(|&i| undo.on(to[i]));
            } else {
                // In front of the structures of the other program.
                (*node).p_next = info.p_next.cast_mut().cast();
                info.p_next = node.cast();
            }
        }
    }
    // SAFETY: The caller promises that it was valid before, and what is new
    // is there on this graphics card.
    let device = unsafe { instance.create_device(physical, &info, allocator) };
    drop(undo);
    drop(priorities);
    let device = device.map_err(wrong)?;
    // Without it, wgpu cannot wait for anything.
    // SAFETY: The device is new and alive.
    unsafe {
        let new = instance
            .get_physical_device_properties(physical)
            .api_version;
        let find = |name: &CStr| instance.get_device_proc_addr(device.handle(), name.as_ptr());
        if new >= vk::API_VERSION_1_2 && find(c"vkWaitSemaphores").is_none() {
            device.destroy_device(allocator);
            return Err(failed(
                "Crater needs a Vulkan instance of version 1.2 or later here",
            ));
        }
    }
    let raw = device.handle().as_raw();
    let made = Made {
        entry,
        instance,
        version: from.api_version,
        physical,
        device,
        extensions: own,
        family,
        index,
        taken: false,
    };
    all().insert(raw, made);
    Ok((raw as *mut c_void, family))
}

fn all() -> std::sync::MutexGuard<'static, HashMap<u64, Made>> {
    MADE.lock().unwrap_or_else(PoisonError::into_inner)
}

unsafe fn list<'a, T>(start: *const T, count: u32) -> &'a [T] {
    if count == 0 || start.is_null() {
        return &[];
    }
    // SAFETY: The caller promises that there are so many.
    unsafe { std::slice::from_raw_parts(start, count as usize) }
}

/// The queues of the other program and one more, its family, and its number.
/// `true` marks the family that gets one more.
type Queues = (Vec<(vk::DeviceQueueCreateInfo<'static>, bool)>, u32, u32);

unsafe fn queues(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    info: &vk::DeviceCreateInfo,
) -> Result<Queues> {
    // SAFETY: The caller promises a valid description.
    let theirs = unsafe { list(info.p_queue_create_infos, info.queue_create_info_count) };
    // SAFETY: The device is alive.
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
    let mut queues: Vec<_> = theirs
        .iter()
        // SAFETY: Only the lifetime changes, and the caller holds all of it.
        .map(|own| (unsafe { std::mem::transmute_copy(own) }, false))
        .collect::<Vec<(vk::DeviceQueueCreateInfo<'static>, bool)>>();
    let used = |family: usize| {
        let own = theirs
            .iter()
            .filter(|own| own.queue_family_index == family as u32);
        own.map(|own| own.queue_count).sum::<u32>()
    };
    let can = |family: &usize| {
        let own = &families[*family];
        own.queue_flags.contains(vk::QueueFlags::COMPUTE) && used(*family) < own.queue_count
    };
    // Buffers can be used in the family that they are for without more work,
    // so the one that draws is the best.
    let rank = |family: &usize| {
        let draws = families[*family]
            .queue_flags
            .contains(vk::QueueFlags::GRAPHICS);
        (used(*family) == 0, !draws)
    };
    let family = (0..families.len()).filter(can).min_by_key(rank);
    let family = family.ok_or_else(|| failed("this GPU has no Vulkan queue left for Crater"))?;
    let index = used(family);
    let usual = |own: &&mut (vk::DeviceQueueCreateInfo, bool)| {
        own.0.queue_family_index == family as u32 && own.0.flags.is_empty()
    };
    match queues.iter_mut().find(usual) {
        Some(own) => own.1 = true,
        None if index == 0 => queues.push((
            vk::DeviceQueueCreateInfo::default().queue_family_index(family as u32),
            true,
        )),
        None => return Err(failed("the other program has only protected Vulkan queues")),
    }
    Ok((queues, family as u32, index))
}

fn made(raw: *mut c_void) -> Result<Made> {
    let found = all().get(&(raw as u64)).cloned();
    found
        .ok_or_else(|| failed("Crater did not create this Vulkan device, so it has no queue there"))
}

pub(super) unsafe fn adapter(raw: *mut c_void) -> Result<(wgpu::Instance, wgpu::Adapter)> {
    let own = made(raw)?;
    if own.taken {
        return Err(failed("another Crater GPU already uses this Vulkan device"));
    }
    // SAFETY: The caller promises that the instance is alive.
    unsafe {
        let hal = hal(&own.entry, &own.instance, own.version)?;
        let exposed = hal.expose_adapter(own.physical);
        let mut exposed = exposed.ok_or_else(|| failed("the Vulkan driver is too old"))?;
        // As wgpu does for adapters that it finds itself.
        let largest = &mut exposed.capabilities.limits.max_buffer_size;
        *largest = (*largest).min(u32::MAX.into());
        let instance = wgpu::Instance::from_hal::<Vulkan>(hal);
        let adapter = instance.create_adapter_from_hal(exposed);
        Ok((instance, adapter))
    }
}

pub(super) unsafe fn device(
    raw: *mut c_void,
    adapter: &wgpu::Adapter,
    descriptor: &wgpu::DeviceDescriptor<'_>,
) -> Result<(wgpu::Device, wgpu::Queue)> {
    let own = made(raw)?;
    if !WANTED.contains(descriptor.required_features) {
        return Err(failed(
            "the Vulkan device lacks something that Crater needs",
        ));
    }
    match all().get_mut(&(raw as u64)) {
        Some(own) if !own.taken => own.taken = true,
        _ => return Err(failed("another Crater GPU already uses this Vulkan device")),
    }
    let number = raw as u64;
    let free = move || {
        if let Some(own) = all().get_mut(&number) {
            own.taken = false;
        }
    };
    // SAFETY: `create_device` made the device with this adapter, and with what
    // it needs. The queue is only for Crater.
    unsafe {
        let hal = adapter.as_hal::<Vulkan>();
        let hal = hal.ok_or_else(|| failed("the adapter does not use Vulkan"))?;
        let open = hal.device_from_raw(
            own.device,
            Some(Box::new(free)),
            &own.extensions,
            descriptor.required_features,
            &descriptor.required_limits,
            &descriptor.memory_hints,
            own.family,
            own.index,
        );
        let open = open.map_err(|error| failed(error.to_string()))?;
        let made = adapter.create_device_from_hal::<Vulkan>(open, descriptor);
        made.map_err(|error| failed(error.to_string()))
    }
}

/// The copies are usual ones of wgpu, because its queue is only for Crater.
pub(super) unsafe fn copy(
    device: &GpuMeshDevice,
    copies: &[SharedCopy],
    way: Way,
    wait: Option<SharedEvent>,
    signal: Option<SharedEvent>,
) -> Result<()> {
    let (own, queue) = (device.raw_device(), device.raw_queue());
    // SAFETY: Nothing here destroys the queue.
    let hal = unsafe { queue.as_hal::<Vulkan>() };
    let hal = hal.ok_or_else(|| failed("the device does not use Vulkan"))?;
    if !all().contains_key(&hal.raw_device().handle().as_raw()) {
        return Err(failed(
            "to share buffers, open Crater on the Vulkan device of the other program",
        ));
    }
    for (stage, place) in copies {
        // Vulkan does not say how large a buffer is, only how much memory it
        // needs. That is a little more.
        let raw = vk::Buffer::from_raw(place.raw as u64);
        // SAFETY: The caller promises that it is a buffer of this device.
        let room = unsafe { hal.raw_device().get_buffer_memory_requirements(raw) }.size;
        let end = place.offset.checked_add(stage.bytes);
        if end.is_none_or(|end| end > room) {
            return Err(failed("a shared buffer is too small"));
        }
    }
    let mut encoder = own.create_command_encoder(&Default::default());
    for (stage, place) in copies {
        let descriptor = wgpu::BufferDescriptor {
            label: Some("BoolCompute shared buffer"),
            size: place.offset + stage.bytes,
            usage: match way {
                Way::In => wgpu::BufferUsages::COPY_SRC,
                Way::Out => wgpu::BufferUsages::COPY_DST,
            },
            mapped_at_creation: false,
        };
        // SAFETY: The caller promises that it is a buffer of this device, and
        // that it lives until the copy is done. It stays theirs.
        let other = unsafe {
            let raw = vk::Buffer::from_raw(place.raw as u64);
            let hal = wgpu::hal::vulkan::Buffer::from_raw_externally_owned(raw, Box::new(|| {}));
            own.create_buffer_from_hal::<Vulkan>(hal, &descriptor)
        };
        let (offset, bytes) = (place.offset, stage.bytes);
        match way {
            Way::In => encoder.copy_buffer_to_buffer(&other, offset, stage.buffer(), 0, bytes),
            Way::Out => encoder.copy_buffer_to_buffer(stage.buffer(), 0, &other, offset, bytes),
        }
    }
    let semaphore = |from: SharedEvent| (vk::Semaphore::from_raw(from.raw as u64), from.value);
    // The next submit takes it, maybe one of another thread. That is right,
    // too: everything that comes later in the queue waits.
    if let Some((event, value)) = wait.map(semaphore) {
        hal.add_wait_semaphore(event, Some(value), vk::PipelineStageFlags::ALL_COMMANDS);
    }
    queue.submit([encoder.finish()]);
    if let Some((event, value)) = signal.map(semaphore) {
        // Only now, so that no earlier submit takes it.
        hal.add_signal_semaphore(event, Some(value));
        queue.submit([]);
    } else if way == Way::Out {
        let done = own.poll(wgpu::PollType::wait_indefinitely());
        done.map_err(|error| failed(error.to_string()))?;
    }
    Ok(())
}

use std::ffi::{CStr, c_void};

use ash::vk::{self, Handle};
use crater::gpu_share::{SharedDevice, VulkanRequest, create_vulkan_device};

/// The ways in which a program can describe its device.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Style {
    Plain,
    /// With the collections of features of Vulkan 1.1 to 1.3.
    Collections,
    /// With one structure for each feature.
    Single,
    /// It takes all queues that draw, so Crater gets another family.
    AllQueues,
    /// An instance of Vulkan 1.1.
    Old,
}

pub struct Other {
    instance: ash::Instance,
    pub device: ash::Device,
    physical: vk::PhysicalDevice,
    queue: vk::Queue,
    pub families: [u32; 2],
    pool: vk::CommandPool,
    // The driver stays until the end.
    _library: libloading::Library,
}
pub struct Memory {
    own: vk::Buffer,
    start: *mut u32,
    words: usize,
}
pub struct Event(vk::Semaphore, ash::Device);
pub struct Copy(vk::Fence, ash::Device);

impl Memory {
    pub fn raw(&self) -> *mut c_void {
        self.own.as_raw() as *mut c_void
    }
    #[allow(clippy::mut_from_ref)]
    pub fn words(&self) -> &mut [u32] {
        unsafe { std::slice::from_raw_parts_mut(self.start, self.words) }
    }
}
impl Event {
    pub fn raw(&self) -> *mut c_void {
        self.0.as_raw() as *mut c_void
    }
    pub fn signal(&self, value: u64) {
        let info = vk::SemaphoreSignalInfo::default()
            .semaphore(self.0)
            .value(value);
        unsafe { self.1.signal_semaphore(&info) }.unwrap();
    }
}
impl Copy {
    pub fn wait(&self) {
        unsafe { self.1.wait_for_fences(&[self.0], true, u64::MAX) }.unwrap();
    }
}

impl Other {
    pub fn new() -> Option<Self> {
        Self::with(Style::Plain)
    }

    pub fn with(style: Style) -> Option<Self> {
        let name = if cfg!(windows) {
            "vulkan-1.dll"
        } else {
            "libvulkan.so.1"
        };
        let library = unsafe { libloading::Library::new(name) }.ok()?;
        let start =
            unsafe { library.get::<vk::PFN_vkGetInstanceProcAddr>(b"vkGetInstanceProcAddr\0") };
        let start = *start.ok()?;
        let entry = unsafe {
            ash::Entry::from_static_fn(ash::StaticFn {
                get_instance_proc_addr: start,
            })
        };
        let version = match style {
            Style::Old => vk::API_VERSION_1_1,
            _ => vk::API_VERSION_1_3,
        };
        let app = vk::ApplicationInfo::default().api_version(version);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        let instance = unsafe { entry.create_instance(&info, None) }.ok()?;
        let all = unsafe { instance.enumerate_physical_devices() }.unwrap();
        // Another graphics card: `CRATER_TEST_GPU=1`.
        let number = std::env::var("CRATER_TEST_GPU").map_or(0, |own| own.parse().unwrap());
        let physical = *all.get(number)?;
        let count = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let count = match style {
            Style::AllQueues => count[0].queue_count as usize,
            _ => 1,
        };
        let priorities = vec![0.5; count];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(0)
            .queue_priorities(&priorities)];
        let mut core = vk::PhysicalDeviceFeatures::default().sampler_anisotropy(true);
        let mut first = vk::PhysicalDeviceVulkan11Features::default().multiview(true);
        let mut second = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let mut third = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
        let mut address =
            vk::PhysicalDeviceBufferDeviceAddressFeatures::default().buffer_device_address(true);
        let mut model = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
        let mut both = vk::PhysicalDeviceFeatures2::default().features(core);
        let names = [ash::ext::memory_budget::NAME.as_ptr()];
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&names);
        info = match style {
            Style::Collections => info
                .push_next(&mut third)
                .push_next(&mut second)
                .push_next(&mut first)
                .push_next(&mut both),
            Style::Single => info.push_next(&mut address).push_next(&mut model),
            _ => info.enabled_features(&core),
        };
        let made = unsafe {
            create_vulkan_device(VulkanRequest {
                get_instance_proc_addr: start as *const c_void,
                instance: instance.handle().as_raw() as *mut c_void,
                api_version: version,
                physical_device: physical.as_raw() as *mut c_void,
                create_info: (&raw const info).cast(),
                allocator: std::ptr::null(),
            })
        };
        let (raw, family) = match made {
            Err(error) if style == Style::Old => {
                assert!(error.to_string().contains("1.2"), "{error}");
                println!("Old: {error}");
                return None;
            }
            made => made.unwrap(),
        };
        // Everything is as it was.
        core.sampler_anisotropy = 0;
        assert_eq!(second.timeline_semaphore, 0);
        assert_eq!(second.buffer_device_address, 1);
        assert_eq!(model.vulkan_memory_model, 0);
        assert_eq!(both.features.robust_buffer_access, 0);
        assert_eq!(queues[0].queue_count as usize, count);
        assert_eq!(family == 0, style != Style::AllQueues);
        let device =
            unsafe { ash::Device::load(instance.fp_v1_0(), vk::Device::from_raw(raw as u64)) };
        let queue = unsafe { device.get_device_queue(0, 0) };
        let info = vk::CommandPoolCreateInfo::default().queue_family_index(0);
        let pool = unsafe { device.create_command_pool(&info, None) }.unwrap();
        Some(Self {
            instance,
            device,
            physical,
            queue,
            families: [0, family],
            pool,
            _library: library,
        })
    }
    pub fn shared(&self) -> SharedDevice {
        SharedDevice::Vulkan(self.device.handle().as_raw() as *mut c_void)
    }
    pub fn wrong_device(&self) -> Option<SharedDevice> {
        // The one device already has a user.
        Some(self.shared())
    }
    /// Memory that both the CPU and the GPU see.
    pub fn buffer(&self, words: usize) -> Memory {
        let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let mut info = vk::BufferCreateInfo::default()
            .size(words as u64 * 4)
            .usage(usage);
        if self.families[0] != self.families[1] {
            info = info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&self.families);
        }
        unsafe {
            let own = self.device.create_buffer(&info, None).unwrap();
            let needs = self.device.get_buffer_memory_requirements(own);
            let kinds = self
                .instance
                .get_physical_device_memory_properties(self.physical);
            let wanted = vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED;
            let kind = (0..kinds.memory_type_count).find(|&i| {
                needs.memory_type_bits & (1 << i) != 0
                    && kinds.memory_types[i as usize]
                        .property_flags
                        .contains(wanted)
            });
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(kind.unwrap());
            let memory = self.device.allocate_memory(&info, None).unwrap();
            self.device.bind_buffer_memory(own, memory, 0).unwrap();
            let none = vk::MemoryMapFlags::empty();
            let start = self
                .device
                .map_memory(memory, 0, vk::WHOLE_SIZE, none)
                .unwrap();
            Memory {
                own,
                start: start.cast(),
                words,
            }
        }
    }
    pub fn event(&self) -> Event {
        let mut kind = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        let own = unsafe { self.device.create_semaphore(&info, None) }.unwrap();
        Event(own, self.device.clone())
    }
    /// Copies in the queue of the other program, once the event is there.
    pub fn copy_after(&self, event: &Event, value: u64, from: &Memory, to: &Memory) -> Copy {
        let device = &self.device;
        unsafe {
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .command_buffer_count(1);
            let commands = device.allocate_command_buffers(&info).unwrap();
            let begin = vk::CommandBufferBeginInfo::default();
            device.begin_command_buffer(commands[0], &begin).unwrap();
            let region = vk::BufferCopy::default().size(from.words as u64 * 4);
            device.cmd_copy_buffer(commands[0], from.own, to.own, &[region]);
            let after = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            device.cmd_pipeline_barrier(
                commands[0],
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[after],
                &[],
                &[],
            );
            device.end_command_buffer(commands[0]).unwrap();
            let (events, values) = ([event.0], [value]);
            let mut times =
                vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&values);
            let submit = vk::SubmitInfo::default()
                .wait_semaphores(&events)
                .wait_dst_stage_mask(&[vk::PipelineStageFlags::ALL_COMMANDS])
                .command_buffers(&commands)
                .push_next(&mut times);
            let done = device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .unwrap();
            device.queue_submit(self.queue, &[submit], done).unwrap();
            Copy(done, device.clone())
        }
    }
    pub fn name(&self) -> String {
        let own = unsafe { self.instance.get_physical_device_properties(self.physical) };
        let name = own
            .device_name_as_c_str()
            .unwrap_or(CStr::from_bytes_with_nul(b"?\0").unwrap());
        name.to_string_lossy().into_owned()
    }
}

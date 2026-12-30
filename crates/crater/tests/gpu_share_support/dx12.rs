use std::ffi::c_void;

use crater::gpu_share::SharedDevice;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

// `D3D12CreateDevice` with the first graphics card.
#[link(name = "d3d12")]
unsafe extern "system" {
    fn D3D12CreateDevice(
        adapter: *mut c_void,
        level: i32,
        kind: *const windows::core::GUID,
        out: *mut *mut c_void,
    ) -> i32;
}

pub struct Other {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
}
pub struct Memory {
    own: ID3D12Resource,
    start: *mut u32,
    words: usize,
}
pub struct Event(ID3D12Fence);
pub struct Copy {
    done: ID3D12Fence,
    _busy: (ID3D12CommandAllocator, ID3D12GraphicsCommandList),
}

impl Memory {
    pub fn raw(&self) -> *mut c_void {
        self.own.as_raw()
    }
    #[allow(clippy::mut_from_ref)]
    pub fn words(&self) -> &mut [u32] {
        unsafe { std::slice::from_raw_parts_mut(self.start, self.words) }
    }
}
impl Event {
    pub fn raw(&self) -> *mut c_void {
        self.0.as_raw()
    }
    pub fn signal(&self, value: u64) {
        unsafe { self.0.Signal(value) }.unwrap();
    }
}
impl Copy {
    pub fn wait(&self) {
        while unsafe { self.done.GetCompletedValue() } < 1 {
            std::thread::yield_now();
        }
    }
}

impl Other {
    pub fn new() -> Option<Self> {
        let mut raw = std::ptr::null_mut();
        let device = unsafe {
            // Feature level 11.0
            let made =
                D3D12CreateDevice(std::ptr::null_mut(), 0xb000, &ID3D12Device::IID, &mut raw);
            if made < 0 {
                return None;
            }
            ID3D12Device::from_raw(raw)
        };
        let kind = D3D12_COMMAND_QUEUE_DESC::default();
        let queue = unsafe { device.CreateCommandQueue(&kind) }.unwrap();
        Some(Self { device, queue })
    }
    pub fn shared(&self) -> SharedDevice {
        SharedDevice::Dx12(self.device.as_raw())
    }
    pub fn wrong_device(&self) -> Option<SharedDevice> {
        // A queue is no device.
        Some(SharedDevice::Dx12(self.queue.as_raw()))
    }
    /// Memory that both the CPU and the GPU see.
    pub fn buffer(&self, words: usize) -> Memory {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let shape = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: words as u64 * 4,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut own: Option<ID3D12Resource> = None;
        let mut start = std::ptr::null_mut();
        unsafe {
            let none = D3D12_HEAP_FLAG_NONE;
            let state = D3D12_RESOURCE_STATE_COMMON;
            self.device
                .CreateCommittedResource(&heap, none, &shape, state, None, &mut own)
                .unwrap();
            own.as_ref()
                .unwrap()
                .Map(0, None, Some(&mut start))
                .unwrap();
        }
        Memory {
            own: own.unwrap(),
            start: start.cast(),
            words,
        }
    }
    pub fn event(&self) -> Event {
        Event(unsafe { self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap())
    }
    /// Copies in the queue of the other program, once the event is there.
    pub fn copy_after(&self, event: &Event, value: u64, from: &Memory, to: &Memory) -> Copy {
        unsafe {
            let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
            let allocator: ID3D12CommandAllocator =
                self.device.CreateCommandAllocator(kind).unwrap();
            let list: ID3D12GraphicsCommandList = self
                .device
                .CreateCommandList(0, kind, &allocator, None)
                .unwrap();
            list.CopyBufferRegion(&to.own, 0, &from.own, 0, from.words as u64 * 4);
            list.Close().unwrap();
            self.queue.Wait(&event.0, value).unwrap();
            self.queue
                .ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            let done = self.event().0;
            self.queue.Signal(&done, 1).unwrap();
            Copy {
                done,
                _busy: (allocator, list),
            }
        }
    }
}

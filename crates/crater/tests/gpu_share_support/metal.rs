use std::ffi::c_void;

use crater::gpu_share::SharedDevice;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

type Object<T> = Retained<ProtocolObject<T>>;

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

fn raw<T: ?Sized>(object: &Object<T>) -> *mut c_void {
    Retained::as_ptr(object) as *mut c_void
}

pub struct Other {
    device: Object<dyn MTLDevice>,
    queue: Object<dyn MTLCommandQueue>,
}
pub struct Memory(Object<dyn MTLBuffer>);
pub struct Event(Object<dyn MTLSharedEvent>);
pub struct Copy(Object<dyn MTLCommandBuffer>);

impl Memory {
    pub fn raw(&self) -> *mut c_void {
        raw(&self.0)
    }
    #[allow(clippy::mut_from_ref)]
    pub fn words(&self) -> &mut [u32] {
        unsafe {
            std::slice::from_raw_parts_mut(self.0.contents().as_ptr().cast(), self.0.length() / 4)
        }
    }
}
impl Event {
    pub fn raw(&self) -> *mut c_void {
        raw(&self.0)
    }
    pub fn signal(&self, value: u64) {
        self.0.setSignaledValue(value);
    }
}
impl Copy {
    pub fn wait(&self) {
        self.0.waitUntilCompleted();
    }
}

impl Other {
    pub fn new() -> Option<Self> {
        let device = MTLCreateSystemDefaultDevice()?;
        let queue = device.newCommandQueue()?;
        Some(Self { device, queue })
    }
    pub fn shared(&self) -> SharedDevice {
        SharedDevice::Metal(raw(&self.device))
    }
    pub fn wrong_device(&self) -> Option<SharedDevice> {
        Some(SharedDevice::Dx12(raw(&self.device)))
    }
    pub fn buffer(&self, words: usize) -> Memory {
        let options = MTLResourceOptions::StorageModeShared;
        let own = self.device.newBufferWithLength_options(words * 4, options);
        Memory(own.unwrap())
    }
    pub fn event(&self) -> Event {
        Event(self.device.newSharedEvent().unwrap())
    }
    /// Copies in the queue of the other program, once the event is there.
    pub fn copy_after(&self, event: &Event, value: u64, from: &Memory, to: &Memory) -> Copy {
        let commands = self.queue.commandBuffer().unwrap();
        commands.encodeWaitForEvent_value(event.0.as_ref(), value);
        let blit = commands.blitCommandEncoder().unwrap();
        unsafe {
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                &from.0,
                0,
                &to.0,
                0,
                from.0.length(),
            );
        }
        blit.endEncoding();
        commands.commit();
        Copy(commands)
    }
}

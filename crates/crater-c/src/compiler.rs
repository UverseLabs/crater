//! Microsoft's shader compiler, `dxcompiler.dll`, for DirectX 12. With the one
//! that Windows has, opening a GPU takes about 20 seconds instead of 3.
//!
//! wgpu asks Windows for it by name, and Windows looks next to the program. In a
//! NuGet package or a plugin it is next to this library. Windows gives a library
//! that is loaded already to everybody who asks for its name, so it is enough to
//! load it from there first.
use std::ffi::c_void;
use std::sync::Once;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleExW(flags: u32, address: *const c_void, module: *mut *mut c_void) -> i32;
    fn GetModuleFileNameW(module: *mut c_void, name: *mut u16, size: u32) -> u32;
    fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
}

const FROM_ADDRESS: u32 = 4;
const UNCHANGED_COUNT: u32 = 2;

/// Nothing happens when it is not there.
pub(crate) fn load() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let mut own = std::ptr::null_mut();
        let mut path = vec![0u16; 32768];
        let flags = FROM_ADDRESS | UNCHANGED_COUNT;
        // SAFETY: the address is inside of this library, and the size is that
        // of `path`.
        let length = unsafe {
            if GetModuleHandleExW(flags, (&raw const ONCE).cast(), &raw mut own) == 0 {
                return;
            }
            GetModuleFileNameW(own, path.as_mut_ptr(), path.len() as u32) as usize
        };
        let Some(folder) = path[..length]
            .iter()
            .rposition(|unit| *unit == u16::from(b'\\'))
        else {
            return;
        };
        path.truncate(folder + 1);
        path.extend("dxcompiler.dll\0".encode_utf16());
        // SAFETY: the path ends with a zero.
        unsafe { LoadLibraryExW(path.as_ptr(), std::ptr::null_mut(), 0) };
    });
}

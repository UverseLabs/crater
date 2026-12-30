//! Error codes, and the message behind them.
use std::cell::RefCell;
use std::ffi::{CString, c_char};

use crater_bind::Result;
use crater_bind::calls::forms::in_words;
use crater_bind::calls::{guarded, quiet_bugs};
use crater_bind::host::{Error, ErrorKind};

/// What a call returns. `crater_last_error` explains it.
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CraterStatus {
    CRATER_OK = 0,
    /// The operation did not work.
    CRATER_ERROR_FAILED = 1,
    /// An argument or a setting makes no sense.
    CRATER_ERROR_INVALID_INPUT = 2,
    /// A mesh has to be closed for this.
    CRATER_ERROR_OPEN_MESH = 3,
    /// There is no GPU that Crater can use.
    CRATER_ERROR_GPU_UNAVAILABLE = 4,
    /// The GPU stopped, and everything on it is gone. Start a new one.
    CRATER_ERROR_GPU_LOST = 5,
    /// It did not fit into the memory of the GPU.
    CRATER_ERROR_GPU_MEMORY = 6,
    /// The engine cannot do this with something that is only on the GPU.
    CRATER_ERROR_GPU_CHAIN = 7,
    /// The object was closed before.
    CRATER_ERROR_CLOSED = 8,
    /// Crater has a bug. The program can go on.
    CRATER_ERROR_PANIC = 9,
    /// A file could not be read or written.
    CRATER_ERROR_FILE = 10,
}
use CraterStatus::*;

thread_local! {
    static LAST: RefCell<CString> = RefCell::default();
}

/// Why the last call of this thread failed, in UTF-8. Empty when it worked.
/// The text belongs to Crater and stays until the next call of this thread.
#[unsafe(no_mangle)]
pub extern "C" fn crater_last_error() -> *const c_char {
    LAST.with_borrow(|text| text.as_ptr())
}

/// The version of the library, for example `1.1.1`.
#[unsafe(no_mangle)]
pub extern "C" fn crater_version() -> *const c_char {
    const VERSION: &std::ffi::CStr = match std::ffi::CStr::from_bytes_with_nul(
        concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes(),
    ) {
        Ok(text) => text,
        Err(_) => panic!(),
    };
    VERSION.as_ptr()
}

/// Text without zeros inside, which C cannot have.
pub(crate) fn c_text(text: &str) -> CString {
    CString::new(text.replace('\0', " ")).unwrap_or_default()
}

fn tell(status: CraterStatus, text: &str) -> CraterStatus {
    LAST.set(c_text(text));
    status
}

/// An error with its own code.
pub(crate) enum Fail {
    Engine(Error),
    File(String),
}

impl From<Error> for Fail {
    fn from(error: Error) -> Self {
        Self::Engine(error)
    }
}

/// Runs the inside of a function for C. Nothing leaves it but a code.
pub(crate) fn call(work: impl FnOnce() -> std::result::Result<(), Fail>) -> CraterStatus {
    static ONCE: std::sync::Once = std::sync::Once::new();
    // A static library shares the hook with the rest of a Rust program, so
    // only the bugs of this library stay quiet.
    ONCE.call_once(quiet_bugs);
    let done = guarded(|| -> Result<_> { Ok(work()) });
    let error = match done {
        Ok(Ok(())) => return tell(CRATER_OK, ""),
        Ok(Err(Fail::File(text))) => return tell(CRATER_ERROR_FILE, &text),
        Ok(Err(Fail::Engine(error))) | Err(error) => error,
    };
    let status = match error.kind {
        ErrorKind::Failed => CRATER_ERROR_FAILED,
        ErrorKind::Input => CRATER_ERROR_INVALID_INPUT,
        ErrorKind::OpenMesh => CRATER_ERROR_OPEN_MESH,
        ErrorKind::GpuUnavailable => CRATER_ERROR_GPU_UNAVAILABLE,
        ErrorKind::GpuLost => CRATER_ERROR_GPU_LOST,
        ErrorKind::GpuMemory => CRATER_ERROR_GPU_MEMORY,
        ErrorKind::GpuChain | ErrorKind::GpuLimit => CRATER_ERROR_GPU_CHAIN,
        ErrorKind::Closed => CRATER_ERROR_CLOSED,
        ErrorKind::Bug => CRATER_ERROR_PANIC,
    };
    tell(status, &in_words(&error.to_string()))
}

/// Frees an object. Its destructor can have a bug, too.
pub(crate) unsafe fn free<T>(object: *mut T) {
    if !object.is_null() {
        // The caller got it from `give` and hands it back.
        let object = unsafe { Box::from_raw(object) };
        let _ = guarded(|| {
            drop(object);
            Ok(())
        });
    }
}

pub(crate) fn wrong(text: impl Into<String>) -> Error {
    Error::of(ErrorKind::Input, &text.into())
}

/// The object behind a pointer.
pub(crate) unsafe fn object<'a, T>(from: *const T, name: &str) -> Result<&'a T> {
    unsafe { from.as_ref() }.ok_or_else(|| wrong(format!("{name} is NULL")))
}

/// The place for a result, empty until there is one.
pub(crate) unsafe fn place<'a, T>(out: *mut *mut T) -> Result<&'a mut *mut T> {
    let out = unsafe { out.as_mut() }.ok_or_else(|| wrong("the place for the result is NULL"))?;
    *out = std::ptr::null_mut();
    Ok(out)
}

pub(crate) fn give<T>(out: &mut *mut T, value: T) {
    *out = Box::into_raw(Box::new(value));
}

/// `count` numbers of the caller. NULL is fine for none.
pub(crate) unsafe fn list<'a, T>(from: *const T, count: usize, name: &str) -> Result<&'a [T]> {
    if count == 0 {
        return Ok(&[]);
    }
    if from.is_null() {
        return Err(wrong(format!("{name} is NULL")));
    }
    if !from.is_aligned() || count > isize::MAX as usize / size_of::<T>() {
        return Err(wrong(format!("{name} is not a list of {count} numbers")));
    }
    Ok(unsafe { std::slice::from_raw_parts(from, count) })
}

pub(crate) unsafe fn text<'a>(from: *const c_char, name: &str) -> Result<&'a str> {
    if from.is_null() {
        return Err(wrong(format!("{name} is NULL")));
    }
    let text = unsafe { std::ffi::CStr::from_ptr(from) };
    text.to_str()
        .map_err(|_| wrong(format!("{name} is not UTF-8")))
}

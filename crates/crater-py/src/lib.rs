//! Crater for Python. The operations are in `crater-bind`, which the npm
//! package uses, too. This crate passes NumPy arrays in and out without
//! needless copies, releases the GIL, and turns failures into exceptions. The
//! functions that people call are in `packages/python`.
// The settings of the engine are nested deeply.
#![recursion_limit = "512"]
// Python passes settings one by one.
#![allow(clippy::too_many_arguments)]
// An error of wgpu, such as a lost GPU, has to reach Python and not end it.
#[cfg(panic = "abort")]
compile_error!("build with `--profile python`, or with maturin and without `--release`");

use crater_bind::calls::{guarded, quiet_bugs};
use crater_bind::host::{Error, ErrorKind};
use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;

mod arrays;
mod cpu;
mod details;
mod gpu;
mod kept;
mod mesh;
mod ops;
mod values;

create_exception!(
    crater,
    CraterError,
    PyException,
    "An operation did not work."
);
create_exception!(
    crater,
    OpenMeshError,
    CraterError,
    "The mesh has to be closed, but it has holes."
);
create_exception!(
    crater,
    GpuUnavailableError,
    CraterError,
    "There is no GPU that Crater can use."
);
create_exception!(
    crater,
    GpuMemoryError,
    CraterError,
    "It did not fit into the memory of the GPU."
);
create_exception!(
    crater,
    GpuLostError,
    CraterError,
    "The GPU stopped. Make a new `Gpu`."
);

/// Names of settings are written the way of Python, and names of types stay.
fn snake(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 8);
    let (mut before, mut small) = (' ', false);
    for c in text.chars() {
        if !before.is_ascii_alphanumeric() {
            small = c.is_ascii_lowercase();
        }
        if small && c.is_ascii_uppercase() && before.is_ascii_lowercase() {
            out.push('_');
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c);
        }
        before = c;
    }
    out
}

fn raise(error: &Error) -> PyErr {
    let message = snake(&error.to_string());
    match error.kind {
        ErrorKind::Input => PyValueError::new_err(message),
        ErrorKind::GpuChain => {
            let how = "opy it to the CPU first";
            PyValueError::new_err(message.replace(how, "opy it first with .numpy()"))
        }
        ErrorKind::OpenMesh => OpenMeshError::new_err(message),
        ErrorKind::GpuUnavailable => GpuUnavailableError::new_err(message),
        ErrorKind::GpuLost => GpuLostError::new_err(message),
        ErrorKind::GpuMemory => GpuMemoryError::new_err(message),
        ErrorKind::Failed | ErrorKind::Closed | ErrorKind::Bug => CraterError::new_err(message),
    }
}

/// An error on its way to Python, from the engine or from an argument.
pub struct Fail(PyErr);

impl From<Error> for Fail {
    fn from(error: Error) -> Self {
        Self(raise(&error))
    }
}
impl From<PyErr> for Fail {
    fn from(error: PyErr) -> Self {
        Self(error)
    }
}
impl From<Fail> for PyErr {
    fn from(error: Fail) -> Self {
        error.0
    }
}

/// Runs long work while other Python threads go on.
fn unlocked<T: Send>(
    py: Python<'_>,
    work: impl FnOnce() -> crater_bind::Result<T> + Send,
) -> PyResult<T> {
    py.detach(|| guarded(work)).map_err(|error| raise(&error))
}

#[pymodule]
fn _crater(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    // The exception tells everything. This library has a hook of its own, so
    // this does not touch others.
    quiet_bugs();
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("CraterError", py.get_type::<CraterError>())?;
    m.add("OpenMeshError", py.get_type::<OpenMeshError>())?;
    m.add("GpuUnavailableError", py.get_type::<GpuUnavailableError>())?;
    m.add("GpuMemoryError", py.get_type::<GpuMemoryError>())?;
    m.add("GpuLostError", py.get_type::<GpuLostError>())?;
    m.add_class::<mesh::Mesh>()?;
    m.add_class::<mesh::BooleanResult>()?;
    m.add_class::<gpu::Gpu>()?;
    m.add_class::<gpu::GpuMesh>()?;
    m.add_class::<kept::GpuArray>()?;
    m.add_class::<kept::Kept>()?;
    m.add_class::<gpu::Preview>()?;
    ops::register(m)?;
    details::register(m)?;
    cpu::register(m)
}

//! Crater for C, and for every language that can call C.
//!
//! `crater-bind` does the work and has the operations by name. Here they get
//! types: handles, structs and error codes. `generated.rs`, the header and the
//! low-level C# code come from the table in `crater-c-gen`.
#![deny(unsafe_op_in_unsafe_fn)]
// Every function here takes pointers from C. The header says what they need.
#![allow(clippy::missing_safety_doc)]

#[cfg(all(panic = "abort", not(debug_assertions), not(doc)))]
compile_error!("a bug must not end the program: build with `--profile c`");

mod ask;
#[cfg(all(windows, feature = "dx12"))]
mod compiler;
mod details;
mod generated;
mod gpu;
mod gpu_share;
mod mesh;
mod status;
mod value;

pub use details::*;
pub use generated::*;
pub use gpu::*;
pub use gpu_share::*;
pub use mesh::*;
pub use status::*;
pub use value::*;

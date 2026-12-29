//! What the other language is made of. On the web these are JavaScript's own
//! types; everywhere else plain Rust types with the same names, which a
//! binding turns into its own values without copying large arrays.
#[cfg(target_arch = "wasm32")]
mod web;
#[cfg(target_arch = "wasm32")]
pub use web::*;

#[cfg(not(target_arch = "wasm32"))]
mod native;
#[cfg(not(target_arch = "wasm32"))]
pub use native::*;

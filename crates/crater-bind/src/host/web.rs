use crater::Mesh;
use crater::mesh_io::MeshIoLimits;
pub use js_sys::{Array, Float32Array, Float64Array, Int32Array, Uint8Array, Uint32Array};
use js_sys::{Object, Reflect};
pub use std::cell::OnceCell;
#[cfg(feature = "gpu-core")]
pub use std::cell::{RefCell, RefMut};
#[cfg(feature = "gpu-core")]
pub use std::rc::Rc;
use wasm_bindgen::JsCast;
pub use wasm_bindgen::prelude::wasm_bindgen;
pub use wasm_bindgen::{JsError as Error, JsValue as Value};

/// Builds a JavaScript object.
pub struct Reply(Object);

impl Reply {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self(Object::new())
    }
    pub fn put(&self, name: &str, value: impl Into<Value>) {
        // Setting a field of a fresh object cannot fail.
        let _ = Reflect::set(&self.0, &name.into(), &value.into());
    }
    pub fn value(&self) -> Value {
        self.0.clone().into()
    }
    /// The `MeshData` of the package.
    pub fn of_mesh(mesh: &Mesh) -> Self {
        crate::ops::copied_mesh(mesh)
    }
}

pub(crate) fn field(object: &Value, name: &str) -> Option<Value> {
    if !object.is_object() {
        return None;
    }
    let value = Reflect::get(object, &name.into()).ok()?;
    (!value.is_undefined() && !value.is_null()).then_some(value)
}

pub(crate) fn has_fields(object: &Value) -> bool {
    object.dyn_ref::<Object>().is_some_and(|object| {
        Object::keys(object)
            .iter()
            .any(|key| !Reflect::get(object, &key).is_ok_and(|value| value.is_undefined()))
    })
}

pub(crate) fn whole_numbers(value: Value) -> Option<Vec<u32>> {
    let array = value.dyn_into::<Uint32Array>().ok()?;
    Some(array.to_vec())
}

pub(crate) fn numbers(value: Value) -> Option<Vec<f64>> {
    let array = value.dyn_into::<Float64Array>().ok()?;
    Some(array.to_vec())
}

/// WebAssembly has one thread here.
pub(crate) fn threads() -> usize {
    1
}

/// The caller chose the file, so there is room for about five million
/// triangles. The engine's own defaults for WebAssembly are smaller.
pub(crate) fn file_limits() -> MeshIoLimits {
    MeshIoLimits {
        max_input_bytes: 256 << 20,
        max_output_bytes: 512 << 20,
        max_working_bytes: 1 << 30,
        max_vertices: 16_000_000,
        max_triangles: 5_500_000,
        ..Default::default()
    }
}

/// The `GPUBuffer` behind a buffer.
#[cfg(feature = "gpu-core")]
pub(crate) fn buffer(buffer: &wgpu::Buffer) -> crate::Result<Value> {
    let buffer = buffer.as_webgpu();
    let buffer = buffer.ok_or_else(|| crate::err("WebGPU is not available"))?;
    Ok(buffer.clone().into())
}

/// Waits until the CPU can read `copy`.
#[cfg(feature = "gpu-core")]
pub(crate) async fn mapped(_device: &wgpu::Device, copy: &wgpu::Buffer) -> crate::Result<()> {
    let mapped = js_sys::Promise::new(&mut |resolve, reject| {
        copy.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = match result {
                Ok(()) => resolve.call0(&Value::NULL),
                Err(error) => reject.call1(&Value::NULL, &error.to_string().into()),
            };
        });
    });
    let mapped = wasm_bindgen_futures::JsFuture::from(mapped).await;
    mapped.map_err(|_| crate::err("GPU execution failed: a buffer could not be read"))?;
    Ok(())
}

pub(crate) fn input_error(message: &str) -> Error {
    Error::new(message)
}

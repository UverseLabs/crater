use std::fmt;
#[cfg(feature = "gpu-core")]
pub use std::sync::Arc as Rc;
pub use std::sync::OnceLock as OnceCell;

use crater::Mesh;
use crater::mesh_io::MeshIoLimits;
pub use crater_bind_macros::wasm_bindgen;
#[cfg(feature = "gpu-core")]
pub use parking_lot::MappedMutexGuard as RefMut;
use parking_lot::Mutex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// The operation did not work.
    Failed,
    /// A setting or an argument that makes no sense.
    Input,
    /// A mesh had to be closed.
    OpenMesh,
    /// There is no GPU that Crater can use.
    GpuUnavailable,
    /// The GPU stopped, and everything on it is gone.
    GpuLost,
    /// It did not fit into the memory of the GPU.
    GpuMemory,
    /// The engine cannot do this with something that is only on the GPU.
    GpuChain,
    /// The same, but it depends on the mesh or a setting.
    GpuLimit,
    /// Something was closed before.
    Closed,
    /// The engine stopped where it never should.
    Bug,
}

/// What went wrong, in words for the caller.
#[derive(Clone, Debug)]
pub struct Error {
    pub kind: ErrorKind,
    message: String,
}

impl Error {
    pub fn new(message: &str) -> Self {
        Self::of(ErrorKind::Failed, message)
    }
    pub fn of(kind: ErrorKind, message: &str) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

pub(crate) fn input_error(message: &str) -> Error {
    Error::of(ErrorKind::Input, message)
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

/// A cell that several threads can hold. The callers take one at a time.
#[cfg(feature = "gpu-core")]
#[derive(Default)]
pub struct RefCell<T>(Mutex<T>);

#[cfg(feature = "gpu-core")]
impl<T> RefCell<T> {
    pub fn new(value: T) -> Self {
        Self(Mutex::new(value))
    }
    pub fn borrow(&self) -> RefMut<'_, T> {
        self.borrow_mut()
    }
    pub fn borrow_mut(&self) -> RefMut<'_, T> {
        parking_lot::MutexGuard::map(self.0.lock(), |value| value)
    }
}

pub type Fields = Vec<(String, Value)>;

/// A value for the other language, or one of its settings.
#[derive(Clone, Debug)]
pub enum Value {
    Null,
    Bool(bool),
    Number(f64),
    Text(String),
    Float32(Vec<f32>),
    Float64(Vec<f64>),
    Int32(Vec<i32>),
    Uint32(Vec<u32>),
    Uint8(Vec<u8>),
    List(Vec<Value>),
    Object(Fields),
    Mesh(Mesh),
    #[cfg(feature = "gpu-core")]
    Buffer(wgpu::Buffer),
}

impl Value {
    pub const NULL: Value = Value::Null;

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(number) => Some(*number),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(flag) => Some(*flag),
            _ => None,
        }
    }
    pub fn as_string(&self) -> Option<String> {
        match self {
            Self::Text(text) => Some(text.clone()),
            _ => None,
        }
    }
    pub fn is_object(&self) -> bool {
        matches!(self, Self::Object(_))
    }
}

macro_rules! arrays {
    ($($name:ident $type:ty, $kind:ident;)*) => {$(
        /// Numbers of one type, owned by whoever gets them.
        #[derive(Clone, Debug)]
        pub struct $name(pub Vec<$type>);
        impl From<&[$type]> for $name {
            fn from(values: &[$type]) -> Self {
                Self(values.to_vec())
            }
        }
        impl From<$name> for Value {
            fn from(array: $name) -> Self {
                Self::$kind(array.0)
            }
        }
        impl $name {
            pub fn new_with_length(length: u32) -> Self {
                Self(vec![Default::default(); length as usize])
            }
        }
    )*};
}
arrays! {
    Float32Array f32, Float32;
    Float64Array f64, Float64;
    Int32Array i32, Int32;
    Uint32Array u32, Uint32;
    Uint8Array u8, Uint8;
}

macro_rules! numbers {
    ($($type:ty)*) => {$(
        impl From<$type> for Value {
            fn from(number: $type) -> Self {
                Self::Number(number as f64)
            }
        }
    )*};
}
numbers! { f32 f64 u32 i32 u8 usize }

impl From<bool> for Value {
    fn from(flag: bool) -> Self {
        Self::Bool(flag)
    }
}
impl From<&str> for Value {
    fn from(text: &str) -> Self {
        Self::Text(text.into())
    }
}

/// A list of values.
pub struct Array(Vec<Value>);

impl FromIterator<Value> for Array {
    fn from_iter<I: IntoIterator<Item = Value>>(values: I) -> Self {
        Self(values.into_iter().collect())
    }
}
impl From<Array> for Value {
    fn from(array: Array) -> Self {
        Self::List(array.0)
    }
}

/// Collects the fields of a result.
#[derive(Default)]
pub struct Reply(Mutex<Fields>);

impl Reply {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn put(&self, name: &str, value: impl Into<Value>) {
        self.0.lock().push((name.into(), value.into()));
    }
    /// Everything so far. It moves out, because arrays can be large.
    pub fn value(&self) -> Value {
        Value::Object(std::mem::take(&mut self.0.lock()))
    }
    /// The mesh itself, so nothing is copied.
    pub fn of_mesh(mesh: &Mesh) -> Self {
        Self(Mutex::new(vec![("mesh".into(), Value::Mesh(mesh.clone()))]))
    }
}

pub(crate) fn field(object: &Value, name: &str) -> Option<Value> {
    let Value::Object(fields) = object else {
        return None;
    };
    let (_, value) = fields.iter().find(|(known, _)| known == name)?;
    (!matches!(value, Value::Null)).then(|| value.clone())
}

pub(crate) fn has_fields(object: &Value) -> bool {
    matches!(object, Value::Object(fields) if !fields.is_empty())
}

pub(crate) fn whole_numbers(value: Value) -> Option<Vec<u32>> {
    match value {
        Value::Uint32(values) => Some(values),
        _ => None,
    }
}

pub(crate) fn numbers(value: Value) -> Option<Vec<f64>> {
    match value {
        Value::Float64(values) => Some(values),
        _ => None,
    }
}

pub(crate) fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |count| count.get())
}

/// Room for files up to 8 GB and 200 million triangles. The engine's own
/// defaults guard servers against files from strangers.
pub(crate) fn file_limits() -> MeshIoLimits {
    MeshIoLimits {
        max_input_bytes: 8 << 30,
        max_output_bytes: 16 << 30,
        max_working_bytes: 32 << 30,
        max_vertices: 600_000_000,
        max_triangles: 200_000_000,
        ..Default::default()
    }
}

#[cfg(feature = "gpu-core")]
pub(crate) fn buffer(buffer: &wgpu::Buffer) -> crate::Result<Value> {
    Ok(Value::Buffer(buffer.clone()))
}

/// Waits until the CPU can read `copy`.
#[cfg(feature = "gpu-core")]
pub(crate) async fn mapped(device: &wgpu::Device, copy: &wgpu::Buffer) -> crate::Result<()> {
    let (tell, told) = futures_channel::oneshot::channel();
    copy.map_async(wgpu::MapMode::Read, .., move |result| {
        let _ = tell.send(result);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(crate::err)?;
    match told.await {
        Ok(Ok(())) => Ok(()),
        _ => Err(crate::err(
            "GPU execution failed: a buffer could not be read",
        )),
    }
}

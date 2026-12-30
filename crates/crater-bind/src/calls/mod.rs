//! Everything that a binding needs around the operations: arguments by name,
//! meshes in their places, Booleans of many meshes, and the GPU with results
//! that come back or stay there. `crater-py` and `crater-c` only turn their
//! own types into these.
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
#[cfg(feature = "gpu-core")]
use std::sync::{
    Weak,
    atomic::{AtomicU64, Ordering},
};

use crater::Mat4;
#[cfg(feature = "gpu-core")]
use parking_lot::Mutex;

use crate::host::Error;
use crate::{MeshHandle, Result};

pub mod cuts;
pub mod forms;
#[cfg(feature = "gpu-core")]
pub mod gpu;
#[cfg(feature = "gpu-core")]
pub mod gpu_ops;
#[cfg(feature = "gpu-core")]
pub mod kept;
pub mod ops;

/// A mesh with what everything that works with it shares.
pub struct Shared {
    pub handle: Arc<MeshHandle>,
    #[cfg(feature = "gpu-core")]
    pub(crate) number: u64,
    /// Where the GPU holds something for this mesh, which goes with it.
    #[cfg(feature = "gpu-core")]
    pub(crate) gpus: Mutex<Vec<Weak<gpu::Gpu>>>,
}

impl Shared {
    pub fn new(handle: Arc<MeshHandle>) -> Arc<Self> {
        #[cfg(feature = "gpu-core")]
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Arc::new(Self {
            handle,
            #[cfg(feature = "gpu-core")]
            number: NEXT.fetch_add(1, Ordering::Relaxed),
            #[cfg(feature = "gpu-core")]
            gpus: Mutex::default(),
        })
    }

    pub fn mesh(&self) -> &crater::Mesh {
        self.handle.mesh()
    }

    /// For operations that need something to work on.
    pub fn full(self: &Arc<Self>) -> Result<Arc<Self>> {
        if self.mesh().triangle_count() == 0 {
            return Err(crate::bad("the mesh has no triangles"));
        }
        Ok(self.clone())
    }
}

#[cfg(feature = "gpu-core")]
impl Drop for Shared {
    fn drop(&mut self) {
        for gpu in self.gpus.get_mut().drain(..) {
            if let Some(gpu) = gpu.upgrade() {
                gpu.forget(self.number);
            }
        }
    }
}

/// A mesh in its place.
#[derive(Clone)]
pub struct Placed {
    pub mesh: Arc<Shared>,
    pub matrix: Mat4,
}

/// Which defects the caller refuses. `angle` is the one of creases.
#[derive(Clone, Default)]
pub struct Checks {
    pub defects: Vec<String>,
    pub angle: f64,
}

impl Checks {
    pub fn run(&self, mesh: &MeshHandle) -> Result<()> {
        if self.defects.is_empty() {
            return Ok(());
        }
        mesh.refuse(self.defects.clone(), self.angle)
    }
}

type Got<T, C> = std::result::Result<T, <C as Call>::Fail>;

/// The meshes and arguments of a call, by the names in `ops.rs`. A binding
/// checks the types of its own language here.
pub trait Call {
    type Fail: From<Error>;

    /// The only mesh. It has triangles.
    fn one(&self) -> Got<Arc<Shared>, Self>;
    /// All meshes, each in its place.
    fn placed(&self) -> Got<Vec<Placed>, Self>;

    fn number(&self, name: &str) -> Got<f64, Self>;
    fn maybe_number(&self, name: &str) -> Got<Option<f64>, Self>;
    fn count(&self, name: &str) -> Got<u32, Self>;
    fn flag(&self, name: &str) -> Got<bool, Self>;
    fn text(&self, name: &str) -> Got<String, Self>;
    fn maybe_text(&self, name: &str) -> Got<Option<String>, Self>;
    /// Rows of finite numbers.
    fn rows<const N: usize>(&self, name: &str) -> Got<Vec<f32>, Self>;
    /// The same, but the engine decides about numbers that are not finite.
    fn any_rows<const N: usize>(&self, name: &str) -> Got<Vec<f32>, Self>;
    fn wide_rows<const N: usize>(&self, name: &str) -> Got<Vec<f64>, Self>;
    /// Rows of three, or the vertices of a mesh.
    fn points(&self, name: &str) -> Got<Vec<f32>, Self>;
    fn any_points(&self, name: &str) -> Got<Vec<f32>, Self>;
    /// Three numbers.
    fn place(&self, name: &str) -> Got<Vec<f64>, Self>;
    fn doubles(&self, name: &str) -> Got<Vec<f64>, Self>;
    fn floats(&self, name: &str) -> Got<Vec<f32>, Self>;
    fn maybe_floats(&self, name: &str) -> Got<Option<Vec<f32>>, Self>;
    fn uints(&self, name: &str) -> Got<Vec<u32>, Self>;
    /// Column after column. No movement when it is missing.
    fn matrix(&self, name: &str) -> Got<Vec<f32>, Self>;
    /// Start and direction, one after the other for each ray.
    fn rays(&self) -> Got<Vec<f32>, Self> {
        let (from, to) = (self.rows::<3>("origins")?, self.rows::<3>("directions")?);
        if from.len() != to.len() {
            let (from, to) = (from.len() / 3, to.len() / 3);
            let text = format!("there are {from} origins and {to} directions");
            return Err(crate::bad(text).into());
        }
        let pairs = from.as_chunks::<3>().0.iter().zip(to.as_chunks::<3>().0);
        Ok(pairs
            .flat_map(|(from, to)| [*from, *to])
            .flatten()
            .collect())
    }

    /// How the caller writes this setting, for messages.
    fn set(&self, name: &str, value: bool) -> String;
}

thread_local! {
    /// Where the last bug of this thread is.
    static PLACE: Cell<Option<String>> = const { Cell::new(None) };
}

/// From here on a bug prints nothing, because its error tells everything.
/// Only for libraries with a hook of their own, so that it touches no others.
pub fn quiet_bugs() {
    std::panic::set_hook(Box::new(|info| {
        PLACE.set(info.location().map(ToString::to_string));
    }));
}

pub(crate) fn bug(reason: &(dyn std::any::Any + Send)) -> Error {
    let text = reason.downcast_ref::<String>().map(String::as_str);
    let text = text.or_else(|| reason.downcast_ref::<&str>().copied());
    let place = PLACE.take().unwrap_or_default();
    let text = text.unwrap_or("it stopped without a reason");
    Error::of(
        crate::host::ErrorKind::Bug,
        &format!("Crater has a bug here, please report it: {text} ({place})"),
    )
}

/// Runs work, and turns a bug into an error.
pub fn guarded<T>(work: impl FnOnce() -> Result<T>) -> Result<T> {
    catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|reason| Err(bug(&*reason)))
}

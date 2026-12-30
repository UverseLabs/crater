//! A connection to the GPU, with results in ordinary memory or in the memory
//! of the GPU.
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::sync::Arc;

use crater::gpu_mesh_query::GpuRefittableMeshQuery;
use crater::gpu_share::{SharedDevice, SharedEvent};
use crater::{Mat4, Mesh as EngineMesh, MeshAttributes, wgpu};
use parking_lot::{Mutex, RwLock};
use pollster::block_on;

use super::cuts::{Job, Left};
use super::gpu_ops::{self, Got, Start, no_chain};
use super::kept::{Contents, Held, Kept, finished, finished_all};
use super::ops::{Out, nearest_points, ray_hits};
use super::{Call, Checks, Shared, bug, guarded};
use crate::finish::{Repaired, finish};
use crate::gpu::GpuBooleanEngine;
use crate::gpu_mesh::{GpuMeshCache, GpuMeshEngine};
use crate::gpu_ops::GpuArrays;
use crate::gpu_ops::live::LiveBoolean;
use crate::gpu_ops::share::{Format, Place};
use crate::host::{Error, ErrorKind, Fields, Value};
use crate::reports;
use crate::{MeshHandle, Result};

/// So many operations wait for the GPU at the same time.
const TOGETHER: usize = 256;

pub struct Engines {
    pub boolean: GpuBooleanEngine,
    pub mesh: GpuMeshEngine,
}

pub(super) fn closed(what: &str) -> Error {
    Error::of(ErrorKind::Closed, &format!("this {what} was closed"))
}

/// A connection to the GPU. Everything that it made holds on to it.
pub struct Gpu {
    /// Several threads can work at once. What the engine shares between
    /// operations has a lock of its own. Closing waits for all of them.
    engines: RwLock<Option<Arc<Engines>>>,
    /// Held by the one thread that works on many meshes at once.
    together: Mutex<()>,
    /// What the GPU holds for each mesh, by the number of the mesh.
    prepared: Mutex<HashMap<u64, Arc<GpuMeshCache>>>,
}

impl Gpu {
    pub fn forget(&self, mesh: u64) {
        let gone = self.prepared.lock().remove(&mesh);
        drop(gone);
    }

    pub fn prepared(self: &Arc<Self>, mesh: &Shared) -> Arc<GpuMeshCache> {
        let mut all = self.prepared.lock();
        let own = all.entry(mesh.number).or_insert_with(|| {
            mesh.gpus.lock().push(Arc::downgrade(self));
            Arc::default()
        });
        own.clone()
    }

    /// Runs work on the GPU. Whatever the driver reports meanwhile belongs to
    /// this work.
    pub fn run<T>(&self, work: impl FnOnce(&Engines) -> Result<T>) -> Result<T> {
        let engines = self.engines.read();
        let Some(engines) = &*engines else {
            return Err(closed("Gpu"));
        };
        if let Some(text) = engines.mesh.lost() {
            return Err(lost(&text));
        }
        let device = engines.boolean.device();
        let scopes = [
            wgpu::ErrorFilter::Internal,
            wgpu::ErrorFilter::OutOfMemory,
            wgpu::ErrorFilter::Validation,
        ]
        .map(|filter| device.push_error_scope(filter));
        let result = catch_unwind(AssertUnwindSafe(|| work(engines)));
        let mut fault = None;
        for scope in scopes.into_iter().rev() {
            fault = block_on(scope.pop()).or(fault);
        }
        if fault.is_some() || !matches!(result, Ok(Ok(_))) {
            // A lost GPU answers with all kinds of errors.
            let _ = device.poll(wgpu::PollType::Poll);
            if let Some(text) = engines.mesh.lost() {
                return Err(lost(&text));
            }
        }
        match &fault {
            Some(wgpu::Error::OutOfMemory { .. }) => return Err(no_room("")),
            Some(fault) => return Err(explained(&fault.to_string())),
            None => {}
        }
        match result {
            Ok(result) => result.map_err(|error| {
                if is_full(&error.to_string()) {
                    return no_room(&error.to_string());
                }
                error
            }),
            Err(reason) => Err(bug(&*reason)),
        }
    }
}

/// The driver and the engine tell in words only that memory ran out.
fn is_full(text: &str) -> bool {
    let words = text.to_lowercase();
    let signs = [
        "out of memory",
        "outofmemory",
        "not enough memory",
        "greater than the maximum buffer size",
        "exceeds the gpu",
        "exceeds the device",
    ];
    signs.iter().any(|sign| words.contains(sign))
}

fn explained(text: &str) -> Error {
    // The cause is in the last line. DirectX ends its text with a zero.
    let blank = |c: char| c.is_whitespace() || c.is_control();
    let mut cause = text.lines().map(|line| line.trim_matches(blank));
    let cause = cause.rfind(|line| !line.is_empty());
    let cause = cause.unwrap_or(text);
    if is_full(text) {
        return no_room(cause);
    }
    Error::new(&format!("the GPU failed: {cause}"))
}

fn lost(text: &str) -> Error {
    Error::of(
        ErrorKind::GpuLost,
        &format!("the GPU is gone, so make a new Gpu: {text}"),
    )
}

fn no_room(text: &str) -> Error {
    let more = if text.is_empty() { "" } else { ": " };
    Error::of(
        ErrorKind::GpuMemory,
        &format!("the GPU has not enough memory for this{more}{text}"),
    )
}

impl Engines {
    /// Copies parts of buffers, in bytes, and hands them to `read`.
    pub fn download(
        &self,
        parts: &[(&wgpu::Buffer, usize)],
        mut read: impl FnMut(usize, &[u8]),
    ) -> Result<()> {
        let sizes = parts
            .iter()
            .map(|(_, size)| size.next_multiple_of(4) as u64);
        let total: u64 = sizes.clone().sum();
        if total == 0 {
            (0..parts.len()).for_each(|i| read(i, &[]));
            return Ok(());
        }
        let (device, queue) = (self.boolean.device(), self.boolean.queue());
        let copy = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Crater download"),
            size: total,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut at = 0;
        for ((buffer, _), size) in parts.iter().zip(sizes) {
            if size > 0 {
                encoder.copy_buffer_to_buffer(buffer, 0, &copy, at, size);
            }
            at += size;
        }
        queue.submit([encoder.finish()]);
        let failed = |text: String| Error::new(&format!("a result could not be read: {text}"));
        let (tell, told) = std::sync::mpsc::channel();
        copy.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = tell.send(result);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| failed(error.to_string()))?;
        match told.recv() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => return Err(failed(error.to_string())),
            Err(_) => return Err(failed("the device is lost".into())),
        }
        let mapped = copy.slice(..).get_mapped_range();
        let mapped = mapped.map_err(|error| failed(error.to_string()))?;
        let mut at = 0;
        for (i, (_, size)) in parts.iter().enumerate() {
            read(i, &mapped[at..at + size]);
            at += size.next_multiple_of(4);
        }
        Ok(())
    }

    /// The mesh in these buffers, without the vertices that nothing uses.
    pub fn mesh(&self, arrays: &GpuArrays, trim: bool) -> Result<EngineMesh> {
        let parts: Vec<_> = arrays
            .parts()
            .iter()
            .map(|part| (&part.2, part.3 * 4))
            .collect();
        let mut found = Channels::default();
        self.download(&parts, |i, bytes| {
            let words = || bytemuck::pod_collect_to_vec::<u8, u32>(bytes);
            match arrays.parts()[i].0 {
                "positions" => found.positions = bytemuck::pod_collect_to_vec(bytes),
                "indices" => found.indices = bytemuck::pod_collect_to_vec(bytes),
                "normals" => found.normals = Some(bytemuck::pod_collect_to_vec(bytes)),
                "tangents" => found.tangents = Some(bytemuck::pod_collect_to_vec(bytes)),
                "uvs" => found.uvs = Some(bytemuck::pod_collect_to_vec(bytes)),
                "colors" => found.colors = Some(bytemuck::pod_collect_to_vec(bytes)),
                "materials" => found.materials = Some(words()),
                _ => {}
            }
        })?;
        found.mesh(trim)
    }
}

/// What is left to do with a mesh that comes back.
#[derive(Clone, Copy)]
pub enum Tidy {
    None,
    /// Leave out the vertices that nothing uses.
    Trim,
    /// Join equal vertices.
    Weld,
}

/// A result where it should be.
enum Done {
    Plain(Out),
    /// A mesh, and what else there is about it.
    Mesh(GpuArrays, Tidy, Fields, bool),
    Many(Vec<GpuArrays>, bool),
    Sides([Option<GpuArrays>; 2], bool),
    Kept(Contents, bool),
}

fn is_mesh(arrays: &GpuArrays) -> bool {
    arrays.parts().iter().any(|part| part.0 == "positions")
}

fn fields_of(arrays: &GpuArrays) -> Fields {
    match arrays.fields() {
        Value::Object(fields) => fields,
        _ => Vec::new(),
    }
}

/// Takes the mesh out of a value.
fn mesh_of(value: &mut Value) -> Option<EngineMesh> {
    match value {
        Value::Mesh(mesh) => Some(mesh.clone()),
        Value::Object(fields) => {
            let at = fields
                .iter()
                .position(|(_, v)| matches!(v, Value::Mesh(_)))?;
            match fields.remove(at).1 {
                Value::Mesh(mesh) => Some(mesh),
                _ => None,
            }
        }
        _ => None,
    }
}

impl Engines {
    fn tidied(&self, arrays: &GpuArrays, tidy: Tidy) -> Result<EngineMesh> {
        let mesh = self.mesh(arrays, matches!(tidy, Tidy::Trim))?;
        if !matches!(tidy, Tidy::Weld) || mesh.triangle_count() == 0 {
            return Ok(mesh);
        }
        let mut joined = MeshHandle::from_mesh(mesh).weld(0.0, &Value::Object(Vec::new()))?;
        mesh_of(&mut joined).ok_or_else(|| Error::new("the result has no mesh"))
    }

    /// A buffer with this content.
    pub fn send(&self, bytes: &[u8]) -> wgpu::Buffer {
        use wgpu::BufferUsages as Usage;
        let buffer = self
            .boolean
            .device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("Crater upload"),
                size: bytes.len().next_multiple_of(4).max(4) as u64,
                usage: Usage::STORAGE
                    | Usage::VERTEX
                    | Usage::INDEX
                    | Usage::COPY_SRC
                    | Usage::COPY_DST,
                mapped_at_creation: false,
            });
        let (whole, rest) = bytes.split_at(bytes.len() / 4 * 4);
        let queue = self.boolean.queue();
        queue.write_buffer(&buffer, 0, whole);
        if !rest.is_empty() {
            let mut last = [0; 4];
            last[..rest.len()].copy_from_slice(rest);
            queue.write_buffer(&buffer, whole.len() as u64, &last);
        }
        buffer
    }

    /// Brings a result to where it should be.
    fn settle(&self, got: Got, keep: bool) -> Result<Done> {
        if keep {
            return self.stay(got);
        }
        Ok(Done::Plain(match got {
            Got::Plain(out) => out,
            Got::Arrays(arrays, _) if is_mesh(&arrays) => {
                let mesh = self.mesh(&arrays, false)?;
                let mut fields = fields_of(&arrays);
                fields.retain(|(name, _)| name != "uploaded");
                fields.insert(0, ("mesh".into(), Value::Mesh(mesh)));
                Out::Value(Value::Object(fields))
            }
            Got::Arrays(arrays, _) => Out::Value(finished(self, &Contents::of_arrays(arrays)?)?),
            Got::Hits(hits) => Out::Value(finished(self, &Contents::of(Held::Hits(hits))?)?),
            Got::Nearest(near) => Out::Value(finished(self, &Contents::of(Held::Nearest(near))?)?),
            Got::Inside(near) => Out::Value(finished(self, &Contents::of(Held::Inside(near))?)?),
            Got::Sides(sides) => {
                let mut both = Fields::new();
                for (name, side) in ["front", "back"].into_iter().zip(sides) {
                    let mesh = side.map(|side| self.mesh(&side, false)).transpose()?;
                    both.push((name.into(), mesh.map_or(Value::Null, Value::Mesh)));
                }
                Out::Value(Value::Object(both))
            }
            Got::Many(_) => unreachable!("made only for results that stay"),
        }))
    }

    /// The same for many results. Those that come back share one copy.
    fn settle_all(&self, got: Vec<Got>, keep: bool) -> Result<Vec<Done>> {
        let plain = |got: &Got| matches!(got, Got::Arrays(arrays, _) if !is_mesh(arrays));
        let found = |got: &Got| matches!(got, Got::Hits(_) | Got::Nearest(_) | Got::Inside(_));
        if !keep && got.iter().all(found) {
            let reads = got.iter().map(|got| {
                Box::pin(async move {
                    Ok(match got {
                        Got::Hits(hits) => ray_hits(&hits.read().await?.0),
                        Got::Nearest(near) => nearest_points(&near.read().await?.0),
                        Got::Inside(near) => near.inside().await?.into(),
                        _ => unreachable!("checked above"),
                    })
                }) as Pin<Box<dyn Future<Output = Result<Value>> + '_>>
            });
            let all = block_on(gpu_ops::together(reads.collect())).into_iter();
            return all
                .map(|value| Ok(Done::Plain(Out::Value(value?))))
                .collect();
        }
        if keep || !got.iter().all(plain) {
            return got.into_iter().map(|got| self.settle(got, keep)).collect();
        }
        let mut contents = Vec::with_capacity(got.len());
        for got in got {
            if let Got::Arrays(arrays, _) = got {
                contents.push(Contents::of_arrays(arrays)?);
            }
        }
        let all = finished_all(self, &contents)?.into_iter();
        Ok(all.map(|value| Done::Plain(Out::Value(value))).collect())
    }

    fn stay(&self, got: Got) -> Result<Done> {
        Ok(match got {
            Got::Arrays(arrays, loose) if is_mesh(&arrays) => {
                let mut fields = fields_of(&arrays);
                let on_cpu = |(name, value): &(String, Value)| {
                    name == "uploaded" && matches!(value, Value::Bool(true))
                };
                let uploaded = fields.iter().any(on_cpu);
                fields.retain(|(name, _)| name != "uploaded");
                let tidy = if loose { Tidy::Weld } else { Tidy::None };
                Done::Mesh(arrays, tidy, fields, uploaded)
            }
            Got::Arrays(arrays, _) => Done::Kept(Contents::of_arrays(arrays)?, false),
            Got::Hits(hits) => Done::Kept(Contents::of(Held::Hits(hits))?, false),
            Got::Nearest(near) => Done::Kept(Contents::of(Held::Nearest(near))?, false),
            Got::Inside(near) => Done::Kept(Contents::of(Held::Inside(near))?, false),
            Got::Many(all) => Done::Many(all, false),
            Got::Sides(sides) => Done::Sides(sides, false),
            Got::Plain(Out::Mesh(mesh)) => {
                Done::Mesh(self.mesh.upload(mesh.mesh()), Tidy::None, Vec::new(), true)
            }
            Got::Plain(Out::Lines(lines)) => {
                Done::Kept(Contents::upload(self, Held::Lines(Arc::new(lines))), true)
            }
            // Nothing was found.
            Got::Plain(Out::Value(Value::Null)) => Done::Plain(Out::Value(Value::Null)),
            Got::Plain(Out::Value(mut value)) => {
                if let Value::Object(fields) = &mut value
                    && fields.iter().any(|(name, _)| name == "front")
                {
                    let mut side = |name: &str| {
                        let own = fields.iter_mut().find(|(own, _)| own == name)?;
                        mesh_of(&mut own.1).map(|mesh| self.mesh.upload(&mesh))
                    };
                    return Ok(Done::Sides([side("front"), side("back")], true));
                }
                match mesh_of(&mut value) {
                    Some(mesh) => {
                        let fields = match value {
                            Value::Object(fields) => fields,
                            _ => Vec::new(),
                        };
                        Done::Mesh(self.mesh.upload(&mesh), Tidy::None, fields, true)
                    }
                    None => Done::Kept(Contents::upload(self, Held::Value(value)), true),
                }
            }
        })
    }
}

/// A mesh on its way back.
#[derive(Default)]
struct Channels {
    positions: Vec<[f32; 3]>,
    indices: Vec<[u32; 3]>,
    normals: Option<Vec<[f32; 3]>>,
    tangents: Option<Vec<[f32; 4]>>,
    uvs: Option<Vec<[f32; 2]>>,
    colors: Option<Vec<[f32; 4]>>,
    materials: Option<Vec<u32>>,
}

impl Channels {
    fn mesh(mut self, trim: bool) -> Result<EngineMesh> {
        if self.indices.is_empty() {
            return Ok(EngineMesh::empty_internal());
        }
        if trim {
            self.trim();
        }
        let attributes = MeshAttributes {
            normals: self.normals,
            tangents: self.tangents,
            tex_coords_0: self.uvs,
            colors_0: self.colors,
        };
        let (positions, indices) = (self.positions, self.indices);
        EngineMesh::new_with_attributes_deferred(positions, indices, attributes, self.materials)
            .map_err(|error| Error::new(&error.to_string()))
    }

    fn trim(&mut self) {
        let mut place = vec![u32::MAX; self.positions.len()];
        for &v in self.indices.as_flattened() {
            place[v as usize] = 0;
        }
        let mut count = 0;
        for place in place.iter_mut().filter(|place| **place == 0) {
            *place = count;
            count += 1;
        }
        if count as usize == place.len() {
            return;
        }
        for v in self.indices.as_flattened_mut() {
            *v = place[*v as usize];
        }
        fn keep<T>(values: &mut Vec<T>, place: &[u32]) {
            let mut place = place.iter();
            values.retain(|_| place.next().is_some_and(|&v| v != u32::MAX));
        }
        keep(&mut self.positions, &place);
        self.normals.iter_mut().for_each(|v| keep(v, &place));
        self.tangents.iter_mut().for_each(|v| keep(v, &place));
        self.uvs.iter_mut().for_each(|v| keep(v, &place));
        self.colors.iter_mut().for_each(|v| keep(v, &place));
    }
}

/// What a mesh on the GPU needs for rays and nearest points.
pub type Tree = Arc<Mutex<Option<GpuRefittableMeshQuery>>>;

/// A mesh in the memory of the GPU.
pub struct GpuMesh {
    pub gpu: Arc<Gpu>,
    arrays: Mutex<Option<Arc<GpuArrays>>>,
    /// Vertices and triangles. After a Boolean some vertices are not used.
    pub size: (usize, usize),
    tidy: Tidy,
    /// The mesh that each triangle comes from, after a Boolean.
    pub operands: Option<Vec<u32>>,
    /// The CPU finished it, and it was copied to the GPU.
    pub uploaded: bool,
    tree: Tree,
}

impl GpuMesh {
    pub fn open(&self) -> Result<Arc<GpuArrays>> {
        let arrays = self.arrays.lock().clone();
        arrays.ok_or_else(|| closed("GpuMesh"))
    }

    /// Its arrays, for an operation on this `Gpu`.
    fn on(&self, gpu: &Arc<Gpu>) -> Result<Arc<GpuArrays>> {
        if !Arc::ptr_eq(&self.gpu, gpu) {
            return Err(no_chain(
                "this GpuMesh belongs to another Gpu. Copy it to the CPU first",
            ));
        }
        self.open()
    }

    pub fn is_closed(&self) -> bool {
        self.arrays.lock().is_none()
    }

    /// Frees the memory. Dropping it does the same.
    pub fn close(&self) {
        let gone = (self.arrays.lock().take(), self.tree.lock().take());
        drop(gone);
    }

    /// Copies the mesh into ordinary memory.
    pub fn read(&self) -> Result<MeshHandle> {
        let arrays = self.open()?;
        let mesh = self.gpu.run(|engines| engines.tidied(&arrays, self.tidy))?;
        Ok(MeshHandle::from_mesh(mesh))
    }

    pub fn has(&self, channel: &str) -> Result<bool> {
        Ok(self.open()?.parts().iter().any(|part| part.0 == channel))
    }

    /// Copies only these channels, each into memory of exactly its size.
    pub fn read_into(&self, mut into: Vec<(&str, &mut [u8])>) -> Result<()> {
        let arrays = self.open()?;
        let mut parts = Vec::new();
        for (name, out) in &into {
            let part = arrays.parts().iter().find(|part| part.0 == *name);
            let part = part.ok_or_else(|| crate::bad(format!("the mesh has no {name}")))?;
            parts.push((&part.2, out.len()));
        }
        self.gpu
            .run(|engines| engines.download(&parts, |i, bytes| into[i].1.copy_from_slice(bytes)))
    }
}

/// Meshes and arrays in the GPU buffers of another program.
///
/// # Safety
///
/// For all of them: the pointers are alive and of the kind that the graphics
/// system of the `Gpu` has. What one of them does not wait for is finished.
impl GpuMesh {
    /// Copies arrays of the mesh into buffers of another program.
    pub unsafe fn share(
        &self,
        places: &[Place],
        wait: Option<SharedEvent>,
        signal: Option<SharedEvent>,
    ) -> Result<()> {
        let arrays = self.open()?;
        // SAFETY: The caller promises the same.
        self.gpu
            .run(|engines| unsafe { engines.share(&arrays, places, wait, signal) })
    }

    /// A mesh from buffers of another program, with so many vertices and
    /// triangles.
    pub unsafe fn from_shared(
        gpu: &Arc<Gpu>,
        size: (usize, usize),
        places: &[Place],
        wait: Option<SharedEvent>,
    ) -> Result<Self> {
        let has = |name: &str| places.iter().any(|place| place.0 == name);
        if !has("positions") || !has("indices") {
            return Err(crate::bad("a mesh needs positions and indices"));
        }
        if size.0.max(size.1.saturating_mul(3)) > u32::MAX as usize {
            return Err(crate::bad("the mesh is too large"));
        }
        // SAFETY: The caller promises the same.
        let arrays = gpu.run(|engines| unsafe { engines.mesh.share_in(size, places, wait) })?;
        Ok(gpu.own(arrays, Tidy::None, None, false))
    }
}

impl Preview {
    /// As [`GpuMesh::share`], with the result of the last move.
    ///
    /// # Safety
    ///
    /// The same.
    pub unsafe fn share(
        &self,
        places: &[Place],
        wait: Option<SharedEvent>,
        signal: Option<SharedEvent>,
    ) -> Result<()> {
        self.gpu.run(|engines| {
            let mut live = self.live.lock();
            let live = live.as_mut().ok_or_else(|| closed("Preview"))?;
            let arrays = live.keep(&engines.mesh)?;
            // SAFETY: The caller promises the same.
            unsafe { engines.share(&arrays, places, wait, signal) }
        })
    }
}

/// New positions for a mesh.
pub enum Moved {
    Here(Vec<f32>),
    Mesh(Arc<GpuMesh>),
    /// One of the lists of a result.
    List(Arc<Kept>, usize),
}

/// A result of an operation on the GPU.
pub enum Answer {
    Plain(Out),
    /// A mesh, and what else there is about it.
    Mesh(GpuMesh, Fields),
    Many(Vec<GpuMesh>),
    /// Front and back.
    Sides([Option<GpuMesh>; 2]),
    Kept(Kept),
}

/// Work that is ready to run, on any thread.
pub type Task<T> = Box<dyn FnOnce() -> Result<T> + Send>;

type Ready<T, C> = std::result::Result<Task<T>, <C as Call>::Fail>;

fn on_cpu(what: &str) -> Error {
    no_chain(&format!(
        "{what} the mesh on the CPU. Copy it to the CPU first"
    ))
}

impl Gpu {
    pub fn start() -> Result<Arc<Self>> {
        Self::started(GpuBooleanEngine::create())
    }

    /// On the graphics device of another program, so that both can share
    /// buffers.
    ///
    /// # Safety
    ///
    /// As in [`crater::GpuEngineBuilder::shared_device`].
    pub unsafe fn start_shared(device: SharedDevice) -> Result<Arc<Self>> {
        // SAFETY: The caller promises the same.
        Self::started(unsafe { GpuBooleanEngine::create_shared(device) })
    }

    fn started(boolean: impl Future<Output = Result<GpuBooleanEngine>>) -> Result<Arc<Self>> {
        let started = guarded(|| {
            block_on(async {
                let boolean = boolean.await?;
                let mesh = boolean.mesh_engine().await?;
                Ok(Engines { boolean, mesh })
            })
        });
        let none = |error: Error| {
            Error::of(
                ErrorKind::GpuUnavailable,
                &format!(
                    "there is no GPU that Crater can use, but the operations on the CPU work \
                     without one: {error}"
                ),
            )
        };
        Ok(Arc::new(Self {
            engines: RwLock::new(Some(Arc::new(started.map_err(none)?))),
            together: Mutex::default(),
            prepared: Mutex::default(),
        }))
    }

    /// The name, the interface to it, the kind and the driver.
    pub fn adapter(&self) -> Result<[String; 4]> {
        self.run(|engines| Ok(engines.mesh.adapter()))
    }

    /// Ends the connection and frees everything on the GPU.
    pub fn close(&self) {
        let engines = self.engines.write().take();
        self.prepared.lock().clear();
        if let Some(engines) = engines {
            engines.boolean.clear();
            engines.boolean.device().destroy();
        }
    }

    pub fn is_closed(&self) -> bool {
        self.engines.read().is_none()
    }

    /// Frees what the GPU holds for a mesh. It goes with the mesh anyway.
    pub fn release(&self, mesh: &Shared) {
        self.forget(mesh.number);
    }

    /// For tests: how many buffers exist.
    pub fn buffers(&self) -> Result<isize> {
        self.run(|engines| {
            let device = engines.boolean.device();
            // Those of finished work go only now.
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            Ok(device.get_internal_counters().hal.buffers.read())
        })
    }

    /// For tests: asks for a buffer of this size.
    pub fn allocate(&self, bytes: u64) -> Result<()> {
        self.run(|engines| {
            let device = engines.boolean.device();
            let _ = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            Ok(())
        })
    }

    /// For tests: the GPU goes away, as after a crash of the driver.
    pub fn lose(&self) {
        if let Some(engines) = &*self.engines.read() {
            engines.boolean.device().destroy();
        }
    }

    fn own(
        self: &Arc<Self>,
        arrays: GpuArrays,
        tidy: Tidy,
        operands: Option<Vec<u32>>,
        uploaded: bool,
    ) -> GpuMesh {
        let length = |name: &str| {
            let part = arrays.parts().iter().find(|part| part.0 == name);
            part.map_or(0, |part| part.3 / 3)
        };
        GpuMesh {
            gpu: self.clone(),
            size: (length("positions"), length("indices")),
            arrays: Mutex::new(Some(Arc::new(arrays))),
            tidy,
            operands,
            uploaded,
            tree: Tree::default(),
        }
    }

    fn answer(self: &Arc<Self>, name: &str, done: Done) -> Answer {
        let own = |arrays, uploaded| self.own(arrays, Tidy::None, None, uploaded);
        match done {
            Done::Plain(out) => Answer::Plain(out),
            Done::Mesh(arrays, tidy, fields, uploaded) => {
                Answer::Mesh(self.own(arrays, tidy, None, uploaded), fields)
            }
            Done::Many(all, uploaded) => {
                Answer::Many(all.into_iter().map(|one| own(one, uploaded)).collect())
            }
            Done::Sides(sides, uploaded) => {
                Answer::Sides(sides.map(|side| side.map(|side| own(side, uploaded))))
            }
            Done::Kept(contents, uploaded) => Answer::Kept(Kept {
                gpu: self.clone(),
                operation: name.into(),
                contents: Mutex::new(Some(Arc::new(contents))),
                uploaded,
            }),
        }
    }

    /// Prepares an operation. `on_gpu` is its mesh when that is only on the
    /// GPU, and `keep` leaves the result there.
    pub fn prepare<C: Call>(
        self: &Arc<Self>,
        name: &str,
        on_gpu: Option<&GpuMesh>,
        args: &C,
        settings: Value,
        checks: Checks,
        keep: bool,
    ) -> Ready<Answer, C> {
        let chained = match on_gpu {
            Some(mesh) => {
                let arrays = mesh.on(self)?;
                gpu_ops::prepare_kept(name, arrays, &mesh.tree, args, settings.clone())?
                    .map(|work| (work, mesh.tidy))
            }
            None => None,
        };
        let (work, tidy) = match chained {
            Some(_) if reports::on() => return Err(on_cpu("details need").into()),
            Some(_) if !checks.defects.is_empty() => return Err(on_cpu("reject needs").into()),
            Some((work, tidy)) => (work, Some(tidy)),
            None => (gpu_ops::prepare(self, name, args, settings)?, None),
        };
        let (own, name) = (self.clone(), name.to_owned());
        Ok(Box::new(move || {
            let done = own.run(|engines| {
                // The forms that never come back have nothing to tell.
                let got = work(engines, &checks, keep && !reports::on())?;
                // The mesh has the vertices of the one that it came from.
                match (got, tidy) {
                    (Got::Arrays(arrays, _), Some(tidy)) if is_mesh(&arrays) => Ok(if keep {
                        Done::Mesh(arrays, tidy, Vec::new(), false)
                    } else {
                        let mesh = engines.tidied(&arrays, tidy)?;
                        Done::Plain(Out::Value(Value::Mesh(mesh)))
                    }),
                    (got, _) => engines.settle(got, keep),
                }
            })?;
            Ok(own.answer(&name, done))
        }))
    }

    /// One operation on many meshes, given with their arguments, settings and
    /// checks. The GPU works on all of them at the same time. `None` where it
    /// cannot.
    pub fn prepare_many<C: Call>(
        self: &Arc<Self>,
        name: &str,
        calls: Vec<(C, Value, Checks)>,
        keep: bool,
    ) -> std::result::Result<Option<Task<Vec<Answer>>>, C::Fail> {
        let mut starts: Vec<Start> = Vec::with_capacity(calls.len());
        let mut seen = HashSet::new();
        for (args, settings, checks) in calls {
            let mesh = args.one()?;
            // Two operations on one mesh share what the GPU holds for it.
            if !seen.insert(mesh.number) {
                return Ok(None);
            }
            match gpu_ops::prepare_together(self, name, mesh, checks, &args, settings)? {
                Some(start) => starts.push(start),
                None => return Ok(None),
            }
        }
        let (own, name) = (self.clone(), name.to_owned());
        let mut starts = starts;
        Ok(Some(Box::new(move || {
            let mut results = Vec::with_capacity(starts.len());
            while !starts.is_empty() {
                let rest = starts.split_off(starts.len().min(TOGETHER));
                let starts = std::mem::replace(&mut starts, rest);
                let done = own.run(|engines| {
                    // Another thread could hold what these need, and wait for theirs.
                    let _alone = own.together.lock();
                    let waiting = starts.into_iter().map(|start| start(engines)).collect();
                    let got = block_on(gpu_ops::together(waiting));
                    let got = got.into_iter().collect::<Result<Vec<_>>>()?;
                    engines.settle_all(got, keep)
                })?;
                results.extend(done.into_iter().map(|done| own.answer(&name, done)));
            }
            Ok(results)
        })))
    }

    fn steps(engines: &Engines, job: &Job, steps: usize) -> Result<Left> {
        job.run(steps, |operation, a, place_a, b, place_b, sheets| {
            let engine = &engines.boolean;
            block_on(engine.compute(operation, a, place_a, b, place_b, sheets))
        })
    }

    /// One cut after the other. With the mesh that each triangle comes from.
    pub fn cut(&self, job: &Job) -> Result<(Arc<MeshHandle>, Vec<u32>)> {
        self.run(|engines| {
            let left = Self::steps(engines, job, job.steps.len())?;
            Ok((left.whole()?, left.operands))
        })
    }

    /// The same, and the result stays on the GPU.
    pub fn cut_kept(self: &Arc<Self>, job: &Job) -> Result<GpuMesh> {
        let steps = job.steps.len();
        let (arrays, operands, uploaded) = self.run(|engines| {
            let on_cpu = || {
                let left = Self::steps(engines, job, steps)?;
                let arrays = engines.mesh.upload(left.whole()?.mesh());
                Ok((arrays, left.operands, true))
            };
            if reports::on() {
                // Where everything comes from is known only here.
                return on_cpu();
            }
            let left = Self::steps(engines, job, steps.saturating_sub(1))?;
            let first = left.whole()?;
            let last = job.steps.last().map(|last| &last.other.mesh.handle);
            let Some(last) = last.filter(|last| {
                last.mesh().triangle_count() > 0 && first.mesh().triangle_count() > 0
            }) else {
                // Nothing to cut in the last step, so the CPU has the result.
                return on_cpu();
            };
            let sheets = job.sheets_at(steps - 1);
            let open = [
                job.allow_open || steps > 1 || sheets[0] == 1,
                job.allow_open || sheets[1] == 1,
            ];
            // The last mesh gets its checks here.
            job.ready(steps)?;
            let step = &job.steps[steps - 1];
            let mut live = LiveBoolean::new(&step.operation, first, last.clone(), sheets, open)?;
            block_on(live.place(&engines.boolean, step.other.matrix))?;
            let origins = live.origins()?.into_iter();
            let operands = origins.map(|(operand, t)| match operand {
                0 => left.operands[t as usize],
                _ => steps as u32,
            });
            Ok((live.keep(&engines.mesh)?, operands.collect(), false))
        })?;
        Ok(self.own(arrays, Tidy::Trim, Some(operands), uploaded))
    }

    /// `holes` is `all`, `flat` or `none`. With `keep` also the mesh on the GPU.
    pub fn repair(
        self: &Arc<Self>,
        mesh: &Shared,
        holes: &str,
        stitch: Option<f32>,
        options: Value,
        checks: &Checks,
        keep: bool,
    ) -> Result<(Repaired, Option<GpuMesh>)> {
        let (done, arrays) = self.run(|engines| {
            checks.run(&mesh.handle)?;
            let fill = holes != "none";
            let first = block_on(engines.mesh.repair(&mesh.handle, fill, stitch, options))?;
            let done = finish(&mesh.handle, first, holes == "all")?;
            let arrays = keep.then(|| engines.mesh.upload(done.mesh.mesh()));
            Ok((done, arrays))
        })?;
        let kept = arrays.map(|arrays| self.own(arrays, Tidy::None, None, true));
        Ok((done, kept))
    }

    /// A copy of a mesh with other positions. What the GPU holds for rays and
    /// nearest points moves over to it.
    pub fn move_vertices(
        self: &Arc<Self>,
        mesh: &Shared,
        positions: &[f32],
    ) -> Result<Arc<Shared>> {
        let cache = self.prepared.lock().remove(&mesh.number);
        // Something that still uses it keeps it.
        let cache = cache.and_then(Arc::into_inner).unwrap_or_default();
        let (moved, cache) = self.run(|engines| {
            let engine = &engines.mesh;
            engine.with_moved_vertices(&mesh.handle, cache, positions)
        })?;
        let moved = Shared::new(Arc::new(moved));
        moved.gpus.lock().push(Arc::downgrade(self));
        self.prepared.lock().insert(moved.number, Arc::new(cache));
        Ok(moved)
    }

    /// The same with a result that stays on the GPU.
    pub fn move_vertices_kept(
        self: &Arc<Self>,
        mesh: &Shared,
        positions: &Moved,
    ) -> Result<GpuMesh> {
        self.fits(positions, mesh.mesh().vertex_count())?;
        let cache = self.prepared.lock().remove(&mesh.number);
        let cache = cache.and_then(Arc::into_inner).unwrap_or_default();
        let (arrays, tree) = self.run(|engines| {
            let engine = &engines.mesh;
            let mut tree = engine.follow(&mesh.handle, cache)?;
            let arrays = engine.upload(mesh.mesh());
            Ok((engines.moved(&arrays, &mut tree, positions)?, tree))
        })?;
        Ok(self.moved(arrays, tree))
    }

    /// The same for a mesh that is only on the GPU.
    pub fn move_on_gpu(self: &Arc<Self>, mesh: &GpuMesh, positions: &Moved) -> Result<GpuMesh> {
        let arrays = mesh.on(self)?;
        self.fits(positions, mesh.size.0)?;
        let mut tree = mesh.tree.lock().take().ok_or_else(|| {
            no_chain(
                "move_vertices takes a GpuMesh only once, and only one that came from \
                 move_vertices. Pass the newest one, or the Mesh",
            )
        })?;
        match self.run(|engines| engines.moved(&arrays, &mut tree, positions)) {
            Ok(arrays) => Ok(self.moved(arrays, tree)),
            Err(error) => {
                // The old mesh keeps what it had.
                *mesh.tree.lock() = Some(tree);
                Err(error)
            }
        }
    }

    fn moved(self: &Arc<Self>, arrays: GpuArrays, tree: GpuRefittableMeshQuery) -> GpuMesh {
        let moved = self.own(arrays, Tidy::None, None, false);
        *moved.tree.lock() = Some(tree);
        moved
    }

    fn fits(self: &Arc<Self>, positions: &Moved, vertices: usize) -> Result<()> {
        if reports::on() {
            return Err(on_cpu("details need"));
        }
        let length = match positions {
            Moved::Here(numbers) => numbers.len(),
            Moved::Mesh(mesh) => {
                mesh.on(self)?;
                mesh.size.0 * 3
            }
            Moved::List(kept, index) => {
                if !Arc::ptr_eq(&kept.gpu, self) {
                    return Err(no_chain(
                        "this GpuArray belongs to another Gpu. Copy it to the CPU first",
                    ));
                }
                kept.open()?.parts[*index].length
            }
        };
        if length == vertices * 3 {
            return Ok(());
        }
        Err(crate::bad(format!(
            "there must be one position per vertex: {vertices}, not {}",
            length / 3
        )))
    }

    /// A Boolean of two meshes that runs again whenever the second one moves.
    pub fn preview(self: &Arc<Self>, job: &Job) -> Result<Preview> {
        guarded(|| {
            let (mesh, matrix) = job.ready(0)?;
            let first = Left {
                mesh,
                matrix,
                operands: Vec::new(),
            };
            let (second, _) = job.ready(1)?;
            let sheets = job.sheets_at(0);
            let open = sheets.map(|sheet| job.allow_open || sheet == 1);
            let operation = &job.steps[0].operation;
            let live = LiveBoolean::new(operation, first.whole()?, second, sheets, open)?;
            Ok(Preview {
                gpu: self.clone(),
                live: Mutex::new(Some(live)),
            })
        })
    }
}

impl Engines {
    unsafe fn share(
        &self,
        arrays: &GpuArrays,
        places: &[Place],
        wait: Option<SharedEvent>,
        signal: Option<SharedEvent>,
    ) -> Result<()> {
        let shorts = |place: &&Place| place.2.format == Format::Shorts;
        let find = |name: &str| {
            let part = arrays.parts().iter().find(|part| part.0 == name)?;
            Some((part.2.clone(), part.3))
        };
        let vertices = find("positions").map_or(0, |part| part.1 / 3);
        if vertices > 1 << 16 && places.iter().any(|place| shorts(&place)) {
            return Err(crate::bad(format!(
                "16 bits are not enough for the indices of {vertices} vertices"
            )));
        }
        // SAFETY: The caller promises the same.
        unsafe { self.mesh.share_out(find, places, wait, signal) }
    }

    fn moved(
        &self,
        arrays: &GpuArrays,
        tree: &mut GpuRefittableMeshQuery,
        positions: &Moved,
    ) -> Result<GpuArrays> {
        let (sent, mesh, contents);
        let buffer = match positions {
            Moved::Here(numbers) => {
                sent = self.send(bytemuck::cast_slice(numbers));
                &sent
            }
            Moved::Mesh(own) => {
                mesh = own.open()?;
                let part = mesh.parts().iter().find(|part| part.0 == "positions");
                &part.ok_or_else(|| Error::new("this result is no mesh"))?.2
            }
            Moved::List(kept, index) => {
                contents = kept.open()?;
                &contents.parts[*index].buffer
            }
        };
        block_on(self.mesh.moved_kept(arrays, tree, buffer))
    }
}

/// A Boolean of two meshes that runs again whenever the second one moves.
pub struct Preview {
    gpu: Arc<Gpu>,
    pub live: Mutex<Option<LiveBoolean>>,
}

impl Preview {
    /// Puts the second mesh into this place, and cuts.
    pub fn place(&self, matrix: Mat4) -> Result<()> {
        self.gpu.run(|engines| {
            let mut live = self.live.lock();
            let live = live.as_mut().ok_or_else(|| closed("Preview"))?;
            block_on(live.place(&engines.boolean, matrix))
        })
    }

    fn with<T>(&self, work: impl FnOnce(&LiveBoolean) -> Result<T>) -> Result<T> {
        guarded(|| {
            let live = self.live.lock();
            work(live.as_ref().ok_or_else(|| closed("Preview"))?)
        })
    }

    /// Vertices and triangles of the result. Some vertices are not used.
    pub fn size(&self) -> Result<(usize, usize)> {
        self.with(LiveBoolean::size)
    }

    pub fn has(&self, channel: &str) -> Result<bool> {
        self.with(|live| Ok(live.has(channel)))
    }

    /// The result as a mesh of its own, without unused vertices, and the mesh
    /// that each triangle comes from.
    pub fn read(&self) -> Result<(MeshHandle, Vec<u32>)> {
        self.with(|live| {
            let (vertices, triangles) = live.size()?;
            let mut found = Channels {
                positions: vec![[0.0; 3]; vertices],
                indices: vec![[0; 3]; triangles],
                ..Default::default()
            };
            live.write_positions(found.positions.as_flattened_mut())?;
            live.write_indices(found.indices.as_flattened_mut())?;
            if live.has("normals") {
                let own = found.normals.insert(vec![[0.0; 3]; vertices]);
                live.write_normals(own.as_flattened_mut())?;
            }
            if live.has("tangents") {
                let own = found.tangents.insert(vec![[0.0; 4]; vertices]);
                live.write_tangents(own.as_flattened_mut())?;
            }
            if live.has("uvs") {
                let own = found.uvs.insert(vec![[0.0; 2]; vertices]);
                live.write_still("uvs", own.as_flattened_mut())?;
            }
            if live.has("colors") {
                let own = found.colors.insert(vec![[0.0; 4]; vertices]);
                live.write_still("colors", own.as_flattened_mut())?;
            }
            let origins = live.origins()?;
            found.materials = live.materials(&origins)?;
            let operands = origins.into_iter().map(|(operand, _)| operand).collect();
            Ok((MeshHandle::from_mesh(found.mesh(true)?), operands))
        })
    }

    /// The result in the memory of the GPU. Later moves don't change it.
    pub fn keep(&self) -> Result<GpuMesh> {
        let (arrays, operands) = self.gpu.run(|engines| {
            let mut live = self.live.lock();
            let live = live.as_mut().ok_or_else(|| closed("Preview"))?;
            let operands = live.origins()?.into_iter().map(|(operand, _)| operand);
            let operands = operands.collect();
            Ok((live.keep(&engines.mesh)?, operands))
        })?;
        Ok(self.gpu.own(arrays, Tidy::Trim, Some(operands), false))
    }

    pub fn is_closed(&self) -> bool {
        self.live.lock().is_none()
    }

    /// Frees the memory. Dropping it does the same.
    pub fn close(&self) {
        let gone = self.live.lock().take();
        drop(gone);
    }
}

/// Writes these channels of a preview, each into memory of its size.
pub fn write_live(
    live: &LiveBoolean,
    floats: Vec<(&str, &mut [f32])>,
    words: Vec<(&str, &mut [u32])>,
) -> Result<()> {
    for (name, out) in floats {
        match name {
            "positions" => live.write_positions(out),
            "normals" => live.write_normals(out),
            "tangents" => live.write_tangents(out),
            _ => live.write_still(name, out),
        }?;
    }
    for (name, out) in words {
        if name == "indices" {
            live.write_indices(out)?;
        } else {
            let ids = live.materials(&live.origins()?)?;
            out.copy_from_slice(&ids.ok_or_else(|| crate::bad("the meshes have no materials"))?);
        }
    }
    Ok(())
}

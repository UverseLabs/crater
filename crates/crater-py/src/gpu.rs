//! `crater.Gpu`: the same operations on the GPU, with results in NumPy or in
//! the memory of the GPU.
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::sync::Arc;

use crater::gpu_mesh_query::GpuRefittableMeshQuery;
use crater::{Mesh as EngineMesh, MeshAttributes, wgpu};
use crater_bind::MeshHandle;
use crater_bind::finish::finish;
use crater_bind::gpu::GpuBooleanEngine;
use crater_bind::gpu_mesh::{GpuMeshCache, GpuMeshEngine};
use crater_bind::gpu_ops::GpuArrays;
use crater_bind::gpu_ops::live::LiveBoolean;
use crater_bind::host::{Error, Fields, Value};
use crater_bind::reports;
use parking_lot::{Mutex, MutexGuard, RwLock};
use pollster::block_on;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::arrays::{Target, matrix, settings};
use crate::cpu::{Job, RepairParts, repair_parts};
use crate::gpu_ops::{self, Got};
use crate::kept::{Contents, GpuArray, Held, Kept, Stored, finished, finished_all};
use crate::mesh::{Angle, BooleanResult, Checks, Mesh, Shared, one, placed};
use crate::ops::{Args, Meshes, Out, nearest_points, ray_hits};
use crate::values::{to_python, wrap_lines};
use crate::{
    CraterError, GpuLostError, GpuMemoryError, GpuUnavailableError, panicked, raise, unlocked,
};

/// So many operations wait for the GPU at the same time.
const TOGETHER: usize = 256;

pub struct Engines {
    pub boolean: GpuBooleanEngine,
    pub mesh: GpuMeshEngine,
}

/// What a `Gpu` shares with everything that it made.
pub struct Inner {
    /// Several threads can work at once. What the engine shares between
    /// operations has a lock of its own. Closing waits for all of them.
    engines: RwLock<Option<Arc<Engines>>>,
    /// Held by the one thread that works on many meshes at once.
    together: Mutex<()>,
    /// What the GPU holds for each mesh, by the number of the mesh.
    prepared: Mutex<HashMap<u64, Arc<GpuMeshCache>>>,
}

impl Inner {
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

    /// Runs work on the GPU while other Python threads go on. Whatever the
    /// driver reports meanwhile belongs to this work.
    pub fn run<T: Send>(
        &self,
        py: Python<'_>,
        work: impl FnOnce(&Engines) -> crater_bind::Result<T> + Send,
    ) -> PyResult<T> {
        py.detach(|| {
            let engines = self.engines.read();
            let Some(engines) = &*engines else {
                return Err(CraterError::new_err("this Gpu was closed"));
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
                    raise(&error)
                }),
                Err(reason) => Err(panicked(&*reason)),
            }
        })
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

fn explained(text: &str) -> PyErr {
    // The cause is in the last line.
    let cause = text.lines().map(str::trim).rfind(|line| !line.is_empty());
    let cause = cause.unwrap_or(text);
    if is_full(text) {
        return no_room(cause);
    }
    CraterError::new_err(format!("the GPU failed: {cause}"))
}

fn lost(text: &str) -> PyErr {
    GpuLostError::new_err(format!("the GPU is gone, so make a new Gpu: {text}"))
}

fn no_room(text: &str) -> PyErr {
    let more = if text.is_empty() { "" } else { ": " };
    GpuMemoryError::new_err(format!(
        "the GPU has not enough memory for this{more}{text}"
    ))
}

impl Engines {
    /// Copies parts of buffers, in bytes, and hands them to `read`.
    pub fn download(
        &self,
        parts: &[(&wgpu::Buffer, usize)],
        mut read: impl FnMut(usize, &[u8]),
    ) -> crater_bind::Result<()> {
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
    pub fn mesh(&self, arrays: &GpuArrays, trim: bool) -> crater_bind::Result<EngineMesh> {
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

/// A result on its way to Python.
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
    fn tidied(&self, arrays: &GpuArrays, tidy: Tidy) -> crater_bind::Result<EngineMesh> {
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
    fn settle(&self, got: Got, keep: bool) -> crater_bind::Result<Done> {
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
    fn settle_all(&self, got: Vec<Got>, keep: bool) -> crater_bind::Result<Vec<Done>> {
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
                }) as Pin<Box<dyn Future<Output = crater_bind::Result<Value>> + '_>>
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

    fn stay(&self, got: Got) -> crater_bind::Result<Done> {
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
    fn mesh(mut self, trim: bool) -> crater_bind::Result<EngineMesh> {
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

/// A connection to the GPU, with the operations of the module.
#[pyclass(frozen, subclass, module = "crater._crater")]
pub struct Gpu(Arc<Inner>);

impl Gpu {
    fn kept(
        &self,
        py: Python<'_>,
        arrays: GpuArrays,
        tidy: Tidy,
        operands: Option<Vec<u32>>,
        uploaded: bool,
    ) -> PyResult<Py<GpuMesh>> {
        let length = |name: &str| {
            let part = arrays.parts().iter().find(|part| part.0 == name);
            part.map_or(0, |part| part.3 / 3)
        };
        let size = (length("positions"), length("indices"));
        Py::new(
            py,
            GpuMesh {
                gpu: self.0.clone(),
                arrays: Mutex::new(Some(Arc::new(arrays))),
                size,
                tidy,
                operands,
                uploaded,
                tree: Tree::default(),
            },
        )
    }

    /// The mesh with positions that are on the GPU, and with what it needs
    /// for rays and nearest points.
    fn move_on_gpu(
        &self,
        py: Python<'_>,
        mesh: &Bound<'_, PyAny>,
        positions: Moved,
    ) -> PyResult<Py<GpuMesh>> {
        enum From {
            Cpu(Arc<Shared>, GpuMeshCache),
            Gpu(Arc<GpuArrays>),
        }
        let on_gpu = mesh.cast::<GpuMesh>().ok().map(|mesh| mesh.get());
        let mut tree = None;
        let from = match on_gpu {
            Some(mesh) => {
                let (arrays, size) = (mesh.on(&self.0)?, mesh.size);
                positions.fits(size.0)?;
                tree = mesh.tree.lock().take();
                if tree.is_none() {
                    return Err(PyValueError::new_err(
                        "move_vertices takes a GpuMesh only once, and only one that came from \
                         move_vertices. Pass the newest one, or the Mesh",
                    ));
                }
                From::Gpu(arrays)
            }
            None => {
                let mesh = one(mesh)?;
                let vertices = mesh.handle.mesh().vertex_count();
                positions.fits(vertices)?;
                let cache = self.0.prepared.lock().remove(&mesh.number);
                let cache = cache.and_then(Arc::into_inner).unwrap_or_default();
                From::Cpu(mesh, cache)
            }
        };
        let arrays = self.0.run(py, |engines| {
            let engine = &engines.mesh;
            let arrays = match from {
                From::Cpu(mesh, cache) => {
                    tree = Some(engine.follow(&mesh.handle, cache)?);
                    Arc::new(engine.upload(mesh.handle.mesh()))
                }
                From::Gpu(arrays) => arrays,
            };
            let tree = tree.as_mut().expect("taken or just made");
            let sent;
            let buffer = match &positions {
                Moved::Here(numbers) => {
                    sent = engines.send(bytemuck::cast_slice(numbers));
                    &sent
                }
                Moved::Mesh(arrays) => arrays
                    .parts()
                    .iter()
                    .find(|part| part.0 == "positions")
                    .map(|part| &part.2)
                    .ok_or_else(|| Error::new("this result is no mesh"))?,
                Moved::Array(contents, index) => &contents.parts[*index].buffer,
            };
            block_on(engine.moved_kept(&arrays, tree, buffer))
        });
        let arrays = match (arrays, on_gpu) {
            (Ok(arrays), _) => arrays,
            (Err(error), mesh) => {
                // The old mesh keeps what it had.
                if let Some(mesh) = mesh {
                    *mesh.tree.lock() = tree;
                }
                return Err(error);
            }
        };
        let moved = self.kept(py, arrays, Tidy::None, None, false)?;
        *moved.get().tree.lock() = tree;
        Ok(moved)
    }
}

impl Gpu {
    /// A result in the form that the Python half expects.
    fn hand_over(&self, py: Python<'_>, name: &str, done: Done) -> PyResult<Py<PyAny>> {
        let own = |arrays, uploaded| {
            Ok(self
                .kept(py, arrays, Tidy::None, None, uploaded)?
                .into_any())
        };
        match done {
            Done::Plain(Out::Value(value)) => to_python(py, name, value),
            Done::Plain(Out::Lines(lines)) => wrap_lines(py, &lines),
            Done::Plain(Out::Mesh(mesh)) => Ok(Py::new(py, Mesh::new(mesh))?.into_any()),
            Done::Mesh(arrays, tidy, fields, uploaded) => {
                let mesh = self.kept(py, arrays, tidy, None, uploaded)?.into_any();
                if fields.is_empty() {
                    return Ok(mesh);
                }
                let all = to_python(py, name, Value::Object(fields))?;
                all.bind(py).cast::<PyDict>()?.set_item("mesh", mesh)?;
                Ok(all)
            }
            Done::Many(all, uploaded) => {
                let all = all.into_iter().map(|one| own(one, uploaded));
                let all = all.collect::<PyResult<Vec<Py<PyAny>>>>()?;
                Ok(PyList::new(py, all)?.into_any().unbind())
            }
            Done::Sides(sides, uploaded) => {
                let both = PyDict::new(py);
                for (name, side) in ["front", "back"].into_iter().zip(sides) {
                    let side = side.map(|side| own(side, uploaded)).transpose()?;
                    both.set_item(name, side)?;
                }
                Ok(both.into_any().unbind())
            }
            Done::Kept(contents, uploaded) => {
                let stored = Stored {
                    gpu: self.0.clone(),
                    operation: name.into(),
                    contents: Mutex::new(Some(Arc::new(contents))),
                    uploaded,
                };
                Ok(Py::new(py, Kept(Arc::new(stored)))?.into_any())
            }
        }
    }
}

/// What a mesh on the GPU needs for rays and nearest points.
pub type Tree = Arc<Mutex<Option<GpuRefittableMeshQuery>>>;

/// New positions for a mesh.
enum Moved {
    Here(Vec<f32>),
    Mesh(Arc<GpuArrays>),
    Array(Arc<Contents>, usize),
}

impl Moved {
    fn fits(&self, vertices: usize) -> PyResult<()> {
        let length = match self {
            Self::Here(numbers) => numbers.len(),
            Self::Mesh(arrays) => {
                let part = arrays.parts().iter().find(|part| part.0 == "positions");
                part.map_or(0, |part| part.3)
            }
            Self::Array(contents, index) => contents.parts[*index].length,
        };
        if length == vertices * 3 {
            return Ok(());
        }
        Err(PyValueError::new_err(format!(
            "there must be one position per vertex: {vertices}, not {}",
            length / 3
        )))
    }
}

impl Gpu {
    fn cuts(&self, py: Python<'_>, job: &Job, keep: bool) -> PyResult<Py<PyAny>> {
        let steps = job.steps.len();
        let cut = |engines: &Engines, steps: usize| {
            job.run(steps, |operation, a, place_a, b, place_b, sheets| {
                let engine = &engines.boolean;
                block_on(engine.compute(operation, a, place_a, b, place_b, sheets))
            })
        };
        if !keep {
            let (mesh, operands) = self.0.run(py, |engines| {
                let left = cut(engines, steps)?;
                Ok((left.whole()?, left.operands))
            })?;
            return Ok(BooleanResult::make(py, mesh, operands)?.into_any());
        }
        let (arrays, operands, uploaded) = self.0.run(py, |engines| {
            if reports::on() {
                // Where everything comes from is known only here.
                let left = cut(engines, steps)?;
                let arrays = engines.mesh.upload(left.whole()?.mesh());
                return Ok((arrays, left.operands, true));
            }
            let left = cut(engines, steps.saturating_sub(1))?;
            let first = left.whole()?;
            let last = job.steps.last().map(|last| &last.other.mesh.handle);
            let Some(last) = last.filter(|last| {
                last.mesh().triangle_count() > 0 && first.mesh().triangle_count() > 0
            }) else {
                // Nothing to cut in the last step, so the CPU has the result.
                let left = cut(engines, steps)?;
                let arrays = engines.mesh.upload(left.whole()?.mesh());
                return Ok((arrays, left.operands, true));
            };
            let sheets = job.sheets_at(steps - 1);
            let open = [
                job.allow_open || steps > 1 || sheets[0] == 1,
                job.allow_open || sheets[1] == 1,
            ];
            // The last mesh gets its checks here.
            job.ready(steps)?;
            let mut live = LiveBoolean::new(
                &job.steps[steps - 1].operation,
                first,
                last.clone(),
                sheets,
                open,
            )?;
            block_on(live.place(&engines.boolean, job.steps[steps - 1].other.matrix))?;
            let origins = live.origins()?.into_iter();
            let operands = origins.map(|(operand, t)| match operand {
                0 => left.operands[t as usize],
                _ => steps as u32,
            });
            Ok((live.keep(&engines.mesh)?, operands.collect(), false))
        })?;
        Ok(self
            .kept(py, arrays, Tidy::Trim, Some(operands), uploaded)?
            .into_any())
    }
}

#[pymethods]
impl Gpu {
    #[new]
    fn start(py: Python<'_>) -> PyResult<Self> {
        let started = py.detach(|| {
            catch_unwind(|| {
                block_on(async {
                    let boolean = GpuBooleanEngine::create().await?;
                    let mesh = boolean.mesh_engine().await?;
                    Ok::<_, Error>(Engines { boolean, mesh })
                })
            })
        });
        let none = |text: String| {
            GpuUnavailableError::new_err(format!(
                "there is no GPU that Crater can use, but the functions of the module work \
                 without one: {text}"
            ))
        };
        let engines = started
            .map_err(|reason| none(panicked(&*reason).to_string()))?
            .map_err(|error| none(error.to_string()))?;
        Ok(Self(Arc::new(Inner {
            engines: RwLock::new(Some(Arc::new(engines))),
            together: Mutex::default(),
            prepared: Mutex::default(),
        })))
    }

    /// The name, the interface to it, the kind and the driver.
    fn _info(&self, py: Python<'_>) -> PyResult<[String; 4]> {
        self.0.run(py, |engines| Ok(engines.mesh.adapter()))
    }

    fn _boolean(
        &self,
        py: Python<'_>,
        operation: &str,
        mesh: &Bound<'_, PyAny>,
        others: &Bound<'_, PyAny>,
        allow_open: bool,
        sheets: Option<&str>,
        reject: Vec<String>,
        crease_angle: Angle,
        keep: bool,
    ) -> PyResult<Py<PyAny>> {
        let job = Job::new(
            operation,
            mesh,
            others,
            allow_open,
            sheets,
            reject,
            crease_angle,
        )?;
        self.cuts(py, &job, keep)
    }

    /// Several Booleans, one after the other.
    fn _chain(
        &self,
        py: Python<'_>,
        mesh: &Bound<'_, PyAny>,
        steps: Vec<(String, Bound<'_, PyAny>, bool)>,
        allow_open: bool,
        reject: Vec<String>,
        crease_angle: Angle,
        keep: bool,
    ) -> PyResult<Py<PyAny>> {
        let job = Job::chain(mesh, steps, allow_open, reject, crease_angle)?;
        self.cuts(py, &job, keep)
    }

    fn _repair<'py>(
        &self,
        py: Python<'py>,
        mesh: &Bound<'py, PyAny>,
        holes: &str,
        stitch: Option<f32>,
        options: &Bound<'py, PyDict>,
        reject: Vec<String>,
        crease_angle: Angle,
        keep: bool,
    ) -> PyResult<RepairParts<'py>> {
        let (mesh, options) = (one(mesh)?, settings(options)?);
        let checks = Checks {
            defects: reject,
            angle: crease_angle,
        };
        let (done, arrays) = self.0.run(py, |engines| {
            checks.run(&mesh.handle)?;
            let fill = holes != "none";
            let first = block_on(engines.mesh.repair(&mesh.handle, fill, stitch, options))?;
            let done = finish(&mesh.handle, first, holes == "all")?;
            let arrays = keep.then(|| engines.mesh.upload(done.mesh.mesh()));
            Ok((done, arrays))
        })?;
        repair_parts(py, done, |mesh| match arrays {
            Some(arrays) => Ok(self
                .kept(py, arrays, Tidy::None, None, true)?
                .into_bound(py)
                .into_any()),
            None => Ok(Bound::new(py, Mesh::new(mesh))?.into_any()),
        })
    }

    /// Does one operation. `meshes` holds the meshes, each alone or with a
    /// matrix.
    fn _operate(
        &self,
        py: Python<'_>,
        name: &str,
        meshes: Vec<Bound<'_, PyAny>>,
        args: &Bound<'_, PyDict>,
        options: &Bound<'_, PyDict>,
        reject: Vec<String>,
        crease_angle: Angle,
        keep: bool,
    ) -> PyResult<Py<PyAny>> {
        let checks = Checks {
            defects: reject,
            angle: crease_angle,
        };
        let options = settings(options)?;
        let on_gpu = match &meshes[..] {
            [mesh] => mesh.cast::<GpuMesh>().ok().map(|mesh| mesh.get()),
            _ => None,
        };
        let chained = match on_gpu {
            Some(mesh) => {
                let arrays = mesh.on(&self.0)?;
                gpu_ops::prepare_kept(name, arrays, &mesh.tree, Args(args), options.clone())?
                    .map(|work| (work, mesh.tidy))
            }
            None => None,
        };
        let (work, tidy) = match chained {
            Some(_) if reports::on() => {
                return Err(PyValueError::new_err(
                    "details need the mesh on the CPU. Copy it first with .numpy()",
                ));
            }
            Some(_) if !checks.defects.is_empty() => {
                return Err(PyValueError::new_err(
                    "reject needs the mesh on the CPU. Copy it first with .numpy()",
                ));
            }
            Some((work, tidy)) => (work, Some(tidy)),
            None => {
                let meshes = Meshes(&meshes);
                (
                    gpu_ops::prepare(&self.0, name, meshes, Args(args), options)?,
                    None,
                )
            }
        };
        let done = self.0.run(py, |engines| {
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
        self.hand_over(py, name, done)
    }

    /// One operation on many meshes, given with their settings. The GPU works
    /// on all of them at the same time. `None` where it cannot.
    fn _together(
        &self,
        py: Python<'_>,
        name: &str,
        calls: Vec<Bound<'_, PyTuple>>,
        keep: bool,
    ) -> PyResult<Option<Vec<Py<PyAny>>>> {
        let mut starts = Vec::with_capacity(calls.len());
        let mut seen = HashSet::new();
        for call in &calls {
            let (mesh, args, options, reject, angle): (
                Bound<'_, PyAny>,
                Bound<'_, PyDict>,
                Bound<'_, PyDict>,
                Vec<String>,
                Angle,
            ) = call.extract()?;
            if mesh.is_instance_of::<GpuMesh>() {
                return Ok(None);
            }
            let checks = Checks {
                defects: reject,
                angle,
            };
            let mesh = one(&mesh)?;
            // Two operations on one mesh share what the GPU holds for it.
            if !seen.insert(mesh.number) {
                return Ok(None);
            }
            let options = settings(&options)?;
            match gpu_ops::prepare_together(&self.0, name, mesh, checks, Args(&args), options)? {
                Some(start) => starts.push(start),
                None => return Ok(None),
            }
        }
        let mut results = Vec::with_capacity(starts.len());
        while !starts.is_empty() {
            let rest = starts.split_off(starts.len().min(TOGETHER));
            let starts = std::mem::replace(&mut starts, rest);
            let done = self.0.run(py, |engines| {
                // Another thread could hold what these need, and wait for theirs.
                let _alone = self.0.together.lock();
                let waiting = starts.into_iter().map(|start| start(engines)).collect();
                let got = block_on(gpu_ops::together(waiting));
                let got = got.into_iter().collect::<crater_bind::Result<Vec<_>>>()?;
                engines.settle_all(got, keep)
            })?;
            for done in done {
                results.push(self.hand_over(py, name, done)?);
            }
        }
        Ok(Some(results))
    }

    /// A copy of a mesh with other positions. What the GPU holds for rays and
    /// nearest points moves over to it.
    fn _move_vertices(
        &self,
        py: Python<'_>,
        mesh: &Bound<'_, PyAny>,
        positions: &Bound<'_, PyDict>,
    ) -> PyResult<Py<PyAny>> {
        let given = positions.get_item("positions")?;
        let given = given.ok_or_else(|| PyValueError::new_err("positions are missing"))?;
        let on_gpu = if let Ok(other) = given.cast::<GpuMesh>() {
            Some(Moved::Mesh(other.get().on(&self.0)?))
        } else if let Ok(array) = given.cast::<GpuArray>() {
            let (contents, index) = array.get().places(&self.0)?;
            Some(Moved::Array(contents, index))
        } else if mesh.is_instance_of::<GpuMesh>() {
            Some(Moved::Here(Args(positions).rows::<3>("positions")?))
        } else {
            None
        };
        if let Some(positions) = on_gpu {
            if reports::on() {
                return Err(PyValueError::new_err(
                    "details need the mesh on the CPU. Copy it first with .numpy()",
                ));
            }
            return Ok(self.move_on_gpu(py, mesh, positions)?.into_any());
        }
        let mesh = one(mesh)?;
        let positions = Args(positions).rows::<3>("positions")?;
        let cache = self.0.prepared.lock().remove(&mesh.number);
        // Something that still uses it keeps it.
        let cache = cache.and_then(Arc::into_inner).unwrap_or_default();
        let (moved, cache) = self.0.run(py, |engines| {
            engines
                .mesh
                .with_moved_vertices(&mesh.handle, cache, &positions)
        })?;
        let moved = Mesh::new(moved);
        moved.0.gpus.lock().push(Arc::downgrade(&self.0));
        self.0
            .prepared
            .lock()
            .insert(moved.0.number, Arc::new(cache));
        Ok(Py::new(py, moved)?.into_any())
    }

    fn _preview(
        &self,
        py: Python<'_>,
        operation: &str,
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
        allow_open: bool,
        sheets: Option<&str>,
        reject: Vec<String>,
        crease_angle: Angle,
    ) -> PyResult<Preview> {
        // The second mesh gets its place later.
        placed(second)?;
        one(second)?;
        let job = Job::new(
            operation,
            first,
            second,
            allow_open,
            sheets,
            reject,
            crease_angle,
        )?;
        let live = unlocked(py, || {
            let (mesh, matrix) = job.ready(0)?;
            let first = crate::cpu::Left {
                mesh,
                matrix,
                operands: Vec::new(),
            };
            let (second, _) = job.ready(1)?;
            let sheets = job.sheets_at(0);
            let open = sheets.map(|sheet| allow_open || sheet == 1);
            LiveBoolean::new(operation, first.whole()?, second, sheets, open)
        })?;
        Ok(Preview {
            gpu: self.0.clone(),
            live: Mutex::new(Some(live)),
        })
    }

    /// Frees what the GPU holds for a mesh. It goes with the mesh anyway.
    fn release(&self, mesh: &Bound<'_, PyAny>) -> PyResult<()> {
        let mesh = one(mesh)?;
        self.0.forget(mesh.number);
        Ok(())
    }

    /// Ends the connection and frees everything on the GPU.
    fn close(&self, py: Python<'_>) {
        py.detach(|| {
            let engines = self.0.engines.write().take();
            self.0.prepared.lock().clear();
            if let Some(engines) = engines {
                engines.boolean.clear();
                engines.boolean.device().destroy();
            }
        });
    }

    #[getter]
    fn closed(&self, py: Python<'_>) -> bool {
        py.detach(|| self.0.engines.read().is_none())
    }

    /// For tests: how many buffers exist.
    fn _buffers(&self, py: Python<'_>) -> PyResult<isize> {
        self.0.run(py, |engines| {
            let device = engines.boolean.device();
            // Those of finished work go only now.
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            Ok(device.get_internal_counters().hal.buffers.read())
        })
    }

    /// For tests: asks for a buffer of this size.
    fn _allocate(&self, py: Python<'_>, bytes: u64) -> PyResult<()> {
        self.0.run(py, |engines| {
            let _ = engines
                .boolean
                .device()
                .create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
            Ok(())
        })
    }

    /// For tests: the GPU goes away, as after a crash of the driver.
    fn _lose(&self, py: Python<'_>) {
        py.detach(|| {
            if let Some(engines) = &*self.0.engines.read() {
                engines.boolean.device().destroy();
            }
        });
    }
}

/// A mesh in the memory of the GPU.
#[pyclass(frozen, module = "crater")]
pub struct GpuMesh {
    gpu: Arc<Inner>,
    arrays: Mutex<Option<Arc<GpuArrays>>>,
    size: (usize, usize),
    tidy: Tidy,
    operands: Option<Vec<u32>>,
    uploaded: bool,
    tree: Tree,
}

impl GpuMesh {
    /// Its arrays, for an operation on this `Gpu`.
    fn on(&self, gpu: &Arc<Inner>) -> PyResult<Arc<GpuArrays>> {
        if !Arc::ptr_eq(&self.gpu, gpu) {
            return Err(PyValueError::new_err(
                "this GpuMesh belongs to another Gpu. Copy it first with .numpy()",
            ));
        }
        open(&self.arrays, "GpuMesh")
    }
}

fn open(arrays: &Mutex<Option<Arc<GpuArrays>>>, name: &str) -> PyResult<Arc<GpuArrays>> {
    let arrays = arrays.lock().clone();
    arrays.ok_or_else(|| CraterError::new_err(format!("this {name} was closed")))
}

/// Vertices and triangles, as a named tuple.
fn size_of(py: Python<'_>, (vertices, triangles): (usize, usize)) -> PyResult<Bound<'_, PyAny>> {
    py.import("crater")?
        .getattr("Size")?
        .call1((vertices, triangles))
}

const CHANNELS: [(&str, bool, usize); 7] = [
    ("positions", false, 3),
    ("indices", true, 3),
    ("normals", false, 3),
    ("uvs", false, 2),
    ("colors", false, 4),
    ("tangents", false, 4),
    ("materials", true, 1),
];

/// The arrays that the caller passed, ready to write.
fn targets<'py>(
    into: [Option<&Bound<'py, PyAny>>; 7],
    size: (usize, usize),
) -> PyResult<Vec<(&'static str, usize, Target<'py>)>> {
    let mut found = Vec::new();
    for ((name, whole, columns), into) in CHANNELS.into_iter().zip(into) {
        let Some(into) = into else {
            continue;
        };
        let count = if whole { size.1 } else { size.0 };
        let target = Target::new(into, name, whole, columns, count)?;
        found.push((name, count * columns, target));
    }
    Ok(found)
}

#[pymethods]
impl GpuMesh {
    /// Copies the mesh into ordinary memory.
    fn numpy(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let arrays = open(&self.arrays, "GpuMesh")?;
        let mesh = self
            .gpu
            .run(py, |engines| engines.tidied(&arrays, self.tidy))?;
        let mesh = MeshHandle::from_mesh(mesh);
        match &self.operands {
            Some(operands) => {
                Ok(BooleanResult::make(py, Arc::new(mesh), operands.clone())?.into_any())
            }
            None => Ok(Py::new(py, Mesh::new(mesh))?.into_any()),
        }
    }

    /// Copies only the arrays that you pass, into them.
    #[pyo3(signature = (*, positions=None, indices=None, normals=None, uvs=None, colors=None, tangents=None, materials=None))]
    fn read_into<'py>(
        &self,
        py: Python<'py>,
        positions: Option<&Bound<'py, PyAny>>,
        indices: Option<&Bound<'py, PyAny>>,
        normals: Option<&Bound<'py, PyAny>>,
        uvs: Option<&Bound<'py, PyAny>>,
        colors: Option<&Bound<'py, PyAny>>,
        tangents: Option<&Bound<'py, PyAny>>,
        materials: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let arrays = open(&self.arrays, "GpuMesh")?;
        let into = [
            positions, indices, normals, uvs, colors, tangents, materials,
        ];
        let mut targets = targets(into, self.size)?;
        let mut parts = Vec::new();
        let mut slices: Vec<&mut [u8]> = Vec::new();
        for (name, length, target) in &mut targets {
            let part = arrays.parts().iter().find(|part| part.0 == *name);
            let part = part.ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!("the mesh has no {name}"))
            })?;
            parts.push((&part.2, *length * 4));
            slices.push(match target {
                Target::Float(_) => bytemuck::cast_slice_mut(&mut target.floats()?[..*length]),
                _ => bytemuck::cast_slice_mut(&mut target.words()?[..*length]),
            });
        }
        self.gpu.run(py, |engines| {
            engines.download(&parts, |i, bytes| slices[i].copy_from_slice(bytes))
        })?;
        size_of(py, self.size)
    }

    /// Vertices and triangles. After a Boolean some vertices are not used.
    #[getter]
    fn size<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        size_of(py, self.size)
    }

    #[getter]
    fn vertex_count(&self) -> usize {
        self.size.0
    }

    #[getter]
    fn triangle_count(&self) -> usize {
        self.size.1
    }

    /// The CPU finished this mesh, and it was copied to the GPU.
    #[getter]
    fn uploaded(&self) -> bool {
        self.uploaded
    }

    #[getter]
    fn closed(&self) -> bool {
        self.arrays.lock().is_none()
    }

    /// Frees the memory. Deleting the object does the same.
    fn close(&self) {
        let gone = (self.arrays.lock().take(), self.tree.lock().take());
        drop(gone);
    }

    fn __enter__(own: Py<Self>) -> Py<Self> {
        own
    }

    fn __exit__(
        &self,
        _kind: &Bound<'_, PyAny>,
        _error: &Bound<'_, PyAny>,
        _trace: &Bound<'_, PyAny>,
    ) {
        self.close();
    }

    fn __repr__(&self) -> String {
        let (vertices, triangles) = self.size;
        format!("<crater.GpuMesh with {vertices} vertices and {triangles} triangles>")
    }
}

/// A Boolean of two meshes that runs again whenever the second one moves.
#[pyclass(frozen, module = "crater")]
pub struct Preview {
    gpu: Arc<Inner>,
    live: Mutex<Option<LiveBoolean>>,
}

fn gone() -> Error {
    Error::new("this Preview was closed")
}

impl Preview {
    /// Waits for other threads without holding the GIL, which they may need.
    fn live(&self, py: Python<'_>) -> MutexGuard<'_, Option<LiveBoolean>> {
        loop {
            if let Some(live) = self.live.try_lock() {
                return live;
            }
            py.detach(|| drop(self.live.lock()));
        }
    }
}

#[pymethods]
impl Preview {
    /// Puts the second mesh into this place, and cuts. The matrix is 4 by 4,
    /// with the movement in the last column.
    #[pyo3(name = "move", signature = (matrix=None))]
    fn place(&self, py: Python<'_>, matrix: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let place = matrix.map(self::matrix).transpose()?;
        let place = place.unwrap_or(crater::Mat4::IDENTITY);
        self.gpu.run(py, |engines| {
            let mut live = self.live.lock();
            let live = live.as_mut().ok_or_else(gone)?;
            block_on(live.place(&engines.boolean, place))
        })
    }

    /// Vertices and triangles of the result. Some vertices are not used.
    #[getter]
    fn size<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let size = {
            let live = self.live(py);
            let live = live.as_ref().ok_or_else(gone);
            live.and_then(LiveBoolean::size).map_err(|e| raise(&e))?
        };
        size_of(py, size)
    }

    /// Writes only the arrays that you pass, into them.
    #[pyo3(signature = (*, positions=None, indices=None, normals=None, uvs=None, colors=None, tangents=None, materials=None))]
    fn read_into<'py>(
        &self,
        py: Python<'py>,
        positions: Option<&Bound<'py, PyAny>>,
        indices: Option<&Bound<'py, PyAny>>,
        normals: Option<&Bound<'py, PyAny>>,
        uvs: Option<&Bound<'py, PyAny>>,
        colors: Option<&Bound<'py, PyAny>>,
        tangents: Option<&Bound<'py, PyAny>>,
        materials: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let into = [
            positions, indices, normals, uvs, colors, tangents, materials,
        ];
        let size = {
            let live = self.live(py);
            let live = live.as_ref().ok_or_else(gone).map_err(|e| raise(&e))?;
            let size = live.size().map_err(|e| raise(&e))?;
            let mut targets = targets(into, size)?;
            let mut floats = Vec::new();
            let mut words = Vec::new();
            for (name, length, target) in &mut targets {
                match target {
                    Target::Float(_) => floats.push((*name, &mut target.floats()?[..*length])),
                    _ => words.push((*name, &mut target.words()?[..*length])),
                }
            }
            unlocked(py, || {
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
                        let none = || Error::new("the meshes have no materials");
                        out.copy_from_slice(&ids.ok_or_else(none)?);
                    }
                }
                Ok(())
            })?;
            size
        };
        size_of(py, size)
    }

    /// The result as a mesh of its own, without unused vertices.
    fn numpy(&self, py: Python<'_>) -> PyResult<Py<BooleanResult>> {
        let (mesh, operands) = unlocked(py, || {
            let live = self.live.lock();
            let live = live.as_ref().ok_or_else(gone)?;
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
        })?;
        BooleanResult::make(py, Arc::new(mesh), operands)
    }

    /// The result in the memory of the GPU. Later moves don't change it.
    fn keep(&self, py: Python<'_>) -> PyResult<Py<GpuMesh>> {
        let (arrays, operands) = self.gpu.run(py, |engines| {
            let mut live = self.live.lock();
            let live = live.as_mut().ok_or_else(gone)?;
            let operands = live.origins()?.into_iter().map(|(operand, _)| operand);
            let operands = operands.collect();
            Ok((live.keep(&engines.mesh)?, operands))
        })?;
        Gpu(self.gpu.clone()).kept(py, arrays, Tidy::Trim, Some(operands), false)
    }

    /// Frees the memory. Deleting the object does the same.
    fn close(&self, py: Python<'_>) {
        py.detach(|| {
            let gone = self.live.lock().take();
            drop(gone);
        });
    }

    #[getter]
    fn closed(&self, py: Python<'_>) -> bool {
        self.live(py).is_none()
    }

    fn __enter__(own: Py<Self>) -> Py<Self> {
        own
    }

    fn __exit__(
        &self,
        py: Python<'_>,
        _kind: &Bound<'_, PyAny>,
        _error: &Bound<'_, PyAny>,
        _trace: &Bound<'_, PyAny>,
    ) {
        self.close(py);
    }
}

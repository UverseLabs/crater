//! `crater.Gpu`: the same operations on the GPU, with results in NumPy or in
//! the memory of the GPU.
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use crater::{Mesh as EngineMesh, MeshAttributes, wgpu};
use crater_bind::MeshHandle;
use crater_bind::finish::finish;
use crater_bind::gpu::GpuBooleanEngine;
use crater_bind::gpu_mesh::{GpuMeshCache, GpuMeshEngine};
use crater_bind::gpu_ops::GpuArrays;
use crater_bind::gpu_ops::live::LiveBoolean;
use crater_bind::host::Error;
use numpy::{IntoPyArray, PyArray1};
use parking_lot::{Mutex, MutexGuard};
use pollster::block_on;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::arrays::{Target, matrix, settings};
use crate::cpu::{Job, RepairParts, repair_parts};
use crate::mesh::{BooleanResult, Checks, Mesh, Shared, one, placed};
use crate::{
    CraterError, GpuLostError, GpuMemoryError, GpuUnavailableError, panicked, raise, unlocked,
};

pub struct Engines {
    boolean: GpuBooleanEngine,
    mesh: GpuMeshEngine,
}

/// What a `Gpu` shares with everything that it made.
pub struct Inner {
    /// One operation at a time: they share buffers of the engine.
    engines: Mutex<Option<Arc<Engines>>>,
    /// What the GPU holds for each mesh, by the number of the mesh.
    prepared: Mutex<HashMap<u64, Arc<GpuMeshCache>>>,
}

impl Inner {
    pub fn forget(&self, mesh: u64) {
        let gone = self.prepared.lock().remove(&mesh);
        drop(gone);
    }

    fn prepared(self: &Arc<Self>, mesh: &Shared) -> Arc<GpuMeshCache> {
        let mut all = self.prepared.lock();
        let own = all.entry(mesh.number).or_insert_with(|| {
            mesh.gpus.lock().push(Arc::downgrade(self));
            Arc::default()
        });
        own.clone()
    }

    /// Runs work on the GPU while other Python threads go on. Whatever the
    /// driver reports meanwhile belongs to this work.
    fn run<T: Send>(
        &self,
        py: Python<'_>,
        work: impl FnOnce(&Engines) -> crater_bind::Result<T> + Send,
    ) -> PyResult<T> {
        py.detach(|| {
            let engines = self.engines.lock();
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
    fn download(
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
        match told.try_recv() {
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
    fn mesh(&self, arrays: &GpuArrays, trim: bool) -> crater_bind::Result<EngineMesh> {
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
                operands,
                uploaded,
            },
        )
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
            engines: Mutex::new(Some(Arc::new(engines))),
            prepared: Mutex::default(),
        })))
    }

    /// The name of the GPU and of the interface to it.
    fn _info(&self, py: Python<'_>) -> PyResult<(String, String)> {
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
        crease_angle: f64,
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
        let steps = job.others.len();
        let cut = |engines: &Engines, steps: usize| {
            job.run(steps, |a, place_a, b, place_b, sheets| {
                let engine = &engines.boolean;
                block_on(engine.compute(&job.operation, a, place_a, b, place_b, sheets))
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
            let left = cut(engines, steps.saturating_sub(1))?;
            let first = left.whole()?;
            let last = job.others.last().map(|last| &last.mesh.handle);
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
                allow_open || steps > 1 || sheets[0] == 1,
                allow_open || sheets[1] == 1,
            ];
            // The last mesh gets its checks here.
            job.ready(steps)?;
            let mut live = LiveBoolean::new(&job.operation, first, last.clone(), sheets, open)?;
            block_on(live.place(&engines.boolean, job.others[steps - 1].matrix))?;
            let origins = live.origins()?.into_iter();
            let operands = origins.map(|(operand, t)| match operand {
                0 => left.operands[t as usize],
                _ => steps as u32,
            });
            Ok((live.keep(&engines.mesh)?, operands.collect(), false))
        })?;
        Ok(self.kept(py, arrays, Some(operands), uploaded)?.into_any())
    }

    fn _repair<'py>(
        &self,
        py: Python<'py>,
        mesh: &Bound<'py, PyAny>,
        holes: &str,
        stitch: Option<f32>,
        options: &Bound<'py, PyDict>,
        reject: Vec<String>,
        crease_angle: f64,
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
            let done = finish(first, holes == "all")?;
            let arrays = keep.then(|| engines.mesh.upload(done.mesh.mesh()));
            Ok((done, arrays))
        })?;
        repair_parts(py, done, |mesh| match arrays {
            Some(arrays) => Ok(self.kept(py, arrays, None, true)?.into_bound(py).into_any()),
            None => Ok(Bound::new(py, Mesh::new(mesh))?.into_any()),
        })
    }

    fn _simplify(
        &self,
        py: Python<'_>,
        mesh: &Bound<'_, PyAny>,
        target: f64,
        is_count: bool,
        options: &Bound<'_, PyDict>,
        reject: Vec<String>,
        crease_angle: f64,
        keep: bool,
    ) -> PyResult<Py<PyAny>> {
        let (mesh, options) = (one(mesh)?, settings(options)?);
        let checks = Checks {
            defects: reject,
            angle: crease_angle,
        };
        let cache = self.0.prepared(&mesh);
        let own = &mesh.handle;
        let (found, arrays, uploaded) = self.0.run(py, |engines| {
            checks.run(own)?;
            let engine = &engines.mesh;
            if keep {
                let kept = engine.simplify_on_gpu(own, &cache, target, is_count, options.clone());
                if let Some(arrays) = block_on(kept)? {
                    return Ok((None, Some(arrays), false));
                }
            }
            let found = block_on(engine.simplify(own, &cache, target, is_count, options))?;
            let arrays = keep.then(|| engine.upload(found.mesh()));
            Ok((Some(found), arrays, true))
        })?;
        match (arrays, found) {
            (Some(arrays), _) => Ok(self.kept(py, arrays, None, uploaded)?.into_any()),
            (None, Some(found)) => Ok(Py::new(py, Mesh::new(found))?.into_any()),
            (None, None) => unreachable!("one of them is there"),
        }
    }

    fn _smooth(
        &self,
        py: Python<'_>,
        mesh: &Bound<'_, PyAny>,
        iterations: u32,
        keep_volume: bool,
        options: &Bound<'_, PyDict>,
        reject: Vec<String>,
        crease_angle: f64,
        keep: bool,
    ) -> PyResult<Py<PyAny>> {
        let (mesh, options) = (one(mesh)?, settings(options)?);
        let checks = Checks {
            defects: reject,
            angle: crease_angle,
        };
        let cache = self.0.prepared(&mesh);
        let (arrays, found) = self.0.run(py, |engines| {
            checks.run(&mesh.handle)?;
            let engine = &engines.mesh;
            let smooth = engine.smooth(&mesh.handle, &cache, iterations, keep_volume, options);
            let arrays = block_on(smooth)?;
            let found = if keep {
                None
            } else {
                Some(engines.mesh(&arrays, false)?)
            };
            Ok((arrays, found))
        })?;
        match found {
            Some(found) => Ok(Py::new(py, Mesh::new(MeshHandle::from_mesh(found)))?.into_any()),
            None => Ok(self.kept(py, arrays, None, false)?.into_any()),
        }
    }

    fn _inspect(&self, py: Python<'_>, mesh: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        let mesh = one(mesh)?;
        let cache = self.0.prepared(&mesh);
        self.0.run(py, |engines| {
            Ok(block_on(engines.mesh.inspect(&mesh.handle, &cache))?.0)
        })
    }

    fn _inspect_kept(&self, py: Python<'_>, mesh: &Bound<'_, PyAny>) -> PyResult<GpuArray> {
        let mesh = one(mesh)?;
        let cache = self.0.prepared(&mesh);
        let arrays = self.0.run(py, |engines| {
            block_on(engines.mesh.inspect_on_gpu(&mesh.handle, &cache))
        })?;
        Ok(GpuArray {
            gpu: self.0.clone(),
            arrays: Mutex::new(Some(Arc::new(arrays))),
        })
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
        crease_angle: f64,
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
            LiveBoolean::new(&job.operation, first.whole()?, second, sheets, open)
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
            let engines = self.0.engines.lock().take();
            self.0.prepared.lock().clear();
            if let Some(engines) = engines {
                engines.boolean.clear();
                engines.boolean.device().destroy();
            }
        });
    }

    #[getter]
    fn closed(&self, py: Python<'_>) -> bool {
        py.detach(|| self.0.engines.lock().is_none())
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
            if let Some(engines) = &*self.0.engines.lock() {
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
    operands: Option<Vec<u32>>,
    uploaded: bool,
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
        let trim = self.operands.is_some();
        let mesh = self.gpu.run(py, |engines| engines.mesh(&arrays, trim))?;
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
        let gone = self.arrays.lock().take();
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

/// Numbers in the memory of the GPU.
#[pyclass(frozen, module = "crater")]
pub struct GpuArray {
    gpu: Arc<Inner>,
    arrays: Mutex<Option<Arc<GpuArrays>>>,
}

#[pymethods]
impl GpuArray {
    fn numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let arrays = open(&self.arrays, "GpuArray")?;
        let part = &arrays.parts()[0];
        let mut found: Vec<f32> = Vec::new();
        self.gpu.run(py, |engines| {
            engines.download(&[(&part.2, part.3 * 4)], |_, bytes| {
                found = bytemuck::pod_collect_to_vec(bytes);
            })
        })?;
        Ok(found.into_pyarray(py))
    }

    fn close(&self) {
        let gone = self.arrays.lock().take();
        drop(gone);
    }

    #[getter]
    fn closed(&self) -> bool {
        self.arrays.lock().is_none()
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
        Gpu(self.gpu.clone()).kept(py, arrays, Some(operands), false)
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

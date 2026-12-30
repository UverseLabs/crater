//! `crater.Gpu`: the same operations on the GPU, with results in NumPy or in
//! the memory of the GPU.
use std::sync::Arc;

use crater_bind::calls::cuts::Job;
use crater_bind::calls::gpu::{self as shared, Answer, Moved, write_live};
use crater_bind::gpu_ops::live::LiveBoolean;
use crater_bind::host::Value;
use parking_lot::MutexGuard;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::arrays::{Target, matrix, settings};
use crate::cpu::{RepairParts, chain_job, job, repair_parts};
use crate::kept::{GpuArray, Kept};
use crate::mesh::{Angle, BooleanResult, Mesh, checks, one, placed};
use crate::ops::{Args, new_mesh, plain};
use crate::values::to_python;
use crate::{CraterError, raise, unlocked};

/// A connection to the GPU, with the operations of the module.
#[pyclass(frozen, subclass, module = "crater._crater")]
pub struct Gpu(Arc<shared::Gpu>);

fn own(py: Python<'_>, mesh: shared::GpuMesh) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, GpuMesh(Arc::new(mesh)))?.into_any())
}

/// A result in the form that the Python half expects.
fn hand_over(py: Python<'_>, name: &str, answer: Answer) -> PyResult<Py<PyAny>> {
    match answer {
        Answer::Plain(out) => plain(py, name, out),
        Answer::Mesh(mesh, fields) => {
            let mesh = own(py, mesh)?;
            if fields.is_empty() {
                return Ok(mesh);
            }
            let all = to_python(py, name, Value::Object(fields))?;
            all.bind(py).cast::<PyDict>()?.set_item("mesh", mesh)?;
            Ok(all)
        }
        Answer::Many(all) => {
            let all = all.into_iter().map(|one| own(py, one));
            let all = all.collect::<PyResult<Vec<_>>>()?;
            Ok(PyList::new(py, all)?.into_any().unbind())
        }
        Answer::Sides(sides) => {
            let both = PyDict::new(py);
            for (name, side) in ["front", "back"].into_iter().zip(sides) {
                both.set_item(name, side.map(|side| own(py, side)).transpose()?)?;
            }
            Ok(both.into_any().unbind())
        }
        Answer::Kept(kept) => Ok(Py::new(py, Kept(Arc::new(kept)))?.into_any()),
    }
}

impl Gpu {
    fn cuts(&self, py: Python<'_>, job: &Job, keep: bool) -> PyResult<Py<PyAny>> {
        if keep {
            return own(py, unlocked(py, || self.0.cut_kept(job))?);
        }
        let (mesh, operands) = unlocked(py, || self.0.cut(job))?;
        Ok(BooleanResult::make(py, mesh, operands)?.into_any())
    }
}

#[pymethods]
impl Gpu {
    #[new]
    fn start(py: Python<'_>) -> PyResult<Self> {
        unlocked(py, shared::Gpu::start).map(Self)
    }

    /// The name, the interface to it, the kind and the driver.
    fn _info(&self, py: Python<'_>) -> PyResult<[String; 4]> {
        unlocked(py, || self.0.adapter())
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
        let job = job(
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
        let job = chain_job(mesh, steps, allow_open, reject, crease_angle)?;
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
        let checks = checks(reject, crease_angle);
        let (done, kept) = unlocked(py, || {
            self.0.repair(&mesh, holes, stitch, options, &checks, keep)
        })?;
        repair_parts(py, done, |mesh| match kept {
            Some(kept) => Ok(own(py, kept)?.into_bound(py)),
            None => Ok(new_mesh(py, mesh)?.into_bound(py)),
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
        let on_gpu = match &meshes[..] {
            [mesh] => mesh.cast::<GpuMesh>().ok().map(|mesh| mesh.get()),
            _ => None,
        };
        let args = Args {
            meshes: &meshes,
            named: args,
        };
        let (options, checks) = (settings(options)?, checks(reject, crease_angle));
        let on_gpu = on_gpu.map(|mesh| &*mesh.0);
        let task = self.0.prepare(name, on_gpu, &args, options, checks, keep)?;
        hand_over(py, name, unlocked(py, task)?)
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
        type One<'py> = (
            Bound<'py, PyAny>,
            Bound<'py, PyDict>,
            Bound<'py, PyDict>,
            Vec<String>,
            Angle,
        );
        let calls = calls.iter().map(|call| call.extract());
        let calls = calls.collect::<PyResult<Vec<One<'_>>>>()?;
        if calls.iter().any(|call| call.0.is_instance_of::<GpuMesh>()) {
            return Ok(None);
        }
        let mut all = Vec::with_capacity(calls.len());
        for (mesh, named, options, reject, angle) in &calls {
            let args = Args {
                meshes: std::slice::from_ref(mesh),
                named,
            };
            all.push((args, settings(options)?, checks(reject.clone(), *angle)));
        }
        let Some(task) = self.0.prepare_many(name, all, keep)? else {
            return Ok(None);
        };
        let answers = unlocked(py, task)?.into_iter();
        let results = answers.map(|answer| hand_over(py, name, answer));
        results.collect::<PyResult<_>>().map(Some)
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
        let on_gpu = mesh.cast::<GpuMesh>().ok().map(|mesh| mesh.get());
        let places = || {
            let args = Args {
                meshes: &[],
                named: positions,
            };
            Ok::<_, PyErr>(crater_bind::calls::Call::rows::<3>(&args, "positions")?)
        };
        let moved = if let Ok(other) = given.cast::<GpuMesh>() {
            Moved::Mesh(other.get().0.clone())
        } else if let Ok(array) = given.cast::<GpuArray>() {
            array.get().places()?
        } else if on_gpu.is_some() {
            Moved::Here(places()?)
        } else {
            let (mesh, positions) = (one(mesh)?, places()?);
            let moved = unlocked(py, || self.0.move_vertices(&mesh, &positions))?;
            return Ok(Py::new(py, Mesh(moved))?.into_any());
        };
        let moved = match on_gpu {
            Some(mesh) => unlocked(py, || self.0.move_on_gpu(&mesh.0, &moved)),
            None => {
                let mesh = one(mesh)?;
                unlocked(py, || self.0.move_vertices_kept(&mesh, &moved))
            }
        };
        own(py, moved?)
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
        let job = job(
            operation,
            first,
            second,
            allow_open,
            sheets,
            reject,
            crease_angle,
        )?;
        unlocked(py, || self.0.preview(&job)).map(Preview)
    }

    /// Frees what the GPU holds for a mesh. It goes with the mesh anyway.
    fn release(&self, mesh: &Bound<'_, PyAny>) -> PyResult<()> {
        let mesh = one(mesh)?;
        self.0.release(&mesh);
        Ok(())
    }

    /// Ends the connection and frees everything on the GPU.
    fn close(&self, py: Python<'_>) {
        py.detach(|| self.0.close());
    }

    #[getter]
    fn closed(&self, py: Python<'_>) -> bool {
        py.detach(|| self.0.is_closed())
    }

    /// For tests: how many buffers exist.
    fn _buffers(&self, py: Python<'_>) -> PyResult<isize> {
        unlocked(py, || self.0.buffers())
    }

    /// For tests: asks for a buffer of this size.
    fn _allocate(&self, py: Python<'_>, bytes: u64) -> PyResult<()> {
        unlocked(py, || self.0.allocate(bytes))
    }

    /// For tests: the GPU goes away, as after a crash of the driver.
    fn _lose(&self, py: Python<'_>) {
        py.detach(|| self.0.lose());
    }
}

/// A mesh in the memory of the GPU.
#[pyclass(frozen, module = "crater")]
pub struct GpuMesh(Arc<shared::GpuMesh>);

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
        let mesh = unlocked(py, || self.0.read())?;
        match &self.0.operands {
            Some(operands) => {
                Ok(BooleanResult::make(py, Arc::new(mesh), operands.clone())?.into_any())
            }
            None => new_mesh(py, mesh),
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
        let into = [
            positions, indices, normals, uvs, colors, tangents, materials,
        ];
        let mut targets = targets(into, self.0.size)?;
        let mut all: Vec<(&str, &mut [u8])> = Vec::new();
        for (name, length, target) in &mut targets {
            let bytes = match target {
                Target::Float(_) => bytemuck::cast_slice_mut(&mut target.floats()?[..*length]),
                _ => bytemuck::cast_slice_mut(&mut target.words()?[..*length]),
            };
            all.push((name, bytes));
        }
        unlocked(py, || self.0.read_into(all))?;
        size_of(py, self.0.size)
    }

    /// Vertices and triangles. After a Boolean some vertices are not used.
    #[getter]
    fn size<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        size_of(py, self.0.size)
    }

    #[getter]
    fn vertex_count(&self) -> usize {
        self.0.size.0
    }

    #[getter]
    fn triangle_count(&self) -> usize {
        self.0.size.1
    }

    /// The CPU finished this mesh, and it was copied to the GPU.
    #[getter]
    fn uploaded(&self) -> bool {
        self.0.uploaded
    }

    #[getter]
    fn closed(&self) -> bool {
        self.0.is_closed()
    }

    /// Frees the memory. Deleting the object does the same.
    fn close(&self) {
        self.0.close();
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
        let (vertices, triangles) = self.0.size;
        format!("<crater.GpuMesh with {vertices} vertices and {triangles} triangles>")
    }
}

/// A Boolean of two meshes that runs again whenever the second one moves.
#[pyclass(frozen, module = "crater")]
pub struct Preview(shared::Preview);

fn gone() -> PyErr {
    CraterError::new_err("this Preview was closed")
}

impl Preview {
    /// Waits for other threads without holding the GIL, which they may need.
    fn live(&self, py: Python<'_>) -> MutexGuard<'_, Option<LiveBoolean>> {
        loop {
            if let Some(live) = self.0.live.try_lock() {
                return live;
            }
            py.detach(|| drop(self.0.live.lock()));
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
        unlocked(py, || self.0.place(place))
    }

    /// Vertices and triangles of the result. Some vertices are not used.
    #[getter]
    fn size<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        size_of(py, unlocked(py, || self.0.size())?)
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
            let live = live.as_ref().ok_or_else(gone)?;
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
            unlocked(py, || write_live(live, floats, words))?;
            size
        };
        size_of(py, size)
    }

    /// The result as a mesh of its own, without unused vertices.
    fn numpy(&self, py: Python<'_>) -> PyResult<Py<BooleanResult>> {
        let (mesh, operands) = unlocked(py, || self.0.read())?;
        BooleanResult::make(py, Arc::new(mesh), operands)
    }

    /// The result in the memory of the GPU. Later moves don't change it.
    fn keep(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        own(py, unlocked(py, || self.0.keep())?)
    }

    /// Frees the memory. Deleting the object does the same.
    fn close(&self, py: Python<'_>) {
        py.detach(|| self.0.close());
    }

    #[getter]
    fn closed(&self, py: Python<'_>) -> bool {
        py.detach(|| self.0.is_closed())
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

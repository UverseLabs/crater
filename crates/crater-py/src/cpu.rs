//! Operations in ordinary memory, and what both kinds of Booleans share.
use std::path::PathBuf;

use crater_bind::MeshHandle;
use crater_bind::calls::cuts::{self, Job, Step};
use crater_bind::finish::Repaired;
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::arrays::settings;
use crate::mesh::{Angle, BooleanResult, Mesh, checks, one, placed, several};
use crate::{raise, unlocked};

pub fn job(
    operation: &str,
    mesh: &Bound<'_, PyAny>,
    others: &Bound<'_, PyAny>,
    allow_open: bool,
    sheets: Option<&str>,
    reject: Vec<String>,
    crease_angle: Angle,
) -> PyResult<Job> {
    let checks = checks(reject, crease_angle);
    let (first, others) = (placed(mesh)?, several(others)?);
    Job::new(operation, first, others, allow_open, sheets, checks).map_err(|error| raise(&error))
}

/// `steps` are the operation, the mesh, and whether that is a sheet.
pub fn chain_job(
    mesh: &Bound<'_, PyAny>,
    steps: Vec<(String, Bound<'_, PyAny>, bool)>,
    allow_open: bool,
    reject: Vec<String>,
    crease_angle: Angle,
) -> PyResult<Job> {
    let step = |(operation, other, sheet): (String, Bound<'_, PyAny>, bool)| {
        Ok(Step {
            operation,
            other: placed(&other)?,
            sheet,
        })
    };
    let steps = steps.into_iter().map(step).collect::<PyResult<_>>()?;
    let checks = checks(reject, crease_angle);
    Job::chain(placed(mesh)?, steps, allow_open, checks).map_err(|error| raise(&error))
}

#[pyfunction]
fn chain(
    py: Python<'_>,
    mesh: &Bound<'_, PyAny>,
    steps: Vec<(String, Bound<'_, PyAny>, bool)>,
    allow_open: bool,
    options: &Bound<'_, PyDict>,
    reject: Vec<String>,
    crease_angle: Angle,
) -> PyResult<Py<BooleanResult>> {
    let job = chain_job(mesh, steps, allow_open, reject, crease_angle)?;
    let options = settings(options)?;
    let (mesh, operands) = unlocked(py, || cuts::chain(&job, &options))?;
    BooleanResult::make(py, mesh, operands)
}

#[pyfunction]
fn boolean(
    py: Python<'_>,
    operation: &str,
    mesh: &Bound<'_, PyAny>,
    others: &Bound<'_, PyAny>,
    allow_open: bool,
    sheets: Option<&str>,
    reject: Vec<String>,
    crease_angle: Angle,
) -> PyResult<Py<BooleanResult>> {
    let job = job(
        operation,
        mesh,
        others,
        allow_open,
        sheets,
        reject,
        crease_angle,
    )?;
    let (mesh, operands) = unlocked(py, || cuts::cut(&job))?;
    BooleanResult::make(py, mesh, operands)
}

/// The mesh, whether it is closed, three counts, and where the triangles and
/// vertices come from and go to.
pub type RepairParts<'py> = (
    Bound<'py, PyAny>,
    bool,
    [u32; 3],
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
);

pub fn repair_parts<'py>(
    py: Python<'py>,
    done: Repaired,
    mesh: impl FnOnce(MeshHandle) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<RepairParts<'py>> {
    let counts = [
        done.holes_filled,
        done.triangles_removed,
        done.triangles_flipped,
    ];
    Ok((
        mesh(done.mesh)?,
        done.closed,
        counts,
        done.triangle_sources.into_pyarray(py),
        done.vertex_outputs.into_pyarray(py),
    ))
}

#[pyfunction]
fn repair<'py>(
    py: Python<'py>,
    mesh: &Bound<'py, PyAny>,
    holes: &str,
    stitch: Option<f32>,
    options: &Bound<'py, PyDict>,
    reject: Vec<String>,
    crease_angle: Angle,
) -> PyResult<RepairParts<'py>> {
    let (mesh, options) = (one(mesh)?, settings(options)?);
    let checks = checks(reject, crease_angle);
    let done = unlocked(py, || cuts::repair(&mesh, holes, stitch, &options, &checks))?;
    repair_parts(py, done, |mesh| {
        Ok(Bound::new(py, Mesh::new(mesh))?.into_any())
    })
}

/// From a file, or from its bytes.
#[pyfunction]
fn read(
    py: Python<'_>,
    path: Option<PathBuf>,
    bytes: Option<&Bound<'_, PyBytes>>,
    options: &Bound<'_, PyDict>,
) -> PyResult<Mesh> {
    let options = settings(options)?;
    let own = bytes.map(|bytes| bytes.as_bytes());
    let file = match path {
        Some(path) => py.detach(|| std::fs::read(path))?,
        None => Vec::new(),
    };
    let bytes = own.unwrap_or(&file);
    unlocked(py, || Ok(Mesh::new(MeshHandle::read(bytes, &options)?)))
}

#[pyfunction]
fn write<'py>(
    py: Python<'py>,
    mesh: &Bound<'py, PyAny>,
    path: Option<PathBuf>,
    format: &str,
) -> PyResult<Option<Bound<'py, PyBytes>>> {
    let mesh = one(mesh)?;
    let bytes = unlocked(py, || Ok(mesh.handle.write(format)?.0))?;
    match path {
        Some(path) => {
            py.detach(|| std::fs::write(path, bytes))?;
            Ok(None)
        }
        None => Ok(Some(PyBytes::new(py, &bytes))),
    }
}

/// Forgets what the Boolean engine prepared for recent meshes.
#[pyfunction]
fn clear_cache() {
    cuts::clear_cache();
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(boolean, m)?)?;
    m.add_function(wrap_pyfunction!(chain, m)?)?;
    m.add_function(wrap_pyfunction!(repair, m)?)?;
    m.add_function(wrap_pyfunction!(read, m)?)?;
    m.add_function(wrap_pyfunction!(write, m)?)?;
    m.add_function(wrap_pyfunction!(clear_cache, m)?)
}

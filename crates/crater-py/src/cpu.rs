//! Operations in ordinary memory, and what both kinds of Booleans share.
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use crater::Mat4;
use crater_bind::finish::{Repaired, finish};
use crater_bind::host::Value;
use crater_bind::placing::{scales_evenly, transformed};
use crater_bind::{BooleanEngine, BooleanOutput, MeshHandle, Result, check_closed};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::arrays::settings;
use crate::mesh::{BooleanResult, Checks, Mesh, Placed, one, placed, several};
use crate::unlocked;

/// One for the whole process. It keeps what it prepared for recent meshes.
fn engine() -> &'static BooleanEngine {
    static ENGINE: OnceLock<BooleanEngine> = OnceLock::new();
    ENGINE.get_or_init(BooleanEngine::new)
}

/// A Boolean of a mesh with one or more others, one after the other.
pub struct Job {
    pub operation: String,
    pub first: Placed,
    pub others: Vec<Placed>,
    pub allow_open: bool,
    /// Whether the first mesh is a sheet, and whether the others are.
    pub sheets: [bool; 2],
    pub checks: Checks,
}

/// What is there before the next cut.
pub struct Left {
    pub mesh: Arc<MeshHandle>,
    pub matrix: Mat4,
    /// The number of the mesh that each triangle comes from.
    pub operands: Vec<u32>,
}

impl Left {
    /// With the matrix worked in.
    pub fn whole(&self) -> Result<Arc<MeshHandle>> {
        if self.matrix == Mat4::IDENTITY {
            return Ok(self.mesh.clone());
        }
        let mesh = transformed(self.mesh.mesh(), &self.matrix)?;
        Ok(Arc::new(MeshHandle::from_mesh(mesh)))
    }
}

impl Job {
    pub fn new(
        operation: &str,
        mesh: &Bound<'_, PyAny>,
        others: &Bound<'_, PyAny>,
        allow_open: bool,
        sheets: Option<&str>,
        reject: Vec<String>,
        crease_angle: f64,
    ) -> PyResult<Self> {
        let sheets = match sheets {
            None => [false; 2],
            Some("first") => [true, false],
            Some("others") => [false, true],
            Some(_) => return Err(PyValueError::new_err("sheets must be 'first' or 'others'")),
        };
        Ok(Self {
            operation: operation.into(),
            first: placed(mesh)?,
            others: several(others)?,
            allow_open,
            sheets,
            checks: Checks {
                defects: reject,
                angle: crease_angle,
            },
        })
    }

    pub fn sheets_at(&self, step: usize) -> [u8; 2] {
        [(step == 0 && self.sheets[0]).into(), self.sheets[1].into()]
    }

    /// The mesh as the engine takes it: without stretching in the matrix.
    pub fn ready(&self, number: usize) -> Result<(Arc<MeshHandle>, Mat4)> {
        let from = number
            .checked_sub(1)
            .map_or(&self.first, |i| &self.others[i]);
        let mesh = &from.mesh.handle;
        let (mesh, matrix) = if scales_evenly(&from.matrix) {
            (mesh.clone(), from.matrix)
        } else {
            let mesh = transformed(mesh.mesh(), &from.matrix)?;
            (Arc::new(MeshHandle::from_mesh(mesh)), Mat4::IDENTITY)
        };
        if mesh.mesh().triangle_count() > 0 {
            self.checks.run(&mesh)?;
            if !self.allow_open && !self.sheets[usize::from(number > 0)] {
                let name = match number {
                    0 => "The first mesh".into(),
                    1 if self.others.len() == 1 => "The second mesh".into(),
                    _ => format!("Mesh {}", number + 1),
                };
                check_closed(&mesh, &name)?;
            }
        }
        Ok((mesh, matrix))
    }

    /// Cuts with the first `steps` of the others.
    pub fn run(
        &self,
        steps: usize,
        compute: impl Fn(&MeshHandle, &[f32], &MeshHandle, &[f32], &[u8]) -> Result<BooleanOutput>,
    ) -> Result<Left> {
        let (mesh, matrix) = self.ready(0)?;
        let operands = vec![0; mesh.mesh().triangle_count()];
        let mut left = Left {
            mesh,
            matrix,
            operands,
        };
        for step in 0..steps {
            let number = step as u32 + 1;
            let (mesh, matrix) = self.ready(step + 1)?;
            let count = mesh.mesh().triangle_count();
            // An earlier result can be empty, and so can what is left here.
            if left.operands.is_empty() || count == 0 {
                let other = match self.operation.as_str() {
                    "union" => left.operands.is_empty(),
                    "intersect" => count == 0,
                    _ => false,
                };
                if other {
                    left = Left {
                        mesh,
                        matrix,
                        operands: vec![number; count],
                    };
                }
                continue;
            }
            let places = [left.matrix, matrix].map(|m| m.to_cols_array());
            let sheets = self.sheets_at(step);
            let mut output = compute(&left.mesh, &places[0], &mesh, &places[1], &sheets)?;
            let origins = output.origins().0;
            let own = |from: u32| match from {
                u32::MAX => number,
                from => left.operands[from as usize],
            };
            let operands = origins.into_iter().map(own).collect();
            left = Left {
                mesh: Arc::new(output.take().expect("nobody took it before")),
                matrix: Mat4::IDENTITY,
                operands,
            };
        }
        Ok(left)
    }
}

/// A mesh from the fields of a result.
pub fn mesh_in(value: Value) -> Result<MeshHandle> {
    if let Value::Object(fields) = value {
        for (_, value) in fields {
            if let Value::Mesh(mesh) = value {
                return Ok(MeshHandle::from_mesh(mesh));
            }
        }
    }
    Err(crater_bind::host::Error::new("the result has no mesh"))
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
    crease_angle: f64,
) -> PyResult<Py<BooleanResult>> {
    let job = Job::new(
        operation,
        mesh,
        others,
        allow_open,
        sheets,
        reject,
        crease_angle,
    )?;
    let (mesh, operands) = unlocked(py, || {
        let cut = |a: &MeshHandle, place_a: &[f32], b: &MeshHandle, place_b: &[f32], s: &[u8]| {
            engine().compute(&job.operation, a, place_a, b, place_b, s)
        };
        let left = job.run(job.others.len(), cut)?;
        Ok((left.whole()?, left.operands))
    })?;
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
    crease_angle: f64,
) -> PyResult<RepairParts<'py>> {
    let (mesh, options) = (one(mesh)?, settings(options)?);
    let checks = Checks {
        defects: reject,
        angle: crease_angle,
    };
    let done = unlocked(py, || {
        checks.run(&mesh.handle)?;
        let first = mesh.handle.repair(holes != "none", stitch, &options)?;
        finish(first, holes == "all")
    })?;
    repair_parts(py, done, |mesh| {
        Ok(Bound::new(py, Mesh::new(mesh))?.into_any())
    })
}

#[pyfunction]
fn simplify(
    py: Python<'_>,
    mesh: &Bound<'_, PyAny>,
    target: f64,
    is_count: bool,
    options: &Bound<'_, PyDict>,
    reject: Vec<String>,
    crease_angle: f64,
) -> PyResult<Mesh> {
    let (mesh, options) = (one(mesh)?, settings(options)?);
    let checks = Checks {
        defects: reject,
        angle: crease_angle,
    };
    unlocked(py, || {
        checks.run(&mesh.handle)?;
        Ok(Mesh::new(mesh.handle.simplify(target, is_count, &options)?))
    })
}

#[pyfunction]
fn smooth(
    py: Python<'_>,
    mesh: &Bound<'_, PyAny>,
    iterations: u32,
    keep_volume: bool,
    options: &Bound<'_, PyDict>,
    reject: Vec<String>,
    crease_angle: f64,
) -> PyResult<Mesh> {
    let (mesh, options) = (one(mesh)?, settings(options)?);
    let checks = Checks {
        defects: reject,
        angle: crease_angle,
    };
    unlocked(py, || {
        checks.run(&mesh.handle)?;
        let found = mesh.handle.smooth(iterations, keep_volume, &options)?;
        Ok(Mesh::new(mesh_in(found)?))
    })
}

/// Triangles, three kinds of bad edges, area, volume and two corners.
#[pyfunction]
fn inspect(py: Python<'_>, mesh: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let mesh = one(mesh)?;
    unlocked(py, || Ok(mesh.handle.inspect()?.0))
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
    engine().clear();
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(boolean, m)?)?;
    m.add_function(wrap_pyfunction!(repair, m)?)?;
    m.add_function(wrap_pyfunction!(simplify, m)?)?;
    m.add_function(wrap_pyfunction!(smooth, m)?)?;
    m.add_function(wrap_pyfunction!(inspect, m)?)?;
    m.add_function(wrap_pyfunction!(read, m)?)?;
    m.add_function(wrap_pyfunction!(write, m)?)?;
    m.add_function(wrap_pyfunction!(clear_cache, m)?)
}

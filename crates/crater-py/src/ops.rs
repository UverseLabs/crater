//! The operations of `crater-bind` by name. Python's functions list and
//! explain the arguments.
use std::sync::Arc;

use crater::Mat4;
use crater_bind::MeshHandle;
use crater_bind::calls::ops::{Out, prepare};
use crater_bind::calls::{Call, Placed, Shared};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::arrays::{float_rows, list, matrix, rows_of, settings};
use crate::mesh::{Angle, Mesh, checks, no_mesh, one, placed};
use crate::values::{to_python, wrap_lines};
use crate::{Fail, unlocked};

/// The meshes of a call, each alone or with a matrix, and its arguments by name.
pub struct Args<'a, 'py> {
    pub meshes: &'a [Bound<'py, PyAny>],
    pub named: &'a Bound<'py, PyDict>,
}

type Got<T> = Result<T, Fail>;

fn wrong_type(text: String) -> Fail {
    PyTypeError::new_err(text).into()
}

fn wrong_value(text: String) -> Fail {
    PyValueError::new_err(text).into()
}

impl<'py> Args<'_, 'py> {
    fn find(&self, name: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
        Ok(self.named.get_item(name)?.filter(|value| !value.is_none()))
    }

    fn get(&self, name: &str) -> PyResult<Bound<'py, PyAny>> {
        let missing = || PyTypeError::new_err(format!("{name} is missing"));
        self.find(name)?.ok_or_else(missing)
    }

    fn vertices(&self, name: &str) -> PyResult<Option<Vec<f32>>> {
        let value = self.get(name)?;
        if let Ok(mesh) = value.cast::<Mesh>() {
            return Ok(Some(mesh.get().mesh().vertices().as_flattened().to_vec()));
        }
        if value.cast::<crate::gpu::GpuMesh>().is_ok() {
            return Err(no_mesh(&value)?);
        }
        Ok(None)
    }
}

impl Call for Args<'_, '_> {
    type Fail = Fail;

    fn one(&self) -> Got<Arc<Shared>> {
        match self.meshes {
            [mesh] => Ok(one(mesh)?),
            _ => Err(wrong_value("this operation takes one mesh".into())),
        }
    }

    fn placed(&self) -> Got<Vec<Placed>> {
        Ok(self.meshes.iter().map(placed).collect::<PyResult<_>>()?)
    }

    fn number(&self, name: &str) -> Got<f64> {
        let wrong = |_| wrong_type(format!("{name} must be a number"));
        let number: f64 = self.get(name)?.extract().map_err(wrong)?;
        if number.is_nan() {
            return Err(wrong_value(format!("{name} must be a number")));
        }
        Ok(number)
    }

    fn maybe_number(&self, name: &str) -> Got<Option<f64>> {
        self.find(name)?.map(|_| self.number(name)).transpose()
    }

    fn count(&self, name: &str) -> Got<u32> {
        let value = self.get(name)?;
        let wrong = |_| wrong_type(format!("{name} must be a whole number"));
        let number: i128 = value
            .call_method0("__index__")
            .and_then(|whole| whole.extract())
            .map_err(wrong)?;
        u32::try_from(number)
            .map_err(|_| wrong_value(format!("{name} must be from 0 to 4294967295, not {number}")))
    }

    fn flag(&self, name: &str) -> Got<bool> {
        Ok(self.get(name)?.extract()?)
    }

    fn text(&self, name: &str) -> Got<String> {
        Ok(self.get(name)?.extract()?)
    }

    fn maybe_text(&self, name: &str) -> Got<Option<String>> {
        self.find(name)?.map(|_| self.text(name)).transpose()
    }

    fn rows<const N: usize>(&self, name: &str) -> Got<Vec<f32>> {
        let rows = float_rows::<N>(&self.get(name)?, name)?;
        let bad = |row: &[f32; N]| row.iter().any(|v| !v.is_finite());
        if let Some(row) = rows.iter().position(bad) {
            return Err(wrong_value(format!(
                "{name} has a number in row {row} that is not finite"
            )));
        }
        Ok(rows.into_flattened())
    }

    fn any_rows<const N: usize>(&self, name: &str) -> Got<Vec<f32>> {
        Ok(float_rows::<N>(&self.get(name)?, name)?.into_flattened())
    }

    fn wide_rows<const N: usize>(&self, name: &str) -> Got<Vec<f64>> {
        Ok(rows_of::<f64, N>(&self.get(name)?, name, "float64")?.into_flattened())
    }

    fn points(&self, name: &str) -> Got<Vec<f32>> {
        match self.vertices(name)? {
            Some(vertices) => Ok(vertices),
            None => self.rows::<3>(name),
        }
    }

    fn any_points(&self, name: &str) -> Got<Vec<f32>> {
        match self.vertices(name)? {
            Some(vertices) => Ok(vertices),
            None => self.any_rows::<3>(name),
        }
    }

    fn place(&self, name: &str) -> Got<Vec<f64>> {
        let place = self.doubles(name)?;
        if place.len() != 3 {
            let text = format!("{name} must have three numbers, not {}", place.len());
            return Err(wrong_value(text));
        }
        Ok(place)
    }

    fn doubles(&self, name: &str) -> Got<Vec<f64>> {
        Ok(list(&self.get(name)?, name, "float64")?)
    }

    fn floats(&self, name: &str) -> Got<Vec<f32>> {
        Ok(list(&self.get(name)?, name, "float32")?)
    }

    fn maybe_floats(&self, name: &str) -> Got<Option<Vec<f32>>> {
        self.find(name)?.map(|_| self.floats(name)).transpose()
    }

    fn uints(&self, name: &str) -> Got<Vec<u32>> {
        Ok(list(&self.get(name)?, name, "uint32")?)
    }

    fn matrix(&self, name: &str) -> Got<Vec<f32>> {
        let place = self.find(name)?.map(|value| matrix(&value)).transpose()?;
        Ok(place.unwrap_or(Mat4::IDENTITY).to_cols_array().to_vec())
    }

    fn set(&self, name: &str, value: bool) -> String {
        format!("{name}={}", if value { "True" } else { "False" })
    }
}

/// A result in ordinary memory.
pub fn plain(py: Python<'_>, name: &str, out: Out) -> PyResult<Py<PyAny>> {
    match out {
        Out::Value(value) => to_python(py, name, value),
        Out::Lines(lines) => wrap_lines(py, &lines),
        Out::Mesh(mesh) => new_mesh(py, mesh),
    }
}

pub fn new_mesh(py: Python<'_>, mesh: MeshHandle) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, Mesh::new(mesh))?.into_any())
}

/// Does one operation.
#[pyfunction]
fn run(
    py: Python<'_>,
    name: &str,
    meshes: Vec<Bound<'_, PyAny>>,
    args: &Bound<'_, PyDict>,
    options: &Bound<'_, PyDict>,
    reject: Vec<String>,
    crease_angle: Angle,
) -> PyResult<Py<PyAny>> {
    let args = Args {
        meshes: &meshes,
        named: args,
    };
    let work = prepare(name, &args, settings(options)?)?;
    let checks = checks(reject, crease_angle);
    let out = unlocked(py, move || work(&checks))?;
    plain(py, name, out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run, m)?)
}

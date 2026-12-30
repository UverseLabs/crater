//! Results other than meshes in the memory of the GPU.
use std::sync::Arc;

use crater_bind::calls::gpu::Moved;
use crater_bind::calls::kept::{Kept as Stored, Part, Read};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::values::{Form, form, shaped, to_python, wrap_lines};
use crate::{raise, unlocked};

/// A result with one or more lists.
#[pyclass(frozen, module = "crater._crater")]
pub struct Kept(pub Arc<Stored>);

#[pymethods]
impl Kept {
    /// The result as the CPU's operation returns it.
    fn numpy(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match unlocked(py, || self.0.read())? {
            Read::Value(value) => to_python(py, &self.0.operation, value),
            Read::Lines(lines) => wrap_lines(py, &lines),
        }
    }

    /// The arrays on the GPU by name.
    fn arrays(&self) -> PyResult<Vec<(String, GpuArray)>> {
        let contents = self.0.open().map_err(|error| raise(&error))?;
        let all = contents.parts.iter().enumerate();
        Ok(all
            .map(|(index, part)| {
                let stored = self.0.clone();
                (
                    crate::values::python_name(&part.name),
                    GpuArray { stored, index },
                )
            })
            .collect())
    }

    /// Whether the result is only a list of numbers.
    #[getter]
    fn single(&self) -> PyResult<bool> {
        self.0.is_single().map_err(|error| raise(&error))
    }

    #[getter]
    fn uploaded(&self) -> bool {
        self.0.uploaded
    }

    #[getter]
    fn closed(&self) -> bool {
        self.0.is_closed()
    }

    fn close(&self) {
        self.0.close();
    }
}

/// Numbers in the memory of the GPU.
#[pyclass(frozen, module = "crater")]
pub struct GpuArray {
    stored: Arc<Stored>,
    index: usize,
}

impl GpuArray {
    /// It as one place for each vertex.
    pub fn places(&self) -> PyResult<Moved> {
        let contents = self.stored.open().map_err(|error| raise(&error))?;
        let part = &contents.parts[self.index];
        let shape = self.form(part).1;
        if part.kind != "f32" || shape.get(1) != Some(&3) || shape.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "positions must have the shape (n, 3), not {shape:?}"
            )));
        }
        Ok(Moved::List(self.stored.clone(), self.index))
    }

    fn form(&self, part: &Part) -> (Form, Vec<usize>) {
        let form = form(&self.stored.operation, &part.name, part.kind);
        let shape = form.shape(part.length);
        (form, shape)
    }
}

#[pymethods]
impl GpuArray {
    /// Copies them into ordinary memory.
    fn numpy(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let found = unlocked(py, || self.stored.read_part(self.index))?;
        let contents = self.stored.open().map_err(|error| raise(&error))?;
        shaped(py, found, self.form(&contents.parts[self.index]).0)
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        let contents = self.stored.open().map_err(|error| raise(&error))?;
        let shape = self.form(&contents.parts[self.index]).1;
        pyo3::types::PyTuple::new(py, shape)
    }

    /// The CPU finished these numbers, and they were copied to the GPU.
    #[getter]
    fn uploaded(&self) -> bool {
        self.stored.uploaded
    }

    /// Frees the memory. Deleting the object does the same.
    fn close(&self) {
        self.stored.close();
    }

    #[getter]
    fn closed(&self) -> bool {
        self.stored.is_closed()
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

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        if self.closed() {
            return Ok("<crater.GpuArray, closed>".into());
        }
        Ok(format!(
            "<crater.GpuArray of shape {}>",
            self.shape(py)?.str()?
        ))
    }
}

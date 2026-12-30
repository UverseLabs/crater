//! Everything the engine told during an operation, on its way to Python.
use crater_bind::reports::{self, Input, Source, Told, Vertices};
use numpy::{Element, IntoPyArray, IxDyn, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::mesh::Mesh;

/// From here on this thread collects.
#[pyfunction]
fn _listen() {
    reports::listen();
}

/// What was collected: for each report what its numbers mean, and where the
/// triangles of the results come from.
#[pyfunction]
fn _heard(py: Python<'_>) -> PyResult<(Bound<'_, PyList>, Bound<'_, PyList>)> {
    let heard = py.detach(reports::heard);
    let class = py.import("crater._details")?.getattr("Report")?;
    let notes = PyList::empty(py);
    for note in heard.notes {
        let report = told(&class, note.report, &[])?;
        let inputs = note.inputs.into_iter().map(|input| numbers(py, input));
        let inputs = PyList::new(py, inputs.collect::<PyResult<Vec<_>>>()?)?;
        notes.append((report, inputs, maybe(py, note.vertices)))?;
    }
    let sources = PyList::empty(py);
    for source in heard.sources {
        sources.append(source.map(|own| own_source(py, own)).transpose()?)?;
    }
    Ok((notes, sources))
}

fn array<T: Element>(py: Python<'_>, values: Vec<T>) -> Bound<'_, PyAny> {
    values.into_pyarray(py).into_any()
}

fn maybe<T: Element>(py: Python<'_>, values: Option<Vec<T>>) -> Bound<'_, PyAny> {
    match values {
        Some(values) => array(py, values),
        None => py.None().into_bound(py),
    }
}

fn numbers(py: Python<'_>, input: Input) -> PyResult<Bound<'_, PyTuple>> {
    let all = [
        input.triangles,
        input.vertices,
        input.meshes,
        input.vertex_meshes,
    ];
    PyTuple::new(py, all.map(|values| maybe(py, values)))
}

fn own_source(py: Python<'_>, source: Source) -> PyResult<Bound<'_, PyTuple>> {
    let several = |values: Vec<u32>| maybe(py, (!values.is_empty()).then_some(values));
    let vertices = |from: Vertices| {
        let count = from.weights.len();
        let weights = from.weights.into_flattened().into_pyarray(py);
        let all = [
            array(py, from.vertices),
            array(py, from.triangles),
            weights.reshape([count, 3])?.into_any(),
            several(from.inputs),
        ];
        PyTuple::new(py, all)
    };
    let vertices = source.vertices.map(vertices).transpose()?;
    let all = (
        array(py, source.triangles),
        several(source.triangle_inputs),
        vertices,
    );
    all.into_pyobject(py)
}

/// `rows` has the sizes after the first one.
fn told<'py>(
    class: &Bound<'py, PyAny>,
    value: Told,
    rows: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let py = class.py();
    fn shaped<'py, T: Element>(
        py: Python<'py>,
        values: Vec<T>,
        rows: &[usize],
    ) -> PyResult<Bound<'py, PyAny>> {
        let length = values.len();
        let list = values.into_pyarray(py);
        if rows.is_empty() {
            return Ok(list.into_any());
        }
        let each: usize = rows.iter().product();
        let shape = [&[length / each.max(1)], rows].concat();
        Ok(list.reshape(IxDyn(&shape))?.into_any())
    }
    Ok(match value {
        Told::Nothing => py.None().into_bound(py),
        Told::Flag(flag) => flag.into_pyobject(py)?.to_owned().into_any(),
        Told::Whole(number) => number.into_pyobject(py)?.into_any(),
        Told::Real(number) => number.into_pyobject(py)?.into_any(),
        Told::Text(text) => text.into_pyobject(py)?.into_any(),
        Told::Mesh(mesh) => {
            let mesh = Mesh::new(crater_bind::MeshHandle::from_mesh(mesh));
            Bound::new(py, mesh)?.into_any()
        }
        // With the movement in the last column.
        Told::Matrix(matrix) => shaped(py, matrix.transpose().to_cols_array().to_vec(), &[4])?,
        Told::Matrices(all) => {
            let all = all.iter().flat_map(|one| one.transpose().to_cols_array());
            shaped(py, all.collect(), &[rows, &[4, 4]].concat())?
        }
        Told::Flags(all) => shaped(py, all, rows)?,
        Told::Bytes(all) => shaped(py, all, rows)?,
        Told::Uints(all) => shaped(py, all, rows)?,
        Told::Wholes(all) => shaped(py, all, rows)?,
        Told::Floats(all) => shaped(py, all, rows)?,
        Told::Reals(all) => shaped(py, all, rows)?,
        Told::Names(all, names) => {
            let names = py
                .import("numpy")?
                .call_method1("array", (names.to_vec(),))?;
            names.call_method1("take", (shaped(py, all, rows)?,))?
        }
        Told::Texts(all) => PyList::new(py, all)?.into_any(),
        Told::Shaped(values, inner) => told(class, *values, &[rows, &inner[..]].concat())?,
        Told::List(all) => {
            let all = all.into_iter().map(|one| told(class, one, &[]));
            PyList::new(py, all.collect::<PyResult<Vec<_>>>()?)?.into_any()
        }
        Told::Report(name, fields) | Told::Reports(name, fields) => {
            let own = PyDict::new(py);
            for (name, value) in fields {
                own.set_item(name, told(class, value, rows)?)?;
            }
            class.call1((name, own))?
        }
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_listen, m)?)?;
    m.add_function(wrap_pyfunction!(_heard, m)?)
}

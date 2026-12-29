//! Results on their way to Python.
use crater_bind::host::Value;
use crater_bind::{Contours, MeshHandle};
use numpy::{Element, IntoPyArray, IxDyn, PyArray1, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::mesh::Mesh;

/// `rmsAToB` becomes `rms_a_to_b`.
pub fn python_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 8);
    for c in name.chars() {
        if c.is_ascii_uppercase() {
            out.push('_');
        }
        out.push(c.to_ascii_lowercase());
    }
    out
}

/// How an array looks in Python.
#[derive(Clone, Copy, PartialEq)]
pub enum Form {
    List,
    /// Rows of so many numbers.
    Rows(usize),
    /// Both ends of a line, or of an edge.
    Ends,
    /// Four rows of four. The engine has them column after column.
    Matrix,
    Flags,
}

impl Form {
    pub fn shape(self, length: usize) -> Vec<usize> {
        match self {
            Self::Rows(n) => vec![length / n, n],
            Self::Ends => vec![length / 6, 2, 3],
            Self::Matrix => vec![4, 4],
            _ => vec![length],
        }
    }
}

/// What the array with this name is. `kind` is that of `Value`. A single list
/// has the name `values`.
pub fn form(operation: &str, name: &str, kind: &str) -> Form {
    use Form::{Ends, Flags, List, Matrix, Rows};
    let real = kind.starts_with('f');
    match (operation, name) {
        ("contains", "values") => Flags,
        ("contacts", "flat") | ("compare_points", "used") => Flags,
        ("edges" | "sharp_edges" | "slice" | "open_edges", "values") => Ends,
        ("imprint" | "self_imprint", "edges") => Ends,
        ("collisions" | "self_collisions", "values") => Rows(2),
        ("triangle_neighbors" | "triangulate_points", "values") => Rows(3),
        ("vertex_normals" | "face_normals" | "estimate_normals", "values") => Rows(3),
        ("curvature_directions", "min" | "max") => Rows(3),
        ("triangulate", "points") | ("compare_points", "points") => Rows(2),
        ("triangulate", "indices" | "edges") => Rows(3),
        ("contacts", "triangles") => Rows(2),
        ("raycast", "hits") | (_, "places") if real => Rows(4),
        (_, "places" | "crossings" | "doubleTriangles") => Rows(2),
        (_, "covariance" | "vertexCovariance") => Rows(3),
        (_, "points" | "normals" | "corners" | "touches") if real => Rows(3),
        (_, "matrix") => Matrix,
        _ => List,
    }
}

/// An array in NumPy, without a copy.
pub fn shaped(py: Python<'_>, value: Value, form: Form) -> PyResult<Py<PyAny>> {
    fn own<T: Element + Copy>(py: Python<'_>, values: Vec<T>, form: Form) -> PyResult<Py<PyAny>> {
        let shape = form.shape(values.len());
        let list = values.into_pyarray(py);
        if form == Form::List {
            return Ok(list.into_any().unbind());
        }
        let array = list.reshape(IxDyn(&shape))?;
        if form == Form::Matrix {
            return Ok(array
                .call_method0("transpose")?
                .call_method0("copy")?
                .unbind());
        }
        Ok(array.into_any().unbind())
    }
    match value {
        Value::Float32(values) => own(py, values, form),
        Value::Float64(values) => own(py, values, form),
        Value::Int32(values) => own(py, values, form),
        Value::Uint32(values) => own(py, values, form),
        Value::Uint8(values) if form == Form::Flags => {
            let flags: Vec<bool> = values.into_iter().map(|flag| flag != 0).collect();
            own(py, flags, Form::List)
        }
        Value::Uint8(values) => own(py, values, form),
        _ => unreachable!("only arrays have a shape"),
    }
}

/// Arrays move into NumPy without a copy. A result that has only a mesh is
/// that mesh, and one with more names is a dictionary.
pub fn to_python(py: Python<'_>, operation: &str, value: Value) -> PyResult<Py<PyAny>> {
    named(py, operation, "values", value)
}

fn named(py: Python<'_>, operation: &str, name: &str, value: Value) -> PyResult<Py<PyAny>> {
    Ok(match value {
        Value::Null => py.None(),
        Value::Bool(flag) => flag.into_pyobject(py)?.to_owned().into_any().unbind(),
        // Counts are whole numbers.
        Value::Number(number) if number.fract() == 0.0 && is_count(name) => {
            (number as i64).into_pyobject(py)?.into_any().unbind()
        }
        Value::Number(number) => number.into_pyobject(py)?.into_any().unbind(),
        Value::Text(text) => text.into_pyobject(py)?.into_any().unbind(),
        Value::List(values) => {
            let own = |value| named(py, operation, name, value);
            let all: PyResult<Vec<_>> = values.into_iter().map(own).collect();
            PyList::new(py, all?)?.into_any().unbind()
        }
        Value::Mesh(mesh) => Py::new(py, Mesh::new(MeshHandle::from_mesh(mesh)))?.into_any(),
        Value::Object(mut fields) => {
            if let [(_, Value::Mesh(_))] = fields[..] {
                let (_, mesh) = fields.remove(0);
                return named(py, operation, "mesh", mesh);
            }
            let all = PyDict::new(py);
            for (name, value) in fields {
                let value = named(py, operation, &name, value)?;
                all.set_item(python_name(&name), value)?;
            }
            all.into_any().unbind()
        }
        Value::Buffer(_) => unreachable!("a buffer stays on the GPU"),
        Value::Float32(_) => shaped(py, value, form(operation, name, "f32"))?,
        Value::Float64(_) => shaped(py, value, form(operation, name, "f64"))?,
        Value::Int32(_) => shaped(py, value, form(operation, name, "i32"))?,
        Value::Uint32(_) => shaped(py, value, form(operation, name, "u32"))?,
        Value::Uint8(_) => shaped(py, value, form(operation, name, "u8"))?,
    })
}

fn is_count(name: &str) -> bool {
    [
        "count",
        "edges",
        "flipped",
        "iterations",
        "parts",
        "pinchedVertices",
        "places",
        "points",
        "rims",
        "triangleA",
        "triangleB",
        "tunnels",
        "usedA",
        "usedB",
        "vertices",
    ]
    .contains(&name)
}

/// A list for each layer, with the points, whether the line is closed, and
/// the kinds and triangles of its pieces.
pub fn wrap_lines(py: Python<'_>, lines: &Contours) -> PyResult<Py<PyAny>> {
    let (points, sizes) = (lines.points().0, lines.sizes().0);
    let (closed, layers) = (lines.closed().0, lines.layers().0);
    let (kinds, triangles) = (lines.kinds().0, lines.triangles().0);
    // Two triangles for each piece where two surfaces meet.
    let each = triangles.len().checked_div(kinds.len()).unwrap_or(1);
    let (mut line, mut at, mut piece) = (0, 0, 0);
    let all = PyList::empty(py);
    for count in layers {
        let layer = PyList::empty(py);
        for _ in 0..count {
            let size = sizes[line] as usize;
            let own = PyDict::new(py);
            let end = at + size * 3;
            let rows = PyArray1::from_slice(py, &points[at..end]).reshape([size, 3])?;
            own.set_item("points", rows)?;
            own.set_item("closed", closed[line] == 1)?;
            if !kinds.is_empty() {
                let last = piece + size - usize::from(closed[line] != 1);
                own.set_item("kinds", PyArray1::from_slice(py, &kinds[piece..last]))?;
                let ids = PyArray1::from_slice(py, &triangles[piece * each..last * each]);
                if each == 1 {
                    own.set_item("triangles", ids)?;
                } else {
                    own.set_item("triangles", ids.reshape([last - piece, each])?)?;
                }
                piece = last;
            }
            (at, line) = (end, line + 1);
            layer.append(own)?;
        }
        all.append(layer)?;
    }
    Ok(all.into_any().unbind())
}

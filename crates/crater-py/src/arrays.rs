//! NumPy in and out.
use crater::Mat4;
use crater_bind::host::Value;
use numpy::ndarray::{ArrayView1, ArrayView2};
use numpy::{
    Element, PyArray1, PyArray2, PyArrayDescrMethods, PyArrayDyn, PyArrayMethods,
    PyReadwriteArrayDyn, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};

fn shape_of(array: &Bound<'_, PyUntypedArray>) -> String {
    match array.shape() {
        [n] => format!("({n},)"),
        shape => {
            let sides: Vec<_> = shape.iter().map(usize::to_string).collect();
            format!("({})", sides.join(", "))
        }
    }
}

/// Anything that NumPy understands as numbers, packed and of type `T`.
fn numbers<'py, T: Element>(
    from: &Bound<'py, PyAny>,
    name: &str,
    dtype: &str,
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    let numpy = from.py().import("numpy")?;
    let whole = dtype == "uint32";
    let wanted = if whole { "whole numbers" } else { "numbers" };
    let wrong = |what: &str| {
        PyTypeError::new_err(format!("{name} must be an array of {wanted}, not {what}"))
    };
    if from.is_none() || from.cast::<PyDict>().is_ok() {
        return Err(wrong(&from.get_type().name()?.to_string()));
    }
    let array = numpy
        .call_method1("asarray", (from,))
        .map_err(|_| wrong("a list of lists with different lengths"))?;
    let array = array.cast_into::<PyUntypedArray>()?;
    let kind = array.dtype().kind();
    let fits = match kind {
        b'i' | b'u' => true,
        // An empty list has the type float64.
        b'f' => !whole || array.is_empty(),
        _ => false,
    };
    if !fits {
        return Err(wrong(&array.dtype().str()?.to_string()));
    }
    if whole && !array.is_empty() && !array.dtype().is_equiv_to(&numpy::dtype::<u32>(from.py())) {
        let low: i128 = array.call_method0("min")?.call_method0("item")?.extract()?;
        let high: i128 = array.call_method0("max")?.call_method0("item")?.extract()?;
        for number in [low, high] {
            if u32::try_from(number).is_err() {
                return Err(PyValueError::new_err(format!(
                    "{name} has the number {number}, which is outside of 0 to 4294967295"
                )));
            }
        }
    }
    // Copies only when the type or the order in memory is another one.
    let packed = numpy.call_method1("require", (array, dtype, ("C", "A")))?;
    Ok(packed.cast_into::<PyArrayDyn<T>>()?)
}

pub fn rows_of<T: Element + Copy, const N: usize>(
    from: &Bound<'_, PyAny>,
    name: &str,
    dtype: &str,
) -> PyResult<Vec<[T; N]>> {
    let array = numbers::<T>(from, name, dtype)?;
    let fits = match array.shape() {
        [_, columns] => *columns == N,
        [length] => length % N == 0,
        _ => false,
    };
    if !fits {
        return Err(PyValueError::new_err(format!(
            "{name} must have the shape (n, {N}), not {}",
            shape_of(array.as_untyped())
        )));
    }
    let values = array.try_readonly()?;
    Ok(values.as_slice()?.as_chunks::<N>().0.to_vec())
}

pub fn float_rows<const N: usize>(from: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<[f32; N]>> {
    rows_of(from, name, "float32")
}

pub fn index_rows<const N: usize>(from: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<[u32; N]>> {
    rows_of(from, name, "uint32")
}

pub fn list<T: Element + Copy>(
    from: &Bound<'_, PyAny>,
    name: &str,
    dtype: &str,
) -> PyResult<Vec<T>> {
    let array = numbers::<T>(from, name, dtype)?;
    if array.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "{name} must have the shape (n,), not {}",
            shape_of(array.as_untyped())
        )));
    }
    let values = array.try_readonly()?;
    Ok(values.as_slice()?.to_vec())
}

/// Four rows of four, with the movement in the last column, as in NumPy and
/// Blender.
pub fn matrix(from: &Bound<'_, PyAny>) -> PyResult<Mat4> {
    let array = numbers::<f32>(from, "matrix", "float32")?;
    if array.shape() != [4, 4] {
        return Err(PyValueError::new_err(format!(
            "matrix must have the shape (4, 4), not {}",
            shape_of(array.as_untyped())
        )));
    }
    let values = array.try_readonly()?;
    let rows: &[f32; 16] = values.as_slice()?.try_into().expect("4 by 4");
    let matrix = Mat4::from_cols_array(rows).transpose();
    crater_bind::placing::check(&matrix).map_err(|error| crate::raise(&error))?;
    Ok(matrix)
}

/// An array that shows memory of `owner`, which stays alive as long as the
/// array. Nobody can write into it, because meshes never change.
pub fn view<'py, T: Element, const N: usize>(
    rows: &[[T; N]],
    owner: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    let shape = (rows.len(), N);
    let values = ArrayView2::from_shape(shape, rows.as_flattened()).expect("whole rows");
    // SAFETY: `owner` holds the memory and never moves or changes it.
    let array = unsafe { PyArray2::borrow_from_array(&values, owner.clone()) };
    still(array.as_any())?;
    Ok(array)
}

pub fn view_list<'py, T: Element>(
    values: &[T],
    owner: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<T>>> {
    // SAFETY: as in `view`.
    let array = unsafe { PyArray1::borrow_from_array(&ArrayView1::from(values), owner.clone()) };
    still(array.as_any())?;
    Ok(array)
}

fn still(array: &Bound<'_, PyAny>) -> PyResult<()> {
    let write = PyDict::new(array.py());
    write.set_item("write", false)?;
    array.call_method("setflags", (), Some(&write))?;
    Ok(())
}

/// An array of the caller that gets a result.
pub enum Target<'py> {
    Float(PyReadwriteArrayDyn<'py, f32>),
    Whole(PyReadwriteArrayDyn<'py, u32>),
    /// Blender's and VTK's indices. All indices are below 2³¹.
    Signed(PyReadwriteArrayDyn<'py, i32>),
}

impl<'py> Target<'py> {
    /// `columns` numbers for each of `count` rows have to fit.
    pub fn new(
        into: &Bound<'py, PyAny>,
        name: &str,
        whole: bool,
        columns: usize,
        count: usize,
    ) -> PyResult<Self> {
        let wanted = if whole { "uint32 or int32" } else { "float32" };
        let wrong =
            || PyTypeError::new_err(format!("{name} must be a NumPy array of type {wanted}"));
        let array = into.cast::<PyUntypedArray>().map_err(|_| wrong())?;
        let fits = match array.shape() {
            [_, own] => *own == columns,
            [_] => true,
            _ => false,
        };
        if !fits {
            return Err(PyValueError::new_err(format!(
                "{name} must have the shape (n, {columns}), not {}",
                shape_of(array)
            )));
        }
        if array.len() < count * columns {
            return Err(PyValueError::new_err(format!(
                "{name} has room for {} rows, but the result needs {count}",
                array.len() / columns
            )));
        }
        if !array.is_c_contiguous() {
            return Err(PyValueError::new_err(format!(
                "{name} must be packed: one row directly after the other"
            )));
        }
        let busy = |_| {
            PyValueError::new_err(format!(
                "{name} cannot be written: it is read-only or in use"
            ))
        };
        if whole {
            if let Ok(array) = into.cast::<PyArrayDyn<u32>>() {
                return Ok(Self::Whole(array.try_readwrite().map_err(busy)?));
            }
            let array = into.cast::<PyArrayDyn<i32>>().map_err(|_| wrong())?;
            return Ok(Self::Signed(array.try_readwrite().map_err(busy)?));
        }
        let array = into.cast::<PyArrayDyn<f32>>().map_err(|_| wrong())?;
        Ok(Self::Float(array.try_readwrite().map_err(busy)?))
    }

    pub fn floats(&mut self) -> PyResult<&mut [f32]> {
        match self {
            Self::Float(array) => Ok(array.as_slice_mut()?),
            _ => unreachable!("made for floats"),
        }
    }

    pub fn words(&mut self) -> PyResult<&mut [u32]> {
        match self {
            Self::Whole(array) => Ok(array.as_slice_mut()?),
            Self::Signed(array) => {
                let own = array.as_slice_mut()?;
                // SAFETY: both types have the same size and take any bits.
                Ok(unsafe { std::slice::from_raw_parts_mut(own.as_mut_ptr().cast(), own.len()) })
            }
            Self::Float(_) => unreachable!("made for whole numbers"),
        }
    }
}

/// Settings by name. `None` counts as not set.
pub fn settings(from: &Bound<'_, PyDict>) -> PyResult<Value> {
    let mut fields = Vec::with_capacity(from.len());
    for (name, value) in from {
        let name: String = name.extract()?;
        if value.is_none() {
            continue;
        }
        // NumPy has its own type for true and false.
        let is_flag = value.is_instance_of::<PyBool>()
            || value.get_type().name()?.to_cow()?.starts_with("bool");
        let value = if is_flag {
            Value::Bool(value.is_truthy()?)
        } else if let Ok(text) = value.extract::<String>() {
            Value::Text(text)
        } else if let Ok(number) = value.extract::<f64>() {
            Value::Number(number)
        } else if ["protect", "regions", "free", "groups"].contains(&name.as_str()) {
            Value::Uint32(list(&value, &name, "uint32")?)
        } else if ["curvature", "origin"].contains(&name.as_str()) {
            Value::Float64(list(&value, &name, "float64")?)
        } else if name == "normals" {
            Value::Float64(rows_of::<f64, 3>(&value, &name, "float64")?.into_flattened())
        } else {
            return Err(PyTypeError::new_err(format!(
                "{name} cannot be a {}",
                value.get_type().name()?
            )));
        };
        fields.push((camel(&name), value));
    }
    Ok(Value::Object(fields))
}

fn camel(name: &str) -> String {
    let mut parts = name.split('_');
    let mut out = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        let mut letters = part.chars();
        out.extend(letters.next().map(|c| c.to_ascii_uppercase()));
        out.extend(letters);
    }
    out
}

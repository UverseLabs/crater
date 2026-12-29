//! Results other than meshes in the memory of the GPU.
use std::sync::Arc;

use crater::wgpu;
use crater_bind::gpu_mesh::{Hits, Nearest};
use crater_bind::gpu_ops::GpuArrays;
use crater_bind::host::{Error, Value};
use crater_bind::{Contours, Result};
use parking_lot::Mutex;
use pollster::block_on;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::CraterError;
use crate::gpu::{Engines, Inner};
use crate::gpu_ops::hops;
use crate::ops::{nearest_points, ray_hits};
use crate::values::{Form, form, shaped, to_python, wrap_lines};

/// What holds the buffers of a result.
pub enum Held {
    /// And everything that is not an array.
    Arrays(GpuArrays, Value),
    Hits(Hits),
    Nearest(Nearest),
    Inside(Nearest),
    /// The CPU finished the result, and a copy went to the GPU.
    Value(Value),
    Lines(Arc<Contours>),
}

/// One list of numbers. `kind` is `f32`, `u32`, `i32` or `u8`.
pub struct Part {
    pub name: String,
    pub kind: &'static str,
    pub buffer: wgpu::Buffer,
    pub length: usize,
}

pub struct Contents {
    pub held: Held,
    pub parts: Vec<Part>,
}

pub struct Stored {
    pub gpu: Arc<Inner>,
    pub operation: String,
    pub contents: Mutex<Option<Arc<Contents>>>,
    pub uploaded: bool,
}

impl Stored {
    fn open(&self) -> PyResult<Arc<Contents>> {
        let contents = self.contents.lock().clone();
        contents.ok_or_else(|| CraterError::new_err("this result was closed"))
    }

    fn close(&self) {
        let gone = self.contents.lock().take();
        drop(gone);
    }
}

/// Buffers of this kind need whole numbers of four bytes.
fn bytes_of(kind: &str, length: usize) -> usize {
    if kind == "u8" { length } else { length * 4 }
}

fn value_of(kind: &str, bytes: &[u8]) -> Value {
    match kind {
        "f32" => Value::Float32(bytemuck::pod_collect_to_vec(bytes)),
        "u32" => Value::Uint32(bytemuck::pod_collect_to_vec(bytes)),
        "i32" => Value::Int32(bytemuck::pod_collect_to_vec(bytes)),
        _ => Value::Uint8(bytes.to_vec()),
    }
}

fn buffer_of(value: Value) -> Result<wgpu::Buffer> {
    match value {
        Value::Buffer(buffer) => Ok(buffer),
        _ => Err(Error::new("the engine gave no buffer")),
    }
}

impl Contents {
    /// The engine gives the fields only once.
    pub fn of_arrays(arrays: GpuArrays) -> Result<Self> {
        let fields = arrays.fields();
        Self::of(Held::Arrays(arrays, fields))
    }

    /// The buffers of a result as the engine leaves them.
    pub fn of(held: Held) -> Result<Self> {
        let part = |name: &str, kind, buffer: wgpu::Buffer| {
            let length = buffer.size() as usize / 4;
            Part {
                name: name.into(),
                kind,
                buffer,
                length,
            }
        };
        let parts = match &held {
            Held::Arrays(arrays, _) => {
                let own = arrays.parts().iter();
                own.map(|(name, kind, buffer, length)| Part {
                    name: (*name).into(),
                    kind,
                    buffer: buffer.clone(),
                    length: *length,
                })
                .collect()
            }
            Held::Hits(hits) => vec![
                part("hits", "f32", buffer_of(hits.rows()?)?),
                part("triangles", "u32", buffer_of(hits.triangles()?)?),
            ],
            Held::Nearest(near) | Held::Inside(near) => {
                vec![part("places", "f32", buffer_of(near.buffer()?)?)]
            }
            Held::Value(_) | Held::Lines(_) => Vec::new(),
        };
        Ok(Self { held, parts })
    }

    /// Copies what the CPU finished to the GPU.
    pub fn upload(engines: &Engines, held: Held) -> Self {
        let mut lists = Vec::new();
        match &held {
            Held::Value(Value::Object(fields)) => {
                for (name, value) in fields {
                    lists.push((name.clone(), value.clone()));
                }
            }
            Held::Value(value) => lists.push(("values".into(), value.clone())),
            Held::Lines(lines) => {
                lists.push(("values".into(), Value::Float32(pieces(lines))));
            }
            _ => {}
        }
        let send = |(name, value): (String, Value)| {
            let single;
            let (kind, length, bytes): (_, _, &[u8]) = match &value {
                Value::Float32(v) => ("f32", v.len(), bytemuck::cast_slice(v)),
                Value::Uint32(v) => ("u32", v.len(), bytemuck::cast_slice(v)),
                Value::Int32(v) => ("i32", v.len(), bytemuck::cast_slice(v)),
                Value::Uint8(v) => ("u8", v.len(), v),
                // The GPU has no numbers of 64 bits.
                Value::Float64(v) => {
                    single = v.iter().map(|&v| v as f32).collect::<Vec<_>>();
                    ("f32", v.len(), bytemuck::cast_slice(&single))
                }
                _ => return None,
            };
            Some(Part {
                name,
                kind,
                buffer: engines.send(bytes),
                length,
            })
        };
        Self {
            parts: lists.into_iter().filter_map(send).collect(),
            held,
        }
    }
}

/// Every piece of the lines with both of its ends.
fn pieces(lines: &Contours) -> Vec<f32> {
    let (points, sizes, closed) = (lines.points().0, lines.sizes().0, lines.closed().0);
    let mut out = Vec::new();
    let mut at = 0;
    for (&size, closed) in sizes.iter().zip(closed) {
        let size = size as usize;
        for i in 0..size.saturating_sub(usize::from(closed != 1)) {
            for v in [i, (i + 1) % size] {
                let place = (at + v) * 3;
                out.extend(points[place..place + 3].iter().map(|&v| v as f32));
            }
        }
        at += size;
    }
    out
}

/// The fields and the copied arrays of a result as the CPU returns them.
pub fn joined(fields: Value, arrays: Vec<(String, Value)>) -> Value {
    let Value::Object(mut fields) = fields else {
        unreachable!("results have named fields");
    };
    // Numbers that the CPU has to add up are already there.
    let whole = ["result", "box", "numbers"];
    if let Some(at) = fields.iter().position(|(name, _)| whole.contains(&&**name)) {
        return fields.swap_remove(at).1;
    }
    fields.extend(arrays);
    let mut take = |name: &str| {
        let at = fields.iter().position(|(own, _)| own == name)?;
        Some(fields.remove(at).1)
    };
    if let (Some(Value::Uint32(ring)), Some(Value::Uint32(sizes))) =
        (take("ring"), take("ringSizes"))
    {
        let list = |name: &str| match fields.iter().find(|(own, _)| own == name) {
            Some((_, Value::Uint32(list))) => &list[..],
            _ => &[],
        };
        let hops = hops(list("offsets"), list("vertices"), &ring, &sizes);
        fields.push(("hops".into(), Value::Uint32(hops)));
    }
    match fields.len() {
        1 if ["values", "bytes"].contains(&&*fields[0].0) => fields.remove(0).1,
        _ => Value::Object(fields),
    }
}

/// Results that are only arrays, read with one copy.
pub fn finished_all(engines: &Engines, all: &[Contents]) -> Result<Vec<Value>> {
    let parts = || all.iter().flat_map(|contents| &contents.parts);
    let sizes: Vec<_> = parts()
        .map(|part| (&part.buffer, bytes_of(part.kind, part.length)))
        .collect();
    let mut found = Vec::with_capacity(sizes.len());
    let names: Vec<_> = parts().map(|part| (part.name.clone(), part.kind)).collect();
    engines.download(&sizes, |i, bytes| {
        found.push((names[i].0.clone(), value_of(names[i].1, bytes)));
    })?;
    let mut found = found.into_iter();
    Ok(all
        .iter()
        .map(|contents| {
            let arrays = found.by_ref().take(contents.parts.len()).collect();
            let fields = match &contents.held {
                Held::Arrays(_, fields) => fields.clone(),
                _ => Value::Object(Vec::new()),
            };
            joined(fields, arrays)
        })
        .collect())
}

/// The result in ordinary memory.
pub fn finished(engines: &Engines, contents: &Contents) -> Result<Value> {
    Ok(match &contents.held {
        Held::Arrays(_, fields) => {
            let sizes = contents.parts.iter();
            let sizes: Vec<_> = sizes
                .map(|part| (&part.buffer, bytes_of(part.kind, part.length)))
                .collect();
            let mut found = Vec::new();
            engines.download(&sizes, |i, bytes| {
                let part = &contents.parts[i];
                found.push((part.name.clone(), value_of(part.kind, bytes)));
            })?;
            joined(fields.clone(), found)
        }
        Held::Hits(hits) => ray_hits(&block_on(hits.read())?.0),
        Held::Nearest(near) => nearest_points(&block_on(near.read())?.0),
        Held::Inside(near) => block_on(near.inside())?.into(),
        Held::Value(value) => value.clone(),
        Held::Lines(_) => unreachable!("lines never left the CPU"),
    })
}

/// A result with one or more lists.
#[pyclass(frozen, module = "crater._crater")]
pub struct Kept(pub Arc<Stored>);

#[pymethods]
impl Kept {
    /// The result as the CPU's operation returns it.
    fn numpy(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let contents = self.0.open()?;
        if let Held::Lines(lines) = &contents.held {
            return wrap_lines(py, lines);
        }
        let value = self.0.gpu.run(py, |engines| finished(engines, &contents))?;
        to_python(py, &self.0.operation, value)
    }

    /// The arrays on the GPU by name.
    fn arrays(&self) -> PyResult<Vec<(String, GpuArray)>> {
        let contents = self.0.open()?;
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
        Ok(match &self.0.open()?.held {
            Held::Arrays(arrays, fields) => {
                let none = matches!(fields, Value::Object(fields) if fields.is_empty());
                let own = arrays.parts();
                none && own.len() == 1 && ["values", "bytes"].contains(&own[0].0)
            }
            Held::Value(value) => !matches!(value, Value::Object(_)),
            _ => false,
        })
    }

    #[getter]
    fn uploaded(&self) -> bool {
        self.0.uploaded
    }

    #[getter]
    fn closed(&self) -> bool {
        self.0.contents.lock().is_none()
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
    /// Its buffer as one place for each vertex.
    pub fn places(&self, gpu: &Arc<Inner>) -> PyResult<(Arc<Contents>, usize)> {
        if !Arc::ptr_eq(&self.stored.gpu, gpu) {
            return Err(PyValueError::new_err(
                "this GpuArray belongs to another Gpu. Copy it first with .numpy()",
            ));
        }
        let contents = self.stored.open()?;
        let part = &contents.parts[self.index];
        let shape = self.form(part).1;
        if part.kind != "f32" || shape.get(1) != Some(&3) || shape.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "positions must have the shape (n, 3), not {shape:?}"
            )));
        }
        Ok((contents, self.index))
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
        let contents = self.stored.open()?;
        let part = &contents.parts[self.index];
        let mut found = Value::Null;
        self.stored.gpu.run(py, |engines| {
            let size = bytes_of(part.kind, part.length);
            engines.download(&[(&part.buffer, size)], |_, bytes| {
                found = value_of(part.kind, bytes);
            })
        })?;
        shaped(py, found, self.form(part).0)
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        let contents = self.stored.open()?;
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
        self.stored.contents.lock().is_none()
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

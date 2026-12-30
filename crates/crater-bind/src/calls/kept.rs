//! Results other than meshes in the memory of the GPU.
use std::sync::Arc;

use crater::gpu_share::{SharedBuffer, SharedEvent};
use parking_lot::Mutex;
use pollster::block_on;

use super::gpu::{Engines, Gpu, closed};
use super::gpu_ops::hops;
use super::ops::{nearest_points, ray_hits};
use crate::gpu_mesh::{Hits, Nearest};
use crate::gpu_ops::GpuArrays;
use crate::gpu_ops::share::{Format, Rows};
use crate::host::{Error, Value};
use crate::{Contours, Result};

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

/// A result that stays on the GPU.
pub struct Kept {
    pub gpu: Arc<Gpu>,
    pub operation: String,
    pub(super) contents: Mutex<Option<Arc<Contents>>>,
    /// The CPU finished it, and it was copied to the GPU.
    pub uploaded: bool,
}

/// A result in ordinary memory.
pub enum Read {
    Value(Value),
    Lines(Arc<Contours>),
}

impl Kept {
    pub fn open(&self) -> Result<Arc<Contents>> {
        let contents = self.contents.lock().clone();
        contents.ok_or_else(|| closed("result"))
    }

    pub fn is_closed(&self) -> bool {
        self.contents.lock().is_none()
    }

    /// Frees the memory. Dropping it does the same.
    pub fn close(&self) {
        let gone = self.contents.lock().take();
        drop(gone);
    }

    /// The whole result, as the operation on the CPU returns it.
    pub fn read(&self) -> Result<Read> {
        let contents = self.open()?;
        if let Held::Lines(lines) = &contents.held {
            return Ok(Read::Lines(lines.clone()));
        }
        let value = self.gpu.run(|engines| finished(engines, &contents))?;
        Ok(Read::Value(value))
    }

    /// Only one of its lists.
    pub fn read_part(&self, index: usize) -> Result<Value> {
        let contents = self.open()?;
        let part = &contents.parts[index];
        let mut found = Value::Null;
        self.gpu.run(|engines| {
            engines.download(&[(&part.buffer, part.bytes())], |_, bytes| {
                found = value_of(part.kind, bytes);
            })
        })?;
        Ok(found)
    }

    /// The same into the caller's memory, which has exactly its size.
    pub fn read_part_into(&self, index: usize, out: &mut [u8]) -> Result<()> {
        let contents = self.open()?;
        let part = &contents.parts[index];
        if out.len() != part.bytes() {
            return Err(crate::bad("the memory has the wrong size"));
        }
        self.gpu.run(|engines| {
            engines.download(&[(&part.buffer, part.bytes())], |_, bytes| {
                out.copy_from_slice(bytes);
            })
        })
    }

    /// Copies one of its lists into a buffer of another program.
    ///
    /// # Safety
    ///
    /// As for [`super::gpu::GpuMesh::share`].
    pub unsafe fn share_part(
        &self,
        index: usize,
        to: SharedBuffer,
        wait: Option<SharedEvent>,
        signal: Option<SharedEvent>,
    ) -> Result<()> {
        let contents = self.open()?;
        let part = &contents.parts[index];
        if part.bytes() == 0 {
            return Err(crate::bad("the array is empty"));
        }
        let rows = Rows {
            buffer: to,
            stride: 0,
            format: Format::Words,
        };
        let find = |_: &str| Some((part.buffer.clone(), part.bytes().div_ceil(4)));
        // SAFETY: The caller promises the same.
        self.gpu.run(|engines| unsafe {
            let engine = &engines.mesh;
            engine.share_out(find, &[(&part.name, 1, rows)], wait, signal)
        })
    }

    /// Whether the result is only a list of numbers.
    pub fn is_single(&self) -> Result<bool> {
        Ok(match &self.open()?.held {
            Held::Arrays(arrays, fields) => {
                let none = matches!(fields, Value::Object(fields) if fields.is_empty());
                let own = arrays.parts();
                none && own.len() == 1 && ["values", "bytes"].contains(&own[0].0)
            }
            Held::Value(value) => !matches!(value, Value::Object(_)),
            _ => false,
        })
    }
}

impl Part {
    /// Buffers need whole numbers of four bytes, and this can be less.
    pub fn bytes(&self) -> usize {
        match self.kind {
            "u8" => self.length,
            _ => self.length * 4,
        }
    }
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
    let sizes: Vec<_> = parts().map(|part| (&part.buffer, part.bytes())).collect();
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
            let sizes: Vec<_> = sizes.map(|part| (&part.buffer, part.bytes())).collect();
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

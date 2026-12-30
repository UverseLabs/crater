//! Results that are more than a mesh: numbers, arrays, lists and objects with
//! named fields.
use std::ffi::{CStr, CString, c_char};
use std::ptr::null;

use crater_bind::calls::forms::{Form, form, snake};
use crater_bind::calls::ops::Out;
use crater_bind::host::Value;
use crater_bind::reports::Told;
use crater_bind::{Contours, MeshHandle};

use crate::gpu::CraterGpuMesh;
use crate::mesh::CraterMesh;
use crate::status::{c_text, free};

/// What a value is.
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CraterKind {
    /// There is nothing.
    CRATER_KIND_NOTHING = 0,
    /// Read it with `crater_value_number`: 0 or 1.
    CRATER_KIND_FLAG = 1,
    /// Read it with `crater_value_number`.
    CRATER_KIND_NUMBER = 2,
    /// Read it with `crater_value_text`.
    CRATER_KIND_TEXT = 3,
    /// Arrays: read them with `crater_value_array`.
    CRATER_KIND_FLOATS = 4,
    CRATER_KIND_DOUBLES = 5,
    /// `int32_t`
    CRATER_KIND_INTS = 6,
    /// `uint32_t`
    CRATER_KIND_UINTS = 7,
    /// `int64_t`
    CRATER_KIND_LONGS = 8,
    /// `uint8_t`
    CRATER_KIND_BYTES = 9,
    /// Get it with `crater_value_mesh`.
    CRATER_KIND_MESH = 10,
    /// Get it with `crater_value_gpu_mesh`.
    CRATER_KIND_GPU_MESH = 11,
    /// Go through it with `crater_value_item`.
    CRATER_KIND_LIST = 12,
    /// It has named fields: `crater_value_field`.
    CRATER_KIND_OBJECT = 13,
}
use CraterKind::*;

pub(crate) enum Numbers {
    Floats(Vec<f32>),
    Doubles(Vec<f64>),
    Ints(Vec<i32>),
    Uints(Vec<u32>),
    Longs(Vec<i64>),
    Bytes(Vec<u8>),
}

/// A value inside a result. It belongs to the result.
pub struct CraterValue(pub(crate) Node);

pub(crate) enum Node {
    Nothing,
    Flag(bool),
    Number(f64),
    Text(CString),
    /// So many numbers belong together.
    Array(Numbers, usize),
    Mesh(CraterMesh),
    GpuMesh(CraterGpuMesh),
    List(Vec<CraterValue>),
    /// The second one is the type of a report.
    Object(Vec<(CString, CraterValue)>, CString),
}

/// What an operation returned. Free it with `crater_result_free`.
pub struct CraterResult(CraterValue);

impl CraterResult {
    pub(crate) fn new(node: Node) -> Self {
        Self(CraterValue(node))
    }
}

impl Node {
    pub(crate) fn object<N: AsRef<str>>(fields: impl IntoIterator<Item = (N, Node)>) -> Self {
        let own = |(name, value): (N, Node)| (c_text(name.as_ref()), CraterValue(value));
        Self::Object(fields.into_iter().map(own).collect(), CString::default())
    }
    pub(crate) fn list(all: impl IntoIterator<Item = Node>) -> Self {
        Self::List(all.into_iter().map(CraterValue).collect())
    }
    pub(crate) fn mesh(handle: MeshHandle) -> Self {
        Self::Mesh(CraterMesh::new(handle))
    }
    pub(crate) fn maybe_uints(all: Option<Vec<u32>>) -> Self {
        all.map_or(Self::Nothing, |all| Self::Array(Numbers::Uints(all), 1))
    }

    /// The result of the operation with this name.
    pub(crate) fn of(operation: &str, out: Out) -> Self {
        match out {
            Out::Mesh(mesh) => Self::mesh(mesh),
            Out::Lines(lines) => Self::lines(operation, &lines),
            Out::Value(Value::Float64(numbers)) if operation == "inspect" => report(&numbers),
            // It can also have sources and distances.
            Out::Value(value) if operation == "reconstruct" => {
                match Self::named(operation, "values", value) {
                    mesh @ Self::Mesh(_) => Self::object([("mesh", mesh)]),
                    more => more,
                }
            }
            Out::Value(value) => Self::named(operation, "values", value),
        }
    }

    pub(crate) fn named(operation: &str, name: &str, value: Value) -> Self {
        let columns = |kind| match form(operation, name, kind) {
            Form::Rows(columns) => columns,
            Form::Ends => 3,
            Form::Matrix => 4,
            Form::List | Form::Flags => 1,
        };
        match value {
            Value::Null => Self::Nothing,
            Value::Bool(flag) => Self::Flag(flag),
            Value::Number(number) => Self::Number(number),
            Value::Text(text) => Self::Text(c_text(&text)),
            Value::Float32(all) => Self::Array(Numbers::Floats(all), columns("f32")),
            Value::Float64(all) => Self::Array(Numbers::Doubles(all), columns("f64")),
            Value::Int32(all) => Self::Array(Numbers::Ints(all), columns("i32")),
            Value::Uint32(all) => Self::Array(Numbers::Uints(all), columns("u32")),
            Value::Uint8(all) => Self::Array(Numbers::Bytes(all), columns("u8")),
            // The axes of a box are three rows of one array.
            Value::List(rows) if (operation, name) == ("oriented_box", "axes") => {
                let mut all = Vec::with_capacity(9);
                for row in rows {
                    if let Value::Float64(row) = row {
                        all.extend(row);
                    }
                }
                Self::Array(Numbers::Doubles(all), 3)
            }
            Value::List(all) => {
                Self::list(all.into_iter().map(|one| Self::named(operation, name, one)))
            }
            Value::Mesh(mesh) => Self::mesh(MeshHandle::from_mesh(mesh)),
            Value::Object(mut fields) => {
                if let [(_, Value::Mesh(_))] = fields[..] {
                    return Self::named(operation, "mesh", fields.remove(0).1);
                }
                let own = |(name, value): (String, Value)| {
                    let value = Self::named(operation, &name, value);
                    (snake(&name), value)
                };
                Self::object(fields.into_iter().map(own))
            }
            Value::Buffer(_) => unreachable!("a buffer stays on the GPU"),
        }
    }

    /// A list of lines, or one for each layer.
    pub(crate) fn lines(operation: &str, lines: &Contours) -> Self {
        let (points, sizes) = (lines.points().0, lines.sizes().0);
        let (closed, layers) = (lines.closed().0, lines.layers().0);
        let (kinds, triangles) = (lines.kinds().0, lines.triangles().0);
        // Two triangles for each piece where two surfaces meet.
        let each = triangles.len().checked_div(kinds.len()).unwrap_or(1);
        let (mut line, mut at, mut piece) = (0, 0, 0);
        let mut all = Vec::with_capacity(layers.len());
        for count in layers {
            let mut layer = Vec::with_capacity(count as usize);
            for _ in 0..count {
                let size = sizes[line] as usize;
                let end = at + size * 3;
                let own = points[at..end].to_vec();
                let mut fields = vec![
                    ("points", Self::Array(Numbers::Doubles(own), 3)),
                    ("closed", Self::Flag(closed[line] == 1)),
                ];
                if !kinds.is_empty() {
                    let last = piece + size - usize::from(closed[line] != 1);
                    let own = kinds[piece..last].to_vec();
                    fields.push(("kinds", Self::Array(Numbers::Bytes(own), 1)));
                    let own = triangles[piece * each..last * each].to_vec();
                    fields.push(("triangles", Self::Array(Numbers::Uints(own), each)));
                    piece = last;
                }
                (at, line) = (end, line + 1);
                layer.push(Self::object(fields));
            }
            all.push(Self::list(layer));
        }
        match operation {
            "isolines" | "slice_layers" => Self::list(all),
            _ if all.is_empty() => Self::list(all),
            _ => all.swap_remove(0),
        }
    }

    fn report(fields: Vec<(&'static str, Told)>, name: &str) -> Self {
        let fields = fields
            .into_iter()
            .map(|(name, value)| (name, Self::told(value)));
        let Self::Object(fields, _) = Self::object(fields) else {
            unreachable!("just made")
        };
        Self::Object(fields, c_text(name))
    }

    /// A report of the engine.
    pub(crate) fn told(told: Told) -> Self {
        let list = |numbers| Self::Array(numbers, 1);
        match told {
            Told::Nothing => Self::Nothing,
            Told::Flag(flag) => Self::Flag(flag),
            Told::Whole(number) => Self::Number(number as f64),
            Told::Real(number) => Self::Number(number),
            Told::Text(text) => Self::Text(c_text(&text)),
            Told::Mesh(mesh) => Self::mesh(MeshHandle::from_mesh(mesh)),
            Told::Matrix(matrix) => {
                Self::Array(Numbers::Floats(matrix.to_cols_array().to_vec()), 4)
            }
            Told::Flags(all) => list(Numbers::Bytes(all.into_iter().map(u8::from).collect())),
            Told::Bytes(all) => list(Numbers::Bytes(all)),
            Told::Uints(all) => list(Numbers::Uints(all)),
            Told::Wholes(all) => list(Numbers::Longs(all)),
            Told::Floats(all) => list(Numbers::Floats(all)),
            Told::Reals(all) => list(Numbers::Doubles(all)),
            Told::Names(numbers, names) => {
                let names = names.iter().map(|name| Self::Text(c_text(name)));
                let fields = [
                    ("values", list(Numbers::Bytes(numbers))),
                    ("names", Self::list(names)),
                ];
                let Self::Object(fields, _) = Self::object(fields) else {
                    unreachable!("just made")
                };
                Self::Object(fields, c_text("Names"))
            }
            Told::Texts(all) => Self::list(all.iter().map(|text| Self::Text(c_text(text)))),
            Told::Shaped(inside, sizes) => match Self::told(*inside) {
                Self::Array(numbers, _) => Self::Array(numbers, sizes.iter().product()),
                other => other,
            },
            Told::Matrices(all) => {
                Self::list(all.into_iter().map(|one| Self::told(Told::Matrix(one))))
            }
            Told::List(all) => Self::list(all.into_iter().map(Self::told)),
            Told::Report(name, fields) => Self::report(fields, name),
            Told::Reports(name, fields) => Self::report(fields, &format!("{name}Rows")),
        }
    }
}

/// What `inspect` finds, by name.
fn report(numbers: &[f64]) -> Node {
    let number = |i: usize| Node::Number(numbers[i]);
    let place = |from: usize| Node::Array(Numbers::Doubles(numbers[from..from + 3].to_vec()), 3);
    Node::object([
        ("triangles", number(0)),
        (
            "closed",
            Node::Flag(numbers[1..4].iter().all(|&count| count == 0.0)),
        ),
        ("open_edges", number(1)),
        ("non_manifold_edges", number(2)),
        ("flipped_edges", number(3)),
        ("area", number(4)),
        ("volume", number(5)),
        ("min", place(6)),
        ("max", place(9)),
    ])
}

/// The value of a result. It belongs to the result, and so does everything
/// inside.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_result_value(result: *const CraterResult) -> *const CraterValue {
    unsafe { result.as_ref() }.map_or(null(), |result| &result.0)
}

/// Frees a result. Meshes that you got with `crater_mesh_share` stay. NULL is
/// fine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_result_free(result: *mut CraterResult) {
    unsafe { free(result) }
}

unsafe fn node<'a>(value: *const CraterValue) -> &'a Node {
    unsafe { value.as_ref() }.map_or(&Node::Nothing, |value| &value.0)
}

/// What the value is. NULL is nothing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_value_kind(value: *const CraterValue) -> CraterKind {
    match unsafe { node(value) } {
        Node::Nothing => CRATER_KIND_NOTHING,
        Node::Flag(_) => CRATER_KIND_FLAG,
        Node::Number(_) => CRATER_KIND_NUMBER,
        Node::Text(_) => CRATER_KIND_TEXT,
        Node::Array(numbers, _) => match numbers {
            Numbers::Floats(_) => CRATER_KIND_FLOATS,
            Numbers::Doubles(_) => CRATER_KIND_DOUBLES,
            Numbers::Ints(_) => CRATER_KIND_INTS,
            Numbers::Uints(_) => CRATER_KIND_UINTS,
            Numbers::Longs(_) => CRATER_KIND_LONGS,
            Numbers::Bytes(_) => CRATER_KIND_BYTES,
        },
        Node::Mesh(_) => CRATER_KIND_MESH,
        Node::GpuMesh(_) => CRATER_KIND_GPU_MESH,
        Node::List(_) => CRATER_KIND_LIST,
        Node::Object(..) => CRATER_KIND_OBJECT,
    }
}

/// A number, or 0 or 1 for a flag. NaN for everything else.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_value_number(value: *const CraterValue) -> f64 {
    match unsafe { node(value) } {
        Node::Flag(flag) => f64::from(u8::from(*flag)),
        Node::Number(number) => *number,
        _ => f64::NAN,
    }
}

/// A text in UTF-8, or the type of a report. NULL for everything else.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_value_text(value: *const CraterValue) -> *const c_char {
    match unsafe { node(value) } {
        Node::Text(text) | Node::Object(_, text) => text.as_ptr(),
        _ => null(),
    }
}

/// The numbers of an array, without a copy. `crater_value_kind` says which
/// type they have, and `crater_value_count` how many there are. NULL for
/// everything else.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_value_array(value: *const CraterValue) -> *const std::ffi::c_void {
    let Node::Array(numbers, _) = (unsafe { node(value) }) else {
        return null();
    };
    match numbers {
        Numbers::Floats(all) => all.as_ptr().cast(),
        Numbers::Doubles(all) => all.as_ptr().cast(),
        Numbers::Ints(all) => all.as_ptr().cast(),
        Numbers::Uints(all) => all.as_ptr().cast(),
        Numbers::Longs(all) => all.as_ptr().cast(),
        Numbers::Bytes(all) => all.as_ptr().cast(),
    }
}

/// How many numbers an array has, or how many values a list or an object.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_value_count(value: *const CraterValue) -> usize {
    match unsafe { node(value) } {
        Node::Array(numbers, _) => match numbers {
            Numbers::Floats(all) => all.len(),
            Numbers::Doubles(all) => all.len(),
            Numbers::Ints(all) => all.len(),
            Numbers::Uints(all) => all.len(),
            Numbers::Longs(all) => all.len(),
            Numbers::Bytes(all) => all.len(),
        },
        Node::List(all) => all.len(),
        Node::Object(all, _) => all.len(),
        _ => 0,
    }
}

/// How many numbers of an array belong together, for example 3 for points.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_value_columns(value: *const CraterValue) -> usize {
    match unsafe { node(value) } {
        Node::Array(_, columns) => *columns,
        _ => 0,
    }
}

/// A value of a list or an object. NULL when there are not so many.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_value_item(
    value: *const CraterValue,
    index: usize,
) -> *const CraterValue {
    let found = match unsafe { node(value) } {
        Node::List(all) => all.get(index),
        Node::Object(all, _) => all.get(index).map(|(_, value)| value),
        _ => None,
    };
    found.map_or(null(), |value| value)
}

/// The name of a field of an object.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_value_name(
    value: *const CraterValue,
    index: usize,
) -> *const c_char {
    match unsafe { node(value) } {
        Node::Object(all, _) => all.get(index).map_or(null(), |(name, _)| name.as_ptr()),
        _ => null(),
    }
}

/// The field with this name. NULL when there is none.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_value_field(
    value: *const CraterValue,
    name: *const c_char,
) -> *const CraterValue {
    let Node::Object(all, _) = (unsafe { node(value) }) else {
        return null();
    };
    if name.is_null() {
        return null();
    }
    let name = unsafe { CStr::from_ptr(name) };
    let found = all.iter().find(|(own, _)| &**own == name);
    found.map_or(null(), |(_, value)| value)
}

/// A mesh inside a result. It belongs to the result: `crater_mesh_share`
/// gives you one of your own. NULL for everything else.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_value_mesh(value: *const CraterValue) -> *const CraterMesh {
    match unsafe { node(value) } {
        Node::Mesh(mesh) => mesh,
        _ => null(),
    }
}

/// The same for a mesh on the GPU: `crater_gpu_mesh_share` gives you one of
/// your own.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crater_value_gpu_mesh(value: *const CraterValue) -> *const CraterGpuMesh {
    match unsafe { node(value) } {
        Node::GpuMesh(mesh) => mesh,
        _ => null(),
    }
}

//! What the engine tells about its work, for callers that ask for it.
//!
//! The operations hand over the engine's reports with [`note!`]. That costs
//! nothing until [`listen`] was called on the same thread. `types.rs` knows
//! the fields of every report. A script writes it from the engine's source, so
//! that no field is forgotten.
//!
//! A list of rows becomes one array for each field.
use std::cell::RefCell;
use std::time::Duration;

use crater::{Mat4, Mesh, Vec3};

use crate::ops::NONE;
use crate::{MeshHandle, Result};

mod types;

/// A report, ready for another language.
#[derive(Clone, Debug)]
pub enum Told {
    Nothing,
    Flag(bool),
    Whole(i64),
    Real(f64),
    Text(String),
    Mesh(Mesh),
    Flags(Vec<bool>),
    Bytes(Vec<u8>),
    Uints(Vec<u32>),
    Wholes(Vec<i64>),
    Floats(Vec<f32>),
    Reals(Vec<f64>),
    /// Numbers into a list of names.
    Names(Vec<u8>, &'static [&'static str]),
    Texts(Vec<String>),
    /// An array with these sizes after the first one.
    Shaped(Box<Told>, Vec<usize>),
    List(Vec<Told>),
    Report(&'static str, Vec<(&'static str, Told)>),
}

/// Something that a report can hold.
pub trait Tell: Sized {
    fn tell(&self) -> Told;
    /// Many of them, as arrays.
    fn rows(items: &[&Self]) -> Told;
    /// What stands for nothing in an array.
    fn missing() -> Option<Self> {
        None
    }
    fn some_rows(items: &[Option<&Self>]) -> Told {
        match Self::missing() {
            Some(missing) => {
                let all: Vec<_> = items.iter().map(|item| item.unwrap_or(&missing)).collect();
                Self::rows(&all)
            }
            None => {
                let known = items.iter().map(Option::is_some).collect();
                let values: Vec<_> = items.iter().copied().flatten().collect();
                Told::Report(
                    "Known",
                    vec![
                        ("known", Told::Flags(known)),
                        ("values", Self::rows(&values)),
                    ],
                )
            }
        }
    }
}

/// Row `i` is `values[offsets[i]..offsets[i + 1]]`.
fn ragged(lengths: impl Iterator<Item = usize>, values: Told) -> Told {
    let mut end = 0;
    let offsets = std::iter::once(0).chain(lengths.map(|length| {
        end += length as i64;
        end
    }));
    let offsets = Told::Wholes(offsets.collect());
    Told::Report("Rows", vec![("offsets", offsets), ("values", values)])
}

macro_rules! whole {
    ($($type:ty)*) => {$(
        impl Tell for $type {
            fn tell(&self) -> Told {
                Told::Whole(*self as i64)
            }
            fn rows(items: &[&Self]) -> Told {
                Told::Wholes(items.iter().map(|&&item| item as i64).collect())
            }
            fn some_rows(items: &[Option<&Self>]) -> Told {
                Told::Wholes(items.iter().map(|item| item.map_or(-1, |&item| item as i64)).collect())
            }
        }
    )*};
}
whole! { usize isize u64 i64 i128 i32 }

macro_rules! real {
    ($($type:ident $rows:ident;)*) => {$(
        impl Tell for $type {
            fn tell(&self) -> Told {
                Told::Real(f64::from(*self))
            }
            fn rows(items: &[&Self]) -> Told {
                Told::$rows(items.iter().map(|&&item| item).collect())
            }
            fn missing() -> Option<Self> {
                Some($type::NAN)
            }
        }
    )*};
}
real! { f32 Floats; f64 Reals; }

impl Tell for u32 {
    fn tell(&self) -> Told {
        Told::Whole(i64::from(*self))
    }
    fn rows(items: &[&Self]) -> Told {
        Told::Uints(items.iter().map(|&&item| item).collect())
    }
    fn some_rows(items: &[Option<&Self>]) -> Told {
        let whole = |item: &Option<&u32>| item.map_or(-1, |&item| i64::from(item));
        Told::Wholes(items.iter().map(whole).collect())
    }
}

impl Tell for u8 {
    fn tell(&self) -> Told {
        Told::Whole(i64::from(*self))
    }
    fn rows(items: &[&Self]) -> Told {
        Told::Bytes(items.iter().map(|&&item| item).collect())
    }
}

impl Tell for bool {
    fn tell(&self) -> Told {
        Told::Flag(*self)
    }
    fn rows(items: &[&Self]) -> Told {
        Told::Flags(items.iter().map(|&&item| item).collect())
    }
}

/// The first one, and the one after the last.
impl Tell for std::ops::Range<usize> {
    fn tell(&self) -> Told {
        Told::Wholes(vec![self.start as i64, self.end as i64])
    }
    fn rows(items: &[&Self]) -> Told {
        let ends = items
            .iter()
            .flat_map(|one| [one.start as i64, one.end as i64]);
        Told::Shaped(Box::new(Told::Wholes(ends.collect())), vec![2])
    }
}

impl Tell for String {
    fn tell(&self) -> Told {
        Told::Text(self.clone())
    }
    fn rows(items: &[&Self]) -> Told {
        Told::Texts(items.iter().map(ToString::to_string).collect())
    }
}

impl Tell for &'static str {
    fn tell(&self) -> Told {
        Told::Text((*self).into())
    }
    fn rows(items: &[&Self]) -> Told {
        Told::Texts(items.iter().map(ToString::to_string).collect())
    }
}

/// In seconds.
impl Tell for Duration {
    fn tell(&self) -> Told {
        Told::Real(self.as_secs_f64())
    }
    fn rows(items: &[&Self]) -> Told {
        Told::Reals(items.iter().map(|item| item.as_secs_f64()).collect())
    }
}

impl Tell for Mesh {
    fn tell(&self) -> Told {
        Told::Mesh(self.clone())
    }
    fn rows(items: &[&Self]) -> Told {
        Told::List(items.iter().map(|item| item.tell()).collect())
    }
}

impl Tell for Vec3 {
    fn tell(&self) -> Told {
        self.to_array().tell()
    }
    fn rows(items: &[&Self]) -> Told {
        let all = items.iter().flat_map(|item| item.to_array()).collect();
        Told::Shaped(Box::new(Told::Floats(all)), vec![3])
    }
    fn missing() -> Option<Self> {
        Some(Vec3::NAN)
    }
}

/// With the movement in the last column.
impl Tell for Mat4 {
    fn tell(&self) -> Told {
        let rows = self.transpose().to_cols_array().to_vec();
        Told::Shaped(Box::new(Told::Floats(rows)), vec![4])
    }
    fn rows(items: &[&Self]) -> Told {
        let all = items.iter().flat_map(|m| m.transpose().to_cols_array());
        Told::Shaped(Box::new(Told::Floats(all.collect())), vec![4, 4])
    }
}

impl<T: Tell + Clone, const N: usize> Tell for [T; N] {
    fn tell(&self) -> Told {
        T::rows(&self.iter().collect::<Vec<_>>())
    }
    fn rows(items: &[&Self]) -> Told {
        let all: Vec<_> = items.iter().flat_map(|item| item.iter()).collect();
        match T::rows(&all) {
            Told::Shaped(values, mut sizes) => {
                sizes.insert(0, N);
                Told::Shaped(values, sizes)
            }
            values @ (Told::Report(..) | Told::List(_)) => ragged(items.iter().map(|_| N), values),
            values => Told::Shaped(Box::new(values), vec![N]),
        }
    }
    fn missing() -> Option<Self> {
        T::missing().map(|missing| std::array::from_fn(|_| missing.clone()))
    }
}

impl<T: Tell> Tell for Option<T> {
    fn tell(&self) -> Told {
        self.as_ref().map_or(Told::Nothing, T::tell)
    }
    fn rows(items: &[&Self]) -> Told {
        T::some_rows(&items.iter().map(|item| item.as_ref()).collect::<Vec<_>>())
    }
}

impl<T: Tell> Tell for Vec<T> {
    fn tell(&self) -> Told {
        T::rows(&self.iter().collect::<Vec<_>>())
    }
    fn rows(items: &[&Self]) -> Told {
        let all: Vec<_> = items.iter().flat_map(|item| item.iter()).collect();
        ragged(items.iter().map(|item| item.len()), T::rows(&all))
    }
}

impl<T: Tell> Tell for Box<[T]> {
    fn tell(&self) -> Told {
        T::rows(&self.iter().collect::<Vec<_>>())
    }
    fn rows(items: &[&Self]) -> Told {
        let all: Vec<_> = items.iter().flat_map(|item| item.iter()).collect();
        ragged(items.iter().map(|item| item.len()), T::rows(&all))
    }
}

/// A report with these fields.
macro_rules! report {
    ($type:path, $name:literal, $($field:ident)*) => {
        impl $crate::reports::Tell for $type {
            fn tell(&self) -> $crate::reports::Told {
                $crate::reports::Told::Report($name, vec![
                    $((stringify!($field), $crate::reports::Tell::tell(&self.$field)),)*
                ])
            }
            #[allow(unused_variables)]
            fn rows(items: &[&Self]) -> $crate::reports::Told {
                $crate::reports::Told::Report($name, vec![$((
                    stringify!($field),
                    $crate::reports::Tell::rows(
                        &items.iter().map(|item| &item.$field).collect::<Vec<_>>(),
                    ),
                ),)*])
            }
        }
    };
}

/// One of these names.
macro_rules! names {
    ($type:path, $($variant:ident $name:literal)*) => {
        impl $crate::reports::Tell for $type {
            fn tell(&self) -> $crate::reports::Told {
                #[allow(unreachable_patterns)]
                $crate::reports::Told::Text(match self {
                    $(Self::$variant => $name,)*
                    _ => "unknown",
                }.into())
            }
            fn rows(items: &[&Self]) -> $crate::reports::Told {
                const NAMES: &[&str] = &[$($name,)* "unknown"];
                #[allow(unreachable_patterns)]
                let name = |item: &Self| match item {
                    $(Self::$variant => $name,)*
                    _ => "unknown",
                };
                $crate::reports::number_names(items.iter().map(|item| name(item)), NAMES)
            }
        }
    };
}
use names;
use report;

fn number_names<'a>(items: impl Iterator<Item = &'a str>, names: &'static [&'static str]) -> Told {
    let at = |name| names.iter().position(|known| *known == name);
    let numbers = items.map(|name| at(name).unwrap_or(names.len() - 1) as u8);
    Told::Names(numbers.collect(), names)
}

/// What the numbers in a report mean for the caller. The engine often works
/// on a copy without doubled vertices or triangles without area.
#[derive(Clone, Default)]
pub struct Input {
    /// The caller's triangle for each one of the engine. `None` when they are
    /// the same.
    pub triangles: Option<Vec<u32>>,
    pub vertices: Option<Vec<u32>>,
    /// The caller's mesh for each triangle, where this is the result of an
    /// earlier step with several meshes.
    pub meshes: Option<Vec<u32>>,
    /// The same for each vertex.
    pub vertex_meshes: Option<Vec<u32>>,
}

impl Input {
    /// `NONE` stands for something new.
    pub(crate) fn of(triangles: Vec<u32>, vertices: Vec<u32>) -> Self {
        Self {
            triangles: Some(triangles),
            vertices: Some(vertices),
            ..Default::default()
        }
    }
    /// For a mesh that was made from this one.
    pub(crate) fn after<'a>(
        &self,
        triangles: impl IntoIterator<Item = &'a u32>,
        vertices: impl IntoIterator<Item = Option<u32>>,
    ) -> Self {
        let triangles = triangles.into_iter().map(|&t| self.own_triangle(t));
        let vertices = vertices.into_iter();
        let vertices = vertices.map(|v| v.map_or(NONE, |v| self.vertex(v)));
        Self::of(triangles.collect(), vertices.collect())
    }
    pub(crate) fn own_triangle(&self, triangle: u32) -> u32 {
        let known = self.triangles.as_ref();
        known.map_or(triangle, |all| all[triangle as usize])
    }
    pub(crate) fn vertex(&self, vertex: u32) -> u32 {
        let known = self.vertices.as_ref();
        known.map_or(vertex, |all| all[vertex as usize])
    }
    /// For a mesh that several others went into.
    pub fn made(source: &Source) -> Self {
        let whole = |all: &[i32]| Some(all.iter().map(|&i| i as u32).collect());
        let from = source.vertices.as_ref();
        Self {
            triangles: whole(&source.triangles),
            vertices: from.and_then(|from| whole(&from.vertices)),
            meshes: Some(source.triangle_inputs.clone()),
            vertex_meshes: from.map(|from| from.inputs.clone()),
        }
    }
    /// For the whole mesh with this number.
    pub fn number(mesh: &Mesh, number: u32) -> Self {
        Self {
            meshes: Some(vec![number; mesh.triangle_count()]),
            vertex_meshes: Some(vec![number; mesh.vertex_count()]),
            ..Default::default()
        }
    }
    /// `to` is the engine's vertex for every one of the caller.
    pub(crate) fn joined(to: &[u32], count: usize) -> Self {
        let mut first = vec![NONE; count];
        for (own, &joined) in to.iter().enumerate().rev() {
            if joined != NONE {
                first[joined as usize] = own as u32;
            }
        }
        Self {
            vertices: Some(first),
            ..Default::default()
        }
    }
}

/// For every one of `count` new vertices the old one, -1 without one.
/// `outputs` has the new one for each old one.
pub(crate) fn inverse(outputs: &[i32], count: usize) -> Vec<i32> {
    let mut from = vec![-1; count];
    for (old, &new) in outputs.iter().enumerate().rev() {
        if let Ok(new) = usize::try_from(new) {
            from[new] = old as i32;
        }
    }
    from
}

impl MeshHandle {
    /// For work on the joined shape.
    pub(crate) fn as_input(&self) -> Result<Input> {
        let first = self.first_vertices()?;
        let same = first.len() == self.mesh.vertex_count()
            && first.iter().enumerate().all(|(i, &v)| i as u32 == v);
        Ok(Input {
            triangles: self.shape()?.sources.clone(),
            vertices: (!same).then_some(first),
            ..Default::default()
        })
    }

    /// For work on [`Self::channels`], which keeps the caller's vertices.
    pub(crate) fn channel_input(&self) -> Result<Input> {
        Ok(Input {
            triangles: self.shape()?.sources.clone(),
            ..Default::default()
        })
    }
}

/// One report of the engine.
pub struct Note {
    pub report: Told,
    /// For each mesh that went in.
    pub inputs: Vec<Input>,
    /// The engine's vertex for each one of the result. `None` when they are
    /// the same or when there is no result with vertices.
    pub vertices: Option<Vec<u32>>,
}

/// Where the triangles and vertices of one mesh in the result come from, in
/// the numbers of the caller.
#[derive(Clone, Debug, Default)]
pub struct Source {
    /// The triangle of the caller, -1 for a new one.
    pub triangles: Vec<i32>,
    /// The mesh that it belongs to. Empty where only one went in.
    pub triangle_inputs: Vec<u32>,
    /// `None` where the positions are new.
    pub vertices: Option<Vertices>,
}

/// Where each vertex was on the surface of the caller.
#[derive(Clone, Debug, Default)]
pub struct Vertices {
    /// The vertex of the caller, -1 for a new one.
    pub vertices: Vec<i32>,
    /// A triangle that it lies on, or -1.
    pub triangles: Vec<i32>,
    /// How much each corner of that triangle counts.
    pub weights: Vec<[f32; 3]>,
    pub inputs: Vec<u32>,
}

impl Source {
    /// For a result whose triangles lie on those they come from. `from` is
    /// the input and the triangle of each one, `None` for a new one.
    pub fn on_surface(
        result: &Mesh,
        inputs: &[(&Mesh, Mat4)],
        from: impl Fn(usize) -> Option<(u32, u32)>,
    ) -> Self {
        let count = result.vertex_count();
        let several = inputs.len() > 1;
        let mut found = Vertices {
            vertices: vec![-1; count],
            triangles: vec![-1; count],
            weights: vec![[0.0; 3]; count],
            inputs: vec![0; if several { count } else { 0 }],
        };
        let mut own = Self {
            triangles: Vec::with_capacity(result.triangle_count()),
            triangle_inputs: Vec::new(),
            vertices: None,
        };
        for (t, triangle) in result.triangles().iter().enumerate() {
            let from = from(t);
            own.triangles.push(from.map_or(-1, |(_, t)| t as i32));
            if several {
                own.triangle_inputs.push(from.map_or(0, |(input, _)| input));
            }
            let Some((input, source)) = from else {
                continue;
            };
            let (mesh, matrix) = &inputs[input as usize];
            let ids = mesh.triangles()[source as usize];
            for &v in triangle {
                let v = v as usize;
                if found.triangles[v] >= 0 {
                    continue;
                }
                let corners = ids.map(|v| {
                    let place = Vec3::from(mesh.vertices()[v as usize]);
                    matrix.transform_point3(place).as_dvec3()
                });
                let point = Vec3::from(result.vertices()[v]).as_dvec3();
                let weights = weights(corners, point);
                found.triangles[v] = source as i32;
                found.weights[v] = weights.map(|w| w as f32);
                if let Some(corner) = weights.iter().position(|&w| w == 1.0) {
                    found.vertices[v] = ids[corner] as i32;
                }
                if several {
                    found.inputs[v] = input;
                }
            }
        }
        own.vertices = Some(found);
        own
    }

    /// For a result with vertices of the caller, perhaps moved.
    pub(crate) fn of_vertices(mesh: &Mesh, triangles: Vec<i32>, vertices: Vec<i32>) -> Self {
        let mut on = vec![(-1, 0); mesh.vertex_count()];
        for (t, triangle) in mesh.triangles().iter().enumerate().rev() {
            for (corner, &v) in triangle.iter().enumerate() {
                on[v as usize] = (t as i32, corner);
            }
        }
        let place = |&v: &i32| usize::try_from(v).map_or((-1, 0), |v| on[v]);
        let weight = |v: &i32| match place(v) {
            (-1, _) => [0.0; 3],
            (_, corner) => std::array::from_fn(|i| f32::from(u8::from(i == corner))),
        };
        Self {
            triangles,
            triangle_inputs: Vec::new(),
            vertices: Some(Vertices {
                triangles: vertices.iter().map(|v| place(v).0).collect(),
                weights: vertices.iter().map(weight).collect(),
                vertices,
                inputs: Vec::new(),
            }),
        }
    }

    pub(crate) fn of_triangles(triangles: Vec<i32>) -> Self {
        Self {
            triangles,
            ..Default::default()
        }
    }
}

/// How much each corner counts at a point of a triangle.
fn weights(corners: [glam::DVec3; 3], point: glam::DVec3) -> [f64; 3] {
    let only = |corner| std::array::from_fn(|i| f64::from(u8::from(i == corner)));
    if let Some(corner) = corners.iter().position(|&corner| corner == point) {
        return only(corner);
    }
    let [a, b, c] = corners;
    let (u, v, p) = (b - a, c - a, point - a);
    let (uu, uv, vv) = (u.dot(u), u.dot(v), v.dot(v));
    let (pu, pv, area) = (p.dot(u), p.dot(v), uu * vv - uv * uv);
    if area <= 0.0 {
        let far = |i: &usize| (corners[*i] - point).length_squared();
        let near = (0..3).min_by(|a, b| far(a).total_cmp(&far(b)));
        return only(near.unwrap_or(0));
    }
    let (y, z) = ((vv * pu - uv * pv) / area, (uu * pv - uv * pu) / area);
    let weights = [1.0 - y - z, y, z].map(|w| w.max(0.0));
    if let Some(corner) = weights.iter().position(|&w| w > 1.0 - 1e-6) {
        return only(corner);
    }
    let sum: f64 = weights.iter().sum();
    weights.map(|w| w / sum)
}

/// Everything about the calls since [`listen`].
#[derive(Default)]
pub struct Heard {
    pub notes: Vec<Note>,
    /// `None` for a part of the result that is empty.
    pub sources: Vec<Option<Source>>,
}

thread_local! {
    static HEARD: RefCell<Option<Heard>> = const { RefCell::new(None) };
}

/// From here on this thread collects what the engine tells.
pub fn listen() {
    HEARD.set(Some(Heard::default()));
}

/// Stops, and returns what was collected.
pub fn heard() -> Heard {
    HEARD.take().unwrap_or_default()
}

pub fn on() -> bool {
    HEARD.with_borrow(Option::is_some)
}

fn with(work: impl FnOnce(&mut Heard)) {
    HEARD.with_borrow_mut(|heard| {
        if let Some(heard) = heard {
            work(heard);
        }
    });
}

pub(crate) fn note<T: Tell>(report: &T, inputs: Vec<Input>) {
    let report = report.tell();
    with(|heard| {
        heard.notes.push(Note {
            report,
            inputs,
            vertices: None,
        });
    });
}

/// The number of reports so far.
pub fn count() -> usize {
    HEARD.with_borrow(|heard| heard.as_ref().map_or(0, |heard| heard.notes.len()))
}

/// Takes back the reports after the first `from`.
pub fn forget(from: usize) {
    with(|heard| heard.notes.truncate(from));
}

/// The reports after the first `from` are about meshes that an earlier step
/// made. `inputs` says what their numbers mean.
pub fn meant(from: usize, inputs: &[Input]) {
    let through = |own: &Option<Vec<u32>>, all: &Option<Vec<u32>>| match (own, all) {
        (own, None) => own.clone(),
        (None, all) => all.clone(),
        (Some(own), Some(all)) => {
            let known = |&i: &u32| all.get(i as usize).copied().unwrap_or(NONE);
            Some(own.iter().map(known).collect())
        }
    };
    with(|heard| {
        for note in &mut heard.notes[from..] {
            for (own, all) in note.inputs.iter_mut().zip(inputs) {
                own.meshes = through(&own.triangles, &all.meshes);
                own.vertex_meshes = through(&own.vertices, &all.vertex_meshes);
                own.triangles = through(&own.triangles, &all.triangles);
                own.vertices = through(&own.vertices, &all.vertices);
            }
        }
    });
}

/// `made` is the engine's mesh of the last report, and `result` the one that
/// the caller gets, with the same triangles.
pub(crate) fn note_result(made: &Mesh, result: &Mesh) {
    if made.triangle_count() != result.triangle_count() {
        return;
    }
    let vertices = vertices_of(made, result);
    with(|heard| {
        if let Some(note) = heard.notes.last_mut() {
            let same = vertices.len() == made.vertex_count()
                && vertices.iter().enumerate().all(|(i, &v)| i as u32 == v);
            note.vertices = (!same).then_some(vertices);
        }
    });
}

/// The vertex of `made` for each one of `result`.
pub(crate) fn vertices_of(made: &Mesh, result: &Mesh) -> Vec<u32> {
    let mut to = vec![NONE; result.vertex_count()];
    let own = result.triangles().as_flattened().iter();
    for (&own, &made) in own.zip(made.triangles().as_flattened()) {
        to[own as usize] = made;
    }
    to
}

pub fn source(source: Option<Source>) {
    with(|heard| heard.sources.push(source));
}

/// The sources so far, for work that knows better.
pub fn take_sources() -> Vec<Option<Source>> {
    let mut all = Vec::new();
    with(|heard| all = std::mem::take(&mut heard.sources));
    all
}

/// Every vertex kept its number, and so did the triangles that have an area.
pub(crate) fn same(mesh: &MeshHandle, result: &Mesh) -> Result<()> {
    let whole = result.triangle_count() == mesh.mesh.triangle_count();
    let shape = mesh.shape()?;
    let triangles = 0..result.triangle_count() as u32;
    let triangles = triangles.map(|t| if whole { t } else { shape.source(t) } as i32);
    let vertices = (0..result.vertex_count() as i32).collect();
    source(Some(Source::of_vertices(
        &mesh.mesh,
        triangles.collect(),
        vertices,
    )));
    Ok(())
}

/// Each mesh in the result comes from the input with the same number.
pub(crate) fn one_from_each() {
    for (input, own) in take_sources().into_iter().enumerate() {
        source(own.map(|mut own| {
            own.triangle_inputs = vec![input as u32; own.triangles.len()];
            if let Some(vertices) = &mut own.vertices {
                vertices.inputs = vec![input as u32; vertices.vertices.len()];
            }
            own
        }));
    }
}

/// The triangles of one input, in the numbers of its joined shape.
pub(crate) fn on_shape(
    mesh: &MeshHandle,
    matrix: Mat4,
    result: &Mesh,
    from: impl Fn(usize) -> Option<u32>,
) -> Result<()> {
    let shape = mesh.shape()?;
    source(Some(Source::on_surface(
        result,
        &[(&mesh.mesh, matrix)],
        |t| from(t).map(|t| (0, shape.source(t))),
    )));
    Ok(())
}

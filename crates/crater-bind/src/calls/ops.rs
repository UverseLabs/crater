//! The operations in ordinary memory that take meshes, arrays and settings by
//! name.
use std::sync::Arc;

use crater::Mat4;

use super::{Call, Checks, Placed};
use crate::host::{Float32Array, Float64Array, Int32Array, Uint8Array, Uint32Array, Value};
use crate::more::Group;
use crate::ops::Merger;
use crate::placing::{scales_evenly, transformed};
use crate::{self as bind, BooleanEngine, Contours, MeshHandle, Result};

/// A mesh as the engine takes it, and its place.
pub type Ready = (Arc<MeshHandle>, [f32; 16]);

/// The meshes of a call, each with a matrix. Stretching goes into a copy,
/// because the engine takes none. `moved` works every matrix in.
pub fn ready(
    all: Vec<Placed>,
    moved: bool,
) -> Result<impl FnOnce(&Checks) -> Result<Vec<Ready>> + Send> {
    for (i, one) in all.iter().enumerate() {
        if one.mesh.handle.mesh().triangle_count() == 0 {
            return Err(crate::bad(format!("mesh {} has no triangles", i + 1)));
        }
    }
    Ok(move |checks: &Checks| {
        all.into_iter()
            .map(|one| {
                let own = one.mesh.handle.clone();
                let ready =
                    if one.matrix == Mat4::IDENTITY || (!moved && scales_evenly(&one.matrix)) {
                        (own, one.matrix.to_cols_array())
                    } else {
                        let mesh = transformed(own.mesh(), &one.matrix)?;
                        let mesh = Arc::new(MeshHandle::from_mesh(mesh));
                        (mesh, Mat4::IDENTITY.to_cols_array())
                    };
                checks.run(&ready.0)?;
                Ok(ready)
            })
            .collect()
    })
}

pub fn pair(
    all: Vec<Placed>,
    moved: bool,
) -> Result<impl FnOnce(&Checks) -> Result<[Ready; 2]> + Send> {
    if all.len() != 2 {
        return Err(crate::bad("this operation takes two meshes"));
    }
    let all = ready(all, moved)?;
    Ok(move |checks: &Checks| {
        let all: std::result::Result<[Ready; 2], _> = all(checks)?.try_into();
        Ok(all.unwrap_or_else(|_| unreachable!("there are two")))
    })
}

/// What an operation returns.
pub enum Out {
    Value(Value),
    Lines(Contours),
    /// With everything that is already prepared for it.
    Mesh(MeshHandle),
}

impl From<Value> for Out {
    fn from(value: Value) -> Self {
        Self::Value(value)
    }
}
impl From<Contours> for Out {
    fn from(lines: Contours) -> Self {
        Self::Lines(lines)
    }
}
impl From<MeshHandle> for Out {
    fn from(mesh: MeshHandle) -> Self {
        Self::Mesh(mesh)
    }
}
macro_rules! arrays {
    ($($name:ident)*) => {$(
        impl From<$name> for Out {
            fn from(array: $name) -> Self {
                Self::Value(array.into())
            }
        }
    )*};
}
arrays! { Float32Array Float64Array Int32Array Uint32Array Uint8Array }

pub type Work = Box<dyn FnOnce(&Checks) -> Result<Out> + Send>;

/// Work that needs no mesh.
fn free<T: Into<Out>>(work: impl FnOnce() -> Result<T> + Send + 'static) -> Work {
    Box::new(move |_| Ok(work()?.into()))
}

/// Which meshes have to be closed. `sheets` are open on purpose.
pub fn openings(pair: &[Ready; 2], sheets: Option<&str>, allow_open: bool) -> Result<[u8; 2]> {
    let open = [sheets == Some("first"), sheets == Some("others")];
    for ((mesh, _), (open, name)) in pair
        .iter()
        .zip(open.into_iter().zip(["The first mesh", "The second mesh"]))
    {
        if !allow_open && !open {
            bind::check_closed(mesh, name)?;
        }
    }
    Ok(open.map(u8::from))
}

pub fn sheets_of<C: Call>(args: &C) -> std::result::Result<Option<String>, C::Fail> {
    let sheets = args.maybe_text("sheets")?;
    match sheets.as_deref() {
        None | Some("first" | "others") => Ok(sheets),
        Some(_) => Err(crate::bad("sheets must be 'first' or 'others'").into()),
    }
}

/// How large the grid is, and how far around the mesh it goes.
pub fn padding(mesh: &MeshHandle, own: Option<f64>) -> f64 {
    own.unwrap_or_else(|| {
        let mut size = 0.0_f64;
        for axis in 0..3 {
            let all = mesh.mesh().vertices().iter().map(|v| f64::from(v[axis]));
            let (low, high) = all.fold((f64::MAX, f64::MIN), |(l, h), v| (l.min(v), h.max(v)));
            size = size.max(high - low);
        }
        size / 10.0
    })
}

/// The answers for rays, by name.
pub fn ray_hits(found: &[f32]) -> Value {
    let rows = found.as_chunks::<8>().0;
    let miss = |row: &[f32; 8]| row[0] < 0.0;
    object([
        (
            "distances",
            Value::Float32(
                rows.iter()
                    .map(|row| if miss(row) { f32::INFINITY } else { row[0] })
                    .collect(),
            ),
        ),
        (
            "triangles",
            Value::Int32(
                rows.iter()
                    .map(|row| {
                        if miss(row) {
                            -1
                        } else {
                            row[1].to_bits() as i32
                        }
                    })
                    .collect(),
            ),
        ),
        (
            "points",
            Value::Float32(rows.iter().flat_map(|r| [r[2], r[3], r[4]]).collect()),
        ),
        (
            "normals",
            Value::Float32(rows.iter().flat_map(|r| [r[5], r[6], r[7]]).collect()),
        ),
    ])
}

pub fn nearest_points(found: &[f32]) -> Value {
    let rows = found.as_chunks::<5>().0;
    object([
        (
            "distances",
            Value::Float32(rows.iter().map(|row| row[0]).collect()),
        ),
        (
            "triangles",
            Value::Int32(rows.iter().map(|row| row[1].to_bits() as i32).collect()),
        ),
        (
            "points",
            Value::Float32(rows.iter().flat_map(|r| [r[2], r[3], r[4]]).collect()),
        ),
    ])
}

pub fn object<const N: usize>(fields: [(&str, Value); N]) -> Value {
    Value::Object(fields.map(|(name, value)| (name.into(), value)).into())
}

pub fn sides(mut parts: bind::SplitParts) -> Value {
    let side = |mesh: Option<MeshHandle>| {
        mesh.map_or(Value::Null, |mesh| Value::Mesh(mesh.mesh().clone()))
    };
    let front = side(parts.front());
    object([("front", front), ("back", side(parts.back()))])
}

/// Prepares an operation: everything that needs the caller happens here, and
/// the rest in the function that it returns.
pub fn prepare<C: Call>(name: &str, a: &C, s: Value) -> std::result::Result<Work, C::Fail> {
    /// Work on one mesh.
    macro_rules! with {
        (|$mesh:ident| $work:expr) => {{
            let own = a.one()?;
            Box::new(move |checks: &Checks| {
                checks.run(&own.handle)?;
                let $mesh = &*own.handle;
                Ok(Out::from($work))
            })
        }};
    }
    /// Work on two meshes, each in its place.
    macro_rules! pair {
        (|$a:ident, $at:ident, $b:ident, $bt:ident| $work:expr) => {{
            let ready = pair(a.placed()?, false)?;
            Box::new(move |checks: &Checks| {
                let [($a, $at), ($b, $bt)] = ready(checks)?;
                Ok(Out::from($work))
            })
        }};
    }
    Ok(match name {
        // New meshes from one mesh.
        "simplify" => {
            let (target, is_count) = (a.number("target")?, a.flag("is_count")?);
            with!(|m| m.simplify(target, is_count, &s)?)
        }
        "smooth" => {
            let (rounds, volume) = (a.count("iterations")?, a.flag("keep_volume")?);
            with!(|m| m.smooth(rounds, volume, &s)?)
        }
        "remesh" => {
            let (edge, angle) = (a.number("edge_length")?, a.number("sharp_angle")?);
            let rounds = a.count("iterations")?;
            with!(|m| m.remesh(edge as f32, rounds, angle as f32, &s)?)
        }
        "subdivide" => {
            let (levels, smooth) = (a.count("levels")?, a.flag("smooth")?);
            with!(|m| m.subdivide(levels, smooth, &s)?)
        }
        "offset" => {
            let distance = a.number("distance")?;
            with!(|m| m.offset(distance, &s)?)
        }
        "thicken" => {
            let (thickness, side) = (a.number("thickness")?, a.text("side")?);
            with!(|m| m.thicken(thickness, &side, &s)?)
        }
        "weld" => {
            let distance = a.number("distance")?;
            with!(|m| m.weld(distance as f32, &s)?)
        }
        "orient" => with!(|m| m.orient(&s)?),
        "flip" => with!(|m| m.flip()?),
        "extract" => {
            let triangles = a.uints("triangles")?;
            with!(|m| m.extract(&triangles, &s)?)
        }
        "deform" => {
            let (vertices, targets) = (a.uints("vertices")?, a.rows::<3>("targets")?);
            with!(|m| m.deform(&vertices, &targets, &s)?)
        }
        "move_vertices" => {
            let positions = a.rows::<3>("positions")?;
            with!(|m| m.with_moved_vertices(&positions)?)
        }
        "outer_shell" => with!(|m| m.outer_shell(&s)?),
        "separate" => with!(|m| m.separate(&s)?),
        "volumes" => with!(|m| m.volumes(&s)?),
        "isobands" => {
            let (values, levels) = (a.doubles("values")?, a.doubles("levels")?);
            with!(|m| m.isobands(&values, &levels, &s)?)
        }
        "split" => {
            let (point, normal) = (a.place("point")?, a.place("normal")?);
            let (cap, material) = (a.flag("cap")?, a.count("cap_material")?);
            let open = a.set("cap", false);
            with!(|m| {
                if cap {
                    bind::check_closed_or(m, "The mesh", &open)?;
                }
                sides(m.split(&point, &normal, cap, material, &s)?)
            })
        }

        // Several meshes.
        "merge" => {
            let ready = ready(a.placed()?, false)?;
            Box::new(move |checks| {
                let mut merger = Merger::new();
                for (mesh, place) in ready(checks)? {
                    merger.add(&mesh, &place)?;
                }
                Ok(merger.finish(&s)?.into())
            })
        }
        "field_boolean" => {
            let (operation, sheets) = (a.text("operation")?, sheets_of(a)?);
            let (steps, open) = (a.count("resolution")?, a.flag("allow_open")?);
            let ready = pair(a.placed()?, false)?;
            Box::new(move |checks| {
                let pair = ready(checks)?;
                let sheets = openings(&pair, sheets.as_deref(), open)?;
                let [(a, at), (b, bt)] = pair;
                let engine = BooleanEngine::new();
                Ok(engine
                    .field(&operation, &a, &at, &b, &bt, steps, &sheets)?
                    .into())
            })
        }
        "collisions" => pair!(|a, at, b, bt| a.collisions(&at, &b, &bt, &s)?),
        "contacts" => pair!(|a, at, b, bt| a.contacts(&at, &b, &bt, &s)?),
        "intersection_lines" => pair!(|a, at, b, bt| a.crossing_lines(&at, &b, &bt, &s)?),
        "distance" => pair!(|a, at, b, bt| a.distance(&at, &b, &bt, &s)?),
        "compare" => {
            let detail = a.count("detail")?;
            pair!(|a, at, b, bt| a.compare(&at, &b, &bt, detail, &s)?)
        }
        "imprint" => {
            // In one common space the engine can work with exact points.
            let ready = pair(a.placed()?, true)?;
            Box::new(move |checks| {
                let [(a, at), (b, bt)] = ready(checks)?;
                Ok(a.imprint(&at, &b, &bt, &s)?.into())
            })
        }
        "intersection_network" => {
            let ready = ready(a.placed()?, false)?;
            Box::new(move |checks| {
                let mut group = Group::new();
                for (mesh, place) in ready(checks)? {
                    group.add(&mesh, &place, None, false)?;
                }
                Ok(group.lines(&s)?.into())
            })
        }

        // Knowledge about one mesh.
        "inspect" => with!(|m| Value::Float64(m.inspect()?.0)),
        "measure" => with!(|m| m.measure(&s)?),
        "components" => with!(|m| m.components(&s)?),
        "segment" => {
            let angle = a.number("angle")?;
            with!(|m| m.segment(angle, &s)?)
        }
        "segment_from" => {
            let (triangles, labels) = (a.uints("triangles")?, a.uints("labels")?);
            let (angle, rest) = (a.number("angle")?, a.flag("rest")?);
            with!(|m| m.segment_from(&triangles, &labels, angle, rest, &s)?)
        }
        "curvature" => with!(|m| m.curvature(&s)?),
        "curvature_directions" => {
            let rings = a.count("rings")?;
            with!(|m| m.curvature_directions(rings, &s)?)
        }
        "geodesic_distances" => {
            let (sources, exact) = (a.uints("sources")?, a.flag("exact")?);
            with!(|m| m.geodesics(&sources, exact, &s)?)
        }
        "geodesic_path" => {
            let (from, to) = (a.count("start")?, a.count("end")?);
            let exact = a.flag("exact")?;
            with!(|m| m.geodesic_path(from, to, exact, &s)?)
        }
        "nearest_sources" => {
            let sources = a.uints("sources")?;
            with!(|m| m.nearest_sources(&sources, &s)?)
        }
        "self_collisions" => with!(|m| m.self_collisions(&s)?),
        "self_intersection_lines" => with!(|m| m.self_crossing_lines(&s)?),
        "self_imprint" => with!(|m| m.self_imprint(&s)?),
        "sharp_edges" => {
            let angle = a.number("angle")?;
            with!(|m| m.sharp_edges(angle)?)
        }
        "feature_lines" => {
            let (kind, angle) = (a.text("kind")?, a.number("angle")?);
            with!(|m| m.feature_lines(&kind, angle)?)
        }
        "edges" => with!(|m| m.edges()?),
        "triangle_neighbors" => with!(|m| m.triangle_neighbors()?),
        "vertex_neighbors" => {
            let (rings, only) = (a.count("rings")?, a.flag("only")?);
            let distance = a.maybe_number("distance")?;
            with!(|m| m.neighbors(rings, distance, only, &s)?)
        }
        "open_edges" => with!(|m| m.open_edges()?),
        "isolines" => {
            let (values, levels) = (a.doubles("values")?, a.doubles("levels")?);
            with!(|m| m.isolines(&values, &levels, &s)?)
        }
        "slice" => {
            let (points, normal) = (a.wide_rows::<3>("points")?, a.place("normal")?);
            with!(|m| m.slice(&points, &normal, &s)?)
        }
        "vertex_normals" => with!(|m| m.vertex_normals(&s)?),
        "face_normals" => with!(|m| m.face_normals()),
        "sample_surface" => {
            let (count, seed) = (a.count("count")?, a.count("seed")?);
            with!(|m| m.sample(count, seed, &s)?)
        }

        // Questions about places.
        "raycast" => {
            let (rays, far) = (a.rays()?, a.number("max_distance")?);
            with!(|m| ray_hits(&m.raycast(&rays, far as f32)?.0))
        }
        "raycast_all" => {
            let (rays, far) = (a.rays()?, a.number("max_distance")?);
            with!(|m| m.raycast_all(&rays, far as f32)?)
        }
        "closest_points" => {
            let points = a.rows::<3>("points")?;
            with!(|m| nearest_points(&m.closest(&points)?.0))
        }
        "contains" | "locate" => {
            let points = a.rows::<3>("points")?;
            with!(|m| m.contains(&points, &s)?)
        }
        "signed_distances" => {
            let points = a.rows::<3>("points")?;
            with!(|m| m.signed_distances(&points, &s)?)
        }
        "winding_numbers" => {
            let points = a.rows::<3>("points")?;
            with!(|m| m.winding_numbers(&points)?)
        }
        "distance_field" => {
            let (size, sign) = (a.uints("size")?, a.text("sign")?);
            let own = a.maybe_number("padding")?;
            let open = a.set("signed", false);
            with!(|m| {
                if !matches!(sign.as_str(), "none" | "sheet") {
                    bind::check_closed_or(m, "The mesh", &open)?;
                }
                m.distance_field(&size, padding(m, own), &sign, &s)?
            })
        }
        "align" => {
            let (points, start) = (a.points("source")?, a.matrix("start")?);
            let (method, rounds) = (a.text("method")?, a.count("iterations")?);
            with!(|m| m.align(&points, &method, &start, rounds, &s)?)
        }

        // Points and new shapes.
        "align_points" => {
            let (points, goal) = (a.points("source")?, a.points("target")?);
            let (method, start) = (a.text("method")?, a.matrix("start")?);
            let rounds = a.count("iterations")?;
            free(move || bind::more::align_points(&points, &goal, &method, &start, rounds, &s))
        }
        "fit_points" => {
            let (points, goal) = (a.rows::<3>("source")?, a.rows::<3>("target")?);
            let weights = a.maybe_floats("weights")?;
            let scale = a.flag("scale")?;
            free(move || bind::more::fit_points(&points, &goal, weights, scale, &s))
        }
        "compare_points" => {
            let (first, second) = (a.points("first")?, a.points("second")?);
            free(move || bind::more::compare_points(&first, &second, &s))
        }
        "measure_points" => {
            let points = a.points("points")?;
            free(move || bind::more::measure_points(&points))
        }
        "convex_hull" => {
            let points = a.any_points("points")?;
            free(move || bind::ops::hull(&points, &s))
        }
        "convex_hull_2d" => {
            let points = a.any_rows::<2>("points")?;
            free(move || bind::ops::hull_2d(&points, &s))
        }
        "minkowski" => {
            let (first, second) = (a.points("first")?, a.points("second")?);
            let difference = a.flag("difference")?;
            free(move || bind::ops::minkowski(&first, &second, difference, &s))
        }
        "level_set" => {
            let (values, size) = (a.doubles("values")?, a.uints("size")?);
            let (min, max) = (a.place("min")?, a.place("max")?);
            let level = a.number("level")?;
            free(move || bind::ops::level_set(&values, &size, &min, &max, level, &s))
        }
        "reconstruct" => {
            let (points, normals) = (a.rows::<3>("points")?, a.rows::<3>("normals")?);
            let steps = a.count("resolution")?;
            free(move || bind::ops::reconstruct(&points, &normals, steps, &s))
        }
        "oriented_box" => {
            let (points, tight) = (a.points("points")?, a.flag("tight")?);
            free(move || bind::ops::oriented_box(&points, tight, &s))
        }
        "sphere" => {
            let radius = a.number("radius")? as f32;
            let parts = [a.count("segments")?, a.count("rings")?];
            free(move || bind::ops::make_shape("sphere", &[radius], &parts, &[], "both"))
        }
        "shape" => {
            let (kind, sizes) = (a.text("kind")?, a.floats("sizes")?);
            let (segments, caps) = (a.uints("segments")?, a.text("caps")?);
            let path = a.floats("path")?;
            free(move || bind::ops::make_shape(&kind, &sizes, &segments, &path, &caps))
        }
        "triangulate" => {
            let (points, rings) = (a.wide_rows::<2>("points")?, a.uints("rings")?);
            let (angle, area) = (a.maybe_number("min_angle")?, a.maybe_number("max_area")?);
            let lines = a.doubles("lines")?;
            free(move || bind::ops::triangulate(&points, &rings, angle, area, &lines, &s))
        }
        "triangulate_points" => {
            let points = a.wide_rows::<2>("points")?;
            free(move || bind::more::triangulate_points(&points, &s))
        }
        "from_polygons" => {
            let points = a.wide_rows::<3>("points")?;
            let (sizes, corners) = (a.uints("sizes")?, a.uints("corners")?);
            free(move || bind::more::from_polygons(&points, &sizes, &corners, &s))
        }
        "point_neighbors" => {
            let (points, queries) = (a.points("points")?, a.points("queries")?);
            let (count, distance) = (a.count("count")?, a.maybe_number("distance")?);
            free(move || bind::ops::point_neighbors(&points, &queries, count, distance))
        }
        "estimate_normals" => {
            let (points, place) = (a.points("points")?, a.floats("place")?);
            let (count, towards) = (a.count("neighbors")?, a.flag("towards")?);
            free(move || bind::ops::estimate_normals(&points, count, &place, towards, &s))
        }
        "downsample" => {
            let (points, size) = (a.points("points")?, a.number("size")?);
            free(move || bind::ops::downsample(&points, size, &s))
        }
        "unique_points" => {
            let points = a.points("points")?;
            free(move || bind::ops::unique_points(&points, &s))
        }
        "outliers" => {
            let (points, count) = (a.points("points")?, a.count("neighbors")?);
            let (distance, deviations) = (a.maybe_number("distance")?, a.number("deviations")?);
            free(move || bind::ops::outliers(&points, count, distance, deviations, &s))
        }
        _ => {
            return Err(crate::bad(format!("there is no operation {name}")).into());
        }
    })
}

/// Does an operation at once.
pub fn run<C: Call>(
    name: &str,
    args: &C,
    settings: Value,
    checks: &Checks,
) -> std::result::Result<Out, C::Fail> {
    let work = prepare(name, args, settings)?;
    Ok(super::guarded(|| work(checks))?)
}

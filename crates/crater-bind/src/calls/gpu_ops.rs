//! The operations of `ops.rs` on the GPU, by name. Each one says what the
//! engine leaves on the GPU, and what the CPU has to finish.
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::Poll;

use pollster::block_on;

use super::gpu::{Engines, Gpu, Tree};
use super::ops::{Out, openings, padding, pair, ready, sheets_of, sides};
use super::{Call, Checks, Shared};
use crate::gpu_mesh::{GpuMeshCache, Hits, Nearest};
use crate::gpu_ops::GpuArrays;
use crate::host::{Error, ErrorKind, Value};
use crate::ops::Merger;
use crate::{self as bind, Result};

type Prepared<T, C> = std::result::Result<T, <C as Call>::Fail>;

/// What an operation returns.
pub enum Got {
    /// In ordinary memory.
    Plain(Out),
    /// On the GPU. After a Boolean on a grid, equal vertices are not joined.
    Arrays(GpuArrays, bool),
    Many(Vec<GpuArrays>),
    Sides([Option<GpuArrays>; 2]),
    Hits(Hits),
    Nearest(Nearest),
    /// The nearest places, whose signs say what is inside.
    Inside(Nearest),
}

impl<T: Into<Out>> From<T> for Got {
    fn from(plain: T) -> Self {
        Self::Plain(plain.into())
    }
}
impl From<GpuArrays> for Got {
    fn from(arrays: GpuArrays) -> Self {
        Self::Arrays(arrays, false)
    }
}
impl From<[Option<GpuArrays>; 2]> for Got {
    fn from(sides: [Option<GpuArrays>; 2]) -> Self {
        Self::Sides(sides)
    }
}
/// `true` when the result should stay on the GPU.
pub type Work = Box<dyn FnOnce(&Engines, &Checks, bool) -> Result<Got> + Send>;

fn cpu_only(what: &str) -> Error {
    crate::bad(format!("{what} exists on the CPU only"))
}

/// The engine cannot go on with a mesh that is only on the GPU.
pub(super) fn no_chain(text: &str) -> Error {
    Error::of(ErrorKind::GpuChain, text)
}

fn is_empty(settings: &Value) -> bool {
    matches!(settings, Value::Object(fields) if fields.is_empty())
}

/// The same for a mesh that is only on the GPU. `None` where the engine cannot
/// do that yet.
pub fn prepare_kept<C: Call>(
    name: &str,
    mesh: Arc<GpuArrays>,
    tree: &Tree,
    a: &C,
    s: Value,
) -> Prepared<Option<Work>, C> {
    /// Work with the search tree that `move_vertices` gave the mesh.
    macro_rules! find {
        (|$e:ident, $m:ident, $tree:ident| $work:expr) => {{
            if tree.lock().is_none() {
                return Err(no_chain(&format!(
                    "{name} takes a mesh on the GPU only when it is the newest one from \
                     move_vertices. Copy it to the CPU first"
                ))
                .into());
            }
            let tree = tree.clone();
            Box::new(move |engines: &Engines, _: &Checks, _: bool| {
                let ($e, $m, own) = (&engines.mesh, &*mesh, tree.lock());
                let gone = || Error::new("another thread moved this mesh meanwhile");
                let $tree = own.as_ref().ok_or_else(gone)?;
                let _ = $m;
                Ok($work)
            })
        }};
    }

    macro_rules! with {
        (|$e:ident, $m:ident| $work:expr) => {
            Box::new(move |engines: &Engines, _: &Checks, _: bool| {
                let ($e, $m) = (&engines.mesh, &*mesh);
                Ok(Got::from(block_on($work)?))
            })
        };
    }
    Ok(Some(match name {
        "smooth" => {
            let (rounds, volume) = (a.count("iterations")?, a.flag("keep_volume")?);
            with!(|e, m| e.smooth_kept(m, rounds, volume, &s))
        }
        "vertex_normals" => with!(|e, m| e.vertex_normals_kept(m, &s)),
        "face_normals" => with!(|e, m| e.face_normals_kept(m)),
        "components" => with!(|e, m| e.components_kept(m, &s)),
        "curvature" => with!(|e, m| e.curvature_kept(m, &s)),
        "edges" => with!(|e, m| e.edges_kept(m)),
        "sharp_edges" => {
            let angle = a.number("angle")?;
            with!(|e, m| e.sharp_edges_kept(m, angle))
        }
        "triangle_neighbors" => with!(|e, m| e.triangle_neighbors_kept(m)),
        "split" => {
            let (point, normal) = (a.place("point")?, a.place("normal")?);
            if a.flag("cap")? {
                return Err(no_chain(&format!(
                    "a cap needs the mesh on the CPU. Pass {}, or copy it to the CPU first",
                    a.set("cap", false)
                ))
                .into());
            }
            with!(|e, m| e.split_kept(m, &point, &normal, &s))
        }
        "raycast" => {
            let (rays, far) = (a.rays()?, a.number("max_distance")?);
            find!(|e, m, tree| Got::Hits(e.raycast_kept(m, tree, &rays, far as f32)?))
        }
        "closest_points" => {
            let points = a.rows::<3>("points")?;
            find!(|e, m, tree| Got::Nearest(block_on(e.closest_kept(tree, &points))?))
        }
        _ => return Ok(None),
    }))
}

type Later<'a> = Pin<Box<dyn Future<Output = Result<Got>> + 'a>>;
/// Starts an operation, and has its result when the GPU is done.
pub type Start = Box<dyn for<'a> FnOnce(&'a Engines) -> Later<'a> + Send>;

/// An operation that can wait together with others, or `None`. It must not
/// hold a lock that the same operation on another mesh needs.
pub fn prepare_together<C: Call>(
    gpu: &Arc<Gpu>,
    name: &str,
    own: Arc<Shared>,
    checks: Checks,
    a: &C,
    s: Value,
) -> Prepared<Option<Start>, C> {
    let cache = gpu.prepared(&own);
    macro_rules! with {
        (|$e:ident, $m:ident, $c:ident| $work:expr) => {
            Box::new(move |engines: &Engines| {
                let $e = &engines.mesh;
                Box::pin(async move {
                    checks.run(&own.handle)?;
                    let ($m, $c) = (&*own.handle, &*cache);
                    Ok(Got::from($work))
                }) as Later<'_>
            })
        };
    }
    Ok(Some(match name {
        "smooth" => {
            let (rounds, volume) = (a.count("iterations")?, a.flag("keep_volume")?);
            with!(|e, m, c| e.smooth(m, c, rounds, volume, s).await?)
        }
        "vertex_normals" => with!(|e, m, c| e.vertex_normals(m, c, s).await?),
        "face_normals" => with!(|e, m, c| e.face_normals(m, c).await?),
        "components" => with!(|e, m, c| e.components(m, c, s).await?),
        "curvature" => with!(|e, m, c| e.curvature(m, c, s).await?),
        "segment" => {
            let angle = a.number("angle")?;
            with!(|e, m, c| e.segment(m, c, angle, s).await?)
        }
        "sharp_edges" => {
            let angle = a.number("angle")?;
            with!(|e, m, c| e.sharp_edges(m, c, angle).await?)
        }
        "geodesic_distances" if !a.flag("exact")? => {
            let sources = a.uints("sources")?;
            with!(|e, m, c| e.geodesics(m, c, sources, s).await?)
        }
        "sample_surface" => {
            let (count, seed) = (a.count("count")?, a.count("seed")?);
            with!(|e, m, c| e.sample(m, c, count, seed, s).await?)
        }
        "signed_distances" => {
            let points = a.rows::<3>("points")?;
            with!(|e, m, c| e.signed_distances(m, c, points, s).await?)
        }
        "raycast" => {
            let (rays, far) = (a.rays()?, a.number("max_distance")? as f32);
            with!(|e, m, c| Got::Hits(e.raycast(m, c, &rays, far)?))
        }
        "closest_points" => {
            let points = a.rows::<3>("points")?;
            with!(|e, m, c| Got::Nearest(e.closest(m, c, points).await?))
        }
        "contains" => {
            let points = a.rows::<3>("points")?;
            with!(|e, m, c| Got::Inside(e.contains(m, c, points, s).await?))
        }
        _ => return Ok(None),
    }))
}

/// All results in the same order, after the GPU worked on all of them at the
/// same time.
pub async fn together<T>(mut waiting: Vec<Pin<Box<dyn Future<Output = T> + '_>>>) -> Vec<T> {
    let mut done: Vec<Option<T>> = waiting.iter().map(|_| None).collect();
    std::future::poll_fn(|context| {
        for (waiting, done) in waiting.iter_mut().zip(&mut done) {
            if done.is_none()
                && let Poll::Ready(result) = waiting.as_mut().poll(context)
            {
                *done = Some(result);
            }
        }
        match done.iter().all(Option::is_some) {
            true => Poll::Ready(()),
            false => Poll::Pending,
        }
    })
    .await;
    done.into_iter().flatten().collect()
}

/// Prepares an operation: everything that needs the caller happens here, and
/// the rest in the function that it returns.
pub fn prepare<C: Call>(gpu: &Arc<Gpu>, name: &str, a: &C, s: Value) -> Prepared<Work, C> {
    /// Work on one mesh, with what the GPU holds for it.
    macro_rules! with {
        (|$e:ident, $m:ident, $c:ident, $keep:ident| $work:expr) => {{
            let own = a.one()?;
            let cache: Arc<GpuMeshCache> = gpu.prepared(&own);
            Box::new(move |engines: &Engines, checks: &Checks, $keep: bool| {
                checks.run(&own.handle)?;
                let ($e, $m, $c) = (&engines.mesh, &*own.handle, &*cache);
                let _ = $c;
                Ok($work)
            })
        }};
    }
    macro_rules! free {
        (|$e:ident, $keep:ident| $work:expr) => {
            Box::new(move |engines: &Engines, _: &Checks, $keep: bool| {
                let $e = &engines.mesh;
                Ok($work)
            })
        };
    }
    macro_rules! wait {
        ($work:expr) => {
            Got::from(block_on($work)?)
        };
    }
    /// The form that stays on the GPU when it should, or else the other one.
    macro_rules! either {
        ($keep:ident, $kept:expr, $plain:expr) => {
            if $keep { wait!($kept) } else { wait!($plain) }
        };
    }
    /// The same, where the engine has the first form only sometimes.
    macro_rules! maybe {
        ($keep:expr, $kept:expr, $plain:expr) => {{
            let kept = if $keep { block_on($kept)? } else { None };
            match kept {
                Some(arrays) => Got::from(arrays),
                None => Got::from($plain),
            }
        }};
    }
    Ok(match name {
        // New meshes from one mesh.
        "simplify" => {
            let (target, is_count) = (a.number("target")?, a.flag("is_count")?);
            with!(|e, m, c, keep| maybe!(
                keep,
                e.simplify_on_gpu(m, c, target, is_count, s.clone()),
                block_on(e.simplify(m, c, target, is_count, s))?
            ))
        }
        "smooth" => {
            let (rounds, volume) = (a.count("iterations")?, a.flag("keep_volume")?);
            with!(|e, m, c, _keep| wait!(e.smooth(m, c, rounds, volume, s)))
        }
        "subdivide" => {
            let (levels, smooth) = (a.count("levels")?, a.flag("smooth")?);
            with!(|e, m, c, keep| maybe!(
                keep,
                e.subdivide_on_gpu(m, levels, smooth, s.clone()),
                block_on(e.subdivide(m, levels, smooth, s))?
            ))
        }
        "offset" => {
            let distance = a.number("distance")?;
            with!(|e, m, c, keep| maybe!(
                keep,
                e.offset_on_gpu(m, c, distance, s.clone()),
                block_on(e.offset(m, distance, s))?
            ))
        }
        "thicken" => {
            let (thickness, side) = (a.number("thickness")?, a.text("side")?);
            with!(|e, m, c, _keep| wait!(e.thicken(m, thickness, side, s)))
        }
        "weld" => {
            if a.number("distance")? != 0.0 {
                return Err(cpu_only("joining vertices within a distance").into());
            }
            with!(|e, m, c, keep| either!(keep, e.weld_on_gpu(m, s), e.weld(m, s)))
        }
        "orient" => {
            with!(|e, m, c, keep| either!(keep, e.orient_on_gpu(m, c, s), e.orient(m, c, s)))
        }
        "extract" => {
            let triangles = a.uints("triangles")?;
            with!(|e, m, c, _keep| wait!(e.extract(m, c, triangles, s)))
        }
        "deform" => {
            let (vertices, targets) = (a.uints("vertices")?, a.rows::<3>("targets")?);
            with!(|e, m, c, keep| either!(
                keep,
                e.deform_on_gpu(m, c, vertices, targets, s),
                e.deform(m, c, vertices, targets, s)
            ))
        }
        "separate" => with!(|e, m, c, keep| if keep {
            Got::Many(block_on(e.separate_on_gpu(m, c, s))?)
        } else {
            wait!(e.separate(m, c, s))
        }),
        "split" => {
            let (point, normal) = (a.place("point")?, a.place("normal")?);
            let (cap, material) = (a.flag("cap")?, a.count("cap_material")?);
            let open = a.set("cap", false);
            with!(|e, m, c, keep| {
                if cap {
                    bind::check_closed_or(m, "The mesh", &open)?;
                }
                let kept = if keep && !cap {
                    let own = (point.clone(), normal.clone(), s.clone());
                    block_on(e.split_on_gpu(m, c, own.0, own.1, own.2))?
                } else {
                    None
                };
                match kept {
                    Some(mut parts) => Got::Sides([parts.front(), parts.back()]),
                    None => {
                        let parts = block_on(e.split(m, c, point, normal, cap, material, s))?;
                        Got::from(sides(parts))
                    }
                }
            })
        }

        // Several meshes.
        "merge" => {
            let ready = ready(a.placed()?, false)?;
            Box::new(move |engines, checks, _keep| {
                let mut merger = Merger::new();
                for (mesh, place) in ready(checks)? {
                    merger.add(&mesh, &place)?;
                }
                Ok(wait!(engines.mesh.merge(merger, s)))
            })
        }
        "field_boolean" => {
            let (operation, sheets) = (a.text("operation")?, sheets_of(a)?);
            let (steps, open) = (a.count("resolution")?, a.flag("allow_open")?);
            let ready = pair(a.placed()?, false)?;
            Box::new(move |engines, checks, keep| {
                let pair = ready(checks)?;
                let sheets = openings(&pair, sheets.as_deref(), open)?.to_vec();
                let [(a, at), (b, bt)] = pair;
                let (at, bt, engine) = (at.to_vec(), bt.to_vec(), &engines.boolean);
                if !keep {
                    return Ok(wait!(
                        engine.field(operation, &a, at, &b, bt, steps, sheets)
                    ));
                }
                let found = engine.field_on_gpu(operation, &a, at, &b, bt, steps, sheets);
                Ok(Got::Arrays(
                    engines.mesh.field_surface(&block_on(found)?),
                    true,
                ))
            })
        }
        "collisions" => {
            let ready = pair(a.placed()?, false)?;
            Box::new(move |engines, checks, keep| {
                let [(a, at), (b, bt)] = ready(checks)?;
                let (at, bt, e) = (at.to_vec(), bt.to_vec(), &engines.mesh);
                Ok(maybe!(
                    keep,
                    e.collisions_on_gpu(&a, at.clone(), &b, bt.clone(), s.clone()),
                    block_on(e.collisions(&a, at, &b, bt, s))?
                ))
            })
        }
        "compare" => {
            let detail = a.count("detail")?;
            let ready = pair(a.placed()?, false)?;
            Box::new(move |engines, checks, _keep| {
                let [(a, at), (b, bt)] = ready(checks)?;
                let (at, bt) = (at.to_vec(), bt.to_vec());
                Ok(wait!(engines.mesh.compare(&a, at, &b, bt, detail, s)))
            })
        }

        // Knowledge about one mesh.
        "inspect" => {
            with!(|e, m, c, keep| either!(keep, e.inspect_on_gpu(m, c), e.inspect(m, c)))
        }
        "components" => with!(|e, m, c, _keep| wait!(e.components(m, c, s))),
        "segment" => {
            let angle = a.number("angle")?;
            with!(|e, m, c, _keep| wait!(e.segment(m, c, angle, s)))
        }
        "segment_from" => {
            let (triangles, labels) = (a.uints("triangles")?, a.uints("labels")?);
            let (angle, rest) = (a.number("angle")?, a.flag("rest")?);
            with!(|e, m, c, keep| {
                let (own, names) = (triangles.clone(), labels.clone());
                maybe!(
                    keep,
                    e.segment_from_on_gpu(m, c, own, names, angle, rest, s.clone()),
                    block_on(e.segment_from(m, c, triangles, labels, angle, rest, s))?
                )
            })
        }
        "curvature" => with!(|e, m, c, _keep| wait!(e.curvature(m, c, s))),
        "geodesic_distances" => {
            if a.flag("exact")? {
                return Err(cpu_only(&a.set("exact", true)).into());
            }
            let sources = a.uints("sources")?;
            with!(|e, m, c, _keep| wait!(e.geodesics(m, c, sources, s)))
        }
        "geodesic_path" => {
            if a.flag("exact")? {
                return Err(cpu_only(&a.set("exact", true)).into());
            }
            let (from, to) = (a.count("start")?, a.count("end")?);
            with!(|e, m, c, _keep| wait!(e.geodesic_path(m, c, from, to, s)))
        }
        "nearest_sources" => {
            let sources = a.uints("sources")?;
            let exact = |(name, value): &(String, Value)| {
                name == "exact" && !matches!(value, Value::Bool(false))
            };
            let mut s = s;
            if let Value::Object(fields) = &mut s {
                if fields.iter().any(exact) {
                    return Err(cpu_only(&a.set("exact", true)).into());
                }
                fields.retain(|(name, _)| name != "exact");
            }
            with!(|e, m, c, keep| either!(
                keep,
                e.nearest_sources_on_gpu(m, c, sources, s),
                e.nearest_sources(m, c, sources, s)
            ))
        }
        "sharp_edges" => {
            let angle = a.number("angle")?;
            with!(|e, m, c, _keep| wait!(e.sharp_edges(m, c, angle)))
        }
        "edges" => with!(|e, m, c, keep| either!(keep, e.edges_on_gpu(m), e.edges(m))),
        "triangle_neighbors" => with!(|e, m, c, keep| either!(
            keep,
            e.triangle_neighbors_on_gpu(m),
            e.triangle_neighbors(m)
        )),
        "vertex_neighbors" => {
            if a.flag("only")? {
                return Err(cpu_only(&a.set("only", true)).into());
            }
            let (rings, distance) = (a.count("rings")?, a.maybe_number("distance")?);
            let two = rings == 2 && distance.is_none() && is_empty(&s);
            with!(|e, m, c, keep| maybe!(
                keep && two,
                e.neighbors_on_gpu(m),
                block_on(e.neighbors(m, rings, distance, s))?
            ))
        }
        "open_edges" => with!(|e, m, c, _keep| wait!(e.open_edges(m))),
        "slice" => {
            let (points, normal) = (a.wide_rows::<3>("points")?, a.place("normal")?);
            with!(|e, m, c, _keep| wait!(e.slice(m, c, points, normal, s)))
        }
        "vertex_normals" => with!(|e, m, c, _keep| wait!(e.vertex_normals(m, c, s))),
        "face_normals" => with!(|e, m, c, _keep| wait!(e.face_normals(m, c))),
        "sample_surface" => {
            let (count, seed) = (a.count("count")?, a.count("seed")?);
            with!(|e, m, c, _keep| wait!(e.sample(m, c, count, seed, s)))
        }
        "ply" => with!(|e, m, c, keep| maybe!(
            keep,
            e.ply_on_gpu(m),
            match block_on(e.ply(m))? {
                Some(bytes) => bytes,
                None => m.write("ply")?,
            }
        )),

        // Questions about places.
        "raycast" => {
            let (rays, far) = (a.rays()?, a.number("max_distance")?);
            with!(|e, m, c, _keep| Got::Hits(e.raycast(m, c, &rays, far as f32)?))
        }
        "closest_points" => {
            let points = a.rows::<3>("points")?;
            with!(|e, m, c, _keep| Got::Nearest(block_on(e.closest(m, c, points))?))
        }
        "contains" => {
            let points = a.rows::<3>("points")?;
            with!(|e, m, c, _keep| Got::Inside(block_on(e.contains(m, c, points, s))?))
        }
        "signed_distances" => {
            let points = a.rows::<3>("points")?;
            with!(|e, m, c, _keep| wait!(e.signed_distances(m, c, points, s)))
        }
        "distance_field" => {
            let (size, sign) = (a.uints("size")?, a.text("sign")?);
            let own = a.maybe_number("padding")?;
            let open = a.set("signed", false);
            with!(|e, m, c, _keep| {
                if !matches!(sign.as_str(), "none" | "sheet") {
                    bind::check_closed_or(m, "The mesh", &open)?;
                }
                wait!(e.distance_field(m, c, size, padding(m, own), sign, s))
            })
        }
        "align" => {
            let (points, start) = (a.points("source")?, a.matrix("start")?);
            let (method, rounds) = (a.text("method")?, a.count("iterations")?);
            with!(|e, m, c, keep| either!(
                keep,
                e.align_on_gpu(m, c, points, method, start, rounds, s),
                e.align(m, c, points, method, start, rounds, s)
            ))
        }

        // Points and new shapes.
        "convex_hull" => {
            let points = a.any_points("points")?;
            free!(|e, keep| maybe!(
                keep,
                e.hull_on_gpu(points.clone(), s.clone()),
                block_on(e.convex_hull(points, s))?
            ))
        }
        "minkowski" => {
            let (first, second) = (a.points("first")?, a.points("second")?);
            let minus = a.flag("difference")?;
            free!(|e, keep| maybe!(
                keep,
                e.minkowski_on_gpu(first.clone(), second.clone(), minus, s.clone()),
                block_on(e.minkowski(first, second, minus, s))?
            ))
        }
        "level_set" => {
            let (values, size) = (a.doubles("values")?, a.uints("size")?);
            let (min, max) = (a.place("min")?, a.place("max")?);
            let level = a.number("level")?;
            free!(|e, _keep| wait!(e.level_set(values, size, min, max, level, s)))
        }
        "oriented_box" => {
            let (points, tight) = (a.points("points")?, a.flag("tight")?);
            free!(|e, keep| maybe!(
                keep,
                e.oriented_box_on_gpu(points.clone(), tight, s.clone()),
                block_on(e.oriented_box(points, tight, s))?
            ))
        }
        "sphere" => {
            let radius = a.number("radius")? as f32;
            let (segments, rings) = (a.count("segments")?, a.count("rings")?);
            free!(|e, _keep| wait!(e.sphere(radius, segments, rings)))
        }
        "point_neighbors" => {
            let (points, queries) = (a.points("points")?, a.points("queries")?);
            let (count, distance) = (a.count("count")?, a.maybe_number("distance")?);
            if distance.is_some() && points != queries {
                return Err(
                    cpu_only("distance with queries that are not the points themselves").into(),
                );
            }
            free!(|e, _keep| match distance {
                Some(distance) => wait!(e.points_within(points, distance)),
                None => wait!(e.point_neighbors(points, queries, count)),
            })
        }
        "estimate_normals" => {
            let (points, place) = (a.points("points")?, a.floats("place")?);
            let (count, towards) = (a.count("neighbors")?, a.flag("towards")?);
            free!(|e, _keep| wait!(e.estimate_normals(points, count, place, towards, s)))
        }
        "downsample" => {
            let (points, size) = (a.points("points")?, a.number("size")?);
            free!(|e, keep| either!(
                keep,
                e.downsample_on_gpu(points, size, s),
                e.downsample(points, size, s)
            ))
        }
        "unique_points" => {
            let points = a.points("points")?;
            free!(|e, keep| either!(
                keep,
                e.unique_points_on_gpu(points, s),
                e.unique_points(points, s)
            ))
        }
        "outliers" => {
            let (points, count) = (a.points("points")?, a.count("neighbors")?);
            let (distance, deviations) = (a.maybe_number("distance")?, a.number("deviations")?);
            free!(|e, keep| if keep && distance.is_none() {
                wait!(e.outliers_on_gpu(points, count, deviations, s))
            } else {
                wait!(e.outliers(points, count, distance, deviations, s))
            })
        }
        _ => return Err(cpu_only(name).into()),
    })
}

/// How many edges away each neighbour is, as the CPU says it: the engine
/// leaves the first ring of each vertex apart.
pub fn hops(offsets: &[u32], vertices: &[u32], ring: &[u32], sizes: &[u32]) -> Vec<u32> {
    let mut hops = vec![2; vertices.len()];
    let mut at = 0;
    for (row, &size) in offsets.windows(2).zip(sizes) {
        let mut next = ring[at..at + size as usize].to_vec();
        at += size as usize;
        next.sort_unstable();
        for i in row[0] as usize..row[1] as usize {
            if next.binary_search(&vertices[i]).is_ok() {
                hops[i] = 1;
            }
        }
    }
    hops
}

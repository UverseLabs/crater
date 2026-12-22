//! Wave-16 "geom" runner for Crater (io-construction-triangulation branch; same protocol as
//! benchmarks/results/2026-11-17-windows-w16-coverage/geom/scripts/crater/cr_w16g.rs).
//! Benchmark-only, CPU lane only: construction, interchange, triangulation,
//! f64 geometry and reconstruction have no GPU path in Crater
//! (FEATURE_OPERATION_INVENTORY rows 4, 21, 25, 34, 43): gpu-only / gpu-cpu n/a.
//!
//!   cr_w16g OP INPUT COPIES SAMPLES [PARAM ...]
//!
//! Interchange (medium: files on the local NVMe disk, same for every library;
//! read = std::fs::read + import_mesh, write = export_mesh + std::fs::write,
//! both inside the clock):
//!   write-{obj,stl-bin,stl-ascii,ply-bin,ply-ascii,native} SFP OUTFILE
//!   read-{obj,stl-bin,stl-ascii,ply-bin,ply-ascii,native}  FILE [soup|weld (STL, weld)]
//!   prep-io SFP OUTPREFIX   (untimed: writes OUTPREFIX.{obj,stl,ascii.stl,ply,ascii.ply,bcmesh})
//! Construction (INPUT = small|medium|huge|giant):
//!   make-sphere | make-cylinder | make-torus | make-plane | make-cone [plain|attrs (plain)]
//! Triangulation: cdt-polygon PH64, delaunay-points PH64, refine-polygon PH64 [min angle (20)]
//! f64 geometry:  ngon-soup NG64
//! Reconstruction: reconstruct PN32 RES [prepared|oneshot (prepared)]
//!   prep-oriented SFP OUT.pn32 (untimed: vertices + area-weighted vertex normals)
//!
//! Timing: first timed call = one_hit_ms; then >= 3 warm calls and 500 ms; then
//! up to SAMPLES calls (W16_MAX_MS stops once >= 5 samples exist). Results are
//! held until the clock stops. W16_DUMP=path writes the last result (SFP1 mesh).
use crater::Vec3;
use crater::generators::{
    ConeOptions, CylinderOptions, GeneratorAttributes, PlaneOptions, TorusOptions, cone, cylinder,
    plane, torus,
};
use crater::geometry64::{Geometry64Limits, PolygonSoup64, PolygonTriangulation3dOptions};
use crater::mesh_io::{
    MeshExportOptions, MeshFileFormat, MeshImportOptions, MeshIoLimits, StlVertexPolicy,
    export_mesh, import_mesh,
};
use crater::pointcloud_reconstruction::{
    OrientedPoint, PointCloudReconstructionLimits, PointCloudReconstructionOptions,
    PreparedOrientedPointCloud, reconstruct_oriented_point_cloud,
};
use crater::triangulation::{
    DelaunayPointSetOptions, PlanarPolygon, PlanarRefinementOptions, PlanarTriangulationOptions,
    refine_planar_polygon_with_options, triangulate_delaunay_points_with_options,
    triangulate_planar_polygon_with_options,
};
use crater::{Mesh, MeshAttributes, primitives};
use std::error::Error;
use std::hint::black_box;
use std::time::{Duration, Instant};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

type R<T> = Result<T, Box<dyn Error>>;
const THREADS: usize = 16;

fn u32at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

fn read_sfp(path: &str) -> R<(Vec<[f32; 3]>, Vec<[u32; 3]>)> {
    let b = std::fs::read(path)?;
    if b.len() < 20 || &b[..4] != b"SFP1" {
        return Err("not SFP1".into());
    }
    let (nv, nf) = (u32at(&b, 4) as usize, u32at(&b, 8) as usize);
    if b.len() != 20 + 12 * (nv + nf) {
        return Err("SFP1 length".into());
    }
    let f = |o| f32::from_bits(u32at(&b, o));
    let pos = (0..nv).map(|v| [f(20 + 12 * v), f(24 + 12 * v), f(28 + 12 * v)]).collect();
    let base = 20 + 12 * nv;
    let tri = (0..nf)
        .map(|t| [u32at(&b, base + 12 * t), u32at(&b, base + 12 * t + 4), u32at(&b, base + 12 * t + 8)])
        .collect();
    Ok((pos, tri))
}

fn sfp_bytes(pos: &[[f32; 3]], tri: &[[u32; 3]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(20 + 12 * (pos.len() + tri.len()));
    out.extend(b"SFP1");
    for w in [pos.len() as u32, tri.len() as u32, 0, 0] {
        out.extend(w.to_le_bytes());
    }
    for p in pos {
        for c in p {
            out.extend(c.to_le_bytes());
        }
    }
    for t in tri {
        for i in t {
            out.extend(i.to_le_bytes());
        }
    }
    out
}

/// (positions, rings) of a PH64 file (rings = consecutive vertex ranges).
fn read_ph64(path: &str) -> R<(Vec<[f64; 2]>, Vec<usize>)> {
    let b = std::fs::read(path)?;
    if &b[..4] != b"PH64" {
        return Err("not PH64".into());
    }
    let (nv, nr) = (u32at(&b, 4) as usize, u32at(&b, 8) as usize);
    let rings: Vec<usize> = (0..nr).map(|r| u32at(&b, 12 + 4 * r) as usize).collect();
    let base = 12 + 4 * nr;
    if b.len() != base + 16 * nv {
        return Err("PH64 length".into());
    }
    let d = |o: usize| f64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let xy = (0..nv).map(|v| [d(base + 16 * v), d(base + 16 * v + 8)]).collect();
    Ok((xy, rings))
}

fn read_ng64(path: &str) -> R<(Vec<[f64; 3]>, usize, usize)> {
    let b = std::fs::read(path)?;
    if &b[..4] != b"NG64" {
        return Err("not NG64".into());
    }
    let (nv, nf, k) = (u32at(&b, 4) as usize, u32at(&b, 8) as usize, u32at(&b, 12) as usize);
    if b.len() != 16 + 24 * nv || nv != nf * k {
        return Err("NG64 length".into());
    }
    let d = |o: usize| f64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let xyz = (0..nv).map(|v| [d(16 + 24 * v), d(24 + 24 * v), d(32 + 24 * v)]).collect();
    Ok((xyz, nf, k))
}

fn quantile(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[((s.len() as f64 * q).ceil() as usize).saturating_sub(1)]
}

struct Timing {
    one_hit: f64,
    warmups: usize,
    samples: Vec<f64>,
}

fn measure<T, F: FnMut() -> R<T>>(samples: usize, mut f: F) -> R<(Timing, T)> {
    let budget = std::env::var("W16_MAX_MS").ok().map(|v| v.parse::<f64>().unwrap());
    let t = Instant::now();
    let mut last = f()?;
    let one_hit = t.elapsed().as_secs_f64() * 1e3;
    let warm = Instant::now();
    let mut warmups = 0;
    while warmups < 3 || warm.elapsed() < Duration::from_millis(500) {
        drop(last);
        let t = Instant::now();
        last = f()?;
        black_box(&last);
        let _ = t.elapsed();
        warmups += 1;
    }
    let mut times = Vec::with_capacity(samples);
    let sampling = Instant::now();
    for _ in 0..samples {
        if budget.is_some_and(|ms| times.len() >= 5 && sampling.elapsed().as_secs_f64() * 1e3 > ms) {
            break;
        }
        drop(last);
        let t = Instant::now();
        last = f()?;
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    Ok((Timing { one_hit, warmups, samples: times }, last))
}

fn emit(op: &str, input: &str, params: &str, t: &Timing, output: &str) {
    let n = t.samples.len();
    let tail = if n >= 500 {
        format!("\"p99_ms\":{},\"tail\":\"p99\"", quantile(&t.samples, 0.99))
    } else {
        format!("\"p99_ms\":null,\"tail\":\"max\"")
    };
    println!(
        "{{\"library\":\"crater\",\"version\":\"crater-mesh gpu-w16/io-construction-triangulation\",\"lane\":\"cpu-only\",\"op\":\"{op}\",\"input\":\"{}\",\"copies\":1,\"params\":{{{params}}},\"threads\":{THREADS},\"one_hit_ms\":{},\"warmups\":{},\"n\":{n},\"median_ms\":{},\"p95_ms\":{},{tail},\"max_ms\":{},\"samples_ms\":{:?},\"output\":{{{output}}}}}",
        input.replace('\\', "/"),
        t.one_hit,
        t.warmups,
        quantile(&t.samples, 0.5),
        quantile(&t.samples, 0.95),
        quantile(&t.samples, 1.0),
        t.samples
    );
}

/// Counts, area, signed volume and a coordinate checksum of a triangle mesh (after the clock).
fn mesh_stats(pos: &[[f32; 3]], tri: &[[u32; 3]]) -> String {
    let (mut area, mut vol, mut sum) = (0.0f64, 0.0f64, 0.0f64);
    for t in tri {
        let p = t.map(|i| pos[i as usize].map(f64::from));
        let u = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
        let v = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
        let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        area += 0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        vol += (p[0][0] * (p[1][1] * p[2][2] - p[1][2] * p[2][1])
            + p[0][1] * (p[1][2] * p[2][0] - p[1][0] * p[2][2])
            + p[0][2] * (p[1][0] * p[2][1] - p[1][1] * p[2][0]))
            / 6.0;
    }
    for p in pos {
        sum += f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2]);
    }
    format!(
        "\"vertices\":{},\"triangles\":{},\"area\":{area},\"signed_volume\":{vol},\"coord_sum\":{sum}",
        pos.len(),
        tri.len()
    )
}

fn dump(pos: &[[f32; 3]], tri: &[[u32; 3]]) -> R<()> {
    if let Ok(path) = std::env::var("W16_DUMP") {
        if !path.is_empty() {
            std::fs::write(path, sfp_bytes(pos, tri))?;
        }
    }
    Ok(())
}

fn io_limits() -> MeshIoLimits {
    // Raised for trusted benchmark inputs (Giant ASCII STL is ~0.7 GB > the 512 MiB default).
    MeshIoLimits {
        max_input_bytes: 2 << 30,
        max_output_bytes: 2 << 30,
        max_working_bytes: 8 << 30,
        ..MeshIoLimits::default()
    }
}

fn format_of(name: &str) -> R<MeshFileFormat> {
    Ok(match name {
        "obj" => MeshFileFormat::Obj,
        "stl-bin" => MeshFileFormat::StlBinary,
        "stl-ascii" => MeshFileFormat::StlAscii,
        "ply-bin" => MeshFileFormat::PlyBinaryLittleEndian,
        "ply-ascii" => MeshFileFormat::PlyAscii,
        "native" => MeshFileFormat::CraterBinary,
        _ => return Err(format!("unknown format {name}").into()),
    })
}

/// Construction parameters per size; triangle counts equal the fixtures'
/// (960 / 30,400 / 523,264 / 2,651,904) except where noted.
fn size_index(size: &str) -> R<usize> {
    Ok(match size {
        "small" => 0,
        "medium" => 1,
        "huge" => 2,
        "giant" => 3,
        _ => return Err("size must be small|medium|huge|giant".into()),
    })
}
const SPHERE: [(u32, u32); 4] = [(32, 16), (160, 96), (512, 512), (1152, 1152)]; // (segments, rings)
const CYLINDER: [u32; 4] = [240, 7600, 130816, 662976]; // radial segments, 1 height segment, fan caps: 4s triangles
const GRID: [(u32, u32); 4] = [(32, 15), (160, 95), (512, 511), (1152, 1151)]; // torus (major, minor) / plane (x, z): 2ab triangles
const CONE: [u32; 4] = [480, 15200, 261632, 1325952]; // radial segments, fan base: 2s triangles

fn run() -> R<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 4 {
        return Err("usage: cr_w16g OP INPUT COPIES SAMPLES [PARAM ...]".into());
    }
    let (op, input) = (a[0].as_str(), a[1].as_str());
    let copies: usize = a[2].parse()?;
    if copies != 1 {
        return Err("COPIES must be 1 in this campaign".into());
    }
    let samples: usize = a[3].parse()?;
    let p = |i: usize| a.get(4 + i).map(String::as_str);
    rayon::ThreadPoolBuilder::new().num_threads(THREADS).build_global()?;

    if op == "prep-io" {
        let (pos, tri) = read_sfp(input)?;
        let mesh = Mesh::new(pos, tri)?;
        let prefix = p(0).ok_or("OUTPREFIX")?;
        for (fmt, ext) in [
            ("obj", "obj"),
            ("stl-bin", "stl"),
            ("stl-ascii", "ascii.stl"),
            ("ply-bin", "ply"),
            ("ply-ascii", "ascii.ply"),
            ("native", "bcmesh"),
        ] {
            let e = export_mesh(&mesh, format_of(fmt)?, MeshExportOptions { limits: io_limits() })?;
            std::fs::write(format!("{prefix}.{ext}"), &e.bytes)?;
            eprintln!("{prefix}.{ext} {} bytes", e.bytes.len());
        }
        return Ok(());
    }
    if op == "prep-oriented" {
        let (pos, tri) = read_sfp(input)?;
        let mut n = vec![[0.0f64; 3]; pos.len()];
        for t in &tri {
            let q = t.map(|i| pos[i as usize].map(f64::from));
            let u = [q[1][0] - q[0][0], q[1][1] - q[0][1], q[1][2] - q[0][2]];
            let v = [q[2][0] - q[0][0], q[2][1] - q[0][1], q[2][2] - q[0][2]];
            let c = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            for &i in t {
                for k in 0..3 {
                    n[i as usize][k] += c[k];
                }
            }
        }
        let mut out = Vec::new();
        out.extend(b"PN32");
        out.extend((pos.len() as u32).to_le_bytes());
        for q in &pos {
            for c in q {
                out.extend(c.to_le_bytes());
            }
        }
        for v in &n {
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            for c in v {
                out.extend(((c / l) as f32).to_le_bytes());
            }
        }
        std::fs::write(p(0).ok_or("OUT")?, out)?;
        return Ok(());
    }

    if let Some(fmt) = op.strip_prefix("write-") {
        let format = format_of(fmt)?;
        let (pos, tri) = read_sfp(input)?;
        let mesh = Mesh::new(pos, tri)?;
        let out = p(0).ok_or("OUTFILE")?.to_string();
        let options = MeshExportOptions { limits: io_limits() };
        let mem = out == "mem";
        let (t, bytes) = measure(samples, || {
            let e = export_mesh(&mesh, format, options)?;
            if !mem {
                std::fs::write(&out, &e.bytes)?;
            }
            Ok(e.bytes.len())
        })?;
        let medium = if mem { "memory (Vec<u8>, no file)" } else { "file" };
        let params = format!("\"format\":\"{fmt}\",\"medium\":\"{medium}\",\"out\":\"{}\"", out.replace('\\', "/"));
        emit(op, input, &params, &t, &format!("\"bytes\":{bytes},{}", mesh_stats(mesh.vertices(), mesh.triangles())));
        return Ok(());
    }
    if let Some(fmt) = op.strip_prefix("read-") {
        let format = format_of(fmt)?;
        let policy = p(0).filter(|x| *x != "mem").unwrap_or("weld");
        let mut options = MeshImportOptions { limits: io_limits(), ..MeshImportOptions::default() };
        if fmt.starts_with("stl") {
            options.stl_vertices =
                if policy == "soup" { StlVertexPolicy::TriangleSoup } else { StlVertexPolicy::WeldExact };
        }
        let path = input.to_string();
        let mem = a.iter().skip(4).any(|x| x == "mem");
        let preloaded = if mem { std::fs::read(&path)? } else { Vec::new() };
        let (t, last) = measure(samples, || {
            if mem {
                return Ok(import_mesh(&preloaded, Some(format), options)?);
            }
            let bytes = std::fs::read(&path)?;
            Ok(import_mesh(&bytes, Some(format), options)?)
        })?;
        let medium = if mem { "memory (bytes read before the clock)" } else { "file" };
        let params = if fmt.starts_with("stl") {
            format!("\"format\":\"{fmt}\",\"medium\":\"{medium}\",\"stl_vertices\":\"{policy}\"")
        } else {
            format!("\"format\":\"{fmt}\",\"medium\":\"{medium}\"")
        };
        let m = &last.mesh;
        dump(m.vertices(), m.triangles())?;
        emit(op, input, &params, &t, &mesh_stats(m.vertices(), m.triangles()));
        return Ok(());
    }
    if let Some(shape) = op.strip_prefix("make-") {
        let i = size_index(input)?;
        let variant = p(0).unwrap_or("plain");
        let attributes = if variant == "attrs" {
            GeneratorAttributes::default()
        } else {
            GeneratorAttributes { normals: false, tex_coords_0: false, material: None }
        };
        let (params, (t, mesh)) = match shape {
            "sphere" => {
                let (s, r) = SPHERE[i];
                (
                    format!("\"call\":\"primitives::uv_sphere(1, {s}, {r})\",\"variant\":\"positions only\""),
                    measure(samples, || Ok(primitives::uv_sphere(1.0, s, r)?))?,
                )
            }
            "cylinder" => {
                let s = CYLINDER[i];
                let o = CylinderOptions { radius: 1.0, height: 2.0, radial_segments: s, height_segments: 1, attributes, ..Default::default() };
                (
                    format!("\"call\":\"generators::cylinder\",\"radial_segments\":{s},\"height_segments\":1,\"variant\":\"{variant}\""),
                    measure(samples, || Ok(cylinder(o)?))?,
                )
            }
            "torus" => {
                let (ma, mi) = GRID[i];
                let o = TorusOptions { major_radius: 1.0, minor_radius: 0.25, major_segments: ma, minor_segments: mi, attributes };
                (
                    format!("\"call\":\"generators::torus\",\"major_segments\":{ma},\"minor_segments\":{mi},\"variant\":\"{variant}\""),
                    measure(samples, || Ok(torus(o)?))?,
                )
            }
            "plane" => {
                let (x, z) = GRID[i];
                let o = PlaneOptions { width: 2.0, depth: 2.0, x_segments: x, z_segments: z, attributes };
                (
                    format!("\"call\":\"generators::plane\",\"x_segments\":{x},\"z_segments\":{z},\"variant\":\"{variant}\""),
                    measure(samples, || Ok(plane(o)?))?,
                )
            }
            "cone" => {
                let s = CONE[i];
                let o = ConeOptions { bottom_radius: 1.0, top_radius: 0.0, height: 2.0, radial_segments: s, height_segments: 1, attributes, ..Default::default() };
                (
                    format!("\"call\":\"generators::cone\",\"radial_segments\":{s},\"height_segments\":1,\"variant\":\"{variant}\""),
                    measure(samples, || Ok(cone(o)?))?,
                )
            }
            _ => return Err(format!("unknown shape {shape}").into()),
        };
        dump(mesh.vertices(), mesh.triangles())?;
        emit(op, input, &params, &t, &mesh_stats(mesh.vertices(), mesh.triangles()));
        return Ok(());
    }
    match op {
        "cdt-polygon" | "refine-polygon" => {
            let (xy, rings) = read_ph64(input)?;
            let mut start = 0u32;
            let mut ring_ids = Vec::new();
            for &len in &rings {
                ring_ids.push((start..start + len as u32).collect::<Vec<u32>>());
                start += len as u32;
            }
            let outer = ring_ids.remove(0);
            let polygon = PlanarPolygon { vertices: xy, outer, holes: ring_ids, constraints: Vec::new() };
            let big = usize::MAX / 4;
            let limits = PlanarTriangulationOptions {
                max_vertices: big,
                max_holes: big,
                max_segments: big,
                max_output_triangles: big,
                max_segment_pair_tests: big,
                max_hole_pair_tests: big,
                max_point_in_ring_edge_tests: big,
            };
            if op == "cdt-polygon" {
                let (t, r) = measure(samples, || Ok(triangulate_planar_polygon_with_options(&polygon, &limits)?))?;
                let d = &r.diagnostics;
                let out = format!(
                    "\"vertices\":{},\"triangles\":{},\"area\":{},\"domain_area\":{},\"boundary_edges\":{},\"non_manifold_edges\":{},\"orientation_conflicts\":{},\"degenerate_triangles\":{},\"preserved_constraint_edges\":{},\"required_constraint_edges\":{}",
                    r.vertices.len(), r.triangles.len(), d.triangulated_area, d.domain_area, d.boundary_edges,
                    d.non_manifold_edges, d.orientation_conflicts, d.degenerate_triangles,
                    d.preserved_constraint_edges, d.required_constraint_edges
                );
                emit(op, input, "\"limits\":\"raised (trusted input)\",\"output\":\"compact vertices + CCW triangles + provenance + diagnostics\"", &t, &out);
            } else {
                let angle: f64 = p(0).map(|x| x.parse()).transpose()?.unwrap_or(20.0);
                let options = PlanarRefinementOptions {
                    validation: limits,
                    min_angle_degrees: angle,
                    max_additional_vertices: 50_000_000,
                    max_output_triangles: 100_000_000,
                    max_workspace_bytes: 16 << 30,
                    max_encroachment_tests: 1 << 40,
                    ..PlanarRefinementOptions::default()
                };
                let (t, r) = measure(samples, || Ok(refine_planar_polygon_with_options(&polygon, &options)?))?;
                let out = format!("\"vertices\":{},\"triangles\":{}", r.vertices.len(), r.triangles.len());
                emit(op, input, &format!("\"min_angle_degrees\":{angle}"), &t, &out);
            }
        }
        "delaunay-points" => {
            let (xy, _) = read_ph64(input)?;
            let options = DelaunayPointSetOptions {
                max_input_points: usize::MAX / 4,
                max_output_triangles: usize::MAX / 4,
                max_workspace_bytes: 16 << 30,
                ..DelaunayPointSetOptions::default()
            };
            let (t, r) = measure(samples, || Ok(triangulate_delaunay_points_with_options(&xy, &options)?))?;
            let mut area = 0.0;
            for tr in &r.triangles {
                let q = tr.map(|i| r.vertices[i as usize]);
                area += 0.5 * ((q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[1][1] - q[0][1]) * (q[2][0] - q[0][0]));
            }
            let out = format!(
                "\"vertices\":{},\"triangles\":{},\"area\":{area},\"convex_hull_edges\":{}",
                r.vertices.len(), r.triangles.len(), r.diagnostics.convex_hull_edges
            );
            emit(op, input, "\"algorithm\":\"StableBulk (default)\",\"limits\":\"raised (trusted input)\"", &t, &out);
        }
        "ngon-soup" => {
            let (xyz, nf, k) = read_ng64(input)?;
            let offsets: Vec<u32> = (0..=nf).map(|f| (f * k) as u32).collect();
            let corners: Vec<u32> = (0..(nf * k) as u32).collect();
            let big = usize::MAX / 4;
            let limits = Geometry64Limits {
                max_vertices: big,
                max_faces: big,
                max_face_corners: big,
                max_output_triangles: big,
                max_polygon_pair_tests: big,
                max_workspace_bytes: 16 << 30,
                ..Geometry64Limits::default()
            };
            // Input container (validated soup) built before the clock, as Trueform's polygons view.
            let soup = PolygonSoup64::new(xyz, offsets, corners, MeshAttributes::default(), None, limits)?;
            let options = PolygonTriangulation3dOptions { limits, ..PolygonTriangulation3dOptions::default() };
            let (t, r) = measure(samples, || Ok(soup.triangulate(options)?))?;
            let pos = r.mesh.positions();
            let mut area = 0.0;
            for tr in r.mesh.triangles() {
                let q = tr.map(|i| pos[i as usize]);
                let u = [q[1][0] - q[0][0], q[1][1] - q[0][1], q[1][2] - q[0][2]];
                let v = [q[2][0] - q[0][0], q[2][1] - q[0][1], q[2][2] - q[0][2]];
                let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
                area += 0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            }
            let out = format!("\"vertices\":{},\"triangles\":{},\"area\":{area}", pos.len(), r.mesh.triangle_count());
            emit(op, input, "\"algorithm\":\"ConstrainedDelaunay (default)\",\"limits\":\"raised (trusted input)\"", &t, &out);
        }
        "reconstruct" => {
            let b = std::fs::read(input)?;
            if &b[..4] != b"PN32" {
                return Err("not PN32".into());
            }
            let n = u32at(&b, 4) as usize;
            let f = |o: usize| f32::from_bits(u32at(&b, o));
            let points: Vec<OrientedPoint> = (0..n)
                .map(|i| {
                    let q = 8 + 12 * i;
                    let m = 8 + 12 * n + 12 * i;
                    OrientedPoint::new(Vec3::new(f(q), f(q + 4), f(q + 8)), Vec3::new(f(m), f(m + 4), f(m + 8)))
                })
                .collect();
            let res: u32 = p(0).ok_or("RES")?.parse()?;
            let mode = p(1).unwrap_or("prepared");
            let options = PointCloudReconstructionOptions {
                resolution: [res; 3],
                limits: PointCloudReconstructionLimits::default(),
                ..PointCloudReconstructionOptions::default()
            };
            let (t, r) = if mode == "oneshot" {
                measure(samples, || Ok(reconstruct_oriented_point_cloud(&points, options)?))?
            } else {
                let prepared = PreparedOrientedPointCloud::new(&points, options)?;
                measure(samples, || Ok(prepared.reconstruct(options)?))?
            };
            let m = &r.mesh;
            dump(m.vertices(), m.triangles())?;
            let rep = &r.report;
            let out = format!(
                "{},\"grid_step\":{:?},\"boundary_edges\":{},\"non_manifold_edges\":{},\"orientation_conflicts\":{},\"source_rms_residual\":{},\"source_max_residual\":{}",
                mesh_stats(m.vertices(), m.triangles()),
                rep.grid_step,
                r.topology.boundary_edges,
                r.topology.non_manifold_edges,
                r.topology.orientation_conflicts,
                rep.fidelity.source_root_mean_square_residual,
                rep.fidelity.source_maximum_absolute_residual
            );
            emit(op, input, &format!("\"resolution\":{res},\"mode\":\"{mode}\",\"neighbor_count\":12,\"falloff\":0.15,\"padding_cells\":2.5"), &t, &out);
        }
        _ => return Err(format!("unknown OP {op}").into()),
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("cr_w16g: {e}");
        std::process::exit(1);
    }
}

//! Wave 16 CPU development harness: CPU-only timing and output hashes.
//!
//! `w16-cpu-dev OP SCALE N`, SCALE = small | medium | huge | giant (the
//! deformed spheres of the GPU screens). OP:
//! - `dist`, `dist-prov`: unsigned distance map (`DIM`³ grid, default 64),
//!   without and with closest-triangle provenance;
//! - `icp`, `icp3`: point-to-plane ICP onto the ellipsoid, 50 and 3
//!   iterations (`SAMPLES` sampled points, default 4,096);
//! - `rigid`, `rigid3`: point-to-surface rigid ICP, 50 and 3 iterations;
//! - `finite`: point validation of the Giant vertex set;
//! - `slice`, `slice-prepared`: z = 0.125 slice, cold and prepared.
//!
//! Prints min, median and p95 of N calls (ms) and a hash of the last result,
//! so builds and pool sizes (`THREADS`, default 16) can be compared bit for
//! bit.
use std::{hint::black_box, time::Instant};

use crater::distance_map::{
    DistanceMapDomain, DistanceMapLimits, DistanceMapProvenance, DistanceMapRequest, DistanceMapSign,
    PreparedDistanceMesh,
};
use crater::registration::{
    PointToPlaneIcpOptions, PreparedRegistrationSurface, RigidIcpOptions,
    register_points_point_to_plane_prepared, register_points_to_prepared_surface,
};
use crater::{PreparedPlaneSlicer, SliceOptions, SlicePlane, slice_plane};
use crater::{Mat4, Mesh, MeshAttributes, Quat, Vec3, primitives};
use sha2::{Digest, Sha256};

fn ellipsoid(segments: u32, rings: u32) -> Mesh {
    let mesh = primitives::deformed_sphere(1.0, segments, rings).unwrap();
    let axes = Vec3::new(1.4, 0.75, 1.1);
    let vertices: Vec<[f32; 3]> = mesh.vertices().iter().map(|&p| (Vec3::from(p) * axes).to_array()).collect();
    let normals = vertices.iter().map(|&p| (Vec3::from(p) / (axes * axes)).normalize().to_array()).collect();
    Mesh::new_with_attributes(
        vertices,
        mesh.triangles().to_vec(),
        MeshAttributes { normals: Some(normals), ..MeshAttributes::default() },
        None,
    )
    .unwrap()
}

fn report(op: &str, scale: &str, mut times: Vec<f64>, hash: String) {
    times.sort_by(f64::total_cmp);
    let q = |q: f64| times[((times.len() as f64 * q).ceil() as usize).saturating_sub(1)];
    println!(
        "{op} {scale} threads={} n={} min={:.4} median={:.4} p95={:.4} hash={}",
        rayon::current_num_threads(),
        times.len(),
        times[0],
        q(0.5),
        q(0.95),
        &hash[..16]
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (op, scale, n) = (args[0].as_str(), args[1].as_str(), args[2].parse::<usize>().unwrap());
    let threads: usize = std::env::var("THREADS").map_or(16, |v| v.parse().unwrap());
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().unwrap();
    let (segments, rings) = match scale {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => panic!("scale"),
    };
    let dim: u32 = std::env::var("DIM").map_or(64, |v| v.parse().unwrap());
    match op {
        "dist" | "dist-prov" => {
            let mesh = primitives::deformed_sphere(1.0, segments, rings).unwrap();
            let b = mesh.bounds();
            let diagonal = (b.max - b.min).as_dvec3().length();
            let request = DistanceMapRequest {
                domain: DistanceMapDomain::MeshBounds { padding: 0.1 * diagonal },
                dimensions: [dim; 3],
                sign: DistanceMapSign::Unsigned,
                provenance: if op == "dist-prov" {
                    DistanceMapProvenance::ClosestTriangle
                } else {
                    DistanceMapProvenance::Omit
                },
                limits: DistanceMapLimits { max_work: u64::MAX, max_workspace_bytes: u64::MAX, ..Default::default() },
                ..Default::default()
            };
            let t = Instant::now();
            let prepared = PreparedDistanceMesh::new(&mesh).unwrap();
            eprintln!("prepare {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
            let mut times = Vec::new();
            let mut hash = String::new();
            for i in 0..n + 1 {
                let t = Instant::now();
                let map = prepared.distance_map(request).unwrap();
                let e = t.elapsed().as_secs_f64() * 1e3;
                if i > 0 {
                    times.push(e);
                }
                if i == 0 {
                    let mut h = Sha256::new();
                    for v in &map.values {
                        h.update(v.to_bits().to_le_bytes());
                    }
                    if let Some(p) = &map.closest_triangles {
                        for v in p {
                            h.update(v.to_le_bytes());
                        }
                    }
                    hash = format!("{:x}", h.finalize());
                }
                black_box(&map);
            }
            report(op, scale, times, hash);
        }
        "icp" | "icp3" => {
            let target = ellipsoid(segments, rings);
            let moved = Mat4::from_rotation_translation(
                Quat::from_axis_angle(Vec3::new(0.3, 1.0, 0.2).normalize(), 6f32.to_radians()),
                Vec3::new(0.04, -0.03, 0.02),
            );
            let source: Vec<Vec3> =
                target.vertices().iter().map(|&p| moved.transform_point3(Vec3::from(p))).collect();
            let options = PointToPlaneIcpOptions {
                rigid: RigidIcpOptions {
                    maximum_samples: Some(std::env::var("SAMPLES").map_or(4096, |v| v.parse().unwrap())),
                    maximum_iterations: if op == "icp3" { 3 } else { 50 },
                    ..Default::default()
                },
                ..Default::default()
            };
            let t = Instant::now();
            let surface = PreparedRegistrationSurface::new(&target).unwrap();
            eprintln!("prepare {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
            let mut times = Vec::new();
            let mut hash = String::new();
            for i in 0..n + 2 {
                let t = Instant::now();
                let result = register_points_point_to_plane_prepared(&source, &surface, options).unwrap();
                let e = t.elapsed().as_secs_f64() * 1e3;
                if i > 1 {
                    times.push(e);
                }
                if i == 0 {
                    hash = format!("{:x}", Sha256::digest(format!("{result:?}").as_bytes()));
                    eprintln!("iterations {} {:?}", result.iterations.len(), result.termination);
                }
                black_box(&result);
            }
            report(op, scale, times, hash);
        }
        "rigid" | "rigid3" => {
            let target = primitives::deformed_sphere(1.0, segments, rings).unwrap();
            let moved = Mat4::from_rotation_translation(
                Quat::from_axis_angle(Vec3::new(0.3, 1.0, 0.2).normalize(), 6f32.to_radians()),
                Vec3::new(0.04, -0.03, 0.02),
            );
            let source: Vec<Vec3> =
                target.vertices().iter().map(|&p| moved.transform_point3(Vec3::from(p))).collect();
            let options = RigidIcpOptions {
                maximum_samples: Some(std::env::var("SAMPLES").map_or(4096, |v| v.parse().unwrap())),
                maximum_iterations: if op == "rigid3" { 3 } else { 50 },
                ..Default::default()
            };
            let surface = PreparedRegistrationSurface::new(&target).unwrap();
            let mut times = Vec::new();
            let mut hash = String::new();
            for i in 0..n + 2 {
                let t = Instant::now();
                let result = register_points_to_prepared_surface(&source, &surface, options).unwrap();
                let e = t.elapsed().as_secs_f64() * 1e3;
                if i > 1 {
                    times.push(e);
                }
                if i == 0 {
                    hash = format!("{:x}", Sha256::digest(format!("{result:?}").as_bytes()));
                    eprintln!("iterations {} {:?}", result.report.iterations.len(), result.report.termination);
                }
                black_box(&result);
            }
            report(op, scale, times, hash);
        }
        "finite" => {
            let target = ellipsoid(segments, rings);
            let source: Vec<Vec3> = target.vertices().iter().map(|&p| Vec3::from(p)).collect();
            let mut times = Vec::new();
            for _ in 0..n {
                let t = Instant::now();
                let ok = black_box(&source).iter().all(|p| p.is_finite());
                times.push(t.elapsed().as_secs_f64() * 1e3);
                black_box(ok);
            }
            report(op, scale, times, "0000000000000000".into());
        }
        "slice" | "slice-prepared" => {
            let mesh = primitives::deformed_sphere(1.0, segments, rings).unwrap();
            let options = SliceOptions::default();
            let mut prepared = PreparedPlaneSlicer::new(&mesh);
            let mut times = Vec::new();
            let mut hash = String::new();
            let levels = [0.125, 0.3, -0.5, 0.7, 0.0];
            for i in 0..n + 3 {
                let plane = SlicePlane::from_point_normal([0.0, 0.0, levels[i % levels.len()]], [0.0, 0.0, 1.0]).unwrap();
                let t = Instant::now();
                let result = if op == "slice" {
                    slice_plane(&mesh, plane, options).unwrap()
                } else {
                    prepared.slice(plane, options).unwrap()
                };
                let e = t.elapsed().as_secs_f64() * 1e3;
                if i >= 3 {
                    times.push(e);
                }
                if i < levels.len() {
                    hash.push_str(&format!("{:x}", Sha256::digest(format!("{result:?}").as_bytes()))[..8]);
                }
                black_box(&result);
            }
            let hash = format!("{:x}", Sha256::digest(hash.as_bytes()));
            report(op, scale, times, hash);
        }
        _ => panic!("op"),
    }
}

//! Bakes the 3D samples shown on the Crater website (`site/`).
//!
//! Every mesh, line and scalar written here is produced by this library's
//! CPU path (the reference that the GPU paths reproduce): Boolean chains,
//! isotropic remeshing, smoothing, segmentation, geodesics, plane slicing,
//! level sets, convex Minkowski sums, crease extraction, orientation,
//! cleanup and the ray queries that bake ambient occlusion.
//!
//! ```text
//! cargo run -p crater-mesh --no-default-features --profile correctness \
//!     --example crater_site_assets -- site/.assets-raw
//! ```
//!
//! Output: one `CRM1` file per asset (little endian):
//! magic `CRM1`, u32 vertex count, u32 index count, u32 attribute count,
//! u32 line-segment count, then per attribute a 16-byte ASCII name, u32
//! component count and `f32` data, then `u32` indices, then `f32` segment
//! endpoints (6 per segment). A JSON sidecar records the facts the site
//! prints in captions (counts only; timings come from the benchmark docs).

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use crater::convex::ConvexHull3dGeometry;
use crater::generators::{self, CylinderOptions};
use crater::geodesic::{GeodesicOptions, SurfaceGeodesic};
use crater::level_set::{LevelSetGrid, LevelSetOptions, mesh_level_set_batched};
use crater::minkowski::{
    ConvexMinkowskiOperation, ConvexMinkowskiOptions, convex_minkowski_points,
};
use crater::segmentation::{
    FaceSegmentationSignals, SegmentationOptions, segment_mesh,
};
use crater::{
    Backend, BooleanAlgorithm, BooleanOperation, BooleanRequest, BooleanStage, Bounds,
    DuplicateFacePolicy, Engine, FillRule, IsotropicRemeshOptions, Mat4, Mesh,
    MeshCleanupOptions, MeshQuery, MeshSimplifyOptions, MeshSmoothingOptions,
    OrientationOptions, Quat, Ray, SlicePlane, SliceOptions, SmoothingMethod, Vec3,
    VertexNormalWeighting, VertexWeld, cleanup_mesh, isotropic_remesh, orient_mesh,
    primitives, simplify_mesh, slice_plane, smooth_mesh, vertex_normals,
};
use rayon::prelude::*;

type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;

/// Deterministic xorshift generator so every bake is reproducible.
struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    fn unit(&mut self) -> f32 {
        self.next_u32() as f32 / u32::MAX as f32
    }
    fn direction(&mut self) -> Vec3 {
        let z = self.unit() * 2.0 - 1.0;
        let a = self.unit() * TAU;
        let r = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(r * a.cos(), z, r * a.sin())
    }
}

struct Asset {
    positions: Vec<[f32; 3]>,
    indices: Vec<u32>,
    attributes: Vec<(String, usize, Vec<f32>)>,
    lines: Vec<[f32; 6]>,
    facts: Vec<(String, String)>,
}

impl Asset {
    fn new(positions: Vec<[f32; 3]>, indices: Vec<u32>) -> Self {
        Self { positions, indices, attributes: Vec::new(), lines: Vec::new(), facts: Vec::new() }
    }
    fn attribute(mut self, name: &str, components: usize, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), self.positions.len() * components, "attribute {name}");
        self.attributes.push((name.to_owned(), components, data));
        self
    }
    fn fact(mut self, key: &str, value: impl ToString) -> Self {
        self.facts.push((key.to_owned(), value.to_string()));
        self
    }
    fn write(&self, dir: &Path, name: &str) -> AnyResult<()> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"CRM1");
        for value in [
            self.positions.len() as u32,
            self.indices.len() as u32,
            self.attributes.len() as u32 + 1,
            self.lines.len() as u32,
        ] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let mut write_attribute = |name: &str, components: usize, data: &[f32]| {
            let mut label = [0u8; 16];
            label[..name.len()].copy_from_slice(name.as_bytes());
            bytes.extend_from_slice(&label);
            bytes.extend_from_slice(&(components as u32).to_le_bytes());
            for value in data {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        };
        let flat: Vec<f32> = self.positions.iter().flatten().copied().collect();
        write_attribute("position", 3, &flat);
        for (name, components, data) in &self.attributes {
            write_attribute(name, *components, data);
        }
        for index in &self.indices {
            bytes.extend_from_slice(&index.to_le_bytes());
        }
        for segment in &self.lines {
            for value in segment {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        fs::write(dir.join(format!("{name}.crm")), bytes)?;
        let mut json = String::from("{\n");
        json.push_str(&format!("  \"vertices\": {},\n", self.positions.len()));
        json.push_str(&format!("  \"triangles\": {},\n", self.indices.len() / 3));
        json.push_str(&format!("  \"segments\": {}", self.lines.len()));
        for (key, value) in &self.facts {
            json.push_str(&format!(",\n  \"{key}\": \"{value}\""));
        }
        json.push_str("\n}\n");
        fs::write(dir.join(format!("{name}.json")), json)?;
        println!(
            "  wrote {name}: {} vertices, {} triangles, {} segments",
            self.positions.len(),
            self.indices.len() / 3,
            self.lines.len()
        );
        Ok(())
    }
}

/// Runs a Boolean chain with the certified arranged evaluator, falling back
/// to the sequential exact chain if the arrangement rejects the input.
fn chain(base: &Mesh, stages: &[BooleanStage<'_>]) -> AnyResult<Mesh> {
    let engine = Engine::default();
    match engine.boolean_chain(base, stages, surface_request()) {
        Ok(result) => Ok(result.mesh),
        Err(error) => {
            let text = error.to_string();
            println!("  sequential chain rejected ({}); trying the arranged chain", &text[..text.len().min(160)]);
            Ok(engine
                .boolean_chain_arranged(
                    base,
                    stages,
                    surface_request(),
                    crater::ArrangedBooleanChainOptions::default(),
                )?
                .mesh)
        }
    }
}

fn surface_request() -> BooleanRequest {
    BooleanRequest {
        algorithm: BooleanAlgorithm::Surface,
        backend: Backend::Cpu,
        fill_rule_a: FillRule::EvenOdd,
        fill_rule_b: FillRule::EvenOdd,
        ..BooleanRequest::default()
    }
}

/// A slightly irregular body: a UV sphere with low-frequency radial relief.
fn body_base(segments: u32, rings: u32) -> AnyResult<Mesh> {
    let sphere = primitives::uv_sphere(1.0, segments, rings)?;
    let vertices = sphere
        .vertices()
        .iter()
        .map(|p| {
            let d = Vec3::from(*p).normalize_or_zero();
            let relief = 1.0
                + 0.035 * (d.x * 2.1 + 0.4).sin() * (d.y * 1.7 - 0.3).cos()
                + 0.022 * (d.z * 3.3 + d.x * 1.3).sin()
                + 0.010 * (d.y * 6.1 + d.z * 4.7).sin();
            (d * relief).to_array()
        })
        .collect();
    Ok(Mesh::new(vertices, sphere.triangles().to_vec())?)
}

/// The hero body: a relief sphere carved by a chain of Boolean impacts.
fn carved_body(crater_count: usize, base_segments: u32, cutter_segments: u32) -> AnyResult<(Mesh, usize)> {
    let base = body_base(base_segments, base_segments / 2)?;
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut placed: Vec<(Vec3, f32)> = Vec::new();
    let mut attempts = 0;
    while placed.len() < crater_count && attempts < 10_000 {
        attempts += 1;
        // Power-law radii: a few large basins, many small craters.
        let u = rng.unit();
        let radius = 0.06 + 0.34 * u.powf(3.2);
        let direction = rng.direction();
        // Keep the brightest side of the hero readable: fewer craters near
        // the poles of the UV parameterization.
        if direction.y.abs() > 0.93 {
            continue;
        }
        // Avoid near-coincident cutters (they produce sliver geometry).
        if placed.iter().any(|(d, r)| {
            let gap = d.angle_between(direction);
            gap < (r + radius) * 0.55 && (r - radius).abs() < 0.04
        }) {
            continue;
        }
        placed.push((direction, radius));
    }
    let cutters: Vec<(Mesh, Mat4)> = placed
        .iter()
        .map(|(direction, radius)| {
            let cutter = primitives::uv_sphere(1.0, cutter_segments, cutter_segments / 2)
                .expect("cutter sphere");
            // Bowl depth about 40 % of the radius, with a slight scatter.
            let depth = 0.32 + 0.12 * ((direction.x * 17.0).sin() * 0.5 + 0.5);
            let center = *direction * (1.0 + radius * (1.0 - depth));
            let spin = Quat::from_rotation_arc(Vec3::Y, *direction);
            let transform = Mat4::from_scale_rotation_translation(Vec3::splat(*radius), spin, center);
            (cutter, transform)
        })
        .collect();
    // One validated Boolean per impact: a stage whose result is not a closed
    // manifold is skipped, so the hero is always watertight.
    let engine = Engine::default();
    let mut mesh = base.clone();
    let mut kept = 0;
    for (cutter, transform) in &cutters {
        let result = engine.boolean_instances(
            crater::MeshInstance::new(&mesh),
            crater::MeshInstance::with_transform(cutter, *transform),
            BooleanRequest { operation: BooleanOperation::Difference, ..surface_request() },
        );
        match result {
            Ok(result) => {
                let t = result.mesh.topology_report();
                if t.boundary_edges == 0 && t.non_manifold_edges == 0 && t.orientation_conflicts == 0 {
                    mesh = result.mesh;
                    kept += 1;
                } else {
                    println!("  skipped an impact: {} boundary edges", t.boundary_edges);
                }
            }
            Err(error) => println!("  skipped an impact: {error}"),
        }
    }
    let t = mesh.topology_report();
    println!(
        "  topology: boundary {} non-manifold {} conflicts {} degenerate {} volume {:.4}",
        t.boundary_edges, t.non_manifold_edges, t.orientation_conflicts, t.degenerate_triangles, t.signed_volume
    );
    println!(
        "  carved body: {} craters, {} -> {} triangles",
        kept,
        base.triangle_count(),
        mesh.triangle_count()
    );
    Ok((mesh, kept))
}

fn remesh(mesh: &Mesh, edge: f32, iterations: u32) -> AnyResult<Mesh> {
    let options = IsotropicRemeshOptions {
        target_edge_length: edge,
        iterations,
        feature_angle_radians: 40.0_f32.to_radians(),
        ..IsotropicRemeshOptions::default()
    };
    Ok(isotropic_remesh(mesh, options)?.mesh)
}

fn smooth(mesh: &Mesh, iterations: u32) -> AnyResult<Mesh> {
    let options = MeshSmoothingOptions {
        iterations,
        method: SmoothingMethod::Taubin { forward_relaxation: 0.5, reverse_relaxation: -0.53 },
        ..MeshSmoothingOptions::default()
    };
    Ok(smooth_mesh(mesh, options)?.mesh)
}

/// Ambient occlusion from this library's ray queries: cosine-weighted
/// hemisphere rays per vertex, bounded by `reach`.
fn bake_occlusion(mesh: &Mesh, normals: &[[f32; 3]], rays: usize, reach: f32) -> Vec<f32> {
    let query = MeshQuery::new(mesh);
    let golden = PI * (3.0 - 5.0_f32.sqrt());
    let local: Vec<Vec3> = (0..rays)
        .map(|i| {
            // Cosine-weighted Fibonacci hemisphere around +Z.
            let t = (i as f32 + 0.5) / rays as f32;
            let r = t.sqrt();
            let a = i as f32 * golden;
            Vec3::new(r * a.cos(), r * a.sin(), (1.0 - t).sqrt())
        })
        .collect();
    let positions = mesh.vertices();
    let span = mesh.bounds().max - mesh.bounds().min;
    let epsilon = span.length() * 2.0e-4;
    (0..positions.len())
        .into_par_iter()
        .map(|vertex| {
            let n = Vec3::from(normals[vertex]).normalize_or_zero();
            if n == Vec3::ZERO {
                return 1.0;
            }
            // Rotate the pattern per vertex to decorrelate banding.
            let spin = Quat::from_rotation_z(vertex as f32 * 2.399_963);
            let frame = Quat::from_rotation_arc(Vec3::Z, n) * spin;
            let origin = Vec3::from(positions[vertex]) + n * epsilon;
            let mut open = 0.0;
            for direction in &local {
                let world = frame * *direction;
                let Ok(ray) = Ray::new(origin, world) else { continue };
                match query.raycast_max(ray, reach) {
                    Some(hit) => open += (hit.distance / reach).clamp(0.0, 1.0).powf(0.7),
                    None => open += 1.0,
                }
            }
            open / rays as f32
        })
        .collect()
}

/// Splits vertices whose incident faces meet at more than `crease` radians,
/// so hard edges keep hard shading. Returns new positions, indices, normals
/// and the source vertex of every output vertex.
fn split_by_crease(mesh: &Mesh, crease: f32) -> (Vec<[f32; 3]>, Vec<u32>, Vec<[f32; 3]>, Vec<u32>) {
    let positions = mesh.vertices();
    let triangles = mesh.triangles();
    let face_normals: Vec<Vec3> = triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| Vec3::from(positions[i as usize]));
            (b - a).cross(c - a).normalize_or_zero()
        })
        .collect();
    // Union-find over face corners (3 per face).
    let mut parent: Vec<u32> = (0..(triangles.len() * 3) as u32).collect();
    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            parent[x as usize] = parent[parent[x as usize] as usize];
            x = parent[x as usize];
        }
        x
    }
    let mut edges: HashMap<(u32, u32), Vec<(u32, u32, u32)>> = HashMap::new();
    for (f, t) in triangles.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            let key = (a.min(b), a.max(b));
            // Store the face and the corner slots of both endpoints.
            let ca = (f * 3 + k) as u32;
            let cb = (f * 3 + (k + 1) % 3) as u32;
            let (slot_min, slot_max) = if a < b { (ca, cb) } else { (cb, ca) };
            edges.entry(key).or_default().push((f as u32, slot_min, slot_max));
        }
    }
    let cos_limit = crease.cos();
    for faces in edges.values() {
        if faces.len() != 2 {
            continue;
        }
        let (f0, a0, b0) = faces[0];
        let (f1, a1, b1) = faces[1];
        if face_normals[f0 as usize].dot(face_normals[f1 as usize]) >= cos_limit {
            for (x, y) in [(a0, a1), (b0, b1)] {
                let (rx, ry) = (find(&mut parent, x), find(&mut parent, y));
                if rx != ry {
                    parent[rx as usize] = ry;
                }
            }
        }
    }
    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut out_positions = Vec::new();
    let mut out_normals: Vec<Vec3> = Vec::new();
    let mut out_source = Vec::new();
    let mut out_indices = Vec::with_capacity(triangles.len() * 3);
    for (f, t) in triangles.iter().enumerate() {
        let [a, b, c] = t.map(|i| Vec3::from(positions[i as usize]));
        for k in 0..3 {
            let corner = (f * 3 + k) as u32;
            let root = find(&mut parent, corner);
            let index = *remap.entry(root).or_insert_with(|| {
                out_positions.push(positions[t[k] as usize]);
                out_normals.push(Vec3::ZERO);
                out_source.push(t[k]);
                (out_positions.len() - 1) as u32
            });
            // Angle-weighted normal accumulation.
            let (p, q, r) = match k {
                0 => (a, b, c),
                1 => (b, c, a),
                _ => (c, a, b),
            };
            let angle = (q - p).normalize_or_zero().angle_between((r - p).normalize_or_zero());
            let weight = if angle.is_finite() { angle } else { 0.0 };
            out_normals[index as usize] += face_normals[f] * weight;
            out_indices.push(index);
        }
    }
    let normals = out_normals.iter().map(|n| n.normalize_or_zero().to_array()).collect();
    (out_positions, out_indices, normals, out_source)
}

/// Builds a shaded asset (positions, normals, baked occlusion) from a mesh.
fn shaded(mesh: &Mesh, crease: Option<f32>, rays: usize, reach: f32) -> AnyResult<(Asset, Vec<u32>)> {
    let (positions, indices, normals, source) = match crease {
        Some(angle) => split_by_crease(mesh, angle),
        None => {
            let normals = vertex_normals(mesh, VertexNormalWeighting::Angle);
            (
                mesh.vertices().to_vec(),
                mesh.triangles().iter().flatten().copied().collect(),
                normals,
                (0..mesh.vertex_count() as u32).collect(),
            )
        }
    };
    // Occlusion is baked on the welded source mesh with smooth normals, then
    // copied to split vertices.
    let smooth_normals = vertex_normals(mesh, VertexNormalWeighting::Angle);
    let occlusion = bake_occlusion(mesh, &smooth_normals, rays, reach);
    let ao: Vec<f32> = source.iter().map(|&s| occlusion[s as usize]).collect();
    let normal_data: Vec<f32> = normals.iter().flatten().copied().collect();
    let asset = Asset::new(positions, indices)
        .attribute("normal", 3, normal_data)
        .attribute("ao", 1, ao);
    Ok((asset, source))
}

fn mesh_edges_lines(mesh: &Mesh) -> Vec<[f32; 6]> {
    let mut seen = HashMap::new();
    let p = mesh.vertices();
    let mut lines = Vec::new();
    for t in mesh.triangles() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if seen.insert((a.min(b), a.max(b)), ()).is_none() {
                let (pa, pb) = (p[a as usize], p[b as usize]);
                lines.push([pa[0], pa[1], pa[2], pb[0], pb[1], pb[2]]);
            }
        }
    }
    lines
}

fn crease_lines(mesh: &Mesh, angle_degrees: f64) -> AnyResult<Vec<[f32; 6]>> {
    let edges = crater::features::extract_crease_edges(mesh, angle_degrees.to_radians())?;
    let p = mesh.vertices();
    Ok(edges
        .iter()
        .map(|[a, b]| {
            let (pa, pb) = (p[*a as usize], p[*b as usize]);
            [pa[0], pa[1], pa[2], pb[0], pb[1], pb[2]]
        })
        .collect())
}

fn main() -> AnyResult<()> {
    let out: PathBuf = std::env::args().nth(1).unwrap_or_else(|| "site/.assets-raw".into()).into();
    fs::create_dir_all(&out)?;
    let only: Option<String> = std::env::args().nth(2);
    let wants = |name: &str| only.as_deref().is_none_or(|o| o.split(',').any(|x| x == name));
    let started = std::time::Instant::now();

    // --- Hero: Boolean craters, remeshed and gently smoothed --------------
    if wants("hero") || wants("plates") {
        println!("hero");
        let (carved, impacts) = carved_body(
            std::env::var("CRATERS").ok().and_then(|v| v.parse().ok()).unwrap_or(46),
            320,
            96,
        )?;
        if std::env::var("DIAG").is_ok() {
            for edge in [0.016f32, 0.03] {
                let r = remesh(&carved, edge, 4)?;
                let t = r.topology_report();
                println!("  remesh {edge}: tris {} boundary {} conflicts {} volume {:.4}", r.triangle_count(), t.boundary_edges, t.orientation_conflicts, t.signed_volume);
            }
            return Ok(());
        }
        if wants("hero") {
            let even = remesh(&carved, 0.016, 4)?;
            let soft = smooth(&even, 2)?;
            let (asset, _) = shaded(&soft, None, 64, 0.55)?;
            asset
                .fact("operation", "Boolean difference chain, isotropic remesh, Taubin smoothing")
                .fact("craters", impacts)
                .write(&out, "hero")?;
        }
        if wants("plates") {
            // A lighter, sharper body shared by the analysis plates.
            let body = remesh(&carved, 0.03, 4)?;
            let body = smooth(&body, 1)?;
            let (base, source) = shaded(&body, None, 48, 0.5)?;
            let vertex_count = body.vertex_count();

            // Geodesic distance from four sources.
            println!("geodesic");
            let geodesic = SurfaceGeodesic::new(&body, GeodesicOptions::default())?;
            let mut rng = Rng(0xC0FFEE);
            let sources: Vec<u32> = (0..4).map(|_| rng.next_u32() % vertex_count as u32).collect();
            let field = geodesic.distances(&sources)?;
            let distances = field.vertex_distances();
            let max = distances.iter().copied().filter(|d| d.is_finite()).fold(0.0, f64::max);
            let normalized: Vec<f32> = source
                .iter()
                .map(|&s| (distances[s as usize] / max) as f32)
                .collect();
            Asset { attributes: base.attributes.clone(), ..Asset::new(base.positions.clone(), base.indices.clone()) }
                .attribute("field", 1, normalized)
                .fact("sources", 4)
                .fact("isolines", 34)
                .write(&out, "geodesic")?;

            // Segmentation: 35-degree dihedral regions on the sharp body.
            println!("segmentation");
            let sharp = remesh(&carved, 0.03, 4)?;
            let segmentation = segment_mesh(
                &sharp,
                FaceSegmentationSignals::default(),
                SegmentationOptions::default(),
            )?;
            let regions: Vec<u32> = segmentation
                .faces
                .iter()
                .map(|f| f.region.unwrap_or(u32::MAX))
                .collect();
            // Split vertices along region boundaries so each region shades flat.
            let tris = sharp.triangles();
            let pos = sharp.vertices();
            let smooth_normals = vertex_normals(&sharp, VertexNormalWeighting::Angle);
            let occlusion = bake_occlusion(&sharp, &smooth_normals, 48, 0.5);
            let mut map: HashMap<(u32, u32), u32> = HashMap::new();
            let (mut p_out, mut n_out, mut ao_out, mut region_out, mut idx) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for (f, t) in tris.iter().enumerate() {
                for &v in t {
                    let key = (v, regions[f]);
                    let i = *map.entry(key).or_insert_with(|| {
                        p_out.push(pos[v as usize]);
                        n_out.extend_from_slice(&smooth_normals[v as usize]);
                        ao_out.push(occlusion[v as usize]);
                        region_out.push(regions[f] as f32);
                        (p_out.len() - 1) as u32
                    });
                    idx.push(i);
                }
            }
            // Boundary edges between regions, drawn as ink.
            let mut edge_faces: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
            for (f, t) in tris.iter().enumerate() {
                for k in 0..3 {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    edge_faces.entry((a.min(b), a.max(b))).or_default().push(f as u32);
                }
            }
            let mut boundary = Vec::new();
            for ((a, b), faces) in &edge_faces {
                if faces.len() == 2 && regions[faces[0] as usize] != regions[faces[1] as usize] {
                    let (pa, pb) = (pos[*a as usize], pos[*b as usize]);
                    boundary.push([pa[0], pa[1], pa[2], pb[0], pb[1], pb[2]]);
                }
            }
            boundary.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let mut asset = Asset::new(p_out, idx)
                .attribute("normal", 3, n_out)
                .attribute("ao", 1, ao_out)
                .attribute("region", 1, region_out)
                .fact("regions", segmentation.regions.len());
            asset.lines = boundary;
            asset.write(&out, "segmentation")?;

            // Plane slicing: 56 parallel contours through the sharp body.
            println!("slice");
            let mut lines = Vec::new();
            let axis = Vec3::new(0.18, 1.0, -0.12).normalize();
            let levels = 56;
            for i in 0..levels {
                let h = -1.04 + 2.08 * (i as f32 + 0.5) / levels as f32;
                let plane = SlicePlane::from_vec3(axis * h, axis)?;
                let slice = slice_plane(&sharp, plane, SliceOptions::default())?;
                for segment in &slice.segments {
                    let [a, b] = segment.points;
                    let (pa, pb) = (slice.points[a as usize].position, slice.points[b as usize].position);
                    lines.push([
                        pa[0] as f32, pa[1] as f32, pa[2] as f32,
                        pb[0] as f32, pb[1] as f32, pb[2] as f32,
                    ]);
                }
            }
            let mut asset = Asset { attributes: base.attributes.clone(), ..Asset::new(base.positions.clone(), base.indices.clone()) }
                .fact("planes", levels);
            asset.lines = lines;
            asset.write(&out, "slice")?;

            // Remesh wireframe: the isotropic remesh itself, edges as ink.
            println!("remesh");
            let coarse = remesh(&carved, 0.055, 5)?;
            let coarse = smooth(&coarse, 1)?;
            let (mut asset, _) = shaded(&coarse, None, 32, 0.5)?;
            asset.lines = mesh_edges_lines(&coarse);
            asset.fact("target_edge", "0.055").write(&out, "remesh")?;

            // Distance field slice: signed distance on a 256 x 256 plane.
            println!("distance");
            let query = MeshQuery::new(&body);
            let n = 256usize;
            let extent = 1.45f32;
            let points: Vec<Vec3> = (0..n * n)
                .map(|i| {
                    let (x, y) = ((i % n) as f32, (i / n) as f32);
                    let u = -extent + 2.0 * extent * (x + 0.5) / n as f32;
                    let v = -extent + 2.0 * extent * (y + 0.5) / n as f32;
                    Vec3::new(u, v, 0.0)
                })
                .collect();
            let signed = query.signed_distances(&points, FillRule::EvenOdd);
            // A two-triangle plane carrying the field as a per-vertex grid is
            // wasteful; ship the grid as a "field" attribute on an n x n grid.
            let mut grid_positions = Vec::with_capacity(n * n);
            let mut grid_indices = Vec::new();
            for p in &points {
                grid_positions.push(p.to_array());
            }
            for y in 0..n - 1 {
                for x in 0..n - 1 {
                    let i = (y * n + x) as u32;
                    let j = i + n as u32;
                    grid_indices.extend_from_slice(&[i, i + 1, j, i + 1, j + 1, j]);
                }
            }
            Asset::new(grid_positions, grid_indices)
                .attribute("field", 1, signed)
                .fact("grid", format!("{n}x{n}"))
                .write(&out, "distance")?;
        }
    }

    // --- CSG emblem: (cube ∩ sphere) − three cylinders ---------------------
    if wants("csg") {
        println!("csg");
        let cube = primitives::cube(1.5)?;
        let sphere = primitives::uv_sphere(1.0, 160, 80)?;
        // Generic orientations avoid exactly aligned tessellations.
        let tilt = Mat4::from_quat(Quat::from_rotation_x(0.31) * Quat::from_rotation_y(0.17) * Quat::from_rotation_z(0.11));
        let cylinder = generators::cylinder(CylinderOptions {
            radius: 0.46,
            height: 2.4,
            radial_segments: 96,
            height_segments: 1,
            ..CylinderOptions::default()
        })?;
        // Geometry only: the arranged chain needs matching channel layouts.
        let cylinder = Mesh::new(cylinder.vertices().to_vec(), cylinder.triangles().to_vec())?;
        let x = Mat4::from_rotation_z(PI / 2.0);
        let z = Mat4::from_rotation_x(PI / 2.0);
        let stages = [
            BooleanStage::with_transform(&sphere, tilt, BooleanOperation::Intersection),
            BooleanStage::with_transform(&cylinder, Mat4::from_rotation_y(0.013), BooleanOperation::Difference),
            BooleanStage::with_transform(&cylinder, x * Mat4::from_rotation_y(0.021), BooleanOperation::Difference),
            BooleanStage::with_transform(&cylinder, z * Mat4::from_rotation_y(0.017), BooleanOperation::Difference),
        ];
        let part = chain(&cube, &stages)?;
        let creases = crease_lines(&part, 30.0)?;
        let (mut asset, _) = shaded(&part, Some(30.0_f32.to_radians()), 64, 0.6)?;
        asset.lines = creases;
        asset
            .fact("operation", "(cube ∩ sphere) − 3 cylinders")
            .fact("crease_angle", "30")
            .write(&out, "csg")?;

        // Cleanup: the same part as a triangle soup, welded back.
        println!("cleanup");
        let soup_positions: Vec<[f32; 3]> = part
            .triangles()
            .iter()
            .flat_map(|t| t.map(|i| part.vertices()[i as usize]))
            .collect();
        let soup_triangles: Vec<[u32; 3]> =
            (0..part.triangle_count() as u32).map(|f| [f * 3, f * 3 + 1, f * 3 + 2]).collect();
        let soup = Mesh::new(soup_positions, soup_triangles)?;
        let cleaned = cleanup_mesh(
            &soup,
            MeshCleanupOptions {
                weld: VertexWeld::Exact,
                duplicate_faces: DuplicateFacePolicy::SameWinding,
                ..MeshCleanupOptions::default()
            },
        )?;
        let welded = cleaned.mesh;
        // Flat-shaded soup with each face's centroid, so the site can
        // animate the weld (soup apart, then together).
        let (positions, indices, normals, _) = split_by_crease(&welded, 30.0_f32.to_radians());
        let mut centroid = vec![0.0f32; positions.len() * 3];
        for t in indices.chunks(3) {
            let c = t.iter().fold(Vec3::ZERO, |acc, &i| acc + Vec3::from(positions[i as usize])) / 3.0;
            for &i in t {
                centroid[i as usize * 3..i as usize * 3 + 3].copy_from_slice(&c.to_array());
            }
        }
        // De-index fully so every face can move on its own.
        let mut p2 = Vec::new();
        let mut n2 = Vec::new();
        let mut c2 = Vec::new();
        for &i in &indices {
            p2.push(positions[i as usize]);
            n2.extend_from_slice(&normals[i as usize]);
        }
        for t in indices.chunks(3) {
            let c = t.iter().fold(Vec3::ZERO, |acc, &i| acc + Vec3::from(positions[i as usize])) / 3.0;
            for _ in 0..3 {
                c2.extend_from_slice(&c.to_array());
            }
        }
        let _ = centroid;
        let count = p2.len() as u32;
        Asset::new(p2, (0..count).collect())
            .attribute("normal", 3, n2)
            .attribute("centroid", 3, c2)
            .fact("soup_vertices", soup.vertex_count())
            .fact("welded_vertices", welded.vertex_count())
            .write(&out, "cleanup")?;
    }

    // --- Level set: a gyroid shell inside a sphere ------------------------
    if wants("levelset") {
        println!("levelset");
        let bounds = Bounds { min: Vec3::splat(-1.04), max: Vec3::splat(1.04) };
        let n = 168;
        let grid = LevelSetGrid::from_dimensions(bounds, [n, n, n])?;
        let k = 2.0 * PI as f64 * 1.35;
        let level = mesh_level_set_batched(grid, LevelSetOptions::default(), |points, values| {
            for (p, v) in points.iter().zip(values.iter_mut()) {
                let (x, y, z) = (p[0] * k, p[1] * k, p[2] * k);
                let g = x.sin() * y.cos() + y.sin() * z.cos() + z.sin() * x.cos();
                let shell = g.abs() - 0.32;
                let ball = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 1.0;
                // Smooth maximum, so the clip to the ball has a soft lip
                // instead of a sampled staircase.
                let w = 0.05;
                *v = 0.5 * (shell + ball + ((shell - ball) * (shell - ball) + w * w).sqrt());
            }
        })?;
        println!("  level set: {} triangles", level.mesh.triangle_count());
        let simplified = simplify_mesh(&level.mesh, MeshSimplifyOptions::triangle_count(150_000))?.mesh;
        println!("  simplified: {} triangles", simplified.triangle_count());
        let (asset, _) = shaded(&simplified, Some(50.0_f32.to_radians()), 64, 0.45)?;
        asset
            .fact("grid", n)
            .fact("extracted_triangles", level.mesh.triangle_count())
            .write(&out, "levelset")?;
    }

    // --- Minkowski sum: tetrahedron ⊕ sphere samples -----------------------
    if wants("minkowski") {
        println!("minkowski");
        let s = 0.62f32;
        let tetra = [[s, s, s], [s, -s, -s], [-s, s, -s], [-s, -s, s]];
        // Icosphere-like Fibonacci samples, radius 0.3.
        let samples = 420;
        let golden = PI * (3.0 - 5.0_f32.sqrt());
        let ball: Vec<[f32; 3]> = (0..samples)
            .map(|i| {
                let y = 1.0 - 2.0 * (i as f32 + 0.5) / samples as f32;
                let r = (1.0 - y * y).sqrt();
                let a = i as f32 * golden;
                [0.3 * r * a.cos(), 0.3 * y, 0.3 * r * a.sin()]
            })
            .collect();
        let result = convex_minkowski_points(
            &tetra,
            &ball,
            ConvexMinkowskiOperation::Sum,
            ConvexMinkowskiOptions::default(),
        )?;
        let ConvexHull3dGeometry::Solid(hull) = &result.candidate_hull.geometry else {
            return Err("Minkowski hull is not a solid".into());
        };
        let creases = crease_lines(hull, 6.0)?;
        let (mut asset, _) = shaded(hull, Some(14.0_f32.to_radians()), 48, 0.6)?;
        asset.lines = creases;
        asset
            .fact("pairs", tetra.len() * ball.len())
            .fact("ball_points", ball.len())
            .fact("crease_angle", 6)
            .fact("hull_vertices", hull.vertex_count())
            .write(&out, "minkowski")?;
    }

    // --- Orientation: a third of the faces flipped, then oriented ----------
    if wants("orientation") {
        println!("orientation");
        let shape = primitives::deformed_sphere(1.0, 96, 48)?;
        let mut rng = Rng(0xF1);
        let scrambled: Vec<[u32; 3]> = shape
            .triangles()
            .iter()
            .map(|t| if rng.unit() < 0.34 { [t[0], t[2], t[1]] } else { *t })
            .collect();
        let scrambled = Mesh::new(shape.vertices().to_vec(), scrambled)?;
        let oriented = orient_mesh(&scrambled, OrientationOptions::default())?;
        let flipped: std::collections::HashSet<u32> =
            oriented.report.flipped_triangles.iter().copied().collect();
        // Flat, de-indexed so each face carries its own flag.
        let mut p = Vec::new();
        let mut n = Vec::new();
        let mut flag = Vec::new();
        for (f, t) in scrambled.triangles().iter().enumerate() {
            let [a, b, c] = t.map(|i| Vec3::from(scrambled.vertices()[i as usize]));
            let normal = (b - a).cross(c - a).normalize_or_zero();
            for v in [a, b, c] {
                p.push(v.to_array());
                n.extend_from_slice(&normal.to_array());
                flag.push(if flipped.contains(&(f as u32)) { 1.0 } else { 0.0 });
            }
        }
        let count = p.len() as u32;
        Asset::new(p, (0..count).collect())
            .attribute("normal", 3, n)
            .attribute("flipped", 1, flag)
            .fact("flipped", flipped.len())
            .fact("triangles", scrambled.triangle_count())
            .write(&out, "orientation")?;
    }

    let mut log = fs::OpenOptions::new().create(true).append(true).open(out.join("bake.log"))?;
    writeln!(log, "bake finished in {:.1} s", started.elapsed().as_secs_f64())?;
    println!("done in {:.1} s", started.elapsed().as_secs_f64());
    Ok(())
}

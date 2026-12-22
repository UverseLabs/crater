//! Development screen, not certified competitor-matrix evidence.
//!
//! `prep-cold-screen STRUCTURE SCALE REPEATS`: cold CPU construction of one
//! prepared or acceleration structure on the ICP screens' fixture (SCALE =
//! small | medium | huge | giant, the ellipsoid with analytic vertex
//! normals; or SEGMENTSxRINGS for another triangle count,
//! `2 * SEGMENTS * (RINGS - 1)`). CPU only; no GPU device is requested.
//!
//! - `first_ms`: the first construction in the process (the one-hit).
//! - `repeat_ms`: REPEATS further constructions, each dropped outside the
//!   clock.
//! - `first_page_faults`, `repeat_page_faults` (Windows): the process's
//!   page-fault count over the first construction and over each repeat. A
//!   structure that moves a growing array again and again touches far
//!   more pages than it keeps, whatever the host load.
//! - `receipt_sha256` (with `CRATER_PREP_STATE_HASH=1`, structures
//!   that print as `{:?}` only): SHA-256 of the whole structure's `{:?}`
//!   text, so two builds can be compared bit for bit.
//!
//! `prep-cold-screen list` prints the structure names. The mesh file
//! imports parse bytes exported before the clock.
use std::{error::Error, fmt::Write as _, hint::black_box, time::Instant};

use crater::mesh_io::{
    MeshExportOptions, MeshFileFormat, MeshImportOptions, export_mesh, import_mesh,
};
use crater::{
    ComponentConnectivity, Engine, Mat4, Mesh, MeshAdjacency, MeshAttributes, MeshCollider,
    MeshComponents, MeshQuery, PreparedMeshSmoothing, Quat, RefittableMeshQuery, Vec3, primitives,
};
use serde_json::json;
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const STRUCTURES: &[&str] = &[
    "adjacency",
    "mesh-query",
    "refit-query",
    "collider",
    "components",
    "engine-prepare",
    "angle-defects",
    "deformation",
    "distance-mesh",
    "geodesic",
    "neighborhood",
    "offset",
    "oriented-bounds",
    "oriented-bounds-pca",
    "pointcloud",
    "proximity",
    "icp-surface",
    "icp-pointcloud",
    "sampler",
    "similarity-target",
    "smoothing",
    "repair-diagnose",
    "import-ply",
    "import-ply-ascii",
    "import-obj",
    "import-stl",
    "import-bcb",
    "export-ply",
    "export-ply-ascii",
    "export-obj",
    "export-stl",
    "export-bcb",
];

/// Hashes formatted text without holding it.
struct HashSink(Sha256, u64);

impl std::fmt::Write for HashSink {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        self.0.update(text.as_bytes());
        self.1 += text.len() as u64;
        Ok(())
    }
}

fn debug_sha256(value: &dyn std::fmt::Debug) -> (String, u64) {
    let mut sink = HashSink(Sha256::new(), 0);
    write!(sink, "{value:?}").expect("hash sink does not fail");
    let digest = sink.0.finalize();
    (digest.iter().map(|byte| format!("{byte:02x}")).collect(), sink.1)
}

fn ellipsoid(segments: u32, rings: u32) -> Result<Mesh> {
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let axes = Vec3::new(1.4, 0.75, 1.1);
    let vertices: Vec<[f32; 3]> = mesh
        .vertices()
        .iter()
        .map(|&p| (Vec3::from(p) * axes).to_array())
        .collect();
    let normals = vertices
        .iter()
        .map(|&p| (Vec3::from(p) / (axes * axes)).normalize().to_array())
        .collect();
    Ok(Mesh::new_with_attributes(
        vertices,
        mesh.triangles().to_vec(),
        MeshAttributes {
            normals: Some(normals),
            ..MeshAttributes::default()
        },
        None,
    )?)
}

struct Timing {
    first_ms: f64,
    repeat_ms: Vec<f64>,
    first_page_faults: Option<u64>,
    repeat_page_faults: Vec<u64>,
    receipt: Option<(String, u64)>,
}

/// The process's page-fault count so far (`PROCESS_MEMORY_COUNTERS`).
#[cfg(windows)]
fn page_faults() -> Option<u64> {
    #[repr(C)]
    struct Counters {
        size: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(process: isize, counters: *mut Counters, size: u32) -> i32;
    }
    let mut counters = std::mem::MaybeUninit::<Counters>::zeroed();
    // SAFETY: the pointer and size describe one writable `Counters`, which
    // the call fills when it returns nonzero; the handle is the pseudo
    // handle of this process.
    unsafe {
        let filled = K32GetProcessMemoryInfo(
            GetCurrentProcess(),
            counters.as_mut_ptr(),
            size_of::<Counters>() as u32,
        );
        (filled != 0).then(|| u64::from(counters.assume_init().page_fault_count))
    }
}

#[cfg(not(windows))]
fn page_faults() -> Option<u64> {
    None
}

/// Page faults since `before`; the 32-bit counter may wrap once.
fn faults_since(before: Option<u64>) -> Option<u64> {
    Some((page_faults()? + (1 << 32) - before?) % (1 << 32))
}

/// Times `build` once and then `repeats` more times; `receipt` reads the
/// first result outside the clock.
fn measure<T>(
    repeats: usize,
    build: impl Fn() -> Result<T>,
    receipt: impl Fn(&T) -> Option<(String, u64)>,
) -> Result<Timing> {
    let faults = page_faults();
    let start = Instant::now();
    let first = build()?;
    let first_ms = start.elapsed().as_secs_f64() * 1000.0;
    let first_page_faults = faults_since(faults);
    black_box(&first);
    let mut repeat_ms = Vec::with_capacity(repeats);
    let mut repeat_page_faults = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let faults = page_faults();
        let start = Instant::now();
        let again = build()?;
        repeat_ms.push(start.elapsed().as_secs_f64() * 1000.0);
        repeat_page_faults.extend(faults_since(faults));
        black_box(&again);
    }
    let receipt = receipt(&first);
    Ok(Timing {
        first_ms,
        repeat_ms,
        first_page_faults,
        repeat_page_faults,
        receipt,
    })
}

fn none<T>(_: &T) -> Option<(String, u64)> {
    None
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.as_slice() == ["list"] {
        println!("{}", STRUCTURES.join(" "));
        return Ok(());
    }
    let (structure, scale, repeats) = match args.as_slice() {
        [structure, scale, repeats] => (structure.as_str(), scale, repeats.parse::<usize>()?),
        _ => return Err("usage: prep-cold-screen STRUCTURE SCALE REPEATS | list".into()),
    };
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        custom => match custom.split_once('x') {
            Some((segments, rings)) => (segments.parse()?, rings.parse()?),
            None => return Err("scale must be small|medium|huge|giant|SEGMENTSxRINGS".into()),
        },
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    let mesh = ellipsoid(segments, rings)?;
    let moved = Mat4::from_rotation_translation(
        Quat::from_axis_angle(Vec3::new(0.3, 1.0, 0.2).normalize(), 6f32.to_radians()),
        Vec3::new(0.04, -0.03, 0.02),
    );
    let points: Vec<Vec3> = mesh
        .vertices()
        .iter()
        .map(|&p| moved.transform_point3(Vec3::from(p)))
        .collect();
    let hash = std::env::var("CRATER_PREP_STATE_HASH").is_ok_and(|value| value == "1");
    let debug = |value: &dyn std::fmt::Debug| hash.then(|| debug_sha256(value));
    let exported = |format: MeshFileFormat| -> Result<Vec<u8>> {
        Ok(export_mesh(&mesh, format, MeshExportOptions::default())?.bytes)
    };
    let import = |format: MeshFileFormat| -> Result<Timing> {
        let bytes = exported(format)?;
        measure(
            repeats,
            || Ok(import_mesh(&bytes, Some(format), MeshImportOptions::default())?),
            |imported| debug(imported),
        )
    };
    let export = |format: MeshFileFormat| -> Result<Timing> {
        measure(
            repeats,
            || Ok(export_mesh(&mesh, format, MeshExportOptions::default())?),
            |exported| hash.then(|| debug_sha256(&exported.bytes)),
        )
    };

    let timing = match structure {
        "adjacency" => measure(repeats, || Ok(MeshAdjacency::build(&mesh)?), none)?,
        "mesh-query" => measure(repeats, || Ok(MeshQuery::new(&mesh)), none)?,
        "refit-query" => measure(repeats, || Ok(RefittableMeshQuery::new(&mesh)?), none)?,
        "collider" => measure(repeats, || Ok(MeshCollider::new(&mesh)), none)?,
        "components" => measure(
            repeats,
            || Ok(MeshComponents::analyze(&mesh, ComponentConnectivity::default())),
            none,
        )?,
        // A fresh engine each time: the engine caches a mesh's preparation.
        "engine-prepare" => measure(
            repeats,
            || {
                let engine = Engine::builder().build();
                let stats = engine.prepare_mesh(&mesh);
                Ok((engine, stats))
            },
            none,
        )?,
        "angle-defects" => measure(
            repeats,
            || Ok(crater::curvature::PreparedInteriorAngleDefects::new(&mesh)?),
            none,
        )?,
        "deformation" => measure(
            repeats,
            || {
                Ok(crater::deformation::PreparedMeshDeformation::new(
                    &mesh,
                    Default::default(),
                )?)
            },
            none,
        )?,
        "distance-mesh" => measure(
            repeats,
            || Ok(crater::distance_map::PreparedDistanceMesh::new(&mesh)?),
            none,
        )?,
        "geodesic" => measure(
            repeats,
            || Ok(crater::geodesic::SurfaceGeodesic::new(&mesh, Default::default())?),
            none,
        )?,
        "neighborhood" => measure(
            repeats,
            || {
                Ok(crater::neighborhood::VertexNeighborhoodIndex::new(
                    &mesh,
                    Default::default(),
                )?)
            },
            none,
        )?,
        "offset" => measure(
            repeats,
            || Ok(crater::offset::PreparedMeshOffset::new(&mesh, Default::default())?),
            none,
        )?,
        "oriented-bounds" => measure(
            repeats,
            || Ok(crater::oriented_bounds::PreparedOrientedBounds::from_mesh(&mesh)?),
            |prepared| debug(prepared),
        )?,
        // The one-shot (borrowed) PCA box: reductions and the frame's support
        // pass without a retained point set.
        "oriented-bounds-pca" => measure(
            repeats,
            || {
                Ok(crater::oriented_bounds::mesh_oriented_bounds(
                    &mesh,
                    crater::oriented_bounds::BoundsMethod::PrincipalAxes,
                )?)
            },
            |bounds| debug(bounds),
        )?,
        "pointcloud" => measure(
            repeats,
            || Ok(crater::pointcloud::PointCloud::from_mesh_vertices(&mesh)?),
            none,
        )?,
        "proximity" => measure(
            repeats,
            || Ok(crater::proximity::PreparedProximityMesh::new(&mesh)?),
            none,
        )?,
        "icp-surface" => measure(
            repeats,
            || Ok(crater::registration::PreparedRegistrationSurface::new(&mesh)?),
            |surface| debug(surface),
        )?,
        "icp-pointcloud" => measure(
            repeats,
            || Ok(crater::registration::PreparedRegistrationPointCloud::new(&points)?),
            |cloud| debug(cloud),
        )?,
        "sampler" => measure(
            repeats,
            || Ok(crater::sampling::PreparedSurfaceSampler::new(&mesh, Default::default())?),
            none,
        )?,
        "similarity-target" => measure(
            repeats,
            || {
                Ok(
                    crater::similarity_registration::PreparedSimilarityTarget::from_mesh_vertices(
                        &mesh,
                        None,
                        Default::default(),
                    )?,
                )
            },
            none,
        )?,
        "smoothing" => measure(repeats, || Ok(PreparedMeshSmoothing::new(&mesh)), none)?,
        "repair-diagnose" => measure(
            repeats,
            || {
                Ok(crater::repair::diagnose_mesh_repair(
                    &mesh,
                    Default::default(),
                    Default::default(),
                )?)
            },
            none,
        )?,
        "import-ply" => import(MeshFileFormat::PlyBinaryLittleEndian)?,
        "import-ply-ascii" => import(MeshFileFormat::PlyAscii)?,
        "import-obj" => import(MeshFileFormat::Obj)?,
        "import-stl" => import(MeshFileFormat::StlBinary)?,
        "import-bcb" => import(MeshFileFormat::CraterBinary)?,
        "export-ply" => export(MeshFileFormat::PlyBinaryLittleEndian)?,
        "export-ply-ascii" => export(MeshFileFormat::PlyAscii)?,
        "export-obj" => export(MeshFileFormat::Obj)?,
        "export-stl" => export(MeshFileFormat::StlBinary)?,
        "export-bcb" => export(MeshFileFormat::CraterBinary)?,
        _ => return Err(format!("unknown structure; one of: {}", STRUCTURES.join(" ")).into()),
    };
    println!(
        "{}",
        serde_json::to_string(&json!({
            "kind": "development-screen-not-certified", "op": "cold-construction",
            "structure": structure, "scale": scale,
            "triangles": mesh.triangle_count(), "vertices": mesh.vertex_count(),
            "first_ms": timing.first_ms, "repeat_ms": timing.repeat_ms,
            "first_page_faults": timing.first_page_faults,
            "repeat_page_faults": timing.repeat_page_faults,
            "receipt_sha256": timing.receipt.as_ref().map(|receipt| &receipt.0),
            "receipt_text_bytes": timing.receipt.as_ref().map(|receipt| receipt.1),
        }))?
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

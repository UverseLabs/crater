//! Frozen planar-sheet CPU thickening producer. No output-quality certification.
use crater::Mesh;
use crater::offset::{
    BoundaryWallSeamPolicy, MeshOffsetOptions, OffsetIntersectionPolicy, OffsetOperation,
    ShellPlacement, offset_mesh,
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    error::Error,
    hint::black_box,
    io::{Read, Write},
    time::Instant,
};

const CONTRACT: &str = "planar-sheet-centered-thickening-f32-v1";
const WARMUPS: usize = 20;

struct Fixture {
    cells: u32,
    vertices: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
}

fn fixture(cells: u32) -> Result<Fixture, Box<dyn Error>> {
    if ![8, 32].contains(&cells) {
        return Err("only 8 or 32 cells per axis are admitted".into());
    }
    let side = cells + 1;
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for y in 0..side {
        for x in 0..side {
            vertices.push([
                -1.0 + 2.0 * x as f32 / cells as f32,
                -1.0 + 2.0 * y as f32 / cells as f32,
                0.0,
            ]);
        }
    }
    for y in 0..cells {
        for x in 0..cells {
            let a = y * side + x;
            let b = a + 1;
            let d = a + side;
            let c = d + 1;
            triangles.extend([[a, b, d], [b, c, d]]);
        }
    }
    Ok(Fixture {
        cells,
        vertices,
        triangles,
    })
}

fn mesh_bytes(vertices: &[[f32; 3]], triangles: &[[u32; 3]]) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut bytes = Vec::with_capacity(8 + 12 * (vertices.len() + triangles.len()));
    bytes.extend(u32::try_from(vertices.len())?.to_le_bytes());
    bytes.extend(u32::try_from(triangles.len())?.to_le_bytes());
    for point in vertices {
        for value in point {
            bytes.extend(value.to_bits().to_le_bytes());
        }
    }
    for face in triangles {
        for index in face {
            bytes.extend(index.to_le_bytes());
        }
    }
    Ok(bytes)
}

fn fixture_bytes(source: &Fixture) -> Result<Vec<u8>, Box<dyn Error>> {
    let mesh = mesh_bytes(&source.vertices, &source.triangles)?;
    let mut bytes = b"SFP1".to_vec();
    bytes.extend(&mesh[..8]);
    bytes.extend(0_u32.to_le_bytes()); // Carrier target; unused and frozen zero.
    bytes.extend(0_u32.to_le_bytes()); // Carrier policies; unused and frozen zero.
    bytes.extend(&mesh[8..]);
    Ok(bytes)
}

fn read_fixture(path: &str) -> Result<(Fixture, String), Box<dyn Error>> {
    // Strict byte admission binds all coordinates, winding, indexing, and zero fields.
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(20 + 12 * (1089 + 2048) + 1)
        .read_to_end(&mut bytes)?;
    for cells in [8, 32] {
        let source = fixture(cells)?;
        if bytes == fixture_bytes(&source)? {
            return Ok((source, format!("{:x}", Sha256::digest(&bytes))));
        }
    }
    Err("input is not a frozen 8x8 or 32x32 +Z plain-grid SFP1".into())
}

fn decimal(text: &str, maximum: usize) -> Result<usize, Box<dyn Error>> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err("count must contain ASCII decimal digits".into());
    }
    let count = text.parse::<usize>()?;
    if !(1..=maximum).contains(&count) {
        return Err("count outside bounds".into());
    }
    Ok(count)
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() != 4 {
        return Err("usage: planar-thickening-screen INPUT.sfp SAMPLES OUTPUT.oft THREADS".into());
    }
    let samples = decimal(&args[1], 10_000)?;
    let threads = decimal(&args[3], 32)?;
    let (source, input_sha256) = read_fixture(&args[0])?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let options = MeshOffsetOptions {
        boundary_wall_seams: BoundaryWallSeamPolicy::ShareLayerVertices,
        intersections: OffsetIntersectionPolicy::Unchecked,
        ..MeshOffsetOptions::default()
    };
    let operation = OffsetOperation::ThickenOpenSheets {
        thickness: 0.125,
        placement: ShellPlacement::Centered,
    };
    let mut trace = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[2])?;
    let record_count = u32::try_from(samples + WARMUPS + 1)?;
    let mut trace_hash = Sha256::new();
    let mut header = b"OFT1".to_vec();
    header.extend(record_count.to_le_bytes());
    header.extend(1_u32.to_le_bytes());
    trace.write_all(&header)?;
    trace_hash.update(&header);
    let mut retained: Option<Vec<u8>> = None;
    let mut output_counts = (0, 0);
    let (one_shot_ms, warm_ms) = {
        let mut measure = || -> Result<f64, Box<dyn Error>> {
            // Thread-pool dispatch is outside timing in both engines.
            let (milliseconds, vertices, triangles) = pool.install(|| -> Result<_, String> {
                let start = Instant::now();
                let mesh = Mesh::new(source.vertices.clone(), source.triangles.clone())
                    .map_err(|error| error.to_string())?;
                if mesh.vertex_count() != source.vertices.len()
                    || mesh.triangle_count() != source.triangles.len()
                {
                    return Err("PhotonMesh import changed source vertex/face retention".into());
                }
                for (actual, expected) in mesh.vertices().iter().zip(&source.vertices) {
                    if actual.map(f32::to_bits) != expected.map(f32::to_bits) {
                        return Err("PhotonMesh import changed source coordinate bits".into());
                    }
                }
                for (actual, expected) in mesh.triangles().iter().zip(&source.triangles) {
                    if actual != expected {
                        return Err("PhotonMesh import changed source indexed winding".into());
                    }
                }
                let result =
                    offset_mesh(black_box(&mesh), black_box(operation), black_box(options))
                        .map_err(|error| error.to_string())?;
                let vertices = result.mesh.vertices().to_vec();
                let triangles = result.mesh.triangles().to_vec();
                black_box((&vertices, &triangles));
                Ok((start.elapsed().as_secs_f64() * 1000.0, vertices, triangles))
            })?;
            // Every call owns a fresh mesh. Only evidence storage is deduplicated.
            let encoded = mesh_bytes(&vertices, &triangles)?;
            match &retained {
                Some(first) if *first != encoded => {
                    return Err("fresh output changed byte-for-byte".into());
                }
                Some(_) => {}
                None => {
                    output_counts = (vertices.len(), triangles.len());
                    trace.write_all(&encoded)?;
                    trace_hash.update(&encoded);
                    retained = Some(encoded);
                }
            }
            let reference = 0_u32.to_le_bytes();
            trace.write_all(&reference)?;
            trace_hash.update(reference);
            Ok(milliseconds)
        };
        let one_shot_ms = measure()?;
        for _ in 0..WARMUPS {
            measure()?;
        }
        let mut warm_ms = Vec::with_capacity(samples);
        for _ in 0..samples {
            warm_ms.push(measure()?);
        }
        (one_shot_ms, warm_ms)
    };
    trace.flush()?;
    println!(
        "{}",
        json!({
            "schema":"photonmesh-planar-thickening-screen-1", "contract_id":CONTRACT,
            "evidence_status":"development-not-certified", "publishable":false,
            "library":"photonmesh", "source_state":env!("CRATER_BINARY_SOURCE_STATE"),
            "build_profile":env!("CRATER_BUILD_PROFILE"), "build_flags":env!("CRATER_BUILD_FLAGS"),
            "input_sha256":input_sha256, "cells":source.cells,
            "source_vertices":source.vertices.len(), "source_faces":source.triangles.len(),
            "output_vertices":output_counts.0, "output_faces":output_counts.1,
            "thread_budget":threads, "thickness":0.125, "placement":"centered",
            "boundary_wall_seams":"share-layer-vertices", "intersection_policy":"unchecked",
            "timed_scope":"fresh decoded-array import and retention checks, offset preparation, normals, centered sheet thickening and owned indexed CPU extraction",
            "samples":samples, "untimed_warmup_count":WARMUPS,
            "one_shot_ms":one_shot_ms, "warm_ms":warm_ms,
            "trace_format":"OFT1", "trace_semantics":"deduplicated-full-output-trace",
            "trace_record_count":record_count, "trace_unique_count":1,
            "trace_sha256":format!("{:x}", trace_hash.finalize()),
            "fresh_outputs_compared":record_count, "output_quality_certified":false,
            "exact_result_cache_hits":0,
        })
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

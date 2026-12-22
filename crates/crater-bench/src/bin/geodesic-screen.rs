//! Fresh indexed-mesh edge-geodesic producer. An independent path oracle must
//! audit every trace before these timings can enter the competitor matrix.
use crater::geodesic::{GeodesicOptions, SurfaceGeodesic, SurfacePointProvenance};
use crater::Mesh;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    error::Error,
    hint::black_box,
    io::{Read, Write},
    path::Path,
    time::Instant,
};

struct Fixture {
    vertices: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
}

fn read_u32(bytes: &[u8], offset: &mut usize) -> Result<u32, &'static str> {
    let end = offset.checked_add(4).ok_or("SFP1 offset overflow")?;
    let value = u32::from_le_bytes(
        bytes
            .get(*offset..end)
            .ok_or("truncated SFP1 input")?
            .try_into()
            .unwrap(),
    );
    *offset = end;
    Ok(value)
}

fn decode(bytes: &[u8]) -> Result<Fixture, &'static str> {
    if bytes.len() < 20 || &bytes[..4] != b"SFP1" {
        return Err("invalid SFP1 indexed-mesh carrier");
    }
    let mut offset = 4;
    let vertex_count = read_u32(bytes, &mut offset)? as usize;
    let triangle_count = read_u32(bytes, &mut offset)? as usize;
    let _simplification_target = read_u32(bytes, &mut offset)?;
    let _simplification_policies = read_u32(bytes, &mut offset)?;
    if !(3..=1_000_000).contains(&vertex_count)
        || !(1..=2_000_000).contains(&triangle_count)
        || bytes.len() != 20 + 12 * (vertex_count + triangle_count)
    {
        return Err("SFP1 indexed-mesh size outside bounds");
    }
    let mut vertices = Vec::with_capacity(vertex_count);
    for _ in 0..vertex_count {
        let point = std::array::from_fn(|_| f32::from_bits(read_u32(bytes, &mut offset).unwrap()));
        if point.iter().any(|value| !value.is_finite()) {
            return Err("non-finite SFP1 vertex");
        }
        vertices.push(point);
    }
    let mut triangles = Vec::with_capacity(triangle_count);
    for _ in 0..triangle_count {
        let triangle = std::array::from_fn(|_| read_u32(bytes, &mut offset).unwrap());
        if triangle.iter().any(|&index| index as usize >= vertex_count)
            || triangle[0] == triangle[1]
            || triangle[1] == triangle[2]
            || triangle[2] == triangle[0]
        {
            return Err("invalid SFP1 triangle index");
        }
        triangles.push(triangle);
    }
    Ok(Fixture { vertices, triangles })
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() != 5 {
        return Err("usage: geodesic-screen INPUT.sfp SAMPLES SOURCE TARGET OUTPUT.gft".into());
    }
    let samples: usize = args[1].parse()?;
    let source: u32 = args[2].parse()?;
    let target: u32 = args[3].parse()?;
    if !(1..=10_000).contains(&samples) || Path::new(&args[4]).try_exists()? {
        return Err("samples outside 1..10000 or output already exists".into());
    }
    let mut bytes = Vec::new();
    std::fs::File::open(&args[0])?
        .take(20 + 12 * (1_000_000 + 2_000_000) + 1)
        .read_to_end(&mut bytes)?;
    let input_sha256 = format!("{:x}", Sha256::digest(&bytes));
    let fixture = decode(&bytes)?;
    if source == target
        || source as usize >= fixture.vertices.len()
        || target as usize >= fixture.vertices.len()
    {
        return Err("source and target must be distinct valid vertex indices".into());
    }
    let mut trace = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[4])?;
    trace.write_all(b"GFT1")?;
    trace.write_all(&u32::try_from(samples + 21)?.to_le_bytes())?;
    trace.write_all(&source.to_le_bytes())?;
    trace.write_all(&target.to_le_bytes())?;
    let mut measure = || -> Result<f64, Box<dyn Error>> {
        let start = Instant::now();
        let mesh = Mesh::new(fixture.vertices.clone(), fixture.triangles.clone())?;
        let graph = SurfaceGeodesic::new(black_box(&mesh), GeodesicOptions::default())?;
        let field = graph.distances(black_box(&[source]))?;
        let path = field.shortest_path_to(black_box(target))?;
        let (vertices, distance) = if let Some(path) = path {
            let vertices = path
                .points
                .iter()
                .map(|point| match &point.provenance {
                    SurfacePointProvenance::Vertex { vertex } => Ok(*vertex),
                    _ => Err("edge mode emitted a non-vertex path point"),
                })
                .collect::<Result<Vec<_>, _>>()?;
            (vertices, path.distance)
        } else {
            (Vec::new(), f64::INFINITY)
        };
        black_box((&vertices, distance));
        let milliseconds = start.elapsed().as_secs_f64() * 1_000.0;
        trace.write_all(&u32::try_from(vertices.len())?.to_le_bytes())?;
        trace.write_all(&distance.to_bits().to_le_bytes())?;
        for vertex in &vertices {
            trace.write_all(&vertex.to_le_bytes())?;
        }
        Ok(milliseconds)
    };
    let one_shot_ms = measure()?;
    for _ in 0..20 {
        measure()?;
    }
    let mut warm_ms = Vec::with_capacity(samples);
    for _ in 0..samples {
        warm_ms.push(measure()?);
    }
    trace.flush()?;
    println!(
        "{}",
        json!({
            "schema": "photonmesh-geodesic-screen-1",
            "evidence_status": "development-not-certified",
            "library": "photonmesh",
            "input_sha256": input_sha256,
            "source_vertices": fixture.vertices.len(),
            "source_faces": fixture.triangles.len(),
            "source": source,
            "target": target,
            "samples": samples,
            "one_shot_ms": one_shot_ms,
            "warm_ms": warm_ms,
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

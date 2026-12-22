//! SFP1 to binary-PLY capability probe with optional fresh CPU export timing.
//! Timing requires an independently audited, closed-source campaign.
use crater::mesh_io::{MeshExportOptions, MeshFileFormat, export_mesh};
use crater::Mesh;
use std::error::Error;
use std::hint::black_box;
use std::io::Read;
use std::time::Instant;

fn next_u32(bytes: &[u8], offset: &mut usize) -> Result<u32, &'static str> {
    let end = offset.checked_add(4).ok_or("SFP1 offset overflow")?;
    let chunk = bytes.get(*offset..end).ok_or("truncated SFP1 input")?;
    *offset = end;
    Ok(u32::from_le_bytes(chunk.try_into().unwrap()))
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if !(2..=3).contains(&args.len()) {
        return Err("usage: mesh-interchange-probe INPUT.sfp OUTPUT.ply [SAMPLES]".into());
    }
    let samples = args.get(2).map(|text| text.parse()).transpose()?.unwrap_or(0);
    if samples > 10_000 || (args.len() == 3 && samples == 0) {
        return Err("samples outside 1..10000".into());
    }
    let mut bytes = Vec::new();
    std::fs::File::open(&args[0])?
        .take(20 + 12 * (1_000_000 + 2_000_000) + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() < 20 || &bytes[..4] != b"SFP1" {
        return Err("invalid SFP1 header".into());
    }
    let mut offset = 4;
    let vertices = next_u32(&bytes, &mut offset)? as usize;
    let faces = next_u32(&bytes, &mut offset)? as usize;
    let _unused_target = next_u32(&bytes, &mut offset)?;
    let _unused_policy = next_u32(&bytes, &mut offset)?;
    if !(3..=1_000_000).contains(&vertices)
        || !(1..=2_000_000).contains(&faces)
        || bytes.len() != 20 + 12 * (vertices + faces)
    {
        return Err("SFP1 indexed-mesh size outside bounds".into());
    }
    let mut positions = Vec::with_capacity(vertices);
    for _ in 0..vertices {
        let point = std::array::from_fn(|_| f32::from_bits(next_u32(&bytes, &mut offset).unwrap()));
        if point.iter().any(|value| !value.is_finite()) {
            return Err("non-finite SFP1 coordinate".into());
        }
        positions.push(point);
    }
    let mut triangles = Vec::with_capacity(faces);
    for _ in 0..faces {
        let face = std::array::from_fn(|_| next_u32(&bytes, &mut offset).unwrap());
        if face.iter().any(|&index| index as usize >= vertices) {
            return Err("SFP1 face index out of range".into());
        }
        triangles.push(face);
    }
    let mesh = Mesh::new(positions, triangles)?;
    let encode = || {
        export_mesh(
            black_box(&mesh),
            MeshFileFormat::PlyBinaryLittleEndian,
            MeshExportOptions::default(),
        )
    };
    let start = Instant::now();
    let exported = encode()?;
    let one_shot_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let mut warm_ms = Vec::with_capacity(samples);
    if samples != 0 {
        for index in 0..(20 + samples) {
            let start = Instant::now();
            let next = encode()?;
            let elapsed = start.elapsed().as_secs_f64() * 1_000.0;
            if next.bytes != exported.bytes {
                return Err("non-deterministic PLY output".into());
            }
            if index >= 20 {
                warm_ms.push(elapsed);
            }
        }
    }
    let mut output = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[1])?;
    std::io::Write::write_all(&mut output, &exported.bytes)?;
    println!("{}", serde_json::json!({
        "schema": "photonmesh-ply-export-screen-1",
        "library": "photonmesh",
        "vertices": mesh.vertex_count(),
        "triangles": mesh.triangle_count(),
        "output_bytes": exported.bytes.len(),
        "samples": samples,
        "warmups": if samples == 0 { 0 } else { 20 },
        "one_shot_ms": one_shot_ms,
        "warm_ms": warm_ms,
    }));
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

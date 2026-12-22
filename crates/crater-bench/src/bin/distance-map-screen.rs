//! Prepared CPU unsigned 3D distance-grid producer. A separate exact triangle
//! oracle must validate all voxels before any timing is publishable.
use crater::Mesh;
use crater::distance_map::{
    DistanceMapDomain, DistanceMapProvenance, DistanceMapRequest, DistanceMapSign,
    PreparedDistanceMesh,
};
use serde_json::json;
use std::error::Error;
use std::hint::black_box;
use std::io::{Read, Write};
use std::time::Instant;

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

fn run() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if !(2..=3).contains(&args.len()) {
        return Err("usage: distance-map-screen INPUT.sfp OUTPUT.dmf [SAMPLES]".into());
    }
    let samples: usize = args
        .get(2)
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(0);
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
    let vertices = read_u32(&bytes, &mut offset)? as usize;
    let faces = read_u32(&bytes, &mut offset)? as usize;
    let _target = read_u32(&bytes, &mut offset)?;
    let _policy = read_u32(&bytes, &mut offset)?;
    if !(3..=1_000_000).contains(&vertices)
        || !(1..=2_000_000).contains(&faces)
        || bytes.len() != 20 + 12 * (vertices + faces)
    {
        return Err("SFP1 indexed mesh outside bounds".into());
    }
    let mut points = Vec::with_capacity(vertices);
    for _ in 0..vertices {
        let point = std::array::from_fn(|_| f32::from_bits(read_u32(&bytes, &mut offset).unwrap()));
        if point.iter().any(|value| !value.is_finite()) {
            return Err("nonfinite SFP1 coordinate".into());
        }
        points.push(point);
    }
    let mut triangles = Vec::with_capacity(faces);
    for _ in 0..faces {
        let face = std::array::from_fn(|_| read_u32(&bytes, &mut offset).unwrap());
        if face.iter().any(|&index| index as usize >= vertices)
            || face[0] == face[1]
            || face[1] == face[2]
            || face[2] == face[0]
        {
            return Err("invalid SFP1 triangle indices".into());
        }
        triangles.push(face);
    }
    let mesh = Mesh::new(points, triangles)?;
    let prepared = PreparedDistanceMesh::new(&mesh)?;
    let request = DistanceMapRequest {
        domain: DistanceMapDomain::Explicit {
            min: [-1.5; 3],
            max: [1.5; 3],
        },
        dimensions: [9; 3],
        sign: DistanceMapSign::Unsigned,
        provenance: DistanceMapProvenance::Omit,
        ..DistanceMapRequest::default()
    };
    let produce = || -> Result<Vec<f32>, Box<dyn Error>> {
        Ok(black_box(&prepared).distance_map(request)?.values)
    };
    let start = Instant::now();
    let values = produce()?;
    let one_shot_ms = start.elapsed().as_secs_f64() * 1_000.0;
    if values.len() != 729 {
        return Err("distance grid did not contain 729 voxels".into());
    }
    let mut warm_ms = Vec::with_capacity(samples);
    if samples > 0 {
        for index in 0..20 + samples {
            let start = Instant::now();
            let next = produce()?;
            let elapsed = start.elapsed().as_secs_f64() * 1_000.0;
            if next
                .iter()
                .map(|value| value.to_bits())
                .ne(values.iter().map(|value| value.to_bits()))
            {
                return Err("nondeterministic distance grid".into());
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
    output.write_all(b"DMF1")?;
    output.write_all(&729_u32.to_le_bytes())?;
    for value in values {
        output.write_all(&value.to_bits().to_le_bytes())?;
    }
    println!(
        "{}",
        json!({
            "schema": "photonmesh-distance-map-screen-1", "library": "photonmesh",
            "vertices": vertices, "triangles": faces, "samples": samples,
            "warmups": if samples == 0 { 0 } else { 20 },
            "one_shot_ms": one_shot_ms, "warm_ms": warm_ms,
            "voxels": 729,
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

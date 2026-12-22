//! Narrow native-comparator probe for closed-mesh interior angle defects.
use crater::Mesh;
use crater::curvature::PreparedInteriorAngleDefects;
use serde_json::json;
use std::error::Error;
use std::hint::black_box;
use std::io::Read;
use std::time::Instant;

fn next_u32(bytes: &[u8], offset: &mut usize) -> Result<u32, &'static str> {
    let end = offset.checked_add(4).ok_or("SFP1 offset overflow")?;
    let word = bytes.get(*offset..end).ok_or("truncated SFP1 input")?;
    *offset = end;
    Ok(u32::from_le_bytes(word.try_into().unwrap()))
}

fn read_mesh(path: &str) -> Result<Mesh, Box<dyn Error>> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(20 + 12 * (1_000_000 + 2_000_000) + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() < 20 || &bytes[..4] != b"SFP1" {
        return Err("invalid SFP1 header".into());
    }
    let mut offset = 4;
    let vertex_count = next_u32(&bytes, &mut offset)? as usize;
    let triangle_count = next_u32(&bytes, &mut offset)? as usize;
    let _target = next_u32(&bytes, &mut offset)?;
    let _policy = next_u32(&bytes, &mut offset)?;
    if !(3..=1_000_000).contains(&vertex_count)
        || !(1..=2_000_000).contains(&triangle_count)
        || bytes.len() != 20 + 12 * (vertex_count + triangle_count)
    {
        return Err("SFP1 indexed mesh outside bounds".into());
    }
    let mut vertices = Vec::with_capacity(vertex_count);
    for _ in 0..vertex_count {
        let point = std::array::from_fn(|_| f32::from_bits(next_u32(&bytes, &mut offset).unwrap()));
        if point.iter().any(|value| !value.is_finite()) {
            return Err("nonfinite SFP1 coordinate".into());
        }
        vertices.push(point);
    }
    let mut triangles = Vec::with_capacity(triangle_count);
    for _ in 0..triangle_count {
        let indices = std::array::from_fn(|_| next_u32(&bytes, &mut offset).unwrap());
        if indices.iter().any(|&index| index as usize >= vertex_count)
            || indices[0] == indices[1]
            || indices[1] == indices[2]
            || indices[2] == indices[0]
        {
            return Err("invalid SFP1 triangle".into());
        }
        triangles.push(indices);
    }
    Ok(Mesh::new(vertices, triangles)?)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if !(1..=2).contains(&args.len()) {
        return Err("usage: curvature-probe INPUT.sfp [SAMPLES]".into());
    }
    let input = &args[0];
    let samples = args
        .get(1)
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(0_usize);
    if samples > 10_000 || (args.len() == 2 && samples == 0) {
        return Err("samples outside 1..10000".into());
    }
    let mesh = read_mesh(input)?;
    let topology = mesh.topology_report();
    if !topology.is_closed_manifold() {
        return Err("source is not a closed oriented manifold".into());
    }
    let preparation_start = Instant::now();
    let prepared = PreparedInteriorAngleDefects::new(&mesh)?;
    let preparation_ms = preparation_start.elapsed().as_secs_f64() * 1_000.0;
    let produce = || black_box(&prepared).sample();
    let start = Instant::now();
    let defects = produce();
    let one_shot_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let mut warm_ms = Vec::with_capacity(samples);
    if samples != 0 {
        for index in 0..20 + samples {
            let start = Instant::now();
            let next = produce();
            let elapsed = start.elapsed().as_secs_f64() * 1_000.0;
            if next != defects {
                return Err("nondeterministic angle defects".into());
            }
            if index >= 20 {
                warm_ms.push(elapsed);
            }
        }
    }
    println!(
        "{}",
        json!({
            "schema": "photonmesh-angle-defect-probe-1",
            "library": "photonmesh",
            "vertices": mesh.vertex_count(),
            "triangles": mesh.triangle_count(),
            "angle_defects": defects,
            "preparation_ms": preparation_ms,
            "one_shot_ms": one_shot_ms,
            "warmups": if samples == 0 { 0 } else { 20 },
            "samples": samples,
            "warm_ms": warm_ms,
        })
    );
    Ok(())
}

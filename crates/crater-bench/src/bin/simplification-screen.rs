//! Fresh CPU simplification producer; an external geometry oracle must admit
//! outputs before timings can enter the per-feature competitor matrix.
use crater::{
    Mesh, MeshSimplifyOptions, SimplifyBoundaryPolicy, SimplifyNonManifoldPolicy,
    SimplifyOrientationConflictPolicy, simplify_mesh,
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    error::Error,
    hint::black_box,
    io::{Read, Write},
    path::Path,
    time::Instant,
};

#[cfg(windows)]
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

const ALLOCATOR_SELECTION: &str = if cfg!(windows) {
    "windows-mimalloc"
} else {
    "rust-system"
};

struct Fixture {
    vertices: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    target: usize,
    policies: u32,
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
        return Err("invalid SFP1 header");
    }
    let mut offset = 4;
    let vertices = read_u32(bytes, &mut offset)? as usize;
    let faces = read_u32(bytes, &mut offset)? as usize;
    let target = read_u32(bytes, &mut offset)? as usize;
    let policies = read_u32(bytes, &mut offset)?;
    if !(3..=1_000_000).contains(&vertices)
        || !(1..=2_000_000).contains(&faces)
        || target >= faces
        || policies & !7 != 0
        || bytes.len() != 20 + 12 * (vertices + faces)
    {
        return Err("SFP1 size, target or policy outside bounds");
    }
    let mut points = Vec::with_capacity(vertices);
    let mut triangles = Vec::with_capacity(faces);
    for _ in 0..vertices {
        let point = std::array::from_fn(|_| {
            let bits = read_u32(bytes, &mut offset).unwrap();
            f32::from_bits(bits)
        });
        if point.iter().any(|value: &f32| !value.is_finite()) {
            return Err("non-finite SFP1 vertex");
        }
        points.push(point);
    }
    for _ in 0..faces {
        let face = std::array::from_fn(|_| read_u32(bytes, &mut offset).unwrap());
        if face.iter().any(|&index| index as usize >= vertices)
            || face[0] == face[1]
            || face[1] == face[2]
            || face[2] == face[0]
        {
            return Err("invalid SFP1 triangle indices");
        }
        triangles.push(face);
    }
    Ok(Fixture {
        vertices: points,
        triangles,
        target,
        policies,
    })
}

fn write_mesh(
    writer: &mut impl Write,
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
) -> Result<(), Box<dyn Error>> {
    writer.write_all(&u32::try_from(vertices.len())?.to_le_bytes())?;
    writer.write_all(&u32::try_from(triangles.len())?.to_le_bytes())?;
    for point in vertices {
        for value in point {
            writer.write_all(&value.to_bits().to_le_bytes())?;
        }
    }
    for face in triangles {
        for index in face {
            writer.write_all(&index.to_le_bytes())?;
        }
    }
    Ok(())
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() != 3 {
        return Err("usage: simplification-screen INPUT.sfp SAMPLES OUTPUT.sft".into());
    }
    let samples: usize = args[1].parse()?;
    if !(1..=10_000).contains(&samples) || Path::new(&args[2]).try_exists()? {
        return Err("samples outside 1..10000 or output already exists".into());
    }
    let mut bytes = Vec::new();
    std::fs::File::open(&args[0])?
        .take(20 + 12 * (1_000_000 + 2_000_000) + 1)
        .read_to_end(&mut bytes)?;
    let input_sha256 = format!("{:x}", Sha256::digest(&bytes));
    let fixture = decode(&bytes)?;
    let mut options = MeshSimplifyOptions::triangle_count(fixture.target);
    if fixture.policies & 1 != 0 {
        options.boundary = SimplifyBoundaryPolicy::Allow;
    }
    if fixture.policies & 2 != 0 {
        options.non_manifold = SimplifyNonManifoldPolicy::Allow;
    }
    if fixture.policies & 4 != 0 {
        options.orientation_conflicts = SimplifyOrientationConflictPolicy::Allow;
    }
    let mut trace = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[2])?;
    trace.write_all(b"SFT1")?;
    trace.write_all(&u32::try_from(samples + 21)?.to_le_bytes())?;
    let mut measure = || -> Result<f64, Box<dyn Error>> {
        let start = Instant::now();
        let source = Mesh::new(fixture.vertices.clone(), fixture.triangles.clone())?;
        // Observe the complete public result before selecting geometry so
        // ThinLTO must materialize the report and provenance inside the timer.
        let result = black_box(simplify_mesh(black_box(&source), black_box(options))?);
        // Match the native adapter's timed owned CPU output extraction.
        let output_vertices = result.mesh.vertices().to_vec();
        let output_triangles = result.mesh.triangles().to_vec();
        black_box((&output_vertices, &output_triangles));
        let milliseconds = start.elapsed().as_secs_f64() * 1_000.0;
        write_mesh(&mut trace, &output_vertices, &output_triangles)?;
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
            "schema": "photonmesh-simplification-screen-1",
            "evidence_status": "development-not-certified",
            "library": "photonmesh",
            "algorithm": if cfg!(feature = "experimental-simplify-midpoint") {
                "midpoint-qem-ranking-original-qem-placement"
            } else {
                "quadric-error-ranking-original-qem-placement"
            },
            "rich_output_observed": true,
            "timed_scope": "fresh-source-full-rich-simplification-and-owned-mesh-extraction",
            "binary_source_state": env!("CRATER_BINARY_SOURCE_STATE"),
            "build_profile": env!("CRATER_BUILD_PROFILE"),
            "build_flags": env!("CRATER_BUILD_FLAGS"),
            "allocator_selection": ALLOCATOR_SELECTION,
            "thread_policy": "single-thread",
            "driver_threads": 1,
            "input_sha256": input_sha256,
            "source_faces": fixture.triangles.len(),
            "target_faces": fixture.target,
            "policies": fixture.policies,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn valid() -> Vec<u8> {
        let mut bytes = b"SFP1".to_vec();
        for value in [4_u32, 4, 2, 0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for point in [
            [-0.0_f32, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ] {
            for value in point {
                bytes.extend_from_slice(&value.to_bits().to_le_bytes());
            }
        }
        for triangle in [[0_u32, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]] {
            for value in triangle {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        bytes
    }

    #[test]
    fn frozen_input_parser_preserves_exact_coordinates_and_policies() {
        let mut bytes = valid();
        bytes[16..20].copy_from_slice(&7_u32.to_le_bytes());
        let fixture = decode(&bytes).unwrap();
        assert_eq!(fixture.vertices.len(), 4);
        assert_eq!(fixture.triangles[0], [0, 2, 1]);
        assert_eq!(fixture.vertices[0][0].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(fixture.target, 2);
        assert_eq!(fixture.policies, 7);
    }

    #[test]
    fn parser_rejects_truncation_extension_invalid_counts_target_and_policy() {
        let bytes = valid();
        for length in 0..bytes.len() {
            assert!(decode(&bytes[..length]).is_err());
        }
        let mut extended = bytes.clone();
        extended.push(0);
        assert!(decode(&extended).is_err());
        for (offset, value) in [
            (4, 2_u32),
            (4, u32::MAX),
            (8, 0),
            (8, u32::MAX),
            (12, 4),
            (16, 8),
        ] {
            let mut malformed = bytes.clone();
            malformed[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            assert!(decode(&malformed).is_err());
        }
    }

    #[test]
    fn parser_rejects_nonfinite_positions_and_invalid_triangle_indices() {
        let bytes = valid();
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut malformed = bytes.clone();
            malformed[20..24].copy_from_slice(&value.to_bits().to_le_bytes());
            assert!(decode(&malformed).is_err());
        }
        for value in [4_u32, 0] {
            let mut malformed = bytes.clone();
            malformed[72..76].copy_from_slice(&value.to_le_bytes());
            assert!(decode(&malformed).is_err());
        }
    }
}

//! `sfp1-export SCALE OUTPUT.sfp`: the screens' deformed sphere (SCALE =
//! small | medium | huge | giant) as an SFP1 fixture for native competitor
//! adapters (header `SFP1`, vertex and face counts, two zero words, f32 xyz,
//! u32 triangles, little endian).
use std::io::Write;

use crater::primitives;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [scale, output] = args.as_slice() else {
        return Err("usage: sfp1-export SCALE OUTPUT.sfp".into());
    };
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let mut bytes = Vec::with_capacity(20 + 12 * (mesh.vertex_count() + mesh.triangle_count()));
    bytes.extend_from_slice(b"SFP1");
    for word in [mesh.vertex_count() as u32, mesh.triangle_count() as u32, 0, 0] {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    for vertex in mesh.vertices() {
        for value in vertex {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    for triangle in mesh.triangles() {
        for index in triangle {
            bytes.extend_from_slice(&index.to_le_bytes());
        }
    }
    std::fs::File::create_new(output)?.write_all(&bytes)?;
    Ok(())
}

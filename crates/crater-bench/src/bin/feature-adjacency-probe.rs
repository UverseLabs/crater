//! Correctness-only native adjacency projection; no timings or performance claims.
use std::io::{self, Read};

use crater::{Mesh, MeshAdjacency};

fn count(tokens: &mut std::str::SplitWhitespace<'_>, maximum: u32) -> Result<u32, String> {
    let token = tokens.next().ok_or("truncated input")?;
    if token.is_empty() || !token.bytes().all(|b| b.is_ascii_digit()) {
        return Err("invalid unsigned input".into());
    }
    let value: u32 = token.parse().map_err(|_| "invalid unsigned input")?;
    if value > maximum {
        return Err("resource limit or invalid source ID".into());
    }
    Ok(value)
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args_os().len() != 1 {
        return Err("probe takes stdin only".into());
    }
    let mut input = String::new();
    io::stdin().take(8_000_001).read_to_string(&mut input)?;
    if input.len() > 8_000_000 {
        return Err("input too large".into());
    }
    let mut tokens = input.split_whitespace();
    let vertices = count(&mut tokens, 10_000)?;
    let faces = count(&mut tokens, 100_000)?;
    if vertices == 0 || faces == 0 {
        return Err("nonempty indexed mesh required".into());
    }
    let mut triangles = Vec::with_capacity(faces as usize);
    for _ in 0..faces {
        triangles.push([
            count(&mut tokens, vertices - 1)?,
            count(&mut tokens, vertices - 1)?,
            count(&mut tokens, vertices - 1)?,
        ]);
    }
    if tokens.next().is_some() {
        return Err("trailing input".into());
    }
    let mesh = Mesh::new(
        (0..vertices).map(|id| [id as f32, 0.0, 0.0]).collect(),
        triangles,
    )?;
    let adjacency = MeshAdjacency::build(&mesh)?;
    let mut offsets = vec![0u64];
    let mut face_ids = Vec::with_capacity(faces as usize * 3);
    for edge in 0..adjacency.edges().len() {
        // Extract native adjacency only, never reconstruct missing uses from
        // source triangles or deduplicate repeated incidences.
        let mut block = adjacency
            .edge_incidents(edge as u32)
            .expect("native edge exists")
            .triangles()
            .to_vec();
        block.sort_unstable();
        face_ids.extend(block);
        offsets.push(face_ids.len() as u64);
    }
    println!(
        "{}",
        serde_json::json!({
            "schema":"boolcompute-adjacency-probe-1", "library":"boolcompute",
            "source_vertices":vertices, "source_faces":faces,
            "native_edge_count":adjacency.edges().len(), "edges":adjacency.edges(),
            "offsets":offsets, "face_ids":face_ids,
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

//! Correctness-only shared-topology neighborhood probe, never a timing lane.
use std::io::{self, Read};

use crater::Mesh;
use crater::neighborhood::{
    KRingSelection, NeighborhoodLimits, NeighborhoodOptions, VertexNeighborhoodIndex,
};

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
    let vertices = count(&mut tokens, 10000)?;
    let faces = count(&mut tokens, 100000)?;
    let rings = count(&mut tokens, 8)?;
    let inclusive = count(&mut tokens, 1)? != 0;
    if vertices == 0 || faces == 0 {
        return Err("empty mesh unsupported by shared contract".into());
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
        (0..vertices).map(|v| [v as f32, 0.0, 0.0]).collect(),
        triangles,
    )?;
    let limits = NeighborhoodLimits::default();
    let prepared = VertexNeighborhoodIndex::new(&mesh, limits)?;
    let result = prepared.all_k_ring_neighborhoods(
        rings,
        KRingSelection::Within,
        NeighborhoodOptions {
            include_center: inclusive,
        },
        limits,
    )?;
    let neighbors: Vec<_> = (0..vertices)
        .map(|v| {
            result
                .neighbor_vertices(v)
                .expect("all source vertices retained")
        })
        .collect();
    println!(
        "{}",
        serde_json::json!({
            "schema": "boolcompute-neighborhood-probe-1", "library": "boolcompute",
            "rings": rings, "include_center": inclusive, "neighbors": neighbors,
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

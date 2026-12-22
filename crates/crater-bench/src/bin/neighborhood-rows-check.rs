//! `neighborhood-rows-check SCALE RADIUS ROWS`: compares a competitor's
//! all-vertex neighbor rows (u64 vertex count, then per vertex a u32 count
//! and sorted u32 ids, center excluded) with
//! `VertexNeighborhoodIndex::all_euclidean_neighborhoods`.
use crater::neighborhood::{NeighborhoodLimits, NeighborhoodOptions, VertexNeighborhoodIndex};
use crater::primitives;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [scale, radius, path] = args.as_slice() else {
        return Err("usage: neighborhood-rows-check SCALE RADIUS ROWS".into());
    };
    let radius: f64 = radius.parse()?;
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let limits = NeighborhoodLimits::default();
    let expected = VertexNeighborhoodIndex::new(&mesh, limits)?.all_euclidean_neighborhoods(
        radius,
        NeighborhoodOptions::default(),
        limits,
    )?;
    let bytes = std::fs::read(path)?;
    let word = |offset: usize| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
    let count = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    if count != expected.vertex_count() {
        return Err(format!("{count} rows, expected {}", expected.vertex_count()).into());
    }
    let (mut offset, mut differing) = (8, 0usize);
    for vertex in 0..count {
        let length = word(offset) as usize;
        offset += 4;
        let row: Vec<u32> = (0..length).map(|i| word(offset + 4 * i)).collect();
        offset += 4 * length;
        if row.as_slice() != expected.neighbor_vertices(vertex as u32).unwrap() {
            differing += 1;
        }
    }
    println!(
        "{scale}: {differing} of {count} rows differ ({} entries)",
        expected.entry_count()
    );
    Ok(())
}

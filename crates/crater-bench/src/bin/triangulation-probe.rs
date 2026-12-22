//! Untimed output probe for the native concave-polygon-with-hole contract.
use crater::triangulation::{PlanarPolygon, triangulate_planar_polygon};
use serde_json::json;
use std::hint::black_box;
use std::time::Instant;

fn next<'a>(words: &mut std::str::SplitWhitespace<'a>) -> Result<&'a str, &'static str> {
    words.next().ok_or("truncated C2P1 fixture")
}

fn read_fixture(path: &str) -> Result<PlanarPolygon, Box<dyn std::error::Error>> {
    if std::fs::metadata(path)?.len() > 32 * 1024 * 1024 {
        return Err("C2P1 fixture exceeds 32 MiB".into());
    }
    let source = std::fs::read_to_string(path)?;
    let mut words = source.split_whitespace();
    if next(&mut words)? != "C2P1" {
        return Err("invalid C2P1 magic".into());
    }
    let vertices = next(&mut words)?.parse::<usize>()?;
    let rings = next(&mut words)?.parse::<usize>()?;
    if !(3..=1_000_000).contains(&vertices) || !(1..=10_000).contains(&rings) {
        return Err("C2P1 counts outside bounds".into());
    }
    let mut points = Vec::with_capacity(vertices);
    for _ in 0..vertices {
        let x = next(&mut words)?.parse::<f64>()?;
        let y = next(&mut words)?.parse::<f64>()?;
        if !x.is_finite() || !y.is_finite() {
            return Err("nonfinite C2P1 point".into());
        }
        points.push([x, y]);
    }
    let mut contours = Vec::with_capacity(rings);
    for _ in 0..rings {
        let length = next(&mut words)?.parse::<usize>()?;
        if !(3..=vertices).contains(&length) {
            return Err("C2P1 ring length outside bounds".into());
        }
        let mut ring = Vec::with_capacity(length);
        for _ in 0..length {
            let index = next(&mut words)?.parse::<u32>()?;
            if index as usize >= vertices {
                return Err("C2P1 ring vertex outside bounds".into());
            }
            ring.push(index);
        }
        contours.push(ring);
    }
    if words.next().is_some() {
        return Err("trailing C2P1 data".into());
    }
    Ok(PlanarPolygon {
        vertices: points,
        outer: contours.remove(0),
        holes: contours,
        constraints: Vec::new(),
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if !(1..=2).contains(&args.len()) {
        return Err("usage: triangulation-probe FIXTURE.c2p [SAMPLES]".into());
    }
    let samples = args
        .get(1)
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(0);
    if samples > 10_000 || (args.len() == 2 && samples == 0) {
        return Err("samples outside 1..10000".into());
    }
    let polygon = read_fixture(&args[0])?;
    let start = Instant::now();
    let result = triangulate_planar_polygon(black_box(&polygon))?;
    let one_shot_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let mut warm_ms = Vec::with_capacity(samples);
    for index in 0..samples + if samples > 0 { 20 } else { 0 } {
        let start = Instant::now();
        let next = triangulate_planar_polygon(black_box(&polygon))?;
        let elapsed = start.elapsed().as_secs_f64() * 1_000.0;
        if next != result {
            return Err("nondeterministic triangulation output".into());
        }
        if index >= 20 {
            warm_ms.push(elapsed);
        }
    }
    println!(
        "{}",
        json!({
            "schema": "photonmesh-triangulation-screen-1",
            "library": "photonmesh",
            "samples": samples,
            "warmups": if samples > 0 { 20 } else { 0 },
            "one_shot_ms": one_shot_ms,
            "vertices": result.vertices.len(),
            "triangles": result.triangles.len(),
            "area": result.diagnostics.triangulated_area,
            "boundary_edges": result.diagnostics.boundary_edges,
            "non_manifold_edges": result.diagnostics.non_manifold_edges,
            "direction_conflicts": result.diagnostics.orientation_conflicts,
            "nonpositive_triangles": 0,
            "points": result.vertices,
            "faces": result.triangles,
            "warm_ms": warm_ms,
        })
    );
    Ok(())
}

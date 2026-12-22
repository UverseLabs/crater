//! Untimed frozen dense-volume capture for independent geometry admission.
use crater::level_set::{LevelSetGrid, LevelSetOptions, PreparedLevelSet};
use crater::{Bounds, Vec3};
use sha2::{Digest, Sha256};
use std::{error::Error, fs, io::Write};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: level-set-dense-probe INPUT.f32le CELLS OUTPUT.json".into());
    }
    let cells: u32 = args[1].parse()?;
    if ![32, 64].contains(&cells) {
        return Err("only frozen 32/64-cell grids are admitted".into());
    }
    let grid = LevelSetGrid::from_dimensions(
        Bounds::new(Vec3::splat(-1.0), Vec3::splat(1.0)),
        [cells + 1; 3],
    )?;
    let bytes = fs::read(&args[0])?;
    if bytes.len() != grid.sample_count() * 4 {
        return Err("frozen sample byte count mismatch".into());
    }
    let samples: Vec<f64> = bytes
        .chunks_exact(4)
        .map(|chunk| f64::from(f32::from_le_bytes(chunk.try_into().expect("four bytes"))))
        .collect();
    let options = LevelSetOptions::default();
    let prepared = PreparedLevelSet::from_dense_samples(grid, &samples, options.limits)?;
    let result = prepared.extract(options)?;
    let payload = serde_json::json!({
        "schema": "photonmesh-dense-level-set-geometry-probe-1",
        "library": "photonmesh",
        "input_sha256": format!("{:x}", Sha256::digest(&bytes)),
        "cells": cells,
        "positions": result.mesh.vertices(),
        "triangles": result.mesh.triangles(),
        "timing_permitted": false,
        "quality_certified": false,
    });
    let mut output = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[2])?;
    output.write_all(&serde_json::to_vec(&payload)?)?;
    println!(
        "{}",
        serde_json::json!({"vertices":result.mesh.vertex_count(),
            "triangles":result.mesh.triangle_count(),
            "closed_manifold":result.topology.is_closed_manifold(),
            "timing_permitted":false})
    );
    Ok(())
}

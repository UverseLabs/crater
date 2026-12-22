//! Correctness-only paired-point fit; not a performance producer.
use crater::{
    Vec3,
    registration::{ReflectionHandling, RigidFitOptions, fit_rigid_correspondences},
};
use std::{
    error::Error,
    io::{self, Read},
};

fn main() -> Result<(), Box<dyn Error>> {
    if std::env::args_os().len() != 1 {
        return Err("probe takes stdin only".into());
    }
    let mut text = String::new();
    io::stdin().take(2_000_001).read_to_string(&mut text)?;
    if text.len() > 2_000_000 {
        return Err("input too large".into());
    }
    let mut fields = text.split_whitespace();
    let count_text = fields.next().ok_or("missing count")?;
    if !count_text.bytes().all(|b| b.is_ascii_digit()) {
        return Err("invalid count".into());
    }
    let count: usize = count_text.parse()?;
    if !(3..=4096).contains(&count) {
        return Err("count must be 3..4096".into());
    }
    let mut source = Vec::with_capacity(count);
    let mut target = Vec::with_capacity(count);
    for _ in 0..count {
        let mut read_point = || -> Result<Vec3, Box<dyn Error>> {
            let mut point = [0.0_f32; 3];
            for value in &mut point {
                *value = fields.next().ok_or("truncated input")?.parse()?;
                if !value.is_finite() {
                    return Err("invalid finite f32 coordinate".into());
                }
            }
            Ok(Vec3::from(point))
        };
        source.push(read_point()?);
        target.push(read_point()?);
    }
    if fields.next().is_some() {
        return Err("trailing input".into());
    }
    let fit = fit_rigid_correspondences(
        &source,
        &target,
        None,
        RigidFitOptions {
            reflection_handling: ReflectionHandling::ClosestProperRotation,
            ..RigidFitOptions::default()
        },
    )?;
    let columns = fit.transform.to_cols_array_2d();
    let matrix: Vec<f32> = (0..4)
        .flat_map(|row| columns.iter().map(move |col| col[row]))
        .collect();
    if !matrix.iter().all(|v| v.is_finite()) {
        return Err("nonfinite output".into());
    }
    println!(
        "{}",
        serde_json::json!({"schema":"photonmesh-rigid-fit-probe-1", "library":"photonmesh", "count":count, "matrix_layout":"row-major-f32", "matrix":matrix})
    );
    Ok(())
}

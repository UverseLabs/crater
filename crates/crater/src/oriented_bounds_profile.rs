//! Ignored diagnostics of fresh witness-rich and geometry-only PCA phases.
//!
//! Parent executor only: supply PHOTONMESH_BOUNDS_PROFILE_INPUT pointing to the
//! certified campaign's OBP1 file, select this exact ignored test, and use one
//! test thread with no concurrent tests/builds/benchmarks. Optional
//! PHOTONMESH_BOUNDS_PROFILE_ITERATIONS is 1..10000 (default 1000).
//!
//! This is not comparison evidence: phase timers and black-box barriers alter
//! optimization and total cost. Every sample is retained; medians use nearest
//! rank, with no warmup exclusion or outlier removal. Do not sum phase medians
//! and report that sum as the independently measured public-call latency.

use super::*;
use std::{
    error::Error,
    hint::black_box,
    io::Read,
    time::{Duration, Instant},
};

const PHASE_NAMES: [&str; 8] = [
    "validation_index_setup",
    "sort_point_indices",
    "stable_anchor",
    "affine_analysis",
    "covariance",
    "principal_axes",
    "evaluate_frame_rich_output",
    "drop_sorted_indices",
];

fn load_points() -> Result<Vec<[f32; 3]>, Box<dyn Error>> {
    const MAX_POINTS: usize = 1_000_000;
    const MAX_BYTES: usize = 12 + MAX_POINTS * 12;
    let path = std::env::var_os("PHOTONMESH_BOUNDS_PROFILE_INPUT")
        .ok_or("set PHOTONMESH_BOUNDS_PROFILE_INPUT to a certified OBP1 input")?;
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(MAX_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() < 12 || &bytes[..4] != b"OBP1" {
        return Err("invalid OBP1 input header".into());
    }
    let count = u64::from_le_bytes(bytes[4..12].try_into()?);
    if !(4..=MAX_POINTS as u64).contains(&count) || bytes.len() != 12 + count as usize * 12 {
        return Err("invalid OBP1 input count or length".into());
    }
    let points: Vec<[f32; 3]> = bytes[12..]
        .chunks_exact(12)
        .map(|point| {
            std::array::from_fn(|axis| {
                f32::from_le_bytes(point[axis * 4..axis * 4 + 4].try_into().unwrap())
            })
        })
        .collect();
    if points.iter().flatten().any(|value| !value.is_finite()) {
        return Err("nonfinite OBP1 point".into());
    }
    Ok(points)
}

// Match the borrowed one-shot path's finite validation and index allocation.
// The prepared/owned API has a different setup cost and is not modeled here.
fn setup(points: &[[f32; 3]]) -> OrientedBoundsResult<Vec<usize>> {
    validate_points(points)?;
    let mut indices = Vec::new();
    reserve_exact(&mut indices, points.len(), "sorted point indices")?;
    indices.extend(0..points.len());
    Ok(indices)
}

fn timed<T>(operation: impl FnOnce() -> T) -> (T, Duration) {
    let start = Instant::now();
    let result = black_box(operation());
    let duration = start.elapsed();
    (result, duration)
}

fn append_witness_bits(bits: &mut Vec<u64>, witnesses: &[Option<SupportWitness>]) {
    for witness in witnesses.iter().flatten() {
        bits.extend(
            witness
                .position
                .map(|coordinate| u64::from(coordinate.to_bits())),
        );
        bits.push(witness.projection.to_bits());
    }
}

fn rich_float_bits(bounds: &OrientedBox) -> Vec<u64> {
    let mut bits = Vec::with_capacity(96);
    bits.extend(bounds.center.map(f64::to_bits));
    for axis in bounds.axes {
        bits.extend(axis.map(f64::to_bits));
    }
    bits.extend(bounds.half_extents.map(f64::to_bits));
    bits.extend([
        bounds.volume.to_bits(),
        bounds.surface_area.to_bits(),
        bounds.footprint_area.to_bits(),
        bounds.length.to_bits(),
    ]);
    append_witness_bits(&mut bits, &bounds.support_witnesses);
    if let Some(planar) = &bounds.planar_bounds {
        bits.extend(planar.center.map(f64::to_bits));
        for axis in planar.axes {
            bits.extend(axis.map(f64::to_bits));
        }
        bits.extend(planar.half_extents.map(f64::to_bits));
        bits.push(planar.area.to_bits());
        append_witness_bits(&mut bits, &planar.support_witnesses);
    }
    bits
}

fn median_microseconds(samples: &[Duration]) -> f64 {
    let mut ordered = samples.to_vec();
    ordered.sort_unstable();
    ordered[(ordered.len() - 1) / 2].as_secs_f64() * 1_000_000.0
}

#[test]
#[ignore = "parent-only serialized diagnostic; set PHOTONMESH_BOUNDS_PROFILE_INPUT"]
fn profile_certified_pca_phases() -> Result<(), Box<dyn Error>> {
    let points = load_points()?;
    let iterations = match std::env::var("PHOTONMESH_BOUNDS_PROFILE_ITERATIONS") {
        Ok(value) => value.parse::<usize>()?,
        Err(std::env::VarError::NotPresent) => 1000,
        Err(error) => return Err(error.into()),
    };
    if !(1..=10_000).contains(&iterations) {
        return Err("PHOTONMESH_BOUNDS_PROFILE_ITERATIONS must be 1..10000".into());
    }
    let mut phases: [Vec<Duration>; 8] = std::array::from_fn(|_| Vec::with_capacity(iterations));
    let mut full_samples = Vec::with_capacity(iterations);

    for iteration in 0..iterations {
        let (indices, setup_time) = timed(|| setup(black_box(&points)));
        let mut indices = indices?;
        let ((), sort_time) =
            timed(|| sort_point_indices(black_box(&points), black_box(&mut indices)));
        let (anchor, anchor_time) =
            timed(|| stable_anchor(black_box(&points), black_box(&indices)));
        let ((dimension, planar_normal), affine_time) =
            timed(|| affine_analysis(black_box(&points), black_box(&indices)));
        let (matrix, covariance_time) =
            timed(|| covariance(black_box(&points), black_box(&indices), black_box(anchor)));
        let (axes, axes_time) = timed(|| principal_axes(black_box(matrix)));
        let (reconstructed, projection_time) = timed(|| {
            evaluate_frame(
                black_box(&points),
                black_box(&indices),
                anchor,
                axes,
                dimension,
                planar_normal,
                FrameProvenance::PrincipalAxes,
            )
        });
        let ((), drop_time) = timed(|| drop(indices));
        let (full, full_time) =
            timed(|| oriented_bounds(black_box(&points), BoundsMethod::PrincipalAxes));
        let full = full?;

        // Both timers have stopped. Equality covers enums, Option structure,
        // witness indices and positions; the bit comparison additionally checks
        // every nested f32/f64 zero sign. No formatting/hashing runs in timers.
        assert_eq!(
            reconstructed, full,
            "rich output mismatch at iteration {iteration}"
        );
        assert_eq!(
            rich_float_bits(&reconstructed),
            rich_float_bits(&full),
            "rich floating bits differ at iteration {iteration}",
        );
        for (samples, duration) in phases.iter_mut().zip([
            setup_time,
            sort_time,
            anchor_time,
            affine_time,
            covariance_time,
            axes_time,
            projection_time,
            drop_time,
        ]) {
            samples.push(duration);
        }
        full_samples.push(full_time);
    }

    eprintln!(
        "PCA phase diagnostic only: points={}, samples={}, exact rich comparisons={}; no discarded samples",
        points.len(),
        iterations,
        iterations,
    );
    for (name, samples) in PHASE_NAMES.iter().zip(&phases) {
        eprintln!("{name}: median_us={:.6}", median_microseconds(samples));
    }
    eprintln!(
        "full_public_call: median_us={:.6}",
        median_microseconds(&full_samples)
    );
    eprintln!(
        "Phase timers alter total cost; phase medians are not an equivalent-operation speed claim."
    );
    Ok(())
}

// Diagnostic copy of the geometry-only public path. Keep its arithmetic in
// the same source order and compare every reconstructed box with a fresh
// public call; this is only a phase locator, not a competing implementation.
fn geometry_reductions(points: &[[f32; 3]]) -> ([f64; 3], [[f64; 3]; 3]) {
    let anchor = points[0].map(f64::from);
    let mut mean_sum = [0.0; 3];
    let mut second_moment = [[0.0; 3]; 3];
    let mut max_delta = 0.0_f64;
    for point in points {
        assert!(point.iter().all(|value| value.is_finite()));
        let delta = sub(point.map(f64::from), anchor);
        max_delta = max_delta.max(delta[0].abs().max(delta[1].abs()).max(delta[2].abs()));
        for row in 0..3 {
            mean_sum[row] += delta[row];
            for column in row..3 {
                second_moment[row][column] += delta[row] * delta[column];
            }
        }
    }
    let mut covariance = [[0.0; 3]; 3];
    if max_delta != 0.0 {
        let reciprocal = 1.0 / points.len() as f64;
        let inverse_scale = max_delta.recip();
        let mean = mean_sum.map(|sum| sum * reciprocal * inverse_scale);
        let mut unstable = false;
        for row in 0..3 {
            for column in row..3 {
                let raw = second_moment[row][column] * reciprocal * inverse_scale * inverse_scale;
                let centered = raw - mean[row] * mean[column];
                covariance[row][column] = centered;
                covariance[column][row] = centered;
                if row == column && raw > 0.0 && centered < raw * 1.0e-10 {
                    unstable = true;
                }
            }
        }
        if unstable {
            covariance = covariance_source_order(points, anchor);
        }
    }
    (anchor, covariance)
}

fn geometry_supports(points: &[[f32; 3]], anchor: [f64; 3], axes: [[f64; 3]; 3]) -> PcaGeometryBox {
    let mut support_min = [f64::INFINITY; 3];
    let mut support_max = [f64::NEG_INFINITY; 3];
    for point in points {
        let delta = sub(point.map(f64::from), anchor);
        for axis in 0..3 {
            let projection = dot(delta, axes[axis]);
            support_min[axis] = support_min[axis].min(projection);
            support_max[axis] = support_max[axis].max(projection);
        }
    }
    let midpoint: [f64; 3] =
        std::array::from_fn(|axis| support_min[axis] * 0.5 + support_max[axis] * 0.5);
    PcaGeometryBox {
        center: add(
            anchor,
            add(
                scale(axes[0], midpoint[0]),
                add(scale(axes[1], midpoint[1]), scale(axes[2], midpoint[2])),
            ),
        ),
        axes,
        half_extents: std::array::from_fn(|axis| (support_max[axis] - support_min[axis]) * 0.5),
    }
}

#[test]
#[ignore = "parent-only serialized diagnostic; set PHOTONMESH_BOUNDS_PROFILE_INPUT"]
fn profile_certified_geometry_pca_phases() -> Result<(), Box<dyn Error>> {
    let points = load_points()?;
    let iterations = match std::env::var("PHOTONMESH_BOUNDS_PROFILE_ITERATIONS") {
        Ok(value) => value.parse::<usize>()?,
        Err(std::env::VarError::NotPresent) => 1000,
        Err(error) => return Err(error.into()),
    };
    if !(1..=10_000).contains(&iterations) {
        return Err("PHOTONMESH_BOUNDS_PROFILE_ITERATIONS must be 1..10000".into());
    }
    let mut reductions = Vec::with_capacity(iterations);
    let mut eigen = Vec::with_capacity(iterations);
    let mut supports = Vec::with_capacity(iterations);
    let mut full_samples = Vec::with_capacity(iterations);
    for iteration in 0..iterations {
        let ((anchor, matrix), reduction_time) = timed(|| geometry_reductions(black_box(&points)));
        let (axes, eigen_time) = timed(|| principal_axes(black_box(matrix)));
        let (reconstructed, support_time) =
            timed(|| geometry_supports(black_box(&points), black_box(anchor), black_box(axes)));
        let (full, full_time) = timed(|| pca_box_geometry(black_box(&points)));
        let full = full?;
        assert_eq!(
            reconstructed, full,
            "geometry mismatch at iteration {iteration}"
        );
        assert_eq!(format!("{reconstructed:?}"), format!("{full:?}"));
        reductions.push(reduction_time);
        eigen.push(eigen_time);
        supports.push(support_time);
        full_samples.push(full_time);
    }
    eprintln!(
        "Geometry PCA phase diagnostic only: points={}, samples={}, exact box comparisons={}; no discarded samples",
        points.len(),
        iterations,
        iterations,
    );
    for (name, samples) in [
        ("validate_moments_covariance", &reductions),
        ("principal_axes", &eigen),
        ("support_projection", &supports),
        ("full_public_call", &full_samples),
    ] {
        eprintln!("{name}: median_us={:.6}", median_microseconds(samples));
    }
    eprintln!(
        "Phase timers alter total cost; phase medians are not an equivalent-operation speed claim."
    );
    Ok(())
}

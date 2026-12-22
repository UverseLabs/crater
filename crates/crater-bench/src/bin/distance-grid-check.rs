//! `distance-grid-check SCALE DIM VALUES.f32 [unsigned|oriented-sheet]`:
//! compares a competitor's distance grid (f32 little endian, X fastest, the
//! distance-map-gpu-screen domain) with the f64-exact CPU distance map. The
//! magnitudes are always compared; with `oriented-sheet` the signs are also
//! counted against the CPU OrientedSheet map wherever |CPU| exceeds
//! 1e-5 x diagonal.
use crater::distance_map::{
    DistanceMapDomain, DistanceMapLimits, DistanceMapRequest, DistanceMapSign,
    PreparedDistanceMesh,
};
use crater::primitives;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (scale, dim, path, sign) = match args.as_slice() {
        [scale, dim, path] => (scale, dim, path, DistanceMapSign::Unsigned),
        [scale, dim, path, sign] if sign == "unsigned" => {
            (scale, dim, path, DistanceMapSign::Unsigned)
        }
        [scale, dim, path, sign] if sign == "oriented-sheet" => {
            (scale, dim, path, DistanceMapSign::OrientedSheet)
        }
        _ => {
            return Err(
                "usage: distance-grid-check SCALE DIM VALUES.f32 [unsigned|oriented-sheet]".into(),
            );
        }
    };
    let dim: u32 = dim.parse()?;
    let (segments, rings) = match scale.as_str() {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let (mut low, mut high) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in mesh.vertices() {
        for axis in 0..3 {
            low[axis] = low[axis].min(p[axis]);
            high[axis] = high[axis].max(p[axis]);
        }
    }
    let diagonal = (0..3)
        .map(|axis| f64::from(high[axis] - low[axis]).powi(2))
        .sum::<f64>()
        .sqrt();
    let request = DistanceMapRequest {
        domain: DistanceMapDomain::MeshBounds {
            padding: 0.1 * diagonal,
        },
        dimensions: [dim; 3],
        sign,
        limits: DistanceMapLimits {
            max_work: u64::MAX,
            ..Default::default()
        },
        ..Default::default()
    };
    let expected = PreparedDistanceMesh::new(&mesh)?.distance_map(request)?;
    let bytes = std::fs::read(path)?;
    let values: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    if values.len() != expected.values.len() {
        return Err(format!("{} values, expected {}", values.len(), expected.values.len()).into());
    }
    let worst = values
        .iter()
        .zip(&expected.values)
        .map(|(a, e)| (a.abs() - e.abs()).abs())
        .fold(0.0f32, f32::max);
    let bound = (1.0e-5 * diagonal) as f32;
    let sign_differences = values
        .iter()
        .zip(&expected.values)
        .filter(|&(&a, &e)| e.abs() > bound && (a < 0.0) != (e < 0.0))
        .count();
    println!(
        "{scale} {dim}^3: max ||competitor| - |CPU f64 map|| = {worst:e} \
         (diagonal {diagonal:.3}); sign differences vs {sign:?}: {sign_differences} of {}",
        values.len()
    );
    Ok(())
}

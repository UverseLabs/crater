//! Fresh radius-outlier classification producer. An external oracle must
//! validate every record before timings can enter the feature matrix.
use crater::Vec3;
use crater::pointcloud::PointCloud;
use crater::pointcloud_filters::{RadiusOutlierOptions, classify_radius_outliers};
use sha2::{Digest, Sha256};
use std::{
    error::Error,
    hint::black_box,
    io::{Read, Write},
    path::Path,
    time::Instant,
};

const MAX_POINTS: usize = 1_000_000;
const WARMUPS: usize = 20;

struct Fixture {
    points: Vec<Vec3>,
    radius: f64,
    minimum_neighbors: usize,
}

fn decode(bytes: &[u8]) -> Result<Fixture, &'static str> {
    if bytes.len() < 20 || &bytes[..4] != b"RFP1" {
        return Err("invalid RFP1 header");
    }
    let count = u64::from_le_bytes(bytes[4..12].try_into().unwrap());
    if !(2..=MAX_POINTS as u64).contains(&count) || bytes.len() != 20 + count as usize * 12 {
        return Err("invalid RFP1 point count or byte length");
    }
    let radius = f32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let minimum_neighbors = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    if !radius.is_finite() || radius <= 0.0 || !(1..=255).contains(&minimum_neighbors) {
        return Err("radius or threshold outside comparison contract");
    }
    let points: Vec<_> = bytes[20..]
        .chunks_exact(12)
        .map(|point| {
            Vec3::from_array(std::array::from_fn(|axis| {
                f32::from_le_bytes(point[axis * 4..axis * 4 + 4].try_into().unwrap())
            }))
        })
        .collect();
    if points.iter().any(|point| !point.is_finite()) {
        return Err("nonfinite point coordinate");
    }
    Ok(Fixture {
        points,
        radius: f64::from(radius),
        minimum_neighbors,
    })
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: radius-outlier-screen INPUT.rfp SAMPLES OUTPUT.rft".into());
    }
    let samples: usize = args[1].parse()?;
    if !(1..=10_000).contains(&samples) || Path::new(&args[2]).try_exists()? {
        return Err("samples outside 1..10000 or output already exists".into());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build_global()?;
    let mut input = Vec::new();
    std::fs::File::open(&args[0])?
        .take((20 + MAX_POINTS * 12 + 1) as u64)
        .read_to_end(&mut input)?;
    let prep_start = Instant::now();
    let fixture = decode(&input)?;
    let cloud = PointCloud::new(fixture.points)?;
    let preparation_ms = prep_start.elapsed().as_secs_f64() * 1000.0;
    let options = RadiusOutlierOptions::new(fixture.radius, fixture.minimum_neighbors);
    let point_count = cloud.len();
    let record_size = point_count.checked_mul(2).ok_or("trace size overflow")?;
    let capacity = (samples + WARMUPS + 1)
        .checked_mul(record_size)
        .and_then(|value| value.checked_add(16))
        .ok_or("trace size overflow")?;
    let mut trace = Vec::with_capacity(capacity);
    trace.extend_from_slice(b"RFT1");
    trace.extend_from_slice(&((samples + WARMUPS + 1) as u64).to_le_bytes());
    trace.extend_from_slice(&(point_count as u32).to_le_bytes());
    let mut measure = || -> Result<f64, Box<dyn Error>> {
        let start = Instant::now();
        let output = classify_radius_outliers(black_box(&cloud), black_box(options))?;
        black_box(&output);
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        if output.neighbor_counts.len() != point_count
            || output.inlier_indices.len() + output.outlier_indices.len() != point_count
        {
            return Err("malformed radius classification".into());
        }
        let mut flags = vec![0_u8; point_count];
        for &index in &output.outlier_indices {
            let flag = flags
                .get_mut(index as usize)
                .ok_or("outlier index outside input")?;
            if *flag != 0 {
                return Err("duplicate outlier index".into());
            }
            *flag = 1;
        }
        let mut inlier_cursor = 0;
        let mut outlier_cursor = 0;
        for (index, &count) in output.neighbor_counts.iter().enumerate() {
            if count > 254 || flags[index] != u8::from(count < options.minimum_neighbors as u32) {
                return Err("classification or density outside comparison contract".into());
            }
            if flags[index] == 0 {
                if output.inlier_indices.get(inlier_cursor) != Some(&(index as u32)) {
                    return Err("inlier indices not source-ordered and exhaustive".into());
                }
                inlier_cursor += 1;
            } else {
                if output.outlier_indices.get(outlier_cursor) != Some(&(index as u32)) {
                    return Err("outlier indices not source-ordered and exhaustive".into());
                }
                outlier_cursor += 1;
            }
            trace.push(count as u8);
        }
        trace.extend_from_slice(&flags);
        Ok(elapsed)
    };
    let one_shot_ms = measure()?;
    for _ in 0..WARMUPS {
        measure()?;
    }
    let mut warm_ms = Vec::with_capacity(samples);
    for _ in 0..samples {
        warm_ms.push(measure()?);
    }
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[2])?;
    file.write_all(&trace)?;
    file.flush()?;
    serde_json::to_writer(
        std::io::stdout().lock(),
        &serde_json::json!({
            "schema":"photonmesh-radius-outlier-screen-1",
            "library":"photonmesh",
            "evidence_status":"development-not-certified",
            "feature":"pointcloud.filters",
            "case":"fresh-radius-outlier-counts-and-classification",
            "timed_scope":"fresh-radius-index-and-classification-on-prepared-pointcloud",
            "input_format":"RFP1-count-u64-radius-f32-minimum-u32-points-f32le-v1",
            "output_format":"RFT1-count-u64-points-u32-counts-u8-flags-u8-v1",
            "source_state":env!("CRATER_BINARY_SOURCE_STATE"),
            "count":point_count, "radius":fixture.radius,
            "minimum_neighbors":fixture.minimum_neighbors,
            "samples":samples, "warmup":WARMUPS, "threads":16,
            "input_sha256":hash(&input), "trace_sha256":hash(&trace),
            "one_shot_ms":one_shot_ms, "warm_ms":warm_ms,
            "preparation_ms":preparation_ms,
            "outputs_checked":samples + WARMUPS + 1,
        }),
    )?;
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("radius-outlier-screen: {error}");
        std::process::exit(1);
    }
}

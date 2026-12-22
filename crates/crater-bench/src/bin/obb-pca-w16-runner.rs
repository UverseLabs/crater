// Benchmark-only Crater runner for the wave-16 "main" coverage group: the PCA
// oriented box, with the same runner protocol as the competitor runners.
//
//   cr_w16obb export SCALE OUT.sfp        writes the point set of
//       oriented-bounds-gpu-screen (deformed sphere, stretched 2.5/0.8,
//       rotated 0.7 rad about z then x, translated (10,-3,0.5)) as SFP1
//   cr_w16obb OP INPUT.sfp COPIES SAMPLES
//   cr_w16obb probe INPUT.sfp             emits all 15 f64 output bit patterns
//       OP = pca-geometry   crater::oriented_bounds::pca_box_geometry (one-shot,
//                           geometry-only PCA box: the competitors' contract)
//          | pca-rich       oriented_bounds(points, BoundsMethod::PrincipalAxes)
//                           (one-shot, witness-rich OrientedBox)
//          | pca-prepared   PreparedOrientedBounds::from_points before the clock,
//                           bounds(BoundsMethod::PrincipalAxes) inside
//
// First timed call = one-hit, then >= 3 warm calls and 500 ms, then up to
// SAMPLES calls (W16_MAX_MS stops once 5 samples exist). Results are held
// until the clock stops. Crater's PCA box has no GPU path (cpu-only lane).
use crater::oriented_bounds::{
    BoundsMethod, PreparedOrientedBounds, oriented_bounds, pca_box_geometry,
};
use crater::primitives;
use std::hint::black_box;
use std::time::{Duration, Instant};

type R<T> = Result<T, Box<dyn std::error::Error>>;

fn read_points(path: &str) -> R<Vec<[f32; 3]>> {
    let b = std::fs::read(path)?;
    if b.len() < 20 || &b[..4] != b"SFP1" {
        return Err("not SFP1".into());
    }
    let w = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let (nv, nf) = (w(4) as usize, w(8) as usize);
    if b.len() != 20 + 12 * (nv + nf) {
        return Err("SFP1 size mismatch".into());
    }
    Ok((0..nv)
        .map(|i| [0, 1, 2].map(|k| f32::from_bits(w(20 + 12 * i + 4 * k))))
        .collect())
}

fn export(scale: &str, out: &str) -> R<()> {
    let (segments, rings) = match scale {
        "small" => (32, 16),
        "medium" => (160, 96),
        "huge" => (512, 512),
        "giant" => (1152, 1152),
        _ => return Err("scale must be small|medium|huge|giant".into()),
    };
    // Exactly the point set of oriented-bounds-gpu-screen.rs.
    let mesh = primitives::deformed_sphere(1.0, segments, rings)?;
    let (s, c) = 0.7f32.sin_cos();
    let points: Vec<[f32; 3]> = mesh
        .vertices()
        .iter()
        .map(|&[x, y, z]| {
            let (x, y) = (2.5 * x, 0.8 * y);
            let (x, y) = (c * x - s * y, s * x + c * y);
            let (y, z) = (c * y - s * z, s * y + c * z);
            [x + 10.0, y - 3.0, z + 0.5]
        })
        .collect();
    let mut b = Vec::with_capacity(20 + 12 * points.len());
    b.extend(b"SFP1");
    for v in [points.len() as u32, 0, 0, 0] {
        b.extend(v.to_le_bytes());
    }
    for p in &points {
        for x in p {
            b.extend(x.to_le_bytes());
        }
    }
    std::fs::write(out, b)?;
    eprintln!("wrote {} points to {out}", points.len());
    Ok(())
}

fn q(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[((s.len() as f64 * q).ceil() as usize).saturating_sub(1)]
}

struct Box3 {
    center: [f64; 3],
    axes: [[f64; 3]; 3],
    half: [f64; 3],
}

fn run() -> R<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.first().map(String::as_str) == Some("export") {
        return export(&a[1], &a[2]);
    }
    if let [op, input] = a.as_slice() {
        if op == "probe" {
            let b = pca_box_geometry(&read_points(input)?)?;
            for x in b.center.into_iter().chain(b.axes.into_iter().flatten()).chain(b.half_extents) {
                print!("{:016x} ", x.to_bits());
            }
            println!();
            return Ok(());
        }
    }
    if a.len() < 4 {
        return Err("usage: cr_w16obb OP INPUT.sfp COPIES SAMPLES".into());
    }
    let (op, input) = (a[0].as_str(), a[1].as_str());
    let (copies, samples): (usize, usize) = (a[2].parse()?, a[3].parse()?);
    if copies == 0 || samples == 0 {
        return Err("copies and samples must both be positive".into());
    }
    let points = read_points(input)?;
    let budget: Option<f64> = std::env::var("W16_MAX_MS").ok().map(|v| v.parse()).transpose()?;
    let prepared: Vec<PreparedOrientedBounds> = if op == "pca-prepared" {
        (0..copies)
            .map(|_| PreparedOrientedBounds::from_points(&points))
            .collect::<Result<_, _>>()?
    } else {
        Vec::new()
    };
    let call = || -> R<Vec<Box3>> {
        let mut out = Vec::with_capacity(copies);
        for c in 0..copies {
            out.push(match op {
                "pca-geometry" => {
                    let b = pca_box_geometry(&points)?;
                    Box3 { center: b.center, axes: b.axes, half: b.half_extents }
                }
                "pca-rich" => {
                    let b = oriented_bounds(&points, BoundsMethod::PrincipalAxes)?;
                    Box3 { center: b.center, axes: b.axes, half: b.half_extents }
                }
                "pca-prepared" => {
                    let b = prepared[c].bounds(BoundsMethod::PrincipalAxes)?;
                    Box3 { center: b.center, axes: b.axes, half: b.half_extents }
                }
                _ => return Err(format!("unknown op {op}").into()),
            });
        }
        Ok(out)
    };
    let t = Instant::now();
    let first = call()?;
    let one_hit = t.elapsed().as_secs_f64() * 1e3;
    drop(first);
    let warm = Instant::now();
    let mut warmups = 0;
    while warmups < 3 || warm.elapsed() < Duration::from_millis(500) {
        black_box(call()?);
        warmups += 1;
    }
    let mut times = Vec::with_capacity(samples);
    let mut last = Vec::new();
    let sampling = Instant::now();
    for _ in 0..samples {
        if budget.is_some_and(|ms| times.len() >= 5 && sampling.elapsed().as_secs_f64() * 1e3 > ms) {
            break;
        }
        drop(std::mem::take(&mut last));
        let t = Instant::now();
        last = call()?;
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let version = env!("CARGO_PKG_VERSION");
    let revision = option_env!("CRATER_BENCH_COMMIT").unwrap_or("unrecorded");
    let b = &last[0];
    let volume: f64 = b.half.iter().map(|h| 2.0 * h).product();
    let f = |v: &[f64]| v.iter().map(|x| format!("{x:?}")).collect::<Vec<_>>().join(",");
    let tail = if times.len() >= 500 { format!("{:?}", q(&times, 0.99)) } else { "null".into() };
    println!(
        "{{\"library\":\"crater\",\"version\":\"crater-mesh {version} ({revision})\",\"op\":\"{op}\",\"input\":\"{}\",\"copies\":{copies},\"params\":{{\"lane\":\"cpu-only\",\"gpu_path\":\"none (PCA box is CPU-only)\"}},\"threads\":{},\"one_hit_ms\":{one_hit:?},\"warmups\":{warmups},\"n\":{},\"median_ms\":{:?},\"p95_ms\":{:?},\"p99_ms\":{tail},\"tail_label\":\"{}\",\"max_ms\":{:?},\"output\":{{\"points\":{},\"volume\":{volume:?},\"extent\":[{}],\"center\":[{}],\"axes\":[[{}],[{}],[{}]]}},\"samples_ms\":{:?}}}",
        input.replace('\\', "/"),
        rayon::current_num_threads(),
        times.len(),
        q(&times, 0.5),
        q(&times, 0.95),
        if times.len() >= 500 { "p99" } else { "max" },
        q(&times, 1.0),
        points.len(),
        f(&b.half.map(|h| 2.0 * h)),
        f(&b.center),
        f(&b.axes[0]),
        f(&b.axes[1]),
        f(&b.axes[2]),
        times
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

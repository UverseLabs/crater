//! Development tool, not benchmark evidence.
//!
//! `measure-gpu-bits`: the GPU surface area and signed volume of a fixed
//! corpus (grid spheres, permuted triangles, far-from-origin and scaled
//! copies, a 32-bit-index soup, random soups over wide magnitude ranges and
//! groups of several members), printed as the f64 result bits, one JSON
//! line per mesh. Two builds that print the same lines compute the same
//! values bit for bit (the A/B exactness check of a shader change).
//!
//! `cpu` is `gpu_measure::reference_measurement`, the shader's arithmetic in
//! strict IEEE f32 on the CPU: the definition the GPU result must equal bit
//! for bit (`match`). `--accuracy` instead prints, per mesh, the worst
//! per-triangle error of the previous shader's terms and of the current
//! ones (an emulation of each here) against f64, in units of the documented
//! magnitudes.
use std::error::Error;

use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_measure::{GpuPreparedMeasurement, reference_measurement};
use crater::{Mesh, primitives, signed_volume, surface_area};
use serde_json::json;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Deterministic 64-bit LCG.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 11
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 29) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
}

fn permuted(mesh: &Mesh, seed: u64) -> Result<Mesh> {
    let mut triangles = mesh.triangles().to_vec();
    let mut random = Lcg(seed);
    for i in (1..triangles.len()).rev() {
        triangles.swap(i, random.next() as usize % (i + 1));
    }
    Ok(Mesh::new(mesh.vertices().to_vec(), triangles)?)
}

fn mapped(mesh: &Mesh, f: impl Fn([f32; 3]) -> [f32; 3]) -> Result<Mesh> {
    Ok(Mesh::new(
        mesh.vertices().iter().map(|&v| f(v)).collect(),
        mesh.triangles().to_vec(),
    )?)
}

/// Random triangles over vertices whose coordinates span `exponents`
/// binary orders of magnitude (mixed signs), with random far indices.
fn soup(seed: u64, vertices: usize, triangles: usize, exponents: i32, local: bool) -> Result<Mesh> {
    let mut random = Lcg(seed);
    let points: Vec<[f32; 3]> = (0..vertices)
        .map(|_| {
            let mut c = || {
                let scale = 2.0f32.powi((random.next() % exponents as u64) as i32 - exponents / 2);
                random.unit() * scale
            };
            [c(), c(), c()]
        })
        .collect();
    let n = vertices as u64;
    let tris: Vec<[u32; 3]> = (0..triangles)
        .map(|_| {
            if local {
                let a = random.next() % (n - 200) + 100;
                let b = a + random.next() % 100 - 50;
                let c = a + random.next() % 100 - 50;
                [a as u32, b as u32, c as u32]
            } else {
                [random.next() % n, random.next() % n, random.next() % n].map(|i| i as u32)
            }
        })
        .collect();
    Ok(Mesh::new(points, tris)?)
}


type D = (f32, f32);

fn two_sum(a: f32, b: f32) -> D {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

fn split(a: f32) -> D {
    let c = 4097.0 * a;
    let high = c - (c - a);
    (high, a - high)
}

fn two_product(x: f32, y: f32) -> D {
    let p = x * y;
    let a = split(x);
    let b = split(y);
    (p, (((a.0 * b.0 - p) + a.0 * b.1) + a.1 * b.0) + a.1 * b.1)
}

fn add_double(x: D, y: D) -> D {
    let s = two_sum(x.0, y.0);
    two_sum(s.0, (s.1 + x.1) + y.1)
}

fn fast_two_sum(a: f32, b: f32) -> D {
    let s = a + b;
    (s, b - (s - a))
}

fn cross_term(x: D, y: D, z: D, w: D) -> D {
    let p = two_product(x.0, y.0);
    let q = two_product(z.0, w.0);
    let h = two_sum(p.0, -q.0);
    let small = (x.0 * y.1 + x.1 * y.0) - (z.0 * w.1 + z.1 * w.0);
    let low = ((p.1 - q.1) + h.1) + small;
    two_sum(h.0, low)
}

fn norm_squared(x: D, y: D, z: D) -> D {
    let a = two_product(x.0, x.0);
    let b = two_product(y.0, y.0);
    let c = two_product(z.0, z.0);
    let s = two_sum(a.0, b.0);
    let t = two_sum(s.0, c.0);
    let cross = (x.0 * x.1 + y.0 * y.1) + z.0 * z.1;
    let low = (((a.1 + b.1) + c.1) + (s.1 + t.1)) + 2.0 * cross;
    fast_two_sum(t.0, low)
}

fn dot_double(v: [f32; 3], x: D, y: D, z: D) -> D {
    let a = two_product(v[0], x.0);
    let b = two_product(v[1], y.0);
    let c = two_product(v[2], z.0);
    let s = two_sum(a.0, b.0);
    let t = two_sum(s.0, c.0);
    let small = (v[0] * x.1 + v[1] * y.1) + v[2] * z.1;
    let low = (((a.1 + b.1) + c.1) + (s.1 + t.1)) + small;
    two_sum(t.0, low)
}

fn sqrt_double(x: D) -> D {
    if !(x.0 > 0.0) {
        return (0.0, 0.0);
    }
    let tiny = x.0 < 2.0f32.powi(-60);
    let scale = if tiny { 2.0f32.powi(64) } else { 1.0 };
    let unscale = if tiny { 2.0f32.powi(-32) } else { 1.0 };
    let hi = x.0 * scale;
    let lo = x.1 * scale;
    let half = 0.5 * hi;
    let mut y = f32::from_bits(0x5f37_5a86 - (hi.to_bits() >> 1));
    for _ in 0..3 {
        y *= 1.5 - (half * y) * y;
    }
    let half_y = 0.5 * y;
    let r0 = hi * y;
    let p0 = two_product(r0, r0);
    let r = r0 + (((hi - p0.0) - p0.1) + lo) * half_y;
    let p = two_product(r, r);
    let residual = ((hi - p.0) - p.1) + lo;
    let root = two_sum(r, residual * half_y);
    (root.0 * unscale, root.1 * unscale)
}

fn sixth_double(x: D) -> D {
    let sixth = f32::from_bits(0x3e2a_aaab);
    let q = x.0 * sixth;
    let p = two_product(q, 6.0);
    let remainder = ((x.0 - p.0) - p.1) + x.1;
    two_sum(q, remainder * sixth)
}

type Q = [f32; 4];

fn cross_single(b: f32, c: f32, d: f32, e: f32) -> D {
    let p = two_product(b, c);
    let q = two_product(d, e);
    let h = two_sum(p.0, -q.0);
    (h.0, (p.1 - q.1) + h.1)
}

fn triangle_terms(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> Q {
    let ex = two_sum(b[0], -a[0]);
    let ey = two_sum(b[1], -a[1]);
    let ez = two_sum(b[2], -a[2]);
    let fx = two_sum(c[0], -a[0]);
    let fy = two_sum(c[1], -a[1]);
    let fz = two_sum(c[2], -a[2]);
    let nx = cross_term(ey, fz, ez, fy);
    let ny = cross_term(ez, fx, ex, fz);
    let nz = cross_term(ex, fy, ey, fx);
    let root = sqrt_double(norm_squared(nx, ny, nz));
    let area = (root.0 * 0.5, root.1 * 0.5);
    let norm = |p: [f32; 3]| p[0].abs().max(p[1].abs()).max(p[2].abs());
    let (la, lb, lc) = (norm(a), norm(b), norm(c));
    let near = if lb < la { b } else { a };
    let l_near = la.min(lb);
    let v = if lc < l_near { c } else { near };
    let lv = l_near.min(lc);
    let le = ex.0.abs().max(ey.0.abs()).max(ez.0.abs());
    let lf = fx.0.abs().max(fy.0.abs()).max(fz.0.abs());
    let dot = if (lv * le) * lf <= ((4.0 * la) * lb) * lc {
        dot_double(v, nx, ny, nz)
    } else {
        dot_double(
            a,
            cross_single(b[1], c[2], b[2], c[1]),
            cross_single(b[2], c[0], b[0], c[2]),
            cross_single(b[0], c[1], b[1], c[0]),
        )
    };
    let volume = sixth_double(dot);
    [area.0, area.1, volume.0, volume.1]
}

/// The per-triangle terms of the previous shader (before 2026-11-08):
/// double-f32 products and sums throughout, a · (b × c) for the volume, and
/// IEEE square root and division (ideal for that shader, whose drivers did
/// not round those correctly).
fn previous_terms(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> Q {
    let mul_double = |x: D, y: D| {
        let p = two_product(x.0, y.0);
        let cross = x.0 * y.1 + x.1 * y.0;
        two_sum(p.0, p.1 + cross)
    };
    let difference = |x0: D, y0: D, x1: D, y1: D| {
        let p = mul_double(x1, y1);
        add_double(mul_double(x0, y0), (-p.0, -p.1))
    };
    let divide = |x: D, d: f32| {
        let q = x.0 / d;
        let p = two_product(q, d);
        let remainder = ((x.0 - p.0) - p.1) + x.1;
        two_sum(q, remainder / d)
    };
    let ex = two_sum(b[0], -a[0]);
    let ey = two_sum(b[1], -a[1]);
    let ez = two_sum(b[2], -a[2]);
    let fx = two_sum(c[0], -a[0]);
    let fy = two_sum(c[1], -a[1]);
    let fz = two_sum(c[2], -a[2]);
    let nx = difference(ey, fz, ez, fy);
    let ny = difference(ez, fx, ex, fz);
    let nz = difference(ex, fy, ey, fx);
    let squared = add_double(add_double(mul_double(nx, nx), mul_double(ny, ny)), mul_double(nz, nz));
    let root = if squared.0 > 0.0 {
        let r = squared.0.sqrt();
        let p = two_product(r, r);
        let residual = ((squared.0 - p.0) - p.1) + squared.1;
        two_sum(r, residual / (2.0 * r))
    } else {
        (0.0, 0.0)
    };
    let area = divide(root, 2.0);
    let negated = |x: D| (-x.0, -x.1);
    let bc_x = add_double(two_product(b[1], c[2]), negated(two_product(b[2], c[1])));
    let bc_y = add_double(two_product(b[2], c[0]), negated(two_product(b[0], c[2])));
    let bc_z = add_double(two_product(b[0], c[1]), negated(two_product(b[1], c[0])));
    let dot = add_double(
        add_double(mul_double((a[0], 0.0), bc_x), mul_double((a[1], 0.0), bc_y)),
        mul_double((a[2], 0.0), bc_z),
    );
    let volume = divide(dot, 6.0);
    [area.0, area.1, volume.0, volume.1]
}

/// Largest per-triangle errors of the previous and the current terms
/// against f64 (exact edges, f64 cross and dot products: 2^-50 or better),
/// in units of the documented magnitudes |b - a| |c - a| / 2 (area) and
/// |a| |b| |c| / 6 (volume): [previous area, current area, previous
/// volume, current volume], as log2.
fn term_errors(mesh: &Mesh) -> [f64; 4] {
    let v = mesh.vertices();
    let mut worst = [0.0f64; 4];
    for &[i, j, k] in mesh.triangles() {
        let (a, b, c) = (v[i as usize], v[j as usize], v[k as usize]);
        let d = |p: [f32; 3]| p.map(f64::from);
        let (da, db, dc) = (d(a), d(b), d(c));
        let sub = |p: [f64; 3], q: [f64; 3]| [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
        let cross = |p: [f64; 3], q: [f64; 3]| {
            [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]]
        };
        let dot = |p: [f64; 3], q: [f64; 3]| p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
        let (e, f) = (sub(db, da), sub(dc, da));
        let area = dot(cross(e, f), cross(e, f)).sqrt() / 2.0;
        let volume = dot(da, cross(db, dc)) / 6.0;
        let area_scale = dot(e, e).sqrt() * dot(f, f).sqrt() / 2.0;
        let volume_scale = dot(da, da).sqrt() * dot(db, db).sqrt() * dot(dc, dc).sqrt() / 6.0;
        for (slot, terms) in [(0, previous_terms(a, b, c)), (1, triangle_terms(a, b, c))] {
            let gpu_area = f64::from(terms[0]) + f64::from(terms[1]);
            let gpu_volume = f64::from(terms[2]) + f64::from(terms[3]);
            if area_scale > 0.0 {
                worst[slot] = worst[slot].max((gpu_area - area).abs() / area_scale);
            }
            if volume_scale > 0.0 {
                worst[slot + 2] = worst[slot + 2].max((gpu_volume - volume).abs() / volume_scale);
            }
        }
    }
    worst.map(f64::log2)
}


fn run() -> Result<()> {
    let small = primitives::deformed_sphere(1.0, 32, 16)?;
    let medium = primitives::deformed_sphere(1.0, 160, 96)?;
    let huge = primitives::deformed_sphere(1.0, 512, 512)?;
    let mut corpus: Vec<(String, Mesh)> = vec![
        ("small".into(), small.clone()),
        ("medium".into(), medium.clone()),
        ("huge".into(), huge.clone()),
        ("huge-permuted".into(), permuted(&huge, 7)?),
        ("medium-permuted".into(), permuted(&medium, 11)?),
        ("cube".into(), primitives::cube(3.0)?),
        ("uv-sphere".into(), primitives::uv_sphere(2.5, 32, 16)?),
        (
            "medium-far-scaled".into(),
            mapped(&medium, |[x, y, z]| [x * 1000.0 + 4096.0, y * 1000.0 - 3000.0, z * 1000.0 + 512.0])?,
        ),
        ("huge-tiny".into(), mapped(&huge, |[x, y, z]| [x * 1.0e-7, y * 3.0e-8, z * 1.0e-7 + 1.0e-6])?),
        ("huge-big".into(), mapped(&huge, |[x, y, z]| [x * 1.0e9 + 3.0e9, y * 2.0e9, -z * 1.0e9])?),
        ("soup-local-wide".into(), soup(1, 200_000, 300_000, 40, true)?),
        ("soup-far-wide".into(), soup(2, 100_000, 150_000, 60, false)?),
        ("soup-far-narrow".into(), soup(3, 50_000, 70_000, 2, false)?),
        ("soup-tiny".into(), soup(4, 300, 1_000, 8, false)?),
    ];
    if std::env::args().any(|arg| arg == "--giant") {
        let giant = primitives::deformed_sphere(1.0, 1152, 1152)?;
        corpus.push(("giant-permuted".into(), permuted(&giant, 13)?));
        corpus.push(("giant".into(), giant));
    }
    if std::env::args().any(|arg| arg == "--accuracy") {
        for (name, mesh) in &corpus {
            let [pa, ca, pv, cv] = term_errors(mesh);
            println!(
                "{}",
                json!({"mesh": name, "log2_worst_area_error": {"previous": pa, "current": ca},
                    "log2_worst_volume_error": {"previous": pv, "current": cv}})
            );
        }
        return Ok(());
    }
    let device = pollster::block_on(GpuMeshDevice::request())?;
    let bits = |value: f64| format!("{:016x}", value.to_bits());
    for (name, mesh) in &corpus {
        let asset = device.prepare_mesh(mesh)?;
        let mut measurement = device.prepare_measurement(&asset)?;
        let value = pollster::block_on(measurement.measure_resident()?.download())?;
        let reference = reference_measurement(mesh);
        let cpu = (reference.surface_area, reference.signed_volume);
        let matches = cpu.0.to_bits() == value.surface_area.to_bits()
            && cpu.1.to_bits() == value.signed_volume.to_bits();
        println!(
            "{}",
            json!({"mesh": name, "triangles": mesh.triangle_count(),
                "area": bits(value.surface_area), "volume": bits(value.signed_volume),
                "cpu_area": bits(cpu.0), "cpu_volume": bits(cpu.1), "match": matches,
                "f64_area": surface_area(mesh), "f64_volume": signed_volume(mesh),
                "area_value": value.surface_area, "volume_value": value.signed_volume})
        );
    }
    // A mixed group of 11 members (several combination dispatches at the
    // WebGPU default limit) measured in one submission.
    let assets: Vec<_> = corpus
        .iter()
        .take(11)
        .map(|(_, mesh)| device.prepare_mesh(mesh))
        .collect::<std::result::Result<_, _>>()?;
    let mut prepared: Vec<_> = assets
        .iter()
        .map(|asset| device.prepare_measurement(asset))
        .collect::<std::result::Result<_, _>>()?;
    let outputs = GpuPreparedMeasurement::measure_resident_group(prepared.iter_mut())?;
    for (output, (name, _)) in outputs.into_iter().zip(&corpus) {
        let value = pollster::block_on(output.download())?;
        println!(
            "{}",
            json!({"mesh": format!("group/{name}"),
                "area": bits(value.surface_area), "volume": bits(value.signed_volume)})
        );
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

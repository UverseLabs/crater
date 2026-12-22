//! Parameters for the browser construction shader. The host prepares two
//! one-dimensional tables instead of tessellating the surface. Use the same
//! f32 angles, transported tube frames and polygon predicate as the CPU.
use super::{
    DIRECTION_EPSILON_SQUARED, GeneratorError, GeneratorResult, PI, TAU, Vec3, transport_normal,
    triangulate_polygon, validated_polygon,
};

const RINGS: u32 = 0;
const GRID: u32 = 1;
const TORUS: u32 = 2;
const TUBE: u32 = 3;
const EXTRUSION: u32 = 4;
const FIRST_POLE: u32 = 1;
const LAST_POLE: u32 = 2;
const FIRST_CAP: u32 = 4;
const LAST_CAP: u32 = 8;

fn invalid() -> GeneratorError {
    GeneratorError::InvalidRange {
        parameter: "construction preview",
        requirement: "valid dimensions within the site controls",
    }
}

fn count(value: f32, min: u32) -> GeneratorResult<u32> {
    if value.fract() != 0.0 || !(min as f32..=64.).contains(&value) {
        return Err(invalid());
    }
    Ok(value as u32)
}

fn directions(words: &mut Vec<u32>, n: u32) {
    for i in 0..n {
        let theta = TAU * (i as f32 / n as f32);
        words.extend([theta.cos().to_bits(), theta.sin().to_bits()]);
    }
}

// A ring with a pole at one end always has just one triangle per sector
// there. Extra cap centres come after every vertex in the profile.
fn rings(words: &mut Vec<u32>, n: u32, profile: &[[f32; 2]], caps: bool) -> GeneratorResult<()> {
    let first = profile[0];
    let last = profile[profile.len() - 1];
    let start = if first[0] == 0. {
        FIRST_POLE
    } else if caps {
        FIRST_CAP
    } else {
        0
    };
    let end = if last[0] == 0. {
        LAST_POLE
    } else if caps {
        LAST_CAP
    } else {
        0
    };
    let flags = start | end;
    let rows = profile.len() as u32 - (flags & 3).count_ones();
    let extras = flags.count_ones();
    if rows == 0
        || profile.iter().any(|p| p[0] < 0.)
        || profile[1..profile.len() - 1].iter().any(|p| p[0] == 0.)
    {
        return Err(invalid());
    }
    let nv = rows * n + extras;
    let nf = n * (2 * (rows - 1) + extras);
    words.extend([
        RINGS,
        n,
        rows,
        flags,
        nv,
        nf,
        (2 - extras) * n,
        0,
        first[1].to_bits(),
        last[1].to_bits(),
    ]);
    directions(words, n);
    for &[radius, y] in profile {
        if radius > 0. {
            words.extend([radius.to_bits(), (y + 0.).to_bits()]);
        }
    }
    Ok(())
}

// Only the rising, open path used by the Construction viewer. Each path
// point contributes one frame independent of the radial segment count.
fn tube(words: &mut Vec<u32>, path: &[f32], n: u32, radius: f32, caps: bool) -> GeneratorResult<()> {
    if path.len() < 6 || !path.len().is_multiple_of(3) {
        return Err(invalid());
    }
    let points: Vec<_> = path.chunks_exact(3).map(Vec3::from_slice).collect();
    let rows = points.len() as u32;
    let extras = if caps { 2 } else { 0 };
    let flags = if caps { FIRST_CAP | LAST_CAP } else { 0 };
    words.extend([
        TUBE,
        n,
        rows,
        flags,
        n * rows + extras,
        n * (2 * (rows - 1) + extras),
        n * (2 - extras),
        radius.to_bits(),
        0,
        0,
    ]);
    directions(words, n);
    let mut dirs = Vec::with_capacity(points.len() - 1);
    for pair in points.windows(2) {
        let d = pair[1] - pair[0];
        let len = d.length();
        if len == 0. {
            return Err(invalid());
        }
        dirs.push(d / len);
    }
    let mut prev = dirs[0];
    let v = prev.abs();
    let axis = if v.x <= v.y && v.x <= v.z {
        Vec3::X
    } else if v.y <= v.z {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let mut normal = (axis - prev * axis.dot(prev)).normalize();
    for (i, &point) in points.iter().enumerate() {
        if i != 0 {
            let tangent = if i == dirs.len() {
                dirs[i - 1]
            } else {
                let sum = dirs[i - 1] + dirs[i];
                if sum.length_squared() <= DIRECTION_EPSILON_SQUARED {
                    return Err(invalid());
                }
                sum.normalize()
            };
            normal = transport_normal(normal, prev, tangent, i)?;
            prev = tangent;
        }
        let binormal = prev.cross(normal).normalize();
        for value in [point, normal, binormal] {
            words.extend(value.to_array().map(f32::to_bits));
        }
    }
    Ok(())
}

/// Shape kind, ring stride, rows, end flags, output counts, boundary count,
/// size, end heights, followed by the generator's compact factor tables.
pub fn parameters(call: &str, dims: &[f32], input: &[f32], caps: bool) -> GeneratorResult<Vec<u32>> {
    if input.len() > 3 * 76 || dims.iter().chain(input).any(|x| !x.is_finite() || x.abs() > 64.) {
        return Err(invalid());
    }
    let mut words = Vec::new();
    match (call, dims) {
        ("generateCylinder", &[r, height, radial, vertical]) if r > 0. && height > 0. => {
            let n = count(radial, 3)?;
            let h = count(vertical, 1)?;
            let profile: Vec<_> = (0..=h)
                .map(|i| [r, -height * 0.5 + height * (i as f32 / h as f32)])
                .collect();
            rings(&mut words, n, &profile, caps)?;
        }
        ("generateCone", &[bottom, top, height, radial, vertical])
            if bottom > 0. && top >= 0. && height > 0. =>
        {
            let n = count(radial, 3)?;
            let h = count(vertical, 1)?;
            let profile: Vec<_> = (0..=h)
                .map(|i| {
                    let t = i as f32 / h as f32;
                    [bottom + (top - bottom) * t, -height * 0.5 + height * t]
                })
                .collect();
            rings(&mut words, n, &profile, caps)?;
        }
        ("generateCapsule", &[r, height, radial, hemisphere]) if r > 0. && height > 0. => {
            let n = count(radial, 3)?;
            let h = count(hemisphere, 1)?;
            let half = height * 0.5;
            let mut profile = vec![[0., -half - r]];
            for i in 1..=h {
                let a = -PI * 0.5 + PI * 0.5 * i as f32 / h as f32;
                profile.push([r * a.cos(), -half + r * a.sin()]);
            }
            profile.push([r, -half + height]);
            for i in 1..h {
                let a = PI * 0.5 * i as f32 / h as f32;
                profile.push([r * a.cos(), half + r * a.sin()]);
            }
            profile.push([0., half + r]);
            rings(&mut words, n, &profile, false)?;
        }
        ("generateRevolution", &[radial]) if input.len() >= 4 && input.len().is_multiple_of(2) => {
            let profile: Vec<_> = input.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
            if profile.windows(2).any(|p| p[0][1] >= p[1][1]) {
                return Err(invalid());
            }
            rings(&mut words, count(radial, 3)?, &profile, caps)?;
        }
        ("generatePlane", &[w, d, x, z]) if w > 0. && d > 0. => {
            let nx = count(x, 1)?;
            let nz = count(z, 1)?;
            words.extend([
                GRID,
                nx + 1,
                nz + 1,
                0,
                (nx + 1) * (nz + 1),
                2 * nx * nz,
                2 * (nx + nz),
                0,
                0,
                0,
            ]);
            words.extend((0..=nx).map(|i| ((i as f32 / x - 0.5) * w).to_bits()));
            words.extend((0..=nz).map(|i| ((i as f32 / z - 0.5) * d).to_bits()));
        }
        ("generateTorus", &[major, minor, a, b]) if major > minor && minor > 0. => {
            let rows = count(a, 3)?;
            let n = count(b, 3)?;
            words.extend([TORUS, n, rows, 0, rows * n, 2 * rows * n, 0, 0, 0, 0]);
            directions(&mut words, rows);
            for i in 0..n {
                let phi = TAU * (i as f32 / b);
                words.extend([
                    (major + minor * phi.cos()).to_bits(),
                    (minor * phi.sin() + 0.).to_bits(),
                ]);
            }
        }
        ("generateTube", &[radius, radial]) if radius > 0. => {
            tube(&mut words, input, count(radial, 3)?, radius, caps)?;
        }
        ("generateExtrusion", &[depth]) if depth > 0. && input.len().is_multiple_of(2) => {
            let poly: Vec<_> = input.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
            let poly = validated_polygon(&poly)?;
            let n = poly.len() as u32;
            let ears = triangulate_polygon(&poly)?;
            let extra = if caps { 2 * (n - 2) } else { 0 };
            words.extend([
                EXTRUSION,
                n,
                2,
                0,
                n * 2,
                n * 2 + extra,
                if caps { 0 } else { n * 2 },
                (depth * 0.5).to_bits(),
                0,
                0,
            ]);
            for p in poly {
                words.extend(p.to_array().map(f32::to_bits));
            }
            if caps {
                words.extend(ears.into_iter().flatten());
            }
        }
        _ => return Err(invalid()),
    }
    Ok(words)
}

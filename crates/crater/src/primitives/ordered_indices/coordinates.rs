use crate::mesh::plain_fingerprint::LongHash;
use std::{
    arch::x86_64::*,
    f32::consts::{PI, TAU},
};

/// Emit one stripe from a longitude table, consuming the two registers while
/// they still contain the exact output words. Masks select the world y axis.
#[target_feature(enable = "avx2")]
unsafe fn stripe<const A: i32, const B: i32>(
    src: *const f32,
    dst: *mut f32,
    scale: __m256,
    latitude: __m256,
    hash: &mut LongHash,
) {
    unsafe {
        let a = _mm256_blend_ps::<A>(_mm256_mul_ps(_mm256_loadu_ps(src), scale), latitude);
        let b = _mm256_blend_ps::<B>(_mm256_mul_ps(_mm256_loadu_ps(src.add(8)), scale), latitude);
        hash.generated_stripe([_mm256_castps_si256(a), _mm256_castps_si256(b)]);
        _mm256_storeu_ps(dst, a);
        _mm256_storeu_ps(dst.add(8), b);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn blocks<const A: i32, const B: i32, const C: i32>(
    src: *const f32,
    dst: *mut f32,
    n: usize,
    r: f32,
    y: f32,
    h: &mut LongHash,
) {
    let scale = _mm256_set1_ps(r);
    let latitude = _mm256_set1_ps(y);
    // Forty-eight words span sixteen xyz triples and exactly three hash
    // stripes. After that group the original coordinate phase repeats.
    for i in (0..n).step_by(48) {
        unsafe {
            stripe::<A, B>(src.add(i), dst.add(i), scale, latitude, h);
            stripe::<C, A>(src.add(i + 16), dst.add(i + 16), scale, latitude, h);
            stripe::<B, C>(src.add(i + 32), dst.add(i + 32), scale, latitude, h);
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn row(
    src: *const f32,
    dst: *mut f32,
    segments: usize,
    y: f32,
    r: f32,
    hash: &mut LongHash,
) {
    let count = 3 * segments;
    let prefix = hash.bytes_to_stripe() / 4;
    let middle = (count - prefix) / 48 * 48;
    let tail = prefix + middle;
    let edges = |start: usize, end: usize, hash: &mut LongHash| unsafe {
        for i in start..end {
            let value = if i % 3 == 1 { y } else { r * src.add(i).read() };
            dst.add(i).write(value);
        }
        hash.update(std::slice::from_raw_parts(
            dst.add(start).cast(),
            (end - start) * 4,
        ));
    };
    edges(0, prefix, hash);
    unsafe {
        let from = src.add(prefix);
        let to = dst.add(prefix);
        match prefix % 3 {
            0 => blocks::<0x92, 0x24, 0x49>(from, to, middle, r, y, hash),
            1 => blocks::<0x49, 0x92, 0x24>(from, to, middle, r, y, hash),
            _ => blocks::<0x24, 0x49, 0x92>(from, to, middle, r, y, hash),
        }
    }
    edges(tail, count, hash);
}

/// The final interior row of the original position reservation temporarily
/// holds the longitude factors. Each output row can consequently be written
/// and hashed in its returned order, including the first latitude.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn positions(
    radius: f32,
    segments: usize,
    rings: usize,
    hash: &mut LongHash,
) -> (Vec<[f32; 3]>, bool) {
    let count = 2 + segments * (rings - 1);
    let mut vertices = Vec::with_capacity(count);
    vertices.push([0.0, radius, 0.0]);
    unsafe {
        hash.update(bytemuck::cast_slice(&vertices));
    }
    let base = vertices.as_mut_ptr();
    let last = unsafe { base.add(count - 1 - segments) };
    let mut finite = true;
    for col in 0..segments {
        let theta = TAU * col as f32 / segments as f32;
        let p = [theta.cos(), 0.0, theta.sin()];
        finite &= p[0].abs() <= 1.0 && p[2].abs() <= 1.0;
        unsafe {
            last.add(col).write(p);
        }
    }
    for j in 1..rings {
        let phi = PI * j as f32 / rings as f32;
        let y = radius * phi.cos();
        let r = radius * phi.sin();
        finite &= y.is_finite() && r.is_finite();
        // Earlier rows are disjoint from the table. For the final row each
        // scalar or two-register group reads its lanes before overwriting
        // them; no subsequent iteration reads those longitude lanes.
        unsafe {
            row(
                last.cast(),
                base.add(1 + (j - 1) * segments).cast(),
                segments,
                y,
                r,
                hash,
            );
        }
    }
    unsafe {
        base.add(count - 1).write([0.0, -radius, 0.0]);
        vertices.set_len(count);
        hash.update(bytemuck::cast_slice(&vertices[count - 1..]));
    }
    (vertices, finite)
}

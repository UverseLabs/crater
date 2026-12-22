mod coordinates;
use std::arch::x86_64::*;

use crate::mesh::plain_fingerprint::LongHash;
use crate::{Mesh, MeshFingerprint};

/// Each ordinary quad is [a, a+1, a+1+n, a, a+1+n, a+n]. Eight
/// consecutive quads occupy exactly three XXH3 stripes. The six layouts
/// cover every possible first word in a quad at a stripe boundary.
struct QuadLayout([[__m256i; 6]; 6]);

fn word_offset(word: usize, stride: u32) -> u32 {
    let quad = (word / 6) as u32;
    match word % 6 {
        0 | 3 => quad,
        1 => quad + 1,
        2 | 4 => quad + 1 + stride,
        _ => quad + stride,
    }
}

impl QuadLayout {
    #[target_feature(enable = "avx2")]
    unsafe fn new(stride: u32) -> Self {
        Self(std::array::from_fn(|phase| {
            std::array::from_fn(|register| {
                let words: [u32; 8] =
                    std::array::from_fn(|lane| word_offset(phase + 8 * register + lane, stride));
                unsafe { std::mem::transmute::<[u32; 8], __m256i>(words) }
            })
        }))
    }

    #[target_feature(enable = "avx2")]
    unsafe fn append_row(
        &self,
        triangles: &mut Vec<[u32; 3]>,
        hash: &mut LongHash,
        first: u32,
        stride: u32,
    ) {
        let start = triangles.len();
        let count = 2 * stride as usize;
        assert!(count <= triangles.capacity() - start);
        let words = 6 * (stride as usize - 1);
        // The caller reserved the complete triangle buffer. This row only
        // touches its next count slots, all initialized before set_len.
        let destination = unsafe { triangles.as_mut_ptr().add(start) }.cast::<u32>();
        let prefix = hash.bytes_to_stripe() / 4;
        debug_assert!(prefix <= words);
        for i in 0..prefix {
            unsafe { destination.add(i).write(first + word_offset(i, stride)) }
        }
        unsafe { hash.update(std::slice::from_raw_parts(destination.cast(), 4 * prefix)) };
        let layout = &self.0[prefix % 6];
        let mut base = _mm256_set1_epi32((first + (prefix / 6) as u32) as i32);
        let next = _mm256_set1_epi32(8);
        let mut index = prefix;
        while index + 48 <= words {
            for (i, pair) in layout.chunks_exact(2).enumerate() {
                let a = _mm256_add_epi32(base, pair[0]);
                let b = _mm256_add_epi32(base, pair[1]);
                // The two registers occupy 16 initialized words. The output
                // and hash both receive exactly those words, in that order.
                unsafe {
                    let out = destination.add(index + 16 * i).cast::<__m256i>();
                    _mm256_storeu_si256(out, a);
                    _mm256_storeu_si256(out.add(1), b);
                    hash.generated_stripe([a, b]);
                }
            }
            index += 48;
            base = _mm256_add_epi32(base, next);
        }
        for i in index..words {
            unsafe { destination.add(i).write(first + word_offset(i, stride)) }
        }
        let last = first + stride - 1;
        unsafe {
            let seam = destination.add(words).cast::<[u32; 3]>();
            seam.write([last, first, first + stride]);
            seam.add(1).write([last, first + stride, last + stride]);
            hash.update(std::slice::from_raw_parts(
                destination.add(index).cast(),
                (words + 6 - index) * 4,
            ));
            triangles.set_len(start + count);
        }
    }
}

/// The public caller checked the CPU, radius, index domain and reservations.
/// All regular index stripes precede a bottom cap of at least 64 bytes.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn build(radius: f32, stride: u32, rings: usize) -> crate::Result<Mesh> {
    let surface = stride as usize * (rings - 1);
    let counts = [(surface + 2) as u64, (2 * surface) as u64];
    let mut hash = LongHash::new(16 + 12 * (surface * 3 + 2));
    unsafe {
        hash.update(bytemuck::cast_slice(&counts));
    }
    let (vertices, finite) =
        unsafe { coordinates::positions(radius, stride as usize, rings, &mut hash) };
    let mut triangles = Vec::with_capacity(2 * surface);
    let next = |i: u32| if i + 1 == stride { 0 } else { i + 1 };
    for i in 0..stride {
        triangles.push([0, 1 + next(i), 1 + i]);
    }
    unsafe { hash.update(bytemuck::cast_slice(&triangles)) };
    let layout = unsafe { QuadLayout::new(stride) };
    for row in 0..rings - 2 {
        unsafe { layout.append_row(&mut triangles, &mut hash, 1 + row as u32 * stride, stride) };
    }
    let start = triangles.len();
    let bottom = surface as u32 + 1;
    let last = bottom - stride;
    for i in 0..stride {
        triangles.push([last + i, last + next(i), bottom]);
    }
    let cap: &[u8] = bytemuck::cast_slice(&triangles[start..]);
    let fingerprint = unsafe {
        hash.update(cap);
        hash.finish(cap[cap.len() - 64..].try_into().unwrap())
    };
    if !finite {
        return super::finish_indexed_sphere(vertices, triangles, false);
    }
    Ok(Mesh::from_fingerprinted_sphere(
        vertices,
        triangles,
        MeshFingerprint(fingerprint),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_stripe_phase_matches_checked_order_and_eager_identity() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        for stride in 512..528 {
            for rings in [5, 12] {
                let expected = super::super::uv_sphere_checked(-1.0, stride, rings as u32).unwrap();
                // All test positions are finite, all counts fit, and the
                // bottom cap provides a full suffix for each ordered stream.
                let result = unsafe { build(-1.0, stride, rings) }.unwrap();
                assert_eq!(
                    bytemuck::cast_slice::<_, u8>(result.vertices()),
                    bytemuck::cast_slice::<_, u8>(expected.vertices())
                );
                assert_eq!(result.triangles(), expected.triangles());
                assert_eq!(result.fingerprint(), expected.fingerprint());
            }
        }
    }
}

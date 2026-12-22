//! Long, seed-zero XXH3-128 for the three borrowed sections of a large plain
//! mesh on AVX2. The general streaming implementation remains the bit oracle.

use std::arch::x86_64::*;
const P1: u64 = 0x9E3779B185EBCA87;
const P2: u64 = 0xC2B2AE3D27D4EB4F;
const INITIAL: [u64; 8] = [
    0xC2B2AE3D,
    P1,
    P2,
    0x165667B19E3779F9,
    0x85EBCA77C2B2AE63,
    0x85EBCA77,
    0x27D4EB2F165667C5,
    0x9E3779B1,
];
const SECRET: [u8; 192] = xxhash_rust::const_xxh3::const_custom_default_secret(0);

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn stripe(acc: &mut [__m256i; 2], bytes: &[u8; 64], key: &[u8; 64]) {
    let values = unsafe {
        [
            _mm256_loadu_si256(bytes.as_ptr().cast()),
            _mm256_loadu_si256(bytes.as_ptr().add(32).cast()),
        ]
    };
    unsafe { accumulate(acc, values, key) };
}
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn accumulate(acc: &mut [__m256i; 2], values: [__m256i; 2], key: &[u8; 64]) {
    for half in 0..2 {
        // Both offsets select a complete 32-byte lane from the 64-byte key.
        let data = values[half];
        let secret = unsafe { _mm256_loadu_si256(key.as_ptr().add(32 * half).cast()) };
        let keyed = _mm256_xor_si256(data, secret);
        let product = _mm256_mul_epu32(keyed, _mm256_srli_epi64::<32>(keyed));
        let swapped = _mm256_shuffle_epi32::<0x4e>(data);
        acc[half] = _mm256_add_epi64(_mm256_add_epi64(acc[half], swapped), product);
    }
}
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn scramble(acc: &mut [__m256i; 2]) {
    for (half, lane) in acc.iter_mut().enumerate() {
        let key = unsafe { _mm256_loadu_si256(SECRET.as_ptr().add(128 + 32 * half).cast()) };
        let x = _mm256_xor_si256(_mm256_xor_si256(*lane, _mm256_srli_epi64::<47>(*lane)), key);
        let p = _mm256_set1_epi32(0x9E3779B1u32 as i32);
        let low = _mm256_mul_epu32(x, p);
        let high = _mm256_mul_epu32(_mm256_srli_epi64::<32>(x), p);
        *lane = _mm256_add_epi64(low, _mm256_slli_epi64::<32>(high));
    }
}
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn stripes(acc: &mut [__m256i; 2], position: &mut usize, mut data: &[[u8; 64]]) {
    while !data.is_empty() {
        let n = (16 - *position).min(data.len());
        let (block, rest) = data.split_at(n);
        for (i, bytes) in block.iter().enumerate() {
            let key_offset = 8 * (*position + i);
            let key = SECRET[key_offset..key_offset + 64].try_into().unwrap();
            unsafe { stripe(acc, bytes, key) };
        }
        *position += n;
        if *position == 16 {
            unsafe { scramble(acc) };
            *position = 0;
        }
        data = rest;
    }
}
fn merge(lanes: &[u64; 8], offset: usize, mut state: u64) -> u64 {
    for (pair, bytes) in lanes.chunks_exact(2).zip(SECRET[offset..].chunks_exact(16)) {
        let left = pair[0] ^ u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let right = pair[1] ^ u64::from_le_bytes(bytes[8..].try_into().unwrap());
        let product = u128::from(left) * u128::from(right);
        state = state.wrapping_add(product as u64 ^ (product >> 64) as u64);
    }
    state = (state ^ (state >> 37)).wrapping_mul(0x165667919E3779F9);
    state ^ (state >> 32)
}
/// Seed-zero digest of an ordered long input whose total length is already known.
pub(crate) struct LongHash {
    accumulators: [__m256i; 2],
    secret_stripe: usize,
    ordinary_bytes: usize,
    carry: [u8; 64],
    used: usize,
    length: usize,
}

impl LongHash {
    pub(crate) fn new(length: usize) -> Self {
        assert!(length > 240);
        Self {
            // Both arrays are exactly 64 bytes and all SIMD lane bits are valid.
            accumulators: unsafe { std::mem::transmute(INITIAL) },
            secret_stripe: 0,
            ordinary_bytes: ((length - 1) / 64) * 64,
            carry: [0; 64],
            used: 0,
            length,
        }
    }

    pub(crate) fn bytes_to_stripe(&self) -> usize {
        (64 - self.used) % 64
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn update(&mut self, part: &[u8]) {
        let n = self.ordinary_bytes.min(part.len());
        let mut bytes = &part[..n];
        self.ordinary_bytes -= n;
        if self.used != 0 {
            let take = (64 - self.used).min(bytes.len());
            self.carry[self.used..self.used + take].copy_from_slice(&bytes[..take]);
            self.used += take;
            bytes = &bytes[take..];
            if self.used != 64 {
                return;
            }
            unsafe {
                stripes(
                    &mut self.accumulators,
                    &mut self.secret_stripe,
                    std::slice::from_ref(&self.carry),
                )
            };
        }
        let (whole, rest) = bytes.as_chunks::<64>();
        unsafe { stripes(&mut self.accumulators, &mut self.secret_stripe, whole) };
        self.carry[..rest.len()].copy_from_slice(rest);
        self.used = rest.len();
    }

    /// The caller has aligned the ordered *input* on a stripe boundary.
    /// The final 64-byte suffix is processed separately by finish.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn generated_stripe(&mut self, data: [__m256i; 2]) {
        debug_assert_eq!(self.used, 0);
        debug_assert!(self.ordinary_bytes >= 64);
        let offset = self.secret_stripe * 8;
        let key = SECRET[offset..offset + 64].try_into().unwrap();
        unsafe { accumulate(&mut self.accumulators, data, key) };
        self.ordinary_bytes -= 64;
        self.secret_stripe += 1;
        if self.secret_stripe == 16 {
            unsafe { scramble(&mut self.accumulators) };
            self.secret_stripe = 0;
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn finish(mut self, last: &[u8; 64]) -> u128 {
        debug_assert_eq!((self.ordinary_bytes, self.used), (0, 0));
        unsafe {
            stripe(
                &mut self.accumulators,
                last,
                SECRET[121..185].try_into().unwrap(),
            )
        };
        let words: [u64; 8] = unsafe { std::mem::transmute(self.accumulators) };
        let low = merge(&words, 11, (self.length as u64).wrapping_mul(P1));
        let high = merge(&words, 117, !(self.length as u64).wrapping_mul(P2));
        u128::from(low) | (u128::from(high) << 64)
    }
}

/// The checked caller supplies the ordered count header and the two initialized
/// buffers, an input longer than 240 bytes, and an AVX2-capable processor.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn long128(parts: [&[u8]; 3]) -> u128 {
    let length: usize = parts.iter().map(|p| p.len()).sum();
    let mut hash = LongHash::new(length);
    for part in parts {
        unsafe { hash.update(part) };
    }
    let mut pending = [0u8; 64];
    let mut start = 64;
    for part in parts.into_iter().rev() {
        let take = start.min(part.len());
        pending[start - take..start].copy_from_slice(&part[part.len() - take..]);
        start -= take;
        if start == 0 {
            break;
        }
    }
    unsafe { hash.finish(&pending) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_stripes_and_blocks_match_the_standard_digest() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let buffer: Vec<_> = (0u32..4097)
            .map(|i| (i.wrapping_mul(0x9e3779b9) >> 18) as u8)
            .collect();
        for len in [241, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049, 4097] {
            let bytes = &buffer[..len];
            let expected = xxhash_rust::xxh3::xxh3_128(bytes);
            for first in [0, 1, 16, 63, 64, 65, len - 1, len] {
                for size in [0, 1, 63, 64, 65, 1024, len] {
                    let second = (first + size).min(len);
                    let parts = [&bytes[..first], &bytes[first..second], &bytes[second..]];
                    // SAFETY: this test excludes short inputs and checks AVX2.
                    assert_eq!(unsafe { long128(parts) }, expected);
                }
            }
        }
    }
}

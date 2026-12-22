//! Exact source-ordered paired inputs, including the known fixture transform.
use sha2::{Digest, Sha256};

pub const FORMAT: &str = "RFP1-count-u64-transform-f64-paired-f32le-v1";
pub const MAX_PAIRS: usize = 4_000_000;
pub const HEADER_BYTES: usize = 140;
pub const MAX_BYTES: usize = HEADER_BYTES + MAX_PAIRS * 24;
pub const MAX_TRACE_RECORDS: usize = 10021;
pub const MAX_TRACE_BYTES: usize = 12 + MAX_TRACE_RECORDS * 64;

pub fn encode_trace(matrices: &[[f32; 16]]) -> Result<Vec<u8>, &'static str> {
    if !(1..=MAX_TRACE_RECORDS).contains(&matrices.len())
        || !matrices.iter().flatten().all(|v| v.is_finite())
    {
        return Err("invalid trace count or nonfinite transform");
    }
    let mut bytes = Vec::with_capacity(12 + matrices.len() * 64);
    bytes.extend_from_slice(b"RFT1");
    bytes.extend_from_slice(&(matrices.len() as u64).to_le_bytes());
    for value in matrices.iter().flatten() {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}

pub fn decode_trace(bytes: &[u8]) -> Result<Vec<[f32; 16]>, &'static str> {
    if bytes.len() < 12 || bytes.len() > MAX_TRACE_BYTES || &bytes[..4] != b"RFT1" {
        return Err("invalid trace header or size");
    }
    let count = u64::from_le_bytes(bytes[4..12].try_into().unwrap());
    if !(1..=MAX_TRACE_RECORDS as u64).contains(&count) || bytes.len() != 12 + count as usize * 64 {
        return Err("invalid trace count or length");
    }
    let matrices: Vec<[f32; 16]> = bytes[12..]
        .chunks_exact(64)
        .map(|matrix| {
            std::array::from_fn(|i| {
                f32::from_le_bytes(matrix[i * 4..i * 4 + 4].try_into().unwrap())
            })
        })
        .collect();
    if !matrices.iter().flatten().all(|v| v.is_finite()) {
        return Err("nonfinite trace transform");
    }
    Ok(matrices)
}

#[derive(Debug)]
pub struct RigidPairInput {
    pub source: Vec<[f32; 3]>,
    pub target: Vec<[f32; 3]>,
    pub expected: [f64; 16],
}

pub fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub fn encode(input: &RigidPairInput) -> Result<Vec<u8>, &'static str> {
    encode_with_magic(input, b"RFP1")
}

pub(crate) fn encode_with_magic(
    input: &RigidPairInput,
    magic: &[u8; 4],
) -> Result<Vec<u8>, &'static str> {
    if !(4..=MAX_PAIRS).contains(&input.source.len()) || input.source.len() != input.target.len() {
        return Err("invalid rigid paired-input count");
    }
    if !input.expected.iter().all(|v| v.is_finite())
        || !input
            .source
            .iter()
            .chain(&input.target)
            .flatten()
            .all(|v| v.is_finite())
    {
        return Err("nonfinite rigid paired input");
    }
    let mut bytes = Vec::with_capacity(HEADER_BYTES + input.source.len() * 24);
    bytes.extend_from_slice(magic);
    bytes.extend_from_slice(&(input.source.len() as u64).to_le_bytes());
    for value in input.expected {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    for (source, target) in input.source.iter().zip(&input.target) {
        for value in source.iter().chain(target) {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(bytes)
}

pub fn decode(bytes: &[u8]) -> Result<RigidPairInput, &'static str> {
    decode_with_magic(bytes, b"RFP1")
}

pub(crate) fn decode_with_magic(
    bytes: &[u8],
    magic: &[u8; 4],
) -> Result<RigidPairInput, &'static str> {
    if bytes.len() < HEADER_BYTES || bytes.len() > MAX_BYTES || &bytes[..4] != magic {
        return Err("invalid paired-input header or resource limit");
    }
    let count = u64::from_le_bytes(bytes[4..12].try_into().unwrap());
    if !(4..=MAX_PAIRS as u64).contains(&count) {
        return Err("invalid paired-input count");
    }
    let count = count as usize;
    if bytes.len() != HEADER_BYTES + count * 24 {
        return Err("paired-input length mismatch");
    }
    let expected = std::array::from_fn(|i| {
        f64::from_le_bytes(bytes[12 + i * 8..20 + i * 8].try_into().unwrap())
    });
    let mut source = Vec::with_capacity(count);
    let mut target = Vec::with_capacity(count);
    for pair in bytes[HEADER_BYTES..].chunks_exact(24) {
        source.push(std::array::from_fn(|k| {
            f32::from_le_bytes(pair[k * 4..k * 4 + 4].try_into().unwrap())
        }));
        target.push(std::array::from_fn(|k| {
            f32::from_le_bytes(pair[12 + k * 4..16 + k * 4].try_into().unwrap())
        }));
    }
    let result = RigidPairInput {
        source,
        target,
        expected,
    };
    if !result.expected.iter().all(|v| v.is_finite())
        || !result
            .source
            .iter()
            .chain(&result.target)
            .flatten()
            .all(|v| v.is_finite())
    {
        return Err("nonfinite paired-input payload");
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn trace_preserves_every_matrix_and_rejects_malformed_payloads() {
        let mut matrices = [[0.0; 16]; 2];
        matrices[1][3] = -0.0;
        let bytes = encode_trace(&matrices).unwrap();
        assert_eq!(bytes.len(), 140);
        assert_eq!(encode_trace(&decode_trace(&bytes).unwrap()).unwrap(), bytes);
        assert_eq!(
            decode_trace(&bytes).unwrap()[1][3].to_bits(),
            (-0.0_f32).to_bits()
        );
        for length in 0..bytes.len() {
            assert!(decode_trace(&bytes[..length]).is_err());
        }
        for count in [0, 1, 3, 10022, u64::MAX] {
            let mut bad = bytes.clone();
            bad[4..12].copy_from_slice(&count.to_le_bytes());
            assert!(decode_trace(&bad).is_err());
        }
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(decode_trace(&extra).is_err());
        let mut bad = bytes.clone();
        bad[..4].copy_from_slice(b"BCV1");
        assert!(decode_trace(&bad).is_err());
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad = bytes.clone();
            bad[12..16].copy_from_slice(&value.to_le_bytes());
            assert!(decode_trace(&bad).is_err());
        }
        assert!(encode_trace(&[]).is_err());
        assert!(encode_trace(&vec![[0.0; 16]; MAX_TRACE_RECORDS + 1]).is_err());
    }
    fn fixture() -> RigidPairInput {
        RigidPairInput {
            source: vec![[1., -0., 3.], [4., 5., 6.], [7., 8., 9.], [10., 11., 12.]],
            target: vec![[2., 3., 4.]; 4],
            expected: [
                1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
            ],
        }
    }
    #[test]
    fn exact_bits_order_and_expected_transform_are_bound() {
        let mut input = fixture();
        let bytes = encode(&input).unwrap();
        assert_eq!(bytes.len(), 236);
        assert_eq!(&bytes[..4], b"RFP1");
        assert_eq!(encode(&decode(&bytes).unwrap()).unwrap(), bytes);
        assert_eq!(
            decode(&bytes).unwrap().source[0][1].to_bits(),
            (-0.0_f32).to_bits()
        );
        input.source[0][1] = 0.;
        assert_ne!(sha256(&bytes), sha256(&encode(&input).unwrap()));
        input = fixture();
        input.source.swap(0, 1);
        assert_ne!(sha256(&bytes), sha256(&encode(&input).unwrap()));
        input = fixture();
        input.target[0][0] += 1.;
        assert_ne!(sha256(&bytes), sha256(&encode(&input).unwrap()));
        input = fixture();
        input.expected[3] = 1.;
        assert_ne!(sha256(&bytes), sha256(&encode(&input).unwrap()));
    }
    #[test]
    fn malformed_sizes_counts_and_nonfinite_values_fail() {
        let bytes = encode(&fixture()).unwrap();
        for len in 0..bytes.len() {
            assert!(decode(&bytes[..len]).is_err());
        }
        let mut bad = bytes.clone();
        bad.push(0);
        assert!(decode(&bad).is_err());
        for count in [0, 3, 4_000_001, u64::MAX] {
            let mut bad = bytes.clone();
            bad[4..12].copy_from_slice(&count.to_le_bytes());
            assert!(decode(&bad).is_err());
        }
        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert!(decode(&bad).is_err());
        for offset in [140, 152] {
            let mut bad = bytes.clone();
            bad[offset..offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
            assert!(decode(&bad).is_err());
        }
        let mut bad = bytes;
        bad[12..20].copy_from_slice(&f64::INFINITY.to_le_bytes());
        assert!(decode(&bad).is_err());
        let mut input = fixture();
        input.target.pop();
        assert!(encode(&input).is_err());
    }
}

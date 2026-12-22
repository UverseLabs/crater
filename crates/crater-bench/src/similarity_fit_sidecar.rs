//! Exact source-ordered proper-similarity inputs and all-call transform traces.

pub use crate::rigid_fit_sidecar::{
    HEADER_BYTES, MAX_BYTES, MAX_PAIRS, MAX_TRACE_BYTES, MAX_TRACE_RECORDS, RigidPairInput,
    decode_trace, encode_trace, sha256,
};

pub const FORMAT: &str = "SFP1-count-u64-transform-f64-paired-f32le-v1";
pub type SimilarityPairInput = RigidPairInput;

pub fn encode(input: &SimilarityPairInput) -> Result<Vec<u8>, &'static str> {
    crate::rigid_fit_sidecar::encode_with_magic(input, b"SFP1")
}

pub fn decode(bytes: &[u8]) -> Result<SimilarityPairInput, &'static str> {
    crate::rigid_fit_sidecar::decode_with_magic(bytes, b"SFP1")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> SimilarityPairInput {
        SimilarityPairInput {
            source: vec![
                [1.0, -0.0, 3.0],
                [4.0, 5.0, 6.0],
                [7.0, 8.0, 9.0],
                [10.0, 11.0, 13.0],
            ],
            target: vec![
                [2.0, 3.0, 4.0],
                [5.0, 6.0, 7.0],
                [8.0, 9.0, 10.0],
                [11.0, 12.0, 14.0],
            ],
            expected: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
            ],
        }
    }

    #[test]
    fn similarity_magic_is_distinct_and_round_trips_exact_bits() {
        let input = fixture();
        let bytes = encode(&input).unwrap();
        assert_eq!(&bytes[..4], b"SFP1");
        assert_eq!(encode(&decode(&bytes).unwrap()).unwrap(), bytes);
        assert_eq!(
            decode(&bytes).unwrap().source[0][1].to_bits(),
            (-0.0_f32).to_bits()
        );
        assert!(crate::rigid_fit_sidecar::decode(&bytes).is_err());
        let mut wrong_magic = bytes;
        wrong_magic[..4].copy_from_slice(b"RFP1");
        assert!(decode(&wrong_magic).is_err());
    }
}

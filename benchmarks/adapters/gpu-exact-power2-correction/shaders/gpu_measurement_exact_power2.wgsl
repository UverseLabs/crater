// SOURCE-ONLY shared corrected normalization. No build/GPU/precision/performance certificate.
// Original vector_flags() remains in the caller module; do not remove it.
// Source storage must be array<vec4<u32>> over the ORIGINAL16-byte position buffer.
struct ExactScaleSpec { shift:i32, valid:u32 }
struct ExactScaledWord { bits:u32, flags:u32 }
struct ExactNormalizedPosition { xyz_bits:vec3<u32>, flags:u32 }

fn exact_power2_spec(first_bits:u32,second_bits:u32)->ExactScaleSpec {
    let first_bias=(first_bits>>23u)&255u;
    let second_bias=(second_bits>>23u)&255u;
    // Both coefficients must be positive NORMAL exact powers of two.
    if ((first_bits&0x807fffffu)!=0u || (second_bits&0x807fffffu)!=0u ||
        first_bias==0u || first_bias==255u || second_bias==0u || second_bias==255u) {
        return ExactScaleSpec(0,0u);
    }
    let first_shift=i32(first_bias)-127;
    let second_shift=i32(second_bias)-127;
    // Original immutable CPU metadata always has monotonic same-direction shifts.
    // This also prevents a hidden nonnormal intermediate with normal endpoints.
    if ((first_shift<0 && second_shift>0) || (first_shift>0 && second_shift<0)) {
        return ExactScaleSpec(0,0u);
    }
    return ExactScaleSpec(first_shift+second_shift,1u);
}
fn exact_power2_word(source:u32,shift:i32)->ExactScaledWord {
    let magnitude=source&0x7fffffffu;
    let sign=source&0x80000000u;
    if (magnitude==0u) {
        return ExactScaledWord(source,0u); // +0/-0 sign preserved exactly
    }
    let source_bias=(source>>23u)&255u;
    if (source_bias==255u) {
        // Preserve Inf or ALL original NaN sign/payload/signaling bits in transport.
        // No floating multiply or NaN quieting happens in this normalization helper.
        return ExactScaledWord(source,1u);
    }
    if (source_bias==0u) {
        // Explicit RAW source-subnormal refusal, even if scaling could rescue it.
        // Original CPU preflight excludes every nonzero raw subnormal coordinate.
        return ExactScaledWord(sign,4u); // specified refused signed-zero payload
    }
    let target_bias=i32(source_bias)+shift;
    if (target_bias<1) {
        // Nonzero value outside NORMAL scaled range: reject, never silently FTZ.
        return ExactScaledWord(sign,4u);
    }
    if (target_bias>254) {
        // Finite source scaled beyond binary32 finite range -> signed infinity.
        return ExactScaledWord(sign|0x7f800000u,1u);
    }
    // EXACT safe-domain scale: preserve all23 fraction bits and the sign bit.
    let scaled=(source&0x807fffffu)|(u32(target_bias)<<23u);
    return ExactScaledWord(scaled,0u);
}
fn exact_power2_xyz(source_bits:vec3<u32>,spec:ExactScaleSpec)->ExactNormalizedPosition {
    // Host must reject invalid immutable metadata BEFORE dispatch. Defensive
    // unsupported-arithmetic flag4 prevents any malformed metadata yielding success.
    if (spec.valid==0u) {return ExactNormalizedPosition(vec3<u32>(0u),4u);}
    let x=exact_power2_word(source_bits.x,spec.shift);
    let y=exact_power2_word(source_bits.y,spec.shift);
    let z=exact_power2_word(source_bits.z,spec.shift);
    let bits=vec3<u32>(x.bits,y.bits,z.bits);
    // Retain ORIGINAL post-normalization classifier as well as explicit reasons.
    let flags=x.flags|y.flags|z.flags|vector_flags(bitcast<vec3<f32>>(bits));
    return ExactNormalizedPosition(bits,flags);
}
// CALLER SKETCH (same code/policy for corrected control and fresh normalizer):
// let spec=exact_power2_spec(bitcast<u32>(parameters.scales.x),
//                           bitcast<u32>(parameters.scales.y));
// let record=exact_power2_xyz(original_position_words[vertex].xyz,spec);
// Control: bitcast record.xyz_bits to f32 ONLY AFTER original index guard/cyclic
// rotation; seed coordinate flags from record.flags and run unchanged geometry.
// Candidate: write all16 record bytes EVERY compute's fresh normalizer pass,
// then geometry loads the same XYZ bits/flags; unused vertex flags never global.
// NO floating coefficient multiplication, coordinate multiplication, clamp,
// approximate rescale, legacy floating fallback, or guard-free geometry branch.




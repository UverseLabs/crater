//! SOURCE-ONLY shared immutable coefficient validation and WGSL composition.
//! Used as a private child of each corrected measurement module.
use super::*;

pub(super) fn validate_coefficients(member:usize,first:f32,second:f32,world_exponent:i32)->TrialResult<()> {
    let first_bits=first.to_bits();
    let second_bits=second.to_bits();
    let first_bias=(first_bits>>23)&255;
    let second_bias=(second_bits>>23)&255;
    if first_bits&0x807fffff!=0 || second_bits&0x807fffff!=0 ||
        first_bias==0 || first_bias==255 || second_bias==0 || second_bias==255 {
        return Err(unsupported(member,"normalization coefficients are not positive normal exact powers of two"));
    }
    let first_shift=first_bias as i32-127;
    let second_shift=second_bias as i32-127;
    let shift=world_exponent.checked_neg().ok_or_else(||unsupported(member,"normalization exponent metadata overflow"))?;
    let expected_first=shift/2;
    let expected_second=shift.checked_sub(expected_first).ok_or_else(||unsupported(member,"normalization split metadata overflow"))?;
    if first_shift!=expected_first || second_shift!=expected_second || first_shift+second_shift!=shift {
        return Err(unsupported(member,"normalization coefficients disagree with original split/world exponent"));
    }
    if (first_shift<0 && second_shift>0) || (first_shift>0 && second_shift<0) {
        return Err(unsupported(member,"normalization coefficients have an unsafe opposed intermediate"));
    }
    Ok(())
}
pub(super) fn compose_shader(body:&str)->TrialResult<String> {
    let helper=include_str!("shaders/gpu_measurement_exact_power2.wgsl");
    let bytes=helper.len().checked_add(body.len()).and_then(|n|n.checked_add(1))
        .ok_or(GpuMeshAssetError::IndexCapacity)?;
    let mut composed=String::new();
    composed.try_reserve_exact(bytes).map_err(|_|GpuMeshAssetError::Allocation {resource:"exact power2 composed WGSL source"})?;
    composed.push_str(helper);composed.push('\n');composed.push_str(body);
    Ok(composed)
}


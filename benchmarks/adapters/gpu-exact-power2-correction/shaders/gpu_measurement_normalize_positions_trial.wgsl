// SOURCE-ONLY fresh-per-compute normalization of ORIGINAL live padded positions.
// Logical XYZ are transported as raw bits; no numerical float->integer conversion.
struct Parameters {
    counts:vec4<u32>,
    scales:vec4<f32>,
    budgets:vec4<f32>,
}
struct NormalizedPosition { xyz_bits:vec3<u32>, flags:u32 }
@group(0) @binding(0) var<storage,read> source_positions:array<vec4<u32>>;
@group(0) @binding(1) var<uniform> parameters:Parameters;
@group(0) @binding(2) var<storage,read_write> normalized_positions:array<NormalizedPosition>;
fn nonfinite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u; }
fn subnormal(x: f32) -> bool {
    let bits = bitcast<u32>(x) & 0x7fffffffu;
    return bits != 0u && (bits & 0x7f800000u) == 0u;
}
fn scalar_flags(x: f32) -> u32 {
    var flags = 0u;
    if (nonfinite(x)) { flags |= 1u; }
    if (subnormal(x)) { flags |= 4u; }
    return flags;
}
fn vector_flags(x: vec3<f32>) -> u32 {
    return scalar_flags(x.x) | scalar_flags(x.y) | scalar_flags(x.z);
}

@compute @workgroup_size(128)
fn normalize_positions(@builtin(local_invocation_index) lane:u32,
    @builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) groups:vec3<u32>) {
    let slot=group.x+group.y*groups.x;
    let index=slot*128u+lane;
    if (index<arrayLength(&source_positions)) {
        // Shared corrected integer normalization, freshly observing original bits.
        let spec=exact_power2_spec(bitcast<u32>(parameters.scales.x),bitcast<u32>(parameters.scales.y));
        let record=exact_power2_xyz(source_positions[index].xyz,spec);
        // Per-vertex flags ONLY; unreferenced/invalid-face vertices never globally refuse.
        normalized_positions[index]=NormalizedPosition(record.xyz_bits,record.flags);
    }
}


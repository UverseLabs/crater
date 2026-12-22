const UNSUPPORTED: i32 = 3;


const MAX_SPREAD: u32 = 56u;


// An integer XOR with a zero the compiler cannot fold (no bindable buffer has
// 2^31 elements): float algebra cannot see through it, so the evaluation
// order the error bounds assume is the one executed.
var<private> exact_zero: u32;

fn exact_opaque(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ exact_zero);
}

fn exact_opaque3(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(exact_opaque(v.x), exact_opaque(v.y), exact_opaque(v.z));
}

// Positive and negative zero are the same coordinate.
fn canonical(bits: vec3<u32>) -> vec3<u32> {
    return select(bits, vec3<u32>(0u), bits == vec3<u32>(0x80000000u));
}

// Whether a coordinate is nonzero with magnitude below 2^-103 (bitwise).
fn tiny3(bits: vec3<u32>) -> bool {
    let magnitude = bits & vec3<u32>(0x7fffffffu);
    return any((magnitude != vec3<u32>(0u)) & (magnitude < vec3<u32>(0x0c000000u)));
}

// ---------------------------------------------------------------------------
// Certified f32 filter (gpu_mesh_query.wgsl `certified_orient3d`): relative
// bound 2^-19 of the permanent, 4.5x the worst f32 rounding of the
// evaluation for any contraction or summation order; absolute terms cover
// products flushed to zero. Inputs exclude nonzero |x| < 2^-103, so every
// nonzero difference is a normal f32.
const ORIENT3D_BOUND: f32 = 1.9073486328125e-6;
const FLUSH_SCALE_BOUND: f32 = 4.70197740328915e-38;
const FLUSH_BOUND: f32 = 7.52316384526264e-37;

// Shewchuk's det[a - q; b - q; c - q] in f32 and a bound on its error.
fn shewchuk_value(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, q: vec3<f32>) -> vec2<f32> {
    let ad = exact_opaque3(a - q);
    let bd = exact_opaque3(b - q);
    let cd = exact_opaque3(c - q);
    let bc0 = exact_opaque(bd.y * cd.z);
    let bc1 = exact_opaque(bd.z * cd.y);
    let ca0 = exact_opaque(cd.y * ad.z);
    let ca1 = exact_opaque(cd.z * ad.y);
    let ab0 = exact_opaque(ad.y * bd.z);
    let ab1 = exact_opaque(ad.z * bd.y);
    let determinant = ad.x * (bc0 - bc1) + bd.x * (ca0 - ca1) + cd.x * (ab0 - ab1);
    let permanent = (abs(bc0) + abs(bc1)) * abs(ad.x)
        + (abs(ca0) + abs(ca1)) * abs(bd.x)
        + (abs(ab0) + abs(ab1)) * abs(cd.x);
    let bound = ORIENT3D_BOUND * permanent
        + FLUSH_SCALE_BOUND * (abs(ad.x) + abs(bd.x) + abs(cd.x))
        + FLUSH_BOUND;
    return vec2<f32>(exact_opaque(determinant), bound);
}

// ---------------------------------------------------------------------------
// Exact integers: 256-bit two's complement in eight u32 limbs (low first).
// Every value stays within (-2^255, 2^255); the spread limit guarantees
// that.

fn mul_wide(x: u32, y: u32) -> vec2<u32> {
    let x0 = x & 0xffffu;
    let x1 = x >> 16u;
    let y0 = y & 0xffffu;
    let y1 = y >> 16u;
    let p00 = x0 * y0;
    let p01 = x0 * y1;
    let p10 = x1 * y0;
    let p11 = x1 * y1;
    let middle = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let low = (p00 & 0xffffu) | (middle << 16u);
    let high = p11 + (p01 >> 16u) + (p10 >> 16u) + (middle >> 16u);
    return vec2<u32>(low, high);
}

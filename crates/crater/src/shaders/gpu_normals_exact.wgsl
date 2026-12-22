// Face normals with the bits of the CPU's `face_normals` (appended to
// gpu_softf64.wgsl). Per triangle the CPU takes one of three results:
//
// - a repeated index gives +0;
// - otherwise the f32 path: ab = b - a, ac = c - a, n = ab x ac,
//   s = |n|^2 and e = |ab|^2 |ac|^2 in f32; when s is finite and
//   s > e * 1e-8 the normal is n * (1 / sqrt(s)), all in f32;
// - otherwise the f64 path: the same cross product in f64, +0 when
//   |n|^2 <= |ab|^2 |ac|^2 * 1e-12, else (n / sqrt(|n|^2)) narrowed to f32.
//
// Every operation here is one of gpu_softf64.wgsl's correctly rounded
// binary64 operations on integer bit patterns, so subnormal flushing, fused
// multiply-add and reassociation cannot touch it. An f32 operation is its
// binary64 counterpart narrowed once to f32: binary64 holds every product of
// two f32 values exactly, and for sums, quotients and square roots the double
// rounding through 53 bits is innocuous for a 24-bit target (53 >= 2 * 24 + 2),
// so each narrowed result is the correctly rounded f32 result the CPU computes.
// Positions are read as bit patterns.
//
// Loops have an opaque trip count (`exact_zero`): D3D12's FXC inlines every
// call and unrolls every countable loop, and its compile time grows with
// every software operation written out (unrolled, these kernels took
// minutes; rolled per vector step, 2-27 s each). The software paths are
// therefore programs for one interpreter loop (`vm_run`, below), about 1-2 s
// each.

@group(0) @binding(0)
var<storage, read> exact_positions: array<vec4<u32>>;

@group(0) @binding(1)
var<storage, read> exact_triangles: array<vec4<u32>>;

@group(0) @binding(4)
var<storage, read_write> exact_normals: array<vec4<u32>>;

const EXACT_WORKGROUP_SIZE: u32 = 128u;
// 1.0e-8_f32 and 1.0e-12_f64.
const F32_COLLINEARITY_LIMIT: u32 = 0x322BCC77u;
const F64_COLLINEARITY_LIMIT: vec2<u32> = vec2<u32>(0x3D719799u, 0x812DEA11u);
const F64_ONE: vec2<u32> = vec2<u32>(0x3FF00000u, 0u);

// Always 0 (a padding word or the first incidence offset, read from memory):
// XOR-opaque intermediates and opaque loop bounds.
var<private> exact_zero: u32;

// The f32 path in hardware f32, guarded. WGSL's f32 +, - and * are
// correctly rounded; what can still differ from the CPU is subnormal
// flushing, contraction into fma and reassociation. Every intermediate
// passes through an XOR with a zero the compiler cannot see (`hw`), so no
// product meets an addition and no sum is regrouped; and the path is taken
// only when no operand or result can be subnormal: every coordinate is +-0
// or in [2^-100, 2^29), every difference and cross component is +-0 or at
// least 2^-100, and a product is +-0 only when one of its operands is (a
// flushed product is caught) and otherwise at least 2^-100. Differences of
// such values are multiples of 2^-123, so they are exact-rounded normals or
// zeros; the 2^29 bound keeps every intermediate below 2^125, so nothing
// overflows and the CPU's finiteness test passes. The square root and the
// reciprocal are correctly rounded in integer arithmetic. .w = 1 when this
// result is the CPU's, 2 when the CPU's collinearity test sends it to f64,
// 0 when a guard failed (the software path then decides).


// 2^-100 and 2^29.
const TAME_MIN: u32 = 0x0D800000u;
const COORDINATE_LIMIT: u32 = 0x4E000000u;

fn hw(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ exact_zero);
}

fn hw3(x: vec3<f32>) -> vec3<f32> {
    return bitcast<vec3<f32>>(bitcast<vec3<u32>>(x) ^ vec3<u32>(exact_zero));
}

fn magnitude3(x: vec3<f32>) -> vec3<u32> {
    return bitcast<vec3<u32>>(x) & vec3<u32>(0x7FFFFFFFu);
}

// +-0, or in [2^-100, 2^29) (a coordinate) / [2^-100, inf) (an intermediate).
fn tame3(x: vec3<f32>, upper: u32) -> bool {
    let m = magnitude3(x);
    return all((m == vec3<u32>(0u)) | ((m >= vec3<u32>(TAME_MIN)) & (m < vec3<u32>(upper))));
}

// p = x * y: tame, and +-0 only when x or y is.
fn tame_product3(p: vec3<f32>, x: vec3<f32>, y: vec3<f32>) -> bool {
    let zero = vec3<u32>(0u);
    return tame3(p, 0x7F800000u)
        && all((magnitude3(p) != zero) | (magnitude3(x) == zero) | (magnitude3(y) == zero));
}

// Correctly rounded square root of a positive normal f32 (digit by digit:
// 25 result bits, then round; a square root is never exactly halfway).
fn f32_sqrt_bits(x: u32) -> u32 {
    let e = i32(x >> 23u) - 127;
    let m = (x & 0x7FFFFFu) | 0x800000u;
    // x = m 2^(e-23); radicand m 2^s in [2^48, 2^50) with e - 23 - s even.
    let s = select(25u, 26u, (e & 1) != 0);
    let high = m >> (32u - s);
    let low = m << s;
    var remainder = 0u;
    var root = 0u;
    // The bound is opaque (exact_zero = 0) so FXC keeps the loop rolled.
    for (var i = 24; i >= i32(exact_zero); i -= 1) {
        let shift = u32(2 * i);
        var pair: u32;
        if shift >= 32u {
            pair = (high >> (shift - 32u)) & 3u;
        } else {
            pair = (low >> shift) & 3u;
        }
        remainder = (remainder << 2u) | pair;
        let trial = (root << 2u) | 1u;
        if remainder >= trial {
            remainder -= trial;
            root = (root << 1u) | 1u;
        } else {
            root = root << 1u;
        }
    }
    let exponent = (e - 23 - i32(s)) / 2 + 24;
    // A rounding carry into 2^24 moves into the exponent field.
    return (u32(exponent + 127) << 23u) + ((root >> 1u) + (root & 1u)) - 0x800000u;
}

// Correctly rounded 1 / y for a positive normal f32 (long division: 25
// quotient bits, then round; never exactly halfway unless exact).
fn f32_reciprocal_bits(y: u32) -> u32 {
    let e = i32(y >> 23u) - 127;
    let m = (y & 0x7FFFFFu) | 0x800000u;
    if m == 0x800000u {
        return u32(127 - e) << 23u;
    }
    // 2^48 / m: 2^24 / m = 1 remainder 2^24 - m, then 24 more bits.
    var remainder = 0x1000000u - m;
    var quotient = 1u;
    for (var i = 0u; i < 24u + exact_zero; i += 1u) {
        remainder = remainder << 1u;
        quotient = quotient << 1u;
        if remainder >= m {
            remainder -= m;
            quotient |= 1u;
        }
    }
    return (u32(126 - e) << 23u) + ((quotient >> 1u) + (quotient & 1u)) - 0x800000u;
}

fn hardware_face_normal(a: vec3<u32>, b: vec3<u32>, c: vec3<u32>) -> vec4<u32> {
    let guard_failed = vec4<u32>(0u);
    let af = bitcast<vec3<f32>>(a);
    let bf = bitcast<vec3<f32>>(b);
    let cf = bitcast<vec3<f32>>(c);
    if !tame3(af, COORDINATE_LIMIT) || !tame3(bf, COORDINATE_LIMIT)
        || !tame3(cf, COORDINATE_LIMIT) {
        return guard_failed;
    }
    let ab = hw3(bf - af);
    let ac = hw3(cf - af);
    if !tame3(ab, 0x7F800000u) || !tame3(ac, 0x7F800000u) {
        return guard_failed;
    }
    // n.x = ab.y ac.z - ac.y ab.z, and cyclically.
    let left = hw3(ab.yzx * ac.zxy);
    let right = hw3(ac.yzx * ab.zxy);
    if !tame_product3(left, ab.yzx, ac.zxy) || !tame_product3(right, ac.yzx, ab.zxy) {
        return guard_failed;
    }
    let n = hw3(left - right);
    let n2 = hw3(n * n);
    let ab2 = hw3(ab * ab);
    let ac2 = hw3(ac * ac);
    if !tame3(n, 0x7F800000u) || !tame_product3(n2, n, n) || !tame_product3(ab2, ab, ab)
        || !tame_product3(ac2, ac, ac) {
        return guard_failed;
    }
    let normal_squared = hw(hw(n2.x + n2.y) + n2.z);
    let ab_squared = hw(hw(ab2.x + ab2.y) + ab2.z);
    let ac_squared = hw(hw(ac2.x + ac2.y) + ac2.z);
    let edge_product = hw(ab_squared * ac_squared);
    let limit_factor = bitcast<f32>(F32_COLLINEARITY_LIMIT);
    let limit = hw(edge_product * limit_factor);
    if !tame_product3(
        vec3<f32>(edge_product, limit, 1.0),
        vec3<f32>(ab_squared, edge_product, 1.0),
        vec3<f32>(ac_squared, limit_factor, 1.0),
    ) {
        return guard_failed;
    }
    // Both are non-negative, so their bit patterns order them.
    if bitcast<u32>(normal_squared) <= bitcast<u32>(limit) {
        return vec4<u32>(0u, 0u, 0u, 2u);
    }
    let inverse = bitcast<f32>(f32_reciprocal_bits(f32_sqrt_bits(bitcast<u32>(normal_squared))));
    let normal = hw3(n * inverse);
    if !tame_product3(normal, n, vec3<f32>(inverse)) {
        return guard_failed;
    }
    return vec4<u32>(bitcast<vec3<u32>>(normal), 1u);
}

// Three binary64 values.
struct V64 {
    x: vec2<u32>,
    y: vec2<u32>,
    z: vec2<u32>,
}

fn v64_rotate(v: V64) -> V64 {
    return V64(v.y, v.z, v.x);
}

// Appends `value` as .z, dropping .x.
fn v64_push(v: V64, value: vec2<u32>) -> V64 {
    return V64(v.y, v.z, value);
}

// The sum pass's fallback normalization, written out rolled per vector step
// (as a program it saved no FXC time there: the sum pass already holds an
// addition and the guarded normalization).

// ((+0 + x x) + y y) + z z, glam's order (the leading +0 is exact).
fn v64_length_squared(v_in: V64) -> vec2<u32> {
    var sum = vec2<u32>(0u);
    var v = v_in;
    for (var k = 0u; k < 3u + exact_zero; k += 1u) {
        sum = f64_add(sum, f64_mul(v.x, v.x));
        v = v64_rotate(v);
    }
    return sum;
}

// v / length in binary64, one division site.
fn v64_divide(n_in: V64, length: vec2<u32>) -> V64 {
    var n = n_in;
    for (var k = 0u; k < 3u + exact_zero; k += 1u) {
        n = v64_push(n, f64_div(n.x, length));
    }
    return n;
}

fn v64_narrow(v: V64) -> vec3<u32> {
    var n = v;
    var out = vec3<u32>(0u);
    for (var k = 0u; k < 3u + exact_zero; k += 1u) {
        out = vec3<u32>(out.yz, f32_bits_from_f64(n.x));
        n = v64_rotate(n);
    }
    return out;
}

// `normalized_f32` of a binary64 sum: +0 for a zero or non-finite squared
// length, else (v / |v|) narrowed.
fn v64_normalized_f32(v: V64) -> vec3<u32> {
    let squared = v64_length_squared(v);
    let magnitude = f64_magnitude(squared);
    if u64_is_zero(magnitude) || (magnitude.x & 0x7FF00000u) == 0x7FF00000u {
        return vec3<u32>(0u);
    }
    return v64_narrow(v64_divide(v, f64_sqrt(squared)));
}

// Software binary64 programs. FXC (D3D12) inlines every call, and each
// software operation written out in a kernel cost it up to a few seconds of
// compile time; so the software paths are short programs for one interpreter
// loop (`vm_run`), which holds one site each of addition, multiplication,
// division and square root whatever the program. Registers (`vm`) hold
// binary64 bit patterns. An instruction flagged VM_F32 rounds its result to
// f32 and widens it back, exactly: the CPU's f32 operation (see the top of
// this file). Check instructions end a program where the CPU's tests leave
// the path, so no operation sees an operand the software arithmetic does
// not support (non-finite values).

const VM_ADD: u32 = 0u;
const VM_SUB: u32 = 1u;
const VM_MUL: u32 = 2u;
const VM_DIV: u32 = 3u;
const VM_SQRT: u32 = 4u;
// Stop unless |a| < |b| (non-negative operands).
const VM_LESS: u32 = 5u;
// Stop when a is zero, infinite or NaN.
const VM_POSITIVE: u32 = 6u;
// Round the result to f32 and widen it back; stop when it is infinite or NaN.
const VM_F32: u32 = 8u;

// Corners a, b, c (three registers each), edges, cross product, scratch,
// constants, squared lengths, results.
const R_A: u32 = 0u;
const R_B: u32 = 3u;
const R_C: u32 = 6u;
const R_AB: u32 = 9u;
const R_AC: u32 = 12u;
const R_N: u32 = 15u;
const R_T0: u32 = 18u;
const R_T1: u32 = 19u;
const R_ZERO: u32 = 20u;
const R_NN: u32 = 21u;
const R_ABAB: u32 = 22u;
const R_ACAC: u32 = 23u;
const R_LIMIT64: u32 = 24u;
const R_EDGES: u32 = 25u;
const R_LIMIT: u32 = 26u;
const R_LENGTH: u32 = 27u;
const R_ONE: u32 = 28u;
const R_Q: u32 = 29u;
const R_LIMIT32: u32 = 32u;
const R_INVERSE: u32 = 33u;

// A function-local register file, passed by pointer: a module-scope
// `var<private>` is zero-initialized at every thread's start, which wrote
// 272 bytes per thread (most of them exit at once) and cost a dispatch over
// half a million triangles about 0.1 ms.
alias VmRegisters = array<vec2<u32>, 34>;

// 1.0e-8_f32 widened.
const F32_COLLINEARITY_LIMIT_WIDE: vec2<u32> = vec2<u32>(0x3E45798Eu, 0xE0000000u);

const VM_CROSS: u32 = 0u;
const VM_CROSS_LENGTH: u32 = 36u;
const VM_UNIT_LENGTH: u32 = 4u;
const VM_FACE_F32: u32 = 40u;
const VM_FACE_F32_LENGTH: u32 = 41u;
const VM_NORMALIZE: u32 = 81u;
const VM_NORMALIZE_LENGTH: u32 = 11u;

// (operation | VM_F32, destination, a, b)
const VM_PROGRAM = array<vec4<u32>, 92>(
    // VM_CROSS: the CPU's binary64 cross product (`valid_face_cross`), stops
    // when the triangle is skipped.
    // ab = b - a, ac = c - a.
    vec4<u32>(VM_SUB, R_AB, R_B, R_A),
    vec4<u32>(VM_SUB, R_AC, R_C, R_A),
    vec4<u32>(VM_SUB, R_AB + 1u, R_B + 1u, R_A + 1u),
    vec4<u32>(VM_SUB, R_AC + 1u, R_C + 1u, R_A + 1u),
    vec4<u32>(VM_SUB, R_AB + 2u, R_B + 2u, R_A + 2u),
    vec4<u32>(VM_SUB, R_AC + 2u, R_C + 2u, R_A + 2u),
    // n.x = ab.y ac.z - ac.y ab.z, and cyclically.
    vec4<u32>(VM_MUL, R_T0, R_AB + 1u, R_AC + 2u),
    vec4<u32>(VM_MUL, R_T1, R_AC + 1u, R_AB + 2u),
    vec4<u32>(VM_SUB, R_N, R_T0, R_T1),
    vec4<u32>(VM_MUL, R_T0, R_AB + 2u, R_AC),
    vec4<u32>(VM_MUL, R_T1, R_AC + 2u, R_AB),
    vec4<u32>(VM_SUB, R_N + 1u, R_T0, R_T1),
    vec4<u32>(VM_MUL, R_T0, R_AB, R_AC + 1u),
    vec4<u32>(VM_MUL, R_T1, R_AC, R_AB + 1u),
    vec4<u32>(VM_SUB, R_N + 2u, R_T0, R_T1),
    // |n|^2, |ab|^2, |ac|^2 as ((+0 + x x) + y y) + z z.
    vec4<u32>(VM_MUL, R_T0, R_N, R_N),
    vec4<u32>(VM_ADD, R_NN, R_ZERO, R_T0),
    vec4<u32>(VM_MUL, R_T0, R_N + 1u, R_N + 1u),
    vec4<u32>(VM_ADD, R_NN, R_NN, R_T0),
    vec4<u32>(VM_MUL, R_T0, R_N + 2u, R_N + 2u),
    vec4<u32>(VM_ADD, R_NN, R_NN, R_T0),
    vec4<u32>(VM_MUL, R_T0, R_AB, R_AB),
    vec4<u32>(VM_ADD, R_ABAB, R_ZERO, R_T0),
    vec4<u32>(VM_MUL, R_T0, R_AB + 1u, R_AB + 1u),
    vec4<u32>(VM_ADD, R_ABAB, R_ABAB, R_T0),
    vec4<u32>(VM_MUL, R_T0, R_AB + 2u, R_AB + 2u),
    vec4<u32>(VM_ADD, R_ABAB, R_ABAB, R_T0),
    vec4<u32>(VM_MUL, R_T0, R_AC, R_AC),
    vec4<u32>(VM_ADD, R_ACAC, R_ZERO, R_T0),
    vec4<u32>(VM_MUL, R_T0, R_AC + 1u, R_AC + 1u),
    vec4<u32>(VM_ADD, R_ACAC, R_ACAC, R_T0),
    vec4<u32>(VM_MUL, R_T0, R_AC + 2u, R_AC + 2u),
    vec4<u32>(VM_ADD, R_ACAC, R_ACAC, R_T0),
    // Kept when |ab|^2 |ac|^2 limit < |n|^2.
    vec4<u32>(VM_MUL, R_EDGES, R_ABAB, R_ACAC),
    vec4<u32>(VM_MUL, R_LIMIT, R_EDGES, R_LIMIT64),
    vec4<u32>(VM_LESS, 0u, R_LIMIT, R_NN),
    // VM_UNIT: n / sqrt(|n|^2) into R_Q.
    vec4<u32>(VM_SQRT, R_LENGTH, R_NN, 0u),
    vec4<u32>(VM_DIV, R_Q, R_N, R_LENGTH),
    vec4<u32>(VM_DIV, R_Q + 1u, R_N + 1u, R_LENGTH),
    vec4<u32>(VM_DIV, R_Q + 2u, R_N + 2u, R_LENGTH),
    // VM_FACE_F32: the CPU's f32 face normal, n * (1 / sqrt(|n|^2)) in f32
    // operations, stops where the CPU falls back to binary64.
    // ab = b - a, ac = c - a.
    vec4<u32>(VM_SUB | VM_F32, R_AB, R_B, R_A),
    vec4<u32>(VM_SUB | VM_F32, R_AC, R_C, R_A),
    vec4<u32>(VM_SUB | VM_F32, R_AB + 1u, R_B + 1u, R_A + 1u),
    vec4<u32>(VM_SUB | VM_F32, R_AC + 1u, R_C + 1u, R_A + 1u),
    vec4<u32>(VM_SUB | VM_F32, R_AB + 2u, R_B + 2u, R_A + 2u),
    vec4<u32>(VM_SUB | VM_F32, R_AC + 2u, R_C + 2u, R_A + 2u),
    // n.x = ab.y ac.z - ac.y ab.z, and cyclically.
    vec4<u32>(VM_MUL | VM_F32, R_T0, R_AB + 1u, R_AC + 2u),
    vec4<u32>(VM_MUL | VM_F32, R_T1, R_AC + 1u, R_AB + 2u),
    vec4<u32>(VM_SUB | VM_F32, R_N, R_T0, R_T1),
    vec4<u32>(VM_MUL | VM_F32, R_T0, R_AB + 2u, R_AC),
    vec4<u32>(VM_MUL | VM_F32, R_T1, R_AC + 2u, R_AB),
    vec4<u32>(VM_SUB | VM_F32, R_N + 1u, R_T0, R_T1),
    vec4<u32>(VM_MUL | VM_F32, R_T0, R_AB, R_AC + 1u),
    vec4<u32>(VM_MUL | VM_F32, R_T1, R_AC, R_AB + 1u),
    vec4<u32>(VM_SUB | VM_F32, R_N + 2u, R_T0, R_T1),
    // |n|^2, |ab|^2, |ac|^2 as ((+0 + x x) + y y) + z z.
    vec4<u32>(VM_MUL | VM_F32, R_T0, R_N, R_N),
    vec4<u32>(VM_ADD | VM_F32, R_NN, R_ZERO, R_T0),
    vec4<u32>(VM_MUL | VM_F32, R_T0, R_N + 1u, R_N + 1u),
    vec4<u32>(VM_ADD | VM_F32, R_NN, R_NN, R_T0),
    vec4<u32>(VM_MUL | VM_F32, R_T0, R_N + 2u, R_N + 2u),
    vec4<u32>(VM_ADD | VM_F32, R_NN, R_NN, R_T0),
    vec4<u32>(VM_MUL | VM_F32, R_T0, R_AB, R_AB),
    vec4<u32>(VM_ADD | VM_F32, R_ABAB, R_ZERO, R_T0),
    vec4<u32>(VM_MUL | VM_F32, R_T0, R_AB + 1u, R_AB + 1u),
    vec4<u32>(VM_ADD | VM_F32, R_ABAB, R_ABAB, R_T0),
    vec4<u32>(VM_MUL | VM_F32, R_T0, R_AB + 2u, R_AB + 2u),
    vec4<u32>(VM_ADD | VM_F32, R_ABAB, R_ABAB, R_T0),
    vec4<u32>(VM_MUL | VM_F32, R_T0, R_AC, R_AC),
    vec4<u32>(VM_ADD | VM_F32, R_ACAC, R_ZERO, R_T0),
    vec4<u32>(VM_MUL | VM_F32, R_T0, R_AC + 1u, R_AC + 1u),
    vec4<u32>(VM_ADD | VM_F32, R_ACAC, R_ACAC, R_T0),
    vec4<u32>(VM_MUL | VM_F32, R_T0, R_AC + 2u, R_AC + 2u),
    vec4<u32>(VM_ADD | VM_F32, R_ACAC, R_ACAC, R_T0),
    // (An infinite |ab|^2 or |ac|^2, which makes the CPU's limit infinite
    // or NaN, has already stopped the program: software inf * 0 would be 0.)
    // Kept when |ab|^2 |ac|^2 limit < |n|^2.
    vec4<u32>(VM_MUL | VM_F32, R_EDGES, R_ABAB, R_ACAC),
    vec4<u32>(VM_MUL | VM_F32, R_LIMIT, R_EDGES, R_LIMIT32),
    vec4<u32>(VM_LESS, 0u, R_LIMIT, R_NN),
    vec4<u32>(VM_SQRT | VM_F32, R_LENGTH, R_NN, 0u),
    vec4<u32>(VM_DIV | VM_F32, R_INVERSE, R_ONE, R_LENGTH),
    vec4<u32>(VM_MUL | VM_F32, R_Q, R_N, R_INVERSE),
    vec4<u32>(VM_MUL | VM_F32, R_Q + 1u, R_N + 1u, R_INVERSE),
    vec4<u32>(VM_MUL | VM_F32, R_Q + 2u, R_N + 2u, R_INVERSE),
    // VM_NORMALIZE: `normalized_f32` of R_N (before narrowing), stops when
    // |R_N|^2 is zero or not finite.
    vec4<u32>(VM_MUL, R_T0, R_N, R_N),
    vec4<u32>(VM_ADD, R_NN, R_ZERO, R_T0),
    vec4<u32>(VM_MUL, R_T0, R_N + 1u, R_N + 1u),
    vec4<u32>(VM_ADD, R_NN, R_NN, R_T0),
    vec4<u32>(VM_MUL, R_T0, R_N + 2u, R_N + 2u),
    vec4<u32>(VM_ADD, R_NN, R_NN, R_T0),
    vec4<u32>(VM_POSITIVE, 0u, R_NN, 0u),
    vec4<u32>(VM_SQRT, R_LENGTH, R_NN, 0u),
    vec4<u32>(VM_DIV, R_Q, R_N, R_LENGTH),
    vec4<u32>(VM_DIV, R_Q + 1u, R_N + 1u, R_LENGTH),
    vec4<u32>(VM_DIV, R_Q + 2u, R_N + 2u, R_LENGTH),
);

// Runs `count` instructions from `start`; false when a check stopped it.
fn vm_run(vm: ptr<function, VmRegisters>, start: u32, count: u32) -> bool {
    for (var step = 0u; step < count + exact_zero; step += 1u) {
        let word = VM_PROGRAM[start + step];
        let operation = word.x & 7u;
        let x = (*vm)[word.z];
        let y = (*vm)[word.w];
        var result: vec2<u32>;
        if operation == VM_MUL {
            result = f64_mul(x, y);
        } else if operation == VM_DIV {
            result = f64_div(x, y);
        } else if operation == VM_SQRT {
            result = f64_sqrt(x);
        } else if operation <= VM_SUB {
            result = f64_add(x, select(y, f64_neg(y), operation == VM_SUB));
        } else {
            var stop = ((x.x >> 20u) & 0x7FFu) == 0x7FFu;
            if operation == VM_LESS {
                stop = !u64_lt(f64_magnitude(x), f64_magnitude(y));
            } else if operation == VM_POSITIVE {
                stop = stop || u64_is_zero(f64_magnitude(x));
            }
            if stop {
                return false;
            }
            continue;
        }
        if (word.x & VM_F32) != 0u {
            // Any infinite or NaN f32 intermediate sends the CPU's f32 path to
            // binary64 (its finiteness and limit tests then fail), so the
            // program stops there; operands therefore stay finite.
            let narrowed = f32_bits_from_f64(result);
            if (narrowed & 0x7F800000u) == 0x7F800000u {
                return false;
            }
            result = f64_from_f32_bits(narrowed);
        }
        (*vm)[word.y] = result;
    }
    return true;
}

// The corners, widened, and the constants.
fn vm_load_triangle(vm: ptr<function, VmRegisters>, a: vec3<u32>, b: vec3<u32>, c: vec3<u32>) {
    var pa = a;
    var pb = b;
    var pc = c;
    for (var k = 0u; k < 3u + exact_zero; k += 1u) {
        (*vm)[R_A + k] = f64_from_f32_bits(pa.x);
        (*vm)[R_B + k] = f64_from_f32_bits(pb.x);
        (*vm)[R_C + k] = f64_from_f32_bits(pc.x);
        pa = pa.yzx;
        pb = pb.yzx;
        pc = pc.yzx;
    }
    (*vm)[R_ZERO] = vec2<u32>(0u);
    (*vm)[R_ONE] = F64_ONE;
    (*vm)[R_LIMIT64] = F64_COLLINEARITY_LIMIT;
    (*vm)[R_LIMIT32] = F32_COLLINEARITY_LIMIT_WIDE;
}

// R_Q narrowed to f32 (`as_vec3`).
fn vm_narrow_q(vm: ptr<function, VmRegisters>) -> vec3<u32> {
    var out = vec3<u32>(0u);
    for (var k = 0u; k < 3u + exact_zero; k += 1u) {
        out = vec3<u32>(out.yz, f32_bits_from_f64((*vm)[R_Q + k]));
    }
    return out;
}

fn vm_v64(vm: ptr<function, VmRegisters>, first: u32) -> V64 {
    return V64((*vm)[first], (*vm)[first + 1u], (*vm)[first + 2u]);
}

// The f64 path (`valid_face_geometry`), narrowed like `as_vec3`: +0 for a
// skipped triangle.
fn f64_face_normal(a: vec3<u32>, b: vec3<u32>, c: vec3<u32>) -> vec3<u32> {
    var vm: VmRegisters;
    vm_load_triangle(&vm, a, b, c);
    if !vm_run(&vm, VM_CROSS, VM_CROSS_LENGTH + VM_UNIT_LENGTH) {
        return vec3<u32>(0u);
    }
    return vm_narrow_q(&vm);
}

// A triangle's binary64 vertex-normal term: the cross product, or its unit
// normal (`valid_face_unit_normal`); +0 for a skipped triangle.
fn f64_face_term(a: vec3<u32>, b: vec3<u32>, c: vec3<u32>, unit_terms: bool) -> V64 {
    var vm: VmRegisters;
    vm_load_triangle(&vm, a, b, c);
    let zero = vec2<u32>(0u);
    if !vm_run(&vm, VM_CROSS, select(VM_CROSS_LENGTH, VM_CROSS_LENGTH + VM_UNIT_LENGTH, unit_terms)) {
        return V64(zero, zero, zero);
    }
    return vm_v64(&vm, select(R_N, R_Q, unit_terms));
}

// The software f32 path: the result with .w = 0, or .w = 2 where the CPU
// falls back to binary64.
fn soft_f32_face_normal(a: vec3<u32>, b: vec3<u32>, c: vec3<u32>) -> vec4<u32> {
    var vm: VmRegisters;
    vm_load_triangle(&vm, a, b, c);
    if !vm_run(&vm, VM_FACE_F32, VM_FACE_F32_LENGTH) {
        return vec4<u32>(0u, 0u, 0u, 2u);
    }
    return vec4<u32>(vm_narrow_q(&vm), 0u);
}

// Three passes over the triangles, so each pipeline holds one path (FXC
// compiled the three in one kernel for minutes). The output's .w is a
// work flag between them: the hardware pass writes its result with .w = 0,
// or .w = 1 (a guard failed: the software f32 path decides) or .w = 2 (the
// CPU's f32 collinearity test failed: the f64 path); the software f32 pass
// resolves .w = 1 into a result or .w = 2; the f64 pass resolves .w = 2.
// Every triangle ends with .w = 0.

fn exact_face(global_id: vec3<u32>, workgroup_count: vec3<u32>) -> u32 {
    return global_id.x + global_id.y * workgroup_count.x * EXACT_WORKGROUP_SIZE;
}

@compute @workgroup_size(128)
fn face_normals_exact(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) workgroup_count: vec3<u32>,
) {
    let face = exact_face(global_id, workgroup_count);
    if face >= arrayLength(&exact_triangles) {
        return;
    }
    let packed = exact_triangles[face];
    let triangle = packed.xyz;
    // The packed triangle's padding word is always 0.
    exact_zero = packed.w;
    var result = vec4<u32>(0u);
    if triangle.x != triangle.y && triangle.y != triangle.z && triangle.z != triangle.x {
        result = hardware_face_normal(
            exact_positions[triangle.x].xyz,
            exact_positions[triangle.y].xyz,
            exact_positions[triangle.z].xyz,
        );
        // hardware_face_normal: .w = 1 done, 2 f64, 0 guard failed.
        result.w = select(select(1u, 2u, result.w == 2u), 0u, result.w == 1u);
    }
    exact_normals[face] = result;
}

@compute @workgroup_size(128)
fn face_normals_soft_f32_exact(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) workgroup_count: vec3<u32>,
) {
    let face = exact_face(global_id, workgroup_count);
    if face >= arrayLength(&exact_triangles) || exact_normals[face].w != 1u {
        return;
    }
    let packed = exact_triangles[face];
    exact_zero = packed.w;
    exact_normals[face] = soft_f32_face_normal(
        exact_positions[packed.x].xyz,
        exact_positions[packed.y].xyz,
        exact_positions[packed.z].xyz,
    );
}

@compute @workgroup_size(128)
fn face_normals_f64_exact(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) workgroup_count: vec3<u32>,
) {
    let face = exact_face(global_id, workgroup_count);
    if face >= arrayLength(&exact_triangles) || exact_normals[face].w != 2u {
        return;
    }
    let packed = exact_triangles[face];
    exact_zero = packed.w;
    exact_normals[face] = vec4<u32>(
        f64_face_normal(
            exact_positions[packed.x].xyz,
            exact_positions[packed.y].xyz,
            exact_positions[packed.z].xyz,
        ),
        0u,
    );
}

// Vertex normals with the bits of the CPU's `vertex_normals` for the area
// and uniform weightings: each vertex's incident triangles in triangle order
// (the asset's incidence rows), the CPU's f64 terms (`valid_face_cross`, or
// `valid_face_unit_normal` = cross / sqrt(|cross|^2)) summed from +0 in that
// order, then `normalized_f32`.

@group(0) @binding(2)
var<storage, read> exact_vertex_offsets: array<u32>;

@group(0) @binding(3)
var<storage, read> exact_vertex_triangles: array<u32>;

fn vertex_normal_exact(vertex: u32, unit_terms: bool) -> vec3<u32> {
    let zero = vec2<u32>(0u);
    var sum = V64(zero, zero, zero);
    let begin = exact_vertex_offsets[vertex];
    let end = exact_vertex_offsets[vertex + 1u];
    // One interpreter site: each incident triangle's term program, then
    // (incident == end) the normalisation of the sum.
    var normal = vec3<u32>(0u);
    var vm: VmRegisters;
    for (var incident = begin; incident <= end; incident += 1u) {
        var start = VM_NORMALIZE;
        var count = VM_NORMALIZE_LENGTH;
        if incident < end {
            let triangle = exact_triangles[exact_vertex_triangles[incident]].xyz;
            if triangle.x == triangle.y || triangle.y == triangle.z || triangle.z == triangle.x {
                continue;
            }
            vm_load_triangle(
                &vm,
                exact_positions[triangle.x].xyz,
                exact_positions[triangle.y].xyz,
                exact_positions[triangle.z].xyz,
            );
            start = VM_CROSS;
            count = select(VM_CROSS_LENGTH, VM_CROSS_LENGTH + VM_UNIT_LENGTH, unit_terms);
        } else {
            vm[R_N] = sum.x;
            vm[R_N + 1u] = sum.y;
            vm[R_N + 2u] = sum.z;
            vm[R_ZERO] = zero;
        }
        let completed = vm_run(&vm, start, count);
        if incident == end {
            if completed {
                normal = vm_narrow_q(&vm);
            }
        } else if completed {
            // A skipped triangle's term is +0, which leaves the sum unchanged.
            sum = v64_add(sum, vm_v64(&vm, select(R_N, R_Q, unit_terms)));
        }
    }
    return normal;
}

fn v64_add(a_in: V64, b_in: V64) -> V64 {
    var a = a_in;
    var b = b_in;
    for (var k = 0u; k < 3u + exact_zero; k += 1u) {
        a = v64_push(a, f64_add(a.x, b.x));
        b = v64_rotate(b);
    }
    return a;
}

// The same sums in two passes: each triangle's f64 term once (+0 for a
// skipped triangle: the sums start at +0 and never become -0, so adding +0
// leaves them unchanged), then each vertex sums its terms in row order.
// Three binary64 values per triangle, x y z.
@group(0) @binding(5)
var<storage, read_write> exact_face_terms: array<vec2<u32>>;

fn face_term(face: u32, unit_terms: bool) {
    let packed = exact_triangles[face];
    let triangle = packed.xyz;
    // The packed triangle's padding word is always 0.
    exact_zero = packed.w;
    let zero = vec2<u32>(0u);
    var term = V64(zero, zero, zero);
    if triangle.x != triangle.y && triangle.y != triangle.z && triangle.z != triangle.x {
        term = f64_face_term(
            exact_positions[triangle.x].xyz,
            exact_positions[triangle.y].xyz,
            exact_positions[triangle.z].xyz,
            unit_terms,
        );
    }
    exact_face_terms[3u * face] = term.x;
    exact_face_terms[3u * face + 1u] = term.y;
    exact_face_terms[3u * face + 2u] = term.z;
}

// The software term and sum passes run after the guarded hardware pass
// (`vertex_normals_*_guarded`) and only for what it left undecided: a
// triangle's terms when one of its corners is flagged (.w = 1), a vertex's
// sum when it is flagged. A flagged vertex's incident triangles all have it
// as a corner, so its terms are all computed.
fn face_needed(face: u32) -> bool {
    let triangle = exact_triangles[face].xyz;
    return exact_normals[triangle.x].w != 0u || exact_normals[triangle.y].w != 0u
        || exact_normals[triangle.z].w != 0u;
}

@compute @workgroup_size(128)
fn face_terms_area_exact(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) workgroup_count: vec3<u32>,
) {
    let face = global_id.x + global_id.y * workgroup_count.x * EXACT_WORKGROUP_SIZE;
    if face >= arrayLength(&exact_triangles) || !face_needed(face) {
        return;
    }
    face_term(face, false);
}

@compute @workgroup_size(128)
fn face_terms_unit_exact(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) workgroup_count: vec3<u32>,
) {
    let face = global_id.x + global_id.y * workgroup_count.x * EXACT_WORKGROUP_SIZE;
    if face >= arrayLength(&exact_triangles) || !face_needed(face) {
        return;
    }
    face_term(face, true);
}

// The sum pass runs three threads per vertex, one per component, in
// workgroups of SUM_VERTICES_PER_GROUP vertices (126 of the 128 threads):
// each sums its component of a flagged vertex's terms in row order (a pole's
// row of hundreds of triangles would otherwise be one thread's chain of
// three additions per triangle), then the vertex's first thread normalizes.
const SUM_VERTICES_PER_GROUP: u32 = 42u;

var<workgroup> exact_component_sums: array<vec2<u32>, 128>;

@compute @workgroup_size(128)
fn vertex_normals_from_terms_exact(
    @builtin(local_invocation_index) local: u32,
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) workgroup_count: vec3<u32>,
) {
    let slot = local / 3u;
    let component = local - 3u * slot;
    let vertex = (group.x + group.y * workgroup_count.x) * SUM_VERTICES_PER_GROUP + slot;
    exact_zero = exact_vertex_offsets[0];
    var flagged = false;
    if slot < SUM_VERTICES_PER_GROUP && vertex < arrayLength(&exact_positions) {
        flagged = exact_normals[vertex].w != 0u;
    }
    var sum = vec2<u32>(0u);
    if flagged {
        let begin = exact_vertex_offsets[vertex];
        let end = exact_vertex_offsets[vertex + 1u];
        // Eight terms are loaded before they are added (the loads of a row
        // then overlap); indices past the row's end repeat its last one and
        // are never added.
        var incident = begin;
        while incident < end {
            let last = vec4<u32>(end - 1u);
            let i0 = min(vec4<u32>(incident) + vec4<u32>(0u, 1u, 2u, 3u), last);
            let i1 = min(vec4<u32>(incident) + vec4<u32>(4u, 5u, 6u, 7u), last);
            let t0 = 3u * vec4<u32>(
                exact_vertex_triangles[i0.x],
                exact_vertex_triangles[i0.y],
                exact_vertex_triangles[i0.z],
                exact_vertex_triangles[i0.w],
            ) + vec4<u32>(component);
            let t1 = 3u * vec4<u32>(
                exact_vertex_triangles[i1.x],
                exact_vertex_triangles[i1.y],
                exact_vertex_triangles[i1.z],
                exact_vertex_triangles[i1.w],
            ) + vec4<u32>(component);
            var b0 = vec4<u32>(exact_face_terms[t0.x], exact_face_terms[t0.y]);
            var b1 = vec4<u32>(exact_face_terms[t0.z], exact_face_terms[t0.w]);
            var b2 = vec4<u32>(exact_face_terms[t1.x], exact_face_terms[t1.y]);
            var b3 = vec4<u32>(exact_face_terms[t1.z], exact_face_terms[t1.w]);
            let count = min(8u, end - incident);
            for (var k = 0u; k < count; k += 1u) {
                let term = b0.xy;
                b0 = vec4<u32>(b0.zw, b1.xy);
                b1 = vec4<u32>(b1.zw, b2.xy);
                b2 = vec4<u32>(b2.zw, b3.xy);
                b3 = vec4<u32>(b3.zw, term);
                let fast = f64_add_normal(sum, term);
                if fast.ok {
                    sum = fast.value;
                } else {
                    sum = f64_add(sum, term);
                }
            }
            incident += 8u;
        }
    }
    exact_component_sums[local] = sum;
    workgroupBarrier();
    if flagged && component == 0u {
        let total = V64(sum, exact_component_sums[local + 1u], exact_component_sums[local + 2u]);
        let decided = df_normalized_f32(total);
        if decided.w == 0u {
            exact_normals[vertex] = decided;
            return;
        }
        exact_normals[vertex] = vec4<u32>(v64_normalized_f32(total), 0u);
    }
}

@compute @workgroup_size(128)
fn vertex_normals_area_exact(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) workgroup_count: vec3<u32>,
) {
    let vertex = global_id.x + global_id.y * workgroup_count.x * EXACT_WORKGROUP_SIZE;
    if vertex >= arrayLength(&exact_positions) {
        return;
    }
    exact_zero = exact_vertex_offsets[0];
    exact_normals[vertex] = vec4<u32>(vertex_normal_exact(vertex, false), 0u);
}

@compute @workgroup_size(128)
fn vertex_normals_uniform_exact(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) workgroup_count: vec3<u32>,
) {
    let vertex = global_id.x + global_id.y * workgroup_count.x * EXACT_WORKGROUP_SIZE;
    if vertex >= arrayLength(&exact_positions) {
        return;
    }
    exact_zero = exact_vertex_offsets[0];
    exact_normals[vertex] = vec4<u32>(vertex_normal_exact(vertex, true), 0u);
}

// Guarded hardware vertex normals (area and uniform). Per vertex, the CPU's
// result is approximated in double-f32 arithmetic (unevaluated sums hi + lo
// of f32 values, about 44 bits) together with a rigorous bound on how far the
// approximation and the CPU's binary64 value can be apart; the f32 result is
// written only when the approximation is farther than that bound from every
// f32 rounding boundary, so the CPU's correctly rounded binary64 quotient
// narrows to the same f32. Everything else is flagged (.w = 1) for the
// software passes.
//
// Hardware f32 addition, subtraction and multiplication are correctly
// rounded; `hw` keeps every intermediate opaque, so nothing is contracted into
// a fused multiply-add or reassociated, and the error-free transformations
// (TwoSum, Dekker's TwoProduct) hold. Subnormal results may be flushed: every
// coordinate is +-0 or in [2^-30, 2^29), so differences are +-0 or at least
// 2^-53 (exact as hi + lo) and products of them at least 2^-106; the only
// flushable values are low-order parts, which the bounds cover as absolute
// errors of at most 2^-126 per operation.
//
// Bounds (u = 2^-53, T_k = |ab_y ac_z| + |ac_y ab_z| and cyclically, the
// magnitude of the two products of cross component k, j terms per vertex):
// - cross product: the CPU's within 6 u T_k of the exact one; ours (exact
//   hi products, f32 cross and low terms) within 2^-43.5 T_k. Allowance:
//   2^-40 T_k.
// - collinearity (|n|^2 <= |ab|^2 |ac|^2 1e-12 skips the triangle): decided
//   only when max |n_k| > 4e-6 max|ab_k| max|ac_k| (certainly kept) or
//   < 0.25e-6 max|ab_k| max|ac_k| (certainly skipped); otherwise flagged.
// - unit terms n / |n|: the CPU's within 6 u + 12 u sum(T)/|n| of the exact
//   unit normal, ours within 2^-41 (1 + sum(T)/|n|). Allowance:
//   2^-39 (1 + sum(T) / max|n_k|), plus 2^-115 / max|n_k| for flushes.
// - sums: per addition the CPU rounds by at most u (|S| + |t|), ours by at
//   most 2^-44.4 (|S| + |t|). Allowance: 2^-42 (|S| + |t|) per addition, plus
//   2^-118 per term and 2^-110 per vertex for flushed low parts.
// - normalisation: the CPU's q = RN(S_k / RN(sqrt(RN(|S|^2)))) is within
//   6 u |q_k| of S_k / |S| (for its own S), ours within 2^-42 |q_k| of
//   S_k / |S| (for our S; about 2^-41 with WGSL's worst-case sqrt, see
//   df_unit3); between the two sums, |S_cpu,k / |S_cpu| -
//   S_k / |S|| <= (D_k + |q_k| sum(D)) / (|S| - sum(D)), where D_k bounds
//   |S_cpu,k - S_ours,k| (the allowances above). Allowance: that, plus
//   2^-39 |q_k| and 2^-120 for flushed low parts.
// A component whose every term is an exact zero (a zero factor in both
// products) is +0 for the CPU and here. A vertex without any kept term is
// [0, 0, 0] for both.

// 2^-30 and 2^29.
const GUARD_COORDINATE_MIN: u32 = 0x30800000u;
const GUARD_COORDINATE_LIMIT: u32 = 0x4E000000u;
const GUARD_MAX_ROW: u32 = 2048u;
// 2^-40, 2^-39, 2^-42, 2^-115, 2^-118, 2^-110, 2^-20, 2^-100.
const GUARD_CROSS: f32 = 9.094947e-13;
const GUARD_UNIT: f32 = 1.8189894e-12;
const GUARD_SUM: f32 = 2.2737368e-13;
const GUARD_UNIT_FLUSH: f32 = 2.4074124e-35;
const GUARD_TERM_FLUSH: f32 = 3.0092655e-36;
const GUARD_VERTEX_FLUSH: f32 = 7.70372e-34;
const GUARD_ROUND_UP: f32 = 1.0000010;
const GUARD_ROUND_DOWN: f32 = 0.99999905;
const GUARD_RESULT_MIN: u32 = 0x0D800000u;
// 2^-39 relative (the normalisations), 2^-120 absolute (flushed low parts).
const GUARD_RELATIVE: f32 = 1.8189894e-12;
const GUARD_ABSOLUTE: f32 = 7.5231638e-37;

// hi + lo, |lo| <= ulp(hi) / 2.
struct DF3 {
    hi: vec3<f32>,
    lo: vec3<f32>,
}

fn df_two_sum3(a: vec3<f32>, b: vec3<f32>) -> DF3 {
    let s = hw3(a + b);
    let bb = hw3(s - a);
    return DF3(s, hw3(hw3(a - hw3(s - bb)) + hw3(b - bb)));
}

fn df_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = hw(a + b);
    let bb = hw(s - a);
    return vec2<f32>(s, hw(hw(a - hw(s - bb)) + hw(b - bb)));
}

// Dekker's split (|a| < 2^114): a = hi + lo, each with at most 12 bits.
fn df_split3(a: vec3<f32>) -> DF3 {
    let c = hw3(a * 4097.0);
    let high = hw3(c - hw3(c - a));
    return DF3(high, hw3(a - high));
}

fn df_two_prod3(a: vec3<f32>, b: vec3<f32>) -> DF3 {
    let p = hw3(a * b);
    let x = df_split3(a);
    let y = df_split3(b);
    let e = hw3(
        hw3(hw3(hw3(hw3(x.hi * y.hi) - p) + hw3(x.hi * y.lo)) + hw3(x.lo * y.hi))
            + hw3(x.lo * y.lo),
    );
    return DF3(p, e);
}

fn df_two_prod(a: f32, b: f32) -> vec2<f32> {
    let r = df_two_prod3(vec3<f32>(a), vec3<f32>(b));
    return vec2<f32>(r.hi.x, r.lo.x);
}

fn df_add3(a: DF3, b: DF3) -> DF3 {
    let s = df_two_sum3(a.hi, b.hi);
    return df_two_sum3(s.hi, hw3(hw3(a.lo + b.lo) + s.lo));
}

fn max3(v: vec3<f32>) -> f32 {
    return max(max(v.x, v.y), v.z);
}

// 2^-e for a positive normal m in [2^e, 2^(e+1)), e in [-126, 126].
fn power_two_scale(m: f32) -> f32 {
    return bitcast<f32>((254u - (bitcast<u32>(m) >> 23u)) << 23u);
}

// v / |v| for a vector whose largest |hi| component is in [1, 2): the length
// by one Newton step from the f32 square root, each quotient by one Newton
// step from the f32 quotient. The bound relies on WGSL's accuracy for the
// two hardware operations used here, nothing better: x / y within 2.5 ULP
// (|y| in [2^-126, 2^126]) and sqrt within 4.5 ULP (inherited from
// 1 / inverseSqrt: 2 + 2.5 ULP), relative errors of at most 2^-21.7 and
// 2^-20.8. The length's Newton step leaves e^2 / 2 (2^-42.7) plus the error
// of its own correction (about 2^-20.8 * 2^-21.4 = 2^-42.2); the quotient's
// step is exact to first order (q = q0 + (v - q0 r) / r) and adds about
// 2^-43. In all about 2^-41 relative per component in that worst case
// (below 2^-42 with a correctly rounded sqrt), inside GUARD_RELATIVE
// (2^-39) by a factor of about 4. Checked on Vulkan and D3D12 (FXC)
// hardware; Metal is untested.
struct DFUnit {
    q: DF3,
    norm: f32,
}

fn df_unit3(v: DF3) -> DFUnit {
    let squares = df_two_prod3(v.hi, v.hi);
    let mixed = hw3(2.0 * hw3(v.hi * v.lo));
    let s1 = df_two_sum(squares.hi.x, squares.hi.y);
    let s2 = df_two_sum(s1.x, squares.hi.z);
    let low = hw(
        hw(hw(hw(squares.lo.x + squares.lo.y) + squares.lo.z)
            + hw(hw(mixed.x + mixed.y) + mixed.z)) + hw(s1.y + s2.y),
    );
    let l = df_two_sum(s2.x, low);
    let r0 = sqrt(l.x);
    let r0_squared = df_two_prod(r0, r0);
    let residual = hw(hw(hw(l.x - r0_squared.x) - r0_squared.y) + l.y);
    let r = df_two_sum(r0, hw(residual / hw(2.0 * r0)));
    let q0 = hw3(v.hi / vec3<f32>(r.x));
    let p = df_two_prod3(q0, vec3<f32>(r.x));
    let residuals = hw3(hw3(hw3(v.hi - p.hi) - p.lo) + hw3(v.lo - hw3(q0 * r.y)));
    return DFUnit(df_two_sum3(q0, hw3(residuals / vec3<f32>(r.x))), r.x);
}

fn guard_coordinates(x: vec3<f32>) -> bool {
    let m = magnitude3(x);
    return all((m == vec3<u32>(0u))
        | ((m >= vec3<u32>(GUARD_COORDINATE_MIN)) & (m < vec3<u32>(GUARD_COORDINATE_LIMIT))));
}

fn guarded_vertex_normal(vertex: u32, unit_terms: bool) -> vec4<u32> {
    let flagged = vec4<u32>(0u, 0u, 0u, 1u);
    let begin = exact_vertex_offsets[vertex];
    let end = exact_vertex_offsets[vertex + 1u];
    if end - begin > GUARD_MAX_ROW {
        return flagged;
    }
    var sum = DF3(vec3<f32>(0.0), vec3<f32>(0.0));
    // D_k before the per-vertex flush allowance.
    var bound = vec3<f32>(0.0);
    var zero_component = vec3<bool>(true);
    for (var incident = begin; incident < end; incident += 1u) {
        let triangle = exact_triangles[exact_vertex_triangles[incident]].xyz;
        if triangle.x == triangle.y || triangle.y == triangle.z || triangle.z == triangle.x {
            continue;
        }
        let a = bitcast<vec3<f32>>(exact_positions[triangle.x].xyz);
        let b = bitcast<vec3<f32>>(exact_positions[triangle.y].xyz);
        let c = bitcast<vec3<f32>>(exact_positions[triangle.z].xyz);
        if !guard_coordinates(a) || !guard_coordinates(b) || !guard_coordinates(c) {
            return flagged;
        }
        // Exact differences.
        let ab = df_two_sum3(b, -a);
        let ac = df_two_sum3(c, -a);
        // n.x = ab.y ac.z - ac.y ab.z, and cyclically.
        let u = DF3(ab.hi.yzx, ab.lo.yzx);
        let w = DF3(ac.hi.zxy, ac.lo.zxy);
        let u2 = DF3(ac.hi.yzx, ac.lo.yzx);
        let w2 = DF3(ab.hi.zxy, ab.lo.zxy);
        let p1 = df_two_prod3(u.hi, w.hi);
        let p2 = df_two_prod3(u2.hi, w2.hi);
        let c1 = hw3(hw3(u.hi * w.lo) + hw3(u.lo * w.hi));
        let c2 = hw3(hw3(u2.hi * w2.lo) + hw3(u2.lo * w2.hi));
        let s = df_two_sum3(p1.hi, -p2.hi);
        let n = df_two_sum3(s.hi, hw3(hw3(hw3(p1.lo - p2.lo) + hw3(c1 - c2)) + s.lo));
        let products = hw3(hw3(abs(p1.hi)) + hw3(abs(p2.hi)));
        let zero = ((u.hi == vec3<f32>(0.0)) | (w.hi == vec3<f32>(0.0)))
            & ((u2.hi == vec3<f32>(0.0)) | (w2.hi == vec3<f32>(0.0)));
        // The CPU's collinearity test.
        let ab_max = max3(abs(ab.hi));
        let ac_max = max3(abs(ac.hi));
        if ab_max == 0.0 || ac_max == 0.0 {
            continue;
        }
        let edges = hw(ab_max * ac_max);
        let n_max = max3(abs(n.hi));
        if n_max < hw(edges * 0.25e-6) {
            continue;
        }
        if !(n_max > hw(edges * 4.0e-6)) {
            return flagged;
        }
        var term = n;
        var term_bound: vec3<f32>;
        if unit_terms {
            let scale = power_two_scale(n_max);
            let unit = df_unit3(DF3(hw3(n.hi * scale), hw3(n.lo * scale)));
            term = unit.q;
            let spread = hw(hw(hw(products.x + products.y) + products.z) / n_max);
            let unit_error = hw(hw(GUARD_UNIT * hw(1.0 + spread)) + hw(GUARD_UNIT_FLUSH / n_max));
            term_bound = select(vec3<f32>(unit_error), vec3<f32>(0.0), zero);
        } else {
            term_bound = hw3(hw3(GUARD_CROSS * products) + GUARD_TERM_FLUSH);
        }
        let addition = hw3(GUARD_SUM * hw3(abs(sum.hi) + abs(term.hi)));
        sum = df_add3(sum, term);
        bound = hw3(hw3(bound + term_bound) + addition);
        zero_component = zero_component & zero;
    }
    if all(zero_component) {
        // No kept term, or only exact zeros: the CPU's |S|^2 is 0.
        return vec4<u32>(0u);
    }
    let s_max = max3(abs(sum.hi));
    if bitcast<u32>(s_max) < GUARD_RESULT_MIN || any(zero_component & (sum.hi != vec3<f32>(0.0))) {
        return flagged;
    }
    let scale = power_two_scale(s_max);
    let normal = df_unit3(DF3(hw3(sum.hi * scale), hw3(sum.lo * scale)));
    let deviation = hw(
        hw(hw(hw(bound.x + bound.y) + bound.z) + 3.0 * GUARD_VERTEX_FLUSH) * hw(scale * GUARD_ROUND_UP),
    );
    let norm_lower = hw(normal.norm * GUARD_ROUND_DOWN);
    if !(norm_lower > 4.0 * deviation) {
        return flagged;
    }
    // |S_cpu,k / |S_cpu| - S_k / |S|| <= (D_k + |q_k| sum(D)) / (|S| - sum(D)).
    let q_abs = abs(normal.q.hi);
    let spread = hw3(
        hw3(hw3(hw3(bound * scale) + hw3(q_abs * deviation)) / hw(norm_lower - deviation))
            * GUARD_ROUND_UP,
    );
    return df_round_f32(normal.q, spread, zero_component);
}

// RN32 of the CPU's binary64 quotient, given q = q.hi + q.lo within
// `deviation` (absolute) plus GUARD_RELATIVE |q| (the normalisations' own
// relative errors) of it: q.hi when that interval stays inside q.hi's
// rounding interval, .w = 1 otherwise. Components in `zero` are +0.
fn df_round_f32(q: DF3, deviation: vec3<f32>, zero: vec3<bool>) -> vec4<u32> {
    let q_bits = bitcast<vec3<u32>>(q.hi);
    let magnitude = q_bits & vec3<u32>(0x7FFFFFFFu);
    let allowance = hw3(hw3(deviation + hw3(abs(q.hi) * GUARD_RELATIVE)) + GUARD_ABSOLUTE);
    // ulp(q.hi), halved when q.hi is a power of two: its rounding interval
    // reaches only ulp/4 toward zero. The halved side is used whichever way
    // q.lo points, so that the margin, side/2 - |q.lo|, never exceeds the
    // distance from q.hi + q.lo to either boundary (with q.lo pointing away
    // from zero and |q.lo| < ulp/8 the lower boundary, ulp/4 + |q.lo| away,
    // is the nearer one).
    let exponent = magnitude >> vec3<u32>(23u);
    let ulp = bitcast<vec3<f32>>((exponent - vec3<u32>(23u)) << vec3<u32>(23u));
    let power_of_two = (magnitude & vec3<u32>(0x7FFFFFu)) == vec3<u32>(0u);
    let side = select(ulp, hw3(ulp * 0.5), power_of_two);
    let margin = hw3(hw3(side * 0.5) - abs(q.lo));
    let decided = zero
        | ((magnitude >= vec3<u32>(GUARD_RESULT_MIN)) & (margin > allowance));
    if !all(decided) {
        return vec4<u32>(0u, 0u, 0u, 1u);
    }
    return vec4<u32>(select(q_bits, vec3<u32>(0u), zero), 0u);
}

// `normalized_f32` of exact binary64 sums (the software sum pass), decided
// in double-f32 when every component's quotient is clear of an f32 rounding
// boundary by the normalisation errors alone (the CPU's at most 6 u
// relative, ours at most 2^-42 relative): .w = 0 with the result, else .w = 1
// (the software normalisation decides). Each component is split exactly
// into three f32 parts after scaling the largest into [1, 2).
fn df_normalized_f32(v: V64) -> vec4<u32> {
    let undecided = vec4<u32>(0u, 0u, 0u, 1u);
    let words_high = vec3<u32>(v.x.x, v.y.x, v.z.x);
    let words_low = vec3<u32>(v.x.y, v.y.y, v.z.y);
    let biased = (words_high >> vec3<u32>(20u)) & vec3<u32>(0x7FFu);
    let zero = (biased == vec3<u32>(0u)) & ((words_high & vec3<u32>(0xFFFFFu)) == vec3<u32>(0u))
        & (words_low == vec3<u32>(0u));
    if all(zero) {
        // |S|^2 = 0: the CPU's [0, 0, 0].
        return vec4<u32>(0u);
    }
    let top = max(max(biased.x, biased.y), biased.z);
    // Subnormal or non-finite components, an |S|^2 that could leave the
    // binary64 range, or a component too small to split: the software path.
    if any(!zero & (biased == vec3<u32>(0u))) || top > 1023u + 400u || top < 1023u - 400u
        || any(!zero & (biased + vec3<u32>(70u) < vec3<u32>(top))) {
        return undecided;
    }
    // Value = M 2^(e - 1075), M = H 2^29 + Mid 2^5 + Lo; scaled by 2^-(top - 1023).
    let mantissa_high = (words_high & vec3<u32>(0xFFFFFu)) | vec3<u32>(0x100000u);
    let h = vec3<f32>((mantissa_high << vec3<u32>(3u)) | (words_low >> vec3<u32>(29u)));
    let mid = vec3<f32>((words_low >> vec3<u32>(5u)) & vec3<u32>(0xFFFFFFu));
    let lo = vec3<f32>(words_low & vec3<u32>(31u));
    // 2^(e - top - 23), 2^(e - top - 47), 2^(e - top - 52) (biased >= top - 70).
    let base = biased + vec3<u32>(127u) - vec3<u32>(top);
    let p23 = bitcast<vec3<f32>>((base - vec3<u32>(23u)) << vec3<u32>(23u));
    let p47 = bitcast<vec3<f32>>((base - vec3<u32>(47u)) << vec3<u32>(23u));
    let p52 = bitcast<vec3<f32>>((base - vec3<u32>(52u)) << vec3<u32>(23u));
    let negative = (words_high >> vec3<u32>(31u)) == vec3<u32>(1u);
    let sign = select(vec3<f32>(1.0), vec3<f32>(-1.0), negative);
    let hi = select(hw3(hw3(h * p23) * sign), vec3<f32>(0.0), zero);
    let low = select(hw3(hw3(hw3(mid * p47) + hw3(lo * p52)) * sign), vec3<f32>(0.0), zero);
    let normal = df_unit3(DF3(hi, low));
    return df_round_f32(normal.q, vec3<f32>(0.0), zero);
}

@compute @workgroup_size(128)
fn vertex_normals_area_guarded(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) workgroup_count: vec3<u32>,
) {
    let vertex = global_id.x + global_id.y * workgroup_count.x * EXACT_WORKGROUP_SIZE;
    if vertex >= arrayLength(&exact_positions) {
        return;
    }
    exact_zero = exact_vertex_offsets[0];
    exact_normals[vertex] = guarded_vertex_normal(vertex, false);
}

@compute @workgroup_size(128)
fn vertex_normals_uniform_guarded(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) workgroup_count: vec3<u32>,
) {
    let vertex = global_id.x + global_id.y * workgroup_count.x * EXACT_WORKGROUP_SIZE;
    if vertex >= arrayLength(&exact_positions) {
        return;
    }
    exact_zero = exact_vertex_offsets[0];
    exact_normals[vertex] = guarded_vertex_normal(vertex, true);
}

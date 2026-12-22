// Shared by the Loop subdivision kernels. Each kernel binds `params`, the
// `plan` array and the source `edges`. The plan holds, for source vertex v
// of n:
// - plan[v], plan[v + 1]: its sorted stencil sources (v itself included);
// - plan[n + 1 + 2v], plan[n + 2 + 2v]: the weight bits of v and of every
//   other source;
// and, from params.flags.z, per edge the two opposite vertices of an
// interior edge (3/8, 3/8, 1/8, 1/8) or 0xffffffff (endpoint midpoint).
// Edge stencils are sorted by source with equal sources merged, as on the
// CPU.
//
// Every output equals the CPU's bit for bit (appended after
// gpu_softf64.wgsl). The CPU sums the exact f64 products of f32 values and
// weights in f64, from -0.0 in stencil order, and rounds to f32. Here
// products are exact in double-f32 (Dekker) and sums keep their TwoSum
// error; where that sum's error bound cannot cross an f32 rounding
// boundary its leading part is the CPU's f32, and otherwise the lane is
// recomputed with the CPU's own operations in software binary64 (see
// `certified`). Normals and tangents then take glam's `normalize_or_zero`
// with a correctly rounded square root and reciprocal. opaque() blocks the
// driver from reassociating the error terms to zero; params.flags.y is
// always zero.
//
// Values travel as bit patterns (u32 storage, `lane_of`/`with_lane`) and are
// reinterpreted as f32 only for arithmetic: FXC float moves flush
// subnormals (a subnormal input or result was read or written as 0), Vulkan
// does not promise signed zeros through float code, and FXC code with
// dynamically indexed vector components corrupted the whole kernel on WARP.
struct SubdivisionParams {
    counts: vec4<u32>,
    dispatch_spans: vec4<u32>,
    flags: vec4<u32>,
};

struct Df4 {
    hi: vec4<f32>,
    lo: vec4<f32>,
};

fn opaque(x: vec4<f32>) -> vec4<f32> {
    return bitcast<vec4<f32>>(bitcast<vec4<u32>>(x) ^ vec4<u32>(params.flags.y));
}

fn opaque1(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ params.flags.y);
}

// Veltkamp split into 12-bit halves, hi + lo == x exactly (|x| < 8e34).
fn split4(x: vec4<f32>) -> Df4 {
    let t = opaque(x * 4097.0);
    let hi = opaque(t - opaque(t - x));
    return Df4(hi, opaque(x - hi));
}

// Exact x * w - p for p = fl(x * w), weights in [0, 1] (Dekker): D3D
// lowers fma to mad, which is not fused on every device (WARP), so no fma
// here. Values above 1e34 are scaled by 2^-28 (exact) so 4097 x cannot
// overflow.
fn product_error(x: vec4<f32>, w: f32, p: vec4<f32>) -> vec4<f32> {
    let big = abs(x) > vec4<f32>(1.0e34);
    let a = split4(select(x, x * 3.7252903e-9, big));
    let b = split4(vec4<f32>(w));
    let ps = select(p, p * 3.7252903e-9, big);
    let e = opaque(opaque(opaque(a.hi * b.hi) - ps) + opaque(a.hi * b.lo));
    let error = opaque(opaque(e + opaque(a.lo * b.hi)) + opaque(a.lo * b.lo));
    return select(error, error * 268435456.0, big);
}

fn df_product(x: vec4<f32>, w: f32) -> Df4 {
    let p = opaque(x * w);
    return Df4(p, product_error(x, w, p));
}

fn df_add_product(a: Df4, x: vec4<f32>, w: f32) -> Df4 {
    let p = opaque(x * w);
    let pe = product_error(x, w, p);
    let s = opaque(a.hi + p);
    let v = opaque(s - a.hi);
    let e = opaque(opaque(a.hi - opaque(s - v)) + opaque(p - v));
    let lo = opaque(e + opaque(a.lo + pe));
    let hi = opaque(s + lo);
    return Df4(hi, opaque(lo - opaque(hi - s)));
}

fn finite_bits3(bits: vec3<u32>) -> bool {
    return all((bits & vec3<u32>(0x7fffffffu)) < vec3<u32>(0x7f800000u));
}

const LANE_INDEX: vec4<u32> = vec4<u32>(0u, 1u, 2u, 3u);

// Lane `lane` of `v` without a dynamically indexed component.
fn lane_of(v: vec4<u32>, lane: u32) -> u32 {
    let m = v & select(vec4<u32>(0u), vec4<u32>(0xffffffffu), LANE_INDEX == vec4<u32>(lane));
    return (m.x | m.y) | (m.z | m.w);
}

// `v` with lane `lane` replaced by `bits`.
fn with_lane(v: vec4<u32>, lane: u32, bits: u32) -> vec4<u32> {
    return select(v, vec4<u32>(bits), LANE_INDEX == vec4<u32>(lane));
}

// ---------------------------------------------------------------- exact
// Bitwise CPU parity. The CPU rounds the f64 sum (from -0.0, in stencil
// order) of the exact f64 products of f32 values and weights to f32. The
// double-f32 sum above is within count * 2^-45 * Σ|products| of the exact
// sum and the CPU's f64 sum within count * 2^-53 * Σ|products|; flushed
// subnormal products (D3D) add at most 2^-124 each. Where that whole
// interval lies strictly between two f32 rounding midpoints, `hi` is the
// CPU's f32 for certain (`certified`); elsewhere the lane is recomputed
// with the CPU's own operations in software binary64 (`soft_step`).

struct Exact4 {
    // Σ |fl(x w)| per lane (f32; the bound's slack covers its rounding).
    magnitude: vec4<f32>,
    // Some input of the lane is nonzero (bit test: subnormals count).
    nonzero: vec4<bool>,
    // Every product of the lane is -0.0 (all inputs zero).
    negative_zero: vec4<bool>,
    // Some input of the lane is not finite.
    nonfinite: vec4<bool>,
    // The plain f32 sum of fl(x w), for non-finite lanes.
    plain: vec4<f32>,
};

fn exact_start() -> Exact4 {
    return Exact4(vec4<f32>(0.0), vec4<bool>(false), vec4<bool>(true), vec4<bool>(false),
                  vec4<f32>(0.0));
}

fn exact_step(t: Exact4, bits: vec4<u32>, w: f32) -> Exact4 {
    let x = bitcast<vec4<f32>>(bits);
    let magnitude_bits = bits & vec4<u32>(0x7fffffffu);
    let w_negative = (bitcast<u32>(w) >> 31u) != 0u;
    let product_negative = (bits >> vec4<u32>(31u)) != vec4<u32>(select(0u, 1u, w_negative));
    return Exact4(
        t.magnitude + abs(x * w),
        t.nonzero | (magnitude_bits != vec4<u32>(0u)),
        t.negative_zero & product_negative,
        t.nonfinite | (magnitude_bits >= vec4<u32>(0x7f800000u)),
        t.plain + opaque(x * w),
    );
}

// Lanes whose double-f32 `hi` is certainly the CPU's f32 (zero sums and
// non-finite inputs are settled by `exact_finish`).
fn certified(sum: Df4, t: Exact4, count: u32) -> vec4<bool> {
    let bits = bitcast<vec4<u32>>(sum.hi) & vec4<u32>(0x7fffffffu);
    let exponent = bits >> vec4<u32>(23u);
    // |hi| >= 2^-80 keeps every error term far above the flush threshold.
    // Comparisons are parenthesized: WGSL does not let them mix with `&`.
    let normal = (exponent >= vec4<u32>(47u)) & (exponent < vec4<u32>(255u));
    let safe_exponent = select(vec4<u32>(47u), exponent, normal);
    let ulp = bitcast<vec4<f32>>((safe_exponent - vec4<u32>(23u)) << vec4<u32>(23u));
    // Below a power of two the lower neighbour is half an ulp away.
    let toward_zero = ((bitcast<vec4<u32>>(sum.lo) >> vec4<u32>(31u))
        != (bitcast<vec4<u32>>(sum.hi) >> vec4<u32>(31u))) & (sum.lo != vec4<f32>(0.0));
    let power = (bits & vec4<u32>(0x7fffffu)) == vec4<u32>(0u);
    let half = select(ulp * 0.5, ulp * 0.25, power & toward_zero);
    let n = f32(count);
    // 2^-44 per term (twice the analysed 2^-45) and 2^-118 for flushes.
    let bound = n * (t.magnitude * 5.684342e-14 + vec4<f32>(3.009266e-36));
    return normal & ((half - abs(sum.lo)) > bound);
}

// The CPU's f64 accumulation step `acc + f64(x) * f64(w)` (x as bits).
fn soft_step(acc: vec2<u32>, x: u32, w: f32) -> vec2<u32> {
    return f64_add(acc, f64_mul(f64_from_f32_bits(x), f64_from_f32_bits(bitcast<u32>(w))));
}

const F64_NEGATIVE_ZERO: vec2<u32> = vec2<u32>(0x80000000u, 0u);

// --------------------------------------------- correctly rounded f32 ops

// Dekker's product: x·y as (product, exact error) on opaque intermediates.
fn split1(a: f32) -> vec2<f32> {
    let c = opaque1(4097.0 * a);
    let high = opaque1(c - opaque1(c - a));
    return vec2<f32>(high, opaque1(a - high));
}

fn two_product1(x: f32, y: f32) -> vec2<f32> {
    let p = opaque1(x * y);
    let a = split1(x);
    let b = split1(y);
    let error = opaque1(opaque1(opaque1(opaque1(a.x * b.x) - p) + opaque1(a.x * b.y))
        + opaque1(a.y * b.x)) + opaque1(a.y * b.y);
    return vec2<f32>(p, opaque1(error));
}

// Sign of an exact sum of integer-valued f32 terms: r dominates when it is
// far larger than the other terms' bound (2^28).
fn exact_sign(r: f32, rest: i32) -> i32 {
    if abs(r) >= 1073741824.0 {
        return select(-1, 1, r > 0.0);
    }
    return sign(i32(r) + rest);
}

// Sign of x - (c + d)², times 2^48, for x in [1, 4), c in [1, 2] (a
// multiple of 2^-23) and d = ±2^-24: x - c² = r - p.y with r exact.
fn sqrt_excess(x: f32, c: f32, up: bool) -> i32 {
    let p = two_product1(c, c);
    let r = opaque1(x - p.x) * 281474976710656.0;
    let cross = i32(c * 33554432.0); // 2 c 2^-24 · 2^48
    let rest = -i32(p.y * 281474976710656.0) - select(-cross, cross, up) - 1;
    return exact_sign(r, rest);
}

// Correctly rounded √x of x in [1, 4) (no ties exist for square roots).
fn sqrt_core(x: f32) -> f32 {
    var c = clamp(sqrt(x), 1.0, 2.0);
    for (var i = 0u; i < 8u; i += 1u) {
        if c < 2.0 && sqrt_excess(x, c, true) > 0 {
            c = bitcast<f32>(bitcast<u32>(c) + 1u);
        } else if c > 1.0 && sqrt_excess(x, c, false) < 0 {
            c = bitcast<f32>(bitcast<u32>(c) - 1u);
        } else {
            break;
        }
    }
    return c;
}

// Correctly rounded √ of the positive finite f32 with bit pattern `bits`
// (subnormals included), as Rust's `f32::sqrt`: the radicand is scaled by
// an even power of two into [1, 4) with integer operations.
fn sqrt_rn(bits: u32) -> f32 {
    var mantissa = bits & 0x7fffffu;
    var exponent = i32(bits >> 23u) - 127;
    if (bits >> 23u) == 0u {
        let shift = countLeadingZeros(mantissa) - 8u;
        mantissa = (mantissa << shift) & 0x7fffffu;
        exponent = -126 - i32(shift);
    }
    let odd = exponent & 1;
    let scaled = bitcast<f32>((u32(127 + odd) << 23u) | mantissa);
    let half_exponent = (exponent - odd) / 2;
    return bitcast<f32>(u32(i32(bitcast<u32>(sqrt_core(scaled))) + (half_exponent << 23u)));
}

// Sign of 1 - (c + d) l, times 2^49, for l in [1, 2), c in [0.5, 1] (a
// multiple of 2^-24) and d = ±2^-25.
fn recip_excess(l: f32, c: f32, up: bool) -> i32 {
    let p = two_product1(c, l);
    let r = opaque1(1.0 - p.x) * 562949953421312.0;
    let cross = i32(l * 16777216.0); // 2^-25 l · 2^49
    let rest = -i32(p.y * 562949953421312.0) - select(-cross, cross, up);
    return exact_sign(r, rest);
}

// Correctly rounded 1 / l for l in [1, 2) (no ties exist for reciprocals).
fn recip_core(l: f32) -> f32 {
    var c = clamp(1.0 / l, 0.5, 1.0);
    for (var i = 0u; i < 8u; i += 1u) {
        if c < 1.0 && recip_excess(l, c, true) > 0 {
            c = bitcast<f32>(bitcast<u32>(c) + 1u);
        } else if c > 0.5 && recip_excess(l, c, false) < 0 {
            c = bitcast<f32>(bitcast<u32>(c) - 1u);
        } else {
            break;
        }
    }
    return c;
}

// Correctly rounded 1 / value of a normal value in [2^-75, 2^64] (the
// lengths `normalized_or_zero` divides by; the result is normal).
fn recip_rn(value: f32) -> f32 {
    let bits = bitcast<u32>(value);
    let exponent = i32(bits >> 23u) - 127;
    let scaled = bitcast<f32>((127u << 23u) | (bits & 0x7fffffu));
    return bitcast<f32>(u32(i32(bitcast<u32>(recip_core(scaled))) - (exponent << 23u)));
}

// f32 a·b and a + b (as bits) exactly as the CPU rounds them, through
// binary64: one exact product, or a sum rounded to 53 bits then to 24
// (double rounding is innocuous for 53 >= 2 · 24 + 2), subnormals
// included.
fn soft_mul32(a: u32, b: u32) -> u32 {
    return f32_bits_from_f64(f64_mul(f64_from_f32_bits(a), f64_from_f32_bits(b)));
}

fn soft_add32(a: u32, b: u32) -> u32 {
    return f32_bits_from_f64(f64_add(f64_from_f32_bits(a), f64_from_f32_bits(b)));
}

// ------------------------------------------------------------ finishing

// The f32 result lanes: `hi` where certified, ±0 for all-zero inputs (the
// CPU's sum from -0.0 is -0.0 only when every product is -0.0), the plain
// f32 sum for non-finite inputs (inf stays inf, mixed signs give NaN).
// The choice is made on bit patterns and leaves through the opaque XOR:
// Vulkan does not require signed zeros to survive float code, and the
// NVIDIA driver returned -0.0 for the +0.0 arm of the plain selection.
fn exact_value(sum: Df4, t: Exact4) -> vec4<u32> {
    let zero = vec4<u32>(t.negative_zero) << vec4<u32>(31u);
    let finite = select(zero, bitcast<vec4<u32>>(sum.hi), t.nonzero);
    let chosen = select(finite, bitcast<vec4<u32>>(t.plain), t.nonfinite);
    return chosen ^ vec4<u32>(params.flags.y);
}

// Active lanes left to the software recomputation.
fn exact_pending(sum: Df4, t: Exact4, count: u32, lanes: vec4<bool>) -> vec4<bool> {
    return lanes & t.nonzero & !t.nonfinite & !certified(sum, t, count);
}

// glam's `normalize_or_zero` bit for bit, on bit patterns: ((x x + y y) +
// z z), its correctly rounded square root and reciprocal, then x / |x| as
// products, or zero unless the reciprocal is finite and positive.
fn normalized_or_zero(value: vec3<u32>) -> vec3<u32> {
    let bits = value & vec3<u32>(0x7fffffffu);
    // Non-finite components give a non-finite or zero reciprocal, zero
    // components a zero length: both normalize to zero.
    if any(bits >= vec3<u32>(0x7f800000u)) || all(bits == vec3<u32>(0u)) {
        return vec3<u32>(0u);
    }
    // With nonzero components in [2^-60, 2^61) every square, sum, length,
    // reciprocal and product is a normal f32, so the hardware's IEEE
    // operations are the CPU's; otherwise the software operations.
    let exponent = bits >> vec3<u32>(23u);
    let fast = all((bits == vec3<u32>(0u))
        | ((exponent >= vec3<u32>(67u)) & (exponent < vec3<u32>(188u))));
    let v = bitcast<vec3<f32>>(value);
    let lanes = vec4<u32>(value, 0u);
    var length_squared = 0u;
    if fast {
        let squares = opaque(vec4<f32>(v * v, 0.0));
        length_squared = bitcast<u32>(opaque1(opaque1(squares.x + squares.y) + squares.z));
    } else {
        for (var axis = 0u; axis < 3u; axis += 1u) {
            let component = lane_of(lanes, axis);
            let square = soft_mul32(component, component);
            if axis == 0u {
                length_squared = square;
            } else {
                length_squared = soft_add32(length_squared, square);
            }
        }
    }
    // A zero length gives an infinite reciprocal, an infinite one zero.
    if length_squared == 0u || length_squared >= 0x7f800000u {
        return vec3<u32>(0u);
    }
    let reciprocal = recip_rn(sqrt_rn(length_squared));
    if fast {
        // The IEEE sign of x · r with r > 0 is the sign of x; it is taken
        // from x's bit, since Vulkan does not promise signed zeros.
        let magnitude = bitcast<vec3<u32>>(v * reciprocal) & vec3<u32>(0x7fffffffu);
        return magnitude | (value & vec3<u32>(0x80000000u));
    }
    var result = vec4<u32>(0u);
    for (var axis = 0u; axis < 3u; axis += 1u) {
        result = with_lane(result, axis, soft_mul32(lane_of(lanes, axis), bitcast<u32>(reciprocal)));
    }
    return result.xyz;
}

const MIDPOINT_RULE: u32 = 0xffffffffu;

// One output vertex's stencil: a vertex stencil reads its sources from the
// plan (`vertex` is the source vertex), an edge stencil holds them here.
struct Stencil {
    count: u32,
    begin: u32,
    vertex: u32,
    own_weight: f32,
    other_weight: f32,
    sources: vec4<u32>,
    weights: vec4<f32>,
};

fn load_stencil(output: u32) -> Stencil {
    var s: Stencil;
    let n = params.counts.x;
    if (output < n) {
        s.begin = plan[output];
        s.count = plan[output + 1u] - s.begin;
        s.vertex = output;
        s.own_weight = bitcast<f32>(plan[n + 1u + 2u * output]);
        s.other_weight = bitcast<f32>(plan[n + 2u + 2u * output]);
        return s;
    }
    let edge = output - n;
    let ends = edges[edge];
    let at = params.flags.z + 2u * edge;
    let first = plan[at];
    s.vertex = MIDPOINT_RULE;
    if (first == MIDPOINT_RULE) {
        if (ends.x == ends.y) {
            s.count = 1u;
            s.sources = vec4<u32>(ends.x, 0u, 0u, 0u);
            s.weights = vec4<f32>(1.0, 0.0, 0.0, 0.0);
        } else {
            s.count = 2u;
            s.sources = vec4<u32>(ends.x, ends.y, 0u, 0u);
            s.weights = vec4<f32>(0.5, 0.5, 0.0, 0.0);
        }
        return s;
    }
    // ends.x < ends.y, and the opposites differ from both endpoints, so
    // only two equal opposites merge.
    let second = plan[at + 1u];
    let low_opposite = min(first, second);
    let high_opposite = max(first, second);
    var opposites = vec2<u32>(low_opposite, high_opposite);
    var opposite_weights = vec2<f32>(0.125, 0.125);
    var opposite_count = 2u;
    if (low_opposite == high_opposite) {
        opposite_weights = vec2<f32>(0.25, 0.0);
        opposite_count = 1u;
    }
    // Merge the sorted endpoints with the sorted opposites (lanes chosen
    // by masks, not dynamic indices: see the header).
    var i = 0u;
    var j = 0u;
    s.count = 2u + opposite_count;
    for (var k = 0u; k < 4u; k += 1u) {
        if (k >= s.count) {
            break;
        }
        let end = select(ends.x, ends.y, i != 0u);
        let opposite = select(opposites.x, opposites.y, j != 0u);
        let lane = LANE_INDEX == vec4<u32>(k);
        if (j >= opposite_count || (i < 2u && end < opposite)) {
            s.sources = select(s.sources, vec4<u32>(end), lane);
            s.weights = select(s.weights, vec4<f32>(0.375), lane);
            i += 1u;
        } else {
            let weight = select(opposite_weights.x, opposite_weights.y, j != 0u);
            s.sources = select(s.sources, vec4<u32>(opposite), lane);
            s.weights = select(s.weights, vec4<f32>(weight), lane);
            j += 1u;
        }
    }
    return s;
}

struct StencilEntry {
    source: u32,
    weight: f32,
};

fn stencil_entry(s: Stencil, k: u32) -> StencilEntry {
    if (s.vertex != MIDPOINT_RULE) {
        let source = plan[s.begin + k];
        return StencilEntry(source, select(s.other_weight, s.own_weight, source == s.vertex));
    }
    let lane = min(k, 3u);
    return StencilEntry(lane_of(s.sources, lane),
                        bitcast<f32>(lane_of(bitcast<vec4<u32>>(s.weights), lane)));
}

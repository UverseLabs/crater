// GPU level-set extraction with the exact contract of
// `PreparedLevelSet::extract` (`level_set.rs`): Freudenthal six-tetrahedra
// cells, vertices in the order the CPU first meets each crossing lattice
// edge, triangles in cell/tetrahedron order, and every f64 decision of the
// CPU (interpolation, orientation, world mapping, degeneracy) reproduced
// bit for bit by integer IEEE-754 binary64 arithmetic (round to nearest,
// ties to even, gradual underflow). WGSL has no f64, and integer arithmetic
// cannot be reassociated by the driver.
//
// Ownership: a crossing lattice edge belongs to the lowest cell (z, then y,
// then x) containing it. Every cell containing a crossing edge is active and
// visits the edge in a mixed tetrahedron, so the CPU creates the vertex in
// that cell, in the cell's fixed first-occurrence order of its 19 edges.

struct Params {
    dims: vec4<u32>,        // sample width, height, depth, sample count
    cells: vec4<u32>,       // cell width, height, depth, cell count
    caps: vec4<u32>,        // active, vertex, triangle capacity, sign words
    iso: vec4<u32>,         // isovalue lo, hi, block count, unused
    min_xy: vec4<u32>,      // world min x (lo, hi), y (lo, hi)
    min_z_ext_x: vec4<u32>, // world min z, extent x
    ext_yz: vec4<u32>,      // extent y, z
    fractions: vec4<u32>,   // MIN_CROSSING_FRACTION, 1 - MIN_CROSSING_FRACTION
    degenerate: vec4<u32>,  // 1e-12, unused
    // Trip counts of the loops with heavy bodies (56 quotient bits, 19 cell
    // edges, 6 tetrahedra, 4 interpolation divisions). Uniform rather than
    // constant so that FXC and drivers keep them as loops instead of
    // unrolling the inlined binary64 code; none contains a barrier.
    loops: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> sample_hi: array<u32>;
@group(0) @binding(2) var<storage, read> sample_lo: array<u32>;
@group(0) @binding(3) var<storage, read_write> signs: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> block_sums: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> indirect: array<u32>;
@group(0) @binding(7) var<storage, read_write> cell_active: array<u32>;
@group(0) @binding(8) var<storage, read_write> active_cells: array<vec4<u32>>;
@group(0) @binding(9) var<storage, read> axes: array<vec2<u32>>;
@group(0) @binding(10) var<storage, read_write> vertex_norm: array<vec2<u32>>;
@group(0) @binding(11) var<storage, read_write> vertex_world: array<u32>;
@group(0) @binding(12) var<storage, read_write> triangles: array<u32>;
// Download packing: block bases, then u16 offsets (`pack_triangles`).
@group(0) @binding(13) var<storage, read_write> packed: array<u32>;

// Counter slots (`COUNTER_*` on the host).
const C_INSIDE: u32 = 0u;
const C_ACTIVE: u32 = 1u;
const C_VERTICES: u32 = 2u;
const C_TRIANGLES: u32 = 3u;
const C_TETRAHEDRA: u32 = 4u;
const C_BOUNDARY: u32 = 5u;
const C_CONFLICTS: u32 = 6u;
const C_DEGENERATE: u32 = 7u;
const C_OVERFLOW: u32 = 8u;
const C_PACK_OVERFLOW: u32 = 9u;

const CELLS_PER_THREAD: u32 = 4u;
const CELLS_PER_BLOCK: u32 = 1024u;
const ACTIVE_GROUP: u32 = 64u;
const MAX_GROUPS_X: u32 = 65535u;

const CUBE_CORNERS: array<vec3<u32>, 8> = array<vec3<u32>, 8>(
    vec3<u32>(0u, 0u, 0u),
    vec3<u32>(1u, 0u, 0u),
    vec3<u32>(0u, 1u, 0u),
    vec3<u32>(1u, 1u, 0u),
    vec3<u32>(0u, 0u, 1u),
    vec3<u32>(1u, 0u, 1u),
    vec3<u32>(0u, 1u, 1u),
    vec3<u32>(1u, 1u, 1u),
);

const TETRAHEDRA: array<vec4<u32>, 6> = array<vec4<u32>, 6>(
    vec4<u32>(0u, 1u, 3u, 7u),
    vec4<u32>(0u, 1u, 5u, 7u),
    vec4<u32>(0u, 2u, 3u, 7u),
    vec4<u32>(0u, 2u, 6u, 7u),
    vec4<u32>(0u, 4u, 5u, 7u),
    vec4<u32>(0u, 4u, 6u, 7u),
);

const TETRAHEDRON_EDGES: array<vec2<u32>, 6> = array<vec2<u32>, 6>(
    vec2<u32>(0u, 1u),
    vec2<u32>(0u, 2u),
    vec2<u32>(0u, 3u),
    vec2<u32>(1u, 2u),
    vec2<u32>(1u, 3u),
    vec2<u32>(2u, 3u),
);

// The 19 lattice edges of a cell in the order the CPU first meets them
// (tetrahedra in order, their edges in TETRAHEDRON_EDGES order).
const CELL_EDGES: array<vec2<u32>, 19> = array<vec2<u32>, 19>(
    vec2<u32>(0u, 1u), vec2<u32>(0u, 3u), vec2<u32>(0u, 7u), vec2<u32>(1u, 3u),
    vec2<u32>(1u, 7u), vec2<u32>(3u, 7u), vec2<u32>(0u, 5u), vec2<u32>(1u, 5u),
    vec2<u32>(5u, 7u), vec2<u32>(0u, 2u), vec2<u32>(2u, 3u), vec2<u32>(2u, 7u),
    vec2<u32>(0u, 6u), vec2<u32>(2u, 6u), vec2<u32>(6u, 7u), vec2<u32>(0u, 4u),
    vec2<u32>(4u, 5u), vec2<u32>(4u, 7u), vec2<u32>(4u, 6u),
);

// CELL_EDGES position of the edge between cube corners a < b, at a * 8 + b.
const EDGE_SLOT: array<u32, 64> = array<u32, 64>(
    0u, 0u, 9u, 1u, 15u, 6u, 12u, 2u,
    0u, 0u, 0u, 3u, 0u, 7u, 0u, 4u,
    0u, 0u, 0u, 10u, 0u, 0u, 13u, 11u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 5u,
    0u, 0u, 0u, 0u, 0u, 16u, 18u, 17u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 8u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 14u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
);

// Edges owned by every cell, and those owned only at a zero coordinate.
const OWNED_ALWAYS: u32 = 0x24934u; // 2, 4, 5, 8, 11, 14, 17
const OWNED_Z0: u32 = 0x40au;       // 1, 3, 10
const OWNED_Y0: u32 = 0x100c0u;     // 6, 7, 16
const OWNED_X0: u32 = 0x43000u;     // 12, 13, 18
const OWNED_Y0Z0: u32 = 0x1u;       // 0
const OWNED_X0Z0: u32 = 0x200u;     // 9
const OWNED_X0Y0: u32 = 0x8000u;    // 15

// Each tetrahedron's two cube faces: corners, then the axis for a min-side
// face or 3 + axis for a max-side face.
const TET_FACES: array<vec4<u32>, 12> = array<vec4<u32>, 12>(
    vec4<u32>(0u, 1u, 3u, 2u), vec4<u32>(1u, 3u, 7u, 3u),
    vec4<u32>(0u, 1u, 5u, 1u), vec4<u32>(1u, 5u, 7u, 3u),
    vec4<u32>(0u, 2u, 3u, 2u), vec4<u32>(2u, 3u, 7u, 4u),
    vec4<u32>(0u, 2u, 6u, 0u), vec4<u32>(2u, 6u, 7u, 4u),
    vec4<u32>(0u, 4u, 5u, 1u), vec4<u32>(4u, 5u, 7u, 5u),
    vec4<u32>(0u, 4u, 6u, 0u), vec4<u32>(4u, 6u, 7u, 5u),
);

// Interior faces: corners and the two tetrahedra of this cell sharing them.
const INTERIOR_FACES: array<vec4<u32>, 6> = array<vec4<u32>, 6>(
    vec4<u32>(0u, 1u, 7u, 0x01u),
    vec4<u32>(0u, 3u, 7u, 0x02u),
    vec4<u32>(0u, 5u, 7u, 0x14u),
    vec4<u32>(0u, 2u, 7u, 0x23u),
    vec4<u32>(0u, 6u, 7u, 0x35u),
    vec4<u32>(0u, 4u, 7u, 0x45u),
);

// Min-side cube faces: corners, then (axis << 8) | (this tet << 4) | neighbor tet.
const MIN_FACES: array<vec4<u32>, 6> = array<vec4<u32>, 6>(
    vec4<u32>(0u, 1u, 3u, 0x204u),
    vec4<u32>(0u, 2u, 3u, 0x225u),
    vec4<u32>(0u, 1u, 5u, 0x112u),
    vec4<u32>(0u, 4u, 5u, 0x143u),
    vec4<u32>(0u, 2u, 6u, 0x030u),
    vec4<u32>(0u, 4u, 6u, 0x051u),
);

// ---------------------------------------------------------------------------
// 64-bit unsigned helpers on vec2<u32>(lo, hi).

fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}

fn u64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}

fn u64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}

fn u64_is_zero(a: vec2<u32>) -> bool {
    return (a.x | a.y) == 0u;
}

fn u64_shl(a: vec2<u32>, n: u32) -> vec2<u32> {
    if n == 0u {
        return a;
    }
    if n >= 64u {
        return vec2<u32>(0u, 0u);
    }
    if n >= 32u {
        return vec2<u32>(0u, a.x << (n - 32u));
    }
    return vec2<u32>(a.x << n, (a.y << n) | (a.x >> (32u - n)));
}

fn u64_shr(a: vec2<u32>, n: u32) -> vec2<u32> {
    if n == 0u {
        return a;
    }
    if n >= 64u {
        return vec2<u32>(0u, 0u);
    }
    if n >= 32u {
        return vec2<u32>(a.y >> (n - 32u), 0u);
    }
    return vec2<u32>((a.x >> n) | (a.y << (32u - n)), a.y >> n);
}

// Right shift that ORs every shifted-out bit into bit 0.
fn u64_shr_sticky(a: vec2<u32>, n: u32) -> vec2<u32> {
    let shifted = u64_shr(a, n);
    let lost = !u64_is_zero(u64_sub(a, u64_shl(shifted, n)));
    return vec2<u32>(shifted.x | select(0u, 1u, lost), shifted.y);
}

fn u64_clz(a: vec2<u32>) -> u32 {
    if a.y != 0u {
        return countLeadingZeros(a.y);
    }
    return 32u + countLeadingZeros(a.x);
}

fn mul32(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let mid = a0 * b1 + (p00 >> 16u);
    let mid2 = a1 * b0 + (mid & 0xffffu);
    return vec2<u32>((mid2 << 16u) | (p00 & 0xffffu), a1 * b1 + (mid >> 16u) + (mid2 >> 16u));
}

// ---------------------------------------------------------------------------
// IEEE-754 binary64 on vec2<u32>(lo, hi) bits, finite operands.

struct Unpacked {
    sign: u32,
    exponent: i32,
    // Zero, or normalized into [2^52, 2^53): value = m * 2^(exponent - 1075).
    significand: vec2<u32>,
}

const F64_ZERO: vec2<u32> = vec2<u32>(0u, 0u);
const F64_HALF: vec2<u32> = vec2<u32>(0u, 0x3fe00000u);
const F64_ONE: vec2<u32> = vec2<u32>(0u, 0x3ff00000u);
const F64_TWO: vec2<u32> = vec2<u32>(0u, 0x40000000u);
const F64_THREE: vec2<u32> = vec2<u32>(0u, 0x40080000u);

fn f64_unpack(x: vec2<u32>) -> Unpacked {
    let sign = x.y >> 31u;
    let biased = i32((x.y >> 20u) & 0x7ffu);
    var m = vec2<u32>(x.x, x.y & 0xfffffu);
    if biased == 0 {
        if u64_is_zero(m) {
            return Unpacked(sign, 0, m);
        }
        let shift = u64_clz(m) - 11u;
        return Unpacked(sign, 1 - i32(shift), u64_shl(m, shift));
    }
    m.y = m.y | 0x100000u;
    return Unpacked(sign, biased, m);
}

fn f64_is_zero(x: vec2<u32>) -> bool {
    return ((x.y & 0x7fffffffu) | x.x) == 0u;
}

// Rounds value = m * 2^(exponent - 1085) to the nearest binary64.
fn f64_round_pack(sign: u32, exponent: i32, significand: vec2<u32>) -> vec2<u32> {
    var m = significand;
    var e = exponent;
    if u64_is_zero(m) {
        return vec2<u32>(0u, sign << 31u);
    }
    let lz = u64_clz(m);
    if lz == 0u {
        m = u64_shr_sticky(m, 1u);
        e = e + 1;
    } else if lz > 1u {
        m = u64_shl(m, lz - 1u);
        e = e - i32(lz - 1u);
    }
    if e >= 2047 {
        return vec2<u32>(0u, (sign << 31u) | 0x7ff00000u);
    }
    var base = 0u;
    if e <= 0 {
        m = u64_shr_sticky(m, u32(min(1 - e, 64)));
    } else {
        base = u32(e - 1) << 20u;
    }
    let rest = m.x & 0x3ffu;
    var q = u64_shr(m, 10u);
    if rest > 0x200u || (rest == 0x200u && (q.x & 1u) == 1u) {
        q = u64_add(q, vec2<u32>(1u, 0u));
    }
    return vec2<u32>(q.x, (q.y + base) | (sign << 31u));
}

fn f64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let ua = f64_unpack(a);
    let ub = f64_unpack(b);
    let a_zero = u64_is_zero(ua.significand);
    let b_zero = u64_is_zero(ub.significand);
    if a_zero && b_zero {
        return vec2<u32>(0u, (ua.sign & ub.sign) << 31u);
    }
    if a_zero {
        return b;
    }
    if b_zero {
        return a;
    }
    var x = ua;
    var y = ub;
    if x.exponent < y.exponent {
        x = ub;
        y = ua;
    }
    let distance = u32(min(x.exponent - y.exponent, 64));
    let mx = u64_shl(x.significand, 10u);
    let my = u64_shr_sticky(u64_shl(y.significand, 10u), distance);
    if x.sign == y.sign {
        return f64_round_pack(x.sign, x.exponent, u64_add(mx, my));
    }
    if u64_lt(mx, my) {
        return f64_round_pack(y.sign, x.exponent, u64_sub(my, mx));
    }
    let difference = u64_sub(mx, my);
    if u64_is_zero(difference) {
        return F64_ZERO;
    }
    return f64_round_pack(x.sign, x.exponent, difference);
}

fn f64_neg(a: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x, a.y ^ 0x80000000u);
}

fn f64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return f64_add(a, f64_neg(b));
}

fn f64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let ua = f64_unpack(a);
    let ub = f64_unpack(b);
    let sign = ua.sign ^ ub.sign;
    if u64_is_zero(ua.significand) || u64_is_zero(ub.significand) {
        return vec2<u32>(0u, sign << 31u);
    }
    let ll = mul32(ua.significand.x, ub.significand.x);
    let lh = mul32(ua.significand.x, ub.significand.y);
    let hl = mul32(ua.significand.y, ub.significand.x);
    let hh = mul32(ua.significand.y, ub.significand.y);
    var w1 = ll.y;
    var carry1 = 0u;
    var t = w1 + lh.x;
    carry1 += select(0u, 1u, t < w1);
    w1 = t;
    t = w1 + hl.x;
    carry1 += select(0u, 1u, t < w1);
    w1 = t;
    var w2 = hh.x;
    var carry2 = 0u;
    t = w2 + lh.y;
    carry2 += select(0u, 1u, t < w2);
    w2 = t;
    t = w2 + hl.y;
    carry2 += select(0u, 1u, t < w2);
    w2 = t;
    t = w2 + carry1;
    carry2 += select(0u, 1u, t < w2);
    w2 = t;
    let w3 = hh.y + carry2;
    let sticky = ll.x != 0u || (w1 & 0x3ffu) != 0u;
    let m = vec2<u32>(
        (w1 >> 10u) | (w2 << 22u) | select(0u, 1u, sticky),
        (w2 >> 10u) | (w3 << 22u),
    );
    return f64_round_pack(sign, ua.exponent + ub.exponent - 1023, m);
}

fn f64_div(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let ua = f64_unpack(a);
    let ub = f64_unpack(b);
    let sign = ua.sign ^ ub.sign;
    if u64_is_zero(ub.significand) {
        return vec2<u32>(0u, (sign << 31u) | 0x7ff00000u);
    }
    if u64_is_zero(ua.significand) {
        return vec2<u32>(0u, sign << 31u);
    }
    let d = ub.significand;
    if d.x == 0u && d.y == 0x100000u {
        // A power-of-two divisor only shifts the exponent.
        return f64_round_pack(sign, ua.exponent - ub.exponent + 1023, u64_shl(ua.significand, 10u));
    }
    var r = ua.significand;
    var e = ua.exponent - ub.exponent + 1023;
    if u64_lt(r, d) {
        r = u64_shl(r, 1u);
        e = e - 1;
    }
    var q = vec2<u32>(0u, 0u);
    for (var i = 0u; i < params.loops.x; i += 1u) {
        q = u64_shl(q, 1u);
        if !u64_lt(r, d) {
            r = u64_sub(r, d);
            q.x = q.x | 1u;
        }
        r = u64_shl(r, 1u);
    }
    var m = u64_shl(q, 7u);
    if !u64_is_zero(r) {
        m.x = m.x | 1u;
    }
    return f64_round_pack(sign, e, m);
}

// a / 3, exactly `f64_div(a, 3.0)`: the 80-bit significand m << 12 is
// divided by 3 in 16-bit digits (each partial dividend stays below 3 * 2^16).
fn f64_div3(a: vec2<u32>) -> vec2<u32> {
    let ua = f64_unpack(a);
    if u64_is_zero(ua.significand) {
        return a;
    }
    let low = u64_shl(ua.significand, 12u);
    // Bit 64 of the dividend (m's bit 52); its quotient digit is zero.
    var remainder = ua.significand.y >> 20u;
    var current = (remainder << 16u) | (low.y >> 16u);
    let q3 = current / 3u;
    remainder = current % 3u;
    current = (remainder << 16u) | (low.y & 0xffffu);
    let q2 = current / 3u;
    remainder = current % 3u;
    current = (remainder << 16u) | (low.x >> 16u);
    let q1 = current / 3u;
    remainder = current % 3u;
    current = (remainder << 16u) | (low.x & 0xffffu);
    let q0 = current / 3u;
    remainder = current % 3u;
    let m = vec2<u32>((q1 << 16u) | q0 | select(0u, 1u, remainder != 0u), (q3 << 16u) | q2);
    return f64_round_pack(ua.sign, ua.exponent - 2, m);
}

// a / 2^k for a power-of-two divisor of biased exponent `divisor_exponent`
// (exactly `f64_div` by that divisor, without the quotient loop).
fn f64_div_pow2(a: vec2<u32>, divisor_exponent: i32) -> vec2<u32> {
    let ua = f64_unpack(a);
    if u64_is_zero(ua.significand) {
        return a;
    }
    return f64_round_pack(ua.sign, ua.exponent - divisor_exponent + 1023, u64_shl(ua.significand, 10u));
}

// Total-order key of a finite binary64 with -0 == +0.
fn f64_key(x: vec2<u32>) -> vec2<u32> {
    if f64_is_zero(x) {
        return vec2<u32>(0u, 0x80000000u);
    }
    if (x.y >> 31u) == 1u {
        return vec2<u32>(~x.x, ~x.y);
    }
    return vec2<u32>(x.x, x.y | 0x80000000u);
}

fn f64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    return u64_lt(f64_key(a), f64_key(b));
}

fn f64_abs(a: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x, a.y & 0x7fffffffu);
}

// f64::max of non-NaN operands that are not opposite zeros.
fn f64_max(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return select(a, b, f64_lt(a, b));
}

// f64::clamp(min, max).
fn f64_clamp(x: vec2<u32>, low: vec2<u32>, high: vec2<u32>) -> vec2<u32> {
    var value = x;
    if f64_lt(value, low) {
        value = low;
    }
    if f64_lt(high, value) {
        value = high;
    }
    return value;
}

// `x as f32` (round to nearest even, overflow to infinity) as f32 bits.
fn f64_to_f32(x: vec2<u32>) -> u32 {
    let u = f64_unpack(x);
    let sign = u.sign << 31u;
    if u64_is_zero(u.significand) {
        return sign;
    }
    let e32 = u.exponent - 896;
    if e32 >= 255 {
        return sign | 0x7f800000u;
    }
    var shift = 29u;
    var base = 0u;
    if e32 <= 0 {
        if 1 - e32 > 30 {
            return sign;
        }
        shift = 29u + u32(1 - e32);
    } else {
        base = u32(e32 - 1) << 23u;
    }
    let q = u64_shr(u.significand, shift);
    let rest = u64_sub(u.significand, u64_shl(q, shift));
    let half = u64_shl(vec2<u32>(1u, 0u), shift - 1u);
    var significand = q.x;
    if u64_lt(half, rest) || (all(rest == half) && (significand & 1u) == 1u) {
        significand += 1u;
    }
    return sign | (base + significand);
}

// Exact `f64::from(f32)`.
fn f32_to_f64(bits: u32) -> vec2<u32> {
    let sign = bits & 0x80000000u;
    let e = (bits >> 23u) & 0xffu;
    var fraction = bits & 0x7fffffu;
    if e == 0u {
        if fraction == 0u {
            return vec2<u32>(0u, sign);
        }
        let shift = countLeadingZeros(fraction) - 8u;
        fraction = (fraction << shift) & 0x7fffffu;
        let e64 = 897u - shift;
        return vec2<u32>(fraction << 29u, sign | (e64 << 20u) | (fraction >> 3u));
    }
    return vec2<u32>(fraction << 29u, sign | ((e + 896u) << 20u) | (fraction >> 3u));
}

struct D3 {
    x: vec2<u32>,
    y: vec2<u32>,
    z: vec2<u32>,
}

fn d3_add(a: D3, b: D3) -> D3 {
    return D3(f64_add(a.x, b.x), f64_add(a.y, b.y), f64_add(a.z, b.z));
}

fn d3_sub(a: D3, b: D3) -> D3 {
    return D3(f64_sub(a.x, b.x), f64_sub(a.y, b.y), f64_sub(a.z, b.z));
}

fn d3_div_pow2(a: D3, divisor_exponent: i32) -> D3 {
    return D3(
        f64_div_pow2(a.x, divisor_exponent),
        f64_div_pow2(a.y, divisor_exponent),
        f64_div_pow2(a.z, divisor_exponent),
    );
}

// glam DVec3::cross and DVec3::dot evaluation orders.
fn d3_cross(a: D3, b: D3) -> D3 {
    return D3(
        f64_sub(f64_mul(a.y, b.z), f64_mul(b.y, a.z)),
        f64_sub(f64_mul(a.z, b.x), f64_mul(b.z, a.x)),
        f64_sub(f64_mul(a.x, b.y), f64_mul(b.x, a.y)),
    );
}

fn d3_dot(a: D3, b: D3) -> vec2<u32> {
    return f64_add(f64_add(f64_mul(a.x, b.x), f64_mul(a.y, b.y)), f64_mul(a.z, b.z));
}

// ---------------------------------------------------------------------------
// Grid helpers.

fn sign_bit(sample: u32) -> u32 {
    return (atomicLoad(&signs[sample >> 5u]) >> (sample & 31u)) & 1u;
}

fn cell_coords(cell: u32) -> vec3<u32> {
    let cw = params.cells.x;
    let ch = params.cells.y;
    return vec3<u32>(cell % cw, (cell / cw) % ch, cell / (cw * ch));
}

fn corner_sample(coords: vec3<u32>, corner: u32) -> u32 {
    let p = coords + CUBE_CORNERS[corner];
    return p.x + params.dims.x * (p.y + params.dims.y * p.z);
}

// Bit k is set when cube corner k is inside (below the isovalue).
fn corner_signs(coords: vec3<u32>) -> u32 {
    var bits = 0u;
    for (var corner = 0u; corner < 8u; corner += 1u) {
        bits = bits | (sign_bit(corner_sample(coords, corner)) << corner);
    }
    return bits;
}

fn owned_edges(coords: vec3<u32>) -> u32 {
    var owned = OWNED_ALWAYS;
    let x0 = coords.x == 0u;
    let y0 = coords.y == 0u;
    let z0 = coords.z == 0u;
    if z0 {
        owned = owned | OWNED_Z0;
    }
    if y0 {
        owned = owned | OWNED_Y0;
    }
    if x0 {
        owned = owned | OWNED_X0;
    }
    if y0 && z0 {
        owned = owned | OWNED_Y0Z0;
    }
    if x0 && z0 {
        owned = owned | OWNED_X0Z0;
    }
    if x0 && y0 {
        owned = owned | OWNED_X0Y0;
    }
    return owned;
}

fn crossing_edges(corners: u32) -> u32 {
    var crossing = 0u;
    for (var edge = 0u; edge < 19u; edge += 1u) {
        let pair = CELL_EDGES[edge];
        if ((corners >> pair.x) & 1u) != ((corners >> pair.y) & 1u) {
            crossing = crossing | (1u << edge);
        }
    }
    return crossing;
}

fn tet_mask(corners: u32, tet: u32) -> u32 {
    let t = TETRAHEDRA[tet];
    return ((corners >> t.x) & 1u) | (((corners >> t.y) & 1u) << 1u)
        | (((corners >> t.z) & 1u) << 2u) | (((corners >> t.w) & 1u) << 3u);
}

fn tet_triangles(corners: u32, tet: u32) -> u32 {
    let inside = countOneBits(tet_mask(corners, tet));
    if inside == 0u || inside == 4u {
        return 0u;
    }
    return select(1u, 2u, inside == 2u);
}

struct Summary {
    // active, owned crossing vertices, triangles, mixed tetrahedra
    counts: vec4<u32>,
    // owned crossing edge mask | corner signs << 24
    info: u32,
}

fn cell_summary(cell: u32) -> Summary {
    var summary = Summary(vec4<u32>(0u), 0u);
    if cell >= params.cells.w {
        return summary;
    }
    let coords = cell_coords(cell);
    let corners = corner_signs(coords);
    if corners == 0u || corners == 0xffu {
        return summary;
    }
    let owned = owned_edges(coords) & crossing_edges(corners);
    var triangle_count = 0u;
    var mixed = 0u;
    for (var tet = 0u; tet < 6u; tet += 1u) {
        let count = tet_triangles(corners, tet);
        triangle_count += count;
        mixed += select(0u, 1u, count != 0u);
    }
    summary.counts = vec4<u32>(1u, countOneBits(owned), triangle_count, mixed);
    summary.info = owned | (corners << 24u);
    return summary;
}

// ---------------------------------------------------------------------------
// Count phase.

var<workgroup> word_bits: array<atomic<u32>, 8>;
var<workgroup> scan4: array<vec4<u32>, 256>;

// One sample per thread: its inside bit (sample < isovalue in binary64).
@compute @workgroup_size(256)
fn classify(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    if local < 8u {
        atomicStore(&word_bits[local], 0u);
    }
    workgroupBarrier();
    let sample = (workgroup_id.x + workgroup_id.y * workgroups.x) * 256u + local;
    if sample < params.dims.w {
        let value = vec2<u32>(sample_lo[sample], sample_hi[sample]);
        if f64_lt(value, params.iso.xy) {
            atomicOr(&word_bits[local >> 5u], 1u << (local & 31u));
        }
    }
    workgroupBarrier();
    if local < 8u {
        let word = (workgroup_id.x + workgroup_id.y * workgroups.x) * 8u + local;
        let bits = atomicLoad(&word_bits[local]);
        if word < params.caps.w {
            atomicStore(&signs[word], bits);
        }
        let count = countOneBits(bits);
        if count != 0u {
            atomicAdd(&counters[C_INSIDE], count);
        }
    }
}

fn block_index(workgroup_id: vec3<u32>, workgroups: vec3<u32>) -> u32 {
    return workgroup_id.x + workgroup_id.y * workgroups.x;
}

fn workgroup_inclusive_scan4(local: u32, value: vec4<u32>) -> vec4<u32> {
    scan4[local] = value;
    workgroupBarrier();
    for (var offset = 1u; offset < 256u; offset *= 2u) {
        var add = vec4<u32>(0u);
        if local >= offset {
            add = scan4[local - offset];
        }
        workgroupBarrier();
        scan4[local] += add;
        workgroupBarrier();
    }
    return scan4[local];
}

@compute @workgroup_size(256)
fn count_cells(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = block_index(workgroup_id, workgroups);
    var sum = vec4<u32>(0u);
    for (var k = 0u; k < CELLS_PER_THREAD; k += 1u) {
        sum += cell_summary(block * CELLS_PER_BLOCK + local * CELLS_PER_THREAD + k).counts;
    }
    let total = workgroup_inclusive_scan4(local, sum);
    if local == 255u && block < params.iso.z {
        block_sums[block] = total;
    }
}

// Exclusive block offsets, totals, and the indirect dispatches of the
// per-active-cell and per-triangle passes.
@compute @workgroup_size(256)
fn scan_blocks(@builtin(local_invocation_index) local: u32) {
    let blocks = params.iso.z;
    let per_thread = (blocks + 255u) / 256u;
    let first = local * per_thread;
    let last = min(first + per_thread, blocks);
    var sum = vec4<u32>(0u);
    for (var i = first; i < last; i += 1u) {
        sum += block_sums[i];
    }
    let inclusive = workgroup_inclusive_scan4(local, sum);
    var running = inclusive - sum;
    for (var i = first; i < last; i += 1u) {
        let count = block_sums[i];
        block_sums[i] = running;
        running += count;
    }
    if local == 255u {
        block_sums[blocks] = inclusive;
        atomicStore(&counters[C_ACTIVE], inclusive.x);
        atomicStore(&counters[C_VERTICES], inclusive.y);
        atomicStore(&counters[C_TRIANGLES], inclusive.z);
        atomicStore(&counters[C_TETRAHEDRA], inclusive.w);
    }
}

// ---------------------------------------------------------------------------
// Emit phase.

fn totals() -> vec4<u32> {
    return block_sums[params.iso.z];
}

fn fits_capacity(total: vec4<u32>) -> bool {
    return total.x <= params.caps.x && total.y <= params.caps.y && total.z <= params.caps.z;
}

// Active cells in cell order: (cell, info, vertex base, triangle base).
@compute @workgroup_size(256)
fn emit_cells(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = block_index(workgroup_id, workgroups);
    var summaries: array<Summary, 4>;
    var sum = vec4<u32>(0u);
    for (var k = 0u; k < CELLS_PER_THREAD; k += 1u) {
        summaries[k] = cell_summary(block * CELLS_PER_BLOCK + local * CELLS_PER_THREAD + k);
        sum += summaries[k].counts;
    }
    let inclusive = workgroup_inclusive_scan4(local, sum);
    if block >= params.iso.z || !fits_capacity(totals()) {
        return;
    }
    var running = block_sums[block] + inclusive - sum;
    for (var k = 0u; k < CELLS_PER_THREAD; k += 1u) {
        if summaries[k].counts.x == 1u {
            let cell = block * CELLS_PER_BLOCK + local * CELLS_PER_THREAD + k;
            active_cells[running.x] = vec4<u32>(cell, summaries[k].info, running.y, running.z);
            cell_active[cell] = running.x;
        }
        running += summaries[k].counts;
    }
}

fn write_dispatch(slot: u32, threads: u32, fits: bool) {
    let groups = select(0u, (threads + ACTIVE_GROUP - 1u) / ACTIVE_GROUP, fits);
    let x = min(groups, MAX_GROUPS_X);
    indirect[slot] = x;
    indirect[slot + 1u] = select(1u, (groups + x - 1u) / max(x, 1u), x != 0u);
    indirect[slot + 2u] = 1u;
}

// Indirect dispatches over the active cells (slot 0), triangles (3) and
// vertices (6), empty when the output does not fit the current capacity.
@compute @workgroup_size(1)
fn dispatch_args() {
    let total = totals();
    let fits = fits_capacity(total);
    write_dispatch(0u, total.x, fits);
    write_dispatch(3u, total.z, fits);
    write_dispatch(6u, total.y, fits);
}

// The active cell whose vertex (or triangle) range holds `wanted`: the last
// one whose base is at most `wanted`. Triangle bases strictly increase;
// a vertex base repeats only for cells owning no vertex, which the search
// skips by taking the last.
fn find_cell(wanted: u32, by_triangle: bool) -> u32 {
    var low = 0u;
    var high = atomicLoad(&counters[C_ACTIVE]);
    while high - low > 1u {
        let middle = (low + high) / 2u;
        let entry = active_cells[middle];
        let base = select(entry.z, entry.w, by_triangle);
        if base <= wanted {
            low = middle;
        } else {
            high = middle;
        }
    }
    return low;
}

fn active_index(workgroup_id: vec3<u32>, local: u32, workgroups: vec3<u32>) -> u32 {
    return (workgroup_id.x + workgroup_id.y * workgroups.x) * ACTIVE_GROUP + local;
}

fn axis_value(axis: u32, index: u32) -> vec2<u32> {
    var offset = 0u;
    if axis >= 1u {
        offset += params.dims.x;
    }
    if axis >= 2u {
        offset += params.dims.y;
    }
    return axes[offset + index];
}

fn normalized_corner(coords: vec3<u32>, corner: u32) -> D3 {
    let p = coords + CUBE_CORNERS[corner];
    return D3(axis_value(0u, p.x), axis_value(1u, p.y), axis_value(2u, p.z));
}

fn sample_value(sample: u32) -> vec2<u32> {
    return vec2<u32>(sample_lo[sample], sample_hi[sample]);
}

// `level_set::interpolation`.
fn interpolation(a: vec2<u32>, b: vec2<u32>, iso_value: vec2<u32>) -> vec2<u32> {
    let scale = f64_max(f64_max(f64_abs(a), f64_abs(b)), f64_abs(iso_value));
    let scaled = !f64_is_zero(scale);
    var na = a;
    var nb = b;
    var ni = iso_value;
    var t = F64_HALF;
    // One division site: a, b and the isovalue over the scale, then the
    // crossing fraction (iso - a) / (b - a).
    for (var step = 0u; step < params.loops.w; step += 1u) {
        var numerator = a;
        var divisor = scale;
        if step == 1u {
            numerator = b;
        } else if step == 2u {
            numerator = iso_value;
        } else if step == 3u {
            numerator = f64_sub(ni, na);
            divisor = f64_sub(nb, na);
        }
        if (step < 3u && !scaled) || (step == 3u && f64_is_zero(divisor)) {
            continue;
        }
        let quotient = f64_div(numerator, divisor);
        if step == 0u {
            na = quotient;
        } else if step == 1u {
            nb = quotient;
        } else if step == 2u {
            ni = quotient;
        } else {
            t = f64_clamp(quotient, F64_ZERO, F64_ONE);
        }
    }
    return f64_clamp(t, params.fractions.xy, params.fractions.zw);
}

fn is_infinite(bits: u32) -> bool {
    return (bits & 0x7fffffffu) == 0x7f800000u;
}

@compute @workgroup_size(64)
fn vertices(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    // One thread per vertex.
    let vertex = active_index(workgroup_id, local, workgroups);
    if vertex >= atomicLoad(&counters[C_VERTICES]) {
        return;
    }
    let entry = active_cells[find_cell(vertex, false)];
    let coords = cell_coords(entry.x);
    // The vertex is the cell's (vertex - base)-th owned crossing edge.
    var owned = entry.y & 0x7ffffu;
    for (var rank = entry.z; rank < vertex; rank += 1u) {
        owned = owned & (owned - 1u);
    }
    let world_min = D3(params.min_xy.xy, params.min_xy.zw, params.min_z_ext_x.xy);
    let extent = D3(params.min_z_ext_x.zw, params.ext_yz.xy, params.ext_yz.zw);
    {
        let pair = CELL_EDGES[firstTrailingBit(owned)];
        let t = interpolation(
            sample_value(corner_sample(coords, pair.x)),
            sample_value(corner_sample(coords, pair.y)),
            params.iso.xy,
        );
        let s = f64_sub(F64_ONE, t);
        let pa = normalized_corner(coords, pair.x);
        let pb = normalized_corner(coords, pair.y);
        let position = D3(
            f64_add(f64_mul(pa.x, s), f64_mul(pb.x, t)),
            f64_add(f64_mul(pa.y, s), f64_mul(pb.y, t)),
            f64_add(f64_mul(pa.z, s), f64_mul(pb.z, t)),
        );
        vertex_norm[vertex * 3u] = position.x;
        vertex_norm[vertex * 3u + 1u] = position.y;
        vertex_norm[vertex * 3u + 2u] = position.z;
        let wx = f64_to_f32(f64_add(world_min.x, f64_mul(extent.x, position.x)));
        let wy = f64_to_f32(f64_add(world_min.y, f64_mul(extent.y, position.y)));
        let wz = f64_to_f32(f64_add(world_min.z, f64_mul(extent.z, position.z)));
        vertex_world[vertex * 3u] = wx;
        vertex_world[vertex * 3u + 1u] = wy;
        vertex_world[vertex * 3u + 2u] = wz;
        if is_infinite(wx) || is_infinite(wy) || is_infinite(wz) {
            atomicStore(&counters[C_OVERFLOW], 1u);
        }
    }
}

// Global vertex of the crossing lattice edge between cube corners a < b of
// the cell at `coords`: its owner cell's vertex base plus its rank among the
// owner's owned crossing edges.
fn vertex_id(coords: vec3<u32>, a: u32, b: u32) -> u32 {
    let pa = coords + CUBE_CORNERS[a];
    let pb = coords + CUBE_CORNERS[b];
    // Along an axis the edge does not extend, the lowest containing cell
    // starts one below (when there is one).
    let owner = pa - select(vec3<u32>(0u), vec3<u32>(1u), (pa == pb) & (pa != vec3<u32>(0u)));
    let la = pa - owner;
    let lb = pb - owner;
    let ca = la.x + 2u * la.y + 4u * la.z;
    let cb = lb.x + 2u * lb.y + 4u * lb.z;
    let position = EDGE_SLOT[ca * 8u + cb];
    let owner_cell = owner.x + params.cells.x * (owner.y + params.cells.y * owner.z);
    let entry = active_cells[cell_active[owner_cell]];
    return entry.z + countOneBits(entry.y & 0x7ffffu & ((1u << position) - 1u));
}

fn read_position(vertex: u32) -> D3 {
    return D3(vertex_norm[vertex * 3u], vertex_norm[vertex * 3u + 1u], vertex_norm[vertex * 3u + 2u]);
}

// `push_triangle`'s orientation test.
fn needs_swap(p0: D3, p1: D3, p2: D3, outward: D3) -> bool {
    return f64_lt(d3_dot(d3_cross(d3_sub(p1, p0), d3_sub(p2, p0)), outward), F64_ZERO);
}

fn face_mixed(corners: u32, face: vec4<u32>) -> bool {
    let a = (corners >> face.x) & 1u;
    let b = (corners >> face.y) & 1u;
    let c = (corners >> face.z) & 1u;
    return a != b || a != c;
}

fn on_grid_boundary(coords: vec3<u32>, code: u32) -> bool {
    let axis = code % 3u;
    if code >= 3u {
        return coords[axis] + 1u == params.cells[axis];
    }
    return coords[axis] == 0u;
}

// a / count for the tetrahedron corner counts 1, 2 and 3, exactly as f64
// division.
fn divide_by_count(v: D3, count: u32) -> D3 {
    if count == 1u {
        return v;
    }
    if count == 2u {
        return d3_div_pow2(v, 1024);
    }
    return D3(f64_div3(v.x), f64_div3(v.y), f64_div3(v.z));
}

// ---- f32 orientation filter -------------------------------------------
// A value with an absolute error bound against the exact real it stands
// for. The f32 sign decides `push_triangle`'s orientation test whenever
// |value| exceeds the f32 bound plus the CPU's own f64 rounding bound, so
// the f64 result has the same sign; otherwise the soft-f64 test runs.
struct Fe {
    v: f32,
    e: f32,
}

const FILTER_U: f32 = 1.1920929e-7; // 2^-23, above every f32 rounding unit
const FILTER_SLACK: f32 = 7.888609e-31; // 2^-100: flushed subnormals
const CPU_U: f32 = 3.5527137e-15; // 2^-48: 32 f64 units

var<private> filter_valid: bool;

// f64 words -> f32 by truncation (relative error below 2^-23). Values
// below the f32 normal range become 0 (covered by FILTER_SLACK); values
// above it invalidate the filter.
fn fe_in(x: vec2<u32>) -> Fe {
    let biased = i32((x.y >> 20u) & 0x7ffu);
    let exponent = biased - 1023 + 127;
    if exponent >= 255 {
        filter_valid = false;
        return Fe(0.0, 0.0);
    }
    if exponent <= 0 {
        return Fe(0.0, 0.0);
    }
    let bits = (x.y & 0x80000000u) | (u32(exponent) << 23u) | ((x.y & 0xfffffu) << 3u) | (x.x >> 29u);
    let v = bitcast<f32>(bits);
    return Fe(v, 2.0 * FILTER_U * abs(v));
}

fn fe_add(a: Fe, b: Fe) -> Fe {
    let v = a.v + b.v;
    return Fe(v, a.e + b.e + FILTER_U * (abs(a.v) + abs(b.v)));
}

fn fe_sub(a: Fe, b: Fe) -> Fe {
    let v = a.v - b.v;
    return Fe(v, a.e + b.e + FILTER_U * (abs(a.v) + abs(b.v)));
}

fn fe_mul(a: Fe, b: Fe) -> Fe {
    let v = a.v * b.v;
    return Fe(v, abs(a.v) * b.e + abs(b.v) * a.e + a.e * b.e + FILTER_U * abs(v));
}

// a / count for the corner counts 1, 2 and 3.
fn fe_mean(a: Fe, count: u32) -> Fe {
    if count == 1u {
        return a;
    }
    if count == 2u {
        return Fe(a.v * 0.5, a.e * 0.5);
    }
    let v = a.v * 0.33333334;
    return Fe(v, 0.34 * (a.e + FILTER_U * abs(a.v)) + FILTER_U * abs(v));
}

fn fe_mag(a: Fe) -> f32 {
    return abs(a.v) + a.e;
}

// 1: the f64 test keeps the order, 2: it swaps, 0: undecided.
fn orientation_filter(coords: vec3<u32>, corners4: vec4<u32>, mask: u32, inside_count: u32,
    q0: D3, q1: D3, q2: D3) -> u32 {
    filter_valid = true;
    var inside_x = Fe(0.0, 0.0);
    var inside_y = Fe(0.0, 0.0);
    var inside_z = Fe(0.0, 0.0);
    var outside_x = Fe(0.0, 0.0);
    var outside_y = Fe(0.0, 0.0);
    var outside_z = Fe(0.0, 0.0);
    for (var corner = 0u; corner < 4u; corner += 1u) {
        let p = normalized_corner(coords, corners4[corner]);
        let px = fe_in(p.x);
        let py = fe_in(p.y);
        let pz = fe_in(p.z);
        if ((mask >> corner) & 1u) != 0u {
            inside_x = fe_add(inside_x, px);
            inside_y = fe_add(inside_y, py);
            inside_z = fe_add(inside_z, pz);
        } else {
            outside_x = fe_add(outside_x, px);
            outside_y = fe_add(outside_y, py);
            outside_z = fe_add(outside_z, pz);
        }
    }
    let outside_count = 4u - inside_count;
    let ox = fe_mean(outside_x, outside_count);
    let oy = fe_mean(outside_y, outside_count);
    let oz = fe_mean(outside_z, outside_count);
    let ix = fe_mean(inside_x, inside_count);
    let iy = fe_mean(inside_y, inside_count);
    let iz = fe_mean(inside_z, inside_count);
    // Against the CPU's f64 outward (its own sums and divisions).
    var wx = fe_sub(ox, ix);
    var wy = fe_sub(oy, iy);
    var wz = fe_sub(oz, iz);
    wx.e += CPU_U * (fe_mag(ox) + fe_mag(ix));
    wy.e += CPU_U * (fe_mag(oy) + fe_mag(iy));
    wz.e += CPU_U * (fe_mag(oz) + fe_mag(iz));
    let p0x = fe_in(q0.x);
    let p0y = fe_in(q0.y);
    let p0z = fe_in(q0.z);
    let ax = fe_sub(fe_in(q1.x), p0x);
    let ay = fe_sub(fe_in(q1.y), p0y);
    let az = fe_sub(fe_in(q1.z), p0z);
    let bx = fe_sub(fe_in(q2.x), p0x);
    let by = fe_sub(fe_in(q2.y), p0y);
    let bz = fe_sub(fe_in(q2.z), p0z);
    let cx = fe_sub(fe_mul(ay, bz), fe_mul(az, by));
    let cy = fe_sub(fe_mul(az, bx), fe_mul(ax, bz));
    let cz = fe_sub(fe_mul(ax, by), fe_mul(ay, bx));
    let d = fe_add(fe_add(fe_mul(cx, wx), fe_mul(cy, wy)), fe_mul(cz, wz));
    // The CPU's f64 rounding of the same expression.
    let magnitude = fe_mag(wx) * (fe_mag(ay) * fe_mag(bz) + fe_mag(az) * fe_mag(by))
        + fe_mag(wy) * (fe_mag(az) * fe_mag(bx) + fe_mag(ax) * fe_mag(bz))
        + fe_mag(wz) * (fe_mag(ax) * fe_mag(by) + fe_mag(ay) * fe_mag(bx));
    let bound = 4.0 * d.e + CPU_U * magnitude + FILTER_SLACK;
    if !filter_valid || !(bound < 1.0e30) {
        return 0u;
    }
    if d.v > bound {
        return 1u;
    }
    if d.v < -bound {
        return 2u;
    }
    return 0u;
}

// One thread per triangle: `polygonize_tetrahedron` for the triangle's
// tetrahedron, emitting only this triangle.
@compute @workgroup_size(64)
fn emit_triangles(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let triangle = active_index(workgroup_id, local, workgroups);
    if triangle >= atomicLoad(&counters[C_TRIANGLES]) {
        return;
    }
    let entry = active_cells[find_cell(triangle, true)];
    let coords = cell_coords(entry.x);
    let corners = entry.y >> 24u;
    var tet = 0u;
    var first = entry.w;
    for (var t = 0u; t < params.loops.z; t += 1u) {
        let count = tet_triangles(corners, t);
        if triangle < first + count {
            tet = t;
            break;
        }
        first += count;
    }
    let mask = tet_mask(corners, tet);
    let inside_count = countOneBits(mask);
    let corners4 = TETRAHEDRA[tet];
    // Crossing vertices in TETRAHEDRON_EDGES order. Component writes rather
    // than a dynamically indexed local array, which FXC cannot address.
    var ids = vec4<u32>(0u);
    var count = 0u;
    for (var edge = 0u; edge < 6u; edge += 1u) {
        let pair = TETRAHEDRON_EDGES[edge];
        if ((mask >> pair.x) & 1u) != ((mask >> pair.y) & 1u) {
            let id = vertex_id(coords, corners4[pair.x], corners4[pair.y]);
            if count == 0u {
                ids.x = id;
            } else if count == 1u {
                ids.y = id;
            } else if count == 2u {
                ids.z = id;
            } else {
                ids.w = id;
            }
            count += 1u;
        }
    }
    // A single triangle, or [c00, c01, c11] then [c00, c11, c10] of a quad.
    var corner = vec3<u32>(0u, 1u, 2u);
    if count == 4u {
        var order = vec4<u32>(0u, 2u, 3u, 1u);
        if (mask & 1u) != 0u {
            order = vec4<u32>(0u, 1u, 3u, 2u);
        }
        corner = select(order.xzw, order.xyz, triangle == first);
    }
    let q0 = read_position(ids[corner.x]);
    let q1 = read_position(ids[corner.y]);
    let q2 = read_position(ids[corner.z]);
    let decided = orientation_filter(coords, corners4, mask, inside_count, q0, q1, q2);
    var swap = decided == 2u;
    if decided == 0u {
        var inside_center = D3(F64_ZERO, F64_ZERO, F64_ZERO);
        var outside_center = D3(F64_ZERO, F64_ZERO, F64_ZERO);
        var outside_count = 0u;
        for (var k = 0u; k < 4u; k += 1u) {
            let position = normalized_corner(coords, corners4[k]);
            if ((mask >> k) & 1u) != 0u {
                inside_center = d3_add(inside_center, position);
            } else {
                outside_center = d3_add(outside_center, position);
                outside_count += 1u;
            }
        }
        let outward = d3_sub(
            divide_by_count(outside_center, outside_count),
            divide_by_count(inside_center, inside_count),
        );
        swap = needs_swap(q0, q1, q2, outward);
    }
    triangles[triangle * 3u] = ids[corner.x];
    triangles[triangle * 3u + 1u] = select(ids[corner.y], ids[corner.z], swap);
    triangles[triangle * 3u + 2u] = select(ids[corner.z], ids[corner.y], swap);
}

fn tet_first_triangle(entry: vec4<u32>, tet: u32) -> u32 {
    let corners = entry.y >> 24u;
    var first = entry.w;
    for (var t = 0u; t < tet; t += 1u) {
        first += tet_triangles(corners, t);
    }
    return first;
}

// +1 when the tetrahedron's triangles traverse u -> v, -1 for v -> u.
fn segment_direction(entry: vec4<u32>, tet: u32, u: u32, v: u32) -> i32 {
    let first = tet_first_triangle(entry, tet);
    let count = tet_triangles(entry.y >> 24u, tet);
    for (var k = 0u; k < count; k += 1u) {
        let base = (first + k) * 3u;
        let t = vec3<u32>(triangles[base], triangles[base + 1u], triangles[base + 2u]);
        for (var e = 0u; e < 3u; e += 1u) {
            let p = t[e];
            let q = t[(e + 1u) % 3u];
            if p == u && q == v {
                return 1;
            }
            if p == v && q == u {
                return -1;
            }
        }
    }
    return 0;
}

// The two crossing edges of a mixed face, as global vertices.
fn face_segment(coords: vec3<u32>, corners: u32, face: vec4<u32>) -> vec2<u32> {
    let a = (corners >> face.x) & 1u;
    let b = (corners >> face.y) & 1u;
    let c = (corners >> face.z) & 1u;
    // Exactly two of the three face edges cross. (Branches rather than a
    // dynamically indexed local array, which miscompiled here.)
    if a == b {
        return vec2<u32>(vertex_id(coords, face.x, face.z), vertex_id(coords, face.y, face.z));
    }
    if a == c {
        return vec2<u32>(vertex_id(coords, face.x, face.y), vertex_id(coords, face.y, face.z));
    }
    return vec2<u32>(vertex_id(coords, face.x, face.y), vertex_id(coords, face.x, face.z));
}

// Orientation conflicts on faces shared by two tetrahedra: the interior
// faces of each active cell and its min-side cube faces.
@compute @workgroup_size(64)
fn face_conflicts(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let index = active_index(workgroup_id, local, workgroups);
    if index >= atomicLoad(&counters[C_ACTIVE]) {
        return;
    }
    let entry = active_cells[index];
    let coords = cell_coords(entry.x);
    let corners = entry.y >> 24u;
    var conflicts = 0u;
    var boundary = 0u;
    for (var tet = 0u; tet < params.loops.z; tet += 1u) {
        let count = tet_triangles(corners, tet);
        if count == 0u {
            continue;
        }
        // Grid-boundary faces carry a segment used once.
        for (var side = 0u; side < 2u; side += 1u) {
            let face = TET_FACES[tet * 2u + side];
            if on_grid_boundary(coords, face.w) && face_mixed(corners, face) {
                boundary += 1u;
            }
        }
        // Both quad triangles start at c00; the diagonal c00-c11 conflicts
        // when exactly one of them flipped, i.e. when their second (or
        // third) vertices agree.
        if count == 2u {
            let base = tet_first_triangle(entry, tet) * 3u;
            if triangles[base + 1u] == triangles[base + 4u] || triangles[base + 2u] == triangles[base + 5u] {
                conflicts += 1u;
            }
        }
    }
    if boundary != 0u {
        atomicAdd(&counters[C_BOUNDARY], boundary);
    }
    for (var f = 0u; f < 6u; f += 1u) {
        let face = INTERIOR_FACES[f];
        if !face_mixed(corners, face) {
            continue;
        }
        let segment = face_segment(coords, corners, face);
        let first = segment_direction(entry, face.w >> 4u, segment.x, segment.y);
        let second = segment_direction(entry, face.w & 0xfu, segment.x, segment.y);
        conflicts += select(0u, 1u, first == second);
    }
    for (var f = 0u; f < 6u; f += 1u) {
        let face = MIN_FACES[f];
        let axis = face.w >> 8u;
        if coords[axis] == 0u || !face_mixed(corners, face) {
            continue;
        }
        let neighbor = coords - vec3<u32>(vec3<bool>(axis == 0u, axis == 1u, axis == 2u));
        let neighbor_cell = neighbor.x + params.cells.x * (neighbor.y + params.cells.y * neighbor.z);
        let neighbor_entry = active_cells[cell_active[neighbor_cell]];
        let segment = face_segment(coords, corners, face);
        let first = segment_direction(entry, (face.w >> 4u) & 0xfu, segment.x, segment.y);
        let second = segment_direction(neighbor_entry, face.w & 0xfu, segment.x, segment.y);
        conflicts += select(0u, 1u, first == second);
    }
    if conflicts != 0u {
        atomicAdd(&counters[C_CONFLICTS], conflicts);
    }
}

fn f32_order_key(bits: u32) -> u32 {
    if (bits >> 31u) == 1u {
        return ~bits;
    }
    return bits | 0x80000000u;
}

// Lexicographic `total_cmp` order of two positions.
fn position_less(a: vec3<u32>, b: vec3<u32>) -> bool {
    for (var axis = 0u; axis < 3u; axis += 1u) {
        let ka = f32_order_key(a[axis]);
        let kb = f32_order_key(b[axis]);
        if ka != kb {
            return ka < kb;
        }
    }
    return false;
}

fn world_position(vertex: u32) -> vec3<u32> {
    return vec3<u32>(vertex_world[vertex * 3u], vertex_world[vertex * 3u + 1u], vertex_world[vertex * 3u + 2u]);
}

fn to_d3(p: vec3<u32>) -> D3 {
    return D3(f32_to_f64(p.x), f32_to_f64(p.y), f32_to_f64(p.z));
}

fn d3_abs_max(v: D3) -> vec2<u32> {
    return f64_max(f64_max(f64_abs(v.x), f64_abs(v.y)), f64_abs(v.z));
}

fn length_squared(v: D3) -> vec2<u32> {
    return d3_dot(v, v);
}

// `topology::triangle_is_degenerate_coordinates`.
// An f32 screen for `triangle_is_degenerate_coordinates`: with the
// power-of-two scaled edges, |n|^2 > 1e-6 * longest^2 in f32 implies the
// binary64 test's |n|^2 > 1e-12 * longest^2 (f32 rounding moves |n| by far
// less than 1e-3 * longest). Anything else runs the binary64 test.
fn clearly_non_degenerate(a: vec3<u32>, b: vec3<u32>, c: vec3<u32>) -> bool {
    let pa = bitcast<vec3<f32>>(a);
    let pb = bitcast<vec3<f32>>(b);
    let pc = bitcast<vec3<f32>>(c);
    let ab = pb - pa;
    let ac = pc - pa;
    let bc = pc - pb;
    let largest = max(max(abs(ab), abs(ac)), abs(bc));
    let maximum = max(max(largest.x, largest.y), largest.z);
    let exponent = (bitcast<u32>(maximum) >> 23u) & 0xffu;
    // Flushed subnormals stay below 2^-26 of the maximum; infinite or NaN
    // differences fail.
    if exponent < 30u || exponent >= 254u {
        return false;
    }
    let inverse = bitcast<f32>((254u - exponent) << 23u);
    let sab = ab * inverse;
    let sac = ac * inverse;
    let sbc = bc * inverse;
    let longest = max(max(dot(sab, sab), dot(sac, sac)), dot(sbc, sbc));
    let normal = cross(sab, sac);
    return dot(normal, normal) > 1.0e-6 * longest * longest;
}

@compute @workgroup_size(64)
fn degenerate(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let index = active_index(workgroup_id, local, workgroups);
    if index >= atomicLoad(&counters[C_TRIANGLES]) {
        return;
    }
    var a = world_position(triangles[index * 3u]);
    var b = world_position(triangles[index * 3u + 1u]);
    var c = world_position(triangles[index * 3u + 2u]);
    if clearly_non_degenerate(a, b, c) {
        return;
    }
    if position_less(b, a) {
        let t = a;
        a = b;
        b = t;
    }
    if position_less(c, b) {
        let t = b;
        b = c;
        c = t;
        if position_less(b, a) {
            let u = a;
            a = b;
            b = u;
        }
    }
    let pa = to_d3(a);
    let pb = to_d3(b);
    let pc = to_d3(c);
    var ab = d3_sub(pb, pa);
    var ac = d3_sub(pc, pa);
    var bc = d3_sub(pc, pb);
    let maximum = f64_max(f64_max(d3_abs_max(ab), d3_abs_max(ac)), d3_abs_max(bc));
    var is_degenerate = true;
    if !f64_is_zero(maximum) {
        // Every nonzero difference of f32 values is a normal binary64.
        let scale_exponent = i32((maximum.y >> 20u) & 0x7ffu);
        ab = d3_div_pow2(ab, scale_exponent);
        ac = d3_div_pow2(ac, scale_exponent);
        bc = d3_div_pow2(bc, scale_exponent);
        let longest = f64_max(f64_max(length_squared(ab), length_squared(ac)), length_squared(bc));
        let normal_squared = length_squared(d3_cross(ab, ac));
        let threshold = f64_mul(f64_mul(longest, longest), params.degenerate.xy);
        is_degenerate = !f64_lt(threshold, normal_squared);
    }
    if is_degenerate {
        atomicAdd(&counters[C_DEGENERATE], 1u);
    }
}

// ---- download packing ---------------------------------------------------
// Blocks of 64 triangles (one workgroup): the block's smallest vertex
// index, then every index as a u16 offset from it. A block whose indices
// span more than 16 bits sets C_PACK_OVERFLOW and the download falls back
// to the plain triangles.
var<workgroup> pack_min: atomic<u32>;
var<workgroup> pack_max: atomic<u32>;
var<workgroup> pack_offsets: array<u32, 192>;

@compute @workgroup_size(64)
fn pack_triangles(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    let triangle = block * 64u + local;
    let total = atomicLoad(&counters[C_TRIANGLES]);
    if local == 0u {
        atomicStore(&pack_min, 0xffffffffu);
        atomicStore(&pack_max, 0u);
    }
    workgroupBarrier();
    var ids = vec3<u32>(0u);
    let valid = triangle < total;
    if valid {
        ids = vec3<u32>(triangles[triangle * 3u], triangles[triangle * 3u + 1u], triangles[triangle * 3u + 2u]);
        atomicMin(&pack_min, min(min(ids.x, ids.y), ids.z));
        atomicMax(&pack_max, max(max(ids.x, ids.y), ids.z));
    }
    workgroupBarrier();
    let base = atomicLoad(&pack_min);
    let top = atomicLoad(&pack_max);
    let offsets = select(vec3<u32>(0u), ids - vec3<u32>(base), valid);
    pack_offsets[local * 3u] = offsets.x;
    pack_offsets[local * 3u + 1u] = offsets.y;
    pack_offsets[local * 3u + 2u] = offsets.z;
    if local == 0u && block * 64u < total {
        packed[block] = base;
        if top - base > 0xffffu {
            atomicStore(&counters[C_PACK_OVERFLOW], 1u);
        }
    }
    workgroupBarrier();
    // Triangles 2p and 2p+1: six u16 in three words.
    let pair = block * 32u + local;
    if local < 32u && 2u * pair < total {
        let o = local * 6u;
        let words = (params.caps.z + 63u) / 64u + pair * 3u;
        packed[words] = (pack_offsets[o] & 0xffffu) | (pack_offsets[o + 1u] << 16u);
        packed[words + 1u] = (pack_offsets[o + 2u] & 0xffffu) | (pack_offsets[o + 3u] << 16u);
        packed[words + 2u] = (pack_offsets[o + 4u] & 0xffffu) | (pack_offsets[o + 5u] << 16u);
    }
}

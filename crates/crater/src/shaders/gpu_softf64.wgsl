// Exact software IEEE-754 binary64 for WGSL, which has no f64. Values are
// their bit patterns as vec2<u32>(high word, low word); every operation
// rounds once to nearest-even exactly as the CPU's f64 arithmetic, with
// subnormals and signed zeros. Only finite operands are supported (the
// callers' inputs are finite; an overflowing result becomes infinity).
// Unsigned 64-bit integers use the same (high, low) layout.

fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.y + b.y;
    return vec2<u32>(a.x + b.x + select(0u, 1u, lo < a.y), lo);
}

fn u64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x - b.x - select(0u, 1u, a.y < b.y), a.y - b.y);
}

fn u64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

fn u64_is_zero(a: vec2<u32>) -> bool {
    return (a.x | a.y) == 0u;
}

fn u64_eq(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.x == b.x && a.y == b.y;
}

// Shifts by s < 64.
fn u64_shl(a: vec2<u32>, s: u32) -> vec2<u32> {
    if s == 0u {
        return a;
    }
    if s >= 32u {
        return vec2<u32>(a.y << (s - 32u), 0u);
    }
    return vec2<u32>((a.x << s) | (a.y >> (32u - s)), a.y << s);
}

fn u64_shr(a: vec2<u32>, s: u32) -> vec2<u32> {
    if s == 0u {
        return a;
    }
    if s >= 32u {
        return vec2<u32>(0u, a.x >> (s - 32u));
    }
    return vec2<u32>(a.x >> s, (a.y >> s) | (a.x << (32u - s)));
}

// Right shift by any amount; the lost bits are OR-ed into bit 0 (sticky).
fn u64_shr_jam(a: vec2<u32>, s: u32) -> vec2<u32> {
    if s == 0u {
        return a;
    }
    if s >= 64u {
        return vec2<u32>(0u, select(0u, 1u, !u64_is_zero(a)));
    }
    let kept = u64_shr(a, s);
    let lost = u64_sub(a, u64_shl(kept, s));
    return vec2<u32>(kept.x, kept.y | select(0u, 1u, !u64_is_zero(lost)));
}

fn u64_bitlen(a: vec2<u32>) -> u32 {
    if a.x != 0u {
        return 64u - countLeadingZeros(a.x);
    }
    return 32u - countLeadingZeros(a.y);
}

// Full 32 x 32 -> 64-bit product.
fn mul32(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xFFFFu;
    let a1 = a >> 16u;
    let b0 = b & 0xFFFFu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = p01 + p10;
    let mid_carry = select(0u, 0x10000u, mid < p01);
    let lo = p00 + (mid << 16u);
    let lo_carry = select(0u, 1u, lo < p00);
    return vec2<u32>(p11 + (mid >> 16u) + mid_carry + lo_carry, lo);
}

// Round-to-nearest-even of `m >> drop` for 1 <= drop <= 64.
fn u64_round_shift(m: vec2<u32>, drop: u32) -> vec2<u32> {
    var kept = vec2<u32>(0u, 0u);
    var rem = m;
    var half = vec2<u32>(0x80000000u, 0u);
    if drop < 64u {
        kept = u64_shr(m, drop);
        rem = u64_sub(m, u64_shl(kept, drop));
        half = u64_shl(vec2<u32>(0u, 1u), drop - 1u);
    }
    if u64_lt(half, rem) || (u64_eq(rem, half) && (kept.y & 1u) == 1u) {
        kept = u64_add(kept, vec2<u32>(0u, 1u));
    }
    return kept;
}

// (-1)^neg * m * 2^e with an integer significand m.
struct SoftF64 {
    neg: u32,
    e: i32,
    m: vec2<u32>,
}

fn f64_decode(bits: vec2<u32>) -> SoftF64 {
    let neg = bits.x >> 31u;
    let biased = (bits.x >> 20u) & 0x7FFu;
    var m = vec2<u32>(bits.x & 0xFFFFFu, bits.y);
    if biased == 0u {
        return SoftF64(neg, -1074, m);
    }
    m.x = m.x | 0x100000u;
    return SoftF64(neg, i32(biased) - 1075, m);
}

// Rounds (-1)^neg * m * 2^e once to binary64. A nonzero bit 0 may stand for
// jammed sticky bits as long as at least two bits are dropped (the callers
// guarantee it whenever they jam).
fn f64_round(neg: u32, e_in: i32, m_in: vec2<u32>) -> vec2<u32> {
    let sign = neg << 31u;
    if u64_is_zero(m_in) {
        return vec2<u32>(sign, 0u);
    }
    let len = i32(u64_bitlen(m_in));
    let top = e_in + len - 1;
    var drop = -1074 - e_in;
    if top >= -1022 {
        drop = len - 53;
    }
    var m = m_in;
    var e = e_in;
    if drop <= 0 {
        m = u64_shl(m, u32(-drop));
        e = e + drop;
    } else {
        if drop > 64 {
            return vec2<u32>(sign, 0u);
        }
        m = u64_round_shift(m, u32(drop));
        e = e + drop;
        if m.x == 0x200000u && m.y == 0u {
            m = vec2<u32>(0x100000u, 0u);
            e = e + 1;
        }
    }
    if m.x >= 0x100000u {
        let biased = e + 1075;
        if biased >= 2047 {
            return vec2<u32>(sign | 0x7FF00000u, 0u);
        }
        return vec2<u32>(sign | (u32(biased) << 20u) | (m.x & 0xFFFFFu), m.y);
    }
    return vec2<u32>(sign | m.x, m.y);
}

fn f64_neg(a: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x ^ 0x80000000u, a.y);
}

// |a| as an ordered unsigned integer (finite values).
fn f64_magnitude(a: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x & 0x7FFFFFFFu, a.y);
}

fn f64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    var x = f64_decode(a);
    var y = f64_decode(b);
    let x_zero = u64_is_zero(x.m);
    let y_zero = u64_is_zero(y.m);
    if x_zero && y_zero {
        return vec2<u32>((x.neg & y.neg) << 31u, 0u);
    }
    if x_zero {
        return b;
    }
    if y_zero {
        return a;
    }
    // Both significands to bit 62: 10 or more guard bits below 53.
    let sx = 63u - u64_bitlen(x.m);
    x.m = u64_shl(x.m, sx);
    x.e = x.e - i32(sx);
    let sy = 63u - u64_bitlen(y.m);
    y.m = u64_shl(y.m, sy);
    y.e = y.e - i32(sy);
    var big = x;
    var small = y;
    if y.e > x.e || (y.e == x.e && u64_lt(x.m, y.m)) {
        big = y;
        small = x;
    }
    let aligned = u64_shr_jam(small.m, u32(big.e - small.e));
    var m: vec2<u32>;
    if big.neg == small.neg {
        m = u64_add(big.m, aligned);
    } else {
        m = u64_sub(big.m, aligned);
        if u64_is_zero(m) {
            return vec2<u32>(0u, 0u);
        }
    }
    return f64_round(big.neg, big.e, m);
}

fn f64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return f64_add(a, f64_neg(b));
}

fn f64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let x = f64_decode(a);
    let y = f64_decode(b);
    let neg = x.neg ^ y.neg;
    if u64_is_zero(x.m) || u64_is_zero(y.m) {
        return vec2<u32>(neg << 31u, 0u);
    }
    let ll = mul32(x.m.y, y.m.y);
    let lh = mul32(x.m.y, y.m.x);
    let hl = mul32(x.m.x, y.m.y);
    let hh = mul32(x.m.x, y.m.x);
    var w1 = ll.x;
    var c1 = 0u;
    w1 = w1 + lh.y;
    c1 = c1 + select(0u, 1u, w1 < lh.y);
    w1 = w1 + hl.y;
    c1 = c1 + select(0u, 1u, w1 < hl.y);
    var w2 = hh.y;
    var c2 = 0u;
    w2 = w2 + lh.x;
    c2 = c2 + select(0u, 1u, w2 < lh.x);
    w2 = w2 + hl.x;
    c2 = c2 + select(0u, 1u, w2 < hl.x);
    w2 = w2 + c1;
    c2 = c2 + select(0u, 1u, w2 < c1);
    let high = vec2<u32>(hh.x + c2, w2);
    let low = vec2<u32>(w1, ll.y);
    if u64_is_zero(high) {
        return f64_round(neg, x.e + y.e, low);
    }
    // At most 106 bits: keep the top 64, jam the rest.
    let s = u64_bitlen(high);
    var m = u64_shl(high, 64u - s);
    let kept = u64_shr(low, s);
    m = vec2<u32>(m.x | kept.x, m.y | kept.y);
    if !u64_is_zero(u64_sub(low, u64_shl(kept, s))) {
        m.y = m.y | 1u;
    }
    return f64_round(neg, x.e + y.e + i32(s), m);
}

// `f64_add` and `f64_mul` with a short path for normal operands and a
// normal result: fixed guard fields instead of the general renormalization
// and rounding shifts, so fewer dependent steps per operation (the
// closest-triangle ties' replay is one thread's chain of them). Zeros,
// subnormals, overflow and exact cancellation take the general routines.

// The significand of a normal value with its hidden bit at bit 52 + s.
fn f64_significand_at(bits: vec2<u32>, s: u32) -> vec2<u32> {
    let high = (bits.x & 0xFFFFFu) | 0x100000u;
    return vec2<u32>((high << s) | (bits.y >> (32u - s)), bits.y << s);
}

fn f64_add_fast(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    var big = a;
    var small = b;
    if u64_lt(f64_magnitude(a), f64_magnitude(b)) {
        big = b;
        small = a;
    }
    let big_exponent = (big.x >> 20u) & 0x7FFu;
    let small_exponent = (small.x >> 20u) & 0x7FFu;
    // A zero or subnormal operand (the smaller), or a non-finite one.
    if small_exponent == 0u || big_exponent == 0x7FFu {
        return f64_add(a, b);
    }
    // Hidden bits at 62: ten guard bits, and a sticky bit when the smaller
    // operand is shifted out further.
    let x = f64_significand_at(big, 10u);
    let y = u64_shr_jam(f64_significand_at(small, 10u), big_exponent - small_exponent);
    var e = big_exponent;
    var m: vec2<u32>;
    if ((a.x ^ b.x) & 0x80000000u) == 0u {
        m = u64_add(x, y);
        if m.x >= 0x80000000u {
            m = vec2<u32>(m.x >> 1u, (m.y >> 1u) | (m.x << 31u) | (m.y & 1u));
            e = e + 1u;
        }
    } else {
        m = u64_sub(x, y);
        if u64_is_zero(m) {
            return f64_add(a, b);
        }
        // Back to bit 62 (exact: a shifted-out smaller operand leaves at
        // most one leading zero, which moves the sticky bit to bit 1).
        let shift = 63u - u64_bitlen(m);
        if shift >= e {
            return f64_add(a, b);
        }
        m = u64_shl(m, shift);
        e = e - shift;
    }
    let rest = m.y & 0x3FFu;
    var kept = vec2<u32>(m.x >> 10u, (m.y >> 10u) | (m.x << 22u));
    if rest > 0x200u || (rest == 0x200u && (kept.y & 1u) == 1u) {
        kept = u64_add(kept, vec2<u32>(0u, 1u));
        if kept.x == 0x200000u {
            kept = vec2<u32>(0x100000u, 0u);
            e = e + 1u;
        }
    }
    if e >= 0x7FFu {
        return f64_add(a, b);
    }
    return vec2<u32>((big.x & 0x80000000u) | (e << 20u) | (kept.x & 0xFFFFFu), kept.y);
}

fn f64_mul_fast(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let ea = (a.x >> 20u) & 0x7FFu;
    let eb = (b.x >> 20u) & 0x7FFu;
    if ea == 0u || eb == 0u || ea == 0x7FFu || eb == 0x7FFu {
        return f64_mul(a, b);
    }
    // Hidden bits at 63: the product's top bit is 126 or 127.
    let x = f64_significand_at(a, 11u);
    let y = f64_significand_at(b, 11u);
    let ll = mul32(x.y, y.y);
    let lh = mul32(x.y, y.x);
    let hl = mul32(x.x, y.y);
    let hh = mul32(x.x, y.x);
    var w1 = ll.x;
    var c1 = 0u;
    w1 = w1 + lh.y;
    c1 = c1 + select(0u, 1u, w1 < lh.y);
    w1 = w1 + hl.y;
    c1 = c1 + select(0u, 1u, w1 < hl.y);
    var w2 = hh.y;
    var c2 = 0u;
    w2 = w2 + lh.x;
    c2 = c2 + select(0u, 1u, w2 < lh.x);
    w2 = w2 + hl.x;
    c2 = c2 + select(0u, 1u, w2 < hl.x);
    w2 = w2 + c1;
    c2 = c2 + select(0u, 1u, w2 < c1);
    let high = vec2<u32>(hh.x + c2, w2);
    let sticky = (w1 | ll.y) != 0u;
    var e = i32(ea + eb) - 1023;
    var kept: vec2<u32>;
    var rest: u32;
    var half: u32;
    if high.x >= 0x80000000u {
        kept = vec2<u32>(high.x >> 11u, (high.y >> 11u) | (high.x << 21u));
        rest = high.y & 0x7FFu;
        half = 0x400u;
        e = e + 1;
    } else {
        kept = vec2<u32>(high.x >> 10u, (high.y >> 10u) | (high.x << 22u));
        rest = high.y & 0x3FFu;
        half = 0x200u;
    }
    if rest > half || (rest == half && (sticky || (kept.y & 1u) == 1u)) {
        kept = u64_add(kept, vec2<u32>(0u, 1u));
        if kept.x == 0x200000u {
            kept = vec2<u32>(0x100000u, 0u);
            e = e + 1;
        }
    }
    if e < 1 || e >= 2047 {
        return f64_mul(a, b);
    }
    return vec2<u32>(((a.x ^ b.x) & 0x80000000u) | (u32(e) << 20u) | (kept.x & 0xFFFFFu), kept.y);
}

// One 20-bit quotient digit: (r * 2^20) / y for 0 <= r < y, 2^52 <= y < 2^53.
// An f32 estimate (within a few units: both operands carry 24 bits) is
// corrected exactly in integer arithmetic, so the digit and the new
// remainder are exact whatever the f32 division's accuracy.
struct DivDigit {
    digit: u32,
    remainder: vec2<u32>,
}

fn f64_div_digit(r: vec2<u32>, y: vec2<u32>) -> DivDigit {
    let rf = f32(r.x) * 4294967296.0 + f32(r.y);
    let yf = f32(y.x) * 4294967296.0 + f32(y.y);
    var digit = u32(clamp(floor(rf / yf * 1048576.0), 0.0, 1048575.0));
    // n = r << 20 in three words.
    let n0 = r.y << 20u;
    let n1 = (r.y >> 12u) | (r.x << 20u);
    let n2 = r.x >> 12u;
    // p = digit * y.
    let low = mul32(digit, y.y);
    let high = mul32(digit, y.x);
    let p1 = low.x + high.y;
    let p2 = high.x + select(0u, 1u, p1 < low.x);
    // s = n - p, two's complement in three words.
    var s0 = n0 - low.y;
    let borrow0 = select(0u, 1u, n0 < low.y);
    var s1 = n1 - p1 - borrow0;
    let borrow1 = select(0u, 1u, n1 < p1 || (n1 == p1 && borrow0 == 1u));
    var s2 = n2 - p2 - borrow1;
    // Too large a digit: add y back.
    loop {
        if (s2 & 0x80000000u) == 0u {
            break;
        }
        let t0 = s0 + y.y;
        let carry0 = select(0u, 1u, t0 < s0);
        let t1 = s1 + y.x + carry0;
        let carry1 = select(0u, 1u, t1 < s1 || (t1 == s1 && carry0 == 1u));
        s0 = t0;
        s1 = t1;
        s2 = s2 + carry1;
        digit -= 1u;
    }
    // Too small a digit: subtract y.
    loop {
        if s2 == 0u && (s1 < y.x || (s1 == y.x && s0 < y.y)) {
            break;
        }
        let borrow = select(0u, 1u, s0 < y.y);
        let t1 = s1 - y.x - borrow;
        let carry1 = select(0u, 1u, s1 < y.x || (s1 == y.x && borrow == 1u));
        s0 = s0 - y.y;
        s1 = t1;
        s2 = s2 - carry1;
        digit += 1u;
    }
    return DivDigit(digit, vec2<u32>(s1, s0));
}

// a / b for a nonzero b: the leading quotient bit, three 20-bit digits,
// then the remainder as sticky (61 bits, jammed below at least 8 dropped).
fn f64_div(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    var x = f64_decode(a);
    var y = f64_decode(b);
    let neg = x.neg ^ y.neg;
    if u64_is_zero(x.m) {
        return vec2<u32>(neg << 31u, 0u);
    }
    let sx = 53u - u64_bitlen(x.m);
    x.m = u64_shl(x.m, sx);
    x.e = x.e - i32(sx);
    let sy = 53u - u64_bitlen(y.m);
    y.m = u64_shl(y.m, sy);
    y.e = y.e - i32(sy);
    var e = x.e - y.e;
    // x.m / y.m in [1/2, 2): scale so the leading quotient bit is 1, then
    // r = x.m - y.m (or 2 x.m - y.m) < y.m.
    var r = x.m;
    if u64_lt(r, y.m) {
        r = u64_shl(r, 1u);
        e = e - 1;
    }
    r = u64_sub(r, y.m);
    // One inlined digit in a loop with an opaque trip count (x.m < 2^54, so
    // the high word's bit 31 is 0): FXC inlines and unrolls everything else.
    var q = vec2<u32>(0u, 1u);
    for (var i = 0u; i < 3u + (x.m.x >> 31u); i += 1u) {
        let digit = f64_div_digit(r, y.m);
        q = u64_shl(q, 20u);
        q.y = q.y | digit.digit;
        r = digit.remainder;
    }
    if !u64_is_zero(r) {
        q.y = q.y | 1u;
    }
    return f64_round(neg, e - 60, q);
}

// Exact widening of an f32 bit pattern.
fn f64_from_f32_bits(bits: u32) -> vec2<u32> {
    let sign = bits & 0x80000000u;
    let biased = (bits >> 23u) & 0xFFu;
    let fraction = bits & 0x7FFFFFu;
    if biased == 0u {
        if fraction == 0u {
            return vec2<u32>(sign, 0u);
        }
        let len = 32u - countLeadingZeros(fraction);
        let m = u64_shl(vec2<u32>(0u, fraction), 53u - len);
        let exponent = u32(i32(len) - 150 + 1023);
        return vec2<u32>(sign | (exponent << 20u) | (m.x & 0xFFFFFu), m.y);
    }
    return vec2<u32>(sign | ((biased + 896u) << 20u) | (fraction >> 3u), fraction << 29u);
}

fn f64_from_u32(value: u32) -> vec2<u32> {
    return f64_round(0u, 0, vec2<u32>(0u, value));
}

// Round-to-nearest-even narrowing to an f32 bit pattern (`as f32`).
fn f32_bits_from_f64(a: vec2<u32>) -> u32 {
    let x = f64_decode(a);
    let sign = x.neg << 31u;
    if u64_is_zero(x.m) {
        return sign;
    }
    let len = i32(u64_bitlen(x.m));
    let top = x.e + len - 1;
    var drop = -149 - x.e;
    if top >= -126 {
        drop = len - 24;
    }
    var m = x.m;
    var e = x.e;
    if drop <= 0 {
        m = u64_shl(m, u32(-drop));
        e = e + drop;
    } else {
        if drop > 64 {
            return sign;
        }
        m = u64_round_shift(m, u32(drop));
        e = e + drop;
    }
    var k = m.y;
    if k == 0x1000000u {
        k = 0x800000u;
        e = e + 1;
    }
    if k >= 0x800000u {
        let biased = e + 150;
        if biased >= 255 {
            return sign | 0x7F800000u;
        }
        return sign | (u32(biased) << 23u) | (k & 0x7FFFFFu);
    }
    return sign | k;
}

// floor(a) as a two's-complement i64 (high, low), and whether it is finite
// with |floor(a)| <= 2^53 (the CPU voxel-coordinate range).
struct SoftFloor {
    ok: bool,
    value: vec2<u32>,
}

fn f64_floor_i64(a: vec2<u32>) -> SoftFloor {
    if ((a.x >> 20u) & 0x7FFu) == 0x7FFu {
        return SoftFloor(false, vec2<u32>(0u, 0u));
    }
    let x = f64_decode(a);
    if u64_is_zero(x.m) {
        return SoftFloor(true, vec2<u32>(0u, 0u));
    }
    var integer = vec2<u32>(0u, 0u);
    var fractional = false;
    if x.e >= 0 {
        if x.e >= 2 {
            return SoftFloor(false, vec2<u32>(0u, 0u));
        }
        integer = u64_shl(x.m, u32(x.e));
    } else {
        let s = u32(-x.e);
        if s >= 64u {
            fractional = true;
        } else {
            integer = u64_shr(x.m, s);
            fractional = !u64_is_zero(u64_sub(x.m, u64_shl(integer, s)));
        }
    }
    if x.neg == 1u && fractional {
        integer = u64_add(integer, vec2<u32>(0u, 1u));
    }
    if u64_lt(vec2<u32>(0x200000u, 0u), integer) {
        return SoftFloor(false, vec2<u32>(0u, 0u));
    }
    if x.neg == 1u {
        integer = u64_sub(vec2<u32>(0u, 0u), integer);
    }
    return SoftFloor(true, integer);
}

// Three-word (96-bit, two's complement) helpers of the square root:
// .x is the high word.
fn u96_add(a: vec3<u32>, b: vec3<u32>) -> vec3<u32> {
    let z = a.z + b.z;
    let carry0 = select(0u, 1u, z < a.z);
    let y = a.y + b.y + carry0;
    let carry1 = select(0u, 1u, y < a.y || (y == a.y && carry0 == 1u));
    return vec3<u32>(a.x + b.x + carry1, y, z);
}

fn u96_sub(a: vec3<u32>, b: vec3<u32>) -> vec3<u32> {
    let borrow0 = select(0u, 1u, a.z < b.z);
    let borrow1 = select(0u, 1u, a.y < b.y || (a.y == b.y && borrow0 == 1u));
    return vec3<u32>(a.x - b.x - borrow1, a.y - b.y - borrow0, a.z - b.z);
}

fn u96_negative(a: vec3<u32>) -> bool {
    return (a.x & 0x80000000u) != 0u;
}

fn u96_lt(a: vec3<u32>, b: vec3<u32>) -> bool {
    return a.x < b.x || (a.x == b.x && (a.y < b.y || (a.y == b.y && a.z < b.z)));
}

fn u96_from_u64(a: vec2<u32>) -> vec3<u32> {
    return vec3<u32>(0u, a.x, a.y);
}

// a * d for a 64-bit a and a 32-bit d (the product below 2^96).
fn u96_mul_u32(a: vec2<u32>, d: u32) -> vec3<u32> {
    let low = mul32(a.y, d);
    let high = mul32(a.x, d);
    let middle = low.x + high.y;
    return vec3<u32>(high.x + select(0u, 1u, middle < low.x), middle, low.y);
}

fn u96_to_f32(a: vec3<u32>) -> f32 {
    return (f32(a.x) * 4294967296.0 + f32(a.y)) * 4294967296.0 + f32(a.z);
}

// One 20-bit root digit: with root s and remainder r = n - s^2 of the
// radicand so far, brings down 40 radicand bits c (r * 2^40 + c) and finds
// the largest x = s * 2^20 + d with x^2 <= n * 2^40 + c, returning x and
// its remainder. An f32 estimate (refined once against d's own square) is
// corrected exactly in integer arithmetic.
struct RootDigit {
    root: vec2<u32>,
    remainder: vec3<u32>,
}

fn f64_sqrt_digit(s: vec2<u32>, r: vec3<u32>, c: vec2<u32>) -> RootDigit {
    // r * 2^40 + c (r < 2^57 here, so it fits).
    let widened = vec3<u32>(
        (r.y << 8u) | (r.z >> 24u),
        r.z << 8u,
        0u,
    );
    let n = u96_add(widened, vec3<u32>(0u, c.x, c.y));
    // b = 2 s 2^20.
    let b = u64_shl(s, 21u);
    let nf = u96_to_f32(n);
    let bf = f32(b.x) * 4294967296.0 + f32(b.y);
    let first = clamp(floor(nf / bf), 0.0, 1048575.0);
    var d = u32(clamp(floor(nf / (bf + first)), 0.0, 1048575.0));
    var x = u64_add(u64_shl(s, 20u), vec2<u32>(0u, d));
    // n - d (b + d) = (r 2^40 + c) - (x^2 - s^2 2^40).
    var rest = u96_sub(n, u96_mul_u32(u64_add(b, vec2<u32>(0u, d)), d));
    loop {
        if !u96_negative(rest) {
            break;
        }
        // x -> x - 1: the remainder grows by 2x - 1.
        rest = u96_add(rest, u96_from_u64(u64_sub(u64_shl(x, 1u), vec2<u32>(0u, 1u))));
        x = u64_sub(x, vec2<u32>(0u, 1u));
    }
    loop {
        // x -> x + 1 while (x + 1)^2 fits: the remainder exceeds 2x.
        let step = u96_from_u64(u64_add(u64_shl(x, 1u), vec2<u32>(0u, 1u)));
        if u96_lt(rest, step) {
            break;
        }
        rest = u96_sub(rest, step);
        x = u64_add(x, vec2<u32>(0u, 1u));
    }
    return RootDigit(x, rest);
}

// Correctly rounded square root of a non-negative finite value (a zero
// returns itself): y = floor(sqrt(m * 2^56)) has 55 bits for a 53- or
// 54-bit significand m with an even exponent: 15 bits from the radicand's
// top 30, then two 20-bit digits; the remainder is the sticky bit below the
// two rounded-off ones.
fn f64_sqrt(a: vec2<u32>) -> vec2<u32> {
    let x = f64_decode(a);
    if u64_is_zero(x.m) {
        return a;
    }
    let s = 53u - u64_bitlen(x.m);
    var m = u64_shl(x.m, s);
    var e = x.e - i32(s);
    if (e & 1) != 0 {
        m = u64_shl(m, 1u);
        e = e - 1;
    }
    // m * 2^56: bits 109..80 are m >> 24, bits 79..40 are (m mod 2^24) 2^16,
    // bits 39..0 are zero.
    let top = (m.x << 8u) | (m.y >> 24u);
    var root = min(u32(sqrt(f32(top))), 32767u);
    loop {
        if root * root <= top {
            break;
        }
        root -= 1u;
    }
    loop {
        if (root + 1u) * (root + 1u) > top {
            break;
        }
        root += 1u;
    }
    var digit = RootDigit(vec2<u32>(0u, root), vec3<u32>(0u, 0u, top - root * root));
    // One inlined digit step, opaque trip count (m < 2^54).
    for (var i = 0u; i < 2u + (m.x >> 31u); i += 1u) {
        var chunk = vec2<u32>(0u, 0u);
        if i == 0u {
            chunk = vec2<u32>((m.y >> 16u) & 0xFFu, m.y << 16u);
        }
        digit = f64_sqrt_digit(digit.root, digit.remainder, chunk);
    }
    var y = digit.root;
    if digit.remainder.x != 0u || digit.remainder.y != 0u || digit.remainder.z != 0u {
        y.y = y.y | 1u;
    }
    // e - 56 is even: the shift halves it exactly.
    return f64_round(0u, (e - 56) >> 1u, y);
}

// Binary64 addition without branches, for zero or normal operands with a
// zero or normal sum: the same steps as `f64_add_fast` (significands at bit
// 62, the smaller shifted with a sticky bit, ten guard bits, round to
// nearest even) with every case computed and selected, so threads of a
// group that take different cases do not wait for each other. `ok` is false
// for a subnormal or non-finite operand or a sum that would be subnormal or
// overflow; `value` is then meaningless and the caller takes `f64_add`.
struct F64Sum {
    value: vec2<u32>,
    ok: bool,
}

// (h, l) >> s with every shifted-out bit jammed into bit 0, for any s.
fn u64_shr_jam_flat(a: vec2<u32>, s: u32) -> vec2<u32> {
    let k = s & 31u;
    let back = (32u - k) & 31u;
    let aligned = k == 0u;
    // s < 32.
    let near_lo = (a.y >> k) | select(a.x << back, 0u, aligned);
    let near_sticky = !aligned & ((a.y << back) != 0u);
    // 32 <= s < 64.
    let far_sticky = (a.y != 0u) | (!aligned & ((a.x << back) != 0u));
    // s >= 64.
    let gone_sticky = (a.x | a.y) != 0u;
    let near = s < 32u;
    let far = s < 64u;
    let sticky = select(select(gone_sticky, far_sticky, far), near_sticky, near);
    return vec2<u32>(
        select(0u, a.x >> k, near),
        select(select(0u, a.x >> k, far), near_lo, near) | select(0u, 1u, sticky),
    );
}

// (h, l) << s for s < 64.
fn u64_shl_flat(a: vec2<u32>, s: u32) -> vec2<u32> {
    let k = s & 31u;
    let back = (32u - k) & 31u;
    let near = s < 32u;
    let near_hi = (a.x << k) | select(a.y >> back, 0u, k == 0u);
    return vec2<u32>(select(a.y << k, near_hi, near), select(0u, a.y << k, near));
}

fn f64_add_normal(a: vec2<u32>, b: vec2<u32>) -> F64Sum {
    let swap = u64_lt(f64_magnitude(a), f64_magnitude(b));
    let big = select(a, b, swap);
    let small = select(b, a, swap);
    let big_e = (big.x >> 20u) & 0x7FFu;
    let small_e = (small.x >> 20u) & 0x7FFu;
    let big_zero = u64_is_zero(f64_magnitude(big));
    let small_zero = u64_is_zero(f64_magnitude(small));
    var ok = ((big_e != 0u) | big_zero) & (big_e != 0x7FFu) & ((small_e != 0u) | small_zero);
    // Significands with the hidden bit at 62 (the smaller one 0 when zero).
    let x = f64_significand_at(big, 10u);
    let y = u64_shr_jam_flat(
        select(f64_significand_at(small, 10u), vec2<u32>(0u), small_zero),
        big_e - small_e,
    );
    let same = ((a.x ^ b.x) & 0x80000000u) == 0u;
    // Same signs: x + y, back to bit 62 (jamming) on a carry into bit 63.
    let sum = u64_add(x, y);
    let carry = sum.x >= 0x80000000u;
    let added = select(
        sum,
        vec2<u32>(sum.x >> 1u, (sum.y >> 1u) | (sum.x << 31u) | (sum.y & 1u)),
        carry,
    );
    // Opposite signs: x - y, back to bit 62 (exact: a shifted-out smaller
    // operand leaves at most one leading zero, which moves the sticky bit to
    // bit 1, still below the guard field).
    let difference = u64_sub(x, y);
    let cancelled = u64_is_zero(difference);
    let leading = select(
        countLeadingZeros(difference.x),
        32u + countLeadingZeros(difference.y),
        difference.x == 0u,
    );
    let shift = min(leading, 64u) - 1u;
    ok = ok & (same | cancelled | big_zero | (shift < big_e));
    let m = select(u64_shl_flat(difference, min(shift, 63u)), added, same);
    var e = select(big_e - shift, big_e + select(0u, 1u, carry), same);
    // Round the ten guard bits to nearest even.
    let rest = m.y & 0x3FFu;
    let kept_lo = (m.y >> 10u) | (m.x << 22u);
    let up = (rest > 0x200u) | ((rest == 0x200u) & ((kept_lo & 1u) == 1u));
    let rounded_lo = kept_lo + select(0u, 1u, up);
    var rounded_hi = (m.x >> 10u) + select(0u, 1u, up & (rounded_lo == 0u));
    let overflow = rounded_hi == 0x200000u;
    rounded_hi = select(rounded_hi, 0x100000u, overflow);
    e = e + select(0u, 1u, overflow);
    // An exact zero only from opposite signs: a + a has x - y = 0 too, and
    // must still decline when 2a overflows.
    ok = ok & (big_zero | (cancelled & !same) | (e < 0x7FFu));
    var value = vec2<u32>((big.x & 0x80000000u) | (e << 20u) | (rounded_hi & 0xFFFFFu), rounded_lo);
    // x + (-x) is +0; +-0 + +-0 is -0 only when both are.
    value = select(value, vec2<u32>(0u), cancelled & !same);
    value = select(value, vec2<u32>(a.x & b.x & 0x80000000u, 0u), big_zero);
    return F64Sum(value, ok);
}

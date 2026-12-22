// Preview-only entry points appended to gpu_harmonic_small.wgsl.
// A dot is a left fold over rounded row products. Keep every rounding
// point, including ties. A pairwise reduction would change the CG path.
fn preview_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let ea = (a.x >> 20u) & 0x7ffu;
    let eb = (b.x >> 20u) & 0x7ffu;
    if ea != 0u && ea != 0x7ffu && ea > eb {
        let gap = ea - eb;
        // Even the lower neighbour of a power of two is at least half
        // an ulp away. A subnormal has effective biased exponent one.
        if gap >= 56u || (gap >= 55u && eb != 0u) {
            return a;
        }
        if eb != 0u && gap < 32u {
            // In units of ulp(a), |b| = q + tail * 2^-32 exactly.
            let hi = (b.x & 0xfffffu) | 0x100000u;
            let q = vec2<u32>(hi >> gap, (b.y >> gap) | (hi << (32u - gap)));
            let tail = b.y << (32u - gap);
            // Parity of a +/- q is the XOR of the two low bits.
            let odd = (a.y ^ q.y) & 1u;
            let up = select(0u, 1u, (tail | odd) > 0x80000000u);
            let delta = u64_add(q, vec2<u32>(0u, up));
            let subtract = ((a.x ^ b.x) & 0x80000000u) != 0u;
            let candidate = select(u64_add(a, delta), u64_sub(a, delta), subtract);
            // Interior values have equal spacing on both sides. Exclude
            // powers of two and crossings, including subtraction that
            // would round back up to the lower boundary at this spacing.
            if ((candidate.x ^ a.x) < 0x100000u) && ((candidate.x & 0xfffffu) | candidate.y) != 0u {
                return candidate;
            }
        }
    }
    if eb == 0u && (b.x & 0xfffffu) == 0u && b.y == 0u && ea != 0x7ffu {
        if (a.x & 0x7fffffffu) == 0u && a.y == 0u {
            return vec2<u32>(a.x & b.x, 0u);
        }
        return a;
    }
    let normal = f64_add_normal(a, b);
    if normal.ok { return normal.value; }
    return hadd(a, b);
}

var<workgroup> preview_status: u32;
var<workgroup> preview_tiles: array<vec2<u32>, 1024>;
var<workgroup> preview_dots: array<vec2<u32>, 2>;

// A prediction may only choose the spacing to try. It cannot accept a
// result. Each f32 estimate is a truncated normal value or +0. At most
// 1025 estimates of magnitude below 2^100 are added, so no f32 infinities.
fn preview_estimate(x: vec2<u32>) -> f32 {
    let exp_bits = (x.x >> 20u) & 0x7ffu;
    if exp_bits < 905u || exp_bits > 1122u { return 0.0; }
    let fraction = (x.x & 0xfffffu) << 3u;
    return bitcast<f32>((x.x & 0x80000000u) | ((exp_bits - 896u) << 23u) | fraction);
}

struct PreviewChunk {
    increment: vec2<u32>,
    odd_fix: i32,
    lower: u32,
    upper: u32,
}

var<workgroup> preview_estimates: array<f32, 128>;
var<workgroup> preview_octets: array<f32, 16>;
var<workgroup> preview_chunks: array<PreviewChunk, 128>;

// Work in units of ulp(start), with start a normal binary64 in one fixed
// sign/exponent bin. A row's rounded integer increment is independent of
// the incoming significand except for exact halves. At the first tie both
// possible parities become even, so a single +/-1 records the difference
// in increments between an odd start and our assumed even start.
fn preview_chunk(guess: f32, begin: u32, end: u32) -> PreviewChunk {
    let invalid = PreviewChunk(vec2<u32>(0u), 0, 1u, 0u);
    let encoded = bitcast<u32>(guess);
    let biased = (encoded >> 23u) & 255u;
    if biased == 0u || biased == 255u { return invalid; }
    let ea = biased + 896u;
    let header = (encoded & 0x80000000u) | (ea << 20u);
    var increment = vec2<u32>(0u);
    var odd_fix = 0;
    var low = 0;
    var high = 0;
    for (var i = begin; i < end; i++) {
        let b = preview_tiles[i];
        let eb = (b.x >> 20u) & 0x7ffu;
        if eb == 0u && ((b.x & 0xfffffu) | b.y) == 0u { continue; }
        if eb == 0u || eb >= ea { return invalid; }
        let gap = ea - eb;
        if gap >= 54u { continue; }
        let m = (b.x & 0xfffffu) | 0x100000u;
        var q = vec2<u32>(0u);
        var tail = 0u;
        if gap < 32u {
            q = vec2<u32>(m >> gap, (b.y >> gap) | (m << (32u - gap)));
            tail = b.y << (32u - gap);
        } else if gap == 32u {
            q.y = m;
            tail = b.y;
        } else {
            let extra = gap - 32u;
            q.y = m >> extra;
            tail = (m << (32u - extra)) | select(0u, 1u, b.y != 0u);
        }
        let subtract = ((header ^ b.x) & 0x80000000u) != 0u;
        let up = (tail | ((increment.y ^ q.y) & 1u)) > 0x80000000u;
        if odd_fix == 0 && tail == 0x80000000u {
            odd_fix = select(1, -1, subtract != up);
        }
        let delta = u64_add(q, vec2<u32>(0u, select(0u, 1u, up)));
        increment = select(u64_add(increment, delta), u64_sub(increment, delta), subtract);
        // Each magnitude is <= 2^52 increments, only eight terms. The
        // signed cumulative increment always fits in two words.
        let signed_high = bitcast<i32>(increment.x);
        low = min(low, signed_high);
        high = max(high, signed_high);
    }
    // Adding the incoming low word and a possible +/-1 correction changes
    // the measured high word by -1..+2 at most. Reject near either bin
    // edge so every intermediate rounded neighbour has the same spacing.
    let lower = 2 - low;
    let upper = 0xffffd - high;
    if lower > upper { return invalid; }
    return PreviewChunk(increment, odd_fix, header | u32(lower), header | u32(upper));
}

// All 128 lanes handle the first ordered sum. For the two independent
// sums in beta, each half handles one metric in parallel.
fn preview_fold(lane: u32, first: u32, count: u32) -> vec2<u32> {
    let width = 128u / count;
    let tile_rows = width * 8u;
    let channel = lane / width;
    let piece = lane % width;
    let origin = channel * tile_rows;
    let leader = channel * width;
    if piece == 0u { preview_dots[channel] = vec2<u32>(0u); }
    workgroupBarrier();
    for (var base = 0u; base < hd.rows; base += tile_rows) {
        let n = min(hd.rows - base, tile_rows);
        for (var i = piece; i < n; i += width) {
            preview_tiles[origin + i] = hv[metric(first + channel, base + i)];
        }
        workgroupBarrier();
        let begin = origin + 8u * piece;
        let end = min(begin + 8u, origin + n);
        var subtotal = 0.0;
        for (var i = begin; i < end; i++) {
            subtotal += preview_estimate(preview_tiles[i]);
        }
        preview_estimates[lane] = subtotal;
        workgroupBarrier();
        // Shorten the speculative prefix. Its grouping cannot change
        // either the integer certificate or the exact fallback.
        if lane < 16u {
            var octet = 0.0;
            for (var i = 0u; i < 8u; i++) {
                octet += preview_estimates[lane * 8u + i];
            }
            preview_octets[lane] = octet;
        }
        workgroupBarrier();
        if begin < end {
            var guess = preview_estimate(preview_dots[channel]);
            for (var i = leader / 8u; i < lane / 8u; i++) { guess += preview_octets[i]; }
            for (var i = (lane / 8u) * 8u; i < lane; i++) { guess += preview_estimates[i]; }
            preview_chunks[lane] = preview_chunk(guess, begin, end);
        }
        workgroupBarrier();
        if piece == 0u {
            var total = preview_dots[channel];
            for (var k = 0u; 8u * k < n; k++) {
                let part = preview_chunks[leader + k];
                if total.x >= part.lower && total.x <= part.upper {
                    let odd = total.y & 1u;
                    total = u64_add(total, part.increment);
                    if part.odd_fix != 0 && odd != 0u {
                        total = u64_add(total, vec2<u32>(select(0u, 0xffffffffu, part.odd_fix < 0),
                                                         bitcast<u32>(part.odd_fix)));
                    }
                } else {
                    let start = origin + 8u * k;
                    let stop = min(start + 8u, origin + n);
                    for (var j = start; j < stop; j++) {
                        total = preview_add(total, preview_tiles[j]);
                    }
                }
            }
            preview_dots[channel] = total;
        }
        workgroupBarrier();
    }
    return preview_dots[channel];
}

@compute @workgroup_size(128)
fn preview_alpha(@builtin(local_invocation_index) lane: u32) {
    if lane == 0u { preview_status = hs.status; }
    if workgroupUniformLoad(&preview_status) != 0u { return; }
    let product = preview_fold(lane, 0u, 1u);
    if lane != 0u { return; }
    if !positive64(product) { hs.status = 3u; return; }
    hs.alpha = f64_div(hs.rz, product);
    if !finite64(hs.alpha) { hs.status = 3u; }
}

@compute @workgroup_size(128)
fn preview_beta(@builtin(local_invocation_index) lane: u32) {
    if lane == 0u { preview_status = hs.status; }
    if workgroupUniformLoad(&preview_status) != 0u { return; }
    let value = preview_fold(lane, 1u, 2u);
    if lane != 0u { return; }
    let squared = value;
    let next_rz = preview_dots[1];
    hs.iterations += 1u;
    if !finite64(squared) { hs.status = 3u; return; }
    // A non-final iteration needs only the comparison. With effective
    // tolerance exponent T, tolerance < 2^(T+1). If squared >= 2^(2T+2),
    // even a correctly rounded square root cannot meet the tolerance.
    // Always compute the exact report value on the last iteration.
    let exp_squared = i32(squared.x >> 20u) - 1023;
    let exp_tol = i32(max(1u, (hs.tolerance.x >> 20u) & 0x7ffu)) - 1023;
    if hs.iterations == hd.maximum || exp_squared < 2 * (exp_tol + 1) ||
       squared.x < 0x100000u || squared.x >= 0x80000000u {
        hs.residual = f64_sqrt(squared);
        if !finite64(hs.residual) { hs.status = 3u; return; }
        if !u64_lt(f64_magnitude(hs.tolerance), hs.residual) { hs.status = 1u; return; }
    }
    if !positive64(next_rz) { hs.status = 3u; return; }
    hs.beta = f64_div(next_rz, hs.rz);
    hs.rz = next_rz;
    if hs.iterations == hd.maximum { hs.status = 2u; }
}

// The host observes only the first invalid vertex in solved-free order.
// All inputs are immutable here, so a minimum gives the same failure.
var<workgroup> preview_first_bad: atomic<u32>;
@compute @workgroup_size(64)
fn preview_validate(@builtin(local_invocation_index) lane: u32) {
    if lane == 0u {
        preview_status = hs.status;
        atomicStore(&preview_first_bad, hd.rows);
    }
    let status = workgroupUniformLoad(&preview_status);
    if status != 1u && status != 2u { return; }
    for (var i = lane; i < 3u * hd.rows; i += 64u) {
        let output = hadd(diagonals[2u * hd.rows + i], hv[i]);
        if !finite64(output) || (f32_bits_from_f64(output) & 0x7f800000u) == 0x7f800000u {
            atomicMin(&preview_first_bad, i / 3u);
            break;
        }
    }
    workgroupBarrier();
    if lane == 0u {
        let invalid = atomicLoad(&preview_first_bad);
        if invalid < hd.rows {
            hs.iterations = invalid;
            hs.status = 4u;
        }
    }
}

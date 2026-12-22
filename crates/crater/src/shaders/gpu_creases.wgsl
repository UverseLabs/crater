// Crease edges with exactly the decisions of the CPU `extract_crease_edges`
// (appended to gpu_softf64.wgsl): an edge with exactly two incidences in
// opposite directions, both triangles non-degenerate in f64
// (`|ab x ac|^2 > longest_edge^4 * 1e-12`), and
// `dot(n0, n1).clamp(-1, 1).acos() > angle` for their f64 unit normals.
//
// Certified f32 screen: every face gets an f32 unit normal with a rigorous
// direction error bound w (faithful f32 operations, any subnormal flushing,
// any fusion; sqrt/inverseSqrt accuracy is measured, not assumed). An edge
// whose f32 test clears the bound plus the CPU's own f64 and acos error
// (|acos_libm - acos| <= 2^-40) is decided; the rest go to `resolve_exact`,
// a small grid over the listed undecided edges. It recomputes the CPU's
// cross products in software binary64 and decides almost every edge with a
// prefilter whose error is bounded by a few f64 ulps (see `resolve`);
// otherwise it recomputes all of the CPU's f64 operations bit for bit. That
// dot product decides directly outside a host-chosen
// window [d_lo, d_hi] (and at the exact points 1, -1, +0, -0); inside the
// window (dot products within ~4e-12 of the threshold's cosine) the edge's
// f64 dot product is appended to a host record list and the host applies the
// CPU's own `acos` to it. Records sit at the front of the crease buffer, the
// creases follow at host_pairs(records); a host round (`apply_fixups`, then
// the compaction again) leaves the plain resident list.
//
// The asset's edges are sorted by (low, high) vertex key, so an ordered
// stream compaction (flag, block count, block scan, scatter) returns the
// CPU's order. Sources of at most SMALL_EDGES edges run it in one workgroup
// instead (`small_all`).
struct Edge {
    vertices: vec2<u32>,
    incident_offset: u32,
    incident_count: u32,
}

struct Params {
    cos_threshold: f32,
    sin_threshold: f32,
    mode: u32,
    // CPU decisions at clamp(d) = 1, -1, +0, -0 (bits 0..3).
    exact_points: u32,
    // clamp(d) <= d_lo: crease; clamp(d) >= d_hi: not a crease (f64 bits).
    d_lo: vec2<u32>,
    d_hi: vec2<u32>,
    // The angle's f64 bits, echoed into the status for the host decoder.
    angle: vec2<u32>,
    // Always 0: XOR-opaque intermediates the compiler cannot simplify.
    opaque: u32,
    pad: u32,
    // Prefilter bounds d_lo - 2^-47 and d_hi + 2^-47 (f64 bits).
    pre_lo: vec2<u32>,
    pre_hi: vec2<u32>,
}

// Bound as u32 so that no load flushes a subnormal coordinate.
@group(0) @binding(0) var<storage, read> positions: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> triangles: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> edges: array<Edge>;
@group(0) @binding(3) var<storage, read> edge_incidents: array<vec4<u32>>;
// 0 no crease, 1 crease, 2 undecided by the screen (until resolve_exact).
@group(0) @binding(4) var<storage, read_write> flags: array<u32>;
// Creases per block of 1024 edges, scanned in place.
@group(0) @binding(5) var<storage, read_write> block_counts: array<u32>;
// Host records (edge, d high, d low), then the creases (two words each).
// Plain words, not vec2: neighbouring records share a pair, and a write to
// one component of a vector may touch the whole vector (it does on Metal).
@group(0) @binding(6) var<storage, read_write> creases: array<u32>;
@group(0) @binding(7) var<uniform> params: Params;
// [0] screen-undecided edges, [1] host records, [2] crease count,
// [3, 5) angle bits.
@group(0) @binding(8) var<storage, read_write> control: array<atomic<u32>>;
// Host-decided crease edges of a host round.
@group(0) @binding(9) var<storage, read> fixups: array<u32>;
// The first screen-undecided edges (in any order), so that `resolve_exact`
// runs on a small grid over just them; beyond its length it scans the flags.
@group(0) @binding(10) var<storage, read_write> undecided_ids: array<u32>;

const BLOCK: u32 = 1024u;
const NONE: u32 = 0xffffffffu;
// One f32 ulp at 1: a bound on every faithful f32 operation's relative error.
const ULP: f32 = 1.1920929e-7;
const MODE_COS_CREASE: u32 = 1u;
const MODE_COS_OPEN: u32 = 2u;
const MODE_FORCE_EXACT: u32 = 4u;
const MODE_FORCE_HOST: u32 = 8u;
const MODE_FORCE_FULL: u32 = 16u;
const VALID: u32 = 0u;
const DEGENERATE: u32 = 1u;
const UNDECIDED: u32 = 2u;

fn opaque(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ params.opaque);
}

// Power of two taking `m` (a largest component magnitude) into [1, 2);
// 0 when `m` is outside [2^-78, 2^126). The scaling is exact, and the lower
// bound keeps every component that a subnormal flush could have zeroed
// below 2^-48 * m, far inside the error bounds.
fn exact_scale(m: f32) -> f32 {
    let exponent = (bitcast<u32>(m) >> 23u) & 0xffu;
    if exponent < 49u || exponent > 252u {
        return 0.0;
    }
    return bitcast<f32>((254u - exponent) << 23u);
}

fn max3(v: vec3<f32>) -> f32 {
    return max(v.x, max(v.y, v.z));
}

// n: f32 normal, |n| within 1 +- nu; its direction is within w radians of
// the exact (real-arithmetic) normal of the f32 corners.
struct Frame {
    n: vec3<f32>,
    w: f32,
    nu: f32,
    state: u32,
}

// Coincident corners (equal bits) make the f64 cross product exactly zero:
// certainly degenerate. Otherwise, after exact scaling, the f32 cross product
// is within 5.7 ulp * L2 of the exact one (L2 the longest squared edge), so
// |c| >= 64 ulp * L2 certifies the CPU's |c| > 1e-6 * L2 and bounds the
// direction error by 7.1 ulp * L2 / |c| + 2 ulp. inverseSqrt's accuracy is
// measured through lambda = |n|^2 and one Newton step fixes the length.
fn face_frame(t: u32) -> Frame {
    var frame = Frame(vec3<f32>(0.0), 0.0, 0.0, UNDECIDED);
    let tri = triangles[t];
    let b0 = positions[tri.x].xyz;
    let b1 = positions[tri.y].xyz;
    let b2 = positions[tri.z].xyz;
    if all(b0 == b1) || all(b1 == b2) || all(b0 == b2) {
        frame.state = DEGENERATE;
        return frame;
    }
    let p0 = bitcast<vec3<f32>>(b0);
    let p1 = bitcast<vec3<f32>>(b1);
    let p2 = bitcast<vec3<f32>>(b2);
    if !(max3(max(abs(p0), max(abs(p1), abs(p2)))) <= 1.0e38) {
        return frame;
    }
    let r0 = p1 - p0;
    let r1 = p2 - p0;
    let r2 = p2 - p1;
    let scale = exact_scale(max3(max(abs(r0), max(abs(r1), abs(r2)))));
    if scale == 0.0 {
        return frame;
    }
    let e0 = r0 * scale;
    let e1 = r1 * scale;
    let e2 = r2 * scale;
    let l2 = max(dot(e0, e0), max(dot(e1, e1), dot(e2, e2)));
    let c = cross(e0, e1);
    let c2 = dot(c, c);
    let floor = 64.0 * ULP * l2;
    if !(c2 >= floor * floor) {
        return frame;
    }
    let inv = opaque(inverseSqrt(c2));
    let n = c * inv;
    let lambda = dot(n, n);
    let excess = lambda - 1.0;
    if !(abs(excess) <= 0.00390625) {
        return frame;
    }
    frame.n = n * (1.5 - 0.5 * lambda);
    frame.w = 8.0 * ULP * l2 * inv + 3.0 * ULP;
    frame.nu = 0.5 * excess * excess + 12.0 * ULP;
    frame.state = VALID;
    return frame;
}

// 1 crease, 0 not a crease, 2 undecided. With alpha the exact angle between
// the faces' normals and theta the threshold:
// sine test: g = s cos(theta) - d sin(theta) is N sin(alpha~ - theta) within
//   es + 20 ulp (alpha~ the angle of the f32 normals, N their length
//   product, |alpha~ - alpha| <= wa + wb), and |sin(alpha - theta)| > sigma
//   decides the CPU: its f64 dot product is within
//   delta = (wa + wb) 2^-28 + 2^-49 of cos(alpha), so its acos is within
//   2.25 sqrt(delta) of alpha, and libm adds at most 2^-40.
// cosine test (for folds and thresholds near 0 or pi): d is N cos(alpha~)
//   within 3.1 ulp, so cos(alpha) is within d +- (wa + wb + nu + 3.1 ulp);
//   clearing cos(theta) by that plus delta + 2^-38 decides the CPU too.
fn angle_test(a: Frame, b: Frame) -> u32 {
    let w = a.w + b.w;
    let nu = 1.01 * (a.nu + b.nu);
    let delta = w * 3.7252903e-9 + 1.7763568e-15;
    // (delta / r + r) / 2 >= sqrt(delta) for every r > 0.
    let root = opaque(sqrt(delta));
    let sigma = 1.13 * (delta / root + root) + 1.8189894e-12;
    let d = dot(a.n, b.n);
    let x = cross(a.n, b.n);
    let s2 = dot(x, x);
    var s = 0.0;
    var es = 1.0e-9;
    if s2 > 8.6736174e-19 {
        s = opaque(sqrt(s2));
        es = (1.01 * abs(s * s - s2) / s2 + 3.0 * ULP) * s;
    }
    let cos_t = params.cos_threshold;
    let sin_t = params.sin_threshold;
    let g = s * cos_t - d * sin_t;
    let margin = 1.000001 * (es + 20.0 * ULP + (1.0 + nu) * (w + sigma));
    if g > margin {
        return 1u;
    }
    if g < -margin {
        return 0u;
    }
    let mc = 1.000001 * (w + nu + delta + 10.0 * ULP + 3.6379788e-12);
    if (params.mode & MODE_COS_CREASE) != 0u && d + mc < cos_t {
        return 1u;
    }
    if (params.mode & MODE_COS_OPEN) != 0u && d - mc > cos_t {
        return 0u;
    }
    return 2u;
}

// The two triangles of a crease candidate (directions 1 and 2: one
// ascending and one descending occurrence), or NONE.
fn candidate(e: u32) -> vec2<u32> {
    let edge = edges[e];
    if edge.incident_count == 2u {
        let left = edge_incidents[edge.incident_offset];
        let right = edge_incidents[edge.incident_offset + 1u];
        if left.z + right.z == 3u && left.z != 0u && right.z != 0u {
            return vec2<u32>(left.x, right.x);
        }
    }
    return vec2<u32>(NONE);
}

fn screen(e: u32) -> u32 {
    let pair = candidate(e);
    if pair.x == NONE {
        return 0u;
    }
    if (params.mode & MODE_FORCE_EXACT) != 0u {
        return 2u;
    }
    let a = face_frame(pair.x);
    let b = face_frame(pair.y);
    if a.state == DEGENERATE || b.state == DEGENERATE {
        return 0u;
    }
    if a.state == UNDECIDED || b.state == UNDECIDED {
        return 2u;
    }
    return angle_test(a, b);
}

// ---- Exact path: the CPU's f64 operations, in the CPU's order. ----

// f64::max of two non-negative finite values (equal values share bits).
fn f64_max_nonneg(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    if u64_lt(a, b) {
        return b;
    }
    return a;
}

// Ordered key of a finite f64 with -0 == +0.
fn f64_key(a: vec2<u32>) -> vec2<u32> {
    if ((a.x & 0x7FFFFFFFu) | a.y) == 0u {
        return vec2<u32>(0x80000000u, 0u);
    }
    if (a.x >> 31u) == 1u {
        return vec2<u32>(~a.x, ~a.y);
    }
    return vec2<u32>(a.x | 0x80000000u, a.y);
}

fn f64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    return u64_lt(f64_key(a), f64_key(b));
}

// Correctly rounded square root of a positive finite f64 (bit-by-bit
// integer root of m * 2^56 with a sticky remainder). Named apart from
// gpu_softf64.wgsl's f64_sqrt (same results) to keep the opaque loop bound.
fn crease_f64_sqrt(a: vec2<u32>) -> vec2<u32> {
    var x = f64_decode(a);
    if u64_is_zero(x.m) {
        return a;
    }
    let shift = 53u - u64_bitlen(x.m);
    x.m = u64_shl(x.m, shift);
    x.e = x.e - i32(shift);
    if (x.e & 1) != 0 {
        x.m = u64_shl(x.m, 1u);
        x.e = x.e - 1;
    }
    var root = vec2<u32>(0u, 0u);
    var rem = vec2<u32>(0u, 0u);
    for (var i = 0u; i < 55u + params.opaque; i += 1u) {
        let low = 108u - 2u * i;
        var pair = 0u;
        if low >= 56u {
            pair = u64_shr(x.m, low - 56u).y & 3u;
        }
        rem = u64_shl(rem, 2u);
        rem.y = rem.y | pair;
        var trial = u64_shl(root, 2u);
        trial.y = trial.y | 1u;
        root = u64_shl(root, 1u);
        if !u64_lt(rem, trial) {
            rem = u64_sub(rem, trial);
            root.y = root.y | 1u;
        }
    }
    if !u64_is_zero(rem) {
        root.y = root.y | 1u;
    }
    return f64_round(0u, (x.e - 56) / 2, root);
}

// The exact path runs software-f64 register programs through one
// interpreter (one inlined copy of each operation for FXC). Registers: face
// k at 28 k (corners a, b, c in 0..9, ab 9..12, ac 12..15, c - b 15..18,
// the glam cross product 18..21, |ab|^2 and then the longest squared edge
// 21, |ac|^2 22, |c - b|^2 23, cross^2 24, the degenerate limit 25, 1e-12
// in 26, scratch 27), then edge registers 56..68.
var<private> regs: array<vec2<u32>, 68>;

const OP_SUB: u32 = 0u;
const OP_ADD: u32 = 1u;
const OP_MUL: u32 = 2u;
const OP_MAX: u32 = 3u;
const OP_SQRT: u32 = 4u;
const OP_DIV: u32 = 5u;
// Face program: ab, ac, the cross product and cross^2 (0..20), then c - b,
// the squared edge lengths, the longest one and the degenerate limit
// (20..42), each operation in the CPU's order. Prefilter (42..50): the dot
// product D of the two cross products, M = cross0^2 * cross1^2, sqrt(M) and
// D / sqrt(M). Exact (50..63): the CPU's two lengths, its six normal
// components and its dot product.
const FACE_FIRST_PART: u32 = 20u;
const FACE_OPS: u32 = 42u;
const PREFILTER_END: u32 = 50u;
const EXACT_END: u32 = 63u;

// Both faces' cross products and the prefilter ratio (regs[60]), or with
// `exact` the CPU's `triangle_normal` of both faces and their dot product
// (regs[56]), bit for bit.
fn run_programs(exact: bool) {
    var program = array<vec4<u32>, 63>(
        // ab = b - a, ac = c - a.
        vec4<u32>(0u, 9u, 3u, 0u),
        vec4<u32>(0u, 10u, 4u, 1u),
        vec4<u32>(0u, 11u, 5u, 2u),
        vec4<u32>(0u, 12u, 6u, 0u),
        vec4<u32>(0u, 13u, 7u, 1u),
        vec4<u32>(0u, 14u, 8u, 2u),
        // glam cross: (y z' - y' z, z x' - z' x, x y' - x' y).
        vec4<u32>(2u, 18u, 10u, 14u),
        vec4<u32>(2u, 19u, 13u, 11u),
        vec4<u32>(0u, 18u, 18u, 19u),
        vec4<u32>(2u, 19u, 11u, 12u),
        vec4<u32>(2u, 20u, 14u, 9u),
        vec4<u32>(0u, 19u, 19u, 20u),
        vec4<u32>(2u, 20u, 9u, 13u),
        vec4<u32>(2u, 27u, 12u, 10u),
        vec4<u32>(0u, 20u, 20u, 27u),
        // cross^2 = (x x + y y) + z z.
        vec4<u32>(2u, 24u, 18u, 18u),
        vec4<u32>(2u, 27u, 19u, 19u),
        vec4<u32>(1u, 24u, 24u, 27u),
        vec4<u32>(2u, 27u, 20u, 20u),
        vec4<u32>(1u, 24u, 24u, 27u),
        // c - b.
        vec4<u32>(0u, 15u, 6u, 3u),
        vec4<u32>(0u, 16u, 7u, 4u),
        vec4<u32>(0u, 17u, 8u, 5u),
        // |ab|^2, |ac|^2, |c - b|^2.
        vec4<u32>(2u, 21u, 9u, 9u),
        vec4<u32>(2u, 27u, 10u, 10u),
        vec4<u32>(1u, 21u, 21u, 27u),
        vec4<u32>(2u, 27u, 11u, 11u),
        vec4<u32>(1u, 21u, 21u, 27u),
        vec4<u32>(2u, 22u, 12u, 12u),
        vec4<u32>(2u, 27u, 13u, 13u),
        vec4<u32>(1u, 22u, 22u, 27u),
        vec4<u32>(2u, 27u, 14u, 14u),
        vec4<u32>(1u, 22u, 22u, 27u),
        vec4<u32>(2u, 23u, 15u, 15u),
        vec4<u32>(2u, 27u, 16u, 16u),
        vec4<u32>(1u, 23u, 23u, 27u),
        vec4<u32>(2u, 27u, 17u, 17u),
        vec4<u32>(1u, 23u, 23u, 27u),
        // longest = ab^2.max(ac^2).max(cb^2); limit = longest * longest * 1e-12.
        vec4<u32>(3u, 21u, 21u, 22u),
        vec4<u32>(3u, 21u, 21u, 23u),
        vec4<u32>(2u, 25u, 21u, 21u),
        vec4<u32>(2u, 25u, 25u, 26u),
        // Prefilter: D (56), M (58), sqrt(M) (59), D / sqrt(M) (60).
        vec4<u32>(2u, 56u, 18u, 46u),
        vec4<u32>(2u, 57u, 19u, 47u),
        vec4<u32>(1u, 56u, 56u, 57u),
        vec4<u32>(2u, 57u, 20u, 48u),
        vec4<u32>(1u, 56u, 56u, 57u),
        vec4<u32>(2u, 58u, 24u, 52u),
        vec4<u32>(4u, 59u, 58u, 58u),
        vec4<u32>(5u, 60u, 56u, 59u),
        // Exact: lengths (59, 61), normals (62..65, 65..68), glam dot (56).
        vec4<u32>(4u, 59u, 24u, 24u),
        vec4<u32>(4u, 61u, 52u, 52u),
        vec4<u32>(5u, 62u, 18u, 59u),
        vec4<u32>(5u, 63u, 19u, 59u),
        vec4<u32>(5u, 64u, 20u, 59u),
        vec4<u32>(5u, 65u, 46u, 61u),
        vec4<u32>(5u, 66u, 47u, 61u),
        vec4<u32>(5u, 67u, 48u, 61u),
        vec4<u32>(2u, 56u, 62u, 65u),
        vec4<u32>(2u, 57u, 63u, 66u),
        vec4<u32>(1u, 56u, 56u, 57u),
        vec4<u32>(2u, 57u, 64u, 67u),
        vec4<u32>(1u, 56u, 56u, 57u)
    );
    let face_end = select(FACE_FIRST_PART, FACE_OPS, exact);
    // Segments: face 0, face 1 (registers + 28), then the edge program.
    for (var segment = 0u; segment < 3u + params.opaque; segment += 1u) {
        var first = 0u;
        var last = face_end;
        var base = select(0u, 28u, segment == 1u);
        if segment == 2u {
            first = select(FACE_OPS, PREFILTER_END, exact);
            last = select(PREFILTER_END, EXACT_END, exact);
            base = 0u;
        }
        for (var i = first; i < last; i += 1u) {
            let step = program[i] + vec4<u32>(0u, base, base, base);
            let a = regs[step.z];
            var b = regs[step.w];
            var value = vec2<u32>(0u, 0u);
            if step.x == OP_MUL {
                value = f64_mul(a, b);
            } else if step.x == OP_MAX {
                value = f64_max_nonneg(a, b);
            } else if step.x == OP_SQRT {
                value = crease_f64_sqrt(a);
            } else if step.x == OP_DIV {
                value = f64_div(a, b);
            } else {
                if step.x == OP_SUB {
                    b = f64_neg(b);
                }
                value = f64_add(a, b);
            }
            regs[step.y] = value;
        }
    }
}

// The CPU's `triangle_normal` is Some for the face at `base` (after the
// exact program).
fn exact_valid(base: u32) -> bool {
    let longest = regs[base + 21u];
    let cross_squared = regs[base + 24u];
    return !u64_is_zero(f64_magnitude(longest))
        && ((cross_squared.x >> 20u) & 0x7FFu) != 0x7FFu
        && u64_lt(regs[base + 25u], cross_squared);
}

fn host_pairs(records: u32) -> u32 {
    return (3u * records + 1u) / 2u;
}

fn put_crease(rank: u32, vertices: vec2<u32>) {
    creases[2u * rank] = vertices.x;
    creases[2u * rank + 1u] = vertices.y;
}

// The CPU decision of a candidate edge (0 or 1); an edge whose dot product
// lies inside the host window is appended to the host records and stays 0
// until the host decides it.
//
// Prefilter, when the f32 screen certified both faces non-degenerate: from
// the CPU's own cross products c0, c1 (bit for bit), the ratio
// q = fl(D / fl(sqrt(fl(N0 * N1)))) of their software-f64 dot product D and
// squared lengths N0, N1 is within 8.5 u of cos(a) = c0.c1 / (|c0| |c1|),
// and the CPU's dot product of its rounded unit normals is within 10 u of
// cos(a) (u = 2^-53; subnormal terms are negligible with N0, N1 in
// [2^-500, 2^500]). So q <= d_lo - 2^-47 (pre_lo) or q >= d_hi + 2^-47
// (pre_hi) decides the CPU, while |q| lies in (2^-40, 1 - 2^-40) and no
// clamp or exact point applies. Otherwise the exact program runs.
fn resolve(e: u32) -> u32 {
    let pair = candidate(e);
    if pair.x == NONE {
        return 0u;
    }
    let tri0 = triangles[pair.x];
    let tri1 = triangles[pair.y];
    for (var i = 0u; i < 18u + params.opaque; i += 1u) {
        let tri = select(tri1, tri0, i < 9u);
        let corner = i % 9u;
        let vertex = select(select(tri.z, tri.y, corner < 6u), tri.x, corner < 3u);
        let p = positions[vertex];
        let axis = corner % 3u;
        regs[select(28u, 0u, i < 9u) + corner] =
            f64_from_f32_bits(select(select(p.z, p.y, axis == 1u), p.x, axis == 0u));
    }
    // RELATIVE_AREA_SQUARED_LIMIT = 1e-12.
    regs[26] = vec2<u32>(0x3D719799u, 0x812DEA11u);
    regs[54] = regs[26];
    var stage = 1u;
    if (params.mode & (MODE_FORCE_FULL | MODE_FORCE_HOST)) == 0u
        && face_frame(pair.x).state == VALID
        && face_frame(pair.y).state == VALID {
        stage = 0u;
    }
    for (; stage < 2u + params.opaque; stage += 1u) {
        run_programs(stage != 0u);
        if stage == 0u {
            let n0 = (regs[24].x >> 20u) & 0x7FFu;
            let n1 = (regs[52].x >> 20u) & 0x7FFu;
            let q = regs[60];
            let magnitude = f64_magnitude(q);
            if n0 >= 523u && n0 <= 1523u && n1 >= 523u && n1 <= 1523u
                && u64_lt(vec2<u32>(0x3D700000u, 0u), magnitude)
                && u64_lt(magnitude, vec2<u32>(0x3FEFFFFFu, 0xFFFFE000u)) {
                if !f64_lt(params.pre_lo, q) {
                    return 1u;
                }
                if !f64_lt(q, params.pre_hi) {
                    return 0u;
                }
            }
        }
    }
    if !exact_valid(0u) || !exact_valid(28u) {
        return 0u;
    }
    let d = regs[56];
    let one = vec2<u32>(0x3FF00000u, 0u);
    let minus_one = vec2<u32>(0xBFF00000u, 0u);
    var c = d;
    if f64_lt(c, minus_one) {
        c = minus_one;
    }
    if f64_lt(one, c) {
        c = one;
    }
    if (params.mode & MODE_FORCE_HOST) == 0u {
        if u64_eq(c, one) {
            return params.exact_points & 1u;
        }
        if u64_eq(c, minus_one) {
            return (params.exact_points >> 1u) & 1u;
        }
        if u64_eq(c, vec2<u32>(0u, 0u)) {
            return (params.exact_points >> 2u) & 1u;
        }
        if u64_eq(c, vec2<u32>(0x80000000u, 0u)) {
            return (params.exact_points >> 3u) & 1u;
        }
        if !f64_lt(params.d_lo, c) {
            return 1u;
        }
        if !f64_lt(c, params.d_hi) {
            return 0u;
        }
    }
    let slot = atomicAdd(&control[1], 1u);
    let word = 3u * slot;
    if word + 2u < arrayLength(&creases) {
        creases[word] = e;
        creases[word + 1u] = d.x;
        creases[word + 2u] = d.y;
    }
    return 0u;
}

fn store_status(total: u32) {
    atomicStore(&control[2], total);
    atomicStore(&control[3], params.angle.x);
    atomicStore(&control[4], params.angle.y);
}

fn edge_index(workgroup_id: vec3<u32>, workgroups: vec3<u32>, local: u32) -> u32 {
    return (workgroup_id.x + workgroup_id.y * workgroups.x) * 256u + local;
}

@compute @workgroup_size(256)
fn flag_creases(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let e = edge_index(workgroup_id, workgroups, local);
    if e >= arrayLength(&edges) {
        return;
    }
    let decision = screen(e);
    if decision == 2u {
        let slot = atomicAdd(&control[0], 1u);
        if slot < arrayLength(&undecided_ids) {
            undecided_ids[slot] = e;
        }
    }
    flags[e] = decision;
}

@compute @workgroup_size(256)
fn resolve_exact(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let undecided = atomicLoad(&control[0]);
    if undecided == 0u {
        return;
    }
    // A small fixed grid: over the listed undecided edges, or over every
    // edge when the list overflowed. One resolve call site keeps FXC's
    // inlined code to one copy.
    let listed = undecided <= arrayLength(&undecided_ids);
    let limit = select(arrayLength(&edges), undecided, listed);
    let threads = workgroups.x * workgroups.y * 256u;
    for (var i = edge_index(workgroup_id, workgroups, local); i < limit; i += threads) {
        var e = i;
        if listed {
            e = undecided_ids[i];
        }
        if flags[e] == 2u {
            flags[e] = resolve(e);
        }
    }
}

@compute @workgroup_size(256)
fn apply_fixups(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let i = edge_index(workgroup_id, workgroups, local);
    if i < arrayLength(&fixups) {
        flags[fixups[i]] = 1u;
    }
}

var<workgroup> scan: array<u32, 256>;

fn workgroup_inclusive_scan(local: u32, value: u32) -> u32 {
    scan[local] = value;
    workgroupBarrier();
    for (var offset = 1u; offset < 256u; offset *= 2u) {
        var add = 0u;
        if local >= offset {
            add = scan[local - offset];
        }
        workgroupBarrier();
        scan[local] += add;
        workgroupBarrier();
    }
    return scan[local];
}

fn block_flags(block: u32, local: u32) -> vec4<u32> {
    var values = vec4<u32>(0u);
    for (var k = 0u; k < 4u; k += 1u) {
        let e = block * BLOCK + local * 4u + k;
        if e < arrayLength(&flags) {
            values[k] = flags[e];
        }
    }
    return values;
}

@compute @workgroup_size(256)
fn count_blocks(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    let values = block_flags(block, local);
    let total = workgroup_inclusive_scan(local, values.x + values.y + values.z + values.w);
    if local == 255u && block + 1u < arrayLength(&block_counts) {
        block_counts[block] = total;
    }
}

@compute @workgroup_size(256)
fn scan_blocks(@builtin(local_invocation_index) local: u32) {
    let blocks = arrayLength(&block_counts) - 1u;
    let per_thread = (blocks + 255u) / 256u;
    let first = local * per_thread;
    var sum = 0u;
    for (var i = first; i < min(first + per_thread, blocks); i += 1u) {
        sum += block_counts[i];
    }
    let inclusive = workgroup_inclusive_scan(local, sum);
    var running = inclusive - sum;
    for (var i = first; i < min(first + per_thread, blocks); i += 1u) {
        let count = block_counts[i];
        block_counts[i] = running;
        running += count;
    }
    if local == 255u {
        block_counts[blocks] = inclusive;
        store_status(inclusive);
    }
}

@compute @workgroup_size(256)
fn scatter(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    let values = block_flags(block, local);
    let count = values.x + values.y + values.z + values.w;
    let offset = host_pairs(atomicLoad(&control[1]));
    var rank = offset + block_counts[block] + workgroup_inclusive_scan(local, count) - count;
    for (var k = 0u; k < 4u; k += 1u) {
        if values[k] == 1u {
            put_crease(rank, edges[block * BLOCK + local * 4u + k].vertices);
            rank += 1u;
        }
    }
}

// Fused path for at most SMALL_EDGES edges: the workgroup screens edges with
// a stride of 256 into workgroup bit masks, resolves the undecided ones
// exactly (also storing every final flag for a possible host round), then
// thread `local` ranks the 16 consecutive edges [local * 16, local * 16 + 16)
// with one workgroup scan and writes its creases in key order.
const SMALL_EDGES: u32 = 4096u;
const SMALL_PER_THREAD: u32 = 16u;
var<workgroup> small_bits: array<atomic<u32>, 128>;
var<workgroup> small_undecided: array<atomic<u32>, 128>;

@compute @workgroup_size(256)
fn small_all(@builtin(local_invocation_index) local: u32) {
    let n = arrayLength(&edges);
    if local < 128u {
        atomicStore(&small_bits[local], 0u);
        atomicStore(&small_undecided[local], 0u);
    }
    workgroupBarrier();
    for (var e = local; e < n; e += 256u) {
        let decision = screen(e);
        let bit = 1u << (e % 32u);
        if decision == 1u {
            atomicOr(&small_bits[e / 32u], bit);
        } else if decision == 2u {
            atomicOr(&small_undecided[e / 32u], bit);
        }
    }
    workgroupBarrier();
    for (var e = local; e < n; e += 256u) {
        let bit = 1u << (e % 32u);
        var decision = select(0u, 1u, (atomicLoad(&small_bits[e / 32u]) & bit) != 0u);
        if (atomicLoad(&small_undecided[e / 32u]) & bit) != 0u {
            atomicAdd(&control[0], 1u);
            decision = resolve(e);
            if decision == 1u {
                atomicOr(&small_bits[e / 32u], bit);
            }
        }
        flags[e] = decision;
    }
    storageBarrier();
    workgroupBarrier();
    let offset = host_pairs(atomicLoad(&control[1]));
    let mask = (atomicLoad(&small_bits[local / 2u]) >> ((local % 2u) * 16u)) & 0xffffu;
    let count = countOneBits(mask);
    let inclusive = workgroup_inclusive_scan(local, count);
    var rank = offset + inclusive - count;
    let first = local * SMALL_PER_THREAD;
    for (var k = 0u; k < SMALL_PER_THREAD; k += 1u) {
        if (mask & (1u << k)) != 0u {
            put_crease(rank, edges[first + k].vertices);
            rank += 1u;
        }
    }
    if local == 255u {
        store_status(inclusive);
    }
}

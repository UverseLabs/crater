// Surface area and origin-referenced signed volume of a GPU-resident mesh,
// compensated throughout: per-triangle terms in double-f32 from exact
// coordinate differences and Dekker products (Dot2-style sums), double-f32
// workgroup trees of 1024 triangles, then one workgroup combining the
// partials in double-f32.
//
// Deterministic definition. Only correctly rounded additions, subtractions
// and multiplications (and exact bit operations) shape the result: the
// square root and the division by 6 are built from them, because the
// hardware `sqrt` and `/` are not correctly rounded and differ between
// drivers. With every rounded intermediate opaque (below), each backend
// returns the bits of `gpu_measure::reference_measurement`, the same
// arithmetic on the CPU, unless an intermediate is subnormal (D3D flushes).
//
// Error bound (rigorous, with slack). Let u = 2^-24. Per triangle the area
// term errs by at most 2^-40 |b - a| |c - a| / 2 and the volume term by at
// most 2^-40 |a| |b| |c| / 6 (exact differences and products; the error is
// in the roundings of the Dot2 sums, a few u² of their operands'
// magnitudes, and the Newton-corrected square root; the volume's corner
// choice below keeps its operands within 12√3 |a| |b| |c|); the double-f32
// sums of n terms add at most 2^-44 ceil(log2 n + 8) times the sum of the
// terms' magnitudes. So |area - A| <= 2^-38 Σ |b - a| |c - a| / 2 and
// |volume - V| <= 2^-38 Σ |a| |b| |c| / 6 against the exact real values,
// which the CPU's f64 `surface_area` / `signed_volume` meet to 2^-50 of the
// same magnitudes. Flushed subnormals (D3D) add at most 2^-120 per term.
// Measured worst terms (`measure-gpu-bits --accuracy`): about 2^-46 of the
// area magnitude, 2^-45 to 2^-60 of the volume magnitude.
//
// Every rounded intermediate that feeds another operation, returned error
// terms included (Metal reassociates across inlined calls), goes through
// `opaque`: optimizing compilers otherwise reassociate `(a + b) - a` to `b`
// or contract a product into `mad`, which zeroes the error terms or changes
// the bits. Exact products (of 12-bit halves) need no opacity: contracting
// them cannot change a bit.
@group(0) @binding(0) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> triangles: array<vec4<u32>>;
// Per workgroup: area (hi, lo), volume (hi, lo).
@group(0) @binding(2) var<storage, read_write> partials: array<vec4<f32>>;
// Area (hi, lo) and volume (hi, lo).
@group(0) @binding(3) var<storage, read_write> totals: array<vec4<f32>>;

const WORKGROUP_SIZE: u32 = 256u;
const TRIANGLES_PER_THREAD: u32 = 4u;

var<workgroup> tree: array<vec4<f32>, 256>;

// A zero uniform the compiler cannot fold. (`arrayLength(..) >> 31` is not
// enough here: a driver that bounds buffer sizes folds it, and the TwoSum
// and Dekker error terms then vanish.)
@group(0) @binding(5) var<uniform> zero: vec4<u32>;

fn opaque(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ zero.x);
}

// s + e == a + b exactly: Dekker's Fast2Sum on the operands ordered by
// magnitude (exact for any order of exponents, three operations fewer than
// Knuth's TwoSum). The error of a rounded sum is unique, so every exact
// algorithm returns the same bits.
// Callers pass negated operands through `opaque`: FXC fuses the two
// complementary selects into one `swapc` and puts a caller's negation on an
// operand of it that does not allow one (internal compiler error).
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = opaque(a + b);
    let ordered = abs(a) >= abs(b);
    let big = select(b, a, ordered);
    let small = select(a, b, ordered);
    return vec2<f32>(s, opaque(small - opaque(s - big)));
}

// x = high + low with high rounded to 12 significant bits and |low| at most
// half an ulp of that (Veltkamp's balanced split), from the bit pattern: no
// multiply, no overflow, and nothing a compiler can reassociate.
fn split(a: f32) -> vec2<f32> {
    let high = bitcast<f32>((bitcast<u32>(a) + 0x800u) & 0xfffff000u);
    return vec2<f32>(high, opaque(a - high));
}

// Dekker's product: x·y as (product, exact error) without `fma` (naga
// lowers it to `mad`, which D3D need not fuse). The four partial products
// of 12-bit halves are exact, so contracting one into a `mad` with the
// following sum (fused or not) cannot change a bit; the sums stay ordered
// through `opaque`.
fn two_product(x: f32, y: f32) -> vec2<f32> {
    let p = opaque(x * y);
    let a = split(x);
    let b = split(y);
    let error = opaque(opaque(opaque(a.x * b.x - p) + a.x * b.y) + a.y * b.x) + a.y * b.y;
    return vec2<f32>(p, opaque(error));
}

// Double-f32 addition of (hi, lo) pairs.
fn add_double(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {
    let s = two_sum(x.x, y.x);
    return two_sum(s.x, opaque(opaque(s.y + x.y) + y.y));
}

// |a| >= |b| (or a == 0): Dekker's Fast2Sum, s + e == a + b exactly.
fn fast_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = opaque(a + b);
    return vec2<f32>(s, opaque(b - opaque(s - a)));
}

// x·y - z·w of double-f32 values (the lo·lo terms dropped), in the manner of
// Ogita, Rump and Oishi's Dot2: the exact hi·hi products, the exact error
// of their difference, the rounded hi·lo terms, normalized once.
fn cross_term(x: vec2<f32>, y: vec2<f32>, z: vec2<f32>, w: vec2<f32>) -> vec2<f32> {
    let p = two_product(x.x, y.x);
    let q = two_product(z.x, w.x);
    let h = two_sum(p.x, opaque(-q.x));
    let small = opaque(opaque(opaque(x.x * y.y) + opaque(x.y * y.x))
        - opaque(opaque(z.x * w.y) + opaque(z.y * w.x)));
    let low = opaque(opaque(opaque(p.y - q.y) + h.y) + small);
    return two_sum(h.x, low);
}

// |n|² of a double-f32 vector (the lo² terms dropped): exact squares of the
// hi parts, their compensated sum, the rounded 2·hi·lo terms. All terms
// are nonnegative, so the low part is far below the high one.
fn norm_squared(x: vec2<f32>, y: vec2<f32>, z: vec2<f32>) -> vec2<f32> {
    let a = two_product(x.x, x.x);
    let b = two_product(y.x, y.x);
    let c = two_product(z.x, z.x);
    let s = two_sum(a.x, b.x);
    let t = two_sum(s.x, c.x);
    let cross = opaque(opaque(opaque(x.x * x.y) + opaque(y.x * y.y)) + opaque(z.x * z.y));
    let low = opaque(opaque(opaque(opaque(a.y + b.y) + c.y) + opaque(s.y + t.y))
        + opaque(2.0 * cross));
    return fast_two_sum(t.x, low);
}

// v·n of an f32 vector and a double-f32 one: exact v·hi products, their
// compensated sum, the rounded v·lo terms.
fn dot_double(v: vec3<f32>, x: vec2<f32>, y: vec2<f32>, z: vec2<f32>) -> vec2<f32> {
    let a = two_product(v.x, x.x);
    let b = two_product(v.y, y.x);
    let c = two_product(v.z, z.x);
    let s = two_sum(a.x, b.x);
    let t = two_sum(s.x, c.x);
    let small = opaque(opaque(opaque(v.x * x.y) + opaque(v.y * y.y)) + opaque(v.z * z.y));
    let low = opaque(opaque(opaque(opaque(a.y + b.y) + c.y) + opaque(s.y + t.y)) + small);
    return two_sum(t.x, low);
}

// √x of a double-f32 x, from correctly rounded multiplications and
// additions only, so every backend returns the same bits (the hardware
// square root and division are not correctly rounded and differ between
// drivers). 1/√x from the bit pattern and three Newton steps (3.4%, then
// 0.18%, 5e-6 and below an ulp), r ≈ x·(1/√x)
// rounded after one residual step (then within an ulp of √x, so exact
// squares come out exact), and the low part from the exact residual of r:
// (x - r²)/(2r) ≈ (x - r²)·(1/√x)/2.
// Scaling by exact powers of two keeps tiny inputs in the estimate's range.
// Every product is opaque, so none is contracted into a `mad`.
fn sqrt_double(x: vec2<f32>) -> vec2<f32> {
    if !(x.x > 0.0) {
        return vec2<f32>(0.0);
    }
    let tiny = x.x < 0x1p-60f;
    let scale = opaque(select(1.0, 0x1p64f, tiny));
    let unscale = opaque(select(1.0, 0x1p-32f, tiny));
    let hi = opaque(x.x * scale);
    let lo = opaque(x.y * scale);
    let half = opaque(0.5 * hi);
    var y = bitcast<f32>(0x5f375a86u - (bitcast<u32>(hi) >> 1u));
    for (var step = 0; step < 3; step += 1) {
        y = opaque(y * opaque(1.5 - opaque(opaque(half * y) * y)));
    }
    let half_y = opaque(0.5 * y);
    let r0 = opaque(hi * y);
    let p0 = two_product(r0, r0);
    let r = opaque(r0 + opaque(opaque(opaque(opaque(hi - p0.x) - p0.y) + lo) * half_y));
    let p = two_product(r, r);
    let residual = opaque(opaque(opaque(hi - p.x) - p.y) + lo);
    let root = two_sum(r, opaque(residual * half_y));
    return vec2<f32>(opaque(root.x * unscale), opaque(root.y * unscale));
}

// x/6 from correctly rounded operations only: q = x·RN(1/6), the exact
// remainder x - 6q (Dekker), and its sixth, again by multiplication. (A
// literal divisor once made the NVIDIA Vulkan compiler rewrite a quotient
// and its check together; the constants go through `opaque`.)
fn sixth_double(x: vec2<f32>) -> vec2<f32> {
    let sixth = opaque(bitcast<f32>(0x3e2aaaabu));
    let q = opaque(x.x * sixth);
    let p = two_product(q, opaque(6.0));
    let remainder = opaque(opaque(opaque(x.x - p.x) - p.y) + x.y);
    return two_sum(q, opaque(remainder * sixth));
}

fn add_quad(x: vec4<f32>, y: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(add_double(x.xy, y.xy), add_double(x.zw, y.zw));
}

// b·c - d·e of f32 values: the exact products, the exact error of their
// difference; (high, low) not normalized.
fn cross_single(b: f32, c: f32, d: f32, e: f32) -> vec2<f32> {
    let p = two_product(b, c);
    let q = two_product(d, e);
    let h = two_sum(p.x, opaque(-q.x));
    return vec2<f32>(h.x, opaque(opaque(p.y - q.y) + h.y));
}

// Area |n| / 2 and volume a · (b × c) / 6 of the triangle with corner
// indices `t`, each as double-f32, where n = (b - a) × (c - a) from the
// exact edge vectors. The volume is v · n / 6 for the corner v nearest the
// origin (every corner gives the same value: the edges are orthogonal to
// n), which errs by about |v| |b - a| |c - a| ulps², where that is at most
// four times |a| |b| |c| (in max norms): every triangle that is small
// against its distance to the origin, where it is far more accurate than
// a · (b × c). Other triangles (spanning from near the origin to far from
// it) take a · (b × c) from exact products, which errs by about
// |a| |b| |c| ulps². The choice uses correctly rounded products only, so
// it is the same on every backend.
fn triangle_terms(t: vec3<u32>) -> vec4<f32> {
    let a = positions[t.x].xyz;
    let b = positions[t.y].xyz;
    let c = positions[t.z].xyz;
    // Exact edge vectors.
    let minus_a = vec3<f32>(opaque(-a.x), opaque(-a.y), opaque(-a.z));
    let ex = two_sum(b.x, minus_a.x);
    let ey = two_sum(b.y, minus_a.y);
    let ez = two_sum(b.z, minus_a.z);
    let fx = two_sum(c.x, minus_a.x);
    let fy = two_sum(c.y, minus_a.y);
    let fz = two_sum(c.z, minus_a.z);
    let nx = cross_term(ey, fz, ez, fy);
    let ny = cross_term(ez, fx, ex, fz);
    let nz = cross_term(ex, fy, ey, fx);
    // Halving a normalized double-f32 is exact.
    let root = sqrt_double(norm_squared(nx, ny, nz));
    let area = vec2<f32>(opaque(root.x * 0.5), opaque(root.y * 0.5));
    let la = max(max(abs(a.x), abs(a.y)), abs(a.z));
    let lb = max(max(abs(b.x), abs(b.y)), abs(b.z));
    let lc = max(max(abs(c.x), abs(c.y)), abs(c.z));
    let near = select(a, b, lb < la);
    let l_near = min(la, lb);
    let v = select(near, c, lc < l_near);
    let lv = min(l_near, lc);
    let le = max(max(abs(ex.x), abs(ey.x)), abs(ez.x));
    let lf = max(max(abs(fx.x), abs(fy.x)), abs(fz.x));
    var dot: vec2<f32>;
    if opaque(opaque(lv * le) * lf) <= opaque(opaque(opaque(4.0 * la) * lb) * lc) {
        dot = dot_double(v, nx, ny, nz);
    } else {
        dot = dot_double(a, cross_single(b.y, c.z, b.z, c.y), cross_single(b.z, c.x, b.x, c.z),
                         cross_single(b.x, c.y, b.y, c.x));
    }
    let volume = sixth_double(dot);
    return vec4<f32>(area, volume);
}

@compute @workgroup_size(256)
fn partial_sums(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let group = workgroup_id.x + workgroup_id.y * workgroups.x;
    let first = group * WORKGROUP_SIZE * TRIANGLES_PER_THREAD;
    var sum = vec4<f32>(0.0);
    for (var k = 0u; k < TRIANGLES_PER_THREAD; k += 1u) {
        let index = first + k * WORKGROUP_SIZE + local;
        if index < arrayLength(&triangles) {
            sum = add_quad(sum, triangle_terms(triangles[index].xyz));
        }
    }
    reduce_partial(sum, local, group);
}

// The same reduction over the prepared compact topology: (first corner,
// second and third corners as 16-bit two's-complement differences), half
// the bytes of the asset's vec4<u32> triangles.
@group(0) @binding(4) var<storage, read> compact: array<vec2<u32>>;

@compute @workgroup_size(256)
fn partial_sums_compact(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let group = workgroup_id.x + workgroup_id.y * workgroups.x;
    let first = group * WORKGROUP_SIZE * TRIANGLES_PER_THREAD;
    var sum = vec4<f32>(0.0);
    for (var k = 0u; k < TRIANGLES_PER_THREAD; k += 1u) {
        let index = first + k * WORKGROUP_SIZE + local;
        if index < arrayLength(&compact) {
            let entry = compact[index];
            let deltas = vec2<i32>(
                i32(entry.y << 16u) >> 16u,
                i32(entry.y) >> 16u,
            );
            let base = i32(entry.x);
            sum = add_quad(sum, triangle_terms(vec3<u32>(entry.x, u32(base + deltas.x),
                                                         u32(base + deltas.y))));
        }
    }
    reduce_partial(sum, local, group);
}

fn reduce_partial(sum: vec4<f32>, local: u32, group: u32) {
    tree[local] = sum;
    workgroupBarrier();
    for (var width = WORKGROUP_SIZE / 2u; width > 0u; width /= 2u) {
        if local < width {
            tree[local] = add_quad(tree[local], tree[local + width]);
        }
        workgroupBarrier();
    }
    if local == 0u && group < arrayLength(&partials) {
        partials[group] = tree[0];
    }
}

@compute @workgroup_size(256)
fn final_sums(@builtin(local_invocation_index) local: u32) {
    var sum = vec4<f32>(0.0);
    for (var index = local; index < arrayLength(&partials); index += WORKGROUP_SIZE) {
        sum = add_quad(sum, partials[index]);
    }
    tree[local] = sum;
    workgroupBarrier();
    for (var width = WORKGROUP_SIZE / 2u; width > 0u; width /= 2u) {
        if local < width {
            tree[local] = add_quad(tree[local], tree[local + width]);
        }
        workgroupBarrier();
    }
    if local == 0u {
        totals[0] = tree[0];
    }
}

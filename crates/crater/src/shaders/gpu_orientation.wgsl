// Consistent and positive orientation with exactly the CPU `orient_mesh`
// flips, regions and region order.
//
// Regions are connected over manifold edges (two uses by two different
// triangles, endpoints distinct). Every such edge requires the two flips to
// differ when both uses run in the same direction. A lock-free union-find
// with parity solves these constraints: each word is `parent << 1 | parity`
// (parity relative to the parent), a union hooks the larger root under the
// smaller with a compare-exchange and path halving only moves a parent to an
// ancestor, so every root is its region's lowest triangle. The CPU flood
// fill starts each region at that triangle with flip false; for an
// orientable region its flips are therefore exactly the parities relative to
// the root. A violated constraint (non-orientable region) raises a fallback
// flag: the CPU's flips there depend on its traversal order, so the host
// recomputes the whole result on the CPU.
//
// Positive orientation needs, per region, the sign of the CPU's f64
// compensated signed volume. Each triangle's term relative to the region's
// reference vertex is evaluated in f32 with a rigorous error bound and
// summed exactly as a 64-bit fixed-point integer (order independent). A
// region is flipped only when the sum is negative beyond the accumulated
// bound plus the CPU's own rounding; degenerate-triangle tests are likewise
// certified. Every uncertain case raises a fallback flag instead.
//
// Passes, one dispatch each: init, union_edges, flatten, edge_flags,
// accumulate (positive only), count_roots, scan_blocks, rank_roots, finalize.
struct Edge {
    vertices: vec2<u32>,
    incident_offset: u32,
    incident_count: u32,
}

override positive: bool = true;

@group(0) @binding(0) var<storage, read_write> parent: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read> edges: array<Edge>;
@group(0) @binding(2) var<storage, read> edge_incidents: array<vec4<u32>>;
// Source triangles, padded to vec4.
@group(0) @binding(3) var<storage, read> triangles: array<vec4<u32>>;
// Source positions as raw f32 bits, padded to vec4.
@group(0) @binding(4) var<storage, read> positions: array<vec4<u32>>;
// `root << 1 | parity` of every triangle.
@group(0) @binding(5) var<storage, read_write> labels: array<u32>;
// Region status bits, indexed by root triangle.
@group(0) @binding(6) var<storage, read_write> region_flags: array<atomic<u32>>;
// Consistent-winding volume term of every triangle.
@group(0) @binding(7) var<storage, read_write> terms: array<f32>;
// Per root: fixed-point volume (low, high word) and triangle count.
@group(0) @binding(8) var<storage, read_write> acc: array<atomic<u32>>;
// Roots per block of 1024 triangles, scanned in place; the last entry is the
// region count.
@group(0) @binding(9) var<storage, read_write> block_roots: array<u32>;
// [region count, fallback bits, non-manifold edges, flipped triangles,
//  largest term bound (f32 bits), 0, 0, 0]
@group(0) @binding(10) var<storage, read_write> status: array<atomic<u32>>;
// Oriented triangles, three tight u32 per triangle.
@group(0) @binding(11) var<storage, read_write> out_triangles: array<u32>;
// `region << 1 | flipped` of every triangle.
@group(0) @binding(12) var<storage, read_write> provenance: array<u32>;
// The flips alone, one bit per triangle (compact download).
@group(0) @binding(13) var<storage, read_write> flip_bits: array<atomic<u32>>;

const BLOCK: u32 = 1024u;

const BLOCKED: u32 = 1u;
const OPEN: u32 = 2u;
const DEGENERATE: u32 = 4u;
const UNCERTAIN: u32 = 8u;
const FLIP: u32 = 0x80000000u;

const FALLBACK_CONFLICT: u32 = 1u;
const FALLBACK_GEOMETRY: u32 = 2u;
const FALLBACK_SCALE: u32 = 4u;
const FALLBACK_VOLUME: u32 = 8u;

// 2^-24, the f32 unit roundoff.
const U: f32 = 5.9604645e-8;

fn thread_index(workgroup_id: vec3<u32>, workgroups: vec3<u32>, local: u32) -> u32 {
    return (workgroup_id.x + workgroup_id.y * workgroups.x) * 256u + local;
}

// Root and parity relative to it.
fn find(start: u32) -> vec2<u32> {
    var x = start;
    var parity = 0u;
    loop {
        let w = atomicLoad(&parent[x]);
        let p = w >> 1u;
        if p == x {
            break;
        }
        let wp = atomicLoad(&parent[p]);
        let g = wp >> 1u;
        let hop = (w ^ wp) & 1u;
        if g != p {
            // Path halving; losing the race is harmless.
            atomicCompareExchangeWeak(&parent[x], w, (g << 1u) | hop);
        }
        parity ^= hop;
        x = g;
    }
    return vec2<u32>(x, parity);
}

// Requires flip(a) ^ flip(b) == relation.
fn unite(a: u32, b: u32, relation: u32) {
    var fa = find(a);
    var fb = find(b);
    loop {
        if fa.x == fb.x {
            if (fa.y ^ fb.y) != relation {
                atomicOr(&status[1], FALLBACK_CONFLICT);
            }
            return;
        }
        let low = min(fa.x, fb.x);
        let high = max(fa.x, fb.x);
        let link = (low << 1u) | (fa.y ^ fb.y ^ relation);
        let result = atomicCompareExchangeWeak(&parent[high], high << 1u, link);
        if result.exchanged {
            return;
        }
        // `high` gained a parent meanwhile (or the weak exchange failed).
        fa = find(a);
        fb = find(b);
    }
}

@compute @workgroup_size(256)
fn init(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let t = thread_index(workgroup_id, workgroups, local);
    if t < arrayLength(&parent) {
        atomicStore(&parent[t], t << 1u);
        atomicStore(&region_flags[t], 0u);
        atomicStore(&acc[3u * t], 0u);
        atomicStore(&acc[3u * t + 1u], 0u);
        atomicStore(&acc[3u * t + 2u], 0u);
    }
    if t < 8u {
        atomicStore(&status[t], 0u);
    }
    if t < arrayLength(&flip_bits) {
        atomicStore(&flip_bits[t], 0u);
    }
}

@compute @workgroup_size(256)
fn union_edges(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let e = thread_index(workgroup_id, workgroups, local);
    if e >= arrayLength(&edges) {
        return;
    }
    let edge = edges[e];
    if edge.incident_count != 2u || edge.vertices.x == edge.vertices.y {
        return;
    }
    let first = edge_incidents[edge.incident_offset];
    let second = edge_incidents[edge.incident_offset + 1u];
    if first.x == second.x {
        return;
    }
    // Uses in the same direction need opposite flips.
    unite(first.x, second.x, select(0u, 1u, first.z == second.z));
}

// Each coordinate is zero or of magnitude in [2^-60, 2^40): no f32 operation
// below overflows, and no difference of two coordinates is subnormal.
fn coordinate_in_domain(bits: u32) -> bool {
    let magnitude = bits & 0x7fffffffu;
    let exponent = magnitude >> 23u;
    return magnitude == 0u || (exponent >= 67u && exponent < 167u);
}

fn in_domain(bits: vec4<u32>) -> bool {
    return coordinate_in_domain(bits.x) && coordinate_in_domain(bits.y)
        && coordinate_in_domain(bits.z);
}

// 2^-floor(log2(m)) for a positive normal m.
fn inverse_power(m: f32) -> f32 {
    return bitcast<f32>((254u - (bitcast<u32>(m) >> 23u)) << 23u);
}

// The CPU's `is_degenerate`: 0 no, 1 yes, 2 not certain in f32.
fn degenerate_class(tri: vec4<u32>, pa: vec3<f32>, pb: vec3<f32>, pc: vec3<f32>) -> u32 {
    if tri.x == tri.y || tri.y == tri.z || tri.z == tri.x {
        return 1u;
    }
    var ab = pb - pa;
    var ac = pc - pa;
    let mab = max(abs(ab.x), max(abs(ab.y), abs(ab.z)));
    let mac = max(abs(ac.x), max(abs(ac.y), abs(ac.z)));
    // An exactly zero edge vector: |ab x ac|^2 = 0 <= 0 on the CPU too.
    if mab == 0.0 || mac == 0.0 {
        return 1u;
    }
    // Power-of-two scaling is exact and leaves the predicate unchanged.
    ab *= inverse_power(mab);
    ac *= inverse_power(mac);
    let products = vec3<f32>(ab.y * ac.z, ab.z * ac.x, ab.x * ac.y);
    let opposite = vec3<f32>(ab.z * ac.y, ab.x * ac.z, ab.y * ac.x);
    let crossed = abs(products - opposite);
    // Rounding of the differences, products and subtraction (4u; 8u used),
    // plus flushed underflow.
    let slack = (abs(products) + abs(opposite)) * (8.0 * U) + vec3<f32>(7.888609e-31);
    let low = max(crossed - slack, vec3<f32>(0.0));
    let high = crossed + slack;
    let c_low = dot(low, low) * (1.0 - 8.0 * U);
    let c_high = dot(high, high) * (1.0 + 8.0 * U);
    let t = dot(ab, ab) * dot(ac, ac) * 1.0e-12;
    // 2^-16 relative margins dwarf every f32 and f64 rounding of t and c.
    if c_high < t * (1.0 - 1.5258789e-5) {
        return 1u;
    }
    if c_low > t * (1.0 + 1.5258789e-5) {
        return 0u;
    }
    return 2u;
}

var<workgroup> wg_max: atomic<u32>;

fn geometry(t: u32, root: u32, parity: u32) {
    let tri = triangles[t];
    let ra = positions[tri.x];
    let rb = positions[tri.y];
    let rc = positions[tri.z];
    let rr = positions[triangles[root].x];
    if !(in_domain(ra) && in_domain(rb) && in_domain(rc) && in_domain(rr)) {
        atomicOr(&region_flags[root], UNCERTAIN);
        terms[t] = 0.0;
        return;
    }
    let pa = bitcast<vec3<f32>>(ra.xyz);
    let pb = bitcast<vec3<f32>>(rb.xyz);
    let pc = bitcast<vec3<f32>>(rc.xyz);
    let kind = degenerate_class(tri, pa, pb, pc);
    if kind == 1u {
        atomicOr(&region_flags[root], DEGENERATE);
    } else if kind == 2u {
        atomicOr(&region_flags[root], UNCERTAIN);
    }
    // a . (b x c) relative to the region's reference vertex, evaluated as
    // the equal a . ((b - a) x (c - a)) so its terms do not cancel for small
    // faces far from the reference, and the sum of its six monomials'
    // magnitudes, which bounds its f32 error by 9u.
    let origin = bitcast<vec3<f32>>(rr.xyz);
    let a = pa - origin;
    let b = pb - pa;
    let c = pc - pa;
    let p = vec3<f32>(b.y * c.z, b.z * c.x, b.x * c.y);
    let q = vec3<f32>(b.z * c.y, b.x * c.z, b.y * c.x);
    let term = a.x * (p.x - q.x) + a.y * (p.y - q.y) + a.z * (p.z - q.z);
    let bound = abs(a.x) * (abs(p.x) + abs(q.x)) + abs(a.y) * (abs(p.y) + abs(q.y))
        + abs(a.z) * (abs(p.z) + abs(q.z));
    terms[t] = select(term, -term, parity == 1u);
    atomicMax(&wg_max, bitcast<u32>(bound));
}

@compute @workgroup_size(256)
fn flatten(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let t = thread_index(workgroup_id, workgroups, local);
    if local == 0u {
        atomicStore(&wg_max, 0u);
    }
    workgroupBarrier();
    if t < arrayLength(&labels) {
        let found = find(t);
        labels[t] = (found.x << 1u) | found.y;
        if positive {
            geometry(t, found.x, found.y);
        }
    }
    workgroupBarrier();
    if local == 0u {
        let m = atomicLoad(&wg_max);
        if m != 0u {
            atomicMax(&status[4], m);
        }
    }
}

fn mark(incident: u32, bit: u32) {
    atomicOr(&region_flags[labels[edge_incidents[incident].x] >> 1u], bit);
}

// The CPU's edge classes: degenerate (collapsed, or both uses by one
// triangle) and non-manifold edges block, boundary edges open their region.
@compute @workgroup_size(256)
fn edge_flags(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let e = thread_index(workgroup_id, workgroups, local);
    if e >= arrayLength(&edges) {
        return;
    }
    let edge = edges[e];
    let first = edge.incident_offset;
    let count = edge.incident_count;
    let degenerate = edge.vertices.x == edge.vertices.y
        || (count == 2u && edge_incidents[first].x == edge_incidents[first + 1u].x);
    if count == 1u && !degenerate {
        mark(first, OPEN);
    } else if degenerate || count > 2u {
        for (var i = 0u; i < count; i += 1u) {
            mark(first + i, BLOCKED);
        }
        if !degenerate {
            atomicAdd(&status[2], 1u);
        }
    }
}

var<workgroup> wg_lo: atomic<u32>;
var<workgroup> wg_hi: atomic<u32>;
var<workgroup> wg_count: atomic<u32>;
var<workgroup> wg_leader: u32;
var<workgroup> wg_scale: f32;

// 2^(29 - floor(log2(largest bound))): every |term| * scale < 2^30, so the
// truncated terms fit i32 and a region's sum fits i64. Zero when the scale
// is outside the supported range (the decision then falls back).
fn term_scale(bits: u32) -> f32 {
    let exponent = (bits >> 23u) & 0xffu;
    if bits == 0u || exponent < 37u || exponent > 252u {
        return 0.0;
    }
    return bitcast<f32>((283u - exponent) << 23u);
}

// Sums truncated fixed-point terms per root; the run of the workgroup's
// first root is pre-reduced in workgroup memory.
@compute @workgroup_size(256)
fn accumulate(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let n = arrayLength(&labels);
    let first = thread_index(workgroup_id, workgroups, 0u);
    if local == 0u {
        atomicStore(&wg_lo, 0u);
        atomicStore(&wg_hi, 0u);
        atomicStore(&wg_count, 0u);
        wg_leader = select(0xffffffffu, labels[min(first, n - 1u)] >> 1u, first < n);
        wg_scale = term_scale(atomicLoad(&status[4]));
    }
    workgroupBarrier();
    let leader = wg_leader;
    let t = first + local;
    if t < n {
        let root = labels[t] >> 1u;
        let q = i32(terms[t] * wg_scale);
        let lo = bitcast<u32>(q);
        let hi = select(0u, 0xffffffffu, q < 0i);
        if root == leader {
            let old = atomicAdd(&wg_lo, lo);
            atomicAdd(&wg_hi, hi + select(0u, 1u, old + lo < old));
            atomicAdd(&wg_count, 1u);
        } else {
            let old = atomicAdd(&acc[3u * root], lo);
            atomicAdd(&acc[3u * root + 1u], hi + select(0u, 1u, old + lo < old));
            atomicAdd(&acc[3u * root + 2u], 1u);
        }
    }
    workgroupBarrier();
    if local == 0u && leader != 0xffffffffu {
        let lo = atomicLoad(&wg_lo);
        let old = atomicAdd(&acc[3u * leader], lo);
        atomicAdd(&acc[3u * leader + 1u], atomicLoad(&wg_hi) + select(0u, 1u, old + lo < old));
        atomicAdd(&acc[3u * leader + 2u], atomicLoad(&wg_count));
    }
}

var<workgroup> scan: array<u32, 256>;

// Inclusive Hillis-Steele scan of one value per thread.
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

fn root_flags(block: u32, local: u32) -> vec4<u32> {
    var flags = vec4<u32>(0u);
    for (var k = 0u; k < 4u; k += 1u) {
        let t = block * BLOCK + local * 4u + k;
        if t < arrayLength(&labels) && (labels[t] >> 1u) == t {
            flags[k] = 1u;
        }
    }
    return flags;
}

@compute @workgroup_size(256)
fn count_roots(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    let flags = root_flags(block, local);
    let total = workgroup_inclusive_scan(local, flags.x + flags.y + flags.z + flags.w);
    if local == 255u && block + 1u < arrayLength(&block_roots) {
        block_roots[block] = total;
    }
}

// One workgroup: exclusive scan of the block counts, total at the end.
@compute @workgroup_size(256)
fn scan_blocks(@builtin(local_invocation_index) local: u32) {
    let blocks = arrayLength(&block_roots) - 1u;
    let per_thread = (blocks + 255u) / 256u;
    let first = local * per_thread;
    var sum = 0u;
    for (var i = first; i < min(first + per_thread, blocks); i += 1u) {
        sum += block_roots[i];
    }
    let inclusive = workgroup_inclusive_scan(local, sum);
    var running = inclusive - sum;
    for (var i = first; i < min(first + per_thread, blocks); i += 1u) {
        let count = block_roots[i];
        block_roots[i] = running;
        running += count;
    }
    if local == 255u {
        block_roots[blocks] = inclusive;
        atomicStore(&status[0], inclusive);
    }
}

// The CPU's positive-orientation status of the region rooted at `r`: skip
// blocked, open and degenerate regions, otherwise flip when the certified
// volume sign is negative. Uncertain regions raise a fallback flag.
fn decide(r: u32) {
    let flags = atomicLoad(&region_flags[r]);
    if (flags & (BLOCKED | OPEN | DEGENERATE)) != 0u {
        return;
    }
    if (flags & UNCERTAIN) != 0u {
        atomicOr(&status[1], FALLBACK_GEOMETRY);
        return;
    }
    let largest = atomicLoad(&status[4]);
    let scale = term_scale(largest);
    if scale == 0.0 {
        atomicOr(&status[1], FALLBACK_SCALE);
        return;
    }
    let lo = atomicLoad(&acc[3u * r]);
    let hi = atomicLoad(&acc[3u * r + 1u]);
    let count = atomicLoad(&acc[3u * r + 2u]);
    let negative = (hi >> 31u) == 1u;
    var mlo = lo;
    var mhi = hi;
    if negative {
        mlo = ~lo + 1u;
        mhi = ~hi + select(0u, 1u, mlo == 0u);
    }
    let magnitude = f32(mhi) * 4294967296.0 + f32(mlo);
    // Per term, in units of 1 / scale: f32 evaluation 9u and the CPU's f64
    // rounding (2^-19 of the largest bound), truncation (1) and flushed
    // underflow (2^-100); doubled for the f32 evaluation of this test.
    let per_term = bitcast<f32>(largest) * scale * 1.9073486e-6 + 1.0 + 7.888609e-31 * scale;
    let bound = 2.0 * f32(count) * per_term;
    if !(magnitude > bound) {
        atomicOr(&status[1], FALLBACK_VOLUME);
        return;
    }
    if negative {
        atomicOr(&region_flags[r], FLIP);
    }
}

// A root's region ID replaces its parent entry (labels keep the root).
@compute @workgroup_size(256)
fn rank_roots(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    let flags = root_flags(block, local);
    let count = flags.x + flags.y + flags.z + flags.w;
    var rank = block_roots[block] + workgroup_inclusive_scan(local, count) - count;
    for (var k = 0u; k < 4u; k += 1u) {
        if flags[k] == 1u {
            let r = block * BLOCK + local * 4u + k;
            atomicStore(&parent[r], rank);
            rank += 1u;
            if positive {
                decide(r);
            }
        }
    }
}

var<workgroup> wg_flipped: atomic<u32>;

@compute @workgroup_size(256)
fn finalize(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let t = thread_index(workgroup_id, workgroups, local);
    if local == 0u {
        atomicStore(&wg_flipped, 0u);
    }
    workgroupBarrier();
    if t < arrayLength(&labels) {
        let label = labels[t];
        let root = label >> 1u;
        let region = atomicLoad(&parent[root]);
        let flip = (label & 1u) ^ (atomicLoad(&region_flags[root]) >> 31u);
        let tri = triangles[t];
        let swap = flip == 1u;
        out_triangles[3u * t] = tri.x;
        out_triangles[3u * t + 1u] = select(tri.y, tri.z, swap);
        out_triangles[3u * t + 2u] = select(tri.z, tri.y, swap);
        provenance[t] = (region << 1u) | flip;
        if swap {
            atomicAdd(&wg_flipped, 1u);
            atomicOr(&flip_bits[t >> 5u], 1u << (t & 31u));
        }
    }
    workgroupBarrier();
    if local == 0u {
        let flipped = atomicLoad(&wg_flipped);
        if flipped != 0u {
            atomicAdd(&status[3], flipped);
        }
    }
}

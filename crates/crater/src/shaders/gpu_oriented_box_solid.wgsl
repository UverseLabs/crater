// Exact doubles are (high, low). Source and returned binary64 fields use little-endian words.
alias D = vec2<u32>;
struct Params {
    n: u32, h: u32, f: u32, mode: u32, tiles: u32, band: f32, disable_screen: u32, reserved1: u32
};
@group(0) @binding(0) var<uniform> arg: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> count: array<atomic<u32>, 2>;
@group(0) @binding(4) var<storage, read_write> cmd: array<u32, 6>;
@group(0) @binding(5) var<storage, read_write> report: array<u32, 80>;
const none = 0xFFFFFFFFu;
const halfD = D(0x3fe00000u, 0u);
const twoD = D(0x40000000u, 0u);
// Source: four u32 counts, three f64 anchor coordinates, all f32 source points,
// f32 hull offsets, then 22 words per frame (nine f64 axis coordinates and provenance).
fn fbase(f: u32) -> u32 {
    return 10u + 3u *(arg.n + arg.h) + 22u * f;
}
fn real(p: u32) -> D {
    return D(src[p + 1u], src[p]);
}
fn bits(id: u32, k: u32) -> u32 {
    return src[10u + 3u * id + k];
}
fn axis(f: u32, a: u32, k: u32) -> D {
    return real(fbase(f) + 6u * a + 2u * k);
}
fn coord(id: u32, k: u32, relative: bool) -> D {
    let x = f64_from_f32_bits(bits(id, k));
    if relative {
        return f64_sub(x, real(4u + k * 2u));
    }
    return x;
}
fn projection(id: u32, f: u32, a: u32, relative: bool) -> D {
    var s: D;
    for (var k = 0u; k < 3u; k++) {
        let term = f64_mul(coord(id, k, relative), axis(f, a, k));
        if k == 0u {
            s = term;
        }else {
            s = f64_add(s, term);
        }
    }
    return s;
}
fn key(x: D) -> D {
    if (x.x & 0x7fffffffu) == 0u && x.y == 0u {
        return D(0x80000000u, 0u);
    }
    if (x.x & 0x80000000u) != 0u {
        return~x;
    }
    return D(x.x ^ 0x80000000u, x.y);
}
struct Slot {
    v: D, id: u32
};
// Equal projections choose the lowest original source index, including signed-zero ties.
fn choose(a: Slot, b: Slot, side: u32) -> Slot {
    if a.id == none {
        return b;
    }
    if b.id == none {
        return a;
    }
    let x = key(a.v);
    let y = key(b.v);
    if all(x == y) {
        if a.id <= b.id {
            return a;
        }
        return b;
    }
    if (side == 0u && u64_lt(x, y)) ||(side == 1u && u64_lt(y, x)) {
        return a;
    }
    return b;
}
fn frame_id(slot: u32) -> u32 {
    if arg.mode == 1u {
        return src[3];
    }
    return buf[arg.f * 2u + slot];
}
fn idx(g: vec3<u32>, ng: vec3<u32>) -> u32 {
    return g.x + g.y * ng.x;
}
@compute @workgroup_size(1) fn reset() {
    atomicStore( & count[0], 0u);
    atomicStore( & count[1], 0x7f800000u);
}
fn float_rows(f: u32) -> array<vec3<f32>, 3> {
    var a: array<vec3<f32>, 3>;
    for (var j = 0u; j < 3u; j++) {
        a[j] = vec3<f32>(bitcast<f32>(f32_bits_from_f64(axis(f, j, 0u))), bitcast<f32>(f32_bits_from_f64(axis(f, j, 1u))), bitcast<f32>(f32_bits_from_f64(axis(f, j, 2u))));
    }
    return a;
}
fn float_projection(k: u32, a: array<vec3<f32>, 3>) -> vec3<f32> {
    let off = 10u + 3u *(arg.n + k);
    let p = bitcast<vec3<f32 >>(vec3<u32>(src[off], src[off + 1u], src[off + 2u]));
    return vec3<f32>(dot(p, a[0]), dot(p, a[1]), dot(p, a[2]));
}
// Widen each f32 extent and its volume product as in gpu_oriented_bounds.wgsl.
// The half-open pruning decision never excludes an exactly tied candidate.
fn intervals(ext: vec3<f32>) -> vec2<f32> {
    let low = max(ext * bitcast<f32>(0x3f7ffff0u) - vec3<f32>(arg.band), vec3<f32>(0.0));
    let hi = ext * bitcast<f32>(0x3f800008u) + vec3<f32>(arg.band);
    return vec2<f32>(low.x * low.y * low.z * bitcast<f32>(0x3f7ffff0u), hi.x * hi.y * hi.z * bitcast<f32>(0x3f800008u) + bitcast<f32>(0x0d800000u));
}
var<workgroup> sl: array<vec3<f32>, 64>;
var<workgroup> sh: array<vec3<f32>, 64>;
@compute @workgroup_size(64) fn seed_upper(@builtin(local_invocation_index) lane: u32) {
    let axes = float_rows(src[3]);
    var lo = vec3<f32>(3.402823466e38);
    var hi = - lo;
    for (var k = lane; k < arg.h; k += 64u) {
        let v = float_projection(k, axes);
        lo = min(lo, v);
        hi = max(hi, v);
    }
    sl[lane] = lo;
    sh[lane] = hi;
    workgroupBarrier();
    for (var w = 32u; w != 0u; w /= 2u) {
        if lane < w {
            sl[lane] = min(sl[lane], sl[lane + w]);
            sh[lane] = max(sh[lane], sh[lane + w]);
        }
        workgroupBarrier();
    }
    if lane == 0u {
        let upper = intervals(sh[0] - sl[0]).y;
        if upper >= 0.0 && upper <= 3.402823466e38 {
            atomicMin( & count[1], bitcast<u32>(upper));
        }
    }
}
@compute @workgroup_size(128) fn screen(@builtin(workgroup_id) g: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let f = idx(g, ng) * 128u + lid;
    if f >= arg.f {
        return;
    }
    let axes = float_rows(f);
    var lo = vec3<f32>(3.402823466e38);
    var hi = - lo;
    if arg.h> 1024u {
        let stride = max(1u, arg.h / 1024u);
        for (var k = 0u; k < arg.h; k += stride) {
            let v = float_projection(k, axes);
            lo = min(lo, v);
            hi = max(hi, v);
        }
        let lower = intervals(hi - lo).x;
        if lower> bitcast<f32>(atomicLoad( & count[1])) {
            buf[2u * f] = bitcast<u32>(lower);
            return;
        }
    }
    for (var k = 0u; k < arg.h; k++) {
        let v = float_projection(k, axes);
        lo = min(lo, v);
        hi = max(hi, v);
    }
    let pair = intervals(hi - lo);
    buf[2u * f] = bitcast<u32>(pair.x);
    if pair.y >= 0.0 && pair.y <= 3.402823466e38 {
        atomicMin( & count[1], bitcast<u32>(pair.y));
    }
}
@compute @workgroup_size(128) fn collect_frames(@builtin(workgroup_id) g: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let i = idx(g, ng) * 128u + lid;
    if arg.mode == 1u {
        if i == 0u {
            atomicStore( & count[0], 1u);
        }
        return;
    }
    if i < arg.f &&(arg.disable_screen != 0u || !(bitcast<f32>(buf[2u * i]) > bitcast<f32>(atomicLoad( & count[1])))) {
        let k = atomicAdd( & count[0], 1u);
        buf[2u * arg.f + k] = i;
    }
}
// The finite scratch budget is distributed among survivors on the device.
fn active_tiles(survivors: u32) -> u32 {
    return min(min(512u,(arg.n + 63u) / 64u), arg.tiles * arg.f / max(1u, survivors));
}
@compute @workgroup_size(1) fn indirect_args() {
    let n = atomicLoad( & count[0]);
    cmd[0] = active_tiles(n);
    cmd[1] = min(65535u, n);
    cmd[2] =(n + 65534u) / 65535u;
    cmd[3] = min(65535u, n);
    cmd[4] =(n + 65534u) / 65535u;
    cmd[5] = 1u;
}
// Work storage holds intervals, compacted frame indices, six partial support indices
// per tile, and per-frame volume, area and six source indices.
fn partial(slot: u32, tiles: u32, t: u32, j: u32) -> u32 {
    return 3u * arg.f +(slot * tiles + t) * 6u + j;
}
fn record(slot: u32) -> u32 {
    return arg.f *(3u + 6u * arg.tiles) + 10u * slot;
}
var<workgroup> sharedSlots: array<Slot, 384>;
@compute @workgroup_size(64) fn scan_supports(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let slot = g.y + 65535u * g.z;
    let survivors = atomicLoad( & count[0]);
    let tiles = active_tiles(survivors);
    let valid = slot < survivors;
    var f = 0u;
    if valid {
        f = frame_id(slot);
    }
    var best: array<Slot, 6>;
    for (var j = 0u; j < 6u; j++) {
        best[j] = Slot(D(0u), none);
    }
    for (var i = g.x * 64u + lane; valid && i < arg.n; i += tiles * 64u) {
        for (var j = 0u; j < 3u; j++) {
            let v = Slot(projection(i, f, j, true), i);
            best[2u * j] = choose(best[2u * j], v, 0u);
            best[2u * j + 1u] = choose(best[2u * j + 1u], v, 1u);
        }
    }
    for (var j = 0u; j < 6u; j++) {
        sharedSlots[64u * j + lane] = best[j];
    }
    workgroupBarrier();
    for (var w = 32u; w != 0u; w /= 2u) {
        if lane < w {
            for (var j = 0u; j < 6u; j++) {
                let a = 64u * j + lane;
                sharedSlots[a] = choose(sharedSlots[a], sharedSlots[a + w], j % 2u);
            }
        }
        workgroupBarrier();
    }
    if valid && lane < 6u {
        buf[partial(slot, tiles, g.x, lane)] = sharedSlots[lane * 64u].id;
    }
}
fn write_pair(at: u32, x: D) {
    buf[at] = x.x;
    buf[at + 1u] = x.y;
}
fn read_pair(at: u32) -> D {
    return D(buf[at], buf[at + 1u]);
}
fn greater(a: D, b: D) -> D {
    if u64_lt(key(a), key(b)) {
        return b;
    }
    return a;
}
struct Metrics {
    v: D, s: D, area: D, length: D
};
// Preserve the CPU operation order for products, sums, and final box selection.
fn metrics(h: array<D, 3>) -> Metrics {
    var e: array<D, 3>;
    var a: array<D, 3>;
    for (var j = 0u; j < 3u; j++) {
        e[j] = f64_mul(h[j], twoD);
    }
    for (var j = 0u; j < 3u; j++) {
        a[j] = f64_mul(e[j], e[(j + 1u) % 3u]);
    }
    return Metrics(f64_mul(f64_mul(e[0], e[1]), e[2]), f64_mul(twoD, f64_add(f64_add(a[0], a[1]), a[2])), greater(greater(a[0], a[1]), a[2]), greater(greater(e[0], e[1]), e[2]));
}
@compute @workgroup_size(64) fn finish_frame(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let s = g.x + 65535u * g.y;
    let survivors = atomicLoad( & count[0]);
    let valid = s < survivors;
    let tiles = active_tiles(survivors);
    var f = 0u;
    if valid {
        f = frame_id(s);
    }
    for (var j = 0u; j < 6u; j++) {
        var best = Slot(D(0u), none);
        for (var t = lane; valid && t < tiles; t += 64u) {
            let id = buf[partial(s, tiles, t, j)];
            if id != none {
                best = choose(best, Slot(projection(id, f, j / 2u, true), id), j % 2u);
            }
        }
        sharedSlots[j * 64u + lane] = best;
    }
    workgroupBarrier();
    for (var width = 32u; width != 0u; width /= 2u) {
        if lane < width {
            for (var j = 0u; j < 6u; j++) {
                let at = j * 64u + lane;
                sharedSlots[at] = choose(sharedSlots[at], sharedSlots[at + width], j % 2u);
            }
        }
        workgroupBarrier();
    }
    if valid && lane == 0u {
        let dest = record(s);
        var half_extents: array<D, 3>;
        for (var j = 0u; j < 6u; j++) {
            buf[dest + 4u + j] = sharedSlots[j * 64u].id;
        }
        for (var j = 0u; j < 3u; j++) {
            half_extents[j] = f64_mul(f64_sub(sharedSlots[(2u * j + 1u) * 64u].v, sharedSlots[(2u * j) * 64u].v), halfD);
        }
        let m = metrics(half_extents);
        write_pair(dest, m.v);
        write_pair(dest + 2u, m.s);
    }
}
// Report layout in u32 words: center at 0, axes at 6, half-extents at 24,
// dimension and provenance at 30, six witnesses at 35, and four metrics at 71.
// Word 79 records the absence of the optional planar report for solid input.
fn wr(at: u32, x: D) {
    report[at] = x.y;
    report[at + 1u] = x.x;
}
@compute @workgroup_size(1) fn emit() {
    let total = atomicLoad( & count[0]);
    var best = 0u;
    for (var s = 1u; s < total; s++) {
        let a = record(s);
        let b = record(best);
        let av = read_pair(a);
        let bv = read_pair(b);
        let aa = read_pair(a + 2u);
        let ba = read_pair(b + 2u);
        if u64_lt(av, bv) ||(all(av == bv) &&(u64_lt(aa, ba) ||(all(aa == ba) && frame_id(s) < frame_id(best)))) {
            best = s;
        }
    }
    let f = frame_id(best);
    let b = record(best);
    var rel: array<D, 6>;
    var mid: array<D, 3>;
    var h: array<D, 3>;
    for (var j = 0u; j < 6u; j++) {
        let id = buf[b + 4u + j];
        let at = 35u + 6u * j;
        report[at] = id;
        for (var k = 0u; k < 3u; k++) {
            report[at + 1u + k] = bits(id, k);
        }
        wr(at + 4u, projection(id, f, j / 2u, false));
        rel[j] = projection(id, f, j / 2u, true);
    }
    for (var j = 0u; j < 3u; j++) {
        mid[j] = f64_add(f64_mul(rel[2u * j], halfD), f64_mul(rel[2u * j + 1u], halfD));
        h[j] = f64_mul(f64_sub(rel[2u * j + 1u], rel[2u * j]), halfD);
        wr(24u + 2u * j, h[j]);
    }
    for (var k = 0u; k < 3u; k++) {
        var terms: array<D, 3>;
        for (var j = 0u; j < 3u; j++) {
            let ax = axis(f, j, k);
            wr(6u + 6u * j + 2u * k, ax);
            terms[j] = f64_mul(ax, mid[j]);
        }
        wr(k * 2u, f64_add(real(4u + 2u * k), f64_add(terms[0], f64_add(terms[1], terms[2]))));
    }
    report[30] = 4u;
    for (var k = 0u; k < 4u; k++) {
        report[31u + k] = src[fbase(f) + 18u + k];
    }
    let m = metrics(h);
    wr(71u, m.v);
    wr(73u, m.s);
    wr(75u, m.area);
    wr(77u, m.length);
    report[79] = 0u;
}

// Exact mesh-repair diagnosis (`crate::repair::diagnose_mesh_repair`):
// indexed edge incidence (boundary, non-manifold and orientation counts plus
// the boundary uses), unreferenced vertices, disconnected vertex fans,
// position-exact duplicate facets and the self-intersection broad and
// narrow phase. Everything except the narrow phase is integer arithmetic on
// indices and exact bit patterns. The narrow phase evaluates the CPU's exact
// orientation signs as f32 filters with conservative error bounds; a pair
// any filter cannot decide, and every coplanar configuration, is listed for
// the host's exact predicates.
struct Params {
    vertex_count: u32,
    triangle_count: u32,
    corner_count: u32,
    edge_slots: u32,
    weld_mask: u32,
    triangle_mask: u32,
    list_capacity: u32,
    sort_count: u32,
    grid_mask: u32,
    entry_capacity: u32,
    pair_capacity: u32,
    pad1: u32,
}

struct ScanParams {
    base: u32,
    parent: u32,
    count: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read> triangles: array<u32>;
// Per edge hash slot: (lowest corner + 1, highest corner). 0 = empty.
@group(0) @binding(3) var<storage, read_write> edge_pairs: array<atomic<u32>>;
// Per edge hash slot: (uses, uses with from < to).
@group(0) @binding(4) var<storage, read_write> edge_counts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> corner_slot: array<u32>;
// Status words, see the C_* constants; the extent histogram at HISTOGRAM.
@group(0) @binding(6) var<storage, read_write> counters: array<atomic<u32>>;
// Vertex degrees, scanned in place to inclusive offsets (plus scan levels);
// later the grid slot counts.
@group(0) @binding(7) var<storage, read_write> scan_words: array<u32>;
@group(0) @binding(8) var<storage, read_write> scan_atomic: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> incident: array<u32>;
@group(0) @binding(10) var<storage, read_write> fill: array<atomic<u32>>;
@group(0) @binding(11) var<storage, read_write> weld_table: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read_write> reps: array<u32>;
@group(0) @binding(13) var<storage, read_write> triangle_table: array<atomic<u32>>;
@group(0) @binding(14) var<storage, read_write> triangle_slot: array<u32>;
// (from, to, triangle) of every boundary use.
@group(0) @binding(15) var<storage, read_write> boundary_out: array<u32>;
// (duplicate, kept | same-winding << 31).
@group(0) @binding(16) var<storage, read_write> duplicate_out: array<u32>;
// Vertices whose fan the host decides.
@group(0) @binding(17) var<storage, read_write> irregular_out: array<u32>;
@group(0) @binding(18) var<uniform> scan_params: ScanParams;
// Self-intersection: per triangle the (min xyz, max xyz) bit patterns and
// the degeneracy class (stride 8).
@group(0) @binding(19) var<storage, read_write> bounds: array<u32>;
// (triangle, index of the cell in its cover) per grid entry.
@group(0) @binding(22) var<storage, read_write> entries: array<vec2<u32>>;
// (a, b, kind | shared << 8) of actionable contacts, then from
// 3 * pair_capacity the (a, b) pairs the host decides exactly.
@group(0) @binding(23) var<storage, read_write> pair_out: array<u32>;

const WG: u32 = 256u;
const NONE: u32 = 0xffffffffu;

const C_BOUNDARY: u32 = 0u;
const C_NON_MANIFOLD: u32 = 1u;
const C_ORIENTATION: u32 = 2u;
const C_BOUNDARY_USES: u32 = 3u;
const C_DUPLICATES: u32 = 4u;
const C_IRREGULAR: u32 = 5u;
const C_FANS: u32 = 6u;
const C_UNREFERENCED: u32 = 7u;
const C_OVERFLOW: u32 = 8u;
// Candidate pairs (all three bounding-box axes overlap), 64 bits.
const C_CANDIDATES_LO: u32 = 9u;
const C_CANDIDATES_HI: u32 = 10u;
const C_NARROW_LO: u32 = 11u;
const C_NARROW_HI: u32 = 12u;
const C_IGNORED: u32 = 13u;
const C_CONTACTS: u32 = 14u;
const C_AMBIGUOUS: u32 = 15u;
const C_SI_OVERFLOW: u32 = 16u;
const C_CELL_EXPONENT: u32 = 17u;
const C_ENTRIES: u32 = 18u;
const HISTOGRAM: u32 = 32u;

fn invocation(workgroup_id: vec3<u32>, workgroups: vec3<u32>, local: u32) -> u32 {
    return (workgroup_id.x + workgroup_id.y * workgroups.x) * WG + local;
}

fn mix32(value: u32) -> u32 {
    var h = value;
    h ^= h >> 16u;
    h *= 0x85ebca6bu;
    h ^= h >> 13u;
    h *= 0xc2b2ae35u;
    h ^= h >> 16u;
    return h;
}

fn hash3(key: vec3<u32>) -> u32 {
    return mix32(key.x ^ mix32(key.y ^ mix32(key.z + 0x9e3779b9u)));
}

fn next_corner(c: u32) -> u32 {
    return select(c + 1u, c - 2u, c % 3u == 2u);
}

fn previous_corner(c: u32) -> u32 {
    return select(c - 1u, c + 2u, c % 3u == 0u);
}

fn edge_key(c: u32) -> vec2<u32> {
    let a = triangles[c];
    let b = triangles[next_corner(c)];
    return vec2<u32>(min(a, b), max(a, b));
}

// 64-bit counter addition from two 32-bit atomics: the adder whose addition
// wraps the low word carries.
fn add64(lo: u32, hi_index: u32, lo_index: u32, hi: u32) {
    if lo != 0u {
        let old = atomicAdd(&counters[lo_index], lo);
        if old > 0xffffffffu - lo {
            atomicAdd(&counters[hi_index], 1u);
        }
    }
    if hi != 0u {
        atomicAdd(&counters[hi_index], hi);
    }
}

// ---------------------------------------------------------------- edges --

@compute @workgroup_size(256)
fn corner_insert(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let c = invocation(workgroup_id, workgroups, local);
    if c >= params.corner_count {
        return;
    }
    let from_vertex = triangles[c];
    let to_vertex = triangles[next_corner(c)];
    let key = vec2<u32>(min(from_vertex, to_vertex), max(from_vertex, to_vertex));
    var slot = hash3(vec3<u32>(key, 0x51ed27u)) % params.edge_slots;
    var found = false;
    let limit = params.edge_slots + 64u;
    for (var probe = 0u; probe < limit; probe += 1u) {
        let result = atomicCompareExchangeWeak(&edge_pairs[2u * slot], 0u, c + 1u);
        if result.exchanged {
            found = true;
            break;
        }
        if result.old_value == 0u {
            continue;
        }
        if all(edge_key(result.old_value - 1u) == key) {
            atomicMin(&edge_pairs[2u * slot], c + 1u);
            found = true;
            break;
        }
        slot += 1u;
        if slot == params.edge_slots {
            slot = 0u;
        }
    }
    if !found {
        atomicStore(&counters[C_OVERFLOW], 1u);
        corner_slot[c] = 0u;
        return;
    }
    atomicMax(&edge_pairs[2u * slot + 1u], c);
    atomicAdd(&edge_counts[2u * slot], 1u);
    if from_vertex < to_vertex {
        atomicAdd(&edge_counts[2u * slot + 1u], 1u);
    }
    corner_slot[c] = slot;
    atomicAdd(&scan_atomic[from_vertex], 1u);
}

@compute @workgroup_size(256)
fn edge_classify(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let c = invocation(workgroup_id, workgroups, local);
    if c >= params.corner_count {
        return;
    }
    let slot = corner_slot[c];
    let count = atomicLoad(&edge_counts[2u * slot]);
    if count == 1u {
        let index = atomicAdd(&counters[C_BOUNDARY_USES], 1u);
        if index < params.list_capacity {
            boundary_out[3u * index] = triangles[c];
            boundary_out[3u * index + 1u] = triangles[next_corner(c)];
            boundary_out[3u * index + 2u] = c / 3u;
        }
    }
    if atomicLoad(&edge_pairs[2u * slot]) != c + 1u {
        return;
    }
    let forward = atomicLoad(&edge_counts[2u * slot + 1u]);
    if count == 1u {
        atomicAdd(&counters[C_BOUNDARY], 1u);
    } else if count == 2u {
        // Balance = forward - backward.
        if 2u * forward != count {
            atomicAdd(&counters[C_ORIENTATION], 1u);
        }
    } else {
        atomicAdd(&counters[C_NON_MANIFOLD], 1u);
    }
}

// ----------------------------------------------------------------- scan --

var<workgroup> scan_shared: array<u32, 256>;

// Inclusive scan of 1024-word blocks of level `scan_params`; block totals go
// to the parent level.
@compute @workgroup_size(256)
fn scan_local(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    let first = block * 1024u + local * 4u;
    var values = vec4<u32>(0u);
    for (var i = 0u; i < 4u; i += 1u) {
        if first + i < scan_params.count {
            values[i] = scan_words[scan_params.base + first + i];
        }
    }
    values.y += values.x;
    values.z += values.y;
    values.w += values.z;
    scan_shared[local] = values.w;
    workgroupBarrier();
    for (var offset = 1u; offset < 256u; offset *= 2u) {
        var add = 0u;
        if local >= offset {
            add = scan_shared[local - offset];
        }
        workgroupBarrier();
        scan_shared[local] += add;
        workgroupBarrier();
    }
    var before = 0u;
    if local > 0u {
        before = scan_shared[local - 1u];
    }
    for (var i = 0u; i < 4u; i += 1u) {
        if first + i < scan_params.count {
            scan_words[scan_params.base + first + i] = values[i] + before;
        }
    }
    if local == 255u && block * 1024u < scan_params.count {
        scan_words[scan_params.parent + block] = scan_shared[255];
    }
}

@compute @workgroup_size(256)
fn scan_add(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let index = invocation(workgroup_id, workgroups, local);
    let block = index / 1024u;
    if index >= scan_params.count || block == 0u {
        return;
    }
    scan_words[scan_params.base + index] += scan_words[scan_params.parent + block - 1u];
}

// ----------------------------------------------------------------- fans --

fn vertex_range(v: u32) -> vec2<u32> {
    var start = 0u;
    if v > 0u {
        start = scan_words[v - 1u];
    }
    return vec2<u32>(start, scan_words[v]);
}

@compute @workgroup_size(256)
fn fan_scatter(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let c = invocation(workgroup_id, workgroups, local);
    if c >= params.corner_count {
        return;
    }
    let v = triangles[c];
    let range = vertex_range(v);
    incident[range.x + atomicAdd(&fill[v], 1u)] = c;
}

fn edge_use_count(slot: u32) -> u32 {
    return atomicLoad(&edge_counts[2u * slot]);
}

// The other triangle across a two-use edge slot, or NONE.
fn across(slot: u32, triangle: u32) -> u32 {
    if edge_use_count(slot) != 2u {
        return NONE;
    }
    let low = atomicLoad(&edge_pairs[2u * slot]) - 1u;
    let high = atomicLoad(&edge_pairs[2u * slot + 1u]);
    if low / 3u == triangle {
        return high / 3u;
    }
    return low / 3u;
}

// The corner of `triangle` at vertex `v` (unique for a regular fan).
fn corner_at(triangle: u32, v: u32) -> u32 {
    let base = 3u * triangle;
    if triangles[base] == v {
        return base;
    }
    if triangles[base + 1u] == v {
        return base + 1u;
    }
    return base + 2u;
}

// Number of further fan triangles reached from `start` leaving through
// `slot`; `cycle` reports a return to `start`.
fn walk(v: u32, start: u32, first_slot: u32, n: u32) -> vec2<u32> {
    var slot = first_slot;
    var current = start;
    var steps = 0u;
    for (var step = 0u; step < n; step += 1u) {
        let other = across(slot, current);
        if other == NONE {
            return vec2<u32>(steps, 0u);
        }
        if other == start {
            return vec2<u32>(steps, 1u);
        }
        steps += 1u;
        let c = corner_at(other, v);
        let outgoing = corner_slot[c];
        let incoming = corner_slot[previous_corner(c)];
        slot = select(outgoing, incoming, outgoing == slot);
        current = other;
    }
    return vec2<u32>(steps, 0u);
}

// Disconnected fans (the CPU `disconnected_vertex_fans`) and unreferenced
// vertices. A fan whose triangles all use the vertex once and whose edges at
// the vertex have at most two uses is a union of paths and cycles that one
// walk in each direction covers; every other fan is listed for the host.
@compute @workgroup_size(256)
fn fan_check(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let v = invocation(workgroup_id, workgroups, local);
    if v >= params.vertex_count {
        return;
    }
    let range = vertex_range(v);
    let n = range.y - range.x;
    if n == 0u {
        atomicAdd(&counters[C_UNREFERENCED], 1u);
        return;
    }
    if n == 1u {
        return;
    }
    var regular = true;
    for (var i = range.x; i < range.y; i += 1u) {
        let c = incident[i];
        let t = c - c % 3u;
        let a = triangles[t];
        let b = triangles[t + 1u];
        let d = triangles[t + 2u];
        if a == b || b == d || d == a || edge_use_count(corner_slot[c]) > 2u
            || edge_use_count(corner_slot[previous_corner(c)]) > 2u {
            regular = false;
            break;
        }
    }
    if !regular {
        let index = atomicAdd(&counters[C_IRREGULAR], 1u);
        if index < params.list_capacity {
            irregular_out[index] = v;
        }
        return;
    }
    let c0 = incident[range.x];
    let t0 = c0 / 3u;
    var visited = 1u;
    let forward = walk(v, t0, corner_slot[c0], n);
    visited += forward.x;
    if forward.y == 0u {
        visited += walk(v, t0, corner_slot[previous_corner(c0)], n).x;
    }
    if visited != n {
        atomicAdd(&counters[C_FANS], 1u);
    }
}

// ----------------------------------------------------------- duplicates --

fn canonical_bits(value: f32) -> u32 {
    let bits = bitcast<u32>(value);
    return select(bits, 0u, (bits & 0x7fffffffu) == 0u);
}

fn position_key(vertex: u32) -> vec3<u32> {
    return vec3<u32>(
        canonical_bits(positions[3u * vertex]),
        canonical_bits(positions[3u * vertex + 1u]),
        canonical_bits(positions[3u * vertex + 2u]),
    );
}

@compute @workgroup_size(256)
fn weld_insert(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let v = invocation(workgroup_id, workgroups, local);
    if v >= params.vertex_count {
        return;
    }
    let key = position_key(v);
    var slot = hash3(key) & params.weld_mask;
    let limit = 2u * params.weld_mask + 64u;
    var found = false;
    for (var probe = 0u; probe < limit; probe += 1u) {
        let result = atomicCompareExchangeWeak(&weld_table[slot], 0u, v + 1u);
        if result.exchanged {
            found = true;
            break;
        }
        if result.old_value == 0u {
            continue;
        }
        if all(position_key(result.old_value - 1u) == key) {
            atomicMin(&weld_table[slot], v + 1u);
            found = true;
            break;
        }
        slot = (slot + 1u) & params.weld_mask;
    }
    if !found {
        atomicStore(&counters[C_OVERFLOW], 1u);
    }
    reps[v] = slot;
}

@compute @workgroup_size(256)
fn weld_resolve(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let v = invocation(workgroup_id, workgroups, local);
    if v >= params.vertex_count {
        return;
    }
    reps[v] = atomicLoad(&weld_table[reps[v]]) - 1u;
}

fn welded(triangle: u32) -> vec3<u32> {
    return vec3<u32>(
        reps[triangles[3u * triangle]],
        reps[triangles[3u * triangle + 1u]],
        reps[triangles[3u * triangle + 2u]],
    );
}

fn unoriented_key(t: vec3<u32>) -> vec3<u32> {
    let low = min(t.x, min(t.y, t.z));
    let high = max(t.x, max(t.y, t.z));
    return vec3<u32>(low, t.x + t.y + t.z - low - high, high);
}

@compute @workgroup_size(256)
fn duplicate_insert(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let triangle = invocation(workgroup_id, workgroups, local);
    if triangle >= params.triangle_count {
        return;
    }
    let key = unoriented_key(welded(triangle));
    var slot = hash3(key) & params.triangle_mask;
    let limit = 2u * params.triangle_mask + 64u;
    var found = false;
    for (var probe = 0u; probe < limit; probe += 1u) {
        let result = atomicCompareExchangeWeak(&triangle_table[slot], 0u, triangle + 1u);
        if result.exchanged {
            found = true;
            break;
        }
        if result.old_value == 0u {
            continue;
        }
        if all(unoriented_key(welded(result.old_value - 1u)) == key) {
            atomicMin(&triangle_table[slot], triangle + 1u);
            found = true;
            break;
        }
        slot = (slot + 1u) & params.triangle_mask;
    }
    if !found {
        atomicStore(&counters[C_OVERFLOW], 1u);
    }
    triangle_slot[triangle] = slot;
}

@compute @workgroup_size(256)
fn duplicate_resolve(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let triangle = invocation(workgroup_id, workgroups, local);
    if triangle >= params.triangle_count {
        return;
    }
    let kept = atomicLoad(&triangle_table[triangle_slot[triangle]]) - 1u;
    if kept == triangle {
        return;
    }
    let t = welded(triangle);
    let k = welded(kept);
    let same = all(t == k) || all(t == k.yzx) || all(t == k.zxy);
    let index = atomicAdd(&counters[C_DUPLICATES], 1u);
    if index < params.list_capacity {
        duplicate_out[2u * index] = triangle;
        duplicate_out[2u * index + 1u] = kept | select(0u, 0x80000000u, same);
    }
}

// ---------------------------------------------------- self-intersection --
//
// Bounds and classes, then the candidate pairs (bounding boxes overlapping
// on all three axes) from a uniform hash grid that reports each pair once,
// in the cell holding the low corner of the intersection of the two boxes;
// every candidate is counted (64 bits) and narrow-tested in place.

const NONDEGENERATE: u32 = 0u;
const DEGENERATE: u32 = 1u;
const UNDECIDED: u32 = 2u;
// Coordinates outside the range the filters are certified for.
const OUT_OF_RANGE: u32 = 4u;
const MAX_COVER: u32 = 4096u;

var<private> undecided: bool;

fn point(vertex: u32) -> vec3<f32> {
    return vec3<f32>(
        positions[3u * vertex],
        positions[3u * vertex + 1u],
        positions[3u * vertex + 2u],
    );
}

fn point_bits(vertex: u32) -> vec3<u32> {
    return vec3<u32>(
        bitcast<u32>(positions[3u * vertex]),
        bitcast<u32>(positions[3u * vertex + 1u]),
        bitcast<u32>(positions[3u * vertex + 2u]),
    );
}

fn bound_min(t: u32) -> vec3<f32> {
    return bitcast<vec3<f32>>(vec3<u32>(bounds[8u * t], bounds[8u * t + 1u], bounds[8u * t + 2u]));
}

fn bound_max(t: u32) -> vec3<f32> {
    return bitcast<vec3<f32>>(vec3<u32>(bounds[8u * t + 3u], bounds[8u * t + 4u], bounds[8u * t + 5u]));
}

fn triangle_class(t: u32) -> u32 {
    return bounds[8u * t + 6u] & 7u;
}

// Zero, or a magnitude in [2^-100, 2^30]: differences of such values are
// zero or normal, and every filter product stays finite. Decided on the raw
// bits, before any float comparison: a device that flushes subnormals
// (D3D12) would otherwise see a subnormal as zero, in range.
fn in_range(bits: vec3<u32>) -> bool {
    let m = bits & vec3<u32>(0x7fffffffu);
    let ok = (m == vec3<u32>(0u)) | ((m >= vec3<u32>(0x0d800000u)) & (m <= vec3<u32>(0x4e800000u)));
    return all(ok);
}

// A nonzero magnitude below the normal range. A flushing device compares it
// equal to zero and to its neighbours, so neither the classes nor the
// box-overlap tests are certified: the host diagnoses the mesh instead.
fn subnormal(bits: vec3<u32>) -> bool {
    let m = bits & vec3<u32>(0x7fffffffu);
    return any((m != vec3<u32>(0u)) & (m < vec3<u32>(0x00800000u)));
}

// Sign of the CPU `orient2` (the exact sign of (a - c) x (b - c)). Exact
// zeros are recognized from equal coordinates; anything else the f32 error
// bound cannot decide marks the pair undecided.
fn orient2(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> i32 {
    if all(a == b) || all(a == c) || all(b == c) {
        return 0;
    }
    let zac = a == c;
    let zbc = b == c;
    if (zac.x || zbc.y) && (zac.y || zbc.x) {
        return 0;
    }
    let ac = a - c;
    let bc = b - c;
    let left = ac.x * bc.y;
    let right = ac.y * bc.x;
    let determinant = left - right;
    let permanent = abs(left) + abs(right);
    if permanent < 8.673617379884035e-19 {
        undecided = true;
        return 0;
    }
    let bound = permanent * 9.5367431640625e-7;
    if determinant > bound {
        return 1;
    }
    if determinant < -bound {
        return -1;
    }
    undecided = true;
    return 0;
}

// Sign of the CPU `orient3` (minus the determinant of a-d, b-d, c-d).
fn orient3(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>) -> i32 {
    if all(a == b) || all(a == c) || all(a == d) || all(b == c) || all(b == d) || all(c == d) {
        return 0;
    }
    let zad = a == d;
    let zbd = b == d;
    let zcd = c == d;
    if (zad.x || zbd.y || zcd.z) && (zad.x || zbd.z || zcd.y) && (zad.y || zbd.z || zcd.x)
        && (zad.y || zbd.x || zcd.z) && (zad.z || zbd.x || zcd.y) && (zad.z || zbd.y || zcd.x) {
        return 0;
    }
    let ad = a - d;
    let bd = b - d;
    let cd = c - d;
    let m1 = bd.y * cd.z;
    let m2 = bd.z * cd.y;
    let m3 = bd.z * cd.x;
    let m4 = bd.x * cd.z;
    let m5 = bd.x * cd.y;
    let m6 = bd.y * cd.x;
    let determinant = ad.x * (m1 - m2) + ad.y * (m3 - m4) + ad.z * (m5 - m6);
    let permanent = (abs(m1) + abs(m2)) * abs(ad.x) + (abs(m3) + abs(m4)) * abs(ad.y)
        + (abs(m5) + abs(m6)) * abs(ad.z);
    if permanent < 8.673617379884035e-19 {
        undecided = true;
        return 0;
    }
    let bound = permanent * 1.9073486328125e-6;
    if determinant > bound {
        return -1;
    }
    if determinant < -bound {
        return 1;
    }
    undecided = true;
    return 0;
}

fn collinear3(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> bool {
    return orient2(a.xy, b.xy, c.xy) == 0 && orient2(a.xz, b.xz, c.xz) == 0
        && orient2(a.yz, b.yz, c.yz) == 0;
}

const SEGMENT_NONE: u32 = 0u;
const SEGMENT_BOUNDARY: u32 = 1u;
const SEGMENT_PROPER: u32 = 2u;

const KIND_PROPER: u32 = 0u;
const KIND_COPLANAR: u32 = 1u;
const KIND_BOUNDARY: u32 = 2u;
const KIND_NONE: u32 = 3u;

fn is_vertex(p: vec3<f32>, t0: vec3<f32>, t1: vec3<f32>, t2: vec3<f32>) -> bool {
    return all(p == t0) || all(p == t1) || all(p == t2);
}

// The CPU `segment_triangle_contact`, given the segment end sides
// (`orient3` of the triangle and each end). Of the segments inside the
// plane (both sides zero) only an edge of the triangle itself (both ends at
// its vertices) is decided: it touches the triangle on its boundary. Any
// other needs the CPU's projected 2D tests: the pair is left undecided.
fn segment_triangle_contact(
    s0: vec3<f32>, s1: vec3<f32>, side0: i32, side1: i32,
    t0: vec3<f32>, t1: vec3<f32>, t2: vec3<f32>,
) -> u32 {
    if side0 != 0 && side0 == side1 {
        return SEGMENT_NONE;
    }
    if side0 == 0 && side1 == 0 {
        if !is_vertex(s0, t0, t1, t2) || !is_vertex(s1, t0, t1, t2) {
            undecided = true;
        }
        return SEGMENT_BOUNDARY;
    }
    let e0 = orient3(s0, s1, t0, t1);
    let e1 = orient3(s0, s1, t1, t2);
    let e2 = orient3(s0, s1, t2, t0);
    let inside = (e0 >= 0 && e1 >= 0 && e2 >= 0) || (e0 <= 0 && e1 <= 0 && e2 <= 0);
    if !inside {
        return SEGMENT_NONE;
    }
    if side0 != 0 && side1 != 0 && side0 == -side1 && e0 != 0 && e1 != 0 && e2 != 0 {
        return SEGMENT_PROPER;
    }
    return SEGMENT_BOUNDARY;
}

// The first two shared points (deduplicated by position) of the shared
// indices, and how many there are.
var<private> shared_first: vec3<f32>;
var<private> shared_second: vec3<f32>;
var<private> shared_count: u32;

fn add_shared(p: vec3<f32>) {
    if shared_count == 0u {
        shared_first = p;
        shared_count = 1u;
    } else if shared_count == 1u {
        if any(shared_first != p) {
            shared_second = p;
            shared_count = 2u;
        }
    } else if any(shared_first != p) && any(shared_second != p) {
        shared_count = 3u;
    }
}

fn point_in_shared_3d(p: vec3<f32>) -> bool {
    if shared_count == 0u {
        return false;
    }
    let start = shared_first;
    if shared_count == 1u {
        return all(p == start);
    }
    let end = shared_second;
    if all(start == end) {
        return all(p == start);
    }
    return collinear3(start, end, p) && all(p >= min(start, end)) && all(p <= max(start, end));
}

// The CPU `segment_triangle_contact_is_confined` from the segment's
// `segment_triangle_contact`. An edge of the triangle lying in its plane
// (the only decided in-plane case) meets the triangle exactly at its two
// end vertices and along itself, and the CPU's projected checks reduce to
// both ends being shared points.
fn segment_confined(contact: u32, s0: vec3<f32>, s1: vec3<f32>, side0: i32, side1: i32) -> bool {
    if side0 == 0 && side1 == 0 {
        return point_in_shared_3d(s0) && point_in_shared_3d(s1);
    }
    if contact == SEGMENT_NONE {
        return true;
    }
    return (side0 == 0 && point_in_shared_3d(s0)) || (side1 == 0 && point_in_shared_3d(s1));
}

// The six points of the pair: a's vertices (0..2), then b's (3..5).
var<private> pair_points: array<vec3<f32>, 6>;

// Point k of the pair; the three points of the triangle that `k` does not
// belong to are `other(k, 0..2)`.
fn pair_point(k: u32) -> vec3<f32> {
    return pair_points[k];
}

fn other_point(k: u32, i: u32) -> vec3<f32> {
    return pair_points[select(0u, 3u, k < 3u) + i];
}

// Packed 2-bit fields (value + 1 for signs).
fn field(packed: u32, k: u32) -> u32 {
    return (packed >> (2u * k)) & 3u;
}

fn side_of(sides: u32, k: u32) -> i32 {
    return i32(field(sides, k)) - 1;
}

// The CPU `exact_triangle_contact` for a < b: KIND_NONE, or kind | shared
// vertices << 8 | actionable << 16. Coplanar pairs and segments lying in
// the other triangle's plane (other than its own shared edges) are left
// undecided (projected 2D tests on the host); everything else is the
// non-coplanar CPU path, each of the six segment-triangle tests evaluated
// once. Loops over the six points and segments keep one copy of each
// predicate in the compiled code (FXC compile time).
fn triangle_contact(a: u32, b: u32) -> u32 {
    let ia = vec3<u32>(triangles[3u * a], triangles[3u * a + 1u], triangles[3u * a + 2u]);
    let ib = vec3<u32>(triangles[3u * b], triangles[3u * b + 1u], triangles[3u * b + 2u]);
    pair_points = array<vec3<f32>, 6>(
        point(ia.x), point(ia.y), point(ia.z), point(ib.x), point(ib.y), point(ib.z),
    );
    var shared_vertices = 0u;
    shared_count = 0u;
    if any(ib == vec3<u32>(ia.x)) {
        shared_vertices += 1u;
        add_shared(pair_points[0]);
    }
    if any(ib == vec3<u32>(ia.y)) {
        shared_vertices += 1u;
        add_shared(pair_points[1]);
    }
    if any(ib == vec3<u32>(ia.z)) {
        shared_vertices += 1u;
        add_shared(pair_points[2]);
    }
    // Side of every point against the other triangle's plane.
    var sides = 0u;
    // Points of a and of b strictly above / below the other plane.
    var above_a = 0u;
    var below_a = 0u;
    var above_b = 0u;
    var below_b = 0u;
    for (var k = 0u; k < 6u; k += 1u) {
        let side = orient3(other_point(k, 0u), other_point(k, 1u), other_point(k, 2u), pair_point(k));
        sides |= u32(side + 1) << (2u * k);
        let in_a = k < 3u;
        above_a += select(0u, 1u, in_a && side > 0);
        below_a += select(0u, 1u, in_a && side < 0);
        above_b += select(0u, 1u, !in_a && side > 0);
        below_b += select(0u, 1u, !in_a && side < 0);
    }
    if undecided {
        return KIND_NONE;
    }
    if above_a == 3u || below_a == 3u || above_b == 3u || below_b == 3u {
        return KIND_NONE;
    }
    if above_a + below_a + above_b + below_b == 0u {
        undecided = true;
        return KIND_NONE;
    }
    // Edges of a against b, then edges of b against a.
    var contacts = 0u;
    var proper = false;
    var boundary = false;
    for (var k = 0u; k < 6u; k += 1u) {
        let first = k - k % 3u;
        let end = first + (k + 1u) % 3u;
        let contact = segment_triangle_contact(
            pair_point(k), pair_point(end), side_of(sides, k), side_of(sides, end),
            other_point(k, 0u), other_point(k, 1u), other_point(k, 2u),
        );
        contacts |= contact << (2u * k);
        proper = proper || contact == SEGMENT_PROPER;
        boundary = boundary || contact == SEGMENT_BOUNDARY;
    }
    if undecided {
        return KIND_NONE;
    }
    var kind = KIND_NONE;
    if proper {
        kind = KIND_PROPER;
    } else if boundary {
        kind = KIND_BOUNDARY;
    } else {
        return KIND_NONE;
    }
    var actionable = true;
    if kind == KIND_BOUNDARY {
        var confined = shared_count != 0u;
        for (var k = 0u; k < 6u; k += 1u) {
            let first = k - k % 3u;
            let end = first + (k + 1u) % 3u;
            if confined && !segment_confined(
                field(contacts, k), pair_point(k), pair_point(end), side_of(sides, k),
                side_of(sides, end),
            ) {
                confined = false;
            }
        }
        actionable = !confined;
    }
    return kind | (shared_vertices << 8u) | (select(0u, 1u, actionable) << 16u);
}

@compute @workgroup_size(256)
fn si_bounds(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let t = invocation(workgroup_id, workgroups, local);
    if t >= params.triangle_count {
        return;
    }
    let ia = triangles[3u * t];
    let ib = triangles[3u * t + 1u];
    let ic = triangles[3u * t + 2u];
    // The range is checked on the raw bits before any float comparison.
    let a_bits = point_bits(ia);
    let b_bits = point_bits(ib);
    let c_bits = point_bits(ic);
    if subnormal(a_bits) || subnormal(b_bits) || subnormal(c_bits) {
        atomicStore(&counters[C_SI_OVERFLOW], 1u);
    }
    let a = bitcast<vec3<f32>>(a_bits);
    let b = bitcast<vec3<f32>>(b_bits);
    let c = bitcast<vec3<f32>>(c_bits);
    let low = min(a, min(b, c));
    let high = max(a, max(b, c));
    let low_bits = bitcast<vec3<u32>>(low);
    let high_bits = bitcast<vec3<u32>>(high);
    bounds[8u * t] = low_bits.x;
    bounds[8u * t + 1u] = low_bits.y;
    bounds[8u * t + 2u] = low_bits.z;
    bounds[8u * t + 3u] = high_bits.x;
    bounds[8u * t + 4u] = high_bits.y;
    bounds[8u * t + 5u] = high_bits.z;
    undecided = false;
    var category = NONDEGENERATE;
    let ranged = in_range(a_bits) && in_range(b_bits) && in_range(c_bits);
    if ia == ib || ib == ic || ic == ia {
        category = DEGENERATE;
    } else if !ranged {
        category = UNDECIDED;
    } else if all(a == b) || all(b == c) || all(c == a) {
        category = DEGENERATE;
    } else {
        // Not collinear as soon as one projection is certainly not.
        let s0 = orient2(a.xy, b.xy, c.xy);
        let s1 = orient2(a.xz, b.xz, c.xz);
        let s2 = orient2(a.yz, b.yz, c.yz);
        if s0 == 0 && s1 == 0 && s2 == 0 {
            category = select(DEGENERATE, UNDECIDED, undecided);
        }
    }
    if !ranged {
        category |= OUT_OF_RANGE;
    }
    bounds[8u * t + 6u] = category;
    let extent = max(high.x - low.x, max(high.y - low.y, high.z - low.z));
    atomicAdd(&counters[HISTOGRAM + ((bitcast<u32>(extent) >> 23u) & 0xffu)], 1u);
}

// Picks the grid cell: four times the lower bound of the median extent
// octave, as a power of two.
@compute @workgroup_size(1)
fn si_cell() {
    let half = (params.triangle_count + 1u) / 2u;
    var seen = 0u;
    var exponent = 0u;
    for (var bin = 0u; bin < 256u; bin += 1u) {
        seen += atomicLoad(&counters[HISTOGRAM + bin]);
        if seen >= half {
            exponent = bin;
            break;
        }
    }
    // Cell size 2^(exponent - 127 + 2), kept a normal power of two.
    atomicStore(&counters[C_CELL_EXPONENT], clamp(exponent + 2u, 24u, 230u));
}

// The cell-coordinate scale 2^-(cell exponent): any monotone map serves.
fn cell_scale() -> f32 {
    let exponent = atomicLoad(&counters[C_CELL_EXPONENT]);
    return bitcast<f32>((254u - exponent) << 23u);
}

fn cell_of(p: vec3<f32>, scale: f32) -> vec3<i32> {
    let scaled = clamp(floor(p * scale), vec3<f32>(-536870912.0), vec3<f32>(536870912.0));
    return vec3<i32>(scaled);
}

fn cell_range(t: u32, scale: f32) -> array<vec3<i32>, 2> {
    return array<vec3<i32>, 2>(cell_of(bound_min(t), scale), cell_of(bound_max(t), scale));
}

fn cell_slot(cell: vec3<i32>) -> u32 {
    return hash3(bitcast<vec3<u32>>(cell)) & params.grid_mask;
}

fn cover_of(range: array<vec3<i32>, 2>) -> vec4<u32> {
    let span = vec3<u32>(range[1] - range[0]) + vec3<u32>(1u);
    if any(span > vec3<u32>(MAX_COVER)) || span.x * span.y > MAX_COVER {
        return vec4<u32>(span, MAX_COVER + 1u);
    }
    return vec4<u32>(span, span.x * span.y * span.z);
}

fn cell_at(range: array<vec3<i32>, 2>, span: vec3<u32>, index: u32) -> vec3<i32> {
    let x = index % span.x;
    let y = (index / span.x) % span.y;
    let z = index / (span.x * span.y);
    return range[0] + vec3<i32>(vec3<u32>(x, y, z));
}

fn scaled_in_range(t: u32, scale: f32) -> bool {
    let low = abs(bound_min(t) * scale);
    let high = abs(bound_max(t) * scale);
    return all(low < vec3<f32>(536870912.0)) && all(high < vec3<f32>(536870912.0));
}

@compute @workgroup_size(256)
fn grid_count(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let t = invocation(workgroup_id, workgroups, local);
    if t >= params.triangle_count {
        return;
    }
    let scale = cell_scale();
    if !scaled_in_range(t, scale) {
        atomicStore(&counters[C_SI_OVERFLOW], 1u);
        return;
    }
    let range = cell_range(t, scale);
    let cover = cover_of(range);
    if cover.w > MAX_COVER {
        atomicStore(&counters[C_SI_OVERFLOW], 1u);
        return;
    }
    atomicAdd(&counters[C_ENTRIES], cover.w);
    for (var index = 0u; index < cover.w; index += 1u) {
        atomicAdd(&scan_atomic[cell_slot(cell_at(range, cover.xyz, index))], 1u);
    }
}

fn slot_range(slot: u32) -> vec2<u32> {
    var start = 0u;
    if slot > 0u {
        start = scan_words[slot - 1u];
    }
    return vec2<u32>(start, scan_words[slot]);
}

@compute @workgroup_size(256)
fn grid_scatter(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let t = invocation(workgroup_id, workgroups, local);
    if t >= params.triangle_count || atomicLoad(&counters[C_ENTRIES]) > params.entry_capacity
        || atomicLoad(&counters[C_SI_OVERFLOW]) != 0u {
        return;
    }
    let scale = cell_scale();
    let range = cell_range(t, scale);
    let cover = cover_of(range);
    for (var index = 0u; index < cover.w; index += 1u) {
        let slot = cell_slot(cell_at(range, cover.xyz, index));
        let position = slot_range(slot).x + atomicAdd(&fill[slot], 1u);
        entries[position] = vec2<u32>(t, index);
    }
}

fn record_ambiguous(a: u32, b: u32) {
    let index = atomicAdd(&counters[C_AMBIGUOUS], 1u);
    if index < params.pair_capacity {
        pair_out[3u * params.pair_capacity + 2u * index] = a;
        pair_out[3u * params.pair_capacity + 2u * index + 1u] = b;
    }
}

// (candidates, narrow tests) per invocation as 16-bit halves.
var<workgroup> narrow_shared: array<vec4<u32>, 256>;

@compute @workgroup_size(256)
fn grid_pairs(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let e = invocation(workgroup_id, workgroups, local);
    let total = atomicLoad(&counters[C_ENTRIES]);
    let valid = e < total && total <= params.entry_capacity
        && atomicLoad(&counters[C_SI_OVERFLOW]) == 0u;
    var candidates = 0u;
    var narrow = 0u;
    var ignored = 0u;
    if valid {
        let scale = cell_scale();
        let entry = entries[e];
        let t = entry.x;
        let range_t = cell_range(t, scale);
        let cover_t = cover_of(range_t);
        let cell = cell_at(range_t, cover_t.xyz, entry.y);
        let slot = cell_slot(cell);
        let slot_end = slot_range(slot).y;
        let low_t = bound_min(t);
        let high_t = bound_max(t);
        let class_t = triangle_class(t);
        for (var f = e + 1u; f < slot_end; f += 1u) {
            let other = entries[f];
            let u = other.x;
            let range_u = cell_range(u, scale);
            let cover_u = cover_of(range_u);
            if any(cell_at(range_u, cover_u.xyz, other.y) != cell) {
                continue;
            }
            let low_u = bound_min(u);
            let high_u = bound_max(u);
            if any(low_t > high_u) || any(low_u > high_t) {
                continue;
            }
            if any(cell_of(max(low_t, low_u), scale) != cell) {
                continue;
            }
            candidates += 1u;
            let class_u = triangle_class(u);
            if (class_t & 3u) == DEGENERATE || (class_u & 3u) == DEGENERATE {
                continue;
            }
            let a = min(t, u);
            let b = max(t, u);
            if class_t != NONDEGENERATE || class_u != NONDEGENERATE {
                record_ambiguous(a, b);
                continue;
            }
            undecided = false;
            let contact = triangle_contact(a, b);
            if undecided {
                record_ambiguous(a, b);
                continue;
            }
            narrow += 1u;
            if contact == KIND_NONE {
                continue;
            }
            if (contact >> 16u) == 0u {
                ignored += 1u;
                continue;
            }
            let index = atomicAdd(&counters[C_CONTACTS], 1u);
            if index < params.pair_capacity {
                pair_out[3u * index] = a;
                pair_out[3u * index + 1u] = b;
                pair_out[3u * index + 2u] = contact & 0xffffu;
            }
        }
    }
    narrow_shared[local] = vec4<u32>(
        candidates & 0xffffu,
        candidates >> 16u,
        narrow & 0xffffu,
        narrow >> 16u,
    );
    workgroupBarrier();
    for (var offset = 128u; offset > 0u; offset >>= 1u) {
        if local < offset {
            narrow_shared[local] += narrow_shared[local + offset];
        }
        workgroupBarrier();
    }
    if local == 0u {
        let sums = narrow_shared[0];
        add64(sums.x, C_CANDIDATES_HI, C_CANDIDATES_LO, 0u);
        add64(sums.y << 16u, C_CANDIDATES_HI, C_CANDIDATES_LO, sums.y >> 16u);
        add64(sums.z, C_NARROW_HI, C_NARROW_LO, 0u);
        add64(sums.w << 16u, C_NARROW_HI, C_NARROW_LO, sums.w >> 16u);
    }
    if ignored != 0u {
        atomicAdd(&counters[C_IGNORED], ignored);
    }
}

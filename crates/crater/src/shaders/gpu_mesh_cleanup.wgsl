// Exact mesh cleanup with the CPU `cleanup_mesh` rules and order: exact
// position weld to the lowest source index, degenerate removal (repeated
// welded index, area at or below the minimum), duplicate removal keeping the
// lowest surviving source triangle per (cyclic or unordered) key, then
// optional compaction of unreferenced representatives. Everything except the
// area test is integer arithmetic on exact bit patterns. The area test is
// certified in f32 with a conservative error bound; a triangle the bound
// cannot decide is listed as ambiguous and decided by the host in f64
// before the duplicate/compaction passes are run again.
struct Params {
    vertex_count: u32,
    triangle_count: u32,
    vertex_mask: u32,
    triangle_mask: u32,
    // 1: exact weld.
    weld: u32,
    // 1: remove degenerate faces.
    degenerate: u32,
    // 0: keep, 1: same winding, 2: any winding.
    duplicates: u32,
    // 1: drop representatives no retained triangle references.
    compact: u32,
    minimum_area: f32,
    ambiguous_capacity: u32,
    decision_count: u32,
    vertex_blocks: u32,
    triangle_blocks: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

// Position bits (f32 patterns): read as integers so no backend can flush
// subnormal coordinates in the weld keys or the output copy.
@group(0) @binding(0) var<storage, read> positions: array<u32>;
@group(0) @binding(1) var<storage, read> triangles: array<u32>;
// Hash slots holding the lowest member (source vertex + 1, 0 = empty). A slot
// only ever changes to a lower member of the same key.
@group(0) @binding(2) var<storage, read_write> vertex_table: array<atomic<u32>>;
// Vertex hash slot after the insert pass; lowest source vertex at the same
// position (the vertex itself unwelded) after resolve.
@group(0) @binding(4) var<storage, read_write> representatives: array<u32>;
@group(0) @binding(5) var<storage, read_write> triangle_state: array<u32>;
// [0]: ambiguous triangle count, [1]: output vertices, [2]: output triangles.
@group(0) @binding(6) var<storage, read_write> counters: array<atomic<u32>>;
// (source triangle, welded indices) of ambiguous triangles.
@group(0) @binding(7) var<storage, read_write> ambiguous: array<vec4<u32>>;
@group(0) @binding(8) var<storage, read_write> triangle_table: array<atomic<u32>>;
// Triangle hash slot after the insert pass; 1 = retained after resolve.
@group(0) @binding(10) var<storage, read_write> triangle_slot: array<u32>;
@group(0) @binding(11) var<storage, read_write> vertex_referenced: array<atomic<u32>>;
// Retained vertices per block of 1024, scanned in place; last entry: total.
@group(0) @binding(12) var<storage, read_write> vertex_blocks: array<u32>;
@group(0) @binding(13) var<storage, read_write> vertex_map: array<u32>;
@group(0) @binding(14) var<storage, read_write> out_positions: array<u32>;
@group(0) @binding(15) var<storage, read_write> out_vertex_sources: array<u32>;
@group(0) @binding(16) var<storage, read_write> triangle_blocks: array<u32>;
@group(0) @binding(17) var<storage, read_write> out_triangles: array<u32>;
@group(0) @binding(18) var<storage, read_write> out_triangle_sources: array<u32>;
// Host decisions for ambiguous triangles: (source triangle, state).
@group(0) @binding(19) var<storage, read> decisions: array<vec2<u32>>;
@group(0) @binding(20) var<uniform> params: Params;

const BLOCK: u32 = 1024u;
const KEPT: u32 = 0u;
const REMOVED: u32 = 1u;
const AMBIGUOUS: u32 = 2u;

fn invocation(workgroup_id: vec3<u32>, workgroups: vec3<u32>, local: u32) -> u32 {
    return (workgroup_id.x + workgroup_id.y * workgroups.x) * 256u + local;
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

// Positive and negative zero weld together, as on the CPU.
fn canonical_bits(bits: u32) -> u32 {
    return select(bits, 0u, (bits & 0x7fffffffu) == 0u);
}

fn position_key(vertex: u32) -> vec3<u32> {
    return vec3<u32>(
        canonical_bits(positions[3u * vertex]),
        canonical_bits(positions[3u * vertex + 1u]),
        canonical_bits(positions[3u * vertex + 2u]),
    );
}

fn position(vertex: u32) -> vec3<f32> {
    return bitcast<vec3<f32>>(vec3<u32>(
        positions[3u * vertex],
        positions[3u * vertex + 1u],
        positions[3u * vertex + 2u],
    ));
}

fn representative(vertex: u32) -> u32 {
    return representatives[vertex];
}

fn welded(triangle: u32) -> vec3<u32> {
    return vec3<u32>(
        representative(triangles[3u * triangle]),
        representative(triangles[3u * triangle + 1u]),
        representative(triangles[3u * triangle + 2u]),
    );
}

fn less3(a: vec3<u32>, b: vec3<u32>) -> bool {
    if a.x != b.x {
        return a.x < b.x;
    }
    if a.y != b.y {
        return a.y < b.y;
    }
    return a.z < b.z;
}

// Lexicographically least rotation (the CPU `canonical_oriented_triangle`).
fn oriented_key(t: vec3<u32>) -> vec3<u32> {
    var best = t;
    let second = t.yzx;
    if less3(second, best) {
        best = second;
    }
    let third = t.zxy;
    if less3(third, best) {
        best = third;
    }
    return best;
}

fn unoriented_key(t: vec3<u32>) -> vec3<u32> {
    let low = min(t.x, min(t.y, t.z));
    let high = max(t.x, max(t.y, t.z));
    return vec3<u32>(low, t.x + t.y + t.z - low - high, high);
}

fn duplicate_key(triangle: u32) -> vec3<u32> {
    let t = welded(triangle);
    if params.duplicates == 1u {
        return oriented_key(t);
    }
    return unoriented_key(t);
}

// The f32 exponent field of a nonzero finite value is in 1..=254; reject
// subnormal and very large inputs, where the error bound below does not hold.
fn coordinate_in_range(value: vec3<f32>) -> bool {
    let bits = bitcast<vec3<u32>>(value) & vec3<u32>(0x7fffffffu);
    let exponent = bits >> vec3<u32>(23u);
    let zero = bits == vec3<u32>(0u);
    // Comparisons are parenthesized: WGSL does not let them mix with `&`.
    let normal = (exponent >= vec3<u32>(1u)) & (exponent <= vec3<u32>(127u + 40u));
    return all(zero | normal);
}

// Classifies `area <= minimum_area` for the f64 CPU area of the welded
// triangle. Each f32 cross component lies within
// 2^-17 (|p1| + |p2|) + 2^-80 of the exact real one, which bounds the f64
// result much more tightly, so a decision outside that interval is the
// CPU's decision.
fn area_state(t: vec3<u32>) -> u32 {
    let a = position(t.x);
    let b = position(t.y);
    let c = position(t.z);
    if !(coordinate_in_range(a) && coordinate_in_range(b) && coordinate_in_range(c)) {
        return AMBIGUOUS;
    }
    let ab = b - a;
    let ac = c - a;
    let p1 = vec3<f32>(ab.y * ac.z, ab.z * ac.x, ab.x * ac.y);
    let p2 = vec3<f32>(ab.z * ac.y, ab.x * ac.z, ab.y * ac.x);
    let cross_value = abs(p1 - p2);
    let magnitude = abs(p1) + abs(p2);
    if any(magnitude > vec3<f32>(1.152921504606847e18)) {
        return AMBIGUOUS;
    }
    let bound = magnitude * 7.62939453125e-6 + vec3<f32>(8.271806125530277e-25);
    let low = max(cross_value - bound, vec3<f32>(0.0));
    let high = cross_value + bound;
    let low_squared = dot(low, low) * (1.0 - 1.52587890625e-5);
    let high_squared = dot(high, high) * (1.0 + 1.52587890625e-5);
    // area <= m  <=>  |cross|^2 <= 4 m^2. A positive minimum whose square
    // underflows (or is flushed) still bounds the keep test by 2^-100.
    // Removal needs limit >= 2^-100 too: below it, flushed or subnormal
    // squares in `high_squared` and `limit` exceed the relative margin, so
    // such triangles stay ambiguous (decided by the host in f64).
    let m = params.minimum_area;
    let limit = 4.0 * m * m;
    let keep_limit = max(limit * (1.0 + 1.52587890625e-5), select(0.0, 7.888609052210118e-31, m > 0.0));
    if low_squared > keep_limit {
        return KEPT;
    }
    if limit >= 7.888609052210118e-31 && high_squared < limit * (1.0 - 1.52587890625e-5) {
        return REMOVED;
    }
    return AMBIGUOUS;
}

@compute @workgroup_size(256)
fn weld_insert(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let v = invocation(workgroup_id, workgroups, local);
    if v >= params.vertex_count || params.weld == 0u {
        return;
    }
    let key = position_key(v);
    var slot = hash3(key) & params.vertex_mask;
    let limit = 2u * params.vertex_mask + 64u;
    for (var probe = 0u; probe < limit; probe += 1u) {
        let result = atomicCompareExchangeWeak(&vertex_table[slot], 0u, v + 1u);
        if result.exchanged {
            break;
        }
        if result.old_value == 0u {
            // Spurious weak failure: retry the same slot.
            continue;
        }
        if all(position_key(result.old_value - 1u) == key) {
            atomicMin(&vertex_table[slot], v + 1u);
            break;
        }
        slot = (slot + 1u) & params.vertex_mask;
    }
    representatives[v] = slot;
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
    if params.weld == 0u {
        representatives[v] = v;
    } else {
        representatives[v] = atomicLoad(&vertex_table[representatives[v]]) - 1u;
    }
}

@compute @workgroup_size(256)
fn classify_triangles(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let triangle = invocation(workgroup_id, workgroups, local);
    if triangle >= params.triangle_count {
        return;
    }
    let t = welded(triangle);
    var state = KEPT;
    if params.degenerate == 1u {
        if t.x == t.y || t.y == t.z || t.z == t.x {
            state = REMOVED;
        } else {
            state = area_state(t);
        }
    }
    if state == AMBIGUOUS {
        let index = atomicAdd(&counters[0], 1u);
        if index < params.ambiguous_capacity {
            ambiguous[index] = vec4<u32>(triangle, t);
        }
    }
    triangle_state[triangle] = state;
}

@compute @workgroup_size(256)
fn apply_decisions(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let index = invocation(workgroup_id, workgroups, local);
    if index >= params.decision_count {
        return;
    }
    let decision = decisions[index];
    triangle_state[decision.x] = decision.y;
}

@compute @workgroup_size(256)
fn duplicate_insert(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let triangle = invocation(workgroup_id, workgroups, local);
    if triangle >= params.triangle_count || params.duplicates == 0u {
        return;
    }
    if triangle_state[triangle] == REMOVED {
        return;
    }
    let key = duplicate_key(triangle);
    var slot = hash3(key) & params.triangle_mask;
    let limit = 2u * params.triangle_mask + 64u;
    for (var probe = 0u; probe < limit; probe += 1u) {
        let result = atomicCompareExchangeWeak(&triangle_table[slot], 0u, triangle + 1u);
        if result.exchanged {
            break;
        }
        if result.old_value == 0u {
            continue;
        }
        if all(duplicate_key(result.old_value - 1u) == key) {
            atomicMin(&triangle_table[slot], triangle + 1u);
            break;
        }
        slot = (slot + 1u) & params.triangle_mask;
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
    var keep = triangle_state[triangle] != REMOVED;
    if keep && params.duplicates != 0u {
        keep = atomicLoad(&triangle_table[triangle_slot[triangle]]) == triangle + 1u;
    }
    triangle_slot[triangle] = select(0u, 1u, keep);
    if keep {
        let t = welded(triangle);
        atomicStore(&vertex_referenced[t.x], 1u);
        atomicStore(&vertex_referenced[t.y], 1u);
        atomicStore(&vertex_referenced[t.z], 1u);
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

fn vertex_kept(v: u32) -> u32 {
    if v >= params.vertex_count || representative(v) != v {
        return 0u;
    }
    if params.compact == 1u && atomicLoad(&vertex_referenced[v]) == 0u {
        return 0u;
    }
    return 1u;
}

fn vertex_flags(block: u32, local: u32) -> vec4<u32> {
    let first = block * BLOCK + local * 4u;
    return vec4<u32>(
        vertex_kept(first),
        vertex_kept(first + 1u),
        vertex_kept(first + 2u),
        vertex_kept(first + 3u),
    );
}

fn triangle_kept(triangle: u32) -> u32 {
    if triangle >= params.triangle_count {
        return 0u;
    }
    return triangle_slot[triangle];
}

fn triangle_flags(block: u32, local: u32) -> vec4<u32> {
    let first = block * BLOCK + local * 4u;
    return vec4<u32>(
        triangle_kept(first),
        triangle_kept(first + 1u),
        triangle_kept(first + 2u),
        triangle_kept(first + 3u),
    );
}

// Blocks 0..vertex_blocks count retained vertices, the rest retained
// triangles (one dispatch for both compactions).
@compute @workgroup_size(256)
fn count_blocks(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    let is_vertex = block < params.vertex_blocks;
    let triangle_block = block - select(params.vertex_blocks, 0u, is_vertex);
    var values: vec4<u32>;
    if is_vertex {
        values = vertex_flags(block, local);
    } else {
        values = triangle_flags(triangle_block, local);
    }
    let total = workgroup_inclusive_scan(local, values.x + values.y + values.z + values.w);
    if local == 255u {
        if is_vertex {
            vertex_blocks[block] = total;
        } else if triangle_block < params.triangle_blocks {
            triangle_blocks[triangle_block] = total;
        }
    }
}

// Workgroup 0 scans the vertex blocks, workgroup 1 the triangle blocks; the
// totals and the ambiguous count land in counters[1..3] for one readback.
@compute @workgroup_size(256)
fn scan_blocks(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let is_vertex = workgroup_id.x == 0u;
    let blocks = select(params.triangle_blocks, params.vertex_blocks, is_vertex);
    let per_thread = (blocks + 255u) / 256u;
    let first = local * per_thread;
    let end = min(first + per_thread, blocks);
    var sum = 0u;
    for (var i = first; i < end; i += 1u) {
        if is_vertex {
            sum += vertex_blocks[i];
        } else {
            sum += triangle_blocks[i];
        }
    }
    let inclusive = workgroup_inclusive_scan(local, sum);
    var running = inclusive - sum;
    for (var i = first; i < end; i += 1u) {
        if is_vertex {
            let count = vertex_blocks[i];
            vertex_blocks[i] = running;
            running += count;
        } else {
            let count = triangle_blocks[i];
            triangle_blocks[i] = running;
            running += count;
        }
    }
    if local == 255u {
        if is_vertex {
            atomicStore(&counters[1], inclusive);
        } else {
            atomicStore(&counters[2], inclusive);
        }
    }
}

@compute @workgroup_size(256)
fn scatter_vertices(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    let values = vertex_flags(block, local);
    let count = values.x + values.y + values.z + values.w;
    var rank = vertex_blocks[block] + workgroup_inclusive_scan(local, count) - count;
    for (var k = 0u; k < 4u; k += 1u) {
        if values[k] == 1u {
            let v = block * BLOCK + local * 4u + k;
            vertex_map[v] = rank;
            out_positions[3u * rank] = positions[3u * v];
            out_positions[3u * rank + 1u] = positions[3u * v + 1u];
            out_positions[3u * rank + 2u] = positions[3u * v + 2u];
            out_vertex_sources[rank] = v;
            rank += 1u;
        }
    }
}

@compute @workgroup_size(256)
fn scatter_triangles(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    let values = triangle_flags(block, local);
    let count = values.x + values.y + values.z + values.w;
    var rank = triangle_blocks[block] + workgroup_inclusive_scan(local, count) - count;
    for (var k = 0u; k < 4u; k += 1u) {
        if values[k] == 1u {
            let triangle = block * BLOCK + local * 4u + k;
            let t = welded(triangle);
            out_triangles[3u * rank] = vertex_map[t.x];
            out_triangles[3u * rank + 1u] = vertex_map[t.y];
            out_triangles[3u * rank + 2u] = vertex_map[t.z];
            out_triangle_sources[rank] = triangle;
            rank += 1u;
        }
    }
}

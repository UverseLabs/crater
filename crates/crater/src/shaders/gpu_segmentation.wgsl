// Face segmentation with the exact partition of `segmentation::segment_mesh`
// and `segment_mesh_from_seeds` (`gpu_segmentation.rs`).
//
// face_frames / shading_frames: per-face f32 unit normals with a rigorous
//   direction error bound (w >= 0), or w = -1 (certainly degenerate /
//   certainly invalid shading normal) or w = -2 (f32 cannot decide; the host
//   resolves every affected edge with the CPU's own f64 code).
// classify_union | classify_neighbors: one thread per asset edge. An edge is
//   traversable when it has exactly two oppositely directed incidences on
//   distinct-key, non-degenerate triangles and no criterion is a barrier.
//   Certain decisions are final; undecidable edges are appended to the
//   uncertain list and stay closed until the host uploads their decisions
//   (fixup_union | fixup_neighbors).
// Unseeded: traversable edges unite their triangles (lock-free union-find
//   whose roots are component minima), then roots are ranked in index order,
//   which is the CPU's region numbering.
// Seeded: a level-synchronous multi-source BFS over traversable neighbors
//   (one expand dispatch per level, ping-pong queues). Seeds are ranked by (label, triangle) on the
//   host, so the CPU's lexicographic (distance, label, origin) minimum is the
//   (level, rank) minimum: each level atomically lowers the rank of the
//   triangles it discovers. Equal-label neighbors then unite as above.
struct Edge {
    vertices: vec2<u32>,
    incident_offset: u32,
    incident_count: u32,
}

struct Params {
    cos_dihedral: f32,
    sin_dihedral: f32,
    cos_shading: f32,
    sin_shading: f32,
    curvature_limit: f32,
    flags: u32,
    triangle_count: u32,
    edge_count: u32,
}

@group(0) @binding(0) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> triangles: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> edges: array<Edge>;
@group(0) @binding(3) var<storage, read> edge_incidents: array<vec4<u32>>;
@group(0) @binding(4) var<uniform> params: Params;
// Geometric face frames: xyz unit normal, w error bound or -1 / -2.
@group(0) @binding(5) var<storage, read_write> faces: array<vec4<f32>>;
// Shading face frames (same encoding), only bound with shading criteria.
@group(0) @binding(6) var<storage, read_write> shading: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> vertex_normals: array<vec4<f32>>;
// [0, T) feature labels, [T, 2T) f32 curvature bits, [2T, 3T) materials.
@group(0) @binding(8) var<storage, read> signals: array<u32>;
// [0] uncertain count, [1, 1 + E) edge state (0 closed, 1 traversable,
// 2 undecided), [1 + E, 1 + 2E) uncertain edge list.
@group(0) @binding(9) var<storage, read_write> edge_out: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read_write> parent: array<atomic<u32>>;
// Region of each triangle (u32::MAX when unassigned).
@group(0) @binding(11) var<storage, read_write> labels: array<u32>;
// Roots per block of 1024 triangles, scanned in place; last = region count.
@group(0) @binding(12) var<storage, read_write> block_roots: array<u32>;
// Traversable neighbor across each local edge (u32::MAX when closed).
@group(0) @binding(13) var<storage, read_write> neighbors: array<u32>;
// [0, T) BFS visit tag (0 unvisited, level % 3 + 1), [T, 2T) seed rank.
@group(0) @binding(14) var<storage, read_write> bfs: array<atomic<u32>>;
@group(0) @binding(15) var<storage, read_write> queue: array<u32>;
// [0, 3) frontier counts by level % 3, [3] nonempty levels.
@group(0) @binding(16) var<storage, read_write> control: array<atomic<u32>>;
// (triangle, rank) per distinct seed.
@group(0) @binding(17) var<storage, read> seeds: array<vec2<u32>>;
@group(0) @binding(18) var<storage, read> seed_labels: array<u32>;
// (edge, decision) for every uncertain edge.
@group(0) @binding(19) var<storage, read> fixups: array<vec2<u32>>;

const NONE: u32 = 0xffffffffu;
const BLOCK: u32 = 1024u;
const U: f32 = 5.9604645e-8;
const FLAG_DIHEDRAL: u32 = 1u;
const FLAG_SHADING: u32 = 2u;
const FLAG_CURVATURE: u32 = 4u;
const FLAG_MATERIAL: u32 = 8u;
const FLAG_FEATURE: u32 = 16u;
const FLAG_AUTOMATIC: u32 = 32u;
const FLAG_SEEDED: u32 = 64u;
const DEGENERATE: f32 = -1.0;
const UNDECIDED: f32 = -2.0;

fn thread_index(workgroup_id: vec3<u32>, workgroups: vec3<u32>, local: u32) -> u32 {
    return (workgroup_id.x + workgroup_id.y * workgroups.x) * 256u + local;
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

fn same_bits(a: vec3<f32>, b: vec3<f32>) -> bool {
    return all(bitcast<vec3<u32>>(a) == bitcast<vec3<u32>>(b));
}

// The CPU's degenerate test is |e0 x e1| > longest_edge^2 * 1e-12 in f64.
// Coincident corners make every product exactly zero in both precisions;
// otherwise the f32 cross product (error <= 8u * L2 after exact scaling)
// certifies a non-degenerate face once it exceeds 64u * L2.
fn face_frame(t: u32) -> vec4<f32> {
    let tri = triangles[t];
    let p0 = positions[tri.x].xyz;
    let p1 = positions[tri.y].xyz;
    let p2 = positions[tri.z].xyz;
    if same_bits(p0, p1) || same_bits(p1, p2) || same_bits(p0, p2) {
        return vec4<f32>(0.0, 0.0, 0.0, DEGENERATE);
    }
    let limit = 1.0e38;
    if max3(max(abs(p0), max(abs(p1), abs(p2)))) > limit {
        return vec4<f32>(0.0, 0.0, 0.0, UNDECIDED);
    }
    let r0 = p1 - p0;
    let r1 = p2 - p0;
    let r2 = p2 - p1;
    let scale = exact_scale(max3(max(abs(r0), max(abs(r1), abs(r2)))));
    if scale == 0.0 {
        return vec4<f32>(0.0, 0.0, 0.0, UNDECIDED);
    }
    let e0 = r0 * scale;
    let e1 = r1 * scale;
    let e2 = r2 * scale;
    let l2 = max(dot(e0, e0), max(dot(e1, e1), dot(e2, e2)));
    let c = cross(e0, e1);
    let length_c = sqrt(dot(c, c));
    if !(length_c >= 64.0 * U * l2) {
        return vec4<f32>(0.0, 0.0, 0.0, UNDECIDED);
    }
    return vec4<f32>(c / length_c, 10.0 * U * l2 / length_c + 4.0 * U);
}

// The CPU averages the three vertex normals in f64 and requires a finite,
// nonzero sum (otherwise the shading normal is invalid, a barrier).
fn shading_frame(t: u32) -> vec4<f32> {
    let tri = triangles[t];
    let a = vertex_normals[tri.x].xyz;
    let b = vertex_normals[tri.y].xyz;
    let c = vertex_normals[tri.z].xyz;
    let zero = vec3<u32>(0u);
    let magnitude_bits = vec3<u32>(0x7fffffffu);
    if all((bitcast<vec3<u32>>(a) & magnitude_bits) == zero)
        && all((bitcast<vec3<u32>>(b) & magnitude_bits) == zero)
        && all((bitcast<vec3<u32>>(c) & magnitude_bits) == zero) {
        return vec4<f32>(0.0, 0.0, 0.0, DEGENERATE);
    }
    let m = max3(max(abs(a), max(abs(b), abs(c))));
    if m > 1.0e37 {
        return vec4<f32>(0.0, 0.0, 0.0, UNDECIDED);
    }
    let scale = exact_scale(m);
    if scale == 0.0 {
        return vec4<f32>(0.0, 0.0, 0.0, UNDECIDED);
    }
    let sa = a * scale;
    let sb = b * scale;
    let sc = c * scale;
    let sum = sa + sb + sc;
    let bound = 4.0 * U * (length(sa) + length(sb) + length(sc));
    let length_sum = length(sum);
    if !(length_sum >= 64.0 * bound) || !(length_sum > 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, UNDECIDED);
    }
    return vec4<f32>(sum / length_sum, 1.25 * bound / length_sum + 4.0 * U);
}

@compute @workgroup_size(256)
fn face_frames(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let t = thread_index(workgroup_id, workgroups, local);
    if t < params.triangle_count {
        faces[t] = face_frame(t);
    }
}

@compute @workgroup_size(256)
fn shading_frames(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let t = thread_index(workgroup_id, workgroups, local);
    if t < params.triangle_count {
        shading[t] = shading_frame(t);
    }
}

// sign(sin(theta - limit)) with theta the angle between unit normals a and
// b: 1 barrier (theta > limit), 0 open, 2 undecided. |g - sin(theta_cpu -
// limit)| <= (direction errors + CPU acos error + f32 evaluation) / 2.
fn angle_test(a: vec4<f32>, b: vec4<f32>, cos_limit: f32, sin_limit: f32) -> u32 {
    let s = length(cross(a.xyz, b.xyz));
    let d = dot(a.xyz, b.xyz);
    let g = s * cos_limit - d * sin_limit;
    let margin = 2.0 * (a.w + b.w) + 1.0e-7 + 64.0 * U;
    if g > margin {
        return 1u;
    }
    if g < -margin {
        return 0u;
    }
    return 2u;
}

fn exponent_all_ones(bits: u32) -> bool {
    return (bits & 0x7f800000u) == 0x7f800000u;
}

// |c_a - c_b| > limit in f64; the host stores f32 roundings, or NaN bits
// where f32 cannot represent the value closely enough.
fn curvature_test(a_bits: u32, b_bits: u32) -> u32 {
    if exponent_all_ones(a_bits) || exponent_all_ones(b_bits) {
        return 2u;
    }
    let a = bitcast<f32>(a_bits);
    let b = bitcast<f32>(b_bits);
    let limit = params.curvature_limit;
    let difference = abs(a - b);
    let margin = 4.0 * U * (abs(a) + abs(b) + difference + limit) + 1.0e-36;
    if difference > limit + margin {
        return 1u;
    }
    if difference < limit - margin {
        return 0u;
    }
    return 2u;
}

fn sorted3(v: vec4<u32>) -> vec3<u32> {
    let lo = min(v.x, min(v.y, v.z));
    let hi = max(v.x, max(v.y, v.z));
    return vec3<u32>(lo, v.x + v.y + v.z - lo - hi, hi);
}

// 0 closed, 1 traversable, 2 undecided (exact CPU decision needed).
fn classify(e: u32) -> u32 {
    let edge = edges[e];
    if edge.incident_count != 2u {
        return 0u;
    }
    let ia = edge_incidents[edge.incident_offset];
    let ib = edge_incidents[edge.incident_offset + 1u];
    if !((ia.z == 1u && ib.z == 2u) || (ia.z == 2u && ib.z == 1u)) {
        return 0u;
    }
    let a = ia.x;
    let b = ib.x;
    // With exactly two incidences, a duplicate of either triangle can only
    // be the other one (a duplicate contains this edge too).
    if a == b || all(sorted3(triangles[a]) == sorted3(triangles[b])) {
        return 0u;
    }
    let fa = faces[a];
    let fb = faces[b];
    if fa.w == DEGENERATE || fb.w == DEGENERATE {
        return 0u;
    }
    let flags = params.flags;
    let n = params.triangle_count;
    if (flags & FLAG_MATERIAL) != 0u && signals[2u * n + a] != signals[2u * n + b] {
        return 0u;
    }
    if (flags & FLAG_FEATURE) != 0u && signals[a] != signals[b] {
        return 0u;
    }
    var undecided = fa.w == UNDECIDED || fb.w == UNDECIDED;
    if !undecided && (flags & FLAG_DIHEDRAL) != 0u {
        let test = angle_test(fa, fb, params.cos_dihedral, params.sin_dihedral);
        if test == 1u {
            return 0u;
        }
        undecided = test == 2u;
    }
    if (flags & FLAG_SHADING) != 0u {
        let sa = shading[a];
        let sb = shading[b];
        if sa.w == DEGENERATE || sb.w == DEGENERATE {
            return 0u;
        }
        if sa.w == UNDECIDED || sb.w == UNDECIDED {
            undecided = true;
        } else {
            let test = angle_test(sa, sb, params.cos_shading, params.sin_shading);
            if test == 1u {
                return 0u;
            }
            undecided = undecided || test == 2u;
        }
    }
    if (flags & FLAG_CURVATURE) != 0u {
        let test = curvature_test(signals[n + a], signals[n + b]);
        if test == 1u {
            return 0u;
        }
        undecided = undecided || test == 2u;
    }
    if undecided {
        return 2u;
    }
    return 1u;
}

fn record_state(e: u32, state: u32) {
    atomicStore(&edge_out[1u + e], state);
    if state == 2u {
        let slot = atomicAdd(&edge_out[0], 1u);
        atomicStore(&edge_out[1u + params.edge_count + slot], e);
    }
}

fn find(start: u32) -> u32 {
    var x = start;
    loop {
        let p = atomicLoad(&parent[x]);
        if p == x {
            break;
        }
        let g = atomicLoad(&parent[p]);
        if g != p {
            // Path halving; losing the race is harmless.
            atomicCompareExchangeWeak(&parent[x], p, g);
        }
        x = g;
    }
    return x;
}

fn unite(a: u32, b: u32) {
    var ra = find(a);
    var rb = find(b);
    loop {
        if ra == rb {
            return;
        }
        let low = min(ra, rb);
        let high = max(ra, rb);
        let result = atomicCompareExchangeWeak(&parent[high], high, low);
        if result.exchanged {
            return;
        }
        ra = find(low);
        rb = find(high);
    }
}

fn unite_edge(e: u32) {
    let edge = edges[e];
    unite(
        edge_incidents[edge.incident_offset].x,
        edge_incidents[edge.incident_offset + 1u].x,
    );
}

// Writes the traversable neighbor (or NONE) into every incidence of `e`.
fn write_neighbors(e: u32, open: bool) {
    let edge = edges[e];
    for (var i = 0u; i < edge.incident_count; i += 1u) {
        let incident = edge_incidents[edge.incident_offset + i];
        var other = NONE;
        if open {
            other = edge_incidents[edge.incident_offset + 1u - i].x;
        }
        neighbors[incident.x * 3u + incident.y] = other;
    }
}

@compute @workgroup_size(256)
fn init_parent(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let t = thread_index(workgroup_id, workgroups, local);
    if t < params.triangle_count {
        atomicStore(&parent[t], t);
    }
    if t == 0u {
        atomicStore(&edge_out[0], 0u);
    }
}

@compute @workgroup_size(256)
fn classify_union(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let e = thread_index(workgroup_id, workgroups, local);
    if e < params.edge_count {
        let state = classify(e);
        record_state(e, state);
        if state == 1u {
            unite_edge(e);
        }
    }
}

@compute @workgroup_size(256)
fn classify_neighbors(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let e = thread_index(workgroup_id, workgroups, local);
    if e < params.edge_count {
        let state = classify(e);
        record_state(e, state);
        write_neighbors(e, state == 1u);
    }
}

// Unseeded rerun after host decisions: every traversable edge unites.
@compute @workgroup_size(256)
fn union_states(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let e = thread_index(workgroup_id, workgroups, local);
    if e < params.edge_count && atomicLoad(&edge_out[1u + e]) == 1u {
        unite_edge(e);
    }
}

@compute @workgroup_size(256)
fn fixup_states(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let i = thread_index(workgroup_id, workgroups, local);
    if i < arrayLength(&fixups) {
        let fixup = fixups[i];
        if fixup.x < params.edge_count {
            atomicStore(&edge_out[1u + fixup.x], fixup.y);
        }
    }
}

@compute @workgroup_size(256)
fn fixup_neighbors(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let i = thread_index(workgroup_id, workgroups, local);
    if i < arrayLength(&fixups) {
        let fixup = fixups[i];
        if fixup.x < params.edge_count && fixup.y == 1u {
            write_neighbors(fixup.x, true);
        }
    }
}

// Seeded growth -----------------------------------------------------------

@compute @workgroup_size(256)
fn init_bfs(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let t = thread_index(workgroup_id, workgroups, local);
    let n = params.triangle_count;
    if t < n {
        atomicStore(&bfs[t], 0u);
        atomicStore(&bfs[n + t], NONE);
    }
}

// Level 0: every distinct seed triangle with its rank (tag 1), in queue 0.
@compute @workgroup_size(256)
fn seed_init(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let i = thread_index(workgroup_id, workgroups, local);
    let count = arrayLength(&seeds);
    let n = params.triangle_count;
    if i < count {
        let seed = seeds[i];
        atomicStore(&bfs[seed.x], 1u);
        atomicStore(&bfs[n + seed.x], seed.y);
        queue[i] = seed.x;
    }
    if i == 0u {
        atomicStore(&control[0], count);
        atomicStore(&control[1], 0u);
        atomicStore(&control[2], 0u);
        atomicStore(&control[3], 0u);
    }
}

// One BFS level d per dispatch, grid-stride. `phase` is d mod 6: level d
// reads queue d % 2 with count control[d % 3], appends to the other queue
// with count control[(d + 1) % 3] and clears control[(d + 2) % 3], the
// count level d - 1 read (so no separate advance pass is needed).
// control[3] counts the levels with a nonempty frontier. A triangle at
// level d only neighbors levels d - 1, d and d + 1, so tags modulo 3
// identify the triangles discovered by this level.
struct Phase {
    value: u32,
}

@group(0) @binding(20) var<uniform> phase: Phase;
@group(0) @binding(21) var<storage, read_write> next_queue: array<u32>;

@compute @workgroup_size(256)
fn expand(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let d = phase.value % 3u;
    let count = atomicLoad(&control[d]);
    let first = thread_index(workgroup_id, workgroups, local);
    if first == 0u {
        atomicStore(&control[(d + 2u) % 3u], 0u);
        if count > 0u {
            atomicAdd(&control[3], 1u);
        }
    }
    let out = (d + 1u) % 3u;
    let tag = out + 1u;
    let n = params.triangle_count;
    let stride = workgroups.x * workgroups.y * 256u;
    for (var i = first; i < count; i += stride) {
        let face = queue[i];
        let rank = atomicLoad(&bfs[n + face]);
        for (var k = 0u; k < 3u; k += 1u) {
            let next = neighbors[face * 3u + k];
            if next == NONE {
                continue;
            }
            var state = atomicLoad(&bfs[next]);
            loop {
                if state != 0u {
                    break;
                }
                let result = atomicCompareExchangeWeak(&bfs[next], 0u, tag);
                if result.exchanged {
                    let slot = atomicAdd(&control[out], 1u);
                    next_queue[slot] = next;
                    state = tag;
                } else {
                    state = result.old_value;
                }
            }
            if state == tag {
                atomicMin(&bfs[n + next], rank);
            }
        }
    }
}

// Small meshes (at most LOCAL_FACES triangles): LOCAL_LEVELS consecutive
// levels of `expand` in one single-workgroup dispatch, starting at a level
// L0 with L0 % 6 = phase.value, on a workgroup copy of the growth state.
//
// Entry: every discovered triangle is marked old, then the input frontier
// (queue L0 % 2, count control[L0 % 3]) is marked as relative level 0 with
// its (final) rank. Each level j discovers the undiscovered traversable
// neighbors of the level-j triangles and lowers their rank to the minimum
// over their level-j neighbors, exactly as `expand` does, with workgroup
// barriers between levels. Exit: the triangles discovered here get their
// tag ((absolute level % 3) + 1) and rank in `bfs`, the last frontier goes
// to queue (L0 + LOCAL_LEVELS) % 2 with its count in
// control[(L0 + LOCAL_LEVELS) % 3] (the other two counts cleared), and
// control[3] counts the nonempty levels, so the host's level bookkeeping
// and any following `expand` / `expand_local` dispatch are unchanged.
//
// A workgroup word is 0 (undiscovered), OLD << 16 (discovered before L0) or
// (j + 2) << 16 | rank; ranks are below the distinct seed count, at most the
// triangle count. Both queues are bound fixed: queue (15) holds even levels,
// next_queue (21) odd ones. Loop bounds are constant and every barrier is in
// uniform control flow (FXC).
const LOCAL_LEVELS: u32 = 64u;
const LOCAL_FACES: u32 = 2048u;
const LOCAL_PER_THREAD: u32 = 8u;
const LOCAL_OLD: u32 = 1u;

var<workgroup> local_state: array<atomic<u32>, LOCAL_FACES>;
var<workgroup> local_found: atomic<u32>;
var<workgroup> local_count: u32;

// Visits `next` from a triangle of level `code - 3` with `rank`.
fn local_visit(next: u32, code: u32, rank: u32) {
    let claimed = (code << 16u) | rank;
    var state = atomicLoad(&local_state[next]);
    loop {
        if state != 0u {
            break;
        }
        let result = atomicCompareExchangeWeak(&local_state[next], 0u, claimed);
        if result.exchanged {
            atomicAdd(&local_found, 1u);
            state = claimed;
        } else {
            state = result.old_value;
        }
    }
    if (state >> 16u) == code {
        atomicMin(&local_state[next], claimed);
    }
}

@compute @workgroup_size(256)
fn expand_local(@builtin(local_invocation_index) local: u32) {
    let n = params.triangle_count;
    let p = phase.value;
    // Owned triangles local + 256 i and their traversable neighbors.
    var owned: array<vec3<u32>, LOCAL_PER_THREAD>;
    for (var i = 0u; i < LOCAL_PER_THREAD; i += 1u) {
        let f = local + 256u * i;
        var state = 0u;
        owned[i] = vec3<u32>(NONE);
        if f < n {
            owned[i] = vec3<u32>(
                neighbors[f * 3u],
                neighbors[f * 3u + 1u],
                neighbors[f * 3u + 2u],
            );
            if atomicLoad(&bfs[f]) != 0u {
                state = LOCAL_OLD << 16u;
            }
        }
        atomicStore(&local_state[f], state);
    }
    if local == 0u {
        local_count = atomicLoad(&control[p % 3u]);
        atomicStore(&local_found, 0u);
    }
    var count = workgroupUniformLoad(&local_count);
    for (var i = local; i < count; i += 256u) {
        var f = 0u;
        if p % 2u == 0u {
            f = queue[i];
        } else {
            f = next_queue[i];
        }
        atomicStore(&local_state[f], (2u << 16u) | atomicLoad(&bfs[n + f]));
    }
    workgroupBarrier();
    var nonempty = 0u;
    for (var j = 0u; j < LOCAL_LEVELS; j += 1u) {
        if count > 0u {
            nonempty += 1u;
            for (var i = 0u; i < LOCAL_PER_THREAD; i += 1u) {
                let state = atomicLoad(&local_state[local + 256u * i]);
                if local + 256u * i < n && (state >> 16u) == j + 2u {
                    let rank = state & 0xffffu;
                    for (var k = 0u; k < 3u; k += 1u) {
                        let next = owned[i][k];
                        if next != NONE {
                            local_visit(next, j + 3u, rank);
                        }
                    }
                }
            }
        }
        workgroupBarrier();
        if local == 0u {
            local_count = atomicExchange(&local_found, 0u);
        }
        count = workgroupUniformLoad(&local_count);
    }
    // Write back the triangles discovered in this dispatch.
    let last = LOCAL_LEVELS + 2u;
    let out = (p + LOCAL_LEVELS) % 3u;
    for (var i = 0u; i < LOCAL_PER_THREAD; i += 1u) {
        let f = local + 256u * i;
        if f < n {
            let state = atomicLoad(&local_state[f]);
            let code = state >> 16u;
            if code >= 3u {
                atomicStore(&bfs[f], (p + code - 2u) % 3u + 1u);
                atomicStore(&bfs[n + f], state & 0xffffu);
            }
            if code == last {
                let slot = atomicAdd(&local_found, 1u);
                if (p + LOCAL_LEVELS) % 2u == 0u {
                    queue[slot] = f;
                } else {
                    next_queue[slot] = f;
                }
            }
        }
    }
    if local == 0u {
        atomicStore(&control[out], count);
        atomicStore(&control[(out + 1u) % 3u], 0u);
        atomicStore(&control[(out + 2u) % 3u], 0u);
        atomicAdd(&control[3], nonempty);
    }
}

fn assigned_label(t: u32) -> u32 {
    let rank = atomicLoad(&bfs[params.triangle_count + t]);
    if rank == NONE {
        return NONE;
    }
    return seed_labels[rank];
}

fn seeded_eligible(t: u32) -> bool {
    return (params.flags & FLAG_AUTOMATIC) != 0u
        || atomicLoad(&bfs[params.triangle_count + t]) != NONE;
}

// Seeded regions: traversable neighbors with the same assignment state and
// label. Assigned and unassigned triangles are never traversably adjacent
// (the BFS would have reached the unassigned one).
@compute @workgroup_size(256)
fn union_seeded(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let t = thread_index(workgroup_id, workgroups, local);
    if t >= params.triangle_count || !seeded_eligible(t) {
        return;
    }
    let assigned = atomicLoad(&bfs[params.triangle_count + t]) != NONE;
    let label = assigned_label(t);
    for (var k = 0u; k < 3u; k += 1u) {
        let next = neighbors[t * 3u + k];
        if next == NONE || next < t {
            continue;
        }
        let next_assigned = atomicLoad(&bfs[params.triangle_count + next]) != NONE;
        if next_assigned == assigned && (!assigned || assigned_label(next) == label) {
            unite(t, next);
        }
    }
}

// Region ranking (as `gpu_components.wgsl`) -------------------------------

@compute @workgroup_size(256)
fn flatten(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let t = thread_index(workgroup_id, workgroups, local);
    if t < params.triangle_count {
        labels[t] = find(t);
    }
}

@compute @workgroup_size(256)
fn flatten_seeded(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let t = thread_index(workgroup_id, workgroups, local);
    if t < params.triangle_count {
        if seeded_eligible(t) {
            labels[t] = find(t);
        } else {
            labels[t] = NONE;
        }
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

fn root_flags(block: u32, local: u32) -> vec4<u32> {
    var flags = vec4<u32>(0u);
    for (var k = 0u; k < 4u; k += 1u) {
        let t = block * BLOCK + local * 4u + k;
        if t < params.triangle_count && labels[t] == t {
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
    }
}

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
            atomicStore(&parent[block * BLOCK + local * 4u + k], rank);
            rank += 1u;
        }
    }
}

@compute @workgroup_size(256)
fn relabel(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let t = thread_index(workgroup_id, workgroups, local);
    if t < params.triangle_count {
        let root = labels[t];
        if root != NONE {
            labels[t] = atomicLoad(&parent[root]);
        }
    }
}

// Host download: `pack_params.count` u32 values from `pack_src` (starting at
// `src_offset`) packed `width` bits each (1, 2, 4, 8, 16 or 32) into
// `pack_dst` (from `dst_offset`), low bits first. Every value is below the
// all-ones code except NONE, which saturates to it (the unassigned code).
struct PackParams {
    count: u32,
    width: u32,
    src_offset: u32,
    dst_offset: u32,
}

@group(0) @binding(22) var<uniform> pack_params: PackParams;
@group(0) @binding(23) var<storage, read> pack_src: array<u32>;
@group(0) @binding(24) var<storage, read_write> pack_dst: array<u32>;

@compute @workgroup_size(256)
fn pack(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let word = thread_index(workgroup_id, workgroups, local);
    let width = pack_params.width;
    let per = 32u / width;
    let count = pack_params.count;
    if word >= (count + per - 1u) / per {
        return;
    }
    var mask = 0xffffffffu;
    if width < 32u {
        mask = (1u << width) - 1u;
    }
    let first = word * per;
    let last = min(first + per, count);
    var bits = 0u;
    for (var i = first; i < last; i = i + 1u) {
        let value = min(pack_src[pack_params.src_offset + i], mask);
        bits = bits | (value << ((i - first) * width));
    }
    pack_dst[pack_params.dst_offset + word] = bits;
}

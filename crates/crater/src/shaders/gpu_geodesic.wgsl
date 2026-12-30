// Exact multi-source graph distances for `SurfaceGeodesic` (gpu_geodesic.rs).
//
// Distances are IEEE-754 binary64 values carried as (hi, lo) u32 pairs and
// added with an integer round-to-nearest-even emulation, so every sum is
// bit-identical to the CPU's `f64` addition. A label is (distance, nearest
// source) ordered lexicographically. Nodes are permuted into spatially
// compact blocks of BLOCK nodes, one invocation per node.
//
// `relax` recomputes every label of an active block from scratch (own source
// seed, published labels of nodes in other blocks, and the block's own labels
// in workgroup memory) until the block is locally stable, writes them to
// `pending` and activates the blocks of outside neighbors that may change.
// `publish` then copies `pending` into `labels`, so no workgroup ever reads a
// label while another writes it. Only nodes at most the threshold THETA
// away offer candidates (delta stepping); `advance` (in the first `publish`
// workgroup) raises THETA once no block is active, and wakes the blocks
// holding nodes that now qualify.
//
// Every label is the rounded length of a real walk and labels only fall, so
// at global stability with every reached node under THETA the labels are the
// unique fixpoint the CPU's Dijkstra settles, unless an equal-distance tight
// edge exists (zero-length or absorbed edges); `finish` flags that case for
// an exact CPU finish.

const BLOCK: u32 = 256u;
// Local rounds of one block relaxation at most (set by the host). A
// constant bound, so FXC sees the barriers of the round loop under it.
override INNER_ROUNDS: u32 = 48u;
const NONE: u32 = 0xffffffffu;
const INF_HI: u32 = 0x7ff00000u;

struct Params {
    iteration: u32,
    parity: u32,
    node_count: u32,
    block_count: u32,
    dispatch_x: u32,
    source_count: u32,
    thread_dispatch_x: u32,
    // INNER_ROUNDS as well (the override bounds the loop).
    inner_rounds: u32,
    // THETA step (f64 bits).
    delta_hi: u32,
    delta_lo: u32,
    // Blocks from here on hold one high-degree node each (at local 0).
    heavy_block: u32,
    // Node slots (block_count * BLOCK); slots without a node are gaps.
    slot_count: u32,
    // 1: `relax` and `publish` run over the active-block list (indirect
    // dispatch); 0: over every block, testing its flag.
    listed: u32,
    // Output (original-order) nodes of all members (`pack_predecessors`).
    output_count: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<storage, read> offsets: array<u32>;
@group(0) @binding(1) var<storage, read> targets: array<u32>;
// (hi, lo) bits of each directed edge's f64 length.
@group(0) @binding(2) var<storage, read> weights: array<vec2<u32>>;
// (distance hi, distance lo, nearest source, seeded source or NONE).
@group(0) @binding(3) var<storage, read_write> labels: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> pending: array<vec4<u32>>;
// Four quarters of block_count words: flags of the blocks to relax at even /
// odd iterations, then the lists of those blocks (in activation order).
@group(0) @binding(5) var<storage, read_write> activity: array<atomic<u32>>;
@group(0) @binding(6) var<uniform> params: Params;
// 0/7: a block was activated for the next even/odd iteration, 1: exact-CPU-
// finish flag, 2: relaxed blocks, 3: last busy iteration + 1, 4/5: THETA
// (hi, lo), 6: THETA steps, 8/9: blocks appended to the even/odd list,
// 10/11: length of the even/odd list being relaxed.
@group(0) @binding(7) var<storage, read_write> status: array<atomic<u32>, 16>;
// (permuted node, original vertex) of every distinct source.
@group(0) @binding(8) var<storage, read> sources: array<vec2<u32>>;
// Original graph-node index of every permuted node.
@group(0) @binding(9) var<storage, read> order: array<u32>;
// Outputs in original node order: f64 distance as (lo, hi) little-endian
// words, and (nearest source, predecessor) with NONE for absent.
@group(0) @binding(10) var<storage, read_write> out_distances: array<vec2<u32>>;
@group(0) @binding(11) var<storage, read_write> out_labels: array<vec2<u32>>;
// Per block: smallest reached distance above THETA at its last relaxation
// (INF_HI if none), and that THETA.
@group(0) @binding(12) var<storage, read_write> block_state: array<vec4<u32>>;
// Indirect dispatch size of the next iteration's list (written by `publish`
// and `prime`).
@group(0) @binding(13) var<storage, read_write> next_dispatch: array<u32, 4>;

var<workgroup> shared_distance: array<vec2<u32>, BLOCK>;
var<workgroup> shared_source: array<u32, BLOCK>;
// f32 approximation of every distance (negative outside the f32 normal range).
var<workgroup> shared_approx: array<f32, BLOCK>;
// Whether a node's label changed in the previous local round.
var<workgroup> shared_changed: array<u32, BLOCK>;
var<workgroup> changed_flag: array<u32, 2>;
var<workgroup> active_block: u32;
var<workgroup> shared_theta: vec2<u32>;
var<workgroup> beyond_hi: atomic<u32>;
var<workgroup> beyond_lo: atomic<u32>;
var<workgroup> activated: u32;

// Sum of two non-negative finite binary64 values, rounded to nearest even
// (positive infinity on overflow). Branch-free apart from selects.
fn add_f64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let swap = b.x > a.x || (b.x == a.x && b.y > a.y);
    let x = select(a, b, swap);
    let y = select(b, a, swap);
    let ex = x.x >> 20u;
    let ey = y.x >> 20u;
    let ex_eff = max(ex, 1u);
    let ey_eff = max(ey, 1u);
    // 56-bit significands: implicit bit, 52 fraction bits, 3 guard bits.
    let x_hi = (((x.x & 0xfffffu) | select(0u, 0x100000u, ex != 0u)) << 3u) | (x.y >> 29u);
    let x_lo = x.y << 3u;
    let y_hi0 = (((y.x & 0xfffffu) | select(0u, 0x100000u, ey != 0u)) << 3u) | (y.y >> 29u);
    let y_lo0 = y.y << 3u;
    // Align y by min(shift, 63); every shifted-out bit lands in the sticky bit.
    let shift = min(ex_eff - ey_eff, 63u);
    let words = shift >= 32u;
    let bits = shift & 31u;
    let y_hi1 = select(y_hi0, 0u, words);
    let y_lo1 = select(y_lo0, y_hi0, words);
    let lost = select(0u, y_lo0, words) | (y_lo1 & ((1u << bits) - 1u));
    let carried = select(y_hi1 << ((32u - bits) & 31u), 0u, bits == 0u);
    let y_hi = y_hi1 >> bits;
    let y_lo = (y_lo1 >> bits) | carried | select(0u, 1u, lost != 0u);
    let sum_lo = x_lo + y_lo;
    let sum_hi = x_hi + y_hi + select(0u, 1u, sum_lo < x_lo);
    // A carry into bit 56 shifts once more (keeping the sticky bit).
    let over = sum_hi >= 0x1000000u;
    let lo = select(sum_lo, (sum_lo >> 1u) | (sum_hi << 31u) | (sum_lo & 1u), over);
    let hi = select(sum_hi, sum_hi >> 1u, over);
    let e = ex_eff + select(0u, 1u, over);
    let grs = lo & 7u;
    let m_lo = (lo >> 3u) | (hi << 29u);
    let m_hi = hi >> 3u;
    let up = grs > 4u || (grs == 4u && (m_lo & 1u) == 1u);
    let r_lo = m_lo + select(0u, 1u, up);
    let r_hi = m_hi + select(0u, 1u, up && r_lo == 0u);
    // The implicit bit carries into the exponent field (also on rounding).
    let result = vec2<u32>(((e - 1u) << 20u) + r_hi, r_lo);
    return select(result, vec2<u32>(INF_HI, 0u), e >= 2047u);
}

// The f64 value within a relative 2^-23 as f32, or -1 when that is not a
// normal f32. Not NaN: FXC takes `!(a > b)` for `a <= b`.
fn approx(d: vec2<u32>) -> f32 {
    let e = d.x >> 20u;
    if (d.x | d.y) == 0u {
        return 0.0;
    }
    if e < 897u || e > 1150u {
        return -1.0;
    }
    return bitcast<f32>(((e - 896u) << 23u) | ((d.x & 0xfffffu) << 3u) | (d.y >> 29u));
}

// An offer whose approximation exceeds the best by more than the summed
// approximation errors cannot win.
const SKIP_MARGIN: f32 = 1.0000019073486328;

// Whether the offer `distance + weight` may win against `best`. Without an
// approximation of all three, the exact path decides.
fn may_win(distance: f32, weight: f32, best: f32) -> bool {
    return min(distance, min(weight, best)) < 0.0 || distance + weight <= best * SKIP_MARGIN;
}

fn less(a: vec3<u32>, b: vec3<u32>) -> bool {
    return a.x < b.x || (a.x == b.x && (a.y < b.y || (a.y == b.y && a.z < b.z)));
}

fn at_most(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.x < b.x || (a.x == b.x && a.y <= b.y);
}

fn unreached() -> vec3<u32> {
    return vec3<u32>(INF_HI, 0u, NONE);
}

// The label a node at `distance` offers across an edge, if it qualifies.
fn candidate(distance: vec2<u32>, source: u32, weight: vec2<u32>, theta: vec2<u32>) -> vec3<u32> {
    if !at_most(distance, theta) {
        return unreached();
    }
    return vec3<u32>(add_f64(distance, weight), source);
}

// Status word that collects "a block was activated for an iteration of
// this parity" (0: even, 7: odd).
fn busy_word(parity: u32) -> u32 {
    return select(7u, 0u, parity == 0u);
}

fn block_index(group: vec3<u32>) -> u32 {
    return group.x + group.y * params.dispatch_x;
}

// Flags `block` for the iterations of `parity`; the first flag appends it to
// that parity's list.
fn activate(parity: u32, block: u32) {
    if atomicExchange(&activity[parity * params.block_count + block], 1u) == 0u {
        let slot = atomicAdd(&status[8u + parity], 1u);
        atomicStore(&activity[(2u + parity) * params.block_count + slot], block);
    }
}

// The block a `relax` / `publish` workgroup works on this iteration, or NONE
// (read by one invocation).
fn assigned_block(group: vec3<u32>) -> u32 {
    let index = block_index(group);
    if params.listed != 0u {
        if index < atomicLoad(&status[10u + params.parity]) {
            return atomicLoad(&activity[(2u + params.parity) * params.block_count + index]);
        }
        return NONE;
    }
    if index < params.block_count
        && atomicLoad(&activity[params.parity * params.block_count + index]) != 0u {
        return index;
    }
    return NONE;
}

// Whether a slot of a block holds a graph node: the first `node_count`
// slots, and the first slot of every heavy block.
fn holds_node(block: u32, local: u32) -> bool {
    if block >= params.heavy_block {
        return local == 0u && block < params.block_count;
    }
    return block * BLOCK + local < params.node_count;
}

@compute @workgroup_size(256)
fn init_labels(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x + id.y * params.thread_dispatch_x * 256u;
    if index < params.slot_count {
        labels[index] = vec4<u32>(INF_HI, 0u, NONE, NONE);
    }
    if index < 2u * params.block_count {
        atomicStore(&activity[index], 0u);
    }
    if index < params.block_count {
        block_state[index] = vec4<u32>(INF_HI, 0u, 0u, 0u);
    }
    if index < 16u {
        var value = 0u;
        if index == 4u {
            value = params.delta_hi;
        } else if index == 5u {
            value = params.delta_lo;
        }
        atomicStore(&status[index], value);
    }
}

@compute @workgroup_size(256)
fn seed_sources(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x + id.y * params.thread_dispatch_x * 256u;
    if index >= params.source_count {
        return;
    }
    let source = sources[index];
    // The distance stays unreached so the first relaxation reports the
    // seed as a change and activates the neighboring blocks.
    labels[source.x] = vec4<u32>(INF_HI, 0u, NONE, source.y);
    activate(0u, source.x / BLOCK);
}

// Dispatch size of the first (even) list.
@compute @workgroup_size(1)
fn prime() {
    publish_list(0u);
}

// Freezes the length of `parity`'s list and sizes its dispatch (at least
// one workgroup, which runs `advance`).
fn publish_list(parity: u32) {
    let length = atomicLoad(&status[8u + parity]);
    atomicStore(&status[10u + parity], length);
    let groups = max(length, 1u);
    let x = min(groups, params.dispatch_x);
    next_dispatch[0] = x;
    next_dispatch[1] = (groups + x - 1u) / x;
    next_dispatch[2] = 1u;
}

@compute @workgroup_size(256)
fn relax(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    if local == 0u {
        active_block = assigned_block(group);
        changed_flag[0] = 0u;
        changed_flag[1] = 0u;
        shared_theta = vec2<u32>(atomicLoad(&status[4]), atomicLoad(&status[5]));
        atomicStore(&beyond_hi, NONE);
        atomicStore(&beyond_lo, NONE);
        activated = 0u;
    }
    let block = workgroupUniformLoad(&active_block);
    if block == NONE {
        return;
    }
    if local == 0u {
        atomicAdd(&status[2], 1u);
        atomicMax(&status[3], params.iteration + 1u);
    }
    if block >= params.heavy_block {
        relax_heavy(block, local);
        return;
    }
    let theta = shared_theta;
    let theta_last = block_state[block].zw;
    let base = block * BLOCK;
    let node = base + local;
    var label = vec4<u32>(INF_HI, 0u, NONE, NONE);
    var outside = unreached();
    var start = 0u;
    var end = 0u;
    // A node's edges into its own block come first (host order); they end
    // here.
    var inside_end = 0u;
    if node < params.node_count {
        label = labels[node];
        if label.w != NONE {
            outside = vec3<u32>(0u, 0u, label.w);
        }
        start = offsets[node];
        end = offsets[node + 1u];
        inside_end = start;
        for (var edge = start; edge < end; edge++) {
            let neighbor = targets[edge];
            if neighbor - base >= BLOCK {
                let other = labels[neighbor];
                let proposal = candidate(other.xy, other.z, weights[edge], theta);
                if less(proposal, outside) {
                    outside = proposal;
                }
            } else {
                inside_end = edge + 1u;
            }
        }
    }
    var current = label.xyz;
    shared_distance[local] = label.xy;
    shared_source[local] = label.z;
    shared_approx[local] = approx(label.xy);
    shared_changed[local] = 1u;
    workgroupBarrier();
    var stable = false;
    // Full rounds recompute every label from scratch; incremental rounds
    // only lower a label by the offers of neighbors that just changed. The
    // block is stable once a full round changes nothing.
    var full = true;
    for (var local_round = 0u; local_round < INNER_ROUNDS; local_round++) {
        let flag = local_round & 1u;
        let full_round = full;
        var best = current;
        if full_round {
            best = outside;
        }
        var best_approx = approx(best.xy);
        for (var edge = start; edge < inside_end; edge++) {
            let slot = targets[edge] - base;
            let weight = weights[edge];
            if (full_round || shared_changed[slot] != 0u)
                && may_win(shared_approx[slot], approx(weight), best_approx) {
                let proposal = candidate(shared_distance[slot], shared_source[slot], weight, theta);
                if less(proposal, best) {
                    best = proposal;
                    best_approx = approx(best.xy);
                }
            }
        }
        let changed = any(best != current);
        workgroupBarrier();
        current = best;
        shared_distance[local] = best.xy;
        shared_source[local] = best.z;
        shared_approx[local] = approx(best.xy);
        shared_changed[local] = select(0u, 1u, changed);
        if changed {
            changed_flag[flag] = 1u;
        }
        let any_changed = workgroupUniformLoad(&changed_flag[flag]);
        if local == 0u {
            changed_flag[flag ^ 1u] = 0u;
        }
        if any_changed == 0u {
            if full_round {
                stable = true;
                break;
            }
            full = true;
        } else {
            full = false;
        }
    }
    let qualifies = at_most(current.xy, theta);
    if node < params.node_count {
        pending[node] = vec4<u32>(current, label.w);
        // Outside neighbors see a qualifying node that changed, or one that
        // qualifies since THETA rose after this block's last relaxation.
        let fresh = qualifies && !at_most(current.xy, theta_last);
        if (qualifies && any(current != label.xyz)) || fresh {
            for (var edge = inside_end; edge < end; edge++) {
                let neighbor = targets[edge];
                if neighbor - base >= BLOCK {
                    activate(params.parity ^ 1u, neighbor / BLOCK);
                    activated = 1u;
                }
            }
        }
        if !qualifies && current.x < INF_HI {
            atomicMin(&beyond_hi, current.x);
        }
    }
    workgroupBarrier();
    if node < params.node_count && !qualifies && current.x == atomicLoad(&beyond_hi) {
        atomicMin(&beyond_lo, current.y);
    }
    workgroupBarrier();
    if local == 0u {
        let hi = atomicLoad(&beyond_hi);
        var beyond = vec2<u32>(INF_HI, 0u);
        if hi != NONE {
            beyond = vec2<u32>(hi, atomicLoad(&beyond_lo));
        }
        block_state[block] = vec4<u32>(beyond, theta);
        if !stable {
            activate(params.parity ^ 1u, block);
        }
        if !stable || activated != 0u {
            atomicOr(&status[busy_word(params.parity ^ 1u)], 1u);
        }
    }
}

// A heavy block: its one node's label is the smallest offer of the published
// labels of all neighbors (which all lie in other blocks), reduced by the
// whole workgroup, so a single relaxation is stable.
fn relax_heavy(block: u32, local: u32) {
    let theta = shared_theta;
    let theta_last = block_state[block].zw;
    let node = block * BLOCK;
    let label = labels[node];
    var best = unreached();
    if label.w != NONE && local == 0u {
        best = vec3<u32>(0u, 0u, label.w);
    }
    let start = offsets[node];
    let end = offsets[node + 1u];
    for (var edge = start + local; edge < end; edge += BLOCK) {
        let other = labels[targets[edge]];
        let proposal = candidate(other.xy, other.z, weights[edge], theta);
        if less(proposal, best) {
            best = proposal;
        }
    }
    shared_distance[local] = best.xy;
    shared_source[local] = best.z;
    workgroupBarrier();
    for (var step = 1u; step <= 8u; step++) {
        let width = BLOCK >> step;
        if local < width {
            let other = vec3<u32>(shared_distance[local + width], shared_source[local + width]);
            if less(other, best) {
                best = other;
                shared_distance[local] = best.xy;
                shared_source[local] = best.z;
            }
        }
        workgroupBarrier();
    }
    let current = vec3<u32>(shared_distance[0], shared_source[0]);
    let qualifies = at_most(current.xy, theta);
    let fresh = qualifies && !at_most(current.xy, theta_last);
    if (qualifies && any(current != label.xyz)) || fresh {
        for (var edge = start + local; edge < end; edge += BLOCK) {
            activate(params.parity ^ 1u, targets[edge] / BLOCK);
        }
        if local == 0u {
            atomicOr(&status[busy_word(params.parity ^ 1u)], 1u);
        }
    }
    if local == 0u {
        pending[node] = vec4<u32>(current, label.w);
        var beyond = vec2<u32>(INF_HI, 0u);
        if !qualifies && current.x < INF_HI {
            beyond = current.xy;
        }
        block_state[block] = vec4<u32>(beyond, theta);
    }
}

@compute @workgroup_size(256)
fn publish(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    if local == 0u {
        active_block = assigned_block(group);
    }
    let block = workgroupUniformLoad(&active_block);
    if block != NONE {
        let node = block * BLOCK + local;
        if holds_node(block, local) {
            labels[node] = pending[node];
        }
        if local == 0u {
            atomicStore(&activity[params.parity * params.block_count + block], 0u);
        }
    }
    // The first workgroup also runs the THETA step (it reads only what `relax`
    // wrote, and the activity quarters `publish` does not touch), then closes
    // the next list and empties this one.
    if block_index(group) == 0u {
        advance(local);
        storageBarrier();
        if local == 0u {
            publish_list(params.parity ^ 1u);
            atomicStore(&status[8u + params.parity], 0u);
        }
    }
}

var<workgroup> quiet_flag: u32;
var<workgroup> next_theta: vec2<u32>;

// Once no block is active, raises THETA by DELTA (at least to the nearest
// waiting distance) and wakes every block holding a node that now qualifies.
fn advance(local: u32) {
    // Iteration t+1 has work if `relax` activated a block: nothing to do.
    // (Clear the word iteration t+2 reports into.)
    if local == 0u {
        atomicStore(&status[busy_word(params.parity)], 0u);
        atomicStore(&beyond_hi, NONE);
        atomicStore(&beyond_lo, NONE);
        quiet_flag = select(0u, 1u, atomicLoad(&status[busy_word(params.parity ^ 1u)]) == 0u);
    }
    if workgroupUniformLoad(&quiet_flag) == 0u {
        return;
    }
    for (var block = local; block < params.block_count; block += 256u) {
        let state = block_state[block];
        if state.x < INF_HI {
            atomicMin(&beyond_hi, state.x);
        }
    }
    workgroupBarrier();
    let hi = atomicLoad(&beyond_hi);
    for (var block = local; block < params.block_count; block += 256u) {
        let state = block_state[block];
        if state.x == hi {
            atomicMin(&beyond_lo, state.y);
        }
    }
    workgroupBarrier();
    if local == 0u {
        var flag = 0u;
        if hi != NONE {
            flag = 1u;
            let theta = vec2<u32>(atomicLoad(&status[4]), atomicLoad(&status[5]));
            var raised = add_f64(theta, vec2<u32>(params.delta_hi, params.delta_lo));
            let waiting = vec2<u32>(hi, atomicLoad(&beyond_lo));
            if at_most(raised, waiting) {
                raised = waiting;
            }
            atomicStore(&status[4], raised.x);
            atomicStore(&status[5], raised.y);
            atomicAdd(&status[6], 1u);
            next_theta = raised;
        }
        quiet_flag = flag;
    }
    if workgroupUniformLoad(&quiet_flag) == 0u {
        return;
    }
    let theta = next_theta;
    for (var block = local; block < params.block_count; block += 256u) {
        if at_most(block_state[block].xy, theta) {
            activate(params.parity ^ 1u, block);
        }
    }
}

// Predecessor of every node and the outputs in original node order. The
// CPU's first relaxation with the final label comes from the candidate with
// the smallest (distance, original index) unless an equal-distance tight
// edge exists, which is flagged.
@compute @workgroup_size(256)
fn finish(@builtin(global_invocation_id) id: vec3<u32>) {
    let node = id.x + id.y * params.thread_dispatch_x * 256u;
    if node >= params.slot_count {
        return;
    }
    let original = order[node];
    if original == NONE {
        return;
    }
    let label = labels[node];
    if label.x >= INF_HI {
        out_distances[original] = vec2<u32>(0u, INF_HI);
        out_labels[original] = vec2<u32>(NONE, NONE);
        if label.z != NONE {
            // A sum overflowed to infinity: the CPU reports the error.
            atomicStore(&status[1], 1u);
        }
        return;
    }
    out_distances[original] = vec2<u32>(label.y, label.x);
    var predecessor = NONE;
    if label.w == NONE || label.w != label.z {
        var best_distance = vec2<u32>(NONE, NONE);
        var tie = false;
        let end = offsets[node + 1u];
        for (var edge = offsets[node]; edge < end; edge++) {
            let neighbor = targets[edge];
            let other = labels[neighbor];
            if other.x >= INF_HI || other.z != label.z {
                continue;
            }
            let sum = add_f64(other.xy, weights[edge]);
            if any(sum != label.xy) {
                continue;
            }
            if all(other.xy == label.xy) {
                tie = true;
            }
            let index = order[neighbor];
            let smaller = other.x < best_distance.x
                || (other.x == best_distance.x
                    && (other.y < best_distance.y
                        || (other.y == best_distance.y && index < predecessor)));
            if smaller {
                best_distance = other.xy;
                predecessor = index;
            }
        }
        if tie || predecessor == NONE {
            atomicStore(&status[1], 1u);
        }
    }
    out_labels[original] = vec2<u32>(label.z, predecessor);
}

// The predecessor word of every output node, four per `pending` element, for
// the compact host emit (`pending` is idle once the rounds are done; the host
// rebuilds distances and nearest sources from this tree).
@compute @workgroup_size(256)
fn pack_predecessors(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x + id.y * params.thread_dispatch_x * 256u;
    let first = index * 4u;
    let count = params.output_count;
    if first >= count {
        return;
    }
    let last = count - 1u;
    pending[index] = vec4<u32>(
        out_labels[first].y,
        select(NONE, out_labels[min(first + 1u, last)].y, first + 1u < count),
        select(NONE, out_labels[min(first + 2u, last)].y, first + 2u < count),
        select(NONE, out_labels[min(first + 3u, last)].y, first + 3u < count),
    );
}

// Contour topology of a GPU plane slice whose active triangles are all
// certain crossings (`gpu_slice.rs`). Runs after `gpu_slice_plane.wgsl`
// compacted the active triangles (ascending) and their count.
//
// A certain crossing has three certainly classified, distinct vertices that
// are not all on one side, so `slice_plane` gives it exactly one `Crossing`
// segment between the hits on its two sign-changing edges. Each such edge
// hit is an "occurrence" keyed by the ordered vertex pair (a, b), a < b:
// occurrence 2i + e is the e-th sign-changing edge (in corner order) of
// active slot i. The passes reproduce `slice_plane`'s numbering exactly:
//
// 1. `sort_local`: occurrence records (key, id, flags), fallback flags
//    (uncertain or repeated vertices, capacity overflow) and a bitonic sort
//    of every 1024 occurrences by (a, b, id) in shared memory.
// 2. `sort_merge_runs` (one dispatch per 16-fold run growth, so one for up
//    to 16384 occurrences): every occurrence finds its merged position by
//    binary searches in the other sorted runs of its group (a stable
//    16-way merge), and on the last merge adds its point flags (new key,
//    smaller endpoint) to its 1024-position block's counters.
// 3. `topo_points`: points are the unique keys in ascending order; each
//    run of equal keys records where it starts and how many segments have
//    a smaller first endpoint (block offsets reduced per workgroup).
// 4. `topo_segments`: segments sorted by (first point, second point,
//    triangle) and, per point, the record (a, b | forward << 31) of its
//    first occurrence in that order (whose edge direction fixes the CPU's
//    f64 position).
//
// Anything else (uncertain vertices, repeated vertices, more than
// `MAX_RUN` occurrences of one edge, capacity overflow) sets a flag and the
// host classifies the active triangles on the CPU instead.

struct MergeStep {
    // Length of the sorted runs merged by this step (power of two >= 1024).
    run: u32,
    // Nonzero on the last merge, which also counts the point flags.
    last: u32,
}

@group(0) @binding(0) var<storage, read> triangles: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> vertex_states: array<u32>;
@group(0) @binding(2) var<storage, read> active_triangles: array<u32>;
// Active-block offsets; the last entry is the active triangle count.
@group(0) @binding(3) var<storage, read> block_counts: array<u32>;
// (a, b, id | forward << 30 | smaller << 31, 0): `smaller` when this is the
// smaller endpoint key of its segment, `forward` when its edge runs from a
// to b in corner order; sentinel keys pad the capacity.
@group(0) @binding(4) var<storage, read_write> occurrences: array<vec4<u32>>;
// 0: flags, 1: points, 2: active count, 3: unused.
@group(0) @binding(5) var<storage, read_write> atomics: array<atomic<u32>>;
// Per block of 1024 sorted occurrences: new keys (low 16 bits) and
// smaller-endpoint occurrences (high 16 bits).
@group(0) @binding(6) var<storage, read_write> topo_blocks: array<atomic<u32>>;
// Point index of each occurrence id.
@group(0) @binding(8) var<storage, read_write> point_of_occurrence: array<u32>;
// Per point: (first sorted position of its run, smaller endpoints before
// it); entry `points` holds (2 * active, active).
@group(0) @binding(9) var<storage, read_write> runs: array<vec2<u32>>;
// Per point: (a, b | forward << 31).
@group(0) @binding(11) var<storage, read_write> point_records: array<vec2<u32>>;
// Per segment rank: first point, second point, source triangle.
@group(0) @binding(12) var<storage, read_write> segment_records: array<u32>;
@group(0) @binding(13) var<uniform> step: MergeStep;
// Merge destination (the other occurrence buffer).
@group(0) @binding(14) var<storage, read_write> merged: array<vec4<u32>>;

const UNCERTAIN: u32 = 1u;
const OVERFLOW: u32 = 2u;
const LONG_RUN: u32 = 4u;
const MAX_RUN: u32 = 64u;
const SENTINEL: u32 = 0xffffffffu;
const ID_MASK: u32 = 0x3fffffffu;
const FORWARD: u32 = 0x40000000u;
const SMALLER: u32 = 0x80000000u;
// Sorted runs merged at once by `sort_merge_runs`.
const FAN_IN: u32 = 16u;

fn global_index(workgroup_id: vec3<u32>, workgroups: vec3<u32>, local: u32, width: u32) -> u32 {
    return (workgroup_id.x + workgroup_id.y * workgroups.x) * width + local;
}

fn active_count() -> u32 {
    return block_counts[arrayLength(&block_counts) - 1u];
}

// The two sign-changing edges of a certain crossing in corner order as
// (first, second) vertex pairs, or flags when the triangle is not one.
struct Crossing {
    valid: bool,
    edges: array<vec2<u32>, 2>,
}

fn crossing(t: u32) -> Crossing {
    var result: Crossing;
    result.valid = false;
    let triangle = triangles[t].xyz;
    let states = vec3<u32>(
        vertex_states[triangle.x],
        vertex_states[triangle.y],
        vertex_states[triangle.z],
    );
    if any(states == vec3<u32>(2u)) || triangle.x == triangle.y || triangle.y == triangle.z
        || triangle.z == triangle.x {
        return result;
    }
    // Sign changes on the corner edges (0, 1), (1, 2), (2, 0); certain
    // states that are not all equal change sign on exactly two of them.
    // (No dynamic array writes: FXC cannot address them.)
    let change01 = states.x != states.y;
    let change12 = states.y != states.z;
    let change20 = states.z != states.x;
    let edge01 = triangle.xy;
    let edge12 = triangle.yz;
    let edge20 = triangle.zx;
    result.edges[0] = select(edge12, edge01, change01);
    result.edges[1] = select(edge20, select(edge20, edge12, change12), change01);
    result.valid = u32(change01) + u32(change12) + u32(change20) == 2u;
    return result;
}

fn key_less(left: vec2<u32>, right: vec2<u32>) -> bool {
    return left.x < right.x || (left.x == right.x && left.y < right.y);
}

fn ordered(edge: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(min(edge.x, edge.y), max(edge.x, edge.y));
}

fn forward_flag(edge: vec2<u32>) -> u32 {
    return select(0u, FORWARD, edge.x < edge.y);
}

var<workgroup> sort_a: array<u32, 1024>;
var<workgroup> sort_b: array<u32, 1024>;
var<workgroup> sort_id: array<u32, 1024>;

fn shared_less(left: u32, right: u32) -> bool {
    if sort_a[left] != sort_a[right] {
        return sort_a[left] < sort_a[right];
    }
    if sort_b[left] != sort_b[right] {
        return sort_b[left] < sort_b[right];
    }
    return sort_id[left] < sort_id[right];
}

fn shared_swap(left: u32, right: u32) {
    let a = sort_a[left];
    let b = sort_b[left];
    let id = sort_id[left];
    sort_a[left] = sort_a[right];
    sort_b[left] = sort_b[right];
    sort_id[left] = sort_id[right];
    sort_a[right] = a;
    sort_b[right] = b;
    sort_id[right] = id;
}

fn store_shared(i: u32, value: vec3<u32>) {
    sort_a[i] = value.x;
    sort_b[i] = value.y;
    sort_id[i] = value.z;
}

// Compare-exchange of the local pair (i, i ^ j) inside a bitonic block of
// size k; the block of 1024 is sorted ascending.
fn shared_step(local: u32, k: u32, j: u32) {
    for (var h = 0u; h < 2u; h += 1u) {
        // 512 pairs per step: thread `local` handles pairs local and
        // local + 256.
        let pair = local + 256u * h;
        let low = (pair / j) * 2u * j + pair % j;
        let high = low + j;
        let ascending = (low & k) == 0u;
        if shared_less(high, low) == ascending {
            shared_swap(low, high);
        }
    }
    workgroupBarrier();
}

// One workgroup per 1024 occurrences (512 active slots): builds the
// occurrence records and sorts them ascending in shared memory.
@compute @workgroup_size(256)
fn sort_local(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    let base = block * 1024u;
    let capacity = arrayLength(&occurrences);
    let active_total = active_count();
    if local == 0u && block < arrayLength(&topo_blocks) {
        atomicStore(&topo_blocks[block], 0u);
    }
    if block == 0u && local == 0u {
        atomicStore(&atomics[2], active_total);
        if active_total > capacity / 2u {
            atomicOr(&atomics[0], OVERFLOW);
        }
    }
    let sentinel = vec3<u32>(SENTINEL, SENTINEL, SENTINEL);
    for (var h = 0u; h < 2u; h += 1u) {
        let pair = local + 256u * h;
        let slot = base / 2u + pair;
        var first = sentinel;
        var second = sentinel;
        if slot < active_total && 2u * slot + 1u < capacity {
            let found = crossing(active_triangles[slot]);
            if found.valid {
                let first_key = ordered(found.edges[0]);
                let second_key = ordered(found.edges[1]);
                let smaller = select(SMALLER, 0u, key_less(first_key, second_key));
                first = vec3<u32>(
                    first_key,
                    (2u * slot) | forward_flag(found.edges[0]) | (smaller ^ SMALLER),
                );
                second = vec3<u32>(
                    second_key,
                    (2u * slot + 1u) | forward_flag(found.edges[1]) | smaller,
                );
            } else {
                atomicOr(&atomics[0], UNCERTAIN);
            }
        }
        store_shared(2u * pair, first);
        store_shared(2u * pair + 1u, second);
    }
    workgroupBarrier();
    // All 55 steps of a 1024-wide bitonic sort, k = 2 .. 1024 and j = k / 2
    // .. 1, under one constant loop bound (barriers need it on FXC).
    var k = 2u;
    var j = 1u;
    for (var s = 0u; s < 55u; s += 1u) {
        shared_step(local, k, j);
        if j == 1u {
            k *= 2u;
            j = k / 2u;
        } else {
            j /= 2u;
        }
    }
    for (var h = 0u; h < 4u; h += 1u) {
        let i = local + 256u * h;
        if base + i < capacity {
            occurrences[base + i] = vec4<u32>(sort_a[i], sort_b[i], sort_id[i], 0u);
        }
    }
}

// Sort order: (a, b, id with its flag bits). Ids are unique, so only the
// sentinels compare equal.
fn record_less(left: vec4<u32>, right: vec4<u32>) -> bool {
    if left.x != right.x {
        return left.x < right.x;
    }
    if left.y != right.y {
        return left.y < right.y;
    }
    return left.z < right.z;
}

fn same_key(left: vec4<u32>, right: vec4<u32>) -> bool {
    return left.x == right.x && left.y == right.y;
}

// Whether `entry` of another run precedes `value` in merged order: entries
// of earlier runs when <= it, of later runs when < it.
fn precedes(entry: vec4<u32>, value: vec4<u32>, earlier: bool) -> bool {
    return select(record_less(entry, value), !record_less(value, entry), earlier);
}

// One thread per occurrence: merges groups of `FAN_IN` sorted runs of
// length `step.run` from `occurrences` into `merged`. An occurrence's
// merged position is its index in its own run plus, for every other run of
// its group, the number of entries that precede it there (earlier runs:
// entries <= it; later runs: entries < it), which is a stable merge and a
// permutation even for the equal sentinels.
@compute @workgroup_size(256)
fn sort_merge_runs(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let i = global_index(workgroup_id, workgroups, local, 256u);
    let capacity = arrayLength(&occurrences);
    let run = step.run;
    if i >= capacity || run == 0u || capacity % run != 0u {
        return;
    }
    let group = run * FAN_IN;
    let group_start = (i / group) * group;
    let runs_in_group = min(FAN_IN, (capacity - group_start) / run);
    let own = (i - group_start) / run;
    let index = i % run;
    let value = occurrences[i];
    var position = group_start + index;
    // Whether an entry before `value` in merged order has its key: the
    // merged predecessor is the largest of the entries just before it in
    // every run, and it shares the key iff one of them does.
    var repeated = index > 0u && same_key(occurrences[i - 1u], value);
    for (var s = 0u; s < FAN_IN; s += 1u) {
        if s >= runs_in_group || s == own {
            continue;
        }
        let start = group_start + s * run;
        // Binary lifting over the run (a power of two): the entries that
        // precede `value` form a prefix.
        var count = 0u;
        for (var width = run / 2u; width > 0u; width /= 2u) {
            if precedes(occurrences[start + count + width - 1u], value, s < own) {
                count += width;
            }
        }
        if precedes(occurrences[start + count], value, s < own) {
            count += 1u;
        }
        position += count;
        if count > 0u && same_key(occurrences[start + count - 1u], value) {
            repeated = true;
        }
    }
    if position >= capacity {
        return;
    }
    merged[position] = value;
    if step.last != 0u {
        let total = 2u * min(active_count(), capacity / 2u);
        let packed = select(1u, 0u, repeated) | ((value.z >> 31u) << 16u);
        if position < total && packed != 0u && position / 1024u < arrayLength(&topo_blocks) {
            atomicAdd(&topo_blocks[position / 1024u], packed);
        }
    }
}

var<workgroup> scan: array<u32, 256>;
var<workgroup> scan_pair: array<vec2<u32>, 256>;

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

// Sum of `value` over the workgroup.
fn workgroup_pair_sum(local: u32, value: vec2<u32>) -> vec2<u32> {
    scan_pair[local] = value;
    workgroupBarrier();
    for (var offset = 128u; offset > 0u; offset /= 2u) {
        if local < offset {
            scan_pair[local] += scan_pair[local + offset];
        }
        workgroupBarrier();
    }
    return scan_pair[0];
}

// Point flags of sorted position q: new key (bit 0) and smaller endpoint
// (bit 16), packed for one 32-bit scan.
fn position_flags(q: u32, total: u32) -> u32 {
    if q >= total {
        return 0u;
    }
    let value = occurrences[q];
    var flags = 0u;
    if q == 0u {
        flags = 1u;
    } else {
        let previous = occurrences[q - 1u];
        if previous.x != value.x || previous.y != value.y {
            flags = 1u;
        }
    }
    return flags | ((value.z >> 31u) << 16u);
}

// One workgroup per 1024 sorted positions.
@compute @workgroup_size(256)
fn topo_points(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    let blocks = arrayLength(&topo_blocks);
    let total = 2u * min(active_count(), arrayLength(&occurrences) / 2u);
    // (new keys, smaller endpoints) before this block. The block counters
    // are at most 1024 each; their sums are at most the capacity.
    var before = vec2<u32>(0u);
    for (var i = local; i < min(block, blocks); i += 256u) {
        let packed = atomicLoad(&topo_blocks[i]);
        before += vec2<u32>(packed & 0xffffu, packed >> 16u);
    }
    let offsets = workgroup_pair_sum(local, before);
    var flags: array<u32, 4>;
    var packed = 0u;
    for (var k = 0u; k < 4u; k += 1u) {
        flags[k] = position_flags(block * 1024u + local * 4u + k, total);
        packed += flags[k];
    }
    let inclusive = workgroup_inclusive_scan(local, packed);
    if block >= blocks {
        return;
    }
    var news = offsets.x + ((inclusive - packed) & 0xffffu);
    var smaller = offsets.y + ((inclusive - packed) >> 16u);
    for (var k = 0u; k < 4u; k += 1u) {
        let q = block * 1024u + local * 4u + k;
        if q < total {
            if (flags[k] & 1u) != 0u {
                runs[news] = vec2<u32>(q, smaller);
                news += 1u;
            }
            point_of_occurrence[occurrences[q].z & ID_MASK] = news - 1u;
            smaller += flags[k] >> 16u;
        }
    }
    if block == blocks - 1u && local == 255u {
        let points = offsets.x + (inclusive & 0xffffu);
        let active_total = total / 2u;
        atomicStore(&atomics[1], points);
        if points < arrayLength(&runs) {
            runs[points] = vec2<u32>(total, active_total);
        }
    }
}

// The record (a, b | forward << 31) of `point`'s first occurrence in
// sorted segment order: the occurrence of the segment with the smallest
// (first point, second point, slot) among those that contain the point.
fn point_record(point: u32) {
    let run = runs[point];
    let run_end = runs[point + 1u].x;
    if run_end - run.x > MAX_RUN {
        atomicOr(&atomics[0], LONG_RUN);
        return;
    }
    var best = vec3<u32>(SENTINEL);
    var best_q = run.x;
    for (var q = run.x; q < run_end; q += 1u) {
        let id = occurrences[q].z & ID_MASK;
        let other = point_of_occurrence[id ^ 1u];
        let candidate = vec3<u32>(min(point, other), max(point, other), id / 2u);
        let less = candidate.x < best.x
            || (candidate.x == best.x && (candidate.y < best.y
            || (candidate.y == best.y && candidate.z < best.z)));
        if less {
            best = candidate;
            best_q = q;
        }
    }
    let first = occurrences[best_q];
    let forward = (first.z >> 30u) & 1u;
    point_records[point] = vec2<u32>(first.x, first.y | (forward << 31u));
}

// One thread per active slot: the segment's rank and record, and the
// records of points 2 * slot and 2 * slot + 1.
@compute @workgroup_size(256)
fn topo_segments(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let slot = global_index(workgroup_id, workgroups, local, 256u);
    let capacity = arrayLength(&occurrences);
    let active_total = atomicLoad(&atomics[2]);
    if slot >= min(active_total, capacity / 2u) || 2u * slot + 1u >= capacity {
        return;
    }
    let points = atomicLoad(&atomics[1]);
    for (var e = 0u; e < 2u; e += 1u) {
        let point = 2u * slot + e;
        if point < points && point + 1u < arrayLength(&runs) {
            point_record(point);
        }
    }
    let first_point = point_of_occurrence[2u * slot];
    let second_point = point_of_occurrence[2u * slot + 1u];
    let low = min(first_point, second_point);
    let high = max(first_point, second_point);
    let run = runs[low];
    let run_end = runs[low + 1u].x;
    if run_end - run.x > MAX_RUN {
        atomicOr(&atomics[0], LONG_RUN);
        return;
    }
    // Segments sharing the first point, ordered by (second point, slot).
    var rank = run.y;
    for (var q = run.x; q < run_end; q += 1u) {
        let id = occurrences[q].z & ID_MASK;
        let other_slot = id / 2u;
        let other = point_of_occurrence[id ^ 1u];
        if other > low && (other < high || (other == high && other_slot < slot)) {
            rank += 1u;
        }
    }
    segment_records[3u * rank] = low;
    segment_records[3u * rank + 1u] = high;
    segment_records[3u * rank + 2u] = active_triangles[slot];
}

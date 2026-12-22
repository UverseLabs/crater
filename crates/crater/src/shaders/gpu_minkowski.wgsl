// GPU stages of exact convex Minkowski sums and differences
// (`gpu_minkowski.rs`). A candidate is the rounded `left[i] + right[j]` (the
// host negates nothing: a difference adds `-right[j]`, which rounds exactly
// like `left[i] - right[j]`) of unique operand points, for the pair index
// `i * right_count + j`.
//
// - `extremes_partial` / `extremes_reduce`: one extreme operand point per
//   direction (f32 scores; any choice is valid, it only shapes the inner
//   polytopes);
// - `classify`: certified f32 tests of candidates against every face of an
//   exact inner polytope of the candidates (see `convex/gpu_support.rs`).
//   The coarse pass lists every pair not certified strictly inside the
//   coarse polytope; the `FINE` pass tests those against the fine polytope
//   and lists (pair, direction cells) for every pair with a cell;
// - `fine_args`: the indirect dispatch size of the fine pass;
// - `insert`: every candidate's exact coordinates (canonical zero bits) into
//   an open-addressing table, one entry (pair + 1) per distinct candidate;
// - `rank`: for every distinct candidate, the number of hull vertices
//   (sorted, ordered keys) below it, as a histogram.
struct Params {
    left_count: u32,
    right_count: u32,
    pair_count: u32,
    table_mask: u32,
    difference: u32,
    // Always zero; XORed into candidate bits so no compiler rewrites the
    // rounded candidate through its operands.
    zero: u32,
    candidate_capacity: u32,
    survivor_capacity: u32,
    hull_count: u32,
    directions: u32,
    chunk_count: u32,
    point_count: u32,
    max_row: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct HullFace {
    plane: vec4<f32>,
    // alpha and beta (f32 bits), cells, padding
    aux: vec4<u32>,
}

// Face tiles of 256 faces; the host pads the face list to this many tiles.
override FACE_TILES: u32 = 2u;
// Classify the coarse candidate list (and write survivors).
override FINE: bool = false;
// Aggregate the rank histogram in workgroup memory (hull_count < 2048).
override LOCAL_HISTOGRAM: bool = false;

const CHUNK: u32 = 4096u;
const HISTOGRAM_SLOTS: u32 = 2048u;
const RANK_SLOTS_PER_THREAD: u32 = 16u;
// counters: candidates, survivors, table failures, distinct candidates
const CANDIDATES: u32 = 0u;
const SURVIVORS: u32 = 1u;
const FAILURES: u32 = 2u;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> left: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> right: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> faces: array<HullFace>;
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> candidates: array<u32>;
@group(0) @binding(6) var<storage, read_write> survivors: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> table: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read> hull_keys: array<vec4<u32>>;
@group(0) @binding(9) var<storage, read_write> histogram: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read_write> dispatch_args: array<u32>;
@group(0) @binding(11) var<storage, read> directions: array<vec4<f32>>;
@group(0) @binding(12) var<storage, read_write> partials: array<vec2<u32>>;
@group(0) @binding(13) var<storage, read_write> extremes: array<u32>;

var<workgroup> point_tile: array<vec3<f32>, 256>;
var<workgroup> face_tile: array<HullFace, 256>;
var<workgroup> local_histogram: array<atomic<u32>, HISTOGRAM_SLOTS>;

// Canonical-zero bits of the rounded candidate of `pair`.
fn candidate_bits(pair: u32) -> vec3<u32> {
    let i = pair / params.right_count;
    let j = pair - i * params.right_count;
    let a = left[i].xyz;
    let b = right[j].xyz;
    let c = a + select(b, -b, params.difference != 0u);
    let bits = bitcast<vec3<u32>>(c) ^ vec3<u32>(params.zero);
    return select(bits, vec3<u32>(0u), bits == vec3<u32>(0x80000000u));
}

fn mix(value: u32) -> u32 {
    var h = value;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return h;
}

// Unsigned keys in the numeric (total) order of finite f32 bits.
fn ordered(bits: vec3<u32>) -> vec3<u32> {
    let negative = (bits & vec3<u32>(0x80000000u)) != vec3<u32>(0u);
    return select(bits ^ vec3<u32>(0x80000000u), ~bits, negative);
}

fn key_less(a: vec3<u32>, b: vec3<u32>) -> bool {
    if a.x != b.x {
        return a.x < b.x;
    }
    if a.y != b.y {
        return a.y < b.y;
    }
    return a.z < b.z;
}

// Workgroup (chunk, direction block) over the operand bound as `left`:
// each thread keeps the best point of one direction over the chunk.
@compute @workgroup_size(256)
fn extremes_partial(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let chunk = workgroup.x;
    let direction_index = workgroup.y * 256u + local;
    let direction = directions[direction_index].xyz;
    let count = params.point_count;
    let start = chunk * CHUNK;
    var best = -3.402823466e+38;
    var best_index = 0xffffffffu;
    for (var tile = 0u; tile < CHUNK / 256u; tile += 1u) {
        let base = start + tile * 256u;
        workgroupBarrier();
        if base + local < count {
            point_tile[local] = left[base + local].xyz;
        }
        workgroupBarrier();
        let available = min(256u, select(0u, count - base, base < count));
        for (var k = 0u; k < available; k += 1u) {
            let score = dot(point_tile[k], direction);
            if score > best {
                best = score;
                best_index = base + k;
            }
        }
    }
    partials[chunk * params.directions + direction_index] =
        vec2<u32>(bitcast<u32>(best), best_index);
}

@compute @workgroup_size(256)
fn extremes_reduce(@builtin(global_invocation_id) id: vec3<u32>) {
    let direction_index = id.x;
    if direction_index >= params.directions {
        return;
    }
    var best = -3.402823466e+38;
    var best_index = 0xffffffffu;
    for (var chunk = 0u; chunk < params.chunk_count; chunk += 1u) {
        let entry = partials[chunk * params.directions + direction_index];
        let score = bitcast<f32>(entry.x);
        if entry.y != 0xffffffffu && (best_index == 0xffffffffu || score > best) {
            best = score;
            best_index = entry.y;
        }
    }
    extremes[direction_index] = best_index;
}

// Pairs (coarse) or coarse candidates (`FINE`) of the current pass.
fn pass_count() -> u32 {
    if FINE {
        return min(atomicLoad(&counters[CANDIDATES]), params.candidate_capacity);
    }
    return params.pair_count;
}

fn pass_pair(slot: u32) -> u32 {
    if FINE {
        return candidates[slot];
    }
    return slot;
}

// Four pairs per thread (strided by 256) share every face read from
// workgroup memory.
@compute @workgroup_size(256)
fn classify(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let base = (workgroup.x + workgroup.y * groups.x) * 1024u + local;
    let slot = base + vec4<u32>(0u, 256u, 512u, 768u);
    let valid = slot < vec4<u32>(pass_count());
    var pair = vec4<u32>(0u);
    var px = vec4<f32>(0.0);
    var py = vec4<f32>(0.0);
    var pz = vec4<f32>(0.0);
    for (var j = 0u; j < 4u; j += 1u) {
        if valid[j] {
            pair[j] = pass_pair(slot[j]);
            let p = bitcast<vec3<f32>>(candidate_bits(pair[j]));
            px[j] = p.x;
            py[j] = p.y;
            pz[j] = p.z;
        }
    }
    let norm = abs(px) + abs(py) + abs(pz);
    var cells = vec4<u32>(0u);
    for (var tile = 0u; tile < FACE_TILES; tile += 1u) {
        workgroupBarrier();
        face_tile[local] = faces[tile * 256u + local];
        workgroupBarrier();
        for (var k = 0u; k < 256u; k += 1u) {
            let face = face_tile[k];
            let value = face.plane.x * px + face.plane.y * py + face.plane.z * pz
                - vec4<f32>(face.plane.w);
            let margin = bitcast<f32>(face.aux.x) * norm + vec4<f32>(bitcast<f32>(face.aux.y));
            // Certified strictly inside only where value < -margin.
            cells |= select(vec4<u32>(face.aux.z), vec4<u32>(0u), value < -margin);
        }
    }
    for (var j = 0u; j < 4u; j += 1u) {
        if valid[j] && cells[j] != 0u {
            if FINE {
                let at = atomicAdd(&counters[SURVIVORS], 1u);
                if at < params.survivor_capacity {
                    survivors[at] = vec2<u32>(pair[j], cells[j]);
                }
            } else {
                let at = atomicAdd(&counters[CANDIDATES], 1u);
                if at < params.candidate_capacity {
                    candidates[at] = pair[j];
                }
            }
        }
    }
}

// Indirect dispatch size of the fine classification (1024 per workgroup).
@compute @workgroup_size(1)
fn fine_args() {
    let count = min(atomicLoad(&counters[CANDIDATES]), params.candidate_capacity);
    let needed = (count + 1023u) / 1024u;
    let row = min(needed, params.max_row);
    dispatch_args[0] = row;
    dispatch_args[1] = select(0u, (needed + row - 1u) / max(row, 1u), row > 0u);
    dispatch_args[2] = 1u;
}

// Claims or finds the table slot of the candidate's coordinates (stored as
// pair + 1, zero is empty).
@compute @workgroup_size(256)
fn insert(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let pair = (workgroup.x + workgroup.y * groups.x) * 256u + local;
    if pair >= params.pair_count {
        return;
    }
    let key = candidate_bits(pair);
    var slot = mix(key.x ^ mix(key.y ^ mix(key.z))) & params.table_mask;
    var probes = 0u;
    loop {
        if probes > params.table_mask {
            // A full table cannot happen at twice the pair count; report it.
            atomicAdd(&counters[FAILURES], 1u);
            break;
        }
        let result = atomicCompareExchangeWeak(&table[slot], 0u, pair + 1u);
        if result.exchanged {
            break;
        }
        if result.old_value != 0u {
            if all(candidate_bits(result.old_value - 1u) == key) {
                break;
            }
            slot = (slot + 1u) & params.table_mask;
            probes += 1u;
        }
    }
}

// Number of hull keys below `key`.
fn lower_bound(key: vec3<u32>) -> u32 {
    var low = 0u;
    var high = params.hull_count;
    while low < high {
        let middle = (low + high) / 2u;
        if key_less(hull_keys[middle].xyz, key) {
            low = middle + 1u;
        } else {
            high = middle;
        }
    }
    return low;
}

// Every distinct candidate (table entry) adds one to the bucket of the
// number of hull vertices below it; RANK_SLOTS_PER_THREAD table slots per
// thread, strided by 256.
@compute @workgroup_size(256)
fn rank(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    if LOCAL_HISTOGRAM {
        for (var k = local; k < HISTOGRAM_SLOTS; k += 256u) {
            atomicStore(&local_histogram[k], 0u);
        }
        workgroupBarrier();
    }
    let base = (workgroup.x + workgroup.y * groups.x) * (256u * RANK_SLOTS_PER_THREAD) + local;
    for (var step = 0u; step < RANK_SLOTS_PER_THREAD; step += 1u) {
        let slot = base + step * 256u;
        if slot <= params.table_mask {
            let entry = atomicLoad(&table[slot]);
            if entry != 0u {
                let position = lower_bound(ordered(candidate_bits(entry - 1u)));
                if LOCAL_HISTOGRAM {
                    atomicAdd(&local_histogram[position], 1u);
                } else {
                    atomicAdd(&histogram[position], 1u);
                }
            }
        }
    }
    if LOCAL_HISTOGRAM {
        workgroupBarrier();
        for (var k = local; k <= params.hull_count; k += 256u) {
            let value = atomicLoad(&local_histogram[k]);
            if value != 0u {
                atomicAdd(&histogram[k], value);
            }
        }
    }
}

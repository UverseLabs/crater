// Exact prepared all-vertex within-two-hop source-ID sets, center excluded.
// Required dispatch sequence (separate compute passes in this order):
// init_status, count, heavy_count, scan_blocks, scan_block_totals,
// add_block_offsets, finalize_status, fill, heavy_fill. The heavy passes are
// skipped when the host selected no heavy rows. Host invariants are enforced
// by gpu_neighborhood.rs.
//
// adjacency_offsets holds N+1 CSR offsets, then ceil(N/32) heavy-row flag
// words, then the heavy row IDs. A heavy row is one whose heap merge provably
// cannot exceed max_merge_steps (the host checks the heap's worst-case step
// count), so building it with the bitmap below changes neither its output nor
// any work-limit outcome.

struct Params {
    vertex_count: u32,
    adjacency_entries: u32,
    output_capacity: u32,
    max_merge_steps: u32,
}

override use_local_heap: bool = false;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> adjacency_offsets: array<u32>;
@group(0) @binding(2) var<storage, read> adjacency_ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> heap: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> counts: array<u32>;
@group(0) @binding(5) var<storage, read_write> output_offsets: array<u32>;
@group(0) @binding(6) var<storage, read_write> block_prefix: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> output_ids: array<u32>;
@group(0) @binding(8) var<storage, read_write> status: array<atomic<u32>>;

// Status words: flags, first_bad_center, required_lo, required_hi,
// total_lo, total_hi, valid, reserved.
const FLAG_WORK_LIMIT: u32 = 1u;
const FLAG_INVALID: u32 = 2u;
const FLAG_OUTPUT_QUOTA: u32 = 4u;
const INVALID_ID: u32 = 0xffffffffu;
const HARD_MAX_VERTICES: u32 = 4000000u;
// The requested budget is rejected, not silently capped, above this ceiling.
// This bounds algorithmic work, not wall-clock execution on every device.
const HARD_MAX_MERGE_STEPS: u32 = 262144u;

var<workgroup> scan_values: array<vec2<u32>, 64>;

// Optional merge scratch. The host replaces this block (between the marker
// lines, inclusive) with a binding-9 scratch store when the option is on, so
// the default module keeps its eight storage bindings. `count` then retains
// up to MERGE_SCRATCH merged IDs per center and `fill` copies them instead of
// merging again; larger rows still merge again in `fill`.
// MERGE_SCRATCH_BEGIN
const MERGE_SCRATCH: u32 = 0u;
fn scratch_store(index: u32, id: u32) {}
fn scratch_load(index: u32) -> u32 { return 0u; }
// MERGE_SCRATCH_END

fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let low = a.x + b.x;
    let carry = select(0u, 1u, low < a.x);
    return vec2<u32>(low, a.y + b.y + carry);
}

fn spend(remaining: ptr<function, u32>) -> bool {
    if (*remaining == 0u) {
        return false;
    }
    *remaining = *remaining - 1u;
    return true;
}

fn heap_less(a: vec2<u32>, b: vec2<u32>) -> bool {
    let a_id = adjacency_ids[a.x];
    let b_id = adjacency_ids[b.x];
    return a_id < b_id || (a_id == b_id && a.x < b.x);
}

fn fail(center: u32, flag: u32) {
    atomicOr(&status[0], flag);
    atomicMin(&status[1], center);
    atomicStore(&status[6], 0u);
}

struct MergeResult {
    count: u32,
    failure: u32,
}

// A heap entry is the unconsumed [cursor, end) of one sorted CSR row.
// Every loop either consumes a budget unit or has logarithmic/fixed bounds.
// The heap slice for center c starts at adjacency_offsets[c] + c and has
// degree(c)+1 slots; these slices exactly partition E+N slots.
fn merge_row_global(center: u32, emit: bool) -> MergeResult {
    let own_start = adjacency_offsets[center];
    let own_end = adjacency_offsets[center + 1u];
    let degree = own_end - own_start;
    let list_count = degree + 1u;
    let base = own_start + center;
    var remaining = params.max_merge_steps;
    var heap_length = 0u;
    var result_count = 0u;
    var previous = INVALID_ID;

    // Bound even list initialization before traversing a high-valence row.
    if (list_count > remaining) {
        return MergeResult(0u, FLAG_WORK_LIMIT);
    }

    for (var list = 0u; list < list_count; list += 1u) {
        if (!spend(&remaining)) {
            return MergeResult(result_count, FLAG_WORK_LIMIT);
        }
        var source = center;
        if (list != 0u) {
            source = adjacency_ids[own_start + list - 1u];
        }
        let first = adjacency_offsets[source];
        let end = adjacency_offsets[source + 1u];
        if (first == end) {
            continue;
        }
        var child = heap_length;
        heap[base + child] = vec2<u32>(first, end);
        heap_length += 1u;
        loop {
            if (child == 0u) {
                break;
            }
            if (!spend(&remaining)) {
                return MergeResult(result_count, FLAG_WORK_LIMIT);
            }
            let parent = (child - 1u) / 2u;
            let child_value = heap[base + child];
            let parent_value = heap[base + parent];
            if (!heap_less(child_value, parent_value)) {
                break;
            }
            heap[base + child] = parent_value;
            heap[base + parent] = child_value;
            child = parent;
        }
    }

    loop {
        if (heap_length == 0u) {
            break;
        }
        if (!spend(&remaining)) {
            return MergeResult(result_count, FLAG_WORK_LIMIT);
        }
        var root = heap[base];
        let id = adjacency_ids[root.x];
        if (id != center && id != previous) {
            if (emit) {
                let output_start = output_offsets[center];
                // Check before addition; neither overflow nor partial output
                // can be mistaken for a successful result.
                if (output_start > params.output_capacity) {
                    return MergeResult(result_count, FLAG_INVALID);
                }
                if (result_count >= params.output_capacity - output_start) {
                    return MergeResult(result_count, FLAG_INVALID);
                }
                output_ids[output_start + result_count] = id;
            } else if (result_count < MERGE_SCRATCH) {
                scratch_store(center * MERGE_SCRATCH + result_count, id);
            }
            result_count += 1u;
        }
        previous = id;

        root.x += 1u;
        if (root.x < root.y) {
            heap[base] = root;
        } else {
            heap_length -= 1u;
            if (heap_length != 0u) {
                heap[base] = heap[base + heap_length];
            }
        }

        var parent = 0u;
        loop {
            let left = parent * 2u + 1u;
            if (left >= heap_length) {
                break;
            }
            if (!spend(&remaining)) {
                return MergeResult(result_count, FLAG_WORK_LIMIT);
            }
            var child = left;
            let right = left + 1u;
            if (right < heap_length) {
                if (heap_less(heap[base + right], heap[base + left])) {
                    child = right;
                }
            }
            let child_value = heap[base + child];
            let parent_value = heap[base + parent];
            if (!heap_less(child_value, parent_value)) {
                break;
            }
            heap[base + child] = parent_value;
            heap[base + parent] = child_value;
            parent = child;
        }
    }
    return MergeResult(result_count, 0u);
}

// Mechanical copy of the global path; only heap address space/indexing differ.
fn merge_row_local(center: u32, emit: bool) -> MergeResult {
    let own_start = adjacency_offsets[center];
    let own_end = adjacency_offsets[center + 1u];
    let degree = own_end - own_start;
    let list_count = degree + 1u;
    var local_heap: array<vec2<u32>, 16>;
    var remaining = params.max_merge_steps;
    var heap_length = 0u;
    var result_count = 0u;
    var previous = INVALID_ID;

    // Bound even list initialization before traversing a high-valence row.
    if (list_count > remaining) {
        return MergeResult(0u, FLAG_WORK_LIMIT);
    }

    for (var list = 0u; list < list_count; list += 1u) {
        if (!spend(&remaining)) {
            return MergeResult(result_count, FLAG_WORK_LIMIT);
        }
        var source = center;
        if (list != 0u) {
            source = adjacency_ids[own_start + list - 1u];
        }
        let first = adjacency_offsets[source];
        let end = adjacency_offsets[source + 1u];
        if (first == end) {
            continue;
        }
        var child = heap_length;
        local_heap[child] = vec2<u32>(first, end);
        heap_length += 1u;
        loop {
            if (child == 0u) {
                break;
            }
            if (!spend(&remaining)) {
                return MergeResult(result_count, FLAG_WORK_LIMIT);
            }
            let parent = (child - 1u) / 2u;
            let child_value = local_heap[child];
            let parent_value = local_heap[parent];
            if (!heap_less(child_value, parent_value)) {
                break;
            }
            local_heap[child] = parent_value;
            local_heap[parent] = child_value;
            child = parent;
        }
    }

    loop {
        if (heap_length == 0u) {
            break;
        }
        if (!spend(&remaining)) {
            return MergeResult(result_count, FLAG_WORK_LIMIT);
        }
        var root = local_heap[0];
        let id = adjacency_ids[root.x];
        if (id != center && id != previous) {
            if (emit) {
                let output_start = output_offsets[center];
                // Check before addition; neither overflow nor partial output
                // can be mistaken for a successful result.
                if (output_start > params.output_capacity) {
                    return MergeResult(result_count, FLAG_INVALID);
                }
                if (result_count >= params.output_capacity - output_start) {
                    return MergeResult(result_count, FLAG_INVALID);
                }
                output_ids[output_start + result_count] = id;
            } else if (result_count < MERGE_SCRATCH) {
                scratch_store(center * MERGE_SCRATCH + result_count, id);
            }
            result_count += 1u;
        }
        previous = id;

        root.x += 1u;
        if (root.x < root.y) {
            local_heap[0] = root;
        } else {
            heap_length -= 1u;
            if (heap_length != 0u) {
                local_heap[0] = local_heap[heap_length];
            }
        }

        var parent = 0u;
        loop {
            let left = parent * 2u + 1u;
            if (left >= heap_length) {
                break;
            }
            if (!spend(&remaining)) {
                return MergeResult(result_count, FLAG_WORK_LIMIT);
            }
            var child = left;
            let right = left + 1u;
            if (right < heap_length) {
                if (heap_less(local_heap[right], local_heap[left])) {
                    child = right;
                }
            }
            let child_value = local_heap[child];
            let parent_value = local_heap[parent];
            if (!heap_less(child_value, parent_value)) {
                break;
            }
            local_heap[child] = parent_value;
            local_heap[parent] = child_value;
            parent = child;
        }
    }
    return MergeResult(result_count, 0u);
}

// Only low-valence rows use function-address-space scratch. Both paths retain
// exactly the same heap comparisons, cursor order, and budget charges.
// The global heap remains available without a fixed valence truncation.
fn is_heavy(center: u32) -> bool {
    let word = adjacency_offsets[params.vertex_count + 1u + center / 32u];
    return ((word >> (center % 32u)) & 1u) != 0u;
}

fn merge_row(center: u32, emit: bool) -> MergeResult {
    let degree = adjacency_offsets[center + 1u] - adjacency_offsets[center];
    if (use_local_heap && degree + 1u <= 16u) {
        return merge_row_local(center, emit);
    }
    return merge_row_global(center, emit);
}

@compute @workgroup_size(64)
fn init_status(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if (invocation.x != 0u) {
        return;
    }
    for (var word = 0u; word < 8u; word += 1u) {
        atomicStore(&status[word], 0u);
    }
    atomicStore(&status[1], INVALID_ID);
    if (params.vertex_count > HARD_MAX_VERTICES
        || params.max_merge_steps > HARD_MAX_MERGE_STEPS
        || params.adjacency_entries > INVALID_ID - params.vertex_count) {
        fail(0u, FLAG_INVALID);
    }
}

@compute @workgroup_size(64)
fn count(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let center = invocation.x;
    if (center >= params.vertex_count) {
        return;
    }
    counts[center] = 0u;
    if ((atomicLoad(&status[0]) & FLAG_INVALID) != 0u) {
        return;
    }
    if (is_heavy(center)) {
        return;
    }
    let result = merge_row(center, false);
    if (result.failure != 0u) {
        fail(center, result.failure);
        return;
    }
    counts[center] = result.count;
}

@compute @workgroup_size(64)
fn scan_blocks(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let center = group.x * 64u + local.x;
    var row_count = 0u;
    if (center < params.vertex_count) {
        row_count = counts[center];
    }
    scan_values[local.x] = vec2<u32>(row_count, 0u);
    workgroupBarrier();
    for (var stride = 1u; stride < 64u; stride *= 2u) {
        var value = scan_values[local.x];
        if (local.x >= stride) {
            value = add64(value, scan_values[local.x - stride]);
        }
        // All lanes, including padding, read the old level before any writes.
        workgroupBarrier();
        scan_values[local.x] = value;
        workgroupBarrier();
    }
    if (center < params.vertex_count) {
        // Each row has <=N-1 entries and N<=4M. A 64-row local prefix
        // therefore fits u32 even when the full output requires 64 bits.
        output_offsets[center] = scan_values[local.x].x - row_count;
    }
    if (local.x == 63u) {
        block_prefix[group.x] = scan_values[63];
    }
}

// One workgroup scans the block totals 64 at a time. The 64-bit sums are
// exact, so the exclusive prefixes equal the former serial loop's.
@compute @workgroup_size(64)
fn scan_block_totals(@builtin(local_invocation_id) local: vec3<u32>) {
    let blocks = max(1u, (params.vertex_count + 63u) / 64u);
    var running = vec2<u32>(0u, 0u);
    // Host and shader N limit bound this loop to ceil(62500 / 64) chunks.
    for (var chunk = 0u; chunk < blocks; chunk += 64u) {
        let block = chunk + local.x;
        var own = vec2<u32>(0u, 0u);
        if (block < blocks) {
            own = block_prefix[block];
        }
        scan_values[local.x] = own;
        workgroupBarrier();
        for (var stride = 1u; stride < 64u; stride *= 2u) {
            var value = scan_values[local.x];
            if (local.x >= stride) {
                value = add64(value, scan_values[local.x - stride]);
            }
            workgroupBarrier();
            scan_values[local.x] = value;
            workgroupBarrier();
        }
        var before = vec2<u32>(0u, 0u);
        if (local.x > 0u) {
            before = scan_values[local.x - 1u];
        }
        if (block < blocks) {
            block_prefix[block] = add64(running, before);
        }
        // Every lane reads the same chunk total before the next chunk writes.
        running = add64(running, scan_values[63]);
        workgroupBarrier();
    }
    if (local.x == 0u) {
        atomicStore(&status[4], running.x);
        atomicStore(&status[5], running.y);
        output_offsets[params.vertex_count] = running.x;
    }
}

@compute @workgroup_size(64)
fn add_block_offsets(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let center = invocation.x;
    if (center >= params.vertex_count) {
        return;
    }
    let prefix = add64(block_prefix[center / 64u], vec2<u32>(output_offsets[center], 0u));
    output_offsets[center] = prefix.x;
    // A failed count does not describe the complete output. Preserve its
    // first failing center and do not report a quota against partial counts.
    if ((atomicLoad(&status[0]) & (FLAG_WORK_LIMIT | FLAG_INVALID)) != 0u) {
        return;
    }
    let end = add64(prefix, vec2<u32>(counts[center], 0u));
    if (end.y != 0u || end.x > params.output_capacity) {
        fail(center, FLAG_OUTPUT_QUOTA);
    }
}

// Separate dispatch is required: there is no global workgroup barrier inside
// add_block_offsets. It resolves the exact first failing prefix without racing
// other centers' atomicMin updates, and only then permits fill.
@compute @workgroup_size(64)
fn finalize_status(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if (invocation.x != 0u) {
        return;
    }
    let flags = atomicLoad(&status[0]);
    if (flags == 0u) {
        atomicStore(&status[6], 1u);
        return;
    }
    atomicStore(&status[6], 0u);
    if ((flags & (FLAG_WORK_LIMIT | FLAG_INVALID)) != 0u) {
        return;
    }
    let center = atomicLoad(&status[1]);
    if (center >= params.vertex_count) {
        fail(0u, FLAG_INVALID);
        return;
    }
    let block = block_prefix[center / 64u];
    let low = output_offsets[center];
    // The stored local prefix was <2^32. Recover its carry into the saved
    // block high word after add_block_offsets retained only the global low.
    let high = block.y + select(0u, 1u, low < block.x);
    let required = add64(vec2<u32>(low, high), vec2<u32>(counts[center], 0u));
    atomicStore(&status[2], required.x);
    atomicStore(&status[3], required.y);
}

@compute @workgroup_size(64)
fn fill(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let center = invocation.x;
    if (center >= params.vertex_count || atomicLoad(&status[6]) == 0u) {
        return;
    }
    if (is_heavy(center)) {
        return;
    }
    let row = counts[center];
    if (MERGE_SCRATCH != 0u && row <= MERGE_SCRATCH) {
        // Same capacity checks the emitting merge performs before each write.
        let output_start = output_offsets[center];
        if (row != 0u
            && (output_start > params.output_capacity
                || row > params.output_capacity - output_start)) {
            fail(center, FLAG_INVALID);
            return;
        }
        for (var i = 0u; i < row; i += 1u) {
            output_ids[output_start + i] = scratch_load(center * MERGE_SCRATCH + i);
        }
        return;
    }
    let result = merge_row(center, true);
    if (result.failure != 0u) {
        fail(center, result.failure);
        return;
    }
    if (result.count != counts[center]) {
        fail(center, FLAG_INVALID);
    }
}

// Heavy rows: one 64-lane workgroup per row marks every candidate ID in a
// workgroup bitmap window and reads the set bits back in ID order, which is
// exactly the sorted unique union the heap merge emits. Windows of
// HEAVY_BITS IDs cover the candidate range [min, max].
const HEAVY_WORDS: u32 = 2048u;
const HEAVY_BITS: u32 = 65536u;
var<workgroup> heavy_bits: array<atomic<u32>, 2048>;
var<workgroup> heavy_min: atomic<u32>;
var<workgroup> heavy_max: atomic<u32>;
var<workgroup> heavy_total: atomic<u32>;
// Uniform broadcast: (center, list count, low ID, windows).
var<workgroup> heavy_row: vec4<u32>;
// Uniform broadcast: (proceed, output start, row count, unused).
var<workgroup> heavy_gate: vec4<u32>;
var<workgroup> heavy_prefix: array<u32, 64>;

fn list_bounds(center: u32, list: u32) -> vec2<u32> {
    var source = center;
    if (list != 0u) {
        source = adjacency_ids[adjacency_offsets[center] + list - 1u];
    }
    return vec2<u32>(adjacency_offsets[source], adjacency_offsets[source + 1u]);
}

// Lane 0 publishes the row and its candidate ID range; all lanes return it.
fn heavy_setup(group: u32, lane: u32) -> vec4<u32> {
    if (lane == 0u) {
        let words = (params.vertex_count + 31u) / 32u;
        let center = adjacency_offsets[params.vertex_count + 1u + words + group];
        let k = adjacency_offsets[center + 1u] - adjacency_offsets[center] + 1u;
        heavy_row = vec4<u32>(center, k, 0u, 0u);
        atomicStore(&heavy_min, INVALID_ID);
        atomicStore(&heavy_max, 0u);
    }
    let row = workgroupUniformLoad(&heavy_row);
    // Lists are sorted: their first and last entries bound every candidate.
    for (var list = lane; list < row.y; list += 64u) {
        let b = list_bounds(row.x, list);
        if (b.x < b.y) {
            atomicMin(&heavy_min, adjacency_ids[b.x]);
            atomicMax(&heavy_max, adjacency_ids[b.y - 1u]);
        }
    }
    workgroupBarrier();
    if (lane == 0u) {
        let low = atomicLoad(&heavy_min);
        let high = atomicLoad(&heavy_max);
        var windows = 0u;
        if (low <= high) {
            windows = (high - low) / HEAVY_BITS + 1u;
        }
        heavy_row = vec4<u32>(row.x, row.y, low, windows);
    }
    return workgroupUniformLoad(&heavy_row);
}

fn heavy_mark(id: u32, low: u32) {
    if (id >= low && id - low < HEAVY_BITS) {
        let offset = id - low;
        atomicOr(&heavy_bits[offset / 32u], 1u << (offset % 32u));
    }
}

// Fill the bitmap with this window's candidates, center excluded.
fn heavy_window(row: vec4<u32>, low: u32, lane: u32) {
    for (var word = lane; word < HEAVY_WORDS; word += 64u) {
        atomicStore(&heavy_bits[word], 0u);
    }
    workgroupBarrier();
    let own = list_bounds(row.x, 0u);
    for (var entry = own.x + lane; entry < own.y; entry += 64u) {
        heavy_mark(adjacency_ids[entry], low);
    }
    for (var list = 1u + lane; list < row.y; list += 64u) {
        let b = list_bounds(row.x, list);
        for (var entry = b.x; entry < b.y; entry += 1u) {
            heavy_mark(adjacency_ids[entry], low);
        }
    }
    workgroupBarrier();
    if (lane == 0u && row.x >= low && row.x - low < HEAVY_BITS) {
        let offset = row.x - low;
        atomicAnd(&heavy_bits[offset / 32u], ~(1u << (offset % 32u)));
    }
    workgroupBarrier();
}

// Set bits in this lane's contiguous 32-word slice of the bitmap.
fn heavy_lane_count(lane: u32) -> u32 {
    var total = 0u;
    for (var word = lane * 32u; word < lane * 32u + 32u; word += 1u) {
        total += countOneBits(atomicLoad(&heavy_bits[word]));
    }
    return total;
}

@compute @workgroup_size(64)
fn heavy_count(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    if (lane == 0u) {
        heavy_gate = vec4<u32>(
            select(1u, 0u, (atomicLoad(&status[0]) & FLAG_INVALID) != 0u), 0u, 0u, 0u);
        atomicStore(&heavy_total, 0u);
    }
    if (workgroupUniformLoad(&heavy_gate).x == 0u) {
        return;
    }
    let row = heavy_setup(group.x, lane);
    for (var window = 0u; window < row.w; window += 1u) {
        heavy_window(row, row.z + window * HEAVY_BITS, lane);
        atomicAdd(&heavy_total, heavy_lane_count(lane));
        workgroupBarrier();
    }
    if (lane == 0u) {
        counts[row.x] = atomicLoad(&heavy_total);
    }
}

@compute @workgroup_size(64)
fn heavy_fill(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = heavy_setup(group.x, lane);
    if (lane == 0u) {
        var proceed = select(0u, 1u, atomicLoad(&status[6]) != 0u);
        let start = output_offsets[row.x];
        let row_count = counts[row.x];
        // Same capacity checks the emitting merge performs before each write.
        if (proceed != 0u && row_count != 0u
            && (start > params.output_capacity
                || row_count > params.output_capacity - start)) {
            fail(row.x, FLAG_INVALID);
            proceed = 0u;
        }
        heavy_gate = vec4<u32>(proceed, start, row_count, 0u);
        atomicStore(&heavy_total, 0u);
    }
    let gate = workgroupUniformLoad(&heavy_gate);
    if (gate.x == 0u) {
        return;
    }
    var written = 0u;
    for (var window = 0u; window < row.w; window += 1u) {
        let low = row.z + window * HEAVY_BITS;
        heavy_window(row, low, lane);
        heavy_prefix[lane] = heavy_lane_count(lane);
        workgroupBarrier();
        var before = 0u;
        var window_total = 0u;
        for (var other = 0u; other < 64u; other += 1u) {
            let value = heavy_prefix[other];
            before += select(0u, value, other < lane);
            window_total += value;
        }
        var position = gate.y + written + before;
        for (var word = lane * 32u; word < lane * 32u + 32u; word += 1u) {
            var bits = atomicLoad(&heavy_bits[word]);
            loop {
                if (bits == 0u) {
                    break;
                }
                let bit = firstTrailingBit(bits);
                if (position - gate.y < gate.z) {
                    output_ids[position] = low + word * 32u + bit;
                }
                position += 1u;
                bits &= bits - 1u;
            }
        }
        written += window_total;
        workgroupBarrier();
    }
    if (lane == 0u && written != gate.z) {
        fail(row.x, FLAG_INVALID);
    }
}

// Fused small-source path: one 256-invocation workgroup runs every stage above
// (init_status, count, scan, add_block_offsets, finalize_status, fill) for a
// source of at most 4096 vertices in ONE dispatch, with storage barriers
// between the stages. It uses the same row merge and status words, so outputs,
// work-limit and quota outcomes are identical; at most 4096 x 4095 IDs keep
// every prefix below 2^32. Heavy rows use the heap merge here, which the host
// selection proves equivalent.
var<workgroup> small_scan: array<u32, 256>;
var<workgroup> small_gate: u32;

@compute @workgroup_size(256)
fn small_all(@builtin(local_invocation_index) lane: u32) {
    let n = params.vertex_count;
    if (lane == 0u) {
        for (var word = 0u; word < 8u; word += 1u) {
            atomicStore(&status[word], 0u);
        }
        atomicStore(&status[1], INVALID_ID);
        if (params.vertex_count > HARD_MAX_VERTICES
            || params.max_merge_steps > HARD_MAX_MERGE_STEPS
            || params.adjacency_entries > INVALID_ID - params.vertex_count) {
            fail(0u, FLAG_INVALID);
        }
    }
    storageBarrier();

    // count
    for (var center = lane; center < n; center += 256u) {
        counts[center] = 0u;
        if ((atomicLoad(&status[0]) & FLAG_INVALID) != 0u) {
            continue;
        }
        let result = merge_row(center, false);
        if (result.failure != 0u) {
            fail(center, result.failure);
            continue;
        }
        counts[center] = result.count;
    }
    storageBarrier();

    // Exclusive prefix of counts, 256 centers per step.
    var running = 0u;
    for (var base = 0u; base < n; base += 256u) {
        let center = base + lane;
        var own = 0u;
        if (center < n) {
            own = counts[center];
        }
        small_scan[lane] = own;
        workgroupBarrier();
        for (var stride = 1u; stride < 256u; stride *= 2u) {
            var value = small_scan[lane];
            if (lane >= stride) {
                value += small_scan[lane - stride];
            }
            workgroupBarrier();
            small_scan[lane] = value;
            workgroupBarrier();
        }
        if (center < n) {
            output_offsets[center] = running + small_scan[lane] - own;
        }
        running += small_scan[255];
        workgroupBarrier();
    }
    if (lane == 0u) {
        atomicStore(&status[4], running);
        atomicStore(&status[5], 0u);
        output_offsets[n] = running;
    }
    storageBarrier();

    // add_block_offsets quota check
    if ((atomicLoad(&status[0]) & (FLAG_WORK_LIMIT | FLAG_INVALID)) == 0u) {
        for (var center = lane; center < n; center += 256u) {
            if (output_offsets[center] + counts[center] > params.output_capacity) {
                fail(center, FLAG_OUTPUT_QUOTA);
            }
        }
    }
    storageBarrier();

    // finalize_status
    if (lane == 0u) {
        let flags = atomicLoad(&status[0]);
        if (flags == 0u) {
            atomicStore(&status[6], 1u);
        } else {
            atomicStore(&status[6], 0u);
            if ((flags & (FLAG_WORK_LIMIT | FLAG_INVALID)) == 0u) {
                let center = atomicLoad(&status[1]);
                if (center >= n) {
                    fail(0u, FLAG_INVALID);
                } else {
                    atomicStore(&status[2], output_offsets[center] + counts[center]);
                    atomicStore(&status[3], 0u);
                }
            }
        }
        small_gate = atomicLoad(&status[6]);
    }
    if (workgroupUniformLoad(&small_gate) == 0u) {
        return;
    }

    // fill
    for (var center = lane; center < n; center += 256u) {
        let result = merge_row(center, true);
        if (result.failure != 0u) {
            fail(center, result.failure);
            continue;
        }
        if (result.count != counts[center]) {
            fail(center, FLAG_INVALID);
        }
    }
}

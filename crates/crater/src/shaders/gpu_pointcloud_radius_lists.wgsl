// Conservative radius candidate rows of every cloud sample (itself
// included): every sample whose f32 squared distance is within the squared
// radius times (1 + 1e-5), a superset of the exact f64 rule, so the caller
// can apply the exact test to the candidates. Pass 1 counts per source
// index; the caller scans the counts into offsets; pass 2 writes each row.
// Rows of sources outside
// [params.first, params.end) are skipped, so large outputs run in chunks
// (offsets are then relative to params.base). Pass 3 (`radius_list_sort`)
// sorts each row (a per-thread sort in global memory cost more than the
// whole search) and packs it into `packed` for the download: a row of two or
// more entries all within 32767 of their source index stores each entry as
// its 16-bit difference to the source, two per word; other rows store one
// entry per word (NEAR_LIMIT, FAR_BIT). In measure mode (MEASURE) the sort
// instead picks each row's smallest format, adding runs of consecutive ids,
// and radius_list_compact packs the rows after a scan of their sizes;
// radius_list_long does the same for rows longer than SORT_CAPACITY.
const LEAF_BIT: u32 = 0x80000000u;

struct PointNode {
    min: vec3<f32>,
    left_or_first: u32,
    max: vec3<f32>,
    right_or_count: u32,
};

struct Params {
    limit: f32,
    first: u32,
    end: u32,
    base: u32,
    // 1: a sample is not its own candidate (exact duplicates still are).
    exclude_self: u32,
    // Squared distances above this (rounded down from the radius past the
    // f32 error) are uncertain: their row gets UNCERTAIN_BIT in its count
    // and the (source, candidate) pair is appended to uncertain_pairs.
    inner_limit: f32,
    // Pass 2 skips the (source, candidate) pairs of rejects[0..reject_count]
    // (sorted), the uncertain pairs the caller found outside the radius.
    reject_count: u32,
    // Pass 3: pack_offsets of the chunk are relative to this word.
    pack_base: u32,
}

const UNCERTAIN_BIT: u32 = 0x80000000u;
// Set in a row's count when a candidate differs from the source index by
// more than NEAR_LIMIT: the row is packed one entry per word.
const FAR_BIT: u32 = 0x40000000u;
const NEAR_LIMIT: i32 = 32767;

@group(0) @binding(0) var<storage, read> ordered_points: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> nodes: array<PointNode>;
@group(0) @binding(2) var<uniform> params: Params;
// Pass 1: counts per source. Pass 2: row offsets per source (n + 1).
@group(0) @binding(3) var<storage, read_write> counts_or_offsets: array<u32>;
@group(0) @binding(4) var<storage, read_write> rows: array<u32>;
@group(0) @binding(5) var<storage, read_write> uncertain_pairs: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> uncertain_count: atomic<u32>;
@group(0) @binding(7) var<storage, read> rejects: array<vec2<u32>>;
@group(0) @binding(8) var<storage, read_write> packed: array<u32>;
// Packed word offsets per source (n + 1); in measure mode first each row's
// word count.
@group(0) @binding(9) var<storage, read_write> pack_offsets: array<u32>;
// The scan passes: pass-1 counts, and (entries, words) totals per block.
@group(0) @binding(10) var<storage, read> scan_counts: array<u32>;
@group(0) @binding(11) var<storage, read_write> block_sums: array<vec2<u32>>;
// radius_list_long: the long-row counts of both classes, then their sources.
@group(0) @binding(12) var<storage, read> long_rows: array<u32>;

fn rejected(source: u32, candidate: u32) -> bool {
    var low = 0u;
    var high = params.reject_count;
    loop {
        if low >= high {
            break;
        }
        let middle = (low + high) / 2u;
        let pair = rejects[middle];
        if pair.x < source || (pair.x == source && pair.y < candidate) {
            low = middle + 1u;
        } else {
            high = middle;
        }
    }
    return low < params.reject_count && all(rejects[low] == vec2<u32>(source, candidate));
}

fn distance_squared_to_bounds(point: vec3<f32>, node: PointNode) -> f32 {
    let below = max(node.min - point, vec3<f32>(0.0));
    let above = max(point - node.max, vec3<f32>(0.0));
    let delta = below + above;
    return dot(delta, delta);
}

fn thread_index(
    workgroup_id: vec3<u32>,
    local: u32,
    workgroups: vec3<u32>,
) -> u32 {
    return (workgroup_id.x + workgroup_id.y * workgroups.x) * 64u + local;
}

@compute @workgroup_size(64)
fn radius_list_counts(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let index = thread_index(workgroup_id, local, workgroups);
    if index >= arrayLength(&ordered_points) {
        return;
    }
    let sample = ordered_points[index];
    let query = sample.xyz;
    let limit = params.limit;
    var count = 0u;
    var uncertain = 0u;
    var far = 0u;
    let source = bitcast<u32>(sample.w);
    var stack: array<u32, 32>;
    stack[0] = 0u;
    var stack_size = 1u;
    loop {
        if stack_size == 0u {
            break;
        }
        stack_size -= 1u;
        let node_index = stack[stack_size];
        let node = nodes[node_index];
        if distance_squared_to_bounds(query, node) > limit {
            continue;
        }
        if (node.right_or_count & LEAF_BIT) != 0u {
            let first = node.left_or_first;
            let end = first + (node.right_or_count & ~LEAF_BIT);
            for (var i = first; i < end; i += 1u) {
                let delta = query - ordered_points[i].xyz;
                let squared = dot(delta, delta);
                if squared <= limit && (params.exclude_self == 0u || i != index) {
                    count += 1u;
                    let difference = bitcast<i32>(bitcast<u32>(ordered_points[i].w) - source);
                    if difference > NEAR_LIMIT || difference < -NEAR_LIMIT {
                        far = FAR_BIT;
                    }
                    if squared > params.inner_limit {
                        uncertain = UNCERTAIN_BIT;
                        let slot = atomicAdd(&uncertain_count, 1u);
                        if slot < arrayLength(&uncertain_pairs) {
                            uncertain_pairs[slot] =
                                vec2<u32>(source, bitcast<u32>(ordered_points[i].w));
                        }
                    }
                }
            }
            continue;
        }
        stack[stack_size] = node.right_or_count;
        stack[stack_size + 1u] = node_index + 1u;
        stack_size += 2u;
    }
    counts_or_offsets[source] = count | uncertain | far;
}

@compute @workgroup_size(64)
fn radius_list_fill(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let index = thread_index(workgroup_id, local, workgroups);
    if index >= arrayLength(&ordered_points) {
        return;
    }
    let sample = ordered_points[index];
    let source = bitcast<u32>(sample.w);
    if source < params.first || source >= params.end {
        return;
    }
    let begin = counts_or_offsets[source] - params.base;
    let row_end = counts_or_offsets[source + 1u] - params.base;
    // A listed long row: radius_list_fill_long fills it, starting from the
    // tree index this thread leaves in the row's first slot.
    let length = row_end - begin;
    if length > SORT_CAPACITY && length <= FILL_LONG_LIMIT {
        rows[begin] = index;
        return;
    }
    let query = sample.xyz;
    let limit = params.limit;
    var cursor = begin;
    var stack: array<u32, 32>;
    stack[0] = 0u;
    var stack_size = 1u;
    loop {
        if stack_size == 0u {
            break;
        }
        stack_size -= 1u;
        let node_index = stack[stack_size];
        let node = nodes[node_index];
        if distance_squared_to_bounds(query, node) > limit {
            continue;
        }
        if (node.right_or_count & LEAF_BIT) != 0u {
            let first = node.left_or_first;
            let end = first + (node.right_or_count & ~LEAF_BIT);
            for (var i = first; i < end; i += 1u) {
                let candidate = ordered_points[i];
                let delta = query - candidate.xyz;
                let squared = dot(delta, delta);
                if squared <= limit && cursor < row_end
                    && (params.exclude_self == 0u || i != index)
                    && !(squared > params.inner_limit && params.reject_count != 0u
                        && rejected(source, bitcast<u32>(candidate.w))) {
                    rows[cursor] = bitcast<u32>(candidate.w);
                    cursor += 1u;
                }
            }
            continue;
        }
        stack[stack_size] = node.right_or_count;
        stack[stack_size + 1u] = node_index + 1u;
        stack_size += 2u;
    }
}

// radius_list_fill leaves the rows of more than SORT_CAPACITY and at most
// FILL_LONG_LIMIT entries (exactly the rows of long_rows; 0: none) to
// radius_list_fill_long, one workgroup per row instead of one thread.
override FILL_LONG_LIMIT: u32 = 0u;
const FILL_GROUP: u32 = 64u;
const FILL_FRONTIER: u32 = 256u;
var<workgroup> fill_frontier: array<u32, 256>;
var<workgroup> fill_pending: vec2<u32>;
var<workgroup> fill_cursor: atomic<u32>;

// The entries of one leaf in radius_list_fill's rule (the source's own entry
// compared by id, which is unique), appended in any order.
fn fill_long_leaf(node: PointNode, query: vec3<f32>, source: u32, begin: u32, length: u32) {
    let first = node.left_or_first;
    let end = first + (node.right_or_count & ~LEAF_BIT);
    for (var i = first; i < end; i += 1u) {
        let candidate = ordered_points[i];
        let delta = query - candidate.xyz;
        let squared = dot(delta, delta);
        let id = bitcast<u32>(candidate.w);
        if squared <= params.limit
            && (params.exclude_self == 0u || id != source)
            && !(squared > params.inner_limit && params.reject_count != 0u
                && rejected(source, id)) {
            let slot = atomicAdd(&fill_cursor, 1u);
            if slot < length {
                rows[begin + slot] = id;
            }
        }
    }
}

// Fills the rows of long_rows (both classes), one workgroup each: thread 0
// expands the tree nodes within the radius breadth first (filling the leaves
// it meets) until FILL_GROUP nodes are pending, then the threads walk the
// pending subtrees. A pole row of thousands of entries no longer holds one
// thread for its whole walk. Entries land in any order; radius_list_long
// sorts every listed row next.
@compute @workgroup_size(64)
fn radius_list_fill_long(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let slot = workgroup_id.x + workgroup_id.y * workgroups.x;
    var source = 0u;
    var begin = 0u;
    var length = 0u;
    if slot < long_rows[0] + long_rows[1] {
        source = long_rows[2u + slot];
        begin = counts_or_offsets[source] - params.base;
        length = counts_or_offsets[source + 1u] - params.base - begin;
    }
    var index = 0u;
    if length > 0u {
        index = rows[begin];
    }
    if local == 0u {
        atomicStore(&fill_cursor, 0u);
    }
    workgroupBarrier();
    let query = ordered_points[index].xyz;
    if local == 0u {
        var head = 0u;
        var tail = 0u;
        if length > 0u {
            fill_frontier[0] = 0u;
            tail = 1u;
        }
        loop {
            if head >= tail || tail - head >= FILL_GROUP || tail + 2u > FILL_FRONTIER {
                break;
            }
            let node_index = fill_frontier[head];
            head += 1u;
            let node = nodes[node_index];
            if distance_squared_to_bounds(query, node) > params.limit {
                continue;
            }
            if (node.right_or_count & LEAF_BIT) != 0u {
                fill_long_leaf(node, query, source, begin, length);
                continue;
            }
            fill_frontier[tail] = node_index + 1u;
            fill_frontier[tail + 1u] = node.right_or_count;
            tail += 2u;
        }
        fill_pending = vec2<u32>(head, tail);
    }
    workgroupBarrier();
    let pending = fill_pending;
    for (var item = pending.x + local; item < pending.y; item += FILL_GROUP) {
        var stack: array<u32, 32>;
        stack[0] = fill_frontier[item];
        var stack_size = 1u;
        loop {
            if stack_size == 0u {
                break;
            }
            stack_size -= 1u;
            let node_index = stack[stack_size];
            let node = nodes[node_index];
            if distance_squared_to_bounds(query, node) > params.limit {
                continue;
            }
            if (node.right_or_count & LEAF_BIT) != 0u {
                fill_long_leaf(node, query, source, begin, length);
                continue;
            }
            stack[stack_size] = node.right_or_count;
            stack[stack_size + 1u] = node_index + 1u;
            stack_size += 2u;
        }
    }
}

// Sorts each filled row of sources [params.first, params.end) by source
// index: one workgroup per row, a bitonic sort of SORT_CAPACITY keys in
// workgroup memory with constant loop bounds, so every barrier is in uniform
// control flow for every backend (FXC rejects data-dependent bounds). Rows
// longer than SORT_CAPACITY stay unsorted (the caller sorts those). Then
// packs the row; a packed row of half as many words as entries (rounded up)
// is near, any other one entry per word.
const SORT_CAPACITY: u32 = 256u;
var<workgroup> sort_keys: array<u32, 256>;

@compute @workgroup_size(64)
fn radius_list_sort(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let source = params.first + workgroup_id.x + workgroup_id.y * workgroups.x;
    var begin = 0u;
    var length = 0u;
    if source < params.end {
        begin = counts_or_offsets[source] - params.base;
        length = counts_or_offsets[source + 1u] - params.base - begin;
    }
    let sorting = length > 1u && length <= SORT_CAPACITY;
    // Only the row's power-of-two size `width` is sorted: a bitonic sort of
    // its own, padded with the largest key. The stages beyond it only meet
    // the barriers, which stay in uniform control flow.
    var width = 0u;
    if sorting {
        width = max(2u, 1u << (32u - countLeadingZeros(length - 1u)));
    }
    for (var i = local; i < width; i += 64u) {
        var key = 0xffffffffu;
        if i < length {
            key = rows[begin + i];
        }
        sort_keys[i] = key;
    }
    workgroupBarrier();
    for (var k = 2u; k <= SORT_CAPACITY; k = k * 2u) {
        for (var j = k / 2u; j > 0u; j = j / 2u) {
            if k <= width {
                for (var i = local; i < width; i += 64u) {
                    let other = i ^ j;
                    if other > i {
                        let a = sort_keys[i];
                        let b = sort_keys[other];
                        let ascending = (i & k) == 0u;
                        if (a > b) == ascending {
                            sort_keys[i] = b;
                            sort_keys[other] = a;
                        }
                    }
                }
            }
            workgroupBarrier();
        }
    }
    if MEASURE {
        measure_row(source, begin, length, sorting, local);
        return;
    }
    if source >= params.end {
        return;
    }
    let word_begin = pack_offsets[source] - params.pack_base;
    let words = pack_offsets[source + 1u] - params.pack_base - word_begin;
    pack_row(source, begin, length, sorting, word_begin, words, local);
}

// Packs a row of `words` words at packed[word_begin]: near (two 16-bit
// source differences per word) unless it has one word per entry.
fn pack_row(
    source: u32,
    begin: u32,
    length: u32,
    sorting: bool,
    word_begin: u32,
    words: u32,
    local: u32,
) {
    let near = words != length;
    for (var w = local; w < words; w += 64u) {
        var word: u32;
        if near {
            let low = 2u * w;
            word = (row_key(sorting, begin, low) - source) & 0xffffu;
            if low + 1u < length {
                word |= (row_key(sorting, begin, low + 1u) - source) << 16u;
            }
        } else {
            word = row_key(sorting, begin, w);
        }
        packed[word_begin + w] = word;
    }
}

// Measure mode: a sorted near row whose consecutive ids form fewer runs than
// its near word count is stored as runs, one word per run (the 16-bit
// difference of its first id to the source, its length in the high half).
// Sorted rows are written back to `rows` in their format, and each row's
// word count to pack_offsets[source]; rows longer than SORT_CAPACITY stay
// as filled. Call from uniform control flow.
override MEASURE: bool = false;
var<workgroup> run_starts: array<u32, 256>;
var<workgroup> run_shared: array<u32, 64>;

fn measure_row(source: u32, begin: u32, length: u32, sorting: bool, local: u32) {
    // Run starts among this thread's four consecutive sorted entries.
    var flags = 0u;
    var mine = 0u;
    for (var k = 0u; k < 4u; k += 1u) {
        let i = local * 4u + k;
        if sorting && i < length && (i == 0u || sort_keys[i] != sort_keys[i - 1u] + 1u) {
            flags |= 1u << k;
            mine += 1u;
        }
    }
    run_shared[local] = mine;
    workgroupBarrier();
    for (var offset = 1u; offset < 64u; offset = offset * 2u) {
        var add = 0u;
        if local >= offset {
            add = run_shared[local - offset];
        }
        workgroupBarrier();
        run_shared[local] += add;
        workgroupBarrier();
    }
    let runs = run_shared[63u];
    var token = run_shared[local] - mine;
    for (var k = 0u; k < 4u; k += 1u) {
        if (flags & (1u << k)) != 0u {
            run_starts[token] = local * 4u + k;
            token += 1u;
        }
    }
    workgroupBarrier();
    if source >= params.end {
        return;
    }
    let sizes = row_sizes(source);
    let near = sizes.y != sizes.x;
    let use_runs = sorting && near && runs < sizes.y;
    var words = sizes.y;
    if use_runs {
        words = runs;
    }
    if local == 0u {
        pack_offsets[source] = words;
    }
    if !sorting {
        return;
    }
    for (var w = local; w < words; w += 64u) {
        var word: u32;
        if use_runs {
            let start = run_starts[w];
            var end = length;
            if w + 1u < runs {
                end = run_starts[w + 1u];
            }
            word = ((sort_keys[start] - source) & 0xffffu) | ((end - start) << 16u);
        } else if near {
            let low = 2u * w;
            word = (sort_keys[low] - source) & 0xffffu;
            if low + 1u < length {
                word |= (sort_keys[low + 1u] - source) << 16u;
            }
        } else {
            word = sort_keys[w];
        }
        rows[begin + w] = word;
    }
}

// After measure mode and the scan of the word counts: copies each row's
// words to `packed`, packing the rows measure mode left as filled.
@compute @workgroup_size(64)
fn radius_list_compact(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let source = params.first + workgroup_id.x + workgroup_id.y * workgroups.x;
    if source >= params.end {
        return;
    }
    let begin = counts_or_offsets[source] - params.base;
    let length = counts_or_offsets[source + 1u] - params.base - begin;
    let word_begin = pack_offsets[source] - params.pack_base;
    let words = pack_offsets[source + 1u] - params.pack_base - word_begin;
    if length > LONG_CAPACITY {
        pack_row(source, begin, length, false, word_begin, words, local);
        return;
    }
    for (var w = local; w < words; w += 64u) {
        packed[word_begin + w] = rows[begin + w];
    }
}

// Measure mode for the rows longer than SORT_CAPACITY and at most
// LONG_CAPACITY (a power of two that fits the device's workgroup storage):
// one workgroup of 256 per row listed in long_rows, the same bitonic sort
// and formats as radius_list_sort's measure mode. A run ends where the
// sorted ids stop being consecutive, found by binary search. Runs after
// radius_list_sort's measure mode, overwriting its word counts.
// long_rows holds two classes: [count of class 0, count of class 1, class-0
// sources, class-1 sources]. LONG_CLASS selects the class; class 0 holds
// the rows that fit a smaller LONG_CAPACITY, so more workgroups fit an SM.
override LONG_CAPACITY: u32 = 2048u;
override LONG_CLASS: u32 = 1u;
var<workgroup> long_keys: array<u32, LONG_CAPACITY>;

@compute @workgroup_size(256)
fn radius_list_long(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let slot = workgroup_id.x + workgroup_id.y * workgroups.x;
    var source = 0u;
    var begin = 0u;
    var length = 0u;
    var class_first = 2u;
    if LONG_CLASS == 1u {
        class_first += long_rows[0];
    }
    if slot < long_rows[LONG_CLASS] {
        source = long_rows[class_first + slot];
        begin = counts_or_offsets[source];
        length = counts_or_offsets[source + 1u] - begin;
    }
    let sorting = length > SORT_CAPACITY && length <= LONG_CAPACITY;
    var width = 0u;
    if sorting {
        width = 1u << (32u - countLeadingZeros(length - 1u));
    }
    for (var i = local; i < width; i += 256u) {
        var key = 0xffffffffu;
        if i < length {
            key = rows[begin + i];
        }
        long_keys[i] = key;
    }
    workgroupBarrier();
    for (var k = 2u; k <= LONG_CAPACITY; k = k * 2u) {
        for (var j = k / 2u; j > 0u; j = j / 2u) {
            if k <= width {
                for (var i = local; i < width; i += 256u) {
                    let other = i ^ j;
                    if other > i {
                        let a = long_keys[i];
                        let b = long_keys[other];
                        let ascending = (i & k) == 0u;
                        if (a > b) == ascending {
                            long_keys[i] = b;
                            long_keys[other] = a;
                        }
                    }
                }
            }
            workgroupBarrier();
        }
    }
    // Run starts among this thread's consecutive entries.
    let per = LONG_CAPACITY / 256u;
    var mine = 0u;
    for (var k = 0u; k < per; k += 1u) {
        let i = local * per + k;
        if sorting && i < length && (i == 0u || long_keys[i] != long_keys[i - 1u] + 1u) {
            mine += 1u;
        }
    }
    var token = workgroup_exclusive(local, vec2<u32>(mine, 0u)).x;
    let runs = scan_shared[255u].x;
    if !sorting {
        return;
    }
    let sizes = row_sizes(source);
    let near = sizes.y != sizes.x;
    let use_runs = near && runs < sizes.y;
    var words = sizes.y;
    if use_runs {
        words = runs;
    }
    if local == 0u {
        pack_offsets[source] = words;
    }
    if use_runs {
        for (var k = 0u; k < per; k += 1u) {
            let i = local * per + k;
            if i < length && (i == 0u || long_keys[i] != long_keys[i - 1u] + 1u) {
                // The run is [i, end): the largest end with consecutive ids.
                var low = i + 1u;
                var high = length;
                loop {
                    if low >= high {
                        break;
                    }
                    let middle = (low + high + 1u) / 2u;
                    if long_keys[middle - 1u] - long_keys[i] == middle - 1u - i {
                        low = middle;
                    } else {
                        high = middle - 1u;
                    }
                }
                rows[begin + token] = ((long_keys[i] - source) & 0xffffu) | ((low - i) << 16u);
                token += 1u;
            }
        }
        return;
    }
    for (var w = local; w < words; w += 256u) {
        var word: u32;
        if near {
            word = (long_keys[2u * w] - source) & 0xffffu;
            if 2u * w + 1u < length {
                word |= (long_keys[2u * w + 1u] - source) << 16u;
            }
        } else {
            word = long_keys[w];
        }
        rows[begin + w] = word;
    }
}

fn row_key(sorting: bool, begin: u32, i: u32) -> u32 {
    if sorting {
        return sort_keys[i];
    }
    return rows[begin + i];
}

// Row offsets on the GPU: an exclusive scan of every row's (entries, packed
// words) from the pass-1 counts less the rejected pairs, the same values the
// caller derives. radius_scan_local scans blocks of SCAN_BLOCK rows,
// radius_scan_blocks scans the block totals (one workgroup, SCAN_CHUNKS
// chunks of SCAN_BLOCK totals) and radius_scan_add adds them back. Loop
// bounds are constants (FXC). With SCAN_WORDS the passes scan the measured
// word counts in pack_offsets instead, in place, and leave the row offsets.
const SCAN_BLOCK: u32 = 1024u;
override SCAN_CHUNKS: u32 = 1u;
override SCAN_WORDS: bool = false;
var<workgroup> scan_shared: array<vec2<u32>, 256>;

// First reject index whose source is at least `source`.
fn first_reject(source: u32) -> u32 {
    var low = 0u;
    var high = params.reject_count;
    loop {
        if low >= high {
            break;
        }
        let middle = (low + high) / 2u;
        if rejects[middle].x < source {
            low = middle + 1u;
        } else {
            high = middle;
        }
    }
    return low;
}

fn row_sizes(source: u32) -> vec2<u32> {
    var count = scan_counts[source];
    if params.reject_count != 0u {
        count -= first_reject(source + 1u) - first_reject(source);
    }
    let entries = count & 0x3fffffffu;
    var words = entries;
    if (count & FAR_BIT) == 0u && entries != 1u {
        words = (entries + 1u) / 2u;
    }
    return vec2<u32>(entries, words);
}

// Exclusive prefix of `value` over the workgroup; scan_shared[255] then
// holds the total. Call from uniform control flow.
fn workgroup_exclusive(local: u32, value: vec2<u32>) -> vec2<u32> {
    scan_shared[local] = value;
    workgroupBarrier();
    for (var offset = 1u; offset < 256u; offset = offset * 2u) {
        var add = vec2<u32>(0u);
        if local >= offset {
            add = scan_shared[local - offset];
        }
        workgroupBarrier();
        scan_shared[local] += add;
        workgroupBarrier();
    }
    return scan_shared[local] - value;
}

@compute @workgroup_size(256)
fn radius_scan_local(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let n = arrayLength(&scan_counts);
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    let base = block * SCAN_BLOCK + local * 4u;
    var values: array<vec2<u32>, 4>;
    var sum = vec2<u32>(0u);
    for (var k = 0u; k < 4u; k += 1u) {
        var value = vec2<u32>(0u);
        if base + k < n {
            if SCAN_WORDS {
                value.y = pack_offsets[base + k];
            } else {
                value = row_sizes(base + k);
            }
        }
        values[k] = value;
        sum += value;
    }
    var running = workgroup_exclusive(local, sum);
    for (var k = 0u; k < 4u; k += 1u) {
        if base + k < n {
            if !SCAN_WORDS {
                counts_or_offsets[base + k] = running.x;
            }
            pack_offsets[base + k] = running.y;
        }
        running += values[k];
    }
    if local == 255u && block < arrayLength(&block_sums) {
        block_sums[block] = scan_shared[255u];
    }
}

@compute @workgroup_size(256)
fn radius_scan_blocks(@builtin(local_invocation_index) local: u32) {
    let n = arrayLength(&scan_counts);
    let blocks = (n + SCAN_BLOCK - 1u) / SCAN_BLOCK;
    var carry = vec2<u32>(0u);
    for (var chunk = 0u; chunk < SCAN_CHUNKS; chunk += 1u) {
        let base = chunk * SCAN_BLOCK + local * 4u;
        var values: array<vec2<u32>, 4>;
        var sum = vec2<u32>(0u);
        for (var k = 0u; k < 4u; k += 1u) {
            var value = vec2<u32>(0u);
            if base + k < blocks {
                value = block_sums[base + k];
            }
            values[k] = value;
            sum += value;
        }
        var running = carry + workgroup_exclusive(local, sum);
        let total = scan_shared[255u];
        for (var k = 0u; k < 4u; k += 1u) {
            if base + k < blocks {
                block_sums[base + k] = running;
            }
            running += values[k];
        }
        carry += total;
        workgroupBarrier();
    }
    if local == 0u {
        if !SCAN_WORDS {
            counts_or_offsets[n] = carry.x;
        }
        pack_offsets[n] = carry.y;
    }
}

@compute @workgroup_size(64)
fn radius_scan_add(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let index = thread_index(workgroup_id, local, workgroups);
    if index >= arrayLength(&scan_counts) {
        return;
    }
    let block = block_sums[index / SCAN_BLOCK];
    if !SCAN_WORDS {
        counts_or_offsets[index] += block.x;
    }
    pack_offsets[index] += block.y;
}

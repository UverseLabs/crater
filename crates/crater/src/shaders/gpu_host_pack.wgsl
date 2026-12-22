// Compact download formats of resident topology outputs (GPU->CPU emit).
//
// Every pass reads the count of its operation's status record and writes
// a 32-bit word stream into `packed`; a value that does not fit its compact
// field sets bit 0 of the flags word, and the host then downloads the
// unpacked (wide) output instead. All loops have data-dependent bounds but
// no barriers, so FXC accepts them.

struct Params {
    // Index of the output count in the operation's status record.
    count_word: u32,
    // Rows of a CSR (vertices).
    rows: u32,
    // Status words copied ahead of the flags.
    status_words: u32,
    // Word offsets of the packed streams.
    lengths_base: u32,
    counts_base: u32,
    deltas_base: u32,
    // Largest count the resident buffers hold.
    capacity: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> source_status: array<u32>;
// [0, status_words): the operation's status; [status_words]: flags.
@group(0) @binding(1) var<storage, read_write> pack_status: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> offsets64: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> pairs: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> offsets32: array<u32>;
@group(0) @binding(5) var<storage, read> ids: array<u32>;
@group(0) @binding(6) var<storage, read_write> packed: array<u32>;
@group(0) @binding(7) var<uniform> params: Params;

fn thread_index(group: vec3<u32>, groups: vec3<u32>, local: u32) -> u32 {
    return (group.y * groups.x + group.x) * 256u + local;
}

fn output_count() -> u32 {
    return min(source_status[params.count_word], params.capacity);
}

fn wide() {
    atomicOr(&pack_status[params.status_words], 1u);
}

@compute @workgroup_size(64)
fn copy_status(@builtin(local_invocation_index) local: u32) {
    if local < params.status_words {
        atomicStore(&pack_status[local], source_status[local]);
    } else if local == params.status_words {
        atomicStore(&pack_status[local], 0u);
    }
}

// Faces per adjacency edge row, four u8 lengths per word (u64 offsets).
@compute @workgroup_size(256)
fn edge_lengths(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let word = thread_index(group, groups, local);
    let n = output_count();
    if word * 4u >= n {
        return;
    }
    if word == 0u && (offsets64[0].x != 0u || offsets64[0].y != 0u) {
        wide();
    }
    var value = 0u;
    for (var k = 0u; k < 4u; k++) {
        let edge = word * 4u + k;
        if edge < n {
            let length = offsets64[edge + 1u].x - offsets64[edge].x;
            if length == 0u || length > 255u || offsets64[edge + 1u].y != 0u {
                wide();
            }
            value |= min(length, 255u) << (8u * k);
        }
    }
    packed[params.lengths_base + word] = value;
}

// First edge whose low vertex is at least `vertex` (edges sorted by it).
fn first_edge(vertex: u32, n: u32) -> u32 {
    var low = 0u;
    var high = n;
    while low < high {
        let middle = (low + high) / 2u;
        if pairs[middle].x < vertex {
            low = middle + 1u;
        } else {
            high = middle;
        }
    }
    return low;
}

// Edges per low vertex, two u16 counts per word.
@compute @workgroup_size(256)
fn low_counts(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let word = thread_index(group, groups, local);
    let rows = params.rows;
    if word * 2u >= rows {
        return;
    }
    let n = output_count();
    var value = 0u;
    for (var k = 0u; k < 2u; k++) {
        let vertex = word * 2u + k;
        if vertex < rows {
            let count = first_edge(vertex + 1u, n) - first_edge(vertex, n);
            if count > 65535u {
                wide();
            }
            value |= min(count, 65535u) << (16u * k);
        }
    }
    packed[params.counts_base + word] = value;
}

// High minus low vertex of every edge, two u16 per word.
@compute @workgroup_size(256)
fn edge_deltas(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let word = thread_index(group, groups, local);
    let n = output_count();
    if word * 2u >= n {
        return;
    }
    var value = 0u;
    for (var k = 0u; k < 2u; k++) {
        let edge = word * 2u + k;
        if edge < n {
            let pair = pairs[edge];
            let delta = pair.y - pair.x;
            let sorted = edge == 0u || pairs[edge - 1u].x <= pair.x;
            if pair.y < pair.x || delta > 65535u || !sorted {
                wide();
            }
            value |= (delta & 0xffffu) << (16u * k);
        }
    }
    packed[params.deltas_base + word] = value;
}

// Entries per CSR row, two u16 lengths per word (u32 offsets).
@compute @workgroup_size(256)
fn row_lengths(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let word = thread_index(group, groups, local);
    let rows = params.rows;
    if word * 2u >= rows {
        return;
    }
    var value = 0u;
    for (var k = 0u; k < 2u; k++) {
        let row = word * 2u + k;
        if row < rows {
            let length = offsets32[row + 1u] - offsets32[row];
            if length > 65535u {
                wide();
            }
            value |= min(length, 65535u) << (16u * k);
        }
    }
    packed[params.lengths_base + word] = value;
}

// Last row whose offset is at most `entry`.
fn row_of(entry: u32) -> u32 {
    var low = 0u;
    var high = params.rows;
    while low < high {
        let middle = (low + high + 1u) / 2u;
        if offsets32[middle] <= entry {
            low = middle;
        } else {
            high = middle - 1u;
        }
    }
    return low;
}

// Every CSR entry minus its row index, as two i16 per word.
@compute @workgroup_size(256)
fn row_deltas(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let word = thread_index(group, groups, local);
    let n = output_count();
    if word * 2u >= n {
        return;
    }
    var value = 0u;
    for (var k = 0u; k < 2u; k++) {
        let entry = word * 2u + k;
        if entry < n {
            let delta = i32(ids[entry]) - i32(row_of(entry));
            if delta < -32767 || delta > 32767 || ids[entry] > 0x7fffffffu {
                wide();
            }
            value |= (u32(delta) & 0xffffu) << (16u * k);
        }
    }
    packed[params.deltas_base + word] = value;
}

// `rows` IDs below 256 as four u8 per word, at `lengths_base`.
@compute @workgroup_size(256)
fn labels_u8(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let word = thread_index(group, groups, local);
    let n = params.rows;
    if word * 4u >= n {
        return;
    }
    var value = 0u;
    for (var k = 0u; k < 4u; k++) {
        let index = word * 4u + k;
        if index < n {
            value |= (ids[index] & 0xffu) << (8u * k);
        }
    }
    packed[params.lengths_base + word] = value;
}

// `rows` IDs below 65536 as two u16 per word, at `deltas_base`.
@compute @workgroup_size(256)
fn labels_u16(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let word = thread_index(group, groups, local);
    let n = params.rows;
    if word * 2u >= n {
        return;
    }
    var value = 0u;
    for (var k = 0u; k < 2u; k++) {
        let index = word * 2u + k;
        if index < n {
            value |= (ids[index] & 0xffffu) << (16u * k);
        }
    }
    packed[params.deltas_base + word] = value;
}

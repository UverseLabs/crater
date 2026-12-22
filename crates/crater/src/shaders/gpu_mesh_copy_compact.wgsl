// Compact vertex indexing for one resident subset copy: the vertices that
// the selected triangles reference, numbered in ascending source order (the
// CPU `VertexIndexingPolicy::Compact` order). `vertex_map` then holds every
// source vertex's output index, or UNMAPPED, for the copy passes.
struct CompactParams {
    vertex_count: u32,
    selected_count: u32,
    vertex_blocks: u32,
    // 1: `selected_triangles` holds the selected IDs; 0: every triangle.
    selection: u32,
    // Threads per dispatch row of `mark_vertices`.
    mark_span: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

const BLOCK: u32 = 1024u;
const UNMAPPED: u32 = 0xffffffffu;

@group(0) @binding(0) var<uniform> params: CompactParams;
@group(0) @binding(1) var<storage, read> source_triangles: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> selected_triangles: array<u32>;
// 1 for a referenced source vertex (cleared to 0 before `mark_vertices`).
@group(0) @binding(3) var<storage, read_write> marks: array<atomic<u32>>;
// Referenced vertices per block of 1024, then their exclusive prefix sums.
@group(0) @binding(4) var<storage, read_write> block_offsets: array<u32>;
@group(0) @binding(5) var<storage, read_write> vertex_map: array<u32>;
// [0]: output vertex count.
@group(0) @binding(6) var<storage, read_write> counts: array<u32>;

@compute @workgroup_size(128)
fn mark_vertices(@builtin(global_invocation_id) global: vec3<u32>) {
    let local_output = global.x + global.y * params.mark_span;
    if (local_output >= params.selected_count) {
        return;
    }
    var source = local_output;
    if (params.selection != 0u) {
        source = selected_triangles[local_output];
    }
    let triangle = source_triangles[source].xyz;
    atomicStore(&marks[triangle.x], 1u);
    atomicStore(&marks[triangle.y], 1u);
    atomicStore(&marks[triangle.z], 1u);
}

var<workgroup> scan: array<u32, 256>;

fn workgroup_inclusive_scan(local: u32, value: u32) -> u32 {
    scan[local] = value;
    workgroupBarrier();
    for (var offset = 1u; offset < 256u; offset *= 2u) {
        var add = 0u;
        if (local >= offset) {
            add = scan[local - offset];
        }
        workgroupBarrier();
        scan[local] += add;
        workgroupBarrier();
    }
    return scan[local];
}

fn mark(vertex: u32) -> u32 {
    if (vertex >= params.vertex_count) {
        return 0u;
    }
    return atomicLoad(&marks[vertex]);
}

fn block_marks(block: u32, local: u32) -> vec4<u32> {
    let first = block * BLOCK + local * 4u;
    return vec4<u32>(mark(first), mark(first + 1u), mark(first + 2u), mark(first + 3u));
}

@compute @workgroup_size(256)
fn count_blocks(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    let values = block_marks(block, local);
    let total = workgroup_inclusive_scan(local, values.x + values.y + values.z + values.w);
    if (local == 255u && block < params.vertex_blocks) {
        block_offsets[block] = total;
    }
}

// One workgroup: exclusive prefix sums of the block counts in place, and
// the total in counts[0].
@compute @workgroup_size(256)
fn scan_blocks(@builtin(local_invocation_index) local: u32) {
    let blocks = params.vertex_blocks;
    let per_thread = (blocks + 255u) / 256u;
    let first = local * per_thread;
    let end = min(first + per_thread, blocks);
    var sum = 0u;
    for (var i = first; i < end; i += 1u) {
        sum += block_offsets[i];
    }
    let inclusive = workgroup_inclusive_scan(local, sum);
    var running = inclusive - sum;
    for (var i = first; i < end; i += 1u) {
        let count = block_offsets[i];
        block_offsets[i] = running;
        running += count;
    }
    if (local == 255u) {
        counts[0] = inclusive;
    }
}

@compute @workgroup_size(256)
fn assign_vertices(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    let values = block_marks(block, local);
    let count = values.x + values.y + values.z + values.w;
    var rank = workgroup_inclusive_scan(local, count) - count;
    if (block >= params.vertex_blocks) {
        return;
    }
    rank += block_offsets[block];
    for (var k = 0u; k < 4u; k += 1u) {
        let vertex = block * BLOCK + local * 4u + k;
        if (vertex < params.vertex_count) {
            if (values[k] == 1u) {
                vertex_map[vertex] = rank;
                rank += 1u;
            } else {
                vertex_map[vertex] = UNMAPPED;
            }
        }
    }
}

// Operand tables contain absolute word offsets followed by ascending original point IDs.
struct Parameters {
    candidates: u32,
    right_groups: u32,
    vertices: u32,
    maximum_pairs: u32,
    reserved: vec4u,
}
@group(0) @binding(0) var<uniform> params: Parameters;
@group(0) @binding(1) var<storage, read> left_ids: array<u32>;
@group(0) @binding(2) var<storage, read> right_ids: array<u32>;
// First V words are supporting candidate ordinals from support_pairs. Next V+1 are CSR offsets.
@group(0) @binding(3) var<storage, read_write> records: array<u32>;
@group(0) @binding(4) var<storage, read_write> pairs: array<vec2u>;

@compute @workgroup_size(1)
fn offsets() {
    var offset = 0u;
    for (var v = 0u; v < params.vertices; v++) {
        let ordinal = records[v];
        if ordinal >= params.candidates {
            records[2u * params.vertices] = 0u;
            return;
        }
        let a = ordinal / params.right_groups;
        let b = ordinal % params.right_groups;
        records[params.vertices + v] = offset;
        // The checked full original Cartesian product bounds every partial sum.
        offset += (left_ids[a+1u]-left_ids[a]) * (right_ids[b+1u]-right_ids[b]);
    }
    records[2u * params.vertices] = offset;
}

@compute @workgroup_size(64)
fn expand(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= params.maximum_pairs || i >= records[2u * params.vertices] { return; }
    var lo = 0u;
    var hi = params.vertices;
    while hi - lo > 1u {
        let mid = lo + (hi - lo) / 2u;
        if records[params.vertices + mid] <= i { lo = mid; } else { hi = mid; }
    }
    let ordinal = records[lo];
    let a = ordinal / params.right_groups;
    let b = ordinal % params.right_groups;
    let rank = i - records[params.vertices + lo];
    let width = right_ids[b+1u] - right_ids[b];
    pairs[i] = vec2u(left_ids[left_ids[a] + rank / width], right_ids[right_ids[b] + rank % width]);
}

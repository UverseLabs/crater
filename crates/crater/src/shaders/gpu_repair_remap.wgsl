// Renumbers the vertex indices of the resident triangles in place after a
// boundary stitch: corner `first + i` (i < count) holding vertex `v >= base`
// becomes `old_to_new[v - base]`; smaller indices are unchanged (the map is
// the identity below `base`). Integer-only, so the result is exact. The host
// checks beforehand that the remapped triangles equal the stitched mesh.

struct RemapParams {
    first: u32,
    count: u32,
    base: u32,
    // Workgroups per dispatch row (2-D dispatch past the per-dimension limit).
    row: u32,
}

@group(0) @binding(0) var<uniform> params: RemapParams;
@group(0) @binding(1) var<storage, read_write> triangles: array<u32>;
@group(0) @binding(2) var<storage, read> old_to_new: array<u32>;

@compute @workgroup_size(256)
fn remap_corners(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let index = (group.y * params.row + group.x) * 256u + local;
    if (index >= params.count) {
        return;
    }
    let corner = params.first + index;
    let vertex = triangles[corner];
    if (vertex >= params.base) {
        triangles[corner] = old_to_new[vertex - params.base];
    }
}

// Unpacks triangles sent as two words each (three 21-bit vertex indices)
// into the resident triangles: triangle `first + i` (i < count) from the
// words `2 i` and `2 i + 1` of the buffer at binding 2 (here the packed
// triangles, not a vertex map). Integer-only, so the result is exact.
@compute @workgroup_size(256)
fn unpack_triangles(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let index = (group.y * params.row + group.x) * 256u + local;
    if (index >= params.count) {
        return;
    }
    let low = old_to_new[2u * index];
    let high = old_to_new[2u * index + 1u];
    let corner = 3u * (params.first + index);
    triangles[corner] = low & 0x1fffffu;
    triangles[corner + 1u] = (low >> 21u) | ((high & 0x3ffu) << 11u);
    triangles[corner + 2u] = high >> 10u;
}

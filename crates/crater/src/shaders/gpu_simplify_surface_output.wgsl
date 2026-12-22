// Source storage buffers are padded to four words per vertex or triangle.
// Keep positions as integer bits so signed zeros and subnormals survive the gather.
@group(0) @binding(0) var<storage, read> original: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> faces: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> vertices: array<u32>;
@group(0) @binding(3) var<storage, read> remap: array<u32>;
@group(0) @binding(4) var<storage, read> retained: array<u32>;
@group(0) @binding(5) var<storage, read_write> positions: array<u32>;
@group(0) @binding(6) var<storage, read_write> indices: array<u32>;

@compute @workgroup_size(64)
fn assemble_surface(@builtin(global_invocation_id) gid: vec3<u32>,
                    @builtin(num_workgroups) groups: vec3<u32>) {
    let i = gid.x + gid.y * groups.x * 64u;
    let base = i * 3u;
    if (base < arrayLength(&positions)) {
        let key = vertices[i];
        var xyz: vec3<u32>;
        if ((key & 0x80000000u) == 0u) {
            xyz = original[key].xyz;
        } else {
            let offset = key & 0x7fffffffu;
            xyz = vec3<u32>(vertices[offset], vertices[offset + 1u], vertices[offset + 2u]);
        }
        positions[base] = xyz.x;
        positions[base + 1u] = xyz.y;
        positions[base + 2u] = xyz.z;
    }
    if (i < arrayLength(&retained)) {
        let face = faces[retained[i]];
        indices[base] = remap[face.x];
        indices[base + 1u] = remap[face.y];
        indices[base + 2u] = remap[face.z];
    }
}

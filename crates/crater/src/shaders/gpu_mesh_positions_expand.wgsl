// Expands tightly packed xyz positions (12 bytes each, as uploaded from the
// caller's `[[f32; 3]]`) into the vec4 layout the query kernels read. Host
// uploads run near the upload heap's bandwidth limit, so sending 12 instead
// of 16 bytes and skipping CPU repacking is the cheaper path.
@group(0) @binding(0) var<storage, read> packed: array<f32>;
@group(0) @binding(1) var<storage, read_write> positions: array<vec4<f32>>;

@compute @workgroup_size(64)
fn expand_positions(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let vertex = (workgroup_id.x + workgroup_id.y * workgroups.x) * 64u + local;
    if vertex >= arrayLength(&positions) {
        return;
    }
    let at = vertex * 3u;
    positions[vertex] = vec4<f32>(packed[at], packed[at + 1u], packed[at + 2u], 0.0);
}

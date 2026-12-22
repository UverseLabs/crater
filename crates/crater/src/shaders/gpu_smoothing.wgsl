@group(0) @binding(0) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> neighbors: array<u32>;
@group(0) @binding(3) var<storage, read_write> output_positions: array<vec4<f32>>;

@compute @workgroup_size(256)
fn smooth_positions(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let vertex = invocation.x;
    if (vertex >= arrayLength(&positions)) { return; }
    let first = offsets[vertex];
    let end = offsets[vertex + 1u];
    let current = positions[vertex].xyz;
    if (first == end) { output_positions[vertex] = vec4<f32>(current, 0.0); return; }
    var sum = vec3<f32>(0.0);
    // Four independent gathers in flight; additions stay in neighbor order.
    var i = first;
    for (; i + 4u <= end; i += 4u) {
        let a = positions[neighbors[i]].xyz;
        let b = positions[neighbors[i + 1u]].xyz;
        let c = positions[neighbors[i + 2u]].xyz;
        let d = positions[neighbors[i + 3u]].xyz;
        sum = sum + a;
        sum = sum + b;
        sum = sum + c;
        sum = sum + d;
    }
    for (; i < end; i++) { sum = sum + positions[neighbors[i]].xyz; }
    let average = sum / f32(end - first);
    output_positions[vertex] = vec4<f32>(current + (average - current) * 0.5, 0.0);
}

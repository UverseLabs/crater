struct SubdivisionParams {
    counts: vec4<u32>,
    dispatch_spans: vec4<u32>,
    flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: SubdivisionParams;
@group(0) @binding(1) var<storage, read> source_positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> source_edges: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> output_positions: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> output_provenance: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> status: atomic<u32>;

fn finite3(value: vec3<f32>) -> bool {
    return all(value == value) && all(abs(value) <= vec3<f32>(3.4028234e38));
}

@compute @workgroup_size(128)
fn subdivide_vertices(@builtin(global_invocation_id) global: vec3<u32>) {
    let output = global.x + global.y * params.dispatch_spans.x;
    if (output >= params.counts.w) {
        return;
    }
    if (output < params.counts.x) {
        output_positions[output] = source_positions[output];
        output_provenance[output] = vec2<u32>(0u, output);
        return;
    }
    let edge_index = output - params.counts.x;
    let edge = source_edges[edge_index];
    if (edge.x == edge.y) {
        output_positions[output] = source_positions[edge.x];
        output_provenance[output] = vec2<u32>(1u, edge_index);
        return;
    }
    let midpoint = source_positions[edge.x].xyz * 0.5
        + source_positions[edge.y].xyz * 0.5;
    if (!finite3(midpoint)) {
        atomicOr(&status, 1u);
    }
    output_positions[output] = vec4<f32>(midpoint, 0.0);
    output_provenance[output] = vec2<u32>(1u, edge_index);
}

struct SubdivisionParams {
    counts: vec4<u32>,
    dispatch_spans: vec4<u32>,
    flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: SubdivisionParams;
@group(0) @binding(1) var<storage, read> source_uvs: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> source_colors: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> source_edges: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> output_uvs: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> output_colors: array<vec4<f32>>;

@compute @workgroup_size(128)
fn subdivide_channels(@builtin(global_invocation_id) global: vec3<u32>) {
    let output = global.x + global.y * params.dispatch_spans.x;
    if (output >= params.counts.w) {
        return;
    }
    let flags = params.flags.x;
    if (output < params.counts.x) {
        if ((flags & 4u) != 0u) {
            output_uvs[output] = source_uvs[output];
        }
        if ((flags & 8u) != 0u) {
            output_colors[output] = source_colors[output];
        }
        return;
    }
    let edge = source_edges[output - params.counts.x];
    if (edge.x == edge.y) {
        if ((flags & 4u) != 0u) {
            output_uvs[output] = source_uvs[edge.x];
        }
        if ((flags & 8u) != 0u) {
            output_colors[output] = source_colors[edge.x];
        }
        return;
    }
    if ((flags & 4u) != 0u) {
        output_uvs[output] = source_uvs[edge.x] * 0.5 + source_uvs[edge.y] * 0.5;
    }
    if ((flags & 8u) != 0u) {
        output_colors[output] = source_colors[edge.x] * 0.5 + source_colors[edge.y] * 0.5;
    }
}

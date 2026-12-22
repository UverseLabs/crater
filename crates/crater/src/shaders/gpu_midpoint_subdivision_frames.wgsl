struct SubdivisionParams {
    counts: vec4<u32>,
    dispatch_spans: vec4<u32>,
    flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: SubdivisionParams;
@group(0) @binding(1) var<storage, read> source_normals: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> source_tangents: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> source_edges: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> output_normals: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> output_tangents: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> status: atomic<u32>;

fn normalized_or_zero(value: vec3<f32>) -> vec3<f32> {
    let length_squared = dot(value, value);
    if (length_squared > 0.0 && length_squared <= 3.4028234e38) {
        return value * inverseSqrt(length_squared);
    }
    return vec3<f32>(0.0);
}

fn finite3(value: vec3<f32>) -> bool {
    return all(value == value) && all(abs(value) <= vec3<f32>(3.4028234e38));
}

@compute @workgroup_size(128)
fn subdivide_frames(@builtin(global_invocation_id) global: vec3<u32>) {
    let output = global.x + global.y * params.dispatch_spans.x;
    if (output >= params.counts.w) {
        return;
    }
    let flags = params.flags.x;
    if (output < params.counts.x) {
        if ((flags & 1u) != 0u) {
            output_normals[output] = source_normals[output];
        }
        if ((flags & 2u) != 0u) {
            output_tangents[output] = source_tangents[output];
        }
        return;
    }
    let edge = source_edges[output - params.counts.x];
    if (edge.x == edge.y) {
        if ((flags & 1u) != 0u) {
            output_normals[output] = source_normals[edge.x];
        }
        if ((flags & 2u) != 0u) {
            output_tangents[output] = source_tangents[edge.x];
        }
        return;
    }
    if ((flags & 1u) != 0u) {
        let normal = normalized_or_zero(
            source_normals[edge.x].xyz * 0.5 + source_normals[edge.y].xyz * 0.5
        );
        if (!finite3(normal)) {
            atomicOr(&status, 2u);
        }
        output_normals[output] = vec4<f32>(normal, 0.0);
    }
    if ((flags & 2u) != 0u) {
        let low = source_tangents[edge.x];
        let high = source_tangents[edge.y];
        let direction = normalized_or_zero(low.xyz * 0.5 + high.xyz * 0.5);
        let weighted_handedness = low.w * 0.5 + high.w * 0.5;
        var handedness = low.w;
        if (weighted_handedness > 0.0) {
            handedness = 1.0;
        } else if (weighted_handedness < 0.0) {
            handedness = -1.0;
        }
        if (!finite3(direction) || handedness != handedness || abs(handedness) > 3.4028234e38) {
            atomicOr(&status, 4u);
        }
        output_tangents[output] = vec4<f32>(direction, handedness);
    }
}

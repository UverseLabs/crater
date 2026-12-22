struct CopyParams {
    transform: mat4x4<f32>,
    normal_columns: array<vec4<f32>, 3>,
    linear_columns: array<vec4<f32>, 3>,
    counts_offsets: vec4<u32>,
    metadata: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: CopyParams;
@group(0) @binding(1) var<storage, read> source_normals: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> source_tangents: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output_normals: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> output_tangents: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> status: atomic<u32>;
@group(0) @binding(6) var<storage, read> vertex_map: array<u32>;

fn apply_columns(columns: array<vec4<f32>, 3>, value: vec3<f32>) -> vec3<f32> {
    return columns[0].xyz * value.x
        + columns[1].xyz * value.y
        + columns[2].xyz * value.z;
}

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
fn copy_frames(@builtin(global_invocation_id) global: vec3<u32>) {
    let source = global.x + global.y * params.metadata.z;
    if (source >= params.counts_offsets.x) {
        return;
    }
    // Compact indexing (flag 256): the source vertex's output, or skip a
    // vertex no selected triangle references.
    var output = params.counts_offsets.z + source;
    if ((params.metadata.y & 256u) != 0u) {
        let mapped = vertex_map[source];
        if (mapped == 0xffffffffu) {
            return;
        }
        output = params.counts_offsets.z + mapped;
    }
    let flags = params.metadata.y;
    if ((flags & 1u) != 0u) {
        let transformed = normalized_or_zero(
            apply_columns(params.normal_columns, source_normals[source].xyz)
        );
        if (!finite3(transformed)) {
            atomicOr(&status, 2u);
        }
        output_normals[output] = vec4<f32>(transformed, 0.0);
    }
    if ((flags & 2u) != 0u) {
        let source_tangent = source_tangents[source];
        let transformed = normalized_or_zero(
            apply_columns(params.linear_columns, source_tangent.xyz)
        );
        let orientation_sign = select(1.0, -1.0, (flags & 64u) != 0u);
        let result = vec4<f32>(transformed, source_tangent.w * orientation_sign);
        if (!finite3(result.xyz) || result.w != result.w || abs(result.w) > 3.4028234e38) {
            atomicOr(&status, 4u);
        }
        output_tangents[output] = result;
    }
}

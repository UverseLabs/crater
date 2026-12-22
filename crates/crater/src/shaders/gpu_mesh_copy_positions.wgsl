struct CopyParams {
    transform: mat4x4<f32>,
    normal_columns: array<vec4<f32>, 3>,
    linear_columns: array<vec4<f32>, 3>,
    counts_offsets: vec4<u32>,
    metadata: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: CopyParams;
@group(0) @binding(1) var<storage, read> source_positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output_positions: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output_provenance: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> status: atomic<u32>;
@group(0) @binding(5) var<storage, read> vertex_map: array<u32>;

fn finite3(value: vec3<f32>) -> bool {
    return all(value == value) && all(abs(value) <= vec3<f32>(3.4028234e38));
}

@compute @workgroup_size(128)
fn copy_positions(@builtin(global_invocation_id) global: vec3<u32>) {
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
    let transformed = params.transform * vec4<f32>(source_positions[source].xyz, 1.0);
    if (!finite3(transformed.xyz)) {
        atomicOr(&status, 1u);
    }
    output_positions[output] = vec4<f32>(transformed.xyz, 0.0);
    output_provenance[output] = vec2<u32>(params.metadata.x, source);
}

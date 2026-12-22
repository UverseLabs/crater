struct CopyParams {
    transform: mat4x4<f32>,
    normal_columns: array<vec4<f32>, 3>,
    linear_columns: array<vec4<f32>, 3>,
    counts_offsets: vec4<u32>,
    metadata: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: CopyParams;
@group(0) @binding(1) var<storage, read> source_uvs: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> source_colors: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output_uvs: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> output_colors: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> vertex_map: array<u32>;

@compute @workgroup_size(128)
fn copy_channels(@builtin(global_invocation_id) global: vec3<u32>) {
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
    if ((flags & 4u) != 0u) {
        output_uvs[output] = source_uvs[source];
    }
    if ((flags & 8u) != 0u) {
        output_colors[output] = source_colors[source];
    }
}

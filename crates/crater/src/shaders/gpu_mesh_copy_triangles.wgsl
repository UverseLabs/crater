struct CopyParams {
    transform: mat4x4<f32>,
    normal_columns: array<vec4<f32>, 3>,
    linear_columns: array<vec4<f32>, 3>,
    counts_offsets: vec4<u32>,
    metadata: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: CopyParams;
@group(0) @binding(1) var<storage, read> source_triangles: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> source_materials: array<u32>;
@group(0) @binding(3) var<storage, read> selected_triangles: array<u32>;
@group(0) @binding(4) var<storage, read_write> output_indices: array<u32>;
@group(0) @binding(5) var<storage, read_write> output_materials: array<u32>;
@group(0) @binding(6) var<storage, read_write> output_provenance: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> vertex_map: array<u32>;

@compute @workgroup_size(128)
fn copy_triangles(@builtin(global_invocation_id) global: vec3<u32>) {
    let local_output = global.x + global.y * params.metadata.w;
    if (local_output >= params.counts_offsets.y) {
        return;
    }
    let flags = params.metadata.y;
    var source = local_output;
    if ((flags & 32u) != 0u) {
        source = selected_triangles[local_output];
    }
    var source_triangle = source_triangles[source].xyz;
    if ((flags & 256u) != 0u) {
        source_triangle = vec3<u32>(
            vertex_map[source_triangle.x],
            vertex_map[source_triangle.y],
            vertex_map[source_triangle.z],
        );
    }
    let vertex_offset = params.counts_offsets.z;
    var transformed = source_triangle + vec3<u32>(vertex_offset);
    if ((flags & 128u) != 0u) {
        transformed = transformed.xzy;
    }
    let output = params.counts_offsets.w + local_output;
    let index_offset = output * 3u;
    output_indices[index_offset] = transformed.x;
    output_indices[index_offset + 1u] = transformed.y;
    output_indices[index_offset + 2u] = transformed.z;
    if ((flags & 16u) != 0u) {
        output_materials[output] = source_materials[source];
    }
    output_provenance[output] = vec2<u32>(params.metadata.x, source);
}

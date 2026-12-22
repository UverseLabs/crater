struct SubdivisionParams {
    counts: vec4<u32>,
    dispatch_spans: vec4<u32>,
    flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: SubdivisionParams;
@group(0) @binding(1) var<storage, read> source_triangles: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> source_triangle_edges: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> source_materials: array<u32>;
@group(0) @binding(4) var<storage, read_write> output_indices: array<u32>;
@group(0) @binding(5) var<storage, read_write> output_materials: array<u32>;
@group(0) @binding(6) var<storage, read_write> output_provenance: array<vec2<u32>>;

fn write_triangle(output: u32, triangle: vec3<u32>, source: u32, child: u32) {
    let index_offset = output * 3u;
    output_indices[index_offset] = triangle.x;
    output_indices[index_offset + 1u] = triangle.y;
    output_indices[index_offset + 2u] = triangle.z;
    if ((params.flags.x & 16u) != 0u) {
        output_materials[output] = source_materials[source];
    }
    output_provenance[output] = vec2<u32>(source, child);
}

@compute @workgroup_size(128)
fn subdivide_triangles(@builtin(global_invocation_id) global: vec3<u32>) {
    let source = global.x + global.y * params.dispatch_spans.y;
    if (source >= params.counts.y) {
        return;
    }
    let triangle = source_triangles[source].xyz;
    let edge_ids = source_triangle_edges[source].xyz + vec3<u32>(params.counts.x);
    let first = source * 4u;
    write_triangle(first, vec3<u32>(triangle.x, edge_ids.x, edge_ids.z), source, 0u);
    write_triangle(first + 1u, vec3<u32>(triangle.y, edge_ids.y, edge_ids.x), source, 1u);
    write_triangle(first + 2u, vec3<u32>(triangle.z, edge_ids.z, edge_ids.y), source, 2u);
    write_triangle(first + 3u, edge_ids, source, 3u);
}

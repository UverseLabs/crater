@group(0) @binding(0)
var<storage, read> source_normals: array<vec4<f32>>;

@group(0) @binding(1)
var<storage, read_write> packed_normals: array<f32>;

const WORKGROUP_SIZE: u32 = 128u;

@compute @workgroup_size(128)
fn pack_normals(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) workgroup_count: vec3<u32>,
) {
    let row_width = workgroup_count.x * WORKGROUP_SIZE;
    let vertex = global_id.x + global_id.y * row_width;
    if (vertex >= arrayLength(&source_normals)) {
        return;
    }
    let output = vertex * 3u;
    let normal = source_normals[vertex];
    packed_normals[output] = normal.x;
    packed_normals[output + 1u] = normal.y;
    packed_normals[output + 2u] = normal.z;
}

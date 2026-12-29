// Turns the normals of the vertices that `turn.wgsl` voted for.
struct Parameters {
    count: u32,
}
@group(0) @binding(0) var<uniform> p: Parameters;
@group(0) @binding(1) var<storage, read> votes: array<i32>;
@group(0) @binding(2) var<storage, read_write> normals: array<f32>;

const ROW = 65535u * 128u;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let v = id.x + id.y * ROW;
    if v >= p.count || votes[v] >= 0 { return; }
    for (var c = 0u; c < 3u; c++) {
        normals[v * 3u + c] = -normals[v * 3u + c];
    }
}

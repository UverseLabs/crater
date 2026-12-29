// The normal of every vertex from the triangles of its smooth group, weighted
// by their area. The CPU's `on_positions` does the same.
struct Parameters {
    count: u32,
    stride: u32,
}
@group(0) @binding(0) var<uniform> p: Parameters;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read_write> normals: array<f32>;
@group(0) @binding(3) var<storage, read> triangles: array<u32>;
@group(0) @binding(4) var<storage, read> offsets: array<u32>;
@group(0) @binding(5) var<storage, read> members: array<u32>;

const ROW = 65535u * 128u;

fn position(vertex: u32) -> vec3f {
    let at = vertex * p.stride;
    return vec3f(positions[at], positions[at + 1u], positions[at + 2u]);
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let vertex = id.x + id.y * ROW;
    if vertex >= p.count { return; }
    var sum = vec3f();
    for (var i = offsets[vertex]; i < offsets[vertex + 1u]; i++) {
        let t = members[i] * 3u;
        let a = position(triangles[t]);
        sum += cross(position(triangles[t + 1u]) - a, position(triangles[t + 2u]) - a);
    }
    // Squaring the area of a small triangle would leave the range of f32.
    let largest = max(abs(sum.x), max(abs(sum.y), abs(sum.z)));
    if !(largest > 0.0) { return; }
    let normal = normalize(sum / largest);
    for (var c = 0u; c < 3u; c++) {
        normals[vertex * 3u + c] = normal[c];
    }
}

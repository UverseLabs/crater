// Moves the vertices that a deformation solved for. Each movement is the sum
// of two numbers, the second one far smaller.
struct Parameters {
    count: u32,
}
@group(0) @binding(0) var<uniform> p: Parameters;
@group(0) @binding(1) var<storage, read> vertices: array<u32>;
@group(0) @binding(2) var<storage, read> movements: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> positions: array<f32>;

const ROW = 65535u * 128u;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let row = id.x + id.y * ROW;
    if row >= p.count { return; }
    let at = vertices[row] * 3u;
    for (var c = 0u; c < 3u; c++) {
        positions[at + c] += movements[row * 2u][c] + movements[row * 2u + 1u][c];
    }
}

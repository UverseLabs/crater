// Turns the triangles that the engine flagged, and counts for every vertex
// whether more of its triangles turned than stayed. `turned` in `ops.rs` does
// the same.
struct Parameters {
    count: u32,
}
@group(0) @binding(0) var<uniform> p: Parameters;
// The triangle of the joined shape for each triangle, NONE without area.
@group(0) @binding(1) var<storage, read> shape_of: array<u32>;
// `region << 1 | turned` per triangle of the shape.
@group(0) @binding(2) var<storage, read> flags: array<u32>;
@group(0) @binding(3) var<storage, read_write> indices: array<u32>;
@group(0) @binding(4) var<storage, read_write> votes: array<atomic<i32>>;

const NONE = 0xffffffffu;
const ROW = 65535u * 128u;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let t = id.x + id.y * ROW;
    if t >= p.count || shape_of[t] == NONE { return; }
    let turned = (flags[shape_of[t]] & 1u) == 1u;
    for (var k = 0u; k < 3u; k++) {
        atomicAdd(&votes[indices[t * 3u + k]], select(1, -1, turned));
    }
    if turned {
        let second = indices[t * 3u + 1u];
        indices[t * 3u + 1u] = indices[t * 3u + 2u];
        indices[t * 3u + 2u] = second;
    }
}

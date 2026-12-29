// The neighbour of every triangle across each of its edges, from the list of
// edges with their triangles. Where an edge has one triangle, or more than
// two, nothing is written.
struct Parameters {
    count: u32,
}
@group(0) @binding(0) var<uniform> p: Parameters;
@group(0) @binding(1) var<storage, read> edges: array<vec2u>;
// Low and high word of each start; the low one is enough for a GPU buffer.
@group(0) @binding(2) var<storage, read> starts: array<vec2u>;
@group(0) @binding(3) var<storage, read> faces: array<u32>;
@group(0) @binding(4) var<storage, read> corners: array<u32>;
// The caller's number of each triangle.
@group(0) @binding(5) var<storage, read> source_of: array<u32>;
@group(0) @binding(6) var<storage, read_write> neighbors: array<u32>;

const ROW = 65535u * 128u;

fn join(own: u32, other: u32, edge: vec2u) {
    for (var side = 0u; side < 3u; side++) {
        let a = corners[own * 3u + side];
        let b = corners[own * 3u + (side + 1u) % 3u];
        if (a == edge.x && b == edge.y) || (a == edge.y && b == edge.x) {
            neighbors[source_of[own] * 3u + side] = source_of[other];
        }
    }
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let e = id.x + id.y * ROW;
    if e >= p.count { return; }
    let first = starts[e].x;
    if starts[e + 1u].x - first != 2u { return; }
    join(faces[first], faces[first + 1u], edges[e]);
    join(faces[first + 1u], faces[first], edges[e]);
}

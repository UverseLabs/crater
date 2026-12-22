// Integer predicates shared with closed_fan and sequences. Status is
// 0 for an invalid fan, 1 for fixed, 2 for movable and 3 for a longer
// link to be checked on the host. One thread writes each result.
struct Counts {
    vertices: u32,
    pitch: u32,
    reserved: vec2<u32>,
}
@group(0) @binding(0) var<uniform> counts: Counts;
@group(0) @binding(1) var<storage, read> triangles: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> starts: array<u32>;
@group(0) @binding(3) var<storage, read> incident: array<u32>;
@group(0) @binding(4) var<storage, read> owners: array<u32>;
@group(0) @binding(5) var<storage, read_write> result: array<u32>;

fn classify_vertex(index: u32) -> u32 {
    let first = starts[index];
    let degree = starts[index + 1u] - first;
    if (degree < 3u) { return 0u; }
    if (degree > 16u) { return 3u; }

    let owner = owners[index];
    var movable = true;
    var edges: array<vec2<u32>, 16>;
    for (var i = 0u; i < degree; i++) {
        let tri = triangles[incident[first + i]].xyz;
        var pair = tri.yz;
        if (tri.y == index) { pair = tri.zx; }
        if (tri.z == index) { pair = tri.xy; }
        if (pair.x == index || pair.y == index || pair.x == pair.y) {
            return 0u;
        }
        movable = movable && owners[pair.x] <= owner;
        edges[i] = pair;
    }
    // Follow the first matching successor. Returning for the first time
    // after degree steps proves distinct starts and one simple cycle.
    let origin = edges[0].x;
    var cursor = origin;
    for (var i = 0u; i < degree; i++) {
        var found = false;
        for (var j = 0u; j < degree; j++) {
            if (edges[j].x == cursor) {
                cursor = edges[j].y;
                found = true;
                break;
            }
        }
        if (!found) { return 0u; }
        if (cursor == origin) {
            if (i + 1u != degree) { return 0u; }
            return select(1u, 2u, movable);
        }
    }
    return 0u;
}

@compute @workgroup_size(64)
fn surface_links(@builtin(global_invocation_id) thread: vec3<u32>) {
    let index = thread.x + counts.pitch * thread.y;
    if (index < counts.vertices) {
        result[index] = classify_vertex(index);
    }
}

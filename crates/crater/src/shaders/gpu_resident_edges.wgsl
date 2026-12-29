// The edges of a mesh whose vertices are joined, in the order of their two
// vertices, with the triangles at each of them. No triangle uses a vertex twice.
struct Params {
    vertices: u32,
    triangles: u32,
    // Blocks of 256 vertices, and blocks of 256 of those.
    blocks: u32,
    tops: u32,
    // One over the unit of the positions, a power of two.
    inverse_unit: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> corners: array<u32>;
@group(0) @binding(2) var<storage, read_write> rows: array<atomic<u32>>;
// The rows of the sides, while the ones of the edges are made.
@group(0) @binding(3) var<storage, read> side_rows: array<u32>;
@group(0) @binding(4) var<storage, read_write> sums: array<u32>;
// The sides of the triangles, three times the triangle and the side. Each is in
// the row of its lower vertex.
@group(0) @binding(5) var<storage, read_write> entries: array<u32>;
@group(0) @binding(6) var<storage, read_write> total: atomic<u32>;
// The two vertices, then the first triangle and the number of triangles.
@group(0) @binding(7) var<storage, read_write> edges: array<vec4<u32>>;
// The triangle, its side, and 1 from the lower to the higher vertex, else 2.
@group(0) @binding(8) var<storage, read_write> incidents: array<vec4<u32>>;
// The edge of each side, four numbers for each triangle.
@group(0) @binding(9) var<storage, read_write> edge_ids: array<u32>;
@group(0) @binding(10) var<storage, read> offsets: array<u32>;
@group(0) @binding(11) var<storage, read> around: array<u32>;
@group(0) @binding(12) var<storage, read_write> output: array<u32>;
@group(0) @binding(13) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(14) var<storage, read_write> scaled: array<vec4<f32>>;

fn ends(side: u32) -> vec2<u32> {
    let first = side / 3u * 3u;
    return vec2<u32>(corners[side], corners[first + (side - first + 1u) % 3u]);
}

fn far_end(side: u32) -> u32 {
    let own = ends(side);
    return max(own.x, own.y);
}

fn after(a: u32, b: u32) -> bool {
    let x = far_end(a);
    let y = far_end(b);
    return x > y || (x == y && a > b);
}

@compute @workgroup_size(64)
fn count_sides(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let t = number(group, groups, local);
    if t >= params.triangles {
        return;
    }
    for (var side = 3u * t; side < 3u * t + 3u; side += 1u) {
        let own = ends(side);
        atomicAdd(&rows[params.vertices + min(own.x, own.y)], 1u);
    }
}

@compute @workgroup_size(64)
fn fill_sides(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let t = number(group, groups, local);
    if t >= params.triangles {
        return;
    }
    for (var side = 3u * t; side < 3u * t + 3u; side += 1u) {
        let own = ends(side);
        entries[atomicAdd(&rows[params.vertices + min(own.x, own.y)], 1u)] = side;
    }
}

@compute @workgroup_size(64)
fn sort_sides(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let v = number(group, groups, local);
    if v >= params.vertices {
        return;
    }
    let first = atomicLoad(&rows[v]);
    sort(first, atomicLoad(&rows[params.vertices + v]) - first);
}

@compute @workgroup_size(64)
fn count_edges(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let v = number(group, groups, local);
    if v >= params.vertices {
        return;
    }
    let start = side_rows[v];
    var count = 0u;
    var last = 0u;
    for (var i = start; i < side_rows[params.vertices + v]; i += 1u) {
        let end = far_end(entries[i]);
        if i == start || end != last {
            count += 1u;
        }
        last = end;
    }
    atomicStore(&rows[params.vertices + v], count);
    atomicAdd(&total, count);
}

@compute @workgroup_size(64)
fn write_edges(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let v = number(group, groups, local);
    if v >= params.vertices {
        return;
    }
    let start = side_rows[v];
    let end = side_rows[params.vertices + v];
    var edge = atomicLoad(&rows[v]);
    var i = start;
    while i < end {
        let far = far_end(entries[i]);
        let first = i;
        while i < end && far_end(entries[i]) == far {
            let side = entries[i];
            let t = side / 3u;
            let direction = select(2u, 1u, ends(side).x == v);
            incidents[i] = vec4<u32>(t, side - 3u * t, direction, 0u);
            edge_ids[4u * t + side - 3u * t] = edge;
            i += 1u;
        }
        edges[edge] = vec4<u32>(v, far, first, i - first);
        edge += 1u;
    }
}

// The triangle across each side, where the edge has two.
@compute @workgroup_size(64)
fn across(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let t = number(group, groups, local);
    if t >= params.triangles {
        return;
    }
    for (var side = 0u; side < 3u; side += 1u) {
        let edge = edges[edge_ids[4u * t + side]];
        var other = 0xffffffffu;
        if edge.w == 2u {
            let first = incidents[edge.z].x;
            other = select(first, incidents[edge.z + 1u].x, first == t);
        }
        output[3u * t + side] = other;
    }
}

// What the triangles around a vertex form: 1 for a closed fan, 2 for an open
// one, 0 for anything else, and 4 more where neighbours face opposite ways.
@compute @workgroup_size(64)
fn classify(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let v = number(group, groups, local);
    if v >= params.vertices {
        return;
    }
    let start = offsets[v];
    let count = offsets[v + 1u] - start;
    if count == 0u {
        output[v] = 0u;
        return;
    }
    var borders = 0u;
    var fan = true;
    var conflict = 0u;
    // Where the walk begins: at a border, if there is one.
    var t = around[start];
    var from_side = sides_at(t, v).x;
    for (var i = start; i < start + count; i += 1u) {
        let own = sides_at(around[i], v);
        for (var k = 0u; k < 2u; k += 1u) {
            let edge = edges[edge_ids[4u * around[i] + own[k]]];
            if edge.w == 1u {
                borders += 1u;
                t = around[i];
                from_side = own[k];
            } else if edge.w > 2u {
                fan = false;
            } else if incidents[edge.z].z == incidents[edge.z + 1u].z {
                conflict = 4u;
            }
        }
    }
    if !fan || (borders != 0u && borders != 2u) {
        output[v] = conflict;
        return;
    }
    // One walk must meet all of them.
    let first = t;
    var met = 0u;
    while met < count {
        met += 1u;
        let own = sides_at(t, v);
        let to_side = select(own.x, own.y, own.x == from_side);
        let edge = edges[edge_ids[4u * t + to_side]];
        if edge.w == 1u {
            break;
        }
        var next = incidents[edge.z];
        if next.x == t {
            next = incidents[edge.z + 1u];
        }
        if next.x == first {
            break;
        }
        t = next.x;
        from_side = next.y;
    }
    output[v] = conflict + select(0u, select(2u, 1u, borders == 0u), met == count);
}

// The two sides of a triangle that end at a vertex.
fn sides_at(t: u32, v: u32) -> vec2<u32> {
    if corners[3u * t] == v {
        return vec2<u32>(0u, 2u);
    }
    if corners[3u * t + 1u] == v {
        return vec2<u32>(0u, 1u);
    }
    return vec2<u32>(1u, 2u);
}

@compute @workgroup_size(64)
fn scale(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let v = number(group, groups, local);
    if v < params.vertices {
        scaled[v] = vec4<f32>(positions[v].xyz * params.inverse_unit, 0.0);
    }
}

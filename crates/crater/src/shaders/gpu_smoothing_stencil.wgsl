// Builds what `gpu_mesh_smoothing.wgsl` reads about a mesh that is only in
// GPU buffers: the sorted neighbours of every vertex, its class, and the
// neighbours along its boundary, conflicting or non-manifold edges. The same
// rules as `SmoothingStencil::build`, except that triangles without area are
// found in f32.
//
// `rows` has where the row of each vertex starts, then where it ends. A row
// first has every use of an edge, so that its class can be counted, and then
// only the neighbours. The rest of its room stays unused.
struct Params {
    vertices: u32,
    triangles: u32,
    // Blocks of 256 vertices, and blocks of 256 of those.
    blocks: u32,
    tops: u32,
    // The constraint of every class.
    constraints: array<vec4<u32>, 2>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> rows: array<atomic<u32>>;
// 1 used, 2 in a triangle without area; the class once `finish_rows` ran.
@group(0) @binding(4) var<storage, read_write> marks: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> neighbors: array<u32>;
// The sum of every block, then the sums of 256 blocks each.
@group(0) @binding(6) var<storage, read_write> sums: array<u32>;
@group(0) @binding(7) var<storage, read_write> feature_rows: array<u32>;
@group(0) @binding(8) var<storage, read_write> feature_neighbors: array<u32>;
@group(0) @binding(9) var<storage, read_write> constraints: array<u32>;

const GROUP: u32 = 64u;

fn number(group: vec3<u32>, groups: vec3<u32>, local: u32) -> u32 {
    return (group.x + group.y * groups.x) * GROUP + local;
}

fn without_area(corners: vec3<u32>) -> bool {
    if corners.x == corners.y || corners.y == corners.z || corners.z == corners.x {
        return true;
    }
    let a = positions[corners.x].xyz;
    var ab = positions[corners.y].xyz - a;
    var ac = positions[corners.z].xyz - a;
    let size = max(abs(ab), abs(ac));
    let largest = max(size.x, max(size.y, size.z));
    if largest == 0.0 {
        return true;
    }
    ab = ab / largest;
    ac = ac / largest;
    let bc = ac - ab;
    let normal = cross(ab, ac);
    let longest = max(dot(ab, ab), max(dot(ac, ac), dot(bc, bc)));
    return dot(normal, normal) <= longest * longest * 1.0e-12;
}

@compute @workgroup_size(64)
fn count_uses(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let t = number(group, groups, local);
    if t >= params.triangles {
        return;
    }
    let corners = vec3<u32>(indices[3u * t], indices[3u * t + 1u], indices[3u * t + 2u]);
    let mark = select(1u, 3u, without_area(corners));
    for (var i = 0u; i < 3u; i += 1u) {
        let here = corners[i];
        let next = corners[(i + 1u) % 3u];
        atomicOr(&marks[here], mark);
        if here != next {
            atomicAdd(&rows[params.vertices + here], 1u);
            atomicAdd(&rows[params.vertices + next], 1u);
        }
    }
}

@compute @workgroup_size(64)
fn sum_vertices(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let block = number(group, groups, local);
    if block >= params.blocks {
        return;
    }
    var sum = 0u;
    let end = min((block + 1u) * 256u, params.vertices);
    for (var v = block * 256u; v < end; v += 1u) {
        sum += atomicLoad(&rows[params.vertices + v]);
    }
    sums[block] = sum;
}

@compute @workgroup_size(64)
fn sum_blocks(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.tops {
        return;
    }
    var sum = 0u;
    let end = min((id.x + 1u) * 256u, params.blocks);
    for (var block = id.x * 256u; block < end; block += 1u) {
        sum += sums[block];
    }
    sums[params.blocks + id.x] = sum;
}

@compute @workgroup_size(1)
fn place_tops() {
    var start = 0u;
    for (var top = 0u; top < params.tops; top += 1u) {
        let size = sums[params.blocks + top];
        sums[params.blocks + top] = start;
        start += size;
    }
}

@compute @workgroup_size(64)
fn place_blocks(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.tops {
        return;
    }
    var start = sums[params.blocks + id.x];
    let end = min((id.x + 1u) * 256u, params.blocks);
    for (var block = id.x * 256u; block < end; block += 1u) {
        let size = sums[block];
        sums[block] = start;
        start += size;
    }
}

@compute @workgroup_size(64)
fn place_rows(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let block = number(group, groups, local);
    if block >= params.blocks {
        return;
    }
    var start = sums[block];
    let end = min((block + 1u) * 256u, params.vertices);
    for (var v = block * 256u; v < end; v += 1u) {
        let size = atomicLoad(&rows[params.vertices + v]);
        atomicStore(&rows[v], start);
        atomicStore(&rows[params.vertices + v], start);
        start += size;
    }
}

// The neighbour and, in the lowest bit, whether the edge comes from it.
@compute @workgroup_size(64)
fn fill_rows(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let t = number(group, groups, local);
    if t >= params.triangles {
        return;
    }
    for (var i = 0u; i < 3u; i += 1u) {
        let here = indices[3u * t + i];
        let next = indices[3u * t + (i + 1u) % 3u];
        if here != next {
            neighbors[atomicAdd(&rows[params.vertices + here], 1u)] = next << 1u;
            neighbors[atomicAdd(&rows[params.vertices + next], 1u)] = (here << 1u) | 1u;
        }
    }
}

fn sink(first: u32, start: u32, size: u32) {
    var at = start;
    let value = neighbors[first + at];
    loop {
        var child = 2u * at + 1u;
        if child >= size {
            break;
        }
        if child + 1u < size && neighbors[first + child + 1u] > neighbors[first + child] {
            child += 1u;
        }
        if neighbors[first + child] <= value {
            break;
        }
        neighbors[first + at] = neighbors[first + child];
        at = child;
    }
    neighbors[first + at] = value;
}

fn sort(first: u32, size: u32) {
    if size <= 32u {
        for (var i = 1u; i < size; i += 1u) {
            let value = neighbors[first + i];
            var at = i;
            while at > 0u {
                let before = neighbors[first + at - 1u];
                if before <= value {
                    break;
                }
                neighbors[first + at] = before;
                at -= 1u;
            }
            neighbors[first + at] = value;
        }
        return;
    }
    for (var i = size / 2u; i > 0u; i -= 1u) {
        sink(first, i - 1u, size);
    }
    for (var end = size - 1u; end > 0u; end -= 1u) {
        let largest = neighbors[first];
        neighbors[first] = neighbors[first + end];
        neighbors[first + end] = largest;
        sink(first, 0u, end);
    }
}

@compute @workgroup_size(64)
fn finish_rows(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let v = number(group, groups, local);
    if v >= params.vertices {
        return;
    }
    let first = atomicLoad(&rows[v]);
    let end = atomicLoad(&rows[params.vertices + v]);
    sort(first, end - first);
    // Edges and their first two neighbours by class: 1 boundary, 2 conflict,
    // 3 non-manifold, 0 any other.
    var found = array<u32, 4>();
    var ends = array<vec2<u32>, 4>();
    var out = first;
    var i = first;
    while i < end {
        let neighbor = neighbors[i] >> 1u;
        var uses = 0u;
        var arriving = 0u;
        while i < end && (neighbors[i] >> 1u) == neighbor {
            uses += 1u;
            arriving += neighbors[i] & 1u;
            i += 1u;
        }
        var kind = 0u;
        if uses == 1u {
            kind = 1u;
        } else if uses > 2u {
            kind = 3u;
        } else if arriving != 1u {
            kind = 2u;
        }
        if found[kind] < 2u {
            ends[kind][found[kind]] = neighbor;
        }
        found[kind] += 1u;
        neighbors[out] = neighbor;
        out += 1u;
    }
    atomicStore(&rows[params.vertices + v], out);
    var kind = 0u;
    let mark = atomicLoad(&marks[v]);
    if mark == 0u {
        kind = 5u;
    } else if (mark & 2u) != 0u {
        kind = 4u;
    } else if found[3] > 0u {
        kind = 3u;
    } else if found[2] > 0u {
        kind = 2u;
    } else if found[1] > 0u {
        kind = 1u;
    }
    atomicStore(&marks[v], kind);
    // Smoothing follows one or two such edges, so more are only counted.
    var features = 0u;
    if kind >= 1u && kind <= 3u {
        features = min(found[kind], 3u);
        feature_neighbors[2u * v] = ends[kind].x;
        feature_neighbors[2u * v + 1u] = ends[kind].y;
    }
    feature_rows[v] = 2u * v;
    feature_rows[params.vertices + v] = 2u * v + features;
}

@compute @workgroup_size(64)
fn constrain(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let v = number(group, groups, local);
    if v >= params.vertices {
        return;
    }
    let kind = atomicLoad(&marks[v]);
    constraints[v] = params.constraints[kind / 4u][kind % 4u];
}

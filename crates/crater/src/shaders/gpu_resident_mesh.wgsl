// Joins the vertices of a mesh in GPU buffers that are at the same place, and
// lists the triangles around each of them. The lowest vertex of a place
// stands for all of them.
struct Params {
    vertices: u32,
    triangles: u32,
    // Blocks of 256 vertices, and blocks of 256 of those.
    blocks: u32,
    tops: u32,
    // The size of the table, less one.
    mask: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
// Three numbers for each vertex.
@group(0) @binding(1) var<storage, read> source: array<u32>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> rows: array<atomic<u32>>;
// A vertex and one more, or zero.
@group(0) @binding(4) var<storage, read_write> table: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> joined: array<u32>;
@group(0) @binding(6) var<storage, read_write> sums: array<u32>;
@group(0) @binding(7) var<storage, read_write> positions: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> corners: array<u32>;
@group(0) @binding(9) var<storage, read_write> triangles: array<vec4<u32>>;
@group(0) @binding(10) var<storage, read_write> entries: array<u32>;
// The largest coordinate without its sign, and the number of triangles that
// joining turned into a line or a point.
@group(0) @binding(11) var<storage, read_write> found: array<atomic<u32>, 2>;
@group(0) @binding(12) var<storage, read> old_normals: array<f32>;
@group(0) @binding(13) var<storage, read_write> output: array<f32>;
// The new number of each triangle that stays, and the reverse.
@group(0) @binding(14) var<storage, read_write> kept: array<u32>;
@group(0) @binding(15) var<storage, read_write> origins: array<u32>;
@group(0) @binding(16) var<storage, read_write> kept_indices: array<u32>;

fn after(a: u32, b: u32) -> bool {
    return a > b;
}

fn collapsed(own: vec4<u32>) -> bool {
    return own.x == own.y || own.y == own.z || own.z == own.x;
}

// The bits of a place, with one kind of zero.
fn place(vertex: u32) -> vec3<u32> {
    let bits = vec3<u32>(source[3u * vertex], source[3u * vertex + 1u], source[3u * vertex + 2u]);
    return select(bits, vec3<u32>(0u), bits == vec3<u32>(0x80000000u));
}

fn mixed(value: u32) -> u32 {
    var x = value;
    x = (x ^ (x >> 16u)) * 0x85ebca6bu;
    x = (x ^ (x >> 13u)) * 0xc2b2ae35u;
    return x ^ (x >> 16u);
}

fn first_slot(bits: vec3<u32>) -> u32 {
    return mixed(mixed(mixed(bits.x) ^ bits.y) ^ bits.z) & params.mask;
}

@compute @workgroup_size(64)
fn put_vertices(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let v = number(group, groups, local);
    if v >= params.vertices {
        return;
    }
    let bits = place(v);
    positions[v] = vec4<f32>(bitcast<vec3<f32>>(bits), 0.0);
    let sizes = bits & vec3<u32>(0x7fffffffu);
    atomicMax(&found[0], max(sizes.x, max(sizes.y, sizes.z)));
    var slot = first_slot(bits);
    loop {
        var here = atomicLoad(&table[slot]);
        if here == 0u {
            let put = atomicCompareExchangeWeak(&table[slot], 0u, v + 1u);
            if put.exchanged {
                return;
            }
            here = put.old_value;
        }
        // The exchange may fail for no reason, and then the slot is tried again.
        if here != 0u {
            if all(place(here - 1u) == bits) {
                atomicMin(&table[slot], v + 1u);
                return;
            }
            slot = (slot + 1u) & params.mask;
        }
    }
}

@compute @workgroup_size(64)
fn join_vertices(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let v = number(group, groups, local);
    if v >= params.vertices {
        return;
    }
    let bits = place(v);
    var slot = first_slot(bits);
    loop {
        let here = atomicLoad(&table[slot]);
        // Every vertex is in the table.
        if here == 0u || all(place(here - 1u) == bits) {
            joined[v] = max(here, 1u) - 1u;
            return;
        }
        slot = (slot + 1u) & params.mask;
    }
}

@compute @workgroup_size(64)
fn count_corners(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let t = number(group, groups, local);
    if t >= params.triangles {
        return;
    }
    var own = vec4<u32>(0u);
    for (var i = 0u; i < 3u; i += 1u) {
        own[i] = joined[indices[3u * t + i]];
        corners[3u * t + i] = own[i];
        atomicAdd(&rows[params.vertices + own[i]], 1u);
    }
    triangles[t] = own;
    if collapsed(own) {
        atomicAdd(&found[1], 1u);
    }
}

@compute @workgroup_size(64)
fn fill_corners(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let t = number(group, groups, local);
    if t >= params.triangles {
        return;
    }
    for (var i = 0u; i < 3u; i += 1u) {
        entries[atomicAdd(&rows[params.vertices + corners[3u * t + i]], 1u)] = t;
    }
}

// Threads finish in any order, so the rows are sorted.
@compute @workgroup_size(64)
fn sort_corners(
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

// Three numbers for every vertex, from the row of the one that stands for it.
@compute @workgroup_size(64)
fn spread(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let v = number(group, groups, local);
    if v >= params.vertices {
        return;
    }
    let value = positions[joined[v]];
    for (var i = 0u; i < 3u; i += 1u) {
        output[3u * v + i] = value[i];
    }
}

fn old_normal(vertex: u32) -> vec3<f32> {
    return vec3<f32>(old_normals[3u * vertex], old_normals[3u * vertex + 1u], old_normals[3u * vertex + 2u]);
}

// The normal of every vertex after its place changed: from the triangles around
// it whose corner there had the same normal before, weighted by their area. So
// hard edges stay hard.
@compute @workgroup_size(64)
fn turn_normals(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let v = number(group, groups, local);
    if v >= params.vertices {
        return;
    }
    let old = old_normal(v);
    let here = joined[v];
    var sum = vec3<f32>(0.0);
    let end = atomicLoad(&rows[params.vertices + here]);
    for (var i = atomicLoad(&rows[here]); i < end; i += 1u) {
        let t = entries[i];
        for (var c = 0u; c < 3u; c += 1u) {
            if corners[3u * t + c] == here && dot(old_normal(indices[3u * t + c]), old) > 0.99 {
                let a = positions[corners[3u * t]].xyz;
                sum += cross(positions[corners[3u * t + 1u]].xyz - a, positions[corners[3u * t + 2u]].xyz - a);
            }
        }
    }
    // Squaring the area of a small triangle would leave the range of f32.
    let size = max(abs(sum.x), max(abs(sum.y), abs(sum.z)));
    let normal = select(old, normalize(sum / size), size > 0.0);
    for (var c = 0u; c < 3u; c += 1u) {
        output[3u * v + c] = normal[c];
    }
}

// The next two leave out the collapsed triangles. Here `params.vertices` is
// the number of triangles, and `rows` has one row for each.
@compute @workgroup_size(64)
fn mark_kept(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let t = number(group, groups, local);
    if t < params.vertices {
        atomicStore(&rows[params.vertices + t], select(1u, 0u, collapsed(triangles[t])));
    }
}

@compute @workgroup_size(64)
fn keep(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let t = number(group, groups, local);
    if t >= params.vertices {
        return;
    }
    if collapsed(triangles[t]) {
        kept[t] = 0xffffffffu;
        return;
    }
    let place = atomicLoad(&rows[t]);
    kept[t] = place;
    origins[place] = t;
    for (var i = 0u; i < 3u; i += 1u) {
        kept_indices[3u * place + i] = indices[3u * t + i];
    }
}

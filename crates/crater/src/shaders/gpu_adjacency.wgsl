// Experimental exact incidence builder. No atomic arrival order participates
// in ranking: every radix partition uses an inclusive, deterministic scan.
struct Params { n: u32, capacity: u32, bit: u32, component: u32,
    base: u32, parent: u32, count: u32, dispatch_x: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> triangles: array<u32>;
@group(0) @binding(2) var<storage, read_write> source: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> destination: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> prefix: array<u32>;
@group(0) @binding(5) var<storage, read_write> edges: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> offsets: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> faces: array<u32>;
@group(0) @binding(8) var<storage, read_write> status: array<u32>;
var<workgroup> scan_values: array<u32, 128>;
fn group_index(g: vec3<u32>) -> u32 { return g.x + g.y * p.dispatch_x; }
fn index(g: vec3<u32>, lane: u32) -> u32 { return group_index(g) * 128u + lane; }

@compute @workgroup_size(128)
fn emit(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = index(g, lane);
    if i >= p.n { return; }
    let f = i / 3u;
    let local = i % 3u;
    let a = triangles[f * 3u + local];
    let b = triangles[f * 3u + (local + 1u) % 3u];
    source[i] = vec4<u32>(min(a,b), max(a,b), f, local);
}
@compute @workgroup_size(128)
fn digit_flags(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = index(g, lane);
    if i < p.n { prefix[i] = select(0u, 1u, ((source[i][p.component] >> p.bit) & 1u) == 0u); }
}
@compute @workgroup_size(128)
fn scan_blocks(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = index(g, lane);
    scan_values[lane] = 0u;
    if i < p.count { scan_values[lane] = prefix[p.base + i]; }
    workgroupBarrier();
    for (var step = 1u; step < 128u; step *= 2u) {
        var add = 0u;
        if lane >= step { add = scan_values[lane - step]; }
        workgroupBarrier();
        scan_values[lane] += add;
        workgroupBarrier();
    }
    if i < p.count { prefix[p.base + i] = scan_values[lane]; }
    if lane == 127u && group_index(g) < (p.count + 127u) / 128u {
        prefix[p.parent + group_index(g)] = scan_values[127];
    }
}
@compute @workgroup_size(128)
fn add_parents(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = index(g, lane);
    if i < p.count && i / 128u > 0u { prefix[p.base + i] += prefix[p.parent + i / 128u - 1u]; }
}
@compute @workgroup_size(128)
fn radix_scatter(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = index(g, lane);
    if i >= p.n { return; }
    let r = source[i];
    let zeros = prefix[p.n - 1u];
    var output_index = zeros + i - prefix[i];
    if ((r[p.component] >> p.bit) & 1u) == 0u { output_index = prefix[i] - 1u; }
    destination[output_index] = r;
}
@compute @workgroup_size(128)
fn edge_flags(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = index(g, lane);
    if i >= p.n { return; }
    var flag = 1u;
    if i > 0u { flag = select(0u, 1u, any(source[i].xy != source[i-1u].xy)); }
    prefix[i] = flag;
}
@compute @workgroup_size(1)
fn finalize() {
    var count = 0u;
    if p.n > 0u { count = prefix[p.n - 1u]; }
    status[0] = select(1u, 2u, count > p.capacity);
    status[1] = count;
    status[2] = p.n;
    status[3] = p.capacity;
    if count <= p.capacity { offsets[count] = vec2<u32>(p.n, 0u); }
}
@compute @workgroup_size(128)
fn pack(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = index(g, lane);
    if status[0] != 1u || i >= p.n { return; }
    let edge = prefix[i] - 1u;
    faces[i] = source[i].z;
    var first = i == 0u;
    if i > 0u { first = prefix[i] != prefix[i - 1u]; }
    if first { edges[edge] = source[i].xy; offsets[edge] = vec2<u32>(i, 0u); }
}

// Bucketed exact incidence ordering. Uses are bucketed by their lower vertex
// with atomics, then every use computes its exact rank inside its bucket by
// (upper vertex, source use index). The rank is a total order, so the result
// is independent of atomic arrival order and identical to the stable radix
// path. Shares the bind group layout of `gpu_adjacency.wgsl`.
struct Params { n: u32, capacity: u32, bit: u32, component: u32,
    base: u32, parent: u32, count: u32, dispatch_x: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> triangles: array<u32>;
@group(0) @binding(2) var<storage, read_write> source: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> destination: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> prefix: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> edges: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> offsets: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> faces: array<u32>;
@group(0) @binding(8) var<storage, read_write> status: array<u32>;
fn index(g: vec3<u32>, lane: u32) -> u32 { return (g.x + g.y * p.dispatch_x) * 128u + lane; }
fn edge_use(i: u32) -> vec4<u32> {
    let f = i / 3u;
    let local = i % 3u;
    let a = triangles[f * 3u + local];
    let b = triangles[f * 3u + (local + 1u) % 3u];
    return vec4<u32>(min(a, b), max(a, b), f, local);
}

// `count` holds the vertex count for vertex-sized stages.
@compute @workgroup_size(128)
fn bucket_clear(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let v = index(g, lane);
    if v < p.count { atomicStore(&prefix[v], 0u); }
}
@compute @workgroup_size(128)
fn bucket_count(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = index(g, lane);
    if i >= p.n { return; }
    let f = i / 3u;
    let local = i % 3u;
    let a = triangles[f * 3u + local];
    let b = triangles[f * 3u + (local + 1u) % 3u];
    atomicAdd(&prefix[min(a, b)], 1u);
}
// After the inclusive vertex scan prefix[v] is the end of bucket v. Filling
// from the end leaves prefix[v] at the start of bucket v.
@compute @workgroup_size(128)
fn bucket_scatter(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = index(g, lane);
    if i >= p.n { return; }
    let r = edge_use(i);
    let slot = atomicSub(&prefix[r.x], 1u) - 1u;
    destination[slot] = r;
}
@compute @workgroup_size(128)
fn bucket_rank(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let q = index(g, lane);
    if q >= p.n { return; }
    let r = destination[q];
    let start = atomicLoad(&prefix[r.x]);
    var end = p.n;
    if r.x + 1u < p.count { end = atomicLoad(&prefix[r.x + 1u]); }
    let order = r.z * 3u + r.w;
    var rank = 0u;
    for (var j = start; j < end; j++) {
        let other = destination[j];
        let less = other.y < r.y || (other.y == r.y && other.z * 3u + other.w < order);
        rank += select(0u, 1u, less);
    }
    source[start + rank] = r;
}

// Fused path for sources of at most SMALL_COUNT uses and vertices: one
// workgroup runs bucket clear, count, vertex scan, scatter and rank, then the
// edge flags, their scan, finalize and pack of `gpu_adjacency.wgsl`, with
// barriers between the stages. Same ranks and outputs.
const SMALL_COUNT: u32 = 4096u;
const SMALL_PER_THREAD: u32 = 16u;
var<workgroup> small_scan: array<u32, 256>;

fn small_inclusive_scan(lane: u32, value: u32) -> u32 {
    small_scan[lane] = value;
    workgroupBarrier();
    for (var offset = 1u; offset < 256u; offset *= 2u) {
        var add = 0u;
        if lane >= offset {
            add = small_scan[lane - offset];
        }
        workgroupBarrier();
        small_scan[lane] += add;
        workgroupBarrier();
    }
    return small_scan[lane];
}

fn same_edge_as_previous(i: u32) -> bool {
    return i > 0u && all(source[i].xy == source[i - 1u].xy);
}

@compute @workgroup_size(256)
fn small_all(@builtin(local_invocation_index) lane: u32) {
    let n = p.n;
    let vertices = p.count;
    for (var v = lane; v < vertices; v += 256u) {
        atomicStore(&prefix[v], 0u);
    }
    storageBarrier();
    for (var i = lane; i < n; i += 256u) {
        atomicAdd(&prefix[edge_use(i).x], 1u);
    }
    storageBarrier();
    // Inclusive scan of the bucket sizes; thread `lane` owns 16 vertices.
    let first_vertex = lane * SMALL_PER_THREAD;
    var sum = 0u;
    for (var k = 0u; k < SMALL_PER_THREAD; k += 1u) {
        if first_vertex + k < vertices {
            sum += atomicLoad(&prefix[first_vertex + k]);
        }
    }
    var running = small_inclusive_scan(lane, sum) - sum;
    for (var k = 0u; k < SMALL_PER_THREAD; k += 1u) {
        if first_vertex + k < vertices {
            running += atomicLoad(&prefix[first_vertex + k]);
            atomicStore(&prefix[first_vertex + k], running);
        }
    }
    storageBarrier();
    for (var i = lane; i < n; i += 256u) {
        let r = edge_use(i);
        let slot = atomicSub(&prefix[r.x], 1u) - 1u;
        destination[slot] = r;
    }
    storageBarrier();
    for (var q = lane; q < n; q += 256u) {
        let r = destination[q];
        let start = atomicLoad(&prefix[r.x]);
        var end = n;
        if r.x + 1u < vertices {
            end = atomicLoad(&prefix[r.x + 1u]);
        }
        let order = r.z * 3u + r.w;
        var rank = 0u;
        for (var j = start; j < end; j++) {
            let other = destination[j];
            let less = other.y < r.y || (other.y == r.y && other.z * 3u + other.w < order);
            rank += select(0u, 1u, less);
        }
        source[start + rank] = r;
    }
    storageBarrier();
    // Edge numbering: thread `lane` owns 16 sorted uses.
    let first_use = lane * SMALL_PER_THREAD;
    var starts = 0u;
    for (var k = 0u; k < SMALL_PER_THREAD; k += 1u) {
        let i = first_use + k;
        if i < n && !same_edge_as_previous(i) {
            starts += 1u;
        }
    }
    let inclusive = small_inclusive_scan(lane, starts);
    let count = small_scan[255];
    let fits = count <= p.capacity;
    if lane == 0u {
        status[0] = select(2u, 1u, fits);
        status[1] = count;
        status[2] = n;
        status[3] = p.capacity;
        if fits {
            offsets[count] = vec2<u32>(n, 0u);
        }
    }
    if fits {
        var edge = inclusive - starts;
        for (var k = 0u; k < SMALL_PER_THREAD; k += 1u) {
            let i = first_use + k;
            if i < n {
                let r = source[i];
                faces[i] = r.z;
                if !same_edge_as_previous(i) {
                    edges[edge] = r.xy;
                    offsets[edge] = vec2<u32>(i, 0u);
                    edge += 1u;
                }
            }
        }
    }
}

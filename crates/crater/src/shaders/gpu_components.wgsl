// Connected triangle components with the CPU `MeshComponents` labels.
// Lock-free union-find: a union hooks the larger root under the smaller with
// a compare-exchange, and path halving only moves a parent to an ancestor, so
// parent[x] <= x always holds. Every component's root is therefore its lowest
// triangle index. Ranking the roots in index order (block scan of root flags)
// gives exactly the CPU's IDs, which are assigned in order of each
// component's first triangle. Passes, one dispatch each:
//   init, union_edges | union_vertices, flatten, count_roots, scan_blocks,
//   rank_roots, relabel.
// Sources of at most SMALL_TRIANGLES triangles instead run all of them in one
// workgroup (small_edges | small_vertices), with barriers between stages.
struct Edge {
    vertices: vec2<u32>,
    incident_offset: u32,
    incident_count: u32,
}

@group(0) @binding(0) var<storage, read_write> parent: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read> edges: array<Edge>;
@group(0) @binding(2) var<storage, read> edge_incidents: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> vertex_offsets: array<u32>;
@group(0) @binding(4) var<storage, read> vertex_triangles: array<u32>;
// The root of each triangle, then its component ID.
@group(0) @binding(5) var<storage, read_write> labels: array<u32>;
// Roots per block of 1024 triangles, scanned in place; the last entry is the
// component count.
@group(0) @binding(6) var<storage, read_write> block_roots: array<u32>;
@group(0) @binding(7) var<storage, read_write> component_sizes: array<atomic<u32>>;
// Source triangles, padded to vec4.
@group(0) @binding(8) var<storage, read> triangles: array<vec4<u32>>;

const BLOCK: u32 = 1024u;

fn thread_index(workgroup_id: vec3<u32>, workgroups: vec3<u32>, local: u32) -> u32 {
    return (workgroup_id.x + workgroup_id.y * workgroups.x) * 256u + local;
}

fn find(start: u32) -> u32 {
    var x = start;
    loop {
        let p = atomicLoad(&parent[x]);
        if p == x {
            break;
        }
        let g = atomicLoad(&parent[p]);
        if g != p {
            // Path halving; losing the race is harmless.
            atomicCompareExchangeWeak(&parent[x], p, g);
        }
        x = g;
    }
    return x;
}

fn unite(a: u32, b: u32) {
    var ra = find(a);
    var rb = find(b);
    loop {
        if ra == rb {
            return;
        }
        let low = min(ra, rb);
        let high = max(ra, rb);
        let result = atomicCompareExchangeWeak(&parent[high], high, low);
        if result.exchanged {
            return;
        }
        // `high` gained a parent meanwhile (or the weak exchange failed).
        ra = find(low);
        rb = find(high);
    }
}

@compute @workgroup_size(256)
fn init(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let t = thread_index(workgroup_id, workgroups, local);
    if t < arrayLength(&parent) {
        atomicStore(&parent[t], t);
        atomicStore(&component_sizes[t], 0u);
    }
}

// Edge connectivity: every triangle on a non-collapsed edge (all occurrences
// retained, so non-manifold edges join all of theirs).
@compute @workgroup_size(256)
fn union_edges(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let e = thread_index(workgroup_id, workgroups, local);
    if e < arrayLength(&edges) {
        union_edge(e);
    }
}

// Vertex connectivity: every triangle on a shared vertex. Each triangle
// joins, through each corner, the first (lowest) triangle of that vertex's
// incidence list, which lists every corner. That is the same set of unions
// as looping over each vertex's list, but a thread does at most three, so a
// high-valence pole no longer serializes one thread. (Running the edge
// unions and a root compression first, so most of these find equal roots,
// was slower: Giant 2.24 vs 1.72 ms.)
fn union_corners(t: u32) {
    let triangle = triangles[t];
    for (var k = 0u; k < 3u; k += 1u) {
        let first = vertex_triangles[vertex_offsets[triangle[k]]];
        if first != t {
            unite(first, t);
        }
    }
}

fn union_edge(e: u32) {
    let edge = edges[e];
    if edge.vertices.x == edge.vertices.y || edge.incident_count < 2u {
        return;
    }
    let first = edge_incidents[edge.incident_offset].x;
    for (var i = 1u; i < edge.incident_count; i += 1u) {
        unite(first, edge_incidents[edge.incident_offset + i].x);
    }
}

@compute @workgroup_size(256)
fn union_vertices(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let t = thread_index(workgroup_id, workgroups, local);
    if t < arrayLength(&parent) {
        union_corners(t);
    }
}

@compute @workgroup_size(256)
fn flatten(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let t = thread_index(workgroup_id, workgroups, local);
    if t < arrayLength(&labels) {
        labels[t] = find(t);
    }
}

var<workgroup> scan: array<u32, 256>;

// Inclusive Hillis-Steele scan of one value per thread.
fn workgroup_inclusive_scan(local: u32, value: u32) -> u32 {
    scan[local] = value;
    workgroupBarrier();
    for (var offset = 1u; offset < 256u; offset *= 2u) {
        var add = 0u;
        if local >= offset {
            add = scan[local - offset];
        }
        workgroupBarrier();
        scan[local] += add;
        workgroupBarrier();
    }
    return scan[local];
}

fn root_flags(block: u32, local: u32) -> vec4<u32> {
    var flags = vec4<u32>(0u);
    for (var k = 0u; k < 4u; k += 1u) {
        let t = block * BLOCK + local * 4u + k;
        if t < arrayLength(&labels) && labels[t] == t {
            flags[k] = 1u;
        }
    }
    return flags;
}

@compute @workgroup_size(256)
fn count_roots(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    let flags = root_flags(block, local);
    let total = workgroup_inclusive_scan(local, flags.x + flags.y + flags.z + flags.w);
    if local == 255u && block + 1u < arrayLength(&block_roots) {
        block_roots[block] = total;
    }
}

// One workgroup: exclusive scan of the block counts, total at the end.
@compute @workgroup_size(256)
fn scan_blocks(@builtin(local_invocation_index) local: u32) {
    let blocks = arrayLength(&block_roots) - 1u;
    let per_thread = (blocks + 255u) / 256u;
    let first = local * per_thread;
    var sum = 0u;
    for (var i = first; i < min(first + per_thread, blocks); i += 1u) {
        sum += block_roots[i];
    }
    let inclusive = workgroup_inclusive_scan(local, sum);
    var running = inclusive - sum;
    for (var i = first; i < min(first + per_thread, blocks); i += 1u) {
        let count = block_roots[i];
        block_roots[i] = running;
        running += count;
    }
    if local == 255u {
        block_roots[blocks] = inclusive;
    }
}

// A root's component ID replaces its parent entry (labels keep the root).
@compute @workgroup_size(256)
fn rank_roots(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    let flags = root_flags(block, local);
    let count = flags.x + flags.y + flags.z + flags.w;
    var rank = block_roots[block] + workgroup_inclusive_scan(local, count) - count;
    for (var k = 0u; k < 4u; k += 1u) {
        if flags[k] == 1u {
            atomicStore(&parent[block * BLOCK + local * 4u + k], rank);
            rank += 1u;
        }
    }
}

@compute @workgroup_size(256)
fn relabel(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let t = thread_index(workgroup_id, workgroups, local);
    if t < arrayLength(&labels) {
        let component = atomicLoad(&parent[labels[t]]);
        labels[t] = component;
        atomicAdd(&component_sizes[component], 1u);
    }
}

// Fused path: one workgroup runs every stage of a source with at most
// SMALL_TRIANGLES triangles. Same unions, roots and ranks as the passes
// above, so the labels are identical.
const SMALL_TRIANGLES: u32 = 4096u;
const SMALL_PER_THREAD: u32 = 16u;

fn small_init(local: u32, n: u32) {
    for (var t = local; t < n; t += 256u) {
        atomicStore(&parent[t], t);
        atomicStore(&component_sizes[t], 0u);
    }
}

fn small_finish(local: u32, n: u32) {
    for (var t = local; t < n; t += 256u) {
        labels[t] = find(t);
    }
    storageBarrier();
    // Thread `local` ranks the roots among triangles
    // [local * 16, local * 16 + 16).
    let first = local * SMALL_PER_THREAD;
    var count = 0u;
    for (var k = 0u; k < SMALL_PER_THREAD; k += 1u) {
        let t = first + k;
        if t < n && labels[t] == t {
            count += 1u;
        }
    }
    let inclusive = workgroup_inclusive_scan(local, count);
    var rank = inclusive - count;
    for (var k = 0u; k < SMALL_PER_THREAD; k += 1u) {
        let t = first + k;
        if t < n && labels[t] == t {
            atomicStore(&parent[t], rank);
            rank += 1u;
        }
    }
    if local == 255u {
        block_roots[arrayLength(&block_roots) - 1u] = inclusive;
    }
    storageBarrier();
    for (var t = local; t < n; t += 256u) {
        let component = atomicLoad(&parent[labels[t]]);
        labels[t] = component;
        atomicAdd(&component_sizes[component], 1u);
    }
}

@compute @workgroup_size(256)
fn small_edges(@builtin(local_invocation_index) local: u32) {
    let n = arrayLength(&labels);
    small_init(local, n);
    storageBarrier();
    for (var e = local; e < arrayLength(&edges); e += 256u) {
        union_edge(e);
    }
    storageBarrier();
    small_finish(local, n);
}

@compute @workgroup_size(256)
fn small_vertices(@builtin(local_invocation_index) local: u32) {
    let n = arrayLength(&labels);
    small_init(local, n);
    storageBarrier();
    for (var t = local; t < n; t += 256u) {
        union_corners(t);
    }
    storageBarrier();
    small_finish(local, n);
}

struct SortParams { count: u32, width: u32, k: u32, j: u32 }
@group(0) @binding(0) var<storage, read_write> keys: array<vec2<u32>>;
@group(0) @binding(1) var<uniform> config: SortParams;
@group(0) @binding(2) var<storage, read> candidates: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> b_triangles: array<vec4<u32>>;
struct Disposition { accepted: atomic<u32>, undecided: atomic<u32> }
@group(0) @binding(4) var<storage, read_write> disposition: Disposition;

@compute @workgroup_size(64)
fn pack(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = id.x + id.y * groups.x * 64u;
    if i >= config.width { return; }
    var key = vec2<u32>(0xffffffffu);
    if i < config.count {
        let word = candidates[i];
        var result = 1u;
        if (word.x & 0x80000000u) == 0u { result = resolve(word.x, word.y); }
        if result == 1u {
            key = vec2<u32>(word.x & 0x7fffffffu, b_triangles[word.y].w);
            atomicAdd(&disposition.accepted, 1u);
        } else if result == 2u {
            atomicAdd(&disposition.undecided, 1u);
        }
    }
    keys[i] = key;
}

@compute @workgroup_size(64)
fn sort_step(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = id.x + id.y * groups.x * 64u;
    let other = i ^ config.j;
    if i >= config.width || other <= i { return; }
    let a = keys[i];
    let b = keys[other];
    let less = a.x < b.x || (a.x == b.x && a.y < b.y);
    let ascending = (i & config.k) == 0u;
    if less != ascending {
        keys[i] = b;
        keys[other] = a;
    }
}


var<workgroup> tile: array<vec2<u32>, 256>;

fn tile_step(lane: u32, base: u32, k: u32, j: u32) {
    // Each invocation takes two disjoint comparisons. The kernel keeps
    // the same 64-thread minimum as the existing candidate traversal.
    for (var pair = lane; pair < 128u; pair += 64u) {
        let left = (pair / j) * (2u * j) + pair % j;
        let right = left + j;
        let a = tile[left];
        let b = tile[right];
        let less = a.x < b.x || (a.x == b.x && a.y < b.y);
        let ascending = ((base + left) & k) == 0u;
        if less != ascending {
            tile[left] = b;
            tile[right] = a;
        }
    }
    workgroupBarrier();
}

// Sort a 256-pair tile entirely in shared memory, or finish the lower
// eight compare-exchange strides of a wider merge after its global steps.
@compute @workgroup_size(64)
fn sort_tile(@builtin(workgroup_id) group: vec3<u32>,
             @builtin(num_workgroups) groups: vec3<u32>,
             @builtin(local_invocation_index) lane: u32) {
    let base = (group.x + group.y * groups.x) * 256u;
    if base >= config.width { return; }
    let offset = 4u * lane;
    for (var half = 0u; half < 4u; half++) {
        let i = base + offset + half;
        var key = vec2<u32>(0xffffffffu);
        if i < config.width { key = keys[i]; }
        tile[offset + half] = key;
    }
    workgroupBarrier();
    if config.k == 0u {
        for (var k = 2u; k <= min(config.width, 256u); k *= 2u) {
            for (var j = k / 2u; j > 0u; j /= 2u) {
                tile_step(lane, base, k, j);
            }
        }
    } else {
        for (var j = 128u; j > 0u; j /= 2u) {
            tile_step(lane, base, config.k, j);
        }
    }
    for (var half = 0u; half < 4u; half++) {
        let i = base + offset + half;
        if i < config.width { keys[i] = tile[offset + half]; }
    }
}


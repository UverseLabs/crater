// Rows of different lengths, one for each vertex, made on the GPU. The shader
// before this declares `params`, `rows` (first where each row starts, then
// where it ends), `sums` (the sum of every block of 256 vertices, then the sums
// of 256 blocks each), `entries`, and `after` for their order. It counts into the ends, and the steps
// here turn the counts into places.
const GROUP: u32 = 64u;

fn number(group: vec3<u32>, groups: vec3<u32>, local: u32) -> u32 {
    return (group.x + group.y * groups.x) * GROUP + local;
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

fn sink(first: u32, start: u32, size: u32) {
    var at = start;
    let value = entries[first + at];
    loop {
        var child = 2u * at + 1u;
        if child >= size {
            break;
        }
        if child + 1u < size && after(entries[first + child + 1u], entries[first + child]) {
            child += 1u;
        }
        if !after(entries[first + child], value) {
            break;
        }
        entries[first + at] = entries[first + child];
        at = child;
    }
    entries[first + at] = value;
}

fn sort(first: u32, size: u32) {
    if size <= 32u {
        for (var i = 1u; i < size; i += 1u) {
            let value = entries[first + i];
            var at = i;
            while at > 0u {
                let before = entries[first + at - 1u];
                if !after(before, value) {
                    break;
                }
                entries[first + at] = before;
                at -= 1u;
            }
            entries[first + at] = value;
        }
        return;
    }
    for (var i = size / 2u; i > 0u; i -= 1u) {
        sink(first, i - 1u, size);
    }
    for (var end = size - 1u; end > 0u; end -= 1u) {
        let largest = entries[first];
        entries[first] = entries[first + end];
        entries[first + end] = largest;
        sink(first, 0u, end);
    }
}

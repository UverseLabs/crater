// One thread per source-order triangle: screens the pairs with every later
// triangle sharing a vertex index (offset_exact::TriangleAdjacency::
// for_each_later_neighbor's enumeration) and appends the uncertain ones.
@compute @workgroup_size(64)
fn adjacent_screen(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let index = (workgroup_id.x + workgroup_id.y * workgroups.x) * 64u + local;
    if index >= params.triangle_count {
        return;
    }
    let own = vec3<u32>(source_triangles[3u * index], source_triangles[3u * index + 1u],
        source_triangles[3u * index + 2u]);
    let a0 = positions[own.x].xyz;
    let a1 = positions[own.y].xyz;
    let a2 = positions[own.z].xyz;
    for (var corner = 0u; corner < 3u; corner += 1u) {
        let pivot = own[corner];
        // A vertex repeated at an earlier corner is walked once.
        if (corner >= 1u && own.x == pivot) || (corner == 2u && own.y == pivot) {
            continue;
        }
        let end = incidence_offsets[pivot + 1u];
        var previous = 0xffffffffu;
        for (var k = incidence_offsets[pivot]; k < end; k += 1u) {
            let other = incidence[k];
            if other <= index || other == previous {
                continue;
            }
            previous = other;
            let theirs = vec3<u32>(source_triangles[3u * other],
                source_triangles[3u * other + 1u], source_triangles[3u * other + 2u]);
            // Visited already through an earlier shared corner.
            if (corner >= 1u && any(theirs == vec3<u32>(own.x)))
                || (corner == 2u && any(theirs == vec3<u32>(own.y))) {
                continue;
            }
            let b0 = positions[theirs.x].xyz;
            let b1 = positions[theirs.y].xyz;
            let b2 = positions[theirs.z].xyz;
            if !certified_no_contact(a0, a1, a2, b0, b1, b2) {
                let slot = atomicAdd(&counts[2], 1u);
                if slot < params.adjacent_capacity {
                    adjacent_pairs[slot] = vec2<u32>(index, other);
                }
            }
        }
    }
}

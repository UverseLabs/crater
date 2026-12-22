// Serial ordered traversal matches connect_cycles_into. Input segments are sorted by
// (low point ID, high point ID, source face). Disjoint cycles therefore have strictly
// ascending first point IDs and need no additional polyline sort.
struct LinkParams { nx_ny: vec4<u32>, nz_offset: vec4<u32>, counts: vec4<u32> }
@group(0) @binding(0) var<storage, read_write> output: array<u32>;
@group(0) @binding(1) var<storage, read_write> scratch: array<u32>;
@group(0) @binding(2) var<uniform> params: LinkParams;

@compute @workgroup_size(1)
fn link_cycles() {
    let n = params.counts.x;
    let segments = 8u + 8u*n;
    let descriptors = segments + 3u*n;
    let points = descriptors + 2u*n;
    let trails = points + 2u*n;
    // Scratch uses zero as sentinel and stores segment ID plus one.
    output[0] = 1u;
    output[1] = n;
    output[2] = n;
    output[4] = params.counts.y - n - output[5];
    for (var s = 0u; s < n; s++) {
        let a = output[8u + 8u*s + 6u];
        let b = output[8u + 8u*s + 7u];
        if a >= b || b >= params.counts.z { return; }
        let o = segments + 3u*s;
        let p = output[o];
        let q = output[o + 1u];
        if p >= q || q >= n || output[o + 2u] >= params.counts.y { return; }
        for (var k = 0u; k < 2u; k++) {
            let slot = 2u * output[o+k];
            if scratch[slot] == 0u { scratch[slot] = s+1u; }
            else if scratch[slot+1u] == 0u { scratch[slot+1u] = s+1u; }
            else { return; }
        }
    }
    var paths = 0u;
    var used = 0u;
    for (var s = 0u; s < n; s++) {
        if scratch[2u*n+s] != 0u { continue; }
        var current = s;
        let start = output[segments + 3u*s];
        var at = start;
        let first = used;
        output[points + used + paths] = start;
        loop {
            if used >= n || scratch[2u*n+current] != 0u { return; }
            scratch[2u*n+current] = 1u;
            output[trails+used] = current;
            let p = output[segments+3u*current];
            let q = output[segments+3u*current+1u];
            at = select(p, q, at == p);
            used++;
            output[points + used + paths] = at;
            if at == start { break; }
            let a = scratch[2u*at];
            let b = scratch[2u*at+1u];
            if a == 0u || b == 0u { return; }
            current = select(a,b,a == current+1u)-1u;
        }
        output[descriptors+2u*paths] = first;
        output[descriptors+2u*paths+1u] = used-first;
        paths++;
    }
    output[3] = paths;
    output[0] = 0u;
}

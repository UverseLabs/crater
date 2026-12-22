// One workgroup traces regular directed boundary cycles. An unsupported result
// goes through the existing general repair implementation.
@group(0) @binding(0) var<storage, read> counts: array<u32>;
@group(0) @binding(1) var<storage, read> edges: array<u32>;
@group(0) @binding(2) var<storage, read_write> paths: array<u32>;

const CAP: u32 = 128u;
const OFFSETS: u32 = 4u;
const VERTICES: u32 = OFFSETS + CAP + 1u;
var<workgroup> sources: array<u32, CAP>;
var<workgroup> targets: array<u32, CAP>;
var<workgroup> successor: array<u32, CAP>;
var<workgroup> visited: array<u32, CAP>;
var<workgroup> irregular: atomic<u32>;

@compute @workgroup_size(64)
fn trace(@builtin(local_invocation_index) lane: u32) {
    let uses = counts[3];
    let n = min(min(uses, CAP), arrayLength(&edges) / 3u);
    for (var i = lane; i < n; i += 64u) {
        sources[i] = edges[3u * i];
        targets[i] = edges[3u * i + 1u];
    }
    workgroupBarrier();

    for (var i = lane; i < n; i += 64u) {
        var outgoing = 0u;
        var incoming = 0u;
        for (var j = 0u; j < n; j++) {
            if sources[j] == targets[i] {
                successor[i] = j;
                outgoing++;
            }
            if targets[j] == sources[i] { incoming++; }
        }
        if outgoing != 1u || incoming != 1u { atomicStore(&irregular, 1u); }
    }
    workgroupBarrier();

    if lane != 0u { return; }
    paths[0] = 0u;
    if counts[8] != 0u || uses != n || atomicLoad(&irregular) != 0u { return; }

    // Every vertex has exactly one incoming and one outgoing edge. Directed
    // cycles are disjoint, hence their distinct least vertex IDs determine
    // the same lexicographic order as the CPU's rotated and sorted cycles.
    var written = 0u;
    var loops = 0u;
    while written < n {
        var start = n;
        var lowest = 0xffffffffu;
        for (var i = 0u; i < n; i++) {
            if visited[i] == 0u && (start == n || sources[i] < lowest) {
                start = i;
                lowest = sources[i];
            }
        }
        paths[OFFSETS + loops] = written;
        var current = start;
        loop {
            visited[current] = 1u;
            paths[VERTICES + written] = sources[current];
            written++;
            current = successor[current];
            if current == start { break; }
        }
        loops++;
    }
    paths[OFFSETS + loops] = written;
    paths[1] = n;
    paths[2] = loops;
    paths[3] = 0u; // open trails
    paths[0] = 1u;
}

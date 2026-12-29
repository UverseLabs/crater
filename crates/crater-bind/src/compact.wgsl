// Writes the triangles whose bit is set, in their order.
struct Parameters { triangles: u32, first: u32, reversed: u32, words: u32 }
@group(0) @binding(0) var<uniform> p: Parameters;
@group(0) @binding(1) var<storage, read> selection: array<u32>;
@group(0) @binding(2) var<storage, read> drawn: array<u32>;
@group(0) @binding(3) var<storage, read_write> indices: array<u32>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let t = id.x + id.y * 65535u * 128u;
    if t >= p.triangles { return; }
    let word = selection[t >> 5u];
    let bit = 1u << (t & 31u);
    if (word & bit) == 0u { return; }
    let to = 3u * (selection[p.words + (t >> 5u)] + countOneBits(word & (bit - 1u)));
    let turn = u32(t >= p.first && p.reversed == 1u);
    indices[to] = drawn[3u * t];
    indices[to + 1u] = drawn[3u * t + 1u + turn];
    indices[to + 2u] = drawn[3u * t + 2u - turn];
}

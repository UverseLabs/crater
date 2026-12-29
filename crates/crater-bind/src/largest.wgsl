// The largest number of a buffer without its sign, as the bits of a float.
// Everything that is no number is larger than all numbers.
struct Parameters { count: u32 }
@group(0) @binding(0) var<uniform> p: Parameters;
@group(0) @binding(1) var<storage, read> numbers: array<u32>;
@group(0) @binding(2) var<storage, read_write> largest: atomic<u32>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x + id.y * 65535u * 128u;
    if i >= p.count { return; }
    atomicMax(&largest, numbers[i] & 0x7fffffffu);
}

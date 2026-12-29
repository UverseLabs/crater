// Puts the second mesh in its place. The positions must match the new
// triangles along the cut bit for bit, or the surface shows hairline gaps, so
// `opaque` keeps the compiler from fusing or reordering the arithmetic. The
// bit it flips is one that is never set.
struct Parameters {
    place: mat4x4f,
    turn: mat4x4f,
    vertices: u32,
    offset: u32,
    zero: u32,
    side: f32,
    with_normals: u32,
}
@group(0) @binding(0) var<uniform> p: Parameters;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read> normals: array<f32>;
@group(0) @binding(3) var<storage, read_write> placed: array<f32>;
@group(0) @binding(4) var<storage, read_write> turned: array<f32>;

fn opaque(value: vec4f) -> vec4f {
    return bitcast<vec4f>(bitcast<vec4u>(value) ^ vec4u(p.zero & 0x80000000u));
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let v = id.x + id.y * 65535u * 128u;
    if v >= p.vertices { return; }
    let i = 3u * v;
    let to = 3u * (p.offset + v);
    var at = opaque(p.place[0] * positions[i]);
    at = opaque(opaque(p.place[1] * positions[i + 1u]) + at);
    at = opaque(opaque(p.place[2] * positions[i + 2u]) + at);
    at = opaque(p.place[3] + at);
    for (var k = 0u; k < 3u; k++) { placed[to + k] = at[k]; }
    if p.with_normals == 0u { return; }
    let n = (p.turn * vec4f(normals[i], normals[i + 1u], normals[i + 2u], 0.0)).xyz * p.side;
    for (var k = 0u; k < 3u; k++) { turned[to + k] = n[k]; }
}

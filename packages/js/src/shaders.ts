/** Writes the triangles whose bit is set, in their order. */
export const compactShader = /* wgsl */ `
struct Params { triangles: u32, first: u32, reversed: u32, words: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> selection: array<u32>;
@group(0) @binding(2) var<storage, read> drawn: array<u32>;
@group(0) @binding(3) var<storage, read_write> indices: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let t = id.x + id.y * 16776960u;
  if (t >= params.triangles) { return; }
  let word = selection[t >> 5u];
  let bit = 1u << (t & 31u);
  if ((word & bit) == 0u) { return; }
  let to = 3u * (selection[params.words + (t >> 5u)] + countOneBits(word & (bit - 1u)));
  let turn = u32(t >= params.first && params.reversed == 1u);
  indices[to] = drawn[3u * t];
  indices[to + 1u] = drawn[3u * t + 1u + turn];
  indices[to + 2u] = drawn[3u * t + 2u - turn];
}
`;

/**
 * Puts the second mesh in its place. The positions must match the new
 * triangles along the cut bit for bit, or the surface shows hairline gaps, so
 * \`opaque\` keeps the compiler from fusing or reordering the arithmetic. The
 * bit it flips is one that is never set.
 */
export const placeShader = /* wgsl */ `
struct Params { place: mat4x4<f32>, turn: mat4x4<f32>, vertices: u32, offset: u32, zero: u32, side: f32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read> normals: array<f32>;
@group(0) @binding(3) var<storage, read_write> placed: array<f32>;
@group(0) @binding(4) var<storage, read_write> turned: array<f32>;

fn opaque(value: vec4<f32>) -> vec4<f32> {
  return bitcast<vec4<f32>>(bitcast<vec4<u32>>(value) ^ vec4<u32>(params.zero & 0x80000000u));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let v = id.x + id.y * 16776960u;
  if (v >= params.vertices) { return; }
  let i = 3u * v;
  let to = 3u * (params.offset + v);
  var p = opaque(params.place[0] * positions[i]);
  p = opaque(opaque(params.place[1] * positions[i + 1u]) + p);
  p = opaque(opaque(params.place[2] * positions[i + 2u]) + p);
  p = opaque(params.place[3] + p);
  let n = (params.turn * vec4(normals[i], normals[i + 1u], normals[i + 2u], 0.0)).xyz * params.side;
  for (var k = 0u; k < 3u; k++) {
    placed[to + k] = p[k];
    turned[to + k] = n[k];
  }
}
`;

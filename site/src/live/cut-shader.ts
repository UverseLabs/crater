import { fieldCamera } from './field-view';
import { fieldDepth, fieldStroke } from './field-shader';

// Both complete Crater contour formats store finite binary64 components,
// high word first. Match the host preview's single round to binary32. The
// underlying records, ordered trails and source IDs remain untouched.
const points = /* wgsl */ `
fn component(i: u32) -> f32 {
  let hi = records[i];
  let lo = records[i + 1u];
  let signBit = hi & 0x80000000u;
  let exponent = (hi >> 20u) & 2047u;
  if (exponent < 873u) { return bitcast<f32>(signBit); }
  if (exponent > 1150u) { return bitcast<f32>(signBit | 0x7f800000u); }
  let mantissa = ((hi & 0xfffffu) << 3u) | (lo >> 29u);
  let tail = lo & 0x1fffffffu;
  var bits: u32;
  var roundUp: bool;
  if (exponent >= 897u) {
    bits = ((exponent - 896u) << 23u) | mantissa;
    roundUp = (tail > 0x10000000u) || (tail == 0x10000000u && (bits & 1u) != 0u);
  } else {
    let shift = 897u - exponent;
    let significand = 0x800000u | mantissa;
    bits = significand >> shift;
    let lost = significand & ((1u << shift) - 1u);
    let halfway = 1u << (shift - 1u);
    roundUp = lost > halfway || (lost == halfway && (tail != 0u || (bits & 1u) != 0u));
  }
  return bitcast<f32>(signBit | (bits + select(0u, 1u, roundUp)));
}

fn endpoint(offset: u32, id: u32) -> vec3f {
  let i = offset + id * 8u;
  return vec3f(component(i), component(i + 2u), component(i + 4u));
}
`;

// The original model goes into depth only. Keep the page's lit mesh and
// translucent slicing plane visible, occluding lines behind the surface.
export const sliceShader = fieldDepth + fieldStroke + /* wgsl */ `
@group(0) @binding(3) var<storage, read> records: array<u32>;
` + points + /* wgsl */ `
@vertex fn needle(
  @builtin(vertex_index) corner: u32, @builtin(instance_index) id: u32,
) -> @builtin(position) vec4f {
  let segment = 8u + 8u * records[1] + 3u * id;
  // Each certified segment belongs to an original triangle. Validate its
  // source against the same two buffers as the depth pass.
  let source = records[segment + 2u];
  if (source >= arrayLength(&faces) || any(faces[source].xyz >= vec3u(arrayLength(&xyz)))) {
    return vec4f(0.0, 0.0, 0.0, 1.0);
  }
  return stroke(endpoint(8u, records[segment]), endpoint(8u, records[segment + 1u]), corner);
}
`;

// GpuOwnedPlaneSplit stores both sides followed by the shared cut graph.
// Draw both meshes first, then one ribbon per segment on each nonempty
// side. The gap is purely a display transform along the plane normal.
export const splitShader = fieldCamera + /* wgsl */ `
@group(0) @binding(1) var<storage, read> records: array<u32>;
fn project(p: vec3f) -> vec4f {
  let clip = camera.mvp * vec4f(p, 1.0);
  return vec4f(clip.xy, 0.5 * (clip.z + clip.w), clip.w);
}
` + points + fieldStroke + /* wgsl */ `
struct Vertex {
  @builtin(position) clip: vec4f,
  @location(0) eye: vec3f,
  @location(1) @interpolate(flat) rim: u32,
}
@vertex fn vertex(@builtin(vertex_index) i: u32) -> Vertex {
  let positiveStart = 12u + 4u * (records[0] + records[1]);
  let pointStart = positiveStart + 4u * (records[2] + records[3]);
  let faces = records[1] + records[3];
  let gap = camera.params.xyz;
  if (i < 3u * faces) {
    let above = (i / 3u) >= records[1];
    let start = select(12u, positiveStart, above);
    let vertices = select(records[0], records[2], above);
    let face = i / 3u - select(0u, records[1], above);
    let id = records[start + 4u * (vertices + face) + i % 3u];
    let k = start + 4u * id;
    let xyz = bitcast<vec3f>(vec3u(records[k], records[k + 1u], records[k + 2u]));
    let p = xyz + select(-gap, gap, above);
    return Vertex(project(p), (camera.mv * vec4f(p, 1.0)).xyz, 0u);
  }
  let j = i - 3u * faces;
  let segment = pointStart + 8u * records[8] + 4u * ((j / 6u) % records[9]);
  let offset = select(-gap, gap, records[1] == 0u || j / 6u >= records[9]);
  let a = endpoint(pointStart + 2u, records[segment]) + offset;
  let b = endpoint(pointStart + 2u, records[segment + 1u]) + offset;
  let corner = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u)[j % 6u];
  return Vertex(stroke(a, b, corner), vec3f(0.0), 1u);
}

@fragment fn fragment(v: Vertex) -> @location(0) vec4f {
  let n = normalize(cross(dpdy(v.eye), dpdx(v.eye)));
  if (v.rim != 0u) {
    return vec4f(vec3f(select(0.03, 0.24, camera.screen.z > 0.5)), 1.0);
  }
  let light = normalize(vec3f(-0.53, 0.72, 0.62));
  let diffuse = smoothstep(-0.82, 1.0, dot(n, light));
  let glint = pow(max(0.0, dot(n, normalize(light - normalize(v.eye)))), 14.0);
  let fill = 0.40 + 0.05 * camera.screen.z + 0.04 * n.y;
  return vec4f(vec3f(1.0, 0.997, 0.985) * (mix(fill, 0.935, diffuse) + 0.055 * glint), 1.0);
}
`;

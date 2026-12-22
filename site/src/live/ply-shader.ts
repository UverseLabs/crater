import { fieldCamera } from './field-view';
import { fieldStroke } from './field-shader';

const packed = /* wgsl */ `
fn octet(i: u32) -> u32 {
  return (file[i / 4u] >> ((i % 4u) * 8u)) & 255u;
}

// PLY's header and 13-byte face records are not necessarily word aligned.
fn word(i: u32) -> u32 {
  let k = i / 4u;
  let shift = (i % 4u) * 8u;
  if (shift == 0u) { return file[k]; }
  return (file[k] >> shift) | (file[k + 1u] << (32u - shift));
}
`;

// A strict decoder of Crater's own position-only little-endian PLY. The
// template is the exact header and topology accepted by its host importer.
// Neither the input nor that template is used to populate the output.
export const decodePly = /* wgsl */ `
struct Check {
  invalid: atomic<u32>,
  bytes: u32,
  vertices: u32,
  faces: u32,
}
@group(0) @binding(0) var<storage, read> file: array<u32>;
@group(0) @binding(1) var<storage, read> schema: array<u32>;
@group(0) @binding(2) var<storage, read> sent: array<u32>;
@group(0) @binding(3) var<storage, read_write> decoded: array<u32>;
@group(0) @binding(4) var<storage, read_write> check: Check;
` + packed + /* wgsl */ `
@compute @workgroup_size(128)
fn decode(@builtin(global_invocation_id) thread: vec3u) {
  let i = thread.x;
  let length = schema[0];
  let report = arrayLength(&file) - 3u;
  let bytes = file[report];
  let vertices = file[report + 1u];
  let faces = file[report + 2u];
  if (bytes != schema[3] || vertices != schema[1] || faces != schema[2] ||
      length + 12u * vertices + 13u * faces != bytes) {
    if (i == 0u) { atomicOr(&check.invalid, 1u); }
    return;
  }
  if (i == 0u) {
    check.bytes = bytes;
    check.vertices = vertices;
    check.faces = faces;
    decoded[0] = vertices;
    decoded[1] = faces;
  }
  if (i < length && octet(i) != schema[4u + i]) { atomicOr(&check.invalid, 2u); }
  if (i < 3u * vertices) {
    let v = word(length + 4u * i);
    decoded[2u + i] = v;
    if ((v & 0x7f800000u) == 0x7f800000u || v != sent[i]) { atomicOr(&check.invalid, 4u); }
  }
  if (i < 3u * faces) {
    let row = length + 12u * vertices + 13u * (i / 3u);
    let v = word(row + 1u + 4u * (i % 3u));
    decoded[2u + 3u * vertices + i] = v;
    if (octet(row) != 3u || v >= vertices || v != schema[4u + length + i]) {
      atomicOr(&check.invalid, 8u);
    }
  }
}
`;

// The mesh is read only from the decoded position/index records. The 192
// tick heights come directly from the resident file. Face incidence is
// invariant under the ripple and used only to shade the shared vertices.
export const showPly = fieldCamera + /* wgsl */ `
@group(0) @binding(1) var<storage, read> file: array<u32>;
@group(0) @binding(2) var<storage, read> mesh: array<u32>;
@group(0) @binding(3) var<storage, read> incident: array<u32>;

fn project(p: vec3f) -> vec4f {
  let clip = camera.mvp * vec4f(p, 1.0);
  return vec4f(clip.xy, 0.5 * (clip.z + clip.w), clip.w);
}
` + packed + fieldStroke + /* wgsl */ `
struct Vertex {
  @builtin(position) clip: vec4f,
  @location(0) eye: vec3f,
  @location(1) normal: vec3f,
  @location(2) @interpolate(flat) tick: u32,
}

fn point(id: u32) -> vec3f {
  let k = 2u + 3u * id;
  return bitcast<vec3f>(vec3u(mesh[k], mesh[k+1u], mesh[k+2u]));
}

@vertex fn vertex(@builtin(vertex_index) i: u32) -> Vertex {
  let corners = 3u * mesh[1];
  if (i >= corners) {
    let j = i - corners;
    let id = j / 6u;
    let angle = f32(id) * (6.28318530718 / 192.0);
    let p = vec3f(camera.params.y * cos(angle), camera.params.x, camera.params.y * sin(angle));
    let q = p + vec3f(0.0, 0.02 + f32(octet(id)) * (0.2 / 255.0), 0.0);
    let corner = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u)[j % 6u];
    return Vertex(stroke(p, q, corner), vec3f(0.0), vec3f(0.0), 1u);
  }
  let index = 2u + 3u * mesh[0];
  let id = mesh[index + i];
  let p = point(id);
  var n = vec3f(0.0);
  for (var j = incident[id]; j < incident[id + 1u]; j++) {
    let face = index + 3u * incident[j];
    let a = point(mesh[face]);
    let b = point(mesh[face + 1u]);
    let c = point(mesh[face + 2u]);
    n += cross(b - a, c - a);
  }
  let normal = n / max(length(n), 1e-30);
  return Vertex(project(p), (camera.mv * vec4f(p, 1.0)).xyz, (camera.mv * vec4f(normal, 0.0)).xyz, 0u);
}

@fragment fn fragment(v: Vertex, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  if (v.tick != 0u) { return vec4f(vec3f(select(0.08, 0.27, camera.screen.z > 0.5)), 1.0); }
  let n = select(-v.normal, v.normal, front) / max(length(v.normal), 1e-30);
  let light = normalize(vec3f(-0.53, 0.72, 0.62));
  let diffuse = smoothstep(-0.82, 1.0, dot(n, light));
  let glint = pow(max(0.0, dot(n, normalize(light - normalize(v.eye)))), 14.0);
  let fill = 0.40 + 0.05 * camera.screen.z + 0.04 * n.y;
  return vec4f(vec3f(1.0, 0.997, 0.985) * (mix(fill, 0.935, diffuse) + 0.055 * glint), 1.0);
}
`;

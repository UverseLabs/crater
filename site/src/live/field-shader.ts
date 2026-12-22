import { fieldCamera } from './field-view';

// Draw the input mesh into depth alone. The live three.js surface keeps
// its material and lighting, and the field stops at occluding triangles.
export const fieldDepth = fieldCamera + /* wgsl */ `
@group(0) @binding(1) var<storage, read> xyz: array<vec4f>;
@group(0) @binding(2) var<storage, read> faces: array<vec4u>;

fn project(p: vec3f) -> vec4f {
  let clip = camera.mvp * vec4f(p, 1.0);
  return vec4f(clip.xy, 0.5 * (clip.z + clip.w), clip.w);
}

@vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return project(xyz[faces[i / 3u][i % 3u]].xyz);
}
@fragment fn fragment() -> @location(0) vec4f { return vec4f(0.0); }
`;

export const fieldStroke = /* wgsl */ `
fn stroke(a: vec3f, b: vec3f, corner: u32) -> vec4f {
  let p = project(a);
  let q = project(b);
  let pixel = camera.screen.xy;
  let axis = (q.xy / q.w - p.xy / p.w) * pixel;
  let normal = vec2f(-axis.y, axis.x) / max(length(axis), 1e-6);
  let end = select(p, q, corner >= 2u);
  let width = clamp(pixel.x / 370.0, 1.05, 2.1);
  let offset = normal * (select(-width, width, (corner & 1u) != 0u) * end.w) / pixel;
  return vec4f(end.xy + offset, end.z - 0.000015 * end.w, end.w);
}

@fragment fn ink() -> @location(0) vec4f {
  let color = select(0.03, 0.24, camera.screen.z > 0.5);
  return vec4f(vec3f(color), 0.9);
}
`;

export const needleShader = fieldDepth + fieldStroke + /* wgsl */ `
@group(0) @binding(3) var<storage, read> field: array<f32>;
@group(0) @binding(4) var<storage, read> offsets: array<u32>;
@group(0) @binding(5) var<storage, read> incident: array<u32>;

fn areaNormal(v: u32) -> vec3f {
  var sum = vec3f(0.0);
  for (var j = offsets[v]; j < offsets[v + 1u]; j++) {
    let f = faces[incident[j]];
    let a = xyz[f.x].xyz;
    sum += cross(xyz[f.y].xyz - a, xyz[f.z].xyz - a);
  }
  return sum / max(length(sum), 1e-30);
}

@vertex fn needle(
  @builtin(vertex_index) corner: u32,
  @builtin(instance_index) sampleId: u32,
) -> @builtin(position) vec4f {
  let i = sampleId * u32(camera.params.y);
  var origin: vec3f;
  if (camera.params.z == 0.0) {
    let f = faces[i];
    origin = (xyz[f.x].xyz + xyz[f.y].xyz + xyz[f.z].xyz) / 3.0;
  } else {
    origin = xyz[i].xyz;
  }
  var vector: vec3f;
  if (camera.params.z == 2.0) {
    vector = areaNormal(i) * clamp(field[i] * 2.2, -0.35, 0.35);
  } else {
    let k = 4u * i;
    vector = vec3f(field[k], field[k + 1u], field[k + 2u]) * camera.params.x;
  }
  return stroke(origin, origin + vector, corner);
}
`;

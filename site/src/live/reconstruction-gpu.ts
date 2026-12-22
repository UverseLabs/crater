/// <reference types="@webgpu/types" />

import { download, type PackedMesh, type ResidentView } from './simplify-gpu';
import type { ReconstructionInput } from './protocol';

// The six tetrahedra in each cube and their four-bit inside masks. As in
// polygonize_tetrahedron, the first-use order of the crossing edges determines
// vertex IDs, while their integer lattice winding determines the triangle fan.
const tetrahedra = [
  [0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7],
  [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7],
];

function makeCases() {
  const words = new Uint32Array(6 + 6 * 16 * 2);
  tetrahedra.forEach((corners, t) => {
    words[t] = corners.reduce((word, v, i) => word | v << (3 * i), 0);
    for (let mask = 1; mask < 15; mask++) {
      const inside = corners.filter((_, i) => mask & 1 << i);
      const outside = corners.filter((_, i) => !(mask & 1 << i));
      const edges: number[][] = [];
      if (inside.length === 2) {
        const [p, q] = inside, [r, s] = outside;
        edges.push([p, r], [p, s], [q, s], [q, r]);
      } else {
        for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) {
          if (((mask >> i) ^ (mask >> j)) & 1) edges.push([corners[i], corners[j]]);
        }
      }
      // Linear grid indices have the same order as these local corner IDs.
      const keys = edges.map(([a, b]) => 8 * Math.min(a, b) + Math.max(a, b));
      const start = keys.indexOf(Math.min(...keys));
      const order = edges.map((_, i) => (i + start) % edges.length);
      const axes = [1, 2, 4];
      const point = (i: number) => axes.map(axis => edges[i].reduce((n, v) => n + Number(!!(v & axis)), 0));
      const [a, b, c] = order.map(point);
      const u = b.map((v, i) => v - a[i]), v = c.map((x, i) => x - a[i]);
      const winding = axes.reduce((sum, axis, i) => {
        const j = (i + 1) % 3, k = (i + 2) % 3;
        const direction = corners.reduce((n, p, bit) => n + ((p & axis) ? (inside.length - ((mask >> bit) & 1) * 4) : 0), 0);
        return sum + (u[j] * v[k] - u[k] * v[j]) * direction;
      }, 0);
      if (winding < 0) order.splice(1, order.length - 1, ...order.slice(1).reverse());
      const at = 6 + (16 * t + mask) * 2;
      words[at] = edges.reduce((word, [a, b], i) => word | (a | b << 3) << (6 * i), 0);
      words[at + 1] = order.reduce((word, index, i) => word | index << (2 * i), (order.length - 2) << 8);
    }
  });
  return words;
}

// Four passes. Record ordered crossings and first occurrences, prefix-scan
// output sizes, weld and emit the vertex buffer, then build indexed faces.
// Only the counts come back to the host when the output stays on the device.
const code = /* wgsl */ `
struct Polygon {
  keys: vec4u, // edge ID, boundary mask, direction of interpolation
  fan: u32, fresh: u32, vertexStart: u32, faceStart: u32,
}
@group(0) @binding(0) var<storage,read> field: array<u32>;
@group(0) @binding(1) var<storage,read> cases: array<u32>;
@group(0) @binding(2) var<storage,read_write> first: array<atomic<u32>>;
@group(0) @binding(3) var<storage,read_write> polygons: array<Polygon>;
@group(0) @binding(4) var<storage,read_write> totals: array<vec4u>;
@group(0) @binding(5) var<storage,read_write> xyz: array<u32>;
@group(0) @binding(6) var<storage,read_write> faces: array<u32>;
var<workgroup> scan: array<vec4u,64>;
var<workgroup> base: vec4u;

fn offset(v: u32) -> vec3u {
  return vec3u(v & 1u, (v >> 1u) & 1u, v >> 2u);
}
fn linear(p: vec3u, n: u32) -> u32 {
  return p.x + n * (p.y + n * p.z);
}
fn boundary(p: vec3u, last: u32) -> u32 {
  return (u32(p.x == 0u) << 1u) | (u32(p.y == 0u) << 2u) | (u32(p.z == 0u) << 3u)
       | (u32(p.x == last) << 4u) | (u32(p.y == last) << 5u) | (u32(p.z == last) << 6u);
}

@compute @workgroup_size(64)
fn crossings(@builtin(global_invocation_id) g: vec3u) {
  let t = g.x;
  let n = field[0];
  let w = n - 1u;
  let cell = t / 6u;
  if cell >= w * w * w { return; }
  let origin = vec3u(cell % w, (cell / w) % w, cell / (w * w));
  let corners = cases[t % 6u];
  var mask = 0u;
  for (var i = 0u; i < 4u; i++) {
    let v = (corners >> (3u * i)) & 7u;
    mask |= field[1u + linear(origin + offset(v), n)] << i;
  }
  let at = 6u + ((t % 6u) * 16u + mask) * 2u;
  let fan = cases[at + 1u];
  if fan == 0u { return; }
  let edges = cases[at];
  var keys = vec4u(0u);
  for (var i = 0u; i < (fan >> 8u) + 2u; i++) {
    let a = (edges >> (6u * i)) & 7u;
    let b = (edges >> (6u * i + 3u)) & 7u;
    let p = origin + offset(a);
    let q = origin + offset(b);
    let id = linear(min(p, q), n) * 7u + (a ^ b) - 1u;
    keys[i] = (id << 7u) | (boundary(p, w) & boundary(q, w)) | u32(a > b);
    atomicMax(&first[id], ~(4u * t + i));
  }
  polygons[t].keys = keys;
  polygons[t].fan = fan;
}

@compute @workgroup_size(64)
fn sizes(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) k: u32) {
  let t = g.x;
  let poly = polygons[t];
  var count = vec4u(0u, poly.fan >> 8u, 0u, 0u);
  var fresh = 0u;
  if count.y != 0u {
    let corners = count.y + 2u;
    for (var i = 0u; i < corners; i++) {
      let key = poly.keys[i];
      let owner = atomicLoad(&first[key >> 7u]) == ~(4u * t + i);
      fresh |= u32(owner) << i;
      count.x += u32(owner);
      // A boundary segment has both endpoints on one exterior grid face.
      count.z += u32((key & poly.keys[(i + 1u) % corners] & 126u) != 0u);
    }
  }
  scan[k] = count;
  workgroupBarrier();
  for (var stride = 1u; stride < 64u; stride <<= 1u) {
    var prior = vec4u(0u);
    if k >= stride { prior = scan[k - stride]; }
    workgroupBarrier();
    scan[k] += prior;
    workgroupBarrier();
  }
  if k == 63u { totals[t / 64u] = scan[k]; }
  if count.y != 0u {
    let prefix = scan[k] - count;
    polygons[t].vertexStart = prefix.x;
    polygons[t].faceStart = prefix.y;
    polygons[t].fresh = fresh;
  }
}

@compute @workgroup_size(64)
fn vertices(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) k: u32) {
  let t = g.x;
  if k == 0u {
    let group = t / 64u;
    var prefix = vec4u(0u);
    for (var i = 0u; i < group; i++) { prefix += totals[i]; }
    base = prefix;
    if group + 2u == arrayLength(&totals) { totals[group + 1u] = prefix + totals[group]; }
  }
  workgroupBarrier();
  let poly = polygons[t];
  if poly.fan == 0u { return; }
  polygons[t].faceStart = base.y + poly.faceStart;
  let n = field[0];
  var dest = base.x + poly.vertexStart;
  for (var i = 0u; i < 4u; i++) {
    if (poly.fresh & (1u << i)) == 0u { continue; }
    let key = poly.keys[i];
    let id = key >> 7u;
    let source = 1u + n * n * n + 6u * id + 3u * (key & 1u);
    for (var axis = 0u; axis < 3u; axis++) {
      xyz[3u * dest + axis] = field[source + axis];
    }
    atomicStore(&first[id], dest);
    dest++;
  }
}

@compute @workgroup_size(64)
fn triangles(@builtin(global_invocation_id) g: vec3u) {
  let poly = polygons[g.x];
  if poly.fan == 0u { return; }
  var ids = vec4u(0u);
  for (var i = 0u; i < (poly.fan >> 8u) + 2u; i++) {
    let edge = (poly.fan >> (i * 2u)) & 3u;
    ids[i] = atomicLoad(&first[poly.keys[edge] >> 7u]);
  }
  for (var i = 0u; i < (poly.fan >> 8u); i++) {
    let dest = 3u * (poly.faceStart + i);
    faces[dest] = ids[0];
    faces[dest + 1u] = ids[i + 1u];
    faces[dest + 2u] = ids[i + 2u];
  }
}`;

async function prepare(device: GPUDevice) {
  const module = device.createShaderModule({ code });
  const layout = device.createBindGroupLayout({
    entries: Array.from({ length: 7 }, (_, binding): GPUBindGroupLayoutEntry => ({
      binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: binding < 2 ? 'read-only-storage' : 'storage' },
    })),
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
  const pipelines = await Promise.all(['crossings', 'sizes', 'vertices', 'triangles'].map(entryPoint =>
    device.createComputePipelineAsync({ layout: pipelineLayout, compute: { module, entryPoint } })));
  const cases = makeCases();
  const table = device.createBuffer({ size: cases.byteLength, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
  new Uint32Array(table.getMappedRange()).set(cases);
  table.unmap();
  return { layout, pipelines, table };
}

const cache = new WeakMap<GPUDevice, ReturnType<typeof prepare>>();
type Fit = (positions: Float32Array, normals: Float32Array, size: number) => Uint32Array;

export async function gpuReconstruct(device: GPUDevice, fit: Fit, cloud: ReconstructionInput, view?: ResidentView) {
  let prepared = cache.get(device);
  if (!prepared) cache.set(device, prepared = prepare(device));
  const { layout, pipelines, table } = await prepared;
  const { positions, normals, grid } = cloud;
  const samples = positions.length / 3;
  if (![8, 12, 16].includes(grid)) throw new Error('GPU preview unavailable: Unsupported reconstruction grid.');
  const gridSamples = grid ** 3;
  const tets = 6 * (grid - 1) ** 3;
  const groups = Math.ceil(tets / 64);
  const edges = 7 * gridSamples;
  const start = performance.now();
  const raw = fit(positions, normals, grid);
  if (raw.length !== gridSamples * 43) throw new Error('Incomplete reconstruction field');
  const temp: GPUBuffer[] = [];
  const outputs: GPUBuffer[] = [];
  const free = () => outputs.forEach(buffer => buffer.destroy());
  const alloc = (size: number, usage: number = GPUBufferUsage.STORAGE, output = false, mappedAtCreation = false) => {
    const buffer = device.createBuffer({ size, usage, mappedAtCreation });
    (output ? outputs : temp).push(buffer);
    return buffer;
  };
  const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC;
  let mesh: PackedMesh;
  let boundaryEdges: number;
  try {
    const input = alloc(4 + raw.byteLength, GPUBufferUsage.STORAGE, false, true);
    const data = new Uint32Array(input.getMappedRange());
    data[0] = grid;
    data.set(raw, 1);
    input.unmap();
    const totals = alloc(16 * (groups + 1), storage);
    const positionBuffer = alloc(12 * edges, storage, true);
    const indexBuffer = alloc(24 * tets, storage, true);
    const counts = alloc(12, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const buffers = [input, table, alloc(4 * edges), alloc(32 * groups * 64), totals, positionBuffer, indexBuffer];
    const bind = device.createBindGroup({
      layout, entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const encoder = device.createCommandEncoder();
    for (const pipeline of pipelines) {
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bind);
      pass.dispatchWorkgroups(groups);
      pass.end();
    }
    encoder.copyBufferToBuffer(totals, 16 * groups, counts, 0, 12);
    device.queue.submit([encoder.finish()]);
    await counts.mapAsync(GPUMapMode.READ);
    const [vertexCount, triangleCount, boundary] = new Uint32Array(counts.getMappedRange());
    counts.unmap();
    if (!vertexCount || !triangleCount || vertexCount > edges || triangleCount > 2 * tets || boundary > 3 * triangleCount) {
      throw new Error('Invalid reconstruction counts');
    }
    boundaryEdges = boundary;
    mesh = { gpuDevice: device, positionBuffer, indexBuffer, vertexCount, triangleCount, free, wireOpacity: 0 };
  } catch (error) {
    free();
    throw error;
  } finally {
    temp.forEach(buffer => buffer.destroy());
  }
  const stats = { samples, gridSamples, boundaryEdges };
  if (view) {
    const { value: triangles, ms } = await view.show(mesh, performance.now() - start);
    return { ms, value: { ...stats, triangles } };
  }
  const reply = await download(mesh, start);
  return { ...reply, value: { ...reply.value, ...stats } };
}

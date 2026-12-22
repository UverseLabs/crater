/// <reference types="@webgpu/types" />

interface PackedRows {
  entries: number;
  buffers: GPUBuffer[];
  free(): void;
}
interface Index {
  idsResident(radius: number): Promise<PackedRows>;
  ids(radius: number): Promise<{ offsets: Uint32Array; neighbours: Uint32Array }>;
}
interface Rows {
  data: GPUBuffer;
  entries: number;
}

// Decode Crater's packed radius lists into the same contiguous offsets + IDs
// that the host receives. Each invocation owns exactly one complete row.
const decode = /* wgsl */ `
@group(0) @binding(0) var<storage, read> offsets: array<u32>;
@group(0) @binding(1) var<storage, read> words: array<u32>;
@group(0) @binding(2) var<storage, read> packedRows: array<u32>;
@group(0) @binding(3) var<storage, read_write> result: array<u32>;

fn fromDelta(source: u32, halfWord: u32) -> u32 {
  return source + bitcast<u32>(bitcast<i32>(halfWord << 16u) >> 16u);
}

@compute @workgroup_size(64)
fn expand(@builtin(global_invocation_id) gid: vec3u) {
  let source = gid.x;
  let prefix = arrayLength(&offsets);
  if (source >= prefix - 1u) { return; }
  let start = offsets[source];
  let end = offsets[source + 1u];
  result[source] = start;
  if (source + 2u == prefix) { result[source + 1u] = end; }
  if (end == start) { return; }
  let n = end - start;
  let first = words[source];
  let len = words[source + 1u] - first;
  let base = prefix + start;

  if (len == n) {
    for (var i = 0u; i < n; i++) { result[base + i] = packedRows[first + i]; }
  } else if (len == (n + 1u) / 2u) {
    for (var i = 0u; i < n; i++) {
      let word = packedRows[first + i / 2u];
      result[base + i] = fromDelta(source, word >> (16u * (i & 1u)));
    }
  } else {
    var at = base;
    for (var i = 0u; i < len; i++) {
      let token = packedRows[first + i];
      let id = fromDelta(source, token);
      let run = token >> 16u;
      for (var j = 0u; j < run; j++) {
        result[at] = id + j;
        at++;
      }
    }
  }

  // Very long rows can exceed the device's workgroup sorting capacity.
  // Preserve ascending order even for those rows, as the host decoder does.
  if (n <= 256u) { return; }
  var ordered = true;
  for (var i = 1u; i < n; i++) {
    if (result[base + i - 1u] > result[base + i]) { ordered = false; break; }
  }
  if (ordered) { return; }
  for (var gap = n / 2u; gap > 0u; gap /= 2u) {
    for (var i = gap; i < n; i++) {
      let key = result[base + i];
      var j = i;
      while (j >= gap && result[base + j - gap] > key) {
        result[base + j] = result[base + j - gap];
        j -= gap;
      }
      result[base + j] = key;
    }
  }
}
`;

const decoders = new WeakMap<GPUDevice, GPUComputePipeline>();

async function neighbourhoods(device: GPUDevice, index: Index, vertices: number, radius: number): Promise<Rows> {
  const packed = await index.idsResident(radius);
  let data: GPUBuffer | undefined;
  try {
    const entries = packed.entries;
    const size = 4 * (vertices + 1 + entries);
    if (size > Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize)) {
      throw new Error('Neighbourhood rows exceed the device buffer limit.');
    }
    data = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    if (entries) {
      let pipeline = decoders.get(device);
      if (!pipeline) {
        pipeline = await device.createComputePipelineAsync({
          layout: 'auto', compute: { module: device.createShaderModule({ code: decode }), entryPoint: 'expand' },
        });
        decoders.set(device, pipeline);
      }
      const buffers = packed.buffers;
      if (buffers.length !== 3 || buffers[0].size !== (vertices + 1) * 4) throw new Error('Invalid neighbourhood layout');
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [...buffers, data].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(vertices / 64));
      pass.end();
    } else {
      encoder.clearBuffer(data);
    }
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    return { data, entries };
  } catch (error) {
    data?.destroy();
    throw error;
  } finally {
    packed.free();
  }
}

export async function downloadNeighbours(device: GPUDevice, index: Index, vertices: number, radius: number) {
  let rows: Rows;
  try {
    rows = await neighbourhoods(device, index, vertices, radius);
  } catch (error) {
    // Preserve Crater's multi-pass GPU download on large meshes. Its alternate
    // path below 4096 vertices is a CPU scan and must never be timed as GPU.
    if (vertices >= 4096 && /do not fit one resident layout|exceed the device buffer limit/.test(String(error))) {
      return index.ids(radius);
    }
    throw error;
  }
  let staging: GPUBuffer | undefined;
  try {
    staging = device.createBuffer({ size: rows.data.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(rows.data, 0, staging, 0, rows.data.size);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const data = staging.getMappedRange();
    const split = 4 * (vertices + 1);
    return { offsets: new Uint32Array(data.slice(0, split)), neighbours: new Uint32Array(data.slice(split)) };
  } finally {
    staging?.destroy();
    rows.data.destroy();
  }
}

// The rings and centres depend only on the input. The ties and member
// points are pulled here from device rows, including far-side neighbours.
const shader = /* wgsl */ `
struct Frame {
  mvp: mat4x4f,
  style: vec4f,
  probes: vec4u,
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> xyz: array<f32>;
@group(0) @binding(2) var<storage, read> rows: array<u32>;

struct Vertex {
  @builtin(position) position: vec4f,
  @location(0) alpha: f32,
}

fn at(v: u32) -> vec4f {
  let i = v * 3u;
  return frame.mvp * vec4f(xyz[i], xyz[i + 1u], xyz[i + 2u], 1.0);
}

@vertex fn vertex(@builtin(vertex_index) corner: u32, @builtin(instance_index) index: u32) -> Vertex {
  let n = arrayLength(&xyz) / 3u;
  let row = frame.probes[index / (2u * n)];
  let slot = index % n;
  let offset = rows[row] + slot;
  if (offset >= rows[row + 1u]) { return Vertex(vec4f(0.0,0.0,0.0,1.0), 0.0); }
  let x = select(-1.0, 1.0, corner == 1u || corner >= 4u);
  let y = select(-1.0, 1.0, corner == 2u || corner == 3u || corner == 5u);
  let pixel = vec2f(frame.style.z) / frame.style.xy;
  let p = at(rows[n + 1u + offset]);
  if ((index / n) % 2u == 0u) {
    let q = at(row);
    let axis = (p.xy / p.w - q.xy / q.w) * frame.style.xy;
    let normal = vec2f(-axis.y,axis.x) / max(length(axis),0.001);
    let end = select(q,p,x > 0.0);
    let xy = end.xy + normal * y * pixel * end.w;
    return Vertex(vec4f(xy, 0.5 * (end.z + end.w), end.w), 0.8);
  }
  let xy = p.xy + vec2f(x,y) * 3.0 * pixel * p.w;
  return Vertex(vec4f(xy, 0.5 * (p.z + p.w), p.w), 1.0);
}

@fragment fn fragment(v: Vertex) -> @location(0) vec4f {
  let ink = mix(0.02, 0.94, frame.style.w);
  return vec4f(vec3f(v.alpha * ink), v.alpha);
}
`;

export class NeighbourView {
  private readonly context: GPUCanvasContext;
  private readonly format = navigator.gpu.getPreferredCanvasFormat();
  private readonly camera: GPUBuffer;
  private readonly xyz: GPUBuffer;
  private readonly frame = new Float32Array(24);
  private pipeline?: GPURenderPipeline;
  private current?: { data: GPUBuffer; group: GPUBindGroup; count: number };

  constructor(private device: GPUDevice, positions: Float32Array, private canvas: OffscreenCanvas) {
    const context = canvas.getContext('webgpu');
    if (!context) throw new Error('WebGPU canvas unavailable');
    this.context = context;
    context.configure({ device, format: this.format, alphaMode: 'premultiplied' });
    this.camera = device.createBuffer({ size: this.frame.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.xyz = device.createBuffer({ size: positions.byteLength, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
    new Float32Array(this.xyz.getMappedRange()).set(positions);
    this.xyz.unmap();
  }

  async show(index: Index, radius: number, probes: Uint32Array, ratio: number) {
    const device = this.device;
    const vertices = this.xyz.size / 12;
    const start = performance.now();
    const { data, entries } = await neighbourhoods(device, index, vertices, radius);
    const ms = performance.now() - start;
    try {
      if (!this.pipeline) {
        const module = device.createShaderModule({ code: shader });
        const blend = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } as const;
        this.pipeline = await device.createRenderPipelineAsync({
          layout: 'auto', vertex: { module, entryPoint: 'vertex' },
          fragment: { module, entryPoint: 'fragment', targets: [{ format: this.format, blend: { color: blend, alpha: blend } }] },
        });
      }
      const group = device.createBindGroup({
        layout: this.pipeline.getBindGroupLayout(0),
        entries: [this.camera, this.xyz, data].map((buffer,binding) => ({ binding, resource: { buffer } })),
      });
      this.frame[18] = ratio;
      new Uint32Array(this.frame.buffer).set(probes, 20);
      this.current?.data.destroy();
      this.current = { data, group, count: probes.length * 2 * vertices };
      return { ms, value: entries };
    } catch (error) {
      data.destroy();
      throw error;
    }
  }

  draw(matrix: Float32Array, _modelView: Float32Array, width: number, height: number, dark: boolean) {
    if (!this.pipeline || !this.current || !width || !height) return;
    if (this.canvas.width !== width) this.canvas.width = width;
    if (this.canvas.height !== height) this.canvas.height = height;
    this.frame.set(matrix);
    this.frame.set([width, height], 16);
    this.frame[19] = +dark;
    this.device.queue.writeBuffer(this.camera, 0, this.frame);
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: this.context.getCurrentTexture().createView(), loadOp: 'clear', clearValue: [0, 0, 0, 0], storeOp: 'store' }],
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.current.group);
    pass.draw(6, this.current.count);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  close() {
    this.current?.data.destroy();
    this.camera.destroy();
    this.xyz.destroy();
    this.context.unconfigure();
  }
}

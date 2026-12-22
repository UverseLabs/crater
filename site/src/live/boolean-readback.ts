/// <reference types="@webgpu/types" />

interface SurfaceBuffers {
  device: GPUDevice;
  vertices: GPUBuffer;
  indices: GPUBuffer;
  vertexCount: number;
  triangleCount: number;
}

/** Copy the active ranges of the exact, drawable Boolean. Keep its lease for
 * camera changes. Match Crater's compaction order, including signed zero. */
export async function downloadSurface(surface: SurfaceBuffers) {
  const { device, vertices, indices, vertexCount, triangleCount } = surface;
  if (!triangleCount) return { positions: new Float32Array(0), indices: new Uint32Array(0) };
  const vbytes = vertexCount * 16;
  const ibytes = triangleCount * 12;
  if (!vertexCount || vbytes > vertices.size || ibytes > indices.size) throw new Error('Invalid Boolean buffer range');
  const buffer = device.createBuffer({ size: vbytes + ibytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(vertices, 0, buffer, 0, vbytes);
    encoder.copyBufferToBuffer(indices, 0, buffer, vbytes, ibytes);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const mapped = buffer.getMappedRange();
    const triangles = new Uint32Array(mapped, vbytes, triangleCount * 3).slice();
    const remap = new Uint32Array(vertexCount);
    let used = 0;
    for (const i of triangles) {
      if (i >= vertexCount) throw new Error('Invalid Boolean vertex index');
      if (!remap[i]) used++;
      remap[i] = 1;
    }
    const input = new Float32Array(mapped, 0, vertexCount * 4);
    const positions = new Float32Array(used * 3);
    let next = 0;
    for (let i = 0; i < vertexCount; i++) {
      if (!remap[i]) continue;
      positions[3 * next] = input[4 * i];
      positions[3 * next + 1] = input[4 * i + 1];
      positions[3 * next + 2] = input[4 * i + 2];
      remap[i] = next++;
    }
    for (let i = 0; i < triangles.length; i++) triangles[i] = remap[triangles[i]];
    return { positions, indices: triangles };
  } finally {
    buffer.destroy();
  }
}

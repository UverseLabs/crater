import type { SubdivisionArgs } from './protocol';
import { download, type PackedMesh, type ResidentView } from './simplify-gpu';

// Both destinations complete the same refinements, including the upload and
// plan for each changing cage. Only the final destination differs.
export async function gpuSubdivision(gpu: any, engine: any, args: SubdivisionArgs, view?: ResidentView) {
  const start = performance.now();
  const result = await engine.subdivide(args.positions, args.indices, args.levels, args.loop);
  const ms = performance.now() - start;
  let mesh: PackedMesh;
  try {
    const { vertexCount, triangleCount, positionBuffer, indexBuffer } = result;
    if (!(vertexCount >= args.positions.length / 3) ||
        triangleCount !== args.indices.length / 3 * 4 ** args.levels ||
        positionBuffer.size < 16 * vertexCount || indexBuffer.size < 12 * triangleCount) {
      throw new Error('Incomplete subdivision result.');
    }
    mesh = {
      gpuDevice: gpu.gpuDevice, positionBuffer, indexBuffer, vertexCount, triangleCount,
      positionStride: 4, wireOpacity: args.loop ? 0.26 : 0.42,
      free: () => result.free(),
    };
  } catch (error) {
    result.free();
    throw error;
  }
  return view ? view.show(mesh, ms) : download(mesh, start);
}

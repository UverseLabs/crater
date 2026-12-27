import { buffersOf, mapMeshes, type MeshRef, type Reply, type Request } from './protocol.ts';
import { CraterError, load, type Crater, type MeshData } from './sync.ts';

const scope = globalThis as unknown as { onmessage: (event: { data: Request }) => void; postMessage(reply: Reply, transfer?: Transferable[]): void };
const meshes = new Map<number, MeshData>();
let crater: Crater | undefined;

scope.onmessage = async ({ data: request }) => {
  if ('load' in request) {
    try {
      crater = await load(request.load);
      scope.postMessage({ ready: true });
    } catch (error) {
      scope.postMessage({ failed: String(error) });
    }
  } else if ('forget' in request) {
    const mesh = meshes.get(request.forget);
    if (mesh) crater?.release(mesh);
    meshes.delete(request.forget);
  } else {
    const { id, method } = request;
    try {
      const args = mapMeshes(request.args, (value) => {
        if (!('$mesh' in value)) return undefined;
        const { $mesh, data } = value as MeshRef;
        if (data) meshes.set($mesh, data);
        return meshes.get($mesh);
      }) as unknown[];
      const value = (crater as unknown as Record<string, (...args: unknown[]) => unknown>)[method](...args);
      scope.postMessage({ id, value }, [...buffersOf(value)]);
    } catch (error) {
      const { message, code } = error instanceof CraterError ? error : new CraterError(String(error));
      scope.postMessage({ id, error: { message, code } });
    }
  }
};

/**
 * Mesh geometry in the background. Every function returns a promise; the work
 * runs in one worker that starts with the first call. Where there are no
 * workers, as in Node, it runs in place.
 */
import { forWorker, mapMeshes, type MeshRef, type Reply, type Request } from './protocol.ts';
import { CraterError, load, type Crater } from './sync.ts';
import type {
  BooleanOptions, BooleanResult, Contour, FileFormat, LoadOptions, MeshData, MeshReport, NearestPoints,
  Numbers, Operand, Plane, RayHits, RepairOptions, RepairResult, SimplifyOptions, SplitOptions, SplitResult,
} from './types.ts';

export * from './types.ts';

type Method = Exclude<keyof Crater, 'release'>;

interface Backend {
  call(method: Method, args: unknown[]): Promise<unknown>;
  release(mesh: MeshData): void;
}

export interface ConfigureOptions extends LoadOptions {
  /** `false` runs everything on the calling thread. A function starts the worker your own way: it must load `@uverse.dev/crater`'s worker file. */
  worker?: boolean | (() => Worker);
}

let settings: ConfigureOptions = {};
let backend: Promise<Backend> | undefined;

/** Call this before anything else, and only when the defaults do not fit. */
export function configure(options: ConfigureOptions): void {
  if (backend) throw new CraterError('configure must be called before the first operation');
  settings = options;
}

/** Starts the worker and downloads the WebAssembly file now, so that the first operation does not wait. */
export async function ready(): Promise<void> {
  await connect();
}

function connect(): Promise<Backend> {
  if (!backend) {
    const starting = start();
    backend = starting;
    // A failed download can be tried again.
    starting.catch(() => backend === starting && (backend = undefined));
  }
  return backend;
}

async function start(): Promise<Backend> {
  if (settings.worker !== false && typeof Worker !== 'undefined') {
    const worker = await startWorker();
    if (worker) return worker;
  }
  const crater = await load(settings);
  return {
    call: async (method, args) => (crater[method] as (...args: unknown[]) => unknown)(...args),
    release: (mesh) => crater.release(mesh),
  };
}

function openWorker(): Worker {
  if (typeof settings.worker === 'function') return settings.worker();
  const here = new URL(import.meta.url);
  if (here.origin === globalThis.location?.origin) {
    // Bundlers look for exactly this form, and for no other mention of the file.
    return new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  }
  // A page may not start a worker from another site, such as a CDN, but its own worker may import one.
  const file = here.href.replace(/[^/]*$/, 'worker.js');
  const local = URL.createObjectURL(new Blob([`import ${JSON.stringify(file)}`], { type: 'text/javascript' }));
  return new Worker(local, { type: 'module' });
}

/** Resolves to nothing when the page does not allow the worker, for example through its security policy. */
function startWorker(): Promise<Backend | undefined> {
  return new Promise((resolve) => {
    let worker: Worker;
    try {
      worker = openWorker();
    } catch {
      return resolve(undefined);
    }
    const send = (request: Request) => worker.postMessage(request);
    const waiting = new Map<number, { resolve(value: unknown): void; reject(error: Error): void }>();
    const ids = new WeakMap<MeshData, number>();
    const gone = new FinalizationRegistry<number>((id) => send({ forget: id }));
    let last = 0;
    let started = false;

    const stop = (reason: CraterError) => {
      worker.terminate();
      backend = undefined;
      for (const { reject } of waiting.values()) reject(reason);
      waiting.clear();
    };
    const handler: Backend = {
      call: (method, args) =>
        new Promise((done, reject) => {
          const id = ++last;
          const sent: MeshData[] = [];
          const encoded = mapMeshes(args, (value): MeshRef | undefined => {
            if (!('positions' in value)) return undefined;
            const mesh = value as MeshData;
            const known = ids.get(mesh);
            if (known !== undefined) return { $mesh: known };
            const { positions, indices, normals, tangents, uvs, colors, materials } = mesh;
            ids.set(mesh, ++last);
            sent.push(mesh);
            return { $mesh: last, data: { positions, indices, normals, tangents, uvs, colors, materials } };
          }) as unknown[];
          waiting.set(id, { resolve: done, reject });
          try {
            send({ id, method, args: encoded });
          } catch (error) {
            waiting.delete(id);
            for (const mesh of sent) ids.delete(mesh);
            return reject(new CraterError(String(error)));
          }
          for (const mesh of sent) gone.register(mesh, ids.get(mesh)!, mesh);
        }),
      release: (mesh) => {
        const id = ids.get(mesh);
        if (id === undefined) return;
        ids.delete(mesh);
        gone.unregister(mesh);
        send({ forget: id });
      },
    };

    worker.onmessage = ({ data: reply }: MessageEvent<Reply>) => {
      if ('ready' in reply) {
        started = true;
        return resolve(handler);
      }
      if ('failed' in reply) {
        worker.terminate();
        return resolve(undefined);
      }
      const call = waiting.get(reply.id);
      waiting.delete(reply.id);
      if ('value' in reply) return call?.resolve(reply.value);
      const error = new CraterError(reply.error.message, reply.error.code);
      call?.reject(error);
      // The memory of a crashed instance cannot be trusted. The next call starts a new worker.
      if (error.code === 'crashed') stop(error);
    };
    worker.onerror = (event) => {
      event.preventDefault?.();
      if (started) return stop(new CraterError(`The worker stopped: ${event.message}`, 'crashed'));
      worker.terminate();
      resolve(undefined);
    };
    send({ load: forWorker(settings) });
  });
}

const call = async <T>(method: Method, ...args: unknown[]) => (await connect()).call(method, args) as Promise<T>;

/** The volume of all meshes together. */
export const union = (mesh: Operand, others: Operand | Operand[], options?: BooleanOptions) => call<BooleanResult>('union', mesh, others, options);

/** `mesh` without the volume of the others. */
export const subtract = (mesh: Operand, others: Operand | Operand[], options?: BooleanOptions) => call<BooleanResult>('subtract', mesh, others, options);

/** The volume that all meshes share. */
export const intersect = (mesh: Operand, others: Operand | Operand[], options?: BooleanOptions) => call<BooleanResult>('intersect', mesh, others, options);

/** Joins loose triangles, removes duplicates, fills holes and turns every face outwards. */
export const repair = (mesh: MeshData, options?: RepairOptions) => call<RepairResult>('repair', mesh, options);

/** Fewer triangles for nearly the same shape. Keeps UVs, colours and materials, and looks up the normals again. */
export const simplify = (mesh: MeshData, options: SimplifyOptions) => call<MeshData>('simplify', mesh, options);

/** Cuts the mesh in two along a plane. */
export const split = (mesh: MeshData, plane: Plane, options?: SplitOptions) => call<SplitResult>('split', mesh, plane, options);

/** The outlines where planes cut the mesh. Pass several points for one list of outlines per layer. */
export function slice(mesh: MeshData, plane: Plane): Promise<Contour[]>;
export function slice(mesh: MeshData, planes: { points: Numbers[]; normal: Numbers }): Promise<Contour[][]>;
export function slice(mesh: MeshData, planes: object): Promise<Contour[] | Contour[][]> {
  return call('slice', mesh, planes);
}

/** The first triangle on each ray. `rays` holds the start and the direction of each: x, y, z, dx, dy, dz. */
export const raycast = (mesh: MeshData, rays: Numbers, maxDistance?: number) => call<RayHits>('raycast', mesh, rays, maxDistance);

/** The nearest place on the surface for each point (x, y, z). */
export const closestPoints = (mesh: MeshData, points: Numbers) => call<NearestPoints>('closestPoints', mesh, points);

/** 1 for each point (x, y, z) inside the closed mesh, 0 for the others. */
export const contains = (mesh: MeshData, points: Numbers) => call<Uint8Array>('contains', mesh, points);

/** Whether the mesh is closed, its faults, size, area and volume. */
export const inspect = (mesh: MeshData) => call<MeshReport>('inspect', mesh);

/** Opens an STL, OBJ or PLY file. */
export const readMesh = (file: ArrayBuffer | Uint8Array) => call<MeshData>('readMesh', file);

/** The bytes of a file. `stl` and `ply` are the binary forms. */
export const writeMesh = (mesh: MeshData, format: FileFormat) => call<Uint8Array>('writeMesh', mesh, format);

/** Frees what was prepared for a mesh. Needed only after changing its arrays, or to free memory early. */
export async function release(mesh: MeshData): Promise<void> {
  if (backend) (await backend).release(mesh);
}

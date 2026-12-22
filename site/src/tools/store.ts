// Projects on the visitor's own disk: IndexedDB, nothing on a server.
import type { MeshData } from './types';

export interface StoredObject {
  id: number;
  name: string;
  mesh: MeshData;
  matrix: number[];
  visible: boolean;
}
export interface StoredScene {
  objects: StoredObject[];
  /** What one unit is; older projects do not say. */
  unit?: string;
}
export interface ProjectInfo {
  id: string;
  name: string;
  updated: number;
  objects: number;
  triangles: number;
  thumbnail: string;
}

let database: Promise<IDBDatabase> | undefined;
const open = () =>
  (database ??= new Promise((resolve, reject) => {
    const request = indexedDB.open('crater-editor', 1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore('projects', { keyPath: 'id' });
      request.result.createObjectStore('scenes');
    };
    request.onsuccess = () => {
      // Another tab with a newer version may need to change the database.
      request.result.onversionchange = () => {
        request.result.close();
        database = undefined;
      };
      resolve(request.result);
    };
    request.onerror = () => {
      database = undefined;
      reject(request.error);
    };
  }));

async function transact<T>(stores: string[], mode: IDBTransactionMode, work: (t: IDBTransaction) => IDBRequest<T> | void): Promise<T> {
  const t = (await open()).transaction(stores, mode);
  const request = work(t);
  return new Promise((resolve, reject) => {
    t.oncomplete = () => resolve(request?.result as T);
    t.onerror = t.onabort = () => reject(t.error);
  });
}

export const listProjects = async () => (await transact<ProjectInfo[]>(['projects'], 'readonly', (t) => t.objectStore('projects').getAll())).sort((a, b) => b.updated - a.updated);
export const loadScene = (id: string) => transact<StoredScene | undefined>(['scenes'], 'readonly', (t) => t.objectStore('scenes').get(id));
export const saveProject = (info: ProjectInfo, scene: StoredScene) =>
  transact(['projects', 'scenes'], 'readwrite', (t) => {
    t.objectStore('projects').put(info);
    t.objectStore('scenes').put(scene, info.id);
  });
export const deleteProject = (id: string) =>
  transact(['projects', 'scenes'], 'readwrite', (t) => {
    t.objectStore('projects').delete(id);
    t.objectStore('scenes').delete(id);
  });

/** A model on its way from one page to the next. */
const HANDOFF = 'handoff';
export const carry = async (objects: { name: string; mesh: MeshData }[]) => {
  await transact(['scenes'], 'readwrite', (t) => void t.objectStore('scenes').put({ objects }, HANDOFF));
  sessionStorage.setItem('crater-handoff', '1');
};
export async function carried(): Promise<{ name: string; mesh: MeshData }[] | undefined> {
  if (!sessionStorage.getItem('crater-handoff')) return;
  sessionStorage.removeItem('crater-handoff');
  const scene = (await loadScene(HANDOFF)) as unknown as { objects: { name: string; mesh: MeshData }[] } | undefined;
  await transact(['scenes'], 'readwrite', (t) => void t.objectStore('scenes').delete(HANDOFF));
  return scene?.objects;
}

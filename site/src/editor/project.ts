// Where a project lives: always in the browser's own storage, saved a moment
// after each change, and in a .crater file on disk when the visitor wants one.
import { download } from '../tools/files';
import { deleteProject, listProjects, loadScene, saveProject, type ProjectInfo } from '../tools/store';
import { MODIFIERS } from '../tools/ops';
import { isUnit, type Unit } from '../tools/units';
import type { Loose, Modifier, SceneObject } from './scene';

const MAGIC = 0x52545243; // "CRTR"
type Content = Loose[];

/** One file: a JSON list of objects, then their numbers as they are in memory. */
export function pack(name: string, objects: readonly SceneObject[], unit: Unit): Blob {
  const place = (id?: number) => {
    const i = objects.findIndex((o) => o.id === id);
    return i < 0 ? undefined : i;
  };
  const meshes = [...new Set(objects.map((o) => o.mesh))];
  const head = new TextEncoder().encode(
    JSON.stringify({
      crater: 1,
      name,
      unit,
      meshes: meshes.map((m) => [m.positions.length, m.indices.length]),
      objects: objects.map((o) => ({ name: o.name, matrix: o.matrix, visible: o.visible, mesh: meshes.indexOf(o.mesh), modifiers: o.modifiers?.length ? o.modifiers.map((m) => ({ ...m, target: place(m.target) })) : undefined })),
    }),
  );
  const size = Math.ceil(head.length / 4) * 4;
  const start = new Uint8Array(8 + size).fill(32);
  new DataView(start.buffer).setUint32(0, MAGIC, true);
  new DataView(start.buffer).setUint32(4, size, true);
  start.set(head, 8);
  return new Blob([start, ...meshes.flatMap((m) => [m.positions as BlobPart, m.indices as BlobPart])], { type: 'application/octet-stream' });
}

export async function unpack(file: File): Promise<{ name: string; objects: Content; unit: Unit }> {
  const buffer = await file.arrayBuffer();
  const view = new DataView(buffer);
  if (buffer.byteLength < 8 || view.getUint32(0, true) !== MAGIC) throw new Error('This is not a Crater project.');
  const size = view.getUint32(4, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, size)));
  let at = 8 + size;
  const meshes = (head.meshes as [number, number][]).map(([p, i]) => {
    const positions = new Float32Array(buffer.slice(at, (at += p * 4)));
    const indices = new Uint32Array(buffer.slice(at, (at += i * 4)));
    if (positions.length !== p || indices.length !== i || indices.some((v) => v * 3 >= p)) throw new Error('This project file is damaged.');
    return { positions, indices };
  });
  return {
    name: String(head.name || 'Untitled'),
    unit: isUnit(head.unit) ? head.unit : 'mm',
    objects: head.objects.map((o: { name: string; matrix: number[]; visible: boolean; mesh: number; modifiers?: Modifier[] }, id: number) => ({
      id,
      name: String(o.name),
      matrix: o.matrix,
      visible: o.visible,
      mesh: meshes[o.mesh],
      // From a newer version of the editor: what this one does not know is left out.
      ...(o.modifiers && { modifiers: o.modifiers.filter((m) => MODIFIERS.has(m.op)).map(({ op, values, on, target }, i) => ({ id: i + 1, op, values: { ...values }, on: !!on, target })) }),
    })),
  };
}

interface FileHandle {
  createWritable(): Promise<{ write(data: Blob): Promise<void>; close(): Promise<void> }>;
}

export class Project {
  id: string = crypto.randomUUID();
  name = 'Untitled';
  unit: Unit = 'mm';
  private handle?: FileHandle;
  private timer = 0;
  private release?: () => void;
  /** Bumped by every change, so a save knows if it is still the newest. */
  private version = 0;

  constructor(
    private objects: () => readonly SceneObject[],
    private thumbnail: () => string,
    private say: (state: 'saving' | 'saved' | 'failed') => void,
  ) {
    // Leaving the page in the second before the next save.
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'hidden' && this.timer) void this.store();
    });
  }

  changed() {
    this.version++;
    this.say('saving');
    clearTimeout(this.timer);
    this.timer = window.setTimeout(() => void this.store(), 700);
  }

  /** Writes the project to the browser's storage now. */
  async store() {
    clearTimeout(this.timer);
    this.timer = 0;
    const version = this.version;
    const objects = this.objects();
    if (!objects.length) {
      await deleteProject(this.id).catch(() => {});
      return this.say('saved');
    }
    const info: ProjectInfo = { id: this.id, name: this.name, updated: Date.now(), objects: objects.length, triangles: objects.reduce((n, o) => n + o.mesh.indices.length / 3, 0), thumbnail: this.thumbnail() };
    try {
      await saveProject(info, { objects: objects as SceneObject[], unit: this.unit });
      localStorage.setItem('crater-project', this.id);
      if (version === this.version) this.say('saved');
    } catch {
      this.say('failed');
    }
  }

  /** One tab per project: two would overwrite each other. False when another tab has it. */
  private async claim(id: string): Promise<boolean> {
    if (!navigator.locks) return true;
    return new Promise((resolve) => {
      void navigator.locks.request(`crater-project-${id}`, { ifAvailable: true }, (lock) => {
        if (!lock) return resolve(false);
        this.release?.();
        resolve(true);
        return new Promise<void>((done) => (this.release = done));
      });
    });
  }

  fresh(name = 'Untitled') {
    this.id = crypto.randomUUID();
    this.name = name;
    this.handle = undefined;
    void this.claim(this.id);
  }

  async open(id: string): Promise<Content | 'busy' | undefined> {
    const [scene, list] = await Promise.all([loadScene(id), listProjects()]);
    const info = list.find((p) => p.id === id);
    if (!scene || !info) return;
    if (id !== this.id && !(await this.claim(id))) return 'busy';
    this.id = id;
    this.name = info.name;
    this.unit = isUnit(scene.unit) ? scene.unit : 'mm';
    this.handle = undefined;
    localStorage.setItem('crater-project', id);
    return scene.objects;
  }

  /** The project of the last visit. */
  async last(): Promise<Content | undefined> {
    const id = localStorage.getItem('crater-project');
    const content = id ? await this.open(id).catch(() => undefined) : undefined;
    return content === 'busy' ? undefined : content;
  }

  /** Saves a .crater file; the second time into the same file. Resolves to its name. */
  async saveFile(): Promise<string | undefined> {
    // The browser may clear storage when the disk is full; ask it not to.
    void navigator.storage?.persist?.();
    const blob = pack(this.name, this.objects(), this.unit);
    const picker = (window as unknown as { showSaveFilePicker?: (o: object) => Promise<FileHandle & { name: string }> }).showSaveFilePicker;
    if (!picker) {
      download(blob, `${this.name}.crater`);
      return `${this.name}.crater`;
    }
    try {
      this.handle ??= await picker({ suggestedName: `${this.name}.crater`, types: [{ description: 'Crater project', accept: { 'application/octet-stream': ['.crater'] } }] });
    } catch {
      return; // closed without choosing
    }
    const out = await this.handle.createWritable();
    await out.write(blob);
    await out.close();
    return (this.handle as FileHandle & { name: string }).name;
  }

  adopt(handle?: FileHandle) {
    this.handle = handle;
  }
}

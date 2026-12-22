// Live models, registered with the worker once under their own name, so
// `crater().site(name, ...)` and the worker's named ops work as for the baked
// meshes. A name is one of three kinds:
//   a procedural model (catalog.ts), generated on the page;
//   'model:<feature>', a real model from data/models.json (src/models);
//   anything else, a baked .cmesh.
//
// `useMesh` is a drop-in for kit's. `showModel` draws a model in plaster in
// place of the plate's baked mesh, for drivers that only draw overlays.
import { isAssetModel, loadModelAsset } from '../../models';
import { crater } from '../client';
import type { LiveContext } from '../controller';
import { LiveSurface, takeOver, useMesh as useBakedMesh } from '../kit';
import { MODELS } from './catalog';
import type { Model } from './geometry';

const cache = new Map<string, Promise<Model>>();

/** Machined parts read best flat-shaded; organic ones smooth. */
const FLAT = new Set(['gear', 'bracket', 'nut', 'dome', 'knob']);

export function isModel(name: string): boolean {
  return name in MODELS || isAssetModel(name);
}

export function useModel(name: string, meshBase?: string): Promise<Model> {
  if (!cache.has(name)) {
    let made: Promise<Model>;
    if (isAssetModel(name)) {
      made = loadModelAsset(name, meshBase);
    } else {
      const make = MODELS[name];
      if (!make) throw new Error(`unknown live model ${name}`);
      made = Promise.resolve(make());
    }
    cache.set(
      name,
      made.then((model) =>
        crater()
          .call({ op: 'mesh', name, positions: model.positions.slice(), indices: model.indices.slice() })
          .then(() => model),
      ),
    );
  }
  return cache.get(name)!;
}

/** A live model by name, or the baked mesh of that name. */
export function useMesh(name: string, meshBase: string): Promise<Model> {
  return isModel(name) ? useModel(name, meshBase) : useBakedMesh(name, meshBase);
}

/** True for a model that reads best flat-shaded (a machined part, a low-poly asset). */
export async function flatShaded(name: string, meshBase?: string): Promise<boolean> {
  return isAssetModel(name) ? (await loadModelAsset(name, meshBase)).entry.shading === 'flat' : FLAT.has(name);
}

/**
 * Draws a live model in place of the plate's baked mesh. Returns the undo
 * for `close()`. A baked name draws nothing (the plate already does).
 */
export async function showModel(ctx: LiveContext, name: string): Promise<() => void> {
  if (!isModel(name)) return () => {};
  const model = await useModel(name, ctx.meshBase);
  const surface = new LiveSurface(ctx.plate, ctx.model);
  const flat = await flatShaded(name, ctx.meshBase);
  if (flat) surface.setFaces(model.positions, model.indices);
  else surface.setIndexed(model.positions, model.indices);
  const restore = takeOver(ctx.plate);
  return () => {
    surface.dispose();
    restore();
  };
}

export type { Model };

// Midpoint subdivision, live every frame: the subdivision driver with the
// midpoint scheme (every triangle into four, facets kept), with the same
// options: the level and the cage's twist. See subdivision.ts.
import type { LiveDriver } from './controller';
import { subdivisionDriver, TORUS_CAGE } from './subdivision';

export function midpointDriver(meshName = TORUS_CAGE): LiveDriver {
  return subdivisionDriver(meshName, 'midpoint');
}

// Radius outliers, live every frame: the outliers preview, started on its
// radius filter. Stray samples drift around a rock's cloud; every frame Crater
// counts each sample's neighbours within the radius and flags the sparse ones.
import type { LiveDriver } from './controller';
import { outliersDriver } from './outliers';

export function radiusDriver(meshName = 'rock'): LiveDriver {
  return outliersDriver(meshName, 6000, 320, 'radius');
}

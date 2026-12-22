// Point-to-plane ICP, live every frame: the rigid ICP plate's loop (a fresh
// out-of-place scan each cycle, one more iteration allowed every frame),
// solved against the target's tangent planes with the exact closest-triangle
// rule. The same options: the iteration cap, the scan's misplacement and its
// noise.
import type { LiveDriver } from './controller';
import { icpDriver } from './icp';

export function icpPlaneDriver(meshName = 'csg'): LiveDriver {
  return icpDriver(meshName, 'icpPlane');
}

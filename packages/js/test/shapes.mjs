import * as THREE from 'three';

/** Shapes as three.js makes them, with doubled corners at every seam. */
export const shapes = {
  box: () => new THREE.BoxGeometry(1, 1, 1),
  sphere: () => new THREE.SphereGeometry(0.6, 48, 32),
  cylinder: () => new THREE.CylinderGeometry(0.3, 0.3, 2, 48),
  cone: () => new THREE.ConeGeometry(0.5, 1, 32),
  capsule: () => new THREE.CapsuleGeometry(0.3, 0.6, 12, 24),
  torus: () => new THREE.TorusGeometry(0.5, 0.2, 24, 64),
  knot: () => new THREE.TorusKnotGeometry(0.5, 0.15, 128, 24),
  loose: () => new THREE.SphereGeometry(0.6, 24, 16).toNonIndexed(),
};

/** The largest angle, as a cosine, between a stored normal and its triangle. */
export function worstNormal({ positions, normals, indices }) {
  const corner = (values, i) => new THREE.Vector3().fromArray(values, indices[i] * 3);
  let worst = 1;
  for (let t = 0; t < indices.length; t += 3) {
    const [a, b, c] = [0, 1, 2].map((k) => corner(positions, t + k));
    const flat = b.sub(a).cross(c.sub(a));
    // Slivers have no direction worth checking.
    if (flat.length() < 1e-7) continue;
    flat.normalize();
    for (let k = 0; k < 3; k++) worst = Math.min(worst, flat.dot(corner(normals, t + k)));
  }
  return worst;
}

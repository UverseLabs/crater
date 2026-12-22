// Shared helpers of the point-cloud filter previews (voxels, duplicates,
// outliers): deterministic surface samples and mask splitting.
import { rng } from './kit';

export const fmt = (n: number) => n.toLocaleString('en-US');

/** Area-weighted samples on a mesh surface, deterministic for a seed. */
export function surfaceSamples(positions: Float32Array, indices: Uint32Array, count: number, seed: number): Float32Array {
  const faces = indices.length / 3;
  const cumulative = new Float64Array(faces);
  let total = 0;
  for (let f = 0; f < faces; f++) {
    const [a, b, c] = [indices[f * 3] * 3, indices[f * 3 + 1] * 3, indices[f * 3 + 2] * 3];
    const ux = positions[b] - positions[a], uy = positions[b + 1] - positions[a + 1], uz = positions[b + 2] - positions[a + 2];
    const vx = positions[c] - positions[a], vy = positions[c + 1] - positions[a + 1], vz = positions[c + 2] - positions[a + 2];
    total += 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
    cumulative[f] = total;
  }
  const r = rng(seed);
  const out = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    const pick = r() * total;
    let lo = 0;
    let hi = faces - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (cumulative[mid] < pick) lo = mid + 1;
      else hi = mid;
    }
    let s = r();
    let t = r();
    if (s + t > 1) [s, t] = [1 - s, 1 - t];
    const [a, b, c] = [indices[lo * 3] * 3, indices[lo * 3 + 1] * 3, indices[lo * 3 + 2] * 3];
    for (let k = 0; k < 3; k++) out[i * 3 + k] = positions[a + k] + s * (positions[b + k] - positions[a + k]) + t * (positions[c + k] - positions[a + k]);
  }
  return out;
}

/** Splits a cloud by a 0/1 mask into (unset, set) xyz arrays. */
export function split(points: Float32Array, mask: Uint8Array): [Float32Array, Float32Array] {
  let set = 0;
  for (const m of mask) set += m;
  const a = new Float32Array((mask.length - set) * 3);
  const b = new Float32Array(set * 3);
  let ia = 0;
  let ib = 0;
  for (let i = 0; i < mask.length; i++) {
    const target = mask[i] ? b : a;
    const at = mask[i] ? ib++ : ia++;
    target[at * 3] = points[i * 3];
    target[at * 3 + 1] = points[i * 3 + 1];
    target[at * 3 + 2] = points[i * 3 + 2];
  }
  return [a, b];
}


/** Area-weighted normals of the vertices, not normalised. */
export function vertexSums(positions: Float32Array, indices: Uint32Array): Float32Array {
  const normal = new Float32Array(positions.length);
  for (let f = 0; f < indices.length; f += 3) {
    const a = indices[f] * 3, b = indices[f + 1] * 3, c = indices[f + 2] * 3;
    const ux = positions[b] - positions[a], uy = positions[b + 1] - positions[a + 1], uz = positions[b + 2] - positions[a + 2];
    const vx = positions[c] - positions[a], vy = positions[c + 1] - positions[a + 1], vz = positions[c + 2] - positions[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    normal[a] += nx, normal[a + 1] += ny, normal[a + 2] += nz;
    normal[b] += nx, normal[b + 1] += ny, normal[b + 2] += nz;
    normal[c] += nx, normal[c + 1] += ny, normal[c + 2] += nz;
  }
  return normal;
}

/** In place, to length one; a vertex without a normal stays zero. */
export function normalise(normal: Float32Array): Float32Array {
  for (let v = 0; v < normal.length; v += 3) {
    const x = normal[v], y = normal[v + 1], z = normal[v + 2];
    const length = Math.sqrt(x * x + y * y + z * z) || 1;
    normal[v] = x / length, normal[v + 1] = y / length, normal[v + 2] = z / length;
  }
  return normal;
}

/**
 * A cheap cavity term per vertex, for the studio material's occlusion: how far
 * the edge-adjacent neighbours rise above the vertex's tangent plane (mean
 * cosine of the edge against the area-weighted normal). Creases and folds
 * (neighbours above the plane) darken; convex and flat vertices stay at 1.
 * Scale-free, O(triangles), recomputed with each new shape.
 */
export function cavity(positions: Float32Array, indices: Uint32Array, normal = normalise(vertexSums(positions, indices))): Float32Array {
  const n = positions.length / 3;
  const sum = new Float32Array(n);
  const count = new Uint16Array(n);
  for (let f = 0; f < indices.length; f += 3) {
    let from = indices[f + 2];
    for (let k = 0; k < 3; k++) {
      const to = indices[f + k];
      const i = from * 3, j = to * 3;
      const dx = positions[j] - positions[i], dy = positions[j + 1] - positions[i + 1], dz = positions[j + 2] - positions[i + 2];
      const len = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1;
      // Its other end is counted by the face on the other side.
      sum[from] += (normal[i] * dx + normal[i + 1] * dy + normal[i + 2] * dz) / len;
      count[from]++;
      from = to;
    }
  }
  const out = new Float32Array(n);
  for (let v = 0; v < n; v++) out[v] = Math.max(0.42, 1 - Math.max(0, count[v] ? sum[v] / count[v] : 0) * 2.2);
  return out;
}

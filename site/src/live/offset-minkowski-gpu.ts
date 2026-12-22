// Adapt the two certified WebGPU downloads to the CPU previews' return shapes.
interface Owned<T> {
  download(): Promise<T>;
  free(): void;
}

export interface OffsetPlan {
  trySurface(distance: number): Promise<(Owned<Uint32Array> & { readonly buffer: GPUBuffer }) | null>;
}

interface Mesh {
  positions: Float32Array;
  indices: Uint32Array;
}

interface SumReport {
  operation: string;
  dimension: string;
  sourcePairCount: number;
  mesh: {
    takePositions(): Float32Array;
    takeIndices(): Uint32Array;
    free(): void;
  };
}

interface SumDevice {
  prepareMinkowskiReport(left: Float32Array, right: Float32Array): Promise<{
    tryResident(difference: boolean): Promise<Owned<SumReport> | undefined>;
    free(): void;
  }>;
}

export async function gpuMinkowskiSum(gpu: SumDevice, left: Float32Array, right: Float32Array): Promise<Mesh> {
  // Both point sets can change on every frame. Preparation is inside this call.
  const plan = await gpu.prepareMinkowskiReport(left, right);
  try {
    const held = await plan.tryResident(false);
    if (!held) throw new Error('GPU preview unavailable: The GPU could not verify this sum.');
    try {
      const { mesh, operation, dimension, sourcePairCount } = await held.download();
      try {
        if (operation !== 'sum' || dimension !== 'volume' || sourcePairCount !== (left.length / 3) * (right.length / 3)) {
          throw new Error('Invalid Minkowski report');
        }
        return { positions: mesh.takePositions(), indices: mesh.takeIndices() };
      } finally {
        mesh.free();
      }
    } finally {
      held.free();
    }
  } finally {
    plan.free();
  }
}

export async function gpuOffset(plan: OffsetPlan, source: Mesh, distance: number) {
  const held = await plan.trySurface(distance);
  if (!held) throw new Error('GPU preview unavailable: The GPU could not verify this offset.');
  try {
    return unpackOffset(await held.download(), source, distance);
  } finally {
    held.free();
  }
}

// GpuContactSurfaceOffset packs 26 header words, each xyz and triangle with
// its source ID, then one (face A, face B, contact kind) triple per contact.
function unpackOffset(words: Uint32Array, source: Mesh, distance: number) {
  const nv = source.positions.length / 3, nf = source.indices.length / 3;
  const contacts = words[4];
  const start = 26 + 4 * (nv + nf);
  if (words.length !== start + 3 * contacts || words[10] !== nv || words[11] !== nf || words[3] !== 0) {
    throw new Error('Invalid offset report');
  }
  const amount = new DataView(new ArrayBuffer(8));
  amount.setUint32(0, words[8]);
  amount.setUint32(4, words[9]);
  if (amount.getFloat64(0) !== distance) throw new Error('Offset distance mismatch');

  const xyz = new Uint32Array(3 * nv);
  const indices = new Uint32Array(3 * nf);
  for (let v = 0, i = 26; v < nv; v++, i += 4) {
    if (words[i + 3] !== v) throw new Error('Invalid offset vertex order');
    xyz[3 * v] = words[i];
    xyz[3 * v + 1] = words[i + 1];
    xyz[3 * v + 2] = words[i + 2];
  }
  for (let f = 0, i = 26 + 4 * nv; f < nf; f++, i += 4) {
    if (words[i + 3] !== f) throw new Error('Invalid offset face order');
    for (let j = 0; j < 3; j++) {
      if (words[i + j] !== source.indices[3 * f + j]) throw new Error('Invalid offset topology');
      indices[3 * f + j] = words[i + j];
    }
  }
  const pairs = new Uint32Array(2 * contacts);
  for (let p = 0, i = start; p < contacts; p++, i += 3) {
    if (words[i] >= nf || words[i + 1] >= nf || words[i + 2] < 1 || words[i + 2] > 5) {
      throw new Error('Invalid offset contact');
    }
    pairs[2 * p] = words[i];
    pairs[2 * p + 1] = words[i + 1];
  }
  return { positions: new Float32Array(xyz.buffer), indices, pairs, embedded: contacts === 0, tests: words[1], degenerate: 0 };
}

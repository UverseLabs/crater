export interface IndexedGeometry {
  positions: Float32Array
  indices: Uint32Array
}

/**
 * Re-index geometry-only fixture data at exactly equal positions.
 *
 * glTF render seams commonly duplicate an otherwise geometric vertex for
 * materials, normals, or texture coordinates. BoolCompute's fixture loaders
 * intentionally discard those attributes, so preserving their split indices
 * would make a closed surface appear open. No tolerance is used here.
 */
export function weldExactPositionFrames(
  frames: readonly IndexedGeometry[],
): IndexedGeometry[] {
  const first = frames[0]
  if (!first) return []
  const sourceVertexCount = first.positions.length / 3
  const firstBits = positionBits(first.positions)
  const remap = new Uint32Array(sourceVertexCount)
  const representatives: number[] = []
  const unique = new Map<string, number>()

  for (let source = 0; source < sourceVertexCount; source += 1) {
    const offset = source * 3
    const key = `${canonicalZero(firstBits[offset])}:${canonicalZero(firstBits[offset + 1])}:${canonicalZero(firstBits[offset + 2])}`
    let welded = unique.get(key)
    if (welded === undefined) {
      welded = representatives.length
      unique.set(key, welded)
      representatives.push(source)
    }
    remap[source] = welded
  }

  const indices: number[] = []
  for (let triangle = 0; triangle < first.indices.length; triangle += 3) {
    const a = remap[first.indices[triangle]]
    const b = remap[first.indices[triangle + 1]]
    const c = remap[first.indices[triangle + 2]]
    if (a !== b && b !== c && c !== a) indices.push(a, b, c)
  }
  const weldedIndices = Uint32Array.from(indices)

  return frames.map((frame, frameIndex) => {
    if (frame.positions.length / 3 !== sourceVertexCount) {
      throw new Error(
        `exact-position weld frame ${frameIndex} has ${frame.positions.length / 3} vertices, expected ${sourceVertexCount}`,
      )
    }
    if (frame.indices.length !== first.indices.length) {
      throw new Error(
        `exact-position weld frame ${frameIndex} has ${frame.indices.length} indices, expected ${first.indices.length}`,
      )
    }
    for (let index = 0; index < frame.indices.length; index += 1) {
      if (frame.indices[index] !== first.indices[index]) {
        throw new Error(
          `exact-position weld frame ${frameIndex} changes source index ${index}`,
        )
      }
    }
    const bits = positionBits(frame.positions)
    for (let source = 0; source < sourceVertexCount; source += 1) {
      const representative = representatives[remap[source]]
      if (!samePosition(bits, source, representative)) {
        throw new Error(
          `exact-position weld frame ${frameIndex} separates source vertex ${source} from ${representative}`,
        )
      }
    }
    const positions = new Float32Array(representatives.length * 3)
    for (let welded = 0; welded < representatives.length; welded += 1) {
      const sourceOffset = representatives[welded] * 3
      positions[welded * 3] = frame.positions[sourceOffset]
      positions[welded * 3 + 1] = frame.positions[sourceOffset + 1]
      positions[welded * 3 + 2] = frame.positions[sourceOffset + 2]
    }
    return { positions, indices: weldedIndices }
  })
}

export function weldExactPositions(geometry: IndexedGeometry): IndexedGeometry {
  return weldExactPositionFrames([geometry])[0]
}

function positionBits(positions: Float32Array): Uint32Array {
  return new Uint32Array(positions.buffer, positions.byteOffset, positions.length)
}

function canonicalZero(bits: number): number {
  return bits === 0x8000_0000 ? 0 : bits
}

function samePosition(bits: Uint32Array, left: number, right: number): boolean {
  const leftOffset = left * 3
  const rightOffset = right * 3
  return canonicalZero(bits[leftOffset]) === canonicalZero(bits[rightOffset])
    && canonicalZero(bits[leftOffset + 1]) === canonicalZero(bits[rightOffset + 1])
    && canonicalZero(bits[leftOffset + 2]) === canonicalZero(bits[rightOffset + 2])
}

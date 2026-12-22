import rockBufferUrl from '../../../benchmarks/assets/polyhaven/rock_07/rock_07.bin?url'
import rockDocumentSource from '../../../benchmarks/assets/polyhaven/rock_07/rock_07_1k.gltf?raw'
import { weldExactPositions } from './exactPositionWeld'

interface GltfDocument {
  scene?: number
  scenes: Array<{ nodes?: number[] }>
  nodes: Array<{
    mesh?: number
    children?: number[]
    matrix?: number[]
    translation?: number[]
    rotation?: number[]
    scale?: number[]
  }>
  meshes: Array<{
    primitives: Array<{
      attributes: { POSITION?: number }
      indices?: number
      mode?: number
    }>
  }>
  accessors: Array<{
    bufferView: number
    byteOffset?: number
    componentType: number
    count: number
    type: string
  }>
  bufferViews: Array<{
    buffer: number
    byteOffset?: number
    byteLength: number
    byteStride?: number
  }>
  buffers: Array<{ byteLength: number; uri?: string }>
}

interface RealRockGeometry {
  positions: Float32Array
  indices: Uint32Array
}

type Matrix4 = Float32Array

const GLTF_TRIANGLES = 4
const GLTF_FLOAT = 5_126
const GLTF_UNSIGNED_BYTE = 5_121
const GLTF_UNSIGNED_SHORT = 5_123
const GLTF_UNSIGNED_INT = 5_125

export async function loadRealRockGeometry(): Promise<RealRockGeometry> {
  const document = JSON.parse(rockDocumentSource) as GltfDocument
  if (document.buffers.length !== 1) {
    throw new Error(`Rock 07 expected one glTF buffer, found ${document.buffers.length}`)
  }
  const response = await fetch(rockBufferUrl)
  if (!response.ok) {
    throw new Error(`Rock 07 geometry fetch failed: ${response.status} ${response.statusText}`)
  }
  const binary = await response.arrayBuffer()
  if (binary.byteLength < document.buffers[0].byteLength) {
    throw new Error(
      `Rock 07 buffer is truncated: ${binary.byteLength}/${document.buffers[0].byteLength} bytes`,
    )
  }

  const positions: number[] = []
  const indices: number[] = []
  const scene = document.scenes[document.scene ?? 0]
  if (!scene) throw new Error('Rock 07 glTF has no default scene')
  for (const node of scene.nodes ?? []) {
    appendNode(document, binary, node, identityMatrix(), positions, indices)
  }
  if (positions.length / 3 !== 7_914 || indices.length / 3 !== 14_844) {
    throw new Error(
      `Rock 07 geometry identity mismatch: ${positions.length / 3} vertices, ${indices.length / 3} triangles`,
    )
  }
  return weldExactPositions({
    positions: Float32Array.from(positions),
    indices: Uint32Array.from(indices),
  })
}

function appendNode(
  document: GltfDocument,
  binary: ArrayBuffer,
  nodeIndex: number,
  parentTransform: Matrix4,
  positions: number[],
  indices: number[],
): void {
  const node = document.nodes[nodeIndex]
  if (!node) throw new Error(`Rock 07 references missing node ${nodeIndex}`)
  const worldTransform = multiplyMatrices(parentTransform, nodeMatrix(node))
  if (node.mesh !== undefined) {
    const mesh = document.meshes[node.mesh]
    if (!mesh) throw new Error(`Rock 07 references missing mesh ${node.mesh}`)
    for (const primitive of mesh.primitives) {
      if ((primitive.mode ?? GLTF_TRIANGLES) !== GLTF_TRIANGLES) {
        throw new Error('Rock 07 contains a non-triangle glTF primitive')
      }
      const positionAccessor = primitive.attributes.POSITION
      if (positionAccessor === undefined) {
        throw new Error('Rock 07 primitive has no POSITION accessor')
      }
      const primitivePositions = readPositions(document, binary, positionAccessor)
      const baseVertex = positions.length / 3
      for (let index = 0; index < primitivePositions.length; index += 3) {
        const [x, y, z] = transformPoint(
          worldTransform,
          primitivePositions[index],
          primitivePositions[index + 1],
          primitivePositions[index + 2],
        )
        positions.push(x, y, z)
      }
      const primitiveIndices = primitive.indices === undefined
        ? Uint32Array.from({ length: primitivePositions.length / 3 }, (_, index) => index)
        : readIndices(document, binary, primitive.indices)
      if (primitiveIndices.length % 3 !== 0) {
        throw new Error('Rock 07 triangle index count is not divisible by three')
      }
      for (const index of primitiveIndices) indices.push(baseVertex + index)
    }
  }
  for (const child of node.children ?? []) {
    appendNode(document, binary, child, worldTransform, positions, indices)
  }
}

function readPositions(
  document: GltfDocument,
  binary: ArrayBuffer,
  accessorIndex: number,
): Float32Array {
  const accessor = document.accessors[accessorIndex]
  if (!accessor || accessor.componentType !== GLTF_FLOAT || accessor.type !== 'VEC3') {
    throw new Error(`Rock 07 POSITION accessor ${accessorIndex} is not float VEC3`)
  }
  const view = document.bufferViews[accessor.bufferView]
  if (!view || view.buffer !== 0) {
    throw new Error(`Rock 07 POSITION accessor ${accessorIndex} references an invalid buffer`)
  }
  const offset = (view.byteOffset ?? 0) + (accessor.byteOffset ?? 0)
  const stride = view.byteStride ?? 12
  const result = new Float32Array(accessor.count * 3)
  const data = new DataView(binary)
  for (let vertex = 0; vertex < accessor.count; vertex += 1) {
    const source = offset + vertex * stride
    const target = vertex * 3
    result[target] = data.getFloat32(source, true)
    result[target + 1] = data.getFloat32(source + 4, true)
    result[target + 2] = data.getFloat32(source + 8, true)
  }
  return result
}

function readIndices(
  document: GltfDocument,
  binary: ArrayBuffer,
  accessorIndex: number,
): Uint32Array {
  const accessor = document.accessors[accessorIndex]
  if (!accessor || accessor.type !== 'SCALAR') {
    throw new Error(`Rock 07 index accessor ${accessorIndex} is not SCALAR`)
  }
  const componentBytes = indexComponentBytes(accessor.componentType)
  const view = document.bufferViews[accessor.bufferView]
  if (!view || view.buffer !== 0) {
    throw new Error(`Rock 07 index accessor ${accessorIndex} references an invalid buffer`)
  }
  const offset = (view.byteOffset ?? 0) + (accessor.byteOffset ?? 0)
  const stride = view.byteStride ?? componentBytes
  const result = new Uint32Array(accessor.count)
  const data = new DataView(binary)
  for (let index = 0; index < accessor.count; index += 1) {
    const source = offset + index * stride
    switch (accessor.componentType) {
      case GLTF_UNSIGNED_BYTE:
        result[index] = data.getUint8(source)
        break
      case GLTF_UNSIGNED_SHORT:
        result[index] = data.getUint16(source, true)
        break
      case GLTF_UNSIGNED_INT:
        result[index] = data.getUint32(source, true)
        break
    }
  }
  return result
}

function indexComponentBytes(componentType: number): number {
  switch (componentType) {
    case GLTF_UNSIGNED_BYTE:
      return 1
    case GLTF_UNSIGNED_SHORT:
      return 2
    case GLTF_UNSIGNED_INT:
      return 4
    default:
      throw new Error(`Rock 07 uses unsupported index component ${componentType}`)
  }
}

function identityMatrix(): Matrix4 {
  return Float32Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
}

function nodeMatrix(node: GltfDocument['nodes'][number]): Matrix4 {
  if (node.matrix) {
    if (node.matrix.length !== 16) throw new Error('Rock 07 node matrix is not 4×4')
    return Float32Array.from(node.matrix)
  }
  const [x, y, z, w] = node.rotation ?? [0, 0, 0, 1]
  const [sx, sy, sz] = node.scale ?? [1, 1, 1]
  const [tx, ty, tz] = node.translation ?? [0, 0, 0]
  const xx = x * x
  const yy = y * y
  const zz = z * z
  const xy = x * y
  const xz = x * z
  const yz = y * z
  const wx = w * x
  const wy = w * y
  const wz = w * z
  return Float32Array.of(
    (1 - 2 * (yy + zz)) * sx,
    (2 * (xy + wz)) * sx,
    (2 * (xz - wy)) * sx,
    0,
    (2 * (xy - wz)) * sy,
    (1 - 2 * (xx + zz)) * sy,
    (2 * (yz + wx)) * sy,
    0,
    (2 * (xz + wy)) * sz,
    (2 * (yz - wx)) * sz,
    (1 - 2 * (xx + yy)) * sz,
    0,
    tx,
    ty,
    tz,
    1,
  )
}

function multiplyMatrices(a: Matrix4, b: Matrix4): Matrix4 {
  const result = new Float32Array(16)
  for (let column = 0; column < 4; column += 1) {
    for (let row = 0; row < 4; row += 1) {
      let value = 0
      for (let inner = 0; inner < 4; inner += 1) {
        value += a[inner * 4 + row] * b[column * 4 + inner]
      }
      result[column * 4 + row] = value
    }
  }
  return result
}

function transformPoint(matrix: Matrix4, x: number, y: number, z: number): [number, number, number] {
  return [
    matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12],
    matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13],
    matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14],
  ]
}

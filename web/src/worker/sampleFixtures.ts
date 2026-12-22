import triceratopsBufferUrl from '../../../benchmarks/assets/sketchfab/animated_triceratops_skeleton/scene.bin?url'
import triceratopsDocumentSource from '../../../benchmarks/assets/sketchfab/animated_triceratops_skeleton/scene.gltf?raw'
import lionBufferUrl from '../../../benchmarks/assets/sketchfab/lion_sculpture/scene.bin?url'
import lionDocumentSource from '../../../benchmarks/assets/sketchfab/lion_sculpture/scene.gltf?raw'
import tyrannosaurusBufferUrl from '../../../benchmarks/assets/sketchfab/tyrannosaurus_rex_skull/scene.bin?url'
import tyrannosaurusDocumentSource from '../../../benchmarks/assets/sketchfab/tyrannosaurus_rex_skull/scene.gltf?raw'
import { weldExactPositionFrames } from './exactPositionWeld'

export type SampleFixture = 'lion' | 'tyrannosaurus' | 'triceratops'

export interface FixtureGeometry {
  positions: Float32Array
  indices: Uint32Array
}

export interface FixtureSet {
  frames: FixtureGeometry[]
  animationName?: string
}

interface GltfDocument {
  scene?: number
  scenes: Array<{ nodes?: number[] }>
  nodes: Array<{
    mesh?: number
    skin?: number
    children?: number[]
    matrix?: number[]
    translation?: number[]
    rotation?: number[]
    scale?: number[]
  }>
  meshes: Array<{
    primitives: Array<{
      attributes: {
        POSITION?: number
        JOINTS_0?: number
        WEIGHTS_0?: number
      }
      indices?: number
      mode?: number
    }>
  }>
  skins?: Array<{
    inverseBindMatrices?: number
    joints: number[]
  }>
  animations?: Array<{
    name?: string
    channels: Array<{
      sampler: number
      target: { node?: number; path: 'translation' | 'rotation' | 'scale' | 'weights' }
    }>
    samplers: Array<{
      input: number
      output: number
      interpolation?: 'LINEAR' | 'STEP' | 'CUBICSPLINE'
    }>
  }>
  accessors: Array<{
    bufferView?: number
    byteOffset?: number
    componentType: number
    count: number
    type: string
    normalized?: boolean
  }>
  bufferViews: Array<{
    buffer: number
    byteOffset?: number
    byteLength: number
    byteStride?: number
  }>
  buffers: Array<{ byteLength: number; uri?: string }>
}

interface NodePose {
  matrix?: Matrix4
  translation: Vec3
  rotation: Quaternion
  scale: Vec3
}

type Matrix4 = Float32Array
type Vec3 = [number, number, number]
type Quaternion = [number, number, number, number]

const GLTF_TRIANGLES = 4
const GLTF_BYTE = 5_120
const GLTF_UNSIGNED_BYTE = 5_121
const GLTF_SHORT = 5_122
const GLTF_UNSIGNED_SHORT = 5_123
const GLTF_UNSIGNED_INT = 5_125
const GLTF_FLOAT = 5_126
const TRICERATOPS_FRAME_COUNT = 24

const sources: Record<SampleFixture, {
  document: string
  bufferUrl: string
  expectedVertices: number
  expectedTriangles: number
}> = {
  lion: {
    document: lionDocumentSource,
    bufferUrl: lionBufferUrl,
    expectedVertices: 176_331,
    expectedTriangles: 300_000,
  },
  tyrannosaurus: {
    document: tyrannosaurusDocumentSource,
    bufferUrl: tyrannosaurusBufferUrl,
    expectedVertices: 433_019,
    expectedTriangles: 618_101,
  },
  triceratops: {
    document: triceratopsDocumentSource,
    bufferUrl: triceratopsBufferUrl,
    expectedVertices: 36_951,
    expectedTriangles: 29_160,
  },
}

const fixturePromises = new Map<SampleFixture, Promise<FixtureSet>>()

export function loadSampleFixture(name: SampleFixture): Promise<FixtureSet> {
  let pending = fixturePromises.get(name)
  if (!pending) {
    pending = loadFixture(name)
    fixturePromises.set(name, pending)
  }
  return pending
}

async function loadFixture(name: SampleFixture): Promise<FixtureSet> {
  const source = sources[name]
  const document = JSON.parse(source.document) as GltfDocument
  if (document.buffers.length !== 1) {
    throw new Error(`${name} expected one glTF buffer, found ${document.buffers.length}`)
  }
  const response = await fetch(source.bufferUrl)
  if (!response.ok) {
    throw new Error(`${name} geometry fetch failed: ${response.status} ${response.statusText}`)
  }
  const binary = await response.arrayBuffer()
  if (binary.byteLength < document.buffers[0].byteLength) {
    throw new Error(
      `${name} geometry buffer is truncated: ${binary.byteLength}/${document.buffers[0].byteLength}`,
    )
  }

  const set = name === 'triceratops'
    ? bakeSkinnedFrames(document, binary, 'Armature|Walk', TRICERATOPS_FRAME_COUNT)
    : { frames: [readStaticScene(document, binary)] }
  for (const frame of set.frames) {
    assertIdentity(name, frame, source.expectedVertices, source.expectedTriangles)
  }
  return { ...set, frames: weldExactPositionFrames(set.frames) }
}

function assertIdentity(
  name: SampleFixture,
  geometry: FixtureGeometry,
  expectedVertices: number,
  expectedTriangles: number,
): void {
  if (
    geometry.positions.length / 3 !== expectedVertices ||
    geometry.indices.length / 3 !== expectedTriangles
  ) {
    throw new Error(
      `${name} geometry identity mismatch: ${geometry.positions.length / 3} vertices, ` +
      `${geometry.indices.length / 3} triangles`,
    )
  }
}

function readStaticScene(document: GltfDocument, binary: ArrayBuffer): FixtureGeometry {
  const positions: number[] = []
  const indices: number[] = []
  const scene = document.scenes[document.scene ?? 0]
  if (!scene) throw new Error('glTF has no default scene')
  for (const node of scene.nodes ?? []) {
    appendNode(document, binary, node, identityMatrix(), positions, indices)
  }
  return {
    positions: Float32Array.from(positions),
    indices: Uint32Array.from(indices),
  }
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
  if (!node) throw new Error(`glTF references missing node ${nodeIndex}`)
  const worldTransform = multiplyMatrices(parentTransform, nodeMatrix(node))
  if (node.mesh !== undefined) {
    const mesh = document.meshes[node.mesh]
    if (!mesh) throw new Error(`glTF references missing mesh ${node.mesh}`)
    for (const primitive of mesh.primitives) {
      assertTrianglePrimitive(primitive)
      const positionAccessor = primitive.attributes.POSITION
      if (positionAccessor === undefined) throw new Error('glTF primitive has no POSITION')
      const primitivePositions = readFloatAccessor(document, binary, positionAccessor, 3)
      const baseVertex = positions.length / 3
      for (let index = 0; index < primitivePositions.length; index += 3) {
        const point = transformPoint(
          worldTransform,
          primitivePositions[index],
          primitivePositions[index + 1],
          primitivePositions[index + 2],
        )
        positions.push(point[0], point[1], point[2])
      }
      const primitiveIndices = primitive.indices === undefined
        ? Uint32Array.from({ length: primitivePositions.length / 3 }, (_, index) => index)
        : readIndexAccessor(document, binary, primitive.indices)
      if (primitiveIndices.length % 3 !== 0) {
        throw new Error('glTF triangle index count is not divisible by three')
      }
      for (const index of primitiveIndices) indices.push(baseVertex + index)
    }
  }
  for (const child of node.children ?? []) {
    appendNode(document, binary, child, worldTransform, positions, indices)
  }
}

function bakeSkinnedFrames(
  document: GltfDocument,
  binary: ArrayBuffer,
  animationName: string,
  frameCount: number,
): FixtureSet {
  const meshNodes = document.nodes
    .map((node, index) => ({ node, index }))
    .filter(({ node }) => node.mesh !== undefined && node.skin !== undefined)
  if (meshNodes.length !== 1) {
    throw new Error(`animated fixture expected one skinned mesh node, found ${meshNodes.length}`)
  }
  const { node: meshNode } = meshNodes[0]
  const mesh = document.meshes[meshNode.mesh!]
  const skin = document.skins?.[meshNode.skin!]
  if (!mesh || !skin || skin.inverseBindMatrices === undefined) {
    throw new Error('animated fixture has an incomplete skin')
  }
  if (mesh.primitives.length !== 1) {
    throw new Error(`animated fixture expected one primitive, found ${mesh.primitives.length}`)
  }
  const primitive = mesh.primitives[0]
  assertTrianglePrimitive(primitive)
  const positionAccessor = primitive.attributes.POSITION
  const jointAccessor = primitive.attributes.JOINTS_0
  const weightAccessor = primitive.attributes.WEIGHTS_0
  if (
    positionAccessor === undefined ||
    jointAccessor === undefined ||
    weightAccessor === undefined ||
    primitive.indices === undefined
  ) {
    throw new Error('animated fixture is missing positions, joints, weights, or indices')
  }

  const basePositions = readFloatAccessor(document, binary, positionAccessor, 3)
  const jointIndices = readIntegerAccessor(document, binary, jointAccessor, 4)
  const weights = readFloatAccessor(document, binary, weightAccessor, 4)
  const indices = readIndexAccessor(document, binary, primitive.indices)
  const inverseBindValues = readFloatAccessor(
    document,
    binary,
    skin.inverseBindMatrices,
    16,
  )
  if (inverseBindValues.length !== skin.joints.length * 16) {
    throw new Error('animated fixture inverse-bind matrix count does not match its joints')
  }

  const animation = document.animations?.find((candidate) => candidate.name === animationName)
  if (!animation) throw new Error(`animated fixture has no '${animationName}' clip`)
  const accessorCache = new Map<number, Float32Array>()
  const readAnimationAccessor = (index: number, components: number) => {
    let values = accessorCache.get(index)
    if (!values) {
      values = readFloatAccessor(document, binary, index, components)
      accessorCache.set(index, values)
    }
    return values
  }
  let duration = 0
  for (const sampler of animation.samplers) {
    const input = readAnimationAccessor(sampler.input, 1)
    duration = Math.max(duration, input[input.length - 1] ?? 0)
  }
  if (!(duration > 0)) throw new Error(`animated fixture '${animationName}' has no duration`)

  const parents = nodeParents(document.nodes)
  const frames: FixtureGeometry[] = []
  for (let frame = 0; frame < frameCount; frame += 1) {
    const time = duration * frame / frameCount
    const poses = document.nodes.map(basePose)
    for (const channel of animation.channels) {
      const targetNode = channel.target.node
      if (targetNode === undefined || channel.target.path === 'weights') continue
      const sampler = animation.samplers[channel.sampler]
      if (!sampler || sampler.interpolation === 'CUBICSPLINE') {
        throw new Error('animated fixture uses an unsupported animation sampler')
      }
      const components = channel.target.path === 'rotation' ? 4 : 3
      const input = readAnimationAccessor(sampler.input, 1)
      const output = readAnimationAccessor(sampler.output, components)
      const value = sampleAnimation(input, output, components, time, sampler.interpolation)
      const pose = poses[targetNode]
      if (!pose) throw new Error(`animation targets missing node ${targetNode}`)
      pose.matrix = undefined
      if (channel.target.path === 'translation') pose.translation = value as Vec3
      if (channel.target.path === 'scale') pose.scale = value as Vec3
      if (channel.target.path === 'rotation') pose.rotation = value as Quaternion
    }

    const worldCache = new Map<number, Matrix4>()
    const worldMatrices = poses.map((_, index) => worldMatrix(index, poses, parents, worldCache))
    const jointMatrices = skin.joints.map((jointNode, jointIndex) => {
      const inverseBind = inverseBindValues.slice(jointIndex * 16, jointIndex * 16 + 16)
      return multiplyMatrices(worldMatrices[jointNode], inverseBind)
    })
    const positions = new Float32Array(basePositions.length)
    for (let vertex = 0; vertex < basePositions.length / 3; vertex += 1) {
      const source = vertex * 3
      const influences = vertex * 4
      let x = 0
      let y = 0
      let z = 0
      let weightSum = 0
      for (let influence = 0; influence < 4; influence += 1) {
        const weight = weights[influences + influence]
        if (weight <= 0) continue
        const matrix = jointMatrices[jointIndices[influences + influence]]
        if (!matrix) throw new Error('vertex references a missing skin joint')
        const point = transformPoint(
          matrix,
          basePositions[source],
          basePositions[source + 1],
          basePositions[source + 2],
        )
        x += point[0] * weight
        y += point[1] * weight
        z += point[2] * weight
        weightSum += weight
      }
      if (weightSum <= 0) throw new Error(`animated fixture vertex ${vertex} has no skin weight`)
      positions[source] = x / weightSum
      positions[source + 1] = y / weightSum
      positions[source + 2] = z / weightSum
    }
    frames.push({ positions, indices })
  }
  return { frames, animationName }
}

function assertTrianglePrimitive(primitive: GltfDocument['meshes'][number]['primitives'][number]) {
  if ((primitive.mode ?? GLTF_TRIANGLES) !== GLTF_TRIANGLES) {
    throw new Error('glTF fixture contains a non-triangle primitive')
  }
}

function basePose(node: GltfDocument['nodes'][number]): NodePose {
  return {
    matrix: node.matrix ? Float32Array.from(node.matrix) : undefined,
    translation: [...(node.translation ?? [0, 0, 0])] as Vec3,
    rotation: [...(node.rotation ?? [0, 0, 0, 1])] as Quaternion,
    scale: [...(node.scale ?? [1, 1, 1])] as Vec3,
  }
}

function nodeParents(nodes: GltfDocument['nodes']): number[] {
  const parents = new Array<number>(nodes.length).fill(-1)
  for (let parent = 0; parent < nodes.length; parent += 1) {
    for (const child of nodes[parent].children ?? []) {
      if (parents[child] !== -1) throw new Error(`glTF node ${child} has multiple parents`)
      parents[child] = parent
    }
  }
  return parents
}

function worldMatrix(
  nodeIndex: number,
  poses: NodePose[],
  parents: number[],
  cache: Map<number, Matrix4>,
): Matrix4 {
  const cached = cache.get(nodeIndex)
  if (cached) return cached
  const pose = poses[nodeIndex]
  if (!pose) throw new Error(`glTF references missing pose ${nodeIndex}`)
  const local = pose.matrix ?? composeMatrix(pose.translation, pose.rotation, pose.scale)
  const parent = parents[nodeIndex]
  const result = parent === -1 ? local : multiplyMatrices(worldMatrix(parent, poses, parents, cache), local)
  cache.set(nodeIndex, result)
  return result
}

function sampleAnimation(
  input: Float32Array,
  output: Float32Array,
  components: number,
  time: number,
  interpolation: 'LINEAR' | 'STEP' | undefined,
): number[] {
  if (input.length === 0) throw new Error('animation sampler has no keys')
  let upper = 1
  while (upper < input.length && input[upper] <= time) upper += 1
  const lower = Math.max(0, upper - 1)
  upper = Math.min(upper, input.length - 1)
  const start = input[lower]
  const end = input[upper]
  const alpha = interpolation === 'STEP' || upper === lower || end <= start
    ? 0
    : (time - start) / (end - start)
  const a = Array.from(output.slice(lower * components, lower * components + components))
  const b = Array.from(output.slice(upper * components, upper * components + components))
  if (components === 4) return slerpQuaternion(a as Quaternion, b as Quaternion, alpha)
  return a.map((value, index) => value + (b[index] - value) * alpha)
}

function slerpQuaternion(a: Quaternion, bValue: Quaternion, alpha: number): Quaternion {
  let b = bValue
  let cosine = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
  if (cosine < 0) {
    cosine = -cosine
    b = [-b[0], -b[1], -b[2], -b[3]]
  }
  let x: number
  let y: number
  let z: number
  let w: number
  if (cosine > 0.9995) {
    x = a[0] + (b[0] - a[0]) * alpha
    y = a[1] + (b[1] - a[1]) * alpha
    z = a[2] + (b[2] - a[2]) * alpha
    w = a[3] + (b[3] - a[3]) * alpha
  } else {
    const angle = Math.acos(Math.min(1, cosine))
    const sine = Math.sin(angle)
    const startWeight = Math.sin((1 - alpha) * angle) / sine
    const endWeight = Math.sin(alpha * angle) / sine
    x = a[0] * startWeight + b[0] * endWeight
    y = a[1] * startWeight + b[1] * endWeight
    z = a[2] * startWeight + b[2] * endWeight
    w = a[3] * startWeight + b[3] * endWeight
  }
  const length = Math.hypot(x, y, z, w) || 1
  return [x / length, y / length, z / length, w / length]
}

function readFloatAccessor(
  document: GltfDocument,
  binary: ArrayBuffer,
  accessorIndex: number,
  expectedComponents: number,
): Float32Array {
  const accessor = document.accessors[accessorIndex]
  if (!accessor || accessor.componentType !== GLTF_FLOAT) {
    throw new Error(`glTF accessor ${accessorIndex} is not float data`)
  }
  const components = componentCount(accessor.type)
  if (components !== expectedComponents) {
    throw new Error(`glTF accessor ${accessorIndex} has ${components} components, expected ${expectedComponents}`)
  }
  const view = accessorView(document, accessorIndex)
  const offset = (view.byteOffset ?? 0) + (accessor.byteOffset ?? 0)
  const stride = view.byteStride ?? components * 4
  const values = new Float32Array(accessor.count * components)
  const data = new DataView(binary)
  for (let item = 0; item < accessor.count; item += 1) {
    for (let component = 0; component < components; component += 1) {
      values[item * components + component] = data.getFloat32(
        offset + item * stride + component * 4,
        true,
      )
    }
  }
  return values
}

function readIntegerAccessor(
  document: GltfDocument,
  binary: ArrayBuffer,
  accessorIndex: number,
  expectedComponents: number,
): Uint32Array {
  const accessor = document.accessors[accessorIndex]
  if (!accessor || ![GLTF_UNSIGNED_BYTE, GLTF_UNSIGNED_SHORT, GLTF_UNSIGNED_INT].includes(accessor.componentType)) {
    throw new Error(`glTF accessor ${accessorIndex} is not unsigned integer data`)
  }
  const components = componentCount(accessor.type)
  if (components !== expectedComponents) {
    throw new Error(`glTF accessor ${accessorIndex} has ${components} components, expected ${expectedComponents}`)
  }
  const view = accessorView(document, accessorIndex)
  const bytes = componentBytes(accessor.componentType)
  const offset = (view.byteOffset ?? 0) + (accessor.byteOffset ?? 0)
  const stride = view.byteStride ?? components * bytes
  const values = new Uint32Array(accessor.count * components)
  const data = new DataView(binary)
  for (let item = 0; item < accessor.count; item += 1) {
    for (let component = 0; component < components; component += 1) {
      values[item * components + component] = readUnsigned(
        data,
        offset + item * stride + component * bytes,
        accessor.componentType,
      )
    }
  }
  return values
}

function readIndexAccessor(
  document: GltfDocument,
  binary: ArrayBuffer,
  accessorIndex: number,
): Uint32Array {
  return readIntegerAccessor(document, binary, accessorIndex, 1)
}

function accessorView(
  document: GltfDocument,
  accessorIndex: number,
): GltfDocument['bufferViews'][number] {
  const accessor = document.accessors[accessorIndex]
  const view = accessor?.bufferView === undefined ? undefined : document.bufferViews[accessor.bufferView]
  if (!view || view.buffer !== 0) {
    throw new Error(`glTF accessor ${accessorIndex} references an invalid buffer view`)
  }
  return view
}

function readUnsigned(data: DataView, offset: number, componentType: number): number {
  if (componentType === GLTF_UNSIGNED_BYTE) return data.getUint8(offset)
  if (componentType === GLTF_UNSIGNED_SHORT) return data.getUint16(offset, true)
  if (componentType === GLTF_UNSIGNED_INT) return data.getUint32(offset, true)
  throw new Error(`unsupported unsigned glTF component ${componentType}`)
}

function componentBytes(componentType: number): number {
  if (componentType === GLTF_BYTE || componentType === GLTF_UNSIGNED_BYTE) return 1
  if (componentType === GLTF_SHORT || componentType === GLTF_UNSIGNED_SHORT) return 2
  if (componentType === GLTF_UNSIGNED_INT || componentType === GLTF_FLOAT) return 4
  throw new Error(`unsupported glTF component ${componentType}`)
}

function componentCount(type: string): number {
  if (type === 'SCALAR') return 1
  if (type === 'VEC2') return 2
  if (type === 'VEC3') return 3
  if (type === 'VEC4' || type === 'MAT2') return 4
  if (type === 'MAT3') return 9
  if (type === 'MAT4') return 16
  throw new Error(`unsupported glTF accessor type '${type}'`)
}

function identityMatrix(): Matrix4 {
  return Float32Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
}

function nodeMatrix(node: GltfDocument['nodes'][number]): Matrix4 {
  if (node.matrix) {
    if (node.matrix.length !== 16) throw new Error('glTF node matrix is not 4×4')
    return Float32Array.from(node.matrix)
  }
  return composeMatrix(
    [...(node.translation ?? [0, 0, 0])] as Vec3,
    [...(node.rotation ?? [0, 0, 0, 1])] as Quaternion,
    [...(node.scale ?? [1, 1, 1])] as Vec3,
  )
}

function composeMatrix(
  [tx, ty, tz]: Vec3,
  [x, y, z, w]: Quaternion,
  [sx, sy, sz]: Vec3,
): Matrix4 {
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

function transformPoint(matrix: Matrix4, x: number, y: number, z: number): Vec3 {
  return [
    matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12],
    matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13],
    matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14],
  ]
}

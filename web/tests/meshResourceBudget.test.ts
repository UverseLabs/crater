import {
  MeshResourceBudgetError,
  MeshResourceRegistryBudget,
} from '../src/worker/meshResourceBudget.js'

function check(condition: boolean, message: string): void {
  if (!condition) throw new Error(message)
}

function capture(run: () => void, message: string): unknown {
  try {
    run()
  } catch (error) {
    return error
  }
  throw new Error(message)
}

const budget = new MeshResourceRegistryBudget(768, 256, 512)
budget.preflight(200, 400)
budget.reserve(200)
budget.preflight(256, 512)
budget.reserve(256)
check(budget.retainedBytes === 456, 'registry did not track exact retained bytes')

const perResource = capture(
  () => budget.preflight(257, 400),
  'per-resource limit admitted an oversized mesh',
)
check(
  perResource instanceof MeshResourceBudgetError
    && perResource.code === 'resource-limit'
    && perResource.required === 257
    && perResource.limit === 256,
  'per-resource error was not structured',
)

const workspace = capture(
  () => budget.preflight(1, 513),
  'workspace limit admitted an oversized operation',
)
check(
  workspace instanceof MeshResourceBudgetError
    && workspace.resource === 'mesh resource peak workspace',
  'workspace error was not structured',
)

budget.preflight(200, 1)
budget.reserve(200)
const registry = capture(
  () => budget.preflight(113, 1),
  'registry admitted more retained bytes than remain',
)
check(
  registry instanceof MeshResourceBudgetError
    && registry.code === 'registry-limit'
    && registry.limit === 112,
  'registry error did not report exact remaining bytes',
)
check(budget.retainedBytes === 656, 'failed preflight mutated registry accounting')

budget.release(200)
budget.release(256)
budget.release(200)
check(budget.retainedBytes === 0, 'release did not return registry to zero')
capture(() => budget.release(1), 'registry underflow was accepted')

console.log('mesh resource registry budget smoke: PASS')

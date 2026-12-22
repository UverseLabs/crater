import { MeshQueryRegistryBudget } from '../src/worker/meshQueryBudget.js'

function check(condition: boolean, message: string): void {
  if (!condition) throw new Error(message)
}

function rejects(run: () => void, message: string): void {
  try {
    run()
  } catch {
    return
  }
  throw new Error(message)
}

const budget = new MeshQueryRegistryBudget(768)
budget.preflight(289)
budget.reserve(262)
budget.preflight(289)
budget.reserve(262)
check(budget.retainedBytes === 524, 'two Giant-sized resources were not tracked exactly')

rejects(() => budget.preflight(289), 'preflight admitted a third Giant-sized resource')
check(budget.retainedBytes === 524, 'failed preflight changed the aggregate')

budget.preflight(200)
rejects(() => budget.reserve(245), 'exact reconciliation admitted an underestimated resource')
check(budget.retainedBytes === 524, 'failed exact reconciliation changed the aggregate')

budget.release(262)
check(budget.retainedBytes === 262, 'drop did not subtract exactly')
budget.preflight(289)
budget.reserve(262)
check(budget.retainedBytes === 524, 'drop recovery could not admit a replacement')

budget.release(262)
budget.release(262)
check(budget.retainedBytes === 0, 'registry did not return to zero')
rejects(() => budget.release(1), 'underflow release was accepted')
rejects(() => budget.reserve(Number.MAX_SAFE_INTEGER), 'oversized reservation was accepted')

console.log('mesh query registry budget smoke: PASS')

export class MeshQueryRegistryBudget {
  readonly limitBytes: number
  #retainedBytes = 0

  constructor(limitBytes: number) {
    this.limitBytes = checkedBytes(limitBytes, 'MeshQuery registry budget')
  }

  get retainedBytes(): number {
    return this.#retainedBytes
  }

  get remainingBytes(): number {
    return this.limitBytes - this.#retainedBytes
  }

  preflight(estimatedBytes: number): void {
    const requested = checkedBytes(estimatedBytes, 'estimated MeshQuery retained bytes')
    if (requested > this.remainingBytes) throw this.#budgetError(requested)
  }

  reserve(retainedBytes: number): void {
    const requested = checkedBytes(retainedBytes, 'MeshQuery retained bytes')
    if (requested > this.remainingBytes) throw this.#budgetError(requested)
    this.#retainedBytes += requested
  }

  release(retainedBytes: number): void {
    const released = checkedBytes(retainedBytes, 'released MeshQuery retained bytes')
    if (released > this.#retainedBytes) {
      throw new Error('released MeshQuery bytes exceed the registry total')
    }
    this.#retainedBytes -= released
  }

  #budgetError(requestedBytes: number): Error {
    return new Error(
      `MeshQuery needs ${requestedBytes} retained bytes, but the worker registry has `
        + `${this.remainingBytes} of ${this.limitBytes} bytes remaining`,
    )
  }
}

function checkedBytes(value: number, label: string): number {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new Error(`${label} must be a non-negative safe integer`)
  }
  return value
}

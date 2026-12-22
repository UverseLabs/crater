export type MeshResourceBudgetErrorCode = 'resource-limit' | 'registry-limit'

export class MeshResourceBudgetError extends Error {
  readonly code: MeshResourceBudgetErrorCode
  readonly resource: string
  readonly required: number
  readonly limit: number

  constructor(
    code: MeshResourceBudgetErrorCode,
    resource: string,
    required: number,
    limit: number,
  ) {
    super(`${resource} requires ${required} bytes, above the available limit ${limit} bytes`)
    this.name = 'MeshResourceBudgetError'
    this.code = code
    this.resource = resource
    this.required = required
    this.limit = limit
  }
}

/** Exact logical-payload accounting for meshes retained by one worker. */
export class MeshResourceRegistryBudget {
  readonly limitBytes: number
  readonly perResourceLimitBytes: number
  readonly peakWorkspaceLimitBytes: number
  #retainedBytes = 0

  constructor(
    limitBytes: number,
    perResourceLimitBytes: number,
    peakWorkspaceLimitBytes: number,
  ) {
    this.limitBytes = checkedBytes(limitBytes, 'mesh resource registry budget')
    this.perResourceLimitBytes = checkedBytes(
      perResourceLimitBytes,
      'mesh resource per-resource budget',
    )
    this.peakWorkspaceLimitBytes = checkedBytes(
      peakWorkspaceLimitBytes,
      'mesh resource peak-workspace budget',
    )
  }

  get retainedBytes(): number {
    return this.#retainedBytes
  }

  get remainingBytes(): number {
    return this.limitBytes - this.#retainedBytes
  }

  preflight(retainedBytes: number, peakWorkspaceBytes: number): void {
    const retained = checkedBytes(retainedBytes, 'estimated mesh resource retained bytes')
    const workspace = checkedBytes(
      peakWorkspaceBytes,
      'estimated mesh resource peak-workspace bytes',
    )
    if (retained > this.perResourceLimitBytes) {
      throw new MeshResourceBudgetError(
        'resource-limit',
        'mesh resource retained payload',
        retained,
        this.perResourceLimitBytes,
      )
    }
    if (workspace > this.peakWorkspaceLimitBytes) {
      throw new MeshResourceBudgetError(
        'resource-limit',
        'mesh resource peak workspace',
        workspace,
        this.peakWorkspaceLimitBytes,
      )
    }
    if (retained > this.remainingBytes) {
      throw new MeshResourceBudgetError(
        'registry-limit',
        'mesh resource registry capacity',
        retained,
        this.remainingBytes,
      )
    }
  }

  reserve(retainedBytes: number): void {
    const retained = checkedBytes(retainedBytes, 'mesh resource retained bytes')
    this.preflight(retained, 0)
    this.#retainedBytes += retained
  }

  release(retainedBytes: number): void {
    const retained = checkedBytes(retainedBytes, 'released mesh resource bytes')
    if (retained > this.#retainedBytes) {
      throw new Error('released mesh resource bytes exceed the registry total')
    }
    this.#retainedBytes -= retained
  }
}

function checkedBytes(value: number, label: string): number {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new TypeError(`${label} must be a non-negative safe integer`)
  }
  return value
}

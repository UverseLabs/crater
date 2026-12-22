import { spawn } from 'node:child_process'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

const webRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const outputDirectory = await mkdtemp(join(tmpdir(), 'boolcompute-mesh-resource-budget-'))

try {
  await run(process.execPath, [
    join(webRoot, 'node_modules/typescript/bin/tsc'),
    'tests/meshResourceBudget.test.ts',
    'src/worker/meshResourceBudget.ts',
    '--outDir', outputDirectory,
    '--target', 'ES2023',
    '--module', 'NodeNext',
    '--moduleResolution', 'NodeNext',
    '--skipLibCheck',
    '--ignoreConfig',
  ])
  await run(process.execPath, [join(outputDirectory, 'tests/meshResourceBudget.test.js')])
} finally {
  const resolvedOutput = resolve(outputDirectory)
  const resolvedTemp = `${resolve(tmpdir())}${sep}`
  if (
    resolvedOutput.startsWith(resolvedTemp)
    && resolvedOutput.includes(`${sep}boolcompute-mesh-resource-budget-`)
  ) {
    await rm(resolvedOutput, { recursive: true, force: true })
  }
}

function run(command, arguments_) {
  return new Promise((resolveRun, reject) => {
    const child = spawn(command, arguments_, { cwd: webRoot, stdio: 'inherit' })
    child.once('error', reject)
    child.once('exit', (code, signal) => {
      if (code === 0) resolveRun()
      else reject(new Error(`command failed with ${signal ?? `exit code ${code}`}: ${command}`))
    })
  })
}

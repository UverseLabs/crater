import { spawn } from 'node:child_process'
import { access, mkdtemp, rm } from 'node:fs/promises'
import { createServer } from 'node:net'
import { tmpdir } from 'node:os'
import { basename, dirname, join, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

const webRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const vitePort = await freePort()
const debugPort = await freePort()
const url = `http://127.0.0.1:${vitePort}/tests/meshQueryWorker.smoke.html`
const profile = await mkdtemp(join(tmpdir(), 'boolcompute-query-smoke-'))
let vite
let chrome

try {
  vite = spawn(
    process.execPath,
    [
      join(webRoot, 'node_modules/vite/bin/vite.js'),
      '--config', join(webRoot, 'scripts/vite.mesh-query-smoke.config.mjs'),
      '--host', '127.0.0.1',
      '--port', String(vitePort),
      '--strictPort',
    ],
    { cwd: webRoot, stdio: ['ignore', 'ignore', 'pipe'] },
  )
  await waitForHttp(`http://127.0.0.1:${vitePort}/`)
  await assertSmokeRoute(url)

  const chromePath = await findChrome()
  chrome = spawn(chromePath, [
    '--headless=new',
    '--disable-gpu',
    '--no-first-run',
    `--user-data-dir=${profile}`,
    `--remote-debugging-port=${debugPort}`,
    url,
  ], { stdio: ['ignore', 'ignore', 'pipe'] })

  const target = await waitForTarget(debugPort, url)
  const cdp = await connectCdp(target.webSocketDebuggerUrl)
  try {
    const diagnostics = []
    let defaultContextId
    let resolveDefaultContext
    const defaultContextReady = new Promise((resolveContext) => {
      resolveDefaultContext = resolveContext
    })
    cdp.on('Runtime.executionContextCreated', ({ context }) => {
      if (!context?.auxData?.isDefault) return
      defaultContextId = context.id
      resolveDefaultContext()
    })
    cdp.on('Runtime.executionContextDestroyed', ({ executionContextId }) => {
      if (executionContextId === defaultContextId) defaultContextId = undefined
    })
    cdp.on('Runtime.exceptionThrown', ({ exceptionDetails }) => {
      diagnostics.push(exceptionDetails?.exception?.description ?? exceptionDetails?.text)
    })
    cdp.on('Runtime.consoleAPICalled', ({ type, args }) => {
      diagnostics.push(`${type}: ${args.map((argument) => argument.value ?? argument.description).join(' ')}`)
    })
    cdp.on('Log.entryAdded', ({ entry }) => diagnostics.push(`${entry.level}: ${entry.text}`))
    await Promise.all([cdp.send('Runtime.enable'), cdp.send('Log.enable')])
    await Promise.race([
      defaultContextReady,
      delay(15_000).then(() => { throw new Error('browser default execution context timed out') }),
    ])
    const deadline = Date.now() + 30_000
    let state
    while (Date.now() < deadline) {
      if (defaultContextId === undefined) {
        await delay(50)
        continue
      }
      let response
      try {
        response = await cdp.send('Runtime.evaluate', {
          contextId: defaultContextId,
          expression: `({ done: document.documentElement.dataset.done === 'true', text: document.querySelector('#result')?.textContent, location: location.href, body: document.body?.innerText?.slice(0, 4000) })`,
          returnByValue: true,
        })
      } catch (error) {
        if (/execution context|Cannot find context/i.test(String(error))) {
          await delay(50)
          continue
        }
        throw error
      }
      state = response.result?.result?.value
      if (state?.done) break
      await delay(50)
    }
    if (!state?.done) {
      throw new Error(
        `worker smoke timed out: page=${JSON.stringify(state)} diagnostics=${JSON.stringify(diagnostics)}`,
      )
    }
    if (state.text !== 'PASS') throw new Error(state.text || 'worker smoke failed without details')
    console.log('mesh query worker browser smoke: PASS')
  } finally {
    cdp.close()
  }
} finally {
  chrome?.kill()
  vite?.kill()
  const resolvedProfile = resolve(profile)
  const resolvedTemp = `${resolve(tmpdir())}${sep}`
  if (
    resolvedProfile.startsWith(resolvedTemp)
    && basename(resolvedProfile).startsWith('boolcompute-query-smoke-')
  ) {
    await retry(() => rm(resolvedProfile, { recursive: true, force: true }))
  }
}

async function findChrome() {
  const candidates = process.platform === 'win32'
    ? [
        'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
        'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
      ]
    : process.platform === 'darwin'
      ? ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome']
      : ['/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser']
  for (const candidate of candidates) {
    try {
      await access(candidate)
      return candidate
    } catch {
      // Try the next installed browser without changing the project.
    }
  }
  throw new Error('Chrome or Edge is required for the MeshQuery worker smoke')
}

async function freePort() {
  const server = createServer()
  await new Promise((resolveReady, reject) => {
    server.once('error', reject)
    server.listen(0, '127.0.0.1', resolveReady)
  })
  const address = server.address()
  const port = typeof address === 'object' && address ? address.port : undefined
  await new Promise((resolveClosed, reject) => server.close((error) => error ? reject(error) : resolveClosed()))
  if (!port) throw new Error('could not reserve a local test port')
  return port
}

async function waitForHttp(target) {
  const deadline = Date.now() + 15_000
  while (Date.now() < deadline) {
    try {
      const response = await fetch(target)
      if (response.ok) return
    } catch {
      // Vite is still starting.
    }
    await delay(50)
  }
  throw new Error(`local Vite server did not start: ${target}`)
}

async function assertSmokeRoute(target) {
  const response = await fetch(target, { redirect: 'manual' })
  if (response.status !== 200) {
    throw new Error(`worker smoke HTML returned HTTP ${response.status}`)
  }
  const html = await response.text()
  if (!html.includes('<title>BoolCompute MeshQuery worker smoke</title>')) {
    throw new Error('worker smoke URL was rewritten instead of serving the standalone HTML')
  }
}

async function waitForTarget(port, expectedUrl) {
  const deadline = Date.now() + 15_000
  while (Date.now() < deadline) {
    try {
      const targets = await fetch(`http://127.0.0.1:${port}/json`).then((response) => response.json())
      const target = targets.find((candidate) => candidate.type === 'page' && candidate.url === expectedUrl)
      if (target?.webSocketDebuggerUrl) return target
    } catch {
      // Chrome is still starting or navigating.
    }
    await delay(50)
  }
  throw new Error('headless browser did not expose the smoke page')
}

async function connectCdp(url) {
  const socket = new WebSocket(url)
  const pending = new Map()
  const listeners = new Map()
  let nextId = 1
  await new Promise((resolveOpen, reject) => {
    socket.addEventListener('open', resolveOpen, { once: true })
    socket.addEventListener('error', () => reject(new Error('could not connect to Chrome DevTools')), { once: true })
  })
  socket.addEventListener('message', (event) => {
    const message = JSON.parse(event.data)
    if (!message.id) {
      for (const listener of listeners.get(message.method) ?? []) listener(message.params ?? {})
      return
    }
    const request = pending.get(message.id)
    if (!request) return
    pending.delete(message.id)
    if (message.error) request.reject(new Error(message.error.message))
    else request.resolve(message)
  })
  return {
    send(method, params = {}) {
      const id = nextId++
      return new Promise((resolveRequest, reject) => {
        pending.set(id, { resolve: resolveRequest, reject })
        socket.send(JSON.stringify({ id, method, params }))
      })
    },
    on(method, listener) {
      const methodListeners = listeners.get(method) ?? new Set()
      methodListeners.add(listener)
      listeners.set(method, methodListeners)
    },
    close() {
      socket.close()
      for (const request of pending.values()) request.reject(new Error('DevTools connection closed'))
      pending.clear()
      listeners.clear()
    },
  }
}

async function retry(operation) {
  for (let attempt = 0; attempt < 10; attempt += 1) {
    try {
      await operation()
      return
    } catch (error) {
      if (attempt === 9) throw error
      await delay(50)
    }
  }
}

function delay(milliseconds) {
  return new Promise((resolveDelay) => setTimeout(resolveDelay, milliseconds))
}

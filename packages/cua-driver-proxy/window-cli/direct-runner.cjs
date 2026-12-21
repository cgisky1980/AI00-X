'use strict'

/**
 * 窗口 CLI 只读直连运行器（独立 Node 进程）。
 *
 * 直接启动 cua-driver MCP 并加载 window-cli 引擎，按 stdin 传入的请求执行已保存脚本命令；
 * 不创建 dsh 生成会话、不调用任何模型。stdout 只输出一行 JSON 结果：
 *   { ok: true, text } | { ok: false, error }
 *
 * 用法：node direct-runner.cjs <cua-driver 可执行文件> [cua-driver args...]
 */
const { spawn } = require('node:child_process')
const { createWindowCli } = require('./engine.cjs')

const driver = process.argv[2]
const driverArgs = process.argv.slice(3)
if (!driver) {
  process.stdout.write(JSON.stringify({ ok: false, error: 'missing cua-driver executable' }) + '\n')
  process.exit(2)
}

const child = spawn(driver, driverArgs, { stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true })
child.stderr.on('data', chunk => process.stderr.write(chunk))

let buffer = ''
let nextId = 1
const pending = new Map()

child.stdout.on('data', chunk => {
  buffer += chunk.toString('utf8')
  let index
  while ((index = buffer.indexOf('\n')) >= 0) {
    const line = buffer.slice(0, index).trim()
    buffer = buffer.slice(index + 1)
    if (!line) continue
    let message
    try {
      message = JSON.parse(line)
    } catch {
      continue
    }
    if (!message.id || !pending.has(message.id)) continue
    const entry = pending.get(message.id)
    pending.delete(message.id)
    clearTimeout(entry.timer)
    if (message.error) entry.reject(new Error(message.error.message || JSON.stringify(message.error)))
    else entry.resolve(message.result)
  }
})

child.on('exit', code => {
  for (const entry of pending.values()) {
    clearTimeout(entry.timer)
    entry.reject(new Error(`cua-driver 已退出（${code}）`))
  }
  pending.clear()
})

function rpc(method, params) {
  return new Promise((resolve, reject) => {
    const id = nextId++
    const timer = setTimeout(() => {
      pending.delete(id)
      reject(new Error(`cua-driver ${method} 超时`))
    }, 15000)
    pending.set(id, { resolve, reject, timer })
    if (child.stdin.destroyed) {
      pending.delete(id)
      clearTimeout(timer)
      reject(new Error('cua-driver 连接已关闭'))
      return
    }
    child.stdin.write(JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n')
  })
}

function collectText(result) {
  const content = result && Array.isArray(result.content) ? result.content : []
  return content
    .filter(item => item && item.type === 'text' && typeof item.text === 'string')
    .map(item => item.text)
    .join('\n')
}

async function callUpstream(name, args) {
  const result = await rpc('tools/call', {
    name,
    arguments: args && typeof args === 'object' ? args : {},
  })
  const content = result && Array.isArray(result.content) ? result.content : []
  return {
    text: collectText(result),
    isError: Boolean(result && result.isError) || content.some(item => item && item.isError === true),
    content,
  }
}

let finished = false
function finish(payload, code = 0) {
  if (finished) return
  finished = true
  try {
    child.kill()
  } catch {
    // 进程可能已退出。
  }
  process.stdout.write(JSON.stringify(payload) + '\n', () => process.exit(code))
}

const globalTimer = setTimeout(() => finish({ ok: false, error: '窗口 CLI 只读直连超时' }, 1), 30000)
globalTimer.unref?.()

function readStdin() {
  return new Promise((resolve, reject) => {
    let data = ''
    process.stdin.setEncoding('utf8')
    process.stdin.on('data', chunk => {
      data += chunk
    })
    process.stdin.on('end', () => resolve(data))
    process.stdin.on('error', reject)
  })
}

;(async () => {
  try {
    const raw = await readStdin()
    const request = raw.trim() ? JSON.parse(raw) : {}
    if (typeof request.command !== 'string' || !request.command.trim()) {
      throw new Error('缺少 command 参数')
    }
    await rpc('initialize', {
      protocolVersion: '2025-06-18',
      capabilities: {},
      clientInfo: { name: 'ai00-x-window-cli-direct', version: '1.0.0' },
    })
    child.stdin.write(JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }) + '\n')
    const engine = createWindowCli({ baseDir: __dirname, callUpstream, env: process.env })
    const result = await engine.run({
      command: request.command.trim(),
      args: request.args && typeof request.args === 'object' && !Array.isArray(request.args) ? request.args : {},
      pid: Number(request.pid) || 0,
      window_id: Number(request.window_id) || 0,
      ...(typeof request.app === 'string' && request.app.trim() ? { app: request.app.trim() } : {}),
    })
    clearTimeout(globalTimer)
    if (!result || typeof result.text !== 'string') throw new Error('window-cli 引擎未返回文本结果')
    if (result.isError) throw new Error(result.text || 'window-cli 执行失败')
    finish({ ok: true, text: result.text })
  } catch (error) {
    clearTimeout(globalTimer)
    finish({ ok: false, error: String(error && error.message ? error.message : error) })
  }
})()

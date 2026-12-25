/**
 * 在 Ai00-X 客户端页面里执行表达式（CDP）。
 *
 * - 未设置 CDP_BASE 时自动探测 9223~9230 中属于 Ai00-X 的调试端口
 *   （9223 可能被其它 WebView2 应用如 zditor 占用，直接连会拿到别的应用页面）。
 * - 默认选 overlay 页（http://127.0.0.1:2100/main/，精确匹配 /main/ 结尾）；
 *   设置 CDP_TARGET=workbench 选工作台页，CDP_TARGET=any 选第一个 page。
 */
const PROBE_PORTS = [9223, 9224, 9225, 9226, 9227, 9228, 9229, 9230]

async function resolveBase() {
  if (process.env.CDP_BASE) return process.env.CDP_BASE
  for (const port of PROBE_PORTS) {
    const base = `http://127.0.0.1:${port}`
    try {
      const res = await fetch(`${base}/json/list`, { signal: AbortSignal.timeout(800) })
      const targets = await res.json()
      if (targets.some(t => t.type === 'page' && /\/main\/|workbench\.html|tauri\.localhost/.test(t.url || ''))) return base
    } catch {
      // 端口未监听或不是 CDP：继续探测下一个。
    }
  }
  return 'http://127.0.0.1:9223'
}

const BASE = await resolveBase()
const expr = process.argv[2] || '1'
const targets = await (await fetch(`${BASE}/json/list`)).json()
const pages = targets.filter(t => t.type === 'page')
const mode = process.env.CDP_TARGET || 'overlay'
const target = mode === 'workbench'
  ? pages.find(t => t.url.includes('workbench.html'))
  : mode === 'any'
    ? pages[0]
    : pages.find(t => /\/main\/$/.test(t.url)) || pages.find(t => t.url.includes('/main/')) || pages[0]
if (!target) {
  console.error(`no CDP page target on ${BASE}`)
  process.exit(1)
}
const ws = new WebSocket(target.webSocketDebuggerUrl)
let msgId = 0
const pending = new Map()
ws.onmessage = e => {
  const m = JSON.parse(e.data)
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id) }
}
await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject })
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const id = ++msgId
  pending.set(id, m => m.error ? reject(new Error(JSON.stringify(m.error))) : resolve(m.result))
  ws.send(JSON.stringify({ id, method, params }))
})
const result = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true })
if (result.exceptionDetails) {
  console.error('EXCEPTION', result.exceptionDetails.exception?.description ?? JSON.stringify(result.exceptionDetails))
  process.exit(1)
}
console.log(typeof result.result?.value === 'string' ? result.result.value : JSON.stringify(result.result?.value, null, 1))
ws.close()
setTimeout(() => process.exit(0), 100)

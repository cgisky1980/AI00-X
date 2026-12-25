#!/usr/bin/env node
/**
 * CUA-RSI MCP 精简代理：与 Ai00-X 岛内 CUA 共用同一执行器内核。
 *
 * 背景：上游 `cua-driver mcp` 的 tools/list 有 63 个工具、精简 schema 后仍约 155KB
 * （≈39k tokens），直接挂进 32k 上下文的模型会话会直接超限
 * （`request (43163 tokens) exceeds the available context size (32768 tokens)`）。
 *
 * 本代理在 MCP 客户端与 cua-driver 之间做一层 stdio 透传：
 * - tools/list 响应只保留白名单里的工具，并把工具描述换成精简版、
 *   递归去掉 schema 里的冗长 description/title/examples；
 * - tools/call 对白名单外工具直接返回 JSON-RPC 错误；其余消息原样双向转发。
 *
 * 用法：node index.cjs <cua-driver 可执行文件> [cua-driver args...]
 *       独立 CLI 见 `bin/cua-driver-proxy.cjs`（`cua-driver-proxy mcp`）。
 */
const { spawn } = require('node:child_process')
const path = require('node:path')
const { createWindowCli } = require('./window-cli/engine.cjs')
const visual = require('./lib/visual.cjs')

const driver = process.argv[2]
const driverArgs = process.argv.slice(3)
if (!driver) {
  process.stderr.write('cua-rsi: missing cua-driver executable path\n')
  process.exit(2)
}

/** 岛内 CUA 需要的桌面操作工具（与 ISLAND_CUA_PERSONA / islandCuaPolicy 对齐）。 */
const WHITELIST = new Set([
  'list_windows',
  'list_apps',
  'get_window_state',
  'verify_state',
  'click',
  'double_click',
  'right_click',
  'set_value',
  'type_text',
  'press_key',
  'hotkey',
  'scroll',
  'drag',
  'move_cursor',
  'run_steps',
  'launch_app',
  'get_desktop_state',
])

/** 精简工具描述（替代上游几 KB 的长说明；详细规则在 ISLAND_CUA_PERSONA 与 get_guide 里）。 */
const SHORT = {
  list_windows: 'List top-level windows (optional app filter). Returns pid and window_id.',
  list_apps: 'List running apps with pids and window counts.',
  get_window_state: 'Read one window: UIA element tree (element_token = <snapshot_id>:N) plus optional screenshot image (pass include_screenshot:false when you cannot read images). Pass pid + window_id (or target, never both). New snapshot invalidates old tokens; since:"latest" gives a cheap diff. Repeated full reads auto-tighten max_elements/max_depth; pass query to focus or full_output:true for the full tree. If the tree lacks the target control, use the screenshot to locate it.',
  verify_state: 'Verify window/element predicates against pid + window_id; returns satisfied/unsatisfied/unknown.',
  click: 'Left-click a control by element_token (preferred) or screenshot pixel x/y when the UIA tree lacks the target. Screenshot is scaled to long edge 1568 — use its pixel coords, never physical window pixels. Background delivery by default.',
  double_click: 'Double-click by element_token or screenshot pixel x/y (scaled long edge 1568, not physical window pixels).',
  right_click: 'Right-click by element_token or screenshot pixel x/y (scaled long edge 1568, not physical window pixels).',
  set_value: 'Set a UIA element value via ValuePattern (element_token).',
  type_text: 'Type text into the window; with element_token writes that control value. For custom contenteditable inputs, click the input via screenshot pixel first. Background first; foreground only after background_unavailable or when the task brief per-app profile records text_input background-unavailable.',
  press_key: 'Press and release a single key.',
  hotkey: 'Press a key combination, e.g. ctrl+a.',
  scroll: 'Scroll the target window or element. Background first; foreground when background_unavailable or when the task brief per-app profile records mouse_scroll background-unavailable.',
  drag: 'Press-drag-release from (from_x,from_y) to (to_x,to_y) in screenshot pixels (scaled long edge 1568, not physical window pixels).',
  move_cursor: 'Move the agent cursor overlay to x,y.',
  run_steps: 'Run ordered action steps in one call; optional observe returns a get_window_state diff (since:"latest" by default). Steps: {tool,args} or {tool,...args}.',
  launch_app: 'Launch an app hidden (can steal focus on packaged apps); prefer existing windows.',
  get_desktop_state: 'Capture a full-desktop screenshot in screen coordinates.',
}

const STRIP_KEYS = new Set(['description', 'title', 'examples', '$comment', 'deprecated'])

function sanitize(schema) {
  if (!schema || typeof schema !== 'object') return schema
  if (Array.isArray(schema)) return schema.map(sanitize)
  const out = {}
  for (const [key, value] of Object.entries(schema)) {
    if (STRIP_KEYS.has(key)) continue
    if (key === 'properties' && value && typeof value === 'object' && !Array.isArray(value)) {
      out.properties = Object.fromEntries(Object.entries(value).map(([name, sub]) => [name, sanitize(sub)]))
    } else if (key === 'items' || key === 'additionalProperties' || key === 'anyOf' || key === 'oneOf' || key === 'allOf') {
      out[key] = sanitize(value)
    } else {
      out[key] = value
    }
  }
  return out
}

/** 合成工具：窗口专用 CLI（由 window-cli 引擎执行，不转发给 cua-driver）。 */
const WINDOW_CLI_TOOL = 'window_cli'
const WINDOW_CLI_SAVE_TOOL = 'window_cli_save_script'
const WINDOW_VISION_TOOL = 'window_vision'
/** 本地小模型模式：只暴露 window_cli，隐藏脚本/视觉工具以缩小工具 schema。 */
const LOCAL_ONLY = process.env.AI00_CUA_LOCAL_ONLY === '1'
/**
 * 独立 MCP 宿主的写命令审批门（CUA-RSI 自带 CLI 默认开启；Ai00-X 桌面端由前端审批，
 * 不设置该环境变量以保持原有行为）。CUA_RSI_ALLOW_WRITE=1 显式关闭审批。
 */
const WRITE_APPROVAL = process.env.CUA_RSI_WRITE_APPROVAL === '1' && process.env.CUA_RSI_ALLOW_WRITE !== '1'
/** 客户端在 initialize 中声明支持 elicitation 后才发起审批请求。 */
let clientElicitation = false
const pendingApprovals = new Map()
let approvalSeq = 0
let windowCli = null

function windowCliTool() {
  const description = windowCli
    ? windowCli.describeTool()
    : 'Window-specific CLI (unavailable: manifest loader failed).'
  return {
    name: WINDOW_CLI_TOOL,
    description: WRITE_APPROVAL
      ? `${description}\nWRITE APPROVAL: write-risk commands require user approval through MCP elicitation; clients without elicitation reject writes unless CUA_RSI_ALLOW_WRITE=1.`
      : description,
    inputSchema: {
      type: 'object',
      properties: {
        command: { type: 'string' },
        args: { type: 'object', additionalProperties: true },
        pid: { type: 'integer' },
        window_id: { type: 'integer' },
        app: { type: 'string' },
      },
      required: ['command'],
    },
  }
}

function windowCliSaveTool() {
  return {
    name: WINDOW_CLI_SAVE_TOOL,
    description: windowCli
      ? windowCli.describeSaveTool()
      : 'Save window CLI script (unavailable: manifest loader failed).',
    inputSchema: {
      type: 'object',
      properties: {
        pid: { type: 'integer' },
        window_id: { type: 'integer' },
        id: { type: 'string' },
        name: { type: 'string' },
        windowClasses: { type: 'array', items: { type: 'string' } },
        commands: { type: 'array', items: { type: 'object', additionalProperties: true } },
        script: { type: 'string' },
        run: { type: 'object', additionalProperties: true },
      },
      required: ['commands', 'script'],
    },
  }
}

// 脚本专用模式：不向模型暴露 cua-driver 原始工具，桌面操作默认只能经 window_cli 命令脚本完成。
// 额外提供 window_vision 作为「空 UIA 窗口」的视觉回退通道（含本地视觉 JEV ground / remember）。
function windowVisionTool() {
  return visual.windowVisionTool()
}

function shapeTools() {
  return LOCAL_ONLY ? [windowCliTool()] : [windowCliTool(), windowCliSaveTool(), windowVisionTool()]
}

function writeOut(message) {
  process.stdout.write(JSON.stringify(message) + '\n')
}

/** 从 PNG base64 头读出截图宽高；给模型一个明确的像素坐标参考。 */
function pngSize(base64) {
  try {
    const head = Buffer.from(base64.slice(0, 64), 'base64')
    if (head.length >= 24 && head.readUInt32BE(0) === 0x89504e47) {
      return { width: head.readUInt32BE(16), height: head.readUInt32BE(20) }
    }
  } catch {
    // 非法 base64：跳过尺寸标注。
  }
  return undefined
}

/** 在带截图的工具回执里补一行精确尺寸，避免模型按估算尺寸或猜坐标点击。 */
function annotateScreenshots(message) {
  const content = message?.result?.content
  if (!Array.isArray(content)) return message
  for (let index = 0; index < content.length; index++) {
    const item = content[index]
    if (!item || item.type !== 'image' || typeof item.data !== 'string') continue
    const size = pngSize(item.data)
    if (!size) continue
    content.splice(index, 0, {
      type: 'text',
      text: `Screenshot size: ${size.width}x${size.height} px (origin top-left; use these screenshot pixel coordinates for click x/y).`,
    })
    index += 1
  }
  return message
}

/**
 * 逐步精简 UIA 树：同一窗口连续整树读取时，自动递减 max_elements / max_depth；
 * 传 query / since / full_output:true 时跳过（这些本来就是定向或完整读取）。
 */
const UIA_READ_TIERS = [
  { max_elements: 200, max_depth: 16 },
  { max_elements: 120, max_depth: 12 },
  { max_elements: 80, max_depth: 9 },
  { max_elements: 50, max_depth: 7 },
]
const windowReads = new Map()

function readKey(args) {
  const target = args && args.target && typeof args.target === 'object' ? args.target : undefined
  return `${args?.pid ?? target?.pid ?? ''}|${args?.window_id ?? target?.window_id ?? ''}`
}

function tightenReadArgs(args, key) {
  if (!args || typeof args !== 'object') return false
  if (args.full_output === true || typeof args.since === 'string' || typeof args.query === 'string'
    || args.include_accessibility_tree === false) return false
  const reads = windowReads.get(key) ?? 0
  windowReads.set(key, reads + 1)
  const tier = UIA_READ_TIERS[Math.min(reads, UIA_READ_TIERS.length - 1)]
  const capInt = (value, cap) => {
    const num = Number(value)
    if (!Number.isFinite(num) || num <= 0) return cap
    return Math.min(Math.trunc(num), cap)
  }
  args.max_elements = capInt(args.max_elements, tier.max_elements)
  args.max_depth = capInt(args.max_depth, tier.max_depth)
  return true
}

function shapeToolCall(msg) {
  const { name, arguments: args } = msg.params
  if (name === 'get_window_state') {
    tightenReadArgs(args, readKey(args || {}))
  } else if (name === 'run_steps' && args && typeof args === 'object') {
    const observe = args.observe
    if (observe && typeof observe === 'object' && !Array.isArray(observe)) {
      const nextObserve = { ...observe }
      if (tightenReadArgs(nextObserve, readKey({ ...args, ...nextObserve }))) {
        args.observe = nextObserve
      }
    }
  }
}

/** 单行超过 400 字符的 UIA/UID 文本截断（保留行首 element_token 与缩进），避免长名称撑爆上下文。 */
const TEXT_LINE_MAX = 400
function compactToolResult(msg, call) {
  if (!call || !['get_window_state', 'verify_state', 'run_steps', 'list_windows', 'list_apps'].includes(call.name)) return msg
  const content = msg?.result?.content
  if (!Array.isArray(content)) return msg
  for (let i = 0; i < content.length; i++) {
    const item = content[i]
    if (!item || item.type !== 'text' || typeof item.text !== 'string') continue
    const lines = item.text.split('\n')
    if (!lines.some(line => line.length > TEXT_LINE_MAX)) continue
    content[i] = {
      ...item,
      text: lines.map(line => (line.length > TEXT_LINE_MAX ? `${line.slice(0, TEXT_LINE_MAX - 1)}…` : line)).join('\n'),
    }
  }
  return msg
}

const child = spawn(driver, driverArgs, { stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true })
let pendingToolsList = new Set()
let pendingCalls = new Map()
let inputBuffer = ''
let outputBuffer = ''

// 窗口专用 CLI：代理内部向 cua-driver 发起合成 JSON-RPC 请求（独立 id 区间，不转发回宿主）。
const SYNTHETIC_ID_BASE = 1500000000
let syntheticSeq = 0
const syntheticPending = new Map()

function collectResultText(result) {
  const content = result?.content
  if (!Array.isArray(content)) return ''
  return content
    .filter(item => item && item.type === 'text' && typeof item.text === 'string')
    .map(item => item.text)
    .join('\n')
}

// 2026-07-28 协议要求在每次请求 params._meta 携带协议/客户端信封；代理内部合成请求
// 复用引擎最近一次请求的 _meta（去掉进度令牌等单次调用字段），否则 cua-driver 拒绝。
let upstreamRequestMeta = undefined
function envelopeMeta() {
  if (!upstreamRequestMeta || typeof upstreamRequestMeta !== 'object') return undefined
  const meta = { ...upstreamRequestMeta }
  delete meta.progressToken
  return meta
}

function callUpstream(name, args) {
  return new Promise((resolve, reject) => {
    if (child.stdin.destroyed) {
      reject(new Error('cua-driver 连接已关闭'))
      return
    }
    const id = SYNTHETIC_ID_BASE + (++syntheticSeq)
    const timer = setTimeout(() => {
      if (!syntheticPending.has(id)) return
      syntheticPending.delete(id)
      reject(new Error(`cua-driver ${name} 超时（30 秒）`))
    }, 30000)
    syntheticPending.set(id, {
      resolve: result => resolve({
        text: collectResultText(result),
        isError: Boolean(result?.isError) || (Array.isArray(result?.content) && result.content.some(item => item?.isError === true)),
        content: Array.isArray(result?.content) ? result.content : [],
      }),
      reject,
      timer,
    })
    const meta = envelopeMeta()
    child.stdin.write(JSON.stringify({
      jsonrpc: '2.0',
      id,
      method: 'tools/call',
      params: { name, arguments: args, ...(meta ? { _meta: meta } : {}) },
    }) + '\n')
  })
}

/**
 * 写命令审批：通过 MCP elicitation/create 向宿主客户端请求用户确认。
 * 客户端未声明 elicitation 能力时直接拒绝并提示设置 CUA_RSI_ALLOW_WRITE=1。
 */
function requestWriteApproval({ app, command, risk, args, pid, window_id }) {
  if (risk !== 'write') return Promise.resolve()
  if (!clientElicitation) {
    return Promise.reject(new Error(
      `write command ${app}.${command} requires user approval, but this MCP client does not support elicitation; ` +
      'approve it from a host that supports elicitation or set CUA_RSI_ALLOW_WRITE=1 to allow write commands',
    ))
  }
  const id = `cua-rsi-approval-${++approvalSeq}`
  const argText = Object.keys(args || {}).length ? ` ${JSON.stringify(args).slice(0, 300)}` : ''
  const message =
    `CUA-RSI wants to run a WRITE command: ${app}.${command}${argText}\n` +
    `Target window: pid ${pid}, window_id ${window_id}. This can type, click, send or modify content in the app. Allow once?`
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      pendingApprovals.delete(id)
      reject(new Error(`write approval for ${app}.${command} timed out`))
    }, 120000)
    timer.unref?.()
    pendingApprovals.set(id, { resolve, reject, timer })
    writeOut({
      jsonrpc: '2.0',
      id,
      method: 'elicitation/create',
      params: {
        message,
        requestedSchema: {
          type: 'object',
          properties: {
            approve: { type: 'boolean', title: 'Allow this write action once', default: false },
          },
          required: ['approve'],
        },
      },
    })
  }).then(response => {
    const approved = Boolean(response && response.action === 'accept' && response.content && response.content.approve === true)
    if (!approved) throw new Error(`write command ${app}.${command} was not approved by the user`)
  })
}

windowCli = createWindowCli({
  baseDir: path.join(__dirname, 'window-cli'),
  callUpstream,
  authorize: WRITE_APPROVAL ? requestWriteApproval : undefined,
})

async function handleWindowCliMessage(msg) {
  try {
    const result = await windowCli.run(msg.params.arguments || {})
    writeOut({
      jsonrpc: '2.0',
      id: msg.id,
      result: { resultType: 'complete', content: [{ type: 'text', text: result.text }] },
    })
  } catch (error) {
    writeOut({
      jsonrpc: '2.0',
      id: msg.id,
      result: {
        resultType: 'complete',
        content: [{ type: 'text', text: `window_cli 失败：${error?.message || String(error)}` }],
        isError: true,
      },
    })
  }
}

async function handleWindowCliSaveMessage(msg) {
  try {
    const result = await windowCli.saveScript(msg.params.arguments || {})
    writeOut({
      jsonrpc: '2.0',
      id: msg.id,
      result: { resultType: 'complete', content: [{ type: 'text', text: result.text }] },
    })
  } catch (error) {
    writeOut({
      jsonrpc: '2.0',
      id: msg.id,
      result: {
        resultType: 'complete',
        content: [{ type: 'text', text: `window_cli_save_script 失败：${error?.message || String(error)}` }],
        isError: true,
      },
    })
  }
}

function hasImageContent(content) {
  return Array.isArray(content) && content.some(item => item && item.type === 'image' && typeof item.data === 'string')
}

/**
 * 读取窗口状态（含截图）；窗口最小化/被遮挡导致首次没有图片时，自动置前并等待后重试一次。
 * 返回 { result, recovered }（recovered 表示重试后才拿到图片）。
 */
async function getWindowStateWithScreenshot(pid, windowId) {
  const args = { pid, window_id: windowId, include_screenshot: true, max_elements: 30, max_depth: 4 }
  const first = await callUpstream('get_window_state', args)
  if (hasImageContent(first.content)) return { result: first, recovered: false }
  await callUpstream('bring_to_front', { pid, window_id: windowId }).catch(() => {})
  await new Promise(resolve => setTimeout(resolve, 350))
  const second = await callUpstream('get_window_state', args)
  return { result: second, recovered: hasImageContent(second.content) }
}

/** 取目标窗口最新截图（base64 PNG）供视觉 JEV 本地推理使用。 */
async function fetchWindowScreenshot(pid, windowId) {
  const { result } = await getWindowStateWithScreenshot(pid, windowId)
  const content = Array.isArray(result.content) ? result.content : []
  const image = content.find(item => item && item.type === 'image' && typeof item.data === 'string')
  if (!image) {
    throw new Error('视觉 JEV 需要截图，但 get_window_state 未返回 image（窗口可能已最小化或不可见；已尝试置前重试）')
  }
  return image.data
}

function makeVisualResponse(res) {
  const backend = res.backend || 'jev'
  const lines = [`visual_${backend} ${res.action} ok`]
  if (res.action === 'ground') {
    lines.push(`selected=${res.selected} confidence=${(res.confidence * 100).toFixed(1)}% margin=${(res.margin * 100).toFixed(1)}% needs_teacher=${res.needs_teacher} threshold=${res.threshold}`)
    lines.push(`target="${res.target_text}" bbox_px=[${res.bbox_px.join(', ')}] center_px=[${res.center_px.join(', ')}] screenshot=${res.image_size.join('x')}`)
    lines.push('top candidates (click center_px with window_vision action:"click", x/y are screenshot pixels):')
    for (const cand of res.candidates || []) {
      const src = cand.source ? ` source=${cand.source}` : ''
      lines.push(`  #${cand.index} prob=${(cand.prob * 100).toFixed(1)}% center_px=[${cand.center_px.join(', ')}] bbox_px=[${cand.bbox_px.join(', ')}]${src} ocr="${String(cand.ocr_text || '').slice(0, 80)}"`)
    }
    if (res.candidate_info && res.candidate_info.source) lines.push(`candidate_source=${res.candidate_info.source}`)
    if (res.memory) {
      const scope = res.memory.app || res.memory.window
        ? ` scope=${res.memory.app || '*'}/${res.memory.window || '*'}`
        : ''
      lines.push(`memory: seen=${res.memory.seen} exemplars=${res.memory.exemplars} names=${res.memory.names}${scope}`)
    }
    if (res.vl_bbox) lines.push(`vl_bbox(normalized)=[${res.vl_bbox.join(', ')}] raw="${String(res.raw_response || '').slice(0, 80)}"`)
    if (res.needs_teacher) lines.push('needs_teacher=true → verify/click manually; after verified success call window_vision action:"remember" with target_text + bbox_px/center to teach local visual JEV.')
  } else if (res.action === 'remember') {
    if (res.stored === false) {
      lines.push(`stored target="${res.display}" stored=false (${backend} backend keeps no exemplar memory; ${res.note || 'no-op'})`)
    } else {
      const scope = res.app || res.window ? ` scope=${res.app || '*'}/${res.window || '*'}` : ''
      lines.push(`stored target="${res.display}"${scope} exemplars_for_name=${res.exemplars_for_name} deduplicated=${res.deduplicated} memory=${res.memory_exemplars} exemplars/${res.memory_names} names${res.pruned ? ` pruned=${res.pruned}` : ''}`)
    }
  } else if (res.action === 'list') {
    lines.push(`memory ${res.memory_exemplars} exemplars / ${res.memory_names} names${res.memory_stale ? ` (stale ${res.memory_stale})` : ''} ttl=${res.ttl_days ?? '?'}d (${res.total} shown items) @ ${res.memory_path || '(none)'}`)
    for (const item of (res.items || []).slice(0, 40)) {
      const scope = item.app || item.window ? ` scope=${item.app || '*'}/${item.window || '*'}` : ''
      const stale = item.stale ? ' STALE' : ''
      lines.push(`  ${item.name} [${item.key}]${scope} exemplars=${item.exemplars} uses=${item.uses ?? 0} sources=${(item.sources || []).join(',')}${stale}`)
    }
    if (res.note) lines.push(res.note)
  } else if (res.action === 'forget') {
    lines.push(`removed=${res.removed} → memory ${res.memory_exemplars} exemplars / ${res.memory_names} names`)
    if (res.note) lines.push(res.note)
  } else if (res.action === 'prune') {
    lines.push(`pruned=${res.removed} (stale=${res.removed_stale} overflow=${res.removed_overflow})${res.dry_run ? ' [dry-run]' : ''} → memory ${res.memory_exemplars} exemplars / ${res.memory_names} names`)
    if (res.note) lines.push(res.note)
  } else if (res.action === 'export') {
    lines.push(`exported ${res.memory_exemplars} exemplars / ${res.memory_names} names → ${res.path}`)
  } else if (res.action === 'import') {
    lines.push(`imported mode=${res.mode} added=${res.added} skipped=${res.skipped} → memory ${res.memory_exemplars} exemplars / ${res.memory_names} names`)
  }
  lines.push(JSON.stringify(res))
  return lines.join('\n')
}

/**
 * 视觉回退通道：直接转发 cua-driver 的截图/坐标动作（不走脚本引擎），
 * 供 UIA 树为空的 Qt/QML/自定义绘制窗口（如微信 4.x）使用；
 * action:"ground"/"remember" 调用本地视觉定位 sidecar（不消耗远端模型），
 * list/forget/prune/export/import 管理视觉样例记忆（jev 后端）。
 */
const normalizeVisionKeys = visual.normalizeVisionKeys

/** 目标窗口 → 作用域缓存（app 归一化，5 分钟有效），供视觉记忆按 app/window 隔离。 */
const visionScopeCache = new Map()
const VISION_SCOPE_TTL_MS = 5 * 60 * 1000

function parseWindowLinesForScope(text) {
  const windows = []
  for (const line of String(text || '').split(/\r?\n/)) {
    const match = /^\s*-\s+(.+?)\s+\(pid\s+(\d+)\)(?:\s+"([^"]*)")?(.*)$/.exec(line)
    if (!match) continue
    const windowMatch = /\[window_id:\s*(\d+)\]/.exec(match[4] || '')
    windows.push({
      app: match[1].trim(),
      pid: Number(match[2]),
      windowId: windowMatch ? Number(windowMatch[1]) : 0,
    })
  }
  return windows
}

/**
 * 解析视觉记忆作用域：显式 params.app / params.window 优先；缺 app 时从 list_windows 按 pid/window_id 反查进程名。
 * 解析失败返回空作用域（只用全局样例，不阻塞视觉操作）。
 */
async function resolveVisionScope(pid, windowId, params = {}) {
  const normalizeApp = value => String(value || '').trim().toLowerCase().replace(/\.exe$/i, '').slice(0, 64)
  const normalizeWindow = value => String(value || '').trim().toLowerCase().slice(0, 64)
  let app = normalizeApp(params.app)
  const win = normalizeWindow(params.window || params.window_class || params.windowClass)
  if (!app) {
    const key = `${pid}|${windowId}`
    const cached = visionScopeCache.get(key)
    if (cached && Date.now() - cached.at < VISION_SCOPE_TTL_MS) {
      app = cached.app
    } else {
      try {
        const listed = await callUpstream('list_windows', { pid })
        const windows = parseWindowLinesForScope(listed && typeof listed.text === 'string' ? listed.text : '')
        const hit = windows.find(item => item.pid === pid && item.windowId === windowId)
          || windows.find(item => item.pid === pid)
        const found = normalizeApp(hit ? hit.app : '')
        if (found) {
          visionScopeCache.set(key, { app: found, at: Date.now() })
          app = found
        }
      } catch {
        // 作用域解析失败按无 app 处理（仅全局样例）。
      }
    }
  }
  return { app, window: win }
}

async function handleWindowVisionMessage(msg) {
  try {
    const params = msg.params.arguments && typeof msg.params.arguments === 'object' ? msg.params.arguments : {}
    const action = String(params.action || '').trim().toLowerCase()
    if (action === 'list' || action === 'forget' || action === 'prune' || action === 'export' || action === 'import') {
      const payload = {}
      if (params.filter !== undefined) payload.filter = params.filter
      if (params.limit !== undefined) payload.limit = params.limit
      if (params.target_text !== undefined) payload.target_text = params.target_text
      if (params.instruction !== undefined) payload.instruction = params.instruction
      if (params.key !== undefined) payload.key = params.key
      if (params.all !== undefined) payload.all = params.all
      if (params.path !== undefined) payload.path = params.path
      if (params.mode !== undefined) payload.mode = params.mode
      if (params.app !== undefined) payload.app = params.app
      if (params.window !== undefined) payload.window = params.window
      if (params.ttl_days !== undefined) payload.ttl_days = params.ttl_days
      if (params.max_per_name !== undefined) payload.max_per_name = params.max_per_name
      if (params.max_exemplars !== undefined) payload.max_exemplars = params.max_exemplars
      if (params.dry_run !== undefined) payload.dry_run = params.dry_run
      if (params.stale !== undefined) payload.stale = params.stale
      const res = action === 'list' ? await visual.visualList(payload)
        : action === 'forget' ? await visual.visualForget(payload)
          : action === 'prune' ? await visual.visualPrune(payload)
            : action === 'export' ? await visual.visualExport(payload)
              : await visual.visualImport(payload)
      writeOut({
        jsonrpc: '2.0', id: msg.id,
        result: { resultType: 'complete', content: [{ type: 'text', text: makeVisualResponse(res) }] },
      })
      return
    }
    const pid = Number(params.pid) || 0
    const windowId = Number(params.window_id) || 0
    if (pid <= 0 || windowId <= 0) throw new Error('window_vision 需要 pid 和 window_id')
    const delivery = params.delivery_mode === 'foreground'
      ? 'foreground'
      : params.delivery_mode === 'background' ? 'background' : undefined
    if (action === 'ground' || action === 'remember') {
      const scope = await resolveVisionScope(pid, windowId, params)
      const imageBase64 = params.image_base64 && typeof params.image_base64 === 'string'
        ? params.image_base64
        : await fetchWindowScreenshot(pid, windowId)
      let res
      if (action === 'ground') {
        res = await visual.visualGround({
          image_base64: imageBase64,
          instruction: params.instruction || params.text || '',
          target_text: params.target_text,
          candidates: params.candidates,
          threshold: params.threshold,
          max_candidates: params.max_candidates,
          ...(scope.app ? { app: scope.app } : {}),
          ...(scope.window ? { window: scope.window } : {}),
        })
      } else {
        res = await visual.visualRemember({
          image_base64: imageBase64,
          instruction: params.instruction || params.text || '',
          target_text: params.target_text,
          bbox: params.bbox,
          box_px: params.box_px,
          click: (Number.isFinite(Number(params.x)) && Number.isFinite(Number(params.y)) && params.click !== false)
            ? { x: Number(params.x), y: Number(params.y), width: Number(params.width) || 48, height: Number(params.height) || 48 }
            : params.click,
          width: params.width,
          height: params.height,
          source: params.source || 'teacher',
          ...(scope.app ? { app: scope.app } : {}),
          ...(scope.window ? { window: scope.window } : {}),
        })
      }
      writeOut({
        jsonrpc: '2.0', id: msg.id,
        result: { resultType: 'complete', content: [{ type: 'text', text: makeVisualResponse(res) }] },
      })
      return
    }
    if (action === 'wait') {
      const ms = Math.max(50, Math.min(5000, Math.trunc(Number(params.ms) || 500)))
      await new Promise(resolve => setTimeout(resolve, ms))
      writeOut({
        jsonrpc: '2.0',
        id: msg.id,
        result: { resultType: 'complete', content: [{ type: 'text', text: `已等待 ${ms}ms；请重新 screenshot 观察当前界面` }] },
      })
      return
    }
    let tool = ''
    let args = {}
    if (action === 'screenshot') {
      tool = 'get_window_state'
      args = { pid, window_id: windowId, include_screenshot: true, max_elements: 30, max_depth: 4 }
    } else if (action === 'focus') {
      tool = 'bring_to_front'
      args = { pid, window_id: windowId }
    } else if (action === 'click' || action === 'double_click' || action === 'right_click') {
      const x = Number(params.x)
      const y = Number(params.y)
      if (!Number.isFinite(x) || !Number.isFinite(y)) throw new Error('click 需要 x、y（截图像素坐标）')
      tool = 'click'
      args = {
        pid,
        window_id: windowId,
        x,
        y,
        ...(action === 'double_click' ? { count: 2 } : {}),
        ...(action === 'right_click' ? { button: 'right' } : {}),
        ...(delivery ? { delivery_mode: delivery } : {}),
      }
    } else if (action === 'type_text') {
      const text = String(params.text ?? '')
      if (!text) throw new Error('type_text 需要 text')
      tool = 'type_text'
      args = { pid, window_id: windowId, text, ...(delivery ? { delivery_mode: delivery } : {}) }
    } else if (action === 'press_key') {
      const key = String(params.key ?? '').trim()
      if (!key) throw new Error('press_key 需要 key')
      const chord = key.split('+').map(item => item.trim()).filter(Boolean)
      if (chord.length > 1) {
        // 模型常把组合键写进 press_key（如 "Ctrl+A"）：拆成 hotkey，避免上游只按最后一个键（"A"）。
        tool = 'hotkey'
        args = { pid, window_id: windowId, keys: normalizeVisionKeys(chord), ...(delivery ? { delivery_mode: delivery } : {}) }
      } else {
        tool = 'press_key'
        args = { pid, window_id: windowId, key, ...(delivery ? { delivery_mode: delivery } : {}) }
      }
    } else if (action === 'hotkey') {
      const rawKeys = Array.isArray(params.keys)
        ? params.keys.map(item => String(item)).filter(Boolean)
        : typeof params.keys === 'string' ? params.keys.split(/[+\s,]+/).filter(Boolean) : []
      const keys = normalizeVisionKeys(rawKeys)
      if (!keys.length) throw new Error('hotkey 需要 keys（例如 ["ctrl","a"]）')
      tool = 'hotkey'
      args = { pid, window_id: windowId, keys, ...(delivery ? { delivery_mode: delivery } : {}) }
    } else if (action === 'scroll') {
      const direction = String(params.direction || 'down').trim().toLowerCase()
      tool = 'scroll'
      args = { pid, window_id: windowId, direction, ...(delivery ? { delivery_mode: delivery } : {}) }
      if (Number.isFinite(Number(params.amount))) args.amount = Math.max(1, Math.min(20, Math.trunc(Number(params.amount))))
      if (Number.isFinite(Number(params.x))) args.x = Number(params.x)
      if (Number.isFinite(Number(params.y))) args.y = Number(params.y)
    } else if (action === 'drag') {
      const [fromX, fromY, toX, toY] = ['from_x', 'from_y', 'to_x', 'to_y'].map(key => Number(params[key]))
      if (![fromX, fromY, toX, toY].every(Number.isFinite)) throw new Error('drag 需要 from_x/from_y/to_x/to_y')
      tool = 'drag'
      args = {
        pid,
        window_id: windowId,
        from_x: fromX,
        from_y: fromY,
        to_x: toX,
        to_y: toY,
        ...(delivery ? { delivery_mode: delivery } : {}),
      }
    } else {
      throw new Error(`window_vision 不支持的 action：${action || '(空)'}（可用 screenshot/focus/click/double_click/right_click/type_text/press_key/hotkey/scroll/drag/wait/ground/remember）`)
    }
    // 坐标/输入类动作先尝试把目标窗口置前，避免被同应用文章窗/其他窗口遮挡，点击落到别的窗口上。
    if (action !== 'screenshot' && action !== 'focus') {
      await callUpstream('bring_to_front', { pid, window_id: windowId }).catch(() => {})
    }
    const result = action === 'screenshot'
      ? (await getWindowStateWithScreenshot(pid, windowId)).result
      : await callUpstream(tool, args)
    const content = Array.isArray(result.content) && result.content.length
      ? [...result.content]
      : [{ type: 'text', text: result.text || 'ok' }]
    if (action === 'screenshot' && content.some(item => item && item.type === 'image')) {
      content.push({
        type: 'text',
        text: '（截图图片已作为图片内容附在本工具结果中，请直接查看截图图片并按截图像素坐标操作；截图里控件看不清或需要精确定位时，可用 action:"ground" 传 instruction/target_text 获取 center_px 坐标后再 action:"click"。）',
      })
    }
    const responseMsg = {
      jsonrpc: '2.0',
      id: msg.id,
      result: {
        resultType: 'complete',
        content,
        ...(result.isError ? { isError: true } : {}),
      },
    }
    annotateScreenshots(responseMsg)
    writeOut(responseMsg)
  } catch (error) {
    writeOut({
      jsonrpc: '2.0',
      id: msg.id,
      result: {
        resultType: 'complete',
        content: [{ type: 'text', text: `window_vision 失败：${error?.message || String(error)}` }],
        isError: true,
      },
    })
  }
}

process.stdin.setEncoding('utf8')
process.stdin.on('data', chunk => {
  inputBuffer += chunk
  let idx
  while ((idx = inputBuffer.indexOf('\n')) >= 0) {
    const line = inputBuffer.slice(0, idx).trim()
    inputBuffer = inputBuffer.slice(idx + 1)
    if (!line) continue
    let forwardLine = line
    try {
      const msg = JSON.parse(line)
      // 宿主对 elicitation/create 的响应（服务端发起请求，无 method）：交回审批等待者，不转发上游。
      if (msg && msg.id != null && !msg.method && pendingApprovals.has(msg.id)) {
        const pending = pendingApprovals.get(msg.id)
        pendingApprovals.delete(msg.id)
        clearTimeout(pending.timer)
        if (msg.error) pending.reject(new Error(msg.error.message || 'elicitation request failed'))
        else pending.resolve(msg.result)
        continue
      }
      if (msg && msg.method === 'initialize' && msg.params && typeof msg.params === 'object') {
        const capabilities = msg.params.capabilities && typeof msg.params.capabilities === 'object' ? msg.params.capabilities : {}
        clientElicitation = Boolean(capabilities.elicitation)
      }
      if (msg && msg.params && typeof msg.params === 'object' && msg.params._meta && typeof msg.params._meta === 'object') {
        upstreamRequestMeta = msg.params._meta
      }
      if (msg && msg.method === 'tools/list' && msg.id != null) {
        pendingToolsList.add(msg.id)
      } else if (msg && msg.method === 'tools/call' && msg.id != null && msg.params) {
        if (msg.params.name === WINDOW_CLI_TOOL) {
          void handleWindowCliMessage(msg)
          continue
        }
        if (msg.params.name === WINDOW_CLI_SAVE_TOOL) {
          if (LOCAL_ONLY) {
            writeOut({
              jsonrpc: '2.0',
              id: msg.id,
              error: { code: -32602, message: 'local mode only supports window_cli' },
            })
            continue
          }
          void handleWindowCliSaveMessage(msg)
          continue
        }
        if (msg.params.name === WINDOW_VISION_TOOL) {
          if (LOCAL_ONLY) {
            writeOut({
              jsonrpc: '2.0',
              id: msg.id,
              error: { code: -32602, message: 'local mode only supports window_cli' },
            })
            continue
          }
          void handleWindowVisionMessage(msg)
          continue
        }
        // 脚本专用模式：拒绝直接调用 cua-driver 原始工具。
        writeOut({
          jsonrpc: '2.0',
          id: msg.id,
          error: {
            code: -32602,
            message: `tool ${String(msg.params.name)} is not available; use window_cli / window_cli_save_script (scripts only)`,
          },
        })
        continue
      }
    } catch {
      // 非 JSON 行原样转发给上游
    }
    if (!child.stdin.destroyed) child.stdin.write(forwardLine + '\n')
  }
})
process.stdin.on('end', () => {
  try { child.stdin.end() } catch { /* ignore */ }
  setTimeout(() => process.exit(0), 2000)
})

child.stdout.setEncoding('utf8')
child.stdout.on('data', chunk => {
  outputBuffer += chunk
  let idx
  while ((idx = outputBuffer.indexOf('\n')) >= 0) {
    const line = outputBuffer.slice(0, idx).trim()
    outputBuffer = outputBuffer.slice(idx + 1)
    if (!line) continue
    let msg
    try {
      msg = JSON.parse(line)
    } catch {
      process.stdout.write(line + '\n')
      continue
    }
    if (msg && msg.id != null && syntheticPending.has(msg.id)) {
      const pending = syntheticPending.get(msg.id)
      syntheticPending.delete(msg.id)
      clearTimeout(pending.timer)
      if (msg.error) pending.reject(new Error(msg.error.message || 'cua-driver JSON-RPC 错误'))
      else pending.resolve(msg.result)
      continue
    }
    if (msg && msg.id != null && pendingToolsList.has(msg.id)) {
      pendingToolsList.delete(msg.id)
      if (msg.result && Array.isArray(msg.result.tools)) {
        msg.result = { ...msg.result, tools: shapeTools(msg.result.tools) }
      }
    }
    if (msg && msg.result) {
      if (msg.id != null && pendingCalls.has(msg.id)) {
        const call = pendingCalls.get(msg.id)
        pendingCalls.delete(msg.id)
        compactToolResult(msg, call)
      }
      annotateScreenshots(msg)
    } else if (msg && msg.id != null && pendingCalls.has(msg.id)) {
      pendingCalls.delete(msg.id)
    }
    writeOut(msg)
  }
})
child.stderr.on('data', chunk => process.stderr.write(chunk))
child.on('error', error => {
  process.stderr.write(`cua-rsi: failed to start cua-driver: ${String(error)}\n`)
  process.exit(1)
})
child.on('exit', code => {
  setTimeout(() => process.exit(code ?? 0), 20)
})
process.on('exit', () => {
  try { child.kill() } catch { /* ignore */ }
})
process.on('SIGINT', () => process.exit(0))
process.on('SIGTERM', () => process.exit(0))

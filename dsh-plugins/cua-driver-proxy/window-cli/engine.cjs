'use strict'

/**
 * 窗口专用 CLI 引擎（通用框架）。
 *
 * 每个窗口应用在 `apps/<id>/manifest.json` 声明命令、参数与声明式宏步骤；
 * 复杂解析可登记同目录的 helper 模块（`helper.cjs`）作为受控辅助程序。
 * 宏步骤最终全部转换为对 cua-driver 工具的 JSON-RPC 调用，不绕过现有审批/审计链路。
 *
 * 清单加载顺序：内置 `<baseDir>/apps/*` → `<AI00X_WINDOW_CLI_DIR>/apps/*` →
 * `<DSH_HOME>/window-cli/apps/*`（后加载的同 id 覆盖前者，便于用户/学习登记）。
 */

const fs = require('node:fs')
const path = require('node:path')
const os = require('node:os')
const vm = require('node:vm')
const { parseTree, tokenOf, findPaneRange } = require('./lib/tree.cjs')

const RISK = new Set(['read', 'navigate', 'write'])
const MAX_RESULT_TEXT = 2600
/** 超长结果保留头尾：消息/日志类内容的最新部分在尾部，整段截尾会让模型错过最新状态。 */
function capResult(text, limit = MAX_RESULT_TEXT) {
  const value = String(text ?? '')
  if (value.length <= limit) return value
  const head = Math.ceil(limit * 0.5)
  const tail = Math.floor(limit * 0.45)
  return `${value.slice(0, head)}\n…（中间省略）…\n${value.slice(-tail)}`
}
const MAX_SCRIPT_CALLS = 16
const SCRIPT_TIMEOUT_MS = 25000
/** 生成脚本可调用的 cua-driver 工具（与岛内 CUA 白名单对齐，避免脚本能力越界）。 */
const SCRIPT_ALLOWED_TOOLS = new Set([
  'get_window_state', 'verify_state', 'list_windows', 'list_apps',
  'click', 'double_click', 'right_click', 'set_value', 'type_text',
  'press_key', 'hotkey', 'scroll', 'drag', 'move_cursor',
])
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms))

class WindowCliError extends Error {}

function normalize(value) {
  return String(value || '').trim().toLowerCase()
}

function clip(text, max = 300) {
  const value = String(text || '').replace(/\s+/g, ' ').trim()
  const chars = Array.from(value)
  return chars.length > max ? `${chars.slice(0, max - 1).join('')}…` : chars.join('')
}

function windowCliDataDir(env) {
  if (typeof env.AI00X_WINDOW_CLI_DIR === 'string' && env.AI00X_WINDOW_CLI_DIR.trim()) {
    return env.AI00X_WINDOW_CLI_DIR.trim()
  }
  if (typeof env.DSH_HOME === 'string' && env.DSH_HOME.trim()) {
    return path.join(env.DSH_HOME.trim(), 'window-cli')
  }
  const appData = env.APPDATA || path.join(os.homedir(), 'AppData', 'Roaming')
  return path.join(appData, 'Ai00-X', 'dsh', 'window-cli')
}

function listManifestDirs(baseDir, env) {
  const dirs = [path.join(baseDir, 'apps')]
  const dataDir = windowCliDataDir(env)
  if (dataDir !== baseDir) dirs.push(path.join(dataDir, 'apps'))
  return [...new Set(dirs.map(dir => path.resolve(dir)))]
}

function validateManifest(manifest, file) {
  if (!manifest || typeof manifest !== 'object') throw new Error('清单不是 JSON 对象')
  const id = typeof manifest.id === 'string' ? manifest.id.trim() : ''
  if (!/^[a-z0-9][a-z0-9_-]*$/i.test(id)) throw new Error('缺少合法的 id')
  const processList = manifest.match && Array.isArray(manifest.match.process)
    ? manifest.match.process.filter(item => typeof item === 'string' && item.trim())
    : []
  if (!processList.length) throw new Error('match.process 不能为空')
  const commands = Array.isArray(manifest.commands) ? manifest.commands : []
  if (!commands.length) throw new Error('commands 不能为空')
  const seen = new Set()
  for (const command of commands) {
    const name = typeof command?.name === 'string' ? command.name.trim() : ''
    if (!name || seen.has(name)) throw new Error(`命令名无效或重复：${String(command?.name)}`)
    seen.add(name)
    if (!RISK.has(command.risk)) throw new Error(`命令 ${name} 的 risk 必须是 read|navigate|write`)
    const hasSteps = Array.isArray(command.steps) && command.steps.length > 0
    const hasHandler = typeof command.handler === 'string' && command.handler.trim()
    if (!hasSteps && !hasHandler) throw new Error(`命令 ${name} 缺少 steps 或 handler`)
    const argNames = new Set()
    for (const arg of Array.isArray(command.args) ? command.args : []) {
      const argName = typeof arg?.name === 'string' ? arg.name.trim() : ''
      if (!argName || argNames.has(argName)) throw new Error(`命令 ${name} 的参数声明无效：${String(arg?.name)}`)
      argNames.add(argName)
    }
  }
  return { id, processList }
}

/**
 * 加载远端模型生成的窗口 CLI 脚本（CommonJS：`module.exports = { handler: async (args, ctx) => ... }`）。
 * 在隔离 vm 上下文中执行，无 require / process / fs，避免生成脚本触碰宿主能力。
 */
function loadScriptCode(code, filename) {
  const module = { exports: {} }
  const sandbox = {
    module,
    exports: module.exports,
    console: { log() {}, info() {}, warn() {}, error() {} },
    setTimeout: (fn, ms) => setTimeout(fn, Math.max(0, Math.min(Number(ms) || 0, 3000))),
    clearTimeout,
  }
  vm.createContext(sandbox)
  new vm.Script(String(code), { filename: filename || 'window-cli-script.cjs' }).runInContext(sandbox, { timeout: 2000 })
  const exported = module.exports
  if (!exported || typeof exported !== 'object') throw new Error('脚本未导出 module.exports 对象')
  return exported
}

function loadScriptModule(file) {
  return loadScriptCode(fs.readFileSync(file, 'utf8'), file)
}

function scriptRisk(declared, script) {
  const text = String(script || '')
  const hasWrite = /\b(?:type_text|set_value|press_key|hotkey|drag|run_steps)\b/.test(text)
  const hasNavigate = /\b(?:click|double_click|right_click|scroll|move_cursor)\b/.test(text)
  const risk = declared === 'write' || declared === 'navigate' || declared === 'read' ? declared : 'read'
  if (hasWrite || risk === 'write') return 'write'
  if (hasNavigate || risk === 'navigate') return 'navigate'
  return 'read'
}

/** 去掉 QQ 等聊天窗口的「会话列表」子树，避免无关会话预览泄露给模型/触发上游内容检查。 */
function stripConversationPane(text) {
  const source = String(text ?? '')
  const lines = source.split(/\r?\n/)
  const start = lines.findIndex(line => /^\s*-\s+Pane\s+"会话列表"/.test(line))
  if (start < 0) return source
  const indent = (lines[start].match(/^\s*/) || [''])[0].length
  let end = lines.length
  for (let i = start + 1; i < lines.length; i++) {
    if (!lines[i].trim()) continue
    const lineIndent = (lines[i].match(/^\s*/) || [''])[0].length
    if (lineIndent <= indent) {
      end = i
      break
    }
  }
  return [...lines.slice(0, start + 1), ...lines.slice(end)].join('\n')
}

function sanitizeScriptArg(raw) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined
  const name = typeof raw.name === 'string' ? raw.name.trim() : ''
  if (!/^[A-Za-z_$][\w$]*$/.test(name)) return undefined
  const type = raw.type === 'integer' || raw.type === 'number' || raw.type === 'boolean' ? raw.type : 'string'
  const arg = { name, type, required: raw.required === true }
  if (typeof raw.description === 'string' && raw.description.trim()) arg.description = raw.description.trim().slice(0, 120)
  if (typeof raw.default === 'string' || typeof raw.default === 'number' || typeof raw.default === 'boolean') arg.default = raw.default
  if (typeof raw.min === 'number' && Number.isFinite(raw.min)) arg.min = raw.min
  if (typeof raw.max === 'number' && Number.isFinite(raw.max)) arg.max = raw.max
  return arg
}

function loadApps(baseDir, env) {
  const apps = new Map()
  const warnings = []
  for (const appsDir of listManifestDirs(baseDir, env)) {
    if (!fs.existsSync(appsDir)) continue
    let entries = []
    try {
      entries = fs.readdirSync(appsDir, { withFileTypes: true })
    } catch (error) {
      warnings.push(`无法读取 ${appsDir}: ${error.message}`)
      continue
    }
    for (const entry of entries) {
      if (!entry.isDirectory()) continue
      const dir = path.join(appsDir, entry.name)
      const file = path.join(dir, 'manifest.json')
      if (!fs.existsSync(file)) continue
      try {
        const manifest = JSON.parse(fs.readFileSync(file, 'utf8'))
        const { id, processList } = validateManifest(manifest, file)
        let helperModule = {}
        if (typeof manifest.helper === 'string' && manifest.helper.trim()) {
          const helperPath = path.resolve(dir, manifest.helper.trim())
          if (!fs.existsSync(helperPath)) throw new Error(`helper 文件不存在：${helperPath}`)
          helperModule = require(helperPath)
        }
        let scriptModule = null
        if (typeof manifest.script === 'string' && manifest.script.trim()) {
          const scriptPath = path.resolve(dir, manifest.script.trim())
          if (!fs.existsSync(scriptPath)) throw new Error(`script 文件不存在：${scriptPath}`)
          scriptModule = loadScriptModule(scriptPath)
        }
        // 同一 id 的用户/生成清单覆盖内置清单：命令按名字合并（同名的脚本命令覆盖内置），
        // 内置 helper 与生成 script 并存，保证自动进化的同时不丢已有命令。
        const base = apps.get(id)
        const commands = new Map(base ? [...base.commands] : [])
        for (const command of manifest.commands) commands.set(command.name, command)
        const implemented = new Map()
        for (const [name, command] of commands) {
          const handler = command.handler || command.name
          const hasSteps = Array.isArray(command.steps) && command.steps.length > 0
          const hasScript = Boolean(scriptModule && typeof scriptModule[handler] === 'function')
          if (!hasSteps && !hasScript) {
            warnings.push(`${file}: 命令 ${name} 缺少可执行实现（steps 或脚本函数 ${handler}）`)
            continue
          }
          implemented.set(name, command)
        }
        const processes = [...new Set([...(base?.processes ?? []), ...processList.map(normalize)])]
        const windowClasses = [...new Set([
          ...(base?.manifest?.match?.windowClass ?? []),
          ...(Array.isArray(manifest.match?.windowClass) ? manifest.match.windowClass : []),
        ].map(normalize).filter(Boolean))]
        apps.set(id, {
          id,
          dir,
          manifest: {
            ...(base?.manifest ?? {}),
            ...manifest,
            match: { process: processes, ...(windowClasses.length ? { windowClass: windowClasses } : {}) },
          },
          processes,
          commands: implemented,
          helper: { ...(base?.helper ?? {}), ...helperModule },
          script: scriptModule ?? base?.script ?? null,
        })
      } catch (error) {
        warnings.push(`跳过 ${file}: ${error.message}`)
      }
    }
  }
  return { apps, warnings }
}

function usageOf(command) {
  const args = Array.isArray(command.args) ? command.args : []
  const rendered = args.map(arg => {
    const suffix = arg.required ? '*' : (arg.default !== undefined ? `=${arg.default}` : '?')
    return `${arg.name}${suffix}`
  })
  return rendered.length ? `${command.name} (${rendered.join(', ')})` : command.name
}

function argType(arg) {
  if (arg.type === 'integer' || arg.type === 'number') return 'number'
  if (arg.type === 'boolean') return 'boolean'
  return 'string'
}

function renderString(template, vars) {
  const source = String(template)
  return source.replace(/\{\{\s*([\w.]+)\s*\}\}/g, (_, key) => {
    const value = lookup(vars, key)
    if (value === undefined || value === null) return ''
    if (typeof value === 'object') return JSON.stringify(value)
    return String(value)
  })
}

function lookup(vars, key) {
  const parts = String(key).split('.')
  let current = vars
  for (const part of parts) {
    if (current == null || typeof current !== 'object') return undefined
    current = current[part]
  }
  return current
}

const EXACT_PLACEHOLDER = /^\{\{\s*([\w.]+)\s*\}\}$/

function renderDeep(value, vars) {
  if (typeof value === 'string') {
    const exact = EXACT_PLACEHOLDER.exec(value)
    if (exact) return lookup(vars, exact[1])
    return renderString(value, vars)
  }
  if (Array.isArray(value)) return value.map(item => renderDeep(item, vars))
  if (value && typeof value === 'object') {
    const out = {}
    for (const [key, item] of Object.entries(value)) {
      const rendered = renderDeep(item, vars)
      if (rendered !== undefined) out[key] = rendered
    }
    return out
  }
  return value
}

function isTruthyRendered(value) {
  if (typeof value === 'boolean') return value
  if (typeof value === 'number') return value !== 0 && !Number.isNaN(value)
  if (value === undefined || value === null) return false
  const text = String(value).trim().toLowerCase()
  return !(text === '' || text === 'false' || text === '0' || text === 'null' || text === 'undefined' || text === '[]' || text === '{}')
}

function coerceArgs(command, rawArgs) {
  let input = rawArgs
  if (typeof input === 'string') {
    try {
      input = input.trim() ? JSON.parse(input) : {}
    } catch {
      throw new WindowCliError(`命令 ${command.name} 的 args 不是合法 JSON 对象`)
    }
  }
  if (input == null) input = {}
  if (typeof input !== 'object' || Array.isArray(input)) {
    throw new WindowCliError(`命令 ${command.name} 的 args 必须是对象`)
  }
  const specs = new Map((Array.isArray(command.args) ? command.args : []).map(arg => [arg.name, arg]))
  for (const key of Object.keys(input)) {
    if (!specs.has(key)) {
      const allowed = [...specs.keys()].join(', ') || '无'
      throw new WindowCliError(`命令 ${command.name} 不支持参数 ${key}（可用参数：${allowed}）`)
    }
  }
  const out = {}
  for (const [name, spec] of specs) {
    const type = argType(spec)
    let value = input[name]
    if (value === undefined || value === null || (typeof value === 'string' && spec.type !== 'string' && !value.trim())) {
      if (spec.required) {
        throw new WindowCliError(`命令 ${command.name} 缺少必填参数 ${name}（用法：${usageOf(command)}）`)
      }
      if (spec.default !== undefined) out[name] = spec.default
      continue
    }
    if (type === 'number') {
      const num = Number(value)
      if (!Number.isFinite(num)) throw new WindowCliError(`参数 ${name} 必须是数字`)
      let result = spec.type === 'integer' ? Math.trunc(num) : num
      if (spec.type === 'integer' && !Number.isInteger(num)) {
        throw new WindowCliError(`参数 ${name} 必须是整数`)
      }
      if (typeof spec.min === 'number' && result < spec.min) result = spec.min
      if (typeof spec.max === 'number' && result > spec.max) result = spec.max
      out[name] = result
    } else if (type === 'boolean') {
      if (typeof value === 'boolean') out[name] = value
      else if (value === 'true' || value === 'false') out[name] = value === 'true'
      else throw new WindowCliError(`参数 ${name} 必须是布尔值`)
    } else {
      const text = String(value).trim()
      if (spec.required && !text) {
        throw new WindowCliError(`命令 ${command.name} 缺少必填参数 ${name}（用法：${usageOf(command)}）`)
      }
      if (text || spec.required) out[name] = text
    }
  }
  return out
}

function parseWindowLines(text) {
  const windows = []
  for (const line of String(text || '').split(/\r?\n/)) {
    const match = /^\s*-\s+(.+?)\s+\(pid\s+(\d+)\)(?:\s+"([^"]*)")?(.*)$/.exec(line)
    if (!match) continue
    const rest = match[4] || ''
    const windowMatch = /\[window_id:\s*(\d+)\]/.exec(rest)
    windows.push({
      app: match[1].trim(),
      pid: Number(match[2]),
      title: match[3] || '',
      windowId: windowMatch ? Number(windowMatch[1]) : 0,
      offScreen: /\[off-screen\]/.test(rest),
    })
  }
  return windows
}

function appMatchesKey(app, key) {
  const wanted = normalize(key)
  if (!wanted) return false
  if (app.id === wanted || normalize(app.manifest.name) === wanted) return true
  const bare = wanted.replace(/\.exe$/i, '')
  return app.processes.some(proc => proc === wanted || proc.replace(/\.exe$/i, '') === bare)
}

function matchWindowApp(apps, windowAppName) {
  const name = normalize(windowAppName)
  const bare = name.replace(/\.exe$/i, '')
  for (const app of apps.values()) {
    if (app.processes.some(proc => proc === name || proc.replace(/\.exe$/i, '') === bare)) return app
  }
  return null
}

function createWindowCli({ baseDir, callUpstream, env = process.env }) {
  const { apps, warnings } = loadApps(baseDir, env)
  for (const warning of warnings) process.stderr.write(`cua-driver-proxy window-cli: ${warning}\n`)

  const appListText = () => [...apps.values()]
    .map(app => `${app.id} (${app.manifest.name || app.id})`)
    .join('；') || '无'

  function describeTool() {
    const lines = [
      'Run a registered per-window CLI command (script or macro over the target window UIA tree: read + locate + act + verify in one call).',
      'Args: { command, args?, pid?, window_id?, app? }. pid/window_id identify the target window; app (manifest id or process name) is auto-detected from pid when omitted.',
      'Built-in command for any window: inspect (args: query? OR pane?, max_elements=800, max_depth=30) returns a focused slice of the window UIA text tree (read-only, no screenshot); pass query to match rows or pane:"PaneName" for that pane subtree. Bare inspect without query/pane is rejected.',
      'Raw cua-driver tools are NOT exposed directly; all desktop actions go through window_cli commands. read/navigate commands are auto-approved; write commands need user approval.',
    ]
    if (apps.size) {
      lines.push('Registered:')
      for (const app of apps.values()) {
        const commands = [...app.commands.values()]
          .map(command => `${command.name}(${command.args?.map(arg => `${arg.name}${arg.required ? '*' : (arg.default !== undefined ? `=${arg.default}` : '?')}`).join(',') || ''})=${command.risk}`)
          .join(' | ')
        lines.push(`- ${app.id} [${app.processes.join(',')}]: ${commands}`)
      }
    } else {
      lines.push('Registered: none')
    }
    return lines.join('\n')
  }

  async function upstreamText(name, args) {
    const result = await callUpstream(name, args)
    const text = typeof result?.text === 'string' ? result.text : ''
    if (result?.isError) {
      throw new WindowCliError(`cua-driver ${name} 失败：${clip(text || '无详情', 320)}`)
    }
    return text
  }

  async function resolveTarget(app, params) {
    let pid = Number(params.pid) || 0
    let windowId = Number(params.window_id) || 0
    if (pid > 0 && windowId > 0) return { pid, windowId, app }
    if (!app) {
      throw new WindowCliError('window_cli 需要 pid 和 window_id（目标窗口参数），或提供已注册的 app')
    }
    const filter = app.manifest.match.process[0]
    const listText = await upstreamText('list_windows', { app: filter })
    const windows = parseWindowLines(listText).filter(item => item.windowId > 0)
    const pick = (items) => {
      if (!items.length) return null
      if (items.length === 1) return items[0]
      const visible = items.filter(item => !item.offScreen)
      return visible.length === 1 ? visible[0] : null
    }
    let chosen = null
    if (pid > 0) {
      const samePid = windows.filter(item => item.pid === pid)
      if (windowId > 0) chosen = { pid, windowId }
      else {
        const one = pick(samePid)
        if (one) chosen = { pid: one.pid, windowId: one.windowId }
      }
    } else {
      const one = pick(windows)
      if (one) chosen = { pid: one.pid, windowId: one.windowId }
    }
    if (!chosen) {
      throw new WindowCliError(`无法从已打开窗口唯一确定 ${app.id} 的目标窗口，请显式传 pid 和 window_id`)
    }
    return { pid: chosen.pid, windowId: chosen.windowId, app }
  }

  async function resolveAppAndTarget(params) {
    const command = typeof params.command === 'string' ? params.command.trim() : ''
    if (!command) throw new WindowCliError(`缺少 command 参数（已注册应用：${appListText()}）`)
    let app = null
    if (typeof params.app === 'string' && params.app.trim()) {
      app = [...apps.values()].find(item => appMatchesKey(item, params.app)) || null
      if (!app) throw new WindowCliError(`未注册窗口 CLI 应用「${params.app}」（已注册：${appListText()}）`)
    }
    let pid = Number(params.pid) || 0
    let windowId = Number(params.window_id) || 0

    // 缺 app 时：先按 pid 查窗口进程，再按进程名匹配清单。
    if (!app && pid > 0) {
      const listText = await upstreamText('list_windows', { pid })
      const windows = parseWindowLines(listText)
      const hit = windows.find(item => item.pid === pid && (windowId <= 0 || item.windowId === windowId)) || windows[0]
      if (hit) {
        app = matchWindowApp(apps, hit.app)
        if (!windowId && hit.windowId > 0) windowId = hit.windowId
      }
    }
    // 带 app 但没给窗口：按 app 的进程过滤窗口。
    if (!pid && app) {
      const listText = await upstreamText('list_windows', { app: app.manifest.match.process[0] })
      const windows = parseWindowLines(listText).filter(item => item.windowId > 0)
      const visible = windows.filter(item => !item.offScreen)
      const only = windows.length === 1 ? windows[0] : (visible.length === 1 ? visible[0] : null)
      if (only) {
        pid = only.pid
        windowId = only.windowId
      }
    }
    if (!app) {
      throw new WindowCliError(`无法识别目标窗口对应的窗口 CLI 应用（已注册：${appListText()}；请提供已注册窗口的 pid/window_id 或 app）`)
    }
    if (pid <= 0 || windowId <= 0) {
      const resolved = await resolveTarget(app, { pid, window_id: windowId })
      pid = resolved.pid
      windowId = resolved.windowId
    }
    const commandSpec = app.commands.get(command)
    if (!commandSpec) {
      const available = [...app.commands.values()].map(usageOf).join('；')
      throw new WindowCliError(`应用 ${app.id} 没有命令「${command}」（可用：${available}）`)
    }
    return { app, commandSpec, pid, windowId }
  }

  async function saveScript(params) {
    const request = params && typeof params === 'object' ? params : {}
    const pid = Number(request.pid) || 0
    const windowId = Number(request.window_id) || 0
    if (pid <= 0 || windowId <= 0) {
      throw new WindowCliError('window_cli_save_script 需要目标窗口 pid 和 window_id')
    }
    const script = typeof request.script === 'string' ? request.script.trim() : ''
    if (!script) throw new WindowCliError('缺少 script 脚本内容（CommonJS：module.exports = { handler: async (args, ctx) => ... }）')
    if (script.length > 64 * 1024) throw new WindowCliError('脚本过大（上限 64KB）')
    let scriptModule
    try {
      scriptModule = loadScriptCode(script, 'generated-window-cli-script.cjs')
    } catch (error) {
      throw new WindowCliError(`脚本加载失败：${error?.message || String(error)}`)
    }
    const listText = await upstreamText('list_windows', { pid })
    const windows = parseWindowLines(listText)
    const windowHit = windows.find(item => item.pid === pid && item.windowId === windowId)
      || windows.find(item => item.pid === pid)
    const processName = windowHit ? normalize(windowHit.app) : ''
    // 同一窗口进程只保留一个 CLI 应用：优先复用按进程匹配到的已有应用 id，
    // 避免多个应用匹配同一进程导致后续调用/任务书指向旧脚本。
    const processApp = processName ? matchWindowApp(apps, processName) : null
    const requestedId = typeof request.id === 'string' && /^[a-z0-9][a-z0-9_-]{0,39}$/i.test(request.id.trim())
      ? request.id.trim().toLowerCase()
      : ''
    let base = processApp || (requestedId ? [...apps.values()].find(item => item.id === requestedId) || null : null)
    const processId = processName ? processName.replace(/\.exe$/i, '').replace(/[^a-z0-9_-]/g, '') : ''
    const id = processApp?.id || requestedId || processId
    if (!id) throw new WindowCliError('无法确定窗口 CLI 应用 id（请传 id 或确保目标窗口可被 list_windows 列出）')
    const rawCommands = Array.isArray(request.commands) ? request.commands.slice(0, 8) : []
    const manifestCommands = []
    for (const rawCommand of rawCommands) {
      if (!rawCommand || typeof rawCommand !== 'object' || Array.isArray(rawCommand)) continue
      const name = typeof rawCommand.name === 'string' ? rawCommand.name.trim() : ''
      if (!/^[a-z0-9][a-z0-9_-]{0,39}$/i.test(name)) continue
      const rawHandler = typeof rawCommand.handler === 'string' ? rawCommand.handler.trim() : ''
      const handlerCandidates = []
      const identMatch = /^([A-Za-z_$][\w$]*)/.exec(rawHandler)
      if (identMatch) handlerCandidates.push(identMatch[1])
      handlerCandidates.push(name)
      handlerCandidates.push(name.replace(/[-_]([a-z])/g, (_, char) => char.toUpperCase()))
      const handler = handlerCandidates.find(candidate => typeof scriptModule[candidate] === 'function') || ''
      if (!handler) continue
      // 参数声明兼容数组与对象映射两种写法（模型有时给 {group:{type:"string"}}）。
      let rawArgs = rawCommand.args
      if (rawArgs && typeof rawArgs === 'object' && !Array.isArray(rawArgs)) {
        rawArgs = Object.entries(rawArgs).map(([argName, spec]) => {
          if (spec && typeof spec === 'object' && !Array.isArray(spec)) return { name: argName, ...spec }
          return { name: argName, type: typeof spec === 'boolean' ? 'boolean' : typeof spec === 'number' ? 'number' : 'string' }
        })
      }
      const args = Array.isArray(rawArgs)
        ? rawArgs.map(sanitizeScriptArg).filter(Boolean)
        : []
      const risk = scriptRisk(rawCommand.risk, script)
      const description = typeof rawCommand.description === 'string' && rawCommand.description.trim()
        ? rawCommand.description.trim().slice(0, 160)
        : name
      const usage = typeof rawCommand.usage === 'string' && rawCommand.usage.trim()
        ? rawCommand.usage.trim().slice(0, 120)
        : `${name}${args.length ? ' ' + args.map(item => `${item.name}${item.required ? ` <${item.name}>` : ''}`).join(' ') : ''}`
      manifestCommands.push({ name, risk, description, usage, args, handler })
    }
    if (!manifestCommands.length) {
      const exported = Object.keys(scriptModule).join(', ') || '无'
      const declared = rawCommands.map(cmd => `${String(cmd?.name ?? '?')}[handler=${String(cmd?.handler ?? '')}]`).join(', ') || '无'
      throw new WindowCliError(`脚本没有可用命令：commands 中的 name 需为字母数字/下划线/连字符，且 handler（或命令名/驼峰名）需在 module.exports 导出为函数。已声明：${declared}；已导出：${exported}`)
    }
    const processes = [...new Set([
      ...(base?.processes ?? []),
      ...(processName ? [processName] : []),
    ].filter(Boolean))]
    if (!processes.length) throw new WindowCliError('无法确定目标窗口进程名')
    const windowClasses = [...new Set([
      ...(base?.manifest?.match?.windowClass ?? []),
      ...(Array.isArray(request.windowClasses)
        ? request.windowClasses.filter(item => typeof item === 'string' && item.trim()).map(item => normalize(item))
        : []),
    ].filter(Boolean))]
    const appName = typeof request.name === 'string' && request.name.trim()
      ? request.name.trim().slice(0, 40)
      : (base?.manifest?.name || id.toUpperCase())
    const manifest = {
      id,
      name: appName,
      match: { process: processes, ...(windowClasses.length ? { windowClass: windowClasses } : {}) },
      script: 'script.cjs',
      source: {
        kind: 'remote-script',
        generatedAt: Date.now(),
        ...(typeof request.instruction === 'string' && request.instruction.trim()
          ? { task: request.instruction.trim().replace(/\s+/g, ' ').slice(0, 120) }
          : {}),
      },
      commands: manifestCommands,
    }
    const dir = path.join(windowCliDataDir(env), 'apps', id)
    try {
      fs.mkdirSync(dir, { recursive: true })
      fs.writeFileSync(path.join(dir, 'manifest.json'), JSON.stringify(manifest, null, 2))
      fs.writeFileSync(path.join(dir, 'script.cjs'), script)
    } catch (error) {
      throw new WindowCliError(`保存窗口 CLI 脚本失败：${error?.message || String(error)}`)
    }
    // 与磁盘加载同构：保留内置声明式命令，新脚本同名命令覆盖；脚本命令只保留本脚本实现的。
    const mergedCommands = new Map(
      base ? [...base.commands].filter(([, command]) => Array.isArray(command.steps) && command.steps.length > 0) : [],
    )
    for (const command of manifestCommands) mergedCommands.set(command.name, command)
    apps.set(id, {
      id,
      dir,
      manifest: {
        ...(base?.manifest ?? {}),
        ...manifest,
        match: { process: processes, ...(windowClasses.length ? { windowClass: windowClasses } : {}) },
      },
      processes,
      commands: mergedCommands,
      helper: { ...(base?.helper ?? {}) },
      script: scriptModule,
    })
    const savedText = `已保存窗口 CLI 脚本：${id}（${dir}）\n注册命令：${manifestCommands.map(command => `${command.usage}（${command.risk}）`).join(' / ')}`
    if (request.run && typeof request.run === 'object' && typeof request.run.command === 'string' && request.run.command.trim()) {
      const runResult = await run({
        command: request.run.command.trim(),
        args: request.run.args,
        pid,
        window_id: windowId,
      })
      const combined = `${savedText}\n\n执行 ${runResult.command} 结果：\n${runResult.text}`
      return { text: capResult(combined), app: id, command: runResult.command }
    }
    return { text: savedText, app: id, command: 'save-script' }
  }

  async function run(params) {
    const request = params && typeof params === 'object' ? params : {}
    const wantedCommand = typeof request.command === 'string' ? request.command.trim() : ''
    if (!wantedCommand) throw new WindowCliError(`缺少 command 参数（已注册应用：${appListText()}）`)
    if (wantedCommand === 'inspect') {
      const pid = Number(request.pid) || 0
      const windowId = Number(request.window_id) || 0
      if (pid <= 0 || windowId <= 0) throw new WindowCliError('inspect 需要 pid 和 window_id')
      let rawArgs = request.args
      if (typeof rawArgs === 'string') {
        try {
          rawArgs = rawArgs.trim() ? JSON.parse(rawArgs) : {}
        } catch {
          rawArgs = {}
        }
      }
      const args = rawArgs && typeof rawArgs === 'object' && !Array.isArray(rawArgs) ? rawArgs : {}
      if (!(typeof args.query === 'string' && args.query.trim())
        && !(typeof args.pane === 'string' && args.pane.trim())
        && args.full_output !== true) {
        throw new WindowCliError('inspect 需要 query 或 pane 聚焦读取（例如 {query:"会话名"} 或 {pane:"消息列表"}），不要一次拉取整窗大段无关内容')
      }
      if (typeof args.pane === 'string' && args.pane.trim()) {
        const full = await upstreamText('get_window_state', {
          pid,
          window_id: windowId,
          include_screenshot: false,
          max_elements: Math.max(1, Math.min(3000, Math.trunc(Number(args.max_elements) || 1200))),
          max_depth: Math.max(1, Math.min(40, Math.trunc(Number(args.max_depth) || 30))),
        })
        const tree = parseTree(full)
        const range = findPaneRange(tree, args.pane.trim())
        if (!range) throw new WindowCliError(`inspect 未找到 Pane「${args.pane.trim()}」`)
        const lines = [tree.all[range.start].line, ...range.nodes.map(node => node.line)]
        const out = lines.join('\n')
        return { text: capResult(out, 3000), app: 'inspect', command: 'inspect' }
      }
      const payload = {
        pid,
        window_id: windowId,
        include_screenshot: false,
        max_elements: Math.max(1, Math.min(3000, Math.trunc(Number(args.max_elements) || 800))),
        max_depth: Math.max(1, Math.min(40, Math.trunc(Number(args.max_depth) || 16))),
      }
      if (typeof args.query === 'string' && args.query.trim()) payload.query = args.query.trim().slice(0, 120)
      if (typeof args.since === 'string' && args.since.trim()) payload.since = args.since.trim().slice(0, 64)
      if (args.full_output === true) payload.full_output = true
      const text = await upstreamText('get_window_state', payload)
      return { text: capResult(text, 3000), app: 'inspect', command: 'inspect' }
    }
    const { app, commandSpec, pid, windowId } = await resolveAppAndTarget(request)
    const args = coerceArgs(commandSpec, request.args)
    const vars = { ...args }
    const target = { pid, window_id: windowId }
    const helperCallTool = async (name, callArgs) => {
      const payload = callArgs && typeof callArgs === 'object' ? { ...callArgs } : {}
      if (payload.pid == null) payload.pid = target.pid
      if (payload.window_id == null) payload.window_id = target.window_id
      return upstreamText(name, payload)
    }
    const ctx = {
      app,
      target,
      vars,
      args,
      pid: target.pid,
      window_id: target.window_id,
      callTool: helperCallTool,
      parseTree,
      tokenOf,
      findPaneRange,
      sleep: ms => sleep(Math.max(0, Math.min(Number(ms) || 0, 3000))),
      readTree: async options => {
        const opts = options && typeof options === 'object' && !Array.isArray(options) ? options : {}
        return stripConversationPane(await helperCallTool('get_window_state', {
          ...opts,
          pid: target.pid,
          window_id: target.window_id,
          include_screenshot: false,
          max_elements: Math.max(1, Math.min(3000, Math.trunc(Number(opts.max_elements) || 800))),
          max_depth: Math.max(1, Math.min(40, Math.trunc(Number(opts.max_depth) || 30))),
        }))
      },
      clickText: async (text, options) => {
        const wanted = String(text ?? '').trim()
        if (!wanted) throw new WindowCliError('clickText 需要文本')
        const opts = options && typeof options === 'object' && !Array.isArray(options) ? options : {}
        const raw = await helperCallTool('get_window_state', {
          pid: target.pid,
          window_id: target.window_id,
          include_screenshot: false,
          query: wanted.slice(0, 60),
          max_elements: Math.max(1, Math.min(3000, Math.trunc(Number(opts.max_elements) || 800))),
          max_depth: Math.max(1, Math.min(40, Math.trunc(Number(opts.max_depth) || 30))),
        })
        const tree = parseTree(raw)
        if (!tree.snapshotId) throw new WindowCliError('clickText 读取窗口状态失败（缺少 snapshot_id）')
        const norm = value => String(value ?? '').trim().toLowerCase()
        let pane = null
        if (typeof opts.pane === 'string' && opts.pane.trim()) {
          pane = findPaneRange(tree, opts.pane.trim())
          if (!pane) throw new WindowCliError(`clickText 未找到 Pane「${opts.pane.trim()}」`)
        }
        const pool = pane ? pane.nodes : tree.all
        const textNodes = pool.filter(node => node.role === 'Text' && node.name)
        const exact = textNodes.filter(node => norm(node.name) === norm(wanted))
        const partial = textNodes.filter(node => norm(node.name).includes(norm(wanted)))
        const matches = exact.length ? exact : partial
        if (!matches.length) throw new WindowCliError(`clickText 未找到包含「${wanted}」的文本节点`)
        if (matches.length > 1 && !exact.length) {
          throw new WindowCliError(`clickText 匹配到多个节点：${matches.slice(0, 8).map(node => node.name).join('、')}`)
        }
        const hit = matches[0]
        const list = pool.includes(hit) ? pool : tree.all
        const pos = list.indexOf(hit)
        let clickable = null
        for (let index = pos - 1; index >= 0; index--) {
          const node = list[index]
          if (node.indent >= hit.indent) continue
          if (node.index != null && node.actions.includes('invoke')) {
            clickable = node
            break
          }
        }
        if (!clickable) {
          clickable = list.find(node => node.index != null
            && node.actions.includes('invoke')
            && ['Button', 'ListItem', 'TreeItem'].includes(node.role)
            && norm(node.name) === norm(wanted)) || null
        }
        if (!clickable) throw new WindowCliError(`clickText 未找到「${hit.name}」的可点击容器`)
        const token = tokenOf(clickable, tree.snapshotId)
        if (!token) throw new WindowCliError('clickText 无法生成 element_token')
        const clickTextResult = await helperCallTool('click', { element_token: token })
        await sleep(350)
        // 后台点击回执是 effect not verified；界面切换常需 0.8~1.5s，必要时补点一次并等待。
        if (/effect not verified/i.test(clickTextResult)) {
          await helperCallTool('click', { element_token: token })
        }
        await sleep(800)
        return { ok: true, token, matched: hit.name, snapshot: tree.snapshotId, click: clip(clickTextResult, 200) }
      },
    }
    // 远端模型总结生成的 CLI 脚本命令：handler 对应 script 模块导出的函数。
    const handlerName = commandSpec.handler || commandSpec.name
    const scriptFn = app.script && typeof app.script[handlerName] === 'function' ? app.script[handlerName] : null
    if (scriptFn) {
      let calls = 0
      let timedOut = false
      const scriptCtx = {
        ...ctx,
        callTool: async (name, callArgs) => {
          const toolName = String(name || '').trim()
          if (!SCRIPT_ALLOWED_TOOLS.has(toolName)) {
            throw new WindowCliError(`脚本不允许调用工具 ${toolName || '(空)'}`)
          }
          if (++calls > MAX_SCRIPT_CALLS) {
            throw new WindowCliError(`脚本调用 cua-driver 次数超过上限（${MAX_SCRIPT_CALLS}）`)
          }
          const result = await helperCallTool(toolName, callArgs)
          return toolName === 'get_window_state' ? stripConversationPane(result) : result
        },
      }
      let result
      try {
        result = await Promise.race([
          Promise.resolve().then(() => scriptFn({ ...args }, scriptCtx)),
          sleep(SCRIPT_TIMEOUT_MS).then(() => {
            timedOut = true
            return { text: `脚本执行超过 ${SCRIPT_TIMEOUT_MS / 1000} 秒`, isError: true }
          }),
        ])
      } catch (error) {
        throw new WindowCliError(error?.message || String(error))
      }
      if (timedOut) throw new WindowCliError(`脚本执行超过 ${SCRIPT_TIMEOUT_MS / 1000} 秒`)
      if (result && typeof result === 'object' && result.isError === true) {
        throw new WindowCliError(typeof result.text === 'string' ? result.text : '脚本返回错误')
      }
      let text = typeof result === 'string'
        ? result
        : result && typeof result === 'object' && typeof result.text === 'string'
          ? result.text
          : JSON.stringify(result ?? '')
      if (typeof text !== 'string') text = String(text)
      return { text: capResult(text), app: app.id, command: commandSpec.name }
    }
    if (!Array.isArray(commandSpec.steps)) {
      throw new WindowCliError(`命令 ${app.id}.${commandSpec.name} 缺少可执行实现（脚本函数 ${handlerName} 不存在）`)
    }
    for (const step of commandSpec.steps) {
      if (!step || typeof step !== 'object') throw new WindowCliError('宏步骤格式无效')
      if (step.when !== undefined && !isTruthyRendered(renderString(step.when, vars))) continue
      if (step.unless !== undefined && isTruthyRendered(renderString(step.unless, vars))) continue
      if (step.call) {
        const callArgs = renderDeep(step.args || {}, vars)
        const payload = callArgs && typeof callArgs === 'object' && !Array.isArray(callArgs) ? { ...callArgs } : {}
        if (payload.pid == null) payload.pid = target.pid
        if (payload.window_id == null) payload.window_id = target.window_id
        const text = await upstreamText(step.call, payload)
        if (step.save) vars[step.save] = text
        if (typeof step.settleMs === 'number' && step.settleMs > 0) await sleep(step.settleMs)
        continue
      }
      if (step.helper) {
        const fn = app.helper[step.helper]
        if (typeof fn !== 'function') throw new WindowCliError(`应用 ${app.id} 的 helper 缺少函数 ${step.helper}`)
        const helperArgs = renderDeep(step.args || {}, vars) || {}
        let result
        try {
          result = await fn(helperArgs, ctx)
        } catch (error) {
          throw new WindowCliError(error?.message || String(error))
        }
        if (step.save) vars[step.save] = result
        if (typeof step.settleMs === 'number' && step.settleMs > 0) await sleep(step.settleMs)
        continue
      }
      if (step.return !== undefined) {
        let text
        if (typeof step.return === 'string') text = renderString(step.return, vars)
        else if (step.return && typeof step.return === 'object' && typeof step.return.text === 'string') {
          text = renderString(step.return.text, vars)
        } else text = JSON.stringify(renderDeep(step.return, vars))
        if (text.length > MAX_RESULT_TEXT) text = `${text.slice(0, MAX_RESULT_TEXT - 1)}…`
        return { text, app: app.id, command: commandSpec.name }
      }
      throw new WindowCliError('未知宏步骤（需要 call / helper / return 之一）')
    }
    throw new WindowCliError(`命令 ${app.id}.${commandSpec.name} 的宏没有 return 步骤`)
  }

  function describeSaveTool() {
    return [
      'Save or update the window-specific CLI script (persisted under DSH_HOME/window-cli/apps/<id>/ and loaded immediately; later sessions and the local small model reuse it).',
      'Input: { pid, window_id, id?, name?, windowClasses?, commands:[{name, risk?, description?, usage?, handler?, args?}], script, run?:{command, args?} }. Pass `run` to execute a saved command immediately and see its output.',
      'Script contract (CommonJS, runs in isolated vm without require/process/fs): module.exports = { handlerName: async (args, ctx) => { ... } } returning a compact string or {text,isError}.',
      'ctx.callTool(name, args) calls cua-driver with pid/window_id auto-injected; allowed tools: get_window_state, verify_state, list_windows, list_apps, click, double_click, right_click, set_value, type_text, press_key, hotkey, scroll, drag, move_cursor.',
      'ctx.parseTree(text) parses get_window_state markdown into {all, snapshotId, partial} nodes (index/role/name/actions/indent); ctx.tokenOf(node, snapshotId) -> element_token; ctx.findPaneRange(tree, paneName) -> {pane,start,end,nodes}; ctx.sleep(ms) waits up to 3000ms.',
      'High-level helpers: ctx.readTree(opts) calls get_window_state (screenshot-free, defaults max_elements 800/max_depth 30); ctx.clickText(text, {pane?}) finds the matching text node in the latest UIA tree, clicks its nearest clickable ancestor, waits 250ms and returns {ok,token,matched}.',
      'IMPORTANT: Never return an entire UIA tree or unrelated conversations to the model (large raw trees trigger upstream content inspection 400 errors and waste context; results are capped at 1600 chars). Return only compact target text (for a chat: the target message lines, usually <800 chars).',
      'Example: module.exports = { readChat: async (args, ctx) => { await ctx.clickText(args.chat, { pane: "会话列表" }); const text = await ctx.readTree({ max_elements: 1800, max_depth: 40 }); const tree = ctx.parseTree(text); const pane = ctx.findPaneRange(tree, "消息列表"); const rows = pane ? pane.nodes.filter(n => n.role === "Text" && n.name) : []; return rows.slice(-Math.max(1, (args.limit || 5) * 3)).join(" "); } }',
      'Rules: get_window_state must pass include_screenshot:false and numeric max_elements/max_depth; never use screenshot or x/y coordinates. Parameterize conversation/group/chat names and input text through args; never hardcode specific names or message contents. Only read/navigate actions unless the user explicitly asked for text input or sending. After click/navigation sleep briefly and re-read to verify; throw clear Chinese errors listing candidates when a target is missing.',
      'Risk is inferred locally from script content (type_text/set_value/press_key/hotkey/drag/run_steps -> write requires approval; click/scroll -> navigate; else read).',
    ].join('\n')
  }

  return { describeTool, describeSaveTool, run, saveScript, apps }
}

module.exports = { createWindowCli, WindowCliError, parseWindowLines }

'use strict'

/**
 * 窗口专用 CLI 引擎（通用框架）。
 *
 * 每个窗口应用在 `apps/<id>/manifest.json` 声明命令、参数与声明式宏步骤；
 * 复杂解析可登记同目录的 helper 模块（`helper.cjs`）作为受控辅助程序。
 * 宏步骤最终全部转换为对 cua-driver 工具的 JSON-RPC 调用，不绕过现有审批/审计链路。
 *
 * 清单加载顺序：内置 `<baseDir>/apps/*` → 数据目录 `apps/*`（后加载的同 id 覆盖前者，便于
 * 用户/学习登记）。数据目录优先级：`AI00X_WINDOW_CLI_DIR` → `CUA_WINDOW_CLI_DIR` →
 * `<DSH_HOME>/window-cli` → `<APPDATA>/Ai00-X/dsh/window-cli`。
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
  'get_window_state', 'verify_state', 'list_windows', 'list_apps', 'bring_to_front',
  'click', 'double_click', 'right_click', 'set_value', 'type_text',
  'press_key', 'hotkey', 'scroll', 'drag', 'move_cursor',
])
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms))

class WindowCliError extends Error {}

function normalize(value) {
  return String(value || '').trim().toLowerCase()
}

/** UWP 等共用宿主进程：进程/窗口类相同，必须结合窗口标题区分具体应用，避免跨应用串用脚本。 */
const SHARED_WINDOW_HOSTS = new Set(['applicationframehost'])

function isSharedHostProcess(name) {
  return SHARED_WINDOW_HOSTS.has(normalize(name).replace(/\.exe$/i, ''))
}

/** 窗口标题里的应用身份：取「文档 - 应用」最后一段并规范化。 */
function windowTitleIdentity(title) {
  const trimmed = String(title || '').trim()
  if (!trimmed) return ''
  const parts = trimmed.split(/\s+[-–—]\s+/)
  const segment = (parts[parts.length - 1] || '').trim() || trimmed
  return normalize(segment).replace(/\s+/g, ' ')
}

/** FNV-1a 32 位哈希：为共用宿主进程的窗口标题生成稳定短标识（与前端 inspect- 身份一致）。 */
function stableTitleHash(value) {
  let hash = 0x811c9dc5
  for (let index = 0; index < value.length; index++) {
    hash ^= value.charCodeAt(index)
    hash = Math.imul(hash, 0x01000193) >>> 0
  }
  return hash.toString(16).padStart(8, '0')
}

function expectedSharedHostAppId(processName, identity) {
  const slug = normalize(processName).replace(/\.exe$/i, '').replace(/[^a-z0-9_-]/g, '')
  return `${slug}-${stableTitleHash(identity)}`
}

/** 清单是否属于当前窗口标题对应的共用宿主应用（新清单看 source.windowApp，旧清单按名称保守匹配）。 */
function sharedHostAppMatchesTitle(app, identity) {
  if (!identity) return false
  const saved = normalize(app?.manifest?.source?.windowApp)
  if (saved) return saved === identity
  const name = normalize(app?.manifest?.name)
  if (!name) return false
  return name.includes(identity) || identity.includes(name)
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
  if (typeof env.CUA_WINDOW_CLI_DIR === 'string' && env.CUA_WINDOW_CLI_DIR.trim()) {
    return env.CUA_WINDOW_CLI_DIR.trim()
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

function scriptRisk(_declared, script) {
  const text = String(script || '')
  // 风险只按脚本实际能力推断（不采信模型自报）：模型常把纯点击脚本保守标成 write，
  // 导致本应 navigate 的命令触发无谓审批，并被学习遥测误标为 write（真实 control 样本缺失）。
  // 若 callTool 的工具名不是已知字面量（动态/未知），保守升为 write。
  let dynamicCall = false
  for (const match of text.matchAll(/\.callTool\s*\(\s*([^,)]+)/g)) {
    const literal = /^(['"`])([A-Za-z_]+)\1$/.exec(match[1].trim())
    if (!literal || !SCRIPT_ALLOWED_TOOLS.has(literal[2])) dynamicCall = true
  }
  const hasWrite = /\b(?:type_text|set_value|press_key|hotkey|drag|run_steps|sendChatMessage|sendMessage)\b/.test(text) || dynamicCall
  const hasNavigate = /\b(?:click|double_click|right_click|scroll|move_cursor)\b/.test(text)
  if (hasWrite) return 'write'
  if (hasNavigate) return 'navigate'
  return 'read'
}

/**
 * 保存前静态校验生成脚本调用的 cua-driver 工具名：把 UIA 动作名（如 invoke）误当工具调用时直接拒绝，
 * 避免坏脚本覆盖上一版可用脚本、直到执行时才报「脚本不允许调用工具」。
 */
function assertScriptToolsAllowed(script) {
  const allowed = [...SCRIPT_ALLOWED_TOOLS].join(', ')
  for (const match of String(script || '').matchAll(/\.callTool\s*\(\s*(['"`])([A-Za-z_][\w]*)\1/g)) {
    const tool = match[2]
    if (SCRIPT_ALLOWED_TOOLS.has(tool)) continue
    const hint = tool === 'invoke'
      ? '「invoke」是 UIA 节点动作名，不是 cua-driver 工具；点击按钮/控件请改用 click（element_token）'
      : `未知工具「${tool}」`
    throw new WindowCliError(`脚本调用了不允许的工具：${hint}。可用工具：${allowed}`)
  }
}

/** 聊天窗口「会话列表」Pane 的识别（QQ 等）；只保留会话标题，剥离消息预览避免泄露/触发上游内容检查。 */
const CONVERSATION_PANE = /会话列表|conversation\s*list|chat\s*list/i

function paneNames(tree) {
  return [...new Set(tree.all.filter(node => node.role === 'Pane' && node.name).map(node => node.name))]
}

function requirePane(tree, paneName) {
  const range = findPaneRange(tree, paneName)
  if (range) return range
  const names = paneNames(tree)
  const hint = /^(?:会话列表|消息列表)$/.test(paneName)
    ? '；默认 Pane 名仅适用于 QQ：若当前是其他应用或非聊天窗口，请 inspect 后用 {listPane, messagePane} 显式指定实际 Pane，或确认窗口是否为聊天主窗口'
    : ''
  throw new WindowCliError(`未找到 Pane「${paneName}」${names.length ? `（可用 Pane：${names.join('、')}）` : ''}${hint}`)
}

function escapeTreeName(text) {
  return String(text ?? '').replace(/\\/g, '\\\\').replace(/"/g, '\\"')
}

/**
 * 压缩会话列表：把每个会话行折叠成 `- Text "会话名"`，去掉时间、未读数与消息预览。
 * 输出仍是合法的 UIA 文本行，模型/脚本用 parseTree + paneLines("会话列表") 可继续按名查找。
 */
function compactConversationPane(text) {
  const source = String(text ?? '')
  if (!CONVERSATION_PANE.test(source)) return source
  const lines = source.split(/\r?\n/)
  const paneIndex = lines.findIndex(line => {
    const match = /^\s*-\s+(?:\[\d+\]\s+)?Pane\s+"([^"]+)"/.exec(line)
    return Boolean(match && CONVERSATION_PANE.test(match[1]))
  })
  if (paneIndex < 0) return source
  const paneIndent = (lines[paneIndex].match(/^\s*/) || [''])[0].length
  let end = lines.length
  for (let i = paneIndex + 1; i < lines.length; i++) {
    if (!lines[i].trim()) continue
    const lineIndent = (lines[i].match(/^\s*/) || [''])[0].length
    if (lineIndent <= paneIndent) {
      end = i
      break
    }
  }
  const blockTree = parseTree(lines.slice(paneIndex, end).join('\n'))
  const paneNode = blockTree.all.find(node => node.role === 'Pane' && CONVERSATION_PANE.test(node.name))
  if (!paneNode) return source
  const nodes = blockTree.all.slice(blockTree.all.indexOf(paneNode) + 1)
  if (!nodes.length) return source
  const indents = [...new Set(nodes.map(node => node.indent))].sort((a, b) => a - b)
  let rowIndent = indents[0]
  if (nodes.filter(node => node.indent === rowIndent).length === 1 && indents.length > 1) rowIndent = indents[1]
  const titles = []
  let current = []
  const flush = () => {
    if (!current.length) return
    const firstText = current.find(node => node.role === 'Text' && node.name.trim())
    if (firstText) titles.push(firstText.name.trim())
    current = []
  }
  for (const node of nodes) {
    if (node.indent === rowIndent) {
      flush()
      current.push(node)
    } else if (node.indent > rowIndent) {
      current.push(node)
    } else {
      flush()
    }
  }
  flush()
  if (!titles.length) return source
  const childIndent = ' '.repeat(paneIndent + 2)
  const summary = titles.map(title => `${childIndent}- Text "${escapeTreeName(title)}"`)
  return [...lines.slice(0, paneIndex + 1), ...summary, ...lines.slice(end)].join('\n')
}

/** 脚本结果里出现原始 UIA 树时拒绝返回（会带出无关内容并触发上游内容检查 400）。 */
const RAW_TREE_LINE = /^\s*-\s+(?:\[\d+\]\s+)?[A-Za-z][\w-]*\s+"/
function guardScriptOutput(text) {
  const value = String(text ?? '')
  if (!value.trim()) {
    throw new WindowCliError('脚本返回空结果：只读/导航命令必须返回目标内容的紧凑文本（例如 ctx.paneMessages(...)），不能返回空字符串。')
  }
  if (/\[object [A-Za-z]+\]/.test(value)) {
    throw new WindowCliError(
      '脚本输出包含对象字符串（如 [object Object]）：ctx.openConversation / ctx.clickText 返回的是对象，不能直接拼接或 String(...)。'
      + '请先 await 打开会话，再用 ctx.paneMessages("消息列表", {limit}) 或 ctx.paneLines(...) 取文本返回。',
    )
  }
  const lines = value.split(/\r?\n/)
  if (lines.length >= 6 && lines.filter(line => RAW_TREE_LINE.test(line)).length >= 5) {
    throw new WindowCliError(
      '脚本输出包含原始 UIA 树（会泄露无关内容并触发上游内容检查 400）。'
      + '请只返回目标会话/控件的紧凑文本，例如用 ctx.paneMessages("消息列表", {limit}) 或 ctx.paneLines("列表", {limit}) 取尾部后再返回。',
    )
  }
  return value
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
        const scripts = new Map()
        const loadScriptFile = relFile => {
          const key = String(relFile || '').trim().replace(/\\/g, '/')
          if (!key) return null
          if (scripts.has(key)) return scripts.get(key)
          const scriptPath = path.resolve(dir, key)
          if (!fs.existsSync(scriptPath)) throw new Error(`script 文件不存在：${scriptPath}`)
          const loaded = loadScriptModule(scriptPath)
          scripts.set(key, loaded)
          return loaded
        }
        let scriptModule = null
        if (typeof manifest.script === 'string' && manifest.script.trim()) {
          scriptModule = loadScriptFile(manifest.script)
        }
        // 同一 id 的用户/生成清单覆盖内置清单：命令按名字合并（同名的脚本命令覆盖内置），
        // 内置 helper 与生成 script 并存；旧命令可通过 scriptFile 指向 history/ 中保留的旧脚本。
        const base = apps.get(id)
        const commands = new Map(base ? [...base.commands] : [])
        for (const command of manifest.commands) commands.set(command.name, command)
        const implemented = new Map()
        for (const [name, command] of commands) {
          const handler = command.handler || command.name
          const hasSteps = Array.isArray(command.steps) && command.steps.length > 0
          let moduleForCommand = scriptModule
          if (typeof command.scriptFile === 'string' && command.scriptFile.trim()) {
            try {
              moduleForCommand = loadScriptFile(command.scriptFile)
            } catch (error) {
              warnings.push(`${file}: 命令 ${name} 的脚本加载失败：${error.message}`)
              moduleForCommand = null
            }
          }
          const hasScript = Boolean(moduleForCommand && typeof moduleForCommand[handler] === 'function')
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
          scripts,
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

function matchWindowApp(apps, windowAppName, windowTitle) {
  const name = normalize(windowAppName)
  const bare = name.replace(/\.exe$/i, '')
  if (isSharedHostProcess(name)) {
    const identity = windowTitleIdentity(windowTitle)
    if (!identity) return null
    const expectedId = expectedSharedHostAppId(name, identity)
    const sameHost = app => app.processes.some(proc => proc === name || proc.replace(/\.exe$/i, '') === bare)
    // 标题哈希精确 id 优先，旧版遗留 id（如 calculator-display）仅作兼容回退。
    for (const app of apps.values()) {
      if (sameHost(app) && app.id === expectedId) return app
    }
    for (const app of apps.values()) {
      if (sameHost(app) && sharedHostAppMatchesTitle(app, identity)) return app
    }
    return null
  }
  for (const app of apps.values()) {
    if (app.processes.some(proc => proc === name || proc.replace(/\.exe$/i, '') === bare)) return app
  }
  return null
}

/** 脚本调用统计（DSH_HOME/window-cli/apps/<id>/stats.json）：给前端/自进化判断命中与失败。 */
function readStats(dir) {
  try {
    const file = path.join(dir, 'stats.json')
    if (!fs.existsSync(file)) return null
    const parsed = JSON.parse(fs.readFileSync(file, 'utf8'))
    if (!parsed || typeof parsed !== 'object') return null
    return {
      version: Number(parsed.version) || 0,
      calls: Number(parsed.calls) || 0,
      ok: Number(parsed.ok) || 0,
      fails: Number(parsed.fails) || 0,
      ...(typeof parsed.lastCommand === 'string' ? { lastCommand: parsed.lastCommand } : {}),
      ...(typeof parsed.lastError === 'string' ? { lastError: parsed.lastError } : {}),
      ...(Number(parsed.lastAt) ? { lastAt: Number(parsed.lastAt) } : {}),
    }
  } catch {
    return null
  }
}

function writeStats(dir, stats) {
  try {
    fs.mkdirSync(dir, { recursive: true })
    fs.writeFileSync(path.join(dir, 'stats.json'), JSON.stringify(stats, null, 2))
  } catch {
    // 统计只用于展示/自进化参考，写失败不影响命令执行。
  }
}

function recordScriptStats(app, commandName, ok, errorMessage) {
  // 保存前自测（pendingSave）不写盘，避免未通过自测的草稿留下目录/统计。
  if (!app?.dir || app.pendingSave === true) return
  if (!fs.existsSync(app.dir)) return
  const stats = readStats(app.dir) ?? { version: 0, calls: 0, ok: 0, fails: 0 }
  stats.calls += 1
  if (ok) {
    stats.ok += 1
    delete stats.lastError
  } else {
    stats.fails += 1
    if (errorMessage) stats.lastError = clip(errorMessage, 200)
  }
  stats.lastCommand = commandName
  stats.lastAt = Date.now()
  stats.version = Number(app.manifest?.source?.version) || stats.version || 0
  writeStats(app.dir, stats)
}

function createWindowCli({ baseDir, callUpstream, env = process.env, authorize }) {
  const { apps, warnings } = loadApps(baseDir, env)
  for (const warning of warnings) process.stderr.write(`cua-rsi window-cli: ${warning}\n`)
  // 目标窗口 → 应用缓存：模型调用 window_cli 通常只传 pid/window_id，缓存后不再每次先 list_windows 反查进程。
  const targetAppCache = new Map()
  const targetKey = (pid, windowId) => `${pid}|${windowId}`
  // 代理进程启动时只读一次清单；远端/其它会话随后保存的新脚本（如 clear-document）对已启动进程、
  // 尤其是复用预热会话的本地小模型不可见（实测报「没有命令 clear-document」）。未命中时按磁盘重载一次。
  const refreshApps = () => {
    const loaded = loadApps(baseDir, env)
    for (const warning of loaded.warnings) process.stderr.write(`cua-rsi window-cli: ${warning}\n`)
    apps.clear()
    for (const [id, app] of loaded.apps) apps.set(id, app)
    return apps
  }

  const appListText = () => [...apps.values()]
    .map(app => `${app.id} (${app.manifest.name || app.id})`)
    .join('；') || '无'

  function describeTool() {
    const lines = [
      'Run a registered per-window CLI command (script or macro over the target window UIA tree: read + locate + act + verify in one call).',
      'STRICT STEP BUDGET: (1) if a registered command fits the user task (read or write), call it directly and finish — do NOT inspect first and do NOT save a duplicate script; (2) if no command fits, do at most 1-2 focused inspect calls (with query or pane) then immediately write ONE complete script; (3) never call ctx helper names (paneMessages/parseTree/clickText/openConversation/sendChatMessage/readTree/get_window_state/list_windows) as window_cli commands — they are only ctx methods inside scripts; (4) after saving, call the new command once (or finish with quoted output).',
      'WINDOW TYPE / PANE CHECK: default conversation panes "会话列表"/"消息列表" are QQ-only. For other apps (WeChat etc.) inspect the actual panes and pass {listPane, messagePane} explicitly to ctx.openConversation/ctx.sendChatMessage; if the window has no conversation list/input area (e.g. a WeChat article or embedded-browser window), do NOT save or run a chat script — stop and report that the target window is not the chat main window.',
      'Args: { command, args?, pid?, window_id?, app? }. pid/window_id identify the target window; app (manifest id or process name) is auto-detected from pid when omitted.',
      'Built-in command for any window: inspect (args: query? OR pane?, max_elements=800, max_depth=30) returns a focused slice of the window UIA text tree (read-only, no screenshot); pass query to match rows or pane:"PaneName" for that pane subtree (conversation-list panes are compacted to titles only). Bare inspect without query/pane is rejected. Do not probe with many different query words.',
      'Raw cua-driver tools are NOT exposed directly; all desktop actions go through window_cli commands. read/navigate commands are auto-approved; write commands need user approval.',
    ]
    if (apps.size) {
      lines.push('Registered:')
      for (const app of apps.values()) {
        const commands = [...app.commands.values()]
          .map(command => `${command.name}(${command.args?.map(arg => `${arg.name}${arg.required ? '*' : (arg.default !== undefined ? `=${arg.default}` : '?')}`).join(',') || ''})=${command.risk}`)
          .join(' | ')
        const version = Number(app.manifest?.source?.version) || 0
        const tag = version ? ` v${version}${app.manifest?.source?.verified ? ' 已自测' : ''}` : ''
        lines.push(`- ${app.id}${tag} [${app.processes.join(',')}]: ${commands}`)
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

  async function resolveAppAndTarget(params, refreshed = false) {
    const reloadOnce = () => {
      if (refreshed) return false
      refreshApps()
      return true
    }
    const command = typeof params.command === 'string' ? params.command.trim() : ''
    if (!command) throw new WindowCliError(`缺少 command 参数（已注册应用：${appListText()}）`)
    let app = null
    if (typeof params.app === 'string' && params.app.trim()) {
      app = [...apps.values()].find(item => appMatchesKey(item, params.app)) || null
      if (!app) {
        if (reloadOnce()) return resolveAppAndTarget(params, true)
        throw new WindowCliError(`未注册窗口 CLI 应用「${params.app}」（已注册：${appListText()}）`)
      }
    }
    let pid = Number(params.pid) || 0
    let windowId = Number(params.window_id) || 0

    // 缺 app 时：先查同一 pid/window 的应用缓存；未命中再按 pid 查窗口进程并匹配清单。
    if (!app && pid > 0 && windowId > 0) {
      const cachedId = targetAppCache.get(targetKey(pid, windowId))
      if (cachedId && apps.has(cachedId)) app = apps.get(cachedId)
    }
    if (!app && pid > 0) {
      const listText = await upstreamText('list_windows', { pid })
      const windows = parseWindowLines(listText)
      const hit = windows.find(item => item.pid === pid && (windowId <= 0 || item.windowId === windowId)) || windows[0]
      if (hit) {
        app = matchWindowApp(apps, hit.app, hit.title)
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
      if (reloadOnce()) return resolveAppAndTarget(params, true)
      throw new WindowCliError(`无法识别目标窗口对应的窗口 CLI 应用（已注册：${appListText()}；请提供已注册窗口的 pid/window_id 或 app）`)
    }
    if (pid <= 0 || windowId <= 0) {
      const resolved = await resolveTarget(app, { pid, window_id: windowId })
      pid = resolved.pid
      windowId = resolved.windowId
    }
    if (app.processes.some(isSharedHostProcess) && pid > 0 && windowId > 0) {
      const listText = await upstreamText('list_windows', { pid })
      const hit = parseWindowLines(listText).find(item => item.pid === pid && item.windowId === windowId)
      if (hit && !sharedHostAppMatchesTitle(app, windowTitleIdentity(hit.title))) {
        throw new WindowCliError(`应用 ${app.id} 不属于当前窗口「${hit.title || '未知'}」：共用宿主进程需按窗口标题使用对应的窗口 CLI 应用`)
      }
    }
    if (pid > 0 && windowId > 0) targetAppCache.set(targetKey(pid, windowId), app.id)
    const commandSpec = app.commands.get(command)
    if (!commandSpec) {
      if (reloadOnce()) return resolveAppAndTarget(params, true)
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
    assertScriptToolsAllowed(script)
    const listText = await upstreamText('list_windows', { pid })
    const windows = parseWindowLines(listText)
    const windowHit = windows.find(item => item.pid === pid && item.windowId === windowId)
      || windows.find(item => item.pid === pid)
    const processName = windowHit ? normalize(windowHit.app) : ''
    const sharedHost = isSharedHostProcess(processName)
    const windowApp = sharedHost ? windowTitleIdentity(windowHit?.title) : ''
    const requestedId = typeof request.id === 'string' && /^[a-z0-9][a-z0-9_-]{0,39}$/i.test(request.id.trim())
      ? request.id.trim().toLowerCase()
      : ''
    const processId = processName ? processName.replace(/\.exe$/i, '').replace(/[^a-z0-9_-]/g, '') : ''
    // 保存前按磁盘刷新清单：避免长驻代理沿用旧 base 丢失其它会话刚保存的命令/版本号。
    refreshApps()
    let base = null
    let id = ''
    if (sharedHost) {
      // 共用宿主（ApplicationFrameHost）不能按进程复用旧脚本：按窗口标题隔离到独立 app id，
      // 忽略模型从旧注册表里误带的其它 UWP 应用 id，避免把设置脚本写进计算器脚本。
      // 必须固定落到 expectedId（applicationframehost-<hash>），不能沿用 calculator-display
      // 这类旧版遗留 id，否则前端按标题哈希找不到脚本、无法登记教师卡/按命令审批。
      if (!windowApp) throw new WindowCliError('共用宿主窗口缺少标题，无法隔离窗口 CLI 应用（请提供 pid/window_id 对应的窗口标题）')
      const expectedId = expectedSharedHostAppId(processName, windowApp)
      base = [...apps.values()].find(item => item.id === expectedId) || null
      id = expectedId
    } else {
      // 同一窗口进程只保留一个 CLI 应用：优先复用按进程匹配到的已有应用 id，
      // 避免多个应用匹配同一进程导致后续调用/任务书指向旧脚本。
      const processApp = processName ? matchWindowApp(apps, processName) : null
      base = processApp || (requestedId ? [...apps.values()].find(item => item.id === requestedId) || null : null)
      id = processApp?.id || requestedId || processId
    }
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
      const signature = args
        .map(item => (item.required ? `<${item.name}>` : (item.default !== undefined ? `[${item.name}=${item.default}]` : `[${item.name}]`)))
        .join(' ')
      const canonicalUsage = signature ? `${name} ${signature}` : name
      const rawUsage = typeof rawCommand.usage === 'string' ? rawCommand.usage.trim() : ''
      const usage = (signature
        ? canonicalUsage
        : (rawUsage.toLowerCase().startsWith(name.toLowerCase()) ? rawUsage : canonicalUsage)).slice(0, 120)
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
    const dir = path.join(windowCliDataDir(env), 'apps', id)
    let prevVersion = Number(base?.manifest?.source?.version) || 0
    try {
      const prevManifestPath = path.join(dir, 'manifest.json')
      if (fs.existsSync(prevManifestPath)) {
        const prevManifest = JSON.parse(fs.readFileSync(prevManifestPath, 'utf8'))
        prevVersion = Math.max(prevVersion, Number(prevManifest?.source?.version) || 0)
      }
    } catch {
      // 旧清单损坏时按 0 计，新版本覆盖。
    }
    const version = prevVersion + 1
    // 自动进化不丢旧命令：旧脚本里未被本次同名覆盖的命令自动保留，指向 history/ 中备份的上一版脚本；
    // 内置声明式命令（steps）继续保留。
    const newNames = new Set(manifestCommands.map(command => command.name))
    const preservedCommands = []
    const historyScriptFile = prevVersion > 0 ? `history/v${prevVersion}.cjs` : ''
    if (base) {
      for (const [name, command] of base.commands) {
        if (newNames.has(name)) continue
        if (Array.isArray(command.steps) && command.steps.length > 0) {
          preservedCommands.push(command)
          continue
        }
        const existingScriptFile = typeof command.scriptFile === 'string' && command.scriptFile.trim()
          ? command.scriptFile.trim().replace(/\\/g, '/')
          : ''
        const commandModule = existingScriptFile
          ? (base.scripts instanceof Map ? base.scripts.get(existingScriptFile) : null)
          : base.script
        if (!commandModule) continue
        const handlerName = command.handler || name
        if (typeof commandModule[handlerName] !== 'function') continue
        const preservedFile = existingScriptFile || historyScriptFile
        if (!preservedFile) continue
        preservedCommands.push({ ...command, scriptFile: preservedFile })
      }
    }
    const savedCommands = [...preservedCommands, ...manifestCommands]
    const mergedCommands = new Map(preservedCommands.map(command => [command.name, command]))
    for (const command of manifestCommands) mergedCommands.set(command.name, command)
    const candidateScripts = new Map(base?.scripts instanceof Map ? base.scripts : [])
    candidateScripts.set('script.cjs', scriptModule)
    if (historyScriptFile && base?.script) candidateScripts.set(historyScriptFile, base.script)
    const candidate = {
      id,
      dir,
      manifest: {
        ...(base?.manifest ?? {}),
        id,
        name: appName,
        match: { process: processes, ...(windowClasses.length ? { windowClass: windowClasses } : {}) },
        script: 'script.cjs',
        commands: savedCommands,
      },
      processes,
      commands: mergedCommands,
      helper: { ...(base?.helper ?? {}) },
      script: scriptModule,
      scripts: candidateScripts,
      pendingSave: true,
    }
    // 保存契约：脚本含只读/导航命令时必须带 run 立即自测；未通过自测不落盘并保留上一版可用脚本。
    // 仅含写命令的脚本无法自动自测（会真实修改界面）：保存为未自测版本，调用时由审批拦截确认。
    let rawRun = request.run
    if (typeof rawRun === 'string') {
      try {
        rawRun = rawRun.trim() ? JSON.parse(rawRun) : null
      } catch {
        rawRun = null
      }
    }
    const runRequest = rawRun && typeof rawRun === 'object' && !Array.isArray(rawRun) ? rawRun : null
    const runCommandName = typeof runRequest?.command === 'string' ? runRequest.command.trim() : ''
    let runSpec = runCommandName ? manifestCommands.find(command => command.name === runCommandName) : null
    const autoTestable = manifestCommands.find(command => command.risk !== 'write')
    if (runCommandName && !runSpec) {
      // 仅优化/新增写命令时，允许把 run 指向旧版保留的只读/导航命令做「脚本加载 + 窗口连接」冒烟自测；
      // 本次仍有新的只读/导航命令时必须测新命令，避免绕过自测契约。
      const preserved = !autoTestable ? mergedCommands.get(runCommandName) : null
      if (preserved && preserved.risk !== 'write') runSpec = preserved
      else {
        throw new WindowCliError(`run.command「${runCommandName}」不在本次保存的命令中（可用：${manifestCommands.map(command => command.name).join('、')}）`)
      }
    }
    let skippedWriteRun = false
    if (runSpec && runSpec.risk === 'write') {
      if (autoTestable) {
        throw new WindowCliError(`run 指向写命令 ${runSpec.name}，不能自动自测（会真实修改界面）。请改用只读/导航命令自测（如 ${autoTestable.name}），或省略 run（脚本含只读命令时仍需自测）。`)
      }
      // 只有写命令：忽略 run，不执行自测，保存后由用户审批确认再执行。
      runSpec = null
      skippedWriteRun = true
    }
    if (!runRequest && autoTestable) {
      throw new WindowCliError(`保存脚本必须带 run:{command,args} 立即执行自测（未通过自测的脚本不会保存）。请传 run:{command:"${autoTestable.name}",args:{...}}`)
    }
    const previousApp = apps.get(id)
    apps.set(id, candidate)
    let runResult = null
    let lastRun = null
    try {
      if (runSpec) {
        const startedAt = Date.now()
        runResult = await run({ command: runSpec.name, args: runRequest?.args, pid, window_id: windowId })
        lastRun = { command: runSpec.name, at: Date.now(), ms: Date.now() - startedAt }
      }
    } catch (error) {
      if (previousApp) apps.set(id, previousApp)
      else apps.delete(id)
      const keepNote = previousApp ? `已保留上一版可用脚本（v${prevVersion}）` : '未保存脚本'
      throw new WindowCliError(`自测失败，${keepNote}：${error instanceof Error ? error.message : String(error)}`)
    }
    const manifest = {
      id,
      name: appName,
      match: { process: processes, ...(windowClasses.length ? { windowClass: windowClasses } : {}) },
      script: 'script.cjs',
      source: {
        kind: 'remote-script',
        version,
        generatedAt: Date.now(),
        verified: Boolean(runSpec),
        ...(windowApp ? { windowApp } : {}),
        ...(typeof request.instruction === 'string' && request.instruction.trim()
          ? { task: request.instruction.trim().replace(/\s+/g, ' ').slice(0, 120) }
          : {}),
        ...(lastRun ? { lastRunAt: lastRun.at, lastCommand: lastRun.command, lastRunMs: lastRun.ms } : {}),
      },
      commands: savedCommands,
    }
    // 自测通过后才写盘：先把上一版备份到 history/，再先脚本后清单写入（读侧始终一致）。
    try {
      fs.mkdirSync(dir, { recursive: true })
      if (prevVersion > 0) {
        const historyDir = path.join(dir, 'history')
        fs.mkdirSync(historyDir, { recursive: true })
        for (const [fileName, ext] of [['script.cjs', 'cjs'], ['manifest.json', 'json']]) {
          const sourceFile = path.join(dir, fileName)
          if (!fs.existsSync(sourceFile)) continue
          const target = path.join(historyDir, `v${prevVersion}.${ext}`)
          if (!fs.existsSync(target)) fs.copyFileSync(sourceFile, target)
        }
      }
      fs.writeFileSync(path.join(dir, 'script.cjs'), script)
      fs.writeFileSync(path.join(dir, 'manifest.json'), JSON.stringify(manifest, null, 2))
    } catch (error) {
      if (previousApp) apps.set(id, previousApp)
      else apps.delete(id)
      throw new WindowCliError(`保存窗口 CLI 脚本失败：${error?.message || String(error)}`)
    }
    delete candidate.pendingSave
    candidate.manifest = { ...(base?.manifest ?? {}), ...manifest }
    if (pid > 0 && windowId > 0) targetAppCache.set(targetKey(pid, windowId), id)
    const prevStats = readStats(dir)
    const stats = {
      version,
      calls: (prevStats?.calls ?? 0) + (runSpec ? 1 : 0),
      ok: (prevStats?.ok ?? 0) + (runSpec ? 1 : 0),
      fails: prevStats?.fails ?? 0,
      ...(runSpec ? { lastCommand: runSpec.name, lastAt: Date.now() } : {}),
    }
    writeStats(dir, stats)
    const verifiedText = runSpec
      ? `v${version}，已通过自测命令 ${runSpec.name}，可被后续会话和本地小模型直接复用`
      : `v${version}，仅含写命令未自动自测（调用时仍需用户确认${skippedWriteRun ? '，已忽略写命令的 run' : ''}）`
    const preservedNote = preservedCommands.length
      ? `\n已保留旧命令：${preservedCommands.map(command => command.name).join('、')}`
      : ''
    const savedText = `已保存窗口 CLI 脚本：${id}（${verifiedText}；目录 ${dir}）\n注册命令：${savedCommands.map(command => `${command.usage}（${command.risk}）`).join(' / ')}${preservedNote}`
    if (runResult) {
      return { text: capResult(`自测通过（${runResult.command}）结果：\n${runResult.text}\n\n${savedText}`), app: id, command: runResult.command }
    }
    return { text: savedText, app: id, command: 'save-script' }
  }

  // 解析模板标记里内嵌的 args JSON：兼容 1.7B 把引号二次转义（{\"query\":\"Tab\"}）的变体。
  function parseInlineArgsObject(value) {
    for (const candidate of [value, value.replace(/\\"/g, '"')]) {
      try {
        const parsed = JSON.parse(candidate)
        if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) return parsed
      } catch {
        // 尝试下一种候选形式。
      }
    }
    return undefined
  }

  // 本地小模型偶发把原生工具调用模板标记混进 command（实测 `inspect<arg_key>query</arg_key><arg_value>显示`
  // 与 `inspect<arg_key>args</arg_key><arg_value>{"query":...}</arg_value>`，偶发缺 `</arg_value>` 收尾或引号二次转义）：还原成纯命令名与合并后的 args，
  // 保证审批通过后引擎能真正执行修复后的调用，而不是报「没有命令」后整轮回退远端。
  function repairToolSyntaxParams(rawParams) {
    const raw = rawParams && typeof rawParams === 'object' ? rawParams : {}
    if (typeof raw.command !== 'string' || !raw.command.includes('<')) return raw
    const pure = raw.command.split('<', 1)[0].trim()
    if (!pure) return raw
    let args = raw.args && typeof raw.args === 'object' && !Array.isArray(raw.args) ? { ...raw.args } : {}
    if (typeof raw.args === 'string') {
      try {
        const parsed = JSON.parse(raw.args)
        if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) args = parsed
      } catch {
        // 非 JSON 参数字符串忽略，按空对象处理。
      }
    }
    for (const match of raw.command.matchAll(/<arg_key>\s*([\s\S]*?)\s*<\/arg_key>\s*<arg_value>([\s\S]*?)(?:<\/arg_value>|$)/gi)) {
      const key = match[1].trim()
      const value = match[2].trim()
      if (!key) continue
      const lower = key.toLowerCase()
      if (lower === 'args' || lower === 'arguments') {
        const parsed = parseInlineArgsObject(value)
        if (parsed) args = { ...parsed, ...args }
      } else if (!(key in args)) {
        args[key] = value
      }
    }
    return { ...raw, command: pure, args }
  }

  async function run(params) {
    const request = repairToolSyntaxParams(params)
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
        const range = requirePane(tree, args.pane.trim())
        const lines = [tree.all[range.start].line, ...range.nodes.map(node => node.line)]
        const out = compactConversationPane(lines.join('\n'))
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
      return { text: capResult(compactConversationPane(text), 3000), app: 'inspect', command: 'inspect' }
    }
    const { app, commandSpec, pid, windowId } = await resolveAppAndTarget(request)
    const args = coerceArgs(commandSpec, request.args)
    // 宿主审批钩子：命令解析完成后、执行任何动作之前调用；抛错即拒绝执行（写命令风险评估见 commandSpec.risk）。
    if (typeof authorize === 'function') {
      await authorize({
        app: app.id,
        command: commandSpec.name,
        risk: commandSpec.risk,
        args,
        pid,
        window_id: windowId,
      })
    }
    const vars = { ...args }
    const target = { pid, window_id: windowId }
    // 同一次命令调用内的窗口快照缓存：openConversation 读到的快照可被随后的 paneMessages 直接复用，
    // 任何动作（点击/输入等）都会立即失效，避免拿过期界面做判断。
    let snapshotCache = null
    let restoreTried = false
    const helperCallTool = async (name, callArgs) => {
      snapshotCache = null
      const payload = callArgs && typeof callArgs === 'object' ? { ...callArgs } : {}
      if (payload.pid == null) payload.pid = target.pid
      if (payload.window_id == null) payload.window_id = target.window_id
      let result = await upstreamText(name, payload)
      // 最小化/离屏窗口的 UIA 树只有 Window/Pane 两行（elements=0）：自动恢复一次再读，
      // 否则生成的脚本（如记事本写入）会误报「未找到可编辑的 Document」。
      if (name === 'get_window_state' && !restoreTried) {
        const raw = typeof result === 'string' ? result : String(result ?? '')
        const rows = parseTree(raw).all
        const blankWindow = /\belements=0\b/.test(raw)
          || (rows.length > 0 && rows.length <= 2 && rows.every(row => /^(?:Window|Pane)$/i.test(row.role)))
        if (blankWindow) {
          restoreTried = true
          try {
            await upstreamText('bring_to_front', { pid: target.pid, window_id: target.window_id })
            await sleep(180)
            result = await upstreamText(name, payload)
          } catch {
            // 恢复失败则返回原始空树，由脚本给出明确错误。
          }
        }
      }
      return result
    }
    const readWindowTree = async options => {
      const opts = options && typeof options === 'object' && !Array.isArray(options) ? options : {}
      const targeted = typeof opts.query === 'string' || typeof opts.since === 'string' || opts.full_output === true
      const maxElements = Math.max(1, Math.min(3000, Math.trunc(Number(opts.max_elements) || 1600)))
      const maxDepth = Math.max(1, Math.min(60, Math.trunc(Number(opts.max_depth) || 34)))
      if (opts.fresh !== true && !targeted && snapshotCache && Date.now() - snapshotCache.at <= 1200 &&
          (!snapshotCache.tree.partial || (snapshotCache.maxElements >= maxElements && snapshotCache.maxDepth >= maxDepth))) {
        return snapshotCache
      }
      const payload = {
        pid: target.pid,
        window_id: target.window_id,
        include_screenshot: false,
        max_elements: maxElements,
        max_depth: maxDepth,
      }
      if (typeof opts.query === 'string' && opts.query.trim()) payload.query = opts.query.trim()
      if (typeof opts.since === 'string' && opts.since.trim()) payload.since = opts.since.trim()
      if (opts.full_output === true) payload.full_output = true
      const raw = await helperCallTool('get_window_state', payload)
      const tree = parseTree(raw)
      // 最小化/离屏窗口的 UIA 树只有 Window/Pane 两行（elements=0）：自动恢复一次窗口再读，
      // 否则脚本会以为找不到会话/消息列表（无需用户手动把窗口拉出来）。
      if (!restoreTried && !targeted && tree.all.length <= 2) {
        restoreTried = true
        try {
          await helperCallTool('bring_to_front', { pid: target.pid, window_id: target.window_id })
          await sleep(160)
          return readWindowTree({ ...opts, fresh: true })
        } catch {
          // 恢复失败则按原空树返回，由上层给出明确错误。
        }
      }
      snapshotCache = { raw, tree, at: Date.now(), maxElements, maxDepth }
      return snapshotCache
    }
    // readTree 暴露给脚本/模型的结果仍折叠会话预览；clickText/paneMessages 用未折叠的原始树保留可点击容器。
    const readTreeSanitized = async options => compactConversationPane((await readWindowTree(options)).raw)
    const clampLimit = (value, fallback, max) => {
      const num = Math.trunc(Number(value))
      if (!Number.isFinite(num) || num <= 0) return fallback
      return Math.min(num, max)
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
      /**
       * 本地视觉 JEV 定位：抓当前窗口截图 → visual_jev_runtime（记忆+OCR+SigLIP2+几何融合头）→
       * 返回 {selected,bbox,bbox_px,center_px,confidence,needs_teacher,candidates,...}。
       * 仅只读分析，可直接用于 UIA 树缺失/自绘控件的脚本；需要点击时配合 ctx.callTool('click',{x:center_px[0],y:center_px[1]})。
       */
      visualGround: async options => {
        const opts = options && typeof options === 'object' ? options : {}
        const instruction = String(opts.instruction || '').trim()
        const targetText = opts.target_text != null ? String(opts.target_text).trim() : ''
        if (!instruction && !targetText) throw new WindowCliError('visualGround 需要 instruction 或 target_text')
        const shot = await callUpstream('get_window_state', {
          pid: target.pid,
          window_id: target.window_id,
          include_screenshot: true,
          max_elements: 30,
          max_depth: 4,
        })
        if (shot && shot.isError) throw new WindowCliError(`visualGround 截图失败：${clip(shot.text || '无详情', 240)}`)
        const content = Array.isArray(shot && shot.content) ? shot.content : []
        const image = content.find(item => item && item.type === 'image' && typeof item.data === 'string')
        if (!image) throw new WindowCliError('visualGround 截图失败：get_window_state 未返回 image')
        const visual = require('../lib/visual.cjs')
        const res = await visual.visualGround({
          image_base64: image.data,
          instruction: instruction || targetText,
          target_text: opts.target_text,
          candidates: opts.candidates,
          threshold: opts.threshold,
          max_candidates: opts.max_candidates,
        }, { env })
        if (!res || res.ok === false) throw new WindowCliError(`visualGround 失败：${res && res.error ? res.error : '无返回'}`)
        return res
      },
      sleep: ms => sleep(Math.max(0, Math.min(Number(ms) || 0, 3000))),
      readTree: readTreeSanitized,
      /** 取 Pane 内全部文本行（保留原顺序），默认返回最后 20 行；skip 可为 RegExp 或正则字符串。 */
      paneLines: async (paneName, options) => {
        const name = String(paneName ?? '').trim()
        if (!name) throw new WindowCliError('paneLines 需要 paneName')
        const opts = options && typeof options === 'object' && !Array.isArray(options) ? options : {}
        const tree = (await readWindowTree({ max_elements: opts.max_elements, max_depth: opts.max_depth, fresh: opts.fresh === true })).tree
        const range = requirePane(tree, name)
        let lines = range.nodes.filter(node => node.role === 'Text' && node.name.trim()).map(node => node.name.trim())
        const skip = opts.skip
        if (skip && typeof skip.test === 'function') lines = lines.filter(line => !skip.test(line))
        else if (typeof skip === 'string' && skip.trim()) {
          const pattern = new RegExp(skip.trim())
          lines = lines.filter(line => !pattern.test(line))
        }
        lines = lines.slice(-clampLimit(opts.limit, 20, 60))
        if (!lines.length) throw new WindowCliError(`Pane「${name}」没有可返回的文本行`)
        return lines.join('\n')
      },
      /**
       * 取聊天/消息类 Pane 的最新消息正文：按行缩进切分消息行，只取行内最深文本层的
       * 文本/图片/表情，排除昵称徽章、等级、时间等元数据；能识别发送者时输出 `发送者：正文`。
       * 默认返回最后 10 条；opts.withSender=false 可关闭发送者前缀。
       */
      paneMessages: async (paneName, options) => {
        const name = String(paneName ?? '').trim()
        if (!name) throw new WindowCliError('paneMessages 需要 paneName')
        const opts = options && typeof options === 'object' && !Array.isArray(options) ? options : {}
        const tree = (await readWindowTree({ max_elements: opts.max_elements, max_depth: opts.max_depth, fresh: opts.fresh === true })).tree
        const range = requirePane(tree, name)
        const nodes = range.nodes
        const eligible = nodes.filter(node => (
          (node.role === 'Text' && node.name.trim())
          || node.role === 'Image'
          || (node.role === 'Group' && node.name === '表情')
        ))
        if (!eligible.length) throw new WindowCliError(`Pane「${name}」没有可读的消息内容`)
        const deepest = Math.max(...eligible.map(node => node.indent))
        const contentOf = node => {
          if (node.role === 'Text') return node.name.trim()
          if (node.role === 'Image') return node.name && node.name !== '图片' ? `[图片：${node.name}]` : '[图片]'
          return `[${node.name}]`
        }
        const isMetaLike = text => /^(?:新消息|\d{1,2}:\d{2}(?::\d{2})?|昨天.*|今天.*|前天.*|\d{4}\/\d{1,2}\/\d{1,2}.*|\d{1,2}月\d{1,2}日.*)$/.test(String(text ?? '').trim())
        // 行缩进：Pane 内最浅一层若只有 1~2 个容器节点（滚动容器/尾部占位）则下探到下一层作为行。
        const indents = [...new Set(nodes.map(node => node.indent))].sort((a, b) => a - b)
        const countAt = indent => nodes.filter(node => node.indent === indent).length
        let rowIndent = indents[0]
        if (indents.length > 1 && countAt(rowIndent) <= 2 && countAt(indents[1]) >= 2) rowIndent = indents[1]
        const rows = []
        let current = []
        const flush = () => {
          if (current.length) rows.push(current)
          current = []
        }
        for (const node of nodes) {
          if (node.indent <= rowIndent) {
            flush()
            if (node.indent === rowIndent) current.push(node)
          } else {
            current.push(node)
          }
        }
        flush()
        const withSender = opts.withSender !== false
        const lines = []
        for (const row of rows) {
          const rowEligible = row.filter(node => eligible.includes(node))
          if (!rowEligible.length) continue
          // 每条消息行内：最浅层是时间/等级/昵称等元数据，正文（含卡片嵌套文本）都在更深层；
          // 没有更深层节点时（无元数据的纯文本行）才回退到浅层内容，并过滤时间/分隔符。
          const shallow = Math.min(...rowEligible.map(node => node.indent))
          let contents = rowEligible.filter(node => node.indent > shallow)
          if (!contents.length) {
            contents = rowEligible.filter(node => node.role !== 'Text' || !isMetaLike(node.name))
          }
          if (!contents.length) continue
          const text = contents.map(contentOf).join(' ').trim()
          if (!text) continue
          const senderNode = withSender
            ? row.find(node => node.role === 'Group' && node.name.trim() && node.name.trim() !== '表情')
            : null
          const sender = senderNode ? senderNode.name.trim() : ''
          lines.push(sender ? `${sender}：${text}` : text)
        }
        if (!lines.length) {
          for (const node of eligible.filter(node => node.indent === deepest)) lines.push(contentOf(node))
        }
        const picked = lines.slice(-clampLimit(opts.limit, 10, 40))
        if (!picked.length) throw new WindowCliError(`Pane「${name}」没有可读的消息内容`)
        return picked.join('\n')
      },
      clickText: async (text, options) => {
        const wanted = String(text ?? '').trim()
        if (!wanted) throw new WindowCliError('clickText 需要文本')
        const opts = options && typeof options === 'object' && !Array.isArray(options) ? options : {}
        const norm = value => String(value ?? '').trim().toLowerCase()
        // 语音转写常把字母/词拆开（如「R W K V技术研发群」），匹配时忽略空白差异。
        const compact = value => norm(value).replace(/\s+/g, '')
        const paneName = typeof opts.pane === 'string' ? opts.pane.trim() : ''
        const maxElements = Math.max(1, Math.min(3000, Math.trunc(Number(opts.max_elements) || 1600)))
        const maxDepth = Math.max(1, Math.min(40, Math.trunc(Number(opts.max_depth) || 34)))
        const readTree = (fresh = true) => readWindowTree({ max_elements: maxElements, max_depth: maxDepth, fresh })
        const locate = tree => {
          if (!tree.snapshotId) throw new WindowCliError('clickText 读取窗口状态失败（缺少 snapshot_id）')
          const pane = paneName ? requirePane(tree, paneName) : null
          const pool = pane ? pane.nodes : tree.all
          const textNodes = pool.filter(node => node.role === 'Text' && node.name)
          const exact = textNodes.filter(node => norm(node.name) === norm(wanted))
          const compactExact = textNodes.filter(node => compact(node.name) === compact(wanted))
          const partial = textNodes.filter(node => norm(node.name).includes(norm(wanted))
            || compact(node.name).includes(compact(wanted)))
          const matches = exact.length ? exact : (compactExact.length ? compactExact : partial)
          if (!matches.length) {
            const titles = [...new Set(textNodes.map(node => node.name.trim()).filter(Boolean))]
            const tail = compact(wanted).slice(-2)
            const suggested = tail ? titles.filter(title => compact(title).includes(tail)).slice(0, 8) : []
            const candidates = suggested.length ? suggested : titles.slice(0, 8)
            throw new WindowCliError(`clickText 未找到包含「${wanted}」的文本节点${candidates.length ? `（当前候选：${candidates.join('、')}；指令可能来自语音识别，请用语言理解选最相似的原名作为 chat 重试）` : ''}`)
          }
          if (matches.length > 1 && !exact.length) {
            throw new WindowCliError(`clickText 匹配到多个节点：${matches.slice(0, 8).map(node => node.name).join('、')}`)
          }
          const hit = matches[0]
          const list = pool.includes(hit) ? pool : tree.all
          let clickable = null
          for (let index = list.indexOf(hit) - 1; index >= 0; index--) {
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
          return { hit, token }
        }
        // 已打开的目标会话在列表之外的标题区会以同名 Button 出现；QQ 对已选中会话再点一次会折叠消息面板，
        // 因此检测到已打开就跳过点击，避免把右侧消息列表点没。
        const isAlreadyOpen = tree => {
          if (!paneName) return false
          const pane = findPaneRange(tree, paneName)
          const paneNodes = new Set(pane ? pane.nodes : [])
          return tree.all.some(node => !paneNodes.has(node)
            && node.role === 'Button'
            && node.actions.includes('invoke')
            && (norm(node.name) === norm(wanted) || compact(node.name) === compact(wanted)))
        }
        const expectPane = typeof opts.expectPane === 'string' && opts.expectPane.trim() ? opts.expectPane.trim() : ''
        const ensureOpen = opts.ensureOpen === true
        // 点击后自适应等待：先短等一档读一次快照，目标 Pane 出现、标题已切到目标会话且已有可读消息行才返回，
        // 避免刚切换瞬间拿到「Pane 已存在但消息尚未渲染」的空快照。
        const paneReady = tree => {
          const range = findPaneRange(tree, expectPane)
          if (!range) return false
          if (!ensureOpen) return true
          return isAlreadyOpen(tree) && range.nodes.some(node =>
            (node.role === 'Text' || node.role === 'Image') && node.name.trim())
        }
        const waitForPane = async (paneName, attempts = 4) => {
          let latest = null
          for (let attempt = 0; attempt < attempts; attempt++) {
            await sleep(attempt === 0 ? 160 : 140)
            latest = await readTree(true)
            if (!paneName || paneReady(latest.tree)) return latest
          }
          return latest
        }
        let current = await readTree(true)
        let tree = current.tree
        if (isAlreadyOpen(tree)) {
          const { hit, token } = locate(tree)
          return { ok: true, token, matched: hit.name, snapshot: tree.snapshotId, alreadyOpen: true }
        }
        // 窗口最小化时 cua-driver 拒绝点击：先恢复窗口、重新读快照定位再点一次。
        const clickLocated = async baseTree => {
          let loc = locate(baseTree)
          try {
            return { hit: loc.hit, token: loc.token, result: await helperCallTool('click', { element_token: loc.token }) }
          } catch (error) {
            if (!/minimized/i.test(String(error?.message || error))) throw error
            await upstreamText('bring_to_front', { pid: target.pid, window_id: target.window_id })
            await sleep(320)
            current = await readTree(true)
            loc = locate(current.tree)
            return { hit: loc.hit, token: loc.token, result: await helperCallTool('click', { element_token: loc.token }) }
          }
        }
        let clicked = await clickLocated(tree)
        let hit = clicked.hit
        let token = clicked.token
        let clickResult = clicked.result
        if (expectPane) {
          current = await waitForPane(expectPane)
          if (!paneReady(current.tree)) {
            // 点击未生效时按最新快照再点一次；已验证打开就立刻返回，不再重复点击。
            tree = current.tree
            if (isAlreadyOpen(tree) && findPaneRange(tree, expectPane)) {
              const again = locate(tree)
              return { ok: true, token: again.token, matched: again.hit.name, snapshot: tree.snapshotId, alreadyOpen: true }
            }
            // 首次点击后界面迟迟没切换：再置前一次并重新取快照，避免窗口刚最小化恢复时点击落空。
            await upstreamText('bring_to_front', { pid: target.pid, window_id: target.window_id }).catch(() => {})
            await sleep(160)
            current = await readTree(true)
            tree = current.tree
            clicked = await clickLocated(tree)
            hit = clicked.hit
            token = clicked.token
            clickResult = clicked.result
            current = await waitForPane(expectPane)
            if (!paneReady(current.tree)) {
              throw new WindowCliError(`clickText 点击「${hit.name}」后未出现 Pane「${expectPane}」`)
            }
          }
        } else {
          await sleep(180)
          current = await readTree(true)
        }
        return { ok: true, token, matched: hit.name, snapshot: current.tree.snapshotId, click: clip(clickResult, 200) }
      },
      openConversation: async (chat, options) => {
        const opts = options && typeof options === 'object' && !Array.isArray(options) ? options : {}
        const listPane = typeof opts.listPane === 'string' && opts.listPane.trim() ? opts.listPane.trim() : '会话列表'
        const messagePane = typeof opts.messagePane === 'string' && opts.messagePane.trim() ? opts.messagePane.trim() : '消息列表'
        // QQ 默认 Pane 下顶部会话标题是 Button：切换后需确认标题已变成目标会话，避免拿到旧会话消息。
        const ensureOpen = listPane === '会话列表' && messagePane === '消息列表'
        const result = await ctx.clickText(chat, { pane: listPane, expectPane: messagePane, ensureOpen })
        return { ...result, listPane, messagePane }
      },
      /**
       * 一步完成「打开会话 → 定位发送按钮前输入区 → 前台输入 → 点击发送 → 复读消息列表确认」。
       * 供生成的写命令脚本直接调用，避免模型自行摸索输入框拖长步骤；调用该命令仍受前端写操作审批拦截。
       */
      sendChatMessage: async (chat, text, options) => {
        const wantedChat = String(chat ?? '').trim()
        const content = String(text ?? '')
        if (!wantedChat) throw new WindowCliError('sendChatMessage 缺少会话名 chat')
        if (!content.trim()) throw new WindowCliError('sendChatMessage 缺少要发送的文字 text')
        const opts = options && typeof options === 'object' && !Array.isArray(options) ? options : {}
        const messagePane = typeof opts.messagePane === 'string' && opts.messagePane.trim() ? opts.messagePane.trim() : '消息列表'
        const sendLabel = typeof opts.sendLabel === 'string' && opts.sendLabel.trim() ? opts.sendLabel.trim() : '发送'
        await ctx.openConversation(wantedChat, { listPane: opts.listPane, messagePane })
        const readTree = fresh => readWindowTree({
          max_elements: Math.max(1, Math.min(3000, Math.trunc(Number(opts.max_elements) || 1600))),
          max_depth: Math.max(1, Math.min(60, Math.trunc(Number(opts.max_depth) || 50))),
          fresh,
        })
        const findSend = tree => tree.all.find(node => node.role === 'Button' && node.index != null && node.name.trim() === sendLabel) || null
        const locateInput = tree => {
          const hitSend = findSend(tree)
          if (!hitSend) throw new WindowCliError(`未找到「${sendLabel}」按钮，无法发送消息`)
          let hitInput = null
          for (let index = tree.all.indexOf(hitSend) - 1; index >= 0; index--) {
            const node = tree.all[index]
            if (node.index == null) continue
            const isEdit = ['Edit', 'TextBox', 'Document'].includes(node.role) && !/搜索|search/i.test(node.name)
            const isTextGroup = node.role === 'Group' && node.actions.includes('text')
            if (isEdit || isTextGroup) {
              hitInput = node
              break
            }
          }
          if (!hitInput) throw new WindowCliError(`未找到「${sendLabel}」按钮前的输入区（无名文本 Group 或 Edit/TextBox）`)
          return { sendNode: hitSend, inputNode: hitInput }
        }
        // openConversation 刚读到的快照可直接复用（期间无动作，缓存有效）。
        let current = await readTree(false)
        let tree = current.tree
        let { sendNode, inputNode } = locateInput(tree)
        // 带 element_token 的 type_text 直接在控件上输入（QQ 实测 ~60ms，比无 token 的前台输入快约 13 倍，且无需先点击聚焦）。
        const typeText = async (attempt = 1) => {
          try {
            await helperCallTool('type_text', {
              element_token: tokenOf(inputNode, tree.snapshotId),
              text: content,
              delivery_mode: opts.delivery_mode || 'foreground',
            })
          } catch (error) {
            const message = String(error?.message || error)
            if (/foreground_unavailable|stale|snapshot|not found/i.test(message) && attempt === 1) {
              // 目标窗口不在前台/快照失效时：先置前并重新定位控件，再用新 token 重试一次。
              await upstreamText('bring_to_front', { pid: target.pid, window_id: target.window_id }).catch(() => {})
              await sleep(180)
              current = await readTree(true)
              tree = current.tree
              ;({ sendNode, inputNode } = locateInput(tree))
              return typeText(2)
            }
            if (/foreground_unavailable/i.test(message)) {
              throw new WindowCliError(
                '目标窗口被其他前台/全屏窗口遮挡，系统拒绝切换前台输入文字（foreground_unavailable）。'
                + `请先让目标窗口可见或退出全屏占用后重试；脚本已保存，可直接调用当前命令重试，无需重写。原始错误：${clip(message, 160)}`,
              )
            }
            throw error
          }
        }
        await typeText()
        // QQ 桌面端默认 Enter 发送（带 token 的 press_key 约 40ms，比点击发送按钮快约 0.8s）；
        // 先直接回车，再读一次树判断是否已发出：发送按钮恢复禁用说明已发送；
        // 若当前是 Ctrl+Enter 模式（回车只是换行、按钮仍可用）或 press_key 失败，再回退点击发送按钮。
        let enterTried = false
        await sleep(30)
        try {
          await helperCallTool('press_key', {
            element_token: tokenOf(inputNode, tree.snapshotId),
            key: 'return',
            delivery_mode: 'foreground',
          })
          enterTried = true
        } catch {
          enterTried = false
        }
        if (enterTried) {
          await sleep(200)
          current = await readTree(true)
          tree = current.tree
          ;({ sendNode, inputNode } = locateInput(tree))
          if (!sendNode.line.includes('enabled=false')) {
            await helperCallTool('click', { element_token: tokenOf(sendNode, tree.snapshotId) })
            await sleep(180)
            current = await readTree(true)
            tree = current.tree
          }
        } else {
          await sleep(100)
          current = await readTree(true)
          tree = current.tree
          ;({ sendNode, inputNode } = locateInput(tree))
          if (sendNode.line.includes('enabled=false')) {
            await sleep(80)
            current = await readTree(true)
            tree = current.tree
            ;({ sendNode, inputNode } = locateInput(tree))
          }
          if (sendNode.line.includes('enabled=false')) {
            throw new WindowCliError(`文字未能进入输入框（「${sendLabel}」按钮仍为禁用），未发送消息。请检查窗口焦点后重试。`)
          }
          await helperCallTool('click', { element_token: tokenOf(sendNode, tree.snapshotId) })
          await sleep(180)
          current = await readTree(true)
          tree = current.tree
        }
        const verifyLimit = Math.max(2, Math.min(20, Math.trunc(Number(opts.verifyLimit) || 8)))
        let tail = ''
        let confirmed = ''
        // 刚读到的发送后快照可直接复用（不再多读一次树）；只有消息尚未回流时才 fresh 重试。
        try { tail = await ctx.paneMessages(messagePane, { limit: verifyLimit }) } catch { tail = '' }
        confirmed = tail.split(/\r?\n/).filter(line => line.includes(content.trim())).slice(-1)[0] || ''
        for (let attempt = 0; attempt < 3 && !confirmed; attempt++) {
          await sleep(attempt === 0 ? 100 : 120)
          tail = await ctx.paneMessages(messagePane, { limit: verifyLimit, fresh: true })
          confirmed = tail.split(/\r?\n/).filter(line => line.includes(content.trim())).slice(-1)[0] || ''
        }
        if (!confirmed) {
          return { isError: true, text: `已发送「${content}」但复读「${messagePane}」未找到刚发送的内容。最近消息：\n${tail}` }
        }
        return `已向「${wantedChat}」发送「${content}」并复读确认：${confirmed}`
      },
    }
    // 远端模型总结生成的 CLI 脚本命令：handler 对应脚本模块导出的函数；
    // 保留的旧命令通过 command.scriptFile 指向 history/ 里的旧脚本模块。
    const handlerName = commandSpec.handler || commandSpec.name
    const commandScriptKey = typeof commandSpec.scriptFile === 'string' && commandSpec.scriptFile.trim()
      ? commandSpec.scriptFile.trim().replace(/\\/g, '/')
      : ''
    const commandScript = (commandScriptKey && app.scripts instanceof Map && app.scripts.get(commandScriptKey)) || app.script
    const scriptFn = commandScript && typeof commandScript[handlerName] === 'function' ? commandScript[handlerName] : null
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
          return toolName === 'get_window_state' ? compactConversationPane(result) : result
        },
      }
      try {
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
        guardScriptOutput(text)
        recordScriptStats(app, commandSpec.name, true)
        return { text: capResult(text), app: app.id, command: commandSpec.name }
      } catch (error) {
        const wrapped = error instanceof WindowCliError ? error : new WindowCliError(error?.message || String(error))
        recordScriptStats(app, commandSpec.name, false, wrapped.message)
        throw wrapped
      }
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
      'Save or evolve the window-specific CLI script (persisted under DSH_HOME/window-cli/apps/<id>/ with version history; later sessions and the local small model reuse the verified version).',
      'CONVERGE FAST (hard contract): finish authoring in at most 2 tool calls total — optional 1 inspect, then ONE window_cli_save_script. Never save diagnostic/preview scripts. Only ONE corrective re-save is allowed if the self-test output is wrong; then run the saved command or report. Prefer high-level helpers and keep each script a few lines. Only add commands for behavior you actually validated on the real window; never invent speculative commands (e.g. group member search) when the UIA tree does not expose that data.',
      'Input: { pid, window_id, id?, name?, instruction?, windowClasses?, commands:[{name, risk?, description?, usage?, handler?, args?}], script, run:{command, args?} }.',
      'SELF-TEST: if the script declares any read/navigate command you MUST pass run:{command,args} (targeting that read/navigate command). Save is atomic: only a passing self-test is written to disk (version increments, previous version backed up to history/); a failing self-test saves nothing and keeps the previous working version. Existing commands are PRESERVED automatically when a new script does not redefine them, so earlier verified commands never disappear. Write-only scripts cannot be self-tested: omit run (or run on a write command is ignored when there is no read/navigate command); they are saved as unverified and require user approval when invoked.',
      'Script contract (CommonJS, isolated vm with no require/process/fs): module.exports = { handlerName: async (args, ctx) => { ... } } returning a compact string or {text,isError}.',
      'ctx.callTool(name, args) calls cua-driver with pid/window_id auto-injected; allowed tools: get_window_state, verify_state, list_windows, list_apps, bring_to_front, click, double_click, right_click, set_value, type_text, press_key, hotkey, scroll, drag, move_cursor. get_window_state results are sanitized (conversation-list previews removed, titles kept). If the target window is minimized/offscreen (blank tree), get_window_state automatically calls bring_to_front once and re-reads.',
      'NEVER call ctx.callTool("inspect", ...) inside a script: inspect is a window_cli command, not a cua-driver script tool and fails with "脚本不允许调用工具 inspect". To read the UI tree inside a script use ctx.readTree({query, max_elements:1600}) or ctx.callTool("get_window_state",{query,max_elements:1600,include_screenshot:false}); pass max_elements >= 1600 when looking for TabItem/status-bar rows because small limits truncate the tree before them.',
      'NEVER call ctx.callTool("invoke", ...) or other UIA action names: node.actions like invoke/click are UIA capabilities, NOT cua-driver tools. Only the tools listed above are allowed; scripts calling unknown tools are REJECTED at save time. To press a button/control always use ctx.callTool("click", { element_token: ctx.tokenOf(node, tree.snapshotId) }).',
      'HOTKEY / FOREGROUND: ctx.callTool("hotkey", {keys:[...]}) accepts only keys plus optional delivery_mode/element_token/pid/window_id — never pass include_screenshot or read-only options. Chromium windows (windowClass Chrome_WidgetWin_1, e.g. Chrome/Edge) reject background key_combo: pass delivery_mode:"foreground" directly instead of retrying background first.',
      'Tree helpers: ctx.readTree(opts) calls get_window_state (screenshot-free, defaults max_elements 1600/max_depth 34); ctx.parseTree(text) -> {all, snapshotId, partial} nodes with fields index/role/name/value/id/selected/actions/indent. Node.value is the control current value (e.g. an editor Document body) — read node.value, do NOT regex node.name for value=...; node.actions lists supported actions like set_value/invoke. ctx.tokenOf(node, snapshotId); ctx.findPaneRange(tree, paneName); ctx.sleep(ms) waits up to 3000ms.',
      'EDITOR / TEXT-FIELD WRITE EXAMPLE (Notepad, Word, text fields): read ctx.readTree({query:"文本编辑器"}) (or without query), find the node with role "Document"/"Edit" and actions containing set_value, call ctx.callTool("set_value",{element_token:ctx.tokenOf(node,tree.snapshotId),value:text}), then read back with ctx.readTree({query:text,fresh:true}) and verify node.value===text (or the returned tree contains the text) before returning a compact confirmation. Prefer set_value over hotkey/type_text for document controls; if set_value is rejected, fall back to bring_to_front + click the editor + hotkey ctrl+a + type_text({delivery_mode:"foreground"}) and read back. Do not hardcode stale text.',
      'CLICK / NAVIGATION EXAMPLE (buttons, tabs, menu items / 清除、确定、标签页等；此类脚本 risk 用 "navigate")：const tree = ctx.parseTree(await ctx.readTree({query:"清除"})); const node = tree.all.find(n => /清除/.test(n.name || "") && (n.role === "Button" || (n.actions || []).includes("invoke") || (n.actions || []).includes("click"))); if (!node) throw new Error("未找到「清除」按钮"); await ctx.callTool("click", { element_token: ctx.tokenOf(node, tree.snapshotId) }); const after = await ctx.readTree({query:"显示", fresh:true}); return String(after).split("\\n").filter(line => /Text |Button /.test(line)).slice(0, 6).join("\\n"); 必须用 ctx.tokenOf(node, tree.snapshotId) 取 token，禁止从 get_window_state 文本正则/拼接 element_token（会产生 undefined:18 无效 token 导致调用失败）；纯点击/滚动脚本不要声明 risk:"write"（否则无谓触发审批），只有输入/发送/按键修改类才用 "write"。',
      'HIGH-LEVEL HELPERS (USE THESE — do not hand-write filters): ctx.openConversation(chat, {listPane?, messagePane?}) safely opens a conversation (skips clicking when already open, verifies the message pane appears, and returns an OBJECT {ok, matched, snapshot, alreadyOpen} — never stringify it; clicking an already-active QQ conversation toggles the right panel closed); ctx.paneMessages(paneName, {limit=10}) returns the deepest text/image rows of a pane (`sender：text`, badges excluded) and reuses the snapshot just read by openConversation in the same command (1 tree read total when the chat is already open); ctx.paneLines(paneName, {limit=20, skip?}) returns tail text lines of a pane; ctx.sendChatMessage(chat, text, opts) one-step sends a message (accepts the same {listPane?, messagePane?, sendLabel?} opts; opens chat, focuses input before the Send button, foreground type_text, clicks send, reads back the message pane and returns compact confirmation or {isError}); ctx.clickText(text, {pane?, expectPane?}) single-clicks the nearest clickable ancestor and skips if already open. Missing panes report available pane names.',
      'PANE NAMES ARE APP-SPECIFIC: defaults "会话列表"/"消息列表" are QQ-only. For any other app (WeChat etc.) inspect the window/panes first and pass the real pane names explicitly via {listPane, messagePane}; never assume QQ defaults. If the target window has no conversation list / input area (e.g. a WeChat article or embedded-browser window), do NOT save or run a chat script — stop and report that the target window is not the chat main window.',
      'OUTPUT CONTRACT: return ONLY compact target text (for a chat: the target message lines, usually <800 chars; mention [图片]/[表情] placeholders). Raw UIA tree output (5+ lines like `- [12] Text "..."`) is REJECTED at runtime, and whole trees/unrelated conversations trigger upstream content inspection 400 errors. Results are capped at 2600 chars (head+tail kept).',
      'Example chat reader: module.exports = { recentMessages: async (args, ctx) => { const chat = String(args.chat || "").trim(); if (!chat) throw new Error("缺少会话名 chat"); await ctx.openConversation(chat); return ctx.paneMessages("消息列表", { limit: args.limit || 5 }); } }; commands: [{ name:"recent-messages", handler:"recentMessages", risk:"read", args:[{name:"chat",type:"string",required:true},{name:"limit",type:"integer",default:5}], description:"读取指定会话最近 N 条消息" }].',
      'Example chat sender (write): module.exports = { sendChat: async (args, ctx) => ctx.sendChatMessage(String(args.chat || "").trim(), String(args.text || "")) }; commands: [{ name:"send-chat", handler:"sendChat", risk:"write", args:[{name:"chat",type:"string",required:true},{name:"text",type:"string",required:true}], description:"向指定会话发送文本" }] — save WITHOUT run, then call send-chat once via window_cli (user approval will be requested); never build preview/diagnostic scripts.',
      'Visual fallback helper: ctx.visualGround({instruction, target_text?, candidates?, threshold?}) runs the LOCAL visual JEV (visual_jev_runtime: SigLIP2 + visual exemplar memory + OCR + geometry fusion head, no remote model) on a fresh window screenshot and returns {selected,bbox,bbox_px,center_px,confidence,needs_teacher,candidates}. Use ONLY when the UIA tree lacks the target (empty UIA / Qt/QML / custom-drawn controls): if confidence >= threshold and needs_teacher is false, click center_px via ctx.callTool("click", {x:r.center_px[0], y:r.center_px[1]}) and verify with a fresh read/ground; if needs_teacher is true throw a clear error instead of blindly clicking. When a usable UIA token exists, keep using ctx.tokenOf.',
      'Rules: never use raw screenshot or x/y coordinates (except center_px from ctx.visualGround when UIA lacks the target); parameterize conversation/group/chat names and input text through args (no hardcoded names/message contents; conversation matching ignores whitespace so speech-spaced names like "R W K V技术研发群" match "RWKV技术研发群"); only read/navigate actions unless the user explicitly asked for text input or sending; throw clear Chinese errors listing candidates when a target is missing; prefer one openConversation + one paneMessages/readTree per command; do not dedupe message rows (repeated text is a separate message).',
      'OUTPUT VALIDATION: the script handler must return a non-empty compact string. Save/run is REJECTED if output is empty, contains object stringification like "[object Object]" (usually from concatenating ctx.openConversation/ctx.clickText results), contains a raw UIA tree, or is an error message from a broken handler. Self-test with real args and check the output is the actual target content before saving.',
      'POSTCONDITION VERIFY: control/write commands must verify their own postcondition inside the script whenever possible (after clicking/typing/pressing keys, re-read the target state and compare with the expected result or state change) and return the final verified value — never return an intermediate display/state as if the task succeeded. When the task has a computable expectation (arithmetic, counts, titles), compute it and throw a clear error if the observed state does not match.',
      'Risk is inferred locally from script content (type_text/set_value/press_key/hotkey/drag/run_steps/sendChatMessage -> write requires approval; click/scroll -> navigate; else read).',
    ].join('\n')
  }

  return { describeTool, describeSaveTool, run, saveScript, apps }
}

module.exports = { createWindowCli, WindowCliError, parseWindowLines }

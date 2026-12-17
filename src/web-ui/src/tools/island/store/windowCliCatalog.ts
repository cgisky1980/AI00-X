/**
 * 窗口专用 CLI 的前端目录（与 `dsh-plugins/cua-driver-proxy/window-cli/apps/*` 清单对齐）。
 *
 * - 内置应用提供最小启动能力；
 * - 远端模型验收成功后会把轨迹总结成脚本（manifest + script.cjs）保存到
 *   `DSH_HOME/window-cli/apps/<id>/`，并在本模块登记覆盖项；下次会话任务书
 *   即可列出进化后的命令，代理加载同一份清单并执行脚本。
 *
 * 前端负责两件事：
 * 1. 任务书注入当前窗口可用的窗口 CLI 命令；
 * 2. 审批分级：脚本风险由本地按脚本内容推断（不采信模型自报），
 *    只读/导航命令自动放行，写命令与未登记命令必须人工确认。
 */

export type WindowCliRisk = 'read' | 'navigate' | 'write'

export interface WindowCliCommandInfo {
  name: string
  risk: WindowCliRisk
  usage: string
  description: string
}

export interface WindowCliStats {
  calls: number
  ok: number
  fails: number
  lastCommand?: string
}

export interface WindowCliAppInfo {
  id: string
  name: string
  processes: string[]
  windowClasses?: string[]
  version?: number
  verified?: boolean
  stats?: WindowCliStats
  commands: WindowCliCommandInfo[]
}

export const BUILTIN_WINDOW_CLI_APPS: WindowCliAppInfo[] = []

const RISK_LABEL: Record<WindowCliRisk, string> = {
  read: '只读，自动放行',
  navigate: '界面导航，自动放行',
  write: '写操作，需要你确认',
}

const OVERRIDES_KEY = 'ai00-x:window-cli-apps'

function normalizeProcess(value: string | undefined): string {
  return (value ?? '').trim().toLowerCase().replace(/\.exe$/i, '')
}

function readOverrides(): Record<string, WindowCliAppInfo> {
  try {
    if (typeof localStorage === 'undefined') return {}
    const raw = localStorage.getItem(OVERRIDES_KEY)
    if (!raw) return {}
    const parsed = JSON.parse(raw) as { apps?: Record<string, WindowCliAppInfo> }
    return parsed?.apps && typeof parsed.apps === 'object' ? parsed.apps : {}
  } catch {
    return {}
  }
}

let overrides: Record<string, WindowCliAppInfo> = readOverrides()

function persistOverrides() {
  try {
    if (typeof localStorage === 'undefined') return
    localStorage.setItem(OVERRIDES_KEY, JSON.stringify({ version: 1, apps: overrides }))
  } catch {
    // localStorage 不可用时仅在本次运行内生效；磁盘清单仍由 Rust 命令保存。
  }
}

function mergeCommands(
  base: WindowCliCommandInfo[],
  generated: WindowCliCommandInfo[],
): WindowCliCommandInfo[] {
  const merged = new Map(base.map(command => [command.name, command]))
  for (const command of generated) merged.set(command.name, command)
  return [...merged.values()]
}

function mergeApps(base: WindowCliAppInfo | undefined, override: WindowCliAppInfo): WindowCliAppInfo {
  const processes = [...new Set([
    ...(base?.processes ?? []),
    ...(override.processes ?? []),
  ].map(item => item.trim().toLowerCase()).filter(Boolean))]
  const windowClasses = [...new Set([
    ...(base?.windowClasses ?? []),
    ...(override.windowClasses ?? []),
  ].map(item => item.trim().toLowerCase()).filter(Boolean))]
  return {
    id: override.id,
    name: override.name || base?.name || override.id,
    processes,
    ...(windowClasses.length ? { windowClasses } : {}),
    ...(override.version !== undefined ? { version: override.version } : {}),
    ...(override.verified !== undefined ? { verified: override.verified } : {}),
    ...(override.stats ? { stats: override.stats } : {}),
    commands: mergeCommands(base?.commands ?? [], override.commands ?? []),
  }
}

/** 合并内置清单与远端模型生成的覆盖清单。 */
export function listWindowCliApps(): WindowCliAppInfo[] {
  const merged = new Map(BUILTIN_WINDOW_CLI_APPS.map(app => [app.id, app]))
  for (const [id, override] of Object.entries(overrides)) {
    if (!override || typeof override !== 'object' || !Array.isArray(override.commands)) continue
    merged.set(id, mergeApps(merged.get(id) ?? BUILTIN_WINDOW_CLI_APPS.find(app => app.id === id), override))
  }
  return [...merged.values()]
}

/**
 * 登记远端模型总结生成的窗口 CLI（覆盖同 id 内置应用的同名命令）。
 * 调用方应已在保存到磁盘成功后调用本函数。
 */
export function registerWindowCliApp(app: WindowCliAppInfo): WindowCliAppInfo {
  overrides = { ...overrides, [app.id]: app }
  persistOverrides()
  const base = BUILTIN_WINDOW_CLI_APPS.find(item => item.id === app.id)
  return mergeApps(base, app)
}

/** 读取当前登记的生成覆盖（无则返回 undefined），供调试/展示。 */
export function readWindowCliOverride(id: string): WindowCliAppInfo | undefined {
  return overrides[id]
}

/**
 * 用磁盘上已保存的窗口 CLI 清单（Rust `window_cli_list_apps`）替换生成的覆盖目录。
 * 远端模型通过 `window_cli_save_script` 写盘后，前端据此同步任务书与审批风险。
 */
export function syncWindowCliOverrides(apps: WindowCliAppInfo[]): void {
  const next: Record<string, WindowCliAppInfo> = {}
  for (const app of apps) {
    if (!app || typeof app !== 'object' || !app.id || !Array.isArray(app.commands)) continue
    const processes = [...new Set((app.processes ?? [])
      .filter((item): item is string => typeof item === 'string' && Boolean(item.trim()))
      .map(item => item.trim().toLowerCase()))]
    if (!processes.length) continue
    const windowClasses = [...new Set((app.windowClasses ?? [])
      .filter((item): item is string => typeof item === 'string' && Boolean(item.trim()))
      .map(item => item.trim().toLowerCase()))]
    const commands = app.commands
      .filter(command => command && typeof command.name === 'string' && Boolean(command.name.trim()))
      .map(command => ({
        name: command.name.trim(),
        risk: command.risk === 'write' || command.risk === 'navigate' || command.risk === 'read' ? command.risk : 'write',
        usage: typeof command.usage === 'string' && command.usage.trim() ? command.usage.trim().slice(0, 120) : command.name.trim(),
        description: typeof command.description === 'string' ? command.description.trim().slice(0, 160) : '',
      }))
    if (!commands.length) continue
    const stats = app.stats && typeof app.stats === 'object'
      ? {
          calls: Number(app.stats.calls) || 0,
          ok: Number(app.stats.ok) || 0,
          fails: Number(app.stats.fails) || 0,
          ...(typeof app.stats.lastCommand === 'string' && app.stats.lastCommand.trim()
            ? { lastCommand: app.stats.lastCommand.trim() } : {}),
        }
      : undefined
    next[app.id] = {
      id: app.id,
      name: typeof app.name === 'string' && app.name.trim() ? app.name.trim() : app.id,
      processes,
      ...(windowClasses.length ? { windowClasses } : {}),
      ...(Number.isFinite(Number(app.version)) && Number(app.version) > 0 ? { version: Number(app.version) } : {}),
      ...(app.verified !== undefined ? { verified: app.verified === true } : {}),
      ...(stats ? { stats } : {}),
      commands,
    }
  }
  overrides = next
  persistOverrides()
}

/** 命令是否已登记在当前窗口 CLI 目录中（本地小模型模式只允许调用已登记命令）。 */
export function isKnownWindowCliCommand(command: string): boolean {
  const wanted = (command ?? '').trim().toLowerCase()
  if (!wanted) return false
  return listWindowCliApps().some(app => app.commands.some(item => item.name.toLowerCase() === wanted))
}

/** 按进程名（+ 可选窗口类）匹配当前可用（含生成覆盖）的窗口 CLI 应用。 */
export function findWindowCliApp(processName?: string, windowClass?: string): WindowCliAppInfo | undefined {
  const proc = normalizeProcess(processName)
  if (!proc) return undefined
  const cls = (windowClass ?? '').trim().toLowerCase()
  return listWindowCliApps().find(app => {
    const processHit = app.processes.some(item => normalizeProcess(item) === proc)
    if (!processHit) return false
    if (!app.windowClasses?.length || !cls) return true
    return app.windowClasses.some(item => item.toLowerCase() === cls)
  })
}

/** 从命令 usage（`recent-messages <chat> [limit=3]`）生成带占位符的示例 args，避免任务书给空 args 误导本地小模型。 */
function exampleArgsFor(command: WindowCliCommandInfo): Record<string, unknown> {
  const usage = command.usage.toLowerCase().startsWith(command.name.toLowerCase())
    ? command.usage
    : `${command.name} ${command.usage}`.trim()
  const rest = usage.startsWith(command.name) ? usage.slice(command.name.length).trim() : usage
  const args: Record<string, unknown> = {}
  const pattern = /<([A-Za-z_][\w]*)>|\[([A-Za-z_][\w]*)(?:=([^\]]*))?\]/g
  let match: RegExpExecArray | null
  while ((match = pattern.exec(rest))) {
    if (match[1]) {
      args[match[1]] = `<从用户指令提取${match[1]}>`
      continue
    }
    const name = match[2]
    const fallback = match[3]
    if (fallback !== undefined) {
      const trimmed = fallback.trim()
      if (/^-?\d+(?:\.\d+)?$/.test(trimmed)) args[name] = Number(trimmed)
      else if (trimmed === 'true' || trimmed === 'false') args[name] = trimmed === 'true'
      else args[name] = trimmed
    } else {
      args[name] = `<${name}>`
    }
  }
  if (Object.keys(args).length === 0) {
    const brace = /\{[\s\S]*\}/.exec(rest)
    if (brace) {
      try {
        const parsed = JSON.parse(brace[0]) as Record<string, unknown>
        if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
          for (const [key, value] of Object.entries(parsed)) {
            if (typeof value === 'number' || typeof value === 'boolean') args[key] = value
            else args[key] = `<从用户指令提取${key}>`
          }
        }
      } catch {
        // 非 JSON 的参数占位说明：保持空 args，由模型按命令说明填写。
      }
    }
  }
  return args
}

/** 任务书里的窗口专用 CLI 说明；当前窗口没有登记应用时返回空串。 */
export function formatWindowCliNote(
  processName: string | undefined,
  windowClass: string | undefined,
  pid: number | string,
  windowId: number | string,
): string {
  const app = findWindowCliApp(processName, windowClass)
  if (!app) return ''
  const version = app.version ? ` v${app.version}` : ''
  const verified = app.verified ? '，已通过自测' : ''
  const usageStats = app.stats?.ok ? `，成功调用 ${app.stats.ok} 次` : ''
  const first = app.commands[0]
  const exampleArgs = first ? exampleArgsFor(first) : {}
  const lines = [
    `🪟 窗口专用 CLI（优先使用）：mcp__cua_driver__window_cli 已为当前窗口注册 ${app.name}${version}${verified}${usageStats}；`
      + `调用时传 pid=${pid}、window_id=${windowId}（可省略，代理会按已注册窗口自动匹配）。`,
    ...app.commands.map(command => {
      const usage = command.usage.toLowerCase().startsWith(command.name.toLowerCase())
        ? command.usage
        : `${command.name} ${command.usage}`.trim()
      return `- ${usage}（${RISK_LABEL[command.risk]}）：${command.description}`
    }),
    `调用示例：mcp__cua_driver__window_cli({ command: "${first?.name ?? 'recent-messages'}", args: ${JSON.stringify(exampleArgs)}, pid: ${pid}, window_id: ${windowId} })。`,
    '第一次调用就必须填好 args（必填参数从用户指令提取，例如会话名/群名；不能传空 {}）；脚本内部已安全处理「已打开的会话不重复点击」，无需手动再点。',
    '这些命令是已验证的窗口脚本，一次调用即完成读取/定位/核验，返回文字就是最终证据；'
      + '命令失败时按返回的错误提示调整参数一次（例如换完整会话名）；本地小模型遇到缺少参数或失败最多重试一次，仍失败就立即停止并说明卡点，交给远端模型接管。',
  ]
  return lines.join('\n')
}

function findCommand(appKey: string | undefined, command: string) {
  const key = (appKey ?? '').trim().toLowerCase()
  const wanted = (command ?? '').trim().toLowerCase()
  if (!wanted) return []
  const hit = (app: WindowCliAppInfo) => app.commands.find(item => item.name.toLowerCase() === wanted)
  const apps = listWindowCliApps()
  if (key) {
    const app = apps.find(item => (
      item.id.toLowerCase() === key
      || item.name.toLowerCase() === key
      || normalizeProcess(item.processes[0]) === normalizeProcess(key)
    ))
    const commandInfo = app ? hit(app) : undefined
    return app && commandInfo ? [{ app, command: commandInfo }] : []
  }
  const found: Array<{ app: WindowCliAppInfo; command: WindowCliCommandInfo }> = []
  for (const app of apps) {
    const commandInfo = hit(app)
    if (commandInfo) found.push({ app, command: commandInfo })
  }
  return found
}

/** 审批分级：只读/导航命令自动放行；写命令或未登记命令必须人工确认。 */
export function windowCliApproval(
  command: string,
  appKey?: string,
): { required: boolean; reason?: string } {
  if (command.trim().toLowerCase() === 'inspect') return { required: false }
  const matches = findCommand(appKey, command)
  if (!matches.length) {
    const label = [appKey, command].filter(Boolean).join('.') || '未知命令'
    return { required: true, reason: `未登记的窗口 CLI 命令：${label}` }
  }
  const write = matches.find(item => item.command.risk === 'write')
  if (write) {
    return { required: true, reason: `窗口 CLI 写操作：${write.app.name} ${write.command.usage}` }
  }
  return { required: false }
}

/**
 * 按生成脚本内容推断命令风险（不采信模型自报）：
 * 输入/按键/拖拽类 → write；点击/滚动类 → navigate；纯读取 → read。
 * 模型声明的更高风险会被保留（保守取大）。
 */
export function inferWindowCliRisk(declared: unknown, script: string): WindowCliRisk {
  const text = String(script || '')
  const hasWrite = /\b(?:type_text|set_value|press_key|hotkey|drag|run_steps|sendChatMessage|sendMessage)\b/.test(text)
  const hasNavigate = /\b(?:click|double_click|right_click|scroll|move_cursor)\b/.test(text)
  const declaredRisk = declared === 'write' || declared === 'navigate' || declared === 'read' ? declared : 'read'
  if (hasWrite || declaredRisk === 'write') return 'write'
  if (hasNavigate || declaredRisk === 'navigate') return 'navigate'
  return 'read'
}

function clip(text: string, max = 20): string {
  const chars = Array.from(text.replace(/\s+/g, ' ').trim())
  return chars.length > max ? `${chars.slice(0, max).join('')}…` : chars.join('')
}

/** 窗口 CLI 调用的口语动作短语（用于 waiting/播报/重复判定）。 */
export function windowCliActionText(args: Record<string, unknown>): string {
  const command = typeof args.command === 'string' ? args.command.trim() : ''
  const inner = args.args && typeof args.args === 'object' && !Array.isArray(args.args)
    ? args.args as Record<string, unknown>
    : {}
  const chat = typeof inner.chat === 'string' ? clip(inner.chat) : ''
  if (/^inspect$/i.test(command)) return '查看窗口内容'
  if (/open[-_]?chat|open[-_]?conversation/i.test(command)) return chat ? `打开会话「${chat}」` : '打开会话'
  if (/read[-_]?recent|recent[-_]?messages?|read[-_]?messages?/i.test(command)) return chat ? `读取「${chat}」最近消息` : '读取最近消息'
  if (/list[-_]?chats?|list[-_]?conversations?/i.test(command)) return '列出会话列表'
  return command ? `执行窗口命令 ${clip(command)}` : '执行窗口命令'
}

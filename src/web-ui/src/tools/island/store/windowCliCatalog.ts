/**
 * 窗口专用 CLI 的前端目录（与 `packages/cua-driver-proxy/window-cli/apps/*` 清单对齐）。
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
  lastError?: string
}

export type WindowCliIntent = 'write' | 'read' | 'unknown'

const WRITE_INTENT_RE = /发送|发出|发条|发个|发给|发一句|回复|输入|填入|打字|提交|发布|留言|评论|上传|删除|撤回|写下|写上|写入|记下|改成|改为|替换为|覆盖|追加|末尾写|写在末尾|写到末尾/
const READ_INTENT_RE = /查看|读取|看看|看一下|看下|找一下|找到|消息|聊天记录|未读|内容|列表|最近|最新|说了什么|聊了/
/** 点击/滚动/切换等导航控制动作（非写文本，也不该被通用只读 inspect 课程抢走）。 */
const CONTROL_INTENT_RE = /(?:点一下|点击|按一下|按下|单击|双击|滚动|清除|清空|清掉|擦掉|擦除|抹掉|抹除|重置|选中|展开|收起|切换|最大化|最小化|拖动|拖到|关闭|关掉|刷新|重新加载|重新载入|(?:再|新|多|额外)?开(?:一个|个)?(?:新的?)?标签页|(?:新建|创建|增加|添加|加)(?:一个|个)?(?:新的?)?标签页|打开(?:一个|个)?(?:新的?)?标签页|[Cc][Tt][Rr][Ll]\s*\+\s*[Tt]|计算一下|计算下|算一下|算一算|算算|乘以|除以|加上|减去|等于多少|得多少)/

/** 指令是否为窗口控制/导航动作（点击按钮、清空、滚动等）。 */
export function isWindowCliControlInstruction(instruction: string): boolean {
  const text = (instruction ?? '').trim()
  if (!text) return false
  const cleaned = text
    .replace(/只读/g, ' ')
    .replace(/(?:不要|别|不用|禁止|勿)\s*(?:发送|发出|发消息|回复|输入|填入|提交|发布|上传|删除|撤回|清空|清除|清掉|擦掉|擦除|抹掉|抹除|重置|点击|点一下|按下|滚动|新建|新开|再开|多开|打开|创建|添加|增加|关闭|关掉|切换|刷新|重新加载|重新载入)[^，。；,;.\n]*/g, ' ')
  return CONTROL_INTENT_RE.test(cleaned)
}

/** 粗判用户指令是否需要写操作（发送/输入/提交等），用于写任务路由与命令推荐。 */
export function inferWindowCliIntent(instruction: string): WindowCliIntent {
  const text = (instruction ?? '').trim()
  if (!text) return 'unknown'
  // 先剔除「只读/不要发送/别输入」等否定约束，避免「只读，不要发送任何消息」被误判成写任务。
  const cleaned = text
    .replace(/只读/g, ' ')
    .replace(/(?:不要|别|不用|禁止|勿)\s*(?:发送|发出|发消息|回复|输入|填入|提交|发布|上传|删除|撤回|写下|写上|写入|记下|改成|改为|替换为|覆盖)[^，。；,;.\n]*/g, ' ')
  if (WRITE_INTENT_RE.test(cleaned)) return 'write'
  if (READ_INTENT_RE.test(cleaned) || /只读/.test(text)) return 'read'
  return 'unknown'
}

/**
 * 通用 inspect 引文快速验收的前提：非写/控制任务的纯只读轨迹。
 * 本轮所有 window_cli 尝试（含失败/被拒）都必须是 inspect 且至少成功一次；
 * 控制任务（如关闭标签页）失败后只剩 inspect 成功，也不能凭只读引文验收为完成。
 */
export function isGroundedInspectOnly(
  instruction: string,
  calls: Array<{ tool: string; ok: boolean; windowCliCommand?: string }>,
): boolean {
  if (inferWindowCliIntent(instruction) === 'write' || isWindowCliControlInstruction(instruction)) return false
  const windowCliCalls = calls.filter(item => item.tool === 'window_cli')
  if (!windowCliCalls.some(item => item.ok)) return false
  return windowCliCalls.every(item => (item.windowCliCommand ?? '').trim() === 'inspect')
}

/**
 * 无参控制课程与指令的控制语义是否相容：单控制课程宽松匹配时防止「关闭标签页」套到 new-tab、
 * 「点一下保存」套到 clear-document 这类张冠李戴（同应用出现第二种控制动作时也靠它兜底）。
 */
export function controlActionCompatible(command: string, instruction: string): boolean {
  const name = (command ?? '').trim().toLowerCase()
  const text = (instruction ?? '').trim()
  if (!name) return true
  if (/^(?:clear|reset|wipe|erase)(?:[-_]|$)/.test(name)) {
    return /清空|清除|清掉|擦掉|擦除|抹掉|抹除|重置|删除|删掉|删了|去掉|清理|归零/.test(text)
  }
  // 计算类命令（如计算器 calculate）只接受算术/求值指令，不能拿「清空」或其它同应用控制动作套用。
  if (/^(?:calculate|calc)(?:[-_]|$)/.test(name)) {
    return /计算一下|计算下|算一下|算一算|算算|乘以|除以|加上|减去|等于多少|得多少|计算结果/.test(text)
      || /[\d０-９零一二三四五六七八九十]+\s*(?:[×xX*÷/+＋\-－]|乘以|除以|加上|减去)\s*[\d０-９零一二三四五六七八九十]+/.test(text)
  }
  if (/^(?:new|open)[-_]?(?:tab|tabs|window)$/.test(name)) {
    return /(?:再|新|多|额外)?开(?:一个|个)?(?:新的?)?标签页|(?:新建|创建|增加|添加|加)(?:一个|个)?(?:新的?)?标签页|打开(?:一个|个)?(?:新的?)?标签页|ctrl\s*\+\s*t/i.test(text)
  }
  if (/^close[-_]?(?:tab|tabs|window)$/.test(name)) {
    return /关闭|关掉|关标签/.test(text)
  }
  if (/^(?:reload|refresh)(?:[-_]|$)/.test(name)) {
    return /刷新|重新加载|重新载入|ctrl\s*\+\s*r/i.test(text)
  }
  if (/^next[-_]?(?:tab|tabs|window)?$/.test(name)) {
    return /下一个|下个|下一张|下页|向后|往后|右侧|右边|ctrl\s*\+\s*tab/i.test(text)
  }
  if (/^(?:prev|previous)[-_]?(?:tab|tabs|window)?$/.test(name)) {
    return /上一个|上个|上一张|上页|向前|往前|左侧|左边|ctrl\s*\+\s*shift\s*\+\s*tab/i.test(text)
  }
  if (/^switch[-_]?(?:tab|tabs|window)?$/.test(name)) {
    return /切换|下一个|上一个/.test(text)
  }
  return true
}

function pickWindowCliCommand(app: WindowCliAppInfo, instruction: string, intentHint?: WindowCliIntent): WindowCliCommandInfo | undefined {
  if (!app.commands.length) return undefined
  const intent = intentHint && intentHint !== 'unknown' ? intentHint : inferWindowCliIntent(instruction)
  // 写任务但窗口 CLI 还没有写命令：不要推荐只读命令凑答案（没有 return 让调用方走写脚本模板）。
  if (intent === 'write' && !app.commands.some(command => command.risk === 'write')) return undefined
  const lower = (instruction ?? '').toLowerCase()
  let best = app.commands[0]
  let bestScore = -Infinity
  for (const command of app.commands) {
    const text = `${command.name} ${command.description} ${command.usage}`.toLowerCase()
    const nameLower = command.name.toLowerCase()
    let score = 0
    // 按命令名语义给同应用多命令场景定向加权（计算器 calculate / clear-calculator 这类名字不共享中文词）。
    if (/(?:计算一下|计算下|算一下|算一算|算算|乘以|除以|加上|减去|等于多少|得多少)/.test(lower)
      && /^(?:calculate|calc)(?:[-_]|$)/.test(nameLower)) score += 40
    if (/清空|清除|清掉|擦掉|擦除|抹掉|抹除|重置|归零/.test(lower)
      && /^(?:clear|reset|wipe|erase)(?:[-_]|$)/.test(nameLower)) score += 40
    if (intent === 'write') {
      if (command.risk === 'write') score += 100
      else score -= 20
      if (/send|发送|发消息|输入|type|write|reply|回复/.test(text)) score += 30
    } else if (intent === 'read') {
      if (command.risk === 'read') score += 20
      if (command.risk === 'write') score -= 5
      if (/read|读取|查看|消息|最近|recent|list|会话|chat/.test(text)) score += 30
    }
    for (const token of ['消息', '最近', '最新', '会话', '群', '聊天', '未读', '历史']) {
      if (lower.includes(token) && text.includes(token)) score += 12
    }
    if (intent === 'write') {
      for (const token of ['发送', '回复', '输入', '感叹号', '文字']) {
        if (lower.includes(token) && text.includes(token)) score += 8
      }
    }
    for (const token of command.name.toLowerCase().split(/[-_]+/).filter(Boolean)) {
      if (token.length >= 2 && lower.includes(token)) score += 8
    }
    if (score > bestScore) {
      best = command
      bestScore = score
    }
  }
  return best
}

export interface WindowCliAppInfo {
  id: string
  name: string
  processes: string[]
  windowClasses?: string[]
  version?: number
  /** 窗口脚本内容 SHA-256（方案 §2.1 绑定脚本摘要）：契约/卡片用于识别同版本号下的脚本内容变化。 */
  scriptSha256?: string
  verified?: boolean
  stats?: WindowCliStats
  commands: WindowCliCommandInfo[]
}

export const BUILTIN_WINDOW_CLI_APPS: WindowCliAppInfo[] = []

/** 内置 inspect 通用只读命令：任意窗口都可用（需带 query 或 pane），可作为教师示范被小模型复用。 */
export const GENERIC_INSPECT_COMMAND: WindowCliCommandInfo = {
  name: 'inspect',
  risk: 'read',
  usage: 'inspect (query|pane)',
  description: '内置通用窗口 UIA 聚焦读取（需带 query 或 pane，只读无截图）',
}

/** UWP 等多应用共用的宿主进程：进程/窗口类相同，无法区分具体应用，必须结合窗口标题。 */
const SHARED_WINDOW_HOSTS = new Set(['applicationframehost'])

export function isSharedWindowHost(processName?: string): boolean {
  return SHARED_WINDOW_HOSTS.has((processName ?? '').trim().toLowerCase().replace(/\.exe$/i, ''))
}

/** 窗口标题里的应用身份：取「文档 - 应用」最后一段并规范化（大小写/空白不敏感）。 */
function windowTitleIdentity(windowTitle?: string): string {
  const trimmed = (windowTitle ?? '').trim()
  if (!trimmed) return ''
  const segment = trimmed.split(/\s+[-–—]\s+/).pop()?.trim() ?? ''
  return (segment || trimmed).toLowerCase().replace(/\s+/g, ' ')
}

/** FNV-1a 32 位哈希：为共用宿主进程的窗口标题生成稳定的短标识。 */
function stableTitleHash(value: string): string {
  let hash = 0x811c9dc5
  for (let index = 0; index < value.length; index++) {
    hash ^= value.charCodeAt(index)
    hash = Math.imul(hash, 0x01000193) >>> 0
  }
  return hash.toString(16).padStart(8, '0')
}

/**
 * 软件档案（操作经验/能力教训）的窗口类作用域：共用宿主进程按窗口标题应用段隔离，
 * 避免计算器的经验/失败教训被设置或照片等 UWP 应用复用。
 */
export function profileWindowScope(processName?: string, windowClass?: string, windowTitle?: string): string | undefined {
  if (!windowClass) return windowClass
  if (!isSharedWindowHost(processName)) return windowClass
  const identity = windowTitleIdentity(windowTitle)
  return `${windowClass}#${identity || 'shared'}`
}

/** 为没有专用窗口 CLI 脚本的应用合成只读 inspect 应用（教师卡命中时才挂到任务书/路由上）。 */
export function genericInspectApp(processName?: string, windowClass?: string, windowTitle?: string): WindowCliAppInfo | undefined {
  const raw = (processName ?? '').trim()
  if (!raw) return undefined
  const slug = raw.toLowerCase().replace(/\.exe$/i, '').replace(/[^a-z0-9_-]/g, '')
  if (!slug) return undefined
  const display = raw.replace(/\.exe$/i, '')
  const cls = (windowClass ?? '').trim().toLowerCase()
  // 共用宿主（如 ApplicationFrameHost.exe 承载的计算器/设置/照片）按窗口标题区分，
  // 避免 A 应用教给小模型的 inspect 教师卡被 B 应用误复用。
  if (SHARED_WINDOW_HOSTS.has(slug)) {
    const identity = windowTitleIdentity(windowTitle)
    // 没有标题就无法区分具体 UWP 应用：宁可暂不合成，也不让教师卡跨应用串用。
    if (!identity) return undefined
    const segment = (windowTitle ?? '').trim().split(/\s+[-–—]\s+/).pop()?.trim() ?? ''
    return {
      id: `inspect-${slug}-${stableTitleHash(identity)}`,
      name: `${segment || display}（通用 inspect）`,
      processes: [raw.toLowerCase()],
      ...(cls ? { windowClasses: [cls] } : {}),
      verified: true,
      commands: [GENERIC_INSPECT_COMMAND],
    }
  }
  return {
    id: `inspect-${slug}`,
    name: `${display}（通用 inspect）`,
    processes: [raw.toLowerCase()],
    ...(cls ? { windowClasses: [cls] } : {}),
    verified: true,
    commands: [GENERIC_INSPECT_COMMAND],
  }
}

export function isGenericInspectApp(app: Pick<WindowCliAppInfo, 'id'> | undefined): boolean {
  return Boolean(app?.id?.startsWith('inspect-'))
}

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
    ...(override.scriptSha256 ? { scriptSha256: override.scriptSha256 } : {}),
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
          ...(typeof app.stats.lastError === 'string' && app.stats.lastError.trim()
            ? { lastError: app.stats.lastError.trim().slice(0, 200) } : {}),
        }
      : undefined
    next[app.id] = {
      id: app.id,
      name: typeof app.name === 'string' && app.name.trim() ? app.name.trim() : app.id,
      processes,
      ...(windowClasses.length ? { windowClasses } : {}),
      ...(Number.isFinite(Number(app.version)) && Number(app.version) > 0 ? { version: Number(app.version) } : {}),
      ...(typeof app.scriptSha256 === 'string' && /^[0-9a-fA-F]{64}$/.test(app.scriptSha256.trim())
        ? { scriptSha256: app.scriptSha256.trim().toLowerCase() }
        : {}),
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
    // 共用宿主（ApplicationFrameHost.exe）上的专用脚本只属于某个具体 UWP 应用，
    // 仅凭进程/窗口类无法区分，忽略它并改走按标题隔离的通用 inspect，避免跨应用误用脚本。
    if (isSharedWindowHost(proc) && app.processes.some(isSharedWindowHost)) return false
    const processHit = app.processes.some(item => normalizeProcess(item) === proc)
    if (!processHit) return false
    if (!app.windowClasses?.length || !cls) return true
    return app.windowClasses.some(item => item.toLowerCase() === cls)
  })
}

const CN_COUNT_NUMERALS: Record<string, number> = {
  一: 1, 二: 2, 两: 2, 三: 3, 四: 4, 五: 5, 六: 6, 七: 7, 八: 8, 九: 9, 十: 10,
}

/** 解析阿拉伯数字或「一~九十九」中文数字；无法解析返回 undefined。 */
function parseCountToken(token: string): number | undefined {
  const normalized = token
    .replace(/[０-９]/g, ch => String.fromCharCode(ch.charCodeAt(0) - 0xFEE0))
    .trim()
  if (/^\d+$/.test(normalized)) {
    const value = Number(normalized)
    return value > 0 ? value : undefined
  }
  if (normalized === '十') return 10
  if (/^十[一二三四五六七八九]$/.test(normalized)) return 10 + (CN_COUNT_NUMERALS[normalized[1]] ?? 0)
  if (/^[一二两三四五六七八九]十$/.test(normalized)) return (CN_COUNT_NUMERALS[normalized[0]] ?? 0) * 10
  if (/^[一二两三四五六七八九]十[一二三四五六七八九]$/.test(normalized)) {
    return (CN_COUNT_NUMERALS[normalized[0]] ?? 0) * 10 + (CN_COUNT_NUMERALS[normalized[2]] ?? 0)
  }
  if (normalized.length === 1 && CN_COUNT_NUMERALS[normalized] !== undefined) return CN_COUNT_NUMERALS[normalized]
  return undefined
}

/**
 * 从语音转写指令里提取「最近 N 条」的数量：任务书示例 args 需要覆盖脚本默认值
 * （例如指令说「最近 2 条」时不能沿用 readGroup 默认的 limit=10）。
 */
export function extractRequestedMessageCount(instruction: string): number | undefined {
  const text = (instruction ?? '').replace(/\s+/g, '')
  if (!text) return undefined
  const patterns = [
    /(?:最近|最新|前)\s*([0-9０-９一二两三四五六七八九十]+)\s*(?:条|个|则|封|句)/,
    /([0-9０-９一二两三四五六七八九十]+)\s*(?:条|则|封)\s*(?:最新|最近)?\s*(?:消息|聊天|记录)/,
    /(?:读取|读|查看|看看|看下|看一下|看|取|列|拉)\s*(?:最近|最新)?\s*([0-9０-９一二两三四五六七八九十]+)\s*(?:条|则|封)/,
  ]
  for (const pattern of patterns) {
    const match = pattern.exec(text)
    const value = match ? parseCountToken(match[1]) : undefined
    if (value !== undefined && value >= 1 && value <= 50) return value
  }
  return undefined
}

/** 从命令 usage（`recent-messages <chat> [limit=3]`）生成带占位符的示例 args，避免任务书给空 args 误导本地小模型。 */
function exampleArgsFor(command: WindowCliCommandInfo, instruction = ''): Record<string, unknown> {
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
  const requested = extractRequestedMessageCount(instruction)
  if (requested !== undefined) {
    for (const key of ['limit', 'count', 'size']) {
      if (key in args) args[key] = requested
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
  instruction = '',
  preferredCommand?: string,
  intentHint?: WindowCliIntent,
  options?: { app?: WindowCliAppInfo; preferredArgs?: Record<string, string | number | boolean> },
): string {
  const app = options?.app ?? findWindowCliApp(processName, windowClass)
  if (!app) return ''
  // 控制类指令（清空/点击/滚动等）常含「内容/列表」等只读词面，不能交给 inferWindowCliIntent 判成 read，
  // 否则教师命中的控制命令（如记事本 clear-document）会被当成写命令过滤掉，回退推荐 inspect：
  // 实测「把记事本当前的内容清空掉」任务书因此推荐了 inspect，本地模型照做后白跑一轮。
  const controlInstruction = isWindowCliControlInstruction(instruction)
  const intent = intentHint && intentHint !== 'unknown'
    ? intentHint
    : controlInstruction ? 'unknown' : inferWindowCliIntent(instruction)
  // 教师卡命中当前任务时，优先推荐大模型验证过的命令（小模型跟着示范走，不被词面启发式带偏）；
  // 写任务不能推荐只读课程，读任务不能推荐写命令，避免任务书自相矛盾；控制任务只接受非只读命令。
  const preferred = preferredCommand
    ? app.commands.find(command => command.name === preferredCommand
      && (controlInstruction ? command.risk !== 'read'
        : intent === 'write' ? command.risk === 'write' : intent === 'read' ? command.risk !== 'write' : true))
    : undefined
  const recommended = preferred ?? pickWindowCliCommand(app, instruction, intent)
  const teacherPick = Boolean(preferred && recommended === preferred)
  const ordered = recommended
    ? [recommended, ...app.commands.filter(command => command.name !== recommended.name)]
    : [...app.commands]
  const version = app.version ? ` v${app.version}` : ''
  const genericInspect = isGenericInspectApp(app)
  const verified = app.verified && !genericInspect ? '，已通过自测' : ''
  const stats = app.stats
  const usageStats = stats
    ? `，成功调用 ${stats.ok} 次${stats.fails > 0
      ? `，失败 ${stats.fails} 次${stats.lastError ? `（最近错误：${clip(stats.lastError, 60)}）` : ''}`
      : ''}`
    : ''
  const hasWriteCommand = app.commands.some(command => command.risk === 'write')
  const needsWriteScript = intent === 'write' && !hasWriteCommand
  const exampleCommand = recommended ?? (needsWriteScript ? undefined : ordered[0])
  const teacherArgs = options?.preferredArgs && Object.keys(options.preferredArgs).length
    ? options.preferredArgs
    : undefined
  const templateArgs = exampleCommand ? exampleArgsFor(exampleCommand, instruction) : {}
  // 教师卡里的文本参数已脱敏为 <文本>：任务书示例换回占位符，让小模型从用户指令提取真实文本而不是照抄 <文本>。
  const exampleArgs = exampleCommand
    ? (teacherArgs
      ? Object.fromEntries(Object.entries(teacherArgs).map(([key, value]) => [
          key,
          value === '<文本>' && typeof templateArgs[key] === 'string' ? templateArgs[key] : value,
        ]))
      : templateArgs)
    : {}
  const requestedCount = extractRequestedMessageCount(instruction)
  // 「必须填好 args」只对带必填参数的命令成立；无参命令（settings-items/clear-document 等）与
  // 本地模式「args 传 {}」矛盾，反而诱导 1.7B 臆造参数。
  const hasRequiredArgs = Boolean(exampleCommand && /<[A-Za-z_][\w]*>/.test(exampleCommand.usage))
  // ASR/会话名提示只对带会话或文本参数的命令有意义（群名/正文）；无参只读命令注入只会干扰小模型。
  const hasTextArgCommand = app.commands.some(command => /<(?:chat|text|message|content|input|body|reply)(?:\b|=|\s|>)/i.test(command.usage))
  const lines = [
    `🪟 窗口专用 CLI（优先使用）：mcp__cua_driver__window_cli 已为当前窗口注册 ${app.name}${version}${verified}${usageStats}；`
      + `调用时传 pid=${pid}、window_id=${windowId}（可省略，代理会按已注册窗口自动匹配）。`,
    ...ordered.map(command => {
      const usage = command.usage.toLowerCase().startsWith(command.name.toLowerCase())
        ? command.usage
        : `${command.name} ${command.usage}`.trim()
      const star = recommended && command.name === recommended.name ? '★ ' : ''
      return `- ${star}${usage}（${RISK_LABEL[command.risk]}）：${command.description}`
    }),
    recommended
      ? `推荐命令：${recommended.name}（${teacherPick ? '教师示范命中当前任务' : '按当前用户指令匹配'}${recommended.risk === 'write' ? '；写操作，调用会请求用户确认' : ''}）。`
      : '',
    needsWriteScript
      ? '⚠ 当前窗口没有可完成发送/输入任务的写命令：本地小模型不要调用只读命令凑答案，直接停止并说明卡点交给远端模型。'
        + '\n写脚本模板（远端模型一次保存即可，不传 run）：module.exports = { sendChat: async (args, ctx) => ctx.sendChatMessage(String(args.chat || "").trim(), String(args.text || "")) }；'
        + ' commands:[{name:"send-chat", handler:"sendChat", risk:"write", args:[{name:"chat",type:"string",required:true},{name:"text",type:"string",required:true}], description:"向指定会话发送文本"}]；保存后调用 send-chat 一次（会请用户确认）。'
      : `调用示例：mcp__cua_driver__window_cli({ command: "${exampleCommand?.name ?? 'recent-messages'}", args: ${JSON.stringify(exampleArgs)}, pid: ${pid}, window_id: ${windowId} })。`,
    requestedCount !== undefined
      ? `用户指令要求 ${requestedCount} 条：示例 args 的 limit/count 已按 ${requestedCount} 给出，直接用，不要沿用脚本默认值；如果你改过参数重试，最终答复只能引用最后一次返回的文字。`
      : '',
    needsWriteScript || !hasRequiredArgs
      ? ''
      : '第一次调用就必须填好 args（必填参数从用户指令提取，例如会话名/接收人/发送内容；不能传空 {}）；脚本内部已安全处理「已打开的会话不重复点击」，无需手动再点。',
    hasTextArgCommand
      ? '语音识别（ASR）名称提示：用户指令来自语音转写，群名/联系人名可能有同音错字、漏字、多空格或口头语。把指令中的名称按原样填入 chat 即可；若脚本返回「未找到/多个相近」并列出候选标题，请用你的语言理解判断哪个最像用户说的目标，把 chat 换成候选原名重试一次；若多个候选都像或拿不准，写操作（发送/输入）必须先向用户确认，不要硬猜。若脚本报未找到 Pane（默认 Pane 名只适用于 QQ；当前可能是其他应用或非聊天窗口），不要猜测 Pane 名或重写脚本，直接停止并说明卡点，交给远端模型处理。'
      : '',
    intent === 'write' && hasWriteCommand
      ? '写任务：直接调用★推荐写命令一次并等待用户确认；命令返回已包含写入/发送后的界面文本，拿到返回立即结束并逐字引用含刚才输入/发送内容的返回行作为「已核验：…」，不要再调用 inspect 或其他命令复查。'
      : '这些命令是已验证的窗口脚本，一次调用即完成读取/定位/核验，返回文字就是最终证据；'
        + '命令失败时按返回的错误提示调整参数一次（例如从候选里换完整会话名）；本地小模型遇到缺少参数或失败最多重试一次，仍失败就立即停止并说明卡点，交给远端模型接管。',
  ].filter(Boolean)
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
  callArgs?: Record<string, unknown>,
): { required: boolean; reason?: string } {
  if (command.trim().toLowerCase() === 'inspect') return { required: false }
  const matches = findCommand(appKey, command)
  if (!matches.length) {
    const label = [appKey, command].filter(Boolean).join('.') || '未知命令'
    return { required: true, reason: `未登记的窗口 CLI 命令：${label}` }
  }
  const write = matches.find(item => item.command.risk === 'write')
  if (write) {
    const inner = callArgs?.args && typeof callArgs.args === 'object' && !Array.isArray(callArgs.args)
      ? callArgs.args as Record<string, unknown>
      : {}
    const details = Object.entries(inner)
      .filter(([, value]) => ['string', 'number', 'boolean'].includes(typeof value))
      .map(([key, value]) => `${key}=${clip(String(value), 40)}`)
      .slice(0, 4)
      .join(' ')
    return {
      required: true,
      reason: `窗口 CLI 写操作：${write.app.name} ${write.command.usage}${details ? `（${details}）` : ''}`,
    }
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

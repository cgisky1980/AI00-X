/**
 * 岛内 Computer Use 的纯策略函数（P2.1 / P2.2 / P2.3）。
 *
 * 抽成无依赖模块：这里只做「按名字/参数/指令算出一个数或一个布尔」，不碰 store、
 * 不碰 Tauri、不碰 dsh。这样超时表与审批分级可以被单测直接钉住，不依赖运行时。
 */

/** 单个调用占用工作流的上限（P2.1：任何工具都不得超过 30s）。 */
export const TOOL_OCCUPANCY_CAP_MS = 30_000

/** 单轮界面操作最多允许的工具调用次数：超过视为陷入重复操作，立即停止。 */
export const MAX_CUA_TOOL_CALLS = 30

/**
 * 工作流总超时：按窗口进程与指令复杂度估算，上限 5 分钟。
 *
 * Office 启动慢、浏览器导航有等待、IDE 操作偏长；「安装/下载」与「搜索全部」再加权，
 * 多步指令再加 20%。
 *
 * 两处刻意为之：
 * - PowerPoint 的进程名是 `POWERPNT.EXE`，不是 `powerpoint`，必须单独列进 Office 档，
 *   否则 Office 窗口拿不到 ≥240s 的判据。
 * - 目标窗口已经是浏览器时，「打开/启动」是导航而不是拉起进程，浏览器档的 ×1.3
 *   已经覆盖导航等待，不再叠加启动权重——否则「打开首页」会算出 234s，
 *   直接违反 P2.2「简单浏览器导航 ≤160s」的判据。安装/下载在任何进程下都仍加权。
 */
export function calculateWorkflowTimeout(instruction: string, processName: string): number {
  const isOffice = /excel|winword|word|powerpnt|powerpoint|outlook|office/i.test(processName)
  const isBrowser = /chrome|firefox|edge|browser/i.test(processName)
  let multiplier = 1
  if (isOffice) multiplier = 2
  else if (isBrowser) multiplier = 1.3
  else if (/vscode|idea|studio/i.test(processName)) multiplier = 1.5
  if (/安装|下载/.test(instruction)) multiplier *= 1.5
  else if (!isBrowser && /启动|打开/.test(instruction)) multiplier *= 1.5
  if (/搜索|查找/.test(instruction) && /所有|全部/.test(instruction)) multiplier *= 1.4
  if (instruction.split(/[，。；]/).filter(step => step.trim()).length > 3) multiplier *= 1.2
  return Math.min(Math.round(120_000 * multiplier), 300_000)
}

/** 单个工具的超时预算：观察类 15s、交互类 10s、命令类 30s、导航类 20s。 */
export function calculateToolTimeout(name: string): number {
  if (/get_window_state|verify_state|get_desktop_state|snapshot|screenshot|read_document/i.test(name)) return 15_000
  if (/click|type|fill|scroll|move|shortcut|hotkey|press_key|drag|set_value/i.test(name)) return 10_000
  if (/run_steps/i.test(name)) return 20_000
  if (/powershell|pwsh|cmd|shell|run_command/i.test(name)) return 30_000
  if (/navigate|open|goto|launch/i.test(name)) return 20_000
  return 15_000
}

/** 工具名的可读写法：`mcp__server__tool` → `server · tool`。 */
export function friendlyTool(name: string): string {
  const parts = name.split('__')
  if (parts.length >= 3) return `${parts[1]} · ${parts.slice(2).join('__')}`
  return name || '工具'
}

export function parseArgs(raw: unknown): Record<string, unknown> {
  if (raw && typeof raw === 'object') return raw as Record<string, unknown>
  if (typeof raw !== 'string' || !raw.trim()) return {}
  try {
    const parsed = JSON.parse(raw) as unknown
    return parsed && typeof parsed === 'object' ? parsed as Record<string, unknown> : {}
  } catch {
    return {}
  }
}

function pickText(args: Record<string, unknown>, keys: string[]): string {
  for (const key of keys) {
    const value = args[key]
    if (typeof value === 'string' && value.trim()) return value.trim()
    if (typeof value === 'number' && Number.isFinite(value)) return String(value)
  }
  return ''
}

function shorten(text: string, max = 24): string {
  const chars = Array.from(text.replace(/\s+/g, ' ').trim())
  return chars.length > max ? `${chars.slice(0, max).join('')}…` : chars.join('')
}

/** 把一次工具调用翻成岛上一句话（只取关键参数，不回显长文本）。 */
export function toolSummary(name: string, args: Record<string, unknown>): string {
  const tool = name.split('__').at(-1) ?? name
  if (/screenshot|get_desktop_state/i.test(tool)) return '已截图'
  if (/get_window_state|verify_state|snapshot|read_document/i.test(tool)) return '已读取界面内容'
  if (/list_windows/i.test(tool)) return '已列出窗口'
  if (/list_apps/i.test(tool)) return '已列出应用'
  if (/list_processes/i.test(tool)) return '已列出进程'
  if (/run_steps/i.test(tool)) {
    const steps = Array.isArray(args.steps) ? args.steps.length : 0
    return steps ? `已执行 ${steps} 步操作` : '已执行操作步骤'
  }
  if (/click/i.test(tool)) {
    const target = shorten(pickText(args, ['elementText', 'text', 'name', 'label', 'title', 'target']))
    return target ? `已点击「${target}」` : '已点击'
  }
  if (/type|fill|set_value/i.test(tool)) {
    const text = shorten(pickText(args, ['text', 'value', 'input']))
    return text ? `已输入「${text}」` : '已输入文字'
  }
  if (/shortcut|hotkey|key|press/i.test(tool)) {
    const keys = shorten(pickText(args, ['keys', 'key', 'shortcut', 'combo']))
    return keys ? `已按 ${keys}` : '已按快捷键'
  }
  if (/scroll/i.test(tool)) return '已滚动'
  if (/drag/i.test(tool)) return '已拖动'
  if (/move/i.test(tool)) return '已移动指针'
  if (/wait/i.test(tool)) return '已等待界面响应'
  if (/navigate|goto|open|launch/i.test(tool)) {
    const url = shorten(pickText(args, ['url', 'target', 'app', 'name']), 40)
    return url ? `已打开 ${url}` : '已打开页面'
  }
  if (/powershell|pwsh|cmd|shell|run_command/i.test(tool)) return '已执行命令'
  if (/run_script/i.test(tool)) return '已执行脚本'
  return `已完成 ${friendlyTool(name)}`
}

interface ParsedStep { tool: string; args: Record<string, unknown> }

/** 解析 `run_steps` 的三种步进写法：{tool,args}、{tool,...参数}、{<tool>: 参数}。 */
function parsedSteps(args: Record<string, unknown>): ParsedStep[] {
  const steps = Array.isArray(args.steps) ? args.steps : []
  const out: ParsedStep[] = []
  for (const raw of steps) {
    if (!raw || typeof raw !== 'object') continue
    const step = raw as Record<string, unknown>
    let nestedTool = typeof step.tool === 'string' ? step.tool : ''
    let nestedArgs: Record<string, unknown> = step.args && typeof step.args === 'object' ? step.args as Record<string, unknown> : step
    if (!nestedTool) {
      const key = Object.keys(step).find(name => /^(?:click|double_click|right_click|set_value|type_text|press_key|hotkey|scroll|drag|move_cursor)$/i.test(name))
      if (!key) continue
      nestedTool = key
      nestedArgs = step[key] && typeof step[key] === 'object' ? step[key] as Record<string, unknown> : {}
    }
    out.push({ tool: nestedTool, args: nestedArgs })
  }
  return out
}

function clickPhrase(verb: string, args: Record<string, unknown>): string {
  const target = shorten(pickText(args, ['elementText', 'text', 'name', 'label', 'title', 'target']))
  return target ? `${verb}「${target}」` : `${verb}界面上的控件`
}

const SAFE_TOOL = /(?:^|__)(?:get_window_state|verify_state|get_desktop_state|get_accessibility_tree|get_screen_size|get_cursor_position|snapshot|browser_snapshot|read_document|screenshot|list_windows|list_apps|list_processes|get_title|get_url|wait_for)$/i
const HIGH_RISK_TOOL = /(?:^|__)(?:powershell|pwsh|cmd|shell|run_command|run_script|file_delete|file_write|registry|browser_eval|eval)/i
const DANGER_WORDS = ['delete', 'remove', 'uninstall', 'format', 'erase', '删除', '卸载', '格式化', '清空']
const SENSITIVE_FIELD = /password|passwd|密码|credit|card|银行卡|身份证|secret|token/i

/** 把批量步骤串成口语顺序：先…然后…最后…（不含开头的「先」，由语气模板补）。 */
function joinStepPhrases(parts: string[]): string {
  if (!parts.length) return '操作一下界面'
  if (parts.length === 1) return parts[0]
  if (parts.length === 2) return `${parts[0]}，然后${parts[1]}`
  const middle = parts.slice(0, -1).map((part, index) => index === 0 ? part : `接着${part}`)
  return `${middle.join('，')}，最后${parts.at(-1)}`
}

/**
 * 动作短语（口语动词开头，不含「正在」/主语/语气词），只取能朗读的关键参数。
 * 用于界面 waiting 展示和重复操作判定；语音播报由 `toolNarration` 再包一层自然语气。
 */
export function toolActionLabel(name: string, args: Record<string, unknown>): string {
  const tool = name.split('__').at(-1) ?? name
  if (/run_steps/i.test(tool)) {
    return joinStepPhrases(parsedSteps(args).map(step => toolActionLabel(step.tool, step.args)).filter(Boolean))
  }
  if (/screenshot|get_desktop_state/i.test(tool)) return '看一下桌面'
  if (/get_window_state|verify_state|snapshot|read_document/i.test(tool)) {
    return /verify_state/i.test(tool) ? '核对一下结果' : '看一下窗口内容'
  }
  if (/list_windows/i.test(tool)) return '找一下窗口'
  if (/list_apps/i.test(tool)) return '看看开了哪些应用'
  if (/list_processes/i.test(tool)) return '查一下后台进程'
  if (/double_click/i.test(tool)) return clickPhrase('双击', args)
  if (/right_click/i.test(tool)) return clickPhrase('右键点一下', args)
  if (/click/i.test(tool)) return clickPhrase('点一下', args)
  if (/type|fill|set_value/i.test(tool)) {
    const field = pickText(args, ['fieldType', 'name', 'label', 'placeholder', 'selector'])
    if (SENSITIVE_FIELD.test(field)) return '填一下敏感信息'
    const text = shorten(pickText(args, ['text', 'value', 'input']), 30)
    return text ? `输入「${text}」` : '输入文字'
  }
  if (/shortcut|hotkey/i.test(tool)) {
    const keys = shorten(pickText(args, ['keys', 'key', 'shortcut', 'combo']))
    return keys ? `按一下快捷键 ${keys}` : '按一下快捷键'
  }
  if (/press_key|key|press/i.test(tool)) {
    const keys = shorten(pickText(args, ['key', 'keys', 'shortcut', 'combo']))
    return keys ? `按一下 ${keys}` : '按一下键'
  }
  if (/scroll/i.test(tool)) return '滚动一下界面'
  if (/drag/i.test(tool)) return '拖一下界面内容'
  if (/move/i.test(tool)) return '移动一下指针'
  if (/wait/i.test(tool)) return '等界面响应一下'
  if (/navigate|goto|open|launch/i.test(tool)) {
    const target = shorten(pickText(args, ['url', 'target', 'app', 'name']), 40)
    return target ? `打开 ${target}` : '打开页面'
  }
  if (/powershell|pwsh|cmd|shell|run_command/i.test(tool)) return '执行一下命令'
  if (/run_script/i.test(tool)) return '跑一下脚本'
  return `执行 ${friendlyTool(name)}`
}

/**
 * 语音口述的风格模板：按步数轮换「先… / 接下来… / 然后… / 现在我… / 接着…」，
 * 像助手边操作边说话，而不是每一步都念「正在…」。
 */
const STEP_OPENERS: ReadonlyArray<(label: string) => string> = [
  label => `好，我先${label}。`,
  label => `嗯，接下来${label}。`,
  label => `然后${label}。`,
  label => `好，现在我${label}。`,
  label => `接着${label}。`,
  label => `我${label}。`,
]

/** 语音口述：把一次工具调用说成自然的一句话；step 为本轮已完成的步数（用来轮换语气）。 */
export function toolNarration(name: string, args: Record<string, unknown>, step = 0): string {
  const label = toolActionLabel(name, args)
  const sequenced = /(?:，然后|，接着|，最后)/.test(label)
  let index = Math.max(0, step) % STEP_OPENERS.length
  // 批量步骤本身已带「然后/接着/最后」，避开再叠加一个「然后」，免得一句话里两个然后。
  if (sequenced && index === 2) index = 1
  return STEP_OPENERS[index](label)
}

/**
 * cua-driver 的「后台通道不支持该输入，请改前台重试」是能力提示，不是动作失败。
 * 宿主不能把它当作失败播报/写入 trace.error，否则用户会看到「明明输入成功却说失败」。
 */
export function isDeliveryHint(text: string): boolean {
  return /(?:Background delivery is not available|background_unavailable|Retry this action with delivery_mode:\s*"?foreground|foreground_fallback|Retry with delivery_mode:\s*"?foreground)/i.test(text)
}

/**
 * 从后台投递失败回执里解析窗口类与事件类型。
 *
 * 例：`Background delivery is not available for target window class
 * 'Chrome_WidgetWin_1' on this event kind (text_input)` → `{ windowClass: 'Chrome_WidgetWin_1', eventKind: 'text_input' }`。
 * 宿主按「窗口类 + 事件类型」记住该能力，下次对同一类窗口直接走前台。
 */
export function parseDeliveryHint(text: string): { windowClass?: string; eventKind?: string } | undefined {
  if (!isDeliveryHint(text)) return undefined
  const hit = /target window class ['"]([^'"]+)['"][^()\n]*\(([^)]+)\)/i.exec(text)
  if (!hit) return {}
  const windowClass = hit[1].trim()
  const eventKind = hit[2].trim().toLowerCase().replace(/\s+/g, '_')
  return { ...(windowClass ? { windowClass } : {}), ...(eventKind ? { eventKind } : {}) }
}

/** 后台投递事件类型的中文叫法（播报与记忆说明共用）。 */
export function deliveryEventLabel(eventKind?: string): string {
  switch (eventKind) {
    case 'text_input': return '输入文字'
    case 'mouse_scroll': return '滚动'
    case 'mouse_click': return '点击'
    case 'key':
    case 'keyboard':
    case 'key_input':
      return '按键'
    default:
      return eventKind ? `操作（${eventKind}）` : '操作'
  }
}

/** 后台投递不可用时该用哪种前台写法（写进软件操作档案的结论）。 */
export function deliveryForegroundAdvice(eventKind?: string): string {
  switch (eventKind) {
    case 'text_input':
      return '输入文字请直接 type_text（或 run_steps 对应步骤）传 delivery_mode:"foreground"，不要在后台失败后再重试'
    case 'mouse_scroll':
      return '滚动请直接 scroll（或 run_steps 对应步骤）传 delivery_mode:"foreground"；run_steps 也可在顶层设 "foreground_fallback": true'
    default:
      return '这类动作请直接传 delivery_mode:"foreground"（run_steps 可在对应步骤传或在顶层设 "foreground_fallback": true）'
  }
}

export type CuaLessonKind = 'capability' | 'success' | 'failure'
export interface CuaProfileLesson {
  /** 归一化唯一键：同一结论重复出现只累加确认次数。 */
  key: string
  kind: CuaLessonKind
  /** 给模型看的一句话结论（简短、可直接执行）。 */
  text: string
  /** 该结论被确认/遇到的次数。 */
  hits: number
  updatedAt: number
}
export interface CuaProfileRun {
  at: number
  ok: boolean
  instruction: string
  outcome: string
}
export interface CuaAppProfile {
  processName: string
  /** 窗口类名：与进程名一起唯一确定一种「窗口类型」档案（QQ.exe 与微信互不混用）。 */
  windowClass: string
  updatedAt: number
  lessons: CuaProfileLesson[]
  runs: CuaProfileRun[]
  /** 本地纯文本（无截图）UIA-only 试行统计：用来判断以后能否只靠 UIA 树完成。 */
  localUia?: { attempts: number; ok: number; fallback: number }
}

const PROFILE_LESSON_LIMIT = 8
const PROFILE_RUN_LIMIT = 5
const LESSON_WEIGHT: Record<CuaLessonKind, number> = { capability: 0, success: 1, failure: 2 }

/** 把一条经验并入软件档案：同 key 去重计数，按「能力限制 > 成功做法 > 失败教训」保留前 8 条。 */
export function mergeProfileLesson(
  profile: CuaAppProfile,
  lesson: { key: string; kind: CuaLessonKind; text: string },
  now: number,
): CuaAppProfile {
  const existing = profile.lessons.find(item => item.key === lesson.key)
  const lessons = existing
    ? profile.lessons.map(item => item.key === lesson.key
      ? { ...item, kind: lesson.kind, text: lesson.text, hits: item.hits + 1, updatedAt: now }
      : item)
    : [...profile.lessons, { ...lesson, hits: 1, updatedAt: now }]
  const kept = [...lessons].sort((a, b) =>
    LESSON_WEIGHT[a.kind] - LESSON_WEIGHT[b.kind] || b.hits - a.hits || b.updatedAt - a.updatedAt
  ).slice(0, PROFILE_LESSON_LIMIT)
  return { ...profile, lessons: kept, updatedAt: now }
}

/** 记录一轮任务结果（成功/未成 + 一句话结果），只保留最近 5 条。 */
export function mergeProfileRun(
  profile: CuaAppProfile,
  run: { ok: boolean; instruction: string; outcome: string },
  now: number,
): CuaAppProfile {
  const clip = (text: string, max: number) => {
    const value = text.replace(/\s+/g, ' ').trim()
    const chars = Array.from(value)
    return chars.length > max ? `${chars.slice(0, max).join('')}…` : value
  }
  return {
    ...profile,
    updatedAt: now,
    runs: [...profile.runs, {
      at: now,
      ok: run.ok,
      instruction: clip(run.instruction, 48),
      outcome: clip(run.outcome, 96),
    }].slice(-PROFILE_RUN_LIMIT),
  }
}

/**
 * 把某软件的操作档案压成任务书里的一段「类似 Skill 的经验」。
 *
 * 只注入已经沉淀下来的结论与最近成败记录，让界面代理下一次避开已知坑、
 * 复用已验证做法；没有档案时返回空串（任务书不出现这一段）。
 */
export function formatAppProfileNote(profile: CuaAppProfile | undefined): string {
  if (!profile) return ''
  const lessons = [...profile.lessons]
    .sort((a, b) => LESSON_WEIGHT[a.kind] - LESSON_WEIGHT[b.kind] || b.hits - a.hits || b.updatedAt - a.updatedAt)
    .slice(0, PROFILE_LESSON_LIMIT)
  const runs = [...profile.runs].sort((a, b) => b.at - a.at).slice(0, 2)
  if (!lessons.length && !runs.length) return ''
  const target = [profile.processName, profile.windowClass].filter(Boolean).join(' · ')
  const parts = [`软件操作档案（${target}，按窗口类型独立沉淀并持续更新，类似该软件的操作 Skill；仅供参考，与当前界面不符时以当前观察为准；若其中记录某个事件不支持后台投递，则直接按记录走前台，优先于默认「先试后台」规则）：`]
  if (lessons.length) parts.push(...lessons.map(item => `- ${item.text}${item.hits > 1 ? `（已确认 ${item.hits} 次）` : ''}`))
  if (profile.localUia && profile.localUia.attempts > 0) {
    const stat = profile.localUia
    parts.push(`本地文本模型（无截图）UIA-only 试行统计：尝试 ${stat.attempts} 次，成功 ${stat.ok} 次，回退远端 ${stat.fallback} 次`)
  }
  if (runs.length) {
    parts.push('最近操作记录：')
    for (const run of runs) parts.push(`- ${run.ok ? '成功' : '未成功'}：${run.instruction}${run.outcome ? ` → ${run.outcome}` : ''}`)
  }
  return parts.join('\n')
}

/**
 * `run_steps` 回执里已经成功执行的步数：用于区分「整批失败」和「部分步骤已生效」，
 * 后者不能整步播报成失败，否则用户会看到前面步骤明明生效了却说失败。
 */
export function runStepsOkCount(text: string): number {
  const done = /run_steps:\s*(\d+)\s*\/\s*\d+\s+steps ok/i.exec(text)
  if (done) return Number(done[1])
  const before = /step \d+ of \d+ failed;\s*(\d+)\s+step\(s\) ran before it/i.exec(text)
  return before ? Number(before[1]) : 0
}

/**
 * 是否是「停止界面操作」的口令。
 *
 * 覆盖「停止」「停止操作」「操作要停止」「把操作停下来」「取消」「算了」以及
 * 语音里常见的重复强调（「停停停」「停下停下」「别弄了别弄了」「快停下」）；
 * 「停止播报」不算（那是停语音播报，不是停界面操作）。
 */
const CUA_STOP_POLITE = '(?:你|您|请|先|快|赶快|赶紧|马上|立刻|立即|快点|给我|帮我|麻烦|把|将|可以|能不能|能)*'
const CUA_STOP_OBJECT = '(?:这个|当前的?|现在的?|界面的?)?(?:界面)?(?:操作|任务)?'
const CUA_STOP_VERB = '(?:停止|停下来|停下|停一下|停掉|暂停|住手|取消掉|取消|算了|别操作了|不要操作了|别弄了|不要弄了|别动了|不要动了|别点了|不要点了|别弄|别点|别动|停)'
const CUA_STOP_UNIT = `${CUA_STOP_POLITE}${CUA_STOP_OBJECT}(?:要|快|赶紧|马上|立即)?${CUA_STOP_VERB}(?:一下|这个|该|界面|操作|任务)*`
const CUA_STOP_RE = new RegExp(`^(?:${CUA_STOP_UNIT})+(?:吧|啊|呀|了|嘛|吗|好吗|行吗|好不好)*$`)

export function isCuaStopCommand(text: string): boolean {
  const normalized = text.trim().replace(/[\s]+/g, '').replace(/[，,。.!！？?、;；:：~～…]+/g, '')
  if (!normalized || /播报/.test(normalized)) return false
  return CUA_STOP_RE.test(normalized)
}

/**
 * 审批分级：只读与普通交互自动放行；改系统、危险点击、敏感字段输入必须由人确认。
 *
 * 宿主无法重放单个工具，所以「自动放行」只针对可逆动作；
 * 删除类点击与敏感输入即使工具本身是 click/type 也要拦下。
 * `run_steps` 是 Cua Driver 的批量动作入口，按其中每个子步骤逐个套用同一套分级。
 */
export function requiresApproval(
  toolName: string,
  args: Record<string, unknown>,
  reason?: string,
): { required: boolean; reason?: string } {
  if (SAFE_TOOL.test(toolName)) return { required: false }
  if (HIGH_RISK_TOOL.test(toolName)) {
    return { required: true, reason: reason || `${friendlyTool(toolName)} 可能修改系统` }
  }
  if (/(?:^|__)run_steps$/i.test(toolName)) {
    for (const step of parsedSteps(args)) {
      const decision = requiresApproval(step.tool, step.args)
      if (decision.required) {
        return {
          required: true,
          reason: decision.reason ? `批量操作：${decision.reason}` : '批量操作包含需确认的步骤',
        }
      }
    }
    return { required: false }
  }
  if (/click/i.test(toolName)) {
    const element = pickText(args, ['elementText', 'text', 'name', 'label', 'title']).toLowerCase()
    if (DANGER_WORDS.some(word => element.includes(word))) {
      return { required: true, reason: `点击「${shorten(element)}」按钮` }
    }
  }
  if (/type|fill|set_value/i.test(toolName)) {
    const field = pickText(args, ['fieldType', 'name', 'label', 'placeholder', 'selector'])
    if (SENSITIVE_FIELD.test(field)) return { required: true, reason: '在敏感字段输入内容' }
  }
  return { required: false }
}

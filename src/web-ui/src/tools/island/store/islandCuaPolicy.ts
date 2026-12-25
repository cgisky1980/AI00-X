/**
 * 岛内 Computer Use 的纯策略函数（P2.1 / P2.2 / P2.3）。
 *
 * 抽成无依赖模块：这里只做「按名字/参数/指令算出一个数或一个布尔」，不碰 store、
 * 不碰 Tauri、不碰 dsh。这样超时表与审批分级可以被单测直接钉住，不依赖运行时。
 */

import { windowCliActionText, windowCliApproval } from './windowCliCatalog'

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
  // 窗口 CLI 脚本内部可串行多次 cua 调用（引擎上限 25 秒），预算需覆盖完整脚本执行；
  // 视觉回退截图/坐标动作也走同一条 cua 通道，给同样的 30s 预算。
  if (/(?:window_cli(?:_save_script)?|window_vision)$/i.test(name)) return 30_000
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

export interface ApprovalTargetSnapshot {
  windowId: string
  processName: string
  processId?: number
  title: string
}

export interface ApprovalTargetDrift {
  /** 目标状态发生变化（含窗口不可用），原批准应失效。 */
  changed: boolean
  /** 目标窗口或进程已不可用（关闭/句柄或进程变化），不能继续执行。 */
  gone: boolean
  summary?: string
}

function normalizeTargetTitle(title: string): string {
  return String(title ?? '').replace(/\s+/g, ' ').trim()
}

/**
 * 审批返回后的目标复核（方案 §4.2「审批返回后一律复核，目标变化使原批准失效」）：
 * - 目标窗口无法读取、句柄或进程变化：视为原目标已不可用（gone）；
 * - 同一窗口的标题变化（如记事本出现未保存标记「*」、Chrome 活动标签页标题改变）：
 *   视为目标状态已变（changed），原批准失效，应带差异重新确认。
 */
export function approvalTargetDrift(
  before: ApprovalTargetSnapshot,
  after: ApprovalTargetSnapshot | null | undefined,
): ApprovalTargetDrift {
  if (!after) {
    return { changed: true, gone: true, summary: '目标窗口已关闭或无法读取' }
  }
  const beforePid = typeof before.processId === 'number' ? before.processId : undefined
  const afterPid = typeof after.processId === 'number' ? after.processId : undefined
  if (
    after.windowId !== before.windowId
    || after.processName !== before.processName
    || (beforePid !== undefined && afterPid !== undefined && beforePid !== afterPid)
  ) {
    return {
      changed: true,
      gone: true,
      summary: `目标窗口或进程已变化（${before.processName} → ${after.processName}）`,
    }
  }
  const beforeTitle = normalizeTargetTitle(before.title)
  const afterTitle = normalizeTargetTitle(after.title)
  if (beforeTitle !== afterTitle) {
    return {
      changed: true,
      gone: false,
      summary: `窗口标题已从「${shorten(beforeTitle, 32)}」变为「${shorten(afterTitle, 32)}」`,
    }
  }
  return { changed: false, gone: false }
}

/**
 * 归一化界面状态快照：去掉 cua-driver 每次读取都会变化的元数据（snapshot_id、ui_tree_revision、
 * element_token 说明行、失效快照提示行），只保留界面状态本身。否则每次快照都不同，
 * 审批复核会永远判定「状态已变化」而陷入重新确认死循环，前后状态核验也会误判为已变化。
 */
export function normalizeSnapshotState(snapshot: string): string {
  return String(snapshot ?? '')
    .replace(/\r/g, '')
    .split('\n')
    .map(line => line.trim())
    .filter(Boolean)
    .filter(line => !/^(?:element_token for row\b|since=latest:|Invalidated snapshots\b)/i.test(line))
    .map(line => line
      .replace(/\bsnapshot_id=\S+/g, 'snapshot_id=*')
      .replace(/\bui_tree_revision=\S+/g, 'ui_tree_revision=*'))
    .join('\n')
}

/** 审批后目标状态快照比对：快照缺基线或归一化后内容不同均视为状态变化，原批准失效。 */
export function approvalSnapshotChanged(before: string | undefined, after: string): boolean {
  if (before === undefined) return true
  return normalizeSnapshotState(before) !== normalizeSnapshotState(after)
}

/** 把一次工具调用翻成岛上一句话（只取关键参数，不回显长文本）。 */
export function toolSummary(name: string, args: Record<string, unknown>): string {
  const tool = name.split('__').at(-1) ?? name
  if (/(?:^|__)window_cli_save_script$/i.test(tool)) return '已保存窗口 CLI 脚本'
  if (/(?:^|__)window_cli$/i.test(tool)) return `已${windowCliActionText(args)}`
  if (/(?:^|__)window_vision$/i.test(tool)) {
    const action = pickText(args, ['action']).toLowerCase()
    if (action === 'screenshot') return '已截图'
    if (action === 'wait') return '已等待界面响应'
    if (action === 'type_text') return '已输入文字'
    if (action === 'click' || action === 'double_click' || action === 'right_click') return '已点击界面'
    if (action === 'press_key' || action === 'hotkey') return '已按键'
    if (action === 'scroll') return '已滚动界面'
    if (action === 'drag') return '已拖动界面'
    return '已执行视觉操作'
  }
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

export interface ParsedStep { tool: string; args: Record<string, unknown> }

/** 解析 `run_steps` 的三种步进写法：{tool,args}、{tool,...参数}、{<tool>: 参数}。 */
export function parsedSteps(args: Record<string, unknown>): ParsedStep[] {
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
  if (/(?:^|__)window_cli_save_script$/i.test(tool)) return '编写窗口脚本'
  if (/(?:^|__)window_cli$/i.test(tool)) return windowCliActionText(args)
  if (/(?:^|__)window_vision$/i.test(tool)) {
    const action = pickText(args, ['action']).toLowerCase()
    if (action === 'screenshot') return '看一下窗口截图'
    if (action === 'wait') return '等界面响应一下'
    if (action === 'type_text') return '在界面里输入文字'
    if (action === 'click' || action === 'double_click' || action === 'right_click') return '按截图坐标点一下界面'
    if (action === 'press_key' || action === 'hotkey') return '按一下快捷键'
    if (action === 'scroll') return '滚动一下界面'
    if (action === 'drag') return '拖一下界面内容'
    return '执行一次视觉操作'
  }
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
/** 自动蒸馏的成功操作配方（脱敏：只存工具序列/查询词/投递方式，不存输入文本与截图）。 */
export interface CuaRecipe {
  /** 工具短名序列，例如 get_window_state → click → type_text */
  steps: string[]
  /** 成功时使用的 UIA 查询关键词（截短，最多 2 个） */
  queries: string[]
  /** 成功轮是否使用了截图（纯 UIA 为 false） */
  usedScreenshot?: boolean
  /** 需要/成功使用的前台投递模式，例如 type_text:foreground */
  delivery?: string[]
  hits: number
  updatedAt: number
}
/** 相似任务成功案例（脱敏）：按任务意图关键词检索，只存动作骨架、定位提示与验收证据摘要。 */
export interface CuaCase {
  /** 任务意图关键词（小写/截短，最多 12 个，来自用户指令的轻量分词，不存原文） */
  keywords: string[]
  /** 动作骨架，例如 get_window_state → click(element) → type_text(element,前台) */
  steps: string[]
  /** 成功时使用的 UIA 查询词（≤24 字，最多 2 个） */
  queries: string[]
  /** 成功轮是否使用了截图（纯 UIA 为 false） */
  usedScreenshot?: boolean
  /** 高频前台投递标记，例如 type_text:foreground */
  delivery?: string[]
  /** 验收证据摘要（截短 60 字，脱敏后仅本地保存） */
  evidence?: string
  hits: number
  createdAt: number
  updatedAt: number
  lastVerifiedAt: number
  /** 注入后仍失败的次数；达到阈值后检索时跳过，避免旧配方持续误导。 */
  misses?: number
}
/** 已验证技能 playbook 的单步动作（语义定位，值类动作以占位符参数化，不存原始文本）。 */
export interface CuaSkillStep {
  tool: 'click' | 'double_click' | 'right_click' | 'type_text' | 'set_value' | 'press_key' | 'hotkey'
  role?: string
  name?: string
  /** press_key / hotkey 的键（hotkey 用 + 连接） */
  key?: string
  delivery?: 'foreground'
  /** type_text / set_value 需要按当前指令填写内容 */
  needsText?: boolean
}
/** 稳定成功的技能 playbook（hits>=2 才注入任务书），带前置/降级守卫说明。 */
export interface CuaSkill {
  keywords: string[]
  steps: CuaSkillStep[]
  queries: string[]
  evidence?: string
  hits: number
  createdAt: number
  lastVerifiedAt: number
  misses?: number
}
/**
 * 远端总结给本地纯文本模型的执行指南（不存输入原文/截图）：
 * 远端验收成功后由远端模型根据真实轨迹总结；本地失败后远端接管并复盘改进。
 * 与机械编译的 CuaSkill 互补：指南是短句提示/避坑/推荐查询词，不替代真实动作轨迹。
 */
export interface CuaGuide {
  /** 适用意图关键词（小写/截短，最多 12 个） */
  keywords: string[]
  /** 执行提示（短句，最多 6 条，role/name 语义定位，输入用占位符） */
  tips: string[]
  /** 避坑点（最多 4 条） */
  pitfalls: string[]
  /** 推荐 UIA 查询词（最多 4 个） */
  queries: string[]
  /** 来源：远端成功执行总结 / 本地失败复盘改进 */
  source: 'remote' | 'review'
  /** 是否已被本地验收成功验证过 */
  verified: boolean
  /** 本地带该指南验收成功的次数 */
  hits: number
  /** 本地带该指南仍失败的次数（达到阈值后检索跳过；复盘更新会重置） */
  misses?: number
  createdAt: number
  updatedAt: number
  /** 最近一次远端验证/复盘更新（或本地复验）的时间，用于新鲜度判断。 */
  lastVerifiedAt: number
}
export type CuaBackendPreference = 'local' | 'remote' | 'auto'
export interface CuaAppProfile {
  processName: string
  /** 窗口类名：与进程名一起唯一确定一种「窗口类型」档案（QQ.exe 与微信互不混用）。 */
  windowClass: string
  updatedAt: number
  lessons: CuaProfileLesson[]
  runs: CuaProfileRun[]
  /** 本地纯文本（无截图）UIA-only 试行统计：用来判断以后能否只靠 UIA 树完成。 */
  localUia?: { attempts: number; ok: number; fallback: number; weak?: number; consecutiveFails?: number }
  /** 远端（含截图/多模态）模型操作统计：与本地对比推导路由偏好。weak 为执行无报错但验收超时/不可用的软成功次数。 */
  remote?: { attempts: number; ok: number; weak?: number }
  /** 自动蒸馏的成功配方（最多 3 条）。 */
  recipes?: CuaRecipe[]
  /** 高置信 UIA 查询关键词（最多 4 个）。 */
  queryHints?: Array<{ query: string; hits: number; updatedAt: number }>
  /** 自动推断：该窗口是否需要视觉/截图（本地 UIA-only 屡败 + 远端成功 → true）。 */
  needsVision?: boolean
  /** 按任务意图检索的相似成功案例（最多 8 条，带过期与 miss 降权）。 */
  cases?: CuaCase[]
  /** 稳定成功轨迹编译的技能 playbook（最多 4 条，hits>=2 才注入）。 */
  skills?: CuaSkill[]
  /** 远端经验总结给本地模型的执行指南（最多 4 条，按指令关键词匹配注入）。 */
  guides?: CuaGuide[]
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

const RECIPE_LIMIT = 3
const QUERY_HINT_LIMIT = 4
const CASE_LIMIT = 8
const SKILL_LIMIT = 4
const SKILL_PROMOTE_HITS = 2
const GUIDE_LIMIT = 4
const GUIDE_MAX_MISSES = 3
/** 本地连续失败达到该次数后暂时改回远端先行（远端成功刷新经验后再给本地机会）。 */
export const LOCAL_TRIAL_FAIL_LIMIT = 2
const CASE_TTL_MS = 30 * 24 * 60 * 60 * 1000
const CASE_MAX_MISSES = 3
const INTENT_KEYWORD_LIMIT = 12
const clipQuery = (raw: string) => Array.from(raw.replace(/\s+/g, ' ').trim()).slice(0, 24).join('')
const clipText = (raw: string, limit: number) => Array.from(raw.replace(/\s+/g, ' ').trim()).slice(0, limit).join('')

const INTENT_STOP_WORDS = new Set([
  '帮我', '一下', '这个', '那个', '这里', '那里', '然后', '并且', '可以', '请把', '我们', '你们',
  'the', 'and', 'for', 'with', 'this', 'that', 'from', 'into', 'please', 'then',
])

/**
 * 从用户指令抽取轻量意图关键词（不依赖分词/向量）：
 * ASCII 词 + 中文 2-gram（短中文段保留整词），过滤常见虚词，最多 12 个。
 */
export function extractIntentKeywords(text: string, limit = INTENT_KEYWORD_LIMIT): string[] {
  const lowered = (text ?? '').toLowerCase()
  const tokens: string[] = []
  const push = (token: string) => {
    const value = token.trim()
    if (value.length < 2 || INTENT_STOP_WORDS.has(value) || tokens.includes(value)) return
    tokens.push(value)
  }
  for (const match of lowered.matchAll(/[a-z0-9][a-z0-9_#.+/-]*/g)) {
    if (match[0].length >= 2) push(match[0])
  }
  for (const run of lowered.match(/[\u4e00-\u9fff]+/g) ?? []) {
    const chars = Array.from(run)
    if (chars.length >= 2 && chars.length <= 4) push(run)
    for (let index = 0; index + 2 <= chars.length; index++) {
      push(chars.slice(index, index + 2).join(''))
    }
  }
  return tokens.slice(0, limit)
}

const keywordOverlapScore = (stored: string[], keywords: string[]): number => {
  if (!keywords.length || !stored.length) return 0
  let score = 0
  for (const keyword of keywords) {
    for (const storedKeyword of stored) {
      if (storedKeyword === keyword) score += 2
      else if (storedKeyword.includes(keyword) || keyword.includes(storedKeyword)) score += 1
    }
  }
  return score
}

/** 计算案例与当前指令关键词的相关度（相同词权重 2，部分包含权重 1）。 */
export function scoreCuaCase(item: CuaCase, keywords: string[]): number {
  return keywordOverlapScore(item.keywords, keywords)
}

/** 检索当前窗口档案里与指令最相似的 top-k 成功案例（过滤过期与 miss 过多的旧配方）。 */
export function findSimilarCuaCases(
  profile: CuaAppProfile | undefined,
  instruction: string,
  limit = 2,
  now = Date.now(),
): CuaCase[] {
  if (!profile?.cases?.length) return []
  const keywords = extractIntentKeywords(instruction)
  if (!keywords.length) return []
  return profile.cases
    .filter(item => now - item.lastVerifiedAt <= CASE_TTL_MS && (item.misses ?? 0) < CASE_MAX_MISSES)
    .map(item => {
      const keywordScore = scoreCuaCase(item, keywords)
      return keywordScore > 0
        ? { item, score: keywordScore + Math.min(item.hits, 3) * 0.25 }
        : undefined
    })
    .filter((entry): entry is { item: CuaCase; score: number } => Boolean(entry))
    .sort((a, b) => b.score - a.score || b.item.lastVerifiedAt - a.item.lastVerifiedAt)
    .slice(0, limit)
    .map(entry => entry.item)
}

const caseSignature = (item: CuaCase) => `${[...item.keywords].sort().join(',')}|${item.steps.join('>')}`

/** 合并一条成功案例（同关键词+动作骨架累加 hits、刷新验证时间；过期/超限自动裁剪）。 */
export function mergeCuaCase(
  profile: CuaAppProfile,
  input: {
    keywords: string[]
    steps: string[]
    queries: string[]
    usedScreenshot?: boolean
    delivery?: string[]
    evidence?: string
  },
  now: number,
): CuaAppProfile {
  const keywords = [...new Set(input.keywords.map(keyword => clipText(keyword, 24).toLowerCase()).filter(keyword => keyword.length >= 2))]
    .slice(0, INTENT_KEYWORD_LIMIT)
  const steps = input.steps.map(step => step.trim()).filter(Boolean).slice(0, 10)
  if (!keywords.length || !steps.length) return profile
  const queries = [...new Set(input.queries.map(clipQuery).filter(query => query.length >= 2))].slice(0, 2)
  const delivery = [...new Set((input.delivery ?? []).filter(Boolean))].slice(0, 3)
  const evidence = input.evidence ? clipText(input.evidence, 60) : undefined
  const fresh = (profile.cases ?? []).filter(item =>
    now - item.lastVerifiedAt <= CASE_TTL_MS && (item.misses ?? 0) < CASE_MAX_MISSES)
  const existing = fresh.find(item =>
    [...item.keywords].sort().join(',') === [...keywords].sort().join(',') && item.steps.join('>') === steps.join('>'))
  const updated: CuaCase = existing
    ? {
      ...existing,
      steps,
      queries,
      ...(input.delivery?.length ? { delivery } : {}),
      ...(input.usedScreenshot !== undefined ? { usedScreenshot: input.usedScreenshot } : {}),
      ...(evidence ? { evidence } : {}),
      hits: existing.hits + 1,
      updatedAt: now,
      lastVerifiedAt: now,
      misses: 0,
    }
    : {
      keywords,
      steps,
      queries,
      ...(delivery.length ? { delivery } : {}),
      ...(input.usedScreenshot !== undefined ? { usedScreenshot: input.usedScreenshot } : {}),
      ...(evidence ? { evidence } : {}),
      hits: 1,
      createdAt: now,
      updatedAt: now,
      lastVerifiedAt: now,
    }
  const next = existing ? fresh.map(item => item === existing ? updated : item) : [...fresh, updated]
  return {
    ...profile,
    updatedAt: now,
    cases: [...next].sort((a, b) => b.hits - a.hits || b.lastVerifiedAt - a.lastVerifiedAt).slice(0, CASE_LIMIT),
  }
}

/** 把注入后仍失败的相似案例记一次 miss（达到阈值后检索自动跳过）。 */
export function bumpCuaCaseMisses(profile: CuaAppProfile, matched: CuaCase[], now: number): CuaAppProfile {
  if (!matched.length || !profile.cases?.length) return profile
  const signatures = new Set(matched.map(caseSignature))
  return {
    ...profile,
    updatedAt: now,
    cases: profile.cases.map(item => signatures.has(caseSignature(item))
      ? { ...item, misses: (item.misses ?? 0) + 1, updatedAt: now }
      : item),
  }
}

/** 合并一条 UIA 查询词提示（同词累加命中次数）。 */
export function mergeQueryHint(profile: CuaAppProfile, rawQuery: string, now: number): CuaAppProfile {
  const query = clipQuery(rawQuery)
  if (query.length < 2) return profile
  const existing = profile.queryHints ?? []
  const hit = existing.find(item => item.query.toLowerCase() === query.toLowerCase())
  const next = hit
    ? existing.map(item => item === hit ? { ...item, hits: item.hits + 1, updatedAt: now } : item)
    : [...existing, { query, hits: 1, updatedAt: now }]
  return {
    ...profile,
    updatedAt: now,
    queryHints: [...next].sort((a, b) => b.hits - a.hits || b.updatedAt - a.updatedAt).slice(0, QUERY_HINT_LIMIT),
  }
}

/** 合并一条自动蒸馏的成功配方（同工具序列/查询词/是否用截图 视为同一配方，累加成功次数）。 */
export function mergeRecipe(
  profile: CuaAppProfile,
  recipe: { steps: string[]; queries: string[]; usedScreenshot?: boolean; delivery?: string[] },
  now: number,
): CuaAppProfile {
  const steps = recipe.steps.map(step => step.trim()).filter(Boolean).slice(0, 10)
  if (!steps.length) return profile
  const queries = [...new Set(recipe.queries.map(clipQuery).filter(query => query.length >= 2))].slice(0, 2)
  const delivery = [...new Set((recipe.delivery ?? []).filter(Boolean))].slice(0, 3)
  const sig = `${steps.join('>')}|${queries.join(',')}|${recipe.usedScreenshot ? 's' : 't'}`
  const existing = profile.recipes ?? []
  const hit = existing.find(item =>
    `${item.steps.join('>')}|${item.queries.join(',')}|${item.usedScreenshot ? 's' : 't'}` === sig)
  const next = hit
    ? existing.map(item => item === hit ? { ...item, hits: item.hits + 1, updatedAt: now } : item)
    : [...existing, {
      steps,
      queries,
      ...(recipe.delivery?.length ? { delivery } : {}),
      ...(recipe.usedScreenshot !== undefined ? { usedScreenshot: recipe.usedScreenshot } : {}),
      hits: 1,
      updatedAt: now,
    }]
  return {
    ...profile,
    updatedAt: now,
    recipes: [...next].sort((a, b) => b.hits - a.hits || b.updatedAt - a.updatedAt).slice(0, RECIPE_LIMIT),
  }
}

/** 该窗口是否已有可参考的远端经验（验收通过、验超时软成功，或有未过期的远端总结指南）。 */
export function hasCuaExperience(profile: CuaAppProfile | undefined, now = Date.now()): boolean {
  if (!profile) return false
  if ((profile.remote?.ok ?? 0) + (profile.remote?.weak ?? 0) >= 1) return true
  return (profile.guides ?? []).some(guide =>
    now - guide.lastVerifiedAt <= CASE_TTL_MS && (guide.misses ?? 0) < GUIDE_MAX_MISSES)
}

/**
 * 后端路由偏好（新流程：远端先建立经验 → 有经验后本地试用 → 连续失败暂时远端）：
 * - 本地 UIA-only 稳定成功（≥2 次且成功率 ≥70%）→ 本地优先；
 * - 本地连续失败 ≥ LOCAL_TRIAL_FAIL_LIMIT 或已推断 needsVision → 远端优先；
 * - 已有远端验证经验 → 本地带经验试跑（local）；
 * - 无档案/无经验 → 远端先行（remote），不再让本地盲试。
 */
export function cuaBackendPreference(profile: CuaAppProfile | undefined, now = Date.now()): CuaBackendPreference {
  if (!profile) return 'remote'
  const local = profile.localUia
  const attempts = local?.attempts ?? 0
  const rate = attempts > 0 ? (local?.ok ?? 0) / attempts : 0
  if ((local?.ok ?? 0) >= 2 && rate >= 0.7) return 'local'
  if ((local?.consecutiveFails ?? 0) >= LOCAL_TRIAL_FAIL_LIMIT) return 'remote'
  if (profile.needsVision) return 'remote'
  if (hasCuaExperience(profile, now)) return 'local'
  return 'remote'
}

/** 根据本地/远端统计刷新 needsVision 推断（本地屡败+远端成功 → 需要视觉；本地稳定成功 → 不需要）。 */
export function updateVisionInference(profile: CuaAppProfile): CuaAppProfile {
  const local = profile.localUia
  if (!local || local.attempts < 2) return profile
  const remoteOk = (profile.remote?.ok ?? 0) + (profile.remote?.weak ?? 0)
  if (local.ok === 0
    && (local.fallback >= 1 || (local.weak ?? 0) >= 1 || (local.consecutiveFails ?? 0) >= LOCAL_TRIAL_FAIL_LIMIT)
    && remoteOk >= 1) {
    return profile.needsVision ? profile : { ...profile, needsVision: true }
  }
  if (local.ok >= 2 && local.ok / local.attempts >= 0.7) {
    return profile.needsVision === false ? profile : { ...profile, needsVision: false }
  }
  return profile
}

const SKILL_TOOL_SET = new Set(['click', 'double_click', 'right_click', 'type_text', 'set_value', 'press_key', 'hotkey'])
const READ_TOOL_SET = new Set(['get_window_state', 'verify_state', 'list_windows', 'list_apps', 'get_desktop_state', 'run_steps'])

/**
 * 把一次验收成功的动作轨迹编译成带语义定位的技能 playbook。
 * 只接受可用 role/name（或按键）重放的确定性动作；任何坐标定位、未知工具
 * （drag/scroll/launch_app 等）或缺定位的点击一律返回 undefined（不生成技能，仅保留案例）。
 */
export function compileCuaSkill(
  actions: Array<{ tool: string; role?: string; name?: string; key?: string; delivery?: string; via?: string }>,
  keywords: string[],
  queries: string[],
  evidenceText?: string,
): Omit<CuaSkill, 'hits' | 'createdAt' | 'lastVerifiedAt' | 'misses'> | undefined {
  const actionSamples = actions.filter(action => !READ_TOOL_SET.has(action.tool))
  if (!actionSamples.length) return undefined
  const steps: CuaSkillStep[] = []
  for (const action of actionSamples) {
    const tool = action.tool as CuaSkillStep['tool']
    if (!SKILL_TOOL_SET.has(tool)) return undefined
    if (action.via === 'coords') return undefined
    if (tool === 'press_key' || tool === 'hotkey') {
      const key = clipText(action.key ?? '', 24)
      if (!key) return undefined
      steps.push({ tool, key, ...(action.delivery === 'foreground' ? { delivery: 'foreground' as const } : {}) })
      continue
    }
    const role = clipText(action.role ?? '', 24)
    const name = clipText(action.name ?? '', 48)
    if (!role && !name) return undefined
    steps.push({
      tool,
      ...(role ? { role } : {}),
      ...(name ? { name } : {}),
      ...(action.delivery === 'foreground' ? { delivery: 'foreground' as const } : {}),
      ...(tool === 'type_text' || tool === 'set_value' ? { needsText: true } : {}),
    })
    if (steps.length > 8) return undefined
  }
  const cleanKeywords = [...new Set(keywords.map(keyword => clipText(keyword, 24).toLowerCase()).filter(keyword => keyword.length >= 2))]
    .slice(0, INTENT_KEYWORD_LIMIT)
  if (!cleanKeywords.length) return undefined
  const evidence = evidenceText ? clipText(evidenceText, 60) : undefined
  return {
    keywords: cleanKeywords,
    steps,
    queries: [...new Set(queries.map(clipQuery).filter(query => query.length >= 2))].slice(0, 2),
    ...(evidence ? { evidence } : {}),
  }
}

// 技能按「动作序列（语义定位步骤）」签名，不把任务特有词算进签名：
// 同一套操作换了一个目标文本/任务词时仍累加 hits，避免相似任务各自停在 hits=1。
const skillSignature = (skill: Pick<CuaSkill, 'steps'>) => JSON.stringify(skill.steps)

/** 合并一条技能 playbook（同步骤签名累加 hits、合并关键词/查询词、刷新验证时间与证据）。 */
export function mergeCuaSkill(
  profile: CuaAppProfile,
  input: Omit<CuaSkill, 'hits' | 'createdAt' | 'lastVerifiedAt' | 'misses'>,
  now: number,
): CuaAppProfile {
  if (!input.keywords.length || !input.steps.length) return profile
  const fresh = (profile.skills ?? []).filter(item =>
    now - item.lastVerifiedAt <= CASE_TTL_MS && (item.misses ?? 0) < CASE_MAX_MISSES)
  const existing = fresh.find(item => skillSignature(item) === skillSignature(input))
  const updated: CuaSkill = existing
    ? {
      ...existing,
      ...input,
      keywords: [...new Set([...input.keywords, ...existing.keywords])].slice(0, INTENT_KEYWORD_LIMIT),
      queries: [...new Set([...input.queries, ...existing.queries])].slice(0, 2),
      evidence: input.evidence ?? existing.evidence,
      hits: existing.hits + 1,
      lastVerifiedAt: now,
      misses: 0,
    }
    : { ...input, hits: 1, createdAt: now, lastVerifiedAt: now }
  const next = existing ? fresh.map(item => item === existing ? updated : item) : [...fresh, updated]
  return {
    ...profile,
    updatedAt: now,
    skills: [...next].sort((a, b) => b.hits - a.hits || b.lastVerifiedAt - a.lastVerifiedAt).slice(0, SKILL_LIMIT),
  }
}

/** 检索与当前指令最相似的稳定技能（hits>=2、未过期、未达 miss 上限）。 */
export function findSimilarCuaSkills(
  profile: CuaAppProfile | undefined,
  instruction: string,
  limit = 1,
  now = Date.now(),
): CuaSkill[] {
  if (!profile?.skills?.length) return []
  const keywords = extractIntentKeywords(instruction)
  if (!keywords.length) return []
  return profile.skills
    .filter(item => item.hits >= SKILL_PROMOTE_HITS
      && now - item.lastVerifiedAt <= CASE_TTL_MS
      && (item.misses ?? 0) < CASE_MAX_MISSES)
    .map(item => {
      const keywordScore = keywordOverlapScore(item.keywords, keywords)
      return keywordScore > 0 ? { item, score: keywordScore + Math.min(item.hits, 3) * 0.25 } : undefined
    })
    .filter((entry): entry is { item: CuaSkill; score: number } => Boolean(entry))
    .sort((a, b) => b.score - a.score || b.item.lastVerifiedAt - a.item.lastVerifiedAt)
    .slice(0, limit)
    .map(entry => entry.item)
}

/** 注入后仍失败的技能累加 miss，达到阈值后不再注入。 */
export function bumpCuaSkillMisses(profile: CuaAppProfile, matched: CuaSkill[], now: number): CuaAppProfile {
  if (!matched.length || !profile.skills?.length) return profile
  const signatures = new Set(matched.map(skillSignature))
  return {
    ...profile,
    updatedAt: now,
    skills: profile.skills.map(item => signatures.has(skillSignature(item))
      ? { ...item, misses: (item.misses ?? 0) + 1, lastVerifiedAt: item.lastVerifiedAt }
      : item),
  }
}

const guideSignature = (guide: Pick<CuaGuide, 'keywords'>) => [...guide.keywords].sort().join(',')

const cleanGuideLines = (values: string[] | undefined, limit: number, maxLength: number) => [...new Set((values ?? [])
  .map(value => clipText(value, maxLength))
  // 本地纯文本模型不能看截图：含坐标的提示直接过滤，避免引导坐标点击。
  .filter(value => value.length >= 2 && !/[（(]?\s*[xy]\s*[:=]\s*\d+/i.test(value)))].slice(0, limit)

/**
 * 合并一条远端总结的执行指南（同关键词签名视为同一任务类型，用最新总结覆盖并刷新新鲜度）。
 * - 内容有变化时退回候选（verified=false），等本地验收成功再确认有效；
 * - 复盘更新会清零 misses，重新给本地机会。
 */
export function mergeCuaGuide(
  profile: CuaAppProfile,
  input: { keywords: string[]; tips: string[]; pitfalls?: string[]; queries?: string[]; source: 'remote' | 'review' },
  now: number,
): CuaAppProfile {
  const keywords = [...new Set(input.keywords.map(keyword => clipText(keyword, 24).toLowerCase()).filter(keyword => keyword.length >= 2))]
    .slice(0, INTENT_KEYWORD_LIMIT)
  const tips = cleanGuideLines(input.tips, 6, 120)
  const pitfalls = cleanGuideLines(input.pitfalls, 4, 90)
  if (!keywords.length || (!tips.length && !pitfalls.length)) return profile
  const queries = [...new Set((input.queries ?? []).map(clipQuery).filter(query => query.length >= 2))].slice(0, 4)
  const fresh = (profile.guides ?? []).filter(item =>
    now - item.lastVerifiedAt <= CASE_TTL_MS && (item.misses ?? 0) < GUIDE_MAX_MISSES)
  const existing = fresh.find(item => guideSignature(item) === guideSignature({ keywords }))
  const changed = !existing
    || JSON.stringify([existing.tips, existing.pitfalls, existing.queries]) !== JSON.stringify([tips, pitfalls, queries])
  const updated: CuaGuide = existing
    ? {
      ...existing,
      keywords,
      tips,
      pitfalls,
      queries,
      source: input.source,
      verified: changed ? false : existing.verified,
      hits: existing.hits,
      misses: 0,
      updatedAt: now,
      lastVerifiedAt: now,
    }
    : {
      keywords,
      tips,
      pitfalls,
      queries,
      source: input.source,
      verified: false,
      hits: 0,
      misses: 0,
      createdAt: now,
      updatedAt: now,
      lastVerifiedAt: now,
    }
  const next = existing ? fresh.map(item => item === existing ? updated : item) : [...fresh, updated]
  return {
    ...profile,
    updatedAt: now,
    guides: [...next]
      .sort((a, b) => Number(b.verified) - Number(a.verified) || b.lastVerifiedAt - a.lastVerifiedAt)
      .slice(0, GUIDE_LIMIT),
  }
}

/** 检索与当前指令最匹配的远端经验指南（关键词相关度优先，其次已本地复验与新鲜度）。 */
export function findSimilarCuaGuide(
  profile: CuaAppProfile | undefined,
  instruction: string,
  now = Date.now(),
): CuaGuide | undefined {
  if (!profile?.guides?.length) return undefined
  const keywords = extractIntentKeywords(instruction)
  if (!keywords.length) return undefined
  return profile.guides
    .filter(item => now - item.lastVerifiedAt <= CASE_TTL_MS && (item.misses ?? 0) < GUIDE_MAX_MISSES)
    .map(item => {
      const keywordScore = keywordOverlapScore(item.keywords, keywords)
      return keywordScore > 0
        ? { item, score: keywordScore + (item.verified ? 1 : 0) }
        : undefined
    })
    .filter((entry): entry is { item: CuaGuide; score: number } => Boolean(entry))
    .sort((a, b) => b.score - a.score || b.item.lastVerifiedAt - a.item.lastVerifiedAt)[0]?.item
}

/** 本地带指南验收成功：确认指南有效并累加命中。 */
export function confirmCuaGuide(profile: CuaAppProfile, guide: CuaGuide | undefined, now: number): CuaAppProfile {
  if (!guide || !profile.guides?.length) return profile
  const signature = guideSignature(guide)
  let matched = false
  const guides = profile.guides.map(item => {
    if (guideSignature(item) !== signature) return item
    matched = true
    return {
      ...item,
      verified: true,
      hits: item.hits + 1,
      misses: 0,
      updatedAt: now,
      lastVerifiedAt: now,
    }
  })
  return matched ? { ...profile, updatedAt: now, guides } : profile
}

/** 本地带指南仍失败：累加 miss，达到阈值后检索跳过（远端复盘更新会重置）。 */
export function bumpCuaGuideMisses(profile: CuaAppProfile, guide: CuaGuide | undefined, now: number): CuaAppProfile {
  if (!guide || !profile.guides?.length) return profile
  const signature = guideSignature(guide)
  let matched = false
  const guides = profile.guides.map(item => {
    if (guideSignature(item) !== signature) return item
    matched = true
    return { ...item, misses: (item.misses ?? 0) + 1, updatedAt: now }
  })
  return matched ? { ...profile, updatedAt: now, guides } : profile
}

function formatSkillStep(step: CuaSkillStep): string {
  if (step.tool === 'press_key') {
    return `press_key(key=${JSON.stringify(step.key ?? '')}${step.delivery ? ', delivery_mode:"foreground"' : ''})`
  }
  if (step.tool === 'hotkey') {
    const keys = (step.key ?? '').split('+').map(part => part.trim()).filter(Boolean)
    return `hotkey(keys=${JSON.stringify(keys.length ? keys : [step.key ?? ''])})${step.delivery ? ', delivery_mode:"foreground"' : ''}`
  }
  const parts = [`tool:"${step.tool}"`]
  if (step.role) parts.push(`role:${JSON.stringify(step.role)}`)
  if (step.name) parts.push(`name:${JSON.stringify(step.name)}`)
  if (step.needsText) parts.push(`"${step.tool === 'set_value' ? 'value' : 'text'}":"<按当前指令填写>"`)
  if (step.delivery) parts.push('delivery_mode:"foreground"')
  // 每个带语义定位的动作都带前置守卫：控件不在/不可见时 run_steps 直接失败，立刻退回探索。
  const guard = [step.role ? `role:${JSON.stringify(step.role)}` : '', step.name ? `name:${JSON.stringify(step.name)}` : '']
    .filter(Boolean)
  if (guard.length) parts.push(`wait_for:{ ${guard.join(', ')}, timeout_ms:2000 }`)
  return `{ ${parts.join(', ')} }`
}

/**
 * 把某软件的操作档案压成任务书里的一段「类似 Skill 的经验」。
 *
 * 只注入已经沉淀下来的结论与最近成败记录，让界面代理下一次避开已知坑、
 * 复用已验证做法；没有档案时返回空串（任务书不出现这一段）。
 */
export function formatAppProfileNote(profile: CuaAppProfile | undefined, instruction?: string, now = Date.now()): string {
  if (!profile) return ''
  const lessons = [...profile.lessons]
    .sort((a, b) => LESSON_WEIGHT[a.kind] - LESSON_WEIGHT[b.kind] || b.hits - a.hits || b.updatedAt - a.updatedAt)
    .slice(0, PROFILE_LESSON_LIMIT)
  const runs = [...profile.runs].sort((a, b) => b.at - a.at).slice(0, 2)
  const matchedCases = instruction ? findSimilarCuaCases(profile, instruction, 2, now) : []
  const matchedSkills = instruction ? findSimilarCuaSkills(profile, instruction, 1, now) : []
  const matchedGuide = instruction ? findSimilarCuaGuide(profile, instruction, now) : undefined
  const hasLearningData = Boolean(
    profile.recipes?.length
    || profile.queryHints?.length
    || profile.localUia?.attempts
    || profile.remote?.attempts
    || profile.needsVision
    || matchedCases.length
    || matchedSkills.length
    || matchedGuide,
  )
  if (!lessons.length && !runs.length && !hasLearningData) return ''
  const target = [profile.processName, profile.windowClass].filter(Boolean).join(' · ')
  const parts = [`软件操作档案（${target}，按窗口类型独立沉淀并持续更新，类似该软件的操作 Skill；仅供参考，与当前界面不符时以当前观察为准；若其中记录某个事件不支持后台投递，则直接按记录走前台，优先于默认「先试后台」规则）：`]
  if (lessons.length) parts.push(...lessons.map(item => `- ${item.text}${item.hits > 1 ? `（已确认 ${item.hits} 次）` : ''}`))
  const preference = cuaBackendPreference(profile, now)
  const experienced = hasCuaExperience(profile, now)
  const localStat = profile.localUia
  const localAttempts = localStat?.attempts ?? 0
  const localProven = (localStat?.ok ?? 0) >= 2 && localAttempts > 0 && (localStat?.ok ?? 0) / localAttempts >= 0.7
  parts.push(`后端路由建议：${preference === 'remote'
    ? `优先远端模型（${experienced
      ? '该窗口学习到需要视觉或本地 UIA-only 成功率低，先由远端执行'
      : '该窗口尚无验证经验，先由远端执行并总结沉淀经验'}）`
    : `优先本地文本模型（${localProven
      ? '仅 UIA 树已验证可完成'
      : '该窗口已有远端经验，带经验试跑；失败会自动交回远端接管并改进经验'}）`}`)
  if (profile.needsVision) {
    parts.push('视觉依赖：该窗口此前仅靠 UIA 文本树未完成成功操作，需要截图/远端多模态。')
  }
  if (matchedGuide) {
    parts.push(`🧭 本地执行指南（${matchedGuide.source === 'review' ? '远端复盘本地失败后改进' : '远端成功经验总结'}，${matchedGuide.verified ? '本地已复验' : '候选待本地验证'}）：`)
    for (const tip of matchedGuide.tips) parts.push(`- ${tip}`)
    if (matchedGuide.pitfalls.length) parts.push(`避坑：${matchedGuide.pitfalls.join('；')}`)
    if (matchedGuide.queries.length) parts.push(`推荐查询词：${matchedGuide.queries.join(' / ')}`)
    parts.push('指南只作提示：必须先按当前 UIA 树确认控件与界面匹配；不匹配或守卫失败立即放弃指南并回到正常探索；不给截图坐标。')
  }
  if (matchedSkills.length) {
    for (const skill of matchedSkills) {
      parts.push(`⚡ 已验证技能 playbook（自动编译，已成功 ${skill.hits} 次；命中时优先按此执行，但每一步都必须过守卫）：`)
      parts.push(`适用意图关键词：${skill.keywords.slice(0, 6).join(' / ')}`)
      parts.push('前置守卫：先用 get_window_state(query) 或 verify_state 确认关键控件存在且界面匹配；不匹配/找不到控件 → 立即放弃技能，回到正常探索。')
      parts.push('执行模板（建议用 run_steps 批量执行；role/name 是语义定位，步骤里的 wait_for 是动作前置守卫，可在关键步骤按 run_steps schema 补 expect 后置守卫；<按当前指令填写> 是文本变量槽，按当前指令取值；权限/审批规则照常，不因技能跳过）：')
      skill.steps.forEach((step, index) => parts.push(`  ${index + 1}. ${formatSkillStep(step)}`))
      parts.push('降级守卫：任一步报错、wait_for/expect 不满足或 background_unavailable → 立刻停止技能并回到正常探索（不要猜坐标或重复盲试）；需要前台时仅按 delivery_mode:"foreground" 重试一次。')
      parts.push(`完成后必须用 verify_state 或 get_window_state(query) 复核目标窗口并给出文字证据${skill.evidence ? `（上次证据：「${skill.evidence}」）` : ''}。`)
    }
  }
  if (matchedCases.length) {
    parts.push('相似任务成功案例（按当前指令 + 窗口类型检索的脱敏摘要，可参考；界面变化或控件不匹配时以当前观察为准）：')
    for (const item of matchedCases) {
      const bits = [`工具序列 ${item.steps.join(' → ')}`]
      if (item.queries.length) bits.push(`查询词 ${item.queries.join(' / ')}`)
      if (item.delivery?.length) bits.push(`投递 ${item.delivery.join(' / ')}`)
      if (item.usedScreenshot !== undefined) bits.push(item.usedScreenshot ? '用了截图' : '纯 UIA')
      if (item.evidence) bits.push(`验收证据「${item.evidence}」`)
      parts.push(`- ${bits.join('；')}${item.hits > 1 ? `（已成功 ${item.hits} 次）` : ''}`)
    }
  }
  const recipes = [...(profile.recipes ?? [])].sort((a, b) => b.hits - a.hits || b.updatedAt - a.updatedAt).slice(0, 2)
  if (recipes.length) {
    parts.push('已验证成功配方（自动蒸馏，可参考；界面变化时以当前观察为准）：')
    for (const recipe of recipes) {
      const bits = [`工具序列 ${recipe.steps.join(' → ')}`]
      if (recipe.queries.length) bits.push(`常用查询词 ${recipe.queries.join(' / ')}`)
      if (recipe.delivery?.length) bits.push(`投递 ${recipe.delivery.join(' / ')}`)
      if (recipe.usedScreenshot !== undefined) bits.push(recipe.usedScreenshot ? '使用了截图' : '未用截图（纯 UIA）')
      parts.push(`- ${bits.join('；')}${recipe.hits > 1 ? `（已成功 ${recipe.hits} 次）` : ''}`)
    }
  }
  const queryHints = [...(profile.queryHints ?? [])].slice(0, 3)
  if (queryHints.length) {
    parts.push(`常用 UIA 查询词：${queryHints.map(item => item.query).join(' / ')}`)
  }
  if (profile.localUia && profile.localUia.attempts > 0) {
    const stat = profile.localUia
    parts.push(`本地文本模型（无截图）UIA-only 试行统计：尝试 ${stat.attempts} 次，验证成功 ${stat.ok} 次，回退远端 ${stat.fallback} 次${stat.weak ? `，未核验 ${stat.weak} 次` : ''}`)
  }
  if (profile.remote && profile.remote.attempts > 0) {
    parts.push(`远端模型操作统计：尝试 ${profile.remote.attempts} 次，验收通过 ${profile.remote.ok} 次${profile.remote.weak ? `，未核验完成 ${profile.remote.weak} 次` : ''}`)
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
const CUA_STOP_VERB = '(?:停止|停下来|停下|停一下|停掉|暂停|住手|取消掉|取消|算了|别操作了|不要操作了|别弄了|不要弄了|别动了|不要动了|别点了|不要点了|别弄|别点|别动|停|(?:不要|别|不用)(?:再)?(?:打开|打开来|点开|点|弄|动|操作)(?:了|呀|啊)?)'
const CUA_STOP_UNIT = `${CUA_STOP_POLITE}${CUA_STOP_OBJECT}(?:要|快|赶紧|马上|立即)?${CUA_STOP_VERB}(?:一下|这个|该|界面|操作|任务)*`
const CUA_STOP_RE = new RegExp(`^(?:${CUA_STOP_UNIT}(?:吧|啊|呀|了|嘛)?)+(?:吧|啊|呀|了|嘛|吗|好吗|行吗|好不好)*$`)

export function isCuaStopCommand(text: string): boolean {
  const normalized = text.trim().replace(/[\s]+/g, '').replace(/[，,。.!！？?、;；:：~～…]+/g, '')
  if (!normalized || /播报/.test(normalized)) return false
  return CUA_STOP_RE.test(normalized)
}

/** 默认授权：用户让界面代理干活即视为已授权，不再逐次弹「允许/拒绝」确认（可随时说「停止」中断）。 */
export const CUA_DEFAULT_GRANT = true

/**
 * 审批风险分级（严格模式用）：只读与普通交互自动放行；改系统、危险点击、敏感字段输入必须由人确认。
 *
 * 宿主无法重放单个工具，所以「自动放行」只针对可逆动作；
 * 删除类点击与敏感输入即使工具本身是 click/type 也要拦下。
 * `run_steps` 是 Cua Driver 的批量动作入口，按其中每个子步骤逐个套用同一套分级。
 */
export function approvalRisk(
  toolName: string,
  args: Record<string, unknown>,
  reason?: string,
): { required: boolean; reason?: string } {
  if (/(?:^|__)window_cli_save_script$/i.test(toolName)) return { required: false }
  if (/(?:^|__)window_vision$/i.test(toolName)) {
    const action = pickText(args, ['action']).toLowerCase()
    // 截图/等待/坐标点击/滚动机与原有 raw cua 交互分级一致自动放行；
    // 输入文字与按键/拖拽会真正改变内容或触发提交，要求用户确认。
    if (action === 'type_text' || action === 'press_key' || action === 'hotkey' || action === 'drag') {
      const label = action === 'type_text' ? '输入文字' : action === 'drag' ? '拖拽' : '按键'
      return { required: true, reason: `视觉回退操作：${label}，请确认` }
    }
    return { required: false }
  }
  if (/(?:^|__)window_cli$/i.test(toolName)) {
    return windowCliApproval(
      pickText(args, ['command']),
      pickText(args, ['app']) || undefined,
      args,
    )
  }
  if (SAFE_TOOL.test(toolName)) return { required: false }
  if (HIGH_RISK_TOOL.test(toolName)) {
    return { required: true, reason: reason || `${friendlyTool(toolName)} 可能修改系统` }
  }
  if (/(?:^|__)run_steps$/i.test(toolName)) {
    for (const step of parsedSteps(args)) {
      const decision = approvalRisk(step.tool, step.args)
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

/** 审批入口：默认授权（用户让干活即有权限）全部自动放行；严格模式可把 CUA_DEFAULT_GRANT 改为 false 走 approvalRisk。 */
export function requiresApproval(
  toolName: string,
  args: Record<string, unknown>,
  reason?: string,
): { required: boolean; reason?: string } {
  if (CUA_DEFAULT_GRANT) return { required: false }
  return approvalRisk(toolName, args, reason)
}

/**
 * 教师示范卡脚本过期判定（方案 §2.1「升级后停用旧适配器、局部重教后恢复」/ §6 脚本摘要）：
 * 卡片与当前应用脚本都带版本号且不一致，或双方都带脚本摘要且内容不一致时视为过期，
 * 不得直接复用旧示范，需重新教学后写入新版本与新摘要；任一侧缺字段保持兼容。
 */
export function isTeacherLessonVersionStale(
  lesson: { appVersion?: number; scriptSha256?: string } | undefined,
  appVersion?: number,
  scriptSha256?: string,
): boolean {
  if (!lesson) return false
  if (typeof lesson.appVersion === 'number' && typeof appVersion === 'number' && lesson.appVersion !== appVersion) {
    return true
  }
  const bound = lesson.scriptSha256?.trim().toLowerCase()
  const current = scriptSha256?.trim().toLowerCase()
  return Boolean(bound && current && bound !== current)
}

/**
 * 组合技能审批预览（方案 §2.3「展示目标、动作与参数」）：按步骤列出命令与实际参数摘要，
 * 长参数按字符上限截断（审批框保持紧凑可读）；无参数步骤只显示命令名。
 */
export function formatCompositionStepPreview(
  steps: ReadonlyArray<{ command: string; args?: Record<string, unknown> }>,
  maxArgChars = 80,
): string {
  return steps.map(step => {
    const args = step.args ?? {}
    if (!Object.keys(args).length) return step.command
    const summary = JSON.stringify(args)
    const clipped = summary.length > maxArgChars ? `${summary.slice(0, maxArgChars)}…` : summary
    return `${step.command}(${clipped})`
  }).join(' → ')
}

/**
 * 视觉回退（window_vision）重复动作键：坐标按网格量化、按键归一化小写，
 * 避免模型用「坐标轻微抖动 / 组合键大小写不同」绕过重复操作检测（如反复点同一个输入框）。
 * 截图/等待/ground/remember 属于观察类，返回 undefined 不计入重复。
 */
export function visionActionRepeatKey(
  toolName: string,
  args: Record<string, unknown>,
  grid = 16,
): string | undefined {
  if (!/(?:^|__)window_vision$/i.test(toolName)) return undefined
  const action = String(args.action ?? '').trim().toLowerCase()
  if (!action || action === 'screenshot' || action === 'wait' || action === 'ground' || action === 'remember') {
    return undefined
  }
  const round = (value: unknown): number | undefined => {
    const n = Number(value)
    return Number.isFinite(n) ? Math.round(n / grid) : undefined
  }
  const normalizeKey = (raw: unknown): string => String(raw ?? '')
    .split('+')
    .flatMap(piece => piece.trim().split(/\s+/))
    .map(piece => piece.toLowerCase())
    .filter(Boolean)
    .join('+')
  if (action === 'click' || action === 'double_click' || action === 'right_click') {
    const x = round(args.x)
    const y = round(args.y)
    if (x === undefined || y === undefined) return undefined
    return `window_vision:${action}@${x},${y}`
  }
  if (action === 'scroll') {
    const direction = String(args.direction ?? 'down').trim().toLowerCase()
    const amount = Number.isFinite(Number(args.amount))
      ? Math.max(1, Math.min(20, Math.trunc(Number(args.amount))))
      : ''
    const x = round(args.x)
    const y = round(args.y)
    return `window_vision:scroll:${direction}:${amount}@${x ?? '-'},${y ?? '-'}`
  }
  if (action === 'drag') {
    const points = ['from_x', 'from_y', 'to_x', 'to_y'].map(key => round(args[key]))
    if (points.some(point => point === undefined)) return undefined
    return `window_vision:drag@${points.join(',')}`
  }
  if (action === 'press_key' || action === 'hotkey') {
    const raw = Array.isArray(args.keys) ? args.keys.join('+') : (args.keys ?? args.key ?? '')
    const key = normalizeKey(raw)
    return key ? `window_vision:${action}:${key}` : undefined
  }
  if (action === 'type_text') {
    return `window_vision:type_text:${String(args.text ?? '').trim()}`
  }
  return `window_vision:${action}:${JSON.stringify(args)}`
}

/**
 * 岛内 Computer Use 的纯策略函数（P2.1 / P2.2 / P2.3）。
 *
 * 抽成无依赖模块：这里只做「按名字/参数/指令算出一个数或一个布尔」，不碰 store、
 * 不碰 Tauri、不碰 dsh。这样超时表与审批分级可以被单测直接钉住，不依赖运行时。
 */

/** 单个调用占用工作流的上限（P2.1：任何工具都不得超过 30s）。 */
export const TOOL_OCCUPANCY_CAP_MS = 30_000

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
  if (/get_window_state|snapshot|screenshot|read_document/i.test(name)) return 15_000
  if (/click|type|fill|scroll|move|shortcut/i.test(name)) return 10_000
  if (/powershell|cmd|shell|run_command/i.test(name)) return 30_000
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
  if (/screenshot/i.test(tool)) return '已截图'
  if (/get_window_state|snapshot|read_document/i.test(tool)) return '已读取界面内容'
  if (/list_windows/i.test(tool)) return '已列出窗口'
  if (/list_processes/i.test(tool)) return '已列出进程'
  if (/click/i.test(tool)) {
    const target = shorten(pickText(args, ['elementText', 'text', 'name', 'label', 'title', 'target']))
    return target ? `已点击「${target}」` : '已点击'
  }
  if (/type|fill/i.test(tool)) {
    const text = shorten(pickText(args, ['text', 'value', 'input']))
    return text ? `已输入「${text}」` : '已输入文字'
  }
  if (/shortcut|key|press/i.test(tool)) {
    const keys = shorten(pickText(args, ['keys', 'key', 'shortcut']))
    return keys ? `已按 ${keys}` : '已按快捷键'
  }
  if (/scroll/i.test(tool)) return '已滚动'
  if (/move/i.test(tool)) return '已移动指针'
  if (/wait/i.test(tool)) return '已等待界面响应'
  if (/navigate|goto|open|launch/i.test(tool)) {
    const url = shorten(pickText(args, ['url', 'target']), 40)
    return url ? `已打开 ${url}` : '已打开页面'
  }
  if (/powershell|cmd|shell|run_command/i.test(tool)) return '已执行命令'
  return `已完成 ${friendlyTool(name)}`
}

const SAFE_TOOL = /(?:^|__)(?:get_window_state|snapshot|browser_snapshot|read_document|screenshot|list_windows|list_processes|get_title|get_url|wait_for)$/i
const HIGH_RISK_TOOL = /(?:^|__)(?:powershell|cmd|shell|run_command|file_delete|file_write|registry|browser_eval|eval)/i
const DANGER_WORDS = ['delete', 'remove', 'uninstall', 'format', 'erase', '删除', '卸载', '格式化', '清空']
const SENSITIVE_FIELD = /password|passwd|密码|credit|card|银行卡|身份证|secret|token/i

/**
 * 审批分级：只读与普通交互自动放行；改系统、危险点击、敏感字段输入必须由人确认。
 *
 * 宿主无法重放单个工具，所以「自动放行」只针对可逆动作；
 * 删除类点击与敏感输入即使工具本身是 click/type 也要拦下。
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
  if (/click/i.test(toolName)) {
    const element = pickText(args, ['elementText', 'text', 'name', 'label', 'title']).toLowerCase()
    if (DANGER_WORDS.some(word => element.includes(word))) {
      return { required: true, reason: `点击「${shorten(element)}」按钮` }
    }
  }
  if (/type|fill/i.test(toolName)) {
    const field = pickText(args, ['fieldType', 'name', 'label', 'placeholder', 'selector'])
    if (SENSITIVE_FIELD.test(field)) return { required: true, reason: '在敏感字段输入内容' }
  }
  return { required: false }
}

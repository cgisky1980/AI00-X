/**
 * 统一工具结果信封（P1.2）。
 *
 * 岛内 CUA 消费的每个工具提供者都应把信封作为 `tool/result` 的**第一个文本块**
 * （JSON）返回，宿主侧据此判定成功/失败、生成进度摘要、读取真实耗时，不再靠
 * 文本前缀正则猜成功。
 *
 * 形状：
 * ```json
 * { "success": true, "summary": "已点击「提交」", "duration_ms": 412,
 *   "data": {...}, "artifacts": ["C:/shots/a.png"],
 *   "error": { "code": "timeout", "message": "..." } }
 * ```
 *
 * 兼容：没有信封的旧工具（Cua Driver MCP 等外部工具）继续走纯文本兜底路径。
 */
export interface ToolResultEnvelope {
  success: boolean
  summary: string
  duration_ms?: number
  data?: unknown
  artifacts?: string[]
  error?: { code?: string; message: string }
}

/** 信封标记：没有它就不把文本当信封解析（避免把普通 JSON 观察结果误判）。 */
const ENVELOPE_KEYS = ['success', 'summary'] as const

/**
 * 从 `tool/result` 的文本里解析信封。
 *
 * 只接受「整段文本就是信封」或「首行是信封」两种形状；解析失败返回 undefined，
 * 调用方走文本兜底（并计入 fallback 计数）。
 */
export function parseToolResult(text: string): ToolResultEnvelope | undefined {
  const trimmed = text.trim()
  if (!trimmed.startsWith('{')) return undefined
  const candidate = trimmed.length > 0 && trimmed.includes('\n')
    ? trimmed.slice(0, trimmed.indexOf('\n')).trim()
    : trimmed
  let parsed: unknown
  try {
    parsed = JSON.parse(candidate)
  } catch {
    return undefined
  }
  if (!parsed || typeof parsed !== 'object') return undefined
  const value = parsed as Record<string, unknown>
  if (!ENVELOPE_KEYS.every(key => key in value)) return undefined
  if (typeof value.success !== 'boolean' || typeof value.summary !== 'string') return undefined
  const envelope: ToolResultEnvelope = { success: value.success, summary: value.summary }
  if (typeof value.duration_ms === 'number' && Number.isFinite(value.duration_ms)) {
    envelope.duration_ms = value.duration_ms
  }
  if (value.data !== undefined) envelope.data = value.data
  if (Array.isArray(value.artifacts)) {
    envelope.artifacts = value.artifacts.filter((item): item is string => typeof item === 'string')
  }
  if (value.error && typeof value.error === 'object') {
    const error = value.error as Record<string, unknown>
    if (typeof error.message === 'string') {
      envelope.error = {
        message: error.message,
        ...(typeof error.code === 'string' ? { code: error.code } : {}),
      }
    }
  }
  return envelope
}

/** 把信封渲染成工具结果的第一个文本块（插件侧用）。 */
export function renderToolResult(envelope: ToolResultEnvelope): string {
  return JSON.stringify(envelope)
}

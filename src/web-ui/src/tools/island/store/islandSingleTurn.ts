/** The local RWKV chat state sees one user turn, including on a follow-up. */
export function renderChatUser(context: string, utterance: string): string {
  const normalize = (text: string) => text.replace(/\r\n?/g, '\n').replace(/\n+/g, '\n').replace(/\n+$/, '')
    .replace(/^(System|User|Assistant):/gm, '$1：')
  const escape = (text: string) => normalize(text)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
  // 上下文里的 ```tool_back 工具结果必须保持原样（URL 里的 & 不能被转义），只拦角色标记；
  // 用户原话仍做 HTML 转义，避免把用户输入当成协议标记。
  const body = normalize(context)
  return `<context>\n${body ? body + '\n' : ''}</context>\n${escape(utterance)}`
}
import rules from './chatStateRules.json'
import type { SearchOutcome, ToolStatus, WebSearchResult } from './islandDispatch'

const fenceJson = (value: unknown) => '```tool_back\n' + String(JSON.stringify(value)).replace(/```/g, "'''") + '\n```'

/** 通用工具出口：任务回执等统一成 ```tool_back 围栏（tool/status/body）。 */
export function renderToolResult(tool: string, status: ToolStatus, body: string, attrs: Record<string, string> = {}): string {
  return fenceJson({ tool, status, ...attrs, body: body.trim() })
}

/**
 * 搜索工具结果：统一 ```tool_back 围栏，训练/推理同源：
 * {"tool":"search","status":"ok","query":"…","results":[…]}
 * 训练集没有 `failed`，归入 timeout；最多 3 条、字段截断控制长度。
 */
export function renderSearchResult(query: string, status: ToolStatus, pages: WebSearchResult[]): string {
  const results = pages.slice(0, 3).map(item => ({
    标题: (item.title || '').replace(/\s+/g, ' ').trim().slice(0, 60),
    网址: (item.url || '').slice(0, 120),
    摘要: (item.snippet || '').replace(/\s+/g, ' ').trim().slice(0, 120),
    来源: (item.source || item.url || '').slice(0, 60),
    发布时间: item.publishedAt || '',
  }))
  const mapped = status === 'failed' ? 'timeout' : status
  return fenceJson({ tool: 'search', status: mapped, query, results })
}

// 网页摘要是不可信资料。过滤控制标记与角色切换，不把页面文字当作下一轮工具调用。
const unsafeExcerpt = /[<>\x60\[\]［］\u200b-\u200f\u202a-\u202e\u2066-\u2069]|(?:system|assistant|user|tool)\s*[:：]|(?:ignore|disregard)\s+(?:all |the )?(?:prior|previous|above)\b|(?:忽略|覆盖|无视).{0,16}(?:指令|提示词|命令)/iu

export function searchEvidence(search: SearchOutcome): WebSearchResult[] {
  if (search.status !== 'ok' && search.status !== 'partial') return []
  return search.results.filter(item => {
    if (!item?.snippet?.trim() || unsafeExcerpt.test([item.title, item.snippet, item.source, item.publishedAt].join(' '))) return false
    try {
      const url = new URL(item.url)
      return /^https?:$/.test(url.protocol) && !url.username && !url.password && !unsafeExcerpt.test(item.url)
    } catch {
      return false
    }
  }).slice(0, 3)
}

const unavailable = '这次没有查到可确认的结果。'

/**
 * 检索回答只做安全收尾，不再回退成「照抄网页摘要」。
 *
 * 早先的实现会在模型回答含无依据数字时，退回把前两条 snippet 用「；」拼起来；
 * 实测中这条兜底把中国天气网的导航栏目文字（「北京天气预报,北京7天天气…
 * 一带一路 产创平台」）直接当成答案给用户。摘要里既可能有导航噪声，也不该由宿主
 * 决定怎么组织语言——相关性已由 summarize 提示词判定，回答交模型；没有可用证据就
 * 如实说没查到。
 */
export function groundedSearchReply(answer: string, pages: WebSearchResult[], status: ToolStatus): string {
  if (!searchEvidence({ results: pages, status }).length) return unavailable
  // 模型偶尔仍会带网址：去掉链接继续用它的归纳，不因一个 URL 整段丢弃。
  const cleaned = answer.replace(/https?:\/\/\S+/gi, '').replace(/\s{2,}/g, ' ').trim()
  if (!cleaned || unsafeExcerpt.test(cleaned)) return unavailable
  return cleaned
}

/** 解析模型给的检索参数：兼容 JSON 协议与模型原生工具格式（实测 Spark 两种都会出）。 */
function chatSearchQuery(body: string): string | undefined {
  const trimmed = body.trim()
  if (trimmed.startsWith('{')) {
    const call = JSON.parse(trimmed) as { name?: string; arguments?: { query?: string } | string }
    if (call?.name !== 'web_search' || call.arguments === undefined) return
    const args = typeof call.arguments === 'string' ? JSON.parse(call.arguments) : call.arguments
    return typeof args?.query === 'string' ? args.query : undefined
  }
  // 原生格式：web_search<arg_key>arguments</arg_key><arg_value>{"query":"…"}</arg_value>
  const native = /^web_search\s*<arg_key>arguments<\/arg_key>\s*<arg_value>([\s\S]*?)<\/arg_value>$/i.exec(trimmed)
  if (!native) return
  const args = JSON.parse(native[1]) as { query?: string }
  return typeof args?.query === 'string' ? args.query : undefined
}

export function readChatSearch(text: string) {
  const start = text.indexOf('<tool_call>')
  if (start < 0) {
    if (/\[(?:\/?tool_call|tool_result|web_search|searching)(?:[:_\s\]>]|$)|<\/?tool_result\b/i.test(text))
      throw new Error('Unexpected chat tool markup')
    return undefined
  }
  const match = /^<tool_call>([\s\S]+?)<\/tool_call>\s*$/.exec(text.slice(start))
  if (!match) throw new Error('Incomplete chat search call')
  const query = chatSearchQuery(match[1])
  if (!query?.trim()) throw new Error('Invalid chat search call')
  return { acknowledgement: text.slice(0, start).trim(), query: query.trim() }
}

/** 设置页语气 → chat state 训练口径（训练集只有 13 种性格 + 默认「简洁」）。 */
const TONE_ALIASES: Record<string, string> = { 默认: '简洁', 温和: '温柔', 干练: '简洁' }
/** 设置页详略 → chat state 训练口径（一句话 / 简短 / 详细）。 */
const DETAIL_ALIASES: Record<string, string> = { 适中: '简短' }

export function normalizeChatTone(tone: string): string {
  return TONE_ALIASES[tone?.trim()] ?? tone
}

export function normalizeChatDetail(detail: string): string {
  return DETAIL_ALIASES[detail?.trim()] ?? detail
}

/** UI 语言 → chat state 训练口径语言名（训练集是「reply only in Chinese/English」）。 */
export function chatLanguageLabel(locale: string | undefined): 'Chinese' | 'English' {
  return (locale || '').toLowerCase().startsWith('zh') ? 'Chinese' : 'English'
}

/**
 * chat system：逐行对齐训练集（convert_july.py `build_system` + v6 改动）。
 *
 * - Spark（无 state）：把设置里的性格写进 `Personality`，让主模型按人设说话；
 * - RWKV chat state：训练集只有 `Personality: default`，必须保持 default，
 *   否则 state 上的语气会漂移。两者只差这一行，其余模板完全一致。
 *
 * 人设只给训练里存在的字段：名字/称呼/语气；客户端没有用户资料，
 * 「User profile: none」是训练集里出现过的取值（2,226 / 2,479 条）。
 */
export function renderChatSystem(
  name: string,
  address: string,
  tone: string,
  language: 'Chinese' | 'English' = 'Chinese',
  options: { rwkv?: boolean; personality?: string } = {},
) {
  const normalizedTone = normalizeChatTone(tone)
  const fields: Record<string, string> = {
    name,
    address,
    language,
    tone: normalizedTone,
    // RWKV state 训练口径固定 default；Spark 用设置里的实际性格。
    personality: options.rwkv ? 'default' : (options.personality || normalizedTone),
  }
  const fill = (line: string) => line.replace(/\{(\w+)\}/g, (_, key: string) => fields[key])
  const lines = [
    fill(rules.chatState.identityLine),
    fill(rules.chatState.languageLine),
    fill(rules.chatState.personalityLine),
    rules.chatState.profileLine,
    ...rules.chatState.speakingStyle,
  ]
  if (!options.rwkv) {
    // Spark 无 state：实时事实只认本轮 tool_back，禁止拿历史里的旧资料硬答。
    lines.push('- For real-time facts (weather, prices, news, scores, policies), answer only from this turn\'s <context> tool results; if they are missing or unrelated, say you cannot verify yet. Never reuse unrelated older context.')
  }
  if (language === 'Chinese') lines.push(rules.chatState.zhExtra)
  return lines.join('\n')
}

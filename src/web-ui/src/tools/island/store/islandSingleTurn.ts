/** The local RWKV chat state sees one user turn, including on a follow-up. */
export function renderChatUser(context: string, utterance: string): string {
  const normalize = (text: string) => text.replace(/\r\n?/g, '\n').replace(/\n+/g, '\n').replace(/\n+$/, '')
    .replace(/^(System|User|Assistant):/gm, '$1：')
  const escape = (text: string) => normalize(text)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
  // 上下文里的 ```json 工具结果必须保持原样（URL 里的 & 不能被转义），只拦角色标记；
  // 用户原话仍做 HTML 转义，避免把用户输入当成协议标记。
  const body = normalize(context)
  return `<context>\n${body ? body + '\n' : ''}</context>\n${escape(utterance)}`
}
import rules from './chatStateRules.json'
import type { SearchOutcome, ToolStatus, WebSearchResult } from './islandDispatch'
import type { TurnContextStats } from './islandContext'

/** 只在语义头确认的独立问答中传递简短的答复要求，不改 v6 的协议或用户原话。 */
export function chatAnswerGuide(localQuestion: boolean, stats: TurnContextStats): string {
  if (!localQuestion || stats.p0.items !== 1 || stats.p1.items || stats.p2.items || stats.p3.items) return ''
  return '```text\n请简洁、准确地直接回答。给出具体的内容，避免空泛的解释。\n```'
}

const fenceJson = (value: unknown) => '```json\n' + String(JSON.stringify(value)).replace(/```/g, "'''") + '\n```'

/** 通用工具出口：任务回执等统一成 ```json 围栏（tool/status/body）。 */
export function renderToolResult(tool: string, status: ToolStatus, body: string, attrs: Record<string, string> = {}): string {
  return fenceJson({ tool, status, ...attrs, body: body.trim() })
}

/**
 * 搜索工具结果：统一围栏 JSON，训练/推理同源：
 * ```json
 * {"tool":"search","status":"ok","query":"…","results":[…]}
 * ```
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

function searchQuotes(pages: WebSearchResult[], status: ToolStatus): string[] {
  return searchEvidence({ results: pages, status }).flatMap(item => {
    const text = item.snippet.trim().replace(/\s+/g, ' ')
    if (Array.from(text).length > 120 || /(?:…|\.{3})$/.test(text)) return []
    const host = new URL(item.url).hostname
    return [host + ' 的' + (status === 'partial' ? '部分' : '') + '检索摘要「' + text + '」']
  })
}

/** 已过滤结果为空，或只有一条可完整引用的短摘要时，宿主直接回答，不再生成。 */
export function directSearchReply(pages: WebSearchResult[], status: ToolStatus): string | undefined {
  if (!pages.length || status === 'failed' || status === 'timeout') return unavailable
  return pages.length === 1 ? searchQuotes(pages, status)[0] : undefined
}

/** 多来源保留模型归纳，数字或时间无依据时回到完整引文。 */
export function groundedSearchReply(answer: string, pages: WebSearchResult[], status: ToolStatus): string {
  pages = searchEvidence({ results: pages, status })
  const direct = directSearchReply(pages, status)
  if (direct) return direct
  const numbers = (text: string) => text.match(/[+-]?\d+(?:[.,:：/-]\d+)*%?/g) ?? []
  const facts = pages.map(page => page.snippet + ' ' + (page.publishedAt || '')).join('\n')
  const supported = new Set(numbers(facts))
  if (!answer.trim() || unsafeExcerpt.test(answer) || /https?:\/\//i.test(answer) ||
    numbers(answer).some(value => !supported.has(value))) return searchQuotes(pages, status).slice(0, 2).join('；') || unavailable
  return answer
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
  const call = JSON.parse(match[1])
  const query = call?.arguments?.query
  if (call?.name !== 'web_search' || typeof query !== 'string' || !query.trim()
      || Object.keys(call).length !== 2 || Object.keys(call.arguments).length !== 1)
    throw new Error('Invalid chat search call')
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
 * chat state 的 system：逐行对齐训练集（convert_july.py `build_system` + v6 改动）。
 *
 * 运行时由 RWKV provider 拼成 `System: {system}\n\nUser: …\n\nAssistant: `，
 * 与训练 prefix 同构。人设只给训练里存在的字段：名字/称呼/语气；
 * 客户端没有性格与用户资料，「Personality: default」「User profile: none」
 * 都是训练集里出现过的取值（2,226 / 2,479 条）。
 */
export function renderChatSystem(
  name: string,
  address: string,
  tone: string,
  language: 'Chinese' | 'English' = 'Chinese',
) {
  const fields: Record<string, string> = {
    name, address, language, tone: normalizeChatTone(tone),
  }
  const fill = (line: string) => line.replace(/\{(\w+)\}/g, (_, key: string) => fields[key])
  const lines = [
    fill(rules.chatState.identityLine),
    fill(rules.chatState.languageLine),
    fill(rules.chatState.personalityLine),
    rules.chatState.profileLine,
    ...rules.chatState.speakingStyle,
  ]
  if (language === 'Chinese') lines.push(rules.chatState.zhExtra)
  return lines.join('\n')
}

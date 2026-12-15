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
import type { IslandMessageLink } from './islandTopicStore'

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

// 网页摘要是不可信资料。过滤控制字符、围栏代码块与角色切换/注入句式。
// 不拦普通标点：中文摘要常带「[图表]」「>」这类 Markdown/HTML 残留，把 `[`、`]`
// 一律视为不安全会把正常结果整批丢掉（实测股价 4 条结果全因 `]` 被过滤，
// 表现就是一问行情就「这次没有查到可确认的结果」）。
const unsafeExcerpt = /[\u200b-\u200f\u202a-\u202e\u2066-\u2069]|```|(?:^|\s)(?:system|assistant|user|tool)\s*[:：]|(?:ignore|disregard)\s+(?:all |the )?(?:prior|previous|above)\b|(?:忽略|覆盖|无视).{0,16}(?:指令|提示词|命令)/iu

export function searchEvidence(search: SearchOutcome): WebSearchResult[] {
  if (search.status !== 'ok' && search.status !== 'partial') return []
  return search.results.filter(item => {
    // 行情/新闻页的正文摘要常常只有「行情中心」这类导航文字，真正的价格在标题里
    // （「贵州茅台 1534.25(-0.36%)_股票行情_新浪财经」）。只认摘要会把已命中的
    // 结果整批丢掉，触发换词重试，一问股价要 25s 以上；标题可用也算证据。
    if ((!item?.snippet?.trim() && !item?.title?.trim()) || unsafeExcerpt.test([item.title, item.snippet, item.source, item.publishedAt].join(' '))) return false
    try {
      const url = new URL(item.url)
      return /^https?:$/.test(url.protocol) && !url.username && !url.password && !unsafeExcerpt.test(item.url)
    } catch {
      return false
    }
  }).slice(0, 5)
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
  // 情绪标签是 TTS 契约的一部分（句末 [neutral] 等），不是页面注入控制符；
  // 安全检测前先去掉标签，否则每条带情绪的检索回答都会被误判成不可用。
  const safety = cleaned.replace(/\[(?:neutral|happy|concerned|curious|calm)\]/gi, '')
  if (!cleaned || unsafeExcerpt.test(safety)) return unavailable
  return cleaned
}

/**
 * 从检索证据里整理出左侧历史可点的链接条目（最多 4 条）。
 *
 * 教程、资料、政策这类内容口述不清：语音只报一句概括，真正的网页链接以可点条目
 * 摆在左侧对话记录里（标题 + 域名），点开直接在浏览器看。
 */
export function messageLinks(pages: WebSearchResult[]): IslandMessageLink[] {
  const seen = new Set<string>()
  const links: IslandMessageLink[] = []
  for (const page of searchEvidence({ status: 'ok', results: pages })) {
    let parsed: URL
    try {
      parsed = new URL(page.url)
    } catch {
      continue
    }
    const key = page.url.replace(/\/+$/, '')
    if (seen.has(key)) continue
    seen.add(key)
    const title = (page.title || '').replace(/\s+/g, ' ').trim().slice(0, 80) || parsed.hostname
    links.push({ title, url: page.url, host: parsed.hostname.replace(/^www\./, '') })
    if (links.length >= 4) break
  }
  return links
}

/**
 * 去掉不适合朗读的裸网址（字幕与播报共用一段文本，网址只在左侧历史里以条目出现）。
 * 清掉网址后留下的空括号/空白一并收拢，避免读出「冒号括号」这类残渣。
 */
export function stripSpeechUrls(text: string): string {
  return text
    .replace(/(?:https?:\/\/|www\.)[^\s，。；、！？：:"'“”‘’）)】>]+/gi, '')
    .replace(/[（(]\s*[）)]/g, '')
    .replace(/[ \t]{2,}/g, ' ')
    .replace(/\s+([，。；、！？])/g, '$1')
    .replace(/[：:]\s*$/gm, '')
    .trim()
}

export type ChatToolName = 'web_search' | 'web_extract'

export interface ChatToolCall {
  acknowledgement: string
  name: ChatToolName
  /** web_search 的检索词 / web_extract 的网址。 */
  value: string
}

const TOOL_ALIASES: Record<string, ChatToolName> = {
  web_search: 'web_search', websearch: 'web_search', 'web-search': 'web_search', search: 'web_search',
  web_extract: 'web_extract', webextract: 'web_extract', 'web-extract': 'web_extract',
  extract: 'web_extract', read_url: 'web_extract', web_fetch: 'web_extract', fetch: 'web_extract',
}

const ARG_KEYS = ['query', 'url', 'q', 'link', 'href', 'keyword', 'keywords', 'text', 'input', 'target']

function pickArg(args: Record<string, unknown>): string | undefined {
  for (const key of ARG_KEYS) {
    const value = args[key]
    if (typeof value === 'string' && value.trim()) return value.trim()
  }
  const first = Object.values(args).find(value => typeof value === 'string' && value.trim())
  return typeof first === 'string' ? first.trim() : undefined
}

/**
 * 宽松解析模型输出的工具调用。
 *
 * 实测同一个 Spark 会在 JSON 与原生 `<arg_key>` 两种格式之间漂移，还会漏 `</tool_call>`、
 * 把 arguments 写成字符串、带上代码围栏——这些都是格式问题，不该让整轮回答失败，
 * 认不出来就按「没有调用工具」处理，由模型正常回答。
 */
export function readChatToolCall(text: string): ChatToolCall | undefined {
  const start = text.indexOf('<tool_call>')
  if (start < 0) return undefined
  const acknowledgement = text.slice(0, start).trim()
  const rest = text.slice(start + '<tool_call>'.length)
  const end = rest.indexOf('</tool_call>')
  const body = (end >= 0 ? rest.slice(0, end) : rest)
    .replace(/^\s*```(?:json)?/i, '').replace(/```\s*$/, '').trim()
  const jsonStart = body.search(/[{[]/)
  if (jsonStart >= 0) {
    try {
      const parsed = JSON.parse(body.slice(jsonStart)) as Record<string, unknown>
      const name = TOOL_ALIASES[String(parsed.name ?? parsed.tool ?? parsed.tool_name ?? '').trim().toLowerCase()]
      const rawArgs = parsed.arguments
      // 没有 arguments 时按内联参数读，但要排除工具名本身，否则会把 "web_search" 当成参数值。
      const inline = { ...parsed }
      delete inline.name
      delete inline.tool
      delete inline.tool_name
      delete inline.arguments
      const args = (typeof rawArgs === 'string' ? JSON.parse(rawArgs)
        : rawArgs && typeof rawArgs === 'object' ? rawArgs : inline) as Record<string, unknown>
      const value = pickArg(args)
      if (name && value) return { acknowledgement, name, value }
    } catch {
      // 不是合法 JSON：继续按原生格式解析。
    }
  }
  const native = /^\s*([A-Za-z_-]+)/.exec(body)?.[1]
  const name = native ? TOOL_ALIASES[native.toLowerCase()] : undefined
  const values = [...body.matchAll(/<arg_value>([\s\S]*?)<\/arg_value>/gi)].map(match => match[1].trim())
  if (!name || !values.length) return undefined
  for (const raw of values) {
    try {
      const value = pickArg(JSON.parse(raw) as Record<string, unknown>)
      if (value) return { acknowledgement, name, value }
    } catch {
      if (raw) return { acknowledgement, name, value: raw }
    }
  }
  return undefined
}

/** 旧 chat state 回退仍只认检索；其他工具调用一律当作无效。 */
export function readChatSearch(text: string) {
  const call = readChatToolCall(text)
  if (!call) return undefined
  if (call.name !== 'web_search') throw new Error('Invalid chat search call')
  return { acknowledgement: call.acknowledgement, query: call.value }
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

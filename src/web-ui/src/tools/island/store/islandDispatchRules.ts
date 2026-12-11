/**
 * 灵动岛现行入口的确定性规则（纯函数，无 Tauri/store 依赖）。
 *
 * 从 `islandDispatch.ts` 提取，供回放夹具直接测试；`islandDispatch.ts`
 * 原样重导出，运行时行为不变。规则顺序见 `islandDispatchRules.test.ts`。
 */

/** 显式「搜索/查一下」快路径：只取词条，不经过 LLM 路由。 */
const SEARCH_VERB_RE = /^(?:嗯[，,、\s]*|哎[，,、\s]*)?(?:(?:请|请帮我|帮我|帮忙|给我|替我|麻烦(?:你)?)\s*)*(?:搜索|搜一下|搜一搜|搜搜看|搜搜|查一下|查一查|查查|查询)\s*(.+)$/u
const NON_WEB_SEARCH_RE = /浏览器|百度|谷歌|google|bing|必应|网址|链接|网站|网页|页面|任务|委托|项目|进度|文件|代码|目录|报告|整理|汇总|分析|写成|生成|做成|制作|文档|表格|PPT|提纲|对比|方案/i

export function directSearchQuery(text: string, hasMaterials = false): string | undefined {
  if (hasMaterials) return
  const match = SEARCH_VERB_RE.exec(text.trim())
  if (!match) return
  const query = match[1]
    .replace(/^(?:一下|下|看看|看|吧)\s*/, '')
    .split(/[，,。；;！!？?]/)[0]
    .trim()
  if (Array.from(query).length < 2 || NON_WEB_SEARCH_RE.test(query)) return
  return query
}

/** 时效型事实（金价/天气/汇率等）：路由误判为 qa/clarify 时也强制先检索。 */
const REALTIME_FACT_RE = /(金价|银价|股价|汇率|天气|气温|油价|房价|比分|赛况|新闻|热搜|利率|政策)/
const REALTIME_TIME_RE = /(今天|今日|现在|最新|实时|当前|本周|这周|今年|本月)/
const COMPLEX_REQUEST_RE = /(报告|整理|汇总|分析|写成|生成|做成|制作|对比|PPT|提纲|方案|计划)/i

export function realtimeInfoQuery(text: string, hasMaterials = false): string | undefined {
  if (hasMaterials || COMPLEX_REQUEST_RE.test(text) || !REALTIME_FACT_RE.test(text)) return
  if (!REALTIME_TIME_RE.test(text) && !/(多少|是多少|怎么样|如何|涨|跌)/.test(text)) return
  return text.trim()
}

/** 确定性百度导航；返回结构是 `Decision` 的 navigate 子集。 */
export function baiduNavigation(text: string): { kind: 'navigate'; url: string; steps: string[] } | undefined {
  const phrase = text.trim().replace(/^(?:请)?(?:帮我)?/, '').replace(/[。！!]+$/, '')
  const match = /^(?:打开浏览器[，,、\s]*(?:然后|再)?\s*)?(?:打开|访问|浏览|用|在)?百度(?:[，,、\s]*(?:然后|再)?\s*(?:搜索|搜一下|查一下|查询)\s*(?:一下|下)?\s*[“「"]?([^”」"。，,；;！？]{1,100})[”」"]?)?$/.exec(phrase)
  if (!match || (match[1] && /然后|并且|接着/.test(match[1]))) return
  let query = match[1]?.trim()
  if (query && /^(?:[A-Z]\s+)+[A-Z]$/.test(query)) query = query.replace(/\s+/g, '')
  const url = new URL(query ? 'https://www.baidu.com/s' : 'https://www.baidu.com/')
  if (query) url.searchParams.set('wd', query)
  return { kind: 'navigate', url: url.href, steps: [] }
}

/** 导航 URL 规范化：请求内显式 URL 优先，口述百度回退，仅接受 http(s)。 */
export function navigationUrl(raw: unknown, request: string): string | undefined {
  const input = typeof raw === 'string' ? raw.trim() : ''
  const explicit = request.match(/https?:\/\/[^\s，。！？、“”<>]+/i)?.[0]
  let candidate = explicit || input
  if ((!candidate || candidate === '百度') && /百度/.test(request)) candidate = 'www.baidu.com'
  if (/^(?:[\w-]+\.)+[a-z]{2,}(?=[:/?#]|$)/i.test(candidate)) candidate = 'https://' + candidate
  try {
    const url = new URL(candidate)
    if (['http:', 'https:'].includes(url.protocol) && !url.username && !url.password) return url.href
  } catch { /* Ask for a URL when the destination cannot be resolved. */ }
}

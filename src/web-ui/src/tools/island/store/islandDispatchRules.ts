/**
 * 宿主只通过 resolveJevDecision 判定语义。历史文字规则仅留作基线测试。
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

/** 意图守卫：修正线性头的词面误判（知识问句被判成操作、实体查询被判错类）。
 *
 * 只覆盖固定句式，未命中一律交给模型；顺序 = 知识问答优先，其次实体查询。
 * 对应 270 条评测集的错题分析（qa 疑问句、项目/任务/委托交叉、示例请求）。
 */
export type GuardedIntent = 'qa' | 'desktop' | 'followup' | 'tasks' | 'projects'

const HOWTO_RE = /怎么|如何|怎样/
const WHY_RE = /^(?:请问|想问)?\s*(?:为什么|为何)/
const PERSONAL_REQUEST_RE = /帮我|请你|麻烦你|替我|给我/
const QUANTITY_RE = /多少|多久|多大|多长|几/
const AUX_RE = /会|能|需要|消耗|占|花|用/
const QUESTION_END_RE = /[？?]\s*$/
const REQUEST_RE = /(?:帮我|请你|麻烦你|替我|给我).{0,6}(?:打开|操作|设置|调整|切换|复制|移动|删除|创建|新建|生成|制作|做|写|查|搜|安装|卸载)/
const STANDARD_RE = /用什么标准|哪些标准|什么标准|衡量标准/
const SUMMARY_RE = /总结(?:一下)?(?:这段话|这段|这段文字|上文|内容)/
const EXAMPLE_RE = /示例|例子|样例|举例/
const EXAMPLE_ACTION_RE = /生成|制作|做一份|做个|做一个|写一份|画/
const GENERAL_RE = /一般|通常|常见/
const GENERAL_ASK_RE = /哪些|什么|怎么|如何|多少|意思|原因|办法|阶段|标准|误区/
const DEFINE_RE = /是什么|什么意思|啥意思|为什么|为何|区别|差别|差在哪/
const ENTITY_RE = /项目|任务|委托|待办|事项|提醒|工作台|进度|状态/
const PROJECT_TASK_RE = /(?:项目|下面|下|里|内).{0,12}(?:几项|几个|多少|哪些)任务|项目.{0,8}(?:下面|下|里|内).{0,10}任务|任务.{0,12}(?:属于|在).{0,6}项目/
const TASK_ACTION_RE = /删除|删掉|新建|创建|添加|加一条|改名|重命名|关闭|停止/
const TASK_COUNT_RE = /几项任务|几个任务/
const COMMISSION_RE = /委托.{0,10}(?:哪些|哪几个|有没有|显示|列出|找找|所有|几个)|(?:有哪些|哪几个|有没有|显示|列出|找找|所有|几个).{0,10}委托/
const PROJECT_LIST_RE = /(?:所有|全部|列出|显示|看看|有哪些|哪些|多少个?|几个|拉一下|拉取).{0,6}项目|项目.{0,6}(?:总数|名称|简介|列表|多少个?|有多少)|有没有.{0,8}叫.{0,8}项目/
const FOLLOWUP_CUE_RE = /继续|接着|沿用|照旧|原来|之前|上次|上一次|原计划/
/** 工作台跟进语义：JEV-2 只分 delegate/projects/tasks，靠这条回落到 followup。 */
export function isFollowupCue(text: string): boolean {
  return FOLLOWUP_CUE_RE.test(text)
}

/** JEV-1 的 action 类混了导航与桌面操作；窗口/系统动作回桌面，其余按导航处理。 */
const DESKTOP_CUE_RE = /窗口|屏幕|任务栏|托盘|系统设置|无痕|音量|亮度|安装|卸载|重命名|改名为|复制到|移动到/
const WEB_OBJ_RE = /网址|网站|链接|网页|浏览器/
export function isDesktopActionCue(text: string): boolean {
  return DESKTOP_CUE_RE.test(text) && !WEB_OBJ_RE.test(text)
}

interface JevHeadResult {
  label: string
  confidence: number
  probabilities: Record<string, number>
}

export interface TextIntent {
  label: string
  probabilities: Record<string, number>
  latency_ms: number
  head?: string
  sub_label?: string
  sub_probabilities?: Record<string, number>
  legacy_probabilities?: Record<string, number>
  continuation?: JevHeadResult
  completeness?: JevHeadResult
  semantic?: JevHeadResult
  lookup?: JevHeadResult
  model_version?: string
  feature_version?: string
}

const WORKBENCH_MIN = 0.70
const DELEGATE_MIN = 0.85

function confident(score: number | undefined, threshold: number): boolean {
  return score !== undefined && score >= threshold && score <= 1
}

/** 缺少模型证据时不能把 workbench 默认转换成新委托。 */
export function intentHint(intent: TextIntent | undefined, _text: string): string | undefined {
  if (!intent) return
  if (intent.head !== 'route-v1') {
    if (intent.label === 'followup' && !confident(intent.probabilities.followup, 0.75)) return 'clarify'
    if (intent.label === 'delegate' && !confident(intent.probabilities.delegate, DELEGATE_MIN)) return 'clarify'
    return intent.label
  }
  if (!confident(intent.probabilities[intent.label], 0.5)) return 'clarify'
  switch (intent.label) {
    case 'chat': return 'qa'
    case 'tool': return 'search'
    case 'action': {
      const sub = intent.sub_label
      if ((sub === 'navigate' || sub === 'desktop') && confident(intent.sub_probabilities?.[sub], 0.70)) return sub
      return 'clarify'
    }
    case 'workbench': {
      const sub = intent.sub_label
      if (sub !== 'delegate' && sub !== 'projects' && sub !== 'tasks') return 'clarify'
      if (sub === 'delegate' && !confident(intent.probabilities.workbench, DELEGATE_MIN)) return 'clarify'
      return confident(intent.sub_probabilities?.[sub], sub === 'delegate' ? DELEGATE_MIN : WORKBENCH_MIN)
        ? sub : 'clarify'
    }
  }
}

export function intentNeedsTool(intent: TextIntent | undefined, legacyThreshold: number): boolean {
  if (!intent) return false
  if (intent.head === 'route-v1') return intent.label !== 'chat'
  return confident(1 - (intent.probabilities.qa ?? 1), legacyThreshold)
}

export type PendingAction = 'search' | 'navigate' | 'file' | 'followup'

/** 已决定追问后才选问题。次级证据只用于提问，不能据此启动工具。 */
export function clarificationSlot(guess: TextIntent | undefined, taskCount: number, taskChoice: boolean): PendingAction {
  const semantic = guess?.semantic
  if (taskChoice) return taskCount > 0 ? 'followup' : 'file'
  if (semantic?.label === 'navigate' || semantic?.label === 'search') return semantic.label
  if (semantic?.label === 'followup' && taskCount > 1) return 'followup'
  if (semantic?.label !== 'clarify') return 'file'
  const { search, navigate, delegate, followup } = semantic.probabilities
  if (taskCount > 1 && Math.max(followup, delegate) > Math.max(search, navigate)) return 'followup'
  if (guess?.label === 'action' && navigate > search) return 'navigate'
  if (guess?.label === 'tool' && search > navigate) return 'search'
  return 'file'
}

export interface JevDecisionInput {
  text: string
  hasMaterials: boolean
  tasks: readonly { id: string; title: string }[]
  linkedTaskIds?: readonly string[]
  locale?: string
  pending?: PendingAction
  guess?: TextIntent
  legacyThreshold: number
}

export interface JevDecision {
  hint: string
  reason: string
  taskId?: string
  questionKey?: string
}

/** 只使用宿主已过滤的相关任务。链接失效不能误投给其他任务。 */
function followupDecision({ tasks, linkedTaskIds }: JevDecisionInput): JevDecision {
  const candidates = linkedTaskIds ? tasks.filter(task => linkedTaskIds.includes(task.id)) : tasks
  if (candidates.length === 1 && candidates[0].id.trim()) {
    return { hint: 'followup', taskId: candidates[0].id, reason: 'unique-task' }
  }
  return { hint: 'clarify', questionKey: 'islandTasks.pick', reason: 'task-target' }
}

const SEMANTIC = ['qa', 'search', 'desktop', 'navigate', 'delegate', 'projects', 'tasks', 'followup', 'clarify', 'cancel']

function validScores(scores: Record<string, number> | undefined, label: string, labels: string[]): boolean {
  if (!scores || !labels.includes(label) || Object.keys(scores).length !== labels.length) return false
  let total = 0
  for (const key of labels) {
    const p = scores[key]
    if (!Number.isFinite(p) || p < 0 || p > 1 || p > scores[label]) return false
    total += p
  }
  return Math.abs(total - 1) <= 1e-5
}

function validDimension(result: JevHeadResult, labels: string[]): boolean {
  return validScores(result.probabilities, result.label, labels) && result.probabilities[result.label] === result.confidence
}

/** 旧版回退才允许生成模型提出一次搜索。未分类和带材料的会话不得由模型自行联网。 */
export function allowChatSearch(guess: TextIntent | undefined, hasMaterials: boolean): boolean {
  return !!guess && !guess.semantic && !guess.model_version && !guess.feature_version && !hasMaterials &&
    (guess.head === 'route-v1' || guess.head === 'legacy-v1')
}

/** 十类动作头区分口头问答、查询和写入，宿主始终保留目标和权限检查。 */
function semanticDecision(input: JevDecisionInput, guess: TextIntent, semantic: JevHeadResult): JevDecision {
  const { continuation, completeness, lookup } = guess
  const chinese = input.locale?.split(/[-_]/)[0].toLowerCase() === 'zh'
  const { label, confidence } = semantic
  const unsure = { hint: 'clarify', reason: 'uncertain-intent' }
  if (guess.feature_version !== 'spec-base-seedq' || !validDimension(semantic, SEMANTIC) ||
    (continuation && !validDimension(continuation, ['new', 'followup'])) ||
    (completeness && !validDimension(completeness, ['complete', 'missing']))) {
    return { hint: 'qa', reason: 'invalid-model' }
  }
  if (label === 'cancel') {
    return input.pending && confident(confidence, 0.70)
      ? { hint: 'cancel', reason: 'pending-cancel' } : { hint: 'qa', reason: 'no-pending-action' }
  }
  if (label === 'qa') return { hint: 'qa', reason: 'semantic-chat' }
  if (input.hasMaterials && (label === 'search' || label === 'desktop')) {
    return { hint: 'qa', reason: 'local-materials' }
  }
  if (label === 'clarify' || (completeness?.label === 'missing' && confident(completeness.confidence, 0.70))) {
    return { hint: 'clarify', reason: 'missing-target' }
  }
  if (label === 'search') {
    // 独立的中文二分类头只能否决外联。无主语义证据、缺失对象或校验失败时不发送。
    if (completeness?.label === 'missing') return { hint: 'clarify', reason: 'missing-query' }
    if (!input.locale?.trim() || (chinese && (!completeness || !lookup ||
      !validDimension(lookup, ['local', 'search']) || lookup.label !== 'search' || !confident(lookup.confidence, 0.95)))) {
      return { hint: 'qa', reason: 'unconfirmed-search' }
    }
    return confident(confidence, chinese ? 0.90 : 0.80) ? { hint: label, reason: 'semantic-search' }
      : { hint: 'qa', reason: 'uncertain-search' }
  }
  if (label === 'projects' || label === 'tasks' || label === 'desktop' || label === 'navigate') {
    return confident(confidence, 0.70) ? { hint: label, reason: 'semantic-action' } : unsure
  }
  if (label !== 'delegate' && label !== 'followup') return unsure
  // 完整性头只看到本轮文字。唯一有效的已关联任务能补齐省略的目标，
  // 不能补齐真正缺失的参数，也不能给新委托放宽条件。
  const linkedEdit = label === 'followup' && confident(confidence, 0.80) &&
    continuation?.label === 'followup' && confident(continuation.confidence, 0.90) &&
    input.linkedTaskIds?.length === 1 && input.tasks.some(task => task.id === input.linkedTaskIds?.[0] && task.id.trim()) &&
    completeness?.label === 'complete' && completeness.confidence > 0.50
  if (!input.locale?.trim() || (chinese && (!continuation || !completeness)) ||
    (!linkedEdit && completeness && (completeness.label !== 'complete' || !confident(completeness.confidence, 0.70)))) {
    return { hint: 'clarify', reason: 'incomplete-task' }
  }
  if (label === 'followup') {
    if (!confident(confidence, 0.75) ||
      (continuation && (continuation.label !== 'followup' || !confident(continuation.confidence, 0.50)))) return unsure
    return followupDecision(input)
  }
  const routeEvidence = guess.head === 'route-v1' &&
    validScores(guess.probabilities, guess.label, ['chat', 'tool', 'action', 'workbench']) &&
    confident(guess.probabilities[guess.label], 0.50)
  const legacyEvidence = guess.head === 'legacy-v1' && guess.label === 'delegate' &&
    validScores(guess.probabilities, guess.label, ['qa', 'desktop', 'navigate', 'delegate', 'followup', 'projects', 'tasks', 'clarify']) &&
    confident(guess.probabilities.delegate, DELEGATE_MIN)
  if ((!routeEvidence && !legacyEvidence) ||
    !confident(confidence, 0.70) || guess.sub_label !== 'delegate' ||
    !validScores(guess.sub_probabilities, 'delegate', ['delegate', 'projects', 'tasks']) ||
    !confident(guess.sub_probabilities?.delegate, DELEGATE_MIN) ||
    (continuation && (continuation.label !== 'new' || !confident(continuation.confidence, 0.50)))) {
    return { hint: 'clarify', reason: 'uncertain-task' }
  }
  return { hint: label, reason: 'semantic-delegate' }
}

/** 文字仅供模型理解和参数解析。动作由模型结果及宿主状态共同决定。 */
export function resolveJevDecision(input: JevDecisionInput): JevDecision {
  const { text, guess, legacyThreshold } = input
  if (!guess) return { hint: 'qa', reason: 'unavailable' }
  if (guess.semantic) return semanticDecision(input, guess, guess.semantic)
  if (guess.model_version || guess.feature_version) return { hint: 'qa', reason: 'missing-semantic' }
  const hint = intentHint(guess, text)
  const workbench = guess.head === 'route-v1' && guess.label === 'workbench'
  const continuation = guess.continuation
  const legacy = guess.legacy_probabilities
  const missing = guess.completeness
    ? guess.completeness.label === 'missing' && confident(guess.completeness.confidence, 0.70)
    : confident(legacy?.clarify, 0.70)
  if (missing) return { hint: 'clarify', reason: 'missing-target' }
  const resume = continuation
    ? continuation.label === 'followup' && confident(continuation.confidence, 0.75)
    : confident(legacy?.followup, 0.75)
  // 二级头只见过新建和查询，不能用新建委托的门槛否决续办。
  const taskRoute = workbench && confident(guess.probabilities.workbench, WORKBENCH_MIN)
  if (hint === 'followup' && continuation && !resume) {
    return { hint: 'clarify', reason: 'uncertain-task' }
  }
  if (hint === 'followup' || (taskRoute && resume && hint !== 'projects' && hint !== 'tasks')) {
    return followupDecision(input)
  }
  if (hint === 'delegate' && (
    (continuation && (continuation.label !== 'new' || !confident(continuation.confidence, 0.75))) ||
    (guess.completeness && (guess.completeness.label !== 'complete' || !confident(guess.completeness.confidence, 0.70)))
  )) {
    return { hint: 'clarify', reason: 'uncertain-task' }
  }
  if (hint === 'clarify' && (workbench || guess.label === 'delegate')) {
    return { hint, reason: 'uncertain-task' }
  }
  if (hint === 'clarify') return { hint, reason: 'uncertain-intent' }
  if (!hint || !intentNeedsTool(guess, legacyThreshold)) return { hint: 'qa', reason: 'chat' }
  return { hint, reason: guess.head ?? 'legacy' }
}

const STATUS_RE = /做了吗|完成了吗|做完了吗|好了吗|做到哪|进行到哪/
const STATUS_OBJ_RE = /那项|这项|任务|委托|事项|项目/
const WHERE_RE = /(?:那项|这项|那个任务|这个任务).{0,8}(?:在哪里|在哪|哪儿)/
const FILE_OP_RE = /改名|重命名|复制到|移动到|另存|删除/
const FILE_OBJ_RE = /文件|文件夹|桌面|下载/
const FORMAT_RE = /换成|改成|改为|加一栏|加一行|增加一栏/
const FORMAT_OBJ_RE = /任务|那项|这项|原有|清单/

export function deterministicIntentGuard(text: string, hasMaterials = false): { label: GuardedIntent; rule: string } | undefined {
  const input = text.trim()
  if (!input) return
  if (HOWTO_RE.test(input) && !REQUEST_RE.test(input)) return { label: 'qa', rule: 'howto' }
  if (WHY_RE.test(input) && !PERSONAL_REQUEST_RE.test(input)) return { label: 'qa', rule: 'why' }
  if (STANDARD_RE.test(input)) return { label: 'qa', rule: 'standard' }
  if (SUMMARY_RE.test(input)) return { label: 'qa', rule: 'summary' }
  if (EXAMPLE_RE.test(input) && !EXAMPLE_ACTION_RE.test(input)) return { label: 'qa', rule: 'example' }
  if (GENERAL_RE.test(input) && GENERAL_ASK_RE.test(input)) return { label: 'qa', rule: 'general' }
  if (!hasMaterials && DEFINE_RE.test(input) && !ENTITY_RE.test(input) && !PERSONAL_REQUEST_RE.test(input)) return { label: 'qa', rule: 'define' }
  if (!hasMaterials && QUESTION_END_RE.test(input) && QUANTITY_RE.test(input) && AUX_RE.test(input) && !ENTITY_RE.test(input)) return { label: 'qa', rule: 'quantity' }
  if ((PROJECT_TASK_RE.test(input) || TASK_COUNT_RE.test(input)) && !TASK_ACTION_RE.test(input) && !FOLLOWUP_CUE_RE.test(input)) return { label: 'tasks', rule: 'project-task' }
  if (COMMISSION_RE.test(input)) return { label: 'tasks', rule: 'commission' }
  if (STATUS_RE.test(input) && STATUS_OBJ_RE.test(input)) return { label: 'tasks', rule: 'task-status' }
  if (WHERE_RE.test(input)) return { label: 'tasks', rule: 'task-where' }
  if (FILE_OP_RE.test(input) && FILE_OBJ_RE.test(input) && !/网页|链接|网址/.test(input)) return { label: 'desktop', rule: 'file-op' }
  if (!hasMaterials && FORMAT_RE.test(input) && FORMAT_OBJ_RE.test(input)) return { label: 'followup', rule: 'format' }
  if (PROJECT_LIST_RE.test(input) && !/任务|委托/.test(input) && !/这个项目|那个项目|该项目/.test(input)) return { label: 'projects', rule: 'project-list' }
}

/** 「回到刚才的网址」：从对话历史里取最近一个 http(s) 链接。 */
const RECALL_URL_RE = /(?:刚才|上次|之前|那个|这个).{0,6}(?:网址|链接|网站|页面)|回到.{0,4}(?:网址|链接|网站|页面)/
const URL_RE = /https?:\/\/[^\s，。！？、“”<>]+/i

export function historyNavigationUrl(text: string, history: { role: string; content: string }[]): string | undefined {
  if (!RECALL_URL_RE.test(text)) return
  for (const message of [...history].reverse()) {
    const match = message.content.match(URL_RE)
    if (match) return match[0]
  }
}

/** 导航 URL 规范化：仅接受 http(s) 与裸域名，不能按品牌推断地址。 */
export function navigationUrl(raw: unknown, request: string): string | undefined {
  const input = typeof raw === 'string' ? raw.trim() : ''
  const matches = request.match(/https?:\/\/[^\s，。！？、“”<>]+/gi)
  if (matches && new Set(matches).size > 1) return
  const explicit = matches?.[0]
  let candidate = explicit || input
  if (/\s/.test(candidate)) return
  if (/^(?:[\w-]+\.)+[a-z]{2,}(?=[:/?#]|$)/i.test(candidate)) candidate = 'https://' + candidate
  try {
    const url = new URL(candidate)
    if (['http:', 'https:'].includes(url.protocol) && !url.username && !url.password) return url.href
  } catch { /* Ask for a URL when the destination cannot be resolved. */ }
}

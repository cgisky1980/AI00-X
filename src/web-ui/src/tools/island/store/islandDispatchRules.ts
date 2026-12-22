/**
 * 灵动岛语义调度契约：本地 JEV 头提供证据，宿主只做阈值与结构校验。
 *
 * 这里不保留任何语言词面规则（「打开/搜索/帮我」这类词表）：词表既覆盖不了
 * 同一语言的不同说法，也覆盖不了多语言。语言判断一律来自 JEV 语义头；语义头
 * 缺失（旧版本包、加载失败）时返回 hint = 'model'，交给决策模型用提示词判断，
 * 宿主不用词表猜。
 */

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
  cua_route?: JevHeadResult
  cua_action?: JevHeadResult
  cua_args?: JevHeadResult
  model_version?: string
  feature_version?: string
}

const DELEGATE_MIN = 0.85

function confident(score: number | undefined, threshold: number): boolean {
  return score !== undefined && score >= threshold && score <= 1
}

/** 本地头给不出证据：交给决策模型（提示词）判断，不用词表兜底。 */
export const MODEL_HINT = 'model'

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
  /** 本轮附件里有窗口（窗口附件应走界面操作/CUA，而不是由材料规则强制降级成 QA）。 */
  windowAttachment?: boolean
  tasks: readonly { id: string; title: string }[]
  linkedTaskIds?: readonly string[]
  locale?: string
  pending?: PendingAction
  guess?: TextIntent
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

/**
 * CUA 专用路由头：置信 ≥0.90 命中窗口/桌面任务时建议桌面操作，可覆盖语义头
 * 误判出的 search / tasks·projects / 低置信 qa·clarify 等（v6 校准 @0.90 P0.958/R0.902）；
 * 真实检索等非窗口请求由 route 头自身否决。
 */
export function cuaRouteDecision(guess: TextIntent | undefined, text = ''): JevDecision | undefined {
  const route = guess?.cua_route
  if (!route || route.label !== 'cua' || !validDimension(route, ['other', 'cua'])) return undefined
  if (confident(route.confidence, 0.90)) return { hint: 'desktop', reason: 'cua-route' }
  // 口语点名了桌面应用、粗路由判为动作/工作台、CUA 路由头已明显倾向 cua（≥0.70）：
  // 覆盖「Chrome标签页列表里有哪些页面」这类被语义头判 tasks、置信略低于 0.90 的窗口任务；
  // 未点名应用的请求仍须 ≥0.90，避免把检索/问答误送桌面操作。
  const coarse = guess?.label
  if (confident(route.confidence, 0.70) && (coarse === 'action' || coarse === 'workbench') && mentionedAppLabel(text)) {
    return { hint: 'desktop', reason: 'cua-route-app-mention' }
  }
  return undefined
}

export type CuaActionLabel = 'read' | 'write' | 'control'
export type CuaArgsLabel = 'complete' | 'missing'

export interface CuaHeadsHint {
  action?: CuaActionLabel
  args?: CuaArgsLabel
  /** JEV 版本包 model_version：仅用于遥测按版本归因，不参与分派判断。 */
  modelVersion?: string
}

const CUA_ACTION_LABELS = ['read', 'write', 'control']
const CUA_ARGS_LABELS = ['complete', 'missing']

/** 从 CUA 专用 action/args 头提取高置信提示；只供执行层参考，不绕过目标门禁与写审批。 */
export function cuaHeadsHint(guess: TextIntent | undefined): CuaHeadsHint {
  const hint: CuaHeadsHint = {}
  if (guess?.model_version) hint.modelVersion = guess.model_version
  const action = guess?.cua_action
  if (action && validDimension(action, CUA_ACTION_LABELS) && confident(action.confidence, 0.85) &&
    (action.label === 'read' || action.label === 'write' || action.label === 'control')) {
    hint.action = action.label
  }
  const args = guess?.cua_args
  if (args && validDimension(args, CUA_ARGS_LABELS) && confident(args.confidence, 0.85) &&
    (args.label === 'complete' || args.label === 'missing')) {
    hint.args = args.label
  }
  return hint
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
    return { hint: MODEL_HINT, reason: 'invalid-model' }
  }
  const cua = cuaRouteDecision(guess, input.text)
  if (label === 'cancel') {
    if (input.pending && confident(confidence, 0.70)) {
      return { hint: 'cancel', reason: 'pending-cancel' }
    }
    // 粗路由把请求判成工作台/动作而不是闲聊，语义头却给 cancel（且没有待确认动作）：
    // 这不是取消，而是「想做一件事但信息不全」（实测「订机票」）
    // route=workbench/tasks、semantic=cancel 0.62。按追问处理，由宿主弹 ask 卡片补齐。
    if (!input.pending && (guess.label === 'workbench' || guess.label === 'action')) {
      return { hint: 'clarify', reason: 'incomplete-action' }
    }
    return { hint: 'qa', reason: 'no-pending-action' }
  }
  if (label === 'qa') {
    // 语义头低置信判 qa（如「去微信窗口翻聊天记录」0.53）而 CUA 头高置信时，按桌面操作处理。
    if (cua && !confident(confidence, 0.90)) return cua
    // 语义头高置信判 qa 但 CUA 路由头非常确定（≥0.95）、口令明确点名桌面应用、且不是
    // 「怎么/如何/区别」这类知识问法时，按窗口任务处理：实测「计算器现在显示什么数字」
    // 被判 semantic=qa 高置信、cua_route=0.96，结果被当闲聊而不是读计算器窗口。
    const route = guess.cua_route
    const strongCua = Boolean(route && route.label === 'cua' && validDimension(route, ['other', 'cua']) &&
      confident(route.confidence, 0.95))
    if (cua && strongCua && mentionedAppAlias(input.text) && !KNOWLEDGE_QUESTION.test(input.text)) return cua
    // CUA action 头高置信（如 read≥0.95）+ 点名桌面应用 + 非知识问法 + 语义 qa 未到高置信：
    // 即使 cua_route 头被低置信误判成 other，也按桌面窗口任务处理。实测「看一下微信窗口 Silent
    // 最后和我说什么」semantic=qa 0.862、cua_route=other 0.556，但 cua_action=read 0.9999，
    // 只看 cua_route 会落进闲聊，4B 便编出「没有访问权限」「手机里的微信」。
    const action = guess.cua_action
    if (!confident(confidence, 0.90) && action && validDimension(action, CUA_ACTION_LABELS)
      && confident(action.confidence, 0.95) && mentionedAppAlias(input.text)
      && !isKnowledgeQuestion(input.text) && !/(?:是什么|是谁|什么意思|什么软件|介绍|百科)/u.test(input.text)) {
      return { hint: 'desktop', reason: 'cua-action-app-mention' }
    }
    return { hint: 'qa', reason: 'semantic-chat' }
  }
  if (input.hasMaterials && !input.windowAttachment && (label === 'search' || label === 'desktop')) {
    return { hint: 'qa', reason: 'local-materials' }
  }
  if (label === 'clarify' || (completeness?.label === 'missing' && confident(completeness.confidence, 0.70))) {
    // 语义头低置信判 clarify（如「在某应用里给某人发消息」）而 CUA 头高置信时，
    // 按桌面操作处理，缺参由 CUA 流程追问或补全。
    if (cua && label === 'clarify' && !confident(confidence, 0.70)) return cua
    return { hint: 'clarify', reason: 'missing-target' }
  }
  if (label === 'search') {
    // CUA 专用头高置信命中窗口/桌面任务时优先于搜索判断：实测「打开某应用查看群消息」
    // 会被语义头判 search，lookup 也可能确认 search，但真实意图是读取窗口内容。
    // 阈值 0.95 已在 cuaRouteDecision 内保证不误伤真实检索（天气/新闻/股价等）。
    if (cua) return cua
    // 独立的中文二分类头只能否决外联。无主语义证据、缺失对象或校验失败时不发送。
    if (completeness?.label === 'missing') return { hint: 'clarify', reason: 'missing-query' }
    if (!input.locale?.trim() || (chinese && (!completeness || !lookup ||
      !validDimension(lookup, ['local', 'search']) || lookup.label !== 'search' || !confident(lookup.confidence, 0.95)))) {
      // 语义头低置信命中 search（语音常把「去某应用窗口看聊天记录」误判为搜索、lookup 也不确认）时，
      // 不要直接当问答或联网搜索，交决策模型结合上下文判断（可能是 desktop 界面操作）。
      return { hint: MODEL_HINT, reason: 'unconfirmed-search' }
    }
    return confident(confidence, chinese ? 0.90 : 0.80) ? { hint: label, reason: 'semantic-search' }
      : { hint: MODEL_HINT, reason: 'uncertain-search' }
  }
  if (label === 'desktop') {
    // 粗路由已判 action 且语义头 desktop 明显领先时，放宽到 0.60 交桌面操作；其余仍按 0.70。
    const threshold = guess.label === 'action' ? 0.60 : 0.70
    return confident(confidence, threshold) ? { hint: label, reason: 'semantic-action' } : (cua ?? unsure)
  }
  if (label === 'projects' || label === 'tasks' || label === 'navigate') {
    // 语义头判成任务/项目/导航但置信不够高，而 CUA 头高置信时（如「看看当前窗口里写了什么」
    // tasks 0.73、文件管理器 projects 0.72），按桌面操作处理。
    if (cua && !confident(confidence, 0.95)) return cua
    return confident(confidence, 0.70) ? { hint: label, reason: 'semantic-action' } : (cua ?? unsure)
  }
  // 语义头低置信判 delegate/followup（新话题、非续写）而 CUA 头高置信时，按桌面操作处理；
  // 续写头偶发缺失/与语义头矛盾（语义 followup 但续写 new）且口令明确点名了桌面应用时同样归桌面，
  // 避免高置信窗口控制指令（实测「把记事本当前的内容清空掉」，cua_route=0.99）落到 clarify 追问。
  // 高置信续写/文档微调仍保留 followup 语义，避免把「把报告图表对齐」误送 CUA。
  const appNamedFollowup = Boolean(mentionedAppAlias(input.text)) && !KNOWLEDGE_QUESTION.test(input.text)
  const followupConflict = Boolean(continuation && continuation.label !== 'followup')
  if (cua && (label === 'delegate' || label === 'followup') && (
    (continuation?.label === 'new' && !confident(confidence, 0.85)) ||
    (appNamedFollowup && (!confident(confidence, 0.85) || followupConflict))
  )) return cua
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

/**
 * 文字仅供模型理解和参数解析。动作由模型结果及宿主状态共同决定。
 *
 * 只有 JEV 语义头参与判断；没有语义头时返回 MODEL_HINT，由决策模型兜底，
 * 宿主不再按词面规则猜意图（词表无法覆盖多语言）。
 */
export function resolveJevDecision(input: JevDecisionInput): JevDecision {
  const { guess } = input
  if (!guess) return { hint: MODEL_HINT, reason: 'unavailable' }
  if (guess.semantic) return semanticDecision(input, guess, guess.semantic)
  return cuaRouteDecision(guess, input.text) ?? { hint: MODEL_HINT, reason: 'missing-semantic' }
}

/**
 * 窗口附件在场时的调度收口：窗口操作类决策（desktop）与工作台委托（delegate）
 * 一律归为 desktop，由岛内 CUA 直接操作该窗口，绝不再新建工作台任务。
 */
export function windowAttachmentKind(kind: string, windowAttached: boolean): string {
  if (!windowAttached) return kind
  return kind === 'delegate' || kind === 'desktop' ? 'desktop' : kind
}

/**
 * 岛内界面代理 dsh 会话的模型引用。
 *
 * `islandModel()` 的默认值是 `fast`（AIApi 小调用用的网关别名），不是引擎
 * `session/modelCatalog` 里的模型；直接传给 `session/selectModel` 会让会话停在
 * 未选模型状态，prompt 报 `session/model-unavailable`。空白或网关别名返回
 * undefined，让 createWorkbenchPresetSession 按应用主模型解析。
 */
export function islandEngineModel(raw: string | null | undefined): string | undefined {
  const value = (raw ?? '').trim()
  if (!value || ['fast', 'primary', 'auto', 'ai00-auto', 'ai00-salvo'].includes(value)) return undefined
  return value
}

/** 本地/自托管模型引用（32k 上下文且不适合作为界面代理操作员，CUA 固定走远端）。 */
export function isLocalEngineModel(ref: string | null | undefined): boolean {
  const value = (ref ?? '').trim()
  return value === 'local' || value === 'rwkv-local' || value.startsWith('local-model:') || value.startsWith('gguf-local:')
}

export interface WindowMentionCandidate {
  windowId: string
  title: string
  processName: string
  /** 窗口矩形（可选；多窗口命中时按面积挑主窗口）。 */
  rect?: { width: number; height: number }
}

/** 语音识别常把英文应用名拆开（Q Q / We Chat）：去掉空白后比较。 */
function compactName(value: string): string {
  return value.toLowerCase().replace(/\s+/gu, '')
}

/** 应用别名 → 窗口标题/进程名里的匹配关键词（未附窗口时按口令自动找窗口）。 */
const WINDOW_MENTION_ALIASES: ReadonlyArray<{ label: string; mentions: readonly string[]; targets: readonly string[] }> = [
  { label: 'QQ', mentions: ['qq'], targets: ['qq', 'qqnt', 'tim'] },
  { label: '微信', mentions: ['微信', 'weixin', 'wechat', 'vx'], targets: ['weixin', 'wechat', '微信'] },
  { label: '钉钉', mentions: ['钉钉', 'dingtalk'], targets: ['dingtalk', '钉钉'] },
  { label: '飞书', mentions: ['飞书', 'lark', 'feishu'], targets: ['lark', 'feishu', '飞书'] },
  { label: '记事本', mentions: ['记事本', 'notepad'], targets: ['notepad', '记事本'] },
  { label: '计算器', mentions: ['计算器', 'calculator'], targets: ['calculator', 'calc', '计算器'] },
  { label: '终端', mentions: ['终端', 'terminal', 'powershell'], targets: ['terminal', 'powershell', 'windowsterminal', 'cmd', '终端'] },
  { label: 'VSCode', mentions: ['vscode', 'vs code'], targets: ['visualstudiocode', 'vscode', 'code'] },
  { label: '文件资源管理器', mentions: ['文件资源管理器', '资源管理器', 'explorer'], targets: ['explorer', '文件资源管理器'] },
  { label: 'Chrome', mentions: ['chrome', '谷歌浏览器'], targets: ['chrome'] },
  { label: 'Edge', mentions: ['edge'], targets: ['msedge', 'edge'] },
  { label: 'Excel', mentions: ['excel', 'wps表格'], targets: ['excel', 'et'] },
  { label: 'Word', mentions: ['word', 'wps文字'], targets: ['winword', 'wps'] },
  { label: 'PowerPoint', mentions: ['powerpoint', 'wps演示'], targets: ['powerpnt', 'wpp'] },
  { label: 'PDF阅读器', mentions: ['pdf阅读器', 'acrobat', '福昕阅读器'], targets: ['acrobat', 'foxit', 'sumatrapdf'] },
  { label: '图片查看器', mentions: ['图片查看器', '看图王', '看图软件'], targets: ['photos', 'honeyview', 'irfanview', '照片'] },
  { label: '播放器', mentions: ['播放器', 'potplayer', 'vlc', 'qq音乐', '酷狗音乐', '网易云音乐'], targets: ['potplayer', 'vlc', 'cloudmusic', 'qqmusic', 'kugou'] },
  { label: 'Outlook', mentions: ['outlook', 'foxmail'], targets: ['outlook', 'foxmail'] },
  { label: '画图', mentions: ['画图'], targets: ['mspaint', '画图'] },
  { label: '系统设置', mentions: ['系统设置'], targets: ['systemsettings', '设置'] },
  { label: '任务管理器', mentions: ['任务管理器', 'task manager', 'taskmgr'], targets: ['taskmgr', '任务管理器'] },
]

/** 口令泛指对象（不是应用名），避免「在电脑里/在上面的窗口里」被误识别为应用。 */
const MENTION_STOP_NAMES = new Set([
  '电脑', '手机', '桌面', '屏幕', '当前', '这个', '那个', '这里', '那里', '里面', '上面',
  '前台', '窗口', '界面', '网页', '页面', '文件夹', '文件', '文档', '表格', '消息', '聊天',
  '群聊', '群里', '应用', '软件', '程序', '上面', '下面',
])

export interface WindowMentionMatch<T extends WindowMentionCandidate> {
  matches: T[]
  /** 口令是否点名了应用/窗口（即使对应窗口当前未打开）。 */
  explicit: boolean
}

/**
 * 未附窗口时按口令里的应用/窗口名匹配可见窗口。
 * 覆盖语音拆字（Q Q / We Chat）、中文名对进程名（微信 → Weixin.exe）与大小写/空白差异。
 */
export function matchWindowsByMention<T extends WindowMentionCandidate>(
  windows: readonly T[],
  text: string,
): WindowMentionMatch<T> {
  const compactText = compactName(text)
  const mentionedAliases = WINDOW_MENTION_ALIASES.filter(alias =>
    alias.mentions.some(mention => compactText.includes(compactName(mention))))
  const windowIds = (window: T) =>
    [window.title, window.processName.replace(/\.exe$/i, '')]
      .map(compactName)
      .filter(id => id.length >= 2)
  const matches = windows.filter(window => {
    const ids = windowIds(window)
    if (ids.some(id => compactText.includes(id))) return true
    return mentionedAliases.some(alias =>
      alias.targets.some(target => {
        const wanted = compactName(target)
        return ids.some(id => id.includes(wanted) || wanted.includes(id))
      }))
  })
  return { matches, explicit: matches.length > 0 || mentionedAliases.length > 0 || Boolean(mentionedAppLabel(text)) }
}

/** 口令是否明确点名了已知桌面应用别名（如「计算器」「Chrome」「Excel」）。 */
export function mentionedAppAlias(text: string): string | undefined {
  const compactText = compactName(text)
  return WINDOW_MENTION_ALIASES.find(item =>
    item.mentions.some(mention => compactText.includes(compactName(mention))))?.label
}

/** 知识/教程问法：点名了应用（如「Excel怎么冻结第一行」）也不该被当成窗口任务。
 *  注意「是什么」多半是窗口读数问法（如「计算器屏幕上显示的数字是什么」），不能一概排除，
 *  只拦截明确的软件/概念/含义类问法。 */
const KNOWLEDGE_QUESTION = /(?:怎么|如何|怎样|为什么|为啥|什么意思|什么原理|什么概念|是什么软件|有什么区别|区别|教程|用法|能不能|可以吗)/u
const WHAT_IS_THING = /是什么东西/u
/** 窗口读数语境词：与「是什么东西」同现时（如「画图窗口里画的是什么东西」）属于界面读数问法。 */
const WINDOW_READOUT_HINT = /(?:窗口|屏幕|画面|界面|页面|文档|标签页|显示|写着|画着|画的是|写的是|读数|内容|标题|网址)/u

/** 命令里点名的应用展示名（如「微信」「QQ」「滴答清单」）；没点名应用返回 undefined。 */
export function mentionedAppLabel(text: string): string | undefined {
  const alias = mentionedAppAlias(text)
  if (alias) return alias
  const raw = (text ?? '').trim()
  if (!raw) return undefined
  // 通用兜底：识别「在<应用>里/中」「到<应用>窗口」「打开<应用>」等句式里的未见应用名，
  // 让没打开的未知应用走 focusNamedApp 唤起/明确报未找到，而不是误操作当前前台窗口。
  const patterns = [
    /在\s*([A-Za-z][A-Za-z0-9+#._-]{1,23}|[\u4e00-\u9fff]{2,10})\s*(?:里|中|上)(?:面)?/u,
    // 句首直接点名「<应用>窗口…」（如「任务管理器窗口里现在显示了哪些进程」）：
    // 识别为点名应用后，窗口不在列表时会走 focusNamedApp 唤起或明确报未找到，绝不拿前台其它窗口凑数。
    /^([A-Za-z][A-Za-z0-9+#._-]{1,23}|[\u4e00-\u9fff]{2,10})窗口(?:里|中|上|内|的)?/u,
    /(?:到|切到|打开|启动|运行)\s*([A-Za-z][A-Za-z0-9+#._-]{1,23}|[\u4e00-\u9fff]{2,10})(?=\s*(?:窗口|软件|应用|程序|[，,。.!！？?]|$))/u,
  ]
  for (const pattern of patterns) {
    const name = pattern.exec(raw)?.[1]?.trim()
    if (!name || MENTION_STOP_NAMES.has(name) || MENTION_STOP_NAMES.has(name.toLowerCase())) continue
    if (['那个', '这个', '当前', '一个', '某'].some(prefix => name.startsWith(prefix))) continue
    return name
  }
  return undefined
}

/** 是否明确的知识/教程问法（怎么/如何/为什么等）；用于避免教师卡快速路由把知识问答带进桌面操作。 */
export function isKnowledgeQuestion(text: string): boolean {
  const raw = text ?? ''
  if (KNOWLEDGE_QUESTION.test(raw)) return true
  if (!WHAT_IS_THING.test(raw)) return false
  // 「画图窗口里画的是什么东西 / 窗口里显示的是什么东西」是界面读数问法，不是知识/概念问法；
  // 没有窗口/读数语境（如「区块链是什么东西」）时仍按知识问法拦截。
  return !WINDOW_READOUT_HINT.test(raw)
}

/**
 * 口令点名的应用是否与窗口 CLI 应用元数据（id/名称/进程名拼接）对应：
 * 用于写/控制类教师卡快速路由的宽松匹配前置校验，防止「随口提到别的应用」误套课程。
 */
export function mentionMatchesApp(text: string, appMeta: string): boolean {
  const compactMeta = compactName(appMeta)
  const raw = (text ?? '').trim()
  if (!compactMeta || !raw) return false
  const compactText = compactName(raw)
  const aliasHit = WINDOW_MENTION_ALIASES.some(item =>
    item.targets.some(target => {
      const compactTarget = compactName(target)
      if (!compactMeta.includes(compactTarget)) return false
      return item.mentions.some(mention => compactText.includes(compactName(mention)))
        || compactText.includes(compactTarget)
    }))
  if (aliasHit) return true
  const label = mentionedAppLabel(raw)
  return Boolean(label && compactMeta.includes(compactName(label)))
}

/**
 * 多个窗口命中同一口令时挑最可能的目标：
 * 1) 进程名与别名 target 精确匹配的主程序（微信 → Weixin.exe）优先于仅包含别名的子进程/内嵌窗口
 *    （WeChatAppEx.exe 公众号文章窗，标题也叫「微信」且面积更大，曾把「微信」任务带偏）；
 * 2) 标题完整出现在口令里（主窗口）优先于独立聊天窗/弹窗；
 * 3) 面积更大（主窗口 > 独立聊天窗）；
 * 4) 列表原始顺序（Z 序靠前）。
 */
export function pickBestWindow<T extends WindowMentionCandidate>(matches: readonly T[], text: string): T | undefined {
  if (!matches.length) return undefined
  const compactText = compactName(text)
  const mentionedAliases = WINDOW_MENTION_ALIASES.filter(alias =>
    alias.mentions.some(mention => compactText.includes(compactName(mention))))
  const rank = (window: T) => {
    const title = compactName(window.title)
    const proc = compactName(window.processName.replace(/\.exe$/i, ''))
    const procRank = mentionedAliases.length === 0
      ? 0
      : mentionedAliases.some(alias => alias.targets.some(target => proc === compactName(target)))
        ? 2
        : mentionedAliases.some(alias => alias.targets.some(target => {
            const wanted = compactName(target)
            return proc.includes(wanted) || wanted.includes(proc)
          })) ? 1 : 0
    const exact = title && compactText.includes(title) ? 2
      : WINDOW_MENTION_ALIASES.some(alias => alias.targets.some(target => compactName(target) === title)) ? 1 : 0
    const area = Math.max(0, window.rect?.width ?? 0) * Math.max(0, window.rect?.height ?? 0)
    return { procRank, exact, area }
  }
  let best = matches[0]
  let bestRank = rank(best)
  for (let index = 1; index < matches.length; index++) {
    const next = matches[index]
    const nextRank = rank(next)
    if (nextRank.procRank > bestRank.procRank
      || (nextRank.procRank === bestRank.procRank && nextRank.exact > bestRank.exact)
      || (nextRank.procRank === bestRank.procRank && nextRank.exact === bestRank.exact && nextRank.area > bestRank.area)) {
      best = next
      bestRank = nextRank
    }
  }
  return best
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

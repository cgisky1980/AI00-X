import type { IslandRoute, LaunchTarget } from './desktop'

// Local, deterministic transport for the island prototype. Only acknowledged assignments may advance.
export const assistants = ['执行助手', '资料助手', '写作助手'] as const
export type Assistant = typeof assistants[number]
export type Phase = 'queued' | 'working' | 'question' | 'review' | 'done' | 'stopping' | 'stopped' | 'failed' | 'changing'
export const labels: Record<Phase, string> = {
  queued: '等待接单', working: '执行中', question: '需要你回答', review: '等待验收', done: '已验收',
  stopping: '停止中', stopped: '已停止', failed: '投递失败', changing: '改派中',
}

export const intentLabels = {
  qa: '直接问答',
  delegate: '新建委托',
  followup: '跟进委托',
  desktop: '桌面操作',
  clarify: '需澄清',
} as const
export type IntentKind = keyof typeof intentLabels
const intentKinds: Record<string, IntentKind> = Object.fromEntries(
  Object.entries(intentLabels).map(([kind, label]) => [label, kind as IntentKind]),
)

export interface IntentGuess {
  kind: IntentKind
  label: string
  confidence: number
  probabilities: Record<string, number>
  source: 'ajev-native' | 'text' | 'local'
  latencyMs?: number
  audioTokens?: number
}

export interface VoiceIntentPayload {
  label: string
  probabilities: Record<string, number>
  source: string
  latency_ms?: number
  audio_tokens?: number
}

export function intentKindOf(label: string): IntentKind | undefined {
  return intentKinds[label.trim()]
}

export function intentFromVoice(payload?: VoiceIntentPayload | null): IntentGuess | undefined {
  if (!payload) return undefined
  const kind = intentKindOf(payload.label)
  if (!kind) return undefined
  const values = Object.values(payload.probabilities)
  return {
    kind,
    label: payload.label,
    confidence: values.length ? Math.max(...values) : 0,
    probabilities: payload.probabilities,
    source: payload.source === 'ajev-native' ? 'ajev-native' : 'text',
    latencyMs: payload.latency_ms,
    audioTokens: payload.audio_tokens,
  }
}

export interface CandidateSummary { id: string; title: string; owner: Assistant; phase: Phase }

export function candidateSummary(t: Ticket): CandidateSummary {
  return { id: t.id, title: t.title, owner: t.owner, phase: t.phase }
}

export interface Ticket {
  browserUrl?: string
  feedback?: {
    id: string
    at: number
    score: number | null
    reason: string
    request: string
    criteria: string[]
    phase: Phase
    result: string
    steps: string[]
    analysis?: string
    model?: string
    analysisFailed?: boolean
  }
  dismissed?: boolean
  id: string; title: string; request?: string; owner: Assistant; nextOwner?: Assistant; assignment: string
  phase: Phase; updated: number; due: number; notes: string[]; answered: boolean
  questionId?: string
  dependsOn?: string
  waiting?: string
  result?: string; workbenchId?: string; taskId?: string
  goal?: { request: string; criteria: string[]; topicId?: string }
  handoff?: { workbenchId: string; goal: string; topicId?: string }
  projectId?: string; projectName?: string
  agentSessionId?: string
  /** 工作台待回答的真实问题 ID（DSH question rpcId）。 */
  agentQuestionRpcId?: string
  /** 工作台会话待处理队列条数（DSH inbox）。 */
  agentQueueCount?: number
  /** 工作台计划已写好、等待人类在计划卡批准。 */
  approvalPending?: boolean
  /** 工作台执行模式：quick=即时操作/问答（不写计划、不派子代理）；缺省=完整交付。 */
  executionMode?: 'quick' | 'delivery'
  /** 岛内 Computer Use 工作流（不建工作台任务，进度与回执只在岛上）。 */
  cua?: {
    /** 原始用户指令，供「换窗口」重发时复用。 */
    instruction: string
    projectId?: string
    windowTitle?: string
    windowId?: string
    processName?: string
    screenshotPath?: string
    projectDir?: string
    /** 用户在确认卡里手动选择的文件。 */
    targetFile?: string
    /** 目录是用户手选的，不是项目绑定或岛内工作区。 */
    dirPicked?: boolean
    liveText?: string
    /** 已完成步骤的一句话回显（最多保留最近 8 条），供岛上实时展示进度。 */
    progressSteps?: string[]
    /** 本轮工作流总超时（按窗口进程与指令复杂度估算），用于界面提示预计时长。 */
    timeoutMs?: number
    approval?: { rpcId: string; approvalId: string; toolName: string; reason?: string }
    /**
     * 目标门禁：存在时表示会话尚未创建，目标窗口/目录还没得到用户确认。
     * 只有 `confirmIslandCuaScope` 才会清掉它并启动 `island-cua` 会话。
     */
    scope?: {
      /** 从句子里识别出的口语指代，供确认卡说明「我按什么理解」。 */
      reasons: string[]
      windowRef: 'current' | 'other' | 'none'
      projectRef: boolean
      /** 指令里像是指某个文件。 */
      fileRef?: boolean
      /** 执行前还缺的信息（例如「没说哪个项目」）。 */
      missing?: string[]
      /** 「那个窗口」或前台采集失败：必须先选窗口。 */
      windowPending: boolean
      /** 说了「当前项目」但没有绑定真实项目：确认后使用岛内工作区。 */
      projectBlocked: boolean
    }
  }
}

/** 计划待批准的岛上文案；批准入口只在工作台计划卡。 */
export const PLAN_APPROVAL_WAITING = '计划待批准（请在工作台计划卡批准）'
export interface Message {
  id: string; text: string; role: '你' | '总管家'; target?: string; source: '文字' | '语音'
  needsAnswer?: boolean; intent?: IntentGuess; replyTo?: string
}
export interface PendingDesktop {
  text: string
  source: Message['source']
  intent?: IntentGuess
  query: string
  candidates: LaunchTarget[]
}
export interface Desk {
  tickets: Ticket[]
  messages: Message[]
  pending?: {
    text: string
    source: Message['source']
    intent?: IntentGuess
    questionId?: string
    candidates?: CandidateSummary[]
  }
  pendingDesktop?: PendingDesktop
}
export const emptyDesk = (): Desk => ({ tickets: [], messages: [] })
const id = () => crypto.randomUUID()
export const active = (t: Ticket) => t.phase !== 'stopped' && t.phase !== 'done'
export const attention = (t: Ticket) => ['question', 'review', 'failed'].includes(t.phase)
export const question = (t: Ticket) => {
  if (t.cua?.scope) {
    return t.cua.scope.windowPending
      ? '界面操作还没开始：请先指定目标窗口。'
      : '请选择这次操作要使用的目录。'
  }
  if (t.waiting === PLAN_APPROVAL_WAITING) {
    return '工作台的计划已经写好，等你批准后开工；请在工作台计划卡批准。'
  }
  const prefix = 'DSH 等待你回答：'
  if (t.waiting?.startsWith(prefix)) {
    return `DSH 在等你回答：${t.waiting.slice(prefix.length)}。请在工作台计划卡回答。`
  }
  return t.waiting?.includes('DSH 等待你回答')
    ? 'DSH 正在等你回答，请在工作台计划卡查看具体问题。'
    : /调研|调查/.test(t.title) ? '调研范围包含付费产品吗？' : '这项委托还有哪些范围要求？'
}
export function transition(t: Ticket, phase: Phase, now = Date.now()): Ticket {
  const delay = phase === 'working' ? 9000 : ['queued', 'changing', 'stopping'].includes(phase) ? 1200 : 0
  return {
    ...t,
    phase,
    updated: now,
    due: delay ? now + delay : 0,
    ...(phase === 'question' ? { questionId: t.questionId ?? id() } : {}),
  }
}
export function acknowledge(t: Ticket, assignment: string, due: number, now: number): Ticket {
  if (t.dependsOn || t.taskId || t.cua) return t
  if (assignment !== t.assignment || !due || due !== t.due || now < due) return t
  if (t.phase === 'stopping') return transition(t, 'stopped', now)
  if (t.phase === 'queued' || t.phase === 'changing') return transition({ ...t, owner: t.nextOwner ?? t.owner, nextOwner: undefined }, 'working', now)
  if (t.phase !== 'working') return t
  if (/调研|调查/.test(t.title) && !t.answered) return transition(t, 'question', now)
  const result = /提纲/.test(t.title)
    ? '演示提纲\n1. 口述两项委托，查看分工。\n2. 插话调整调研范围，演示并行执行。\n3. 打开计划卡，验收交付物。'
    : '演示交付摘要：' + t.title + '\n范围：' + (t.notes.join('；') || '按原委托') + '\n请核对范围与预期交付。'
  return transition({ ...t, result }, 'review', now)
}
export function changeOwner(t: Ticket, owner: Assistant) {
  return transition({ ...t, assignment: id(), nextOwner: owner }, 'changing')
}

function titleOf(text: string) {
  const chars = Array.from(text.trim())
  return chars.length > 40 ? `${chars.slice(0, 40).join('')}…` : chars.join('')
}

export function newTicket(
  title: string,
  request: string,
  project?: { id: string; name: string },
  executionMode?: 'quick' | 'delivery',
): Ticket {
  return transition({
    id: id(),
    title: titleOf(title),
    request,
    owner: /提纲|写作|整理/.test(title) ? '写作助手' : '执行助手',
    assignment: id(),
    phase: 'queued',
    updated: 0,
    due: 0,
    notes: [],
    answered: false,
    ...(project ? { projectId: project.id, projectName: project.name } : {}),
    ...(executionMode ? { executionMode } : {}),
  }, 'queued')
}

function matches(t: Ticket, text: string) {
  return text.includes(t.title)
    || (/(调研|调查)/.test(text) && /调研|调查/.test(t.title))
    || (/(提纲|写作|整理)/.test(text) && /提纲|写作|整理/.test(t.title))
}

function heuristicIntent(text: string): IntentKind {
  if (/停止播报|别说了|安静|闭嘴/.test(text)) return 'desktop'
  if (/还剩|进度|谁在|在忙|哪些委托|怎么样了|停了吗|完成了吗|到哪了/.test(text)) return 'followup'
  if (/^(只|改|补充|停|取消)|交给|改派|停一下|停止/.test(text)) return 'followup'
  if (/调研|整理|写|准备|调查|做|生成|比较|制作|安排|帮我|提醒|分析|创建/.test(text)) return 'delegate'
  if (/那个|这个|弄一下|搞一下|什么的/.test(text)) return 'clarify'
  return 'qa'
}

export interface SubmitOptions {
  target?: string
  request?: string
  intent?: IntentGuess
  semantic?: boolean
  local?: IslandRoute
  project?: { id: string; name: string }
}
export interface DispatchOutcome {
  desk: Desk
  action?: 'stop-speech'
  replyId?: string
  execution?: 'launch' | 'uiTask'
  target?: LaunchTarget
}

const STOP_SPEECH_RE = /停止播报|别说了|安静|闭嘴|不要播报|别播报|用文字说|别念了|别念|不要念了|别读了|不要读了/
const CONTINUE_RE = /继续|保持|不变|接着/

/** 播报停止请求；供「转写先到」快路径与分发器共用，避免两处词表漂移。 */
export function isStopSpeechRequest(text: string) {
  return STOP_SPEECH_RE.test(text) && !CONTINUE_RE.test(text)
}

const APPROVAL_RE = /^(批准|同意|通过计划|计划通过|可以开工|开始执行|按计划执行|确认计划)/
const ACCEPTANCE_RE = /^(验收|确认完成|通过验收|接收交付)/

/** 批准请求；批准入口只在工作台计划卡。 */
export function isApprovalRequest(text: string) {
  return APPROVAL_RE.test(text.trim())
}

/** 验收请求；验收入口只在工作台计划卡。 */
export function isAcceptanceRequest(text: string) {
  return ACCEPTANCE_RE.test(text.trim())
}

export function isPageSummary(text: string) {
  return /总结|概括|归纳|提炼|摘要|summari[sz]e/i.test(text) && /网页|页面|网站|这篇|浏览器|\bpage\b|\bwebsite\b/i.test(text)
}

export function submit(desk: Desk, input: string, source: Message['source'], options: SubmitOptions = {}): DispatchOutcome {
  const text = input.trim()
  const request = options.request ?? id()
  if (!text || desk.messages.some(m => m.id === request)) return { desk }
  const live = desk.tickets.filter(active)
  const message: Message = { id: request, text, target: options.target, source, role: '你', intent: options.intent }
  const reply = (answer: string, tickets = desk.tickets, pending?: Desk['pending'], action?: DispatchOutcome['action']): DispatchOutcome => ({
    desk: {
      ...desk,
      tickets,
      pending,
      messages: [...desk.messages, message, { id: id(), role: '总管家', text: answer, target: message.target, source }],
    },
    action,
  })
  if (!options.semantic && isStopSpeechRequest(text)) {
    // 多意图：「别停调研，我是说别念了。刚才那份提纲做到哪了？」
    // 只停播报，不停止任务；若同句还有状态问题，一并回答。
    const statusClause = text
      .split(/[，,。；;]/)
      .map(part => part.trim())
      .filter(part => /做到哪|到哪了|进度|怎么样了|完成了吗|还剩|还在/.test(part))
      .pop()
    const statusHits = statusClause ? live.filter(t => matches(t, statusClause)) : []
    const status = statusHits.length
      ? statusHits.map(t => t.title + ' · ' + t.owner + ' · ' + labels[t.phase] + (t.waiting ? ' · ' + t.waiting : '')).join('\n')
      : ''
    const taskNote = /(别|不要|先别).{0,4}停/.test(text) && !/停止播报|别播报|不要播报/.test(text)
      ? '任务未停。'
      : ''
    return reply(
      ['已停止播报。', taskNote, status].filter(Boolean).join('\n'),
      desk.tickets,
      undefined,
      'stop-speech',
    )
  }

  const local = options.local
  if (local && local.kind !== 'none') {
    if (local.kind === 'aliasSaved' || local.kind === 'notFound') {
      return reply(local.message)
    }
    if (local.kind === 'notLaunch') {
      if (local.reason === 'question' || local.reason === 'failure' || local.reason === 'status') {
        // 只跳过「意图判别」，仍由回答模型解释；不会触发启动。
        const outcome = reply('正在回答…')
        const messages = outcome.desk.messages
        messages[messages.length - 1] = { ...messages[messages.length - 1], needsAnswer: true }
        return { desk: { ...outcome.desk, messages } }
      }
      return reply(local.message)
    }
    if (local.kind === 'uiTask') {
      // 岛上独立执行：先建票据并进入目标门禁，确认窗口与目录后才启动界面代理。
      const request = [
        local.text,
        `意图：${local.message}`,
        '界面操作要求：先观察目标窗口，再定位可操作控件；单步执行并复读结果。'
          + '控件不可读、窗口切换或页面刷新时重新观察并说明卡点，不要猜测点击。',
      ].join('\n\n')
      // 即时操作走 quick：不写计划、不派子代理，避免「点第二篇」也要先批计划。
      const ticket = newTicket(local.text, request, options.project, 'quick')
      const outcome = reply('正在准备界面操作。', [ticket, ...desk.tickets])
      return {
        ...outcome,
        replyId: outcome.desk.messages.at(-1)?.id,
        execution: 'uiTask',
        target: local.launch,
      }
    }
    if (local.kind === 'uiStop') {
      // 界面动作的停止/纠正不能落到任务停止逻辑上。
      const candidates = live.filter(t => t.cua && t.phase !== 'failed')
      const target = options.target ? candidates.find(t => t.id === options.target) : candidates.length === 1 && candidates[0]
      return reply(target ? '已停止当前界面操作；任务没有停。' : candidates.length ? '请先选择要停止的界面操作。' : local.message)
    }
    if (local.kind === 'launch') {
      const outcome = reply(`正在打开「${local.target.label}」…`)
      return {
        ...outcome,
        replyId: outcome.desk.messages.at(-1)?.id,
        execution: 'launch',
        target: local.target,
      }
    }
    if (local.kind === 'ambiguous') {
      const outcome = reply(`「${local.query}」可能指：`)
      return {
        desk: {
          ...outcome.desk,
          pendingDesktop: {
            text,
            source,
            intent: options.intent,
            query: local.query,
            candidates: local.candidates,
          },
        },
        replyId: outcome.desk.messages.at(-1)?.id,
      }
    }
  }

  const named = live.filter(t => matches(t, text))
  const selected = options.target ? desk.tickets.find(t => t.id === options.target) : undefined

  // 批准/验收只有工作台计划卡一个入口：岛上只指路，绝不代替人点。
  if (isApprovalRequest(text)) {
    const target = live.find(t => t.approvalPending) ?? live.find(t => t.phase === 'question' && t.waiting === PLAN_APPROVAL_WAITING)
    return reply(target
      ? `批准入口在工作台计划卡：请在计划卡里批准「${target.title}」。`
      : '当前没有待批准的委托。')
  }
  if (isAcceptanceRequest(text)) {
    const target = live.find(t => t.phase === 'review')
    return reply(target
      ? `验收入口在工作台计划卡：请核对「${target.title}」的交付物后点验收。`
      : '当前没有待验收的委托。')
  }

  // Status questions end with 停/还 etc.; answer the real state before the
  // stop/reassign rules can read them as commands.
  if (!options.semantic && /还剩|进度|谁在|在忙|哪些委托|怎么样了|停了吗|停没停|还没停|完成了吗|到哪了/.test(text)) {
    const owner = assistants.find(a => text.includes(a))
    const global = /还剩|进度|谁在|在忙|哪些委托/.test(text)
    const tickets = global
      ? live.filter(t => !owner || t.owner === owner)
      : selected ? [selected] : named.length ? named : live.filter(t => !owner || t.owner === owner)
    return reply(tickets.length
      ? tickets.map(t => t.title + ' · ' + t.owner + ' · ' + labels[t.phase] + (t.waiting ? ' · ' + t.waiting : '')).join('\n')
      : '目前没有进行中的委托。')
  }

  let kind = !options.semantic && isPageSummary(text) ? 'qa' : options.intent?.kind ?? heuristicIntent(text)
  if (!options.semantic && kind === 'qa' && /(帮我|给我)(写|调研|整理|生成|制作|分析|准备|做|列|设计)/.test(text)) {
    kind = 'delegate'
  }
  const vague = /那个|这个|你懂的|随便|看着办|差不多|还是老样子|再等等|搞一下|弄一下|处理一下/.test(text)
  const taskSignal = /调研|报告|提纲|方案|任务|写|分析|整理|生成|打开|关闭|停止|交给|改派|进度|还剩|播放|音量|静音|代码|数据/.test(text)
  if (!options.semantic && (kind === 'followup' || kind === 'delegate') && vague && !taskSignal && !selected) {
    kind = 'clarify'
  }
  switch (kind) {
    case 'desktop':
      return reply('这个桌面操作暂未实现。可以试试「停止播报」。')
    case 'qa': {
      const outcome = reply('正在回答…')
      const messages = outcome.desk.messages
      messages[messages.length - 1] = { ...messages[messages.length - 1], needsAnswer: true }
      return { desk: { ...outcome.desk, messages } }
    }
    case 'clarify':
      return reply('我需要再确认一下：你想让我做什么？', desk.tickets, {
        text, source, intent: options.intent, candidates: live.map(candidateSummary),
      })
    case 'delegate': {
      const parts = options.semantic ? [text] : text
        .split(/[，,；;。]\s*(?:再|另外|同时|并且|然后|接着)|[；;]/)
        .map(part => part.trim())
        .filter(Boolean)
      const created = parts.map(part => newTicket(part, text, options.project))
      const research = created.find(t => /调研|调查/.test(t.title))
      for (const ticket of created) {
        if (research && ticket !== research && /提纲|写作|整理|演示/.test(ticket.title)) {
          ticket.dependsOn = research.id
          ticket.waiting = `等待「${research.title}」完成`
          ticket.notes.push('交付物：演示提纲，依赖调研来源与文件位置')
        }
      }
      const destination = options.project ? `项目「${options.project.name}」工作台` : '独立工作台'
      return reply(`收到，已送入${destination}：` + created.map(t => t.title).join('；'), [...created, ...desk.tickets])
    }
    case 'followup':
    default: {
      const negatedStop = /(不要|别|先别|不用|不是让你)(再)?(停止|停一下|停|取消|终止)/.test(text)
      const negatedOwner = /(不要|别|先别|不用|不是让你)(再)?(交给|改派|转给|换)/.test(text)
      if (!selected && /停一下|停止|取消|终止/.test(text) && /继续|保持|不变|接着/.test(text)) {
        return reply('这句话里同时有停止和继续的要求，请确认要执行哪一种。', desk.tickets, {
          text, source, intent: options.intent, candidates: live.map(candidateSummary),
        })
      }
      // Compound follow-ups name their targets: 「调研交给资料助手，提纲继续」.
      // Apply each clause to its own ticket before falling back to selection.
      const clauses = text.split(/[，,；;]/).map(part => part.trim()).filter(Boolean)
      if (!selected && clauses.length > 1) {
        const resolved = clauses.map(clause => ({ clause, ticket: live.find(t => matches(t, clause)) }))
        const commandPattern = /交给|改派|转给|换|停一下|停止|取消|终止|继续|保持|不变|补充/
        const commandItems = resolved.filter(item => commandPattern.test(item.clause))
        const commandMatches = commandItems.filter(item => item.ticket)
        if (commandMatches.length > 0 && commandMatches.length === commandItems.length) {
          let tickets = desk.tickets
          const replies: string[] = []
          let firstTarget: string | undefined
          for (const { clause, ticket: target } of commandMatches) {
            if (!target) continue
            firstTarget ??= target.id
            message.target = firstTarget
            message.replyTo ??= target.questionId
            if (!active(target)) {
              replies.push('「' + target.title + '」已结束。')
              continue
            }
            if (target.phase === 'stopping') {
              replies.push('「' + target.title + '」正在等待停止回执。')
              continue
            }
            const owner = assistants.find(a => clause.includes(a))
            let next: Ticket
            if (/停一下|停止|取消委托|别做了|终止/.test(clause)) {
              next = transition({ ...target, assignment: id() }, 'stopping')
              replies.push('「' + target.title + '」停止中，等待执行方回执。')
            } else if (owner && /交给|改派|转给|换/.test(clause)) {
              next = changeOwner(target, owner)
              replies.push('「' + target.title + '」改派给' + owner + '，等待接单回执。')
            } else if (/继续|保持|不变/.test(clause)) {
              next = target
              replies.push('「' + target.title + '」继续执行。')
            } else {
              next = transition({
                ...target,
                notes: [...target.notes, clause],
                answered: target.answered || target.phase === 'question',
              }, target.phase === 'changing' ? 'changing' : 'queued')
              replies.push('「' + target.title + '」已收到补充，等待执行方接单。')
            }
            tickets = tickets.map(old => old.id === target.id ? next : old)
          }
          return reply(replies.join('\n'), tickets)
        }
      }

      const owner = assistants.find(a => text.includes(a))
      const wantsOwner = !!owner && !negatedOwner && /交给|改派|转给|换/.test(text)
      const wantsStop = !negatedStop && /停一下|停止|取消委托|别做了|终止/.test(text)
      const ticket = selected ?? (named.length === 1 ? named[0] : undefined)
      if (!ticket) {
        if (!live.length) return reply('目前没有可修改的委托。')
        return reply('这句话要交给哪项委托？', desk.tickets, {
          text, source, intent: options.intent, candidates: live.map(candidateSummary),
        })
      }
      if (!active(ticket)) return reply('这项委托已结束。')
      if ((wantsStop || wantsOwner) && !selected && named.length !== 1) {
        return reply('停止或改派只对确定的目标生效，请先选择委托。', desk.tickets, {
          text, source, intent: options.intent, candidates: live.map(candidateSummary),
        })
      }
      if (ticket.phase === 'stopping') return reply('正在等待停止回执。')
      message.target = ticket.id
      message.replyTo = ticket.questionId
      let next: Ticket
      if (wantsStop) {
        next = transition({ ...ticket, assignment: id() }, 'stopping')
      } else if (wantsOwner && owner) {
        next = changeOwner(ticket, owner)
      } else {
        next = transition({
          ...ticket,
          notes: [...ticket.notes, text],
          answered: ticket.answered || ticket.phase === 'question',
        }, ticket.phase === 'changing' ? 'changing' : 'queued')
      }
      const answer = wantsStop
        ? '停止中，等待执行方回执。'
        : wantsOwner && owner
          ? `改派给${owner}，等待接单回执。`
          : ticket.phase === 'question'
            ? '已收到回答，等待投递回执。'
            : '已收到补充，等待执行方接单。'
      return reply(answer, desk.tickets.map(old => old.id === ticket.id ? next : old))
    }
  }
}

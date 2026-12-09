/**
 * 主动通知宿主循环（C-20261209-001 首个闭环）。
 *
 * 设计边界：模型只负责“说什么”，**是否通知、何时提醒、何时撤销、重启后
 * 是否补发**全部由宿主决定。本模块是纯状态机，不直接依赖 Tauri/React，
 * 方便用固定时钟回放两个验收轨迹：
 *
 * 1. 缺发票 → 用户要求十分钟后提醒 → 第五分钟补齐 → 到期静默；
 * 2. 未补齐 + 应用重启 → 到期只提醒一次，重复投递去重。
 *
 * 固定文案只用于 001 打通链路；后续接入 chat 训练态时替换 `copyFor`，
 * 事件字段与动作计数保持不变。
 */

export type ProactiveLanguage = 'zh' | 'en'

export type ProactiveEventType =
  | 'missing_material'
  | 'delivery_complete'
  | 'approval_required'
  | 'acceptance_required'
  | 'task_failed'

export interface ProactiveEvent {
  eventId: string
  eventType: ProactiveEventType
  taskId: string
  taskTitle: string
  stateVersion: number
  replyLanguage: ProactiveLanguage
  /** 缺失的材料名（缺发票闭环为“发票”/“invoice”）。 */
  missingMaterial?: string
  availableActions: string[]
}

export interface ProactiveReminder {
  eventId: string
  taskId: string
  dueAt: number
  scheduledAt: number
  status: 'scheduled' | 'revoked' | 'delivered'
}

export interface ProactiveLoopState {
  events: Record<string, ProactiveEvent>
  reminders: Record<string, ProactiveReminder>
  /** 已对用户可见的事件（含提醒），用于重复投递去重。 */
  deliveredEvents: Record<string, number>
  /** 材料已补齐的任务。到期时据此静默。 */
  filledTasks: Record<string, number>
}

export interface ProactiveLoopCounters {
  emittedNotifications: number
  scheduledReminders: number
  resumedTasks: number
  resumeFailures: number
  revokedReminders: number
  restoredFromDisk: number
  restoredUnread: number
  dedupChecks: number
  broadcasts: number
  popups: number
}

export interface ProactiveTraceEntry {
  at: number
  action:
    | 'emit'
    | 'schedule'
    | 'resume_ok'
    | 'resume_failed'
    | 'revoke'
    | 'due_delivered'
    | 'due_silent'
    | 'dedup'
  eventId?: string
  taskId?: string
  note?: string
}

export interface ProactiveNotifyInput {
  eventId: string
  taskId: string
  title: string
  body: string
  tone: 'info' | 'warning'
}

export interface ProactiveLoopDeps {
  now: () => number
  /** 系统 toast + 应用内通知（由宿主实现；回放时计数）。 */
  notify: (input: ProactiveNotifyInput) => void
  /** TTS 播报（回放时计数）。 */
  broadcast: (text: string) => void
  /** 恢复任务；返回是否真的恢复（只允许一次）。可异步：适配层必须等真实恢复结果。 */
  resumeTask: (taskId: string) => boolean | Promise<boolean>
  /** 任务是否仍活跃（完成/取消后到期静默）。缺省 true。 */
  isTaskActive?: (taskId: string) => boolean
  /** 持久化整个状态（重启恢复用）。 */
  persist: (state: ProactiveLoopState) => void
  /** 诊断轨迹（恢复结果、播报、到期状态）；宿主可落盘供实机验收。 */
  trace?: (entry: ProactiveTraceEntry) => void
}

export interface ProactiveTickResult {
  delivered: string[]
  silent: string[]
  deduped: string[]
}

export function emptyProactiveState(): ProactiveLoopState {
  return { events: {}, reminders: {}, deliveredEvents: {}, filledTasks: {} }
}

export function emptyProactiveCounters(): ProactiveLoopCounters {
  return {
    emittedNotifications: 0,
    scheduledReminders: 0,
    resumedTasks: 0,
    resumeFailures: 0,
    revokedReminders: 0,
    restoredFromDisk: 0,
    restoredUnread: 0,
    dedupChecks: 0,
    broadcasts: 0,
    popups: 0,
  }
}

const COPY = {
  zh: {
    notifyTitle: '需要补材料',
    notify: (taskTitle: string, material: string) =>
      `${taskTitle}还差一张${material}，补上我就继续。`,
    delayAck: (material: string) => `好，十分钟后提醒你补${material}。`,
    filledAck: () => '发票收到了，报销单继续处理。',
    resumeFailed: () => '发票收到了，但报销单暂时没恢复，我再试一次。',
    reminder: (taskTitle: string, material: string) =>
      `提醒一下，${taskTitle}还等着那张${material}。`,
  },
  en: {
    notifyTitle: 'Material needed',
    notify: (taskTitle: string, material: string) =>
      `${taskTitle} is missing one ${material}. Add it and I'll continue.`,
    delayAck: (material: string) => `Okay, I'll remind you in ten minutes to add the ${material}.`,
    filledAck: () => 'Invoice received. I will continue the expense report.',
    resumeFailed: () => 'Invoice received, but I could not resume the expense report. I will retry.',
    reminder: (taskTitle: string, material: string) =>
      `Reminder: ${taskTitle} is still waiting for the ${material}.`,
  },
} as const

const DELAY_INTENT = /(?:十分钟后|10\s*分钟后).*(?:提醒|remind)|remind me in (?:ten|10) minutes/i
const FILLED_INTENT =
  /(?:发票|材料).*(?:补好|补上|补齐|收到|传了|上传)|invoice.*(?:added|attached|uploaded|sent)|(?:added|attached|uploaded).*(?:invoice|material)/i

function materialOf(event: ProactiveEvent): string {
  if (event.replyLanguage === 'en') return event.missingMaterial || 'invoice'
  return event.missingMaterial || '发票'
}

export class ProactiveNotificationLoop {
  private state: ProactiveLoopState = emptyProactiveState()
  private counters: ProactiveLoopCounters = emptyProactiveCounters()
  private loadedFromDisk = false

  constructor(private readonly deps: ProactiveLoopDeps) {}

  snapshot(): ProactiveLoopState {
    return JSON.parse(JSON.stringify(this.state)) as ProactiveLoopState
  }

  stats(): ProactiveLoopCounters {
    return { ...this.counters }
  }

  /** 重启后从盘上恢复；不触发任何播报。 */
  load(state: ProactiveLoopState | null | undefined): void {
    this.state = state ? (JSON.parse(JSON.stringify(state)) as ProactiveLoopState) : emptyProactiveState()
    this.loadedFromDisk = true
    this.counters.restoredFromDisk += 1
  }

  /** 宿主检测到缺材料等事件：同一 eventId 只通知一次。 */
  emit(event: ProactiveEvent): 'emitted' | 'duplicate' {
    if (this.state.deliveredEvents[event.eventId]) {
      this.counters.dedupChecks += 1
      return 'duplicate'
    }
    const language = event.replyLanguage
    const copy = COPY[language]
    this.state.events[event.eventId] = { ...event }
    this.state.deliveredEvents[event.eventId] = this.deps.now()
    this.deliver(copy.notifyTitle, copy.notify(event.taskTitle, materialOf(event)), event, 'warning')
    this.trace('emit', event)
    return 'emitted'
  }

  /**
   * 用户对通知的回复。只识别本闭环的两句固定意图：
   * - “十分钟后再提醒我” → 排一条 10 分钟后的提醒；
   * - “发票补好了，继续吧” → 标记补齐、撤销提醒、等待真实恢复结果。
   */
  async reply(taskId: string, text: string): Promise<'scheduled' | 'resumed' | 'resumed_failed' | 'ignored'> {
    const event = this.latestEventFor(taskId)
    if (!event) return 'ignored'
    const language = event.replyLanguage
    const material = materialOf(event)
    if (FILLED_INTENT.test(text)) {
      this.state.filledTasks[taskId] = this.deps.now()
      let revoked = 0
      for (const reminder of Object.values(this.state.reminders)) {
        if (reminder.taskId !== taskId || reminder.status !== 'scheduled') continue
        reminder.status = 'revoked'
        revoked += 1
      }
      this.counters.revokedReminders += revoked
      this.trace('revoke', event, `revoked=${revoked}`)
      let resumed = false
      try {
        resumed = await this.deps.resumeTask(taskId)
      } catch {
        resumed = false
      }
      this.counters.broadcasts += 1
      if (resumed) {
        this.counters.resumedTasks += 1
        this.trace('resume_ok', event)
        this.deps.broadcast(COPY[language].filledAck())
      } else {
        this.counters.resumeFailures += 1
        this.trace('resume_failed', event, 'resumeTask returned false/error')
        this.deps.broadcast(COPY[language].resumeFailed())
      }
      this.persist()
      return resumed ? 'resumed' : 'resumed_failed'
    }
    if (DELAY_INTENT.test(text)) {
      const eventId = `${event.eventId}:reminder`
      const now = this.deps.now()
      this.state.reminders[eventId] = {
        eventId,
        taskId,
        dueAt: now + 10 * 60_000,
        scheduledAt: now,
        status: 'scheduled',
      }
      this.counters.scheduledReminders += 1
      this.trace('schedule', event, `dueAt=${now + 10 * 60_000}`)
      this.counters.broadcasts += 1
      this.deps.broadcast(COPY[language].delayAck(material))
      this.persist()
      return 'scheduled'
    }
    return 'ignored'
  }

  /**
   * 到期扫描。补齐、任务结束或已投递 → 静默；否则只提醒一次。
   * 重复的定时扫描不会重复计数；显式重复投递走 `handleReminderDue`。
   */
  tick(at = this.deps.now()): ProactiveTickResult {
    const result: ProactiveTickResult = { delivered: [], silent: [], deduped: [] }
    for (const [eventId, reminder] of Object.entries(this.state.reminders)) {
      if (reminder.status !== 'scheduled' || reminder.dueAt > at) continue
      const outcome = this.processReminder(eventId, at, false)
      if (outcome === 'delivered') result.delivered.push(eventId)
      else if (outcome === 'silent') result.silent.push(eventId)
      else if (outcome === 'duplicate') result.deduped.push(eventId)
    }
    return result
  }

  /**
   * 宿主显式投递一条到期事件（例如从磁盘恢复后再次收到同一 eventId）。
   * 已投递过 → 只记一次去重检查，不产生播报。
   */
  handleReminderDue(eventId: string, at = this.deps.now()): 'delivered' | 'silent' | 'duplicate' | 'ignored' {
    const reminder = this.state.reminders[eventId]
    if (!reminder) return 'ignored'
    return this.processReminder(eventId, at, true)
  }

  private processReminder(
    eventId: string,
    at: number,
    explicit: boolean,
  ): 'delivered' | 'silent' | 'duplicate' | 'ignored' {
    const reminder = this.state.reminders[eventId]
    if (!reminder) return 'ignored'
    if (reminder.status === 'delivered') {
      if (!explicit) return 'ignored'
      this.counters.dedupChecks += 1
      this.trace('dedup', this.state.events[reminder.eventId.replace(/:reminder$/, '')], 'already delivered')
      return 'duplicate'
    }
    if (reminder.status !== 'scheduled' || reminder.dueAt > at) return 'ignored'
    const event = this.state.events[reminder.eventId.replace(/:reminder$/, '')]
    if (event) {
      if (this.state.filledTasks[reminder.taskId] || this.deps.isTaskActive?.(reminder.taskId) === false) {
        reminder.status = 'revoked'
        this.trace('due_silent', event, 'filled or task inactive')
        this.persist()
        return 'silent'
      }
      if (this.state.deliveredEvents[eventId]) {
        reminder.status = 'delivered'
        this.counters.dedupChecks += 1
        this.trace('dedup', event, 'event already delivered')
        this.persist()
        return 'duplicate'
      }
      const language = event.replyLanguage
      const copy = COPY[language]
      this.state.deliveredEvents[eventId] = at
      reminder.status = 'delivered'
      if (this.loadedFromDisk) {
        this.counters.restoredUnread += 1
        this.loadedFromDisk = false
      }
      this.deliver(
        copy.notifyTitle,
        copy.reminder(event.taskTitle, materialOf(event)),
        { ...event, eventId },
        'warning',
      )
      this.trace('due_delivered', event, `restored=${this.counters.restoredUnread}`)
      return 'delivered'
    }
    reminder.status = 'revoked'
    this.trace('due_silent', undefined, 'event missing')
    this.persist()
    return 'silent'
  }

  private latestEventFor(taskId: string): ProactiveEvent | undefined {
    let latest: ProactiveEvent | undefined
    for (const event of Object.values(this.state.events)) {
      if (event.taskId !== taskId) continue
      if (!latest || event.stateVersion >= latest.stateVersion) latest = event
    }
    return latest
  }

  private trace(action: ProactiveTraceEntry['action'], event?: ProactiveEvent, note?: string): void {
    this.deps.trace?.({
      at: this.deps.now(),
      action,
      ...(event ? { eventId: event.eventId, taskId: event.taskId } : {}),
      ...(note ? { note } : {}),
    })
  }

  private deliver(title: string, body: string, event: ProactiveEvent, tone: 'info' | 'warning'): void {
    this.counters.emittedNotifications += 1
    this.counters.popups += 1
    this.counters.broadcasts += 1
    this.deps.notify({ eventId: event.eventId, taskId: event.taskId, title, body, tone })
    this.deps.broadcast(body)
    this.persist()
  }

  private persist(): void {
    this.deps.persist(this.snapshot())
  }
}

export function createProactiveNotificationLoop(deps: ProactiveLoopDeps): ProactiveNotificationLoop {
  return new ProactiveNotificationLoop(deps)
}

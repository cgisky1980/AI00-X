import { describe, expect, it } from 'vitest'
import {
  createProactiveNotificationLoop,
  type ProactiveEvent,
  type ProactiveLoopState,
} from './notificationLoop'

const T0 = Date.UTC(2026, 11, 9, 12, 0, 0)
const EVENT: ProactiveEvent = {
  eventId: 'evt-B-F2-invoice-001',
  eventType: 'missing_material',
  taskId: 'task-oct-reimburse',
  taskTitle: '十月报销单',
  stateVersion: 7,
  replyLanguage: 'zh',
  missingMaterial: '发票',
  availableActions: ['补齐材料', '十分钟后再提醒'],
}

function makeLoop(options: { resumeOk?: boolean } = {}) {
  const log = {
    notifications: [] as { eventId: string; title: string; body: string }[],
    broadcasts: [] as string[],
    resumes: [] as string[],
  }
  let persisted: ProactiveLoopState | null = null
  let now = T0
  const loop = createProactiveNotificationLoop({
    now: () => now,
    notify: input => log.notifications.push({ eventId: input.eventId, title: input.title, body: input.body }),
    broadcast: text => log.broadcasts.push(text),
    resumeTask: async taskId => {
      log.resumes.push(taskId)
      return options.resumeOk ?? true
    },
    persist: state => {
      persisted = state
    },
  })
  return {
    loop,
    log,
    advance: (ms: number) => {
      now += ms
      return now
    },
    persisted: () => persisted,
    setNow: (at: number) => {
      now = at
    },
  }
}

describe('proactive notification loop (C-20261209-001)', () => {
  it('缺发票：十分钟后提醒 → 第五分钟补齐 → 到期静默', async () => {
    const t = makeLoop()
    expect(t.loop.emit(EVENT)).toBe('emitted')
    t.advance(30_000)
    expect(await t.loop.reply(EVENT.taskId, '十分钟后再提醒我。')).toBe('scheduled')
    t.advance(5 * 60_000)
    expect(await t.loop.reply(EVENT.taskId, '发票补好了，继续吧。')).toBe('resumed')
    t.advance(5 * 60_000)
    const result = t.loop.tick(t.advance(0))
    expect(result.delivered).toEqual([])
    expect(t.loop.snapshot().reminders[`${EVENT.eventId}:reminder`].status).toBe('revoked')

    const stats = t.loop.stats()
    expect(stats.emittedNotifications).toBe(1)
    expect(stats.popups).toBe(1)
    expect(stats.broadcasts).toBe(3)
    expect(stats.scheduledReminders).toBe(1)
    expect(stats.resumedTasks).toBe(1)
    expect(stats.revokedReminders).toBe(1)
    expect(stats.dedupChecks).toBe(0)
    expect(t.log.resumes).toEqual([EVENT.taskId])
    expect(t.log.notifications).toHaveLength(1)
    // 到期没有第二次通知/播报
    expect(t.log.broadcasts).toHaveLength(3)
  })

  it('未补齐 + 重启：到期只提醒一次，重复投递去重', async () => {
    const first = makeLoop()
    expect(first.loop.emit(EVENT)).toBe('emitted')
    first.advance(30_000)
    expect(await first.loop.reply(EVENT.taskId, '十分钟后再提醒我。')).toBe('scheduled')
    const saved = first.persisted()
    expect(saved).not.toBeNull()

    // 应用重启：新实例从盘上恢复
    const second = makeLoop()
    second.setNow(first.advance(6 * 60_000))
    second.loop.load(saved)
    expect(second.loop.stats().restoredFromDisk).toBe(1)

    // 到期
    second.setNow(first.advance(4 * 60_000 + 30_000))
    const due = second.loop.tick()
    expect(due.delivered).toEqual([`${EVENT.eventId}:reminder`])
    expect(second.loop.stats().restoredUnread).toBe(1)

    // 同一 eventId 重复投递
    second.setNow(first.advance(5_000))
    expect(second.loop.handleReminderDue(`${EVENT.eventId}:reminder`)).toBe('duplicate')
    expect(second.loop.stats().dedupChecks).toBe(1)

    const a = first.loop.stats()
    const b = second.loop.stats()
    expect(a.emittedNotifications + b.emittedNotifications).toBe(2)
    expect(a.popups + b.popups).toBe(2)
    expect(a.broadcasts + b.broadcasts).toBe(3)
    expect(a.scheduledReminders + b.scheduledReminders).toBe(1)
    expect(a.resumedTasks + b.resumedTasks).toBe(0)
    expect(first.log.notifications.length + second.log.notifications.length).toBe(2)
    expect(first.log.resumes.length + second.log.resumes.length).toBe(0)
  })

  it('恢复失败：记录失败与提醒状态，不谎称已继续', async () => {
    const t = makeLoop({ resumeOk: false })
    t.loop.emit(EVENT)
    t.advance(30_000)
    await t.loop.reply(EVENT.taskId, '十分钟后再提醒我。')
    t.advance(5 * 60_000)
    expect(await t.loop.reply(EVENT.taskId, '发票补好了，继续吧。')).toBe('resumed_failed')
    const stats = t.loop.stats()
    expect(stats.resumedTasks).toBe(0)
    expect(stats.resumeFailures).toBe(1)
    expect(stats.revokedReminders).toBe(1)
    expect(t.log.broadcasts.at(-1)).toContain('没恢复')
    const reminder = t.loop.snapshot().reminders[`${EVENT.eventId}:reminder`]
    expect(reminder.status).toBe('revoked')
    t.advance(5 * 60_000)
    expect(t.loop.tick().delivered).toEqual([])
  })
})

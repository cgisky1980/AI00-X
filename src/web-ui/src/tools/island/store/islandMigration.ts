import { useIslandTopicStore } from './islandTopicStore'

/**
 * 旧 `ai00-x:island-concierge:v1` 演示数据 → 话题历史的一次性幂等迁移。
 *
 * - 有 agentSessionId / workbenchId 的 ticket 进入同名话题并关联任务；
 * - ticket 的 request / notes 作为用户消息，result 作为助手消息；
 * - 无法归属的旧消息按顺序并入「早期记录」；
 * - 已结束事项只留在历史，不进入快览（迁移后不恢复 currentTopicId）。
 */

const LEGACY_KEY = 'ai00-x:island-concierge:v1'
const MARKER_KEY = 'ai00-x:island-topics-migrated:v1'

interface LegacyTicket {
  id: string
  title?: string
  request?: string
  notes?: string[]
  result?: string
  taskId?: string
  workbenchId?: string
  agentSessionId?: string
  updated?: number
}

interface LegacyMessage {
  id: string
  text: string
  role?: string
  source?: string
  target?: string
}

interface LegacyDesk {
  tickets?: LegacyTicket[]
  messages?: LegacyMessage[]
}

interface LegacyData {
  tickets: LegacyTicket[]
  messages: LegacyMessage[]
}

function readLegacy(): LegacyData | undefined {
  const raw = localStorage.getItem(LEGACY_KEY)
  if (!raw) return undefined
  try {
    const parsed = JSON.parse(raw) as { state?: { desk?: LegacyDesk } }
    const desk = parsed?.state?.desk
    if (!desk) return undefined
    return {
      tickets: Array.isArray(desk.tickets) ? desk.tickets : [],
      messages: Array.isArray(desk.messages) ? desk.messages : [],
    }
  } catch {
    return undefined
  }
}

function normalizedTitle(text: string) {
  const chars = Array.from(text.replace(/\s+/g, ' ').trim())
  return chars.length > 24 ? `${chars.slice(0, 24).join('')}…` : chars.join('')
}

function messageId() {
  return crypto.randomUUID()
}

export function migrateIslandTopicsOnce(): void {
  try {
    if (localStorage.getItem(MARKER_KEY) === '1') return
    const store = useIslandTopicStore.getState()
    // 已有话题：不覆盖用户数据，只补标记。
    if (store.topics.length > 0) {
      localStorage.setItem(MARKER_KEY, '1')
      return
    }

    const legacy = readLegacy()
    if (!legacy) {
      localStorage.setItem(MARKER_KEY, '1')
      return
    }

    const now = Date.now()
    const topicByTicket = new Map<string, string>()
    const tickets = [...legacy.tickets].sort((a, b) => (a.updated ?? 0) - (b.updated ?? 0))

    for (const ticket of tickets) {
      const taskId = ticket.taskId ?? ticket.workbenchId
      if (!ticket.agentSessionId && !taskId) continue
      const title = normalizedTitle(ticket.title || ticket.request || '早期记录')
      let topicId = useIslandTopicStore.getState().topics
        .find(topic => topic.title === title)?.id
      if (!topicId) {
        topicId = store.createTopic(title, {
          taskId,
          sessionId: ticket.agentSessionId,
        })
      } else {
        store.linkTask(topicId, taskId ?? '', ticket.agentSessionId)
      }
      topicByTicket.set(ticket.id, topicId)

      const at = ticket.updated ?? now
      if (ticket.request?.trim()) {
        store.appendMessage(topicId, {
          id: messageId(),
          role: 'user',
          source: '文字',
          text: ticket.request,
          at,
          kind: 'chat',
          ...(taskId ? { taskId } : {}),
          ...(ticket.agentSessionId ? { sessionId: ticket.agentSessionId } : {}),
        })
      }
      for (const note of ticket.notes ?? []) {
        if (!note.trim()) continue
        store.appendMessage(topicId, {
          id: messageId(),
          role: 'user',
          source: '文字',
          text: note,
          at,
          kind: 'chat',
        })
      }
      if (ticket.result?.trim()) {
        store.appendMessage(topicId, {
          id: messageId(),
          role: 'assistant',
          source: '系统',
          text: ticket.result,
          at,
          kind: 'chat',
          ...(taskId ? { taskId } : {}),
          ...(ticket.agentSessionId ? { sessionId: ticket.agentSessionId } : {}),
        })
      }
    }

    // 能确定归属的旧消息（target = ticket id）补进对应话题。
    for (const message of legacy.messages) {
      const topicId = message.target ? topicByTicket.get(message.target) : undefined
      if (!topicId) continue
      store.appendMessage(topicId, {
        id: messageId(),
        role: message.role === '你' ? 'user' : message.role === '总管家' ? 'assistant' : 'system',
        source: message.source === '语音' ? '语音' : message.source === '文字' ? '文字' : '系统',
        text: message.text,
        at: now,
        kind: 'chat',
      })
    }

    const early = legacy.messages.filter(message =>
      !message.target || !topicByTicket.has(message.target))
    if (early.length) {
      const topicId = store.createTopic('早期记录')
      for (const message of early) {
        store.appendMessage(topicId, {
          id: messageId(),
          role: message.role === '你' ? 'user' : message.role === '总管家' ? 'assistant' : 'system',
          source: message.source === '语音' ? '语音' : message.source === '文字' ? '文字' : '系统',
          text: message.text,
          at: now,
          kind: 'chat',
        })
      }
    }

    // 旧话题只作为历史，不自动成为当前话题（打开岛不恢复旧会话）。
    useIslandTopicStore.setState({ currentTopicId: undefined, previousTopicId: undefined })
    localStorage.setItem(MARKER_KEY, '1')
  } catch {
    // 迁移失败不阻断岛启动；下次挂载会重试。
  }
}

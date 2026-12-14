import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import { invalidateIslandHistory } from './islandMemory'

/** 话题消息角色：用户 / 助手 / 系统。 */
export type IslandMessageRole = 'user' | 'assistant' | 'system'
/** 消息来源：文字输入、语音、系统写入。 */
export type IslandMessageSource = '文字' | '语音' | '系统'
/** 消息类型：普通对话 / 动作回执 / 已答问题 / 进展。 */
export type IslandMessageKind = 'chat' | 'action' | 'answer' | 'progress'

export interface IslandTopicMessage {
  attachments?: string[]
  id: string
  role: IslandMessageRole
  source: IslandMessageSource
  text: string
  at: number
  kind: IslandMessageKind
  intent?: string
  replyTo?: string
  taskId?: string
  sessionId?: string
  questionRpcId?: string
}

export interface IslandTopic {
  id: string
  title: string
  createdAt: number
  updatedAt: number
  summary: string
  decisions: string[]
  linkedTaskIds: string[]
  linkedSessionIds: string[]
  messages: IslandTopicMessage[]
}

interface TimelineState {
  timeline: IslandTopic
  getTopic: (id?: string) => IslandTopic | undefined
  appendMessage: (topicId: string, message: IslandTopicMessage) => void
  deleteChatMessage: (topicId: string, messageId: string) => void
  updateSummary: (topicId: string, summary: string) => void
  addDecision: (topicId: string, decision: string) => void
  linkTask: (topicId: string, taskId: string, sessionId?: string) => void
}

const titleOf = (text: string) => Array.from(text.trim()).slice(0, 24).join('') || '灵动岛'
const pushUnique = (list: string[], value?: string) => !value || list.includes(value) ? list : [...list, value]

// 唯一时间线。id 只用于关联附件和任务回执，不作为聊天路由目标。
export const useIslandTopicStore = create<TimelineState>()(persist((set, get) => {
  const now = Date.now()
  function update(id: string, change: (timeline: IslandTopic) => IslandTopic) {
    set(state => state.timeline.id === id ? { timeline: change(state.timeline) } : state)
  }
  return {
    timeline: {
      id: crypto.randomUUID(), title: '灵动岛', createdAt: now, updatedAt: now,
      summary: '', messages: [], decisions: [], linkedTaskIds: [], linkedSessionIds: [],
    },
    getTopic: id => {
      const { timeline } = get()
      return id === undefined || timeline.id === id ? timeline : undefined
    },
    deleteChatMessage: (id, messageId) => update(id, timeline => {
      const message = timeline.messages.find(m => m.id === messageId)
      if (!message || message.kind !== 'chat' || message.taskId || message.sessionId) return timeline
      invalidateIslandHistory()
      const messages = timeline.messages.filter(m => m !== message)
      const title = titleOf(messages.find(m => m.role === 'user' && m.kind === 'chat')?.text ?? '')
      return { ...timeline, title, messages, summary: '' }
    }),
    appendMessage: (id, message) => update(id, timeline => ({
      ...timeline,
      title: !timeline.messages.length && message.role === 'user' ? titleOf(message.text) : timeline.title,
      messages: [...timeline.messages, message],
      updatedAt: Math.max(timeline.updatedAt, message.at),
    })),
    updateSummary: (id, summary) => update(id, timeline => ({ ...timeline, summary, updatedAt: Date.now() })),
    addDecision: (id, decision) => update(id, timeline => ({
      ...timeline, decisions: pushUnique(timeline.decisions, decision.trim()),
    })),
    linkTask: (id, taskId, sessionId) => update(id, timeline => ({
      ...timeline,
      linkedTaskIds: pushUnique(timeline.linkedTaskIds, taskId),
      linkedSessionIds: pushUnique(timeline.linkedSessionIds, sessionId),
    })),
  }
}, {
  name: 'ai00-x:island-timeline:v1',
  partialize: state => ({ timeline: state.timeline }),
}))

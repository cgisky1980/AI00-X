import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import { invoke } from '@tauri-apps/api/core'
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
  tabOpen?: boolean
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

export interface IslandTopicLinks {
  tabOpen?: boolean
  taskId?: string
  sessionId?: string
  /** 显式指定上一话题；缺省取创建前的当前话题。 */
  previousTopicId?: string
}

interface IslandTopicState {
  topics: IslandTopic[]
  currentTopicId?: string
  previousTopicId?: string
  /** 新建话题并切为当前；返回新话题 id。 */
  createTopic: (title: string, links?: IslandTopicLinks) => string
  switchTopic: (topicId: string) => void
  appendMessage: (topicId: string, message: IslandTopicMessage) => void
  deleteChatMessage: (topicId: string, messageId: string) => void
  updateSummary: (topicId: string, summary: string) => void
  addDecision: (topicId: string, decision: string) => void
  linkTask: (topicId: string, taskId: string, sessionId?: string) => void
  deleteTopic: (topicId: string) => void
  setPreviousTopic: (topicId?: string) => void
  /** 「接回上一话题」：当前与上一话题互换。 */
  restorePreviousTopic: () => void
  getTopic: (topicId?: string) => IslandTopic | undefined
}

const titleOf = (text: string) => {
  const trimmed = text.replace(/\s+/g, ' ').trim()
  const chars = Array.from(trimmed)
  const title = chars.length > 24 ? `${chars.slice(0, 24).join('')}…` : trimmed
  return title || '未命名话题'
}

const pushUnique = (list: string[], value: string) => (list.includes(value) ? list : [...list, value])

export const useIslandTopicStore = create<IslandTopicState>()(persist((set, get) => ({
  topics: [],
  createTopic: (title, links) => {
    const now = Date.now()
    const id = crypto.randomUUID()
    set((state) => {
      const previous = links?.previousTopicId ?? state.currentTopicId
      const topic: IslandTopic = {
        id,
        title: titleOf(title),
        tabOpen: links?.tabOpen,
        createdAt: now,
        updatedAt: now,
        summary: '',
        decisions: [],
        linkedTaskIds: links?.taskId ? [links.taskId] : [],
        linkedSessionIds: links?.sessionId ? [links.sessionId] : [],
        messages: [],
      }
      return {
        topics: [...state.topics, topic],
        currentTopicId: id,
        previousTopicId: previous && previous !== id && state.topics.some(t => t.id === previous)
          ? previous
          : undefined,
      }
    })
    return id
  },
  switchTopic: (topicId) => set((state) => (
    state.topics.some(t => t.id === topicId) && state.currentTopicId !== topicId
      ? { currentTopicId: topicId, previousTopicId: state.currentTopicId }
      : {}
  )),
  deleteChatMessage: (topicId, messageId) => set(state => {
    const topic = state.topics.find(t => t.id === topicId)
    const message = topic?.messages.find(m => m.id === messageId)
    if (!topic || !message || message.kind !== 'chat' || message.taskId || message.sessionId) return {}
    invalidateIslandHistory()
    const messages = topic.messages.filter(m => m !== message)
    const title = titleOf(messages.find(m => m.role === 'user' && m.kind === 'chat')?.text ?? '')
    return { topics: state.topics.map(t => t === topic ? { ...topic, title, messages, summary: '' } : t) }
  }),
  appendMessage: (topicId, message) => set((state) => {
    const index = state.topics.findIndex(t => t.id === topicId)
    if (index < 0) return {}
    const topic = state.topics[index]
    const topics = state.topics.slice()
    topics[index] = {
      ...topic,
      messages: [...topic.messages, message],
      updatedAt: Math.max(topic.updatedAt, message.at),
    }
    return { topics }
  }),
  updateSummary: (topicId, summary) => set((state) => {
    const index = state.topics.findIndex(t => t.id === topicId)
    if (index < 0) return {}
    const topics = state.topics.slice()
    topics[index] = { ...topics[index], summary, updatedAt: Date.now() }
    return { topics }
  }),
  addDecision: (topicId, decision) => set((state) => {
    const value = decision.trim()
    if (!value) return {}
    const index = state.topics.findIndex(t => t.id === topicId)
    if (index < 0) return {}
    const topic = state.topics[index]
    if (topic.decisions.includes(value)) return {}
    const topics = state.topics.slice()
    topics[index] = { ...topic, decisions: [...topic.decisions, value], updatedAt: Date.now() }
    return { topics }
  }),
  linkTask: (topicId, taskId, sessionId) => set((state) => {
    const index = state.topics.findIndex(t => t.id === topicId)
    if (index < 0 || (!taskId && !sessionId)) return {}
    const topic = state.topics[index]
    const linkedTaskIds = taskId ? pushUnique(topic.linkedTaskIds, taskId) : topic.linkedTaskIds
    const linkedSessionIds = sessionId ? pushUnique(topic.linkedSessionIds, sessionId) : topic.linkedSessionIds
    if (linkedTaskIds === topic.linkedTaskIds && linkedSessionIds === topic.linkedSessionIds) return {}
    const topics = state.topics.slice()
    topics[index] = { ...topic, linkedTaskIds, linkedSessionIds }
    return { topics }
  }),
  deleteTopic: (topicId) => set((state) => {
    if (!state.topics.some(t => t.id === topicId)) return {}
    // 话题删除连带清掉按话题加密保存的受控浏览器状态（P3.4）。
    void invoke('island_browser_state_delete', { topicId }).catch(() => {})
    void invoke('island_images_clear', { topic: topicId }).catch(() => {})
    void invoke('forget_island_receipts', { topic: topicId }).catch(() => {})
    const topics = state.topics.filter(t => t.id !== topicId)
    const fallback = state.previousTopicId && state.previousTopicId !== topicId
      ? state.previousTopicId
      : topics.at(-1)?.id
    return {
      topics,
      currentTopicId: state.currentTopicId === topicId ? fallback : state.currentTopicId,
      previousTopicId: state.previousTopicId === topicId ? undefined : state.previousTopicId,
    }
  }),
  setPreviousTopic: (topicId) => set((state) => (
    topicId && state.topics.some(t => t.id === topicId) ? { previousTopicId: topicId } : { previousTopicId: undefined }
  )),
  restorePreviousTopic: () => set((state) => {
    const previous = state.previousTopicId
    if (!previous || !state.topics.some(t => t.id === previous)) return {}
    return { currentTopicId: previous, previousTopicId: state.currentTopicId }
  }),
  getTopic: (topicId) => {
    const { topics, currentTopicId } = get()
    const id = topicId ?? currentTopicId
    return id ? topics.find(t => t.id === id) : undefined
  },
}), {
  name: 'ai00-x:island-topics:v1',
  partialize: (state) => ({
    topics: state.topics,
    currentTopicId: state.currentTopicId,
    previousTopicId: state.previousTopicId,
  }),
  // 重启后 currentTopicId / previousTopicId 必须仍指向存在的话题。
  merge: (persisted, current) => {
    const saved = (persisted ?? {}) as Partial<Pick<IslandTopicState, 'topics' | 'currentTopicId' | 'previousTopicId'>>
    const topics = Array.isArray(saved.topics) ? saved.topics : []
    const ids = new Set(topics.map(topic => topic.id))
    return {
      ...current,
      topics,
      currentTopicId: saved.currentTopicId && ids.has(saved.currentTopicId) ? saved.currentTopicId : undefined,
      previousTopicId: saved.previousTopicId && ids.has(saved.previousTopicId) ? saved.previousTopicId : undefined,
    }
  },
}))

import { create } from 'zustand'
import { persist } from 'zustand/middleware'

/** 话题消息角色：用户 / 助手 / 系统。 */
export type IslandMessageRole = 'user' | 'assistant' | 'system'
/** 消息来源：文字输入、语音、系统写入。 */
export type IslandMessageSource = '文字' | '语音' | '系统'
/** 消息类型：普通对话 / 澄清提示 / 动作回执 / 已答问题 / 进展。 */
export type IslandMessageKind = 'chat' | 'clarify' | 'action' | 'answer' | 'progress'

/** 左侧历史里的可点资源条目：只在界面展示，不进播报与字幕。 */
export interface IslandMessageLink {
  title: string
  url: string
  /** 可读域名（www. 已去掉），作为副标题。 */
  host: string
}

/** 模型对「这条检索结果要不要建成任务、建成什么任务」的建议。 */
export interface IslandTaskSuggestion {
  /** 是否值得交给工作台做成后续任务；一次性事实查询为 false。 */
  useful: boolean
  /** 建议的任务类型（学习计划 / 调研任务 / 行程规划…），空串表示模型未给出。 */
  kind: string
  /** 建议的任务标题，空串表示模型未给出。 */
  title: string
}

export interface IslandTopicMessage {
  attachments?: string[]
  /** 检索得到的资源链接（教程/资料/来源页），由左侧对话历史以可点条目展示。 */
  links?: IslandMessageLink[]
  /** 由模型判断的任务建议：不同类型的结果建成不同类型的任务，不统一叫学习计划。 */
  suggestion?: IslandTaskSuggestion
  /** 界面操作总耗时（ms）：从「正在准备界面操作」到操作完成，仅挂在完成回执上。 */
  durationMs?: number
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
  setTaskSuggestion: (topicId: string, messageId: string, suggestion: IslandTaskSuggestion) => void
  updateSummary: (topicId: string, summary: string) => void
  addDecision: (topicId: string, decision: string) => void
  linkTask: (topicId: string, taskId: string, sessionId?: string) => void
  /** 清空对话：连同摘要/决定一起移除，后续上下文不再带最近四轮。 */
  clearMessages: (topicId: string) => void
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
    appendMessage: (id, message) => update(id, timeline => ({
      ...timeline,
      title: !timeline.messages.length && message.role === 'user' ? titleOf(message.text) : timeline.title,
      messages: [...timeline.messages, message],
      updatedAt: Math.max(timeline.updatedAt, message.at),
    })),
    setTaskSuggestion: (id, messageId, suggestion) => update(id, timeline => ({
      ...timeline,
      messages: timeline.messages.map(message => message.id === messageId ? { ...message, suggestion } : message),
    })),
    updateSummary: (id, summary) => update(id, timeline => timeline.messages.length
      ? { ...timeline, summary, updatedAt: Date.now() }
      : timeline),
    addDecision: (id, decision) => update(id, timeline => ({
      ...timeline, decisions: pushUnique(timeline.decisions, decision.trim()),
    })),
    linkTask: (id, taskId, sessionId) => update(id, timeline => ({
      ...timeline,
      linkedTaskIds: pushUnique(timeline.linkedTaskIds, taskId),
      linkedSessionIds: pushUnique(timeline.linkedSessionIds, sessionId),
    })),
    clearMessages: id => update(id, timeline => ({
      ...timeline, title: '灵动岛', summary: '', decisions: [], messages: [], updatedAt: Date.now(),
    })),
  }
}, {
  name: 'ai00-x:island-timeline:v1',
  partialize: state => ({ timeline: state.timeline }),
}))

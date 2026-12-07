import { useTodoStore } from '../../todo/store/todoStore'
import type { IntentGuess } from './concierge'
import { useIslandTopicStore } from './islandTopicStore'

/**
 * 「输入 → 归属话题」的纯函数 + 调用包装。
 *
 * 纯函数只吃数据（话题、任务标题、意图、时间），便于单测；
 * resolveIslandTopic 负责读写 store 并返回最终话题 id。
 */

const IDLE_MS = 30 * 60 * 1000

export interface TopicRef {
  id: string
  title: string
  linkedTaskIds: string[]
  updatedAt: number
}

export interface TopicRouteInput {
  text: string
  topics: TopicRef[]
  currentTopicId?: string
  /** 工作台任务标题（id + title），用于「明确提到关联任务标题」。 */
  taskTitles?: Array<{ id: string; title: string }>
  intent?: string
  now?: number
}

export type TopicRouteKind = 'none' | 'ephemeral' | 'continue' | 'switch' | 'create' | 'ambiguous'

export interface TopicRouteDecision {
  kind: TopicRouteKind
  topicId?: string
  title?: string
  candidates?: Array<{ id: string; title: string }>
}

const CONTINUE_RE = /再短一点|再长一点|短一点|长一点|简单点|详细点|展开说说|补充一下|继续|接着|然后|刚才|刚刚|上面|之前|这个|那个|它|改成|换成|还是/
const PREFIX_RE = /^(请|麻烦|帮我|给我|帮忙)+/
const DESKTOP_COMMAND_RE = /^(打开|启动|关闭|停止|暂停|播放|静音|取消|收起|切到|切换|放一首|来一首|返回|回到)/
const STOP_SPEECH_RE = /停止播报|别说了|安静|闭嘴|别念了|不要播报/
const NEW_GOAL_RE = /帮我做|帮我写|帮我整理|帮我调研|写一份|写一篇|写个|整理一下|整理一份|调研一下|调研一份|调查一下|新建|创建一个|新建一个|做一份|做一下|生成一份|生成一个|生成一下|准备一份|分析一下|设计一个|安排一下|列一份|列个/
const QUESTION_RE = /[?？]|吗|什么|哪个|哪些|多少|怎么|为什么|是否|能不能|可不可以/

function squash(text: string) {
  return text.normalize('NFKC').replace(/\s+/g, '').toLowerCase()
}

function isSubstantial(text: string) {
  const trimmed = text.trim()
  if (!trimmed) return false
  // 空串或纯标点/符号不算实质输入。
  return /[\p{L}\p{N}]/u.test(trimmed)
}

function coreOf(text: string) {
  return text.trim().replace(PREFIX_RE, '')
}

function isDesktopCommand(text: string) {
  const core = coreOf(text)
  return DESKTOP_COMMAND_RE.test(core) || STOP_SPEECH_RE.test(core)
}

function isNewGoal(text: string, intent?: string) {
  if (intent === 'delegate') return true
  if (QUESTION_RE.test(text)) return false
  return NEW_GOAL_RE.test(text)
}

function titleOf(text: string, taskTitles: Array<{ id: string; title: string }>) {
  const normalized = squash(text)
  const task = taskTitles
    .filter(item => item.title.trim().length >= 2 && normalized.includes(squash(item.title)))
    .sort((a, b) => b.title.length - a.title.length)[0]
  if (task) return task.title.trim()
  const trimmed = text.replace(/\s+/g, ' ').trim()
  const chars = Array.from(trimmed)
  return chars.length > 12 ? chars.slice(0, 12).join('') : trimmed
}

/** 纯函数：根据输入线索判断话题归属。 */
export function routeTopic(input: TopicRouteInput): TopicRouteDecision {
  const text = input.text.trim()
  if (!isSubstantial(text)) return { kind: 'none' }

  const current = input.currentTopicId
    ? input.topics.find(topic => topic.id === input.currentTopicId)
    : undefined
  const taskTitles = input.taskTitles ?? []
  const titleById = new Map(taskTitles.map(item => [item.id, item.title]))

  // 临时桌面命令（打开/启动/停止/播放/关闭…）：记回执，保留原话题与待答焦点。
  if (isDesktopCommand(text)) {
    return { kind: 'ephemeral', topicId: current?.id }
  }

  // 明确提到已有话题标题或关联任务标题：恢复对应上下文（跨天有效）。
  const matches = input.topics.filter(topic => {
    const title = squash(topic.title)
    if (title.length < 2) return false
    if (squash(text).includes(title)) return true
    return topic.linkedTaskIds.some(taskId => {
      const taskTitle = titleById.get(taskId)
      return !!taskTitle && taskTitle.trim().length >= 2 && squash(text).includes(squash(taskTitle))
    })
  })
  const distinct = [...new Map(matches.map(topic => [topic.id, topic])).values()]
  if (distinct.length > 1 && isNewGoal(text, input.intent)) {
    // 同名/多话题且会影响执行：先澄清，不自动切。
    return {
      kind: 'ambiguous',
      candidates: distinct.map(topic => ({ id: topic.id, title: topic.title })),
    }
  }
  if (distinct.length) {
    const target = distinct
      .slice()
      .sort((a, b) => b.updatedAt - a.updatedAt)[0]
    return { kind: 'switch', topicId: target.id }
  }

  // 新目标且已有当前话题：自动开新题，可「接回上一话题」。
  if (isNewGoal(text, input.intent)) {
    return { kind: 'create', title: titleOf(text, taskTitles) }
  }

  // 延续语接当前话题。
  if (current && CONTINUE_RE.test(text)) return { kind: 'continue', topicId: current.id }

  // 空闲 >30 分钟只是辅助信号：新实质输入且无显式引用时开新题。
  const now = input.now ?? Date.now()
  if (current && now - current.updatedAt > IDLE_MS) {
    return { kind: 'create', title: titleOf(text, taskTitles) }
  }

  if (current) return { kind: 'continue', topicId: current.id }
  // 没有当前话题：第一条实质输入才建题。
  return { kind: 'create', title: titleOf(text, taskTitles) }
}

export interface ResolvedIslandTopic {
  topicId?: string
  created: boolean
  switched: boolean
  ephemeral: boolean
  ambiguous?: Array<{ id: string; title: string }>
}

/** 调用包装：读写话题 store，返回最终归属与是否新建。 */
export function resolveIslandTopic(text: string, intent?: IntentGuess): ResolvedIslandTopic {
  const store = useIslandTopicStore.getState()
  const topics = store.topics.map(topic => ({
    id: topic.id,
    title: topic.title,
    linkedTaskIds: topic.linkedTaskIds,
    updatedAt: topic.updatedAt,
  }))
  const taskTitles = useTodoStore.getState().data.tasks.map(task => ({ id: task.id, title: task.title }))
  const decision = routeTopic({
    text,
    topics,
    currentTopicId: store.currentTopicId,
    taskTitles,
    intent: intent?.kind,
  })

  switch (decision.kind) {
    case 'none':
      return { created: false, switched: false, ephemeral: false }
    case 'ephemeral': {
      if (decision.topicId) {
        return { topicId: decision.topicId, created: false, switched: false, ephemeral: true }
      }
      // 没有原话题时给临时命令落一个轻量话题，回执不至于丢失。
      const id = store.createTopic(titleOf(text, taskTitles), {})
      return { topicId: id, created: true, switched: false, ephemeral: true }
    }
    case 'ambiguous':
      return {
        topicId: store.currentTopicId,
        created: false,
        switched: false,
        ephemeral: false,
        ambiguous: decision.candidates,
      }
    case 'switch':
      if (decision.topicId) store.switchTopic(decision.topicId)
      return { topicId: decision.topicId, created: false, switched: true, ephemeral: false }
    case 'create': {
      const id = store.createTopic(decision.title ?? titleOf(text, taskTitles), {
        previousTopicId: store.currentTopicId,
      })
      return { topicId: id, created: true, switched: false, ephemeral: false }
    }
    case 'continue':
    default: {
      if (decision.topicId) return { topicId: decision.topicId, created: false, switched: false, ephemeral: false }
      const id = store.createTopic(titleOf(text, taskTitles), {})
      return { topicId: id, created: true, switched: false, ephemeral: false }
    }
  }
}

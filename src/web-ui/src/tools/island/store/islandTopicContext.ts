import { aiApi, type AiCompleteOnceRequest } from '@/infrastructure/api/service-api/AIApi'
import { getAllMemories } from '@/infrastructure/api/aiMemoryApi'
import { selectRelevantMemories } from '@/agent/orchestrator/delegation'
import { useTodoStore } from '../../todo/store/todoStore'
import { useIslandTopicStore, type IslandTopic } from './islandTopicStore'
import { stripIslandToolCalls } from './islandEmotion'

const RECENT_MESSAGES = 12
const SUMMARY_THRESHOLD = 24
const MESSAGE_LIMIT = 200
const TRANSCRIPT_LIMIT = 40

const roleLabel = (role: IslandTopic['messages'][number]['role']) =>
  role === 'user' ? '用户' : role === 'assistant' ? '助手' : '系统'

function truncate(text: string, max = MESSAGE_LIMIT) {
  const chars = Array.from(text.trim())
  return chars.length > max ? `${chars.slice(0, max).join('')}…` : chars.join('')
}

function linkedTaskTitles(topic: IslandTopic) {
  if (!topic.linkedTaskIds.length) return []
  const titles = new Map(useTodoStore.getState().data.tasks.map(task => [task.id, task.title]))
  return topic.linkedTaskIds
    .map(taskId => titles.get(taskId))
    .filter((title): title is string => !!title)
}

export function buildConversationHistory(topic?: IslandTopic): NonNullable<AiCompleteOnceRequest['history']> {
  return (topic?.messages ?? [])
    .filter(message => message.kind === 'chat' && message.source !== '系统' && message.text.trim())
    .flatMap(({ role, text }) => {
      const content = truncate(role === 'assistant' ? stripIslandToolCalls(text) : text, 2000)
      return role === 'system' || !content ? [] : [{ role, content }]
    })
    .slice(-RECENT_MESSAGES)
}

/** 普通回答的背景资料。会话消息通过独立的 role 字段传给模型。 */
export function buildTopicPrompt(topicId?: string): string | undefined {
  const topic = useIslandTopicStore.getState().getTopic(topicId)
  if (!topic) return undefined
  const tasks = linkedTaskTitles(topic)
  const lines: string[] = [`当前话题：${topic.title}`]
  if (topic.summary) lines.push(`话题摘要：${topic.summary}`)
  if (topic.decisions.length) lines.push(`已决定：${topic.decisions.join('；')}`)
  if (tasks.length) lines.push(`关联任务：${tasks.join('；')}`)
  return lines.join('\n')
}

/**
 * 长期偏好片段：只读已启用记忆，按当前话题文本挑最多 3 条相关项。
 * 读取失败不阻断回答。
 */
export async function buildLongTermMemoryPrompt(topicId?: string): Promise<string | undefined> {
  const topic = useIslandTopicStore.getState().getTopic(topicId)
  if (!topic) return undefined
  try {
    const enabled = (await getAllMemories()).filter(memory => memory.enabled !== false)
    if (!enabled.length) return undefined
    const haystack = [
      topic.title,
      topic.summary,
      ...topic.messages.slice(-6).map(message => message.text),
    ].filter(Boolean).join('\n')
    const picked = selectRelevantMemories(enabled, haystack).slice(0, 3)
    if (!picked.length) return undefined
    return [
      '长期偏好（来源：灵动岛/AI 记忆）：',
      ...picked.map(memory => `- ${memory.title}：${memory.content}`),
    ].join('\n')
  } catch {
    return undefined
  }
}

function fallbackSummary(topic: IslandTopic, earlier: IslandTopic['messages']) {
  const tasks = linkedTaskTitles(topic)
  const digest = earlier
    .slice(-8)
    .map(message => `${roleLabel(message.role)}：${truncate(message.text, 80)}`)
    .join(' / ')
  return [
    `目标：${topic.title}`,
    `已决定事项：${topic.decisions.length ? topic.decisions.join('；') : '暂无'}`,
    `关联任务：${tasks.length ? tasks.join('；') : '暂无'}`,
    `可回溯摘要：${digest || '暂无'}`,
  ].join('\n')
}

const rolling = new Set<string>()

const SUMMARY_PROMPT = [
  '你是对话摘要器。把较早的对话压缩成一份能继续聊天的摘要，只保留目标、已决定事项、关联任务与可回溯要点。',
  '不要编造。按四行输出：',
  '目标：…',
  '已决定事项：…',
  '关联任务：…',
  '可回溯摘要：…',
].join('\n')

/** 消息超过 24 条时异步滚动摘要；失败用截断拼接兜底，不阻塞当前回复。 */
export async function rollTopicSummary(topicId: string, modelId = 'primary'): Promise<void> {
  if (rolling.has(topicId)) return
  const topic = useIslandTopicStore.getState().getTopic(topicId)
  if (!topic || topic.messages.length <= SUMMARY_THRESHOLD) return
  const earlier = topic.messages.slice(0, Math.max(0, topic.messages.length - RECENT_MESSAGES))
  if (!earlier.length) return
  rolling.add(topicId)
  try {
    const transcript = earlier
      .slice(-TRANSCRIPT_LIMIT)
      .map(message => `${roleLabel(message.role)}：${truncate(message.text)}`)
      .join('\n')
    const tasks = linkedTaskTitles(topic)
    const userPrompt = [
      `话题标题：${topic.title}`,
      `已有摘要：${topic.summary || '无'}`,
      `已决定事项：${topic.decisions.length ? topic.decisions.join('；') : '暂无'}`,
      `关联任务：${tasks.length ? tasks.join('；') : '暂无'}`,
      '较早对话：',
      transcript,
    ].join('\n')
    const response = await aiApi.completeOnce({
      modelId,
      systemPrompt: SUMMARY_PROMPT,
      userPrompt,
      timeoutSecs: 20,
    })
    const summary = response.text.trim() || fallbackSummary(topic, earlier)
    // 异步返回时话题可能已被删除，只更新仍存在的话题。
    if (useIslandTopicStore.getState().getTopic(topicId)) {
      useIslandTopicStore.getState().updateSummary(topicId, summary)
    }
  } catch {
    if (useIslandTopicStore.getState().getTopic(topicId)) {
      useIslandTopicStore.getState().updateSummary(topicId, fallbackSummary(topic, earlier))
    }
  } finally {
    rolling.delete(topicId)
  }
}

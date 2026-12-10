import { aiApi, type AiCompleteOnceRequest } from '@/infrastructure/api/service-api/AIApi'
import { getAllMemories } from '@/infrastructure/api/aiMemoryApi'
import { selectRelevantMemories } from '@/agent/orchestrator/delegation'
import { useTodoStore } from '../../todo/store/todoStore'
import { useIslandTopicStore, type IslandTopic } from './islandTopicStore'
import { stripIslandToolCalls } from './islandEmotion'

function recentStart(messages: { role: string }[]) {
  const starts = messages.flatMap((m, i) => m.role === 'user' ? [i] : [])
  return starts.at(-4) ?? starts[0] ?? messages.length
}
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
  const messages = (topic?.messages ?? [])
    .filter(message => message.kind === 'chat' && message.source !== '系统' && message.text.trim())
    .flatMap(({ role, text }) => {
      const content = truncate(role === 'assistant' ? stripIslandToolCalls(text) : text, 2000)
      return role === 'system' || !content ? [] : [{ role, content }]
    })
  return messages.slice(recentStart(messages))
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
export async function buildLongTermMemoryPrompt(topicId?: string, query = ''): Promise<string | undefined> {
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
    const picked = selectRelevantMemories(enabled, query || haystack, false).slice(0, 3)
    if (!picked.length) return undefined
    return [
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
  '将较早对话压缩成可单独检索的事实，每行一条。保留用户明确说过的偏好、约定、改口、时间与适用范围。',
  '区分用户陈述与助手建议。合并重复事实，用更新的明确说法替代旧说法。不要编造。',
].join('\n')

export function relevantSummary(summary: string | undefined, query: string) {
  const terms = new Set(query.toLowerCase().match(/[a-z0-9]{2,}/g) ?? [])
  for (const match of query.matchAll(/(?=([\u3400-\u9fff]{2}))/g)) terms.add(match[1])
  return (summary ?? '').split(/\n| \/ /).map(line => ({
    line, score: [...terms].filter(term => line.toLowerCase().includes(term)).length,
  })).filter(item => item.score > 0).sort((a, b) => b.score - a.score)
    .slice(0, 3).map(item => item.line).join('\n')
}

/** 超出最近四轮的对话异步进入滚动摘要。 */
export async function rollTopicSummary(topicId: string, modelId = 'primary'): Promise<void> {
  if (rolling.has(topicId)) return
  const topic = useIslandTopicStore.getState().getTopic(topicId)
  if (!topic) return
  const chat = topic.messages.filter(m => m.kind === 'chat' && m.source !== '系统' && m.role !== 'system' && m.text.trim())
  const earlier = chat.slice(0, recentStart(chat))
    .map(m => ({ ...m, text: m.role === 'assistant' ? stripIslandToolCalls(m.text) : m.text }))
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
      '较早对话（区分用户亲口陈述和助手建议，保留改口及有效期）：',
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

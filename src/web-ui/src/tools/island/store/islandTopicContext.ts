import { aiApi, type AiCompleteOnceRequest } from '@/infrastructure/api/service-api/AIApi'
import { useTodoStore } from '../../todo/store/todoStore'
import { useIslandTopicStore, type IslandTopic } from './islandTopicStore'
import { stripIslandToolCalls } from './islandEmotion'
import { collapseRepeats, isEchoReply, isIslandMemoryWithheld, memoryEpoch, relevantSummary, usableHistoryLine } from './islandMemory'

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

export function islandTimeline(topic: IslandTopic, query = '') {
  const term = query.trim().toLowerCase()
  return topic.messages
    .filter(m => !term || m.text.toLowerCase().includes(term) || m.attachments?.some(label => label.toLowerCase().includes(term)))
    .map(message => ({ topicId: topic.id, message }))
    .sort((a, b) => a.message.at - b.message.at)
}

/**
 * 只保留成对的有效对话轮次。
 *
 * 动作类指令（如「打开计算器」）没有聊天回复，直接把用户那句留在历史里会变成一条
 * 悬空的请求，4B 下一轮会去补答它（实测问「cargo clippy 怎么用」回出「已为你打开
 * 计算器」）。只保留紧接着已有聊天/追问回复的用户消息——追问（clarify）是正常对话
 * 轮次，后续回答（「明天从北京到上海」）要靠它才能理解，不能一起丢掉。
 */
export function chatTurns(messages: IslandTopic['messages']) {
  const chat = messages
    .filter(m => (m.kind === 'chat' || m.kind === 'clarify') && m.role !== 'system' && m.source !== '系统'
      && !m.taskId && !m.sessionId && m.text.trim() && usableHistoryLine(m.text))
    .sort((a, b) => a.at - b.at)
  return chat.filter((message, index) => message.role !== 'user' || chat[index + 1]?.role === 'assistant')
}

export function buildConversationHistory(topic?: IslandTopic): NonNullable<AiCompleteOnceRequest['history']> {
  const messages = chatTurns(topic?.messages ?? [])
    .flatMap(({ role, text }) => {
      const content = truncate(role === 'assistant' ? stripIslandToolCalls(text) : text, 2000)
      return role === 'system' || !content ? [] : [{ role, content }]
    })
  return messages.slice(recentStart(messages))
}

/** 普通回答的背景资料。会话消息通过独立的 role 字段传给模型。 */
export function buildTopicPrompt(topicId?: string, query = '继续'): string | undefined {
  const topic = useIslandTopicStore.getState().getTopic(topicId)
  if (!topic) return undefined
  const tasks = linkedTaskTitles(topic)
  const lines: string[] = usableHistoryLine(topic.title) ? [`当前话题：${topic.title}`] : []
  const summary = relevantSummary(topic.summary, query)
  if (summary) lines.push(`话题摘要：${truncate(summary, 600)}`)
  if (topic.decisions.length) lines.push(`已决定：${topic.decisions.join('；')}`)
  if (tasks.length) lines.push(`关联任务：${tasks.join('；')}`)
  return lines.join('\n')
}

function fallbackSummary(topic: IslandTopic, earlier: IslandTopic['messages']) {
  const tasks = linkedTaskTitles(topic)
  const digest = earlier
    .slice(-8)
    .map(message => `${roleLabel(message.role)}：${truncate(message.text, 80)}`)
    .join(' / ')
  return [
    usableHistoryLine(topic.title) ? `目标：${topic.title}` : '',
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

export { relevantSummary } from './islandMemory'

/** 超出最近四轮的对话异步进入滚动摘要。 */
export async function rollTopicSummary(topicId: string, modelId = 'fast'): Promise<void> {
  if (rolling.has(topicId) || isIslandMemoryWithheld()) return
  const revision = memoryEpoch()
  const topic = useIslandTopicStore.getState().getTopic(topicId)
  if (!topic) return
  const chat = topic.messages.filter(m => m.kind === 'chat' && m.source !== '系统' && m.role !== 'system'
    && m.text.trim() && usableHistoryLine(m.text))
  const earlier = chat.slice(0, recentStart(chat))
    .map(m => ({ ...m, text: m.role === 'assistant' ? stripIslandToolCalls(m.text) : m.text }))
  if (!earlier.length) return
  rolling.add(topicId)
  try {
    // 助手复读上一句用户原话的行不进摘要，复读文本压掉重复段，避免摘要跟着学坏。
    const transcript = earlier
      .slice(-TRANSCRIPT_LIMIT)
      .reduce<string[]>((lines, message, index, list) => {
        const previousUser = list.slice(0, index).reverse().find(item => item.role === 'user')
        const text = message.role === 'assistant' ? collapseRepeats(message.text) : message.text
        if (message.role === 'assistant' && previousUser && isEchoReply(previousUser.text, text)) return lines
        lines.push(`${roleLabel(message.role)}：${truncate(text)}`)
        return lines
      }, [])
      .join('\n')
    const tasks = linkedTaskTitles(topic)
    const userPrompt = [
      `话题标题：${usableHistoryLine(topic.title) ? topic.title : '无'}`,
      `已有摘要：${collapseRepeats(topic.summary).split(/\n| \/ /).filter(usableHistoryLine).join('\n') || '无'}`,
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
    const text = response.text.trim()
    // 复读退化（同一字连发几十次）直接丢弃，改用确定性摘要，避免污染后续上下文。
    const summary = !text || /(.)\1{19,}/u.test(text) ? fallbackSummary(topic, earlier) : collapseRepeats(text)
    // 异步返回时话题可能已被删除，只更新仍存在的话题。
    if (revision === memoryEpoch() && useIslandTopicStore.getState().getTopic(topicId)) {
      useIslandTopicStore.getState().updateSummary(topicId, summary)
    }
  } catch {
    if (revision === memoryEpoch() && useIslandTopicStore.getState().getTopic(topicId)) {
      useIslandTopicStore.getState().updateSummary(topicId, fallbackSummary(topic, earlier))
    }
  } finally {
    rolling.delete(topicId)
  }
}

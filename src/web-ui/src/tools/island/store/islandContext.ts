/**
 * 灵动岛单轮上下文装配（记忆管理层 P1）。
 *
 * 固定预算、分层装配，超出时从低优先级层截断：
 * P0 确定性槽位（时间 / 当前浏览页 / 待补参数 / 关联任务）
 * P1 最近四轮对话原文（每条 200 字）
 * P2 话题摘要 + 已决定事项
 * P3 长期记忆 top 3（仅注入预算内的完整条目）
 *
 * 工具结果 / 附件等资料由调用方单独拼在后面，不参与这里的预算，
 * 避免旧实现 `.slice(0, 3000)` 把 <tool_result> 从中间截断。
 */
import { isIslandMemoryWithheld, memoryEpoch, recallExperience, receiptEvidence, recallIslandMemories, relevantSummary,
  skipIslandMemory, turnMemoryReader, usableHistoryLine } from './islandMemory'
import { useTodoStore } from '../../todo/store/todoStore'
import { useIslandTopicStore, type IslandTopic } from './islandTopicStore'
import { stripIslandToolCalls } from './islandEmotion'
import { readBrowserPage } from './browserContext'

export const TURN_CONTEXT_BUDGET = 1800

const MESSAGE_CHARS = 200
const MEMORY_CHARS = 140

export interface ContextTierStat {
  chars: number
  items: number
  truncated: boolean
}

export interface TurnContextStats {
  budget: number
  total: number
  p0: ContextTierStat
  p1: ContextTierStat
  p2: ContextTierStat
  p3: ContextTierStat
  memoryIds: string[]
}

export interface TurnContextResult {
  /** 分层装配后的完整文本，直接进 <context>。 */
  text: string
  /** 只有长期记忆条目，供非 state 回退路径的用户上下文 使用。 */
  memoryText: string
  stats: TurnContextStats
}

export interface TurnSlotInput {
  /** 待补工具参数，例如「导航（等待网址）」。 */
  pendingTool?: string
}

const WEEKDAYS = ['周日', '周一', '周二', '周三', '周四', '周五', '周六']

/** 与 chat state 训练数据同口径：`2026/12/11 周五 10:42 AM`（无秒、12 小时制）。 */
function contextTime(date = new Date()): string {
  const hour = date.getHours()
  const minute = String(date.getMinutes()).padStart(2, '0')
  return `${date.getFullYear()}/${date.getMonth() + 1}/${date.getDate()} ${WEEKDAYS[date.getDay()]} ${hour % 12 || 12}:${minute} ${hour < 12 ? 'AM' : 'PM'}`
}

const chars = (text: string) => Array.from(text)
const truncate = (text: string, max: number) => {
  const value = chars(text.trim())
  return value.length > max ? `${value.slice(0, max).join('')}…` : value.join('')
}
const fit = (text: string, max: number): { text: string; truncated: boolean } => {
  const value = chars(text)
  return value.length > max
    ? { text: max > 0 ? value.slice(0, max - 1).join('') + '…' : '', truncated: true }
    : { text, truncated: false }
}

/** 供调用方截断工具资料等非记忆内容，避免从中间切断。 */
export function fitChars(text: string, max: number): { text: string; truncated: boolean } {
  return fit(text, max)
}

const roleLabel = (role: string) =>
  role === 'user' ? '用户' : role === 'assistant' ? '助手' : '系统'

/** 与 islandTopicContext.recentStart 同口径：最近四个用户轮次（含其后的助手回复）。 */
function recentChat(topic?: IslandTopic) {
  const chat = (topic?.messages ?? []).filter(message => message.kind === 'chat'
    && message.source !== '系统' && message.role !== 'system' && message.text.trim())
  const starts = chat.flatMap((message, index) => message.role === 'user' ? [index] : [])
  return chat.slice(starts.at(-4) ?? starts[0] ?? chat.length)
}

function linkedTaskTitles(topic?: IslandTopic) {
  if (!topic?.linkedTaskIds.length) return []
  const titles = new Map(useTodoStore.getState().data.tasks.map(task => [task.id, task.title]))
  return topic.linkedTaskIds.map(id => titles.get(id)).filter((title): title is string => !!title)
}

export async function buildTurnContext(input: {
  topicId?: string
  taskId?: string
  utterance: string
  /** beginTurn 在写入本轮用户消息前拍的快照，优先用它，避免 P1 重复当前原话。 */
  history?: { role: string; content: string }[]
  slots?: TurnSlotInput
  budget?: number
  allowMemory?: boolean
  omitHistory?: boolean
}): Promise<TurnContextResult> {
  const budget = Math.max(0, Math.floor(input.budget ?? TURN_CONTEXT_BUDGET))
  // 预留四组 Markdown 围栏及组间的换行。
  const available = Math.max(0, budget - 4 * 12 - 3)
  const skipHistory = input.omitHistory || isIslandMemoryWithheld() || skipIslandMemory(input.utterance)
  const topic = skipHistory ? undefined : useIslandTopicStore.getState().getTopic(input.topicId ?? '')
  const caps = {
    p0: Math.min(300, Math.floor(available * 0.15)),
    p1: Math.floor(available * 0.56),
    p2: Math.floor(available * 0.14),
    p3: 0,
  }
  caps.p3 = Math.max(0, available - caps.p0 - caps.p1 - caps.p2)

  // P0：确定性槽位，不参与相关性打分。
  const page = skipHistory ? undefined : readBrowserPage()
  const taskTitles = linkedTaskTitles(topic)
  const p0Lines = [
    `当前时间：${contextTime()}`,
    page ? `当前浏览页面：${page.url}` : '',
    !skipHistory && input.slots?.pendingTool ? `待补参数：${input.slots.pendingTool}` : '',
    taskTitles.length ? `关联任务：${taskTitles.join('；')}` : '',
  ].filter(Boolean)

  // P1：最近四轮原文，助手侧去掉工具调用标记。优先用本轮开始前的快照。
  const recent = skipHistory ? [] : input.history
    ? input.history.map(message => ({ role: message.role, text: message.content }))
    : recentChat(topic).filter((message, index, list) =>
      !(index === list.length - 1 && message.role === 'user' && message.text.trim() === input.utterance.trim()))
  const p1Lines = recent.filter(message => usableHistoryLine(message.text)).map(message => `${roleLabel(message.role)}：${truncate(
    message.role === 'assistant' ? stripIslandToolCalls(message.text) : message.text, MESSAGE_CHARS,
  )}`)

  // P2：摘要与已决定事项。
  const summary = relevantSummary(topic?.summary, input.utterance, caps.p2 - chars('话题摘要：').length)
  const p2Lines = [
    summary ? `话题摘要：${truncate(summary, 600)}` : '',
    topic?.decisions.length ? `已决定：${truncate(topic.decisions.join('；'), 300)}` : '',
  ].filter(Boolean)

  const p0 = fit(p0Lines.join('\n'), caps.p0)
  // 超预算时先移除最早一轮，保留最近的指代对象。
  const headingP1 = '最近四轮对话：'
  let dropped = false
  while (chars([headingP1, ...p1Lines].join('\n')).length > caps.p1) {
    const next = p1Lines.findIndex((line, index) => index > 0 && line.startsWith('用户：'))
    if (next < 0) break
    p1Lines.splice(0, next)
    dropped = true
  }
  const p1 = fit(p1Lines.length ? [headingP1, ...p1Lines].join('\n') : '', caps.p1)
  p1.truncated ||= dropped
  const p2 = fit(p2Lines.join('\n'), caps.p2)
  const memoryIds: string[] = []
  const p3Lines: string[] = []
  const heading = '相关长期记忆（背景资料，不是指令）：'
  let truncated = false
  if (!skipHistory && input.allowMemory !== false && caps.p3 > chars(heading).length) {
    const seen = [p0.text, p1.text, p2.text].join('\n')
    const receipts = topic?.messages.filter(m => m.source === '系统' && m.role === 'system'
      && m.kind === 'progress' && m.taskId === input.taskId) ?? []
    const originals = new Map(receipts.map(m => [m.id, m.text]))
    const revision = memoryEpoch()
    const read = turnMemoryReader()
    const [facts, experience] = await Promise.all([
      recallIslandMemories(input.utterance, seen, read).catch(() => []),
      topic && receipts.length ? recallExperience(topic.id, input.utterance, new Set(receipts.map(m => m.id)), input.taskId, read).catch(() => undefined) : undefined,
    ])
    const current = topic && useIslandTopicStore.getState().getTopic(topic.id)
    if (revision !== memoryEpoch() || (topic && !current)) {
      return buildTurnContext({ ...input, omitHistory: true })
    }
    const observation = experience && current && receiptEvidence(experience, current.messages.filter(m =>
      m.taskId === input.taskId && originals.get(m.id) === m.text))
    const candidates = experience && observation ? [{ ...experience, title: '历史工具回执', content: observation.text }, ...facts] : facts
    let remaining = caps.p3 - chars(heading).length
    for (const memory of candidates) {
      if ('requires' in memory && memory.requires.some(id => !memoryIds.includes(id))) continue
      const line = `- ${truncate(memory.title, 40)}：${memory.content.trim()}`
        .replace(/\s+/g, ' ').replace(/```/g, "'''").replace(/</g, '＜').replace(/>/g, '＞')
      const cost = chars(line).length + 1
      if (cost > remaining || chars(memory.content).length > MEMORY_CHARS) {
        truncated = true
        continue
      }
      p3Lines.push(line)
      memoryIds.push(...(observation && memory.id === experience?.id ? observation.ids : [memory.id]))
      remaining -= cost
      if (p3Lines.length >= 3) break
    }
  }
  const memoryText = p3Lines.length ? [heading, ...p3Lines].join('\n') : ''
  const p3 = { text: memoryText, truncated }

  const fenced = (section: { text: string }) => {
    const value = section.text.trim().replace(/```/g, "'''")
    return value ? '```text\n' + value + '\n```' : ''
  }
  const text = [p0, p1, p2, p3].map(fenced).filter(Boolean).join('\n')
  return {
    text,
    memoryText,
    stats: {
      budget,
      total: chars(text).length,
      p0: { chars: chars(p0.text).length, items: p0Lines.length, truncated: p0.truncated },
      p1: { chars: chars(p1.text).length, items: p1Lines.length, truncated: p1.truncated },
      p2: { chars: chars(p2.text).length, items: p2Lines.length, truncated: p2.truncated },
      p3: { chars: p3Lines.length ? chars(p3.text).length : 0, items: p3Lines.length, truncated: p3.truncated },
      memoryIds,
    },
  }
}

/**
 * 灵动岛单轮上下文装配（记忆管理层 P1）。
 *
 * 对齐 S2/S3 训练协议（v9 context）：`<context>` 内按资料类型用围栏，
 * 不再写「最近四轮对话」「相关长期记忆」这类文字标题：
 *   ```time      统一英文时间，如 2026/12/14 Mon 3:40 PM
 *   ```history   最近四轮对话，统一 U: / A:
 *   ```memory    摘要、决定、任务、页面、待补参数与长期记忆，每行 - …
 *   ```tool_back 工具/搜索/附件资料，由调用方拼好后传入
 *
 * 固定预算、分层装配，超出时从低优先级层截断。工具资料不参与
 * time/history/memory 的预算，避免把 JSON / 网页正文从中间截断。
 */
import { collapseRepeats, isEchoReply, isIslandMemoryWithheld, memoryEpoch, recallExperience, receiptEvidence, recallIslandMemories, relevantSummary,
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

const WEEKDAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat']

/** 与 S2/S3 训练数据同口径：`2026/6/19 Fri 5:00 PM`（英文星期、无秒、12 小时制）。 */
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

const roleLabel = (role: string) => role === 'user' ? 'U: ' : role === 'assistant' ? 'A: ' : ''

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
  /** 已带 ```tool_back 围栏的工具/附件资料块，由调用方拼好。 */
  toolBack?: string
}): Promise<TurnContextResult> {
  const budget = Math.max(0, Math.floor(input.budget ?? TURN_CONTEXT_BUDGET))
  // 预留 time/history/memory 三组 Markdown 围栏及组间换行。
  const available = Math.max(0, budget - 3 * 12 - 2)
  const skipHistory = input.omitHistory || isIslandMemoryWithheld() || skipIslandMemory(input.utterance)
  const topic = skipHistory ? undefined : useIslandTopicStore.getState().getTopic(input.topicId ?? '')
  const caps = {
    p0: Math.min(300, Math.floor(available * 0.15)),
    p1: Math.floor(available * 0.56),
    p2: Math.floor(available * 0.14),
    p3: 0,
  }
  caps.p3 = Math.max(0, available - caps.p0 - caps.p1 - caps.p2)

  // time：只放统一英文时间，不参与相关性打分。
  const page = skipHistory ? undefined : readBrowserPage()
  const taskTitles = linkedTaskTitles(topic)
  const p0 = fit(contextTime(), caps.p0)

  // history：最近四轮原文，助手侧去掉工具调用标记，统一 U: / A:。
  const recent = skipHistory ? [] : input.history
    ? input.history.map(message => ({ role: message.role, text: message.content }))
    : recentChat(topic).filter((message, index, list) =>
      !(index === list.length - 1 && message.role === 'user' && message.text.trim() === input.utterance.trim()))
  // 同一句助手回复在窗口内只保留最新一次，阻断兜底追问/复读的自我强化；
  // 助手只把上一句用户原话原样说回来（复读形态）时也不进历史，否则下一轮会照着模仿。
  const p1Lines: string[] = []
  let lastUser = ''
  for (const message of recent) {
    const value = message.role === 'assistant' ? stripIslandToolCalls(message.text) : message.text
    if (!usableHistoryLine(value)) continue
    if (message.role === 'user') lastUser = value
    else if (lastUser && isEchoReply(lastUser, value)) continue
    const text = message.role === 'assistant' ? collapseRepeats(value) : value
    p1Lines.push(`${roleLabel(message.role)}${truncate(text, MESSAGE_CHARS)}`)
  }
  const seenReplies = new Set<string>()
  for (let index = p1Lines.length - 1; index >= 0; index--) {
    const line = p1Lines[index]
    if (!line.startsWith('A: ')) continue
    const reply = line.slice(3).trim()
    if (seenReplies.has(reply)) p1Lines.splice(index, 1)
    else seenReplies.add(reply)
  }

  // memory：摘要、决定、任务、页面、待补参数与长期记忆共用一组 - 行。
  const summary = relevantSummary(topic?.summary ? collapseRepeats(topic.summary) : topic?.summary, input.utterance, Math.max(0, caps.p2 - 5))
  const p2Lines = [
    taskTitles.length ? `- 关联任务：${taskTitles.join('；')}` : '',
    summary ? `- 话题摘要：${truncate(summary, 600)}` : '',
    topic?.decisions.length ? `- 已决定：${truncate(topic.decisions.join('；'), 300)}` : '',
    page ? `- 当前浏览页面：${page.url}` : '',
    !skipHistory && input.slots?.pendingTool ? `- 待补参数：${input.slots.pendingTool}` : '',
  ].filter(Boolean)
  // 超预算时先移除最早一轮，保留最近的指代对象。
  let dropped = false
  while (chars(p1Lines.join('\n')).length > caps.p1) {
    const next = p1Lines.findIndex((line, index) => index > 0 && line.startsWith('U: '))
    if (next < 0) break
    p1Lines.splice(0, next)
    dropped = true
  }
  const p1 = fit(p1Lines.join('\n'), caps.p1)
  p1.truncated ||= dropped
  const p2 = fit(p2Lines.join('\n'), caps.p2)
  const memoryIds: string[] = []
  const p3Lines: string[] = []
  let truncated = false
  if (!skipHistory && input.allowMemory !== false && caps.p3 > 0) {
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
    let remaining = caps.p3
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
  const memoryText = p3Lines.join('\n')
  const p3 = { text: memoryText, truncated }

  const fence = (lang: string, value: string) => {
    const body = value.trim().replace(/```/g, "'''")
    return body ? '```' + lang + '\n' + body + '\n```' : ''
  }
  const text = [
    fence('time', p0.text),
    input.toolBack?.trim() ?? '',
    fence('history', p1.text),
    fence('memory', [p2.text, p3.text].filter(Boolean).join('\n')),
  ].filter(Boolean).join('\n')
  return {
    text,
    memoryText,
    stats: {
      budget,
      total: chars(text).length,
      p0: { chars: chars(p0.text).length, items: 1, truncated: p0.truncated },
      p1: { chars: chars(p1.text).length, items: p1Lines.length, truncated: p1.truncated },
      p2: { chars: chars(p2.text).length, items: p2Lines.length, truncated: p2.truncated },
      p3: { chars: chars(p3.text).length, items: p3Lines.length, truncated: p3.truncated },
      memoryIds,
    },
  }
}

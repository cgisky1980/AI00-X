import type { IslandTopic } from './islandTopicStore'
import { clearContextLog } from './islandContextLog'
import { eligibleMemory } from '../../../infrastructure/api/memoryPolicy'
import { addMemory, deleteMemory, embedMemoryQuery, getAllMemories, updateMemory, type AIMemory } from '@/infrastructure/api/aiMemoryApi'

const normalize = (s: string) => s.normalize('NFKC').trim().toLowerCase()
const prefix = /^(?:请帮我|帮我|请|你)?(?:记住|记一下|记下来|记着)[，,：:\s]*/
const generic = new Set(['以后', '今后', '默认', '记住', '帮我', '我的', '一下', '请用', '使用', '这个', '那个', '怎么', '什么', '可以', '今天', '之前', '不要', '需要', '喜欢', '灵动', '动岛', '偏好'])

// 只合并整句无条件的偏好。带项目、时间或其他条件的原话独立保留。
function preferenceSlot(text: string) {
  const value = text.trim().replace(prefix, '').replace(/^(?:以后|今后|往后)[，,\s]*/, '')
    .replace(/^(?:请|你)?(?:默认)?/, '').replace(/[。！!]+$/, '')
  if (/^(?:叫我|称呼我)[\p{L}\d_-]{1,16}$/u.test(value)) return '称呼'
  if (/^用(?:中文|汉语|英文|英语|日文|日语)(?:回答|回复|交流)(?:我)?$/.test(value)) return '回答语言'
}

const owned = (m: AIMemory) => m.type === 'user_habit' && m.tags.includes('island')
  && (m.scope ?? 'user') === 'user' && (m.kind ?? 'fact') === 'fact'
const freshness = (updatedAt?: string) => {
  const timestamp = updatedAt ? Date.parse(updatedAt) : NaN
  if (!Number.isFinite(timestamp)) return 0
  const ageDays = Math.max(0, (Date.now() - timestamp) / 86_400_000)
  return Math.max(0, 1 - ageDays / 180)
}

let pendingWrite = Promise.resolve()
let withheldForSession = false
let epoch = 0
export const memoryEpoch = () => epoch

/** 会话级 Withhold。只存在内存中，重启或显式恢复后失效。 */
export function setIslandMemoryWithheld(withheld: boolean) {
  withheldForSession = withheld
  epoch++
}

export function isIslandMemoryWithheld() {
  return withheldForSession
}

/** 仅删除明确归属于灵动岛的偏好卡，避免误删用户在设置中维护的记忆。 */
export async function planIslandForget() {
  await pendingWrite
  return (await getAllMemories()).filter(owned).map(({ id, updated_at }) => ({ id, updated_at }))
}

export async function forgetIslandMemories(plan: Awaited<ReturnType<typeof planIslandForget>>) {
  setIslandMemoryWithheld(true)
  clearContextLog()
  const current = await planIslandForget()
  const matches = current.filter(m => plan.some(p => p.id === m.id && p.updated_at === m.updated_at))
  if (matches.length !== plan.length) throw new Error('偏好已变化，请重新确认')
  const results = await Promise.all(matches.map(memory => deleteMemory(memory.id)))
  return results.filter(Boolean).length
}

export function memoryCommand(text: string) {
  const value = normalize(text).replace(/[。!]+$/, '').trim()
  if (/^(?:请)?(?:忘掉|忘记|删除)(?:我的|我在)?(?:灵动岛)?(?:保存的)?(?:全部|所有)?(?:长期)?(?:记忆|偏好)$/.test(value)) return 'forget'
  if (/^(?:请)?(?:恢复|重新)(?:使用|读取|参考)(?:我的)?(?:长期)?(?:记忆|偏好)$/.test(value)) return 'resume'
  if (/^(?:请)?(?:暂时|先|本次对话)?(?:不要|别|不用|禁止|暂停)(?:再)?(?:使用|参考|读取|调用|用)?(?:我的|之前的|历史|长期|已有|过去的)*(?:记忆|偏好)$/.test(value)) return 'pause'
  if (/^(?:开启|进入)?(?:无痕模式|临时对话)$/.test(value)) return 'private'
  if (/^(?:退出|关闭)(?:无痕模式|临时对话)$/.test(value)) return 'exit'
  if (/^(?:无痕(?:提问|模式)?|临时对话|(?:本次|这次)?(?:请)?(?:不要|别|不用)记(?:住|录|下)?)[,:\s]/.test(value) || skipIslandMemory(text)) return 'once'
}

export const sensitiveMemory = (text: string) => /密码|验证码|私钥|助记词|银行卡号|身份证号|api[_ -]?key|access[_ -]?token|bearer\s+\S+|sk-[\w-]{16,}/i.test(text)

export function saveIslandPreference(text: string) {
  const revision = epoch
  const write = pendingWrite.then(() => {
    if (revision !== epoch || withheldForSession || sensitiveMemory(text)) throw new Error('禁止保存此偏好')
    return persistPreference(text)
  })
  pendingWrite = write.catch(() => {})
  return write
}

async function persistPreference(text: string) {
  const content = text.trim()
  if (!content.replace(prefix, '').trim()) throw new Error('Empty preference')
  const slot = preferenceSlot(content)
  const existing = (await getAllMemories()).filter(m => eligibleMemory(m) && owned(m))
  const same = existing.filter(m => slot ? preferenceSlot(m.content) === slot : m.content.trim() === content)
  if (same.length > 1 && slot) throw new Error('Ambiguous preference')
  const previous = same[0]
  if (previous?.content.trim() === content) return
  const title = slot ? `灵动岛偏好·${slot}` : '灵动岛偏好'
  if (previous) {
    const ok = await updateMemory({ ...previous, title, content })
    if (!ok) throw new Error('Preference no longer exists')
  } else {
    await addMemory({ title, content, type: 'user_habit', importance: 3, tags: ['island'], kind: 'fact', scope: 'user' })
  }
}

export interface ToolReceipt {
  verified?: boolean
  evidence?: string
  error?: string
  taskId?: string
}

/** Keep the observation in the topic. The card contains only status and references. */
export async function retainExperience(topicId: string, messageId: string, receipt: ToolReceipt) {
  if (withheldForSession || receipt.verified == null) return
  const status = receipt.verified ? '已验证' : '失败'
  await addMemory({
    title: '工具回执', content: status, kind: 'experience', scope: 'episode', type: 'other',
    importance: 2, confidence: receipt.verified ? 1 : 0.8, tags: ['island-receipt'],
    evidence: ['topic:' + topicId, 'message:' + messageId, ...(receipt.taskId ? ['task:' + receipt.taskId] : [])],
  })
}

export const previousReceiptQuery = (query: string) =>
  /^(?:请问|帮我看一下|回顾一下)?上(?:一|个|一个)(?:话题|对话)(?:的)?(?:做到哪(?:里)?了|进度(?:如何|怎么样)?|结果(?:如何|是什么)?|完成了吗|失败在哪(?:里)?|为什么失败|报错是什么)[？?。！!]*$/.test(query.trim())

/** Only disclose the referenced observation. Do not import the other topic's history. */
export async function previousReceipt(query: string, previous: IslandTopic | undefined,
  current: IslandTopic | undefined, stillCurrent: () => boolean) {
  const missing = '没有可用的上一话题回执。'
  if (!previousReceiptQuery(query) || withheldForSession || !previous || !current
    || previous.id === current.id || !stillCurrent()) return missing
  const taskId = previous.linkedTaskIds[0]
  if (previous.linkedSessionIds.length > 1 || current.linkedSessionIds.length > 1
    || previous.linkedSessionIds[0] !== current.linkedSessionIds[0]) return '会话范围不同或不明确，请切回原话题查看。'
  if (previous.linkedTaskIds.length > 1 || current.linkedTaskIds.length > 1
    || taskId !== current.linkedTaskIds[0]) return '任务范围不同或不明确，请切回原话题查看。'
  const receipts = previous.messages.filter(m => m.source === '系统' && m.role === 'system'
    && m.kind === 'progress' && m.taskId === taskId)
  if (!receipts.length) return missing
  const revision = epoch
  const hit = await recallExperience(previous.id, query, new Set(receipts.map(m => m.id)), taskId)
  if (!hit || revision !== epoch || !stillCurrent()) return missing
  const event = receipts.find(m => hit.evidence?.includes('message:' + m.id))
  if (!event || sensitiveMemory(event.text)) return missing
  return '上一话题 · ' + new Date(event.at).toLocaleString() + ' · ' + Array.from(event.text).slice(0, 140).join('')
}

export async function recallExperience(topicId: string, query: string, messageIds: Set<string>, taskId?: string) {
  if (withheldForSession || skipIslandMemory(query) || !/刚才|上次|之前|继续|做到哪|失败|报错|进度|结果|完成了吗/.test(query)) return
  const revision = epoch
  const cards = await getAllMemories()
  if (revision !== epoch) return
  const failure = /失败|报错/.test(query)
  const now = Date.now()
  return cards.filter(m => m.kind === 'experience' && m.scope === 'episode' && m.enabled
    && m.source === 'tool_observation' && m.tags.includes('island-receipt')
    && (m.confidence ?? 0) > 0 && (m.valid_until == null || Date.parse(m.valid_until) > now)
    && (m.valid_from == null || Date.parse(m.valid_from) <= now)
    && m.evidence?.includes('topic:' + topicId)
    && (!taskId || m.evidence.includes('task:' + taskId))
    && m.evidence.some(ref => ref.startsWith('message:') && messageIds.has(ref.slice(8)))
    && (m.content === '失败' || (!failure && m.content === '已验证')))
    .sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at))[0]
}

function terms(text: string) {
  const result = new Set<string>()
  for (const token of normalize(text).match(/\p{Script=Han}+|[\p{Script=Latin}\d_]+/gu) ?? []) {
    if (token.length < 2) continue
    if (!/\p{Script=Han}/u.test(token)) result.add(token)
    else {
      const letters = Array.from(token)
      for (let i = 1; i < letters.length; i++) {
        const pair = letters[i - 1] + letters[i]
        if (!generic.has(pair)) result.add(pair)
      }
    }
  }
  return result
}

export function skipIslandMemory(query: string) {
  return /(?:别|不要|不用|不许|禁止|暂不|不)(?:再)?(?:使用|参考|读取|调用|用)?(?:我的|之前的|历史|长期|已有|过去的)*(?:记忆|偏好)/.test(normalize(query))
}

async function similarities(query: string) {
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    const scores = await Promise.race([
      embedMemoryQuery(query),
      new Promise<[]>(resolve => { timer = setTimeout(() => resolve([]), 95) }),
    ])
    return new Map(scores.filter(([, , score]) => Number.isFinite(score) && Math.abs(score) <= 1.00001)
      .map(([id, version, score]) => [id, { version, score }]))
  } catch {
    return undefined
  } finally {
    clearTimeout(timer)
  }
}

export async function recallIslandMemories(query: string, seen: string) {
  const input = normalize(query)
  if (!input || withheldForSession || skipIslandMemory(input) || sensitiveMemory(input)) return []
  const keys = terms(input)
  // “截图保存在桌面”和“快照存在哪里”跨词边界都含“存在”，不能单凭它命中。
  const overlap = (s: string) => [...terms(s)].filter(t => t !== '存在' && keys.has(t)).length
  const revision = epoch
  const memories = (await getAllMemories()).filter(m => eligibleMemory(m))
  if (!memories.length || revision !== epoch) return []
  const scores = keys.size && !/^(你好|谢谢|好的|再见|继续|在吗)[！。？!?]*$/.test(input)
    ? await similarities(query) : undefined
  if (revision !== epoch) return []
  const used = new Set<string>()
  const semanticRows = memories.flatMap(m => {
    const hit = scores?.get(m.id)
    return hit && hit.version === m.updated_at ? [{ id: m.id, score: hit.score }] : []
  }).sort((a, b) => b.score - a.score)
  const [best, runnerUp] = semanticRows
  // Provisional threshold from the local Chinese paraphrase probe.
  const winner = best && best.score >= 0.52 && best.score - (runnerUp?.score ?? 0) >= 0.08
    ? best.id : undefined
  const background = normalize(seen)
  const slots = new Set<string>()
  return memories.sort((a, b) => (Date.parse(b.updated_at) || 0) - (Date.parse(a.updated_at) || 0))
    .filter(m => {
      const slot = owned(m) && preferenceSlot(m.content)
      if (slot && slots.has(slot)) return false
      if (slot) slots.add(slot)
      return eligibleMemory(m) && m.content.trim() && !background.includes(normalize(m.content))
    })
    .map(m => {
      const slot = owned(m) && preferenceSlot(m.content)
      const personal = slot === '称呼' && /叫我|称呼|我叫什么|我的名字|我的昵称/.test(input)
        || slot === '回答语言' && /语言|用什么话|怎么回复|用哪种话/.test(input)
      const title = m.title.startsWith('灵动岛偏好') ? '' : m.title
      const tags = m.tags.filter(t => t !== 'island').join(' ')
      const confidence = Math.max(0, Math.min(1, m.confidence ?? 1))
      const relevance = (personal ? 8 : 0) + 3 * overlap(tags) + 2 * overlap(title) + overlap(m.content.slice(0, 240))
      const hit = scores?.get(m.id)
      const semantic = hit && hit.version === m.updated_at ? hit.score : 0
      const score = relevance > 0 || winner === m.id
        ? relevance + confidence + freshness(m.updated_at) + Math.max(0, semantic) * 3 : 0
      return { m, score, reason: personal ? '偏好匹配' : relevance ? '关键词匹配' : '本地语义匹配' }
    })
    .filter(item => item.score > 0)
    .sort((a, b) => b.score - a.score || b.m.importance - a.m.importance || b.m.updated_at.localeCompare(a.m.updated_at))
    .map(item => ({ ...item.m, reason: item.reason }))
    .filter(m => {
      const key = normalize(m.content)
      if (used.has(key)) return false
      used.add(key)
      return true
    })
}

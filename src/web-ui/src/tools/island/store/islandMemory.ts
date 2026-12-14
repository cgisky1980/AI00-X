import { invoke } from '@tauri-apps/api/core'
import type { IslandTopic } from './islandTopicStore'
import { clearContextLog } from './islandContextLog'
import { eligibleMemory } from '../../../infrastructure/api/memoryPolicy'
import { addMemory, forgetPreferences, embedMemoryQuery, getAllMemories, updateMemory, type AIMemory } from '@/infrastructure/api/aiMemoryApi'

const normalize = (s: string) => s.normalize('NFKC').trim().toLowerCase()
const prefix = /^(?:请帮我|帮我|请|你)?(?:记住|记一下|记下来|记着)[，,：:\s]*/
const generic = new Set(['以后', '今后', '默认', '记住', '帮我', '我的', '一下', '请用', '使用', '这个', '那个', '怎么', '什么', '可以', '今天', '之前', '不要', '需要', '喜欢', '灵动', '动岛', '偏好'])

// Only explicit, bounded project labels qualify. Never infer a project from a similar vector.
function projectPreference(text: string) {
  const value = text.trim().replace(prefix, '').replace(/^(?:以后|今后|往后)[，,\s]*/, '')
  if (!value.includes('项目')) return
  const match = value.match(/^(?:仅限|仅在|在|针对)?(?:项目[「【“]?([\w.-]+(?![\w.-])|[\p{Script=Han}]{2,12}(?=[，,：:」】”])|[甲乙丙丁戊己庚辛壬癸])[」】”]?|([\w.-]+|[\p{Script=Han}]{1,12}?)项目)(?:里|中)?[，,：:\s]*(.+)$/u)
  if (!match) return
  const name = normalize(match[1] || match[2])
  if (/^(?:这个|当前|所有|每个|该|任何|本|我的|不同)$/.test(name)) return
  return { name, body: match[3] }
}

function matchesProject(name: string, query: string) {
  const compact = query.replace(/[「【“」】”\s]/g, '')
  const parts = compact.split('项目')
  return parts.slice(0, -1).some(part => part.endsWith(name)
    && !(/[\w.-]/.test(name[0]) && /[\w.-]$/.test(part.slice(0, -name.length))))
    || parts.slice(1).some(rest => rest.startsWith(name) && !/^[\w.-]/.test(rest.slice(name.length)))
}

function preferenceKey(text: string) {
  const project = projectPreference(text)
  const slot = preferenceSlot(project?.body ?? text)
  return project && slot ? project.name + '/' + slot : slot
}

// 只合并整句无条件的偏好。带项目、时间或其他条件的原话独立保留。
function preferenceSlot(text: string) {
  const value = text.trim().replace(prefix, '').replace(/^(?:以后|今后|往后)[，,\s]*/, '')
    .replace(/^(?:请|你)?(?:默认)?/, '').replace(/[。！!]+$/, '')
  if (/如果|仅限|除非|项目|临时|今天|明天|本周|时候|但是|或者|并且|的话|时请|然后/.test(value)) return
  if (/^(?:改叫我|叫我|称呼我|我的昵称(?:是|改为|改成))[\p{L}\d_-]{1,16}$/u.test(value)
    && !/不要|别再|而是|改成了|一下|帮忙|去做|可以吗|好吗/.test(value)) return '称呼'
  if (/^(?:改用|用)(?:中文|汉语|英文|英语|日文|日语)(?:回答|回复|交流)(?:我)?$/.test(value)) return '回答语言'
  const field = value.match(/^(?:我的)?(时区|常住城市|默认浏览器|浏览器|编辑器|默认编辑器|默认包管理器|包管理器|回答风格|回复语言|回答语言|周报格式|周报提交日)(?:是|改为|改成|设为|换成)([\p{L}\d_+./ -]{1,32})$/u)
  if (!field || !field[2].trim()) return
  return field[1].replace(/^默认/, '').replace('回复语言', '回答语言')
}

export function correctionNeedsConfirmation(text: string) {
  return /改叫我|改用|改为|改成|换成|设为/.test(text) && !!preferenceKey(text)
}

/** Closed vocabulary. Only suggest a preference, never infer consent to persist it. */
export function implicitPreference(text: string) {
  if (withheldForSession || sensitiveMemory(text) || skipIslandMemory(text)) return
  const value = text.trim().replace(/[。！!]+$/, '')
  const habit = value.match(/^我(?:一般|通常|一直|平时|习惯|更喜欢|喜欢)(?:都)?(?:使用|用)\s*(Edge|Chrome|Firefox|Safari|VS Code|Vim|Zed|pnpm|npm|yarn|bun)$/i)
  if (habit) {
    const tool = habit[1]
    const field = /^(?:pnpm|npm|yarn|bun)$/i.test(tool) ? '包管理器'
      : /^(?:Vim|Zed|VS Code)$/i.test(tool) ? '编辑器' : '浏览器'
    return '我的默认' + field + '是' + tool
  }
  const language = value.match(/^我(?:习惯|更喜欢|喜欢)(?:你)?用(中文|英文|日语|日文|英语|汉语)(?:交流|回答|回复)(?:我)?$/)
  if (language) return '用' + language[1] + '回答'
  if (/^(?:太长了[，,]\s*)?(?:以后|今后)(?:回答|回复)?(?:简单|简短|简洁)(?:一点|一些|点)$/.test(value))
    return '我的回答风格是简洁'
  if (/^(?:以后|今后)(?:回答|回复)(?:详细|具体)(?:一点|一些|点)$/.test(value))
    return '我的回答风格是详细'
}

const owned = (m: AIMemory) => m.type === 'user_habit' && m.tags.includes('island')
  && (m.scope ?? 'user') === 'user' && (m.kind ?? 'fact') === 'fact'

export function preferenceQuestion(text: string) {
  const query = normalize(text).replace(/^(?:请问|你还记得)/, '').replace(/[?!。]+$/, '')
  if (/^(?:我叫什么(?:名字)?|你(?:应该|该)?怎么称呼我|我的昵称是什么)(?:吗)?$/.test(query)) return '称呼'
  if (/^我(?:常住|住在?)哪个城市$/.test(query)) return '常住城市'
  return query.match(/^我的(时区|常住城市|默认浏览器|默认编辑器|默认包管理器|回答风格|回答语言|回复语言|周报格式|周报提交日)是(?:什么|哪个|哪天)(?:吗)?$/)?.[1]
    .replace(/^默认/, '').replace('回复语言', '回答语言')
}

function newestFirst(a: AIMemory, b: AIMemory) {
  return (Date.parse(b.updated_at) || 0) - (Date.parse(a.updated_at) || 0)
    || b.updated_at?.localeCompare(a.updated_at) || (b.confidence ?? 1) - (a.confidence ?? 1)
}

/** Exact questions bypass chat history, including summaries from older clients. */
export async function readPreference(slot: string) {
  const revision = epoch
  if (withheldForSession) return ''
  await pendingWrite
  if (revision !== epoch) return ''
  const card = (await getAllMemories()).filter(m => owned(m) && preferenceSlot(m.content) === slot).sort(newestFirst)[0]
  if (revision !== epoch) return ''
  return card && eligibleMemory(card) && !sensitiveMemory(card.content)
    ? '当前保存的偏好是「' + card.content.trim().replace(prefix, '') + '」。'
    : '没有可用的' + slot + '记录。'
}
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
export function invalidateIslandHistory() {
  epoch++
  clearContextLog()
}

/** 会话级 Withhold。只存在内存中，重启或显式恢复后失效。 */
export function setIslandMemoryWithheld(withheld: boolean) {
  withheldForSession = withheld
  epoch++
  if (withheld) return invoke<void>('island_images_cancel_pending').then(() => true, () => false)
  return invoke<void>('resume_memory_worker').then(() => true, () => false)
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
  void setIslandMemoryWithheld(true)
  clearContextLog()
  await pendingWrite
  return forgetPreferences(Object.fromEntries(plan.map(m => [m.id, m.updated_at])))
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
    return persistPreference(text, revision)
  })
  pendingWrite = write.catch(() => {})
  return write
}

async function persistPreference(text: string, revision: number) {
  const content = text.trim()
  if (!content.replace(prefix, '').trim()) throw new Error('Empty preference')
  const slot = preferenceKey(content)
  const existing = (await getAllMemories()).filter(m => eligibleMemory(m) && owned(m))
  if (epoch !== revision) throw new Error('偏好写入已取消')
  const same = existing.filter(m => slot ? preferenceKey(m.content) === slot : m.content.trim() === content)
  if (same.length > 1 && slot) throw new Error('Ambiguous preference')
  const previous = same[0]
  if (previous?.content.trim() === content) return
  const title = slot ? `灵动岛偏好·${slot}` : '灵动岛偏好'
  if (previous) {
    const ok = await updateMemory({ ...previous, title, content, updated_at: previous.updated_at })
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
  operation?: string
  procedure?: string
}

export async function browserOperation(ticketId: string, url: string, request: string) {
  const input = JSON.stringify([ticketId, url, request.trim()])
  const bytes = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(input))
  return Array.from(new Uint8Array(bytes), b => b.toString(16).padStart(2, '0')).join('')
}

/** Keep the observation in the topic. The card contains only status and references. */
export async function retainExperience(topicId: string, messageId: string, receipt: ToolReceipt) {
  if (withheldForSession || receipt.verified == null) return
  const status = receipt.verified ? '已验证' : '失败'
  await addMemory({
    title: '工具回执', content: status, kind: 'experience', scope: 'episode', type: 'other',
    importance: 2, confidence: receipt.verified ? 1 : 0.8, tags: ['island-receipt'],
    evidence: ['topic:' + topicId, 'message:' + messageId,
      ...(receipt.taskId ? ['task:' + receipt.taskId] : []),
      ...(receipt.procedure ? ['procedure:' + receipt.procedure] : []),
      ...(receipt.operation ? ['operation:' + receipt.operation] : [])],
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
  const event = receipts.find(m => m.id === hit.messageId)
  const summary = receiptSummary(hit, receipts)
  if (!event || !summary) return missing
  return '上一话题 · ' + new Date(event.at).toLocaleString() + ' · ' + summary
}

export async function recallExperience(topicId: string, query: string, messageIds: Set<string>, taskId?: string,
  read = getAllMemories) {
  if (withheldForSession || skipIslandMemory(query) || sensitiveMemory(query)
    || !/刚才|上次|之前|继续|做到哪|失败|报错|进度|结果|完成了吗|重试|成功过|经验|可靠|成功率/.test(query)) return
  const revision = epoch
  const cards = await read()
  if (revision !== epoch) return
  const now = Date.now()
  const events = new Map<string, AIMemory>()
  for (const m of cards) {
    if (m.kind !== 'experience' || m.scope !== 'episode' || !m.enabled || m.source !== 'tool_observation'
      || !m.tags.includes('island-receipt') || !((m.confidence ?? 0) > 0 && (m.confidence ?? 0) <= 1)
      || (m.valid_until != null && !(Date.parse(m.valid_until) > now))
      || (m.valid_from != null && !(Date.parse(m.valid_from) <= now))
      || !['失败', '已验证'].includes(m.content)) continue
    const refs = (prefix: string) => m.evidence?.filter(s => s.startsWith(prefix)).map(s => s.slice(prefix.length)) ?? []
    const topics = refs('topic:'), tasks = refs('task:'), messages = refs('message:')
    if (topics.length !== 1 || topics[0] !== topicId || tasks.length > 1 || tasks[0] !== taskId
      || messages.length !== 1 || !messageIds.has(messages[0])) continue
    events.set(messages[0], m)
  }
  // Topic append order is authoritative even if concurrent disk writes finish out of order.
  const ordered = [...messageIds].flatMap(messageId => {
    const card = events.get(messageId)
    if (!card) return []
    const operations = card.evidence?.filter(s => /^operation:[a-f0-9]{64}$/.test(s))
    const procedures = card.evidence?.filter(s => /^procedure:[a-f0-9]{64}$/.test(s))
    return [{ ...card, messageId, operation: operations?.length === 1 ? operations[0] : undefined,
      procedure: procedures?.length === 1 ? procedures[0] : undefined }]
  })
  const latest = ordered.at(-1)
  if (!latest) return
  const prior = latest.operation && latest.content === '已验证'
    ? ordered.slice(0, -1).reverse().find(m => m.operation === latest.operation) : undefined
  const failure = prior?.content === '失败' ? prior : undefined
  if (/失败|报错/.test(query) && latest.content !== '失败' && !failure) return
  // Recompute on demand. An independent ticket counts once, with its most recent outcome.
  const attempts = new Map<string, typeof latest>()
  if (latest.procedure && latest.operation && /成功过|经验|可靠|成功率|重试/.test(query)) {
    for (const item of ordered) {
      if (item.procedure === latest.procedure && item.operation) attempts.set(item.operation, item)
    }
  }
  const history = attempts.size >= 3 ? [...attempts.values()] : []
  return { ...latest, failure, history }
}

type Experience = NonNullable<Awaited<ReturnType<typeof recallExperience>>>

export function receiptSummary(hit: Experience, messages: IslandTopic['messages']) {
  return receiptEvidence(hit, messages)?.text
}

export function receiptEvidence(hit: Experience, messages: IslandTopic['messages']) {
  const read = (id: string) => messages.find(m => m.id === id && m.role === 'system'
    && m.source === '系统' && m.kind === 'progress' && !sensitiveMemory(m.text))?.text
  const current = read(hit.messageId)
  if (!current) return
  if (hit.history.length && hit.history.every(m => read(m.messageId))) {
    const verified = hit.history.filter(m => m.content === '已验证').length
    const label = Array.from(current.split(' · ')[0]).slice(0, 36).join('')
    return {
      text: `「${label}」同话题同操作共 ${hit.history.length} 个独立工单，其中 ${verified} 个已验证，最近一次${hit.content}。重试按最终结果计。`,
      ids: hit.history.map(m => m.id),
    }
  }
  if (!hit.failure) return { text: Array.from(current).slice(0, 140).join(''), ids: [hit.id] }
  const before = read(hit.failure.messageId)
  if (!before) return
  const brief = (s: string) => Array.from(s.split(' · ').slice(2).join(' · ') || s).slice(0, 56).join('')
  return { text: '同一操作先失败（' + brief(before) + '），后已验证（' + brief(current) + '）。',
    ids: [hit.id, hit.failure.id] }
}

function terms(text: string) {
  const result = new Set<string>()
  if (text.includes('灵动岛')) result.add('灵动岛')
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

async function similarities(query: string, memories: AIMemory[]) {
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    const scores = await Promise.race([
      embedMemoryQuery(query, Object.fromEntries(memories.map(m => [m.id, m.updated_at]))),
      new Promise<[]>(resolve => { timer = setTimeout(() => resolve([]), 95) }),
    ])
    return new Map(scores.filter(([, , score]) => Number.isFinite(score) && Math.abs(score) <= 1.00001)
      .map(([id, version, score, depth = 0, parent]) => [id, { version, score, depth, parent }]))
  } catch {
    return undefined
  } finally {
    clearTimeout(timer)
  }
}

/** Share one immutable snapshot within this turn only. No cache survives a deletion. */
export function turnMemoryReader() {
  let snapshot: ReturnType<typeof getAllMemories> | undefined
  return () => snapshot ??= getAllMemories()
}

function identifiers(text: string): string[] {
  return normalize(text).match(/\b[a-z]{1,12}[-_]?\d{2,}\b/g) ?? []
}

export function usableHistoryLine(line: string) {
  const text = line.trim().replace(/^(?:用户|助手|系统)[：:]\s*/, '')
  return !prefix.test(text) && !/^记住了[：:]/.test(text) && !sensitiveMemory(text)
}

/** Rank individual claims before the P2 budget is applied. Keep source order for corrections. */
export function relevantSummary(summary: string | undefined, query: string, budget = 600) {
  if (!summary) return ''
  const keys = terms(query)
  const codes = identifiers(query)
  const lines = summary.split(/\n| \/ /).filter(usableHistoryLine).flatMap((line, index) => {
    const project = projectPreference(line.replace(/^(?:用户|助手|系统)[：:]\s*/, ''))
    if (project && !matchesProject(project.name, normalize(query))) return []
    const ids = identifiers(line)
    if (codes.length && ids.length && !ids.some(id => codes.includes(id))) return []
    const score = [...terms(line)].filter(term => keys.has(term)).length
      + (codes.some(id => ids.includes(id)) ? 10 : 0)
    return [{ line, index, score }]
  })
  const hits = lines.filter(item => item.score > 0)
  const ranked = hits.length ? hits.sort((a, b) => b.score - a.score || b.index - a.index)
    : /继续|刚才|之前|接着|然后呢|这个|上次|刚刚|它|那个/.test(query) ? lines.reverse() : []
  const selected = []
  for (const item of ranked) {
    const cost = Array.from(item.line).length + (selected.length ? 1 : 0)
    if (!item.line.trim() || cost > budget) continue
    selected.push(item)
    budget -= cost
    if (selected.length === 3) break
  }
  return selected.sort((a, b) => a.index - b.index).map(item => item.line).join('\n')
}

export async function recallIslandMemories(query: string, seen: string, read = getAllMemories) {
  const input = normalize(query)
  if (!input || withheldForSession || skipIslandMemory(input) || sensitiveMemory(input)) return []
  const keys = terms(input)
  // “截图保存在桌面”和“快照存在哪里”跨词边界都含“存在”，不能单凭它命中。
  const overlap = (s: string) => [...terms(s)].filter(t => t !== '存在' && keys.has(t)).length
  const revision = epoch
  const codes = identifiers(input)
  const slots = new Map<string, AIMemory>()
  const scoped = new Set<string>()
  const cards = await read()
  if (revision !== epoch) return []
  const candidates = cards.filter(m => {
    if (!owned(m)) return true
    const project = projectPreference(m.content)
    if (project && !matchesProject(project.name, input)) return false
    const slot = preferenceSlot(project?.body ?? m.content)
    if (!slot) return true
    const previous = slots.get(slot)
    if (!previous || (project && !scoped.has(slot))
      || (!!project === scoped.has(slot) && newestFirst(m, previous) < 0)) slots.set(slot, m)
    if (project) scoped.add(slot)
    return false
  })
  const memories = candidates.concat([...slots.values()]).filter(m => {
    if (!eligibleMemory(m)) return false
    const text = m.title + ' ' + m.content + ' ' + m.tags.join(' ')
    if (sensitiveMemory(text)) return false
    if (!codes.length) return true
    const other = identifiers(text)
    return !other.length || other.some(id => codes.includes(id))
  })
  if (!memories.length || revision !== epoch) return []
  const scores = keys.size && !/^(你好|谢谢|好的|再见|继续|在吗)[！。？!?]*$/.test(input)
    ? await similarities(query, memories) : undefined
  if (revision !== epoch) return []
  const used = new Set<string>()
  const semanticRows = memories.flatMap(m => {
    const hit = scores?.get(m.id)
    return hit && hit.version === m.updated_at ? [{ id: m.id, score: hit.score }] : []
  }).sort((a, b) => b.score - a.score)
  const [best, runnerUp] = semanticRows
  // Provisional threshold from the local Chinese paraphrase probe.
  const winner = best && best.score >= (runnerUp ? 0.75 : 0.8) && best.score - (runnerUp?.score ?? 0) >= 0.08
    ? best.id : undefined
  const background = normalize(seen)
  const cardsById = new Map(memories.map(m => [m.id, m]))
  function ancestors(id: string, depth: number): string[] | undefined {
    if (![1, 2, 3].includes(depth)) return
    const path: string[] = []
    for (let d = depth; d >= 1; d--) {
      const hit = scores?.get(id)
      const card = cardsById.get(id)
      if (!hit || !card || hit.version !== card.updated_at || hit.depth !== d) return
      if (d < depth && !background.includes(normalize(card.content))) path.unshift(id)
      if (d === 1) return hit.parent == null ? path : undefined
      if (!hit.parent) return
      id = hit.parent
    }
  }
  const ranked = memories.filter(m => m.content.trim() && !background.includes(normalize(m.content)))
    .map(m => {
      const slot = owned(m) && preferenceSlot(projectPreference(m.content)?.body ?? m.content)
      const personal = slot === '称呼' && /叫我|称呼|我叫什么|我的名字|我的昵称/.test(input)
        || slot === '回答语言' && /语言|用什么话|怎么回复|用哪种话/.test(input)
        || !!slot && input.includes(slot)
      const title = m.title.startsWith('灵动岛偏好') ? '' : m.title
      const tags = m.tags.filter(t => t !== 'island').join(' ')
      const confidence = Math.max(0, Math.min(1, m.confidence ?? 1))
      const relevance = (personal ? 8 : 0) + 3 * overlap(tags) + 2 * overlap(title) + overlap(m.content.slice(0, 240))
      const hit = scores?.get(m.id)
      const semantic = hit && hit.version === m.updated_at ? hit.score : 0
      const depth = hit && hit.version === m.updated_at ? hit.depth : 0
      const path = ancestors(m.id, depth)
      const graph = path ? 24 - depth * 6 : 0
      const score = relevance > 0 || graph || winner === m.id
        ? graph + relevance + confidence + freshness(m.updated_at) + Math.max(0, semantic) * 3 : 0
      return { m, score, path: path ?? [], reason: graph ? '关系证据' : personal ? '偏好匹配' : relevance ? '关键词匹配' : '本地语义匹配' }
    })
    .filter(item => item.score > 0)
    .sort((a, b) => b.score - a.score || b.m.importance - a.m.importance || b.m.updated_at.localeCompare(a.m.updated_at))
    .map(item => ({ ...item.m, reason: item.reason, requires: item.path }))
  const byId = new Map(ranked.map(m => [m.id, m]))
  return ranked.flatMap(m => [...m.requires, m.id].flatMap(id => byId.get(id) ?? []))
    .filter(m => {
      const key = normalize(m.content)
      if (used.has(key)) return false
      used.add(key)
      return true
    })
}

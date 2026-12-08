import { aiApi } from '@/infrastructure/api/service-api/AIApi'

/**
 * 灵动岛“先应一声”短句。
 *
 * 种子框架 2-3 句，按请求里的搜索词/启动目标/动作对象即时拼句（0 延迟）。
 * 每次请求后用本地模型后台改写一版框架，校验通过才进池子；本地失败再试
 * flash。池子上限 6 句（含种子），持久化到 localStorage，种子永不淘汰。
 */
interface FrameSpec {
  withObject?: string[]
  generic: string[]
}

const SEEDS: Record<string, FrameSpec> = {
  search: {
    withObject: ['好，我查一下{ob}。', '{ob}，我搜一下。', '让我看看{ob}的最新消息。'],
    generic: ['好，我查一下。', '让我搜一下最新消息。', '我去查查。'],
  },
  navigate: {
    withObject: ['好，我去看看{ob}。', '让我搜一下{ob}。', '{ob}，我查一下。'],
    generic: ['好，我去浏览器看看。', '让我打开网页看一下。', '我去查一下。'],
  },
  desktop: {
    withObject: ['让我看看「{ob}」在哪儿。', '好，我找找「{ob}」。', '稍等，我打开「{ob}」。'],
    generic: ['好，我找找看。', '让我看看在哪儿。', '稍等，我打开一下。'],
  },
  delegate: {
    withObject: ['好，我来处理{ob}。', '{ob}交给我。', '我先弄{ob}。'],
    generic: ['好，我来处理。', '收到，我这就安排。', '交给我，稍等。'],
  },
  followup: { generic: ['我看一下进度。', '让我翻翻记录。', '我看看做到哪了。'] },
  projects: { generic: ['我看看项目。', '让我找一下项目。'] },
  tasks: { generic: ['我看看任务。', '让我翻一下任务。'] },
  vision: { generic: ['我看看图。', '让我看一眼。'] },
  qa: { generic: ['嗯，我想想。', '我看一下。', '好，我理一下。'] },
  clarify: { generic: ['让我确认一下。', '我先对一下信息。'] },
}

const POOL_LIMIT = 6
const STORAGE_KEY = 'ai00-x:island-ack-frames:v1'
const EVOLVE_DELAY_MS = 2500

type Frontier = 'object' | 'plain'
interface Pool { object: string[]; plain: string[] }

function emptyPool(): Pool {
  return { object: [], plain: [] }
}

function loadEvolved(): Record<string, Pool> {
  if (typeof localStorage === 'undefined') return {}
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return {}
    const parsed = JSON.parse(raw) as Record<string, unknown>
    const result: Record<string, Pool> = {}
    for (const [key, value] of Object.entries(parsed)) {
      if (!value || typeof value !== 'object') continue
      const record = value as Record<string, unknown>
      const object = Array.isArray(record.object)
        ? record.object.filter((item): item is string => typeof item === 'string')
        : []
      const plain = Array.isArray(record.plain)
        ? record.plain.filter((item): item is string => typeof item === 'string')
        : []
      result[key] = { object, plain }
    }
    return result
  } catch {
    return {}
  }
}

const evolved = loadEvolved()
const lastFrame = new Map<string, number>()
let evolving = false

function saveEvolved() {
  if (typeof localStorage === 'undefined') return
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(evolved)) } catch { /* best effort */ }
}

function short(value: string, max: number): string | undefined {
  const text = value.trim()
  return text && Array.from(text).length <= max ? text : undefined
}

function firstClause(value: string): string {
  return value.split(/[。！!？?；;，,]/)[0]?.trim() ?? ''
}

/** 显式搜索/查询词：“用百度搜索南通天气” → “南通天气”。 */
function searchSubject(text: string): string | undefined {
  const match = /(?:搜索|搜一下|搜下|查一下|查下|查找|查询)(?:一下)?[，,：:\s]*(.+)$/.exec(text)
  if (!match) return
  return short(firstClause(match[1]), 18)
}

/** 委托动作对象：“帮我整理一下这周的周报” → “这周的周报”。 */
function actionObject(text: string): string | undefined {
  const cleaned = firstClause(text
    .replace(/^(?:请|请帮我|帮我|给我|麻烦|你|我想|我要|我想要|能不能|可以)+/, '')
    .replace(/^(?:整理|写|做|生成|准备|调研|分析|汇总|制作|创建|总结|列|设计)+/, '')
    .replace(/^(?:一下|一个|一份|下)/, '')
    .replace(/(?:吧|好吗|可以吗|谢谢)$/, '')
    .trim())
  return cleaned && cleaned !== text.trim() ? short(cleaned, 16) : undefined
}

function poolOf(key: string, spec: FrameSpec, withObject: boolean): { pool: string[]; frontier: Frontier } {
  const frontier: Frontier = withObject ? 'object' : 'plain'
  const seeds = withObject ? spec.withObject ?? [] : spec.generic
  const extra = evolved[key]?.[frontier] ?? []
  const pool = [...seeds, ...extra]
  return { pool: pool.length ? pool : SEEDS.qa.generic, frontier }
}

function pickFrame(key: string, pool: string[]): string {
  if (pool.length <= 1) return pool[0] ?? ''
  let index = Math.floor(Math.random() * pool.length)
  if (index === lastFrame.get(key)) index = (index + 1) % pool.length
  lastFrame.set(key, index)
  return pool[index]
}

function cleanCandidate(value: string): string {
  const line = value.split('\n').map(item => item.trim()).find(Boolean) ?? ''
  return line.replace(/^["“]|["”]$/g, '').trim()
}

function validFrame(candidate: string, withObject: boolean): boolean {
  if (!candidate || candidate.length > 30) return false
  if (/[{}]/.test(candidate.replace('{ob}', ''))) return false
  if (withObject && !candidate.includes('{ob}')) return false
  if (!withObject && candidate.includes('{ob}')) return false
  if (Array.from(candidate.replace('{ob}', '')).length > 16) return false
  if (/用户|请求|助手|模型|AI/.test(candidate)) return false
  return true
}

async function requestRewrite(model: string, frame: string, intent?: string): Promise<string> {
  const response = await aiApi.completeOnce({
    modelId: model,
    timeoutSecs: 10,
    systemPrompt: [
      '把给定的承接语框架改写成另一种自然、口语化的说法。',
      '保留 {ob} 占位符（如果原句有）。只输出一句中文，不超过 14 个字。',
      '不要解释、列表、引号或多余标点，不要承诺结果。',
    ].join('\n'),
    userPrompt: JSON.stringify({ 原句: frame, 意图: intent || undefined }),
  })
  return cleanCandidate(response.text)
}

function addEvolved(key: string, frontier: Frontier, candidate: string) {
  const spec = SEEDS[key] ?? SEEDS.qa
  const seeds = frontier === 'object' ? spec.withObject ?? [] : spec.generic
  const entry = evolved[key] ?? emptyPool()
  evolved[key] = entry
  const list = entry[frontier]
  const normalized = candidate.replace(/\s+/g, '')
  if ([...seeds, ...list].some(item => item.replace(/\s+/g, '') === normalized)) return
  const maxExtra = Math.max(0, POOL_LIMIT - seeds.length)
  if (!maxExtra) return
  list.push(candidate)
  while (list.length > maxExtra) list.shift()
  saveEvolved()
}

async function evolve(key: string, frontier: Frontier, frame: string, intent: string | undefined, withObject: boolean) {
  if (evolving) return
  evolving = true
  try {
    let candidate = ''
    try { candidate = await requestRewrite('rwkv-local', frame, intent) } catch { /* try flash */ }
    if (!validFrame(candidate, withObject)) {
      try { candidate = await requestRewrite('ai00s:qwen3.8-flash', frame, intent) } catch { /* keep seeds */ }
    }
    if (validFrame(candidate, withObject)) addEvolved(key, frontier, candidate)
  } finally {
    evolving = false
  }
}

function scheduleEvolution(key: string, frontier: Frontier, frame: string, intent: string | undefined, withObject: boolean) {
  if (evolving) return
  setTimeout(() => { void evolve(key, frontier, frame, intent, withObject) }, EVOLVE_DELAY_MS)
}

/** 按当前请求即时拼一句承接语；同步返回，不产生前台模型等待。 */
export function generateIslandAck(text: string, intent?: string, target?: string): string {
  const key = target ? 'desktop' : intent && SEEDS[intent] ? intent : 'qa'
  const spec = SEEDS[key]
  const object = target
    ?? (intent === 'navigate' || intent === 'search' ? searchSubject(text) : intent === 'delegate' ? actionObject(text) : undefined)
  const withObject = !!object && !!spec.withObject?.length
  const { pool, frontier } = poolOf(key, spec, withObject)
  const frame = pickFrame(`${key}:${frontier}`, pool)
  const rendered = withObject ? frame.replace('{ob}', object!) : frame
  scheduleEvolution(key, frontier, frame, intent, withObject)
  return rendered
}

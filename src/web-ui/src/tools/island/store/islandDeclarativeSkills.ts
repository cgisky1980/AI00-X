/**
 * 声明式技能契约（教学 → 自动提取 → 可验证执行，下一阶段核心）。
 *
 * 与手写确定性技能（`islandCuaSkills.ts`）不同：这里把教师示范卡里「应用 + 命令 + 静态参数 + 适用范围」
 * 自动编译成可序列化的声明式契约，由统一验证器登记表解释验收；风险一律从窗口 CLI 目录解析，
 * 不采信教师声明，缺少已登记验证器的写/控制契约直接拒绝编译（后续扩展前后观测验证器后再纳入）。
 */

import { isDirectLessonReadInstruction, type SkillVerifyResult } from './islandCuaSkills'
import { isKnowledgeQuestion } from './islandDispatchRules'
import type { WindowCliAppInfo } from './windowCliCatalog'

export const DECLARATIVE_SKILLS_KEY = 'ai00-x:cua-declarative-skills'
export const DECLARATIVE_STORE_VERSION = 1
export const DECLARATIVE_SKILL_MAX = 100
export const DECLARATIVE_SKILL_MAX_PER_APP = 24

export interface DeclarativeLessonSource {
  id: string
  appId: string
  command: string
  risk: 'read' | 'navigate' | 'write'
  instruction: string
  args: Record<string, string | number | boolean>
  canonicalChat?: string
}

export type DeclarativeVerifierId = 'teacher-read-contract' | 'pre-post-state-changed'

export interface DeclarativeVerifierSpec {
  id: DeclarativeVerifierId
  /** 需要匹配首行「」会话名的规范聊天名（带 chat 参数的命令）。 */
  canonicalChat?: string
}

export type DeclarativeSkillRisk = 'read' | 'control' | 'write'

export type DeclarativeStage = 'shadow' | 'ready' | 'paused'

export const DECLARATIVE_PROMOTION = {
  /** 至少独立验收通过次数才允许晋级 ready。 */
  minRuns: 2,
  maxFail: 0,
  minPassRate: 0.9,
} as const

export interface DeclarativeSkill {
  id: string
  version: number
  appId: string
  command: string
  args: Record<string, string | number | boolean>
  risk: DeclarativeSkillRisk
  verifier: DeclarativeVerifierSpec
  /** 从示范指令自动提取的检索特征（去除常见口语停用词后的连续二字/英文词）。 */
  keywords: string[]
  sourceLessonId: string
  createdAt: number
  /** 生命周期：shadow 观察 → ready 允许独立执行 → paused 出现失败待重教。 */
  stage: DeclarativeStage
  runs: number
  independentPass: number
  independentFail: number
  /** 连续独立通过次数：失败归零；paused 需连续 minRuns 次通过才恢复 ready。 */
  consecutivePass: number
  lastUsedAt?: number
}

interface DeclarativeSkillStoreFile {
  version: number
  skills?: unknown
}

export interface DeclarativeCompileResult {
  skill?: DeclarativeSkill
  rejected?: string
}

/** 登记在案的声明式验证器：只接受这些谓词，教师/卡片不能自定义成功条件。 */
export const DECLARATIVE_VERIFIER_IDS: readonly DeclarativeVerifierId[] = [
  'teacher-read-contract',
  'pre-post-state-changed',
]

export interface DeclarativeVerifyContext {
  /** 写/控制命令执行前独立观测（通用 inspect 原始树）。 */
  preState?: string
  /** 写/控制命令执行后独立观测（通用 inspect 原始树）。 */
  postState?: string
}

const ERROR_HEADER_RE = /未找到|没有找到|找到多个|多个相近|不存在|失败|错误|异常|ambiguous|not found|error/i
const PLACEHOLDER_RE = /<[^<>\r\n]{1,32}>/
/** 明显只读问法：写/控制契约不得命中，防止只读提问触发写审批。 */
const READ_QUESTION_RE = /[?？]|吗|呢|什么|哪些|哪里|哪个|是否|有没有|查看|看看|读取|显示|列出|为什么|怎么/

const KEYWORD_STOP_PHRASES = /请帮我|帮我|麻烦|看一下|看看|查看|读取|告诉我|当前|现在|里面|里的|里都|有哪些|有什么|都有哪些|是什么|一下子|一下|内容|文字|文本/g

function stableHash(text: string): string {
  let hash = 2166136261
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i)
    hash = Math.imul(hash, 16777619)
  }
  return (hash >>> 0).toString(16).padStart(8, '0')
}

/**
 * 自动提取指令的检索特征：拉丁/数字词 + 中文连续二字切分（去口语停用短语与标点）。
 * 生成稳定、可解释的关键词集合，用于后续技能匹配与影子预测。
 */
export function extractDeclarativeKeywords(instruction: string): string[] {
  const cleaned = String(instruction ?? '')
    .replace(/[，。；：、,.!?！？:;「」『』“”"'()（）\[\]【】\s]/g, ' ')
    .replace(KEYWORD_STOP_PHRASES, ' ')
  const grams = new Set<string>()
  for (const part of cleaned.split(/\s+/).filter(Boolean)) {
    const latin = part.match(/[A-Za-z0-9_.-]{2,}/g) ?? []
    for (const word of latin) grams.add(word.toLowerCase())
    const cjk = part.replace(/[A-Za-z0-9_.-]+/g, '')
    const chars = Array.from(cjk)
    if (chars.length === 1) grams.add(chars[0])
    for (let i = 0; i + 1 < chars.length; i += 1) grams.add(`${chars[i]}${chars[i + 1]}`)
  }
  return [...grams].slice(0, 32)
}

function sanitizeArgs(
  raw: DeclarativeLessonSource['args'],
): Record<string, string | number | boolean> | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined
  const out: Record<string, string | number | boolean> = {}
  for (const [key, value] of Object.entries(raw)) {
    if (!/^[A-Za-z_][\w]*$/.test(key)) return undefined
    if (typeof value === 'string') {
      if (value.length > 300) return undefined
      if (PLACEHOLDER_RE.test(value)) return undefined
      out[key] = value
    } else if (typeof value === 'boolean') {
      out[key] = value
    } else if (typeof value === 'number' && Number.isFinite(value)) {
      out[key] = value
    } else {
      return undefined
    }
  }
  if (JSON.stringify(out).length > 512) return undefined
  return out
}

function catalogRisk(specRisk: 'read' | 'navigate' | 'write'): DeclarativeSkillRisk {
  if (specRisk === 'write') return 'write'
  if (specRisk === 'navigate') return 'control'
  return 'read'
}

/**
 * 把一条教师示范卡自动编译成声明式技能契约：
 * - 风险由窗口 CLI 目录命令解析，教师卡自述风险不作为依据；
 * - 目前只登记只读验证器 `teacher-read-contract`，写/控制命令拒绝编译待扩展前后观测验证器；
 * - 参数必须是静态原始值、不含占位符与超长内容；带 chat 参数时必须有规范会话名。
 */
export function compileDeclarativeSkillFromLesson(
  lesson: DeclarativeLessonSource,
  app: Pick<WindowCliAppInfo, 'id' | 'commands'>,
  now = Date.now(),
): DeclarativeCompileResult {
  const instruction = String(lesson.instruction ?? '').trim()
  if (!instruction) return { rejected: 'empty-instruction' }
  if (lesson.appId !== app.id) return { rejected: 'app-mismatch' }
  const spec = app.commands.find(command => command.name === lesson.command)
  if (!spec) return { rejected: 'unknown-command' }
  const risk = catalogRisk(spec.risk)
  if (spec.risk === 'read') {
    if (!isDirectLessonReadInstruction(instruction)) return { rejected: 'read-guard-rejected' }
  } else if (isKnowledgeQuestion(instruction)) {
    return { rejected: 'knowledge-question-rejected' }
  }
  const args = sanitizeArgs(lesson.args ?? {})
  if (!args) return { rejected: 'invalid-args' }
  const hasChatArg = (typeof args.chat === 'string' && Boolean(args.chat.trim())) || /\bchat\b/i.test(spec.usage)
  const canonicalChat = String(lesson.canonicalChat ?? '').trim()
  if (hasChatArg && !canonicalChat) return { rejected: 'missing-canonical-chat' }
  const keywords = extractDeclarativeKeywords(instruction)
  if (!keywords.length) return { rejected: 'no-keywords' }
  const id = `declarative:${app.id}:${lesson.command}:${stableHash(`${instruction}\n${JSON.stringify(args)}`)}`
  const verifierId: DeclarativeVerifierId = spec.risk === 'read' ? 'teacher-read-contract' : 'pre-post-state-changed'
  return {
    skill: {
      id,
      version: 1,
      appId: app.id,
      command: lesson.command,
      args,
      risk,
      verifier: {
        id: verifierId,
        ...(verifierId === 'teacher-read-contract' && hasChatArg && canonicalChat ? { canonicalChat } : {}),
      },
      keywords,
      sourceLessonId: lesson.id,
      createdAt: now,
      stage: 'shadow',
      runs: 0,
      independentPass: 0,
      independentFail: 0,
      consecutivePass: 0,
    },
  }
}

function normalizeObservedState(text: string | undefined): string {
  return String(text ?? '').replace(/\r/g, '').split('\n').map(line => line.trim()).filter(Boolean).join('\n')
}

/** 登记表验证器：只读教师契约（首行非错误 + 规范会话名）；写/控制契约要求前后状态均成功读取且确有变化。 */
export function verifyDeclarativeSkillReceipt(
  skill: DeclarativeSkill,
  receipt: string,
  context: DeclarativeVerifyContext = {},
): SkillVerifyResult {
  if (!DECLARATIVE_VERIFIER_IDS.includes(skill.verifier.id)) {
    return { status: 'unknown', reason: 'verifier-not-registered' }
  }
  const text = String(receipt ?? '').trim()
  if (!text) return { status: 'unknown', reason: 'empty-receipt' }
  const header = (text.split(/\r?\n/).find(line => line.trim()) ?? '').trim().slice(0, 160)
  if (!header || ERROR_HEADER_RE.test(header)) return { status: 'fail', reason: 'error-or-empty-header' }
  if (skill.verifier.id === 'pre-post-state-changed') {
    const pre = normalizeObservedState(context.preState)
    const post = normalizeObservedState(context.postState)
    if (!pre || !post) return { status: 'unknown', reason: 'missing-pre-post-state' }
    if (ERROR_HEADER_RE.test(pre) || ERROR_HEADER_RE.test(post)) return { status: 'unknown', reason: 'state-read-error' }
    if (pre === post) return { status: 'fail', reason: 'state-unchanged' }
    return { status: 'pass', value: 'state-changed' }
  }
  if (skill.verifier.canonicalChat) {
    const found = /「([^」]{1,80})」/.exec(header)?.[1]?.trim()
    if (!found || found !== skill.verifier.canonicalChat) {
      return { status: 'fail', reason: 'canonical-chat-mismatch' }
    }
  }
  return { status: 'pass', value: header.slice(0, 200) }
}

function skillAppMatches(skill: DeclarativeSkill, appId: string): boolean {
  if (!appId) return false
  return skill.appId === appId || skill.appId === `inspect-${appId}` || appId === `inspect-${skill.appId}`
}

/** 指令是否落在声明式技能适用范围：只读护栏通过 + 关键词覆盖率 ≥0.6。 */
export function matchesDeclarativeSkill(instruction: string, skill: DeclarativeSkill): boolean {
  const text = String(instruction ?? '').trim()
  if (!text) return false
  if (skill.risk === 'read') {
    if (!isDirectLessonReadInstruction(text)) return false
  } else if (isKnowledgeQuestion(text) || READ_QUESTION_RE.test(text)) {
    // 写/控制契约只接受变更/控制指令，避免只读问句被写契约误匹配而弹出审批。
    return false
  }
  const grams = extractDeclarativeKeywords(text)
  if (!grams.length || !skill.keywords.length) return false
  const set = new Set(skill.keywords)
  const hits = grams.filter(gram => set.has(gram)).length
  return hits / Math.min(grams.length, skill.keywords.length) >= 0.6
}

/** 执行前独立预测：应用作用域内唯一命中的声明式技能；多候选或无命中返回 undefined（不猜）。 */
export function predictDeclarativeSkill(
  instruction: string,
  appId: string,
  skills: readonly DeclarativeSkill[],
  options: { requireReady?: boolean } = {},
): DeclarativeSkill | undefined {
  const matched = skills.filter(skill =>
    (!options.requireReady || skill.stage === 'ready')
    && skillAppMatches(skill, appId)
    && matchesDeclarativeSkill(instruction, skill))
  return matched.length === 1 ? matched[0] : undefined
}

function isStoredSkill(value: unknown): value is DeclarativeSkill {
  if (!value || typeof value !== 'object') return false
  const item = value as Partial<DeclarativeSkill>
  return typeof item.id === 'string' && typeof item.appId === 'string' && typeof item.command === 'string'
    && typeof item.version === 'number'
    && Boolean(item.verifier && typeof item.verifier.id === 'string')
    && Array.isArray(item.keywords)
}

function normalizeStoredSkill(skill: DeclarativeSkill): DeclarativeSkill {
  return {
    ...skill,
    stage: skill.stage === 'ready' || skill.stage === 'paused' ? skill.stage : 'shadow',
    runs: Number.isFinite(skill.runs) ? Math.max(0, skill.runs) : 0,
    independentPass: Number.isFinite(skill.independentPass) ? Math.max(0, skill.independentPass) : 0,
    independentFail: Number.isFinite(skill.independentFail) ? Math.max(0, skill.independentFail) : 0,
    consecutivePass: Number.isFinite(skill.consecutivePass) ? Math.max(0, skill.consecutivePass) : 0,
  }
}

export function readDeclarativeSkills(): DeclarativeSkill[] {
  try {
    if (typeof localStorage === 'undefined') return []
    const raw = localStorage.getItem(DECLARATIVE_SKILLS_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw) as DeclarativeSkillStoreFile
    if (!Array.isArray(parsed?.skills)) return []
    return parsed.skills.filter(isStoredSkill).map(normalizeStoredSkill).slice(-DECLARATIVE_SKILL_MAX)
  } catch {
    return []
  }
}

/** 独立验收结果回写声明式技能生命周期：连续通过晋级/恢复 ready，任一失败暂停待重教。 */
export function applyDeclarativeOutcome(
  current: DeclarativeSkill,
  verified: boolean,
  now = Date.now(),
): DeclarativeSkill {
  const runs = current.runs + 1
  const independentPass = current.independentPass + (verified ? 1 : 0)
  const independentFail = current.independentFail + (verified ? 0 : 1)
  let consecutivePass = verified ? current.consecutivePass + 1 : 0
  let stage = current.stage
  if (!verified) {
    consecutivePass = 0
    stage = 'paused'
  } else if (current.stage === 'paused') {
    // 暂停后需要连续 minRuns 次独立通过才能自愈恢复，避免单次偶发成功立即重新放行。
    stage = consecutivePass >= DECLARATIVE_PROMOTION.minRuns ? 'ready' : 'paused'
  } else if (current.stage === 'shadow') {
    stage = consecutivePass >= DECLARATIVE_PROMOTION.minRuns
      && independentPass / runs >= DECLARATIVE_PROMOTION.minPassRate
      ? 'ready'
      : 'shadow'
  }
  return {
    ...current,
    stage,
    runs,
    independentPass,
    independentFail,
    consecutivePass,
    lastUsedAt: now,
  }
}

export function recordDeclarativeSkillOutcome(
  skillId: string,
  verified: boolean,
  now = Date.now(),
): DeclarativeSkill | undefined {
  const skills = readDeclarativeSkills()
  const index = skills.findIndex(skill => skill.id === skillId)
  if (index < 0) return undefined
  const next = applyDeclarativeOutcome(skills[index], verified, now)
  skills[index] = next
  writeDeclarativeSkills(skills)
  return next
}

/** 教师卡命中/快速验收通过时，按来源课程回写所有派生声明式契约的独立通过（推动自动晋级）。 */
export function recordDeclarativeOutcomeForSourceLesson(
  sourceLessonId: string,
  verified: boolean,
  now = Date.now(),
): number {
  if (!sourceLessonId) return 0
  const skills = readDeclarativeSkills()
  let updated = 0
  for (let i = 0; i < skills.length; i += 1) {
    if (skills[i].sourceLessonId !== sourceLessonId) continue
    skills[i] = applyDeclarativeOutcome(skills[i], verified, now)
    updated += 1
  }
  if (updated) writeDeclarativeSkills(skills)
  return updated
}

export function writeDeclarativeSkills(skills: DeclarativeSkill[]): void {
  try {
    if (typeof localStorage === 'undefined') return
    localStorage.setItem(DECLARATIVE_SKILLS_KEY, JSON.stringify({
      version: DECLARATIVE_STORE_VERSION,
      skills: skills.slice(-DECLARATIVE_SKILL_MAX),
    }))
  } catch {
    // localStorage 不可用时仅本次会话有效。
  }
}

/** 自动提取入口：教师示范卡保存/直连成功后编译并合并进声明式技能登记表。 */
export function registerDeclarativeSkillFromLesson(
  lesson: DeclarativeLessonSource,
  app: Pick<WindowCliAppInfo, 'id' | 'commands'>,
  now = Date.now(),
): DeclarativeSkill | undefined {
  const { skill } = compileDeclarativeSkillFromLesson(lesson, app, now)
  if (!skill) return undefined
  const skills = readDeclarativeSkills()
  const existing = skills.findIndex(item => item.id === skill.id)
  if (existing >= 0) {
    skills[existing] = {
      ...skill,
      version: skills[existing].version,
      createdAt: skills[existing].createdAt,
      stage: skills[existing].stage,
      runs: skills[existing].runs,
      independentPass: skills[existing].independentPass,
      independentFail: skills[existing].independentFail,
      consecutivePass: skills[existing].consecutivePass,
      ...(skills[existing].lastUsedAt ? { lastUsedAt: skills[existing].lastUsedAt } : {}),
    }
  } else {
    skills.push(skill)
  }
  const sameApp = skills.filter(item => item.appId === skill.appId)
  if (sameApp.length > DECLARATIVE_SKILL_MAX_PER_APP) {
    const keep = new Set(sameApp.slice(-DECLARATIVE_SKILL_MAX_PER_APP).map(item => item.id))
    const trimmed = skills.filter(item => item.appId !== skill.appId || keep.has(item.id))
    writeDeclarativeSkills(trimmed)
    return skill
  }
  writeDeclarativeSkills(skills)
  return skill
}

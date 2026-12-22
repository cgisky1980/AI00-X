/**
 * 声明式技能契约（教学 → 自动提取 → 可验证执行，下一阶段核心）。
 *
 * 与手写确定性技能（`islandCuaSkills.ts`）不同：这里把教师示范卡里「应用 + 命令 + 静态参数 + 适用范围」
 * 自动编译成可序列化的声明式契约，由统一验证器登记表解释验收；风险一律从窗口 CLI 目录解析，
 * 不采信教师声明，缺少已登记验证器的写/控制契约直接拒绝编译（后续扩展前后观测验证器后再纳入）。
 */

import { isDirectLessonReadInstruction, type SkillVerifyResult } from './islandCuaSkills'
import { normalizeSnapshotState } from './islandCuaPolicy'
import { isKnowledgeQuestion } from './islandDispatchRules'
import {
  GENERIC_INSPECT_COMMAND,
  appIdentityStrings,
  commandAnchorTokens,
  extractDeclarativeKeywords,
  normalizeDeclarativeSynonyms,
  stripAppIdentity,
  type WindowCliAppInfo,
} from './windowCliCatalog'

export { extractDeclarativeKeywords, normalizeDeclarativeSynonyms }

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
  /** 首次产出该示范卡的任务 ID：用户撤销该任务样本时一并移除派生契约（方案 §4.2）。 */
  sourceTaskId?: string
  /** 教师示范卡的脚本版本：与当前应用版本不一致时视为过期，不编译为声明式契约（方案 §2.1）。 */
  appVersion?: number
  /** 教师示范卡的脚本内容摘要：与当前脚本摘要不一致时同样视为过期，不编译。 */
  scriptSha256?: string
}

/** 编译/迁移所需的最小应用目录信息（版本与脚本摘要用于绑定技能与窗口 CLI 脚本内容）。 */
export type DeclarativeCatalogApp = Pick<WindowCliAppInfo, 'id' | 'commands'>
  & Partial<Pick<WindowCliAppInfo, 'name' | 'processes' | 'windowApp'>>
  & { version?: number; scriptSha256?: string }

function catalogDigest(app: Pick<DeclarativeCatalogApp, 'scriptSha256'>): string | undefined {
  const digest = app.scriptSha256?.trim().toLowerCase()
  return digest && /^[0-9a-f]{64}$/.test(digest) ? digest : undefined
}

export type DeclarativeVerifierId = 'teacher-read-contract' | 'pre-post-state-changed' | 'composite-steps'

export const DECLARATIVE_COMPOSITION_MAX_STEPS = 4
/** 验证器语义版本（方案 §2.1）：安装/登记时绑定到契约与步骤；验证器谓词语义升级后旧版本契约不再直接执行。 */
export const DECLARATIVE_VERIFIER_VERSION = 'verifier-v1' as const

export interface DeclarativeVerifierSpec {
  id: DeclarativeVerifierId
  /** 绑定时的验证器版本；旧数据缺省保持兼容，存在且与当前版本不一致视为过期。 */
  version?: string
  /** 需要匹配首行「」会话名的规范聊天名（带 chat 参数的命令）。 */
  canonicalChat?: string
}

export type DeclarativeSkillRisk = 'read' | 'control' | 'write'

export type DeclarativeStage = 'shadow' | 'ready' | 'paused'

/** 技能来源：lesson 由教师示范卡提取；transfer 由其它应用的已晋级技能迁移而来；network 来自联网目录（需本机独立验收）。 */
export type DeclarativeOrigin = 'lesson' | 'transfer' | 'network'

export const DECLARATIVE_PROMOTION = {
  /** 至少独立验收通过次数才允许晋级 ready。 */
  minRuns: 2,
  maxFail: 0,
  minPassRate: 0.9,
} as const

/** 多步骤组合技能中的单个窗口 CLI 步骤（风险与验证器均在编译时从命令目录解析）。 */
export interface DeclarativeStep {
  command: string
  args: Record<string, string | number | boolean>
  risk: DeclarativeSkillRisk
  verifier: DeclarativeVerifierSpec
}

export interface DeclarativeCompositionSource {
  appId: string
  instruction: string
  sourceLessonId: string
  /** 产出该组合的教学任务 ID（撤销样本时用于移除派生组合）。 */
  sourceTaskId?: string
  steps: Array<{ command: string; args?: Record<string, unknown> }>
}

/** 参数化槽位类型（只读技能 v1）：number 从指令数字位提取；quoted 从引号内文本提取。 */
export type DeclarativeSlotType = 'number' | 'quoted'

export interface DeclarativeSlotBinding {
  /** 槽位填充后的最终参数（保留非槽位静态参数）。 */
  args: Record<string, string | number | boolean>
  /** 本轮从指令提取到的槽位值。 */
  values: Record<string, string | number>
}

export interface DeclarativeSkill {
  id: string
  version: number
  appId: string
  command: string
  args: Record<string, string | number | boolean>
  risk: DeclarativeSkillRisk
  verifier: DeclarativeVerifierSpec
  /** 多步骤组合技能：按顺序执行的窗口 CLI 步骤（存在即组合技能，不参与单命令预测）。 */
  steps?: DeclarativeStep[]
  /** 参数化槽位（仅只读单步技能 v1）：执行时按 slotTemplate 从本轮指令提取并覆盖同名静态参数。 */
  slots?: Record<string, DeclarativeSlotType>
  /** 槽位提取模板：示范指令中的槽位原值替换为 {key}（仅带 slots 的技能存在）。 */
  slotTemplate?: string
  /** 从示范指令自动提取的检索特征（去除常见口语停用词后的连续二字/英文词）。 */
  keywords: string[]
  /** 命令动作锚点（由命令目录描述派生，剔除应用身份词/通用模板词）：写/控制契约必须与指令有锚点重合才命中。 */
  commandAnchor?: string[]
  /** 编译时使用的应用身份字面串：匹配前从指令中剔除，避免应用名本身充当动作证据。 */
  commandIdentity?: string[]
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
  /** 来源（旧条目缺省按 lesson 处理）。 */
  origin?: DeclarativeOrigin
  /** 迁移来源技能 id（origin=transfer 时）。 */
  transferredFrom?: string
  /** 迁移来源应用 id（origin=transfer 时）。 */
  transferredFromAppId?: string
  /** 登记时窗口 CLI 脚本版本：与当前应用版本不一致时视为过期，不直接执行（交回会话重新教学）。 */
  appVersion?: number
  /** 登记时窗口 CLI 脚本内容 SHA-256（方案 §2.1 绑定脚本摘要）：同版本号内容变化同样视为过期。 */
  scriptSha256?: string
  /** 最近一次独立验收失败原因（失败暂停时用于诊断与重教定位；恢复成功后清除）。 */
  lastFailReason?: string
  lastFailAt?: number
  /** 最近一次产出该契约的教学任务 ID：用户撤销该任务样本时移除派生契约（方案 §4.2）。 */
  sourceTaskId?: string
  /** 一次教学复用观测（方案 §7）：首次教学后的下一次非教学执行结果（只记录第一次，后续不覆盖）。 */
  firstReuseOutcome?: 'success' | 'fail'
  firstReuseAt?: number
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
  'composite-steps',
]

export interface DeclarativeVerifyContext {
  /** 写/控制命令执行前独立观测（通用 inspect 原始树）。 */
  preState?: string
  /** 写/控制命令执行后独立观测（通用 inspect 原始树）。 */
  postState?: string
}

const ERROR_HEADER_RE = /未找到|没有找到|找到多个|多个相近|不存在|失败|错误|异常|ambiguous|not found|error/i
const PLACEHOLDER_RE = /<[^<>\r\n]{1,32}>/
/** 跨应用迁移时禁止复制的应用专属命令/参数：聊天、会话、联系人语义因应用而异。 */
const APP_SPECIFIC_ARG_KEYS = new Set(['chat', 'conversation', 'contact', 'friend', 'username'])
/** 参数化槽位 v1 不参数化会话/联系人参数：规范会话名必须与窗口真实标题一致，不能凭指令猜。 */
const SLOT_EXCLUDED_ARG_KEYS = new Set(['chat', 'conversation', 'contact', 'friend', 'username'])
/** 自由文本参数键：长期契约不保存原始写入文本（方案 §2.1），写/控制契约与组合步骤携带字面文本即拒绝。 */
const FREE_TEXT_ARG_KEYS = new Set(['text', 'message', 'content', 'input', 'body', 'reply', 'msg'])

/** 写/控制契约是否携带字面自由文本参数（只读契约不受限）。 */
function hasLiteralFreeTextArg(risk: DeclarativeSkillRisk, args: Record<string, unknown> | undefined): boolean {
  if (risk === 'read' || !args || typeof args !== 'object') return false
  return Object.entries(args).some(([key, value]) =>
    FREE_TEXT_ARG_KEYS.has(key.toLowerCase()) && typeof value === 'string' && Boolean(value.trim()))
}

/** 持久化契约是否违反「长期契约不保存原始写入文本」（旧数据读取时丢弃）。 */
function hasStoredLiteralFreeText(skill: DeclarativeSkill): boolean {
  if (hasLiteralFreeTextArg(skill.risk, skill.args)) return true
  return (skill.steps ?? []).some(step => hasLiteralFreeTextArg(step.risk, step.args))
}
const SLOT_MAX_COUNT = 3
const SLOT_MAX_LENGTH = 160
/** 明显只读问法：写/控制契约不得命中，防止只读提问触发写审批。 */
const READ_QUESTION_RE = /[?？]|吗|呢|什么|哪些|哪里|哪个|是否|有没有|查看|看看|读取|显示|列出|为什么|怎么/

function stableHash(text: string): string {
  let hash = 2166136261
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i)
    hash = Math.imul(hash, 16777619)
  }
  return (hash >>> 0).toString(16).padStart(8, '0')
}

function sanitizeArgs(
  raw: Record<string, unknown> | undefined,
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

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

/** 槽位模板指令归一：去掉开头礼貌用语与结尾句读/空白，让示范与后续口语指令更易落到同一模板。 */
function normalizeSlotInstruction(text: string): string {
  return String(text ?? '')
    .trim()
    .replace(/^(?:(?:请|麻烦)(?:帮我|帮忙)?|帮我|帮忙)+/, '')
    .trim()
    .replace(/[。！？!?.;；，,、\s]+$/u, '')
    .trim()
}

const SLOT_QUOTE_DELIMITERS: ReadonlyArray<readonly [string, string]> = [
  ['「', '」'],
  ['『', '』'],
  ['“', '”'],
  ['"', '"'],
]

/** 在模板中为一个参数值推断槽位占位符（数字串恰好出现一次 / 引号内文本恰好出现一次）。 */
function inferSlotPlaceholder(
  template: string,
  value: string | number | boolean,
  placeholder: string,
): { template: string; type: DeclarativeSlotType } | undefined {
  if (typeof value === 'number') {
    if (!Number.isInteger(value) || value < 0 || value > 9999) return undefined
    const token = String(value)
    const runs = [...template.matchAll(/\d+/g)].filter(match => match[0] === token)
    if (runs.length !== 1) return undefined
    const index = runs[0].index ?? -1
    if (index < 0) return undefined
    return {
      template: `${template.slice(0, index)}{${placeholder}}${template.slice(index + token.length)}`,
      type: 'number',
    }
  }
  if (typeof value !== 'string') return undefined
  const raw = value.trim()
  if (!raw || raw.length > 24 || /[{}]/.test(raw)) return undefined
  let chosen: { open: string; close: string; index: number } | undefined
  let ambiguous = false
  for (const [open, close] of SLOT_QUOTE_DELIMITERS) {
    const token = `${open}${raw}${close}`
    const count = template.split(token).length - 1
    if (count === 0) continue
    if (count > 1 || chosen) {
      ambiguous = true
      break
    }
    chosen = { open, close, index: template.indexOf(token) }
  }
  if (ambiguous || !chosen) return undefined
  const token = `${chosen.open}${raw}${chosen.close}`
  return {
    template: `${template.slice(0, chosen.index)}${chosen.open}{${placeholder}}${chosen.close}${template.slice(chosen.index + token.length)}`,
    type: 'quoted',
  }
}

/**
 * 从一次教师示范推断显式参数槽位（只读技能 v1）：
 * - 数字参数值在示范指令里恰好作为完整数字串出现一次（如 最近3条 → limit=3）；
 * - 字符串参数值在示范指令里恰好出现在一对引号内一次（如 「会议」→ query=会议）；
 * - 会话/联系人参数永不参数化，避免凭指令猜规范会话名；歧义或重复出现一律放弃该参数。
 * 至少推断出 1 个槽位时返回槽位表与把原值替换成 {key} 的提取模板。
 */
function inferDeclarativeSlots(
  instruction: string,
  args: Record<string, string | number | boolean>,
): { slots: Record<string, DeclarativeSlotType>; slotTemplate: string } | undefined {
  const text = normalizeSlotInstruction(instruction)
  if (!text || text.length > SLOT_MAX_LENGTH) return undefined
  let template = text
  const slots: Record<string, DeclarativeSlotType> = {}
  for (const [key, value] of Object.entries(args).sort(([a], [b]) => a.localeCompare(b))) {
    if (Object.keys(slots).length >= SLOT_MAX_COUNT) break
    if (SLOT_EXCLUDED_ARG_KEYS.has(key.toLowerCase())) continue
    const inferred = inferSlotPlaceholder(template, value, key)
    if (!inferred) continue
    template = inferred.template
    slots[key] = inferred.type
  }
  if (!Object.keys(slots).length) return undefined
  return { slots, slotTemplate: template }
}

/**
 * 多步骤组合的参数槽位推断（只参数化只读步骤）：槽位键编码为 `s{stepIndex}_{argKey}`，
 * 写/控制步骤参数保持静态（含原始写入文本的写参数已在编译期拒绝）；歧义/重复出现一律放弃。
 */
function inferCompositionSlots(
  instruction: string,
  steps: DeclarativeStep[],
): { slots: Record<string, DeclarativeSlotType>; slotTemplate: string } | undefined {
  const text = normalizeSlotInstruction(instruction)
  if (!text || text.length > SLOT_MAX_LENGTH) return undefined
  let template = text
  const slots: Record<string, DeclarativeSlotType> = {}
  for (let stepIndex = 0; stepIndex < steps.length; stepIndex += 1) {
    const step = steps[stepIndex]
    if (step.risk !== 'read') continue
    for (const [key, value] of Object.entries(step.args).sort(([a], [b]) => a.localeCompare(b))) {
      if (Object.keys(slots).length >= SLOT_MAX_COUNT) break
      if (SLOT_EXCLUDED_ARG_KEYS.has(key.toLowerCase())) continue
      const slotKey = `s${stepIndex}_${key}`
      if (!/^s\d+_[A-Za-z_][\w]*$/.test(slotKey)) continue
      const inferred = inferSlotPlaceholder(template, value, slotKey)
      if (!inferred) continue
      template = inferred.template
      slots[slotKey] = inferred.type
    }
  }
  if (!Object.keys(slots).length) return undefined
  return { slots, slotTemplate: template }
}

/** 解析组合槽位键 `s{stepIndex}_{argKey}`。 */
function parseCompositionSlotKey(key: string): { stepIndex: number; argKey: string } | undefined {
  const match = /^s(\d+)_([A-Za-z_][\w]*)$/.exec(key)
  if (!match) return undefined
  return { stepIndex: Number(match[1]), argKey: match[2] }
}

/** 技能是否带参数化槽位（且模板完整）。 */
export function isParameterizedDeclarativeSkill(
  skill: Pick<DeclarativeSkill, 'args' | 'slots' | 'slotTemplate'>,
): boolean {
  if (!skill.slots || typeof skill.slots !== 'object') return false
  if (typeof skill.slotTemplate !== 'string' || !skill.slotTemplate.trim()) return false
  return Object.keys(skill.slots).length > 0
}

/** 用静态示范参数回填槽位模板，还原教师示范原句（用于槽位技能的关键词覆盖判定）。 */
function renderDeclarativeSlotTemplate(
  skill: Pick<DeclarativeSkill, 'args' | 'slots' | 'slotTemplate' | 'steps'> & { risk?: DeclarativeSkillRisk },
): string {
  const template = typeof skill.slotTemplate === 'string' ? skill.slotTemplate : ''
  if (!template) return ''
  return template.replace(/\{([A-Za-z_][\w]*)\}/g, (whole, key: string) => {
    if (!skill.slots || !skill.slots[key]) return whole
    if (Array.isArray(skill.steps)) {
      const parsed = parseCompositionSlotKey(key)
      const step = parsed ? skill.steps[parsed.stepIndex] : undefined
      if (parsed && step && parsed.argKey in step.args) return String(step.args[parsed.argKey])
      return whole
    }
    return key in skill.args ? String(skill.args[key]) : whole
  })
}

/**
 * 把本轮指令绑定到槽位模板：模板必须完整匹配（锚定），数字槽位只接受 1–4 位数字，引号槽位只接受
 * 非空且不含引号/换行的 1–24 字文本；任一校验失败返回 undefined（交回会话教学，不猜参数）。
 */
export function bindDeclarativeSlots(
  skill: Pick<DeclarativeSkill, 'args' | 'slots' | 'slotTemplate'>,
  instruction: string,
): DeclarativeSlotBinding | undefined {
  if (!isParameterizedDeclarativeSkill(skill)) return undefined
  const template = normalizeSlotInstruction(String(skill.slotTemplate ?? ''))
  const text = normalizeSlotInstruction(String(instruction ?? ''))
  if (!template || !text) return undefined
  const keys: Array<{ key: string; type: DeclarativeSlotType }> = []
  const pattern = template.split(/(\{[A-Za-z_][\w]*\})/g).map(part => {
    const match = /^\{([A-Za-z_][\w]*)\}$/.exec(part)
    const type = match ? skill.slots?.[match[1]] : undefined
    if (match && type) {
      keys.push({ key: match[1], type })
      return type === 'number' ? '([0-9]{1,4})' : '([^「」『』“”"\'\\r\\n]{1,24})'
    }
    return escapeRegExp(part)
  }).join('')
  if (!keys.length) return undefined
  const matched = new RegExp(`^${pattern}$`).exec(text)
  if (!matched) return undefined
  const values: Record<string, string | number> = {}
  for (let i = 0; i < keys.length; i += 1) {
    const raw = String(matched[i + 1] ?? '').trim()
    const { key, type } = keys[i]
    if (type === 'number') {
      if (!/^\d{1,4}$/.test(raw)) return undefined
      values[key] = Number(raw)
    } else {
      if (!raw || raw.length > 24 || PLACEHOLDER_RE.test(raw)) return undefined
      values[key] = raw
    }
  }
  return { args: { ...skill.args, ...values }, values }
}

export interface DeclarativeCompositionSlotBinding {
  /** 槽位绑定后的步骤列表（仅只读步骤参数按槽位值替换，写/控制步骤保持静态）。 */
  steps: DeclarativeStep[]
  values: Record<string, string | number>
}

/**
 * 把本轮指令绑定到多步骤组合的只读步骤槽位（模板完整匹配复用单步绑定校验）。
 * 任一槽位无法安全绑定或目标步骤参数缺失时返回 undefined（交回会话重新教学，不猜参数）。
 */
export function bindDeclarativeCompositionSlots(
  skill: DeclarativeSkill,
  instruction: string,
): DeclarativeCompositionSlotBinding | undefined {
  if (!Array.isArray(skill.steps) || skill.steps.length < 2) return undefined
  const bound = bindDeclarativeSlots(skill, instruction)
  if (!bound) return undefined
  const steps: DeclarativeStep[] = []
  for (let index = 0; index < skill.steps.length; index += 1) {
    const step = skill.steps[index]
    const args = { ...step.args }
    let changed = false
    for (const [slotKey, value] of Object.entries(bound.values)) {
      const parsed = parseCompositionSlotKey(slotKey)
      if (!parsed || parsed.stepIndex !== index) continue
      if (step.risk !== 'read' || !(parsed.argKey in args)) return undefined
      args[parsed.argKey] = value
      changed = true
    }
    steps.push(changed ? { ...step, args } : step)
  }
  return { steps, values: bound.values }
}

export type TeacherSlotArgsResolution =
  | { bound: true; args: Record<string, string | number | boolean> }
  | { bound: false }

/**
 * 教师卡参数槽位解析（只读）：把教师卡示范直接编译为声明式契约并尝试按当前指令绑定槽位。
 * - 返回 undefined：非只读或示范参数无法槽位化 → 沿用教师卡原静态参数；
 * - 返回 { bound: true, args }：槽位绑定成功 → 本次执行必须使用返回参数（禁止沿用旧静态参数）；
 * - 返回 { bound: false }：该教师卡是参数化示范但当前指令无法安全绑定 → 调用方不得用旧静态参数硬套，
 *   应回退会话重新教学（避免「最近5条」命中「最近3条」示范却只读 3 条）。
 */
export function resolveTeacherSlotArgs(
  lesson: DeclarativeLessonSource,
  app: DeclarativeCatalogApp,
  instruction: string,
  now = Date.now(),
): TeacherSlotArgsResolution | undefined {
  if (lesson.risk !== 'read') return undefined
  const compiled = compileDeclarativeSkillFromLesson(lesson, app, now).skill
  if (!compiled || !isParameterizedDeclarativeSkill(compiled)) return undefined
  const binding = bindDeclarativeSlots(compiled, instruction)
  return binding ? { bound: true, args: binding.args } : { bound: false }
}

/**
 * 把一条教师示范卡自动编译成声明式技能契约：
 * - 风险由窗口 CLI 目录命令解析，教师卡自述风险不作为依据；
 * - 目前只登记只读验证器 `teacher-read-contract`，写/控制命令拒绝编译待扩展前后观测验证器；
 * - 参数必须是静态原始值、不含占位符与超长内容；带 chat 参数时必须有规范会话名。
 */
export function compileDeclarativeSkillFromLesson(
  lesson: DeclarativeLessonSource,
  app: DeclarativeCatalogApp,
  now = Date.now(),
): DeclarativeCompileResult {
  const instruction = String(lesson.instruction ?? '').trim()
  if (!instruction) return { rejected: 'empty-instruction' }
  if (lesson.appId !== app.id) return { rejected: 'app-mismatch' }
  // 教师卡脚本版本过期：脚本升级后旧示范不得重新编译成新版本契约（否则绕过版本过期过滤）。
  if (typeof lesson.appVersion === 'number' && typeof app.version === 'number'
    && lesson.appVersion !== app.version) {
    return { rejected: 'stale-lesson-version' }
  }
  const lessonDigest = lesson.scriptSha256?.trim().toLowerCase()
  const appDigest = catalogDigest(app)
  if (lessonDigest && appDigest && lessonDigest !== appDigest) {
    return { rejected: 'stale-lesson-version' }
  }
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
  if (hasLiteralFreeTextArg(risk, args)) return { rejected: 'free-text-arg' }
  const hasChatArg = (typeof args.chat === 'string' && Boolean(args.chat.trim())) || /\bchat\b/i.test(spec.usage)
  const canonicalChat = String(lesson.canonicalChat ?? '').trim()
  if (hasChatArg && !canonicalChat) return { rejected: 'missing-canonical-chat' }
  const keywords = extractDeclarativeKeywords(instruction)
  if (!keywords.length) return { rejected: 'no-keywords' }
  // 命令动作锚点：绑定命令自身语义（目录描述派生），避免整句多步示范的关键词把别的动作契约套到新指令。
  const commandAnchor = commandAnchorTokens(spec, app)
  const commandIdentity = appIdentityStrings(app)
  const id = `declarative:${app.id}:${lesson.command}:${stableHash(`${instruction}\n${JSON.stringify(args)}`)}`
  const verifierId: DeclarativeVerifierId = spec.risk === 'read' ? 'teacher-read-contract' : 'pre-post-state-changed'
  // 参数化槽位 v1（只读）：教一次后按示范模板从新指令提取数字/引号文本槽位，覆盖同名静态参数。
  const slotInference = spec.risk === 'read' ? inferDeclarativeSlots(instruction, args) : undefined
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
        version: DECLARATIVE_VERIFIER_VERSION,
        ...(verifierId === 'teacher-read-contract' && hasChatArg && canonicalChat ? { canonicalChat } : {}),
      },
      ...(slotInference ? { slots: slotInference.slots, slotTemplate: slotInference.slotTemplate } : {}),
      keywords,
      ...(commandAnchor.length ? { commandAnchor } : {}),
      ...(commandIdentity.length ? { commandIdentity } : {}),
      sourceLessonId: lesson.id,
      createdAt: now,
      stage: 'shadow',
      runs: 0,
      independentPass: 0,
      independentFail: 0,
      consecutivePass: 0,
      origin: 'lesson',
      ...(typeof app.version === 'number' ? { appVersion: app.version } : {}),
      ...(catalogDigest(app) ? { scriptSha256: catalogDigest(app) } : {}),
      ...(lesson.sourceTaskId ? { sourceTaskId: lesson.sourceTaskId } : {}),
    },
  }
}

function normalizeObservedState(text: string | undefined): string {
  return normalizeSnapshotState(String(text ?? ''))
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
  if (skill.verifier.id === 'composite-steps') {
    // 组合技能由执行器逐步核验（只读回执契约 + 写/控制前后状态变化），单回执不能代表整体结果。
    return { status: 'unknown', reason: 'composite-verifier-requires-executor' }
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
  } else if (skill.commandAnchor?.length) {
    // 命令语义锚点守卫：示范指令常是整句多步任务，关键词重合不代表同一动作；
    // 写/控制契约必须与命令自身描述（剔除应用身份词后）有锚点重合，否则不命中（旧登记表同步后会补齐锚点）。
    const wanted = new Set(extractDeclarativeKeywords(stripAppIdentity(text, skill.commandIdentity ?? [])))
    if (!skill.commandAnchor.some(token => wanted.has(token))) return false
  }
  let keywordSource = text
  if (isParameterizedDeclarativeSkill(skill)) {
    // 槽位技能：先要求模板完整匹配（含槽位格式校验），再用回填静态值的示范原句做关键词覆盖判定。
    if (!bindDeclarativeSlots(skill, text)) return false
    keywordSource = renderDeclarativeSlotTemplate(skill) || text
  }
  const grams = extractDeclarativeKeywords(keywordSource)
  if (!grams.length || !skill.keywords.length) return false
  // 已存关键词同样按同义词规则归一，使旧登记表也能命中「开启/打开」等口语变体。
  const set = new Set(
    skill.keywords.flatMap(keyword => extractDeclarativeKeywords(normalizeDeclarativeSynonyms(keyword))),
  )
  if (!set.size) return false
  const hits = grams.filter(gram => set.has(gram)).length
  return hits / Math.min(grams.length, set.size) >= 0.6
}

/** 是否为多步骤组合技能（带 2 个以上步骤）。 */
export function isCompositeDeclarativeSkill(skill: Pick<DeclarativeSkill, 'steps'>): boolean {
  return Array.isArray(skill.steps) && skill.steps.length >= 2
}

/** 契约绑定的验证器版本是否过期（方案 §2.1）：存在版本号且与当前验证器版本不一致视为过期；旧数据缺版本保持兼容。 */
export function isDeclarativeVerifierStale(
  skill: Pick<DeclarativeSkill, 'verifier' | 'steps'>,
): boolean {
  const verifiers = [skill.verifier, ...(skill.steps ?? []).map(step => step.verifier)]
  return verifiers.some(verifier =>
    typeof verifier?.version === 'string'
    && Boolean(verifier.version.trim())
    && verifier.version !== DECLARATIVE_VERIFIER_VERSION)
}

/**
 * 是否允许在 requireReady 门禁下独立执行：ready 始终允许；
 * 迁移副本没有本地教师卡，允许 shadow 阶段在目标应用试探执行（仍走审批与独立前后观测验证）；
 * 组合技能来自已验收的多步示范，也允许 shadow 阶段逐步核验执行；连续通过后晋级 ready，失败进入 paused 后不再放行。
 * 验证器版本过期的契约（含任一步骤）不再放行，交回重新教学/同步重建。
 */
export function isDeclarativeExecutable(
  skill: Pick<DeclarativeSkill, 'stage' | 'origin' | 'steps' | 'verifier'>,
  options: { requireReady?: boolean } = {},
): boolean {
  if (isDeclarativeVerifierStale(skill)) return false
  if (!options.requireReady) return true
  if (skill.stage === 'ready') return true
  if (skill.stage !== 'shadow') return false
  return skill.origin === 'transfer' || isCompositeDeclarativeSkill(skill)
}

/** 执行前独立预测：应用作用域内唯一命中的声明式技能（不含组合）；多候选或无命中返回 undefined（不猜）。 */
export function predictDeclarativeSkill(
  instruction: string,
  appId: string,
  skills: readonly DeclarativeSkill[],
  options: { requireReady?: boolean } = {},
): DeclarativeSkill | undefined {
  const matched = skills.filter(skill =>
    !isCompositeDeclarativeSkill(skill)
    && isDeclarativeExecutable(skill, options)
    && skillAppMatches(skill, appId)
    && matchesDeclarativeSkill(instruction, skill))
  if (matched.length === 1) return matched[0]
  // 本地教师卡提取的契约优先于迁移副本（目标应用本地教学后可能同时存在两条同义契约）。
  const local = matched.filter(skill => skill.origin !== 'transfer' && skill.origin !== 'network')
  return local.length === 1 ? local[0] : undefined
}

/** 执行前独立预测：应用作用域内唯一命中的多步骤组合技能；多候选或无命中返回 undefined（不猜）。 */
export function predictDeclarativeComposition(
  instruction: string,
  appId: string,
  skills: readonly DeclarativeSkill[],
  options: { requireReady?: boolean } = {},
): DeclarativeSkill | undefined {
  const matched = skills.filter(skill =>
    isCompositeDeclarativeSkill(skill)
    && isDeclarativeExecutable(skill, options)
    && skillAppMatches(skill, appId)
    && matchesDeclarativeSkill(instruction, skill))
  if (matched.length === 1) return matched[0]
  // 与单步预测一致：本地教学提取的组合优先于迁移副本（目标应用重新教学后可能同时存在两条同义组合）。
  const local = matched.filter(skill => skill.origin !== 'transfer' && skill.origin !== 'network')
  return local.length === 1 ? local[0] : undefined
}

/**
 * 命中已暂停多步骤组合的指令：用于跳过单步直达（确定性/声明式/教师只读），交回会话重新教学，
 * 避免多步指令在组合暂停后只执行其中第一步造成半任务。
 */
export function blockedDeclarativeComposition(
  instruction: string,
  appId: string,
  skills: readonly DeclarativeSkill[],
): DeclarativeSkill | undefined {
  if (!appId) return undefined
  const blocked = skills.filter(skill =>
    isCompositeDeclarativeSkill(skill)
    && skill.stage === 'paused'
    && skillAppMatches(skill, appId)
    && matchesDeclarativeSkill(instruction, skill))
  return blocked.length
    ? blocked.sort((a, b) => (b.lastUsedAt ?? 0) - (a.lastUsedAt ?? 0))[0]
    : undefined
}

export interface DeclarativeCapabilitySummary {
  total: number
  byStage: Record<DeclarativeStage, number>
  byRisk: Record<DeclarativeSkillRisk, number>
  lesson: number
  transfer: number
  composite: number
  /** 带参数化槽位的只读技能数。 */
  parameterized: number
  runs: number
  independentPass: number
  independentFail: number
  /** 独立验收通过率（0..1，无运行记录时为 0）。 */
  passRate: number
  /** 一次教学复用率（方案 §7）：首次教学后的下一次独立请求结果与尚无后续请求数。 */
  firstReuse: {
    observed: number
    success: number
    failed: number
    pending: number
    /** success / observed；尚无后续请求时为 null。 */
    rate: number | null
  }
}

/** 声明式技能能力构成摘要（纯函数）：按阶段/风险/来源/组合与独立通过率盘点当前自创技能能力。 */
export function summarizeDeclarativeCapability(skills: readonly DeclarativeSkill[]): DeclarativeCapabilitySummary {
  const byStage: Record<DeclarativeStage, number> = { shadow: 0, ready: 0, paused: 0 }
  const byRisk: Record<DeclarativeSkillRisk, number> = { read: 0, control: 0, write: 0 }
  let lesson = 0
  let transfer = 0
  let composite = 0
  let parameterized = 0
  let runs = 0
  let independentPass = 0
  let independentFail = 0
  let reuseSuccess = 0
  let reuseFailed = 0
  for (const skill of skills) {
    byStage[skill.stage] += 1
    byRisk[skill.risk] += 1
    if (skill.origin === 'transfer') transfer += 1
    else lesson += 1
    if (isCompositeDeclarativeSkill(skill)) composite += 1
    if (isParameterizedDeclarativeSkill(skill)) parameterized += 1
    runs += skill.runs
    independentPass += skill.independentPass
    independentFail += skill.independentFail
    if (skill.firstReuseOutcome === 'success') reuseSuccess += 1
    else if (skill.firstReuseOutcome === 'fail') reuseFailed += 1
  }
  const reuseObserved = reuseSuccess + reuseFailed
  return {
    total: skills.length,
    byStage,
    byRisk,
    lesson,
    transfer,
    composite,
    parameterized,
    runs,
    independentPass,
    independentFail,
    passRate: runs > 0 ? independentPass / runs : 0,
    firstReuse: {
      observed: reuseObserved,
      success: reuseSuccess,
      failed: reuseFailed,
      pending: skills.length - reuseObserved,
      rate: reuseObserved > 0 ? reuseSuccess / reuseObserved : null,
    },
  }
}

/** 跨应用迁移时禁止复制的应用专属命令/参数：聊天、会话、联系人语义因应用而异。 */
const APP_SPECIFIC_COMMAND_RE = /(?:^|[-_])(?:chat|message|msg|conversation|contact|friend|group)(?:$|[-_])|会话|聊天|消息/i

export interface DeclarativeTransferResult {
  skill?: DeclarativeSkill
  rejected?:
    | 'same-app'
    | 'source-not-ready'
    | 'app-specific-command'
    | 'target-command-missing'
    | 'target-risk-mismatch'
}

/** 跨应用迁移资格：非聊天/会话类命令、无规范会话名、参数不含应用专属键。 */
export function isTransferableDeclarativeSkill(
  source: Pick<DeclarativeSkill, 'command' | 'args' | 'verifier'>,
): boolean {
  if (source.verifier.canonicalChat) return false
  if (APP_SPECIFIC_COMMAND_RE.test(source.command)) return false
  return !Object.keys(source.args).some(key => APP_SPECIFIC_ARG_KEYS.has(key.toLowerCase()))
}

/**
 * 技能绑定的窗口 CLI 脚本是否已过期：版本不同，或双方都有脚本摘要且内容不一致（同版本号脚本改写也能识别）；
 * 任一侧缺版本/摘要保持兼容（不静默作废存量契约）。
 */
export function isDeclarativeVersionStale(
  skill: Pick<DeclarativeSkill, 'appVersion' | 'scriptSha256'>,
  appVersion?: number,
  scriptSha256?: string,
): boolean {
  if (typeof skill.appVersion === 'number' && typeof appVersion === 'number' && skill.appVersion !== appVersion) {
    return true
  }
  const bound = skill.scriptSha256?.trim().toLowerCase()
  const current = scriptSha256?.trim().toLowerCase()
  return Boolean(bound && current && bound !== current)
}

/** 目标命令解析：内置只读 inspect 对任意窗口可用（即使专用应用清单未声明），其余命令须在目标应用目录登记。 */
function targetCommandSpec(command: string, targetApp: DeclarativeCatalogApp) {
  return targetApp.commands.find(item => item.name === command)
    ?? (command === 'inspect' ? GENERIC_INSPECT_COMMAND : undefined)
}

function stepTransferRejection(
  step: DeclarativeStep,
  targetApp: DeclarativeCatalogApp,
): DeclarativeTransferResult['rejected'] | undefined {
  if (!isTransferableDeclarativeSkill({ command: step.command, args: step.args, verifier: step.verifier })) {
    return 'app-specific-command'
  }
  const spec = targetCommandSpec(step.command, targetApp)
  if (!spec) return 'target-command-missing'
  if (catalogRisk(spec.risk) !== step.risk) return 'target-risk-mismatch'
  return undefined
}

function transferRejection(
  source: DeclarativeSkill,
  targetApp: DeclarativeCatalogApp,
): DeclarativeTransferResult['rejected'] | undefined {
  if (!targetApp.id) return 'target-command-missing'
  if (skillAppMatches(source, targetApp.id)) return 'same-app'
  if (source.stage !== 'ready') return 'source-not-ready'
  // 多步骤组合迁移：要求目标应用目录对每一步都存在同名且同风险的命令，且没有应用专属聊天步骤。
  if (isCompositeDeclarativeSkill(source)) {
    for (const step of source.steps ?? []) {
      const rejected = stepTransferRejection(step, targetApp)
      if (rejected) return rejected
    }
    return undefined
  }
  if (!isTransferableDeclarativeSkill(source)) return 'app-specific-command'
  const spec = targetCommandSpec(source.command, targetApp)
  if (!spec) return 'target-command-missing'
  if (catalogRisk(spec.risk) !== source.risk) return 'target-risk-mismatch'
  return undefined
}

/**
 * 把源应用的已晋级声明式技能迁移为目标应用的副本：
 * 要求目标应用目录存在同名且风险一致的命令、命令语义不绑定具体应用（非聊天会话类）；
 * 迁移副本从 shadow 重新开始独立验收，不继承源技能的通过记录。
 */
export function transferDeclarativeSkillToApp(
  source: DeclarativeSkill,
  targetApp: DeclarativeCatalogApp,
  now = Date.now(),
): DeclarativeTransferResult {
  const rejected = transferRejection(source, targetApp)
  if (rejected) return { rejected }
  const id = `declarative:transfer:${targetApp.id}:${source.command}:${stableHash(`${source.id}\n${targetApp.id}`)}`
  const base = {
    id,
    version: 1,
    appId: targetApp.id,
    command: source.command,
    keywords: [...source.keywords],
    sourceLessonId: source.sourceLessonId,
    createdAt: now,
    stage: 'shadow' as const,
    runs: 0,
    independentPass: 0,
    independentFail: 0,
    consecutivePass: 0,
    origin: 'transfer' as const,
    transferredFrom: source.id,
    transferredFromAppId: source.appId,
    ...(source.sourceTaskId ? { sourceTaskId: source.sourceTaskId } : {}),
    ...(typeof targetApp.version === 'number' ? { appVersion: targetApp.version } : {}),
    ...(catalogDigest(targetApp) ? { scriptSha256: catalogDigest(targetApp) } : {}),
  }
  // 参数槽位属于应用无关契约（方案 §6）：迁移副本保留槽位与模板，避免把源应用示范的静态参数
  // 带进目标应用后在换参数指令上执行旧参数；同族命令参数名一致由迁移资格（同命令/同风险）保证。
  const slotLayer = source.slots && source.slotTemplate && isParameterizedDeclarativeSkill(source)
    ? { slots: { ...source.slots }, slotTemplate: source.slotTemplate }
    : {}
  // 迁移副本按目标应用的命令描述重新绑定动作锚点与身份串（不沿用源应用的身份/描述）。
  const targetIdentity = appIdentityStrings(targetApp)
  const anchorLayer = (commands: string[]) => {
    const anchor = [...new Set(commands.flatMap(name => {
      const spec = targetApp.commands.find(item => item.name === name)
      return spec ? commandAnchorTokens(spec, targetApp) : []
    }))]
    return {
      ...(anchor.length ? { commandAnchor: anchor } : {}),
      ...(targetIdentity.length ? { commandIdentity: targetIdentity } : {}),
    }
  }
  if (isCompositeDeclarativeSkill(source)) {
    const steps: DeclarativeStep[] = (source.steps ?? []).map(step => ({
      command: step.command,
      args: { ...step.args },
      risk: step.risk,
      // 迁移副本在目标应用重新绑定当前验证器版本（不沿用源契约可能残留的旧版本号）。
      verifier: { ...step.verifier, version: DECLARATIVE_VERIFIER_VERSION },
    }))
    return {
      skill: {
        ...base,
        args: {},
        risk: aggregateDeclarativeRisk(steps.map(step => step.risk)),
        verifier: { id: 'composite-steps', version: DECLARATIVE_VERIFIER_VERSION },
        steps,
        ...slotLayer,
        ...anchorLayer(steps.map(step => step.command)),
      },
    }
  }
  return {
    skill: {
      ...base,
      args: { ...source.args },
      risk: source.risk,
      verifier: { ...source.verifier, version: DECLARATIVE_VERIFIER_VERSION },
      ...slotLayer,
      ...anchorLayer([source.command]),
    },
  }
}

/** 在其它应用的已晋级 ready 技能中寻找可迁移的唯一源技能；多候选或不可迁移返回 undefined（不猜）。 */
export function findTransferSource(
  instruction: string,
  targetApp: DeclarativeCatalogApp,
  skills: readonly DeclarativeSkill[],
): DeclarativeSkill | undefined {
  const matched = skills.filter(skill =>
    !isDeclarativeVerifierStale(skill)
    && !transferRejection(skill, targetApp)
    && matchesDeclarativeSkill(instruction, skill))
  return matched.length === 1 ? matched[0] : undefined
}

/**
 * 登记迁移副本（幂等）：已有同源迁移记录且目标脚本版本一致时直接返回现有条目（保留独立验收生命周期）；
 * 目标脚本版本变化时旧副本失效，按新版本重新生成并重置为 shadow 重新验收。
 */
export function registerTransferredDeclarativeSkill(
  source: DeclarativeSkill,
  targetApp: DeclarativeCatalogApp,
  now = Date.now(),
): DeclarativeSkill | undefined {
  if (isDeclarativeVerifierStale(source)) return undefined
  const skills = readDeclarativeSkills()
  const targetVersion = typeof targetApp.version === 'number' ? targetApp.version : undefined
  const existing = skills.find(skill =>
    skill.transferredFrom === source.id && skillAppMatches(skill, targetApp.id))
  const targetDigest = catalogDigest(targetApp)
  const digestCompatible = !existing?.scriptSha256 || !targetDigest || existing.scriptSha256 === targetDigest
  if (existing && existing.appVersion === targetVersion && digestCompatible && !isDeclarativeVerifierStale(existing)) {
    return existing
  }
  const { skill } = transferDeclarativeSkillToApp(source, targetApp, now)
  if (!skill) return undefined
  if (existing) skills[skills.indexOf(existing)] = skill
  else skills.push(skill)
  const sameApp = skills.filter(item => item.appId === skill.appId)
  if (sameApp.length > DECLARATIVE_SKILL_MAX_PER_APP) {
    const keep = new Set(sameApp.slice(-DECLARATIVE_SKILL_MAX_PER_APP).map(item => item.id))
    writeDeclarativeSkills(skills.filter(item => item.appId !== skill.appId || keep.has(item.id)))
  } else {
    writeDeclarativeSkills(skills)
  }
  return skill
}

function isStoredSkill(value: unknown): value is DeclarativeSkill {
  if (!value || typeof value !== 'object') return false
  const item = value as Partial<DeclarativeSkill>
  return typeof item.id === 'string' && typeof item.appId === 'string' && typeof item.command === 'string'
    && typeof item.version === 'number'
    && Boolean(item.verifier && typeof item.verifier.id === 'string')
    && Array.isArray(item.keywords)
}

function normalizeSteps(raw: unknown): DeclarativeStep[] | undefined {
  if (!Array.isArray(raw)) return undefined
  const steps = raw.filter((step): step is DeclarativeStep => {
    const item = step as Partial<DeclarativeStep> | null | undefined
    return Boolean(item && typeof item === 'object'
      && typeof item.command === 'string' && item.command.trim()
      && item.args && typeof item.args === 'object'
      && (item.risk === 'read' || item.risk === 'control' || item.risk === 'write')
      && item.verifier && typeof item.verifier.id === 'string')
  })
  return steps.length ? steps : undefined
}

function normalizeStoredSkill(skill: DeclarativeSkill): DeclarativeSkill {
  const steps = normalizeSteps(skill.steps)
  const next: DeclarativeSkill = {
    ...skill,
    args: skill.args && typeof skill.args === 'object' && !Array.isArray(skill.args) ? skill.args : {},
    ...(skill.steps !== undefined ? { steps } : {}),
    stage: skill.stage === 'ready' || skill.stage === 'paused' ? skill.stage : 'shadow',
    runs: Number.isFinite(skill.runs) ? Math.max(0, skill.runs) : 0,
    independentPass: Number.isFinite(skill.independentPass) ? Math.max(0, skill.independentPass) : 0,
    independentFail: Number.isFinite(skill.independentFail) ? Math.max(0, skill.independentFail) : 0,
    consecutivePass: Number.isFinite(skill.consecutivePass) ? Math.max(0, skill.consecutivePass) : 0,
  }
  // 槽位契约完整性校验：槽位键必须在静态参数内、类型合法、模板含对应占位；损坏则丢弃槽位层退回静态参数技能。
  // 单步技能只允许只读技能带槽位；组合技能只允许指向只读步骤参数的 s{i}_{key} 槽位（写/控制步骤保持静态）。
  const slots = skill.slots
  const template = typeof skill.slotTemplate === 'string' ? skill.slotTemplate.trim() : ''
  let validSlots: Record<string, DeclarativeSlotType> | undefined
  const composite = isCompositeDeclarativeSkill(next)
  const slotAllowed = composite || skill.risk === 'read'
  if (slotAllowed && slots && typeof slots === 'object' && !Array.isArray(slots) && template) {
    const candidate: Record<string, DeclarativeSlotType> = {}
    let valid = true
    for (const [key, value] of Object.entries(slots as Record<string, unknown>)) {
      if (value !== 'number' && value !== 'quoted') { valid = false; break }
      if (!template.includes(`{${key}}`)) { valid = false; break }
      if (composite) {
        const parsed = parseCompositionSlotKey(key)
        const step = parsed ? next.steps?.[parsed.stepIndex] : undefined
        if (!parsed || !step || step.risk !== 'read' || !(parsed.argKey in step.args)
          || SLOT_EXCLUDED_ARG_KEYS.has(parsed.argKey.toLowerCase())) { valid = false; break }
        candidate[key] = value
        continue
      }
      if (!(key in next.args) || SLOT_EXCLUDED_ARG_KEYS.has(key.toLowerCase())) { valid = false; break }
      candidate[key] = value
    }
    if (valid && Object.keys(candidate).length) validSlots = candidate
  }
  if (validSlots) {
    next.slots = validSlots
    next.slotTemplate = template
  } else {
    delete next.slots
    delete next.slotTemplate
  }
  if (next.firstReuseOutcome !== 'success' && next.firstReuseOutcome !== 'fail') {
    delete next.firstReuseOutcome
    delete next.firstReuseAt
  }
  return next
}

export function readDeclarativeSkills(): DeclarativeSkill[] {
  try {
    if (typeof localStorage === 'undefined') return []
    const raw = localStorage.getItem(DECLARATIVE_SKILLS_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw) as DeclarativeSkillStoreFile
    if (!Array.isArray(parsed?.skills)) return []
    return parsed.skills.filter(isStoredSkill).map(normalizeStoredSkill)
      // 组合技能要求至少两步有效步骤；损坏/缺步骤的组合契约直接丢弃，避免被误当单步技能预测。
      .filter(skill => skill.verifier.id !== 'composite-steps' || isCompositeDeclarativeSkill(skill))
      // 旧数据兼容：写/控制契约或组合步骤携带字面自由文本参数时丢弃（长期契约不保存原始写入文本）。
      .filter(skill => !hasStoredLiteralFreeText(skill))
      .slice(-DECLARATIVE_SKILL_MAX)
  } catch {
    return []
  }
}

/**
 * 独立验收结果回写声明式技能生命周期：连续通过晋级/恢复 ready，任一失败暂停待重教。
 * options.teach=true 表示本次是「首次/重新教学」的通过回写（不算后续独立请求），
 * 否则第一笔非教学结果冻结为一次教学复用观测（firstReuseOutcome，后续结果不覆盖）。
 */
export function applyDeclarativeOutcome(
  current: DeclarativeSkill,
  verified: boolean,
  now = Date.now(),
  reason?: string,
  options: { teach?: boolean } = {},
): DeclarativeSkill {
  const firstReuseObserved = !options.teach && current.firstReuseOutcome === undefined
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
    // 失败记录原因供诊断/重教定位（无新原因时保留旧原因）；恢复通过后清除失败标记。
    lastFailReason: verified ? undefined : (reason?.trim().slice(0, 120) || current.lastFailReason),
    lastFailAt: verified ? undefined : now,
    ...(firstReuseObserved
      ? { firstReuseOutcome: verified ? 'success' as const : 'fail' as const, firstReuseAt: now }
      : {}),
  }
}

export function recordDeclarativeSkillOutcome(
  skillId: string,
  verified: boolean,
  now = Date.now(),
  reason?: string,
  options?: { teach?: boolean },
): DeclarativeSkill | undefined {
  const skills = readDeclarativeSkills()
  const index = skills.findIndex(skill => skill.id === skillId)
  if (index < 0) return undefined
  const next = applyDeclarativeOutcome(skills[index], verified, now, reason, options)
  skills[index] = next
  writeDeclarativeSkills(skills)
  return next
}

/**
 * 清理来源教师卡已过期（脚本版本升级后旧示范失效）的本地派生声明式契约：
 * 只移除来源课程 id 集合命中的非迁移副本（迁移副本独立验收、不随源课程失效），无命中不写存储。
 */
export function removeDeclarativeSkillsForSourceLessons(sourceLessonIds: Iterable<string>): number {
  const ids = new Set([...sourceLessonIds].map(id => String(id ?? '').trim()).filter(Boolean))
  if (!ids.size) return 0
  const skills = readDeclarativeSkills()
  const kept = skills.filter(skill => skill.origin === 'transfer' || !ids.has(skill.sourceLessonId))
  const removed = skills.length - kept.length
  if (removed > 0) writeDeclarativeSkills(kept)
  return removed
}

/** 教师卡命中/快速验收通过时，按来源课程回写所有派生声明式契约的独立通过（推动自动晋级）。 */
export function recordDeclarativeOutcomeForSourceLesson(
  sourceLessonId: string,
  verified: boolean,
  now = Date.now(),
  reason?: string,
  options?: { teach?: boolean },
): number {
  if (!sourceLessonId) return 0
  const skills = readDeclarativeSkills()
  // 组合技能 sourceLessonId 为各步「app|command」以 + 连接；单个步骤课程失败时同步暂停派生组合，
  // 避免某一步教师卡复用失败后整条组合仍按 ready 直达；正向命中只回写直接来源契约（不凭单步成功晋升整条组合）。
  const lessonParts = sourceLessonId.split('|')
  const componentKey = lessonParts.length >= 2 ? `${lessonParts[0]}|${lessonParts[1]}` : ''
  let updated = 0
  for (let i = 0; i < skills.length; i += 1) {
    const exact = skills[i].sourceLessonId === sourceLessonId
    const componentFailure = !exact && !verified && Boolean(componentKey)
      && isCompositeDeclarativeSkill(skills[i])
      && skills[i].sourceLessonId.split('+').includes(componentKey)
    if (!exact && !componentFailure) continue
    // 迁移副本只能在目标应用经自身执行独立验收晋级；源应用教师卡命中不得回写迁移副本，避免跨应用虚假通过。
    if (skills[i].origin === 'transfer') continue
    skills[i] = applyDeclarativeOutcome(skills[i], componentFailure ? false : verified, now, reason, options)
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

/**
 * 撤销样本时移除派生声明式契约（方案 §4.2：撤销样本与派生项）：
 * 命中最近产出任务 ID（sourceTaskId）或来源已被移除的教师卡 id（sourceLessonId）的契约全部删除
 * （含迁移副本/组合），返回移除数量；无命中不写存储。
 */
export function removeDeclarativeSkillsForTask(
  taskId: string,
  sourceLessonIds: Iterable<string> = [],
): number {
  const normalized = String(taskId ?? '').trim()
  const lessonIds = new Set(Array.from(sourceLessonIds).filter(Boolean))
  if (!normalized && !lessonIds.size) return 0
  const skills = readDeclarativeSkills()
  if (!skills.length) return 0
  const kept = skills.filter(skill => {
    if (normalized && skill.sourceTaskId === normalized) return false
    if (skill.sourceLessonId && lessonIds.has(skill.sourceLessonId)) return false
    return true
  })
  const removed = skills.length - kept.length
  if (removed > 0) writeDeclarativeSkills(kept)
  return removed
}

/** 自动提取入口：教师示范卡保存/直连成功后编译并合并进声明式技能登记表。 */
export function registerDeclarativeSkillFromLesson(
  lesson: DeclarativeLessonSource,
  app: DeclarativeCatalogApp,
  now = Date.now(),
): DeclarativeSkill | undefined {
  const { skill } = compileDeclarativeSkillFromLesson(lesson, app, now)
  if (!skill) return undefined
  const skills = readDeclarativeSkills()
  const existing = skills.findIndex(item => item.id === skill.id)
  let saved = skill
  if (existing >= 0) {
    const previous = skills[existing]
    // 底层窗口 CLI 脚本版本变化：旧契约的独立通过记录不再有效，重置为 shadow 重新验收；同版本合并保留生命周期。
    const versionChanged = typeof skill.appVersion === 'number'
      && typeof previous.appVersion === 'number'
      && skill.appVersion !== previous.appVersion
    // 同版本号下脚本内容摘要变化也视为新脚本，不得沿用旧脚本下的通过统计。
    const scriptChanged = Boolean(previous.scriptSha256 && skill.scriptSha256 && previous.scriptSha256 !== skill.scriptSha256)
    // 验证器版本过期后重新登记：验证语义已变化，不得继承旧版本的可信度统计（方案 §2.1）。
    const invalidated = versionChanged || scriptChanged || isDeclarativeVerifierStale(previous)
    saved = invalidated
      ? { ...skill, version: previous.version, createdAt: previous.createdAt }
      : {
          ...skill,
          version: previous.version,
          createdAt: previous.createdAt,
          stage: previous.stage,
          runs: previous.runs,
          independentPass: previous.independentPass,
          independentFail: previous.independentFail,
          consecutivePass: previous.consecutivePass,
          ...(previous.lastUsedAt ? { lastUsedAt: previous.lastUsedAt } : {}),
          // 同版本重复登记（每次同步教师卡或重新教学都会走到这里）必须保留观测类字段，
          // 否则失败归因与一次教学复用观测会被同步刷新悄悄清空。
          ...(previous.lastFailReason ? { lastFailReason: previous.lastFailReason } : {}),
          ...(typeof previous.lastFailAt === 'number' ? { lastFailAt: previous.lastFailAt } : {}),
          ...(previous.firstReuseOutcome ? { firstReuseOutcome: previous.firstReuseOutcome } : {}),
          ...(typeof previous.firstReuseAt === 'number' ? { firstReuseAt: previous.firstReuseAt } : {}),
          ...(!skill.sourceTaskId && previous.sourceTaskId ? { sourceTaskId: previous.sourceTaskId } : {}),
        }
    skills[existing] = saved
  } else {
    skills.push(skill)
  }
  const sameApp = skills.filter(item => item.appId === skill.appId)
  if (sameApp.length > DECLARATIVE_SKILL_MAX_PER_APP) {
    const keep = new Set(sameApp.slice(-DECLARATIVE_SKILL_MAX_PER_APP).map(item => item.id))
    const trimmed = skills.filter(item => item.appId !== skill.appId || keep.has(item.id))
    writeDeclarativeSkills(trimmed)
    return saved
  }
  writeDeclarativeSkills(skills)
  return saved
}

function aggregateDeclarativeRisk(risks: DeclarativeSkillRisk[]): DeclarativeSkillRisk {
  if (risks.includes('write')) return 'write'
  if (risks.includes('control')) return 'control'
  return 'read'
}

/**
 * 多步骤组合自动提取：把一次成功教学里的连续窗口 CLI 调用编译为组合技能。
 * 要求 2–4 个不同命令、全部在命令目录登记且参数为静态值（无占位符/无 chat 会话参数）、至少含一个写/控制步骤；
 * 每步风险与验证器分别从目录解析，组合整体使用 `composite-steps` 验证器由执行器逐步核验。
 */
export function compileDeclarativeCompositionFromSteps(
  source: DeclarativeCompositionSource,
  app: DeclarativeCatalogApp,
  now = Date.now(),
): DeclarativeCompileResult {
  const instruction = String(source.instruction ?? '').trim()
  if (!instruction) return { rejected: 'empty-instruction' }
  if (source.appId !== app.id) return { rejected: 'app-mismatch' }
  const rawSteps = Array.isArray(source.steps) ? source.steps : []
  if (rawSteps.length < 2) return { rejected: 'too-few-steps' }
  if (rawSteps.length > DECLARATIVE_COMPOSITION_MAX_STEPS) return { rejected: 'too-many-steps' }
  const steps: DeclarativeStep[] = []
  const names = new Set<string>()
  for (const raw of rawSteps) {
    const command = String(raw?.command ?? '').trim()
    if (!command) return { rejected: 'unknown-command' }
    if (names.has(command)) return { rejected: 'duplicate-step-command' }
    names.add(command)
    const spec = app.commands.find(item => item.name === command)
    if (!spec) return { rejected: 'unknown-command' }
    if (/\bchat\b/i.test(spec.usage)) return { rejected: 'chat-step-unsupported' }
    const args = sanitizeArgs(raw.args ?? {})
    if (!args) return { rejected: 'invalid-args' }
    if (typeof args.chat === 'string' && args.chat.trim()) return { rejected: 'chat-step-unsupported' }
    const stepRisk = catalogRisk(spec.risk)
    if (hasLiteralFreeTextArg(stepRisk, args)) return { rejected: 'free-text-arg' }
    steps.push({
      command,
      args,
      risk: stepRisk,
      verifier: {
        id: stepRisk === 'read' ? 'teacher-read-contract' : 'pre-post-state-changed',
        version: DECLARATIVE_VERIFIER_VERSION,
      },
    })
  }
  const risk = aggregateDeclarativeRisk(steps.map(step => step.risk))
  if (risk === 'read') return { rejected: 'read-only-composition-unsupported' }
  const keywords = extractDeclarativeKeywords(instruction)
  if (!keywords.length) return { rejected: 'no-keywords' }
  // 组合锚点：各步骤命令自身语义锚点的并集（同样剔除应用身份词与通用模板词）。
  const commandAnchor = [...new Set(steps.flatMap(step => {
    const spec = app.commands.find(item => item.name === step.command)
    return spec ? commandAnchorTokens(spec, app) : []
  }))]
  const commandIdentity = appIdentityStrings(app)
  // 组合参数槽位（只读步骤）：模板与单步一致，写/控制步骤保持静态参数。
  const slotInference = inferCompositionSlots(instruction, steps)
  const id = `declarative:composite:${app.id}:${stableHash(`${instruction}\n${JSON.stringify(steps.map(step => [step.command, step.args]))}`)}`
  return {
    skill: {
      id,
      version: 1,
      appId: app.id,
      command: steps.map(step => step.command).join('+'),
      args: {},
      risk,
      verifier: { id: 'composite-steps', version: DECLARATIVE_VERIFIER_VERSION },
      steps,
      ...(slotInference ? { slots: slotInference.slots, slotTemplate: slotInference.slotTemplate } : {}),
      keywords,
      ...(commandAnchor.length ? { commandAnchor } : {}),
      ...(commandIdentity.length ? { commandIdentity } : {}),
      sourceLessonId: source.sourceLessonId,
      createdAt: now,
      stage: 'shadow',
      runs: 0,
      independentPass: 0,
      independentFail: 0,
      consecutivePass: 0,
      origin: 'lesson',
      ...(typeof app.version === 'number' ? { appVersion: app.version } : {}),
      ...(catalogDigest(app) ? { scriptSha256: catalogDigest(app) } : {}),
      ...(source.sourceTaskId ? { sourceTaskId: source.sourceTaskId } : {}),
    },
  }
}

/** 登记多步骤组合技能（同 id 合并保留既有生命周期；按应用上限裁剪）。 */
export function registerDeclarativeCompositionFromSteps(
  source: DeclarativeCompositionSource,
  app: DeclarativeCatalogApp,
  now = Date.now(),
): DeclarativeSkill | undefined {
  const { skill } = compileDeclarativeCompositionFromSteps(source, app, now)
  if (!skill) return undefined
  const skills = readDeclarativeSkills()
  const existing = skills.findIndex(item => item.id === skill.id)
  let saved = skill
  if (existing >= 0) {
    const previous = skills[existing]
    const versionChanged = typeof skill.appVersion === 'number'
      && typeof previous.appVersion === 'number'
      && skill.appVersion !== previous.appVersion
    // 同版本号下脚本内容摘要变化也视为新脚本，不得沿用旧脚本下的通过统计。
    const scriptChanged = Boolean(previous.scriptSha256 && skill.scriptSha256 && previous.scriptSha256 !== skill.scriptSha256)
    // 与单步一致：脚本版本/摘要变化或旧契约验证器版本过期时重置生命周期与可信度统计。
    const invalidated = versionChanged || scriptChanged || isDeclarativeVerifierStale(previous)
    saved = invalidated
      ? { ...skill, version: previous.version, createdAt: previous.createdAt }
      : {
          ...skill,
          version: previous.version,
          createdAt: previous.createdAt,
          stage: previous.stage,
          runs: previous.runs,
          independentPass: previous.independentPass,
          independentFail: previous.independentFail,
          consecutivePass: previous.consecutivePass,
          ...(previous.lastUsedAt ? { lastUsedAt: previous.lastUsedAt } : {}),
          // 与单步登记一致：同版本合并保留失败归因与一次教学复用观测。
          ...(previous.lastFailReason ? { lastFailReason: previous.lastFailReason } : {}),
          ...(typeof previous.lastFailAt === 'number' ? { lastFailAt: previous.lastFailAt } : {}),
          ...(previous.firstReuseOutcome ? { firstReuseOutcome: previous.firstReuseOutcome } : {}),
          ...(typeof previous.firstReuseAt === 'number' ? { firstReuseAt: previous.firstReuseAt } : {}),
          ...(!skill.sourceTaskId && previous.sourceTaskId ? { sourceTaskId: previous.sourceTaskId } : {}),
        }
    skills[existing] = saved
  } else {
    skills.push(skill)
  }
  const sameApp = skills.filter(item => item.appId === skill.appId)
  const kept = sameApp.length > DECLARATIVE_SKILL_MAX_PER_APP
    ? skills.filter(item => item.appId !== skill.appId
      || new Set(sameApp.slice(-DECLARATIVE_SKILL_MAX_PER_APP).map(item => item.id)).has(item.id))
    : skills
  writeDeclarativeSkills(kept)
  return saved
}

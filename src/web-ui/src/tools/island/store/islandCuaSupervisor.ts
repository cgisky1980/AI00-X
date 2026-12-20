/**
 * 产品内自我优化监督器（纯 TypeScript，无外部脚本 / 无 Python）。
 *
 * 目标（对齐 2026-12-20 架构优化方案）：
 * - 每次 CUA 运行结束自动聚合证据与影子统计（按技能版本），不再依赖外部脚本离线扫遥测；
 * - 确定性技能影子阶段累计足够样本且零误绑定/零证据缺口后自动晋级 ready（供后续直达执行开关使用）；
 * - 任一误绑定立即暂停该技能版本（安全优先）；证据缺口阻止晋级，等待独立观测/验证器补齐；
 * - 阶段变化或固定周期产出 supervisor 遥测摘要，可被看板/后续训练直接消费。
 */

export type SkillStage = 'shadow' | 'ready' | 'paused'

export interface SkillSupervisorState {
  skillId: string
  skillVersion: number
  stage: SkillStage
  runs: number
  wouldBind: number
  independentPass: number
  independentFail: number
  independentUnknown: number
  bindingMismatch: number
  evidenceGap: number
  lastRunAt: number
  promotedAt?: number
  pausedReason?: string
}

export interface EvidenceSupervisorTotals {
  runs: number
  verified: number
  eligibleForTraining: number
  evidenceKinds: Record<string, number>
  failureStages: Record<string, number>
  lastRunAt: number
}

export interface SupervisorState {
  version: 1
  skills: Record<string, SkillSupervisorState>
  totals: EvidenceSupervisorTotals
  /** P2 失败驱动教学队列：按 应用|动作|失败阶段|原因码 聚合（不存用户文本）。 */
  teaching: Record<string, TeachingGap>
  updatedAt: number
}

export interface TeachingGap {
  key: string
  appId: string
  action: string
  failureStage: string
  reason: string
  count: number
  lastAt: number
  /** 已为该缺口安排过的自动修复尝试次数（同一版本同一缺口不无限重排）。 */
  attempts?: number
  lastAttemptAt?: number
  /** 连续两次修补后暂停自动教学至该时间（毫秒时间戳）。 */
  pausedUntil?: number
}

export interface SupervisorRunInput {
  outcome: string
  evidenceKind?: string
  eligibleForTraining?: boolean
  failureStage?: string
  reason?: string
  appId?: string
  action?: string
  localTextOnly?: boolean
  at: number
  shadow?: {
    skillId: string
    skillVersion: number
    wouldBind: boolean
    wouldSkipGeneration: boolean
    independentVerify: 'pass' | 'fail' | 'unknown'
    bindingMismatch: boolean
    evidenceGap: boolean
  }
}

export interface SupervisorUpdate {
  state: SupervisorState
  promoted: string[]
  paused: string[]
  /** 本轮达到重复失败阈值（count=3）的教学缺口 key。 */
  urgentGaps: string[]
}

/** 影子晋级阈值：样本足够、零误绑定、零证据缺口、独立验证通过率达标才进入 ready。 */
export const SKILL_PROMOTION_GATE = {
  minWouldBind: 5,
  maxMismatch: 0,
  maxEvidenceGap: 0,
  minPassRate: 0.9,
} as const

export const SUPERVISOR_STORAGE_KEY = 'ai00-x:cua-skill-supervisor'
export const SUPERVISOR_VERSION = 1 as const

export function createSupervisorState(): SupervisorState {
  return {
    version: SUPERVISOR_VERSION,
    skills: {},
    totals: {
      runs: 0,
      verified: 0,
      eligibleForTraining: 0,
      evidenceKinds: {},
      failureStages: {},
      lastRunAt: 0,
    },
    teaching: {},
    updatedAt: 0,
  }
}

const MAX_TEACHING_GAPS = 40
const URGENT_GAP_COUNT = 3

/** 把错误文案归一为稳定原因码（便于跨轮聚合教学缺口，不保存原文）。 */
export function normalizeGapReason(reason: string | undefined): string {
  const text = String(reason ?? '').trim()
  if (!text) return 'unknown'
  if (/the user rejected tool|user rejected|rejected by user|approval.*reject/i.test(text)) return 'approval-rejected'
  if (/timeout|timed out|超时/i.test(text)) return 'timeout'
  if (/未找到|没有找到|找不到|not found/i.test(text)) return 'not-found'
  if (/未识别|无法唯一识别|ambiguous/i.test(text)) return 'ambiguous-target'
  if (/failed|失败|error|错误/i.test(text)) return 'tool-error'
  const ascii = text.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '')
  return ascii.slice(0, 32) || 'other'
}

function bump(map: Record<string, number>, key: string): void {
  map[key] = (map[key] ?? 0) + 1
}

export function skillKey(skillId: string, skillVersion: number): string {
  return `${skillId}@${skillVersion}`
}

function evaluatePromotion(skill: SkillSupervisorState): boolean {
  if (skill.stage !== 'shadow') return false
  if (skill.wouldBind < SKILL_PROMOTION_GATE.minWouldBind) return false
  if (skill.bindingMismatch > SKILL_PROMOTION_GATE.maxMismatch) return false
  if (skill.evidenceGap > SKILL_PROMOTION_GATE.maxEvidenceGap) return false
  const passRate = skill.wouldBind > 0 ? skill.independentPass / skill.wouldBind : 0
  return passRate >= SKILL_PROMOTION_GATE.minPassRate
}

/**
 * 应用一次运行结果到监督状态（纯函数）：聚合证据分布与技能影子计数，并按门槛自动晋级/暂停。
 * 安全优先：任何新的 bindingMismatch 都会把技能版本从 shadow/ready 直接 pause（不自动恢复，
 * 需后续人工/版本升级重新引入）。
 */
export function applySupervisorRun(
  previous: SupervisorState | undefined,
  input: SupervisorRunInput,
): SupervisorUpdate {
  const base = previous && previous.version === SUPERVISOR_VERSION ? previous : createSupervisorState()
  const state: SupervisorState = {
    version: SUPERVISOR_VERSION,
    skills: { ...base.skills },
    totals: {
      ...base.totals,
      evidenceKinds: { ...base.totals.evidenceKinds },
      failureStages: { ...base.totals.failureStages },
    },
    teaching: { ...(base.teaching ?? {}) },
    updatedAt: input.at,
  }
  state.totals.runs += 1
  if (input.outcome === 'verified') state.totals.verified += 1
  if (input.eligibleForTraining) state.totals.eligibleForTraining += 1
  const evidenceKey = input.evidenceKind?.trim() || 'unknown'
  const stageKey = input.failureStage?.trim() || 'unknown'
  bump(state.totals.evidenceKinds, evidenceKey)
  bump(state.totals.failureStages, stageKey)
  state.totals.lastRunAt = input.at

  const urgentGaps: string[] = []
  const recordGap = (gap: Omit<TeachingGap, 'key' | 'count' | 'lastAt'>) => {
    const key = `${gap.appId}|${gap.action}|${gap.failureStage}|${gap.reason}`
    const previousGap = state.teaching[key]
    const count = (previousGap?.count ?? 0) + 1
    state.teaching[key] = {
      key,
      ...gap,
      count,
      lastAt: input.at,
    }
    if (count === URGENT_GAP_COUNT) urgentGaps.push(key)
    const entries = Object.values(state.teaching)
    if (entries.length > MAX_TEACHING_GAPS) {
      const drop = entries
        .sort((a, b) => a.count - b.count || a.lastAt - b.lastAt)
        .slice(0, entries.length - MAX_TEACHING_GAPS)
      for (const item of drop) delete state.teaching[item.key]
    }
  }
  if (input.outcome !== 'verified') {
    recordGap({
      appId: input.appId?.trim() || 'unknown',
      action: input.action?.trim() || 'unknown',
      failureStage: stageKey,
      reason: normalizeGapReason(input.reason),
    })
  }

  const promoted: string[] = []
  const paused: string[] = []
  const shadow = input.shadow
  if (shadow) {
    const key = skillKey(shadow.skillId, shadow.skillVersion)
    const existing = state.skills[key]
    const skill: SkillSupervisorState = existing
      ? { ...existing }
      : {
          skillId: shadow.skillId,
          skillVersion: shadow.skillVersion,
          stage: 'shadow',
          runs: 0,
          wouldBind: 0,
          independentPass: 0,
          independentFail: 0,
          independentUnknown: 0,
          bindingMismatch: 0,
          evidenceGap: 0,
          lastRunAt: 0,
        }
    skill.runs += 1
    if (shadow.wouldBind) skill.wouldBind += 1
    if (shadow.independentVerify === 'pass') skill.independentPass += 1
    else if (shadow.independentVerify === 'fail') skill.independentFail += 1
    else skill.independentUnknown += 1
    if (shadow.bindingMismatch) skill.bindingMismatch += 1
    if (shadow.evidenceGap) skill.evidenceGap += 1
    skill.lastRunAt = input.at
    if (shadow.bindingMismatch) {
      recordGap({
        appId: shadow.skillId,
        action: 'skill',
        failureStage: 'shadow-binding',
        reason: 'binding-mismatch',
      })
      if (skill.stage !== 'paused') {
        skill.stage = 'paused'
        skill.pausedReason = 'binding-mismatch'
        paused.push(key)
      }
    } else if (evaluatePromotion(skill)) {
      skill.stage = 'ready'
      skill.promotedAt = input.at
      promoted.push(key)
    }
    state.skills[key] = skill
  }
  return { state, promoted, paused, urgentGaps }
}

export interface SupervisorTelemetrySummary {
  totals: EvidenceSupervisorTotals
  skills: Record<string, {
    stage: SkillStage
    runs: number
    wouldBind: number
    independentPass: number
    independentFail: number
    independentUnknown: number
    bindingMismatch: number
    evidenceGap: number
    promotedAt?: number
    pausedReason?: string
  }>
  /** 失败驱动教学队列 Top（按次数降序；只含应用/动作/阶段/原因码/计数）。 */
  teachingQueue: TeachingGap[]
}

/** 生成可落遥测的紧凑摘要（不包含用户文本/参数，只含计数与阶段）。 */
export function summarizeSupervisor(state: SupervisorState): SupervisorTelemetrySummary {
  const skills: SupervisorTelemetrySummary['skills'] = {}
  for (const [key, skill] of Object.entries(state.skills)) {
    skills[key] = {
      stage: skill.stage,
      runs: skill.runs,
      wouldBind: skill.wouldBind,
      independentPass: skill.independentPass,
      independentFail: skill.independentFail,
      independentUnknown: skill.independentUnknown,
      bindingMismatch: skill.bindingMismatch,
      evidenceGap: skill.evidenceGap,
      ...(skill.promotedAt ? { promotedAt: skill.promotedAt } : {}),
      ...(skill.pausedReason ? { pausedReason: skill.pausedReason } : {}),
    }
  }
  const teachingQueue = Object.values(state.teaching ?? {})
    .sort((a, b) => b.count - a.count || b.lastAt - a.lastAt)
    .slice(0, 8)
  return { totals: state.totals, skills, teachingQueue }
}

/** 是否值得发一条 supervisor 遥测（阶段变化、教学缺口达到重复阈值，或每 20 轮汇总一次）。 */
export function shouldEmitSupervisorTelemetry(update: SupervisorUpdate): boolean {
  if (update.promoted.length || update.paused.length || update.urgentGaps.length) return true
  return update.state.totals.runs > 0 && update.state.totals.runs % 20 === 0
}

/**
 * 教学队列里可交给脚本自优化/局部教学处理的缺口（按重复次数降序，受调用方日预算/冷却约束）。
 * 排除用户拒批（尊重用户拒绝，不应转为教学重试）与技能绑定类缺口（由技能版本治理处理）。
 */
export function actionableTeachingGaps(
  state: SupervisorState | undefined,
  appId?: string,
  limit = 3,
  now = Date.now(),
): TeachingGap[] {
  if (!state) return []
  return Object.values(state.teaching ?? {})
    .filter(gap => gap.action !== 'skill' && gap.reason !== 'approval-rejected')
    .filter(gap => !gap.pausedUntil || gap.pausedUntil <= now)
    .filter(gap => !appId || gap.appId === appId)
    .sort((a, b) => b.count - a.count || b.lastAt - a.lastAt)
    .slice(0, limit)
}

const MAX_GAP_ATTEMPTS = 2
const GAP_PAUSE_MS = 24 * 60 * 60_000

/**
 * 记录一次针对教学缺口的自动修复尝试：同一缺口连续两次修补后暂停自动教学 24h，
 * 避免「反复修但无改善」持续消耗预算（方案 §4.1）。
 */
export function noteTeachingAttempt(state: SupervisorState, gapKey: string, now: number): SupervisorState {
  const gap = state.teaching?.[gapKey]
  if (!gap) return state
  const attempts = (gap.attempts ?? 0) + 1
  const nextGap: TeachingGap = {
    ...gap,
    attempts,
    lastAttemptAt: now,
    ...(attempts >= MAX_GAP_ATTEMPTS ? { pausedUntil: now + GAP_PAUSE_MS } : {}),
  }
  return {
    ...state,
    teaching: { ...(state.teaching ?? {}), [gapKey]: nextGap },
    updatedAt: now,
  }
}

/** 持久化记录一次缺口修复尝试（供脚本自优化调度后调用）。 */
export function markTeachingAttempt(gapKey: string, now = Date.now()): void {
  const state = readSupervisorState()
  if (!state) return
  writeSupervisorState(noteTeachingAttempt(state, gapKey, now))
}

export function readSupervisorState(): SupervisorState | undefined {
  try {
    if (typeof localStorage === 'undefined') return undefined
    const raw = localStorage.getItem(SUPERVISOR_STORAGE_KEY)
    if (!raw) return undefined
    const parsed = JSON.parse(raw) as SupervisorState
    if (!parsed || parsed.version !== SUPERVISOR_VERSION || typeof parsed.skills !== 'object') return undefined
    if (!parsed.teaching || typeof parsed.teaching !== 'object') parsed.teaching = {}
    return parsed
  } catch {
    return undefined
  }
}

export function writeSupervisorState(state: SupervisorState): void {
  try {
    if (typeof localStorage === 'undefined') return
    localStorage.setItem(SUPERVISOR_STORAGE_KEY, JSON.stringify(state))
  } catch {
    // localStorage 不可用时只在本次运行内生效。
  }
}

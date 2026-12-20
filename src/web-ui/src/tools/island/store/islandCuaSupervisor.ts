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
  updatedAt: number
}

export interface SupervisorRunInput {
  outcome: string
  evidenceKind?: string
  eligibleForTraining?: boolean
  failureStage?: string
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
    updatedAt: 0,
  }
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
    updatedAt: input.at,
  }
  state.totals.runs += 1
  if (input.outcome === 'verified') state.totals.verified += 1
  if (input.eligibleForTraining) state.totals.eligibleForTraining += 1
  bump(state.totals.evidenceKinds, input.evidenceKind?.trim() || 'unknown')
  bump(state.totals.failureStages, input.failureStage?.trim() || 'unknown')
  state.totals.lastRunAt = input.at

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
  return { state, promoted, paused }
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
  return { totals: state.totals, skills }
}

/** 是否值得发一条 supervisor 遥测（阶段变化，或每 20 轮汇总一次）。 */
export function shouldEmitSupervisorTelemetry(update: SupervisorUpdate): boolean {
  if (update.promoted.length || update.paused.length) return true
  return update.state.totals.runs > 0 && update.state.totals.runs % 20 === 0
}

export function readSupervisorState(): SupervisorState | undefined {
  try {
    if (typeof localStorage === 'undefined') return undefined
    const raw = localStorage.getItem(SUPERVISOR_STORAGE_KEY)
    if (!raw) return undefined
    const parsed = JSON.parse(raw) as SupervisorState
    if (!parsed || parsed.version !== SUPERVISOR_VERSION || typeof parsed.skills !== 'object') return undefined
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

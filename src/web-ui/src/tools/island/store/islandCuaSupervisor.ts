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
  /** 已 ready 因影子决策弃权/分歧退回 shadow 的时间。 */
  demotedAt?: number
  pausedReason?: string
  /** P3 影子决策对比（decide(context, candidates)）：与规则基线一致 / 弃权 / 分歧次数（只记录）。 */
  decisionAgree?: number
  decisionAbstain?: number
  decisionDisagree?: number
  /** 执行前预测会绑定但实际未执行该技能命令的次数（预测未命中，阻断晋级）。 */
  predictionMissed?: number
  /** 最近一次原生适配器失败原因（native-error / verify-* / precondition:*，供监督与后续修复）。 */
  lastAdapterFailure?: string
  lastAdapterFailureAt?: number
}

export interface EvidenceSupervisorTotals {
  runs: number
  verified: number
  eligibleForTraining: number
  evidenceKinds: Record<string, number>
  failureStages: Record<string, number>
  /** 按结果类型计数（verified/unverified/turn-error/aborted-* 等，含中止轮次的分母口径）。 */
  outcomes: Record<string, number>
  /** 基础设施失败数（预检/截图/会话创建/派发失败）：计入分母，但不进入教学缺口与训练池。 */
  infraFailures: number
  /** 执行前主动取消（方案 §7）：单列计数，不进入运行分母、版本/应用/动作分布与教学缺口。 */
  preExecutionCancels: number
  /** 全程零生成模型且独立验证通过的目标数（直接技能/教师只读脚本直达；方案 §7 零生成完成率分子）。 */
  zeroGeneration: number
  /** 全程无远端调用的成功目标数（零生成直达或本地模型独立完成；方案 §7 本地独立完成率分子）。 */
  localIndependent: number
  /** 任一阶段调用远端模型的目标数（含回退远端/远端失败；方案 §7 远端介入率分子，按运行口径计数）。 */
  remoteInterventions: number
  /** 远端介入按阶段拆分（方案 §7）：探索（远端主模型）/ 修补（本地失败后远端接管）/ 验收（远端模型验收）。 */
  remotePhases: { explore: number; repair: number; verify: number }
  /** 按 JEV 版本包 model_version（缺失记 unknown）拆分：运行数 / 验收通过 / 可入训（方案 §7 版本拆分口径）。 */
  versions: Record<string, { runs: number; verified: number; eligibleForTraining: number }>
  /** 按应用拆分（缺失记 unknown）：运行数 / 验收通过 / 可入训（方案 §7）。 */
  apps: Record<string, { runs: number; verified: number; eligibleForTraining: number }>
  /** 按动作拆分（read/write/control，缺失记 unknown）：运行数 / 验收通过（方案 §7）。 */
  actions: Record<string, { runs: number; verified: number }>
  /** 确定性技能执行前预测统计：预测命中/弃权/无适用技能/预测未命中（完整覆盖率与未命中口径）。 */
  predictions: { predicted: number; abstained: number; unsupported: number; missed: number }
  /** 能力覆盖率漏斗：预测直达 / 预测命中但未直达 / 各弃权原因 / 无适用技能或应用识别失败原因。 */
  coverage: {
    predictedDirect: number
    predictedNotDirect: number
    abstainReasons: Record<string, number>
    unsupportedReasons: Record<string, number>
    /** 零生成直达的来源构成：确定性技能/教师脚本/声明式本地/迁移/组合各计数。 */
    directSources: Record<string, number>
  }
  /** 主动教学提示效果：注入任务书提示的运行数 / 其中保存了新窗口脚本的运行数。 */
  teachingHints: { runs: number; saved: number }
  /** 错误验收抽查（方案 §7）：已报成功中被独立复核（pass/fail）的数量、判错数量与按风险分层计数。 */
  acceptanceAudit: AcceptanceAuditTotals
  /** 端到端耗时样本（方案 §7 P50/P95）：最近有界样本，含审批/扣除审批/人工等待三种口径。 */
  latency: SupervisorLatencySamples
  /** 平均教学成本（方案 §7，无价格口径）：教学/修补轮次的调用量、时长与其中含远端的轮次数。 */
  teachingCost: TeachingCostTotals
  /** 后台预热会话（方案 §7）：调度/创建/采用/过期/失败计数与后台创建耗时成本。 */
  warm: WarmSessionTotals
  /** 按冷暖会话拆分（方案 §7「按应用、动作、版本及冷暖拆分」）：预热会话采用 vs 冷启动。 */
  temperature: { warm: TemperatureBucket; cold: TemperatureBucket }
  /** 同任务重试次数（方案 §7「同任务重试不扩充分母」：重试不计入 runs，只在此单列）。 */
  retries: number
  lastRunAt: number
}

/** 目标级去重账本条目：同一 taskId 的重试不扩充分母，只补齐首次未达成的标志。 */
export interface SupervisorTaskLedgerEntry {
  verified: boolean
  remote: boolean
  zeroGeneration: boolean
  localIndependent: boolean
  phases: Array<'explore' | 'repair' | 'verify'>
  at: number
}

/** 任务去重账本上界（仅保留最近 500 个目标，避免监督器存储无界增长）。 */
export const SUPERVISOR_TASK_LEDGER_MAX = 500

/** 版本漂移守护单条运行记录（只存版本/是否验证通过/耗时/时间；taskId 仅本地用于重试就地归并，不进遥测摘要）。 */
export interface SupervisorVersionRun {
  version: string
  verified: boolean
  wallMs?: number
  /** 扣除人工审批等待的活跃耗时（方案 §7 双口径）：漂移守护 P95 优先用此口径，避免审批快慢误判版本退化。 */
  activeMs?: number
  at: number
  taskId?: string
}

/** 版本漂移守护运行账本上界：足够容纳两个版本各两个 50 任务窗口（含余量），避免无界增长。 */
export const SUPERVISOR_VERSION_RUN_LOG_MAX = 400
/** 方案 §5.3 回退门槛：每组 50 任务、连续两个不重叠窗口，成功率落后 >2pp 或 P95 增长 >10%。 */
export const VERSION_DRIFT_WINDOW = 50
export const VERSION_DRIFT_MAX_SUCCESS_DROP = 0.02
export const VERSION_DRIFT_MAX_P95_GROWTH = 0.1
/** 浮点比较容差：恰好 2.0pp 或 10% 不算「超过」。 */
const VERSION_DRIFT_EPSILON = 1e-9
/** 回退守护自动回退失败后的重试冷却（毫秒）：避免发布锁竞争时每次运行都重复调用回退。 */
export const ROLLBACK_GUARD_RETRY_MS = 10 * 60_000

/** 版本漂移守护自动回退记录：同一版本只在触发后自动回退一次（失败按冷却重试）。 */
export interface RollbackGuardRecord {
  /** 触发回退判定的活动版本。 */
  version: string
  status: 'pending' | 'rolled-back' | 'skipped' | 'failed'
  at: number
  /** 回退目标版本（rolled-back 时）。 */
  toVersion?: string
  /** 失败/跳过原因（截断，不含用户文本）。 */
  error?: string
}

/**
 * 自动晋级冻结记录（方案 §5.3「暂停扩量并恢复上一兼容组合」/ P4 出口「否则冻结自动晋级」）：
 * 漂移守护完成自动回退后冻结后续自动安装（仍允许训练与评估），需人工在诊断页解除。
 */
export interface AutoInstallFreeze {
  /** 触发冻结的回退版本。 */
  version: string
  at: number
}

export interface TemperatureBucket {
  runs: number
  verified: number
  zeroGeneration: number
  localIndependent: number
  remoteInterventions: number
}

export interface WarmSessionTotals {
  /** 调度后台预热的次数（同一 key 已有预热不重复调度）。 */
  scheduled: number
  /** 预热会话成功创建完成的次数与累计创建耗时（后台成本，毫秒）。 */
  created: number
  createMs: number
  /** 被后续任务成功采用的次数（命中）。 */
  adopted: number
  /** 超过 TTL 过期失效并被取消的次数（闲置资源）。 */
  expired: number
  /** 预热创建失败或取用等待失败的次数。 */
  failed: number
}

export interface TeachingCostTotals {
  /** 教学/修补轮次数：保存脚本、本地失败后远端接管、或带主动教学提示的运行（含失败尝试）。 */
  runs: number
  /** 累计工具调用量（trace.callLog 条数）。 */
  toolCalls: number
  /** 累计扣除人工等待的耗时（毫秒）。 */
  totalMs: number
  /** 其中调用了远端模型的轮次数。 */
  remoteRuns: number
}

export interface SupervisorLatencySamples {
  /** 含人工审批等待的端到端耗时（毫秒）。 */
  wallMs: number[]
  /** 扣除人工审批等待的耗时（毫秒）。 */
  activeMs: number[]
  /** 人工审批等待（毫秒）。 */
  approvalWaitMs: number[]
}

/** 耗时分位样本上界：只保留最近 200 次，避免监督器存储无界增长。 */
export const SUPERVISOR_LATENCY_SAMPLES = 200

export interface AcceptanceAuditTotals {
  /** 已报成功且有明确独立复核结论（pass/fail）的目标数：错误验收率分母。 */
  audited: number
  /** 独立复核判错（fail）的已报成功数：错误验收率分子。 */
  wrong: number
  /** 按风险分层（read/control/write/unknown）。 */
  byRisk: Record<string, { audited: number; wrong: number }>
}

export interface SupervisorState {
  version: 1
  skills: Record<string, SkillSupervisorState>
  totals: EvidenceSupervisorTotals
  /** 目标级去重账本（不进入遥测摘要，避免泄露任务 ID）；旧状态缺省为空。 */
  tasks?: Record<string, SupervisorTaskLedgerEntry>
  /** 最近非重试运行的有界按时间序列（版本/验证/耗时），供方案 §5.3 版本漂移回退守护；旧状态缺省为空。 */
  recentRuns?: SupervisorVersionRun[]
  /** 版本漂移守护自动回退记录（最近一次触发/结果）；旧状态缺省为空。 */
  rollbackGuard?: RollbackGuardRecord
  /** 自动晋级冻结记录（漂移回退后存在，人工解除后移除）；旧状态缺省为空。 */
  autoInstallFrozen?: AutoInstallFreeze
  /** P2 失败驱动教学队列：按 应用|动作|失败阶段|原因码 聚合（不存用户文本）。 */
  teaching: Record<string, TeachingGap>
  /** 修补结果审计：按时间保留最近若干次脚本自优化结果（跨版本，只含计数/版本/结果码）。 */
  repairs: RepairAttempt[]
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
  /** 最近一次修补结果与所修版本（新脚本保存后记录，用于核对修补是否带来改善）。 */
  lastRepairAt?: number
  repairedVersion?: number
  /** 已保存修补后仍复发的次数（连续两次修补无改善 → 暂停自动教学 24h，方案 §4.1）。 */
  ineffectiveRepairs?: number
  /** 本轮修补复发是否已计入 ineffectiveRepairs（同一修补窗口只计一次）。 */
  repairRecurrenceCounted?: boolean
  /** 近窗口内去重任务数（方案 §4.1 教学排序口径）；无 taskId 的历史记录回退为 count。 */
  distinctTasks?: number
  /** 近窗口内见过的任务 ID（有界，仅用于去重计数；不进入 supervisor 遥测摘要）。 */
  taskIds?: string[]
  /** 该缺口被注入任务书主动教学提示的次数 / 最近一次提示时间 / 最近一次提示后成功保存脚本时间。 */
  hintRuns?: number
  /** 连续注入提示但未保存脚本的次数：达到上限后进入提示冷却，保存脚本即清零。 */
  hintStreak?: number
  lastHintAt?: number
  lastHintSavedAt?: number
}

export interface RepairAttempt {
  gapKey: string
  appId: string
  outcome: 'saved' | 'skipped' | 'failed'
  baseVersion: number
  savedVersion?: number
  at: number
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
  /** 本轮分派所用的 JEV 版本包；仅用于按版本归因统计。 */
  jevVersion?: string
  /** 基础设施失败（预检/截图/会话创建/派发失败）：只计入分母，不进入教学缺口。 */
  infraFailure?: boolean
  /** 执行前主动取消（尚未进入执行的用户取消）：单列计数，不计入运行分母（方案 §7）。 */
  cancelledBeforeExecution?: boolean
  /** 本轮是否全程零生成模型调用（直接技能/教师只读脚本直达；仅验证通过时计入 zeroGeneration）。 */
  zeroGeneration?: boolean
  /** 本轮是否全程无远端调用（零生成直达或本地模型独立完成；仅验证通过时计入 localIndependent）。 */
  localIndependent?: boolean
  /** 本轮任一阶段是否调用远端模型（计入 totals.remoteInterventions）。 */
  remoteInvoked?: boolean
  /** 本轮远端介入发生在哪些阶段（方案 §7：探索/修补/验收，可重叠；缺省且 remoteInvoked 时按探索计）。 */
  remotePhases?: Array<'explore' | 'repair' | 'verify'>
  /** 本轮是否采用了后台预热会话（true=预热，false/缺省=冷启动）。 */
  warmSession?: boolean
  /** 任务 ID：同一用户目标重复失败按去重任务数聚合教学缺口（不存用户文本）。 */
  taskId?: string
  /** 执行前确定性技能预测结果（只含结果码/原因，用于覆盖率与未命中统计）。 */
  prediction?: { outcome: 'predicted' | 'abstained' | 'unsupported'; reason?: string; missed?: boolean }
  /** 本轮任务书注入了系统主动教学提示（gapKeys 为命中的教学缺口 key；scriptSaved 表示本轮保存了窗口脚本）。 */
  teachingHint?: { gapKeys: string[]; scriptSaved: boolean }
  /** 本轮耗时口径（毫秒）：wallMs 含审批等待，activeMs 扣除审批等待，approvalWaitMs 人工审批等待。 */
  latency?: { wallMs?: number; activeMs?: number; approvalWaitMs?: number }
  /** 本轮作为教学/修补轮次的成本（调用量、时长、是否远端），用于方案 §7 平均教学成本。 */
  teachingCost?: { toolCalls?: number; durationMs?: number; remote?: boolean }
  at: number
  shadow?: {
    skillId: string
    skillVersion: number
    /** 技能风险等级（read/control/write），用于错误验收率按风险分层；缺省归入 unknown。 */
    risk?: string
    wouldBind: boolean
    wouldSkipGeneration: boolean
    independentVerify: 'pass' | 'fail' | 'unknown'
    bindingMismatch: boolean
    evidenceGap: boolean
    predictionMissed?: boolean
    decision?: {
      choice: string | null
      reason: string
      confidence: number
      abstain: boolean
      agreed: boolean
    }
  }
}

export interface SupervisorUpdate {
  state: SupervisorState
  promoted: string[]
  paused: string[]
  /** 已 ready 技能因影子决策弃权/分歧退回 shadow（重新满足全部门槛前不得再当直达候选）。 */
  demoted: string[]
  /** 本轮达到重复失败阈值（count=3）的教学缺口 key。 */
  urgentGaps: string[]
  /** 零生成直达成功后已补齐并从教学队列移除的覆盖缺口 key。 */
  clearedGaps: string[]
}

/** 影子晋级阈值：样本足够、零误绑定、零证据缺口、零决策弃权/分歧、独立验证通过率达标才进入 ready。 */
export const SKILL_PROMOTION_GATE = {
  minWouldBind: 5,
  maxMismatch: 0,
  maxEvidenceGap: 0,
  maxDecisionAbstain: 0,
  maxDecisionDisagree: 0,
  maxPredictionMissed: 0,
  minPassRate: 0.9,
} as const

export const SUPERVISOR_STORAGE_KEY = 'ai00-x:cua-skill-supervisor'
export const SUPERVISOR_VERSION = 1 as const

export function createSupervisorState(): SupervisorState {
  return {
    version: SUPERVISOR_VERSION,
    skills: {},
    tasks: {},
    recentRuns: [],
    totals: {
      runs: 0,
      verified: 0,
      eligibleForTraining: 0,
      evidenceKinds: {},
      failureStages: {},
      outcomes: {},
      infraFailures: 0,
      preExecutionCancels: 0,
      zeroGeneration: 0,
      localIndependent: 0,
      remoteInterventions: 0,
      remotePhases: { explore: 0, repair: 0, verify: 0 },
      versions: {},
      apps: {},
      actions: {},
      predictions: { predicted: 0, abstained: 0, unsupported: 0, missed: 0 },
      coverage: { predictedDirect: 0, predictedNotDirect: 0, abstainReasons: {}, unsupportedReasons: {}, directSources: {} },
      teachingHints: { runs: 0, saved: 0 },
      acceptanceAudit: { audited: 0, wrong: 0, byRisk: {} },
      latency: { wallMs: [], activeMs: [], approvalWaitMs: [] },
      teachingCost: { runs: 0, toolCalls: 0, totalMs: 0, remoteRuns: 0 },
      warm: { scheduled: 0, created: 0, createMs: 0, adopted: 0, expired: 0, failed: 0 },
      temperature: {
        warm: { runs: 0, verified: 0, zeroGeneration: 0, localIndependent: 0, remoteInterventions: 0 },
        cold: { runs: 0, verified: 0, zeroGeneration: 0, localIndependent: 0, remoteInterventions: 0 },
      },
      retries: 0,
      lastRunAt: 0,
    },
    teaching: {},
    repairs: [],
    updatedAt: 0,
  }
}

const MAX_TEACHING_GAPS = 40
const URGENT_GAP_COUNT = 3
const MAX_REPAIR_RECORDS = 20
/** 教学缺口按近 30 天窗口聚合（方案 §4.1）：超出窗口的旧事件不累计、不排队。 */
const TEACHING_WINDOW_MS = 30 * 24 * 60 * 60_000
/** 连续两次修补无改善（保存新脚本后同缺口仍复发）→ 暂停自动教学 24 小时。 */
const MAX_INEFFECTIVE_REPAIRS = 2
const TEACHING_GAP_PAUSE_MS = 24 * 60 * 60_000

/** 把错误文案归一为稳定原因码（便于跨轮聚合教学缺口，不保存原文）。 */
export function normalizeGapReason(reason: string | undefined): string {
  const text = String(reason ?? '').trim()
  if (!text) return 'unknown'
  if (/the user rejected tool|user rejected|rejected by user|approval.*reject/i.test(text)) return 'approval-rejected'
  // 安全问题（方案 §4.1：先隔离误写、错目标等安全问题，避免混入普通自动教学队列）。
  if (/binding[-_ ]?mismatch|content[-_ ]?mismatch|wrong[-_ ]?target|target[-_ ]?mismatch|miswrite|safety[-_ ]?violation|误写|错目标/i.test(text)) {
    return 'safety-violation'
  }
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
  // 影子决策若曾弃权（缺参/冲突）或与规则基线分歧，说明直达前还需要先澄清/修规则，不得进入 ready。
  if ((skill.decisionAbstain ?? 0) > SKILL_PROMOTION_GATE.maxDecisionAbstain) return false
  if ((skill.decisionDisagree ?? 0) > SKILL_PROMOTION_GATE.maxDecisionDisagree) return false
  // 执行前预测绑定但实际未执行该技能命令（预测未命中）也不得晋级。
  if ((skill.predictionMissed ?? 0) > SKILL_PROMOTION_GATE.maxPredictionMissed) return false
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
    tasks: { ...(base.tasks ?? {}) },
    recentRuns: [...(base.recentRuns ?? [])],
    ...(base.rollbackGuard ? { rollbackGuard: { ...base.rollbackGuard } } : {}),
    ...(base.autoInstallFrozen ? { autoInstallFrozen: { ...base.autoInstallFrozen } } : {}),
    totals: {
      ...base.totals,
      evidenceKinds: { ...base.totals.evidenceKinds },
      failureStages: { ...base.totals.failureStages },
      outcomes: { ...(base.totals.outcomes ?? {}) },
      infraFailures: base.totals.infraFailures ?? 0,
      preExecutionCancels: base.totals.preExecutionCancels ?? 0,
      zeroGeneration: base.totals.zeroGeneration ?? 0,
      localIndependent: base.totals.localIndependent ?? 0,
      remoteInterventions: base.totals.remoteInterventions ?? 0,
      remotePhases: {
        explore: base.totals.remotePhases?.explore ?? 0,
        repair: base.totals.remotePhases?.repair ?? 0,
        verify: base.totals.remotePhases?.verify ?? 0,
      },
      versions: Object.fromEntries(
        Object.entries(base.totals.versions ?? {}).map(([version, counts]) => [version, { ...counts }]),
      ),
      apps: Object.fromEntries(
        Object.entries(base.totals.apps ?? {}).map(([app, counts]) => [app, { ...counts }]),
      ),
      actions: Object.fromEntries(
        Object.entries(base.totals.actions ?? {}).map(([action, counts]) => [action, { ...counts }]),
      ),
      predictions: {
        predicted: base.totals.predictions?.predicted ?? 0,
        abstained: base.totals.predictions?.abstained ?? 0,
        unsupported: base.totals.predictions?.unsupported ?? 0,
        missed: base.totals.predictions?.missed ?? 0,
      },
      coverage: {
        predictedDirect: base.totals.coverage?.predictedDirect ?? 0,
        predictedNotDirect: base.totals.coverage?.predictedNotDirect ?? 0,
        abstainReasons: { ...(base.totals.coverage?.abstainReasons ?? {}) },
        unsupportedReasons: { ...(base.totals.coverage?.unsupportedReasons ?? {}) },
        directSources: { ...(base.totals.coverage?.directSources ?? {}) },
      },
      teachingHints: {
        runs: base.totals.teachingHints?.runs ?? 0,
        saved: base.totals.teachingHints?.saved ?? 0,
      },
      acceptanceAudit: {
        audited: base.totals.acceptanceAudit?.audited ?? 0,
        wrong: base.totals.acceptanceAudit?.wrong ?? 0,
        byRisk: Object.fromEntries(
          Object.entries(base.totals.acceptanceAudit?.byRisk ?? {}).map(([risk, counts]) => [risk, { ...counts }]),
        ),
      },
      latency: {
        wallMs: [...(base.totals.latency?.wallMs ?? [])],
        activeMs: [...(base.totals.latency?.activeMs ?? [])],
        approvalWaitMs: [...(base.totals.latency?.approvalWaitMs ?? [])],
      },
      teachingCost: {
        runs: base.totals.teachingCost?.runs ?? 0,
        toolCalls: base.totals.teachingCost?.toolCalls ?? 0,
        totalMs: base.totals.teachingCost?.totalMs ?? 0,
        remoteRuns: base.totals.teachingCost?.remoteRuns ?? 0,
      },
      warm: {
        scheduled: base.totals.warm?.scheduled ?? 0,
        created: base.totals.warm?.created ?? 0,
        createMs: base.totals.warm?.createMs ?? 0,
        adopted: base.totals.warm?.adopted ?? 0,
        expired: base.totals.warm?.expired ?? 0,
        failed: base.totals.warm?.failed ?? 0,
      },
      temperature: {
        warm: { ...(base.totals.temperature?.warm ?? { runs: 0, verified: 0, zeroGeneration: 0, localIndependent: 0, remoteInterventions: 0 }) },
        cold: { ...(base.totals.temperature?.cold ?? { runs: 0, verified: 0, zeroGeneration: 0, localIndependent: 0, remoteInterventions: 0 }) },
      },
      retries: base.totals.retries ?? 0,
    },
    teaching: { ...(base.teaching ?? {}) },
    repairs: [...(base.repairs ?? [])],
    updatedAt: input.at,
  }
  // 方案 §7「执行前主动取消单列并报告数量」：不计入运行分母，也不进入版本/应用/动作分布、
  // 任务账本、教学缺口或版本漂移窗口。
  if (input.cancelledBeforeExecution) {
    state.totals.preExecutionCancels += 1
    bump(state.totals.outcomes, 'cancelled-pre-execution')
    state.totals.lastRunAt = input.at
    return { state, promoted: [], paused: [], demoted: [], urgentGaps: [], clearedGaps: [] }
  }
  // 方案 §7「同任务重试不扩充分母」：同一 taskId 的重试只记 retries，不增加 runs；
  // 首次未达成的成功/零生成/本地独立/远端/阶段标志在后续尝试补齐时各只计一次。
  const ledgerTaskId = input.taskId?.trim()
  const priorTask = ledgerTaskId ? state.tasks?.[ledgerTaskId] : undefined
  const isRetry = Boolean(priorTask)
  const newlyVerified = input.outcome === 'verified' && !priorTask?.verified
  const newZeroGeneration = Boolean(input.zeroGeneration && input.outcome === 'verified' && !priorTask?.zeroGeneration)
  const newLocalIndependent = Boolean(input.localIndependent && input.outcome === 'verified' && !priorTask?.localIndependent)
  const newRemoteInvoked = Boolean(input.remoteInvoked && !priorTask?.remote)
  const phases: Array<'explore' | 'repair' | 'verify'> = input.remotePhases?.length
    ? [...new Set(input.remotePhases)]
    : input.remoteInvoked ? ['explore'] : []
  const priorPhases = priorTask?.phases ?? []
  const newPhases = phases.filter(phase => !priorPhases.includes(phase))
  if (ledgerTaskId) {
    if (!state.tasks) state.tasks = {}
    state.tasks[ledgerTaskId] = {
      verified: Boolean(priorTask?.verified || input.outcome === 'verified'),
      remote: Boolean(priorTask?.remote || input.remoteInvoked),
      zeroGeneration: Boolean(priorTask?.zeroGeneration || (input.zeroGeneration && input.outcome === 'verified')),
      localIndependent: Boolean(priorTask?.localIndependent || (input.localIndependent && input.outcome === 'verified')),
      phases: [...new Set([...priorPhases, ...newPhases])],
      at: input.at,
    }
    const entries = Object.entries(state.tasks)
    if (entries.length > SUPERVISOR_TASK_LEDGER_MAX) {
      const drop = entries
        .sort((a, b) => a[1].at - b[1].at)
        .slice(0, entries.length - SUPERVISOR_TASK_LEDGER_MAX)
      for (const [key] of drop) delete state.tasks[key]
    }
  }
  if (isRetry) state.totals.retries += 1
  else state.totals.runs += 1
  if (newlyVerified) state.totals.verified += 1
  if (!isRetry && input.eligibleForTraining) state.totals.eligibleForTraining += 1
  if (newZeroGeneration) state.totals.zeroGeneration += 1
  if (newLocalIndependent) state.totals.localIndependent += 1
  if (newRemoteInvoked) state.totals.remoteInterventions += 1
  for (const phase of newPhases) {
    if (phase === 'explore' || phase === 'repair' || phase === 'verify') state.totals.remotePhases[phase] += 1
  }
  bump(state.totals.outcomes, input.outcome?.trim() || 'unknown')
  if (input.infraFailure) state.totals.infraFailures += 1
  const versionKey = input.jevVersion?.trim() || 'unknown'
  const versionTotals = state.totals.versions[versionKey] ?? { runs: 0, verified: 0, eligibleForTraining: 0 }
  if (!isRetry) versionTotals.runs += 1
  if (newlyVerified) versionTotals.verified += 1
  if (!isRetry && input.eligibleForTraining) versionTotals.eligibleForTraining += 1
  state.totals.versions[versionKey] = versionTotals
  // 方案 §5.3 回退守护：按时间记录非重试运行（只保留版本/验证/耗时有界账本，重试不重复计入窗口样本）。
  const normalizeLatency = (value: number | undefined): number | undefined =>
    typeof value === 'number' && Number.isFinite(value) && value >= 0 ? Math.round(value) : undefined
  const validWallMs = normalizeLatency(input.latency?.wallMs)
  const validActiveMs = normalizeLatency(input.latency?.activeMs)
  const runLog = state.recentRuns ?? (state.recentRuns = [])
  if (!isRetry && versionKey !== 'unknown') {
    runLog.push({
      version: versionKey,
      verified: input.outcome === 'verified',
      ...(validWallMs !== undefined ? { wallMs: validWallMs } : {}),
      ...(validActiveMs !== undefined ? { activeMs: validActiveMs } : {}),
      at: input.at,
      ...(ledgerTaskId ? { taskId: ledgerTaskId } : {}),
    })
    if (runLog.length > SUPERVISOR_VERSION_RUN_LOG_MAX) runLog.splice(0, runLog.length - SUPERVISOR_VERSION_RUN_LOG_MAX)
  } else if (isRetry && ledgerTaskId) {
    // 同一目标重试：就地补齐目标结果（通过即记通过）并累加含重试的耗时，不新增窗口样本。
    for (let index = runLog.length - 1; index >= 0; index -= 1) {
      const entry = runLog[index]
      if (entry.taskId !== ledgerTaskId) continue
      if (input.outcome === 'verified') entry.verified = true
      if (validWallMs !== undefined) entry.wallMs = (entry.wallMs ?? 0) + validWallMs
      if (validActiveMs !== undefined) entry.activeMs = (entry.activeMs ?? 0) + validActiveMs
      entry.at = input.at
      break
    }
  }
  const appKey = input.appId?.trim() || 'unknown'
  const appTotals = state.totals.apps[appKey] ?? { runs: 0, verified: 0, eligibleForTraining: 0 }
  if (!isRetry) appTotals.runs += 1
  if (newlyVerified) appTotals.verified += 1
  if (!isRetry && input.eligibleForTraining) appTotals.eligibleForTraining += 1
  state.totals.apps[appKey] = appTotals
  const actionKey = input.action?.trim() || 'unknown'
  const actionTotals = state.totals.actions[actionKey] ?? { runs: 0, verified: 0 }
  if (!isRetry) actionTotals.runs += 1
  if (newlyVerified) actionTotals.verified += 1
  state.totals.actions[actionKey] = actionTotals
  if (input.prediction) {
    const stats = state.totals.predictions
    const reason = input.prediction.reason?.trim() || 'unknown'
    if (input.prediction.outcome === 'predicted') {
      stats.predicted += 1
      // 能力覆盖率漏斗：预测命中且走了零生成直达 vs 预测命中但未走直达（本可直达却没直达）。
      if (input.zeroGeneration) {
        state.totals.coverage.predictedDirect += 1
        bump(state.totals.coverage.directSources, reason)
      } else state.totals.coverage.predictedNotDirect += 1
    } else if (input.prediction.outcome === 'abstained') {
      stats.abstained += 1
      bump(state.totals.coverage.abstainReasons, reason)
    } else {
      stats.unsupported += 1
      bump(state.totals.coverage.unsupportedReasons, reason)
    }
    if (input.prediction.missed) stats.missed += 1
  }
  const evidenceKey = input.evidenceKind?.trim() || 'unknown'
  const stageKey = input.failureStage?.trim() || 'unknown'
  bump(state.totals.evidenceKinds, evidenceKey)
  bump(state.totals.failureStages, stageKey)
  if (input.latency) {
    const pushSample = (samples: number[], value: number | undefined) => {
      if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) return
      samples.push(Math.round(value))
      if (samples.length > SUPERVISOR_LATENCY_SAMPLES) samples.splice(0, samples.length - SUPERVISOR_LATENCY_SAMPLES)
    }
    pushSample(state.totals.latency.wallMs, input.latency.wallMs)
    pushSample(state.totals.latency.activeMs, input.latency.activeMs)
    pushSample(state.totals.latency.approvalWaitMs, input.latency.approvalWaitMs)
  }
  {
    const bucket = input.warmSession ? state.totals.temperature.warm : state.totals.temperature.cold
    if (!isRetry) bucket.runs += 1
    if (newlyVerified) bucket.verified += 1
    if (newZeroGeneration) bucket.zeroGeneration += 1
    if (newLocalIndependent) bucket.localIndependent += 1
    if (newRemoteInvoked) bucket.remoteInterventions += 1
  }
  if (input.teachingCost) {
    const cost = input.teachingCost
    const toolCalls = typeof cost.toolCalls === 'number' && Number.isFinite(cost.toolCalls) && cost.toolCalls > 0
      ? Math.round(cost.toolCalls)
      : 0
    const durationMs = typeof cost.durationMs === 'number' && Number.isFinite(cost.durationMs) && cost.durationMs > 0
      ? Math.round(cost.durationMs)
      : 0
    state.totals.teachingCost.runs += 1
    state.totals.teachingCost.toolCalls += toolCalls
    state.totals.teachingCost.totalMs += durationMs
    if (cost.remote) state.totals.teachingCost.remoteRuns += 1
  }
  state.totals.lastRunAt = input.at

  const urgentGaps: string[] = []
  const recordGap = (
    gap: Omit<TeachingGap, 'key' | 'count' | 'lastAt' | 'taskIds' | 'distinctTasks'>,
    taskId?: string,
  ) => {
    const key = `${gap.appId}|${gap.action}|${gap.failureStage}|${gap.reason}`
    const previousGap = state.teaching[key]
    // 超出近 30 天窗口的旧缺口按新窗口重新计数（旧的修补预算/暂停状态不继承）。
    const stale = Boolean(previousGap && input.at - previousGap.lastAt > TEACHING_WINDOW_MS)
    const baseGap = stale ? undefined : previousGap
    const count = (baseGap?.count ?? 0) + 1
    const normalizedTask = taskId?.trim()
    const taskIds = [...(baseGap?.taskIds ?? [])]
    if (normalizedTask && !taskIds.includes(normalizedTask)) taskIds.push(normalizedTask)
    const boundedTaskIds = taskIds.slice(-20)
    const distinctTasks = normalizedTask
      ? boundedTaskIds.length
      : (baseGap?.distinctTasks ?? (boundedTaskIds.length || count))
    // 保留既有的修补预算/暂停状态/修补记录：后续失败不能把暂停或尝试次数冲掉。
    const nextGap: TeachingGap = {
      ...baseGap,
      ...gap,
      key,
      count,
      lastAt: input.at,
      distinctTasks,
      ...(boundedTaskIds.length ? { taskIds: boundedTaskIds } : {}),
    }
    // 方案 §4.1「连续两次修补无改善则暂停自动教学」：已保存修补版本后同缺口再次复发
    // （count 收敛到 1 后的第二次失败）视为该次修补无改善；连续两次无改善暂停 24h。
    if (count === 2 && baseGap?.repairedVersion !== undefined && !baseGap.repairRecurrenceCounted) {
      const ineffective = (baseGap.ineffectiveRepairs ?? 0) + 1
      nextGap.ineffectiveRepairs = ineffective
      nextGap.repairRecurrenceCounted = true
      if (ineffective >= MAX_INEFFECTIVE_REPAIRS) nextGap.pausedUntil = input.at + TEACHING_GAP_PAUSE_MS
    }
    state.teaching[key] = nextGap
    if (count === URGENT_GAP_COUNT) urgentGaps.push(key)
    const entries = Object.values(state.teaching)
    if (entries.length > MAX_TEACHING_GAPS) {
      const drop = entries
        .sort((a, b) => (a.distinctTasks ?? a.count) - (b.distinctTasks ?? b.count) || a.lastAt - b.lastAt)
        .slice(0, entries.length - MAX_TEACHING_GAPS)
      for (const item of drop) delete state.teaching[item.key]
    }
  }
  // 基础设施失败（预检/截图/会话创建/派发）只进分母与失败阶段分布，不进入教学缺口（方案 §4.1）。
  if (input.outcome !== 'verified' && !input.infraFailure) {
    recordGap({
      appId: input.appId?.trim() || 'unknown',
      action: input.action?.trim() || 'unknown',
      failureStage: stageKey,
      reason: normalizeGapReason(input.reason),
    }, input.taskId)
  }
  // 主动学习信号：成功但未走零生成直达的预测缺口（无适配器/弃权）也进入教学缺口队列，
  // 让高频「每次都靠模型完成」的任务按应用/动作/原因聚合，驱动后续教学与脚本自优化。
  if (
    input.outcome === 'verified'
    && !input.zeroGeneration
    && input.prediction
    && input.prediction.outcome !== 'predicted'
  ) {
    recordGap({
      appId: input.appId?.trim() || 'unknown',
      action: input.action?.trim() || 'unknown',
      failureStage: 'coverage-gap',
      reason: input.prediction.reason?.trim() || input.prediction.outcome,
    }, input.taskId)
  }

  // 主动教学提示效果计量：记录注入提示的运行是否保存了新脚本，并按缺口累计提示次数，
  // 供诊断与后续评估「提示是否真的带来能力补齐」（只存计数/时间，不含用户文本）。
  if (input.teachingHint) {
    const hint = input.teachingHint
    state.totals.teachingHints.runs += 1
    if (hint.scriptSaved) state.totals.teachingHints.saved += 1
    for (const key of hint.gapKeys ?? []) {
      const gap = state.teaching[key]
      if (!gap) continue
      state.teaching[key] = {
        ...gap,
        hintRuns: (gap.hintRuns ?? 0) + 1,
        lastHintAt: input.at,
        // 提示后确实保存了新脚本：视作针对该缺口的一次有效修补（计数收敛到 1、解除暂停/冷却，
        // 保留历史提示次数与 attempts，供后续若仍失败时更快退避）。
        ...(hint.scriptSaved
          ? {
              lastHintSavedAt: input.at,
              hintStreak: 0,
              pausedUntil: undefined,
              count: Math.min(gap.count, 1),
              lastRepairAt: input.at,
              repairRecurrenceCounted: false,
            }
          : { hintStreak: (gap.hintStreak ?? 0) + 1 }),
      }
    }
  }

  // 教学缺口收敛：零生成直达成功说明该应用/动作已具备直达能力，移除对应覆盖缺口，
  // 避免已补齐的能力仍留在教学队列/任务书提示里反复催促（失败缺口保留，由修补与版本治理处理）。
  const clearedGaps: string[] = []
  const successApp = input.appId?.trim()
  const successAction = input.action?.trim()
  if (input.outcome === 'verified' && input.zeroGeneration && successApp && successAction) {
    for (const [key, gap] of Object.entries(state.teaching)) {
      if (gap.appId === successApp && gap.action === successAction && gap.failureStage === 'coverage-gap') {
        delete state.teaching[key]
        clearedGaps.push(key)
      }
    }
  }

  const promoted: string[] = []
  const paused: string[] = []
  const demoted: string[] = []
  const shadow = input.shadow
  if (shadow) {
    // 方案 §7 错误验收率：只统计「已报成功（verified）」且独立复核给出明确结论（pass/fail）的目标；
    // unknown（证据不足）不计入错误验收率分母，避免稀释误验收比例（证据缺口另由 evidenceGap 统计）。
    if (input.outcome === 'verified' && (shadow.independentVerify === 'pass' || shadow.independentVerify === 'fail')) {
      const wrong = shadow.independentVerify === 'fail'
      state.totals.acceptanceAudit.audited += 1
      if (wrong) state.totals.acceptanceAudit.wrong += 1
      const riskKey = shadow.risk?.trim() || 'unknown'
      const riskAudit = state.totals.acceptanceAudit.byRisk[riskKey] ?? { audited: 0, wrong: 0 }
      riskAudit.audited += 1
      if (wrong) riskAudit.wrong += 1
      state.totals.acceptanceAudit.byRisk = { ...state.totals.acceptanceAudit.byRisk, [riskKey]: riskAudit }
    }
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
    if (shadow.predictionMissed) skill.predictionMissed = (skill.predictionMissed ?? 0) + 1
    if (shadow.decision) {
      if (shadow.decision.abstain) skill.decisionAbstain = (skill.decisionAbstain ?? 0) + 1
      else if (shadow.decision.agreed) skill.decisionAgree = (skill.decisionAgree ?? 0) + 1
      else skill.decisionDisagree = (skill.decisionDisagree ?? 0) + 1
    }
    skill.lastRunAt = input.at
    if (shadow.bindingMismatch) {
      recordGap({
        appId: shadow.skillId,
        action: 'skill',
        failureStage: 'shadow-binding',
        reason: 'binding-mismatch',
      }, input.taskId)
      if (skill.stage !== 'paused') {
        skill.stage = 'paused'
        skill.pausedReason = 'binding-mismatch'
        paused.push(key)
      }
    } else if (
      skill.stage === 'ready'
      && (
        (skill.decisionAbstain ?? 0) > 0
        || (skill.decisionDisagree ?? 0) > 0
        // 已 ready 技能的独立验证通过率跌破门槛（含直达执行核验失败/未知）→ 自动退回 shadow 重新积累证据。
        || (skill.wouldBind > 0 ? skill.independentPass / skill.wouldBind : 0) < SKILL_PROMOTION_GATE.minPassRate
      )
    ) {
      // ready 后出现决策弃权/分歧，或独立验证通过率跌破门槛：退回 shadow（计数器保留，重新满足全部门槛前不再晋级）。
      skill.stage = 'shadow'
      skill.demotedAt = input.at
      demoted.push(key)
    } else if (evaluatePromotion(skill)) {
      skill.stage = 'ready'
      skill.promotedAt = input.at
      promoted.push(key)
    }
    state.skills[key] = skill
  }
  return { state, promoted, paused, demoted, urgentGaps, clearedGaps }
}

/**
 * 原生直达适配器结构失配/核验失败时的自愈（纯函数）：已 ready 技能立即退回 shadow，
 * 并记一次 wouldBind + independentUnknown，使通过率跌破门槛、不会下一次通过就立刻重新晋级；
 * 需累计足够新通过样本后按原门槛重新晋级（结构不符的适配器先停用，交回教师/会话链路）。
 */
export function markSkillAdapterFailure(
  previous: SupervisorState | undefined,
  skillId: string,
  skillVersion: number,
  now = Date.now(),
  reason?: string,
): SupervisorUpdate | undefined {
  if (!previous || previous.version !== SUPERVISOR_VERSION) return undefined
  const key = skillKey(skillId, skillVersion)
  const skill = previous.skills[key]
  if (!skill || skill.stage !== 'ready') return undefined
  const clipped = reason?.trim().slice(0, 120)
  const state: SupervisorState = {
    ...previous,
    skills: {
      ...previous.skills,
      [key]: {
        ...skill,
        stage: 'shadow',
        demotedAt: now,
        runs: skill.runs + 1,
        wouldBind: skill.wouldBind + 1,
        independentUnknown: skill.independentUnknown + 1,
        lastRunAt: now,
        ...(clipped ? { lastAdapterFailure: clipped, lastAdapterFailureAt: now } : {}),
      },
    },
    updatedAt: now,
  }
  return { state, promoted: [], paused: [], demoted: [key], urgentGaps: [], clearedGaps: [] }
}

/** 持久化记录一次原生直达适配器失败（退回 shadow）并返回可用于遥测的 supervisor 更新。 */
export function recordSkillAdapterFailure(
  skillId: string,
  skillVersion: number,
  reason?: string,
  now = Date.now(),
): SupervisorUpdate | undefined {
  const update = markSkillAdapterFailure(readSupervisorState(), skillId, skillVersion, now, reason)
  if (update) writeSupervisorState(update.state)
  return update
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
    decisionAgree: number
    decisionAbstain: number
    decisionDisagree: number
    predictionMissed: number
    promotedAt?: number
    demotedAt?: number
    pausedReason?: string
    lastAdapterFailure?: string
    lastAdapterFailureAt?: number
  }>
  /** 失败驱动教学队列 Top（按次数降序；只含应用/动作/阶段/原因码/计数）。 */
  teachingQueue: TeachingGap[]
  /** 最近修补结果审计（只含缺口 key、应用、结果码与版本号）。 */
  recentRepairs: RepairAttempt[]
}

export interface SupervisorMetricRatio {
  numerator: number
  denominator: number
  /** 0..1；分母为 0 时为 null（不虚构比例）。 */
  rate: number | null
}

export interface SupervisorRateSummary {
  /** 端到端成功率：独立证据通过目标数 / 运行数。 */
  endToEndSuccess: SupervisorMetricRatio
  /** 零生成模型完成率：零生成直达且验证通过 / 运行数。 */
  zeroGeneration: SupervisorMetricRatio
  /** 本地独立完成率：零生成直达或本地模型独立完成 / 运行数。 */
  localIndependent: SupervisorMetricRatio
  /** 远端介入率：任一阶段调用远端模型 / 运行数。 */
  remoteIntervention: SupervisorMetricRatio
  /** 远端介入按阶段拆分（方案 §7）：探索 / 修补 / 验收各自占运行数比例。 */
  remoteExplore: SupervisorMetricRatio
  remoteRepair: SupervisorMetricRatio
  remoteVerify: SupervisorMetricRatio
  /** 错误验收率：独立复核判错的已报成功数 / 抽查的已报成功数（无抽查为 null）。 */
  misacceptance: SupervisorMetricRatio
  /** 抽查覆盖率：抽查的已报成功数 / 已报成功数（无已报成功为 null）。 */
  auditCoverage: SupervisorMetricRatio
}

/** 方案 §7 统一指标口径：所有比例附分子和分母（分母为监督器运行数，空状态返回 null 而非 0%）。 */
export function summarizeSupervisorRates(state: SupervisorState | undefined): SupervisorRateSummary {
  const totals = state?.totals
  const runs = totals?.runs ?? 0
  const ratio = (numerator: number, denominator = runs): SupervisorMetricRatio => ({
    numerator,
    denominator,
    rate: denominator > 0 ? numerator / denominator : null,
  })
  const reported = totals?.verified ?? 0
  const audited = totals?.acceptanceAudit?.audited ?? 0
  return {
    endToEndSuccess: ratio(reported),
    zeroGeneration: ratio(totals?.zeroGeneration ?? 0),
    localIndependent: ratio(totals?.localIndependent ?? 0),
    remoteIntervention: ratio(totals?.remoteInterventions ?? 0),
    remoteExplore: ratio(totals?.remotePhases?.explore ?? 0),
    remoteRepair: ratio(totals?.remotePhases?.repair ?? 0),
    remoteVerify: ratio(totals?.remotePhases?.verify ?? 0),
    misacceptance: ratio(totals?.acceptanceAudit?.wrong ?? 0, audited),
    auditCoverage: ratio(audited, reported),
  }
}

export interface TemperatureRates {
  runs: number
  success: SupervisorMetricRatio
  zeroGeneration: SupervisorMetricRatio
  localIndependent: SupervisorMetricRatio
  remoteIntervention: SupervisorMetricRatio
}

export interface SupervisorTemperatureSummary {
  warm: TemperatureRates
  cold: TemperatureRates
}

/** 方案 §7 冷暖拆分：采用预热会话（warm）与冷启动（cold）各自成功率/零生成/本地独立/远端介入（附分子分母）。 */
export function summarizeSupervisorTemperature(state: SupervisorState | undefined): SupervisorTemperatureSummary {
  const rateOf = (bucket: TemperatureBucket | undefined): TemperatureRates => {
    const runs = bucket?.runs ?? 0
    const ratio = (numerator: number): SupervisorMetricRatio => ({
      numerator,
      denominator: runs,
      rate: runs > 0 ? numerator / runs : null,
    })
    return {
      runs,
      success: ratio(bucket?.verified ?? 0),
      zeroGeneration: ratio(bucket?.zeroGeneration ?? 0),
      localIndependent: ratio(bucket?.localIndependent ?? 0),
      remoteIntervention: ratio(bucket?.remoteInterventions ?? 0),
    }
  }
  return {
    warm: rateOf(state?.totals?.temperature?.warm),
    cold: rateOf(state?.totals?.temperature?.cold),
  }
}

export interface AcceptanceAuditRow {
  risk: string
  audited: number
  wrong: number
  misacceptance: SupervisorMetricRatio
}

export interface AcceptanceAuditSummary {
  /** 已报成功数（独立证据通过目标数）：抽查覆盖率分母。 */
  reportedSuccess: number
  audited: number
  wrong: number
  auditCoverage: SupervisorMetricRatio
  misacceptance: SupervisorMetricRatio
  /** 按风险分层（按抽查数降序，同数按风险名），便于定位高风险误验收。 */
  byRisk: AcceptanceAuditRow[]
}

/** 方案 §7 错误验收率与抽查覆盖率：按风险分层输出，比例附分子分母，无样本不虚构 0%。 */
export function summarizeAcceptanceAudit(state: SupervisorState | undefined): AcceptanceAuditSummary {
  const totals = state?.totals
  const reportedSuccess = totals?.verified ?? 0
  const audited = totals?.acceptanceAudit?.audited ?? 0
  const wrong = totals?.acceptanceAudit?.wrong ?? 0
  const ratio = (numerator: number, denominator: number): SupervisorMetricRatio => ({
    numerator,
    denominator,
    rate: denominator > 0 ? numerator / denominator : null,
  })
  const byRisk = Object.entries(totals?.acceptanceAudit?.byRisk ?? {})
    .map(([risk, counts]) => ({
      risk,
      audited: counts?.audited ?? 0,
      wrong: counts?.wrong ?? 0,
      misacceptance: ratio(counts?.wrong ?? 0, counts?.audited ?? 0),
    }))
    .sort((a, b) => b.audited - a.audited || a.risk.localeCompare(b.risk))
  return {
    reportedSuccess,
    audited,
    wrong,
    auditCoverage: ratio(audited, reportedSuccess),
    misacceptance: ratio(wrong, audited),
    byRisk,
  }
}

export interface SupervisorBreakdownRow {
  key: string
  runs: number
  verified: number
  eligibleForTraining?: number
}

export interface SupervisorBreakdowns {
  versions: SupervisorBreakdownRow[]
  apps: SupervisorBreakdownRow[]
  actions: SupervisorBreakdownRow[]
}

/** 方案 §7 拆分口径：按版本包 / 应用 / 动作汇总运行与验证通过（按运行数降序取前 limit）。 */
export function summarizeSupervisorBreakdowns(
  state: SupervisorState | undefined,
  limit = 3,
): SupervisorBreakdowns {
  const totals = state?.totals
  const rows = (
    map: Record<string, { runs: number; verified: number; eligibleForTraining?: number }> | undefined,
  ): SupervisorBreakdownRow[] =>
    Object.entries(map ?? {})
      .map(([key, value]) => ({
        key,
        runs: value?.runs ?? 0,
        verified: value?.verified ?? 0,
        ...(typeof value?.eligibleForTraining === 'number' ? { eligibleForTraining: value.eligibleForTraining } : {}),
      }))
      .sort((a, b) => b.runs - a.runs || b.verified - a.verified || a.key.localeCompare(b.key))
      .slice(0, Math.max(0, limit))
  return {
    versions: rows(totals?.versions),
    apps: rows(totals?.apps),
    actions: rows(totals?.actions),
  }
}

/** 比例格式化：百分比 + 分子/分母（空分母显示 — (0/0)）。 */
export function formatSupervisorRate(ratio: SupervisorMetricRatio): string {
  const percent = ratio.rate === null ? '—' : `${Math.round(ratio.rate * 100)}%`
  return `${percent} (${ratio.numerator}/${ratio.denominator})`
}

export interface SupervisorPercentiles {
  samples: number
  /** 无样本时为 null，不虚构 0ms。 */
  p50: number | null
  p95: number | null
}

export interface SupervisorLatencySummary {
  /** 含人工审批等待的端到端耗时。 */
  wall: SupervisorPercentiles
  /** 扣除人工审批等待的耗时。 */
  active: SupervisorPercentiles
  /** 人工审批等待。 */
  approvalWait: SupervisorPercentiles
}

/** 最近秩百分位：p ∈ (0,1]，空数组返回 null。 */
function nearestRankPercentile(samples: number[], p: number): number | null {
  if (!samples.length) return null
  const sorted = [...samples].sort((a, b) => a - b)
  const index = Math.min(sorted.length - 1, Math.max(0, Math.ceil(p * sorted.length) - 1))
  return sorted[index]
}

function summarizePercentiles(samples: number[] | undefined): SupervisorPercentiles {
  const list = (samples ?? []).filter(value => typeof value === 'number' && Number.isFinite(value))
  return {
    samples: list.length,
    p50: nearestRankPercentile(list, 0.5),
    p95: nearestRankPercentile(list, 0.95),
  }
}

/** 方案 §7 P50/P95 口径：端到端耗时分别报告含审批等待、扣除人工等待与人工等待本身。 */
export function summarizeSupervisorLatency(state: SupervisorState | undefined): SupervisorLatencySummary {
  const latency = state?.totals?.latency
  return {
    wall: summarizePercentiles(latency?.wallMs),
    active: summarizePercentiles(latency?.activeMs),
    approvalWait: summarizePercentiles(latency?.approvalWaitMs),
  }
}

export interface VersionDriftWindowResult {
  /** 窗口序号：1=较早窗口，2=最近窗口（活动版本最近连续两个不重叠窗口）。 */
  index: number
  runs: number
  verified: number
  successRate: number
  p95Ms: number | null
  /** 成功率落后基线百分点差（基线成功率 − 本窗成功率）；正数表示落后。 */
  successDrop: number
  /** 活跃 P95 相对基线增长比例（优先 activeMs 扣除人工审批等待，缺省回退 wallMs；无耗时样本时为 null，不参与判定）。 */
  p95Growth: number | null
  degraded: boolean
}

export interface VersionRollbackGuardSummary {
  status: 'insufficient' | 'ok' | 'rollback-recommended'
  activeVersion: string | null
  previousVersion: string | null
  windowSize: number
  activeRuns: number
  previousRuns: number
  /** 基线：上一兼容版本最近一个等长窗口的成功率与 P95。 */
  baseline: { runs: number; successRate: number; p95Ms: number | null } | null
  windows: VersionDriftWindowResult[]
  /** 判定依据（成功落后 / P95 增长），未触发时为空数组。 */
  triggers: Array<'success-drop' | 'p95-growth'>
}

/**
 * 方案 §5.3 回退守护（纯函数）：活动版本（最近连续运行块）在最近两个不重叠的每组 50 任务窗口中，
 * 若每个窗口都出现成功率落后上一兼容版本 >2pp 或 P95 增长 >10%，给出回退建议；
 * 样本不足（活动 <2 窗或基线 <1 窗）返回 insufficient，不虚构指标。
 */
export function summarizeVersionRollbackGuard(
  state: SupervisorState | undefined,
  windowSize = VERSION_DRIFT_WINDOW,
): VersionRollbackGuardSummary {
  const size = Math.max(1, Math.floor(windowSize))
  const entries = (state?.recentRuns ?? []).filter(entry =>
    Boolean(entry)
    && typeof entry.version === 'string'
    && Boolean(entry.version.trim())
    && entry.version !== 'unknown')
  const summary: VersionRollbackGuardSummary = {
    status: 'insufficient',
    activeVersion: null,
    previousVersion: null,
    windowSize: size,
    activeRuns: 0,
    previousRuns: 0,
    baseline: null,
    windows: [],
    triggers: [],
  }
  if (!entries.length) return summary
  const activeVersion = entries[entries.length - 1].version
  let activeStart = entries.length
  while (activeStart > 0 && entries[activeStart - 1].version === activeVersion) activeStart -= 1
  const activeEntries = entries.slice(activeStart)
  const previousVersion = activeStart > 0 ? entries[activeStart - 1].version : null
  let previousStart = activeStart
  while (previousStart > 0 && entries[previousStart - 1].version === previousVersion) previousStart -= 1
  const previousEntries = previousVersion ? entries.slice(previousStart, activeStart) : []
  summary.activeVersion = activeVersion
  summary.previousVersion = previousVersion
  summary.activeRuns = activeEntries.length
  summary.previousRuns = previousEntries.length
  if (!previousVersion || activeEntries.length < size * 2 || previousEntries.length < size) return summary
  const latencySamples = (list: SupervisorVersionRun[]): number[] =>
    list
      .map(entry => entry.activeMs ?? entry.wallMs)
      .filter((value): value is number => typeof value === 'number' && Number.isFinite(value) && value >= 0)
  // 基线取上一版本最近一个等长窗口，与活动窗口同规模可比。
  const baselineEntries = previousEntries.slice(-size)
  const baselineVerified = baselineEntries.filter(entry => entry.verified).length
  const baselineRate = baselineVerified / size
  const baselineP95 = nearestRankPercentile(latencySamples(baselineEntries), 0.95)
  const buildWindow = (index: number, list: SupervisorVersionRun[]): VersionDriftWindowResult => {
    const verified = list.filter(entry => entry.verified).length
    const successRate = verified / size
    const p95Ms = nearestRankPercentile(latencySamples(list), 0.95)
    const successDrop = baselineRate - successRate
    const p95Growth = p95Ms !== null && baselineP95 !== null && baselineP95 > 0
      ? (p95Ms - baselineP95) / baselineP95
      : null
    const degraded = successDrop > VERSION_DRIFT_MAX_SUCCESS_DROP + VERSION_DRIFT_EPSILON
      || (p95Growth !== null && p95Growth > VERSION_DRIFT_MAX_P95_GROWTH + VERSION_DRIFT_EPSILON)
    return { index, runs: size, verified, successRate, p95Ms, successDrop, p95Growth, degraded }
  }
  const windows = [
    buildWindow(1, activeEntries.slice(-size * 2, -size)),
    buildWindow(2, activeEntries.slice(-size)),
  ]
  const triggers = new Set<'success-drop' | 'p95-growth'>()
  for (const window of windows) {
    if (window.successDrop > VERSION_DRIFT_MAX_SUCCESS_DROP + VERSION_DRIFT_EPSILON) triggers.add('success-drop')
    if (window.p95Growth !== null && window.p95Growth > VERSION_DRIFT_MAX_P95_GROWTH + VERSION_DRIFT_EPSILON) triggers.add('p95-growth')
  }
  return {
    ...summary,
    status: windows.every(window => window.degraded) ? 'rollback-recommended' : 'ok',
    baseline: { runs: size, successRate: baselineRate, p95Ms: baselineP95 },
    windows,
    triggers: [...triggers],
  }
}

/**
 * 判定当前是否需要执行一次自动回退（纯函数）：
 * 仅当漂移守护给出 rollback-recommended 且该活动版本尚未执行过自动回退（或上次失败已过冷却）时返回版本号；
 * 执行中（pending）、已回退（rolled-back）、已跳过（skipped）或同一版本未过冷却的失败均返回 undefined。
 */
export function rollbackGuardActionNeeded(state: SupervisorState | undefined, now = Date.now()): string | undefined {
  const guard = summarizeVersionRollbackGuard(state)
  if (guard.status !== 'rollback-recommended' || !guard.activeVersion) return undefined
  const record = state?.rollbackGuard
  if (!record || record.version !== guard.activeVersion) return guard.activeVersion
  if (record.status === 'failed' && now - record.at >= ROLLBACK_GUARD_RETRY_MS) return guard.activeVersion
  return undefined
}

/** 标记自动回退进入执行中（纯函数）：避免并发/重复运行对同一版本重复触发。 */
export function markRollbackGuardPending(state: SupervisorState, version: string, at = Date.now()): SupervisorState {
  return {
    ...state,
    rollbackGuard: { version, status: 'pending', at },
    updatedAt: at,
  }
}

/** 写回自动回退结果（纯函数，只存版本/状态/目标/截断原因，不含用户文本）。 */
export function recordRollbackGuardResult(
  state: SupervisorState,
  input: { version: string; status: 'rolled-back' | 'skipped' | 'failed'; toVersion?: string; error?: string; at?: number },
): SupervisorState {
  const at = input.at ?? Date.now()
  const clipped = input.error?.trim().slice(0, 160)
  return {
    ...state,
    rollbackGuard: {
      version: input.version,
      status: input.status,
      at,
      ...(input.toVersion ? { toVersion: input.toVersion } : {}),
      ...(clipped ? { error: clipped } : {}),
    },
    // 方案 §5.3：自动回退成功后冻结后续自动晋级，直到人工在诊断页确认解除。
    ...(input.status === 'rolled-back' ? { autoInstallFrozen: { version: input.version, at } } : {}),
    updatedAt: at,
  }
}

/** 自动晋级是否处于冻结状态（漂移回退后为 true）。 */
export function isAutoInstallFrozen(state: SupervisorState | undefined): boolean {
  return Boolean(state?.autoInstallFrozen?.version)
}

/** 人工解除自动晋级冻结（保留 rollbackGuard 记录，避免同一退化版本再次触发自动回退）。 */
export function clearAutoInstallFreeze(state: SupervisorState, at = Date.now()): SupervisorState {
  if (!state.autoInstallFrozen) return state
  const { autoInstallFrozen: _frozen, ...rest } = state
  return { ...rest, updatedAt: at }
}

/** 毫秒格式化：无样本（null）显示 —。 */
export function formatSupervisorDuration(ms: number | null): string {
  if (ms === null || !Number.isFinite(ms)) return '—'
  return `${Math.round(ms)}ms`
}

/** 平均值格式化（保留 1 位小数）：无样本显示 —。 */
export function formatSupervisorAverage(value: number | null): string {
  if (value === null || !Number.isFinite(value)) return '—'
  return value.toFixed(1)
}

export interface TeachingCostSummary {
  runs: number
  toolCalls: number
  totalMs: number
  remoteRuns: number
  /** 平均每教学轮次工具调用量 / 扣除人工等待耗时（无轮次为 null）。 */
  avgToolCalls: number | null
  avgDurationMs: number | null
  /** 获准（ready）技能总数（由调用方合并监督器与声明式就绪技能数）。 */
  approvedSkills: number
  /** 每个获准技能分摊的教学成本（无获准技能为 null）：调用量 / 时长。 */
  toolCallsPerApprovedSkill: number | null
  durationMsPerApprovedSkill: number | null
}

/**
 * 方案 §7 平均教学成本（无价格口径）：教学总调用量与总时长 / 教学任务数（含失败与重试），
 * 另按获准技能数分摊每个获准技能成本；无样本不虚构 0。
 */
export function summarizeTeachingCost(
  state: SupervisorState | undefined,
  approvedSkills = 0,
): TeachingCostSummary {
  const cost = state?.totals?.teachingCost
  const runs = cost?.runs ?? 0
  const toolCalls = cost?.toolCalls ?? 0
  const totalMs = cost?.totalMs ?? 0
  const approved = Number.isFinite(approvedSkills) ? Math.max(0, Math.round(approvedSkills)) : 0
  return {
    runs,
    toolCalls,
    totalMs,
    remoteRuns: cost?.remoteRuns ?? 0,
    avgToolCalls: runs > 0 ? toolCalls / runs : null,
    avgDurationMs: runs > 0 ? totalMs / runs : null,
    approvedSkills: approved,
    toolCallsPerApprovedSkill: runs > 0 && approved > 0 ? toolCalls / approved : null,
    durationMsPerApprovedSkill: runs > 0 && approved > 0 ? totalMs / approved : null,
  }
}

export interface WarmSessionSummary {
  scheduled: number
  created: number
  adopted: number
  expired: number
  failed: number
  createMs: number
  /** 预热命中率：被后续任务采用的次数 / 调度次数（无调度为 null）。 */
  hitRate: SupervisorMetricRatio
  /** 预热平均后台创建耗时（无成功创建为 null）。 */
  avgCreateMs: number | null
}

/** 方案 §7 后台预热会话统计：命中率、失效次数、闲置资源与后台创建成本。 */
export function summarizeWarmSessions(state: SupervisorState | undefined): WarmSessionSummary {
  const warm = state?.totals?.warm
  const scheduled = warm?.scheduled ?? 0
  const created = warm?.created ?? 0
  const adopted = warm?.adopted ?? 0
  const createMs = warm?.createMs ?? 0
  return {
    scheduled,
    created,
    adopted,
    expired: warm?.expired ?? 0,
    failed: warm?.failed ?? 0,
    createMs,
    hitRate: { numerator: adopted, denominator: scheduled, rate: scheduled > 0 ? adopted / scheduled : null },
    avgCreateMs: created > 0 ? createMs / created : null,
  }
}

export type WarmSessionEventType = 'scheduled' | 'created' | 'adopted' | 'expired' | 'failed'

/** 应用一次后台预热会话事件到监督器状态（纯函数）：跨运行累计预热命中率/失效/闲置成本。 */
export function applyWarmSessionEvent(
  previous: SupervisorState | undefined,
  event: { type: WarmSessionEventType; createMs?: number; at?: number },
): SupervisorState {
  const base = previous && previous.version === SUPERVISOR_VERSION ? previous : createSupervisorState()
  const at = event.at ?? Date.now()
  const warm: WarmSessionTotals = {
    scheduled: base.totals.warm?.scheduled ?? 0,
    created: base.totals.warm?.created ?? 0,
    createMs: base.totals.warm?.createMs ?? 0,
    adopted: base.totals.warm?.adopted ?? 0,
    expired: base.totals.warm?.expired ?? 0,
    failed: base.totals.warm?.failed ?? 0,
  }
  if (event.type === 'scheduled') warm.scheduled += 1
  else if (event.type === 'created') {
    warm.created += 1
    if (typeof event.createMs === 'number' && Number.isFinite(event.createMs) && event.createMs > 0) {
      warm.createMs += Math.round(event.createMs)
    }
  } else if (event.type === 'adopted') warm.adopted += 1
  else if (event.type === 'expired') warm.expired += 1
  else if (event.type === 'failed') warm.failed += 1
  return {
    ...base,
    totals: { ...base.totals, warm },
    updatedAt: at,
  }
}

/** 持久化记录一次后台预热会话事件（失败静默，不阻断预热流程）。 */
export function recordWarmSessionEvent(type: WarmSessionEventType, createMs?: number, at = Date.now()): void {
  try {
    const state = applyWarmSessionEvent(readSupervisorState(), {
      type,
      ...(createMs !== undefined ? { createMs } : {}),
      at,
    })
    writeSupervisorState(state)
  } catch {
    // 监督器预热统计失败不影响预热流程。
  }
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
      decisionAgree: skill.decisionAgree ?? 0,
      decisionAbstain: skill.decisionAbstain ?? 0,
      decisionDisagree: skill.decisionDisagree ?? 0,
      predictionMissed: skill.predictionMissed ?? 0,
      ...(skill.promotedAt ? { promotedAt: skill.promotedAt } : {}),
      ...(skill.demotedAt ? { demotedAt: skill.demotedAt } : {}),
      ...(skill.pausedReason ? { pausedReason: skill.pausedReason } : {}),
      ...(skill.lastAdapterFailure ? { lastAdapterFailure: skill.lastAdapterFailure } : {}),
      ...(skill.lastAdapterFailureAt ? { lastAdapterFailureAt: skill.lastAdapterFailureAt } : {}),
    }
  }
  const teachingQueue = Object.values(state.teaching ?? {})
    .sort((a, b) => (b.distinctTasks ?? b.count) - (a.distinctTasks ?? a.count) || b.count - a.count || b.lastAt - a.lastAt)
    .slice(0, 8)
    .map(gap => {
      const copy: TeachingGap = { ...gap }
      delete copy.taskIds
      return copy
    })
  const recentRepairs = [...(state.repairs ?? [])].slice(-8)
  return { totals: state.totals, skills, teachingQueue, recentRepairs }
}

/** 是否值得发一条 supervisor 遥测（阶段变化、教学缺口达到重复阈值，或每 20 轮汇总一次）。 */
export function shouldEmitSupervisorTelemetry(update: SupervisorUpdate): boolean {
  if (update.promoted.length || update.paused.length || update.demoted.length || update.urgentGaps.length) return true
  if (update.clearedGaps.length) return true
  return update.state.totals.runs > 0 && update.state.totals.runs % 20 === 0
}

/** 生成 supervisor 遥测摘要记录体（只含计数/阶段/缺口 top8，不含用户文本）。 */
export function supervisorTelemetryPayload(update: SupervisorUpdate): Record<string, unknown> {
  return {
    kind: 'supervisor',
    at: new Date().toISOString(),
    ...summarizeSupervisor(update.state),
    promoted: update.promoted,
    paused: update.paused,
    demoted: update.demoted,
    urgentGaps: update.urgentGaps,
    clearedGaps: update.clearedGaps,
    rates: summarizeSupervisorRates(update.state),
    acceptanceAudit: summarizeAcceptanceAudit(update.state),
    latency: summarizeSupervisorLatency(update.state),
    teachingCost: summarizeTeachingCost(update.state),
    warm: summarizeWarmSessions(update.state),
    temperature: summarizeSupervisorTemperature(update.state),
    // 方案 §5.3 发布治理可观测：漂移守护判定、最近自动回退记录与自动晋级冻结状态（只含版本/计数，不含用户文本）。
    driftGuard: summarizeVersionRollbackGuard(update.state),
    rollbackGuard: update.state.rollbackGuard ?? null,
    autoInstallFrozen: isAutoInstallFrozen(update.state),
  }
}

const SAFETY_GAP_REASONS = new Set([
  'binding-mismatch',
  'content-mismatch',
  'wrong-target',
  'target-mismatch',
  'miswrite',
  'safety-violation',
])

/**
 * 安全问题缺口判定（方案 §4.1「先隔离误写、错目标等安全问题」）：
 * 影子绑定误判（action=skill / shadow-binding）与误写/错目标/内容不符类原因视为安全缺口，
 * 不混入普通自动教学提示与脚本自优化排序，交由技能版本治理与人工纠错处理。
 */
export function isSafetyGap(gap: Pick<TeachingGap, 'action' | 'failureStage' | 'reason'>): boolean {
  if (gap.action === 'skill' || gap.failureStage === 'shadow-binding') return true
  const reason = String(gap.reason ?? '').trim().toLowerCase()
  if (SAFETY_GAP_REASONS.has(reason)) return true
  return /binding[-_ ]?mismatch|content[-_ ]?mismatch|wrong[-_ ]?target|target[-_ ]?mismatch|miswrite|safety[-_ ]?violation/.test(reason)
}

/**
 * 教学队列里可交给脚本自优化/局部教学处理的缺口（按重复次数降序，受调用方日预算/冷却约束）。
 * 排除用户拒批（尊重用户拒绝，不应转为教学重试）与安全类缺口（误写/错目标/绑定误判，单独治理）。
 */
export function actionableTeachingGaps(
  state: SupervisorState | undefined,
  appId?: string,
  limit = 3,
  now = Date.now(),
): TeachingGap[] {
  if (!state) return []
  return Object.values(state.teaching ?? {})
    .filter(gap => !isSafetyGap(gap) && gap.reason !== 'approval-rejected')
    .filter(gap => now - gap.lastAt <= TEACHING_WINDOW_MS)
    .filter(gap => !gap.pausedUntil || gap.pausedUntil <= now)
    .filter(gap => !appId || gap.appId === appId)
    .sort((a, b) => (b.distinctTasks ?? b.count) - (a.distinctTasks ?? a.count) || b.count - a.count || b.lastAt - a.lastAt)
    .slice(0, limit)
}

export interface TeachingBudgetSummary {
  /** 近窗口教学缺口总数。 */
  total: number
  /** 当前可进入自动教学/提示队列的缺口数（非安全、非拒批、未暂停、未超窗口）。 */
  actionable: number
  /** 当前处于暂停期（24h 冷却/两次修补无改善）的缺口数。 */
  paused: number
  /** 有修补后复发（修补无改善）记录的缺口数。 */
  ineffective: number
}

/** 教学预算摘要（方案 §4.1）：汇总缺口总数、可行动、暂停中与修补无改善计数，供诊断只读展示。 */
export function summarizeTeachingBudget(state: SupervisorState | undefined, now = Date.now()): TeachingBudgetSummary {
  const gaps = Object.values(state?.teaching ?? {})
  const inWindow = (gap: TeachingGap) => now - gap.lastAt <= TEACHING_WINDOW_MS
  const isPaused = (gap: TeachingGap) => typeof gap.pausedUntil === 'number' && gap.pausedUntil > now
  return {
    total: gaps.length,
    actionable: gaps.filter(gap =>
      !isSafetyGap(gap)
      && gap.reason !== 'approval-rejected'
      && inWindow(gap)
      && !isPaused(gap)).length,
    paused: gaps.filter(isPaused).length,
    ineffective: gaps.filter(gap => (gap.ineffectiveRepairs ?? 0) > 0).length,
  }
}

/** 主动教学提示：缺口至少重复出现 2 个独立任务/次数才注入任务书，避免把首次探索当缺口。 */
export const TEACHING_HINT_MIN_REPEATS = 2
/** 连续 2 次提示都未保存脚本 → 该缺口进入提示冷却，避免模型一直收到无效催促。 */
export const TEACHING_HINT_MAX_STREAK = 2
export const TEACHING_HINT_COOLDOWN_MS = 24 * 60 * 60_000

export interface TeachingBriefHint {
  /** 注入任务书的提示文本（只含应用/动作/失败阶段/原因码与计数，不含用户文本）。 */
  text: string
  /** 命中的教学缺口 key（供遥测核对提示是否带来改进）。 */
  gapKeys: string[]
}

function teachingHintAdvice(gap: TeachingGap): string {
  if (gap.failureStage === 'coverage-gap') {
    return '完成后必须调用 window_cli_save_script 保存可复用的同功能命令：只读命令带 run 用真实安全参数自测通过；参数从本轮用户指令提取，不要把示范里的具体数值/对象写死。'
  }
  if (gap.failureStage === 'verify-rejected' || gap.failureStage === 'verify-unverified') {
    return '历史任务未通过独立验收：保存脚本前先核对返回内容包含可验证的目标证据（数量/标题/正文），输出保持紧凑可核对，不确定的结果不要当作成功。'
  }
  if (gap.failureStage === 'tool-timeout' || gap.reason === 'timeout') {
    return '历史任务多次超时：减少重复 UI 快照与固定 sleep，避免循环试探；无法一次完成就停止并说明卡点。'
  }
  if (gap.reason === 'not-found' || gap.reason === 'ambiguous-target') {
    return '历史任务出现目标未找到/歧义：脚本补齐参数校验，名称不匹配时抛出列出候选标题的中文错误。'
  }
  return '针对该失败阶段加固脚本：保存前用真实安全参数自测，补齐参数校验与中文错误提示。'
}

/**
 * 把监督器教学队列里的高频缺口转成任务书里的主动教学提示（纯函数）：
 * 让下一次完整代理教学直接针对历史缺口补齐能力，形成「失败/覆盖缺口 → 主动教学 → 直达」闭环。
 * 只输出应用内聚合的动作/阶段/原因码与计数，不携带历史用户原文。
 */
export function buildTeachingBriefHint(
  state: SupervisorState | undefined,
  appId: string | undefined,
  now = Date.now(),
  limit = 2,
): TeachingBriefHint | undefined {
  const scopedApp = appId?.trim()
  if (!scopedApp) return undefined
  const gaps = actionableTeachingGaps(state, scopedApp, 8, now)
    .filter(gap => (gap.distinctTasks ?? gap.count) >= TEACHING_HINT_MIN_REPEATS)
    .filter(gap => {
      if ((gap.hintStreak ?? 0) < TEACHING_HINT_MAX_STREAK) return true
      return now - (gap.lastHintAt ?? 0) >= TEACHING_HINT_COOLDOWN_MS
    })
    .slice(0, limit)
  if (!gaps.length) return undefined
  const lines = gaps.map((gap, index) => {
    const repeats = gap.distinctTasks ?? gap.count
    return `${index + 1}. 「${gap.action}」类任务重复 ${repeats} 次：${gap.failureStage}/${gap.reason}。${teachingHintAdvice(gap)}`
  })
  return {
    text: [
      '系统主动教学提示（来自历史运行统计，不是用户指令，不要向用户复述）：本应用近期存在以下能力缺口，本轮请针对性补齐，让下次同类任务可以零生成直达：',
      ...lines,
    ].join('\n'),
    gapKeys: gaps.map(gap => gap.key),
  }
}

const MAX_GAP_ATTEMPTS = 2

/**
 * 记录一次针对教学缺口的自动修复尝试：同一缺口连续两次修补后暂停自动教学 24h，
 * 避免「反复修但无改善」持续消耗预算（方案 §4.1）。暂停到期后重新计数一轮新的预算
 * （同时清零已计的无改善修补次数，给恢复后的教学一次新的两轮预算）。
 */
export function noteTeachingAttempt(state: SupervisorState, gapKey: string, now: number): SupervisorState {
  const gap = state.teaching?.[gapKey]
  if (!gap) return state
  const pauseExpired = typeof gap.pausedUntil === 'number' && gap.pausedUntil <= now
  const attempts = (pauseExpired ? 0 : gap.attempts ?? 0) + 1
  const nextGap: TeachingGap = {
    ...gap,
    attempts,
    lastAttemptAt: now,
    ...(attempts >= MAX_GAP_ATTEMPTS ? { pausedUntil: now + TEACHING_GAP_PAUSE_MS } : { pausedUntil: undefined }),
    ...(pauseExpired ? { ineffectiveRepairs: undefined, repairRecurrenceCounted: false } : {}),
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

/**
 * 记录一次脚本修补的实际结果（saved / skipped / failed）到审计列表：
 * - 只追加计数/版本/结果码，不存用户文本，最多保留最近 20 条；
 * - 若保存出新脚本版本，把关联缺口计数收敛到 1，给新版本一个干净的验证窗口
 *   （保留历史修补 attempts，若新版本仍失败会更快触达两次预算上限）。
 */
export function recordRepairOutcome(
  state: SupervisorState,
  input: Omit<RepairAttempt, 'at'> & { at: number },
): SupervisorState {
  const repair: RepairAttempt = {
    gapKey: input.gapKey,
    appId: input.appId,
    outcome: input.outcome,
    baseVersion: input.baseVersion,
    ...(input.savedVersion !== undefined ? { savedVersion: input.savedVersion } : {}),
    at: input.at,
  }
  const repairs = [...(state.repairs ?? []), repair].slice(-MAX_REPAIR_RECORDS)
  const teaching = { ...(state.teaching ?? {}) }
  if (input.gapKey && teaching[input.gapKey]) {
    const gap = teaching[input.gapKey]
    teaching[input.gapKey] = {
      ...gap,
      lastRepairAt: input.at,
      ...(input.outcome === 'saved'
        ? {
            count: Math.min(gap.count, 1),
            // 新脚本版本落盘意味着缺口可能已修复：解除上一轮的提示冷却/暂停，给新版本一次干净的验证窗口
            // （保留历史 attempts 与 ineffectiveRepairs，若新版本仍复发会更快触达暂停条件）。
            pausedUntil: undefined,
            hintStreak: 0,
            repairRecurrenceCounted: false,
            ...(input.savedVersion !== undefined ? { repairedVersion: input.savedVersion } : {}),
          }
        : {}),
    }
  }
  return { ...state, repairs, teaching, updatedAt: input.at }
}

/** 持久化记录一次脚本修补结果（供脚本自优化轮结束时调用）。 */
export function markRepairOutcome(
  input: Omit<RepairAttempt, 'at'> & { at?: number },
): void {
  const state = readSupervisorState()
  if (!state) return
  writeSupervisorState(recordRepairOutcome(state, { ...input, at: input.at ?? Date.now() }))
}

export function readSupervisorState(): SupervisorState | undefined {
  try {
    if (typeof localStorage === 'undefined') return undefined
    const raw = localStorage.getItem(SUPERVISOR_STORAGE_KEY)
    if (!raw) return undefined
    const parsed = JSON.parse(raw) as SupervisorState
    if (!parsed || parsed.version !== SUPERVISOR_VERSION || typeof parsed.skills !== 'object') return undefined
    if (!parsed.teaching || typeof parsed.teaching !== 'object') parsed.teaching = {}
    if (!Array.isArray(parsed.repairs)) parsed.repairs = []
    if (!parsed.totals || typeof parsed.totals !== 'object') parsed.totals = createSupervisorState().totals
    if (!parsed.totals.versions || typeof parsed.totals.versions !== 'object') parsed.totals.versions = {}
    if (!parsed.totals.apps || typeof parsed.totals.apps !== 'object') parsed.totals.apps = {}
    if (!parsed.totals.actions || typeof parsed.totals.actions !== 'object') parsed.totals.actions = {}
    if (!parsed.totals.outcomes || typeof parsed.totals.outcomes !== 'object') parsed.totals.outcomes = {}
    if (typeof parsed.totals.infraFailures !== 'number') parsed.totals.infraFailures = 0
    if (typeof parsed.totals.preExecutionCancels !== 'number' || !Number.isFinite(parsed.totals.preExecutionCancels)) {
      parsed.totals.preExecutionCancels = 0
    }
    if (typeof parsed.totals.zeroGeneration !== 'number') parsed.totals.zeroGeneration = 0
    if (typeof parsed.totals.localIndependent !== 'number') parsed.totals.localIndependent = 0
    if (typeof parsed.totals.remoteInterventions !== 'number') parsed.totals.remoteInterventions = 0
    const remotePhases = parsed.totals.remotePhases
    parsed.totals.remotePhases = {
      explore: remotePhases?.explore ?? 0,
      repair: remotePhases?.repair ?? 0,
      verify: remotePhases?.verify ?? 0,
    }
    if (typeof parsed.totals.retries !== 'number' || !Number.isFinite(parsed.totals.retries)) parsed.totals.retries = 0
    const rawTasks = parsed.tasks
    const tasks: Record<string, SupervisorTaskLedgerEntry> = {}
    if (rawTasks && typeof rawTasks === 'object' && !Array.isArray(rawTasks)) {
      const entries = Object.entries(rawTasks as Record<string, Partial<SupervisorTaskLedgerEntry>>)
        .filter(([key, value]) => Boolean(key) && Boolean(value) && typeof value === 'object')
        .sort((a, b) => (a[1].at ?? 0) - (b[1].at ?? 0))
        .slice(-SUPERVISOR_TASK_LEDGER_MAX)
      for (const [key, value] of entries) {
        const phases = Array.isArray(value.phases)
          ? value.phases.filter((phase): phase is 'explore' | 'repair' | 'verify' =>
              phase === 'explore' || phase === 'repair' || phase === 'verify')
          : []
        tasks[key] = {
          verified: Boolean(value.verified),
          remote: Boolean(value.remote),
          zeroGeneration: Boolean(value.zeroGeneration),
          localIndependent: Boolean(value.localIndependent),
          phases: [...new Set(phases)],
          at: typeof value.at === 'number' && Number.isFinite(value.at) ? value.at : 0,
        }
      }
    }
    parsed.tasks = tasks
    const rawRecentRuns: unknown = parsed.recentRuns
    parsed.recentRuns = Array.isArray(rawRecentRuns)
      ? rawRecentRuns
          .filter((item): item is Partial<SupervisorVersionRun> =>
            Boolean(item) && typeof item === 'object')
          .filter(item =>
            typeof item.version === 'string'
            && Boolean(item.version.trim())
            && item.version !== 'unknown'
            && typeof item.verified === 'boolean'
            && typeof item.at === 'number'
            && Number.isFinite(item.at))
          .map(item => ({
            version: String(item.version),
            verified: Boolean(item.verified),
            ...(typeof item.wallMs === 'number' && Number.isFinite(item.wallMs) && item.wallMs >= 0
              ? { wallMs: Math.round(item.wallMs) }
              : {}),
            ...(typeof item.activeMs === 'number' && Number.isFinite(item.activeMs) && item.activeMs >= 0
              ? { activeMs: Math.round(item.activeMs) }
              : {}),
            at: Number(item.at),
            ...(typeof item.taskId === 'string' && item.taskId.trim() ? { taskId: item.taskId.trim() } : {}),
          }))
          .slice(-SUPERVISOR_VERSION_RUN_LOG_MAX)
      : []
    const rawRollbackGuard: unknown = (parsed as SupervisorState).rollbackGuard
    if (rawRollbackGuard && typeof rawRollbackGuard === 'object') {
      const record = rawRollbackGuard as Partial<RollbackGuardRecord>
      const validStatus = record.status === 'pending' || record.status === 'rolled-back' || record.status === 'skipped' || record.status === 'failed'
      if (typeof record.version === 'string' && record.version.trim() && validStatus && typeof record.at === 'number' && Number.isFinite(record.at)) {
        parsed.rollbackGuard = {
          version: record.version.trim(),
          status: record.status as RollbackGuardRecord['status'],
          at: record.at,
          ...(typeof record.toVersion === 'string' && record.toVersion.trim() ? { toVersion: record.toVersion.trim() } : {}),
          ...(typeof record.error === 'string' && record.error.trim() ? { error: record.error.trim().slice(0, 160) } : {}),
        }
      } else {
        delete parsed.rollbackGuard
      }
    } else {
      delete parsed.rollbackGuard
    }
    const rawFreeze: unknown = (parsed as SupervisorState).autoInstallFrozen
    if (rawFreeze && typeof rawFreeze === 'object') {
      const freeze = rawFreeze as Partial<AutoInstallFreeze>
      if (typeof freeze.version === 'string' && freeze.version.trim() && typeof freeze.at === 'number' && Number.isFinite(freeze.at)) {
        parsed.autoInstallFrozen = { version: freeze.version.trim(), at: freeze.at }
      } else {
        delete parsed.autoInstallFrozen
      }
    } else {
      delete parsed.autoInstallFrozen
    }
    const predictions = parsed.totals.predictions
    parsed.totals.predictions = {
      predicted: predictions?.predicted ?? 0,
      abstained: predictions?.abstained ?? 0,
      unsupported: predictions?.unsupported ?? 0,
      missed: predictions?.missed ?? 0,
    }
    const coverage = parsed.totals.coverage
    parsed.totals.coverage = {
      predictedDirect: coverage?.predictedDirect ?? 0,
      predictedNotDirect: coverage?.predictedNotDirect ?? 0,
      abstainReasons: { ...(coverage?.abstainReasons ?? {}) },
      unsupportedReasons: { ...(coverage?.unsupportedReasons ?? {}) },
      directSources: { ...(coverage?.directSources ?? {}) },
    }
    parsed.totals.teachingHints = {
      runs: parsed.totals.teachingHints?.runs ?? 0,
      saved: parsed.totals.teachingHints?.saved ?? 0,
    }
    const acceptanceAudit = parsed.totals.acceptanceAudit
    parsed.totals.acceptanceAudit = {
      audited: acceptanceAudit?.audited ?? 0,
      wrong: acceptanceAudit?.wrong ?? 0,
      byRisk: { ...(acceptanceAudit?.byRisk ?? {}) },
    }
    const latency = parsed.totals.latency
    const latencyList = (value: unknown): number[] => Array.isArray(value)
      ? value.filter((item): item is number => typeof item === 'number' && Number.isFinite(item) && item >= 0)
        .slice(-SUPERVISOR_LATENCY_SAMPLES)
      : []
    parsed.totals.latency = {
      wallMs: latencyList(latency?.wallMs),
      activeMs: latencyList(latency?.activeMs),
      approvalWaitMs: latencyList(latency?.approvalWaitMs),
    }
    const teachingCost = parsed.totals.teachingCost
    parsed.totals.teachingCost = {
      runs: teachingCost?.runs ?? 0,
      toolCalls: teachingCost?.toolCalls ?? 0,
      totalMs: teachingCost?.totalMs ?? 0,
      remoteRuns: teachingCost?.remoteRuns ?? 0,
    }
    const warm = parsed.totals.warm
    parsed.totals.warm = {
      scheduled: warm?.scheduled ?? 0,
      created: warm?.created ?? 0,
      createMs: warm?.createMs ?? 0,
      adopted: warm?.adopted ?? 0,
      expired: warm?.expired ?? 0,
      failed: warm?.failed ?? 0,
    }
    const temperature = parsed.totals.temperature
    const normalizeBucket = (bucket: Partial<TemperatureBucket> | undefined): TemperatureBucket => ({
      runs: bucket?.runs ?? 0,
      verified: bucket?.verified ?? 0,
      zeroGeneration: bucket?.zeroGeneration ?? 0,
      localIndependent: bucket?.localIndependent ?? 0,
      remoteInterventions: bucket?.remoteInterventions ?? 0,
    })
    parsed.totals.temperature = {
      warm: normalizeBucket(temperature?.warm),
      cold: normalizeBucket(temperature?.cold),
    }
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

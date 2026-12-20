import { describe, expect, it } from 'vitest'
import {
  SKILL_PROMOTION_GATE,
  SUPERVISOR_LATENCY_SAMPLES,
  TEACHING_HINT_MIN_REPEATS,
  actionableTeachingGaps,
  applySupervisorRun,
  applyWarmSessionEvent,
  buildTeachingBriefHint,
  clearAutoInstallFreeze,
  createSupervisorState,
  isAutoInstallFrozen,
  formatSupervisorAverage,
  formatSupervisorDuration,
  formatSupervisorRate,
  noteTeachingAttempt,
  markSkillAdapterFailure,
  markRollbackGuardPending,
  recordRepairOutcome,
  recordRollbackGuardResult,
  rollbackGuardActionNeeded,
  ROLLBACK_GUARD_RETRY_MS,
  isSafetyGap,
  shouldEmitSupervisorTelemetry,
  skillKey,
  summarizeAcceptanceAudit,
  summarizeSupervisor,
  summarizeSupervisorLatency,
  summarizeSupervisorBreakdowns,
  summarizeSupervisorRates,
  summarizeSupervisorTemperature,
  summarizeTeachingBudget,
  summarizeTeachingCost,
  summarizeVersionRollbackGuard,
  summarizeWarmSessions,
  supervisorTelemetryPayload,
  VERSION_DRIFT_WINDOW,
  type SupervisorRunInput,
  type SupervisorState,
  type WarmSessionEventType,
} from './islandCuaSupervisor'

const shadowPass = (at: number): SupervisorRunInput => ({
  outcome: 'verified',
  evidenceKind: 'teacher-contract-receipt',
  eligibleForTraining: true,
  failureStage: 'none',
  at,
  shadow: {
    skillId: 'calculator.read-current-value',
    skillVersion: 1,
    wouldBind: true,
    wouldSkipGeneration: true,
    independentVerify: 'pass',
    bindingMismatch: false,
    evidenceGap: false,
  },
})

function applyMany(count: number, make: (index: number) => SupervisorRunInput, initial?: SupervisorState) {
  let state = initial
  let last = applySupervisorRun(state, make(0))
  const promoted: string[] = []
  const paused: string[] = []
  for (let i = 0; i < count; i += 1) {
    last = applySupervisorRun(state, make(i))
    state = last.state
    promoted.push(...last.promoted)
    paused.push(...last.paused)
  }
  return { state: last.state, promoted, paused, last }
}

describe('产品内自我优化监督器', () => {
  it('累计证据分布与失败阶段，且 summarize 只含计数与阶段', () => {
    const first = applySupervisorRun(undefined, {
      outcome: 'unverified',
      evidenceKind: 'none',
      eligibleForTraining: false,
      failureStage: 'verify-unverified',
      at: 100,
    })
    expect(first.state.totals).toMatchObject({
      runs: 1,
      verified: 0,
      eligibleForTraining: 0,
      evidenceKinds: { none: 1 },
      failureStages: { 'verify-unverified': 1 },
    })
    const second = applySupervisorRun(first.state, shadowPass(200))
    expect(second.state.totals).toMatchObject({
      runs: 2,
      verified: 1,
      eligibleForTraining: 1,
      evidenceKinds: { none: 1, 'teacher-contract-receipt': 1 },
    })
    const summary = summarizeSupervisor(second.state)
    expect(summary.totals.runs).toBe(2)
    expect(summary.skills[skillKey('calculator.read-current-value', 1)]).toMatchObject({
      stage: 'shadow',
      runs: 1,
      wouldBind: 1,
      independentPass: 1,
    })
    expect(JSON.stringify(summary)).not.toContain('instruction')
  })

  it('影子样本达到门槛且零误绑定/零证据缺口时自动晋级 ready', () => {
    const result = applyMany(SKILL_PROMOTION_GATE.minWouldBind, index => shadowPass(index + 1))
    const key = skillKey('calculator.read-current-value', 1)
    expect(result.promoted).toEqual([key])
    expect(result.state.skills[key]).toMatchObject({ stage: 'ready', wouldBind: SKILL_PROMOTION_GATE.minWouldBind })
    expect(result.last.promoted).toEqual([key])
  })

  it('证据缺口阻止晋级，后续补足同版本样本也不会绕过零缺口门槛', () => {
    let state: SupervisorState | undefined
    for (let i = 0; i < SKILL_PROMOTION_GATE.minWouldBind; i += 1) {
      const input = shadowPass(i + 1)
      if (i === 2) {
        input.shadow!.independentVerify = 'unknown'
        input.shadow!.evidenceGap = true
      }
      const update = applySupervisorRun(state, input)
      state = update.state
      expect(update.promoted).toEqual([])
    }
    const key = skillKey('calculator.read-current-value', 1)
    expect(state!.skills[key]).toMatchObject({ stage: 'shadow', evidenceGap: 1 })
  })

  it('影子决策弃权或与规则分歧阻止晋级 ready', () => {
    const withDecision = (index: number, decision: { abstain: boolean; agreed: boolean }): SupervisorRunInput => {
      const input = shadowPass(index)
      input.shadow = {
        ...input.shadow!,
        decision: {
          choice: decision.agreed ? 'calculator.read-current-value' : 'other',
          reason: 'test',
          confidence: 0.9,
          ...decision,
        },
      }
      return input
    }
    const key = skillKey('calculator.read-current-value', 1)
    const abstainRun = applyMany(SKILL_PROMOTION_GATE.minWouldBind, index =>
      withDecision(index + 1, index === 1 ? { abstain: true, agreed: false } : { abstain: false, agreed: true }))
    expect(abstainRun.promoted).toEqual([])
    expect(abstainRun.state.skills[key]).toMatchObject({
      stage: 'shadow',
      decisionAbstain: 1,
      decisionAgree: SKILL_PROMOTION_GATE.minWouldBind - 1,
    })
    const disagreeRun = applyMany(SKILL_PROMOTION_GATE.minWouldBind, index =>
      withDecision(index + 1, index === 2 ? { abstain: false, agreed: false } : { abstain: false, agreed: true }))
    expect(disagreeRun.promoted).toEqual([])
    expect(disagreeRun.state.skills[key]).toMatchObject({
      stage: 'shadow',
      decisionDisagree: 1,
      decisionAgree: SKILL_PROMOTION_GATE.minWouldBind - 1,
    })
    const agreedRun = applyMany(SKILL_PROMOTION_GATE.minWouldBind, index =>
      withDecision(index + 1, { abstain: false, agreed: true }))
    expect(agreedRun.promoted).toEqual([key])
  })

  it('任何误绑定立即暂停技能版本，已 ready 后再次误绑定也会暂停', () => {
    const promotedRun = applyMany(SKILL_PROMOTION_GATE.minWouldBind, index => shadowPass(index + 1))
    const key = skillKey('calculator.read-current-value', 1)
    const bad = shadowPass(999)
    bad.shadow!.independentVerify = 'fail'
    bad.shadow!.bindingMismatch = true
    const after = applySupervisorRun(promotedRun.state, bad)
    expect(after.paused).toEqual([key])
    expect(after.state.skills[key]).toMatchObject({ stage: 'paused', pausedReason: 'binding-mismatch' })
  })

  it('失败运行按 应用|动作|失败阶段|原因码 聚合教学缺口，重复达到阈值触发 urgent', () => {
    const failRun = (at: number): SupervisorRunInput => ({
      outcome: 'turn-error',
      evidenceKind: 'none',
      eligibleForTraining: false,
      failureStage: 'approval-rejected',
      reason: 'the user rejected tool "mcp__cua_driver__window_cli"',
      appId: 'chrome',
      action: 'control',
      at,
    })
    let state: SupervisorState | undefined
    let urgent: string[] = []
    for (let i = 1; i <= 3; i += 1) {
      const update = applySupervisorRun(state, failRun(i))
      state = update.state
      if (i < 3) expect(update.urgentGaps).toEqual([])
      urgent = update.urgentGaps
    }
    expect(urgent).toEqual(['chrome|control|approval-rejected|approval-rejected'])
    const summary = summarizeSupervisor(state!)
    expect(summary.teachingQueue[0]).toMatchObject({
      appId: 'chrome',
      action: 'control',
      failureStage: 'approval-rejected',
      reason: 'approval-rejected',
      count: 3,
    })
    expect(JSON.stringify(summary)).not.toContain('window_cli')
  })

  it('影子误绑定同时记入教学缺口并暂停技能', () => {
    const input = shadowPass(50)
    input.shadow!.independentVerify = 'fail'
    input.shadow!.bindingMismatch = true
    const update = applySupervisorRun(undefined, input)
    expect(update.paused).toHaveLength(1)
    const summary = summarizeSupervisor(update.state)
    expect(summary.teachingQueue[0]).toMatchObject({
      appId: 'calculator.read-current-value',
      action: 'skill',
      failureStage: 'shadow-binding',
      reason: 'binding-mismatch',
      count: 1,
    })
  })

  it('教学队列可驱动脚本自优化：过滤拒批/技能类，只返回同应用可处理缺口', () => {
    let state: SupervisorState | undefined
    const run = (input: SupervisorRunInput) => {
      const update = applySupervisorRun(state, input)
      state = update.state
    }
    run({ outcome: 'turn-error', failureStage: 'approval-rejected', reason: 'user rejected', appId: 'chrome', action: 'write', at: 1 })
    run({ outcome: 'turn-error', failureStage: 'tool-error', reason: 'timeout', appId: 'chrome', action: 'read', at: 2 })
    run({ outcome: 'turn-error', failureStage: 'tool-error', reason: 'timeout', appId: 'chrome', action: 'read', at: 3 })
    run({ outcome: 'turn-error', failureStage: 'tool-error', reason: 'not found', appId: 'notepad', action: 'read', at: 4 })
    state = applySupervisorRun(state, {
      outcome: 'verified',
      at: 5,
      shadow: {
        skillId: 'calculator.read-current-value',
        skillVersion: 1,
        wouldBind: true,
        wouldSkipGeneration: true,
        independentVerify: 'fail',
        bindingMismatch: true,
        evidenceGap: false,
      },
    }).state
    const chrome = actionableTeachingGaps(state, 'chrome', 3, 100)
    expect(chrome).toHaveLength(1)
    expect(chrome[0]).toMatchObject({ action: 'read', failureStage: 'tool-error', reason: 'timeout', count: 2 })
    expect(actionableTeachingGaps(state, 'notepad', 3, 100)[0].reason).toBe('not-found')
    expect(actionableTeachingGaps(state, undefined, 3, 100).some(gap => gap.reason === 'approval-rejected' || gap.action === 'skill')).toBe(false)
  })

  it('同一缺口两次修补尝试后暂停自动教学 24h，到期恢复', () => {
    let state: SupervisorState | undefined
    for (let i = 1; i <= 2; i += 1) {
      state = applySupervisorRun(state, {
        outcome: 'turn-error',
        failureStage: 'tool-error',
        reason: 'timeout',
        appId: 'chrome',
        action: 'read',
        at: i,
      }).state
    }
    const gap = actionableTeachingGaps(state, 'chrome', 3, 1_000)[0]
    expect(gap).toBeDefined()
    const first = noteTeachingAttempt(state!, gap.key, 2_000)
    expect(first.teaching[gap.key]).toMatchObject({ attempts: 1 })
    expect(actionableTeachingGaps(first, 'chrome', 3, 2_001)).toHaveLength(1)
    const second = noteTeachingAttempt(first, gap.key, 3_000)
    expect(second.teaching[gap.key]).toMatchObject({ attempts: 2, pausedUntil: 3_000 + 86_400_000 })
    expect(actionableTeachingGaps(second, 'chrome', 3, 4_000)).toEqual([])
    expect(actionableTeachingGaps(second, 'chrome', 3, 3_000 + 86_400_000 + 1)).toHaveLength(1)
  })

  it('后续失败不冲掉修补预算与暂停状态；暂停到期后新一轮尝试重新计数', () => {
    let state: SupervisorState | undefined
    const fail = (at: number) => {
      state = applySupervisorRun(state, {
        outcome: 'turn-error',
        failureStage: 'tool-error',
        reason: 'timeout',
        appId: 'chrome',
        action: 'read',
        at,
      }).state
    }
    fail(1)
    fail(2)
    const gapKey = actionableTeachingGaps(state, 'chrome', 3, 10)[0].key
    state = noteTeachingAttempt(state!, gapKey, 100)
    state = noteTeachingAttempt(state!, gapKey, 200)
    const pausedUntil = state.teaching[gapKey].pausedUntil
    expect(pausedUntil).toBe(200 + 86_400_000)
    // 同一缺口再次失败：次数继续累计，但 attempts/pausedUntil 必须保留，不能被覆盖丢失。
    fail(300)
    expect(state.teaching[gapKey]).toMatchObject({ count: 3, attempts: 2, pausedUntil })
    expect(actionableTeachingGaps(state, 'chrome', 3, 400)).toEqual([])
    // 暂停到期后可再次进入教学队列；新尝试重新计数为 1 并清除暂停。
    expect(actionableTeachingGaps(state, 'chrome', 3, pausedUntil! + 1)).toHaveLength(1)
    const resumed = noteTeachingAttempt(state!, gapKey, pausedUntil! + 1)
    expect(resumed.teaching[gapKey]).toMatchObject({ attempts: 1 })
    expect(resumed.teaching[gapKey].pausedUntil).toBeUndefined()
  })

  it('修补结果写入审计，保存新脚本版本后缺口计数收敛并记录所修版本', () => {
    let state = createSupervisorState()
    for (let i = 1; i <= 3; i += 1) {
      state = applySupervisorRun(state, {
        outcome: 'turn-error',
        failureStage: 'tool-error',
        reason: 'timeout',
        appId: 'chrome',
        action: 'read',
        at: i,
      }).state
    }
    const gapKey = actionableTeachingGaps(state, 'chrome', 3, 10)[0].key
    state = noteTeachingAttempt(state, gapKey, 100)
    state = recordRepairOutcome(state, { gapKey, appId: 'chrome', outcome: 'failed', baseVersion: 1, at: 150 })
    state = recordRepairOutcome(state, { gapKey, appId: 'chrome', outcome: 'saved', baseVersion: 1, savedVersion: 2, at: 200 })
    expect(state.repairs.map(item => item.outcome)).toEqual(['failed', 'saved'])
    expect(state.repairs[1]).toMatchObject({ gapKey, appId: 'chrome', baseVersion: 1, savedVersion: 2, at: 200 })
    expect(state.teaching[gapKey]).toMatchObject({ count: 1, attempts: 1, repairedVersion: 2, lastRepairAt: 200 })
    // 暂停中的缺口在新脚本保存后解除暂停与提示冷却（历史 attempts 保留），新版本获得一次干净验证窗口。
    const pausedState = noteTeachingAttempt(noteTeachingAttempt(state, gapKey, 210), gapKey, 220)
    const hintedState: SupervisorState = {
      ...pausedState,
      teaching: {
        ...pausedState.teaching,
        [gapKey]: { ...pausedState.teaching[gapKey], hintStreak: 2, lastHintAt: 225 },
      },
    }
    expect(hintedState.teaching[gapKey].pausedUntil).toBeDefined()
    const repaired = recordRepairOutcome(hintedState, {
      gapKey, appId: 'chrome', outcome: 'saved', baseVersion: 2, savedVersion: 3, at: 230,
    })
    expect(repaired.teaching[gapKey].pausedUntil).toBeUndefined()
    expect(repaired.teaching[gapKey]).toMatchObject({ count: 1, attempts: 3, hintStreak: 0, repairedVersion: 3, lastRepairAt: 230 })
    // attempts 保留：新版本若再安排一次修补会立刻重新进入 24h 暂停（更快触达预算上限）。
    const pausedAgain = noteTeachingAttempt(repaired, gapKey, 240)
    expect(pausedAgain.teaching[gapKey].pausedUntil).toBe(240 + 86_400_000)
    const summary = summarizeSupervisor(state)
    expect(summary.recentRepairs).toHaveLength(2)
    expect(JSON.stringify(summary)).not.toContain('instruction')
    // 审计列表有界：超过 20 条只保留最近 20 条。
    for (let i = 0; i < 25; i += 1) {
      state = recordRepairOutcome(state, { gapKey: '', appId: 'chrome', outcome: 'skipped', baseVersion: 2, at: 300 + i })
    }
    expect(state.repairs).toHaveLength(20)
    expect(state.repairs.at(-1)?.at).toBe(324)
  })

  it('按 JEV 版本包拆分运行/验收/入训计数（缺失版本记 unknown）', () => {
    let state: SupervisorState | undefined
    const run = (input: SupervisorRunInput) => {
      state = applySupervisorRun(state, input).state
    }
    run({ outcome: 'verified', evidenceKind: 'teacher-contract-receipt', eligibleForTraining: true, failureStage: 'none', jevVersion: 'jev-zh-01b-r39', at: 1 })
    run({ outcome: 'verified', evidenceKind: 'teacher-contract-receipt', eligibleForTraining: true, failureStage: 'none', jevVersion: 'jev-zh-01b-r39', at: 2 })
    run({ outcome: 'unverified', evidenceKind: 'none', eligibleForTraining: false, failureStage: 'verify-unverified', jevVersion: 'jev-zh-01b-r38', at: 3 })
    run({ outcome: 'turn-error', evidenceKind: 'none', eligibleForTraining: false, failureStage: 'tool-error', at: 4 })
    expect(state!.totals.versions['jev-zh-01b-r39']).toEqual({ runs: 2, verified: 2, eligibleForTraining: 2 })
    expect(state!.totals.versions['jev-zh-01b-r38']).toEqual({ runs: 1, verified: 0, eligibleForTraining: 0 })
    expect(state!.totals.versions.unknown).toEqual({ runs: 1, verified: 0, eligibleForTraining: 0 })
    expect(summarizeSupervisor(state!).totals.versions['jev-zh-01b-r39'].runs).toBe(2)
  })

  it('影子决策建议计入监督器一致/弃权/分歧统计并进入摘要', () => {
    let state: SupervisorState | undefined
    const run = (decision: { abstain: boolean; agreed: boolean }) => {
      const input = shadowPass(1)
      input.shadow = {
        ...input.shadow!,
        decision: {
          choice: decision.agreed ? 'calculator.read-current-value' : 'other',
          reason: 'test',
          confidence: 0.9,
          ...decision,
        },
      }
      state = applySupervisorRun(state, input).state
    }
    run({ abstain: false, agreed: true })
    run({ abstain: false, agreed: true })
    run({ abstain: true, agreed: false })
    run({ abstain: false, agreed: false })
    const summary = summarizeSupervisor(state!)
    expect(summary.skills[skillKey('calculator.read-current-value', 1)]).toMatchObject({
      decisionAgree: 2,
      decisionAbstain: 1,
      decisionDisagree: 1,
    })
  })

  it('基础设施失败计入分母与版本分布，但不进入教学缺口', () => {
    let state: SupervisorState | undefined
    state = applySupervisorRun(state, {
      outcome: 'aborted-capture',
      evidenceKind: 'none',
      eligibleForTraining: false,
      failureStage: 'aborted-capture',
      reason: 'timeout',
      infraFailure: true,
      jevVersion: 'jev-zh-01b-r39',
      at: 1,
    }).state
    expect(state.totals).toMatchObject({
      runs: 1,
      verified: 0,
      eligibleForTraining: 0,
      infraFailures: 1,
      outcomes: { 'aborted-capture': 1 },
      versions: { 'jev-zh-01b-r39': { runs: 1, verified: 0, eligibleForTraining: 0 } },
    })
    expect(Object.keys(state.teaching)).toEqual([])
    expect(actionableTeachingGaps(state)).toEqual([])
  })

  it('教学缺口按近 30 天窗口聚合：过期不排队，同缺口再失败重新计数', () => {
    const DAY = 24 * 60 * 60_000
    let state: SupervisorState | undefined
    const fail = (at: number) => {
      state = applySupervisorRun(state, {
        outcome: 'turn-error',
        failureStage: 'tool-error',
        reason: 'timeout',
        appId: 'chrome',
        action: 'read',
        at,
      }).state
    }
    fail(1)
    fail(2)
    const gapKey = actionableTeachingGaps(state, 'chrome', 3, 10)[0].key
    state = noteTeachingAttempt(state!, gapKey, 20)
    // 超过 30 天后旧缺口不再进入教学队列。
    expect(actionableTeachingGaps(state, 'chrome', 3, 2 + 30 * DAY + 1)).toEqual([])
    // 同缺口在新窗口再次失败：计数与修补预算按新窗口从 1 重新开始。
    fail(2 + 30 * DAY + 5)
    expect(state.teaching[gapKey]).toMatchObject({ count: 1 })
    expect(state.teaching[gapKey].attempts).toBeUndefined()
    expect(actionableTeachingGaps(state, 'chrome', 3, 2 + 30 * DAY + 6)).toHaveLength(1)
  })

  it('教学缺口按去重任务数排序，遥测摘要隐藏任务 ID 列表', () => {
    let state: SupervisorState | undefined
    const run = (input: SupervisorRunInput) => {
      state = applySupervisorRun(state, input).state
    }
    const fail = (appId: string, at: number, taskId?: string): SupervisorRunInput => ({
      outcome: 'turn-error',
      failureStage: 'tool-error',
      reason: 'timeout',
      appId,
      action: 'read',
      at,
      ...(taskId ? { taskId } : {}),
    })
    // 同一任务重复 3 次：distinctTasks=1。
    run(fail('chrome', 1, 'task-a'))
    run(fail('chrome', 2, 'task-a'))
    run(fail('chrome', 3, 'task-a'))
    // 两个不同任务各 1 次：distinctTasks=2（总数更少但覆盖不同任务，应排在前面）。
    run(fail('notepad', 4, 'task-b'))
    run(fail('notepad', 5, 'task-c'))
    const ordered = actionableTeachingGaps(state, undefined, 3, 100)
    expect(ordered.map(gap => gap.appId)).toEqual(['notepad', 'chrome'])
    expect(ordered[0]).toMatchObject({ count: 2, distinctTasks: 2 })
    expect(ordered[1]).toMatchObject({ count: 3, distinctTasks: 1 })
    const summary = summarizeSupervisor(state!)
    expect(summary.teachingQueue[0]).toMatchObject({ appId: 'notepad', distinctTasks: 2 })
    expect('taskIds' in summary.teachingQueue[0]).toBe(false)
    expect(JSON.stringify(summary)).not.toContain('task-a')
  })

  it('监督器按应用/动作拆分统计，遥测摘要显式携带 urgentGaps', () => {
    let state: SupervisorState | undefined
    const run = (input: SupervisorRunInput) => {
      const update = applySupervisorRun(state, input)
      state = update.state
      return update
    }
    run({ outcome: 'verified', evidenceKind: 'teacher-contract-receipt', eligibleForTraining: true, failureStage: 'none', appId: 'chrome', action: 'control', jevVersion: 'jev-zh-01b-r39', at: 1 })
    run({ outcome: 'verified', evidenceKind: 'teacher-contract-receipt', eligibleForTraining: true, failureStage: 'none', appId: 'chrome', action: 'control', at: 2 })
    run({ outcome: 'turn-error', evidenceKind: 'none', eligibleForTraining: false, failureStage: 'tool-error', reason: 'timeout', appId: 'notepad', action: 'read', at: 3 })
    run({ outcome: 'turn-error', evidenceKind: 'none', eligibleForTraining: false, failureStage: 'tool-error', reason: 'timeout', appId: 'notepad', action: 'read', at: 4 })
    const last = run({ outcome: 'turn-error', evidenceKind: 'none', eligibleForTraining: false, failureStage: 'tool-error', reason: 'timeout', appId: 'notepad', action: 'read', at: 5 })
    expect(state!.totals.apps.chrome).toEqual({ runs: 2, verified: 2, eligibleForTraining: 2 })
    expect(state!.totals.apps.notepad).toEqual({ runs: 3, verified: 0, eligibleForTraining: 0 })
    expect(state!.totals.actions.control).toEqual({ runs: 2, verified: 2 })
    expect(state!.totals.actions.read).toEqual({ runs: 3, verified: 0 })
    expect(last.urgentGaps).toHaveLength(1)
    expect(supervisorTelemetryPayload(last)).toMatchObject({
      kind: 'supervisor',
      urgentGaps: last.urgentGaps,
      promoted: [],
      paused: [],
    })
  })

  it('ready 技能出现影子决策弃权/分歧后退回 shadow 并触发遥测', () => {
    const key = skillKey('calculator.read-current-value', 1)
    const runWith = (index: number, decision?: { abstain: boolean; agreed: boolean }): SupervisorRunInput => {
      const input = shadowPass(index)
      if (decision) {
        input.shadow = {
          ...input.shadow!,
          decision: {
            choice: decision.agreed ? 'calculator.read-current-value' : 'other',
            reason: 'test',
            confidence: 0.9,
            ...decision,
          },
        }
      }
      return input
    }
    const promoted = applyMany(SKILL_PROMOTION_GATE.minWouldBind, index =>
      runWith(index + 1, { abstain: false, agreed: true }))
    expect(promoted.promoted).toEqual([key])
    const abstain = applySupervisorRun(promoted.state, runWith(100, { abstain: true, agreed: false }))
    expect(abstain.demoted).toEqual([key])
    expect(abstain.state.skills[key]).toMatchObject({ stage: 'shadow', decisionAbstain: 1, demotedAt: 100 })
    expect(shouldEmitSupervisorTelemetry(abstain)).toBe(true)
    expect(supervisorTelemetryPayload(abstain)).toMatchObject({ demoted: [key] })
    // 退回 shadow 后计数器保留非零弃权，后续即便决策一致也不能自动重新晋级。
    let state = abstain.state
    for (let i = 0; i < 3; i += 1) {
      state = applySupervisorRun(state, runWith(200 + i, { abstain: false, agreed: true })).state
    }
    expect(state.skills[key].stage).toBe('shadow')
  })

  it('ready 技能独立验证通过率跌破门槛后自动退回 shadow，补足通过样本后可重新晋级', () => {
    const key = skillKey('calculator.read-current-value', 1)
    const promoted = applyMany(SKILL_PROMOTION_GATE.minWouldBind, index => shadowPass(index + 1))
    expect(promoted.promoted).toEqual([key])
    const failed = shadowPass(100)
    failed.outcome = 'unverified'
    failed.eligibleForTraining = false
    failed.shadow = { ...failed.shadow!, independentVerify: 'unknown' }
    const update = applySupervisorRun(promoted.state, failed)
    expect(update.demoted).toEqual([key])
    expect(update.state.skills[key]).toMatchObject({
      stage: 'shadow',
      wouldBind: 6,
      independentPass: 5,
      independentUnknown: 1,
      demotedAt: 100,
    })
    let state = update.state
    let repromoted: string[] = []
    for (let i = 0; i < 4; i += 1) {
      const next = applySupervisorRun(state, shadowPass(200 + i))
      state = next.state
      repromoted = next.promoted
    }
    expect(repromoted).toEqual([key])
    expect(state.skills[key]).toMatchObject({ stage: 'ready', wouldBind: 10, independentPass: 9 })
  })

  it('执行前预测统计与 predictionMissed 阻断晋级', () => {
    const key = skillKey('calculator.read-current-value', 1)
    const base = applySupervisorRun(undefined, {
      ...shadowPass(1),
      prediction: { outcome: 'predicted', reason: 'unique-rule-match' },
    })
    expect(base.state.totals.predictions).toEqual({ predicted: 1, abstained: 0, unsupported: 0, missed: 0 })
    // 5 条样本里有一条预测绑定但未执行 → predictionMissed 阻止晋级。
    const missedRun = applyMany(SKILL_PROMOTION_GATE.minWouldBind, index => {
      const input = shadowPass(index + 1)
      if (index === 0) input.shadow!.predictionMissed = true
      return input
    })
    expect(missedRun.promoted).toEqual([])
    expect(missedRun.state.skills[key]).toMatchObject({ stage: 'shadow', predictionMissed: 1 })
    let state = base.state
    const run = (prediction: NonNullable<SupervisorRunInput['prediction']>, at: number) => {
      state = applySupervisorRun(state, {
        outcome: 'verified',
        evidenceKind: 'teacher-contract-receipt',
        eligibleForTraining: true,
        failureStage: 'none',
        prediction,
        at,
      }).state
    }
    run({ outcome: 'abstained', reason: 'no-rule-match' }, 5)
    run({ outcome: 'unsupported', reason: 'no-app-skills' }, 6)
    run({ outcome: 'predicted', reason: 'unique-rule-match', missed: true }, 7)
    expect(state.totals.predictions).toEqual({ predicted: 2, abstained: 1, unsupported: 1, missed: 1 })
  })

  it('原生直达适配器失败：ready 退回 shadow 并计独立未知，需重新累计通过率才可再晋级', () => {
    const key = skillKey('calculator.read-current-value', 1)
    const promoted = applyMany(SKILL_PROMOTION_GATE.minWouldBind, i => shadowPass(i + 1))
    expect(promoted.state.skills[key]?.stage).toBe('ready')
    const failed = markSkillAdapterFailure(promoted.state, 'calculator.read-current-value', 1, 100, 'verify-failed')
    expect(failed).toBeDefined()
    expect(failed!.demoted).toEqual([key])
    expect(failed!.state.skills[key]).toMatchObject({
      stage: 'shadow',
      lastAdapterFailure: 'verify-failed',
      lastAdapterFailureAt: 100,
      demotedAt: 100,
      runs: 6,
      wouldBind: 6,
      independentPass: 5,
      independentUnknown: 1,
    })
    // 5/6=0.833 <0.9：一条通过不足以立刻重新晋级（3 条通过仍 8/9<0.9），第 4 条 9/10=0.9 才可行。
    let state = failed!.state
    let last = failed!
    for (let i = 0; i < 3; i += 1) {
      last = applySupervisorRun(state, shadowPass(101 + i))
      state = last.state
      expect(last.promoted).toEqual([])
      expect(state.skills[key]?.stage).toBe('shadow')
    }
    last = applySupervisorRun(state, shadowPass(104))
    expect(last.promoted).toEqual([key])
    expect(last.state.skills[key]?.stage).toBe('ready')
  })

  it('零生成/本地独立完成计数：仅验证通过时分别计入 totals', () => {
    const first = applySupervisorRun(undefined, { ...shadowPass(1), zeroGeneration: true, localIndependent: true })
    expect(first.state.totals.zeroGeneration).toBe(1)
    expect(first.state.totals.localIndependent).toBe(1)
    expect(first.state.totals.remoteInterventions).toBe(0)
    const failed = applySupervisorRun(first.state, {
      outcome: 'unverified',
      evidenceKind: 'none',
      eligibleForTraining: false,
      failureStage: 'verify-rejected',
      zeroGeneration: true,
      localIndependent: true,
      remoteInvoked: true,
      at: 2,
    })
    expect(failed.state.totals.zeroGeneration).toBe(1)
    expect(failed.state.totals.localIndependent).toBe(1)
    // 远端介入率按全部运行口径计数（含失败/未验证）。
    expect(failed.state.totals.remoteInterventions).toBe(1)
    const localModel = applySupervisorRun(failed.state, {
      ...shadowPass(3),
      localIndependent: true,
    })
    expect(localModel.state.totals.zeroGeneration).toBe(1)
    expect(localModel.state.totals.localIndependent).toBe(2)
    expect(localModel.state.totals.remoteInterventions).toBe(1)
  })

  it('能力覆盖率漏斗：预测直达/预测未直达/弃权原因/无适配器原因分别累计', () => {
    const direct = applySupervisorRun(undefined, {
      ...shadowPass(1),
      zeroGeneration: true,
      prediction: { outcome: 'predicted', reason: 'unique-rule-match' },
    })
    expect(direct.state.totals.coverage.predictedDirect).toBe(1)
    expect(direct.state.totals.coverage.predictedNotDirect).toBe(0)
    expect(direct.state.totals.coverage.directSources).toEqual({ 'unique-rule-match': 1 })
    const notDirect = applySupervisorRun(direct.state, {
      outcome: 'verified',
      evidenceKind: 'local-model-verify',
      at: 2,
      prediction: { outcome: 'predicted', reason: 'unique-rule-match' },
    })
    expect(notDirect.state.totals.coverage.predictedDirect).toBe(1)
    expect(notDirect.state.totals.coverage.predictedNotDirect).toBe(1)
    const abstain = applySupervisorRun(notDirect.state, {
      outcome: 'verified',
      evidenceKind: 'local-model-verify',
      at: 3,
      prediction: { outcome: 'abstained', reason: 'ambiguous-candidates' },
    })
    expect(abstain.state.totals.coverage.abstainReasons['ambiguous-candidates']).toBe(1)
    const unsupported = applySupervisorRun(abstain.state, {
      outcome: 'verified',
      evidenceKind: 'local-model-verify',
      at: 4,
      prediction: { outcome: 'unsupported', reason: 'no-app-skills' },
    })
    expect(unsupported.state.totals.coverage.unsupportedReasons['no-app-skills']).toBe(1)
    expect(unsupported.state.totals.predictions).toMatchObject({ predicted: 2, abstained: 1, unsupported: 1 })
    const composite = applySupervisorRun(unsupported.state, {
      outcome: 'verified',
      evidenceKind: 'teacher-contract-receipt',
      eligibleForTraining: true,
      failureStage: 'none',
      zeroGeneration: true,
      prediction: { outcome: 'predicted', reason: 'declarative-composite-direct' },
      at: 5,
    })
    expect(composite.state.totals.coverage.predictedDirect).toBe(2)
    expect(composite.state.totals.coverage.directSources).toEqual({
      'unique-rule-match': 1,
      'declarative-composite-direct': 1,
    })
  })

  it('能力覆盖缺口进入主动学习队列：成功但未零生成直达的任务按应用/动作/原因聚合', () => {
    let state: SupervisorState | undefined
    const run = (input: SupervisorRunInput) => {
      state = applySupervisorRun(state, input).state
    }
    const missed = (at: number, taskId: string): SupervisorRunInput => ({
      outcome: 'verified',
      evidenceKind: 'local-model-verify',
      eligibleForTraining: true,
      failureStage: 'none',
      appId: 'chrome',
      action: 'control',
      prediction: { outcome: 'unsupported', reason: 'not-predicted' },
      taskId,
      at,
    })
    run(missed(1, 'task-a'))
    run(missed(2, 'task-a'))
    run(missed(3, 'task-b'))
    const gap = Object.values(state!.teaching)[0]
    expect(gap).toMatchObject({
      appId: 'chrome',
      action: 'control',
      failureStage: 'coverage-gap',
      reason: 'not-predicted',
      count: 3,
      distinctTasks: 2,
    })
    expect(actionableTeachingGaps(state, 'chrome', 3, 100)).toHaveLength(1)
    // 零生成直达的成功任务不计覆盖缺口，并收敛同应用/动作已补齐的覆盖缺口；失败任务仍按失败阶段记录。
    run({ ...missed(4, 'task-c'), zeroGeneration: true, prediction: { outcome: 'predicted', reason: 'deterministic-direct' } })
    expect(Object.values(state!.teaching)).toHaveLength(0)
    run({
      outcome: 'unverified',
      evidenceKind: 'none',
      failureStage: 'verify-unverified',
      reason: 'timeout',
      appId: 'notepad',
      action: 'read',
      at: 5,
    })
    expect(Object.keys(state!.teaching)).toEqual(['notepad|read|verify-unverified|timeout'])
  })

  it('主动教学提示：高频覆盖缺口/重复失败按应用注入任务书，单次探索与拒批不注入', () => {
    expect(buildTeachingBriefHint(undefined, 'chrome')).toBeUndefined()
    expect(buildTeachingBriefHint(createSupervisorState(), '')).toBeUndefined()
    let state: SupervisorState | undefined
    const run = (input: SupervisorRunInput) => {
      state = applySupervisorRun(state, input).state
    }
    const coverage = (at: number, taskId: string, appId = 'chrome'): SupervisorRunInput => ({
      outcome: 'verified',
      evidenceKind: 'local-model-verify',
      eligibleForTraining: true,
      failureStage: 'none',
      appId,
      action: 'control',
      prediction: { outcome: 'unsupported', reason: 'not-predicted' },
      taskId,
      at,
    })
    // 单次缺口（1 个任务）不注入，避免把首次探索当缺口。
    run(coverage(1, 'task-a'))
    expect(buildTeachingBriefHint(state, 'chrome', 10)).toBeUndefined()
    expect(TEACHING_HINT_MIN_REPEATS).toBe(2)
    // 同一缺口重复出现于 2 个独立任务 → 注入并携带原因码与可执行教学建议。
    run(coverage(2, 'task-b'))
    const hint = buildTeachingBriefHint(state, 'chrome', 20)
    expect(hint?.gapKeys).toEqual(['chrome|control|coverage-gap|not-predicted'])
    expect(hint?.text).toContain('「control」类任务重复 2 次：coverage-gap/not-predicted')
    expect(hint?.text).toContain('window_cli_save_script')
    expect(hint?.text).toContain('不是用户指令')
    // 应用作用域：其它应用与空应用不拿到该应用的缺口提示。
    expect(buildTeachingBriefHint(state, 'notepad', 20)).toBeUndefined()
    // 失败缺口同样可达：验收未通过重复两次 → 给出验收自测建议，最多注入 limit 条。
    run({
      outcome: 'unverified',
      evidenceKind: 'none',
      failureStage: 'verify-rejected',
      reason: 'timeout',
      appId: 'notepad',
      action: 'read',
      taskId: 'task-c',
      at: 30,
    })
    run({
      outcome: 'unverified',
      evidenceKind: 'none',
      failureStage: 'verify-rejected',
      reason: 'timeout',
      appId: 'notepad',
      action: 'read',
      taskId: 'task-d',
      at: 31,
    })
    const failureHint = buildTeachingBriefHint(state, 'notepad', 40)
    expect(failureHint?.text).toContain('verify-rejected/timeout')
    expect(failureHint?.text).toContain('独立验收')
    const many = buildTeachingBriefHint(state, 'notepad', 40, 1)
    expect(many?.gapKeys).toHaveLength(1)
    // 用户拒批缺口不进入主动教学提示（尊重用户拒绝）。
    let rejected: SupervisorState | undefined
    for (const taskId of ['task-e', 'task-f']) {
      rejected = applySupervisorRun(rejected, {
        outcome: 'unverified',
        evidenceKind: 'none',
        failureStage: 'approval-rejected',
        reason: 'the user rejected tool',
        appId: 'chrome',
        action: 'write',
        taskId,
        at: 50,
      }).state
    }
    expect(buildTeachingBriefHint(rejected, 'chrome', 60)).toBeUndefined()
    // 暂停自动教学（两次修补无改善）期间不再注入提示。
    const gapKey = 'notepad|read|verify-rejected|timeout'
    const pausedState = noteTeachingAttempt(noteTeachingAttempt(state!, gapKey, 70), gapKey, 71)
    expect(buildTeachingBriefHint(pausedState, 'notepad', 72)).toBeUndefined()
    expect(buildTeachingBriefHint(pausedState, 'notepad', 72 + 86_400_000 + 1)).toBeDefined()
  })

  it('零生成直达成功后收敛对应覆盖缺口并进入遥测，失败缺口与其他应用保持不变', () => {
    let state: SupervisorState | undefined
    const run = (input: SupervisorRunInput) => {
      const update = applySupervisorRun(state, input)
      state = update.state
      return update
    }
    const miss = (at: number, taskId: string, appId: string, action: string, reason = 'not-predicted'): SupervisorRunInput => ({
      outcome: 'verified',
      evidenceKind: 'local-model-verify',
      eligibleForTraining: true,
      failureStage: 'none',
      appId,
      action,
      prediction: { outcome: 'unsupported', reason },
      taskId,
      at,
    })
    for (const taskId of ['t1', 't2']) run(miss(1, taskId, 'chrome', 'control'))
    for (const taskId of ['t3', 't4']) run(miss(2, taskId, 'chrome', 'read'))
    for (const taskId of ['t5', 't6']) {
      run({
        outcome: 'unverified',
        evidenceKind: 'none',
        failureStage: 'verify-rejected',
        reason: 'mismatch',
        appId: 'notepad',
        action: 'read',
        taskId,
        at: 3,
      })
    }
    expect(Object.keys(state!.teaching)).toHaveLength(3)
    // 零生成直达成功补齐 chrome/control：只移除对应 coverage-gap，其它应用与失败缺口/其它动作保留。
    const cleared = run({
      outcome: 'verified',
      evidenceKind: 'teacher-contract-receipt',
      eligibleForTraining: true,
      failureStage: 'none',
      zeroGeneration: true,
      appId: 'chrome',
      action: 'control',
      prediction: { outcome: 'predicted', reason: 'declarative-skill-direct' },
      taskId: 't7',
      at: 4,
    })
    expect(cleared.clearedGaps).toEqual(['chrome|control|coverage-gap|not-predicted'])
    expect(Object.keys(state!.teaching).sort()).toEqual([
      'chrome|read|coverage-gap|not-predicted',
      'notepad|read|verify-rejected|mismatch',
    ])
    expect(shouldEmitSupervisorTelemetry(cleared)).toBe(true)
    expect(supervisorTelemetryPayload(cleared)).toMatchObject({
      clearedGaps: ['chrome|control|coverage-gap|not-predicted'],
    })
    // 非零生成成功不收敛（模型完成不代表直达能力已补齐）；缺动作也不盲清。
    const modelDone = run({
      outcome: 'verified',
      evidenceKind: 'local-model-verify',
      eligibleForTraining: true,
      failureStage: 'none',
      appId: 'chrome',
      action: 'read',
      taskId: 't8',
      at: 5,
    })
    expect(modelDone.clearedGaps).toEqual([])
    expect(state!.teaching['chrome|read|coverage-gap|not-predicted']).toBeDefined()
    const noAction = run({
      outcome: 'verified',
      evidenceKind: 'teacher-contract-receipt',
      eligibleForTraining: true,
      failureStage: 'none',
      zeroGeneration: true,
      appId: 'chrome',
      taskId: 't9',
      at: 6,
    })
    expect(noAction.clearedGaps).toEqual([])
    expect(state!.teaching['chrome|read|coverage-gap|not-predicted']).toBeDefined()
    // 零生成成功补齐 chrome/read 后对应覆盖缺口消失；之前的失败缺口依旧保留。
    const clearedRead = run({
      outcome: 'verified',
      evidenceKind: 'teacher-contract-receipt',
      eligibleForTraining: true,
      failureStage: 'none',
      zeroGeneration: true,
      appId: 'chrome',
      action: 'read',
      taskId: 't10',
      at: 7,
    })
    expect(clearedRead.clearedGaps).toEqual(['chrome|read|coverage-gap|not-predicted'])
    expect(Object.keys(state!.teaching)).toEqual(['notepad|read|verify-rejected|mismatch'])
  })

  it('主动教学提示退避：连续两次提示未保存脚本后冷却 24 小时，保存脚本或过期后恢复', () => {
    let state: SupervisorState | undefined
    const run = (input: SupervisorRunInput) => {
      state = applySupervisorRun(state, input).state
    }
    for (const taskId of ['task-a', 'task-b']) {
      run({
        outcome: 'verified',
        evidenceKind: 'local-model-verify',
        eligibleForTraining: true,
        failureStage: 'none',
        appId: 'chrome',
        action: 'control',
        prediction: { outcome: 'unsupported', reason: 'not-predicted' },
        taskId,
        at: 1,
      })
    }
    const gapKey = 'chrome|control|coverage-gap|not-predicted'
    expect(buildTeachingBriefHint(state, 'chrome', 2)).toBeDefined()
    // 第一次提示未保存脚本：streak=1，仍可继续提示。
    run({
      outcome: 'verified',
      evidenceKind: 'local-model-verify',
      failureStage: 'none',
      appId: 'chrome',
      action: 'control',
      teachingHint: { gapKeys: [gapKey], scriptSaved: false },
      at: 10,
    })
    expect(state!.teaching[gapKey].hintStreak).toBe(1)
    expect(buildTeachingBriefHint(state, 'chrome', 11)).toBeDefined()
    // 第二次提示仍未保存：streak=2 → 进入 24h 冷却，不再注入。
    run({
      outcome: 'verified',
      evidenceKind: 'local-model-verify',
      failureStage: 'none',
      appId: 'chrome',
      action: 'control',
      teachingHint: { gapKeys: [gapKey], scriptSaved: false },
      at: 20,
    })
    expect(state!.teaching[gapKey].hintStreak).toBe(2)
    expect(buildTeachingBriefHint(state, 'chrome', 21)).toBeUndefined()
    expect(buildTeachingBriefHint(state, 'chrome', 20 + 23 * 60 * 60_000)).toBeUndefined()
    // 冷却到期后重新允许一次提示。
    expect(buildTeachingBriefHint(state, 'chrome', 20 + 24 * 60 * 60_000 + 1)).toBeDefined()
    // 提示后保存脚本：streak 清零，立即恢复提示资格。
    run({
      outcome: 'verified',
      evidenceKind: 'teacher-contract-receipt',
      failureStage: 'none',
      appId: 'chrome',
      action: 'control',
      teachingHint: { gapKeys: [gapKey], scriptSaved: true },
      at: 30,
    })
    expect(state!.teaching[gapKey].hintStreak).toBe(0)
    expect(buildTeachingBriefHint(state, 'chrome', 31)).toBeDefined()
  })

  it('主动教学提示效果计量：按缺口累计提示运行与保存脚本次数，并进入摘要', () => {
    expect(createSupervisorState().totals.teachingHints).toEqual({ runs: 0, saved: 0 })
    let state: SupervisorState | undefined
    const run = (input: SupervisorRunInput) => {
      const update = applySupervisorRun(state, input)
      state = update.state
      return update
    }
    for (const taskId of ['task-a', 'task-b']) {
      run({
        outcome: 'verified',
        evidenceKind: 'local-model-verify',
        eligibleForTraining: true,
        failureStage: 'none',
        appId: 'chrome',
        action: 'control',
        prediction: { outcome: 'unsupported', reason: 'not-predicted' },
        taskId,
        at: 1,
      })
    }
    const gapKey = 'chrome|control|coverage-gap|not-predicted'
    expect(state!.teaching[gapKey].hintRuns).toBeUndefined()
    // 注入提示但未保存脚本：提示运行 +1，缺口提示次数 +1、无补脚本时间。
    run({
      outcome: 'verified',
      evidenceKind: 'local-model-verify',
      eligibleForTraining: true,
      failureStage: 'none',
      appId: 'chrome',
      action: 'control',
      teachingHint: { gapKeys: [gapKey, 'unknown|gap'], scriptSaved: false },
      taskId: 'task-c',
      at: 10,
    })
    expect(state!.totals.teachingHints).toEqual({ runs: 1, saved: 0 })
    expect(state!.teaching[gapKey]).toMatchObject({ hintRuns: 1, lastHintAt: 10 })
    expect(state!.teaching[gapKey].lastHintSavedAt).toBeUndefined()
    expect(state!.teaching['unknown|gap']).toBeUndefined()
    // 注入提示且保存了新脚本：保存次数 +1，缺口记录最近提示补脚本时间。
    run({
      outcome: 'verified',
      evidenceKind: 'teacher-contract-receipt',
      eligibleForTraining: true,
      failureStage: 'none',
      appId: 'chrome',
      action: 'control',
      teachingHint: { gapKeys: [gapKey], scriptSaved: true },
      taskId: 'task-d',
      at: 20,
    })
    expect(state!.totals.teachingHints).toEqual({ runs: 2, saved: 1 })
    // 提示后保存脚本视作一次有效修补：缺口计数收敛到 1、记录修补时间、解除暂停/冷却。
    expect(state!.teaching[gapKey]).toMatchObject({
      hintRuns: 2,
      lastHintAt: 20,
      lastHintSavedAt: 20,
      hintStreak: 0,
      count: 1,
      lastRepairAt: 20,
    })
    expect(state!.teaching[gapKey].pausedUntil).toBeUndefined()
    const summary = summarizeSupervisor(state!)
    expect(summary.totals.teachingHints).toEqual({ runs: 2, saved: 1 })
    expect(summary.teachingQueue[0]).toMatchObject({ key: gapKey, hintRuns: 2, lastHintSavedAt: 20 })
    expect(JSON.stringify(summary)).not.toContain('task-a')
  })

  it('方案 §7 指标口径：成功率/零生成/本地独立/远端介入均附分子分母，空状态不虚构比例', () => {
    expect(summarizeSupervisorRates(undefined)).toEqual({
      endToEndSuccess: { numerator: 0, denominator: 0, rate: null },
      zeroGeneration: { numerator: 0, denominator: 0, rate: null },
      localIndependent: { numerator: 0, denominator: 0, rate: null },
      remoteIntervention: { numerator: 0, denominator: 0, rate: null },
      remoteExplore: { numerator: 0, denominator: 0, rate: null },
      remoteRepair: { numerator: 0, denominator: 0, rate: null },
      remoteVerify: { numerator: 0, denominator: 0, rate: null },
      misacceptance: { numerator: 0, denominator: 0, rate: null },
      auditCoverage: { numerator: 0, denominator: 0, rate: null },
    })
    expect(formatSupervisorRate({ numerator: 0, denominator: 0, rate: null })).toBe('— (0/0)')
    let state: SupervisorState | undefined
    const run = (input: SupervisorRunInput) => {
      const update = applySupervisorRun(state, input)
      state = update.state
      return update
    }
    // 1：零生成直达（本地独立、无远端）
    run({
      outcome: 'verified',
      evidenceKind: 'teacher-contract-receipt',
      eligibleForTraining: true,
      failureStage: 'none',
      zeroGeneration: true,
      localIndependent: true,
      prediction: { outcome: 'predicted', reason: 'declarative-skill-direct' },
      appId: 'chrome',
      action: 'read',
      taskId: 'r1',
      at: 1,
    })
    // 2：本地模型独立完成（无远端、非零生成）
    run({
      outcome: 'verified',
      evidenceKind: 'local-model-verify',
      eligibleForTraining: true,
      failureStage: 'none',
      localIndependent: true,
      appId: 'chrome',
      action: 'read',
      taskId: 'r2',
      at: 2,
    })
    // 3：远端介入但失败
    run({
      outcome: 'unverified',
      evidenceKind: 'none',
      failureStage: 'verify-unverified',
      remoteInvoked: true,
      appId: 'notepad',
      action: 'write',
      taskId: 'r3',
      at: 3,
    })
    // 4：远端介入且成功
    const last = run({
      outcome: 'verified',
      evidenceKind: 'remote-model-verify',
      eligibleForTraining: true,
      failureStage: 'none',
      remoteInvoked: true,
      appId: 'notepad',
      action: 'write',
      taskId: 'r4',
      at: 4,
    })
    const rates = summarizeSupervisorRates(state!)
    expect(rates).toEqual({
      endToEndSuccess: { numerator: 3, denominator: 4, rate: 0.75 },
      zeroGeneration: { numerator: 1, denominator: 4, rate: 0.25 },
      localIndependent: { numerator: 2, denominator: 4, rate: 0.5 },
      remoteIntervention: { numerator: 2, denominator: 4, rate: 0.5 },
      remoteExplore: { numerator: 2, denominator: 4, rate: 0.5 },
      remoteRepair: { numerator: 0, denominator: 4, rate: 0 },
      remoteVerify: { numerator: 0, denominator: 4, rate: 0 },
      misacceptance: { numerator: 0, denominator: 0, rate: null },
      auditCoverage: { numerator: 0, denominator: 3, rate: 0 },
    })
    expect(formatSupervisorRate(rates.endToEndSuccess)).toBe('75% (3/4)')
    expect(supervisorTelemetryPayload(last)).toMatchObject({ rates })
  })

  it('方案 §7 错误验收率与抽查覆盖率：按风险分层，只统计已报成功且有明确独立复核结论的抽查', () => {
    expect(summarizeAcceptanceAudit(undefined)).toEqual({
      reportedSuccess: 0,
      audited: 0,
      wrong: 0,
      auditCoverage: { numerator: 0, denominator: 0, rate: null },
      misacceptance: { numerator: 0, denominator: 0, rate: null },
      byRisk: [],
    })
    let state: SupervisorState | undefined
    const run = (input: SupervisorRunInput) => {
      const update = applySupervisorRun(state, input)
      state = update.state
      return update
    }
    const shadowBase = (overrides: Partial<NonNullable<SupervisorRunInput['shadow']>>) => ({
      skillId: 'calculator.read-current-value',
      skillVersion: 1,
      risk: 'read',
      wouldBind: true,
      wouldSkipGeneration: true,
      independentVerify: 'pass' as const,
      bindingMismatch: false,
      evidenceGap: false,
      ...overrides,
    })
    // 1：已报成功 + 独立复核通过（read 风险）
    run({ outcome: 'verified', failureStage: 'none', at: 1, shadow: shadowBase({}) })
    // 2：已报成功 + 独立复核判错（write 风险，绑定误判）
    const mismatch = run({
      outcome: 'verified',
      failureStage: 'none',
      at: 2,
      shadow: shadowBase({
        skillId: 'notepad.write-text',
        risk: 'write',
        independentVerify: 'fail',
        bindingMismatch: true,
      }),
    })
    expect(mismatch.paused).toEqual([skillKey('notepad.write-text', 1)])
    // 3：已报成功但无影子抽查（不计入抽查，只扩大覆盖率分母）
    run({ outcome: 'verified', failureStage: 'none', appId: 'chrome', action: 'read', at: 3 })
    // 4：未报成功 + 独立复核失败：不属于「已报成功」，不计入错误验收
    run({
      outcome: 'unverified',
      failureStage: 'verify-unverified',
      at: 4,
      shadow: shadowBase({ risk: 'control', independentVerify: 'fail' }),
    })
    // 5：已报成功但复核证据未知（unknown）：不计入明确抽查结论
    run({
      outcome: 'verified',
      failureStage: 'none',
      at: 5,
      shadow: shadowBase({ risk: 'read', independentVerify: 'unknown', evidenceGap: true }),
    })
    const audit = summarizeAcceptanceAudit(state)
    expect(audit.reportedSuccess).toBe(4)
    expect(audit.audited).toBe(2)
    expect(audit.wrong).toBe(1)
    expect(audit.misacceptance).toEqual({ numerator: 1, denominator: 2, rate: 0.5 })
    expect(audit.auditCoverage).toEqual({ numerator: 2, denominator: 4, rate: 0.5 })
    expect(audit.byRisk).toEqual([
      { risk: 'read', audited: 1, wrong: 0, misacceptance: { numerator: 0, denominator: 1, rate: 0 } },
      { risk: 'write', audited: 1, wrong: 1, misacceptance: { numerator: 1, denominator: 1, rate: 1 } },
    ])
    const rates = summarizeSupervisorRates(state)
    expect(rates.misacceptance).toEqual({ numerator: 1, denominator: 2, rate: 0.5 })
    expect(rates.auditCoverage).toEqual({ numerator: 2, denominator: 4, rate: 0.5 })
    expect(formatSupervisorRate(rates.misacceptance)).toBe('50% (1/2)')
    expect(formatSupervisorRate(rates.auditCoverage)).toBe('50% (2/4)')
    const payload = supervisorTelemetryPayload(mismatch)
    expect(payload.acceptanceAudit).toMatchObject({ audited: 2, wrong: 1 })
    expect((payload.rates as Record<string, unknown>).misacceptance).toEqual({ numerator: 1, denominator: 2, rate: 0.5 })
  })

  it('方案 §7 远端介入按探索/修补/验收拆分：阶段可重叠、同轮去重、缺省按探索计', () => {
    let state: SupervisorState | undefined
    const run = (input: SupervisorRunInput) => {
      state = applySupervisorRun(state, input).state
    }
    const base: SupervisorRunInput = { outcome: 'verified', failureStage: 'none', at: 1 }
    run({ ...base, at: 1 }) // 本地无远端
    run({ ...base, at: 2, remoteInvoked: true, remotePhases: ['explore'] })
    run({ ...base, at: 3, remoteInvoked: true, remotePhases: ['repair'] })
    run({ ...base, at: 4, remoteInvoked: true, remotePhases: ['explore', 'verify'] })
    run({ ...base, at: 5, remotePhases: ['verify'] }) // 仅远端验收（未计入 remoteInvoked）
    run({ ...base, at: 6, remoteInvoked: true, remotePhases: ['explore', 'explore'] }) // 同轮重复阶段去重
    expect(state!.totals.remoteInterventions).toBe(4)
    expect(state!.totals.remotePhases).toEqual({ explore: 3, repair: 1, verify: 2 })
    const rates = summarizeSupervisorRates(state)
    expect(rates.remoteExplore).toEqual({ numerator: 3, denominator: 6, rate: 0.5 })
    expect(rates.remoteRepair).toEqual({ numerator: 1, denominator: 6, rate: 1 / 6 })
    expect(rates.remoteVerify).toEqual({ numerator: 2, denominator: 6, rate: 1 / 3 })
    // 旧调用方只传 remoteInvoked 未传 phases：兼容按探索阶段计。
    const legacy = applySupervisorRun(undefined, { ...base, at: 9, remoteInvoked: true })
    expect(legacy.state.totals.remotePhases).toEqual({ explore: 1, repair: 0, verify: 0 })
  })

  it('方案 §7 拆分口径：按版本/应用/动作汇总运行与验证通过并降序截断', () => {
    expect(summarizeSupervisorBreakdowns(undefined)).toEqual({ versions: [], apps: [], actions: [] })
    let state: SupervisorState | undefined
    const run = (input: SupervisorRunInput) => {
      state = applySupervisorRun(state, input).state
    }
    const base: SupervisorRunInput = {
      outcome: 'verified',
      evidenceKind: 'teacher-contract-receipt',
      eligibleForTraining: true,
      failureStage: 'none',
      at: 1,
    }
    run({ ...base, appId: 'chrome', action: 'read', jevVersion: 'jev-zh-01b-r41', at: 1 })
    run({ ...base, appId: 'chrome', action: 'read', jevVersion: 'jev-zh-01b-r41', at: 2 })
    run({ ...base, appId: 'chrome', action: 'control', jevVersion: 'jev-zh-01b-r41', at: 3 })
    run({ ...base, outcome: 'unverified', eligibleForTraining: false, appId: 'notepad', action: 'write', jevVersion: 'jev-zh-01b-r40', at: 4 })
    run({ ...base, outcome: 'unverified', eligibleForTraining: false, appId: 'notepad', action: 'write', at: 5 })
    const all = summarizeSupervisorBreakdowns(state)
    expect(all.versions[0]).toMatchObject({ key: 'jev-zh-01b-r41', runs: 3, verified: 3, eligibleForTraining: 3 })
    expect(all.versions).toHaveLength(3)
    expect(all.apps.map(row => [row.key, row.runs, row.verified])).toEqual([
      ['chrome', 3, 3],
      ['notepad', 2, 0],
    ])
    expect(all.apps[0].eligibleForTraining).toBe(3)
    expect(all.apps[1].eligibleForTraining).toBe(0)
    // 按运行数降序、同运行数按验证通过降序：read(2,2) → write(2,0) → control(1,1)。
    expect(all.actions.map(row => [row.key, row.runs, row.verified])).toEqual([
      ['read', 2, 2],
      ['write', 2, 0],
      ['control', 1, 1],
    ])
    // actions 无 eligibleForTraining 字段（仅有 runs/verified）。
    expect(all.actions[0].eligibleForTraining).toBeUndefined()
    // limit 截断。
    expect(summarizeSupervisorBreakdowns(state, 1).apps.map(row => row.key)).toEqual(['chrome'])
  })

  it('方案 §7 P50/P95 耗时分位：含审批/扣除审批/人工等待三口径，无样本不虚构 0ms', () => {
    expect(summarizeSupervisorLatency(undefined)).toEqual({
      wall: { samples: 0, p50: null, p95: null },
      active: { samples: 0, p50: null, p95: null },
      approvalWait: { samples: 0, p50: null, p95: null },
    })
    expect(formatSupervisorDuration(null)).toBe('—')
    expect(formatSupervisorDuration(123.6)).toBe('124ms')
    let state: SupervisorState | undefined
    const run = (input: SupervisorRunInput) => {
      const update = applySupervisorRun(state, input)
      state = update.state
      return update
    }
    const base: SupervisorRunInput = { outcome: 'verified', failureStage: 'none', at: 1 }
    const samples: Array<[number, number, number]> = [
      [1000, 800, 200],
      [2000, 1600, 400],
      [3000, 2400, 600],
      [4000, 3200, 800],
    ]
    let last
    for (const [index, [wallMs, activeMs, approvalWaitMs]] of samples.entries()) {
      last = run({
        ...base,
        at: index + 1,
        latency: { wallMs, activeMs, approvalWaitMs },
      })
    }
    const latency = summarizeSupervisorLatency(state)
    expect(latency.wall).toEqual({ samples: 4, p50: 2000, p95: 4000 })
    expect(latency.active).toEqual({ samples: 4, p50: 1600, p95: 3200 })
    expect(latency.approvalWait).toEqual({ samples: 4, p50: 400, p95: 800 })
    expect(supervisorTelemetryPayload(last!)).toMatchObject({ latency })
    // 非法/负数样本忽略，不污染分位。
    run({
      ...base,
      at: 10,
      latency: { wallMs: Number.NaN, activeMs: -5, approvalWaitMs: 100 },
    })
    const afterInvalid = summarizeSupervisorLatency(state)
    expect(afterInvalid.wall.samples).toBe(4)
    expect(afterInvalid.active.samples).toBe(4)
    expect(afterInvalid.approvalWait.samples).toBe(5)
    // 样本上界：只保留最近 SUPERVISOR_LATENCY_SAMPLES 次。
    for (let i = 0; i < SUPERVISOR_LATENCY_SAMPLES + 5; i += 1) {
      run({ ...base, at: 100 + i, latency: { wallMs: i, activeMs: i, approvalWaitMs: 0 } })
    }
    expect(state!.totals.latency.wallMs).toHaveLength(SUPERVISOR_LATENCY_SAMPLES)
    expect(state!.totals.latency.wallMs.at(-1)).toBe(SUPERVISOR_LATENCY_SAMPLES + 4)
  })

  it('方案 §7 平均教学成本：教学轮次含失败与远端轮次，按获准技能分摊，无样本不虚构', () => {
    expect(summarizeTeachingCost(undefined)).toEqual({
      runs: 0,
      toolCalls: 0,
      totalMs: 0,
      remoteRuns: 0,
      avgToolCalls: null,
      avgDurationMs: null,
      approvedSkills: 0,
      toolCallsPerApprovedSkill: null,
      durationMsPerApprovedSkill: null,
    })
    expect(formatSupervisorAverage(null)).toBe('—')
    expect(formatSupervisorAverage(3.5)).toBe('3.5')
    let state: SupervisorState | undefined
    const run = (input: SupervisorRunInput) => {
      const update = applySupervisorRun(state, input)
      state = update.state
      return update
    }
    const base: SupervisorRunInput = { outcome: 'verified', failureStage: 'none', at: 1 }
    // 1：远端首次教学保存脚本
    run({ ...base, at: 1, teachingCost: { toolCalls: 3, durationMs: 1000, remote: true } })
    // 2：本地失败远端接管修补（未保存脚本的失败尝试也计入教学成本）
    run({
      ...base,
      outcome: 'unverified',
      failureStage: 'verify-unverified',
      at: 2,
      teachingCost: { toolCalls: 10, durationMs: 2500, remote: true },
    })
    // 3：主动教学提示轮次（本地模型，不计远端轮次）
    run({ ...base, at: 3, teachingCost: { toolCalls: 1, durationMs: 500, remote: false } })
    // 4：普通运行不计入教学成本
    run({ ...base, at: 4 })
    // 5：非法负值/NaN 不计入调用量与时长，但轮次仍计
    const last = run({
      ...base,
      at: 5,
      teachingCost: { toolCalls: -2, durationMs: Number.NaN, remote: false },
    })
    const cost = summarizeTeachingCost(state, 2)
    expect(cost).toEqual({
      runs: 4,
      toolCalls: 14,
      totalMs: 4000,
      remoteRuns: 2,
      avgToolCalls: 3.5,
      avgDurationMs: 1000,
      approvedSkills: 2,
      toolCallsPerApprovedSkill: 7,
      durationMsPerApprovedSkill: 2000,
    })
    expect(formatSupervisorAverage(cost.avgToolCalls)).toBe('3.5')
    expect(formatSupervisorAverage(cost.toolCallsPerApprovedSkill)).toBe('7.0')
    expect(formatSupervisorDuration(cost.avgDurationMs)).toBe('1000ms')
    expect(supervisorTelemetryPayload(last)).toMatchObject({
      teachingCost: { runs: 4, toolCalls: 14, totalMs: 4000, remoteRuns: 2 },
    })
    // 无获准技能时每技能成本为 null（不除零）。
    expect(summarizeTeachingCost(state, 0)).toMatchObject({
      approvedSkills: 0,
      toolCallsPerApprovedSkill: null,
      durationMsPerApprovedSkill: null,
    })
  })

  it('方案 §7 后台预热统计：调度/创建/采用/过期/失败与命中率、平均创建耗时', () => {
    expect(summarizeWarmSessions(undefined)).toEqual({
      scheduled: 0,
      created: 0,
      adopted: 0,
      expired: 0,
      failed: 0,
      createMs: 0,
      hitRate: { numerator: 0, denominator: 0, rate: null },
      avgCreateMs: null,
    })
    let state: SupervisorState | undefined
    const warm = (type: WarmSessionEventType, createMs?: number, at?: number) => {
      state = applyWarmSessionEvent(state, {
        type,
        ...(createMs !== undefined ? { createMs } : {}),
        ...(at !== undefined ? { at } : {}),
      })
    }
    warm('scheduled', undefined, 1)
    warm('scheduled', undefined, 2)
    warm('scheduled', undefined, 3)
    warm('scheduled', undefined, 4)
    warm('created', 1000, 5)
    warm('created', 3000, 6)
    warm('created', -5, 7) // 非法耗时不计入成本但保留创建计数
    warm('adopted', undefined, 8)
    warm('expired', undefined, 9)
    warm('failed', undefined, 10)
    const summary = summarizeWarmSessions(state)
    expect(summary).toEqual({
      scheduled: 4,
      created: 3,
      adopted: 1,
      expired: 1,
      failed: 1,
      createMs: 4000,
      hitRate: { numerator: 1, denominator: 4, rate: 0.25 },
      avgCreateMs: 4000 / 3,
    })
    expect(formatSupervisorRate(summary.hitRate)).toBe('25% (1/4)')
    expect(formatSupervisorDuration(summary.avgCreateMs)).toBe('1333ms')
    // 运行汇总保留预热统计，遥测 payload 带 warm 摘要。
    const run = applySupervisorRun(state, { outcome: 'verified', failureStage: 'none', at: 11 })
    expect(summarizeWarmSessions(run.state).scheduled).toBe(4)
    expect(supervisorTelemetryPayload(run).warm).toMatchObject({ scheduled: 4, adopted: 1 })
  })

  it('方案 §7 冷暖拆分：预热采用与冷启动各自成功率/零生成/本地独立/远端介入比例', () => {
    expect(summarizeSupervisorTemperature(undefined)).toEqual({
      warm: {
        runs: 0,
        success: { numerator: 0, denominator: 0, rate: null },
        zeroGeneration: { numerator: 0, denominator: 0, rate: null },
        localIndependent: { numerator: 0, denominator: 0, rate: null },
        remoteIntervention: { numerator: 0, denominator: 0, rate: null },
      },
      cold: {
        runs: 0,
        success: { numerator: 0, denominator: 0, rate: null },
        zeroGeneration: { numerator: 0, denominator: 0, rate: null },
        localIndependent: { numerator: 0, denominator: 0, rate: null },
        remoteIntervention: { numerator: 0, denominator: 0, rate: null },
      },
    })
    let state: SupervisorState | undefined
    const run = (input: SupervisorRunInput) => {
      state = applySupervisorRun(state, input).state
    }
    const base: SupervisorRunInput = { outcome: 'verified', failureStage: 'none', at: 1 }
    // 预热 2 轮：1 验证通过且零生成直达（本地独立），1 失败且远端介入
    run({ ...base, at: 1, warmSession: true, zeroGeneration: true, localIndependent: true })
    run({ ...base, outcome: 'unverified', at: 2, warmSession: true, remoteInvoked: true })
    // 冷启动 2 轮：1 本地独立验证通过，1 远端验证通过（warmSession 缺省按冷启动）
    run({ ...base, at: 3, warmSession: false, localIndependent: true })
    run({ ...base, at: 4, remoteInvoked: true })
    const temperature = summarizeSupervisorTemperature(state)
    expect(temperature.warm).toEqual({
      runs: 2,
      success: { numerator: 1, denominator: 2, rate: 0.5 },
      zeroGeneration: { numerator: 1, denominator: 2, rate: 0.5 },
      localIndependent: { numerator: 1, denominator: 2, rate: 0.5 },
      remoteIntervention: { numerator: 1, denominator: 2, rate: 0.5 },
    })
    expect(temperature.cold).toEqual({
      runs: 2,
      success: { numerator: 2, denominator: 2, rate: 1 },
      zeroGeneration: { numerator: 0, denominator: 2, rate: 0 },
      localIndependent: { numerator: 1, denominator: 2, rate: 0.5 },
      remoteIntervention: { numerator: 1, denominator: 2, rate: 0.5 },
    })
    const last = applySupervisorRun(state, { ...base, at: 5 })
    expect(supervisorTelemetryPayload(last).temperature).toMatchObject({ cold: { runs: 3 }, warm: { runs: 2 } })
  })

  it('同任务重试不扩充分母：同一 taskId 只计一次运行，重试补齐成功/远端/阶段标志且不重复计', () => {
    let state: SupervisorState | undefined
    const run = (input: SupervisorRunInput) => {
      state = applySupervisorRun(state, input).state
    }
    // 目标 1：本地首次失败（计入分母一次）。
    run({
      outcome: 'turn-error',
      failureStage: 'tool-error',
      appId: 'chrome',
      action: 'control',
      taskId: 'goal-1',
      prediction: { outcome: 'unsupported', reason: 'not-predicted' },
      at: 1,
    })
    // 同目标重试：远端接管成功 → 只记 retries，补齐成功/远端/修补+验收阶段。
    run({
      outcome: 'verified',
      evidenceKind: 'remote-model-verify',
      eligibleForTraining: true,
      failureStage: 'none',
      appId: 'chrome',
      action: 'control',
      taskId: 'goal-1',
      remoteInvoked: true,
      remotePhases: ['repair', 'verify'],
      at: 2,
    })
    // 同目标再次重试（已成功后）：不重复计成功与远端介入，仅补新阶段 explore。
    run({
      outcome: 'verified',
      evidenceKind: 'remote-model-verify',
      eligibleForTraining: true,
      failureStage: 'none',
      appId: 'chrome',
      action: 'control',
      taskId: 'goal-1',
      remoteInvoked: true,
      remotePhases: ['explore', 'verify'],
      at: 3,
    })
    // 目标 2：正常零生成直达成功。
    run({
      outcome: 'verified',
      evidenceKind: 'teacher-contract-receipt',
      eligibleForTraining: true,
      failureStage: 'none',
      appId: 'chrome',
      action: 'control',
      taskId: 'goal-2',
      zeroGeneration: true,
      localIndependent: true,
      at: 4,
    })
    expect(state!.totals.runs).toBe(2)
    expect(state!.totals.retries).toBe(2)
    expect(state!.totals.verified).toBe(2)
    expect(state!.totals.remoteInterventions).toBe(1)
    expect(state!.totals.zeroGeneration).toBe(1)
    expect(state!.totals.localIndependent).toBe(1)
    expect(state!.totals.remotePhases).toEqual({ explore: 1, repair: 1, verify: 1 })
    expect(state!.totals.apps.chrome).toMatchObject({ runs: 2, verified: 2 })
    expect(state!.totals.actions.control).toMatchObject({ runs: 2, verified: 2 })
    expect(state!.totals.temperature.cold).toMatchObject({
      runs: 2,
      verified: 2,
      zeroGeneration: 1,
      localIndependent: 1,
      remoteInterventions: 1,
    })
    const rates = summarizeSupervisorRates(state)
    expect(rates.endToEndSuccess).toEqual({ numerator: 2, denominator: 2, rate: 1 })
    expect(rates.remoteIntervention).toEqual({ numerator: 1, denominator: 2, rate: 0.5 })
    // 目标级账本不进入遥测摘要（不泄露 taskId）。
    expect(JSON.stringify(summarizeSupervisor(state!))).not.toContain('goal-1')
  })

  it('方案 §4.1 安全缺口隔离：误写/错目标/内容不符不进入自动教学队列与提示', () => {
    let state: SupervisorState | undefined
    const run = (input: SupervisorRunInput) => {
      state = applySupervisorRun(state, input).state
    }
    const base: SupervisorRunInput = {
      outcome: 'turn-error',
      failureStage: 'verify-rejected',
      appId: 'notepad',
      action: 'write',
      at: 1,
    }
    // 安全类缺口：内容不符（英文）与误写（中文）各重复 2 个任务
    run({ ...base, reason: 'content mismatch', taskId: 's1', at: 1 })
    run({ ...base, reason: 'content mismatch', taskId: 's2', at: 2 })
    run({ ...base, reason: '误写导致覆盖原文', taskId: 's3', at: 3 })
    run({ ...base, reason: '误写导致覆盖原文', taskId: 's4', at: 4 })
    // 普通缺口：超时重复 2 个任务，应仍可进入自动教学
    run({ ...base, failureStage: 'tool-timeout', reason: 'timeout', taskId: 'n1', at: 5 })
    run({ ...base, failureStage: 'tool-timeout', reason: 'timeout', taskId: 'n2', at: 6 })
    expect(state!.teaching['notepad|write|verify-rejected|safety-violation']).toBeDefined()
    expect(isSafetyGap(state!.teaching['notepad|write|verify-rejected|safety-violation'])).toBe(true)
    const actionable = actionableTeachingGaps(state, undefined, 5, 10)
    expect(actionable.map(gap => gap.reason)).toEqual(['timeout'])
    expect(actionable.some(gap => gap.reason === 'safety-violation')).toBe(false)
    const hint = buildTeachingBriefHint(state, 'notepad', 10)
    expect(hint).toBeDefined()
    expect(hint!.text).not.toContain('safety-violation')
    expect(hint!.text).not.toContain('content-mismatch')
    // 教学队列摘要仍保留安全缺口供人工审计（只是不自动教学）。
    expect(summarizeSupervisor(state!).teachingQueue.some(gap => gap.reason === 'safety-violation')).toBe(true)
  })

  it('阶段变化或每 20 轮才发 supervisor 遥测', () => {
    const first = applySupervisorRun(createSupervisorState(), shadowPass(1))
    expect(shouldEmitSupervisorTelemetry(first)).toBe(false)
    const promote = applySupervisorRun(undefined, shadowPass(1))
    expect(shouldEmitSupervisorTelemetry(promote)).toBe(false)
    let state: SupervisorState | undefined
    let emittedAt20 = false
    for (let i = 0; i < 20; i += 1) {
      const update = applySupervisorRun(state, shadowPass(i + 1))
      state = update.state
      if (i === 19) emittedAt20 = shouldEmitSupervisorTelemetry(update)
    }
    expect(emittedAt20).toBe(true)
  })

  it('方案 §5.3 版本漂移回退守护：连续两个 50 任务窗口退化才建议回退，样本不足不虚构', () => {
    expect(VERSION_DRIFT_WINDOW).toBe(50)
    expect(summarizeVersionRollbackGuard(undefined)).toMatchObject({
      status: 'insufficient',
      activeVersion: null,
      previousVersion: null,
      activeRuns: 0,
      previousRuns: 0,
      windows: [],
      triggers: [],
    })
    const runVersion = (
      state: SupervisorState | undefined,
      version: string,
      at: number,
      verified: boolean,
      wallMs: number,
      taskId?: string,
    ) => applySupervisorRun(state, {
      outcome: verified ? 'verified' : 'unverified',
      evidenceKind: verified ? 'grounded-inspect' : 'none',
      failureStage: verified ? 'none' : 'verify-unverified',
      jevVersion: version,
      ...(taskId ? { taskId } : {}),
      latency: { wallMs },
      at,
    }).state
    let at = 1
    // 基线 r1：50 条全通过、耗时 1000ms
    let state: SupervisorState | undefined
    for (let i = 0; i < 50; i += 1) state = runVersion(state, 'r1', at++, true, 1000)
    // 活动 r2 只有 99 条：缺第二个完整窗口，保持 insufficient
    for (let i = 0; i < 99; i += 1) state = runVersion(state, 'r2', at++, true, 1000)
    expect(summarizeVersionRollbackGuard(state)).toMatchObject({
      status: 'insufficient',
      activeVersion: 'r2',
      previousVersion: 'r1',
      activeRuns: 99,
      previousRuns: 50,
      baseline: null,
      windows: [],
    })
    // 每窗恰好落后 2.0 个百分点（49/50 vs 50/50）：不算「超过」，不建议回退
    state = runVersion(state, 'r2', at++, false, 1000)
    const boundary = summarizeVersionRollbackGuard(state)
    expect(boundary.status).toBe('ok')
    expect(boundary.windows).toHaveLength(2)
    expect(boundary.windows.map(window => window.verified)).toEqual([50, 49])
    expect(boundary.windows.every(window => !window.degraded)).toBe(true)
    expect(boundary.windows[1].successDrop).toBeCloseTo(0.02, 9)
    // 再追加两个连续退化窗口（每窗 35/50，落后 30pp）→ 建议回退上一兼容版本
    for (let i = 0; i < 100; i += 1) state = runVersion(state, 'r2', at++, i % 50 < 35, 1000)
    const drifted = summarizeVersionRollbackGuard(state)
    expect(drifted).toMatchObject({ status: 'rollback-recommended', triggers: ['success-drop'] })
    expect(drifted.baseline).toMatchObject({ runs: 50, successRate: 1, p95Ms: 1000 })
    expect(drifted.windows.map(window => window.verified)).toEqual([35, 35])
    expect(drifted.windows.every(window => window.degraded && Math.abs(window.successDrop - 0.3) < 1e-9)).toBe(true)
    expect(drifted.windows.every(window => window.p95Growth === 0)).toBe(true)

    // P95 单独增长 >10%：成功不降，但两窗耗时 1200ms vs 基线 1000ms → 仅 p95-growth 触发
    let slow: SupervisorState | undefined
    let slowAt = 1
    for (let i = 0; i < 50; i += 1) slow = runVersion(slow, 'r1', slowAt++, true, 1000)
    for (let i = 0; i < 100; i += 1) slow = runVersion(slow, 'r2', slowAt++, true, 1200)
    const slowGuard = summarizeVersionRollbackGuard(slow)
    expect(slowGuard).toMatchObject({ status: 'rollback-recommended', triggers: ['p95-growth'] })
    expect(slowGuard.windows.every(window => window.p95Growth !== null && window.p95Growth > 0.1)).toBe(true)
    expect(slowGuard.windows.every(window => window.successDrop === 0)).toBe(true)

    // 只有一个窗口退化（前一窗 30/50、后一窗 50/50）→ 持续性问题不足，保持 ok
    let mixed: SupervisorState | undefined
    let mixedAt = 1
    for (let i = 0; i < 50; i += 1) mixed = runVersion(mixed, 'r1', mixedAt++, true, 1000)
    for (let i = 0; i < 50; i += 1) mixed = runVersion(mixed, 'r2', mixedAt++, i < 30, 1000)
    for (let i = 0; i < 50; i += 1) mixed = runVersion(mixed, 'r2', mixedAt++, true, 1000)
    const mixedGuard = summarizeVersionRollbackGuard(mixed)
    expect(mixedGuard.status).toBe('ok')
    expect(mixedGuard.windows.map(window => window.degraded)).toEqual([true, false])
  })

  it('版本漂移账本：重试不新增窗口样本，就地补齐通过状态并累计含重试耗时', () => {
    const apply = (state: SupervisorState | undefined, input: SupervisorRunInput) =>
      applySupervisorRun(state, input).state
    let at = 1
    let state: SupervisorState | undefined
    for (let i = 0; i < 50; i += 1) {
      state = apply(state, {
        outcome: 'verified', jevVersion: 'r1', latency: { wallMs: 1000 }, at: at++,
      })
    }
    // 48 条正常 + 同一目标重试（先失败后成功）+ 1 条正常 = 50 个独立目标（窗口 1）
    for (let i = 0; i < 48; i += 1) {
      state = apply(state, {
        outcome: 'verified', jevVersion: 'r2', latency: { wallMs: 1000 }, at: at++,
      })
    }
    state = apply(state, {
      outcome: 'unverified', jevVersion: 'r2', failureStage: 'verify-unverified', taskId: 'retry-1',
      latency: { wallMs: 500 }, at: at++,
    })
    state = apply(state, {
      outcome: 'verified', jevVersion: 'r2', taskId: 'retry-1', latency: { wallMs: 700 }, at: at++,
    })
    state = apply(state, {
      outcome: 'verified', jevVersion: 'r2', latency: { wallMs: 1000 }, at: at++,
    })
    for (let i = 0; i < 50; i += 1) {
      state = apply(state, {
        outcome: 'verified', jevVersion: 'r2', latency: { wallMs: 1000 }, at: at++,
      })
    }
    const runs = state?.recentRuns ?? []
    const active = runs.filter(entry => entry.version === 'r2')
    // 101 次运行（含 1 次重试）只记 100 个独立目标
    expect(state?.totals.runs).toBe(150)
    expect(state?.totals.retries).toBe(1)
    expect(active).toHaveLength(100)
    const retryEntry = active.find(entry => entry.taskId === 'retry-1')
    expect(retryEntry).toMatchObject({ version: 'r2', verified: true, wallMs: 1200 })
    const guard = summarizeVersionRollbackGuard(state)
    expect(guard).toMatchObject({ status: 'ok', activeVersion: 'r2', previousVersion: 'r1', activeRuns: 100 })
    expect(guard.windows.every(window => window.verified === 50)).toBe(true)
  })

  it('漂移守护自动回退：同一版本只触发一次，失败冷却后重试，运行更新保留回退记录', () => {
    const runVersion = (state: SupervisorState | undefined, version: string, at: number, verified: boolean) =>
      applySupervisorRun(state, {
        outcome: verified ? 'verified' : 'unverified',
        evidenceKind: verified ? 'grounded-inspect' : 'none',
        failureStage: verified ? 'none' : 'verify-unverified',
        jevVersion: version,
        latency: { wallMs: 1000 },
        at,
      }).state
    let state: SupervisorState | undefined
    let at = 1
    for (let i = 0; i < 50; i += 1) state = runVersion(state, 'r1', at++, true)
    // 尚未形成两个退化窗口：不触发
    expect(rollbackGuardActionNeeded(state, 1000)).toBeUndefined()
    for (let i = 0; i < 100; i += 1) state = runVersion(state, 'r2', at++, i % 50 < 35)
    expect(summarizeVersionRollbackGuard(state).status).toBe('rollback-recommended')
    expect(rollbackGuardActionNeeded(state, 1000)).toBe('r2')
    // 执行中 / 已回退 / 已跳过：不再重复触发
    const pending = markRollbackGuardPending(state!, 'r2', 1000)
    expect(pending.rollbackGuard).toEqual({ version: 'r2', status: 'pending', at: 1000 })
    expect(rollbackGuardActionNeeded(pending, 2000)).toBeUndefined()
    const done = recordRollbackGuardResult(pending, { version: 'r2', status: 'rolled-back', toVersion: 'r1', at: 1100 })
    expect(done.rollbackGuard).toEqual({ version: 'r2', status: 'rolled-back', toVersion: 'r1', at: 1100 })
    expect(rollbackGuardActionNeeded(done, 999_999)).toBeUndefined()
    const skipped = recordRollbackGuardResult(pending, { version: 'r2', status: 'skipped', error: 'active version is r3', at: 1100 })
    expect(rollbackGuardActionNeeded(skipped, 999_999)).toBeUndefined()
    // 失败：冷却内不重试，冷却到期后允许重试
    const failed = recordRollbackGuardResult(pending, { version: 'r2', status: 'failed', error: 'evolution is running', at: 2000 })
    expect(failed.rollbackGuard?.error).toBe('evolution is running')
    expect(rollbackGuardActionNeeded(failed, 2000 + ROLLBACK_GUARD_RETRY_MS - 1)).toBeUndefined()
    expect(rollbackGuardActionNeeded(failed, 2000 + ROLLBACK_GUARD_RETRY_MS)).toBe('r2')
    // 后续运行更新保留自动回退记录
    const next = applySupervisorRun(failed, {
      outcome: 'verified', evidenceKind: 'grounded-inspect', jevVersion: 'r2', latency: { wallMs: 1000 }, at: 3000,
    }).state
    expect(next.rollbackGuard).toEqual(failed.rollbackGuard)
    // 失败原因截断有界
    const clipped = recordRollbackGuardResult(pending, { version: 'r2', status: 'failed', error: 'x'.repeat(300), at: 10 })
    expect(clipped.rollbackGuard?.error).toHaveLength(160)
  })

  it('漂移回退后冻结自动晋级：人工解除保留回退记录，运行更新保留冻结状态', () => {
    const base = createSupervisorState()
    const rolled = recordRollbackGuardResult(base, { version: 'r2', status: 'rolled-back', toVersion: 'r1', at: 100 })
    expect(rolled.autoInstallFrozen).toEqual({ version: 'r2', at: 100 })
    expect(isAutoInstallFrozen(rolled)).toBe(true)
    // 仅实际回退成功才冻结；失败/跳过不冻结
    expect(recordRollbackGuardResult(base, { version: 'r2', status: 'failed', error: 'locked', at: 100 }).autoInstallFrozen).toBeUndefined()
    expect(recordRollbackGuardResult(base, { version: 'r2', status: 'skipped', error: 'changed', at: 100 }).autoInstallFrozen).toBeUndefined()
    expect(isAutoInstallFrozen(base)).toBe(false)
    expect(isAutoInstallFrozen(undefined)).toBe(false)
    // 冻结期间后续运行更新保留冻结记录
    const next = applySupervisorRun(rolled, { outcome: 'verified', jevVersion: 'r1', at: 200 }).state
    expect(next.autoInstallFrozen).toEqual({ version: 'r2', at: 100 })
    // 人工解除：移除冻结但保留 rollbackGuard（避免同一退化版本再次触发自动回退）
    const cleared = clearAutoInstallFreeze(next, 300)
    expect(cleared.autoInstallFrozen).toBeUndefined()
    expect(cleared.rollbackGuard).toEqual(rolled.rollbackGuard)
    expect(cleared.updatedAt).toBe(300)
    expect(isAutoInstallFrozen(cleared)).toBe(false)
    const after = applySupervisorRun(cleared, { outcome: 'verified', jevVersion: 'r1', at: 400 }).state
    expect(after.autoInstallFrozen).toBeUndefined()
    // 已解除时再次调用保持同一对象
    expect(clearAutoInstallFreeze(cleared, 500)).toBe(cleared)
  })

  it('漂移守护 P95 采用扣除人工等待的活跃耗时：审批变慢不误判，活跃耗时增长才触发', () => {
    const run = (
      state: SupervisorState | undefined,
      version: string,
      at: number,
      verified: boolean,
      wallMs: number,
      activeMs: number,
    ) => applySupervisorRun(state, {
      outcome: verified ? 'verified' : 'unverified',
      evidenceKind: verified ? 'grounded-inspect' : 'none',
      failureStage: verified ? 'none' : 'verify-unverified',
      jevVersion: version,
      latency: { wallMs, activeMs },
      at,
    }).state
    let at = 1
    let state: SupervisorState | undefined
    for (let i = 0; i < 50; i += 1) state = run(state, 'r1', at++, true, 1000, 1000)
    // 审批等待翻倍（wall 2000）但活跃耗时不变（active 1000）：不触发退化
    for (let i = 0; i < 100; i += 1) state = run(state, 'r2', at++, true, 2000, 1000)
    let guard = summarizeVersionRollbackGuard(state)
    expect(guard.status).toBe('ok')
    expect(guard.windows.every(window => window.p95Growth === 0 && window.p95Ms === 1000)).toBe(true)
    expect(state?.recentRuns?.some(entry => entry.activeMs === 1000 && entry.wallMs === 2000)).toBe(true)
    // 活跃耗时增长 20%（wall 不变）：触发 p95-growth
    let slow: SupervisorState | undefined
    let slowAt = 1
    for (let i = 0; i < 50; i += 1) slow = run(slow, 'r1', slowAt++, true, 1000, 1000)
    for (let i = 0; i < 100; i += 1) slow = run(slow, 'r2', slowAt++, true, 1000, 1200)
    guard = summarizeVersionRollbackGuard(slow)
    expect(guard.status).toBe('rollback-recommended')
    expect(guard.triggers).toEqual(['p95-growth'])
    expect(guard.windows.every(window => window.p95Ms === 1200)).toBe(true)
  })

  it('连续两次修补无改善（保存新版本后同缺口仍复发）暂停自动教学，暂停到期重置预算', () => {
    let state: SupervisorState | undefined
    const fail = (at: number) => {
      state = applySupervisorRun(state, {
        outcome: 'turn-error',
        failureStage: 'tool-error',
        reason: 'timeout',
        appId: 'chrome',
        action: 'read',
        at,
      }).state
    }
    fail(1)
    fail(2)
    const gapKey = actionableTeachingGaps(state, 'chrome', 3, 10)[0].key
    // 第 1 次修补：调度 → 保存 v2
    state = noteTeachingAttempt(state!, gapKey, 100)
    state = recordRepairOutcome(state!, { gapKey, appId: 'chrome', outcome: 'saved', baseVersion: 1, savedVersion: 2, at: 150 })
    expect(state!.teaching[gapKey]).toMatchObject({ repairedVersion: 2, repairRecurrenceCounted: false })
    // v2 复发：第 1 次修补无改善，尚未暂停
    fail(200)
    expect(state!.teaching[gapKey]).toMatchObject({ count: 2, ineffectiveRepairs: 1, repairRecurrenceCounted: true })
    expect(state!.teaching[gapKey].pausedUntil).toBeUndefined()
    expect(actionableTeachingGaps(state, 'chrome', 3, 210)).toHaveLength(1)
    // 第 2 次修补：调度 → 保存 v3
    state = noteTeachingAttempt(state!, gapKey, 220)
    state = recordRepairOutcome(state!, { gapKey, appId: 'chrome', outcome: 'saved', baseVersion: 2, savedVersion: 3, at: 230 })
    expect(state!.teaching[gapKey].repairRecurrenceCounted).toBe(false)
    // v3 再次复发：第 2 次修补无改善 → 暂停 24h，不再进入可自动教学队列
    fail(300)
    expect(state!.teaching[gapKey]).toMatchObject({ count: 2, ineffectiveRepairs: 2, repairRecurrenceCounted: true })
    const pausedUntil = state!.teaching[gapKey].pausedUntil
    expect(pausedUntil).toBe(300 + 86_400_000)
    expect(actionableTeachingGaps(state, 'chrome', 3, 301)).toEqual([])
    // 暂停到期：可再次进入队列，新尝试重置 attempts 与无改善计数
    const resumedAt = pausedUntil! + 1
    expect(actionableTeachingGaps(state, 'chrome', 3, resumedAt)).toHaveLength(1)
    const resumed = noteTeachingAttempt(state!, gapKey, resumedAt)
    expect(resumed.teaching[gapKey]).toMatchObject({ attempts: 1, repairRecurrenceCounted: false })
    expect(resumed.teaching[gapKey].ineffectiveRepairs).toBeUndefined()
    expect(resumed.teaching[gapKey].pausedUntil).toBeUndefined()
  })

  it('supervisor 遥测包含漂移守护判定、自动回退记录与冻结状态（不含任务 ID）', () => {
    const runVersion = (state: SupervisorState | undefined, version: string, at: number, verified: boolean, taskId: string) =>
      applySupervisorRun(state, {
        outcome: verified ? 'verified' : 'unverified',
        evidenceKind: verified ? 'grounded-inspect' : 'none',
        failureStage: verified ? 'none' : 'verify-unverified',
        jevVersion: version,
        taskId,
        latency: { wallMs: 1000, activeMs: 1000 },
        at,
      }).state
    let state: SupervisorState | undefined
    let at = 1
    for (let i = 0; i < 50; i += 1) state = runVersion(state, 'r1', at++, true, `base-${i}`)
    for (let i = 0; i < 100; i += 1) state = runVersion(state, 'r2', at++, i % 50 < 35, `active-${i}`)
    const recommended = supervisorTelemetryPayload({
      state: state!,
      promoted: [],
      paused: [],
      demoted: [],
      urgentGaps: [],
      clearedGaps: [],
    })
    expect(recommended).toMatchObject({
      driftGuard: { status: 'rollback-recommended', activeVersion: 'r2', previousVersion: 'r1', triggers: ['success-drop'] },
      rollbackGuard: null,
      autoInstallFrozen: false,
    })
    expect(JSON.stringify(recommended.driftGuard)).not.toContain('active-0')
    // 自动回退成功后冻结状态进入遥测摘要。
    const pending = markRollbackGuardPending(state!, 'r2', 1000)
    const rolled = recordRollbackGuardResult(pending, { version: 'r2', status: 'rolled-back', toVersion: 'r1', at: 1100 })
    const afterRollback = supervisorTelemetryPayload({
      state: rolled,
      promoted: [],
      paused: [],
      demoted: [],
      urgentGaps: [],
      clearedGaps: [],
    })
    expect(afterRollback).toMatchObject({
      rollbackGuard: { version: 'r2', status: 'rolled-back', toVersion: 'r1', at: 1100 },
      autoInstallFrozen: true,
    })
  })

  it('方案 §7 执行前主动取消单列计数：不进入运行分母、版本/应用/动作分布、账本与漂移窗口', () => {
    let state = applySupervisorRun(undefined, {
      outcome: 'verified',
      evidenceKind: 'teacher-contract-receipt',
      eligibleForTraining: true,
      jevVersion: 'r1',
      appId: 'notepad',
      action: 'read',
      latency: { wallMs: 900 },
      taskId: 't1',
      at: 1,
    }).state
    state = applySupervisorRun(state, {
      outcome: 'cancelled-pre-execution',
      cancelledBeforeExecution: true,
      taskId: 't2',
      jevVersion: 'r1',
      at: 2,
    }).state
    expect(state.totals.runs).toBe(1)
    expect(state.totals.verified).toBe(1)
    expect(state.totals.preExecutionCancels).toBe(1)
    expect(state.totals.outcomes['cancelled-pre-execution']).toBe(1)
    expect(state.totals.versions).toEqual({ r1: { runs: 1, verified: 1, eligibleForTraining: 1 } })
    expect(state.totals.apps).toEqual({ notepad: { runs: 1, verified: 1, eligibleForTraining: 1 } })
    expect(state.totals.actions).toEqual({ read: { runs: 1, verified: 1 } })
    expect(state.recentRuns).toHaveLength(1)
    expect(state.tasks?.t1).toBeDefined()
    expect(state.tasks?.t2).toBeUndefined()
    expect(Object.keys(state.teaching)).toHaveLength(0)
    expect(summarizeSupervisorRates(state).endToEndSuccess).toEqual({ numerator: 1, denominator: 1, rate: 1 })
    expect(summarizeVersionRollbackGuard(state).status).toBe('insufficient')
    expect(summarizeSupervisor(state).totals.preExecutionCancels).toBe(1)
    // 无任务 ID 的执行前取消同样只单列计数。
    const anonymous = applySupervisorRun(state, {
      outcome: 'cancelled-pre-execution',
      cancelledBeforeExecution: true,
      at: 3,
    }).state
    expect(anonymous.totals.runs).toBe(1)
    expect(anonymous.totals.preExecutionCancels).toBe(2)
    expect(anonymous.totals.outcomes['cancelled-pre-execution']).toBe(2)
  })

  it('教学预算摘要：区分可行动、暂停中、修补无改善与安全/拒批/超窗口缺口', () => {
    const DAY = 86_400_000
    const now = 40 * DAY
    const state = createSupervisorState()
    state.teaching = {
      paused: {
        key: 'paused', appId: 'chrome', action: 'read', failureStage: 'tool-error', reason: 'timeout',
        count: 2, distinctTasks: 2, lastAt: now - 1000, ineffectiveRepairs: 2, pausedUntil: now + DAY,
      },
      actionable: {
        key: 'actionable', appId: 'chrome', action: 'write', failureStage: 'tool-error', reason: 'timeout',
        count: 2, distinctTasks: 2, lastAt: now - 1000,
      },
      safety: {
        key: 'safety', appId: 'notepad', action: 'skill', failureStage: 'shadow-binding', reason: 'binding-mismatch',
        count: 2, distinctTasks: 2, lastAt: now - 1000,
      },
      rejected: {
        key: 'rejected', appId: 'chrome', action: 'read', failureStage: 'approval-rejected', reason: 'approval-rejected',
        count: 2, distinctTasks: 2, lastAt: now - 1000,
      },
      expired: {
        key: 'expired', appId: 'chrome', action: 'read', failureStage: 'tool-error', reason: 'timeout',
        count: 2, distinctTasks: 2, lastAt: DAY,
      },
    }
    expect(summarizeTeachingBudget(state, now)).toEqual({
      total: 5,
      actionable: 1,
      paused: 1,
      ineffective: 1,
    })
    expect(summarizeTeachingBudget(undefined, now)).toEqual({ total: 0, actionable: 0, paused: 0, ineffective: 0 })
  })
})

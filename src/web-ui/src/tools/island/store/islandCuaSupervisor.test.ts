import { describe, expect, it } from 'vitest'
import {
  SKILL_PROMOTION_GATE,
  actionableTeachingGaps,
  applySupervisorRun,
  createSupervisorState,
  noteTeachingAttempt,
  shouldEmitSupervisorTelemetry,
  skillKey,
  summarizeSupervisor,
  type SupervisorRunInput,
  type SupervisorState,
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
    const chrome = actionableTeachingGaps(state, 'chrome')
    expect(chrome).toHaveLength(1)
    expect(chrome[0]).toMatchObject({ action: 'read', failureStage: 'tool-error', reason: 'timeout', count: 2 })
    expect(actionableTeachingGaps(state, 'notepad')[0].reason).toBe('not-found')
    expect(actionableTeachingGaps(state).some(gap => gap.reason === 'approval-rejected' || gap.action === 'skill')).toBe(false)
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
})

/**
 * 确定性技能契约（P1 影子阶段）。
 *
 * 2026-12-20 架构优化方案：把已验证的「教师卡 + 命令」升级为可独立校验的技能契约——
 * 技能声明适用范围、命令、风险与后置条件，由独立验证器只依据命令回执原文判定目标是否达成，
 * 不采信脚本自述成功。当前阶段只做**影子比对**：只记录「本可直达、会省去生成会话」与独立校验结果，
 * 不改变现有执行/审批/验收路径；先以计算器读数为试点，统计可省去生成比例与误绑定数。
 */

export type DeterministicSkillRisk = 'read' | 'control' | 'write'

export interface SkillVerifyResult {
  status: 'pass' | 'fail' | 'unknown'
  value?: string
  reason?: string
}

export interface DeterministicSkill {
  id: string
  version: number
  appId: string
  adapter: string
  command: string
  risk: DeterministicSkillRisk
  requires: string[]
  expected: string
  /** 独立验证器：只依据命令回执原文验证后置条件。 */
  verify: (receipt: string) => SkillVerifyResult
}

export interface SkillShadowRecord {
  skillId: string
  skillVersion: number
  command: string
  /** 若开启确定性直达，本任务是否会绑定该技能。 */
  wouldBind: boolean
  /** 绑定成功即意味着可省去生成会话（仍走既有审批/执行/回执链）。 */
  wouldSkipGeneration: boolean
  /** 独立验证器对本次回执的判定。 */
  independentVerify: 'pass' | 'fail' | 'unknown'
  extractedValue?: string
  reason?: string
  /** 绑定会执行但独立验证无法确认现有 verified 结论（误绑定/证据不足）。 */
  bindingMismatch: boolean
}

export interface ShadowObservation {
  id?: string
  text: string
  sample?: { tool: string; ok: boolean; windowCliCommand?: string }
}

export interface ShadowSkillInput {
  instruction: string
  appId?: string
  callLog: Array<{ tool: string; ok: boolean; windowCliCommand?: string }>
  observations: ShadowObservation[]
  verified: boolean
}

const CALCULATOR_APP_ID = 'applicationframehost-3cc345eb'

/**
 * 计算器读数独立验证器：解析只读 inspect 回执，要求「唯一结果控件」且显示值格式明确。
 * 兼容专用脚本的紧凑首行（数量：1 个结果控件 … 显示为 X）与通用 inspect 的原始 UIA 行
 * （- [N] Text "显示为 X"）。出现错误提示、多个候选或根本没有显示字段时分别给出 fail/unknown。
 */
export function verifyCalculatorDisplayReceipt(receipt: string): SkillVerifyResult {
  const text = String(receipt ?? '').trim()
  if (!text) return { status: 'unknown', reason: 'empty-receipt' }
  if (/未找到|没有找到|缺少|失败|错误|异常|找不到|无法|ambiguous|not found|error/i.test(text)) {
    return { status: 'fail', reason: 'error-receipt' }
  }
  const rawValues = [...text.matchAll(/^\s*-\s*\[\d+\]\s+Text\s+"显示为\s*([^"]+)"/gm)]
    .map(match => match[1].trim())
    .filter(Boolean)
  const compact = /【只读核验】[^\n]*窗口「[^」]+」[^\n]*数量：1\s*个结果控件[^\n]*显示为\s*([^\n；;]+)/.exec(text)
  if (compact && rawValues.length > 1) return { status: 'fail', reason: 'ambiguous-display' }
  const values = compact ? [compact[1].trim()] : rawValues
  const unique = [...new Set(values.filter(Boolean))]
  if (!unique.length) return { status: 'unknown', reason: 'missing-display' }
  if (unique.length > 1 || (!compact && rawValues.length !== 1)) {
    return { status: 'fail', reason: 'ambiguous-display' }
  }
  const value = unique[0]
  if (value.length > 40 || /[\r\n]/.test(value)) return { status: 'unknown', reason: 'invalid-display' }
  return { status: 'pass', value }
}

export const CALCULATOR_READ_SKILL: DeterministicSkill = {
  id: 'calculator.read-current-value',
  version: 1,
  appId: CALCULATOR_APP_ID,
  adapter: 'uia-calculator-display-v1',
  command: 'inspect',
  risk: 'read',
  requires: ['uniqueDisplayControl', 'readableDisplayValue'],
  expected: 'singleDisplayValue',
  verify: verifyCalculatorDisplayReceipt,
}

export const DETERMINISTIC_SKILLS: DeterministicSkill[] = [CALCULATOR_READ_SKILL]

function baseWindowCliCommand(item: { tool: string; ok: boolean; windowCliCommand?: string }): string {
  if (item.tool !== 'window_cli' || !item.ok) return ''
  const raw = (item.windowCliCommand ?? '').trim()
  if (!raw) return ''
  return raw.split(/[\s<]/)[0] ?? ''
}

/**
 * 计算一次影子技能评估：只根据应用作用域、本轮成功命令与回执观测，返回是否本可直达、
 * 独立验证结论与是否误绑定（现有 verified 但独立验证未通过）。不匹配任何技能应用时返回 undefined。
 */
export function evaluateSkillShadow(input: ShadowSkillInput): SkillShadowRecord | undefined {
  const appId = (input.appId ?? '').trim()
  if (!appId) return undefined
  const skills = DETERMINISTIC_SKILLS.filter(skill => appId === skill.appId || appId === `inspect-${skill.appId}`)
  if (!skills.length) return undefined
  const executed = input.callLog
    .filter(item => item.tool === 'window_cli' && item.ok)
    .map(item => baseWindowCliCommand(item))
    .filter(Boolean)
  const selected = executed.at(-1) ?? ''
  const skill = skills.find(item => item.command === selected) ?? skills[0]
  const wouldBind = Boolean(selected && skill.command === selected)
  if (!wouldBind) {
    return {
      skillId: skill.id,
      skillVersion: skill.version,
      command: skill.command,
      wouldBind: false,
      wouldSkipGeneration: false,
      independentVerify: 'unknown',
      reason: selected ? 'command-mismatch' : 'no-successful-command',
      bindingMismatch: false,
    }
  }
  const receiptObs = [...input.observations].reverse().find(obs =>
      obs.sample && obs.sample.ok && (obs.sample.windowCliCommand ?? '').trim().split(/[\s<]/)[0] === selected)
    ?? [...input.observations].reverse().find(obs => obs.sample?.tool === 'window_cli')
  const verifyResult: SkillVerifyResult = receiptObs && receiptObs.text
    ? skill.verify(receiptObs.text)
    : { status: 'unknown', reason: 'no-receipt' }
  return {
    skillId: skill.id,
    skillVersion: skill.version,
    command: skill.command,
    wouldBind: true,
    wouldSkipGeneration: true,
    independentVerify: verifyResult.status,
    ...(verifyResult.value ? { extractedValue: verifyResult.value } : {}),
    ...(verifyResult.reason ? { reason: verifyResult.reason } : {}),
    bindingMismatch: input.verified && verifyResult.status !== 'pass',
  }
}
